#![forbid(unsafe_code)]
//! Internal session registry, non-blocking stream tracker, and [`FfiLiveTerminalBridge`]
//! backing [`super`] (`L75.E.1`, `L181.B`).

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::terminal::{
    CommandBlockId, InteractivePtySession, TerminalCommandBlock, TerminalControlSignal,
    TerminalEngineKind, TerminalError, TerminalExecutionOrigin, TerminalSendInputOutcome,
};
use flm_chat::{
    LiveTerminalSessionBridge, TerminalChunk, TerminalId,
    terminal::{ConcurrentTerminalSession, MAX_TERMINAL_CHUNKS, StructuredTerminalExecOutput},
};

use crate::{names, state::get_app};

static TERMINAL_SESSIONS: OnceLock<Mutex<HashMap<TerminalId, Arc<ManagedTerminalEntry>>>> =
    OnceLock::new();

pub(super) struct ConcurrentStreamTracker {
    next_seq: u64,
    raw_stream_watermark: u64,
    observed_inflight_seq: u64,
    completed_chunks: VecDeque<TerminalChunk>,
}

impl ConcurrentStreamTracker {
    pub(super) const fn new() -> Self {
        Self {
            next_seq: 1,
            raw_stream_watermark: 0,
            observed_inflight_seq: 0,
            completed_chunks: VecDeque::new(),
        }
    }
}

pub(super) enum ManagedTerminalInner {
    Concurrent {
        session: Arc<ConcurrentTerminalSession>,
        stream_tracker: Mutex<ConcurrentStreamTracker>,
    },
    LiveVt100(Arc<InteractivePtySession>),
}

pub(super) struct ManagedTerminalEntry {
    pub(super) share_with_agent: AtomicBool,
    pub(super) inner: ManagedTerminalInner,
}

pub(super) fn terminal_registry() -> &'static Mutex<HashMap<TerminalId, Arc<ManagedTerminalEntry>>>
{
    TERMINAL_SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn has_initialized_registry()
-> Option<&'static Mutex<HashMap<TerminalId, Arc<ManagedTerminalEntry>>>> {
    TERMINAL_SESSIONS.get()
}

pub(super) fn lookup_entry(id: &str) -> Result<Arc<ManagedTerminalEntry>, String> {
    let term_id = TerminalId::new(id);
    let guard = terminal_registry()
        .lock()
        .map_err(|err| format!("terminal registry mutex poisoned: {err}"))?;
    guard
        .get(&term_id)
        .cloned()
        .ok_or_else(|| format!("terminal session '{}' not found", term_id.as_str()))
}

pub(super) fn teardown_entry(term_id: &TerminalId, entry: &ManagedTerminalEntry) {
    match &entry.inner {
        ManagedTerminalInner::Concurrent { session, .. } => {
            if let Err(err) = session.close() {
                tracing::debug!(
                    target: names::TARGET_FLM_FFI,
                    terminal_id = %term_id.as_str(),
                    error = %err,
                    "terminal session close note during teardown"
                );
            }
        }
        ManagedTerminalInner::LiveVt100(pty) => {
            pty.shutdown();
        }
    }
}

pub(super) fn recompute_hub_share_gate(fallback: bool) {
    let any_shared = match TERMINAL_SESSIONS.get() {
        Some(registry) => {
            let guard = match registry.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.is_empty() {
                fallback
            } else {
                guard
                    .values()
                    .any(|entry| entry.share_with_agent.load(Ordering::SeqCst))
            }
        }
        None => fallback,
    };
    match get_app() {
        Ok(app) => app.terminal_hub().set_share_with_agent(any_shared),
        Err(err) => {
            tracing::trace!(error = %err, "terminal_hub unavailable while syncing share_with_agent");
        }
    }
}

pub(super) fn record_completed_exec_chunk(
    session: &ConcurrentTerminalSession,
    tracker_mutex: &Mutex<ConcurrentStreamTracker>,
    out: &StructuredTerminalExecOutput,
) {
    record_completed_chunk_with(session, tracker_mutex, |seq| {
        let stdout = out.stdout.trim_end_matches('\n').to_owned();
        let stderr = out.stderr.trim_end_matches('\n').to_owned();
        let is_stderr = out.exit_code != 0 || !stderr.is_empty();
        TerminalChunk {
            seq,
            text: out.combined_text(),
            is_stderr,
            stdout,
            stderr,
            exit_code: Some(out.exit_code),
            cwd: Some(out.cwd.clone()),
            engine: Some(out.engine),
            diagnostics: out.diagnostics.clone(),
        }
    });
}

pub(super) fn record_completed_write_chunk(
    session: &ConcurrentTerminalSession,
    tracker_mutex: &Mutex<ConcurrentStreamTracker>,
    raw: TerminalChunk,
) {
    record_completed_chunk_with(session, tracker_mutex, |seq| {
        let stdout = raw.stdout.trim_end_matches('\n').to_owned();
        let stderr = raw.stderr.trim_end_matches('\n').to_owned();
        let is_stderr =
            raw.exit_code.is_some_and(|code| code != 0) || !stderr.is_empty() || raw.is_stderr;
        TerminalChunk {
            seq,
            text: raw.text,
            is_stderr,
            stdout,
            stderr,
            exit_code: raw.exit_code,
            cwd: raw.cwd,
            engine: raw.engine,
            diagnostics: raw.diagnostics,
        }
    });
}

fn record_completed_chunk_with(
    session: &ConcurrentTerminalSession,
    tracker_mutex: &Mutex<ConcurrentStreamTracker>,
    build_chunk: impl FnOnce(u64) -> TerminalChunk,
) {
    let mut guard = match tracker_mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let raw_tail = session.stream_since(guard.raw_stream_watermark);
    if let Some(last_raw) = raw_tail.last() {
        guard.raw_stream_watermark = guard.raw_stream_watermark.max(last_raw.seq);
    }
    let seq = if guard.observed_inflight_seq >= guard.next_seq {
        guard.observed_inflight_seq.saturating_add(1)
    } else {
        guard.next_seq
    };
    guard.next_seq = seq.saturating_add(1);
    guard.observed_inflight_seq = 0;
    if guard.completed_chunks.len() >= MAX_TERMINAL_CHUNKS {
        let _evicted = guard.completed_chunks.pop_front();
    }
    guard.completed_chunks.push_back(build_chunk(seq));
}

pub(super) fn collect_concurrent_stream_chunks(
    session: &ConcurrentTerminalSession,
    tracker_mutex: &Mutex<ConcurrentStreamTracker>,
    since_seq: u64,
) -> Vec<TerminalChunk> {
    let mut guard = match tracker_mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let mut out: Vec<TerminalChunk> = guard
        .completed_chunks
        .iter()
        .filter(|c| c.seq > since_seq)
        .cloned()
        .collect();
    let inflight_raw = session.stream_since(guard.raw_stream_watermark);
    let mut transient_seq = guard.next_seq;
    for mut raw_chunk in inflight_raw {
        raw_chunk.seq = transient_seq;
        if transient_seq > guard.observed_inflight_seq {
            guard.observed_inflight_seq = transient_seq;
        }
        if transient_seq > since_seq {
            out.push(raw_chunk);
        }
        transient_seq = transient_seq.saturating_add(1);
    }
    drop(guard);
    out
}

pub(super) struct FfiLiveTerminalBridge;

impl LiveTerminalSessionBridge for FfiLiveTerminalBridge {
    fn shared_blocks(&self) -> Vec<TerminalCommandBlock> {
        let Some(registry) = TERMINAL_SESSIONS.get() else {
            return Vec::new();
        };
        let entries: Vec<Arc<ManagedTerminalEntry>> = match registry.lock() {
            Ok(guard) => guard.values().cloned().collect(),
            Err(poisoned) => poisoned.into_inner().values().cloned().collect(),
        };
        let mut out = Vec::new();
        for entry in entries {
            if !entry.share_with_agent.load(Ordering::SeqCst) {
                continue;
            }
            match &entry.inner {
                ManagedTerminalInner::LiveVt100(pty) => {
                    let snap = pty.snapshot();
                    let label = if snap.title.is_empty() {
                        names::TERM_LIVE_VT100_CMD_LABEL.to_owned()
                    } else {
                        snap.title.clone()
                    };
                    let block_id =
                        CommandBlockId(names::TERM_LIVE_BLOCK_ID_BASE.saturating_add(snap.seq));
                    let exit_opt = if snap.process_alive {
                        None
                    } else {
                        snap.exit_code
                    };
                    out.push(TerminalCommandBlock::new(
                        block_id,
                        TerminalEngineKind::PtyHost,
                        label,
                        TerminalExecutionOrigin::UserInteractive,
                        (0, 0),
                        (snap.plain_text().into_bytes(), Vec::new()),
                        (exit_opt, Vec::new()),
                    ));
                }
                ManagedTerminalInner::Concurrent {
                    session,
                    stream_tracker,
                } => {
                    let eng = session.engine_kind();
                    for chunk in collect_concurrent_stream_chunks(session, stream_tracker, 0) {
                        out.push(TerminalCommandBlock::new(
                            CommandBlockId(
                                names::TERM_LIVE_BLOCK_ID_BASE.saturating_add(chunk.seq),
                            ),
                            eng,
                            eng.to_string(),
                            TerminalExecutionOrigin::UserInteractive,
                            (0, 0),
                            (chunk.stdout.into_bytes(), chunk.stderr.into_bytes()),
                            (chunk.exit_code, chunk.diagnostics),
                        ));
                    }
                }
            }
        }
        out
    }

    fn send_live_input(
        &self,
        stdin_text: Option<&str>,
        signal: Option<TerminalControlSignal>,
    ) -> Result<Option<TerminalSendInputOutcome>, TerminalError> {
        let Some(registry) = TERMINAL_SESSIONS.get() else {
            return Ok(None);
        };
        let entries: Vec<Arc<ManagedTerminalEntry>> = match registry.lock() {
            Ok(guard) => guard.values().cloned().collect(),
            Err(poisoned) => poisoned.into_inner().values().cloned().collect(),
        };
        for entry in entries {
            if !entry.share_with_agent.load(Ordering::SeqCst) {
                continue;
            }
            let ManagedTerminalInner::LiveVt100(pty) = &entry.inner else {
                continue;
            };
            if !pty.is_alive() {
                continue;
            }
            let sent_bytes = if let Some(txt) = stdin_text.filter(|t| !t.is_empty()) {
                pty.write_raw(txt.as_bytes())?;
                txt.len()
            } else {
                0usize
            };
            let (sig_label, status_label) = match signal {
                Some(sig) => {
                    let lbl = Some(sig.as_str().to_owned());
                    let st = match sig {
                        TerminalControlSignal::SigInt => {
                            pty.write_raw(names::TERM_SIGINT_BYTE.as_bytes())?;
                            names::TERM_STATUS_RUNNING
                        }
                        TerminalControlSignal::Eof => {
                            pty.write_raw(names::TERM_EOF_BYTE.as_bytes())?;
                            names::TERM_STATUS_RUNNING
                        }
                        TerminalControlSignal::SigTerm | TerminalControlSignal::SigKill => {
                            pty.shutdown();
                            names::TERM_STATUS_CANCELLED
                        }
                    };
                    (lbl, st)
                }
                None => (None, names::TERM_STATUS_RUNNING),
            };
            let block_id = names::TERM_LIVE_BLOCK_ID_BASE.saturating_add(pty.latest_seq());
            return Ok(Some(TerminalSendInputOutcome {
                block_id: Some(block_id),
                sent_bytes,
                signal_sent: sig_label,
                block_status: Some(status_label.to_owned()),
                delivered: true,
            }));
        }
        Ok(None)
    }
}

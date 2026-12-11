#![forbid(unsafe_code)]
//! Per-conversation and per-turn pause/resume gates, pre-`TurnStarted` warmup cancellation/pause
//! tracking, and buffered crash-resumed turn stream registry (`crates/flm-ffi/src/api/chat.rs`).

use std::{
    collections::{HashMap, HashSet},
    future::Future,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_chat::{ChatError, ChatEvent, TurnId};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::{
    coalesce::StreamCoalescer,
    names::{SINK_CONGESTION_THRESHOLD, TARGET_FLM_FFI},
    state::{get_app, run_boundary_async},
};

/// Gate controlling token-stream pause/resume for a single active turn.
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug)]
pub(crate) struct TurnPauseGate {
    paused: AtomicBool,
    cancelled: AtomicBool,
    notify: Notify,
}

impl TurnPauseGate {
    fn new(initially_paused: bool) -> Self {
        Self {
            paused: AtomicBool::new(initially_paused),
            cancelled: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    pub(crate) fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
        if !paused {
            self.notify.notify_waiters();
        }
    }

    pub(crate) fn mark_cancelled(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.paused.store(false, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire) && !self.cancelled.load(Ordering::Acquire)
    }

    pub(crate) async fn wait_until_resumed(&self) {
        while self.is_paused() {
            let notified = self.notify.notified();
            if !self.is_paused() {
                break;
            }
            notified.await;
        }
    }
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Default)]
struct FfiTurnControlState {
    /// Active pause gates keyed by `turn_id`.
    turn_gates: HashMap<String, Arc<TurnPauseGate>>,
    /// Mapping from `conversation_id` to its currently streaming `turn_id`.
    conv_to_turn: HashMap<String, String>,
    /// Conversations or turn keys where `stop` was requested before `TurnStarted` was emitted.
    pre_cancelled: HashSet<String>,
    /// Conversations or turn keys where `pause_turn` was requested before `TurnStarted` was emitted.
    pre_paused: HashSet<String>,
}

static FFI_TURN_CONTROL_STATE: OnceLock<Mutex<FfiTurnControlState>> = OnceLock::new();

fn with_turn_control_state<R>(f: impl FnOnce(&mut FfiTurnControlState) -> R) -> R {
    let mutex = FFI_TURN_CONTROL_STATE.get_or_init(|| Mutex::new(FfiTurnControlState::default()));
    let mut guard = mutex.lock().unwrap_or_else(|poisoned| {
        tracing::warn!(
            target: TARGET_FLM_FFI,
            error = %poisoned,
            "FFI_TURN_CONTROL_STATE mutex poisoned; recovering inner state"
        );
        poisoned.into_inner()
    });
    f(&mut guard)
}

/// Clears any stale pre-cancellation or pre-pause flag when a new `send`/`regenerate`/`edit_and_branch` request begins.
pub(crate) fn begin_pending_conversation_turn(conv_id: &str) {
    with_turn_control_state(|st| {
        st.pre_cancelled.remove(conv_id);
        st.pre_paused.remove(conv_id);
    });
}

/// Consumes and returns `true` if `key` (conversation ID or turn ID) was cancelled during warmup before `TurnStarted`.
pub(crate) fn take_pre_cancelled(key: &str) -> bool {
    with_turn_control_state(|st| st.pre_cancelled.remove(key))
}

/// Registers an active turn when `TurnStarted` is observed on the stream, returning its [`TurnPauseGate`]
/// and whether the turn was pre-cancelled during warmup.
pub(crate) fn register_started_turn(
    conv_id: Option<&str>,
    turn_id: &str,
) -> (Arc<TurnPauseGate>, bool) {
    with_turn_control_state(|st| {
        let pre_cancelled_turn = st.pre_cancelled.remove(turn_id);
        let pre_cancelled_conv = conv_id.is_some_and(|cid| st.pre_cancelled.remove(cid));
        let pre_paused_turn = st.pre_paused.remove(turn_id);
        let pre_paused_conv = conv_id.is_some_and(|cid| st.pre_paused.remove(cid));
        if let Some(cid) = conv_id {
            st.conv_to_turn.insert(cid.to_owned(), turn_id.to_owned());
        }
        let gate = st
            .turn_gates
            .entry(turn_id.to_owned())
            .or_insert_with(|| Arc::new(TurnPauseGate::new(pre_paused_turn || pre_paused_conv)))
            .clone();
        if pre_paused_turn || pre_paused_conv {
            gate.set_paused(true);
        }
        (gate, pre_cancelled_turn || pre_cancelled_conv)
    })
}

/// Cleans up the pause gate and conversation mapping when a turn finishes or errors.
pub(crate) fn cleanup_finished_turn(conv_id: Option<&str>, turn_id: Option<&str>) {
    with_turn_control_state(|st| {
        if let Some(tid) = turn_id {
            if let Some(gate) = st.turn_gates.remove(tid) {
                gate.mark_cancelled();
            }
            st.pre_cancelled.remove(tid);
            st.pre_paused.remove(tid);
            st.conv_to_turn.retain(|_, v| v != tid);
        }
        if let Some(cid) = conv_id {
            st.conv_to_turn.remove(cid);
            st.pre_cancelled.remove(cid);
            st.pre_paused.remove(cid);
        }
    });
}

/// Marks a turn (or conversation ID before `TurnStarted`) as cancelled and wakes any paused gate.
/// Returns the resolved active `turn_id` if one was mapped from `conv_or_turn`.
pub(crate) fn record_turn_or_conv_stop(conv_or_turn: &str) -> Option<String> {
    with_turn_control_state(|st| {
        let resolved_tid = st
            .conv_to_turn
            .get(conv_or_turn)
            .cloned()
            .unwrap_or_else(|| conv_or_turn.to_owned());
        st.pre_paused.remove(conv_or_turn);
        st.pre_paused.remove(&resolved_tid);
        if let Some(gate) = st.turn_gates.get(&resolved_tid) {
            gate.mark_cancelled();
            Some(resolved_tid)
        } else {
            st.pre_cancelled.insert(conv_or_turn.to_owned());
            None
        }
    })
}

/// Marks a turn (or conversation ID before `TurnStarted`) as paused.
/// Returns the resolved active `turn_id` if one is currently active.
pub(crate) fn record_turn_or_conv_pause(conv_or_turn: &str) -> Option<String> {
    with_turn_control_state(|st| {
        let resolved_tid = st
            .conv_to_turn
            .get(conv_or_turn)
            .cloned()
            .unwrap_or_else(|| conv_or_turn.to_owned());
        if let Some(gate) = st.turn_gates.get(&resolved_tid) {
            gate.set_paused(true);
            Some(resolved_tid)
        } else {
            st.pre_paused.insert(conv_or_turn.to_owned());
            None
        }
    })
}

/// Clears the pause gate for `conv_or_turn` and wakes any waiting token stream.
/// Returns the resolved `turn_id`.
pub(crate) fn record_turn_or_conv_resume(conv_or_turn: &str) -> String {
    with_turn_control_state(|st| {
        st.pre_paused.remove(conv_or_turn);
        let resolved_tid = st
            .conv_to_turn
            .get(conv_or_turn)
            .cloned()
            .unwrap_or_else(|| conv_or_turn.to_owned());
        st.pre_paused.remove(&resolved_tid);
        if let Some(gate) = st.turn_gates.get(&resolved_tid) {
            gate.set_paused(false);
        }
        resolved_tid
    })
}

/// Returns whether `conv_or_turn` is currently paused at the FFI token gate or pre-paused.
#[must_use]
pub fn is_turn_or_conv_paused(conv_or_turn: &str) -> bool {
    with_turn_control_state(|st| {
        if st.pre_paused.contains(conv_or_turn) {
            return true;
        }
        let resolved_tid = st
            .conv_to_turn
            .get(conv_or_turn)
            .map_or(conv_or_turn, String::as_str);
        if st.pre_paused.contains(resolved_tid) {
            return true;
        }
        st.turn_gates
            .get(resolved_tid)
            .is_some_and(|gate| gate.is_paused())
    })
}

/// Resumes a paused turn (`L81.L`), unfreezing both the FFI token-stream pause gate and any
/// tool-boundary pause in [`flm_chat::ChatApp`] without re-pausing on the next step.
///
/// # Errors
/// Returns [`ChatError`] if `turn` is malformed when inspecting `ChatApp`.
pub async fn resume_turn_execution(turn: String) -> Result<(), ChatError> {
    let resolved_tid = record_turn_or_conv_resume(&turn);
    run_boundary_async(|| async move {
        let Ok(app) = get_app() else {
            return Ok(());
        };
        let Ok(turn_id) = TurnId::try_from(resolved_tid.as_str()) else {
            return Ok(());
        };
        if app.inspect_paused_tool(&turn_id).await.is_some() {
            app.step_turn(turn_id, None).await?;
        }
        Ok(())
    })
    .await
}

/// Buffered record of a crash-resumed turn stream (`forward_resumed_turn_stream`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone)]
struct ResumedTurnEntry {
    conversation_id: String,
    turn_id: String,
    events: Vec<ChatEvent>,
    completed: bool,
}

static RESUMED_TURNS_REGISTRY: OnceLock<Mutex<HashMap<String, ResumedTurnEntry>>> = OnceLock::new();

fn with_resumed_registry<R>(f: impl FnOnce(&mut HashMap<String, ResumedTurnEntry>) -> R) -> R {
    let mutex = RESUMED_TURNS_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = mutex.lock().unwrap_or_else(|poisoned| {
        tracing::warn!(
            target: TARGET_FLM_FFI,
            error = %poisoned,
            "RESUMED_TURNS_REGISTRY mutex poisoned; recovering inner map"
        );
        poisoned.into_inner()
    });
    f(&mut guard)
}

/// Snapshot of a crash-resumed turn buffered in `crates/flm-ffi`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResumedTurnSnapshotDto {
    /// Conversation ID owning the resumed turn.
    pub conversation_id: String,
    /// Turn ID of the resumed turn.
    pub turn_id: String,
    /// Whether the resumed turn has finished draining in the background.
    pub completed: bool,
    /// Number of coalesced [`ChatEvent`] items captured so far.
    pub event_count: usize,
    /// Accumulated assistant content deltas observed on the resumed stream.
    pub accumulated_content: String,
    /// Accumulated reasoning deltas observed on the resumed stream.
    pub accumulated_reasoning: String,
}

/// Drives a crash-resumed [`flm_chat::ResumedTurn`] to completion while buffering all coalesced
/// [`ChatEvent`]s in `RESUMED_TURNS_REGISTRY` so UI/FFI callers can inspect or attach to the
/// resumed turn by conversation ID (`Bug 4A`).
pub(crate) async fn record_and_forward_resumed_turn_stream(resumed_turn: flm_chat::ResumedTurn) {
    let conv_key = resumed_turn.conversation_id.as_str().to_owned();
    let turn_key = resumed_turn.turn_id.as_str().to_owned();
    with_resumed_registry(|reg| {
        reg.insert(
            conv_key.clone(),
            ResumedTurnEntry {
                conversation_id: conv_key.clone(),
                turn_id: turn_key.clone(),
                events: Vec::new(),
                completed: false,
            },
        );
    });

    let mut stream = resumed_turn.stream;
    let mut coalescer = StreamCoalescer::default();
    let mut reached_terminal = false;
    while let Some(event) = stream.next().await {
        let is_congested = stream.len() >= SINK_CONGESTION_THRESHOLD;
        let events_to_emit = coalescer.handle_event(event, is_congested);
        if !events_to_emit.is_empty() {
            with_resumed_registry(|reg| {
                if let Some(entry) = reg.get_mut(&conv_key) {
                    for ev in &events_to_emit {
                        if matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
                            reached_terminal = true;
                        }
                        entry.events.push(ev.clone());
                    }
                    if reached_terminal {
                        entry.completed = true;
                    }
                }
            });
        }
        if reached_terminal {
            break;
        }
    }

    if let Some(final_delta) = coalescer.flush_final() {
        with_resumed_registry(|reg| {
            if let Some(entry) = reg.get_mut(&conv_key) {
                entry.events.push(final_delta);
            }
        });
    }

    with_resumed_registry(|reg| {
        if let Some(entry) = reg.get_mut(&conv_key) {
            entry.completed = true;
        }
    });
}

/// Returns the current [`ResumedTurnSnapshotDto`] for `conversation_id`, if a turn was resumed on boot.
#[must_use]
pub fn get_resumed_turn_snapshot(conversation_id: &str) -> Option<ResumedTurnSnapshotDto> {
    with_resumed_registry(|reg| {
        let entry = reg.get(conversation_id)?;
        let mut accumulated_content = String::new();
        let mut accumulated_reasoning = String::new();
        for ev in &entry.events {
            match ev {
                ChatEvent::Delta { text } => accumulated_content.push_str(text),
                ChatEvent::Reasoning { text } => accumulated_reasoning.push_str(text),
                _ => {}
            }
        }
        Some(ResumedTurnSnapshotDto {
            conversation_id: entry.conversation_id.clone(),
            turn_id: entry.turn_id.clone(),
            completed: entry.completed,
            event_count: entry.events.len(),
            accumulated_content,
            accumulated_reasoning,
        })
    })
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum TurnControlRpcRequest {
    ResumeTurn { turn: String },
    PauseTurn { turn: String },
    StopTurn { turn: String },
    IsTurnPaused { turn: String },
    GetResumedTurnSnapshot { conv: String },
}

#[derive(serde::Serialize)]
struct TurnPausedRpcResponse {
    ok: bool,
    paused: bool,
}

#[derive(serde::Serialize)]
struct TurnStoppedRpcResponse {
    ok: bool,
    stopped: bool,
}

#[derive(serde::Serialize)]
struct TurnResumedSnapshotRpcResponse<T> {
    ok: bool,
    snapshot: T,
}

/// Handles `__turn_control__:<json>` RPC requests dispatched through `dispatch_key_action`.
///
/// # Errors
/// Returns an error string if the JSON payload is malformed or the operation fails.
pub fn handle_turn_control_rpc_json(payload: &str) -> Result<String, String> {
    let req: TurnControlRpcRequest = serde_json::from_str(payload)
        .map_err(|err| format!("Invalid __turn_control__ JSON payload: {err}"))?;
    match req {
        TurnControlRpcRequest::PauseTurn { turn } => {
            let resolved_turn = record_turn_or_conv_pause(&turn);
            tracing::trace!(target: TARGET_FLM_FFI, ?resolved_turn, "recorded pause in rpc");
            run_turn_rpc_future(async move {
                if let Err(err) = crate::api::chat::pause_turn(turn).await {
                    tracing::debug!(error = %err, "pause_turn rpc note");
                }
                serde_json::to_string(&TurnPausedRpcResponse {
                    ok: true,
                    paused: true,
                })
                .map_err(|e| e.to_string())
            })
        }
        TurnControlRpcRequest::ResumeTurn { turn } => run_turn_rpc_future(async move {
            resume_turn_execution(turn)
                .await
                .map_err(|e| e.to_string())?;
            serde_json::to_string(&TurnPausedRpcResponse {
                ok: true,
                paused: false,
            })
            .map_err(|e| e.to_string())
        }),
        TurnControlRpcRequest::StopTurn { turn } => {
            let resolved_turn = record_turn_or_conv_stop(&turn);
            tracing::trace!(target: TARGET_FLM_FFI, ?resolved_turn, "recorded stop in rpc");
            run_turn_rpc_future(async move {
                if let Err(err) = crate::api::chat::stop(turn).await {
                    tracing::debug!(error = %err, "stop rpc note");
                }
                serde_json::to_string(&TurnStoppedRpcResponse {
                    ok: true,
                    stopped: true,
                })
                .map_err(|e| e.to_string())
            })
        }
        TurnControlRpcRequest::IsTurnPaused { turn } => {
            let paused = is_turn_or_conv_paused(&turn);
            serde_json::to_string(&TurnPausedRpcResponse { ok: true, paused })
                .map_err(|e| e.to_string())
        }
        TurnControlRpcRequest::GetResumedTurnSnapshot { conv } => {
            let snapshot = get_resumed_turn_snapshot(&conv);
            serde_json::to_string(&TurnResumedSnapshotRpcResponse { ok: true, snapshot })
                .map_err(|e| e.to_string())
        }
    }
}

fn run_turn_rpc_future<F>(fut: F) -> Result<String, String>
where
    F: Future<Output = Result<String, String>> + Send,
{
    crate::domain_ffi::run_domain_rpc_async(fut)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_per_conversation_pause_resume_and_pre_turn_cancel() {
        begin_pending_conversation_turn("conv-pre-cancel");
        assert!(record_turn_or_conv_stop("conv-pre-cancel").is_none());
        assert!(take_pre_cancelled("conv-pre-cancel"));
        assert!(!take_pre_cancelled("conv-pre-cancel"));

        // Pre-pause before TurnStarted arrives, then register TurnStarted.
        begin_pending_conversation_turn("conv-a");
        assert!(record_turn_or_conv_pause("conv-a").is_none());
        assert!(is_turn_or_conv_paused("conv-a"));

        let (gate_a, pre_cancelled_a) = register_started_turn(Some("conv-a"), "turn-a");
        assert!(!pre_cancelled_a);
        assert!(gate_a.is_paused());
        assert!(is_turn_or_conv_paused("conv-a"));
        assert!(is_turn_or_conv_paused("turn-a"));

        // Concurrent conversation B is unaffected by conversation A's pause state.
        let (gate_b, pre_cancelled_b) = register_started_turn(Some("conv-b"), "turn-b");
        assert!(!pre_cancelled_b);
        assert!(!gate_b.is_paused());
        assert!(!is_turn_or_conv_paused("conv-b"));
        assert!(!is_turn_or_conv_paused("turn-b"));

        // Resume conversation A via RPC tunnel.
        let resume_resp = handle_turn_control_rpc_json(r#"{"op":"resume_turn","turn":"turn-a"}"#)
            .expect("resume_turn rpc");
        assert!(resume_resp.contains("\"paused\":false"));
        assert!(!gate_a.is_paused());
        assert!(!is_turn_or_conv_paused("turn-a"));

        // Cleanup finished turns removes gates cleanly.
        cleanup_finished_turn(Some("conv-a"), Some("turn-a"));
        cleanup_finished_turn(Some("conv-b"), Some("turn-b"));
        assert!(!is_turn_or_conv_paused("turn-a"));
        assert!(!is_turn_or_conv_paused("turn-b"));
    }

    #[test]
    fn begin_pending_conversation_turn_clears_stale_pre_paused_entries() {
        assert!(record_turn_or_conv_pause("conv-stale-pause").is_none());
        assert!(is_turn_or_conv_paused("conv-stale-pause"));

        begin_pending_conversation_turn("conv-stale-pause");
        assert!(!is_turn_or_conv_paused("conv-stale-pause"));

        let (gate, pre_cancelled) =
            register_started_turn(Some("conv-stale-pause"), "turn-after-stale-pause");
        assert!(!pre_cancelled);
        assert!(!gate.is_paused());
        cleanup_finished_turn(Some("conv-stale-pause"), Some("turn-after-stale-pause"));
    }
}

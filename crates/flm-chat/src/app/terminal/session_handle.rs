#![forbid(unsafe_code)]
//! Non-blocking per-session terminal handle, registry, and typed kind parser (`L181.B`).

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    fmt,
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU16, Ordering},
    },
    time::Instant,
};

use flm_agent::{
    LogRingBuffer, ProcessGroupRegistry, TerminalCommandBlock,
    terminal::{
        DEFAULT_PTY_COLS, DEFAULT_PTY_ROWS, FlmBoxEngine, MontyReplEngine, PtyHostEngine,
        PtyLiveControl, SandboxedShellControl, SandboxedShellEngine, TerminalCompletionResult,
        TerminalEngine, TerminalEngineKind, TerminalEvent, TermuxBridgeEngine,
        complete_terminal_input,
    },
};

use super::{
    MAX_TERMINAL_HISTORY, PersistedTerminalSession, SharedWorkspaceCwd, TerminalChunk, TerminalId,
    TerminalKind, save_terminal_session_to_table,
    session_types::{StructuredTerminalExecOutput, TerminalOpenSpec},
};
use crate::error::ChatError;

const DEFAULT_VIRTUAL_WORKSPACE: &str = "/workspace";
const ENV_KEY_PWD: &str = "PWD";
const CTRL_C_CHAR: char = '\u{3}';
const EXIT_CODE_OK: i32 = 0;
const WINDOWS_DRIVE_PREFIX_LEN: usize = 2;

enum ManagedEngine {
    MontyRepl(Box<MontyReplEngine>),
    FlmBox(Box<FlmBoxEngine>),
    PtyHost(Box<PtyHostEngine>),
    SandboxedShell(Box<SandboxedShellEngine>),
    TermuxBridge(Box<TermuxBridgeEngine>),
}

struct LiveSessionState {
    cwd: PathBuf,
    scrollback: LogRingBuffer,
    history: VecDeque<String>,
    chunks: Vec<TerminalChunk>,
    blocks: Vec<TerminalCommandBlock>,
    repl_vars: BTreeMap<String, (String, String)>,
    box_env_vars: BTreeMap<String, String>,
    next_seq: u64,
}

/// Thread-safe terminal session with decoupled execution, streaming, resize, and cancel locks (`L181.B`).
pub struct ConcurrentTerminalSession {
    id: TerminalId,
    kind: TerminalKind,
    engine_kind: TerminalEngineKind,
    shared_cwd: SharedWorkspaceCwd,
    active_vfs: Arc<dyn flm_box::BoxVfs>,
    is_host_vfs: bool,
    exec_lock: Mutex<Option<ManagedEngine>>,
    live_state: RwLock<LiveSessionState>,
    cols: AtomicU16,
    rows: AtomicU16,
    pending_resize: AtomicBool,
    closed: AtomicBool,
    monty_cancel: Arc<AtomicBool>,
    pty_control: PtyLiveControl,
    shell_control: SandboxedShellControl,
    registry: ProcessGroupRegistry,
    store_dir: Option<PathBuf>,
}

impl fmt::Debug for ConcurrentTerminalSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConcurrentTerminalSession")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field("engine_kind", &self.engine_kind)
            .field("dimensions", &self.dimensions())
            .field("closed", &self.is_closed())
            .finish_non_exhaustive()
    }
}

fn validate_cwd_no_control_chars(path: &Path) -> Result<(), ChatError> {
    flm_agent::terminal::validate_terminal_cwd_path(path).map_err(|err| {
        ChatError::InvalidArgument {
            reason: err.to_string(),
        }
    })
}

fn normalize_virtual_initial_cwd(raw: &Path) -> Result<PathBuf, ChatError> {
    validate_cwd_no_control_chars(raw)?;
    let text = raw.to_string_lossy().replace('\\', "/");
    if text.trim().is_empty() {
        return Ok(PathBuf::from(DEFAULT_VIRTUAL_WORKSPACE));
    }
    let abs = if text.starts_with('/') {
        text
    } else {
        format!("{DEFAULT_VIRTUAL_WORKSPACE}/{text}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for comp in Path::new(&abs).components() {
        match comp {
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
            Component::ParentDir => {
                let _popped = parts.pop();
            }
            Component::Normal(seg) => {
                if let Some(s) = seg.to_str()
                    && !s.is_empty()
                {
                    parts.push(s);
                }
            }
        }
    }
    if parts.is_empty() {
        Ok(PathBuf::from(DEFAULT_VIRTUAL_WORKSPACE))
    } else {
        Ok(PathBuf::from(format!("/{}", parts.join("/"))))
    }
}

fn normalize_host_cwd_path(raw: &Path) -> PathBuf {
    let raw_str = raw.to_string_lossy();
    let clean = flm_box::vfs::strip_windows_verbatim_prefix(&raw_str);
    if flm_box::vfs::is_windows_drive_prefix(clean) {
        let without_leading = clean.trim_start_matches(['/', '\\']);
        if without_leading.len() == WINDOWS_DRIVE_PREFIX_LEN {
            return PathBuf::from(format!("{without_leading}/"));
        }
        return PathBuf::from(without_leading);
    }
    PathBuf::from(clean)
}

fn resolve_host_cwd_candidate(
    shared_cwd: &SharedWorkspaceCwd,
    explicit: Option<&Path>,
    engine_kind: TerminalEngineKind,
) -> Result<PathBuf, ChatError> {
    let Some(req) = explicit else {
        let current = normalize_host_cwd_path(&shared_cwd.get());
        validate_cwd_no_control_chars(&current)?;
        return Ok(current);
    };
    validate_cwd_no_control_chars(req)?;
    if req.as_os_str().is_empty() {
        let current = normalize_host_cwd_path(&shared_cwd.get());
        validate_cwd_no_control_chars(&current)?;
        return Ok(current);
    }
    let req_norm = normalize_host_cwd_path(req);
    if engine_kind == TerminalEngineKind::TermuxBridge && !req_norm.exists() {
        return Ok(req_norm);
    }
    let candidate = if req_norm.is_absolute() {
        req_norm.clone()
    } else {
        normalize_host_cwd_path(&shared_cwd.get()).join(&req_norm)
    };
    let canonical_raw =
        std::fs::canonicalize(&candidate).map_err(|err| ChatError::InvalidArgument {
            reason: format!(
                "terminal initial working directory '{}' does not exist or is inaccessible: {err}",
                candidate.display()
            ),
        })?;
    let canonical = normalize_host_cwd_path(&canonical_raw);
    validate_cwd_no_control_chars(&canonical)?;
    if !canonical.is_dir() {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "terminal initial working directory '{}' is not a directory",
                canonical.display()
            ),
        });
    }
    let norm_root = normalize_host_cwd_path(shared_cwd.root());
    if !canonical.starts_with(&norm_root) && !req_norm.is_absolute() {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "relative working directory '{}' escapes workspace root '{}'",
                canonical.display(),
                norm_root.display()
            ),
        });
    }
    Ok(canonical)
}

fn commit_host_shared_cwd(
    shared_cwd: &SharedWorkspaceCwd,
    resolved: &Path,
) -> Result<(), ChatError> {
    let norm_resolved = normalize_host_cwd_path(resolved);
    let norm_root = normalize_host_cwd_path(shared_cwd.root());
    if norm_resolved.starts_with(&norm_root) && norm_resolved.exists() {
        let _updated = shared_cwd.set(&norm_resolved)?;
    }
    Ok(())
}

fn strip_single_trailing_newline(input: &str) -> &str {
    if let Some(without_crlf) = input.strip_suffix("\r\n") {
        without_crlf
    } else if let Some(without_lf) = input.strip_suffix('\n') {
        without_lf
    } else {
        input
    }
}

struct ResolvedSessionVfs {
    start_cwd: PathBuf,
    is_host_vfs: bool,
    active_vfs: Arc<dyn flm_box::BoxVfs>,
    in_memory_vfs: Option<flm_box::InMemoryBoxVfs>,
    host_root_norm: Option<String>,
}

fn resolve_session_cwd_and_vfs(
    spec: &TerminalOpenSpec,
    engine_kind: TerminalEngineKind,
) -> Result<ResolvedSessionVfs, ChatError> {
    let can_mount_host = if engine_kind.is_in_process() {
        !spec.anonymous_mode
            && !matches!(
                spec.host_capabilities.target_family,
                flm_agent::TargetFamily::WebWasm
            )
            && spec.shared_cwd.root().exists()
    } else {
        !spec.anonymous_mode
            && spec.host_capabilities.has_native_subprocess
            && !matches!(
                spec.host_capabilities.target_family,
                flm_agent::TargetFamily::Ios
                    | flm_agent::TargetFamily::WebWasm
                    | flm_agent::TargetFamily::Android
            )
            && spec.shared_cwd.root().exists()
    };

    let (start_cwd, is_host_vfs) = if engine_kind.is_in_process() {
        match spec.initial_cwd.as_deref() {
            None => {
                if can_mount_host {
                    (
                        resolve_host_cwd_candidate(&spec.shared_cwd, None, engine_kind)?,
                        true,
                    )
                } else {
                    (
                        normalize_virtual_initial_cwd(&spec.shared_cwd.get())?,
                        false,
                    )
                }
            }
            Some(explicit) => {
                validate_cwd_no_control_chars(explicit)?;
                let unified = explicit.to_string_lossy().replace('\\', "/");
                let trimmed = unified.trim();
                if trimmed.is_empty() || trimmed == DEFAULT_VIRTUAL_WORKSPACE {
                    if can_mount_host {
                        (
                            resolve_host_cwd_candidate(&spec.shared_cwd, None, engine_kind)?,
                            true,
                        )
                    } else {
                        (PathBuf::from(DEFAULT_VIRTUAL_WORKSPACE), false)
                    }
                } else if trimmed.starts_with(&format!("{DEFAULT_VIRTUAL_WORKSPACE}/")) {
                    (normalize_virtual_initial_cwd(explicit)?, false)
                } else if can_mount_host {
                    let candidate =
                        resolve_host_cwd_candidate(&spec.shared_cwd, Some(explicit), engine_kind)?;
                    commit_host_shared_cwd(&spec.shared_cwd, &candidate)?;
                    (candidate, true)
                } else {
                    (normalize_virtual_initial_cwd(explicit)?, false)
                }
            }
        }
    } else {
        let candidate =
            resolve_host_cwd_candidate(&spec.shared_cwd, spec.initial_cwd.as_deref(), engine_kind)?;
        if spec.initial_cwd.is_some() {
            commit_host_shared_cwd(&spec.shared_cwd, &candidate)?;
        }
        (candidate, false)
    };

    let (active_vfs, in_memory_vfs, host_root_norm) = if is_host_vfs {
        let raw_root = spec.shared_cwd.root().to_string_lossy();
        let root_norm = match flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &raw_root) {
            Ok(n) => n,
            Err(err) => {
                tracing::debug!(error = %err, raw_root = %raw_root, "host VFS normalize fallback");
                raw_root.into_owned()
            }
        };
        let vfs_arc: Arc<dyn flm_box::BoxVfs> =
            Arc::new(flm_box::OsBoxVfs::with_virtual_root(&root_norm, &root_norm));
        (vfs_arc, None, Some(root_norm))
    } else {
        let vfs_root = if start_cwd.starts_with(DEFAULT_VIRTUAL_WORKSPACE) {
            PathBuf::from(DEFAULT_VIRTUAL_WORKSPACE)
        } else {
            start_cwd.clone()
        };
        let shared_vfs = flm_box::InMemoryBoxVfs::new(&vfs_root.to_string_lossy());
        if start_cwd != vfs_root {
            let start_cwd_str = start_cwd.to_string_lossy();
            if let Err(err) = flm_box::BoxVfs::create_dir_all(&shared_vfs, &start_cwd_str) {
                tracing::debug!(
                    cwd = %start_cwd_str,
                    error = %err,
                    "InMemoryBoxVfs initial subdir creation skipped"
                );
            }
        }
        let vfs_arc: Arc<dyn flm_box::BoxVfs> = Arc::new(shared_vfs.clone());
        (vfs_arc, Some(shared_vfs), None)
    };

    Ok(ResolvedSessionVfs {
        start_cwd,
        is_host_vfs,
        active_vfs,
        in_memory_vfs,
        host_root_norm,
    })
}

impl ConcurrentTerminalSession {
    /// Opens a new [`ConcurrentTerminalSession`] with direct injection-safe `cwd` initialization (`L181.B`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the requested engine is disallowed or `initial_cwd` is invalid.
    pub fn open(spec: TerminalOpenSpec) -> Result<Self, ChatError> {
        let engine_kind = spec.requested_kind.resolve_engine(
            spec.host_capabilities,
            spec.full_shell,
            spec.anonymous_mode,
            spec.termux_configured,
        )?;
        let kind = spec.requested_kind.persisted_kind();
        let cols = spec.initial_cols.map_or(DEFAULT_PTY_COLS, |c| c.max(1));
        let rows = spec.initial_rows.map_or(DEFAULT_PTY_ROWS, |r| r.max(1));

        let ResolvedSessionVfs {
            start_cwd,
            is_host_vfs,
            active_vfs,
            in_memory_vfs: in_memory_vfs_opt,
            host_root_norm: host_root_norm_opt,
        } = resolve_session_cwd_and_vfs(&spec, engine_kind)?;

        let monty_cancel = Arc::new(AtomicBool::new(false));
        let mut pty_control = PtyLiveControl::default();
        let mut shell_control = SandboxedShellControl::default();
        let mut box_env_vars = BTreeMap::new();
        box_env_vars.insert(
            ENV_KEY_PWD.to_owned(),
            start_cwd.to_string_lossy().into_owned(),
        );

        let managed = match engine_kind {
            TerminalEngineKind::MontyRepl => {
                let repl = if let Some(root_norm) = host_root_norm_opt {
                    MontyReplEngine::open_with_box_vfs(
                        Arc::clone(&active_vfs),
                        root_norm,
                        &start_cwd,
                        None,
                        spec.host_bridge,
                        Arc::clone(&monty_cancel),
                    )
                } else {
                    let mem_vfs = in_memory_vfs_opt
                        .unwrap_or_else(|| flm_box::InMemoryBoxVfs::new(DEFAULT_VIRTUAL_WORKSPACE));
                    MontyReplEngine::open_with_vfs(
                        mem_vfs,
                        &start_cwd,
                        None,
                        spec.host_bridge,
                        Arc::clone(&monty_cancel),
                    )
                }
                .map_err(|err| ChatError::InvalidArgument {
                    reason: err.to_string(),
                })?;
                box_env_vars.clone_from(&repl.env().vars);
                ManagedEngine::MontyRepl(Box::new(repl))
            }
            TerminalEngineKind::FlmBox => {
                let mut flm_box = if let Some(root_norm) = host_root_norm_opt {
                    FlmBoxEngine::with_box_vfs(Arc::clone(&active_vfs), root_norm)
                } else {
                    let mem_vfs = in_memory_vfs_opt
                        .unwrap_or_else(|| flm_box::InMemoryBoxVfs::new(DEFAULT_VIRTUAL_WORKSPACE));
                    FlmBoxEngine::with_shared_vfs(mem_vfs)
                };
                let _applied =
                    flm_box
                        .try_set_cwd(&start_cwd)
                        .map_err(|err| ChatError::InvalidArgument {
                            reason: err.to_string(),
                        })?;
                box_env_vars.clone_from(&flm_box.env().vars);
                ManagedEngine::FlmBox(Box::new(flm_box))
            }
            TerminalEngineKind::PtyHost => {
                let mut pty =
                    PtyHostEngine::with_registry(start_cwd.clone(), spec.registry.clone());
                if spec.initial_cols.is_some() || spec.initial_rows.is_some() {
                    pty.resize(cols, rows).map_err(|err| ChatError::Io {
                        details: err.to_string(),
                    })?;
                }
                pty_control = pty.live_control();
                ManagedEngine::PtyHost(Box::new(pty))
            }
            TerminalEngineKind::SandboxedShell => {
                let shell = SandboxedShellEngine::new(start_cwd.clone());
                shell_control = shell.live_control();
                box_env_vars.extend(shell.env_vars().iter().map(|(k, v)| (k.clone(), v.clone())));
                ManagedEngine::SandboxedShell(Box::new(shell))
            }
            TerminalEngineKind::TermuxBridge => {
                let mut termux = TermuxBridgeEngine::new(start_cwd.clone());
                termux.init().map_err(|err| ChatError::Io {
                    details: err.to_string(),
                })?;
                ManagedEngine::TermuxBridge(Box::new(termux))
            }
        };

        let session = Self {
            id: spec.id,
            kind,
            engine_kind,
            shared_cwd: spec.shared_cwd,
            active_vfs,
            is_host_vfs,
            exec_lock: Mutex::new(Some(managed)),
            live_state: RwLock::new(LiveSessionState {
                cwd: start_cwd,
                scrollback: LogRingBuffer::new(),
                history: VecDeque::with_capacity(MAX_TERMINAL_HISTORY),
                chunks: Vec::new(),
                blocks: Vec::new(),
                repl_vars: BTreeMap::new(),
                box_env_vars,
                next_seq: 1,
            }),
            cols: AtomicU16::new(cols),
            rows: AtomicU16::new(rows),
            pending_resize: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            monty_cancel,
            pty_control,
            shell_control,
            registry: spec.registry,
            store_dir: spec.store_dir,
        };
        session.persist_best_effort();
        Ok(session)
    }

    /// Returns the session [`TerminalId`].
    #[must_use]
    pub const fn id(&self) -> &TerminalId {
        &self.id
    }

    /// Returns the active [`TerminalEngineKind`].
    #[must_use]
    pub const fn engine_kind(&self) -> TerminalEngineKind {
        self.engine_kind
    }

    /// Returns `true` if `close()` has been called on this session.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Returns the current `(cols, rows)` viewport dimensions without blocking on command execution.
    #[must_use]
    pub fn dimensions(&self) -> (u16, u16) {
        (
            self.cols.load(Ordering::Acquire),
            self.rows.load(Ordering::Acquire),
        )
    }

    /// Returns the active session working directory without blocking on command execution.
    #[must_use]
    pub fn cwd(&self) -> PathBuf {
        let guard = match self.live_state.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.cwd.clone()
    }

    /// Updates the session working directory directly without invoking unquoted `cd $cwd` (`L181.B`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `next_cwd` contains `\0`/`\r`/`\n`, is invalid, PTY `cd` fails, or the session is closed.
    pub fn set_cwd(&self, next_cwd: &Path) -> Result<PathBuf, ChatError> {
        if self.is_closed() {
            return Err(ChatError::InvalidArgument {
                reason: format!("terminal session '{}' is closed", self.id),
            });
        }
        let candidate = if self.engine_kind.is_in_process() && !self.is_host_vfs {
            normalize_virtual_initial_cwd(next_cwd)?
        } else {
            resolve_host_cwd_candidate(&self.shared_cwd, Some(next_cwd), self.engine_kind)?
        };
        let applied = {
            let mut exec_guard = match self.exec_lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let Some(ref mut eng) = *exec_guard else {
                return Err(ChatError::InvalidArgument {
                    reason: format!("terminal session '{}' is closed", self.id),
                });
            };
            let res = match eng {
                ManagedEngine::MontyRepl(r) => r.try_set_cwd(&candidate),
                ManagedEngine::FlmBox(b) => b.try_set_cwd(&candidate),
                ManagedEngine::PtyHost(p) => p.try_set_cwd(&candidate),
                ManagedEngine::SandboxedShell(s) => s.try_set_cwd(&candidate),
                ManagedEngine::TermuxBridge(t) => {
                    flm_agent::terminal::validate_terminal_cwd_path(&candidate).map(|()| {
                        TerminalEngine::set_cwd(t.as_mut(), &candidate);
                        candidate
                    })
                }
            };
            drop(exec_guard);
            res.map_err(|err| ChatError::InvalidArgument {
                reason: err.to_string(),
            })?
        };
        if !self.engine_kind.is_in_process() || self.is_host_vfs {
            commit_host_shared_cwd(&self.shared_cwd, &applied)?;
        }
        {
            let mut state = match self.live_state.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            state.cwd.clone_from(&applied);
            state.box_env_vars.insert(
                ENV_KEY_PWD.to_owned(),
                applied.to_string_lossy().into_owned(),
            );
        }
        self.persist_best_effort();
        Ok(applied)
    }

    fn push_live_chunk(&self, is_stderr: bool, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut state = match self.live_state.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let seq = state.next_seq;
        state.next_seq = state.next_seq.saturating_add(1);
        state
            .chunks
            .push(TerminalChunk::plain(seq, text.to_owned(), is_stderr));
    }

    /// Executes `command` preserving exact leading indentation and full structured result fidelity (`L181.B`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the session is closed or engine execution fails.
    pub fn exec(&self, command: &str) -> Result<StructuredTerminalExecOutput, ChatError> {
        if self.is_closed() {
            return Err(ChatError::InvalidArgument {
                reason: format!("terminal session '{}' is closed", self.id),
            });
        }
        let cleaned = strip_single_trailing_newline(command);
        if !cleaned.trim().is_empty() {
            let mut state = match self.live_state.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if state.history.len() >= MAX_TERMINAL_HISTORY {
                let _evicted = state.history.pop_front();
            }
            state.history.push_back(cleaned.to_owned());
        }

        let mut exec_guard = match self.exec_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if self.is_closed() {
            return Err(ChatError::InvalidArgument {
                reason: format!("terminal session '{}' is closed", self.id),
            });
        }
        let Some(ref mut managed) = *exec_guard else {
            return Err(ChatError::InvalidArgument {
                reason: format!("terminal session '{}' is closed", self.id),
            });
        };

        if self.pending_resize.swap(false, Ordering::AcqRel)
            && let ManagedEngine::PtyHost(pty) = managed
        {
            let (c, r) = self.dimensions();
            if let Err(err) = pty.resize(c, r) {
                tracing::debug!(error = %err, "deferred PTY env resize sync warning");
            }
        }

        let wall_start = Instant::now();
        let mut stream_forward = |is_stderr: bool, chunk: &str| {
            self.push_live_chunk(is_stderr, chunk);
        };
        let (block, events, post_cwd, repl_vars_opt, env_vars_opt) = match managed {
            ManagedEngine::MontyRepl(repl) => {
                let blk = repl
                    .exec_streaming(cleaned, &mut stream_forward)
                    .map_err(|e| ChatError::Io {
                        details: e.to_string(),
                    })?;
                let ev = repl.drain_events();
                let cwd = repl.cwd().to_path_buf();
                let vars = repl.session_vars().clone();
                let env_map = repl.env().vars.clone();
                (blk, ev, cwd, Some(vars), Some(env_map))
            }
            ManagedEngine::FlmBox(flm_box) => {
                let blk = flm_box
                    .exec_streaming(cleaned, &mut stream_forward)
                    .map_err(|e| ChatError::Io {
                        details: e.to_string(),
                    })?;
                let ev = flm_box.drain_events();
                let cwd = flm_box.cwd().to_path_buf();
                let env_map = flm_box.env().vars.clone();
                (blk, ev, cwd, None, Some(env_map))
            }
            ManagedEngine::PtyHost(pty) => {
                let blk = pty
                    .exec_streaming(cleaned, &mut stream_forward)
                    .map_err(|e| ChatError::Io {
                        details: e.to_string(),
                    })?;
                let ev = pty.drain_events();
                let cwd = pty.cwd().to_path_buf();
                (blk, ev, cwd, None, None)
            }
            ManagedEngine::SandboxedShell(shell) => {
                let blk = shell
                    .exec_streaming(cleaned, &mut stream_forward)
                    .map_err(|e| ChatError::Io {
                        details: e.to_string(),
                    })?;
                let ev = shell.drain_events();
                let cwd = shell.cwd().to_path_buf();
                let env_map = shell.env_vars().clone();
                (blk, ev, cwd, None, Some(env_map))
            }
            ManagedEngine::TermuxBridge(termux) => {
                let blk = termux
                    .exec_streaming(cleaned, &mut stream_forward)
                    .map_err(|e| ChatError::Io {
                        details: e.to_string(),
                    })?;
                let ev = termux.drain_events();
                let cwd = TerminalEngine::current_cwd(termux.as_ref())
                    .unwrap_or_else(|| self.shared_cwd.get());
                (blk, ev, cwd, None, None)
            }
        };
        drop(exec_guard);

        let wall_ms = match u64::try_from(wall_start.elapsed().as_millis()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u64::MAX,
        };
        let elapsed_ms = block.duration_ms.max(wall_ms);

        for ev in events {
            if let TerminalEvent::CwdChanged { new_cwd } = ev
                && self.engine_kind.is_host_process()
            {
                let normalized =
                    flm_config::security::normalize_shell_path(&new_cwd.to_string_lossy());
                if normalized.exists()
                    && normalized.starts_with(self.shared_cwd.root())
                    && let Err(err) = self.shared_cwd.set(&normalized)
                {
                    tracing::debug!(error = %err, "shared_cwd sync note after CwdChanged");
                }
            }
        }

        let stdout = block.stdout_lossy().into_owned();
        let stderr = block.stderr_lossy().into_owned();
        let exit_code = match block.exit_code {
            Some(val) => val,
            None => EXIT_CODE_OK,
        };
        let diagnostics = block.diagnostics.clone();
        let block_id = block.id.as_u64();

        let structured = StructuredTerminalExecOutput {
            block_id,
            engine: self.engine_kind,
            stdout,
            stderr,
            exit_code,
            elapsed_ms,
            cwd: post_cwd.clone(),
            diagnostics,
        };
        let combined = structured.combined_text();
        let scroll_entry = if combined.is_empty() {
            format!("$ {cleaned}\n")
        } else {
            format!("$ {cleaned}\n{combined}\n")
        };

        {
            let mut state = match self.live_state.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            state.cwd = post_cwd;
            let _written = state.scrollback.append(&scroll_entry);
            state.blocks.push(block);
            if let Some(vars) = repl_vars_opt {
                state.repl_vars = vars;
            }
            if let Some(env_map) = env_vars_opt {
                state.box_env_vars = env_map;
            }
        }
        self.persist_best_effort();
        Ok(structured)
    }

    /// Executes `input` (or delivers `Ctrl+C` if `\x03`) and returns the latest summary [`TerminalChunk`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if execution fails.
    pub fn write_line(&self, input: &str) -> Result<TerminalChunk, ChatError> {
        if input == "\u{3}"
            || (input.contains(CTRL_C_CHAR) && input.trim_matches(CTRL_C_CHAR).is_empty())
        {
            let _interrupted = self.interrupt();
            let state = match self.live_state.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let seq = state.next_seq.saturating_sub(1);
            drop(state);
            return Ok(TerminalChunk::plain(seq, String::new(), true));
        }
        let out = self.exec(input)?;
        let state = match self.live_state.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let seq = state.next_seq.saturating_sub(1);
        drop(state);
        let text = out.combined_text();
        Ok(TerminalChunk {
            seq,
            text,
            is_stderr: out.exit_code != EXIT_CODE_OK,
            stdout: out.stdout,
            stderr: out.stderr,
            exit_code: Some(out.exit_code),
            cwd: Some(out.cwd),
            engine: Some(out.engine),
            diagnostics: out.diagnostics,
        })
    }

    /// Streams incremental [`TerminalChunk`]s with `seq > since_seq` without waiting on `exec` (`L181.B`).
    #[must_use]
    pub fn stream_since(&self, since_seq: u64) -> Vec<TerminalChunk> {
        let state = match self.live_state.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        state
            .chunks
            .iter()
            .filter(|c| c.seq > since_seq)
            .cloned()
            .collect()
    }

    /// Resizes viewport to `(cols, rows)` immediately without blocking on in-flight execution (`L181.B`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if live `TIOCSWINSZ` fails or the session is closed.
    pub fn resize(&self, cols: u16, rows: u16) -> Result<(), ChatError> {
        if self.is_closed() {
            return Err(ChatError::InvalidArgument {
                reason: format!("terminal session '{}' is closed", self.id),
            });
        }
        let safe_cols = cols.max(1);
        let safe_rows = rows.max(1);
        self.cols.store(safe_cols, Ordering::Release);
        self.rows.store(safe_rows, Ordering::Release);

        let applied_live = self
            .pty_control
            .resize_live(safe_cols, safe_rows)
            .map_err(|e| ChatError::Io {
                details: e.to_string(),
            })?;

        match self.exec_lock.try_lock() {
            Ok(mut guard) => {
                if let Some(ManagedEngine::PtyHost(ref mut pty)) = *guard {
                    pty.resize(safe_cols, safe_rows)
                        .map_err(|e| ChatError::Io {
                            details: e.to_string(),
                        })?;
                }
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                if !applied_live || self.engine_kind == TerminalEngineKind::PtyHost {
                    self.pending_resize.store(true, Ordering::Release);
                }
            }
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                let mut guard = poisoned.into_inner();
                if let Some(ManagedEngine::PtyHost(ref mut pty)) = *guard {
                    pty.resize(safe_cols, safe_rows)
                        .map_err(|e| ChatError::Io {
                            details: e.to_string(),
                        })?;
                }
            }
        }
        self.persist_best_effort();
        Ok(())
    }

    /// Delivers atomic `Ctrl+C` (`SIGINT` / `KeyboardInterrupt`) without waiting on `exec` (`L181.B`).
    #[must_use]
    pub fn interrupt(&self) -> bool {
        self.monty_cancel.store(true, Ordering::Release);
        let pty_sent = self.pty_control.interrupt_live();
        let shell_sent = self.shell_control.interrupt_live();
        self.engine_kind == TerminalEngineKind::MontyRepl || pty_sent || shell_sent
    }

    /// Computes context-aware completions over live session variables, env, and VFS without blocking on `exec` (`L181.B`).
    #[must_use]
    pub fn complete_input(&self, line: &str, cursor_byte_pos: usize) -> TerminalCompletionResult {
        let (cwd, repl_vars, env_vars) = {
            let state = match self.live_state.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            (
                state.cwd.clone(),
                state.repl_vars.clone(),
                state.box_env_vars.clone(),
            )
        };
        let cwd_str = cwd.to_string_lossy().into_owned();
        let mut box_env = flm_box::BoxEnv::new(&cwd_str);
        box_env.vars.extend(env_vars);
        if self.engine_kind.is_in_process() {
            complete_terminal_input(
                self.engine_kind,
                line,
                cursor_byte_pos,
                Some(self.active_vfs.as_ref()),
                Some(&box_env),
                &repl_vars,
            )
        } else {
            let os_vfs = flm_box::OsBoxVfs::new(&cwd_str);
            complete_terminal_input(
                self.engine_kind,
                line,
                cursor_byte_pos,
                Some(&os_vfs),
                Some(&box_env),
                &repl_vars,
            )
        }
    }

    /// Closes the session, interrupts any running command, and persists state without blocking (`L181.B`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if durable table persistence fails.
    pub fn close(&self) -> Result<PersistedTerminalSession, ChatError> {
        self.closed.store(true, Ordering::Release);
        self.monty_cancel.store(true, Ordering::Release);
        let _pty_killed = self.pty_control.terminate_live(&self.registry);
        let _shell_killed = self.shell_control.terminate_live();

        match self.exec_lock.try_lock() {
            Ok(mut guard) => {
                let _dropped = guard.take();
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                tracing::debug!(
                    session_id = self.id.as_str(),
                    "TerminalSessionHandle::close deferred engine drop until interrupted command unwinds"
                );
            }
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                let _dropped = poisoned.into_inner().take();
            }
        }

        let snapshot = self.to_persisted();
        if let Some(ref dir) = self.store_dir {
            save_terminal_session_to_table(dir, &snapshot)?;
        }
        Ok(snapshot)
    }

    fn to_persisted(&self) -> PersistedTerminalSession {
        let (cols, rows) = self.dimensions();
        let state = match self.live_state.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let cwd = state.cwd.clone();
        let history: Vec<String> = state.history.iter().cloned().collect();
        let scrollback = state.scrollback.latest_tail();
        drop(state);
        PersistedTerminalSession {
            id: self.id.clone(),
            kind: self.kind,
            cwd,
            cols,
            rows,
            history,
            scrollback,
            share_with_agent: true,
        }
    }

    fn persist_best_effort(&self) {
        if let Some(ref dir) = self.store_dir
            && let Err(err) = save_terminal_session_to_table(dir, &self.to_persisted())
        {
            tracing::warn!("terminal session persistence warning: {err}");
        }
    }
}

/// Non-blocking global/app terminal session map holding brief locks only to clone `Arc` handles (`L181.B`).
#[derive(Debug, Default)]
pub struct TerminalSessionRegistry {
    sessions: Mutex<HashMap<TerminalId, Arc<ConcurrentTerminalSession>>>,
}

impl TerminalSessionRegistry {
    /// Creates an empty [`TerminalSessionRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Inserts a newly opened session and returns its shared [`Arc`] handle.
    pub fn insert(&self, session: ConcurrentTerminalSession) -> Arc<ConcurrentTerminalSession> {
        let id = session.id().clone();
        let arc = Arc::new(session);
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(id, Arc::clone(&arc));
        drop(guard);
        arc
    }

    /// Clones the [`Arc<ConcurrentTerminalSession>`] for `id` and immediately releases the map lock.
    #[must_use]
    pub fn get(&self, id: &TerminalId) -> Option<Arc<ConcurrentTerminalSession>> {
        let guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(id).cloned()
    }

    /// Removes and returns the [`Arc<ConcurrentTerminalSession>`] for `id`, releasing the map lock before teardown.
    #[must_use]
    pub fn remove(&self, id: &TerminalId) -> Option<Arc<ConcurrentTerminalSession>> {
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.remove(id)
    }

    /// Drains all tracked sessions under a brief lock and closes each session outside the map lock.
    pub fn close_and_clear_all(&self) {
        let drained: Vec<(TerminalId, Arc<ConcurrentTerminalSession>)> = {
            let mut guard = match self.sessions.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let items: Vec<(TerminalId, Arc<ConcurrentTerminalSession>)> = guard.drain().collect();
            guard.shrink_to_fit();
            items
        };
        for (term_id, session) in drained {
            if let Err(err) = session.close() {
                tracing::debug!(
                    terminal_id = %term_id.as_str(),
                    error = %err,
                    "terminal session close note during reset/shutdown"
                );
            }
        }
    }

    /// Returns the number of currently registered active sessions.
    #[must_use]
    pub fn len(&self) -> usize {
        let guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.len()
    }

    /// Returns `true` if no terminal sessions are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_host_cwd_path_handles_vfs_and_verbatim_windows_drives() {
        assert_eq!(
            normalize_host_cwd_path(Path::new("/C:/Projects/flm/workspace")),
            PathBuf::from("C:/Projects/flm/workspace")
        );
        assert_eq!(
            normalize_host_cwd_path(Path::new(r"\\?\C:\Projects\flm\workspace")),
            PathBuf::from(r"C:\Projects\flm\workspace")
        );
        assert_eq!(
            normalize_host_cwd_path(Path::new("/C:")),
            PathBuf::from("C:/")
        );
        assert_eq!(
            normalize_host_cwd_path(Path::new("/workspace/project")),
            PathBuf::from("/workspace/project")
        );
    }
}

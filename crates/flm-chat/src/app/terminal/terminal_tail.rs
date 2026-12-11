//! Submodule `terminal_tail` extracted from `terminal.rs` (`L113.B`).

pub(super) use super::*;

static TERMINAL_TABLE_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
static TABLE_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn table_io_mutex() -> &'static std::sync::Mutex<()> {
    TERMINAL_TABLE_LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

/// Cloneable controller for interrupting any active subprocess or PTY inside a [`UserTerminalSession`].
#[derive(Debug, Clone, Default)]
pub struct TerminalSessionInterruptor {
    handles: Arc<std::sync::Mutex<Vec<flm_agent::terminal::EngineInterruptHandle>>>,
}

impl TerminalSessionInterruptor {
    /// Registers an engine interrupt handle with this session interruptor.
    pub fn register(&self, handle: flm_agent::terminal::EngineInterruptHandle) {
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(handle);
    }

    /// Signals cancellation to all registered engines, returning `true` if any active process was signalled.
    #[must_use]
    pub fn interrupt_all(&self) -> bool {
        let snapshot: Vec<flm_agent::terminal::EngineInterruptHandle> = match self.handles.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let mut any = false;
        for handle in &snapshot {
            if handle.interrupt() {
                any = true;
            }
        }
        any
    }
}

/// Saves a [`PersistedTerminalSession`] atomically into `TABLE_TERMINAL_SESSIONS` in `store_dir`.
///
/// Serializes concurrent multi-tab updates with a process-wide mutex and replaces the JSON table
/// via a unique sibling temporary file + atomic rename so readers never observe torn files.
///
/// # Errors
/// Returns [`ChatError::Store`] if serialization or file write fails.
pub fn save_terminal_session_to_table(
    store_dir: &Path,
    session: &PersistedTerminalSession,
) -> Result<(), ChatError> {
    let guard = match table_io_mutex().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    std::fs::create_dir_all(store_dir).map_err(|e| ChatError::Store {
        details: format!("failed to create terminal store dir: {e}"),
    })?;
    let path = table_file_path(store_dir);
    let mut map: HashMap<String, PersistedTerminalSession> = if path.exists() {
        let raw = match std::fs::read_to_string(&path) {
            Ok(content) => content,
            Err(e) => {
                tracing::warn!("failed to read table file '{}': {e}", path.display());
                String::new()
            }
        };
        match serde_json::from_str(&raw) {
            Ok(parsed) => parsed,
            Err(e) => {
                tracing::warn!("failed to parse table file '{}': {e}", path.display());
                HashMap::new()
            }
        }
    } else {
        HashMap::new()
    };
    map.insert(session.id.as_str().to_owned(), session.clone());
    let serialized = serde_json::to_string(&map).map_err(|e| ChatError::Store {
        details: format!("failed to serialize TABLE_TERMINAL_SESSIONS: {e}"),
    })?;
    let seq = TABLE_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = store_dir.join(format!(
        ".{TABLE_TERMINAL_SESSIONS}.{}.{seq}.tmp",
        std::process::id()
    ));
    std::fs::write(&tmp_path, serialized).map_err(|e| ChatError::Store {
        details: format!("failed to write temporary TABLE_TERMINAL_SESSIONS: {e}"),
    })?;
    if let Err(rename_err) = std::fs::rename(&tmp_path, &path) {
        if let Err(rm_err) = std::fs::remove_file(&tmp_path) {
            tracing::debug!(error = %rm_err, "cleanup of temporary terminal table file note");
        }
        drop(guard);
        return Err(ChatError::Store {
            details: format!("failed to rename TABLE_TERMINAL_SESSIONS: {rename_err}"),
        });
    }
    drop(guard);
    Ok(())
}

/// Loads a [`PersistedTerminalSession`] by [`TerminalId`] from `TABLE_TERMINAL_SESSIONS` in `store_dir`.
///
/// # Errors
/// Returns [`ChatError::Store`] if the session does not exist.
pub fn load_terminal_session_from_table(
    store_dir: &Path,
    id: &TerminalId,
) -> Result<PersistedTerminalSession, ChatError> {
    let guard = match table_io_mutex().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let path = table_file_path(store_dir);
    let raw = std::fs::read_to_string(&path).map_err(|e| ChatError::Store {
        details: format!("failed to read TABLE_TERMINAL_SESSIONS: {e}"),
    })?;
    drop(guard);
    let mut map: HashMap<String, PersistedTerminalSession> =
        serde_json::from_str(&raw).map_err(|e| ChatError::Store {
            details: format!("failed to parse TABLE_TERMINAL_SESSIONS: {e}"),
        })?;
    map.remove(id.as_str()).ok_or_else(|| ChatError::Store {
        details: format!("terminal_session '{}' not found", id.as_str()),
    })
}

/// Computes the default [`flm_agent::terminal::TerminalEngineKind`] for a platform capability profile (`L92.A.3`, `L92.E.1`).
#[must_use]
pub const fn select_default_terminal_engine(
    host: flm_agent::HostCapabilities,
    full_shell: bool,
    anonymous_mode: bool,
    kind: TerminalKind,
) -> flm_agent::terminal::TerminalEngineKind {
    if !anonymous_mode
        && host.has_native_subprocess
        && matches!(host.target_family, flm_agent::TargetFamily::Android)
    {
        return match kind {
            TerminalKind::Bash => flm_agent::terminal::TerminalEngineKind::TermuxBridge,
            TerminalKind::Python => flm_agent::terminal::TerminalEngineKind::MontyRepl,
        };
    }
    let no_subprocess = anonymous_mode
        || !host.has_native_subprocess
        || matches!(
            host.target_family,
            flm_agent::TargetFamily::Ios
                | flm_agent::TargetFamily::WebWasm
                | flm_agent::TargetFamily::Android
        );
    if no_subprocess {
        match kind {
            TerminalKind::Bash => flm_agent::terminal::TerminalEngineKind::FlmBox,
            TerminalKind::Python => flm_agent::terminal::TerminalEngineKind::MontyRepl,
        }
    } else if matches!(kind, TerminalKind::Python) {
        flm_agent::terminal::TerminalEngineKind::MontyRepl
    } else if full_shell {
        flm_agent::terminal::TerminalEngineKind::PtyHost
    } else {
        flm_agent::terminal::TerminalEngineKind::SandboxedShell
    }
}

/// Returns all allowed [`flm_agent::terminal::TerminalEngineKind`]s for the given platform and privacy mode (`L92.E.1`).
#[must_use]
pub fn available_terminal_engines(
    host: flm_agent::HostCapabilities,
    full_shell: bool,
    anonymous_mode: bool,
) -> Vec<flm_agent::terminal::TerminalEngineKind> {
    if !anonymous_mode
        && host.has_native_subprocess
        && matches!(host.target_family, flm_agent::TargetFamily::Android)
    {
        return vec![
            flm_agent::terminal::TerminalEngineKind::FlmBox,
            flm_agent::terminal::TerminalEngineKind::MontyRepl,
            flm_agent::terminal::TerminalEngineKind::SandboxedShell,
            flm_agent::terminal::TerminalEngineKind::TermuxBridge,
        ];
    }
    let no_subprocess = anonymous_mode
        || !host.has_native_subprocess
        || matches!(
            host.target_family,
            flm_agent::TargetFamily::Ios
                | flm_agent::TargetFamily::WebWasm
                | flm_agent::TargetFamily::Android
        );
    if no_subprocess {
        vec![
            flm_agent::terminal::TerminalEngineKind::FlmBox,
            flm_agent::terminal::TerminalEngineKind::MontyRepl,
        ]
    } else if full_shell {
        vec![
            flm_agent::terminal::TerminalEngineKind::FlmBox,
            flm_agent::terminal::TerminalEngineKind::MontyRepl,
            flm_agent::terminal::TerminalEngineKind::SandboxedShell,
            flm_agent::terminal::TerminalEngineKind::PtyHost,
        ]
    } else {
        vec![
            flm_agent::terminal::TerminalEngineKind::FlmBox,
            flm_agent::terminal::TerminalEngineKind::MontyRepl,
            flm_agent::terminal::TerminalEngineKind::SandboxedShell,
        ]
    }
}

/// Default broadcast channel capacity for [`TerminalSessionHub`] live events (`L92.B.1`).
pub const DEFAULT_TERMINAL_HUB_EVENT_CAPACITY: usize = 512;

/// Default session ID created by [`TerminalSessionHub`] (`L92.B.1`).
pub const DEFAULT_WORKSPACE_TERMINAL_ID: &str = "workspace_default";

pub(super) type CancellationHookMap =
    HashMap<flm_agent::CommandBlockId, Arc<dyn Fn() + Send + Sync + 'static>>;

/// Bridge trait connecting live FFI/UI terminal sessions (including `LiveVt100` PTYs)
/// to [`TerminalSessionHub`] so `terminal_read` and `terminal_send_input` inspect and drive them.
pub trait LiveTerminalSessionBridge: Send + Sync {
    /// Returns shared user/live terminal command blocks (including live `VT100` viewport snapshots).
    fn shared_blocks(&self) -> Vec<flm_agent::TerminalCommandBlock>;

    /// Delivers `stdin_text` and/or `signal` to an active shared live `VT100` PTY session, if open.
    ///
    /// # Errors
    /// Returns [`flm_agent::terminal::TerminalError`] if writing or signalling the PTY fails.
    fn send_live_input(
        &self,
        stdin_text: Option<&str>,
        signal: Option<flm_agent::TerminalControlSignal>,
    ) -> Result<Option<flm_agent::TerminalSendInputOutcome>, flm_agent::terminal::TerminalError>;
}

/// Multiplexed workspace terminal hub implementing [`flm_agent::TerminalExecutionSink`] (`L92.B.1`).
///
/// Mirrors every `ShellTool` (`TerminalExecutionOrigin::AgentShell`), `PythonTool`
/// (`TerminalExecutionOrigin::AgentPython`), and user shell command (`TerminalExecutionOrigin::UserInteractive`)
/// into structured [`flm_agent::TerminalCommandBlock`]s, scrollback ring buffers, and real-time
/// [`crate::events::ChatEvent`] streams (`TerminalBlockStarted`, `TerminalOutputDelta`, `TerminalBlockFinished`).
pub struct TerminalSessionHub {
    pub(super) shared_cwd: SharedWorkspaceCwd,
    pub(super) active_session: Arc<RwLock<UserTerminalSession>>,
    pub(super) blocks: Arc<RwLock<Vec<flm_agent::TerminalCommandBlock>>>,
    pub(super) live_bridge: Arc<RwLock<Option<Arc<dyn LiveTerminalSessionBridge>>>>,
    pub(super) next_block_id: std::sync::atomic::AtomicU64,
    pub(super) next_seq: std::sync::atomic::AtomicU64,
    pub(super) share_with_agent: std::sync::atomic::AtomicBool,
    pub(super) last_agent_seen_block_id: std::sync::atomic::AtomicU64,
    pub(super) cancellation_hooks: Arc<RwLock<CancellationHookMap>>,
    pub(super) event_listeners:
        Arc<RwLock<Vec<tokio::sync::mpsc::Sender<crate::events::ChatEvent>>>>,
    pub(super) broadcast_tx: tokio::sync::broadcast::Sender<crate::events::ChatEvent>,
}

impl std::fmt::Debug for TerminalSessionHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TerminalSessionHub")
            .field("cwd", &self.shared_cwd.get())
            .field("block_count", &self.blocks().len())
            .field("share_with_agent", &self.is_shared_with_agent())
            .finish_non_exhaustive()
    }
}

impl TerminalSessionHub {
    /// Creates a new [`TerminalSessionHub`] bound to `shared_cwd` and optional `store_dir`.
    #[must_use]
    pub fn new(shared_cwd: SharedWorkspaceCwd, store_dir: Option<PathBuf>) -> Self {
        let session = UserTerminalSession::open(
            TerminalId::new(DEFAULT_WORKSPACE_TERMINAL_ID),
            TerminalKind::Bash,
            shared_cwd.clone(),
            store_dir,
        );
        let (broadcast_tx, _rx) =
            tokio::sync::broadcast::channel(DEFAULT_TERMINAL_HUB_EVENT_CAPACITY);
        Self {
            shared_cwd,
            active_session: Arc::new(RwLock::new(session)),
            blocks: Arc::new(RwLock::new(Vec::new())),
            live_bridge: Arc::new(RwLock::new(None)),
            next_block_id: std::sync::atomic::AtomicU64::new(1),
            next_seq: std::sync::atomic::AtomicU64::new(1),
            share_with_agent: std::sync::atomic::AtomicBool::new(true),
            last_agent_seen_block_id: std::sync::atomic::AtomicU64::new(0),
            cancellation_hooks: Arc::new(RwLock::new(HashMap::new())),
            event_listeners: Arc::new(RwLock::new(Vec::new())),
            broadcast_tx,
        }
    }

    /// Attaches or clears the [`LiveTerminalSessionBridge`] exposing active FFI/VT100 sessions to agent tools.
    pub fn set_live_bridge(&self, bridge: Option<Arc<dyn LiveTerminalSessionBridge>>) {
        match self.live_bridge.write() {
            Ok(mut g) => *g = bridge,
            Err(poisoned) => *poisoned.into_inner() = bridge,
        }
    }

    /// Returns whether this terminal session is shared with the agent (`share_with_agent: bool`, `L92.C.1`).
    #[must_use]
    pub fn is_shared_with_agent(&self) -> bool {
        self.share_with_agent
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Sets the `share_with_agent: bool` privacy gate for this terminal session (`L92.C.1`).
    pub fn set_share_with_agent(&self, shared: bool) {
        self.share_with_agent
            .store(shared, std::sync::atomic::Ordering::SeqCst);
    }

    /// Creates a [`TerminalSessionHub`] rooted at the current process working directory.
    #[must_use]
    pub fn with_default_workspace() -> Self {
        let root = match std::env::current_dir() {
            Ok(dir) => dir,
            Err(err) => {
                tracing::warn!("failed to read current_dir ({err}); falling back to '.'");
                PathBuf::from(".")
            }
        };
        Self::new(SharedWorkspaceCwd::new(root), None)
    }

    /// Returns the shared workspace working directory handle.
    #[must_use]
    pub const fn shared_cwd(&self) -> &SharedWorkspaceCwd {
        &self.shared_cwd
    }

    /// Returns the active [`UserTerminalSession`] handle.
    #[must_use]
    pub fn active_session(&self) -> Arc<RwLock<UserTerminalSession>> {
        Arc::clone(&self.active_session)
    }

    /// Returns a snapshot of all [`flm_agent::TerminalCommandBlock`]s recorded in the session,
    /// including any shared FFI / live `VT100` blocks reported by [`LiveTerminalSessionBridge`].
    #[must_use]
    pub fn blocks(&self) -> Vec<flm_agent::TerminalCommandBlock> {
        let mut all = match self.blocks.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        if self.is_shared_with_agent() {
            let bridge_opt = match self.live_bridge.read() {
                Ok(g) => g.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            };
            if let Some(bridge) = bridge_opt {
                all.extend(bridge.shared_blocks());
            }
        }
        all
    }

    /// Looks up a specific [`flm_agent::TerminalCommandBlock`] by its [`flm_agent::CommandBlockId`].
    #[must_use]
    pub fn block(
        &self,
        block_id: flm_agent::CommandBlockId,
    ) -> Option<flm_agent::TerminalCommandBlock> {
        {
            let guard = match self.blocks.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(found) = guard.iter().find(|b| b.id == block_id) {
                return Some(found.clone());
            }
        }
        if self.is_shared_with_agent() {
            let bridge_opt = match self.live_bridge.read() {
                Ok(g) => g.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            };
            if let Some(bridge) = bridge_opt {
                return bridge
                    .shared_blocks()
                    .into_iter()
                    .find(|b| b.id == block_id);
            }
        }
        None
    }

    /// Returns the combined scrollback text from the active [`UserTerminalSession`].
    #[must_use]
    pub fn scrollback_text(&self) -> String {
        match self.active_session.read() {
            Ok(session) => session.scrollback_text(),
            Err(poisoned) => poisoned.into_inner().scrollback_text(),
        }
    }

    /// Registers an `mpsc::Sender<ChatEvent>` listener (such as an active turn stream) to receive
    /// live `TerminalBlockStarted`, `TerminalOutputDelta`, and `TerminalBlockFinished` events.
    pub fn register_event_listener(&self, tx: tokio::sync::mpsc::Sender<crate::events::ChatEvent>) {
        let mut guard = match self.event_listeners.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|existing| !existing.is_closed());
        guard.push(tx);
    }

    /// Unregisters an `mpsc::Sender<ChatEvent>` listener when a turn completes.
    pub fn unregister_event_listener(
        &self,
        target_tx: &tokio::sync::mpsc::Sender<crate::events::ChatEvent>,
    ) {
        let mut guard = match self.event_listeners.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|tx| !tx.same_channel(target_tx));
    }

    /// Subscribes to the live broadcast stream of terminal [`crate::events::ChatEvent`]s.
    #[must_use]
    pub fn subscribe_events(&self) -> tokio::sync::broadcast::Receiver<crate::events::ChatEvent> {
        self.broadcast_tx.subscribe()
    }

    /// Executes a user shell command in the shared working directory while recording a structured
    /// [`flm_agent::TerminalCommandBlock`] with [`flm_agent::TerminalExecutionOrigin::UserInteractive`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if command execution fails.
    pub fn execute_user_command(
        &self,
        command: &str,
    ) -> Result<flm_agent::CommandBlockId, ChatError> {
        use flm_agent::TerminalExecutionSink;
        let start_inst = std::time::Instant::now();
        let start_cwd = self.shared_cwd.get();
        let block_id = self.begin_block(
            flm_agent::TerminalExecutionOrigin::UserInteractive,
            flm_agent::terminal::TerminalEngineKind::SandboxedShell,
            command,
            &start_cwd,
        );
        let (output, is_stderr) = run_shell_tracking_cwd(&self.shared_cwd, command)?;
        if !output.is_empty() {
            self.append_chunk(block_id, &output, is_stderr);
        }
        let elapsed_ms = match u64::try_from(start_inst.elapsed().as_millis()) {
            Ok(ms) => ms,
            Err(e) => {
                tracing::debug!("elapsed millis conversion fallback: {e}");
                1
            }
        };
        let status = if is_stderr {
            flm_agent::TerminalBlockStatus::Failed { exit_code: 1 }
        } else {
            flm_agent::TerminalBlockStatus::Succeeded
        };
        let end_cwd = self.shared_cwd.get();
        self.finish_block(block_id, status, Some(elapsed_ms), &end_cwd);
        Ok(block_id)
    }

    pub(super) fn emit_chat_event(&self, event: &crate::events::ChatEvent) {
        match self.broadcast_tx.send(event.clone()) {
            Ok(receiver_count) => {
                tracing::trace!(receiver_count, "broadcast terminal event");
            }
            Err(e) => {
                tracing::debug!("no active receivers for terminal broadcast event: {e}");
            }
        }
        let mut guard = match self.event_listeners.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|tx| match tx.try_send(event.clone()) {
            Ok(()) | Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => true,
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => false,
        });
    }
}

//! Execution sink trait and stateful `UserTerminalSession` for live terminal mirroring and bidirectional agent tools (`L92.B.1`, `L92.C.1`, `L92.C.2`).

use std::{
    collections::HashMap,
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use flm_common::terminal::TerminalEngineKind;
use serde::{Deserialize, Serialize};

use super::{
    TerminalEngine,
    block::{CommandBlockId, TerminalBlockStatus, TerminalCommandBlock, TerminalExecutionOrigin},
    create_engine_with_cwd,
    error::TerminalError,
    slicer::TerminalTracebackSlicer,
};

/// Default identifier for the primary workspace terminal session.
pub const DEFAULT_TERMINAL_SESSION_ID: &str = "workspace_default";

const SIGNAL_SIGINT: &str = "SIGINT";
const SIGNAL_SIGTERM: &str = "SIGTERM";
const SIGNAL_SIGKILL: &str = "SIGKILL";
const SIGNAL_EOF: &str = "EOF";

/// Control signal or EOF marker sent via `terminal_send_input` (`L92.C.1`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
pub enum TerminalControlSignal {
    /// Interrupt signal (`SIGINT` / `Ctrl-C`).
    #[serde(rename = "SIGINT", alias = "sigint", alias = "int", alias = "ctrl_c")]
    SigInt,
    /// Graceful termination signal (`SIGTERM`).
    #[serde(rename = "SIGTERM", alias = "sigterm", alias = "term")]
    SigTerm,
    /// Immediate kill signal (`SIGKILL`).
    #[serde(rename = "SIGKILL", alias = "sigkill", alias = "kill")]
    SigKill,
    /// End-of-transmission marker (`EOF` / `Ctrl-D`).
    #[serde(rename = "EOF", alias = "eof", alias = "ctrl_d")]
    Eof,
}

impl TerminalControlSignal {
    /// Returns the canonical uppercase wire identifier for this signal.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SigInt => SIGNAL_SIGINT,
            Self::SigTerm => SIGNAL_SIGTERM,
            Self::SigKill => SIGNAL_SIGKILL,
            Self::Eof => SIGNAL_EOF,
        }
    }

    /// Returns the standard POSIX exit code corresponding to this signal.
    #[must_use]
    pub const fn signal_exit_code(self) -> i32 {
        match self {
            Self::SigInt => 130,
            Self::SigTerm => 143,
            Self::SigKill => 137,
            Self::Eof => 0,
        }
    }
}

impl fmt::Display for TerminalControlSignal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TerminalControlSignal {
    type Err = TerminalError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "SIGINT" | "INT" | "CTRL_C" | "CTRL-C" => Ok(Self::SigInt),
            "SIGTERM" | "TERM" => Ok(Self::SigTerm),
            "SIGKILL" | "KILL" => Ok(Self::SigKill),
            "EOF" | "CTRL_D" | "CTRL-D" => Ok(Self::Eof),
            other => Err(TerminalError::ExecutionFailed(format!(
                "unsupported terminal control signal: '{other}'"
            ))),
        }
    }
}

/// Outcome returned when sending stdin text or control signals to a terminal block (`L92.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TerminalSendInputOutcome {
    /// Target block ID that received the input or signal.
    pub block_id: Option<u64>,
    /// Number of stdin bytes written.
    pub sent_bytes: usize,
    /// Canonical control signal delivered (`SIGINT`, `SIGTERM`, `SIGKILL`, `EOF`), if any.
    pub signal_sent: Option<String>,
    /// Updated block lifecycle status after delivering the input or signal.
    pub block_status: Option<String>,
    /// Whether the input/signal was delivered to the terminal session.
    pub delivered: bool,
}

/// Interface for mirroring running tool command blocks and bidirectional agent terminal access (`L92.B.1`, `L92.C.1`, `L92.C.2`).
pub trait TerminalExecutionSink: Send + Sync + fmt::Debug {
    /// Opens a new command execution block.
    fn begin_block(
        &self,
        origin: TerminalExecutionOrigin,
        engine: TerminalEngineKind,
        command: &str,
        cwd: &Path,
    ) -> CommandBlockId;

    /// Appends an incremental stdout/stderr output chunk to the active command block.
    fn append_chunk(&self, block_id: CommandBlockId, text: &str, is_stderr: bool);

    /// Finalizes a command block with its completion status, duration, and resulting working directory.
    fn finish_block(
        &self,
        block_id: CommandBlockId,
        status: TerminalBlockStatus,
        duration_ms: Option<u64>,
        cwd_end: &Path,
    );

    /// Registers a cancellation hook that can interrupt the command execution early.
    fn register_cancellation_hook(
        &self,
        _block_id: CommandBlockId,
        _hook: Arc<dyn Fn() + Send + Sync>,
    ) {
    }

    /// Requests interruption of an in-flight command block.
    fn interrupt_block(&self, _block_id: CommandBlockId) -> bool {
        false
    }

    /// Returns the terminal session identifier (`L92.C.1`).
    fn session_id(&self) -> &str {
        DEFAULT_TERMINAL_SESSION_ID
    }

    /// Returns `true` when the user has enabled sharing this terminal session with the agent (`L92.C.1`, `L92.C.2`).
    fn is_shared_with_agent(&self) -> bool {
        true
    }

    /// Updates the per-session `share_with_agent` privacy toggle (`L92.C.1`, `L92.C.2`).
    fn set_share_with_agent(&self, _share: bool) {}

    /// Returns the current working directory of the terminal session (`L92.C.1`, `L92.C.2`).
    fn current_cwd(&self) -> PathBuf {
        PathBuf::from(".")
    }

    /// Updates the current working directory of the terminal session (`L92.C.1`, `L92.C.2`).
    fn set_current_cwd(&self, _cwd: PathBuf) {}

    /// Returns all recorded [`TerminalCommandBlock`]s in chronological order (`L92.C.1`, `L92.C.2`).
    fn blocks(&self) -> Vec<TerminalCommandBlock> {
        Vec::new()
    }

    /// Looks up a single [`TerminalCommandBlock`] by its [`CommandBlockId`] (`L92.C.1`).
    fn block(&self, block_id: CommandBlockId) -> Option<TerminalCommandBlock> {
        self.blocks().into_iter().find(|b| b.id == block_id)
    }

    /// Returns the watermark `CommandBlockId` already summarized or consumed by a prior assistant turn (`L92.C.2`).
    fn last_agent_seen_block_id(&self) -> u64 {
        0
    }

    /// Advances the watermark `CommandBlockId` after an assistant turn digests recent terminal activity (`L92.C.2`).
    fn advance_agent_seen_block_id(&self, _block_id: u64) {}

    /// Executes a command or Python snippet visibly inside the terminal session under `engine` (`L92.C.1`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if engine initialization or execution fails.
    fn exec_in_terminal(
        &self,
        origin: TerminalExecutionOrigin,
        engine: TerminalEngineKind,
        command: &str,
        cwd: Option<&Path>,
    ) -> Result<TerminalCommandBlock, TerminalError> {
        let effective_cwd = cwd.map_or_else(|| self.current_cwd(), Path::to_path_buf);
        let block_id = self.begin_block(origin.clone(), engine, command, &effective_cwd);
        let mut eng = create_engine_with_cwd(engine, &effective_cwd);
        eng.init()?;
        let executed = eng.exec(command)?;
        let stdout_str = executed.stdout_lossy().into_owned();
        let stderr_str = executed.stderr_lossy().into_owned();
        if !stdout_str.is_empty() {
            self.append_chunk(block_id, &stdout_str, false);
        }
        if !stderr_str.is_empty() {
            self.append_chunk(block_id, &stderr_str, true);
        }
        let status = match executed.exit_code {
            Some(0) => TerminalBlockStatus::Succeeded,
            Some(code) => TerminalBlockStatus::Failed { exit_code: code },
            None => TerminalBlockStatus::Running,
        };
        self.finish_block(block_id, status, Some(executed.duration_ms), &effective_cwd);
        Ok(self.block(block_id).unwrap_or_else(|| {
            TerminalCommandBlock::new(
                block_id,
                engine,
                command,
                origin,
                (executed.started_at, executed.duration_ms),
                (executed.stdout_bytes, executed.stderr_bytes),
                (executed.exit_code, executed.diagnostics),
            )
        }))
    }

    /// Sends stdin text or a [`TerminalControlSignal`] to a running block or active PTY (`L92.C.1`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if the target block is missing or signal delivery fails.
    fn send_terminal_input(
        &self,
        block_id: Option<CommandBlockId>,
        stdin_text: Option<&str>,
        signal: Option<TerminalControlSignal>,
    ) -> Result<TerminalSendInputOutcome, TerminalError> {
        let resolved_id = block_id.or_else(|| self.blocks().last().map(|b| b.id));
        if let Some(id) = resolved_id
            && let Some(text) = stdin_text
            && !text.is_empty()
        {
            self.append_chunk(id, text, false);
            #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
            {
                let delivered = crate::tools::shell::deliver_stdin_to_active_shell(None, text);
                if !delivered {
                    tracing::trace!("delivered stdin to block; no active shell process registered");
                }
            }
        }
        let status_str = if let Some(sig) = signal
            && let Some(id) = resolved_id
        {
            let interrupted = self.interrupt_block(id);
            if !interrupted {
                tracing::trace!(block_id = %id, "no cancellation hook registered for interrupted block");
            }
            let new_status = match sig {
                TerminalControlSignal::SigInt
                | TerminalControlSignal::SigTerm
                | TerminalControlSignal::SigKill => TerminalBlockStatus::Cancelled,
                TerminalControlSignal::Eof => TerminalBlockStatus::Succeeded,
            };
            let cwd = self.current_cwd();
            self.finish_block(id, new_status, None, &cwd);
            Some(match new_status {
                TerminalBlockStatus::Cancelled => "cancelled".to_owned(),
                TerminalBlockStatus::Succeeded => "succeeded".to_owned(),
                TerminalBlockStatus::Running => "running".to_owned(),
                TerminalBlockStatus::Failed { .. } => "failed".to_owned(),
            })
        } else {
            Some("running".to_owned())
        };
        Ok(TerminalSendInputOutcome {
            block_id: resolved_id.map(CommandBlockId::as_u64),
            sent_bytes: stdin_text.map_or(0, str::len),
            signal_sent: signal.map(|s| s.as_str().to_owned()),
            block_status: status_str,
            delivered: true,
        })
    }
}

type CancellationMap = HashMap<CommandBlockId, Arc<dyn Fn() + Send + Sync>>;

/// Stateful multi-engine user terminal session (`FlmBox`, `MontyRepl`, `SandboxedShell`, `PtyHost`).
///
/// Enforces the `share_with_agent` privacy gate and records structured `TerminalCommandBlock` history (`L92.C.1`, `L92.C.2`).
pub struct UserTerminalSession {
    session_id: String,
    share_with_agent: AtomicBool,
    default_engine: RwLock<TerminalEngineKind>,
    cols: AtomicU64,
    rows: AtomicU64,
    cwd: RwLock<PathBuf>,
    blocks: RwLock<Vec<TerminalCommandBlock>>,
    next_block_id: AtomicU64,
    last_agent_seen_block_id: AtomicU64,
    shared_vfs: flm_box::InMemoryBoxVfs,
    engines: Mutex<HashMap<TerminalEngineKind, Box<dyn TerminalEngine>>>,
    registry: super::pty_host::ProcessGroupRegistry,
    cancellation_hooks: RwLock<CancellationMap>,
    stdin_buffer: RwLock<Vec<(Option<CommandBlockId>, String)>>,
}

impl fmt::Debug for UserTerminalSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UserTerminalSession")
            .field("session_id", &self.session_id)
            .field("share_with_agent", &self.is_shared_with_agent())
            .field("default_engine", &self.default_engine_kind())
            .field("cwd", &self.current_cwd())
            .field("block_count", &self.blocks().len())
            .finish_non_exhaustive()
    }
}

impl Default for UserTerminalSession {
    fn default() -> Self {
        Self::new()
    }
}

impl UserTerminalSession {
    /// Creates a new [`UserTerminalSession`] with `share_with_agent = true`.
    #[must_use]
    pub fn new() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "Failed to read current_dir in UserTerminalSession::new; defaulting to /workspace");
            PathBuf::from("/workspace")
        });
        Self::with_cwd(cwd)
    }

    /// Creates a new [`UserTerminalSession`] rooted at `cwd`.
    #[must_use]
    pub fn with_cwd(cwd: impl Into<PathBuf>) -> Self {
        Self::with_id_and_cwd(DEFAULT_TERMINAL_SESSION_ID, cwd)
    }

    /// Creates a new [`UserTerminalSession`] with explicit `session_id` and `cwd`.
    #[must_use]
    pub fn with_id_and_cwd(session_id: impl Into<String>, cwd: impl Into<PathBuf>) -> Self {
        let host = crate::host_capabilities::HostCapabilities::for_current_platform();
        let default_eng = if host.has_native_subprocess {
            TerminalEngineKind::SandboxedShell
        } else {
            TerminalEngineKind::FlmBox
        };
        Self {
            session_id: session_id.into(),
            share_with_agent: AtomicBool::new(true),
            default_engine: RwLock::new(default_eng),
            cols: AtomicU64::new(u64::from(super::pty_host::DEFAULT_PTY_COLS)),
            rows: AtomicU64::new(u64::from(super::pty_host::DEFAULT_PTY_ROWS)),
            cwd: RwLock::new(cwd.into()),
            blocks: RwLock::new(Vec::new()),
            next_block_id: AtomicU64::new(1),
            last_agent_seen_block_id: AtomicU64::new(0),
            shared_vfs: flm_box::InMemoryBoxVfs::new("/workspace"),
            engines: Mutex::new(HashMap::new()),
            registry: super::pty_host::ProcessGroupRegistry::global().clone(),
            cancellation_hooks: RwLock::new(HashMap::new()),
            stdin_buffer: RwLock::new(Vec::new()),
        }
    }

    /// Creates a [`UserTerminalSession`] configured for `[shell].full_shell = true` on Desktop (`L92.A.3`).
    #[must_use]
    pub fn with_full_shell(
        cwd: impl Into<PathBuf>,
        registry: super::pty_host::ProcessGroupRegistry,
    ) -> Self {
        let sess = Self::with_cwd(cwd);
        {
            let mut guard = match sess.default_engine.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = TerminalEngineKind::PtyHost;
        }
        Self { registry, ..sess }
    }

    /// Returns the default [`TerminalEngineKind`] for this session (`L92.A.3`, `L92.E.1`).
    #[must_use]
    pub fn default_engine_kind(&self) -> TerminalEngineKind {
        match self.default_engine.read() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Sets the default [`TerminalEngineKind`] for this session.
    pub fn set_default_engine_kind(&self, kind: TerminalEngineKind) {
        let mut guard = match self.default_engine.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = kind;
    }

    /// Borrows the [`super::pty_host::ProcessGroupRegistry`] bound to this session (`L92.A.3`).
    #[must_use]
    pub const fn process_group_registry(&self) -> &super::pty_host::ProcessGroupRegistry {
        &self.registry
    }

    /// Resizes the terminal viewport (`cols`, `rows`) and forwards `TIOCSWINSZ`/`SIGWINCH` to `PtyHostEngine` (`L92.A.3`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if resizing the underlying PTY fails.
    pub fn resize(&self, cols: u16, rows: u16) -> Result<(), TerminalError> {
        self.cols.store(u64::from(cols), Ordering::SeqCst);
        self.rows.store(u64::from(rows), Ordering::SeqCst);
        let default_kind = self.default_engine_kind();
        let cwd = self.current_cwd();
        let mut engines_guard = match self.engines.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if default_kind == TerminalEngineKind::PtyHost
            && !engines_guard.contains_key(&TerminalEngineKind::PtyHost)
        {
            let mut pty = super::pty_host::PtyHostEngine::with_registry(cwd, self.registry.clone());
            pty.init()?;
            engines_guard.insert(TerminalEngineKind::PtyHost, Box::new(pty));
        }
        engines_guard
            .values_mut()
            .try_for_each(|eng| eng.resize(cols, rows))
    }

    /// Returns the current `(cols, rows)` dimensions of this session (`L92.A.3`).
    #[must_use]
    pub fn dimensions(&self) -> (u16, u16) {
        let c = match u16::try_from(self.cols.load(Ordering::SeqCst)) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "Terminal cols overflowed u16");
                super::pty_host::DEFAULT_PTY_COLS
            }
        };
        let r = match u16::try_from(self.rows.load(Ordering::SeqCst)) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "Terminal rows overflowed u16");
                super::pty_host::DEFAULT_PTY_ROWS
            }
        };
        (c, r)
    }

    /// Sets the initial `share_with_agent` flag on this session builder.
    #[must_use]
    pub fn with_share_with_agent(self, share: bool) -> Self {
        self.set_share_with_agent(share);
        self
    }

    /// Returns whether this terminal session is shared with the agent (`L92.C.1`, `L92.C.2`).
    #[must_use]
    pub fn share_with_agent(&self) -> bool {
        self.share_with_agent.load(Ordering::SeqCst)
    }

    /// Updates whether this terminal session is shared with the agent (`L92.C.1`, `L92.C.2`).
    pub fn set_share_with_agent(&self, share: bool) {
        self.share_with_agent.store(share, Ordering::SeqCst);
    }

    /// Records a user-executed interactive command (`TerminalExecutionOrigin::UserInteractive`) under `engine`.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if engine execution fails.
    pub fn execute_user_command_with_engine(
        &self,
        engine: TerminalEngineKind,
        command: &str,
    ) -> Result<TerminalCommandBlock, TerminalError> {
        self.exec_in_terminal(
            TerminalExecutionOrigin::UserInteractive,
            engine,
            command,
            None,
        )
    }

    /// Records a user-executed interactive shell command under the session's default engine (`L92.A.3`, `L92.E.1`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if execution fails.
    pub fn execute_user_command(
        &self,
        command: &str,
    ) -> Result<TerminalCommandBlock, TerminalError> {
        self.execute_user_command_with_engine(self.default_engine_kind(), command)
    }

    /// Pushes a pre-constructed [`TerminalCommandBlock`] into this session's block history.
    pub fn push_block(&self, block: TerminalCommandBlock) {
        let id_val = block.id.as_u64();
        match self.blocks.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
        .push(block);
        let _prev = self
            .next_block_id
            .fetch_max(id_val.saturating_add(1), Ordering::SeqCst);
    }

    /// Records a completed user command with explicit stdout, stderr, exit code, and duration (`L92.C.2`).
    pub fn record_user_command(
        &self,
        engine: TerminalEngineKind,
        command: &str,
        stdout: &str,
        stderr: &str,
        exit_code: i32,
        duration_ms: u64,
    ) -> CommandBlockId {
        let cwd = self.current_cwd();
        let block_id = self.begin_block(
            TerminalExecutionOrigin::UserInteractive,
            engine,
            command,
            &cwd,
        );
        if !stdout.is_empty() {
            self.append_chunk(block_id, stdout, false);
        }
        if !stderr.is_empty() {
            self.append_chunk(block_id, stderr, true);
        }
        let status = if exit_code == 0 {
            TerminalBlockStatus::Succeeded
        } else {
            TerminalBlockStatus::Failed { exit_code }
        };
        self.finish_block(block_id, status, Some(duration_ms), &cwd);
        block_id
    }

    /// Returns all recorded stdin payloads delivered to this session.
    #[must_use]
    pub fn recorded_stdin(&self) -> Vec<(Option<CommandBlockId>, String)> {
        match self.stdin_buffer.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Marks all currently recorded blocks as having been seen by the latest assistant turn (`L92.C.2`).
    pub fn mark_agent_turn_completed(&self) {
        let max_id = match self.blocks().iter().map(|b| b.id.as_u64()).max().as_ref() {
            Some(&val) => val,
            None => 0,
        };
        self.advance_agent_seen_block_id(max_id);
    }
}

impl TerminalExecutionSink for UserTerminalSession {
    fn begin_block(
        &self,
        origin: TerminalExecutionOrigin,
        engine: TerminalEngineKind,
        command: &str,
        cwd: &Path,
    ) -> CommandBlockId {
        let id = CommandBlockId::new(self.next_block_id.fetch_add(1, Ordering::SeqCst));
        if cwd != Path::new(".") {
            let mut cwd_guard = match self.cwd.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *cwd_guard = cwd.to_path_buf();
        }
        let block = TerminalCommandBlock::new(
            id,
            engine,
            command.to_owned(),
            origin,
            (0, 0),
            (Vec::new(), Vec::new()),
            (None, Vec::new()),
        );
        let mut guard = match self.blocks.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(block);
        id
    }

    fn append_chunk(&self, block_id: CommandBlockId, text: &str, is_stderr: bool) {
        if text.is_empty() {
            return;
        }
        let mut guard = match self.blocks.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(block) = guard.iter_mut().find(|b| b.id == block_id) {
            if is_stderr {
                block.stderr_bytes.extend_from_slice(text.as_bytes());
            } else {
                block.stdout_bytes.extend_from_slice(text.as_bytes());
            }
        }
    }

    fn finish_block(
        &self,
        block_id: CommandBlockId,
        status: TerminalBlockStatus,
        duration_ms: Option<u64>,
        cwd_end: &Path,
    ) {
        if cwd_end != Path::new(".") {
            let mut cwd_guard = match self.cwd.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *cwd_guard = cwd_end.to_path_buf();
        }
        let mut hooks = match self.cancellation_hooks.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let _removed = hooks.remove(&block_id);
        drop(hooks);

        let mut guard = match self.blocks.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(block) = guard.iter_mut().find(|b| b.id == block_id) {
            block.duration_ms = duration_ms.unwrap_or(block.duration_ms);
            block.exit_code = match status {
                TerminalBlockStatus::Succeeded => Some(0),
                TerminalBlockStatus::Failed { exit_code } => Some(exit_code),
                TerminalBlockStatus::Cancelled => Some(130),
                TerminalBlockStatus::Running => None,
            };
            let combined = block.combined_output();
            if block.diagnostics.is_empty() && !combined.is_empty() {
                block.diagnostics = TerminalTracebackSlicer::slice(&combined);
            }
        }
    }

    fn register_cancellation_hook(
        &self,
        block_id: CommandBlockId,
        hook: Arc<dyn Fn() + Send + Sync>,
    ) {
        let mut hooks = match self.cancellation_hooks.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        hooks.insert(block_id, hook);
    }

    fn interrupt_block(&self, block_id: CommandBlockId) -> bool {
        let hook_opt = {
            let mut hooks = match self.cancellation_hooks.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            hooks.remove(&block_id)
        };
        if let Some(hook) = hook_opt {
            hook();
        }
        let mut guard = match self.blocks.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(block) = guard.iter_mut().find(|b| b.id == block_id) {
            block.exit_code = Some(130);
            true
        } else {
            false
        }
    }

    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn is_shared_with_agent(&self) -> bool {
        self.share_with_agent.load(Ordering::SeqCst)
    }

    fn set_share_with_agent(&self, share: bool) {
        self.share_with_agent.store(share, Ordering::SeqCst);
    }

    fn current_cwd(&self) -> PathBuf {
        match self.cwd.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn set_current_cwd(&self, cwd: PathBuf) {
        let mut guard = match self.cwd.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = cwd;
    }

    fn blocks(&self) -> Vec<TerminalCommandBlock> {
        match self.blocks.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn block(&self, block_id: CommandBlockId) -> Option<TerminalCommandBlock> {
        let guard = match self.blocks.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().find(|b| b.id == block_id).cloned()
    }

    fn last_agent_seen_block_id(&self) -> u64 {
        self.last_agent_seen_block_id.load(Ordering::SeqCst)
    }

    fn advance_agent_seen_block_id(&self, block_id: u64) {
        let _prev = self
            .last_agent_seen_block_id
            .fetch_max(block_id, Ordering::SeqCst);
    }

    fn exec_in_terminal(
        &self,
        origin: TerminalExecutionOrigin,
        engine: TerminalEngineKind,
        command: &str,
        cwd: Option<&Path>,
    ) -> Result<TerminalCommandBlock, TerminalError> {
        let effective_cwd = cwd.map_or_else(|| self.current_cwd(), Path::to_path_buf);
        let block_id = self.begin_block(origin, engine, command, &effective_cwd);

        let (executed, events) = {
            let mut engines_guard = match self.engines.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let eng = engines_guard.entry(engine).or_insert_with(|| match engine {
                TerminalEngineKind::PtyHost => {
                    let mut pty = super::pty_host::PtyHostEngine::with_registry(
                        effective_cwd.clone(),
                        self.registry.clone(),
                    );
                    if let Err(err) = pty.init() {
                        tracing::debug!(error = %err, "failed to initialize PtyHostEngine");
                    }
                    Box::new(pty)
                }
                TerminalEngineKind::FlmBox => {
                    if !cfg!(target_arch = "wasm32") && effective_cwd.is_dir() {
                        let (mut box_eng, _) =
                            super::create_shared_box_and_repl_engines(&effective_cwd, true);
                        box_eng.set_cwd(&effective_cwd);
                        Box::new(box_eng)
                    } else {
                        let mut box_eng =
                            super::FlmBoxEngine::with_shared_vfs(self.shared_vfs.clone());
                        box_eng.set_cwd(&effective_cwd);
                        Box::new(box_eng)
                    }
                }
                TerminalEngineKind::MontyRepl => {
                    if !cfg!(target_arch = "wasm32") && effective_cwd.is_dir() {
                        let (_, mut repl_eng) =
                            super::create_shared_box_and_repl_engines(&effective_cwd, true);
                        repl_eng.set_cwd(&effective_cwd);
                        Box::new(repl_eng)
                    } else {
                        let mut repl_eng =
                            super::MontyReplEngine::with_shared_vfs(self.shared_vfs.clone());
                        repl_eng.set_cwd(&effective_cwd);
                        Box::new(repl_eng)
                    }
                }
                other => {
                    let mut created = create_engine_with_cwd(other, &effective_cwd);
                    if let Err(err) = created.init() {
                        tracing::debug!(error = %err, "failed to initialize terminal engine");
                    }
                    created
                }
            });
            if cwd.is_some() {
                eng.set_cwd(&effective_cwd);
            }
            let block = eng.exec(command)?;
            let drained = eng.drain_events();
            drop(engines_guard);
            (block, drained)
        };
        let mut ending_cwd = effective_cwd;
        for ev in events {
            if let super::TerminalEvent::CwdChanged { new_cwd } = ev {
                ending_cwd = new_cwd;
            }
        }

        let stdout_str = executed.stdout_lossy().into_owned();
        let stderr_str = executed.stderr_lossy().into_owned();
        if !stdout_str.is_empty() {
            self.append_chunk(block_id, &stdout_str, false);
        }
        if !stderr_str.is_empty() {
            self.append_chunk(block_id, &stderr_str, true);
        }

        let status = match executed.exit_code {
            Some(0) => TerminalBlockStatus::Succeeded,
            Some(code) => TerminalBlockStatus::Failed { exit_code: code },
            None => TerminalBlockStatus::Running,
        };
        self.finish_block(block_id, status, Some(executed.duration_ms), &ending_cwd);

        if !executed.diagnostics.is_empty() {
            let mut guard = match self.blocks.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(b) = guard.iter_mut().find(|b| b.id == block_id)
                && b.diagnostics.is_empty()
            {
                b.diagnostics = executed.diagnostics;
            }
        }

        self.block(block_id).ok_or_else(|| {
            TerminalError::ExecutionFailed(format!("block {block_id} missing after completion"))
        })
    }

    fn send_terminal_input(
        &self,
        block_id: Option<CommandBlockId>,
        stdin_text: Option<&str>,
        signal: Option<TerminalControlSignal>,
    ) -> Result<TerminalSendInputOutcome, TerminalError> {
        let resolved_id = block_id.or_else(|| {
            let guard = match self.blocks.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard
                .iter()
                .rev()
                .find(|b| b.exit_code.is_none())
                .or_else(|| guard.last())
                .map(|b| b.id)
        });

        let target_engine = resolved_id
            .and_then(|id| self.block(id).map(|b| b.engine))
            .unwrap_or(TerminalEngineKind::PtyHost);

        if let Some(text) = stdin_text {
            {
                let mut stdin_guard = match self.stdin_buffer.write() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                stdin_guard.push((resolved_id, text.to_owned()));
            }
            if let Some(id) = resolved_id {
                self.append_chunk(id, text, false);
            }
            #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
            {
                let delivered = crate::tools::shell::deliver_stdin_to_active_shell(None, text);
                if !delivered {
                    tracing::trace!(
                        "delivered stdin to buffer; no active shell process registered"
                    );
                }
            }
            match self.engines.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            }
            .entry(target_engine)
            .or_insert_with(|| {
                let mut created = create_engine_with_cwd(target_engine, &self.current_cwd());
                if let Err(err) = created.init() {
                    tracing::debug!(?err, "failed to initialize terminal engine");
                }
                created
            })
            .send_input(text)?;
        }

        let mut status_label = resolved_id.and_then(|id| {
            self.block(id).map(|b| match b.status() {
                TerminalBlockStatus::Running => "running".to_owned(),
                TerminalBlockStatus::Succeeded => "succeeded".to_owned(),
                TerminalBlockStatus::Failed { .. } => "failed".to_owned(),
                TerminalBlockStatus::Cancelled => "cancelled".to_owned(),
            })
        });

        if let Some(sig) = signal {
            {
                let mut engines_guard = match self.engines.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(eng) = engines_guard.get_mut(&target_engine) {
                    match sig {
                        TerminalControlSignal::SigInt
                        | TerminalControlSignal::SigTerm
                        | TerminalControlSignal::SigKill => {
                            if let Err(err) = eng.kill() {
                                tracing::debug!(
                                    ?err,
                                    "failed to send kill signal to terminal engine"
                                );
                            }
                        }
                        TerminalControlSignal::Eof => {
                            if let Err(err) = eng.send_input("\u{4}") {
                                tracing::debug!(?err, "failed to send EOF to terminal engine");
                            }
                        }
                    }
                }
            }
            if let Some(id) = resolved_id {
                if matches!(
                    sig,
                    TerminalControlSignal::SigInt
                        | TerminalControlSignal::SigTerm
                        | TerminalControlSignal::SigKill
                ) {
                    let interrupted = self.interrupt_block(id);
                    if !interrupted {
                        tracing::trace!(block_id = %id, "no cancellation hook registered for interrupted block");
                    }
                }
                let mut guard = match self.blocks.write() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(block) = guard.iter_mut().find(|b| b.id == id) {
                    match sig {
                        TerminalControlSignal::SigInt
                        | TerminalControlSignal::SigTerm
                        | TerminalControlSignal::SigKill => {
                            block.exit_code = Some(sig.signal_exit_code());
                            status_label = Some("cancelled".to_owned());
                        }
                        TerminalControlSignal::Eof => {
                            if block.exit_code.is_none() {
                                block.exit_code = Some(0);
                            }
                            status_label = Some("succeeded".to_owned());
                        }
                    }
                }
            } else {
                status_label = Some(match sig {
                    TerminalControlSignal::SigInt
                    | TerminalControlSignal::SigTerm
                    | TerminalControlSignal::SigKill => "cancelled".to_owned(),
                    TerminalControlSignal::Eof => "succeeded".to_owned(),
                });
            }
        }

        Ok(TerminalSendInputOutcome {
            block_id: resolved_id.map(CommandBlockId::as_u64),
            sent_bytes: stdin_text.map_or(0, str::len),
            signal_sent: signal.map(|s| s.as_str().to_owned()),
            block_status: status_label,
            delivered: true,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod host_vfs_tests {
    use super::*;

    #[test]
    fn user_terminal_session_flm_box_mounts_real_workspace_directory() -> Result<(), TerminalError>
    {
        let temp =
            tempfile::tempdir().map_err(|err| TerminalError::ExecutionFailed(err.to_string()))?;
        let kanban = temp.path().join("Kanban");
        std::fs::create_dir_all(&kanban)
            .map_err(|err| TerminalError::ExecutionFailed(err.to_string()))?;
        std::fs::write(kanban.join("server.py"), b"PORT = 8094\n")
            .map_err(|err| TerminalError::ExecutionFailed(err.to_string()))?;

        let sess = UserTerminalSession::with_cwd(temp.path());
        let block = sess.exec_in_terminal(
            TerminalExecutionOrigin::AgentShell {
                tool_call_id: "call_ls_1".to_owned(),
            },
            TerminalEngineKind::FlmBox,
            "ls Kanban",
            None,
        )?;
        assert_eq!(block.exit_code, Some(0));
        assert!(
            block.stdout_lossy().contains("server.py"),
            "FlmBox must see files written to the workspace directory, got: {:?}",
            block.stdout_lossy()
        );
        Ok(())
    }
}

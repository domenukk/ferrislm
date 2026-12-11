//! User Terminal Sessions (`Bash | Python`) with shared `WorkspaceContext.cwd`,
//! `LogRingBuffer` scrollback (`MAX_TERMINAL_SCROLLBACK_BYTES`), and `TABLE_TERMINAL_SESSIONS`
//! persistence (`L75.E.1`).

use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, RwLock},
};

use flm_agent::LogRingBuffer;
use serde::{Deserialize, Serialize};

use crate::error::ChatError;

/// Durable persistence table name for user terminal sessions (`L75.E.1`).
pub const TABLE_TERMINAL_SESSIONS: &str = "terminal_sessions";

/// Maximum scrollback buffer size per user terminal session (`64 KiB`, `L75.E.1`).
pub const MAX_TERMINAL_SCROLLBACK_BYTES: usize = 65_536;

/// Maximum command history entries retained per terminal session (`L75.E.1`).
pub const MAX_TERMINAL_HISTORY: usize = 256;

/// Maximum streamed [`TerminalChunk`] entries buffered in memory per session.
pub const MAX_TERMINAL_CHUNKS: usize = 512;

/// Maximum executed [`flm_agent::TerminalCommandBlock`] entries retained per session.
pub const MAX_TERMINAL_BLOCKS: usize = 256;

/// Marker appended to restored scrollback upon reopening a persisted session (`L75.E.1`).
pub const RESTARTED_SCROLLBACK_MARKER: &str = "[restarted]";

const CWD_SENTINEL_MARKER: &str = "__FLM_TERM_PWD__:";
const EXIT_CODE_SUCCESS: i32 = 0;
const EXIT_CODE_FAILURE: i32 = 1;

const fn default_share_with_agent() -> bool {
    true
}

/// Strongly-typed identifier for a [`UserTerminalSession`] (`L75.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TerminalId(pub String);

impl TerminalId {
    /// Creates a new [`TerminalId`].
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Borrows the underlying identifier string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for TerminalId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Interactive shell/interpreter kind for [`UserTerminalSession`] (`L75.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalKind {
    /// POSIX `/bin/sh` or `bash` shell sharing `WorkspaceContext.cwd`.
    Bash,
    /// Embedded Python session sharing `WorkspaceContext.cwd`.
    Python,
}

/// Streamed output chunk from a [`UserTerminalSession`] (`L75.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalChunk {
    /// Monotonic sequence number within the session.
    pub seq: u64,
    /// Combined rendered output text (stdout followed by stderr).
    pub text: String,
    /// True if emitted on stderr or exited with a non-zero status.
    pub is_stderr: bool,
    /// Separate captured standard output stream.
    #[serde(default)]
    pub stdout: String,
    /// Separate captured standard error stream.
    #[serde(default)]
    pub stderr: String,
    /// Exact process/interpreter exit code (`0` on success), when finalized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// Resulting active working directory after execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    /// Engine that produced this chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<flm_agent::terminal::TerminalEngineKind>,
    /// Structured compiler/traceback diagnostic slices extracted from output.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<flm_agent::terminal::DiagnosticSlice>,
}

impl TerminalChunk {
    /// Creates an incremental plain stdout/stderr delta chunk without block completion metadata.
    #[must_use]
    pub fn plain(seq: u64, text: String, is_stderr: bool) -> Self {
        let (stdout, stderr) = if is_stderr {
            (String::new(), text.clone())
        } else {
            (text.clone(), String::new())
        };
        Self {
            seq,
            text,
            is_stderr,
            stdout,
            stderr,
            exit_code: None,
            cwd: None,
            engine: None,
            diagnostics: Vec::new(),
        }
    }
}

/// Durable record stored in `TABLE_TERMINAL_SESSIONS` (`L75.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedTerminalSession {
    /// Terminal session ID.
    pub id: TerminalId,
    /// Shell or Python interpreter kind.
    pub kind: TerminalKind,
    /// Last active working directory (`WorkspaceContext.cwd`).
    pub cwd: PathBuf,
    /// Terminal column width.
    pub cols: u16,
    /// Terminal row height.
    pub rows: u16,
    /// Bounded command history.
    pub history: Vec<String>,
    /// Scrollback text tail.
    pub scrollback: String,
    /// Whether this session is shared with the AI agent.
    #[serde(default = "default_share_with_agent")]
    pub share_with_agent: bool,
}

/// Shared working directory handle (`WorkspaceContext.cwd`) synchronized between
/// the user's [`UserTerminalSession`] and the agent's `shell` tool (`L75.E.1`).
#[derive(Debug, Clone)]
pub struct SharedWorkspaceCwd {
    root: PathBuf,
    cwd: Arc<RwLock<PathBuf>>,
}

impl SharedWorkspaceCwd {
    /// Creates a new shared workspace `cwd` rooted at `root`.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root_path = root.into();
        let canonical = match std::fs::canonicalize(&root_path) {
            Ok(c) => c,
            Err(e) => {
                tracing::debug!(
                    "using non-canonical workspace root '{}': {e}",
                    root_path.display()
                );
                root_path
            }
        };
        Self {
            cwd: Arc::new(RwLock::new(canonical.clone())),
            root: canonical,
        }
    }

    /// Returns the workspace root path.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the current shared working directory (`cwd`).
    #[must_use]
    pub fn get(&self) -> PathBuf {
        match self.cwd.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Updates the shared working directory (`cwd`), canonicalizing relative paths against current `cwd`.
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] if the target directory does not exist or escapes the workspace root.
    pub fn set(&self, next: impl AsRef<Path>) -> Result<PathBuf, ChatError> {
        flm_agent::terminal::validate_terminal_cwd_path(next.as_ref()).map_err(|err| {
            ChatError::InvalidArgument {
                reason: err.to_string(),
            }
        })?;
        let current = self.get();
        let candidate = if next.as_ref().is_absolute() {
            next.as_ref().to_path_buf()
        } else {
            current.join(next.as_ref())
        };
        let resolved = std::fs::canonicalize(&candidate).map_err(|e| ChatError::Io {
            details: format!("failed to resolve directory '{}': {e}", candidate.display()),
        })?;
        if !resolved.starts_with(&self.root) {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "working directory '{}' escapes workspace root '{}'",
                    resolved.display(),
                    self.root.display()
                ),
            });
        }
        let mut guard = match self.cwd.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        (*guard).clone_from(&resolved);
        drop(guard);
        Ok(resolved)
    }
}

/// Checks once whether a POSIX `sh` executable is reachable on `PATH` on Windows.
#[cfg(windows)]
fn has_windows_posix_sh() -> bool {
    use std::sync::OnceLock;
    const SH_PROGRAM: &str = "sh";
    static HAS_SH: OnceLock<bool> = OnceLock::new();
    *HAS_SH.get_or_init(|| {
        match Command::new(SH_PROGRAM)
            .args(["-c", "true"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
        {
            Ok(status) => status.success(),
            Err(err) => {
                tracing::trace!(error = %err, "POSIX sh unavailable on Windows; using cmd.exe");
                false
            }
        }
    })
}

/// Spawns a shell command capturing CWD sentinel on `sh` (POSIX / Git Bash) or `cmd.exe` (stock Windows).
fn spawn_shell_tracking_cwd(
    start_cwd: &Path,
    command: &str,
) -> Result<std::process::Output, ChatError> {
    const SH_PROGRAM: &str = "sh";
    const SH_FLAG_C: &str = "-c";
    #[cfg(windows)]
    if !has_windows_posix_sh() {
        const CMD_PROGRAM: &str = "cmd.exe";
        const CMD_DELAYED_EXPANSION: &str = "/V:ON";
        const CMD_FLAG_C: &str = "/C";
        let wrapped = format!(
            "({command}) & set __flm_rc=!ERRORLEVEL! & echo. & echo {CWD_SENTINEL_MARKER}!CD! & exit /B !__flm_rc!"
        );
        return Command::new(CMD_PROGRAM)
            .args([CMD_DELAYED_EXPANSION, CMD_FLAG_C, &wrapped])
            .current_dir(start_cwd)
            .output()
            .map_err(|e| ChatError::Io {
                details: format!("failed to spawn cmd.exe shell command: {e}"),
            });
    }
    let wrapped = format!(
        "{command}\n__flm_rc=$?\nprintf '\\n{CWD_SENTINEL_MARKER}%s\\n' \"$(pwd)\"\nexit $__flm_rc"
    );
    Command::new(SH_PROGRAM)
        .arg(SH_FLAG_C)
        .arg(&wrapped)
        .current_dir(start_cwd)
        .output()
        .map_err(|e| ChatError::Io {
            details: format!("failed to spawn shell command: {e}"),
        })
}

/// Executes a shell command in `shared_cwd` and updates `shared_cwd` with the resulting working directory.
fn run_shell_tracking_cwd(
    shared_cwd: &SharedWorkspaceCwd,
    command: &str,
) -> Result<(String, bool), ChatError> {
    let start_cwd = shared_cwd.get();
    let output = spawn_shell_tracking_cwd(&start_cwd, command)?;

    let raw_stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let raw_stderr = String::from_utf8_lossy(&output.stderr).into_owned();

    let mut clean_lines = Vec::new();
    let mut detected_pwd: Option<PathBuf> = None;

    for line in raw_stdout.lines() {
        if let Some(pwd_str) = line.strip_prefix(CWD_SENTINEL_MARKER) {
            detected_pwd = Some(flm_config::security::normalize_shell_path(pwd_str.trim()));
        } else {
            clean_lines.push(line);
        }
    }

    if let Some(new_pwd) = detected_pwd
        && new_pwd.exists()
    {
        shared_cwd.set(&new_pwd)?;
    }

    let mut combined = clean_lines.join("\n");
    let is_stderr = !output.status.success();
    if !raw_stderr.trim().is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(raw_stderr.trim_end());
    }

    Ok((combined, is_stderr))
}

/// Executes an agent `shell` tool invocation sharing the same [`SharedWorkspaceCwd`] as [`UserTerminalSession`] (`L75.E.1`).
///
/// # Errors
/// Returns [`ChatError`] if command execution fails.
pub fn execute_agent_shell_in_shared_cwd(
    shared_cwd: &SharedWorkspaceCwd,
    command: &str,
) -> Result<String, ChatError> {
    let (out, _is_stderr) = run_shell_tracking_cwd(shared_cwd, command)?;
    Ok(out)
}

/// Interactive user terminal session (`Bash | Python`) (`L75.E.1`, `L92.A.3`, `L92.E.1`).
///
/// Backed by [`LogRingBuffer`] scrollback, `TABLE_TERMINAL_SESSIONS` persistence, persistent
/// OS PTY, and cross-platform `FlmBox` + `MontyRepl` engines.
pub struct UserTerminalSession {
    id: TerminalId,
    kind: TerminalKind,
    engine_kind: flm_agent::terminal::TerminalEngineKind,
    host_capabilities: flm_agent::HostCapabilities,
    full_shell: bool,
    anonymous_mode: bool,
    share_with_agent: bool,
    shared_cwd: SharedWorkspaceCwd,
    cols: u16,
    rows: u16,
    scrollback: LogRingBuffer,
    history: VecDeque<String>,
    chunks: Vec<TerminalChunk>,
    blocks: Vec<flm_agent::TerminalCommandBlock>,
    engines: HashMap<
        flm_agent::terminal::TerminalEngineKind,
        Box<dyn flm_agent::terminal::TerminalEngine + Send + Sync>,
    >,
    interruptor: TerminalSessionInterruptor,
    registry: flm_agent::ProcessGroupRegistry,
    subprocess_spawn_count: u64,
    next_seq: u64,
    store_dir: Option<PathBuf>,
}

impl std::fmt::Debug for UserTerminalSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UserTerminalSession")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field("engine_kind", &self.engine_kind)
            .field("cols", &self.cols)
            .field("rows", &self.rows)
            .field("subprocess_spawn_count", &self.subprocess_spawn_count)
            .finish_non_exhaustive()
    }
}

/// Configuration options for initializing a [`UserTerminalSession`] (`L92.E.1`).
#[derive(Debug, Clone)]
pub struct TerminalSessionOptions {
    /// Desired interactive kind (`Bash` or `Python`).
    pub kind: TerminalKind,
    /// Persistence store directory (`TABLE_TERMINAL_SESSIONS`).
    pub store_dir: Option<PathBuf>,
    /// Target host capabilities.
    pub host_capabilities: flm_agent::HostCapabilities,
    /// Whether full OS shell/PTY mode is requested.
    pub full_shell: bool,
    /// Whether anonymous mode is enabled (`[privacy].anonymous_mode = true`).
    pub anonymous_mode: bool,
    /// Process group registry for subagent/session tracking.
    pub registry: flm_agent::ProcessGroupRegistry,
}

impl TerminalSessionOptions {
    /// Creates default options for the current platform.
    #[must_use]
    pub fn for_current_platform(kind: TerminalKind, store_dir: Option<PathBuf>) -> Self {
        Self {
            kind,
            store_dir,
            host_capabilities: flm_agent::HostCapabilities::for_current_platform(),
            full_shell: false,
            anonymous_mode: false,
            registry: flm_agent::ProcessGroupRegistry::global().clone(),
        }
    }

    /// Creates options for a specific platform capability profile and privacy setting (`L92.E.1`).
    #[must_use]
    pub fn for_platform(host: flm_agent::HostCapabilities, anonymous_mode: bool) -> Self {
        Self {
            kind: TerminalKind::Bash,
            store_dir: None,
            host_capabilities: host,
            full_shell: false,
            anonymous_mode,
            registry: flm_agent::ProcessGroupRegistry::new(),
        }
    }

    /// Creates options for full OS shell/PTY mode on Desktop (`L92.A.3`).
    #[must_use]
    pub const fn full_shell(registry: flm_agent::ProcessGroupRegistry) -> Self {
        Self {
            kind: TerminalKind::Bash,
            store_dir: None,
            host_capabilities: flm_agent::HostCapabilities::desktop(),
            full_shell: true,
            anonymous_mode: false,
            registry,
        }
    }
}

impl UserTerminalSession {
    /// Opens a new [`UserTerminalSession`] sharing `shared_cwd` and optionally persisting to `store_dir`.
    #[must_use]
    pub fn open(
        id: TerminalId,
        kind: TerminalKind,
        shared_cwd: SharedWorkspaceCwd,
        store_dir: Option<PathBuf>,
    ) -> Self {
        Self::open_with_options(
            id,
            shared_cwd,
            TerminalSessionOptions::for_current_platform(kind, store_dir),
        )
    }

    /// Opens a [`UserTerminalSession`] configured for a specific [`flm_agent::HostCapabilities`] profile
    /// and `anonymous_mode` setting (`L92.E.1`).
    #[must_use]
    pub fn open_for_platform(
        id: TerminalId,
        shared_cwd: SharedWorkspaceCwd,
        host: flm_agent::HostCapabilities,
        anonymous_mode: bool,
    ) -> Self {
        Self::open_with_options(
            id,
            shared_cwd,
            TerminalSessionOptions::for_platform(host, anonymous_mode),
        )
    }

    /// Opens a Desktop [`UserTerminalSession`] with `[shell].full_shell = true` (`TerminalEngineKind::PtyHost`, `L92.A.3`).
    #[must_use]
    pub fn open_full_shell(
        id: TerminalId,
        shared_cwd: SharedWorkspaceCwd,
        registry: flm_agent::ProcessGroupRegistry,
    ) -> Self {
        Self::open_with_options(id, shared_cwd, TerminalSessionOptions::full_shell(registry))
    }

    /// Opens a [`UserTerminalSession`] configured with explicit [`TerminalSessionOptions`] (`L92.E.1`).
    #[must_use]
    pub fn open_with_options(
        id: TerminalId,
        shared_cwd: SharedWorkspaceCwd,
        options: TerminalSessionOptions,
    ) -> Self {
        let engine_kind = select_default_terminal_engine(
            options.host_capabilities,
            options.full_shell,
            options.anonymous_mode,
            options.kind,
        );
        let session = Self {
            id,
            kind: options.kind,
            engine_kind,
            host_capabilities: options.host_capabilities,
            full_shell: options.full_shell,
            anonymous_mode: options.anonymous_mode,
            share_with_agent: true,
            shared_cwd,
            cols: flm_agent::terminal::DEFAULT_PTY_COLS,
            rows: flm_agent::terminal::DEFAULT_PTY_ROWS,
            scrollback: LogRingBuffer::new(),
            history: VecDeque::with_capacity(MAX_TERMINAL_HISTORY),
            chunks: Vec::new(),
            blocks: Vec::new(),
            engines: HashMap::new(),
            interruptor: TerminalSessionInterruptor::default(),
            registry: options.registry,
            subprocess_spawn_count: 0,
            next_seq: 1,
            store_dir: options.store_dir,
        };
        session.persist_best_effort();
        session
    }

    /// Returns the terminal session ID.
    #[must_use]
    pub const fn id(&self) -> &TerminalId {
        &self.id
    }

    /// Returns the terminal session kind (`Bash | Python`).
    #[must_use]
    pub const fn kind(&self) -> TerminalKind {
        self.kind
    }

    /// Returns the active [`flm_agent::terminal::TerminalEngineKind`] (`L92.A.3`, `L92.E.1`).
    #[must_use]
    pub const fn engine_kind(&self) -> flm_agent::terminal::TerminalEngineKind {
        self.engine_kind
    }

    /// Returns all [`flm_agent::terminal::TerminalEngineKind`]s available on this session's platform/privacy profile (`L92.E.1`).
    #[must_use]
    pub fn available_engines(&self) -> Vec<flm_agent::terminal::TerminalEngineKind> {
        available_terminal_engines(self.host_capabilities, self.full_shell, self.anonymous_mode)
    }

    /// Switches the active [`flm_agent::terminal::TerminalEngineKind`] if allowed by the session's platform and privacy profile (`L92.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `engine` is not allowed on the current platform or in anonymous mode.
    pub fn switch_engine(
        &mut self,
        engine: flm_agent::terminal::TerminalEngineKind,
    ) -> Result<(), ChatError> {
        let mut allowed = self.available_engines();
        if engine == flm_agent::terminal::TerminalEngineKind::TermuxBridge
            && !self.anonymous_mode
            && (matches!(
                self.host_capabilities.target_family,
                flm_agent::TargetFamily::Android
            ) || flm_agent::terminal::global_termux_ipc_runner().is_some())
            && !allowed.contains(&engine)
        {
            self.host_capabilities = flm_agent::HostCapabilities::android_with_termux_bridge();
            allowed.push(flm_agent::terminal::TerminalEngineKind::TermuxBridge);
        }
        if !allowed.contains(&engine) {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "terminal engine '{engine}' is unavailable on target_family={:?} (anonymous_mode={})",
                    self.host_capabilities.target_family, self.anonymous_mode
                ),
            });
        }
        self.engine_kind = engine;
        self.kind = match engine {
            flm_agent::terminal::TerminalEngineKind::MontyRepl => TerminalKind::Python,
            flm_agent::terminal::TerminalEngineKind::FlmBox
            | flm_agent::terminal::TerminalEngineKind::SandboxedShell
            | flm_agent::terminal::TerminalEngineKind::PtyHost
            | flm_agent::terminal::TerminalEngineKind::TermuxBridge => TerminalKind::Bash,
        };
        Ok(())
    }

    /// Returns the number of OS subprocess invocations performed by this session (`0` for `FlmBox` and `MontyRepl`, `L92.E.1`).
    #[must_use]
    pub const fn subprocess_spawn_count(&self) -> u64 {
        self.subprocess_spawn_count
    }

    /// Returns the recorded [`flm_agent::TerminalCommandBlock`]s executed in this session (`L92.A.3`, `L92.E.1`).
    #[must_use]
    pub fn blocks(&self) -> &[flm_agent::TerminalCommandBlock] {
        &self.blocks
    }

    /// Borrows the [`flm_agent::ProcessGroupRegistry`] associated with this session (`L92.A.3`).
    #[must_use]
    pub const fn process_group_registry(&self) -> &flm_agent::ProcessGroupRegistry {
        &self.registry
    }

    /// Returns the current `(cols, rows)` viewport dimensions.
    #[must_use]
    pub const fn dimensions(&self) -> (u16, u16) {
        (self.cols, self.rows)
    }

    /// Returns the current shared working directory (`cwd`).
    #[must_use]
    pub fn cwd(&self) -> PathBuf {
        self.shared_cwd.get()
    }

    /// Returns the command history slice.
    #[must_use]
    pub fn history(&self) -> Vec<String> {
        self.history.iter().cloned().collect()
    }

    /// Returns the full scrollback string currently retained in the [`LogRingBuffer`].
    #[must_use]
    pub fn scrollback_text(&self) -> String {
        self.scrollback.latest_tail()
    }

    /// Extracts an inclusive 1-based line range `[start_line, end_line]` from the scrollback buffer (`L75.E.2`).
    #[must_use]
    pub fn scrollback_line_range(&self, start_line: usize, end_line: usize) -> String {
        let text = self.scrollback_text();
        let all_lines: Vec<&str> = text.lines().collect();
        if all_lines.is_empty() {
            return String::new();
        }
        let start_idx = start_line.saturating_sub(1).min(all_lines.len());
        let end_idx = end_line.min(all_lines.len());
        if start_idx >= end_idx {
            return String::new();
        }
        match all_lines.get(start_idx..end_idx) {
            Some(slice) => slice.join("\n"),
            None => String::new(),
        }
    }

    /// Extracts the last `n` lines from the scrollback buffer (`L75.E.2`).
    #[must_use]
    pub fn scrollback_last_n_lines(&self, n: usize) -> String {
        let text = self.scrollback_text();
        let all_lines: Vec<&str> = text.lines().collect();
        let skip = all_lines.len().saturating_sub(n);
        match all_lines.get(skip..) {
            Some(slice) => slice.join("\n"),
            None => String::new(),
        }
    }

    /// Enables full desktop PTY mode (`PtyHost`) on this session when allowed by platform/privacy capabilities.
    pub const fn set_full_shell(&mut self, enabled: bool) {
        if !self.anonymous_mode && self.host_capabilities.has_native_subprocess {
            self.full_shell = enabled;
        }
    }

    /// Returns whether this session is shared with the AI agent.
    #[must_use]
    pub const fn is_shared_with_agent(&self) -> bool {
        self.share_with_agent
    }

    /// Updates whether this session is shared with the AI agent.
    pub fn set_share_with_agent(&mut self, shared: bool) {
        self.share_with_agent = shared;
        self.persist_best_effort();
    }

    /// Returns a cloneable [`TerminalSessionInterruptor`] for cancelling active subprocess/PTY runs without locking this session.
    #[must_use]
    pub fn interruptor(&self) -> TerminalSessionInterruptor {
        self.interruptor.clone()
    }

    /// Computes context-aware `Tab` completions against this session's active engine, VFS, env, and variables.
    #[must_use]
    pub fn complete_input(&self, line: &str, cursor_byte_pos: usize) -> Vec<String> {
        let res = if let Some(eng) = self.engines.get(&self.engine_kind) {
            eng.complete_session_input(line, cursor_byte_pos)
        } else {
            flm_agent::terminal::complete_against_host_dir(
                self.engine_kind,
                self.shared_cwd.root(),
                &self.shared_cwd.get(),
                line,
                cursor_byte_pos,
            )
        };
        let prefix = line.get(..res.replace_start).unwrap_or("");
        res.candidates
            .into_iter()
            .map(|c| format!("{prefix}{}", c.insert_text))
            .collect()
    }

    pub(crate) fn push_bounded_chunk(&mut self, chunk: TerminalChunk) {
        if self.chunks.len() >= MAX_TERMINAL_CHUNKS {
            let overflow = self
                .chunks
                .len()
                .saturating_sub(MAX_TERMINAL_CHUNKS)
                .saturating_add(1);
            let drained_count = self.chunks.drain(0..overflow).count();
            tracing::trace!(drained_count, "evicted oldest terminal chunks");
        }
        self.chunks.push(chunk);
    }

    fn should_mount_host_vfs(&self) -> bool {
        !self.anonymous_mode
            && !matches!(
                self.host_capabilities.target_family,
                flm_agent::TargetFamily::WebWasm
            )
            && self.shared_cwd.root().exists()
    }

    fn ensure_shared_sandbox_engines(&mut self) {
        let has_box = self
            .engines
            .contains_key(&flm_agent::terminal::TerminalEngineKind::FlmBox);
        let has_repl = self
            .engines
            .contains_key(&flm_agent::terminal::TerminalEngineKind::MontyRepl);
        if has_box && has_repl {
            return;
        }
        let mount_host = self.should_mount_host_vfs();
        let (mut box_eng, mut repl_eng) = flm_agent::terminal::create_shared_box_and_repl_engines(
            self.shared_cwd.root(),
            mount_host,
        );
        if mount_host {
            let cur = self.shared_cwd.get();
            box_eng.set_cwd(&cur);
            repl_eng.set_cwd(&cur);
        }
        if !has_box {
            self.engines.insert(
                flm_agent::terminal::TerminalEngineKind::FlmBox,
                Box::new(box_eng),
            );
        }
        if !has_repl {
            self.engines.insert(
                flm_agent::terminal::TerminalEngineKind::MontyRepl,
                Box::new(repl_eng),
            );
        }
    }

    fn ensure_engine_initialized(
        &mut self,
        target_engine: flm_agent::terminal::TerminalEngineKind,
    ) {
        if matches!(
            target_engine,
            flm_agent::terminal::TerminalEngineKind::FlmBox
                | flm_agent::terminal::TerminalEngineKind::MontyRepl
        ) {
            self.ensure_shared_sandbox_engines();
            return;
        }
        if self.engines.contains_key(&target_engine) {
            return;
        }
        let start_cwd = self.shared_cwd.get();
        let eng: Box<dyn flm_agent::terminal::TerminalEngine + Send + Sync> = match target_engine {
            flm_agent::terminal::TerminalEngineKind::PtyHost => {
                let mut pty = flm_agent::terminal::PtyHostEngine::with_registry(
                    start_cwd,
                    self.registry.clone(),
                );
                self.interruptor.register(pty.interrupt_handle());
                if let Err(e) = pty.resize(self.cols, self.rows) {
                    tracing::warn!("failed to set initial PTY dimensions: {e}");
                }
                Box::new(pty)
            }
            flm_agent::terminal::TerminalEngineKind::SandboxedShell => {
                let mut sh = flm_agent::terminal::SandboxedShellEngine::with_kernel_containment(
                    self.shared_cwd.root(),
                );
                sh.set_cwd(start_cwd);
                self.interruptor.register(sh.interrupt_handle());
                Box::new(sh)
            }
            flm_agent::terminal::TerminalEngineKind::TermuxBridge => {
                let mut termux: Box<dyn flm_agent::terminal::TerminalEngine + Send + Sync> =
                    Box::new(flm_agent::terminal::TermuxBridgeEngine::new(start_cwd));
                if let Err(err) = termux.init() {
                    tracing::warn!("failed to initialize TermuxBridgeEngine: {err}");
                }
                termux
            }
            flm_agent::terminal::TerminalEngineKind::FlmBox
            | flm_agent::terminal::TerminalEngineKind::MontyRepl => return,
        };
        self.engines.insert(target_engine, eng);
    }

    fn exec_with_managed_engine(
        &mut self,
        target_engine: flm_agent::terminal::TerminalEngineKind,
        trimmed: &str,
    ) -> Result<
        (
            String,
            String,
            i32,
            Vec<flm_agent::terminal::DiagnosticSlice>,
        ),
        ChatError,
    > {
        if matches!(
            target_engine,
            flm_agent::terminal::TerminalEngineKind::SandboxedShell
                | flm_agent::terminal::TerminalEngineKind::PtyHost
                | flm_agent::terminal::TerminalEngineKind::TermuxBridge
        ) {
            self.subprocess_spawn_count = self.subprocess_spawn_count.saturating_add(1);
        }
        self.ensure_engine_initialized(target_engine);
        let mount_host_vfs = self.should_mount_host_vfs();
        let syncs_with_host_cwd = !matches!(
            target_engine,
            flm_agent::terminal::TerminalEngineKind::FlmBox
                | flm_agent::terminal::TerminalEngineKind::MontyRepl
        ) || mount_host_vfs;
        let current_cwd = self.shared_cwd.get();
        let (block, events) = {
            let eng = self
                .engines
                .get_mut(&target_engine)
                .ok_or_else(|| ChatError::Io {
                    details: format!("terminal engine '{target_engine}' not initialized"),
                })?;
            if syncs_with_host_cwd
                && current_cwd.starts_with(self.shared_cwd.root())
                && current_cwd.exists()
            {
                eng.sync_cwd(&current_cwd);
            }
            let executed = eng.exec(trimmed).map_err(|e| ChatError::Io {
                details: e.to_string(),
            })?;
            let drained = eng.drain_events();
            (executed, drained)
        };
        for ev in events {
            if let flm_agent::terminal::TerminalEvent::CwdChanged { new_cwd } = ev
                && syncs_with_host_cwd
            {
                let normalized =
                    flm_config::security::normalize_shell_path(&new_cwd.to_string_lossy());
                if normalized.exists() {
                    match self.shared_cwd.set(&normalized) {
                        Ok(updated) => {
                            for (kind, other_eng) in &mut self.engines {
                                let other_uses_host = !matches!(
                                    kind,
                                    flm_agent::terminal::TerminalEngineKind::FlmBox
                                        | flm_agent::terminal::TerminalEngineKind::MontyRepl
                                ) || mount_host_vfs;
                                if other_uses_host {
                                    other_eng.sync_cwd(&updated);
                                }
                            }
                        }
                        Err(err) => {
                            if target_engine
                                == flm_agent::terminal::TerminalEngineKind::SandboxedShell
                            {
                                return Err(err);
                            }
                            tracing::debug!("skipping shared_cwd sync outside root: {err}");
                        }
                    }
                } else {
                    for (k, other_eng) in &mut self.engines {
                        if matches!(
                            k,
                            flm_agent::terminal::TerminalEngineKind::FlmBox
                                | flm_agent::terminal::TerminalEngineKind::MontyRepl
                        ) {
                            other_eng.sync_cwd(&new_cwd);
                        }
                    }
                }
            }
        }
        let stdout_str = block.stdout_lossy().trim_end_matches('\n').to_owned();
        let stderr_str = block.stderr_lossy().trim_end_matches('\n').to_owned();
        let exit_code = match block.exit_code {
            Some(code) => code,
            None => EXIT_CODE_SUCCESS,
        };
        let diagnostics = block.diagnostics.clone();
        if self.blocks.len() >= MAX_TERMINAL_BLOCKS {
            let overflow = self
                .blocks
                .len()
                .saturating_sub(MAX_TERMINAL_BLOCKS)
                .saturating_add(1);
            let drained = self.blocks.drain(0..overflow).count();
            tracing::trace!(drained, "evicted oldest terminal blocks");
        }
        self.blocks.push(block);
        Ok((stdout_str, stderr_str, exit_code, diagnostics))
    }

    /// Writes a command or input line to the terminal session, executes it under the active engine,
    /// updates `shared_cwd` if `cd` changed the directory, appends output to `scrollback`,
    /// and returns the resulting [`TerminalChunk`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if command execution fails.
    pub fn write_line(&mut self, input: &str) -> Result<TerminalChunk, ChatError> {
        let trimmed = input.trim_end_matches('\n');
        if !trimmed.is_empty() {
            if self.history.len() >= MAX_TERMINAL_HISTORY {
                let evicted = self.history.pop_front();
                debug_assert!(evicted.is_some());
            }
            self.history.push_back(trimmed.to_owned());
        }

        let active_eng = self.engine_kind;
        let (stdout_str, stderr_str, exit_code, diagnostics) = if active_eng
            == flm_agent::terminal::TerminalEngineKind::SandboxedShell
            && self.kind == TerminalKind::Python
        {
            self.subprocess_spawn_count = self.subprocess_spawn_count.saturating_add(1);
            let py_cmd = format!("python3 -c {}", sh_single_quote(trimmed));
            let (combined_py, failed) = run_shell_tracking_cwd(&self.shared_cwd, &py_cmd)?;
            let code = if failed {
                EXIT_CODE_FAILURE
            } else {
                EXIT_CODE_SUCCESS
            };
            let diags = flm_agent::terminal::TerminalTracebackSlicer::slice(&combined_py);
            if failed {
                (String::new(), combined_py, code, diags)
            } else {
                (combined_py, String::new(), code, diags)
            }
        } else {
            self.exec_with_managed_engine(active_eng, trimmed)?
        };

        let output_text = match (stdout_str.is_empty(), stderr_str.is_empty()) {
            (true, true) => String::new(),
            (false, true) => stdout_str.clone(),
            (true, false) => stderr_str.clone(),
            (false, false) => format!("{stdout_str}\n{stderr_str}"),
        };
        let is_stderr = exit_code != EXIT_CODE_SUCCESS || !stderr_str.is_empty();

        let formatted_entry = if output_text.is_empty() {
            format!("$ {trimmed}\n")
        } else {
            format!("$ {trimmed}\n{output_text}\n")
        };
        let written = self.scrollback.append(&formatted_entry);
        if written == 0 && !formatted_entry.is_empty() {
            tracing::warn!("no bytes written to terminal scrollback buffer");
        }

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let resolved_cwd = match active_eng {
            flm_agent::terminal::TerminalEngineKind::FlmBox
            | flm_agent::terminal::TerminalEngineKind::MontyRepl
                if self.anonymous_mode || !self.host_capabilities.has_native_subprocess =>
            {
                self.blocks
                    .last()
                    .map_or_else(|| self.shared_cwd.get(), |_b| self.shared_cwd.get())
            }
            _ => self.shared_cwd.get(),
        };
        let chunk = TerminalChunk {
            seq,
            text: output_text,
            is_stderr,
            stdout: stdout_str,
            stderr: stderr_str,
            exit_code: Some(exit_code),
            cwd: Some(resolved_cwd),
            engine: Some(active_eng),
            diagnostics,
        };
        self.push_bounded_chunk(chunk.clone());
        self.persist_best_effort();
        Ok(chunk)
    }

    /// Resizes the terminal viewport dimensions (`cols`, `rows`) and forwards `TIOCSWINSZ`/`SIGWINCH` to `PtyHostEngine` (`L92.A.3`).
    pub fn resize(&mut self, cols: u16, rows: u16) {
        self.cols = cols;
        self.rows = rows;
        if self.engine_kind == flm_agent::terminal::TerminalEngineKind::PtyHost
            && !self
                .engines
                .contains_key(&flm_agent::terminal::TerminalEngineKind::PtyHost)
        {
            let pty = flm_agent::terminal::PtyHostEngine::with_registry(
                self.shared_cwd.get(),
                self.registry.clone(),
            );
            self.interruptor.register(pty.interrupt_handle());
            self.engines.insert(
                flm_agent::terminal::TerminalEngineKind::PtyHost,
                Box::new(pty),
            );
        }
        for eng in self.engines.values_mut() {
            if let Err(e) = eng.resize(cols, rows) {
                tracing::warn!("failed to resize terminal engine: {e}");
            }
        }
        self.persist_best_effort();
    }

    /// Returns all streamed [`TerminalChunk`]s with `seq > since_seq`.
    #[must_use]
    pub fn stream_since(&self, since_seq: u64) -> Vec<TerminalChunk> {
        self.chunks
            .iter()
            .filter(|c| c.seq > since_seq)
            .cloned()
            .collect()
    }

    /// Closes the terminal session and persists its state (`cwd`, `history`, `scrollback`) into `TABLE_TERMINAL_SESSIONS`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if persistence fails.
    pub fn close(self) -> Result<PersistedTerminalSession, ChatError> {
        let snapshot = self.to_persisted();
        if let Some(ref dir) = self.store_dir {
            save_terminal_session_to_table(dir, &snapshot)?;
        }
        Ok(snapshot)
    }

    /// Reopens a persisted [`UserTerminalSession`] from `TABLE_TERMINAL_SESSIONS` in `store_dir`,
    /// restoring `cwd` into `shared_cwd`, restoring `history`, and marking `scrollback` with `[restarted]`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the session is not found or cannot be deserialized.
    pub fn reopen(
        id: &TerminalId,
        shared_cwd: SharedWorkspaceCwd,
        store_dir: &Path,
    ) -> Result<Self, ChatError> {
        let persisted = load_terminal_session_from_table(store_dir, id)?;
        let normalized_cwd =
            flm_config::security::normalize_shell_path(&persisted.cwd.to_string_lossy());
        if normalized_cwd.exists() {
            shared_cwd.set(&normalized_cwd)?;
        }
        let scrollback = LogRingBuffer::new();
        let written = scrollback.append(&persisted.scrollback);
        if written == 0 && !persisted.scrollback.is_empty() {
            tracing::warn!("failed to restore persisted scrollback content");
        }
        if !persisted.scrollback.ends_with('\n') && !persisted.scrollback.is_empty() {
            let nl_written = scrollback.append("\n");
            if nl_written == 0 {
                tracing::warn!("failed to append newline to scrollback");
            }
        }
        let marker = format!("{RESTARTED_SCROLLBACK_MARKER}\n");
        let marker_written = scrollback.append(&marker);
        if marker_written == 0 {
            tracing::warn!("failed to append restarted marker to scrollback");
        }

        let mut history = VecDeque::with_capacity(MAX_TERMINAL_HISTORY);
        for item in persisted.history {
            history.push_back(item);
        }

        let host = flm_agent::HostCapabilities::for_current_platform();
        let engine_kind = select_default_terminal_engine(host, false, false, persisted.kind);

        Ok(Self {
            id: persisted.id,
            kind: persisted.kind,
            engine_kind,
            host_capabilities: host,
            full_shell: false,
            anonymous_mode: false,
            share_with_agent: persisted.share_with_agent,
            shared_cwd,
            cols: persisted.cols,
            rows: persisted.rows,
            scrollback,
            history,
            chunks: Vec::new(),
            blocks: Vec::new(),
            engines: HashMap::new(),
            interruptor: TerminalSessionInterruptor::default(),
            registry: flm_agent::ProcessGroupRegistry::global().clone(),
            subprocess_spawn_count: 0,
            next_seq: 1,
            store_dir: Some(store_dir.to_path_buf()),
        })
    }

    fn to_persisted(&self) -> PersistedTerminalSession {
        PersistedTerminalSession {
            id: self.id.clone(),
            kind: self.kind,
            cwd: self.shared_cwd.get(),
            cols: self.cols,
            rows: self.rows,
            history: self.history(),
            scrollback: self.scrollback_text(),
            share_with_agent: self.share_with_agent,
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

fn sh_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn table_file_path(store_dir: &Path) -> PathBuf {
    store_dir.join(format!("{TABLE_TERMINAL_SESSIONS}.json"))
}

mod host_bridge;
mod session_handle;
mod session_types;
pub use host_bridge::ChatAppMontyHostBridge;
pub use session_handle::{ConcurrentTerminalSession, TerminalSessionRegistry};
pub use session_types::{
    ParseTerminalKindError, RequestedTerminalKind, StructuredTerminalExecOutput, TerminalOpenSpec,
};
mod terminal_tail;
pub use terminal_tail::{
    DEFAULT_TERMINAL_HUB_EVENT_CAPACITY, DEFAULT_WORKSPACE_TERMINAL_ID, LiveTerminalSessionBridge,
    TerminalSessionHub, TerminalSessionInterruptor, available_terminal_engines,
    load_terminal_session_from_table, save_terminal_session_to_table,
    select_default_terminal_engine,
};
mod terminal_sink;

#[cfg(test)]
mod tests;

//! Android Termux `$PREFIX` (`/data/data/com.termux/files/usr`) and `apt`/`pkg` terminal engine (`TerminalEngineKind::TermuxBridge`).

use std::{
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, RwLock},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use flm_common::terminal::{
    TERMUX_BIN_DIR, TERMUX_HOME_DIR, TERMUX_LIB_DIR, TERMUX_PREFIX_DIR, TERMUX_TMP_DIR,
    TerminalEngineKind,
};

use super::{
    TerminalEngine, TerminalEvent,
    block::{CommandBlockIdGenerator, TerminalCommandBlock, TerminalExecutionOrigin},
    error::TerminalError,
    sandboxed_shell::CWD_SENTINEL,
    slicer::TerminalTracebackSlicer,
};

/// Path to Termux's compiled `bash` interpreter inside `$PREFIX/bin`.
pub const TERMUX_BASH_BINARY: &str = "/data/data/com.termux/files/usr/bin/bash";
/// Path to Termux's `apt` binary inside `$PREFIX/bin`.
pub const TERMUX_APT_BINARY: &str = "/data/data/com.termux/files/usr/bin/apt";
/// Path to Termux's `pkg` wrapper inside `$PREFIX/bin`.
pub const TERMUX_PKG_BINARY: &str = "/data/data/com.termux/files/usr/bin/pkg";

const ENV_PREFIX: &str = "PREFIX";
const ENV_HOME: &str = "HOME";
const ENV_PATH: &str = "PATH";
const ENV_LD_LIBRARY_PATH: &str = "LD_LIBRARY_PATH";
const ENV_TMPDIR: &str = "TMPDIR";
const ENV_DEBIAN_FRONTEND: &str = "DEBIAN_FRONTEND";
const DEBIAN_FRONTEND_NONINTERACTIVE: &str = "noninteractive";
const DEFAULT_SYSTEM_PATH: &str = "/system/bin:/system/xbin:/usr/bin:/bin";
const DEFAULT_EXIT_CODE_SUCCESS: i32 = 0;

/// Output captured from a Termux `com.termux.RUN_COMMAND` IPC execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermuxIpcOutput {
    /// Captured standard output bytes (`EXTRA_PLUGIN_RESULT_BUNDLE_STDOUT`).
    pub stdout: Vec<u8>,
    /// Captured standard error bytes (`EXTRA_PLUGIN_RESULT_BUNDLE_STDERR`).
    pub stderr: Vec<u8>,
    /// Process exit code (`EXTRA_PLUGIN_RESULT_BUNDLE_EXIT_CODE`).
    pub exit_code: i32,
}

/// IPC transport contract for dispatching commands to Termux.
///
/// Dispatches shell & `apt`/`pkg` commands to Termux's
/// `com.termux.app.RunCommandService` (`com.termux.RUN_COMMAND`) without violating
/// Android `targetSdk = 36` `SELinux` `W^X` (`app_data_file` noexec) restrictions.
pub trait TermuxCommandRunner: Send + Sync + std::fmt::Debug {
    /// Executes `effective_command` in `cwd` with Termux `$PREFIX` `env` variables over IPC.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if Termux is not installed, `com.termux.permission.RUN_COMMAND`
    /// is denied, or IPC execution fails.
    fn run_termux_command(
        &self,
        effective_command: &str,
        cwd: &Path,
        env: &[(String, String)],
    ) -> Result<TermuxIpcOutput, TerminalError>;
}

static GLOBAL_TERMUX_IPC_RUNNER: OnceLock<RwLock<Option<Arc<dyn TermuxCommandRunner>>>> =
    OnceLock::new();

fn runner_slot() -> &'static RwLock<Option<Arc<dyn TermuxCommandRunner>>> {
    GLOBAL_TERMUX_IPC_RUNNER.get_or_init(|| RwLock::new(None))
}

/// Registers the process-wide [`TermuxCommandRunner`] backed by the Android `com.termux.RUN_COMMAND` IPC bridge.
pub fn register_global_termux_ipc_runner(runner: Arc<dyn TermuxCommandRunner>) {
    match runner_slot().write() {
        Ok(mut guard) => {
            *guard = Some(runner);
        }
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "GLOBAL_TERMUX_IPC_RUNNER write lock poisoned; recovering");
            *poisoned.into_inner() = Some(runner);
        }
    }
}

/// Clears the process-wide [`TermuxCommandRunner`].
pub fn clear_global_termux_ipc_runner() {
    match runner_slot().write() {
        Ok(mut guard) => {
            *guard = None;
        }
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "GLOBAL_TERMUX_IPC_RUNNER write lock poisoned; recovering");
            *poisoned.into_inner() = None;
        }
    }
}

/// Returns the currently registered process-wide [`TermuxCommandRunner`], if any.
#[must_use]
pub fn global_termux_ipc_runner() -> Option<Arc<dyn TermuxCommandRunner>> {
    match runner_slot().read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "GLOBAL_TERMUX_IPC_RUNNER read lock poisoned; recovering");
            poisoned.into_inner().clone()
        }
    }
}

/// Checks whether the Termux `$PREFIX/bin` directory or a registered IPC runner is available.
#[must_use]
pub fn is_termux_prefix_available() -> bool {
    global_termux_ipc_runner().is_some() || Path::new(TERMUX_BIN_DIR).is_dir()
}

/// Builds a `PATH` environment string with `/data/data/com.termux/files/usr/bin` prepended.
#[must_use]
pub fn build_termux_path_env() -> String {
    match std::env::var(ENV_PATH) {
        Ok(existing) if !existing.trim().is_empty() => {
            if existing.split(':').any(|entry| entry == TERMUX_BIN_DIR) {
                existing
            } else {
                format!("{TERMUX_BIN_DIR}:{existing}")
            }
        }
        Ok(empty) => {
            tracing::debug!(
                ?empty,
                "PATH environment variable empty, falling back to default system path"
            );
            format!("{TERMUX_BIN_DIR}:{DEFAULT_SYSTEM_PATH}")
        }
        Err(err) => {
            tracing::debug!(error = %err, "PATH environment variable not set, falling back to default system path");
            format!("{TERMUX_BIN_DIR}:{DEFAULT_SYSTEM_PATH}")
        }
    }
}

/// Builds the canonical Termux `$PREFIX` environment variable pairs for command execution.
#[must_use]
pub fn build_termux_env_pairs(prefix_dir: &Path) -> Vec<(String, String)> {
    vec![
        (ENV_PREFIX.to_owned(), prefix_dir.display().to_string()),
        (ENV_HOME.to_owned(), TERMUX_HOME_DIR.to_owned()),
        (ENV_TMPDIR.to_owned(), TERMUX_TMP_DIR.to_owned()),
        (ENV_LD_LIBRARY_PATH.to_owned(), TERMUX_LIB_DIR.to_owned()),
        (ENV_PATH.to_owned(), build_termux_path_env()),
        (
            ENV_DEBIAN_FRONTEND.to_owned(),
            DEBIAN_FRONTEND_NONINTERACTIVE.to_owned(),
        ),
    ]
}

/// Translates Termux `pkg <subcommand> [args...]` wrapper commands into canonical `apt` / `apt-cache` / `dpkg` invocations.
#[must_use]
pub fn translate_pkg_command(command: &str) -> String {
    let trimmed = command.trim();
    let mut parts = trimmed.split_whitespace();
    let Some(first) = parts.next() else {
        return command.to_owned();
    };
    if first != "pkg" {
        return command.to_owned();
    }
    let Some(subcmd) = parts.next() else {
        return "apt --help".to_owned();
    };
    let rest: Vec<&str> = parts.collect();
    let joined_rest = rest.join(" ");
    match subcmd {
        "install" | "in" | "i" | "add" => {
            if joined_rest.is_empty() {
                "apt install".to_owned()
            } else {
                format!("apt install -y {joined_rest}")
            }
        }
        "uninstall" | "remove" | "rm" | "un" | "del" => {
            if joined_rest.is_empty() {
                "apt remove".to_owned()
            } else {
                format!("apt remove -y {joined_rest}")
            }
        }
        "reinstall" | "rei" => {
            if joined_rest.is_empty() {
                "apt install --reinstall".to_owned()
            } else {
                format!("apt install --reinstall -y {joined_rest}")
            }
        }
        "search" | "se" => {
            if joined_rest.is_empty() {
                "apt-cache search .".to_owned()
            } else {
                format!("apt-cache search {joined_rest}")
            }
        }
        "show" | "sh" | "info" => {
            if joined_rest.is_empty() {
                "apt-cache show".to_owned()
            } else {
                format!("apt-cache show {joined_rest}")
            }
        }
        "update" | "upd" => "apt update".to_owned(),
        "upgrade" | "up" | "upg" => {
            if joined_rest.is_empty() {
                "apt full-upgrade -y".to_owned()
            } else {
                format!("apt full-upgrade -y {joined_rest}")
            }
        }
        "list-installed" | "list-i" => {
            if joined_rest.is_empty() {
                "apt list --installed".to_owned()
            } else {
                format!("apt list --installed {joined_rest}")
            }
        }
        "list-all" | "list-a" => {
            if joined_rest.is_empty() {
                "apt list".to_owned()
            } else {
                format!("apt list {joined_rest}")
            }
        }
        "files" | "f" => {
            if joined_rest.is_empty() {
                "dpkg -L".to_owned()
            } else {
                format!("dpkg -L {joined_rest}")
            }
        }
        "clean" | "cl" => "apt clean".to_owned(),
        "autoclean" | "autoc" => "apt autoclean".to_owned(),
        _ => command.to_owned(),
    }
}

/// Termux `$PREFIX` and `com.termux.RUN_COMMAND` IPC terminal execution engine (`TerminalEngineKind::TermuxBridge`).
#[derive(Debug)]
pub struct TermuxBridgeEngine {
    cwd: PathBuf,
    prefix_dir: PathBuf,
    runner: Option<Arc<dyn TermuxCommandRunner>>,
    id_gen: CommandBlockIdGenerator,
    output_stream: Vec<u8>,
    events: Vec<TerminalEvent>,
}

impl TermuxBridgeEngine {
    /// Creates a new [`TermuxBridgeEngine`] rooted at `cwd`.
    #[must_use]
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            prefix_dir: PathBuf::from(TERMUX_PREFIX_DIR),
            runner: None,
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Creates a new [`TermuxBridgeEngine`] rooted at `cwd` with an explicit [`TermuxCommandRunner`] IPC bridge.
    #[must_use]
    pub fn with_runner(cwd: impl Into<PathBuf>, runner: Arc<dyn TermuxCommandRunner>) -> Self {
        Self {
            cwd: cwd.into(),
            prefix_dir: PathBuf::from(TERMUX_PREFIX_DIR),
            runner: Some(runner),
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Borrows the current working directory.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Borrows the configured Termux `$PREFIX` directory.
    #[must_use]
    pub fn prefix_dir(&self) -> &Path {
        &self.prefix_dir
    }

    /// Sets the active working directory, ignoring paths with `\0`, `\r`, or `\n` (`L181.B`).
    pub fn set_cwd(&mut self, cwd: impl Into<PathBuf>) {
        let next = cwd.into();
        if let Err(err) = super::error::validate_terminal_cwd_path(&next) {
            tracing::debug!(error = %err, "TermuxBridgeEngine::set_cwd rejected control character in path");
            return;
        }
        self.cwd = next;
    }

    fn execute_via_ipc_or_sysroot(
        &self,
        wrapped_command: &str,
        env_pairs: &[(String, String)],
    ) -> Result<TermuxIpcOutput, TerminalError> {
        super::error::validate_terminal_cwd_path(&self.cwd)?;
        if let Some(runner) = self.runner.clone().or_else(global_termux_ipc_runner) {
            return runner.run_termux_command(wrapped_command, &self.cwd, env_pairs);
        }

        #[cfg(target_os = "android")]
        {
            Err(TerminalError::ExecutionFailed(
                "Termux RUN_COMMAND IPC runner is not registered; direct execve of /data/data/com.termux/files/usr/bin is blocked by Android targetSdk=36 SELinux W^X policy".to_owned(),
            ))
        }

        #[cfg(not(target_os = "android"))]
        {
            if !Path::new(TERMUX_BASH_BINARY).is_file() {
                return Err(TerminalError::ExecutionFailed(format!(
                    "Termux $PREFIX ({TERMUX_BASH_BINARY}) is not installed on this host and no TermuxCommandRunner IPC bridge is registered"
                )));
            }
            let mut cmd = std::process::Command::new(TERMUX_BASH_BINARY);
            cmd.arg(super::sandboxed_shell::ARG_COMMAND_FLAG)
                .arg(wrapped_command)
                .current_dir(&self.cwd);
            for (k, v) in env_pairs {
                cmd.env(k, v);
            }
            let output = cmd
                .output()
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            Ok(TermuxIpcOutput {
                stdout: output.stdout,
                stderr: output.stderr,
                exit_code: output.status.code().unwrap_or(1),
            })
        }
    }
}

impl Default for TermuxBridgeEngine {
    fn default() -> Self {
        let initial_dir = if Path::new(TERMUX_HOME_DIR).is_dir() {
            PathBuf::from(TERMUX_HOME_DIR)
        } else {
            match std::env::current_dir() {
                Ok(dir) => dir,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed to get current_dir in TermuxBridgeEngine::default");
                    PathBuf::from("/")
                }
            }
        };
        Self::new(initial_dir)
    }
}

impl TerminalEngine for TermuxBridgeEngine {
    fn engine_kind(&self) -> TerminalEngineKind {
        TerminalEngineKind::TermuxBridge
    }

    fn init(&mut self) -> Result<(), TerminalError> {
        self.output_stream.clear();
        self.events.clear();
        Ok(())
    }

    fn exec(&mut self, command: &str) -> Result<TerminalCommandBlock, TerminalError> {
        let block_id = self.id_gen.allocate_next();
        let start_time = Instant::now();
        let started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| match u64::try_from(d.as_millis()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "Epoch millis overflowed u64 in TermuxBridgeEngine::exec");
                    u64::MAX
                }
            });

        let effective_command = translate_pkg_command(command);
        let wrapped = format!("{effective_command}\nprintf '\\n{CWD_SENTINEL}%s\\n' \"$(pwd)\"");
        let env_pairs = build_termux_env_pairs(&self.prefix_dir);
        let ipc_output = self.execute_via_ipc_or_sysroot(&wrapped, &env_pairs)?;

        let duration_ms = match u64::try_from(start_time.elapsed().as_millis()) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "Elapsed millis overflowed u64 in TermuxBridgeEngine::exec");
                u64::MAX
            }
        };

        let raw_stdout = String::from_utf8_lossy(&ipc_output.stdout);
        let mut clean_stdout_lines = Vec::new();
        let mut detected_cwd: Option<PathBuf> = None;

        for line in raw_stdout.lines() {
            if let Some(pwd_str) = line.strip_prefix(CWD_SENTINEL) {
                let trimmed = pwd_str.trim();
                if !trimmed.is_empty() {
                    detected_cwd = Some(flm_config::security::normalize_shell_path(trimmed));
                }
            } else {
                clean_stdout_lines.push(line);
            }
        }

        let mut clean_stdout = clean_stdout_lines.join("\n");
        if !clean_stdout.is_empty() && raw_stdout.ends_with('\n') {
            clean_stdout.push('\n');
        }

        let stdout_bytes = clean_stdout.into_bytes();
        let stderr_bytes = ipc_output.stderr;

        if let Some(new_cwd) = detected_cwd
            && new_cwd != self.cwd
            && new_cwd.exists()
        {
            self.events.push(TerminalEvent::CwdChanged {
                new_cwd: new_cwd.clone(),
            });
            self.cwd = new_cwd;
        }

        self.output_stream.extend_from_slice(&stdout_bytes);
        self.output_stream.extend_from_slice(&stderr_bytes);

        if !stdout_bytes.is_empty() {
            self.events.push(TerminalEvent::Output {
                is_stderr: false,
                text: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            });
        }
        if !stderr_bytes.is_empty() {
            self.events.push(TerminalEvent::Output {
                is_stderr: true,
                text: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            });
        }

        let exit_code = ipc_output.exit_code;
        self.events.push(TerminalEvent::Exit { exit_code });

        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&stdout_bytes),
            String::from_utf8_lossy(&stderr_bytes)
        );
        let diagnostics = TerminalTracebackSlicer::slice(&combined);

        Ok(TerminalCommandBlock::new(
            block_id,
            TerminalEngineKind::TermuxBridge,
            command,
            TerminalExecutionOrigin::UserInteractive,
            (started_at, duration_ms),
            (stdout_bytes, stderr_bytes),
            (Some(exit_code), diagnostics),
        ))
    }

    fn stream_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.output_stream)
    }

    fn set_cwd(&mut self, cwd: &Path) {
        self.cwd = cwd.to_path_buf();
    }

    fn current_cwd(&self) -> Option<PathBuf> {
        Some(self.cwd.clone())
    }

    fn send_input(&mut self, input: &str) -> Result<(), TerminalError> {
        self.output_stream.extend_from_slice(input.as_bytes());
        Ok(())
    }

    fn kill(&mut self) -> Result<(), TerminalError> {
        Ok(())
    }

    fn drain_events(&mut self) -> Vec<TerminalEvent> {
        std::mem::take(&mut self.events)
    }

    fn sync_cwd(&mut self, cwd: &Path) {
        if cwd != self.cwd && cwd.exists() {
            self.set_cwd(cwd.to_path_buf());
        }
    }
}

/// Executes a shell command via [`TermuxBridgeEngine`] for [`crate::tools::ShellTool`] when
/// `[shell].termux_bridge_enabled` is active (`L92.E.1`).
///
/// # Errors
/// Returns [`crate::tool::ToolError::ExecutionFailed`] if the Termux IPC runner fails or is unregistered.
pub fn execute_termux_bridge_shell_on_host(
    tool_name: &crate::types::ToolName,
    command: &str,
    host_root: &Path,
    cwd: Option<&Path>,
    workspace_context: Option<&crate::sandbox::SharedWorkspaceContext>,
) -> Result<serde_json::Value, crate::tool::ToolError> {
    let initial_cwd = cwd
        .map(Path::to_path_buf)
        .or_else(|| workspace_context.map(crate::sandbox::SharedWorkspaceContext::effective_cwd))
        .unwrap_or_else(|| host_root.to_path_buf());
    let mut engine = TermuxBridgeEngine::new(initial_cwd.clone());
    let block = engine
        .exec(command)
        .map_err(|err| crate::tool::ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: err.to_string(),
        })?;

    if engine.cwd() != initial_cwd.as_path()
        && let Some(ws_ctx) = workspace_context
        && let Err(chdir_err) = ws_ctx.chdir(engine.cwd())
    {
        tracing::debug!(
            error = %chdir_err,
            cwd = %engine.cwd().display(),
            "TermuxBridge CWD changed outside workspace containment; keeping workspace CWD"
        );
    }

    let raw_stdout = block.stdout_lossy();
    let raw_stderr = block.stderr_lossy();
    let max_out = flm_box::DEFAULT_MAX_BOX_OUTPUT_BYTES;
    let (stdout_capped, out_trunc, out_bytes) =
        crate::hardening::truncate_tool_result(&raw_stdout, max_out);
    let (stderr_capped, err_trunc, err_bytes) =
        crate::hardening::truncate_tool_result(&raw_stderr, max_out);

    let exit_code = if let Some(code) = block.exit_code {
        code
    } else {
        tracing::debug!(
            default_exit_code = DEFAULT_EXIT_CODE_SUCCESS,
            "Termux command block had no exit code; defaulting to success"
        );
        DEFAULT_EXIT_CODE_SUCCESS
    };
    let truncated = out_trunc || err_trunc;
    let truncated_bytes = out_bytes + err_bytes;
    let viz = crate::tools::visualization::ToolVisualizationPayload::ShellCommand(
        crate::tools::visualization::ShellCommandPayload {
            command: command.to_owned(),
            cwd: Some(engine.cwd().to_string_lossy().into_owned()),
            exit_code,
            stdout: stdout_capped.clone(),
            stderr: stderr_capped.clone(),
            duration_ms: block.duration_ms,
            truncated,
        },
    );

    serde_json::to_value(TermuxShellExecutionOutput {
        command: command.to_owned(),
        engine: TerminalEngineKind::TermuxBridge.as_str().to_owned(),
        exit_code,
        stdout: stdout_capped,
        stderr: stderr_capped,
        truncated,
        truncated_bytes,
        visualization: viz,
    })
    .map_err(|err| crate::tool::ToolError::ExecutionFailed {
        name: crate::types::ToolName::new("shell"),
        message: format!("failed serializing TermuxShellExecutionOutput: {err}"),
    })
}

/// Strongly-typed response returned by Termux bridge shell execution.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TermuxShellExecutionOutput {
    /// Executed shell command string.
    pub command: String,
    /// Execution engine identifier (`"termux_bridge"`).
    pub engine: String,
    /// Process exit code.
    pub exit_code: i32,
    /// Captured standard output (bounded).
    pub stdout: String,
    /// Captured standard error (bounded).
    pub stderr: String,
    /// Whether output was truncated by the byte cap.
    pub truncated: bool,
    /// Total bytes omitted by truncation.
    pub truncated_bytes: usize,
    /// Structured UI visualization payload.
    pub visualization: crate::tools::visualization::ToolVisualizationPayload,
}

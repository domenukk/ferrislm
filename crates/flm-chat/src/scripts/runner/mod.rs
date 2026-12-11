//! Script execution runners streaming typed [`ScriptRunEvent`]s.

use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use flm_agent::{
    Tool as _, ToolError,
    tools::{FsSandbox, PythonToolArgs, PythonToolResult, TOOL_NAME_PYTHON},
    types::ToolName,
};
use flm_config::workspace::WorkspaceRootAccess;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use super::{
    EXIT_CODE_SUCCESS, EXIT_CODE_TERMINATED_BY_SIGNAL, EXIT_CODE_UNCAUGHT_EXCEPTION,
    PYTHON_ARGV_INPUT_KEY, RUN_SUMMARY_TAIL_MAX_BYTES, RunScriptRequest,
    SCRIPT_EVENT_CHANNEL_CAPACITY, SYSTEM_PYTHON_BINARY, SYSTEM_SHELL_BINARY, ScriptRunEvent,
    ScriptRunOutcome, ScriptRunSummary, ScriptRunner, now_unix_ms,
};
use crate::{
    ChatApp, ChatError,
    workspace::{WorkspaceError, WorkspaceService},
};

/// Wall-clock limit for host processes spawned by the system runners.
pub(crate) const SYSTEM_SCRIPT_TIMEOUT: Duration = Duration::from_mins(5);

/// Environment variables forwarded unchanged to spawned host processes.
const FORWARDED_ENV_VARS: [&str; 6] = ["HOME", "USER", "TMPDIR", "LANG", "LC_ALL", "TERM"];

/// Additional environment variables forwarded on Windows hosts so `cmd.exe`, `sh.exe`, `bash.exe`,
/// and `python.exe` can initialize Winsock, temp dirs, and system DLL resolution after `env_clear`.
const WINDOWS_FORWARDED_ENV_VARS: [&str; 12] = [
    "SystemRoot",
    "ComSpec",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "ProgramFiles",
    "ProgramData",
    "SystemDrive",
    "windir",
];

/// Candidate executable filenames searched on `PATH` for [`ScriptRunner::SystemPython`] on Windows.
const WINDOWS_PYTHON_CANDIDATES: [&str; 2] = ["python3.exe", "python.exe"];

/// Candidate executable filenames searched on `PATH` for [`ScriptRunner::SystemShell`] on Windows.
const WINDOWS_SHELL_CANDIDATES: [&str; 2] = ["bash.exe", "sh.exe"];

/// Whether host processes can be spawned on the compilation target.
const HOST_PROCESSES_SUPPORTED: bool = cfg!(not(any(target_os = "android", target_os = "ios")));

/// Reason reported when the compilation target cannot spawn host processes.
const REASON_NO_HOST_PROCESSES: &str =
    "host processes are not available on this platform; use the embedded Python runner";

/// Reason reported when the shell policy disables host processes on desktop.
const REASON_SHELL_DISABLED: &str = "shell.enabled_on_desktop is false in the agent policy";

/// Stderr line emitted when an active script run is cancelled via [`cancel_active_script_runs`].
pub const SCRIPT_CANCELLED_STDERR_LINE: &str = "[run_script] cancelled by user";

/// Outcome reason recorded in [`ScriptRunSummary`] when a script run is cancelled.
pub const SCRIPT_CANCELLED_OUTCOME_REASON: &str = "cancelled by user";

struct ActiveScriptRunEntry {
    id: u64,
    api_key: String,
    token: flm_agent::CancellationToken,
    exec_control: Option<flm_agent::ExecutionControlHandle>,
}

static ACTIVE_SCRIPT_RUN_TOKENS: std::sync::OnceLock<std::sync::Mutex<Vec<ActiveScriptRunEntry>>> =
    std::sync::OnceLock::new();
static NEXT_SCRIPT_RUN_TOKEN_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Prefix for ephemeral run-scoped script API keys (`L106.J.2`).
pub const SCRIPT_API_KEY_PREFIX: &str = "flm_sk_script_";
/// Default daemon socket filename inside the application store directory (`L106.J.2`).
pub const DEFAULT_DAEMON_SOCKET_FILENAME: &str = "flm-daemon.sock";
/// Loopback IPv4 literal used for local OpenAI/Anthropic/Ollama base URLs (`L106.J.2`).
pub const LOOPBACK_IPV4_HOST: &str = "127.0.0.1";

/// Guard tracking an active script execution and its ephemeral `flm_sk_script_<run_id>` API key (`L106.J.2`).
#[derive(Debug)]
pub struct ActiveScriptRunGuard {
    /// Monotonic script execution identifier.
    pub id: u64,
    /// Ephemeral run-scoped bearer token (`flm_sk_script_<id>`) revoked when this guard drops.
    pub api_key: String,
    /// Cooperative cancellation token for the script run.
    pub token: flm_agent::CancellationToken,
}

impl ActiveScriptRunGuard {
    /// Registers a new active script run and mints an ephemeral `flm_sk_script_<id>` bearer token.
    #[must_use]
    pub fn register() -> Self {
        let id = NEXT_SCRIPT_RUN_TOKEN_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let api_key = format!("{SCRIPT_API_KEY_PREFIX}{id}");
        let token = flm_agent::CancellationToken::new();
        let registry = ACTIVE_SCRIPT_RUN_TOKENS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
        match registry.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
        .push(ActiveScriptRunEntry {
            id,
            api_key: api_key.clone(),
            token: token.clone(),
            exec_control: None,
        });
        Self { id, api_key, token }
    }

    /// Associates a per-run Monty [`flm_agent::ExecutionControlHandle`] so cancellation stops CPU loops immediately.
    pub fn attach_execution_control(&self, ctrl: flm_agent::ExecutionControlHandle) {
        if let Some(registry) = ACTIVE_SCRIPT_RUN_TOKENS.get() {
            let mut guard = match registry.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(entry) = guard.iter_mut().find(|entry| entry.id == self.id) {
                entry.exec_control = Some(ctrl);
            }
        }
    }
}

impl Drop for ActiveScriptRunGuard {
    fn drop(&mut self) {
        if let Some(registry) = ACTIVE_SCRIPT_RUN_TOKENS.get() {
            match registry.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            }
            .retain(|entry| entry.id != self.id);
        }
    }
}

/// Returns `true` when `api_key` is a currently active, unrevoked script API key (`L106.J.2`).
#[must_use]
pub fn is_active_script_api_key(api_key: &str) -> bool {
    let Some(registry) = ACTIVE_SCRIPT_RUN_TOKENS.get() else {
        return false;
    };
    match registry.lock() {
        Ok(g) => g.iter().any(|entry| entry.api_key == api_key),
        Err(poisoned) => poisoned
            .into_inner()
            .iter()
            .any(|entry| entry.api_key == api_key),
    }
}

/// Cancels all active workspace script runs (including Monty `ExecutionControlHandle::stop()`),
/// returning the number of runs signalled (`L80.J.2`).
#[must_use]
pub fn cancel_active_script_runs() -> usize {
    let registry = ACTIVE_SCRIPT_RUN_TOKENS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let entries: Vec<ActiveScriptRunEntry> = match registry.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
    .drain(..)
    .collect();
    let count = entries.len();
    for entry in entries {
        entry.token.cancel();
        if let Some(ctrl) = entry.exec_control {
            ctrl.stop();
        }
    }
    count
}

/// Runtime-detected availability of each [`ScriptRunner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptRunnerCaps {
    /// Whether the embedded `python` tool is registered and enabled.
    pub embedded_python: bool,
    /// Why the embedded runner is unavailable, when it is.
    pub embedded_python_reason: Option<String>,
    /// Resolved absolute path of the `python3` binary when the system runner is usable.
    pub system_python: Option<String>,
    /// Why the system Python runner is unavailable, when it is.
    pub system_python_reason: Option<String>,
    /// Whether the system shell runner is usable.
    pub system_shell: bool,
    /// Why the system shell runner is unavailable, when it is.
    pub system_shell_reason: Option<String>,
    /// Whether background automation UI controls should be visible on the active platform.
    #[serde(default)]
    pub show_background_automation_ui: bool,
    /// Whether system Python / system shell UI controls should be visible on the active platform.
    #[serde(default)]
    pub show_system_runners_ui: bool,
    /// Whether remote script download UI controls should be visible on the active platform.
    #[serde(default)]
    pub show_remote_script_download_ui: bool,
}

const DEFAULT_SCHEDULED_WORKSPACE_ROOT_ALIAS: &str = "default";
const SANDBOX_WORKSPACE_ROOT_ID: &str = "sandbox";

/// Resolves the on-disk directory of the workspace root `root_id` via [`WorkspaceService`].
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] when no such root is registered, when the root is a
/// platform document tree that Rust cannot walk, or when its directory is missing; registry
/// failures surface as [`ChatError::Io`].
pub fn resolve_workspace_root(store_dir: &Path, root_id: &str) -> Result<PathBuf, ChatError> {
    let effective_root_id = if root_id == DEFAULT_SCHEDULED_WORKSPACE_ROOT_ALIAS {
        SANDBOX_WORKSPACE_ROOT_ID
    } else {
        root_id
    };
    let workspace_io = |err: WorkspaceError| ChatError::Io {
        details: err.to_string(),
    };
    let service = WorkspaceService::for_store_dir(store_dir).map_err(workspace_io)?;
    let root = service
        .roots()
        .map_err(workspace_io)?
        .into_iter()
        .find(|root| root.id == effective_root_id)
        .ok_or_else(|| ChatError::InvalidArgument {
            reason: format!("workspace root '{root_id}' is not registered"),
        })?;
    if root.access != WorkspaceRootAccess::NativeFs {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "workspace root '{root_id}' is a platform document tree; scripts need a native \
                 filesystem root"
            ),
        });
    }
    let path = PathBuf::from(root.path_or_uri);
    if !path.is_dir() {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "workspace root '{root_id}' directory does not exist at '{}'",
                path.display()
            ),
        });
    }
    Ok(path)
}

fn is_executable_file(path: &Path) -> bool {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "candidate executable missing or unreadable");
            return false;
        }
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && (meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

/// Finds the first executable named one of `names` on `PATH`.
fn find_on_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in names {
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

const fn system_python_candidates() -> &'static [&'static str] {
    if cfg!(target_os = "windows") {
        &WINDOWS_PYTHON_CANDIDATES
    } else {
        &[SYSTEM_PYTHON_BINARY]
    }
}

const fn system_shell_candidates() -> &'static [&'static str] {
    if cfg!(target_os = "windows") {
        &WINDOWS_SHELL_CANDIDATES
    } else {
        &[SYSTEM_SHELL_BINARY]
    }
}

fn host_process_block_reason(app: &ChatApp) -> Option<String> {
    if !HOST_PROCESSES_SUPPORTED {
        return Some(REASON_NO_HOST_PROCESSES.to_owned());
    }
    if !app.inner.config.agent_config.shell.enabled_on_desktop {
        return Some(REASON_SHELL_DISABLED.to_owned());
    }
    None
}

/// Detects which runners are usable on this host right now.
#[must_use]
pub fn script_runner_capabilities(app: &ChatApp) -> ScriptRunnerCaps {
    let tools = app.tools();
    let embedded_python_reason = if !tools.contains(&ToolName::new(TOOL_NAME_PYTHON)) {
        Some(format!("tool '{TOOL_NAME_PYTHON}' is not registered"))
    } else if !tools.is_tool_enabled(TOOL_NAME_PYTHON) {
        Some(format!("tool '{TOOL_NAME_PYTHON}' is disabled by policy"))
    } else {
        None
    };

    let host_block = host_process_block_reason(app);
    let (system_python, system_python_reason) = match &host_block {
        Some(reason) => (None, Some(reason.clone())),
        None => match find_on_path(system_python_candidates()) {
            Some(path) => (Some(path.to_string_lossy().into_owned()), None),
            None => (
                None,
                Some(format!("'{SYSTEM_PYTHON_BINARY}' was not found on PATH")),
            ),
        },
    };
    let system_shell_reason = match &host_block {
        Some(reason) => Some(reason.clone()),
        None => find_on_path(system_shell_candidates())
            .is_none()
            .then(|| format!("'{SYSTEM_SHELL_BINARY}' was not found on PATH")),
    };

    let ui_vis = flm_agent::ios_appstore_policy::IosUiVisibilityProfile::for_target(
        flm_agent::HostCapabilities::detect().target_family,
        flm_agent::ios_appstore_policy::IOS_RESTRICTED_FEATURES_ENABLED,
    );
    ScriptRunnerCaps {
        embedded_python: embedded_python_reason.is_none(),
        embedded_python_reason,
        system_python,
        system_python_reason,
        system_shell: system_shell_reason.is_none(),
        system_shell_reason,
        show_background_automation_ui: ui_vis.show_background_python_cron_ui,
        show_system_runners_ui: ui_vis.show_host_pty_and_system_shell_ui,
        show_remote_script_download_ui: ui_vis.show_remote_script_download_ui,
    }
}

fn elapsed_ms(start: Instant) -> u64 {
    let elapsed = start.elapsed();
    elapsed
        .as_secs()
        .saturating_mul(1000)
        .saturating_add(u64::from(elapsed.subsec_millis()))
}

/// Sends `event`, returning `false` once the receiver has gone away.
async fn emit(tx: &mpsc::Sender<ScriptRunEvent>, event: ScriptRunEvent) -> bool {
    match tx.send(event).await {
        Ok(()) => true,
        Err(err) => {
            tracing::debug!(error = %err, "script event receiver dropped; stopping emission");
            false
        }
    }
}

fn shell_quote(arg: &str) -> String {
    if !arg.is_empty()
        && arg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | '=' | ':'))
    {
        return arg.to_owned();
    }
    format!("'{}'", arg.replace('\'', "'\\''"))
}

fn render_command_line(program: &str, script: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len().saturating_add(2));
    parts.push(shell_quote(program));
    parts.push(shell_quote(script));
    parts.extend(args.iter().map(|a| shell_quote(a)));
    parts.join(" ")
}

fn resolve_script_path(
    app: &ChatApp,
    req: &RunScriptRequest,
) -> Result<Result<(PathBuf, PathBuf), String>, ChatError> {
    let root = resolve_workspace_root(app.store_dir(), &req.root_id)?;
    let sandbox = FsSandbox::new(&root).map_err(|err| ChatError::Io {
        details: err.to_string(),
    })?;
    let resolved = match sandbox.resolve_sandboxed(&req.rel_path) {
        Ok(path) => flm_config::security::strip_windows_verbatim(path),
        Err(violation) => return Ok(Err(violation.to_string())),
    };
    if !resolved.is_file() {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "script '{}' does not exist in workspace '{}'",
                req.rel_path, req.root_id
            ),
        });
    }
    Ok(Ok((root, resolved)))
}

/// Executes `req` and streams every event into `tx`.
///
/// # Errors
/// Returns [`ChatError`] when the request cannot be resolved (unknown workspace root or script)
/// or when the interpreter payload cannot be (de)serialized. Policy refusals and unavailable
/// runners are reported as [`ScriptRunEvent::Denied`] / [`ScriptRunEvent::Unavailable`], not errors.
pub async fn run_script_into(
    app: &ChatApp,
    req: RunScriptRequest,
    tx: &mpsc::Sender<ScriptRunEvent>,
) -> Result<(), ChatError> {
    let run_guard = ActiveScriptRunGuard::register();
    let (root, script_path) = match resolve_script_path(app, &req)? {
        Ok(paths) => paths,
        Err(reason) => {
            emit(tx, ScriptRunEvent::Denied { reason }).await;
            return Ok(());
        }
    };
    match req.runner {
        ScriptRunner::EmbeddedPython => {
            run_embedded_python(app, &req, &root, &script_path, tx, &run_guard).await
        }
        ScriptRunner::SystemPython => {
            let Some(python) = system_program_or_emit(
                app,
                &req,
                tx,
                system_python_candidates(),
                SYSTEM_PYTHON_BINARY,
            )
            .await
            else {
                return Ok(());
            };
            run_host_process(app, &req, &python, &root, &script_path, tx, &run_guard).await;
            Ok(())
        }
        ScriptRunner::SystemShell => {
            let Some(shell) = system_program_or_emit(
                app,
                &req,
                tx,
                system_shell_candidates(),
                SYSTEM_SHELL_BINARY,
            )
            .await
            else {
                return Ok(());
            };
            run_host_process(app, &req, &shell, &root, &script_path, tx, &run_guard).await;
            Ok(())
        }
    }
}

async fn system_program_or_emit(
    app: &ChatApp,
    req: &RunScriptRequest,
    tx: &mpsc::Sender<ScriptRunEvent>,
    candidates: &[&str],
    display_name: &str,
) -> Option<PathBuf> {
    if let Some(reason) = host_process_block_reason(app) {
        emit(
            tx,
            ScriptRunEvent::Unavailable {
                runner: req.runner,
                reason,
            },
        )
        .await;
        return None;
    }
    if let Some(program) = find_on_path(candidates) {
        Some(program)
    } else {
        emit(
            tx,
            ScriptRunEvent::Unavailable {
                runner: req.runner,
                reason: format!("'{display_name}' was not found on PATH"),
            },
        )
        .await;
        None
    }
}

async fn run_embedded_python(
    app: &ChatApp,
    req: &RunScriptRequest,
    workspace_root: &Path,
    script_path: &Path,
    tx: &mpsc::Sender<ScriptRunEvent>,
    run_guard: &ActiveScriptRunGuard,
) -> Result<(), ChatError> {
    let cancel_token = &run_guard.token;
    let tools = app.tools();
    let tool_name = ToolName::new(TOOL_NAME_PYTHON);
    let Some(tool) = tools.get(&tool_name) else {
        emit(
            tx,
            ScriptRunEvent::Unavailable {
                runner: req.runner,
                reason: format!("tool '{TOOL_NAME_PYTHON}' is not registered"),
            },
        )
        .await;
        return Ok(());
    };
    if !tools.is_tool_enabled(TOOL_NAME_PYTHON) {
        emit(
            tx,
            ScriptRunEvent::Denied {
                reason: format!("tool '{TOOL_NAME_PYTHON}' is disabled by policy"),
            },
        )
        .await;
        return Ok(());
    }
    let forked_tool = tool
        .as_any()
        .and_then(|any| any.downcast_ref::<flm_agent::tools::PythonTool>())
        .map(|concrete| {
            build_isolated_embedded_python_tool(app, concrete, workspace_root, run_guard)
        })
        .transpose()?;
    let args_json = build_embedded_python_args_json(req, script_path, run_guard.id).await?;

    let command_line = render_command_line(
        &format!("{TOOL_NAME_PYTHON} (embedded)"),
        &req.rel_path,
        &req.args,
    );
    let started = Instant::now();
    if !emit(
        tx,
        ScriptRunEvent::Started {
            command_line,
            runner: req.runner,
            started_at_ms: now_unix_ms(),
        },
    )
    .await
    {
        return Ok(());
    }

    let exec_res = tokio::select! {
        biased;
        () = cancel_token.cancelled() => {
            if let Some(ref py_tool) = forked_tool {
                py_tool.execution_control().stop();
            }
            emit(
                tx,
                ScriptRunEvent::Stderr {
                    line: SCRIPT_CANCELLED_STDERR_LINE.to_owned(),
                },
            )
            .await;
            emit(
                tx,
                ScriptRunEvent::Exited {
                    code: EXIT_CODE_TERMINATED_BY_SIGNAL,
                    duration_ms: elapsed_ms(started),
                },
            )
            .await;
            return Ok(());
        }
        res = async {
            match forked_tool.as_ref() {
                Some(isolated) => isolated.execute(&args_json).await,
                None => tool.execute(&args_json).await,
            }
        } => res,
    };

    emit_embedded_python_outcome(req, tx, started, exec_res).await
}

fn build_isolated_embedded_python_tool(
    app: &ChatApp,
    shared_py: &flm_agent::tools::PythonTool,
    workspace_root: &Path,
    run_guard: &ActiveScriptRunGuard,
) -> Result<flm_agent::tools::PythonTool, ChatError> {
    let max_mem = shared_py.execution_control().max_memory_bytes();
    let per_run_ctrl = flm_agent::ExecutionControlHandle::new(max_mem);
    run_guard.attach_execution_control(per_run_ctrl.clone());
    let mut isolated = shared_py
        .fork_bridge_state(None)
        .with_execution_control(per_run_ctrl);
    if workspace_root.is_dir() {
        let sandbox = FsSandbox::new(workspace_root).map_err(|err| ChatError::Io {
            details: err.to_string(),
        })?;
        isolated = isolated.with_sandbox(sandbox);
    }
    isolated.set_inference_backend(Some(std::sync::Arc::clone(&app.inner.backend)));
    isolated.set_script_session_id(Some(format!("script_{}", run_guard.id)));
    let server_port = app
        .inner
        .config_service
        .hot_reload()
        .current_snapshot()
        .config
        .server
        .effective_port();
    isolated.set_embedded_server_loopback(
        Some(format!("http://{LOOPBACK_IPV4_HOST}:{server_port}")),
        Some(run_guard.api_key.clone()),
    );
    Ok(isolated)
}

async fn build_embedded_python_args_json(
    req: &RunScriptRequest,
    script_path: &Path,
    run_id: u64,
) -> Result<serde_json::Value, ChatError> {
    let source = tokio::fs::read_to_string(script_path).await?;
    let mut argv = Vec::with_capacity(req.args.len().saturating_add(1));
    argv.push(flm_agent::tools::MemoryValue::Text(req.rel_path.clone()));
    argv.extend(
        req.args
            .iter()
            .cloned()
            .map(flm_agent::tools::MemoryValue::Text),
    );
    let mut inputs = std::collections::BTreeMap::new();
    inputs.insert(
        PYTHON_ARGV_INPUT_KEY.to_owned(),
        flm_agent::tools::MemoryValue::List(argv),
    );
    let tool_args = PythonToolArgs {
        code: source,
        inputs: Some(inputs),
        session: Some(format!("script_{run_id}")),
        reset_session: Some(true),
    };
    Ok(serde_json::to_value(&tool_args)?)
}

async fn emit_embedded_python_outcome(
    req: &RunScriptRequest,
    tx: &mpsc::Sender<ScriptRunEvent>,
    started: Instant,
    exec_res: Result<serde_json::Value, ToolError>,
) -> Result<(), ChatError> {
    match exec_res {
        Ok(value) => {
            let result: PythonToolResult = serde_json::from_value(value)?;
            for line in result.stdout.lines() {
                if !emit(
                    tx,
                    ScriptRunEvent::Stdout {
                        line: line.to_owned(),
                    },
                )
                .await
                {
                    return Ok(());
                }
            }
            if !result.result.is_null() {
                let value_json = match serde_json::to_string(&result.result) {
                    Ok(json) => json,
                    Err(err) => {
                        tracing::warn!("failed to serialize script return value: {err}");
                        String::new()
                    }
                };
                emit(tx, ScriptRunEvent::ReturnValue { value_json }).await;
            }
            emit(
                tx,
                ScriptRunEvent::Exited {
                    code: EXIT_CODE_SUCCESS,
                    duration_ms: elapsed_ms(started),
                },
            )
            .await;
        }
        Err(err) => {
            emit_embedded_python_error(req, tx, started, err).await;
        }
    }
    Ok(())
}

async fn emit_embedded_python_error(
    req: &RunScriptRequest,
    tx: &mpsc::Sender<ScriptRunEvent>,
    started: Instant,
    err: ToolError,
) {
    match err {
        ToolError::PermissionDenied { reason, .. } => {
            emit(tx, ScriptRunEvent::Denied { reason }).await;
        }
        ToolError::Unavailable { detail, .. } => {
            emit(
                tx,
                ScriptRunEvent::Unavailable {
                    runner: req.runner,
                    reason: detail,
                },
            )
            .await;
        }
        err @ ToolError::Timeout { .. } => {
            emit(
                tx,
                ScriptRunEvent::Stderr {
                    line: err.to_string(),
                },
            )
            .await;
            emit(
                tx,
                ScriptRunEvent::Exited {
                    code: EXIT_CODE_TERMINATED_BY_SIGNAL,
                    duration_ms: elapsed_ms(started),
                },
            )
            .await;
        }
        err @ (ToolError::ExecutionFailed { .. }
        | ToolError::InvalidArgs { .. }
        | ToolError::UnknownTool { .. }
        | ToolError::NotFound { .. }
        | ToolError::TooLarge { .. }
        | ToolError::Internal { .. }
        | ToolError::DeniedInPlanMode { .. }) => {
            let exit_code = match &err {
                ToolError::ExecutionFailed { message, .. } => {
                    match message.trim().strip_prefix("SystemExit:") {
                        Some(raw) => match raw.trim().parse::<i32>() {
                            Ok(code) if code != EXIT_CODE_SUCCESS => code,
                            Ok(_) => EXIT_CODE_UNCAUGHT_EXCEPTION,
                            Err(parse_err) => {
                                tracing::trace!(
                                    raw = raw.trim(),
                                    error = %parse_err,
                                    "non-numeric SystemExit payload; using EXIT_CODE_UNCAUGHT_EXCEPTION"
                                );
                                EXIT_CODE_UNCAUGHT_EXCEPTION
                            }
                        },
                        None => EXIT_CODE_UNCAUGHT_EXCEPTION,
                    }
                }
                _ => EXIT_CODE_UNCAUGHT_EXCEPTION,
            };
            emit(
                tx,
                ScriptRunEvent::Stderr {
                    line: err.to_string(),
                },
            )
            .await;
            emit(
                tx,
                ScriptRunEvent::Exited {
                    code: exit_code,
                    duration_ms: elapsed_ms(started),
                },
            )
            .await;
        }
    }
}

/// Constructs the standard local LLM environment variables injected into `SystemPython` and
/// `SystemShell` script processes (`L106.J.2`).
#[must_use]
pub fn build_script_host_environment(
    server_port: u16,
    socket_path: &Path,
    api_key: &str,
) -> std::collections::BTreeMap<String, String> {
    let base_origin = format!("http://{LOOPBACK_IPV4_HOST}:{server_port}");
    let mut env = std::collections::BTreeMap::new();
    env.insert("FLM_API_KEY".to_owned(), api_key.to_owned());
    env.insert(
        "FLM_SOCKET_PATH".to_owned(),
        socket_path.to_string_lossy().into_owned(),
    );
    env.insert("OPENAI_BASE_URL".to_owned(), format!("{base_origin}/v1"));
    env.insert("OPENAI_API_KEY".to_owned(), api_key.to_owned());
    env.insert("ANTHROPIC_BASE_URL".to_owned(), base_origin.clone());
    env.insert("ANTHROPIC_API_KEY".to_owned(), api_key.to_owned());
    env.insert("OLLAMA_HOST".to_owned(), base_origin);
    env
}

fn build_host_command(
    program: &Path,
    script_path: &Path,
    args: &[String],
    cwd: &Path,
    server_port: u16,
    socket_path: &Path,
    api_key: &str,
) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(program);
    cmd.arg(script_path);
    cmd.args(args);
    cmd.env_clear();
    if let Some(path) = std::env::var_os("PATH") {
        cmd.env("PATH", path);
    }
    for var in FORWARDED_ENV_VARS {
        if let Some(value) = std::env::var_os(var) {
            cmd.env(var, value);
        }
    }
    if cfg!(target_os = "windows") {
        for var in WINDOWS_FORWARDED_ENV_VARS {
            if let Some(value) = std::env::var_os(var) {
                cmd.env(var, value);
            }
        }
    }
    for (k, v) in build_script_host_environment(server_port, socket_path, api_key) {
        cmd.env(k, v);
    }
    cmd.current_dir(cwd);
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    cmd.kill_on_drop(true);
    cmd
}

async fn pump_lines<R>(
    reader: R,
    tx: mpsc::Sender<ScriptRunEvent>,
    make: fn(String) -> ScriptRunEvent,
) where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncBufReadExt;
    let mut lines = tokio::io::BufReader::new(reader).lines();
    loop {
        match lines.next_line().await {
            Ok(Some(line)) => {
                if !emit(&tx, make(line)).await {
                    return;
                }
            }
            Ok(None) => return,
            Err(err) => {
                emit(
                    &tx,
                    ScriptRunEvent::Stderr {
                        line: format!("[run_script] failed to read process output: {err}"),
                    },
                )
                .await;
                return;
            }
        }
    }
}

async fn run_host_process(
    app: &ChatApp,
    req: &RunScriptRequest,
    program: &Path,
    root: &Path,
    script_path: &Path,
    tx: &mpsc::Sender<ScriptRunEvent>,
    run_guard: &ActiveScriptRunGuard,
) {
    let cancel_token = &run_guard.token;
    let command_line = render_command_line(
        &program.to_string_lossy(),
        &script_path.to_string_lossy(),
        &req.args,
    );
    let agent_config = &app.inner.config.agent_config;
    let decision =
        agent_config.evaluate_shell_command(agent_config.execution_mode(), &command_line);
    // `AskUser` is satisfied by the explicit user gesture that issued this request.
    if decision.is_denied() {
        emit(
            tx,
            ScriptRunEvent::Denied {
                reason: format!(
                    "command '{command_line}' is blocked by the shell policy or denylist"
                ),
            },
        )
        .await;
        return;
    }

    let server_port = app
        .inner
        .config_service
        .hot_reload()
        .current_snapshot()
        .config
        .server
        .effective_port();
    let socket_path = app.store_dir().join(DEFAULT_DAEMON_SOCKET_FILENAME);
    let mut cmd = build_host_command(
        program,
        script_path,
        &req.args,
        root,
        server_port,
        &socket_path,
        &run_guard.api_key,
    );
    let started = Instant::now();
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            emit(
                tx,
                ScriptRunEvent::Unavailable {
                    runner: req.runner,
                    reason: format!("failed to spawn '{}': {err}", program.display()),
                },
            )
            .await;
            return;
        }
    };
    if !emit(
        tx,
        ScriptRunEvent::Started {
            command_line,
            runner: req.runner,
            started_at_ms: now_unix_ms(),
        },
    )
    .await
    {
        return;
    }

    let stdout_task = child.stdout.take().map(|out| {
        crate::ownership::spawn_managed(
            crate::ownership::AsyncTaskKind::Subprocess,
            pump_lines(out, tx.clone(), |line| ScriptRunEvent::Stdout { line }),
        )
    });
    let stderr_task = child.stderr.take().map(|err| {
        crate::ownership::spawn_managed(
            crate::ownership::AsyncTaskKind::Subprocess,
            pump_lines(err, tx.clone(), |line| ScriptRunEvent::Stderr { line }),
        )
    });

    finish_host_child_execution(
        &mut child,
        cancel_token,
        tx,
        started,
        stdout_task,
        stderr_task,
    )
    .await;
}

async fn finish_host_child_execution(
    child: &mut tokio::process::Child,
    cancel_token: &flm_agent::CancellationToken,
    tx: &mpsc::Sender<ScriptRunEvent>,
    started: Instant,
    stdout_task: Option<tokio::task::JoinHandle<()>>,
    stderr_task: Option<tokio::task::JoinHandle<()>>,
) {
    let (code, aborted_by_cancel_or_timeout) =
        await_host_child_with_timeout(child, cancel_token, tx).await;
    for task in [stdout_task, stderr_task].into_iter().flatten() {
        if aborted_by_cancel_or_timeout {
            task.abort();
        } else if let Err(join_err) = task.await {
            tracing::warn!(error = %join_err, "script output pump task failed");
        }
    }
    emit(
        tx,
        ScriptRunEvent::Exited {
            code,
            duration_ms: elapsed_ms(started),
        },
    )
    .await;
}

async fn await_host_child_with_timeout(
    child: &mut tokio::process::Child,
    cancel_token: &flm_agent::CancellationToken,
    tx: &mpsc::Sender<ScriptRunEvent>,
) -> (i32, bool) {
    let mut aborted_by_cancel_or_timeout = false;
    let code = tokio::select! {
        biased;
        () = cancel_token.cancelled() => {
            aborted_by_cancel_or_timeout = true;
            if let Err(kill_err) = child.kill().await {
                tracing::warn!(error = %kill_err, "failed to kill cancelled script process");
            }
            emit(
                tx,
                ScriptRunEvent::Stderr {
                    line: SCRIPT_CANCELLED_STDERR_LINE.to_owned(),
                },
            )
            .await;
            EXIT_CODE_TERMINATED_BY_SIGNAL
        }
        wait_res = tokio::time::timeout(SYSTEM_SCRIPT_TIMEOUT, child.wait()) => {
            match wait_res {
                Ok(Ok(status)) => status.code().unwrap_or(EXIT_CODE_TERMINATED_BY_SIGNAL),
                Ok(Err(err)) => {
                    emit(
                        tx,
                        ScriptRunEvent::Stderr {
                            line: format!("[run_script] failed to wait for process: {err}"),
                        },
                    )
                    .await;
                    EXIT_CODE_TERMINATED_BY_SIGNAL
                }
                Err(elapsed) => {
                    aborted_by_cancel_or_timeout = true;
                    if let Err(kill_err) = child.kill().await {
                        tracing::warn!(error = %kill_err, "failed to kill timed-out script process");
                    }
                    emit(
                        tx,
                        ScriptRunEvent::Stderr {
                            line: format!(
                                "[run_script] killed after exceeding {}s timeout ({elapsed})",
                                SYSTEM_SCRIPT_TIMEOUT.as_secs()
                            ),
                        },
                    )
                    .await;
                    EXIT_CODE_TERMINATED_BY_SIGNAL
                }
            }
        }
    };
    (code, aborted_by_cancel_or_timeout)
}

mod runner_tail;
pub use runner_tail::{collect_run_summary, spawn_script_run};

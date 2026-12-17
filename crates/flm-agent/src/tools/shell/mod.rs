#![cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
//! Desktop-only shell execution agent tool (`L16.12` / `L70.A.3`): `Permission::Dangerous`,
//! bounded timeouts, output truncation, [`ShellEnvPolicy`] filtering, and process-group cleanup.
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};

/// Default command execution timeout for desktop shell invocations (30 seconds).
pub use flm_config::DEFAULT_SHELL_TIMEOUT;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    shell_env::ShellEnvPolicy,
    shell_sandbox::{ContainmentWarning, NetworkContainment, SandboxPolicy},
};
use crate::{
    config::{AgentConfig, SessionExecutionMode},
    hardening::truncate_tool_result,
    names::{ARG_COMMAND, ARG_CWD, ARG_TIMEOUT_SECS, TOOL_NAME_SHELL},
    permission::Permission,
    tool::{TOOL_RESULT_MAX_BYTES, Tool, ToolError, ToolFuture, ToolSpec},
    tools::schedule::types::duration_to_millis,
    types::ToolName,
};
/// Upper limit cap on shell command execution timeout (300 seconds / 5 minutes).
pub const MAX_SHELL_TIMEOUT: Duration = Duration::from_mins(5);
/// Interval at which the shell watchdog re-samples the child's RSS against the memory cap.
///
/// Cancellation is *not* polled at this interval: the watchdog also waits on the
/// [`crate::execution_control::ExecutionControlHandle`] notifier and wakes immediately on `stop`.
pub const WATCHDOG_RSS_SAMPLE_INTERVAL: Duration = Duration::from_millis(25);
/// `setpgid(0, 0)` argument: the child becomes leader of a new process group whose id equals
/// its own pid (see `std::os::unix::process::CommandExt::process_group`).
#[cfg(unix)]
const NEW_PROCESS_GROUP: i32 = 0;
/// Preferred Unix shell binaries when `bash` is installed on the host.
#[cfg(not(target_os = "windows"))]
const UNIX_BASH_PATHS: &[&str] = &["/bin/bash", "/usr/bin/bash"];
/// Relative path naming the session's current working directory.
const CURRENT_DIR: &str = ".";
/// Temp-directory environment variables redirected to the per-turn sandbox temp dir.
const TEMP_DIR_ENV_VARS: &[&str] = &["TMPDIR", "TMP", "TEMP"];
/// Per-turn `CARGO_TARGET_DIR` subdirectory beneath the sandbox temp dir.
const TURN_CARGO_TARGET_SUBDIR: &str = "cargo-target";
/// Prefix of the denial returned when kernel containment cannot be established (`L164.A.2`).
pub const ERR_MSG_CONTAINMENT_UNAVAILABLE: &str =
    "shell subprocess refused: OS kernel containment could not be established";
/// Owns the child's process group for the lifetime of one shell invocation.
///
/// [`ProcessGroupGuard::kill_group`] sends `SIGKILL` to the *whole* group (child plus any
/// backgrounded grandchildren). `Drop` does the same unless [`ProcessGroupGuard::disarm`] was
/// called after a normal exit, so a future cancelled from above (registry timeout, agent abort)
/// also reaps the tree instead of leaving `sleep 30 &`-style orphans behind.
pub use crate::process_group::ProcessGroupGuard;
#[derive(Debug)]
enum WatchdogOutcome {
    Cancelled,
    Error(ToolError),
}
/// One shell invocation routed through policy, snapshot, and dispatch (`L164.A.1`).
#[derive(Debug, Clone, Copy)]
struct GuardedInvocation<'a> {
    command: &'a str,
    cwd: Option<&'a Path>,
    timeout_secs: Option<u64>,
    daemon: bool,
}
/// Shell execution tool bound to `WorkspaceContext` (`L73.A.1`).
#[derive(Debug, Clone)]
pub struct ShellTool {
    spec: ToolSpec,
    custom_timeout: Option<Duration>,
    max_timeout: Duration,
    default_cwd: Option<PathBuf>,
    config: Arc<std::sync::RwLock<AgentConfig>>,
    execution_mode: SessionExecutionMode,
    execution_control: crate::execution_control::ExecutionControlHandle,
    env_policy: ShellEnvPolicy,
    custom_env_policy: bool,
    workspace_root: Option<PathBuf>,
    workspace_context: Option<crate::sandbox::SharedWorkspaceContext>,
    containment_sandbox: Option<flm_vcs::WorkspaceContainmentSandbox>,
    workspace_containment_enabled: bool,
    sandbox_policy: SandboxPolicy,
    network_override: Option<NetworkContainment>,
    terminal_sink: Option<Arc<dyn crate::terminal::TerminalExecutionSink>>,
}
/// Strongly typed arguments for the shell execution tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ShellArgs {
    /// Command line string.
    #[serde(alias = "cmd")]
    pub command: String,
    /// Optional working directory.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Optional timeout in seconds.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Whether to run as a detached background daemon (`AsyncTaskKind::Daemon`) that remains alive when the parent agent turn is stopped.
    #[serde(default)]
    pub daemon: bool,
}
/// Strongly typed execution result payload for the shell tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShellResult<'a> {
    /// Executed command string.
    pub command: &'a str,
    /// Process exit code.
    pub exit_code: i32,
    /// Process standard output stream text.
    pub stdout: String,
    /// Process standard error stream text.
    pub stderr: String,
    /// Whether standard output or error were truncated.
    pub truncated: bool,
    /// Number of truncated bytes across stdout and stderr.
    pub truncated_bytes: usize,
    /// Rich interactive tool visualization payload (`ShellCommandCard`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visualization: Option<super::visualization::ToolVisualizationPayload>,
    /// Kernel containment degradation for this invocation, if any (`L164.A.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub containment_warning: Option<ContainmentWarning>,
}
fn generate_unique_shell_turn_id() -> String {
    let mut bytes = [0_u8; 12];
    #[cfg(not(target_arch = "wasm32"))]
    if let Err(err) = rustls::crypto::aws_lc_rs::default_provider()
        .secure_random
        .fill(&mut bytes)
    {
        tracing::warn!(error = ?err, "CSPRNG fill failed in generate_unique_shell_turn_id");
    }
    #[cfg(target_arch = "wasm32")]
    if let Err(err) = getrandom::getrandom(&mut bytes) {
        tracing::warn!(error = ?err, "wasm32 getrandom failed in generate_unique_shell_turn_id");
    }
    let mut out = String::with_capacity(24);
    for b in bytes {
        let _ignored = std::fmt::Write::write_fmt(&mut out, format_args!("{b:02x}"));
    }
    out
}

fn build_env_policy_for_shell(shell: &flm_config::ShellConfig) -> ShellEnvPolicy {
    let base = if shell.full_shell {
        ShellEnvPolicy::full_desktop()
    } else {
        ShellEnvPolicy::default()
    };
    if shell.env_passthrough.is_empty() {
        base
    } else {
        base.with_passthrough_vars(shell.env_passthrough.iter().map(String::as_str))
    }
}

impl ShellTool {
    /// Creates a new `ShellTool` with the required security configuration.
    #[must_use]
    pub fn new(config: AgentConfig) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_shell_description());
        let initial_root = if config.sandbox.app_local_root.trim().is_empty() {
            flm_config::security::resolve_writable_temp_dir()
                .join(crate::registry::FALLBACK_WORKSPACE_DIR_NAME)
        } else {
            crate::config::expand_tilde(Path::new(&config.sandbox.app_local_root))
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Err(err) = std::fs::create_dir_all(&initial_root) {
            tracing::debug!(?err, path = %initial_root.display(), "failed to create initial shell root");
        }
        #[cfg(not(target_arch = "wasm32"))]
        let resolved_default_cwd = flm_config::security::canonicalize_clean(&initial_root).unwrap_or_else(|err| {
            tracing::debug!(?err, path = %initial_root.display(), "failed to canonicalize initial shell root");
            initial_root
        });
        #[cfg(target_arch = "wasm32")]
        let resolved_default_cwd = initial_root;
        let full_shell = config.shell.full_shell;
        let env_policy = build_env_policy_for_shell(&config.shell);
        let initial_execution_mode = config.execution.default_mode;
        Self {
            spec,
            custom_timeout: None,
            max_timeout: MAX_SHELL_TIMEOUT,
            default_cwd: Some(resolved_default_cwd),
            config: Arc::new(std::sync::RwLock::new(config)),
            execution_mode: initial_execution_mode,
            execution_control: crate::execution_control::ExecutionControlHandle::default(),
            env_policy,
            custom_env_policy: false,
            workspace_root: None,
            workspace_context: None,
            containment_sandbox: None,
            workspace_containment_enabled: !full_shell,
            sandbox_policy: SandboxPolicy::default(),
            network_override: None,
            terminal_sink: None,
        }
    }
    /// Returns a snapshot of the currently active [`AgentConfig`] (`L108.A.2`).
    #[must_use]
    pub fn current_config(&self) -> AgentConfig {
        self.config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
    /// Live-updates the active [`AgentConfig`] (`shell.use_internal_shell`, timeouts, and command policies) without recreating the tool (`L108.A.2`).
    pub fn update_live_config(&self, config: AgentConfig) {
        *self
            .config
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = config;
    }
    /// Executes a shell command with the given arguments (`L108.A.2`).
    ///
    /// # Errors
    ///
    /// Returns a [`ToolError`] if execution fails, policy forbids execution, or parameters are invalid.
    pub async fn call(&self, args: &Value) -> Result<Value, ToolError> {
        self.execute_async(args).await
    }
    fn effective_default_timeout(&self) -> Duration {
        self.custom_timeout
            .unwrap_or_else(|| self.current_config().agent.tool_timeout())
    }
    /// Attaches an optional [`crate::terminal::TerminalExecutionSink`] for live terminal mirroring (`L92.B.1`).
    #[must_use]
    pub fn with_terminal_sink(
        mut self,
        sink: Arc<dyn crate::terminal::TerminalExecutionSink>,
    ) -> Self {
        self.terminal_sink = Some(sink);
        self
    }
    /// Attaches a shared [`crate::sandbox::SharedWorkspaceContext`] (`L73.A.1`).
    #[must_use]
    pub fn with_workspace_context(mut self, ctx: crate::sandbox::SharedWorkspaceContext) -> Self {
        let root_path = ctx.snapshot().root.path;
        self.default_cwd = Some(root_path.clone());
        let root_str = root_path.to_string_lossy().into_owned();
        let turn_id = generate_unique_shell_turn_id();
        self.containment_sandbox = Some(flm_vcs::WorkspaceContainmentSandbox::new(
            &root_str, &turn_id,
        ));
        self.workspace_root = Some(root_path);
        self.workspace_context = Some(ctx);
        self.workspace_containment_enabled = !self.current_config().shell.full_shell;
        self
    }
    /// Attaches a shared [`crate::execution_control::ExecutionControlHandle`] so shell processes can be cancelled or paused.
    #[must_use]
    pub fn with_execution_control(
        mut self,
        control: crate::execution_control::ExecutionControlHandle,
    ) -> Self {
        self.execution_control = control;
        self
    }
    /// Replaces the [`ShellEnvPolicy`] that decides which parent environment variables child processes receive.
    #[must_use]
    pub fn with_env_policy(mut self, policy: ShellEnvPolicy) -> Self {
        self.env_policy = policy;
        self.custom_env_policy = true;
        self
    }
    /// Environment policy applied to every spawned child process.
    #[must_use]
    pub const fn env_policy(&self) -> &ShellEnvPolicy {
        &self.env_policy
    }
    /// Configures the security policy configuration.
    #[must_use]
    pub fn with_config(mut self, config: AgentConfig) -> Self {
        if !self.custom_env_policy {
            self.env_policy = build_env_policy_for_shell(&config.shell);
        } else if config.shell.full_shell {
            self.env_policy = ShellEnvPolicy::full_desktop();
        }
        if config.shell.full_shell {
            self.workspace_containment_enabled = false;
        }
        self.config = Arc::new(std::sync::RwLock::new(config));
        self
    }
    /// Configures the session execution mode.
    #[must_use]
    pub const fn with_execution_mode(mut self, mode: SessionExecutionMode) -> Self {
        self.execution_mode = mode;
        self
    }
    /// Configures default execution timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.custom_timeout = Some(timeout);
        self
    }
    /// Configures the upper bound a caller-supplied `timeout_secs` is clamped to (defaults to [`MAX_SHELL_TIMEOUT`]).
    #[must_use]
    pub const fn with_max_timeout(mut self, max_timeout: Duration) -> Self {
        self.max_timeout = max_timeout;
        self
    }
    /// Configures a default working directory and binds workspace containment (`L80.J.1`).
    #[must_use]
    pub fn with_default_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        let path = cwd.into();
        if let Err(err) = std::fs::create_dir_all(&path) {
            tracing::debug!(?err, path = %path.display(), "failed to create default_cwd");
        }
        let canonical = flm_config::security::canonicalize_clean(&path).unwrap_or_else(|err| {
            tracing::debug!(?err, path = %path.display(), "failed to canonicalize default_cwd");
            path
        });
        self.default_cwd = Some(canonical.clone());
        match crate::sandbox::WorkspaceContext::new(&canonical) {
            Ok(ctx) => {
                self.workspace_context = Some(crate::sandbox::SharedWorkspaceContext::new(ctx));
            }
            Err(err) => {
                tracing::debug!(error = %err, path = %canonical.display(), "failed to initialize WorkspaceContext for default_cwd");
            }
        }
        let root_str = canonical.to_string_lossy().into_owned();
        let turn_id = generate_unique_shell_turn_id();
        self.containment_sandbox = Some(flm_vcs::WorkspaceContainmentSandbox::new(
            &root_str, &turn_id,
        ));
        self.workspace_root = Some(canonical);
        self
    }
    /// Configures the workspace root directory and enables OS kernel containment (`L71.C.2`).
    #[must_use]
    pub fn with_workspace_root(mut self, root: impl Into<PathBuf>) -> Self {
        let path = root.into();
        let canonical = flm_config::security::canonicalize_clean(&path).unwrap_or_else(|err| {
            tracing::warn!(error = %err, path = %path.display(), "workspace root could not be canonicalised; using the path as given");
            path.clone()
        });
        self.default_cwd = Some(canonical.clone());
        match crate::sandbox::WorkspaceContext::new(&canonical) {
            Ok(ctx) => {
                self.workspace_context = Some(crate::sandbox::SharedWorkspaceContext::new(ctx));
            }
            Err(err) => {
                tracing::debug!(error = %err, path = %canonical.display(), "failed to initialize WorkspaceContext for workspace_root");
            }
        }
        let root_str = canonical.to_string_lossy().into_owned();
        let turn_id = generate_unique_shell_turn_id();
        self.containment_sandbox = Some(flm_vcs::WorkspaceContainmentSandbox::new(
            &root_str, &turn_id,
        ));
        self.workspace_root = Some(canonical);
        self.workspace_containment_enabled = !self.current_config().shell.full_shell;
        self
    }

    /// Returns a clone of this [`ShellTool`] with an independent [`crate::sandbox::SharedWorkspaceContext`]
    /// so `cd` mutations in one conversation do not bleed into other conversations.
    #[must_use]
    pub fn fork_workspace_context(&self) -> Self {
        let mut forked = self.clone();
        forked.workspace_context = self
            .workspace_context
            .as_ref()
            .map(|ws| crate::sandbox::SharedWorkspaceContext::new(ws.snapshot()));
        forked
    }
    /// Configures a first-party [`flm_vcs::WorkspaceContainmentSandbox`] and enables OS kernel containment.
    #[must_use]
    pub fn with_containment_sandbox(
        mut self,
        sandbox: flm_vcs::WorkspaceContainmentSandbox,
    ) -> Self {
        let root_path = PathBuf::from(sandbox.workspace_root());
        if self.default_cwd.is_none() {
            self.default_cwd = Some(root_path.clone());
        }
        self.workspace_root = Some(root_path);
        self.containment_sandbox = Some(sandbox);
        self.workspace_containment_enabled = !self.current_config().shell.full_shell;
        self
    }
    /// Enables or disables OS kernel containment (Landlock on Linux, Seatbelt on macOS).
    #[must_use]
    pub const fn with_workspace_containment(mut self, enabled: bool) -> Self {
        self.workspace_containment_enabled = enabled;
        self
    }
    /// Sets the policy applied when OS kernel containment is unavailable (`L164.A.2`).
    ///
    /// Defaults to [`SandboxPolicy::FailClosed`].
    #[must_use]
    pub const fn with_sandbox_policy(mut self, policy: SandboxPolicy) -> Self {
        self.sandbox_policy = policy;
        self
    }
    /// Overrides the network restriction otherwise derived from the execution mode via
    /// [`NetworkContainment::for_execution_mode`] (`L164.A.2`).
    #[must_use]
    pub const fn with_network_containment(mut self, network: NetworkContainment) -> Self {
        self.network_override = Some(network);
        self
    }
    /// Effective network restriction for contained subprocesses.
    #[must_use]
    pub const fn network_containment(&self) -> NetworkContainment {
        match self.network_override {
            Some(network) => network,
            None => NetworkContainment::for_execution_mode(self.execution_mode),
        }
    }
    /// Returns whether workspace containment is currently enabled and configured with a workspace root.
    #[must_use]
    pub fn is_workspace_containment_enabled(&self) -> bool {
        !self.current_config().shell.full_shell
            && self.workspace_containment_enabled
            && (self.containment_sandbox.is_some() || self.workspace_root.is_some())
    }
    /// Returns the active [`flm_vcs::WorkspaceContainmentSandbox`] if configured.
    #[must_use]
    pub const fn containment_sandbox(&self) -> Option<&flm_vcs::WorkspaceContainmentSandbox> {
        self.containment_sandbox.as_ref()
    }
    /// Returns the active workspace root directory if configured.
    #[must_use]
    pub fn workspace_root(&self) -> Option<&Path> {
        self.workspace_root.as_deref()
    }
    pub(super) const fn effective_network_containment(
        &self,
        egress_proxy_port: Option<std::num::NonZeroU16>,
    ) -> NetworkContainment {
        match (self.network_containment(), egress_proxy_port) {
            (NetworkContainment::Unrestricted, Some(proxy_port)) => {
                NetworkContainment::DenyTcpExceptProxy { proxy_port }
            }
            (base, _) => base,
        }
    }
    fn build_process_sandbox_config(
        &self,
        egress_proxy_port: Option<std::num::NonZeroU16>,
    ) -> Option<super::shell_sandbox::ProcessSandboxConfig> {
        if !self.workspace_containment_enabled {
            return None;
        }
        let config = if let Some(sandbox) = &self.containment_sandbox {
            Some(super::shell_sandbox::ProcessSandboxConfig::from_containment_sandbox(sandbox))
        } else {
            self.workspace_root
                .as_deref()
                .map(super::shell_sandbox::ProcessSandboxConfig::from_workspace_root)
        };
        let network = self.effective_network_containment(egress_proxy_port);
        config.map(|cfg| cfg.with_network(network))
    }
    #[cfg(not(target_os = "windows"))]
    fn resolve_unix_shell_program(&self) -> String {
        let cfg = self.current_config();
        if let Some(explicit) = cfg.shell.shell_program.as_deref() {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
        if cfg.shell.full_shell
            && let Ok(env_shell) = std::env::var("SHELL")
        {
            let trimmed = env_shell.trim();
            if !trimmed.is_empty() && Path::new(trimmed).exists() {
                return trimmed.to_owned();
            }
        }
        for candidate in UNIX_BASH_PATHS {
            if Path::new(candidate).exists() {
                return (*candidate).to_owned();
            }
        }
        for candidate in ["/bin/sh", "/system/bin/sh", "/usr/bin/sh"] {
            if Path::new(candidate).exists() {
                return candidate.to_owned();
            }
        }
        "sh".to_owned()
    }
    fn validate_working_directory(
        &self,
        cwd_opt: Option<&str>,
    ) -> Result<Option<PathBuf>, ToolError> {
        if let Some(raw_cwd) = cwd_opt {
            let raw_trimmed = raw_cwd.trim();
            if raw_trimmed.is_empty() {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("argument '{ARG_CWD}' cannot be empty"),
                });
            }
            let trimmed = super::shell_env::normalize_virtual_cwd(raw_trimmed);
            if self.current_config().shell.full_shell {
                let expanded = crate::config::expand_tilde(Path::new(trimmed));
                let resolved = if expanded.is_absolute() {
                    expanded
                } else if let Some(ws_ctx) = &self.workspace_context {
                    ws_ctx.effective_cwd().join(expanded)
                } else if let Some(base) = &self.default_cwd {
                    base.join(expanded)
                } else {
                    expanded
                };
                if !resolved.exists() {
                    return Err(ToolError::NotFound {
                        name: self.name().clone(),
                        detail: format!("working directory does not exist: '{raw_trimmed}'"),
                    });
                }
                if !resolved.is_dir() {
                    return Err(ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason: format!("working directory is not a directory: '{raw_trimmed}'"),
                    });
                }
                return Ok(Some(resolved));
            }
            let workspace = self.cwd_confinement_workspace()?;
            let path = workspace.resolve(Path::new(trimmed)).map_err(|err| {
                ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::Dangerous,
                    reason: err.to_string(),
                }
            })?;
            if !path.exists() {
                return Err(ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("working directory does not exist: '{raw_trimmed}'"),
                });
            }
            if !path.is_dir() {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("working directory is not a directory: '{raw_trimmed}'"),
                });
            }
            Ok(Some(path))
        } else {
            let candidate = if let Some(ws_ctx) = &self.workspace_context {
                let confined =
                    ws_ctx
                        .snapshot()
                        .resolve(Path::new(CURRENT_DIR))
                        .map_err(|err| ToolError::PermissionDenied {
                            name: self.name().clone(),
                            permission: Permission::Dangerous,
                            reason: err.to_string(),
                        })?;
                Some(confined)
            } else {
                self.default_cwd.clone()
            };
            Ok(candidate.map(super::shell_env::ensure_usable_cwd))
        }
    }

    /// Workspace that confines a caller-supplied `cwd` in restricted mode (`L164.A.4`): the
    /// session context when bound, otherwise a context rooted at the workspace root / default
    /// cwd. Absolute paths outside it and symlinks escaping it are rejected.
    pub(super) fn cwd_confinement_workspace(
        &self,
    ) -> Result<crate::sandbox::WorkspaceContext, ToolError> {
        if let Some(ws_ctx) = &self.workspace_context {
            return Ok(ws_ctx.snapshot());
        }
        let Some(root) = self
            .workspace_root
            .as_deref()
            .or(self.default_cwd.as_deref())
        else {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Dangerous,
                reason: format!(
                    "argument '{ARG_CWD}' cannot be confined: no workspace root is configured"
                ),
            });
        };
        crate::sandbox::WorkspaceContext::new(root).map_err(|err| ToolError::PermissionDenied {
            name: self.name().clone(),
            permission: Permission::Dangerous,
            reason: err.to_string(),
        })
    }
    pub(super) fn parse_leading_cd_command(command: &str) -> Option<(&str, Option<&str>)> {
        let trimmed = command.trim();
        let rest = trimmed.strip_prefix("cd ")?;
        let rest = rest.trim_start();
        if let Some((dir, tail)) = rest.split_once("&&") {
            Some((
                dir.trim().trim_matches('"').trim_matches('\''),
                Some(tail.trim()),
            ))
        } else if let Some((dir, tail)) = rest.split_once(';') {
            let tail_trimmed = tail.trim();
            Some((
                dir.trim().trim_matches('"').trim_matches('\''),
                (!tail_trimmed.is_empty()).then_some(tail_trimmed),
            ))
        } else {
            Some((rest.trim().trim_matches('"').trim_matches('\''), None))
        }
    }

    pub(super) fn resolve_timeout(
        &self,
        timeout_secs_opt: Option<u64>,
    ) -> Result<Duration, ToolError> {
        match timeout_secs_opt {
            Some(secs) => {
                if secs == 0 {
                    return Err(ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason: format!("argument '{ARG_TIMEOUT_SECS}' must be greater than zero"),
                    });
                }
                let requested = Duration::from_secs(secs);
                if requested > self.max_timeout {
                    Ok(self.max_timeout)
                } else {
                    Ok(requested)
                }
            }
            None => Ok(self.effective_default_timeout()),
        }
    }

    /// Builds the child command with environment policy, process group, and kernel containment.
    ///
    /// Returns the containment warning to surface on the result, if any (`L164.A.2`).
    pub(super) fn build_tokio_command(
        &self,
        command: &str,
        cwd: Option<&Path>,
        max_memory_bytes: usize,
        daemon: bool,
        egress_proxy_port: Option<std::num::NonZeroU16>,
    ) -> Result<(tokio::process::Command, Option<ContainmentWarning>), ToolError> {
        #[cfg(target_os = "windows")]
        let mut cmd = {
            tracing::trace!(max_memory_bytes, "building windows shell command");
            let cfg = self.current_config();
            let explicit_prog = cfg
                .shell
                .shell_program
                .as_deref()
                .filter(|s| !s.trim().is_empty());
            let is_posix_cmd = command.trim() == "pwd"
                || command.starts_with("pwd ")
                || command.starts_with("sleep ")
                || command.contains(" sleep ")
                || command.contains(';')
                || command.contains("${")
                || command.contains("echo -n")
                || command.contains("echo '")
                || command.starts_with("find ")
                || command.contains(" mv ")
                || command.starts_with("mv ")
                || command.starts_with("rm ")
                || command.starts_with("sed ");
            let sh_available = explicit_prog.is_none()
                && is_posix_cmd
                && match std::process::Command::new("sh")
                    .args(["-c", "true"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                {
                    Ok(st) => st.success(),
                    Err(probe_err) => {
                        tracing::trace!(error = %probe_err, "POSIX sh probe unavailable; falling back to cmd.exe");
                        false
                    }
                };
            let prog = if let Some(p) = explicit_prog {
                p
            } else if sh_available {
                "sh"
            } else {
                "cmd.exe"
            };
            let mut c = tokio::process::Command::new(prog);
            let prog_lower = prog.to_ascii_lowercase();
            if prog_lower.contains("pwsh") || prog_lower.contains("powershell") {
                c.args(["-NoProfile", "-NonInteractive", "-Command", command]);
            } else if prog_lower == "sh"
                || prog_lower.ends_with("/sh")
                || prog_lower.ends_with("\\sh")
                || prog_lower.ends_with("sh.exe")
                || prog_lower.ends_with("bash")
                || prog_lower.ends_with("bash.exe")
            {
                c.args(["-c", command]);
            } else if command.trim() == "cd" {
                c.args(["/C", "echo \\\\?\\%CD% & cd"]);
            } else if command.trim() == "pwd" {
                c.args(["/C", "cd"]);
            } else {
                c.args(["/C", command]);
            }
            c
        };

        #[cfg(not(target_os = "windows"))]
        let mut cmd = {
            tracing::trace!(max_memory_bytes, "building unix shell command");
            let shell_prog = self.resolve_unix_shell_program();
            let mut c = tokio::process::Command::new(&shell_prog);
            c.args(["-c", command]);
            c
        };

        // Deny-by-default (or full desktop env when `[shell].full_shell = true`), plus workspace venv auto-activation.
        let venv_root = super::shell_env::resolve_venv_workspace_root(
            cwd,
            self.workspace_root
                .as_deref()
                .or(self.default_cwd.as_deref()),
        );
        if self.custom_env_policy {
            self.env_policy.apply_to_with_workspace(&mut cmd, venv_root);
        } else {
            let live_policy = build_env_policy_for_shell(&self.current_config().shell);
            live_policy.apply_to_with_workspace(&mut cmd, venv_root);
        }

        if std::env::var_os(crate::rust_diagnostics::ENV_CARGO_BUILD_JOBS).is_none() {
            cmd.env(
                crate::rust_diagnostics::ENV_CARGO_BUILD_JOBS,
                crate::rust_diagnostics::DEFAULT_CARGO_BUILD_JOBS,
            );
        }
        if std::env::var_os(crate::rust_diagnostics::ENV_CARGO_PROFILE_DEV_DEBUG).is_none() {
            cmd.env(
                crate::rust_diagnostics::ENV_CARGO_PROFILE_DEV_DEBUG,
                crate::rust_diagnostics::DEFAULT_CARGO_DEBUG_ZERO,
            );
        }
        if std::env::var_os(crate::rust_diagnostics::ENV_CARGO_PROFILE_TEST_DEBUG).is_none() {
            cmd.env(
                crate::rust_diagnostics::ENV_CARGO_PROFILE_TEST_DEBUG,
                crate::rust_diagnostics::DEFAULT_CARGO_DEBUG_ZERO,
            );
        }
        if std::env::var_os(crate::rust_diagnostics::ENV_RUST_TEST_THREADS).is_none() {
            cmd.env(
                crate::rust_diagnostics::ENV_RUST_TEST_THREADS,
                crate::rust_diagnostics::DEFAULT_RUST_TEST_THREADS,
            );
        }

        cmd.kill_on_drop(!daemon);
        // New process group with pgid == child pid so timeout/cancel can `killpg` the whole
        // tree (grandchildren included) instead of only the direct `sh` child.
        #[cfg(unix)]
        cmd.process_group(NEW_PROCESS_GROUP);

        let containment_warning = self.install_containment(&mut cmd, egress_proxy_port)?;

        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        cmd.stdin(Stdio::piped());

        if let Some(dir) = cwd {
            let clean_dir = flm_config::security::strip_windows_verbatim(dir.to_path_buf());
            cmd.current_dir(clean_dir);
        }

        Ok((cmd, containment_warning))
    }

    /// Prepares kernel containment in the parent and installs the child-side `pre_exec` hook.
    ///
    /// Fails closed under [`SandboxPolicy::FailClosed`] when containment cannot be established.
    pub(super) fn install_containment(
        &self,
        cmd: &mut tokio::process::Command,
        egress_proxy_port: Option<std::num::NonZeroU16>,
    ) -> Result<Option<ContainmentWarning>, ToolError> {
        if !self.is_workspace_containment_enabled() {
            return Ok(None);
        }
        let Some(sandbox_cfg) = self.build_process_sandbox_config(egress_proxy_port) else {
            return Err(ToolError::Internal {
                name: self.name().clone(),
                message: "workspace containment enabled without a workspace root".to_owned(),
            });
        };
        let prepared = sandbox_cfg.prepare(self.sandbox_policy).map_err(|err| {
            ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Dangerous,
                reason: format!("{ERR_MSG_CONTAINMENT_UNAVAILABLE}: {err}"),
            }
        })?;
        if let Some(turn_tmp) = sandbox_cfg.turn_tmp_dir() {
            for var in TEMP_DIR_ENV_VARS {
                cmd.env(var, turn_tmp);
            }
            if std::env::var_os(crate::rust_diagnostics::ENV_CARGO_TARGET_DIR).is_none() {
                cmd.env(
                    crate::rust_diagnostics::ENV_CARGO_TARGET_DIR,
                    turn_tmp.join(TURN_CARGO_TARGET_SUBDIR),
                );
            }
        }
        let (kernel, warning) = prepared.into_parts();
        if let Some(kernel) = kernel {
            #[cfg(unix)]
            // SAFETY: the closure runs in the forked child before `execve`;
            // `KernelContainment::apply_in_child` issues only async-signal-safe raw syscalls and
            // performs no allocation, logging, or locking. All state was prepared in the parent.
            unsafe {
                cmd.pre_exec(move || kernel.apply_in_child());
            }
            #[cfg(not(unix))]
            return Err(ToolError::Internal {
                name: self.name().clone(),
                message: format!(
                    "kernel containment {kernel:?} cannot be installed on a non-unix target"
                ),
            });
        }
        Ok(warning)
    }

    pub(super) fn is_background_shell_command(command: &str) -> bool {
        const IMPLICIT_DAEMON_MARKERS: [&str; 8] = [
            "http.server",
            "uvicorn ",
            "gunicorn ",
            "flask run",
            "npm run dev",
            "vite ",
            "flm serve",
            "--daemon",
        ];
        let trimmed = command.trim();
        if trimmed.starts_with("nohup ")
            || trimmed.contains(" nohup ")
            || trimmed.starts_with("setsid ")
            || trimmed.contains(" setsid ")
            || trimmed.contains(" disown")
        {
            return true;
        }
        if trimmed.ends_with('&')
            && !trimmed.ends_with("&&")
            && !trimmed.ends_with(">&")
            && !trimmed.ends_with("<&")
        {
            return true;
        }
        let bytes = trimmed.as_bytes();
        for (idx, &b) in bytes.iter().enumerate() {
            if b != b'&' {
                continue;
            }
            let prev = idx.checked_sub(1).and_then(|p| bytes.get(p)).copied();
            let next = bytes.get(idx + 1).copied();
            if matches!(prev, Some(b'&' | b'>' | b'<')) || matches!(next, Some(b'&' | b'>')) {
                continue;
            }
            let before_amp = trimmed.get(..idx).unwrap_or("");
            if IMPLICIT_DAEMON_MARKERS
                .iter()
                .any(|marker| before_amp.contains(marker))
            {
                return true;
            }
        }
        false
    }
}

mod shell_exec;

pub mod shell_stdin;
pub use shell_stdin::*;

mod shell_daemon;
#[cfg(test)]
mod shell_daemon_tests;
mod shell_tail;
pub use shell_tail::MAX_IN_FLIGHT_PIPE_CAPTURE_BYTES;

//! Pure-Rust in-process POSIX applet terminal engine (`L92.A.1`).

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_box::{
    AllowedWorkspaceRoots, AutomatedApprovalBroker, BoxCommandHandler, BoxEnv, BoxError, BoxVfs,
    CommandOutput, CommandSafetyPolicy, InMemoryBoxVfs, execute_pipeline_with_policy,
    policy::CommandApprovalDecision,
};
use flm_common::{Clock, Instant, terminal::TerminalEngineKind};

use super::{
    TerminalEngine, TerminalEvent,
    block::{CommandBlockIdGenerator, TerminalCommandBlock, TerminalExecutionOrigin},
    error::{TerminalError, validate_terminal_cwd_path},
    slicer::TerminalTracebackSlicer,
};

mod flm_box_python;
mod flm_box_python_standalone;
pub(crate) use flm_box_python::{
    BoxPythonExecHooks, BoxPythonStreamCallback, BoxPythonToolDispatcher,
    drive_box_python_repl_snippet_full, resolve_confined_box_path,
    sandboxed_python_tool_names_slice,
};
pub use flm_box_python::{
    MontyAgentBridgeMethod, MontyBoxCommandHandler, MontyHostBridgeError, MontyHostBridgeProvider,
    MontyLlmBridgeMethod, MontyMobileBridgeMethod, MontyModelDescriptor,
};

mod flm_box_rust;
pub use flm_box_rust::{
    APPLET_CARGO, APPLET_CLIPPY, APPLET_RUSTC, APPLET_RUSTFMT, RustBoxCommandHandler,
};

const DEFAULT_WORKSPACE_PATH: &str = "/workspace";
const ENV_KEY_PWD: &str = "PWD";

pub(crate) fn try_normalize_box_cwd_path(path: &Path) -> Result<String, TerminalError> {
    validate_terminal_cwd_path(path)?;
    let raw = path.to_string_lossy().replace('\\', "/");
    if raw.is_empty() {
        return Ok(DEFAULT_WORKSPACE_PATH.to_owned());
    }
    let abs = if raw.starts_with('/') {
        raw
    } else {
        format!("/{raw}")
    };
    flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &abs)
        .map_err(|err| TerminalError::InvalidCwd(err.to_string()))
}

pub(crate) fn normalize_box_cwd_path(path: &Path) -> String {
    try_normalize_box_cwd_path(path).unwrap_or_else(|err| {
        tracing::debug!(error = %err, "normalize_box_cwd_path fell back to default workspace");
        DEFAULT_WORKSPACE_PATH.to_owned()
    })
}

/// Composite [`BoxCommandHandler`] combining Python, Rust, and VCS applets.
///
/// Combines [`MontyBoxCommandHandler`] (`python`/`python3`),
/// [`RustBoxCommandHandler`] (`cargo`/`rustc`/`rustfmt`/`clippy`), and
/// [`flm_vcs::JjVcsBoxCommandHandler`] (`git`/`jj`) inside [`FlmBoxEngine`] and `ShellTool`.
#[derive(Debug, Clone)]
pub struct FlmBoxCompositeHandler {
    python: MontyBoxCommandHandler,
    rust: RustBoxCommandHandler,
    vfs: Arc<dyn BoxVfs>,
    workspace_root: String,
    vcs: Arc<std::sync::Mutex<Option<flm_vcs::JjVcsBoxCommandHandler>>>,
}

impl FlmBoxCompositeHandler {
    /// Creates a new composite handler for an in-memory `BoxVfs`, eagerly initializing the baseline `JjWorkspaceEngine` commit in RAM.
    #[must_use]
    pub fn for_vfs(vfs: Arc<dyn BoxVfs>, workspace_root: &str) -> Self {
        let initial_vcs = match flm_vcs::JjWorkspaceEngine::new_box_vfs(
            Arc::clone(&vfs),
            workspace_root,
        ) {
            Ok(eng) => Some(flm_vcs::JjVcsBoxCommandHandler::new(Arc::new(
                std::sync::Mutex::new(eng),
            ))),
            Err(err) => {
                tracing::debug!(error = %err, workspace_root, "Failed to initialize baseline JjWorkspaceEngine for FlmBoxCompositeHandler");
                None
            }
        };
        Self {
            python: MontyBoxCommandHandler,
            rust: RustBoxCommandHandler,
            vfs,
            workspace_root: workspace_root.to_owned(),
            vcs: Arc::new(std::sync::Mutex::new(initial_vcs)),
        }
    }

    /// Creates a composite handler for a host directory (`OsBoxVfs`), lazily initializing `JjWorkspaceEngine`.
    #[must_use]
    pub fn for_host_vfs(vfs: Arc<dyn BoxVfs>, workspace_root: &str) -> Self {
        Self {
            python: MontyBoxCommandHandler,
            rust: RustBoxCommandHandler,
            vfs,
            workspace_root: workspace_root.to_owned(),
            vcs: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Creates a default host composite handler rooted at the current working directory.
    #[must_use]
    pub fn with_defaults() -> Self {
        let cwd_path = std::env::current_dir().unwrap_or_else(|_err| PathBuf::from("/"));
        let abs = cwd_path.canonicalize().unwrap_or(cwd_path);
        let root_norm = flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &abs.to_string_lossy())
            .unwrap_or_else(|_err| flm_box::ROOT_SLASH.to_owned());
        let vfs: Arc<dyn BoxVfs> =
            Arc::new(flm_box::OsBoxVfs::with_virtual_root(&root_norm, &root_norm));
        Self::for_host_vfs(vfs, &root_norm)
    }
}

impl BoxCommandHandler for FlmBoxCompositeHandler {
    fn supports(&self, applet: &str) -> bool {
        self.python.supports(applet)
            || self.rust.supports(applet)
            || flm_box::VcsOrSshAppletKind::try_from_str(applet).is_some()
    }

    fn execute(
        &self,
        applet: &str,
        args: &[String],
        vfs: &dyn BoxVfs,
        env: &mut BoxEnv,
    ) -> Result<CommandOutput, BoxError> {
        if self.python.supports(applet) {
            return self.python.execute(applet, args, vfs, env);
        }
        if self.rust.supports(applet) {
            return self.rust.execute(applet, args, vfs, env);
        }
        if flm_box::VcsOrSshAppletKind::try_from_str(applet).is_some() {
            let mut slot = self.vcs.lock().map_err(|err| BoxError::IoError {
                path: env.cwd.clone(),
                detail: format!("vcs composite lock poisoned: {err}"),
            })?;
            if slot.is_none() {
                let eng = flm_vcs::JjWorkspaceEngine::new_box_vfs(
                    Arc::clone(&self.vfs),
                    &self.workspace_root,
                )
                .map_err(|err| BoxError::IoError {
                    path: self.workspace_root.clone(),
                    detail: format!(
                        "failed initializing JjWorkspaceEngine for '{applet}' at '{}': {err}",
                        self.workspace_root
                    ),
                })?;
                *slot = Some(flm_vcs::JjVcsBoxCommandHandler::new(Arc::new(
                    std::sync::Mutex::new(eng),
                )));
            }
            if let Some(ref handler) = *slot {
                return handler.execute(applet, args, vfs, env);
            }
        }
        Err(BoxError::InvalidArgument {
            applet: applet.to_owned(),
            detail: format!("unsupported command '{applet}'"),
        })
    }
}

/// Pure-Rust in-process POSIX execution engine backed by `flm-box` (`L92.A.1`).
pub struct FlmBoxEngine {
    in_memory_vfs: InMemoryBoxVfs,
    box_vfs: Arc<dyn BoxVfs>,
    root_path: String,
    is_host_backed: bool,
    env: BoxEnv,
    safety_policy: CommandSafetyPolicy,
    id_gen: CommandBlockIdGenerator,
    output_stream: Vec<u8>,
    events: Vec<TerminalEvent>,
    last_cwd: PathBuf,
}

impl fmt::Debug for FlmBoxEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FlmBoxEngine")
            .field("cwd", &self.last_cwd)
            .field("root_path", &self.root_path)
            .field("output_stream_bytes", &self.output_stream.len())
            .field("events_count", &self.events.len())
            .finish_non_exhaustive()
    }
}

impl FlmBoxEngine {
    /// Creates a new [`FlmBoxEngine`] initialized at `/workspace` with embedded `monty` Python and `JjWorkspaceEngine` (`git`/`jj`) support.
    #[must_use]
    pub fn new() -> Self {
        Self::with_shared_vfs(InMemoryBoxVfs::new(DEFAULT_WORKSPACE_PATH))
    }

    /// Creates a new [`FlmBoxEngine`] rooted directly at `cwd` without executing a shell `cd` command (`L181.B`).
    #[must_use]
    pub fn with_cwd(cwd: impl AsRef<Path>) -> Self {
        let cwd_path = cwd.as_ref();
        let cwd_norm = cwd_path.to_string_lossy().replace('\\', "/");
        let root = if cwd_norm == DEFAULT_WORKSPACE_PATH
            || cwd_norm.starts_with(&format!("{DEFAULT_WORKSPACE_PATH}/"))
        {
            DEFAULT_WORKSPACE_PATH.to_owned()
        } else if cwd_norm.starts_with('/') {
            cwd_norm
        } else {
            DEFAULT_WORKSPACE_PATH.to_owned()
        };
        let vfs = InMemoryBoxVfs::new(&root);
        let mut engine = Self::with_shared_vfs(vfs);
        engine.set_cwd(cwd_path);
        if engine.env.cwd != root
            && let Err(err) = engine.box_vfs.create_dir_all(&engine.env.cwd)
        {
            tracing::debug!(cwd = %engine.env.cwd, error = %err, "FlmBoxEngine initial cwd mkdir skipped");
        }
        engine
    }

    /// Creates a new [`FlmBoxEngine`] sharing `vfs` with an external [`super::MontyReplEngine`].
    #[must_use]
    pub fn with_shared_vfs(vfs: InMemoryBoxVfs) -> Self {
        let root = BoxVfs::root_path(&vfs).to_owned();
        let vfs_arc: Arc<dyn BoxVfs> = Arc::new(vfs.clone());
        let handler = Arc::new(FlmBoxCompositeHandler::for_vfs(Arc::clone(&vfs_arc), &root));
        let mut env = BoxEnv::new(&root).with_external_handler(handler);
        env.vars.insert(ENV_KEY_PWD.to_owned(), root.clone());
        let safety_policy =
            CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![root.clone()]));
        Self {
            in_memory_vfs: vfs,
            box_vfs: vfs_arc,
            root_path: root.clone(),
            is_host_backed: false,
            env,
            safety_policy,
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
            last_cwd: PathBuf::from(root),
        }
    }

    /// Returns the active working directory of this `flm-box` session (`L181.B`).
    #[must_use]
    pub fn cwd(&self) -> &Path {
        Path::new(&self.env.cwd)
    }

    /// Creates a new [`FlmBoxEngine`] backed by an arbitrary shared [`BoxVfs`] (such as `OsBoxVfs`) rooted at `root_path`.
    #[must_use]
    pub fn with_box_vfs(vfs: Arc<dyn BoxVfs>, root_path: impl Into<String>) -> Self {
        let root_raw = root_path.into();
        let root_norm = match flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &root_raw) {
            Ok(norm) => norm,
            Err(err) => {
                tracing::debug!(error = %err, root_raw, "normalizing FlmBoxEngine root_path fallback");
                root_raw
            }
        };
        let handler = Arc::new(FlmBoxCompositeHandler::for_host_vfs(
            Arc::clone(&vfs),
            &root_norm,
        ));
        let mut env = BoxEnv::new(&root_norm).with_external_handler(handler);
        env.vars.insert(ENV_KEY_PWD.to_owned(), root_norm.clone());
        let safety_policy =
            CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![root_norm.clone()]));
        Self {
            in_memory_vfs: InMemoryBoxVfs::new(DEFAULT_WORKSPACE_PATH),
            box_vfs: vfs,
            last_cwd: PathBuf::from(&root_norm),
            root_path: root_norm,
            is_host_backed: true,
            env,
            safety_policy,
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Borrows the internal in-memory virtual filesystem (used on zero-subprocess sandboxed sessions).
    #[must_use]
    pub const fn vfs(&self) -> &InMemoryBoxVfs {
        &self.in_memory_vfs
    }

    /// Borrows the active [`BoxVfs`] backing command execution.
    #[must_use]
    pub fn box_vfs(&self) -> &dyn BoxVfs {
        self.box_vfs.as_ref()
    }

    /// Borrows the virtual execution environment.
    #[must_use]
    pub const fn env(&self) -> &BoxEnv {
        &self.env
    }

    /// Compute context-aware `Tab` completions (`sh` applets, `--flags`, `$ENV`, and `BoxVfs` paths) (`L116.C.1`).
    #[must_use]
    pub fn complete_input(
        &self,
        line: &str,
        cursor_byte_pos: usize,
    ) -> super::completion::TerminalCompletionResult {
        super::completion::complete_terminal_input(
            TerminalEngineKind::FlmBox,
            line,
            cursor_byte_pos,
            Some(self.box_vfs.as_ref()),
            Some(&self.env),
            &std::collections::BTreeMap::new(),
        )
    }

    /// Tokenize and classify `line` into semantic syntax-highlighting spans (`L116.C.1`).
    #[must_use]
    pub fn highlight_input(&self, line: &str) -> Vec<super::completion::HighlightedSpan> {
        super::completion::highlight_terminal_input(TerminalEngineKind::FlmBox, line)
    }

    /// Fallibly sets the active working directory, rejecting `\0`, `\r`, and `\n` (`L181.B`).
    ///
    /// # Errors
    /// Returns [`TerminalError::InvalidCwd`] if `cwd` contains `\0`, `\r`, `\n`, or cannot be normalized.
    pub fn try_set_cwd(&mut self, cwd: impl AsRef<Path>) -> Result<PathBuf, TerminalError> {
        let normalized = try_normalize_box_cwd_path(cwd.as_ref())?;
        if self.is_host_backed
            && normalized != self.root_path
            && !normalized.starts_with(&format!("{}/", self.root_path))
        {
            return Err(TerminalError::InvalidCwd(format!(
                "path '{normalized}' escapes host workspace root '{}'",
                self.root_path
            )));
        }
        if !self.box_vfs.is_dir(&normalized)
            && let Err(err) = self.box_vfs.mkdir_p(&normalized)
        {
            tracing::debug!(error = %err, path = %normalized, "FlmBoxEngine::try_set_cwd failed to mkdir_p");
        }
        self.env.cwd.clone_from(&normalized);
        self.env
            .vars
            .insert(ENV_KEY_PWD.to_owned(), normalized.clone());
        let allowed = if self.is_host_backed || normalized.starts_with(&self.root_path) {
            vec![self.root_path.clone()]
        } else {
            vec![self.root_path.clone(), normalized.clone()]
        };
        self.safety_policy = CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(allowed));
        let updated = PathBuf::from(normalized);
        self.last_cwd.clone_from(&updated);
        Ok(updated)
    }

    /// Sets the active working directory directly without invoking a shell command (`L181.B`).
    ///
    /// Leaves the active working directory unchanged if `cwd` contains `\0`, `\r`, or `\n`.
    pub fn set_cwd(&mut self, cwd: impl AsRef<Path>) {
        if let Err(err) = self.try_set_cwd(cwd) {
            tracing::debug!(error = %err, "FlmBoxEngine::set_cwd rejected invalid working directory");
        }
    }
}

impl Default for FlmBoxEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalEngine for FlmBoxEngine {
    fn engine_kind(&self) -> TerminalEngineKind {
        TerminalEngineKind::FlmBox
    }

    fn init(&mut self) -> Result<(), TerminalError> {
        let preserved_cwd = try_normalize_box_cwd_path(&self.last_cwd)?;
        if !self.box_vfs.is_dir(&preserved_cwd)
            && let Err(err) = self.box_vfs.mkdir_p(&preserved_cwd)
        {
            tracing::debug!(error = %err, path = %preserved_cwd, "FlmBoxEngine::init failed to mkdir_p");
        }
        let handler = if self.is_host_backed {
            Arc::new(FlmBoxCompositeHandler::for_host_vfs(
                Arc::clone(&self.box_vfs),
                &self.root_path,
            ))
        } else {
            Arc::new(FlmBoxCompositeHandler::for_vfs(
                Arc::clone(&self.box_vfs),
                &preserved_cwd,
            ))
        };
        let mut next_env = BoxEnv::new(&preserved_cwd).with_external_handler(handler);
        next_env
            .vars
            .insert(ENV_KEY_PWD.to_owned(), preserved_cwd.clone());
        self.env = next_env;
        let allowed = if self.is_host_backed || preserved_cwd.starts_with(&self.root_path) {
            vec![self.root_path.clone()]
        } else {
            vec![self.root_path.clone(), preserved_cwd.clone()]
        };
        self.safety_policy = CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(allowed));
        self.last_cwd = PathBuf::from(preserved_cwd);
        self.output_stream.clear();
        self.events.clear();
        Ok(())
    }

    fn exec(&mut self, command: &str) -> Result<TerminalCommandBlock, TerminalError> {
        let block_id = self.id_gen.allocate_next();
        let start_time = Instant::now();
        let started_at = Clock::now_epoch_ms();

        let approval_broker = AutomatedApprovalBroker::new(CommandApprovalDecision::AllowOnce);
        let output = execute_pipeline_with_policy(
            command,
            self.box_vfs.as_ref(),
            &mut self.env,
            &self.safety_policy,
            &approval_broker,
        )
        .map_err(|e| TerminalError::Box(e.to_string()))?;
        let duration_ms = match u64::try_from(start_time.elapsed().as_millis()) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "Elapsed millis overflowed u64 in FlmBoxEngine::exec");
                u64::MAX
            }
        };

        let stdout_bytes = output.stdout.into_bytes();
        let stderr_bytes = output.stderr.into_bytes();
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
        self.events.push(TerminalEvent::Exit {
            exit_code: output.exit_code,
        });

        let current_cwd = PathBuf::from(&self.env.cwd);
        if current_cwd != self.last_cwd {
            self.events.push(TerminalEvent::CwdChanged {
                new_cwd: current_cwd.clone(),
            });
            self.last_cwd = current_cwd;
        }

        let combined_text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&stdout_bytes),
            String::from_utf8_lossy(&stderr_bytes)
        );
        let diagnostics = TerminalTracebackSlicer::slice(&combined_text);

        Ok(TerminalCommandBlock::new(
            block_id,
            TerminalEngineKind::FlmBox,
            command,
            TerminalExecutionOrigin::UserInteractive,
            (started_at, duration_ms),
            (stdout_bytes, stderr_bytes),
            (Some(output.exit_code), diagnostics),
        ))
    }

    fn stream_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.output_stream)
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
    fn set_cwd(&mut self, cwd: &Path) {
        Self::set_cwd(self, cwd);
    }

    fn current_cwd(&self) -> Option<PathBuf> {
        Some(PathBuf::from(&self.env.cwd))
    }

    fn complete_input(
        &self,
        line: &str,
        cursor_byte_pos: usize,
    ) -> super::completion::TerminalCompletionResult {
        Self::complete_input(self, line, cursor_byte_pos)
    }

    fn complete_session_input(
        &self,
        line: &str,
        cursor_byte_pos: usize,
    ) -> super::completion::TerminalCompletionResult {
        Self::complete_input(self, line, cursor_byte_pos)
    }

    fn sync_cwd(&mut self, cwd: &Path) {
        Self::set_cwd(self, cwd);
    }
}

/// Executes a shell pipeline via `flm-box` directly against a host directory (`OsBoxVfs`),
/// denying commands classified as `RequiresApproval` unless explicitly authorized.
///
/// # Errors
///
/// Returns [`crate::tool::ToolError`] if pipeline execution fails.
pub fn execute_internal_box_shell_on_host(
    tool_name: &crate::types::ToolName,
    command: &str,
    host_root: &Path,
    cwd: Option<&Path>,
    workspace_context: Option<&crate::sandbox::SharedWorkspaceContext>,
) -> Result<serde_json::Value, crate::tool::ToolError> {
    execute_internal_box_shell_on_host_with_approval(
        tool_name,
        command,
        host_root,
        cwd,
        workspace_context,
        false,
    )
}

/// Executes a shell pipeline via `flm-box` directly against `host_root`, passing an explicit
/// `approval_granted` flag governing `CommandSafetyPolicy` `RequiresApproval` commands.
///
/// # Errors
///
/// Returns [`crate::tool::ToolError`] if pipeline execution or policy validation fails.
pub fn execute_internal_box_shell_on_host_with_approval(
    tool_name: &crate::types::ToolName,
    command: &str,
    host_root: &Path,
    cwd: Option<&Path>,
    workspace_context: Option<&crate::sandbox::SharedWorkspaceContext>,
    approval_granted: bool,
) -> Result<serde_json::Value, crate::tool::ToolError> {
    let canonical_root = host_root
        .canonicalize()
        .unwrap_or_else(|_err| host_root.to_path_buf());
    let root_str =
        flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &canonical_root.to_string_lossy())
            .unwrap_or_else(|_err| canonical_root.to_string_lossy().into_owned());
    let initial_cwd = cwd
        .and_then(|p| match p.canonicalize() {
            Ok(can) => Some(can),
            Err(err) => {
                tracing::debug!(path = %p.display(), error = %err, "Failed to canonicalize requested CWD; falling back to canonical root");
                None
            }
        })
        .unwrap_or_else(|| canonical_root.clone());
    let initial_cwd_str =
        flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &initial_cwd.to_string_lossy())
            .unwrap_or_else(|_err| initial_cwd.to_string_lossy().into_owned());

    let os_vfs = flm_box::OsBoxVfs::with_virtual_root(&root_str, &root_str);
    let vfs_arc: Arc<dyn BoxVfs> =
        Arc::new(flm_box::OsBoxVfs::with_virtual_root(&root_str, &root_str));
    let handler = Arc::new(FlmBoxCompositeHandler::for_host_vfs(vfs_arc, &root_str));
    let mut box_env = BoxEnv::new(&initial_cwd_str).with_external_handler(handler);
    let safety_policy = CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![root_str]));
    let decision = if approval_granted {
        CommandApprovalDecision::AllowOnce
    } else {
        CommandApprovalDecision::Deny
    };
    let approval_broker = AutomatedApprovalBroker::new(decision);
    let output = execute_pipeline_with_policy(
        command,
        &os_vfs,
        &mut box_env,
        &safety_policy,
        &approval_broker,
    )
    .map_err(|err| crate::tool::ToolError::ExecutionFailed {
        name: tool_name.clone(),
        message: format!("internal flm-box shell error: {err}"),
    })?;

    if box_env.cwd != initial_cwd_str
        && let Some(ws_ctx) = workspace_context
        && let Err(chdir_err) = ws_ctx.chdir(&box_env.cwd)
    {
        tracing::warn!(error = %chdir_err, cwd = %box_env.cwd, "Failed to update workspace context CWD");
    }

    let max_out = flm_box::DEFAULT_MAX_BOX_OUTPUT_BYTES;
    let (stdout_capped, out_trunc, out_bytes) =
        crate::hardening::truncate_tool_result(&output.stdout, max_out);
    let (stderr_capped, err_trunc, err_bytes) =
        crate::hardening::truncate_tool_result(&output.stderr, max_out);

    let truncated = out_trunc || err_trunc;
    let truncated_bytes = out_bytes + err_bytes;
    let viz = crate::tools::visualization::ToolVisualizationPayload::ShellCommand(
        crate::tools::visualization::ShellCommandPayload {
            command: command.to_owned(),
            cwd: Some(box_env.cwd),
            exit_code: output.exit_code,
            stdout: stdout_capped.clone(),
            stderr: stderr_capped.clone(),
            duration_ms: 0,
            truncated,
        },
    );

    serde_json::to_value(InternalShellExecutionOutput {
        command: command.to_owned(),
        engine: "internal".to_owned(),
        exit_code: output.exit_code,
        stdout: stdout_capped,
        stderr: stderr_capped,
        truncated,
        truncated_bytes,
        visualization: viz,
    })
    .map_err(|err| crate::tool::ToolError::ExecutionFailed {
        name: crate::types::ToolName::new("shell"),
        message: format!("failed serializing InternalShellExecutionOutput: {err}"),
    })
}

/// Strongly-typed response returned by internal `flm-box` shell execution.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct InternalShellExecutionOutput {
    /// Executed shell command string.
    pub command: String,
    /// Execution engine identifier (`"internal"`).
    pub engine: String,
    /// Process exit code (`0` on success).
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

/// Builds a shared `(FlmBoxEngine, MontyReplEngine)` pair backed by the same workspace VFS.
///
/// When `mount_host_dir` is `true` and `host_root` exists on disk, both engines share an
/// [`flm_box::OsBoxVfs`] rooted at `host_root`. Otherwise both share a zero-host-IO [`InMemoryBoxVfs`]
/// rooted at `/workspace`.
#[must_use]
pub fn create_shared_box_and_repl_engines(
    host_root: &Path,
    mount_host_dir: bool,
) -> (FlmBoxEngine, super::MontyReplEngine) {
    if mount_host_dir && host_root.exists() {
        let canonical = match std::fs::canonicalize(host_root) {
            Ok(c) => c,
            Err(err) => {
                tracing::debug!(error = %err, root = %host_root.display(), "shared VFS canonicalize fallback");
                host_root.to_path_buf()
            }
        };
        let raw = canonical.to_string_lossy();
        let root_norm = match flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &raw) {
            Ok(n) => n,
            Err(err) => {
                tracing::debug!(error = %err, raw = %raw, "shared VFS normalize fallback");
                raw.into_owned()
            }
        };
        let shared: Arc<dyn BoxVfs> =
            Arc::new(flm_box::OsBoxVfs::with_virtual_root(&root_norm, &root_norm));
        let box_eng = FlmBoxEngine::with_box_vfs(Arc::clone(&shared), root_norm.clone());
        let repl_eng = super::MontyReplEngine::with_box_vfs(shared, root_norm);
        (box_eng, repl_eng)
    } else {
        let mem = InMemoryBoxVfs::new(DEFAULT_WORKSPACE_PATH);
        let box_eng = FlmBoxEngine::with_shared_vfs(mem.clone());
        let repl_eng = super::MontyReplEngine::with_shared_vfs(mem);
        (box_eng, repl_eng)
    }
}

/// Completes a shell line against a host directory without instantiating a full session engine.
#[must_use]
pub fn complete_against_host_dir(
    engine_kind: TerminalEngineKind,
    host_root: &Path,
    cwd: &Path,
    line: &str,
    cursor_byte_pos: usize,
) -> super::completion::TerminalCompletionResult {
    let empty_vars = std::collections::BTreeMap::new();
    if engine_kind == TerminalEngineKind::MontyRepl || !host_root.exists() {
        return super::completion::complete_terminal_input(
            engine_kind,
            line,
            cursor_byte_pos,
            None,
            None,
            &empty_vars,
        );
    }
    let root_raw = host_root.to_string_lossy();
    let root_norm = match flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &root_raw) {
        Ok(n) => n,
        Err(err) => {
            tracing::trace!(error = %err, "complete_against_host_dir root fallback");
            root_raw.into_owned()
        }
    };
    let cwd_raw = cwd.to_string_lossy();
    let cwd_norm = match flm_box::normalize_vfs_path(&root_norm, &cwd_raw) {
        Ok(n) => n,
        Err(err) => {
            tracing::trace!(error = %err, "complete_against_host_dir cwd fallback");
            root_norm.clone()
        }
    };
    let vfs = flm_box::OsBoxVfs::with_virtual_root(&root_norm, &root_norm);
    let env = BoxEnv::new(&cwd_norm);
    super::completion::complete_terminal_input(
        engine_kind,
        line,
        cursor_byte_pos,
        Some(&vfs),
        Some(&env),
        &empty_vars,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flm_box_engine_enforces_command_safety_policy() {
        let mut engine = FlmBoxEngine::new();
        engine
            .vfs()
            .write_file("/workspace/.env", b"SECRET_KEY=topsecret\n")
            .expect("seed .env");

        let denied_env = engine
            .exec("cat /workspace/.env")
            .expect_err("reading .env must be denied by CommandSafetyPolicy");
        assert!(
            matches!(&denied_env, TerminalError::Box(msg) if msg.contains("HardDeny") || msg.contains(".env")),
            "unexpected error for cat /workspace/.env: {denied_env:?}"
        );

        let denied_echo = engine
            .exec("echo ~/.ssh/id_ed25519")
            .expect_err("echo referencing ~/.ssh/id_ed25519 must be denied by CommandSafetyPolicy");
        assert!(
            matches!(&denied_echo, TerminalError::Box(msg) if msg.contains("HardDeny") || msg.contains("forbidden") || msg.contains(".ssh")),
            "unexpected error for echo ~/.ssh/id_ed25519: {denied_echo:?}"
        );

        let denied_rm = engine
            .exec("rm -rf /")
            .expect_err("destructive rm -rf / must be denied by CommandSafetyPolicy");
        assert!(
            matches!(&denied_rm, TerminalError::Box(_)),
            "unexpected error for rm -rf /: {denied_rm:?}"
        );
    }
}

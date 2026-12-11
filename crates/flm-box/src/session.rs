#![forbid(unsafe_code)]
//! Ergonomic, self-contained [`BoxSession`] API bundling a [`BoxVfs`], [`BoxEnv`], and
//! [`CommandSafetyPolicy`] for drop-in use across crates and external applications.

use std::{path::Path, sync::Arc};

use crate::{
    applets::{execute_applet, execute_pipeline, execute_pipeline_with_policy},
    multicall::{BoxExecutionMode, build_host_vfs_and_env_with_mode},
    policy::{AllowedWorkspaceRoots, CommandEvaluation, CommandSafetyPolicy, UserApprovalBroker},
    vfs::{
        BoxCommandHandler, BoxEnv, BoxError, BoxPlatformProfile, BoxVfs, CommandOutput,
        DEFAULT_ROOT_PATH, InMemoryBoxVfs, OsBoxVfs,
    },
};

/// High-level session bundling a virtual filesystem `V`, execution environment [`BoxEnv`],
/// and three-tier [`CommandSafetyPolicy`].
///
/// # Examples
/// ```
/// use flm_box::BoxSession;
///
/// let mut session = BoxSession::in_memory("/workspace");
/// session
///     .write_file("/workspace/hello.txt", b"alpha\nbeta\n")
///     .expect("write");
/// let out = session.exec("cat hello.txt | grep beta").expect("exec");
/// assert_eq!(out.stdout, "beta\n");
/// ```
#[derive(Debug)]
pub struct BoxSession<V: BoxVfs = InMemoryBoxVfs> {
    vfs: V,
    env: BoxEnv,
    policy: CommandSafetyPolicy,
}

impl BoxSession<InMemoryBoxVfs> {
    /// Creates an isolated in-memory sandboxed session rooted at `root_path` (e.g. `"/workspace"`).
    #[must_use]
    pub fn in_memory(root_path: &str) -> Self {
        let vfs = InMemoryBoxVfs::new(root_path);
        let root = vfs.root_path().to_owned();
        let env = BoxEnv::new(&root);
        let policy = CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![root]));
        Self { vfs, env, policy }
    }
}

impl Default for BoxSession<InMemoryBoxVfs> {
    fn default() -> Self {
        Self::in_memory(DEFAULT_ROOT_PATH)
    }
}

impl BoxSession<OsBoxVfs> {
    /// Creates a sandboxed host filesystem session jailed to `workspace_root`.
    #[must_use]
    pub fn sandboxed_host(workspace_root: impl AsRef<Path>) -> Self {
        let mode = BoxExecutionMode::Sandboxed {
            workspace_root: workspace_root.as_ref().to_path_buf(),
        };
        let (vfs, env) = build_host_vfs_and_env_with_mode(&mode);
        let root = vfs.root_path().to_owned();
        let policy = CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![root]));
        Self { vfs, env, policy }
    }

    /// Creates an unsandboxed host filesystem session rooted at `/`.
    #[must_use]
    pub fn unsandboxed_host() -> Self {
        let (vfs, env) = build_host_vfs_and_env_with_mode(&BoxExecutionMode::UnsandboxedHost);
        let root = vfs.root_path().to_owned();
        let policy = CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![root]));
        Self { vfs, env, policy }
    }
}

impl<V: BoxVfs> BoxSession<V> {
    /// Wraps any custom [`BoxVfs`] implementation into a [`BoxSession`] rooted at `cwd`.
    #[must_use]
    pub fn new(vfs: V, cwd: &str) -> Self {
        let env = BoxEnv::new(cwd);
        let root = vfs.root_path().to_owned();
        let policy =
            CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![root, env.cwd.clone()]));
        Self { vfs, env, policy }
    }

    /// Sets the interactive shell/process display name (defaults to `"flm-box"`).
    #[must_use]
    pub fn with_shell_name(mut self, name: impl Into<String>) -> Self {
        self.env = self.env.with_shell_name(name);
        self
    }

    /// Sets an environment variable in the session.
    #[must_use]
    pub fn with_var(mut self, key: &str, value: &str) -> Self {
        self.env.set_var(key, value);
        self
    }

    /// Populates `stdin` for the next executed command or pipeline.
    #[must_use]
    pub fn with_stdin(mut self, stdin: &str) -> Self {
        self.env = self.env.with_stdin(stdin);
        self
    }

    /// Attaches an external [`BoxCommandHandler`] (e.g. Python runtime or VCS engine).
    #[must_use]
    pub fn with_command_handler(mut self, handler: Arc<dyn BoxCommandHandler>) -> Self {
        self.env = self.env.with_external_handler(handler);
        self
    }

    /// Overrides the [`CommandSafetyPolicy`] for [`Self::exec_authorized`] and [`Self::classify`].
    #[must_use]
    pub fn with_safety_policy(mut self, policy: CommandSafetyPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Overrides the allowed workspace roots on the session's [`CommandSafetyPolicy`].
    #[must_use]
    pub fn with_allowed_roots(mut self, roots: AllowedWorkspaceRoots) -> Self {
        self.policy = CommandSafetyPolicy::new(roots);
        self
    }

    /// Overrides the maximum output byte budget before middle-elision (`<N bytes omitted>`).
    #[must_use]
    pub const fn with_max_output_bytes(mut self, max_bytes: usize) -> Self {
        self.env.max_output_bytes = max_bytes;
        self
    }

    /// Overrides recursive directory walk budgets (`max_files`, `max_duration_ms`).
    #[must_use]
    pub fn with_walk_budget(mut self, max_files: usize, max_duration_ms: u64) -> Self {
        self.env = self.env.with_walk_limits(max_files, max_duration_ms);
        self
    }

    /// Overrides the [`BoxPlatformProfile`] (`HostUnrestricted`, `DesktopSandbox`, `IosAppStore`, `BrowserWasm`).
    #[must_use]
    pub const fn with_platform_profile(mut self, profile: BoxPlatformProfile) -> Self {
        self.env.platform_profile = profile;
        self.env.sandboxed = !matches!(profile, BoxPlatformProfile::HostUnrestricted);
        self
    }

    /// Injects host/device memory, disk, and CPU core counts for `free`, `df`, and `nproc`.
    #[must_use]
    pub fn with_host_telemetry(
        mut self,
        total_mem_kib: u64,
        avail_mem_kib: u64,
        total_disk_kib: u64,
        avail_disk_kib: u64,
        cpu_cores: usize,
    ) -> Self {
        self.env = self.env.with_host_telemetry(
            total_mem_kib,
            avail_mem_kib,
            total_disk_kib,
            avail_disk_kib,
            cpu_cores,
        );
        self
    }

    /// Returns a shared reference to the underlying [`BoxVfs`].
    #[must_use]
    pub const fn vfs(&self) -> &V {
        &self.vfs
    }

    /// Returns a shared reference to the session [`BoxEnv`].
    #[must_use]
    pub const fn env(&self) -> &BoxEnv {
        &self.env
    }

    /// Returns a mutable reference to the session [`BoxEnv`].
    pub const fn env_mut(&mut self) -> &mut BoxEnv {
        &mut self.env
    }

    /// Returns a shared reference to the session [`CommandSafetyPolicy`].
    #[must_use]
    pub const fn policy(&self) -> &CommandSafetyPolicy {
        &self.policy
    }

    /// Returns the current working directory in canonical VFS coordinates.
    #[must_use]
    pub fn cwd(&self) -> &str {
        &self.env.cwd
    }

    /// Classifies `pipeline` under the session's three-tier [`CommandSafetyPolicy`].
    #[must_use]
    pub fn classify(&self, pipeline: &str) -> CommandEvaluation {
        self.policy.classify_command(&self.env.cwd, pipeline)
    }

    /// Executes a shell pipeline or script against the session VFS and environment.
    ///
    /// # Errors
    /// Returns [`BoxError`] if command execution fails.
    pub fn exec(&mut self, pipeline: &str) -> Result<CommandOutput, BoxError> {
        execute_pipeline(pipeline, &self.vfs, &mut self.env)
    }

    /// Authorizes `pipeline` against the session's [`CommandSafetyPolicy`] and `broker`,
    /// then executes it if permitted.
    ///
    /// # Errors
    /// Returns [`BoxError::SafetyPolicyViolation`], [`BoxError::ApprovalDenied`], or execution errors.
    pub fn exec_authorized(
        &mut self,
        pipeline: &str,
        broker: &dyn UserApprovalBroker,
    ) -> Result<CommandOutput, BoxError> {
        execute_pipeline_with_policy(pipeline, &self.vfs, &mut self.env, &self.policy, broker)
    }

    /// Executes a single applet directly with pre-tokenized `args`.
    ///
    /// # Errors
    /// Returns [`BoxError`] if the applet fails.
    pub fn exec_applet(
        &mut self,
        applet: &str,
        args: &[String],
    ) -> Result<CommandOutput, BoxError> {
        execute_applet(applet, args, &self.vfs, &mut self.env)
    }

    /// Writes `contents` to `path` (resolved relative to `self.cwd()` when relative).
    ///
    /// # Errors
    /// Returns [`BoxError`] if path resolution or writing fails.
    pub fn write_file(&self, path: &str, contents: &[u8]) -> Result<(), BoxError> {
        let resolved = self.env.resolve_path(path)?;
        self.vfs.write_file(&resolved, contents)
    }

    /// Reads `path` as UTF-8 text (resolved relative to `self.cwd()` when relative).
    ///
    /// # Errors
    /// Returns [`BoxError`] if path resolution or reading fails.
    pub fn read_to_string(&self, path: &str) -> Result<String, BoxError> {
        let resolved = self.env.resolve_path(path)?;
        self.vfs.read_to_string(&resolved)
    }

    /// Reads `path` as raw bytes (resolved relative to `self.cwd()` when relative).
    ///
    /// # Errors
    /// Returns [`BoxError`] if path resolution or reading fails.
    pub fn read_bytes(&self, path: &str) -> Result<Vec<u8>, BoxError> {
        let resolved = self.env.resolve_path(path)?;
        self.vfs.read_file(&resolved)
    }

    /// Returns `true` if `path` exists in the session VFS.
    #[must_use]
    pub fn exists(&self, path: &str) -> bool {
        self.env
            .resolve_path(path)
            .is_ok_and(|resolved| self.vfs.exists(&resolved))
    }
}

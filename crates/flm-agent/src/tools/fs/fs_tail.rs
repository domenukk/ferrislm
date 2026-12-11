//! Submodule `fs_tail` extracted from `fs.rs` (`L113.B`).

pub(super) use super::*;

/// Resolved `[lsp]` server entry and post-edit `[formatters]` rule for a file path (`L132.B.1`).
pub(super) type ResolvedLspAndFormatter = (
    Option<(String, flm_config::LspServerConfig)>,
    Option<(String, flm_config::FormatterRuleConfig)>,
);

impl FsSandbox {
    /// Creates a new `FsSandbox` rooted at `root_path`.
    ///
    /// The root path is canonicalized immediately to resolve any symlinks in the base path.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::NotFound`] or [`ToolError::ExecutionFailed`] if the directory cannot be canonicalized.
    pub fn new(root_path: impl AsRef<Path>) -> Result<Self, ToolError> {
        let path = root_path.as_ref();
        let canonical_root =
            flm_config::security::canonicalize_clean(path).map_err(|err| ToolError::NotFound {
                name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                detail: format!(
                    "failed to canonicalize sandbox root '{}': {err}",
                    path.display()
                ),
            })?;

        if !canonical_root.is_dir() {
            return Err(ToolError::ExecutionFailed {
                name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                message: format!(
                    "sandbox root '{}' is not a directory",
                    canonical_root.display()
                ),
            });
        }

        let ws_ctx = crate::sandbox::WorkspaceContext::with_vfs(
            crate::sandbox::WorkspaceRoot::from_canonical_path("default", canonical_root.clone()),
            crate::sandbox::RelativePathBuf::root(),
            Arc::new(crate::sandbox::HostFsVfs),
        );

        let vcs_engine = if canonical_root.join(flm_vcs::STATE_FILE_SUBPATH).is_file() {
            let root_str = canonical_root.to_string_lossy().into_owned();
            match flm_vcs::JjWorkspaceEngine::new_native_colocated(&root_str, "/workspace") {
                Ok(engine) => Some(Arc::new(std::sync::Mutex::new(engine))),
                Err(err) => {
                    tracing::debug!(
                        "failed opening existing JjWorkspaceEngine in FsSandbox::new: {err}"
                    );
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            canonical_root,
            workspace_context: crate::sandbox::SharedWorkspaceContext::new(ws_ctx),
            hot_reload_engine: None,
            vcs_engine,
            ledger: FileAccessLedger::shared(),
            actor: FileAccessActor::main_agent("fs"),
            branch_id: None,
            observation_store: None,
            revert_handles: Arc::new(std::sync::Mutex::new(Vec::new())),
            outside_access: outside_access::OutsideWorkspaceApprovalBridge::default(),
        })
    }

    /// Returns a reference to the [`outside_access::OutsideWorkspaceApprovalBridge`] for this sandbox.
    #[must_use]
    pub const fn outside_access(&self) -> &outside_access::OutsideWorkspaceApprovalBridge {
        &self.outside_access
    }

    /// Updates the active [`crate::policy::Policy`] on this sandbox's outside-workspace security bridge.
    pub fn set_policy(&self, policy: crate::policy::Policy) {
        self.outside_access.set_policy(policy);
    }

    /// Resolves the active `[lsp]` server configuration and post-edit `[formatters]` rule for `path`
    /// using this sandbox's active [`crate::policy::Policy`] (`L132.B.1`).
    #[must_use]
    pub fn resolve_lsp_and_formatter_for_path(&self, path: &Path) -> ResolvedLspAndFormatter {
        let pol = self.outside_access.policy();
        let lsp = pol
            .resolve_lsp_server_for_path(path)
            .map(|(k, v)| (k.to_owned(), v.clone()));
        let fmt = pol
            .resolve_formatter_for_path(path)
            .map(|(k, v)| (k.to_owned(), v.clone()));
        (lsp, fmt)
    }

    /// Updates the attached [`crate::tools::UserQuestionBroker`] on this sandbox's outside-workspace security bridge.
    pub fn set_question_broker(&self, broker: Option<crate::tools::UserQuestionBroker>) {
        self.outside_access.set_question_broker(broker);
    }

    /// Returns `true` if `path` is approved for outside-workspace access (via `Policy::yolo()` or user approval).
    #[must_use]
    pub fn is_outside_path_approved(&self, path: &Path) -> bool {
        self.outside_access.is_path_approved(path)
    }

    /// Returns `true` if `path` matches the live policy's `filesystem.denylist`.
    #[must_use]
    pub fn is_path_hard_denied(&self, path: &Path) -> bool {
        self.outside_access.policy().is_path_hard_denied(path)
    }

    /// Returns a snapshot of the active `[lsp]` configuration from this sandbox's policy.
    #[must_use]
    pub fn lsp_config(&self) -> flm_config::LspConfig {
        self.outside_access.policy().lsp_config
    }

    /// Attaches an [`crate::observation::ObservationStore`] for storing elided diffs (`L98.D.1`).
    #[must_use]
    pub fn with_observation_store(mut self, store: crate::observation::ObservationStore) -> Self {
        self.observation_store = Some(store);
        self
    }

    /// Returns a reference to the attached [`crate::observation::ObservationStore`], if any.
    #[must_use]
    pub const fn observation_store(&self) -> Option<&crate::observation::ObservationStore> {
        self.observation_store.as_ref()
    }

    /// Attaches an explicit [`crate::sandbox::SharedWorkspaceContext`] (`L73.A.1`).
    #[must_use]
    pub fn with_workspace_context(mut self, ctx: crate::sandbox::SharedWorkspaceContext) -> Self {
        self.workspace_context = ctx;
        self
    }

    /// Returns a reference to the shared per-session [`crate::sandbox::SharedWorkspaceContext`] (`L73.A.1`).
    #[must_use]
    pub const fn workspace_context(&self) -> &crate::sandbox::SharedWorkspaceContext {
        &self.workspace_context
    }

    /// Returns a reference to the shared [`FileAccessLedger`].
    #[must_use]
    pub const fn ledger(&self) -> &Arc<FileAccessLedger> {
        &self.ledger
    }

    /// Replaces the shared [`FileAccessLedger`] on this sandbox.
    #[must_use]
    pub fn with_ledger(mut self, ledger: Arc<FileAccessLedger>) -> Self {
        self.ledger = ledger;
        self
    }

    /// Returns the default [`FileAccessActor`] configured on this sandbox.
    #[must_use]
    pub const fn actor(&self) -> &FileAccessActor {
        &self.actor
    }

    /// Overrides the [`FileAccessActor`] attribution for this sandbox handle.
    #[must_use]
    pub fn with_actor(mut self, actor: FileAccessActor) -> Self {
        self.actor = actor;
        self
    }

    /// Forks this sandbox handle for a subagent (`subagent_id`, `role`), preserving the shared [`FileAccessLedger`].
    #[must_use]
    pub fn for_subagent(&self, subagent_id: impl Into<String>, role: impl Into<String>) -> Self {
        let mut forked = self.clone();
        forked.actor = FileAccessActor::subagent(subagent_id, role, "fs");
        if let Some(ref b) = forked.branch_id {
            forked.actor = forked.actor.with_branch_id(b.clone());
        }
        forked
    }

    /// Returns the active ensemble branch identifier (`L112.B.2`), if any.
    #[must_use]
    pub fn branch_id(&self) -> Option<&str> {
        self.branch_id.as_deref()
    }

    /// Scopes this sandbox to an ensemble branch (`L112.B.2`), routing writes to `.jj/scratch/branches/<branch_id>/`
    /// and reads from `.jj/scratch/branches/<branch_id>/` with fallback to `$C_0$`.
    #[must_use]
    pub fn with_branch(mut self, branch_id: impl Into<String>) -> Self {
        let b = branch_id.into();
        self.actor = self.actor.with_branch_id(b.clone());
        self.branch_id = Some(b);
        self
    }

    /// Forks this sandbox for an ensemble branch (`branch_id`, `role`), preserving the shared [`FileAccessLedger`] (`L112.B.2`).
    #[must_use]
    pub fn for_branch(&self, branch_id: impl Into<String>, role: impl Into<String>) -> Self {
        let b = branch_id.into();
        let mut forked = self.clone();
        forked.actor = FileAccessActor::subagent(format!("ensemble:{b}"), role, "fs")
            .with_branch_id(b.clone());
        forked.branch_id = Some(b);
        forked
    }

    /// Returns the scratch overlay directory (`.jj/scratch/branches/<branch_id>`) when scoped to an ensemble branch (`L112.B.2`).
    #[must_use]
    pub fn branch_scratch_root(&self) -> Option<PathBuf> {
        self.branch_id.as_deref().map(|b| {
            self.canonical_root
                .join(flm_box::JJ_SCRATCH_BRANCHES_VFS_SUBPATH)
                .join(b)
        })
    }

    /// Resolves a read target path, checking `.jj/scratch/branches/<branch_id>/` first and falling back to `$C_0$` (`L112.B.2`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if `raw_path` violates sandbox containment.
    pub fn resolve_read_path(
        &self,
        tool_name: &ToolName,
        raw_path: &str,
    ) -> Result<PathBuf, ToolError> {
        let base_path = self.resolve_path(tool_name, raw_path)?;
        if let Some(scratch_root) = self.branch_scratch_root()
            && let Ok(rel) = base_path.strip_prefix(&self.canonical_root)
        {
            let candidate = scratch_root.join(rel);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
        Ok(base_path)
    }

    /// Resolves a write target path, routing writes to `.jj/scratch/branches/<branch_id>/` when a branch is active (`L112.B.2`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if `raw_path` violates sandbox containment.
    pub fn resolve_write_path(
        &self,
        tool_name: &ToolName,
        raw_path: &str,
    ) -> Result<PathBuf, ToolError> {
        let base_path = self.resolve_path(tool_name, raw_path)?;
        if let Some(scratch_root) = self.branch_scratch_root()
            && let Ok(rel) = base_path.strip_prefix(&self.canonical_root)
        {
            return Ok(scratch_root.join(rel));
        }
        Ok(base_path)
    }

    /// Materializes `.jj/scratch/branches/<branch_id>/work/` via $O(1)$ inode hardlinks for sub-process verification (`L112.B.2`).
    ///
    /// # Errors
    /// Returns [`ToolError::ExecutionFailed`] if no branch is active or worktree materialization fails.
    pub fn materialize_branch_workdir(&self) -> Result<PathBuf, ToolError> {
        let Some(branch_id) = self.branch_id.as_deref() else {
            return Err(ToolError::ExecutionFailed {
                name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                message: "cannot materialize branch workdir when no branch_id is set on FsSandbox"
                    .to_owned(),
            });
        };
        let root_str = self.canonical_root.to_string_lossy().into_owned();
        let overlay =
            flm_box::BranchOverlayVfs::new(Arc::new(flm_box::OsBoxVfs::new(&root_str)), branch_id);
        overlay
            .materialize_host_worktree(&self.canonical_root)
            .map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                message: format!("failed materializing branch worktree for '{branch_id}': {err}"),
            })
    }

    /// Resolves the effective [`FileAccessActor`] for `tool_name`, honoring any active
    /// thread-scoped actor (`with_scoped_file_actor`, e.g. Python `monty` scripts) first.
    #[must_use]
    pub fn effective_actor(&self, tool_name: &str) -> FileAccessActor {
        match current_scoped_file_actor() {
            Some(mut scoped) => {
                if scoped.branch_id.is_none()
                    && let Some(ref b) = self.branch_id
                {
                    scoped = scoped.with_branch_id(b.clone());
                }
                scoped.with_tool_name(tool_name)
            }
            None => self.actor.clone().with_tool_name(tool_name),
        }
    }

    /// Changes the session's relative `cwd` (`cd <target_dir>`) under strict sandbox containment (`L73.A.1`).
    ///
    /// # Errors
    /// Returns [`SandboxViolation::EscapeDetected`] (`SandboxEscape`) if `target_dir` escapes `root`.
    pub fn chdir(&self, target_dir: &str) -> Result<PathBuf, SandboxViolation> {
        self.workspace_context.chdir(Path::new(target_dir))
    }

    /// Returns the effective current working directory (`root.join(&cwd)`) (`L73.A.1`).
    #[must_use]
    pub fn effective_cwd(&self) -> PathBuf {
        self.workspace_context.effective_cwd()
    }

    /// Returns the virtual `pwd` display path (`"/"` or `"/subdir"`) (`L73.A.1`).
    #[must_use]
    pub fn pwd_display(&self) -> String {
        self.workspace_context.pwd_display()
    }

    /// Attaches an in-process [`flm_vcs::JjWorkspaceEngine`] for version-controlled tool steps.
    #[must_use]
    pub fn with_vcs_engine(
        mut self,
        engine: Arc<std::sync::Mutex<flm_vcs::JjWorkspaceEngine>>,
    ) -> Self {
        self.vcs_engine = Some(engine);
        self
    }

    /// Automatically attaches a native colocated [`flm_vcs::JjWorkspaceEngine`] over this sandbox's root.
    ///
    /// # Errors
    /// Returns [`ToolError::ExecutionFailed`] if the engine cannot be opened or initialized.
    pub fn with_native_vcs(mut self) -> Result<Self, ToolError> {
        let root_str = self.canonical_root.to_string_lossy().into_owned();
        let engine = flm_vcs::JjWorkspaceEngine::new_native_colocated(&root_str, "/workspace")
            .map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                message: format!("failed initializing JjWorkspaceEngine: {err}"),
            })?;
        self.vcs_engine = Some(Arc::new(std::sync::Mutex::new(engine)));
        Ok(self)
    }

    /// Returns a reference to the attached [`flm_vcs::JjWorkspaceEngine`], if any.
    #[must_use]
    pub const fn vcs_engine(&self) -> Option<&Arc<std::sync::Mutex<flm_vcs::JjWorkspaceEngine>>> {
        self.vcs_engine.as_ref()
    }

    /// Begins an attributed [`flm_vcs::TurnVcsGuard`] tool step on the attached [`flm_vcs::JjWorkspaceEngine`],
    /// stamping [`FileAccessActor::to_vcs_attribution`] from [`Self::effective_actor`].
    #[must_use]
    pub fn begin_vcs_tool_step(
        &self,
        tool_name: &str,
        script_override: Option<String>,
    ) -> Option<flm_vcs::TurnVcsGuard> {
        let vcs = self.vcs_engine.as_ref()?;
        let attribution = self
            .effective_actor(tool_name)
            .to_vcs_attribution(script_override);
        match vcs.lock() {
            Ok(mut engine) => match engine.begin_tool_step_with_attribution(Some(attribution)) {
                Ok(guard) => Some(guard),
                Err(err) => {
                    tracing::warn!(
                        "vcs begin_tool_step_with_attribution failed in {tool_name}: {err}"
                    );
                    None
                }
            },
            Err(poisoned) => {
                tracing::warn!("vcs lock poisoned in {tool_name} begin_vcs_tool_step: {poisoned}");
                None
            }
        }
    }

    /// Alias for [`Self::begin_vcs_tool_step`] (`L98.D.3`, §10.11).
    #[must_use]
    pub fn begin_tool_step(&self, tool_name: &str) -> Option<flm_vcs::TurnVcsGuard> {
        self.begin_vcs_tool_step(tool_name, None)
    }

    /// Finishes an attributed [`flm_vcs::TurnVcsGuard`] tool step on the attached [`flm_vcs::JjWorkspaceEngine`],
    /// returning a [`RevertHandle`] if files were mutated (`L98.D.3`, §10.11).
    pub fn finish_vcs_tool_step(
        &self,
        tool_name: &str,
        guard: Option<flm_vcs::TurnVcsGuard>,
    ) -> Option<RevertHandle> {
        let (Some(vcs), Some(guard)) = (self.vcs_engine.as_ref(), guard) else {
            return None;
        };
        let mut engine = match vcs.lock() {
            Ok(eng) => eng,
            Err(poisoned) => {
                tracing::warn!("vcs lock poisoned in {tool_name} finish_vcs_tool_step: {poisoned}");
                return None;
            }
        };

        match engine.finish_tool_step(&guard) {
            Ok(diff) => {
                if diff.commit_after == guard.commit_before || diff.files.is_empty() {
                    return None;
                }
                let modified_paths: Vec<String> = diff.files.into_iter().map(|f| f.path).collect();
                let mut handles = match self.revert_handles.lock() {
                    Ok(h) => h,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let seq = match u64::try_from(handles.len()) {
                    Ok(s) => s,
                    Err(err) => {
                        tracing::warn!("revert handle sequence overflow: {err}");
                        0
                    }
                };
                let handle = RevertHandle::new(
                    diff.commit_after.as_str(),
                    guard.commit_before.as_str(),
                    diff.change_id.as_str(),
                    format!("{tool_name} mutation"),
                    modified_paths,
                    seq,
                );
                handles.push(handle.clone());
                drop(handles);
                Some(handle)
            }
            Err(err) => {
                tracing::warn!("vcs finish_tool_step failed in {tool_name}: {err}");
                None
            }
        }
    }

    /// Alias for [`Self::finish_vcs_tool_step`] (`L98.D.3`, §10.11).
    #[must_use]
    pub fn finish_tool_step(
        &self,
        tool_name: &str,
        guard: Option<flm_vcs::TurnVcsGuard>,
    ) -> Option<RevertHandle> {
        self.finish_vcs_tool_step(tool_name, guard)
    }

    /// Attaches a transactional [`flm_config::HotReloadConfigEngine`] to this sandbox, enabling
    /// agent self-configuration via `.ferrislm/agent.toml` and `.ferrislm/mcp.json` when permitted.
    #[must_use]
    pub fn with_hot_reload_engine(mut self, engine: flm_config::HotReloadConfigEngine) -> Self {
        self.hot_reload_engine = Some(engine);
        self
    }

    /// Returns a reference to the attached transactional [`flm_config::HotReloadConfigEngine`], if any.
    #[must_use]
    pub const fn hot_reload_engine(&self) -> Option<&flm_config::HotReloadConfigEngine> {
        self.hot_reload_engine.as_ref()
    }

    /// Returns the canonical root directory of this sandbox.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.canonical_root
    }

    /// Returns the current working directory (`canonical_root.join(cwd_relative)`) of this sandbox.
    #[must_use]
    pub fn cwd(&self) -> PathBuf {
        let rel = self.workspace_context.cwd_relative();
        if rel.as_str().is_empty() {
            self.canonical_root.clone()
        } else {
            self.canonical_root.join(rel.as_str())
        }
    }

    /// Normalizes a virtual `/workspace` or `/workspace/<rel>` container path to a
    /// root-relative workspace path when the host has no real `/workspace` directory and
    /// `self.canonical_root` is not itself rooted at `/workspace`, matching `shell` and
    /// embedded Python VFS path translation while preserving full traversal checks.
    fn translate_virtual_workspace_path<'a>(&self, raw_path: &'a str) -> Option<&'a str> {
        const VIRTUAL_WS_ROOT: &str = crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT;
        const VIRTUAL_WS_PREFIX: &str = crate::tools::python_stdlib::VIRTUAL_WORKSPACE_PREFIX;
        const CURRENT_DIR_QUERY: &str = ".";

        let trimmed = raw_path.trim();
        let stripped = if trimmed == VIRTUAL_WS_ROOT {
            CURRENT_DIR_QUERY
        } else {
            let rest = trimmed.strip_prefix(VIRTUAL_WS_PREFIX)?;
            let clean = rest.trim_start_matches('/');
            if clean.is_empty() {
                CURRENT_DIR_QUERY
            } else {
                clean
            }
        };
        let virtual_root = Path::new(VIRTUAL_WS_ROOT);
        if self.canonical_root.starts_with(virtual_root) || virtual_root.exists() {
            return None;
        }
        Some(stripped)
    }

    /// Resolves and validates a user-provided path string against `root.join(&cwd)` (`L73.A.1`)
    /// and the canonical resolver in [`flm_config::security::resolve_sandboxed_path`],
    /// returning [`SandboxViolation`] directly on any sandbox violation.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxViolation`] on invalid input, directory traversal (`SandboxEscape`), or symlink escape.
    pub fn resolve_sandboxed(&self, raw_path: &str) -> Result<PathBuf, SandboxViolation> {
        if raw_path.trim().is_empty() {
            return Err(SandboxViolation::InvalidInput {
                reason: "path must not be empty".to_owned(),
            });
        }
        if let Some(virtual_rel) = self.translate_virtual_workspace_path(raw_path) {
            return resolve_sandboxed_path(&self.canonical_root, virtual_rel);
        }
        let (rel, _abs) = self
            .workspace_context
            .snapshot()
            .resolve_relative(Path::new(raw_path))?;
        let rel_query = if rel.as_str().is_empty() {
            "."
        } else {
            rel.as_str()
        };
        resolve_sandboxed_path(&self.canonical_root, rel_query)
    }

    /// Resolves and validates a user-provided path string against the sandbox via
    /// the single canonical resolver in [`flm_config::security::resolve_sandboxed_path`].
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::InvalidArgs`], [`ToolError::PermissionDenied`], [`ToolError::ExecutionFailed`],
    /// or [`ToolError::NotFound`] on sandbox violations or resolution failures.
    /// Secret files ([`ProtectedFileClass::Secret`]) are rejected for every caller, inside or
    /// outside the workspace (`L164.A.3`).
    pub fn resolve_path(&self, tool_name: &ToolName, raw_path: &str) -> Result<PathBuf, ToolError> {
        let resolved = self.resolve_path_contained(tool_name, raw_path)?;
        if is_secret_file_path(Path::new(raw_path)) || is_secret_file_path(&resolved) {
            return Err(secret_file_access_denied(tool_name, Permission::ReadLocal));
        }
        Ok(resolved)
    }

    fn resolve_path_contained(
        &self,
        tool_name: &ToolName,
        raw_path: &str,
    ) -> Result<PathBuf, ToolError> {
        match self.resolve_sandboxed(raw_path) {
            Ok(resolved) => Ok(resolved),
            Err(SandboxPathError::InvalidInput { reason }) => Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason,
            }),
            Err(SandboxPathError::EscapeDetected { .. }) => {
                self.outside_access.resolve_outside_workspace_sync(
                    &self.canonical_root,
                    &self.cwd(),
                    tool_name,
                    raw_path,
                )
            }
            Err(SandboxPathError::ResolutionFailed { message }) => {
                Err(ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message,
                })
            }
            Err(SandboxPathError::BaseNotFound { detail }) => Err(ToolError::NotFound {
                name: tool_name.clone(),
                detail,
            }),
        }
    }

    /// Resolves a relative or absolute path within the sandbox using a default tool label.
    ///
    /// # Errors
    /// Returns [`ToolError`] if the path escapes the sandbox or cannot be resolved.
    pub fn resolve(&self, raw_path: &str) -> Result<PathBuf, ToolError> {
        self.resolve_path(&ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX), raw_path)
    }

    /// Verifies that a written file did not escape the sandbox root via TOCTOU symlink substitution.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::PermissionDenied`] or [`ToolError::ExecutionFailed`] if verification fails.
    pub fn verify_post_write(
        &self,
        tool_name: &ToolName,
        resolved_path: &Path,
    ) -> Result<(), ToolError> {
        let post_check = flm_config::security::canonicalize_clean(resolved_path);
        match post_check {
            Ok(canon)
                if canon.starts_with(self.root())
                    || self.is_outside_path_approved(&canon)
                    || self.is_outside_path_approved(resolved_path) =>
            {
                Ok(())
            }
            Ok(_canon) => {
                tracing::error!(
                    "TOCTOU escape detected: written file resolved outside sandbox root"
                );
                Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: Permission::WriteLocal,
                    reason: "TOCTOU escape detected: written file resolved outside sandbox root"
                        .to_owned(),
                })
            }
            Err(err) => Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("failed to verify written file: {err}"),
            }),
        }
    }
}

/// Strongly typed arguments for the file write tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileWriteArgs {
    /// File path to write to.
    #[serde(alias = "file", alias = "filename", alias = "filepath")]
    pub path: String,
    /// Text content to write.
    #[serde(alias = "text", alias = "data")]
    pub content: String,
    /// If true, append instead of overwrite.
    #[serde(default)]
    pub append: bool,
    /// Optional optimistic concurrency precondition (`L98.B.1`): full or prefix SHA-256 hex
    /// expected prior to writing. If the file on disk has a different SHA-256, the write is
    /// rejected and names the last writer actor from the provenance ledger.
    #[serde(default)]
    pub expected_sha256: Option<String>,
    /// If true, allow overwriting an existing file when append is false (`L98.B.1`).
    /// Defaults to false so truncation of existing files must be explicit.
    #[serde(default)]
    pub overwrite: bool,
}

/// Maximum lines of unified diff included directly in an [`EditReceipt`] before middle elision (`L98.D.1`, §10.7).
pub const MAX_EDIT_RECEIPT_DIFF_LINES: usize = 60;

/// Number of head lines retained when bounding an [`EditReceipt`]'s unified diff (§10.7).
pub const EDIT_RECEIPT_DIFF_HEAD_LINES: usize = 20;

/// Number of tail lines retained when bounding an [`EditReceipt`]'s unified diff (§10.7).
pub const EDIT_RECEIPT_DIFF_TAIL_LINES: usize = 20;

/// Bounds `unified_diff` to stay within `MAX_EDIT_RECEIPT_DIFF_LINES` by retaining head and tail
/// hunks and inserting a human-readable elision marker naming elided lines and hunk counts (§10.7).
#[must_use]
pub fn bound_unified_diff(
    unified_diff: &str,
    sandbox: &FsSandbox,
    _path: &str,
) -> (String, Option<String>) {
    let lines: Vec<&str> = unified_diff.lines().collect();
    if lines.len() <= MAX_EDIT_RECEIPT_DIFF_LINES {
        return (unified_diff.to_owned(), None);
    }
    let total_lines = lines.len();
    let total_hunks = lines.iter().filter(|l| l.starts_with("@@")).count().max(1);

    let head_limit = EDIT_RECEIPT_DIFF_HEAD_LINES.min(total_lines);
    let head = lines.get(..head_limit).unwrap_or(&[]);
    let tail_start = total_lines.saturating_sub(EDIT_RECEIPT_DIFF_TAIL_LINES);
    let tail = if tail_start > head_limit {
        lines.get(tail_start..).unwrap_or(&[])
    } else {
        &[]
    };
    let elided_count = tail_start.saturating_sub(head_limit);

    let head_hunks = head.iter().filter(|l| l.starts_with("@@")).count();
    let tail_hunks = tail.iter().filter(|l| l.starts_with("@@")).count();
    let shown_hunks = (head_hunks + tail_hunks).min(total_hunks);

    let marker =
        format!("… {elided_count} lines elided; {shown_hunks} of {total_hunks} hunks shown");

    let mut bounded = Vec::with_capacity(head.len() + 1 + tail.len());
    bounded.extend_from_slice(head);
    bounded.push(&marker);
    bounded.extend_from_slice(tail);
    let bounded_str = bounded.join("\n");

    let obs_key = if let Some(store) = sandbox.observation_store() {
        let call_id = crate::types::ToolCallId::new("call_fs_diff");
        match store.record_in_scope(&call_id, unified_diff, crate::Provenance::Local) {
            Ok(reference) => Some(reference.to_string()),
            Err(err) => {
                tracing::warn!("failed recording elided diff in observation store: {err}");
                None
            }
        }
    } else {
        None
    };

    (bounded_str, obs_key)
}

/// Strongly typed, bounded receipt returned by all filesystem mutating tools (`L98.D.1`, §10.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EditReceipt {
    /// Target file path (or primary path).
    pub path: String,
    /// Bytes written.
    pub bytes_written: usize,
    /// High-level status description (`"written"`, `"edited"`, `"applied"`, `"deleted"`, `"moved"`).
    pub status: String,
    /// Git-style unified diff of the change, bounded to line budget with elision notice (§10.7).
    pub unified_diff: String,
    /// Number of lines added.
    pub lines_added: usize,
    /// Number of lines removed.
    pub lines_removed: usize,
    /// Resulting lowercase hex SHA-256 digest of the file after mutation.
    #[serde(default)]
    pub sha256: String,
    /// Monotonic sequence number in the workspace [`FileAccessLedger`].
    #[serde(default)]
    pub ledger_seq: u64,
    /// Compact attribution badge for the agent or script that performed this write.
    #[serde(default)]
    pub actor_badge: String,
    /// Recall handle in [`crate::observation::ObservationStore`] when `unified_diff` was elided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_key: Option<String>,
    /// Whether append mode was used (for `file_write`).
    #[serde(default)]
    pub append: bool,
    /// Number of files modified (for `apply_patch`).
    #[serde(default)]
    pub files_modified: usize,
    /// Number of hunks applied (for `apply_patch`).
    #[serde(default)]
    pub hunks_applied: usize,
    /// Maximum line drift observed (for `apply_patch`).
    #[serde(default)]
    pub max_line_drift: usize,
    /// Per-file summary for multi-file patches (for `apply_patch`).
    #[serde(default)]
    pub files: Vec<PatchedFileSummary>,
    /// Rich interactive tool visualization payload (`DiffViewerCard`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visualization: Option<super::super::visualization::ToolVisualizationPayload>,
    /// Revert handle surfaced to the user as `/undo` (`L98.D.3`, §10.11).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revert_handle: Option<RevertHandle>,
}

impl EditReceipt {
    /// Returns the revert handle surfaced for this mutation, if any (`L98.D.3`, §10.11).
    #[must_use]
    pub const fn revert_handle(&self) -> Option<&RevertHandle> {
        self.revert_handle.as_ref()
    }
}

/// Backwards-compatible alias for [`EditReceipt`] returned by `file_write`.
pub type FileWriteResult<'a> = EditReceipt;

/// Default maximum entries returned in a recursive directory listing (`find` equivalent).
pub const DEFAULT_MAX_TRAVERSAL_ENTRIES: usize = 5_000;

/// Strongly typed arguments for the directory list tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default, schemars::JsonSchema)]
pub struct ListDirArgs {
    /// Relative or sandbox-prefixed directory path.
    #[serde(default)]
    pub path: Option<String>,
    /// Whether to recursively traverse subdirectories (equivalent to `find`).
    #[serde(default)]
    pub recursive: bool,
    /// Optional case-insensitive substring/glob pattern filter on entry relative paths.
    #[serde(default)]
    pub pattern: Option<String>,
}

/// Strongly typed directory entry metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDirEntry {
    /// File or directory name (relative to listed directory when recursive).
    pub name: String,
    /// Whether entry is a directory.
    pub is_dir: bool,
    /// Whether entry is a regular file.
    pub is_file: bool,
    /// Whether entry is a symlink.
    pub is_symlink: bool,
    /// Size in bytes.
    pub size_bytes: u64,
}

/// Strongly typed result for the directory list tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDirResult<'a> {
    /// Listed path.
    pub path: &'a str,
    /// Entry count.
    pub count: usize,
    /// Listed entries.
    pub entries: Vec<ListDirEntry>,
}

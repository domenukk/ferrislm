//! Context-bounded sibling branch inspection tool (`#[llm_tool] inspect_sibling_branch`, `L112.D.1`).
//!
//! Allows an agent or synthesizer to inspect a sibling branch's final assistant summary,
//! `VcsAttribution` file list, unified `$C_0 \to C_{\text{sibling}}$` diff, and 3-way
//! `AlgebraicConflictHunk`s (`mode = "summary_and_diff"`), or read a specific file from
//! `$C_{\text{sibling}}$` on demand (`mode = "read_file"`), without injecting intermediate
//! tool-call transcripts into the context window.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use flm_config::compute_unified_diff;
use flm_vcs::{
    CommitId, JjWorkspaceEngine, VcsAttribution,
    merge::{AlgebraicConflictHunk, merge_commit_trees},
};
use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Canonical tool name for [`InspectSiblingBranchTool`].
pub const TOOL_NAME_INSPECT_SIBLING_BRANCH: &str = "inspect_sibling_branch";

/// Default ensemble turn identifier for an unbound [`EnsembleInspectionContext`].
pub const DEFAULT_ENSEMBLE_TURN_ID: &str = "ensemble_default";

/// Operation mode for [`InspectSiblingBranchTool`] (`L112.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InspectSiblingMode {
    /// Returns the sibling branch's final assistant summary, `VcsAttribution` file list,
    /// unified `$C_0 \to C_{\text{sibling}}$` diff, and `AlgebraicConflictHunk`s.
    SummaryAndDiff,
    /// Reads a single file from `$C_{\text{sibling}}$` (with fallback to `$C_0$`).
    ReadFile,
}

/// Strongly typed arguments for `inspect_sibling_branch` (`#[llm_tool]`, `L112.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InspectSiblingBranchArgs {
    /// Target sibling branch identifier within the active `EnsembleTurnGroup`.
    pub branch_id: String,
    /// Inspection mode (`"summary_and_diff"` or `"read_file"`).
    pub mode: InspectSiblingMode,
    /// Workspace-relative file path (required when `mode == "read_file"`, optional filter for `"summary_and_diff"`).
    #[serde(default)]
    pub path: Option<String>,
}

/// File entry pairing a workspace-relative path with its branch [`VcsAttribution`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiblingAttributedFile {
    /// Workspace-relative path modified by the sibling branch.
    pub path: String,
    /// Structured VCS provenance attribution for the sibling branch commit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<VcsAttribution>,
}

/// Structured output returned by [`InspectSiblingBranchTool`] (`L112.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectSiblingBranchResult {
    /// Active ensemble turn identifier.
    pub turn_id: String,
    /// Inspected sibling branch identifier.
    pub sibling_branch_id: String,
    /// Human-readable agent role of the sibling branch.
    pub agent_role: String,
    /// Executed inspection mode.
    pub mode: InspectSiblingMode,
    /// Final assistant summary from the sibling branch (excluding all intermediate tool transcripts).
    pub final_summary: String,
    /// Attributed list of files modified by the sibling branch.
    pub vcs_attribution_files: Vec<SiblingAttributedFile>,
    /// Unified diff from `$C_0$` to `$C_{\text{sibling}}$`.
    pub unified_diff: String,
    /// 3-way algebraic conflict hunks between `$C_0$`, caller branch, and `$C_{\text{sibling}}$`.
    pub conflict_hunks: Vec<AlgebraicConflictHunk>,
    /// File content read from `$C_{\text{sibling}}$` when `mode == "read_file"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_content: Option<String>,
}

/// Snapshot of a single branch registered in an [`EnsembleInspectionContext`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiblingBranchRecord {
    /// Branch identifier.
    pub branch_id: String,
    /// Human-readable role label.
    pub agent_role: String,
    /// Final assistant message summary.
    pub final_summary: String,
    /// Internal tool-call transcripts (stored for audit, strictly excluded from cross-branch tool output).
    #[serde(default)]
    pub raw_tool_transcripts: Vec<String>,
    /// Optional Jujutsu store commit ID (`$C_k$`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit_id: Option<CommitId>,
    /// Optional VCS attribution metadata for `$C_k$`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vcs_attribution: Option<VcsAttribution>,
    /// Workspace-relative file paths mutated by this branch.
    #[serde(default)]
    pub modified_files: Vec<String>,
}

/// Shared inspection context binding [`InspectSiblingBranchTool`] to the active `EnsembleTurnGroup` (`L112.D.1`).
#[derive(Debug, Clone)]
pub struct EnsembleInspectionContext {
    /// Active ensemble turn identifier.
    pub turn_id: String,
    /// Base snapshot commit (`$C_0$`).
    pub base_commit: CommitId,
    /// Optional caller branch identifier (`$C_A$`) for 3-way conflict calculation against `$C_B$`.
    pub caller_branch_id: Option<String>,
    /// Participating branches in the active `EnsembleTurnGroup`.
    pub branches: BTreeMap<String, SiblingBranchRecord>,
    /// Attached Jujutsu workspace engine holding `$C_0$` and branch commits.
    pub vcs_engine: Option<Arc<Mutex<JjWorkspaceEngine>>>,
    /// Optional host workspace root for `.jj/scratch/branches/<branch_id>/` fallback reads.
    pub workspace_root: Option<PathBuf>,
    /// Guard enforcing that only branches inside `self.branches` (`EnsembleTurnGroup`) may be inspected.
    pub enforce_turn_group_membership: bool,
}

impl EnsembleInspectionContext {
    /// Creates a new [`EnsembleInspectionContext`] for `turn_id` and `base_commit`.
    #[must_use]
    pub fn new(turn_id: impl Into<String>, base_commit: CommitId) -> Self {
        Self {
            turn_id: turn_id.into(),
            base_commit,
            caller_branch_id: None,
            branches: BTreeMap::new(),
            vcs_engine: None,
            workspace_root: None,
            enforce_turn_group_membership: true,
        }
    }

    /// Registers a participating sibling branch in this turn group.
    pub fn register_branch(&mut self, record: SiblingBranchRecord) {
        if let Some(prev) = self.branches.insert(record.branch_id.clone(), record) {
            tracing::trace!(
                branch_id = %prev.branch_id,
                "replaced existing SiblingBranchRecord in EnsembleInspectionContext"
            );
        }
    }

    /// Sets the caller branch identifier (`$C_A$`) for 3-way conflict detection.
    #[must_use]
    pub fn with_caller_branch(mut self, caller_branch_id: impl Into<String>) -> Self {
        self.caller_branch_id = Some(caller_branch_id.into());
        self
    }

    /// Attaches a [`JjWorkspaceEngine`] for commit tree diffing and 3-way algebraic conflict resolution.
    #[must_use]
    pub fn with_vcs_engine(mut self, engine: Arc<Mutex<JjWorkspaceEngine>>) -> Self {
        self.vcs_engine = Some(engine);
        self
    }

    /// Attaches a host workspace root for `.jj/scratch/branches/<branch_id>/` file resolution.
    #[must_use]
    pub fn with_workspace_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.workspace_root = Some(root.into());
        self
    }
}

impl Default for EnsembleInspectionContext {
    fn default() -> Self {
        Self::new(
            DEFAULT_ENSEMBLE_TURN_ID,
            CommitId(flm_vcs::ROOT_COMMIT_ID_HEX.to_owned()),
        )
    }
}

/// Stateful `#[llm_tool]` tool bound to an [`EnsembleInspectionContext`] (`L112.D.1`).
#[derive(Debug, Clone)]
pub struct InspectSiblingBranchTool {
    spec: ToolSpec,
    context: Arc<Mutex<EnsembleInspectionContext>>,
}

impl Default for InspectSiblingBranchTool {
    fn default() -> Self {
        Self::new(Arc::new(Mutex::new(EnsembleInspectionContext::default())))
    }
}

impl InspectSiblingBranchTool {
    /// Creates a new [`InspectSiblingBranchTool`] bound to `context`.
    #[must_use]
    pub fn new(context: Arc<Mutex<EnsembleInspectionContext>>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_inspect_sibling_branch_description(),
        )
        .with_idempotent(true);
        Self { spec, context }
    }

    /// Returns a reference to the shared [`EnsembleInspectionContext`].
    #[must_use]
    pub const fn context(&self) -> &Arc<Mutex<EnsembleInspectionContext>> {
        &self.context
    }

    fn validate_ensemble_rel_path<'a>(
        tool_name: &crate::types::ToolName,
        rel_path: &'a str,
    ) -> Result<&'a str, ToolError> {
        let trimmed = rel_path.trim();
        let clean_rel = trimmed.strip_prefix("/workspace/").unwrap_or(trimmed);
        if clean_rel.is_empty() || clean_rel.contains('\0') {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: format!("workspace-relative path '{rel_path}' cannot be empty"),
            });
        }
        let path = std::path::Path::new(clean_rel);
        if path.is_absolute()
            || path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            })
        {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::ReadLocal,
                reason: format!(
                    "path traversal or absolute path '{rel_path}' outside workspace is prohibited"
                ),
            });
        }
        if !path
            .components()
            .any(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: format!("path '{rel_path}' must name a file inside the workspace"),
            });
        }
        if crate::tools::fs::is_secret_file_path(path) {
            return Err(crate::tools::fs::secret_file_access_denied(
                tool_name,
                Permission::ReadLocal,
            ));
        }
        Ok(clean_rel)
    }

    fn is_safe_branch_dir_segment(branch_id: &str) -> bool {
        let path = std::path::Path::new(branch_id);
        !branch_id.is_empty()
            && !branch_id.contains('\0')
            && path.components().count() == 1
            && path
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
    }

    fn read_confined_workspace_file(
        tool_name: &crate::types::ToolName,
        root: &std::path::Path,
        candidate: &std::path::Path,
    ) -> Result<Option<String>, ToolError> {
        if crate::tools::fs::is_secret_file_path(candidate) {
            return Err(crate::tools::fs::secret_file_access_denied(
                tool_name,
                Permission::ReadLocal,
            ));
        }
        match std::fs::symlink_metadata(candidate) {
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                tracing::trace!(error = %err, path = %candidate.display(), "candidate metadata check failed");
                return Ok(None);
            }
        }
        let canon_root = std::fs::canonicalize(root).map_err(|err| ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!(
                "failed to canonicalize workspace root '{}': {err}",
                root.display()
            ),
        })?;
        let canon_target =
            std::fs::canonicalize(candidate).map_err(|err| ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::ReadLocal,
                reason: format!(
                    "failed to resolve workspace path '{}': {err}",
                    candidate.display()
                ),
            })?;
        if !canon_target.starts_with(&canon_root) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::ReadLocal,
                reason: format!(
                    "resolved path '{}' escapes workspace root",
                    candidate.display()
                ),
            });
        }
        if crate::tools::fs::is_secret_file_path(&canon_target) {
            return Err(crate::tools::fs::secret_file_access_denied(
                tool_name,
                Permission::ReadLocal,
            ));
        }
        match std::fs::read_to_string(&canon_target) {
            Ok(text) => Ok(Some(text)),
            Err(err) => {
                tracing::trace!(error = %err, path = %canon_target.display(), "workspace file read failed");
                Ok(None)
            }
        }
    }

    fn read_file_from_commit_or_scratch(
        tool_name: &crate::types::ToolName,
        ctx: &EnsembleInspectionContext,
        branch_id: &str,
        commit_id: Option<&CommitId>,
        rel_path: &str,
    ) -> Result<Option<String>, ToolError> {
        let clean_rel = Self::validate_ensemble_rel_path(tool_name, rel_path)?;
        if let Some(ref vcs_arc) = ctx.vcs_engine
            && let Ok(engine) = vcs_arc.lock()
            && let Some(cid) = commit_id
            && let Some(commit_node) = engine.get_commit(cid)
        {
            let vfs_key = format!("/workspace/{clean_rel}");
            if let Some(bytes) = commit_node
                .tree
                .files
                .get(rel_path)
                .or_else(|| commit_node.tree.files.get(&vfs_key))
                .or_else(|| commit_node.tree.files.get(clean_rel))
            {
                return Ok(Some(String::from_utf8_lossy(bytes).into_owned()));
            }
        }
        if let Some(ref root) = ctx.workspace_root {
            if Self::is_safe_branch_dir_segment(branch_id) {
                let scratch_file = root
                    .join(flm_box::JJ_SCRATCH_BRANCHES_VFS_SUBPATH)
                    .join(branch_id)
                    .join(clean_rel);
                if let Some(text) =
                    Self::read_confined_workspace_file(tool_name, root, &scratch_file)?
                {
                    return Ok(Some(text));
                }
            }
            let base_file = root.join(clean_rel);
            if let Some(text) = Self::read_confined_workspace_file(tool_name, root, &base_file)? {
                return Ok(Some(text));
            }
        }
        Ok(None)
    }

    fn read_base_c0_file(
        tool_name: &crate::types::ToolName,
        ctx: &EnsembleInspectionContext,
        rel_path: &str,
    ) -> Result<String, ToolError> {
        let clean_rel = Self::validate_ensemble_rel_path(tool_name, rel_path)?;
        if let Some(ref vcs_arc) = ctx.vcs_engine
            && let Ok(engine) = vcs_arc.lock()
            && let Some(base_node) = engine.get_commit(&ctx.base_commit)
        {
            let vfs_key = format!("/workspace/{clean_rel}");
            if let Some(bytes) = base_node
                .tree
                .files
                .get(rel_path)
                .or_else(|| base_node.tree.files.get(&vfs_key))
                .or_else(|| base_node.tree.files.get(clean_rel))
            {
                return Ok(String::from_utf8_lossy(bytes).into_owned());
            }
        }
        if let Some(ref root) = ctx.workspace_root {
            let base_file = root.join(clean_rel);
            if let Some(text) = Self::read_confined_workspace_file(tool_name, root, &base_file)? {
                return Ok(text);
            }
        }
        Ok(String::new())
    }
}

crate::impl_stateful_llm_tool!(
    InspectSiblingBranchTool,
    InspectSiblingBranchArgs,
    TOOL_NAME_INSPECT_SIBLING_BRANCH,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_inspect_sibling_branch_description
);

impl Tool for InspectSiblingBranchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: InspectSiblingBranchArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid inspect_sibling_branch arguments: {err}"),
            })?;

        let ctx = match self.context.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };

        let sibling = match ctx.branches.get(&parsed.branch_id) {
            Some(rec) => rec.clone(),
            None if ctx.enforce_turn_group_membership => {
                return Err(ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::ReadLocal,
                    reason: format!(
                        "branch '{}' is outside the active EnsembleTurnGroup '{}'; cross-branch inspection denied",
                        parsed.branch_id, ctx.turn_id
                    ),
                });
            }
            None => SiblingBranchRecord {
                branch_id: parsed.branch_id.clone(),
                agent_role: "External Branch".to_owned(),
                final_summary: String::new(),
                raw_tool_transcripts: Vec::new(),
                commit_id: None,
                vcs_attribution: None,
                modified_files: Vec::new(),
            },
        };

        match parsed.mode {
            InspectSiblingMode::ReadFile => {
                let target_path = parsed
                    .path
                    .as_deref()
                    .ok_or_else(|| ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason: "mode 'read_file' requires 'path' argument".to_owned(),
                    })?;
                let content = Self::read_file_from_commit_or_scratch(
                    self.name(),
                    &ctx,
                    &sibling.branch_id,
                    sibling.commit_id.as_ref(),
                    target_path,
                )?
                .ok_or_else(|| ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!(
                        "file '{target_path}' not found in sibling branch '{}'",
                        sibling.branch_id
                    ),
                })?;
                let result = InspectSiblingBranchResult {
                    turn_id: ctx.turn_id,
                    sibling_branch_id: sibling.branch_id,
                    agent_role: sibling.agent_role,
                    mode: InspectSiblingMode::ReadFile,
                    final_summary: sibling.final_summary,
                    vcs_attribution_files: Vec::new(),
                    unified_diff: String::new(),
                    conflict_hunks: Vec::new(),
                    file_content: Some(content),
                };
                serde_json::to_value(result).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing InspectSiblingBranchResult: {err}"),
                })
            }
            InspectSiblingMode::SummaryAndDiff => {
                if let Some(ref filter) = parsed.path {
                    let validated_filter = Self::validate_ensemble_rel_path(self.name(), filter)?;
                    tracing::trace!(filter = %validated_filter, "validated summary_and_diff path filter");
                }
                let mut diff_sections = Vec::new();
                let mut attributed_files = Vec::new();
                for path in &sibling.modified_files {
                    if let Some(ref filter) = parsed.path
                        && path != filter
                    {
                        continue;
                    }
                    let base_text = Self::read_base_c0_file(self.name(), &ctx, path)?;
                    let sib_text = Self::read_file_from_commit_or_scratch(
                        self.name(),
                        &ctx,
                        &sibling.branch_id,
                        sibling.commit_id.as_ref(),
                        path,
                    )?
                    .unwrap_or_else(String::new);
                    let patch = compute_unified_diff(path, &base_text, &sib_text);
                    if !patch.is_empty() {
                        diff_sections.push(patch);
                    }
                    attributed_files.push(SiblingAttributedFile {
                        path: path.clone(),
                        attribution: sibling.vcs_attribution.clone(),
                    });
                }

                let mut conflict_hunks = Vec::new();
                if let (Some(vcs_arc), Some(sib_cid), Some(caller_id)) = (
                    ctx.vcs_engine.as_ref(),
                    sibling.commit_id.as_ref(),
                    ctx.caller_branch_id.as_ref(),
                ) && let Some(caller_rec) = ctx.branches.get(caller_id)
                    && let Some(ref caller_cid) = caller_rec.commit_id
                {
                    let engine = vcs_arc.lock().map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("vcs lock poisoned during sibling conflict check: {err}"),
                    })?;
                    if let (Some(base_node), Some(caller_node), Some(sib_node)) = (
                        engine.get_commit(&ctx.base_commit),
                        engine.get_commit(caller_cid),
                        engine.get_commit(sib_cid),
                    ) {
                        let merged = merge_commit_trees(
                            &base_node.tree,
                            &[caller_node.tree.clone(), sib_node.tree.clone()],
                        )
                        .map_err(|err| ToolError::ExecutionFailed {
                            name: self.name().clone(),
                            message: format!(
                                "failed merging sibling branch '{}' commit tree for conflict analysis: {err}",
                                sibling.branch_id
                            ),
                        })?;
                        conflict_hunks.extend(merged.conflicts);
                    }
                }

                let result = InspectSiblingBranchResult {
                    turn_id: ctx.turn_id,
                    sibling_branch_id: sibling.branch_id,
                    agent_role: sibling.agent_role,
                    mode: InspectSiblingMode::SummaryAndDiff,
                    final_summary: sibling.final_summary,
                    vcs_attribution_files: attributed_files,
                    unified_diff: diff_sections.join("\n"),
                    conflict_hunks,
                    file_content: None,
                };
                serde_json::to_value(result).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing InspectSiblingBranchResult: {err}"),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inspect_sibling_branch_rejects_path_traversal_and_secret_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("workspace");
        std::fs::create_dir_all(&root).expect("create workspace dir");
        std::fs::write(dir.path().join("outside.txt"), "OUTSIDE_SECRET").expect("write outside");
        std::fs::write(root.join("secrets.toml"), "api_key = 'sk-live'").expect("write secret");
        std::fs::write(root.join("safe.txt"), "hello world").expect("write safe");

        let mut ctx = EnsembleInspectionContext::default().with_workspace_root(&root);
        ctx.register_branch(SiblingBranchRecord {
            branch_id: "branch_1".to_owned(),
            agent_role: "Worker 1".to_owned(),
            final_summary: "Updated safe.txt".to_owned(),
            raw_tool_transcripts: Vec::new(),
            commit_id: None,
            vcs_attribution: None,
            modified_files: vec!["safe.txt".to_owned()],
        });
        let tool = InspectSiblingBranchTool::new(Arc::new(Mutex::new(ctx)));

        // 1. Rejects '../' path traversal
        let traversal_err = tool
            .execute_sync(&serde_json::json!({
                "branch_id": "branch_1",
                "mode": "read_file",
                "path": "../outside.txt"
            }))
            .expect_err("path traversal must be rejected");
        assert!(
            matches!(traversal_err, ToolError::PermissionDenied { .. }),
            "expected PermissionDenied for '../', got {traversal_err:?}"
        );

        // 2. Rejects absolute paths outside '/workspace/'
        let abs_err = tool
            .execute_sync(&serde_json::json!({
                "branch_id": "branch_1",
                "mode": "read_file",
                "path": "/etc/passwd"
            }))
            .expect_err("absolute path must be rejected");
        assert!(
            matches!(abs_err, ToolError::PermissionDenied { .. }),
            "expected PermissionDenied for absolute path, got {abs_err:?}"
        );

        // 3. Rejects secret files ('secrets.toml', 'agent.local.toml')
        for secret_name in [
            "secrets.toml",
            "agent.local.toml",
            "/workspace/secrets.toml",
        ] {
            let secret_err = tool
                .execute_sync(&serde_json::json!({
                    "branch_id": "branch_1",
                    "mode": "read_file",
                    "path": secret_name
                }))
                .expect_err("secret file read must be rejected");
            assert!(
                matches!(secret_err, ToolError::PermissionDenied { .. }),
                "expected PermissionDenied for '{secret_name}', got {secret_err:?}"
            );
        }

        // 4. Allows valid workspace-relative path
        let ok_val = tool
            .execute_sync(&serde_json::json!({
                "branch_id": "branch_1",
                "mode": "read_file",
                "path": "safe.txt"
            }))
            .expect("valid relative file succeeds");
        assert_eq!(ok_val["file_content"].as_str(), Some("hello world"));
    }
}

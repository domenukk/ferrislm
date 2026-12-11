//! First-class `#[llm_tool]` workspace version control and provenance tools.
//!
//! Includes `vcs_status`, `vcs_diff`, `vcs_log`, `vcs_blame`, and `vcs_restore`
//! backed by [`flm_vcs::JjWorkspaceEngine`] and [`crate::tools::fs::FileAccessLedger`] (`L98.D.1`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::{
    names::{
        TOOL_NAME_VCS_BLAME, TOOL_NAME_VCS_DIFF, TOOL_NAME_VCS_LOG, TOOL_NAME_VCS_RESTORE,
        TOOL_NAME_VCS_STATUS,
    },
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    tools::fs::FsSandbox,
};

/// Default maximum diff output bytes before middle-elision (`<N bytes omitted>`).
pub const DEFAULT_VCS_DIFF_MAX_BYTES: usize = 16 * 1024;
/// Default number of commits returned by `vcs_log`.
pub const DEFAULT_VCS_LOG_LIMIT: usize = 20;

const MIN_VCS_DIFF_MAX_BYTES: usize = 256;
const MAX_VCS_DIFF_MAX_BYTES: usize = 64 * 1024;
const MAX_VCS_LOG_LIMIT: usize = 100;
const DEFAULT_BLAME_LINE_WINDOW: usize = 199;
const MILLIS_PER_SECOND: u64 = 1_000;
const VCS_NONE_LABEL: &str = "none";
const VCS_DEFAULT_BRANCH: &str = "main";
const VCS_SYSTEM_ACTOR: &str = "system";
const VCS_FIELD_SOURCE_URL: &str = "source_url";
const VCS_CLONE_DEFAULT_REMOTE_LABEL: &str = "remote";
const VCS_CLONE_DEFAULT_DEST: &str = "repo";

fn attribution_timestamp_ms(attr: Option<&flm_vcs::VcsAttribution>) -> Option<u64> {
    attr.and_then(|a| {
        (a.timestamp_epoch_secs > 0)
            .then(|| a.timestamp_epoch_secs.saturating_mul(MILLIS_PER_SECOND))
    })
}

fn sandbox_relative_vcs_path(
    sandbox: &FsSandbox,
    tool_name: &crate::types::ToolName,
    permission: Permission,
    raw_path: &str,
) -> Result<String, ToolError> {
    let resolved = sandbox.resolve_path(tool_name, raw_path)?;
    let rel = resolved
        .strip_prefix(sandbox.root())
        .map_err(|err| ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission,
            reason: format!("resolved VCS path escaped workspace root: {err}"),
        })?;
    Ok(rel.to_string_lossy().replace('\\', "/"))
}

/// Arguments for `vcs_status` (`#[llm_tool]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VcsStatusArgs {
    /// Optional path filter within the workspace.
    #[serde(default)]
    pub path: Option<String>,
}

/// Summary of a tracked or modified file in `vcs_status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsFileStatusEntry {
    /// Workspace-relative file path.
    pub path: String,
    /// Current SHA-256 hex digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Last actor badge recorded in `FileAccessLedger`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_actor_badge: Option<String>,
}

/// Structured result returned by `vcs_status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsStatusResult {
    /// Whether the native `JjWorkspaceEngine` is active on this workspace.
    pub vcs_active: bool,
    /// Current head commit ID (`CommitId`).
    pub head_commit_id: String,
    /// Current operation ID (`OperationId`).
    pub head_operation_id: String,
    /// Active branch name.
    pub branch: String,
    /// Number of tracked files in the current snapshot.
    pub tracked_file_count: usize,
    /// Files modified or accessed in the current session ledger.
    pub ledger_files: Vec<VcsFileStatusEntry>,
}

/// First-class `#[llm_tool]` `vcs_status` tool (`Permission::ReadLocal`).
#[derive(Debug, Clone)]
pub struct VcsStatusTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl VcsStatusTool {
    /// Creates a new `VcsStatusTool` bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_vcs_status_description())
                .with_idempotent(true);
        Self { spec, sandbox }
    }
}

crate::impl_stateful_llm_tool!(
    VcsStatusTool,
    VcsStatusArgs,
    TOOL_NAME_VCS_STATUS,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_vcs_status_description
);

impl Tool for VcsStatusTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: VcsStatusArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid vcs_status arguments: {err}"),
            })?;

        let (vcs_active, head_commit_id, head_operation_id, branch, tracked_file_count) =
            match self.sandbox.vcs_engine() {
                Some(vcs_mutex) => {
                    let engine = vcs_mutex.lock().map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("vcs lock poisoned: {err}"),
                    })?;
                    let lineage = engine.current_lineage();
                    let snap_count = engine.recent_commits().len();
                    drop(engine);
                    (
                        true,
                        lineage.jj_commit_id.as_str().to_owned(),
                        lineage.jj_op_id.as_str().to_owned(),
                        lineage.jj_change_id.as_str().to_owned(),
                        snap_count,
                    )
                }
                None => (
                    false,
                    VCS_NONE_LABEL.to_owned(),
                    VCS_NONE_LABEL.to_owned(),
                    VCS_DEFAULT_BRANCH.to_owned(),
                    0,
                ),
            };

        let summary = self.sandbox.ledger().summary();
        let mut ledger_files = Vec::new();
        for f in summary.files {
            if let Some(ref filter) = parsed.path
                && !f.path.contains(filter.as_str())
            {
                continue;
            }
            let last_actor_badge = f.last_writer_badge.or(f.last_reader_badge);
            ledger_files.push(VcsFileStatusEntry {
                path: f.path,
                sha256: Some(f.latest_sha256),
                last_actor_badge,
            });
        }

        let res = VcsStatusResult {
            vcs_active,
            head_commit_id,
            head_operation_id,
            branch,
            tracked_file_count,
            ledger_files,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing vcs_status result: {err}"),
        })
    }
}

/// Arguments for `vcs_diff` (`#[llm_tool]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VcsDiffArgs {
    /// Optional commit ID to inspect (defaults to latest commit / working copy diff).
    #[serde(default)]
    pub commit_id: Option<String>,
    /// Optional file path filter.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional maximum output bytes before middle-elision (`<N bytes omitted>`, default `16384`).
    #[serde(default)]
    pub max_bytes: Option<usize>,
}

/// Result returned by `vcs_diff`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsDiffResult {
    /// Commit ID whose diff was rendered.
    pub commit_id: String,
    /// Number of changed files in the diff.
    pub changed_files_count: usize,
    /// Whether the unified diff output was middle-elided.
    pub truncated: bool,
    /// Number of bytes omitted from the middle if `truncated == true`.
    pub omitted_bytes: usize,
    /// Unified diff text (middle-elided if exceeding `max_bytes`).
    pub diff: String,
}

/// First-class `#[llm_tool]` `vcs_diff` tool (`Permission::ReadLocal`).
#[derive(Debug, Clone)]
pub struct VcsDiffTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl VcsDiffTool {
    /// Creates a new `VcsDiffTool` bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_vcs_diff_description())
                .with_idempotent(true);
        Self { spec, sandbox }
    }
}

crate::impl_stateful_llm_tool!(
    VcsDiffTool,
    VcsDiffArgs,
    TOOL_NAME_VCS_DIFF,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_vcs_diff_description
);

impl Tool for VcsDiffTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: VcsDiffArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid vcs_diff arguments: {err}"),
            })?;

        let max_bytes = parsed
            .max_bytes
            .unwrap_or(DEFAULT_VCS_DIFF_MAX_BYTES)
            .clamp(MIN_VCS_DIFF_MAX_BYTES, MAX_VCS_DIFF_MAX_BYTES);

        let mut commit_label = parsed
            .commit_id
            .clone()
            .unwrap_or_else(|| "working_copy".to_owned());
        let mut combined_diff = String::new();
        let mut changed_files_count = 0usize;

        if let Some(vcs_mutex) = self.sandbox.vcs_engine() {
            let diff_opt = {
                let engine = vcs_mutex.lock().map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("vcs lock poisoned: {err}"),
                })?;
                let target_commit_opt = if let Some(ref q) = parsed.commit_id {
                    engine.find_commit(q).map(|c| c.commit_id.clone())
                } else {
                    Some(engine.current_lineage().jj_commit_id)
                };
                if let Some(cid) = target_commit_opt {
                    cid.as_str().clone_into(&mut commit_label);
                    let diff_summary = engine.get_diff_for_commit(&cid).map_err(|err| {
                        ToolError::ExecutionFailed {
                            name: self.name().clone(),
                            message: format!(
                                "vcs_diff failed for commit '{}': {err}",
                                cid.as_str()
                            ),
                        }
                    })?;
                    drop(engine);
                    Some(diff_summary)
                } else {
                    drop(engine);
                    None
                }
            };

            if let Some(diff_summary) = diff_opt {
                for f in diff_summary {
                    if let Some(ref filter) = parsed.path
                        && !f.path.contains(filter.as_str())
                    {
                        continue;
                    }
                    changed_files_count += 1;
                    combined_diff.push_str(&f.unified_diff);
                    if !combined_diff.ends_with('\n') {
                        combined_diff.push('\n');
                    }
                }
            }
        }

        let (capped_diff, truncated, omitted_bytes) =
            flm_box::elide_middle_output(&combined_diff, max_bytes);

        let res = VcsDiffResult {
            commit_id: commit_label,
            changed_files_count,
            truncated,
            omitted_bytes,
            diff: capped_diff,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing vcs_diff result: {err}"),
        })
    }
}

/// Arguments for `vcs_log` (`#[llm_tool]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VcsLogArgs {
    /// Optional file path to filter commit history (`file_provenance_history`).
    #[serde(default)]
    pub path: Option<String>,
    /// Maximum number of commits to return (default `20`, max `100`).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Single commit entry in `vcs_log`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsLogEntry {
    /// Commit ID (`CommitId`).
    pub commit_id: String,
    /// Change ID (`ChangeId`).
    pub change_id: String,
    /// Commit description.
    pub description: String,
    /// Timestamp in Unix milliseconds when commit attribution carries a timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<u64>,
    /// Provenance actor kind (`primary_agent`, `subagent`, `external_user`, etc.).
    pub actor_kind: String,
    /// Agent or user identifier.
    pub actor_id: String,
    /// Originating tool or script name if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

/// Result returned by `vcs_log`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsLogResult {
    /// Number of commits returned.
    pub count: usize,
    /// Commit log entries in reverse chronological order.
    pub commits: Vec<VcsLogEntry>,
}

/// First-class `#[llm_tool]` `vcs_log` tool (`Permission::ReadLocal`).
#[derive(Debug, Clone)]
pub struct VcsLogTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl VcsLogTool {
    /// Creates a new `VcsLogTool` bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_vcs_log_description())
                .with_idempotent(true);
        Self { spec, sandbox }
    }
}

crate::impl_stateful_llm_tool!(
    VcsLogTool,
    VcsLogArgs,
    TOOL_NAME_VCS_LOG,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_vcs_log_description
);

impl Tool for VcsLogTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: VcsLogArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid vcs_log arguments: {err}"),
            })?;
        let limit = parsed
            .limit
            .unwrap_or(DEFAULT_VCS_LOG_LIMIT)
            .clamp(1, MAX_VCS_LOG_LIMIT);
        let mut commits = Vec::new();

        if let Some(vcs_mutex) = self.sandbox.vcs_engine() {
            let engine = vcs_mutex.lock().map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("vcs lock poisoned: {err}"),
            })?;
            if let Some(ref file_path) = parsed.path {
                let rel_path = sandbox_relative_vcs_path(
                    &self.sandbox,
                    self.name(),
                    self.permission(),
                    file_path,
                )?;
                let history = engine.file_provenance_history(&rel_path).map_err(|err| {
                    ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("vcs_log failed for '{rel_path}': {err}"),
                    }
                })?;
                for item in history.into_iter().take(limit) {
                    let timestamp_ms = attribution_timestamp_ms(item.attribution.as_ref());
                    let (actor_kind, actor_id, tool_name) = match item.attribution {
                        Some(attr) => {
                            let id = if attr.agent_id.is_empty() {
                                attr.git_author_name()
                            } else {
                                attr.agent_id
                            };
                            (format!("{:?}", attr.actor_kind), id, attr.tool_name)
                        }
                        None => (
                            VCS_SYSTEM_ACTOR.to_owned(),
                            VCS_SYSTEM_ACTOR.to_owned(),
                            None,
                        ),
                    };
                    commits.push(VcsLogEntry {
                        commit_id: item.commit_id.as_str().to_owned(),
                        change_id: item.change_id.as_str().to_owned(),
                        description: item.description,
                        timestamp_ms,
                        actor_kind,
                        actor_id,
                        tool_name,
                    });
                }
            } else {
                for node in engine.recent_commits().into_iter().take(limit) {
                    let timestamp_ms = attribution_timestamp_ms(node.attribution.as_ref());
                    let (actor_kind, actor_id, tool_name) = match &node.attribution {
                        Some(attr) => {
                            let id = if attr.agent_id.is_empty() {
                                attr.git_author_name()
                            } else {
                                attr.agent_id.clone()
                            };
                            (format!("{:?}", attr.actor_kind), id, attr.tool_name.clone())
                        }
                        None => (
                            VCS_SYSTEM_ACTOR.to_owned(),
                            VCS_SYSTEM_ACTOR.to_owned(),
                            None,
                        ),
                    };
                    commits.push(VcsLogEntry {
                        commit_id: node.commit_id.as_str().to_owned(),
                        change_id: node.change_id.as_str().to_owned(),
                        description: node.description.clone(),
                        timestamp_ms,
                        actor_kind,
                        actor_id,
                        tool_name,
                    });
                }
            }
        }

        let res = VcsLogResult {
            count: commits.len(),
            commits,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing vcs_log result: {err}"),
        })
    }
}

/// Arguments for `vcs_blame` (`#[llm_tool]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VcsBlameArgs {
    /// Workspace-relative file path to blame.
    pub path: String,
    /// Optional 1-indexed start line.
    #[serde(default)]
    pub start_line: Option<usize>,
    /// Optional 1-indexed end line.
    #[serde(default)]
    pub end_line: Option<usize>,
}

/// Single line blame entry returned by `vcs_blame`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsBlameLineEntry {
    /// 1-indexed line number.
    pub line_number: usize,
    /// Commit ID that last modified this line.
    pub commit_id: String,
    /// Actor kind (`PrimaryAgent`, `Subagent`, `ExternalUser`, etc.).
    pub actor_kind: String,
    /// Agent or user identifier.
    pub actor_id: String,
    /// Line text content.
    pub content: String,
}

/// Result returned by `vcs_blame`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsBlameResult {
    /// Blamed workspace-relative file path.
    pub path: String,
    /// Number of lines returned.
    pub line_count: usize,
    /// Line-level provenance blame entries.
    pub lines: Vec<VcsBlameLineEntry>,
}

/// First-class `#[llm_tool]` `vcs_blame` tool (`Permission::ReadLocal`).
#[derive(Debug, Clone)]
pub struct VcsBlameTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl VcsBlameTool {
    /// Creates a new `VcsBlameTool` bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_vcs_blame_description())
                .with_idempotent(true);
        Self { spec, sandbox }
    }
}

crate::impl_stateful_llm_tool!(
    VcsBlameTool,
    VcsBlameArgs,
    TOOL_NAME_VCS_BLAME,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_vcs_blame_description
);

impl Tool for VcsBlameTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: VcsBlameArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid vcs_blame arguments: {err}"),
            })?;

        let rel_path =
            sandbox_relative_vcs_path(&self.sandbox, self.name(), self.permission(), &parsed.path)?;
        let start = parsed.start_line.unwrap_or(1).max(1);
        let end = parsed
            .end_line
            .unwrap_or_else(|| start.saturating_add(DEFAULT_BLAME_LINE_WINDOW));

        let vcs_mutex = self
            .sandbox
            .vcs_engine()
            .ok_or_else(|| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: "native JjWorkspaceEngine is not initialized for this workspace"
                    .to_owned(),
            })?;
        let engine = vcs_mutex.lock().map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("vcs lock poisoned: {err}"),
        })?;
        let blame = engine
            .blame_file(&rel_path)
            .map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed computing vcs_blame for '{rel_path}': {err}"),
            })?;
        drop(engine);

        let mut lines = Vec::new();
        for entry in blame {
            if entry.line_number >= start && entry.line_number <= end {
                let (actor_kind, actor_id) = match entry.attribution {
                    Some(attr) => {
                        let id = if attr.agent_id.is_empty() {
                            attr.git_author_name()
                        } else {
                            attr.agent_id
                        };
                        (format!("{:?}", attr.actor_kind), id)
                    }
                    None => (VCS_SYSTEM_ACTOR.to_owned(), VCS_SYSTEM_ACTOR.to_owned()),
                };
                lines.push(VcsBlameLineEntry {
                    line_number: entry.line_number,
                    commit_id: entry.commit_id.as_str().to_owned(),
                    actor_kind,
                    actor_id,
                    content: entry.line_content,
                });
            }
        }

        let res = VcsBlameResult {
            path: rel_path,
            line_count: lines.len(),
            lines,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing vcs_blame result: {err}"),
        })
    }
}

/// Arguments for `vcs_restore` (`#[llm_tool]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VcsRestoreArgs {
    /// Target commit ID to restore from or revert.
    pub commit_id: String,
    /// Optional list of workspace-relative paths to restore (`[]` = revert entire commit).
    #[serde(default)]
    pub paths: Vec<String>,
}

/// Result returned by `vcs_restore`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsRestoreResult {
    /// Status string (`"restored"` or `"reverted"`).
    pub status: String,
    /// New commit ID created by the restoration/reversion.
    pub new_commit_id: String,
    /// Paths affected.
    pub paths: Vec<String>,
}

/// First-class `#[llm_tool]` `vcs_restore` tool (`Permission::WriteLocal`).
#[derive(Debug, Clone)]
pub struct VcsRestoreTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl VcsRestoreTool {
    /// Creates a new `VcsRestoreTool` bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_vcs_restore_description());
        Self { spec, sandbox }
    }
}

crate::impl_stateful_llm_tool!(
    VcsRestoreTool,
    VcsRestoreArgs,
    TOOL_NAME_VCS_RESTORE,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_vcs_restore_description
);

impl Tool for VcsRestoreTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: VcsRestoreArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid vcs_restore arguments: {err}"),
            })?;

        let vcs_mutex = self
            .sandbox
            .vcs_engine()
            .ok_or_else(|| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: "native JjWorkspaceEngine is not initialized for this workspace"
                    .to_owned(),
            })?;
        let mut engine = vcs_mutex.lock().map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("vcs lock poisoned: {err}"),
        })?;

        let target_commit = engine
            .find_commit(&parsed.commit_id)
            .map(|c| c.commit_id.clone())
            .ok_or_else(|| ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("commit '{}' not found in VCS store", parsed.commit_id),
            })?;

        let (status, new_commit_id) = if parsed.paths.is_empty() {
            let _reverted_paths = engine.revert_commit(&target_commit, None).map_err(|err| {
                ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed reverting commit '{}': {err}", parsed.commit_id),
                }
            })?;
            let new_cid = engine.jj_commit_id().as_str().to_owned();
            ("reverted".to_owned(), new_cid)
        } else {
            let _restored_paths = engine
                .restore_paths(&parsed.paths, &target_commit)
                .map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!(
                        "failed restoring paths from commit '{}': {err}",
                        parsed.commit_id
                    ),
                })?;
            let new_cid = engine.jj_commit_id().as_str().to_owned();
            ("restored".to_owned(), new_cid)
        };
        drop(engine);

        let res = VcsRestoreResult {
            status,
            new_commit_id,
            paths: parsed.paths,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing vcs_restore result: {err}"),
        })
    }
}

/// Arguments for `vcs_clone` (`#[llm_tool]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VcsCloneArgs {
    /// Source repository URL (e.g. `https://github.com/owner/repo`) or template directory path.
    pub url: String,
    /// Optional destination relative path within the workspace (defaults to the repository name).
    #[serde(default)]
    pub destination: Option<String>,
    /// Optional branch or tag name to check out (`"main"` by default).
    #[serde(default)]
    pub branch: Option<String>,
}

/// First-class `#[llm_tool]` `vcs_clone` tool (`Permission::Network`).
#[derive(Debug, Clone)]
pub struct VcsCloneTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl VcsCloneTool {
    /// Creates a new `VcsCloneTool` bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_vcs_clone_description());
        Self { spec, sandbox }
    }
}

crate::impl_stateful_llm_tool!(
    VcsCloneTool,
    VcsCloneArgs,
    crate::names::TOOL_NAME_VCS_CLONE,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_vcs_clone_description
);

impl Tool for VcsCloneTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::UntrustedNetwork
    }

    fn replayed_provenance(
        &self,
        result: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        let url = result
            .get(VCS_FIELD_SOURCE_URL)
            .and_then(serde_json::Value::as_str)
            .unwrap_or(VCS_CLONE_DEFAULT_REMOTE_LABEL);
        Some(crate::provenance::Provenance::Network {
            url: format!("vcs_clone://{url}"),
        })
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: VcsCloneArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid vcs_clone arguments: {err}"),
            })?;

        let dest_rel = parsed.destination.unwrap_or_else(|| {
            parsed
                .url
                .trim_end_matches('/')
                .trim_end_matches(".git")
                .rsplit('/')
                .next()
                .unwrap_or(VCS_CLONE_DEFAULT_DEST)
                .to_owned()
        });
        let _resolved_dest = self.sandbox.resolve_path(self.name(), &dest_rel)?;

        let vfs: std::sync::Arc<dyn flm_box::BoxVfs> =
            if let Some(vcs_mutex) = self.sandbox.vcs_engine() {
                let engine = vcs_mutex.lock().map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("vcs lock poisoned: {err}"),
                })?;
                std::sync::Arc::clone(engine.vfs())
            } else {
                let root_str = self.sandbox.root().to_string_lossy().into_owned();
                std::sync::Arc::new(flm_box::OsBoxVfs::new(&root_str))
            };

        let summary = flm_vcs::clone_repository_into_vfs(
            &parsed.url,
            &dest_rel,
            parsed.branch.as_deref(),
            vfs,
        )
        .map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed cloning '{}': {err}", parsed.url),
        })?;

        let _event = self.sandbox.ledger().record_write(
            &dest_rel,
            crate::tools::fs::FileWriteKind::Create,
            (None, parsed.url.as_bytes()),
            (0, 0),
            None,
            crate::tools::fs::FileAccessActor::main_agent(crate::names::TOOL_NAME_VCS_CLONE),
        );

        serde_json::to_value(summary).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing vcs_clone result: {err}"),
        })
    }
}

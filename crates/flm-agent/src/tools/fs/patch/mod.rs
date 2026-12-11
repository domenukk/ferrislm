//! Sandboxed unified diff / patch application tool (`apply_patch`) with fuzzy hunk matching
//! and atomic multi-file rollback (`L91.A.3`).

#![forbid(unsafe_code)]

use std::{
    fs,
    path::{Path, PathBuf},
};

use flm_config::compute_unified_diff;
use serde::{Deserialize, Serialize};

use super::{ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, FsSandbox, is_ferrislm_path};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    tools::visualization::{FileDiffPayload, ToolVisualizationPayload},
};

mod fuzzy;
mod parser;

pub use fuzzy::MAX_FUZZY_LINE_DRIFT;
use fuzzy::apply_hunks_to_content;
pub(crate) use parser::extract_patch_target_paths;
use parser::{PatchOp, parse_unified_patch};

/// Strongly typed arguments for the `apply_patch` tool (`L91.A.3`, `L98.A.3`, `L98.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ApplyPatchArgs {
    /// Patch text: unified diff, V4A (`*** Begin Patch`), or `<<<<<<< SEARCH`/`>>>>>>> REPLACE` blocks.
    pub patch: String,
    /// Optional target file path when the patch has no file header.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional optimistic concurrency precondition (`L98.B.1`): full or prefix SHA-256 hex
    /// expected prior to patching.
    #[serde(default)]
    pub expected_sha256: Option<String>,
}

/// Maximum serialized JSON byte budget (`4 KiB`) for a compact `apply_patch` `EditReceipt` (`L113.D.1`).
pub const MAX_APPLY_PATCH_RECEIPT_BYTES: usize = 4_096;

/// Maximum UTF-8 byte length of `unified_diff` retained inline in `apply_patch` `EditReceipt` (`L113.D.1`).
const MAX_COMPACT_PATCH_DIFF_BYTES: usize = 1_536;

/// Line range and drift metadata for a single hunk applied by `apply_patch` (`L113.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AppliedHunkRange {
    /// 1-indexed starting line in the pre-patch file.
    pub pre_start_line: usize,
    /// Number of pre-patch lines spanned by this hunk.
    pub pre_line_count: usize,
    /// 1-indexed starting line in the post-patch file.
    pub post_start_line: usize,
    /// Number of post-patch lines spanned by this hunk.
    pub post_line_count: usize,
    /// Signed line drift $\Delta$ (`matched_start - header_start`) required to place this hunk.
    pub line_drift: isize,
}

/// Full before/after file snapshot spilled out of [`ApplyPatchResult`] into [`WorkspaceCheckpointStore`] (`L113.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkspaceCheckpointSnapshot {
    /// Relative path of the patched file.
    pub path: String,
    /// Pre-patch lowercase hex SHA-256 digest (empty when newly created).
    pub pre_sha256: String,
    /// Post-patch lowercase hex SHA-256 digest (empty when deleted).
    pub post_sha256: String,
    /// Complete pre-patch UTF-8 file snapshot (`None` when newly created).
    pub before_content: Option<String>,
    /// Complete post-patch UTF-8 file snapshot (`None` when deleted).
    pub after_content: Option<String>,
}

/// Maximum retained snapshots in [`WorkspaceCheckpointStore`] before FIFO eviction.
pub const MAX_WORKSPACE_CHECKPOINT_ENTRIES: usize = 128;

#[derive(Debug, Default)]
struct BoundedCheckpointInner {
    order: std::collections::VecDeque<String>,
    map: std::collections::BTreeMap<String, WorkspaceCheckpointSnapshot>,
}

/// Bounded store holding full pre/post file snapshots spilled by `apply_patch` so [`ApplyPatchResult`]
/// stays `<= 4 KiB` (`L113.D.1`).
#[derive(Debug, Clone, Default)]
pub struct WorkspaceCheckpointStore {
    entries: std::sync::Arc<std::sync::Mutex<BoundedCheckpointInner>>,
}

impl WorkspaceCheckpointStore {
    /// Creates an empty [`WorkspaceCheckpointStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Spills a full before/after file snapshot under `key`, returning the stored recall key.
    #[must_use]
    pub fn record_snapshot(
        &self,
        ledger_seq: u64,
        snapshot: WorkspaceCheckpointSnapshot,
    ) -> String {
        let short_post = super::short_sha256(&snapshot.post_sha256);
        let short_pre = super::short_sha256(&snapshot.pre_sha256);
        let suffix = if short_post.is_empty() {
            short_pre
        } else {
            short_post
        };
        let key = format!("ckpt:{ledger_seq}:{suffix}");
        let mut guard = match self.entries.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !guard.map.contains_key(&key) {
            while guard.order.len() >= MAX_WORKSPACE_CHECKPOINT_ENTRIES {
                if let Some(oldest) = guard.order.pop_front() {
                    guard.map.remove(&oldest);
                } else {
                    break;
                }
            }
            guard.order.push_back(key.clone());
        }
        guard.map.insert(key.clone(), snapshot);
        key
    }

    /// Retrieves a spilled [`WorkspaceCheckpointSnapshot`] by its `checkpoint_key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<WorkspaceCheckpointSnapshot> {
        let guard = match self.entries.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.map.get(key).cloned()
    }
}

/// Returns the process-wide [`WorkspaceCheckpointStore`] used by `apply_patch` (`L113.D.1`).
#[must_use]
pub fn global_workspace_checkpoint_store() -> &'static WorkspaceCheckpointStore {
    static STORE: std::sync::OnceLock<WorkspaceCheckpointStore> = std::sync::OnceLock::new();
    STORE.get_or_init(WorkspaceCheckpointStore::new)
}

/// Summary of hunks and diff statistics applied to a single file (`L91.A.3`, `L113.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PatchedFileSummary {
    /// Relative path of the patched file.
    pub path: String,
    /// Number of hunks applied to this file.
    pub hunks_applied: usize,
    /// Maximum absolute line offset drift required to match hunks in this file.
    pub max_line_drift: usize,
    /// Signed line drift $\Delta$ across applied hunks (`L113.D.1`).
    #[serde(default)]
    pub line_drift_delta: isize,
    /// Compact applied hunk line ranges (`L113.D.1`).
    #[serde(default)]
    pub hunk_ranges: Vec<AppliedHunkRange>,
    /// Number of lines added in this file.
    pub lines_added: usize,
    /// Number of lines removed in this file.
    pub lines_removed: usize,
    /// Lowercase hex SHA-256 digest of the file before patching (`L113.D.1`).
    #[serde(default)]
    pub pre_sha256: String,
    /// Resulting lowercase hex SHA-256 digest of the patched file (`post_sha256`).
    #[serde(default)]
    pub sha256: String,
    /// Recall key in [`WorkspaceCheckpointStore`] where full before/after snapshots were spilled (`L113.D.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_key: Option<String>,
    /// Monotonic sequence number in the workspace [`super::FileAccessLedger`].
    #[serde(default)]
    pub ledger_seq: u64,
}

/// Strongly typed result returned by `ApplyPatchTool` (unified receipt per L98.D.1).
pub type ApplyPatchResult = super::EditReceipt;

#[derive(Debug, Clone)]
struct FileBackup {
    resolved_path: PathBuf,
    raw_path: String,
    original_content: Option<String>,
}

/// Sandboxed tool for applying unified diff patches with fuzzy matching and atomic rollback (`L91.A.3`).
#[derive(Debug, Clone)]
pub struct ApplyPatchTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl ApplyPatchTool {
    /// Creates a new [`ApplyPatchTool`] bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_apply_patch_description());
        Self { spec, sandbox }
    }

    fn perform_atomic_write(
        &self,
        resolved_path: &Path,
        content: &[u8],
        raw_path: &str,
    ) -> Result<Option<u32>, ToolError> {
        super::perform_atomic_write_bytes(self.name(), resolved_path, content, raw_path)
    }

    fn rollback_changes(&self, backups: &[FileBackup]) {
        for backup in backups.iter().rev() {
            match &backup.original_content {
                Some(orig) => {
                    if let Err(err) = self.perform_atomic_write(
                        &backup.resolved_path,
                        orig.as_bytes(),
                        &backup.raw_path,
                    ) {
                        tracing::error!(
                            path = %backup.raw_path,
                            error = %err,
                            "failed restoring file backup during apply_patch rollback"
                        );
                    }
                }
                None => {
                    if backup.resolved_path.exists()
                        && let Err(err) = fs::remove_file(&backup.resolved_path)
                    {
                        tracing::error!(
                            path = %backup.raw_path,
                            error = %err,
                            "failed removing newly created file during apply_patch rollback"
                        );
                    }
                }
            }
        }
    }
}

crate::impl_rust_tool_for!(
    ApplyPatchTool,
    ApplyPatchArgs,
    crate::names::TOOL_NAME_APPLY_PATCH,
    "Edit workspace files with a unified diff, V4A, or SEARCH/REPLACE patch; fuzzy matching, atomic rollback.",
    crate::prompts::render_tool_apply_patch_description
);

struct PatchBatchState {
    backups: Vec<FileBackup>,
    summaries: Vec<PatchedFileSummary>,
    combined_diffs: Vec<String>,
    total_hunks_applied: usize,
    overall_max_drift: usize,
    total_added: usize,
    total_removed: usize,
    total_bytes_written: usize,
    primary_file_info: Option<(String, String, u64, String)>,
    first_diff_snapshot: Option<(String, String, String, String, super::FileAccessEvent)>,
}

impl ApplyPatchTool {
    fn ensure_not_ferrislm_target(
        &self,
        raw_path: &str,
        backups: &[FileBackup],
    ) -> Result<PathBuf, ToolError> {
        if is_ferrislm_path(raw_path) {
            self.rollback_changes(backups);
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }
        let resolved_path = match self.sandbox.resolve_path(self.name(), raw_path) {
            Ok(p) => p,
            Err(err) => {
                self.rollback_changes(backups);
                return Err(err);
            }
        };
        if match resolved_path.strip_prefix(self.sandbox.root()) {
            Ok(rel) => rel.starts_with(".ferrislm"),
            Err(prefix_err) => {
                tracing::debug!(error = %prefix_err, "resolved path outside sandbox root");
                false
            }
        } {
            self.rollback_changes(backups);
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }
        Ok(resolved_path)
    }

    fn spill_snapshot(
        &self,
        ledger_seq: u64,
        raw_path: &str,
        pre_sha256: &str,
        post_sha256: &str,
        before_content: Option<String>,
        after_content: Option<String>,
    ) -> String {
        let snapshot = WorkspaceCheckpointSnapshot {
            path: raw_path.to_owned(),
            pre_sha256: pre_sha256.to_owned(),
            post_sha256: post_sha256.to_owned(),
            before_content,
            after_content,
        };
        if let Some(store) = self.sandbox.observation_store()
            && let Ok(serialized) = serde_json::to_string(&snapshot)
        {
            let call_id = crate::types::ToolCallId::new("call_apply_patch_snapshot");
            if let Err(err) = store.record_in_scope(&call_id, &serialized, crate::Provenance::Local)
            {
                tracing::debug!("failed spilling apply_patch snapshot to observation store: {err}");
            }
        }
        global_workspace_checkpoint_store().record_snapshot(ledger_seq, snapshot)
    }

    fn apply_add_op(
        &self,
        raw_path: &str,
        content: &str,
        state: &mut PatchBatchState,
    ) -> Result<(), ToolError> {
        let resolved_path = self.ensure_not_ferrislm_target(raw_path, &state.backups)?;
        if resolved_path.exists() {
            self.rollback_changes(&state.backups);
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("cannot add file '{raw_path}': destination already exists"),
            });
        }
        state.backups.push(FileBackup {
            resolved_path: resolved_path.clone(),
            raw_path: raw_path.to_owned(),
            original_content: None,
        });
        let mode = match self.perform_atomic_write(&resolved_path, content.as_bytes(), raw_path) {
            Ok(m) => m,
            Err(err) => {
                self.rollback_changes(&state.backups);
                return Err(err);
            }
        };
        if let Err(err) = self.sandbox.verify_post_write(self.name(), &resolved_path) {
            self.rollback_changes(&state.backups);
            return Err(err);
        }
        let added = content.lines().count();
        let removed = 0;
        let file_diff = truncate_diff_to_byte_budget(
            &compute_unified_diff(raw_path, "", content),
            MAX_COMPACT_PATCH_DIFF_BYTES,
        );
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            raw_path,
            super::FileWriteKind::Create,
            (None, content.as_bytes()),
            (added, removed),
            mode,
            actor,
        );
        let post_sha256 = event.sha256().to_owned();
        let ckpt_key = self.spill_snapshot(
            event.seq,
            raw_path,
            "",
            &post_sha256,
            None,
            Some(content.to_owned()),
        );
        if state.primary_file_info.is_none() {
            state.primary_file_info = Some((
                raw_path.to_owned(),
                post_sha256.clone(),
                event.seq,
                event.actor.display_badge(),
            ));
        }
        if state.first_diff_snapshot.is_none() {
            state.first_diff_snapshot = Some((
                raw_path.to_owned(),
                String::new(),
                String::new(),
                file_diff.clone(),
                event.clone(),
            ));
        }
        state.combined_diffs.push(file_diff);
        state.total_bytes_written = state.total_bytes_written.saturating_add(content.len());
        state.total_added = state.total_added.saturating_add(added);
        state.total_removed = state.total_removed.saturating_add(removed);
        state.summaries.push(PatchedFileSummary {
            path: raw_path.to_owned(),
            hunks_applied: 1,
            max_line_drift: 0,
            line_drift_delta: 0,
            hunk_ranges: vec![AppliedHunkRange {
                pre_start_line: 0,
                pre_line_count: 0,
                post_start_line: 1,
                post_line_count: added,
                line_drift: 0,
            }],
            lines_added: added,
            lines_removed: removed,
            pre_sha256: String::new(),
            sha256: post_sha256,
            checkpoint_key: Some(ckpt_key),
            ledger_seq: event.seq,
        });
        Ok(())
    }

    fn apply_delete_op(
        &self,
        raw_path: &str,
        op_idx: usize,
        expected_sha256: Option<&str>,
        state: &mut PatchBatchState,
    ) -> Result<(), ToolError> {
        let resolved_path = self.ensure_not_ferrislm_target(raw_path, &state.backups)?;
        if !resolved_path.exists() {
            self.rollback_changes(&state.backups);
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("cannot delete file '{raw_path}': file does not exist"),
            });
        }
        let orig_bytes = match fs::read(&resolved_path) {
            Ok(b) => b,
            Err(err) => {
                self.rollback_changes(&state.backups);
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed reading '{raw_path}' for deletion: {err}"),
                });
            }
        };
        if op_idx == 0
            && let Err(err) = self.sandbox.ledger().verify_expected_sha256(
                self.name(),
                raw_path,
                Some(&orig_bytes),
                expected_sha256,
            )
        {
            self.rollback_changes(&state.backups);
            return Err(err);
        }
        let pre_sha256 = super::compute_sha256_hex(&orig_bytes);
        let orig_str = String::from_utf8_lossy(&orig_bytes).into_owned();
        state.backups.push(FileBackup {
            resolved_path: resolved_path.clone(),
            raw_path: raw_path.to_owned(),
            original_content: Some(orig_str.clone()),
        });
        if let Err(err) = fs::remove_file(&resolved_path) {
            self.rollback_changes(&state.backups);
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed deleting file '{raw_path}': {err}"),
            });
        }
        let added = 0;
        let removed = orig_str.lines().count();
        let file_diff = truncate_diff_to_byte_budget(
            &compute_unified_diff(raw_path, &orig_str, ""),
            MAX_COMPACT_PATCH_DIFF_BYTES,
        );
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            raw_path,
            super::FileWriteKind::Delete,
            (Some(&orig_bytes), &[]),
            (added, removed),
            None,
            actor,
        );
        let ckpt_key =
            self.spill_snapshot(event.seq, raw_path, &pre_sha256, "", Some(orig_str), None);
        if state.primary_file_info.is_none() {
            state.primary_file_info = Some((
                raw_path.to_owned(),
                String::new(),
                event.seq,
                event.actor.display_badge(),
            ));
        }
        state.combined_diffs.push(file_diff);
        state.total_added = state.total_added.saturating_add(added);
        state.total_removed = state.total_removed.saturating_add(removed);
        state.summaries.push(PatchedFileSummary {
            path: raw_path.to_owned(),
            hunks_applied: 0,
            max_line_drift: 0,
            line_drift_delta: 0,
            hunk_ranges: Vec::new(),
            lines_added: added,
            lines_removed: removed,
            pre_sha256,
            sha256: String::new(),
            checkpoint_key: Some(ckpt_key),
            ledger_seq: event.seq,
        });
        Ok(())
    }

    fn apply_move_op(
        &self,
        from_path: &str,
        to_path: &str,
        op_idx: usize,
        expected_sha256: Option<&str>,
        state: &mut PatchBatchState,
    ) -> Result<(), ToolError> {
        let from_resolved = self.ensure_not_ferrislm_target(from_path, &state.backups)?;
        let to_resolved = self.ensure_not_ferrislm_target(to_path, &state.backups)?;
        if !from_resolved.exists() {
            self.rollback_changes(&state.backups);
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("cannot move '{from_path}': source file does not exist"),
            });
        }
        if to_resolved.exists() {
            self.rollback_changes(&state.backups);
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("cannot move to '{to_path}': destination already exists"),
            });
        }
        let from_bytes = match fs::read(&from_resolved) {
            Ok(b) => b,
            Err(err) => {
                self.rollback_changes(&state.backups);
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed reading '{from_path}' for move: {err}"),
                });
            }
        };
        if op_idx == 0
            && let Err(err) = self.sandbox.ledger().verify_expected_sha256(
                self.name(),
                from_path,
                Some(&from_bytes),
                expected_sha256,
            )
        {
            self.rollback_changes(&state.backups);
            return Err(err);
        }
        let pre_sha256 = super::compute_sha256_hex(&from_bytes);
        let from_str = String::from_utf8_lossy(&from_bytes).into_owned();
        state.backups.push(FileBackup {
            resolved_path: to_resolved.clone(),
            raw_path: to_path.to_owned(),
            original_content: None,
        });
        state.backups.push(FileBackup {
            resolved_path: from_resolved.clone(),
            raw_path: from_path.to_owned(),
            original_content: Some(from_str.clone()),
        });
        if let Some(parent) = to_resolved.parent()
            && !parent.exists()
            && let Err(err) = fs::create_dir_all(parent)
        {
            self.rollback_changes(&state.backups);
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed creating parent directory for '{to_path}': {err}"),
            });
        }
        if let Err(err) = fs::rename(&from_resolved, &to_resolved) {
            self.rollback_changes(&state.backups);
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed moving '{from_path}' to '{to_path}': {err}"),
            });
        }
        #[cfg(unix)]
        if let Some(parent) = to_resolved.parent() {
            match fs::File::open(parent) {
                Ok(dir) => {
                    if let Err(err) = dir.sync_all() {
                        tracing::warn!(
                            "failed to fsync parent directory {parent:?} after move: {err}"
                        );
                    }
                }
                Err(open_err) => {
                    tracing::warn!(
                        "failed opening parent directory {parent:?} for sync: {open_err}"
                    );
                }
            }
        }
        if let Err(err) = self.sandbox.verify_post_write(self.name(), &to_resolved) {
            self.rollback_changes(&state.backups);
            return Err(err);
        }
        let mode = super::read_file_mode(&to_resolved);
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            to_path,
            super::FileWriteKind::Move {
                from_path: from_path.to_owned(),
            },
            (Some(&from_bytes), &from_bytes),
            (0, 0),
            mode,
            actor,
        );
        let post_sha256 = event.sha256().to_owned();
        let ckpt_key = self.spill_snapshot(
            event.seq,
            to_path,
            &pre_sha256,
            &post_sha256,
            Some(from_str.clone()),
            Some(from_str),
        );
        if state.primary_file_info.is_none() {
            state.primary_file_info = Some((
                to_path.to_owned(),
                post_sha256.clone(),
                event.seq,
                event.actor.display_badge(),
            ));
        }
        state.summaries.push(PatchedFileSummary {
            path: to_path.to_owned(),
            hunks_applied: 0,
            max_line_drift: 0,
            line_drift_delta: 0,
            hunk_ranges: Vec::new(),
            lines_added: 0,
            lines_removed: 0,
            pre_sha256,
            sha256: post_sha256,
            checkpoint_key: Some(ckpt_key),
            ledger_seq: event.seq,
        });
        Ok(())
    }

    fn apply_modify_op(
        &self,
        fp: &parser::FilePatch,
        op_idx: usize,
        expected_sha256: Option<&str>,
        state: &mut PatchBatchState,
    ) -> Result<(), ToolError> {
        let raw_path = &fp.path;
        let resolved_path = self.ensure_not_ferrislm_target(raw_path, &state.backups)?;
        match fs::symlink_metadata(&resolved_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    self.rollback_changes(&state.backups);
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::WriteLocal,
                        reason: format!(
                            "cannot patch symlink '{raw_path}': symlinks are forbidden in sandbox"
                        ),
                    });
                }
                if !meta.file_type().is_file() {
                    self.rollback_changes(&state.backups);
                    return Err(ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("path '{raw_path}' is not a regular file"),
                    });
                }
                if meta.len() > super::MAX_EDITABLE_FILE_BYTES {
                    self.rollback_changes(&state.backups);
                    return Err(ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!(
                            "file '{raw_path}' exceeds maximum patchable size of 50 MiB"
                        ),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.rollback_changes(&state.backups);
                return Err(ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("file '{raw_path}' does not exist"),
                });
            }
            Err(err) => {
                self.rollback_changes(&state.backups);
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed inspecting metadata for '{raw_path}': {err}"),
                });
            }
        }
        let old_bytes = match fs::read(&resolved_path) {
            Ok(b) => b,
            Err(err) => {
                self.rollback_changes(&state.backups);
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed reading '{raw_path}': {err}"),
                });
            }
        };
        if old_bytes.contains(&0) {
            self.rollback_changes(&state.backups);
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "file '{raw_path}' contains binary data (NUL bytes) and cannot be edited"
                ),
            });
        }
        let has_bom = old_bytes.starts_with(b"\xef\xbb\xbf");
        let content_bytes = old_bytes
            .strip_prefix(b"\xef\xbb\xbf")
            .unwrap_or(&old_bytes);
        let old_content = match std::str::from_utf8(content_bytes) {
            Ok(s) => s.to_owned(),
            Err(utf8_err) => {
                tracing::warn!(error = %utf8_err, path = %raw_path, "failed decoding patch target as utf-8");
                self.rollback_changes(&state.backups);
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("file '{raw_path}' contains non-UTF-8 data: {utf8_err}"),
                });
            }
        };
        if op_idx == 0
            && let Err(err) = self.sandbox.ledger().verify_expected_sha256(
                self.name(),
                raw_path,
                Some(&old_bytes),
                expected_sha256,
            )
        {
            self.rollback_changes(&state.backups);
            return Err(err);
        }
        let (new_content, file_drift) =
            match apply_hunks_to_content(raw_path, &old_content, &fp.hunks, self.name()) {
                Ok(pair) => pair,
                Err(err) => {
                    self.rollback_changes(&state.backups);
                    return Err(err);
                }
            };
        let mut final_bytes = Vec::with_capacity(if has_bom { 3 } else { 0 } + new_content.len());
        if has_bom {
            final_bytes.extend_from_slice(b"\xef\xbb\xbf");
        }
        final_bytes.extend_from_slice(new_content.as_bytes());

        state.backups.push(FileBackup {
            resolved_path: resolved_path.clone(),
            raw_path: raw_path.clone(),
            original_content: Some(old_content.clone()),
        });
        let mode = match self.perform_atomic_write(&resolved_path, &final_bytes, raw_path) {
            Ok(m) => m,
            Err(err) => {
                self.rollback_changes(&state.backups);
                return Err(err);
            }
        };
        if let Err(err) = self.sandbox.verify_post_write(self.name(), &resolved_path) {
            self.rollback_changes(&state.backups);
            return Err(err);
        }
        let pre_sha256 = super::compute_sha256_hex(&old_bytes);
        let (file_diff, hunk_ranges, added, removed, drift_delta) =
            build_compact_modify_diff_and_ranges(
                raw_path,
                &old_content,
                &new_content,
                &fp.hunks,
                file_drift,
            );
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            raw_path,
            super::FileWriteKind::Patch,
            (Some(&old_bytes), &final_bytes),
            (added, removed),
            mode,
            actor,
        );
        let post_sha256 = event.sha256().to_owned();
        let ckpt_key = self.spill_snapshot(
            event.seq,
            raw_path,
            &pre_sha256,
            &post_sha256,
            Some(old_content),
            Some(new_content),
        );
        if state.primary_file_info.is_none() {
            state.primary_file_info = Some((
                raw_path.clone(),
                post_sha256.clone(),
                event.seq,
                event.actor.display_badge(),
            ));
        }
        if state.first_diff_snapshot.is_none() {
            state.first_diff_snapshot = Some((
                raw_path.clone(),
                String::new(),
                String::new(),
                file_diff.clone(),
                event.clone(),
            ));
        }
        state.combined_diffs.push(file_diff);
        state.total_bytes_written = state.total_bytes_written.saturating_add(final_bytes.len());
        state.total_hunks_applied = state.total_hunks_applied.saturating_add(fp.hunks.len());
        state.overall_max_drift = state.overall_max_drift.max(file_drift);
        state.total_added = state.total_added.saturating_add(added);
        state.total_removed = state.total_removed.saturating_add(removed);
        state.summaries.push(PatchedFileSummary {
            path: raw_path.clone(),
            hunks_applied: fp.hunks.len(),
            max_line_drift: file_drift,
            line_drift_delta: drift_delta,
            hunk_ranges,
            lines_added: added,
            lines_removed: removed,
            pre_sha256,
            sha256: post_sha256,
            checkpoint_key: Some(ckpt_key),
            ledger_seq: event.seq,
        });
        Ok(())
    }
}

mod patch_tail;
use patch_tail::{build_compact_modify_diff_and_ranges, truncate_diff_to_byte_budget};

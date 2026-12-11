//! Sandboxed filesystem tools enforcing canonical path confinement and symlink security.
//!
//! Implements milestone **L16.9** strictly confining `file_read`, `file_write`, and `list_dir`
//! to a single canonical root directory with symlink escape prevention, path-traversal rejection,
//! NUL byte detection, and TOCTOU verification.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Canonical alias for [`SandboxPathError`].
pub use flm_config::security::SandboxPathError as SandboxViolation;
use flm_config::security::{SandboxPathError, resolve_sandboxed_path};
use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    types::ToolName,
};

/// Canonical alias for [`FsSandbox`].
pub type PathSandbox = FsSandbox;

pub mod delete;
pub mod edit;
pub mod edit_file;
pub mod find_files;
pub mod ledger;
pub mod move_file;
pub mod multiedit;
pub mod outside_access;
pub mod patch;
pub mod protected;
pub mod read;
pub mod revert;
pub mod search;
pub mod stat_copy;
pub mod write;
pub mod write_file;

pub use delete::{FsDeleteArgs, FsDeleteTool};
pub use edit::{EditFileArgs, EditFileResult, EditFileTool};
pub use find_files::{
    FindEntryKind, FindFilesArgs, FindFilesResult, FindFilesTool, FoundFileEntry,
};
pub use ledger::{
    DEFAULT_MAIN_AGENT_ID, DEFAULT_MAIN_AGENT_ROLE, FileAccessActor, FileAccessEvent,
    FileAccessLedger, FileActorKind, FileLedgerOperation, FileLedgerSummary, FileProvenanceRollup,
    FileWriteKind, ScopedFileActorGuard, ScriptProvenance, compute_sha256_hex,
    current_scoped_file_actor, enter_scoped_file_actor, perform_atomic_write_bytes, read_file_mode,
    short_sha256, with_scoped_file_actor,
};
pub use move_file::{FsMoveArgs, FsMoveTool};
pub use patch::{
    ApplyPatchArgs, ApplyPatchResult, ApplyPatchTool, MAX_FUZZY_LINE_DRIFT, PatchedFileSummary,
};
pub use protected::{
    ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, ERR_MSG_PROTECTED_CONFIG_RESTORE_FAILED,
    ERR_MSG_SECRET_FILE_ACCESS_PROHIBITED, FERRISLM_CONFIG_DIR, PROTECTED_FILES,
    ProtectedConfigSnapshot, ProtectedFile, ProtectedFileClass, is_ferrislm_path,
    is_protected_config_resolved_path, is_protected_config_shell_mutation, is_secret_file_path,
    protected_file_class, secret_file_access_denied,
};
pub use read::{FileReadArgs, FileReadResult, FileReadTool, MAX_READABLE_FILE_BYTES};
pub use revert::RevertHandle;
pub use search::{
    FileMatchCount, SearchFilesArgs, SearchFilesResult, SearchFilesTool, SearchMatch,
    SearchOutputMode,
};
pub use stat_copy::{FsCopyArgs, FsCopyTool, FsStatArgs, FsStatResult, FsStatTool};
pub use write::FileWriteTool;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VirtualConfigKind {
    AgentToml,
    McpJson,
}

pub(crate) fn parse_virtual_config_path(raw_path: &str) -> Option<VirtualConfigKind> {
    let normalized = raw_path.trim_start_matches("./").trim_start_matches('/');
    match normalized {
        ".ferrislm/agent.toml" => Some(VirtualConfigKind::AgentToml),
        ".ferrislm/mcp.json" => Some(VirtualConfigKind::McpJson),
        _ => None,
    }
}

/// Maximum size of a file that the in-place editing tools (`edit_file`, `apply_patch`)
/// will load into memory in full. Larger files must be rewritten wholesale by `file_write`.
pub(crate) const MAX_EDITABLE_FILE_BYTES: u64 = 50 * 1024 * 1024;

pub(crate) fn count_diff_stats(unified_diff: &str) -> (usize, usize) {
    let mut added = 0;
    let mut removed = 0;
    for line in unified_diff.lines() {
        if line.starts_with('+') && !line.starts_with("+++") {
            added += 1;
        } else if line.starts_with('-') && !line.starts_with("---") {
            removed += 1;
        }
    }
    (added, removed)
}

/// Filesystem sandbox confining file operations to a single canonical root directory
/// and per-session relative `cwd` (`WorkspaceContext`, `L73.A.1`).
#[derive(Debug, Clone)]
pub struct FsSandbox {
    canonical_root: PathBuf,
    workspace_context: crate::sandbox::SharedWorkspaceContext,
    hot_reload_engine: Option<flm_config::HotReloadConfigEngine>,
    vcs_engine: Option<Arc<std::sync::Mutex<flm_vcs::JjWorkspaceEngine>>>,
    ledger: Arc<FileAccessLedger>,
    actor: FileAccessActor,
    branch_id: Option<String>,
    observation_store: Option<crate::observation::ObservationStore>,
    revert_handles: Arc<std::sync::Mutex<Vec<RevertHandle>>>,
    outside_access: outside_access::OutsideWorkspaceApprovalBridge,
}

impl PartialEq for FsSandbox {
    fn eq(&self, other: &Self) -> bool {
        self.canonical_root == other.canonical_root
            && self.branch_id == other.branch_id
            && self.workspace_context.cwd_relative() == other.workspace_context.cwd_relative()
            && self.hot_reload_engine.is_some() == other.hot_reload_engine.is_some()
            && self.vcs_engine.is_some() == other.vcs_engine.is_some()
    }
}

impl Eq for FsSandbox {}

mod fs_tail;
pub use fs_tail::{
    DEFAULT_MAX_TRAVERSAL_ENTRIES, EDIT_RECEIPT_DIFF_HEAD_LINES, EDIT_RECEIPT_DIFF_TAIL_LINES,
    EditReceipt, FileWriteArgs, FileWriteResult, ListDirArgs, ListDirEntry, ListDirResult,
    MAX_EDIT_RECEIPT_DIFF_LINES, bound_unified_diff,
};
mod fs_list_dir;

pub use fs_list_dir::*;

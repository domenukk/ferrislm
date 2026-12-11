//! In-process Jujutsu (`jj-lib` architecture) workspace engine (`JjWorkspaceEngine`).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_box::{BoxError, BoxVfs, OsBoxVfs, normalize_vfs_path};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::provenance::VcsAttribution;
pub use crate::{
    provenance::{compute_tree_digest, diff_merkle_trees, restore_paths},
    working_copy::{LockedWorkingCopy, MerkleTreeSnapshot, SharedFileBytes},
};

/// Initial root commit identifier constant.
pub const ROOT_COMMIT_ID_HEX: &str = "00000000000000000000000000000000";
/// Initial root change identifier constant.
pub const ROOT_CHANGE_ID_HEX: &str = "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz";
/// Initial root operation identifier constant.
pub const ROOT_OPERATION_ID_HEX: &str = "op-0000000000000000";
/// Subpath under workspace root for persisted VCS state.
pub const STATE_FILE_SUBPATH: &str = ".jj/vcs_state.json";
/// Query alias for HEAD commit.
pub const QUERY_HEAD: &str = "HEAD";
/// Query alias for latest commit.
pub const QUERY_LATEST: &str = "latest";
/// Query alias for active working copy commit.
pub const QUERY_AT: &str = "@";

/// Errors returned by [`JjWorkspaceEngine`], [`LockedWorkingCopy`], and [`WorkspaceContainmentSandbox`](crate::sandbox::WorkspaceContainmentSandbox).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum VcsError {
    /// Underlying `flm-box` VFS or applet error.
    #[error("VFS error: {0}")]
    BoxVfsError(#[from] BoxError),
    /// Referenced `CommitId` does not exist in the revision DAG.
    #[error("unknown commit ID: '{commit_id}'")]
    CommitNotFound {
        /// Missing commit ID string.
        commit_id: String,
    },
    /// Referenced `OperationId` does not exist in the transactional `OpStore`.
    #[error("unknown operation ID: '{operation_id}'")]
    OperationNotFound {
        /// Missing operation ID string.
        operation_id: String,
    },
    /// Write operation outside `workspace_root` was blocked by `WorkspaceContainmentSandbox`.
    #[error("sandbox access denied ({errno_code}) for '{path}': {reason}")]
    SandboxAccessDenied {
        /// Forbidden target path.
        path: String,
        /// POSIX errno string (`EACCES` / `EPERM`).
        errno_code: String,
        /// Diagnostic reason.
        reason: String,
    },
    /// Invalid VCS operation or merge input.
    #[error("invalid VCS operation: {detail}")]
    InvalidOperation {
        /// Diagnostic detail.
        detail: String,
    },
}

/// Strongly-typed Jujutsu (`jj`) transactional operation log identifier (`OpStore` key).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OperationId(pub String);

impl OperationId {
    /// Returns the string slice representation of this `OperationId`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Strongly-typed Jujutsu (`jj`) logical change identifier (`ChangeId`), preserved across rewrites.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ChangeId(pub String);

impl ChangeId {
    /// Returns the string slice representation of this `ChangeId`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Strongly-typed Jujutsu (`jj`) immutable content-addressed commit identifier (`CommitId`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CommitId(pub String);

impl CommitId {
    /// Returns the string slice representation of this `CommitId`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Lineage tuple `(jj_change_id, jj_commit_id, jj_op_id)` stored on every conversation tree node (`L64.7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationRevisionLineage {
    /// Logical `jj` change identifier for this conversation node.
    pub jj_change_id: ChangeId,
    /// Immutable `jj` commit snapshot identifier for this conversation node.
    pub jj_commit_id: CommitId,
    /// Transactional `jj` operation log identifier at the end of this turn.
    pub jj_op_id: OperationId,
}

impl ConversationRevisionLineage {
    /// Returns a reference to `self.jj_change_id`.
    #[must_use]
    pub const fn jj_change_id(&self) -> &ChangeId {
        &self.jj_change_id
    }

    /// Returns a reference to `self.jj_commit_id`.
    #[must_use]
    pub const fn jj_commit_id(&self) -> &CommitId {
        &self.jj_commit_id
    }

    /// Returns a reference to `self.jj_op_id`.
    #[must_use]
    pub const fn jj_op_id(&self) -> &OperationId {
        &self.jj_op_id
    }
}

/// Immutable commit node in the `JjWorkspaceEngine` revision DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitNode {
    /// Immutable content-addressed commit identifier.
    pub commit_id: CommitId,
    /// Logical change identifier.
    pub change_id: ChangeId,
    /// Parent commit identifiers (`C_0` or multiple parents for merge commits).
    pub parents: Vec<CommitId>,
    /// Description / commit message.
    pub description: String,
    /// Snapshot of the workspace Merkle tree at this commit.
    pub tree: MerkleTreeSnapshot,
    /// Optional agent, subagent, or script attribution recorded for this commit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<VcsAttribution>,
}

impl CommitNode {
    /// Returns the commit timestamp in Unix milliseconds derived from attribution metadata (or 0 if unattributed).
    #[must_use]
    pub fn timestamp_unix_ms(&self) -> u64 {
        self.attribution
            .as_ref()
            .map_or(0, |a| a.timestamp_epoch_secs.saturating_mul(1_000))
    }
}

/// Transactional operation record stored in `JjWorkspaceEngine`'s `OpStore`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationRecord {
    /// Unique transactional operation identifier.
    pub op_id: OperationId,
    /// Parent operation identifier (`None` for the genesis operation).
    pub parent_op_id: Option<OperationId>,
    /// Working-copy head `CommitId` active at this operation.
    pub wc_commit_id: CommitId,
    /// Working-copy logical `ChangeId` active at this operation.
    pub wc_change_id: ChangeId,
    /// Human-readable description of the operation (`"begin_tool_step"`, `"finish_tool_step"`, etc.).
    pub description: String,
    /// Optional agent, subagent, or script attribution recorded for this operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<VcsAttribution>,
}

/// Un-bypassable 4-phase turn & tool snapshot sandwich guard (`L64.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnVcsGuard {
    /// Operation log ID recorded immediately prior to tool or subprocess dispatch.
    pub op_before: OperationId,
    /// Working-copy `CommitId` captured immediately prior to tool or subprocess dispatch.
    pub commit_before: CommitId,
    /// Active logical `ChangeId` for the turn.
    pub change_id: ChangeId,
    /// Optional actor/tool/script attribution bound to this step guard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<VcsAttribution>,
}

/// Status of a file in a [`WorkspaceDiffSummary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiffFileStatus {
    /// File was newly created (`[+]`).
    Added,
    /// Existing file was modified (`[M]`).
    Modified,
    /// Existing file was deleted (`[-]`).
    Deleted,
}

/// Per-file unified diff entry emitted by [`JjWorkspaceEngine::finish_tool_step`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDiffEntry {
    /// Canonical workspace path.
    pub path: String,
    /// Change classification (`Added`, `Modified`, `Deleted`).
    pub status: DiffFileStatus,
    /// Standard unified diff text (`--- a/...`, `+++ b/...`, `@@ ... @@`).
    pub unified_diff: String,
    /// Count of added lines (`+`).
    pub lines_added: usize,
    /// Count of removed lines (`-`).
    pub lines_removed: usize,
}

/// Summary of all workspace mutations captured between `begin_tool_step` and `finish_tool_step`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceDiffSummary {
    /// Operation ID before tool execution.
    pub op_before: OperationId,
    /// Operation ID after post-execution working-copy snapshot.
    pub op_after: OperationId,
    /// Commit ID before tool execution.
    pub commit_before: CommitId,
    /// Commit ID after post-execution working-copy snapshot.
    pub commit_after: CommitId,
    /// Logical `ChangeId` for this turn.
    pub change_id: ChangeId,
    /// Per-file unified diffs sorted by path.
    pub files: Vec<FileDiffEntry>,
    /// Optional actor/tool/script attribution recorded for this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<VcsAttribution>,
}

/// Structured review record persisted in workspace VCS metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewMetadata {
    /// Turn identifier being reviewed.
    pub turn_id: String,
    /// Verdict string (`"approve"`, `"request_changes"`, `"comment_only"`).
    pub verdict: Option<String>,
    /// High-level review comment or summary.
    pub comment: Option<String>,
    /// Timestamp of review recording (UTC seconds since epoch).
    pub recorded_at_epoch_secs: u64,
}

/// Persisted state of a [`JjWorkspaceEngine`] stored in `.jj/vcs_state.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsPersistedState {
    /// Revision DAG commits.
    pub commits: BTreeMap<CommitId, CommitNode>,
    /// Operation log entries.
    pub operations: BTreeMap<OperationId, OperationRecord>,
    /// Operation monotonic sequence counter.
    pub op_sequence: u64,
    /// Change monotonic sequence counter.
    pub change_sequence: u64,
    /// Active operation ID.
    pub current_op_id: OperationId,
    /// Active commit ID.
    pub current_commit_id: CommitId,
    /// Active change ID.
    pub current_change_id: ChangeId,
    /// Review feedback metadata indexed by turn ID.
    #[serde(default)]
    pub reviews: BTreeMap<String, ReviewMetadata>,
}

/// Dual storage backend configuration for [`JjWorkspaceEngine`] (`L64.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VcsBackendKind {
    /// Colocated native filesystem mode (`.jj/` + `.git/` on Desktop & Android).
    ColocatedNativeGit,
    /// Pure-Rust `BoxVfs` native backend (iOS security-scoped containers & WebAssembly OPFS).
    VirtualBoxVfs,
}

/// First-party in-process Jujutsu (`jj-lib` architecture) workspace VCS engine (`L64.4`–`L64.9`).
#[derive(Debug)]
pub struct JjWorkspaceEngine {
    pub(crate) backend_kind: VcsBackendKind,
    pub(crate) workspace_root: String,
    pub(crate) vfs: Arc<dyn BoxVfs>,
    pub(crate) commits: BTreeMap<CommitId, CommitNode>,
    pub(crate) operations: BTreeMap<OperationId, OperationRecord>,
    pub(crate) op_sequence: u64,
    pub(crate) change_sequence: u64,
    pub(crate) current_op_id: OperationId,
    pub(crate) current_commit_id: CommitId,
    pub(crate) current_change_id: ChangeId,
    pub(crate) reviews: BTreeMap<String, ReviewMetadata>,
    pub(crate) host_workspace_dir: Option<PathBuf>,
}

impl JjWorkspaceEngine {
    /// Opens or initializes a `JjWorkspaceEngine` over a pure-Rust [`BoxVfs`] backend
    /// (used for WebAssembly OPFS `BrowserLocalDirVfs`, `IosSecurityScopedVfs`, and in-memory testing).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if the initial working-copy snapshot cannot be captured.
    pub fn new_box_vfs(vfs: Arc<dyn BoxVfs>, workspace_root: &str) -> Result<Self, VcsError> {
        Self::initialize_with_backend(VcsBackendKind::VirtualBoxVfs, vfs, workspace_root, None)
    }

    /// Opens or initializes a `JjWorkspaceEngine` over a virtual [`BoxVfs`] backend (`Track L112.B`).
    ///
    /// # Errors
    /// Returns [`VcsError`] if the initial working-copy snapshot cannot be captured.
    pub fn new_virtual(workspace_root: &str, vfs: Arc<dyn BoxVfs>) -> Result<Self, VcsError> {
        Self::new_box_vfs(vfs, workspace_root)
    }

    /// Opens or initializes a colocated native filesystem `JjWorkspaceEngine` over `host_workspace_dir`
    /// (`OsBoxVfs` + `.jj/` metadata tracking).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if the workspace directory cannot be initialized or snapshotted.
    pub fn new_native_colocated(
        host_workspace_dir: &str,
        virtual_root: &str,
    ) -> Result<Self, VcsError> {
        let os_vfs = Arc::new(OsBoxVfs::with_virtual_root(
            host_workspace_dir,
            virtual_root,
        ));
        Self::initialize_with_backend(
            VcsBackendKind::ColocatedNativeGit,
            os_vfs,
            virtual_root,
            Some(PathBuf::from(host_workspace_dir)),
        )
    }

    fn load_persisted_state_with_recovery(
        vfs: &dyn BoxVfs,
        state_path: &str,
        bak_path: &str,
        host_workspace_dir: Option<&Path>,
    ) -> Result<VcsPersistedState, VcsError> {
        if let Some(host_dir) = host_workspace_dir
            && let Err(err) = jj_tree_sync::heal_corrupt_vcs_state(host_dir)
        {
            tracing::debug!(error = %err, "heal_corrupt_vcs_state on workspace open returned warning");
        }
        let primary_bytes = vfs.read_file(state_path).unwrap_or_else(|_err| Vec::new());
        match serde_json::from_slice::<VcsPersistedState>(&primary_bytes) {
            Ok(state) => Ok(state),
            Err(primary_err) => {
                tracing::warn!(
                    error = %primary_err,
                    path = %state_path,
                    "Primary .jj/vcs_state.json failed to parse; attempting backup recovery"
                );
                let bak_bytes = vfs.read_file(bak_path).map_err(|_bak_err| {
                    VcsError::InvalidOperation {
                        detail: format!(
                            "failed to parse persisted VCS state at '{state_path}': {primary_err}"
                        ),
                    }
                })?;
                let recovered = serde_json::from_slice::<VcsPersistedState>(&bak_bytes).map_err(
                    |e| VcsError::InvalidOperation {
                        detail: format!(
                            "failed to parse persisted VCS state and backup at '{state_path}': {e}"
                        ),
                    },
                )?;
                vfs.write_file(state_path, &bak_bytes)?;
                Ok(recovered)
            }
        }
    }

    fn initialize_with_backend(
        backend_kind: VcsBackendKind,
        vfs: Arc<dyn BoxVfs>,
        workspace_root: &str,
        host_workspace_dir: Option<PathBuf>,
    ) -> Result<Self, VcsError> {
        let canonical_root = normalize_vfs_path("/", workspace_root)?;

        let state_path = format!(
            "{}/{}",
            canonical_root.trim_end_matches('/'),
            STATE_FILE_SUBPATH
        );
        let bak_path = format!("{state_path}.bak");
        if vfs.exists(&state_path) || vfs.exists(&bak_path) {
            let mut parsed_state = Self::load_persisted_state_with_recovery(
                vfs.as_ref(),
                &state_path,
                &bak_path,
                host_workspace_dir.as_deref(),
            )?;
            crate::store::hydrate_commits_from_blob_store(
                vfs.as_ref(),
                &canonical_root,
                &mut parsed_state.commits,
            )?;
            return Ok(Self {
                backend_kind,
                workspace_root: canonical_root,
                vfs,
                commits: parsed_state.commits,
                operations: parsed_state.operations,
                op_sequence: parsed_state.op_sequence,
                change_sequence: parsed_state.change_sequence,
                current_op_id: parsed_state.current_op_id,
                current_commit_id: parsed_state.current_commit_id,
                current_change_id: parsed_state.current_change_id,
                reviews: parsed_state.reviews,
                host_workspace_dir,
            });
        }

        let locked_wc = LockedWorkingCopy::new(vfs.as_ref(), &canonical_root);
        let initial_tree = locked_wc.snapshot()?;

        let root_commit_id = CommitId(ROOT_COMMIT_ID_HEX.to_owned());
        let root_change_id = ChangeId(ROOT_CHANGE_ID_HEX.to_owned());
        let root_op_id = OperationId(ROOT_OPERATION_ID_HEX.to_owned());

        let root_commit = CommitNode {
            commit_id: root_commit_id.clone(),
            change_id: root_change_id.clone(),
            parents: Vec::new(),
            description: "initial workspace snapshot".to_owned(),
            tree: initial_tree,
            attribution: None,
        };
        let root_op = OperationRecord {
            op_id: root_op_id.clone(),
            parent_op_id: None,
            wc_commit_id: root_commit_id.clone(),
            wc_change_id: root_change_id.clone(),
            description: "initialize JjWorkspaceEngine".to_owned(),
            attribution: None,
        };

        let mut commits = BTreeMap::new();
        let _prev_c = commits.insert(root_commit_id.clone(), root_commit);
        let mut operations = BTreeMap::new();
        let _prev_op = operations.insert(root_op_id.clone(), root_op);

        let engine = Self {
            backend_kind,
            workspace_root: canonical_root,
            vfs,
            commits,
            operations,
            op_sequence: 0,
            change_sequence: 0,
            current_op_id: root_op_id,
            current_commit_id: root_commit_id,
            current_change_id: root_change_id,
            reviews: BTreeMap::new(),
            host_workspace_dir,
        };
        if let Err(err) = engine.save_state() {
            tracing::warn!("failed saving initial vcs state: {err}");
        }
        Ok(engine)
    }

    /// Returns the active [`VcsBackendKind`].
    #[must_use]
    pub const fn backend_kind(&self) -> VcsBackendKind {
        self.backend_kind
    }

    /// Returns the canonical workspace root path.
    #[must_use]
    pub fn workspace_root(&self) -> &str {
        &self.workspace_root
    }

    /// Returns a reference to the underlying [`BoxVfs`].
    #[must_use]
    pub fn vfs(&self) -> &Arc<dyn BoxVfs> {
        &self.vfs
    }

    /// Returns the active working-copy `ChangeId` (`jj_change_id`).
    #[must_use]
    pub const fn jj_change_id(&self) -> &ChangeId {
        &self.current_change_id
    }

    /// Returns the active working-copy `CommitId` (`jj_commit_id`).
    #[must_use]
    pub const fn jj_commit_id(&self) -> &CommitId {
        &self.current_commit_id
    }

    /// Returns the active `OperationId` (`jj_op_id`).
    #[must_use]
    pub const fn current_operation_id(&self) -> &OperationId {
        &self.current_op_id
    }

    /// Returns the [`ConversationRevisionLineage`] tuple `(jj_change_id, jj_commit_id, jj_op_id)`
    /// for recording on a `ChatMessage` node in `flm-chat`.
    #[must_use]
    pub fn current_lineage(&self) -> ConversationRevisionLineage {
        ConversationRevisionLineage {
            jj_change_id: self.current_change_id.clone(),
            jj_commit_id: self.current_commit_id.clone(),
            jj_op_id: self.current_op_id.clone(),
        }
    }

    /// Looks up a [`CommitNode`] by its `CommitId`.
    #[must_use]
    pub fn get_commit(&self, commit_id: &CommitId) -> Option<&CommitNode> {
        self.commits.get(commit_id)
    }

    /// Acquires a [`LockedWorkingCopy`] bound to this engine's `BoxVfs` and `workspace_root`.
    #[must_use]
    pub fn lock_working_copy(&self) -> LockedWorkingCopy<'_> {
        LockedWorkingCopy::new(self.vfs.as_ref(), &self.workspace_root)
    }

    /// Returns the optional host workspace directory if running on a native filesystem backend.
    #[must_use]
    pub fn host_workspace_dir(&self) -> Option<&Path> {
        self.host_workspace_dir.as_deref()
    }

    /// Phase 1 of the Un-Bypassable Turn & Tool Snapshot Sandwich (`L64.5`):
    /// Snapshots any external user/IDE edits prior to tool dispatch and returns a [`TurnVcsGuard`].
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if snapshotting the working copy fails.
    pub fn begin_tool_step(&mut self) -> Result<TurnVcsGuard, VcsError> {
        self.begin_tool_step_with_attribution(None)
    }

    /// Phase 1 of the Un-Bypassable Turn & Tool Snapshot Sandwich with explicit [`VcsAttribution`].
    ///
    /// Any out-of-band human/IDE edits detected prior to tool execution are committed separately
    /// under [`VcsAttribution::external_user`] so external edits are never conflated with the agent's changes.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if snapshotting the working copy fails.
    pub fn begin_tool_step_with_attribution(
        &mut self,
        attribution: Option<VcsAttribution>,
    ) -> Result<TurnVcsGuard, VcsError> {
        let tree = self.lock_working_copy().snapshot()?;
        let current_commit =
            self.commits
                .get(&self.current_commit_id)
                .ok_or_else(|| VcsError::CommitNotFound {
                    commit_id: self.current_commit_id.0.clone(),
                })?;

        if tree.tree_digest != current_commit.tree.tree_digest {
            let ext_diffs = diff_merkle_trees(&current_commit.tree, &tree);
            let ext_attr = VcsAttribution::external_user();
            let ext_desc =
                crate::provenance::format_attribution_commit_description(&ext_attr, &ext_diffs);
            let new_change = self.allocate_change_id();
            let _new_commit = self.record_snapshot_commit_attributed(
                vec![self.current_commit_id.clone()],
                new_change,
                tree,
                &ext_desc,
                Some(ext_attr),
            );
        }

        Ok(TurnVcsGuard {
            op_before: self.current_op_id.clone(),
            commit_before: self.current_commit_id.clone(),
            change_id: self.current_change_id.clone(),
            attribution,
        })
    }

    /// Phase 3 & 4 of the Un-Bypassable Turn & Tool Snapshot Sandwich (`L64.5`):
    /// Invokes `LockedWorkingCopy::snapshot`, commits `commit_after` into `OpStore` (`op_after`),
    /// and computes unified diffs (`tree_diff`) across all created, modified, or deleted files.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if the working copy cannot be snapshotted or `guard.commit_before` is missing.
    pub fn finish_tool_step(
        &mut self,
        guard: &TurnVcsGuard,
    ) -> Result<WorkspaceDiffSummary, VcsError> {
        self.finish_tool_step_with_attribution(guard, None)
    }

    /// Phase 3 & 4 of the Un-Bypassable Turn & Tool Snapshot Sandwich with optional override [`VcsAttribution`].
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if the working copy cannot be snapshotted or `guard.commit_before` is missing.
    pub fn finish_tool_step_with_attribution(
        &mut self,
        guard: &TurnVcsGuard,
        attribution_override: Option<VcsAttribution>,
    ) -> Result<WorkspaceDiffSummary, VcsError> {
        let after_tree = self.lock_working_copy().snapshot()?;
        let before_node = self
            .commits
            .get(&guard.commit_before)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: guard.commit_before.0.clone(),
            })?
            .clone();

        let effective_attr = attribution_override.or_else(|| guard.attribution.clone());
        let file_diffs = diff_merkle_trees(&before_node.tree, &after_tree);
        let commit_after = if after_tree.tree_digest == before_node.tree.tree_digest {
            guard.commit_before.clone()
        } else {
            let next_change = self.allocate_change_id();
            let description = effective_attr.as_ref().map_or_else(
                || "post-tool working copy snapshot".to_owned(),
                |attr| crate::provenance::format_attribution_commit_description(attr, &file_diffs),
            );
            self.record_snapshot_commit_attributed(
                vec![guard.commit_before.clone()],
                next_change,
                after_tree,
                &description,
                effective_attr.clone(),
            )
        };

        Ok(WorkspaceDiffSummary {
            op_before: guard.op_before.clone(),
            op_after: self.current_op_id.clone(),
            commit_before: guard.commit_before.clone(),
            commit_after,
            change_id: self.current_change_id.clone(),
            files: file_diffs,
            attribution: effective_attr,
        })
    }

    pub(crate) fn allocate_change_id(&mut self) -> ChangeId {
        self.change_sequence += 1;
        ChangeId(format!("chg-{:016x}", self.change_sequence))
    }

    pub(crate) fn record_snapshot_commit(
        &mut self,
        parents: Vec<CommitId>,
        change_id: ChangeId,
        tree: MerkleTreeSnapshot,
        description: &str,
    ) -> CommitId {
        self.record_snapshot_commit_attributed(parents, change_id, tree, description, None)
    }

    /// Records a snapshot commit with optional attribution metadata.
    pub fn record_snapshot_commit_attributed(
        &mut self,
        parents: Vec<CommitId>,
        change_id: ChangeId,
        tree: MerkleTreeSnapshot,
        description: &str,
        attribution: Option<VcsAttribution>,
    ) -> CommitId {
        let mut hasher = Sha256::new();
        hasher.update(change_id.0.as_bytes());
        hasher.update(tree.tree_digest.as_bytes());
        for p in &parents {
            hasher.update(p.0.as_bytes());
        }
        let commit_hex = hex::encode(hasher.finalize());
        let short_hex: String = commit_hex.chars().take(32).collect();
        let commit_id = CommitId(short_hex);

        let node = CommitNode {
            commit_id: commit_id.clone(),
            change_id: change_id.clone(),
            parents,
            description: description.to_owned(),
            tree,
            attribution: attribution.clone(),
        };
        self.commits.insert(commit_id.clone(), node);
        self.current_commit_id = commit_id.clone();
        self.current_change_id = change_id.clone();
        self.record_operation_attributed(commit_id.clone(), change_id, description, attribution);
        if let Err(err) = self.save_state() {
            tracing::warn!("failed auto-persisting vcs state after commit: {err}");
        }
        commit_id
    }

    pub(crate) fn record_operation(
        &mut self,
        wc_commit_id: CommitId,
        wc_change_id: ChangeId,
        description: &str,
    ) -> OperationId {
        self.record_operation_attributed(wc_commit_id, wc_change_id, description, None)
    }

    pub(crate) fn record_operation_attributed(
        &mut self,
        wc_commit_id: CommitId,
        wc_change_id: ChangeId,
        description: &str,
        attribution: Option<VcsAttribution>,
    ) -> OperationId {
        self.op_sequence += 1;
        let op_id = OperationId(format!("op-{:016x}", self.op_sequence));
        let rec = OperationRecord {
            op_id: op_id.clone(),
            parent_op_id: Some(self.current_op_id.clone()),
            wc_commit_id,
            wc_change_id,
            description: description.to_owned(),
            attribution,
        };
        let _prev = self.operations.insert(op_id.clone(), rec);
        self.current_op_id = op_id.clone();
        op_id
    }

    /// Returns the virtual path to the state persistence file.
    #[must_use]
    pub fn state_file_path(&self) -> String {
        format!(
            "{}/{}",
            self.workspace_root.trim_end_matches('/'),
            STATE_FILE_SUBPATH
        )
    }

    /// Persists this engine's revision DAG, operation log, and review metadata into `.jj/vcs_state.json`.
    ///
    /// # Errors
    /// Returns [`VcsError`] if serialization or VFS write fails.
    pub fn save_state(&self) -> Result<(), VcsError> {
        crate::store::persist_jj_and_git_stores(
            self.vfs.as_ref(),
            &crate::store::JjGitStoreSnapshot {
                workspace_root: &self.workspace_root,
                backend_kind: self.backend_kind,
                commits: &self.commits,
                operations: &self.operations,
                current_op_id: &self.current_op_id,
                current_commit_id: &self.current_commit_id,
                host_workspace_dir: self.host_workspace_dir.as_deref(),
            },
        )?;

        let compact_commits: BTreeMap<CommitId, CommitNode> = self
            .commits
            .iter()
            .map(|(cid, node)| {
                let compact_node = CommitNode {
                    commit_id: node.commit_id.clone(),
                    change_id: node.change_id.clone(),
                    parents: node.parents.clone(),
                    description: node.description.clone(),
                    tree: MerkleTreeSnapshot {
                        tree_digest: node.tree.tree_digest.clone(),
                        files: BTreeMap::new(),
                    },
                    attribution: node.attribution.clone(),
                };
                (cid.clone(), compact_node)
            })
            .collect();

        let state_path = self.state_file_path();
        let state = VcsPersistedState {
            commits: compact_commits,
            operations: self.operations.clone(),
            op_sequence: self.op_sequence,
            change_sequence: self.change_sequence,
            current_op_id: self.current_op_id.clone(),
            current_commit_id: self.current_commit_id.clone(),
            current_change_id: self.current_change_id.clone(),
            reviews: self.reviews.clone(),
        };
        let bytes = serde_json::to_vec(&state).map_err(|err| {
            VcsError::BoxVfsError(BoxError::IoError {
                path: state_path.clone(),
                detail: format!("failed serializing vcs state: {err}"),
            })
        })?;
        let bak_path = format!("{state_path}.bak");
        if let Some(ref host_dir) = self.host_workspace_dir {
            let host_state = host_dir.join(STATE_FILE_SUBPATH);
            let host_bak = host_dir.join(format!("{STATE_FILE_SUBPATH}.bak"));
            if let Err(err) = jj_tree_sync::write_file_atomic_synced(&host_bak, &bytes) {
                tracing::debug!(error = %err, "Failed writing atomic vcs_state.json.bak");
            }
            jj_tree_sync::write_file_atomic_synced(&host_state, &bytes).map_err(|err| {
                VcsError::BoxVfsError(BoxError::IoError {
                    path: state_path.clone(),
                    detail: err.to_string(),
                })
            })?;
        } else {
            self.vfs
                .write_file(&bak_path, &bytes)
                .map_err(VcsError::BoxVfsError)?;
            self.vfs
                .write_file(&state_path, &bytes)
                .map_err(VcsError::BoxVfsError)?;
        }

        Ok(())
    }

    /// Returns an immutable reference to all commits in the revision DAG.
    #[must_use]
    pub const fn commits(&self) -> &BTreeMap<CommitId, CommitNode> {
        &self.commits
    }

    /// Returns an immutable reference to all operations in the `OpStore`.
    #[must_use]
    pub const fn operations(&self) -> &BTreeMap<OperationId, OperationRecord> {
        &self.operations
    }

    /// Returns an immutable reference to all review metadata records indexed by turn ID.
    #[must_use]
    pub const fn reviews(&self) -> &BTreeMap<String, ReviewMetadata> {
        &self.reviews
    }
}

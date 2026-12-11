#![forbid(unsafe_code)]
//! Pre-mutation content-addressed `WorkspaceCheckpoint` capture and restoration (`L78.C.1`).
//!
//! Captures a content-addressed `[u8; 32]` SHA-256 tree digest (`CheckpointId`) before the first
//! mutating tool execution (`file_write`, `edit_file`, `shell`, `python`) in any turn, capped at
//! [`MAX_CHECKPOINTS_PER_CONVERSATION`] per conversation and held strictly in-memory under
//! Anonymous mode (`L75.H.7`).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    fmt,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::engine::VcsError;

/// Durable storage table / directory name for workspace checkpoints (`L78.C.1`).
pub const TABLE_WORKSPACE_CHECKPOINTS: &str = "workspace_checkpoints";

/// Directories ignored during workspace checkpoint capture (`L78.C.1`).
pub const IGNORED_CHECKPOINT_DIRS: &[&str] = &[
    ".git",
    ".jj",
    "target",
    "node_modules",
    TABLE_WORKSPACE_CHECKPOINTS,
    "rewind_checkpoints",
];

/// File extensions ignored during workspace checkpoint capture (`L78.C.1`).
pub const IGNORED_CHECKPOINT_EXTENSIONS: &[&str] = &[".redb", ".redb-lock", ".lock", ".flock"];

/// Maximum number of retained workspace checkpoints per conversation (`L78.C.1`).
pub const MAX_CHECKPOINTS_PER_CONVERSATION: usize = 100;

/// Canonical list of mutating tool names that trigger pre-mutation checkpoint capture (`L78.C.1`).
pub const MUTATING_TOOL_NAMES: &[&str] = &["file_write", "edit_file", "shell", "python"];

/// Returns `true` if `tool_name` can mutate workspace files and therefore requires a
/// pre-mutation [`WorkspaceCheckpoint`] (`L78.C.1`).
#[must_use]
pub fn is_mutating_tool(tool_name: &str) -> bool {
    MUTATING_TOOL_NAMES.contains(&tool_name)
}

/// Content-addressed 32-byte SHA-256 tree digest identifying a [`WorkspaceCheckpoint`] (`L78.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CheckpointId([u8; 32]);

impl CheckpointId {
    /// Creates a [`CheckpointId`] from raw 32-byte SHA-256 digest bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Returns the raw 32-byte SHA-256 digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encodes the 32-byte digest as a 64-character lowercase hexadecimal string.
    #[must_use]
    pub fn to_hex(&self) -> String {
        const HEX_DIGITS: [char; 16] = [
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
        ];
        let mut out = String::with_capacity(64);
        for &byte in &self.0 {
            if let Some(&hi) = HEX_DIGITS.get(usize::from(byte >> 4)) {
                out.push(hi);
            }
            if let Some(&lo) = HEX_DIGITS.get(usize::from(byte & 0x0f)) {
                out.push(lo);
            }
        }
        out
    }

    /// Parses a 64-character hexadecimal string into a [`CheckpointId`].
    ///
    /// # Errors
    /// Returns [`VcsError::InvalidOperation`] if `hex` is not a valid 64-char hex string.
    pub fn from_hex(hex: &str) -> Result<Self, VcsError> {
        let trimmed = hex.trim();
        if trimmed.len() != 64 {
            return Err(VcsError::InvalidOperation {
                detail: format!(
                    "CheckpointId hex must be 64 characters, got {}",
                    trimmed.len()
                ),
            });
        }
        let mut bytes = [0_u8; 32];
        for (idx, slot) in bytes.iter_mut().enumerate() {
            let start = idx.saturating_mul(2);
            let pair = trimmed
                .get(start..start + 2)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "invalid hex slice boundary".to_owned(),
                })?;
            *slot = u8::from_str_radix(pair, 16).map_err(|err| VcsError::InvalidOperation {
                detail: format!("invalid hex byte '{pair}' in CheckpointId: {err}"),
            })?;
        }
        Ok(Self(bytes))
    }
}

impl fmt::Display for CheckpointId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Kind and original target metadata for a pre-existing untracked workspace entry (`L78.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreservedUntrackedEntry {
    /// Pre-existing `BloatGuard`-excluded or `.git/info/exclude` regular file.
    RegularFile,
    /// Pre-existing symbolic link with its exact captured link target.
    Symlink {
        /// Original symbolic link target read via `std::fs::read_link` at checkpoint capture time.
        target: PathBuf,
    },
}

/// Complete snapshot of tracked workspace files captured prior to a turn's first mutation (`L78.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceCheckpoint {
    /// Content-addressed tree digest.
    pub checkpoint_id: CheckpointId,
    /// Conversation identifier that captured this checkpoint.
    pub conversation_id: String,
    /// Turn / message node identifier (`ConversationNode.id`) associated with this checkpoint.
    pub turn_node_id: String,
    /// UTC timestamp in seconds when the checkpoint was captured.
    pub created_at_secs: u64,
    /// Map of relative workspace path (`"src/lib.rs"`) to exact file byte contents.
    pub files: BTreeMap<String, Vec<u8>>,
    /// Pre-existing symlinks, `BloatGuard`-excluded regular files, and `.git/info/exclude`
    /// paths present at capture time that must not be unlinked on restore (`L78.C.1`).
    #[serde(default)]
    pub preserved_untracked_paths: BTreeSet<String>,
    /// Typed metadata for pre-existing untracked files and symlinks preventing symlink-swap,
    /// symlink-retargeting, or binary replacement across checkpoint restore (`L78.C.1`).
    #[serde(default)]
    pub preserved_untracked_entries: BTreeMap<String, PreservedUntrackedEntry>,
}

/// Store managing content-addressed [`WorkspaceCheckpoint`]s with per-conversation FIFO bounding
/// and Anonymous-mode in-memory isolation (`L78.C.1`).
#[derive(Debug, Clone, Default)]
pub struct WorkspaceCheckpointStore {
    store_root: Option<PathBuf>,
    anonymous_mode: bool,
    /// Checkpoints indexed by [`CheckpointId`].
    pub checkpoints: HashMap<CheckpointId, WorkspaceCheckpoint>,
    /// Checkpoint IDs indexed by `turn_node_id` (`(conversation_id, turn_node_id)` and `turn_node_id`).
    pub by_turn: HashMap<String, CheckpointId>,
    by_id: HashMap<CheckpointId, WorkspaceCheckpoint>,
    conv_order: HashMap<String, VecDeque<CheckpointId>>,
}

impl WorkspaceCheckpointStore {
    /// Creates a new [`WorkspaceCheckpointStore`].
    ///
    /// When `anonymous_mode` is `false` and `store_root` is provided, scans
    /// `store_root.join(TABLE_WORKSPACE_CHECKPOINTS)` and loads persisted `{checkpoint_id}.json`
    /// records into `self.checkpoints`, `self.by_turn`, `self.by_id`, and `self.conv_order`.
    #[must_use]
    pub fn new(store_root: Option<PathBuf>, anonymous_mode: bool) -> Self {
        let mut store = Self {
            store_root,
            anonymous_mode,
            checkpoints: HashMap::new(),
            by_turn: HashMap::new(),
            by_id: HashMap::new(),
            conv_order: HashMap::new(),
        };
        if !anonymous_mode && let Some(ref root) = store.store_root {
            let table_dir = root.join(TABLE_WORKSPACE_CHECKPOINTS);
            match std::fs::read_dir(&table_dir) {
                Ok(entries) => {
                    let mut loaded_records: Vec<WorkspaceCheckpoint> = Vec::new();
                    for entry_res in entries {
                        let entry = match entry_res {
                            Ok(entry) => entry,
                            Err(err) => {
                                tracing::debug!(error = %err, "Failed to read checkpoint directory entry");
                                continue;
                            }
                        };
                        let path = entry.path();
                        if path.extension().and_then(|e| e.to_str()) != Some("json") {
                            continue;
                        }
                        match std::fs::read(&path) {
                            Ok(bytes) => {
                                match serde_json::from_slice::<WorkspaceCheckpoint>(&bytes) {
                                    Ok(ckpt) => loaded_records.push(ckpt),
                                    Err(err) => {
                                        tracing::debug!(error = %err, path = %path.display(), "Failed to deserialize workspace checkpoint");
                                    }
                                }
                            }
                            Err(err) => {
                                tracing::debug!(error = %err, path = %path.display(), "Failed to read workspace checkpoint file");
                            }
                        }
                    }
                    loaded_records.sort_by(|a, b| {
                        (a.created_at_secs, a.checkpoint_id)
                            .cmp(&(b.created_at_secs, b.checkpoint_id))
                    });
                    for ckpt in loaded_records {
                        let cid = ckpt.checkpoint_id;
                        let conv_id = ckpt.conversation_id.clone();
                        let turn_id = ckpt.turn_node_id.clone();
                        store.by_turn.insert(turn_id.clone(), cid);
                        store.by_turn.insert(format!("{conv_id}:{turn_id}"), cid);
                        store.checkpoints.insert(cid, ckpt.clone());
                        store.by_id.insert(cid, ckpt);
                        let queue = store.conv_order.entry(conv_id).or_default();
                        if !queue.contains(&cid) {
                            queue.push_back(cid);
                        }
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, dir = %table_dir.display(), "Checkpoint directory not readable or does not exist yet");
                }
            }
        }
        store
    }

    /// Creates an in-memory-only checkpoint store (`anonymous_mode = true`).
    #[must_use]
    pub fn new_in_memory_anonymous() -> Self {
        Self::new(None, true)
    }

    /// Returns whether Anonymous mode (`L75.H.7`) is active.
    #[must_use]
    pub const fn is_anonymous_mode(&self) -> bool {
        self.anonymous_mode
    }

    /// Looks up a [`WorkspaceCheckpoint`] by [`CheckpointId`].
    #[must_use]
    pub fn get_checkpoint(&self, checkpoint_id: &CheckpointId) -> Option<&WorkspaceCheckpoint> {
        self.by_id.get(checkpoint_id)
    }

    /// Returns all retained checkpoints for `conv_id` in chronological capture order.
    #[must_use]
    pub fn conversation_checkpoints(&self, conv_id: &str) -> Vec<&WorkspaceCheckpoint> {
        let Some(order) = self.conv_order.get(conv_id) else {
            return Vec::new();
        };
        order.iter().filter_map(|id| self.by_id.get(id)).collect()
    }

    /// Captures a content-addressed [`WorkspaceCheckpoint`] of `workspace_root` for
    /// `(conv_id, turn_node_id)`.
    ///
    /// Enforces [`MAX_CHECKPOINTS_PER_CONVERSATION`] and skips disk persistence when
    /// `anonymous_mode` is `true`.
    ///
    /// # Errors
    /// Returns [`VcsError`] if scanning `workspace_root` or persisting the checkpoint fails.
    pub fn capture_turn_checkpoint(
        &mut self,
        conv_id: &str,
        turn_node_id: &str,
        workspace_root: &Path,
    ) -> Result<CheckpointId, VcsError> {
        verify_non_symlink_workspace_root(workspace_root)?;
        let mut files = BTreeMap::new();
        let mut preserved_untracked_paths = BTreeSet::new();
        let mut preserved_untracked_entries = BTreeMap::new();
        collect_workspace_entries_recursive(
            workspace_root,
            workspace_root,
            &mut files,
            &mut preserved_untracked_paths,
            &mut preserved_untracked_entries,
        )?;

        let checkpoint_id = compute_checkpoint_id(&files);
        let created_at_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());

        let checkpoint = WorkspaceCheckpoint {
            checkpoint_id,
            conversation_id: conv_id.to_owned(),
            turn_node_id: turn_node_id.to_owned(),
            created_at_secs,
            files,
            preserved_untracked_paths,
            preserved_untracked_entries,
        };

        self.insert_checkpoint(checkpoint)?;
        Ok(checkpoint_id)
    }

    /// Inserts a pre-constructed [`WorkspaceCheckpoint`], enforcing [`MAX_CHECKPOINTS_PER_CONVERSATION`].
    ///
    /// # Errors
    /// Returns [`VcsError`] if disk persistence fails in non-anonymous mode.
    pub fn insert_checkpoint(&mut self, checkpoint: WorkspaceCheckpoint) -> Result<(), VcsError> {
        let conv_id = checkpoint.conversation_id.clone();
        let checkpoint_id = checkpoint.checkpoint_id;

        if !self.anonymous_mode
            && let Some(root) = &self.store_root
        {
            let table_dir = root.join(TABLE_WORKSPACE_CHECKPOINTS);
            std::fs::create_dir_all(&table_dir).map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: table_dir.display().to_string(),
                    detail: err.to_string(),
                })
            })?;
            let file_path = table_dir.join(format!("{}.json", checkpoint_id.to_hex()));
            let bytes = serde_json::to_vec(&checkpoint).map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: file_path.display().to_string(),
                    detail: err.to_string(),
                })
            })?;
            jj_tree_sync::write_file_atomic_synced(&file_path, &bytes).map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: file_path.display().to_string(),
                    detail: err.to_string(),
                })
            })?;
        }

        self.by_turn
            .insert(checkpoint.turn_node_id.clone(), checkpoint_id);
        self.by_turn.insert(
            format!("{}:{}", checkpoint.conversation_id, checkpoint.turn_node_id),
            checkpoint_id,
        );
        self.checkpoints.insert(checkpoint_id, checkpoint.clone());
        self.by_id.insert(checkpoint_id, checkpoint);
        let queue = self.conv_order.entry(conv_id).or_default();
        if !queue.contains(&checkpoint_id) {
            queue.push_back(checkpoint_id);
        }
        let mut evicted = Vec::new();
        while queue.len() > MAX_CHECKPOINTS_PER_CONVERSATION {
            if let Some(evicted_id) = queue.pop_front() {
                evicted.push(evicted_id);
            }
        }
        for evicted_id in evicted {
            let still_referenced = self.conv_order.values().any(|q| q.contains(&evicted_id));
            if !still_referenced {
                self.by_id.remove(&evicted_id);
                self.checkpoints.remove(&evicted_id);
                self.by_turn.retain(|_, cp_id| *cp_id != evicted_id);
                if !self.anonymous_mode
                    && let Some(root) = &self.store_root
                {
                    let evicted_path = root
                        .join(TABLE_WORKSPACE_CHECKPOINTS)
                        .join(format!("{}.json", evicted_id.to_hex()));
                    if let Err(e) = std::fs::remove_file(evicted_path) {
                        tracing::trace!(error = %e, "Failed to remove evicted checkpoint file");
                    }
                }
            }
        }
        Ok(())
    }

    /// Restores `workspace_root` to the exact file state captured in `checkpoint_id`, removing
    /// any newly created untracked files and restoring modified/deleted files.
    ///
    /// Returns the sorted list of relative paths affected by the restoration.
    ///
    /// # Errors
    /// Returns [`VcsError`] if `checkpoint_id` is unknown or file I/O fails.
    pub fn restore_checkpoint(
        &self,
        checkpoint_id: &CheckpointId,
        workspace_root: &Path,
    ) -> Result<Vec<String>, VcsError> {
        verify_non_symlink_workspace_root(workspace_root)?;
        let checkpoint =
            self.by_id
                .get(checkpoint_id)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: format!("unknown CheckpointId {}", checkpoint_id.to_hex()),
                })?;

        // Reject symlinks on parent directory components of all tracked checkpoint targets first.
        for rel_path in checkpoint.files.keys() {
            let _checked = resolve_checkpoint_target_checked_parents(workspace_root, rel_path)?;
        }

        // Build IgnoreMatcher strictly from `checkpoint.files` rather than the mutated working tree
        // so `.gitignore` / `.jjignore` poisoning cannot hide untracked backdoor files across rollback.
        let (checkpoint_matcher, _guard) = agent_vcs_core::IgnoreMatcher::from_vfs_file_map(
            &checkpoint.files,
            "",
            &agent_vcs_core::BloatGuard::default(),
        );
        let mut current_tracked_files = BTreeMap::new();
        let mut untracked_to_unlink = BTreeSet::new();
        collect_workspace_for_restore_recursive(
            workspace_root,
            workspace_root,
            &checkpoint_matcher,
            checkpoint,
            &mut current_tracked_files,
            &mut untracked_to_unlink,
        )?;

        let mut affected = Vec::new();

        // Remove untracked regular files and symlinks (without BloatGuard filtering so binary/large files cannot survive)
        for rel_path in &untracked_to_unlink {
            let full_path = resolve_checkpoint_target_checked_parents(workspace_root, rel_path)?;
            match std::fs::symlink_metadata(&full_path) {
                Ok(_) => {
                    std::fs::remove_file(&full_path).map_err(|err| {
                        VcsError::BoxVfsError(flm_box::BoxError::IoError {
                            path: full_path.display().to_string(),
                            detail: err.to_string(),
                        })
                    })?;
                    affected.push(rel_path.clone());
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(VcsError::BoxVfsError(flm_box::BoxError::IoError {
                        path: full_path.display().to_string(),
                        detail: err.to_string(),
                    }));
                }
            }
        }

        // Restore all files from the checkpoint (unlinking any leaf symlink/hardlink first and writing atomically)
        for (rel_path, expected_bytes) in &checkpoint.files {
            let full_path = resolve_checkpoint_target_checked_parents(workspace_root, rel_path)?;
            let leaf_aliased = is_leaf_symlink_or_hardlink(&full_path)?;
            let needs_write = leaf_aliased
                || current_tracked_files
                    .get(rel_path)
                    .is_none_or(|cur_bytes| cur_bytes != expected_bytes);
            if needs_write {
                if let Some(parent) = full_path.parent() {
                    std::fs::create_dir_all(parent).map_err(|err| {
                        VcsError::BoxVfsError(flm_box::BoxError::IoError {
                            path: parent.display().to_string(),
                            detail: err.to_string(),
                        })
                    })?;
                    verify_no_symlink_parent_components(workspace_root, &full_path)?;
                }
                unlink_existing_leaf_entry(&full_path)?;
                jj_tree_sync::write_file_atomic_synced(&full_path, expected_bytes).map_err(
                    |err| {
                        VcsError::BoxVfsError(flm_box::BoxError::IoError {
                            path: full_path.display().to_string(),
                            detail: err.to_string(),
                        })
                    },
                )?;
                affected.push(rel_path.clone());
            }
        }

        restore_preserved_untracked_entries(workspace_root, checkpoint, &mut affected)?;

        affected.sort();
        affected.dedup();
        Ok(affected)
    }
}

fn restore_preserved_untracked_entries(
    workspace_root: &Path,
    checkpoint: &WorkspaceCheckpoint,
    affected: &mut Vec<String>,
) -> Result<(), VcsError> {
    let mut merged: BTreeMap<&str, PreservedUntrackedEntry> = checkpoint
        .preserved_untracked_entries
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    for legacy_rel in &checkpoint.preserved_untracked_paths {
        merged
            .entry(legacy_rel.as_str())
            .or_insert(PreservedUntrackedEntry::RegularFile);
    }

    for (rel_path, expected_entry) in merged {
        let full_path = resolve_checkpoint_target_checked_parents(workspace_root, rel_path)?;
        match expected_entry {
            PreservedUntrackedEntry::RegularFile => match std::fs::symlink_metadata(&full_path) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    unlink_existing_leaf_entry(&full_path)?;
                    affected.push(rel_path.to_owned());
                }
                Ok(_) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(VcsError::BoxVfsError(flm_box::BoxError::IoError {
                        path: full_path.display().to_string(),
                        detail: err.to_string(),
                    }));
                }
            },
            PreservedUntrackedEntry::Symlink { target } => {
                let needs_recreate = match std::fs::symlink_metadata(&full_path) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        let cur_target = std::fs::read_link(&full_path).map_err(|err| {
                            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                                path: full_path.display().to_string(),
                                detail: err.to_string(),
                            })
                        })?;
                        cur_target != target
                    }
                    Ok(_) => true,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
                    Err(err) => {
                        return Err(VcsError::BoxVfsError(flm_box::BoxError::IoError {
                            path: full_path.display().to_string(),
                            detail: err.to_string(),
                        }));
                    }
                };
                if needs_recreate {
                    if let Some(parent) = full_path.parent() {
                        verify_no_symlink_parent_components(workspace_root, &full_path)?;
                        std::fs::create_dir_all(parent).map_err(|err| {
                            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                                path: parent.display().to_string(),
                                detail: err.to_string(),
                            })
                        })?;
                        verify_no_symlink_parent_components(workspace_root, &full_path)?;
                    }
                    unlink_existing_leaf_entry(&full_path)?;
                    create_symlink_entry(&target, &full_path)?;
                    affected.push(rel_path.to_owned());
                }
            }
        }
    }
    Ok(())
}

fn create_symlink_entry(target: &Path, link_path: &Path) -> Result<(), VcsError> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link_path).map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: link_path.display().to_string(),
                detail: err.to_string(),
            })
        })
    }
    #[cfg(windows)]
    {
        let target_is_dir = link_path
            .parent()
            .map_or_else(|| target.to_path_buf(), |p| p.join(target))
            .is_dir();
        let res = if target_is_dir {
            std::os::windows::fs::symlink_dir(target, link_path)
        } else {
            std::os::windows::fs::symlink_file(target, link_path)
        };
        res.map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: link_path.display().to_string(),
                detail: err.to_string(),
            })
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(VcsError::InvalidOperation {
            detail: format!(
                "symbolic links unsupported on this platform ({} -> {})",
                link_path.display(),
                target.display()
            ),
        })
    }
}

fn is_leaf_symlink_or_hardlink(path: &Path) -> Result<bool, VcsError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt as _;
                Ok(meta.file_type().is_symlink() || meta.nlink() > 1)
            }
            #[cfg(not(unix))]
            {
                Ok(meta.file_type().is_symlink())
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: path.display().to_string(),
            detail: err.to_string(),
        })),
    }
}

fn unlink_existing_leaf_entry(full_path: &Path) -> Result<(), VcsError> {
    match std::fs::symlink_metadata(full_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || meta.is_file() {
                std::fs::remove_file(full_path).map_err(|err| {
                    VcsError::BoxVfsError(flm_box::BoxError::IoError {
                        path: full_path.display().to_string(),
                        detail: err.to_string(),
                    })
                })?;
            } else if meta.is_dir() {
                std::fs::remove_dir_all(full_path).map_err(|err| {
                    VcsError::BoxVfsError(flm_box::BoxError::IoError {
                        path: full_path.display().to_string(),
                        detail: err.to_string(),
                    })
                })?;
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: full_path.display().to_string(),
            detail: err.to_string(),
        })),
    }
}

fn verify_no_symlink_parent_components(
    workspace_root: &Path,
    full_path: &Path,
) -> Result<(), VcsError> {
    let rel =
        full_path
            .strip_prefix(workspace_root)
            .map_err(|err| VcsError::SandboxAccessDenied {
                path: full_path.display().to_string(),
                errno_code: crate::sandbox::SANDBOX_ERRNO_EACCES.to_owned(),
                reason: format!("checkpoint path escapes workspace root: {err}"),
            })?;
    let Some(parent_rel) = rel.parent() else {
        return Ok(());
    };
    let mut cur = workspace_root.to_path_buf();
    for comp in parent_rel.components() {
        cur.push(comp);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(VcsError::SandboxAccessDenied {
                    path: cur.display().to_string(),
                    errno_code: crate::sandbox::SANDBOX_ERRNO_EACCES.to_owned(),
                    reason: "checkpoint restore refuses to traverse symlinked parent directories"
                        .to_owned(),
                });
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: cur.display().to_string(),
                    detail: err.to_string(),
                }));
            }
        }
    }
    Ok(())
}

fn resolve_checkpoint_target_checked_parents(
    workspace_root: &Path,
    rel_path: &str,
) -> Result<PathBuf, VcsError> {
    if rel_path.is_empty()
        || rel_path.starts_with('/')
        || rel_path.starts_with('\\')
        || flm_box::vfs::is_windows_drive_prefix(rel_path)
        || rel_path
            .split(['/', '\\'])
            .any(|seg| seg.is_empty() || seg == "." || seg == ".." || seg == ".git" || seg == ".jj")
    {
        return Err(VcsError::SandboxAccessDenied {
            path: rel_path.to_owned(),
            errno_code: crate::sandbox::SANDBOX_ERRNO_EACCES.to_owned(),
            reason: "invalid or unsafe relative path in workspace checkpoint".to_owned(),
        });
    }
    let full_path = workspace_root.join(rel_path);
    verify_no_symlink_parent_components(workspace_root, &full_path)?;
    Ok(full_path)
}

fn compute_checkpoint_id(files: &BTreeMap<String, Vec<u8>>) -> CheckpointId {
    let mut tree_hasher = Sha256::new();
    tree_hasher.update(b"flm_workspace_checkpoint_v1\0");
    for (rel_path, content) in files {
        let mut blob_hasher = Sha256::new();
        blob_hasher.update(content);
        let blob_digest = blob_hasher.finalize();
        tree_hasher.update(rel_path.as_bytes());
        tree_hasher.update(b"\0");
        tree_hasher.update(blob_digest);
    }
    let final_digest = tree_hasher.finalize();
    let mut bytes = [0_u8; 32];
    bytes.copy_from_slice(&final_digest);
    CheckpointId::from_bytes(bytes)
}

fn verify_non_symlink_workspace_root(workspace_root: &Path) -> Result<(), VcsError> {
    let meta = std::fs::symlink_metadata(workspace_root).map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: workspace_root.display().to_string(),
            detail: err.to_string(),
        })
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(VcsError::SandboxAccessDenied {
            path: workspace_root.display().to_string(),
            errno_code: crate::sandbox::SANDBOX_ERRNO_EACCES.to_owned(),
            reason: "checkpoint workspace_root must be a non-symlink directory".to_owned(),
        });
    }
    Ok(())
}

fn is_non_symlink_dir(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => !meta.file_type().is_symlink() && meta.is_dir(),
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "non-symlink dir check skipped");
            false
        }
    }
}

fn read_optional_file_to_string(path: &Path) -> Option<String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => {
            tracing::warn!(
                path = %path.display(),
                "Refusing to read symlink or non-regular optional ignore/allowlist file"
            );
            return None;
        }
        Ok(_) => {}
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "Optional ignore/allowlist file not present");
            return None;
        }
    }
    match std::fs::read_to_string(path) {
        Ok(content) => Some(content),
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "Optional ignore/allowlist file unreadable");
            None
        }
    }
}

fn collect_workspace_for_restore_recursive(
    root: &Path,
    current: &Path,
    matcher: &agent_vcs_core::IgnoreMatcher,
    checkpoint: &WorkspaceCheckpoint,
    current_tracked_files: &mut BTreeMap<String, Vec<u8>>,
    untracked_to_unlink: &mut BTreeSet<String>,
) -> Result<(), VcsError> {
    if !is_non_symlink_dir(current) {
        return Ok(());
    }
    let entries = std::fs::read_dir(current).map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: current.display().to_string(),
            detail: err.to_string(),
        })
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: current.display().to_string(),
                detail: err.to_string(),
            })
        })?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if IGNORED_CHECKPOINT_DIRS.contains(&name_str.as_ref())
            || IGNORED_CHECKPOINT_EXTENSIONS
                .iter()
                .any(|ext| name_str.ends_with(ext))
        {
            continue;
        }
        let path = entry.path();
        let file_type = entry.file_type().map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: path.display().to_string(),
                detail: err.to_string(),
            })
        })?;
        let rel = path
            .strip_prefix(root)
            .map_err(|err| VcsError::InvalidOperation {
                detail: format!("failed stripping root prefix: {err}"),
            })?
            .to_string_lossy()
            .replace('\\', "/");
        if matcher.is_ignored(&rel, file_type.is_dir()) {
            continue;
        }
        let is_preserved = checkpoint.preserved_untracked_entries.contains_key(&rel)
            || checkpoint.preserved_untracked_paths.contains(&rel);
        if file_type.is_symlink() {
            if !checkpoint.files.contains_key(&rel) && !is_preserved {
                let _inserted = untracked_to_unlink.insert(rel);
            }
            continue;
        }
        if file_type.is_dir() {
            collect_workspace_for_restore_recursive(
                root,
                &path,
                matcher,
                checkpoint,
                current_tracked_files,
                untracked_to_unlink,
            )?;
        } else if file_type.is_file() {
            if checkpoint.files.contains_key(&rel) {
                let bytes = std::fs::read(&path).map_err(|err| {
                    VcsError::BoxVfsError(flm_box::BoxError::IoError {
                        path: path.display().to_string(),
                        detail: err.to_string(),
                    })
                })?;
                current_tracked_files.insert(rel, bytes);
            } else if !is_preserved {
                let _inserted = untracked_to_unlink.insert(rel);
            }
        }
    }
    Ok(())
}

struct CaptureFilterCtx<'a> {
    root: &'a Path,
    git_exclude_matcher: Option<&'a agent_vcs_core::IgnoreMatcher>,
    guard: &'a agent_vcs_core::BloatGuard,
    out: &'a mut BTreeMap<String, Vec<u8>>,
    preserved_untracked: &'a mut BTreeSet<String>,
    preserved_untracked_entries: &'a mut BTreeMap<String, PreservedUntrackedEntry>,
}

fn collect_workspace_entries_recursive(
    root: &Path,
    current: &Path,
    out: &mut BTreeMap<String, Vec<u8>>,
    preserved_untracked: &mut BTreeSet<String>,
    preserved_untracked_entries: &mut BTreeMap<String, PreservedUntrackedEntry>,
) -> Result<(), VcsError> {
    let git_exclude_matcher = if is_non_symlink_dir(&root.join(".git"))
        && is_non_symlink_dir(&root.join(".git/info"))
        && let Some(content) = read_optional_file_to_string(&root.join(".git/info/exclude"))
    {
        let mut exclude_m = agent_vcs_core::IgnoreMatcher::new();
        exclude_m.add_ignore_content("", &content);
        Some(exclude_m)
    } else {
        None
    };
    let mut matcher = agent_vcs_core::IgnoreMatcher::new();
    for ignore_file in [".gitignore", ".jjignore"] {
        if let Some(content) = read_optional_file_to_string(&root.join(ignore_file)) {
            matcher.add_ignore_content("", &content);
        }
    }
    let mut guard = agent_vcs_core::BloatGuard::default();
    if let Some(allow_text) =
        read_optional_file_to_string(&root.join(agent_vcs_core::BLOAT_ALLOWLIST_FILENAME))
    {
        guard = guard.with_allowlist_content(&allow_text);
    }
    let mut ctx = CaptureFilterCtx {
        root,
        git_exclude_matcher: git_exclude_matcher.as_ref(),
        guard: &guard,
        out,
        preserved_untracked,
        preserved_untracked_entries,
    };
    collect_workspace_files_filtered(&mut ctx, current, &matcher, false)
}

fn collect_workspace_files_filtered(
    ctx: &mut CaptureFilterCtx<'_>,
    current: &Path,
    parent_matcher: &agent_vcs_core::IgnoreMatcher,
    excluded_by_git_info: bool,
) -> Result<(), VcsError> {
    if !is_non_symlink_dir(current) {
        return Ok(());
    }
    let mut matcher = parent_matcher.clone();
    if !excluded_by_git_info
        && current != ctx.root
        && let Some(rel_dir) = current.strip_prefix(ctx.root).map_or_else(
            |err| {
                tracing::trace!(error = %err, "Failed stripping root prefix for subdir ignore");
                None
            },
            Some,
        )
    {
        let scope = rel_dir.to_string_lossy().replace('\\', "/");
        for ignore_file in [".gitignore", ".jjignore"] {
            if let Some(content) = read_optional_file_to_string(&current.join(ignore_file)) {
                matcher.add_ignore_content(&scope, &content);
            }
        }
    }

    let entries = std::fs::read_dir(current).map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: current.display().to_string(),
            detail: err.to_string(),
        })
    })?;

    for entry_res in entries {
        let entry = entry_res.map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: current.display().to_string(),
                detail: err.to_string(),
            })
        })?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if IGNORED_CHECKPOINT_DIRS.contains(&name_str.as_ref())
            || IGNORED_CHECKPOINT_EXTENSIONS
                .iter()
                .any(|ext| name_str.ends_with(ext))
        {
            continue;
        }
        let path = entry.path();
        let file_type = entry.file_type().map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: path.display().to_string(),
                detail: err.to_string(),
            })
        })?;
        let rel = path
            .strip_prefix(ctx.root)
            .map_err(|err| VcsError::InvalidOperation {
                detail: format!("failed stripping root prefix: {err}"),
            })?
            .to_string_lossy()
            .replace('\\', "/");
        if !excluded_by_git_info && matcher.is_ignored(&rel, file_type.is_dir()) {
            continue;
        }
        let matched_git_exclude = excluded_by_git_info
            || ctx
                .git_exclude_matcher
                .is_some_and(|m| m.is_ignored(&rel, file_type.is_dir()));
        if file_type.is_symlink() {
            let target = std::fs::read_link(&path).map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: path.display().to_string(),
                    detail: err.to_string(),
                })
            })?;
            let _inserted = ctx.preserved_untracked.insert(rel.clone());
            ctx.preserved_untracked_entries
                .insert(rel, PreservedUntrackedEntry::Symlink { target });
            continue;
        }
        if file_type.is_dir() {
            collect_workspace_files_filtered(ctx, &path, &matcher, matched_git_exclude)?;
        } else if file_type.is_file() {
            if matched_git_exclude {
                let _inserted = ctx.preserved_untracked.insert(rel.clone());
                ctx.preserved_untracked_entries
                    .insert(rel, PreservedUntrackedEntry::RegularFile);
                continue;
            }
            let meta = entry.metadata().map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: path.display().to_string(),
                    detail: err.to_string(),
                })
            })?;
            if ctx.guard.classify_file(&rel, meta.len(), &[]).is_some() {
                let _inserted = ctx.preserved_untracked.insert(rel.clone());
                ctx.preserved_untracked_entries
                    .insert(rel, PreservedUntrackedEntry::RegularFile);
                continue;
            }
            let bytes = std::fs::read(&path).map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: path.display().to_string(),
                    detail: err.to_string(),
                })
            })?;
            if ctx.guard.classify_bytes(&rel, &bytes).is_some() {
                let _inserted = ctx.preserved_untracked.insert(rel.clone());
                ctx.preserved_untracked_entries
                    .insert(rel, PreservedUntrackedEntry::RegularFile);
                continue;
            }
            ctx.out.insert(rel, bytes);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_workspace_checkpoint_store_eviction_cleans_checkpoints_and_by_turn()
    -> Result<(), VcsError> {
        let mut store = WorkspaceCheckpointStore::new_in_memory_anonymous();
        let mut first_id = None;
        for idx in 0..=MAX_CHECKPOINTS_PER_CONVERSATION {
            let mut files = BTreeMap::new();
            files.insert("src/lib.rs".to_owned(), format!("v{idx}").into_bytes());
            let ckpt_id = compute_checkpoint_id(&files);
            if idx == 0 {
                first_id = Some(ckpt_id);
            }
            store.insert_checkpoint(WorkspaceCheckpoint {
                checkpoint_id: ckpt_id,
                conversation_id: "conv-evict".to_owned(),
                turn_node_id: format!("turn-{idx}"),
                created_at_secs: u64::try_from(idx).unwrap_or(1),
                files,
                preserved_untracked_paths: BTreeSet::new(),
                preserved_untracked_entries: BTreeMap::new(),
            })?;
        }
        let evicted = first_id.expect("first checkpoint recorded");
        assert!(
            !store.checkpoints.contains_key(&evicted),
            "Evicted checkpoint must be removed from store.checkpoints"
        );
        assert!(
            !store.by_turn.contains_key("turn-0"),
            "Evicted checkpoint turn key must be removed from store.by_turn"
        );
        assert!(
            !store.by_turn.contains_key("conv-evict:turn-0"),
            "Evicted checkpoint scoped turn key must be removed from store.by_turn"
        );
        assert_eq!(store.checkpoints.len(), MAX_CHECKPOINTS_PER_CONVERSATION);
        Ok(())
    }
}

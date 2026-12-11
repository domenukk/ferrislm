use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

use flm_config::SessionExecutionMode;
use flm_vcs::{BloatGuard, IgnoreMatcher, MAGIC_PROBE_LEN, write_file_atomic_synced};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    hex,
    types::{BranchId, TurnId},
};

/// Sub-directory of the store holding content-addressed file blobs.
const BLOBS_DIR_NAME: &str = "blobs";

/// Sub-directory of the store holding serialised checkpoint manifests.
const CHECKPOINTS_DIR_NAME: &str = "checkpoints";

/// File-name suffix of a serialised checkpoint manifest.
const CHECKPOINT_FILE_SUFFIX: &str = ".json";

/// File extension (without the separating dot) of a serialised checkpoint manifest.
const CHECKPOINT_FILE_EXTENSION: &str = "json";

/// Size of the streaming buffer used when hashing workspace files.
const HASH_BUFFER_BYTES: usize = 8192;

/// Default maximum retained snapshots per checkpoint manager.
const DEFAULT_MAX_SNAPSHOTS: usize = 50;

/// Default maximum physical byte budget (5 GiB) for deduplicated checkpoint blobs.
const DEFAULT_MAX_PHYSICAL_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// All possible errors when managing workspace checkpoints.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointError {
    /// Anonymous mode prohibits creating or managing checkpoints on disk.
    #[error("Anonymous mode prohibits workspace checkpoints")]
    AnonymousModeProhibited,
    /// Standard I/O error occurred.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// A required checkpoint was not found.
    #[error("Missing checkpoint for turn {0}")]
    NotFound(TurnId),
    /// Given path was invalid.
    #[error("Invalid path")]
    InvalidPath,
    /// A buffered read reported more bytes than the hashing buffer can hold.
    #[error("Read reported {reported} bytes for a {capacity}-byte hash buffer")]
    ShortHashBuffer {
        /// Number of bytes the reader claimed to have produced.
        reported: usize,
        /// Capacity of the hashing buffer.
        capacity: usize,
    },
    /// Serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// A snapshot of a file entry within a checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntrySnapshot {
    /// File size in bytes.
    pub size_bytes: u64,
    /// Content-addressed SHA-256 hex digest in the checkpoint blob store.
    pub content_hash: String,
}

/// A complete checkpoint of the workspace tree at a turn boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceCheckpoint {
    /// The `TurnId` this checkpoint belongs to.
    pub turn_id: TurnId,
    /// The `BranchId` this checkpoint belongs to.
    pub branch_id: BranchId,
    /// Timestamp of when the checkpoint was created.
    pub timestamp_ms: i64,
    /// A hash representing the tree of files.
    pub root_hash: String,
    /// Files present in the workspace, keyed by their relative path.
    pub files: BTreeMap<String, FileEntrySnapshot>,
}

/// Storage statistics for the checkpoint store.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CheckpointStorageStats {
    /// Logical bytes (sum of the uncompressed size of all files).
    pub logical_bytes: u64,
    /// Physical bytes occupied on disk (due to deduplication).
    pub physical_bytes: u64,
    /// Number of distinct snapshots (checkpoints).
    pub snapshot_count: usize,
}

/// Retention policy for the checkpoint store limit pruning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetentionPolicy {
    /// Maximum number of snapshots to retain.
    pub max_snapshots: usize,
    /// Maximum physical bytes to use for the deduplicated files (e.g. 5GB).
    pub max_physical_bytes: u64,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            max_snapshots: DEFAULT_MAX_SNAPSHOTS,
            max_physical_bytes: DEFAULT_MAX_PHYSICAL_BYTES,
        }
    }
}

/// Defines how a rewind operation applies to the current workspace state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RewindMode {
    /// Fork a new conversation branch from the target turn without altering workspace files.
    ContinueOnly,
    /// Restore files to target turn's checkpoint and fork a new conversation branch.
    RestoreAndContinue,
    /// Restore files to target turn's checkpoint without forking conversation state.
    RestoreOnly,
}

/// A kind of irreversible side effect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SideEffectKind {
    /// A shell command executed during the turn.
    ShellExecution {
        /// The raw shell command executed.
        command: String,
    },
    /// A network mutation (e.g. POST request).
    NetworkMutation {
        /// The URL accessed.
        url: String,
        /// The HTTP method used.
        method: String,
    },
    /// An external MCP tool call mutation.
    ExternalMcpCall {
        /// The external server accessed.
        server: String,
        /// The tool that was invoked.
        tool: String,
    },
}

/// Records a side effect that cannot be automatically undone by restoring files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideEffectRecord {
    /// The turn during which this side effect occurred.
    pub turn_id: TurnId,
    /// The tool that triggered the side effect.
    pub tool_name: String,
    /// The kind of side effect.
    pub kind: SideEffectKind,
    /// A human-readable description of the side effect.
    pub description: String,
}

/// Preview of a file delta during rewind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FileDeltaPreview {
    /// A file will be added during restore.
    Added {
        /// The path of the file to add.
        path: String,
        /// The size to add.
        size_bytes: u64,
    },
    /// A file will be modified during restore.
    Modified {
        /// The path of the file to modify.
        path: String,
        /// Previous file size.
        old_size_bytes: u64,
        /// New file size.
        new_size_bytes: u64,
    },
    /// A file will be deleted during restore.
    Deleted {
        /// The path of the file to delete.
        path: String,
        /// Size of the deleted file.
        old_size_bytes: u64,
    },
}

/// A computed plan of steps to execute when rewinding to a past state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewindPlan {
    /// Files that will be modified, created or deleted.
    pub files_to_restore: Vec<FileDeltaPreview>,
    /// List of irreversible actions performed outside of the file system.
    pub irreversible_side_effects: Vec<SideEffectRecord>,
}

/// Manager for conversational time travel and workspace checkpoints.
#[derive(Debug)]
pub struct WorkspaceCheckpointManager {
    store_dir: PathBuf,
    retention: RetentionPolicy,
}

impl WorkspaceCheckpointManager {
    /// Creates a new workspace checkpoint manager, ensuring storage dirs exist.
    ///
    /// # Errors
    /// Returns [`CheckpointError::Io`] if the blob or manifest sub-directories of `store_dir`
    /// cannot be created.
    pub fn new(store_dir: PathBuf, retention: RetentionPolicy) -> Result<Self, CheckpointError> {
        fs::create_dir_all(store_dir.join(BLOBS_DIR_NAME))?;
        fs::create_dir_all(store_dir.join(CHECKPOINTS_DIR_NAME))?;
        Ok(Self {
            store_dir,
            retention,
        })
    }

    /// Path of the serialised manifest of `turn_id` inside the store.
    fn checkpoint_path(&self, turn_id: &TurnId) -> PathBuf {
        let id = turn_id.as_str();
        let mut file_name = String::with_capacity(id.len() + CHECKPOINT_FILE_SUFFIX.len());
        file_name.push_str(id);
        file_name.push_str(CHECKPOINT_FILE_SUFFIX);
        self.store_dir.join(CHECKPOINTS_DIR_NAME).join(file_name)
    }

    /// Creates a checkpoint of the current workspace, filtering out `.git`/`.jj`,
    /// `.gitignore`/`.jjignore` matches, and binary/oversized files via [`BloatGuard`].
    ///
    /// # Errors
    /// Returns [`CheckpointError::AnonymousModeProhibited`] when `mode` is
    /// [`SessionExecutionMode::Anonymous`], [`CheckpointError::Io`] on filesystem errors,
    /// and [`CheckpointError::Json`] if the manifest cannot be serialised.
    pub fn create_checkpoint(
        &self,
        mode: SessionExecutionMode,
        turn_id: &TurnId,
        branch_id: BranchId,
        workspace_dir: &Path,
    ) -> Result<WorkspaceCheckpoint, CheckpointError> {
        if mode == SessionExecutionMode::Anonymous {
            return Err(CheckpointError::AnonymousModeProhibited);
        }

        let blobs_dir = self.store_dir.join(BLOBS_DIR_NAME);
        let candidate_paths = collect_unignored_workspace_files(workspace_dir);
        let mut files = BTreeMap::new();
        for (rel_str, full_path) in candidate_paths {
            let (hash, size) = Self::hash_and_store_file(&full_path, &blobs_dir)?;
            files.insert(
                rel_str,
                FileEntrySnapshot {
                    size_bytes: size,
                    content_hash: hash,
                },
            );
        }

        let mut overall_hasher = Sha256::new();
        for (rel, meta) in &files {
            overall_hasher.update(rel.as_bytes());
            overall_hasher.update(meta.content_hash.as_bytes());
        }
        let root_hash = hex::encode_lower(overall_hasher.finalize().as_slice());

        let chk = WorkspaceCheckpoint {
            turn_id: turn_id.clone(),
            branch_id,
            timestamp_ms: crate::types::current_timestamp_millis_i64(),
            root_hash,
            files,
        };

        let chk_path = self.checkpoint_path(turn_id);
        let json = serde_json::to_string_pretty(&chk)?;
        write_file_atomic_synced(&chk_path, json.as_bytes())
            .map_err(|e| io::Error::other(e.to_string()))?;

        self.apply_retention()?;
        Ok(chk)
    }

    /// Streams `path` through SHA-256, returning its lower-case hex digest and byte length.
    fn hash_file(path: &Path) -> Result<(String, u64), CheckpointError> {
        let mut f = fs::File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; HASH_BUFFER_BYTES];
        let mut size = 0;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            let chunk = buf.get(..n).ok_or(CheckpointError::ShortHashBuffer {
                reported: n,
                capacity: HASH_BUFFER_BYTES,
            })?;
            hasher.update(chunk);
            size += n as u64;
        }
        Ok((hex::encode_lower(hasher.finalize().as_slice()), size))
    }

    /// Hashes `path` and materialises it in the content-addressed blob store if absent.
    fn hash_and_store_file(
        path: &Path,
        blobs_dir: &Path,
    ) -> Result<(String, u64), CheckpointError> {
        let (hash, size) = Self::hash_file(path)?;
        let blob_path = blobs_dir.join(&hash);
        if !blob_path.exists() {
            fs::copy(path, &blob_path)?;
        }
        Ok((hash, size))
    }

    fn list_checkpoints(&self) -> Result<Vec<WorkspaceCheckpoint>, CheckpointError> {
        let mut chks = Vec::new();
        let checkpoints_dir = self.store_dir.join(CHECKPOINTS_DIR_NAME);
        if !checkpoints_dir.exists() {
            return Ok(chks);
        }
        for entry_res in fs::read_dir(checkpoints_dir)? {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(err) => {
                    tracing::debug!(?err, "Skipping unreadable checkpoint dir entry");
                    continue;
                }
            };
            if entry
                .path()
                .extension()
                .is_some_and(|s| s == CHECKPOINT_FILE_EXTENSION)
            {
                match fs::read_to_string(entry.path()) {
                    Ok(content) => match serde_json::from_str::<WorkspaceCheckpoint>(&content) {
                        Ok(chk) => chks.push(chk),
                        Err(err) => {
                            tracing::debug!(?err, "JSON error deserializing checkpoint");
                        }
                    },
                    Err(err) => {
                        tracing::debug!(?err, "I/O error reading checkpoint");
                    }
                }
            }
        }
        chks.sort_by_key(|c| c.timestamp_ms);
        Ok(chks)
    }

    /// Evaluates current disk usage to compute logical and physical space.
    ///
    /// # Errors
    /// Returns [`CheckpointError::Io`] if the checkpoint directory cannot be listed.
    pub fn stats(&self) -> Result<CheckpointStorageStats, CheckpointError> {
        let chks = self.list_checkpoints()?;
        let mut stats = CheckpointStorageStats {
            snapshot_count: chks.len(),
            logical_bytes: 0,
            physical_bytes: 0,
        };
        let mut unique_blobs = HashSet::new();
        for chk in chks {
            for v in chk.files.values() {
                stats.logical_bytes += v.size_bytes;
                if unique_blobs.insert(v.content_hash.clone()) {
                    stats.physical_bytes += v.size_bytes;
                }
            }
        }
        Ok(stats)
    }

    fn apply_retention(&self) -> Result<(), CheckpointError> {
        let mut chks = self.list_checkpoints()?;

        while chks.len() > self.retention.max_snapshots {
            let old = chks.remove(0);
            let p = self.checkpoint_path(&old.turn_id);
            if let Err(e) = fs::remove_file(p) {
                tracing::debug!(?e, "remove_file ignored");
            }
        }

        let active_blobs = self.prune_checkpoints_by_byte_budget(chks);
        self.prune_unreferenced_blobs(&active_blobs);
        Ok(())
    }

    fn prune_checkpoints_by_byte_budget(&self, chks: Vec<WorkspaceCheckpoint>) -> HashSet<String> {
        let mut kept = Vec::new();
        let mut active_blobs = HashSet::new();
        let mut physical_size = 0u64;

        for chk in chks.into_iter().rev() {
            let mut chk_size = 0;
            let mut new_blobs = Vec::new();
            for meta in chk.files.values() {
                if !active_blobs.contains(&meta.content_hash) {
                    chk_size += meta.size_bytes;
                    new_blobs.push(meta.content_hash.clone());
                }
            }
            if !kept.is_empty() && physical_size + chk_size > self.retention.max_physical_bytes {
                let p = self.checkpoint_path(&chk.turn_id);
                if let Err(e) = fs::remove_file(p) {
                    tracing::debug!(?e, "remove_file ignored");
                }
                continue;
            }
            for b in new_blobs {
                active_blobs.insert(b);
            }
            physical_size += chk_size;
            kept.push(chk);
        }
        active_blobs
    }

    fn prune_unreferenced_blobs(&self, active_blobs: &HashSet<String>) {
        let blobs_dir = self.store_dir.join(BLOBS_DIR_NAME);
        let entries = match fs::read_dir(&blobs_dir) {
            Ok(entries) => entries,
            Err(err) => {
                tracing::debug!(?err, "I/O error reading blobs_dir");
                return;
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(err) => {
                    tracing::debug!(?err, "Failed reading blob dir entry");
                    continue;
                }
            };
            if let Some(name) = entry.file_name().to_str()
                && !active_blobs.contains(name)
                && let Err(e) = fs::remove_file(entry.path())
            {
                tracing::debug!(?e, "remove_file ignored");
            }
        }
    }

    /// Gets a checkpoint matching a turn by ID.
    ///
    /// # Errors
    /// Returns [`CheckpointError::Io`] if the stored manifest exists but cannot be read, and
    /// [`CheckpointError::Json`] if its contents are not a valid [`WorkspaceCheckpoint`].
    pub fn get_checkpoint(
        &self,
        turn_id: &TurnId,
    ) -> Result<Option<WorkspaceCheckpoint>, CheckpointError> {
        let path = self.checkpoint_path(turn_id);
        if !path.exists() {
            return Ok(None);
        }
        let content = fs::read_to_string(path)?;
        let chk = serde_json::from_str(&content)?;
        Ok(Some(chk))
    }

    /// Returns a pre-computed plan for rewinding a workspace.
    ///
    /// # Errors
    /// Returns [`CheckpointError::NotFound`] if no checkpoint is stored for `target_turn_id`,
    /// [`CheckpointError::Io`] if the stored manifest cannot be read, and
    /// [`CheckpointError::Json`] if it cannot be deserialised.
    pub fn plan_rewind(
        &self,
        target_turn_id: &TurnId,
        mode: RewindMode,
        side_effects_in_range: Vec<SideEffectRecord>,
        current_workspace_dir: &Path,
    ) -> Result<RewindPlan, CheckpointError> {
        if mode == RewindMode::ContinueOnly {
            return Ok(RewindPlan {
                files_to_restore: Vec::new(),
                irreversible_side_effects: side_effects_in_range,
            });
        }

        let target_chk = self
            .get_checkpoint(target_turn_id)?
            .ok_or_else(|| CheckpointError::NotFound(target_turn_id.clone()))?;

        let mut current_files = BTreeMap::new();
        for (rel_str, full_path) in collect_unignored_workspace_files(current_workspace_dir) {
            match Self::hash_file(&full_path) {
                Ok(hashed) => {
                    current_files.insert(rel_str, hashed);
                }
                Err(err) => {
                    tracing::debug!(?err, "skipping unreadable file during plan_rewind");
                }
            }
        }

        let mut files_to_restore = Vec::new();
        for (rel, target_meta) in &target_chk.files {
            if let Some((curr_hash, curr_size)) = current_files.get(rel) {
                if curr_hash != &target_meta.content_hash {
                    files_to_restore.push(FileDeltaPreview::Modified {
                        path: rel.clone(),
                        old_size_bytes: *curr_size,
                        new_size_bytes: target_meta.size_bytes,
                    });
                }
            } else {
                files_to_restore.push(FileDeltaPreview::Added {
                    path: rel.clone(),
                    size_bytes: target_meta.size_bytes,
                });
            }
        }

        for (rel, (_curr_hash, curr_size)) in &current_files {
            if !target_chk.files.contains_key(rel) {
                files_to_restore.push(FileDeltaPreview::Deleted {
                    path: rel.clone(),
                    old_size_bytes: *curr_size,
                });
            }
        }

        Ok(RewindPlan {
            files_to_restore,
            irreversible_side_effects: side_effects_in_range,
        })
    }

    /// Mutates the given workspace dir atomically based on a `RewindPlan`.
    ///
    /// Copies restored blobs (never hard-linking directly onto the immutable blob store) so
    /// subsequent in-place workspace edits cannot corrupt historical checkpoint blobs.
    ///
    /// # Errors
    /// Returns [`CheckpointError::NotFound`] if no checkpoint is stored for `target_turn_id`,
    /// [`CheckpointError::InvalidPath`] if a manifest path, `content_hash`, or symlink target is invalid,
    /// [`CheckpointError::Json`] if that checkpoint manifest cannot be deserialised, and
    /// [`CheckpointError::Io`] if a destination directory cannot be created or a blob cannot be copied.
    pub fn apply_rewind(
        &self,
        plan: &RewindPlan,
        target_turn_id: TurnId,
        target_workspace_dir: &Path,
    ) -> Result<(), CheckpointError> {
        let target_chk = self
            .get_checkpoint(&target_turn_id)?
            .ok_or(CheckpointError::NotFound(target_turn_id))?;

        for (manifest_path, meta) in &target_chk.files {
            if !is_valid_manifest_rel_path(manifest_path)
                || !is_valid_content_hash(&meta.content_hash)
            {
                return Err(CheckpointError::InvalidPath);
            }
        }

        let blobs_dir = self.store_dir.join(BLOBS_DIR_NAME);

        for delta in &plan.files_to_restore {
            match delta {
                FileDeltaPreview::Added { path, .. } | FileDeltaPreview::Modified { path, .. } => {
                    let dest_path = resolve_safe_workspace_dest(target_workspace_dir, path)?;
                    let Some(meta) = target_chk.files.get(path) else {
                        return Err(CheckpointError::InvalidPath);
                    };
                    if !is_valid_content_hash(&meta.content_hash) {
                        return Err(CheckpointError::InvalidPath);
                    }
                    let blob_path = blobs_dir.join(&meta.content_hash);
                    if let Some(parent) = dest_path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    let copied_bytes = fs::copy(&blob_path, &dest_path)?;
                    tracing::trace!(copied_bytes, path = %dest_path.display(), "restored checkpoint file blob");
                }
                FileDeltaPreview::Deleted { path, .. } => {
                    let dest_path = resolve_safe_workspace_dest(target_workspace_dir, path)?;
                    if let Err(e) = fs::remove_file(dest_path) {
                        tracing::debug!(?e, "remove_file ignored");
                    }
                }
            }
        }

        Ok(())
    }
}

fn is_valid_manifest_rel_path(path: &str) -> bool {
    if path.is_empty() || path.contains('\\') {
        return false;
    }
    let p = Path::new(path);
    if !p.is_relative() {
        return false;
    }
    let mut has_component = false;
    for comp in p.components() {
        if !matches!(comp, std::path::Component::Normal(_)) {
            return false;
        }
        has_component = true;
    }
    has_component
}

fn is_valid_content_hash(hash: &str) -> bool {
    !hash.is_empty() && hash.bytes().all(|b| b.is_ascii_hexdigit())
}

fn resolve_safe_workspace_dest(
    target_workspace_dir: &Path,
    rel_path: &str,
) -> Result<PathBuf, CheckpointError> {
    if !is_valid_manifest_rel_path(rel_path) {
        return Err(CheckpointError::InvalidPath);
    }
    let mut current = target_workspace_dir.to_path_buf();
    for comp in Path::new(rel_path).components() {
        let std::path::Component::Normal(segment) = comp else {
            return Err(CheckpointError::InvalidPath);
        };
        current.push(segment);
        match fs::symlink_metadata(&current) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(CheckpointError::InvalidPath);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(CheckpointError::Io(err)),
        }
    }
    Ok(current)
}

fn read_optional_file(path: &Path) -> Option<String> {
    match fs::read_to_string(path) {
        Ok(content) => Some(content),
        Err(err) => {
            tracing::trace!(?err, "Optional ignore/allowlist file not present");
            None
        }
    }
}

fn collect_unignored_workspace_files(workspace_dir: &Path) -> BTreeMap<String, PathBuf> {
    let mut matcher = IgnoreMatcher::new();
    for root_excl in matcher.root_exclude_paths().to_vec() {
        if let Some(content) = read_optional_file(&workspace_dir.join(root_excl)) {
            matcher.add_ignore_content("", &content);
        }
    }
    for ignore_name in matcher.scoped_ignore_filenames().to_vec() {
        if let Some(content) = read_optional_file(&workspace_dir.join(ignore_name)) {
            matcher.add_ignore_content("", &content);
        }
    }
    let mut guard = BloatGuard::default();
    let allow_file = workspace_dir.join(&guard.allowlist_filename);
    if let Some(allow_text) = read_optional_file(&allow_file) {
        guard = guard.with_allowlist_content(&allow_text);
    }

    let mut results = BTreeMap::new();
    walk_unignored_dir_recursive(workspace_dir, workspace_dir, &matcher, &guard, &mut results);
    results
}

fn walk_unignored_dir_recursive(
    root: &Path,
    current: &Path,
    parent_matcher: &IgnoreMatcher,
    guard: &BloatGuard,
    out: &mut BTreeMap<String, PathBuf>,
) {
    let mut matcher = parent_matcher.clone();
    if current != root
        && let Some(rel_dir) = current.strip_prefix(root).map_or_else(
            |err| {
                tracing::trace!(?err, "Failed stripping root prefix");
                None
            },
            Some,
        )
    {
        let scope = rel_dir.to_string_lossy().replace('\\', "/");
        for ignore_name in matcher.scoped_ignore_filenames().to_vec() {
            if let Some(content) = read_optional_file(&current.join(ignore_name)) {
                matcher.add_ignore_content(&scope, &content);
            }
        }
    }

    let entries = match fs::read_dir(current) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::debug!(?err, "Skipping unreadable directory during checkpoint scan");
            return;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(err) => {
                tracing::debug!(?err, "Skipping unreadable entry during checkpoint scan");
                continue;
            }
        };
        let Ok(ty) = entry.file_type() else {
            continue;
        };
        if ty.is_symlink() {
            continue;
        }
        let path = entry.path();
        let Ok(rel_path) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel_path.to_string_lossy().replace('\\', "/");
        if matcher.is_ignored(&rel_str, ty.is_dir()) {
            continue;
        }
        if ty.is_dir() {
            walk_unignored_dir_recursive(root, &path, &matcher, guard, out);
        } else if ty.is_file() && !is_os_file_bloat(&path, &rel_str, guard) {
            out.insert(rel_str, path);
        }
    }
}

fn is_os_file_bloat(path: &Path, rel_str: &str, guard: &BloatGuard) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    let size = meta.len();
    let mut header = [0u8; MAGIC_PROBE_LEN];
    let probe_len = match fs::File::open(path) {
        Ok(mut f) => match f.read(&mut header) {
            Ok(n) => n,
            Err(err) => {
                tracing::trace!(?err, "Failed reading header for bloat check");
                0
            }
        },
        Err(err) => {
            tracing::trace!(?err, "Failed opening file for bloat check");
            0
        }
    };
    let slice = header.get(..probe_len).unwrap_or(&[]);
    guard.classify_file(rel_str, size, slice).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_apply_rewind_rejects_traversal_bad_hash_and_symlinks() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let store_dir = tmp.path().join("store");
        let ws_dir = tmp.path().join("ws");
        let outside_dir = tmp.path().join("outside");
        fs::create_dir_all(&ws_dir).expect("ws_dir");
        fs::create_dir_all(&outside_dir).expect("outside_dir");

        let manager =
            WorkspaceCheckpointManager::new(store_dir.clone(), RetentionPolicy::default())
                .expect("manager");

        fs::write(ws_dir.join("safe.txt"), b"safe content").expect("write safe");
        let turn_id = TurnId::new("t_sec");
        let branch_id = BranchId::new("main");
        let chk = manager
            .create_checkpoint(SessionExecutionMode::Standard, &turn_id, branch_id, &ws_dir)
            .expect("create_checkpoint");

        // 1. Reject path traversal in RewindPlan
        let traversal_plan = RewindPlan {
            files_to_restore: vec![FileDeltaPreview::Added {
                path: "../outside/pwn.txt".to_owned(),
                size_bytes: 12,
            }],
            irreversible_side_effects: Vec::new(),
        };
        assert!(matches!(
            manager.apply_rewind(&traversal_plan, turn_id.clone(), &ws_dir),
            Err(CheckpointError::InvalidPath)
        ));
        assert!(!outside_dir.join("pwn.txt").exists());

        // 2. Reject symlink in workspace pointing outside target_workspace_dir
        #[cfg(unix)]
        {
            let valid_hash = chk
                .files
                .get("safe.txt")
                .expect("safe.txt")
                .content_hash
                .clone();
            let outside_victim = outside_dir.join("victim.txt");
            fs::write(&outside_victim, b"original").expect("write victim");
            std::os::unix::fs::symlink(
                &outside_victim,
                ws_dir.join("safe.txt").with_file_name("link.txt"),
            )
            .expect("symlink");
            let mut link_chk = chk.clone();
            link_chk.files.insert(
                "link.txt".to_owned(),
                FileEntrySnapshot {
                    size_bytes: 12,
                    content_hash: valid_hash,
                },
            );
            let chk_path = store_dir.join(CHECKPOINTS_DIR_NAME).join("t_sec.json");
            fs::write(&chk_path, serde_json::to_vec(&link_chk).expect("json")).expect("write chk");

            let symlink_plan = RewindPlan {
                files_to_restore: vec![FileDeltaPreview::Modified {
                    path: "link.txt".to_owned(),
                    old_size_bytes: 8,
                    new_size_bytes: 12,
                }],
                irreversible_side_effects: Vec::new(),
            };
            assert!(matches!(
                manager.apply_rewind(&symlink_plan, turn_id.clone(), &ws_dir),
                Err(CheckpointError::InvalidPath)
            ));
            assert_eq!(fs::read(&outside_victim).expect("read victim"), b"original");
        }

        // 3. Reject non-hex or traversal content_hash in checkpoint manifest
        let mut bad_hash_chk = chk;
        bad_hash_chk.files.insert(
            "safe.txt".to_owned(),
            FileEntrySnapshot {
                size_bytes: 12,
                content_hash: "../outside/victim.txt".to_owned(),
            },
        );
        let chk_path = store_dir.join(CHECKPOINTS_DIR_NAME).join("t_sec.json");
        fs::write(&chk_path, serde_json::to_vec(&bad_hash_chk).expect("json")).expect("write chk");
        let normal_plan = RewindPlan {
            files_to_restore: vec![FileDeltaPreview::Modified {
                path: "safe.txt".to_owned(),
                old_size_bytes: 12,
                new_size_bytes: 12,
            }],
            irreversible_side_effects: Vec::new(),
        };
        assert!(matches!(
            manager.apply_rewind(&normal_plan, turn_id, &ws_dir),
            Err(CheckpointError::InvalidPath)
        ));
    }
}

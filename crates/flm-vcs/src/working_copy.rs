//! In-process Jujutsu (`jj-lib` architecture) working copy and Merkle tree snapshotting
//! with hierarchical `.gitignore` / `.jjignore` filtering and [`BloatGuard`] binary/size protection.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock},
};

use agent_vcs_core::{BloatGuard, BloatReason, IgnoreMatcher, compute_sha256_hex};
use flm_box::{BoxVfs, VfsSnapshotEntry};
use serde::{Deserialize, Serialize};

use crate::{engine::VcsError, provenance::compute_tree_digest};

/// Reference-counted immutable byte buffer shared across [`MerkleTreeSnapshot`]s,
/// `HostSnapshotCache`, and in-memory [`crate::CommitNode`] histories without copying file bytes.
pub type SharedFileBytes = Arc<[u8]>;

const MAX_MEMOIZED_WORKSPACES: usize = 32;
const MAX_MEMOIZED_BLOAT_ENTRIES: usize = 32_768;

#[derive(Debug, Clone)]
struct WorkspaceSnapshotMemo {
    guard_config: BloatGuard,
    bloat_by_rel_and_sha: BTreeMap<(String, String), Option<BloatReason>>,
    last_manifest: BTreeMap<String, String>,
    last_snapshot: MerkleTreeSnapshot,
    last_excluded: Vec<(String, BloatReason)>,
}

fn snapshot_memo_table() -> &'static Mutex<BTreeMap<String, WorkspaceSnapshotMemo>> {
    static TABLE: OnceLock<Mutex<BTreeMap<String, WorkspaceSnapshotMemo>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Immutable copy-on-write Merkle tree snapshot of all tracked files under `workspace_root`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleTreeSnapshot {
    /// SHA-256 content digest over all sorted `(path, content_bytes)` entries.
    pub tree_digest: String,
    /// Canonical workspace path -> zero-copy reference-counted file contents (hydrated in memory; omitted on disk when content-addressed in `.jj/repo/store`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub files: BTreeMap<String, SharedFileBytes>,
}

impl MerkleTreeSnapshot {
    /// Returns `true` if any file in this snapshot contains unresolved `jj` conflict markers.
    #[must_use]
    pub fn has_conflict(&self) -> bool {
        self.files.values().any(|bytes| {
            let text = String::from_utf8_lossy(bytes);
            text.contains("<<<<<<< Conflict") && text.contains(">>>>>>> Conflict")
        })
    }
}

/// Locked working-copy handle providing atomic working-copy snapshotting (`LockedWorkingCopy::snapshot`).
#[derive(Debug)]
pub struct LockedWorkingCopy<'a> {
    vfs: &'a dyn BoxVfs,
    workspace_root: &'a str,
    bloat_guard: BloatGuard,
}

impl<'a> LockedWorkingCopy<'a> {
    /// Creates a new `LockedWorkingCopy` bound to `vfs` and `workspace_root` with default [`BloatGuard`].
    #[must_use]
    pub fn new(vfs: &'a dyn BoxVfs, workspace_root: &'a str) -> Self {
        Self {
            vfs,
            workspace_root,
            bloat_guard: BloatGuard::default(),
        }
    }

    /// Overrides the [`BloatGuard`] policy used when snapshotting this working copy.
    #[must_use]
    pub fn with_bloat_guard(mut self, bloat_guard: BloatGuard) -> Self {
        self.bloat_guard = bloat_guard;
        self
    }

    /// Scans `workspace_root` on disk / `BoxVfs`, capturing every unignored, non-bloat file
    /// created, modified, or deleted into an immutable [`MerkleTreeSnapshot`].
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::BoxVfsError`] if scanning the underlying VFS fails.
    pub fn snapshot(&self) -> Result<MerkleTreeSnapshot, VcsError> {
        let (snapshot, _excluded) = self.snapshot_with_bloat_report()?;
        Ok(snapshot)
    }

    /// Scans `workspace_root` and returns both the [`MerkleTreeSnapshot`] and any files
    /// excluded by [`BloatGuard`] (oversized or binary/archive magic signatures).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::BoxVfsError`] if scanning the underlying VFS fails.
    pub fn snapshot_with_bloat_report(
        &self,
    ) -> Result<(MerkleTreeSnapshot, Vec<(String, BloatReason)>), VcsError> {
        let all_entries = self.vfs.snapshot_entries()?;
        let clean_root = self.workspace_root.trim_end_matches('/');
        let root_prefix = if clean_root.is_empty() {
            "/".to_owned()
        } else {
            format!("{clean_root}/")
        };

        let (matcher, effective_guard) =
            build_ignore_and_bloat_from_entries(&all_entries, &root_prefix, &self.bloat_guard);

        let mut memo_guard = match snapshot_memo_table().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if memo_guard.len() >= MAX_MEMOIZED_WORKSPACES
            && !memo_guard.contains_key(self.workspace_root)
        {
            memo_guard.clear();
        }
        let ws_memo = memo_guard
            .entry(self.workspace_root.to_owned())
            .or_insert_with(|| WorkspaceSnapshotMemo {
                guard_config: effective_guard.clone(),
                bloat_by_rel_and_sha: BTreeMap::new(),
                last_manifest: BTreeMap::new(),
                last_snapshot: MerkleTreeSnapshot {
                    tree_digest: compute_tree_digest::<SharedFileBytes>(&BTreeMap::new()),
                    files: BTreeMap::new(),
                },
                last_excluded: Vec::new(),
            });
        if ws_memo.guard_config != effective_guard
            || ws_memo.bloat_by_rel_and_sha.len() >= MAX_MEMOIZED_BLOAT_ENTRIES
        {
            ws_memo.guard_config = effective_guard.clone();
            ws_memo.bloat_by_rel_and_sha.clear();
            ws_memo.last_manifest.clear();
        }

        let mut manifest = BTreeMap::new();
        let mut kept_entries: Vec<(String, SharedFileBytes)> = Vec::new();
        let mut excluded_bloat = Vec::new();

        for (path, entry) in all_entries {
            let Some(rel_path) =
                extract_workspace_rel_path(&path, self.workspace_root, &root_prefix)
            else {
                continue;
            };
            if matcher.is_ignored(rel_path, false) {
                continue;
            }
            let sha256 = entry
                .cached_sha256
                .unwrap_or_else(|| compute_sha256_hex(&entry.bytes));
            let cache_key = (rel_path.to_owned(), sha256.clone());
            let bloat_verdict = if let Some(cached) = ws_memo.bloat_by_rel_and_sha.get(&cache_key) {
                *cached
            } else {
                let classified = effective_guard.classify_bytes(rel_path, &entry.bytes);
                let _prev = ws_memo.bloat_by_rel_and_sha.insert(cache_key, classified);
                classified
            };

            if let Some(reason) = bloat_verdict {
                tracing::debug!(
                    path = %path,
                    ?reason,
                    "BloatGuard excluded file from workspace VCS snapshot"
                );
                excluded_bloat.push((rel_path.to_owned(), reason));
                continue;
            }
            let _prev = manifest.insert(path.clone(), sha256);
            kept_entries.push((path, entry.bytes));
        }

        if !manifest.is_empty() && manifest == ws_memo.last_manifest {
            let cached_snapshot = ws_memo.last_snapshot.clone();
            drop(memo_guard);
            return Ok((cached_snapshot, excluded_bloat));
        }

        let mut filtered: BTreeMap<String, SharedFileBytes> = BTreeMap::new();
        for (path, shared_bytes) in kept_entries {
            let _prev = filtered.insert(path, shared_bytes);
        }
        let tree_digest = compute_tree_digest(&filtered);
        let snapshot = MerkleTreeSnapshot {
            tree_digest,
            files: filtered,
        };
        ws_memo.last_manifest = manifest;
        ws_memo.last_snapshot = snapshot.clone();
        ws_memo.last_excluded.clone_from(&excluded_bloat);
        drop(memo_guard);
        Ok((snapshot, excluded_bloat))
    }

    /// Atomically materializes `target_tree` into the physical working copy (`vfs`),
    /// removing untracked/stale files and writing all files from `target_tree`.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::BoxVfsError`] if writing or removing files fails.
    pub fn materialize_tree(&self, target_tree: &MerkleTreeSnapshot) -> Result<(), VcsError> {
        let current = self.snapshot()?;
        for existing_path in current.files.keys() {
            if !target_tree.files.contains_key(existing_path) {
                self.vfs.remove_file(existing_path)?;
            }
        }
        for (target_path, bytes) in &target_tree.files {
            if current.files.get(target_path) != Some(bytes) {
                self.vfs.write_file(target_path, bytes)?;
            }
        }
        Ok(())
    }
}

fn build_ignore_and_bloat_from_entries(
    all_entries: &BTreeMap<String, VfsSnapshotEntry>,
    root_prefix: &str,
    base_guard: &BloatGuard,
) -> (IgnoreMatcher, BloatGuard) {
    let mut matcher = IgnoreMatcher::new();
    let mut guard = base_guard.clone();
    let mut scoped_ignores: std::collections::BTreeSet<(usize, String, String)> =
        std::collections::BTreeSet::new();

    for (full_path, entry) in all_entries {
        let rel = if root_prefix == "/" {
            full_path.strip_prefix('/').unwrap_or(full_path.as_str())
        } else {
            let Some(stripped) = full_path.strip_prefix(root_prefix) else {
                continue;
            };
            stripped
        };
        if matcher.root_exclude_paths().iter().any(|p| p == rel) {
            let text = String::from_utf8_lossy(&entry.bytes);
            matcher.add_ignore_content("", &text);
            continue;
        }
        if rel == guard.allowlist_filename {
            let text = String::from_utf8_lossy(&entry.bytes);
            guard = guard.with_allowlist_content(&text);
            continue;
        }
        let (scope_dir, filename) = rel.rsplit_once('/').unwrap_or(("", rel));
        if matcher
            .scoped_ignore_filenames()
            .iter()
            .any(|f| f == filename)
        {
            let depth = if scope_dir.is_empty() {
                0
            } else {
                scope_dir.matches('/').count() + 1
            };
            let text = String::from_utf8_lossy(&entry.bytes).into_owned();
            scoped_ignores.insert((depth, scope_dir.to_owned(), text));
        }
    }

    for (_depth, scope_dir, content) in scoped_ignores {
        matcher.add_ignore_content(&scope_dir, &content);
    }
    (matcher, guard)
}

fn extract_workspace_rel_path<'a>(
    full_path: &'a str,
    workspace_root: &str,
    root_prefix: &str,
) -> Option<&'a str> {
    if full_path == workspace_root {
        return None;
    }
    let rel = if workspace_root == "/" {
        full_path.strip_prefix('/')
    } else {
        full_path.strip_prefix(root_prefix)
    }?;
    if rel.is_empty() { None } else { Some(rel) }
}

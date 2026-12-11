//! Jujutsu (`.jj/repo/store/`) and Colocated Git (`.git/`) storage persistence (`L71.C.1`).
//!
//! Standardizes on-disk repository layout for Jujutsu interoperability:
//! - Content-addressed blobs (`.jj/repo/store/blobs/<sha256>`).
//! - Incremental immutable commit, tree, and operation records.
//! - Pure-Rust colocated `.git/` object, ref, and reflog synchronization via `jj-tree-sync`
//!   with two-tier advisory locking and automatic crash-truncation self-healing.

use std::{collections::BTreeMap, path::Path};

use agent_vcs_core::{JJ_STORE_BLOBS_DIR_SUBPATH, TreeManifest, compute_sha256_hex};
use flm_box::{BoxError, BoxVfs};

use crate::engine::{CommitId, CommitNode, OperationId, OperationRecord, VcsBackendKind, VcsError};

/// Subpath for Jujutsu store type marker.
pub const JJ_STORE_TYPE_SUBPATH: &str = ".jj/repo/store/type";
/// Subpath for Jujutsu colocated git target reference.
pub const JJ_STORE_GIT_TARGET_SUBPATH: &str = ".jj/repo/store/git_target";
/// Subpath prefix for Jujutsu commit store.
pub const JJ_STORE_COMMITS_DIR_SUBPATH: &str = ".jj/repo/store/commits";
/// Subpath prefix for Jujutsu tree store.
pub const JJ_STORE_TREES_DIR_SUBPATH: &str = ".jj/repo/store/trees";
/// Subpath prefix for Jujutsu content-addressed tree manifests.
pub const JJ_STORE_TREE_MANIFESTS_DIR_SUBPATH: &str = ".jj/repo/store/tree_manifests";
/// Subpath prefix for Jujutsu operation store.
pub const JJ_OP_STORE_OPERATIONS_DIR_SUBPATH: &str = ".jj/repo/op_store/operations";
/// Subpath prefix for Jujutsu operation heads.
pub const JJ_OP_HEADS_DIR_SUBPATH: &str = ".jj/repo/op_heads/heads";
/// Subpath for Jujutsu working copy checkout state.
pub const JJ_WORKING_COPY_CHECKOUT_SUBPATH: &str = ".jj/working_copy/checkout";

/// Store type string for colocated git backend.
pub const JJ_STORE_TYPE_GIT: &str = "git";
/// Store type string for virtual box vfs backend.
pub const JJ_STORE_TYPE_SIMPLE: &str = "simple";
/// Relative path from `.jj/repo/store` to the colocated `.git` directory.
pub const JJ_GIT_TARGET_DEFAULT: &str = "../../.git";
/// Default author name for ferrisLM colocated git commits.
pub const GIT_DEFAULT_AUTHOR_NAME: &str = "ferrisLM";
/// Default author email for ferrisLM colocated git commits.
pub const GIT_DEFAULT_AUTHOR_EMAIL: &str = "flm@ferrislm.ai";

/// Borrowed snapshot of Jujutsu and colocated Git store state to persist.
#[derive(Debug, Clone, Copy)]
pub struct JjGitStoreSnapshot<'a> {
    /// Virtual filesystem root path.
    pub workspace_root: &'a str,
    /// Active VCS backend kind.
    pub backend_kind: VcsBackendKind,
    /// All commits in the revision DAG.
    pub commits: &'a BTreeMap<CommitId, CommitNode>,
    /// All recorded operations in the op log.
    pub operations: &'a BTreeMap<OperationId, OperationRecord>,
    /// Current operation head ID.
    pub current_op_id: &'a OperationId,
    /// Current working-copy commit ID.
    pub current_commit_id: &'a CommitId,
    /// Optional native host workspace directory for colocated `.git/` synchronization.
    pub host_workspace_dir: Option<&'a Path>,
}

/// Persists the Jujutsu repository store layout (`.jj/repo/`) incrementally with
/// content-addressed blobs and synchronizes colocated `.git/` in pure Rust.
///
/// # Errors
///
/// Returns [`VcsError`] if writing store files or serializing records fails.
pub fn persist_jj_and_git_stores(
    vfs: &dyn BoxVfs,
    snapshot: &JjGitStoreSnapshot<'_>,
) -> Result<(), VcsError> {
    let clean_root = snapshot.workspace_root.trim_end_matches('/');

    persist_store_type_and_git_target(vfs, clean_root, snapshot.backend_kind)?;
    persist_commits_trees_and_blobs(vfs, clean_root, snapshot.commits)?;
    persist_operations_and_heads(vfs, clean_root, snapshot.operations, snapshot.current_op_id)?;

    let checkout_path = format!("{clean_root}/{JJ_WORKING_COPY_CHECKOUT_SUBPATH}");
    let checkout_content = format!("{}\n", snapshot.current_commit_id.as_str());
    vfs.write_file(&checkout_path, checkout_content.as_bytes())
        .map_err(VcsError::BoxVfsError)?;

    if snapshot.backend_kind == VcsBackendKind::ColocatedNativeGit
        && let Some(host_dir) = snapshot.host_workspace_dir
    {
        let active_commit = snapshot.commits.get(snapshot.current_commit_id);
        sync_colocated_git_repo(host_dir, active_commit);
    }

    Ok(())
}

fn persist_store_type_and_git_target(
    vfs: &dyn BoxVfs,
    clean_root: &str,
    backend_kind: VcsBackendKind,
) -> Result<(), VcsError> {
    let type_path = format!("{clean_root}/{JJ_STORE_TYPE_SUBPATH}");
    if !vfs.exists(&type_path) {
        let type_content = match backend_kind {
            VcsBackendKind::ColocatedNativeGit => format!("{JJ_STORE_TYPE_GIT}\n"),
            VcsBackendKind::VirtualBoxVfs => format!("{JJ_STORE_TYPE_SIMPLE}\n"),
        };
        vfs.write_file(&type_path, type_content.as_bytes())
            .map_err(VcsError::BoxVfsError)?;
    }

    if backend_kind == VcsBackendKind::ColocatedNativeGit {
        let target_path = format!("{clean_root}/{JJ_STORE_GIT_TARGET_SUBPATH}");
        if !vfs.exists(&target_path) {
            let target_content = format!("{JJ_GIT_TARGET_DEFAULT}\n");
            vfs.write_file(&target_path, target_content.as_bytes())
                .map_err(VcsError::BoxVfsError)?;
        }
    }
    Ok(())
}

fn persist_commits_trees_and_blobs(
    vfs: &dyn BoxVfs,
    clean_root: &str,
    commits: &BTreeMap<CommitId, CommitNode>,
) -> Result<(), VcsError> {
    for (cid, node) in commits {
        let tree_path = format!(
            "{clean_root}/{JJ_STORE_TREES_DIR_SUBPATH}/{}",
            node.tree.tree_digest
        );
        let manifest_path = format!(
            "{clean_root}/{JJ_STORE_TREE_MANIFESTS_DIR_SUBPATH}/{}",
            node.tree.tree_digest
        );
        if !vfs.exists(&tree_path) || !vfs.exists(&manifest_path) {
            persist_single_tree_and_blobs(vfs, clean_root, &tree_path, &manifest_path, node)?;
        }

        let commit_path = format!(
            "{clean_root}/{JJ_STORE_COMMITS_DIR_SUBPATH}/{}",
            cid.as_str()
        );
        if !vfs.exists(&commit_path) {
            let compact_node = CommitNode {
                commit_id: node.commit_id.clone(),
                change_id: node.change_id.clone(),
                parents: node.parents.clone(),
                description: node.description.clone(),
                tree: crate::working_copy::MerkleTreeSnapshot {
                    tree_digest: node.tree.tree_digest.clone(),
                    files: BTreeMap::new(),
                },
                attribution: node.attribution.clone(),
            };
            let commit_bytes = serde_json::to_vec_pretty(&compact_node).map_err(|e| {
                VcsError::BoxVfsError(BoxError::IoError {
                    path: commit_path.clone(),
                    detail: format!("failed serializing commit node {}: {e}", cid.as_str()),
                })
            })?;
            vfs.write_file(&commit_path, &commit_bytes)
                .map_err(VcsError::BoxVfsError)?;
        }
    }
    Ok(())
}

fn persist_single_tree_and_blobs(
    vfs: &dyn BoxVfs,
    clean_root: &str,
    tree_path: &str,
    manifest_path: &str,
    node: &CommitNode,
) -> Result<(), VcsError> {
    for bytes in node.tree.files.values() {
        let blob_sha = compute_sha256_hex(bytes);
        let blob_path = format!("{clean_root}/{JJ_STORE_BLOBS_DIR_SUBPATH}/{blob_sha}");
        if !vfs.exists(&blob_path) {
            vfs.write_file(&blob_path, bytes)
                .map_err(VcsError::BoxVfsError)?;
        }
    }
    if !vfs.exists(manifest_path) {
        let manifest = TreeManifest::from_file_map(&node.tree.files);
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| {
            VcsError::BoxVfsError(BoxError::IoError {
                path: manifest_path.to_owned(),
                detail: format!("failed serializing tree manifest: {e}"),
            })
        })?;
        vfs.write_file(manifest_path, &manifest_bytes)
            .map_err(VcsError::BoxVfsError)?;
    }
    if !vfs.exists(tree_path) {
        let compact_tree = crate::working_copy::MerkleTreeSnapshot {
            tree_digest: node.tree.tree_digest.clone(),
            files: BTreeMap::new(),
        };
        let tree_bytes = serde_json::to_vec_pretty(&compact_tree).map_err(|e| {
            VcsError::BoxVfsError(BoxError::IoError {
                path: tree_path.to_owned(),
                detail: format!("failed serializing tree snapshot: {e}"),
            })
        })?;
        vfs.write_file(tree_path, &tree_bytes)
            .map_err(VcsError::BoxVfsError)?;
    }
    Ok(())
}

/// Hydrates any compact (`files.is_empty()`) commit trees from `.jj/repo/store/tree_manifests/`
/// and `.jj/repo/store/blobs/`, reading each unique SHA-256 blob at most once.
///
/// # Errors
///
/// Returns [`VcsError`] if a referenced non-empty tree manifest or blob is missing/corrupt.
pub fn hydrate_commits_from_blob_store(
    vfs: &dyn BoxVfs,
    workspace_root: &str,
    commits: &mut BTreeMap<CommitId, CommitNode>,
) -> Result<(), VcsError> {
    let clean_root = workspace_root.trim_end_matches('/');
    let empty_digest = crate::provenance::compute_tree_digest::<crate::working_copy::SharedFileBytes>(
        &BTreeMap::new(),
    );
    let mut tree_cache: BTreeMap<String, BTreeMap<String, crate::working_copy::SharedFileBytes>> =
        BTreeMap::new();
    let mut blob_cache: BTreeMap<String, crate::working_copy::SharedFileBytes> = BTreeMap::new();

    for node in commits.values_mut() {
        if !node.tree.files.is_empty() || node.tree.tree_digest == empty_digest {
            continue;
        }
        if let Some(cached_files) = tree_cache.get(&node.tree.tree_digest) {
            node.tree.files = cached_files.clone();
            continue;
        }
        let manifest_path = format!(
            "{clean_root}/{JJ_STORE_TREE_MANIFESTS_DIR_SUBPATH}/{}",
            node.tree.tree_digest
        );
        let manifest_bytes = vfs.read_file(&manifest_path)?;
        let manifest: TreeManifest =
            serde_json::from_slice(&manifest_bytes).map_err(|err| VcsError::InvalidOperation {
                detail: format!("failed parsing tree manifest '{manifest_path}': {err}"),
            })?;
        let mut hydrated_files = BTreeMap::new();
        for (file_path, blob_ref) in manifest.entries {
            let blob_bytes = if let Some(cached_blob) = blob_cache.get(&blob_ref.sha256) {
                std::sync::Arc::clone(cached_blob)
            } else {
                let blob_path = format!(
                    "{clean_root}/{JJ_STORE_BLOBS_DIR_SUBPATH}/{}",
                    blob_ref.sha256
                );
                let shared: crate::working_copy::SharedFileBytes =
                    std::sync::Arc::from(vfs.read_file(&blob_path)?);
                let _prev = blob_cache.insert(blob_ref.sha256, std::sync::Arc::clone(&shared));
                shared
            };
            let _prev_f = hydrated_files.insert(file_path, blob_bytes);
        }
        let _prev_t = tree_cache.insert(node.tree.tree_digest.clone(), hydrated_files.clone());
        node.tree.files = hydrated_files;
    }
    Ok(())
}

fn persist_operations_and_heads(
    vfs: &dyn BoxVfs,
    clean_root: &str,
    operations: &BTreeMap<OperationId, OperationRecord>,
    current_op_id: &OperationId,
) -> Result<(), VcsError> {
    for (op_id, record) in operations {
        let op_path = format!(
            "{clean_root}/{JJ_OP_STORE_OPERATIONS_DIR_SUBPATH}/{}",
            op_id.as_str()
        );
        if !vfs.exists(&op_path) {
            let op_bytes = serde_json::to_vec_pretty(record).map_err(|e| {
                VcsError::BoxVfsError(BoxError::IoError {
                    path: op_path.clone(),
                    detail: format!(
                        "failed serializing operation record {}: {e}",
                        op_id.as_str()
                    ),
                })
            })?;
            vfs.write_file(&op_path, &op_bytes)
                .map_err(VcsError::BoxVfsError)?;
        }
    }
    let head_path = format!(
        "{clean_root}/{JJ_OP_HEADS_DIR_SUBPATH}/{}",
        current_op_id.as_str()
    );
    vfs.write_file(&head_path, b"")
        .map_err(VcsError::BoxVfsError)?;
    Ok(())
}

/// Synchronizes the colocated Git repository at `host_dir/.git` in pure Rust using `jj-tree-sync`
/// (with two-tier advisory locking, nested `.git` cleanup, and crash-truncation self-healing).
#[cfg(not(target_arch = "wasm32"))]
pub fn sync_colocated_git_repo(host_dir: &Path, commit_node: Option<&CommitNode>) {
    jj_tree_sync::with_workspace_vcs_lock(host_dir, || {
        let removed_nested = jj_tree_sync::clean_nested_git_dirs(host_dir);
        if removed_nested > 0 {
            tracing::debug!(
                removed_nested,
                dir = %host_dir.display(),
                "Cleaned nested .git directories before colocated sync"
            );
        }
        let description = commit_node.map_or("workspace snapshot", |c| c.description.as_str());
        let change_id_suffix = commit_node.map_or_else(String::new, |c| {
            format!("\n\nChange-Id: {}", c.change_id.as_str())
        });
        let full_msg = format!("{description}{change_id_suffix}");

        let author_name = commit_node
            .and_then(|c| c.attribution.as_ref())
            .map_or_else(
                || GIT_DEFAULT_AUTHOR_NAME.to_owned(),
                super::provenance::VcsAttribution::git_author_name,
            );
        let author_email = commit_node
            .and_then(|c| c.attribution.as_ref())
            .map_or_else(
                || GIT_DEFAULT_AUTHOR_EMAIL.to_owned(),
                super::provenance::VcsAttribution::git_author_email,
            );
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let timestamp_secs = commit_node
            .and_then(|c| c.attribution.as_ref())
            .map_or(now_secs, |a| a.timestamp_epoch_secs);
        let host_prefix = host_dir.to_string_lossy().replace('\\', "/");
        let clean_host_prefix = host_prefix.trim_end_matches('/');
        let mut normalized_files: BTreeMap<String, crate::working_copy::SharedFileBytes> =
            BTreeMap::new();
        if let Some(node) = commit_node {
            for (raw_key, bytes) in &node.tree.files {
                let rel = if !clean_host_prefix.is_empty()
                    && let Some(stripped) = raw_key
                        .strip_prefix(clean_host_prefix)
                        .and_then(|s| s.strip_prefix('/'))
                {
                    stripped
                } else if let Some(stripped) = raw_key.strip_prefix("/workspace/") {
                    stripped
                } else {
                    raw_key.trim_start_matches('/')
                };
                if !rel.is_empty() {
                    let _prev =
                        normalized_files.insert(rel.to_owned(), std::sync::Arc::clone(bytes));
                }
            }
        }

        let spec = jj_tree_sync::ColocatedGitCommitSpec {
            branch: jj_tree_sync::DEFAULT_GIT_BRANCH,
            author_name: &author_name,
            author_email: &author_email,
            timestamp_secs,
            message: &full_msg,
            files: &normalized_files,
        };

        if let Err(first_err) = jj_tree_sync::write_colocated_git_commit_pure_rust(host_dir, &spec)
        {
            tracing::warn!(
                error = %first_err,
                dir = %host_dir.display(),
                "Colocated .git write failed; running heal_corrupt_vcs_state and retrying once"
            );
            if let Err(heal_err) = jj_tree_sync::heal_corrupt_vcs_state(host_dir) {
                tracing::debug!(error = %heal_err, "heal_corrupt_vcs_state returned warning");
            }
            if let Err(retry_err) =
                jj_tree_sync::write_colocated_git_commit_pure_rust(host_dir, &spec)
            {
                tracing::debug!(error = %retry_err, "Colocated .git retry returned warning");
            }
        }
    });
}

/// Fallback stub for wasm32 targets where native host `.git` directories are unavailable.
#[cfg(target_arch = "wasm32")]
pub fn sync_colocated_git_repo(host_dir: &Path, commit_node: Option<&CommitNode>) {
    tracing::trace!(
        dir = %host_dir.display(),
        has_commit = commit_node.is_some(),
        "Skipping colocated .git sync on wasm32"
    );
}

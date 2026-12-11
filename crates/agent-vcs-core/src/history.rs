//! $O(\text{depth})$ Merkle-subtree-deduplicated deleted-path history recovery
//! (`find_latest_path_in_commit_dag`).

use std::collections::{BTreeMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Result of searching ancestor history for a deleted file or directory path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletedPathRecovery<Cid> {
    /// Most recent ancestor commit where the target path or directory prefix existed.
    pub restored_from_commit: Cid,
    /// Child commit that deleted the path (if it existed in the parent of that child).
    pub removed_by_commit: Option<Cid>,
    /// Matched file entries (`path -> raw_bytes`) recovered from `restored_from_commit`.
    pub recovered_files: BTreeMap<String, Vec<u8>>,
}

/// View of a commit node supplied to [`find_latest_path_in_commit_dag`].
#[derive(Debug, Clone)]
pub struct CommitDagView<'a, Cid, V: AsRef<[u8]> = Vec<u8>> {
    /// Commit identifier.
    pub commit_id: Cid,
    /// Parent commit identifiers.
    pub parents: &'a [Cid],
    /// Tracked file map (`path -> bytes`) in this commit's tree.
    pub files: &'a BTreeMap<String, V>,
}

/// Searches ancestor commits starting from `head_id` in BFS order to find the most recent
/// commit where `target_path` (either an exact file or a directory prefix) existed.
///
/// Uses top-level directory digest memoization (`seen_top_dir_digests`) so commits that did
/// not modify the target path's top-level directory subtree are skipped in $O(1)$.
#[must_use]
pub fn find_latest_path_in_commit_dag<'a, Cid, V, F>(
    head_id: &Cid,
    target_path: &str,
    lookup_commit: F,
) -> Option<DeletedPathRecovery<Cid>>
where
    Cid: Clone + Eq + std::hash::Hash + 'a,
    V: AsRef<[u8]> + 'a,
    F: Fn(&Cid) -> Option<CommitDagView<'a, Cid, V>>,
{
    let clean_target = target_path.trim_matches('/');
    if clean_target.is_empty() {
        return None;
    }
    let top_dir = clean_target.split_once('/').map(|(first, _)| first);

    let mut queue: VecDeque<(Cid, Option<Cid>)> = VecDeque::from([(head_id.clone(), None)]);
    let mut visited_commits: HashSet<Cid> = HashSet::new();
    let mut seen_top_dir_digests: HashSet<[u8; 32]> = HashSet::new();

    while let Some((cid, child_id)) = queue.pop_front() {
        if !visited_commits.insert(cid.clone()) {
            continue;
        }
        let Some(node) = lookup_commit(&cid) else {
            continue;
        };

        for parent in node.parents {
            if !visited_commits.contains(parent) {
                queue.push_back((parent.clone(), Some(cid.clone())));
            }
        }

        if let Some(top) = top_dir {
            let subtree_digest = compute_top_dir_digest(node.files, top);
            if !seen_top_dir_digests.insert(subtree_digest) {
                continue;
            }
        }

        let matched = collect_matching_files(node.files, clean_target);
        if !matched.is_empty() {
            return Some(DeletedPathRecovery {
                restored_from_commit: cid,
                removed_by_commit: child_id,
                recovered_files: matched,
            });
        }
    }
    None
}

fn compute_top_dir_digest<V: AsRef<[u8]>>(files: &BTreeMap<String, V>, top_dir: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for (path, bytes) in files {
        let rel = path.trim_start_matches('/');
        if rel == top_dir
            || rel
                .strip_prefix(top_dir)
                .is_some_and(|rest| rest.starts_with('/'))
        {
            hasher.update(rel.as_bytes());
            hasher.update(b"\0");
            hasher.update(bytes.as_ref());
        }
    }
    hasher.finalize().into()
}

fn collect_matching_files<V: AsRef<[u8]>>(
    files: &BTreeMap<String, V>,
    clean_target: &str,
) -> BTreeMap<String, Vec<u8>> {
    let mut matched = BTreeMap::new();
    let dir_prefix = format!("{clean_target}/");
    for (path, bytes) in files {
        let rel = path.trim_start_matches('/');
        if rel == clean_target || rel.starts_with(&dir_prefix) || path == clean_target {
            matched.insert(path.clone(), bytes.as_ref().to_vec());
        }
    }
    matched
}

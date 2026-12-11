//! Revision DAG branch, checkout, restore, revert, merge, diff, and review operations for [`JjWorkspaceEngine`].

use std::collections::BTreeMap;

use flm_box::normalize_vfs_path;

use crate::{
    engine::{
        ChangeId, CommitId, CommitNode, ConversationRevisionLineage, FileDiffEntry,
        JjWorkspaceEngine, OperationId, QUERY_AT, QUERY_HEAD, QUERY_LATEST, ReviewMetadata,
        TurnVcsGuard, VcsError,
    },
    merge::{MergedTreeOutcome, merge_commit_trees},
    provenance::{diff_merkle_trees, restore_paths},
    working_copy::MerkleTreeSnapshot,
};

impl JjWorkspaceEngine {
    /// Creates a new conversational or subagent branch rooted at `parent_commit_id`
    /// and checks out its tree into the working copy (`L64.7` / `L64.8`).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::CommitNotFound`] if `parent_commit_id` does not exist.
    pub fn create_branch_from(
        &mut self,
        parent_commit_id: &CommitId,
        description: &str,
    ) -> Result<ConversationRevisionLineage, VcsError> {
        let _checked_out = self.checkout_commit(parent_commit_id)?;
        let branch_change_id = self.allocate_change_id();
        let parent_tree = self
            .commits
            .get(parent_commit_id)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: parent_commit_id.0.clone(),
            })?
            .tree
            .clone();
        let branch_commit_id = self.record_snapshot_commit(
            vec![parent_commit_id.clone()],
            branch_change_id,
            parent_tree,
            description,
        );
        Ok(ConversationRevisionLineage {
            jj_change_id: self.current_change_id.clone(),
            jj_commit_id: branch_commit_id,
            jj_op_id: self.current_op_id.clone(),
        })
    }

    /// Atomically switches the workspace files on disk / `BoxVfs` to match `target_commit_id` (`L64.7`).
    ///
    /// Any uncommitted edits in the current working copy are first snapshotted so zero work is ever lost.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::CommitNotFound`] if `target_commit_id` is unknown.
    pub fn checkout_commit(
        &mut self,
        target_commit_id: &CommitId,
    ) -> Result<MerkleTreeSnapshot, VcsError> {
        let _pre_guard = self.begin_tool_step()?;
        let target_node = self
            .commits
            .get(target_commit_id)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: target_commit_id.0.clone(),
            })?
            .clone();

        self.lock_working_copy()
            .materialize_tree(&target_node.tree)?;

        self.current_commit_id = target_node.commit_id.clone();
        self.current_change_id = target_node.change_id.clone();
        let _op = self.record_operation(
            self.current_commit_id.clone(),
            self.current_change_id.clone(),
            &format!("checkout commit {}", target_node.commit_id.as_str()),
        );
        self.save_state()?;
        Ok(target_node.tree)
    }

    /// Atomically restores the working copy to match `target_commit_id` (`Track L112.B`).
    ///
    /// # Errors
    /// Returns [`VcsError::CommitNotFound`] if `target_commit_id` is unknown.
    pub fn restore_working_copy(&mut self, target_commit_id: &CommitId) -> Result<(), VcsError> {
        self.checkout_commit(target_commit_id).map(|_snapshot| ())
    }

    /// Inserts a pre-constructed [`CommitNode`] directly into the revision DAG (`Track L112.B`).
    ///
    /// # Errors
    /// Returns [`VcsError`] if saving state fails.
    pub fn insert_commit_node(&mut self, node: CommitNode) -> Result<(), VcsError> {
        if let Some(old) = self.commits.insert(node.commit_id.clone(), node) {
            tracing::debug!("replaced existing commit node {}", old.commit_id.as_str());
        }
        self.save_state()
    }

    /// Reverts only the specified `paths` in the working copy to their state in `from_commit`,
    /// preserving all other files in the workspace (`L64.7` `InteractiveFileDiffModal` per-file revert).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if `from_commit` does not exist or VFS updates fail.
    pub fn restore_paths(
        &mut self,
        paths: &[String],
        from_commit: &CommitId,
    ) -> Result<Vec<String>, VcsError> {
        let source_node = self
            .commits
            .get(from_commit)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: from_commit.0.clone(),
            })?
            .clone();

        let mut restored = restore_paths(
            self.vfs.as_ref(),
            &self.workspace_root,
            paths,
            &source_node.tree,
        )?;
        for raw_path in paths {
            let canon = normalize_vfs_path(&self.workspace_root, raw_path)?;
            let in_current_head = self
                .commits
                .get(&self.current_commit_id)
                .is_some_and(|n| n.tree.files.contains_key(&canon));
            if !in_current_head
                && !source_node.tree.files.contains_key(&canon)
                && !self.vfs.exists(&canon)
                && let Some(recovery) = self.find_latest_deleted_path(&canon)
            {
                for (rec_path, rec_bytes) in &recovery.recovered_files {
                    self.vfs.write_file(rec_path, rec_bytes)?;
                    if !restored.contains(rec_path) {
                        restored.push(rec_path.clone());
                    }
                }
            }
        }
        let guard = TurnVcsGuard {
            op_before: self.current_op_id.clone(),
            commit_before: self.current_commit_id.clone(),
            change_id: self.current_change_id.clone(),
            attribution: None,
        };
        let _summary = self.finish_tool_step(&guard)?;
        Ok(restored)
    }

    /// Merges $N$ concurrent subagent branch commits (`side_commits`) over `base_commit` (`C_0`)
    /// in memory via [`merge_commit_trees`], materializes the merged tree into the workspace,
    /// and records a merge commit (`L64.8`).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if any commit ID is missing or `side_commits` is empty.
    pub fn merge_subagent_commits(
        &mut self,
        base_commit: &CommitId,
        side_commits: &[CommitId],
    ) -> Result<(CommitId, MergedTreeOutcome), VcsError> {
        let base_node = self
            .commits
            .get(base_commit)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: base_commit.0.clone(),
            })?;
        let mut side_trees = Vec::with_capacity(side_commits.len());
        for cid in side_commits {
            let node = self
                .commits
                .get(cid)
                .ok_or_else(|| VcsError::CommitNotFound {
                    commit_id: cid.0.clone(),
                })?;
            side_trees.push(node.tree.clone());
        }

        let outcome = merge_commit_trees(&base_node.tree, &side_trees)?;
        self.lock_working_copy().materialize_tree(&outcome.tree)?;
        let merge_change_id = self.allocate_change_id();
        let merged_commit_id = self.record_snapshot_commit(
            side_commits.to_vec(),
            merge_change_id,
            outcome.tree.clone(),
            "merge concurrent subagent branch_cow commits",
        );
        self.save_state()?;
        Ok((merged_commit_id, outcome))
    }

    /// Unified Durable Crash Recovery (`L64.9`):
    /// Atomically rolls back both the `JjWorkspaceEngine` state and all physical working-copy files
    /// on disk / `BoxVfs` bit-for-bit to the exact snapshot recorded at `target_op_id` (`jj op restore`).
    ///
    /// Erases any half-written or untracked files created by an interrupted (`SIGKILL` / `0xdead10cc`) script.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::OperationNotFound`] if `target_op_id` is not in `OpStore`.
    pub fn restore_operation(&mut self, target_op_id: &OperationId) -> Result<CommitId, VcsError> {
        let op_record = self
            .operations
            .get(target_op_id)
            .ok_or_else(|| VcsError::OperationNotFound {
                operation_id: target_op_id.0.clone(),
            })?
            .clone();

        let commit_node = self
            .commits
            .get(&op_record.wc_commit_id)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: op_record.wc_commit_id.0.clone(),
            })?
            .clone();

        self.lock_working_copy()
            .materialize_tree(&commit_node.tree)?;

        self.current_commit_id = commit_node.commit_id;
        self.current_change_id = op_record.wc_change_id;
        let _restore_op = self.record_operation(
            self.current_commit_id.clone(),
            self.current_change_id.clone(),
            &format!("restore operation {}", target_op_id.as_str()),
        );
        self.save_state()?;
        Ok(self.current_commit_id.clone())
    }

    /// Returns recent commits in reverse chronological order.
    #[must_use]
    pub fn recent_commits(&self) -> Vec<&CommitNode> {
        let depths = self.compute_commit_depths();
        let mut op_order: BTreeMap<&CommitId, usize> = BTreeMap::new();
        for (idx, op) in self.operations.values().enumerate() {
            op_order.entry(&op.wc_commit_id).or_insert(idx);
        }
        let mut list: Vec<&CommitNode> = self.commits.values().collect();
        list.sort_by(|a, b| {
            let key_a = (
                a.timestamp_unix_ms(),
                depths.get(&a.commit_id).map_or(0, |&d| d),
                op_order.get(&a.commit_id).map_or(0, |&idx| idx),
                a.commit_id.as_str(),
            );
            let key_b = (
                b.timestamp_unix_ms(),
                depths.get(&b.commit_id).map_or(0, |&d| d),
                op_order.get(&b.commit_id).map_or(0, |&idx| idx),
                b.commit_id.as_str(),
            );
            key_b.cmp(&key_a)
        });
        list
    }

    fn compute_commit_depths(&self) -> BTreeMap<CommitId, usize> {
        let mut depths = BTreeMap::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (cid, node) in &self.commits {
                let d = node
                    .parents
                    .iter()
                    .filter_map(|p| depths.get(p).map(|pd| pd + 1))
                    .fold(0usize, usize::max);
                if depths.insert(cid.clone(), d) != Some(d) {
                    changed = true;
                }
            }
        }
        depths
    }

    /// Looks up a commit node by exact `CommitId`, prefix, `ChangeId`, or substring in description.
    #[must_use]
    pub fn find_commit(&self, query: &str) -> Option<&CommitNode> {
        let q = query.trim();
        if q == QUERY_HEAD || q == QUERY_LATEST || q == QUERY_AT {
            return self.commits.get(&self.current_commit_id);
        }
        let target_commit_id = CommitId(q.to_owned());
        if let Some(node) = self.commits.get(&target_commit_id) {
            return Some(node);
        }
        let target_change_id = ChangeId(q.to_owned());
        for node in self.commits.values() {
            if node.change_id == target_change_id {
                return Some(node);
            }
        }
        for (cid, node) in &self.commits {
            if cid.as_str().starts_with(q) {
                return Some(node);
            }
        }
        self.commits
            .values()
            .find(|node| node.description.contains(q))
    }

    /// Computes the unified diff for all files changed in `commit_id` compared to its primary parent.
    ///
    /// # Errors
    /// Returns [`VcsError`] if the commit is not found.
    pub fn get_diff_for_commit(
        &self,
        commit_id: &CommitId,
    ) -> Result<Vec<FileDiffEntry>, VcsError> {
        let node = self
            .commits
            .get(commit_id)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: commit_id.0.clone(),
            })?;

        if let Some(parent_id) = node.parents.first() {
            let parent_node =
                self.commits
                    .get(parent_id)
                    .ok_or_else(|| VcsError::CommitNotFound {
                        commit_id: parent_id.0.clone(),
                    })?;
            Ok(diff_merkle_trees(&parent_node.tree, &node.tree))
        } else {
            let empty_snapshot = MerkleTreeSnapshot {
                tree_digest: String::new(),
                files: BTreeMap::new(),
            };
            Ok(diff_merkle_trees(&empty_snapshot, &node.tree))
        }
    }

    /// Reverts changes introduced by `target_commit_id` (optionally filtered to `file_filter`),
    /// restoring workspace files to their exact contents in the target commit's parent.
    ///
    /// # Errors
    /// Returns [`VcsError`] if the commit or its parent is not found, or VFS restoration fails.
    pub fn revert_commit(
        &mut self,
        target_commit_id: &CommitId,
        file_filter: Option<&str>,
    ) -> Result<Vec<String>, VcsError> {
        let target_node = self
            .commits
            .get(target_commit_id)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: target_commit_id.0.clone(),
            })?
            .clone();

        let parent_id = target_node
            .parents
            .first()
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: format!(
                    "cannot revert genesis commit '{}' with no parents",
                    target_commit_id.as_str()
                ),
            })?;

        let parent_node = self
            .commits
            .get(parent_id)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: parent_id.0.clone(),
            })?
            .clone();

        let diffs = diff_merkle_trees(&parent_node.tree, &target_node.tree);
        let mut paths_to_revert = Vec::new();

        if let Some(specific_file) = file_filter {
            let canon = normalize_vfs_path(&self.workspace_root, specific_file)?;
            paths_to_revert.push(canon);
        } else {
            for entry in diffs {
                paths_to_revert.push(entry.path);
            }
        }

        if paths_to_revert.is_empty() {
            return Ok(Vec::new());
        }

        let restored = self.restore_paths(&paths_to_revert, parent_id)?;
        if let Err(err) = self.save_state() {
            tracing::warn!("failed auto-persisting vcs state after revert: {err}");
        }
        Ok(restored)
    }

    /// Records structured review feedback into workspace review metadata.
    ///
    /// # Errors
    /// Returns [`VcsError`] if saving metadata fails.
    pub fn record_review(
        &mut self,
        turn_id: &str,
        verdict: Option<&str>,
        comment: Option<&str>,
    ) -> Result<(), VcsError> {
        let rec = ReviewMetadata {
            turn_id: turn_id.to_owned(),
            verdict: verdict.map(str::to_owned),
            comment: comment.map(str::to_owned),
            recorded_at_epoch_secs: current_timestamp_secs(),
        };
        let _prev = self.reviews.insert(turn_id.to_owned(), rec);
        self.save_state()
    }
}

#[inline]
fn current_timestamp_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_box::{BoxVfs, InMemoryBoxVfs};

    use super::*;

    #[test]
    fn test_restore_operation_persists_to_vcs_state_on_reopen() -> Result<(), VcsError> {
        let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
        vfs.write_file(
            "/workspace/src/main.rs",
            b"fn main() { println!(\"v1\"); }\n",
        )?;

        let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;
        let op_v1 = engine.current_op_id.clone();
        let commit_v1 = engine.current_commit_id.clone();

        let guard = engine.begin_tool_step()?;
        vfs.write_file(
            "/workspace/src/main.rs",
            b"fn main() { println!(\"v2\"); }\n",
        )?;
        let _summary = engine.finish_tool_step(&guard)?;
        assert_ne!(engine.current_commit_id, commit_v1);

        let restored_cid = engine.restore_operation(&op_v1)?;
        assert_eq!(restored_cid, commit_v1);

        let reopened = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;
        assert_eq!(
            reopened.current_commit_id, commit_v1,
            "restore_operation must persist restored commit_id to .jj/vcs_state.json across reopen"
        );
        Ok(())
    }

    #[test]
    fn test_broker_ssh_clone_prefers_host_specific_key_over_wildcard() -> Result<(), VcsError> {
        use crate::ssh::SshKeyVault;

        let vault = SshKeyVault::new();
        let wildcard_meta = vault.generate_ed25519_keypair(
            "Wildcard Key",
            vec!["*".to_owned()],
            b"aaa-wildcard-seed",
            1_000,
        )?;
        let host_meta = vault.generate_ed25519_keypair(
            "GitHub Specific Key",
            vec!["github.com".to_owned()],
            b"zzz-github-seed",
            2_000,
        )?;
        assert_ne!(wildcard_meta.key_id, host_meta.key_id);

        let mut repo_files = BTreeMap::new();
        repo_files.insert("README.md".to_owned(), b"# Hello\n".to_vec());
        let remote = vault
            .register_virtual_ssh_repository("git@github.com:ferrislm/repo.git", repo_files)?;
        let (used_meta, _) = vault.broker_ssh_clone(&remote)?;
        assert_eq!(
            used_meta.key_id, host_meta.key_id,
            "broker_ssh_clone must prioritize host-specific key over wildcard '*'"
        );
        Ok(())
    }

    #[test]
    fn test_recent_commits_order_and_branch_and_remote_path_validation() -> Result<(), VcsError> {
        let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
        vfs.write_file("/workspace/a.txt", b"v0\n")?;
        let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;
        let c0 = engine.jj_commit_id().clone();

        vfs.write_file("/workspace/a.txt", b"v1\n")?;
        let c1 = engine.commit_working_copy("commit 1")?;
        vfs.write_file("/workspace/a.txt", b"v2\n")?;
        let c2 = engine.commit_working_copy("commit 2")?;

        let recent_ids: Vec<CommitId> = engine
            .recent_commits()
            .into_iter()
            .map(|c| c.commit_id.clone())
            .collect();
        assert_eq!(recent_ids, vec![c2.clone(), c1, c0]);

        for invalid_branch in ["", "/abs", ".hidden", "foo/../bar", "a\\b", "a\0b"] {
            assert!(
                matches!(engine.set_branch_head(invalid_branch, &c2), Err(_err)),
                "expected invalid branch '{invalid_branch}' to be rejected"
            );
        }

        for invalid_rel in ["", "../escape.txt", "/abs.txt", ".git/config", ".jj/state"] {
            assert!(
                matches!(
                    crate::git_clone::validate_remote_relative_path(invalid_rel),
                    Err(_err)
                ),
                "expected invalid remote path '{invalid_rel}' to be rejected"
            );
        }
        Ok(())
    }
}

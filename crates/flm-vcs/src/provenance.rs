//! Agent, Subagent, and Script Provenance & Blame Tracking for [`JjWorkspaceEngine`].
//!
//! Re-exports the canonical [`VcsAttribution`] and [`VcsActorKind`] types from `agent-vcs-core`
//! and wires per-file provenance history (`file_provenance_history`), Histogram line blame
//! (`blame_file`), and $O(\text{depth})$ deleted-path DAG recovery (`find_latest_deleted_path`)
//! onto [`JjWorkspaceEngine`].

use std::collections::BTreeSet;

pub use agent_vcs_core::{
    AGENT_AUTHOR_EMAIL_DOMAIN, EXTERNAL_USER_AGENT_ID, EXTERNAL_USER_EMAIL, EXTERNAL_USER_ROLE,
    MAX_SCRIPT_SUMMARY_CHARS, TRAILER_FLM_ACTOR_KIND, TRAILER_FLM_AGENT_ID, TRAILER_FLM_AGENT_ROLE,
    TRAILER_FLM_CONVERSATION_ID, TRAILER_FLM_SCRIPT_COMMAND, TRAILER_FLM_TOOL_CALL_ID,
    TRAILER_FLM_TOOL_NAME, TRAILER_FLM_TURN_ID, VcsActorKind, VcsAttribution, compute_tree_digest,
    extract_script_or_command_from_args, sanitize_single_line_script,
};
use flm_box::{BoxVfs, generate_unified_diff, normalize_vfs_path};
use serde::{Deserialize, Serialize};

use crate::engine::{
    ChangeId, CommitId, DiffFileStatus, FileDiffEntry, JjWorkspaceEngine, MerkleTreeSnapshot,
    ROOT_COMMIT_ID_HEX, VcsError,
};

/// Formats a commit description for `attr` summarizing `file_diffs` counts and `Flm-*` trailers.
#[must_use]
pub fn format_attribution_commit_description(
    attr: &VcsAttribution,
    file_diffs: &[FileDiffEntry],
) -> String {
    let mut added = 0usize;
    let mut modified = 0usize;
    let mut deleted = 0usize;
    for entry in file_diffs {
        match entry.status {
            DiffFileStatus::Added => added += 1,
            DiffFileStatus::Modified => modified += 1,
            DiffFileStatus::Deleted => deleted += 1,
        }
    }
    attr.format_commit_description_with_counts(added, modified, deleted)
}

/// Single provenance event in the chronological history of a tracked workspace file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileProvenanceEvent {
    /// Commit ID that introduced this file creation, modification, or deletion.
    pub commit_id: CommitId,
    /// Logical Jujutsu `ChangeId` for this commit.
    pub change_id: ChangeId,
    /// Commit description (including `Flm-*` trailers).
    pub description: String,
    /// Whether the file was added, modified, or deleted in this commit.
    pub status: DiffFileStatus,
    /// Actor and tool/script attribution recorded on the commit, if any.
    pub attribution: Option<VcsAttribution>,
    /// Lines added in this file during this commit.
    pub lines_added: usize,
    /// Lines removed in this file during this commit.
    pub lines_removed: usize,
    /// Unified diff for this file in this commit.
    pub unified_diff: String,
}

/// Line-level blame entry mapping a 1-indexed line of a file to the commit and agent/script that wrote it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileLineBlame {
    /// 1-indexed line number in the file.
    pub line_number: usize,
    /// Exact text of the line (without trailing newline).
    pub line_content: String,
    /// Commit ID that last introduced or modified this line.
    pub commit_id: CommitId,
    /// Logical `ChangeId` of the commit that introduced this line.
    pub change_id: ChangeId,
    /// Attribution of the agent, subagent, script, or user that wrote this line.
    pub attribution: Option<VcsAttribution>,
}

impl JjWorkspaceEngine {
    /// Returns the chronological provenance log of every commit that created, modified, or deleted `path`
    /// along the active commit's ancestor lineage, including full [`VcsAttribution`] (which agent/subagent/script
    /// performed the change) and the per-step `unified_diff`.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if `path` cannot be normalized under `workspace_root`.
    pub fn file_provenance_history(
        &self,
        path: &str,
    ) -> Result<Vec<FileProvenanceEvent>, VcsError> {
        let canon_path = normalize_vfs_path(self.workspace_root(), path)?;
        let lineage_commits = self.collect_first_parent_lineage(self.jj_commit_id());

        let mut events = Vec::new();
        for commit_id in lineage_commits {
            if commit_id.as_str() == ROOT_COMMIT_ID_HEX {
                continue;
            }
            let Some(node) = self.get_commit(&commit_id) else {
                continue;
            };
            let diffs = self.get_diff_for_commit(&commit_id)?;
            for entry in diffs {
                if entry.path == canon_path {
                    events.push(FileProvenanceEvent {
                        commit_id: node.commit_id.clone(),
                        change_id: node.change_id.clone(),
                        description: node.description.clone(),
                        status: entry.status,
                        attribution: node.attribution.clone(),
                        lines_added: entry.lines_added,
                        lines_removed: entry.lines_removed,
                        unified_diff: entry.unified_diff,
                    });
                }
            }
        }
        Ok(events)
    }

    /// Computes line-by-line blame ([`FileLineBlame`]) for `path` at the current working-copy commit,
    /// identifying which commit and [`VcsAttribution`] (agent, subagent, script, or external user)
    /// introduced each line using Histogram diff hunk alignment.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if `path` is outside `workspace_root` or does not exist in the current commit tree.
    pub fn blame_file(&self, path: &str) -> Result<Vec<FileLineBlame>, VcsError> {
        let canon_path = normalize_vfs_path(self.workspace_root(), path)?;
        let current_node =
            self.get_commit(self.jj_commit_id())
                .ok_or_else(|| VcsError::CommitNotFound {
                    commit_id: self.jj_commit_id().0.clone(),
                })?;
        if !current_node.tree.files.contains_key(&canon_path) {
            return Err(VcsError::InvalidOperation {
                detail: format!("file '{canon_path}' is not tracked in current commit"),
            });
        }

        let lineage_commits = self.collect_first_parent_lineage(self.jj_commit_id());
        let mut owned_texts: Vec<(CommitId, ChangeId, Option<VcsAttribution>, Option<String>)> =
            Vec::with_capacity(lineage_commits.len());
        for cid in lineage_commits {
            let Some(node) = self.get_commit(&cid) else {
                continue;
            };
            let text = node
                .tree
                .files
                .get(&canon_path)
                .map(|b| String::from_utf8_lossy(b).into_owned());
            owned_texts.push((
                node.commit_id.clone(),
                node.change_id.clone(),
                node.attribution.clone(),
                text,
            ));
        }

        let slices: Vec<agent_vcs_core::BlameRevisionSlice<'_, CommitId, ChangeId>> = owned_texts
            .iter()
            .map(
                |(cid, chid, attr, text)| agent_vcs_core::BlameRevisionSlice {
                    commit_id: cid.clone(),
                    change_id: chid.clone(),
                    attribution: attr.clone(),
                    text: text.as_deref(),
                },
            )
            .collect();

        let blames = agent_vcs_core::compute_histogram_line_blame(&slices)
            .into_iter()
            .map(|b| FileLineBlame {
                line_number: b.line_number,
                line_content: b.line_content,
                commit_id: b.commit_id,
                change_id: b.change_id,
                attribution: b.attribution,
            })
            .collect();
        Ok(blames)
    }

    /// Searches ancestor history in $O(\text{depth})$ time for the most recent commit where
    /// `target_path` (a deleted file or directory) existed, along with the commit that deleted it.
    #[must_use]
    pub fn find_latest_deleted_path(
        &self,
        target_path: &str,
    ) -> Option<agent_vcs_core::DeletedPathRecovery<CommitId>> {
        let canon = normalize_vfs_path(self.workspace_root(), target_path)
            .unwrap_or_else(|_err| target_path.to_owned());
        agent_vcs_core::find_latest_path_in_commit_dag(&self.current_commit_id, &canon, |cid| {
            let node = self.commits.get(cid)?;
            Some(agent_vcs_core::CommitDagView {
                commit_id: node.commit_id.clone(),
                parents: &node.parents,
                files: &node.tree.files,
            })
        })
    }

    /// Automatically locates a deleted file or directory in ancestor commit history and restores
    /// it into the working copy, committing the restoration step.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if `target_path` never existed in commit history or VFS writes fail.
    pub fn restore_deleted_path_from_history(
        &mut self,
        target_path: &str,
    ) -> Result<(CommitId, Vec<String>), VcsError> {
        let recovery = self.find_latest_deleted_path(target_path).ok_or_else(|| {
            VcsError::InvalidOperation {
                detail: format!("path '{target_path}' was not found in ancestor commit history"),
            }
        })?;
        let restored_from = recovery.restored_from_commit.clone();
        let keys: Vec<String> = recovery.recovered_files.keys().cloned().collect();
        let restored_paths = self.restore_paths(&keys, &restored_from)?;
        Ok((restored_from, restored_paths))
    }

    fn collect_first_parent_lineage(&self, head: &CommitId) -> Vec<CommitId> {
        let mut chain = Vec::new();
        let mut cursor = Some(head.clone());
        let mut visited = BTreeSet::new();
        while let Some(cid) = cursor {
            if !visited.insert(cid.clone()) {
                break;
            }
            let next_parent = self
                .get_commit(&cid)
                .and_then(|node| node.parents.first().cloned());
            chain.push(cid);
            cursor = next_parent;
        }
        chain.reverse();
        chain
    }
}

/// Reverts the specified `paths` in `vfs` to their exact contents in `source_tree` (`jj_lib::rewrite::restore_paths`).
///
/// # Errors
///
/// Returns [`VcsError`] if any path normalization or VFS mutation fails.
pub fn restore_paths(
    vfs: &dyn BoxVfs,
    workspace_root: &str,
    paths: &[String],
    source_tree: &MerkleTreeSnapshot,
) -> Result<Vec<String>, VcsError> {
    let mut restored = Vec::with_capacity(paths.len());
    for raw_path in paths {
        let canon = normalize_vfs_path(workspace_root, raw_path)?;
        if let Some(bytes) = source_tree.files.get(&canon) {
            vfs.write_file(&canon, bytes)?;
        } else if vfs.exists(&canon) {
            vfs.remove_file(&canon)?;
        }
        restored.push(canon);
    }
    Ok(restored)
}

/// Computes the Merkle tree diff (`jj_lib::diff::tree_diff`) between `before` and `after`.
#[must_use]
pub fn diff_merkle_trees(
    before: &MerkleTreeSnapshot,
    after: &MerkleTreeSnapshot,
) -> Vec<FileDiffEntry> {
    let mut all_paths = BTreeSet::new();
    for p in before.files.keys().chain(after.files.keys()) {
        let _inserted = all_paths.insert(p.clone());
    }

    let mut entries = Vec::new();
    for path in all_paths {
        let old_bytes = before.files.get(&path);
        let new_bytes = after.files.get(&path);
        if old_bytes == new_bytes {
            continue;
        }

        let status = match (old_bytes, new_bytes) {
            (None, Some(_)) => DiffFileStatus::Added,
            (Some(_), None) => DiffFileStatus::Deleted,
            (Some(_), Some(_)) => DiffFileStatus::Modified,
            (None, None) => continue,
        };

        let old_text = match old_bytes {
            Some(b) => String::from_utf8_lossy(b).into_owned(),
            None => String::new(),
        };
        let new_text = match new_bytes {
            Some(b) => String::from_utf8_lossy(b).into_owned(),
            None => String::new(),
        };

        let unified_diff = generate_unified_diff(
            &format!("a{path}"),
            &format!("b{path}"),
            &old_text,
            &new_text,
        );
        let (lines_added, lines_removed) = count_diff_additions_and_removals(&unified_diff);
        entries.push(FileDiffEntry {
            path,
            status,
            unified_diff,
            lines_added,
            lines_removed,
        });
    }
    entries
}

fn count_diff_additions_and_removals(unified_diff: &str) -> (usize, usize) {
    let mut added = 0usize;
    let mut removed = 0usize;
    for line in unified_diff.lines() {
        if line.starts_with("+++ ") || line.starts_with("--- ") {
            continue;
        }
        if line.starts_with('+') {
            added += 1;
        } else if line.starts_with('-') {
            removed += 1;
        }
    }
    (added, removed)
}

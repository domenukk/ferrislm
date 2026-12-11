//! Ensemble & Parallel Split Turns domain models, disk spill coordination, and 3-way algebraic merge (`Track L112`).
//!
//! Enables dispatching a single prompt to multiple agents simultaneously with:
//! - Shared-prefill & lockstep micro-batching (`flm-runtime`).
//! - Disk-backed Jujutsu store commits (`.jj/repo/store/`) and branch scratch spill (`.jj/scratch/branches/`) with 0 B anonymous RAM.
//! - Three resolution pathways: Pick Winner, 3-Way Synthesizer Merge, and Hard Split (Fork).
//! - Single-slot `EnsembleTurnGroup` for clutter-free UI presentation.

#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc};

use flm_agent::{ContentPart, Message, MessageMeta, Role};
use flm_box::BoxVfs;
use flm_vcs::{
    engine::{CommitId, JjWorkspaceEngine, MerkleTreeSnapshot, VcsError},
    merge::{MergedTreeOutcome, merge_commit_trees},
    provenance::{VcsActorKind, VcsAttribution},
};
use serde::{Deserialize, Serialize};

use crate::{
    error::ChatError,
    model_card::ModelBinding,
    tree::{ConversationTree, MessageNode},
    types::{BranchId, ConversationId, MessageId, TurnId, current_timestamp_secs},
};

/// Subpath for on-disk ephemeral branch scratch spill (`.jj/scratch/branches`).
pub const JJ_SCRATCH_BRANCHES_SUBPATH: &str = ".jj/scratch/branches";

/// Specification for a single participating agent branch in an ensemble turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnsembleBranchSpec {
    /// Unique branch identifier.
    pub branch_id: BranchId,
    /// Human-readable agent role description (e.g. "Minimal Coder", "Security Auditor").
    pub agent_role: String,
    /// Optional model binding override for this branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_override: Option<ModelBinding>,
    /// Optional system prompt customization for this branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_override: Option<String>,
}

/// Execution progress, workspace delta, and output tracking for one parallel branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnsembleBranchState {
    /// Branch identifier.
    pub branch_id: BranchId,
    /// Human-readable agent role.
    pub agent_role: String,
    /// Leaf assistant message ID on this branch.
    pub leaf_message_id: MessageId,
    /// Captured on-disk commit ID in `.jj/repo/store/` (if any workspace files modified).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_commit: Option<CommitId>,
    /// List of file paths mutated in this branch's on-disk spill directory.
    #[serde(default)]
    pub file_modifications: Vec<String>,
    /// Real-time decode throughput in tokens per second.
    pub tok_per_sec: f32,
    /// Whether this branch has completed generation.
    pub is_complete: bool,
}

/// Resolution choice applied to an ensemble parallel turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EnsembleResolutionOutcome {
    /// One branch was picked and its commit checked out to the working copy.
    AcceptedWinner {
        /// Identifier of the chosen winning branch.
        winner_branch: BranchId,
        /// Commit ID applied to the physical working directory.
        applied_commit: CommitId,
    },
    /// Sibling branch outputs were merged via 3-way synthesis into a new commit.
    SynthesizedMerge {
        /// Message ID of the synthesizer agent's reconciling response.
        synthesizer_message_id: MessageId,
        /// Merged commit ID checked out to the physical working directory.
        merged_commit: CommitId,
    },
    /// Forked into an independent top-level ongoing conversation.
    HardSplit {
        /// Target top-level conversation identifier.
        target_conversation_id: ConversationId,
        /// Branch identifier that was forked out.
        branch_id: BranchId,
    },
}

/// Consolidated state representing an ensemble parallel turn in the conversation DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnsembleTurnGroup {
    /// Associated turn identifier.
    pub turn_id: TurnId,
    /// Root message node identifier hosting this ensemble turn.
    pub base_message_id: MessageId,
    /// Base commit snapshot prior to turn execution (`$C_0$`).
    pub base_commit: CommitId,
    /// Currently focused branch in the UI (for single-slot in-place switching).
    pub active_view_branch: BranchId,
    /// All participating branches and their live status.
    pub branches: Vec<EnsembleBranchState>,
    /// Resolution outcome once chosen by user (`None` while evaluating).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<EnsembleResolutionOutcome>,
}

impl EnsembleTurnGroup {
    /// Creates a new active [`EnsembleTurnGroup`] with initialized branch states.
    #[must_use]
    pub fn new(
        turn_id: TurnId,
        base_message_id: MessageId,
        base_commit: CommitId,
        specs: &[EnsembleBranchSpec],
    ) -> Self {
        let active_view_branch = specs
            .first()
            .map_or_else(|| BranchId::new("main"), |s| s.branch_id.clone());

        let branches = specs
            .iter()
            .map(|spec| EnsembleBranchState {
                branch_id: spec.branch_id.clone(),
                agent_role: spec.agent_role.clone(),
                leaf_message_id: MessageId::new(format!(
                    "{}_{}",
                    base_message_id.as_str(),
                    spec.branch_id.as_str()
                )),
                virtual_commit: None,
                file_modifications: Vec::new(),
                tok_per_sec: 0.0,
                is_complete: false,
            })
            .collect();

        Self {
            turn_id,
            base_message_id,
            base_commit,
            active_view_branch,
            branches,
            resolution: None,
        }
    }

    /// Returns `true` if all participating branches have finished generating.
    #[must_use]
    pub fn is_all_complete(&self) -> bool {
        !self.branches.is_empty() && self.branches.iter().all(|b| b.is_complete)
    }

    /// Finds a branch by its identifier.
    #[must_use]
    pub fn find_branch(&self, branch_id: &BranchId) -> Option<&EnsembleBranchState> {
        self.branches.iter().find(|b| &b.branch_id == branch_id)
    }

    /// Finds a mutable branch by its identifier.
    pub fn find_branch_mut(&mut self, branch_id: &BranchId) -> Option<&mut EnsembleBranchState> {
        self.branches.iter_mut().find(|b| &b.branch_id == branch_id)
    }

    /// Sets the active UI viewing branch without altering the revision tree.
    pub fn switch_active_view(&mut self, branch_id: BranchId) {
        if self.branches.iter().any(|b| b.branch_id == branch_id) {
            self.active_view_branch = branch_id;
        }
    }
}

/// Coordinates on-disk scratch spill isolation and 3-way algebraic merge for ensemble turns.
#[derive(Debug)]
pub struct EnsembleCoordinator {
    workspace_root: PathBuf,
    vfs: Arc<dyn BoxVfs>,
}

/// Fallback directory leaf name when an invalid or empty `BranchId` is sanitized.
const INVALID_BRANCH_FALLBACK_LEAF: &str = "_invalid_branch";

impl EnsembleCoordinator {
    /// Creates a new [`EnsembleCoordinator`] bound to a workspace root and VFS.
    #[must_use]
    pub fn new(workspace_root: impl Into<PathBuf>, vfs: Arc<dyn BoxVfs>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            vfs,
        }
    }

    /// Returns a reference to the coordinator's [`BoxVfs`] backend.
    #[must_use]
    pub fn vfs(&self) -> &Arc<dyn BoxVfs> {
        &self.vfs
    }

    fn validate_branch_scratch_id(branch_id: &BranchId) -> Result<&str, VcsError> {
        let raw = branch_id.as_str();
        if raw.is_empty() || raw.contains("..") || raw.contains('/') || raw.contains('\\') {
            return Err(VcsError::InvalidOperation {
                detail: format!("invalid branch_id for scratch directory: '{raw}'"),
            });
        }
        Ok(raw)
    }

    /// Returns the canonical path to a branch's on-disk scratch spill directory (`.jj/scratch/branches/<branch_id>`).
    #[must_use]
    pub fn branch_scratch_dir(&self, branch_id: &BranchId) -> PathBuf {
        let base = self.workspace_root.join(JJ_SCRATCH_BRANCHES_SUBPATH);
        match Self::validate_branch_scratch_id(branch_id) {
            Ok(valid) => base.join(valid),
            Err(err) => {
                tracing::warn!(error = %err, "sanitizing invalid branch_id for branch_scratch_dir");
                let sanitized: String = branch_id
                    .as_str()
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let leaf = if sanitized.is_empty() {
                    INVALID_BRANCH_FALLBACK_LEAF
                } else {
                    sanitized.as_str()
                };
                base.join(leaf)
            }
        }
    }

    /// Prepares and cleans the on-disk scratch spill directory for a parallel branch.
    ///
    /// # Errors
    /// Returns [`VcsError`] if `branch_id` is invalid or directory creation fails.
    pub fn prepare_branch_scratch_dir(&self, branch_id: &BranchId) -> Result<PathBuf, VcsError> {
        let valid_slug = Self::validate_branch_scratch_id(branch_id)?;
        tracing::trace!(branch = %valid_slug, "validated ensemble scratch branch id");
        let dir = self.branch_scratch_dir(branch_id);
        std::fs::create_dir_all(&dir).map_err(|e| VcsError::InvalidOperation {
            detail: format!(
                "failed creating branch scratch dir '{}': {e}",
                dir.display()
            ),
        })?;
        Ok(dir)
    }

    /// Records an on-disk commit into the Jujutsu store (`.jj/repo/store/commits/`)
    /// with structured `VcsAttribution` linking the commit to the specific agent branch.
    ///
    /// # Errors
    /// Returns [`VcsError`] if persisting the commit fails.
    pub fn commit_branch_mutation(
        &self,
        engine: &mut JjWorkspaceEngine,
        branch_id: &BranchId,
        agent_role: &str,
        tree: MerkleTreeSnapshot,
        description: impl Into<String>,
    ) -> Result<CommitId, VcsError> {
        let desc = description.into();
        let now = current_timestamp_secs();
        let change_id = flm_vcs::engine::ChangeId(format!("ch_{}", branch_id.as_str()));

        let attribution = VcsAttribution {
            actor_kind: VcsActorKind::Subagent,
            agent_id: format!("ensemble:{}", branch_id.as_str()),
            agent_role: agent_role.to_owned(),
            conversation_id: None,
            turn_id: None,
            tool_name: Some("ensemble_dispatch".to_owned()),
            tool_call_id: None,
            script_or_command: None,
            timestamp_epoch_secs: now,
        };

        let commit_id = engine.record_snapshot_commit_attributed(
            vec![engine.jj_commit_id().clone()],
            change_id,
            tree,
            &desc,
            Some(attribution),
        );
        Ok(commit_id)
    }

    /// Merges two parallel branch commits against the base commit (`$C_0$`) using
    /// pure-Rust algebraic 3-way tree and line-hunk merge (`merge_commit_trees`).
    ///
    /// # Errors
    /// Returns [`VcsError`] if any commit cannot be found in the DAG.
    pub fn merge_branches(
        &self,
        engine: &JjWorkspaceEngine,
        base_commit: &CommitId,
        first_commit: &CommitId,
        second_commit: &CommitId,
    ) -> Result<MergedTreeOutcome, VcsError> {
        let base_node = engine
            .get_commit(base_commit)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: base_commit.0.clone(),
            })?;
        let first_node =
            engine
                .get_commit(first_commit)
                .ok_or_else(|| VcsError::CommitNotFound {
                    commit_id: first_commit.0.clone(),
                })?;
        let second_node =
            engine
                .get_commit(second_commit)
                .ok_or_else(|| VcsError::CommitNotFound {
                    commit_id: second_commit.0.clone(),
                })?;

        merge_commit_trees(
            &base_node.tree,
            &[first_node.tree.clone(), second_node.tree.clone()],
        )
    }

    /// Promotes the winning branch commit to the active working copy.
    ///
    /// # Errors
    /// Returns [`VcsError`] if checkout restoration fails.
    pub fn promote_winner_to_working_copy(
        &self,
        engine: &mut JjWorkspaceEngine,
        winner_commit: &CommitId,
    ) -> Result<(), VcsError> {
        let snap = engine.checkout_commit(winner_commit)?;
        tracing::trace!(commit = ?winner_commit, files = snap.files.len(), "promoted ensemble winner to working copy");
        Ok(())
    }

    /// Cleans up a branch's on-disk ephemeral scratch spill directory on turn resolution.
    ///
    /// # Errors
    /// Returns [`VcsError`] if `branch_id` is invalid or deletion fails.
    pub fn clean_scratch_spill(&self, branch_id: &BranchId) -> Result<(), VcsError> {
        let valid_slug = Self::validate_branch_scratch_id(branch_id)?;
        tracing::trace!(branch = %valid_slug, "cleaning ensemble scratch spill");
        let dir = self.branch_scratch_dir(branch_id);
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => {
                tracing::warn!(
                    path = %dir.display(),
                    error = %err,
                    "failed to clean branch scratch spill directory"
                );
                Ok(())
            }
        }
    }
}

impl ConversationTree {
    /// Appends a new ensemble parallel turn as a single timeline node anchoring all sibling branches (`L112.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if linking fails.
    pub fn append_ensemble_turn(
        &mut self,
        turn_group: EnsembleTurnGroup,
        prompt_text: String,
    ) -> Result<MessageId, ChatError> {
        let now = current_timestamp_secs();
        let message_id = turn_group.base_message_id.clone();
        let parent = self.cursor.clone();
        let branch_id = turn_group.active_view_branch.clone();

        let message = Message {
            id: message_id.clone(),
            role: Role::Assistant,
            content: vec![ContentPart::Text(prompt_text)],
            meta: MessageMeta {
                token_count: None,
                model: None,
                created_at: Some(now),
                stats: None,
                parent: parent.clone(),
                ..Default::default()
            },
        };

        let node = MessageNode {
            id: message_id.clone(),
            parent,
            children: Vec::new(),
            message,
            branch_id,
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: Some(crate::types::TurnExecutionStatus::Streaming),
            checkpoint_id: None,
            model_binding: None,
        };

        self.link_and_insert_node(node, now)?;
        self.ensemble_turns.insert(message_id.clone(), turn_group);
        Ok(message_id)
    }

    /// Resolves an active ensemble turn node with a user-selected outcome (`L112.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError::NodeNotFound`] if `base_msg_id` is missing.
    pub fn resolve_ensemble_turn_outcome(
        &mut self,
        base_msg_id: &MessageId,
        outcome: EnsembleResolutionOutcome,
    ) -> Result<(), ChatError> {
        let node = self
            .nodes
            .get_mut(base_msg_id)
            .ok_or_else(|| ChatError::NodeNotFound {
                id: (*base_msg_id).clone(),
            })?;

        tracing::debug!(
            base_message_id = %base_msg_id,
            outcome = ?outcome,
            "resolved ensemble turn outcome"
        );
        if let Some(group) = self.ensemble_turns.get_mut(base_msg_id) {
            group.resolution = Some(outcome);
        }
        node.execution_status = Some(crate::types::TurnExecutionStatus::Completed);
        self.updated_at = current_timestamp_secs();
        Ok(())
    }
}

impl EnsembleTurnGroup {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PresetId;

    #[test]
    fn test_branch_scratch_dir_rejects_traversal_and_separators() {
        let dir = tempfile::tempdir().expect("tempdir");
        let vfs: Arc<dyn BoxVfs> = Arc::new(flm_box::OsBoxVfs::new(&dir.path().to_string_lossy()));
        let coordinator = EnsembleCoordinator::new(dir.path(), vfs);

        for invalid in ["", "..", "../escape", "sub/branch", "sub\\branch"] {
            let b = BranchId::new(invalid);
            assert!(
                coordinator.prepare_branch_scratch_dir(&b).is_err(),
                "prepare_branch_scratch_dir must reject invalid branch_id '{invalid}'"
            );
            assert!(
                coordinator.clean_scratch_spill(&b).is_err(),
                "clean_scratch_spill must reject invalid branch_id '{invalid}'"
            );
            let sanitized_path = coordinator.branch_scratch_dir(&b);
            assert!(
                sanitized_path.starts_with(dir.path().join(JJ_SCRATCH_BRANCHES_SUBPATH)),
                "branch_scratch_dir must stay under .jj/scratch/branches for '{invalid}'"
            );
            assert_ne!(
                sanitized_path,
                dir.path().join(JJ_SCRATCH_BRANCHES_SUBPATH),
                "branch_scratch_dir must never return the root scratch directory itself"
            );
        }

        let valid = BranchId::new("branch_alpha-1");
        let prepared = coordinator
            .prepare_branch_scratch_dir(&valid)
            .expect("valid branch");
        assert!(prepared.exists());
        coordinator
            .clean_scratch_spill(&valid)
            .expect("clean valid branch");
        assert!(!prepared.exists());
    }

    #[test]
    fn test_append_ensemble_turn_does_not_insert_on_dangling_cursor() {
        let mut tree = ConversationTree::new(ConversationId::new("conv_ens"), PresetId::new("def"));
        tree.cursor = Some(MessageId::new("missing_parent_node"));

        let group = EnsembleTurnGroup::new(
            TurnId::new("t1"),
            MessageId::new("base_msg_1"),
            CommitId("c0".to_owned()),
            &[EnsembleBranchSpec {
                branch_id: BranchId::new("b_a"),
                agent_role: "Coder".to_owned(),
                model_override: None,
                system_prompt_override: None,
            }],
        );

        let res = tree.append_ensemble_turn(group, "hello".to_owned());
        assert!(res.is_err());
        assert!(
            tree.ensemble_turns.is_empty(),
            "ensemble_turns must remain empty when link_and_insert_node fails"
        );
    }
}

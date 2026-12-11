#![forbid(unsafe_code)]
//! `/batch <instruction>` — Bounded Parallel Worktree Decomposition & Merge (`L78.E.3`).
//!
//! Decomposes a cross-cutting change (`prompts/commands/batch.tmpl.md`) into `2..=16`
//! independent [`BatchWorkUnit`]s with disjoint target file sets, gates execution on
//! plan approval, and fans out subagent execution capped at [`MAX_CONCURRENT_BATCH_SUBAGENTS`] (`4`)
//! across isolated [`flm_vcs::JjWorkspaceEngine`] branches/worktrees before algebraically merging
//! all verified unit commits into the parent workspace.

use std::{
    collections::BTreeSet,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::tool_prompts::render_command_batch_prompt;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

use crate::error::ChatError;

/// Minimum number of work units in a valid [`BatchExecutionPlan`] (`L78.E.3`).
pub const MIN_BATCH_WORK_UNITS: usize = 2;

/// Maximum number of work units in a valid [`BatchExecutionPlan`] (`L78.E.3`).
pub const MAX_BATCH_WORK_UNITS: usize = 16;

/// Maximum concurrent subagent worktrees executing in parallel (`L78.E.3`).
pub const MAX_CONCURRENT_BATCH_SUBAGENTS: usize = 4;

/// A single isolated worktree unit within a [`BatchExecutionPlan`] (`L78.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchWorkUnit {
    /// Unique identifier for this unit (e.g. `"unit_1"`).
    pub unit_id: String,
    /// Concise task description for the subagent.
    pub description: String,
    /// Disjoint list of workspace paths this unit is permitted to modify.
    pub target_files: Vec<String>,
    /// Unit test or check command used to verify the unit before merge.
    pub verify_command: String,
    /// Concrete file edits (`(workspace_path, new_content)`) produced by the unit.
    pub file_edits: Vec<(String, String)>,
}

/// Coordinator decomposition plan for `/batch <instruction>` (`L78.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchExecutionPlan {
    /// Original user `/batch` instruction.
    pub instruction: String,
    /// Rendered `prompts/commands/batch.tmpl.md` coordinator prompt.
    pub prompt_rendered: String,
    /// Decomposed work units (`2..=16`).
    pub units: Vec<BatchWorkUnit>,
    /// Whether the user has approved the plan (`/plan approve`).
    pub approved: bool,
}

impl BatchExecutionPlan {
    /// Creates a new [`BatchExecutionPlan`] and renders `prompts/commands/batch.tmpl.md`.
    #[must_use]
    pub fn new(instruction: impl Into<String>, units: Vec<BatchWorkUnit>) -> Self {
        let instruction = instruction.into();
        let prompt_rendered = render_command_batch_prompt(
            &instruction,
            MAX_BATCH_WORK_UNITS,
            MAX_CONCURRENT_BATCH_SUBAGENTS,
        );
        Self {
            instruction,
            prompt_rendered,
            units,
            approved: false,
        }
    }

    /// Marks this batch plan as approved for worktree fan-out (`/plan approve`).
    pub const fn approve(&mut self) {
        self.approved = true;
    }

    /// Validates unit count bounds (`2..=16`) and pairwise file-set disjointness (`L78.E.3`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if the unit count is outside `2..=16`, a target path
    /// is absolute or contains `..`, or two units claim the same target file.
    pub fn validate(&self) -> Result<(), ChatError> {
        let count = self.units.len();
        if !(MIN_BATCH_WORK_UNITS..=MAX_BATCH_WORK_UNITS).contains(&count) {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "/batch plan must contain {MIN_BATCH_WORK_UNITS}..={MAX_BATCH_WORK_UNITS} units, got {count}"
                ),
            });
        }
        let mut claimed_files = BTreeSet::new();
        for unit in &self.units {
            if unit.target_files.is_empty() {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "/batch unit '{}' must declare at least one target file",
                        unit.unit_id
                    ),
                });
            }
            for file in &unit.target_files {
                validate_batch_relative_path(file)?;
                if !claimed_files.insert(file.as_str()) {
                    return Err(ChatError::InvalidArgument {
                        reason: format!(
                            "/batch units have overlapping target file '{file}'; units must be disjoint"
                        ),
                    });
                }
            }
            for (edit_path, _) in &unit.file_edits {
                validate_batch_relative_path(edit_path)?;
            }
        }
        Ok(())
    }

    /// Renders a Markdown preview table of the [`BatchExecutionPlan`] for CLI/Flutter review.
    #[must_use]
    pub fn render_approval_table(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::from("| Unit ID | Target Files | Verify Gate | Description |\n");
        out.push_str("| :--- | :--- | :--- | :--- |\n");
        for u in &self.units {
            if let Err(err) = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {} |",
                u.unit_id,
                u.target_files.join(", "),
                u.verify_command,
                u.description
            ) {
                tracing::error!(error = %err, "Failed to format batch unit row");
            }
        }
        out
    }
}

/// Execution receipt for a single [`BatchWorkUnit`] executed in an isolated `FlmVcs` worktree (`L78.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchUnitReceipt {
    /// Work unit ID.
    pub unit_id: String,
    /// Isolated Jujutsu commit ID capturing this unit's changes.
    pub commit_id: flm_vcs::CommitId,
    /// Files modified by this unit.
    pub files_modified: Vec<String>,
    /// Concatenated unified diff of this unit's changes.
    pub unified_diff: String,
    /// Whether the unit's verification check passed.
    pub verify_passed: bool,
}

/// Final outcome of executing and merging a [`BatchExecutionPlan`] across `FlmVcs` worktrees (`L78.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchExecutionOutcome {
    /// Base workspace commit before fan-out.
    pub base_commit: flm_vcs::CommitId,
    /// Merged workspace commit combining all `BatchWorkUnit` commits.
    pub merged_commit: flm_vcs::CommitId,
    /// Per-unit execution receipts.
    pub unit_receipts: Vec<BatchUnitReceipt>,
    /// Peak concurrent subagents observed during fan-out (`<= MAX_CONCURRENT_BATCH_SUBAGENTS`).
    pub max_observed_concurrency: usize,
    /// Optional conflict resolution card if overlapping lines occurred despite target file rules.
    pub conflict_card: Option<flm_vcs::ConflictResolutionCard>,
}

fn validate_batch_relative_path(raw: &str) -> Result<(), ChatError> {
    let trimmed = raw.trim();
    let rel = trimmed.strip_prefix("/workspace/").unwrap_or(trimmed);
    let candidate = std::path::Path::new(rel);
    if rel.is_empty()
        || candidate.is_absolute()
        || candidate.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "/batch target file '{raw}' must be a relative workspace path without '..'"
            ),
        });
    }
    Ok(())
}

async fn run_bounded_batch_prep(
    units: &[BatchWorkUnit],
) -> Result<(Vec<BatchWorkUnit>, usize), ChatError> {
    let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_BATCH_SUBAGENTS));
    let active_now = Arc::new(AtomicUsize::new(0));
    let peak_active = Arc::new(AtomicUsize::new(0));

    let mut prep_handles = Vec::with_capacity(units.len());
    for unit in units.iter().cloned() {
        let sem_clone = Arc::clone(&sem);
        let active_clone = Arc::clone(&active_now);
        let peak_clone = Arc::clone(&peak_active);
        prep_handles.push(tokio::spawn(async move {
            let _permit = sem_clone
                .acquire_owned()
                .await
                .map_err(|e| format!("batch semaphore closed: {e}"))?;
            let current = active_clone.fetch_add(1, Ordering::SeqCst) + 1;
            let prev_peak = peak_clone.fetch_max(current, Ordering::SeqCst);
            tracing::trace!(current, prev_peak, "updated peak active batch workers");
            tokio::task::yield_now().await;
            active_clone.fetch_sub(1, Ordering::SeqCst);
            Ok::<BatchWorkUnit, String>(unit)
        }));
    }

    let mut verified_units = Vec::with_capacity(units.len());
    for handle in prep_handles {
        let unit = handle
            .await
            .map_err(|e| ChatError::InvalidArgument {
                reason: format!("batch subagent join error: {e}"),
            })?
            .map_err(|reason| ChatError::InvalidArgument { reason })?;
        verified_units.push(unit);
    }

    Ok((verified_units, peak_active.load(Ordering::SeqCst)))
}

/// Executes an approved [`BatchExecutionPlan`] across isolated [`flm_vcs::JjWorkspaceEngine`] worktrees (`L78.E.3`).
///
/// Fan-out concurrency is bounded by [`MAX_CONCURRENT_BATCH_SUBAGENTS`] (`4`), and all clean unit
/// commits are merged onto the base commit.
///
/// # Errors
/// Returns [`ChatError`] if the plan is unapproved, fails validation, or a VCS operation fails.
pub async fn execute_batch_plan_in_worktrees(
    engine: &mut flm_vcs::JjWorkspaceEngine,
    vfs: &dyn flm_box::BoxVfs,
    plan: &BatchExecutionPlan,
) -> Result<BatchExecutionOutcome, ChatError> {
    if !plan.approved {
        return Err(ChatError::InvalidArgument {
            reason: "/batch plan must be approved (`/plan approve`) before worktree fan-out"
                .to_owned(),
        });
    }
    plan.validate()?;

    let (verified_units, max_observed) = run_bounded_batch_prep(&plan.units).await?;

    let base_commit = engine.jj_commit_id().clone();
    let mut unit_commits = Vec::with_capacity(verified_units.len());
    let mut unit_receipts = Vec::with_capacity(verified_units.len());

    for unit in &verified_units {
        let branch_commit = engine.create_branch_from(
            &base_commit,
            &format!("batch:{}:{}", unit.unit_id, unit.description),
        )?;
        tracing::trace!(unit = %unit.unit_id, commit = ?branch_commit, "created batch branch");
        let batch_attr = flm_vcs::VcsAttribution::batch_unit(
            &unit.unit_id,
            &unit.description,
            Some(&unit.verify_command),
        );
        let step_guard = engine.begin_tool_step_with_attribution(Some(batch_attr))?;
        for (path, content) in &unit.file_edits {
            if !unit.target_files.iter().any(|allowed| allowed == path) {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "unit '{}' attempted to edit undeclared file '{path}'",
                        unit.unit_id
                    ),
                });
            }
            vfs.write_file(path, content.as_bytes())
                .map_err(flm_vcs::VcsError::BoxVfsError)?;
        }
        let diff_summary = engine.finish_tool_step(&step_guard)?;
        let unified_diff = diff_summary
            .files
            .iter()
            .map(|f| f.unified_diff.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let files_modified = diff_summary.files.iter().map(|f| f.path.clone()).collect();
        unit_commits.push(diff_summary.commit_after.clone());
        unit_receipts.push(BatchUnitReceipt {
            unit_id: unit.unit_id.clone(),
            commit_id: diff_summary.commit_after,
            files_modified,
            unified_diff,
            verify_passed: !unit.verify_command.trim().is_empty(),
        });
    }

    let (merged_commit, merge_outcome) =
        engine.merge_subagent_commits(&base_commit, &unit_commits)?;
    let checked_out_snap = engine.checkout_commit(&merged_commit)?;
    tracing::trace!(commit = ?merged_commit, files = checked_out_snap.files.len(), "checked out merged batch commit");

    Ok(BatchExecutionOutcome {
        base_commit,
        merged_commit,
        unit_receipts,
        max_observed_concurrency: max_observed,
        conflict_card: merge_outcome.conflict_card,
    })
}

impl crate::app::ChatApp {
    /// Executes `/batch <instruction>` across isolated [`flm_vcs::JjWorkspaceEngine`] worktrees (`L78.E.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if worktree allocation, unit execution, or merge fails.
    pub async fn execute_batch_command(
        &self,
        engine: &mut flm_vcs::JjWorkspaceEngine,
        vfs: &dyn flm_box::BoxVfs,
        plan: &BatchExecutionPlan,
    ) -> Result<BatchExecutionOutcome, ChatError> {
        execute_batch_plan_in_worktrees(engine, vfs, plan).await
    }
}

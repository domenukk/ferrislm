#![forbid(unsafe_code)]
//! Bidirectional `/undo` (`Ctrl+X U`) and `/redo` (`Ctrl+X R`) with [`TurnVcsGuard`],
//! [`RedoStack`], and per-turn [`TurnDiffSummary`] (`L130.C.1`).

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

pub use flm_vcs::TurnVcsGuard;
use flm_vcs::{
    ChangeId, CommitId, DiffFileStatus, JjWorkspaceEngine, OperationId, WorkspaceDiffSummary,
    diff_merkle_trees,
};
use serde::{Deserialize, Serialize};

use crate::{
    app::ChatApp,
    error::ChatError,
    tree::ConversationTree,
    types::{ConversationId, MessageId, current_timestamp_secs},
};

/// Maximum number of undo/redo frames retained per conversation in [`RedoStack`].
pub const MAX_REDO_STACK_DEPTH: usize = 64;

/// Direction of a bidirectional `/undo` or `/redo` workspace + conversation operation (`L130.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UndoRedoDirection {
    /// `/undo` (`Ctrl+X U`): rewinds cursor and restores `commit_before` on disk.
    Undo,
    /// `/redo` (`Ctrl+X R`): advances cursor and restores `commit_after` on disk.
    Redo,
}

/// Per-file diff statistics inside a [`TurnDiffSummary`] (`L130.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnDiffFileStat {
    /// Workspace-relative file path.
    pub path: String,
    /// Change classification (`Added`, `Modified`, `Deleted`).
    pub status: DiffFileStatus,
    /// Count of inserted lines (`+`).
    pub lines_added: usize,
    /// Count of deleted lines (`-`).
    pub lines_removed: usize,
    /// Unified diff patch text for this file.
    pub unified_diff: String,
}

/// Structured per-turn workspace diff summary recorded by [`TurnVcsGuard`] (`L130.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnDiffSummary {
    /// Turn message node ID associated with this diff summary, if bound.
    pub turn_node_id: Option<MessageId>,
    /// Operation ID recorded before the turn began (`TurnVcsGuard::op_before`).
    pub op_before: OperationId,
    /// Operation ID recorded after the turn completed.
    pub op_after: OperationId,
    /// Pre-turn working copy commit ID (`TurnVcsGuard::commit_before`).
    pub commit_before: CommitId,
    /// Post-turn working copy commit ID.
    pub commit_after: CommitId,
    /// Logical Jujutsu change ID for the turn.
    pub change_id: ChangeId,
    /// Per-file change breakdown.
    pub files: Vec<TurnDiffFileStat>,
    /// Total lines inserted across all modified files.
    pub total_lines_added: usize,
    /// Total lines removed across all modified files.
    pub total_lines_removed: usize,
}

impl TurnDiffSummary {
    /// Builds a [`TurnDiffSummary`] from a [`flm_vcs::WorkspaceDiffSummary`] emitted by [`JjWorkspaceEngine::finish_tool_step`].
    #[must_use]
    pub fn from_workspace_diff(
        turn_node_id: Option<MessageId>,
        diff: &WorkspaceDiffSummary,
    ) -> Self {
        let mut total_lines_added = 0_usize;
        let mut total_lines_removed = 0_usize;
        let mut files = Vec::with_capacity(diff.files.len());
        for entry in &diff.files {
            total_lines_added = total_lines_added.saturating_add(entry.lines_added);
            total_lines_removed = total_lines_removed.saturating_add(entry.lines_removed);
            files.push(TurnDiffFileStat {
                path: entry.path.clone(),
                status: entry.status,
                lines_added: entry.lines_added,
                lines_removed: entry.lines_removed,
                unified_diff: entry.unified_diff.clone(),
            });
        }
        Self {
            turn_node_id,
            op_before: diff.op_before.clone(),
            op_after: diff.op_after.clone(),
            commit_before: diff.commit_before.clone(),
            commit_after: diff.commit_after.clone(),
            change_id: diff.change_id.clone(),
            files,
            total_lines_added,
            total_lines_removed,
        }
    }

    /// Completes a [`TurnVcsGuard`] on `engine` and returns the resulting [`TurnDiffSummary`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if snapshotting the working copy fails.
    pub fn from_engine_guard(
        engine: &mut JjWorkspaceEngine,
        guard: &TurnVcsGuard,
        turn_node_id: Option<MessageId>,
    ) -> Result<Self, ChatError> {
        let ws_diff = engine.finish_tool_step(guard)?;
        Ok(Self::from_workspace_diff(turn_node_id, &ws_diff))
    }

    /// Returns the list of workspace-relative file paths touched in this turn.
    #[must_use]
    pub fn modified_paths(&self) -> Vec<String> {
        self.files.iter().map(|f| f.path.clone()).collect()
    }

    /// Formats a concise human-readable diff badge (`"+12 -4 across 2 files"`).
    #[must_use]
    pub fn format_badge(&self) -> String {
        if self.files.is_empty() {
            return "0 files changed".to_owned();
        }
        let file_labels: Vec<String> = self
            .files
            .iter()
            .map(|f| {
                let tag = match f.status {
                    DiffFileStatus::Added => "[+]",
                    DiffFileStatus::Modified => "[M]",
                    DiffFileStatus::Deleted => "[-]",
                };
                format!("{} {}", f.path, tag)
            })
            .collect();
        format!(
            "+{} -{} across {} file(s) ({})",
            self.total_lines_added,
            self.total_lines_removed,
            self.files.len(),
            file_labels.join(", ")
        )
    }
}

/// Frame stored on [`RedoStack`] when a turn is undone via `/undo` (`Ctrl+X U`) (`L130.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedoEntry {
    /// Conversation identifier.
    pub conversation_id: ConversationId,
    /// Cursor node ID that was active before `/undo` and will be restored on `/redo`.
    pub redo_cursor: MessageId,
    /// Cursor node ID after `/undo` rewound the turn.
    pub undo_cursor: Option<MessageId>,
    /// Number of conversation nodes stepped back during `/undo`.
    pub message_count: usize,
    /// Pre-turn [`TurnVcsGuard`] snapshot sandwich state, if VCS was active.
    pub guard: Option<TurnVcsGuard>,
    /// Per-turn [`TurnDiffSummary`] describing the files rolled back on `/undo` and restored on `/redo`.
    pub diff_summary: Option<TurnDiffSummary>,
}

/// Bidirectional per-session undo/redo stack pairing [`ConversationTree`] cursors with [`TurnVcsGuard`]
/// and [`TurnDiffSummary`] snapshots (`L130.C.1`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RedoStack {
    /// Stack of undone turns available to `/redo` (`Ctrl+X R`), ordered oldest to newest.
    redo_entries: Vec<RedoEntry>,
    /// Recorded [`TurnDiffSummary`] entries indexed by turn cursor [`MessageId`] (plus a fallback stack).
    recorded_turn_diffs: Vec<(Option<MessageId>, TurnVcsGuard, TurnDiffSummary)>,
}

impl RedoStack {
    /// Creates an empty [`RedoStack`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a completed turn's [`TurnVcsGuard`] and [`TurnDiffSummary`], clearing any stale redo frames
    /// because history has branched forward from the current cursor.
    ///
    /// When multiple tool steps execute within the same assistant turn (`turn_node_id`), coalesces
    /// with the existing turn entry so `guard.commit_before` always points to the working-copy
    /// commit prior to the turn's first tool call.
    pub fn record_turn_completion(
        &mut self,
        turn_node_id: Option<MessageId>,
        guard: TurnVcsGuard,
        mut diff_summary: TurnDiffSummary,
    ) {
        self.redo_entries.clear();
        if let Some(ref nid) = turn_node_id
            && let Some(pos) = self
                .recorded_turn_diffs
                .iter()
                .rposition(|(existing_nid, _, _)| existing_nid.as_ref() == Some(nid))
            && let Some((_, existing_guard, existing_diff)) = self.recorded_turn_diffs.get_mut(pos)
        {
            diff_summary.op_before = existing_guard.op_before.clone();
            diff_summary.commit_before = existing_guard.commit_before.clone();
            diff_summary.total_lines_added = existing_diff
                .total_lines_added
                .saturating_add(diff_summary.total_lines_added);
            diff_summary.total_lines_removed = existing_diff
                .total_lines_removed
                .saturating_add(diff_summary.total_lines_removed);
            for new_file in diff_summary.files {
                if let Some(existing_file) = existing_diff
                    .files
                    .iter_mut()
                    .find(|f| f.path == new_file.path)
                {
                    existing_file.lines_added = existing_file
                        .lines_added
                        .saturating_add(new_file.lines_added);
                    existing_file.lines_removed = existing_file
                        .lines_removed
                        .saturating_add(new_file.lines_removed);
                    existing_file.unified_diff = new_file.unified_diff;
                } else {
                    existing_diff.files.push(new_file);
                }
            }
            existing_diff.op_after = diff_summary.op_after;
            existing_diff.commit_after = diff_summary.commit_after;
            return;
        }
        if self.recorded_turn_diffs.len() >= MAX_REDO_STACK_DEPTH {
            self.recorded_turn_diffs.remove(0);
        }
        self.recorded_turn_diffs
            .push((turn_node_id, guard, diff_summary));
    }

    /// Clones ancestor turn diffs matching `valid_nodes` for a forked child conversation.
    #[must_use]
    pub fn clone_for_forked_nodes(
        &self,
        valid_nodes: &HashMap<MessageId, crate::tree::MessageNode>,
    ) -> Self {
        let recorded_turn_diffs = self
            .recorded_turn_diffs
            .iter()
            .filter(|(nid_opt, _, _)| {
                nid_opt
                    .as_ref()
                    .is_some_and(|nid| valid_nodes.contains_key(nid))
            })
            .cloned()
            .collect();
        Self {
            redo_entries: Vec::new(),
            recorded_turn_diffs,
        }
    }

    /// Pushes a [`RedoEntry`] onto the redo stack when `/undo` executes.
    pub fn push_redo(&mut self, entry: RedoEntry) {
        if self.redo_entries.len() >= MAX_REDO_STACK_DEPTH {
            self.redo_entries.remove(0);
        }
        self.redo_entries.push(entry);
    }

    /// Pops the most recently undone [`RedoEntry`] for `/redo` (`Ctrl+X R`).
    pub fn pop_redo(&mut self) -> Option<RedoEntry> {
        let entry = self.redo_entries.pop()?;
        if let (Some(guard), Some(diff)) = (entry.guard.clone(), entry.diff_summary.clone()) {
            self.recorded_turn_diffs
                .push((Some(entry.redo_cursor.clone()), guard, diff));
        }
        Some(entry)
    }

    /// Peeks the top [`RedoEntry`] without removing it.
    #[must_use]
    pub fn peek_redo(&self) -> Option<&RedoEntry> {
        self.redo_entries.last()
    }

    /// Returns the number of turns currently available to `/redo`.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.redo_entries.len()
    }

    /// Returns `true` if there are no undone turns waiting for `/redo`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.redo_entries.is_empty()
    }

    /// Clears all pending `/redo` frames (called when a new user prompt is submitted after `/undo`).
    pub fn clear_redo(&mut self) {
        self.redo_entries.clear();
    }

    /// Finds and removes the most recent recorded `(TurnVcsGuard, TurnDiffSummary)` matching `cursor_id`
    /// (or the latest recorded turn diff if `cursor_id` was not explicitly tagged).
    pub fn take_recorded_diff_for_cursor(
        &mut self,
        cursor_id: &MessageId,
    ) -> Option<(TurnVcsGuard, TurnDiffSummary)> {
        if let Some(pos) = self
            .recorded_turn_diffs
            .iter()
            .rposition(|(nid, _, _)| nid.as_ref() == Some(cursor_id))
        {
            let (_, g, d) = self.recorded_turn_diffs.remove(pos);
            return Some((g, d));
        }
        self.recorded_turn_diffs.pop().map(|(_, g, d)| (g, d))
    }

    /// Looks up the latest [`TurnDiffSummary`] without removing it.
    #[must_use]
    pub fn latest_diff_summary(&self) -> Option<&TurnDiffSummary> {
        self.recorded_turn_diffs
            .last()
            .map(|(_, _, d)| d)
            .or_else(|| {
                self.redo_entries
                    .last()
                    .and_then(|e| e.diff_summary.as_ref())
            })
    }
}

/// Structured outcome of executing [`execute_vcs_undo`] or [`execute_vcs_redo`] (`L130.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoRedoOutcome {
    /// Whether this was an `Undo` or `Redo` step.
    pub direction: UndoRedoDirection,
    /// Resulting active cursor in [`ConversationTree`].
    pub new_cursor: Option<MessageId>,
    /// Number of conversation nodes traversed.
    pub message_count: usize,
    /// Commit ID materialized in the workspace (`commit_before` on Undo, `commit_after` on Redo).
    pub restored_commit_id: Option<CommitId>,
    /// Associated [`TurnVcsGuard`], if present.
    pub guard: Option<TurnVcsGuard>,
    /// Associated [`TurnDiffSummary`], if present.
    pub diff_summary: Option<TurnDiffSummary>,
    /// Remaining depth of [`RedoStack`] after this operation.
    pub redo_stack_depth: usize,
}

impl UndoRedoOutcome {
    /// Formats a concise user-facing summary message for CLI and Flutter transcript display.
    #[must_use]
    pub fn format_message(&self) -> String {
        let verb = match self.direction {
            UndoRedoDirection::Undo => "Undid",
            UndoRedoDirection::Redo => "Redid",
        };
        match (&self.restored_commit_id, &self.diff_summary) {
            (Some(cid), Some(diff)) => format!(
                "{verb} {} turn(s); restored workspace commit {} ({})",
                self.message_count,
                cid.as_str(),
                diff.format_badge()
            ),
            (Some(cid), None) => format!(
                "{verb} {} turn(s); restored workspace commit {}",
                self.message_count,
                cid.as_str()
            ),
            (None, Some(diff)) => format!(
                "{verb} {} turn(s) ({})",
                self.message_count,
                diff.format_badge()
            ),
            (None, None) => format!("{verb} {} turn(s).", self.message_count),
        }
    }
}

fn synthesize_vcs_diff_from_engine(
    tree: &ConversationTree,
    cursor_id: &MessageId,
    engine: &JjWorkspaceEngine,
) -> Option<(TurnVcsGuard, TurnDiffSummary)> {
    let node_commit_str = tree
        .nodes
        .get(cursor_id)
        .and_then(|n| n.message.meta.jj_commit_id.clone());
    let commit_after = if let Some(cid) = node_commit_str {
        CommitId(cid)
    } else {
        let head = engine.current_lineage().jj_commit_id;
        let head_owned_by_other_node = tree.nodes.iter().any(|(nid, node)| {
            nid != cursor_id && node.message.meta.jj_commit_id.as_deref() == Some(head.as_str())
        });
        if head_owned_by_other_node {
            return None;
        }
        head
    };
    let after_node = engine.get_commit(&commit_after)?;
    if after_node.parents.is_empty() {
        return None;
    }
    let commit_before = after_node.parents.first()?.clone();
    let before_node = engine.get_commit(&commit_before)?;
    let file_diffs = diff_merkle_trees(&before_node.tree, &after_node.tree);
    let lineage = engine.current_lineage();
    let guard = TurnVcsGuard {
        op_before: OperationId(flm_vcs::ROOT_OPERATION_ID_HEX.to_owned()),
        commit_before: commit_before.clone(),
        change_id: after_node.change_id.clone(),
        attribution: after_node.attribution.clone(),
    };
    let ws_diff = WorkspaceDiffSummary {
        op_before: guard.op_before.clone(),
        op_after: lineage.jj_op_id,
        commit_before,
        commit_after,
        change_id: after_node.change_id.clone(),
        files: file_diffs,
        attribution: after_node.attribution.clone(),
    };
    let summary = TurnDiffSummary::from_workspace_diff(Some(cursor_id.clone()), &ws_diff);
    Some((guard, summary))
}

/// Executes a bidirectional `/undo` (`Ctrl+X U`) step over `tree`, optional `vcs_engine`, and `redo_stack` (`L130.C.1`).
///
/// Rewinds `tree.cursor` by one turn, restores `commit_before` on `vcs_engine`, and pushes a [`RedoEntry`]
/// onto `redo_stack` so `/redo` (`Ctrl+X R`) can re-apply both the conversation node and workspace files.
///
/// # Errors
/// Returns [`ChatError`] if `vcs_engine` fails to restore the pre-turn commit.
pub fn execute_vcs_undo(
    conv_id: &ConversationId,
    tree: &mut ConversationTree,
    vcs_engine: Option<&mut JjWorkspaceEngine>,
    redo_stack: &mut RedoStack,
) -> Result<UndoRedoOutcome, ChatError> {
    let Some(cursor_id) = tree.cursor.clone() else {
        return Ok(UndoRedoOutcome {
            direction: UndoRedoDirection::Undo,
            new_cursor: None,
            message_count: 0,
            restored_commit_id: None,
            guard: None,
            diff_summary: None,
            redo_stack_depth: redo_stack.len(),
        });
    };

    let (parent_cursor, stepped_nodes) = tree.step_cursor_back_turns(Some(&cursor_id), 1);
    let message_count = stepped_nodes.max(1);
    let recorded = redo_stack
        .take_recorded_diff_for_cursor(&cursor_id)
        .or_else(|| {
            vcs_engine
                .as_deref()
                .and_then(|eng| synthesize_vcs_diff_from_engine(tree, &cursor_id, eng))
        });

    let (restored_commit_id, guard_opt, diff_opt) = if let Some((guard, diff_summary)) = recorded {
        let restored = if let Some(eng) = vcs_engine {
            eng.restore_working_copy(&guard.commit_before)?;
            Some(guard.commit_before.clone())
        } else {
            None
        };
        (restored, Some(guard), Some(diff_summary))
    } else {
        (None, None, None)
    };

    tree.cursor.clone_from(&parent_cursor);
    tree.updated_at = current_timestamp_secs();

    redo_stack.push_redo(RedoEntry {
        conversation_id: conv_id.clone(),
        redo_cursor: cursor_id,
        undo_cursor: parent_cursor.clone(),
        message_count,
        guard: guard_opt.clone(),
        diff_summary: diff_opt.clone(),
    });

    Ok(UndoRedoOutcome {
        direction: UndoRedoDirection::Undo,
        new_cursor: parent_cursor,
        message_count,
        restored_commit_id,
        guard: guard_opt,
        diff_summary: diff_opt,
        redo_stack_depth: redo_stack.len(),
    })
}

/// Executes a bidirectional `/redo` (`Ctrl+X R`) step over `tree`, optional `vcs_engine`, and `redo_stack` (`L130.C.1`).
///
/// Pops the latest [`RedoEntry`] from `redo_stack`, advances `tree.cursor` back to `entry.redo_cursor`,
/// and materializes `diff_summary.commit_after` on disk via `vcs_engine`.
///
/// # Errors
/// Returns [`ChatError`] if `redo_stack` is empty or `vcs_engine` fails to restore `commit_after`.
pub fn execute_vcs_redo(
    tree: &mut ConversationTree,
    vcs_engine: Option<&mut JjWorkspaceEngine>,
    redo_stack: &mut RedoStack,
) -> Result<UndoRedoOutcome, ChatError> {
    let entry = redo_stack
        .pop_redo()
        .ok_or_else(|| ChatError::InvalidArgument {
            reason: "Nothing to redo: RedoStack is empty for this conversation".to_owned(),
        })?;

    if !tree.nodes.contains_key(&entry.redo_cursor) {
        return Err(ChatError::MessageNotFound {
            id: entry.redo_cursor,
        });
    }

    let restored_commit_id =
        if let (Some(eng), Some(diff)) = (vcs_engine, entry.diff_summary.as_ref()) {
            eng.restore_working_copy(&diff.commit_after)?;
            Some(diff.commit_after.clone())
        } else {
            None
        };

    tree.cursor = Some(entry.redo_cursor.clone());
    tree.updated_at = current_timestamp_secs();

    Ok(UndoRedoOutcome {
        direction: UndoRedoDirection::Redo,
        new_cursor: Some(entry.redo_cursor),
        message_count: entry.message_count,
        restored_commit_id,
        guard: entry.guard,
        diff_summary: entry.diff_summary,
        redo_stack_depth: redo_stack.len(),
    })
}

fn global_redo_stacks() -> &'static Mutex<HashMap<ConversationId, RedoStack>> {
    static STACKS: OnceLock<Mutex<HashMap<ConversationId, RedoStack>>> = OnceLock::new();
    STACKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Accesses or mutates the process-wide [`RedoStack`] for `conv_id`.
pub fn with_conversation_redo_stack<R>(
    conv_id: &ConversationId,
    f: impl FnOnce(&mut RedoStack) -> R,
) -> R {
    let mut guard = match global_redo_stacks().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let out = f(guard.entry(conv_id.clone()).or_default());
    drop(guard);
    out
}

impl ChatApp {
    /// Begins a 4-phase [`TurnVcsGuard`] snapshot sandwich on the attached [`JjWorkspaceEngine`], if any (`L130.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if snapshotting the working copy fails.
    pub async fn begin_turn_vcs_guard(&self) -> Result<Option<TurnVcsGuard>, ChatError> {
        let mut vcs_guard = self.inner.workspace_vcs.write().await;
        let res = match vcs_guard.as_mut() {
            Some(engine) => Ok(Some(engine.begin_tool_step()?)),
            None => Ok(None),
        };
        drop(vcs_guard);
        res
    }

    /// Finishes a [`TurnVcsGuard`] snapshot sandwich on the attached [`JjWorkspaceEngine`], computes
    /// the [`TurnDiffSummary`], and records it in the conversation's [`RedoStack`] (`L130.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if no VCS engine is attached or snapshotting fails.
    pub async fn finish_turn_vcs_guard(
        &self,
        conv_id: &ConversationId,
        guard: &TurnVcsGuard,
        turn_node_id: Option<MessageId>,
    ) -> Result<TurnDiffSummary, ChatError> {
        let mut vcs_guard = self.inner.workspace_vcs.write().await;
        let engine = vcs_guard.as_mut().ok_or_else(|| ChatError::Vcs {
            details: "no workspace VCS engine attached".to_owned(),
        })?;
        let summary = TurnDiffSummary::from_engine_guard(engine, guard, turn_node_id.clone())?;
        drop(vcs_guard);
        with_conversation_redo_stack(conv_id, |stack| {
            stack.record_turn_completion(turn_node_id, guard.clone(), summary.clone());
        });
        Ok(summary)
    }

    /// Returns the number of undone turns currently available to `/redo` for `conv_id`.
    #[must_use]
    pub fn redo_stack_depth(&self, conv_id: &ConversationId) -> usize {
        with_conversation_redo_stack(conv_id, |stack| stack.len())
    }

    /// Returns the most recent [`TurnDiffSummary`] recorded for `conv_id`.
    #[must_use]
    pub fn latest_turn_diff_summary(&self, conv_id: &ConversationId) -> Option<TurnDiffSummary> {
        with_conversation_redo_stack(conv_id, |stack| stack.latest_diff_summary().cloned())
    }

    /// Stops any in-flight turn on `conv_id` and either clears (`clear_queue = true`) or pauses
    /// (`clear_queue = false`) the conversation's [`crate::queue::TurnQueueController`] so queued
    /// prompts do not race or auto-fire onto a rolled-back trajectory.
    pub(crate) async fn prepare_conversation_for_rollback(
        &self,
        conv_id: &ConversationId,
        clear_queue: bool,
    ) {
        let cancelled_prefill = self.cancel_speculative_prefill(conv_id);
        tracing::trace!(cancelled_prefill, conv = %conv_id, "cancelled speculative prefill");
        let active_turn = {
            let runs = self.inner.active_runs.lock().await;
            let mut found = None;
            for h in runs.values() {
                if h.snapshot.read().await.spec.conversation == *conv_id {
                    found = Some(h.turn_id.clone());
                    break;
                }
            }
            drop(runs);
            found
        };
        if let Some(turn_id) = active_turn
            && let Err(err) = self.stop(turn_id).await
        {
            tracing::debug!(error = %err, "stopping active turn during rollback preparation");
        }
        if clear_queue {
            self.clear_queue(conv_id).await;
            with_conversation_redo_stack(conv_id, |stack| {
                *stack = RedoStack::new();
            });
        } else {
            let has_queued = self
                .inner
                .queues
                .lock()
                .await
                .get(conv_id)
                .is_some_and(|q| !q.is_empty());
            if has_queued {
                self.pause_queue(conv_id, false).await;
            }
        }
    }

    /// Executes `/undo` (`Ctrl+X U`) for `conv_id`, rewinding both the [`ConversationTree`] cursor
    /// and the attached [`JjWorkspaceEngine`] working copy while pushing a [`RedoEntry`] onto [`RedoStack`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if conversation lookup, VCS restore, or tree persistence fails.
    pub async fn undo_turn_with_vcs(
        &self,
        conv_id: &ConversationId,
    ) -> Result<UndoRedoOutcome, ChatError> {
        self.prepare_conversation_for_rollback(conv_id, false).await;
        let mut tree = self.get_conversation(conv_id).await?;
        let outcome = {
            let mut vcs_guard = self.inner.workspace_vcs.write().await;
            with_conversation_redo_stack(conv_id, |stack| {
                execute_vcs_undo(conv_id, &mut tree, vcs_guard.as_mut(), stack)
            })?
        };
        if outcome.message_count > 0 {
            self.save_tree(conv_id, tree, Vec::new()).await?;
        }
        Ok(outcome)
    }

    /// Executes `/redo` (`Ctrl+X R`) for `conv_id`, popping [`RedoStack`] and restoring both the
    /// [`ConversationTree`] cursor and the attached [`JjWorkspaceEngine`] working copy (`commit_after`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the [`RedoStack`] is empty, VCS restore fails, or tree persistence fails.
    pub async fn redo_turn_with_vcs(
        &self,
        conv_id: &ConversationId,
    ) -> Result<UndoRedoOutcome, ChatError> {
        self.prepare_conversation_for_rollback(conv_id, false).await;
        let mut tree = self.get_conversation(conv_id).await?;
        let outcome = {
            let mut vcs_guard = self.inner.workspace_vcs.write().await;
            with_conversation_redo_stack(conv_id, |stack| {
                execute_vcs_redo(&mut tree, vcs_guard.as_mut(), stack)
            })?
        };
        self.save_tree(conv_id, tree, Vec::new()).await?;
        Ok(outcome)
    }
}

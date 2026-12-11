#![forbid(unsafe_code)]
//! 4-Way Workspace & Trajectory Rewind (`/rewind`, `/checkpoint`, `/undo`) (`L78.C.1`).
//!
//! Unifies [`ConversationTree`] with [`flm_vcs::WorkspaceCheckpointStore`] to support:
//! 1. [`RewindMode::CodeAndConversation`]
//! 2. [`RewindMode::ConversationOnly`]
//! 3. [`RewindMode::CodeOnly`]
//! 4. [`RewindMode::SummarizeRange`] (`FromHere` | `UpToHere` with optional `focus_instructions`)

use std::path::Path;

use flm_agent::{BookmarkStore, ContentPart, Message, MessageMeta, Role};
use flm_vcs::{CheckpointId, WorkspaceCheckpointStore, is_mutating_tool};
use serde::{Deserialize, Serialize};

use crate::{
    error::ChatError,
    tree::{ConversationTree, MessageNode},
    types::{MessageId, TurnExecutionStatus, current_timestamp_secs},
};

/// Direction for [`RewindMode::SummarizeRange`] partial history compaction (`L78.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SummarizeDirection {
    /// Compact turns from `target_node..=cursor` into a summary node at `target_node`.
    FromHere,
    /// Compact turns from `root..=target_node` into the Zone 1b rolling summary.
    UpToHere,
}

/// 4-way workspace & trajectory rewind mode (`L78.C.1`, `L83.H.1`, `agent_command_capabilities.md` §4.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RewindMode {
    /// 1. Restore both workspace files (`FlmVcs`) and `ConversationTree` cursor + `RadixKvCache` prefix.
    CodeAndConversation,
    /// Alias of [`Self::CodeAndConversation`] matching `/rewind [N] both` (`L83.H.1`).
    Both,
    /// 2. Restore `ConversationTree` cursor only; keep working tree file edits intact.
    ConversationOnly,
    /// 3. Restore workspace files (`FlmVcs`) only; keep conversation history and inject a
    ///    `Role::System` `<system_note>` observation noting that file changes from the reverted turns were rolled back.
    CodeOnly,
    /// 4a. Compact turns from `target_node..=cursor` into a summary node at `target_node` (`L83.H.1`).
    SummarizeFromHere,
    /// 4b. Targeted range compaction (`SummarizeFromHere` or `SummarizeUpToHere`) preserving bookmarks.
    SummarizeRange {
        /// Direction of partial compaction relative to `target_node_id`.
        direction: SummarizeDirection,
        /// Optional focus instructions guiding what details to retain verbatim.
        focus_instructions: Option<String>,
    },
}

impl RewindMode {
    /// Canonical mode string (`"conversation"`, `"code"`, `"both"`, `"summarize"`).
    #[must_use]
    pub const fn as_mode_str(&self) -> &'static str {
        match self {
            Self::ConversationOnly => "conversation",
            Self::CodeOnly => "code",
            Self::CodeAndConversation | Self::Both => "both",
            Self::SummarizeFromHere | Self::SummarizeRange { .. } => "summarize",
        }
    }
}

impl From<flm_agent::commands::RewindMode> for RewindMode {
    fn from(mode: flm_agent::commands::RewindMode) -> Self {
        match mode {
            flm_agent::commands::RewindMode::ConversationOnly => Self::ConversationOnly,
            flm_agent::commands::RewindMode::CodeOnly => Self::CodeOnly,
            flm_agent::commands::RewindMode::Both => Self::Both,
            flm_agent::commands::RewindMode::SummarizeFromHere => Self::SummarizeFromHere,
        }
    }
}

/// Prefix marker used to embed lossless [`RewindOutcome`] metadata in `SlashCommandOutcome::Message`.
pub const REWIND_OUTCOME_MARKER_PREFIX: &str = "<!-- flm_rewind_outcome:";
/// Suffix marker closing the embedded [`RewindOutcome`] metadata comment.
pub const REWIND_OUTCOME_MARKER_SUFFIX: &str = " -->\n";

/// Serializable wire envelope for [`RewindOutcome`] (`L83.H.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewindOutcomeEnvelope {
    /// Canonical mode (`"conversation"`, `"code"`, `"both"`, `"summarize"`).
    pub mode: String,
    /// Number of turns rewound.
    pub turns: usize,
    /// New active cursor message ID, if any.
    pub new_cursor: Option<String>,
    /// Restored workspace checkpoint ID hex, if any.
    pub restored_checkpoint_id: Option<String>,
    /// Restored relative file paths.
    pub restored_files: Vec<String>,
    /// User-facing summary text.
    pub summary: String,
}

/// Structured outcome of executing a [`RewindMode`] operation (`L78.C.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewindOutcome {
    /// Applied rewind mode.
    pub mode: RewindMode,
    /// Resulting active cursor in [`ConversationTree`].
    pub new_cursor: Option<MessageId>,
    /// Checkpoint ID restored on disk, if any (`CodeAndConversation` or `CodeOnly`).
    pub restored_checkpoint_id: Option<CheckpointId>,
    /// Relative workspace file paths restored/removed on disk.
    pub restored_files: Vec<String>,
    /// Prefix node ID to re-anchor `RadixKvCache` (set on `CodeAndConversation`, `ConversationOnly`, `SummarizeRange`).
    pub radix_kv_reanchor_node: Option<MessageId>,
    /// Newly injected node ID (`<system_note>` for `CodeOnly` or summary node for `SummarizeRange`).
    pub injected_node_id: Option<MessageId>,
    /// Number of bookmarks preserved during `SummarizeRange`.
    pub preserved_bookmarks_count: usize,
}

impl RewindOutcome {
    /// Encodes this outcome as a display markdown string with an embedded metadata envelope (`L83.H.2`).
    #[must_use]
    pub fn encode_outcome_markdown(&self, turns: usize) -> String {
        let mode_str = self.mode.as_mode_str().to_owned();
        let new_cursor = self.new_cursor.as_ref().map(ToString::to_string);
        let restored_checkpoint_id = self
            .restored_checkpoint_id
            .as_ref()
            .map(CheckpointId::to_hex);
        let summary = format!(
            "Rewound {turns} turn(s) (`{mode_str}`): cursor={}, files_restored={}.",
            new_cursor.as_deref().unwrap_or("root"),
            self.restored_files.len()
        );
        let env = RewindOutcomeEnvelope {
            mode: mode_str,
            turns,
            new_cursor,
            restored_checkpoint_id,
            restored_files: self.restored_files.clone(),
            summary: summary.clone(),
        };
        match serde_json::to_string(&env) {
            Ok(json) => {
                format!(
                    "{REWIND_OUTCOME_MARKER_PREFIX}{json}{REWIND_OUTCOME_MARKER_SUFFIX}{summary}"
                )
            }
            Err(err) => {
                tracing::warn!(%err, "failed serializing RewindOutcomeEnvelope");
                summary
            }
        }
    }

    /// Attempts to decode a [`RewindOutcomeEnvelope`] from a markdown string produced by [`Self::encode_outcome_markdown`].
    #[must_use]
    pub fn decode_outcome_markdown(text: &str) -> Option<RewindOutcomeEnvelope> {
        let rest = text.strip_prefix(REWIND_OUTCOME_MARKER_PREFIX)?;
        let (json_part, _) = rest.split_once(REWIND_OUTCOME_MARKER_SUFFIX)?;
        match serde_json::from_str(json_part) {
            Ok(env) => Some(env),
            Err(err) => {
                tracing::warn!(%err, "failed decoding RewindOutcomeEnvelope");
                None
            }
        }
    }
}

/// Captures a pre-mutation `WorkspaceCheckpoint` before the first mutating tool call in a turn (`L78.C.1`).
///
/// Mutating tools (`file_write`, `edit_file`, `shell`, `python`) attach their [`CheckpointId`]
/// to `ConversationNode.checkpoint_id`.
///
/// If `tool_name` is non-mutating, returns `Ok(None)`.
/// If `turn_node_id` already has a recorded `checkpoint_id`, returns the existing [`CheckpointId`]
/// without re-snapshotting.
///
/// # Errors
/// Returns [`ChatError`] if `turn_node_id` is missing or checkpoint capture fails.
pub fn ensure_pre_mutation_checkpoint(
    tree: &mut ConversationTree,
    turn_node_id: &MessageId,
    tool_name: &str,
    workspace_root: &Path,
    checkpoint_store: &mut WorkspaceCheckpointStore,
) -> Result<Option<CheckpointId>, ChatError> {
    if !is_mutating_tool(tool_name) {
        return Ok(None);
    }

    if let Some(existing_hex) = tree
        .nodes
        .get(turn_node_id)
        .and_then(MessageNode::checkpoint_id)
    {
        let parsed = CheckpointId::from_hex(existing_hex).map_err(|err| ChatError::Internal {
            details: format!("invalid existing CheckpointId on node {turn_node_id}: {err}"),
        })?;
        return Ok(Some(parsed));
    }

    let checkpoint_id = checkpoint_store
        .capture_turn_checkpoint(
            tree.conversation_id.as_str(),
            turn_node_id.as_str(),
            workspace_root,
        )
        .map_err(|err| ChatError::Internal {
            details: format!("failed capturing pre-mutation checkpoint: {err}"),
        })?;

    tree.set_node_checkpoint_id(turn_node_id, checkpoint_id.to_hex())?;
    Ok(Some(checkpoint_id))
}

fn restore_checkpoint_for_target(
    tree: &ConversationTree,
    target_node_id: &MessageId,
    workspace_root: &Path,
    checkpoint_store: &WorkspaceCheckpointStore,
) -> Result<(Option<CheckpointId>, Vec<String>), ChatError> {
    match resolve_checkpoint_for_rewind(tree, target_node_id) {
        Ok(checkpoint_id) => {
            let files = checkpoint_store
                .restore_checkpoint(&checkpoint_id, workspace_root)
                .map_err(|err| ChatError::Internal {
                    details: format!("failed restoring checkpoint {checkpoint_id}: {err}"),
                })?;
            Ok((Some(checkpoint_id), files))
        }
        Err(err) => {
            tracing::debug!(
                error = %err,
                "no workspace checkpoint found for rewind target; relying on VCS"
            );
            Ok((None, Vec::new()))
        }
    }
}

fn restore_root_checkpoint(
    first_cp: Option<CheckpointId>,
    workspace_root: &Path,
    checkpoint_store: &WorkspaceCheckpointStore,
) -> Result<(Option<CheckpointId>, Vec<String>), ChatError> {
    if let Some(cp_id) = first_cp {
        let files = checkpoint_store
            .restore_checkpoint(&cp_id, workspace_root)
            .map_err(|err| ChatError::Internal {
                details: format!("failed restoring root checkpoint {cp_id}: {err}"),
            })?;
        Ok((Some(cp_id), files))
    } else {
        Ok((None, Vec::new()))
    }
}

fn format_code_only_rollback_note(
    target_scope: &str,
    restored_checkpoint_id: Option<&CheckpointId>,
    restored_files: &[String],
) -> String {
    let files_list = if restored_files.is_empty() {
        "none".to_owned()
    } else {
        restored_files.join(", ")
    };
    let cp_label =
        restored_checkpoint_id.map_or_else(|| "vcs_root".to_owned(), CheckpointId::to_hex);
    format!(
        "<system_note>Workspace files from {target_scope} were rolled back to checkpoint {cp_label} (affected files: {files_list}). Conversation history was retained.</system_note>"
    )
}

/// Executes a 4-way `/rewind` operation on `tree` and `workspace_root` (`L78.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if `target_node_id` does not exist or workspace restoration fails.
pub fn execute_rewind(
    tree: &mut ConversationTree,
    target_node_id: &MessageId,
    mode: RewindMode,
    workspace_root: &Path,
    checkpoint_store: &WorkspaceCheckpointStore,
    bookmarks: Option<&BookmarkStore>,
) -> Result<RewindOutcome, ChatError> {
    if !tree.nodes.contains_key(target_node_id) {
        return Err(ChatError::NodeNotFound {
            id: target_node_id.clone(),
        });
    }

    match &mode {
        RewindMode::CodeAndConversation | RewindMode::Both => {
            let (restored_checkpoint_id, restored_files) = restore_checkpoint_for_target(
                tree,
                target_node_id,
                workspace_root,
                checkpoint_store,
            )?;
            tree.cursor = Some(target_node_id.clone());
            tree.updated_at = current_timestamp_secs();
            Ok(RewindOutcome {
                mode,
                new_cursor: tree.cursor.clone(),
                restored_checkpoint_id,
                restored_files,
                radix_kv_reanchor_node: Some(target_node_id.clone()),
                injected_node_id: None,
                preserved_bookmarks_count: 0,
            })
        }
        RewindMode::ConversationOnly => {
            tree.cursor = Some(target_node_id.clone());
            tree.updated_at = current_timestamp_secs();
            Ok(RewindOutcome {
                mode,
                new_cursor: tree.cursor.clone(),
                restored_checkpoint_id: None,
                restored_files: Vec::new(),
                radix_kv_reanchor_node: Some(target_node_id.clone()),
                injected_node_id: None,
                preserved_bookmarks_count: 0,
            })
        }
        RewindMode::CodeOnly => {
            let (restored_checkpoint_id, restored_files) = restore_checkpoint_for_target(
                tree,
                target_node_id,
                workspace_root,
                checkpoint_store,
            )?;
            let note_text = format_code_only_rollback_note(
                &format!("turns after {target_node_id}"),
                restored_checkpoint_id.as_ref(),
                &restored_files,
            );
            let note_id = inject_system_node_at_cursor(tree, note_text);
            Ok(RewindOutcome {
                mode,
                new_cursor: tree.cursor.clone(),
                restored_checkpoint_id,
                restored_files,
                radix_kv_reanchor_node: None,
                injected_node_id: Some(note_id),
                preserved_bookmarks_count: 0,
            })
        }
        RewindMode::SummarizeFromHere => execute_summarize_range(
            tree,
            target_node_id,
            SummarizeDirection::FromHere,
            None,
            bookmarks,
            mode.clone(),
        ),
        RewindMode::SummarizeRange {
            direction,
            focus_instructions,
        } => execute_summarize_range(
            tree,
            target_node_id,
            *direction,
            focus_instructions.as_deref(),
            bookmarks,
            mode.clone(),
        ),
    }
}

/// Executes a 4-way `/rewind` all the way back to the conversation root (`cursor = None`).
///
/// # Errors
/// Returns [`ChatError`] if restoring the earliest workspace checkpoint fails.
pub fn execute_rewind_to_root(
    tree: &mut ConversationTree,
    mode: RewindMode,
    workspace_root: &Path,
    checkpoint_store: &WorkspaceCheckpointStore,
    bookmarks: Option<&BookmarkStore>,
) -> Result<RewindOutcome, ChatError> {
    if matches!(
        mode,
        RewindMode::SummarizeFromHere | RewindMode::SummarizeRange { .. }
    ) && let Some(root_id) = tree.root.clone()
    {
        return execute_rewind(
            tree,
            &root_id,
            mode,
            workspace_root,
            checkpoint_store,
            bookmarks,
        );
    }

    let first_cp = active_lineage_ids(tree)
        .into_iter()
        .find_map(|id| tree.nodes.get(&id).and_then(MessageNode::checkpoint_id))
        .and_then(|hex| match CheckpointId::from_hex(hex) {
            Ok(cp) => Some(cp),
            Err(err) => {
                tracing::debug!(error = %err, "invalid checkpoint hex on root lineage node");
                None
            }
        });

    match &mode {
        RewindMode::CodeAndConversation | RewindMode::Both => {
            let (restored_checkpoint_id, restored_files) =
                restore_root_checkpoint(first_cp, workspace_root, checkpoint_store)?;
            tree.cursor = None;
            tree.updated_at = current_timestamp_secs();
            Ok(RewindOutcome {
                mode,
                new_cursor: None,
                restored_checkpoint_id,
                restored_files,
                radix_kv_reanchor_node: None,
                injected_node_id: None,
                preserved_bookmarks_count: 0,
            })
        }
        RewindMode::ConversationOnly => {
            tree.cursor = None;
            tree.updated_at = current_timestamp_secs();
            Ok(RewindOutcome {
                mode,
                new_cursor: None,
                restored_checkpoint_id: None,
                restored_files: Vec::new(),
                radix_kv_reanchor_node: None,
                injected_node_id: None,
                preserved_bookmarks_count: 0,
            })
        }
        RewindMode::CodeOnly => {
            let (restored_checkpoint_id, restored_files) =
                restore_root_checkpoint(first_cp, workspace_root, checkpoint_store)?;
            let note_text = format_code_only_rollback_note(
                "all turns",
                restored_checkpoint_id.as_ref(),
                &restored_files,
            );
            let note_id = inject_system_node_at_cursor(tree, note_text);
            Ok(RewindOutcome {
                mode,
                new_cursor: tree.cursor.clone(),
                restored_checkpoint_id,
                restored_files,
                radix_kv_reanchor_node: None,
                injected_node_id: Some(note_id),
                preserved_bookmarks_count: 0,
            })
        }
        RewindMode::SummarizeFromHere | RewindMode::SummarizeRange { .. } => Ok(RewindOutcome {
            mode,
            new_cursor: None,
            restored_checkpoint_id: None,
            restored_files: Vec::new(),
            radix_kv_reanchor_node: None,
            injected_node_id: None,
            preserved_bookmarks_count: 0,
        }),
    }
}

fn resolve_checkpoint_for_rewind(
    tree: &ConversationTree,
    target_node_id: &MessageId,
) -> Result<CheckpointId, ChatError> {
    // Collect active trajectory from root to cursor
    let path_ids = active_lineage_ids(tree);
    let target_pos = path_ids.iter().position(|id| id == target_node_id);

    // Restore only the earliest pre-mutation checkpoint captured on a turn strictly AFTER
    // `target_node_id`, whose pre-mutation snapshot represents the exact workspace state at `target_node_id`.
    if let Some(pos) = target_pos {
        for subsequent_id in path_ids.iter().skip(pos + 1) {
            if let Some(hex) = tree
                .nodes
                .get(subsequent_id)
                .and_then(MessageNode::checkpoint_id)
            {
                return CheckpointId::from_hex(hex).map_err(|err| ChatError::Internal {
                    details: format!("invalid CheckpointId hex on node {subsequent_id}: {err}"),
                });
            }
        }
    }

    Err(ChatError::InvalidArgument {
        reason: format!(
            "no WorkspaceCheckpoint found along trajectory after node {target_node_id}"
        ),
    })
}

fn active_lineage_ids(tree: &ConversationTree) -> Vec<MessageId> {
    let mut chain = Vec::new();
    let mut cur = tree.cursor.clone();
    while let Some(id) = cur {
        chain.push(id.clone());
        cur = tree.nodes.get(&id).and_then(|n| n.parent.clone());
    }
    chain.reverse();
    chain
}

fn inject_system_node_at_cursor(tree: &mut ConversationTree, text: String) -> MessageId {
    let now = current_timestamp_secs();
    let node_id = MessageId::new(format!("rewind_note_{}", uuid::Uuid::new_v4()));
    let parent = tree.cursor.clone();
    let branch_id = parent
        .as_ref()
        .and_then(|pid| tree.nodes.get(pid))
        .map_or_else(
            || crate::types::BranchId::new(crate::types::DEFAULT_BRANCH_ID),
            |p| p.branch_id.clone(),
        );

    let msg = Message {
        id: node_id.clone(),
        role: Role::System,
        content: vec![ContentPart::Text(text)],
        meta: MessageMeta {
            created_at: Some(now),
            parent: parent.clone(),
            ..Default::default()
        },
    };

    let node = MessageNode {
        id: node_id.clone(),
        parent: parent.clone(),
        children: Vec::new(),
        message: msg,
        branch_id,
        created_at: now,
        attachments: Vec::new(),
        resolved_content_parts: Vec::new(),
        tool_timings: Vec::new(),
        execution_status: Some(TurnExecutionStatus::Completed),
        checkpoint_id: None,
        model_binding: None,
    };

    if let Some(pid) = &parent
        && let Some(pnode) = tree.nodes.get_mut(pid)
    {
        pnode.children.push(node_id.clone());
    } else if parent.is_none() {
        tree.root = Some(node_id.clone());
    }

    tree.nodes.insert(node_id.clone(), node);
    tree.cursor = Some(node_id.clone());
    tree.updated_at = now;
    node_id
}

const MAX_SUMMARIZED_EXCERPT_CHARS_PER_NODE: usize = 240;
const MAX_TOTAL_RANGE_SUMMARY_EXCERPT_CHARS: usize = 3_200;
const EXCERPT_HEAD_CHARS: usize = 160;
const EXCERPT_TAIL_CHARS: usize = 64;
const EXCERPT_ELLIPSIS: &str = " ... ";

fn compact_node_excerpt(raw: &str, char_cap: usize) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let total_chars = collapsed.chars().count();
    if total_chars <= char_cap {
        return collapsed;
    }
    let head_len = EXCERPT_HEAD_CHARS.min(char_cap.div_euclid(2));
    let tail_len =
        EXCERPT_TAIL_CHARS.min(char_cap.saturating_sub(head_len + EXCERPT_ELLIPSIS.len()));
    let head: String = collapsed.chars().take(head_len).collect();
    if tail_len == 0 {
        return format!("{head}{EXCERPT_ELLIPSIS}");
    }
    let tail: String = collapsed
        .chars()
        .skip(total_chars.saturating_sub(tail_len))
        .collect();
    format!("{head}{EXCERPT_ELLIPSIS}{tail} [{total_chars} chars compacted]")
}

fn build_range_summary_body(
    tree: &ConversationTree,
    summarized_slice: &[MessageId],
    focus_instructions: Option<&str>,
    bookmarks: Option<&BookmarkStore>,
) -> (String, usize) {
    let mut summary_body = String::from("<range_summary>\n");
    if let Some(focus) = focus_instructions {
        summary_body.push_str("<focus_directive>");
        summary_body.push_str(focus);
        summary_body.push_str("</focus_directive>\n");
    }

    let mut preserved_bookmarks_count = 0_usize;
    if let Some(bm_store) = bookmarks {
        let all_bms = bm_store.list();
        preserved_bookmarks_count = all_bms.len();
        if !all_bms.is_empty() {
            summary_body.push_str(&bm_store.format_xml_block());
            summary_body.push('\n');
        }
    }

    let mut emitted_excerpt_chars = 0_usize;
    let total_nodes = summarized_slice.len();
    for (idx, nid) in summarized_slice.iter().enumerate() {
        let is_last = idx + 1 == total_nodes;
        if emitted_excerpt_chars >= MAX_TOTAL_RANGE_SUMMARY_EXCERPT_CHARS && !is_last {
            let omitted = total_nodes.saturating_sub(idx + 1);
            if omitted > 0 {
                summary_body.push_str("- [compacted]: ");
                summary_body.push_str(&omitted.to_string());
                summary_body.push_str(" intermediate message(s) elided\n");
            }
            if let Some(last_nid) = summarized_slice.last()
                && let Some(last_node) = tree.nodes.get(last_nid)
            {
                let role_label = match last_node.message.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                let excerpt = compact_node_excerpt(
                    &last_node.content_text(),
                    MAX_SUMMARIZED_EXCERPT_CHARS_PER_NODE,
                );
                summary_body.push_str("- [");
                summary_body.push_str(role_label);
                summary_body.push_str("]: ");
                summary_body.push_str(&excerpt);
                summary_body.push('\n');
            }
            break;
        }
        if let Some(node) = tree.nodes.get(nid) {
            let role_label = match node.message.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };
            let excerpt =
                compact_node_excerpt(&node.content_text(), MAX_SUMMARIZED_EXCERPT_CHARS_PER_NODE);
            emitted_excerpt_chars = emitted_excerpt_chars.saturating_add(excerpt.len());
            summary_body.push_str("- [");
            summary_body.push_str(role_label);
            summary_body.push_str("]: ");
            summary_body.push_str(&excerpt);
            summary_body.push('\n');
        }
    }
    summary_body.push_str("</range_summary>");
    (summary_body, preserved_bookmarks_count)
}

fn execute_summarize_range(
    tree: &mut ConversationTree,
    target_node_id: &MessageId,
    direction: SummarizeDirection,
    focus_instructions: Option<&str>,
    bookmarks: Option<&BookmarkStore>,
    mode: RewindMode,
) -> Result<RewindOutcome, ChatError> {
    let lineage = active_lineage_ids(tree);
    let target_idx = lineage
        .iter()
        .position(|id| id == target_node_id)
        .ok_or_else(|| ChatError::NodeNotFound {
            id: target_node_id.clone(),
        })?;

    let (summarized_slice, parent_before_range, remaining_tail) = match direction {
        SummarizeDirection::FromHere => {
            let parent = if target_idx > 0 {
                lineage.get(target_idx - 1).cloned()
            } else {
                None
            };
            (lineage.get(target_idx..).unwrap_or(&[]), parent, &[][..])
        }
        SummarizeDirection::UpToHere => (
            lineage.get(..=target_idx).unwrap_or(&[]),
            None,
            lineage.get(target_idx + 1..).unwrap_or(&[]),
        ),
    };

    let (summary_body, preserved_bookmarks_count) =
        build_range_summary_body(tree, summarized_slice, focus_instructions, bookmarks);

    let now = current_timestamp_secs();
    let summary_id = MessageId::new(format!("summary_range_{}", uuid::Uuid::new_v4()));
    let summary_node = MessageNode {
        id: summary_id.clone(),
        parent: parent_before_range.clone(),
        children: Vec::new(),
        message: Message {
            id: summary_id.clone(),
            role: Role::System,
            content: vec![ContentPart::Text(summary_body)],
            meta: MessageMeta {
                created_at: Some(now),
                parent: parent_before_range.clone(),
                ..Default::default()
            },
        },
        branch_id: crate::types::BranchId::new(crate::types::DEFAULT_BRANCH_ID),
        created_at: now,
        attachments: Vec::new(),
        resolved_content_parts: Vec::new(),
        tool_timings: Vec::new(),
        execution_status: Some(TurnExecutionStatus::Completed),
        checkpoint_id: None,
        model_binding: None,
    };

    if let Some(pid) = &parent_before_range {
        if let Some(pnode) = tree.nodes.get_mut(pid) {
            pnode.children.push(summary_id.clone());
        }
    } else {
        tree.root = Some(summary_id.clone());
    }
    tree.nodes.insert(summary_id.clone(), summary_node);

    let mut new_cursor = summary_id.clone();
    if let Some(first_tail_id) = remaining_tail.first() {
        if let Some(snode) = tree.nodes.get_mut(&summary_id) {
            snode.children.push(first_tail_id.clone());
        }
        if let Some(first_tail_node) = tree.nodes.get_mut(first_tail_id) {
            first_tail_node.parent = Some(summary_id.clone());
            first_tail_node.message.meta.parent = Some(summary_id.clone());
        }
        if let Some(last_tail_id) = remaining_tail.last() {
            new_cursor = last_tail_id.clone();
        }
    }

    tree.cursor = Some(new_cursor.clone());
    tree.updated_at = now;

    Ok(RewindOutcome {
        mode,
        new_cursor: Some(new_cursor),
        restored_checkpoint_id: None,
        restored_files: Vec::new(),
        radix_kv_reanchor_node: Some(summary_id.clone()),
        injected_node_id: Some(summary_id),
        preserved_bookmarks_count,
    })
}

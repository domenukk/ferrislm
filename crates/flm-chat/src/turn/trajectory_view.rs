//! Human prompt anchoring and long tool trajectory grouping (`docs/agent/usability_and_compaction.md` §4).
//!
//! Provides [`HumanPromptAnchor`] indexing over [`ConversationTree`] so users can quickly locate
//! previous human turns when scrolling up or via `/prompts`, and [`TrajectoryDigest`] to collapse
//! intermediate tool call sequences exceeding [`COLLAPSE_TOOL_STEPS_THRESHOLD`] while keeping
//! failed or bookmarked steps surfaced.

use std::{
    collections::{BTreeMap, HashSet},
    fmt::Write,
    time::Duration,
};

use flm_agent::{ContentPart, Message, Role};
use serde::{Deserialize, Serialize};

pub use super::progressive_disclosure::*;
use crate::{tree::ConversationTree, types::MessageId};

/// Threshold of consecutive tool steps in a turn above which intermediate steps collapse in UI/CLI.
pub const COLLAPSE_TOOL_STEPS_THRESHOLD: usize = 3;

/// Maximum character length of the human prompt snippet stored in [`HumanPromptAnchor`].
pub const MAX_PROMPT_ANCHOR_SNIPPET_CHARS: usize = 80;

/// Maximum inline payload byte threshold for paginated UI message previews before
/// heavy tool outputs or reasoning chains are truncated with an on-demand recall handle.
pub const MAX_INLINE_UI_PAYLOAD_BYTES: usize = 16 * 1024;

/// Marker suffix appended when a UI page truncates a large payload for on-demand expansion.
pub const UI_PAYLOAD_TRUNCATED_MARKER: &str =
    "\n...[payload truncated in paginated view; expand to load full content from store]...";

/// A reverse-chronological slice of messages from a potentially quasi-infinite trajectory.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MessagePage {
    /// The messages in chronological order within `[start_index..end_index)`.
    pub messages: Vec<Message>,
    /// Total number of messages in the active branch trajectory on disk/DB.
    pub total_messages: usize,
    /// Inclusive start index of `messages` within the full trajectory (`0..total_messages`).
    pub start_index: usize,
    /// Exclusive end index of `messages` within the full trajectory (`start_index + messages.len`).
    pub end_index: usize,
    /// Whether older messages exist before `start_index` (`start_index > 0`).
    pub has_older: bool,
    /// Lightweight index of all human prompts in the trajectory so the UI jump bar works
    /// across 10,000+ turn trajectories without loading all messages into memory.
    pub human_prompt_anchors: Vec<HumanPromptAnchor>,
}

/// Builds a paginated `MessagePage` from an active trajectory slice, truncating individual
/// bulky payloads above [`MAX_INLINE_UI_PAYLOAD_BYTES`] while keeping the store copy intact.
#[must_use]
pub fn build_message_page(
    all_messages: &[Message],
    before_index: Option<usize>,
    limit: usize,
) -> MessagePage {
    let total_messages = all_messages.len();
    let effective_limit = limit.max(1);
    let end_index = before_index.unwrap_or(total_messages).min(total_messages);
    let start_index = end_index.saturating_sub(effective_limit);
    let has_older = start_index > 0;

    let human_prompt_anchors = build_human_prompt_anchors_from_slice(all_messages);

    let mut messages = Vec::with_capacity(end_index.saturating_sub(start_index));
    for msg in all_messages.get(start_index..end_index).unwrap_or(&[]) {
        let mut cloned = msg.clone();
        for part in &mut cloned.content {
            match part {
                ContentPart::ToolResult { output, .. }
                    if output.len() > MAX_INLINE_UI_PAYLOAD_BYTES =>
                {
                    let safe_end = output.floor_char_boundary(MAX_INLINE_UI_PAYLOAD_BYTES);
                    output.truncate(safe_end);
                    output.push_str(UI_PAYLOAD_TRUNCATED_MARKER);
                }
                ContentPart::Reasoning(r) if r.len() > MAX_INLINE_UI_PAYLOAD_BYTES => {
                    let safe_end = r.floor_char_boundary(MAX_INLINE_UI_PAYLOAD_BYTES);
                    r.truncate(safe_end);
                    r.push_str(UI_PAYLOAD_TRUNCATED_MARKER);
                }
                _ => {}
            }
        }
        messages.push(cloned);
    }

    MessagePage {
        messages,
        total_messages,
        start_index,
        end_index,
        has_older,
        human_prompt_anchors,
    }
}

/// Anchor metadata for a human (`Role::User`) prompt within an active conversation branch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanPromptAnchor {
    /// Unique identifier of the user prompt message node.
    pub message_id: MessageId,
    /// 1-indexed human turn number along the active branch (`1, 2, ...`).
    pub turn_number: u32,
    /// 0-indexed message position in `ConversationTree::active_messages`.
    pub message_index: usize,
    /// First line snippet (up to [`MAX_PROMPT_ANCHOR_SNIPPET_CHARS`] characters) of the prompt.
    pub snippet: String,
    /// Number of tool execution steps occurring after this prompt before the next human prompt.
    pub following_tool_steps: u32,
}

/// Summary of an individual tool call execution step within a turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryStepSummary {
    /// Tool call identifier.
    pub tool_call_id: String,
    /// Name of the invoked tool.
    pub tool_name: String,
    /// Execution duration in milliseconds.
    pub duration_ms: u64,
    /// Whether tool execution failed with an error.
    pub is_error: bool,
    /// Whether this tool step is pinned by a session bookmark.
    pub is_bookmarked: bool,
    /// Truncated preview of the tool output or error diagnostic.
    pub preview: String,
}

/// Aggregated digest of tool execution steps for a single assistant turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryDigest {
    /// Total number of tool steps executed in the turn.
    pub total_steps: usize,
    /// Total wall-clock duration across all tool steps in milliseconds.
    pub total_duration_ms: u64,
    /// True when `total_steps > COLLAPSE_TOOL_STEPS_THRESHOLD` (`3`).
    pub should_collapse: bool,
    /// Histogram of tool call counts keyed by tool name.
    pub tool_counts: BTreeMap<String, usize>,
    /// Steps that must remain surfaced even when collapsed (`is_error || is_bookmarked`).
    pub surfaced_steps: Vec<TrajectoryStepSummary>,
    /// All chronological tool steps in the turn.
    pub all_steps: Vec<TrajectoryStepSummary>,
}

impl TrajectoryDigest {
    /// Formats a concise one-line summary for collapsed trajectory cards.
    #[must_use]
    pub fn format_summary_line(&self) -> String {
        let mut counts_parts = Vec::with_capacity(self.tool_counts.len());
        for (tool, count) in &self.tool_counts {
            counts_parts.push(format!("{count} {tool}"));
        }
        let breakdown = if counts_parts.is_empty() {
            String::new()
        } else {
            format!(" ({})", counts_parts.join(" · "))
        };
        let secs = Duration::from_millis(self.total_duration_ms).as_secs_f64();
        format!(
            "⚙ Executed {} tool steps · {secs:.1}s{breakdown}",
            self.total_steps
        )
    }
}

fn extract_prompt_snippet(msg: &Message) -> String {
    let mut full_text = String::new();
    for part in &msg.content {
        if let ContentPart::Text(t) = part {
            full_text.push_str(t);
        }
    }
    let first_line = full_text.lines().next().unwrap_or("").trim();
    let char_count = first_line.chars().count();
    if char_count > MAX_PROMPT_ANCHOR_SNIPPET_CHARS {
        let mut truncated: String = first_line
            .chars()
            .take(MAX_PROMPT_ANCHOR_SNIPPET_CHARS.saturating_sub(3))
            .collect();
        truncated.push_str("...");
        truncated
    } else {
        first_line.to_owned()
    }
}

fn count_tool_steps_in_slice(messages: &[Message]) -> u32 {
    let mut seen_call_ids = HashSet::new();
    let mut step_count: u32 = 0;

    for msg in messages {
        let mut has_structured_part = false;
        for part in &msg.content {
            match part {
                ContentPart::ToolCall { id, .. } | ContentPart::ToolResult { id, .. } => {
                    has_structured_part = true;
                    if id.as_str().is_empty() || seen_call_ids.insert(id.as_str().to_owned()) {
                        step_count = step_count.saturating_add(1);
                    }
                }
                ContentPart::Text(_) | ContentPart::Reasoning(_) => {}
            }
        }
        if !has_structured_part && msg.role == Role::Tool {
            step_count = step_count.saturating_add(1);
        }
    }

    step_count
}

fn build_human_prompt_anchors_from_slice(messages: &[Message]) -> Vec<HumanPromptAnchor> {
    let user_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| (m.role == Role::User).then_some(idx))
        .collect();

    let mut anchors = Vec::with_capacity(user_indices.len());
    for (pos, &msg_idx) in user_indices.iter().enumerate() {
        let next_user_idx = user_indices.get(pos + 1).copied().unwrap_or(messages.len());
        let following_slice = messages.get((msg_idx + 1)..next_user_idx).unwrap_or(&[]);
        let following_tool_steps = count_tool_steps_in_slice(following_slice);
        let turn_number = match u32::try_from(pos + 1) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("turn number exceeds u32::MAX: {e}");
                u32::MAX
            }
        };

        if let Some(msg) = messages.get(msg_idx) {
            anchors.push(HumanPromptAnchor {
                message_id: msg.id.clone(),
                turn_number,
                message_index: msg_idx,
                snippet: extract_prompt_snippet(msg),
                following_tool_steps,
            });
        }
    }
    anchors
}

/// Computes all [`HumanPromptAnchor`] entries along the active branch of `tree` in chronological order.
#[must_use]
pub fn list_human_prompt_anchors(tree: &ConversationTree) -> Vec<HumanPromptAnchor> {
    let messages = tree.active_messages();
    build_human_prompt_anchors_from_slice(&messages)
}

impl ConversationTree {
    /// Lists all human prompt anchors (`Role::User`) along the active conversation branch in chronological order.
    #[must_use]
    pub fn list_human_prompt_anchors(&self) -> Vec<HumanPromptAnchor> {
        list_human_prompt_anchors(self)
    }
}

/// Formats a slice of [`HumanPromptAnchor`]s into a human-readable CLI table for `/prompts`.
#[must_use]
pub fn format_prompts_table(anchors: &[HumanPromptAnchor]) -> String {
    if anchors.is_empty() {
        return "No human prompts recorded in active branch.".to_owned();
    }
    let mut out = String::from("Human Prompts in Active Branch:\n");
    out.push_str("  Turn  │ Msg Idx │ Tool Steps │ Prompt Snippet\n");
    out.push_str(
        "────────┼─────────┼────────────┼────────────────────────────────────────────────\n",
    );
    for anchor in anchors {
        if writeln!(
            out,
            "  #{:<4} │ {:<7} │ {:<10} │ {}",
            anchor.turn_number, anchor.message_index, anchor.following_tool_steps, anchor.snippet
        )
        .is_err()
        {
            break;
        }
    }
    out
}

/// Computes a [`TrajectoryDigest`] from a sequence of tool execution steps in a turn.
#[must_use]
pub fn compute_turn_trajectory_digest(steps: &[TrajectoryStepSummary]) -> TrajectoryDigest {
    let total_steps = steps.len();
    let total_duration_ms = steps
        .iter()
        .map(|s| s.duration_ms)
        .fold(0u64, u64::saturating_add);
    let should_collapse = total_steps > COLLAPSE_TOOL_STEPS_THRESHOLD;

    let mut tool_counts = BTreeMap::new();
    let mut surfaced_steps = Vec::new();

    for step in steps {
        let count = tool_counts.entry(step.tool_name.clone()).or_insert(0usize);
        *count = count.saturating_add(1);
        if step.is_error || step.is_bookmarked {
            surfaced_steps.push(step.clone());
        }
    }

    TrajectoryDigest {
        total_steps,
        total_duration_ms,
        should_collapse,
        tool_counts,
        surfaced_steps,
        all_steps: steps.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use flm_agent::types::ToolCallId;

    use super::*;
    use crate::types::{ConversationId, PresetId};

    #[test]
    fn build_message_page_and_list_human_prompt_anchors_match_exactly() {
        let mut tree =
            ConversationTree::new(ConversationId::new("conv_parity"), PresetId::assistant());
        let long_prompt = "First human prompt with more than eighty characters to verify exact snippet truncation parity across both anchor builders.";
        let u1 = tree
            .append_user_message(long_prompt.to_owned(), Vec::new())
            .expect("append u1");
        let a1 = tree
            .append_assistant_message("Working on it".to_owned())
            .expect("append a1");
        if let Some(node) = tree.nodes.get_mut(&a1) {
            node.message.content.push(ContentPart::ToolCall {
                id: ToolCallId::new("call_1"),
                name: "read_file".to_owned(),
                arguments: r#"{"path":"a.rs"}"#.to_owned(),
            });
            node.message.content.push(ContentPart::ToolResult {
                id: ToolCallId::new("call_1"),
                output: "fn a() {}".to_owned(),
                is_error: false,
            });
            node.message.content.push(ContentPart::ToolCall {
                id: ToolCallId::new("call_2"),
                name: "edit_file".to_owned(),
                arguments: r#"{"path":"a.rs"}"#.to_owned(),
            });
        }
        let u2 = tree
            .append_user_message("Second prompt\nwith extra line".to_owned(), Vec::new())
            .expect("append u2");
        assert!(!u1.as_str().is_empty() && !u2.as_str().is_empty());

        let active_msgs = tree.active_messages();
        let page = build_message_page(&active_msgs, None, 10);
        let tree_anchors = list_human_prompt_anchors(&tree);

        assert_eq!(page.human_prompt_anchors, tree_anchors);
        assert_eq!(tree_anchors.len(), 2);
        assert_eq!(tree_anchors[0].following_tool_steps, 2);
        assert_eq!(
            tree_anchors[0].snippet.chars().count(),
            MAX_PROMPT_ANCHOR_SNIPPET_CHARS
        );
        assert!(tree_anchors[0].snippet.ends_with("..."));
        assert_eq!(tree_anchors[1].snippet, "Second prompt");
        assert_eq!(tree_anchors[1].following_tool_steps, 0);
    }
}

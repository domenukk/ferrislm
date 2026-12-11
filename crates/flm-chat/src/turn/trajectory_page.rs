//! Tree-enriched trajectory page projection shared by the FFI and HTTP boundaries.
//!
//! [`TrajectoryMessage`] and [`TrajectoryPage`] are the single wire shape for persisted
//! active-branch history: `flm-ffi` mirrors them for Flutter and `flm-serve` serialises them
//! as JSON, so both boundaries observe byte-identical projections of the same store.

use serde::{Deserialize, Serialize};

use crate::{
    error::ChatError,
    store::build_message_page,
    trajectory_view::HumanPromptAnchor,
    tree::ConversationTree,
    types::{AttachmentRef, BranchId, MessageId, ToolCallTiming, TurnExecutionStatus, TurnStats},
};

/// One persisted message of the active-branch trajectory, enriched with tree node metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryMessage {
    /// Unique message identifier assigned by the Rust store.
    pub id: MessageId,
    /// Author role.
    pub role: flm_agent::Role,
    /// Ordered content parts (text, reasoning, tool calls, tool results).
    pub content: Vec<flm_agent::ContentPart>,
    /// Creation timestamp (Unix epoch seconds), if recorded.
    pub created_at_secs: Option<u64>,
    /// Model that produced the message (assistant turns only).
    pub model: Option<String>,
    /// Completion token count recorded at turn end, if known.
    pub completion_token_count: Option<u32>,
    /// Turn performance statistics recorded at turn end, if known.
    pub stats: Option<TurnStats>,
    /// Turn execution status recorded on the tree node.
    pub execution_status: Option<TurnExecutionStatus>,
    /// Content-addressed attachments referenced by this message.
    pub attachments: Vec<AttachmentRef>,
    /// Branch identifiers of all sibling nodes sharing this node's parent (including itself).
    pub sibling_branches: Vec<BranchId>,
    /// Index of this node within `sibling_branches`.
    pub active_sibling_index: usize,
    /// Canonical effective token count for this message.
    #[serde(default)]
    pub effective_tokens: u32,
    /// Measured execution durations of the tool calls answered in this message.
    #[serde(default)]
    pub tool_timings: Vec<ToolCallTiming>,
}

/// Approximate characters per token used when a persisted message predates tokenizer stats.
pub const CHARS_PER_TOKEN_ESTIMATE: usize = 4;

/// Computes the estimated token count for a slice of [`flm_agent::ContentPart`]s in Rust.
#[must_use]
pub fn estimate_content_tokens(parts: &[flm_agent::ContentPart]) -> u32 {
    let total_chars: usize = parts
        .iter()
        .map(|part| match part {
            flm_agent::ContentPart::Text(s) | flm_agent::ContentPart::Reasoning(s) => s.len(),
            flm_agent::ContentPart::ToolCall {
                name, arguments, ..
            } => name.len().saturating_add(arguments.len()),
            flm_agent::ContentPart::ToolResult { output, .. } => output.len(),
        })
        .sum();
    if total_chars == 0 {
        0
    } else {
        match u32::try_from(total_chars.div_ceil(CHARS_PER_TOKEN_ESTIMATE)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        }
    }
}

/// Model identifier assigned to synthesized context compaction summary records.
pub const COMPACTION_MODEL_NAME: &str = "compaction";

impl TrajectoryMessage {
    /// Returns `true` if this message represents a context compaction summary event.
    #[must_use]
    pub fn is_compaction(&self) -> bool {
        self.model.as_deref() == Some(COMPACTION_MODEL_NAME)
            || self
                .id
                .as_str()
                .starts_with(flm_agent::names::SUMMARY_MESSAGE_PREFIX)
            || self.id.as_str().starts_with("compaction_")
    }

    /// Returns the canonical token count for this message (recorded stats or Rust content estimate).
    #[must_use]
    pub fn effective_tokens(&self) -> u32 {
        if self.effective_tokens > 0 {
            return self.effective_tokens;
        }
        if let Some(ref s) = self.stats {
            let total = s.prompt_tokens.saturating_add(s.tokens_generated);
            if total > 0 {
                return total;
            }
        }
        self.completion_token_count
            .unwrap_or_else(|| estimate_content_tokens(&self.content))
    }

    /// Builds a [`TrajectoryMessage`] for `message` using node metadata from `tree`.
    ///
    /// # Errors
    /// Returns [`ChatError::MessageNotFound`] if the node is absent from the tree,
    /// [`ChatError::NodeNotFound`] if the sibling set is inconsistent, and
    /// [`ChatError::Serialization`] if the persisted stats blob cannot be decoded.
    pub fn from_tree(
        tree: &ConversationTree,
        message: flm_agent::Message,
    ) -> Result<Self, ChatError> {
        let node = tree
            .nodes
            .get(&message.id)
            .ok_or_else(|| ChatError::MessageNotFound {
                id: message.id.clone(),
            })?;
        let estimated_tokens = estimate_content_tokens(&message.content);
        let recorded_tokens = message.meta.token_count.map(|t| t.0);
        let completion_token_count = recorded_tokens.or({
            if estimated_tokens > 0 {
                Some(estimated_tokens)
            } else {
                None
            }
        });
        let stats = match message.meta.stats.as_deref() {
            Some(raw) => {
                let mut decoded = serde_json::from_str::<TurnStats>(raw)?;
                if decoded.tokens_generated == 0
                    && let Some(cnt) = completion_token_count
                {
                    decoded.tokens_generated = cnt;
                }
                Some(decoded)
            }
            None => completion_token_count.map(|tokens_generated| TurnStats {
                tokens_generated,
                ..TurnStats::default()
            }),
        };
        let raw_sibling_ids: Vec<MessageId> = match node.parent.as_ref() {
            Some(parent_id) => tree
                .nodes
                .get(parent_id)
                .map(|p| p.children.clone())
                .ok_or_else(|| ChatError::NodeNotFound {
                    id: parent_id.clone(),
                })?,
            None => vec![node.id.clone()],
        };
        let mut sibling_ids = Vec::with_capacity(raw_sibling_ids.len());
        for sid in raw_sibling_ids {
            if sid == node.id {
                sibling_ids.push(sid);
                continue;
            }
            if let Some(sibling_node) = tree.nodes.get(&sid)
                && is_empty_interrupted_placeholder(sibling_node)
            {
                continue;
            }
            sibling_ids.push(sid);
        }
        let active_sibling_index = sibling_ids
            .iter()
            .position(|sid| sid == &node.id)
            .ok_or_else(|| ChatError::NodeNotFound {
                id: node.id.clone(),
            })?;
        let mut sibling_branches = Vec::with_capacity(sibling_ids.len());
        for sid in &sibling_ids {
            let sibling = tree
                .nodes
                .get(sid)
                .ok_or_else(|| ChatError::NodeNotFound { id: sid.clone() })?;
            sibling_branches.push(sibling.branch_id.clone());
        }
        let is_compaction = message
            .id
            .as_str()
            .starts_with(flm_agent::names::SUMMARY_MESSAGE_PREFIX)
            || message.id.as_str().starts_with("compaction_")
            || message.meta.model.as_deref() == Some(COMPACTION_MODEL_NAME);

        let mut resolved_stats = stats;
        let (content, model) = if is_compaction {
            let mut extracted_stats = None;
            let clean_content = message
                .content
                .into_iter()
                .map(|part| match part {
                    flm_agent::ContentPart::Text(text) => {
                        if let Some(compacted_ev) =
                            flm_agent::ContextCompactedEvent::try_parse_from_content(&text)
                            && (compacted_ev.before_tokens > 0 || compacted_ev.after_tokens > 0)
                        {
                            extracted_stats = Some(TurnStats {
                                prompt_tokens: compacted_ev.before_tokens,
                                tokens_generated: compacted_ev.after_tokens,
                                ..TurnStats::default()
                            });
                        }
                        let (clean_text, _, _) =
                            flm_agent::ContextCompactedEvent::parse_summary_content(&text);
                        flm_agent::ContentPart::Text(clean_text)
                    }
                    other => other,
                })
                .collect();
            if let Some(parsed) = extracted_stats {
                if let Some(ref mut s) = resolved_stats {
                    if s.prompt_tokens == 0 && parsed.prompt_tokens > 0 {
                        s.prompt_tokens = parsed.prompt_tokens;
                    }
                    if s.tokens_generated == 0 && parsed.tokens_generated > 0 {
                        s.tokens_generated = parsed.tokens_generated;
                    }
                } else {
                    resolved_stats = Some(parsed);
                }
            }
            (clean_content, Some(COMPACTION_MODEL_NAME.to_owned()))
        } else if message.role == flm_agent::Role::Assistant {
            (
                normalize_assistant_content_parts(message.content),
                message.meta.model,
            )
        } else {
            (message.content, message.meta.model)
        };

        let effective_tokens = if let Some(ref s) = resolved_stats {
            let total = s.prompt_tokens.saturating_add(s.tokens_generated);
            if total > 0 {
                total
            } else {
                completion_token_count.unwrap_or(estimated_tokens)
            }
        } else {
            completion_token_count.unwrap_or(estimated_tokens)
        };

        Ok(Self {
            id: message.id,
            role: message.role,
            content,
            // Compaction summaries and other synthesized messages carry no authoring timestamp in
            // their metadata; the tree node's persisted creation time is always present.
            created_at_secs: Some(message.meta.created_at.unwrap_or(node.created_at)),
            model,
            completion_token_count,
            stats: resolved_stats,
            execution_status: node.execution_status,
            attachments: node.attachments.clone(),
            sibling_branches,
            active_sibling_index,
            effective_tokens,
            tool_timings: node.tool_timings.clone(),
        })
    }
}

/// Tag prefix for structured FLM artifact blocks in assistant output.
const TAG_ARTIFACT_OPEN_PREFIX: &str = "<flm-artifact";

/// Closing tag for structured FLM artifact blocks in assistant output.
const TAG_ARTIFACT_CLOSE: &str = "</flm-artifact>";

/// Returns `true` if `node` is an empty assistant placeholder that generated no visible content
/// (no text, reasoning, tool calls, or attachments).
fn is_empty_interrupted_placeholder(node: &crate::tree::MessageNode) -> bool {
    node.message.role == flm_agent::Role::Assistant && !node.has_visible_content()
}

/// Strips an unclosed trailing `<flm-artifact...` envelope from `text` if a turn was interrupted mid-tag.
fn strip_unclosed_artifact_tail(text: &mut String) {
    if let Some(open_idx) = text.rfind(TAG_ARTIFACT_OPEN_PREFIX) {
        let has_close_after = text
            .get(open_idx..)
            .is_some_and(|tail| tail.contains(TAG_ARTIFACT_CLOSE));
        if !has_close_after {
            text.truncate(open_idx);
        }
    }
}

/// Normalizes persisted `Role::Assistant` [`flm_agent::ContentPart`]s using [`flm_agent::StreamingToolParser`].
///
/// Projects raw `<think>...</think>` blocks (including unclosed or implicit thinking blocks)
/// and `<tool_call>` blocks inside `ContentPart::Text` as structured `ContentPart::Reasoning`
/// and `ContentPart::ToolCall` parts.
#[must_use]
pub fn normalize_assistant_content_parts(
    parts: Vec<flm_agent::ContentPart>,
) -> Vec<flm_agent::ContentPart> {
    let mut existing_tool_ids = std::collections::HashSet::new();
    for part in &parts {
        if let flm_agent::ContentPart::ToolCall { id, .. } = part {
            existing_tool_ids.insert(id.as_str().to_owned());
        }
    }

    let mut out: Vec<flm_agent::ContentPart> = Vec::with_capacity(parts.len());
    let mut next_call_idx = existing_tool_ids.len();

    for part in parts {
        match part {
            flm_agent::ContentPart::Text(raw) => {
                let needs_tag_parse = raw.contains(flm_agent::TAG_THINK_START)
                    || raw.contains(flm_agent::TAG_THINK_END)
                    || raw.contains(flm_agent::TAG_TOOL_CALL_START);

                if !needs_tag_parse {
                    let mut cleaned = raw;
                    strip_unclosed_artifact_tail(&mut cleaned);
                    if !cleaned.is_empty() {
                        append_or_merge_text_part(&mut out, cleaned);
                    }
                    continue;
                }

                let initial_thinking = match (
                    raw.find(flm_agent::TAG_THINK_START),
                    raw.find(flm_agent::TAG_THINK_END),
                ) {
                    (None, Some(_)) => true,
                    (Some(start), Some(end)) => end < start,
                    _ => false,
                };

                let mut parser = flm_agent::StreamingToolParser::new()
                    .with_initial_thinking(initial_thinking)
                    .with_call_index(next_call_idx);
                let mut events = parser.push(&raw);
                events.extend(parser.finish());

                let mut reasoning_buf = String::new();
                let mut text_buf = String::new();
                let mut extracted_calls: Vec<(flm_agent::ToolCallId, String, String)> = Vec::new();

                for ev in events {
                    match ev {
                        flm_agent::StreamEvent::Reasoning(r) => reasoning_buf.push_str(&r),
                        flm_agent::StreamEvent::Content(c) => text_buf.push_str(&c),
                        flm_agent::StreamEvent::ToolCall(tc) => {
                            if let Some(name) = tc.name {
                                if let Some(slot) =
                                    extracted_calls.iter_mut().find(|(cid, _, _)| *cid == tc.id)
                                {
                                    slot.1 = name;
                                    slot.2 = tc.arguments_buffer;
                                } else {
                                    next_call_idx = next_call_idx.saturating_add(1);
                                    extracted_calls.push((tc.id, name, tc.arguments_buffer));
                                }
                            }
                        }
                    }
                }

                let trimmed_reasoning = reasoning_buf.trim();
                if !trimmed_reasoning.is_empty() {
                    append_or_merge_reasoning_part(&mut out, trimmed_reasoning.to_owned());
                }

                for (call_id, name, arguments) in extracted_calls {
                    if existing_tool_ids.insert(call_id.as_str().to_owned()) {
                        out.push(flm_agent::ContentPart::ToolCall {
                            id: call_id,
                            name,
                            arguments,
                        });
                    }
                }

                strip_unclosed_artifact_tail(&mut text_buf);
                let trimmed_text = text_buf.trim();
                if !trimmed_text.is_empty() {
                    append_or_merge_text_part(&mut out, trimmed_text.to_owned());
                }
            }
            flm_agent::ContentPart::Reasoning(r) => {
                if !r.trim().is_empty() {
                    append_or_merge_reasoning_part(&mut out, r);
                }
            }
            other => out.push(other),
        }
    }

    out
}

fn append_or_merge_reasoning_part(out: &mut Vec<flm_agent::ContentPart>, text: String) {
    if let Some(flm_agent::ContentPart::Reasoning(existing)) = out.last_mut() {
        if !existing.is_empty() && !existing.ends_with('\n') && !text.starts_with('\n') {
            existing.push('\n');
        }
        existing.push_str(&text);
    } else {
        out.push(flm_agent::ContentPart::Reasoning(text));
    }
}

fn append_or_merge_text_part(out: &mut Vec<flm_agent::ContentPart>, text: String) {
    if let Some(flm_agent::ContentPart::Text(existing)) = out.last_mut() {
        existing.push_str(&text);
    } else {
        out.push(flm_agent::ContentPart::Text(text));
    }
}

/// Paginated slice of the persisted active-branch trajectory (`[start_index..end_index)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryPage {
    /// Messages in chronological order within `[start_index..end_index)`.
    pub messages: Vec<TrajectoryMessage>,
    /// Total number of messages in the active branch trajectory.
    pub total_messages: usize,
    /// Inclusive start index of `messages` within the full trajectory.
    pub start_index: usize,
    /// Exclusive end index of `messages` within the full trajectory.
    pub end_index: usize,
    /// Whether older messages exist before `start_index`.
    pub has_older: bool,
    /// Index of every human prompt in the trajectory for the jump bar.
    pub human_prompt_anchors: Vec<HumanPromptAnchor>,
    /// Total context token count across this trajectory page.
    #[serde(default)]
    pub total_tokens: u32,
}

/// Computes active context window occupancy in tokens from a sequence of [`TrajectoryMessage`]s (`L170.A.2`).
///
/// Each assistant turn's `stats.prompt_tokens` already includes the system prompt and all prior
/// conversation turns up to that point, so summing `prompt_tokens + tokens_generated` across every
/// assistant turn would quadratically double-count history (`O(N^2)`). Instead, anchor on the latest
/// message carrying a full-context `prompt_tokens > 0` measurement (or `tokens_generated` (`after_tokens`)
/// if that anchor is a compaction summary) and add `effective_tokens()` only for messages appended after it.
#[must_use]
pub fn compute_trajectory_context_tokens(messages: &[TrajectoryMessage]) -> u32 {
    if let Some(anchor_idx) = messages
        .iter()
        .rposition(|m| m.stats.as_ref().is_some_and(|st| st.prompt_tokens > 0))
        && let Some(anchor_msg) = messages.get(anchor_idx)
    {
        let anchor_tokens = if anchor_msg.is_compaction() {
            anchor_msg
                .stats
                .as_ref()
                .map_or(0, |st| st.tokens_generated.max(1))
        } else {
            anchor_msg.effective_tokens()
        };
        return messages
            .get(anchor_idx + 1..)
            .unwrap_or(&[])
            .iter()
            .fold(anchor_tokens, |acc, m| {
                acc.saturating_add(m.effective_tokens())
            });
    }
    messages
        .iter()
        .fold(0_u32, |acc, m| acc.saturating_add(m.effective_tokens()))
}

impl TrajectoryPage {
    /// Computes the total context token count across this trajectory page in Rust.
    #[must_use]
    pub fn total_tokens(&self) -> u32 {
        if self.total_tokens > 0 {
            return self.total_tokens;
        }
        compute_trajectory_context_tokens(&self.messages)
    }
}

/// Builds a tree-enriched [`TrajectoryPage`] over the active branch of `tree`.
///
/// `before_index` selects the exclusive end of the slice (defaults to the trajectory tail);
/// `limit` bounds the number of messages returned. Bulky payloads are truncated per
/// [`crate::store::MAX_INLINE_UI_PAYLOAD_BYTES`] exactly as [`build_message_page`] does.
///
/// # Errors
/// Returns [`ChatError`] if a node on the active branch cannot be enriched.
pub fn build_trajectory_page(
    tree: &ConversationTree,
    before_index: Option<usize>,
    limit: usize,
) -> Result<TrajectoryPage, ChatError> {
    let filtered_active: Vec<flm_agent::Message> = tree
        .active_messages()
        .into_iter()
        .filter(|m| {
            tree.nodes
                .get(&m.id)
                .is_none_or(|node| !is_empty_interrupted_placeholder(node))
        })
        .collect();
    let page = build_message_page(&filtered_active, before_index, limit);
    let mut messages = Vec::with_capacity(page.messages.len());
    for message in page.messages {
        let msg = TrajectoryMessage::from_tree(tree, message)?;
        messages.push(msg);
    }
    let total_tokens = compute_trajectory_context_tokens(&messages);
    Ok(TrajectoryPage {
        messages,
        total_messages: page.total_messages,
        start_index: page.start_index,
        end_index: page.end_index,
        has_older: page.has_older,
        human_prompt_anchors: page.human_prompt_anchors,
        total_tokens,
    })
}

/// Finds the untruncated [`TrajectoryMessage`] with `message_id` on the active branch of `tree`.
///
/// Returns `Ok(None)` if no active-branch message carries that identifier.
///
/// # Errors
/// Returns [`ChatError`] if the matching node cannot be enriched.
pub fn find_trajectory_message(
    tree: &ConversationTree,
    message_id: &MessageId,
) -> Result<Option<TrajectoryMessage>, ChatError> {
    let found = tree
        .active_messages()
        .into_iter()
        .find(|m| m.id == *message_id);
    match found {
        Some(message) => Ok(Some(TrajectoryMessage::from_tree(tree, message)?)),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ConversationId, PresetId};

    const TEST_CONVERSATION_ID: &str = "conv_trajectory_page_roundtrip";
    const TEST_USER_PROMPT: &str = "hello there";
    const TEST_ASSISTANT_REPLY: &str = "general kenobi";
    const TEST_PAGE_LIMIT: usize = 10;
    const TEST_COMPACTION_SUMMARY_ID: &str = "summary_node";
    const TEST_COMPACTION_SUMMARY_TEXT: &str = "summary of earlier turns";

    fn sample_tree() -> Result<ConversationTree, ChatError> {
        let mut tree = ConversationTree::new(
            ConversationId::new(TEST_CONVERSATION_ID.to_owned()),
            PresetId::assistant(),
        );
        tree.append_user_message(TEST_USER_PROMPT.to_owned(), Vec::new())?;
        tree.append_assistant_message(TEST_ASSISTANT_REPLY.to_owned())?;
        Ok(tree)
    }

    #[test]
    fn trajectory_page_serde_round_trip_is_lossless() -> Result<(), ChatError> {
        let tree = sample_tree()?;
        let page = build_trajectory_page(&tree, None, TEST_PAGE_LIMIT)?;
        assert_eq!(page.total_messages, 2);
        assert_eq!(page.messages.len(), 2);
        assert!(!page.has_older);
        assert_eq!(page.human_prompt_anchors.len(), 1);

        let json = serde_json::to_string(&page)?;
        let decoded: TrajectoryPage = serde_json::from_str(&json)?;
        assert_eq!(decoded, page);
        assert!(page.total_tokens > 0);
        assert_eq!(page.total_tokens, page.total_tokens());
        assert_eq!(decoded.total_tokens, page.total_tokens);
        Ok(())
    }

    #[test]
    fn compaction_summary_without_meta_timestamp_uses_node_creation_time() -> Result<(), ChatError>
    {
        let mut tree = sample_tree()?;
        let mut summary = flm_agent::Message::user(TEST_COMPACTION_SUMMARY_TEXT);
        summary.id = MessageId::new(TEST_COMPACTION_SUMMARY_ID.to_owned());
        summary.meta.created_at = None;
        tree.apply_compacted_messages(std::slice::from_ref(&summary));

        let node_created_at = tree
            .nodes
            .get(&summary.id)
            .map(|node| node.created_at)
            .ok_or_else(|| ChatError::MessageNotFound {
                id: summary.id.clone(),
            })?;
        let page = build_trajectory_page(&tree, None, TEST_PAGE_LIMIT)?;
        assert_eq!(page.messages.len(), 1);
        for message in &page.messages {
            assert_eq!(message.created_at_secs, Some(node_created_at));
        }
        Ok(())
    }

    #[test]
    fn find_trajectory_message_returns_enriched_message_or_none() -> Result<(), ChatError> {
        let tree = sample_tree()?;
        let page = build_trajectory_page(&tree, None, TEST_PAGE_LIMIT)?;
        let last = page.messages.last().ok_or_else(|| ChatError::Internal {
            details: "sample page is empty".to_owned(),
        })?;
        let found = find_trajectory_message(&tree, &last.id)?;
        assert_eq!(found.as_ref(), Some(last));
        assert_eq!(last.role, flm_agent::Role::Assistant);
        assert_eq!(last.sibling_branches.len(), 1);
        assert_eq!(last.active_sibling_index, 0);

        let missing = find_trajectory_message(&tree, &MessageId::new("absent".to_owned()))?;
        assert!(missing.is_none());
        Ok(())
    }

    #[test]
    fn normalize_assistant_content_extracts_think_and_filters_empty_interrupted_nodes()
    -> Result<(), ChatError> {
        let mut tree = ConversationTree::new(
            ConversationId::new("conv_normalize_think".to_owned()),
            PresetId::assistant(),
        );
        tree.append_user_message("Explain KV cache".to_owned(), Vec::new())?;
        let empty_interrupted = tree.append_assistant_placeholder(None)?;
        if let Some(node) = tree.nodes.get_mut(&empty_interrupted) {
            node.execution_status = Some(TurnExecutionStatus::Interrupted);
        }
        let resumed_id = tree.regenerate_assistant_message(&empty_interrupted, None)?;
        let delta = crate::events::ChatEvent::Delta {
            text: "<think>Analyzing GQA pages</think>KV cache stores keys and values.".to_owned(),
        };
        tree.apply_event_to_active_message(&delta)?;
        if let Some(node) = tree.nodes.get_mut(&resumed_id) {
            node.execution_status = Some(TurnExecutionStatus::Completed);
        }

        let page = build_trajectory_page(&tree, None, TEST_PAGE_LIMIT)?;
        assert_eq!(page.messages.len(), 2);
        let asst = page.messages.get(1).ok_or_else(|| ChatError::Internal {
            details: "expected second message".to_owned(),
        })?;
        assert_eq!(
            asst.sibling_branches.len(),
            1,
            "empty interrupted placeholder sibling must not inflate sibling_branches"
        );
        assert_eq!(
            asst.content,
            vec![
                flm_agent::ContentPart::Reasoning("Analyzing GQA pages".to_owned()),
                flm_agent::ContentPart::Text("KV cache stores keys and values.".to_owned()),
            ]
        );
        Ok(())
    }

    #[test]
    fn trajectory_page_total_tokens_anchors_on_latest_turn_instead_of_cumulative_sum()
    -> Result<(), ChatError> {
        let mut tree = ConversationTree::new(
            ConversationId::new("conv_total_tokens_anchor".to_owned()),
            PresetId::assistant(),
        );
        for (idx, (prompt_tok, gen_tok)) in [(120_u32, 30_u32), (170, 40), (230, 50)]
            .into_iter()
            .enumerate()
        {
            tree.append_user_message(format!("Turn {idx} question"), Vec::new())?;
            tree.append_assistant_message(format!("Turn {idx} reply"))?;
            let stats = TurnStats {
                prompt_tokens: prompt_tok,
                tokens_generated: gen_tok,
                ..TurnStats::default()
            };
            tree.apply_event_to_active_message(&crate::events::ChatEvent::Done {
                reason: crate::types::FinishReason::Stop,
                usage: crate::types::Usage {
                    prompt_tokens: prompt_tok,
                    completion_tokens: gen_tok,
                    total_tokens: prompt_tok + gen_tok,
                },
                stats,
            })?;
        }
        let page = build_trajectory_page(&tree, None, TEST_PAGE_LIMIT)?;
        assert_eq!(
            page.total_tokens,
            230 + 50,
            "total_tokens must reflect active context occupancy (latest prompt_tokens + tokens_generated), not the cumulative sum across all turns"
        );
        Ok(())
    }

    #[test]
    fn tool_result_durations_survive_persistence_and_reach_trajectory_page() -> Result<(), ChatError>
    {
        use crate::{
            events::ChatEvent,
            types::{ToolCallId, ToolName},
        };

        const STEP0_REASONING: &str = "Then reply briefly once both files exist.";
        const STEP1_REASONING: &str = "Both files have been written successfully.";
        let calls = [("call_index", 199_u64), ("call_style", 148_u64)];

        let mut tree = ConversationTree::new(
            ConversationId::new("conv_tool_durations".to_owned()),
            PresetId::assistant(),
        );
        tree.append_user_message("Build a tiny website".to_owned(), Vec::new())?;
        tree.append_assistant_placeholder(None)?;
        tree.apply_event_to_active_message(&ChatEvent::Reasoning {
            text: STEP0_REASONING.to_owned(),
        })?;
        for (id, _) in calls {
            tree.apply_event_to_active_message(&ChatEvent::ToolCall {
                id: ToolCallId::new(id),
                name: ToolName::new("file_write"),
                args_delta: "{}".to_owned(),
            })?;
        }
        for (id, ms) in calls {
            tree.apply_event_to_active_message(&ChatEvent::ToolResult {
                id: ToolCallId::new(id),
                ok: true,
                preview: "ok".to_owned(),
                duration: std::time::Duration::from_millis(ms),
            })?;
        }
        tree.apply_event_to_active_message(&ChatEvent::Reasoning {
            text: STEP1_REASONING.to_owned(),
        })?;
        tree.apply_event_to_active_message(&ChatEvent::Delta {
            text: "Done.".to_owned(),
        })?;

        // Round-trip through the persisted JSON form, exactly as the store reloads it.
        let persisted = serde_json::to_vec(&tree)?;
        let reloaded: ConversationTree = serde_json::from_slice(&persisted)?;
        let page = build_trajectory_page(&reloaded, None, TEST_PAGE_LIMIT)?;
        let asst = page.messages.last().ok_or_else(|| ChatError::Internal {
            details: "expected assistant message".to_owned(),
        })?;

        let expected: Vec<ToolCallTiming> = calls
            .iter()
            .map(|(id, ms)| ToolCallTiming {
                id: ToolCallId::new(*id),
                duration_ms: *ms,
            })
            .collect();
        assert_eq!(asst.tool_timings, expected);
        let reasoning_parts: Vec<&str> = asst
            .content
            .iter()
            .filter_map(|p| match p {
                flm_agent::ContentPart::Reasoning(r) => Some(r.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            reasoning_parts,
            vec![STEP0_REASONING, STEP1_REASONING],
            "per-step reasoning must stay in distinct parts for the UI to separate"
        );

        let json = serde_json::to_string(&page)?;
        let decoded: TrajectoryPage = serde_json::from_str(&json)?;
        assert_eq!(decoded, page);
        Ok(())
    }
}

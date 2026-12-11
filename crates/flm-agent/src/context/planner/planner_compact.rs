//! Focus-guided and LLM-summarized context compaction (`L78.F.1`, `L116`).
//!
//! Combines:
//! 1. **Non-System-Prompt Incremental Input Slicing (`build_summarise_turn_items`)**:
//!    Strictly excludes `Role::System` (`messages[0]`), `tools: &[ToolSpec]`, and the protected
//!    recent tail (`tail_idx..`). Only the newly evicted non-system turns (`messages[1..tail_idx]`)
//!    plus any prior rolling prose summary (`role = "previous_summary"`) are sent to the active
//!    `InferenceBackend` with `tools: Vec::new()`.
//! 2. **Dynamic Prose Summary Token Budget (`compute_compaction_summary_token_budget`)**:
//!    Allocates `512..=2,048` tokens (`1/6` of the post-system/post-tail available budget)
//!    exclusively for the LLM's semantic prose summary, keeping structural XML blocks separate
//!    so tool calls and system prompts never squeeze the summary budget.
//! 3. **Timely Progress Notification & Deterministic Structural Post-Assertion**:
//!    Emits `ContextCompactionStarted` *before* the LLM summarization turn begins and
//!    deterministically grafts `<preserved_user_prompts>`, `<preserved_workspace_files>`,
//!    `<preserved_active_skills>`, and `<preserved_bookmarks>` into the summary node before
//!    emitting `ContextCompacted`.

use std::fmt::Write as _;

use super::{
    BookmarkStore, ContentPart, ContextCompactedEvent, ContextError, ContextPlanner, Message, Role,
    SUMMARY_MESSAGE_PREFIX, SUMMARY_NODE_FOOTER, SUMMARY_NODE_HEADER, ToolSpec, escape_xml_text,
    find_earliest_summary_section_cut,
};
use crate::{
    backend::{GenerateRequest, InferenceBackend, TokenEvent},
    types::TokenCount,
};

/// Minimum token budget reserved for the LLM's semantic prose summary during compaction.
pub(super) const MIN_COMPACTION_SUMMARY_TOKENS: u32 = 512;

/// Default token budget for the LLM's semantic prose summary when plenty of context headroom exists.
pub(super) const DEFAULT_COMPACTION_SUMMARY_TOKENS: u32 = 1024;

/// Maximum token budget for the LLM's semantic prose summary on large (`32k–256k+`) context windows.
pub(super) const MAX_COMPACTION_SUMMARY_TOKENS: u32 = 2048;

/// Role identifier for prior rolling summary items in compaction prompts.
pub const ROLE_PREVIOUS_SUMMARY: &str = "previous_summary";
/// CLI flag specifying a compaction summarizer model (`--model <id>`).
pub const FLAG_COMPACT_MODEL: &str = "--model";
/// CLI flag alias specifying a compaction summarizer model (`--compactor <id>`).
pub const FLAG_COMPACT_COMPACTOR: &str = "--compactor";
/// CLI flag specifying focus instructions (`--focus "<instructions>"`).
pub const FLAG_COMPACT_FOCUS: &str = "--focus";

/// Computes the optimal output token budget exclusively for the LLM's semantic prose summary,
/// after accounting for `Role::System`, `tools`, the protected recent tail (`tail_idx..`),
/// and the deterministic XML anchor blocks.
#[must_use]
pub(super) fn compute_compaction_summary_token_budget(
    available_tokens: u32,
    retained_non_summary_tokens: u32,
) -> u32 {
    let headroom = available_tokens.saturating_sub(retained_non_summary_tokens);
    if headroom == 0 {
        return MIN_COMPACTION_SUMMARY_TOKENS;
    }
    headroom
        .wrapping_div(6)
        .clamp(MIN_COMPACTION_SUMMARY_TOKENS, MAX_COMPACTION_SUMMARY_TOKENS)
}

/// Request parameters for focus-guided context compaction (`/compact [mode] [--model <id>] [--focus "<instructions>"]`, `L78.F.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompactionRequest {
    /// Optional compaction mode (`"auto"`, `"full"`, `"aggressive"`).
    pub mode: Option<String>,
    /// Optional user focus directive specifying facts that must be retained verbatim (`L78.F.1`).
    pub focus_instructions: Option<String>,
    /// Optional model identifier to use as the compaction summarizer (`--model <id>` / `--compactor <id>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compactor_model: Option<String>,
}

impl CompactionRequest {
    /// Creates a [`CompactionRequest`] with explicit focus instructions.
    #[must_use]
    pub fn with_focus(focus_instructions: impl Into<String>) -> Self {
        Self {
            mode: None,
            focus_instructions: Some(focus_instructions.into()),
            compactor_model: None,
        }
    }

    /// Sets an explicit compaction summarizer model identifier.
    #[must_use]
    pub fn with_compactor_model(mut self, model_id: impl Into<String>) -> Self {
        let trimmed = model_id.into();
        if !trimmed.trim().is_empty() {
            self.compactor_model = Some(trimmed.trim().to_owned());
        }
        self
    }
}

/// Parses `/compact [mode] [--model <id>] [--focus "<instructions>"]` CLI arguments into a [`CompactionRequest`] (`L78.F.1`).
#[must_use]
pub fn parse_compact_command_args(raw_args: &str) -> CompactionRequest {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return CompactionRequest::default();
    }
    let mut compactor_model = None;
    let mut working = trimmed.to_owned();
    for flag in [FLAG_COMPACT_MODEL, FLAG_COMPACT_COMPACTOR] {
        if let Some(flag_idx) = working.find(flag) {
            let after_flag = working[flag_idx + flag.len()..].trim_start();
            let after_eq = after_flag
                .strip_prefix('=')
                .map_or(after_flag, str::trim_start);
            let value_end = after_eq.find(char::is_whitespace).unwrap_or(after_eq.len());
            let model_val = after_eq[..value_end]
                .trim_matches(|c| c == '"' || c == '\'')
                .trim();
            if !model_val.is_empty() {
                compactor_model = Some(model_val.to_owned());
            }
            let prefix = working[..flag_idx].trim_end();
            let suffix = after_eq[value_end..].trim_start();
            format!("{prefix} {suffix}").trim().clone_into(&mut working);
        }
    }
    if let Some(focus_idx) = working.find(FLAG_COMPACT_FOCUS) {
        let before = working[..focus_idx].trim();
        let after = working[focus_idx + FLAG_COMPACT_FOCUS.len()..].trim();
        let after = after.strip_prefix('=').map_or(after, str::trim);
        let unquoted = after
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| after.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(after)
            .trim();
        return CompactionRequest {
            mode: (!before.is_empty()).then(|| before.to_owned()),
            focus_instructions: (!unquoted.is_empty()).then(|| unquoted.to_owned()),
            compactor_model,
        };
    }
    CompactionRequest {
        mode: (!working.is_empty()).then_some(working),
        focus_instructions: None,
        compactor_model,
    }
}

/// Max character budget for tool-call arguments included in the LLM summarization digest.
const TOOL_CALL_ARGS_SUMMARY_EXCERPT_CHARS: usize = 240;

/// Max character budget for tool-result outputs included in the LLM summarization digest
/// (split head + tail so compiler errors, stack traces, and test verdicts at the end survive).
const TOOL_RESULT_SUMMARY_EXCERPT_CHARS: usize = 480;

/// Formats `text` with head + tail preservation when exceeding `max_chars`, so trailing errors,
/// tracebacks, and test verdicts are never discarded by blind prefix slicing.
fn format_head_tail_excerpt(text: &str, max_chars: usize) -> String {
    let total_chars = text.chars().count();
    if total_chars <= max_chars || max_chars < 16 {
        return text.to_owned();
    }
    let half = max_chars.div_euclid(2);
    let head: String = text.chars().take(half).collect();
    let tail_skip = total_chars.saturating_sub(half);
    let tail: String = text.chars().skip(tail_skip).collect();
    let omitted = total_chars.saturating_sub(half.saturating_mul(2));
    format!("{head} [... {omitted} chars omitted ...] {tail}")
}

/// Computes the exclusive slice index into `original` containing strictly the messages evicted
/// from `compacted` (everything before the earliest surviving non-system, non-summary message).
/// Uses unique non-empty [`MessageId`]s when available, and falls back to exact suffix count
/// alignment when callers construct messages with empty/duplicate IDs (e.g. `Message::new`).
fn evicted_prefix_end_idx(original: &[Message], compacted: &[Message]) -> usize {
    let is_dialogue =
        |m: &Message| m.role != Role::System && !m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX);
    let surviving: Vec<&Message> = compacted.iter().filter(|m| is_dialogue(m)).collect();
    let Some(first_kept) = surviving.first() else {
        return original.len();
    };
    let kept_id = first_kept.id.as_str();
    if !kept_id.is_empty() {
        let matches: Vec<usize> = original
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| (is_dialogue(m) && m.id.as_str() == kept_id).then_some(idx))
            .collect();
        if let [unique_idx] = matches.as_slice() {
            return *unique_idx;
        }
    }
    let orig_dialogue_indices: Vec<usize> = original
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| is_dialogue(m).then_some(idx))
        .collect();
    let evicted_count = orig_dialogue_indices.len().saturating_sub(surviving.len());
    orig_dialogue_indices
        .get(evicted_count)
        .copied()
        .unwrap_or(original.len())
}

/// Extracts only the non-system-prompt, non-tail evicted turns (`messages[1..tail_idx]`) plus
/// any prior rolling prose summary (`role = "previous_summary"`) so the LLM summarization turn
/// never wastes context tokens on `Role::System`, tool schemas, or protected tail messages.
fn build_summarise_turn_items(
    messages: &[Message],
    tail_idx: usize,
) -> Vec<crate::prompts::summarise_task::ParamsTurnsItem> {
    let mut items = Vec::new();
    let end = tail_idx.min(messages.len());
    for msg in messages.iter().take(end) {
        if msg.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX) {
            // Carry forward only the clean prose body from an earlier compaction cycle (`Compaction #1`),
            // stripping XML anchor blocks (`<preserved_*>`) which are already preserved deterministically.
            if let Some(ContentPart::Text(raw)) = msg.content.first() {
                let inner = raw
                    .strip_prefix(SUMMARY_NODE_HEADER)
                    .unwrap_or(raw.as_str());
                let inner = inner.strip_suffix(SUMMARY_NODE_FOOTER).unwrap_or(inner);
                let xml_cut = find_earliest_summary_section_cut(inner).unwrap_or(inner.len());
                let prior_prose = inner[..xml_cut].trim();
                if !prior_prose.is_empty() {
                    items.push(
                        crate::prompts::summarise_task::ParamsTurnsItem::builder()
                            .role(ROLE_PREVIOUS_SUMMARY)
                            .content(prior_prose)
                            .build(),
                    );
                }
            }
            continue;
        }
        if msg.role == Role::System {
            continue;
        }
        let mut content_buf = String::new();
        for part in &msg.content {
            match part {
                ContentPart::Text(t) => content_buf.push_str(t),
                ContentPart::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    let args_preview =
                        format_head_tail_excerpt(arguments, TOOL_CALL_ARGS_SUMMARY_EXCERPT_CHARS);
                    content_buf.push_str(" [tool_call(");
                    content_buf.push_str(id.as_str());
                    content_buf.push_str("): ");
                    content_buf.push_str(name);
                    content_buf.push('(');
                    content_buf.push_str(&args_preview);
                    content_buf.push_str(")]");
                }
                ContentPart::ToolResult { id, output, .. } => {
                    let preview =
                        format_head_tail_excerpt(output, TOOL_RESULT_SUMMARY_EXCERPT_CHARS);
                    content_buf.push_str(" [tool_result(");
                    content_buf.push_str(id.as_str());
                    content_buf.push_str("): ");
                    content_buf.push_str(&preview);
                    content_buf.push(']');
                }
                ContentPart::Reasoning(_) => {}
            }
        }
        let trimmed = content_buf.trim();
        if !trimmed.is_empty() {
            items.push(
                crate::prompts::summarise_task::ParamsTurnsItem::builder()
                    .role(msg.role.as_str())
                    .content(trimmed)
                    .build(),
            );
        }
    }
    items
}

async fn run_single_llm_compaction_pass(
    backend: &dyn InferenceBackend,
    turn_items: &[crate::prompts::summarise_task::ParamsTurnsItem],
    focus_instructions: Option<&str>,
    summary_token_budget: u32,
) -> Option<String> {
    if turn_items.is_empty() {
        return None;
    }
    let prompt = crate::prompts::render_summarise_prompt_with_focus(turn_items, focus_instructions);
    let req = GenerateRequest {
        // Send ONLY the non-system-prompt turn digest with `tools: Vec::new()` so neither
        // the system prompt nor the tool schema catalog consumes compaction tokens.
        messages: vec![Message::new(Role::User, prompt)],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: None,
        top_k: None,
        min_p: None,
        max_tokens: Some(TokenCount::new(summary_token_budget)),
        session_id: None,
        priority: flm_config::RunPriority::Interactive,
        mode: flm_config::SessionExecutionMode::Standard,
        enable_thinking: Some(false),
        reasoning_budget: None,
        seed: None,
        partial_token_ids: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };

    let mut handle = match backend.generate(req).await {
        Ok(h) => h,
        Err(err) => {
            tracing::warn!(
                error = %err,
                "Planner compaction LLM summary generation failed; using structural compaction"
            );
            return None;
        }
    };
    let mut llm_summary = String::new();
    while let Some(evt) = handle.next_event().await {
        if let TokenEvent::Content(chunk) = evt {
            llm_summary.push_str(&chunk);
        }
    }
    let cleaned = crate::prompts::strip_inline_think_blocks(&llm_summary)
        .trim()
        .to_owned();
    (!cleaned.is_empty()).then_some(cleaned)
}

/// Runs LLM compaction summarization over `turn_items`, automatically partitioning `turn_items`
/// into sequential map-reduce slices whenever the evicted history exceeds `backend`'s context window
/// (e.g. when switching from a 128k model to a 4k model and summarizing with the 4k model).
async fn run_llm_compaction_summary_turn(
    backend: &dyn InferenceBackend,
    turn_items: &[crate::prompts::summarise_task::ParamsTurnsItem],
    focus_instructions: Option<&str>,
    summary_token_budget: u32,
) -> Option<String> {
    if turn_items.is_empty() {
        return None;
    }
    let backend_max_ctx = backend.caps().max_context_length.get().max(512);
    let clamped_out_budget = summary_token_budget.min(backend_max_ctx.div_euclid(3).max(128));
    let max_input_tokens = backend_max_ctx
        .saturating_sub(clamped_out_budget)
        .saturating_sub(256)
        .max(256);
    let max_slice_chars = (max_input_tokens as usize).saturating_mul(3).max(512);

    let total_chars: usize = turn_items.iter().map(|it| it.content.len() + 24).sum();
    if total_chars <= max_slice_chars {
        return run_single_llm_compaction_pass(
            backend,
            turn_items,
            focus_instructions,
            clamped_out_budget,
        )
        .await;
    }

    let mut rolling_summary: Option<String> = None;
    let mut start = 0usize;
    while start < turn_items.len() {
        let mut slice_items = Vec::new();
        let mut used_chars = 0usize;
        if let Some(ref prev) = rolling_summary {
            used_chars = used_chars.saturating_add(prev.len() + 32);
            slice_items.push(
                crate::prompts::summarise_task::ParamsTurnsItem::builder()
                    .role(ROLE_PREVIOUS_SUMMARY)
                    .content(prev.as_str())
                    .build(),
            );
        }
        let item_budget = max_slice_chars.saturating_sub(used_chars).max(256);
        while let Some(item) = turn_items.get(start) {
            let item_len = item.content.len() + 24;
            if !slice_items.is_empty()
                && used_chars.saturating_add(item_len) > max_slice_chars
                && slice_items
                    .iter()
                    .any(|it| it.role != ROLE_PREVIOUS_SUMMARY)
            {
                break;
            }
            let content_cow = if item.content.len() > item_budget {
                let end_idx = item.content.floor_char_boundary(item_budget);
                format!("{}...", &item.content[..end_idx])
            } else {
                item.content.clone()
            };
            used_chars = used_chars.saturating_add(content_cow.len() + 24);
            slice_items.push(
                crate::prompts::summarise_task::ParamsTurnsItem::builder()
                    .role(item.role.clone())
                    .content(content_cow)
                    .build(),
            );
            start += 1;
        }
        let step_summary = run_single_llm_compaction_pass(
            backend,
            &slice_items,
            focus_instructions,
            clamped_out_budget,
        )
        .await?;
        rolling_summary = Some(step_summary);
    }
    rolling_summary
}

/// Deterministically replaces the rolling prose body inside `summary_msg` with `llm_summary`
/// while strictly asserting and preserving all structural XML anchor blocks (`<preserved_user_prompts>`,
/// `<preserved_bookmarks>`, `<preserved_workspace_files>`, `<preserved_active_skills>`),
/// returning `(sanitized_llm_summary, preserved_files_count, preserved_skills_count)`.
fn graft_llm_summary_and_assert_anchors(
    summary_msg: &mut Message,
    llm_summary: &str,
) -> (String, usize, usize) {
    let Some(ContentPart::Text(full_text)) = summary_msg.content.first_mut() else {
        return (String::new(), 0, 0);
    };
    let inner = full_text
        .strip_prefix(SUMMARY_NODE_HEADER)
        .unwrap_or(full_text.as_str());
    let inner = inner.strip_suffix(SUMMARY_NODE_FOOTER).unwrap_or(inner);

    let xml_start = find_earliest_summary_section_cut(inner).unwrap_or(inner.len());
    let had_untrusted_summary =
        inner[..xml_start].contains(crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN);
    let preserved_xml_tail = &inner[xml_start..];
    let preserved_files_count = preserved_xml_tail.matches("<file path=").count();
    let preserved_skills_count = if let (Some(s), Some(e)) = (
        preserved_xml_tail.find("<preserved_active_skills>"),
        preserved_xml_tail.find("</preserved_active_skills>"),
    ) && s < e
    {
        preserved_xml_tail[s + "<preserved_active_skills>".len()..e]
            .split(',')
            .filter(|item| !item.trim().is_empty())
            .count()
    } else {
        0
    };
    let sanitized_llm =
        escape_xml_text(&crate::hardening::neutralize_chatml_delimiters(llm_summary));
    if had_untrusted_summary {
        *full_text = format!(
            "{SUMMARY_NODE_HEADER}{}{sanitized_llm}{}{preserved_xml_tail}{SUMMARY_NODE_FOOTER}",
            crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN,
            crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE
        );
    } else {
        *full_text = format!(
            "{SUMMARY_NODE_HEADER}{sanitized_llm}{preserved_xml_tail}{SUMMARY_NODE_FOOTER}"
        );
    }
    (sanitized_llm, preserved_files_count, preserved_skills_count)
}

impl ContextPlanner {
    /// Plans and compacts `messages`, invoking `backend` to run an LLM summarization turn over any
    /// evicted non-system turns (`messages[1..tail_idx]`), emitting a timely `on_compaction_started`
    /// callback *before* the LLM pass starts, and deterministically post-asserting all structural
    /// anchors (`<preserved_user_prompts>`, `<preserved_workspace_files>`, `<preserved_active_skills>`,
    /// `<preserved_bookmarks>`, and `tail_idx..`).
    ///
    /// # Errors
    /// Returns [`ContextError`] if pinned system + tool tokens exceed the context budget.
    pub async fn plan_and_compact_with_backend_and_progress<F>(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
        backend: Option<&dyn InferenceBackend>,
        mut on_compaction_started: F,
    ) -> Result<(Vec<Message>, Option<ContextCompactedEvent>), ContextError>
    where
        F: FnMut(u32, u32, u32, u32) + Send,
    {
        let (mut compacted, mut opt_event) =
            self.plan_and_compact_with_bookmarks(messages, tools, bookmarks)?;

        let effective_backend = self.select_compaction_backend(backend);
        if opt_event.is_some()
            && let Some(ref ms) = self.memory_store
            && ms.is_enabled()
            && ms.len() > 1
        {
            let _mem_rep = ms.condense_deterministic();
        }
        if let (Some(event), Some(llm_backend)) = (opt_event.as_mut(), effective_backend)
            && event.evicted_turns > 0
        {
            // Summarize strictly the actually evicted prefix (plus any prior summary), never
            // duplicating turns that remained verbatim in `compacted`.
            let evicted_end = evicted_prefix_end_idx(messages, &compacted);
            let turn_items = build_summarise_turn_items(messages, evicted_end);
            if !turn_items.is_empty() {
                let available_tokens = self.config.available_tokens();
                let summary_token_budget =
                    compute_compaction_summary_token_budget(available_tokens, event.after_tokens);

                // Notify the user/UI immediately BEFORE starting the LLM summarization turn!
                on_compaction_started(
                    event.before_tokens,
                    available_tokens,
                    event.evicted_turns,
                    summary_token_budget,
                );

                if let Some(llm_summary) = run_llm_compaction_summary_turn(
                    llm_backend,
                    &turn_items,
                    None,
                    summary_token_budget,
                )
                .await
                {
                    let (grafted, files_count, skills_count) = self
                        .graft_llm_summary_within_budget(
                            &mut compacted,
                            tools,
                            &llm_summary,
                            available_tokens,
                        );
                    if !grafted.is_empty() {
                        event.summary_preview = format!(
                            "[LLM Summary · {} files & {} skills preserved] {}",
                            files_count,
                            skills_count,
                            Self::truncate_preview(&grafted)
                        );
                    }
                    event.after_tokens = self.estimate_total(&compacted, tools);
                    super::planner_tail::stamp_summary_message_token_stats(
                        &mut compacted,
                        event.summary_message_id.as_ref(),
                        event.before_tokens,
                        event.after_tokens,
                    );
                }
            }
        }

        Ok((compacted, opt_event))
    }

    /// Grafts `llm_summary` into the summary node while keeping every `<preserved_*>` XML anchor
    /// intact and trimming only the prose body on a UTF-8 boundary if grafting exceeds `available`.
    fn graft_llm_summary_within_budget(
        &self,
        compacted: &mut [Message],
        tools: &[ToolSpec],
        llm_summary: &str,
        available: u32,
    ) -> (String, usize, usize) {
        let Some(sum_idx) = compacted
            .iter()
            .position(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
        else {
            return (String::new(), 0, 0);
        };
        let Some(sum_msg) = compacted.get_mut(sum_idx) else {
            return (String::new(), 0, 0);
        };
        let (grafted, files_count, skills_count) =
            graft_llm_summary_and_assert_anchors(sum_msg, llm_summary);
        if self.estimate_total(compacted, tools) <= available {
            return (grafted, files_count, skills_count);
        }
        // Binary-search the longest UTF-8 prefix of `llm_summary` that keeps total tokens `<= available`.
        let mut lo = 0usize;
        let mut hi = llm_summary.len();
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let cut = llm_summary.floor_char_boundary(mid);
            let candidate = if cut == 0 {
                String::new()
            } else {
                format!("{}...", &llm_summary[..cut])
            };
            if let Some(slot) = compacted.get_mut(sum_idx) {
                let _trial_graft = graft_llm_summary_and_assert_anchors(slot, &candidate);
            }
            if self.estimate_total(compacted, tools) <= available {
                lo = mid;
            } else {
                hi = mid.saturating_sub(1);
            }
        }
        let final_cut = llm_summary.floor_char_boundary(lo);
        let final_prose = if final_cut == 0 {
            String::new()
        } else {
            format!("{}...", &llm_summary[..final_cut])
        };
        compacted.get_mut(sum_idx).map_or_else(
            || (String::new(), 0, 0),
            |slot| graft_llm_summary_and_assert_anchors(slot, &final_prose),
        )
    }

    /// Convenience wrapper around [`Self::plan_and_compact_with_backend_and_progress`] without a start callback.
    ///
    /// # Errors
    /// Returns [`ContextError`] if pinned system + tool tokens exceed the context budget.
    pub async fn plan_and_compact_with_backend(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
        backend: Option<&dyn InferenceBackend>,
    ) -> Result<(Vec<Message>, Option<ContextCompactedEvent>), ContextError> {
        self.plan_and_compact_with_backend_and_progress(
            messages,
            tools,
            bookmarks,
            backend,
            |_, _, _, _| {},
        )
        .await
    }

    /// Executes focus-guided compaction using a [`CompactionRequest`] (`L78.F.1`).
    pub fn compact_with_request(
        &self,
        messages: &mut Vec<Message>,
        tools: &[ToolSpec],
        bookmarks: &BookmarkStore,
        request: &CompactionRequest,
    ) -> ContextCompactedEvent {
        let focus_opt = request
            .focus_instructions
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let mut retained_facts = Vec::new();
        let mut turn_items = Vec::new();
        if let Some(focus) = focus_opt {
            let keywords: Vec<String> = focus
                .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                .filter(|w| w.len() >= 3)
                .map(str::to_lowercase)
                .collect();
            for msg in messages.iter().filter(|m| m.role != Role::System) {
                for part in &msg.content {
                    if let ContentPart::Text(t) = part {
                        turn_items.push(
                            crate::prompts::summarise_task::ParamsTurnsItem::builder()
                                .role(format!("{:?}", msg.role).to_lowercase())
                                .content(t.as_str())
                                .build(),
                        );
                        let lower = t.to_lowercase();
                        if keywords.iter().any(|kw| lower.contains(kw)) {
                            retained_facts.push(t.clone());
                        }
                    }
                }
            }
        }
        let mut event = self.force_compact(messages, tools, bookmarks);
        if let Some(focus) = focus_opt {
            let rendered =
                crate::prompts::render_summarise_prompt_with_focus(&turn_items, Some(focus));
            if let Some(summary_msg) = messages
                .iter_mut()
                .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
                && let Some(ContentPart::Text(summary_text)) = summary_msg.content.first_mut()
            {
                let _fmt_res = write!(
                    summary_text,
                    "\n<focus_directive>{}</focus_directive>\n",
                    escape_xml_text(focus)
                );
                if !retained_facts.is_empty() {
                    summary_text.push_str("<focused_retained_facts>\n");
                    for fact in &retained_facts {
                        let _fmt_res = writeln!(summary_text, "- {}", escape_xml_text(fact));
                    }
                    summary_text.push_str("</focused_retained_facts>\n");
                }
                if rendered.contains("<focus_directive>") || !focus.trim().is_empty() {
                    event.summary_preview = format!("[Focus: {focus}] {}", event.summary_preview);
                }
            }
            event.after_tokens = self.estimate_total(messages, tools);
        }
        event
    }

    /// Executes focus-guided compaction with an active [`InferenceBackend`] agent summarization turn (`L116`).
    pub async fn compact_with_request_and_backend(
        &self,
        messages: &mut Vec<Message>,
        tools: &[ToolSpec],
        bookmarks: &BookmarkStore,
        request: &CompactionRequest,
        backend: &dyn InferenceBackend,
    ) -> ContextCompactedEvent {
        let preserved_turns = self.policy.preserved_recent_turns.max(1);
        let tail_idx = Self::protected_tail_start_idx(messages, preserved_turns);
        let mut turn_items = build_summarise_turn_items(messages, tail_idx);
        if turn_items.is_empty() {
            turn_items = build_summarise_turn_items(messages, messages.len());
        }
        let focus_opt = request
            .focus_instructions
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let mut event = self.compact_with_request(messages, tools, bookmarks, request);
        let summary_token_budget = compute_compaction_summary_token_budget(
            self.config.available_tokens(),
            event.after_tokens,
        )
        .max(DEFAULT_COMPACTION_SUMMARY_TOKENS);

        let effective_backend = self
            .select_compaction_backend(Some(backend))
            .unwrap_or(backend);
        if let Some(llm_summary) = run_llm_compaction_summary_turn(
            effective_backend,
            &turn_items,
            focus_opt,
            summary_token_budget,
        )
        .await
            && let Some(summary_msg) = messages
                .iter_mut()
                .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
        {
            let (grafted, files_count, skills_count) =
                graft_llm_summary_and_assert_anchors(summary_msg, &llm_summary);
            if !grafted.is_empty() {
                let badge = format!(
                    "[LLM Summary · {files_count} files & {skills_count} skills preserved]"
                );
                event.summary_preview = match focus_opt {
                    Some(f) => format!("[Focus: {f}] {badge} {}", Self::truncate_preview(&grafted)),
                    None => format!("{badge} {}", Self::truncate_preview(&grafted)),
                };
            }
            event.after_tokens = self.estimate_total(messages, tools);
        }
        event
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;
    use crate::{
        backend::{BackendCaps, ExecutionPath, GenerateFuture, GenerationHandle, NextEventFuture},
        message::MessageMeta,
        types::ToolCallId,
    };

    #[derive(Debug)]
    struct MockSummariserBackend {
        caps: BackendCaps,
        calls: AtomicUsize,
        last_max_tokens: AtomicUsize,
    }

    impl MockSummariserBackend {
        fn new() -> Self {
            Self::with_context_len(32_768)
        }

        fn with_context_len(max_ctx: u32) -> Self {
            Self {
                caps: BackendCaps {
                    max_context_length: TokenCount::new(max_ctx),
                    supports_reasoning: true,
                    supports_tools: true,
                    execution_path: ExecutionPath::Remote,
                },
                calls: AtomicUsize::new(0),
                last_max_tokens: AtomicUsize::new(0),
            }
        }
    }

    #[derive(Debug)]
    struct SingleChunkHandle(Option<String>);

    impl GenerationHandle for SingleChunkHandle {
        fn next_event(&mut self) -> NextEventFuture<'_> {
            let next = self
                .0
                .take()
                .map(|s| TokenEvent::content_with_token_id(s, Some(1)));
            Box::pin(async move { next })
        }

        fn abort(&mut self) {}
    }

    impl InferenceBackend for MockSummariserBackend {
        fn caps(&self) -> &BackendCaps {
            &self.caps
        }

        fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            assert!(
                req.tools.is_empty(),
                "compaction summarization turn must NOT send tool schemas"
            );
            assert_eq!(
                req.messages.len(),
                1,
                "compaction summarization turn must send only the non-system-prompt turn digest"
            );
            assert!(
                !format!("{:?}", req.messages[0].content).contains("System prompt with <skills>"),
                "compaction summarization turn must exclude Role::System"
            );
            if let Some(mt) = req.max_tokens {
                self.last_max_tokens.store(mt.as_usize(), Ordering::SeqCst);
            }
            // Notice: the LLM summary intentionally omits the file path and initial user prompt
            // to prove that our deterministic post-assertion still preserves them 100%!
            let summary =
                "LLM_AGENT_TURN_SUMMARY: Designed the 5-slot active tier roster and pre-agent triage loop.".to_owned();
            Box::pin(async move {
                let handle: Box<dyn GenerationHandle> = Box::new(SingleChunkHandle(Some(summary)));
                Ok(handle)
            })
        }
    }

    #[tokio::test]
    async fn test_agent_turn_llm_summarization_plus_deterministic_post_assertion() {
        let planner = ContextPlanner::default();
        let bookmarks = BookmarkStore::new();
        let backend = Arc::new(MockSummariserBackend::new());
        let tools = vec![ToolSpec::new(
            "file_read".into(),
            "Read a file",
            serde_json::json!({"type": "object"}),
        )];

        let mut messages = vec![
            Message::new(Role::System, "System prompt with <skills> catalog"),
            Message::new(Role::User, "INITIAL GOAL: Never lose read files or skills."),
            Message {
                id: crate::MessageId::new("asst_1"),
                role: Role::Assistant,
                content: vec![
                    ContentPart::ToolCall {
                        id: ToolCallId::new("call_skill_1"),
                        name: "read_skill".to_owned(),
                        arguments: r#"{"name":"filesystem"}"#.to_owned(),
                    },
                    ContentPart::ToolCall {
                        id: ToolCallId::new("call_read_1"),
                        name: "file_read".to_owned(),
                        arguments: r#"{"path":"crates/flm-runtime/src/tier_scheduler.rs"}"#
                            .to_owned(),
                    },
                ],
                meta: MessageMeta::default(),
            },
            Message::new(Role::User, "Turn 2 user message"),
            Message::new(Role::Assistant, "Turn 2 assistant response"),
            Message::new(Role::User, "LAST USER PROMPT IN TAIL"),
        ];

        let event = planner
            .compact_with_request_and_backend(
                &mut messages,
                &tools,
                &bookmarks,
                &CompactionRequest::default(),
                backend.as_ref(),
            )
            .await;

        // 1. Verify the LLM agent summarization turn actually executed (`calls == 1`),
        // received >= 1024 output token budget, and excluded Role::System & tool schemas!
        assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
        assert!(backend.last_max_tokens.load(Ordering::SeqCst) >= 1024);
        assert!(
            event
                .summary_preview
                .contains("[LLM Summary · 1 files & 1 skills preserved]")
        );

        // 2. Verify the summary node contains BOTH the LLM semantic summary AND the deterministically asserted anchors
        // (even though the mock LLM output omitted the file path, skill, and initial user prompt)!
        let summary_node_text = format!("{:?}", messages[1].content);
        assert!(summary_node_text.contains("LLM_AGENT_TURN_SUMMARY"));
        assert!(summary_node_text.contains("INITIAL GOAL: Never lose read files or skills."));
        assert!(summary_node_text.contains("crates/flm-runtime/src/tier_scheduler.rs"));
        assert!(summary_node_text.contains("call_read_1"));
        assert!(
            summary_node_text
                .contains("<preserved_active_skills>filesystem</preserved_active_skills>")
        );

        // 3. Verify the last user prompt remains at the end of the conversation
        assert!(
            format!("{:?}", messages.last().expect("last").content)
                .contains("LAST USER PROMPT IN TAIL")
        );
    }

    #[tokio::test]
    async fn test_cross_model_compaction_uses_larger_compaction_backend_and_preserves_canonical_tools()
     {
        use crate::{
            context::{CharTokenEstimator, ContextBudgetConfig, PreservedFileOp},
            names::{
                TOOL_NAME_APPLY_PATCH, TOOL_NAME_EDIT_FILE, TOOL_NAME_MULTIEDIT,
                TOOL_NAME_READ_FILE, TOOL_NAME_WRITE_FILE,
            },
        };

        assert_eq!(
            PreservedFileOp::from_tool_name(TOOL_NAME_READ_FILE),
            Some(PreservedFileOp::Read)
        );
        assert_eq!(
            PreservedFileOp::from_tool_name(TOOL_NAME_WRITE_FILE),
            Some(PreservedFileOp::Write)
        );
        assert_eq!(
            PreservedFileOp::from_tool_name(TOOL_NAME_EDIT_FILE),
            Some(PreservedFileOp::Edit)
        );
        assert_eq!(
            PreservedFileOp::from_tool_name(TOOL_NAME_MULTIEDIT),
            Some(PreservedFileOp::Edit)
        );
        assert_eq!(
            PreservedFileOp::from_tool_name(TOOL_NAME_APPLY_PATCH),
            Some(PreservedFileOp::Patch)
        );

        let parsed_args = parse_compact_command_args(
            "full --model large-64k --focus \"preserve migration steps\"",
        );
        assert_eq!(parsed_args.mode.as_deref(), Some("full"));
        assert_eq!(parsed_args.compactor_model.as_deref(), Some("large-64k"));
        assert_eq!(
            parsed_args.focus_instructions.as_deref(),
            Some("preserve migration steps")
        );

        let small_active = Arc::new(MockSummariserBackend::with_context_len(1_024));
        let large_compactor = Arc::new(MockSummariserBackend::with_context_len(65_536));
        let large_dyn: Arc<dyn InferenceBackend> = large_compactor.clone();
        let small_budget = ContextBudgetConfig::from_backend_caps(small_active.caps(), None, 64);
        let planner = ContextPlanner::new(small_budget.clone(), Arc::new(CharTokenEstimator))
            .with_compaction_backend(large_dyn);

        let messages = vec![
            Message::new(Role::System, "Concise system persona."),
            Message::new(Role::User, "Turn 1: read and edit the workspace files."),
            Message {
                id: crate::MessageId::new("asst_tools_1"),
                role: Role::Assistant,
                content: vec![
                    ContentPart::ToolCall {
                        id: ToolCallId::new("c_read"),
                        name: TOOL_NAME_READ_FILE.to_owned(),
                        arguments: r#"{"path":"src/config.rs"}"#.to_owned(),
                    },
                    ContentPart::ToolCall {
                        id: ToolCallId::new("c_write"),
                        name: TOOL_NAME_WRITE_FILE.to_owned(),
                        arguments: r#"{"path":"src/new_mod.rs"}"#.to_owned(),
                    },
                    ContentPart::ToolCall {
                        id: ToolCallId::new("c_multi"),
                        name: TOOL_NAME_MULTIEDIT.to_owned(),
                        arguments: r#"{"edits":[{"path":"src/a.rs"},{"path":"src/b.rs"}]}"#
                            .to_owned(),
                    },
                ],
                meta: MessageMeta::default(),
            },
            Message::new(Role::User, "Turn 2: ".to_owned() + &"x".repeat(2_200)),
            Message::new(
                Role::Assistant,
                "Turn 2 reply: ".to_owned() + &"y".repeat(2_200),
            ),
            Message::new(Role::User, "Turn 3: final question on small model"),
        ];

        let (compacted, event_opt) = planner
            .plan_and_compact_with_backend(&messages, &[], None, Some(small_active.as_ref()))
            .await
            .expect("compaction succeeds when downsizing from 64k to 1k model");

        let ev = event_opt.expect("compaction event emitted");
        assert!(ev.after_tokens <= small_budget.available_tokens());
        assert_eq!(
            large_compactor.calls.load(Ordering::SeqCst),
            1,
            "larger compaction backend must execute the summarization pass"
        );
        assert_eq!(
            small_active.calls.load(Ordering::SeqCst),
            0,
            "small active model must not be burdened when larger compaction backend is attached"
        );
        let summary_xml = format!("{:?}", compacted[1].content);
        assert!(summary_xml.contains("src/config.rs"));
        assert!(summary_xml.contains("src/new_mod.rs"));
        assert!(summary_xml.contains("src/a.rs"));
        assert!(summary_xml.contains("src/b.rs"));
    }

    #[tokio::test]
    async fn test_chunked_map_reduce_llm_summarization_when_history_exceeds_small_summarizer_window()
     {
        use crate::context::{CharTokenEstimator, ContextBudgetConfig};

        let small_only = Arc::new(MockSummariserBackend::with_context_len(512));
        let budget = ContextBudgetConfig::from_backend_caps(small_only.caps(), None, 32);
        let planner = ContextPlanner::new(budget.clone(), Arc::new(CharTokenEstimator));

        let mut messages = vec![Message::new(Role::System, "Short sys.")];
        for i in 1..=6 {
            messages.push(Message::new(
                Role::User,
                format!("Turn {i} user payload: {}", "alpha ".repeat(180)),
            ));
            messages.push(Message::new(
                Role::Assistant,
                format!("Turn {i} assistant payload: {}", "beta ".repeat(180)),
            ));
        }
        messages.push(Message::new(Role::User, "Final user turn."));

        let (compacted, event_opt) = planner
            .plan_and_compact_with_backend(&messages, &[], None, Some(small_only.as_ref()))
            .await
            .expect("chunked map-reduce compaction succeeds on 512-token model");
        let ev = event_opt.expect("event emitted");
        assert!(ev.after_tokens <= budget.available_tokens());
        assert!(
            small_only.calls.load(Ordering::SeqCst) >= 2,
            "evicted history exceeding 512-token summarizer window must be summarized in >= 2 map-reduce chunks"
        );
        assert!(
            format!("{:?}", compacted.last().expect("last").content).contains("Final user turn.")
        );
    }
}

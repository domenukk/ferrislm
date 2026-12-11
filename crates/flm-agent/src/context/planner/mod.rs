#![forbid(unsafe_code)]
//! Context planner orchestrating token budgets, rolling summarisation, and turn eviction.
//!
//! Enforces the budget equation:
//! `B_ctx = max_context_tokens`
//! `B_reserved = reserved_completion_tokens + safety_margin`
//! `B_available = B_ctx - B_reserved`
//! `B_used = T(system) + T(tools) + T(summary) + T(history)`
//! Compaction triggers whenever `B_used > B_available` or when `force_compact` is called.

use std::{collections::HashMap, sync::Arc};

use crate::{
    bookmarks::BookmarkStore,
    context::{
        budget::{ContextBudgetBreakdown, ContextBudgetConfig, ContextError},
        estimator::{
            CharTokenEstimator, TokenCounter, estimate_message_tokens, estimate_messages_tokens,
            estimate_tool_specs_tokens,
        },
        events::ContextCompactedEvent,
    },
    hardening::escape_xml_text,
    message::{ContentPart, Message, Role},
    names::{
        SUMMARY_MESSAGE_PREFIX, SUMMARY_NODE_FOOTER, SUMMARY_NODE_HEADER, TOOL_RESULT_ELIDED_PREFIX,
    },
    tool::ToolSpec,
    types::MessageId,
};

/// Minimum byte length of tool result before elision kicks in.
pub const MIN_ELIDED_TOOL_RESULT_BYTES: usize = 32;

/// Number of recent user turns preserved verbatim during compaction when capacity permits.
pub const DEFAULT_PRESERVED_RECENT_TURNS: usize = 2;

/// Default number of recent user turns after which unbookmarked quarantined tool outputs decay into recallable stubs.
pub const DEFAULT_UNTRUSTED_TOOL_DECAY_TURNS: usize = 4;

pub use super::summary_xml::{
    MAX_TOOL_RESULT_PREVIEW_CHARS, PreservedFileOp, PreservedPlanSnapshot, PreservedWorkspaceFile,
    format_preserved_todo_plan,
};
use super::summary_xml::{
    apply_summary_message, build_turn_summary_text, collect_preserved_user_prompts,
    collect_preserved_workspace_files_and_skills, count_bookmarks_in_xml,
    extract_existing_summary_parts, find_earliest_summary_section_cut,
    format_workspace_files_and_skills, select_prioritized_workspace_files, truncate_preview,
    usize_to_u32, validate_pinned_capacity,
};

/// Maximum character length of rolling deterministic turn summary text before oldest entries roll off.
const MAX_ACCUMULATED_SUMMARY_CHARS: usize = 1_200;

/// Target post-eviction utilization (`75%` of `available_tokens`) for Stage-3 turn eviction outside
/// the protected recent tail, leaving `25%` append-only KV-cache-warm runway to prevent thrashing.
const DEFAULT_COMPACTION_HYSTERESIS_TARGET_PCT: u32 = 75;

/// Separator emitted between deterministic turn summary entries by [`build_turn_summary_text`].
const SUMMARY_ENTRY_SEPARATOR: &str = "; ";

/// Recall/memory/skill tools spared during Pass 1 of Stage-2 observation masking so previously
/// retrieved knowledge survives bulky shell/file/grep masking (elided only in Pass 2 if needed).
const HIGH_VALUE_RECALL_TOOLS: &[&str] = &[
    crate::names::TOOL_NAME_MEMORY_GET,
    crate::names::TOOL_NAME_MEMORY_SEARCH,
    crate::names::TOOL_NAME_READ_SKILL,
    crate::TOOL_NAME_TODOREAD,
    crate::names::TOOL_NAME_DISCOVER_TOOLS,
];
const MCP_TOOL_PREFIX: &str = "mcp__";

fn is_high_value_recall_tool(tool_name: &str) -> bool {
    HIGH_VALUE_RECALL_TOOLS.contains(&tool_name) || tool_name.starts_with(MCP_TOOL_PREFIX)
}

fn collect_tool_call_names(messages: &[Message]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for msg in messages {
        for part in &msg.content {
            if let ContentPart::ToolCall { id, name, .. } = part {
                map.insert(id.as_str().to_owned(), name.clone());
            }
        }
    }
    map
}

/// Drops oldest complete `"; "` entries when `summary` exceeds `max_bytes`, never slicing mid-tag
/// through `<compacted_untrusted_summary>...</compacted_untrusted_summary>`.
fn roll_off_summary_preserving_tags(summary: &str, max_bytes: usize) -> String {
    if summary.len() <= max_bytes {
        return summary.to_owned();
    }
    let mut rest = summary;
    while rest.len() > max_bytes {
        if let Some(sep_idx) = rest.find(SUMMARY_ENTRY_SEPARATOR) {
            let next_start = sep_idx + SUMMARY_ENTRY_SEPARATOR.len();
            if next_start < rest.len() {
                rest = &rest[next_start..];
                continue;
            }
        }
        let open_tag = crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN;
        let close_tag = crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE;
        let target = rest.len().saturating_sub(max_bytes);
        let safe_start = rest.ceil_char_boundary(target);
        let candidate = &rest[safe_start..];
        // Avoid orphan closing tag if we had to cut inside a single oversized untrusted entry.
        if candidate.contains(close_tag) && !candidate.contains(open_tag) {
            return format!("{open_tag}{candidate}");
        }
        return candidate.to_owned();
    }
    rest.to_owned()
}

pub use crate::tools::terminal_tools::{
    MAX_RECENT_TERMINAL_ACTIVITY_TOKENS, MAX_TERMINAL_DIGEST_TOKENS,
    inject_recent_terminal_activity_into_messages, render_recent_terminal_activity_digest,
};

/// Orchestrates context window planning, budget auditing, and multi-stage compaction.
#[derive(Clone)]
pub struct ContextPlanner {
    config: ContextBudgetConfig,
    policy: crate::context::budget::CompactionPolicyConfig,
    counter: Arc<dyn TokenCounter>,
    terminal_sink: Option<Arc<dyn crate::terminal::TerminalExecutionSink>>,
    compaction_backend: Option<Arc<dyn crate::backend::InferenceBackend>>,
    pub(crate) memory_store: Option<crate::tools::MemoryStore>,
    pub(crate) todo_store: Option<crate::tools::todo_tool::SharedTodoStore>,
    pub(crate) plan_mode_state: Option<crate::tools::plan_mode::SharedPlanModeState>,
}

impl std::fmt::Debug for ContextPlanner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContextPlanner")
            .field("config", &self.config)
            .field("policy", &self.policy)
            .field("counter", &self.counter)
            .field("has_terminal_sink", &self.terminal_sink.is_some())
            .field("has_compaction_backend", &self.compaction_backend.is_some())
            .field("has_memory_store", &self.memory_store.is_some())
            .field("has_todo_store", &self.todo_store.is_some())
            .field("has_plan_mode_state", &self.plan_mode_state.is_some())
            .finish()
    }
}

impl Default for ContextPlanner {
    fn default() -> Self {
        Self::new(ContextBudgetConfig::default(), Arc::new(CharTokenEstimator))
    }
}

impl ContextPlanner {
    /// Creates a new `ContextPlanner` with specified configuration and token counter.
    #[must_use]
    pub fn new(config: ContextBudgetConfig, counter: Arc<dyn TokenCounter>) -> Self {
        Self {
            config,
            policy: crate::context::budget::CompactionPolicyConfig::default(),
            counter,
            terminal_sink: None,
            compaction_backend: None,
            memory_store: None,
            todo_store: None,
            plan_mode_state: None,
        }
    }

    /// Attaches the live session checklist so compaction preserves it in `<preserved_todo_plan>` (`L165.D.5`).
    #[must_use]
    pub fn with_todo_store(mut self, store: crate::tools::todo_tool::SharedTodoStore) -> Self {
        self.todo_store = Some(store);
        self
    }

    /// Attaches the live plan-mode state so compaction preserves the active plan artifact (`L165.D.5`).
    #[must_use]
    pub fn with_plan_mode_state(
        mut self,
        state: crate::tools::plan_mode::SharedPlanModeState,
    ) -> Self {
        self.plan_mode_state = Some(state);
        self
    }

    /// Renders the live `<preserved_todo_plan>` block, or `None` when no stores are attached (`L165.D.5`).
    pub(crate) fn live_todo_plan_xml(&self) -> Option<String> {
        if self.todo_store.is_none() && self.plan_mode_state.is_none() {
            return None;
        }
        let todos = self
            .todo_store
            .as_ref()
            .map_or_else(Vec::new, |s| s.read_todos(None).todos);
        let plan = self.plan_mode_state.as_ref().and_then(|state| {
            let snap = state.snapshot();
            let abs = state.workspace_root().join(&snap.plan_file_path);
            let excerpt = match std::fs::read_to_string(&abs) {
                Ok(text) => text,
                Err(err) => {
                    tracing::trace!(path = %abs.display(), error = %err, "plan artifact not readable for compaction");
                    String::new()
                }
            };
            let in_plan_mode = snap.active_mode == flm_config::SessionExecutionMode::PlanReadOnly;
            (in_plan_mode || !excerpt.trim().is_empty()).then(|| PreservedPlanSnapshot {
                path: snap.plan_file_path.to_string_lossy().into_owned(),
                mode: snap.active_mode.as_str().to_owned(),
                excerpt,
            })
        });
        Some(format_preserved_todo_plan(&todos, plan.as_ref()))
    }

    /// Attaches a [`crate::tools::MemoryStore`] so context compaction automatically condenses
    /// fragmented memory topics whenever compaction triggers.
    #[must_use]
    pub fn with_memory_store(mut self, store: crate::tools::MemoryStore) -> Self {
        self.memory_store = Some(store);
        self
    }

    /// Attaches a dedicated [`crate::backend::InferenceBackend`] used for LLM summarization during
    /// context compaction (e.g. a larger-context model when switching to a smaller-context model).
    #[must_use]
    pub fn with_compaction_backend(
        mut self,
        backend: Arc<dyn crate::backend::InferenceBackend>,
    ) -> Self {
        self.compaction_backend = Some(backend);
        self
    }

    /// Returns the dedicated compaction [`crate::backend::InferenceBackend`], if configured.
    #[must_use]
    pub fn compaction_backend(&self) -> Option<&dyn crate::backend::InferenceBackend> {
        self.compaction_backend.as_deref()
    }

    /// Selects the highest-capacity [`crate::backend::InferenceBackend`] between `self.compaction_backend`
    /// and `primary` for running LLM context summarization turns.
    #[must_use]
    pub fn select_compaction_backend<'a>(
        &'a self,
        primary: Option<&'a dyn crate::backend::InferenceBackend>,
    ) -> Option<&'a dyn crate::backend::InferenceBackend> {
        match (self.compaction_backend.as_deref(), primary) {
            (Some(compactor), Some(prim)) => {
                if compactor.caps().max_context_length.get() >= prim.caps().max_context_length.get()
                {
                    Some(compactor)
                } else {
                    Some(prim)
                }
            }
            (Some(compactor), None) => Some(compactor),
            (None, Some(prim)) => Some(prim),
            (None, None) => None,
        }
    }

    /// Attaches a [`crate::terminal::TerminalExecutionSink`] for Zone 2 `<recent_terminal_activity>` injection (`L92.C.2`).
    #[must_use]
    pub fn with_terminal_sink(
        mut self,
        sink: Arc<dyn crate::terminal::TerminalExecutionSink>,
    ) -> Self {
        self.terminal_sink = Some(sink);
        self
    }

    /// Updates the attached [`crate::terminal::TerminalExecutionSink`] (`L92.C.2`).
    pub fn set_terminal_sink(&mut self, sink: Arc<dyn crate::terminal::TerminalExecutionSink>) {
        self.terminal_sink = Some(sink);
    }

    /// Renders a `<= 128`-token `<recent_terminal_activity>` XML digest when `share_with_agent == true` (`L92.C.2`).
    #[must_use]
    pub fn render_recent_terminal_activity(
        &self,
        sink: &dyn crate::terminal::TerminalExecutionSink,
    ) -> Option<String> {
        render_recent_terminal_activity_digest(sink, self.counter.as_ref())
    }

    /// Injects `<recent_terminal_activity>` into Zone 2 of `messages` when new shared terminal commands exist (`L92.C.2`).
    pub fn inject_zone2_recent_terminal_activity(
        &self,
        messages: &mut Vec<Message>,
        sink: &dyn crate::terminal::TerminalExecutionSink,
    ) -> Option<String> {
        inject_recent_terminal_activity_into_messages(messages, sink, self.counter.as_ref())
    }

    /// Attaches a custom [`crate::context::budget::CompactionPolicyConfig`] for fine-tuned compaction behavior.
    #[must_use]
    pub const fn with_compaction_policy(
        mut self,
        policy: crate::context::budget::CompactionPolicyConfig,
    ) -> Self {
        self.policy = policy;
        self
    }

    /// Accesses the active budget configuration.
    #[must_use]
    pub const fn config(&self) -> &ContextBudgetConfig {
        &self.config
    }

    /// Accesses the active compaction policy configuration.
    #[must_use]
    pub const fn compaction_policy(&self) -> &crate::context::budget::CompactionPolicyConfig {
        &self.policy
    }

    pub(crate) fn counter(&self) -> &dyn TokenCounter {
        self.counter.as_ref()
    }

    pub(crate) fn counter_arc(&self) -> Arc<dyn TokenCounter> {
        Arc::clone(&self.counter)
    }

    /// Computes full itemized token breakdown for given messages and active tools.
    #[must_use]
    pub fn compute_breakdown(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
    ) -> ContextBudgetBreakdown {
        let mut system_tokens: u32 = 0;
        let mut summary_tokens: u32 = 0;
        let mut history_tokens: u32 = 0;

        for msg in messages {
            let count = estimate_message_tokens(msg, self.counter.as_ref());
            if msg.role == Role::System {
                if msg.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX) {
                    summary_tokens = summary_tokens.saturating_add(count);
                } else {
                    system_tokens = system_tokens.saturating_add(count);
                }
            } else {
                history_tokens = history_tokens.saturating_add(count);
            }
        }

        let tools_tokens = estimate_tool_specs_tokens(tools, self.counter.as_ref());
        let total_used_tokens = system_tokens
            .saturating_add(tools_tokens)
            .saturating_add(summary_tokens)
            .saturating_add(history_tokens);

        ContextBudgetBreakdown {
            system_tokens,
            tools_tokens,
            summary_tokens,
            history_tokens,
            total_used_tokens,
            available_tokens: self.config.available_tokens(),
            max_context_tokens: self.config.max_context_tokens,
        }
    }

    fn estimate_total(&self, messages: &[Message], tools: &[ToolSpec]) -> u32 {
        let msg_tokens = estimate_messages_tokens(messages, self.counter.as_ref());
        let tools_tokens = estimate_tool_specs_tokens(tools, self.counter.as_ref());
        msg_tokens.saturating_add(tools_tokens)
    }

    pub(crate) fn strip_reasoning_parts(messages: &mut [Message]) -> bool {
        let mut modified = false;
        let total_len = messages.len();
        for (idx, msg) in messages.iter_mut().enumerate() {
            let before_len = msg.content.len();
            msg.content
                .retain(|part| !matches!(part, ContentPart::Reasoning(_)));
            if msg.content.len() != before_len {
                modified = true;
            }
            if msg.role == Role::Assistant && idx + 1 < total_len {
                for part in &mut msg.content {
                    if let ContentPart::Text(s) = part {
                        let stripped = crate::prompts::strip_inline_think_blocks(s);
                        if stripped.len() != s.len() {
                            *s = stripped;
                            modified = true;
                        }
                    }
                }
            }
        }
        modified
    }

    fn elide_tool_result_preserving_quarantine(
        id: &crate::types::ToolCallId,
        output: &str,
    ) -> Option<String> {
        if let Some((open_tag, close_tag, inner)) =
            crate::quarantine::strip_outer_quarantine_tags(output)
        {
            if inner.trim().starts_with(TOOL_RESULT_ELIDED_PREFIX) {
                return None;
            }
            let elided = crate::observation::render_tool_result_elided_marker(id, output.len());
            return Some(format!("{open_tag}\n{elided}\n{close_tag}"));
        }
        if output.starts_with(TOOL_RESULT_ELIDED_PREFIX) {
            return None;
        }
        Some(crate::observation::render_tool_result_elided_marker(
            id,
            output.len(),
        ))
    }

    pub(crate) fn elide_unbookmarked_tool_results_above(
        messages: &mut [Message],
        bookmarks: Option<&BookmarkStore>,
        min_bytes: usize,
    ) -> bool {
        let mut modified = false;
        for msg in messages.iter_mut() {
            for part in &mut msg.content {
                if let ContentPart::ToolResult { id, output, .. } = part {
                    let is_bookmarked =
                        bookmarks.is_some_and(|b| b.is_tool_call_bookmarked(id.as_str()));
                    if !is_bookmarked
                        && output.len() > min_bytes
                        && let Some(elided) =
                            Self::elide_tool_result_preserving_quarantine(id, output)
                    {
                        *output = elided;
                        modified = true;
                    }
                }
            }
        }
        modified
    }

    /// Decays unbookmarked `<untrusted_tool_output>` / `<tool_output_quarantine>` tool results
    /// older than `max_untrusted_age_turns` user turns into compact taint-preserving recallable
    /// stubs (`<untrusted_tool_output>\n[tool_result elided: ...]\n</untrusted_tool_output>`),
    /// returning the number of decayed tool result parts.
    pub fn decay_stale_untrusted_tool_outputs(
        messages: &mut [Message],
        bookmarks: Option<&BookmarkStore>,
        max_untrusted_age_turns: usize,
    ) -> usize {
        let cutoff_idx = Self::protected_tail_start_idx(messages, max_untrusted_age_turns.max(1));
        if cutoff_idx == 0 {
            return 0;
        }
        let mut decayed_count = 0usize;
        for msg in messages.iter_mut().take(cutoff_idx) {
            for part in &mut msg.content {
                if let ContentPart::ToolResult { id, output, .. } = part {
                    let is_bookmarked =
                        bookmarks.is_some_and(|b| b.is_tool_call_bookmarked(id.as_str()));
                    if is_bookmarked
                        || crate::quarantine::strip_outer_quarantine_tags(output).is_none()
                    {
                        continue;
                    }
                    if let Some(elided) = Self::elide_tool_result_preserving_quarantine(id, output)
                    {
                        *output = elided;
                        decayed_count = decayed_count.saturating_add(1);
                    }
                }
            }
        }
        decayed_count
    }

    fn degrade_tool_results_in_range(
        &self,
        messages: &mut [Message],
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
        end_idx: usize,
        target_tokens: u32,
    ) -> bool {
        let limit = end_idx.min(messages.len());
        let min_bytes = self.policy.min_elided_tool_result_bytes;
        let call_names = collect_tool_call_names(messages);
        // Pass 1 masks disposable bulky outputs (shell/file/grep/web) while sparing memory/skill/MCP
        // recall outputs; Pass 2 masks those recalled outputs only if Pass 1 did not reach target.
        for include_high_value_recall in [false, true] {
            for i in 0..limit {
                let part_count = messages.get(i).map_or(0, |m| m.content.len());
                for p_idx in 0..part_count {
                    let replacement =
                        messages
                            .get(i)
                            .and_then(|m| m.content.get(p_idx))
                            .and_then(|part| {
                                let ContentPart::ToolResult { id, output, .. } = part else {
                                    return None;
                                };
                                let is_bookmarked = bookmarks
                                    .is_some_and(|b| b.is_tool_call_bookmarked(id.as_str()));
                                if is_bookmarked || output.len() <= min_bytes {
                                    return None;
                                }
                                let is_recall = call_names
                                    .get(id.as_str())
                                    .is_some_and(|name| is_high_value_recall_tool(name));
                                if is_recall && !include_high_value_recall {
                                    return None;
                                }
                                Self::elide_tool_result_preserving_quarantine(id, output)
                            });
                    if let Some(elided) = replacement
                        && let Some(ContentPart::ToolResult { output, .. }) =
                            messages.get_mut(i).and_then(|m| m.content.get_mut(p_idx))
                    {
                        *output = elided;
                        if self.estimate_total(messages, tools) <= target_tokens {
                            return true;
                        }
                    }
                }
            }
        }
        self.estimate_total(messages, tools) <= target_tokens
    }

    fn apply_summary_fitting_budget(
        &self,
        messages: &mut Vec<Message>,
        tools: &[ToolSpec],
        accumulated_summary: &str,
        inputs: &SummaryInputs<'_>,
        enforce_budget: bool,
    ) -> (MessageId, u32, String) {
        let available = self.config.available_tokens();
        let preserve_salient = self.policy.preserve_salient_user_prompts;
        let (mut prompts_xml, prompts_count) = collect_preserved_user_prompts(
            inputs.existing_user_prompts,
            inputs.all_evicted,
            messages,
            320,
            preserve_salient,
        );
        let (files, skills) = collect_preserved_workspace_files_and_skills(
            inputs.existing_files,
            inputs.existing_skills,
            inputs.all_evicted,
            messages,
        );
        let mut files_and_skills_xml = format_workspace_files_and_skills(&files, &skills);
        let mut combined_bookmarks_and_context =
            format!("{}{files_and_skills_xml}", inputs.bookmarks_xml);
        let mut current_summary = accumulated_summary.to_owned();
        let mut sum_id = apply_summary_message(
            messages,
            &current_summary,
            &prompts_xml,
            &combined_bookmarks_and_context,
        );

        if enforce_budget && self.estimate_total(messages, tools) > available {
            for max_sum_len in [160usize, 80, 40, 0] {
                if current_summary.len() > max_sum_len {
                    current_summary = if max_sum_len == 0 {
                        String::new()
                    } else {
                        let safe_end = match current_summary
                            .char_indices()
                            .rfind(|&(i, _)| i <= max_sum_len)
                        {
                            Some((v, _)) => v,
                            None => 0,
                        };
                        format!("{}...", &current_summary[..safe_end])
                    };
                    sum_id = apply_summary_message(
                        messages,
                        &current_summary,
                        &prompts_xml,
                        &combined_bookmarks_and_context,
                    );
                    if self.estimate_total(messages, tools) <= available {
                        break;
                    }
                }
            }
        }

        if enforce_budget && self.estimate_total(messages, tools) > available {
            for max_files in [16usize, 8, 4, 2, 0] {
                if files.len() > max_files {
                    let prioritized_files = select_prioritized_workspace_files(&files, max_files);
                    files_and_skills_xml =
                        format_workspace_files_and_skills(&prioritized_files, &skills);
                    combined_bookmarks_and_context =
                        format!("{}{files_and_skills_xml}", inputs.bookmarks_xml);
                    sum_id = apply_summary_message(
                        messages,
                        &current_summary,
                        &prompts_xml,
                        &combined_bookmarks_and_context,
                    );
                    if self.estimate_total(messages, tools) <= available {
                        break;
                    }
                }
            }
        }

        if enforce_budget && self.estimate_total(messages, tools) > available {
            for max_prompt_len in [160usize, 96, 64, 32] {
                let (tight_prompts_xml, _) = collect_preserved_user_prompts(
                    inputs.existing_user_prompts,
                    inputs.all_evicted,
                    messages,
                    max_prompt_len,
                    preserve_salient,
                );
                prompts_xml = tight_prompts_xml;
                sum_id = apply_summary_message(
                    messages,
                    &current_summary,
                    &prompts_xml,
                    &combined_bookmarks_and_context,
                );
                if self.estimate_total(messages, tools) <= available {
                    break;
                }
            }
        }

        let preview = if current_summary.is_empty() {
            format!("Preserved {prompts_count} user prompts and active bookmarks.")
        } else {
            truncate_preview(&current_summary)
        };
        (sum_id, prompts_count, preview)
    }

    /// Computes the index of the earliest protected message belonging to the last `protected_turns` user turns.
    fn protected_tail_start_idx(messages: &[Message], protected_turns: usize) -> usize {
        let mut user_indices = Vec::new();
        for (idx, m) in messages.iter().enumerate() {
            if m.role == Role::User {
                user_indices.push(idx);
            }
        }
        if user_indices.is_empty() {
            return messages.len();
        }
        let keep_count = protected_turns.max(1).min(user_indices.len());
        user_indices
            .get(user_indices.len().saturating_sub(keep_count))
            .copied()
            .unwrap_or(messages.len())
    }

    fn evict_oldest_turns(
        &self,
        messages: &mut Vec<Message>,
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
        unconditional_all_outside_tail: bool,
    ) -> (u32, u32, u32, u32, String, Option<MessageId>) {
        let existing_parts = extract_existing_summary_parts(messages);

        let available = self.config.available_tokens();
        let hysteresis_target = available
            .div_euclid(100)
            .saturating_mul(DEFAULT_COMPACTION_HYSTERESIS_TARGET_PCT)
            .saturating_add(
                (available % 100)
                    .saturating_mul(DEFAULT_COMPACTION_HYSTERESIS_TARGET_PCT)
                    .div_euclid(100),
            );
        let has_active_bookmarks = bookmarks.is_some_and(|b| !b.is_empty());
        let mut evicted_turns: u32 = 0;
        let mut removed_messages: u32 = 0;
        let mut accumulated_summary = existing_parts.summary_text;
        let mut all_evicted = Vec::new();

        let (bookmarks_xml, bookmarks_count) = if let Some(bm_store) = bookmarks {
            let count = match u32::try_from(bm_store.len()) {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!("count exceeds u32::MAX: {e}");
                    u32::MAX
                }
            };
            (bm_store.format_for_compaction_summary(), count)
        } else {
            let count = count_bookmarks_in_xml(&existing_parts.bookmarks_xml);
            (existing_parts.bookmarks_xml, count)
        };
        // L165.D.5: live plan + checklist wins over any stale preserved copy.
        let todo_plan_xml = self
            .live_todo_plan_xml()
            .unwrap_or(existing_parts.todo_plan_xml);
        let bookmarks_xml = format!("{bookmarks_xml}{todo_plan_xml}");

        loop {
            let tail_idx_2 =
                Self::protected_tail_start_idx(messages, self.policy.preserved_recent_turns.max(1));
            let candidate_outside_2 = messages.iter().enumerate().position(|(idx, m)| {
                idx < tail_idx_2
                    && m.role != Role::System
                    && !m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX)
            });

            let current_total = self.estimate_total(messages, tools);
            let needs_budget_eviction = current_total > available;
            // Apply epoch hysteresis strictly to turns outside `preserved_recent_turns` once
            // Stage-3 eviction is already underway so subsequent turns enjoy KV-cache runway.
            let needs_hysteresis_eviction = evicted_turns > 0
                && candidate_outside_2.is_some()
                && current_total > hysteresis_target;
            let should_evict = if unconditional_all_outside_tail {
                candidate_outside_2.is_some()
            } else if has_active_bookmarks && evicted_turns == 0 && candidate_outside_2.is_some() {
                true
            } else {
                needs_budget_eviction || needs_hysteresis_eviction
            };

            if !should_evict {
                break;
            }

            let (tail_idx, candidate_idx) = if let Some(c_idx) = candidate_outside_2 {
                (tail_idx_2, Some(c_idx))
            } else if !unconditional_all_outside_tail && needs_budget_eviction {
                let tail_idx_1 = Self::protected_tail_start_idx(messages, 1);
                let c_idx = messages.iter().enumerate().position(|(idx, m)| {
                    idx < tail_idx_1
                        && m.role != Role::System
                        && !m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX)
                });
                (tail_idx_1, c_idx)
            } else {
                (tail_idx_2, None)
            };

            let Some(c_idx) = candidate_idx else {
                break;
            };

            let mut turn_end = c_idx + 1;
            while turn_end < tail_idx
                && messages.get(turn_end).is_some_and(|m| m.role != Role::User)
            {
                turn_end += 1;
            }

            let turn_msgs: Vec<Message> = messages.drain(c_idx..turn_end).collect();
            let summary_delta = build_turn_summary_text(&turn_msgs);
            accumulated_summary.push_str(&summary_delta);
            if accumulated_summary.len() > MAX_ACCUMULATED_SUMMARY_CHARS {
                accumulated_summary = roll_off_summary_preserving_tags(
                    &accumulated_summary,
                    MAX_ACCUMULATED_SUMMARY_CHARS,
                );
            }

            removed_messages = removed_messages.saturating_add(usize_to_u32(turn_msgs.len()));
            evicted_turns = evicted_turns.saturating_add(1);
            all_evicted.extend(turn_msgs);

            let inputs = SummaryInputs {
                existing_user_prompts: &existing_parts.user_prompts,
                all_evicted: &all_evicted,
                bookmarks_xml: &bookmarks_xml,
                existing_files: &existing_parts.files,
                existing_skills: &existing_parts.skills,
            };
            let (sum_id, prompts_count, preview) = self.apply_summary_fitting_budget(
                messages,
                tools,
                &accumulated_summary,
                &inputs,
                false,
            );
            let next_tail =
                Self::protected_tail_start_idx(messages, self.policy.preserved_recent_turns.max(1));
            let more_outside_tail = messages.iter().enumerate().any(|(idx, m)| {
                idx < next_tail
                    && m.role != Role::System
                    && !m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX)
            });
            let post_total = self.estimate_total(messages, tools);
            let satisfied = if more_outside_tail {
                post_total <= hysteresis_target
            } else {
                post_total <= available
            };
            if !unconditional_all_outside_tail && satisfied {
                return (
                    evicted_turns,
                    removed_messages,
                    bookmarks_count,
                    prompts_count,
                    preview,
                    Some(sum_id),
                );
            }
        }

        if evicted_turns > 0 || !bookmarks_xml.is_empty() || !existing_parts.user_prompts.is_empty()
        {
            let inputs = SummaryInputs {
                existing_user_prompts: &existing_parts.user_prompts,
                all_evicted: &all_evicted,
                bookmarks_xml: &bookmarks_xml,
                existing_files: &existing_parts.files,
                existing_skills: &existing_parts.skills,
            };
            let (sum_id, prompts_count, preview) = self.apply_summary_fitting_budget(
                messages,
                tools,
                &accumulated_summary,
                &inputs,
                !unconditional_all_outside_tail,
            );
            (
                evicted_turns,
                removed_messages,
                bookmarks_count,
                prompts_count,
                preview,
                Some(sum_id),
            )
        } else {
            let (prompts_xml, prompts_count) = collect_preserved_user_prompts(
                &existing_parts.user_prompts,
                &all_evicted,
                messages,
                320,
                self.policy.preserve_salient_user_prompts,
            );
            let summary_id = (!prompts_xml.is_empty()).then(|| {
                apply_summary_message(messages, &accumulated_summary, &prompts_xml, &bookmarks_xml)
            });
            let preview =
                format!("Preserved {bookmarks_count} bookmarks and {prompts_count} user prompts.");
            (
                evicted_turns,
                removed_messages,
                bookmarks_count,
                prompts_count,
                preview,
                summary_id,
            )
        }
    }

    fn truncate_preview(summary: &str) -> String {
        truncate_preview(summary)
    }

    pub(crate) const fn validate_pinned_capacity(
        breakdown: &ContextBudgetBreakdown,
        tool_count: usize,
        available: u32,
    ) -> Result<(), ContextError> {
        validate_pinned_capacity(breakdown, tool_count, available)
    }
}

mod planner_tail;
use planner_tail::SummaryInputs;
mod planner_compact;

pub use planner_compact::{
    CompactionRequest, FLAG_COMPACT_COMPACTOR, FLAG_COMPACT_FOCUS, FLAG_COMPACT_MODEL,
    ROLE_PREVIOUS_SUMMARY, parse_compact_command_args,
};

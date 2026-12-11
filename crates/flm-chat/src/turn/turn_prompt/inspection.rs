//! Context budget compaction, compaction telemetry emission, and effective turn prompt inspection.

use std::sync::{Arc, atomic::Ordering};

use flm_agent::{
    BackendTokenCounter, ContentPart, ContextBudgetConfig, ContextPlanner, ExecutionPath,
    InferenceBackend, Message, Role, ToolCallingStyle, ToolRegistry, ToolSpec,
    prompts::render_agent_prompt,
};

use super::{
    ConversationToolSet, FORCE_KEYWORD_RESELECTION_GATE_R,
    canonicalize_tool_specs_for_prefix_cache, ensure_turn_system_message,
    inject_appended_tools_at_boundaries, is_local_tool_overview_query, keyword_select_tools,
    max_local_active_tools_for_messages, render_compact_tool_directory,
    resolve_conversation_tool_set, resolve_local_system_prompt, truncate_local_tools,
};
use crate::{
    app::ChatAppInner,
    presets::Preset,
    tree::ConversationTree,
    types::{MessageId, TokenCount},
};

/// Fallback message id for compaction summaries without a summary node.
const SUMMARY_NODE_MESSAGE_ID: &str = "summary_node";
const LOG_NO_PREFILL_LISTENERS: &str = "no active listeners for prefill progress";
const LOG_NO_COMPACTION_LISTENERS: &str = "no active listeners for compaction event";
const LOG_COMPACTION_WARNING: &str = "Context compaction warning";
const LOG_SECONDARY_COMPACTION_FAILED: &str =
    "Secondary compaction after fallback prompt also failed";

/// Minimum effective context window size (`1,024` tokens) when clamping backend caps.
const MIN_EFFECTIVE_CONTEXT_TOKENS: u32 = 1_024;
/// Default safety reserve (`256` tokens) passed to [`ContextBudgetConfig::from_backend_caps`].
const DEFAULT_COMPACTION_RESERVE_TOKENS: u32 = 256;
/// Minimum context window size (`65,536` tokens) treated as a cloud-scale override when inspecting
/// an unmounted default backend (`L170.A.2`).
const CLOUD_OVERRIDE_MIN_CONTEXT_TOKENS: u32 = 65_536;
/// Maximum context window size (`32,768` tokens) treated as a compact local context window when
/// inspecting with an explicit budget override (`L170.A.2`).
const LOCAL_OVERRIDE_MAX_CONTEXT_TOKENS: u32 = 32_768;

/// Persistence and side-effect mode shared across parent turn execution, ephemeral `/btw` prefix
/// forks, and read-only context inspection (`L179.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptPersistenceMode {
    /// Standard conversation turn: persists newly discovered conversation tools and emits
    /// compaction/prefill progress events and statistics.
    PersistTurnState,
    /// Ephemeral read-only evaluation (`/btw` side questions and context inspector): applies the
    /// exact same Zone-0 prompt, tool canonicalization, local tool rendering, and compaction rules
    /// without mutating conversation tool state or emitting turn telemetry.
    EphemeralReadOnly,
}

impl PromptPersistenceMode {
    #[must_use]
    const fn persists_state(self) -> bool {
        matches!(self, Self::PersistTurnState)
    }
}

#[must_use]
const fn is_local_execution_path(execution_path: ExecutionPath) -> bool {
    matches!(
        execution_path,
        ExecutionPath::GpuVulkan | ExecutionPath::WebGpu | ExecutionPath::CpuReference
    )
}

fn record_and_emit_compaction_event(
    app: &ChatAppInner,
    conv_id: &crate::types::ConversationId,
    event: &flm_agent::ContextCompactedEvent,
) {
    let summary_id = event
        .summary_message_id
        .clone()
        .unwrap_or_else(|| MessageId::new(SUMMARY_NODE_MESSAGE_ID));
    let chat_ev = crate::events::ChatEvent::ContextCompacted {
        before_tokens: event.before_tokens,
        after_tokens: event.after_tokens,
        evicted_turns: event.evicted_turns,
        removed_messages: event.removed_messages,
        preserved_bookmarks_count: event.preserved_bookmarks_count,
        preserved_user_prompts_count: event.preserved_user_prompts_count,
        summary_preview: event.summary_preview.clone(),
        summary: summary_id,
    };
    app.last_compaction_events
        .write()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
        .insert(conv_id.clone(), chat_ev.clone());
    if let Err(err) = app.event_tx.send(chat_ev) {
        tracing::trace!(error = %err, "{LOG_NO_COMPACTION_LISTENERS}");
    }
    let compact_ev = crate::events::ChatEvent::OperationProgress {
        op: crate::events::OperationKind::Compaction,
        done: u64::from(event.after_tokens),
        total: u64::from(event.before_tokens),
        stage: crate::events::OperationStage::Completed,
    };
    if let Err(err) = app.event_tx.send(compact_ev) {
        tracing::trace!(error = %err, "{LOG_NO_COMPACTION_LISTENERS}");
    }
    let reclaimed_bytes = u64::from(event.before_tokens.saturating_sub(event.after_tokens))
        .saturating_mul(crate::stats::StatsTracker::KV_BYTES_PER_COMPACTED_TOKEN);
    if let Some(frame) =
        app.stats_tracker
            .record_compaction_sync(reclaimed_bytes, event.after_tokens, 1, 0)
    {
        app.stats.emit(frame);
    }
}

/// Tool definitions of a prepared turn request (`L173`).
#[derive(Debug, Clone, Default)]
pub(crate) struct TurnToolSpecs {
    /// Tools passed as [`flm_agent::GenerateRequest::tools`], which a local chat template renders
    /// at the top of the prompt; stable across turns once the conversation tool set is resolved.
    pub rendered: Vec<ToolSpec>,
    /// Every tool the model may call this step, including tools a later turn gained; drives
    /// `tool_choice` and the tool-call grammar.
    pub callable: Vec<ToolSpec>,
}

struct PreparedToolContext {
    tools: Arc<ToolRegistry>,
    tool_set: ConversationToolSet,
    compact_tool_dir: String,
    is_gate_r: bool,
}

const MAX_REMOTE_TOOL_DESC_CHARS: usize = 768;

const MARKDOWN_HORIZONTAL_RULE_PREFIX: &str = "---";

fn format_remote_tool_description(raw: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with(MARKDOWN_HORIZONTAL_RULE_PREFIX)
            || trimmed.starts_with('>')
        {
            if !parts.is_empty() {
                break;
            }
            continue;
        }
        parts.push(trimmed);
    }
    let joined = parts.join(" ");
    if joined.len() <= MAX_REMOTE_TOOL_DESC_CHARS {
        return joined;
    }
    let mut end = MAX_REMOTE_TOOL_DESC_CHARS;
    while end > 0 && !joined.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    if !joined
        .get(end..)
        .is_some_and(|tail| tail.starts_with(char::is_whitespace))
        && let Some(ws) = joined
            .get(..end)
            .and_then(|head| head.rfind(char::is_whitespace))
        && ws > 0
    {
        end = ws;
    }
    super::tool_set::trim_unbalanced_description_tail(joined.get(..end).unwrap_or(&joined))
}

fn canonicalize_tool_specs_for_remote_prefix_cache(tools: &mut [ToolSpec]) {
    tools.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
    for tool in tools.iter_mut() {
        let desc = format_remote_tool_description(&tool.description);
        let params = super::tool_set::canonicalize_json_value(&tool.parameters, true);
        *tool = ToolSpec::new(tool.name.clone(), desc, params).with_idempotent(tool.idempotent);
    }
}

/// Canonical SSOT preparing conversation tool registry, prefix-stable canonicalized specs,
/// local compact schemas, conversation tool set, and Zone-0 compact tool directory for both
/// [`PromptPersistenceMode::PersistTurnState`] and [`PromptPersistenceMode::EphemeralReadOnly`].
fn prepare_conversation_tool_context(
    app: &ChatAppInner,
    preset: &Preset,
    tree: &ConversationTree,
    messages: &[Message],
    turn_backend_caps: &flm_agent::BackendCaps,
    is_local_backend: bool,
    mode: PromptPersistenceMode,
) -> PreparedToolContext {
    let tools = app.tools_for_conversation(&tree.conversation_id);
    let mut all_available_specs = tools.tool_specs();
    if is_local_backend {
        canonicalize_tool_specs_for_prefix_cache(&mut all_available_specs);
        super::local_schema::compact_tool_specs_for_local(&mut all_available_specs);
    } else {
        canonicalize_tool_specs_for_remote_prefix_cache(&mut all_available_specs);
    }

    let mut tool_set = resolve_conversation_tool_set(
        app,
        preset,
        tree,
        messages,
        &all_available_specs,
        turn_backend_caps,
        (is_local_backend, mode.persists_state()),
    );
    if is_local_backend && !tool_set.appended_tools.is_empty() {
        tool_set.compact_appended_tools_for_local();
    }

    let is_gate_r = FORCE_KEYWORD_RESELECTION_GATE_R.load(Ordering::Relaxed);
    let compact_tool_dir = if is_local_backend {
        if !tool_set.base_tools.is_empty() {
            render_compact_tool_directory(&tool_set.base_tools)
        } else if is_gate_r || is_local_tool_overview_query(messages) {
            render_compact_tool_directory(&all_available_specs)
        } else {
            String::new()
        }
    } else {
        String::new()
    };

    PreparedToolContext {
        tools,
        tool_set,
        compact_tool_dir,
        is_gate_r,
    }
}

/// Canonical SSOT computing `(rendered, callable)` [`TurnToolSpecs`] from a [`PreparedToolContext`]
/// so parent turns, `/btw`, and context inspection enforce identical `supports_tools` gating and
/// local prefix-stable tool selection (`L173`, `L179.B`).
fn select_turn_tool_specs(
    tool_ctx: &PreparedToolContext,
    messages: &[Message],
    is_local_backend: bool,
    tools_supported: bool,
    max_context_tokens: u32,
    execution_path: ExecutionPath,
    clamp_rendered_to_local_cap: bool,
) -> TurnToolSpecs {
    if !tools_supported {
        return TurnToolSpecs::default();
    }
    let max_local_tools =
        max_local_active_tools_for_messages(messages, max_context_tokens, execution_path);
    let mut callable = tool_ctx.tool_set.all_tools();
    if is_local_backend && tool_ctx.is_gate_r {
        let mut selected = keyword_select_tools(messages, &callable);
        truncate_local_tools(messages, &mut selected, max_local_tools);
        callable = selected;
    }
    // A local chat template renders `tools` at the top of the prompt, so tools a later turn gained
    // stay out of `rendered` (they are announced at their message boundary); rendering them in
    // Zone-0 would rewrite the prompt prefix and discard the warm KV cache (`L173`).
    let mut rendered = if is_local_backend && !tool_ctx.is_gate_r {
        tool_ctx.tool_set.rendered_local_tools()
    } else {
        callable.clone()
    };
    if clamp_rendered_to_local_cap && is_local_backend && rendered.len() > max_local_tools {
        truncate_local_tools(messages, &mut rendered, max_local_tools);
    }
    TurnToolSpecs { rendered, callable }
}

/// Effective prompt, tool, and skill inputs resolved for a conversation (`L170.A.2`).
pub(crate) struct ResolvedTurnPromptInspection {
    /// Active backend selected for the conversation's preset/model.
    pub turn_backend: Arc<dyn InferenceBackend>,
    /// Effective maximum context budget in tokens.
    pub max_context_tokens: TokenCount,
    /// Rendered Zone-0 system prompt string (empty if `messages[0]` is already `Role::System`).
    pub system_prompt: String,
    /// Active tool definitions passed to the backend (canonicalized & gated).
    pub tool_specs: Vec<ToolSpec>,
    /// Active skills injected into Zone-0C (`empty` for local backends).
    pub skills: Vec<flm_agent::SkillMetadata>,
}

/// Resolves the effective turn prompt, canonicalized/gated tool set, and Zone-0C skill list for
/// [`crate::app::ChatApp::inspect_context`] and [`crate::app::ChatApp::inspect_context_drilldown`]
/// using [`PromptPersistenceMode::EphemeralReadOnly`] (`L170.A.2`, `L179.B`).
pub(crate) fn resolve_effective_turn_prompt_inspection(
    app: &ChatAppInner,
    preset: &Preset,
    tree: &ConversationTree,
    messages: &[Message],
    max_context_override: Option<u32>,
    supports_tools_override: Option<bool>,
) -> ResolvedTurnPromptInspection {
    let turn_backend = match preset.model.as_deref() {
        Some(m) => app.backend_for_model(m),
        None => Arc::clone(&app.backend),
    };
    let max_ctx_raw = max_context_override.filter(|&m| m > 0).unwrap_or_else(|| {
        turn_backend
            .caps()
            .max_context_length
            .get()
            .max(MIN_EFFECTIVE_CONTEXT_TOKENS)
    });
    let max_context_tokens = TokenCount::new(max_ctx_raw);

    let backend_is_local = is_local_execution_path(turn_backend.caps().execution_path);
    let is_cloud_override_on_unmounted = max_context_override
        .is_some_and(|m| m >= CLOUD_OVERRIDE_MIN_CONTEXT_TOKENS)
        && supports_tools_override == Some(true)
        && turn_backend.model_id().trim().is_empty();
    let is_local_backend = (backend_is_local
        || max_context_override.is_some_and(|m| m <= LOCAL_OVERRIDE_MAX_CONTEXT_TOKENS))
        && !is_cloud_override_on_unmounted;

    let tools_supported =
        supports_tools_override.unwrap_or_else(|| turn_backend.caps().supports_tools);
    let tool_ctx = prepare_conversation_tool_context(
        app,
        preset,
        tree,
        messages,
        turn_backend.caps(),
        is_local_backend,
        PromptPersistenceMode::EphemeralReadOnly,
    );
    let turn_tools = select_turn_tool_specs(
        &tool_ctx,
        messages,
        is_local_backend,
        tools_supported,
        max_context_tokens.get(),
        turn_backend.caps().execution_path,
        true,
    );

    let has_system_message = messages.first().is_some_and(|m| m.role == Role::System);
    let system_prompt = if has_system_message {
        String::new()
    } else {
        let base_sys =
            (!preset.system_prompt.trim().is_empty()).then_some(preset.system_prompt.as_str());
        let mut rendered_sys = if is_local_backend {
            resolve_local_system_prompt(base_sys)
        } else {
            render_agent_prompt(&tool_ctx.tools, base_sys, ToolCallingStyle::None).full_rendered
        };
        if !tool_ctx.compact_tool_dir.is_empty() {
            rendered_sys.push_str(&tool_ctx.compact_tool_dir);
        }
        rendered_sys
    };

    let skills = if is_local_backend {
        Vec::new()
    } else {
        let mut loader =
            flm_agent::skills::SkillLoader::new(app.config.workdir.to_string_lossy().into_owned());
        loader
            .discover_workspace_skills(&app.config.workdir)
            .into_iter()
            .map(|e| e.metadata)
            .collect()
    };

    ResolvedTurnPromptInspection {
        turn_backend,
        max_context_tokens,
        system_prompt,
        tool_specs: turn_tools.rendered,
        skills,
    }
}

struct CompactedTurnPrompt {
    messages: Vec<Message>,
    tool_specs: TurnToolSpecs,
    shared_prefix_len: usize,
    readonly_enable_thinking: Option<bool>,
}

/// Shared prompt injection, tool canonicalization, and context budget compaction pipeline
/// parameterized by [`PromptPersistenceMode`] (`L179.B`).
async fn build_and_compact_turn_prompt(
    app: &ChatAppInner,
    preset: &Preset,
    tree: &ConversationTree,
    turn_backend: &Arc<dyn InferenceBackend>,
    mut messages: Vec<Message>,
    mode: PromptPersistenceMode,
    trailing_ephemeral: Option<Message>,
) -> CompactedTurnPrompt {
    let is_local_backend = is_local_execution_path(turn_backend.caps().execution_path);
    let tool_ctx = prepare_conversation_tool_context(
        app,
        preset,
        tree,
        &messages,
        turn_backend.caps(),
        is_local_backend,
        mode,
    );

    let base_sys =
        (!preset.system_prompt.trim().is_empty()).then_some(preset.system_prompt.as_str());
    let has_system_message = ensure_turn_system_message(
        app,
        turn_backend,
        &tool_ctx.tools,
        &mut messages,
        base_sys,
        &tool_ctx.compact_tool_dir,
    );

    inject_appended_tools_at_boundaries(&mut messages, &tool_ctx.tool_set.appended_tools);

    let mut turn_tools = select_turn_tool_specs(
        &tool_ctx,
        &messages,
        is_local_backend,
        turn_backend.caps().supports_tools,
        turn_backend.caps().max_context_length.get(),
        turn_backend.caps().execution_path,
        false,
    );

    let readonly_enable_thinking = if mode.persists_state() {
        None
    } else {
        resolve_readonly_parent_enable_thinking(app, preset, tree, turn_backend.as_ref(), &messages)
    };

    let has_trailing_ephemeral = trailing_ephemeral.is_some();
    let mut shared_prefix_len = messages.len();
    if let Some(ephemeral_msg) = trailing_ephemeral {
        messages.push(ephemeral_msg);
    }

    let budget_cfg = ContextBudgetConfig::from_backend_caps(
        turn_backend.caps(),
        preset.max_tokens,
        DEFAULT_COMPACTION_RESERVE_TOKENS,
    );
    let compactor = app.backend_router.best_compaction_backend();
    let explicit_compactor = app.backend_router.explicit_compaction_backend();
    let mut planner = ContextPlanner::new(
        budget_cfg,
        Arc::new(BackendTokenCounter::new(Arc::clone(turn_backend))),
    );
    if mode.persists_state() {
        let terminal_sink: Arc<dyn flm_agent::TerminalExecutionSink> = app.terminal_hub.clone();
        planner = planner.with_terminal_sink(terminal_sink);
    }
    if let Some(ref exp_comp) = explicit_compactor {
        planner = planner.with_compaction_backend(Arc::clone(exp_comp));
    }
    if let Some(ms) = tool_ctx.tools.memory_store() {
        planner = planner.with_memory_store(ms);
    }
    if let Some(todos) = tool_ctx.tools.todo_store() {
        planner = planner.with_todo_store(todos);
    }
    if let Some(plan) = tool_ctx.tools.plan_mode_state() {
        planner = planner.with_plan_mode_state(plan);
    }

    match planner
        .plan_and_compact_with_backend(
            &messages,
            &turn_tools.rendered,
            tool_ctx.tools.bookmark_store(),
            explicit_compactor.as_deref(),
        )
        .await
    {
        Ok((compacted, event_opt)) => {
            if mode.persists_state() {
                let mut total_tokens_after = 0_u64;
                if let Some(ref event) = event_opt {
                    total_tokens_after = u64::from(event.after_tokens);
                    record_and_emit_compaction_event(app, &tree.conversation_id, event);
                }
                if app.event_tx.receiver_count() > 0 {
                    let prefill_ev = crate::events::ChatEvent::OperationProgress {
                        op: crate::events::OperationKind::Prefill,
                        done: 0,
                        total: total_tokens_after,
                        stage: crate::events::OperationStage::Prefilling,
                    };
                    if let Err(err) = app.event_tx.send(prefill_ev) {
                        tracing::trace!(error = %err, "{LOG_NO_PREFILL_LISTENERS}");
                    }
                }
            }
            if has_trailing_ephemeral {
                shared_prefix_len = compacted.len().saturating_sub(1);
            }
            messages = compacted;
        }
        Err(err) => {
            tracing::warn!(error = %err, "{LOG_COMPACTION_WARNING}");
            let mut narrowed = keyword_select_tools(&messages, &turn_tools.rendered);
            if !narrowed.is_empty() && narrowed.len() < turn_tools.rendered.len() {
                super::local_schema::compact_tool_specs_for_local(&mut narrowed);
                match planner
                    .plan_and_compact_with_backend(
                        &messages,
                        &narrowed,
                        tool_ctx.tools.bookmark_store(),
                        Some(compactor.as_ref()),
                    )
                    .await
                {
                    Ok((compacted, event_opt)) => {
                        tracing::info!(
                            before_tools = turn_tools.rendered.len(),
                            after_tools = narrowed.len(),
                            "Narrowed turn tools via keyword selection after full-tool context budget overflow"
                        );
                        turn_tools.rendered = narrowed.clone();
                        turn_tools.callable = narrowed;
                        if mode.persists_state()
                            && let Some(ref event) = event_opt
                        {
                            record_and_emit_compaction_event(app, &tree.conversation_id, event);
                        }
                        if has_trailing_ephemeral {
                            shared_prefix_len = compacted.len().saturating_sub(1);
                        }
                        return CompactedTurnPrompt {
                            messages: compacted,
                            tool_specs: turn_tools,
                            shared_prefix_len,
                            readonly_enable_thinking,
                        };
                    }
                    Err(narrow_err) => {
                        tracing::warn!(
                            error = %narrow_err,
                            narrowed_tools = narrowed.len(),
                            "Keyword-narrowed tool compaction still exceeded context budget; clearing tools"
                        );
                    }
                }
            }
            turn_tools.rendered.clear();
            turn_tools.callable.clear();
            if !has_system_message
                && let Some(first) = messages.first_mut()
                && first.role == Role::System
            {
                let fallback_sys = if is_local_backend {
                    resolve_local_system_prompt(base_sys)
                } else {
                    render_agent_prompt(&tool_ctx.tools, base_sys, ToolCallingStyle::None)
                        .full_rendered
                };
                first.content = vec![ContentPart::Text(fallback_sys)];
            }
            match planner
                .plan_and_compact_with_backend(
                    &messages,
                    &[],
                    tool_ctx.tools.bookmark_store(),
                    Some(compactor.as_ref()),
                )
                .await
            {
                Ok((compacted, event_opt)) => {
                    if mode.persists_state()
                        && let Some(ref event) = event_opt
                    {
                        record_and_emit_compaction_event(app, &tree.conversation_id, event);
                    }
                    if has_trailing_ephemeral {
                        shared_prefix_len = compacted.len().saturating_sub(1);
                    }
                    messages = compacted;
                }
                Err(compact_err) => {
                    tracing::warn!(error = %compact_err, "{LOG_SECONDARY_COMPACTION_FAILED}");
                }
            }
        }
    }

    CompactedTurnPrompt {
        messages,
        tool_specs: turn_tools,
        shared_prefix_len,
        readonly_enable_thinking,
    }
}

pub(crate) async fn inject_and_compact_turn_messages_with_backend(
    app: &ChatAppInner,
    preset: &Preset,
    tree: &ConversationTree,
    turn_backend: &Arc<dyn InferenceBackend>,
    messages: Vec<Message>,
) -> (Vec<Message>, TurnToolSpecs) {
    let prepared = build_and_compact_turn_prompt(
        app,
        preset,
        tree,
        turn_backend,
        messages,
        PromptPersistenceMode::PersistTurnState,
        None,
    )
    .await;
    (prepared.messages, prepared.tool_specs)
}

/// Prepared prompt messages and read-only rendered tool specs for an ephemeral `/btw` side
/// question (`L179.B`).
pub(crate) struct PreparedBtwPrompt {
    /// Complete message list (`[Role::System, ...parent_history..., btw_user_message]`).
    pub messages: Vec<Message>,
    /// Canonical parent tool specs passed read-only to preserve Token-0 chat-template prefix
    /// identity (no tool calls are executed during `/btw`).
    pub rendered_tools: Vec<ToolSpec>,
    /// Count of leading messages (`0..shared_prefix_len`) shared identically with the parent turn.
    pub shared_prefix_len: usize,
    /// Sticky `enable_thinking` setting inherited read-only from the parent conversation so chat
    /// templates that embed thinking directives in Zone-0 (`Bailing` `detailed thinking on/off`)
    /// stay 100% token-identical from token 0.
    pub enable_thinking: Option<bool>,
}

fn resolve_readonly_parent_enable_thinking(
    app: &ChatAppInner,
    preset: &Preset,
    tree: &ConversationTree,
    turn_backend: &dyn InferenceBackend,
    parent_messages: &[Message],
) -> Option<bool> {
    let persisted = app
        .runtime_persistence
        .thinking_resolutions
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&tree.conversation_id)
        .copied()
        .or(tree.thinking_resolution);
    let mut enable_thinking = if matches!(
        preset.thinking_mode,
        crate::types::ThinkingMode::On | crate::types::ThinkingMode::Compact
    ) || (preset.thinking_enabled
        && preset.thinking_mode != crate::types::ThinkingMode::Auto)
    {
        Some(true)
    } else if preset.thinking_mode == crate::types::ThinkingMode::Off {
        Some(false)
    } else if let Some(res) = persisted {
        Some(res.mode)
    } else if !turn_backend.default_thinking_enabled() {
        Some(false)
    } else {
        Some(super::should_auto_think_locally(parent_messages, false))
    };
    let max_ctx_usize = turn_backend.caps().max_context_length.get().max(1) as usize;
    let remaining_tokens = preset
        .max_tokens
        .map_or(super::DEFAULT_GOVERNOR_REMAINING_TOKENS, |t| t as usize)
        .min(max_ctx_usize);
    let clamped = super::compute_clamped_thinking_budget(max_ctx_usize, remaining_tokens);
    if (clamped == 0 || !turn_backend.caps().supports_reasoning) && enable_thinking == Some(true) {
        enable_thinking = Some(false);
    }
    enable_thinking
}

/// Builds the `/btw` prompt prefix through the shared [`build_and_compact_turn_prompt`] pipeline
/// in [`PromptPersistenceMode::EphemeralReadOnly`] mode so parent turns and `/btw` share identical
/// `supports_tools`, tool canonicalization, compaction, and local tool rendering without mutating
/// persisted conversation state (`L179.B`).
pub(crate) async fn prepare_ephemeral_btw_request_inputs(
    app: &ChatAppInner,
    preset: &Preset,
    tree: &ConversationTree,
    turn_backend: &Arc<dyn InferenceBackend>,
    ephemeral_user_message: Message,
) -> PreparedBtwPrompt {
    let mut raw_with_ephemeral = tree.active_messages_with_resolved_refs();
    if turn_backend.caps().execution_path == ExecutionPath::Remote {
        super::hydrate_remote_multimodal_messages(app, tree, &mut raw_with_ephemeral);
    }
    raw_with_ephemeral.push(ephemeral_user_message.clone());
    let mut normalized = super::normalize_and_strip_history_with_tree(
        raw_with_ephemeral,
        super::HistoryReasoning::of(turn_backend.as_ref()),
        Some(tree),
    );
    let trailing_btw = if normalized
        .last()
        .is_some_and(|m| m.id == ephemeral_user_message.id)
    {
        normalized.pop().unwrap_or(ephemeral_user_message)
    } else {
        ephemeral_user_message
    };

    let compacted = build_and_compact_turn_prompt(
        app,
        preset,
        tree,
        turn_backend,
        normalized,
        PromptPersistenceMode::EphemeralReadOnly,
        Some(trailing_btw),
    )
    .await;

    PreparedBtwPrompt {
        messages: compacted.messages,
        rendered_tools: compacted.tool_specs.rendered,
        shared_prefix_len: compacted.shared_prefix_len,
        enable_thinking: compacted.readonly_enable_thinking,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_and_remote_tool_descriptions_never_truncate_mid_parenthesis() {
        let webview_desc = r#"Inspect, drive, or serve WebView apps ("get_dom_state", "snapshot", "write_html", "load_html", "navigate", "serve", "stop_server", "screenshot"). Write TypeScript (`.ts`) & SCSS (`.scss`)."#;
        let compact = super::super::tool_set::compact_tool_description(webview_desc);
        assert_eq!(compact, "Inspect, drive, or serve WebView apps");
        assert_eq!(
            compact.matches('(').count(),
            compact.matches(')').count(),
            "parentheses must remain balanced: {compact}"
        );

        let remote_wv = format_remote_tool_description(webview_desc);
        assert!(remote_wv.contains("\"stop_server\""));
        assert!(remote_wv.contains(".scss"));

        let python_desc = "Run sandboxed stdlib-only Monty Python 3 (no third-party `pip`). Persistent `http.server` survives across calls with live `oxc` TypeScript/SCSS transpilation.";
        let remote_py = format_remote_tool_description(python_desc);
        assert!(remote_py.contains("Monty"));
        assert!(remote_py.contains("http.server"));
        assert!(remote_py.contains("oxc"));
    }

    #[test]
    fn remote_alias_deduplication_drops_duplicates_unless_explicitly_enabled() {
        let empty_schema = serde_json::Value::Object(serde_json::Map::new());
        let names = [
            "file_read",
            "read_file",
            "fs_read",
            "file_write",
            "write_file",
            "fs_write",
            "http_request",
            "http_fetch",
            "web_fetch",
            "find_files",
            "glob",
            "search_files",
            "grep",
            "python",
        ];
        let mut specs: Vec<ToolSpec> = names
            .iter()
            .map(|n| ToolSpec::new(flm_agent::ToolName::new(*n), *n, empty_schema.clone()))
            .collect();
        super::super::deduplicate_remote_alias_tool_specs(&mut specs, &[]);
        let kept: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            kept,
            vec![
                "file_read",
                "file_write",
                "http_request",
                "find_files",
                "search_files",
                "python",
            ]
        );

        // Explicit enablement preserves requested alias.
        let mut explicit_specs: Vec<ToolSpec> = ["file_read", "read_file"]
            .iter()
            .map(|n| ToolSpec::new(flm_agent::ToolName::new(*n), *n, empty_schema.clone()))
            .collect();
        super::super::deduplicate_remote_alias_tool_specs(
            &mut explicit_specs,
            &[flm_agent::ToolName::new("read_file")],
        );
        assert_eq!(explicit_specs.len(), 2);
    }
}

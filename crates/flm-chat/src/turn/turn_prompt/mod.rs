//! Prompt preparation and context budget compaction for turn execution.

mod inspection;
mod local_schema;
mod session;
mod tail;
pub mod tool_set;

use std::{borrow::Cow, sync::Arc};

use flm_agent::{
    ContentPart, GenerateRequest, InferenceBackend, Message, MessageMeta, Role, ToolCallingStyle,
    prompts::{
        TAG_MEMORY_CATALOG_OPEN, TAG_SKILLS_OPEN, ZONE0_CATALOG_BLOCK_TAGS,
        cached_local_compact_assistant_prompt as agent_cached_local_compact_prompt,
        render_agent_prompt,
    },
};
pub use flm_agent::{
    agent_loop::{
        CHARS_PER_RADIX_TOKEN, DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS,
        DEFAULT_GOVERNOR_REMAINING_TOKENS, DEFAULT_STREAM_IDLE_TIMEOUT, RADIX_PAGE_BYTE_ALIGNMENT,
        RADIX_PAGE_TOKEN_ALIGNMENT, THINKING_BUDGET_TOOL_HEADROOM_TOKENS,
        align_system_prompt_to_radix_page, compute_clamped_thinking_budget,
    },
    prompts::{strip_inline_think_blocks, strip_inline_think_blocks_cow},
};
pub(crate) use inspection::{
    ResolvedTurnPromptInspection, inject_and_compact_turn_messages_with_backend,
    prepare_ephemeral_btw_request_inputs, resolve_effective_turn_prompt_inspection,
};
pub use session::{
    BTW_SESSION_SCOPE_TAG, INCOGNITO_CONVERSATION_PREFIX, ResolvedTurnSession,
    derive_btw_child_session_id, derive_turn_session, derive_turn_session_id,
};
pub use tail::{
    FORCE_REDECIDE_PER_MESSAGE_GATE_R, ProviderSchemaTarget, STOP_SEQ_THINK_END,
    STOP_SEQ_TOOL_CALL_END, ThinkingResolution, dynamic_stop_sequences_for_model,
    dynamic_stop_sequences_for_style, normalize_mcp_input_schema,
    prepare_ensemble_branch_role_suffix, sanitize_schema_for_provider,
    set_conversation_thinking_mode, should_auto_think_locally,
};
pub use tool_set::*;

pub use crate::radix_cache::*;
use crate::{
    app::ChatAppInner,
    presets::Preset,
    run::{RunId, SessionExecutionMode},
    tree::ConversationTree,
    types::{MessageId, PresetId, TokenCount},
};

/// Message identifier used for the synthesized system prompt message.
pub const SYSTEM_PROMPT_MESSAGE_ID: &str = "sys_prompt";

/// Maximum number of active tool definitions passed in a small-context / mobile local GPU turn request.
const MAX_LOCAL_GPU_ACTIVE_TOOLS: usize = 2;
/// Maximum number of active tool definitions passed in a local multi-step web/server or large-context desktop Vulkan GPU turn request.
const MAX_LOCAL_WEB_WORKFLOW_ACTIVE_TOOLS: usize = 6;
/// Minimum model context length (in tokens) required to unlock the 6-tool local web workflow cap.
const MIN_MULTI_TOOL_CONTEXT_TOKENS: u32 = 4096;
/// Minimum model context length (in tokens) on desktop Vulkan GPUs to allow the 6-tool active set without keyword starvation.
const MIN_DESKTOP_VULKAN_MULTI_TOOL_CONTEXT_TOKENS: u32 = 16_384;

pub(super) fn max_local_active_tools_for_messages(
    messages: &[Message],
    max_context_tokens: u32,
    execution_path: flm_agent::ExecutionPath,
) -> usize {
    if (is_web_or_server_intent(messages) && max_context_tokens >= MIN_MULTI_TOOL_CONTEXT_TOKENS)
        || (execution_path == flm_agent::ExecutionPath::GpuVulkan
            && max_context_tokens >= MIN_DESKTOP_VULKAN_MULTI_TOOL_CONTEXT_TOKENS)
    {
        MAX_LOCAL_WEB_WORKFLOW_ACTIVE_TOOLS
    } else {
        MAX_LOCAL_GPU_ACTIVE_TOOLS
    }
}

/// Lower-case user phrases asking which tools are available (shows the full tool directory).
const TOOL_OVERVIEW_QUERY_PHRASES: [&str; 4] =
    ["what tools", "which tools", "list tools", "available tools"];

/// Infix of message ids synthesized for assistant steps split out of a tool-result message.
const ASSISTANT_STEP_ID_INFIX: &str = "_asst_";
/// Infix of message ids synthesized for tool-result steps split out of an assistant message.
const TOOL_STEP_ID_INFIX: &str = "_tool_";
/// Blank line separating system prompt zones.
pub(super) const PARAGRAPH_BREAK: &str = "\n\n";
/// Separator joining text parts of one message.
const WORD_SEPARATOR: &str = " ";

const LOG_CONSUMED_SPECULATIVE_RECEIPT: &str =
    "consumed speculative prefill receipt on turn request preparation";
pub(super) const LOG_TEMPLATE_RENDER_FAILED: &str = "prompt template render failed";

/// Renders `prompts/system/tool_directory.tmpl.md` as a paragraph appended to the system prompt.
pub(super) fn render_compact_tool_directory(tools: &[flm_agent::ToolSpec]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let names: Vec<String> = tools
        .iter()
        .filter(|spec| {
            tools.len() <= MAX_LOCAL_WEB_WORKFLOW_ACTIVE_TOOLS
                || flm_agent::names::ALL_BUILTIN_TOOL_DESCRIPTORS
                    .iter()
                    .find(|d| d.wire_name == spec.name.as_str())
                    .is_none_or(|d| d.is_recommended)
        })
        .map(|spec| spec.name.as_str().to_owned())
        .collect();
    match flm_agent::prompts::render_tool_directory(names) {
        Ok(directory) => format!("{PARAGRAPH_BREAK}{}", directory.trim()),
        Err(err) => {
            tracing::warn!(error = %err, "{LOG_TEMPLATE_RENDER_FAILED}");
            String::new()
        }
    }
}

pub(super) fn is_local_tool_overview_query(messages: &[Message]) -> bool {
    let Some(last_user) = messages.iter().rev().find(|m| m.role == Role::User) else {
        return false;
    };
    let query = last_user
        .content
        .iter()
        .filter_map(|p| {
            if let ContentPart::Text(t) = p {
                Some(t.to_ascii_lowercase())
            } else {
                None
            }
        })
        .collect::<Vec<_>>()
        .join(WORD_SEPARATOR);
    TOOL_OVERVIEW_QUERY_PHRASES
        .iter()
        .any(|phrase| query.contains(phrase))
}

/// What [`normalize_and_strip_history`] does with the reasoning of assistant turns that precede
/// the last user message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HistoryReasoning {
    /// Drop it, as Qwen-style templates render only the answer of earlier turns.
    Strip,
    /// Keep it for templates that re-render it (Bailing V3 `preserved_thinking`), so the prompt
    /// matches the template and extends the KV cache the previous turn left (`L172.C.3`).
    Preserve,
}

impl HistoryReasoning {
    /// The policy of the backend that renders the prompt.
    pub(crate) fn of(backend: &dyn InferenceBackend) -> Self {
        if backend.preserves_historical_reasoning()
            || backend.caps().execution_path == flm_agent::ExecutionPath::Remote
        {
            Self::Preserve
        } else {
            Self::Strip
        }
    }
}

pub(crate) fn normalize_and_strip_history(
    raw_messages: Vec<Message>,
    history_reasoning: HistoryReasoning,
) -> Vec<Message> {
    normalize_and_strip_history_with_tree(raw_messages, history_reasoning, None)
}

pub(super) fn normalize_and_strip_history_with_tree(
    raw_messages: Vec<Message>,
    history_reasoning: HistoryReasoning,
    tree: Option<&ConversationTree>,
) -> Vec<Message> {
    let mut messages = Vec::with_capacity(raw_messages.len().saturating_mul(2));
    for mut msg in raw_messages {
        flm_agent::tools::model_view::compact_tool_results_for_model(&mut msg);
        if msg.role == Role::Assistant && msg.content.is_empty() {
            continue;
        }
        let persisted_metas = tree.and_then(|t| t.provider_step_metas_for(&msg.id));
        let persisted_step_raws = tree.and_then(|t| t.assistant_step_raws_for(&msg.id));
        if msg.role == Role::Assistant
            && msg
                .content
                .iter()
                .any(|p| matches!(p, ContentPart::ToolResult { .. }))
        {
            let mut step_meta = msg.meta.clone();
            step_meta.assistant_raw = None;
            step_meta.provider_reasoning_meta = None;
            let mut cur_asst_parts = Vec::new();
            let mut cur_tool_parts = Vec::new();
            let mut step_idx = 0usize;
            let mut asst_ordinal = 0usize;
            for part in msg.content {
                if matches!(part, ContentPart::ToolResult { .. }) {
                    if !cur_asst_parts.is_empty() {
                        let id = MessageId::new(format!(
                            "{}{ASSISTANT_STEP_ID_INFIX}{step_idx}",
                            msg.id.as_str()
                        ));
                        let mut this_step_meta = step_meta.clone();
                        if let Some(meta) = persisted_metas.and_then(|s| s.get(asst_ordinal))
                            && !meta.is_empty()
                        {
                            flm_agent::types::record_message_provider_meta(&id, meta.clone());
                            this_step_meta.provider_reasoning_meta = Some(Box::new(meta.clone()));
                        }
                        if let Some(Some(raw)) =
                            persisted_step_raws.and_then(|s| s.get(asst_ordinal))
                        {
                            this_step_meta.assistant_raw = Some(raw.clone());
                        }
                        asst_ordinal = asst_ordinal.saturating_add(1);
                        messages.push(Message {
                            id,
                            role: Role::Assistant,
                            content: std::mem::take(&mut cur_asst_parts),
                            meta: this_step_meta,
                        });
                        step_idx = step_idx.saturating_add(1);
                    }
                    cur_tool_parts.push(part);
                } else {
                    if !cur_tool_parts.is_empty() {
                        let id = format!("{}{TOOL_STEP_ID_INFIX}{step_idx}", msg.id.as_str());
                        messages.push(Message {
                            id: MessageId::new(id),
                            role: Role::Tool,
                            content: std::mem::take(&mut cur_tool_parts),
                            meta: step_meta.clone(),
                        });
                        step_idx = step_idx.saturating_add(1);
                    }
                    cur_asst_parts.push(part);
                }
            }
            if !cur_asst_parts.is_empty() {
                let id = MessageId::new(format!(
                    "{}{ASSISTANT_STEP_ID_INFIX}{step_idx}",
                    msg.id.as_str()
                ));
                let mut this_step_meta = step_meta.clone();
                if let Some(meta) = persisted_metas.and_then(|s| s.get(asst_ordinal))
                    && !meta.is_empty()
                {
                    flm_agent::types::record_message_provider_meta(&id, meta.clone());
                    this_step_meta.provider_reasoning_meta = Some(Box::new(meta.clone()));
                }
                if let Some(Some(raw)) = persisted_step_raws.and_then(|s| s.get(asst_ordinal)) {
                    this_step_meta.assistant_raw = Some(raw.clone());
                }
                messages.push(Message {
                    id,
                    role: Role::Assistant,
                    content: cur_asst_parts,
                    meta: this_step_meta,
                });
            }
            if !cur_tool_parts.is_empty() {
                let id = format!("{}{TOOL_STEP_ID_INFIX}{step_idx}", msg.id.as_str());
                messages.push(Message {
                    id: MessageId::new(id),
                    role: Role::Tool,
                    content: cur_tool_parts,
                    meta: step_meta,
                });
            }
        } else {
            if msg.role == Role::Assistant
                && let Some(meta) = persisted_metas.and_then(|s| s.first())
                && !meta.is_empty()
            {
                flm_agent::types::record_message_provider_meta(&msg.id, meta.clone());
                msg.meta.provider_reasoning_meta = Some(Box::new(meta.clone()));
            }
            messages.push(msg);
        }
    }

    if history_reasoning == HistoryReasoning::Strip
        && let Some(last_user_idx) = messages.iter().rposition(|m| m.role == Role::User)
    {
        for (idx, msg) in messages.iter_mut().enumerate() {
            if msg.role == Role::Assistant && idx < last_user_idx {
                msg.content
                    .retain(|part| !matches!(part, ContentPart::Reasoning(_)));
                for part in &mut msg.content {
                    if let ContentPart::Text(s) = part {
                        match strip_inline_think_blocks_cow(s) {
                            Cow::Borrowed(trimmed) => {
                                if trimmed.len() != s.len() {
                                    *s = trimmed.to_owned();
                                }
                            }
                            Cow::Owned(stripped) => {
                                *s = stripped;
                            }
                        }
                    }
                }
            }
        }
    }
    messages
}

fn candidate_tool_pool_for_preset(
    preset: &Preset,
    all_available_specs: &[flm_agent::ToolSpec],
) -> Vec<flm_agent::ToolSpec> {
    let mut pool = all_available_specs.to_vec();
    if !preset.enabled_tools.is_empty() {
        pool.retain(|s| preset.enabled_tools.contains(&s.name));
    }
    pool
}

fn union_turn_intent_tools_up_to_budget(
    set: &mut ConversationToolSet,
    preset: &Preset,
    messages: &[Message],
    all_available_specs: &[flm_agent::ToolSpec],
    max_local_tools: usize,
) -> bool {
    if set.all_tools().len() >= max_local_tools || is_local_tool_overview_query(messages) {
        return false;
    }
    let pool = candidate_tool_pool_for_preset(preset, all_available_specs);
    let mut newly_triggered = keyword_select_tools(messages, &pool);
    if newly_triggered.is_empty() {
        return false;
    }
    let remaining_slots = max_local_tools.saturating_sub(set.all_tools().len());
    truncate_local_tools(messages, &mut newly_triggered, remaining_slots);
    let user_turn_count = messages
        .iter()
        .filter(|m| m.role == Role::User)
        .count()
        .max(1);
    let prev_appended_len = set.appended_tools.len();
    for spec in newly_triggered {
        if set.all_tools().len() >= max_local_tools {
            break;
        }
        set.append_tool(spec, user_turn_count);
    }
    set.appended_tools.len() > prev_appended_len
}

/// `(alias, canonical)` pairs omitted from rendered remote tool declarations when the canonical
/// tool is already present (unless explicitly requested via `preset.enabled_tools`). Aliases stay
/// registered in [`flm_agent::ToolRegistry`] so legacy/Python invocations still dispatch cleanly.
const REMOTE_DUPLICATE_TOOL_ALIASES: [(&str, &str); 8] = [
    ("read_file", "file_read"),
    ("fs_read", "file_read"),
    ("write_file", "file_write"),
    ("fs_write", "file_write"),
    ("http_fetch", "http_request"),
    ("web_fetch", "http_request"),
    ("glob", "find_files"),
    ("grep", "search_files"),
];

fn deduplicate_remote_alias_tool_specs(
    specs: &mut Vec<flm_agent::ToolSpec>,
    explicit_enabled: &[flm_agent::ToolName],
) {
    let present: std::collections::HashSet<String> =
        specs.iter().map(|s| s.name.as_str().to_owned()).collect();
    specs.retain(|spec| {
        let name = spec.name.as_str();
        if explicit_enabled.iter().any(|e| e.as_str() == name) {
            return true;
        }
        !REMOTE_DUPLICATE_TOOL_ALIASES
            .iter()
            .any(|&(alias, canonical)| alias == name && present.contains(canonical))
    });
}

pub(super) fn resolve_conversation_tool_set(
    app: &ChatAppInner,
    preset: &Preset,
    tree: &ConversationTree,
    messages: &[Message],
    all_available_specs: &[flm_agent::ToolSpec],
    turn_backend_caps: &flm_agent::BackendCaps,
    (is_local_backend, persist): (bool, bool),
) -> ConversationToolSet {
    let max_local_tools = max_local_active_tools_for_messages(
        messages,
        turn_backend_caps.max_context_length.get(),
        turn_backend_caps.execution_path,
    );
    let compute_turn1_base_tools = || {
        if is_local_backend && is_local_tool_overview_query(messages) {
            return Vec::new();
        }
        let mut initial = all_available_specs.to_vec();
        if !preset.enabled_tools.is_empty() {
            initial.retain(|s| preset.enabled_tools.contains(&s.name));
            if is_local_backend {
                if initial.len() > max_local_tools || !turn_backend_caps.supports_reasoning {
                    let selected = keyword_select_tools(messages, &initial);
                    if !selected.is_empty() || !turn_backend_caps.supports_reasoning {
                        initial = selected;
                    }
                }
                truncate_local_tools(messages, &mut initial, max_local_tools);
            }
        } else if is_local_backend {
            initial = keyword_select_tools(messages, &initial);
            truncate_local_tools(messages, &mut initial, max_local_tools);
        } else {
            deduplicate_remote_alias_tool_specs(&mut initial, &preset.enabled_tools);
        }
        initial
    };

    if FORCE_KEYWORD_RESELECTION_GATE_R.load(std::sync::atomic::Ordering::Relaxed) {
        let filtered = candidate_tool_pool_for_preset(preset, all_available_specs);
        let mut dynamic_selected = keyword_select_tools(messages, &filtered);
        if is_local_backend {
            truncate_local_tools(messages, &mut dynamic_selected, max_local_tools);
        }
        ConversationToolSet::new(dynamic_selected, tree.nodes.len())
    } else {
        let existing_mem = app
            .runtime_persistence
            .conversation_tool_sets
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&tree.conversation_id)
            .cloned();
        let existing = match (existing_mem, tree.conversation_tool_set.as_ref()) {
            (Some(mem_set), Some(tree_set))
                if tree_set.appended_tools.len() > mem_set.appended_tools.len()
                    || (mem_set.base_tools.is_empty() && !tree_set.base_tools.is_empty()) =>
            {
                let restored = tree_set.clone();
                if persist {
                    app.runtime_persistence
                        .conversation_tool_sets
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(tree.conversation_id.clone(), restored.clone());
                }
                Some(restored)
            }
            (Some(mem_set), _) => Some(mem_set),
            (None, Some(tree_set)) => {
                let restored = tree_set.clone();
                if persist {
                    app.runtime_persistence
                        .conversation_tool_sets
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(tree.conversation_id.clone(), restored.clone());
                }
                Some(restored)
            }
            (None, None) => None,
        };
        if let Some(mut set) = existing {
            let mut mutated = false;
            if set.base_tools.is_empty()
                && (set.resolved_at_turn == 0 || set.appended_tools.is_empty())
            {
                let new_base = compute_turn1_base_tools();
                if !new_base.is_empty() || (set.resolved_at_turn == 0 && !messages.is_empty()) {
                    set.populate_unresolved_base_tools(new_base, tree.nodes.len().max(1));
                    mutated = true;
                }
            } else if is_local_backend
                && union_turn_intent_tools_up_to_budget(
                    &mut set,
                    preset,
                    messages,
                    all_available_specs,
                    max_local_tools,
                )
            {
                mutated = true;
            }
            if mutated && persist {
                app.runtime_persistence
                    .conversation_tool_sets
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(tree.conversation_id.clone(), set.clone());
            }
            set
        } else {
            let set = ConversationToolSet::new(compute_turn1_base_tools(), tree.nodes.len().max(1));
            if persist && !messages.is_empty() {
                app.runtime_persistence
                    .conversation_tool_sets
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(tree.conversation_id.clone(), set.clone());
            }
            set
        }
    }
}

/// Returns the process-cached trimmed compact local assistant prompt (`L165.A.3`, `L176.D.1`).
#[must_use]
pub fn cached_local_compact_assistant_prompt() -> &'static str {
    agent_cached_local_compact_prompt().trim()
}

/// Returns the process-cached default concise local reasoning persona prompt (`L176.D.1`).
#[must_use]
pub fn cached_default_concise_persona_prompt() -> &'static str {
    cached_local_compact_assistant_prompt()
}

/// Removes Zone-0 `<skills>` / `<memory_catalog>` blocks that compact local models cannot use.
fn strip_local_catalog_blocks(sys: &str) -> String {
    let mut cleaned = sys.to_owned();
    for (open_tag, close_tag) in ZONE0_CATALOG_BLOCK_TAGS {
        while let Some(start) = cleaned.find(open_tag) {
            if let Some(rel_end) = cleaned[start..].find(close_tag) {
                let end = start + rel_end + close_tag.len();
                cleaned.drain(start..end);
            } else {
                cleaned.truncate(start);
                break;
            }
        }
    }
    cleaned.trim().to_owned()
}

pub(super) fn resolve_local_system_prompt(base_sys: Option<&str>) -> String {
    let default_prompt = cached_local_compact_assistant_prompt();
    match base_sys
        .map(strip_local_catalog_blocks)
        .filter(|s| !s.is_empty())
    {
        Some(custom) if custom != default_prompt => custom,
        _ => default_prompt.to_owned(),
    }
}

pub(super) fn ensure_turn_system_message(
    app: &ChatAppInner,
    turn_backend: &Arc<dyn InferenceBackend>,
    tools: &flm_agent::ToolRegistry,
    messages: &mut Vec<Message>,
    base_sys: Option<&str>,
    compact_tool_dir: &str,
) -> bool {
    let is_local_backend = matches!(
        turn_backend.caps().execution_path,
        flm_agent::ExecutionPath::GpuVulkan
            | flm_agent::ExecutionPath::WebGpu
            | flm_agent::ExecutionPath::CpuReference
    );
    let has_system_message = messages.first().is_some_and(|m| m.role == Role::System);
    let mem_catalog = if is_local_backend {
        String::new()
    } else {
        tools.memory_store().map_or_else(String::new, |ms| {
            ms.render_capped_catalog_xml(flm_agent::prompts::MAX_MEMORY_CATALOG_TOKENS)
        })
    };
    if !has_system_message {
        let style = ToolCallingStyle::None;
        let rendered_sys = if is_local_backend {
            resolve_local_system_prompt(base_sys)
        } else {
            render_agent_prompt(tools, base_sys, style).full_rendered
        };
        if !rendered_sys.trim().is_empty() {
            let mut full_sys = rendered_sys;
            if !compact_tool_dir.is_empty() {
                full_sys.push_str(compact_tool_dir);
            }
            if !is_local_backend {
                let zone_0c = app.zone_0c_skill_catalog();
                if !zone_0c.is_empty() && !full_sys.contains(TAG_SKILLS_OPEN) {
                    full_sys.push_str(PARAGRAPH_BREAK);
                    full_sys.push_str(&zone_0c);
                }
                if !mem_catalog.is_empty() && !full_sys.contains(TAG_MEMORY_CATALOG_OPEN) {
                    full_sys.push_str(PARAGRAPH_BREAK);
                    full_sys.push_str(&mem_catalog);
                }
            }
            messages.insert(
                0,
                Message {
                    id: MessageId::new(SYSTEM_PROMPT_MESSAGE_ID),
                    role: Role::System,
                    content: vec![ContentPart::Text(full_sys)],
                    meta: MessageMeta::default(),
                },
            );
        }
    } else if let Some(first_msg) = messages.first_mut()
        && first_msg.role == Role::System
    {
        for part in &mut first_msg.content {
            if let ContentPart::Text(sys_text) = part {
                if !compact_tool_dir.is_empty() && !sys_text.contains(compact_tool_dir.trim()) {
                    sys_text.push_str(compact_tool_dir);
                }
                if !is_local_backend {
                    let zone_0c = app.zone_0c_skill_catalog();
                    if !zone_0c.is_empty() && !sys_text.contains(TAG_SKILLS_OPEN) {
                        sys_text.push_str(PARAGRAPH_BREAK);
                        sys_text.push_str(&zone_0c);
                    }
                    if !mem_catalog.is_empty() && !sys_text.contains(TAG_MEMORY_CATALOG_OPEN) {
                        sys_text.push_str(PARAGRAPH_BREAK);
                        sys_text.push_str(&mem_catalog);
                    }
                }
                break;
            }
        }
    }
    has_system_message
}

/// Resolves or restores the sticky [`ThinkingResolution`] for a conversation turn (`Track L153.A.1`).
#[must_use]
pub fn resolve_sticky_thinking_for_turn(
    app: &ChatAppInner,
    tree: &ConversationTree,
    raw_messages: &[Message],
) -> ThinkingResolution {
    let is_gate_r_perturbed =
        FORCE_REDECIDE_PER_MESSAGE_GATE_R.load(std::sync::atomic::Ordering::Relaxed);
    if !is_gate_r_perturbed {
        let mem_res = app
            .runtime_persistence
            .thinking_resolutions
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&tree.conversation_id)
            .copied();
        match (mem_res, tree.thinking_resolution) {
            (Some(mem), Some(persisted)) if persisted.decided_at_turn > mem.decided_at_turn => {
                app.runtime_persistence
                    .thinking_resolutions
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(tree.conversation_id.clone(), persisted);
                return persisted;
            }
            (Some(mem), _) => return mem,
            (None, Some(persisted)) => {
                app.runtime_persistence
                    .thinking_resolutions
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(tree.conversation_id.clone(), persisted);
                return persisted;
            }
            (None, None) => {}
        }
    }
    let is_plan_mode = app
        .runtime_persistence
        .execution_modes
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&tree.conversation_id)
        .copied()
        == Some(SessionExecutionMode::PlanReadOnly);
    let decided = should_auto_think_locally(raw_messages, is_plan_mode);
    let res = ThinkingResolution {
        mode: decided,
        decided_at_turn: tree.nodes.len(),
    };
    if !is_gate_r_perturbed {
        app.runtime_persistence
            .thinking_resolutions
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(tree.conversation_id.clone(), res);
    }
    res
}

fn snapshot_turn_prompt_persistence(
    app: &ChatAppInner,
    tree: &ConversationTree,
) -> (Option<(bool, usize)>, usize) {
    let thinking_res = app
        .runtime_persistence
        .thinking_resolutions
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&tree.conversation_id)
        .map(|r| (r.mode, r.decided_at_turn))
        .or_else(|| {
            tree.thinking_resolution
                .map(|r| (r.mode, r.decided_at_turn))
        });
    let appended_tools_count = app
        .runtime_persistence
        .conversation_tool_sets
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&tree.conversation_id)
        .map_or(0, |s| s.appended_tools.len())
        .max(
            tree.conversation_tool_set
                .as_ref()
                .map_or(0, |s| s.appended_tools.len()),
        );
    (thinking_res, appended_tools_count)
}

/// Monotonic epoch incremented on runtime mode, effort, tool-group, MCP, or workspace changes
/// so [`TurnPromptCacheKey`] invalidates stale cached [`GenerateRequest`] entries (`P2-2`).
static RUNTIME_PROMPT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Advances and returns the global runtime prompt cache epoch (`P2-2`).
pub fn bump_runtime_prompt_epoch() -> u64 {
    RUNTIME_PROMPT_EPOCH
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
        .saturating_add(1)
}

/// Returns the current global runtime prompt cache epoch (`P2-2`).
#[must_use]
pub fn runtime_prompt_epoch() -> u64 {
    RUNTIME_PROMPT_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

fn compute_runtime_prompt_fingerprint(
    app: &ChatAppInner,
    tree: &ConversationTree,
    mode: SessionExecutionMode,
) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mix = |acc: &mut u64, val: u64| {
        *acc ^= val;
        *acc = acc.wrapping_mul(FNV_PRIME);
    };
    let mut h = FNV_OFFSET;
    mix(&mut h, runtime_prompt_epoch());
    mix(&mut h, fnv1a_hash_bytes(mode.as_str().as_bytes()));
    if let Some(ov) = app.effective_execution_mode_override(&tree.conversation_id) {
        mix(&mut h, fnv1a_hash_bytes(ov.as_str().as_bytes()));
    }
    let active_effort = *app
        .subsystems
        .active_effort
        .read()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
    if let Some(effort) = active_effort {
        mix(&mut h, u64::from(effort.default_thinking_budget()));
    }
    let tools = app.tools_for_conversation(&tree.conversation_id);
    if let Some(root) = tools.effective_workspace_root() {
        mix(&mut h, fnv1a_hash_bytes(root.to_string_lossy().as_bytes()));
    }
    let mut group_bits: u64 = 0;
    for (idx, group) in flm_agent::catalog::ToolGroup::ALL.iter().enumerate() {
        if tools.is_tool_group_loaded_in_prompt(*group) && idx < 64 {
            group_bits |= 1u64 << idx;
        }
    }
    mix(&mut h, group_bits);
    let mut tool_names = tools.tool_names();
    tool_names.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    mix(&mut h, fnv1a_hash_bytes(&tool_names.len().to_le_bytes()));
    for tn in &tool_names {
        if tn.as_str().starts_with(flm_agent::names::MCP_TOOL_PREFIX) {
            mix(&mut h, fnv1a_hash_bytes(tn.as_str().as_bytes()));
        }
    }
    h
}

/// Prepares the [`GenerateRequest`] for a turn execution step (`L80.E.3`, `L179.B`).
pub async fn prepare_turn_request(
    app: &ChatAppInner,
    preset_id: &PresetId,
    tree: &ConversationTree,
    run_id: Option<&RunId>,
) -> GenerateRequest {
    let ResolvedTurnSession {
        preset,
        turn_backend,
        priority,
        mode,
        enable_thinking_override,
        scoped_session_id: _,
        request_session_id: session_id,
        preset_hash,
    } = derive_turn_session(app, preset_id, tree, run_id).await;
    let active_model_id = turn_backend.model_id();

    let (cursor_content_parts_len, cursor_content_hash) = hash_cursor_node_content(tree);
    let gate_r_flags =
        u8::from(FORCE_REDECIDE_PER_MESSAGE_GATE_R.load(std::sync::atomic::Ordering::Relaxed))
            | (u8::from(
                FORCE_KEYWORD_RESELECTION_GATE_R.load(std::sync::atomic::Ordering::Relaxed),
            ) << 1);
    let (thinking_res, appended_tools_count) = snapshot_turn_prompt_persistence(app, tree);
    let sampling_model_id = if active_model_id.trim().is_empty() {
        preset.model.as_deref().unwrap_or("")
    } else {
        active_model_id
    };
    let live_sampling = app.live_sampling_for_model(sampling_model_id);
    let runtime_fp = compute_runtime_prompt_fingerprint(app, tree, mode);
    let effective_preset_hash = (preset_hash ^ runtime_fp).wrapping_mul(0x0100_0000_01b3);
    let key = TurnPromptCacheKey {
        conv_hash: fnv1a_hash_bytes(tree.conversation_id.as_str().as_bytes()),
        preset_hash: effective_preset_hash,
        backend_model_hash: fnv1a_hash_bytes(active_model_id.as_bytes()),
        max_context_tokens: turn_backend.caps().max_context_length.get(),
        run_hash: run_id.map_or(0, |r| fnv1a_hash_bytes(r.as_str().as_bytes())),
        node_count: tree.nodes.len(),
        cursor_hash: tree
            .cursor
            .as_ref()
            .map_or(0, |c| fnv1a_hash_bytes(c.as_str().as_bytes())),
        cursor_content_parts_len,
        cursor_content_hash,
        branch_counter: tree.branch_counter,
        updated_at: tree.updated_at,
        gate_r_flags,
        thinking_res,
        appended_tools_count,
        sampling_overrides: live_sampling,
        checkpoint_sampling_hash: turn_backend
            .default_sampling()
            .map_or(0, |s| s.fingerprint_u64()),
    };

    let cached = lookup_cached_turn_request(&key);

    if let Some(receipt) = app
        .speculative_prefill
        .on_turn_submitted(&tree.conversation_id)
    {
        tracing::debug!(
            conv_id = %receipt.conv_id,
            prefilled_tokens = receipt.prefilled_tokens,
            completed = receipt.completed,
            "{LOG_CONSUMED_SPECULATIVE_RECEIPT}"
        );
    }

    if let Some(req) = cached {
        return req;
    }

    let mut raw_messages = tree.active_messages_with_resolved_refs();
    if turn_backend.caps().execution_path == flm_agent::ExecutionPath::Remote {
        hydrate_remote_multimodal_messages(app, tree, &mut raw_messages);
    }

    let stripped = normalize_and_strip_history_with_tree(
        raw_messages,
        HistoryReasoning::of(turn_backend.as_ref()),
        Some(tree),
    );
    let mut enable_thinking = tail::resolve_turn_enable_thinking(
        app,
        tree,
        &preset,
        turn_backend.as_ref(),
        (mode, enable_thinking_override, thinking_res),
        &stripped,
    );
    let (messages, turn_tools) =
        inject_and_compact_turn_messages_with_backend(app, &preset, tree, &turn_backend, stripped)
            .await;

    let is_remote_backend = turn_backend.caps().execution_path == flm_agent::ExecutionPath::Remote;
    let max_ctx_usize = turn_backend.caps().max_context_length.get().max(1) as usize;
    let base_max_tokens = live_sampling.max_output_tokens.or_else(|| {
        if is_remote_backend {
            Some(
                preset
                    .max_tokens
                    .map_or(crate::app_mount::DEFAULT_MAX_TURN_TOKENS, |p| {
                        p.max(crate::app_mount::DEFAULT_MAX_TURN_TOKENS)
                    }),
            )
        } else {
            preset.max_tokens
        }
    });
    let remaining_tokens = base_max_tokens
        .map_or(DEFAULT_GOVERNOR_REMAINING_TOKENS, |t| t as usize)
        .min(max_ctx_usize);
    let clamped_thinking_budget = compute_clamped_thinking_budget(max_ctx_usize, remaining_tokens);
    let active_effort_budget = app
        .subsystems
        .active_effort
        .read()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
        .map(|lvl| lvl.default_thinking_budget() as usize);
    let explicit_reasoning_budget = active_effort_budget
        .or(live_sampling.reasoning_budget)
        .map(|budget| clamped_thinking_budget.min(budget));
    let effective_thinking_budget = explicit_reasoning_budget.unwrap_or(clamped_thinking_budget);
    if (effective_thinking_budget == 0 || !turn_backend.caps().supports_reasoning)
        && enable_thinking == Some(true)
    {
        enable_thinking = Some(false);
    }

    let tool_choice = (!turn_tools.callable.is_empty()).then_some(flm_agent::ToolChoice::Auto);

    let effective_max_tokens = match (base_max_tokens, app.config.max_turn_tokens) {
        (Some(p), Some(cap)) => {
            if live_sampling.max_output_tokens.is_some()
                && cap == crate::app_mount::DEFAULT_MAX_TURN_TOKENS
            {
                Some(TokenCount::new(p))
            } else {
                Some(TokenCount::new(p.min(cap)))
            }
        }
        (Some(p), None) => Some(TokenCount::new(p)),
        (None, Some(cap)) => Some(TokenCount::new(cap)),
        (None, None) => None,
    };

    let grammar_schema = app.config.response_json_schema.clone().or_else(|| {
        flm_agent::grammar_automaton::build_tool_call_json_schema(
            &turn_tools.callable,
            tool_choice.as_ref(),
        )
        .map(|s| s.to_string())
    });

    let resolved_sampling =
        tail::resolve_effective_turn_sampling(turn_backend.as_ref(), &preset, &live_sampling);

    let req = GenerateRequest {
        messages,
        temperature: resolved_sampling.temperature,
        top_p: resolved_sampling.top_p,
        repetition_penalty: resolved_sampling.repetition_penalty,
        top_k: resolved_sampling.top_k,
        min_p: resolved_sampling.min_p,
        max_tokens: effective_max_tokens,
        session_id,
        priority,
        mode,
        enable_thinking,
        reasoning_budget: explicit_reasoning_budget,
        seed: live_sampling.seed,
        partial_token_ids: None,
        tools: turn_tools.rendered,
        tool_choice,
        grammar_schema,
    };

    let (post_thinking_res, post_appended_tools_count) =
        snapshot_turn_prompt_persistence(app, tree);
    let post_key = TurnPromptCacheKey {
        thinking_res: post_thinking_res.or(key.thinking_res),
        appended_tools_count: post_appended_tools_count.max(key.appended_tools_count),
        ..key
    };
    store_cached_turn_request(post_key, req.clone());

    req
}

pub(super) fn hydrate_remote_multimodal_messages(
    app: &ChatAppInner,
    tree: &ConversationTree,
    raw_messages: &mut [Message],
) {
    const MIME_APPLICATION_PDF: &str = "application/pdf";
    for msg in raw_messages {
        if msg.role != Role::User {
            continue;
        }
        let Some(node) = tree.nodes.get(&msg.id) else {
            continue;
        };
        for att in &node.attachments {
            if let Err(err) = app.attachments.read_sync(&att.hash) {
                tracing::debug!(hash = %att.hash, error = %err, "attachment bytes absent during remote prompt hydration");
                continue;
            }
            if att.mime_type.eq_ignore_ascii_case(MIME_APPLICATION_PDF) {
                let pdf_marker = format!(
                    "[File: {} (application/pdf, sha256={})]",
                    att.name, att.hash
                );
                let already_present = msg
                    .content
                    .iter()
                    .any(|p| matches!(p, ContentPart::Text(txt) if txt.contains(&pdf_marker)));
                if !already_present {
                    msg.content.push(ContentPart::Text(pdf_marker));
                }
            }
        }
    }
}

#[cfg(test)]
mod scoped_session_id_tests {
    use super::derive_turn_session_id;
    use crate::{
        presets::Preset,
        tree::ConversationTree,
        types::{ConversationId, PresetId},
    };

    #[test]
    fn test_derive_turn_session_id_binds_active_model_id_and_matches_across_callers() {
        let tree = ConversationTree::new(
            ConversationId::new("conv-tool-gap-ssot"),
            PresetId::new("assistant"),
        );
        let preset = Preset::default_assistant();
        let (with_model, hash_with_model) =
            derive_turn_session_id(&tree, &preset, "gpu_vulkan", "edge0-8b");
        let (without_model, hash_without_model) =
            derive_turn_session_id(&tree, &preset, "gpu_vulkan", "");
        let (repeated, hash_repeated) =
            derive_turn_session_id(&tree, &preset, "gpu_vulkan", "  edge0-8b ");
        assert_eq!(
            (with_model.clone(), hash_with_model),
            (repeated, hash_repeated),
            "trimmed active_model_id must derive identical scoped SessionId"
        );
        assert_ne!(
            with_model, without_model,
            "omitting active_model_id must produce a distinct SessionId (regression for Tool-Gap yield mismatch)"
        );
        assert_ne!(hash_with_model, hash_without_model);
    }
}

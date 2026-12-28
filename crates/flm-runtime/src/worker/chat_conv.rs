//! Formatting and conversion of agent messages to tokenizer chat messages.

#![forbid(unsafe_code)]

use flm_agent::{ContentPart, Message, Role};
use flm_tokenizer::chat_template::{
    ChatMessage, ChatRole, ChatTemplate, ThinkingOption, ToolCallFormat, markers,
};

/// JSON prefix for a structured tool result payload inside `ChatRole::Tool`.
const TOOL_RESULT_JSON_ID_PREFIX: &str = "{\"id\":\"";
/// JSON separator before `output` field in tool result payload.
const TOOL_RESULT_JSON_OUTPUT_SEP: &str = "\",\"output\":";
/// JSON separator before `is_error` field in tool result payload.
const TOOL_RESULT_JSON_ERR_SEP: &str = ",\"is_error\":";
/// JSON closing brace for tool result payload.
const TOOL_RESULT_JSON_SUFFIX: &str = "}";

fn format_tool_result_body(id: &str, output: &str, is_error: bool) -> String {
    let safe_output = if flm_agent::hardening::has_injection_delimiters(output) {
        std::borrow::Cow::Owned(flm_agent::hardening::quarantine_untrusted_tool_output(
            output,
        ))
    } else {
        std::borrow::Cow::Borrowed(output)
    };
    let mut s = String::with_capacity(safe_output.len() + 48);
    s.push_str(TOOL_RESULT_JSON_ID_PREFIX);
    s.push_str(id);
    s.push_str(TOOL_RESULT_JSON_OUTPUT_SEP);
    s.push_str(&safe_output);
    s.push_str(TOOL_RESULT_JSON_ERR_SEP);
    s.push_str(if is_error {
        flm_agent::prompts::BOOL_TRUE_STR
    } else {
        flm_agent::prompts::BOOL_FALSE_STR
    });
    s.push_str(TOOL_RESULT_JSON_SUFFIX);
    s
}

/// Extracts [`flm_tokenizer::MediaSlot`]s from inline media markers in `messages`.
///
/// Recognizes `[Image:/Audio:/Video: ... sha256=...]` and
/// `<attachment ... mime_type="..." hash="..." />` in document order using default grids from
/// [`flm_tokenizer::multimodal_plan`].
#[must_use]
pub fn extract_media_slots_from_messages(messages: &[Message]) -> Vec<flm_tokenizer::MediaSlot> {
    let mut attachments = Vec::new();
    for msg in messages {
        for part in &msg.content {
            if let ContentPart::Text(text) = part {
                let _replaced =
                    flm_tokenizer::multimodal_plan::replace_inline_media_markers_in_text(
                        text,
                        &mut attachments,
                    );
            }
        }
    }
    attachments
        .into_iter()
        .map(|att| {
            let grid = match att.kind {
                flm_tokenizer::MediaKind::Image => {
                    flm_tokenizer::multimodal_plan::DEFAULT_IMAGE_GRID
                }
                flm_tokenizer::MediaKind::Audio => {
                    flm_tokenizer::multimodal_plan::DEFAULT_AUDIO_GRID
                }
                flm_tokenizer::MediaKind::Video => {
                    flm_tokenizer::multimodal_plan::DEFAULT_VIDEO_GRID
                }
            };
            let source = match att.inline_bytes {
                Some(bytes) if !bytes.is_empty() => flm_tokenizer::MediaSource::Bytes(bytes),
                _ => flm_tokenizer::MediaSource::StoreRef(att.media_ref.as_bytes()),
            };
            flm_tokenizer::MediaSlot::new(att.media_ref.as_bytes(), att.kind, grid, source)
        })
        .collect()
}

/// Lowers a sentinel-rendered prompt into an exact model-aware [`flm_tokenizer::PromptPlan`]
/// using `engine.model.model_dir` `config.json` tokens (when available) plus tokenizer probes.
///
/// # Errors
/// Returns an error string if tokenization fails.
pub(crate) fn lower_sentinel_rendered_prompt_for_engine(
    engine: &flm_engine::Engine,
    rendered_with_sentinels: &str,
    attachments: &[flm_tokenizer::multimodal_plan::PendingMediaAttachment],
) -> Result<flm_tokenizer::PromptPlan, String> {
    let config_tokens = engine
        .model
        .model_dir
        .as_deref()
        .and_then(flm_tokenizer::multimodal_plan::MultimodalConfigTokens::from_model_dir);
    let delimiters =
        flm_tokenizer::multimodal_plan::ResolvedMultimodalDelimiters::resolve_for_tokenizer(
            config_tokens.as_ref(),
            engine.tokenizer.as_ref(),
        );
    let encode_fn = |text: &str, opts: flm_tokenizer::EncodeOptions| {
        engine
            .tokenizer
            .encode_with_options(text, opts)
            .map_err(|err| format!("Tokenizer encode error: {err}"))
    };
    flm_tokenizer::multimodal_plan::lower_sentinel_rendered_prompt_to_plan(
        rendered_with_sentinels,
        attachments,
        &delimiters,
        &encode_fn,
    )
}

/// Validates that every [`flm_tokenizer::MediaSlot`] in `plan` has registered payload bytes and
/// that `model` exposes the required vision or audio encoder/projector.
///
/// # Errors
/// Returns [`crate::error::RuntimeError::Engine`] loudly on missing payload bytes or unsupported
/// modality so requests never silently drop media.
pub(crate) fn validate_multimodal_plan_for_model(
    model: &flm_model::Model,
    plan: &flm_tokenizer::PromptPlan,
) -> Result<(), crate::error::RuntimeError> {
    for slot in plan.media() {
        if slot.resolve_payload_bytes().is_none() {
            return Err(crate::error::RuntimeError::Engine(format!(
                "Attached {} media slot (sha256={}) has no registered payload bytes",
                slot.kind,
                flm_tokenizer::MediaRef::new(slot.digest).to_hex()
            )));
        }
        let supported = match slot.kind {
            flm_tokenizer::MediaKind::Image | flm_tokenizer::MediaKind::Video => model.has_vision(),
            flm_tokenizer::MediaKind::Audio => model.has_audio(),
        };
        if !supported {
            return Err(crate::error::RuntimeError::Engine(format!(
                "Loaded model does not support attached {} media (missing required vision/audio encoder)",
                slot.kind
            )));
        }
    }
    Ok(())
}

/// Validates and prefills a lowered inline multimodal [`flm_tokenizer::PromptPlan`] into `session`.
///
/// Resets any prior non-zero session state before prefill so KV positions never desync with a
/// stale text-only prefix, and leaves `session.token_history` synchronized with `session.step`.
///
/// # Errors
/// Returns [`crate::error::RuntimeError`] on missing payload bytes, unsupported modality, device
/// loss, or prefill failure.
pub(crate) fn prefill_multimodal_prompt_plan(
    engine: &flm_engine::Engine,
    plan: &flm_tokenizer::PromptPlan,
    session: &mut flm_engine::SessionState,
    logits: &mut [f32],
) -> Result<(), crate::error::RuntimeError> {
    validate_multimodal_plan_for_model(&engine.model, plan)?;
    if session.step > 0 || !session.token_history.is_empty() {
        session.reset();
    }
    flm_engine::prefill::prefill_plan_with_media(
        &engine.model,
        plan,
        &[],
        session,
        Some(engine.prefill_chunk_size),
        logits,
    )
    .map_err(|err| {
        if matches!(err, flm_common::Error::DeviceLost(_)) || engine.model.context.is_lost() {
            crate::error::RuntimeError::DeviceLost(format!(
                "Device lost during multimodal prefill: {err}"
            ))
        } else {
            crate::error::RuntimeError::Engine(format!("Multimodal prefill error: {err}"))
        }
    })?;
    Ok(())
}

/// Builds an inline multimodal [`flm_tokenizer::PromptPlan`] from a full [`crate::types::GenerateRequest`]
/// when inline media markers are present, preserving `tools`, `scoped_tools`, `staged_tools_key`,
/// `tool_choice`, and `enable_thinking` (`P1-3`).
///
/// # Errors
/// Returns [`crate::error::RuntimeError::Engine`] if rendering or multimodal lowering fails.
pub(crate) fn build_inline_multimodal_plan_for_request(
    engine: &flm_engine::Engine,
    req: &crate::types::GenerateRequest,
) -> Result<Option<flm_tokenizer::PromptPlan>, crate::error::RuntimeError> {
    let prompt_has_media = req
        .prompt
        .as_deref()
        .is_some_and(flm_tokenizer::multimodal_plan::text_has_inline_media_marker);
    let messages_have_media = req.messages.iter().any(|msg| {
        msg.content.iter().any(|part| {
            matches!(
                part,
                ContentPart::Text(text)
                    if flm_tokenizer::multimodal_plan::text_has_inline_media_marker(text)
            )
        })
    });
    if !prompt_has_media && !messages_have_media {
        return Ok(None);
    }
    let rendered = super::prepare::render_prompt_once(engine, req)
        .map_err(crate::error::RuntimeError::Engine)?;
    Ok(rendered.multimodal_plan)
}

/// Prefills any inline multimodal [`flm_tokenizer::PromptPlan`] referenced in `messages` into
/// `session` using the unified model-aware inline lowering pipeline (`L209.A`, `P1-3`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if lowering, payload validation, modality validation, or
/// multimodal prefill fails.
pub fn prefill_attached_media_slots_if_any(
    engine: &flm_engine::Engine,
    messages: &[Message],
    session: &mut flm_engine::SessionState,
    logits: &mut [f32],
) -> flm_common::Result<()> {
    let req = crate::types::GenerateRequest {
        messages: messages.to_vec(),
        ..crate::types::GenerateRequest::default()
    };
    let Some(plan) = build_inline_multimodal_plan_for_request(engine, &req)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?
    else {
        return Ok(());
    };
    prefill_multimodal_prompt_plan(engine, &plan, session, logits)
        .map_err(|err| flm_common::Error::Config(err.to_string()))
}

#[cfg(test)]
pub(crate) fn convert_agent_message_to_chat(msg: &Message) -> ChatMessage {
    convert_agent_message_to_chat_with_format(msg, ToolCallFormat::BailingXml)
}

/// Concatenated `ContentPart::Reasoning` text of `msg`, or `None` when it has none.
fn joined_reasoning(msg: &Message) -> Option<String> {
    let mut reasoning: Option<String> = None;
    for part in &msg.content {
        if let ContentPart::Reasoning(r) = part {
            reasoning.get_or_insert_with(String::new).push_str(r);
        }
    }
    reasoning
}

/// Extracts structured [`flm_tokenizer::chat_template::ToolCallSpec`] metadata from
/// `ContentPart::ToolCall` parts so family dialects (such as Gemma 4 and `GigaChat` 4) can map
/// subsequent `ChatRole::Tool` replies back to their tool name by `tool_call_id`.
fn extract_tool_call_specs(
    parts: &[ContentPart],
) -> Option<Vec<flm_tokenizer::chat_template::ToolCallSpec>> {
    let mut calls = Vec::new();
    for part in parts {
        if let ContentPart::ToolCall {
            id,
            name,
            arguments,
        } = part
        {
            let parsed_args = match serde_json::from_str::<serde_json::Value>(arguments) {
                Ok(val) => val,
                Err(err) => {
                    tracing::trace!(
                        error = %err,
                        tool_name = %name,
                        "Non-JSON tool call arguments preserved as string in ToolCallSpec"
                    );
                    serde_json::Value::String(arguments.clone())
                }
            };
            calls.push(
                flm_tokenizer::chat_template::ToolCallSpec::new(name.clone(), parsed_args)
                    .with_id(id.as_str()),
            );
        }
    }
    (!calls.is_empty()).then_some(calls)
}

pub(crate) fn convert_agent_message_to_chat_with_format(
    msg: &Message,
    tool_call_format: ToolCallFormat,
) -> ChatMessage {
    let role = match msg.role {
        Role::System => ChatRole::System,
        Role::User => ChatRole::User,
        Role::Assistant => ChatRole::Assistant,
        Role::Tool => ChatRole::Tool,
    };

    // Track L153.A.3: Render assistant messages verbatim from raw text if present
    if msg.role == Role::Assistant
        && let Some(raw) = &msg.meta.assistant_raw
    {
        // Local decoding streams the think block as text, so the raw output already carries
        // it. Backends that report reasoning separately leave only the answer and tool calls
        // in it; then reasoning the caller kept (templates that preserve it, `L172.C.3`) is
        // rendered beside the raw text.
        let mut chat_msg = ChatMessage::new(ChatRole::Assistant, raw.text.clone());
        let raw_carries_think_block = super::reasoning_governor::THINK_MARKER_PAIRS
            .iter()
            .any(|pair| raw.text.contains(pair.close));
        if !raw_carries_think_block {
            chat_msg.reasoning_content = joined_reasoning(msg);
        }
        chat_msg.tool_calls = extract_tool_call_specs(&msg.content);
        return chat_msg;
    }
    let mut content = String::new();
    let mut reasoning = None;
    let mut answered_tool_call_id: Option<String> = None;
    for part in &msg.content {
        match part {
            ContentPart::Text(text) => content.push_str(text),
            ContentPart::Reasoning(r) => reasoning = Some(r.clone()),
            ContentPart::ToolCall {
                id,
                name,
                arguments,
            } => {
                tracing::trace!(tool_call_id = ?id, tool_name = %name, "Formatting tool call part");
                tool_call_format.format_call_raw_args_into(name, arguments, &mut content);
            }
            ContentPart::ToolResult {
                id,
                output,
                is_error,
            } => {
                tracing::trace!(tool_call_id = ?id, is_error = %is_error, "Formatting tool result part");
                if role == ChatRole::Tool {
                    content.push_str(&format_tool_result_body(id.as_str(), output, *is_error));
                    answered_tool_call_id = Some(id.as_str().to_owned());
                } else {
                    content.push_str(markers::TOOL_RESPONSE_START);
                    content.push_str(&format_tool_result_body(id.as_str(), output, *is_error));
                    content.push_str(markers::TOOL_RESPONSE_END);
                }
            }
        }
    }
    let mut chat_msg = ChatMessage::new(role, content);
    chat_msg.reasoning_content = reasoning;
    chat_msg.tool_calls = if role == ChatRole::Assistant {
        extract_tool_call_specs(&msg.content)
    } else {
        None
    };
    chat_msg.tool_call_id = answered_tool_call_id;
    chat_msg
}

#[cfg(test)]
pub(crate) fn convert_agent_messages_to_chat(messages: &[Message]) -> Vec<ChatMessage> {
    convert_agent_messages_to_chat_with_format(messages, ToolCallFormat::BailingXml)
}

pub(crate) fn convert_agent_messages_to_chat_with_format(
    messages: &[Message],
    tool_call_format: ToolCallFormat,
) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        let has_tool_result = msg
            .content
            .iter()
            .any(|p| matches!(p, ContentPart::ToolResult { .. }));
        if msg.role == Role::Assistant && has_tool_result && msg.meta.assistant_raw.is_none() {
            let mut assistant_content = String::new();
            let mut assistant_reasoning: Option<String> = None;
            for part in &msg.content {
                match part {
                    ContentPart::Text(text) => assistant_content.push_str(text),
                    ContentPart::Reasoning(r) => {
                        if let Some(existing) = &mut assistant_reasoning {
                            existing.push_str(r);
                        } else {
                            assistant_reasoning = Some(r.clone());
                        }
                    }
                    ContentPart::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        tracing::trace!(tool_call_id = ?id, tool_name = %name, "Formatting tool call part");
                        tool_call_format.format_call_raw_args_into(
                            name,
                            arguments,
                            &mut assistant_content,
                        );
                    }
                    ContentPart::ToolResult {
                        id,
                        output,
                        is_error,
                    } => {
                        if !assistant_content.is_empty() || assistant_reasoning.is_some() {
                            let mut chat_msg = ChatMessage::new(
                                ChatRole::Assistant,
                                std::mem::take(&mut assistant_content),
                            );
                            chat_msg.reasoning_content = assistant_reasoning.take();
                            out.push(chat_msg);
                        }
                        out.push(
                            ChatMessage::new(
                                ChatRole::Tool,
                                format_tool_result_body(id.as_str(), output, *is_error),
                            )
                            .with_tool_call_id(id.as_str()),
                        );
                    }
                }
            }
            if !assistant_content.is_empty() || assistant_reasoning.is_some() {
                let mut chat_msg = ChatMessage::new(ChatRole::Assistant, assistant_content);
                chat_msg.reasoning_content = assistant_reasoning;
                out.push(chat_msg);
            }
        } else {
            out.push(convert_agent_message_to_chat_with_format(
                msg,
                tool_call_format,
            ));
        }
    }
    out
}

pub(crate) fn trim_trailing_empty_assistant(messages: &[Message]) -> &[Message] {
    if messages
        .last()
        .is_some_and(|m| m.role == Role::Assistant && m.content.is_empty())
    {
        messages
            .get(..messages.len().saturating_sub(1))
            .unwrap_or(messages)
    } else {
        messages
    }
}

/// Resolve the role of the message containing `divergence_index` from message boundary indices (`L153.F.2`).
#[must_use]
pub fn resolve_divergence_role(
    messages: &[Message],
    boundary_indices: &[usize],
    divergence_index: u32,
) -> Role {
    let messages = trim_trailing_empty_assistant(messages);
    if messages.is_empty() {
        return Role::User;
    }
    let div_idx = divergence_index as usize;
    for (i, msg) in messages.iter().enumerate() {
        if let Some(&boundary) = boundary_indices.get(i) {
            if div_idx < boundary {
                return msg.role;
            }
        } else {
            return msg.role;
        }
    }
    messages.last().map_or(Role::User, |m| m.role)
}

/// Logs how much of the prompt the prefix cache served and, when it served less, the message
/// where reuse stopped. Token counts, message indices and roles only, never prompt text
/// (`L172.C.3`).
pub(crate) fn log_prefix_reuse(
    messages: &[Message],
    boundary_indices: &[usize],
    outcome: &crate::types::ReuseOutcome,
    enable_thinking: Option<bool>,
    reused_tokens: usize,
    prompt_tokens: usize,
) {
    let stop_message = boundary_indices.iter().position(|&end| reused_tokens < end);
    let stop_role = resolve_divergence_role(
        messages,
        boundary_indices,
        super::breakdown::saturate_u32(reused_tokens),
    );
    tracing::info!(
        reused_tokens,
        prompt_tokens,
        outcome = ?outcome,
        stop_message = ?stop_message,
        stop_role = stop_role.as_str(),
        messages = messages.len(),
        enable_thinking = ?enable_thinking,
        "Prefix cache reuse"
    );
}

/// Extract message-boundary token indices from an already-rendered prompt string in a single pass (`L153.A.5`, `L153.F.2`).
#[must_use]
pub fn compute_boundaries_from_rendered<T: flm_tokenizer::Tokenizer + ?Sized>(
    tokenizer: &T,
    template: &ChatTemplate,
    chat_messages: &[ChatMessage],
    rendered_text: &str,
    total_prompt_len: usize,
) -> Vec<usize> {
    if chat_messages.len() <= 1 {
        return Vec::new();
    }

    let end_marker = if template.llama3_headers {
        markers::LLAMA3_EOT_ID
    } else {
        match template.style {
            flm_tokenizer::chat_template::ChatTemplateStyle::ChatMl
            | flm_tokenizer::chat_template::ChatTemplateStyle::Qwen3Coder => "<|im_end|>\n",
            flm_tokenizer::chat_template::ChatTemplateStyle::Phi4
            | flm_tokenizer::chat_template::ChatTemplateStyle::Kimi => "<|im_end|>",
            flm_tokenizer::chat_template::ChatTemplateStyle::GigaChat4 => {
                flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_MESSAGE_SEP
            }
            flm_tokenizer::chat_template::ChatTemplateStyle::Inkling2 => {
                flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE
            }
            flm_tokenizer::chat_template::ChatTemplateStyle::Granite => {
                flm_tokenizer::chat_template::dialects::granite::GRANITE_TURN_CLOSE_NL
            }
            flm_tokenizer::chat_template::ChatTemplateStyle::Gemma2 => "<end_of_turn>\n",
            flm_tokenizer::chat_template::ChatTemplateStyle::Glm4 => "<|user|>\n",
            flm_tokenizer::chat_template::ChatTemplateStyle::Phi3
            | flm_tokenizer::chat_template::ChatTemplateStyle::Harmony => "<|end|>\n",
            flm_tokenizer::chat_template::ChatTemplateStyle::DeepSeek3 => "<｜end▁of▁sentence｜>",
            flm_tokenizer::chat_template::ChatTemplateStyle::Ministral => "</s>",
            flm_tokenizer::chat_template::ChatTemplateStyle::Gemma4 => markers::GEMMA4_TURN_CLOSE,
            flm_tokenizer::chat_template::ChatTemplateStyle::Bailing => markers::ROLE_BLOCK_END,
        }
    };

    let prefix_count = chat_messages.len() - 1;
    let mut search_pos = 0usize;
    if !template.llama3_headers
        && template.style == flm_tokenizer::chat_template::ChatTemplateStyle::GigaChat4
    {
        let sys_start = flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_SYSTEM_START;
        let fn_desc_start =
            flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_FUNCTION_DESCRIPTIONS_START;
        let first_is_system = chat_messages
            .first()
            .is_some_and(|m| m.role == ChatRole::System);
        if !first_is_system && let Some(sys_rel) = rendered_text.find(sys_start) {
            let after_sys_header = sys_rel + sys_start.len();
            if rendered_text
                .get(after_sys_header..)
                .is_some_and(|rem| rem.starts_with(end_marker))
            {
                search_pos = after_sys_header + end_marker.len();
            }
        }
        if !first_is_system
            && let Some(rem) = rendered_text.get(search_pos..)
            && rem.starts_with(fn_desc_start)
            && let Some(fn_end) = rem.find(end_marker)
        {
            search_pos = search_pos + fn_end + end_marker.len();
        }
    }
    let mut slice_ends = Vec::with_capacity(prefix_count);
    while slice_ends.len() < prefix_count {
        if let Some(rel_idx) = rendered_text
            .get(search_pos..)
            .and_then(|rem| rem.find(end_marker))
        {
            let end_pos = search_pos + rel_idx + end_marker.len();
            slice_ends.push(end_pos);
            search_pos = end_pos;
        } else {
            break;
        }
    }

    let mut boundaries = Vec::with_capacity(slice_ends.len());
    let mut scratch = flm_tokenizer::EncodeScratch::new();
    let mut cumulative_tokens = Vec::with_capacity(total_prompt_len);
    let mut prev_pos = 0usize;

    for end_pos in slice_ends {
        if let Some(delta) = rendered_text.get(prev_pos..end_pos) {
            let is_first_slice = prev_pos == 0;
            prev_pos = end_pos;
            let encode_opts = if is_first_slice {
                flm_tokenizer::EncodeOptions::DEFAULT
            } else {
                flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION
            };
            match tokenizer.encode_into(delta, encode_opts, &mut scratch, &mut cumulative_tokens) {
                Ok(()) => {
                    let len = cumulative_tokens.len();
                    if len > 0 && len < total_prompt_len && !boundaries.contains(&len) {
                        boundaries.push(len);
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "Failed to encode message boundary slice");
                }
            }
        }
    }
    boundaries.sort_unstable();
    boundaries
}

/// Compute message-boundary token indices in a single $O(M)$ tokenization pass (`L83.B.3`, `L153.F.2`).
///
/// Uses single-pass delimiter scanning and [`flm_tokenizer::Tokenizer::encode_into`]
/// (`BpeTokenizer::encode_into_sink`).
/// Returns `(boundary_token_indices, full_encode_passes)` where `full_encode_passes == 1`.
#[must_use]
pub fn compute_message_boundary_indices_single_pass<T: flm_tokenizer::Tokenizer + ?Sized>(
    tokenizer: &T,
    model_type: &str,
    messages: &[Message],
    tools: &[flm_agent::ToolSpec],
    total_prompt_len: usize,
    enable_thinking: bool,
) -> (Vec<usize>, usize) {
    let messages = trim_trailing_empty_assistant(messages);
    if messages.len() <= 1 {
        return (Vec::new(), 0);
    }
    let Ok(base_tpl) = ChatTemplate::resolve(
        &flm_tokenizer::CheckpointTemplateSource::from_model_type(model_type),
    ) else {
        return (Vec::new(), 0);
    };
    let chat_messages =
        convert_agent_messages_to_chat_with_format(messages, base_tpl.tool_call_format);
    if chat_messages.len() <= 1 {
        return (Vec::new(), 0);
    }
    let thinking = if enable_thinking {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };
    let template = base_tpl
        .with_thinking(thinking)
        .with_tools(flm_agent::to_tokenizer_tool_specs(tools));

    let Ok(full_rendered) = super::prepare::render_chat_template(&template, &chat_messages, false)
    else {
        return (Vec::new(), 0);
    };

    let boundaries = compute_boundaries_from_rendered(
        tokenizer,
        &template,
        &chat_messages,
        &full_rendered,
        total_prompt_len,
    );
    (boundaries, 1)
}

#[cfg(test)]
mod tool_call_id_tests {
    use flm_agent::{MessageMeta, types::ToolCallId};

    use super::*;

    const CALL_ID_SYNC: &str = "call_sync_1";
    const CALL_ID_ASYNC: &str = "call_async_7";
    const TOOL_NAME: &str = "file_read";
    const TOOL_ARGS: &str = r#"{"path":"src/lib.rs"}"#;
    const TOOL_OUTPUT: &str = "ok";

    fn tool_result_msg(id: &str) -> Message {
        Message {
            id: flm_agent::types::MessageId::new(format!("tool_{id}")),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: ToolCallId::new(id),
                output: TOOL_OUTPUT.to_owned(),
                is_error: false,
            }],
            meta: MessageMeta::default(),
        }
    }

    #[test]
    fn tool_messages_carry_tool_call_id_for_sync_and_async_results() {
        let sync = convert_agent_message_to_chat(&tool_result_msg(CALL_ID_SYNC));
        assert_eq!(sync.role, ChatRole::Tool);
        assert_eq!(sync.tool_call_id.as_deref(), Some(CALL_ID_SYNC));

        // Async completions arrive later as standalone tool messages with the original id.
        let async_done = convert_agent_message_to_chat(&tool_result_msg(CALL_ID_ASYNC));
        assert_eq!(async_done.tool_call_id.as_deref(), Some(CALL_ID_ASYNC));
    }

    #[test]
    fn split_assistant_tool_results_carry_tool_call_id() {
        let mixed = Message {
            id: flm_agent::types::MessageId::new("asst_mixed"),
            role: Role::Assistant,
            content: vec![
                ContentPart::ToolCall {
                    id: ToolCallId::new(CALL_ID_SYNC),
                    name: TOOL_NAME.to_owned(),
                    arguments: TOOL_ARGS.to_owned(),
                },
                ContentPart::ToolResult {
                    id: ToolCallId::new(CALL_ID_SYNC),
                    output: TOOL_OUTPUT.to_owned(),
                    is_error: false,
                },
            ],
            meta: MessageMeta::default(),
        };
        let out = convert_agent_messages_to_chat(std::slice::from_ref(&mixed));
        let tool = out
            .iter()
            .find(|m| m.role == ChatRole::Tool)
            .expect("tool message split out");
        assert_eq!(tool.tool_call_id.as_deref(), Some(CALL_ID_SYNC));
    }
}

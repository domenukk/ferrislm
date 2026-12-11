//! Request parsing, chat templating, and token budgeting for chat completions.
//!
//! Enforces `docs/design/serve.md` §16.5, §16.6, and §16.7: clamping token caps, injecting tool specifications,
//! validating strict structured JSON output constraints, and rendering chat templates.

#![forbid(unsafe_code)]

use std::{
    sync::atomic::Ordering,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use flm_common::GenerationConfig;
use flm_tokenizer::chat_template::{ChatMessage, ChatRole, ChatTemplate, ThinkingOption, ToolSpec};
use serde::Serialize;

use crate::{
    api::dto::{
        ChatCompletionMessageToolCall, ChatCompletionRequest, IncomingChatMessage, ResponseFormat,
        SamplingMode, StreamMode, ToolChoice, ToolParsingPolicy,
    },
    backend::InferenceBackend,
    config::{DEFAULT_TEMPERATURE, ServeConfig},
    error::ApiError,
    names,
    state::REQUEST_COUNTER,
};

/// Prepared chat request metadata and configuration for generation.
#[derive(Debug, Clone)]
pub struct PreparedChat {
    /// Rendered prompt string.
    pub prompt: String,
    /// Encoded token count of prompt.
    pub prompt_tokens_count: usize,
    /// Maximum new tokens allowed to generate.
    pub max_tokens: usize,
    /// Unique completion identifier.
    pub completion_id: String,
    /// Unix timestamp in seconds of generation start.
    pub now: u64,
    /// Target model identifier name.
    pub chosen_model: String,
    /// Active streaming mode.
    pub stream_mode: StreamMode,
    /// Resolved generation configuration parameters.
    pub cfg: GenerationConfig,
    /// Optional random seed.
    pub seed: Option<u64>,
    /// Active sampling strategy mode.
    pub sampling_mode: SamplingMode,
    /// Active tool parsing policy.
    pub tool_policy: ToolParsingPolicy,
    /// Tool specifications supplied on the request for schema-aware streaming tool parsing.
    pub tool_specs: Vec<ToolSpec>,
    /// Requested structured response format.
    pub response_format: Option<ResponseFormat>,
    /// Optional session identifier for KV/recurrent state reuse (x-flm-session, `docs/design/serve.md` §16.4, §16.4.7).
    pub session_id: Option<String>,
    /// Optional authenticated [`crate::auth_keys::NamedApiKey`] for per-token quota tracking.
    pub authenticated_key: Option<crate::auth_keys::NamedApiKey>,
    /// Optional resolved tenant identifier (`TenantScope`) bound to this chat turn (`FLM-SERVE-1`, `L76.F.6`).
    pub tenant_scope: Option<String>,
    /// Number of prompt tokens served from `RadixKvCache` / engine prefix cache (`FLM-SERVE-1`, `L76.F.6`).
    pub cached_prefix_tokens: Option<usize>,
    /// Whether visual thinking/reasoning `<think>` blocks are enabled for this request (`SEC-05`).
    pub thinking: ThinkingOption,
    /// Optional token budget limit for reasoning/thinking channels (`L140.C.3`).
    pub reasoning_budget: Option<usize>,
    /// Lowered multimodal execution [`flm_tokenizer::PromptPlan`] (`L93.C.1`).
    pub prompt_plan: flm_tokenizer::PromptPlan,
    /// Stop sequences configured on the request (`L102.E.1`).
    pub stop_sequences: Vec<String>,
    /// End-user identifier from the request (`L102.E.1`).
    pub user: Option<String>,
    /// Canonical engine [`flm_common::sampling::SamplingParams`] resolved for this request (`L140.C.4`).
    pub sampling_params: flm_common::sampling::SamplingParams,
    /// Optional schema/grammar constraint for structured generation (`L143.C.1`).
    pub schema_constraint: Option<flm_engine::SchemaConstraint>,
    /// Whether to include `timings` on every streamed chunk (`L145.B.1`).
    pub timings_per_token: bool,
    /// Optional per-request `LoRA` adapter overrides (`L145.D.2`).
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
    /// RAII prefill admission slot permit held across prefill until the first token is emitted.
    pub prefill_slot_permit: Option<crate::backend::PrefillTurnSlotPermit>,
    /// Requested output modalities (`Text`, `Audio`, `Image`, `L207.D`).
    pub output_modalities: Vec<crate::api::dto::OutputModality>,
    /// Optional audio output configuration (`voice`, `format`) when `Audio` output is requested.
    pub audio_output: Option<crate::api::dto::ChatAudioOutputConfig>,
    /// Optional resolved backend selected for this request on multi-model servers (`L208.B`).
    pub resolved_backend: Option<std::sync::Arc<dyn InferenceBackend>>,
}

#[derive(Debug, Serialize)]
struct ToolCallInvocationPayload<'a> {
    #[serde(skip_serializing_if = "str::is_empty")]
    id: &'a str,
    name: &'a str,
    arguments: &'a serde_json::Value,
}

fn append_tool_call_xml(call: &ChatCompletionMessageToolCall, body: &mut String) {
    let args_val = match serde_json::from_str::<serde_json::Value>(&call.function.arguments) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!("Failed to parse tool call arguments as JSON: {err}");
            serde_json::Value::String(call.function.arguments.clone())
        }
    };
    let call_json = ToolCallInvocationPayload {
        id: call.id.trim(),
        name: &call.function.name,
        arguments: &args_val,
    };
    let payload = match serde_json::to_string(&call_json) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!("Failed to serialize tool call JSON: {err}");
            "{}".to_owned()
        }
    };
    body.push_str(flm_tokenizer::chat_template::markers::TOOL_CALL_START);
    body.push_str(&payload);
    body.push_str(flm_tokenizer::chat_template::markers::TOOL_CALL_END);
}

/// Prefix for base64-encoded Data URLs.
const DATA_URL_PREFIX: &str = "data:";
/// Comma delimiter separating MIME header and base64 payload.
const COMMA_CHAR: char = ',';

/// Validate and parse a media reference from an incoming URL, base64 data URI, raw base64 string, or hex digest.
///
/// # Errors
/// Returns [`ApiError`] if the URL or decoded payload bytes are empty or malformed.
pub fn try_parse_media_url(url_or_data: &str) -> Result<flm_tokenizer::MediaRef, ApiError> {
    use base64::prelude::*;
    let trimmed = url_or_data.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(
            "Media URL or decoded payload bytes cannot be empty",
        ));
    }

    match flm_tokenizer::MediaRef::from_hex(trimmed) {
        Ok(media) => return Ok(media),
        Err(err) => {
            tracing::trace!(error = %err, "media input is not a hex digest; trying data URI/base64");
        }
    }

    if trimmed
        .get(..DATA_URL_PREFIX.len())
        .is_some_and(|pfx| pfx.eq_ignore_ascii_case(DATA_URL_PREFIX))
    {
        let Some(idx) = trimmed.find(COMMA_CHAR) else {
            return Err(ApiError::bad_request(
                "Invalid data URI: missing comma payload separator",
            ));
        };
        let header = trimmed.get(..idx).unwrap_or("");
        let payload_raw = trimmed.get(idx.saturating_add(1)..).unwrap_or("").trim();
        if payload_raw.is_empty() {
            return Err(ApiError::bad_request(
                "Invalid data URI: encoded media payload cannot be empty",
            ));
        }
        if header.to_ascii_lowercase().contains(";base64") {
            let bytes = BASE64_STANDARD
                .decode(payload_raw)
                .or_else(|err| {
                    tracing::trace!(error = %err, "padded base64 decode failed; trying unpadded");
                    BASE64_STANDARD_NO_PAD.decode(payload_raw)
                })
                .map_err(|e| {
                    ApiError::bad_request(format!("Invalid base64 payload in data URI: {e}"))
                })?;
            return flm_tokenizer::MediaRef::from_validated_bytes(&bytes)
                .map_err(|e| ApiError::bad_request(e.to_string()));
        }
        return flm_tokenizer::MediaRef::from_validated_bytes(payload_raw.as_bytes())
            .map_err(|e| ApiError::bad_request(e.to_string()));
    }

    match BASE64_STANDARD.decode(trimmed) {
        Ok(bytes) if !bytes.is_empty() => {
            return flm_tokenizer::MediaRef::from_validated_bytes(&bytes)
                .map_err(|e| ApiError::bad_request(e.to_string()));
        }
        Ok(_) => {}
        Err(err) => {
            tracing::trace!(error = %err, "media input is not standard base64; treating as raw bytes");
        }
    }

    flm_tokenizer::MediaRef::from_validated_bytes(trimmed.as_bytes())
        .map_err(|e| ApiError::bad_request(e.to_string()))
}

/// Parse a media reference from an incoming URL, base64 data URI, raw base64 string, or hex digest.
#[must_use]
pub fn parse_media_url(url_or_data: &str) -> flm_tokenizer::MediaRef {
    match try_parse_media_url(url_or_data) {
        Ok(media) => media,
        Err(err) => {
            tracing::debug!(error = %err, "falling back to raw byte MediaRef for media URL");
            flm_tokenizer::MediaRef::from_bytes(url_or_data.trim().as_bytes())
        }
    }
}

fn escape_xml_attr(input: &str) -> String {
    let mut escaped = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&apos;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            other => escaped.push(other),
        }
    }
    escaped
}

/// Decode an `OpenAI` `file` content part into a structured `<file name="...">...</file>` block (`L93.C.1`).
///
/// # Errors
/// Returns [`ApiError`] if both `file_data` and `file_id` are missing or empty.
pub fn decode_file_part_text(
    file: &crate::api::dto::FileContentPayload,
) -> Result<String, ApiError> {
    use base64::prelude::*;
    let raw_name = file
        .filename
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("attachment.txt");
    let escaped_name = escape_xml_attr(raw_name);

    if let Some(raw_data) = file.file_data.as_deref().map(str::trim)
        && !raw_data.is_empty()
    {
        let body = if raw_data.starts_with(DATA_URL_PREFIX) {
            let Some(idx) = raw_data.find(COMMA_CHAR) else {
                return Err(ApiError::bad_request(
                    "Invalid file_data URI: missing comma payload separator",
                ));
            };
            let header = raw_data.get(..idx).unwrap_or("");
            let payload_raw = raw_data.get(idx.saturating_add(1)..).unwrap_or("").trim();
            if header.contains(";base64") {
                let bytes = BASE64_STANDARD
                    .decode(payload_raw)
                    .or_else(|err| {
                        tracing::trace!(error = %err, "padded base64 decode failed in file_data; trying unpadded");
                        BASE64_STANDARD_NO_PAD.decode(payload_raw)
                    })
                    .map_err(|e| {
                        ApiError::bad_request(format!("Invalid base64 in file_data: {e}"))
                    })?;
                String::from_utf8_lossy(&bytes).into_owned()
            } else {
                payload_raw.to_owned()
            }
        } else {
            match BASE64_STANDARD.decode(raw_data) {
                Ok(bytes) if !bytes.is_empty() => match String::from_utf8(bytes) {
                    Ok(decoded_utf8) => decoded_utf8,
                    Err(_non_utf8) => raw_data.to_owned(),
                },
                _ => raw_data.to_owned(),
            }
        };
        return Ok(format!("<file name=\"{escaped_name}\">\n{body}\n</file>"));
    }

    if let Some(fid) = file.file_id.as_deref().map(str::trim)
        && !fid.is_empty()
    {
        let escaped_fid = escape_xml_attr(fid);
        return Ok(format!(
            "<file name=\"{escaped_name}\" id=\"{escaped_fid}\" />"
        ));
    }

    Err(ApiError::bad_request(
        "File content part must provide non-empty file_data or file_id",
    ))
}

fn parse_incoming_roles_inner(
    messages: &[IncomingChatMessage],
    strict_media: bool,
) -> Result<Vec<ChatMessage>, ApiError> {
    let mut chat_messages = Vec::with_capacity(messages.len());
    for m in messages {
        let role = match m.role {
            crate::api::dto::Role::System => ChatRole::System,
            crate::api::dto::Role::User => ChatRole::User,
            crate::api::dto::Role::Assistant => ChatRole::Assistant,
            crate::api::dto::Role::Tool => ChatRole::Tool,
        };

        let mut parts = Vec::new();

        if let Some(ref content) = m.content {
            match content {
                crate::api::dto::IncomingMessageContent::Text(text) => {
                    if !text.is_empty() {
                        parts.push(flm_tokenizer::ContentPart::Text(text.clone()));
                    }
                }
                crate::api::dto::IncomingMessageContent::Parts(incoming_parts) => {
                    for part in incoming_parts {
                        match part {
                            crate::api::dto::IncomingContentPart::Text { text } => {
                                if !text.is_empty() {
                                    parts.push(flm_tokenizer::ContentPart::Text(text.clone()));
                                }
                            }
                            crate::api::dto::IncomingContentPart::Refusal { refusal } => {
                                if !refusal.is_empty() {
                                    parts.push(flm_tokenizer::ContentPart::Text(refusal.clone()));
                                }
                            }
                            crate::api::dto::IncomingContentPart::ImageUrl { image_url } => {
                                let media = if strict_media {
                                    try_parse_media_url(&image_url.url)?
                                } else {
                                    parse_media_url(&image_url.url)
                                };
                                parts.push(flm_tokenizer::ContentPart::Image(media));
                            }
                            crate::api::dto::IncomingContentPart::AudioUrl { audio_url } => {
                                let media = if strict_media {
                                    try_parse_media_url(&audio_url.url)?
                                } else {
                                    parse_media_url(&audio_url.url)
                                };
                                parts.push(flm_tokenizer::ContentPart::Audio(media));
                            }
                            crate::api::dto::IncomingContentPart::InputAudio { input_audio } => {
                                let media = if strict_media {
                                    try_parse_media_url(&input_audio.data)?
                                } else {
                                    parse_media_url(&input_audio.data)
                                };
                                parts.push(flm_tokenizer::ContentPart::Audio(media));
                            }
                            crate::api::dto::IncomingContentPart::VideoUrl { video_url } => {
                                let media = if strict_media {
                                    try_parse_media_url(&video_url.url)?
                                } else {
                                    parse_media_url(&video_url.url)
                                };
                                parts.push(flm_tokenizer::ContentPart::Video(media));
                            }
                            crate::api::dto::IncomingContentPart::File { file } => {
                                match decode_file_part_text(file) {
                                    Ok(formatted) => {
                                        parts.push(flm_tokenizer::ContentPart::Text(formatted));
                                    }
                                    Err(err) if strict_media => return Err(err),
                                    Err(err) => {
                                        tracing::debug!(error = %err, "skipping malformed file content part");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some(ref images) = m.images {
            for img in images {
                let media = parse_media_url(img);
                parts.push(flm_tokenizer::ContentPart::Image(media));
            }
        }

        if role == ChatRole::Tool {
            let call_id = m.tool_call_id.as_deref().map_or("", str::trim);
            let tool_name = m.name.as_deref().map_or("", str::trim);
            if !call_id.is_empty() || !tool_name.is_empty() {
                let header = match (!call_id.is_empty(), !tool_name.is_empty()) {
                    (true, true) => format!("[tool_call_id: {call_id}, name: {tool_name}]"),
                    (true, false) => format!("[tool_call_id: {call_id}]"),
                    (false, true) => format!("[name: {tool_name}]"),
                    (false, false) => String::new(),
                };
                if !header.is_empty() {
                    if let Some(first_text) = parts.iter_mut().find_map(|p| match p {
                        flm_tokenizer::ContentPart::Text(s) => Some(s),
                        flm_tokenizer::ContentPart::Image(_)
                        | flm_tokenizer::ContentPart::Video(_)
                        | flm_tokenizer::ContentPart::Audio(_) => None,
                    }) {
                        if !call_id.is_empty() && !first_text.contains(call_id) {
                            *first_text = format!("{header}\n{first_text}");
                        }
                    } else {
                        parts.insert(0, flm_tokenizer::ContentPart::Text(header));
                    }
                }
            }
        }

        let mut parsed_tool_calls: Option<Vec<flm_tokenizer::chat_template::ToolCallSpec>> = None;
        if let Some(tool_calls) = &m.tool_calls {
            let mut tool_xml = String::new();
            let mut structured_calls = Vec::with_capacity(tool_calls.len());
            for call in tool_calls {
                append_tool_call_xml(call, &mut tool_xml);
                let args_val =
                    match serde_json::from_str::<serde_json::Value>(&call.function.arguments) {
                        Ok(val) => val,
                        Err(err) => {
                            tracing::debug!(
                                error = %err,
                                tool = %call.function.name,
                                "Tool call arguments not valid JSON; keeping raw string"
                            );
                            serde_json::Value::String(call.function.arguments.clone())
                        }
                    };
                let mut spec =
                    flm_tokenizer::chat_template::ToolCallSpec::new(&call.function.name, args_val);
                let trimmed_id = call.id.trim();
                if !trimmed_id.is_empty() {
                    spec = spec.with_id(trimmed_id);
                }
                structured_calls.push(spec);
            }
            if !tool_xml.is_empty() {
                parts.push(flm_tokenizer::ContentPart::Text(tool_xml));
            }
            if !structured_calls.is_empty() {
                parsed_tool_calls = Some(structured_calls);
            }
        }

        let mut chat_msg = ChatMessage::new(role, parts);
        if let Some(r) = &m.reasoning_content {
            chat_msg.reasoning_content = Some(r.clone());
        }
        if let Some(calls) = parsed_tool_calls {
            chat_msg.tool_calls = Some(calls);
        }
        if let Some(ref call_id) = m.tool_call_id {
            let trimmed_id = call_id.trim();
            if !trimmed_id.is_empty() {
                chat_msg.tool_call_id = Some(trimmed_id.to_owned());
            }
        }
        chat_messages.push(chat_msg);
    }
    Ok(chat_messages)
}

/// Validate and convert incoming wire messages into tokenizer chat messages in a single pass.
///
/// # Errors
/// Returns [`ApiError`] if any multimodal media URL or file payload is empty or invalid base64.
pub fn try_parse_incoming_roles(
    messages: &[IncomingChatMessage],
) -> Result<Vec<ChatMessage>, ApiError> {
    parse_incoming_roles_inner(messages, true)
}

/// Convert incoming wire messages into tokenizer chat messages with role mapping and multimodal part decoding.
#[must_use]
pub fn parse_incoming_roles(messages: &[IncomingChatMessage]) -> Vec<ChatMessage> {
    match parse_incoming_roles_inner(messages, false) {
        Ok(msgs) => msgs,
        Err(err) => {
            tracing::debug!(error = %err, "unexpected error in non-strict parse_incoming_roles");
            Vec::new()
        }
    }
}

pub(crate) fn convert_tools_to_specs(request: &ChatCompletionRequest) -> (Vec<ToolSpec>, bool) {
    if request
        .tool_choice
        .as_ref()
        .is_some_and(ToolChoice::is_none)
    {
        return (Vec::new(), false);
    }
    match &request.tools {
        Some(tools) if !tools.is_empty() => {
            let specs = tools
                .iter()
                .map(|t| {
                    let params = t
                        .function
                        .parameters
                        .clone()
                        .unwrap_or_else(ToolSpec::empty_parameters);
                    let desc = t.function.description.as_deref().unwrap_or("");
                    ToolSpec::new(&t.function.name, desc, params)
                })
                .collect();
            (specs, true)
        }
        _ => (Vec::new(), false),
    }
}

fn validate_chat_request(
    req: &ChatCompletionRequest,
    backend: &dyn InferenceBackend,
    config: &ServeConfig,
) -> Result<(), ApiError> {
    crate::routes::chat::validate_unsupported_chat_fields(req)?;
    crate::api::completion_validate::validate_chat_template_caps_and_kwargs(req, backend)?;
    let reasoning_budget = req.effective_reasoning_budget();
    crate::api::reasoning_budget::validate_thinking_channel_if_budget_requested(
        reasoning_budget,
        backend,
    )?;
    if req.messages.is_empty() {
        return Err(ApiError::bad_request(names::MSG_EMPTY_MESSAGES));
    }
    if req.messages.len() > config.max_chat_messages {
        return Err(ApiError::bad_request(names::MSG_TOO_MANY_MESSAGES));
    }
    if matches!(&req.response_format, Some(ResponseFormat::JsonSchema { json_schema }) if json_schema.strict == Some(true))
        && !backend.has_constrained_decoding()
    {
        return Err(ApiError::bad_request(
            names::ERR_MSG_STRICT_JSON_SCHEMA_UNSUPPORTED,
        ));
    }
    if req.grammar.is_some() {
        if req.json_schema.is_some() {
            return Err(ApiError::invalid_parameter(
                "grammar",
                "cannot specify both grammar and json_schema",
            ));
        }
        if req.response_format.as_ref().is_some_and(|f| {
            matches!(
                f,
                ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. }
            )
        }) {
            return Err(ApiError::invalid_parameter(
                "grammar",
                "cannot specify both grammar and response_format: json_object/json_schema",
            ));
        }
    }
    Ok(())
}

fn template_error(e: impl std::fmt::Display) -> ApiError {
    ApiError::internal(
        format!("Chat template rendering failed: {e}"),
        names::ERROR_TYPE_TEMPLATE,
    )
}

fn tokenizer_error(e: impl std::fmt::Display) -> ApiError {
    ApiError::internal(
        format!("Prompt tokenization failed: {e}"),
        names::ERROR_TYPE_TOKENIZER,
    )
}

/// Build the [`ChatTemplate`] for `backend`'s declared style and `thinking` mode (`L84.E.1`).
///
/// # Errors
/// Returns [`ApiError::NotImplemented`] with [`names::ERR_MSG_CHAT_TEMPLATE_STYLE_UNDECLARED`]
/// when the backend cannot name its model's chat template style; the server never
/// substitutes a default style.
pub fn chat_template_for(
    backend: &dyn InferenceBackend,
    thinking: ThinkingOption,
) -> Result<ChatTemplate, ApiError> {
    match backend.chat_template_style() {
        Ok(style) => Ok(ChatTemplate::new()
            .with_style(style)
            .with_thinking(thinking)),
        Err(err) => {
            tracing::warn!(model = backend.model_name(), error = %err, "chat template style undeclared");
            Err(ApiError::not_implemented(
                names::ERR_MSG_CHAT_TEMPLATE_STYLE_UNDECLARED,
            ))
        }
    }
}

pub(crate) fn render_chat_prompt(
    request: &ChatCompletionRequest,
    backend: &dyn InferenceBackend,
    msgs: &[ChatMessage],
    specs: &[ToolSpec],
    tool_enabled: bool,
) -> Result<String, ApiError> {
    let thinking = match request.effective_enable_thinking() {
        Some(true) => ThinkingOption::On,
        _ => ThinkingOption::Off,
    };
    let mut tpl = chat_template_for(backend, thinking)?;
    if tpl.style == flm_tokenizer::ChatTemplateStyle::Harmony {
        tpl = tpl.with_reasoning_effort(request.effective_harmony_reasoning_effort());
    }
    let res = if let Some(ref kwargs) = request.chat_template_kwargs {
        if !kwargs.is_empty() {
            let style = tpl.style;
            let md_res = flm_tokenizer::chat_template::MdTmplChatTemplate::default_for_style(style);
            match md_res {
                Ok(md) => {
                    let tool_slice = if tool_enabled { specs } else { &[] };
                    if style == flm_tokenizer::ChatTemplateStyle::Harmony {
                        let mut merged_kwargs = kwargs.clone();
                        merged_kwargs
                            .entry("reasoning_effort".to_owned())
                            .or_insert_with(|| {
                                serde_json::Value::String(
                                    request
                                        .effective_harmony_reasoning_effort()
                                        .as_str()
                                        .to_owned(),
                                )
                            });
                        md.render_with_options_and_kwargs(
                            msgs,
                            tool_slice,
                            thinking,
                            true,
                            &merged_kwargs,
                        )
                    } else {
                        md.render_with_options_and_kwargs(msgs, tool_slice, thinking, true, kwargs)
                    }
                }
                Err(e) => Err(e),
            }
        } else if tool_enabled && !specs.is_empty() {
            tpl.render_with_tools(msgs, specs, true)
        } else {
            tpl.render(msgs, true)
        }
    } else if tool_enabled && !specs.is_empty() {
        tpl.render_with_tools(msgs, specs, true)
    } else {
        tpl.render(msgs, true)
    };
    let mut prompt = res.map_err(template_error)?;
    match &request.response_format {
        Some(ResponseFormat::JsonObject) => {
            prompt.push_str(names::INSTRUCTION_JSON_OBJECT_OUTPUT);
        }
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            prompt.push_str(names::INSTRUCTION_JSON_OBJECT_OUTPUT);
            if let Some(schema_val) = &json_schema.schema {
                prompt.push_str("\nSchema (");
                prompt.push_str(&json_schema.name);
                prompt.push_str("): ");
                prompt.push_str(&schema_val.to_string());
            }
        }
        Some(ResponseFormat::Text) | None => {}
    }
    Ok(prompt)
}

fn resolve_sampling_config(
    request: &ChatCompletionRequest,
    backend: &dyn InferenceBackend,
    max_tokens: usize,
) -> (GenerationConfig, SamplingMode) {
    let temp = request.temperature.unwrap_or(DEFAULT_TEMPERATURE);
    let mode = if request.greedy.unwrap_or(false) || temp <= 0.0 {
        SamplingMode::Greedy
    } else {
        SamplingMode::Stochastic
    };
    let mut cfg = backend.default_gen_config();
    cfg.temperature = f64::from(temp);
    if let Some(p) = request.top_p {
        cfg.top_p = f64::from(p);
    }
    if let Some(k) = request.top_k {
        cfg.top_k = k;
    }
    cfg.max_new_tokens = Some(max_tokens);
    (cfg, mode)
}

fn build_completion_metadata() -> (String, u64) {
    let counter = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed) % 0x10000;
    let duration = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!("Clock skew before UNIX epoch: {e}");
            Duration::ZERO
        }
    };
    let completion_id = format!(
        "{}{:x}{:04x}",
        names::PREFIX_CHAT_COMPLETION_ID,
        duration.as_millis(),
        counter
    );
    (completion_id, duration.as_secs())
}

fn resolve_tool_policy(req: &ChatCompletionRequest, tool_enabled: bool) -> ToolParsingPolicy {
    if !tool_enabled {
        ToolParsingPolicy::Disabled
    } else if req.parallel_tool_calls.unwrap_or(true) {
        ToolParsingPolicy::Parallel
    } else {
        ToolParsingPolicy::Single
    }
}

fn try_decode_inline_image_bytes(url_or_data: &str) -> Option<Vec<u8>> {
    use base64::prelude::*;
    let trimmed = url_or_data.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Never misinterpret a 64-char hex content digest (`StoreRef`) as raw base64 (`P1-1`).
    match flm_tokenizer::MediaRef::from_hex(trimmed) {
        Ok(_digest) => return None,
        Err(err) => {
            tracing::trace!(error = %err, "media string is not a hex digest; checking data URI/base64");
        }
    }
    if trimmed.starts_with(DATA_URL_PREFIX) {
        let idx = trimmed.find(COMMA_CHAR)?;
        let header = trimmed.get(..idx)?;
        let payload_raw = trimmed.get(idx.saturating_add(1)..)?.trim();
        if payload_raw.is_empty() || !header.contains(";base64") {
            return None;
        }
        let compact: Vec<u8> = payload_raw
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        return match BASE64_STANDARD
            .decode(&compact)
            .or_else(|_err| BASE64_STANDARD_NO_PAD.decode(&compact))
        {
            Ok(bytes) if !bytes.is_empty() => Some(bytes),
            Ok(_) => None,
            Err(err) => {
                tracing::debug!(error = %err, "failed decoding inline base64 data URI media");
                None
            }
        };
    }
    if trimmed.len() >= 16
        && !trimmed.starts_with("http://")
        && !trimmed.starts_with("https://")
        && !trimmed.starts_with("file://")
    {
        let compact: Vec<u8> = trimmed
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        return match BASE64_STANDARD
            .decode(&compact)
            .or_else(|_err| BASE64_STANDARD_NO_PAD.decode(&compact))
        {
            Ok(bytes) if !bytes.is_empty() => Some(bytes),
            Ok(_) => None,
            Err(err) => {
                tracing::trace!(error = %err, "media payload is not raw base64");
                None
            }
        };
    }
    None
}

struct InlineMediaBytes {
    images: Vec<Option<Vec<u8>>>,
    audios: Vec<Option<Vec<u8>>>,
    videos: Vec<Option<Vec<u8>>>,
}

fn collect_inline_media_bytes(messages: &[IncomingChatMessage]) -> InlineMediaBytes {
    let mut inline_images: Vec<Option<Vec<u8>>> = Vec::new();
    let mut inline_audios: Vec<Option<Vec<u8>>> = Vec::new();
    let mut inline_videos: Vec<Option<Vec<u8>>> = Vec::new();
    for msg in messages {
        if let Some(crate::api::dto::IncomingMessageContent::Parts(parts)) = &msg.content {
            for part in parts {
                match part {
                    crate::api::dto::IncomingContentPart::ImageUrl { image_url } => {
                        inline_images.push(try_decode_inline_image_bytes(&image_url.url));
                    }
                    crate::api::dto::IncomingContentPart::InputAudio { input_audio } => {
                        inline_audios.push(try_decode_inline_image_bytes(&input_audio.data));
                    }
                    crate::api::dto::IncomingContentPart::AudioUrl { audio_url } => {
                        inline_audios.push(try_decode_inline_image_bytes(&audio_url.url));
                    }
                    crate::api::dto::IncomingContentPart::VideoUrl { video_url } => {
                        inline_videos.push(try_decode_inline_image_bytes(&video_url.url));
                    }
                    _ => {}
                }
            }
        }
        if let Some(images) = &msg.images {
            for raw in images {
                inline_images.push(try_decode_inline_image_bytes(raw));
            }
        }
    }
    InlineMediaBytes {
        images: inline_images,
        audios: inline_audios,
        videos: inline_videos,
    }
}

/// Validate request payload, render the chat template, and compute token limits with optional session ID.
///
/// # Errors
/// Returns [`ApiError`] if messages are empty, strict schema is unsupported, or template rendering/encoding fails.
pub fn prepare_chat_request_with_session(
    request: &ChatCompletionRequest,
    backend: &dyn InferenceBackend,
    config: &ServeConfig,
    session_id: Option<String>,
) -> Result<PreparedChat, ApiError> {
    validate_chat_request(request, backend, config)?;
    let chat_messages = try_parse_incoming_roles(&request.messages)?;
    let (tool_specs, tool_enabled) = convert_tools_to_specs(request);
    let prompt = render_chat_prompt(request, backend, &chat_messages, &tool_specs, tool_enabled)?;

    if prompt.len() > config.max_prompt_tokens.saturating_mul(64) {
        return Err(ApiError::bad_request(names::MSG_PROMPT_TOO_LONG));
    }

    let (prompt_plan, prompt_tokens_count) = if chat_messages.iter().any(ChatMessage::has_media) {
        let inline = collect_inline_media_bytes(&request.messages);
        let (sentinel_messages, attachments) =
            crate::api::multimodal_plan::substitute_media_parts_with_sentinels(
                &chat_messages,
                &inline.images,
                &inline.audios,
                &inline.videos,
            );
        let sentinel_prompt = render_chat_prompt(
            request,
            backend,
            &sentinel_messages,
            &tool_specs,
            tool_enabled,
        )?;
        let delimiters = crate::api::multimodal_plan::resolve_delimiters_for_backend(backend);
        let encode_fn = |text: &str, opts: flm_tokenizer::EncodeOptions| {
            backend.encode_with_options(text, opts)
        };
        let plan = crate::api::multimodal_plan::lower_sentinel_rendered_prompt_to_plan(
            &sentinel_prompt,
            &attachments,
            &delimiters,
            &encode_fn,
        )
        .map_err(tokenizer_error)?;
        if plan.ids().len() > config.max_prompt_tokens {
            return Err(ApiError::bad_request(names::MSG_PROMPT_TOO_LONG));
        }
        let total_len = plan.len();
        (plan, total_len)
    } else {
        let prompt_tokens = backend.encode(&prompt, true).map_err(tokenizer_error)?;
        let count = prompt_tokens.len();
        if count > config.max_prompt_tokens {
            return Err(ApiError::bad_request(names::MSG_PROMPT_TOO_LONG));
        }
        let plan =
            crate::api::chat::lower_chat_messages_to_prompt_plan(&chat_messages, prompt_tokens);
        (plan, count)
    };

    let max_tokens = request
        .effective_max_tokens()
        .unwrap_or(config.default_max_tokens)
        .min(config.max_tokens_cap);

    let (mut cfg, sampling_mode) = resolve_sampling_config(request, backend, max_tokens);
    if let Some(rp) = request.repeat_penalty {
        cfg.repetition_penalty = Some(f64::from(rp));
    }
    let mut sampling_params = flm_common::sampling::SamplingOptions::from_generation_config(
        &cfg,
        request.seed,
        sampling_mode.is_greedy(),
    )
    .to_sampling_params();
    if let Some(freq) = request.frequency_penalty {
        sampling_params.frequency_penalty = Some(freq);
    }
    if let Some(pres) = request.presence_penalty {
        sampling_params.presence_penalty = Some(pres);
    }
    crate::api::completion_validate::apply_extended_sampler_fields(
        &mut sampling_params,
        &request.extended_sampler_fields(),
        backend,
    )?;

    let (completion_id, now) = build_completion_metadata();
    let tool_policy = resolve_tool_policy(request, tool_enabled);
    let stream_mode = match (request.stream, request.include_usage()) {
        (Some(true), true) => StreamMode::StreamingWithUsage,
        (Some(true), false) => StreamMode::Streaming,
        _ => StreamMode::NonStreaming,
    };
    let chosen_model = request
        .model
        .as_deref()
        .unwrap_or_else(|| backend.model_name())
        .to_owned();

    let schema_constraint = if let Some(ref grammar_str) = request.grammar {
        let vocab = resolve_vocab_tokens_for_backend(backend);
        let parsed = flm_engine::grammar::GbnfGrammar::parse_gbnf(grammar_str).map_err(|err| {
            ApiError::invalid_parameter("grammar", format!("failed to parse GBNF grammar: {err}"))
        })?;
        let automaton = flm_engine::grammar::GbnfAutomaton::new(parsed, "root").map_err(|err| {
            ApiError::invalid_parameter(
                "grammar",
                format!("failed to initialize GBNF automaton: {err}"),
            )
        })?;
        let mut constraint = flm_engine::SchemaConstraint::with_gbnf_automaton(automaton, vocab);
        if let Some(ref triggers) = request.grammar_triggers
            && !triggers.is_empty()
        {
            let specs: Vec<_> = triggers
                .iter()
                .map(crate::api::dto::GrammarTrigger::to_engine_spec)
                .collect();
            let mut preserved = Vec::new();
            if let Some(tokens) = &request.preserved_tokens {
                preserved.clone_from(tokens);
            }
            constraint = constraint
                .with_lazy_triggers(&specs, &preserved)
                .map_err(|err| ApiError::invalid_parameter("grammar_triggers", err.to_string()))?;
        }
        Some(constraint)
    } else {
        None
    };

    let mut stop_sequences = request
        .stop
        .clone()
        .map_or_else(Vec::new, crate::api::dto::StopSequence::into_vec);
    let resolved_style = match backend.chat_template_style() {
        Ok(style) => {
            let marker = style.turn_close_marker();
            if !marker.is_empty() && !stop_sequences.iter().any(|s| s == marker) {
                stop_sequences.push(marker.to_owned());
            }
            if style == flm_tokenizer::ChatTemplateStyle::Harmony {
                let eot = flm_tokenizer::chat_template::dialects::harmony::HARMONY_ENDOFTEXT;
                if !stop_sequences.iter().any(|s| s == eot) {
                    stop_sequences.push(eot.to_owned());
                }
            }
            Some(style)
        }
        Err(err) => {
            tracing::debug!("chat template style unavailable for stop markers: {err}");
            None
        }
    };

    let resolved_thinking = match request.effective_enable_thinking() {
        Some(true) => ThinkingOption::On,
        None if resolved_style == Some(flm_tokenizer::ChatTemplateStyle::Harmony) => {
            ThinkingOption::On
        }
        Some(false) | None => ThinkingOption::Off,
    };

    Ok(PreparedChat {
        prompt,
        prompt_tokens_count,
        max_tokens,
        completion_id,
        now,
        chosen_model,
        stream_mode,
        cfg,
        seed: request.seed,
        sampling_mode,
        tool_policy,
        tool_specs,
        response_format: request.response_format.clone(),
        session_id,
        authenticated_key: None,
        tenant_scope: None,
        cached_prefix_tokens: None,
        thinking: resolved_thinking,
        reasoning_budget: request.effective_reasoning_budget(),
        prompt_plan,
        stop_sequences,
        user: request.user.clone(),
        sampling_params,
        schema_constraint,
        timings_per_token: request.timings_per_token == Some(true),
        lora: request.lora.clone(),
        prefill_slot_permit: None,
        output_modalities: request.modalities.clone().unwrap_or_else(|| {
            if request.audio.is_some() {
                vec![
                    crate::api::dto::OutputModality::Text,
                    crate::api::dto::OutputModality::Audio,
                ]
            } else {
                vec![crate::api::dto::OutputModality::Text]
            }
        }),
        audio_output: request.audio.clone(),
        resolved_backend: None,
    })
}

/// Validate request payload, render the chat template, and compute token limits.
///
/// # Errors
/// Returns [`ApiError`] if messages are empty, strict schema is unsupported, or template rendering/encoding fails.
pub fn prepare_chat_request(
    request: &ChatCompletionRequest,
    backend: &dyn InferenceBackend,
    config: &ServeConfig,
) -> Result<PreparedChat, ApiError> {
    prepare_chat_request_with_session(request, backend, config, None)
}

/// Resolve the initial [`flm_engine::GrammarGateState`] for a prepared chat request (`L106.A.2`).
///
/// When both a structured output constraint (`json_object` or `json_schema`) and thinking mode
/// (`ThinkingOption::On`) are enabled, grammar bitmask activation is delayed in
/// [`flm_engine::GrammarGateState::WaitingForThinkingClose`] until `</think>` and its trailing
/// whitespace have been emitted (`docs/design/chat_template_and_reasoning.md`).
#[must_use]
pub const fn resolve_initial_grammar_gate_state(
    response_format: Option<&ResponseFormat>,
    thinking: ThinkingOption,
) -> flm_engine::GrammarGateState {
    let has_structured_grammar = matches!(
        response_format,
        Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
    );
    let thinking_enabled = matches!(thinking, ThinkingOption::On);
    if !has_structured_grammar {
        flm_engine::GrammarGateState::Unconstrained
    } else if thinking_enabled {
        flm_engine::GrammarGateState::waiting_for_thinking_close(
            flm_engine::DEFAULT_THINKING_CLOSE_TAG,
        )
    } else {
        flm_engine::GrammarGateState::Active
    }
}

impl PreparedChat {
    /// Return the initial [`flm_engine::GrammarGateState`] for this prepared chat request (`L106.A.2`).
    #[must_use]
    pub const fn initial_grammar_gate_state(&self) -> flm_engine::GrammarGateState {
        resolve_initial_grammar_gate_state(self.response_format.as_ref(), self.thinking)
    }
}

/// Resolve or synthesize pre-decoded [`flm_engine::VocabTokens`] for `backend` (`L143.C.1`).
#[must_use]
pub fn resolve_vocab_tokens_for_backend(
    backend: &dyn InferenceBackend,
) -> std::sync::Arc<flm_engine::VocabTokens> {
    if let Some(tok) = backend.tokenizer() {
        std::sync::Arc::new(flm_engine::VocabTokens::from_tokenizer(tok.as_ref()))
    } else {
        let mut tokens = Vec::with_capacity(512);
        for id in 0..512u32 {
            let s = backend
                .decode(&[id])
                .unwrap_or_else(|_err| format!("t{id} "));
            tokens.push(s);
        }
        std::sync::Arc::new(flm_engine::VocabTokens::from_strings(tokens, 0))
    }
}

//! `OpenAI` `POST /v1/responses` and `POST /v1/responses/compact` endpoints (`L106.C.1`, `L174.D.1`).
//!
//! Supports `Content-Encoding: zstd` payload decompression (RFC 8878 Zstandard frames),
//! zero-copy borrowed slice deserialization on uncompressed payloads, polymorphic `input`
//! items (`message`, `function_call`, `function_call_output`), `instructions`, `tools`,
//! `reasoning` (`effort`, `summary`), non-blocking `spawn_blocking` inference, SSE streaming
//! with strictly monotonic `sequence_number` (`0, 1, 2, ...`), per-token quota enforcement,
//! and context compaction via `POST /v1/responses/compact`.

#![forbid(unsafe_code)]

mod chain_store;
mod compact;
mod media;
mod stream;

use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{Arc, atomic::Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    body::Bytes,
    extract::State,
    http::{HeaderMap, header},
    response::{IntoResponse, Response},
};
pub use compact::{
    handle_openai_responses_compact, handle_responses_compact, summarize_responses_context_ledger,
};
use flm_agent::{StreamEvent, StreamingToolParser, ToolCallId};
use flm_tokenizer::chat_template::{ChatMessage, ChatRole, ThinkingOption, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use stream::{ResponsesStreamLaunch, spawn_responses_sse_stream};

pub use crate::api::responses_zstd::{
    ZSTD_MAGIC, decompress_zstd_payload, encode_zstd_frame, zstd_compress_frame,
};
use crate::{
    api::{
        chat_non_stream::infer_thinking_from_prompt, dto::ChatReasoningConfig,
        prep::chat_template_for,
    },
    auth_keys::{AuthenticatedClient, NamedApiKey},
    detokenize::Utf8ByteDecoder,
    error::ApiError,
    names,
    quota::{QuotaViolation, TokenBudgetReservation},
    state::{AppState, REQUEST_COUNTER},
};

const ENCODING_ZSTD: &str = "zstd";
pub(super) const ITEM_TYPE_MESSAGE: &str = "message";
const ITEM_TYPE_FUNCTION_CALL: &str = "function_call";
const ITEM_TYPE_FUNCTION_CALL_OUTPUT: &str = "function_call_output";
const ITEM_TYPE_REASONING: &str = "reasoning";
pub(super) const ROLE_SYSTEM: &str = "system";
const ROLE_DEVELOPER: &str = "developer";
pub(super) const ROLE_USER: &str = "user";
pub(super) const ROLE_ASSISTANT: &str = "assistant";
pub(super) const ROLE_TOOL: &str = "tool";
pub(super) const ROLE_THINKING: &str = "thinking";
const DEFAULT_TOOL_NAME: &str = "tool";
const DEFAULT_EMPTY_JSON_ARGS: &str = "{}";
const EFFORT_NONE: &str = "none";
const OBJECT_RESPONSE: &str = "response";
pub(super) const STATUS_COMPLETED: &str = "completed";
pub(super) const PART_TYPE_OUTPUT_TEXT: &str = "output_text";
const PART_TYPE_SUMMARY_TEXT: &str = "summary_text";
const MSG_EMPTY_INPUT: &str = "input must not be empty";

const MIN_ESTIMATED_ROUTING_TOKENS: usize = 16;
const CHARS_PER_TOKEN_ESTIMATE: usize = 4;
pub(super) const DEFAULT_TEMPERATURE: f32 = 0.0;
const DEFAULT_TOP_P: f32 = 1.0;

/// Polymorphic `input` parameter in `POST /v1/responses`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    /// Single user input string.
    Text(String),
    /// List of plain text strings.
    TextList(Vec<String>),
    /// Structured list of response input items.
    Items(Vec<ResponseInputItem>),
}

/// Polymorphic `image_url` value inside a `/v1/responses` `"input_image"` content block.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponseImageUrl {
    /// Direct URL or `data:...;base64,...` string.
    Url(String),
    /// Nested `{ "url": "...", "detail": ... }` object.
    Object(crate::api::dto::ImageUrlPayload),
}

impl ResponseImageUrl {
    /// Borrow the underlying URL or base64 data URI string.
    #[must_use]
    pub const fn as_str(&self) -> &str {
        match self {
            Self::Url(url) => url.as_str(),
            Self::Object(obj) => obj.url.as_str(),
        }
    }
}

/// Content part within a `message` item in `POST /v1/responses`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseInputContentPart {
    /// Content part type (`"input_text"`, `"output_text"`, `"text"`, `"input_image"`, `"input_audio"`).
    #[serde(default)]
    pub r#type: String,
    /// Text payload.
    #[serde(default)]
    pub text: Option<String>,
    /// Image URL or `data:...;base64,...` payload for `"input_image"` parts.
    #[serde(default)]
    pub image_url: Option<ResponseImageUrl>,
    /// Nested Chat Completions style `{ "data": "...", "format": "wav" }` audio payload.
    #[serde(default)]
    pub input_audio: Option<crate::api::dto::InputAudioPayload>,
    /// Top-level base64 audio payload for Responses `"input_audio"` parts.
    #[serde(default)]
    pub data: Option<String>,
    /// Top-level audio container format (`"wav"`, `"mp3"`, etc.) for Responses `"input_audio"` parts.
    #[serde(default)]
    pub format: Option<String>,
}

/// Polymorphic message content inside `ResponseInputItem`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponseItemContent {
    /// Plain text string.
    Text(String),
    /// Array of content parts.
    Parts(Vec<ResponseInputContentPart>),
}

impl ResponseItemContent {
    /// Extracts the combined text string.
    #[must_use]
    pub fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Parts(parts) => parts.into_iter().filter_map(|p| p.text).collect::<String>(),
        }
    }
}

/// Single item in `ResponsesInput::Items`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseInputItem {
    /// Item type (`"message"`, `"function_call"`, `"function_call_output"`, `"reasoning"`).
    #[serde(default)]
    pub r#type: Option<String>,
    /// Role (`"user"`, `"assistant"`, `"system"`, `"developer"`, `"tool"`).
    #[serde(default)]
    pub role: Option<String>,
    /// Message content for `"message"` items.
    #[serde(default)]
    pub content: Option<ResponseItemContent>,
    /// Optional explicit reasoning text for `"reasoning"` item.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Optional summary text for `"reasoning"` item.
    #[serde(default)]
    pub summary: Option<String>,
    /// Tool call ID for `"function_call"` / `"function_call_output"`.
    #[serde(default)]
    pub call_id: Option<String>,
    /// Function name for `"function_call"`.
    #[serde(default)]
    pub name: Option<String>,
    /// JSON arguments string for `"function_call"`.
    #[serde(default)]
    pub arguments: Option<String>,
    /// Output string for `"function_call_output"`.
    #[serde(default)]
    pub output: Option<String>,
}

/// Tool definition in `POST /v1/responses`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseToolSpec {
    /// Tool type (`"function"`).
    #[serde(default)]
    pub r#type: String,
    /// Function name (top-level in Responses API or nested in `function`).
    #[serde(default)]
    pub name: Option<String>,
    /// Optional tool namespace (e.g. `"weather"` flattened into `"weather__get_forecast"`).
    #[serde(default)]
    pub namespace: Option<String>,
    /// Function description.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema parameters.
    #[serde(default)]
    pub parameters: Option<Value>,
    /// Optional nested Chat Completions style `function` object.
    #[serde(default)]
    pub function: Option<Value>,
}

impl ResponseToolSpec {
    /// Converts into [`ToolSpec`].
    #[must_use]
    pub fn to_tool_spec(&self) -> Option<ToolSpec> {
        if let Some(ref name) = self.name {
            let full_name = match &self.namespace {
                Some(ns) if !ns.is_empty() => format!("{ns}__{name}"),
                _ => name.clone(),
            };
            return Some(ToolSpec {
                name: full_name,
                description: self.description.as_deref().unwrap_or("").to_owned(),
                parameters: self
                    .parameters
                    .clone()
                    .unwrap_or_else(ToolSpec::empty_parameters),
            });
        }
        if let Some(ref func) = self.function {
            let raw_name = func.get("name")?.as_str()?.to_owned();
            let ns = self
                .namespace
                .as_deref()
                .or_else(|| func.get("namespace").and_then(Value::as_str));
            let name = match ns {
                Some(n) if !n.is_empty() => format!("{n}__{raw_name}"),
                _ => raw_name,
            };
            let description = func
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let parameters = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(ToolSpec::empty_parameters);
            return Some(ToolSpec {
                name,
                description,
                parameters,
            });
        }
        None
    }
}

/// Text output configuration in `POST /v1/responses` (`text.format`, `L106.C.1`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResponseTextConfig {
    /// Format descriptor (e.g. `{"type": "text"}`).
    #[serde(default)]
    pub format: Option<Value>,
}

/// Request payload for `POST /v1/responses` and `POST /v1/responses/compact` (`L106.C.1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesRequest {
    /// Model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Input text or items array.
    pub input: ResponsesInput,
    /// Optional system/developer instructions.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Optional tool specifications.
    #[serde(default)]
    pub tools: Option<Vec<ResponseToolSpec>>,
    /// Optional tool choice directive.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Optional reasoning configuration (`{"effort": "high", "summary": "auto"}`).
    #[serde(default)]
    pub reasoning: Option<ChatReasoningConfig>,
    /// Optional text output configuration (`text.format`).
    #[serde(default)]
    pub text: Option<ResponseTextConfig>,
    /// Maximum output tokens.
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    /// Alias `max_tokens`.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-p nucleus sampling.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Whether to stream SSE frames.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Optional random seed for deterministic sampling (`L185.D`).
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional per-request `LoRA` adapter overrides (`[{"id": ..., "scale": ...}]`, `L185.D`).
    #[serde(default)]
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
    /// Optional previous response ID for chaining.
    #[serde(default)]
    pub previous_response_id: Option<String>,
}

pub(crate) async fn decode_responses_request_async(
    headers: &HeaderMap,
    body: &Bytes,
    max_body_bytes: usize,
) -> Result<ResponsesRequest, ApiError> {
    let is_zstd = match headers.get(header::CONTENT_ENCODING) {
        Some(v) => match v.to_str() {
            Ok(enc) => enc.trim().eq_ignore_ascii_case(ENCODING_ZSTD),
            Err(err) => {
                tracing::debug!(error = %err, "Invalid UTF-8 in Content-Encoding header");
                return Err(ApiError::unsupported_media_type(
                    "Invalid UTF-8 in Content-Encoding header",
                ));
            }
        },
        None => false,
    };

    let raw_slice: Cow<'_, [u8]> = if is_zstd {
        Cow::Owned(
            crate::api::responses_zstd::decompress_zstd_payload_async(body.clone(), max_body_bytes)
                .await?,
        )
    } else if body.len() > max_body_bytes {
        return Err(ApiError::PayloadTooLarge {
            message: format!(
                "Responses request body exceeds maximum allowed size ({max_body_bytes} bytes)"
            ),
        });
    } else {
        Cow::Borrowed(&body[..])
    };

    serde_json::from_slice(&raw_slice)
        .map_err(|e| ApiError::bad_request(format!("Invalid /v1/responses JSON body: {e}")))
}

pub(crate) fn decode_responses_request(
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<ResponsesRequest, ApiError> {
    let is_zstd = match headers.get(header::CONTENT_ENCODING) {
        Some(v) => match v.to_str() {
            Ok(enc) => enc.eq_ignore_ascii_case(ENCODING_ZSTD),
            Err(err) => {
                tracing::debug!(error = %err, "Invalid UTF-8 in Content-Encoding header");
                false
            }
        },
        None => false,
    };

    let raw_slice: Cow<'_, [u8]> = if is_zstd {
        Cow::Owned(decompress_zstd_payload(body)?)
    } else {
        Cow::Borrowed(&body[..])
    };

    serde_json::from_slice(&raw_slice)
        .map_err(|e| ApiError::bad_request(format!("Invalid /v1/responses JSON body: {e}")))
}

fn build_chat_messages_inner(
    req: &ResponsesRequest,
    strict_media: bool,
) -> Result<Vec<ChatMessage>, ApiError> {
    let mut messages = Vec::new();
    if let Some(ref instructions) = req.instructions
        && !instructions.trim().is_empty()
    {
        messages.push(ChatMessage::new(ChatRole::System, instructions.clone()));
    }
    match &req.input {
        ResponsesInput::Text(text) => {
            messages.push(ChatMessage::new(ChatRole::User, text.clone()));
        }
        ResponsesInput::TextList(texts) => {
            for text in texts {
                messages.push(ChatMessage::new(ChatRole::User, text.clone()));
            }
        }
        ResponsesInput::Items(items) => {
            for item in items {
                append_response_input_item(&mut messages, item, strict_media)?;
            }
        }
    }
    Ok(messages)
}

pub(crate) fn build_chat_messages(req: &ResponsesRequest) -> Vec<ChatMessage> {
    match build_chat_messages_inner(req, false) {
        Ok(msgs) => msgs,
        Err(err) => {
            tracing::debug!(error = %err, "non-strict build_chat_messages error");
            Vec::new()
        }
    }
}

fn try_build_chat_messages(req: &ResponsesRequest) -> Result<Vec<ChatMessage>, ApiError> {
    build_chat_messages_inner(req, true)
}

#[derive(Debug, Serialize)]
struct PromptToolCallEnvelope<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    name: &'a str,
    arguments: &'a Value,
}

fn push_or_consolidate_assistant_fragment(messages: &mut Vec<ChatMessage>, fragment: String) {
    if let Some(last) = messages.last_mut()
        && last.role == ChatRole::Assistant
    {
        if let Some(flm_tokenizer::ContentPart::Text(existing)) = last.content.last_mut() {
            if !existing.is_empty() && !fragment.is_empty() {
                existing.push('\n');
            }
            existing.push_str(&fragment);
        } else {
            last.content
                .push(flm_tokenizer::ContentPart::Text(fragment));
        }
        return;
    }
    messages.push(ChatMessage::new(ChatRole::Assistant, fragment));
}

fn append_response_input_item(
    messages: &mut Vec<ChatMessage>,
    item: &ResponseInputItem,
    strict_media: bool,
) -> Result<(), ApiError> {
    let item_type = item.r#type.as_deref().unwrap_or(ITEM_TYPE_MESSAGE);
    match item_type {
        ITEM_TYPE_FUNCTION_CALL => {
            let name = item.name.as_deref().unwrap_or(DEFAULT_TOOL_NAME);
            let call_id = item
                .call_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let args_raw = item.arguments.as_deref().unwrap_or(DEFAULT_EMPTY_JSON_ARGS);
            let args_val = match serde_json::from_str::<Value>(args_raw) {
                Ok(parsed) => parsed,
                Err(err) => {
                    tracing::trace!(error = %err, "Treating non-JSON function_call arguments as string");
                    Value::String(args_raw.to_owned())
                }
            };
            let call_json = serde_json::to_string(&PromptToolCallEnvelope {
                id: call_id,
                name,
                arguments: &args_val,
            })
            .unwrap_or_else(|err| {
                tracing::error!(error = %err, "Failed to serialize function_call prompt envelope");
                DEFAULT_EMPTY_JSON_ARGS.to_owned()
            });
            push_or_consolidate_assistant_fragment(
                messages,
                format!("<tool_call>{call_json}</tool_call>"),
            );
        }
        ITEM_TYPE_FUNCTION_CALL_OUTPUT => {
            let out = item.output.as_deref().unwrap_or("").to_owned();
            let call_id = item
                .call_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let formatted = match call_id {
                Some(cid) if !out.contains(cid) => format!("[tool_call_id: {cid}]\n{out}"),
                _ => out,
            };
            let mut tool_msg = ChatMessage::new(ChatRole::Tool, formatted);
            if let Some(cid) = call_id {
                tool_msg = tool_msg.with_tool_call_id(cid.to_owned());
            }
            messages.push(tool_msg);
        }
        ITEM_TYPE_REASONING => {
            if let Some(think_text) = item
                .reasoning
                .clone()
                .or_else(|| item.summary.clone())
                .or_else(|| item.content.clone().map(ResponseItemContent::into_text))
                && !think_text.is_empty()
            {
                push_or_consolidate_assistant_fragment(
                    messages,
                    format!("<think>{think_text}</think>"),
                );
            }
        }
        _ => {
            let role = match item.role.as_deref().unwrap_or(ROLE_USER) {
                ROLE_SYSTEM | ROLE_DEVELOPER => ChatRole::System,
                ROLE_ASSISTANT => ChatRole::Assistant,
                ROLE_TOOL => ChatRole::Tool,
                _ => ChatRole::User,
            };
            let parts =
                media::parse_response_item_content_parts(item.content.as_ref(), strict_media)?;
            let has_media = parts
                .iter()
                .any(|p| !matches!(p, flm_tokenizer::ContentPart::Text(_)));
            if role == ChatRole::Assistant && !has_media {
                let text = parts
                    .into_iter()
                    .filter_map(|p| match p {
                        flm_tokenizer::ContentPart::Text(s) => Some(s),
                        _ => None,
                    })
                    .collect::<String>();
                push_or_consolidate_assistant_fragment(messages, text);
            } else {
                messages.push(ChatMessage::new(role, parts));
            }
        }
    }
    Ok(())
}

fn extract_responses_events(
    full_text: &str,
    tool_specs: Vec<ToolSpec>,
    initial_thinking: bool,
) -> (String, String, Vec<(String, String, String)>) {
    let mut parser = StreamingToolParser::new()
        .with_initial_thinking(initial_thinking)
        .with_tools(tool_specs);
    let mut events = parser.push(full_text);
    events.extend(parser.finish());

    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut tool_names_by_id: HashMap<ToolCallId, String> = HashMap::new();
    let mut tool_calls_acc = Vec::new();

    let explicit_ids = flm_agent::types::extract_explicit_tool_call_ids(full_text);
    for ev in events {
        match ev {
            StreamEvent::Reasoning(r) => reasoning_acc.push_str(&r),
            StreamEvent::Content(c) => content_acc.push_str(&c),
            StreamEvent::ToolCall(tc) => {
                if let Some(ref name) = tc.name
                    && !name.is_empty()
                {
                    tool_names_by_id.insert(tc.id.clone(), name.clone());
                }
                if tc.is_complete {
                    let call_id = explicit_ids
                        .get(tc.index)
                        .and_then(|opt| opt.as_ref().map(|id| id.as_str().to_owned()))
                        .unwrap_or_else(|| format!("call_{:04x}", tc.index.saturating_add(1)));
                    let name = tc
                        .name
                        .or_else(|| tool_names_by_id.get(&tc.id).cloned())
                        .unwrap_or_else(|| DEFAULT_TOOL_NAME.to_owned());
                    let args_str = tc
                        .parsed_arguments
                        .map_or_else(|| tc.arguments_buffer.clone(), |v| v.to_string());
                    tool_calls_acc.push((call_id, name, args_str));
                }
            }
        }
    }
    (reasoning_acc, content_acc, tool_calls_acc)
}

fn extract_session_id_header(headers: &HeaderMap) -> Result<Option<String>, ApiError> {
    crate::api::chat::extract_validated_session_id_header(headers)
}

pub(super) fn resolve_authenticated_responses_key(
    state: &AppState,
    auth_ext: Option<&axum::Extension<AuthenticatedClient>>,
) -> Option<NamedApiKey> {
    let axum::Extension(client) = auth_ext?;
    match state.key_ring() {
        Ok(ring) => ring.find_by_client(client).cloned(),
        Err(err) => {
            tracing::debug!(error = %err, "Failed to read key ring for Responses policy check");
            None
        }
    }
}

pub(super) fn enforce_responses_model_and_reserve_budget(
    state: &AppState,
    auth_key: Option<&NamedApiKey>,
    chosen_model: &str,
    input_tokens: usize,
    max_tokens: &mut usize,
) -> Result<Option<TokenBudgetReservation>, ApiError> {
    let Some(named_key) = auth_key else {
        return Ok(None);
    };
    if !named_key.quota.allowed_models.is_empty()
        && !named_key
            .quota
            .allowed_models
            .iter()
            .any(|m| m.eq_ignore_ascii_case(chosen_model.trim()))
    {
        return Err(QuotaViolation::ModelForbidden {
            client_name: named_key.name.clone(),
            model: chosen_model.to_owned(),
        }
        .into_api_error());
    }
    if let Some(token_cap) = named_key.quota.max_tokens_per_request {
        *max_tokens = (*max_tokens).min(token_cap);
    }
    let reservation = state
        .quota_tracker
        .reserve_budget(named_key, input_tokens, *max_tokens)
        .map_err(QuotaViolation::into_api_error)?;
    Ok(Some(reservation))
}

async fn run_non_stream_responses_generation(
    state: Arc<AppState>,
    launch: &ResponsesStreamLaunch,
) -> Result<(String, usize), ApiError> {
    let prompt = launch.prompt.clone();
    let prompt_plan = launch.prompt_plan.clone();
    let gen_cfg = launch.gen_cfg.clone();
    let max_tokens = launch.max_tokens;
    let seed = launch.seed;
    let greedy = launch.greedy;
    let tool_specs = launch.tool_specs.clone();
    let session_id = launch.session_id.clone();
    let request_lora = launch.lora.clone();
    let input_tokens = launch.input_tokens;
    let resolved_backend = launch.resolved_backend.clone();

    tokio::task::spawn_blocking(move || {
        let req_guard = crate::state::RequestGuard::new(
            Arc::clone(&state),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let mut output_tokens = 0usize;
        let mut accumulated = String::new();
        let mut utf8_decoder = Utf8ByteDecoder::new();
        let infer_guard = state.acquire_inference_lock();
        state.track_prompt_tokens(input_tokens);
        let active_backend = resolved_backend
            .as_deref()
            .unwrap_or_else(|| state.backend.as_ref());
        let turn_close_marker = match active_backend.chat_template_style() {
            Ok(style) => {
                let marker = style.turn_close_marker();
                (!marker.is_empty()).then(|| marker.to_owned())
            }
            Err(err) => {
                tracing::trace!(error = %err, "Responses turn close marker unavailable");
                None
            }
        };
        let mut stopped_on_marker = false;
        let raw_out = crate::inference::with_active_lora_context(
            &state.lora_manager,
            request_lora.as_deref(),
            || {
                active_backend.generate_stream_with_plan(
                    &prompt,
                    &crate::backend::StreamGenerationOptions {
                        prompt_plan: &prompt_plan,
                        config: Some(&gen_cfg),
                        max_tokens: Some(max_tokens),
                        seed,
                        greedy,
                        tools: &tool_specs,
                        tool_choice: None,
                        session_id: session_id.as_deref(),
                    },
                    &mut |piece: &str, tok_id: u32| {
                        if state.is_shutting_down() || tok_id == u32::MAX {
                            return Ok(false);
                        }
                        output_tokens = output_tokens.saturating_add(1);
                        if let Some(valid_str) = utf8_decoder.feed_token(piece) {
                            accumulated.push_str(&valid_str);
                            if let Some(ref marker) = turn_close_marker
                                && let Some(pos) = accumulated.find(marker.as_str())
                            {
                                accumulated.truncate(pos);
                                stopped_on_marker = true;
                                return Ok(false);
                            }
                        }
                        Ok(output_tokens < max_tokens)
                    },
                )
            },
        )
        .map_err(|e| {
            ApiError::internal(
                format!("Responses generation failed: {e}"),
                names::ERROR_TYPE_INFERENCE,
            )
        })?;
        state.track_completion_tokens(output_tokens);
        drop(infer_guard);
        drop(req_guard);
        if !stopped_on_marker && let Some(flushed) = utf8_decoder.flush() {
            accumulated.push_str(&flushed);
            if let Some(ref marker) = turn_close_marker
                && let Some(pos) = accumulated.find(marker.as_str())
            {
                accumulated.truncate(pos);
                stopped_on_marker = true;
            }
        }
        let full_text = if accumulated.is_empty() && !stopped_on_marker {
            raw_out
        } else {
            accumulated
        };
        Ok((full_text, output_tokens))
    })
    .await
    .map_err(|e| {
        ApiError::internal(
            format!("Responses inference task failed: {e}"),
            names::ERROR_TYPE_SERVER,
        )
    })?
}

async fn resolve_routed_responses_model(
    state: &AppState,
    headers: &HeaderMap,
    req: &mut ResponsesRequest,
    messages: &[ChatMessage],
) -> Result<Option<flm_common::tiers::TurnScheduleTrace>, ApiError> {
    let last_user_text: String = match messages.iter().rev().find(|m| m.role == ChatRole::User) {
        Some(m) => m.text_cow().into_owned(),
        None => String::new(),
    };
    let routing_trace = crate::api::models::resolve_routed_model_selector(
        state,
        headers,
        req.model.as_deref(),
        &last_user_text,
        last_user_text
            .len()
            .div_ceil(CHARS_PER_TOKEN_ESTIMATE)
            .max(MIN_ESTIMATED_ROUTING_TOKENS),
    )
    .await?;
    if let Some(ref trace) = routing_trace {
        req.model = Some(trace.final_model_id.clone());
    }
    Ok(routing_trace)
}

async fn resolve_responses_backend(
    state: &Arc<AppState>,
    requested_model: Option<&str>,
) -> Result<Arc<dyn crate::backend::InferenceBackend>, ApiError> {
    if state.backend.hosted_model_entries().len() > 1 {
        let state_for_switch = Arc::clone(state);
        let model_owned = requested_model.map(str::to_owned);
        tokio::task::spawn_blocking(move || {
            state_for_switch.resolve_backend_for_model(model_owned.as_deref())
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Multi-model responses switch failed: {join_err}"),
                names::ERROR_TYPE_SERVER,
            )
        })?
    } else {
        state.resolve_backend_for_model(requested_model)
    }
}

async fn prepare_responses_launch(
    state: &Arc<AppState>,
    auth_ext: Option<&axum::Extension<AuthenticatedClient>>,
    headers: &HeaderMap,
    mut req: ResponsesRequest,
) -> Result<
    (
        ResponsesStreamLaunch,
        bool,
        Option<flm_common::tiers::TurnScheduleTrace>,
    ),
    ApiError,
> {
    let explicit_session_id = extract_session_id_header(headers)?;
    crate::api::lora::validate_request_lora_adapters(&state.lora_manager, req.lora.as_deref())?;
    let current_messages = try_build_chat_messages(&req)?;
    if current_messages.is_empty() {
        return Err(ApiError::bad_request(MSG_EMPTY_INPUT));
    }
    let req_seq = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let resp_id = format!("resp_{req_seq:08x}");
    let auth_key = resolve_authenticated_responses_key(state, auth_ext);
    let tenant_key = chain_store::resolve_responses_tenant_key(auth_key.as_ref(), headers);
    let (messages, session_id, root_session_id) =
        chain_store::resolve_chained_messages_and_session(
            state,
            &tenant_key,
            req.previous_response_id.as_deref(),
            current_messages,
            explicit_session_id,
            &resp_id,
        )?;
    let routing_trace = resolve_routed_responses_model(state, headers, &mut req, &messages).await?;
    let active_backend = resolve_responses_backend(state, req.model.as_deref()).await?;

    let model = req
        .model
        .clone()
        .unwrap_or_else(|| active_backend.model_name().to_owned());
    let tool_specs: Vec<ToolSpec> = req.tools.as_ref().map_or_else(Vec::new, |ts| {
        ts.iter()
            .filter_map(ResponseToolSpec::to_tool_spec)
            .collect()
    });
    let thinking_opt = if req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_ref())
        .is_some_and(|e| !e.trim().is_empty() && !e.eq_ignore_ascii_case(EFFORT_NONE))
    {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };

    let tmpl = chat_template_for(active_backend.as_ref(), thinking_opt)?;
    let (prompt, prompt_plan, input_tokens) = media::render_and_lower_responses_prompt(
        active_backend.as_ref(),
        &tmpl,
        &messages,
        &tool_specs,
    )?;
    let mut max_tokens = req
        .max_output_tokens
        .or(req.max_tokens)
        .unwrap_or(state.config.default_max_tokens)
        .min(state.config.max_tokens_cap);
    let budget_reservation = enforce_responses_model_and_reserve_budget(
        state,
        auth_key.as_ref(),
        &model,
        input_tokens,
        &mut max_tokens,
    )?;

    let mut gen_cfg = active_backend.default_gen_config();
    gen_cfg.max_new_tokens = Some(max_tokens);
    gen_cfg.temperature = f64::from(req.temperature.unwrap_or(DEFAULT_TEMPERATURE));
    gen_cfg.top_p = f64::from(req.top_p.unwrap_or(DEFAULT_TOP_P));

    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let greedy = req.temperature.unwrap_or(DEFAULT_TEMPERATURE) <= DEFAULT_TEMPERATURE;
    let initial_thinking = infer_thinking_from_prompt(&prompt) == ThinkingOption::On
        || thinking_opt == ThinkingOption::On;
    let is_stream = req.stream.unwrap_or(false);

    Ok((
        ResponsesStreamLaunch {
            resp_id,
            req_seq,
            model,
            created_at,
            prompt,
            prompt_plan,
            gen_cfg,
            max_tokens,
            seed: req.seed,
            greedy,
            initial_thinking,
            input_tokens,
            tool_specs,
            session_id,
            tenant_key,
            root_session_id,
            messages,
            lora: req.lora,
            budget_reservation,
            resolved_backend: Some(active_backend),
        },
        is_stream,
        routing_trace,
    ))
}

/// Handle `POST /v1/responses` with authenticated client quota enforcement (`L106.C.1`, `L174.D.1`).
///
/// # Errors
/// Returns [`ApiError`] if decompression, JSON parsing, quota validation, or inference fails.
pub async fn handle_responses(
    State(state): State<Arc<AppState>>,
    auth_ext: Option<axum::Extension<AuthenticatedClient>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let req = decode_responses_request_async(&headers, &body, state.config.max_body_bytes).await?;
    let (mut launch, is_stream, routing_trace) =
        prepare_responses_launch(&state, auth_ext.as_ref(), &headers, req).await?;

    if is_stream {
        let mut resp = spawn_responses_sse_stream(&state, launch);
        if let Some(ref trace) = routing_trace {
            crate::api::models::stamp_routing_trace_headers(&mut resp, trace);
        }
        return Ok(resp);
    }

    let (full_text, output_tokens) =
        run_non_stream_responses_generation(Arc::clone(&state), &launch).await?;

    if let Some(ref mut reservation) = launch.budget_reservation {
        let total_u64 = (launch.input_tokens.saturating_add(output_tokens)) as u64;
        let usage = reservation.commit_actual(total_u64);
        tracing::trace!(
            total_tokens = usage.total_tokens_used,
            "committed non-stream Responses token budget"
        );
    }

    let (reasoning_acc, content_acc, tool_calls_acc) =
        extract_responses_events(&full_text, launch.tool_specs, launch.initial_thinking);
    let reasoning_opt = (!reasoning_acc.trim().is_empty()).then(|| reasoning_acc.trim().to_owned());
    let clean_content = content_acc.trim().to_owned();
    chain_store::record_completed_response_chain(
        &state,
        launch.tenant_key,
        launch.resp_id.clone(),
        launch.root_session_id,
        launch.messages,
        &clean_content,
        &tool_calls_acc,
    );
    let output_items = build_response_output_items(
        launch.req_seq,
        reasoning_opt.as_deref(),
        &clean_content,
        &tool_calls_acc,
    );

    let response_dto = CompletedResponseDto {
        id: &launch.resp_id,
        object: OBJECT_RESPONSE,
        created_at: launch.created_at,
        status: STATUS_COMPLETED,
        model: &launch.model,
        output: output_items,
        output_text: &clean_content,
        usage: ResponseUsageDto {
            input: launch.input_tokens,
            output: output_tokens,
            total: launch.input_tokens.saturating_add(output_tokens),
        },
    };
    let mut resp = Json(response_dto).into_response();
    if let Some(ref trace) = routing_trace {
        crate::api::models::stamp_routing_trace_headers(&mut resp, trace);
    }
    Ok(resp)
}

/// Handle `POST /v1/responses` without caller-supplied auth extension (`L106.C.1`).
///
/// # Errors
/// Returns [`ApiError`] if decompression, JSON parsing, or inference fails.
pub async fn handle_openai_responses(
    state: State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    handle_responses(state, None, headers, body).await
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct ResponseUsageDto {
    #[serde(rename = "input_tokens")]
    pub(crate) input: usize,
    #[serde(rename = "output_tokens")]
    pub(crate) output: usize,
    #[serde(rename = "total_tokens")]
    pub(crate) total: usize,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ResponseSummaryPartDto {
    #[serde(rename = "type")]
    pub(crate) part_type: &'static str,
    pub(crate) text: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ResponseOutputTextPartDto {
    #[serde(rename = "type")]
    pub(crate) part_type: &'static str,
    pub(crate) text: String,
    pub(crate) annotations: &'static [&'static str],
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub(crate) enum ResponseOutputItemDto {
    #[serde(rename = "reasoning")]
    Reasoning {
        id: String,
        status: &'static str,
        summary: Vec<ResponseSummaryPartDto>,
    },
    #[serde(rename = "message")]
    Message {
        id: String,
        role: &'static str,
        status: &'static str,
        content: Vec<ResponseOutputTextPartDto>,
    },
    #[serde(rename = "function_call")]
    FunctionCall {
        id: String,
        status: &'static str,
        call_id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct CompletedResponseDto<'a> {
    pub(crate) id: &'a str,
    pub(crate) object: &'static str,
    pub(crate) created_at: u64,
    pub(crate) status: &'static str,
    pub(crate) model: &'a str,
    pub(crate) output: Vec<ResponseOutputItemDto>,
    pub(crate) output_text: &'a str,
    pub(crate) usage: ResponseUsageDto,
}

pub(crate) fn build_response_output_items(
    req_seq: u64,
    reasoning_opt: Option<&str>,
    clean_content: &str,
    tool_calls: &[(String, String, String)],
) -> Vec<ResponseOutputItemDto> {
    let mut output_items = Vec::new();
    if let Some(r_text) = reasoning_opt {
        output_items.push(ResponseOutputItemDto::Reasoning {
            id: format!("rs_{req_seq:08x}"),
            status: STATUS_COMPLETED,
            summary: vec![ResponseSummaryPartDto {
                part_type: PART_TYPE_SUMMARY_TEXT,
                text: r_text.to_owned(),
            }],
        });
    }
    if !clean_content.is_empty() || tool_calls.is_empty() {
        output_items.push(ResponseOutputItemDto::Message {
            id: format!("msg_{req_seq:08x}"),
            role: ROLE_ASSISTANT,
            status: STATUS_COMPLETED,
            content: vec![ResponseOutputTextPartDto {
                part_type: PART_TYPE_OUTPUT_TEXT,
                text: clean_content.to_owned(),
                annotations: &[],
            }],
        });
    }
    for (idx, (call_id, name, args_str)) in tool_calls.iter().enumerate() {
        output_items.push(ResponseOutputItemDto::FunctionCall {
            id: format!("fc_{req_seq:08x}_{idx}"),
            status: STATUS_COMPLETED,
            call_id: call_id.clone(),
            name: name.clone(),
            arguments: args_str.clone(),
        });
    }
    output_items
}

#[cfg(test)]
mod tests {
    use super::{ResponseToolSpec, ToolSpec};

    #[test]
    fn response_tool_spec_defaults_missing_parameters_to_empty_parameters() {
        let top_level = ResponseToolSpec {
            r#type: "function".to_owned(),
            name: Some("ping".to_owned()),
            namespace: Some("sys".to_owned()),
            description: Some("Ping health".to_owned()),
            parameters: None,
            function: None,
        };
        let converted_top = top_level.to_tool_spec();
        assert_eq!(
            converted_top,
            Some(ToolSpec {
                name: "sys__ping".to_owned(),
                description: "Ping health".to_owned(),
                parameters: ToolSpec::empty_parameters(),
            })
        );

        let nested = ResponseToolSpec {
            r#type: "function".to_owned(),
            name: None,
            namespace: None,
            description: None,
            parameters: None,
            function: Some(serde_json::json!({
                "name": "status",
                "description": "Fetch status"
            })),
        };
        let converted_nested = nested.to_tool_spec();
        assert_eq!(
            converted_nested,
            Some(ToolSpec {
                name: "status".to_owned(),
                description: "Fetch status".to_owned(),
                parameters: ToolSpec::empty_parameters(),
            })
        );
    }
}

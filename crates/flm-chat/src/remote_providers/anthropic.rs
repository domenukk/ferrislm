//! Anthropic `/v1/messages` SSE protocol and Extended Thinking wire serializer (`L104.F.1`).
//!
//! Supports `signature_delta` & `redacted_thinking`, multimodal `image`/`document` blocks,
//! adjacent same-role coalescing, and mid-stream SSE `{"error": ...}` frame detection.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
};

pub use flm_agent::sdk::ANTHROPIC_MESSAGES_URL;
use flm_agent::{
    ContentPart, GenerateRequest, Role,
    backend::TokenEvent,
    sdk::remote_wire::{
        MIME_APPLICATION_PDF, ParsedMediaKind, ParsedMediaSegment,
        parse_text_media_segments_with_resolver,
    },
    types::{AnthropicReasoningBlock, resolve_message_provider_meta},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::ChatError,
    remote_transport::SseFrame,
    turn::schema_sanitize::{
        DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS, DEFAULT_GOVERNOR_REMAINING_TOKENS,
        ProviderSchemaTarget, compute_clamped_thinking_budget, sanitize_schema_for_provider,
    },
};

/// Required Anthropic API version header name.
pub const ANTHROPIC_API_VERSION_HEADER: &str = "anthropic-version";

/// Required Anthropic API version value (`2023-06-01`).
pub const ANTHROPIC_API_VERSION_2023_06_01: &str = "2023-06-01";

/// Anthropic API key header name.
pub const ANTHROPIC_API_KEY_HEADER: &str = "x-api-key";

/// Default `max_tokens` when not explicitly set on `GenerateRequest` (required by Anthropic `/v1/messages`).
///
/// Sized at `16,384` so extended thinking/reasoning tokens do not exhaust the output budget before completion.
pub const DEFAULT_ANTHROPIC_MAX_TOKENS: u32 = 16_384;

/// Minimum `budget_tokens` required by Anthropic extended thinking when enabled.
pub const MIN_ANTHROPIC_THINKING_BUDGET_TOKENS: usize = 1024;

const DEFAULT_ANTHROPIC_TOOL_USE_ID: &str = "toolu_flm_call";
const ANTHROPIC_THINKING_HEADROOM_TOKENS: usize = 1024;
const ANTHROPIC_SYSTEM_JOIN_SEP: &str = "\n\n";
const ANTHROPIC_SOURCE_KIND_BASE64: &str = "base64";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum AnthropicCacheControlKind {
    Ephemeral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
struct AnthropicCacheControl {
    #[serde(rename = "type")]
    kind: AnthropicCacheControlKind,
}

impl AnthropicCacheControl {
    const fn ephemeral() -> Self {
        Self {
            kind: AnthropicCacheControlKind::Ephemeral,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum AnthropicWireRole {
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicBase64Source {
    #[serde(rename = "type")]
    kind: &'static str,
    media_type: String,
    data: Arc<str>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlock<'a> {
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<AnthropicCacheControl>,
    },
    Image {
        source: AnthropicBase64Source,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<AnthropicCacheControl>,
    },
    Document {
        source: AnthropicBase64Source,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<AnthropicCacheControl>,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: Value,
    },
    ToolResult {
        tool_use_id: &'a str,
        content: &'a str,
        is_error: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<AnthropicCacheControl>,
    },
}

impl AnthropicContentBlock<'_> {
    const fn set_ephemeral_cache_control(&mut self) {
        match self {
            Self::Text { cache_control, .. }
            | Self::Image { cache_control, .. }
            | Self::Document { cache_control, .. }
            | Self::ToolResult { cache_control, .. } => {
                *cache_control = Some(AnthropicCacheControl::ephemeral());
            }
            Self::Thinking { .. } | Self::RedactedThinking { .. } | Self::ToolUse { .. } => {}
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicWireMessage<'a> {
    role: AnthropicWireRole,
    content: Vec<AnthropicContentBlock<'a>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum AnthropicThinkingMode {
    Enabled,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    kind: AnthropicThinkingMode,
    budget_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicWireTool<'a> {
    name: &'a str,
    description: &'a str,
    input_schema: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<AnthropicCacheControl>,
}

#[derive(Debug, Serialize)]
struct AnthropicMessagesRequest<'a> {
    model: &'a str,
    stream: bool,
    cache_control: AnthropicCacheControl,
    max_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<AnthropicThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    stop_sequences: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<AnthropicWireTool<'a>>,
    messages: Vec<AnthropicWireMessage<'a>>,
}

fn u64_to_u16_opt(val: u64) -> Option<u16> {
    let Ok(code) = u16::try_from(val) else {
        return None;
    };
    Some(code)
}

fn u64_to_usize_opt(val: u64) -> Option<usize> {
    let Ok(idx) = usize::try_from(val) else {
        return None;
    };
    Some(idx)
}

/// Structured mid-stream error extracted from an `event: error` or `{"error": ...}` SSE frame (`L104.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MidStreamSseError {
    /// Optional provider error code (e.g., `"rate_limit_exceeded"`, `"insufficient_quota"`).
    pub code: Option<String>,
    /// Optional provider error type (e.g., `"overloaded_error"`, `"rate_limit_error"`).
    pub error_type: Option<String>,
    /// Human-readable error message from the provider.
    pub message: String,
    /// Optional numeric HTTP-equivalent status code inside the error envelope.
    pub status: Option<u16>,
}

impl MidStreamSseError {
    fn map_error_token_to_status(token: &str) -> Option<u16> {
        match token.trim().to_ascii_lowercase().as_str() {
            "invalid_request_error" => Some(400),
            "authentication_error" => Some(401),
            "permission_error" => Some(403),
            "not_found_error" => Some(404),
            "rate_limit_error" | "rate_limit_exceeded" => Some(429),
            "overloaded_error" => Some(529),
            _ => None,
        }
    }

    fn inferred_http_status(&self) -> u16 {
        if self.is_hard_quota_exhausted() {
            return self.status.unwrap_or(429);
        }
        if let Some(status) = self.status {
            return status;
        }
        if let Some(status) = self
            .error_type
            .as_deref()
            .and_then(Self::map_error_token_to_status)
            .or_else(|| {
                self.code
                    .as_deref()
                    .and_then(Self::map_error_token_to_status)
            })
        {
            return status;
        }
        503
    }

    /// Returns `true` if this mid-stream error represents hard quota exhaustion (`0` retries).
    #[must_use]
    pub fn is_hard_quota_exhausted(&self) -> bool {
        if self.status == Some(402) {
            return true;
        }
        let combined = format!(
            "{} {} {}",
            self.code.as_deref().unwrap_or(""),
            self.error_type.as_deref().unwrap_or(""),
            self.message
        )
        .to_ascii_lowercase();
        combined.contains("insufficient_quota")
            || combined.contains("daily_token_budget_exceeded")
            || combined.contains("total_token_budget_exceeded")
            || combined.contains("credit_balance_too_low")
            || combined.contains("billing_hard_limit_reached")
            || combined.contains("quota_exceeded")
    }

    /// Returns `true` if this mid-stream error is transient / retryable via `RetryPolicy` + resumption.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        !self.is_hard_quota_exhausted()
            && !matches!(
                self.inferred_http_status(),
                400 | 401 | 403 | 404 | 410 | 422
            )
    }

    /// Formats the error as a diagnostic string preserving status/code/type tags for `RetryPolicy` classification.
    #[must_use]
    pub fn format_diagnostic(&self) -> String {
        let status_tag = self.inferred_http_status();
        let code_str = self.code.as_deref().unwrap_or("mid_stream_sse_error");
        let type_str = self.error_type.as_deref().unwrap_or("stream_error");
        format!(
            "HTTP {status_tag} mid-stream SSE error (code={code_str}, type={type_str}): {}",
            self.message
        )
    }

    /// Converts this mid-stream SSE error into a [`ChatError`].
    #[must_use]
    pub fn into_chat_error(self) -> ChatError {
        ChatError::BackendError {
            details: self.format_diagnostic(),
        }
    }
}

fn parse_error_envelope_value(
    val: &Value,
    err_val: &Value,
    event_is_error: bool,
    top_type_is_error: bool,
) -> Option<MidStreamSseError> {
    if err_val.is_null() && !event_is_error && !top_type_is_error {
        return None;
    }
    if let Some(obj) = err_val.as_object() {
        let message = obj
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("mid-stream provider error")
            .to_owned();
        let code = obj.get("code").and_then(|c| {
            c.as_str()
                .map(ToOwned::to_owned)
                .or_else(|| c.as_i64().map(|n| n.to_string()))
        });
        let error_type = obj
            .get("type")
            .or_else(|| obj.get("status"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let status = obj
            .get("code")
            .and_then(Value::as_u64)
            .or_else(|| obj.get("status").and_then(Value::as_u64))
            .and_then(u64_to_u16_opt);
        return Some(MidStreamSseError {
            code,
            error_type,
            message,
            status,
        });
    }
    if let Some(msg_str) = err_val.as_str() {
        return Some(MidStreamSseError {
            code: val
                .get("code")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            error_type: Some("stream_error".to_owned()),
            message: msg_str.to_owned(),
            status: None,
        });
    }
    None
}

/// Inspects an [`SseFrame`] for `event: error` or top-level `{"error": ...}` JSON envelopes (`L104.F.1`).
#[must_use]
pub fn extract_mid_stream_sse_error(frame: &SseFrame) -> Option<MidStreamSseError> {
    let event_is_error = frame
        .event_name()
        .is_some_and(|ev| ev.eq_ignore_ascii_case("error"));
    let trimmed = frame.data.trim();
    if trimmed.is_empty() {
        return event_is_error.then(|| MidStreamSseError {
            code: Some("sse_event_error".to_owned()),
            error_type: Some("stream_error".to_owned()),
            message: "SSE stream emitted empty event: error frame".to_owned(),
            status: None,
        });
    }

    let val = match serde_json::from_str::<Value>(trimmed) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, "Anthropic SSE frame was not JSON");
            return event_is_error.then(|| MidStreamSseError {
                code: Some("sse_event_error".to_owned()),
                error_type: Some("stream_error".to_owned()),
                message: trimmed.to_owned(),
                status: None,
            });
        }
    };
    let top_type_is_error = val
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("error"));
    if let Some(err_val) = val.get("error")
        && let Some(parsed) =
            parse_error_envelope_value(&val, err_val, event_is_error, top_type_is_error)
    {
        return Some(parsed);
    }
    if event_is_error || top_type_is_error {
        let message = val
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or(trimmed)
            .to_owned();
        let code = val
            .get("code")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        return Some(MidStreamSseError {
            code,
            error_type: Some("stream_error".to_owned()),
            message,
            status: None,
        });
    }

    None
}

/// Resolves the target URL for an `ApiProviderProtocol::AnthropicMessages` endpoint.
///
/// Appends `/v1/messages` or `/messages` strictly to the path before `?query` and `#fragment`.
#[must_use]
pub fn resolve_anthropic_messages_url(endpoint_url: &str) -> String {
    let trimmed = endpoint_url.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("anthropic")
    {
        return ANTHROPIC_MESSAGES_URL.to_owned();
    }
    let Ok(parsed) = super::parse_endpoint_url(trimmed) else {
        return String::new();
    };
    let clean_path = parsed.normalized_path();
    let target_path = if clean_path.ends_with("/v1/messages") || clean_path.ends_with("/messages") {
        clean_path
    } else if clean_path.ends_with("/v1") {
        format!("{clean_path}/messages")
    } else {
        format!("{clean_path}/v1/messages")
    };
    parsed.format_with_path(&target_path)
}

/// Serializes a [`GenerateRequest`] into an Anthropic `/v1/messages` JSON request body.
///
/// # Errors
/// Returns an error string if JSON serialization fails.
pub fn build_anthropic_messages_body(
    model_id: &str,
    req: &GenerateRequest,
) -> Result<String, String> {
    build_anthropic_messages_body_with_context(model_id, req, DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS)
}

fn expand_anthropic_user_text_segments(text: &str) -> Vec<AnthropicContentBlock<'static>> {
    let (mut segments, has_media) = parse_text_media_segments_with_resolver(
        text,
        Some(&crate::attachments::lookup_cached_blob),
    );
    if !has_media {
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![AnthropicContentBlock::Text {
                text: text.to_owned(),
                cache_control: None,
            }]
        };
    }
    super::strip_hydrated_pdf_attachment_xml(&mut segments);
    let mut blocks = Vec::new();
    for seg in segments {
        match seg {
            ParsedMediaSegment::Text(t) => {
                if !t.is_empty() {
                    blocks.push(AnthropicContentBlock::Text {
                        text: t,
                        cache_control: None,
                    });
                }
            }
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Image,
                mime_type,
                base64_data,
                ..
            } => {
                blocks.push(AnthropicContentBlock::Image {
                    source: AnthropicBase64Source {
                        kind: ANTHROPIC_SOURCE_KIND_BASE64,
                        media_type: mime_type,
                        data: base64_data,
                    },
                    cache_control: None,
                });
            }
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Document,
                mime_type,
                base64_data,
                ..
            } if mime_type.eq_ignore_ascii_case(MIME_APPLICATION_PDF) => {
                blocks.push(AnthropicContentBlock::Document {
                    source: AnthropicBase64Source {
                        kind: ANTHROPIC_SOURCE_KIND_BASE64,
                        media_type: MIME_APPLICATION_PDF.to_owned(),
                        data: base64_data,
                    },
                    cache_control: None,
                });
            }
            ParsedMediaSegment::Media {
                mime_type,
                filename,
                ..
            } => {
                let label = filename.unwrap_or(mime_type);
                blocks.push(AnthropicContentBlock::Text {
                    text: format!("[Attached media: {label}]"),
                    cache_control: None,
                });
            }
        }
    }
    blocks
}

fn push_coalesced_anthropic_message<'a>(
    wire_messages: &mut Vec<AnthropicWireMessage<'a>>,
    role: AnthropicWireRole,
    new_blocks: Vec<AnthropicContentBlock<'a>>,
) {
    if new_blocks.is_empty() {
        return;
    }
    if let Some(last) = wire_messages.last_mut()
        && last.role == role
    {
        last.content.extend(new_blocks);
        if role == AnthropicWireRole::User {
            let mut tool_results = Vec::new();
            let mut others = Vec::new();
            for blk in std::mem::take(&mut last.content) {
                if matches!(blk, AnthropicContentBlock::ToolResult { .. }) {
                    tool_results.push(blk);
                } else {
                    others.push(blk);
                }
            }
            tool_results.extend(others);
            last.content = tool_results;
        }
        return;
    }
    wire_messages.push(AnthropicWireMessage {
        role,
        content: new_blocks,
    });
}

fn build_anthropic_assistant_blocks(msg: &flm_agent::Message) -> Vec<AnthropicContentBlock<'_>> {
    let meta_opt = resolve_message_provider_meta(msg);
    let mut content_blocks = Vec::new();
    if let Some(ref meta) = meta_opt {
        for blk in meta.ordered_anthropic_blocks() {
            match blk {
                AnthropicReasoningBlock::Thinking {
                    thinking,
                    signature,
                } if !signature.is_empty() => {
                    content_blocks.push(AnthropicContentBlock::Thinking {
                        thinking,
                        signature,
                    });
                }
                AnthropicReasoningBlock::RedactedThinking { data } if !data.is_empty() => {
                    content_blocks.push(AnthropicContentBlock::RedactedThinking { data });
                }
                _ => {}
            }
        }
    }
    let has_tool_calls = msg
        .content
        .iter()
        .any(|p| matches!(p, ContentPart::ToolCall { .. }));
    for part in &msg.content {
        match part {
            ContentPart::Text(t) if !t.is_empty() => {
                let text_val = if has_tool_calls {
                    flm_agent::sdk::remote_wire::strip_xml_tool_call_blocks(t)
                } else {
                    t.clone()
                };
                if !text_val.is_empty() {
                    content_blocks.push(AnthropicContentBlock::Text {
                        text: text_val,
                        cache_control: None,
                    });
                }
            }
            ContentPart::ToolCall {
                id,
                name,
                arguments,
            } => {
                let input = crate::remote_providers::parse_tool_arguments_json_object(arguments);
                content_blocks.push(AnthropicContentBlock::ToolUse {
                    id: if id.as_str().is_empty() {
                        DEFAULT_ANTHROPIC_TOOL_USE_ID
                    } else {
                        id.as_str()
                    },
                    name: name.as_str(),
                    input,
                });
            }
            ContentPart::Reasoning(_) | ContentPart::Text(_) | ContentPart::ToolResult { .. } => {}
        }
    }
    content_blocks
}

fn collect_anthropic_messages_and_system(
    messages: &[flm_agent::Message],
) -> (Vec<&str>, Vec<AnthropicWireMessage<'_>>) {
    let mut system_parts = Vec::new();
    let mut wire_messages = Vec::new();

    for msg in messages {
        match msg.role {
            Role::System => {
                for part in &msg.content {
                    if let ContentPart::Text(t) = part
                        && !t.trim().is_empty()
                    {
                        system_parts.push(t.as_str());
                    }
                }
            }
            Role::User => {
                let mut content_blocks: Vec<AnthropicContentBlock<'_>> = Vec::new();
                for part in &msg.content {
                    if let ContentPart::Text(t) = part
                        && !t.is_empty()
                    {
                        content_blocks.extend(expand_anthropic_user_text_segments(t));
                    }
                }
                push_coalesced_anthropic_message(
                    &mut wire_messages,
                    AnthropicWireRole::User,
                    content_blocks,
                );
            }
            Role::Assistant => {
                let content_blocks = build_anthropic_assistant_blocks(msg);
                push_coalesced_anthropic_message(
                    &mut wire_messages,
                    AnthropicWireRole::Assistant,
                    content_blocks,
                );
            }
            Role::Tool => {
                let content_blocks: Vec<AnthropicContentBlock<'_>> = msg
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        ContentPart::ToolResult {
                            id,
                            output,
                            is_error,
                        } => Some(AnthropicContentBlock::ToolResult {
                            tool_use_id: id.as_str(),
                            content: output.as_str(),
                            is_error: *is_error,
                            cache_control: None,
                        }),
                        _ => None,
                    })
                    .collect();
                push_coalesced_anthropic_message(
                    &mut wire_messages,
                    AnthropicWireRole::User,
                    content_blocks,
                );
            }
        }
    }

    (system_parts, wire_messages)
}

/// Serializes a [`GenerateRequest`] into an Anthropic `/v1/messages` JSON request body with an explicit
/// `max_context` window for thinking budget calculation.
///
/// # Errors
/// Returns an error string if JSON serialization fails.
pub fn build_anthropic_messages_body_with_context(
    model_id: &str,
    req: &GenerateRequest,
    max_context: usize,
) -> Result<String, String> {
    let (system_parts, mut wire_messages) = collect_anthropic_messages_and_system(&req.messages);

    let base_max_tokens =
        req.max_tokens
            .map_or(DEFAULT_ANTHROPIC_MAX_TOKENS, |t| t.get().max(1)) as usize;
    let system = (!system_parts.is_empty()).then(|| system_parts.join(ANTHROPIC_SYSTEM_JOIN_SEP));

    let remaining_tokens = req
        .max_tokens
        .map_or(DEFAULT_GOVERNOR_REMAINING_TOKENS, |t| t.get() as usize);
    let governed_budget = compute_clamped_thinking_budget(max_context, remaining_tokens);
    let history_compatible_with_thinking = wire_messages.iter().all(|m| {
        m.role != AnthropicWireRole::Assistant
            || !m
                .content
                .iter()
                .any(|b| matches!(b, AnthropicContentBlock::ToolUse { .. }))
            || matches!(
                m.content.first(),
                Some(
                    AnthropicContentBlock::Thinking { .. }
                        | AnthropicContentBlock::RedactedThinking { .. }
                )
            )
    });
    let (max_tokens, thinking, temperature) = if req.enable_thinking == Some(true)
        && governed_budget > 0
        && history_compatible_with_thinking
    {
        let budget_tokens = governed_budget.max(MIN_ANTHROPIC_THINKING_BUDGET_TOKENS);
        (
            base_max_tokens.max(budget_tokens.saturating_add(ANTHROPIC_THINKING_HEADROOM_TOKENS)),
            Some(AnthropicThinkingConfig {
                kind: AnthropicThinkingMode::Enabled,
                budget_tokens,
            }),
            None,
        )
    } else {
        (base_max_tokens, None, Some(req.temperature))
    };

    let tool_count = req.tools.len();
    let tools: Vec<AnthropicWireTool<'_>> = req
        .tools
        .iter()
        .enumerate()
        .map(|(idx, t)| AnthropicWireTool {
            name: t.name.as_str(),
            description: t.description.as_str(),
            input_schema: sanitize_schema_for_provider(
                &t.parameters,
                ProviderSchemaTarget::Anthropic,
            ),
            cache_control: (idx + 1 == tool_count).then(AnthropicCacheControl::ephemeral),
        })
        .collect();

    if let Some(last_user_msg) = wire_messages
        .iter_mut()
        .rev()
        .find(|m| m.role == AnthropicWireRole::User)
        && let Some(last_block) = last_user_msg.content.last_mut()
    {
        last_block.set_ephemeral_cache_control();
    }

    let request = AnthropicMessagesRequest {
        model: model_id,
        stream: true,
        cache_control: AnthropicCacheControl::ephemeral(),
        max_tokens,
        system,
        thinking,
        temperature,
        stop_sequences: Vec::new(),
        tools,
        messages: wire_messages,
    };

    serde_json::to_string(&request)
        .map_err(|err| format!("failed serializing Anthropic Messages request body: {err}"))
}

/// Processes an Anthropic `/v1/messages` SSE JSON object if it matches the Anthropic event schema.
///
/// Returns `Some(true)` if the stream signaled tool/message completion and tool calls should be flushed.
pub(crate) fn try_process_anthropic_sse_value(
    val: &Value,
    tool_calls_by_index: &mut BTreeMap<usize, (String, String, String)>,
    reasoning_by_index: &mut BTreeMap<usize, AnthropicReasoningBlock>,
    truncated_by_max_tokens: &mut bool,
    events: &mut VecDeque<TokenEvent>,
) -> Option<bool> {
    let msg_type = val.get("type").and_then(Value::as_str)?;
    match msg_type {
        "message_start" => {
            *truncated_by_max_tokens = false;
            Some(false)
        }
        "ping" | "content_block_stop" => Some(false),
        "content_block_start" => {
            let idx = val
                .get("index")
                .and_then(Value::as_u64)
                .and_then(u64_to_usize_opt)?;
            if let Some(cb) = val.get("content_block") {
                match cb.get("type").and_then(Value::as_str).unwrap_or("") {
                    "tool_use" => {
                        let id = cb
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let name = cb
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let initial_args = match cb.get("input").and_then(Value::as_object) {
                            Some(m) if !m.is_empty() => Value::Object(m.clone()).to_string(),
                            _ => String::new(),
                        };
                        tool_calls_by_index.insert(idx, (id, name, initial_args));
                    }
                    "thinking" => {
                        let init_t = cb.get("thinking").and_then(Value::as_str).unwrap_or("");
                        let init_s = cb.get("signature").and_then(Value::as_str).unwrap_or("");
                        reasoning_by_index.insert(
                            idx,
                            AnthropicReasoningBlock::Thinking {
                                thinking: init_t.to_owned(),
                                signature: init_s.to_owned(),
                            },
                        );
                        if !init_t.is_empty() {
                            events.push_back(TokenEvent::Reasoning(init_t.to_owned()));
                        }
                    }
                    "redacted_thinking" => {
                        if let Some(data) = cb
                            .get("data")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            reasoning_by_index.insert(
                                idx,
                                AnthropicReasoningBlock::RedactedThinking {
                                    data: data.to_owned(),
                                },
                            );
                        }
                    }
                    "text" => {
                        if let Some(text) = cb
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            events.push_back(TokenEvent::Content(text.to_owned()));
                        }
                    }
                    _ => {}
                }
            }
            Some(false)
        }
        "content_block_delta" => {
            let idx = val
                .get("index")
                .and_then(Value::as_u64)
                .and_then(u64_to_usize_opt)?;
            if let Some(delta) = val.get("delta") {
                match delta.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text_delta" => {
                        if let Some(text) = delta
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            events.push_back(TokenEvent::Content(text.to_owned()));
                        }
                    }
                    "thinking_delta" => {
                        if let Some(t_chunk) = delta
                            .get("thinking")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            let slot = reasoning_by_index.entry(idx).or_insert_with(|| {
                                AnthropicReasoningBlock::Thinking {
                                    thinking: String::new(),
                                    signature: String::new(),
                                }
                            });
                            if let AnthropicReasoningBlock::Thinking { thinking, .. } = slot {
                                thinking.push_str(t_chunk);
                            }
                            events.push_back(TokenEvent::Reasoning(t_chunk.to_owned()));
                        }
                    }
                    "signature_delta" => {
                        if let Some(sig) = delta
                            .get("signature")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            let slot = reasoning_by_index.entry(idx).or_insert_with(|| {
                                AnthropicReasoningBlock::Thinking {
                                    thinking: String::new(),
                                    signature: String::new(),
                                }
                            });
                            if let AnthropicReasoningBlock::Thinking { signature, .. } = slot {
                                signature.push_str(sig);
                            }
                        }
                    }
                    "input_json_delta" => {
                        if let Some(partial) = delta.get("partial_json").and_then(Value::as_str) {
                            let entry = tool_calls_by_index
                                .entry(idx)
                                .or_insert_with(|| (String::new(), String::new(), String::new()));
                            entry.2.push_str(partial);
                        }
                    }
                    _ => {}
                }
            }
            Some(false)
        }
        "message_delta" => {
            let stop_reason = val
                .get("delta")
                .and_then(|d| d.get("stop_reason"))
                .and_then(Value::as_str);
            if stop_reason.is_some_and(|r| r.trim().eq_ignore_ascii_case("max_tokens")) {
                *truncated_by_max_tokens = true;
            }
            Some(stop_reason.is_some_and(|r| {
                matches!(r.trim(), "tool_use" | "end_turn" | "stop_sequence")
                    || r.trim().eq_ignore_ascii_case("max_tokens")
            }))
        }
        "message_stop" => Some(true),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use flm_agent::{Message, MessageMeta, TokenCount, ToolCallId};
    use serde_json::json;

    use super::*;
    use crate::remote_providers::{
        OutboundServerRequestItem, ProviderStreamAccumulator, ServerPrefillRole,
        build_gemini_native_body_for_model, build_openai_compatible_body_with_context,
        plan_server_batch_coalescing,
    };

    #[test]
    fn test_gemini_and_anthropic_tool_call_arguments_serialized_as_json_objects() {
        let req = GenerateRequest {
            messages: vec![
                Message::new(Role::User, "Run diagnostics"),
                Message {
                    id: crate::types::MessageId::new("m_assistant_tc"),
                    role: Role::Assistant,
                    content: vec![
                        ContentPart::ToolCall {
                            id: ToolCallId::new("call_1"),
                            name: "inspect_node".to_owned(),
                            arguments: r#"{"node":"alpha","verbose":true}"#.to_owned(),
                        },
                        ContentPart::ToolCall {
                            id: ToolCallId::new("call_2"),
                            name: "fallback_tool".to_owned(),
                            arguments: "not-a-json-object".to_owned(),
                        },
                    ],
                    meta: MessageMeta::default(),
                },
            ],
            ..GenerateRequest::default()
        };

        let gemini_body_str = build_gemini_native_body_for_model("gemini-2.5-flash", &req, 32_768)
            .expect("serialize gemini body");
        let gemini_json: Value = serde_json::from_str(&gemini_body_str).expect("parse gemini json");
        let gemini_parts = gemini_json["contents"][1]["parts"]
            .as_array()
            .expect("assistant parts array");
        assert!(gemini_parts[0]["functionCall"]["args"].is_object());
        assert_eq!(gemini_parts[0]["functionCall"]["args"]["node"], "alpha");
        assert_eq!(gemini_parts[0]["functionCall"]["args"]["verbose"], true);
        assert_eq!(gemini_parts[1]["functionCall"]["args"], json!({}));

        let anthropic_body_str =
            build_anthropic_messages_body_with_context("claude-sonnet-4-5", &req, 32_768)
                .expect("serialize anthropic body");
        let anthropic_json: Value =
            serde_json::from_str(&anthropic_body_str).expect("parse anthropic json");
        let anthropic_blocks = anthropic_json["messages"][1]["content"]
            .as_array()
            .expect("assistant content blocks");
        assert!(anthropic_blocks[0]["input"].is_object());
        assert_eq!(anthropic_blocks[0]["input"]["node"], "alpha");
        assert_eq!(anthropic_blocks[1]["input"], json!({}));
    }

    #[test]
    fn test_anthropic_thinking_enforces_max_tokens_above_budget_and_omits_temperature() {
        let req = GenerateRequest {
            messages: vec![Message::new(Role::User, "Prove invariant")],
            max_tokens: Some(TokenCount::new(2_048)),
            temperature: 0.4,
            enable_thinking: Some(true),
            ..GenerateRequest::default()
        };
        let body_str =
            build_anthropic_messages_body_with_context("claude-sonnet-4-5", &req, 65_536)
                .expect("serialize anthropic thinking body");
        let body: Value = serde_json::from_str(&body_str).expect("parse anthropic json");
        let budget = body["thinking"]["budget_tokens"]
            .as_u64()
            .expect("budget_tokens u64");
        let max_tokens = body["max_tokens"].as_u64().expect("max_tokens u64");
        assert!(
            max_tokens >= budget + 1024,
            "max_tokens ({max_tokens}) must be >= budget_tokens + 1024 ({})",
            budget + 1024
        );
        assert!(
            body.get("temperature").is_none(),
            "temperature must be omitted when Anthropic thinking is enabled"
        );
    }

    #[test]
    fn test_mid_stream_sse_error_maps_permanent_client_auth_statuses_and_openai_finish_order() {
        for (err_type, expected_status) in [
            ("invalid_request_error", 400_u16),
            ("authentication_error", 401_u16),
            ("permission_error", 403_u16),
            ("not_found_error", 404_u16),
        ] {
            let err = MidStreamSseError {
                code: None,
                error_type: Some(err_type.to_owned()),
                message: "permanent failure".to_owned(),
                status: None,
            };
            assert!(
                err.format_diagnostic()
                    .starts_with(&format!("HTTP {expected_status} "))
            );
            assert!(!err.is_retryable());
        }

        let overloaded = MidStreamSseError {
            code: None,
            error_type: Some("overloaded_error".to_owned()),
            message: "Overloaded".to_owned(),
            status: None,
        };
        assert!(overloaded.format_diagnostic().starts_with("HTTP 529 "));
        assert!(overloaded.is_retryable());

        let mut acc = ProviderStreamAccumulator::new();
        let mut events = VecDeque::new();
        acc.process_frame(
            &SseFrame {
                event: None,
                data: r#"{"choices":[{"delta":{"reasoning_content":"step1","content":"preface","tool_calls":[{"index":0,"id":"call_p1","function":{"name":"ping","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#.to_owned(),
                is_done: false,
            },
            &mut events,
        );
        assert_eq!(events.len(), 3);
        assert!(matches!(&events[0], TokenEvent::Reasoning(r) if r == "step1"));
        assert!(matches!(&events[1], TokenEvent::Content(c) if c == "preface"));
        assert!(
            matches!(&events[2], TokenEvent::Content(c) if c.contains("<tool_call>") && c.contains("call_p1"))
        );

        let plans = plan_server_batch_coalescing(&[
            OutboundServerRequestItem {
                request_id: "r1".to_owned(),
                endpoint_url: "https://api.openai.com/v1/chat/completions".to_owned(),
                remote_model_id: "gpt-4o".to_owned(),
                messages: vec![Message::new(Role::User, "Distinct prompt A")],
            },
            OutboundServerRequestItem {
                request_id: "r2".to_owned(),
                endpoint_url: "https://api.openai.com/v1/chat/completions".to_owned(),
                remote_model_id: "gpt-4o".to_owned(),
                messages: vec![Message::new(Role::User, "Distinct prompt B")],
            },
        ]);
        assert_eq!(plans[0].shared_prefix_messages, 0);
        assert_eq!(plans[0].role, ServerPrefillRole::Standalone);
        assert_eq!(plans[1].role, ServerPrefillRole::Standalone);
    }

    #[test]
    fn test_anthropic_ephemeral_cache_control_and_openai_prompt_cache_key() {
        let req = GenerateRequest {
            messages: vec![
                Message::new(Role::System, "System instruction"),
                Message::new(Role::User, "First turn"),
            ],
            session_id: Some(flm_agent::types::SessionId::new("sess_cache_123")),
            max_tokens: Some(TokenCount::new(1024)),
            tools: vec![
                flm_agent::ToolSpec::new(
                    flm_agent::ToolName::new("tool_a"),
                    "first tool",
                    json!({"type": "object"}),
                ),
                flm_agent::ToolSpec::new(
                    flm_agent::ToolName::new("tool_b"),
                    "second tool",
                    json!({"type": "object"}),
                ),
            ],
            ..GenerateRequest::default()
        };

        let anthropic_str =
            build_anthropic_messages_body_with_context("claude-sonnet-4-5", &req, 32_768)
                .expect("anthropic body");
        let anthropic_json: Value = serde_json::from_str(&anthropic_str).expect("parse anthropic");
        assert_eq!(
            anthropic_json["cache_control"],
            json!({ "type": "ephemeral" })
        );
        assert!(anthropic_json["tools"][0].get("cache_control").is_none());
        assert_eq!(
            anthropic_json["tools"][1]["cache_control"],
            json!({ "type": "ephemeral" })
        );
        assert_eq!(
            anthropic_json["messages"][0]["content"][0]["cache_control"],
            json!({ "type": "ephemeral" })
        );

        let gpt5_str =
            build_openai_compatible_body_with_context("gpt-5", &req, 32_768).expect("gpt-5 body");
        let gpt5_json: Value = serde_json::from_str(&gpt5_str).expect("parse gpt-5");
        assert!(
            gpt5_json.get("prompt_cache_key").is_none(),
            "cloud OpenAI request must omit non-standard prompt_cache_key"
        );
        assert_eq!(gpt5_json["max_completion_tokens"], json!(1024));
        assert!(gpt5_json.get("max_tokens").is_none());
        assert!(gpt5_json.get("temperature").is_none());

        let serve_str = build_openai_compatible_body_with_context("edge0-35b-qwen3", &req, 32_768)
            .expect("flm-serve body");
        let serve_json: Value = serde_json::from_str(&serve_str).expect("parse flm-serve");
        assert_eq!(serve_json["prompt_cache_key"], json!("sess_cache_123"));
    }
}

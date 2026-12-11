//! Protocol request builders and SSE frame parsers for [`super::remote_backend::SdkRemoteBackend`]
//! (`OpenAiCompatible`, `GeminiNative`, and `AnthropicMessages`).

mod builders;
pub mod markdown_scan;
pub mod multimodal;

use std::collections::BTreeMap;

use builders::{build_anthropic_body, build_gemini_body, build_openai_body};
pub use markdown_scan::scan_markdown_safe_xml_tool_calls;
pub use multimodal::{
    MAX_BASE64_CACHE_BYTES, MAX_BASE64_CACHE_ENTRIES, MIME_APPLICATION_PDF, MediaBlobResolver,
    ParsedMediaKind, ParsedMediaSegment, get_or_encode_cached_media_base64,
    lookup_cached_media_base64, messages_contain_media_markers, openai_audio_format_from_mime,
    parse_text_media_segments_with_resolver,
};
use multimodal::{
    upgrade_anthropic_body_with_media, upgrade_gemini_body_with_media,
    upgrade_openai_body_with_media,
};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    models::{RemoteModelSpec, RemoteProtocol},
    remote_wire_types::SseToolCallPayload,
};
use crate::{
    backend::{GenerateRequest, TokenEvent},
    types::{AnthropicReasoningBlock, GeminiCallThoughtSignature, ProviderReasoningMeta},
};

const HEADER_ANTHROPIC_KEY: &str = "x-api-key";
const HEADER_ANTHROPIC_VERSION: &str = "anthropic-version";
const ANTHROPIC_VERSION_2023_06_01: &str = "2023-06-01";
const HEADER_GOOGLE_API_KEY: &str = "x-goog-api-key";
pub(super) const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 4096;
const SSE_DONE_SENTINEL: &str = "[DONE]";
const ANTHROPIC_EVENT_MESSAGE_STOP: &str = "message_stop";
const ANTHROPIC_EVENT_MESSAGE: &str = "message";
pub(super) const ROLE_USER: &str = "user";
pub(super) const ROLE_MODEL: &str = "model";
pub(super) const ROLE_ASSISTANT: &str = "assistant";

/// Returns `true` when `model_id` identifies an `OpenAI` reasoning model (`o1*`, `o3*`, `o4*`, `gpt-5*`).
///
/// Supports `OpenRouter` `openai/<slug>:<variant>` identifiers while rejecting non-`OpenAI` namespaces.
#[must_use]
pub fn is_openai_reasoning_model_slug(model_id: &str) -> bool {
    let trimmed = model_id.trim();
    let without_custom = super::strip_custom_model_prefix(trimmed).trim();
    let model_segment = if let Some((ns, rest)) = without_custom.split_once('/') {
        if !ns.trim().eq_ignore_ascii_case("openai") {
            return false;
        }
        rest.trim()
    } else {
        without_custom
    };
    let bare = model_segment
        .split(':')
        .next()
        .unwrap_or(model_segment)
        .trim()
        .to_ascii_lowercase();
    bare == "o1"
        || bare.starts_with("o1-")
        || bare.starts_with("o1_")
        || bare == "o3"
        || bare.starts_with("o3-")
        || bare.starts_with("o3_")
        || bare == "o4"
        || bare.starts_with("o4-")
        || bare.starts_with("o4_")
        || bare == "gpt-5"
        || bare.starts_with("gpt-5-")
        || bare.starts_with("gpt-5.")
        || bare.starts_with("gpt-5_")
}

/// Returns `true` when `model_id` identifies a known Google Gemini thinking-capable family
/// (`gemini-2.5*`, `gemini-3*`, or `*-thinking*`).
#[must_use]
pub fn is_gemini_thinking_capable_slug(model_id: &str) -> bool {
    let bare = model_id
        .trim()
        .trim_start_matches("models/")
        .rsplit('/')
        .next()
        .unwrap_or(model_id)
        .split(':')
        .next()
        .unwrap_or(model_id)
        .trim()
        .to_ascii_lowercase();
    bare.starts_with("gemini-2.5") || bare.starts_with("gemini-3") || bare.contains("-thinking")
}

/// Returns `true` when `model_id` identifies a Google Gemini model where `thinkingBudget: 0` is invalid
/// (`gemini-2.5-pro*`, `gemini-3*`, or `-pro` thinking-capable Gemini variants).
#[must_use]
pub fn is_gemini_thinking_mandatory_slug(model_id: &str) -> bool {
    let bare = model_id
        .trim()
        .trim_start_matches("models/")
        .rsplit('/')
        .next()
        .unwrap_or(model_id)
        .split(':')
        .next()
        .unwrap_or(model_id)
        .trim()
        .to_ascii_lowercase();
    bare.starts_with("gemini-2.5-pro")
        || bare.starts_with("gemini-3")
        || (is_gemini_thinking_capable_slug(&bare) && bare.contains("-pro"))
}

/// Strips `<tool_call>{...}</tool_call>` XML blocks from `text`.
///
/// Preserves inline backtick spans, Markdown fenced code blocks, and unclosed `<tool_call>` prose.
#[must_use]
pub fn strip_xml_tool_call_blocks(text: &str) -> String {
    scan_markdown_safe_xml_tool_calls(text, false, None)
        .trim()
        .to_owned()
}

/// Strips `<tool_response>...</tool_response>` XML framing from a tool result string when sending
/// native `role: "tool"` messages to `OpenAI`-compatible APIs.
#[must_use]
pub fn strip_xml_tool_response_wrapper(raw: &str) -> String {
    const OPEN: &str = "<tool_response>";
    const CLOSE: &str = "</tool_response>";
    let trimmed = raw.trim();
    let Some(inner) = trimmed
        .strip_prefix(OPEN)
        .and_then(|s| s.strip_suffix(CLOSE))
        .map(str::trim)
    else {
        return raw.to_owned();
    };
    match serde_json::from_str::<Value>(inner) {
        Ok(Value::Object(map)) if map.contains_key("id") => {
            if let Some(out_val) = map.get("output") {
                return match out_val {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
            }
        }
        Ok(_) => {}
        Err(err) => {
            tracing::trace!(error = %err, "tool_response inner body was raw non-JSON text");
        }
    }
    inner.to_owned()
}

fn empty_json_object() -> Value {
    Value::Object(serde_json::Map::new())
}

pub(super) fn parse_json_args_or_empty(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw.trim()) {
        Ok(v) if v.is_object() => v,
        Ok(_non_obj) => empty_json_object(),
        Err(err) => {
            tracing::debug!(
                error = %err,
                "invalid tool call JSON arguments; defaulting to empty object"
            );
            empty_json_object()
        }
    }
}

async fn send_sse_event(tx: &mpsc::Sender<TokenEvent>, event: TokenEvent) {
    if let Err(err) = tx.send(event).await {
        tracing::trace!(error = %err, "SSE receiver closed");
    }
}

fn serialize_sse_tool_call(id: Option<&str>, name: &str, arguments: Value) -> String {
    let clean_id = id.map(str::trim).filter(|s| !s.is_empty());
    match serde_json::to_string(&SseToolCallPayload {
        id: clean_id,
        name,
        arguments,
    }) {
        Ok(json_str) => json_str,
        Err(err) => {
            tracing::error!(error = %err, "failed serializing SSE tool_call payload");
            String::from("{}")
        }
    }
}

fn parse_strict_sse_tool_args(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(empty_json_object());
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(v) if v.is_object() => Some(v),
        Ok(_non_obj) => {
            tracing::warn!("SSE tool call arguments parsed as non-object JSON; flagging malformed");
            None
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "SSE tool call JSON arguments truncated or invalid; flagging malformed instead of {{}}"
            );
            None
        }
    }
}

/// Formats an explicitly unparseable `<tool_call>` XML tag so `parse_tool_calls_outcome` records
/// [`crate::parser::MalformedToolCallReason::UnparseableArguments`] instead of executing `{}`.
#[must_use]
pub fn format_malformed_tool_call_tag(id: Option<&str>, name: &str) -> String {
    let clean_name = match serde_json::to_string(name) {
        Ok(s) => s,
        Err(err) => {
            tracing::trace!(error = %err, "escaping tool name fallback");
            format!("\"{name}\"")
        }
    };
    if let Some(cid) = id.map(str::trim).filter(|s| !s.is_empty())
        && let Ok(clean_id) = serde_json::to_string(cid)
    {
        return format!(
            "<tool_call>{{\"id\":{clean_id},\"name\":{clean_name},\"arguments\":<<<UNPARSEABLE_SSE_ARGS>>>}}</tool_call>"
        );
    }
    format!(
        "<tool_call>{{\"name\":{clean_name},\"arguments\":<<<UNPARSEABLE_SSE_ARGS>>>}}</tool_call>"
    )
}

#[derive(Debug)]
enum AnthropicStreamingSlot {
    Thinking { thinking: String, signature: String },
    Redacted { data: String },
}

/// Partially accumulated streaming tool call from SSE deltas.
#[derive(Debug, Default)]
pub struct AccumulatedToolCall {
    /// Tool call ID.
    pub id: String,
    /// Tool function name.
    pub name: String,
    /// Raw JSON arguments buffer.
    pub arguments: String,
    /// Whether the enclosing stream terminated due to token-limit cutoff (`max_tokens` / `length` / `MAX_TOKENS`).
    pub truncated_by_max_tokens: bool,
}

/// Mutable per-stream state tracking partial tool calls and signed/redacted reasoning blocks.
#[derive(Debug, Default)]
pub struct SdkStreamMetadataTracker {
    anthropic_by_index: BTreeMap<usize, AnthropicStreamingSlot>,
    next_gemini_call_index: usize,
    saw_any_frame: bool,
    saw_completion_signal: bool,
    truncated_by_max_tokens: bool,
    meta: ProviderReasoningMeta,
}

impl SdkStreamMetadataTracker {
    /// Returns `true` when at least one non-empty SSE `data:` frame was received.
    #[must_use]
    pub const fn saw_any_frame(&self) -> bool {
        self.saw_any_frame
    }

    /// Returns `true` when the stream observed an explicit protocol completion marker.
    ///
    /// Recognized markers: `[DONE]`, Anthropic `message_stop` / `stop_reason`, Gemini `finishReason`, or `OpenAI` `finish_reason`.
    #[must_use]
    pub const fn saw_completion_signal(&self) -> bool {
        self.saw_completion_signal
    }

    /// Returns `true` when the stream hit a token-limit cutoff (`max_tokens`, `length`, or `MAX_TOKENS`).
    #[must_use]
    pub const fn truncated_by_max_tokens(&self) -> bool {
        self.truncated_by_max_tokens
    }

    /// Resets per-attempt stream completion and token-cutoff flags when starting a fresh stream.
    pub const fn reset_for_new_stream(&mut self) {
        self.saw_any_frame = false;
        self.saw_completion_signal = false;
        self.truncated_by_max_tokens = false;
    }

    /// Finalizes and extracts any captured [`ProviderReasoningMeta`].
    #[must_use]
    pub fn into_provider_meta(mut self) -> ProviderReasoningMeta {
        for (_idx, slot) in self.anthropic_by_index {
            match slot {
                AnthropicStreamingSlot::Thinking {
                    thinking,
                    signature,
                } if !signature.is_empty() => {
                    self.meta
                        .anthropic_reasoning_blocks
                        .push(AnthropicReasoningBlock::Thinking {
                            thinking,
                            signature,
                        });
                }
                AnthropicStreamingSlot::Redacted { data } if !data.is_empty() => {
                    self.meta
                        .anthropic_reasoning_blocks
                        .push(AnthropicReasoningBlock::RedactedThinking { data });
                }
                _ => {}
            }
        }
        self.meta
    }
}

/// Flushes all accumulated streaming tool calls as canonical `<tool_call>` blocks onto `tx`.
pub async fn flush_accumulated_tool_calls(
    pending: &mut BTreeMap<usize, AccumulatedToolCall>,
    tx: &mpsc::Sender<TokenEvent>,
) {
    for (_idx, call) in std::mem::take(pending) {
        let trimmed_name = call.name.trim();
        if !trimmed_name.is_empty() {
            let tag = if call.truncated_by_max_tokens {
                tracing::warn!(
                    tool = trimmed_name,
                    "SSE stream hit max_tokens limit; flagging buffered tool call malformed instead of {{}}"
                );
                format_malformed_tool_call_tag(Some(call.id.as_str()), trimmed_name)
            } else {
                match parse_strict_sse_tool_args(&call.arguments) {
                    Some(valid_obj) => {
                        let payload = serialize_sse_tool_call(
                            Some(call.id.as_str()),
                            trimmed_name,
                            valid_obj,
                        );
                        format!("<tool_call>{payload}</tool_call>")
                    }
                    None => format_malformed_tool_call_tag(Some(call.id.as_str()), trimmed_name),
                }
            };
            send_sse_event(tx, TokenEvent::Content(tag)).await;
        }
    }
}

/// Outcome of parsing a single SSE `data:` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseFrameOutcome {
    /// Continue consuming subsequent SSE frames.
    Continue,
    /// Terminal stop event (`[DONE]` or Anthropic `message_stop`) received; close stream immediately.
    StreamFinished,
}

fn parse_sse_index(val: &Value) -> usize {
    match val.get("index").and_then(Value::as_u64) {
        Some(raw) => match usize::try_from(raw).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        None => 0,
    }
}

/// Parses one SSE `data:` JSON payload according to `protocol` and emits [`TokenEvent`]s onto `tx`.
///
/// # Errors
/// Returns an error string if the SSE frame contains a mid-stream provider error object.
pub async fn emit_events_from_data_line(
    protocol: RemoteProtocol,
    data_str: &str,
    pending_tool_calls: &mut BTreeMap<usize, AccumulatedToolCall>,
    tx: &mpsc::Sender<TokenEvent>,
) -> Result<SseFrameOutcome, String> {
    let mut dummy_tracker = SdkStreamMetadataTracker::default();
    emit_events_from_data_line_tracked(
        protocol,
        data_str,
        pending_tool_calls,
        &mut dummy_tracker,
        tx,
    )
    .await
}

/// Parses one SSE `data:` JSON payload while capturing signed/redacted provider metadata in `tracker`.
///
/// # Errors
/// Returns an error string if the SSE frame contains a mid-stream provider error object or malformed JSON.
pub async fn emit_events_from_data_line_tracked(
    protocol: RemoteProtocol,
    data_str: &str,
    pending_tool_calls: &mut BTreeMap<usize, AccumulatedToolCall>,
    tracker: &mut SdkStreamMetadataTracker,
    tx: &mpsc::Sender<TokenEvent>,
) -> Result<SseFrameOutcome, String> {
    if data_str.is_empty() {
        return Ok(SseFrameOutcome::Continue);
    }
    if data_str == SSE_DONE_SENTINEL {
        tracker.saw_any_frame = true;
        tracker.saw_completion_signal = true;
        return Ok(SseFrameOutcome::StreamFinished);
    }
    let val: Value = serde_json::from_str(data_str)
        .map_err(|err| format!("malformed JSON in SSE data frame: {err}"))?;
    tracker.saw_any_frame = true;
    if let Some(err_obj) = val.get("error") {
        let msg = err_obj
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| err_obj.to_string(), ToOwned::to_owned);
        return Err(msg);
    }

    let outcome = match protocol {
        RemoteProtocol::GeminiNative => {
            emit_gemini_sse_events(&val, pending_tool_calls, tracker, tx).await;
            SseFrameOutcome::Continue
        }
        RemoteProtocol::AnthropicMessages => {
            emit_anthropic_sse_events(&val, pending_tool_calls, tracker, tx).await
        }
        RemoteProtocol::OpenAiCompatible | RemoteProtocol::Auto => {
            emit_openai_sse_events(&val, pending_tool_calls, tracker, tx).await;
            SseFrameOutcome::Continue
        }
    };
    if tracker.truncated_by_max_tokens {
        for call in pending_tool_calls.values_mut() {
            call.truncated_by_max_tokens = true;
        }
    }
    Ok(outcome)
}

fn extract_gemini_thought_signature(part: &Value) -> Option<String> {
    part.get("thoughtSignature")
        .or_else(|| part.get("thought_signature"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

async fn emit_gemini_sse_events(
    val: &Value,
    pending_tool_calls: &mut BTreeMap<usize, AccumulatedToolCall>,
    tracker: &mut SdkStreamMetadataTracker,
    tx: &mpsc::Sender<TokenEvent>,
) {
    let Some(candidates) = val.get("candidates").and_then(Value::as_array) else {
        return;
    };
    let mut saw_finish_reason = false;
    for cand in candidates {
        if let Some(reason) = cand
            .get("finishReason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|r| !r.is_empty())
        {
            saw_finish_reason = true;
            if reason.eq_ignore_ascii_case("max_tokens") {
                tracker.truncated_by_max_tokens = true;
            }
        }
        let Some(parts) = cand
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for part in parts {
            let is_thought = part.get("thought").and_then(Value::as_bool) == Some(true);
            let sig_opt = extract_gemini_thought_signature(part);
            if is_thought && let Some(ref sig) = sig_opt {
                tracker.meta.gemini_thought_signature = Some(sig.clone());
            }
            if let Some(text) = part.get("text").and_then(Value::as_str)
                && !text.is_empty()
            {
                let ev = if is_thought {
                    TokenEvent::Reasoning(text.to_owned())
                } else {
                    TokenEvent::Content(text.to_owned())
                };
                send_sse_event(tx, ev).await;
            }
            if let Some(fc) = part.get("functionCall")
                && let Some(name) = fc.get("name").and_then(Value::as_str)
            {
                let call_idx = tracker.next_gemini_call_index;
                tracker.next_gemini_call_index = tracker.next_gemini_call_index.saturating_add(1);
                if let Some(sig) = sig_opt {
                    tracker
                        .meta
                        .gemini_call_thought_signatures
                        .push(GeminiCallThoughtSignature {
                            call_id: None,
                            tool_name: name.to_owned(),
                            call_index: call_idx,
                            thought_signature: sig,
                        });
                }
                let args = fc.get("args").cloned().unwrap_or_else(empty_json_object);
                pending_tool_calls.insert(
                    call_idx,
                    AccumulatedToolCall {
                        id: String::new(),
                        name: name.to_owned(),
                        arguments: args.to_string(),
                        truncated_by_max_tokens: tracker.truncated_by_max_tokens,
                    },
                );
            }
        }
    }
    if saw_finish_reason {
        tracker.saw_completion_signal = true;
        if tracker.truncated_by_max_tokens {
            for call in pending_tool_calls.values_mut() {
                call.truncated_by_max_tokens = true;
            }
        }
        if !pending_tool_calls.is_empty() {
            flush_accumulated_tool_calls(pending_tool_calls, tx).await;
        }
    }
}

async fn emit_anthropic_message_blocks(
    blocks: &[Value],
    pending_tool_calls: &mut BTreeMap<usize, AccumulatedToolCall>,
    tracker: &mut SdkStreamMetadataTracker,
    tx: &mpsc::Sender<TokenEvent>,
) {
    for (idx, block) in blocks.iter().enumerate() {
        match block.get("type").and_then(Value::as_str).unwrap_or("") {
            "text" => {
                if let Some(t) = block
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    send_sse_event(tx, TokenEvent::Content(t.to_owned())).await;
                }
            }
            "thinking" => {
                let t_str = block.get("thinking").and_then(Value::as_str).unwrap_or("");
                let sig_str = block.get("signature").and_then(Value::as_str).unwrap_or("");
                if !sig_str.is_empty() {
                    tracker.anthropic_by_index.insert(
                        idx,
                        AnthropicStreamingSlot::Thinking {
                            thinking: t_str.to_owned(),
                            signature: sig_str.to_owned(),
                        },
                    );
                }
                if !t_str.is_empty() {
                    send_sse_event(tx, TokenEvent::Reasoning(t_str.to_owned())).await;
                }
            }
            "redacted_thinking" => {
                if let Some(data) = block
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    tracker.anthropic_by_index.insert(
                        idx,
                        AnthropicStreamingSlot::Redacted {
                            data: data.to_owned(),
                        },
                    );
                }
            }
            "tool_use" => {
                if let Some(name) = block.get("name").and_then(Value::as_str) {
                    let entry = pending_tool_calls.entry(idx).or_default();
                    name.clone_into(&mut entry.name);
                    if let Some(id) = block.get("id").and_then(Value::as_str) {
                        id.clone_into(&mut entry.id);
                    }
                    if let Some(input_val) = block.get("input") {
                        entry.arguments = input_val.to_string();
                    }
                }
            }
            _ => {}
        }
    }
}

async fn emit_anthropic_sse_events(
    val: &Value,
    pending_tool_calls: &mut BTreeMap<usize, AccumulatedToolCall>,
    tracker: &mut SdkStreamMetadataTracker,
    tx: &mpsc::Sender<TokenEvent>,
) -> SseFrameOutcome {
    let event_type = val.get("type").and_then(Value::as_str).unwrap_or("");
    if event_type == "message_start" {
        tracker.truncated_by_max_tokens = false;
    }
    if event_type == ANTHROPIC_EVENT_MESSAGE_STOP {
        tracker.saw_completion_signal = true;
        return SseFrameOutcome::StreamFinished;
    }
    if event_type == ANTHROPIC_EVENT_MESSAGE
        && let Some(blocks) = val.get("content").and_then(Value::as_array)
    {
        tracker.saw_completion_signal = true;
        if val
            .get("stop_reason")
            .and_then(Value::as_str)
            .is_some_and(|r| r.trim().eq_ignore_ascii_case("max_tokens"))
        {
            tracker.truncated_by_max_tokens = true;
        }
        emit_anthropic_message_blocks(blocks, pending_tool_calls, tracker, tx).await;
        return SseFrameOutcome::Continue;
    }
    if event_type == "message_delta"
        && let Some(reason) = val
            .get("delta")
            .and_then(|d| d.get("stop_reason"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|r| !r.is_empty())
    {
        tracker.saw_completion_signal = true;
        if reason.eq_ignore_ascii_case("max_tokens") {
            tracker.truncated_by_max_tokens = true;
        }
    }
    let idx = parse_sse_index(val);
    if let Some(delta) = val.get("delta") {
        match delta.get("type").and_then(Value::as_str).unwrap_or("") {
            "text_delta" => {
                if let Some(t) = delta
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    send_sse_event(tx, TokenEvent::Content(t.to_owned())).await;
                }
            }
            "thinking_delta" => {
                if let Some(t) = delta
                    .get("thinking")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let slot = tracker.anthropic_by_index.entry(idx).or_insert_with(|| {
                        AnthropicStreamingSlot::Thinking {
                            thinking: String::new(),
                            signature: String::new(),
                        }
                    });
                    if let AnthropicStreamingSlot::Thinking { thinking, .. } = slot {
                        thinking.push_str(t);
                    }
                    send_sse_event(tx, TokenEvent::Reasoning(t.to_owned())).await;
                }
            }
            "signature_delta" => {
                if let Some(sig) = delta
                    .get("signature")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let slot = tracker.anthropic_by_index.entry(idx).or_insert_with(|| {
                        AnthropicStreamingSlot::Thinking {
                            thinking: String::new(),
                            signature: String::new(),
                        }
                    });
                    if let AnthropicStreamingSlot::Thinking { signature, .. } = slot {
                        signature.push_str(sig);
                    }
                }
            }
            "input_json_delta" => {
                if let Some(partial) = delta.get("partial_json").and_then(Value::as_str) {
                    pending_tool_calls
                        .entry(idx)
                        .or_default()
                        .arguments
                        .push_str(partial);
                }
            }
            _ => {}
        }
    } else if event_type == "content_block_start"
        && let Some(cb) = val.get("content_block")
    {
        match cb.get("type").and_then(Value::as_str).unwrap_or("") {
            "tool_use" => {
                if let Some(name) = cb.get("name").and_then(Value::as_str) {
                    let entry = pending_tool_calls.entry(idx).or_default();
                    name.clone_into(&mut entry.name);
                    if let Some(id) = cb.get("id").and_then(Value::as_str) {
                        id.clone_into(&mut entry.id);
                    }
                    if let Some(obj) = cb
                        .get("input")
                        .and_then(Value::as_object)
                        .filter(|o| !o.is_empty())
                    {
                        entry.arguments = Value::Object(obj.clone()).to_string();
                    }
                }
            }
            "thinking" => {
                let init_t = cb.get("thinking").and_then(Value::as_str).unwrap_or("");
                let init_s = cb.get("signature").and_then(Value::as_str).unwrap_or("");
                tracker.anthropic_by_index.insert(
                    idx,
                    AnthropicStreamingSlot::Thinking {
                        thinking: init_t.to_owned(),
                        signature: init_s.to_owned(),
                    },
                );
                if !init_t.is_empty() {
                    send_sse_event(tx, TokenEvent::Reasoning(init_t.to_owned())).await;
                }
            }
            "redacted_thinking" => {
                if let Some(data) = cb
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    tracker.anthropic_by_index.insert(
                        idx,
                        AnthropicStreamingSlot::Redacted {
                            data: data.to_owned(),
                        },
                    );
                }
            }
            _ => {}
        }
    }
    SseFrameOutcome::Continue
}

async fn emit_openai_sse_events(
    val: &Value,
    pending_tool_calls: &mut BTreeMap<usize, AccumulatedToolCall>,
    tracker: &mut SdkStreamMetadataTracker,
    tx: &mpsc::Sender<TokenEvent>,
) {
    let Some(choices) = val.get("choices").and_then(Value::as_array) else {
        return;
    };
    for choice in choices {
        if let Some(reason) = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|r| !r.is_empty())
        {
            tracker.saw_completion_signal = true;
            if reason.eq_ignore_ascii_case("length") || reason.eq_ignore_ascii_case("max_tokens") {
                tracker.truncated_by_max_tokens = true;
            }
        }
        if let Some(delta) = choice.get("delta") {
            if let Some(r) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("thinking"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                send_sse_event(tx, TokenEvent::Reasoning(r.to_owned())).await;
            }
            if let Some(c) = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                send_sse_event(tx, TokenEvent::Content(c.to_owned())).await;
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    let entry = pending_tool_calls.entry(parse_sse_index(tc)).or_default();
                    let has_non_empty_id = if let Some(id) = tc.get("id").and_then(Value::as_str)
                        && !id.is_empty()
                    {
                        id.clone_into(&mut entry.id);
                        true
                    } else {
                        false
                    };
                    if let Some(func) = tc.get("function") {
                        if let Some(name) = func.get("name").and_then(Value::as_str) {
                            if has_non_empty_id {
                                if !name.is_empty() {
                                    name.clone_into(&mut entry.name);
                                }
                            } else {
                                entry.name.push_str(name);
                            }
                        }
                        if let Some(args_chunk) = func.get("arguments").and_then(Value::as_str) {
                            entry.arguments.push_str(args_chunk);
                        }
                    }
                }
            }
        } else if let Some(msg) = choice.get("message") {
            tracker.saw_completion_signal = true;
            if let Some(c) = msg
                .get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                send_sse_event(tx, TokenEvent::Content(c.to_owned())).await;
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                for (idx, tc) in tcs.iter().enumerate() {
                    if let Some(func) = tc.get("function")
                        && let Some(name) = func.get("name").and_then(Value::as_str)
                    {
                        let entry = pending_tool_calls.entry(idx).or_default();
                        if let Some(id) = tc.get("id").and_then(Value::as_str) {
                            id.clone_into(&mut entry.id);
                        }
                        name.clone_into(&mut entry.name);
                        func.get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}")
                            .clone_into(&mut entry.arguments);
                    }
                }
            }
        }
    }
}

/// Builds `(target_url, headers, body_json)` for a remote generation request.
///
/// # Errors
/// Returns an error string if serializing the JSON payload fails.
pub fn build_remote_request_payload(
    spec: &RemoteModelSpec,
    protocol: RemoteProtocol,
    api_key: Option<&str>,
    req: &GenerateRequest,
) -> Result<(String, BTreeMap<String, String>, String), String> {
    let mut headers = spec.headers.clone();
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        match protocol {
            RemoteProtocol::AnthropicMessages => {
                headers.insert(HEADER_ANTHROPIC_KEY.to_owned(), key.to_owned());
                headers.insert(
                    HEADER_ANTHROPIC_VERSION.to_owned(),
                    ANTHROPIC_VERSION_2023_06_01.to_owned(),
                );
            }
            RemoteProtocol::GeminiNative => {
                headers.insert(HEADER_GOOGLE_API_KEY.to_owned(), key.to_owned());
            }
            RemoteProtocol::OpenAiCompatible | RemoteProtocol::Auto => {
                headers.insert("Authorization".to_owned(), format!("Bearer {key}"));
            }
        }
    } else if protocol == RemoteProtocol::AnthropicMessages {
        headers.insert(
            HEADER_ANTHROPIC_VERSION.to_owned(),
            ANTHROPIC_VERSION_2023_06_01.to_owned(),
        );
    }

    let url = resolve_protocol_url(protocol, &spec.endpoint_url, &spec.model_id);
    let has_media = messages_contain_media_markers(&req.messages);
    let body_json = match (protocol, has_media) {
        (RemoteProtocol::GeminiNative, false) => {
            serde_json::to_string(&build_gemini_body(spec, req))
        }
        (RemoteProtocol::GeminiNative, true) => serde_json::to_string(
            &upgrade_gemini_body_with_media(build_gemini_body(spec, req)),
        ),
        (RemoteProtocol::AnthropicMessages, false) => {
            serde_json::to_string(&build_anthropic_body(spec, req))
        }
        (RemoteProtocol::AnthropicMessages, true) => serde_json::to_string(
            &upgrade_anthropic_body_with_media(build_anthropic_body(spec, req)),
        ),
        (RemoteProtocol::OpenAiCompatible | RemoteProtocol::Auto, false) => {
            serde_json::to_string(&build_openai_body(spec, req))
        }
        (RemoteProtocol::OpenAiCompatible | RemoteProtocol::Auto, true) => serde_json::to_string(
            &upgrade_openai_body_with_media(build_openai_body(spec, req)),
        ),
    }
    .map_err(|e| format!("failed serializing request JSON: {e}"))?;
    Ok((url, headers, body_json))
}

fn resolve_protocol_url(protocol: RemoteProtocol, endpoint_url: &str, model_id: &str) -> String {
    let trimmed = endpoint_url.trim().trim_end_matches('/');
    match protocol {
        RemoteProtocol::GeminiNative => {
            let clean = model_id.trim().trim_start_matches("models/");
            if trimmed.contains(":streamGenerateContent") {
                if trimmed.contains("alt=sse") {
                    trimmed.to_owned()
                } else if trimmed.contains('?') {
                    format!("{trimmed}&alt=sse")
                } else {
                    format!("{trimmed}?alt=sse")
                }
            } else if trimmed.ends_with("/v1beta") || trimmed.ends_with("/v1") {
                format!("{trimmed}/models/{clean}:streamGenerateContent?alt=sse")
            } else if trimmed.ends_with("/models") {
                format!("{trimmed}/{clean}:streamGenerateContent?alt=sse")
            } else {
                format!("{trimmed}/v1beta/models/{clean}:streamGenerateContent?alt=sse")
            }
        }
        RemoteProtocol::AnthropicMessages => {
            if trimmed.ends_with("/v1/messages") || trimmed.ends_with("/messages") {
                trimmed.to_owned()
            } else if trimmed.ends_with("/v1") {
                format!("{trimmed}/messages")
            } else {
                format!("{trimmed}/v1/messages")
            }
        }
        RemoteProtocol::OpenAiCompatible | RemoteProtocol::Auto => {
            if trimmed.ends_with("/chat/completions") {
                trimmed.to_owned()
            } else if trimmed.ends_with("/v1") || trimmed.ends_with("/openai") {
                format!("{trimmed}/chat/completions")
            } else {
                format!("{trimmed}/v1/chat/completions")
            }
        }
    }
}

#[cfg(test)]
mod sse_tool_delta_tests {
    use std::collections::BTreeMap;

    use tokio::sync::mpsc;

    use super::{AccumulatedToolCall, SdkStreamMetadataTracker, emit_openai_sse_events};

    #[tokio::test]
    async fn repeated_header_id_overwrites_name_while_absent_id_appends_split_name() {
        let (tx, _rx) = mpsc::channel(16);
        let mut pending: BTreeMap<usize, AccumulatedToolCall> = BTreeMap::new();
        let mut tracker = SdkStreamMetadataTracker::default();

        for args_frag in ["{\"", "path", "\":\"france_capital.txt\"}"] {
            let raw = format!(
                r#"{{"choices":[{{"index":0,"delta":{{"tool_calls":[{{"index":0,"id":"call_0","type":"function","function":{{"name":"write_file","arguments":{args_frag:?}}}}}]}}}}]}}"#
            );
            let val: serde_json::Value = serde_json::from_str(&raw).expect("valid chunk json");
            emit_openai_sse_events(&val, &mut pending, &mut tracker, &tx).await;
        }
        let call0 = pending.get(&0).expect("call 0 accumulated");
        assert_eq!(call0.id, "call_0");
        assert_eq!(call0.name, "write_file");
        assert_eq!(call0.arguments, r#"{"path":"france_capital.txt"}"#);

        // Split-name frames (id present on frame 0, omitted on continuation frame 1) still concatenate.
        let f0: serde_json::Value = serde_json::from_str(
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_1","type":"function","function":{"name":"py"}}]}}]}"#,
        )
        .expect("valid f0");
        let f1: serde_json::Value = serde_json::from_str(
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"name":"thon","arguments":"{\"code\":\"1\"}"}}]}}]}"#,
        )
        .expect("valid f1");
        emit_openai_sse_events(&f0, &mut pending, &mut tracker, &tx).await;
        emit_openai_sse_events(&f1, &mut pending, &mut tracker, &tx).await;
        let call1 = pending.get(&1).expect("call 1 accumulated");
        assert_eq!(call1.id, "call_1");
        assert_eq!(call1.name, "python");
        assert_eq!(call1.arguments, r#"{"code":"1"}"#);
    }
}

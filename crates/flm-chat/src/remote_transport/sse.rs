//! Incremental cursor-scanned `SSE` line parser and typed single-pass provider envelope
//! deserializer (`docs/agent_core.md` §12.3, `L174.E.1`).

use serde::{
    Deserialize,
    de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;

use crate::remote_providers::MidStreamSseError;

/// SSE stream termination marker (`[DONE]`).
pub const SSE_DONE_MARKER: &str = "[DONE]";
/// Prefix for SSE data lines.
pub const SSE_DATA_PREFIX: &str = "data:";
/// Prefix for SSE event type lines.
pub const SSE_EVENT_PREFIX: &str = "event:";
/// Prefix for SSE event ID lines (`id: <completion_id>:<seq>`).
pub const SSE_ID_PREFIX: &str = "id:";
/// Synthetic SSE event name emitted internally when a keepalive comment (`: keepalive`) or
/// sub-frame byte chunk arrives, resetting the per-chunk idle watchdog without emitting tokens.
pub const SSE_KEEPALIVE_EVENT: &str = ":keepalive";
/// Hard ceiling (`8 MiB`) on a single pending SSE line or accumulated event frame (`[P0-1]`).
pub const MAX_SSE_FRAME_BYTES: usize = 8 * 1024 * 1024;

const SSE_ID_METADATA_DELIM: &str = "\0id:";
const SSE_ID_ONLY_PREFIX: &str = "id:";
pub(crate) const DEFAULT_ERROR_CODE_SSE_EVENT: &str = "sse_event_error";
pub(crate) const DEFAULT_ERROR_TYPE_STREAM: &str = "stream_error";
const DEFAULT_MID_STREAM_ERROR_MESSAGE: &str = "mid-stream provider error";
pub(crate) const EMPTY_SSE_ERROR_FRAME_MESSAGE: &str =
    "SSE stream emitted empty event: error frame";

/// A single parsed Server-Sent Events (`SSE`) frame.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SseFrame {
    /// Optional event type from an `event:` line (or encoded `id:` metadata).
    pub event: Option<String>,
    /// Unwrapped `data:` payload string.
    pub data: String,
    /// Whether this frame is the terminal `data: [DONE]` marker.
    pub is_done: bool,
}

impl SseFrame {
    /// Constructs an internal keepalive frame that resets the stream idle watchdog without emitting tokens.
    #[must_use]
    pub fn keepalive() -> Self {
        Self {
            event: Some(SSE_KEEPALIVE_EVENT.to_owned()),
            data: String::new(),
            is_done: false,
        }
    }

    /// Constructs an internal keepalive frame carrying an upstream `x-flm-completion-id` header value.
    #[must_use]
    pub fn keepalive_with_completion_id(completion_id: Option<&str>) -> Self {
        Self {
            event: Some(SSE_KEEPALIVE_EVENT.to_owned()),
            data: completion_id.unwrap_or("").to_owned(),
            is_done: false,
        }
    }

    /// Returns `true` if this frame is an internal keepalive / activity heartbeat frame.
    #[must_use]
    pub fn is_keepalive(&self) -> bool {
        self.event.as_deref() == Some(SSE_KEEPALIVE_EVENT) && !self.is_done
    }

    /// Extracts the upstream completion ID attached to an initial keepalive frame, if any.
    #[must_use]
    pub fn keepalive_completion_id(&self) -> Option<&str> {
        if self.is_keepalive() && !self.data.trim().is_empty() {
            Some(self.data.trim())
        } else {
            None
        }
    }

    /// Returns the logical `event:` name, stripping any attached SSE `id:` metadata.
    #[must_use]
    pub fn event_name(&self) -> Option<&str> {
        if self.is_keepalive() {
            return None;
        }
        let raw = self.event.as_deref()?;
        if raw.starts_with(SSE_ID_ONLY_PREFIX) {
            return None;
        }
        Some(
            raw.split_once(SSE_ID_METADATA_DELIM)
                .map_or(raw, |(ev, _)| ev),
        )
    }

    /// Returns the SSE `id:` cursor (`<completion_id>:<seq>`) attached to this frame, if any.
    #[must_use]
    pub fn event_id(&self) -> Option<&str> {
        if self.is_keepalive() {
            return None;
        }
        let raw = self.event.as_deref()?;
        if let Some(id_only) = raw.strip_prefix(SSE_ID_ONLY_PREFIX) {
            return Some(id_only);
        }
        raw.split_once(SSE_ID_METADATA_DELIM)
            .map(|(_, id_part)| id_part)
    }
}

/// Extracted token, reasoning, and mid-stream error deltas from an SSE JSON or text frame.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedSseDelta {
    /// Standard content token delta, if present.
    pub content: Option<String>,
    /// Reasoning / `<think>` token delta, if present.
    pub reasoning: Option<String>,
    /// Mid-stream SSE error (`event: error` or `{"error": ...}`), if present (`L104.F.1`).
    pub error: Option<MidStreamSseError>,
    /// Whether the stream signaled completion.
    pub is_done: bool,
}

#[derive(Debug, Default, Clone)]
struct SseFrameBuilderState {
    current_event: Option<String>,
    current_id: Option<String>,
    last_event_id: Option<String>,
    current_data_lines: Vec<String>,
    current_data_bytes: usize,
}

impl SseFrameBuilderState {
    fn process_line(&mut self, line: &str, emitted: &mut Vec<SseFrame>) -> Result<(), String> {
        if line.is_empty() {
            self.flush_pending_frame(emitted);
            return Ok(());
        }
        if line.starts_with(':') {
            return Ok(());
        }
        if let Some(rest) = line.strip_prefix(SSE_EVENT_PREFIX) {
            let clean_ev = rest.trim().replace('\0', "");
            self.current_event = (!clean_ev.is_empty()).then_some(clean_ev);
        } else if let Some(rest) = line.strip_prefix(SSE_ID_PREFIX) {
            let id_val = rest.trim();
            if !id_val.is_empty() && !id_val.contains('\0') {
                self.current_id = Some(id_val.to_owned());
                self.last_event_id = Some(id_val.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix(SSE_DATA_PREFIX) {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            let next_bytes = self
                .current_data_bytes
                .saturating_add(payload.len())
                .saturating_add(usize::from(!self.current_data_lines.is_empty()));
            if next_bytes > MAX_SSE_FRAME_BYTES {
                self.current_data_lines.clear();
                self.current_data_bytes = 0;
                return Err(format!(
                    "SSE accumulated data frame ({next_bytes} bytes) exceeded {MAX_SSE_FRAME_BYTES} byte limit"
                ));
            }
            self.current_data_bytes = next_bytes;
            self.current_data_lines.push(payload.to_owned());
        } else if line.trim_start().starts_with('{') && line.trim_end().ends_with('}') {
            let trimmed = line.trim();
            let next_bytes = self.current_data_bytes.saturating_add(trimmed.len());
            if next_bytes > MAX_SSE_FRAME_BYTES {
                self.current_data_lines.clear();
                self.current_data_bytes = 0;
                return Err(format!(
                    "SSE JSON line ({next_bytes} bytes) exceeded {MAX_SSE_FRAME_BYTES} byte limit"
                ));
            }
            self.current_data_bytes = next_bytes;
            self.current_data_lines.push(trimmed.to_owned());
        }
        Ok(())
    }

    fn flush_pending_frame(&mut self, emitted: &mut Vec<SseFrame>) {
        if self.current_data_lines.is_empty() {
            self.current_event = None;
            self.current_id = None;
            self.current_data_bytes = 0;
            return;
        }
        let data = self.current_data_lines.join("\n");
        self.current_data_lines.clear();
        self.current_data_bytes = 0;
        let event = match (self.current_event.take(), self.current_id.take()) {
            (Some(ev), Some(id)) => Some(format!("{ev}{SSE_ID_METADATA_DELIM}{id}")),
            (Some(ev), None) => Some(ev),
            (None, Some(id)) => Some(format!("{SSE_ID_ONLY_PREFIX}{id}")),
            (None, None) => None,
        };
        let is_done = data.trim() == SSE_DONE_MARKER;
        emitted.push(SseFrame {
            event,
            data,
            is_done,
        });
    }
}

/// Stateful incremental parser for Server-Sent Events (`SSE`) `data:` streams across arbitrary chunk boundaries.
#[derive(Debug, Default, Clone)]
pub struct SseLineParser {
    buffer: String,
    utf8_tail: Vec<u8>,
    state: SseFrameBuilderState,
}

impl SseLineParser {
    /// Creates a new empty `SseLineParser`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the most recent SSE `id:` value encountered in the stream.
    #[must_use]
    pub fn last_event_id(&self) -> Option<&str> {
        self.state.last_event_id.as_deref()
    }

    /// Feeds a raw byte chunk into the parser, enforcing [`MAX_SSE_FRAME_BYTES`] on pending lines and frames.
    ///
    /// # Errors
    /// Returns a descriptive error string if an unterminated line or frame exceeds [`MAX_SSE_FRAME_BYTES`].
    pub fn try_push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, String> {
        if self.utf8_tail.is_empty() {
            match std::str::from_utf8(chunk) {
                Ok(valid_str) => return self.try_push_str(valid_str),
                Err(err) => {
                    tracing::trace!(error = %err, "SSE chunk spans multi-byte UTF-8 boundary");
                }
            }
        }
        if self.utf8_tail.len().saturating_add(chunk.len())
            > MAX_SSE_FRAME_BYTES.saturating_add(4096)
            && !chunk.contains(&b'\n')
        {
            self.reset_on_overflow();
            return Err(format!(
                "SSE pending byte line exceeded {MAX_SSE_FRAME_BYTES} byte limit without newline"
            ));
        }
        let mut combined = std::mem::take(&mut self.utf8_tail);
        combined.extend_from_slice(chunk);
        match std::str::from_utf8(&combined) {
            Ok(valid_str) => self.try_push_str(valid_str),
            Err(err) if err.error_len().is_none() => {
                let valid_len = err.valid_up_to();
                if let Some(tail) = combined.get(valid_len..) {
                    self.utf8_tail.extend_from_slice(tail);
                }
                let prefix = combined
                    .get(..valid_len)
                    .map_or_else(String::new, |s| String::from_utf8_lossy(s).into_owned());
                self.try_push_str(&prefix)
            }
            Err(err) => {
                tracing::debug!(error = %err, "Malformed UTF-8 sequence in SSE stream");
                self.try_push_str(&String::from_utf8_lossy(&combined))
            }
        }
    }

    /// Feeds a UTF-8 string chunk into the parser, enforcing [`MAX_SSE_FRAME_BYTES`] on pending lines and frames.
    ///
    /// # Errors
    /// Returns a descriptive error string if an unterminated line or frame exceeds [`MAX_SSE_FRAME_BYTES`].
    pub fn try_push_str(&mut self, chunk: &str) -> Result<Vec<SseFrame>, String> {
        let mut emitted = Vec::new();
        let mut rem_chunk = chunk;
        while !rem_chunk.is_empty() {
            if let Some(rel_nl) = rem_chunk.find('\n') {
                let head = rem_chunk.get(..rel_nl).unwrap_or("");
                if self.buffer.len().saturating_add(head.len()) > MAX_SSE_FRAME_BYTES {
                    self.reset_on_overflow();
                    return Err(format!(
                        "SSE line exceeded {MAX_SSE_FRAME_BYTES} byte limit"
                    ));
                }
                if self.buffer.is_empty() {
                    let line = head.strip_suffix('\r').unwrap_or(head);
                    self.state.process_line(line, &mut emitted)?;
                } else {
                    self.buffer.push_str(head);
                    let raw_line = std::mem::take(&mut self.buffer);
                    let line = raw_line.strip_suffix('\r').unwrap_or(&raw_line);
                    self.state.process_line(line, &mut emitted)?;
                }
                rem_chunk = rem_chunk.get(rel_nl + 1..).unwrap_or("");
            } else {
                if self.buffer.len().saturating_add(rem_chunk.len()) > MAX_SSE_FRAME_BYTES {
                    self.reset_on_overflow();
                    return Err(format!(
                        "SSE pending line exceeded {MAX_SSE_FRAME_BYTES} byte limit without newline"
                    ));
                }
                self.buffer.push_str(rem_chunk);
                break;
            }
        }
        Ok(emitted)
    }

    fn reset_on_overflow(&mut self) {
        self.utf8_tail.clear();
        self.buffer.clear();
        self.state.current_event = None;
        self.state.current_id = None;
        self.state.current_data_lines.clear();
        self.state.current_data_bytes = 0;
    }

    /// Feeds a raw byte chunk into the parser and returns all complete [`SseFrame`]s emitted so far.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<SseFrame> {
        match self.try_push_bytes(chunk) {
            Ok(frames) => frames,
            Err(err) => {
                tracing::warn!(error = %err, "dropping oversized SSE chunk in SseLineParser::push_bytes");
                Vec::new()
            }
        }
    }

    /// Feeds a UTF-8 string chunk into the parser, scanning complete `\n`-delimited lines.
    pub fn push_str(&mut self, chunk: &str) -> Vec<SseFrame> {
        match self.try_push_str(chunk) {
            Ok(frames) => frames,
            Err(err) => {
                tracing::warn!(error = %err, "dropping oversized SSE chunk in SseLineParser::push_str");
                Vec::new()
            }
        }
    }

    /// Discards any incomplete trailing lines or un-dispatched event fields at `EOF` per
    /// WHATWG SSE §9.2.6 (`\n\n` / `\r\n\r\n` event boundary requirement) so mid-line TCP `FIN`
    /// never emits truncated raw JSON into assistant content.
    pub fn finish(&mut self) -> Vec<SseFrame> {
        if !self.utf8_tail.is_empty()
            || !self.buffer.is_empty()
            || !self.state.current_data_lines.is_empty()
        {
            tracing::debug!(
                buffered_bytes = self.buffer.len(),
                pending_lines = self.state.current_data_lines.len(),
                "discarding unterminated trailing SSE bytes at EOF per WHATWG SSE §9.2.6"
            );
        }
        self.reset_on_overflow();
        Vec::new()
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct LenientOptString(Option<String>);

impl LenientOptString {
    pub(crate) fn as_deref(&self) -> Option<&str> {
        self.0.as_deref()
    }

    pub(crate) fn into_non_empty(self) -> Option<String> {
        self.0.filter(|s| !s.is_empty())
    }
}

impl<'de> Deserialize<'de> for LenientOptString {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = LenientOptString;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("optional string or ignored JSON value")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(LenientOptString(Some(v.to_owned())))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(LenientOptString(Some(v)))
            }
            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(LenientOptString(None))
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(LenientOptString(None))
            }
            fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
                d.deserialize_any(self)
            }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(LenientOptString(None))
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(LenientOptString(None))
            }
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(LenientOptString(None))
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(LenientOptString(None))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Self::Value, A::Error> {
                while s.next_element::<IgnoredAny>()?.is_some() {}
                Ok(LenientOptString(None))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
                while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(LenientOptString(None))
            }
        }
        deserializer.deserialize_any(V)
    }
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseOpenAiFunctionDelta {
    #[serde(default)]
    pub(crate) name: LenientOptString,
    #[serde(default)]
    pub(crate) arguments: LenientOptString,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseOpenAiToolCallDelta {
    #[serde(default)]
    pub(crate) index: Option<u64>,
    #[serde(default)]
    pub(crate) id: LenientOptString,
    #[serde(default)]
    pub(crate) function: Option<SseOpenAiFunctionDelta>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseDeltaEnvelope {
    #[serde(default, rename = "type")]
    pub(crate) delta_type: LenientOptString,
    #[serde(default)]
    pub(crate) content: LenientOptString,
    #[serde(default)]
    pub(crate) reasoning_content: LenientOptString,
    #[serde(default)]
    pub(crate) reasoning: LenientOptString,
    #[serde(default)]
    pub(crate) text: LenientOptString,
    #[serde(default)]
    pub(crate) thinking: LenientOptString,
    #[serde(default)]
    pub(crate) signature: LenientOptString,
    #[serde(default)]
    pub(crate) partial_json: LenientOptString,
    #[serde(default)]
    pub(crate) stop_reason: LenientOptString,
    #[serde(default)]
    pub(crate) tool_calls: Option<Vec<SseOpenAiToolCallDelta>>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseChoiceEnvelope {
    #[serde(default)]
    pub(crate) delta: Option<SseDeltaEnvelope>,
    #[serde(default)]
    pub(crate) message: Option<SseDeltaEnvelope>,
    #[serde(default)]
    pub(crate) finish_reason: LenientOptString,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseGeminiFunctionCall {
    #[serde(default)]
    pub(crate) id: LenientOptString,
    #[serde(default)]
    pub(crate) name: LenientOptString,
    #[serde(default)]
    pub(crate) args: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseGeminiPart {
    #[serde(default)]
    pub(crate) thought: Option<bool>,
    #[serde(default)]
    pub(crate) text: LenientOptString,
    #[serde(default, rename = "thoughtSignature", alias = "thought_signature")]
    pub(crate) thought_signature: LenientOptString,
    #[serde(default, rename = "functionCall")]
    pub(crate) function_call: Option<SseGeminiFunctionCall>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseGeminiContent {
    #[serde(default)]
    pub(crate) parts: Option<Vec<SseGeminiPart>>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseGeminiCandidate {
    #[serde(default)]
    pub(crate) content: Option<SseGeminiContent>,
    #[serde(default, rename = "finishReason")]
    pub(crate) finish_reason: LenientOptString,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseAnthropicContentBlock {
    #[serde(default, rename = "type")]
    pub(crate) block_type: LenientOptString,
    #[serde(default)]
    pub(crate) id: LenientOptString,
    #[serde(default)]
    pub(crate) name: LenientOptString,
    #[serde(default)]
    pub(crate) input: Option<Value>,
    #[serde(default)]
    pub(crate) thinking: LenientOptString,
    #[serde(default)]
    pub(crate) signature: LenientOptString,
    #[serde(default)]
    pub(crate) data: LenientOptString,
    #[serde(default)]
    pub(crate) text: LenientOptString,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SseUsageEnvelope {
    #[serde(default)]
    pub(crate) prompt_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) input_tokens: Option<u64>,
    #[serde(default, rename = "promptTokenCount")]
    pub(crate) prompt_token_count: Option<u64>,
    #[serde(default)]
    pub(crate) completion_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) output_tokens: Option<u64>,
    #[serde(default, rename = "candidatesTokenCount")]
    pub(crate) candidates_token_count: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct UnifiedSseFrameEnvelope {
    #[serde(default)]
    pub(crate) id: LenientOptString,
    #[serde(default)]
    pub(crate) choices: Option<Vec<SseChoiceEnvelope>>,
    #[serde(default)]
    pub(crate) candidates: Option<Vec<SseGeminiCandidate>>,
    #[serde(default)]
    pub(crate) delta: Option<SseDeltaEnvelope>,
    #[serde(default)]
    pub(crate) content_block: Option<SseAnthropicContentBlock>,
    #[serde(default)]
    pub(crate) index: Option<u64>,
    #[serde(default, rename = "type")]
    pub(crate) event_type: LenientOptString,
    #[serde(default)]
    pub(crate) content: LenientOptString,
    #[serde(default)]
    pub(crate) token: LenientOptString,
    #[serde(default)]
    pub(crate) text: LenientOptString,
    #[serde(default)]
    pub(crate) reasoning: LenientOptString,
    #[serde(default)]
    pub(crate) thinking: LenientOptString,
    #[serde(default)]
    pub(crate) done: Option<bool>,
    #[serde(default)]
    pub(crate) usage: Option<SseUsageEnvelope>,
    #[serde(default, rename = "usageMetadata")]
    pub(crate) usage_metadata: Option<SseUsageEnvelope>,
    #[serde(default)]
    pub(crate) error: Option<Value>,
    #[serde(default)]
    pub(crate) message: LenientOptString,
    #[serde(default)]
    pub(crate) code: LenientOptString,
}

fn value_u64_to_u16(val: u64) -> Option<u16> {
    match u16::try_from(val) {
        Ok(code) => Some(code),
        Err(err) => {
            tracing::trace!(error = %err, "SSE error status overflowed u16");
            None
        }
    }
}

impl UnifiedSseFrameEnvelope {
    pub(crate) fn extract_mid_stream_error(
        &self,
        event_is_error: bool,
        trimmed_raw: &str,
    ) -> Option<MidStreamSseError> {
        let top_type_is_error = self
            .event_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("error"));
        if let Some(ref err_val) = self.error {
            if let Some(obj) = err_val.as_object() {
                let message = obj
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or(DEFAULT_MID_STREAM_ERROR_MESSAGE)
                    .to_owned();
                let code = obj.get("code").and_then(|c| {
                    c.as_str()
                        .map(str::to_owned)
                        .or_else(|| c.as_i64().map(|n| n.to_string()))
                });
                let error_type = obj
                    .get("type")
                    .or_else(|| obj.get("status"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let status = obj
                    .get("code")
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("status").and_then(Value::as_u64))
                    .and_then(value_u64_to_u16);
                return Some(MidStreamSseError {
                    code,
                    error_type,
                    message,
                    status,
                });
            }
            if let Some(msg_str) = err_val.as_str() {
                return Some(MidStreamSseError {
                    code: self.code.as_deref().map(str::to_owned),
                    error_type: Some(DEFAULT_ERROR_TYPE_STREAM.to_owned()),
                    message: msg_str.to_owned(),
                    status: None,
                });
            }
        }
        if event_is_error || top_type_is_error {
            return Some(MidStreamSseError {
                code: self.code.as_deref().map(str::to_owned),
                error_type: Some(DEFAULT_ERROR_TYPE_STREAM.to_owned()),
                message: self.message.as_deref().unwrap_or(trimmed_raw).to_owned(),
                status: None,
            });
        }
        None
    }

    pub(crate) fn extract_flat_or_openai_delta(self) -> (Option<String>, Option<String>, bool) {
        let mut content: Option<String> = None;
        let mut reasoning: Option<String> = None;
        let mut is_done =
            self.done == Some(true) || self.event_type.as_deref() == Some("message_stop");

        if let Some(choices) = self.choices
            && let Some(first) = choices.into_iter().next()
        {
            if first.finish_reason.as_deref().is_some() {
                is_done = true;
            }
            if let Some(delta) = first.delta.or(first.message) {
                content = delta.content.into_non_empty();
                reasoning = delta
                    .reasoning_content
                    .into_non_empty()
                    .or_else(|| delta.reasoning.into_non_empty());
            }
        }
        if let Some(top_delta) = self.delta {
            if content.is_none() {
                content = top_delta.text.into_non_empty();
            }
            if reasoning.is_none() {
                reasoning = top_delta.thinking.into_non_empty();
            }
        }
        if content.is_none() {
            content = self
                .content
                .into_non_empty()
                .or_else(|| self.token.into_non_empty())
                .or_else(|| self.text.into_non_empty());
        }
        if reasoning.is_none() {
            reasoning = self
                .reasoning
                .into_non_empty()
                .or_else(|| self.thinking.into_non_empty());
        }
        (content, reasoning, is_done)
    }
}

/// Parses a single `SseFrame` payload into content/reasoning deltas and mid-stream error envelopes.
#[must_use]
pub fn parse_sse_frame_delta(frame: &SseFrame) -> ParsedSseDelta {
    if frame.is_done || frame.data.trim() == SSE_DONE_MARKER {
        return ParsedSseDelta {
            is_done: true,
            ..ParsedSseDelta::default()
        };
    }
    let event_is_error = frame
        .event_name()
        .is_some_and(|ev| ev.eq_ignore_ascii_case("error"));
    let trimmed = frame.data.trim();
    if trimmed.is_empty() {
        return ParsedSseDelta {
            error: event_is_error.then(|| MidStreamSseError {
                code: Some(DEFAULT_ERROR_CODE_SSE_EVENT.to_owned()),
                error_type: Some(DEFAULT_ERROR_TYPE_STREAM.to_owned()),
                message: EMPTY_SSE_ERROR_FRAME_MESSAGE.to_owned(),
                status: None,
            }),
            ..ParsedSseDelta::default()
        };
    }
    match serde_json::from_str::<UnifiedSseFrameEnvelope>(trimmed) {
        Ok(env) => {
            if let Some(sse_err) = env.extract_mid_stream_error(event_is_error, trimmed) {
                return ParsedSseDelta {
                    error: Some(sse_err),
                    ..ParsedSseDelta::default()
                };
            }
            let (content, reasoning, is_done) = env.extract_flat_or_openai_delta();
            ParsedSseDelta {
                content,
                reasoning,
                error: None,
                is_done,
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "SSE frame payload is malformed JSON");
            ParsedSseDelta {
                error: Some(MidStreamSseError {
                    code: Some(DEFAULT_ERROR_CODE_SSE_EVENT.to_owned()),
                    error_type: Some(DEFAULT_ERROR_TYPE_STREAM.to_owned()),
                    message: if event_is_error {
                        trimmed.to_owned()
                    } else {
                        format!("malformed JSON in SSE data frame: {err}")
                    },
                    status: None,
                }),
                ..ParsedSseDelta::default()
            }
        }
    }
}

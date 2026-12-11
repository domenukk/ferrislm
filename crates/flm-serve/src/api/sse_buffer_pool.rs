//! Zero-allocation Server-Sent Events (SSE) byte buffer and channel object pooling (`L152.E.1`).
//!
//! Provides thread-local and object-pooled reusable UTF-8 byte buffers for SSE chunk serialization
//! (`data: {"choices":[{"delta":{"content":"..."}}]}\n\n` and full `OpenAI` `ChatCompletionChunk`
//! framing) so that steady-state token streaming performs zero per-token heap allocations.

#![forbid(unsafe_code)]

use std::{
    cell::RefCell,
    fmt::Write as FmtWrite,
    sync::{Arc, Mutex, OnceLock},
};

use crate::{
    api::dto::{
        ChatCompletionChunkDeltaToolCall, ChunkDelta, FinishReason, ResponseTimings, Role,
        UsageInfo,
    },
    names,
};

/// Default preallocated byte capacity per SSE serialization buffer (`512` bytes).
pub const DEFAULT_SSE_BUFFER_CAPACITY: usize = 512;

/// Default number of reusable buffers retained in [`SseByteBufferPool`] (`64` buffers).
pub const DEFAULT_SSE_POOL_CAPACITY: usize = 64;

/// Compact SSE chat content delta prefix (`data: {"choices":[{"delta":{"content":"`).
pub const SSE_CHAT_DELTA_PREFIX: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"";

/// Compact SSE chat reasoning delta prefix (`data: {"choices":[{"delta":{"reasoning_content":"`).
pub const SSE_CHAT_REASONING_DELTA_PREFIX: &str =
    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"";

/// Compact SSE chat delta suffix (`"}}]}\n\n`).
pub const SSE_CHAT_DELTA_SUFFIX: &str = "\"}}]}\n\n";

/// SSE frame trailing double-newline delimiter (`\n\n`).
pub const SSE_FRAME_TRAILER: &str = "\n\n";

const JSON_OPEN_ID: &str = "{\"id\":\"";
const JSON_MID_OBJECT_PREFIX: &str = "\",\"object\":\"";
const JSON_MID_CREATED: &str = "\",\"created\":";
const JSON_MID_MODEL: &str = ",\"model\":\"";
const JSON_MID_CHOICES_OPEN: &str = "\",\"choices\":[{\"index\":0,\"delta\":{";
const JSON_MID_EMPTY_CHOICES: &str = "\",\"choices\":[]";
const JSON_DELTA_ROLE_PREFIX: &str = "\"role\":\"";
const JSON_DELTA_CONTENT_PREFIX: &str = "\"content\":\"";
const JSON_DELTA_REASONING_PREFIX: &str = "\"reasoning_content\":\"";
const JSON_DELTA_TOOL_CALLS_PREFIX: &str = "\"tool_calls\":[";
const JSON_TOOL_CALL_INDEX_PREFIX: &str = "{\"index\":";
const JSON_TOOL_CALL_ID_PREFIX: &str = ",\"id\":\"";
const JSON_TOOL_CALL_TYPE_PREFIX: &str = ",\"type\":\"";
const JSON_TOOL_CALL_FUNCTION_PREFIX: &str = ",\"function\":{";
const JSON_FUNCTION_NAME_PREFIX: &str = "\"name\":\"";
const JSON_FUNCTION_ARGS_PREFIX: &str = "\"arguments\":\"";
const JSON_FINISH_REASON_NULL: &str = "},\"finish_reason\":null}]";
const JSON_FINISH_REASON_PREFIX: &str = "},\"finish_reason\":\"";
const JSON_FINISH_REASON_SUFFIX: &str = "\"}]";
const JSON_USAGE_PREFIX: &str = ",\"usage\":{\"prompt_tokens\":";
const JSON_USAGE_COMPLETION_PREFIX: &str = ",\"completion_tokens\":";
const JSON_USAGE_TOTAL_PREFIX: &str = ",\"total_tokens\":";
const JSON_USAGE_CACHED_PREFIX: &str = ",\"prompt_tokens_details\":{\"cached_tokens\":";
const JSON_USAGE_CACHED_EMPTY: &str = ",\"prompt_tokens_details\":{}";
const JSON_USAGE_CACHED_SUFFIX: &str = "}}";
const JSON_TIMINGS_PREFIX: &str = ",\"timings\":{\"cache_n\":";
const JSON_TIMINGS_PROMPT_N: &str = ",\"prompt_n\":";
const JSON_TIMINGS_PROMPT_MS: &str = ",\"prompt_ms\":";
const JSON_TIMINGS_PROMPT_PER_SEC: &str = ",\"prompt_per_second\":";
const JSON_TIMINGS_PREDICTED_N: &str = ",\"predicted_n\":";
const JSON_TIMINGS_PREDICTED_MS: &str = ",\"predicted_ms\":";
const JSON_TIMINGS_PREDICTED_PER_SEC: &str = ",\"predicted_per_second\":";
const JSON_TIMINGS_DRAFT_N: &str = ",\"draft_n\":";
const JSON_TIMINGS_DRAFT_ACCEPTED: &str = ",\"draft_n_accepted\":";
const JSON_QUOTE_STR: &str = "\"";
const JSON_COMMA_STR: &str = ",";
const JSON_CLOSE_BRACE: &str = "}";
const JSON_CLOSE_BRACKET: &str = "]";
const FINISH_REASON_CONTENT_FILTER: &str = "content_filter";
const FINISH_REASON_CANCEL: &str = "cancel";

const JSON_QUOTE_BYTE: u8 = b'"';
const JSON_BACKSLASH_BYTE: u8 = b'\\';
const JSON_CONTROL_LIMIT_BYTE: u8 = 0x20;
const ESCAPE_QUOTE: &str = "\\\"";
const ESCAPE_BACKSLASH: &str = "\\\\";
const ESCAPE_NEWLINE: &str = "\\n";
const ESCAPE_CARRIAGE_RETURN: &str = "\\r";
const ESCAPE_TAB: &str = "\\t";
const ESCAPE_BACKSPACE: &str = "\\b";
const ESCAPE_FORM_FEED: &str = "\\f";
const ESCAPE_UNICODE_CONTROL_PREFIX: &str = "\\u00";
const HEX_NIBBLE_SHIFT: u32 = 4;
const HEX_NIBBLE_MASK: usize = 0x0F;
const HEX_DIGITS_LOWER: [char; 16] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
];

const MAX_U64_DIGITS: usize = 20;
const DECIMAL_RADIX: u64 = 10;
const ASCII_DIGIT_ZERO: u8 = b'0';
const ZERO_STR: &str = "0";
const ZERO_FLOAT_STR: &str = "0.0";

const LIFECYCLE_FIELD_ID: &str = "id";
const LIFECYCLE_FIELD_OBJECT: &str = "object";
const LIFECYCLE_FIELD_CREATED: &str = "created";
const LIFECYCLE_FIELD_MODEL: &str = "model";
const LIFECYCLE_FIELD_TYPE: &str = "type";
const LIFECYCLE_FIELD_CHOICES: &str = "choices";
const EMPTY_JSON_OBJECT: &str = "{}";

thread_local! {
    static TLS_SSE_BUFFER: RefCell<SseByteBuffer> =
        RefCell::new(SseByteBuffer::with_capacity(DEFAULT_SSE_BUFFER_CAPACITY));
}

static GLOBAL_SSE_BUFFER_POOL: OnceLock<SseByteBufferPool> = OnceLock::new();

#[inline]
const fn byte_needs_json_escape(byte: u8) -> bool {
    byte == JSON_QUOTE_BYTE || byte == JSON_BACKSLASH_BYTE || byte < JSON_CONTROL_LIMIT_BYTE
}

/// Append `input` to `buf` with RFC 8259 JSON string escaping (without surrounding quotes).
///
/// Performs zero heap allocations when `buf` has sufficient remaining capacity.
pub fn write_json_escaped_str(buf: &mut String, input: &str) {
    if !input.bytes().any(byte_needs_json_escape) {
        buf.push_str(input);
        return;
    }
    for ch in input.chars() {
        match ch {
            '"' => buf.push_str(ESCAPE_QUOTE),
            '\\' => buf.push_str(ESCAPE_BACKSLASH),
            '\n' => buf.push_str(ESCAPE_NEWLINE),
            '\r' => buf.push_str(ESCAPE_CARRIAGE_RETURN),
            '\t' => buf.push_str(ESCAPE_TAB),
            '\u{0008}' => buf.push_str(ESCAPE_BACKSPACE),
            '\u{000C}' => buf.push_str(ESCAPE_FORM_FEED),
            ctrl if (ctrl as u32) < u32::from(JSON_CONTROL_LIMIT_BYTE) => {
                let code = ctrl as u32;
                let hi_idx = ((code >> HEX_NIBBLE_SHIFT) as usize) & HEX_NIBBLE_MASK;
                let lo_idx = (code as usize) & HEX_NIBBLE_MASK;
                buf.push_str(ESCAPE_UNICODE_CONTROL_PREFIX);
                if let Some(&hi_ch) = HEX_DIGITS_LOWER.get(hi_idx) {
                    buf.push(hi_ch);
                }
                if let Some(&lo_ch) = HEX_DIGITS_LOWER.get(lo_idx) {
                    buf.push(lo_ch);
                }
            }
            normal => buf.push(normal),
        }
    }
}

/// Append a `u64` in base-10 decimal representation to `buf` with zero heap allocations.
pub fn write_u64_decimal(buf: &mut String, mut value: u64) {
    if value == 0 {
        buf.push_str(ZERO_STR);
        return;
    }
    let mut scratch = [ASCII_DIGIT_ZERO; MAX_U64_DIGITS];
    let mut cursor = MAX_U64_DIGITS;
    while value > 0 {
        cursor = cursor.saturating_sub(1);
        let digit = (value % DECIMAL_RADIX) as u8;
        if let Some(slot) = scratch.get_mut(cursor) {
            *slot = ASCII_DIGIT_ZERO.saturating_add(digit);
        }
        value /= DECIMAL_RADIX;
    }
    if let Some(digits) = scratch.get(cursor..) {
        for &byte in digits {
            buf.push(char::from(byte));
        }
    }
}

/// Append a `usize` in base-10 decimal representation to `buf` with zero heap allocations.
pub fn write_usize_decimal(buf: &mut String, value: usize) {
    write_u64_decimal(buf, value as u64);
}

fn write_f64_json(buf: &mut String, val: f64) {
    if !val.is_finite() {
        buf.push_str(ZERO_FLOAT_STR);
        return;
    }
    if val.fract() == 0.0 {
        if write!(buf, "{val:.1}").is_err() {
            buf.push_str(ZERO_FLOAT_STR);
        }
    } else if write!(buf, "{val}").is_err() {
        buf.push_str(ZERO_FLOAT_STR);
    }
}

const fn role_as_str(role: Role) -> &'static str {
    match role {
        Role::System => names::ROLE_SYSTEM,
        Role::User => names::ROLE_USER,
        Role::Assistant => names::ROLE_ASSISTANT,
        Role::Tool => names::ROLE_TOOL,
    }
}

const fn finish_reason_as_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => names::FINISH_REASON_STOP,
        FinishReason::ToolCalls => names::FINISH_REASON_TOOL_CALLS,
        FinishReason::Length => names::FINISH_REASON_LENGTH,
        FinishReason::ContentFilter => FINISH_REASON_CONTENT_FILTER,
        FinishReason::Cancel => FINISH_REASON_CANCEL,
    }
}

/// Borrowed metadata header for an `OpenAI` `ChatCompletionChunk` frame (`L152.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SseChunkMetadata<'a> {
    /// Unique completion identifier (`id`).
    pub id: &'a str,
    /// Unix creation timestamp in seconds (`created`).
    pub created: u64,
    /// Target model identifier (`model`).
    pub model: &'a str,
}

impl<'a> SseChunkMetadata<'a> {
    /// Construct borrowed chunk metadata without cloning strings.
    #[must_use]
    pub const fn new(id: &'a str, created: u64, model: &'a str) -> Self {
        Self { id, created, model }
    }
}

/// Reusable preallocated UTF-8 byte buffer for zero-allocation SSE chunk serialization (`L152.E.1`).
#[derive(Debug, Clone)]
pub struct SseByteBuffer {
    buf: String,
}

impl Default for SseByteBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl SseByteBuffer {
    /// Create a new [`SseByteBuffer`] preallocated with [`DEFAULT_SSE_BUFFER_CAPACITY`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_SSE_BUFFER_CAPACITY)
    }

    /// Create a new [`SseByteBuffer`] with the specified initial byte capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: String::with_capacity(capacity),
        }
    }

    #[must_use]
    const fn empty() -> Self {
        Self { buf: String::new() }
    }

    /// Clear the buffer contents while preserving its allocated heap capacity.
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Append raw UTF-8 text to the buffer.
    pub fn push_str(&mut self, text: &str) {
        self.buf.push_str(text);
    }

    /// Return the current serialized string view.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.buf
    }

    /// Return the current serialized UTF-8 byte slice.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8] {
        self.buf.as_bytes()
    }

    /// Return the current byte length of the serialized content.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.buf.len()
    }

    /// Return whether the buffer is currently empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Return the underlying allocated capacity in bytes.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Consume the buffer and return its inner [`String`].
    #[must_use]
    pub fn into_string(self) -> String {
        self.buf
    }

    fn write_chat_delta(&mut self, content: &str) {
        self.buf.clear();
        self.buf.push_str(SSE_CHAT_DELTA_PREFIX);
        write_json_escaped_str(&mut self.buf, content);
        self.buf.push_str(SSE_CHAT_DELTA_SUFFIX);
    }

    /// Format a compact SSE content delta (`data: {"choices":[{"delta":{"content":"..."}}]}\n\n`)
    /// into this buffer with zero heap allocations after warmup.
    pub fn format_chat_delta(&mut self, content: &str) -> &str {
        self.write_chat_delta(content);
        &self.buf
    }

    /// Format a compact SSE reasoning delta (`data: {"choices":[{"delta":{"reasoning_content":"..."}}]}\n\n`)
    /// into this buffer with zero heap allocations after warmup.
    pub fn format_reasoning_delta(&mut self, reasoning: &str) -> &str {
        self.buf.clear();
        self.buf.push_str(SSE_CHAT_REASONING_DELTA_PREFIX);
        write_json_escaped_str(&mut self.buf, reasoning);
        self.buf.push_str(SSE_CHAT_DELTA_SUFFIX);
        &self.buf
    }

    fn write_chunk_header(&mut self, meta: &SseChunkMetadata<'_>) {
        self.buf.push_str(JSON_OPEN_ID);
        write_json_escaped_str(&mut self.buf, meta.id);
        self.buf.push_str(JSON_MID_OBJECT_PREFIX);
        self.buf.push_str(names::OBJECT_CHAT_COMPLETION_CHUNK);
        self.buf.push_str(JSON_MID_CREATED);
        write_u64_decimal(&mut self.buf, meta.created);
        self.buf.push_str(JSON_MID_MODEL);
        write_json_escaped_str(&mut self.buf, meta.model);
    }

    fn write_timings(&mut self, timings: &ResponseTimings) {
        self.buf.push_str(JSON_TIMINGS_PREFIX);
        write_usize_decimal(&mut self.buf, timings.cache_n);
        self.buf.push_str(JSON_TIMINGS_PROMPT_N);
        write_usize_decimal(&mut self.buf, timings.prompt_n);
        self.buf.push_str(JSON_TIMINGS_PROMPT_MS);
        write_f64_json(&mut self.buf, timings.prompt_ms);
        self.buf.push_str(JSON_TIMINGS_PROMPT_PER_SEC);
        write_f64_json(&mut self.buf, timings.prompt_per_second);
        self.buf.push_str(JSON_TIMINGS_PREDICTED_N);
        write_usize_decimal(&mut self.buf, timings.predicted_n);
        self.buf.push_str(JSON_TIMINGS_PREDICTED_MS);
        write_f64_json(&mut self.buf, timings.predicted_ms);
        self.buf.push_str(JSON_TIMINGS_PREDICTED_PER_SEC);
        write_f64_json(&mut self.buf, timings.predicted_per_second);
        self.buf.push_str(JSON_TIMINGS_DRAFT_N);
        write_usize_decimal(&mut self.buf, timings.draft_n);
        self.buf.push_str(JSON_TIMINGS_DRAFT_ACCEPTED);
        write_usize_decimal(&mut self.buf, timings.draft_n_accepted);
        self.buf.push_str(JSON_CLOSE_BRACE);
    }

    fn write_tool_calls(&mut self, tool_calls: &[ChatCompletionChunkDeltaToolCall]) {
        self.buf.push_str(JSON_DELTA_TOOL_CALLS_PREFIX);
        for (idx, tc) in tool_calls.iter().enumerate() {
            if idx > 0 {
                self.buf.push_str(JSON_COMMA_STR);
            }
            self.buf.push_str(JSON_TOOL_CALL_INDEX_PREFIX);
            write_usize_decimal(&mut self.buf, tc.index);
            if let Some(ref call_id) = tc.id {
                self.buf.push_str(JSON_TOOL_CALL_ID_PREFIX);
                write_json_escaped_str(&mut self.buf, call_id);
                self.buf.push_str(JSON_QUOTE_STR);
            }
            if let Some(ref tool_type) = tc.tool_type {
                self.buf.push_str(JSON_TOOL_CALL_TYPE_PREFIX);
                write_json_escaped_str(&mut self.buf, tool_type);
                self.buf.push_str(JSON_QUOTE_STR);
            }
            if let Some(ref func) = tc.function {
                self.buf.push_str(JSON_TOOL_CALL_FUNCTION_PREFIX);
                let has_fn_field = if let Some(ref name) = func.name {
                    self.buf.push_str(JSON_FUNCTION_NAME_PREFIX);
                    write_json_escaped_str(&mut self.buf, name);
                    self.buf.push_str(JSON_QUOTE_STR);
                    true
                } else {
                    false
                };
                if let Some(ref args) = func.arguments {
                    if has_fn_field {
                        self.buf.push_str(JSON_COMMA_STR);
                    }
                    self.buf.push_str(JSON_FUNCTION_ARGS_PREFIX);
                    write_json_escaped_str(&mut self.buf, args);
                    self.buf.push_str(JSON_QUOTE_STR);
                }
                self.buf.push_str(JSON_CLOSE_BRACE);
            }
            self.buf.push_str(JSON_CLOSE_BRACE);
        }
        self.buf.push_str(JSON_CLOSE_BRACKET);
    }

    fn write_openai_chunk_body(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        delta: &ChunkDelta,
        finish_reason: Option<FinishReason>,
        timings: Option<&ResponseTimings>,
    ) {
        self.write_chunk_header(meta);
        self.buf.push_str(JSON_MID_CHOICES_OPEN);

        let mut need_comma = if let Some(role) = delta.role {
            self.buf.push_str(JSON_DELTA_ROLE_PREFIX);
            self.buf.push_str(role_as_str(role));
            self.buf.push_str(JSON_QUOTE_STR);
            true
        } else {
            false
        };
        if let Some(ref content) = delta.content {
            if need_comma {
                self.buf.push_str(JSON_COMMA_STR);
            }
            self.buf.push_str(JSON_DELTA_CONTENT_PREFIX);
            write_json_escaped_str(&mut self.buf, content);
            self.buf.push_str(JSON_QUOTE_STR);
            need_comma = true;
        }
        if let Some(ref reasoning) = delta.reasoning_content {
            if need_comma {
                self.buf.push_str(JSON_COMMA_STR);
            }
            self.buf.push_str(JSON_DELTA_REASONING_PREFIX);
            write_json_escaped_str(&mut self.buf, reasoning);
            self.buf.push_str(JSON_QUOTE_STR);
            need_comma = true;
        }
        if let Some(ref tool_calls) = delta.tool_calls {
            if need_comma {
                self.buf.push_str(JSON_COMMA_STR);
            }
            self.write_tool_calls(tool_calls);
            need_comma = true;
        }
        if let Some(ref audio) = delta.audio {
            match serde_json::to_string(audio) {
                Ok(serialized) => {
                    if need_comma {
                        self.buf.push_str(JSON_COMMA_STR);
                    }
                    self.buf.push_str("\"audio\":");
                    self.buf.push_str(&serialized);
                    need_comma = true;
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to serialize SSE delta.audio");
                }
            }
        }
        if let Some(ref images) = delta.images {
            match serde_json::to_string(images) {
                Ok(serialized) => {
                    if need_comma {
                        self.buf.push_str(JSON_COMMA_STR);
                    }
                    self.buf.push_str("\"images\":");
                    self.buf.push_str(&serialized);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to serialize SSE delta.images");
                }
            }
        }

        match finish_reason {
            None => self.buf.push_str(JSON_FINISH_REASON_NULL),
            Some(reason) => {
                self.buf.push_str(JSON_FINISH_REASON_PREFIX);
                self.buf.push_str(finish_reason_as_str(reason));
                self.buf.push_str(JSON_FINISH_REASON_SUFFIX);
            }
        }

        if let Some(t) = timings {
            self.write_timings(t);
        }
        self.buf.push_str(JSON_CLOSE_BRACE);
    }

    /// Format an `OpenAI` `ChatCompletionChunk` content token delta JSON payload directly from
    /// `&str` without allocating a [`ChunkDelta`] or intermediate strings.
    pub fn format_openai_content_delta_json(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        content: &str,
    ) -> &str {
        self.buf.clear();
        self.write_chunk_header(meta);
        self.buf.push_str(JSON_MID_CHOICES_OPEN);
        self.buf.push_str(JSON_DELTA_CONTENT_PREFIX);
        write_json_escaped_str(&mut self.buf, content);
        self.buf.push_str(JSON_QUOTE_STR);
        self.buf.push_str(JSON_FINISH_REASON_NULL);
        self.buf.push_str(JSON_CLOSE_BRACE);
        &self.buf
    }

    fn write_openai_content_delta_sse(&mut self, meta: &SseChunkMetadata<'_>, content: &str) {
        self.buf.clear();
        self.buf.push_str(names::SSE_DATA_PREFIX);
        self.write_chunk_header(meta);
        self.buf.push_str(JSON_MID_CHOICES_OPEN);
        self.buf.push_str(JSON_DELTA_CONTENT_PREFIX);
        write_json_escaped_str(&mut self.buf, content);
        self.buf.push_str(JSON_QUOTE_STR);
        self.buf.push_str(JSON_FINISH_REASON_NULL);
        self.buf.push_str(JSON_CLOSE_BRACE);
        self.buf.push_str(SSE_FRAME_TRAILER);
    }

    /// Format a complete `OpenAI` `ChatCompletionChunk` SSE frame (`data: {...}\n\n`) for a
    /// content token delta directly from `&str` with zero heap allocations after warmup.
    pub fn format_openai_content_delta_sse(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        content: &str,
    ) -> &str {
        self.write_openai_content_delta_sse(meta, content);
        &self.buf
    }

    /// Format an `OpenAI` `ChatCompletionChunk` reasoning token delta JSON payload directly from
    /// `&str` without allocating a [`ChunkDelta`] or intermediate strings.
    pub fn format_openai_reasoning_delta_json(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        reasoning: &str,
    ) -> &str {
        self.buf.clear();
        self.write_chunk_header(meta);
        self.buf.push_str(JSON_MID_CHOICES_OPEN);
        self.buf.push_str(JSON_DELTA_REASONING_PREFIX);
        write_json_escaped_str(&mut self.buf, reasoning);
        self.buf.push_str(JSON_QUOTE_STR);
        self.buf.push_str(JSON_FINISH_REASON_NULL);
        self.buf.push_str(JSON_CLOSE_BRACE);
        &self.buf
    }

    /// Format an `OpenAI` `ChatCompletionChunk` JSON payload into this buffer with zero heap allocations.
    pub fn format_openai_chunk_json(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        delta: &ChunkDelta,
        finish_reason: Option<FinishReason>,
        timings: Option<&ResponseTimings>,
    ) -> &str {
        self.buf.clear();
        self.write_openai_chunk_body(meta, delta, finish_reason, timings);
        &self.buf
    }

    /// Format a complete `OpenAI` `ChatCompletionChunk` wire SSE frame (`data: <json>\n\n`)
    /// into this buffer with zero heap allocations after warmup.
    pub fn format_openai_sse_frame(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        delta: &ChunkDelta,
        finish_reason: Option<FinishReason>,
        timings: Option<&ResponseTimings>,
    ) -> &str {
        self.buf.clear();
        self.buf.push_str(names::SSE_DATA_PREFIX);
        self.write_openai_chunk_body(meta, delta, finish_reason, timings);
        self.buf.push_str(SSE_FRAME_TRAILER);
        &self.buf
    }

    /// Format the final `OpenAI` usage chunk JSON (`choices: []`, `usage: {...}`) into this buffer.
    pub fn format_openai_usage_chunk_json(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        usage: &UsageInfo,
        timings: Option<&ResponseTimings>,
    ) -> &str {
        self.buf.clear();
        self.write_chunk_header(meta);
        self.buf.push_str(JSON_MID_EMPTY_CHOICES);
        self.buf.push_str(JSON_USAGE_PREFIX);
        write_usize_decimal(&mut self.buf, usage.prompt_tokens);
        self.buf.push_str(JSON_USAGE_COMPLETION_PREFIX);
        write_usize_decimal(&mut self.buf, usage.completion_tokens);
        self.buf.push_str(JSON_USAGE_TOTAL_PREFIX);
        write_usize_decimal(&mut self.buf, usage.total_tokens);
        if let Some(ref details) = usage.prompt_tokens_details {
            if let Some(cached) = details.cached_tokens {
                self.buf.push_str(JSON_USAGE_CACHED_PREFIX);
                write_usize_decimal(&mut self.buf, cached);
                self.buf.push_str(JSON_USAGE_CACHED_SUFFIX);
            } else {
                self.buf.push_str(JSON_USAGE_CACHED_EMPTY);
                self.buf.push_str(JSON_CLOSE_BRACE);
            }
        } else {
            self.buf.push_str(JSON_CLOSE_BRACE);
        }
        if let Some(t) = timings {
            self.write_timings(t);
        }
        self.buf.push_str(JSON_CLOSE_BRACE);
        &self.buf
    }
}

/// Execute `f` with mutable access to the thread-local reusable [`SseByteBuffer`] (`L152.E.1`).
pub fn with_tls_sse_buffer<F, R>(f: F) -> R
where
    F: FnOnce(&mut SseByteBuffer) -> R,
{
    TLS_SSE_BUFFER.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => f(&mut guard),
        Err(borrow_err) => {
            tracing::trace!(error = %borrow_err, "re-entrant TLS SSE buffer borrow; using fallback");
            let mut fallback = SseByteBuffer::new();
            f(&mut fallback)
        }
    })
}

/// Format a compact SSE content delta (`data: {"choices":[{"delta":{"content":"..."}}]}\n\n`)
/// using the thread-local [`SseByteBuffer`] and pass the borrowed frame to `f` with zero heap allocations.
pub fn format_sse_chat_delta_zero_alloc<F, R>(content: &str, f: F) -> R
where
    F: FnOnce(&str) -> R,
{
    with_tls_sse_buffer(|buf| {
        let frame = buf.format_chat_delta(content);
        f(frame)
    })
}

/// Format a full `OpenAI` `ChatCompletionChunk` SSE frame (`data: {...}\n\n`) using the
/// thread-local [`SseByteBuffer`] and pass the borrowed frame to `f` with zero heap allocations.
pub fn format_sse_openai_chunk_zero_alloc<F, R>(
    meta: &SseChunkMetadata<'_>,
    delta: &ChunkDelta,
    finish_reason: Option<FinishReason>,
    f: F,
) -> R
where
    F: FnOnce(&str) -> R,
{
    with_tls_sse_buffer(|buf| {
        let frame = buf.format_openai_sse_frame(meta, delta, finish_reason, None);
        f(frame)
    })
}

#[derive(serde::Serialize)]
struct FlmLifecycleEmptyDelta {}

#[derive(serde::Serialize)]
struct FlmLifecycleChoice {
    index: usize,
    delta: FlmLifecycleEmptyDelta,
    finish_reason: Option<&'static str>,
}

#[derive(serde::Serialize)]
struct FlmLifecycleEventPayload<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    #[serde(rename = "type")]
    event_type: &'a str,
    choices: [FlmLifecycleChoice; 1],
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

/// Format a native `flm.*` lifecycle SSE JSON payload from `meta`, `event_name`, and `fields`.
#[must_use]
pub fn format_flm_lifecycle_event_payload(
    meta: &SseChunkMetadata<'_>,
    event_name: &str,
    mut fields: serde_json::Map<String, serde_json::Value>,
) -> String {
    fields.retain(|key, _| {
        !matches!(
            key.as_str(),
            LIFECYCLE_FIELD_ID
                | LIFECYCLE_FIELD_OBJECT
                | LIFECYCLE_FIELD_CREATED
                | LIFECYCLE_FIELD_MODEL
                | LIFECYCLE_FIELD_TYPE
                | LIFECYCLE_FIELD_CHOICES
        )
    });
    let payload = FlmLifecycleEventPayload {
        id: meta.id,
        object: names::OBJECT_CHAT_COMPLETION_CHUNK,
        created: meta.created,
        model: meta.model,
        event_type: event_name,
        choices: [FlmLifecycleChoice {
            index: 0,
            delta: FlmLifecycleEmptyDelta {},
            finish_reason: None,
        }],
        extra: fields,
    };
    serde_json::to_string(&payload).unwrap_or_else(|err| {
        tracing::error!(error = %err, event_name, "failed serializing FlmLifecycleEventPayload");
        EMPTY_JSON_OBJECT.to_owned()
    })
}

#[derive(Debug)]
struct SsePoolInner {
    buffers: Mutex<Vec<SseByteBuffer>>,
    max_pooled_buffers: usize,
    buffer_capacity: usize,
}

impl SsePoolInner {
    fn release(&self, mut buffer: SseByteBuffer) {
        buffer.clear();
        let mut guard = match self.buffers.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.len() < self.max_pooled_buffers {
            guard.push(buffer);
        }
    }
}

/// Thread-safe object pool of preallocated [`SseByteBuffer`] instances for zero-allocation
/// SSE channel and stream chunk recycling (`L152.E.1`).
#[derive(Debug, Clone)]
pub struct SseByteBufferPool {
    inner: Arc<SsePoolInner>,
}

impl Default for SseByteBufferPool {
    fn default() -> Self {
        Self::new(DEFAULT_SSE_POOL_CAPACITY, DEFAULT_SSE_BUFFER_CAPACITY)
    }
}

impl SseByteBufferPool {
    /// Create a pre-warmed [`SseByteBufferPool`] with `max_pooled_buffers` buffers each
    /// preallocated to `buffer_capacity` bytes.
    #[must_use]
    pub fn new(max_pooled_buffers: usize, buffer_capacity: usize) -> Self {
        let cap = max_pooled_buffers.max(1);
        let buf_cap = buffer_capacity.max(DEFAULT_SSE_BUFFER_CAPACITY);
        let mut buffers = Vec::with_capacity(cap);
        for _ in 0..cap {
            buffers.push(SseByteBuffer::with_capacity(buf_cap));
        }
        Self {
            inner: Arc::new(SsePoolInner {
                buffers: Mutex::new(buffers),
                max_pooled_buffers: cap,
                buffer_capacity: buf_cap,
            }),
        }
    }

    /// Access the process-wide shared [`SseByteBufferPool`].
    #[must_use]
    pub fn global() -> &'static Self {
        GLOBAL_SSE_BUFFER_POOL.get_or_init(Self::default)
    }

    /// Acquire a cleared [`PooledSseChunk`] from the pool (or allocate one if the pool is exhausted).
    #[must_use]
    pub fn acquire(&self) -> PooledSseChunk {
        let maybe_buf = {
            let mut guard = match self.inner.buffers.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.pop()
        };
        let mut buffer = match maybe_buf {
            Some(b) => b,
            None => SseByteBuffer::with_capacity(self.inner.buffer_capacity),
        };
        buffer.clear();
        PooledSseChunk {
            buffer,
            pool: Arc::clone(&self.inner),
        }
    }

    /// Acquire a [`PooledSseChunk`] populated with `text`.
    #[must_use]
    pub fn acquire_with_text(&self, text: &str) -> PooledSseChunk {
        let mut chunk = self.acquire();
        chunk.buffer.push_str(text);
        chunk
    }

    /// Acquire a [`PooledSseChunk`] formatted with a compact SSE chat delta frame.
    #[must_use]
    pub fn acquire_chat_delta(&self, content: &str) -> PooledSseChunk {
        let mut chunk = self.acquire();
        chunk.buffer.write_chat_delta(content);
        chunk
    }

    /// Acquire a [`PooledSseChunk`] formatted with a full `OpenAI` `ChatCompletionChunk` SSE frame.
    #[must_use]
    pub fn acquire_openai_content_sse(
        &self,
        meta: &SseChunkMetadata<'_>,
        content: &str,
    ) -> PooledSseChunk {
        let mut chunk = self.acquire();
        chunk.buffer.write_openai_content_delta_sse(meta, content);
        chunk
    }

    /// Return the number of buffers currently available in the pool.
    #[must_use]
    pub fn available_count(&self) -> usize {
        match self.inner.buffers.lock() {
            Ok(g) => g.len(),
            Err(poisoned) => poisoned.into_inner().len(),
        }
    }

    /// Return the maximum number of buffers retained by the pool.
    #[must_use]
    pub fn max_pool_capacity(&self) -> usize {
        self.inner.max_pooled_buffers
    }
}

/// RAII handle wrapping a pooled [`SseByteBuffer`] that automatically clears and returns
/// its backing capacity to the originating [`SseByteBufferPool`] when dropped (`L152.E.1`).
#[derive(Debug)]
pub struct PooledSseChunk {
    buffer: SseByteBuffer,
    pool: Arc<SsePoolInner>,
}

impl PooledSseChunk {
    /// Return the current UTF-8 string slice stored in this pooled chunk.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.buffer.as_str()
    }

    /// Return the current UTF-8 byte slice stored in this pooled chunk.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8] {
        self.buffer.as_bytes()
    }

    /// Return the byte length of the current payload.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Return whether the current payload is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Return the preallocated byte capacity of this pooled chunk.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    /// Access the underlying [`SseByteBuffer`] mutably.
    pub const fn buffer_mut(&mut self) -> &mut SseByteBuffer {
        &mut self.buffer
    }

    /// Format a compact SSE content delta (`data: {"choices":[{"delta":{"content":"..."}}]}\n\n`)
    /// in place into this pooled chunk.
    pub fn format_chat_delta(&mut self, content: &str) -> &str {
        self.buffer.format_chat_delta(content)
    }

    /// Format a full `OpenAI` `ChatCompletionChunk` content delta SSE frame in place.
    pub fn format_openai_content_delta_sse(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        content: &str,
    ) -> &str {
        self.buffer.format_openai_content_delta_sse(meta, content)
    }

    /// Format an arbitrary `OpenAI` `ChatCompletionChunk` SSE frame in place.
    pub fn format_openai_sse_frame(
        &mut self,
        meta: &SseChunkMetadata<'_>,
        delta: &ChunkDelta,
        finish_reason: Option<FinishReason>,
        timings: Option<&ResponseTimings>,
    ) -> &str {
        self.buffer
            .format_openai_sse_frame(meta, delta, finish_reason, timings)
    }
}

impl Drop for PooledSseChunk {
    fn drop(&mut self) {
        let taken = std::mem::replace(&mut self.buffer, SseByteBuffer::empty());
        if taken.capacity() > 0 {
            self.pool.release(taken);
        }
    }
}

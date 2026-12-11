//! SSE framing parser and streaming event types for remote inference.
//!
//! Enforces `docs/design/serve.md` §16.6: strongly-typed event streams for content deltas,
//! reasoning tokens, parallel tool calls, `completion_id`-scoped `id:` deduplication, and
//! explicit `StreamTruncated` detection on premature EOF before `[DONE]`.

#![forbid(unsafe_code)]

use futures::StreamExt;

use crate::{
    api::dto::{ChatCompletionChunk, ChatCompletionChunkDeltaToolCall},
    client::error::RemoteClientError,
    detokenize::Utf8ByteDecoder,
    names::{SSE_DATA_PREFIX, SSE_DONE_PAYLOAD},
};

const SSE_EVENT_PREFIX: &str = "event:";
const SSE_ID_PREFIX: &str = "id:";
const SSE_RETRY_PREFIX: &str = "retry:";
const SSE_EVENT_REPLAY_GAP: &str = "flm.replay_gap";
const SSE_EVENT_ERROR: &str = "error";
const SSE_EVENT_PING: &str = "ping";
const FINISH_STOP: &str = "stop";
const FINISH_LENGTH: &str = "length";
const FINISH_CONTENT_FILTER: &str = "content_filter";
const FINISH_TOOL_CALLS: &str = "tool_calls";
const FINISH_CANCEL: &str = "cancel";

/// Maximum buffered UTF-8 bytes (`8 MiB`) retained in [`SseLineDecoder`] before rejecting an
/// unterminated SSE frame (`P2-4`).
pub const MAX_SSE_LINE_BUFFER_BYTES: usize = 8 * 1024 * 1024;

#[derive(serde::Deserialize)]
struct ReplayGapWirePayload {
    #[serde(default)]
    missed_from_seq: u64,
    #[serde(default)]
    resumed_at_seq: u64,
}

#[derive(serde::Deserialize)]
struct FlatMessageErrorPayload {
    #[serde(default)]
    message: Option<String>,
}

/// Events emitted during remote streaming inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteTokenEvent {
    /// Standard generated content text delta.
    Content(String),
    /// Reasoning channel content delta.
    Reasoning(String),
    /// Streaming tool call delta.
    ToolCall(ChatCompletionChunkDeltaToolCall),
    /// Completion stream finished.
    Done {
        /// Reason completion stopped, if provided.
        finish_reason: Option<String>,
    },
    /// An error occurred during streaming.
    Error(String),
}

/// Convenience alias for [`RemoteTokenEvent`].
pub type TokenEvent = RemoteTokenEvent;

/// Boxed stream alias compatible with target thread-safety constraints.
#[cfg(not(target_arch = "wasm32"))]
pub type RemoteStream<T> = futures::stream::BoxStream<'static, T>;

/// Boxed stream alias compatible with target thread-safety constraints (single-threaded for wasm32).
#[cfg(target_arch = "wasm32")]
pub type RemoteStream<T> = futures::stream::LocalBoxStream<'static, T>;

fn parse_replay_id_pair(raw_id: &str) -> Option<(&str, u64)> {
    let (comp_id, seq_str) = raw_id.trim().rsplit_once(':')?;
    let trimmed_cid = comp_id.trim();
    if trimmed_cid.is_empty() {
        return None;
    }
    let seq = match seq_str.trim().parse::<u64>() {
        Ok(val) => val,
        Err(err) => {
            tracing::trace!(error = %err, raw_id, "SSE id is not <completion_id>:<seq>");
            return None;
        }
    };
    Some((trimmed_cid, seq))
}

fn extract_sse_error_message(payload: &str) -> String {
    match serde_json::from_str::<crate::error::ErrorResponse>(payload) {
        Ok(env) if !env.error.message.trim().is_empty() => return env.error.message,
        Ok(_) => {}
        Err(_not_openai_err) => {}
    }
    match serde_json::from_str::<FlatMessageErrorPayload>(payload) {
        Ok(flat) => {
            if let Some(msg) = flat.message.filter(|s| !s.trim().is_empty()) {
                return msg;
            }
        }
        Err(_not_flat_err) => {}
    }
    payload.to_owned()
}

fn parse_sse_line_events_with_event_name(
    line: &str,
    event_name: Option<&str>,
) -> Result<Vec<RemoteTokenEvent>, RemoteClientError> {
    let trimmed = line.trim();
    if trimmed.is_empty()
        || trimmed.starts_with(':')
        || trimmed.starts_with(SSE_EVENT_PREFIX)
        || trimmed.starts_with(SSE_ID_PREFIX)
        || trimmed.starts_with(SSE_RETRY_PREFIX)
    {
        return Ok(Vec::new());
    }

    let payload = if let Some(rest) = trimmed.strip_prefix(SSE_DATA_PREFIX) {
        rest.trim()
    } else if trimmed.starts_with('{') {
        trimmed
    } else {
        return Ok(Vec::new());
    };

    if payload == SSE_DONE_PAYLOAD {
        return Ok(vec![RemoteTokenEvent::Done {
            finish_reason: None,
        }]);
    }

    if let Some(ev_type) = event_name {
        if ev_type.eq_ignore_ascii_case(SSE_EVENT_REPLAY_GAP) {
            let parsed = serde_json::from_str::<ReplayGapWirePayload>(payload).unwrap_or(
                ReplayGapWirePayload {
                    missed_from_seq: 0,
                    resumed_at_seq: 0,
                },
            );
            return Err(RemoteClientError::ReplayGap {
                missed_from_seq: parsed.missed_from_seq,
                resumed_at_seq: parsed.resumed_at_seq,
            });
        }
        if ev_type.eq_ignore_ascii_case(SSE_EVENT_ERROR) {
            return Ok(vec![RemoteTokenEvent::Error(extract_sse_error_message(
                payload,
            ))]);
        }
        if ev_type.eq_ignore_ascii_case(SSE_EVENT_PING) {
            return Ok(Vec::new());
        }
    }

    let chunk: ChatCompletionChunk = serde_json::from_str(payload)?;
    let Some(choice) = chunk.choices.into_iter().next() else {
        return Ok(Vec::new());
    };

    let mut out = Vec::new();
    if let Some(tool_calls) = choice.delta.tool_calls {
        for tool_call in tool_calls {
            out.push(RemoteTokenEvent::ToolCall(tool_call));
        }
    }

    if let Some(reasoning) = choice.delta.reasoning_content
        && !reasoning.is_empty()
    {
        out.push(RemoteTokenEvent::Reasoning(reasoning));
    }

    if let Some(content) = choice.delta.content
        && !content.is_empty()
    {
        out.push(RemoteTokenEvent::Content(content));
    }

    if let Some(reason) = choice.finish_reason {
        let mapped = match reason {
            crate::api::dto::FinishReason::Stop => FINISH_STOP,
            crate::api::dto::FinishReason::Length => FINISH_LENGTH,
            crate::api::dto::FinishReason::ContentFilter => FINISH_CONTENT_FILTER,
            crate::api::dto::FinishReason::ToolCalls => FINISH_TOOL_CALLS,
            crate::api::dto::FinishReason::Cancel => FINISH_CANCEL,
        };
        out.push(RemoteTokenEvent::Done {
            finish_reason: Some(mapped.to_owned()),
        });
    }

    Ok(out)
}

/// Parse a single raw SSE line into an optional [`RemoteTokenEvent`].
///
/// # Errors
/// Returns [`RemoteClientError::Json`] if payload JSON parsing fails.
pub fn parse_sse_line(line: &str) -> Result<Option<RemoteTokenEvent>, RemoteClientError> {
    let mut events = parse_sse_line_events_with_event_name(line, None)?;
    if events.is_empty() {
        Ok(None)
    } else {
        Ok(Some(events.remove(0)))
    }
}

/// Helper parsing a single SSE line into an event and updating the done flag.
///
/// # Errors
/// Returns [`RemoteClientError`] if JSON parsing fails.
pub fn parse_sse_line_event(
    line: &str,
    done: &mut bool,
) -> Result<Option<RemoteTokenEvent>, RemoteClientError> {
    match parse_sse_line(line) {
        Ok(Some(event)) => {
            if matches!(event, RemoteTokenEvent::Done { .. }) {
                *done = true;
            }
            Ok(Some(event))
        }
        Ok(None) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Helper decoding a chunk of bytes into SSE events with `completion_id`-scoped `id:` deduplication.
///
/// # Errors
/// Returns [`RemoteClientError`] on payload parsing errors or cross-completion `id:` splicing.
pub fn decode_chunk_to_events(
    chunk_bytes: &[u8],
    decoder: &mut SseLineDecoder,
    done: &mut bool,
    pending: &mut std::collections::VecDeque<RemoteTokenEvent>,
) -> Result<(), RemoteClientError> {
    let lines = decoder.push_bytes(chunk_bytes);
    if decoder.take_buffer_overflow() {
        return Err(RemoteClientError::Stream(format!(
            "SSE line exceeded maximum buffer size ({MAX_SSE_LINE_BUFFER_BYTES} bytes)"
        )));
    }
    for line in &lines {
        let trimmed = line.trim();
        if let Some(ev_rest) = trimmed.strip_prefix(SSE_EVENT_PREFIX) {
            let ev_val = ev_rest.trim();
            decoder.current_event_name = (!ev_val.is_empty()).then(|| ev_val.to_owned());
            continue;
        }
        if let Some(id_rest) = trimmed.strip_prefix(SSE_ID_PREFIX) {
            let id_val = id_rest.trim();
            if !id_val.is_empty() {
                decoder.record_and_validate_event_id(id_val)?;
            }
            continue;
        }
        let is_data_line = trimmed.starts_with(SSE_DATA_PREFIX) || trimmed.starts_with('{');
        let active_event_name = if is_data_line {
            decoder.current_event_name.take()
        } else {
            None
        };
        if decoder.skip_current_event_data && is_data_line {
            decoder.skip_current_event_data = false;
            if active_event_name
                .as_deref()
                .is_none_or(|ev| !ev.eq_ignore_ascii_case(SSE_EVENT_REPLAY_GAP))
            {
                continue;
            }
        }
        let events = parse_sse_line_events_with_event_name(line, active_event_name.as_deref())?;
        for event in events {
            match event {
                RemoteTokenEvent::Done { .. } => {
                    if *done {
                        continue;
                    }
                    *done = true;
                    pending.push_back(event);
                }
                RemoteTokenEvent::ToolCall(mut tc) => {
                    let has_header_name = tc
                        .function
                        .as_ref()
                        .and_then(|f| f.name.as_deref())
                        .is_some_and(|n| !n.trim().is_empty());
                    let has_non_empty_id = tc.id.as_deref().is_some_and(|id| !id.trim().is_empty());
                    if has_header_name
                        && has_non_empty_id
                        && !decoder.announced_tool_indices.insert(tc.index)
                    {
                        tc.id = None;
                        tc.tool_type = None;
                        if let Some(ref mut func) = tc.function {
                            func.name = None;
                            if func.arguments.as_deref().is_none_or(str::is_empty) {
                                continue;
                            }
                        }
                    }
                    pending.push_back(RemoteTokenEvent::ToolCall(tc));
                }
                other => pending.push_back(other),
            }
        }
    }
    Ok(())
}

/// State machine for accumulating and splitting SSE lines across network byte chunks.
#[derive(Debug, Default)]
pub struct SseLineDecoder {
    utf8_decoder: Utf8ByteDecoder,
    buffer: String,
    last_event_id: Option<String>,
    expected_completion_id: Option<String>,
    highest_seen_seq: Option<u64>,
    current_event_name: Option<String>,
    announced_tool_indices: std::collections::BTreeSet<usize>,
    skip_current_event_data: bool,
    buffer_overflowed: bool,
}

impl SseLineDecoder {
    /// Create a new decoder with an empty buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            utf8_decoder: Utf8ByteDecoder::new(),
            buffer: String::new(),
            last_event_id: None,
            expected_completion_id: None,
            highest_seen_seq: None,
            current_event_name: None,
            announced_tool_indices: std::collections::BTreeSet::new(),
            skip_current_event_data: false,
            buffer_overflowed: false,
        }
    }

    /// Create a decoder pinned to an expected `completion_id` for strict `id:` scoping.
    #[must_use]
    pub const fn with_expected_completion_id(completion_id: Option<String>) -> Self {
        Self {
            utf8_decoder: Utf8ByteDecoder::new(),
            buffer: String::new(),
            last_event_id: None,
            expected_completion_id: completion_id,
            highest_seen_seq: None,
            current_event_name: None,
            announced_tool_indices: std::collections::BTreeSet::new(),
            skip_current_event_data: false,
            buffer_overflowed: false,
        }
    }

    /// Reset partial byte/line buffers across an SSE reconnect while preserving `completion_id` and `seq` watermarks.
    pub fn reset_for_reconnect(&mut self) {
        self.utf8_decoder = Utf8ByteDecoder::new();
        self.buffer.clear();
        self.current_event_name = None;
        self.skip_current_event_data = false;
        self.buffer_overflowed = false;
    }

    const fn take_buffer_overflow(&mut self) -> bool {
        let was = self.buffer_overflowed;
        self.buffer_overflowed = false;
        was
    }

    fn record_and_validate_event_id(&mut self, id_val: &str) -> Result<(), RemoteClientError> {
        if let Some((comp_id, seq)) = parse_replay_id_pair(id_val) {
            if let Some(ref expected) = self.expected_completion_id {
                if expected != comp_id {
                    return Err(RemoteClientError::Stream(format!(
                        "Cross-completion SSE splicing rejected: expected completion '{expected}', got '{comp_id}'"
                    )));
                }
            } else {
                self.expected_completion_id = Some(comp_id.to_owned());
            }
            if self.highest_seen_seq.is_some_and(|prev| seq <= prev) {
                self.skip_current_event_data = true;
                return Ok(());
            }
            self.highest_seen_seq = Some(seq);
        }
        self.skip_current_event_data = false;
        self.last_event_id = Some(id_val.to_owned());
        Ok(())
    }

    /// Return the most recent SSE `id:` field value observed by this decoder.
    #[must_use]
    pub fn last_event_id(&self) -> Option<&str> {
        self.last_event_id.as_deref()
    }

    /// Seed or update the most recent SSE `id:` field value.
    pub fn set_last_event_id(&mut self, id: Option<String>) {
        if let Some(ref raw) = id
            && let Some((cid, seq)) = parse_replay_id_pair(raw)
        {
            if self.expected_completion_id.is_none() {
                self.expected_completion_id = Some(cid.to_owned());
            }
            self.highest_seen_seq = Some(self.highest_seen_seq.map_or(seq, |p| p.max(seq)));
        }
        self.last_event_id = id;
    }

    /// Push incoming byte chunk, decoding valid UTF-8 and extracting completed lines.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<String> {
        if self.buffer.len().saturating_add(bytes.len()) > MAX_SSE_LINE_BUFFER_BYTES
            && !bytes.contains(&b'\n')
        {
            self.buffer.clear();
            self.buffer_overflowed = true;
            return Vec::new();
        }
        if let Some(valid_str) = self.utf8_decoder.feed_bytes(bytes) {
            self.buffer.push_str(&valid_str);
        }
        let mut lines = Vec::new();

        while let Some(idx) = self.buffer.find('\n') {
            if idx > MAX_SSE_LINE_BUFFER_BYTES {
                self.buffer.clear();
                self.buffer_overflowed = true;
                return Vec::new();
            }
            let line = self.buffer.drain(..=idx).collect::<String>();
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if !trimmed.is_empty() {
                lines.push(trimmed.to_owned());
            }
        }
        if self.buffer.len() > MAX_SSE_LINE_BUFFER_BYTES {
            self.buffer.clear();
            self.buffer_overflowed = true;
            return Vec::new();
        }

        lines
    }

    /// Push incoming chunk text and extract all completed lines.
    pub fn push_chunk(&mut self, chunk: &str) -> Vec<String> {
        self.push_bytes(chunk.as_bytes())
    }

    /// Check whether an unterminated trailing buffer holds a bare `data: [DONE]` marker; otherwise
    /// discard incomplete mid-line bytes without fabricating content events.
    ///
    /// # Errors
    /// Returns [`RemoteClientError::StreamTruncated`] if non-empty incomplete bytes remain at EOF
    /// without a `[DONE]` sentinel.
    pub fn take_trailing_done_or_discard(&mut self) -> Result<bool, RemoteClientError> {
        if let Some(tail) = self.utf8_decoder.flush() {
            self.buffer.push_str(&tail);
        }
        let trimmed = self.buffer.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        let maybe_done = trimmed
            .strip_prefix(SSE_DATA_PREFIX)
            .is_some_and(|rest| rest.trim() == SSE_DONE_PAYLOAD);
        let snippet = trimmed.chars().take(64).collect::<String>();
        self.buffer.clear();
        if maybe_done {
            Ok(true)
        } else {
            Err(RemoteClientError::StreamTruncated(format!(
                "SSE stream closed mid-line with incomplete frame '{snippet}'"
            )))
        }
    }

    /// Flush any remaining buffered content as a final line.
    pub fn finish(&mut self) -> Option<String> {
        if let Some(tail) = self.utf8_decoder.flush() {
            self.buffer.push_str(&tail);
        }
        let trimmed = self.buffer.trim();
        if trimmed.is_empty() {
            None
        } else {
            let out = trimmed.to_owned();
            self.buffer.clear();
            Some(out)
        }
    }
}

async fn next_sse_stream_step<S, B>(
    mut state: (
        S,
        SseLineDecoder,
        bool,
        std::collections::VecDeque<RemoteTokenEvent>,
    ),
) -> Option<(
    Result<RemoteTokenEvent, RemoteClientError>,
    (
        S,
        SseLineDecoder,
        bool,
        std::collections::VecDeque<RemoteTokenEvent>,
    ),
)>
where
    S: futures::Stream<Item = Result<B, reqwest::Error>> + Unpin,
    B: AsRef<[u8]>,
{
    let (ref mut stream, ref mut decoder, ref mut done, ref mut pending) = state;
    if let Some(next_event) = pending.pop_front() {
        return Some((Ok(next_event), state));
    }

    if *done {
        return None;
    }

    while let Some(chunk_res) = stream.next().await {
        let chunk_bytes = match chunk_res {
            Ok(b) => b,
            Err(e) => {
                return Some((
                    Err(RemoteClientError::Http(e)),
                    (state.0, state.1, true, state.3),
                ));
            }
        };

        if let Err(e) = decode_chunk_to_events(chunk_bytes.as_ref(), decoder, done, pending) {
            return Some((Err(e), (state.0, state.1, true, state.3)));
        }

        if let Some(next_event) = pending.pop_front() {
            return Some((Ok(next_event), state));
        }

        if *done {
            return None;
        }
    }

    match decoder.take_trailing_done_or_discard() {
        Ok(true) => Some((
            Ok(RemoteTokenEvent::Done {
                finish_reason: None,
            }),
            (state.0, state.1, true, state.3),
        )),
        Ok(false) => Some((
            Err(RemoteClientError::StreamTruncated(
                "Remote SSE stream reached EOF before [DONE]".to_owned(),
            )),
            (state.0, state.1, true, state.3),
        )),
        Err(trunc_err) => Some((Err(trunc_err), (state.0, state.1, true, state.3))),
    }
}

/// Wrap a raw stream of SSE token events in a platform-appropriate boxed stream.
#[cfg(not(target_arch = "wasm32"))]
pub fn wrap_platform_stream<S>(
    stream: S,
) -> RemoteStream<Result<RemoteTokenEvent, RemoteClientError>>
where
    S: futures::Stream<Item = Result<RemoteTokenEvent, RemoteClientError>> + Send + 'static,
{
    stream.boxed()
}

/// Wrap a raw stream of SSE token events in a platform-appropriate local boxed stream.
#[cfg(target_arch = "wasm32")]
pub fn wrap_platform_stream<S>(
    stream: S,
) -> RemoteStream<Result<RemoteTokenEvent, RemoteClientError>>
where
    S: futures::Stream<Item = Result<RemoteTokenEvent, RemoteClientError>> + 'static,
{
    stream.boxed_local()
}

/// Construct a [`RemoteStream`] from a byte stream emitted by reqwest (desktop).
#[cfg(not(target_arch = "wasm32"))]
pub fn create_remote_event_stream<S, B>(
    byte_stream: S,
) -> RemoteStream<Result<RemoteTokenEvent, RemoteClientError>>
where
    S: futures::Stream<Item = Result<B, reqwest::Error>> + Send + Unpin + 'static,
    B: AsRef<[u8]> + Send + 'static,
{
    let initial_state = (
        byte_stream,
        SseLineDecoder::new(),
        false,
        std::collections::VecDeque::<RemoteTokenEvent>::new(),
    );
    let event_stream = futures::stream::unfold(initial_state, next_sse_stream_step);
    wrap_platform_stream(event_stream)
}

/// Construct a [`RemoteStream`] from a byte stream emitted by reqwest (wasm32).
#[cfg(target_arch = "wasm32")]
pub fn create_remote_event_stream<S, B>(
    byte_stream: S,
) -> RemoteStream<Result<RemoteTokenEvent, RemoteClientError>>
where
    S: futures::Stream<Item = Result<B, reqwest::Error>> + Unpin + 'static,
    B: AsRef<[u8]> + 'static,
{
    let initial_state = (
        byte_stream,
        SseLineDecoder::new(),
        false,
        std::collections::VecDeque::<RemoteTokenEvent>::new(),
    );
    let event_stream = futures::stream::unfold(initial_state, next_sse_stream_step);
    wrap_platform_stream(event_stream)
}

#[cfg(test)]
mod sse_tool_header_dedup_tests {
    use super::{RemoteTokenEvent, SseLineDecoder, decode_chunk_to_events};

    #[test]
    fn decode_chunk_to_events_deduplicates_repeated_tool_call_headers() {
        let mut decoder = SseLineDecoder::new();
        let mut done = false;
        let mut pending = std::collections::VecDeque::new();
        let raw_sse = concat!(
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",",
            "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",",
            "\"type\":\"function\",\"function\":{\"name\":\"write_file\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",",
            "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",",
            "\"type\":\"function\",\"function\":{\"name\":\"write_file\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",",
            "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",",
            "\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"p\\\":1}\"}}]},",
            "\"finish_reason\":null}]}\n\n",
            "data: [DONE]\n\n",
        );

        decode_chunk_to_events(raw_sse.as_bytes(), &mut decoder, &mut done, &mut pending)
            .expect("decode succeeds");
        assert!(done);
        let tool_events: Vec<_> = pending
            .into_iter()
            .filter_map(|e| match e {
                RemoteTokenEvent::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(tool_events.len(), 2);
        assert_eq!(tool_events[0].id.as_deref(), Some("call_0"));
        assert_eq!(
            tool_events[0]
                .function
                .as_ref()
                .and_then(|f| f.name.as_deref()),
            Some("write_file")
        );
        assert_eq!(tool_events[1].id, None);
        assert_eq!(
            tool_events[1]
                .function
                .as_ref()
                .and_then(|f| f.name.as_deref()),
            None
        );
        assert_eq!(
            tool_events[1]
                .function
                .as_ref()
                .and_then(|f| f.arguments.as_deref()),
            Some("{\"p\":1}")
        );
    }
}

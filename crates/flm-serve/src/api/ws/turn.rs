//! WebSocket turn execution and pooled token streaming for Flm native chat protocol (`L176.C.1`, `P1-8`, `P1-9`).

#![forbid(unsafe_code)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::extract::ws::{Message, Utf8Bytes, WebSocket};
use flm_agent::{StreamEvent, StreamingToolParser};
use flm_chat::{
    ChatError, ChatEvent, FinishReason, MessageId, ToolCallId, ToolName, TurnId, TurnStats, Usage,
    UserInput,
};
use flm_tokenizer::chat_template::{ChatMessage, ChatRole, ThinkingOption};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;

use crate::{
    api::sse_buffer_pool::{PooledSseChunk, SseByteBuffer, SseByteBufferPool},
    detokenize::Utf8ByteDecoder,
    names,
    state::AppState,
};

const WS_STREAM_BUFFER: usize = 256;
/// Maximum inbound text frames queued concurrently while a turn is actively streaming (`P1-9`).
pub const MAX_DEFERRED_WS_TEXT_FRAMES: usize = 32;
const WS_TOKEN_SEND_POLL_SLICE: Duration = Duration::from_millis(10);

const WS_DELTA_PREFIX: &str = "{\"type\":\"delta\",\"text\":\"";
const WS_REASONING_PREFIX: &str = "{\"type\":\"reasoning\",\"text\":\"";
const WS_TOOL_CALL_ID_PREFIX: &str = "{\"type\":\"tool_call\",\"id\":\"";
const WS_TOOL_CALL_NAME_MID: &str = "\",\"name\":\"";
const WS_TOOL_CALL_ARGS_MID: &str = "\",\"args_delta\":\"";
const WS_TURN_STARTED_PREFIX: &str = "{\"type\":\"turn_started\",\"turn\":\"";
const WS_TURN_STARTED_MSG_MID: &str = "\",\"message\":\"";
const WS_QUOTE_CLOSE_BRACE: &str = "\"}";

const JSON_CONTROL_LIMIT: u8 = 0x20;
const ESCAPE_QUOTE: &str = "\\\"";
const ESCAPE_BACKSLASH: &str = "\\\\";
const ESCAPE_NEWLINE: &str = "\\n";
const ESCAPE_CARRIAGE_RETURN: &str = "\\r";
const ESCAPE_TAB: &str = "\\t";
const ESCAPE_BACKSPACE: &str = "\\b";
const ESCAPE_FORM_FEED: &str = "\\f";
const UNICODE_CTRL_ESCAPES: [&str; 32] = [
    "\\u0000", "\\u0001", "\\u0002", "\\u0003", "\\u0004", "\\u0005", "\\u0006", "\\u0007", "\\b",
    "\\t", "\\n", "\\u000b", "\\f", "\\r", "\\u000e", "\\u000f", "\\u0010", "\\u0011", "\\u0012",
    "\\u0013", "\\u0014", "\\u0015", "\\u0016", "\\u0017", "\\u0018", "\\u0019", "\\u001a",
    "\\u001b", "\\u001c", "\\u001d", "\\u001e", "\\u001f",
];

static NEXT_WS_TURN_SEQ: AtomicU64 = AtomicU64::new(1);
static NEXT_WS_SOCKET_SEQ: AtomicU64 = AtomicU64::new(1);

const WS_SOCKET_SESSION_PREFIX: &str = "ws_sock_";
const WS_CONV_SESSION_PREFIX: &str = "ws_conv_";
const WS_STOP_ACTIVE_TURN_SENTINEL: &str = "active";
const MAX_WS_SESSION_ID_LEN: usize = 96;
const MILLIS_PER_SEC_F32: f32 = 1_000.0;

#[inline]
const fn needs_json_escape(byte: u8) -> bool {
    byte == b'"' || byte == b'\\' || byte < JSON_CONTROL_LIMIT
}

fn push_json_escaped_into_sse_buffer(buf: &mut SseByteBuffer, input: &str) {
    if !input.bytes().any(needs_json_escape) {
        buf.push_str(input);
        return;
    }
    let mut run_start = 0usize;
    for (idx, ch) in input.char_indices() {
        let code = ch as u32;
        if ch != '"' && ch != '\\' && code >= u32::from(JSON_CONTROL_LIMIT) {
            continue;
        }
        if idx > run_start
            && let Some(plain) = input.get(run_start..idx)
        {
            buf.push_str(plain);
        }
        match ch {
            '"' => buf.push_str(ESCAPE_QUOTE),
            '\\' => buf.push_str(ESCAPE_BACKSLASH),
            '\n' => buf.push_str(ESCAPE_NEWLINE),
            '\r' => buf.push_str(ESCAPE_CARRIAGE_RETURN),
            '\t' => buf.push_str(ESCAPE_TAB),
            '\u{0008}' => buf.push_str(ESCAPE_BACKSPACE),
            '\u{000C}' => buf.push_str(ESCAPE_FORM_FEED),
            _ => {
                if let Some(&esc_str) = UNICODE_CTRL_ESCAPES.get(code as usize) {
                    buf.push_str(esc_str);
                }
            }
        }
        run_start = idx + ch.len_utf8();
    }
    if run_start < input.len()
        && let Some(tail) = input.get(run_start..)
    {
        buf.push_str(tail);
    }
}

/// Send a raw WebSocket [`Message`] bounded by `write_timeout` (`P1-9`).
pub(super) async fn send_ws_message_bounded(
    socket: &mut WebSocket,
    msg: Message,
    write_timeout: Duration,
) -> bool {
    if write_timeout.is_zero() {
        return match socket.send(msg).await {
            Ok(()) => true,
            Err(err) => {
                tracing::debug!("WebSocket client disconnected: {err}");
                false
            }
        };
    }
    match tokio::time::timeout(write_timeout, socket.send(msg)).await {
        Ok(Ok(())) => true,
        Ok(Err(err)) => {
            tracing::debug!("WebSocket client disconnected: {err}");
            false
        }
        Err(elapsed) => {
            tracing::warn!("WebSocket send timed out after {write_timeout:?} ({elapsed})");
            false
        }
    }
}

/// Serialize a [`ChatEvent`] into a pooled [`PooledSseChunk`] buffer without allocating a fresh
/// `serde_json::to_string` buffer on streaming `Delta` / `Reasoning` / `ToolCall` frames (`L176.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if fallback JSON serialization fails on non-streaming terminal events.
pub fn format_ws_event_pooled(
    pool: &SseByteBufferPool,
    event: &ChatEvent,
) -> Result<PooledSseChunk, ChatError> {
    let mut chunk = pool.acquire();
    let buf = chunk.buffer_mut();
    match event {
        ChatEvent::Delta { text } => {
            buf.push_str(WS_DELTA_PREFIX);
            push_json_escaped_into_sse_buffer(buf, text);
            buf.push_str(WS_QUOTE_CLOSE_BRACE);
        }
        ChatEvent::Reasoning { text } => {
            buf.push_str(WS_REASONING_PREFIX);
            push_json_escaped_into_sse_buffer(buf, text);
            buf.push_str(WS_QUOTE_CLOSE_BRACE);
        }
        ChatEvent::ToolCall {
            id,
            name,
            args_delta,
        } => {
            buf.push_str(WS_TOOL_CALL_ID_PREFIX);
            push_json_escaped_into_sse_buffer(buf, id.as_str());
            buf.push_str(WS_TOOL_CALL_NAME_MID);
            push_json_escaped_into_sse_buffer(buf, name.as_str());
            buf.push_str(WS_TOOL_CALL_ARGS_MID);
            push_json_escaped_into_sse_buffer(buf, args_delta);
            buf.push_str(WS_QUOTE_CLOSE_BRACE);
        }
        ChatEvent::TurnStarted { turn, message } => {
            buf.push_str(WS_TURN_STARTED_PREFIX);
            push_json_escaped_into_sse_buffer(buf, turn.as_str());
            buf.push_str(WS_TURN_STARTED_MSG_MID);
            push_json_escaped_into_sse_buffer(buf, message.as_str());
            buf.push_str(WS_QUOTE_CLOSE_BRACE);
        }
        other => {
            let serialized = other.to_ws_json()?;
            buf.push_str(&serialized);
        }
    }
    Ok(chunk)
}

async fn send_event_pooled_with_timeout(
    socket: &mut WebSocket,
    pool: &SseByteBufferPool,
    event: &ChatEvent,
    write_timeout: Duration,
) -> bool {
    let pooled_json = match format_ws_event_pooled(pool, event) {
        Ok(chunk) => chunk,
        Err(e) => {
            tracing::warn!("Failed to serialize ChatEvent to WebSocket JSON: {e}");
            return false;
        }
    };
    let wire_text = Utf8Bytes::from(pooled_json.as_str());
    drop(pooled_json);
    send_ws_message_bounded(socket, Message::Text(wire_text), write_timeout).await
}

/// Send a [`ChatEvent`] with an explicit `write_timeout` (`P1-9`).
pub async fn send_event_with_timeout(
    socket: &mut WebSocket,
    event: &ChatEvent,
    write_timeout: Duration,
) -> bool {
    send_event_pooled_with_timeout(socket, SseByteBufferPool::global(), event, write_timeout).await
}

/// Send a [`ChatEvent`] serialized via the shared [`SseByteBufferPool`] over the WebSocket (`L176.C.1`).
pub async fn send_event(socket: &mut WebSocket, event: &ChatEvent) -> bool {
    send_event_with_timeout(
        socket,
        event,
        Duration::from_secs(crate::config::DEFAULT_WRITE_TIMEOUT_SECS),
    )
    .await
}

/// Filter [`StreamEvent`] items according to [`ThinkingOption`], stripping `StreamEvent::Reasoning`
/// (`<think>...</think>`) whenever `thinking == ThinkingOption::Off` (`SEC-05`, `L85.B.6`).
#[must_use]
pub fn filter_ws_events_for_thinking(
    events: Vec<StreamEvent>,
    thinking: ThinkingOption,
) -> Vec<StreamEvent> {
    if thinking == ThinkingOption::Off {
        events
            .into_iter()
            .filter(|ev| !matches!(ev, StreamEvent::Reasoning(_)))
            .collect()
    } else {
        events
    }
}

/// Parse a raw assistant turn through [`StreamingToolParser`] with `<think>` stripping (`SEC-05`, `L85.B.6`).
#[must_use]
pub fn parse_ws_assistant_turn(
    raw_output: &str,
    thinking: ThinkingOption,
) -> (Vec<StreamEvent>, String) {
    let mut parser = StreamingToolParser::new();
    let mut events = filter_ws_events_for_thinking(parser.push(raw_output), thinking);
    events.extend(filter_ws_events_for_thinking(parser.finish(), thinking));
    let mut clean_content = String::new();
    for ev in &events {
        if let StreamEvent::Content(text) = ev {
            clean_content.push_str(text);
        }
    }
    (events, clean_content)
}

/// Emit stream events (content delta, tool calls) to the WebSocket client via pooled buffers.
pub async fn emit_events(
    socket: &mut WebSocket,
    events: Vec<StreamEvent>,
    has_tool_calls: &mut bool,
) -> bool {
    emit_events_with_timeout(
        socket,
        events,
        has_tool_calls,
        Duration::from_secs(crate::config::DEFAULT_WRITE_TIMEOUT_SECS),
    )
    .await
}

async fn emit_events_with_timeout(
    socket: &mut WebSocket,
    events: Vec<StreamEvent>,
    has_tool_calls: &mut bool,
    write_timeout: Duration,
) -> bool {
    let pool = SseByteBufferPool::global();
    for event in events {
        let sent = match event {
            StreamEvent::Content(text) => {
                send_event_pooled_with_timeout(
                    socket,
                    pool,
                    &ChatEvent::Delta { text },
                    write_timeout,
                )
                .await
            }
            StreamEvent::Reasoning(text) => {
                send_event_pooled_with_timeout(
                    socket,
                    pool,
                    &ChatEvent::Reasoning { text },
                    write_timeout,
                )
                .await
            }
            StreamEvent::ToolCall(delta) => {
                *has_tool_calls = true;
                let tool_name = delta
                    .name
                    .unwrap_or_else(|| names::DEFAULT_FALLBACK_TOOL_NAME.to_owned());
                let call = ChatEvent::ToolCall {
                    id: ToolCallId::new(delta.id.as_str()),
                    name: ToolName::new(tool_name),
                    args_delta: delta.arguments_delta,
                };
                send_event_pooled_with_timeout(socket, pool, &call, write_timeout).await
            }
        };
        if !sent {
            return false;
        }
    }
    true
}

async fn emit_turn_start(socket: &mut WebSocket, write_timeout: Duration) -> Option<String> {
    let now_ms = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_millis(),
        Err(e) => {
            tracing::warn!("Clock skew before UNIX epoch: {e}");
            0
        }
    };
    let seq = NEXT_WS_TURN_SEQ.fetch_add(1, Ordering::Relaxed);
    let turn_id_str = format!("{}{now_ms}_{seq}", names::PREFIX_TURN_ID);
    let start_event = ChatEvent::TurnStarted {
        turn: TurnId::new(turn_id_str.clone()),
        message: MessageId::new(format!("{}{now_ms}_{seq}", names::PREFIX_MSG_ID)),
    };
    send_event_with_timeout(socket, &start_event, write_timeout)
        .await
        .then_some(turn_id_str)
}

/// Derive a safe, deterministic runtime session ID pinned to a conversation identifier and optional tenant (`L180.F`).
fn derive_pinned_conversation_session_id(conversation_id: &str, tenant: Option<&str>) -> String {
    let trimmed = conversation_id.trim();
    let tenant_tag = derive_ws_tenant_prefix(tenant);
    let is_safe_ascii = !trimmed.is_empty()
        && trimmed.len() <= MAX_WS_SESSION_ID_LEN
        && !trimmed.starts_with('.')
        && !trimmed.contains("..")
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'));
    if is_safe_ascii {
        return format!("{tenant_tag}{WS_CONV_SESSION_PREFIX}{trimmed}");
    }
    let digest: [u8; 32] = Sha256::digest(trimmed.as_bytes()).into();
    let prefix = digest
        .first_chunk::<8>()
        .map_or(0, |&b| u64::from_be_bytes(b));
    format!("{tenant_tag}{WS_CONV_SESSION_PREFIX}{prefix:016x}")
}

fn derive_ws_tenant_prefix(tenant: Option<&str>) -> String {
    let Some(raw) = tenant.map(str::trim).filter(|s| !s.is_empty()) else {
        return String::new();
    };
    let digest: [u8; 32] = Sha256::digest(raw.as_bytes()).into();
    let prefix = digest
        .first_chunk::<8>()
        .map_or(0, |&b| u64::from_be_bytes(b));
    format!("ws_t_{prefix:016x}_")
}

/// Stateful context maintained for a single WebSocket chat connection.
#[derive(Debug, Default, Clone)]
pub struct WsSessionState {
    /// Active conversation identifier.
    pub conversation_id: Option<String>,
    /// Optional authenticated tenant namespace owning this WebSocket session.
    pub tenant_scope: Option<String>,
    /// Pinned runtime prefix-cache session ID kept constant across all turns on this socket/conversation (`L180.F`).
    pub pinned_session_id: String,
    /// Selected preset name.
    pub preset_id: Option<String>,
    /// Accumulated multi-turn conversation messages.
    pub messages: Vec<ChatMessage>,
    /// Pending emitted tool call IDs awaiting client approval/denial.
    pub pending_tool_calls: std::collections::HashSet<String>,
    /// Inbound text frames received concurrently while a turn was actively streaming.
    pub deferred_text_frames: std::collections::VecDeque<String>,
    /// Total UTF-8 bytes held in `deferred_text_frames` (`P1-9`).
    pub deferred_text_bytes: usize,
}

impl WsSessionState {
    /// Allocate a fresh [`WsSessionState`] with a stable socket-scoped `pinned_session_id` (`L180.F`).
    #[must_use]
    pub fn new_for_socket() -> Self {
        Self::new_for_socket_with_tenant(None)
    }

    /// Allocate a fresh [`WsSessionState`] with its default `pinned_session_id` namespaced by `tenant`.
    #[must_use]
    pub fn new_for_socket_with_tenant(tenant: Option<&str>) -> Self {
        let sock_seq = NEXT_WS_SOCKET_SEQ.fetch_add(1, Ordering::Relaxed);
        let tenant_tag = derive_ws_tenant_prefix(tenant);
        Self {
            tenant_scope: tenant
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            pinned_session_id: format!("{tenant_tag}{WS_SOCKET_SESSION_PREFIX}{sock_seq}"),
            ..Self::default()
        }
    }

    /// Return the stable pinned session ID for this socket, initializing it once if constructed via [`Default`].
    pub fn ensure_pinned_session_id(&mut self) -> &str {
        let existing_tenant = self.tenant_scope.clone();
        self.ensure_pinned_session_id_for_tenant(existing_tenant.as_deref())
    }

    /// Return the stable pinned session ID namespaced to `tenant`.
    pub fn ensure_pinned_session_id_for_tenant(&mut self, tenant: Option<&str>) -> &str {
        let clean_tenant = tenant.map(str::trim).filter(|s| !s.is_empty());
        if self.tenant_scope.as_deref() != clean_tenant {
            self.tenant_scope = clean_tenant.map(str::to_owned);
            self.pinned_session_id.clear();
        }
        if self.pinned_session_id.is_empty() {
            if let Some(ref conv) = self.conversation_id {
                self.pinned_session_id =
                    derive_pinned_conversation_session_id(conv, self.tenant_scope.as_deref());
            } else {
                let sock_seq = NEXT_WS_SOCKET_SEQ.fetch_add(1, Ordering::Relaxed);
                let tenant_tag = derive_ws_tenant_prefix(self.tenant_scope.as_deref());
                self.pinned_session_id =
                    format!("{tenant_tag}{WS_SOCKET_SESSION_PREFIX}{sock_seq}");
            }
        }
        &self.pinned_session_id
    }

    /// Pin or switch the active `conversation_id`, preserving history and `pinned_session_id` when
    /// unchanged and rotating to a new conversation-scoped session ID only when switching conversations (`L180.F`).
    pub fn select_conversation(&mut self, conversation: String) {
        let existing_tenant = self.tenant_scope.clone();
        self.select_conversation_for_tenant(conversation, existing_tenant.as_deref());
    }

    /// Pin or switch `conversation_id` under `tenant` namespace isolation.
    pub fn select_conversation_for_tenant(&mut self, conversation: String, tenant: Option<&str>) {
        let clean_tenant = tenant.map(str::trim).filter(|s| !s.is_empty());
        if self.tenant_scope.as_deref() != clean_tenant {
            self.tenant_scope = clean_tenant.map(str::to_owned);
            self.pinned_session_id.clear();
        }
        let trimmed = conversation.trim();
        if trimmed.is_empty() {
            let tenant_owned = self.tenant_scope.clone();
            let _id = self.ensure_pinned_session_id_for_tenant(tenant_owned.as_deref());
            return;
        }
        if self.conversation_id.as_deref() == Some(conversation.as_str()) {
            if self.pinned_session_id.is_empty() {
                self.pinned_session_id = derive_pinned_conversation_session_id(
                    &conversation,
                    self.tenant_scope.as_deref(),
                );
            }
            return;
        }
        self.pinned_session_id =
            derive_pinned_conversation_session_id(&conversation, self.tenant_scope.as_deref());
        self.conversation_id = Some(conversation);
        self.messages.clear();
        self.pending_tool_calls.clear();
    }

    /// Push a deferred text frame if within `(MAX_DEFERRED_WS_TEXT_FRAMES, max_body_bytes)` bounds (`P1-9`).
    pub fn push_deferred_frame(&mut self, frame: String, max_body_bytes: usize) -> bool {
        let next_bytes = self.deferred_text_bytes.saturating_add(frame.len());
        if self.deferred_text_frames.len() >= MAX_DEFERRED_WS_TEXT_FRAMES
            || next_bytes > max_body_bytes
        {
            return false;
        }
        self.deferred_text_bytes = next_bytes;
        self.deferred_text_frames.push_back(frame);
        true
    }

    /// Pop the next deferred text frame and decrement `deferred_text_bytes`.
    pub fn pop_deferred_frame(&mut self) -> Option<String> {
        let frame = self.deferred_text_frames.pop_front()?;
        self.deferred_text_bytes = self.deferred_text_bytes.saturating_sub(frame.len());
        Some(frame)
    }
}

#[derive(Debug, Default)]
struct WsTurnStreamTracker {
    token_count: u32,
    ttft_ms: f32,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    has_tool_calls: bool,
    tool_call_count: u32,
    seen_tool_call_ids: std::collections::HashSet<String>,
    was_cancelled: bool,
    accumulated_output: String,
}

impl WsTurnStreamTracker {
    fn note_tool_call(&mut self, id: &str) {
        self.has_tool_calls = true;
        let trimmed = id.trim();
        if trimmed.is_empty() || self.seen_tool_call_ids.insert(trimmed.to_owned()) {
            self.tool_call_count = self.tool_call_count.saturating_add(1);
        }
    }
}

/// Compute real measured `decode_tok_s` from observed token arrival instants (`L180.F`).
///
/// For multi-token turns (`token_count >= 2`), divides the `(token_count - 1)` post-prefill
/// decoded steps by the measured `[first_token_at .. last_token_at]` window so prefill `TTFT` and
/// post-generation flush overhead never distort decode throughput. Falls back to the measured
/// generation span `[start_instant .. last_token_at]` for 1-token or sub-nanosecond bursts.
#[must_use]
pub(crate) fn compute_measured_decode_tok_s(
    token_count: u32,
    start_instant: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
) -> f32 {
    if token_count == 0 {
        return 0.0;
    }
    if token_count >= 2
        && let (Some(first), Some(last)) = (first_token_at, last_token_at)
    {
        let decode_secs = last.saturating_duration_since(first).as_secs_f32();
        if decode_secs > 0.0 {
            return u32_to_f32(token_count - 1) / decode_secs;
        }
    }
    let end = last_token_at.or(first_token_at);
    let Some(end_instant) = end else {
        return 0.0;
    };
    let gen_secs = end_instant
        .saturating_duration_since(start_instant)
        .as_secs_f32();
    if gen_secs > 0.0 {
        u32_to_f32(token_count) / gen_secs
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WsStreamDisposition {
    Completed,
    CancelledByStop,
    SocketDisconnected,
}

pub(super) async fn send_inline_pong(socket: &mut WebSocket, write_timeout: Duration) -> bool {
    #[derive(serde::Serialize)]
    struct InlinePongFrame {
        r#type: &'static str,
    }
    let Ok(pong_str) = serde_json::to_string(&InlinePongFrame {
        r#type: names::WS_TYPE_PONG,
    }) else {
        return false;
    };
    send_ws_message_bounded(
        socket,
        Message::Text(Utf8Bytes::from(pong_str)),
        write_timeout,
    )
    .await
}

struct WsTurnStreamContext<'a> {
    state: &'a AppState,
    caller_tenant: Option<&'a str>,
    active_turn_id: &'a str,
    thinking: ThinkingOption,
    start_instant: Instant,
}

async fn stream_ws_tokens(
    socket: &mut WebSocket,
    rx: &mut mpsc::Receiver<PooledSseChunk>,
    cancel_token: &Arc<AtomicBool>,
    session: &mut WsSessionState,
    ctx: &WsTurnStreamContext<'_>,
    tracker: &mut WsTurnStreamTracker,
) -> WsStreamDisposition {
    let write_timeout = ctx.state.config.write_timeout;
    let max_body_bytes = ctx.state.config.max_body_bytes;
    let (mut decoder, mut parser) = (Utf8ByteDecoder::new(), StreamingToolParser::new());
    loop {
        tokio::select! {
            biased;
            inbound = socket.recv() => {
                match inbound {
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<crate::api::tool_dto::ClientWsFrame>(&text) {
                            Ok(crate::api::tool_dto::ClientWsFrame::Stop { turn }) => {
                                let target_turn = turn
                                    .as_deref()
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty());
                                if target_turn.is_none_or(|t| {
                                    t == ctx.active_turn_id
                                        || t.eq_ignore_ascii_case(WS_STOP_ACTIVE_TURN_SENTINEL)
                                }) {
                                    tracing::debug!(?turn, "WS mid-turn Stop matched active turn; cancelling generation");
                                    cancel_token.store(true, Ordering::Release);
                                    tracker.was_cancelled = true;
                                    return WsStreamDisposition::CancelledByStop;
                                }
                                if let Some(other_id) = target_turn
                                    && let Some(slot) = crate::api::chat_stream::StreamReplayHub::global().get_slot(other_id)
                                    && slot.matches_scope(Some(ctx.state.state_id()), ctx.caller_tenant)
                                {
                                    let cancelled_toks = slot.cancel();
                                    tracing::debug!(target = other_id, cancelled_toks, "Cancelled matching SSE replay slot from WS Stop");
                                } else {
                                    tracing::debug!(
                                        requested_turn = ?target_turn,
                                        active_turn = %ctx.active_turn_id,
                                        "Ignoring WS Stop targeting non-active turn ID"
                                    );
                                }
                            }
                            Ok(crate::api::tool_dto::ClientWsFrame::Ping) => {
                                if !send_inline_pong(socket, write_timeout).await {
                                    cancel_token.store(true, Ordering::Release);
                                    return WsStreamDisposition::SocketDisconnected;
                                }
                            }
                            Ok(_) => {
                                if !session.push_deferred_frame(text.to_string(), max_body_bytes) {
                                    let overflow = ChatEvent::Error(ChatError::InvalidArgument {
                                        reason: "Exceeded maximum queued WebSocket frames during active turn".to_owned(),
                                    });
                                    let sent = send_event_with_timeout(socket, &overflow, write_timeout).await;
                                    tracing::debug!(sent, "WS deferred frame overflow during turn");
                                    cancel_token.store(true, Ordering::Release);
                                    return WsStreamDisposition::SocketDisconnected;
                                }
                            }
                            Err(parse_err) => {
                                tracing::trace!(error = %parse_err, "deferring non-standard WS frame received mid-turn");
                                if !session.push_deferred_frame(text.to_string(), max_body_bytes) {
                                    let overflow = ChatEvent::Error(ChatError::InvalidArgument {
                                        reason: "Exceeded maximum queued WebSocket frames during active turn".to_owned(),
                                    });
                                    let sent = send_event_with_timeout(socket, &overflow, write_timeout).await;
                                    tracing::debug!(sent, "WS deferred frame overflow during turn");
                                    cancel_token.store(true, Ordering::Release);
                                    return WsStreamDisposition::SocketDisconnected;
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Binary(_))) => {}
                    Some(Ok(Message::Close(_))) | None => {
                        cancel_token.store(true, Ordering::Release);
                        return WsStreamDisposition::SocketDisconnected;
                    }
                    Some(Err(err)) => {
                        tracing::debug!(error = %err, "WS socket error during active turn");
                        cancel_token.store(true, Ordering::Release);
                        return WsStreamDisposition::SocketDisconnected;
                    }
                }
            }
            maybe_tok = rx.recv() => {
                let Some(raw_token) = maybe_tok else {
                    break;
                };
                let token_now = Instant::now();
                tracker.token_count = tracker.token_count.saturating_add(1);
                if tracker.token_count == 1 {
                    tracker.first_token_at = Some(token_now);
                    tracker.ttft_ms = token_now
                        .saturating_duration_since(ctx.start_instant)
                        .as_secs_f32()
                        * MILLIS_PER_SEC_F32;
                }
                tracker.last_token_at = Some(token_now);
                let maybe_piece = decoder.feed_token(raw_token.as_str());
                drop(raw_token);
                if let Some(piece) = maybe_piece {
                    let events = filter_ws_events_for_thinking(parser.push(&piece), ctx.thinking);
                    for ev in &events {
                        match ev {
                            StreamEvent::Content(text) => tracker.accumulated_output.push_str(text),
                            StreamEvent::ToolCall(tc) => {
                                tracker.note_tool_call(tc.id.as_str());
                                session.pending_tool_calls.insert(tc.id.as_str().to_owned());
                            }
                            StreamEvent::Reasoning(_) => {}
                        }
                    }
                    if !emit_events_with_timeout(socket, events, &mut tracker.has_tool_calls, write_timeout).await {
                        cancel_token.store(true, Ordering::Release);
                        return WsStreamDisposition::SocketDisconnected;
                    }
                }
            }
        }
    }
    if let Some(rem) = decoder.flush() {
        let events = filter_ws_events_for_thinking(parser.push(&rem), ctx.thinking);
        for ev in &events {
            match ev {
                StreamEvent::Content(text) => tracker.accumulated_output.push_str(text),
                StreamEvent::ToolCall(tc) => {
                    tracker.note_tool_call(tc.id.as_str());
                    session.pending_tool_calls.insert(tc.id.as_str().to_owned());
                }
                StreamEvent::Reasoning(_) => {}
            }
        }
        if !emit_events_with_timeout(socket, events, &mut tracker.has_tool_calls, write_timeout)
            .await
        {
            tracing::debug!("Failed to emit flushed decoder events to WebSocket");
            return WsStreamDisposition::SocketDisconnected;
        }
    }
    let final_events = filter_ws_events_for_thinking(parser.finish(), ctx.thinking);
    for ev in &final_events {
        match ev {
            StreamEvent::Content(text) => tracker.accumulated_output.push_str(text),
            StreamEvent::ToolCall(tc) => {
                tracker.note_tool_call(tc.id.as_str());
                session.pending_tool_calls.insert(tc.id.as_str().to_owned());
            }
            StreamEvent::Reasoning(_) => {}
        }
    }
    if !emit_events_with_timeout(
        socket,
        final_events,
        &mut tracker.has_tool_calls,
        write_timeout,
    )
    .await
    {
        tracing::debug!("Failed to emit finished parser events to WebSocket");
        return WsStreamDisposition::SocketDisconnected;
    }
    WsStreamDisposition::Completed
}

fn u32_to_f32(val: u32) -> f32 {
    let [b0, b1, b2, b3] = val.to_be_bytes();
    let hi = u16::from_be_bytes([b0, b1]);
    let lo = u16::from_be_bytes([b2, b3]);
    f32::from(hi).mul_add(65_536.0, f32::from(lo))
}

async fn finalize_send_turn(
    socket: &mut WebSocket,
    state: &AppState,
    prompt_tokens: usize,
    tracker: &WsTurnStreamTracker,
    start_instant: Instant,
) -> bool {
    let total_elapsed = start_instant.elapsed();
    let dur = total_elapsed.as_secs_f32() * MILLIS_PER_SEC_F32;
    let decode_tok_s = compute_measured_decode_tok_s(
        tracker.token_count,
        start_instant,
        tracker.first_token_at,
        tracker.last_token_at,
    );
    let reason = if tracker.was_cancelled {
        FinishReason::Cancelled
    } else if tracker.has_tool_calls {
        FinishReason::ToolCalls
    } else {
        FinishReason::Stop
    };
    let p_tokens = match u32::try_from(prompt_tokens) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(error = %err, "prompt tokens count overflowed u32");
            u32::MAX
        }
    };
    let done = ChatEvent::Done {
        reason,
        usage: Usage {
            prompt_tokens: p_tokens,
            completion_tokens: tracker.token_count,
            total_tokens: p_tokens.saturating_add(tracker.token_count),
        },
        stats: TurnStats {
            ttft_ms: tracker.ttft_ms,
            decode_tok_s,
            total_duration_ms: dur,
            tool_call_count: tracker
                .tool_call_count
                .max(u32::from(tracker.has_tool_calls)),
            tokens_generated: tracker.token_count,
            prompt_tokens: p_tokens,
        },
    };
    match usize::try_from(tracker.token_count) {
        Ok(c) => state.track_completion_tokens(c),
        Err(e) => tracing::warn!("Failed to cast token_count: {e}"),
    }
    send_event_with_timeout(socket, &done, state.config.write_timeout).await
}

async fn send_backend_error(
    socket: &mut WebSocket,
    details: String,
    write_timeout: Duration,
) -> bool {
    let failure = ChatEvent::Error(ChatError::BackendError { details });
    send_event_with_timeout(socket, &failure, write_timeout).await
}

struct WsGenerationLaunch {
    prompt: String,
    prompt_plan: flm_tokenizer::PromptPlan,
    max_tokens: usize,
    pinned_session_id: String,
    caller_tenant: Option<String>,
}

fn spawn_ws_generator(
    state: &AppState,
    launch: WsGenerationLaunch,
    cancel_worker: Arc<AtomicBool>,
    token_tx: mpsc::Sender<PooledSseChunk>,
) -> tokio::task::JoinHandle<Result<String, String>> {
    let backend = Arc::clone(&state.backend);
    let lora_manager = Arc::clone(&state.lora_manager);
    let shutdown = Arc::clone(&state.shutdown);
    let cfg = state.backend.default_gen_config();
    let greedy = cfg.temperature <= 0.0;
    let token_pool = SseByteBufferPool::global().clone();

    // Intentionally does NOT acquire `state.inference_lock`: concurrent WebSocket connections
    // dispatch directly into the thread-safe `InferenceBackend` / `Runtime` quantum scheduler,
    // matching SSE `chat_stream` (`L180.F`).
    tokio::task::spawn_blocking(move || {
        let prefill_cancel_guard =
            flm_runtime::ActivePrefillCancelGuard::enter(Arc::clone(&cancel_worker));
        if cancel_worker.load(Ordering::Acquire) || shutdown.load(Ordering::Acquire) {
            return Ok(String::new());
        }
        let mut cb = |token_str: &str, token_id: u32| -> Result<bool, String> {
            if cancel_worker.load(Ordering::Acquire)
                || shutdown.load(Ordering::Acquire)
                || token_id == u32::MAX
            {
                return Ok(false);
            }
            let pooled = token_pool.acquire_with_text(token_str);
            match crate::sse::send_blocking_with_bounded_backpressure(
                &token_tx,
                pooled,
                WS_TOKEN_SEND_POLL_SLICE,
                crate::sse::MAX_STREAM_BACKPRESSURE_WAIT,
                || cancel_worker.load(Ordering::Acquire) || shutdown.load(Ordering::Acquire),
            ) {
                crate::sse::BackpressureSendOutcome::Sent => {}
                crate::sse::BackpressureSendOutcome::Cancelled => return Ok(false),
                crate::sse::BackpressureSendOutcome::Closed => {
                    tracing::debug!(token_id, "WS token receiver closed during stream");
                    cancel_worker.store(true, Ordering::Release);
                    return Ok(false);
                }
                crate::sse::BackpressureSendOutcome::TimedOut => {
                    tracing::warn!(
                        token_id,
                        "WS token backpressure timed out; cancelling stalled stream"
                    );
                    cancel_worker.store(true, Ordering::Release);
                    return Ok(false);
                }
            }
            Ok(!cancel_worker.load(Ordering::Acquire) && !shutdown.load(Ordering::Acquire))
        };
        let gen_res =
            crate::inference::with_active_tenant_scope(launch.caller_tenant.as_deref(), || {
                crate::inference::with_active_lora_context(&lora_manager, None, || {
                    backend.generate_stream_with_plan(
                        &launch.prompt,
                        &crate::backend::StreamGenerationOptions {
                            prompt_plan: &launch.prompt_plan,
                            config: Some(&cfg),
                            max_tokens: Some(launch.max_tokens),
                            seed: None,
                            greedy,
                            tools: &[],
                            tool_choice: None,
                            session_id: Some(launch.pinned_session_id.as_str()),
                        },
                        &mut cb,
                    )
                })
            });
        drop(prefill_cancel_guard);
        gen_res
    })
}

/// Execute a single chat turn sent over WebSocket while maintaining session history.
pub async fn execute_send_turn(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    auth_client: Option<&crate::auth_keys::AuthenticatedClient>,
    session: &mut WsSessionState,
    input: UserInput,
) -> bool {
    let write_timeout = state.config.write_timeout;
    let Some(active_turn_id) = emit_turn_start(socket, write_timeout).await else {
        return false;
    };
    let start_instant = Instant::now();
    let thinking = if input.enable_thinking.unwrap_or(false) {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };
    session
        .messages
        .push(super::media::build_ws_user_message(&input));
    let (prompt, prompt_plan, prompt_tokens) = match super::media::render_and_lower_ws_prompt(
        state.backend.as_ref(),
        &session.messages,
        thinking,
    ) {
        Ok(lowered) => lowered,
        Err(err) => {
            let _rolled_back = session.messages.pop();
            tracing::warn!("Failed to prepare WS turn prompt: {err}");
            return send_backend_error(socket, err, write_timeout).await;
        }
    };
    let (clamped_max, mut budget_reservation) = match state.authorize_and_reserve_model_quota(
        auth_client,
        None,
        prompt_tokens,
        state.config.default_max_tokens,
    ) {
        Ok(pair) => pair,
        Err(api_err) => {
            let _rolled_back = session.messages.pop();
            return send_backend_error(socket, api_err.to_string(), write_timeout).await;
        }
    };
    state.track_prompt_tokens(prompt_tokens);

    let caller_tenant = super::resolve_ws_tenant_name(state, auth_client);
    let pinned_session_id = session
        .ensure_pinned_session_id_for_tenant(caller_tenant.as_deref())
        .to_owned();
    let prep_backend = Arc::clone(&state.backend);
    let prep_lora = Arc::clone(&state.lora_manager);
    let prep_sid = pinned_session_id.clone();
    let prep_tenant = caller_tenant.clone();
    let prep_prompt = prompt.clone();
    let cached_prefix_res = tokio::task::spawn_blocking(move || {
        crate::inference::with_active_lora_context(&prep_lora, None, || {
            prep_backend.prepare_session_turn_with_policy(
                Some(&prep_sid),
                prep_tenant.as_deref(),
                &prep_prompt,
                crate::backend::SessionTurnCheckpointPolicy::DeferToRuntime,
            )
        })
    })
    .await;
    match cached_prefix_res {
        Ok(Ok(Some(cached))) if cached > 0 => state.track_prefix_reuse(cached),
        Ok(Ok(_)) => state.track_prefix_miss(),
        Ok(Err(api_err)) => {
            let _rolled_back = session.messages.pop();
            return send_backend_error(socket, api_err.to_string(), write_timeout).await;
        }
        Err(join_err) => {
            let _rolled_back = session.messages.pop();
            return send_backend_error(
                socket,
                format!("WS session preparation join failed: {join_err}"),
                write_timeout,
            )
            .await;
        }
    }
    let _prefill_permit = state
        .backend
        .acquire_prefill_slot(Some(&pinned_session_id), None)
        .await;
    let (token_tx, mut token_rx) = mpsc::channel::<PooledSseChunk>(WS_STREAM_BUFFER);
    let cancel_token = Arc::new(AtomicBool::new(false));
    let gen_handle = spawn_ws_generator(
        state,
        WsGenerationLaunch {
            prompt,
            prompt_plan,
            max_tokens: clamped_max,
            pinned_session_id,
            caller_tenant: caller_tenant.clone(),
        },
        Arc::clone(&cancel_token),
        token_tx,
    );

    let mut tracker = WsTurnStreamTracker::default();
    let stream_ctx = WsTurnStreamContext {
        state,
        caller_tenant: caller_tenant.as_deref(),
        active_turn_id: &active_turn_id,
        thinking,
        start_instant,
    };
    let disposition = stream_ws_tokens(
        socket,
        &mut token_rx,
        &cancel_token,
        session,
        &stream_ctx,
        &mut tracker,
    )
    .await;
    if let Some(ref mut reservation) = budget_reservation {
        let total_u64 = (prompt_tokens as u64).saturating_add(u64::from(tracker.token_count));
        let usage = reservation.commit_actual(total_u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed websocket turn quota usage"
        );
    }

    if disposition != WsStreamDisposition::Completed {
        cancel_token.store(true, Ordering::Release);
    }
    drop(token_rx);

    let gen_outcome = gen_handle.await;
    complete_ws_send_turn(
        socket,
        state,
        session,
        WsSendTurnCompletion {
            disposition,
            gen_outcome,
            prompt_tokens,
            start_instant,
        },
        &mut tracker,
    )
    .await
}

struct WsSendTurnCompletion {
    disposition: WsStreamDisposition,
    gen_outcome: Result<Result<String, String>, tokio::task::JoinError>,
    prompt_tokens: usize,
    start_instant: Instant,
}

async fn complete_ws_send_turn(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    session: &mut WsSessionState,
    completion: WsSendTurnCompletion,
    tracker: &mut WsTurnStreamTracker,
) -> bool {
    let write_timeout = state.config.write_timeout;
    let WsSendTurnCompletion {
        disposition,
        gen_outcome,
        prompt_tokens,
        start_instant,
    } = completion;
    if disposition == WsStreamDisposition::SocketDisconnected {
        match gen_outcome {
            Ok(Ok(full_output)) => {
                tracing::trace!(
                    output_len = full_output.len(),
                    "WS generation halted cleanly after client disconnect"
                );
            }
            Ok(Err(err)) => {
                tracing::debug!("WS generation task ended after socket disconnect: {err}");
            }
            Err(join_err) => {
                tracing::warn!(
                    "WS generation task join failed after socket disconnect: {join_err}"
                );
            }
        }
        return false;
    }

    if disposition == WsStreamDisposition::CancelledByStop {
        if let Err(join_err) = gen_outcome {
            tracing::warn!("WS generation task join failed after Stop: {join_err}");
        }
        if !tracker.accumulated_output.is_empty() {
            session.messages.push(ChatMessage::new(
                ChatRole::Assistant,
                std::mem::take(&mut tracker.accumulated_output),
            ));
        }
        return finalize_send_turn(socket, state, prompt_tokens, tracker, start_instant).await;
    }

    match gen_outcome {
        Ok(Ok(full_output)) => {
            tracing::trace!(
                output_len = full_output.len(),
                "WS generation task completed"
            );
        }
        Ok(Err(err)) => {
            if tracker.token_count == 0 && tracker.accumulated_output.is_empty() {
                let _rolled_back = session.messages.pop();
            }
            tracing::warn!("WS generation task failed: {err}");
            return send_backend_error(socket, err, write_timeout).await;
        }
        Err(join_err) => {
            if tracker.token_count == 0 && tracker.accumulated_output.is_empty() {
                let _rolled_back = session.messages.pop();
            }
            tracing::warn!("WS generation task join failed: {join_err}");
            return send_backend_error(
                socket,
                format!("WS generation task join failed: {join_err}"),
                write_timeout,
            )
            .await;
        }
    }

    if !tracker.accumulated_output.is_empty() {
        session.messages.push(ChatMessage::new(
            ChatRole::Assistant,
            std::mem::take(&mut tracker.accumulated_output),
        ));
    }

    finalize_send_turn(socket, state, prompt_tokens, tracker, start_instant).await
}

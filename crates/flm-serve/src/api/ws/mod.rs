//! WebSocket chat endpoint for Flm native `ChatEvent` protocol (`L14.13`, `P1-8`, `P1-9`).
//!
//! Enforces `docs/design/application_surface.md` §17.3, §18.3: `GET /ws/v1/chat` streaming
//! bidirectional turns, live `ReplayCursorSubscriber` stream resumption on `Hello { resume }`,
//! bounded frame/message sizes, `write_timeout` send guards, and `Stop { turn }` scoping.

#![forbid(unsafe_code)]

mod media;
pub mod turn;

use std::{sync::Arc, time::Duration};

use axum::{
    extract::{
        State,
        ws::{
            CloseFrame, Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection,
        },
    },
    http::{HeaderMap, header::ORIGIN},
    response::{IntoResponse, Response},
};
use flm_chat::{
    ApprovalDecision, ApprovalId, ChatError, ChatEvent, FinishReason, ToolCallId, TurnStats, Usage,
};
use flm_tokenizer::chat_template::{ChatMessage, ChatRole};
use serde::{Deserialize, Serialize};
use turn::{
    WsSessionState, execute_send_turn, send_event_with_timeout, send_inline_pong,
    send_ws_message_bounded,
};

use crate::{
    api::{
        replay_hub::{ReplaySubscriberItem, StreamReplayHub},
        tool_dto::ClientWsFrame,
    },
    error::ApiError,
    names,
    state::AppState,
};

const PROTOCOL_VERSION_CURRENT: u32 = 1;
const WS_CLOSE_PROTOCOL_ERROR: u16 = 1002;
const MIN_WS_MAX_MESSAGE_BYTES: usize = 1024;
const MSG_WS_ORIGIN_FORBIDDEN: &str =
    "WebSocket upgrade rejected: Origin header is not in the configured CORS allowlist";
const WS_COMPAT_DONE_FRAME: &str = "data: [DONE]";
const SSE_EVENT_ERROR: &str = "error";
const ROLE_SYSTEM: &str = "system";
const ROLE_DEVELOPER: &str = "developer";
const ROLE_ASSISTANT: &str = "assistant";
const ROLE_TOOL: &str = "tool";
const ROLE_USER: &str = "user";
const APPROVAL_DECISION_ALLOW_ONCE: &str = "allow_once";
const APPROVAL_DECISION_APPROVE: &str = "approve";
const APPROVAL_DECISION_ALLOW_CONVERSATION: &str = "allow_conversation";
const APPROVAL_DECISION_ALLOW_SESSION: &str = "allow_session";
const APPROVAL_DECISION_ALLOW_ALWAYS: &str = "allow_always";

/// Handle `GET /ws/v1/chat` WebSocket upgrade requests (`SEC-F3`, `P1-9`).
///
/// # Errors
/// Returns [`ApiError::Forbidden`] if an `Origin` header is present and not permitted by
/// [`crate::middleware::cors::is_allowed_ws_origin`].
pub async fn handle_ws_chat(
    headers: HeaderMap,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    State(state): State<Arc<AppState>>,
    ws_upgrade: Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Result<Response, ApiError> {
    if !crate::middleware::cors::is_allowed_ws_origin(&state.config, headers.get(ORIGIN)) {
        return Err(ApiError::forbidden(MSG_WS_ORIGIN_FORBIDDEN));
    }
    let auth_client = client.map(|axum::Extension(c)| c);
    let max_ws_bytes = state.config.max_body_bytes.max(MIN_WS_MAX_MESSAGE_BYTES);
    match ws_upgrade {
        Ok(ws) => Ok(ws
            .max_message_size(max_ws_bytes)
            .max_frame_size(max_ws_bytes)
            .on_upgrade(move |socket| handle_chat_socket(socket, state, auth_client))),
        Err(rejection) => Ok(rejection.into_response()),
    }
}

pub(super) fn resolve_ws_tenant_name(
    state: &AppState,
    auth_client: Option<&crate::auth_keys::AuthenticatedClient>,
) -> Option<String> {
    let client = auth_client?;
    match state.key_ring() {
        Ok(ring) => Some(
            ring.find_by_client(client)
                .map_or_else(|| client.name().to_owned(), |named| named.name.clone()),
        ),
        Err(err) => {
            tracing::debug!(error = %err, "key_ring lookup unavailable in resolve_ws_tenant_name");
            Some(client.name().to_owned())
        }
    }
}

async fn forward_buffered_sse_frame_to_ws(
    socket: &mut WebSocket,
    buffered: &crate::api::replay_hub::BufferedSseEvent,
    write_timeout: Duration,
    emitted_done: &mut bool,
) -> bool {
    if buffered
        .event_name
        .as_deref()
        .is_some_and(|ev| ev.eq_ignore_ascii_case(SSE_EVENT_ERROR))
    {
        *emitted_done = true;
        let err_ev = ChatEvent::Error(ChatError::BackendError {
            details: buffered.data.to_string(),
        });
        return send_event_with_timeout(socket, &err_ev, write_timeout).await;
    }
    if buffered.data.trim() == names::SSE_DONE_PAYLOAD {
        *emitted_done = true;
        let done = ChatEvent::Done {
            reason: FinishReason::Stop,
            usage: Usage::default(),
            stats: TurnStats::default(),
        };
        return send_event_with_timeout(socket, &done, write_timeout).await;
    }
    match serde_json::from_str::<crate::api::dto::ChatCompletionChunk>(&buffered.data) {
        Ok(chunk) => {
            if let Some(choice) = chunk.choices.into_iter().next() {
                if let Some(reasoning) = choice.delta.reasoning_content
                    && !reasoning.is_empty()
                    && !send_event_with_timeout(
                        socket,
                        &ChatEvent::Reasoning { text: reasoning },
                        write_timeout,
                    )
                    .await
                {
                    return false;
                }
                if let Some(text) = choice.delta.content
                    && !text.is_empty()
                    && !send_event_with_timeout(socket, &ChatEvent::Delta { text }, write_timeout)
                        .await
                {
                    return false;
                }
                if let Some(calls) = choice.delta.tool_calls {
                    for tc in calls {
                        let name = tc
                            .function
                            .as_ref()
                            .and_then(|f| f.name.clone())
                            .unwrap_or_else(|| names::DEFAULT_FALLBACK_TOOL_NAME.to_owned());
                        let args_delta = tc
                            .function
                            .and_then(|f| f.arguments)
                            .unwrap_or_else(String::new);
                        let id = tc.id.unwrap_or_else(String::new);
                        let ev = ChatEvent::ToolCall {
                            id: ToolCallId::new(id),
                            name: flm_chat::ToolName::new(name),
                            args_delta,
                        };
                        if !send_event_with_timeout(socket, &ev, write_timeout).await {
                            return false;
                        }
                    }
                }
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, "skipping non-chunk SSE lifecycle event during WS replay");
        }
    }
    true
}

async fn stream_resumed_sse_over_ws(
    socket: &mut WebSocket,
    state: &AppState,
    auth_client: Option<&crate::auth_keys::AuthenticatedClient>,
    session: &mut WsSessionState,
    raw_resume: &str,
) -> bool {
    let write_timeout = state.config.write_timeout;
    let max_body_bytes = state.config.max_body_bytes;
    let trimmed = raw_resume.trim();
    if trimmed.is_empty() {
        return true;
    }
    let (completion_id, last_seq) =
        if let Some(parsed) = StreamReplayHub::parse_last_event_id(trimmed) {
            parsed
        } else {
            (trimmed.to_owned(), 0)
        };
    let caller_tenant = resolve_ws_tenant_name(state, auth_client);
    let hub = StreamReplayHub::global();
    let Some(mut subscriber) = hub.attach_cursor_subscriber_scoped(
        &completion_id,
        session.conversation_id.as_deref(),
        Some(state.state_id()),
        caller_tenant.as_deref(),
        last_seq,
    ) else {
        let reason = format!("Replay stream '{completion_id}' has expired or does not exist");
        let err_ev = ChatEvent::Error(ChatError::InvalidArgument { reason });
        return send_event_with_timeout(socket, &err_ev, write_timeout).await;
    };

    let mut emitted_done = false;
    loop {
        tokio::select! {
            biased;
            inbound = socket.recv() => {
                match inbound {
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<ClientWsFrame>(&text) {
                            Ok(ClientWsFrame::Stop { turn }) => {
                                let target = turn.as_deref().map(str::trim).filter(|s| !s.is_empty());
                                if target.is_none_or(|t| t == completion_id) {
                                    let _cancelled = subscriber.slot().cancel();
                                    let done = ChatEvent::Done {
                                        reason: FinishReason::Cancelled,
                                        usage: Usage::default(),
                                        stats: TurnStats::default(),
                                    };
                                    return send_event_with_timeout(socket, &done, write_timeout).await;
                                }
                            }
                            Ok(ClientWsFrame::Ping) => {
                                if !send_inline_pong(socket, write_timeout).await {
                                    return false;
                                }
                            }
                            Ok(_) => {
                                if !session.push_deferred_frame(text.to_string(), max_body_bytes) {
                                    let overflow = ChatEvent::Error(ChatError::InvalidArgument {
                                        reason: "Exceeded maximum queued WebSocket frames during active stream resume".to_owned(),
                                    });
                                    let sent = send_event_with_timeout(socket, &overflow, write_timeout).await;
                                    tracing::debug!(sent, "WS deferred frame overflow during resume");
                                    return false;
                                }
                            }
                            Err(parse_err) => {
                                tracing::trace!(error = %parse_err, "deferring non-standard WS frame during stream resume");
                                if !session.push_deferred_frame(text.to_string(), max_body_bytes) {
                                    let overflow = ChatEvent::Error(ChatError::InvalidArgument {
                                        reason: "Exceeded maximum queued WebSocket frames during active stream resume".to_owned(),
                                    });
                                    let sent = send_event_with_timeout(socket, &overflow, write_timeout).await;
                                    tracing::debug!(sent, "WS deferred frame overflow during resume");
                                    return false;
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Binary(_))) => {}
                    Some(Ok(Message::Close(_))) | None => return false,
                    Some(Err(ws_err)) => {
                        tracing::debug!(error = %ws_err, "WS receive error during stream resume");
                        return false;
                    }
                }
            }
            maybe_item = subscriber.next_item() => {
                match maybe_item {
                    Some(ReplaySubscriberItem::Gap(gap)) => {
                        let gap_ev = ChatEvent::Error(ChatError::InvalidArgument {
                            reason: format!(
                                "Replay gap: missed SSE events {}..{}",
                                gap.missed_from_seq, gap.resumed_at_seq
                            ),
                        });
                        if !send_event_with_timeout(socket, &gap_ev, write_timeout).await {
                            return false;
                        }
                    }
                    Some(ReplaySubscriberItem::Frame(buffered)) => {
                        if !forward_buffered_sse_frame_to_ws(
                            socket,
                            &buffered,
                            write_timeout,
                            &mut emitted_done,
                        )
                        .await
                        {
                            return false;
                        }
                        if emitted_done {
                            return true;
                        }
                    }
                    None => {
                        if !emitted_done {
                            let reason = if subscriber.slot().is_cancelled() {
                                FinishReason::Cancelled
                            } else {
                                FinishReason::Stop
                            };
                            let done = ChatEvent::Done {
                                reason,
                                usage: Usage::default(),
                                stats: TurnStats::default(),
                            };
                            return send_event_with_timeout(socket, &done, write_timeout).await;
                        }
                        return true;
                    }
                }
            }
        }
    }
}

async fn handle_hello_frame(
    socket: &mut WebSocket,
    state: &AppState,
    auth_client: Option<&crate::auth_keys::AuthenticatedClient>,
    session: &mut WsSessionState,
    ver: Option<u32>,
    client: Option<String>,
    resume: Option<String>,
) -> bool {
    if let Some(c) = client {
        tracing::debug!("WS client: {c}");
    }
    if let Some(v) = ver
        && v != PROTOCOL_VERSION_CURRENT
    {
        let frame = CloseFrame {
            code: WS_CLOSE_PROTOCOL_ERROR,
            reason: names::ERR_MSG_UNSUPPORTED_PROTOCOL_VERSION.into(),
        };
        let _sent = send_ws_message_bounded(
            socket,
            Message::Close(Some(frame)),
            state.config.write_timeout,
        )
        .await;
        return false;
    }
    if let Some(r) = resume {
        tracing::debug!("WS resume: {r}");
        if !stream_resumed_sse_over_ws(socket, state, auth_client, session, &r).await {
            return false;
        }
    }
    true
}

#[derive(Debug, Serialize)]
struct ServerWsPongFrame {
    r#type: &'static str,
}

async fn handle_ping_frame(socket: &mut WebSocket, write_timeout: Duration) -> bool {
    let pong = ServerWsPongFrame {
        r#type: names::WS_TYPE_PONG,
    };
    let pong_str = match serde_json::to_string(&pong) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("Failed to serialize Pong JSON: {e}");
            return false;
        }
    };
    send_ws_message_bounded(socket, Message::Text(pong_str.into()), write_timeout).await
}

fn parse_ws_approval_decision(raw: &str) -> Result<ApprovalDecision, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case(names::DECISION_DENY) {
        return Ok(ApprovalDecision::Deny);
    }
    if trimmed.eq_ignore_ascii_case(APPROVAL_DECISION_ALLOW_ONCE)
        || trimmed.eq_ignore_ascii_case(APPROVAL_DECISION_APPROVE)
    {
        return Ok(ApprovalDecision::AllowOnce);
    }
    if trimmed.eq_ignore_ascii_case(APPROVAL_DECISION_ALLOW_CONVERSATION)
        || trimmed.eq_ignore_ascii_case(APPROVAL_DECISION_ALLOW_SESSION)
        || trimmed.eq_ignore_ascii_case(APPROVAL_DECISION_ALLOW_ALWAYS)
    {
        return Ok(ApprovalDecision::AllowConversation);
    }
    Err(format!("unsupported approval decision '{trimmed}'"))
}

async fn handle_approval_frame(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    session: &mut WsSessionState,
    id: String,
    decision: String,
    write_timeout: Duration,
) -> bool {
    let trimmed_id = id.trim();
    if let crate::state::TrajectoryStoreAttachment::Attached(ref app) = state.trajectory_store {
        let parsed_decision = match parse_ws_approval_decision(&decision) {
            Ok(d) => d,
            Err(reason) => {
                let err_event = ChatEvent::Error(ChatError::InvalidArgument { reason });
                return send_event_with_timeout(socket, &err_event, write_timeout).await;
            }
        };
        if trimmed_id.is_empty() {
            let invalid = ChatEvent::Error(ChatError::InvalidArgument {
                reason: format!("No pending tool approval '{id}' in active WebSocket session"),
            });
            return send_event_with_timeout(socket, &invalid, write_timeout).await;
        }
        return match app
            .respond_to_approval(ApprovalId::new(trimmed_id.to_owned()), parsed_decision)
            .await
        {
            Ok(()) => {
                session.pending_tool_calls.remove(trimmed_id);
                tracing::debug!(
                    approval_id = %trimmed_id,
                    decision = parsed_decision.as_str(),
                    "Resolved pending ChatApp tool approval via /ws/v1/chat"
                );
                true
            }
            Err(err) => {
                let err_event = ChatEvent::Error(ChatError::InvalidArgument {
                    reason: format!("No pending tool approval '{id}': {err}"),
                });
                send_event_with_timeout(socket, &err_event, write_timeout).await
            }
        };
    }

    if trimmed_id.is_empty() || !session.pending_tool_calls.remove(trimmed_id) {
        let invalid = ChatEvent::Error(ChatError::InvalidArgument {
            reason: format!("No pending tool approval '{id}' in active WebSocket session"),
        });
        return send_event_with_timeout(socket, &invalid, write_timeout).await;
    }
    if decision.eq_ignore_ascii_case(names::DECISION_DENY) {
        let denied = ChatEvent::ToolResult {
            id: ToolCallId::new(trimmed_id.to_owned()),
            ok: false,
            preview: names::APPROVAL_PREVIEW_DENIED.to_owned(),
            duration: Duration::ZERO,
        };
        let tool_msg =
            format!("[tool_call_id: {trimmed_id}, is_error: true]\nTool execution denied by user");
        session.messages.push(
            ChatMessage::new(ChatRole::Tool, tool_msg).with_tool_call_id(trimmed_id.to_owned()),
        );
        let done = ChatEvent::Done {
            reason: FinishReason::Stop,
            usage: Usage::default(),
            stats: TurnStats::default(),
        };
        return send_event_with_timeout(socket, &denied, write_timeout).await
            && send_event_with_timeout(socket, &done, write_timeout).await;
    }
    let unsupported = ChatEvent::Error(ChatError::InvalidArgument {
        reason: format!(
            "Server-side tool executor is not attached for tool call '{trimmed_id}'; execute approved tools client-side and submit tool results"
        ),
    });
    send_event_with_timeout(socket, &unsupported, write_timeout).await
}

async fn handle_stop_frame(
    socket: &mut WebSocket,
    state: &AppState,
    auth_client: Option<&crate::auth_keys::AuthenticatedClient>,
    turn: Option<String>,
) -> bool {
    if let Some(ref t) = turn {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            let caller_tenant = resolve_ws_tenant_name(state, auth_client);
            if let Some(slot) = StreamReplayHub::global().get_slot(trimmed)
                && slot.matches_scope(Some(state.state_id()), caller_tenant.as_deref())
            {
                let cancelled = slot.cancel();
                tracing::debug!(
                    turn = trimmed,
                    cancelled,
                    "WS idle Stop cancelled replay slot"
                );
            }
        }
    }
    let done = ChatEvent::Done {
        reason: FinishReason::Cancelled,
        usage: Usage::default(),
        stats: TurnStats::default(),
    };
    send_event_with_timeout(socket, &done, state.config.write_timeout).await
}

async fn dispatch_ws_frame(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    auth_client: Option<&crate::auth_keys::AuthenticatedClient>,
    session: &mut WsSessionState,
    frame: ClientWsFrame,
) -> bool {
    let write_timeout = state.config.write_timeout;
    match frame {
        ClientWsFrame::Hello {
            protocol_version,
            client,
            resume,
        } => {
            handle_hello_frame(
                socket,
                state,
                auth_client,
                session,
                protocol_version,
                client,
                resume,
            )
            .await
        }
        ClientWsFrame::Ping => handle_ping_frame(socket, write_timeout).await,
        ClientWsFrame::Approval { id, decision } => {
            handle_approval_frame(socket, state, session, id, decision, write_timeout).await
        }
        ClientWsFrame::Stop { turn } => handle_stop_frame(socket, state, auth_client, turn).await,
        ClientWsFrame::Send {
            conversation,
            input,
            preset,
        } => {
            if let Some(c) = conversation {
                tracing::debug!("WS conv: {c}");
                let caller_tenant = resolve_ws_tenant_name(state, auth_client);
                session.select_conversation_for_tenant(c, caller_tenant.as_deref());
            }
            if let Some(p) = preset {
                tracing::debug!("WS preset: {p}");
                session.preset_id = Some(p);
            }
            execute_send_turn(socket, state, auth_client, session, input).await
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CompatTextField {
    Text(String),
    NonText(serde::de::IgnoredAny),
}

impl CompatTextField {
    fn into_text(self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text),
            Self::NonText(_) => None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct CompatWsMessage {
    #[serde(default)]
    role: Option<CompatTextField>,
    #[serde(default)]
    content: Option<CompatTextField>,
}

#[derive(Debug, Deserialize)]
struct CompatWsFramePayload {
    #[serde(default)]
    messages: Option<Vec<CompatWsMessage>>,
    #[serde(default)]
    prompt: Option<CompatTextField>,
    #[serde(default)]
    input: Option<CompatTextField>,
}

fn parse_compat_ws_frame(msg: &str, session: &mut WsSessionState) -> Option<ClientWsFrame> {
    let payload = match serde_json::from_str::<CompatWsFramePayload>(msg) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::debug!(error = %err, "failed to parse compat WS JSON frame");
            return None;
        }
    };
    if let Some(messages) = payload.messages {
        session.messages.clear();
        let total = messages.len();
        if total == 0 {
            return None;
        }
        session.messages.clear();
        session.pending_tool_calls.clear();
        let mut last_user_text = None;
        for (idx, item) in messages.into_iter().enumerate() {
            let role_owned = item.role.and_then(CompatTextField::into_text);
            let role_str = role_owned.as_deref().unwrap_or(ROLE_USER);
            let content = item
                .content
                .and_then(CompatTextField::into_text)
                .unwrap_or_else(String::new);
            if idx + 1 == total {
                last_user_text = Some(content);
            } else {
                let role = match role_str {
                    ROLE_SYSTEM | ROLE_DEVELOPER => ChatRole::System,
                    ROLE_ASSISTANT => ChatRole::Assistant,
                    ROLE_TOOL => ChatRole::Tool,
                    _ => ChatRole::User,
                };
                session.messages.push(ChatMessage::new(role, content));
            }
        }
        let user_text = last_user_text?;
        return Some(ClientWsFrame::Send {
            conversation: None,
            input: flm_chat::UserInput::text(user_text),
            preset: None,
        });
    }
    let prompt_text = payload
        .prompt
        .and_then(CompatTextField::into_text)
        .or_else(|| payload.input.and_then(CompatTextField::into_text))?;
    Some(ClientWsFrame::Send {
        conversation: None,
        input: flm_chat::UserInput::text(prompt_text),
        preset: None,
    })
}

async fn handle_chat_socket(
    mut socket: WebSocket,
    state: Arc<AppState>,
    auth_client: Option<crate::auth_keys::AuthenticatedClient>,
) {
    state.track_request_start();
    let initial_tenant = resolve_ws_tenant_name(&state, auth_client.as_ref());
    let mut session = WsSessionState::new_for_socket_with_tenant(initial_tenant.as_deref());
    loop {
        let msg: String = if let Some(deferred) = session.pop_deferred_frame() {
            deferred
        } else {
            let Some(msg_result) = socket.recv().await else {
                break;
            };
            match msg_result {
                Ok(Message::Text(text)) => text.to_string(),
                Ok(Message::Close(frame)) => {
                    if let Some(cf) = frame {
                        tracing::debug!(code = cf.code, reason = %cf.reason, "Client closed WS");
                    }
                    break;
                }
                Ok(Message::Binary(_)) => {
                    tracing::warn!("Ignoring unexpected binary WS frame");
                    continue;
                }
                Ok(Message::Ping(_) | Message::Pong(_)) => continue,
                Err(e) => {
                    tracing::warn!("WS error receiving message: {e}");
                    break;
                }
            }
        };
        let (frame, is_openai_compat) = match serde_json::from_str::<ClientWsFrame>(&msg) {
            Ok(f) => (f, false),
            Err(e) => {
                if let Some(compat_frame) = parse_compat_ws_frame(&msg, &mut session) {
                    (compat_frame, true)
                } else {
                    tracing::warn!(error = %e, "Failed to parse WS JSON frame");
                    continue;
                }
            }
        };
        if !dispatch_ws_frame(
            &mut socket,
            &state,
            auth_client.as_ref(),
            &mut session,
            frame,
        )
        .await
        {
            break;
        }
        if is_openai_compat
            && !send_ws_message_bounded(
                &mut socket,
                Message::Text(WS_COMPAT_DONE_FRAME.into()),
                state.config.write_timeout,
            )
            .await
        {
            break;
        }
    }
    state.track_request_end();
}

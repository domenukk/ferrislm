//! MCP 2025-03-26 Streamable HTTP Session Lifecycle, SSE Replay, and Tool Cancellation (`L104.D.1`).
//!
//! Implements stateful `Mcp-Session-Id` management across `POST /mcp`, `GET /mcp` (server-to-client
//! SSE stream with `Last-Event-ID` replay), and `DELETE /mcp` (explicit session termination and
//! in-flight tool cancellation).

#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, VecDeque},
    convert::Infallible,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use axum::{
    Json,
    extract::State as AxumState,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response, Sse, sse::Event},
};
use flm_agent::mcp::transport::jsonrpc::JSONRPC_INVALID_REQUEST;
use futures::StreamExt;
use serde_json::Value;
use tokio::sync::{Notify, broadcast};

use super::{
    McpJsonRpcRequest, UniversalPeerNode,
    wire::{JSONRPC_MCP_SESSION_OR_AUTH_ERROR, McpJsonRpcErrorEnvelope, McpSessionReadyEvent},
};

/// HTTP header carrying the MCP Streamable HTTP session identifier (`2025-03-26`).
pub const HEADER_MCP_SESSION_ID: &str = "mcp-session-id";

/// HTTP header carrying the SSE resumption cursor (`Last-Event-ID`).
pub const HEADER_LAST_EVENT_ID: &str = "last-event-id";

/// Supported MCP protocol version for `2024-11-05`.
pub const MCP_PROTOCOL_VERSION_2024: &str = "2024-11-05";

/// Supported MCP protocol version for `2025-03-26` Streamable HTTP.
pub const MCP_PROTOCOL_VERSION_2025: &str = "2025-03-26";

/// Maximum buffered SSE events per MCP session for `Last-Event-ID` replay.
const MAX_SESSION_REPLAY_EVENTS: usize = 256;

/// Broadcast channel capacity per MCP session.
const SESSION_BROADCAST_CAPACITY: usize = 256;

/// A single stamped SSE event stored in an MCP session's replay buffer.
#[derive(Debug, Clone)]
pub struct McpSseEvent {
    /// Monotonically increasing 1-based sequence number within the session.
    pub seq: u64,
    /// Formatted `id: <session_id>:<seq>`.
    pub event_id: String,
    /// Event type (`"message"` or `"endpoint"`).
    pub event_type: String,
    /// Serialized JSON-RPC payload.
    pub data: String,
}

impl McpSseEvent {
    /// Convert into an `axum::response::sse::Event`.
    pub fn to_axum_event(&self) -> Event {
        Event::default()
            .id(self.event_id.clone())
            .event(self.event_type.clone())
            .data(self.data.clone())
    }
}

/// Cancellation handle for an in-flight `tools/call` JSON-RPC request.
#[derive(Debug)]
pub struct InFlightRequestCancel {
    cancelled: AtomicBool,
    notify: Notify,
}

impl InFlightRequestCancel {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            cancelled: AtomicBool::new(false),
            notify: Notify::new(),
        })
    }

    /// Trigger immediate cancellation.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Return whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Wait until cancellation is triggered.
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        self.notify.notified().await;
    }
}

#[derive(Debug)]
pub(crate) struct McpSessionEntry {
    pub(crate) session_id: String,
    pub(crate) protocol_version: String,
    initialized: bool,
    terminated: bool,
    next_seq: u64,
    replay_log: VecDeque<McpSseEvent>,
    tx: broadcast::Sender<McpSseEvent>,
    in_flight_requests: HashMap<String, Arc<InFlightRequestCancel>>,
}

impl McpSessionEntry {
    fn new(session_id: String, protocol_version: String) -> Self {
        tracing::trace!(%session_id, %protocol_version, "created MCP session entry");
        let (tx, _rx) = broadcast::channel(SESSION_BROADCAST_CAPACITY);
        Self {
            session_id,
            protocol_version,
            initialized: false,
            terminated: false,
            next_seq: 1,
            replay_log: VecDeque::new(),
            tx,
            in_flight_requests: HashMap::new(),
        }
    }

    fn push_event(&mut self, event_type: &str, data: String) -> McpSseEvent {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let event = McpSseEvent {
            seq,
            event_id: format!("{}:{seq}", self.session_id),
            event_type: event_type.to_owned(),
            data,
        };
        if self.replay_log.len() >= MAX_SESSION_REPLAY_EVENTS {
            self.replay_log.pop_front();
        }
        self.replay_log.push_back(event.clone());
        match self.tx.send(event.clone()) {
            Ok(_count) => {}
            Err(err) => {
                tracing::trace!(error = %err, "no active SSE broadcast receivers for MCP session event");
            }
        }
        event
    }
}

/// Stateful session manager for MCP `2025-03-26` Streamable HTTP (`L104.D.1`).
#[derive(Debug)]
pub struct McpSessionManager {
    next_session_num: AtomicU64,
    cancelled_tool_calls: AtomicU64,
    sessions: Mutex<HashMap<String, McpSessionEntry>>,
}

impl Default for McpSessionManager {
    fn default() -> Self {
        Self::new()
    }
}

impl McpSessionManager {
    /// Create a new [`McpSessionManager`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_session_num: AtomicU64::new(1),
            cancelled_tool_calls: AtomicU64::new(0),
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Return the total count of cancelled in-flight tool calls across all sessions.
    #[must_use]
    pub fn cancelled_tool_call_count(&self) -> u64 {
        self.cancelled_tool_calls.load(Ordering::SeqCst)
    }

    /// Create a new MCP session during `initialize` and return `(session_id, negotiated_version)`.
    #[must_use]
    pub fn create_session(
        &self,
        node_label: &str,
        requested_version: Option<&str>,
    ) -> (String, String) {
        let negotiated = match requested_version {
            Some(MCP_PROTOCOL_VERSION_2025) => MCP_PROTOCOL_VERSION_2025.to_owned(),
            _ => MCP_PROTOCOL_VERSION_2024.to_owned(),
        };
        let num = self.next_session_num.fetch_add(1, Ordering::Relaxed);
        let session_id = format!("mcp-sess-{node_label}-{num}");
        let mut entry = McpSessionEntry::new(session_id.clone(), negotiated.clone());
        // Seed initial endpoint announcement event (seq 1) for SSE subscribers
        let ready_payload = match serde_json::to_string(&McpSessionReadyEvent {
            event_type: "session.ready",
            session_id: &session_id,
            protocol_version: &negotiated,
        }) {
            Ok(serialized) => serialized,
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing MCP session.ready event");
                "{}".to_owned()
            }
        };
        let initial_seq = entry.push_event("endpoint", ready_payload);
        tracing::trace!(initial_event = ?initial_seq, "enqueued initial MCP SSE endpoint event");
        match self.sessions.lock() {
            Ok(mut guard) => {
                guard.insert(session_id.clone(), entry);
            }
            Err(poisoned) => {
                poisoned.into_inner().insert(session_id.clone(), entry);
            }
        }
        (session_id, negotiated)
    }

    /// Validate whether `session_id` is currently active (exists and has not been terminated).
    #[must_use]
    pub fn is_active_session(&self, session_id: &str) -> bool {
        let guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(session_id).is_some_and(|entry| !entry.terminated)
    }

    /// Return the negotiated MCP protocol version (`2024-11-05` or `2025-03-26`) for an active `session_id`.
    #[must_use]
    pub fn session_protocol_version(&self, session_id: &str) -> Option<String> {
        let guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .get(session_id)
            .filter(|entry| !entry.terminated)
            .map(|entry| entry.protocol_version.clone())
    }

    /// Mark `session_id` as initialized upon receiving `notifications/initialized`.
    pub fn mark_initialized(&self, session_id: Option<&str>) {
        let Some(sid) = session_id else {
            return;
        };
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(entry) = guard.get_mut(sid) {
            entry.initialized = true;
        }
    }

    /// Register an in-flight request cancellation token so `notifications/cancelled` or `DELETE /mcp` can abort it.
    #[must_use]
    pub fn register_in_flight(
        &self,
        session_id: Option<&str>,
        request_id_key: &str,
    ) -> Arc<InFlightRequestCancel> {
        let cancel = InFlightRequestCancel::new();
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(sid) = session_id {
            if let Some(entry) = guard.get_mut(sid) {
                if entry.terminated {
                    cancel.cancel();
                } else {
                    entry
                        .in_flight_requests
                        .insert(request_id_key.to_owned(), Arc::clone(&cancel));
                }
            }
        } else {
            // Also register in any active session so session-less notifications/cancelled can find it
            for entry in guard.values_mut() {
                if !entry.terminated {
                    entry
                        .in_flight_requests
                        .insert(request_id_key.to_owned(), Arc::clone(&cancel));
                }
            }
        }
        cancel
    }

    /// Remove an in-flight request token once `tools/call` completes.
    pub fn finish_in_flight(&self, session_id: Option<&str>, request_id_key: &str) {
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(sid) = session_id {
            if let Some(entry) = guard.get_mut(sid) {
                entry.in_flight_requests.remove(request_id_key);
            }
        } else {
            for entry in guard.values_mut() {
                entry.in_flight_requests.remove(request_id_key);
            }
        }
    }

    /// Cancel a specific request ID via `notifications/cancelled`.
    pub fn cancel_request(&self, session_id: Option<&str>, request_id_key: &str) -> bool {
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut cancelled_any = false;
        if let Some(sid) = session_id {
            if let Some(entry) = guard.get_mut(sid)
                && let Some(handle) = entry.in_flight_requests.remove(request_id_key)
            {
                handle.cancel();
                cancelled_any = true;
            }
        } else {
            for entry in guard.values_mut() {
                if let Some(handle) = entry.in_flight_requests.remove(request_id_key) {
                    handle.cancel();
                    cancelled_any = true;
                }
            }
        }
        drop(guard);
        if cancelled_any {
            self.cancelled_tool_calls.fetch_add(1, Ordering::SeqCst);
        }
        cancelled_any
    }

    /// Record an outgoing JSON-RPC message in the session's SSE replay buffer and broadcast it.
    pub fn record_session_message(
        &self,
        session_id: Option<&str>,
        data: String,
    ) -> Option<McpSseEvent> {
        let sid = session_id?;
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let entry = guard.get_mut(sid)?;
        if entry.terminated {
            return None;
        }
        let event = entry.push_event("message", data);
        drop(guard);
        Some(event)
    }

    /// Terminate an MCP session (`DELETE /mcp`), cancelling all in-flight requests.
    ///
    /// Returns `true` if the session was active and is now terminated, or `false` if unknown/already terminated.
    pub fn terminate_session(&self, session_id: &str) -> bool {
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let Some(entry) = guard.get_mut(session_id) else {
            return false;
        };
        if entry.terminated {
            return false;
        }
        entry.terminated = true;
        entry.replay_log.clear();
        let drained: Vec<(String, Arc<InFlightRequestCancel>)> =
            entry.in_flight_requests.drain().collect();
        drop(guard);
        for (_req_id, cancel_handle) in drained {
            cancel_handle.cancel();
            self.cancelled_tool_calls.fetch_add(1, Ordering::SeqCst);
        }
        true
    }

    /// Subscribe to a session's SSE stream, returning `(missed_events, live_receiver)`.
    pub fn subscribe_session(
        &self,
        session_id: &str,
        after_seq: u64,
    ) -> Option<(Vec<McpSseEvent>, broadcast::Receiver<McpSseEvent>)> {
        let guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let entry = guard.get(session_id)?;
        if entry.terminated {
            return None;
        }
        let missed: Vec<McpSseEvent> = entry
            .replay_log
            .iter()
            .filter(|ev| ev.seq > after_seq)
            .cloned()
            .collect();
        let rx = entry.tx.subscribe();
        drop(guard);
        Some((missed, rx))
    }
}

/// Normalize a JSON-RPC request ID (`Value`) into a string key for cancellation lookup.
#[must_use]
pub fn normalize_request_id_key(id: &Value) -> String {
    match id {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

/// Extract `Mcp-Session-Id` from HTTP headers.
#[must_use]
pub fn extract_session_id(headers: &HeaderMap) -> Option<String> {
    headers
        .get(HEADER_MCP_SESSION_ID)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid ASCII in MCP header");
                None
            }
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Parse `Last-Event-ID` (`<session_id>:<seq>` or `<seq>`) into `after_seq`.
#[must_use]
pub fn parse_last_event_seq(headers: &HeaderMap) -> u64 {
    let Some(raw) = headers
        .get(HEADER_LAST_EVENT_ID)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid ASCII in MCP header");
                None
            }
        })
        .map(str::trim)
    else {
        return 0;
    };
    let target = match raw.rsplit_once(':') {
        Some((_prefix, seq_str)) => seq_str,
        None => raw,
    };
    match target.parse::<u64>() {
        Ok(seq) => seq,
        Err(err) => {
            tracing::debug!(target, error = %err, "invalid Last-Event-ID sequence number; defaulting to 0");
            0
        }
    }
}

fn insert_session_header(headers: &mut HeaderMap, sid: &str) {
    match HeaderValue::from_str(sid) {
        Ok(hv) => {
            headers.insert(HEADER_MCP_SESSION_ID, hv);
        }
        Err(err) => {
            tracing::warn!(session_id = sid, error = %err, "failed encoding Mcp-Session-Id header value");
        }
    }
}

fn extract_http_auth_token(headers: &HeaderMap) -> Option<String> {
    if let Some(auth_val) = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid ASCII in Authorization header");
                None
            }
        })
    {
        let trimmed = auth_val.trim();
        let token = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
            .unwrap_or(trimmed)
            .trim();
        if !token.is_empty() {
            return Some(token.to_owned());
        }
    }
    if let Some(mcp_val) = headers.get("x-mcp-token").and_then(|v| match v.to_str() {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::debug!(error = %err, "invalid ASCII in x-mcp-token header");
            None
        }
    }) {
        let trimmed = mcp_val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    None
}

/// Verifies an incoming HTTP `Authorization: Bearer <token>` or `X-Mcp-Token: <token>` header
/// against `expected_token` in constant time, failing closed when `expected_token` is absent.
#[must_use]
pub(crate) fn verify_http_bearer_auth(headers: &HeaderMap, expected_token: Option<&str>) -> bool {
    let Some(expected) = expected_token.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let cfg = flm_config::mcp::McpConfig {
        server_auth_token: Some(expected.to_owned()),
        ..flm_config::mcp::McpConfig::default()
    };
    let presented = extract_http_auth_token(headers);
    cfg.verify_server_auth_token(presented.as_deref())
}

fn inject_http_auth_token_into_params(headers: &HeaderMap, req: &mut McpJsonRpcRequest) {
    if let Some(token) = extract_http_auth_token(headers) {
        if !req.params.is_object() {
            req.params = Value::Object(serde_json::Map::new());
        }
        if let Some(obj) = req.params.as_object_mut() {
            let meta = obj
                .entry("_meta")
                .or_insert_with(|| Value::Object(serde_json::Map::new()));
            if let Some(meta_obj) = meta.as_object_mut() {
                meta_obj
                    .entry("authToken")
                    .or_insert_with(|| Value::String(token));
            }
        }
    }
}

/// HTTP handler for `POST /mcp` supporting MCP `2024-11-05` and `2025-03-26` Streamable HTTP (`L104.D.1`).
pub async fn http_mcp_post_handler(
    AxumState(node): AxumState<Arc<UniversalPeerNode>>,
    headers: HeaderMap,
    Json(mut req): Json<McpJsonRpcRequest>,
) -> Response {
    inject_http_auth_token_into_params(&headers, &mut req);
    let inline_token = req
        .params
        .get("_meta")
        .and_then(|m| m.get("authToken").or_else(|| m.get("auth_token")))
        .and_then(Value::as_str)
        .or_else(|| req.params.get("authToken").and_then(Value::as_str));
    if !verify_http_bearer_auth(&headers, node.server_auth_token().as_deref())
        && !node
            .effective_mcp_config()
            .verify_server_auth_token(inline_token)
    {
        return (
            StatusCode::UNAUTHORIZED,
            Json(McpJsonRpcErrorEnvelope::new(
                req.id,
                JSONRPC_MCP_SESSION_OR_AUTH_ERROR,
                "Unauthorized: valid MCP server auth token required",
            )),
        )
            .into_response();
    }
    let incoming_session_id = extract_session_id(&headers);

    // If client supplied Mcp-Session-Id on a non-initialize request, verify session is active
    if req.method != "initialize"
        && let Some(ref sid) = incoming_session_id
        && !node.sessions().is_active_session(sid)
    {
        return (
            StatusCode::NOT_FOUND,
            Json(McpJsonRpcErrorEnvelope::new(
                req.id,
                JSONRPC_MCP_SESSION_OR_AUTH_ERROR,
                format!("MCP session `{sid}` not found or terminated"),
            )),
        )
            .into_response();
    }

    // Handle JSON-RPC 2.0 notifications (`notifications/initialized`, `notifications/cancelled`, or `id.is_null`)
    let is_notification = req.method.starts_with("notifications/") || req.id.is_null();
    if is_notification {
        let notif_resp = node
            .handle_mcp_jsonrpc_with_session(req, incoming_session_id.as_deref())
            .await;
        tracing::trace!(
            has_err = notif_resp.error.is_some(),
            "processed MCP JSON-RPC notification"
        );
        let mut resp = StatusCode::ACCEPTED.into_response();
        if let Some(sid) = incoming_session_id {
            insert_session_header(resp.headers_mut(), &sid);
        }
        return resp;
    }

    let (rpc_resp, active_session_id) = if req.method == "initialize" {
        let requested_version = req
            .params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let resp = node.handle_mcp_jsonrpc_with_session(req, None).await;
        if resp.error.is_none() {
            let (new_sid, _negotiated_version) = node
                .sessions()
                .create_session(node.node_label(), requested_version.as_deref());
            (resp, Some(new_sid))
        } else {
            (resp, None)
        }
    } else {
        let resp = node
            .handle_mcp_jsonrpc_with_session(req, incoming_session_id.as_deref())
            .await;
        (resp, incoming_session_id)
    };

    format_mcp_post_response(&node, &headers, rpc_resp, active_session_id)
}

fn format_mcp_post_response(
    node: &UniversalPeerNode,
    headers: &HeaderMap,
    rpc_resp: super::McpJsonRpcResponse,
    active_session_id: Option<String>,
) -> Response {
    let serialized_resp = serde_json::to_string(&rpc_resp).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing JSON-RPC response in mcp_session");
        "{}".to_owned()
    });
    let stamped_event = node
        .sessions()
        .record_session_message(active_session_id.as_deref(), serialized_resp.clone());

    let wants_sse = headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid ASCII in MCP header");
                None
            }
        })
        .is_some_and(|accept| {
            accept.contains("text/event-stream") && !accept.contains("application/json")
        });

    let mut response = if wants_sse {
        let ev = stamped_event.map_or_else(
            || Event::default().event("message").data(serialized_resp),
            |e| e.to_axum_event(),
        );
        let stream = futures::stream::once(async move { Ok::<Event, Infallible>(ev) });
        Sse::new(stream).into_response()
    } else {
        Json(rpc_resp).into_response()
    };

    if let Some(sid) = active_session_id {
        insert_session_header(response.headers_mut(), &sid);
    }
    response
}

/// HTTP handler for `GET /mcp` opening a server-to-client SSE stream with `Last-Event-ID` replay (`L104.D.1`).
pub async fn http_mcp_get_sse(
    AxumState(node): AxumState<Arc<UniversalPeerNode>>,
    headers: HeaderMap,
) -> Response {
    if !verify_http_bearer_auth(&headers, node.server_auth_token().as_deref()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(McpJsonRpcErrorEnvelope::new(
                Value::Null,
                JSONRPC_MCP_SESSION_OR_AUTH_ERROR,
                "Unauthorized: valid MCP server auth token required",
            )),
        )
            .into_response();
    }

    let Some(session_id) = extract_session_id(&headers) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(McpJsonRpcErrorEnvelope::new(
                Value::Null,
                JSONRPC_INVALID_REQUEST,
                "Missing required Mcp-Session-Id header on GET /mcp",
            )),
        )
            .into_response();
    };

    let after_seq = parse_last_event_seq(&headers);
    let Some((missed_events, rx)) = node.sessions().subscribe_session(&session_id, after_seq)
    else {
        return (
            StatusCode::NOT_FOUND,
            Json(McpJsonRpcErrorEnvelope::new(
                Value::Null,
                JSONRPC_MCP_SESSION_OR_AUTH_ERROR,
                format!("MCP session `{session_id}` not found or terminated"),
            )),
        )
            .into_response();
    };

    let replay_stream = futures::stream::iter(
        missed_events
            .into_iter()
            .map(|ev| Ok::<Event, Infallible>(ev.to_axum_event())),
    );
    let live_stream = futures::stream::unfold(rx, |mut receiver| async move {
        loop {
            match receiver.recv().await {
                Ok(ev) => return Some((Ok::<Event, Infallible>(ev.to_axum_event()), receiver)),
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });

    let mut resp = Sse::new(replay_stream.chain(live_stream))
        .keep_alive(
            axum::response::sse::KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response();
    insert_session_header(resp.headers_mut(), &session_id);
    resp
}

/// HTTP handler for `DELETE /mcp` terminating the session and cancelling in-flight tools (`L104.D.1`).
pub async fn http_mcp_delete_session(
    AxumState(node): AxumState<Arc<UniversalPeerNode>>,
    headers: HeaderMap,
) -> Response {
    if !verify_http_bearer_auth(&headers, node.server_auth_token().as_deref()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(McpJsonRpcErrorEnvelope::new(
                Value::Null,
                JSONRPC_MCP_SESSION_OR_AUTH_ERROR,
                "Unauthorized: valid MCP server auth token required",
            )),
        )
            .into_response();
    }

    let Some(session_id) = extract_session_id(&headers) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(McpJsonRpcErrorEnvelope::new(
                Value::Null,
                JSONRPC_INVALID_REQUEST,
                "Missing required Mcp-Session-Id header on DELETE /mcp",
            )),
        )
            .into_response();
    };

    if !node.sessions().terminate_session(&session_id) {
        return (
            StatusCode::NOT_FOUND,
            Json(McpJsonRpcErrorEnvelope::new(
                Value::Null,
                JSONRPC_MCP_SESSION_OR_AUTH_ERROR,
                format!("MCP session `{session_id}` not found or already terminated"),
            )),
        )
            .into_response();
    }

    StatusCode::NO_CONTENT.into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatApp, ChatConfig, MockBackend};

    #[tokio::test]
    async fn mcp_get_sse_and_delete_session_enforce_bearer_auth() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut flm_cfg = flm_config::FlmConfig::default();
        flm_cfg.mcp.server_auth_token = Some("secret-mesh-token".to_owned());
        let chat_cfg = ChatConfig::new(dir.path()).with_agent_config(flm_cfg);
        let app = ChatApp::open(chat_cfg, Arc::new(MockBackend::new(Vec::new(), 4096)))
            .await
            .expect("open ChatApp");
        let node = UniversalPeerNode::new("auth_test_node", app).expect("UniversalPeerNode::new");
        let (sid, _) = node
            .sessions()
            .create_session("auth_test_node", Some(MCP_PROTOCOL_VERSION_2025));

        let mut unauth_headers = HeaderMap::new();
        insert_session_header(&mut unauth_headers, &sid);

        let get_unauth =
            http_mcp_get_sse(AxumState(Arc::clone(&node)), unauth_headers.clone()).await;
        assert_eq!(get_unauth.status(), StatusCode::UNAUTHORIZED);

        let del_unauth =
            http_mcp_delete_session(AxumState(Arc::clone(&node)), unauth_headers).await;
        assert_eq!(del_unauth.status(), StatusCode::UNAUTHORIZED);
        assert!(node.sessions().is_active_session(&sid));

        let mut auth_headers = HeaderMap::new();
        insert_session_header(&mut auth_headers, &sid);
        auth_headers.insert(
            axum::http::header::AUTHORIZATION,
            HeaderValue::from_static("Bearer secret-mesh-token"),
        );

        let get_ok = http_mcp_get_sse(AxumState(Arc::clone(&node)), auth_headers.clone()).await;
        assert_eq!(get_ok.status(), StatusCode::OK);

        let del_ok = http_mcp_delete_session(AxumState(Arc::clone(&node)), auth_headers).await;
        assert_eq!(del_ok.status(), StatusCode::NO_CONTENT);
        assert!(!node.sessions().is_active_session(&sid));
    }
}

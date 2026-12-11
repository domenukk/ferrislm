#![forbid(unsafe_code)]
//! Live remote control pairing and interactive session sync over HTTP (`/remote/*`).

use std::{
    collections::BTreeSet,
    fmt::{self, Write as _},
    pin::Pin,
    sync::{Arc, PoisonError, RwLock},
};

use axum::{
    Json, Router,
    extract::State as AxumState,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use ring::{
    hmac,
    rand::{SecureRandom as _, SystemRandom},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::wire::MeshHttpErrorEnvelope;
use crate::{
    app::ChatApp,
    error::ChatError,
    hex::encode_lower,
    turn_control::SteerMode,
    types::{
        ApprovalDecision, ApprovalId, ConversationId, Page, PresetId, current_timestamp_secs,
        is_valid_id_str,
    },
};

/// `GET` route returning live remote control session status.
pub const REMOTE_ROUTE_STATUS: &str = "/remote/status";
/// `GET` route listing pending interactive tool approvals.
pub const REMOTE_ROUTE_APPROVALS: &str = "/remote/approvals";
/// `POST` route resolving a pending interactive tool approval.
pub const REMOTE_ROUTE_APPROVAL: &str = "/remote/approval";
/// `POST` route submitting a prompt to the active local session.
pub const REMOTE_ROUTE_PROMPT: &str = "/remote/prompt";
/// `POST` route stopping the active generation turn.
pub const REMOTE_ROUTE_STOP: &str = "/remote/stop";
/// Prefix attached to every CSPRNG remote control bearer token.
pub const REMOTE_TOKEN_PREFIX: &str = "flm_rc_";
/// Pairing URI scheme and authority prefix (`flm://remote?...`).
pub const REMOTE_PAIRING_URI_SCHEME: &str = "flm://remote";
/// Optional header identifying the remote client device label.
pub const REMOTE_CLIENT_HEADER: &str = "x-flm-remote-client";
/// CSPRNG token entropy length in bytes (`256` bits).
pub const REMOTE_TOKEN_ENTROPY_BYTES: usize = 32;
/// Length of the short human verification code.
pub const REMOTE_VERIFICATION_CODE_LEN: usize = 6;
/// Maximum byte length accepted for remote prompt payloads (`64 KiB`).
pub const REMOTE_MAX_PROMPT_BYTES: usize = 64 * 1024;

const BEARER_PREFIX: &str = "bearer ";
const HTTP_PREFIX: &str = "http://";
const HTTPS_PREFIX: &str = "https://";
const DEFAULT_CLIENT: &str = "remote-client";
const MAX_CLIENTS: usize = 64;
const PREVIEW_CHARS: usize = 200;
const GRID_SIZE: usize = 7;
const MS_PER_SEC: u64 = 1_000;
const CODE_ALPHABET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const ERR_UNAUTH: &str = "Unauthorized: valid remote control bearer token required";
const ERR_BAD_START: &str = "host_label must be non-empty and bind_url http(s)://";
const ERR_CSPRNG: &str = "OS CSPRNG fill failed while generating remote control token";
const ERR_BAD_PROMPT: &str = "prompt must be non-empty and within size limit";
const ERR_INVALID_ID: &str = "identifier is empty or malformed";

/// Boxed pinned future returned by [`RemoteControlDelegate`] operations.
pub type RemoteControlFuture<'a, T> =
    Pin<Box<dyn Future<Output = Result<T, ChatError>> + Send + 'a>>;
type RcFut<'a, T> = RemoteControlFuture<'a, T>;
type RcState = AxumState<Arc<RemoteControlHandle>>;
type ApiResult<T> = Result<Json<T>, Response>;
type PendingList = Vec<RemotePendingApprovalItem>;

/// Remote user decision for a pending interactive tool approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteApprovalAction {
    /// Permit this single tool execution once.
    AllowOnce,
    /// Permit this tool for the rest of the active session.
    AllowSession,
    /// Reject the pending tool execution.
    Deny,
}

impl RemoteApprovalAction {
    /// Converts this wire action into the core [`ApprovalDecision`].
    #[must_use]
    pub const fn to_approval_decision(self) -> ApprovalDecision {
        match self {
            Self::AllowOnce => ApprovalDecision::AllowOnce,
            Self::AllowSession => ApprovalDecision::AllowConversation,
            Self::Deny => ApprovalDecision::Deny,
        }
    }
}

/// Wire description of one pending interactive tool approval.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemotePendingApprovalItem {
    /// Unique approval request identifier.
    pub approval_id: String,
    /// Conversation owning the parked turn.
    pub conversation_id: String,
    /// Tool name awaiting approval.
    pub tool_name: String,
    /// Required permission tier string.
    pub permission: String,
    /// Truncated preview of the tool arguments.
    pub arguments_preview: String,
    /// UTC epoch seconds when the approval was requested.
    pub requested_at_unix_secs: u64,
}

/// Response body returned by `GET /remote/approvals`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemotePendingApprovalsResponse {
    /// Whether remote control is currently active.
    pub active: bool,
    /// Pending approvals awaiting a remote user decision.
    pub pending: PendingList,
}

/// Request body accepted by `POST /remote/approval`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteApprovalDecisionRequest {
    /// Target approval request identifier.
    pub approval_id: String,
    /// User decision (`allow_once`, `allow_session`, or `deny`).
    pub decision: RemoteApprovalAction,
}

/// Request body accepted by `POST /remote/prompt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemotePromptRequest {
    /// Optional target conversation ID; defaults to the session's active conversation.
    pub conversation_id: Option<String>,
    /// Prompt text dispatched to the local session.
    pub prompt: String,
}

/// Typed acknowledgement body returned by `POST /remote/{approval,prompt,stop}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteCommandReceipt {
    /// Whether the requested remote command succeeded.
    pub ok: bool,
    /// Associated conversation identifier, when applicable.
    pub conversation_id: Option<String>,
    /// Optional resolved approval ID or queue reference.
    pub reference_id: Option<String>,
}

/// Response body returned by `GET /remote/status` and [`RemoteControlSessionState::status`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteControlStatusResponse {
    /// Whether remote control is active.
    pub active: bool,
    /// Host label advertised during pairing.
    pub host_label: String,
    /// Base HTTP/HTTPS bind URL.
    pub bind_url: String,
    /// Active conversation ID targeted by default.
    pub active_conversation_id: Option<String>,
    /// Distinct authenticated remote clients observed in this session.
    pub connected_clients: usize,
    /// Pending interactive tool approvals waiting for remote resolution.
    pub pending_approvals_count: usize,
    /// UTC epoch seconds when remote control started (`None` when inactive).
    pub started_at_unix_secs: Option<u64>,
}

/// Pairing bundle returned by [`RemoteControlSessionState::start_session`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteControlPairingInfo {
    /// Human-readable host label.
    pub host_label: String,
    /// Base bind URL advertised to remote clients.
    pub bind_url: String,
    /// 32-byte OS CSPRNG bearer token prefixed with [`REMOTE_TOKEN_PREFIX`] (never serialized to logs/JSON).
    #[serde(skip_serializing, default)]
    pub token: String,
    /// Short 6-character human verification code.
    pub verification_code: String,
    /// Copyable `flm://remote?...` pairing URI (contains bearer token; never serialized to JSON/logs).
    #[serde(skip_serializing, default)]
    pub pairing_uri: String,
    /// Compact terminal pairing card with visual matrix badge (contains pairing URI; never serialized to JSON/logs).
    #[serde(skip_serializing, default)]
    pub pairing_card: String,
    /// Optional active conversation ID bound to this session.
    pub active_conversation_id: Option<ConversationId>,
    /// UTC epoch seconds when this session started.
    pub started_at_unix_secs: u64,
}

impl fmt::Debug for RemoteControlPairingInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteControlPairingInfo")
            .field("token", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

/// Integration bridge connecting remote control HTTP handlers to a live local session.
pub trait RemoteControlDelegate: Send + Sync + fmt::Debug {
    /// Lists pending interactive tool approvals awaiting decision.
    fn list_pending_approvals(&self) -> RcFut<'_, PendingList>;
    /// Resolves `id` with `act` in the local approval broker.
    fn resolve_approval(&self, id: String, act: RemoteApprovalAction) -> RcFut<'_, ()>;
    /// Dispatches or queues `prompt` onto `conv`.
    fn submit_prompt(
        &self,
        conv: Option<ConversationId>,
        prompt: String,
    ) -> RcFut<'_, RemoteCommandReceipt>;
    /// Requests cancellation of the active turn.
    fn stop_active_turn(&self, conv: Option<ConversationId>) -> RcFut<'_, bool>;
}

impl RemoteControlDelegate for ChatApp {
    fn list_pending_approvals(&self) -> RcFut<'_, PendingList> {
        Box::pin(async move {
            let store = &self.inner.runtime_persistence.redb_store;
            let mut out = Vec::new();
            for r in store.load_pending_approvals().await? {
                let raw = r.arguments.to_string();
                out.push(RemotePendingApprovalItem {
                    approval_id: r.approval_id,
                    conversation_id: r.conversation_id.as_str().to_owned(),
                    tool_name: r.tool_name.as_str().to_owned(),
                    permission: r.permission.as_str().to_owned(),
                    arguments_preview: raw.chars().take(PREVIEW_CHARS).collect(),
                    requested_at_unix_secs: r.requested_at_ms.div_euclid(MS_PER_SEC),
                });
            }
            out.sort_by_key(|a| a.requested_at_unix_secs);
            Ok(out)
        })
    }

    fn resolve_approval(&self, id: String, act: RemoteApprovalAction) -> RcFut<'_, ()> {
        let aid = ApprovalId::new(id);
        Box::pin(crate::turn_control::respond_to_approval(
            &self.inner,
            aid,
            act.to_approval_decision(),
        ))
    }

    fn submit_prompt(
        &self,
        conv: Option<ConversationId>,
        prompt: String,
    ) -> RcFut<'_, RemoteCommandReceipt> {
        Box::pin(async move {
            let fg = self.inner.foreground_conversation.read().await.clone();
            let cid = if let Some(c) = conv.or(fg) {
                c
            } else if let Some(first) = self.conversations(Page::default()).await?.first() {
                first.id.clone()
            } else {
                self.create(PresetId::assistant()).await?
            };
            if self.is_conversation_streaming(&cid).await {
                self.steer(cid.clone(), prompt, SteerMode::NextTurn).await?;
            } else {
                let mut stream = self
                    .send(cid.clone(), crate::types::UserInput::text(prompt))
                    .await?;
                tokio::spawn(async move {
                    while let Some(ev) = stream.next().await {
                        tracing::trace!(?ev, "remote control prompt turn event");
                    }
                });
            }
            let conversation_id = Some(cid.as_str().to_owned());
            Ok(RemoteCommandReceipt {
                ok: true,
                conversation_id,
                reference_id: None,
            })
        })
    }

    fn stop_active_turn(&self, conv: Option<ConversationId>) -> RcFut<'_, bool> {
        Box::pin(async move {
            let active = match &conv {
                Some(c) => self.is_conversation_streaming(c).await,
                None => !self.active_turn_ids().await.is_empty(),
            };
            self.stop_active_turn_for_conversation(conv.as_ref())
                .await?;
            Ok(active)
        })
    }
}

#[derive(Debug)]
struct ActiveRemoteSession {
    pairing: RemoteControlPairingInfo,
    connected_clients: BTreeSet<String>,
    pending_approvals_count: usize,
}

/// Thread-safe session manager owning live remote control credentials and client tracking.
#[derive(Debug, Clone, Default)]
pub struct RemoteControlSessionState {
    inner: Arc<RwLock<Option<ActiveRemoteSession>>>,
}

impl RemoteControlSessionState {
    /// Creates an inactive [`RemoteControlSessionState`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn mutate(&self, f: impl FnOnce(&mut ActiveRemoteSession)) {
        if let Some(s) = self
            .inner
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            f(s);
        }
    }

    /// Starts or rotates a remote control session with a fresh 32-byte OS CSPRNG token.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `host_label`/`bind_url` is invalid or OS CSPRNG fails.
    pub fn start_session(
        &self,
        host_label: &str,
        bind_url: &str,
        conversation_id: Option<ConversationId>,
    ) -> Result<RemoteControlPairingInfo, ChatError> {
        let (host, url) = (host_label.trim(), bind_url.trim().trim_end_matches('/'));
        let has_http = url.starts_with(HTTP_PREFIX) || url.starts_with(HTTPS_PREFIX);
        if host.is_empty() || !has_http || url.chars().any(char::is_whitespace) {
            return Err(ChatError::InvalidArgument {
                reason: ERR_BAD_START.to_owned(),
            });
        }
        let (token, code) = generate_remote_token_and_code()?;
        let (u, t, c, h) = (enc(url), enc(&token), enc(&code), enc(host));
        let uri = format!("{REMOTE_PAIRING_URI_SCHEME}?url={u}&token={t}&code={c}&host={h}");
        let info = RemoteControlPairingInfo {
            host_label: host.to_owned(),
            bind_url: url.to_owned(),
            token,
            pairing_card: render_pairing_card(host, url, &code, &uri),
            verification_code: code,
            pairing_uri: uri,
            active_conversation_id: conversation_id,
            started_at_unix_secs: current_timestamp_secs(),
        };
        let active = ActiveRemoteSession {
            pairing: info.clone(),
            connected_clients: BTreeSet::new(),
            pending_approvals_count: 0,
        };
        *self.inner.write().unwrap_or_else(PoisonError::into_inner) = Some(active);
        Ok(info)
    }

    /// Immediately revokes the active token, clears client state, and disables remote control.
    pub fn stop_session(&self) {
        *self.inner.write().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Verifies `presented` in constant time against the active session token.
    #[must_use]
    pub fn verify_token(&self, presented: &str) -> bool {
        if presented.is_empty() {
            return false;
        }
        let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        let Some(s) = guard.as_ref() else {
            return false;
        };
        let key = hmac::Key::new(hmac::HMAC_SHA256, s.pairing.token.as_bytes());
        let expected_tag = hmac::sign(&key, s.pairing.token.as_bytes());
        drop(guard);
        if let Err(err) = hmac::verify(&key, presented.as_bytes(), expected_tag.as_ref()) {
            tracing::debug!(error = %err, "remote control bearer token rejected");
            false
        } else {
            true
        }
    }

    /// Returns a point-in-time [`RemoteControlStatusResponse`].
    #[must_use]
    pub fn status(&self) -> RemoteControlStatusResponse {
        let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        let resp = match guard.as_ref() {
            None => RemoteControlStatusResponse::default(),
            Some(s) => {
                let p = &s.pairing;
                let conv = p
                    .active_conversation_id
                    .as_ref()
                    .map(|i| i.as_str().to_owned());
                RemoteControlStatusResponse {
                    active: true,
                    host_label: p.host_label.clone(),
                    bind_url: p.bind_url.clone(),
                    active_conversation_id: conv,
                    connected_clients: s.connected_clients.len(),
                    pending_approvals_count: s.pending_approvals_count,
                    started_at_unix_secs: Some(p.started_at_unix_secs),
                }
            }
        };
        drop(guard);
        resp
    }
}

/// Shared Axum state combining [`RemoteControlSessionState`] with a [`RemoteControlDelegate`].
#[derive(Debug, Clone)]
pub struct RemoteControlHandle {
    /// Live pairing and token state.
    pub session: RemoteControlSessionState,
    /// Session action delegate.
    pub delegate: Arc<dyn RemoteControlDelegate>,
}

impl RemoteControlHandle {
    /// Creates a new [`RemoteControlHandle`].
    #[must_use]
    pub fn new(
        session: RemoteControlSessionState,
        delegate: Arc<dyn RemoteControlDelegate>,
    ) -> Arc<Self> {
        Arc::new(Self { session, delegate })
    }

    /// Creates a [`RemoteControlHandle`] wired directly to a live [`ChatApp`]'s shared remote control state.
    #[must_use]
    pub fn for_chat_app(app: ChatApp) -> Arc<Self> {
        let session = app.inner.subsystems.remote_control.clone();
        Self::new(session, Arc::new(app))
    }
}

/// Builds the Axum [`Router`] exposing all authenticated `/remote/*` endpoints.
pub fn build_remote_control_router(state: Arc<RemoteControlHandle>) -> Router {
    Router::new()
        .route(REMOTE_ROUTE_STATUS, get(get_status))
        .route(REMOTE_ROUTE_APPROVALS, get(get_approvals))
        .route(REMOTE_ROUTE_APPROVAL, post(post_approval))
        .route(REMOTE_ROUTE_PROMPT, post(post_prompt))
        .route(REMOTE_ROUTE_STOP, post(post_stop))
        .with_state(state)
}

async fn get_status(
    AxumState(h): RcState,
    hdr: HeaderMap,
) -> ApiResult<RemoteControlStatusResponse> {
    authorize_request(&h, &hdr)?;
    let list_res = h.delegate.list_pending_approvals().await;
    let items = list_res.map_err(|e| chat_err(&e))?;
    h.session
        .mutate(|s| s.pending_approvals_count = items.len());
    Ok(Json(h.session.status()))
}

async fn get_approvals(
    AxumState(h): RcState,
    hdr: HeaderMap,
) -> ApiResult<RemotePendingApprovalsResponse> {
    authorize_request(&h, &hdr)?;
    let list_res = h.delegate.list_pending_approvals().await;
    let bound_conv = h.session.status().active_conversation_id;
    let mut pending = list_res.map_err(|e| chat_err(&e))?;
    if let Some(ref active_cid) = bound_conv {
        pending
            .retain(|item| item.conversation_id.is_empty() || item.conversation_id == *active_cid);
    }
    h.session
        .mutate(|s| s.pending_approvals_count = pending.len());
    let active = h.session.status().active;
    Ok(Json(RemotePendingApprovalsResponse { active, pending }))
}

async fn post_approval(
    AxumState(h): RcState,
    hdr: HeaderMap,
    Json(req): Json<RemoteApprovalDecisionRequest>,
) -> ApiResult<RemoteCommandReceipt> {
    authorize_request(&h, &hdr)?;
    let id = req.approval_id.trim();
    if id.is_empty() {
        return Err(err_resp(StatusCode::BAD_REQUEST, ERR_INVALID_ID));
    }
    if let Some(bound_cid) = h.session.status().active_conversation_id {
        let pending = h
            .delegate
            .list_pending_approvals()
            .await
            .map_err(|e| chat_err(&e))?;
        if let Some(found) = pending.iter().find(|item| item.approval_id == id)
            && !found.conversation_id.is_empty()
            && found.conversation_id != bound_cid
        {
            return Err(err_resp(
                StatusCode::FORBIDDEN,
                "approval belongs to a different conversation",
            ));
        }
    }
    let res = h
        .delegate
        .resolve_approval(id.to_owned(), req.decision)
        .await;
    res.map_err(|e| chat_err(&e))?;
    h.session
        .mutate(|s| s.pending_approvals_count = s.pending_approvals_count.saturating_sub(1));
    let reference_id = Some(id.to_owned());
    Ok(Json(RemoteCommandReceipt {
        ok: true,
        conversation_id: None,
        reference_id,
    }))
}

async fn post_prompt(
    AxumState(h): RcState,
    hdr: HeaderMap,
    Json(req): Json<RemotePromptRequest>,
) -> ApiResult<RemoteCommandReceipt> {
    authorize_request(&h, &hdr)?;
    let prompt = req.prompt.trim();
    if prompt.is_empty() || prompt.len() > REMOTE_MAX_PROMPT_BYTES {
        let sc = if prompt.is_empty() {
            StatusCode::BAD_REQUEST
        } else {
            StatusCode::PAYLOAD_TOO_LARGE
        };
        return Err(err_resp(sc, ERR_BAD_PROMPT));
    }
    let bound_conv = h.session.status().active_conversation_id;
    let conv = match req.conversation_id {
        Some(raw) if is_valid_id_str(raw.trim()) => {
            let trimmed = raw.trim();
            if let Some(ref active_cid) = bound_conv
                && trimmed != active_cid
            {
                return Err(err_resp(
                    StatusCode::FORBIDDEN,
                    "prompt target does not match bound remote-control conversation",
                ));
            }
            Some(ConversationId::new(trimmed))
        }
        Some(_) => return Err(err_resp(StatusCode::BAD_REQUEST, ERR_INVALID_ID)),
        None => bound_conv.map(ConversationId::new),
    };
    let sub_res = h.delegate.submit_prompt(conv, prompt.to_owned()).await;
    let rec = sub_res.map_err(|e| chat_err(&e))?;
    if let Some(ref cid) = rec.conversation_id
        && is_valid_id_str(cid)
    {
        h.session
            .mutate(|s| s.pairing.active_conversation_id = Some(ConversationId::new(cid.as_str())));
    }
    Ok(Json(rec))
}

async fn post_stop(AxumState(h): RcState, hdr: HeaderMap) -> ApiResult<RemoteCommandReceipt> {
    authorize_request(&h, &hdr)?;
    let conv = h
        .session
        .status()
        .active_conversation_id
        .map(ConversationId::new);
    let stop_res = h.delegate.stop_active_turn(conv.clone()).await;
    let ok = stop_res.map_err(|e| chat_err(&e))?;
    let conversation_id = conv.map(|i| i.as_str().to_owned());
    Ok(Json(RemoteCommandReceipt {
        ok,
        conversation_id,
        reference_id: None,
    }))
}

fn authorize_request(handle: &RemoteControlHandle, headers: &HeaderMap) -> Result<(), Response> {
    let hdr_str = |k: header::HeaderName| match headers.get(k)?.to_str() {
        Ok(s) => Some(s.trim()),
        Err(e) => {
            tracing::debug!(error = %e, "non-ASCII header");
            None
        }
    };
    let unauth = || err_resp(StatusCode::UNAUTHORIZED, ERR_UNAUTH);
    let raw = hdr_str(header::AUTHORIZATION).ok_or_else(unauth)?;
    let n = BEARER_PREFIX.len();
    let has = raw
        .get(..n)
        .is_some_and(|p| p.eq_ignore_ascii_case(BEARER_PREFIX));
    let tok = if has {
        raw.get(n..).unwrap_or("").trim()
    } else {
        ""
    };
    if tok.chars().any(char::is_whitespace) || !handle.session.verify_token(tok) {
        return Err(unauth());
    }
    let client_hdr = hdr_str(header::HeaderName::from_static(REMOTE_CLIENT_HEADER));
    let raw_c = client_hdr
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_CLIENT);
    let client: String = raw_c.chars().take(MAX_CLIENTS).collect();
    handle.session.mutate(|s| {
        if s.connected_clients.contains(&client) || s.connected_clients.len() < MAX_CLIENTS {
            s.connected_clients.insert(client);
        }
    });
    Ok(())
}

fn chat_err(err: &ChatError) -> Response {
    let sc = match err {
        ChatError::InvalidArgument { .. } => StatusCode::BAD_REQUEST,
        ChatError::MalformedId { .. } | ChatError::ConversationNotFound { .. } => {
            StatusCode::NOT_FOUND
        }
        _ => {
            tracing::warn!(error = %err, "remote control delegate error");
            StatusCode::INTERNAL_SERVER_ERROR
        }
    };
    err_resp(sc, &err.to_string())
}

fn err_resp(status: StatusCode, message: &str) -> Response {
    (status, Json(MeshHttpErrorEnvelope::from_message(message))).into_response()
}

fn generate_remote_token_and_code() -> Result<(String, String), ChatError> {
    let mut raw = [0_u8; REMOTE_TOKEN_ENTROPY_BYTES + REMOTE_VERIFICATION_CODE_LEN];
    let err_fn = |_e| ChatError::Internal {
        details: ERR_CSPRNG.to_owned(),
    };
    SystemRandom::new().fill(&mut raw).map_err(err_fn)?;
    let (tok_slice, code_slice) = raw.split_at(REMOTE_TOKEN_ENTROPY_BYTES);
    let token = format!("{REMOTE_TOKEN_PREFIX}{}", encode_lower(tok_slice));
    let ch = |&b: &u8| {
        CODE_ALPHABET
            .get(usize::from(b & 0x1f))
            .map_or('A', |&c| char::from(c))
    };
    Ok((token, code_slice.iter().map(ch).collect()))
}

fn enc(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else if let Err(err) = write!(out, "%{b:02X}") {
            tracing::warn!(error = %err, "percent-encoding failed");
        }
    }
    out
}

fn render_pairing_card(host: &str, url: &str, code: &str, uri: &str) -> String {
    let digest = Sha256::digest(uri.as_bytes());
    let bytes = digest.as_slice();
    let mut badge = String::new();
    for r in 0..GRID_SIZE {
        badge.push_str("  ");
        for c in 0..GRID_SIZE {
            let edge = r == 0 || c == 0 || r == GRID_SIZE - 1 || c == GRID_SIZE - 1;
            let bit = r.saturating_mul(GRID_SIZE).saturating_add(c);
            let b_opt = bytes.get((bit >> 3) & 0x1f);
            let on = edge || b_opt.is_some_and(|&b| (b & (1_u8 << (bit & 0x07))) != 0);
            badge.push_str(if on { "██" } else { "  " });
        }
        badge.push('\n');
    }
    format!(
        "=== ferrisLM Remote Control ===\nHost: {host} | Code: {code}\nURL:  {url}\n{badge}URI:  {uri}\n"
    )
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard};

    use axum::http::HeaderValue;

    use super::*;

    type MockData = (PendingList, Vec<RemoteApprovalAction>, usize, usize);

    #[derive(Debug, Default)]
    struct MockDelegate(Mutex<MockData>);

    fn lock(m: &Mutex<MockData>) -> MutexGuard<'_, MockData> {
        m.lock().unwrap_or_else(PoisonError::into_inner)
    }

    impl RemoteControlDelegate for MockDelegate {
        fn list_pending_approvals(&self) -> RcFut<'_, PendingList> {
            let items = lock(&self.0).0.clone();
            Box::pin(async move { Ok(items) })
        }

        fn resolve_approval(&self, id: String, act: RemoteApprovalAction) -> RcFut<'_, ()> {
            let mut g = lock(&self.0);
            let n = g.0.len();
            g.0.retain(|i| i.approval_id != id);
            let res = if g.0.len() == n {
                Err(ChatError::MalformedId { details: id })
            } else {
                g.1.push(act);
                Ok(())
            };
            drop(g);
            Box::pin(async move { res })
        }

        fn submit_prompt(
            &self,
            conv: Option<ConversationId>,
            _p: String,
        ) -> RcFut<'_, RemoteCommandReceipt> {
            lock(&self.0).2 += 1;
            let conversation_id = conv.map(|c| c.as_str().to_owned());
            let rec = RemoteCommandReceipt {
                ok: true,
                conversation_id,
                reference_id: None,
            };
            Box::pin(async move { Ok(rec) })
        }

        fn stop_active_turn(&self, _conv: Option<ConversationId>) -> RcFut<'_, bool> {
            lock(&self.0).3 += 1;
            Box::pin(async move { Ok(true) })
        }
    }

    fn bearer(tok: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        let val = HeaderValue::from_str(&format!("Bearer {tok}")).expect("a");
        h.insert(header::AUTHORIZATION, val);
        h.insert(REMOTE_CLIENT_HEADER, HeaderValue::from_static("phone"));
        h
    }

    #[tokio::test]
    async fn remote_control_pairing_auth_prompt_approvals_stop_and_revocation() {
        let mk = |id: &str| RemotePendingApprovalItem {
            approval_id: id.to_owned(),
            ..Default::default()
        };
        let init = (vec![mk("a1"), mk("a2")], Vec::new(), 0, 0);
        let delegate = Arc::new(MockDelegate(Mutex::new(init)));
        let s = RemoteControlSessionState::new();
        assert!(s.start_session("", "http://127.0.0.1:8080", None).is_err());
        assert!(s.start_session("devbox", "ftp://127.0.0.1", None).is_err());
        let dyn_del: Arc<dyn RemoteControlDelegate> = delegate.clone();
        let handle = RemoteControlHandle::new(s.clone(), dyn_del);
        let _router = build_remote_control_router(Arc::clone(&handle));
        let st = || AxumState(Arc::clone(&handle));
        let c1 = Some(ConversationId::new("c1"));
        let info = s
            .start_session("Dev Box", "http://127.0.0.1:8765/", c1)
            .expect("ok");
        let exp_len = REMOTE_TOKEN_PREFIX.len() + REMOTE_TOKEN_ENTROPY_BYTES * 2;
        assert!(info.token.starts_with(REMOTE_TOKEN_PREFIX) && info.token.len() == exp_len);
        assert_eq!(info.verification_code.len(), REMOTE_VERIFICATION_CODE_LEN);
        assert!(
            info.pairing_uri
                .starts_with("flm://remote?url=http%3A%2F%2F127.0.0.1%3A8765")
        );
        assert!(info.pairing_card.contains(&info.verification_code));
        assert!(info.pairing_card.contains("██"));
        assert!(s.verify_token(&info.token) && !s.verify_token("flm_rc_wrong"));
        let r_no = get_status(st(), HeaderMap::new()).await;
        let r_bad = get_status(st(), bearer("bad")).await;
        assert_eq!(r_no.expect_err("no").status(), StatusCode::UNAUTHORIZED);
        assert_eq!(r_bad.expect_err("bad").status(), StatusCode::UNAUTHORIZED);
        let hdrs = bearer(&info.token);
        let Json(status) = get_status(st(), hdrs.clone()).await.expect("status");
        assert!(status.active && status.connected_clients == 1);
        assert_eq!(status.pending_approvals_count, 2);
        let Json(apprs) = get_approvals(st(), hdrs.clone()).await.expect("list");
        assert_eq!(apprs.pending.len(), 2);
        let pr_req = RemotePromptRequest {
            conversation_id: None,
            prompt: "Run".to_owned(),
        };
        let Json(pr) = post_prompt(st(), hdrs.clone(), Json(pr_req))
            .await
            .expect("prompt");
        assert!(pr.ok && pr.conversation_id.as_deref() == Some("c1"));
        for (id, dec) in [
            ("a1", RemoteApprovalAction::AllowOnce),
            ("a2", RemoteApprovalAction::Deny),
        ] {
            let req = RemoteApprovalDecisionRequest {
                approval_id: id.to_owned(),
                decision: dec,
            };
            let Json(ack) = post_approval(st(), hdrs.clone(), Json(req))
                .await
                .expect("ok");
            assert!(ack.ok && ack.reference_id.as_deref() == Some(id));
        }
        let dup = RemoteApprovalDecisionRequest {
            approval_id: "a1".to_owned(),
            decision: RemoteApprovalAction::Deny,
        };
        let r_dup = post_approval(st(), hdrs.clone(), Json(dup)).await;
        assert_eq!(r_dup.expect_err("404").status(), StatusCode::NOT_FOUND);
        let Json(stop_ack) = post_stop(st(), hdrs.clone()).await.expect("stop");
        assert!(stop_ack.ok);
        let (_, resolved, prompts, stops) = lock(&delegate.0).clone();
        assert_eq!((prompts, resolved.len(), stops), (1, 2, 1));
        s.stop_session();
        assert!(!s.status().active && !s.verify_token(&info.token));
        let r_rev = get_status(st(), hdrs).await;
        assert_eq!(r_rev.expect_err("rev").status(), StatusCode::UNAUTHORIZED);
    }
}

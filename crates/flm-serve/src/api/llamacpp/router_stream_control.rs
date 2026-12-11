//! Resumable stream lookup (`GET /v1/streams/lookup`) and active stream control
//! (`POST /v1/chat/completions/control`: `pause` / `resume` / `cancel`) for `flm-serve` (`L137.F.2`).

#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use axum::{
    Extension, Json,
    body::{Body, Bytes},
    extract::{Query, State},
    response::Response,
};
use futures::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::{
    api::replay_hub::{StreamReplayHub, resolve_authenticated_tenant_name},
    auth_keys::AuthenticatedClient,
    error::ApiError,
    state::AppState,
};

const ACTION_PAUSE: &str = "pause";
const ACTION_RESUME: &str = "resume";
const ACTION_UNPAUSE: &str = "unpause";
const ACTION_CONTINUE: &str = "continue";
const ACTION_CANCEL: &str = "cancel";
const ACTION_ABORT: &str = "abort";
const ACTION_STOP: &str = "stop";

const STREAM_STATUS_CANCELLED: &str = "cancelled";
const STREAM_STATUS_COMPLETED: &str = "completed";
const STREAM_STATUS_PAUSED: &str = "paused";
const STREAM_STATUS_STREAMING: &str = "streaming";
const DEFAULT_STREAM_MODEL: &str = "default";
const MAX_CONTROLLED_STREAMS: usize = 1024;
const PAUSE_GRACE_POLL_INTERVAL: Duration = Duration::from_millis(50);

type ScopedAliasKey = (Option<u64>, Option<String>, String);

/// Control operation for `POST /v1/chat/completions/control` (`L137.F.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamControlAction {
    /// Pause token/SSE chunk emission without dropping the stream.
    Pause,
    /// Resume a paused stream.
    Resume,
    /// Cancel and terminate an active stream immediately.
    Cancel,
}

impl StreamControlAction {
    /// Parse a control action string (`"pause"`, `"resume"`, `"cancel"`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            ACTION_PAUSE => Some(Self::Pause),
            ACTION_RESUME | ACTION_UNPAUSE | ACTION_CONTINUE => Some(Self::Resume),
            ACTION_CANCEL | ACTION_ABORT | ACTION_STOP => Some(Self::Cancel),
            _ => None,
        }
    }

    /// Wire representation (`"pause"`, `"resume"`, `"cancel"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pause => ACTION_PAUSE,
            Self::Resume => ACTION_RESUME,
            Self::Cancel => ACTION_CANCEL,
        }
    }
}

/// Snapshot of an active or recently controlled stream (`GET /v1/streams/lookup`, `L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamLookupEntry {
    /// Request identifier (`request_id`).
    pub request_id: String,
    /// Completion stream identifier (`completion_id`).
    pub completion_id: String,
    /// Target model name.
    pub model: String,
    /// Lifecycle status (`"streaming"`, `"paused"`, `"cancelled"`, `"completed"`).
    pub status: String,
    /// Whether the stream is currently paused.
    pub paused: bool,
    /// Whether the stream was cancelled.
    pub cancelled: bool,
    /// Whether the stream has completed normally.
    pub completed: bool,
    /// Number of generated tokens / emitted chunks observed.
    pub generated_tokens: usize,
    /// Optional `Last-Event-ID` cursor (`"<completion_id>:<seq>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_event_id: Option<String>,
}

/// Query parameters for `GET /v1/streams/lookup` (`L137.F.2`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamLookupQuery {
    /// Optional `request_id` (or `completion_id` / `id` / `stream_id`) to look up.
    #[serde(default, alias = "completion_id", alias = "id", alias = "stream_id")]
    pub request_id: Option<String>,
}

/// Response payload for `GET /v1/streams/lookup` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamLookupResponse {
    /// Whether the requested stream (or at least one stream when unqueried) was found.
    pub found: bool,
    /// Primary matched stream entry when `request_id` was specified (or latest stream).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<StreamLookupEntry>,
    /// All matching or active streams.
    pub streams: Vec<StreamLookupEntry>,
    /// Count of active non-cancelled, non-completed streams.
    pub active_count: usize,
}

/// Request payload for `POST /v1/chat/completions/control` (`L137.F.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StreamControlRequest {
    /// Target stream `request_id` (or `completion_id` / `id`).
    #[serde(default, alias = "completion_id", alias = "id", alias = "stream_id")]
    pub request_id: String,
    /// Control action (`"pause"`, `"resume"`, or `"cancel"`).
    pub action: String,
}

/// Response payload for `POST /v1/chat/completions/control` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamControlResponse {
    /// Target `request_id`.
    pub request_id: String,
    /// Canonical `completion_id`.
    pub completion_id: String,
    /// Executed control action (`"pause"`, `"resume"`, `"cancel"`).
    pub action: String,
    /// Resulting stream status (`"paused"`, `"streaming"`, `"cancelled"`).
    pub status: String,
    /// Whether the stream is now paused.
    pub paused: bool,
    /// Whether the stream is now cancelled.
    pub cancelled: bool,
    /// Always `true` when the transition was applied.
    pub applied: bool,
    /// Tokens/chunks emitted prior to this control action.
    pub tokens_generated: usize,
}

#[derive(Debug)]
struct ControlledStreamHandle {
    request_id: String,
    completion_id: String,
    model: String,
    owner_state_id: Option<u64>,
    owner_tenant: Option<String>,
    paused: AtomicBool,
    cancelled: AtomicBool,
    completed: AtomicBool,
    generated_tokens: AtomicU64,
    notify: Arc<Notify>,
}

impl ControlledStreamHandle {
    fn new(
        request_id: String,
        completion_id: String,
        model: String,
        owner_state_id: Option<u64>,
        owner_tenant: Option<String>,
    ) -> Self {
        Self {
            request_id,
            completion_id,
            model,
            owner_state_id,
            owner_tenant,
            paused: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            completed: AtomicBool::new(false),
            generated_tokens: AtomicU64::new(0),
            notify: Arc::new(Notify::new()),
        }
    }

    fn matches_scope(&self, caller_state_id: Option<u64>, caller_tenant: Option<&str>) -> bool {
        let state_ok = match (self.owner_state_id, caller_state_id) {
            (Some(owner_sid), Some(caller_sid)) => owner_sid == caller_sid,
            _ => true,
        };
        state_ok && self.owner_tenant.as_deref() == caller_tenant
    }

    fn to_lookup_entry(&self) -> StreamLookupEntry {
        let cancelled = self.cancelled.load(Ordering::Acquire);
        let completed = !cancelled && self.completed.load(Ordering::Acquire);
        let paused = !cancelled && !completed && self.paused.load(Ordering::Acquire);
        let status = if cancelled {
            STREAM_STATUS_CANCELLED
        } else if completed {
            STREAM_STATUS_COMPLETED
        } else if paused {
            STREAM_STATUS_PAUSED
        } else {
            STREAM_STATUS_STREAMING
        };
        let toks = match usize::try_from(self.generated_tokens.load(Ordering::Acquire)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => usize::MAX,
        };
        let last_event_id = (toks > 0).then(|| format!("{}:{toks}", self.completion_id));
        StreamLookupEntry {
            request_id: self.request_id.clone(),
            completion_id: self.completion_id.clone(),
            model: self.model.clone(),
            status: status.to_owned(),
            paused,
            cancelled,
            completed,
            generated_tokens: toks,
            last_event_id,
        }
    }
}

#[derive(Debug, Default)]
struct StreamControlRegistry {
    by_completion: HashMap<String, Arc<ControlledStreamHandle>>,
    by_scoped_alias: HashMap<ScopedAliasKey, Arc<ControlledStreamHandle>>,
}

impl StreamControlRegistry {
    fn evict_completed_if_needed(&mut self) {
        if self.by_completion.len() < MAX_CONTROLLED_STREAMS {
            return;
        }
        let finished_ids: HashSet<String> = self
            .by_completion
            .values()
            .filter(|h| h.completed.load(Ordering::Acquire) || h.cancelled.load(Ordering::Acquire))
            .map(|h| h.completion_id.clone())
            .collect();
        if finished_ids.is_empty() {
            return;
        }
        self.by_completion
            .retain(|_k, h| !finished_ids.contains(&h.completion_id));
        self.by_scoped_alias
            .retain(|_alias, h| !finished_ids.contains(&h.completion_id));
    }

    fn register(
        &mut self,
        comp_trimmed: &str,
        req_id: &str,
        model: &str,
        owner_state_id: Option<u64>,
        owner_tenant: Option<&str>,
    ) {
        self.evict_completed_if_needed();
        let tenant_owned = owner_tenant.map(str::to_owned);
        let req_key = (owner_state_id, tenant_owned.clone(), req_id.to_owned());
        let comp_key = (
            owner_state_id,
            tenant_owned.clone(),
            comp_trimmed.to_owned(),
        );
        let existing = self
            .by_scoped_alias
            .get(&req_key)
            .or_else(|| self.by_scoped_alias.get(&comp_key))
            .or_else(|| {
                self.by_completion
                    .get(comp_trimmed)
                    .filter(|h| h.matches_scope(owner_state_id, owner_tenant))
            });
        let handle = Arc::new(ControlledStreamHandle::new(
            req_id.to_owned(),
            comp_trimmed.to_owned(),
            model.to_owned(),
            owner_state_id,
            tenant_owned,
        ));
        if let Some(prev) = existing {
            handle
                .paused
                .store(prev.paused.load(Ordering::Acquire), Ordering::Release);
            handle
                .cancelled
                .store(prev.cancelled.load(Ordering::Acquire), Ordering::Release);
        }
        self.by_completion
            .insert(comp_trimmed.to_owned(), Arc::clone(&handle));
        self.by_scoped_alias.insert(comp_key, Arc::clone(&handle));
        if req_id != comp_trimmed {
            self.by_scoped_alias.insert(req_key, handle);
        }
    }

    fn find_scoped(
        &self,
        trimmed: &str,
        caller_state_id: Option<u64>,
        caller_tenant: Option<&str>,
    ) -> Option<Arc<ControlledStreamHandle>> {
        let tenant_owned = caller_tenant.map(str::to_owned);
        let exact_key = (caller_state_id, tenant_owned.clone(), trimmed.to_owned());
        if let Some(handle) = self.by_scoped_alias.get(&exact_key) {
            return Some(Arc::clone(handle));
        }
        if caller_state_id.is_some() {
            let unscoped_state_key = (None, tenant_owned, trimmed.to_owned());
            if let Some(handle) = self.by_scoped_alias.get(&unscoped_state_key) {
                return Some(Arc::clone(handle));
            }
        }
        self.by_completion
            .get(trimmed)
            .filter(|h| h.matches_scope(caller_state_id, caller_tenant))
            .cloned()
    }
}

fn stream_control_registry() -> &'static RwLock<StreamControlRegistry> {
    static REGISTRY: OnceLock<RwLock<StreamControlRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(StreamControlRegistry::default()))
}

fn read_registry() -> std::sync::RwLockReadGuard<'static, StreamControlRegistry> {
    match stream_control_registry().read() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("StreamControlRegistry read lock poisoned; recovering");
            poisoned.into_inner()
        }
    }
}

fn write_registry() -> std::sync::RwLockWriteGuard<'static, StreamControlRegistry> {
    match stream_control_registry().write() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("StreamControlRegistry write lock poisoned; recovering");
            poisoned.into_inner()
        }
    }
}

/// Record a streaming completion scoped to `(owner_state_id, owner_tenant)` so `GET /v1/streams/lookup`
/// and `POST /v1/chat/completions/control` enforce strict tenant and server isolation.
pub fn record_active_stream_started_scoped(
    completion_id: &str,
    request_id_alias: Option<&str>,
    model: &str,
    owner_state_id: Option<u64>,
    owner_tenant: Option<&str>,
) {
    let comp_trimmed = completion_id.trim();
    if comp_trimmed.is_empty() {
        return;
    }
    let req_id = request_id_alias
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(comp_trimmed);
    write_registry().register(comp_trimmed, req_id, model, owner_state_id, owner_tenant);
}

/// Record that an unscoped streaming completion has started (`L137.F.2`).
pub fn record_active_stream_started(
    completion_id: &str,
    request_id_alias: Option<&str>,
    model: &str,
) {
    record_active_stream_started_scoped(completion_id, request_id_alias, model, None, None);
}

/// Update the generated token count for an active controlled stream.
pub fn record_active_stream_tokens(completion_id: &str, tokens: usize) {
    if let Some(handle) = find_handle_by_completion(completion_id) {
        let count_u64 = match u64::try_from(tokens) {
            Ok(n) => n,
            Err(err) => {
                tracing::warn!(error = %err, tokens, "Token count overflowed u64");
                u64::MAX
            }
        };
        handle.generated_tokens.store(count_u64, Ordering::Release);
    }
}

/// Bind a tenant- and server-scoped alias (such as `x-flm-session`) to an active stream's `completion_id`.
pub fn register_stream_alias_scoped(
    completion_id: &str,
    alias: &str,
    owner_state_id: Option<u64>,
    owner_tenant: Option<&str>,
) {
    let comp_trimmed = completion_id.trim();
    let alias_trimmed = alias.trim();
    if comp_trimmed.is_empty() || alias_trimmed.is_empty() || comp_trimmed == alias_trimmed {
        return;
    }
    let mut guard = write_registry();
    if let Some(handle) = guard
        .by_completion
        .get(comp_trimmed)
        .filter(|h| h.matches_scope(owner_state_id, owner_tenant))
        .cloned()
    {
        let key = (
            handle.owner_state_id,
            handle.owner_tenant.clone(),
            alias_trimmed.to_owned(),
        );
        guard.by_scoped_alias.insert(key, handle);
    }
}

/// Bind an additional unscoped lookup alias to an active stream's `completion_id`.
pub fn register_stream_alias(completion_id: &str, alias: &str) {
    register_stream_alias_scoped(completion_id, alias, None, None);
}

/// Explicitly register a controllable stream by `request_id` (`L137.F.2`).
#[must_use]
pub fn register_controllable_stream(request_id: &str, model: &str) -> StreamLookupEntry {
    record_active_stream_started(request_id, Some(request_id), model);
    lookup_stream_entry(request_id).unwrap_or_else(|| StreamLookupEntry {
        request_id: request_id.to_owned(),
        completion_id: request_id.to_owned(),
        model: model.to_owned(),
        status: STREAM_STATUS_STREAMING.to_owned(),
        paused: false,
        cancelled: false,
        completed: false,
        generated_tokens: 0,
        last_event_id: None,
    })
}

/// Mark an active stream as completed in `StreamControlRegistry` (`L137.F.2`).
pub fn mark_active_stream_completed(completion_id: &str) {
    if let Some(handle) = find_handle_by_completion(completion_id) {
        if !handle.cancelled.load(Ordering::Acquire) {
            handle.completed.store(true, Ordering::Release);
        }
        handle.paused.store(false, Ordering::Release);
        handle.notify.notify_waiters();
    }
}

fn find_handle_by_completion(completion_id: &str) -> Option<Arc<ControlledStreamHandle>> {
    let trimmed = completion_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    read_registry().by_completion.get(trimmed).cloned()
}

fn resolve_or_adopt_scoped_handle(
    trimmed: &str,
    caller_state_id: Option<u64>,
    caller_tenant: Option<&str>,
) -> Option<Arc<ControlledStreamHandle>> {
    if trimmed.is_empty() {
        return None;
    }
    let existing_handle = read_registry().find_scoped(trimmed, caller_state_id, caller_tenant);
    if let Some(handle) = existing_handle {
        return Some(handle);
    }
    let slot = StreamReplayHub::global().get_slot(trimmed)?;
    if !slot.matches_scope(caller_state_id, caller_tenant) || slot.is_cancelled() {
        return None;
    }
    record_active_stream_started_scoped(
        trimmed,
        Some(trimmed),
        DEFAULT_STREAM_MODEL,
        caller_state_id,
        caller_tenant,
    );
    read_registry().find_scoped(trimmed, caller_state_id, caller_tenant)
}

/// Look up a stream's lifecycle state strictly scoped to `(state_id, caller_tenant)`.
#[must_use]
pub fn lookup_stream_entry_scoped(
    id: &str,
    state_id: u64,
    caller_tenant: Option<&str>,
) -> Option<StreamLookupEntry> {
    resolve_or_adopt_scoped_handle(id.trim(), Some(state_id), caller_tenant)
        .map(|h| h.to_lookup_entry())
}

/// Look up an unscoped stream's current lifecycle state by `request_id` or `completion_id` (`L137.F.2`).
#[must_use]
pub fn lookup_stream_entry(id: &str) -> Option<StreamLookupEntry> {
    resolve_or_adopt_scoped_handle(id.trim(), None, None).map(|h| h.to_lookup_entry())
}

fn apply_action_to_handle(
    handle: &ControlledStreamHandle,
    action: StreamControlAction,
    caller_state_id: Option<u64>,
    caller_tenant: Option<&str>,
) -> StreamControlResponse {
    let mut replay_cancelled_tokens = None;
    match action {
        StreamControlAction::Pause => {
            if !handle.cancelled.load(Ordering::Acquire)
                && !handle.completed.load(Ordering::Acquire)
            {
                handle.paused.store(true, Ordering::Release);
            }
        }
        StreamControlAction::Resume => {
            handle.paused.store(false, Ordering::Release);
            handle.notify.notify_waiters();
        }
        StreamControlAction::Cancel => {
            handle.paused.store(false, Ordering::Release);
            handle.cancelled.store(true, Ordering::Release);
            handle.notify.notify_waiters();
            if let Some(slot) = StreamReplayHub::global().get_slot(&handle.completion_id)
                && slot.matches_scope(caller_state_id, caller_tenant)
            {
                replay_cancelled_tokens = Some(slot.cancel());
            }
            if handle.request_id != handle.completion_id
                && replay_cancelled_tokens.is_none()
                && let Some(slot) = StreamReplayHub::global().get_slot(&handle.request_id)
                && slot.matches_scope(caller_state_id, caller_tenant)
            {
                replay_cancelled_tokens = Some(slot.cancel());
            }
        }
    }

    let snap = handle.to_lookup_entry();
    let tokens_generated = replay_cancelled_tokens.unwrap_or(snap.generated_tokens);
    StreamControlResponse {
        request_id: snap.request_id,
        completion_id: snap.completion_id,
        action: action.as_str().to_owned(),
        status: snap.status,
        paused: snap.paused,
        cancelled: snap.cancelled,
        applied: true,
        tokens_generated,
    }
}

/// Apply a [`StreamControlAction`] strictly scoped to `(state_id, caller_tenant)`.
#[must_use]
pub fn apply_stream_control_action_scoped(
    request_id: &str,
    action: StreamControlAction,
    state_id: u64,
    caller_tenant: Option<&str>,
) -> Option<StreamControlResponse> {
    let handle = resolve_or_adopt_scoped_handle(request_id.trim(), Some(state_id), caller_tenant)?;
    Some(apply_action_to_handle(
        &handle,
        action,
        Some(state_id),
        caller_tenant,
    ))
}

/// Apply a [`StreamControlAction`] (`Pause`, `Resume`, `Cancel`) to an unscoped `request_id` (`L137.F.2`).
#[must_use]
pub fn apply_stream_control_action(
    request_id: &str,
    action: StreamControlAction,
) -> Option<StreamControlResponse> {
    let handle = resolve_or_adopt_scoped_handle(request_id.trim(), None, None)?;
    Some(apply_action_to_handle(&handle, action, None, None))
}

async fn wait_while_stream_paused(completion_id: &str) -> bool {
    let Some(handle) = find_handle_by_completion(completion_id) else {
        return true;
    };
    loop {
        if handle.cancelled.load(Ordering::Acquire) {
            return false;
        }
        if !handle.paused.load(Ordering::Acquire) {
            return true;
        }
        let notified = handle.notify.notified();
        if !handle.paused.load(Ordering::Acquire) || handle.cancelled.load(Ordering::Acquire) {
            continue;
        }
        notified.await;
    }
}

/// Wait while a controlled stream is paused, racing against `request_deadline` and periodic
/// `should_abort` checks (covering explicit cancellation and `reconnect_grace_period` expiry).
pub async fn wait_if_stream_paused_or_cancelled_bounded(
    completion_id: &str,
    request_deadline: tokio::time::Instant,
    mut should_abort: impl FnMut() -> bool,
) -> bool {
    let Some(handle) = find_handle_by_completion(completion_id) else {
        return !should_abort();
    };
    if handle.cancelled.load(Ordering::Acquire) || should_abort() {
        return false;
    }
    if !handle.paused.load(Ordering::Acquire) {
        return true;
    }

    let timeout_fut = tokio::time::sleep_until(request_deadline);
    tokio::pin!(timeout_fut);
    let mut grace_tick = tokio::time::interval(PAUSE_GRACE_POLL_INTERVAL);
    grace_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        if handle.cancelled.load(Ordering::Acquire) || should_abort() {
            handle.paused.store(false, Ordering::Release);
            handle.cancelled.store(true, Ordering::Release);
            handle.notify.notify_waiters();
            return false;
        }
        if !handle.paused.load(Ordering::Acquire) {
            return true;
        }
        let notified = handle.notify.notified();
        if handle.cancelled.load(Ordering::Acquire) || should_abort() {
            handle.paused.store(false, Ordering::Release);
            handle.cancelled.store(true, Ordering::Release);
            handle.notify.notify_waiters();
            return false;
        }
        if !handle.paused.load(Ordering::Acquire) {
            return true;
        }
        tokio::select! {
            biased;
            () = &mut timeout_fut => {
                tracing::warn!(
                    completion_id = %handle.completion_id,
                    "Paused stream exceeded request timeout; cancelling stream to release resources"
                );
                handle.paused.store(false, Ordering::Release);
                handle.cancelled.store(true, Ordering::Release);
                handle.notify.notify_waiters();
                return false;
            }
            () = notified => {}
            _ = grace_tick.tick() => {
                if handle.cancelled.load(Ordering::Acquire) || should_abort() {
                    tracing::debug!(
                        completion_id = %handle.completion_id,
                        "Paused stream aborted after disconnect grace expiry or cancel"
                    );
                    handle.paused.store(false, Ordering::Release);
                    handle.cancelled.store(true, Ordering::Release);
                    handle.notify.notify_waiters();
                    return false;
                }
            }
        }
    }
}

/// Wait while a controlled stream is paused, returning `false` if the stream has been cancelled
/// or `true` if emission should proceed (`L137.F.2`).
pub async fn wait_if_stream_paused_or_cancelled(request_id: &str) -> bool {
    wait_while_stream_paused(request_id).await
}

/// Wrap an outgoing streaming SSE [`Response`] so `POST /v1/chat/completions/control` (`pause`,
/// `resume`, `cancel`) gates HTTP chunk emission in real time (`L137.F.2`).
#[must_use]
pub fn wrap_controlled_sse_response(completion_id: String, response: Response) -> Response {
    let (parts, body) = response.into_parts();
    let data_stream = body.into_data_stream();
    let gated = stream::unfold(
        (data_stream, completion_id),
        |(mut inner, comp_id)| async move {
            if !wait_while_stream_paused(&comp_id).await {
                return None;
            }
            let next_chunk = inner.next().await?;
            if !wait_while_stream_paused(&comp_id).await {
                return None;
            }
            match next_chunk {
                Ok(bytes) => Some((Ok::<Bytes, std::io::Error>(bytes), (inner, comp_id))),
                Err(err) => {
                    tracing::debug!(completion_id = %comp_id, error = %err, "SSE body stream error");
                    None
                }
            }
        },
    );
    Response::from_parts(parts, Body::from_stream(gated))
}

/// Handle `GET /v1/streams/lookup` scoped to `(state.state_id(), caller_tenant)` (`docs/design/llama_cpp_parity.md` §6.1, `L137.F.2`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] on an empty `request_id`, or [`ApiError::NotFound`] if the
/// queried stream does not exist or is not owned by the caller's tenant on this server instance.
pub async fn handle_streams_lookup(
    State(state): State<Arc<AppState>>,
    client_ext: Option<Extension<AuthenticatedClient>>,
    Query(query): Query<StreamLookupQuery>,
) -> Result<Json<StreamLookupResponse>, ApiError> {
    let state_id = state.state_id();
    let caller_tenant = resolve_authenticated_tenant_name(&state, client_ext.as_ref());
    let caller_tenant_ref = caller_tenant.as_deref();

    if let Some(latest_id) = StreamReplayHub::global().latest_completion_id_scoped(
        Some(state_id),
        caller_tenant_ref,
        None,
    ) && read_registry()
        .find_scoped(&latest_id, Some(state_id), caller_tenant_ref)
        .is_none()
    {
        record_active_stream_started_scoped(
            &latest_id,
            Some(&latest_id),
            DEFAULT_STREAM_MODEL,
            Some(state_id),
            caller_tenant_ref,
        );
    }

    if let Some(ref req_id) = query.request_id {
        let trimmed = req_id.trim();
        if trimmed.is_empty() {
            return Err(ApiError::bad_request(
                "Query parameter 'request_id' must not be empty",
            ));
        }
        let Some(entry) = lookup_stream_entry_scoped(trimmed, state_id, caller_tenant_ref) else {
            return Err(ApiError::not_found(format!(
                "Stream '{trimmed}' not found in StreamControlRegistry or StreamReplayHub"
            )));
        };
        let is_active = !entry.cancelled && !entry.completed;
        return Ok(Json(StreamLookupResponse {
            found: true,
            stream: Some(entry.clone()),
            streams: vec![entry],
            active_count: usize::from(is_active),
        }));
    }

    let guard = read_registry();
    let mut seen_completions = HashSet::new();
    let mut streams = Vec::new();
    for handle in guard.by_completion.values() {
        if handle.matches_scope(Some(state_id), caller_tenant_ref)
            && seen_completions.insert(handle.completion_id.clone())
        {
            streams.push(handle.to_lookup_entry());
        }
    }
    drop(guard);
    let active_count = streams
        .iter()
        .filter(|s| !s.cancelled && !s.completed)
        .count();
    let first = streams.first().cloned();
    Ok(Json(StreamLookupResponse {
        found: !streams.is_empty(),
        stream: first,
        streams,
        active_count,
    }))
}

/// Handle `POST /v1/chat/completions/control` (`pause` / `resume` / `cancel` by `request_id`)
/// scoped strictly to `(state.state_id(), caller_tenant)` (`L137.F.2`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] on missing `request_id` or unknown `action`, or
/// [`ApiError::NotFound`] if the stream does not exist or belongs to another tenant/server.
pub async fn handle_chat_completions_control(
    State(state): State<Arc<AppState>>,
    client_ext: Option<Extension<AuthenticatedClient>>,
    Json(req): Json<StreamControlRequest>,
) -> Result<Json<StreamControlResponse>, ApiError> {
    let trimmed_id = req.request_id.trim();
    if trimmed_id.is_empty() {
        return Err(ApiError::bad_request(
            "Field 'request_id' must not be empty for POST /v1/chat/completions/control",
        ));
    }
    let Some(action) = StreamControlAction::parse_str(&req.action) else {
        return Err(ApiError::bad_request(format!(
            "Unsupported stream control action '{}'; expected 'pause', 'resume', or 'cancel'",
            req.action
        )));
    };

    let state_id = state.state_id();
    let caller_tenant = resolve_authenticated_tenant_name(&state, client_ext.as_ref());
    let Some(resp) =
        apply_stream_control_action_scoped(trimmed_id, action, state_id, caller_tenant.as_deref())
    else {
        return Err(ApiError::not_found(format!(
            "Active stream '{trimmed_id}' not found"
        )));
    };
    Ok(Json(resp))
}

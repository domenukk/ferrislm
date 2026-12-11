//! Server-side SSE stream replay hub and cursor-driven slow-reader streaming (`L104.C.1`, `L174.D.1`).
//!
//! Retains active and recently completed SSE streams in a per-stream ring buffer (`512` chunks / `64 KiB`
//! post-delivery window, expanding dynamically up to `8,192` chunks / `4 MiB` per slot within a global
//! `128 MiB` hub ceiling) across a `90s` mobile reconnect grace window.

#![forbid(unsafe_code)]

mod handlers;
mod slot;
mod subscriber;

use std::{
    collections::HashMap,
    convert::Infallible,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::response::{
    IntoResponse, Response,
    sse::{Event, KeepAlive, Sse},
};
use futures::stream;
pub use handlers::{
    handle_delete_chat_completion, has_resume_headers, resolve_authenticated_tenant_name,
    try_resume_from_headers, try_resume_from_headers_checked, try_resume_from_headers_scoped,
};
pub use slot::ReplayStreamSlot;
use slot::{ReplaySlotInit, ReplaySlotScope, ReplaySubscriberCursor};
pub use subscriber::{ReplayCursorSubscriber, ReplayGapNotice, ReplaySubscriberItem};
use tokio::sync::mpsc;

use crate::{names, state::AppState};

/// Maximum number of SSE events retained per stream after delivery in [`StreamReplayHub`] (`L104.C.1`).
pub const REPLAY_RING_MAX_CHUNKS: usize = 512;

/// Maximum post-delivery byte capacity of the SSE replay ring per stream (`64 KiB`, `L104.C.1`).
pub const REPLAY_RING_MAX_BYTES: usize = 64 * 1024;

/// Maximum unread SSE chunks buffered in RAM for an actively attached slow/3G subscriber before backpressure (`P1-3`).
pub const LIVE_SUBSCRIBER_MAX_CHUNKS: usize = 8_192;

/// Maximum unread SSE bytes (`4 MiB`) buffered in RAM per actively attached slow/3G subscriber before backpressure (`P1-3`).
pub const LIVE_SUBSCRIBER_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Hard global RAM cap (`128 MiB`) across all retained and active slots in [`StreamReplayHub`] (`P1-3`).
pub const MAX_TOTAL_REPLAY_HUB_BYTES: usize = 128 * 1024 * 1024;

/// Default grace period (`90s`) to keep generating into [`StreamReplayHub`] after a mobile socket drop (`L104.C.1`).
pub const DEFAULT_RECONNECT_GRACE_PERIOD: Duration = Duration::from_secs(90);

/// Default stale-subscriber drain timeout (`45s`) before aborting a saturated non-reading stream (`P0-1`).
pub const DEFAULT_STALE_SUBSCRIBER_DRAIN_TIMEOUT: Duration = Duration::from_secs(45);

/// Standard SSE `Last-Event-ID` header name.
pub const HEADER_LAST_EVENT_ID: &str = "last-event-id";

/// Response header carrying the completion identifier for stream control (`DELETE` / `Last-Event-ID`).
pub const HEADER_COMPLETION_ID: &str = "x-flm-completion-id";

/// Alias response/request header carrying the stream identifier (`x-flm-stream-id`).
pub const HEADER_STREAM_ID: &str = "x-flm-stream-id";

/// Request header carrying an explicit completion stream identifier to resume (`x-flm-resume-completion-id`).
pub const HEADER_RESUME_COMPLETION_ID: &str = "x-flm-resume-completion-id";

pub(super) const INITIAL_REPLAY_RING_CAPACITY: usize = 64;
const EVENT_ID_SEPARATOR: char = ':';
const MAX_DECIMAL_U64_CHARS: usize = 20;
pub(super) const EVENT_FLM_REPLAY_GAP: &str = "flm.replay_gap";

/// Format an SSE `id:` string (`"<completion_id>:<seq>"`) directly without `std::fmt` machinery (`L176.C.1`).
#[must_use]
pub fn format_replay_event_id(completion_id: &str, seq: u64) -> String {
    let mut out = String::with_capacity(completion_id.len() + 1 + MAX_DECIMAL_U64_CHARS);
    out.push_str(completion_id);
    out.push(EVENT_ID_SEPARATOR);
    crate::api::sse_buffer_pool::write_u64_decimal(&mut out, seq);
    out
}

/// A single stamped SSE frame retained in a stream's bounded replay ring.
#[derive(Debug, Clone)]
pub struct BufferedSseEvent {
    /// 1-indexed sequence number within the stream (`1, 2, ...`).
    pub seq: u64,
    /// Full SSE `id:` field (`"<completion_id>:<seq>"`).
    pub event_id: Arc<str>,
    /// Optional SSE `event:` type name.
    pub event_name: Option<Arc<str>>,
    /// Serialized SSE `data:` payload.
    pub data: Arc<str>,
    /// Approximate UTF-8 byte footprint of this frame.
    pub byte_len: usize,
}

impl BufferedSseEvent {
    /// Convert this buffered frame into an Axum SSE [`Event`] with its `id:` stamp preserved
    /// without cloning heap `String` payloads (`L177.B.1`).
    pub fn to_axum_event(&self) -> Event {
        let mut ev = Event::default().id(&*self.event_id).data(&*self.data);
        if let Some(ref name) = self.event_name {
            ev = ev.event(&**name);
        }
        ev
    }
}

/// Bounded SSE replay hub managing active and grace-period streams (`L104.C.1`, `L174.D.1`).
#[derive(Debug, Clone)]
pub struct StreamReplayHub {
    streams: Arc<Mutex<HashMap<String, Arc<ReplayStreamSlot>>>>,
    reconnect_grace_period_ms: Arc<AtomicU64>,
    total_hub_bytes: Arc<AtomicUsize>,
}

impl Default for StreamReplayHub {
    fn default() -> Self {
        Self::new(DEFAULT_RECONNECT_GRACE_PERIOD)
    }
}

static GLOBAL_REPLAY_HUB: OnceLock<StreamReplayHub> = OnceLock::new();

/// Guard held by an attached HTTP SSE response stream.
pub struct ReplaySubscriberGuard {
    hub: StreamReplayHub,
    completion_id: String,
    state: Arc<AppState>,
    tracked_active: Arc<AtomicBool>,
}

impl std::fmt::Debug for ReplaySubscriberGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplaySubscriberGuard")
            .field("completion_id", &self.completion_id)
            .field(
                "tracked_active",
                &self.tracked_active.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl ReplaySubscriberGuard {
    /// Construct a new subscriber guard for an attached SSE connection.
    #[must_use]
    pub const fn new(
        hub: StreamReplayHub,
        completion_id: String,
        state: Arc<AppState>,
        tracked_active: Arc<AtomicBool>,
    ) -> Self {
        Self {
            hub,
            completion_id,
            state,
            tracked_active,
        }
    }
}

impl Drop for ReplaySubscriberGuard {
    fn drop(&mut self) {
        self.hub.mark_client_disconnected(&self.completion_id);
        tracing::trace!(
            completion_id = %self.completion_id,
            tracked_active = self.tracked_active.load(Ordering::Relaxed),
            state_strong_count = Arc::strong_count(&self.state),
            "replay subscriber guard dropped"
        );
    }
}

/// Reason an SSE stream replay attachment could not be satisfied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayAttachError {
    /// Stream belongs to a different `x-flm-session` within the caller's tenant (`400 Bad Request`).
    SessionMismatch,
    /// Stream expired, never existed, was cancelled, or belongs to another tenant (`410 Gone`).
    NotFoundOrExpired,
}

impl StreamReplayHub {
    /// Create a new [`StreamReplayHub`] with the specified reconnect grace window.
    #[must_use]
    pub fn new(reconnect_grace_period: Duration) -> Self {
        let millis = match u64::try_from(reconnect_grace_period.as_millis()) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "reconnect_grace_period_ms exceeded u64::MAX; clamping to u64::MAX"
                );
                u64::MAX
            }
        };
        Self {
            streams: Arc::new(Mutex::new(HashMap::new())),
            reconnect_grace_period_ms: Arc::new(AtomicU64::new(millis)),
            total_hub_bytes: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Return the total SSE frame bytes currently buffered across all slots in this hub (`P1-3`).
    #[must_use]
    pub fn total_buffered_bytes(&self) -> usize {
        self.total_hub_bytes.load(Ordering::Acquire)
    }

    /// Access current reconnect grace period.
    #[must_use]
    pub fn reconnect_grace_period(&self) -> Duration {
        Duration::from_millis(self.reconnect_grace_period_ms.load(Ordering::Acquire))
    }

    /// Set a new reconnect grace period (e.g. `Duration::ZERO` to immediately cancel on disconnect).
    pub fn set_reconnect_grace_period(&self, period: Duration) {
        let millis = match u64::try_from(period.as_millis()) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "reconnect_grace_period_ms exceeded u64::MAX; clamping to u64::MAX"
                );
                u64::MAX
            }
        };
        self.reconnect_grace_period_ms
            .store(millis, Ordering::Release);
    }

    /// Clear all active streams, notify waiters, and reset replay state.
    pub fn clear(&self) {
        let drained: Vec<Arc<ReplayStreamSlot>> = {
            let mut guard = match self.streams.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.drain().map(|(_k, v)| v).collect()
        };
        for slot in drained {
            slot.release_retained_bytes();
            Self::notify_evicted_slot(&slot);
        }
    }

    /// Access the process-wide [`StreamReplayHub`].
    #[must_use]
    pub fn global() -> &'static Self {
        GLOBAL_REPLAY_HUB.get_or_init(Self::default)
    }

    /// Return the number of completion streams currently retained in the replay hub.
    #[must_use]
    pub fn active_stream_count(&self) -> usize {
        let guard = match self.streams.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.len()
    }

    /// Parse a `Last-Event-ID` header value of the form `"<completion_id>:<last_seq>"`.
    #[must_use]
    pub fn parse_last_event_id(raw: &str) -> Option<(String, u64)> {
        let trimmed = raw.trim();
        let (comp_id, seq_str) = trimmed.rsplit_once(':')?;
        if comp_id.is_empty() {
            return None;
        }
        let seq = match seq_str.trim().parse::<u64>() {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "failed to parse Last-Event-ID sequence number");
                return None;
            }
        };
        Some((comp_id.to_owned(), seq))
    }

    pub(crate) fn get_slot(&self, completion_id: &str) -> Option<Arc<ReplayStreamSlot>> {
        let guard = match self.streams.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "replay_hub streams mutex poisoned; recovering");
                poisoned.into_inner()
            }
        };
        guard.get(completion_id).cloned()
    }

    fn notify_evicted_slot(removed: &ReplayStreamSlot) {
        if !removed.is_completed() {
            removed.explicitly_cancelled.store(true, Ordering::Release);
            removed.cancel_token.store(true, Ordering::Release);
        }
        removed.drain_notify.notify_waiters();
        removed.event_notify.notify_waiters();
    }

    fn prune_expired_locked(
        &self,
        guard: &mut HashMap<String, Arc<ReplayStreamSlot>>,
        now: Instant,
    ) {
        const MAX_RETAINED_REPLAY_STREAMS: usize = 256;
        let grace = self.reconnect_grace_period();
        let expired_keys: Vec<String> = guard
            .iter()
            .filter(|&(_k, slot)| slot.is_expired(now, grace))
            .map(|(k, _slot)| k.clone())
            .collect();
        for key in expired_keys {
            if let Some(removed) = guard.remove(&key) {
                removed.release_retained_bytes();
                Self::notify_evicted_slot(&removed);
            }
        }
        while !guard.is_empty()
            && (guard.len() >= MAX_RETAINED_REPLAY_STREAMS
                || self.total_hub_bytes.load(Ordering::Acquire) > MAX_TOTAL_REPLAY_HUB_BYTES)
        {
            let victim_key = guard
                .iter()
                .filter(|(_, s)| s.is_completed() || s.disconnected.load(Ordering::Acquire))
                .min_by_key(|(_, s)| s.created_at)
                .or_else(|| guard.iter().min_by_key(|(_, s)| s.created_at))
                .map(|(k, _)| k.clone());
            if let Some(key) = victim_key {
                if let Some(removed) = guard.remove(&key) {
                    removed.release_retained_bytes();
                    Self::notify_evicted_slot(&removed);
                }
            } else {
                break;
            }
        }
    }

    /// Register a newly started SSE chat completion stream.
    pub fn register_stream(
        &self,
        completion_id: &str,
        cancel_token: Arc<AtomicBool>,
        live_tx: mpsc::Sender<Result<Event, Infallible>>,
    ) {
        drop(self.register_stream_with_session(completion_id, None, cancel_token, live_tx));
    }

    /// Register a newly started SSE stream and return its per-stream [`ReplayStreamSlot`] handle (`L174.D.1`).
    #[must_use]
    pub fn register_stream_slot(
        &self,
        completion_id: &str,
        cancel_token: Arc<AtomicBool>,
        live_tx: mpsc::Sender<Result<Event, Infallible>>,
    ) -> Arc<ReplayStreamSlot> {
        self.register_stream_with_session(completion_id, None, cancel_token, live_tx)
    }

    /// Register a newly started SSE chat completion stream bound to an optional `session_id`
    /// and return its per-stream [`ReplayStreamSlot`] handle (`L174.D.1`).
    #[must_use]
    pub fn register_stream_with_session(
        &self,
        completion_id: &str,
        session_id: Option<&str>,
        cancel_token: Arc<AtomicBool>,
        live_tx: mpsc::Sender<Result<Event, Infallible>>,
    ) -> Arc<ReplayStreamSlot> {
        self.register_stream_scoped(completion_id, session_id, None, None, cancel_token, live_tx)
    }

    /// Register a newly started SSE chat completion stream bound to `(owner_state_id, owner_tenant)` (`SEC-19`).
    #[must_use]
    pub fn register_stream_scoped(
        &self,
        completion_id: &str,
        session_id: Option<&str>,
        owner_state_id: Option<u64>,
        owner_tenant: Option<&str>,
        cancel_token: Arc<AtomicBool>,
        live_tx: mpsc::Sender<Result<Event, Infallible>>,
    ) -> Arc<ReplayStreamSlot> {
        let now = Instant::now();
        let slot = Arc::new(ReplayStreamSlot::new(ReplaySlotInit {
            completion_id: Arc::from(completion_id),
            scope: ReplaySlotScope {
                session_id: session_id.map(str::to_owned),
                owner_state_id,
                owner_tenant: owner_tenant.map(str::to_owned),
            },
            created_at: now,
            cancel_token,
            live_tx: Some(live_tx),
            initial_cursor: None,
            reconnect_grace_period_ms: Arc::clone(&self.reconnect_grace_period_ms),
            hub_total_bytes: Arc::clone(&self.total_hub_bytes),
        }));
        {
            let mut guard = match self.streams.lock() {
                Ok(g) => g,
                Err(poisoned) => {
                    tracing::warn!(error = %poisoned, "replay_hub streams mutex poisoned; recovering");
                    poisoned.into_inner()
                }
            };
            self.prune_expired_locked(&mut guard, now);
            if let Some(replaced) = guard.insert(completion_id.to_owned(), Arc::clone(&slot)) {
                replaced.release_retained_bytes();
                Self::notify_evicted_slot(&replaced);
            }
        }
        slot
    }

    /// Register a newly started SSE chat completion stream with a cursor-driven [`ReplayCursorSubscriber`].
    #[must_use]
    pub fn register_cursor_stream_scoped(
        &self,
        completion_id: &str,
        session_id: Option<&str>,
        owner_state_id: Option<u64>,
        owner_tenant: Option<&str>,
        cancel_token: Arc<AtomicBool>,
    ) -> (Arc<ReplayStreamSlot>, ReplayCursorSubscriber) {
        let now = Instant::now();
        let cursor = Arc::new(ReplaySubscriberCursor {
            acked_seq: AtomicU64::new(0),
            detached: AtomicBool::new(false),
        });
        let slot = Arc::new(ReplayStreamSlot::new(ReplaySlotInit {
            completion_id: Arc::from(completion_id),
            scope: ReplaySlotScope {
                session_id: session_id.map(str::to_owned),
                owner_state_id,
                owner_tenant: owner_tenant.map(str::to_owned),
            },
            created_at: now,
            cancel_token,
            live_tx: None,
            initial_cursor: Some(Arc::clone(&cursor)),
            reconnect_grace_period_ms: Arc::clone(&self.reconnect_grace_period_ms),
            hub_total_bytes: Arc::clone(&self.total_hub_bytes),
        }));
        {
            let mut guard = match self.streams.lock() {
                Ok(g) => g,
                Err(poisoned) => {
                    tracing::warn!(error = %poisoned, "replay_hub streams mutex poisoned; recovering");
                    poisoned.into_inner()
                }
            };
            self.prune_expired_locked(&mut guard, now);
            if let Some(replaced) = guard.insert(completion_id.to_owned(), Arc::clone(&slot)) {
                replaced.release_retained_bytes();
                Self::notify_evicted_slot(&replaced);
            }
        }
        let subscriber = ReplayCursorSubscriber {
            slot: Arc::clone(&slot),
            cursor,
            next_after_seq: 0,
            pending_gap: None,
        };
        (slot, subscriber)
    }

    /// Look up the registered [`ReplayStreamSlot`] for `completion_id`, if retained.
    #[must_use]
    pub fn slot(&self, completion_id: &str) -> Option<Arc<ReplayStreamSlot>> {
        self.get_slot(completion_id)
    }

    /// Mark that the currently attached HTTP subscriber dropped its connection.
    pub fn mark_client_disconnected(&self, completion_id: &str) {
        if let Some(slot) = self.get_slot(completion_id) {
            slot.mark_client_disconnected();
        }
    }

    /// Check whether the stream was explicitly cancelled or its reconnect grace window expired.
    #[must_use]
    pub fn should_abort_generation(&self, completion_id: &str) -> bool {
        self.get_slot(completion_id)
            .is_none_or(|slot| slot.is_cancelled())
    }

    /// Record a generated token increment for telemetry/cancellation tracking.
    pub fn record_token_generated(&self, completion_id: &str, tokens: usize) {
        if let Some(slot) = self.get_slot(completion_id) {
            slot.record_token_generated(tokens);
        } else {
            crate::api::llamacpp::record_active_stream_tokens(completion_id, tokens);
        }
    }

    /// Stamp an SSE frame with `id: <completion_id>:<seq>` and store it in the replay ring.
    #[must_use]
    pub fn emit_stamped_event(
        &self,
        completion_id: &str,
        event_name: Option<&str>,
        data: impl Into<Arc<str>>,
    ) -> bool {
        let Some(slot) = self.get_slot(completion_id) else {
            return false;
        };
        slot.append_event(event_name, data)
    }

    /// Mark a stream as completed (`[DONE]` emitted) while preserving the replay ring for `reconnect_grace_period`.
    pub fn mark_completed(&self, completion_id: &str) {
        if let Some(slot) = self.get_slot(completion_id) {
            slot.mark_completed();
        }
    }

    /// Explicitly cancel an active stream (`DELETE /v1/chat/completions/{id}`).
    #[must_use]
    pub fn cancel_stream(&self, completion_id: &str) -> Option<usize> {
        let slot = self.get_slot(completion_id)?;
        Some(slot.cancel())
    }

    /// Attach a live [`ReplayCursorSubscriber`] to an active or grace-period stream (`P1-8`),
    /// distinguishing cross-session `x-flm-session` mismatches (`400`) from expired/missing slots (`410`).
    ///
    /// # Errors
    /// Returns [`ReplayAttachError::SessionMismatch`] when a same-tenant stream is bound to a
    /// different `x-flm-session`, or [`ReplayAttachError::NotFoundOrExpired`] otherwise.
    pub fn attach_cursor_subscriber_checked(
        &self,
        completion_id: &str,
        expected_session_id: Option<&str>,
        caller_state_id: Option<u64>,
        caller_tenant: Option<&str>,
        last_seq: u64,
    ) -> Result<ReplayCursorSubscriber, ReplayAttachError> {
        let slot = self
            .get_slot(completion_id)
            .ok_or(ReplayAttachError::NotFoundOrExpired)?;
        if !slot.matches_scope(caller_state_id, caller_tenant) {
            tracing::warn!(
                completion_id = %completion_id,
                caller_tenant = ?caller_tenant,
                owner_tenant = ?slot.owner_tenant,
                "Refusing cross-tenant or cross-state stream replay attachment"
            );
            return Err(ReplayAttachError::NotFoundOrExpired);
        }
        if slot.session_id.is_some() && expected_session_id != slot.session_id.as_deref() {
            tracing::warn!(
                completion_id = %completion_id,
                requested_session = ?expected_session_id,
                stream_session = ?slot.session_id,
                "Refusing stream resume across mismatched or missing x-flm-session"
            );
            return Err(ReplayAttachError::SessionMismatch);
        }
        if slot.explicitly_cancelled.load(Ordering::Acquire) {
            return Err(ReplayAttachError::NotFoundOrExpired);
        }
        let now = Instant::now();
        let grace = self.reconnect_grace_period();
        let mut slot_guard = slot.lock_state();
        if slot.active_cursor_subscribers.load(Ordering::Acquire) == 0
            && let Some(disc_at) = slot_guard.disconnected_at
            && now.duration_since(disc_at) > grace
        {
            slot.cancel_token.store(true, Ordering::Release);
            return Err(ReplayAttachError::NotFoundOrExpired);
        }

        let pending_gap = slot_guard.ring.front().and_then(|first_retained| {
            (first_retained.seq > last_seq.saturating_add(1)).then_some(ReplayGapNotice {
                missed_from_seq: last_seq.saturating_add(1),
                resumed_at_seq: first_retained.seq,
            })
        });

        let cursor = Arc::new(ReplaySubscriberCursor {
            acked_seq: AtomicU64::new(last_seq),
            detached: AtomicBool::new(false),
        });
        slot.active_cursor_subscribers
            .fetch_add(1, Ordering::AcqRel);
        slot_guard.last_subscriber_poll_at = now;
        slot_guard.cursors.push(Arc::clone(&cursor));
        if !slot.is_completed() {
            slot_guard.disconnected_at = None;
            slot.disconnected.store(false, Ordering::Release);
        }
        drop(slot_guard);

        Ok(ReplayCursorSubscriber {
            slot: Arc::clone(&slot),
            cursor,
            next_after_seq: last_seq,
            pending_gap,
        })
    }

    /// Attach a live [`ReplayCursorSubscriber`] to an active or grace-period stream (`P1-8`).
    #[must_use]
    pub fn attach_cursor_subscriber_scoped(
        &self,
        completion_id: &str,
        expected_session_id: Option<&str>,
        caller_state_id: Option<u64>,
        caller_tenant: Option<&str>,
        last_seq: u64,
    ) -> Option<ReplayCursorSubscriber> {
        match self.attach_cursor_subscriber_checked(
            completion_id,
            expected_session_id,
            caller_state_id,
            caller_tenant,
            last_seq,
        ) {
            Ok(subscriber) => Some(subscriber),
            Err(reason) => {
                tracing::trace!(
                    completion_id = %completion_id,
                    ?reason,
                    "Replay subscriber attachment declined"
                );
                None
            }
        }
    }

    /// Replay missed SSE chunks (`seq > last_seq`) and re-attach live to `completion_id` (`0` re-prefill).
    #[must_use]
    pub fn resume_stream(
        &self,
        completion_id: &str,
        last_seq: u64,
        state: Arc<AppState>,
    ) -> Option<Response> {
        self.resume_stream_for_session(completion_id, None, last_seq, state)
    }

    /// Replay missed SSE chunks (`seq > last_seq`) and re-attach live to `completion_id` when
    /// `expected_session_id` matches the stream's registered session (`0` re-prefill).
    #[must_use]
    pub fn resume_stream_for_session(
        &self,
        completion_id: &str,
        expected_session_id: Option<&str>,
        last_seq: u64,
        state: Arc<AppState>,
    ) -> Option<Response> {
        self.resume_stream_scoped(
            completion_id,
            expected_session_id,
            None,
            None,
            last_seq,
            state,
        )
    }

    /// Replay missed SSE chunks strictly enforcing `(caller_state_id, caller_tenant)` ownership (`SEC-19`),
    /// returning [`ReplayAttachError`] when replay cannot be satisfied.
    ///
    /// # Errors
    /// Propagates [`ReplayAttachError`] from [`Self::attach_cursor_subscriber_checked`].
    pub fn resume_stream_checked(
        &self,
        completion_id: &str,
        expected_session_id: Option<&str>,
        caller_state_id: Option<u64>,
        caller_tenant: Option<&str>,
        last_seq: u64,
        state: Arc<AppState>,
    ) -> Result<Response, ReplayAttachError> {
        let subscriber = self.attach_cursor_subscriber_checked(
            completion_id,
            expected_session_id,
            caller_state_id,
            caller_tenant,
            last_seq,
        )?;
        Ok(Self::build_resumed_sse_response(
            completion_id,
            subscriber,
            state,
        ))
    }

    /// Replay missed SSE chunks strictly enforcing `(caller_state_id, caller_tenant)` ownership (`SEC-19`).
    #[must_use]
    pub fn resume_stream_scoped(
        &self,
        completion_id: &str,
        expected_session_id: Option<&str>,
        caller_state_id: Option<u64>,
        caller_tenant: Option<&str>,
        last_seq: u64,
        state: Arc<AppState>,
    ) -> Option<Response> {
        match self.resume_stream_checked(
            completion_id,
            expected_session_id,
            caller_state_id,
            caller_tenant,
            last_seq,
            state,
        ) {
            Ok(resp) => Some(resp),
            Err(reason) => {
                tracing::trace!(
                    completion_id = %completion_id,
                    ?reason,
                    "Stream resume declined"
                );
                None
            }
        }
    }

    fn build_resumed_sse_response(
        completion_id: &str,
        subscriber: ReplayCursorSubscriber,
        state: Arc<AppState>,
    ) -> Response {
        let keepalive_interval = state
            .config
            .read_timeout
            .min(Duration::from_secs(
                crate::config::DEFAULT_SSE_KEEPALIVE_SECS,
            ))
            .max(Duration::from_millis(25));
        let stream = stream::unfold((subscriber, state), |(mut sub, app_state)| async move {
            let item = sub.next_sse_event().await?;
            Some((item, (sub, app_state)))
        });
        let mut resp = Sse::new(stream)
            .keep_alive(
                KeepAlive::new()
                    .interval(keepalive_interval)
                    .text(names::SSE_KEEPALIVE_COMMENT),
            )
            .into_response();

        match http::HeaderValue::try_from(completion_id) {
            Ok(comp_val) => {
                resp.headers_mut().insert(
                    http::HeaderName::from_static(HEADER_COMPLETION_ID),
                    comp_val.clone(),
                );
                resp.headers_mut()
                    .insert(http::HeaderName::from_static(HEADER_STREAM_ID), comp_val);
            }
            Err(err) => {
                tracing::debug!(error = %err, "invalid completion_id header value during resume");
            }
        }
        resp.headers_mut().insert(
            http::HeaderName::from_static(names::HEADER_FLM_CACHED_TOKENS),
            http::HeaderValue::from_static("0"),
        );
        resp
    }

    /// Return the most recently registered non-cancelled completion stream identifier (`L104.C.1`).
    #[must_use]
    pub fn latest_completion_id(&self) -> Option<String> {
        let now = Instant::now();
        let mut guard = match self.streams.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.prune_expired_locked(&mut guard, now);
        guard
            .values()
            .filter(|entry| !entry.explicitly_cancelled.load(Ordering::Acquire))
            .max_by_key(|entry| entry.created_at)
            .map(|entry| entry.completion_id.to_string())
    }

    /// Return the most recently registered non-cancelled completion stream identifier for `session_id`.
    #[must_use]
    pub fn latest_completion_id_for_session(&self, session_id: &str) -> Option<String> {
        let now = Instant::now();
        let mut guard = match self.streams.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.prune_expired_locked(&mut guard, now);
        guard
            .values()
            .filter(|entry| {
                !entry.explicitly_cancelled.load(Ordering::Acquire)
                    && entry.session_id.as_deref() == Some(session_id)
            })
            .max_by_key(|entry| entry.created_at)
            .map(|entry| entry.completion_id.to_string())
    }

    /// Return the most recently registered non-cancelled completion stream identifier for `(state_id, caller_tenant)`.
    #[must_use]
    pub fn latest_completion_id_scoped(
        &self,
        caller_state_id: Option<u64>,
        caller_tenant: Option<&str>,
        session_id: Option<&str>,
    ) -> Option<String> {
        let now = Instant::now();
        let mut guard = match self.streams.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.prune_expired_locked(&mut guard, now);
        guard
            .values()
            .filter(|entry| {
                !entry.explicitly_cancelled.load(Ordering::Acquire)
                    && entry.matches_scope(caller_state_id, caller_tenant)
                    && session_id.is_none_or(|sid| entry.session_id.as_deref() == Some(sid))
            })
            .max_by_key(|entry| entry.created_at)
            .map(|entry| entry.completion_id.to_string())
    }
}

//! Per-stream replay ring buffer, lock-free cancellation, global hub RAM accounting,
//! and bounded slow-reader backpressure (`L104.C.1`, `L174.D.1`, `P0-1`, `P1-3`).

#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::response::sse::Event;
use tokio::sync::{Notify, mpsc};

use super::{
    BufferedSseEvent, DEFAULT_STALE_SUBSCRIBER_DRAIN_TIMEOUT, INITIAL_REPLAY_RING_CAPACITY,
    LIVE_SUBSCRIBER_MAX_BYTES, LIVE_SUBSCRIBER_MAX_CHUNKS, MAX_TOTAL_REPLAY_HUB_BYTES,
    REPLAY_RING_MAX_BYTES, REPLAY_RING_MAX_CHUNKS, format_replay_event_id,
};

const SATURATION_CANCEL_POLL_SLICE: Duration = Duration::from_millis(50);

#[derive(Debug)]
pub(super) struct ReplaySubscriberCursor {
    pub(super) acked_seq: AtomicU64,
    pub(super) detached: AtomicBool,
}

#[derive(Debug)]
pub(super) struct ReplayStreamState {
    pub(super) next_seq: u64,
    pub(super) ring: VecDeque<BufferedSseEvent>,
    pub(super) total_ring_bytes: usize,
    pub(super) last_subscriber_poll_at: Instant,
    pub(super) disconnected_at: Option<Instant>,
    pub(super) completed_at: Option<Instant>,
    pub(super) live_tx: Option<mpsc::Sender<Result<Event, Infallible>>>,
    pub(super) cursors: Vec<Arc<ReplaySubscriberCursor>>,
}

impl ReplayStreamState {
    pub(super) fn min_active_cursor_seq(&mut self) -> Option<u64> {
        self.cursors
            .retain(|cursor| !cursor.detached.load(Ordering::Acquire));
        self.cursors
            .iter()
            .map(|cursor| cursor.acked_seq.load(Ordering::Acquire))
            .min()
    }

    pub(super) fn compact_ring(&mut self, hub_total_bytes: &AtomicUsize) {
        let min_live = self.min_active_cursor_seq();
        while self.ring.len() > 1 {
            let over_post_delivery_bounds = self.ring.len() > REPLAY_RING_MAX_CHUNKS
                || self.total_ring_bytes > REPLAY_RING_MAX_BYTES;
            if !over_post_delivery_bounds {
                break;
            }
            let over_hard_live_bounds = self.ring.len() > LIVE_SUBSCRIBER_MAX_CHUNKS
                || self.total_ring_bytes > LIVE_SUBSCRIBER_MAX_BYTES
                || hub_total_bytes.load(Ordering::Acquire) > MAX_TOTAL_REPLAY_HUB_BYTES;
            let front_already_acked = match (min_live, self.ring.front()) {
                (Some(min_seq), Some(front)) => front.seq <= min_seq,
                (None, _) => true,
                (Some(_), None) => false,
            };
            if !front_already_acked && !over_hard_live_bounds {
                break;
            }
            if let Some(removed) = self.ring.pop_front() {
                self.total_ring_bytes = self.total_ring_bytes.saturating_sub(removed.byte_len);
                sub_hub_bytes(hub_total_bytes, removed.byte_len);
            }
        }
    }

    pub(super) fn push_to_ring(&mut self, frame: BufferedSseEvent, hub_total_bytes: &AtomicUsize) {
        self.total_ring_bytes = self.total_ring_bytes.saturating_add(frame.byte_len);
        hub_total_bytes.fetch_add(frame.byte_len, Ordering::AcqRel);
        self.ring.push_back(frame);
        self.compact_ring(hub_total_bytes);
    }

    pub(super) fn clear_ring(&mut self, hub_total_bytes: &AtomicUsize) {
        let drained = self.total_ring_bytes;
        self.ring.clear();
        self.total_ring_bytes = 0;
        if drained > 0 {
            sub_hub_bytes(hub_total_bytes, drained);
        }
    }

    pub(super) fn is_live_ring_saturated(&mut self, hub_total_bytes: &AtomicUsize) -> bool {
        if self.min_active_cursor_seq().is_none() {
            return false;
        }
        self.ring.len() >= LIVE_SUBSCRIBER_MAX_CHUNKS
            || self.total_ring_bytes >= LIVE_SUBSCRIBER_MAX_BYTES
            || (self.total_ring_bytes > REPLAY_RING_MAX_BYTES
                && hub_total_bytes.load(Ordering::Acquire) >= MAX_TOTAL_REPLAY_HUB_BYTES)
    }
}

fn sub_hub_bytes(counter: &AtomicUsize, delta: usize) {
    if delta == 0 {
        return;
    }
    if let Err(err) = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        Some(cur.saturating_sub(delta))
    }) {
        tracing::warn!("Failed subtracting {delta} replay hub bytes: {err}");
    }
}

pub(super) struct ReplaySlotScope {
    pub(super) session_id: Option<String>,
    pub(super) owner_state_id: Option<u64>,
    pub(super) owner_tenant: Option<String>,
}

pub(super) struct ReplaySlotInit {
    pub(super) completion_id: Arc<str>,
    pub(super) scope: ReplaySlotScope,
    pub(super) created_at: Instant,
    pub(super) cancel_token: Arc<AtomicBool>,
    pub(super) live_tx: Option<mpsc::Sender<Result<Event, Infallible>>>,
    pub(super) initial_cursor: Option<Arc<ReplaySubscriberCursor>>,
    pub(super) reconnect_grace_period_ms: Arc<AtomicU64>,
    pub(super) hub_total_bytes: Arc<AtomicUsize>,
}

/// Per-stream handle in [`super::StreamReplayHub`] supporting lock-free cancellation checks and
/// per-stream SSE ring append without contending on the global hub map mutex (`L174.D.1`).
#[derive(Debug)]
pub struct ReplayStreamSlot {
    pub(super) completion_id: Arc<str>,
    pub(super) session_id: Option<String>,
    pub(super) owner_state_id: Option<u64>,
    pub(super) owner_tenant: Option<String>,
    pub(super) created_at: Instant,
    pub(super) state: Mutex<ReplayStreamState>,
    pub(super) cancel_token: Arc<AtomicBool>,
    pub(super) explicitly_cancelled: Arc<AtomicBool>,
    pub(super) stop_sequence_reached: AtomicBool,
    pub(super) completed: AtomicBool,
    pub(super) disconnected: AtomicBool,
    pub(super) active_cursor_subscribers: AtomicUsize,
    pub(super) generated_tokens: AtomicUsize,
    pub(super) reconnect_grace_period_ms: Arc<AtomicU64>,
    pub(super) hub_total_bytes: Arc<AtomicUsize>,
    pub(super) event_notify: Notify,
    pub(super) drain_notify: Notify,
}

impl Drop for ReplayStreamSlot {
    fn drop(&mut self) {
        let remaining = match self.state.get_mut() {
            Ok(st) => {
                let bytes = st.total_ring_bytes;
                st.total_ring_bytes = 0;
                bytes
            }
            Err(poisoned) => {
                let st = poisoned.into_inner();
                let bytes = st.total_ring_bytes;
                st.total_ring_bytes = 0;
                bytes
            }
        };
        sub_hub_bytes(&self.hub_total_bytes, remaining);
    }
}

impl ReplayStreamSlot {
    pub(super) fn new(init: ReplaySlotInit) -> Self {
        let mut cursors = Vec::new();
        let active_count = usize::from(init.initial_cursor.is_some());
        if let Some(c) = init.initial_cursor {
            cursors.push(c);
        }
        Self {
            completion_id: init.completion_id,
            session_id: init.scope.session_id,
            owner_state_id: init.scope.owner_state_id,
            owner_tenant: init.scope.owner_tenant,
            created_at: init.created_at,
            state: Mutex::new(ReplayStreamState {
                next_seq: 0,
                ring: VecDeque::with_capacity(INITIAL_REPLAY_RING_CAPACITY),
                total_ring_bytes: 0,
                last_subscriber_poll_at: init.created_at,
                disconnected_at: None,
                completed_at: None,
                live_tx: init.live_tx,
                cursors,
            }),
            cancel_token: init.cancel_token,
            explicitly_cancelled: Arc::new(AtomicBool::new(false)),
            stop_sequence_reached: AtomicBool::new(false),
            completed: AtomicBool::new(false),
            disconnected: AtomicBool::new(false),
            active_cursor_subscribers: AtomicUsize::new(active_count),
            generated_tokens: AtomicUsize::new(0),
            reconnect_grace_period_ms: init.reconnect_grace_period_ms,
            hub_total_bytes: init.hub_total_bytes,
            event_notify: Notify::new(),
            drain_notify: Notify::new(),
        }
    }

    pub(super) fn release_retained_bytes(&self) {
        self.lock_state().clear_ring(&self.hub_total_bytes);
    }

    pub(crate) fn matches_scope(
        &self,
        caller_state_id: Option<u64>,
        caller_tenant: Option<&str>,
    ) -> bool {
        let state_ok = match (self.owner_state_id, caller_state_id) {
            (Some(owner_sid), Some(caller_sid)) => owner_sid == caller_sid,
            _ => true,
        };
        state_ok && self.owner_tenant.as_deref() == caller_tenant
    }

    pub(super) fn reconnect_grace_period(&self) -> Duration {
        Duration::from_millis(self.reconnect_grace_period_ms.load(Ordering::Acquire))
    }

    pub(super) fn lock_state(&self) -> std::sync::MutexGuard<'_, ReplayStreamState> {
        match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    error = %poisoned,
                    completion_id = %self.completion_id,
                    "ReplayStreamSlot state mutex poisoned; recovering"
                );
                poisoned.into_inner()
            }
        }
    }

    /// Return the completion stream identifier owned by this slot.
    #[must_use]
    pub fn completion_id(&self) -> &str {
        &self.completion_id
    }

    /// Return the optional session identifier bound to this slot.
    #[must_use]
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// Access the lock-free cancellation token shared with the generation worker.
    #[must_use]
    pub const fn cancel_token(&self) -> &Arc<AtomicBool> {
        &self.cancel_token
    }

    /// Return whether `[DONE]` completion has been recorded on this slot.
    #[must_use]
    pub fn is_completed(&self) -> bool {
        self.completed.load(Ordering::Acquire)
    }

    /// Return the number of generated tokens recorded on this slot.
    #[must_use]
    pub fn generated_tokens(&self) -> usize {
        self.generated_tokens.load(Ordering::Acquire)
    }

    /// Apply bounded async backpressure if an attached slow reader has saturated the live ring,
    /// aborting and cancelling the stream if the subscriber makes zero drain progress past
    /// [`DEFAULT_STALE_SUBSCRIBER_DRAIN_TIMEOUT`].
    pub async fn wait_if_live_ring_saturated(&self) {
        if !self
            .wait_if_live_ring_saturated_bounded(DEFAULT_STALE_SUBSCRIBER_DRAIN_TIMEOUT, None)
            .await
        {
            tracing::debug!(
                completion_id = %self.completion_id,
                "Live ring saturation wait ended due to cancellation or stalled subscriber"
            );
        }
    }

    /// Apply bounded async backpressure with explicit `stale_drain_timeout` and `request_deadline` (`P0-1`).
    ///
    /// Returns `true` if generation may proceed, or `false` if cancelled / timed out / stalled.
    pub async fn wait_if_live_ring_saturated_bounded(
        &self,
        stale_drain_timeout: Duration,
        request_deadline: Option<tokio::time::Instant>,
    ) -> bool {
        let effective_stale_timeout = if stale_drain_timeout.is_zero() {
            DEFAULT_STALE_SUBSCRIBER_DRAIN_TIMEOUT
        } else {
            stale_drain_timeout
        };
        loop {
            if self.is_cancelled() {
                return false;
            }
            if self.is_completed() {
                return true;
            }
            let notified = self.drain_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let rem_stale = {
                let mut guard = self.lock_state();
                if !guard.is_live_ring_saturated(&self.hub_total_bytes) {
                    return true;
                }
                let elapsed_since_poll =
                    Instant::now().duration_since(guard.last_subscriber_poll_at);
                drop(guard);
                if elapsed_since_poll >= effective_stale_timeout {
                    None
                } else {
                    Some(effective_stale_timeout.saturating_sub(elapsed_since_poll))
                }
            };
            let Some(rem_stale_dur) = rem_stale else {
                let generated = self.cancel();
                tracing::warn!(
                    completion_id = %self.completion_id,
                    generated,
                    ?effective_stale_timeout,
                    "Aborted stalled SSE stream: saturated live ring had zero subscriber progress"
                );
                return false;
            };

            let mut sleep_dur = rem_stale_dur.min(SATURATION_CANCEL_POLL_SLICE);
            if let Some(deadline) = request_deadline {
                let now_tokio = tokio::time::Instant::now();
                if now_tokio >= deadline {
                    self.cancel_token.store(true, Ordering::Release);
                    self.drain_notify.notify_waiters();
                    self.event_notify.notify_waiters();
                    return false;
                }
                sleep_dur = sleep_dur.min(deadline.duration_since(now_tokio));
            }

            tokio::select! {
                biased;
                () = notified => {}
                () = tokio::time::sleep(sleep_dur) => {}
            }
        }
    }

    /// Signals that generation hit a stop sequence cleanly.
    ///
    /// Sets `stop_sequence_reached` before raising `cancel_token` so the backend producer halts
    /// immediately while this replay slot continues delivering final flushed deltas (`tool_calls`,
    /// `finish_reason`, `usage`, and `[DONE]`) to live subscribers.
    pub fn mark_stop_sequence_reached(&self) {
        self.stop_sequence_reached.store(true, Ordering::Release);
        self.cancel_token.store(true, Ordering::Release);
    }

    fn is_client_cancelled_flag(&self) -> bool {
        self.explicitly_cancelled.load(Ordering::Acquire)
            || (self.cancel_token.load(Ordering::Acquire)
                && !self.stop_sequence_reached.load(Ordering::Acquire))
    }

    /// Check whether generation should abort due to explicit cancellation or expired reconnect grace.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        if self.is_client_cancelled_flag() {
            self.cancel_token.store(true, Ordering::Release);
            return true;
        }
        if self.active_cursor_subscribers.load(Ordering::Acquire) > 0
            || !self.disconnected.load(Ordering::Acquire)
        {
            return false;
        }
        let now = Instant::now();
        let grace = self.reconnect_grace_period();
        let disc_at = self.lock_state().disconnected_at;
        if let Some(disc_time) = disc_at
            && now.duration_since(disc_time) >= grace
        {
            self.cancel_token.store(true, Ordering::Release);
            return true;
        }
        false
    }

    /// Record the cumulative count of generated tokens lock-free on this slot.
    pub fn record_token_generated(&self, tokens: usize) {
        self.generated_tokens.store(tokens, Ordering::Release);
        crate::api::llamacpp::record_active_stream_tokens(&self.completion_id, tokens);
    }

    /// Return a cloned snapshot of retained [`BufferedSseEvent`] frames using zero-copy `Arc<str>` handles (`L177.B.1`).
    #[must_use]
    pub fn retained_events_snapshot(&self) -> Vec<BufferedSseEvent> {
        self.lock_state().ring.iter().cloned().collect()
    }

    /// Stamp an SSE event with `id: <completion_id>:<seq>`, append it to this slot's replay ring,
    /// and wake attached live subscribers without acquiring the global hub mutex.
    pub fn append_event(&self, event_name: Option<&str>, data: impl Into<Arc<str>>) -> bool {
        if self.is_client_cancelled_flag() {
            self.cancel_token.store(true, Ordering::Release);
            return false;
        }
        let now = Instant::now();
        let grace = self.reconnect_grace_period();
        let has_cursor_sub = self.active_cursor_subscribers.load(Ordering::Acquire) > 0;
        let mut guard = self.lock_state();
        if self.is_client_cancelled_flag() {
            self.cancel_token.store(true, Ordering::Release);
            return false;
        }
        if !has_cursor_sub
            && let Some(disc_at) = guard.disconnected_at
            && now.duration_since(disc_at) >= grace
        {
            self.cancel_token.store(true, Ordering::Release);
            return false;
        }

        guard.next_seq = guard.next_seq.saturating_add(1);
        let seq = guard.next_seq;
        let event_id: Arc<str> = Arc::from(format_replay_event_id(&self.completion_id, seq));
        let event_name_arc: Option<Arc<str>> = event_name.map(Arc::from);
        let data_arc: Arc<str> = data.into();
        let byte_len = event_id
            .len()
            .saturating_add(data_arc.len())
            .saturating_add(event_name_arc.as_deref().map_or(0, str::len));
        let buffered = BufferedSseEvent {
            seq,
            event_id,
            event_name: event_name_arc,
            data: data_arc,
            byte_len,
        };
        let maybe_axum_ev = guard.live_tx.is_some().then(|| buffered.to_axum_event());
        guard.push_to_ring(buffered, &self.hub_total_bytes);

        let mut became_disconnected = false;
        let mut immediate_cancel = false;
        if let (Some(tx), Some(axum_ev)) = (guard.live_tx.as_ref(), maybe_axum_ev) {
            match tx.try_send(Ok(axum_ev)) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    guard.live_tx = None;
                    if !has_cursor_sub && guard.disconnected_at.is_none() {
                        guard.disconnected_at = Some(now);
                        became_disconnected = true;
                        immediate_cancel = grace == Duration::ZERO;
                    }
                }
                Err(mpsc::error::TrySendError::Full(_)) => {
                    tracing::trace!(
                        completion_id = %self.completion_id,
                        seq,
                        "Legacy mpsc live_tx full; retaining subscriber without marking disconnected"
                    );
                }
            }
        } else if !has_cursor_sub && guard.disconnected_at.is_none() {
            guard.disconnected_at = Some(now);
            became_disconnected = true;
            immediate_cancel = grace == Duration::ZERO;
        }
        drop(guard);

        self.event_notify.notify_waiters();

        if became_disconnected {
            self.disconnected.store(true, Ordering::Release);
        }
        if immediate_cancel {
            self.cancel_token.store(true, Ordering::Release);
            return false;
        }
        true
    }

    /// Mark that an attached HTTP subscriber disconnected from this slot.
    pub fn mark_client_disconnected(&self) {
        if self.active_cursor_subscribers.load(Ordering::Acquire) > 0 {
            return;
        }
        let now = Instant::now();
        let grace = self.reconnect_grace_period();
        let became_disconnected = {
            let mut guard = self.lock_state();
            guard.live_tx = None;
            if self.is_completed() {
                false
            } else {
                if guard.disconnected_at.is_none() {
                    guard.disconnected_at = Some(now);
                }
                true
            }
        };
        if became_disconnected {
            self.disconnected.store(true, Ordering::Release);
            if grace == Duration::ZERO {
                self.cancel_token.store(true, Ordering::Release);
            }
        }
        self.drain_notify.notify_waiters();
    }

    /// Mark this stream slot as completed (`[DONE]` emitted) while preserving its replay ring.
    pub fn mark_completed(&self) {
        let now = Instant::now();
        let mut guard = self.lock_state();
        self.completed.store(true, Ordering::Release);
        guard.completed_at = Some(now);
        guard.live_tx = None;
        guard.compact_ring(&self.hub_total_bytes);
        drop(guard);
        self.event_notify.notify_waiters();
        self.drain_notify.notify_waiters();
    }

    /// Explicitly cancel generation on this slot (`DELETE /v1/chat/completions/{id}`), returning
    /// the number of tokens generated prior to cancellation.
    #[must_use]
    pub fn cancel(&self) -> usize {
        self.explicitly_cancelled.store(true, Ordering::Release);
        self.cancel_token.store(true, Ordering::Release);
        {
            let mut guard = self.lock_state();
            guard.live_tx = None;
            guard.clear_ring(&self.hub_total_bytes);
        }
        self.event_notify.notify_waiters();
        self.drain_notify.notify_waiters();
        self.generated_tokens.load(Ordering::Acquire)
    }

    pub(super) fn is_expired(&self, now: Instant, grace: Duration) -> bool {
        if self.explicitly_cancelled.load(Ordering::Acquire) {
            self.cancel_token.store(true, Ordering::Release);
            return true;
        }
        let (completed_at, disconnected_at, stalled_saturated) = {
            let mut guard = self.lock_state();
            let saturated_stall = self.active_cursor_subscribers.load(Ordering::Acquire) > 0
                && guard.is_live_ring_saturated(&self.hub_total_bytes)
                && now.duration_since(guard.last_subscriber_poll_at) > grace.saturating_mul(2);
            (guard.completed_at, guard.disconnected_at, saturated_stall)
        };
        if stalled_saturated {
            self.explicitly_cancelled.store(true, Ordering::Release);
            self.cancel_token.store(true, Ordering::Release);
            {
                let mut guard = self.lock_state();
                guard.live_tx = None;
                guard.clear_ring(&self.hub_total_bytes);
            }
            self.event_notify.notify_waiters();
            self.drain_notify.notify_waiters();
            return true;
        }
        if self.active_cursor_subscribers.load(Ordering::Acquire) > 0 {
            return false;
        }
        if let Some(done_at) = completed_at
            && now.duration_since(done_at) > grace
        {
            return true;
        }
        if let Some(disc_at) = disconnected_at
            && now.duration_since(disc_at) > grace
        {
            self.cancel_token.store(true, Ordering::Release);
            return true;
        }
        now.duration_since(self.created_at) >= Duration::from_mins(10)
    }
}

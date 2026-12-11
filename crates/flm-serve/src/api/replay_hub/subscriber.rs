//! Live cursor-driven SSE and WebSocket subscriber over a [`ReplayStreamSlot`] (`L174.D.1`, `P0-1`, `P1-8`).

#![forbid(unsafe_code)]

use std::{
    convert::Infallible,
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

use axum::response::sse::Event;
use serde::Serialize;

use super::{
    BufferedSseEvent, EVENT_FLM_REPLAY_GAP, format_replay_event_id,
    slot::{ReplayStreamSlot, ReplaySubscriberCursor},
};

#[derive(Debug, Serialize)]
struct ReplayGapEventData {
    missed_from_seq: u64,
    resumed_at_seq: u64,
}

/// Replay gap metadata emitted when `last_seq` predates the oldest retained frame in the ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayGapNotice {
    /// First missed sequence number (`last_seq + 1`).
    pub missed_from_seq: u64,
    /// Sequence number at which replay resumes.
    pub resumed_at_seq: u64,
}

/// Item yielded by [`ReplayCursorSubscriber::next_item`] for HTTP SSE and WebSocket consumers.
#[derive(Debug, Clone)]
pub enum ReplaySubscriberItem {
    /// Notice that intermediate chunks were evicted from the post-delivery ring before reconnect.
    Gap(ReplayGapNotice),
    /// Retained or newly generated SSE frame in sequence order.
    Frame(BufferedSseEvent),
}

/// Cursor-driven live subscriber reading directly from a [`ReplayStreamSlot`]'s ring buffer.
#[derive(Debug)]
pub struct ReplayCursorSubscriber {
    pub(super) slot: Arc<ReplayStreamSlot>,
    pub(super) cursor: Arc<ReplaySubscriberCursor>,
    pub(super) next_after_seq: u64,
    pub(super) pending_gap: Option<ReplayGapNotice>,
}

impl ReplayCursorSubscriber {
    /// Access the underlying [`ReplayStreamSlot`].
    #[must_use]
    pub const fn slot(&self) -> &Arc<ReplayStreamSlot> {
        &self.slot
    }

    /// Pull the next [`ReplaySubscriberItem`] in sequence order, refreshing `last_subscriber_poll_at`
    /// and compacting acknowledged ring entries.
    pub async fn next_item(&mut self) -> Option<ReplaySubscriberItem> {
        if let Some(gap) = self.pending_gap.take() {
            self.slot.lock_state().last_subscriber_poll_at = Instant::now();
            return Some(ReplaySubscriberItem::Gap(gap));
        }
        loop {
            if self.slot.explicitly_cancelled.load(Ordering::Acquire) {
                return None;
            }
            let notified = self.slot.event_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut guard = self.slot.lock_state();
                guard.last_subscriber_poll_at = Instant::now();
                if self.slot.explicitly_cancelled.load(Ordering::Acquire) {
                    return None;
                }
                if let Some(found) = guard
                    .ring
                    .iter()
                    .find(|ev| ev.seq > self.next_after_seq)
                    .cloned()
                {
                    self.next_after_seq = found.seq;
                    self.cursor.acked_seq.store(found.seq, Ordering::Release);
                    guard.compact_ring(&self.slot.hub_total_bytes);
                    drop(guard);
                    self.slot.drain_notify.notify_waiters();
                    return Some(ReplaySubscriberItem::Frame(found));
                }
                if self.slot.is_completed() {
                    return None;
                }
            }
            notified.await;
        }
    }

    /// Pull the next Axum SSE [`Event`] in sequence order, awaiting generation progress without dropping chunks.
    pub async fn next_sse_event(&mut self) -> Option<Result<Event, Infallible>> {
        match self.next_item().await? {
            ReplaySubscriberItem::Gap(gap) => {
                let gap_json = serde_json::to_string(&ReplayGapEventData {
                    missed_from_seq: gap.missed_from_seq,
                    resumed_at_seq: gap.resumed_at_seq,
                })
                .unwrap_or_else(|err| {
                    tracing::error!(error = %err, "Failed serializing replay gap event payload");
                    String::new()
                });
                let ev = Event::default()
                    .id(format_replay_event_id(
                        &self.slot.completion_id,
                        gap.resumed_at_seq.saturating_sub(1),
                    ))
                    .event(EVENT_FLM_REPLAY_GAP)
                    .data(gap_json);
                Some(Ok(ev))
            }
            ReplaySubscriberItem::Frame(found) => Some(Ok(found.to_axum_event())),
        }
    }
}

impl Drop for ReplayCursorSubscriber {
    fn drop(&mut self) {
        self.cursor.detached.store(true, Ordering::Release);
        let prev = self
            .slot
            .active_cursor_subscribers
            .fetch_sub(1, Ordering::AcqRel);
        if prev <= 1 {
            self.slot.mark_client_disconnected();
        } else {
            self.slot
                .lock_state()
                .compact_ring(&self.slot.hub_total_bytes);
            self.slot.drain_notify.notify_waiters();
        }
    }
}

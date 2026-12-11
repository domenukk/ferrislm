//! Projection-split positional-read transfers for [`IoPool`] workers (`L165.E.2`).
//!
//! A `pread` bundle transfer is a chain of up to nine dependent reads, so a layer with only one
//! or two misses leaves most workers idle while each miss pays the whole chain's latency. A worker
//! that pops such a ticket splits it into its three projection spans, queues two of them for idle
//! workers, and reads the first itself. The worker that finishes the last span completes the
//! ticket, so waiters still observe one `Completed` (or `Failed`) state per ticket, and the slot
//! receives the same bytes as an unsplit transfer.

use std::{
    cell::RefCell,
    sync::atomic::{AtomicU64, Ordering},
};

use super::{
    ExpertSource, IoPool, SLAB_CAPACITY, TaskError, TaskState, Ticket, TicketSlab, WorkerContext,
};
use crate::{
    residency::Priority,
    slots::SLOT_RANGE_WRITE_ALIGNMENT,
    store::{BundlePartSpan, ExpertStore},
};

/// Unit of work in the [`IoPool`] queues.
#[derive(Debug, Clone, Copy)]
pub(super) enum IoTask {
    /// Transfer a whole ticket, splitting it first when that pays off.
    Whole(Ticket),
    /// Transfer one projection span of a ticket split by [`IoPool::try_split_ticket`].
    Part {
        /// Ticket the span belongs to.
        ticket: Ticket,
        /// Index of the span in [`ExpertStore::bundle_part_spans`] order.
        span_idx: usize,
    },
}

thread_local! {
    /// Reusable per-worker staging buffer for positional reads.
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static PREAD_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Worker count for an [`IoPool`] over `store`, given the `planned` count.
///
/// On desktop hosts, a positional-read store gets twice the planned workers: its reads block in
/// the kernel instead of copying on the CPU, and every split transfer wants three workers for one
/// miss. Each worker then stages at most one projection span (a third of a bundle), so the
/// doubled pool stages fewer bytes than the planned count of whole-bundle workers that the memory
/// plan reserves. Passive-cooled mobile devices (`ios`, `android`) keep `planned` (`cores / 2`,
/// e.g. `3` on a 6-core phone) so the three projection spans map onto the planned workers without
/// oversubscribing efficiency cores or inducing thermal throttling.
#[must_use]
pub fn io_worker_count(store: &ExpertStore, planned: usize) -> usize {
    let is_mobile = cfg!(any(target_os = "ios", target_os = "android"));
    let tensors = store.safetensors();
    if !is_mobile && planned >= 2 && !tensors.is_empty() && tensors.source().as_slice().is_none() {
        planned.saturating_mul(2)
    } else {
        planned
    }
}

/// Runs `f` on this worker's positional-read scratch buffer, exactly `len` bytes long.
pub(super) fn with_pread_scratch<R>(
    len: usize,
    f: impl FnOnce(&mut [u8]) -> Result<R, TaskError>,
) -> Result<R, TaskError> {
    PREAD_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < len {
            scratch.resize(len, 0);
        }
        let buf = scratch.get_mut(..len).ok_or_else(|| {
            tracing::error!(len, "pread scratch buffer shorter than requested length");
            TaskError::LoadFailed
        })?;
        f(buf)
    })
}

/// Bits of a [`PartCounters`] cell counting the unfinished spans of a split ticket.
const PARTS_REMAINING_MASK: u64 = 0xFF;
/// Bit of a [`PartCounters`] cell set once any span of the ticket failed.
const PART_FAILED_BIT: u64 = 1 << 8;
/// Shift of the ticket-id tag that guards a cell against a reused slab index.
const PART_TAG_SHIFT: u32 = 9;

/// Per-slab-index countdown of the unfinished spans of split tickets.
#[derive(Debug)]
pub(super) struct PartCounters {
    cells: Box<[AtomicU64]>,
}

impl PartCounters {
    pub(super) fn new() -> Self {
        Self {
            cells: (0..SLAB_CAPACITY).map(|_idx| AtomicU64::new(0)).collect(),
        }
    }

    const fn tag_bits(ticket: &Ticket) -> u64 {
        (ticket.id.get() << PART_TAG_SHIFT) >> PART_TAG_SHIFT
    }

    fn cell(&self, ticket: &Ticket) -> Option<&AtomicU64> {
        self.cells.get(TicketSlab::slot(ticket).index)
    }

    /// Arms the countdown for `parts` spans of `ticket`.
    fn begin(&self, ticket: &Ticket, parts: u64) {
        if let Some(cell) = self.cell(ticket) {
            cell.store(
                (Self::tag_bits(ticket) << PART_TAG_SHIFT) | (parts & PARTS_REMAINING_MASK),
                Ordering::Release,
            );
        }
    }

    /// Records one finished span of `ticket`, returning the ticket's final state once its last
    /// span finished. A cell armed for another ticket reports `Failed` without being touched.
    fn finish(&self, ticket: &Ticket, succeeded: bool) -> Option<TaskState> {
        let Some(cell) = self.cell(ticket) else {
            return Some(TaskState::Failed);
        };
        let mut current = cell.load(Ordering::Acquire);
        loop {
            let remaining = current & PARTS_REMAINING_MASK;
            if current >> PART_TAG_SHIFT != Self::tag_bits(ticket) || remaining == 0 {
                tracing::error!(
                    ticket_id = ticket.id.get(),
                    "split ticket span countdown is not armed for this ticket"
                );
                return Some(TaskState::Failed);
            }
            let failed = (current & PART_FAILED_BIT) | if succeeded { 0 } else { PART_FAILED_BIT };
            let next =
                (current & !(PARTS_REMAINING_MASK | PART_FAILED_BIT)) | failed | (remaining - 1);
            match cell.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return (remaining == 1).then_some(if failed == 0 {
                        TaskState::Completed
                    } else {
                        TaskState::Failed
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }
}

impl IoPool {
    /// Store and projection spans of `ticket` when its transfer is a positional-read chain that
    /// idle workers can share: several workers, a non-mapped source, and spans aligned for ranged
    /// device writes (`PartCounters` gates `finish_ticket` / `UploadTimelineGate` signalling until
    /// every span completes).
    fn split_spans<'a>(
        ctx: &'a WorkerContext,
        ticket: &Ticket,
    ) -> Option<(&'a ExpertStore, [BundlePartSpan; 3])> {
        if ctx.num_workers < 2 || ctx.pread_cache.is_some() {
            return None;
        }
        let ExpertSource::Store(store) = &ctx.source else {
            return None;
        };
        let tensors = store.safetensors();
        if tensors.is_empty() || tensors.source().as_slice().is_some() {
            return None;
        }
        let spans = match store.bundle_part_spans(ticket.layer, ticket.expert) {
            Ok(spans) => spans,
            Err(err) => {
                tracing::debug!(
                    layer = ticket.layer.get(),
                    expert = ticket.expert.get(),
                    error = %err,
                    "Skipping split ticket path; bundle_part_spans unavailable"
                );
                return None;
            }
        };
        spans
            .iter()
            .all(|span| {
                span.len > 0
                    && span
                        .bundle_offset
                        .is_multiple_of(SLOT_RANGE_WRITE_ALIGNMENT)
                    && span.len.is_multiple_of(SLOT_RANGE_WRITE_ALIGNMENT)
            })
            .then_some((store.as_ref(), spans))
    }

    /// Splits `ticket` into its projection spans: queues all but the first for idle workers and
    /// transfers the first (plus any span the queue could not take) on this worker.
    ///
    /// Returns `false`, without side effects, when the ticket is not worth splitting.
    pub(super) fn try_split_ticket(ctx: &WorkerContext, ticket: &Ticket) -> bool {
        let Some((store, spans)) = Self::split_spans(ctx, ticket) else {
            return false;
        };
        let queue = match ticket.priority {
            Priority::High => &ctx.high_queue,
            Priority::Normal => &ctx.normal_queue,
        };
        // L188.C.3: Coalesce `up + gate + down` into one upload when sibling tickets are queued
        // (either priority), or on unmapped iOS Metal (`wgpu::Queue::write_buffer` staging-belt
        // mutex contention). When persistently mapped (e.g. Apple Metal `StorageModeShared`),
        // split lone/tail misses across idle workers via zero-copy `write_slot_range_with`.
        let coalesce = (cfg!(target_os = "ios") && !ctx.slot_pool.is_mapped())
            || !ctx.high_queue.is_empty()
            || !ctx.normal_queue.is_empty();
        if coalesce && Self::are_spans_contiguous(&spans) {
            return Self::transfer_coalesced_spans(ctx, store, ticket, &spans);
        }
        ctx.part_counters.begin(ticket, spans.len() as u64);
        let mut queued = [false; 3];
        for (span_idx, was_queued) in queued.iter_mut().enumerate().skip(1) {
            *was_queued = match queue.push(IoTask::Part {
                ticket: *ticket,
                span_idx,
            }) {
                Ok(()) => true,
                Err(unpushed_task) => {
                    tracing::trace!(
                        ticket_id = ticket.id.get(),
                        ?unpushed_task,
                        "Part queue full; executing span inline on caller worker"
                    );
                    false
                }
            };
        }
        let queued_count = queued.iter().filter(|&&was_queued| was_queued).count();
        if queued_count > 0 {
            Self::wake_idle_workers(ctx, queued_count);
        } else if Self::are_spans_contiguous(&spans) {
            let result = Self::read_and_write_contiguous_spans(ctx, store, ticket, &spans);
            for _ in 0..spans.len() {
                Self::finish_part(ctx, ticket, result);
            }
            return true;
        }
        for (span, was_queued) in spans.iter().zip(queued) {
            if !was_queued {
                let result = Self::transfer_span(ctx, store, ticket, span);
                Self::finish_part(ctx, ticket, result);
            }
        }
        true
    }

    const fn are_spans_contiguous(spans: &[BundlePartSpan; 3]) -> bool {
        spans[0].bundle_offset.saturating_add(spans[0].len) == spans[1].bundle_offset
            && spans[1].bundle_offset.saturating_add(spans[1].len) == spans[2].bundle_offset
    }

    fn read_and_write_contiguous_spans(
        ctx: &WorkerContext,
        store: &ExpertStore,
        ticket: &Ticket,
        spans: &[BundlePartSpan; 3],
    ) -> Result<(), TaskError> {
        let base_offset = spans[0].bundle_offset;
        let total_len = spans[0]
            .len
            .saturating_add(spans[1].len)
            .saturating_add(spans[2].len);
        if ctx.slot_pool.is_mapped() {
            return ctx
                .slot_pool
                .write_slot_range_with(ticket.slot, base_offset, total_len, &mut |buf| {
                    let buf_len = buf.len();
                    let mut cursor = 0usize;
                    for span in spans {
                        let next = cursor.saturating_add(span.len);
                        let dst = buf.get_mut(cursor..next).ok_or(
                            crate::error::StreamError::SlotTooSmall {
                                slot_bytes: buf_len,
                                bundle_bytes: next,
                            },
                        )?;
                        store.read_part_span(span, dst)?;
                        cursor = next;
                    }
                    Ok(())
                })
                .map_err(|err| {
                    tracing::error!(
                        layer = ticket.layer.get(),
                        expert = ticket.expert.get(),
                        error = %err,
                        "zero-copy mapped pread bundle transfer failed"
                    );
                    TaskError::LoadFailed
                });
        }
        with_pread_scratch(total_len, |buf| {
            let mut cursor = 0usize;
            for span in spans {
                let next = cursor.saturating_add(span.len);
                let dst = buf.get_mut(cursor..next).ok_or(TaskError::LoadFailed)?;
                store.read_part_span(span, dst).map_err(|err| {
                    tracing::error!(
                        layer = ticket.layer.get(),
                        expert = ticket.expert.get(),
                        projection = ?span.projection,
                        error = %err,
                        "coalesced pread bundle span read failed"
                    );
                    TaskError::LoadFailed
                })?;
                cursor = next;
            }
            ctx.slot_pool
                .write_slot_range(ticket.slot, base_offset, buf)
                .map_err(|err| {
                    tracing::error!(
                        layer = ticket.layer.get(),
                        expert = ticket.expert.get(),
                        error = %err,
                        "Failed to write coalesced gate+up+down bundle into slot"
                    );
                    TaskError::WriteFailed
                })
        })
    }

    fn transfer_coalesced_spans(
        ctx: &WorkerContext,
        store: &ExpertStore,
        ticket: &Ticket,
        spans: &[BundlePartSpan; 3],
    ) -> bool {
        ctx.part_counters.begin(ticket, 1);
        let result = Self::read_and_write_contiguous_spans(ctx, store, ticket, spans);
        Self::finish_part(ctx, ticket, result);
        true
    }

    /// Transfers span `span_idx` of a ticket split by [`Self::try_split_ticket`].
    pub(super) fn run_part_task(ctx: &WorkerContext, ticket: &Ticket, span_idx: usize) {
        let result =
            Self::split_spans(ctx, ticket).map_or(Err(TaskError::LoadFailed), |(store, spans)| {
                spans
                    .get(span_idx)
                    .map_or(Err(TaskError::LoadFailed), |span| {
                        Self::transfer_span(ctx, store, ticket, span)
                    })
            });
        Self::finish_part(ctx, ticket, result);
    }

    fn transfer_span(
        ctx: &WorkerContext,
        store: &ExpertStore,
        ticket: &Ticket,
        span: &BundlePartSpan,
    ) -> Result<(), TaskError> {
        if ctx.slot_pool.is_mapped() {
            return ctx
                .slot_pool
                .write_slot_range_with(ticket.slot, span.bundle_offset, span.len, &mut |dst| {
                    store.read_part_span(span, dst)
                })
                .map_err(|err| {
                    tracing::error!(layer = ticket.layer.get(), expert = ticket.expert.get(), projection = ?span.projection, error = %err, "zero-copy mapped pread bundle span read failed");
                    TaskError::LoadFailed
                });
        }
        with_pread_scratch(span.len, |buf| {
            store.read_part_span(span, buf).map_err(|err| {
                tracing::error!(layer = ticket.layer.get(), expert = ticket.expert.get(), projection = ?span.projection, error = %err, "pread bundle span read failed");
                TaskError::LoadFailed
            })?;
            ctx.slot_pool
                .write_slot_range(ticket.slot, span.bundle_offset, buf)
                .map_err(|err| {
                    tracing::error!(layer = ticket.layer.get(), expert = ticket.expert.get(), projection = ?span.projection, error = %err, "Failed to write pread bundle span into slot");
                    TaskError::WriteFailed
                })
        })
    }

    fn finish_part(ctx: &WorkerContext, ticket: &Ticket, result: Result<(), TaskError>) {
        if let Err(err) = result {
            tracing::warn!(ticket_id = ?ticket.id, error = ?err, "worker span transfer failed");
        }
        if let Some(state) = ctx.part_counters.finish(ticket, result.is_ok()) {
            Self::finish_ticket(ctx, ticket, state);
        }
    }

    fn wake_idle_workers(ctx: &WorkerContext, count: usize) {
        let guard = match ctx.worker_mu.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::error!("worker_mu mutex poisoned while queueing split spans: {poisoned}");
                poisoned.into_inner()
            }
        };
        if count >= ctx.num_workers {
            ctx.worker_cvar.notify_all();
        } else {
            for _ in 0..count {
                ctx.worker_cvar.notify_one();
            }
        }
        drop(guard);
    }
}

#[cfg(test)]
mod tests {
    use flm_common::{ExpertId, LayerIdx, SlotId};

    use super::{PartCounters, SLAB_CAPACITY, TaskState, Ticket};

    fn ticket(id: u64) -> Ticket {
        Ticket::new(id, LayerIdx::new(0), ExpertId::new(0), SlotId::new(0))
    }

    #[test]
    fn last_span_completes_the_ticket() {
        let counters = PartCounters::new();
        let t = ticket(41);
        counters.begin(&t, 3);
        assert_eq!(counters.finish(&t, true), None);
        assert_eq!(counters.finish(&t, true), None);
        assert_eq!(counters.finish(&t, true), Some(TaskState::Completed));
    }

    #[test]
    fn any_failed_span_fails_the_ticket() {
        let counters = PartCounters::new();
        let t = ticket(42);
        counters.begin(&t, 3);
        assert_eq!(counters.finish(&t, false), None);
        assert_eq!(counters.finish(&t, true), None);
        assert_eq!(counters.finish(&t, true), Some(TaskState::Failed));
    }

    #[test]
    fn countdown_armed_for_another_ticket_is_left_untouched() {
        let counters = PartCounters::new();
        let armed = ticket(43);
        let aliased = ticket(43 + SLAB_CAPACITY as u64);
        counters.begin(&armed, 2);
        assert_eq!(counters.finish(&aliased, true), Some(TaskState::Failed));
        assert_eq!(counters.finish(&armed, true), None);
        assert_eq!(counters.finish(&armed, true), Some(TaskState::Completed));
        assert_eq!(
            counters.finish(&armed, true),
            Some(TaskState::Failed),
            "a finished countdown must not underflow"
        );
    }

    #[test]
    fn write_slot_range_with_fills_disjoint_ranges_without_clobbering() {
        let pool = crate::VulkanSlotPool::new(2, 64).expect("host slot pool");
        let slot = SlotId::new(1);
        pool.write_slot(slot, &[0xAA; 64]).expect("seed slot");
        pool.write_slot_range_with(slot, 8, 16, &mut |dst| {
            dst.fill(0x11);
            Ok(())
        })
        .expect("range 1");
        pool.write_slot_range_with(slot, 32, 12, &mut |dst| {
            dst.fill(0x22);
            Ok(())
        })
        .expect("range 2");
        let mut out = [0u8; 64];
        pool.read_slot(slot, &mut out).expect("read slot");
        assert!(out[..8].iter().all(|&b| b == 0xAA));
        assert!(out[8..24].iter().all(|&b| b == 0x11));
        assert!(out[24..32].iter().all(|&b| b == 0xAA));
        assert!(out[32..44].iter().all(|&b| b == 0x22));
        assert!(out[44..].iter().all(|&b| b == 0xAA));
        assert!(
            pool.write_slot_range_with(pool.overflow_slot(), 0, 4, &mut |dst| {
                dst.fill(0xFF);
                Ok(())
            })
            .is_err(),
            "overflow zero slot must reject writes"
        );
        assert!(
            pool.write_slot_range_with(slot, 60, 8, &mut |dst| {
                dst.fill(0xFF);
                Ok(())
            })
            .is_err(),
            "out-of-bounds range must be rejected"
        );
    }
}

//! Background worker execution, weight transfer, and async wait implementation for [`IoPool`].

use super::{
    ExpertSource, IoPool, PreadBundleCache, Result, SlotPool, StreamError, TaskError, TaskState,
    Ticket, TicketSlab, TicketSlot, WATERMARK_POLL_INTERVAL, WorkerContext,
    parts::{IoTask, with_pread_scratch},
};

/// Bounded wait timeout (`1 ms`) for `wait_tickets` Condvar parking as defense-in-depth.
const WAITER_PARK_TIMEOUT_MS: u64 = 1;

/// Maximum inline tickets processed before yielding to the host event loop on single-threaded runtimes.
///
/// Matches a full MoE layer (`top_k = 8`) so all demand misses for one layer finish in a single
/// Worker microtask while large prefetch batches still yield cooperatively for cancel/pause signals.
const INLINE_YIELD_BATCH_TICKETS: usize = 8;

struct LiveWorkerGuard<'a>(&'a WorkerContext);

impl Drop for LiveWorkerGuard<'_> {
    fn drop(&mut self) {
        self.0
            .live_workers
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        let submit_lock = match self.0.submitter_mu.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.0.submitter_cvar.notify_all();
        drop(submit_lock);
        let wait_lock = match self.0.waiter_mu.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.0.waiter_cvar.notify_all();
        drop(wait_lock);
    }
}

impl IoPool {
    async fn wait_tickets_inline_async(
        &self,
        tickets: &[Ticket],
        start: flm_common::Clock,
    ) -> Result<(u64, u64)> {
        let below = self
            .below_watermark
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut first_err = None;

        for (idx, ticket) in tickets.iter().enumerate() {
            let slot = TicketSlab::slot(ticket);
            let cur_state = self.slab.get(slot);
            if cur_state == TaskState::Empty {
                return Err(StreamError::TicketEvicted {
                    ticket_id: ticket.id.get(),
                });
            }
            if cur_state == TaskState::Completed {
                continue;
            }
            if idx > 0 && idx.is_multiple_of(INLINE_YIELD_BATCH_TICKETS) {
                flm_common::yield_to_event_loop().await;
            }

            let write_res = Self::execute_task_transfer_with_cache(
                &self.source,
                self.slot_pool.as_ref(),
                ticket,
                below,
                self.pread_cache.as_deref(),
            );

            if let Err(task_err) = write_res {
                first_err.get_or_insert_with(|| {
                    StreamError::IoTask(format!(
                        "IO task failed for ticket {}: {task_err:?}",
                        ticket.id.get()
                    ))
                });
            }
        }

        for ticket in tickets {
            let state = if first_err.is_none() {
                TaskState::Completed
            } else {
                TaskState::Failed
            };
            self.slab.set(TicketSlab::slot(ticket), state);
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        Ok(self.transfer_stats(start, tickets.len()))
    }

    /// Asynchronously wait until all specified tickets have completed without blocking the current OS thread (`L67.1.1`).
    ///
    /// Returns `(elapsed_nanos, bytes_transferred)`.
    ///
    /// # Errors
    /// Returns `StreamError` if synchronization fails or an I/O task encountered an error.
    pub async fn wait_tickets_async(&self, tickets: &[Ticket]) -> Result<(u64, u64)> {
        if tickets.is_empty() {
            return Ok((0, 0));
        }
        self.call_log
            .push(&crate::timeline_gate::IoPoolCall::WaitTicketsAsync {
                ticket_count: tickets.len(),
            });

        let start = flm_common::Clock::now();

        if self.workers.is_empty() {
            return self.wait_tickets_inline_async(tickets, start).await;
        }

        let mut first_error: Option<StreamError> = None;
        for ticket in tickets {
            let slot = TicketSlab::slot(ticket);
            loop {
                let state = self.slab.get(slot);
                match state {
                    TaskState::Pending => {
                        if self.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                            return Err(StreamError::IoTask(
                                "IO pool shut down during wait".to_owned(),
                            ));
                        }
                        flm_common::yield_to_event_loop().await;
                    }
                    TaskState::Completed => {
                        break;
                    }
                    TaskState::Failed => {
                        self.slab.set(slot, TaskState::Empty);
                        first_error.get_or_insert_with(|| {
                            StreamError::IoTask(format!(
                                "IO task failed for ticket {}",
                                ticket.id.get()
                            ))
                        });
                        break;
                    }
                    TaskState::Empty => {
                        return Err(StreamError::TicketEvicted {
                            ticket_id: ticket.id.get(),
                        });
                    }
                }
            }
        }

        if let Some(err) = first_error {
            return Err(err);
        }

        Ok(self.transfer_stats(start, tickets.len()))
    }

    fn wait_tickets_inline(
        &self,
        tickets: &[Ticket],
        start: flm_common::Clock,
    ) -> Result<(u64, u64)> {
        let below = self
            .below_watermark
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut first_err = None;

        for ticket in tickets {
            let slot = TicketSlab::slot(ticket);
            let cur_state = self.slab.get(slot);
            if cur_state == TaskState::Empty {
                return Err(StreamError::TicketEvicted {
                    ticket_id: ticket.id.get(),
                });
            }
            if cur_state == TaskState::Completed {
                continue;
            }
            let write_res = Self::execute_task_transfer_with_cache(
                &self.source,
                self.slot_pool.as_ref(),
                ticket,
                below,
                self.pread_cache.as_deref(),
            );
            if let Err(_task_err) = write_res {
                first_err.get_or_insert_with(|| {
                    StreamError::IoTask(format!("IO task failed for ticket {}", ticket.id.get()))
                });
            }
        }

        for ticket in tickets {
            let state = if first_err.is_none() {
                TaskState::Completed
            } else {
                TaskState::Failed
            };
            self.slab.set(TicketSlab::slot(ticket), state);
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(self.transfer_stats(start, tickets.len()))
    }

    fn park_waiter_on_pending_slot(&self, slot: TicketSlot) -> Result<()> {
        let should_notify = {
            let lock = self.waiter_mu.lock().map_err(|err| {
                tracing::error!("waiter_mu mutex poisoned: {err}");
                StreamError::IoTask(format!("Mutex poisoned: {err}"))
            })?;
            self.parked_waiters
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.slab.get(slot) == TaskState::Pending {
                if self.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                    drop(lock);
                    self.parked_waiters
                        .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    return Err(StreamError::IoTask(
                        "IO pool shut down during wait".to_owned(),
                    ));
                }
                let wait_res = self.waiter_cvar.wait_timeout(
                    lock,
                    std::time::Duration::from_millis(WAITER_PARK_TIMEOUT_MS),
                );
                self.parked_waiters
                    .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                let (guard_after_wait, timeout_res) = wait_res.map_err(|err| {
                    tracing::error!("waiter_cvar wait_timeout poisoned: {err}");
                    StreamError::IoTask(format!("waiter_cvar wait_timeout poisoned: {err}"))
                })?;
                drop(guard_after_wait);
                std::hint::black_box(&timeout_res);
                self.slab.get(slot) == TaskState::Pending
            } else {
                drop(lock);
                self.parked_waiters
                    .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                false
            }
        };
        if should_notify {
            self.notify_worker_all()?;
        }
        Ok(())
    }

    /// Block the caller until the requested tickets are completed by worker threads.
    ///
    /// Returns `(elapsed_nanos, bytes_transferred)`.
    ///
    /// # Errors
    /// Returns `StreamError` if synchronization fails or an I/O task encountered an error.
    pub fn wait_tickets(&self, tickets: &[Ticket]) -> Result<(u64, u64)> {
        if tickets.is_empty() {
            return Ok((0, 0));
        }
        self.call_log
            .push(&crate::timeline_gate::IoPoolCall::WaitTickets {
                ticket_count: tickets.len(),
            });

        let start = flm_common::Clock::now();

        if self.workers.is_empty() {
            return self.wait_tickets_inline(tickets, start);
        }

        let mut first_error: Option<StreamError> = None;
        for ticket in tickets {
            let slot = TicketSlab::slot(ticket);
            loop {
                match self.slab.get(slot) {
                    TaskState::Pending => self.park_waiter_on_pending_slot(slot)?,
                    TaskState::Completed => break,
                    TaskState::Failed => {
                        self.slab.set(slot, TaskState::Empty);
                        first_error.get_or_insert_with(|| {
                            StreamError::IoTask(format!(
                                "IO task failed for ticket {}",
                                ticket.id.get()
                            ))
                        });
                        break;
                    }
                    TaskState::Empty => {
                        return Err(StreamError::TicketEvicted {
                            ticket_id: ticket.id.get(),
                        });
                    }
                }
            }
        }

        if let Some(err) = first_error {
            return Err(err);
        }
        Ok(self.transfer_stats(start, tickets.len()))
    }

    fn transfer_stats(&self, start: flm_common::Clock, count: usize) -> (u64, u64) {
        let elapsed_nanos = match u64::try_from(start.elapsed().as_nanos()) {
            Ok(v) => v,
            Err(e) => {
                tracing::error!("elapsed nanos overflow: {e}");
                u64::MAX
            }
        };
        (elapsed_nanos, (count * self.slot_pool.slot_bytes()) as u64)
    }

    /// Positional-read slot transfer for stores backed by `FilePreadSource` (`L165.E.2`).
    ///
    /// Reads the up-first bundle into a reusable thread-local scratch buffer via
    /// [`crate::ExpertStore::read_bundle_dynamic`] and writes it into the slot.
    fn transfer_bundle_via_pread(
        store: &crate::ExpertStore,
        slot_pool: &dyn SlotPool,
        ticket: &Ticket,
    ) -> std::result::Result<(), TaskError> {
        if slot_pool.is_mapped() {
            return slot_pool
                .write_slot_with(ticket.slot, slot_pool.slot_bytes(), &mut |dest| {
                    let _written = store.read_bundle_dynamic(ticket.layer, ticket.expert, dest)?;
                    Ok(())
                })
                .map(|_written| ())
                .map_err(|e| {
                    tracing::error!(
                        layer = ticket.layer.get(),
                        expert = ticket.expert.get(),
                        error = %e,
                        "zero-copy mapped pread bundle read failed"
                    );
                    TaskError::LoadFailed
                });
        }
        with_pread_scratch(slot_pool.slot_bytes(), |scratch| {
            let written = store
                .read_bundle_dynamic(ticket.layer, ticket.expert, scratch)
                .map_err(|e| {
                    tracing::error!(
                        layer = ticket.layer.get(),
                        expert = ticket.expert.get(),
                        error = %e,
                        "pread bundle read failed"
                    );
                    TaskError::LoadFailed
                })?;
            let data = scratch.get(..written).ok_or_else(|| {
                tracing::error!(written, "pread bundle exceeded scratch buffer");
                TaskError::LoadFailed
            })?;
            slot_pool.write_slot(ticket.slot, data).map_err(|e| {
                tracing::error!(
                    layer = ticket.layer.get(),
                    expert = ticket.expert.get(),
                    error = %e,
                    "Failed to write pread bundle into slot"
                );
                TaskError::WriteFailed
            })
        })
    }

    /// Execute the weight transfer, consulting `pread_cache` when set on non-mapped sources.
    pub(super) fn execute_task_transfer_with_cache(
        source: &ExpertSource,
        slot_pool: &dyn SlotPool,
        ticket: &Ticket,
        below_watermark: bool,
        pread_cache: Option<&std::sync::Mutex<PreadBundleCache>>,
    ) -> std::result::Result<(), TaskError> {
        match source {
            ExpertSource::Store(store) => match store.bundle(ticket.layer, ticket.expert) {
                Ok(bundle) => match slot_pool.write_slot_bundle(ticket.slot, &bundle) {
                    Ok(bytes_written) => {
                        if bytes_written == 0 {
                            tracing::warn!(
                                "Wrote 0 bytes for layer {} expert {}",
                                ticket.layer.get(),
                                ticket.expert.get()
                            );
                        }
                        if below_watermark {
                            store.advise_expert(
                                ticket.layer,
                                ticket.expert,
                                flm_safetensors::Advice::DontNeed,
                            );
                        }
                        Ok(())
                    }
                    Err(e) => {
                        tracing::error!(
                            "Failed to write slot bundle for layer {} expert {}: {e}",
                            ticket.layer.get(),
                            ticket.expert.get()
                        );
                        Err(TaskError::WriteFailed)
                    }
                },
                Err(e) => {
                    if store.safetensors().is_empty() {
                        return Ok(());
                    }
                    if store.safetensors().source().as_slice().is_none() {
                        tracing::debug!(
                            layer = ticket.layer.get(),
                            expert = ticket.expert.get(),
                            error = %e,
                            "zero-copy bundle unavailable on non-mapped source; using pread"
                        );
                        if let Some(cache_mu) = pread_cache {
                            let mut cache = match cache_mu.lock() {
                                Ok(guard) => guard,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                            return cache.transfer_or_populate(store, slot_pool, ticket);
                        }
                        return Self::transfer_bundle_via_pread(store, slot_pool, ticket);
                    }
                    tracing::error!(
                        "Failed to load bundle for layer {} expert {}: {e}",
                        ticket.layer.get(),
                        ticket.expert.get()
                    );
                    Err(TaskError::LoadFailed)
                }
            },
            ExpertSource::DirectIo(direct_io) => {
                match direct_io.transfer_expert_to_slot(slot_pool, ticket) {
                    Ok(bytes_written) => {
                        if bytes_written == 0 {
                            tracing::warn!(
                                "Wrote 0 bytes for layer {} expert {}",
                                ticket.layer.get(),
                                ticket.expert.get()
                            );
                        }
                        Ok(())
                    }
                    Err(e) => {
                        tracing::error!(
                            "Failed direct I/O transfer for layer {} expert {}: {e}",
                            ticket.layer.get(),
                            ticket.expert.get()
                        );
                        Err(TaskError::LoadFailed)
                    }
                }
            }
        }
    }

    fn park_worker_until_notified(ctx: &WorkerContext) {
        let lock = match ctx.worker_mu.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::error!("worker_mu mutex poisoned in worker_loop: {poisoned}");
                poisoned.into_inner()
            }
        };
        if ctx.high_queue.is_empty()
            && ctx.normal_queue.is_empty()
            && !ctx.shutdown.load(std::sync::atomic::Ordering::Relaxed)
        {
            match ctx.worker_cvar.wait(lock) {
                Ok(guard_after_wait) => drop(guard_after_wait),
                Err(poisoned) => {
                    tracing::error!("worker_cvar wait poisoned in worker_loop: {poisoned}");
                    drop(poisoned.into_inner());
                }
            }
        } else {
            drop(lock);
        }
    }

    /// Background worker loop consuming tasks from the priority queues.
    pub(super) fn worker_loop(ctx: &WorkerContext) {
        let _live_guard = LiveWorkerGuard(ctx);
        let mut processed_tasks = 0u64;

        loop {
            let task_opt = ctx.high_queue.pop().or_else(|| ctx.normal_queue.pop());

            let Some(task) = task_opt else {
                if ctx.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                Self::park_worker_until_notified(ctx);
                continue;
            };

            // Wake up blocked submitters waiting on backpressure.
            if ctx
                .parked_submitters
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0
            {
                let submitter_guard = match ctx.submitter_mu.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => {
                        tracing::error!("submitter_mu mutex poisoned in worker_loop: {poisoned}");
                        poisoned.into_inner()
                    }
                };
                ctx.submitter_cvar.notify_one();
                drop(submitter_guard);
            }

            processed_tasks = processed_tasks.wrapping_add(1);
            if processed_tasks.is_multiple_of(WATERMARK_POLL_INTERVAL) {
                let avail_low = match ctx.probe.is_below_watermark() {
                    Ok(below) => below,
                    Err(err) => {
                        tracing::warn!("Failed to poll memory watermark in worker_loop: {err}");
                        false
                    }
                };
                ctx.below_watermark
                    .store(avail_low, std::sync::atomic::Ordering::Relaxed);
            }

            let ticket = match task {
                IoTask::Whole(ticket) => ticket,
                IoTask::Part { ticket, span_idx } => {
                    Self::run_part_task(ctx, &ticket, span_idx);
                    continue;
                }
            };
            if Self::try_split_ticket(ctx, &ticket) {
                continue;
            }

            let write_res = Self::execute_task_transfer_with_cache(
                &ctx.source,
                ctx.slot_pool.as_ref(),
                &ticket,
                ctx.below_watermark
                    .load(std::sync::atomic::Ordering::Relaxed),
                ctx.pread_cache.as_deref(),
            );

            let new_state = match write_res {
                Ok(()) => TaskState::Completed,
                Err(err) => {
                    tracing::warn!(ticket_id = ?ticket.id, error = ?err, "worker task transfer failed");
                    TaskState::Failed
                }
            };
            Self::finish_ticket(ctx, &ticket, new_state);
        }
    }

    /// Non-blockingly poll the completion status of `ticket` without parking or recording a
    /// `WaitTickets` call (`L174.C.1`).
    ///
    /// Returns `None` while the ticket is still [`TaskState::Pending`], `Some(Ok(()))` once
    /// [`TaskState::Completed`], or `Some(Err(err))` if the transfer failed or the ticket was evicted.
    #[must_use]
    pub fn try_poll_ticket(&self, ticket: Ticket) -> Option<Result<()>> {
        let slot = TicketSlab::slot(&ticket);
        match self.slab.get(slot) {
            TaskState::Completed => Some(Ok(())),
            TaskState::Failed => {
                self.slab.set(slot, TaskState::Empty);
                Some(Err(StreamError::IoTask(format!(
                    "IO task failed for ticket {}",
                    ticket.id.get()
                ))))
            }
            TaskState::Pending => None,
            TaskState::Empty => Some(Err(StreamError::TicketEvicted {
                ticket_id: ticket.id.get(),
            })),
        }
    }

    /// Attach an [`crate::timeline_gate::UploadTimelineGate`] target to already-submitted
    /// `Priority::Normal` lookahead prefetch tickets (`timeline_signal == 0`) via a `SeqCst`
    /// Dekker rendezvous with `Self::finish_ticket` (`L174.C.1`).
    ///
    /// Reuses `existing_target` when that batch is still pending in `timeline_tracker`, or
    /// allocates a fresh monotonic timeline target otherwise, so un-routed prefetches never
    /// allocate timeline targets while routed in-flight prefetches gate GPU MoE execution cleanly
    /// with zero `wait_tickets` host stalls.
    ///
    /// # Errors
    /// Returns [`StreamError`] if registering a new timeline batch fails.
    pub fn attach_timeline_to_deferred_tickets(
        &self,
        deferred_tickets: &[Ticket],
        existing_target: Option<u64>,
    ) -> Result<u64> {
        if deferred_tickets.is_empty() {
            return Ok(existing_target.unwrap_or(0));
        }
        let Some(gate) = self.upload_gate() else {
            return Ok(0);
        };
        let reused_target = {
            let mut tr = self.timeline_tracker.lock().unwrap_or_else(|poison| {
                tracing::warn!(error = %poison, "timeline_tracker mutex poisoned in attach_timeline_to_deferred_tickets; recovering");
                poison.into_inner()
            });
            if let Some(existing) = existing_target
                && existing > 0
                && let Some(rem) = tr.pending_tickets.get_mut(&existing)
            {
                *rem = rem.saturating_add(deferred_tickets.len());
                Some(existing)
            } else {
                None
            }
        };
        let target = if let Some(existing) = reused_target {
            existing
        } else {
            let fresh = gate.next_target_value();
            gate.register_batch(fresh, 1)?;
            let mut tr = self.timeline_tracker.lock().unwrap_or_else(|poison| {
                tracing::warn!(error = %poison, "timeline_tracker mutex poisoned in attach_timeline_to_deferred_tickets; recovering");
                poison.into_inner()
            });
            tr.pending_tickets.insert(fresh, deferred_tickets.len());
            tr.last_allocated_target = fresh;
            drop(tr);
            fresh
        };

        if self.workers.is_empty() {
            let below = self
                .below_watermark
                .load(std::sync::atomic::Ordering::Relaxed);
            for &ticket in deferred_tickets {
                let slot = TicketSlab::slot(&ticket);
                let final_state = if self.slab.get(slot) == TaskState::Pending {
                    let state = match Self::execute_task_transfer_with_cache(
                        &self.source,
                        self.slot_pool.as_ref(),
                        &ticket,
                        below,
                        self.pread_cache.as_deref(),
                    ) {
                        Ok(()) => TaskState::Completed,
                        Err(err) => {
                            tracing::warn!(
                                ?err,
                                "execute_task_transfer_with_cache failed in inline deferred attach"
                            );
                            TaskState::Failed
                        }
                    };
                    self.slab.set(slot, state);
                    state
                } else {
                    self.slab.get(slot)
                };
                if final_state == TaskState::Completed {
                    Self::notify_timeline_ticket_landed(
                        &self.timeline_tracker,
                        &self.upload_gate,
                        target,
                    );
                } else {
                    Self::abort_timeline_ticket(&self.timeline_tracker, &self.upload_gate, target);
                }
            }
            return Ok(target);
        }

        for &ticket in deferred_tickets {
            let slot = TicketSlab::slot(&ticket);
            self.slab.set_deferred_timeline_signal(slot, target);
            let cur_state = self.slab.get(slot);
            if cur_state != TaskState::Pending {
                let claimed = self.slab.take_deferred_timeline_signal(slot);
                if claimed != 0 {
                    if cur_state == TaskState::Completed {
                        Self::notify_timeline_ticket_landed(
                            &self.timeline_tracker,
                            &self.upload_gate,
                            claimed,
                        );
                    } else {
                        Self::abort_timeline_ticket(
                            &self.timeline_tracker,
                            &self.upload_gate,
                            claimed,
                        );
                    }
                }
            }
        }
        Ok(target)
    }

    /// Publishes the final `state` of `ticket`, signals its timeline value on success (or aborts
    /// the timeline batch on failure), and wakes waiters.
    pub(super) fn finish_ticket(ctx: &WorkerContext, ticket: &Ticket, state: TaskState) {
        let slot = TicketSlab::slot(ticket);
        ctx.slab.set(slot, state);
        let deferred_signal = ctx.slab.take_deferred_timeline_signal(slot);
        if state == TaskState::Completed {
            Self::notify_timeline_ticket_landed(
                &ctx.timeline_tracker,
                &ctx.upload_gate,
                ticket.timeline_signal,
            );
            if deferred_signal != 0 {
                Self::notify_timeline_ticket_landed(
                    &ctx.timeline_tracker,
                    &ctx.upload_gate,
                    deferred_signal,
                );
            }
        } else {
            Self::abort_timeline_ticket(
                &ctx.timeline_tracker,
                &ctx.upload_gate,
                ticket.timeline_signal,
            );
            if deferred_signal != 0 {
                Self::abort_timeline_ticket(
                    &ctx.timeline_tracker,
                    &ctx.upload_gate,
                    deferred_signal,
                );
            }
        }
        if ctx.parked_waiters.load(std::sync::atomic::Ordering::SeqCst) > 0 {
            let waiter_guard = match ctx.waiter_mu.lock() {
                Ok(guard) => guard,
                Err(poisoned) => {
                    tracing::error!("waiter_mu mutex poisoned in worker_loop: {poisoned}");
                    poisoned.into_inner()
                }
            };
            ctx.waiter_cvar.notify_all();
            drop(waiter_guard);
        }
    }
    /// Signal the `IoPool` to stop accepting new submissions and wake all parked workers/waiters.
    pub fn request_shutdown(&self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.worker_cvar.notify_all();
        self.submitter_cvar.notify_all();
        self.waiter_cvar.notify_all();
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        self.request_shutdown();

        for handle_opt in &mut self.workers {
            if let Some(handle) = handle_opt.take()
                && let Err(e) = handle.join()
            {
                tracing::error!("IO worker thread panicked during join: {e:?}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_common::{ExpertId, LayerIdx, SlotId};

    use super::IoPool;
    use crate::{
        residency::{Priority, Ticket, TicketId},
        slots::VulkanSlotPool,
        store::ExpertStore,
        timeline_gate::IoPoolCall,
    };

    #[test]
    fn test_l174_b2_call_log_bounded_ring_over_10000_rounds_and_l100_compat() {
        const EMPTY_HEADER: &[u8; 8] = b"{}      ";
        let mut image = (EMPTY_HEADER.len() as u64).to_le_bytes().to_vec();
        image.extend_from_slice(EMPTY_HEADER);
        let safetensors =
            flm_safetensors::SafeTensors::from_bytes(&image).expect("empty safetensors parses");
        let store = Arc::new(ExpertStore::new(Arc::new(safetensors)));
        let slot_pool: Arc<dyn crate::slots::SlotPool> =
            Arc::new(VulkanSlotPool::new_host(8, 64).expect("host slot pool"));
        let pool = IoPool::new(store, slot_pool, 0);

        pool.clear_call_log();
        assert_eq!(pool.call_log().len(), 0);

        for round in 1..=10_000u64 {
            let ticket = Ticket {
                id: TicketId::new(round),
                layer: LayerIdx::new(0),
                expert: ExpertId::new(0),
                slot: SlotId::new(0),
                priority: Priority::High,
                timeline_signal: 0,
            };
            let batch = [ticket];
            pool.submit_batch(&batch).expect("submit_batch");
            let (_nanos, _bytes) = pool.wait_tickets(&batch).expect("wait_tickets");
        }

        let log = pool.call_log();
        assert!(
            log.len() <= 256,
            "IoPool::call_log must remain bounded <= 256 entries after 10,000 submit+wait rounds, got {}",
            log.len()
        );
        assert_eq!(log.len(), 256);
        assert_eq!(
            log.last(),
            Some(&IoPoolCall::WaitTickets { ticket_count: 1 })
        );

        pool.clear_call_log();
        assert!(
            pool.call_log().is_empty(),
            "clear_call_log must reset visible log entries"
        );

        let ticket = Ticket {
            id: TicketId::new(20_001),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(0),
            slot: SlotId::new(0),
            priority: Priority::Normal,
            timeline_signal: 0,
        };
        let batch = [ticket, ticket];
        pool.submit_batch(&batch).expect("submit_batch 2");
        let (_nanos, _bytes) = pool.wait_tickets(&batch).expect("wait_tickets 2");
        assert_eq!(
            pool.call_log(),
            vec![
                IoPoolCall::SubmitBatch { ticket_count: 2 },
                IoPoolCall::WaitTickets { ticket_count: 2 },
            ]
        );
    }
}

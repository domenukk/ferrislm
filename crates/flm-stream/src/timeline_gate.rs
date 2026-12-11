//! Host-to-device timeline semaphore gating for asynchronous expert uploads (`L100.C.4`).

#[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
use std::sync::Arc;
use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::error::{Result, StreamError};

/// Recorded method call in [`crate::io::IoPool`] for test auditing and verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoPoolCall {
    /// Blocking wait on tickets completion.
    WaitTickets {
        /// Number of tickets waited on.
        ticket_count: usize,
    },
    /// Asynchronous wait on tickets completion.
    WaitTicketsAsync {
        /// Number of tickets awaited.
        ticket_count: usize,
    },
    /// Submission of a batch of tickets.
    SubmitBatch {
        /// Number of tickets submitted.
        ticket_count: usize,
    },
}

#[derive(Debug)]
struct TimelineFrontierState {
    pending_counts: HashMap<u64, usize>,
    ready_targets: std::collections::BTreeSet<u64>,
    aborted_targets: std::collections::BTreeSet<u64>,
    next_signal_target: u64,
}

impl TimelineFrontierState {
    fn new() -> Self {
        Self {
            pending_counts: HashMap::new(),
            ready_targets: std::collections::BTreeSet::new(),
            aborted_targets: std::collections::BTreeSet::new(),
            next_signal_target: 1,
        }
    }

    fn earliest_aborted(&self) -> u64 {
        match self.aborted_targets.iter().next() {
            Some(&val) => val,
            None => 0,
        }
    }

    fn drain_contiguous_ready(&mut self) -> Option<u64> {
        let mut highest_ready = None;
        loop {
            let next = self.next_signal_target;
            if self.aborted_targets.contains(&next) || !self.ready_targets.remove(&next) {
                break;
            }
            highest_ready = Some(next);
            self.next_signal_target = next.saturating_add(1);
        }
        highest_ready
    }
}

/// Host-to-device timeline semaphore gate for expert bundle uploads (`L100.C.4`).
///
/// Gates GPU missing-half MoE dispatch execution on host bundle memcpy completion
/// via a Vulkan timeline semaphore without blocking the CPU decode driver thread.
#[derive(Debug)]
pub struct UploadTimelineGate {
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "vulkan")]
    semaphore: Option<Arc<gpu_compute::vulkan::TimelineSemaphore>>,
    frontier: Mutex<TimelineFrontierState>,
    target_allocator: AtomicU64,
    current_value: AtomicU64,
    aborted_target: AtomicU64,
}

impl UploadTimelineGate {
    /// Initial counter value for timeline semaphore gate.
    pub const INITIAL_VALUE: u64 = 0;

    /// Create a new timeline gate wrapping a Vulkan [`gpu_compute::vulkan::TimelineSemaphore`].
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "vulkan")]
    #[must_use]
    pub fn new(semaphore: Arc<gpu_compute::vulkan::TimelineSemaphore>) -> Self {
        Self {
            semaphore: Some(semaphore),
            frontier: Mutex::new(TimelineFrontierState::new()),
            target_allocator: AtomicU64::new(Self::INITIAL_VALUE),
            current_value: AtomicU64::new(Self::INITIAL_VALUE),
            aborted_target: AtomicU64::new(0),
        }
    }

    /// Create a host-only timeline gate for unit verification (`L100.C.4`).
    #[must_use]
    pub fn new_host() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            #[cfg(feature = "vulkan")]
            semaphore: None,
            frontier: Mutex::new(TimelineFrontierState::new()),
            target_allocator: AtomicU64::new(Self::INITIAL_VALUE),
            current_value: AtomicU64::new(Self::INITIAL_VALUE),
            aborted_target: AtomicU64::new(0),
        }
    }

    /// Allocate the next monotonically increasing timeline target value.
    #[must_use]
    pub fn next_target_value(&self) -> u64 {
        self.target_allocator.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Register a batch of tickets that must complete before signaling `target_value`.
    ///
    /// # Errors
    /// Returns [`StreamError::IoTask`] if the frontier mutex is poisoned.
    pub fn register_batch(&self, target_value: u64, count: usize) -> Result<()> {
        let mut guard = self.frontier.lock().map_err(|e| {
            StreamError::IoTask(format!(
                "UploadTimelineGate mutex poisoned in register_batch: {e}"
            ))
        })?;
        guard.aborted_targets.remove(&target_value);
        guard.ready_targets.remove(&target_value);
        guard.pending_counts.insert(target_value, count);
        self.aborted_target
            .store(guard.earliest_aborted(), Ordering::Release);
        drop(guard);
        Ok(())
    }

    /// Record that a ticket associated with `target_value` failed transfer so the gate must NOT
    /// advance onto uninitialized slot memory until explicitly released via [`Self::release_aborted_gpu_wait`].
    pub fn on_batch_aborted(&self, target_value: u64) {
        if target_value == 0 {
            return;
        }
        let mut guard = match self.frontier.lock() {
            Ok(g) => g,
            Err(poison) => {
                tracing::warn!(
                    error = %poison,
                    "frontier mutex poisoned in on_batch_aborted; recovering"
                );
                poison.into_inner()
            }
        };
        guard.pending_counts.remove(&target_value);
        guard.ready_targets.remove(&target_value);
        if target_value >= guard.next_signal_target {
            guard.aborted_targets.insert(target_value);
        }
        self.aborted_target
            .store(guard.earliest_aborted(), Ordering::Release);
    }

    /// Returns the earliest aborted timeline batch target, or `0` when all batches succeeded.
    #[must_use]
    pub fn aborted_target(&self) -> u64 {
        self.aborted_target.load(Ordering::Acquire)
    }

    #[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
    fn signal_vulkan_semaphore(&self, signal_val: u64) -> Result<()> {
        if let Some(sem) = &self.semaphore {
            sem.signal(signal_val).map_err(|e| {
                StreamError::IoTask(format!(
                    "Failed to signal timeline semaphore at {signal_val}: {e}"
                ))
            })?;
        }
        Ok(())
    }

    /// Callback invoked when a ticket associated with `target_value` lands in the slot pool.
    ///
    /// If this was the last ticket remaining in the batch and no earlier batch is still pending or
    /// aborted, signals the timeline semaphore from the host thread (`vkSignalSemaphore`).
    ///
    /// # Errors
    /// Returns [`StreamError::IoTask`] if signaling or mutex locking fails.
    pub fn on_ticket_landed(&self, target_value: u64) -> Result<bool> {
        if target_value == 0 {
            return Ok(false);
        }
        let signal_to = {
            let mut guard = self.frontier.lock().map_err(|e| {
                StreamError::IoTask(format!(
                    "UploadTimelineGate mutex poisoned in on_ticket_landed: {e}"
                ))
            })?;
            if guard.aborted_targets.contains(&target_value) {
                return Ok(false);
            }
            let batch_completed = match guard.pending_counts.get_mut(&target_value) {
                Some(count) => {
                    if *count > 1 {
                        *count -= 1;
                        false
                    } else {
                        guard.pending_counts.remove(&target_value);
                        true
                    }
                }
                None => false,
            };
            if batch_completed && target_value >= guard.next_signal_target {
                guard.ready_targets.insert(target_value);
            }
            guard.drain_contiguous_ready()
        };

        if let Some(val) = signal_to {
            #[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
            self.signal_vulkan_semaphore(val)?;
            self.current_value.fetch_max(val, Ordering::AcqRel);
            return Ok(true);
        }
        Ok(false)
    }

    /// Force-advance a Vulkan timeline semaphore up to `target_value` during error recovery after
    /// zero-filling any failed slots so an already-submitted `vkQueueSubmit` does not hang teardown,
    /// and unblock contiguous subsequent batches that landed after `target_value`.
    pub fn release_aborted_gpu_wait(&self, target_value: u64) {
        if target_value == 0 {
            return;
        }
        let signal_val = {
            let mut guard = match self.frontier.lock() {
                Ok(g) => g,
                Err(poison) => {
                    tracing::warn!(
                        error = %poison,
                        "frontier mutex poisoned in release_aborted_gpu_wait; recovering"
                    );
                    poison.into_inner()
                }
            };
            guard.pending_counts.retain(|&k, _| k > target_value);
            guard.ready_targets.retain(|&k| k > target_value);
            guard.aborted_targets.retain(|&k| k > target_value);
            if guard.next_signal_target <= target_value {
                guard.next_signal_target = target_value.saturating_add(1);
            }
            let drained = guard.drain_contiguous_ready();
            self.aborted_target
                .store(guard.earliest_aborted(), Ordering::Release);
            drop(guard);
            drained.map_or(target_value, |d| d.max(target_value))
        };
        if signal_val > self.current_value() {
            #[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
            if let Err(err) = self.signal_vulkan_semaphore(signal_val) {
                tracing::warn!(
                    error = %err,
                    signal_val,
                    "Failed to release aborted Vulkan timeline semaphore"
                );
                return;
            }
            self.current_value.fetch_max(signal_val, Ordering::AcqRel);
        }
    }

    /// Returns the raw Vulkan semaphore handle as a `u64`.
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "vulkan")]
    #[must_use]
    pub fn raw_handle(&self) -> u64 {
        self.semaphore.as_ref().map_or(0, |s| s.raw_handle())
    }

    /// Returns the raw Vulkan semaphore handle as a `u64`.
    #[cfg(any(target_arch = "wasm32", not(feature = "vulkan")))]
    #[must_use]
    pub const fn raw_handle(&self) -> u64 {
        0
    }

    /// Returns a reference to the inner timeline semaphore, if backed by Vulkan.
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "vulkan")]
    #[must_use]
    pub const fn semaphore(&self) -> Option<&Arc<gpu_compute::vulkan::TimelineSemaphore>> {
        self.semaphore.as_ref()
    }

    /// Queries the current counter value of this timeline semaphore.
    #[must_use]
    pub fn current_value(&self) -> u64 {
        self.current_value.load(Ordering::Acquire)
    }
}

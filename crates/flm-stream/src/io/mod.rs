//! Asynchronous I/O worker pool for expert weight transfers.
//!
//! Spawns background worker threads (default 4) performing direct `memcpy` from
//! memory-mapped safetensors slices into persistently-mapped GPU slots.
//! All OS page faults occur on these worker threads, keeping the engine thread stutter-free.
//!
//! # Concurrency and Lock-Free Submission
//! The ticket submission path is lock-free via `crossbeam_queue::ArrayQueue`.
//! Submitting threads only fall back to a `Condvar` park when the queues hit their backpressure limits.
//!
//! Ticket completion state is tracked in a pre-allocated lock-free slab of atomics. The hot
//! success and failure paths allocate 0 bytes on the heap. Worker threads use a purely parking `worker_cvar`
//! when queues are completely empty. Waiters use a `waiter_cvar` to sleep while tickets are pending.

use std::{
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
};

pub use crate::direct_io::{AlignedPageBuffer, DirectIoMode, DirectIoReader, PAGE_ALIGNMENT};
use crate::{
    error::{Result, StreamError},
    residency::{Priority, Ticket},
    slots::SlotPool,
    store::ExpertStore,
};

mod bundle_cache;
mod parts;
mod slab;
use bundle_cache::PreadBundleCache;
pub use bundle_cache::{
    PreadBundleCacheStats, WASM32_AVAIL_CACHE_DIVISOR, WASM32_MAX_BUNDLE_CACHE_BYTES,
    compute_bundle_cache_entries,
};
pub use parts::io_worker_count;
use parts::{IoTask, PartCounters};
pub use slab::{CALL_LOG_RING_CAPACITY, TaskState, TicketSlot};
use slab::{CallLogRing, SLAB_CAPACITY, TicketSlab};

/// Backing source for expert weights in the I/O pool (`L71.A.1`).
#[derive(Debug, Clone)]
pub enum ExpertSource {
    /// Zero-copy memory-mapped safetensors store.
    Store(Arc<ExpertStore>),
    /// Platform Direct I/O unbuffered file reader.
    DirectIo(Arc<DirectIoReader>),
}

impl From<Arc<ExpertStore>> for ExpertSource {
    fn from(store: Arc<ExpertStore>) -> Self {
        Self::Store(store)
    }
}

impl From<Arc<DirectIoReader>> for ExpertSource {
    fn from(direct_io: Arc<DirectIoReader>) -> Self {
        Self::DirectIo(direct_io)
    }
}

/// Default number of background worker threads in the I/O pool.
pub const DEFAULT_IO_THREADS: usize = 4;

/// Default bounded queue capacity for backpressure.
pub const DEFAULT_QUEUE_CAPACITY: usize = 64;

/// Streaming decode queue depth sized to hold a full token-boundary batch across all per-layer
/// prerouter consumer layers without backpressure (`16 * 8 = 128` on `8B`, `33 * 4 = 132` on `35B`, `L188.B`).
pub const STREAM_IO_QUEUE_CAPACITY: usize = 256;

/// Maximum `(LayerIdx, ExpertId)` pairs accumulated on the stack before heap spill (`L180.D`).
const MAX_STACK_ADVICE_PAIRS: usize = 32;

/// Internal error type to avoid allocations on the worker failure path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskError {
    LoadFailed,
    WriteFailed,
}

/// Task interval between `/proc/meminfo` watermark checks in `IoPool` worker threads.
const WATERMARK_POLL_INTERVAL: u64 = 16;

/// Tracks out-of-order background worker completions per batch for [`crate::timeline_gate::UploadTimelineGate`] (`L100.C.4`).
#[derive(Debug)]
pub(crate) struct TimelineBatchTracker {
    pending_tickets: std::collections::HashMap<u64, usize>,
    last_allocated_target: u64,
}

impl TimelineBatchTracker {
    #[must_use]
    fn new() -> Self {
        Self {
            pending_tickets: std::collections::HashMap::new(),
            last_allocated_target: 0,
        }
    }
}

/// Background thread pool for expert weight `memcpy` operations.
#[derive(Debug)]
pub struct IoPool {
    high_queue: Arc<crossbeam_queue::ArrayQueue<IoTask>>,
    normal_queue: Arc<crossbeam_queue::ArrayQueue<IoTask>>,
    max_queue_size: usize,
    slab: Arc<TicketSlab>,

    // Condition variables and mutexes for race-free parking/waking
    worker_mu: Arc<Mutex<()>>,
    worker_cvar: Arc<Condvar>,

    submitter_mu: Arc<Mutex<()>>,
    submitter_cvar: Arc<Condvar>,
    parked_submitters: Arc<std::sync::atomic::AtomicUsize>,

    waiter_mu: Arc<Mutex<()>>,
    waiter_cvar: Arc<Condvar>,
    parked_waiters: Arc<std::sync::atomic::AtomicUsize>,

    shutdown: Arc<std::sync::atomic::AtomicBool>,
    live_workers: Arc<std::sync::atomic::AtomicUsize>,

    workers: Vec<Option<JoinHandle<()>>>,
    source: ExpertSource,
    slot_pool: Arc<dyn SlotPool>,
    num_threads: usize,
    below_watermark: Arc<std::sync::atomic::AtomicBool>,
    upload_gate: Arc<std::sync::RwLock<Option<Arc<crate::timeline_gate::UploadTimelineGate>>>>,
    timeline_tracker: Arc<Mutex<TimelineBatchTracker>>,
    call_log: Arc<CallLogRing>,
    pread_cache: Option<Arc<Mutex<PreadBundleCache>>>,
}

/// Context and sync handles provided to background worker threads.
#[derive(Clone)]
struct WorkerContext {
    high_queue: Arc<crossbeam_queue::ArrayQueue<IoTask>>,
    normal_queue: Arc<crossbeam_queue::ArrayQueue<IoTask>>,
    num_workers: usize,
    part_counters: Arc<PartCounters>,
    slab: Arc<TicketSlab>,
    worker_mu: Arc<Mutex<()>>,
    worker_cvar: Arc<Condvar>,
    submitter_mu: Arc<Mutex<()>>,
    submitter_cvar: Arc<Condvar>,
    parked_submitters: Arc<std::sync::atomic::AtomicUsize>,
    waiter_mu: Arc<Mutex<()>>,
    waiter_cvar: Arc<Condvar>,
    parked_waiters: Arc<std::sync::atomic::AtomicUsize>,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    live_workers: Arc<std::sync::atomic::AtomicUsize>,
    source: ExpertSource,
    slot_pool: Arc<dyn SlotPool>,
    probe: crate::meminfo::MemAvailableProbe,
    below_watermark: Arc<std::sync::atomic::AtomicBool>,
    upload_gate: Arc<std::sync::RwLock<Option<Arc<crate::timeline_gate::UploadTimelineGate>>>>,
    timeline_tracker: Arc<Mutex<TimelineBatchTracker>>,
    pread_cache: Option<Arc<Mutex<PreadBundleCache>>>,
}

impl IoPool {
    /// Create a new `IoPool` backed by an [`ExpertStore`].
    ///
    /// # Panics
    /// Panics if spawning an OS worker thread fails.
    #[must_use]
    pub fn new(store: Arc<ExpertStore>, slot_pool: Arc<dyn SlotPool>, num_threads: usize) -> Self {
        Self::new_with_pread_cache_entries(store, slot_pool, num_threads, None)
    }

    /// Create a new `IoPool` backed by an [`ExpertStore`] with an optional explicit Tier-2
    /// RAM bundle cache entry limit (`None` uses the automatic target default on `wasm32`,
    /// `Some(0)` disables caching).
    ///
    /// # Panics
    /// Panics if spawning an OS worker thread fails.
    #[must_use]
    pub fn new_with_pread_cache_entries(
        store: Arc<ExpertStore>,
        slot_pool: Arc<dyn SlotPool>,
        num_threads: usize,
        pread_cache_entries: Option<usize>,
    ) -> Self {
        Self::with_source_queue_and_pread_cache(
            ExpertSource::Store(store),
            slot_pool,
            num_threads,
            DEFAULT_QUEUE_CAPACITY,
            pread_cache_entries,
        )
    }

    /// Create a streaming `IoPool` backed by an [`ExpertStore`] with explicit queue capacity and
    /// optional Tier-2 RAM bundle cache limit (`L188.B`).
    #[must_use]
    pub fn new_with_queue_and_pread_cache(
        store: Arc<ExpertStore>,
        slot_pool: Arc<dyn SlotPool>,
        num_threads: usize,
        max_queue_size: usize,
        pread_cache_entries: Option<usize>,
    ) -> Self {
        Self::with_source_queue_and_pread_cache(
            ExpertSource::Store(store),
            slot_pool,
            num_threads,
            max_queue_size,
            pread_cache_entries,
        )
    }

    /// Create a new `IoPool` backed by an unbuffered [`DirectIoReader`] (`L71.A.1`).
    ///
    /// # Panics
    /// Panics if spawning an OS worker thread fails.
    #[must_use]
    pub fn with_direct_io(
        direct_io: Arc<DirectIoReader>,
        slot_pool: Arc<dyn SlotPool>,
        num_threads: usize,
    ) -> Self {
        Self::with_source(ExpertSource::DirectIo(direct_io), slot_pool, num_threads)
    }

    /// Create a new `IoPool` backed by a [`DirectIoReader`] with explicit queue capacity (`L188.B`).
    #[must_use]
    pub fn with_direct_io_and_queue_size(
        direct_io: Arc<DirectIoReader>,
        slot_pool: Arc<dyn SlotPool>,
        num_threads: usize,
        max_queue_size: usize,
    ) -> Self {
        Self::with_source_and_queue_size(
            ExpertSource::DirectIo(direct_io),
            slot_pool,
            num_threads,
            max_queue_size,
        )
    }

    /// Capacity of the speculative (`Priority::Normal`) ring buffer (`L188.B`).
    #[must_use]
    pub fn queue_capacity(&self) -> usize {
        self.normal_queue.capacity()
    }

    /// Create a new `IoPool` with a custom queue depth limit.
    ///
    /// # Panics
    /// Panics if spawning an OS worker thread fails.
    #[must_use]
    pub fn with_max_queue_size(
        store: Arc<ExpertStore>,
        slot_pool: Arc<dyn SlotPool>,
        num_threads: usize,
        max_queue_size: usize,
    ) -> Self {
        Self::with_source_and_queue_size(
            ExpertSource::Store(store),
            slot_pool,
            num_threads,
            max_queue_size,
        )
    }

    fn with_source(source: ExpertSource, slot_pool: Arc<dyn SlotPool>, num_threads: usize) -> Self {
        Self::with_source_and_queue_size(source, slot_pool, num_threads, DEFAULT_QUEUE_CAPACITY)
    }

    fn spawn_io_workers(
        ctx_template: &WorkerContext,
        num_threads: usize,
    ) -> Vec<Option<JoinHandle<()>>> {
        let mut workers = Vec::with_capacity(num_threads);
        if num_threads == 0 {
            return workers;
        }
        let started = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut spawned_count = 0usize;
        for i in 0..num_threads {
            let ctx = ctx_template.clone();
            let started_worker = Arc::clone(&started);
            ctx_template
                .live_workers
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            match thread::Builder::new()
                .name(format!("flm-io-{i}"))
                .spawn(move || {
                    {
                        let (lock, cvar) = &*started_worker;
                        let mut ready = match lock.lock() {
                            Ok(guard) => guard,
                            Err(poisoned) => {
                                tracing::warn!(
                                    error = %poisoned,
                                    "IO worker startup mutex poisoned; recovering"
                                );
                                poisoned.into_inner()
                            }
                        };
                        *ready += 1;
                        drop(ready);
                        cvar.notify_one();
                    }
                    Self::worker_loop(&ctx);
                }) {
                Ok(handle) => {
                    spawned_count += 1;
                    workers.push(Some(handle));
                }
                Err(err) => {
                    ctx_template
                        .live_workers
                        .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                    tracing::error!("Failed to spawn IO worker thread {i}: {err}");
                }
            }
        }
        {
            let (lock, cvar) = &*started;
            let initial_ready = match lock.lock() {
                Ok(guard) => guard,
                Err(poisoned) => {
                    tracing::warn!(
                        error = %poisoned,
                        "IO worker startup mutex poisoned in parent wait; recovering"
                    );
                    poisoned.into_inner()
                }
            };
            match cvar.wait_while(initial_ready, |ready| *ready < spawned_count) {
                Ok(ready) => {
                    let final_ready = *ready;
                    drop(ready);
                    tracing::trace!(final_ready, spawned_count, "IO workers ready");
                }
                Err(poisoned) => {
                    tracing::warn!(
                        error = %poisoned,
                        "IO worker startup condvar wait poisoned; recovering"
                    );
                }
            }
        }
        workers
    }

    fn with_source_and_queue_size(
        source: ExpertSource,
        slot_pool: Arc<dyn SlotPool>,
        num_threads: usize,
        max_queue_size: usize,
    ) -> Self {
        Self::with_source_queue_and_pread_cache(
            source,
            slot_pool,
            num_threads,
            max_queue_size,
            None,
        )
    }

    fn resolve_pread_cache(
        source: &ExpertSource,
        slot_bytes: usize,
        pread_cache_entries: Option<usize>,
    ) -> Option<Arc<Mutex<PreadBundleCache>>> {
        let ExpertSource::Store(store) = source else {
            return None;
        };
        if slot_bytes == 0
            || store.safetensors().is_empty()
            || store.safetensors().source().as_slice().is_some()
        {
            return None;
        }
        let cache = match pread_cache_entries {
            Some(0) => None,
            Some(max_entries) => Some(PreadBundleCache::new(max_entries, slot_bytes)),
            None => PreadBundleCache::default_for_non_mapped_store(slot_bytes),
        };
        cache.map(|c| Arc::new(Mutex::new(c)))
    }

    fn with_source_queue_and_pread_cache(
        source: ExpertSource,
        slot_pool: Arc<dyn SlotPool>,
        num_threads: usize,
        max_queue_size: usize,
        pread_cache_entries: Option<usize>,
    ) -> Self {
        let parallelism = flm_common::Parallelism::host();
        let num_threads = if parallelism == flm_common::Parallelism::Sequential {
            0
        } else {
            num_threads
        };
        let probe = crate::meminfo::MemAvailableProbe::new();
        let initial_below = match probe.is_below_watermark() {
            Ok(below) => below,
            Err(err) => {
                tracing::warn!("Failed to read initial watermark status: {err}");
                false
            }
        };
        let below_watermark = Arc::new(std::sync::atomic::AtomicBool::new(initial_below));

        // We set ArrayQueue capacities larger than max_queue_size so push never fails when the backpressure check passes.
        let max_queue_size = max_queue_size.clamp(1, SLAB_CAPACITY);
        let high_queue = Arc::new(crossbeam_queue::ArrayQueue::new(SLAB_CAPACITY));
        let normal_queue = Arc::new(crossbeam_queue::ArrayQueue::new(SLAB_CAPACITY));
        let slab = Arc::new(TicketSlab::new());
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let live_workers = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let worker_mu = Arc::new(Mutex::new(()));
        let worker_cvar = Arc::new(Condvar::new());
        let submitter_mu = Arc::new(Mutex::new(()));
        let submitter_cvar = Arc::new(Condvar::new());
        let parked_submitters = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let waiter_mu = Arc::new(Mutex::new(()));
        let waiter_cvar = Arc::new(Condvar::new());
        let parked_waiters = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let upload_gate = Arc::new(std::sync::RwLock::new(None));
        let timeline_tracker = Arc::new(Mutex::new(TimelineBatchTracker::new()));
        let call_log = Arc::new(CallLogRing::new());
        let pread_cache =
            Self::resolve_pread_cache(&source, slot_pool.slot_bytes(), pread_cache_entries);

        let ctx_template = WorkerContext {
            high_queue: Arc::clone(&high_queue),
            normal_queue: Arc::clone(&normal_queue),
            num_workers: num_threads,
            part_counters: Arc::new(PartCounters::new()),
            slab: Arc::clone(&slab),
            worker_mu: Arc::clone(&worker_mu),
            worker_cvar: Arc::clone(&worker_cvar),
            submitter_mu: Arc::clone(&submitter_mu),
            submitter_cvar: Arc::clone(&submitter_cvar),
            parked_submitters: Arc::clone(&parked_submitters),
            waiter_mu: Arc::clone(&waiter_mu),
            waiter_cvar: Arc::clone(&waiter_cvar),
            parked_waiters: Arc::clone(&parked_waiters),
            shutdown: Arc::clone(&shutdown),
            live_workers: Arc::clone(&live_workers),
            source: source.clone(),
            slot_pool: Arc::clone(&slot_pool),
            probe,
            below_watermark: Arc::clone(&below_watermark),
            upload_gate: Arc::clone(&upload_gate),
            timeline_tracker: Arc::clone(&timeline_tracker),
            pread_cache: pread_cache.clone(),
        };
        let workers = Self::spawn_io_workers(&ctx_template, num_threads);

        Self {
            high_queue,
            normal_queue,
            max_queue_size,
            slab,
            worker_mu,
            worker_cvar,
            submitter_mu,
            submitter_cvar,
            parked_submitters,
            waiter_mu,
            waiter_cvar,
            parked_waiters,
            shutdown,
            live_workers,
            workers,
            source,
            slot_pool,
            num_threads,
            below_watermark,
            upload_gate,
            timeline_tracker,
            call_log,
            pread_cache,
        }
    }

    /// Returns `(hits, misses, resident_entries)` for the Tier-2 RAM bundle cache, if active.
    #[must_use]
    pub fn pread_cache_stats(&self) -> Option<(u64, u64, usize)> {
        let mu = self.pread_cache.as_ref()?;
        match mu.lock() {
            Ok(guard) => Some(guard.stats()),
            Err(poisoned) => Some(poisoned.into_inner().stats()),
        }
    }

    /// Returns the configured maximum slot capacity of the Tier-2 RAM bundle cache, if active (`L185.C`).
    #[must_use]
    pub fn pread_cache_max_entries(&self) -> Option<usize> {
        let mu = self.pread_cache.as_ref()?;
        match mu.lock() {
            Ok(guard) => Some(guard.max_entries()),
            Err(poisoned) => Some(poisoned.into_inner().max_entries()),
        }
    }

    /// Number of worker threads running in this pool.
    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Reference to the underlying expert source.
    #[must_use]
    pub const fn source(&self) -> &ExpertSource {
        &self.source
    }

    /// Reference to the underlying expert store, if backed by an [`ExpertStore`].
    #[must_use]
    pub const fn store(&self) -> Option<&Arc<ExpertStore>> {
        match &self.source {
            ExpertSource::Store(store) => Some(store),
            ExpertSource::DirectIo(_) => None,
        }
    }

    /// Reference to the underlying Direct I/O reader, if backed by a [`DirectIoReader`].
    #[must_use]
    pub const fn direct_io(&self) -> Option<&Arc<DirectIoReader>> {
        match &self.source {
            ExpertSource::Store(_) => None,
            ExpertSource::DirectIo(dio) => Some(dio),
        }
    }

    /// Reference to the underlying slot pool.
    #[must_use]
    pub const fn slot_pool(&self) -> &Arc<dyn SlotPool> {
        &self.slot_pool
    }

    /// Attach an [`crate::timeline_gate::UploadTimelineGate`] to this pool (`L100.C.4`).
    pub fn attach_upload_gate(&self, gate: Arc<crate::timeline_gate::UploadTimelineGate>) {
        let mut tracker = self.timeline_tracker.lock().unwrap_or_else(|poison| {
            tracing::warn!(error = %poison, "timeline_tracker mutex poisoned in attach_upload_gate; recovering inner tracker");
            poison.into_inner()
        });
        *tracker = TimelineBatchTracker::new();
        drop(tracker);
        let mut guard = self.upload_gate.write().unwrap_or_else(|poison| {
            tracing::warn!(error = %poison, "upload_gate RwLock poisoned in attach_upload_gate; recovering inner gate");
            poison.into_inner()
        });
        *guard = Some(gate);
    }

    /// Returns the currently attached [`crate::timeline_gate::UploadTimelineGate`], if any (`L100.C.4`).
    #[must_use]
    pub fn upload_gate(&self) -> Option<Arc<crate::timeline_gate::UploadTimelineGate>> {
        self.upload_gate
            .read()
            .unwrap_or_else(|poison| {
                tracing::warn!(error = %poison, "upload_gate RwLock poisoned in upload_gate; recovering inner gate");
                poison.into_inner()
            })
            .clone()
    }

    /// Returns the most recently allocated timeline semaphore target value for a submitted repair batch (`L100.C.4`).
    #[must_use]
    pub fn last_timeline_target(&self) -> u64 {
        self.timeline_tracker
            .lock()
            .unwrap_or_else(|poison| {
                tracing::warn!(error = %poison, "timeline_tracker mutex poisoned in last_timeline_target; recovering inner tracker");
                poison.into_inner()
            })
            .last_allocated_target
    }

    /// Returns a copy of the recorded method call log for test assertions (`L100.C.4`).
    #[must_use]
    pub fn call_log(&self) -> Vec<crate::timeline_gate::IoPoolCall> {
        self.call_log.snapshot()
    }

    /// Clears the recorded method call log (`L100.C.4`).
    pub fn clear_call_log(&self) {
        self.call_log.clear();
    }

    /// Issue OS `madvise(..., MADV_WILLNEED)` readahead hints on the backing [`ExpertStore`]
    /// for all predicted expert IDs of `layer` (`L76.E.2`).
    ///
    /// Returns the number of experts advised with [`flm_safetensors::Advice::WillNeed`].
    #[must_use]
    pub fn advise_predicted_experts(
        &self,
        layer: flm_common::LayerIdx,
        experts: &[usize],
    ) -> usize {
        if self
            .below_watermark
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return 0;
        }
        let ExpertSource::Store(ref store) = self.source else {
            return 0;
        };
        if !cfg!(any(target_os = "linux", target_os = "android"))
            && store.safetensors().source().as_slice().is_none()
        {
            return 0;
        }
        let mut stack_pairs =
            [(flm_common::LayerIdx::new(0), flm_common::ExpertId::new(0)); MAX_STACK_ADVICE_PAIRS];
        if let Some(dst) = stack_pairs.get_mut(..experts.len()) {
            for (slot, &exp) in dst.iter_mut().zip(experts.iter()) {
                *slot = (layer, flm_common::ExpertId::new(exp));
            }
            let spans = store.advise_experts_coalesced(dst, flm_safetensors::Advice::WillNeed);
            tracing::trace!(
                layer = layer.get(),
                experts = experts.len(),
                spans,
                "Coalesced prefetch WillNeed advice"
            );
        } else {
            let pairs: Vec<(flm_common::LayerIdx, flm_common::ExpertId)> = experts
                .iter()
                .map(|&exp| (layer, flm_common::ExpertId::new(exp)))
                .collect();
            let spans = store.advise_experts_coalesced(&pairs, flm_safetensors::Advice::WillNeed);
            tracing::trace!(
                layer = layer.get(),
                experts = experts.len(),
                spans,
                "Coalesced large prefetch WillNeed advice"
            );
        }
        experts.len()
    }

    /// Returns the number of submitters currently parked waiting for queue capacity.
    #[must_use]
    pub fn parked_submitters(&self) -> usize {
        self.parked_submitters
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn is_queue_full_for_priority(&self, priority: Priority) -> bool {
        match priority {
            Priority::High => self.high_queue.len() >= self.max_queue_size,
            Priority::Normal => {
                self.high_queue.len() + self.normal_queue.len() >= self.max_queue_size
            }
        }
    }

    /// Returns the number of currently live background worker threads (`> 0` while workers run).
    #[must_use]
    #[inline]
    pub fn live_worker_count(&self) -> usize {
        self.live_workers.load(std::sync::atomic::Ordering::Acquire)
    }

    fn ensure_pool_accepting_queued_work(&self) -> Result<()> {
        if self.shutdown.load(std::sync::atomic::Ordering::Acquire) {
            return Err(StreamError::IoTask("IO pool is shut down".to_owned()));
        }
        if !self.workers.is_empty() && self.live_worker_count() == 0 {
            return Err(StreamError::IoTask(
                "IO pool has zero live worker threads".to_owned(),
            ));
        }
        Ok(())
    }

    fn park_submitter_for_backpressure(&self, priority: Priority) -> Result<()> {
        self.ensure_pool_accepting_queued_work()?;
        self.notify_worker_all()?;
        let lock = self
            .submitter_mu
            .lock()
            .map_err(|err| StreamError::IoTask(format!("Mutex poisoned: {err}")))?;
        self.parked_submitters
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.is_queue_full_for_priority(priority)
            && !self.shutdown.load(std::sync::atomic::Ordering::Acquire)
            && self.live_worker_count() > 0
        {
            match self
                .submitter_cvar
                .wait_timeout(lock, std::time::Duration::from_millis(500))
            {
                Ok((guard, timeout_result)) => {
                    if timeout_result.timed_out() {
                        tracing::trace!("submitter cvar wait timed out on queue backpressure");
                    }
                    drop(guard);
                }
                Err(poison) => {
                    let (guard, timeout_result) = poison.into_inner();
                    if timeout_result.timed_out() {
                        tracing::trace!(
                            "submitter cvar wait timed out with poisoned mutex on queue"
                        );
                    }
                    drop(guard);
                }
            }
        } else {
            drop(lock);
        }
        self.parked_submitters
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        self.ensure_pool_accepting_queued_work()
    }

    fn push_ticket_with_backpressure(&self, ticket: Ticket) -> Result<()> {
        loop {
            self.ensure_pool_accepting_queued_work()?;
            if self.is_queue_full_for_priority(ticket.priority) {
                self.park_submitter_for_backpressure(ticket.priority)?;
                continue;
            }
            let target_queue = match ticket.priority {
                Priority::High => &self.high_queue,
                Priority::Normal => &self.normal_queue,
            };
            if let Err(_rejected) = target_queue.push(IoTask::Whole(ticket)) {
                continue;
            }
            break;
        }
        Ok(())
    }

    /// Starts kernel readahead for every demand ticket in `tickets` before workers copy them.
    ///
    /// Routed expert tensors are mapped `MADV_RANDOM` (no speculative readahead), so a worker
    /// `memcpy` out of a cold expert otherwise takes one synchronous 4 KiB page fault per page:
    /// roughly 300 serialized flash reads per ~1.25 MB expert. `MADV_WILLNEED` forces readahead of
    /// each expert's exact byte ranges, so the whole layer's misses are read as large concurrent
    /// requests while the tickets wait in the queue, and the copy then takes only minor faults.
    ///
    /// Demand misses are read immediately either way, so this adds no page cache beyond what the
    /// copy itself faults in; the `below_watermark` `DontNeed` after each copy still applies.
    fn readahead_demand_tickets(&self, tickets: &[Ticket]) {
        let ExpertSource::Store(ref store) = self.source else {
            return;
        };
        if !cfg!(any(target_os = "linux", target_os = "android"))
            && store.safetensors().source().as_slice().is_none()
        {
            return;
        }
        let allow_speculative_readahead = !self
            .below_watermark
            .load(std::sync::atomic::Ordering::Acquire);
        let mut stack_pairs =
            [(flm_common::LayerIdx::new(0), flm_common::ExpertId::new(0)); MAX_STACK_ADVICE_PAIRS];
        let mut count = 0usize;
        let mut overflow: Option<Vec<(flm_common::LayerIdx, flm_common::ExpertId)>> = None;
        for t in tickets {
            if t.priority == Priority::High || t.timeline_signal != 0 || allow_speculative_readahead
            {
                let pair = (t.layer, t.expert);
                if let Some(ref mut vec) = overflow {
                    vec.push(pair);
                } else if let Some(slot) = stack_pairs.get_mut(count) {
                    *slot = pair;
                    count += 1;
                } else {
                    let mut vec = Vec::with_capacity(tickets.len());
                    vec.extend_from_slice(&stack_pairs);
                    vec.push(pair);
                    overflow = Some(vec);
                }
            }
        }
        let spans = if let Some(ref vec) = overflow {
            store.advise_experts_coalesced(vec, flm_safetensors::Advice::WillNeed)
        } else if let Some(active) = stack_pairs.get(..count) {
            store.advise_experts_coalesced(active, flm_safetensors::Advice::WillNeed)
        } else {
            0
        };
        if spans > 0 {
            tracing::trace!(spans, "Coalesced demand ticket WillNeed readahead");
        }
    }

    fn insert_pending_slot(&self, slot: TicketSlot) -> Result<()> {
        const MAX_BUCKET_WAIT_ROUNDS: usize = 200;
        for round in 0..MAX_BUCKET_WAIT_ROUNDS {
            if self.slab.try_set(slot, TaskState::Pending) {
                return Ok(());
            }
            if self.workers.is_empty()
                || self.live_worker_count() == 0
                || self.shutdown.load(std::sync::atomic::Ordering::Acquire)
            {
                return Err(StreamError::IoTask(format!(
                    "TicketSlab bucket {} saturated with {} pending tickets",
                    slot.index,
                    slab::SLAB_WAYS
                )));
            }
            self.notify_worker_all()?;
            if round < 8 {
                thread::yield_now();
            } else {
                self.parked_waiters
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let wait_res = self.waiter_cvar.wait_timeout(
                    self.waiter_mu
                        .lock()
                        .map_err(|err| StreamError::IoTask(format!("Mutex poisoned: {err}")))?,
                    std::time::Duration::from_millis(5),
                );
                self.parked_waiters
                    .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                match wait_res {
                    Ok((guard_after_wait, timeout_res)) => {
                        drop(guard_after_wait);
                        std::hint::black_box(&timeout_res);
                    }
                    Err(poison) => {
                        let (guard_after_wait, timeout_res) = poison.into_inner();
                        drop(guard_after_wait);
                        std::hint::black_box(&timeout_res);
                    }
                }
            }
        }
        if self.slab.try_set(slot, TaskState::Pending) {
            return Ok(());
        }
        Err(StreamError::IoTask(format!(
            "TicketSlab bucket {} timed out waiting for free way ({} ways pending)",
            slot.index,
            slab::SLAB_WAYS
        )))
    }

    /// Submit an asynchronous loading ticket to the I/O pool.
    ///
    /// # Errors
    /// Returns `StreamError` if the queue is shut down or locked.
    pub fn submit(&self, ticket: Ticket) -> Result<()> {
        if self.workers.is_empty() {
            if self.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(StreamError::IoTask("IO pool is shut down".to_owned()));
            }
            self.insert_pending_slot(TicketSlab::slot(&ticket))?;
            return Ok(());
        }

        self.readahead_demand_tickets(core::slice::from_ref(&ticket));
        let slot = TicketSlab::slot(&ticket);
        self.insert_pending_slot(slot)?;
        if let Err(err) = self.push_ticket_with_backpressure(ticket) {
            self.slab.set(slot, TaskState::Empty);
            return Err(err);
        }
        self.notify_worker_one()?;
        Ok(())
    }

    fn notify_worker_one(&self) -> Result<()> {
        self.notify_workers(1)
    }

    fn notify_worker_all(&self) -> Result<()> {
        self.notify_workers(self.num_threads.max(1))
    }

    fn notify_workers(&self, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let guard = self.worker_mu.lock().map_err(|err| {
            tracing::error!("worker_mu mutex poisoned during notify_workers: {err}");
            StreamError::IoTask(format!("worker_mu mutex poisoned: {err}"))
        })?;
        if count >= self.num_threads {
            self.worker_cvar.notify_all();
        } else {
            for _ in 0..count {
                self.worker_cvar.notify_one();
            }
        }
        drop(guard);
        Ok(())
    }

    /// Submit a batch of asynchronous loading tickets to the I/O pool.
    ///
    /// # Errors
    /// Returns `StreamError` if the queue is shut down or locked.
    pub fn submit_batch(&self, tickets: &[Ticket]) -> Result<()> {
        if tickets.is_empty() {
            return Ok(());
        }
        self.call_log
            .push(&crate::timeline_gate::IoPoolCall::SubmitBatch {
                ticket_count: tickets.len(),
            });
        let is_demand = tickets
            .iter()
            .any(|t| t.priority == Priority::High || t.timeline_signal != 0);
        let batch_sig = if is_demand && let Some(gate) = self.upload_gate() {
            let target = tickets
                .iter()
                .find_map(|t| (t.timeline_signal != 0).then_some(t.timeline_signal))
                .unwrap_or_else(|| gate.next_target_value());
            self.register_timeline_batch(&gate, target, tickets.len())?;
            target
        } else {
            0
        };

        if self.workers.is_empty() {
            if self.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(StreamError::IoTask("IO pool is shut down".to_owned()));
            }
            let below = self
                .below_watermark
                .load(std::sync::atomic::Ordering::Relaxed);
            for &t in tickets {
                let tagged = if batch_sig > 0 {
                    t.with_timeline_signal(batch_sig)
                } else {
                    t
                };
                if tagged.timeline_signal > 0 {
                    let state = match Self::execute_task_transfer_with_cache(
                        &self.source,
                        self.slot_pool.as_ref(),
                        &tagged,
                        below,
                        self.pread_cache.as_deref(),
                    ) {
                        Ok(()) => TaskState::Completed,
                        Err(err) => {
                            tracing::warn!(
                                ?err,
                                "execute_task_transfer_with_cache failed in inline mode"
                            );
                            TaskState::Failed
                        }
                    };
                    self.slab.set(TicketSlab::slot(&tagged), state);
                    if state == TaskState::Completed {
                        Self::notify_timeline_ticket_landed(
                            &self.timeline_tracker,
                            &self.upload_gate,
                            tagged.timeline_signal,
                        );
                    } else {
                        Self::abort_timeline_ticket(
                            &self.timeline_tracker,
                            &self.upload_gate,
                            tagged.timeline_signal,
                        );
                    }
                } else {
                    self.insert_pending_slot(TicketSlab::slot(&tagged))?;
                }
            }
            return Ok(());
        }

        self.readahead_demand_tickets(tickets);
        for (idx, &t) in tickets.iter().enumerate() {
            let tagged = if batch_sig > 0 {
                t.with_timeline_signal(batch_sig)
            } else {
                t
            };
            let slot = TicketSlab::slot(&tagged);
            if let Err(err) = self.insert_pending_slot(slot) {
                Self::abort_and_release_unsubmitted_batch(
                    &self.timeline_tracker,
                    &self.upload_gate,
                    batch_sig,
                );
                return Err(err);
            }
            if let Err(err) = self.push_ticket_with_backpressure(tagged) {
                self.slab.set(slot, TaskState::Empty);
                Self::abort_and_release_unsubmitted_batch(
                    &self.timeline_tracker,
                    &self.upload_gate,
                    batch_sig,
                );
                return Err(err);
            }
            if idx == 0 && tickets.len() > 1 {
                self.notify_worker_one()?;
            }
        }
        let remaining_to_wake = if tickets.len() > 1 {
            tickets.len() - 1
        } else {
            tickets.len()
        };
        self.notify_workers(remaining_to_wake)
    }

    /// Registers a gated repair batch: the gate signals `target` once, after the tracker has seen
    /// all `ticket_count` tickets of the batch (and every earlier batch) land.
    fn register_timeline_batch(
        &self,
        gate: &crate::timeline_gate::UploadTimelineGate,
        target: u64,
        ticket_count: usize,
    ) -> Result<()> {
        gate.register_batch(target, 1)?;
        let mut tr = self.timeline_tracker.lock().unwrap_or_else(|poison| {
            tracing::warn!(error = %poison, "timeline_tracker mutex poisoned in register_timeline_batch; recovering inner tracker");
            poison.into_inner()
        });
        if tr.pending_tickets.insert(target, ticket_count).is_some() {
            tracing::debug!(target, "replaced existing pending_tickets entry");
        }
        tr.last_allocated_target = target;
        drop(tr);
        Ok(())
    }

    fn abort_and_release_unsubmitted_batch(
        timeline_tracker: &Arc<Mutex<TimelineBatchTracker>>,
        upload_gate: &Arc<std::sync::RwLock<Option<Arc<crate::timeline_gate::UploadTimelineGate>>>>,
        target_value: u64,
    ) {
        if target_value == 0 {
            return;
        }
        Self::abort_timeline_ticket(timeline_tracker, upload_gate, target_value);
        let gate_guard = match upload_gate.read() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        if let Some(gate) = gate_guard.as_ref() {
            gate.release_aborted_gpu_wait(target_value);
        }
    }

    pub(super) fn abort_timeline_ticket(
        timeline_tracker: &Arc<Mutex<TimelineBatchTracker>>,
        upload_gate: &Arc<std::sync::RwLock<Option<Arc<crate::timeline_gate::UploadTimelineGate>>>>,
        target_value: u64,
    ) {
        if target_value == 0 {
            return;
        }
        {
            let mut tr = timeline_tracker.lock().unwrap_or_else(|poison| {
                tracing::warn!(error = %poison, "timeline_tracker mutex poisoned in abort_timeline_ticket; recovering");
                poison.into_inner()
            });
            tr.pending_tickets.remove(&target_value);
        }
        let gate_guard = match upload_gate.read() {
            Ok(g) => g,
            Err(poison) => {
                tracing::warn!(
                    error = %poison,
                    "upload_gate RwLock poisoned in abort_timeline_ticket; recovering"
                );
                poison.into_inner()
            }
        };
        if let Some(gate) = gate_guard.as_ref() {
            gate.on_batch_aborted(target_value);
        }
    }

    pub(super) fn notify_timeline_ticket_landed(
        timeline_tracker: &Arc<Mutex<TimelineBatchTracker>>,
        upload_gate: &Arc<std::sync::RwLock<Option<Arc<crate::timeline_gate::UploadTimelineGate>>>>,
        target_value: u64,
    ) {
        if target_value == 0 {
            return;
        }
        let batch_ready = {
            let mut tr = timeline_tracker.lock().unwrap_or_else(|poison| {
                tracing::warn!(error = %poison, "timeline_tracker mutex poisoned in notify_timeline_ticket_landed; recovering inner tracker");
                poison.into_inner()
            });
            if let Some(rem) = tr.pending_tickets.get_mut(&target_value) {
                if *rem > 1 {
                    *rem -= 1;
                    false
                } else {
                    tr.pending_tickets.remove(&target_value);
                    true
                }
            } else {
                false
            }
        };
        if batch_ready {
            let gate_guard = match upload_gate.read() {
                Ok(g) => g,
                Err(poison) => poison.into_inner(),
            };
            if let Some(gate) = gate_guard.as_ref()
                && let Err(err) = gate.on_ticket_landed(target_value)
            {
                tracing::error!(
                    error = %err,
                    target_value,
                    "Failed to signal UploadTimelineGate"
                );
            }
        }
    }
}

#[cfg(test)]
impl IoPool {
    /// A worker context sharing this pool's queues, slab, upload gate, and timeline tracker, so
    /// unit tests can replay worker completions in a chosen order.
    fn worker_context_for_tests(&self) -> WorkerContext {
        WorkerContext {
            high_queue: Arc::clone(&self.high_queue),
            normal_queue: Arc::clone(&self.normal_queue),
            num_workers: self.num_threads,
            part_counters: Arc::new(PartCounters::new()),
            slab: Arc::clone(&self.slab),
            worker_mu: Arc::clone(&self.worker_mu),
            worker_cvar: Arc::clone(&self.worker_cvar),
            submitter_mu: Arc::clone(&self.submitter_mu),
            submitter_cvar: Arc::clone(&self.submitter_cvar),
            parked_submitters: Arc::clone(&self.parked_submitters),
            waiter_mu: Arc::clone(&self.waiter_mu),
            waiter_cvar: Arc::clone(&self.waiter_cvar),
            parked_waiters: Arc::clone(&self.parked_waiters),
            shutdown: Arc::clone(&self.shutdown),
            live_workers: Arc::clone(&self.live_workers),
            source: self.source.clone(),
            slot_pool: Arc::clone(&self.slot_pool),
            probe: crate::meminfo::MemAvailableProbe::new(),
            below_watermark: Arc::clone(&self.below_watermark),
            upload_gate: Arc::clone(&self.upload_gate),
            timeline_tracker: Arc::clone(&self.timeline_tracker),
            pread_cache: self.pread_cache.clone(),
        }
    }
}

#[cfg(test)]
mod timeline_tests;
mod worker;

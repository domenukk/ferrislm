//! Persistent [`CpuThreadPool`] with single-slot generation-counter broadcast,
//! spin-then-park barrier, and physical-core/CCD worker affinity (`L141.A.1`, `L190.C`).
#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
use std::thread::ThreadId;
use std::{
    any::Any,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Mutex, OnceLock, PoisonError, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle, Thread},
};

use super::{
    CALLER_TASK_IDX, MAX_POOL_THREADS, Parallelism, SPIN_ITERS_BEFORE_PARK,
    enter_outer_parallel_scope, partition_rows_aligned, scope,
};
#[cfg(not(target_arch = "wasm32"))]
use super::{FIRST_BACKGROUND_TASK_IDX, affinity};

const ACTIVE_WORKERS_MASK: u64 = 0xFF;
const GENERATION_SHIFT: u32 = 8;

static TOTAL_POOL_THREADS_SPAWNED: AtomicUsize = AtomicUsize::new(0);
static NEXT_POOL_ID: AtomicUsize = AtomicUsize::new(1);
static GLOBAL_CPU_POOL: OnceLock<RwLock<Arc<CpuThreadPool>>> = OnceLock::new();
static GLOBAL_POOL_THREADS: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_POOL_ID: AtomicUsize = AtomicUsize::new(0);

#[cfg(not(target_arch = "wasm32"))]
const MAX_TRACKED_CALLER_TIDS: usize = 64;

/// Per-OS-thread caller affinity ledger protected by `CpuThreadPool::dispatch_lock`.
///
/// Avoids `thread_local!` (which triggers Android Bionic pthread-key overhead and
/// `clippy::missing_const_for_thread_local` on `aarch64-linux-android`) while guaranteeing every
/// distinct dispatching OS thread pins itself once to `caller_cpu` on heterogeneous hosts.
#[derive(Debug, Default)]
struct CallerPinLedger {
    #[cfg(not(target_arch = "wasm32"))]
    last_tid: Option<ThreadId>,
    #[cfg(not(target_arch = "wasm32"))]
    pinned_tids: Vec<ThreadId>,
}

#[cfg(not(target_arch = "wasm32"))]
impl CallerPinLedger {
    fn claim_for_current_thread(&mut self) -> bool {
        let tid = thread::current().id();
        if self.last_tid == Some(tid) {
            return false;
        }
        self.last_tid = Some(tid);
        if self.pinned_tids.contains(&tid) {
            return false;
        }
        if self.pinned_tids.len() >= MAX_TRACKED_CALLER_TIDS {
            self.pinned_tids.remove(0);
        }
        self.pinned_tids.push(tid);
        true
    }
}

type SharedChunkResults<T> = Arc<Mutex<Vec<(usize, Vec<T>)>>>;
pub(crate) type BoxedWorkerTask = Box<dyn FnOnce(usize) + Send + 'static>;
pub(crate) type SharedWorkerTask = Arc<dyn Fn(usize) + Send + Sync + 'static>;
pub(crate) type BorrowedWorkerTask = &'static (dyn Fn() + Sync);
type BoxedPanicPayload = Box<dyn Any + Send + 'static>;

#[derive(Clone)]
enum BroadcastJob {
    Shared(SharedWorkerTask),
    Borrowed(BorrowedWorkerTask),
    PerSlotOnce,
}

enum WorkerJob {
    Once(BoxedWorkerTask),
    Shared(SharedWorkerTask),
    Borrowed(BorrowedWorkerTask),
}

#[repr(align(128))]
struct WorkerSlot {
    worker_id: AtomicUsize,
    pinned_cpu: AtomicUsize,
    is_parked: AtomicBool,
    thread_handle: OnceLock<Thread>,
    once_task: Mutex<Option<BoxedWorkerTask>>,
    panic_slot: Mutex<Option<BoxedPanicPayload>>,
}

impl std::fmt::Debug for WorkerSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerSlot")
            .field("worker_id", &self.worker_id)
            .field("pinned_cpu", &self.pinned_cpu)
            .field("is_parked", &self.is_parked)
            .field("thread_handle", &self.thread_handle)
            .finish_non_exhaustive()
    }
}

const UNPINNED_CPU_SENTINEL: usize = usize::MAX;

impl WorkerSlot {
    fn new() -> Self {
        Self {
            worker_id: AtomicUsize::new(0),
            pinned_cpu: AtomicUsize::new(UNPINNED_CPU_SENTINEL),
            is_parked: AtomicBool::new(false),
            thread_handle: OnceLock::new(),
            once_task: Mutex::new(None),
            panic_slot: Mutex::new(None),
        }
    }
}

struct PoolShared {
    /// Packed `(generation << 8) | active_workers` single-slot broadcast epoch (`L190.C`).
    dispatch_epoch: AtomicU64,
    completed_generations: AtomicUsize,
    pending_workers: AtomicUsize,
    parked_workers: AtomicUsize,
    shutdown: AtomicBool,
    caller_parked: AtomicBool,
    has_panic: AtomicBool,
    broadcast_job: RwLock<Option<BroadcastJob>>,
    caller_thread: Mutex<Option<Thread>>,
    workers: Vec<WorkerSlot>,
}

impl std::fmt::Debug for PoolShared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolShared")
            .field("dispatch_epoch", &self.dispatch_epoch)
            .field("completed_generations", &self.completed_generations)
            .field("pending_workers", &self.pending_workers)
            .field("parked_workers", &self.parked_workers)
            .field("shutdown", &self.shutdown)
            .field("caller_parked", &self.caller_parked)
            .field("has_panic", &self.has_panic)
            .field("workers", &self.workers)
            .finish_non_exhaustive()
    }
}

/// Persistent CPU worker thread pool with single-slot generation-counter broadcast,
/// physical-core/CCD affinity, and a spin-then-park barrier (`L141.A.1`, `L190.C`).
///
/// Worker threads are spawned once at pool construction and reused across all parallel operations,
/// eliminating per-call `std::thread::scope` OS thread creation and per-worker mutex lock overhead.
///
/// A pool of `N` threads spawns `N - 1` background workers: the dispatching thread executes task
/// [`CALLER_TASK_IDX`] itself instead of idling at the barrier (the `ggml` threadpool model), so `N`
/// threads do work and no extra thread competes for a core.
#[derive(Debug)]
pub struct CpuThreadPool {
    pool_id: usize,
    num_threads: usize,
    background_workers: usize,
    #[cfg(not(target_arch = "wasm32"))]
    caller_cpu: Option<u32>,
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<CallerPinLedger>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl CpuThreadPool {
    /// Creates a new persistent [`CpuThreadPool`] with `num_threads` participating threads (`L141.A.1`, `L190.C`).
    ///
    /// Spawns `num_threads - 1` background workers pinned to distinct physical cores in CCD order
    /// when OS affinity permits; the calling thread is the remaining participant.
    /// On `wasm32` or when `num_threads <= 1`, zero background threads are spawned and tasks
    /// execute inline on the calling thread.
    #[must_use]
    pub fn new(num_threads: usize) -> Self {
        #[cfg(target_arch = "wasm32")]
        let clamped = num_threads.clamp(1, 1);
        #[cfg(not(target_arch = "wasm32"))]
        let clamped = num_threads.clamp(1, MAX_POOL_THREADS);
        let requested_background = clamped - 1;

        let mut workers = Vec::with_capacity(requested_background);
        for _ in 0..requested_background {
            workers.push(WorkerSlot::new());
        }

        let shared = Arc::new(PoolShared {
            dispatch_epoch: AtomicU64::new(0),
            completed_generations: AtomicUsize::new(0),
            pending_workers: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            caller_parked: AtomicBool::new(false),
            has_panic: AtomicBool::new(false),
            broadcast_job: RwLock::new(None),
            caller_thread: Mutex::new(None),
            workers,
        });

        #[cfg(target_arch = "wasm32")]
        let handles = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        let mut handles = Vec::with_capacity(requested_background);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let worker_cpus = affinity::resolve_background_worker_cpus(clamped);
            for slot_idx in 0..requested_background {
                let shared_clone = Arc::clone(&shared);
                let task_idx = slot_idx + FIRST_BACKGROUND_TASK_IDX;
                let target_cpu = worker_cpus.get(slot_idx).copied();
                let builder = thread::Builder::new().name(format!("flm-cpu-w{task_idx}"));
                match builder.spawn(move || worker_loop(slot_idx, target_cpu, &shared_clone)) {
                    Ok(handle) => {
                        let spawned_id = TOTAL_POOL_THREADS_SPAWNED
                            .fetch_add(1, Ordering::SeqCst)
                            .saturating_add(1);
                        if let Some(slot) = shared.workers.get(slot_idx) {
                            slot.worker_id.store(spawned_id, Ordering::Release);
                            if let Err(dup) = slot.thread_handle.set(handle.thread().clone()) {
                                tracing::debug!(
                                    slot_idx,
                                    ?dup,
                                    "worker thread handle already initialized"
                                );
                            }
                        }
                        handles.push(handle);
                    }
                    Err(err) => {
                        tracing::error!(
                            slot_idx,
                            spawned = handles.len(),
                            error = %err,
                            "failed to spawn CpuThreadPool worker; pool shrinks to spawned workers"
                        );
                        break;
                    }
                }
            }
        }
        let background_workers = handles.len();
        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        #[cfg(not(target_arch = "wasm32"))]
        let caller_cpu = affinity::resolve_caller_cpu_for_heterogeneous(background_workers + 1);

        Self {
            pool_id,
            num_threads: background_workers + 1,
            background_workers,
            #[cfg(not(target_arch = "wasm32"))]
            caller_cpu,
            shared,
            dispatch_lock: Mutex::new(CallerPinLedger::default()),
            handles: Mutex::new(handles),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn maybe_pin_caller_thread(&self, ledger: &mut CallerPinLedger) {
        let Some(cpu) = self.caller_cpu else {
            return;
        };
        if !ledger.claim_for_current_thread() {
            return;
        }
        if !affinity::pin_worker_thread(cpu) {
            tracing::debug!(cpu, "heterogeneous caller CPU affinity pin declined");
        }
    }

    /// Monotonic identifier (`>= 1`) of this [`CpuThreadPool`] instance.
    #[must_use]
    pub const fn pool_id(&self) -> usize {
        self.pool_id
    }

    /// Returns the process-wide persistent [`CpuThreadPool`] (`L141.A.1`).
    #[must_use]
    pub fn global() -> Arc<Self> {
        let lock = GLOBAL_CPU_POOL.get_or_init(|| Self::init_global(Parallelism::current()));
        let guard = lock.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(&guard)
    }

    /// [`Self::num_threads`] of the global pool via an atomic, not its lock (hot-path work splits).
    #[must_use]
    pub fn global_num_threads() -> usize {
        match GLOBAL_POOL_THREADS.load(Ordering::Acquire) {
            0 => Self::global().num_threads(),
            threads => threads,
        }
    }

    /// [`Self::pool_id`] of the global pool via an atomic load, initializing the pool on first call.
    #[must_use]
    pub fn global_pool_id() -> usize {
        match GLOBAL_POOL_ID.load(Ordering::Acquire) {
            0 => Self::global().pool_id(),
            id => id,
        }
    }

    /// Returns `true` when the calling thread is currently executing inside a [`CpuThreadPool`] task.
    #[must_use]
    pub fn is_in_pool_task() -> bool {
        scope::is_current_thread_in_pool_task()
    }

    fn publish_global(pool: Self) -> Arc<Self> {
        GLOBAL_POOL_THREADS.store(pool.num_threads, Ordering::Release);
        GLOBAL_POOL_ID.store(pool.pool_id, Ordering::Release);
        Arc::new(pool)
    }

    fn init_global(parallelism: Parallelism) -> RwLock<Arc<Self>> {
        RwLock::new(Self::publish_global(Self::new(parallelism.worker_count())))
    }

    /// Reconfigures the process-wide [`CpuThreadPool`] to `num_threads` workers (`L141.A.1`, `L141.A.2`).
    ///
    /// If the global pool already has `num_threads.clamp(1, MAX_POOL_THREADS)` workers, returns
    /// the existing pool without spawning new threads.
    #[must_use]
    pub fn reconfigure_global(num_threads: usize) -> Arc<Self> {
        let target = num_threads.clamp(1, MAX_POOL_THREADS);
        let lock =
            GLOBAL_CPU_POOL.get_or_init(|| RwLock::new(Self::publish_global(Self::new(target))));
        let current = Arc::clone(&lock.read().unwrap_or_else(PoisonError::into_inner));
        if current.num_threads() == target {
            return current;
        }
        let mut write_guard = lock.write().unwrap_or_else(PoisonError::into_inner);
        if write_guard.num_threads() != target {
            *write_guard = Self::publish_global(Self::new(target));
        }
        let pool = Arc::clone(&write_guard);
        drop(write_guard);
        pool
    }

    /// Returns the number of participating threads in this pool (caller + background workers, `>= 1`).
    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Returns the number of persistent background worker threads (`num_threads() - 1`).
    #[must_use]
    pub const fn background_workers(&self) -> usize {
        self.background_workers
    }

    /// Returns the monotonic worker ordinal IDs (`1..=total_pool_threads_spawned()`) of this pool's
    /// persistent background workers (`L141.A.1`).
    #[must_use]
    pub fn worker_ids(&self) -> Vec<u64> {
        self.shared
            .workers
            .iter()
            .take(self.background_workers)
            .map(|slot| slot.worker_id.load(Ordering::Acquire) as u64)
            .collect()
    }

    /// Returns the OS CPU IDs pinned by this pool's background workers (`None` when unpinned, `L190.C`).
    #[must_use]
    pub fn worker_pinned_cpus(&self) -> Vec<Option<usize>> {
        self.shared
            .workers
            .iter()
            .take(self.background_workers)
            .map(|slot| {
                let raw = slot.pinned_cpu.load(Ordering::Acquire);
                (raw != UNPINNED_CPU_SENTINEL).then_some(raw)
            })
            .collect()
    }

    /// Returns the current barrier generation counter.
    #[must_use]
    pub fn generation(&self) -> usize {
        let gen_u64 = self.shared.dispatch_epoch.load(Ordering::Acquire) >> GENERATION_SHIFT;
        match usize::try_from(gen_u64) {
            Ok(v) => v,
            Err(err) => {
                tracing::trace!(gen_u64, error = %err, "generation counter exceeded usize::MAX");
                usize::MAX
            }
        }
    }

    /// Returns the number of completed barrier generations executed on this pool (`L141.A.1`).
    #[must_use]
    pub fn completed_generations(&self) -> usize {
        self.shared.completed_generations.load(Ordering::Acquire)
    }

    /// Returns the bounded spin-loop budget before parking ([`SPIN_ITERS_BEFORE_PARK`]).
    #[must_use]
    pub const fn spin_iters_before_park(&self) -> usize {
        SPIN_ITERS_BEFORE_PARK
    }

    fn finish_generation_barrier(
        &self,
        active_workers: usize,
        broadcast: BroadcastJob,
        caller_job: WorkerJob,
    ) {
        {
            let mut job_guard = self
                .shared
                .broadcast_job
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            *job_guard = Some(broadcast);
        }

        self.shared
            .pending_workers
            .store(active_workers, Ordering::Release);
        let prev_gen = self.shared.dispatch_epoch.load(Ordering::Relaxed) >> GENERATION_SHIFT;
        let next_gen = prev_gen.wrapping_add(1).max(1);
        let active_u64 = match u64::try_from(active_workers) {
            Ok(v) => v,
            Err(err) => {
                tracing::trace!(active_workers, error = %err, "active_workers exceeded u64::MAX");
                ACTIVE_WORKERS_MASK
            }
        };
        let next_epoch = (next_gen << GENERATION_SHIFT) | (active_u64 & ACTIVE_WORKERS_MASK);
        self.shared
            .dispatch_epoch
            .store(next_epoch, Ordering::SeqCst);

        // Hot-path fast skip: when zero workers are parked, wake requires zero per-worker loads.
        if self.shared.parked_workers.load(Ordering::SeqCst) != 0 {
            for slot in self.shared.workers.iter().take(active_workers) {
                if slot.is_parked.load(Ordering::SeqCst)
                    && let Some(th) = slot.thread_handle.get()
                {
                    th.unpark();
                }
            }
        }

        let caller_panic = run_caller_job(caller_job, CALLER_TASK_IDX);

        let mut caller_spun = 0usize;
        while self.shared.pending_workers.load(Ordering::Acquire) != 0 {
            if caller_spun < SPIN_ITERS_BEFORE_PARK {
                caller_spun += 1;
                std::hint::spin_loop();
            } else {
                {
                    let mut caller_guard = self
                        .shared
                        .caller_thread
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    *caller_guard = Some(thread::current());
                }
                self.shared.caller_parked.store(true, Ordering::SeqCst);
                if self.shared.pending_workers.load(Ordering::SeqCst) != 0 {
                    thread::park();
                }
                self.shared.caller_parked.store(false, Ordering::Release);
                caller_spun = 0;
            }
        }

        {
            let mut job_guard = self
                .shared
                .broadcast_job
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            *job_guard = None;
        }

        self.shared
            .completed_generations
            .fetch_add(1, Ordering::Release);

        let worker_panicked = self.shared.has_panic.swap(false, Ordering::AcqRel);
        if caller_panic.is_none() && !worker_panicked {
            return;
        }

        let mut first_panic = caller_panic;
        if worker_panicked {
            for slot in self.shared.workers.iter().take(active_workers) {
                let mut panic_guard = slot
                    .panic_slot
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if let Some(payload) = panic_guard.take()
                    && first_panic.is_none()
                {
                    first_panic = Some(payload);
                }
            }
        }
        if let Some(payload) = first_panic {
            resume_unwind(payload);
        }
    }

    fn execute_broadcast_job(
        &self,
        active_tasks: usize,
        broadcast: BroadcastJob,
        caller_job: WorkerJob,
    ) {
        if active_tasks == 0 {
            return;
        }
        let fan_out = active_tasks > 1
            && active_tasks <= self.num_threads
            && !scope::is_current_thread_in_pool_task();
        if !fan_out {
            let caller_guard = scope::PoolTaskGuard::enter();
            let mut first_panic: Option<BoxedPanicPayload> = None;
            for task_idx in 0..active_tasks {
                let job = match &broadcast {
                    BroadcastJob::Shared(task) => WorkerJob::Shared(Arc::clone(task)),
                    BroadcastJob::Borrowed(task) => WorkerJob::Borrowed(*task),
                    BroadcastJob::PerSlotOnce => break,
                };
                if let Some(payload) = run_worker_job(job, task_idx)
                    && first_panic.is_none()
                {
                    first_panic = Some(payload);
                }
            }
            drop(caller_guard);
            if let Some(payload) = first_panic {
                resume_unwind(payload);
            }
            return;
        }

        #[cfg(not(target_arch = "wasm32"))]
        let mut serial_guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        #[cfg(target_arch = "wasm32")]
        let serial_guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        #[cfg(not(target_arch = "wasm32"))]
        self.maybe_pin_caller_thread(&mut serial_guard);
        let active_workers = active_tasks.saturating_sub(1);
        self.finish_generation_barrier(active_workers, broadcast, caller_job);
        drop(serial_guard);
    }

    pub(crate) fn execute_shared_task(&self, active_tasks: usize, task: SharedWorkerTask) {
        let caller = WorkerJob::Shared(Arc::clone(&task));
        self.execute_broadcast_job(active_tasks, BroadcastJob::Shared(task), caller);
    }

    pub(crate) fn execute_borrowed_task(&self, active_tasks: usize, task: BorrowedWorkerTask) {
        self.execute_broadcast_job(
            active_tasks,
            BroadcastJob::Borrowed(task),
            WorkerJob::Borrowed(task),
        );
    }

    /// Dispatches `tasks`: task [`CALLER_TASK_IDX`] runs on the calling thread while tasks
    /// `1..tasks.len()` run on persistent background workers, then waits at the spin-then-park
    /// barrier and propagates the first panic (lowest task index) to the caller (`L141.A.1`).
    ///
    /// Runs every task inline when there is nothing to fan out, when `tasks.len()` exceeds
    /// [`Self::num_threads`], or when called from inside a pool task (nested dispatch).
    pub fn execute_tasks(&self, tasks: Vec<BoxedWorkerTask>) {
        if tasks.is_empty() {
            return;
        }
        let fan_out = tasks.len() > 1
            && tasks.len() <= self.num_threads
            && !scope::is_current_thread_in_pool_task();
        if !fan_out {
            let caller_guard = scope::PoolTaskGuard::enter();
            let mut first_panic: Option<BoxedPanicPayload> = None;
            for (task_idx, task) in tasks.into_iter().enumerate() {
                if let Some(payload) = run_worker_job(WorkerJob::Once(task), task_idx)
                    && first_panic.is_none()
                {
                    first_panic = Some(payload);
                }
            }
            drop(caller_guard);
            if let Some(payload) = first_panic {
                resume_unwind(payload);
            }
            return;
        }

        #[cfg(not(target_arch = "wasm32"))]
        let mut serial_guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        #[cfg(target_arch = "wasm32")]
        let serial_guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        #[cfg(not(target_arch = "wasm32"))]
        self.maybe_pin_caller_thread(&mut serial_guard);
        let mut task_iter = tasks.into_iter();
        let Some(caller_task) = task_iter.next() else {
            return;
        };
        let mut active_workers = 0usize;
        for (slot, task) in self.shared.workers.iter().zip(task_iter) {
            let mut task_guard = slot
                .once_task
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *task_guard = Some(task);
            drop(task_guard);
            active_workers += 1;
        }
        self.finish_generation_barrier(
            active_workers,
            BroadcastJob::PerSlotOnce,
            WorkerJob::Once(caller_task),
        );
        drop(serial_guard);
    }

    /// Executes `f(worker_idx, row_range)` across statically partitioned rows of `0..total_rows` (`L141.A.1`).
    pub fn parallel_for_range<F>(&self, total_rows: usize, min_rows_per_worker: usize, f: F)
    where
        F: Fn(usize, Range<usize>) + Send + Sync + 'static,
    {
        self.parallel_for_rows_aligned(total_rows, min_rows_per_worker.max(1), 1, f);
    }

    /// Executes `f(worker_idx, row_range)` across dynamically claimed `chunk_rows` sub-ranges of
    /// `0..total_rows` using a single-slot broadcast and atomic range counter (`L190.C`).
    pub fn parallel_for_range_stealing<F>(&self, total_rows: usize, chunk_rows: usize, f: F)
    where
        F: Fn(usize, Range<usize>) + Send + Sync + 'static,
    {
        if total_rows == 0 {
            return;
        }
        let step = chunk_rows.max(1);
        let num_chunks = total_rows.div_ceil(step);
        let num_workers = self.num_threads.min(num_chunks).max(1);
        if cfg!(target_arch = "wasm32")
            || num_workers <= 1
            || scope::is_current_thread_in_pool_task()
        {
            let inline_guard = enter_outer_parallel_scope();
            f(0, 0..total_rows);
            drop(inline_guard);
            return;
        }
        let next_chunk = Arc::new(AtomicUsize::new(0));
        let f_arc = Arc::new(f);
        let shared_job: SharedWorkerTask = Arc::new(move |worker_idx| {
            loop {
                let claim = next_chunk.fetch_add(1, Ordering::Relaxed);
                let start = claim.saturating_mul(step);
                if start >= total_rows {
                    break;
                }
                let end = start.saturating_add(step).min(total_rows);
                f_arc(worker_idx, start..end);
            }
        });
        self.execute_shared_task(num_workers, shared_job);
    }

    /// Executes `f(worker_idx, row_range)` across alignment-padded static row partitions (`L141.A.1`).
    pub fn parallel_for_rows_aligned<F>(
        &self,
        total_rows: usize,
        min_rows_per_worker: usize,
        row_alignment: usize,
        f: F,
    ) where
        F: Fn(usize, Range<usize>) + Send + Sync + 'static,
    {
        if total_rows == 0 {
            return;
        }
        let max_by_min = total_rows.div_ceil(min_rows_per_worker.max(1));
        let num_workers = self.num_threads.min(max_by_min).max(1);
        if num_workers <= 1 {
            let inline_guard = enter_outer_parallel_scope();
            f(0, 0..total_rows);
            drop(inline_guard);
            return;
        }

        let mut active_tasks = 0usize;
        for w in 0..num_workers {
            if partition_rows_aligned(total_rows, num_workers, row_alignment, w).is_empty() {
                break;
            }
            active_tasks += 1;
        }
        if active_tasks <= 1 {
            let part = partition_rows_aligned(total_rows, num_workers, row_alignment, 0);
            if !part.is_empty() {
                f(0, part.range());
            }
            return;
        }

        let shared_job: SharedWorkerTask = Arc::new(move |worker_idx| {
            let part = partition_rows_aligned(total_rows, num_workers, row_alignment, worker_idx);
            if !part.is_empty() {
                f(worker_idx, part.range());
            }
        });
        self.execute_shared_task(active_tasks, shared_job);
    }

    /// Alias for [`Self::parallel_for_chunks_mut`] (`L141.A.1`).
    pub fn for_chunks_mut<T, F>(&self, slice: &mut [T], chunk_size: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Send + Sync,
    {
        self.parallel_for_chunks_mut(slice, chunk_size, f);
    }

    /// Executes `f(chunk_idx, chunk_mut)` in parallel over disjoint mutable sub-slices of `slice`
    /// in place without heap copies (`L141.A.1`, `L174.A.1`).
    pub fn parallel_for_chunks_mut<T, F>(&self, slice: &mut [T], chunk_size: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Send + Sync,
    {
        let step = chunk_size.max(1);
        if slice.is_empty() {
            return;
        }
        let num_chunks = slice.len().div_ceil(step);
        let num_workers = self.num_threads.min(num_chunks).max(1);
        if cfg!(target_arch = "wasm32")
            || num_workers <= 1
            || scope::is_current_thread_in_pool_task()
        {
            for (chunk_idx, chunk) in slice.chunks_mut(step).enumerate() {
                f(chunk_idx, chunk);
            }
            return;
        }
        crate::parallel_scoped::scoped_chunks_mut_on_pool(self, slice, step, f);
    }

    /// Executes `f(chunk_idx, chunk)` in parallel over read-only chunks of `slice` using dynamic
    /// atomic work-stealing via [`Self::parallel_for_range_stealing`] (`L141.A.1`, `L190.C`).
    pub fn parallel_for_chunks<T, F>(&self, slice: &[T], chunk_size: usize, f: F)
    where
        T: Send + Sync + Clone + 'static,
        F: Fn(usize, &[T]) + Send + Sync + 'static,
    {
        let step = chunk_size.max(1);
        if slice.is_empty() {
            return;
        }
        let num_chunks = slice.len().div_ceil(step);
        let num_workers = self.num_threads.min(num_chunks).max(1);
        if num_workers <= 1 {
            for (chunk_idx, chunk) in slice.chunks(step).enumerate() {
                f(chunk_idx, chunk);
            }
            return;
        }

        let shared_items: Arc<[T]> = Arc::from(slice);
        let f_arc = Arc::new(f);
        self.parallel_for_range_stealing(num_chunks, 1, move |_worker_idx, chunk_range| {
            for chunk_idx in chunk_range {
                let start = chunk_idx.saturating_mul(step).min(shared_items.len());
                let end = start.saturating_add(step).min(shared_items.len());
                if let Some(chunk) = shared_items.get(start..end) {
                    f_arc(chunk_idx, chunk);
                }
            }
        });
    }

    /// Evaluates `f(idx, item)` in parallel across `items` via [`Self::parallel_for_range_stealing`]
    /// and returns the ordered output vector (`L141.A.1`, `L190.C`).
    #[must_use]
    pub fn parallel_map<T, R, F>(&self, items: &[T], f: F) -> Vec<R>
    where
        T: Send + Sync + Clone + 'static,
        R: Send + 'static,
        F: Fn(usize, &T) -> R + Send + Sync + 'static,
    {
        const STEALING_CHUNKS_PER_WORKER: usize = 4;
        if items.is_empty() {
            return Vec::new();
        }
        let num_workers = self.num_threads.min(items.len()).max(1);
        if num_workers <= 1 {
            return items
                .iter()
                .enumerate()
                .map(|(idx, item)| f(idx, item))
                .collect();
        }

        let shared_items: Arc<[T]> = Arc::from(items);
        let f_arc = Arc::new(f);
        let item_count = items.len();
        let steal_chunk = item_count
            .div_ceil(
                num_workers
                    .saturating_mul(STEALING_CHUNKS_PER_WORKER)
                    .max(1),
            )
            .max(1);
        let partial_batches: SharedChunkResults<R> = Arc::new(Mutex::new(Vec::with_capacity(
            item_count.div_ceil(steal_chunk),
        )));
        let batches_ref = Arc::clone(&partial_batches);
        self.parallel_for_range_stealing(item_count, steal_chunk, move |_worker_idx, range| {
            if range.is_empty() {
                return;
            }
            let start_idx = range.start;
            let mut local_out = Vec::with_capacity(range.len());
            for idx in range {
                if let Some(item) = shared_items.get(idx) {
                    local_out.push(f_arc(idx, item));
                }
            }
            let mut guard = batches_ref.lock().unwrap_or_else(PoisonError::into_inner);
            guard.push((start_idx, local_out));
        });

        let mut collected = {
            let mut guard = partial_batches
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut *guard)
        };
        collected.sort_by_key(|(start_idx, _)| *start_idx);

        let mut out = Vec::with_capacity(items.len());
        for (_start_idx, batch) in collected {
            out.extend(batch);
        }
        out
    }
}

impl Drop for CpuThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for slot in &self.shared.workers {
            if let Some(th) = slot.thread_handle.get() {
                th.unpark();
            }
        }
        let mut handles_guard = self.handles.lock().unwrap_or_else(PoisonError::into_inner);
        for handle in handles_guard.drain(..) {
            handle.thread().unpark();
            if let Err(err) = handle.join() {
                tracing::debug!(?err, "CpuThreadPool worker panicked during shutdown join");
            }
        }
    }
}

/// Returns the cumulative number of [`CpuThreadPool`] worker threads spawned in this process (`L141.A.1`).
#[must_use]
pub fn total_pool_threads_spawned() -> usize {
    TOTAL_POOL_THREADS_SPAWNED.load(Ordering::Acquire)
}

fn run_worker_job(job: WorkerJob, task_idx: usize) -> Option<BoxedPanicPayload> {
    let outcome = match job {
        WorkerJob::Once(task) => catch_unwind(AssertUnwindSafe(|| task(task_idx))),
        WorkerJob::Shared(task) => catch_unwind(AssertUnwindSafe(|| task(task_idx))),
        WorkerJob::Borrowed(task) => catch_unwind(AssertUnwindSafe(task)),
    };
    outcome.err()
}

fn run_caller_job(job: WorkerJob, task_idx: usize) -> Option<BoxedPanicPayload> {
    let task_guard = scope::PoolTaskGuard::enter();
    let panic_payload = run_worker_job(job, task_idx);
    drop(task_guard);
    panic_payload
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_loop(slot_idx: usize, target_cpu: Option<u32>, shared: &PoolShared) {
    let Some(slot) = shared.workers.get(slot_idx) else {
        return;
    };
    if let Some(cpu_id) = target_cpu
        && affinity::pin_worker_thread(cpu_id)
    {
        slot.pinned_cpu.store(cpu_id as usize, Ordering::Release);
    }

    // Enter PoolTaskGuard once per persistent worker lifetime to avoid per-job RwLock writes.
    let worker_task_guard = scope::PoolTaskGuard::enter();
    let task_idx = slot_idx + FIRST_BACKGROUND_TASK_IDX;
    let mut last_gen = 0u64;

    'worker: loop {
        let mut spun = 0usize;
        let active_workers;
        loop {
            if shared.shutdown.load(Ordering::Acquire) {
                break 'worker;
            }
            let epoch = shared.dispatch_epoch.load(Ordering::Acquire);
            let cur_gen = epoch >> GENERATION_SHIFT;
            if cur_gen != last_gen {
                last_gen = cur_gen;
                active_workers = (epoch & ACTIVE_WORKERS_MASK) as usize;
                break;
            }
            if spun < SPIN_ITERS_BEFORE_PARK {
                spun += 1;
                std::hint::spin_loop();
            } else {
                slot.is_parked.store(true, Ordering::SeqCst);
                shared.parked_workers.fetch_add(1, Ordering::SeqCst);
                let check_gen = shared.dispatch_epoch.load(Ordering::SeqCst) >> GENERATION_SHIFT;
                if !shared.shutdown.load(Ordering::SeqCst) && check_gen == last_gen {
                    thread::park();
                }
                slot.is_parked.store(false, Ordering::Release);
                shared.parked_workers.fetch_sub(1, Ordering::AcqRel);
                spun = 0;
            }
        }

        if shared.shutdown.load(Ordering::Acquire) {
            break 'worker;
        }
        if slot_idx >= active_workers {
            continue;
        }

        let maybe_broadcast = {
            let guard = shared
                .broadcast_job
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };

        let maybe_job = match maybe_broadcast {
            Some(BroadcastJob::Shared(task)) => Some(WorkerJob::Shared(task)),
            Some(BroadcastJob::Borrowed(task)) => Some(WorkerJob::Borrowed(task)),
            Some(BroadcastJob::PerSlotOnce) => {
                let mut guard = slot
                    .once_task
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.take().map(WorkerJob::Once)
            }
            None => None,
        };

        if let Some(job) = maybe_job
            && let Some(payload) = run_worker_job(job, task_idx)
        {
            let mut panic_guard = slot
                .panic_slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *panic_guard = Some(payload);
            drop(panic_guard);
            shared.has_panic.store(true, Ordering::Release);
        }

        let prev = shared.pending_workers.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && shared.caller_parked.load(Ordering::SeqCst) {
            let maybe_caller = {
                let guard = shared
                    .caller_thread
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.clone()
            };
            if let Some(caller) = maybe_caller {
                caller.unpark();
            }
        }
    }

    drop(worker_task_guard);
}

#[cfg(test)]
mod caller_affinity_tests {
    use super::*;

    const TEST_POOL_THREADS: usize = 4;
    const TEST_DISPATCH_ROUNDS: usize = 8;
    const TEST_ROWS_PER_ROUND: usize = 32;
    const TEST_CALLER_THREADS: usize = 2;

    #[test]
    fn distinct_caller_threads_share_pool_and_claim_per_thread_affinity() {
        #[cfg(not(target_arch = "wasm32"))]
        let pool = {
            let mut pool = CpuThreadPool::new(TEST_POOL_THREADS);
            let cores = super::super::CpuTopology::physical_core_order();
            let candidate = match cores.first() {
                Some(&c) => c,
                None => 0,
            };
            pool.caller_cpu = Some(candidate);
            Arc::new(pool)
        };
        #[cfg(target_arch = "wasm32")]
        let pool = Arc::new(CpuThreadPool::new(TEST_POOL_THREADS));

        #[cfg(not(target_arch = "wasm32"))]
        let mut isolated_ledger = CallerPinLedger::default();
        #[cfg(not(target_arch = "wasm32"))]
        {
            // First claim on this OS thread triggers pinning; repeat claim skips syscall.
            assert!(isolated_ledger.claim_for_current_thread());
            assert!(!isolated_ledger.claim_for_current_thread());
        }

        let mut handles = Vec::with_capacity(TEST_CALLER_THREADS);
        for caller_idx in 0..TEST_CALLER_THREADS {
            let pool_ref = Arc::clone(&pool);
            handles.push(
                thread::Builder::new()
                    .name(format!("flm-caller-aff-test-{caller_idx}"))
                    .spawn(move || {
                        let caller_tid = thread::current().id();
                        for round in 0..TEST_DISPATCH_ROUNDS {
                            let seen_caller_task = Arc::new(AtomicBool::new(false));
                            let visited = Arc::new(AtomicUsize::new(0));
                            let seen_ref = Arc::clone(&seen_caller_task);
                            let visited_ref = Arc::clone(&visited);
                            pool_ref.parallel_for_range(
                                TEST_ROWS_PER_ROUND,
                                1,
                                move |task_idx, range| {
                                    if task_idx == CALLER_TASK_IDX
                                        && thread::current().id() == caller_tid
                                    {
                                        seen_ref.store(true, Ordering::Relaxed);
                                    }
                                    visited_ref.fetch_add(range.len(), Ordering::Relaxed);
                                },
                            );
                            assert_eq!(
                                visited.load(Ordering::Relaxed),
                                TEST_ROWS_PER_ROUND,
                                "caller {caller_idx} round {round} lost rows"
                            );
                            assert!(
                                seen_caller_task.load(Ordering::Relaxed),
                                "caller {caller_idx} round {round} did not run CALLER_TASK_IDX inline"
                            );
                        }
                        caller_tid
                    })
                    .expect("spawn caller test thread"),
            );
        }

        let mut caller_tids = Vec::with_capacity(TEST_CALLER_THREADS);
        for handle in handles {
            caller_tids.push(handle.join().expect("caller test thread panicked"));
        }
        assert_ne!(caller_tids[0], caller_tids[1]);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let guard = pool
                .dispatch_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for tid in &caller_tids {
                assert!(
                    guard.pinned_tids.contains(tid),
                    "distinct caller OS thread {tid:?} must be pinned independently"
                );
            }
            drop(guard);
        }
    }
}

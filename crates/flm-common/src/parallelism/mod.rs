//! Host thread parallelism capability probe and persistent `CpuThreadPool` (`L67.0.6`, `L83.A.2`, `L141.A.1`, `L190.C`).
//!
//! Replaces scattered `#[cfg(target_arch = "wasm32")]` gates around `std::thread::scope`
//! and `std::thread::available_parallelism` with a typed [`Parallelism`] capability,
//! a shared outer-scope guard that prevents nested worker forks, and a persistent
//! process-wide [`CpuThreadPool`] with physical-core/CCD affinity, single-slot broadcast,
//! static/stealing row partitioning, and a spin-then-park barrier
//! (`docs/design/llama_cpp_parity.md` §11.1, §11.3).

#[cfg(not(target_arch = "wasm32"))]
mod affinity;
mod pool;
mod scope;
mod topology;

use std::{
    num::NonZeroUsize,
    ops::Range,
    sync::{Arc, OnceLock},
};

pub use pool::{CpuThreadPool, total_pool_threads_spawned};
pub use scope::{
    ParallelScopeGuard, active_parallel_scopes, enter_outer_parallel_scope,
    try_enter_parallel_scope,
};
pub use topology::{
    CpuTopology, MAX_DEFAULT_COMPUTE_WORKERS, MAX_DEFAULT_GEMV_L3_DOMAINS, parse_cpu_list,
};

/// Default upper bound on auto-probed host worker threads when `FLM_CPU_THREADS` is unset.
pub const DEFAULT_MAX_SCOPED_THREADS: usize = MAX_DEFAULT_COMPUTE_WORKERS;

/// Hard upper bound on participating threads (caller + background workers) in a [`CpuThreadPool`].
pub const MAX_POOL_THREADS: usize = 64;

#[cfg(not(target_arch = "wasm32"))]
const ENV_FLM_CPU_THREADS: &str = "FLM_CPU_THREADS";

/// Bounded spin-loop iterations before a worker or caller thread transitions to `std::thread::park()` (`L141.A.1`).
pub const SPIN_ITERS_BEFORE_PARK: usize = 262_144;

/// Task index executed inline by the dispatching (caller) thread.
pub const CALLER_TASK_IDX: usize = 0;

/// Task index run by background worker slot `0`; slot `s` runs task `s + FIRST_BACKGROUND_TASK_IDX`.
pub const FIRST_BACKGROUND_TASK_IDX: usize = 1;

static CACHED_PARALLELISM: OnceLock<Parallelism> = OnceLock::new();

/// Execution parallelism capability of the current host or Web Worker environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Parallelism {
    /// Single-threaded / sequential execution (e.g. `wasm32` Web Worker without cross-origin isolation, or 1 core).
    Sequential,
    /// Multi-threaded execution with up to `threads` hardware threads via [`CpuThreadPool`].
    ScopedThreads {
        /// Available worker thread count (`>= 2`).
        threads: NonZeroUsize,
    },
}

impl Parallelism {
    #[cfg(target_arch = "wasm32")]
    fn probe_environment() -> Self {
        tracing::trace!("wasm32 environment defaults to Sequential parallelism");
        Self::Sequential
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn probe_environment() -> Self {
        match std::env::var(ENV_FLM_CPU_THREADS) {
            Ok(raw) => match raw.trim().parse::<usize>() {
                Ok(parsed) => {
                    let clamped = parsed.min(MAX_POOL_THREADS);
                    return match NonZeroUsize::new(clamped) {
                        Some(n) if n.get() > 1 => Self::ScopedThreads { threads: n },
                        _ => Self::Sequential,
                    };
                }
                Err(err) => {
                    tracing::debug!(raw = %raw, error = %err, "invalid FLM_CPU_THREADS integer; falling back to CpuTopology");
                }
            },
            Err(err) => {
                tracing::trace!(error = %err, "FLM_CPU_THREADS not set; probing CpuTopology");
            }
        }
        let capped = CpuTopology::detect()
            .compute_worker_cap()
            .min(DEFAULT_MAX_SCOPED_THREADS);
        match NonZeroUsize::new(capped) {
            Some(threads) if threads.get() > 1 => Self::ScopedThreads { threads },
            _ => Self::Sequential,
        }
    }

    /// Returns the detected [`CpuTopology`] (logical CPUs, physical cores, L3/CCD domains).
    #[must_use]
    pub fn topology() -> &'static CpuTopology {
        CpuTopology::detect()
    }

    /// Probes (and caches) the current execution environment for available hardware thread parallelism.
    #[must_use]
    pub fn current() -> Self {
        *CACHED_PARALLELISM.get_or_init(Self::probe_environment)
    }

    /// Returns the host/worker parallelism capability for launching a new scope (`Sequential` when
    /// already inside an active [`ParallelScopeGuard`]).
    #[must_use]
    pub fn host() -> Self {
        if active_parallel_scopes() > 0 {
            Self::Sequential
        } else {
            Self::current()
        }
    }

    /// Returns the number of effective worker threads (`1` when [`Self::Sequential`]).
    #[must_use]
    pub const fn worker_count(self) -> usize {
        match self {
            Self::Sequential => 1,
            Self::ScopedThreads { threads } => threads.get(),
        }
    }

    /// Returns the CCD/L3-aware worker count for memory-bandwidth-bound `M == 1` GEMV (`1` when [`Self::Sequential`]).
    #[must_use]
    pub fn gemv_worker_count(self) -> usize {
        match self {
            Self::Sequential => 1,
            Self::ScopedThreads { threads } => {
                let ccd_cap = CpuTopology::detect().gemv_worker_cap();
                threads.get().min(ccd_cap).max(1)
            }
        }
    }

    /// Returns the CCD/L3-aware GEMV worker count for launching a new outer scope (`1` inside an active scope).
    #[must_use]
    pub fn host_gemv_worker_count() -> usize {
        Self::host().gemv_worker_count()
    }

    /// Returns `true` if multi-threaded execution (OS worker threads) is supported.
    #[must_use]
    pub const fn supports_threads(self) -> bool {
        matches!(self, Self::ScopedThreads { .. })
    }

    /// Clamps a requested worker pool size (`requested`) to the capability of this environment.
    #[must_use]
    pub const fn effective_pool_threads(self, requested: usize) -> usize {
        match self {
            Self::Sequential => 0,
            Self::ScopedThreads { threads } => {
                if requested <= threads.get() {
                    requested
                } else {
                    threads.get()
                }
            }
        }
    }
}

/// Static row partition assigned to a single worker in [`CpuThreadPool`] (`L141.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StaticRowPartition {
    /// Worker index (`0..num_workers`).
    pub worker_idx: usize,
    /// Starting row index (`0..=total_rows`).
    pub row_offset: usize,
    /// Number of rows assigned to this worker.
    pub row_count: usize,
}

impl StaticRowPartition {
    /// Returns `true` when this worker has zero assigned rows.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    /// Exclusive ending row index (`row_offset + row_count`).
    #[must_use]
    pub const fn end_row(&self) -> usize {
        self.row_offset.saturating_add(self.row_count)
    }

    /// Contiguous row range (`row_offset..end_row()`).
    #[must_use]
    pub const fn range(&self) -> Range<usize> {
        self.row_offset..self.end_row()
    }
}

/// Computes the static row partition for `worker_idx` across `total_rows` and `num_workers` (`L141.A.1`).
#[must_use]
pub const fn partition_rows(
    total_rows: usize,
    num_workers: usize,
    worker_idx: usize,
) -> StaticRowPartition {
    partition_rows_aligned(total_rows, num_workers, 1, worker_idx)
}

/// Computes an alignment-padded static row partition (e.g. `row_alignment = 4` for 4-row SIMD tiles, `L141.A.1`).
#[must_use]
pub const fn partition_rows_aligned(
    total_rows: usize,
    num_workers: usize,
    row_alignment: usize,
    worker_idx: usize,
) -> StaticRowPartition {
    let workers = if num_workers == 0 { 1 } else { num_workers };
    let align = if row_alignment == 0 { 1 } else { row_alignment };
    if worker_idx >= workers || total_rows == 0 {
        return StaticRowPartition {
            worker_idx,
            row_offset: total_rows,
            row_count: 0,
        };
    }
    let unaligned = total_rows.div_ceil(workers);
    let rows_per_worker = unaligned.div_ceil(align).saturating_mul(align);
    let start = worker_idx.saturating_mul(rows_per_worker);
    let row_offset = if start > total_rows {
        total_rows
    } else {
        start
    };
    let rem = total_rows.saturating_sub(row_offset);
    let row_count = if rem < rows_per_worker {
        rem
    } else {
        rows_per_worker
    };
    StaticRowPartition {
        worker_idx,
        row_offset,
        row_count,
    }
}

/// Returns the process-wide persistent [`CpuThreadPool`] (`L141.A.1`).
#[must_use]
pub fn global_cpu_thread_pool() -> Arc<CpuThreadPool> {
    CpuThreadPool::global()
}

/// Reconfigures the process-wide [`CpuThreadPool`] to `num_threads` workers (`L141.A.1`, `L141.A.2`).
#[must_use]
pub fn reconfigure_global_cpu_thread_pool(num_threads: usize) -> Arc<CpuThreadPool> {
    CpuThreadPool::reconfigure_global(num_threads)
}

/// Executes `f(worker_idx, row_range)` across the global persistent [`CpuThreadPool`] when outer
/// parallel scope permits, or sequentially on the caller thread otherwise (`L141.A.1`).
pub fn parallel_for_range<F>(total_rows: usize, min_rows_per_worker: usize, f: F)
where
    F: Fn(usize, Range<usize>) + Send + Sync + 'static,
{
    if total_rows == 0 {
        return;
    }
    if !cfg!(target_arch = "wasm32")
        && let Some(scope_guard) = try_enter_parallel_scope()
    {
        CpuThreadPool::global().parallel_for_range(total_rows, min_rows_per_worker, f);
        drop(scope_guard);
    } else {
        let inline_guard = enter_outer_parallel_scope();
        f(0, 0..total_rows);
        drop(inline_guard);
    }
}

/// Executes `f(worker_idx, row_range)` across dynamically claimed `chunk_rows` sub-ranges on the
/// global persistent [`CpuThreadPool`] (`L190.C`).
///
/// Falls back sequentially on the caller thread when nested inside an active parallel scope or on `wasm32`.
pub fn parallel_for_range_stealing<F>(total_rows: usize, chunk_rows: usize, f: F)
where
    F: Fn(usize, Range<usize>) + Send + Sync + 'static,
{
    if total_rows == 0 {
        return;
    }
    if !cfg!(target_arch = "wasm32")
        && let Some(scope_guard) = try_enter_parallel_scope()
    {
        CpuThreadPool::global().parallel_for_range_stealing(total_rows, chunk_rows, f);
        drop(scope_guard);
    } else {
        let inline_guard = enter_outer_parallel_scope();
        f(0, 0..total_rows);
        drop(inline_guard);
    }
}

/// Executes `f(chunk_idx, chunk_mut)` in place over disjoint mutable chunks of `slice` via the
/// global persistent [`CpuThreadPool`] (`L141.A.1`, `L174.A.1`).
pub fn parallel_for_chunks_mut<T, F>(slice: &mut [T], chunk_size: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Send + Sync,
{
    let step = chunk_size.max(1);
    if slice.is_empty() {
        return;
    }
    let num_chunks = slice.len().div_ceil(step);
    if !cfg!(target_arch = "wasm32")
        && num_chunks > 1
        && CpuThreadPool::global_num_threads() > 1
        && let Some(scope_guard) = try_enter_parallel_scope()
    {
        let pool = CpuThreadPool::global();
        crate::parallel_scoped::scoped_chunks_mut_on_pool(pool.as_ref(), slice, step, f);
        drop(scope_guard);
    } else {
        let inline_guard = enter_outer_parallel_scope();
        for (chunk_idx, chunk) in slice.chunks_mut(step).enumerate() {
            f(chunk_idx, chunk);
        }
        drop(inline_guard);
    }
}

/// Executes `f(chunk_idx, chunk)` over read-only chunks of `slice` via the global persistent
/// [`CpuThreadPool`] (`L141.A.1`).
pub fn parallel_for_chunks<T, F>(slice: &[T], chunk_size: usize, f: F)
where
    T: Send + Sync + Clone + 'static,
    F: Fn(usize, &[T]) + Send + Sync + 'static,
{
    let step = chunk_size.max(1);
    if slice.is_empty() {
        return;
    }
    if !cfg!(target_arch = "wasm32")
        && let Some(scope_guard) = try_enter_parallel_scope()
    {
        CpuThreadPool::global().parallel_for_chunks(slice, step, f);
        drop(scope_guard);
    } else {
        let inline_guard = enter_outer_parallel_scope();
        for (chunk_idx, chunk) in slice.chunks(step).enumerate() {
            f(chunk_idx, chunk);
        }
        drop(inline_guard);
    }
}

/// Evaluates `f(idx, item)` across `items` via the global persistent [`CpuThreadPool`] (`L141.A.1`).
#[must_use]
pub fn parallel_map<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Send + Sync + Clone + 'static,
    R: Send + 'static,
    F: Fn(usize, &T) -> R + Send + Sync + 'static,
{
    if items.is_empty() {
        return Vec::new();
    }
    if !cfg!(target_arch = "wasm32")
        && let Some(scope_guard) = try_enter_parallel_scope()
    {
        let out = CpuThreadPool::global().parallel_map(items, f);
        drop(scope_guard);
        out
    } else {
        items
            .iter()
            .enumerate()
            .map(|(idx, item)| f(idx, item))
            .collect()
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod in_place_tests;

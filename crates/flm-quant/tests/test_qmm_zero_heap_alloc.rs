// verification-level: V5
//! `L83.A.2` — Zero Heap Allocations on Repeated `qmm` Calls & Bounded CPU Parallelism
//! (`crates/flm-quant/src/matmul.rs`).
//!
//! Verifies:
//! 1. Repeated `qmm` and `qmm_single_thread` calls reuse thread-local scratch buffers (`all_sums`
//!    and `staged`) and perform `0` heap allocations on the hot path.
//! 2. When an outer parallel scope (`enter_outer_parallel_scope`) is active, inner `qmm` / `qmv`
//!    invocations automatically execute single-threaded (`qmm_single_thread`) without spawning
//!    nested `16 × 16` OS thread scopes, keeping active worker threads `<= available_parallelism`.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

use flm_quant::{
    QuantizedMatrix,
    matmul::{
        MIN_PARALLEL_WORDS, QuantizedShape, active_matmul_workers, active_parallel_scopes,
        enter_outer_parallel_scope, peak_matmul_workers, qmm, qmm_single_thread,
        reset_peak_matmul_workers, warm_qmm_thread_local_scratch,
    },
};

struct CountingAllocator;

static TRACK_ALLOCS: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while incrementing an atomic counter when enabled.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwards identical layout to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwards identical layout to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwards identical pointer, layout, and new_size to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwards identical pointer and layout to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[test]
fn test_qmm_zero_heap_allocations_and_no_nested_thread_scopes() {
    let in_features = 2048usize;
    let out_features = 128usize;
    let group_size = 64usize;
    let num_tokens = 8usize;

    let shape = QuantizedShape {
        in_features,
        out_features,
        group_size,
    };
    assert!(
        shape.total_words() >= MIN_PARALLEL_WORDS,
        "Test matrix must reach MIN_PARALLEL_WORDS ({MIN_PARALLEL_WORDS}) so parallel qmm would spawn threads if unguarded"
    );

    let w_q = vec![0x1234_5678u32; shape.total_words()];
    let scales = vec![1.0f32; shape.total_groups()];
    let biases = vec![0.0f32; shape.total_groups()];
    let matrix = QuantizedMatrix {
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        shape,
    };

    let x = vec![0.25f32; num_tokens * in_features];
    let mut y = vec![0.0f32; num_tokens * out_features];

    // Pre-warm thread-local scratch and lazy statics once before enabling allocation tracking.
    warm_qmm_thread_local_scratch(
        num_tokens * shape.groups_per_row(),
        num_tokens * out_features,
    );
    qmm_single_thread(&x, &matrix, num_tokens, &mut y).expect("warm-up qmm_single_thread");

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK_ALLOCS.store(true, Ordering::SeqCst);

    for _ in 0..32 {
        qmm_single_thread(&x, &matrix, num_tokens, &mut y).expect("qmm_single_thread hot loop");
        let _outer_guard = enter_outer_parallel_scope();
        qmm(&x, &matrix, num_tokens, &mut y).expect("qmm hot loop in outer scope");
    }

    TRACK_ALLOCS.store(false, Ordering::SeqCst);
    let measured_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        measured_allocs, 0,
        "Repeated qmm / qmm_single_thread calls must perform 0 heap allocations, saw {measured_allocs}"
    );

    // Verify outer parallel scope prevents nested thread scopes and bounds active workers <= Parallelism::current.worker_count
    let avail = flm_common::Parallelism::current().worker_count();
    let outer_workers = avail;
    let active_workers = AtomicUsize::new(0);
    let peak_workers = AtomicUsize::new(0);
    let max_scope_depth = AtomicUsize::new(0);
    reset_peak_matmul_workers();

    {
        let _outer_guard = enter_outer_parallel_scope();
        assert_eq!(active_parallel_scopes(), 1);
        std::thread::scope(|s| {
            for _ in 0..outer_workers {
                let x_ref = &x;
                let mat_ref = &matrix;
                let active_ref = &active_workers;
                let peak_ref = &peak_workers;
                let depth_ref = &max_scope_depth;
                s.spawn(move || {
                    // `L184.C.2`: parallel scopes are isolated per thread (`ThreadId`), so each
                    // custom outer OS worker marks itself as an active outer parallel scope.
                    let _worker_scope = enter_outer_parallel_scope();
                    let cur = active_ref.fetch_add(1, Ordering::SeqCst) + 1;
                    peak_ref.fetch_max(cur, Ordering::SeqCst);
                    depth_ref.fetch_max(active_parallel_scopes(), Ordering::SeqCst);
                    let mut local_y = vec![0.0f32; num_tokens * out_features];
                    qmm(x_ref, mat_ref, num_tokens, &mut local_y)
                        .expect("inner qmm inside outer parallel scope");
                    depth_ref.fetch_max(active_parallel_scopes(), Ordering::SeqCst);
                    active_ref.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
    }

    assert_eq!(active_parallel_scopes(), 0);
    assert_eq!(active_matmul_workers(), 0);
    assert_eq!(
        peak_matmul_workers(),
        0,
        "Inner qmm calls must not spawn nested matmul worker threads when an outer parallel scope is active"
    );
    assert_eq!(
        max_scope_depth.load(Ordering::SeqCst),
        1,
        "Inner qmm calls must not enter nested parallel scopes when outer scope is active"
    );
    let recorded_peak = peak_workers.load(Ordering::SeqCst) + peak_matmul_workers();
    assert!(
        recorded_peak <= avail,
        "Active worker threads ({recorded_peak}) must never exceed available_parallelism ({avail})"
    );

    // Also verify `flm_common::parallel_scoped` pool workers automatically suppress nested `qmm`
    // worker forks without requiring manual per-worker `enter_outer_parallel_scope()` calls.
    reset_peak_matmul_workers();
    let mut pool_outputs = vec![0.0f32; outer_workers * num_tokens * out_features];
    flm_common::parallel_scoped::scoped_chunks_mut(
        &mut pool_outputs,
        num_tokens * out_features,
        |_worker_idx, local_y| {
            assert!(
                active_parallel_scopes() >= 1,
                "CpuThreadPool worker must report active outer parallel scope"
            );
            qmm(&x, &matrix, num_tokens, local_y).expect("inner qmm inside CpuThreadPool worker");
        },
    );
    assert_eq!(active_parallel_scopes(), 0);
    assert_eq!(active_matmul_workers(), 0);
    assert_eq!(
        peak_matmul_workers(),
        0,
        "Inner qmm calls inside CpuThreadPool workers must not spawn nested matmul worker threads"
    );
}

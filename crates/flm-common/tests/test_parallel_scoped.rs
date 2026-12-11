// verification-level: V5
//! Zero-copy dynamic parallel loops write every element exactly once, in place.
//!
//! Verifies [`scoped_chunks_mut`], [`scoped_chunks_mut_ordered`] and [`scoped_column_blocks_mut`]
//! (column-only and token-split blocks) against serial references for ragged shapes and several
//! pool sizes, that nested calls run inline instead of deadlocking, and that a panicking chunk
//! propagates to the caller after the other chunks finished.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{
    Mutex, MutexGuard, PoisonError,
    atomic::{AtomicUsize, Ordering},
};

use flm_common::{
    parallel_scoped::{
        ClaimOrder, ColumnSplit, scoped_chunks_mut, scoped_chunks_mut_ordered,
        scoped_column_blocks_mut,
    },
    parallelism::reconfigure_global_cpu_thread_pool,
};

/// Serializes tests in this binary that reconfigure or dispatch on the process-wide CPU pool.
static GLOBAL_POOL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Pool sizes exercised (single-threaded, typical, more threads than chunks).
const POOL_SIZES: [usize; 3] = [1, 4, 8];
/// `(len, chunk_len)` pairs including ragged tails and single-chunk inputs.
const CHUNK_CASES: [(usize, usize); 5] = [(0, 4), (1, 4), (7, 3), (64, 8), (1_000, 7)];
/// `(rows, row_len, block_cols)` matrix cases including ragged column blocks.
const BLOCK_CASES: [(usize, usize, usize); 4] =
    [(1, 5, 2), (3, 64, 8), (17, 100, 24), (512, 40, 40)];
/// Rows per block of the token-split cases (`ALL_ROWS` keeps whole columns).
const BLOCK_ROWS: [usize; 4] = [ColumnSplit::<usize>::ALL_ROWS, 1, 4, 5];
/// Index of the chunk that panics in the propagation test.
const PANIC_CHUNK: usize = 3;
/// Chunks in the propagation test.
const PANIC_CASE_CHUNKS: usize = 16;

/// Acquires [`GLOBAL_POOL_TEST_LOCK`], recovering the guard if a previous test panicked.
fn acquire_global_pool_lock() -> MutexGuard<'static, ()> {
    GLOBAL_POOL_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Element value written by chunk `chunk_idx` at local offset `offset` (unique per element).
fn tag(chunk_idx: usize, offset: usize) -> usize {
    chunk_idx * 1_000_000 + offset
}

#[test]
fn chunks_cover_every_element_once() {
    let pool_guard = acquire_global_pool_lock();
    for threads in POOL_SIZES {
        let pool = reconfigure_global_cpu_thread_pool(threads);
        assert_eq!(pool.num_threads(), threads, "pool size");
        for (len, chunk_len) in CHUNK_CASES {
            for order in [ClaimOrder::Ascending, ClaimOrder::Descending] {
                let visits = AtomicUsize::new(0);
                let mut data = vec![usize::MAX; len];
                scoped_chunks_mut_ordered(&mut data, chunk_len, order, |chunk_idx, chunk| {
                    visits.fetch_add(chunk.len(), Ordering::Relaxed);
                    for (offset, slot) in chunk.iter_mut().enumerate() {
                        *slot = tag(chunk_idx, offset);
                    }
                });
                let want: Vec<usize> = (0..len)
                    .map(|i| tag(i.div_euclid(chunk_len), i % chunk_len))
                    .collect();
                assert_eq!(
                    data, want,
                    "threads {threads} len {len} chunk {chunk_len} {order:?}"
                );
                assert_eq!(
                    visits.load(Ordering::Relaxed),
                    len,
                    "each element visited once"
                );
            }
        }
    }
    drop(pool_guard);
}

#[test]
fn descending_order_claims_the_last_chunk_first() {
    let pool_guard = acquire_global_pool_lock();
    let pool = reconfigure_global_cpu_thread_pool(POOL_SIZES[0]);
    assert_eq!(
        pool.num_threads(),
        POOL_SIZES[0],
        "a serial pool claims in order"
    );
    let mut data = vec![0usize; PANIC_CASE_CHUNKS];
    let claims = AtomicUsize::new(0);
    scoped_chunks_mut_ordered(&mut data, 1, ClaimOrder::Descending, |_chunk_idx, chunk| {
        if let Some(slot) = chunk.first_mut() {
            *slot = claims.fetch_add(1, Ordering::Relaxed);
        }
    });
    let want: Vec<usize> = (0..PANIC_CASE_CHUNKS).rev().collect();
    assert_eq!(data, want, "chunk i is the (n - 1 - i)-th claim");
    drop(pool_guard);
}

#[test]
fn column_blocks_cover_every_element_once() {
    let pool_guard = acquire_global_pool_lock();
    for threads in POOL_SIZES {
        let pool = reconfigure_global_cpu_thread_pool(threads);
        assert_eq!(pool.num_threads(), threads, "pool size");
        for ((rows, row_len, block_cols), block_rows) in BLOCK_CASES
            .into_iter()
            .flat_map(|case| BLOCK_ROWS.map(|r| (case, r)))
        {
            let visits = AtomicUsize::new(0);
            let mut data = vec![usize::MAX; rows * row_len];
            let split = ColumnSplit {
                data: &mut data,
                row_len,
                block_cols,
                block_rows,
            };
            scoped_column_blocks_mut(split, |block_idx, mut block| {
                assert_eq!(block.col_start(), block_idx * block_cols, "block start");
                assert!(block.rows() <= block_rows.min(rows), "block rows");
                assert!(block.row_mut(block.rows()).is_none(), "row past the end");
                let (row_start, col_start) = (block.row_start(), block.col_start());
                for row in 0..block.rows() {
                    if let Some(cells) = block.row_mut(row) {
                        visits.fetch_add(cells.len(), Ordering::Relaxed);
                        for (offset, cell) in cells.iter_mut().enumerate() {
                            *cell = (row_start + row) * row_len + col_start + offset;
                        }
                    }
                }
            });
            let want: Vec<usize> = (0..rows * row_len).collect();
            let shape = format!("{rows}x{row_len}/{block_cols}x{block_rows}");
            assert_eq!(data, want, "threads {threads} shape {shape}");
            assert_eq!(
                visits.load(Ordering::Relaxed),
                rows * row_len,
                "{shape} visits"
            );
        }
    }
    drop(pool_guard);
}

#[test]
fn nested_calls_run_inline() {
    let pool_guard = acquire_global_pool_lock();
    let pool = reconfigure_global_cpu_thread_pool(POOL_SIZES[2]);
    assert!(pool.num_threads() > 1, "needs a multi-threaded pool");
    let mut outer = vec![0usize; 64];
    scoped_chunks_mut(&mut outer, 8, |chunk_idx, chunk| {
        scoped_chunks_mut(chunk, 2, |inner_idx, inner| {
            for slot in inner.iter_mut() {
                *slot = chunk_idx * 10 + inner_idx;
            }
        });
    });
    let want: Vec<usize> = (0_usize..64_usize)
        .map(|i| i.div_euclid(8) * 10 + (i % 8).div_euclid(2))
        .collect();
    assert_eq!(outer, want);
    drop(pool_guard);
}

#[test]
fn panic_propagates_after_all_chunks_finish() {
    let pool_guard = acquire_global_pool_lock();
    let pool = reconfigure_global_cpu_thread_pool(POOL_SIZES[1]);
    assert!(pool.num_threads() > 1, "needs a multi-threaded pool");
    let finished = AtomicUsize::new(0);
    let mut data = vec![0u8; PANIC_CASE_CHUNKS];
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        scoped_chunks_mut(&mut data, 1, |chunk_idx, _chunk| {
            assert_ne!(chunk_idx, PANIC_CHUNK, "injected chunk failure");
            finished.fetch_add(1, Ordering::Relaxed);
        });
    }));
    assert!(outcome.is_err(), "the chunk panic must reach the caller");
    let done = finished.load(Ordering::Relaxed);
    assert!(
        done < PANIC_CASE_CHUNKS,
        "the panicking chunk must not count as finished"
    );
    let mut after = vec![0u8; PANIC_CASE_CHUNKS];
    scoped_chunks_mut(&mut after, 1, |_chunk_idx, chunk| {
        if let Some(slot) = chunk.first_mut() {
            *slot = 1;
        }
    });
    assert!(
        after.iter().all(|&v| v == 1),
        "the pool must stay usable after a panic"
    );
    drop(pool_guard);
}

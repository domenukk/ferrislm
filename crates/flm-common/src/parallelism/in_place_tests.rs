use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    thread,
};

use super::*;

const TEST_POOL_THREADS: usize = 4;
const TOTAL_SLOTS: usize = 64;
const CHUNK_STEP: usize = 16;
const RAGGED_STEP: usize = 15;
const CHUNK_BONUS_SCALE: usize = 100;
const RAGGED_INCREMENT: usize = 1;
const SAMPLE_IDX_SECOND_CHUNK: usize = 16;
const SAMPLE_IDX_FOURTH_CHUNK: usize = 48;
const SAMPLE_IDX_LAST_SLOT: usize = TOTAL_SLOTS - 1;

const NESTED_LEN: usize = 8;
const NESTED_STEP: usize = 2;

#[derive(Debug, PartialEq, Eq)]
struct TrackedSlot(usize);

#[test]
fn parallel_for_chunks_mut_mutates_disjoint_slices_in_place() {
    let pool = CpuThreadPool::new(TEST_POOL_THREADS);
    let is_multithreaded = pool.num_threads() > 1;
    assert_eq!(pool.completed_generations(), 0);

    let mut slots: Vec<TrackedSlot> = (0..TOTAL_SLOTS).map(TrackedSlot).collect();
    let base_addr = slots.as_ptr().addr();
    let elem_size = size_of::<TrackedSlot>();
    let min_scopes = AtomicUsize::new(usize::MAX);
    let saw_non_seq_host = AtomicBool::new(false);
    let saw_nested_scope_enter = AtomicBool::new(false);

    pool.parallel_for_chunks_mut(&mut slots, CHUNK_STEP, |chunk_idx, chunk| {
        let expected_addr = base_addr + chunk_idx * CHUNK_STEP * elem_size;
        assert_eq!(
            chunk.as_ptr().addr(),
            expected_addr,
            "chunk {chunk_idx} must point directly into original slice without heap copy"
        );
        min_scopes.fetch_min(active_parallel_scopes(), Ordering::Relaxed);
        if Parallelism::host() != Parallelism::Sequential {
            saw_non_seq_host.store(true, Ordering::Relaxed);
        }
        if try_enter_parallel_scope().is_some() {
            saw_nested_scope_enter.store(true, Ordering::Relaxed);
        }
        let worker_tid = thread::current().id();
        let mut nested = [0_usize; NESTED_LEN];
        parallel_for_chunks_mut(&mut nested, NESTED_STEP, |inner_idx, inner| {
            assert_eq!(
                thread::current().id(),
                worker_tid,
                "nested parallel_for_chunks_mut inside worker must run inline"
            );
            for item in inner.iter_mut() {
                *item = inner_idx + RAGGED_INCREMENT;
            }
        });
        assert_eq!(nested[0], RAGGED_INCREMENT);
        for slot in chunk.iter_mut() {
            slot.0 += chunk_idx * CHUNK_BONUS_SCALE;
        }
    });
    if is_multithreaded {
        assert!(
            pool.completed_generations() >= 1,
            "standalone pool.parallel_for_chunks_mut must dispatch on self and increment completed_generations (got {})",
            pool.completed_generations()
        );
        assert!(
            min_scopes.load(Ordering::Relaxed) >= 1,
            "active_parallel_scopes() must be >= 1 inside multi-threaded parallel_for_chunks_mut"
        );
        assert!(
            !saw_non_seq_host.load(Ordering::Relaxed),
            "Parallelism::host() must be Sequential inside parallel_for_chunks_mut"
        );
        assert!(
            !saw_nested_scope_enter.load(Ordering::Relaxed),
            "try_enter_parallel_scope() must return None inside parallel_for_chunks_mut"
        );
    }
    assert_eq!(
        slots[SAMPLE_IDX_SECOND_CHUNK],
        TrackedSlot(CHUNK_BONUS_SCALE + SAMPLE_IDX_SECOND_CHUNK)
    );
    assert_eq!(
        slots[SAMPLE_IDX_FOURTH_CHUNK],
        TrackedSlot(3 * CHUNK_BONUS_SCALE + SAMPLE_IDX_FOURTH_CHUNK)
    );

    verify_ragged_for_chunks_mut(&pool, &mut slots, is_multithreaded);
}

fn verify_ragged_for_chunks_mut(
    pool: &CpuThreadPool,
    slots: &mut [TrackedSlot],
    is_multithreaded: bool,
) {
    let elem_size = size_of::<TrackedSlot>();
    let gen_before = pool.completed_generations();
    let ragged_base = slots.as_ptr().addr();
    let ragged_min_scopes = AtomicUsize::new(usize::MAX);
    pool.for_chunks_mut(slots, RAGGED_STEP, |chunk_idx, chunk| {
        let expected_addr = ragged_base + chunk_idx * RAGGED_STEP * elem_size;
        assert_eq!(
            chunk.as_ptr().addr(),
            expected_addr,
            "ragged chunk {chunk_idx} must execute in place"
        );
        ragged_min_scopes.fetch_min(active_parallel_scopes(), Ordering::Relaxed);
        for slot in chunk.iter_mut() {
            slot.0 += RAGGED_INCREMENT;
        }
    });
    if is_multithreaded {
        assert!(
            pool.completed_generations() > gen_before,
            "standalone pool.for_chunks_mut must also advance completed_generations"
        );
        assert!(
            ragged_min_scopes.load(Ordering::Relaxed) >= 1,
            "active_parallel_scopes() must be >= 1 inside multi-threaded for_chunks_mut"
        );
    }
    assert_eq!(slots[0], TrackedSlot(RAGGED_INCREMENT));
    assert_eq!(
        slots[SAMPLE_IDX_SECOND_CHUNK],
        TrackedSlot(CHUNK_BONUS_SCALE + SAMPLE_IDX_SECOND_CHUNK + RAGGED_INCREMENT)
    );
    assert_eq!(
        slots[SAMPLE_IDX_LAST_SLOT],
        TrackedSlot(3 * CHUNK_BONUS_SCALE + SAMPLE_IDX_LAST_SLOT + RAGGED_INCREMENT)
    );
}

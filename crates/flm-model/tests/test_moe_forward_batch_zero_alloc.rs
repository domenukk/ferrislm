// verification-level: V5
//! Acceptance test for `L83.A.10` (formerly `L86.A.2`): Eliminate Per-Layer Heap Allocations in `MoeBlock::forward_batch`
//! via `MoeBatchScratch` across a 23-layer M = 64 forward pass.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use flm_model::modules::moe::MoeBlock;

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn note_alloc() {
    let _recorded = TRACK_ALLOCS.try_with(|tracking| {
        if tracking.get() {
            let _updated = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
        }
    });
}

fn begin_alloc_tracking() {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
}

fn finish_alloc_tracking() -> usize {
    TRACK_ALLOCS.with(|t| t.set(false));
    ALLOC_COUNT.with(Cell::get)
}

// SAFETY: Delegates to `System` while incrementing a thread-local counter when tracking is active.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_alloc();
        // SAFETY: Passed through to system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_alloc();
        // SAFETY: Passed through to system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_alloc();
        // SAFETY: Passed through to system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Passed through to system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const NUM_LAYERS: usize = 23;
const BATCH_SIZE: usize = 64;
const HIDDEN_SIZE: usize = 64;
const MOE_INTERMEDIATE: usize = 64;
const NUM_EXPERTS: usize = 64;
const TOP_K: usize = 8;
const INITIAL_INPUT_VAL: f32 = 0.5;

static SERIAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_23_layer_moe_forward_batch_zero_alloc() {
    let _lock = SERIAL_LOCK.lock().expect("serial lock");
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for _ in 0..NUM_LAYERS {
        layers.push(MoeBlock::zeros(
            HIDDEN_SIZE,
            MOE_INTERMEDIATE,
            NUM_EXPERTS,
            TOP_K,
        ));
    }
    assert_eq!(layers.len(), NUM_LAYERS);

    let total_elements = BATCH_SIZE * HIDDEN_SIZE;
    let mut h_buf_a = vec![INITIAL_INPUT_VAL; total_elements];
    let mut h_buf_b = vec![0.0f32; total_elements];

    // Warm up all 23 layers once for M = 64 so internal batch scratch buffers are allocated.
    for layer in &layers {
        layer.ensure_batch_scratch(BATCH_SIZE);
        layer.forward_batch(&h_buf_a, BATCH_SIZE, &mut h_buf_b);
        h_buf_a.copy_from_slice(&h_buf_b);
    }

    // Reset allocation counter and enable tracking.
    begin_alloc_tracking();

    // Execute the full 23-layer forward batch pass.
    for layer in &layers {
        layer.forward_batch(&h_buf_a, BATCH_SIZE, &mut h_buf_b);
        h_buf_a.copy_from_slice(&h_buf_b);
    }

    let total_allocations = finish_alloc_tracking();

    assert_eq!(
        total_allocations, 0,
        "23-layer MoE forward_batch pass at M = {BATCH_SIZE} had {total_allocations} heap allocations (expected 0)"
    );
}

#[test]
fn test_23_layer_shared_scratch_forward_batch_zero_alloc() {
    let _lock = SERIAL_LOCK.lock().expect("serial lock");
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for _ in 0..NUM_LAYERS {
        layers.push(MoeBlock::zeros(
            HIDDEN_SIZE,
            MOE_INTERMEDIATE,
            NUM_EXPERTS,
            TOP_K,
        ));
    }

    let total_elements = BATCH_SIZE * HIDDEN_SIZE;
    let mut h_buf_a = vec![INITIAL_INPUT_VAL; total_elements];
    let mut h_buf_b = vec![0.0f32; total_elements];

    // Create a single shared caller scratch and pre-size it for M = 64.
    let mut scratch = layers[0].new_scratch();
    let reallocated = scratch.ensure_for_batch(
        BATCH_SIZE,
        NUM_EXPERTS,
        TOP_K,
        HIDDEN_SIZE,
        MOE_INTERMEDIATE,
        0,
    );
    assert!(reallocated);

    // Warmup pass across 23 layers using the shared scratch.
    for layer in &layers {
        layer.forward_batch_with_scratch(&h_buf_a, BATCH_SIZE, &mut scratch, &mut h_buf_b);
        h_buf_a.copy_from_slice(&h_buf_b);
    }

    begin_alloc_tracking();

    for layer in &layers {
        layer.forward_batch_with_scratch(&h_buf_a, BATCH_SIZE, &mut scratch, &mut h_buf_b);
        h_buf_a.copy_from_slice(&h_buf_b);
    }

    let total_allocations = finish_alloc_tracking();

    assert_eq!(
        total_allocations, 0,
        "Shared scratch 23-layer pass allocated {total_allocations} times"
    );
}

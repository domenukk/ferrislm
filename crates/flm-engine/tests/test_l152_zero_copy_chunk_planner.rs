// verification-level: V5
//! Integration tests for zero-copy borrowed slice views and prefill chunk planner (`Track L152.D.3`).
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use flm_engine::prefill::{PrefillChunkPlanner, TensorView, TokenSlice};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn reset_alloc_count() {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
}

fn load_alloc_count() -> usize {
    THREAD_ALLOC_COUNT.with(Cell::get)
}

// SAFETY: CountingAlloc forwards directly to the host System allocator while tracking thread-local allocation counts.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        // SAFETY: System allocator guarantees safety for valid layouts.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller guarantees ptr was allocated with layout via System.alloc.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

#[test]
fn test_token_slice_and_tensor_view_borrowed_properties() {
    let tokens = [10u32, 20, 30, 40, 50];
    let slice = TokenSlice::new(&tokens[1..4], 1);
    assert_eq!(slice.start_pos(), 1);
    assert_eq!(slice.len(), 3);
    assert!(!slice.is_empty());
    assert_eq!(slice.tokens(), &[20, 30, 40]);

    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let shape = [2, 3];
    let view = TensorView::new(&data, &shape);
    assert_eq!(view.len(), 6);
    assert!(!view.is_empty());
    assert_eq!(view.shape(), &[2, 3]);
    assert_eq!(view.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn test_zero_heap_alloc_during_16k_chunk_iteration() {
    // Allocate 16k tokens upfront before measurement
    let tokens: Vec<u32> = (0..16_384).collect();
    let chunk_size = 512;
    let mut planner = PrefillChunkPlanner::new(&tokens, chunk_size);
    assert_eq!(planner.total_chunks(), 32);

    // Reset allocation counter to 0
    reset_alloc_count();

    let mut chunks_processed = 0;
    let mut total_tokens = 0;

    // Iterate through all 32 chunks of 512 tokens each
    while let Some(chunk) = planner.next_chunk() {
        chunks_processed += 1;
        total_tokens += chunk.len();
        assert_eq!(chunk.len(), 512);
        assert_eq!(chunk.start_pos(), (chunks_processed - 1) * 512);
    }

    // Verify exactly 0 allocations occurred during the entire planning and chunking loop
    let allocs = load_alloc_count();
    assert_eq!(
        allocs, 0,
        "Chunk iteration over 16k tokens MUST have 0 heap allocations, but observed {allocs}"
    );
    assert_eq!(chunks_processed, 32);
    assert_eq!(total_tokens, 16_384);
}

#[test]
fn test_planner_tail_handling_and_reset() {
    let tokens: Vec<u32> = (0..1000).collect();
    let chunk_size = 300;
    let mut planner = PrefillChunkPlanner::new(&tokens, chunk_size);
    assert_eq!(planner.total_chunks(), 4);

    let c0 = planner.next_chunk().expect("chunk 0 missing");
    assert_eq!(c0.len(), 300);
    assert_eq!(c0.start_pos(), 0);

    let c1 = planner.next_chunk().expect("chunk 1 missing");
    assert_eq!(c1.len(), 300);
    assert_eq!(c1.start_pos(), 300);

    let c2 = planner.next_chunk().expect("chunk 2 missing");
    assert_eq!(c2.len(), 300);
    assert_eq!(c2.start_pos(), 600);

    let c3 = planner.next_chunk().expect("chunk 3 missing");
    assert_eq!(c3.len(), 100);
    assert_eq!(c3.start_pos(), 900);

    assert!(planner.next_chunk().is_none());

    // Reset and iterate again
    planner.reset();
    assert_eq!(planner.chunks_yielded(), 0);
    let r0 = planner.next_chunk().expect("reset chunk missing");
    assert_eq!(r0.len(), 300);
    assert_eq!(r0.start_pos(), 0);
}

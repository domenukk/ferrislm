// verification-level: V5
//! `MoeBlock` shapes beyond the `MAX_STACK_*` bounds must reuse the block-owned heap workspace:
//! the fallback is explicit (`MoeScratchMode::Heap`) and the steady-state forward performs zero
//! heap allocations (allocation-counting global allocator, pattern from
//! `crates/flm-ops/tests/test_hot_path_zero_alloc.rs`).
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use flm_model::modules::moe::{MAX_STACK_EXPERTS, MoeBlock, MoeScratchMode};

struct AllocTracker;

// SAFETY: every call is forwarded unchanged to `System`; the counter is a side effect only.
unsafe impl GlobalAlloc for AllocTracker {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        // SAFETY: `layout` is passed through untouched to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` / `layout` originate from the matching `System.alloc` call above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: AllocTracker = AllocTracker;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn alloc_count() -> usize {
    ALLOC_COUNT.with(Cell::get)
}

/// Exceeds `MAX_STACK_EXPERTS` (256) so the router must go through the heap workspace.
const OVERSIZE_NUM_EXPERTS: usize = 300;
const HIDDEN: usize = 64;
const MOE_INTER: usize = 64;
const TOP_K: usize = 8;

#[test]
fn oversize_expert_count_is_explicit_heap_mode() {
    const { assert!(OVERSIZE_NUM_EXPERTS > MAX_STACK_EXPERTS) };
    let block = MoeBlock::zeros(HIDDEN, MOE_INTER, OVERSIZE_NUM_EXPERTS, TOP_K);
    let MoeScratchMode::Heap { bytes } = block.scratch_mode() else {
        panic!(
            "300 experts must select the heap workspace, got {:?}",
            block.scratch_mode()
        );
    };
    assert!(bytes > 0, "heap workspace must report its size");

    let small = MoeBlock::zeros(HIDDEN, MOE_INTER, MAX_STACK_EXPERTS, TOP_K);
    assert_eq!(small.scratch_mode(), MoeScratchMode::Stack);
}

#[test]
fn oversize_expert_count_forward_is_zero_alloc_after_first_call() {
    let block = MoeBlock::zeros(HIDDEN, MOE_INTER, OVERSIZE_NUM_EXPERTS, TOP_K);
    let x = vec![0.25f32; HIDDEN];
    let mut out = vec![0.0f32; HIDDEN];

    // First call: any lazily-initialised state (none expected, but not asserted) settles here.
    block.forward(&x, &mut out);

    let before = alloc_count();
    block.forward(&x, &mut out);
    let allocations = alloc_count() - before;
    assert_eq!(
        allocations, 0,
        "steady-state MoeBlock::forward with {OVERSIZE_NUM_EXPERTS} experts allocated {allocations} times"
    );

    // Routing must still have happened (weights are zero, so the output is zero, but the
    // router must have selected `TOP_K` experts without touching the heap).
    let before_ids = alloc_count();
    let ids = block.route_expert_ids(&x);
    assert_eq!(ids.len(), TOP_K);
    assert_eq!(
        alloc_count() - before_ids,
        1,
        "route_expert_ids allocates exactly its returned Vec, nothing else"
    );
}

#[test]
fn caller_owned_scratch_is_zero_alloc() {
    let block = MoeBlock::zeros(HIDDEN, MOE_INTER, OVERSIZE_NUM_EXPERTS, TOP_K);
    let mut scratch = block.new_scratch();
    assert!(matches!(scratch.mode(), MoeScratchMode::Heap { .. }));
    let x = vec![0.25f32; HIDDEN];
    let mut out = vec![0.0f32; HIDDEN];

    // First call: warm up thread-local activation scratch buffers (matching test above).
    block.forward_with_scratch(&x, None, &mut scratch, &mut out);

    let before = alloc_count();
    block.forward_with_scratch(&x, None, &mut scratch, &mut out);
    assert_eq!(
        alloc_count() - before,
        0,
        "forward_with_scratch with a pre-sized workspace must not allocate"
    );
}

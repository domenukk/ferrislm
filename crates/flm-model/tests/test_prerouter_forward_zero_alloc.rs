// verification-level: V5
//! Acceptance test for `L100.A.6`: `PrerouterHead::forward_into` evaluates a head through a
//! caller-owned [`PrerouterScratch`] with zero heap allocations and produces logits identical to
//! the reference composition `linear_init(feats) + fc2(gelu_erf(fc1(feats)))`.
//!
//! Allocation counting follows `crates/flm-quant/tests/test_qmm_zero_heap_alloc.rs`.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::Mutex,
};

use flm_model::modules::{
    linear::Linear,
    prerouter::{FeatureTopKMode, PrerouterHead, PrerouterScratch},
};

struct CountingAllocator;

static SERIAL_LOCK: Mutex<()> = Mutex::new(());
thread_local! {
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn note_allocation() {
    THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
}

fn reset_alloc_count() {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
}

fn load_alloc_count() -> usize {
    THREAD_ALLOC_COUNT.with(Cell::get)
}

// SAFETY: every call forwards its arguments unchanged to `std::alloc::System`; the counter is a
// side effect only.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_allocation();
        // SAFETY: identical layout forwarded to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_allocation();
        // SAFETY: identical layout forwarded to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_allocation();
        // SAFETY: identical pointer, layout and size forwarded to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` originate from the matching `System` allocation above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

/// Owner layer of the synthetic head.
const OWNER_LAYER: usize = 7;
/// Hidden size of the synthetic model feeding the head.
const HIDDEN_SIZE: usize = 64;
/// Routed experts predicted by the head.
const NUM_EXPERTS: usize = 128;
/// Width of the head's MLP.
const HIDDEN_DIM: usize = 512;
/// Feature width: `hidden || one-hot current top-k || one-hot previous top-k`.
const FEAT_DIM: usize = HIDDEN_SIZE + 2 * NUM_EXPERTS;
/// Repeated evaluations that must not allocate.
const HOT_ITERATIONS: usize = 64;
/// Executed and previous top-k indices folded into the feature vector.
const TOPK_CURRENT: [usize; 3] = [3, 17, 127];
const TOPK_PREVIOUS: [usize; 2] = [0, 64];
/// Multiplicative congruential stream in `[0, 1)` used to derive deterministic weights.
const WEIGHT_STREAM_SEED: f32 = 0.137;
const WEIGHT_STREAM_MULTIPLIER: f32 = 1.7;
const WEIGHT_STREAM_INCREMENT: f32 = 0.3;
const WEIGHT_CENTER: f32 = 0.5;
/// Scale keeping activations in the range where `gelu_erf` is non-trivial.
const WEIGHT_SCALE: f32 = 0.05;
const HIDDEN_FILL_STEP: f32 = 0.01;

/// Deterministic pseudo-random weights in `[-WEIGHT_SCALE / 2, WEIGHT_SCALE / 2)`.
fn weight_stream(len: usize) -> Vec<f32> {
    let mut value = WEIGHT_STREAM_SEED;
    (0..len)
        .map(|_idx| {
            value = (value * WEIGHT_STREAM_MULTIPLIER + WEIGHT_STREAM_INCREMENT) % 1.0;
            (value - WEIGHT_CENTER) * WEIGHT_SCALE
        })
        .collect()
}

fn synthetic_head() -> PrerouterHead {
    let linear_init = Linear::new(
        FEAT_DIM,
        NUM_EXPERTS,
        weight_stream(NUM_EXPERTS * FEAT_DIM),
        None,
    );
    let fc1 = Linear::new(
        FEAT_DIM,
        HIDDEN_DIM,
        weight_stream(HIDDEN_DIM * FEAT_DIM),
        None,
    );
    let fc2 = Linear::new(
        HIDDEN_DIM,
        NUM_EXPERTS,
        weight_stream(NUM_EXPERTS * HIDDEN_DIM),
        None,
    );
    PrerouterHead::new(
        OWNER_LAYER,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    )
}

fn synthetic_features(head: &PrerouterHead) -> Vec<f32> {
    let mut hidden = vec![0.0f32; HIDDEN_SIZE];
    let mut fill = 0.0f32;
    for value in &mut hidden {
        fill += HIDDEN_FILL_STEP;
        *value = fill;
    }
    head.build_head_features(&hidden, Some(&TOPK_CURRENT), Some(&TOPK_PREVIOUS))
}

/// Reference composition with freshly allocated intermediates, independent of the scratch path.
fn reference_logits(head: &PrerouterHead, feats: &[f32]) -> Vec<f32> {
    let mut logits = vec![0.0f32; head.num_experts];
    let mut inputs = flm_ops::kernels::prerouter::PrerouterCpuInputs {
        in_feats: feats,
        w_init: &head.linear_init.weight,
        w_fc1: &head.fc1.weight,
        w_fc2: &head.fc2.weight,
        feat_dim: head.feat_dim,
        hidden_dim: head.hidden_dim,
        num_experts: head.num_experts,
        out_logits: &mut logits,
    };
    flm_ops::kernels::prerouter::prerouter_cpu(&mut inputs);
    logits
}

#[test]
fn forward_into_matches_reference_bit_for_bit() {
    let _guard = match SERIAL_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let head = synthetic_head();
    let feats = synthetic_features(&head);
    let expected = reference_logits(&head, &feats);
    assert!(
        expected.iter().any(|logit| logit.abs() > f32::EPSILON),
        "reference logits must be non-trivial for the comparison to mean anything"
    );

    let mut scratch = head.new_scratch();
    let mut logits = vec![0.0f32; NUM_EXPERTS];
    for _ in 0..HOT_ITERATIONS {
        head.forward_into(&feats, &mut logits, &mut scratch);
        assert_eq!(
            logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "forward_into must reproduce the reference logits exactly on every reuse of the scratch"
        );
    }

    let mut wrapper_logits = vec![0.0f32; NUM_EXPERTS];
    head.forward(&feats, &mut wrapper_logits);
    assert_eq!(
        wrapper_logits
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "the allocating wrapper must agree with the reference"
    );
}

#[test]
fn forward_into_performs_zero_heap_allocations() {
    let _guard = match SERIAL_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let head = synthetic_head();
    let feats = synthetic_features(&head);
    let mut logits = vec![0.0f32; NUM_EXPERTS];

    // Size the workspace once, before allocation tracking starts.
    let mut scratch = head.new_scratch();
    assert!(
        scratch.fits(&head),
        "new_scratch must size the workspace for its head"
    );
    head.forward_into(&feats, &mut logits, &mut scratch);

    reset_alloc_count();
    for _ in 0..HOT_ITERATIONS {
        head.forward_into(&feats, &mut logits, &mut scratch);
    }

    let allocations = load_alloc_count();
    assert_eq!(
        allocations, 0,
        "{HOT_ITERATIONS} forward_into calls with a fitted scratch allocated {allocations} times"
    );
}

#[test]
fn refitting_a_scratch_to_the_same_head_does_not_allocate() {
    let _guard = match SERIAL_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let head = synthetic_head();
    let feats = synthetic_features(&head);
    let mut logits = vec![0.0f32; NUM_EXPERTS];

    let mut scratch = PrerouterScratch::default();
    assert!(
        !scratch.fits(&head),
        "an empty workspace must not claim to fit a head"
    );
    scratch.fit(&head);
    assert!(
        scratch.fits(&head),
        "fit must size the workspace for the head"
    );

    reset_alloc_count();
    for _ in 0..HOT_ITERATIONS {
        scratch.fit(&head);
        head.forward_into(&feats, &mut logits, &mut scratch);
    }

    let allocations = load_alloc_count();
    assert_eq!(
        allocations, 0,
        "re-fitting an already fitted scratch must be free, saw {allocations} allocations"
    );
}

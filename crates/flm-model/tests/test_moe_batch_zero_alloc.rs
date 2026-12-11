// verification-level: V5
//! Acceptance test for L83.A.10 & L175.A.1: Zero-Allocation CSR Routing Scratch, Multi-Worker
//! Parallel Expert Evaluation (`hidden_size >= MIN_PARALLEL_EXPERT_HIDDEN_SIZE`), and Stale-TLS
//! Guarding in `MoeBlock::forward_batch` and `MoeBlock::forward_with_scratch`.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use flm_common::parallelism::reconfigure_global_cpu_thread_pool;
use flm_model::modules::{
    linear::QuantLinear,
    moe::{MAX_EXPERTS, MIN_PARALLEL_EXPERT_HIDDEN_SIZE, MoeBlock, TokenSlotAssignment},
};

struct CountingAllocator;

static TRACK_GLOBAL_ALLOCS: AtomicBool = AtomicBool::new(false);
static GLOBAL_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static SERIAL_LOCK: Mutex<()> = Mutex::new(());

fn note_alloc() {
    if TRACK_GLOBAL_ALLOCS.load(Ordering::Relaxed) {
        GLOBAL_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

fn begin_alloc_tracking() {
    GLOBAL_ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK_GLOBAL_ALLOCS.store(true, Ordering::SeqCst);
}

fn finish_alloc_tracking() -> usize {
    TRACK_GLOBAL_ALLOCS.store(false, Ordering::SeqCst);
    GLOBAL_ALLOC_COUNT.load(Ordering::SeqCst)
}

// SAFETY: Delegates directly to `System` while incrementing a lock-free atomic counter.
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

const TEST_HIDDEN_SIZE: usize = 64;
const TEST_MOE_INTERMEDIATE: usize = 64;
const TEST_NUM_EXPERTS: usize = 128;
const TEST_TOP_K: usize = 8;
const PARALLEL_MOE_INTERMEDIATE: usize = 128;
const PARALLEL_NUM_EXPERTS: usize = 32;
const PARALLEL_POOL_THREADS: usize = 4;
const QUANT_GROUP_SIZE: usize = 64;
const WORDS_PER_GROUP_ELEM: usize = 8;
const TEST_BATCH_SIZES: [usize; 3] = [8, 64, 256];
const INITIAL_INPUT_VAL: f32 = 0.125;

fn build_populated_parallel_block(
    hidden: usize,
    inter: usize,
    num_experts: usize,
    top_k: usize,
) -> MoeBlock {
    let mut block = MoeBlock::zeros(hidden, inter, num_experts, top_k);
    for (idx, w) in block.gate_weight.iter_mut().enumerate() {
        let phase = u16::try_from(idx % 41).expect("phase fits u16");
        *w = (f32::from(phase) - 20.0) * 0.015;
    }
    let words_per_hidden = hidden.div_euclid(WORDS_PER_GROUP_ELEM);
    let groups_per_hidden = hidden.div_euclid(QUANT_GROUP_SIZE);
    let words_per_inter = inter.div_euclid(WORDS_PER_GROUP_ELEM);
    let groups_per_inter = inter.div_euclid(QUANT_GROUP_SIZE);
    for (exp_idx, exp) in block.experts.iter_mut().enumerate() {
        let exp_u32 = u32::try_from(exp_idx + 1).expect("exp_idx fits u32");
        let scale_val = f32::from(u8::try_from(exp_idx + 1).expect("exp_idx fits u8")) * 0.02;
        exp.gate_proj = QuantLinear::new(
            hidden,
            inter,
            QUANT_GROUP_SIZE,
            vec![0x9653_1248_u32 ^ exp_u32; words_per_hidden * inter],
            vec![half::bf16::from_f32(scale_val); groups_per_hidden * inter],
            vec![half::bf16::from_f32(-scale_val * 3.0); groups_per_hidden * inter],
        );
        exp.up_proj = QuantLinear::new(
            hidden,
            inter,
            QUANT_GROUP_SIZE,
            vec![0x7531_ECA8_u32 ^ exp_u32; words_per_hidden * inter],
            vec![half::bf16::from_f32(scale_val * 0.75); groups_per_hidden * inter],
            vec![half::bf16::from_f32(-scale_val * 2.5); groups_per_hidden * inter],
        );
        exp.down_proj = QuantLinear::new(
            inter,
            hidden,
            QUANT_GROUP_SIZE,
            vec![0x2468_ACE0_u32 ^ exp_u32; words_per_inter * hidden],
            vec![half::bf16::from_f32(scale_val * 0.5); groups_per_inter * hidden],
            vec![half::bf16::from_f32(-scale_val * 2.0); groups_per_inter * hidden],
        );
    }
    block
}

#[test]
fn test_token_slot_assignment_layout() {
    let assign = TokenSlotAssignment::new(42, 0.75);
    assert_eq!(assign.tok_idx, 42);
    assert!((assign.weight - 0.75).abs() < f32::EPSILON);
    const { assert!(TEST_NUM_EXPERTS <= MAX_EXPERTS) };
}

#[test]
fn test_forward_batch_zero_alloc_across_batch_sizes() {
    let _serial = SERIAL_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let block = MoeBlock::zeros(
        TEST_HIDDEN_SIZE,
        TEST_MOE_INTERMEDIATE,
        TEST_NUM_EXPERTS,
        TEST_TOP_K,
    );

    block.ensure_batch_scratch(256);

    let max_m = 256;
    let x_batch = vec![INITIAL_INPUT_VAL; max_m * TEST_HIDDEN_SIZE];
    let mut out_batch = vec![0.0f32; max_m * TEST_HIDDEN_SIZE];

    for &batch_size in &TEST_BATCH_SIZES {
        let x_sub = &x_batch[..batch_size * TEST_HIDDEN_SIZE];
        let out_sub = &mut out_batch[..batch_size * TEST_HIDDEN_SIZE];

        block.forward_batch(x_sub, batch_size, out_sub);

        begin_alloc_tracking();
        block.forward_batch(x_sub, batch_size, out_sub);
        let allocs = finish_alloc_tracking();

        assert_eq!(
            allocs, 0,
            "MoeBlock::forward_batch at M = {batch_size} allocated {allocs} times on the heap"
        );
    }
}

#[test]
fn test_forward_batch_with_caller_scratch_zero_alloc() {
    let _serial = SERIAL_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let block = MoeBlock::zeros(
        TEST_HIDDEN_SIZE,
        TEST_MOE_INTERMEDIATE,
        TEST_NUM_EXPERTS,
        TEST_TOP_K,
    );

    let mut scratch = block.new_scratch();
    let max_m = 256;
    let x_batch = vec![INITIAL_INPUT_VAL; max_m * TEST_HIDDEN_SIZE];
    let mut out_batch = vec![0.0f32; max_m * TEST_HIDDEN_SIZE];

    block.forward_batch_with_scratch(&x_batch, max_m, &mut scratch, &mut out_batch);

    for &batch_size in &TEST_BATCH_SIZES {
        let x_sub = &x_batch[..batch_size * TEST_HIDDEN_SIZE];
        let out_sub = &mut out_batch[..batch_size * TEST_HIDDEN_SIZE];

        begin_alloc_tracking();
        block.forward_batch_with_scratch(x_sub, batch_size, &mut scratch, out_sub);
        let allocs = finish_alloc_tracking();

        assert_eq!(
            allocs, 0,
            "forward_batch_with_scratch at M = {batch_size} allocated {allocs} times"
        );
    }
}

#[test]
fn test_parallel_256_forward_batch_and_single_token_zero_alloc_across_workers() {
    let _serial = SERIAL_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let pool = reconfigure_global_cpu_thread_pool(PARALLEL_POOL_THREADS);
    assert_eq!(pool.num_threads(), PARALLEL_POOL_THREADS);

    let hidden = MIN_PARALLEL_EXPERT_HIDDEN_SIZE;
    let block = build_populated_parallel_block(
        hidden,
        PARALLEL_MOE_INTERMEDIATE,
        PARALLEL_NUM_EXPERTS,
        TEST_TOP_K,
    );

    let max_m = 256;
    let x_batch: Vec<f32> = (0..max_m * hidden)
        .map(|i| {
            let phase = u16::try_from(i % 59).expect("phase fits u16");
            (f32::from(phase) - 29.0) * 0.025
        })
        .collect();
    let mut out_batch = vec![0.0f32; max_m * hidden];

    // `ensure_batch_scratch` must pre-warm `WORKER_EXPERT_SCRATCH` across ALL pool workers so even
    // the very first `forward_batch` at `hidden_size == 256` performs 0 heap allocations globally.
    block.ensure_batch_scratch(max_m);

    for &batch_size in &TEST_BATCH_SIZES {
        let x_sub = &x_batch[..batch_size * hidden];
        let out_sub = &mut out_batch[..batch_size * hidden];

        begin_alloc_tracking();
        block.forward_batch(x_sub, batch_size, out_sub);
        let allocs = finish_alloc_tracking();

        assert_eq!(
            allocs, 0,
            "parallel MoeBlock::forward_batch (hidden={hidden}, M={batch_size}) allocated {allocs} times across pool threads"
        );
    }

    // Caller-owned scratch path: 1 warmup at `max_m` must warm all worker threads.
    let pool2 = reconfigure_global_cpu_thread_pool(PARALLEL_POOL_THREADS + 2);
    assert_eq!(pool2.num_threads(), PARALLEL_POOL_THREADS + 2);
    let mut caller_scratch = block.new_scratch();
    block.forward_batch_with_scratch(&x_batch, max_m, &mut caller_scratch, &mut out_batch);

    for &batch_size in &TEST_BATCH_SIZES {
        let x_sub = &x_batch[..batch_size * hidden];
        let out_sub = &mut out_batch[..batch_size * hidden];

        begin_alloc_tracking();
        block.forward_batch_with_scratch(x_sub, batch_size, &mut caller_scratch, out_sub);
        let allocs = finish_alloc_tracking();

        assert_eq!(
            allocs, 0,
            "parallel forward_batch_with_scratch (hidden={hidden}, M={batch_size}) allocated {allocs} times across pool threads"
        );
    }

    // Single-token parallel top-k path (`forward_with_scratch` at `hidden_size == 256`).
    let x_single = &x_batch[..hidden];
    let out_single = &mut out_batch[..hidden];
    block.forward_with_scratch(x_single, None, &mut caller_scratch, out_single);

    begin_alloc_tracking();
    block.forward_with_scratch(x_single, None, &mut caller_scratch, out_single);
    let single_allocs = finish_alloc_tracking();
    assert_eq!(
        single_allocs, 0,
        "parallel single-token forward_with_scratch (hidden={hidden}) allocated {single_allocs} times"
    );
}

#[test]
fn test_single_token_parallel_missing_expert_clears_stale_tls_slot() {
    let _serial = SERIAL_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let _pool = reconfigure_global_cpu_thread_pool(PARALLEL_POOL_THREADS);
    let hidden = MIN_PARALLEL_EXPERT_HIDDEN_SIZE;
    let mut full_block = build_populated_parallel_block(hidden, PARALLEL_MOE_INTERMEDIATE, 8, 4);
    full_block.n_group = 1;
    full_block.topk_group = 1;
    full_block.shared_gate_proj = QuantLinear::zeros(0, 0);
    full_block.shared_up_proj = QuantLinear::zeros(0, 0);
    full_block.shared_down_proj = QuantLinear::zeros(0, 0);

    let x: Vec<f32> = (0..hidden)
        .map(|i| {
            let phase = u16::try_from(i % 31).expect("phase fits u16");
            (f32::from(phase) - 15.0) * 0.05
        })
        .collect();
    let injected_logits = [4.0f32, 3.5, 3.0, 2.5, -5.0, -5.0, -5.0, -5.0];
    let mut scratch = full_block.new_scratch();
    let mut warm_out = vec![0.0f32; hidden];

    // Populate `SINGLE_TOKEN_TOPK_OUT` TLS slots 0..4 with non-zero expert outputs.
    full_block.forward_with_scratch(&x, Some(&injected_logits), &mut scratch, &mut warm_out);
    assert!(
        warm_out.iter().any(|&v| v.abs() > 1e-4),
        "warm pass must write non-zero expert outputs into SINGLE_TOKEN_TOPK_OUT"
    );

    // Truncate `experts` to 1 entry while keeping `num_experts == 8, top_k == 4` so routed slots
    // 1..4 hit `self.experts.get(idx) == None` and must zero `slot_out` instead of reading stale TLS.
    let mut truncated_block = full_block.clone();
    truncated_block.experts.truncate(1);
    let mut parallel_out = vec![0.0f32; hidden];
    truncated_block.forward_with_scratch(
        &x,
        Some(&injected_logits),
        &mut scratch,
        &mut parallel_out,
    );

    let (_, weights) = MoeBlock::select_experts(
        &injected_logits,
        Some(&truncated_block.expert_bias),
        truncated_block.top_k,
        truncated_block.n_group,
        truncated_block.topk_group,
        truncated_block.routed_scaling,
    );
    let mut exp0_out = vec![0.0f32; hidden];
    truncated_block.experts[0].forward(&x, &mut exp0_out);
    let w0 = weights[0];
    for (idx, (&got, &e0)) in parallel_out.iter().zip(exp0_out.iter()).enumerate() {
        let want = w0 * e0;
        assert!(
            (got - want).abs() <= 1e-6,
            "stale TLS leaked at dim {idx}: got {got}, expected {want}"
        );
    }
}

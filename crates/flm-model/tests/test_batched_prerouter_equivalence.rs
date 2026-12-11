// verification-level: V5
//! Equivalence tests for batched prerouter head evaluation (L13.13 / L13.26).
//!
//! Asserts:
//! 1. Stacked einsum / batched forward pass matches the per-head sequential loop
//!    with 100% bit-identical precision over seeded non-zero random weights and features.
//! 2. GPU execution via `DeviceBatchedPrerouter` executes on-device and matches
//!    the CPU reference within `TOL_CPU_GPU_F32`.
//! 3. Output logits are non-zero, finite, and non-vacuous across all heads.
#![cfg(test)]

use std::{collections::HashMap, sync::Arc};

use fast_rands::RomuDuoJrRand;
use flm_model::{
    constants::{
        NUM_EXPERTS, PREROUTER_END_LAYER, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM,
        PREROUTER_START_LAYER,
    },
    modules::{
        linear::Linear,
        prerouter::{BatchedPrerouter, DeviceBatchedPrerouter, FeatureTopKMode, PrerouterHead},
    },
};
use flm_ops::registry::KernelRegistry;
use flm_testkit::{
    gpu,
    rng::bf16_exact_signed,
    tolerance::{TOL_CPU_GPU_F32, assert_rel_l2},
};
use gpu_compute::vulkan::Context;

/// Number of prerouter owner heads on Flm-8B (layers 7..=22 = 16 heads).
const NUM_PREROUTER_HEADS: usize = PREROUTER_END_LAYER - PREROUTER_START_LAYER + 1;

fn make_random_vec(len: usize, seed: u64, amplitude: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    (0..len)
        .map(|_idx| bf16_exact_signed(&mut rng, amplitude))
        .collect()
}

fn make_test_heads(seed_base: u64) -> HashMap<usize, PrerouterHead> {
    let mut heads = HashMap::with_capacity(NUM_PREROUTER_HEADS);
    for (i, layer) in (PREROUTER_START_LAYER..=PREROUTER_END_LAYER).enumerate() {
        let seed = seed_base.wrapping_add((i as u64) * 100);
        let w_init = make_random_vec(NUM_EXPERTS * PREROUTER_FEAT_DIM, seed + 1, 0.05);
        let w_fc1 = make_random_vec(PREROUTER_HIDDEN_DIM * PREROUTER_FEAT_DIM, seed + 2, 0.02);
        let w_fc2 = make_random_vec(NUM_EXPERTS * PREROUTER_HIDDEN_DIM, seed + 3, 0.05);

        let linear_init = Linear::new(PREROUTER_FEAT_DIM, NUM_EXPERTS, w_init, None);
        let fc1 = Linear::new(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, w_fc1, None);
        let fc2 = Linear::new(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, w_fc2, None);

        let head = PrerouterHead::new(layer, linear_init, fc1, fc2, FeatureTopKMode::Executed);
        heads.insert(layer, head);
    }
    heads
}

#[test]
fn test_batched_prerouter_cpu_bit_identical_to_sequential_loop() {
    let heads_map = make_test_heads(0x1337_cafe_babe);
    let batched = BatchedPrerouter::from_heads_map(&heads_map);
    assert_eq!(batched.num_heads(), NUM_PREROUTER_HEADS);

    let total_feats = NUM_PREROUTER_HEADS * PREROUTER_FEAT_DIM;
    let stacked_feats = make_random_vec(total_feats, 0x5eed_f00d, 1.0);

    // 1. Sequential per-head evaluation
    let mut loop_logits = vec![0.0f32; NUM_PREROUTER_HEADS * NUM_EXPERTS];
    for (i, &layer) in batched.owner_layers.iter().enumerate() {
        let head = heads_map.get(&layer).expect("prerouter head present");
        let feat_slice = &stacked_feats[i * PREROUTER_FEAT_DIM..(i + 1) * PREROUTER_FEAT_DIM];
        let out_slice = &mut loop_logits[i * NUM_EXPERTS..(i + 1) * NUM_EXPERTS];
        head.forward(feat_slice, out_slice);
    }

    // 2. Batched stacked einsum evaluation
    let mut batched_logits = vec![0.0f32; NUM_PREROUTER_HEADS * NUM_EXPERTS];
    batched.forward(&stacked_feats, &mut batched_logits);

    // 3. Non-vacuity assertions
    assert!(
        loop_logits.iter().any(|&v| v != 0.0),
        "loop logits are all zero"
    );
    assert!(
        batched_logits.iter().any(|&v| v != 0.0),
        "batched logits are all zero"
    );
    assert!(
        loop_logits.iter().all(|v| v.is_finite()),
        "loop logits contain non-finite values"
    );
    assert!(
        batched_logits.iter().all(|v| v.is_finite()),
        "batched logits contain non-finite values"
    );

    // 4. Exact bit-identical assertion across every single float
    for idx in 0..batched_logits.len() {
        assert_eq!(
            batched_logits[idx].to_bits(),
            loop_logits[idx].to_bits(),
            "Bit mismatch at index {idx}: batched={:?}, loop={:?}",
            batched_logits[idx],
            loop_logits[idx]
        );
    }

    // 5. Verify head variance: head 0 and head 1 should differ
    let head0 = &batched_logits[0..NUM_EXPERTS];
    let head1 = &batched_logits[NUM_EXPERTS..2 * NUM_EXPERTS];
    assert_ne!(head0, head1, "heads must produce distinct predictions");
}

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn test_batched_prerouter_gpu_execution_parity() -> TestResult {
    let ctx = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            assert!(
                !gpu::require_gpu_env(),
                "Vulkan context creation failed while {} is set: {err}",
                gpu::ENV_REQUIRE_GPU
            );
            gpu::warn_no_gpu();
            return Ok(());
        }
    };
    let device: Arc<dyn gpu_compute::device::ComputeDevice> = ctx.clone();
    let registry = KernelRegistry::new(device)?;

    let heads_map = make_test_heads(0x9876_5432_10fe);
    let batched = BatchedPrerouter::from_heads_map(&heads_map);
    let num_heads = batched.num_heads();

    let total_feats = num_heads * PREROUTER_FEAT_DIM;
    let total_logits = num_heads * NUM_EXPERTS;
    let stacked_feats = make_random_vec(total_feats, 0xbeef_cafe, 1.0);

    // CPU reference
    let mut cpu_logits = vec![0.0f32; total_logits];
    batched.forward(&stacked_feats, &mut cpu_logits);

    // GPU execution
    let device_batched = DeviceBatchedPrerouter::upload(ctx.as_ref(), &batched)?;
    let in_feats_buf = ctx.storage::<f32>(total_feats)?;
    in_feats_buf.write(&stacked_feats)?;
    let out_logits_buf = ctx.storage::<f32>(total_logits)?;

    let device_cmd: Arc<dyn gpu_compute::ComputeDevice> = ctx;
    let mut cmd = gpu_compute::CommandStream::recording(device_cmd)?;
    device_batched.record(
        &mut cmd,
        registry.prerouter.as_ref(),
        &in_feats_buf,
        &out_logits_buf,
    )?;
    cmd.submit_and_wait()?;

    let mut gpu_logits = vec![0.0f32; total_logits];
    out_logits_buf.read_into(&mut gpu_logits)?;

    assert!(
        gpu_logits.iter().any(|&v| v != 0.0),
        "GPU prerouter wrote no logits"
    );
    assert!(
        gpu_logits.iter().all(|v| v.is_finite()),
        "GPU prerouter produced non-finite values"
    );

    assert_rel_l2(&gpu_logits, &cpu_logits, TOL_CPU_GPU_F32);
    Ok(())
}

#[test]
fn test_batched_prerouter_head_ordering_and_properties() {
    let heads_map = make_test_heads(0x4242_4242);
    let batched = BatchedPrerouter::from_heads_map(&heads_map);

    assert_eq!(batched.num_heads(), 16);
    assert_eq!(batched.feat_dim, PREROUTER_FEAT_DIM);
    assert_eq!(batched.hidden_dim, PREROUTER_HIDDEN_DIM);
    assert_eq!(batched.num_experts, NUM_EXPERTS);

    // Owner layers must be strictly sorted: 7, 8, ..., 22
    let expected_layers: Vec<usize> = (PREROUTER_START_LAYER..=PREROUTER_END_LAYER).collect();
    assert_eq!(batched.owner_layers, expected_layers);

    assert_eq!(
        batched.linear_init.len(),
        16 * NUM_EXPERTS * PREROUTER_FEAT_DIM
    );
    assert_eq!(
        batched.fc1.len(),
        16 * PREROUTER_HIDDEN_DIM * PREROUTER_FEAT_DIM
    );
    assert_eq!(batched.fc2.len(), 16 * NUM_EXPERTS * PREROUTER_HIDDEN_DIM);
}

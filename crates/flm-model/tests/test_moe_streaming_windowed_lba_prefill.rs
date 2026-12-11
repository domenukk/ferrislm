// verification-level: V5
//! Integration tests for `L83.A.7`: Windowed LBA-Ordered & Residency-Partitioned CSR Expert Execution.
#![cfg(test)]

use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex},
};

use flm_common::{ExpertId, LayerIdx};
use flm_model::modules::{
    linear::QuantLinear,
    moe::{
        ExpertBundle, MoeBlock, PrefillTailPolicy, RoutingSpec, SharedMoeStreamingContext,
        forward_batch, forward_batch_streaming,
    },
};
use flm_stream::{ResidencyManager, residency::MAX_EPHEMERAL_PREFETCH_WINDOW};

const TEST_HIDDEN_SIZE: usize = 32;
const TEST_INTERMEDIATE_SIZE: usize = 16;
const TEST_NUM_EXPERTS: usize = 128;
const TEST_TOP_K: usize = 8;
const TEST_NUM_TOKENS: usize = 16;
const TEST_EPHEMERAL_SLOTS: usize = 16;
const TEST_LAYER_ID: usize = 0;

fn build_test_quant_linear(in_features: usize, out_features: usize, seed: usize) -> QuantLinear {
    let group_size = in_features;
    let num_words = (in_features * out_features).div_euclid(8);
    let num_groups = (in_features * out_features).div_euclid(group_size);
    let mut w_q = Vec::with_capacity(num_words);
    for idx in 0..num_words {
        // Pack 4-bit nibbles near midpoint 8 (values 7, 8, 9, 10 -> dequantized -1, 0, +1, +2)
        let nib = u32::try_from((idx + seed) % 4 + 7).unwrap_or(7);
        let word = nib
            | ((nib ^ 1) << 4)
            | (nib << 8)
            | ((nib ^ 1) << 12)
            | (nib << 16)
            | ((nib ^ 1) << 20)
            | (nib << 24)
            | ((nib ^ 1) << 28);
        w_q.push(word);
    }
    let seed_mod = f32::from(u8::try_from(seed % 11).expect("seed % 11 fits in u8"));
    let scale_val = 0.08f32 + seed_mod * 0.005;
    let scales = vec![half::bf16::from_f32(scale_val); num_groups];
    let biases = vec![half::bf16::from_f32(0.0); num_groups];
    QuantLinear::new(in_features, out_features, group_size, w_q, scales, biases)
}

fn build_deterministic_moe_block_activating_all_128_experts()
-> Result<(MoeBlock, Vec<f32>), flm_common::Error> {
    let mut experts = Vec::with_capacity(TEST_NUM_EXPERTS);
    for exp_id in 0..TEST_NUM_EXPERTS {
        let up_proj =
            build_test_quant_linear(TEST_HIDDEN_SIZE, TEST_INTERMEDIATE_SIZE, exp_id * 3 + 1);
        let gate_proj =
            build_test_quant_linear(TEST_HIDDEN_SIZE, TEST_INTERMEDIATE_SIZE, exp_id * 3 + 2);
        let down_proj =
            build_test_quant_linear(TEST_INTERMEDIATE_SIZE, TEST_HIDDEN_SIZE, exp_id * 3 + 3);
        experts.push(ExpertBundle::new(exp_id, up_proj, gate_proj, down_proj));
    }

    // Construct orthogonal token directions and matching router rows so each token `t` in 0..16
    // routes deterministically to the disjoint slice of 8 experts `[t * 8 .. (t + 1) * 8]`,
    // activating all 128 unique experts across the 16-token chunk.
    let mut gate_weight = vec![0.0f32; TEST_NUM_EXPERTS * TEST_HIDDEN_SIZE];
    for tok_idx in 0..TEST_NUM_TOKENS {
        for sub in 0..TEST_TOP_K {
            let exp_id = tok_idx * TEST_TOP_K + sub;
            let sub_f32 = f32::from(u8::try_from(sub).expect("sub < TEST_TOP_K fits in u8"));
            if let Some(slot) = gate_weight.get_mut(exp_id * TEST_HIDDEN_SIZE + tok_idx) {
                *slot = 12.0 - sub_f32 * 0.25;
            }
        }
    }

    let shared_up = QuantLinear::zeros(TEST_HIDDEN_SIZE, TEST_INTERMEDIATE_SIZE);
    let shared_gate = QuantLinear::zeros(TEST_HIDDEN_SIZE, TEST_INTERMEDIATE_SIZE);
    let shared_down = QuantLinear::zeros(TEST_INTERMEDIATE_SIZE, TEST_HIDDEN_SIZE);

    let mut block = MoeBlock::new(
        gate_weight,
        vec![0.0f32; TEST_NUM_EXPERTS],
        shared_up,
        shared_gate,
        shared_down,
        experts,
    )?;
    // Use softmax top-8 routing so every group can be selected without group masking.
    block.is_softmax_routing = true;
    block.top_k = TEST_TOP_K;
    block.layer_id = LayerIdx::new(TEST_LAYER_ID);

    let mut x_batch = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    for tok_idx in 0..TEST_NUM_TOKENS {
        if let Some(slot) = x_batch.get_mut(tok_idx * TEST_HIDDEN_SIZE + tok_idx) {
            *slot = 1.0;
        }
        let companion_col = TEST_NUM_TOKENS + (tok_idx % (TEST_HIDDEN_SIZE - TEST_NUM_TOKENS));
        if let Some(slot) = x_batch.get_mut(tok_idx * TEST_HIDDEN_SIZE + companion_col) {
            *slot = 0.35;
        }
    }

    Ok((block, x_batch))
}

#[test]
fn test_peak_pinned_slots_capped_at_window_size_when_128_experts_activated() {
    let (block, x_batch) =
        build_deterministic_moe_block_activating_all_128_experts().expect("valid MoeBlock");

    // Verify that all 128 unique experts are routed across the 16-token chunk.
    let routed = block.route_batch_with_policies(&x_batch, TEST_NUM_TOKENS, None);
    let unique_activated: BTreeSet<usize> = routed
        .iter()
        .flat_map(|(idxs, _)| idxs.iter().copied())
        .collect();
    assert_eq!(
        unique_activated.len(),
        TEST_NUM_EXPERTS,
        "Expected all 128 unique experts to be activated across 16 tokens"
    );

    // Create a Class S ResidencyManager with only 16 total slots (`W = 16`) for 128 experts.
    let mut residency =
        ResidencyManager::new_with_topology(TEST_EPHEMERAL_SLOTS, &[TEST_NUM_EXPERTS]);
    let mut out_batch = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];

    let telemetry = forward_batch_streaming(
        &block,
        &x_batch,
        TEST_NUM_TOKENS,
        &mut residency,
        None,
        None,
        &mut out_batch,
    );

    assert_eq!(
        telemetry.slot_exhausted_errors, 0,
        "Windowed execution must produce 0 SlotExhausted errors even when 128 experts execute on 16 slots"
    );
    assert!(
        telemetry.peak_pinned_slots <= MAX_EPHEMERAL_PREFETCH_WINDOW,
        "Peak pinned slots ({}) must never exceed W ({})",
        telemetry.peak_pinned_slots,
        MAX_EPHEMERAL_PREFETCH_WINDOW
    );
    assert_eq!(
        telemetry.unique_cold_expert_loads, TEST_NUM_EXPERTS,
        "All 128 unique missing experts must be loaded across windows"
    );
    assert_eq!(
        telemetry.window_count,
        TEST_NUM_EXPERTS.div_euclid(MAX_EPHEMERAL_PREFETCH_WINDOW),
        "128 cold experts with W=16 must execute in 8 windows"
    );
    assert_eq!(
        residency.num_pinned(),
        0,
        "All ephemeral pins must be released upon completion of the layer pass"
    );
}

#[test]
fn test_strictly_monotonic_lba_byte_offsets_within_every_window() {
    let (block, x_batch) =
        build_deterministic_moe_block_activating_all_128_experts().expect("valid MoeBlock");

    // Pre-populate 8 resident experts at non-contiguous IDs so `resident_buckets` and `missing_buckets`
    // are both exercised simultaneously.
    let mut residency =
        ResidencyManager::new_with_topology(TEST_EPHEMERAL_SLOTS, &[TEST_NUM_EXPERTS]);
    let resident_ids = [3usize, 17, 29, 44, 61, 78, 95, 112];
    for &exp_id in &resident_ids {
        let slot = residency
            .load(LayerIdx::new(TEST_LAYER_ID), ExpertId::new(exp_id))
            .expect("initial resident load");
        assert!(slot.get() < TEST_EPHEMERAL_SLOTS);
    }

    let mut out_batch = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    let telemetry = forward_batch_streaming(
        &block,
        &x_batch,
        TEST_NUM_TOKENS,
        &mut residency,
        None,
        None,
        &mut out_batch,
    );

    assert_eq!(
        telemetry.resident_bucket_count,
        resident_ids.len(),
        "Pre-populated resident experts must be partitioned into resident_buckets"
    );
    assert_eq!(
        telemetry.unique_cold_expert_loads,
        TEST_NUM_EXPERTS - resident_ids.len(),
        "Remaining 120 experts must be partitioned into missing_buckets"
    );
    assert_ne!(telemetry.window_offsets.len(), 0);

    for (win_idx, offsets) in telemetry.window_offsets.iter().enumerate() {
        assert!(
            !offsets.is_empty(),
            "Window {win_idx} must contain at least one LBA request"
        );
        for pair in offsets.windows(2) {
            if let [first, second] = pair {
                assert!(
                    first < second,
                    "Window {win_idx} violated strictly ascending LBA byte order: offset {first} >= {second}",
                );
            }
        }
    }
}

#[test]
fn test_class_r_vs_class_s_windowed_streaming_bit_identical_parity() {
    let (base_block, x_batch) =
        build_deterministic_moe_block_activating_all_128_experts().expect("valid MoeBlock");

    // Class R: all experts resident, standard `forward_batch`.
    let resident_block = base_block
        .clone()
        .with_routing_spec(RoutingSpec::default_class_r())
        .with_prefill_tail_policy(PrefillTailPolicy::disabled());
    let mut out_resident = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    forward_batch(
        &resident_block,
        &x_batch,
        TEST_NUM_TOKENS,
        &mut out_resident,
    );

    // Class S: 16-slot ResidencyManager with some experts resident and the rest streamed across windows.
    let mut residency =
        ResidencyManager::new_with_topology(TEST_EPHEMERAL_SLOTS, &[TEST_NUM_EXPERTS]);
    for exp_id in [0usize, 15, 31, 63, 127] {
        let slot = residency
            .load(LayerIdx::new(TEST_LAYER_ID), ExpertId::new(exp_id))
            .expect("resident load");
        assert!(slot.get() < TEST_EPHEMERAL_SLOTS);
    }
    let ctx = SharedMoeStreamingContext::new(Arc::new(Mutex::new(residency)), None, None);
    let streaming_block = base_block
        .with_routing_spec(RoutingSpec::default_class_r())
        .with_prefill_tail_policy(PrefillTailPolicy::disabled())
        .with_streaming_context(ctx);

    let mut out_streaming = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    forward_batch(
        &streaming_block,
        &x_batch,
        TEST_NUM_TOKENS,
        &mut out_streaming,
    );

    let mut diff_norm_sq = 0.0f64;
    let mut ref_norm_sq = 0.0f64;
    for (&r, &s) in out_resident.iter().zip(out_streaming.iter()) {
        let d = f64::from(r) - f64::from(s);
        diff_norm_sq += d * d;
        ref_norm_sq += f64::from(r) * f64::from(r);
    }
    assert!(ref_norm_sq > 0.0, "Reference output must be non-zero");
    let rel_l2 = (diff_norm_sq.sqrt()) / (ref_norm_sq.sqrt());
    assert!(
        rel_l2 < 1e-6,
        "Expected Class R and Class S windowed streaming parity rel_l2 < 1e-6, got {rel_l2:.3e}"
    );
}

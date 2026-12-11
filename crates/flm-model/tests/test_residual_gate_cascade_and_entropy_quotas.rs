// verification-level: V5
//! Integration tests for `L103.D.1`: Layer-0 `ResidualGateCascade` and entropy-weighted `SlotPool` quotas.
//!
//! Verifies `softmax(W_gate^(l) * RMSNorm(h_0))` (`7 * 64 * 2048 * 2 B = 1.84 MB`, `M_early = 12`)
//! and `compute_entropy_weighted_slot_quotas` (`1.35x` in `1.30x..1.40x` for layers `1..=7`
//! vs `0.85x..0.90x` for layers `8..=23`, preserving total slot count exactly).
#![cfg(test)]

use flm_common::{Error, Result};
use flm_model::modules::prerouter::{
    CASCADE_DEFAULT_HIDDEN_DIM, CASCADE_DEFAULT_NUM_EXPERTS, CASCADE_END_LAYER,
    CASCADE_M_EARLY_TOP_K, CASCADE_NUM_LAYERS, CASCADE_START_LAYER, CASCADE_TOTAL_WEIGHT_BYTES,
    DEFAULT_CASCADE_RMS_EPS, DEFAULT_TOTAL_MOE_LAYERS, MAX_COVERED_QUOTA_MULTIPLIER,
    MAX_EARLY_QUOTA_MULTIPLIER, MIN_COVERED_QUOTA_MULTIPLIER, MIN_EARLY_QUOTA_MULTIPLIER,
    ResidualGateCascade, ResidualGateLayerWeights, compute_entropy_weighted_slot_quotas,
};

fn build_synthetic_cascade() -> Result<ResidualGateCascade> {
    let mut layers = Vec::with_capacity(CASCADE_NUM_LAYERS);
    for layer_idx in CASCADE_START_LAYER..=CASCADE_END_LAYER {
        let mut rms_norm_weight = vec![0.0_f32; CASCADE_DEFAULT_HIDDEN_DIM];
        for (d, slot) in rms_norm_weight.iter_mut().enumerate() {
            let step =
                f32::from(u16::try_from(d % 32).map_err(|e| Error::InvalidShape(e.to_string()))?);
            *slot = 0.90_f32 + step * 0.005_f32;
        }

        let mut gate_f32 = vec![0.0_f32; CASCADE_DEFAULT_NUM_EXPERTS * CASCADE_DEFAULT_HIDDEN_DIM];
        let layer_seed =
            u64::try_from(layer_idx).map_err(|e| Error::InvalidShape(e.to_string()))?;
        for e in 0..CASCADE_DEFAULT_NUM_EXPERTS {
            let e_u64 = u64::try_from(e).map_err(|err| Error::InvalidShape(err.to_string()))?;
            // Make experts `(layer_idx * 5 + k) % 64` for k in 0..12 have higher alignment with h_0.
            let rank_boost = if (0..CASCADE_M_EARLY_TOP_K)
                .any(|k| (layer_idx * 5 + k) % CASCADE_DEFAULT_NUM_EXPERTS == e)
            {
                0.08_f32
            } else {
                -0.02_f32
            };
            for d in 0..CASCADE_DEFAULT_HIDDEN_DIM {
                let d_u64 = u64::try_from(d).map_err(|err| Error::InvalidShape(err.to_string()))?;
                let hash = (layer_seed * 131 + e_u64 * 17 + d_u64) % 19;
                let hash_f32 = f32::from(
                    u8::try_from(hash).map_err(|err| Error::InvalidShape(err.to_string()))?,
                );
                let val = (hash_f32 - 9.0_f32) * 0.001_f32 + rank_boost;
                if let Some(slot) = gate_f32.get_mut(e * CASCADE_DEFAULT_HIDDEN_DIM + d) {
                    *slot = val;
                }
            }
        }

        layers.push(ResidualGateLayerWeights::from_f32(
            layer_idx,
            rms_norm_weight,
            &gate_f32,
            CASCADE_DEFAULT_NUM_EXPERTS,
            CASCADE_DEFAULT_HIDDEN_DIM,
        )?);
    }

    ResidualGateCascade::new(
        layers,
        CASCADE_DEFAULT_NUM_EXPERTS,
        CASCADE_DEFAULT_HIDDEN_DIM,
        CASCADE_M_EARLY_TOP_K,
        DEFAULT_CASCADE_RMS_EPS,
    )
}

#[test]
fn test_layer0_residual_gate_cascade_footprint_and_top12_candidates() -> Result<()> {
    let cascade = build_synthetic_cascade()?;

    // 1. Verify exact 7 * 64 * 2048 * 2 B = 1,835,008 B (1.84 MB) weight footprint across layers 1..=7.
    assert_eq!(cascade.layers.len(), 7);
    assert_eq!(
        cascade.total_gate_weight_bytes(),
        CASCADE_TOTAL_WEIGHT_BYTES
    );
    assert_eq!(cascade.total_gate_weight_bytes(), 7 * 64 * 2048 * 2);
    assert_eq!(cascade.total_gate_weight_bytes(), 1_835_008);

    // 2. The `residual_gate_lookahead` kernel is compiled on a real device in `crates/flm-ops/tests/test_l103_gpu_kernels_compile.rs`.

    // 3. Evaluate softmax(W_gate^(l) * RMSNorm(h_0)) at Layer 0 before Layer 1 begins.
    let h_0 = vec![0.5_f32; CASCADE_DEFAULT_HIDDEN_DIM];
    let schedule = cascade.plan_lookahead_and_quotas(&h_0, 460, DEFAULT_TOTAL_MOE_LAYERS)?;
    assert_eq!(schedule.candidates_by_layer.len(), 7);

    for (offset, cand) in schedule.candidates_by_layer.iter().enumerate() {
        let expected_layer = CASCADE_START_LAYER + offset;
        assert_eq!(cand.layer_idx, expected_layer);
        assert_eq!(cand.probabilities.len(), CASCADE_DEFAULT_NUM_EXPERTS);
        assert_eq!(cand.top_candidates.len(), CASCADE_M_EARLY_TOP_K);

        // Probabilities must form a valid normalized softmax distribution summing to 1.0.
        let prob_sum: f32 = cand.probabilities.iter().sum();
        assert!(
            (prob_sum - 1.0_f32).abs() < 1e-4_f32,
            "layer {expected_layer} softmax sum {prob_sum} != 1.0"
        );

        // Top-12 candidates must recover all 12 boosted experts for this layer.
        for k in 0..CASCADE_M_EARLY_TOP_K {
            let expected_expert = (expected_layer * 5 + k) % CASCADE_DEFAULT_NUM_EXPERTS;
            assert!(
                cand.top_candidates.contains(&expected_expert),
                "layer {expected_layer} top-12 {:?} missing boosted expert {expected_expert}",
                cand.top_candidates
            );
        }
    }

    Ok(())
}

#[test]
fn test_entropy_weighted_slot_quotas_multipliers_and_exact_sum() -> Result<()> {
    for &total_slots in &[230_usize, 368, 460, 512, 736, 1024] {
        let plan = compute_entropy_weighted_slot_quotas(total_slots, DEFAULT_TOTAL_MOE_LAYERS)?;

        // 1. Total slot count across layers 1..=23 must be preserved to the exact slot.
        let sum_quotas: usize = plan.layer_quotas.iter().sum();
        assert_eq!(
            sum_quotas, total_slots,
            "sum of layer_quotas ({sum_quotas}) != total_slots ({total_slots})"
        );
        assert_eq!(plan.layer_quotas.len(), 23);

        // 2. High-entropy unpredicted layers 1..=7 must receive 1.30x..1.40x (nominal 1.35x) of average quota.
        assert!(
            plan.early_layer_multiplier >= MIN_EARLY_QUOTA_MULTIPLIER
                && plan.early_layer_multiplier <= MAX_EARLY_QUOTA_MULTIPLIER,
            "total_slots={total_slots}: early_layer_multiplier {} outside [1.30, 1.40]",
            plan.early_layer_multiplier
        );

        // 3. Prerouter-covered layers 8..=23 must receive 0.85x..0.90x of average quota.
        assert!(
            plan.covered_layer_multiplier >= MIN_COVERED_QUOTA_MULTIPLIER
                && plan.covered_layer_multiplier <= MAX_COVERED_QUOTA_MULTIPLIER,
            "total_slots={total_slots}: covered_layer_multiplier {} outside [0.85, 0.90]",
            plan.covered_layer_multiplier
        );

        // 4. Every layer in 1..=7 must strictly exceed every layer in 8..=23.
        for early_layer in 1..=7 {
            let q_early = plan
                .quota_for_moe_layer(early_layer)
                .ok_or_else(|| Error::InvalidShape(format!("missing early layer {early_layer}")))?;
            for late_layer in 8..=23 {
                let q_late = plan.quota_for_moe_layer(late_layer).ok_or_else(|| {
                    Error::InvalidShape(format!("missing late layer {late_layer}"))
                })?;
                assert!(
                    q_early > q_late,
                    "early layer {early_layer} quota ({q_early}) <= late layer {late_layer} quota ({q_late})"
                );
            }
        }
    }

    Ok(())
}

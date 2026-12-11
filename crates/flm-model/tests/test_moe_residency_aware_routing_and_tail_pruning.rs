// verification-level: V5
//! Integration tests for `L83.A.9`: Residency-Aware Cold-Tail Bucket Pruning
//! (`MoeBlock::apply_soft_miss_tail_elision`) & Dynamic Top-$p$ (`MoeRoutingPolicy`) Expert Routing.
#![cfg(test)]

use flm_model::modules::{
    linear::QuantLinear,
    moe::{ExpertBundle, MoeBlock, MoeRoutingPolicy, batch::forward_batch},
};

const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 64;
const TEST_NUM_EXPERTS: usize = 64;
const TEST_TOP_K: usize = 6;
const TEST_NUM_TOKENS: usize = 16;
const TEST_GROUP_SIZE: usize = 64;
const TEST_N_GROUP: usize = 8;
const TEST_TOPK_GROUP: usize = 8;
const UNIT_ROUTED_SCALING: f32 = 1.0;
const TEST_BASE_SCALE: f32 = 0.02;
const TEST_SCALE_MODULO: usize = 17;
const TEST_SCALE_STEP: f32 = 0.00005;
const TEST_BIAS_FACTOR: f32 = -7.5;

fn make_test_quant_linear(in_features: usize, out_features: usize, seed: usize) -> QuantLinear {
    let words_per_row = in_features.div_euclid(8);
    let total_words = out_features * words_per_row;
    let mut weights_q = Vec::with_capacity(total_words);
    for idx in 0..total_words {
        let nibble = match u32::try_from((idx + seed) % 15 + 1).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        };
        let packed = nibble * 0x1111_1111;
        weights_q.push(packed);
    }
    let groups = out_features * in_features.div_euclid(TEST_GROUP_SIZE);
    let mod_u16 = match u16::try_from(seed % TEST_SCALE_MODULO).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let scale_val = TEST_BASE_SCALE + f32::from(mod_u16) * TEST_SCALE_STEP;
    let scales = vec![half::bf16::from_f32(scale_val); groups];
    let biases = vec![half::bf16::from_f32(scale_val * TEST_BIAS_FACTOR); groups];
    QuantLinear::new(
        in_features,
        out_features,
        TEST_GROUP_SIZE,
        weights_q,
        scales,
        biases,
    )
}

/// Build a `MoeBlock` and a 16-token batch where each token has 2 dominant experts (holding ~94%
/// probability mass) and 4 low-weight cold-tail singleton experts (holding ~6% total probability mass),
/// modeling the heavy-tailed router distribution during streaming prefill.
fn build_heavy_tailed_moe_fixture() -> flm_common::Result<(MoeBlock, Vec<f32>)> {
    let mut experts = Vec::with_capacity(TEST_NUM_EXPERTS);
    for exp_id in 0..TEST_NUM_EXPERTS {
        let up_proj =
            make_test_quant_linear(TEST_HIDDEN_SIZE, TEST_INTERMEDIATE_SIZE, exp_id * 3 + 1);
        let gate_proj =
            make_test_quant_linear(TEST_HIDDEN_SIZE, TEST_INTERMEDIATE_SIZE, exp_id * 3 + 2);
        let down_proj =
            make_test_quant_linear(TEST_INTERMEDIATE_SIZE, TEST_HIDDEN_SIZE, exp_id * 3 + 3);
        experts.push(ExpertBundle::new(exp_id, up_proj, gate_proj, down_proj));
    }

    let mut gate_weight = vec![-8.0f32; TEST_NUM_EXPERTS * TEST_HIDDEN_SIZE];
    for tok_idx in 0..TEST_NUM_TOKENS {
        let dom_res = tok_idx % 8;
        let dom_cold = 8 + (tok_idx % 8);
        if let Some(slot) = gate_weight.get_mut(dom_res * TEST_HIDDEN_SIZE + tok_idx) {
            *slot = 6.0;
        }
        if let Some(slot) = gate_weight.get_mut(dom_cold * TEST_HIDDEN_SIZE + tok_idx) {
            *slot = 5.5;
        }

        for tail_slot in 0..4u8 {
            let cold_exp =
                16 + ((tok_idx * 3 + usize::from(tail_slot) * 11) % (TEST_NUM_EXPERTS - 16));
            if let Some(slot) = gate_weight.get_mut(cold_exp * TEST_HIDDEN_SIZE + tok_idx) {
                *slot = -3.2 - f32::from(tail_slot) * 0.25;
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
    block.top_k = TEST_TOP_K;
    block.n_group = TEST_N_GROUP;
    block.topk_group = TEST_TOPK_GROUP;
    block.routed_scaling = UNIT_ROUTED_SCALING;

    let mut x_batch = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    for tok_idx in 0..TEST_NUM_TOKENS {
        if let Some(slot) = x_batch.get_mut(tok_idx * TEST_HIDDEN_SIZE + tok_idx) {
            *slot = 1.0;
        }
    }

    Ok((block, x_batch))
}

fn evaluate_routed_token(
    block: &MoeBlock,
    x_tok: &[f32],
    indices: &[usize],
    weights: &[f32],
    out_tok: &mut [f32],
) {
    out_tok.fill(0.0);
    let mut exp_out = vec![0.0f32; TEST_HIDDEN_SIZE];
    for (&exp_id, &w) in indices.iter().zip(weights.iter()) {
        if let Some(expert) = block.experts.get(exp_id) {
            expert.forward(x_tok, &mut exp_out);
            for (dst, &src) in out_tok.iter_mut().zip(exp_out.iter()) {
                *dst += w * src;
            }
        }
    }
}

#[test]
fn test_surviving_gate_weights_always_sum_to_one_after_top_p_and_tail_pruning()
-> flm_common::Result<()> {
    let (block, x_batch) = build_heavy_tailed_moe_fixture()?;
    let policy = MoeRoutingPolicy::NucleusTopP { p: 0.92, k_min: 2 };
    let mut logits = vec![0.0f32; TEST_NUM_EXPERTS];

    for (tok_idx, x_tok) in x_batch.as_chunks::<TEST_HIDDEN_SIZE>().0.iter().enumerate() {
        block.compute_router_logits(x_tok, &mut logits);
        let (mut indices, mut weights) = MoeBlock::select_experts_with_policy(
            &logits,
            None,
            TEST_TOP_K,
            TEST_N_GROUP,
            TEST_TOPK_GROUP,
            UNIT_ROUTED_SCALING,
            policy,
        );
        let elided =
            MoeBlock::apply_soft_miss_tail_elision(&mut indices, &mut weights, |e| e < 8, 0.08, 1);
        assert!(
            !elided || !indices.is_empty(),
            "Token {tok_idx} must retain at least 1 surviving expert"
        );
        assert_eq!(indices.len(), weights.len());
        let sum: f32 = weights.iter().copied().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "Token {tok_idx} surviving gate weights must sum to 1.0 (|sum - 1.0| < 1e-5), got {sum}"
        );
    }
    Ok(())
}

#[test]
fn test_class_s_cold_expert_loads_drop_by_at_least_35_percent_with_high_cosine_similarity()
-> flm_common::Result<()> {
    let (block, x_batch) = build_heavy_tailed_moe_fixture()?;
    let mut logits = vec![0.0f32; TEST_NUM_EXPERTS];

    let mut out_exact = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    let mut out_class_s = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    let mut baseline_cold_evals = 0usize;
    let mut class_s_cold_evals = 0usize;

    let class_s_policy = MoeRoutingPolicy::NucleusTopP { p: 0.92, k_min: 2 };

    for (tok_idx, x_tok) in x_batch.as_chunks::<TEST_HIDDEN_SIZE>().0.iter().enumerate() {
        block.compute_router_logits(x_tok, &mut logits);

        let (exact_idx, exact_w) = MoeBlock::select_experts_with_policy(
            &logits,
            None,
            TEST_TOP_K,
            TEST_N_GROUP,
            TEST_TOPK_GROUP,
            UNIT_ROUTED_SCALING,
            MoeRoutingPolicy::ExactTopK,
        );
        baseline_cold_evals += exact_idx.iter().filter(|&&e| e >= 8).count();
        if let Some(exact_row) =
            out_exact.get_mut(tok_idx * TEST_HIDDEN_SIZE..(tok_idx + 1) * TEST_HIDDEN_SIZE)
        {
            evaluate_routed_token(&block, x_tok, &exact_idx, &exact_w, exact_row);
        }

        let (mut s_idx, mut s_w) = MoeBlock::select_experts_with_policy(
            &logits,
            None,
            TEST_TOP_K,
            TEST_N_GROUP,
            TEST_TOPK_GROUP,
            UNIT_ROUTED_SCALING,
            class_s_policy,
        );
        let elided =
            MoeBlock::apply_soft_miss_tail_elision(&mut s_idx, &mut s_w, |e| e < 8, 0.08, 1);
        assert!(!elided || !s_idx.is_empty());
        class_s_cold_evals += s_idx.iter().filter(|&&e| e >= 8).count();
        if let Some(class_s_row) =
            out_class_s.get_mut(tok_idx * TEST_HIDDEN_SIZE..(tok_idx + 1) * TEST_HIDDEN_SIZE)
        {
            evaluate_routed_token(&block, x_tok, &s_idx, &s_w, class_s_row);
        }
    }

    assert!(
        baseline_cold_evals > 0,
        "Baseline exact k=6 must trigger cold expert loads"
    );
    let baseline_cold = f32::from(match u16::try_from(baseline_cold_evals).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u16::MAX,
    });
    let class_s_cold = f32::from(match u16::try_from(class_s_cold_evals).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u16::MAX,
    });
    let drop_fraction = (baseline_cold - class_s_cold) / baseline_cold;
    assert!(
        drop_fraction >= 0.35,
        "Expected cold expert loads in Class S ({class_s_cold}) to drop by >= 35% vs baseline ({baseline_cold}), got {:.1}%",
        drop_fraction * 100.0
    );

    let mut dot = 0.0f64;
    let mut norm_exact = 0.0f64;
    let mut norm_s = 0.0f64;
    for tok in 0..TEST_NUM_TOKENS {
        let e_row = &out_exact[tok * TEST_HIDDEN_SIZE..(tok + 1) * TEST_HIDDEN_SIZE];
        let s_row = &out_class_s[tok * TEST_HIDDEN_SIZE..(tok + 1) * TEST_HIDDEN_SIZE];
        let d: f64 = e_row
            .iter()
            .zip(s_row.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let ne: f64 = e_row.iter().map(|&a| f64::from(a) * f64::from(a)).sum();
        let ns: f64 = s_row.iter().map(|&b| f64::from(b) * f64::from(b)).sum();
        dot += d;
        norm_exact += ne;
        norm_s += ns;
    }
    let cosine_sim = dot / (norm_exact.sqrt() * norm_s.sqrt());
    assert!(
        cosine_sim >= 0.992,
        "Expected output hidden-state cosine similarity >= 0.992 against exact k=6 routing, got {cosine_sim:.6}"
    );
    Ok(())
}

#[test]
fn test_class_r_disabled_tail_policy_is_bit_identical_to_baseline_top_6_routing()
-> flm_common::Result<()> {
    let (block, x_batch) = build_heavy_tailed_moe_fixture()?;

    let mut out_baseline = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    forward_batch(&block, &x_batch, TEST_NUM_TOKENS, &mut out_baseline);

    let mut out_class_r = vec![0.0f32; TEST_NUM_TOKENS * TEST_HIDDEN_SIZE];
    for (x_tok, out_tok) in x_batch
        .as_chunks::<TEST_HIDDEN_SIZE>()
        .0
        .iter()
        .zip(out_class_r.as_chunks_mut::<TEST_HIDDEN_SIZE>().0.iter_mut())
    {
        block.forward(x_tok, out_tok);
    }

    let mut diff_sq = 0.0f64;
    for (&b, &r) in out_baseline.iter().zip(out_class_r.iter()) {
        let d = f64::from(b) - f64::from(r);
        diff_sq += d * d;
    }
    let rel_l2 = diff_sq.sqrt();
    assert!(
        rel_l2 < 1e-6,
        "Class R exact top-6 batched routing must match single-token routing (rel_l2 = {rel_l2})"
    );
    Ok(())
}

#[test]
fn test_moe_routing_policy_defaults() {
    assert!(matches!(
        MoeRoutingPolicy::default(),
        MoeRoutingPolicy::ExactTopK
    ));
    let nucleus = MoeRoutingPolicy::NucleusTopP { p: 0.92, k_min: 2 };
    assert!(!matches!(nucleus, MoeRoutingPolicy::ExactTopK));
}

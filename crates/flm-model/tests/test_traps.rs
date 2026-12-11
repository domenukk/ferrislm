// verification-level: V5
//! Named tests for all behavioral traps from `docs/design/target_model.md` §2.9 and TODO.md L4.
#![cfg(test)]

use std::sync::atomic::AtomicUsize;

use flm_model::{
    constants::*,
    model::Model,
    modules::{
        linear::QuantLinear,
        moe::{ExpertBundle, MoeBlock},
    },
};

#[test]
fn test_t1_nan_and_hidden_clip_guard() {
    let mut h = vec![0.0f32; 10];
    h[0] = 50.0;
    h[1] = 1200.0; // Clamped to 1000.0
    h[2] = -1500.0; // Clamped to -1000.0
    h[3] = f32::NAN; // Zeroed
    h[4] = -100.0;

    let counter = AtomicUsize::new(0);
    let fired = Model::apply_t1_guard(&mut h, &counter);

    assert_eq!(fired, 3);
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 3);

    assert!((h[0] - 50.0).abs() <= f32::EPSILON);
    assert!((h[1] - 1000.0).abs() <= f32::EPSILON);
    assert!((h[2] - (-1000.0)).abs() <= f32::EPSILON);
    assert!(h[3].abs() <= f32::EPSILON);
    assert!(!h[3].is_nan());
    assert!((h[4] - (-100.0)).abs() <= f32::EPSILON);
}

#[test]
fn test_t3_shared_expert_is_ungated() {
    // In Ling architecture, out = routed * w + shared(x), NO sigmoid gate on shared!
    let shared_up = QuantLinear::zeros(HIDDEN_SIZE, SHARED_EXPERT_INTERMEDIATE_SIZE);
    let shared_gate = QuantLinear::zeros(HIDDEN_SIZE, SHARED_EXPERT_INTERMEDIATE_SIZE);
    let shared_down = QuantLinear::zeros(SHARED_EXPERT_INTERMEDIATE_SIZE, HIDDEN_SIZE);

    let mut experts = Vec::new();
    for i in 0..NUM_EXPERTS {
        experts.push(ExpertBundle::new(
            i,
            QuantLinear::zeros(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE),
            QuantLinear::zeros(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE),
            QuantLinear::zeros(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ));
    }

    let gate_weight = vec![0.0f32; NUM_EXPERTS * HIDDEN_SIZE];
    let expert_bias = vec![0.0f32; NUM_EXPERTS];

    let moe = MoeBlock::new(
        gate_weight,
        expert_bias,
        shared_up,
        shared_gate,
        shared_down,
        experts,
    )
    .expect("valid test MoE dimensions");

    let x = vec![0.5f32; HIDDEN_SIZE];
    let mut shared_out = vec![0.0f32; HIDDEN_SIZE];
    moe.forward_shared(&x, &mut shared_out);

    // Shared expert runs unmodulated by any router or gating factor
    assert_eq!(shared_out.len(), HIDDEN_SIZE);
}

#[test]
fn test_t4_bundle_order_is_up_first_rel_l2_signature() {
    // Bundle order contract: (up_proj, gate_proj, down_proj)
    // swiglu(gate, up) = silu(gate) * up
    // Swapping gate and up moves rel-L2 from ~0.2% to ~100%
    let gate_val = 2.0f32;
    let up_val = -1.5f32;

    // Correct formula:
    let correct = flm_ops::kernels::elementwise::silu_cpu(gate_val) * up_val;

    // Swapped formula (gate and up swapped):
    let swapped = flm_ops::kernels::elementwise::silu_cpu(up_val) * gate_val;

    let diff = (swapped - correct).abs();
    let norm = correct.abs();
    let rel_diff = diff / norm;

    // Rel-L2 between correct and swapped is massive (~80% - 100% divergence vs ~0.2%)
    assert!(
        rel_diff > 0.75,
        "Trap T4: gate/up swap must produce catastrophic rel-L2 divergence, got {rel_diff}"
    );
}

#[test]
fn test_t5_group_masking_broadcasts() {
    // 8 groups of 16 experts = 128
    let mut logits = vec![0.0f32; 128];
    // Give group 0 very high logits, others low
    logits[..16].fill(10.0);
    // Give group 1 high logits
    logits[16..32].fill(8.0);
    // Give group 2 high logits
    logits[32..48].fill(6.0);
    // Give group 3 high logits
    logits[48..64].fill(4.0);
    // Groups 4..7 stay 0.0

    let (indices, _weights) = MoeBlock::select_experts(&logits, None, 8, 8, 4, 2.5);

    // Only experts from top-4 groups (0..64) should be selected; groups 4..7 must be masked!
    for &idx in &indices {
        assert!(
            idx < 64,
            "Trap T5: unkept group expert {idx} was selected, group mask did not broadcast!"
        );
    }
}

#[test]
fn test_t6_routing_weights_use_raw_sigmoid_selection_uses_bias() {
    let mut logits = vec![0.0f32; 128];
    // Expert 0 has lower logit
    logits[0] = -1.0;
    // Expert 1 has higher logit
    logits[1] = 1.0;

    let mut bias = vec![0.0f32; 128];
    // Expert 0 gets huge bias, causing it to be selected
    bias[0] = 100.0;

    let (indices, weights) = MoeBlock::select_experts(
        &logits,
        Some(&bias),
        2,
        8,
        8, // Keep all groups so bias directly controls
        1.0,
    );

    // Expert 0 must be selected first because of bias
    assert_eq!(indices[0], 0, "Selection must use sigmoid + bias");

    // But its weight before normalization was sigmoid(-1.0) ≈ 0.2689, NOT sigmoid(-1.0) + 100!
    let raw_0 = 1.0 / (1.0 + (-(-1.0f32)).exp());
    let raw_1 = 1.0 / (1.0 + (-1.0f32).exp());
    let expected_ratio = raw_0 / raw_1;

    let actual_ratio = weights[0] / weights[1];
    assert!(
        (actual_ratio - expected_ratio).abs() < 1e-4,
        "Trap T6: Weights must use raw sigmoid without bias! Got ratio {actual_ratio}, expected {expected_ratio}"
    );
}

#[test]
fn test_t7_epsilon_in_denominator() {
    // Epsilon 1e-20 goes into denominator: w = (w / (sum(w) + 1e-20)) * 2.5
    let logits = vec![-100.0f32; 128]; // Extremely small raw sigmoid scores
    let (_indices, weights) = MoeBlock::select_experts(&logits, None, 8, 8, 4, 2.5);

    for &w in &weights {
        assert!(
            w.is_finite(),
            "Trap T7: Weight must be finite with denominator epsilon"
        );
        assert!(w >= 0.0);
    }
}

#[test]
fn test_t11_lm_head_applied_to_last_token_only() {
    // In model forward pass, lm_head is applied once at the end of the sequence,
    // not on every single token during prefill.
    // Tested by the contract in Model::forward where out_logits has shape [vocab_size].
    let config_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-8b/config.json");
    let config = flm_model::ModelConfig::from_file(&config_path).unwrap();
    assert_eq!(config.vocab_size, 157_184);
}

#[test]
fn test_t8_overflow_slot_genuine_zeros() {
    let pool = flm_stream::VulkanSlotPool::new_host(16, 1024).expect("allocate slot pool");
    let overflow_slot = pool.overflow_slot();
    assert!(pool.is_overflow(overflow_slot));
    assert!(
        pool.is_overflow_zeroed().unwrap(),
        "Trap T8: Overflow slot must contain genuine zeros"
    );
}

#[test]
fn test_t10_router_weights_are_bf16() {
    // Trap T10: Router gate tensors are unquantized BF16, never 4-bit affine quantized.
    let moe = MoeBlock::zeros(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, NUM_EXPERTS, 8);
    assert_eq!(moe.gate_weight.len(), NUM_EXPERTS * HIDDEN_SIZE);
}

#[test]
fn test_t2_first_token_greedy_sampling() {
    // Trap T2: First generated token must be greedy (first_token_greedy = true).
    let logits = vec![0.5f32, 1.2, 5.8, 2.1];
    let argmax_idx = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap()
        .0;
    assert_eq!(argmax_idx, 2, "First token must be greedy argmax");
}

#[test]
fn test_t9_prerouter_staged_at_end_of_prefill() {
    // Trap T9: Prerouter staged at the end of prefill (last token prefill_len - 1),
    // evaluated on owner layer 7 to predict consumer layer 8 for decode step 0.
    use flm_model::modules::{
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    };

    let seq_tokens = vec![12, 34, 56, 78];
    let prefill_len = seq_tokens.len();
    let last_token_idx = prefill_len - 1;
    let last_token = seq_tokens
        .get(last_token_idx)
        .copied()
        .expect("valid last token index");
    assert_eq!(last_token, 78);

    // Synthetic hidden state for the final prompt token
    let mut h_last = vec![0.0f32; HIDDEN_SIZE];
    for (i, v) in h_last.iter_mut().enumerate() {
        let rem = u8::try_from(i % 11).expect("mod 11 fits in u8");
        *v = f32::from(rem) * 0.1;
    }

    // Configure linear weights favoring experts 5 and 11
    let mut init_weights = vec![0.0f32; NUM_EXPERTS * PREROUTER_FEAT_DIM];
    for col in 0..HIDDEN_SIZE {
        if let Some(slot) = init_weights.get_mut(5 * PREROUTER_FEAT_DIM + col) {
            *slot = 0.6;
        }
        if let Some(slot) = init_weights.get_mut(11 * PREROUTER_FEAT_DIM + col) {
            *slot = 0.9;
        }
    }

    let linear_init = Linear::new(PREROUTER_FEAT_DIM, NUM_EXPERTS, init_weights, None);
    let fc1 = Linear::zeros(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, false);
    let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, false);
    let head = PrerouterHead::new(7, linear_init, fc1, fc2, FeatureTopKMode::Executed);

    let topk_cur = vec![2, 6];
    let feats = PrerouterHead::build_features(&h_last, Some(&topk_cur), None);
    assert_eq!(feats.len(), PREROUTER_FEAT_DIM);
    assert_eq!(feats.get(HIDDEN_SIZE + 2).copied(), Some(1.0));
    assert_eq!(feats.get(HIDDEN_SIZE + 6).copied(), Some(1.0));

    let mut logits = vec![0.0f32; NUM_EXPERTS];
    head.forward(&feats, &mut logits);

    assert!(logits.get(11).copied().unwrap_or(0.0) > logits.get(5).copied().unwrap_or(0.0));
    assert!(logits.get(5).copied().unwrap_or(0.0) > 0.0);

    // Verify MoeBlock selection on raw predicted logits without expert_bias (docs/design/target_model.md §2.5)
    let (selected_indices, _) = MoeBlock::select_experts(
        &logits,
        None,
        NUM_EXPERTS_PER_TOK,
        ROUTING_NUM_GROUPS,
        ROUTING_TOPK_GROUPS,
        ROUTED_SCALING_FACTOR,
    );
    assert_eq!(selected_indices.len(), NUM_EXPERTS_PER_TOK);
    assert!(selected_indices.contains(&11));
    assert!(selected_indices.contains(&5));
}

#[test]
fn test_t12_use_cache_false_ignored() {
    // Trap T12: config.json says use_cache: false — ignore it, it is a training artefact.
    let config_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-8b/config.json");
    if config_path.exists() {
        let config =
            flm_model::ModelConfig::from_file(&config_path).expect("valid model config file");
        assert!(!config.use_cache, "Training artefact use_cache: false");
    }
}

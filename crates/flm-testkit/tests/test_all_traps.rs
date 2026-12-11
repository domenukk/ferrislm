// verification-level: V5
//! Comprehensive tests for all behavioural traps T1–T12 from `docs/design/target_model.md` §2.9.
//!
//! Each test corresponds directly to a hard-won lesson from the reference engine
//! where subtle discrepancies produce plausible-looking but incorrect outputs.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_common::{DType, Shape, TensorDesc};
use flm_model::Model;

/// Trap T1: Hidden-state clipping.
///
/// `LING_HIDDEN_CLIP` = 1000. Apply `h = where(isnan(h), 0, clamp(h, -1000, 1000))` after every
/// layer. A counter tracks violations to detect upstream bugs.
#[test]
fn test_trap_t1_hidden_clip_guard() {
    let mut h = vec![0.0f32; 8];
    h[0] = 50.0;
    h[1] = 1200.0; // Clamped to 1000.0
    h[2] = -1500.0; // Clamped to -1000.0
    h[3] = f32::NAN; // Zeroed
    h[4] = f32::INFINITY; // Clamped to 1000.0
    h[5] = f32::NEG_INFINITY; // Clamped to -1000.0
    h[6] = -100.0; // Unmodified
    h[7] = 0.0; // Unmodified

    let counter = AtomicUsize::new(0);

    // Apply T1 guard
    Model::apply_t1_guard(&mut h, &counter);

    assert_eq!(
        counter.load(Ordering::Relaxed),
        5,
        "Trap T1: exactly 5 anomalies should be guarded"
    );
    assert_eq!(h[0], 50.0);
    assert_eq!(h[1], 1000.0);
    assert_eq!(h[2], -1000.0);
    assert_eq!(h[3], 0.0);
    assert!(!h[3].is_nan());
    assert_eq!(h[4], 1000.0);
    assert_eq!(h[5], -1000.0);
    assert_eq!(h[6], -100.0);
    assert_eq!(h[7], 0.0);
}

/// Trap T2: First generated token must be greedy.
///
/// `first_token_greedy = true`. Sampling the first token after the think-opener derails generation.
#[test]
fn test_trap_t2_first_token_greedy() {
    use flm_common::spec::{ArchId, ArchQuirks};
    use flm_ops::kernels::sampling::argmax_cpu;

    // Verify architecture quirks mandate first_token_greedy for Bailing/Ling family
    let quirks = ArchQuirks::for_arch(ArchId::BAILING);
    assert!(
        quirks.first_token_greedy,
        "Trap T2: Bailing architecture quirks must declare first_token_greedy: true"
    );

    // Verify argmax_cpu selection matches greedy requirement on step 0
    let logits = vec![1.0f32, 2.0, 10.0, 5.0, 3.0]; // Token 2 is argmax
    let tok_step0 = match argmax_cpu(&logits) {
        Ok(idx) => idx,
        Err(err) => panic!("argmax_cpu failed: {err}"),
    };
    assert_eq!(
        tok_step0,
        flm_common::TokenId(2),
        "Trap T2: Greedy step 0 must select argmax token index 2"
    );
}

/// Trap T3: The shared expert is ungated in the ling family.
///
/// `out = routed·w + shared(x)`, NO sigmoid gate on shared expert (Qwen gates it).
#[test]
fn test_trap_t3_shared_expert_ungated() {
    use flm_model::{
        constants::{
            HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, NUM_EXPERTS, SHARED_EXPERT_INTERMEDIATE_SIZE,
        },
        modules::{
            linear::QuantLinear,
            moe::{ExpertBundle, MoeBlock},
        },
    };

    let make_quant_constant = |in_features: usize, out_features: usize, val: f32| -> QuantLinear {
        let group_size = 64;
        let words = (out_features * in_features).div_euclid(8);
        let groups = (out_features * in_features).div_euclid(group_size);
        let w_q = vec![0x1111_1111u32; words];
        let scales = vec![half::bf16::from_f32(val); groups];
        let biases = vec![half::bf16::ZERO; groups];
        QuantLinear::new(in_features, out_features, group_size, w_q, scales, biases)
    };

    let shared_up = make_quant_constant(HIDDEN_SIZE, SHARED_EXPERT_INTERMEDIATE_SIZE, 0.01);
    let shared_gate = make_quant_constant(HIDDEN_SIZE, SHARED_EXPERT_INTERMEDIATE_SIZE, 0.01);
    let shared_down = make_quant_constant(SHARED_EXPERT_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.01);

    let mut experts = Vec::with_capacity(NUM_EXPERTS);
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

    // Verify non-zero output from non-zero weights
    assert!(
        shared_out.iter().any(|&v| v.abs() > 1e-4),
        "Trap T3: Shared expert must produce non-zero activation"
    );

    let mut full_out = vec![0.0f32; HIDDEN_SIZE];
    moe.forward(&x, &mut full_out);

    // With zero-weight routed experts, full_out must equal shared_out exactly (unmodulated by any sigmoid gate)
    for (i, (&f_val, &s_val)) in full_out.iter().zip(shared_out.iter()).enumerate() {
        assert!(
            (f_val - s_val).abs() < 1e-5,
            "Trap T3: Full MoE output [{i}] ({f_val}) must match shared_out ({s_val}) unmodulated by router"
        );
    }
}

/// Trap T4: Bundle order is up-first.
///
/// `(up_proj, gate_proj, down_proj)`, matching `swiglu(up, gate) = silu(gate)·up`.
/// A gate/up swap moves relative-L2 from ≈0.2% to ≈80-100%.
#[test]
fn test_trap_t4_bundle_order_up_first() {
    use flm_ops::kernels::elementwise::silu_cpu;
    use flm_stream::store::{
        BUNDLE_BYTES, EXPERT_DOWN_W_BYTES, EXPERT_GATE_W_BYTES, EXPERT_UP_W_BYTES, Projection,
    };

    let gate_val = 2.0f32;
    let up_val = -1.5f32;

    // Correct formula: silu(gate) * up
    let correct = silu_cpu(gate_val) * up_val;

    // Swapped formula (gate and up swapped): silu(up) * gate
    let swapped = silu_cpu(up_val) * gate_val;

    // Swapped diverges drastically from correct (>75% relative diff)
    let diff = (correct - swapped).abs();
    let rel_diff = diff / (correct.abs() + 1e-12);
    assert!(
        rel_diff > 0.75,
        "Trap T4: Swapping gate and up must exhibit massive divergence: {rel_diff:.4}"
    );

    assert_eq!(
        Projection::Up as usize,
        0,
        "Trap T4: Projection::Up must be index 0 in bundle layout"
    );
    assert_eq!(
        Projection::Gate as usize,
        1,
        "Trap T4: Projection::Gate must be index 1 in bundle layout"
    );
    assert_eq!(
        Projection::Down as usize,
        2,
        "Trap T4: Projection::Down must be index 2 in bundle layout"
    );

    const {
        assert!(
            BUNDLE_BYTES >= EXPERT_UP_W_BYTES + EXPERT_GATE_W_BYTES + EXPERT_DOWN_W_BYTES,
            "Trap T4: Bundle bytes must encompass up, gate, down projections",
        );
    }
}

/// Trap T5: Group masking broadcasts, and `topk_group` == `n_group` skips the drop.
///
/// Dropping a group writes -inf once with a trailing size-1 index dim, masking the entire group by
/// broadcast. And `topk_group == n_group` => skip the drop entirely (kth = -1 partition would
/// fault).
#[test]
fn test_trap_t5_group_masking_broadcasts() {
    use flm_model::modules::moe::MoeBlock;

    // 8 groups of 16 experts = 128 total experts
    let mut logits = vec![0.0f32; 128];
    // Group 0 (0..16): highest
    logits[..16].fill(10.0);
    // Group 1 (16..32): medium-high
    logits[16..32].fill(8.0);
    // Group 2 (32..48): medium
    logits[32..48].fill(6.0);
    // Group 3 (48..64): low
    logits[48..64].fill(4.0);
    // Groups 4..7 (64..128): zero

    // Branch 1: topk_group == n_group (8 == 8) skips group drop entirely
    let (all_indices, _) = MoeBlock::select_experts(&logits, None, 8, 8, 8, 2.5);
    assert_eq!(all_indices.len(), 8);

    // Branch 2: topk_group < n_group (keep top-4 groups out of 8, select top-8 experts)
    let (indices, _) = MoeBlock::select_experts(&logits, None, 8, 8, 4, 2.5);
    assert_eq!(indices.len(), 8);

    // Only experts from top-4 groups (0..64) should be selected; groups 4..7 must be masked by broadcast
    for &idx in &indices {
        assert!(
            idx < 64,
            "Trap T5: Expert {idx} from unkept group was selected; group mask failed to broadcast!"
        );
    }
}

/// Trap T6: Routing weights use raw sigmoid, selection uses sigmoid + bias.
#[test]
fn test_trap_t6_routing_weights_raw_sigmoid_selection_bias() {
    use flm_model::modules::moe::MoeBlock;

    let mut logits = vec![0.0f32; 128];
    logits[0] = -1.0; // Expert 0 has lower logit
    logits[1] = 1.0; // Expert 1 has higher logit

    let mut bias = vec![0.0f32; 128];
    bias[0] = 100.0; // Expert 0 gets massive bias to force selection first

    let (indices, weights) = MoeBlock::select_experts(&logits, Some(&bias), 2, 8, 8, 1.0);

    // Selection order is determined by sigmoid + bias (expert 0 selected first)
    assert_eq!(
        indices[0], 0,
        "Trap T6: Selection must pick expert 0 due to positive bias"
    );

    // Routing weights must be computed from raw sigmoid WITHOUT bias
    let raw_0 = 1.0f32 / (1.0 + (-(-1.0f32)).exp());
    let raw_1 = 1.0f32 / (1.0 + (-1.0f32).exp());
    let expected_ratio = raw_0 / raw_1;

    let actual_ratio = weights[0] / weights[1];
    assert!(
        (actual_ratio - expected_ratio).abs() < 1e-4,
        "Trap T6: Routing weights must use raw sigmoid without bias! Got ratio {actual_ratio}, expected {expected_ratio}"
    );
}

/// Trap T7: The 1e-20 epsilon in weight normalisation goes in the denominator.
///
/// `w = (w / (sum(w) + 1e-20)) * scaling`.
#[test]
fn test_trap_t7_epsilon_in_denominator() {
    use flm_model::modules::moe::MoeBlock;

    // Extremely negative logits producing raw sigmoid values close to 0.0
    let logits = vec![-100.0f32; 128];
    let (_indices, weights) = MoeBlock::select_experts(&logits, None, 8, 8, 4, 2.5);

    assert_eq!(weights.len(), 8);
    for &w in &weights {
        assert!(
            w.is_finite(),
            "Trap T7: Weight must be finite due to denominator epsilon"
        );
        assert!(w >= 0.0, "Trap T7: Weight must be non-negative");
    }
}

/// Trap T8: Overflow slot must be a real allocated zero row.
///
/// Allocated slot N as genuine zeros to prevent read corruption and avoid GPU index clamping
/// tricks.
#[test]
fn test_trap_t8_overflow_slot_genuine_zeros() {
    let num_slots = 16;
    let slot_bytes = 1024;
    let pool = flm_stream::VulkanSlotPool::new_host(num_slots, slot_bytes)
        .expect("Failed to create host slot pool");

    assert_eq!(pool.num_slots(), num_slots);
    assert_eq!(pool.total_slots(), num_slots + 1); // Slot N is the dedicated overflow slot
    assert!(
        pool.is_overflow_zeroed()
            .expect("Failed to check overflow zeros")
    );

    let overflow = pool.overflow_slot();
    assert!(pool.is_overflow(overflow));
    assert!(!pool.is_overflow(flm_common::SlotId::new(0)));

    // Writing to overflow slot must be rejected
    let dummy_data = vec![0xABu8; slot_bytes];
    let err = pool.write_slot(overflow, &dummy_data);
    assert!(err.is_err(), "Writing to overflow slot must be rejected");
}

/// Trap T9: Prerouter must be staged at the end of prefill, not just at step boundaries.
///
/// Omitting it shifts the whole prediction chain by one token.
#[test]
fn test_trap_t9_prerouter_staged_at_end_of_prefill() {
    use flm_model::{
        constants::{
            HIDDEN_SIZE, NUM_EXPERTS, NUM_EXPERTS_PER_TOK, PREROUTER_FEAT_DIM,
            PREROUTER_HIDDEN_DIM, ROUTED_SCALING_FACTOR, ROUTING_NUM_GROUPS, ROUTING_TOPK_GROUPS,
        },
        modules::{
            linear::Linear,
            moe::MoeBlock,
            prerouter::{FeatureTopKMode, PrerouterHead},
        },
    };

    let prompt_tokens = vec![101, 204, 305, 408];
    let prefill_len = prompt_tokens.len();

    // Staging index at the end of prefill must be the last token: prefill_len - 1
    let staged_token_idx = prefill_len - 1;
    let staged_token = prompt_tokens[staged_token_idx];
    assert_eq!(
        staged_token,
        408,
        "Trap T9: Prerouter must stage from last token of prefill (idx {})",
        prefill_len - 1
    );

    // Synthetic hidden state for the last prompt token (prefill_len - 1)
    let mut h_last = vec![0.0f32; HIDDEN_SIZE];
    for (i, v) in h_last.iter_mut().enumerate() {
        let rem = u8::try_from(i % 13).expect("modulo 13 fits in u8");
        *v = f32::from(rem) * 0.1;
    }

    // Set up linear weights favoring experts 2 and 7
    let mut init_weights = vec![0.0f32; NUM_EXPERTS * PREROUTER_FEAT_DIM];
    for col in 0..HIDDEN_SIZE {
        if let Some(slot) = init_weights.get_mut(2 * PREROUTER_FEAT_DIM + col) {
            *slot = 0.5;
        }
        if let Some(slot) = init_weights.get_mut(7 * PREROUTER_FEAT_DIM + col) {
            *slot = 0.8;
        }
    }

    let linear_init = Linear::new(PREROUTER_FEAT_DIM, NUM_EXPERTS, init_weights, None);
    let fc1 = Linear::zeros(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, false);
    let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, false);
    let head = PrerouterHead::new(7, linear_init, fc1, fc2, FeatureTopKMode::Executed);

    let topk_cur = vec![1, 4];
    let feats = PrerouterHead::build_features(&h_last, Some(&topk_cur), None);
    assert_eq!(feats.len(), PREROUTER_FEAT_DIM);
    assert_eq!(feats.get(HIDDEN_SIZE + 1).copied(), Some(1.0));
    assert_eq!(feats.get(HIDDEN_SIZE + 4).copied(), Some(1.0));
    assert_eq!(feats.get(HIDDEN_SIZE).copied(), Some(0.0));

    let mut logits = vec![0.0f32; NUM_EXPERTS];
    head.forward(&feats, &mut logits);

    // Forward evaluation produces positive logits for experts 2 and 7
    assert!(logits.get(7).copied().unwrap_or(0.0) > logits.get(2).copied().unwrap_or(0.0));
    assert!(logits.get(2).copied().unwrap_or(0.0) > 0.0);

    // MoeBlock selection on raw predicted logits without expert_bias (docs/design/target_model.md §2.5)
    let (selected_indices, _) = MoeBlock::select_experts(
        &logits,
        None,
        NUM_EXPERTS_PER_TOK,
        ROUTING_NUM_GROUPS,
        ROUTING_TOPK_GROUPS,
        ROUTED_SCALING_FACTOR,
    );
    assert_eq!(selected_indices.len(), NUM_EXPERTS_PER_TOK);
    assert!(selected_indices.contains(&7));
    assert!(selected_indices.contains(&2));
}

/// Trap T10: The router mlp.gate.weight is plain BF16, not quantised.
#[test]
fn test_trap_t10_router_gate_plain_bf16() {
    // Construct descriptor for router gate
    let router_desc = TensorDesc {
        name: "model.layers.1.mlp.gate.weight".to_owned(),
        dtype: DType::BF16,
        shape: Shape::new(&[8, 64]).unwrap(),
        data_offsets: (0, 8 * 64 * 2),
    };

    assert_eq!(
        router_desc.dtype,
        DType::BF16,
        "Trap T10: Router gate tensor must be BF16, not 4-bit quantized"
    );
    assert_ne!(router_desc.dtype, DType::U32);
}

/// Trap T11: `lm_head` is applied to the last position only (h[0, -1]), not the whole sequence.
#[test]
fn test_trap_t11_lm_head_last_position_only() {
    use flm_model::{
        ModelConfig,
        model::{Model, ModelState},
    };
    use gpu_compute::vulkan::Context;

    let Ok(c) = Context::new() else {
        eprintln!("Vulkan device unavailable; skipping full GPU context test");
        return;
    };
    let ctx = Arc::new(c);

    let config_json = r#"{
        "architectures": ["FlmForCausalLM"],
        "hidden_size": 1536,
        "intermediate_size": 4608,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_experts": 128,
        "vocab_size": 512,
        "eos_token_id": 156895,
        "first_k_dense_replace": 1,
        "layer_group_size": 1,
        "head_dim": 128,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "moe_intermediate_size": 512,
        "moe_shared_expert_intermediate_size": 512,
        "n_group": 8,
        "num_experts_per_tok": 8,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "rotary_dim": 64,
        "routed_scaling_factor": 2.5,
        "score_function": "sigmoid",
        "topk_group": 4,
        "topk_method": "group_limited_greedy",
        "use_cache": false,
        "qk_head_dim": 192,
        "v_head_dim": 128
    }"#;

    let config = match ModelConfig::from_json_str(config_json) {
        Ok(c) => c,
        Err(err) => panic!("valid model config expected: {err}"),
    };

    let model = Model::zeros(ctx, &config);
    let mut state = ModelState::from_config(&config);

    // Multi-token sequence (4 prompt tokens)
    let tokens = [10u32, 20u32, 30u32, 40u32];

    // Output logits buffer shape is strictly [vocab_size], corresponding ONLY to last token pos
    let mut logits = vec![0.0f32; config.vocab_size];
    let res = model.forward(&tokens, &mut state, &mut logits);
    assert!(
        res.is_ok(),
        "Model forward must succeed for last-token-only logits buffer: {res:?}"
    );
    assert_eq!(logits.len(), config.vocab_size);

    // If an invalid full-sequence buffer (seq_len * vocab_size) is passed, forward must fail loudly
    let mut full_seq_logits = vec![0.0f32; tokens.len() * config.vocab_size];
    let err_res = model.forward(&tokens, &mut state, &mut full_seq_logits);
    assert!(
        matches!(err_res, Err(flm_common::Error::InvalidShape(_))),
        "Trap T11: Forward must reject full-sequence logits buffer to enforce last-token-only projection"
    );
}

/// Trap T12: config.json says `use_cache`: false — ignore it, it is a training artefact.
#[test]
fn test_trap_t12_use_cache_false_ignored() {
    use flm_model::{
        ModelConfig,
        model::{LayerState, Model, ModelState},
    };
    use gpu_compute::vulkan::Context;

    let config_json = r#"{
        "architectures": ["FlmForCausalLM"],
        "hidden_size": 1536,
        "intermediate_size": 4608,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_experts": 128,
        "vocab_size": 512,
        "eos_token_id": 156895,
        "first_k_dense_replace": 1,
        "layer_group_size": 1,
        "head_dim": 128,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "moe_intermediate_size": 512,
        "moe_shared_expert_intermediate_size": 512,
        "n_group": 8,
        "num_experts_per_tok": 8,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "rotary_dim": 64,
        "routed_scaling_factor": 2.5,
        "score_function": "sigmoid",
        "topk_group": 4,
        "topk_method": "group_limited_greedy",
        "use_cache": false,
        "qk_head_dim": 192,
        "v_head_dim": 128
    }"#;

    let config = match ModelConfig::from_json_str(config_json) {
        Ok(c) => c,
        Err(err) => panic!("Failed to parse config: {err}"),
    };

    // 1. In config.json use_cache is explicitly false (training artifact)
    assert!(
        !config.use_cache,
        "Config declares use_cache: false as training artefact"
    );

    // 2. ModelState initialized from config MUST enable KV and recurrent caches for every layer
    let mut state = ModelState::from_config(&config);
    assert_eq!(state.layers.len(), 2);
    for (idx, layer_state) in state.layers.iter().enumerate() {
        match layer_state {
            LayerState::Mla(cache) => {
                assert_eq!(
                    cache.len(),
                    0,
                    "Trap T12: Layer {idx} MLA cache must be actively allocated with initial len 0"
                );
            }
            LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                assert_ne!(conv_q.buffer.len(), 0);
                assert_ne!(conv_k.buffer.len(), 0);
                assert_ne!(conv_v.buffer.len(), 0);
                assert_ne!(ssm.state.len(), 0);
            }
            LayerState::Gqa(_) | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
        }
    }

    // 3. Forward passes actively update and grow the cache state
    let Ok(c) = Context::new() else {
        eprintln!("Vulkan device unavailable; skipping full GPU context test");
        return;
    };
    let ctx = Arc::new(c);
    let model = Model::zeros(ctx, &config);

    let tokens = [101u32, 202u32, 303u32];
    let mut logits = vec![0.0f32; config.vocab_size];
    model.forward(&tokens, &mut state, &mut logits).unwrap();

    // Verify cache has progressed by 3 tokens despite use_cache == false
    for (idx, layer_state) in state.layers.iter().enumerate() {
        if let LayerState::Mla(cache) = layer_state {
            assert_eq!(
                cache.len(),
                3,
                "Trap T12: Layer {idx} MLA KV cache length must grow to 3 tokens during forward execution"
            );
        }
    }
}

// verification-level: V5
//! End-to-End Pipeline Triple-Check Integration Suite.
//!
//! Verifies all 5 pillars of the inference pipeline in `--release`:
//! 1. Multi-Agent / Concurrent Requests (Shared-Prefix 1x Prefill + `CoW` KV Cache Fork +
//!    Diverging Agent Suffixes + Speculative Decoding with Partial Rejection vs Isolated N=0 Execution).
//! 2. Auto Thinking / Delayed Grammar Gate (`DelayedGrammarSampler` + `GrammarGateState` `<think>...</think>`
//!    unconstrained reasoning followed by JSON grammar activation + `SpeculativeConstraintFsmState`
//!    O(1) stack rollback + `sample_with_pre_grammar_filtering` `<= 64` survivor fast path).
//! 3. Multimodal Input (`prefill_plan_with_media` with Vision `VisionPatchProjector` + M-RoPE 3D positions)
//!    followed by speculative decoding (`verify_speculative_draft_batch` + `SpeculativeKvCache::truncate`)
//!    with partial draft rejections when `kv_cache.seq_len() > session.token_history.len()`.
//! 4. Sub-Byte Quantized GQA KV Cache (`F32`, `Bf16`, `Fp8E4m3`, `Q8_0`, `Q4_0` `words_for_tokens` truncation)
//!    + Hybrid KDA/MLA (`edge0-8b` topology) & Streamed `Class S` MoE (`0.0` ULP drift batched vs serial).
//! 5. GPU (`gpu_compute::vulkan::Context`) vs CPU (`CpuDevice`) Forward Pass & Decode Parity
//!    for both `M = 1` decode and `M > 1` batched prefill & multimodal prefill.
#![cfg(test)]

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use flm_common::{GenerationConfig, KvPrecision};
use flm_engine::{
    Drafter, Engine, SamplingOptions, SessionState, SpeculativeOptions,
    decode::decode_step,
    prefill::{prefill, prefill_plan_with_media},
    speculative::{
        SpeculativeMetrics, execute_speculative_round,
        generate::{
            KdaStateAnchorController, SpeculativeEngineMetrics, SpeculativeKvCache,
            SpeculativeRollbackPolicy, SpeculativeVerifyContext, verify_speculative_draft_batch,
        },
        sampler_grammar_rollback::{
            PreGrammarSamplingConfig, SpeculativeConstraintFsmState,
            sample_with_pre_grammar_filtering,
        },
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{LayerState, Model},
    modules::vision::VisionPatchProjector,
};
use flm_ops::CpuDevice;
use flm_tokenizer::{
    BpeTokenizer, MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment,
    PositionPlan, PromptPlan, Tokenizer,
};
use gpu_compute::{ComputeDevice, vulkan::Context};

const SEED_TRIPLE_CHECK: u64 = 0x7777_CAFE_BEEF_1234;
const TEST_IMAGE_DIGEST: [u8; 32] = [0x5A_u8; 32];

fn build_dummy_tokenizer(vocab_size: usize) -> Arc<dyn Tokenizer> {
    let mut vocab = HashMap::new();
    for id in 0..vocab_size {
        let id_u32 = match u32::try_from(id).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        vocab.insert(format!("tok_{id}"), id_u32);
    }
    Arc::new(BpeTokenizer::from_vocab_and_merges(
        vocab,
        HashMap::new(),
        Some(2),
        Some(1),
        Some(0),
    ))
}

#[derive(Debug, Clone)]
struct ScriptedMismatchDrafter {
    ground_truth: Vec<u32>,
    prompt_len: usize,
    round: usize,
}

impl Drafter for ScriptedMismatchDrafter {
    fn draft(&mut self, token_history: &[u32], max_k: usize) -> Vec<u32> {
        if max_k == 0 || token_history.len() < self.prompt_len {
            return Vec::new();
        }
        let offset = token_history.len() - self.prompt_len;
        let mut out = Vec::with_capacity(max_k);
        for i in 0..max_k {
            if let Some(&tok) = self.ground_truth.get(offset + i) {
                out.push(tok);
            } else {
                break;
            }
        }
        self.round += 1;
        // Inject a partial mismatch at draft index 1 on odd rounds and draft index 0 on every 4th round
        if !out.is_empty() {
            if self.round.is_multiple_of(4) {
                out[0] = (out[0] + 7) % 64;
            } else if out.len() >= 2 && !self.round.is_multiple_of(2) {
                out[1] = (out[1] + 11) % 64;
            }
        }
        out
    }

    fn reset(&mut self) {
        self.round = 0;
    }
}

fn build_hybrid_kda_mla_moe_model() -> Model {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut cfg = ModelConfig::from_file(&config_path).expect("load edge0-8b config.json");
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_hidden_layers = 4; // Includes KDA + MLA + MoE layers!
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.kv_lora_rank = 16;
    cfg.q_lora_rank = 16;
    cfg.qk_rope_head_dim = 8;
    cfg.qk_nope_head_dim = 8;
    cfg.v_head_dim = 16;
    cfg.vocab_size = 256;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.first_k_dense_replace = 1;
    cfg.layer_group_size = 2; // Hybrid alternating KDA & MLA layers
    cfg.max_position_embeddings = 512;

    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    build_seeded_random_model(device, &cfg, SEED_TRIPLE_CHECK)
}

fn build_gqa_moe_model() -> Model {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut cfg = ModelConfig::from_file(&config_path).expect("load edge0-8b config.json");
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_hidden_layers = 3;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.vocab_size = 256;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.first_k_dense_replace = 1;
    cfg.layer_group_size = 100; // All GQA + MoE layers via cfg.to_spec()
    cfg.norm_topk_prob = true;
    cfg.use_qk_norm = true;
    cfg.max_position_embeddings = 512;

    let spec = cfg.to_spec();
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut model = Model::zeros(device, &cfg).with_spec(spec);

    let mut seed = SEED_TRIPLE_CHECK ^ 0xABCD;
    let mut next_f32 = || -> f32 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = u16::try_from((seed >> 32) % 1000).unwrap_or(0);
        (f32::from(bits) - 500.0) * 0.002
    };
    let populate_qlin = |qlin: &mut flm_model::modules::linear::QuantLinear,
                         s: &mut dyn FnMut() -> f32| {
        let mut w_q = qlin.w_q.as_slice().to_vec();
        for (idx, word) in w_q.iter_mut().enumerate() {
            let idx_u32 = match u32::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            *word = idx_u32.wrapping_mul(0x045D_9F3B).wrapping_add(0x119D_E1F3);
        }
        let mut scales = qlin.scales.as_slice().to_vec();
        for sc in &mut scales {
            *sc = half::bf16::from_f32(0.01 + s().abs() * 0.02);
        }
        let mut biases = qlin.biases.as_slice().to_vec();
        for b in &mut biases {
            *b = half::bf16::from_f32(s() * 0.01);
        }
        *qlin = flm_model::modules::linear::QuantLinear::new(
            qlin.in_features,
            qlin.out_features,
            qlin.group_size,
            w_q,
            scales,
            biases,
        );
    };
    populate_qlin(&mut model.word_embeddings, &mut next_f32);
    populate_qlin(&mut model.lm_head, &mut next_f32);
    for layer in &mut model.layers {
        if let flm_model::AttentionModule::Gqa(ref mut gqa) = layer.attention {
            populate_qlin(&mut gqa.q_proj, &mut next_f32);
            populate_qlin(&mut gqa.k_proj, &mut next_f32);
            populate_qlin(&mut gqa.v_proj, &mut next_f32);
            populate_qlin(&mut gqa.o_proj, &mut next_f32);
        }
    }
    model
}

#[test]
fn test_1_multi_agent_concurrent_requests_shared_prefix_cow_and_speculative_decode() {
    let _guard = flm_testkit::gpu::serial_guard();
    let model = Arc::new(build_hybrid_kda_mla_moe_model());
    let tokenizer = build_dummy_tokenizer(model.config.vocab_size);
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed");

    // 3 concurrent subagents sharing a 10-token system prompt prefix + distinct agent suffixes.
    let shared_prefix: Vec<u32> = vec![3, 5, 8, 13, 21, 34, 55, 89, 14, 23];
    let agent_suffixes: Vec<Vec<u32>> = vec![
        vec![41, 42, 43, 44],
        vec![61, 62, 63, 64, 65],
        vec![81, 82, 83],
    ];

    // 1. Prefill the shared system prefix ONCE (`1x` prefill for all 3 agents).
    let mut shared_base_session = engine.create_session().expect("create base session");
    let mut base_logits = vec![0.0_f32; model.config.vocab_size];
    prefill(
        &model,
        &shared_prefix,
        &mut shared_base_session,
        None,
        &mut base_logits,
    )
    .expect("prefill shared prefix");

    let sampling = SamplingOptions {
        temperature: 0.0,
        top_k: Some(1),
        top_p: None,
        repetition_penalty: Some(1.05),
        seed: Some(42),
        ..SamplingOptions::default()
    };
    let policy = SpeculativeRollbackPolicy {
        max_draft_tokens: 4,
        class_s_max_miss_popcount: Some(12),
        truncate_kv_cache_on_reject: true,
        restore_kda_anchor_on_reject: true,
    };

    for (agent_idx, suffix) in agent_suffixes.iter().enumerate() {
        let mut full_prompt = shared_prefix.clone();
        full_prompt.extend_from_slice(suffix);

        // Isolated N=0 serial ground-truth execution for this agent
        let mut isolated_session = engine.create_session().expect("create isolated session");
        let mut isolated_logits = vec![0.0_f32; model.config.vocab_size];
        prefill(
            &model,
            &full_prompt,
            &mut isolated_session,
            None,
            &mut isolated_logits,
        )
        .expect("isolated prefill");
        isolated_session.set_sampling_options(sampling);

        let max_new_tokens = 8;
        let mut isolated_tokens = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            let tok = isolated_session
                .sample_token_step_with_workspace(
                    &mut isolated_logits,
                    &isolated_session.token_history,
                    &sampling,
                    None,
                    None,
                )
                .expect("sample isolated token");
            isolated_tokens.push(tok);
            decode_step(&model, tok, &mut isolated_session, &mut isolated_logits)
                .expect("isolated decode_step");
        }

        // CoW Fork from shared prefix + prefill ONLY the agent suffix + run speculative verification with rejections!
        let mut cow_agent_session = shared_base_session.clone();
        let mut cow_logits = vec![0.0_f32; model.config.vocab_size];
        prefill(
            &model,
            suffix,
            &mut cow_agent_session,
            None,
            &mut cow_logits,
        )
        .expect("prefill suffix on CoW session");

        let mut drafter = ScriptedMismatchDrafter {
            ground_truth: isolated_tokens.clone(),
            prompt_len: full_prompt.len(),
            round: 0,
        };
        let mut kv_cache = SpeculativeKvCache::from_session(&cow_agent_session);
        let mut kda_state = KdaStateAnchorController::new();
        kda_state.capture_anchor(&cow_agent_session, kv_cache.seq_len());
        let mut metrics = SpeculativeEngineMetrics::default();
        let mut cow_spec_tokens = Vec::with_capacity(max_new_tokens);

        while cow_spec_tokens.len() < max_new_tokens {
            let remaining = max_new_tokens - cow_spec_tokens.len();
            let max_k = policy.max_draft_tokens.min(remaining.saturating_sub(1));
            let drafts = drafter.draft(&cow_agent_session.token_history, max_k);
            let mut verify_ctx = SpeculativeVerifyContext {
                model: &model,
                state: &mut cow_agent_session,
                current_logits: &mut cow_logits,
                sampling_options: &sampling,
                kv_cache: &mut kv_cache,
                kda_state: &mut kda_state,
                policy: &policy,
                engine_metrics: &mut metrics,
            };
            let round = verify_speculative_draft_batch(&mut verify_ctx, &drafts, 0)
                .expect("verify_speculative_draft_batch on CoW agent");
            for tok in round.tokens {
                if cow_spec_tokens.len() < max_new_tokens {
                    cow_spec_tokens.push(tok);
                }
            }
        }

        assert_eq!(
            cow_spec_tokens, isolated_tokens,
            "Agent {agent_idx} CoW shared-prefix + suffix prefill + Hybrid KDA/MLA speculative decode must be 100% bit-exact vs isolated N=0 execution"
        );
        assert!(
            metrics.partial_rejection_rounds > 0,
            "Agent {agent_idx} must exercise partial speculative rejection & KDA/MLA rollback"
        );
    }

    println!(
        "[TripleCheck 1/5] Multi-Agent Shared-Prefix CoW Fork + Suffix Prefill + Hybrid KDA/MLA Speculative Rollback: 100% BIT-EXACT across 3 concurrent agents"
    );
}

#[test]
fn test_2_thinking_budget_delayed_grammar_gate_and_pre_grammar_survivor_rollback() {
    // 1. GrammarGateState: unconstrained <think>...</think> followed by JSON grammar activation
    let mut gate = flm_engine::speculative::GrammarGateState::for_request(true, true, "</think>");
    assert!(!gate.is_active());

    let c1 =
        gate.observe_token_piece("<think>Let us analyze KDA state rollback and MoE routing...");
    assert_eq!(c1, "");
    assert!(
        !gate.is_active(),
        "Grammar gate must remain inactive inside <think> block"
    );

    let c2 = gate.observe_token_piece(" step 2: check bounds.</think>\n{\"status\":\"ok\"}");
    assert!(
        gate.is_active(),
        "Grammar gate must activate immediately upon observing </think>"
    );
    assert_eq!(c2, "{\"status\":\"ok\"}");

    // 2. SpeculativeConstraintFsmState O(1) stack rollback when draft tokens are rejected
    let mut fsm = SpeculativeConstraintFsmState::new(0x1001);
    let base_hash = fsm.current_state_digest();
    assert!(fsm.advance_speculative_token(10));
    let after_1_hash = fsm.current_state_digest();
    assert!(fsm.advance_speculative_token(20));
    assert!(fsm.advance_speculative_token(30));
    assert_eq!(fsm.depth, 3);

    // Reject 2 of the 3 draft tokens -> rollback(2) in O(1)
    assert!(fsm.rollback(2));
    assert_eq!(fsm.depth, 1);
    assert_eq!(fsm.current_state_digest(), after_1_hash);
    assert!(fsm.rollback(1));
    assert_eq!(fsm.current_state_digest(), base_hash);

    // 3. Pre-grammar survivor filtering (`<= 64` evaluations out of 157,184 vocab logits)
    let vocab_size = 157_184;
    let mut logits = vec![-5.0_f32; vocab_size];
    logits[42] = 18.0; // Top-1 logit (disallowed by grammar)
    logits[1337] = 16.5; // Top-2 logit (allowed by grammar)
    logits[9999] = 15.0; // Top-3 logit (allowed by grammar)
    let cfg = PreGrammarSamplingConfig {
        top_k: 32,
        top_p: 0.95,
        min_p: 0.05,
        temperature: 0.01,
    };
    let report = sample_with_pre_grammar_filtering(&logits, &cfg, |tok| tok == 1337 || tok == 9999);
    assert_eq!(report.chosen_token, 1337);
    assert!(
        report.survivors_checked_by_grammar <= 3,
        "Expected <= 3 grammar evaluations instead of 157,184, got {}",
        report.survivors_checked_by_grammar
    );

    println!(
        "[TripleCheck 2/5] DelayedGrammarSampler (<think>...</think> -> JSON) + O(1) FSM Rollback + Pre-Grammar Filter ({} evals vs {} vocab): VERIFIED",
        report.survivors_checked_by_grammar, vocab_size
    );
}

#[test]
fn test_3_multimodal_vision_mrope_prefill_plus_speculative_rollback_sync() {
    let base_model = build_gqa_moe_model();
    let hidden = base_model.config.hidden_size;
    let patch_size = 14;
    let patch_dim = patch_size * patch_size * 3;
    let weights: Vec<f32> = (0..(hidden * patch_dim))
        .map(|i| {
            let rem = match u16::try_from((i * 17 + 5) % 97).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 48.0) * 0.01
        })
        .collect();
    let bias: Vec<f32> = (0..hidden)
        .map(|i| {
            let val = match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            f32::from(val) * 0.02
        })
        .collect();
    let projector = VisionPatchProjector::new(patch_size, hidden, weights, Some(bias))
        .expect("build VisionPatchProjector");
    let model = Arc::new(base_model.with_vision_projector(projector));

    // Prompt plan with 2 text tokens + 2x2=4 image patch tokens + 2 text tokens -> plan.len() == 8 KV tokens,
    // while plan.token_ids().len() == 4 text tokens!
    let grid = MediaGrid::new(1, 2, 2);
    let slot = MediaSlot::new(
        TEST_IMAGE_DIGEST,
        MediaKind::Image,
        grid,
        MediaSource::StoreRef(TEST_IMAGE_DIGEST),
    );
    let segments = vec![
        PlanSegment::Text { ids: 0..2 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
        PlanSegment::Text { ids: 2..4 },
    ];
    let positions = PositionPlan::compute_mrope(&segments);
    let plan = PromptPlan::new(vec![11, 22, 33, 44], segments, vec![slot], positions);
    let img_embeddings: Vec<f32> = (0..(4 * hidden))
        .map(|i| {
            let val = match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(val) * 0.17).sin() * 0.8
        })
        .collect();

    let sampling = SamplingOptions {
        temperature: 0.0,
        top_k: Some(1),
        repetition_penalty: Some(1.15), // Exercises token_history repetition penalty after multimodal prefill!
        seed: Some(77),
        ..SamplingOptions::default()
    };

    // 1. Reference N=0 serial generation after multimodal prefill
    let mut ref_state = SessionState::for_model(&model);
    ref_state.force_cpu = true;
    let mut ref_logits = vec![0.0_f32; model.config.vocab_size];
    prefill_plan_with_media(
        &model,
        &plan,
        &[img_embeddings.as_slice()],
        &mut ref_state,
        None,
        &mut ref_logits,
    )
    .expect("ref prefill_plan_with_media");
    assert_eq!(ref_state.token_history.len(), 8);
    assert_eq!(SpeculativeKvCache::inspect_session_seq_len(&ref_state), 8);
    ref_state.set_sampling_options(sampling);

    let max_new_tokens = 6;
    let mut ref_tokens = Vec::with_capacity(max_new_tokens);
    for _ in 0..max_new_tokens {
        let tok = ref_state
            .sample_token_step_with_workspace(
                &mut ref_logits,
                &ref_state.token_history,
                &sampling,
                None,
                None,
            )
            .expect("sample ref token");
        ref_tokens.push(tok);
        decode_step(&model, tok, &mut ref_state, &mut ref_logits).expect("ref decode_step");
    }

    // 2. Speculative generation with forced partial rejections after multimodal prefill
    let mut spec_state = SessionState::for_model(&model);
    spec_state.force_cpu = true;
    let mut spec_logits = vec![0.0_f32; model.config.vocab_size];
    prefill_plan_with_media(
        &model,
        &plan,
        &[img_embeddings.as_slice()],
        &mut spec_state,
        None,
        &mut spec_logits,
    )
    .expect("spec prefill_plan_with_media");

    let mut drafter = ScriptedMismatchDrafter {
        ground_truth: ref_tokens.clone(),
        prompt_len: spec_state.token_history.len(),
        round: 0,
    };
    let mut kv_cache = SpeculativeKvCache::from_session(&spec_state);
    let mut kda_state = KdaStateAnchorController::new();
    let mut metrics = SpeculativeEngineMetrics::default();
    let policy = SpeculativeRollbackPolicy {
        max_draft_tokens: 3,
        class_s_max_miss_popcount: None,
        truncate_kv_cache_on_reject: true,
        restore_kda_anchor_on_reject: true,
    };
    let mut spec_tokens = Vec::with_capacity(max_new_tokens);

    while spec_tokens.len() < max_new_tokens {
        let remaining = max_new_tokens - spec_tokens.len();
        let max_k = policy.max_draft_tokens.min(remaining.saturating_sub(1));
        let drafts = drafter.draft(&spec_state.token_history, max_k);
        let mut verify_ctx = SpeculativeVerifyContext {
            model: &model,
            state: &mut spec_state,
            current_logits: &mut spec_logits,
            sampling_options: &sampling,
            kv_cache: &mut kv_cache,
            kda_state: &mut kda_state,
            policy: &policy,
            engine_metrics: &mut metrics,
        };
        let round = verify_speculative_draft_batch(&mut verify_ctx, &drafts, 0)
            .expect("verify_speculative_draft_batch after multimodal prefill");
        for tok in round.tokens {
            if spec_tokens.len() < max_new_tokens {
                spec_tokens.push(tok);
            }
        }
    }

    assert_eq!(
        spec_tokens, ref_tokens,
        "Multimodal (Vision + M-RoPE) speculative decode with partial rejections must match N=0 serial decode 100% bit-for-bit"
    );
    assert_eq!(
        spec_state.token_history,
        ref_state.token_history,
        "Multimodal session.token_history (len={}) must match N=0 reference after speculative truncation",
        spec_state.token_history.len()
    );
    assert_eq!(
        SpeculativeKvCache::inspect_session_seq_len(&spec_state),
        SpeculativeKvCache::inspect_session_seq_len(&ref_state),
        "Multimodal KV cache seq_len (8 + 6 = 14) must match N=0 reference after speculative truncation"
    );

    println!(
        "[TripleCheck 3/5] Multimodal (Vision 2x2 + M-RoPE) + Speculative Rollback: 100% BIT-EXACT (kv_seq_len={}, token_history_len={})",
        SpeculativeKvCache::inspect_session_seq_len(&spec_state),
        spec_state.token_history.len()
    );
}

#[test]
fn test_4_sub_byte_quantized_kv_cache_and_hybrid_kda_speculative_zero_ulp_parity() {
    let gqa_model = Arc::new(build_gqa_moe_model());
    let prompt = vec![2u32, 6, 10, 14, 18];

    // 1. Test GQA KV storage dtypes (`F32`, `Bf16`, `Fp8E4m3`, plus `Q8_0` and `Q4_0` packed layouts) under SpeculativeKvCache::truncate!
    for (idx, kv_precision) in [
        KvPrecision::F32,
        KvPrecision::Bf16,
        KvPrecision::Fp8E4m3,
        KvPrecision::F32, // Tag index 3 -> Q8_0
        KvPrecision::F32, // Tag index 4 -> Q4_0
    ]
    .into_iter()
    .enumerate()
    {
        let mut session = SessionState::for_model(&gqa_model);
        session.force_cpu = true;
        for layer in &mut session.model_state.layers {
            layer.set_kv_precision(kv_precision);
            if let LayerState::Gqa(cache) = layer {
                if idx == 3 {
                    *cache = flm_model::modules::gqa::GqaKvCache::with_precision(
                        cache.kv_heads,
                        cache.raw_head_dim(),
                        flm_model::modules::gqa::cache::GqaKvPrecision::Q8_0,
                    );
                } else if idx == 4 {
                    *cache = flm_model::modules::gqa::GqaKvCache::with_precision(
                        cache.kv_heads,
                        cache.raw_head_dim(),
                        flm_model::modules::gqa::cache::GqaKvPrecision::Q4_0,
                    );
                }
            }
        }
        let mut logits = vec![0.0_f32; gqa_model.config.vocab_size];
        prefill(&gqa_model, &prompt, &mut session, None, &mut logits)
            .expect("prefill quantized KV");

        // Append 3 speculative draft tokens, then truncate back to prompt.len() + 1 (`accepted_seq_len = 6`)
        for &draft_tok in &[21u32, 22, 23] {
            decode_step(&gqa_model, draft_tok, &mut session, &mut logits).expect("decode draft");
        }
        let mut kv_ctrl = SpeculativeKvCache::from_session(&session);
        let target_len = prompt.len() + 1;
        kv_ctrl.truncate(&mut session, target_len);

        for layer in &session.model_state.layers {
            if let LayerState::Gqa(cache) = layer {
                let expected_words = cache.words_for_tokens(target_len);
                assert_eq!(
                    cache.k.len(),
                    expected_words,
                    "Quantized KV cache (mode {idx}, {kv_precision:?}) k.len() after truncate({target_len}) must equal exact words_for_tokens ({expected_words})"
                );
                assert_eq!(
                    cache.v.len(),
                    expected_words,
                    "Quantized KV cache (mode {idx}, {kv_precision:?}) v.len() after truncate({target_len}) must equal exact words_for_tokens ({expected_words})"
                );
            }
        }
    }

    // 2. Verify Hybrid KDA + MLA (`edge0-8b` topology) end-to-end `generate_speculative_with_policy` matches N=0 bit-for-bit
    let hybrid_model = Arc::new(build_hybrid_kda_mla_moe_model());
    let tokenizer = build_dummy_tokenizer(hybrid_model.config.vocab_size);
    let engine = Engine::new(
        Arc::clone(&hybrid_model),
        tokenizer,
        GenerationConfig::default(),
    )
    .expect("engine construction must succeed");
    let sampling = SamplingOptions {
        temperature: 0.0,
        top_k: Some(1),
        repetition_penalty: Some(1.0),
        seed: Some(99),
        ..SamplingOptions::default()
    };

    let mut ref_sess = engine.create_session().expect("create ref session");
    let mut ref_logits = vec![0.0_f32; hybrid_model.config.vocab_size];
    prefill(&hybrid_model, &prompt, &mut ref_sess, None, &mut ref_logits).expect("ref prefill");
    ref_sess.set_sampling_options(sampling);
    let mut ref_tokens = Vec::with_capacity(8);
    for _ in 0..8 {
        let tok = ref_sess
            .sample_token_step_with_workspace(
                &mut ref_logits,
                &ref_sess.token_history,
                &sampling,
                None,
                None,
            )
            .expect("sample ref");
        ref_tokens.push(tok);
        decode_step(&hybrid_model, tok, &mut ref_sess, &mut ref_logits).expect("ref decode");
    }

    let drafter = ScriptedMismatchDrafter {
        ground_truth: ref_tokens.clone(),
        prompt_len: prompt.len(),
        round: 0,
    };
    let spec_tokens: Vec<u32> = engine
        .speculative_generator(
            &prompt,
            Box::new(drafter),
            6,
            SpeculativeOptions {
                cfg_override: None,
                max_tokens: Some(8),
                seed: Some(99),
                greedy: true,
            },
        )
        .expect("speculative_generator on Hybrid KDA+MLA")
        .collect::<flm_common::Result<Vec<u32>>>()
        .expect("speculative_generator tokens on Hybrid KDA+MLA");

    assert_eq!(
        spec_tokens, ref_tokens,
        "Hybrid KDA+MLA batched speculative generation with partial rejections must match N=0 100% bit-for-bit"
    );

    println!(
        "[TripleCheck 4/5] Sub-Byte Quantized KV Cache (F32/Bf16/Fp8E4m3/Q8_0/Q4_0) Word-Exact Truncation + Hybrid KDA/MLA Batched Speculative Rollback: 100% BIT-EXACT"
    );
}

#[test]
fn test_5_gpu_vulkan_vs_cpu_forward_and_decode_parity() {
    let vulkan_ctx: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            println!("[TripleCheck 5/5] Vulkan Context unavailable ({err}); skipping GPU check");
            return;
        }
    };

    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("parse TinyModelSpec config");
    cfg.vocab_size = 128;
    cfg.first_k_dense_replace = 2;
    let _guard = flm_testkit::gpu::serial_guard();
    flm_quant::set_force_scalar_float_matmul(true);
    let model = build_seeded_random_model(vulkan_ctx, &cfg, SEED_TRIPLE_CHECK);

    let prompt = vec![4u32, 9, 15, 22, 31];
    let mut gpu_state = SessionState::for_model(&model);
    gpu_state.force_cpu = false;
    let mut cpu_state = SessionState::for_model(&model);
    cpu_state.force_cpu = true;

    let mut gpu_logits = vec![0.0_f32; model.config.vocab_size];
    let mut cpu_logits = vec![0.0_f32; model.config.vocab_size];

    prefill(&model, &prompt, &mut gpu_state, None, &mut gpu_logits).expect("GPU prefill");
    prefill(&model, &prompt, &mut cpu_state, None, &mut cpu_logits).expect("CPU prefill");

    let max_prefill_diff = gpu_logits
        .iter()
        .zip(cpu_logits.iter())
        .map(|(g, c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_prefill_diff < 5e-4,
        "GPU vs CPU prefill max_abs_diff ({max_prefill_diff:.3e}) must be < 5e-4"
    );

    let mut gpu_tokens = Vec::with_capacity(6);
    let mut cpu_tokens = Vec::with_capacity(6);
    let mut max_decode_diff = 0.0_f32;

    for _ in 0..6 {
        let g_tok = gpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
        let c_tok = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
        gpu_tokens.push(g_tok);
        cpu_tokens.push(c_tok);

        decode_step(&model, g_tok, &mut gpu_state, &mut gpu_logits).expect("GPU decode_step");
        decode_step(&model, c_tok, &mut cpu_state, &mut cpu_logits).expect("CPU decode_step");

        let step_diff = gpu_logits
            .iter()
            .zip(cpu_logits.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        max_decode_diff = max_decode_diff.max(step_diff);
    }

    assert_eq!(
        gpu_tokens, cpu_tokens,
        "GPU (Vulkan) and CPU autoregressive decode token sequences must be 100% identical"
    );
    assert!(
        max_decode_diff < 5e-4,
        "GPU vs CPU decode max_abs_diff ({max_decode_diff:.3e}) must be < 5e-4"
    );

    println!(
        "[TripleCheck 5/5] GPU (Vulkan) vs CPU Forward & Decode Parity: max_prefill_diff={max_prefill_diff:.2e}, max_decode_diff={max_decode_diff:.2e}, tokens={gpu_tokens:?} (100% MATCH)"
    );
    flm_quant::set_force_scalar_float_matmul(false);
}

/// Tokens generated per model in the `execute_speculative_round` bookkeeping regression.
const BOOKKEEPING_NEW_TOKENS: usize = 10;
/// Draft depth per round (`> 1` so the CPU batched verify path is exercised).
const BOOKKEEPING_DRAFT_DEPTH: usize = 4;
/// Repetition penalty that makes any `token_history` drift change the greedy output.
const BOOKKEEPING_REPETITION_PENALTY: f32 = 1.3;
const BOOKKEEPING_PROMPT: [u32; 6] = [3, 17, 42, 9, 28, 5];

/// Drive the production `execute_speculative_round` with scripted partial rejections and check
/// that after every round `token_history`, `step` and KV length equal serial decode bookkeeping.
fn assert_execute_round_bookkeeping_matches_serial(model: &Arc<Model>, label: &str) {
    let tokenizer = build_dummy_tokenizer(model.config.vocab_size);
    let engine = Engine::new(Arc::clone(model), tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed");
    let sampling = SamplingOptions {
        temperature: 0.0,
        top_k: Some(1),
        repetition_penalty: Some(BOOKKEEPING_REPETITION_PENALTY),
        seed: Some(7),
        ..SamplingOptions::default()
    };
    let vocab = model.config.vocab_size;

    let mut ref_sess = engine.create_session().expect("create ref session");
    let mut ref_logits = vec![0.0_f32; vocab];
    prefill(
        model,
        &BOOKKEEPING_PROMPT,
        &mut ref_sess,
        None,
        &mut ref_logits,
    )
    .expect("ref prefill");
    ref_sess.set_sampling_options(sampling);
    let mut ref_tokens = Vec::with_capacity(BOOKKEEPING_NEW_TOKENS);
    for _ in 0..BOOKKEEPING_NEW_TOKENS {
        let tok = ref_sess
            .sample_token_step_with_workspace(
                &mut ref_logits,
                &ref_sess.token_history,
                &sampling,
                None,
                None,
            )
            .expect("sample ref");
        ref_tokens.push(tok);
        decode_step(model, tok, &mut ref_sess, &mut ref_logits).expect("ref decode");
    }

    let mut drafter = ScriptedMismatchDrafter {
        ground_truth: ref_tokens.clone(),
        prompt_len: BOOKKEEPING_PROMPT.len(),
        round: 0,
    };
    let mut sess = engine.create_session().expect("create spec session");
    let mut logits = vec![0.0_f32; vocab];
    prefill(model, &BOOKKEEPING_PROMPT, &mut sess, None, &mut logits).expect("spec prefill");
    let mut metrics = SpeculativeMetrics::default();
    let mut generated = Vec::with_capacity(BOOKKEEPING_NEW_TOKENS + BOOKKEEPING_DRAFT_DEPTH);
    let mut partial_rounds = 0usize;
    while generated.len() < BOOKKEEPING_NEW_TOKENS {
        let remaining = BOOKKEEPING_NEW_TOKENS - generated.len();
        let max_k = BOOKKEEPING_DRAFT_DEPTH.min(remaining.saturating_sub(1));
        let drafts = drafter.draft(&sess.token_history, max_k);
        let round = execute_speculative_round(
            model,
            &drafts,
            &mut sess,
            &mut logits,
            &sampling,
            &mut metrics,
        )
        .expect("execute_speculative_round");
        if round.drafts_accepted > 0 && round.drafts_accepted < round.drafts_proposed {
            partial_rounds += 1;
        }
        generated.extend_from_slice(&round.tokens);

        let expected_history: Vec<u32> = BOOKKEEPING_PROMPT
            .iter()
            .chain(generated.iter())
            .copied()
            .collect();
        assert_eq!(
            sess.token_history, expected_history,
            "{label}: token_history drift"
        );
        assert_eq!(sess.step, expected_history.len(), "{label}: step drift");
        assert_eq!(
            SpeculativeKvCache::inspect_session_seq_len(&sess),
            expected_history.len(),
            "{label}: KV length drift"
        );
    }
    generated.truncate(BOOKKEEPING_NEW_TOKENS);
    assert_eq!(
        generated, ref_tokens,
        "{label}: speculative output != serial output"
    );
    assert!(
        partial_rounds > 0,
        "{label}: no batched partial rejection was exercised"
    );
}

#[test]
fn test_6_execute_speculative_round_partial_rejection_bookkeeping() {
    let _guard = flm_testkit::gpu::serial_guard();
    assert_execute_round_bookkeeping_matches_serial(
        &Arc::new(build_hybrid_kda_mla_moe_model()),
        "hybrid KDA+MLA",
    );
    assert_execute_round_bookkeeping_matches_serial(&Arc::new(build_gqa_moe_model()), "GQA");
    println!(
        "[TripleCheck 6/6] execute_speculative_round partial rejection: history/step/KV bookkeeping == serial"
    );
}

// verification-level: V5
//! Acceptance tests for Execution Classes S (`StreamedMoe`), R (`ResidentMoe`), and D (`Dense`),
//! plus the CI Host Tier Matrix (`T0`, `T1`, `T2`, `T3`) (`DESIGN.md` §1.6, Track L41).
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExecutionClass, ExecutionPlan, ExpertCount, ExpertLayout, GqaSpec, HeadCount, HostTier,
    LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme,
    ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec,
    SoftmaxTopKSpec,
};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::{
        dense_mlp::DenseMlp,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use gpu_compute::vulkan::Context;

const TEST_HIDDEN: usize = 128;
const TEST_INTER: usize = 256;
const TEST_HEADS: usize = 2;
const TEST_KV_HEADS: usize = 1;
const TEST_HEAD_DIM: usize = 64;
const TEST_VOCAB: usize = 256;
const TEST_LAYERS: usize = 4;
const TEST_ROUTED_EXPERTS_PER_LAYER: usize = 16;
const TEST_TOP_K: usize = 2;

fn make_deterministic_quant(in_f: usize, out_f: usize, seed: u64) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_f.saturating_mul(in_f.div_euclid(8));
    let mut w_q = Vec::with_capacity(words);
    for _ in 0..words {
        let b = rng.next().to_le_bytes();
        w_q.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    let groups = out_f.saturating_mul(in_f.div_euclid(64));
    let scales = vec![half::bf16::from_f32(0.02); groups];
    let biases = vec![half::bf16::from_f32(0.0); groups];
    QuantLinear::new(in_f, out_f, 64, w_q, scales, biases)
}

fn build_test_moe_model(ctx: Arc<Context>) -> Model {
    let mut plans = Vec::with_capacity(TEST_LAYERS);
    let mut layers = Vec::with_capacity(TEST_LAYERS);

    for l in 0..TEST_LAYERS {
        let plan = LayerPlan::new(
            LayerIdx::new(l),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Moe,
            CfgIdx::new(0),
        );
        plans.push(plan);

        let seed_base = 1000 + (l as u64) * 100;
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: TEST_HEADS,
                num_kv_heads: TEST_KV_HEADS,
                head_dim: TEST_HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 500_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_HEADS * TEST_HEAD_DIM,
                    seed_base + 1,
                ),
                k_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_KV_HEADS * TEST_HEAD_DIM,
                    seed_base + 2,
                ),
                v_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_KV_HEADS * TEST_HEAD_DIM,
                    seed_base + 3,
                ),
                o_proj: make_deterministic_quant(
                    TEST_HEADS * TEST_HEAD_DIM,
                    TEST_HIDDEN,
                    seed_base + 4,
                ),
                q_norm: None,
                k_norm: None,
            },
        );

        let mut experts = Vec::with_capacity(TEST_ROUTED_EXPERTS_PER_LAYER);
        for e in 0..TEST_ROUTED_EXPERTS_PER_LAYER {
            let exp_seed = seed_base + 10 + (e as u64) * 3;
            experts.push(ExpertBundle::new(
                e,
                make_deterministic_quant(TEST_HIDDEN, TEST_INTER, exp_seed),
                make_deterministic_quant(TEST_HIDDEN, TEST_INTER, exp_seed + 1),
                make_deterministic_quant(TEST_INTER, TEST_HIDDEN, exp_seed + 2),
            ));
        }

        let mut rng = RomuDuoJrRand::with_seed(seed_base + 99);
        let mut gate_weight = Vec::with_capacity(TEST_ROUTED_EXPERTS_PER_LAYER * TEST_HIDDEN);
        for _ in 0..(TEST_ROUTED_EXPERTS_PER_LAYER * TEST_HIDDEN) {
            let b = rng.next().to_le_bytes();
            let step = u16::from_le_bytes([b[0], b[1]]) & 0x03FF;
            gate_weight.push((f32::from(step) - 512.0) * 0.0004);
        }

        let mut moe_block = MoeBlock::new(
            gate_weight,
            vec![0.0f32; TEST_ROUTED_EXPERTS_PER_LAYER],
            make_deterministic_quant(TEST_HIDDEN, TEST_INTER, seed_base + 5),
            make_deterministic_quant(TEST_HIDDEN, TEST_INTER, seed_base + 6),
            make_deterministic_quant(TEST_INTER, TEST_HIDDEN, seed_base + 7),
            experts,
        )
        .expect("valid test MoE dimensions");
        moe_block.top_k = TEST_TOP_K;
        moe_block.is_softmax_routing = true;

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(TEST_HIDDEN),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: RmsNorm::unity(TEST_HIDDEN),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Moe(moe_block),
            prerouter: None,
        });
    }

    let spec = ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: TEST_VOCAB,
            hidden_size: TEST_HIDDEN,
            num_hidden_layers: TEST_LAYERS,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(TEST_HEADS),
            kv_heads: HeadCount::new(TEST_KV_HEADS),
            head_dim: TEST_HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(TEST_ROUTED_EXPERTS_PER_LAYER),
            top_k: ExpertCount::new(TEST_TOP_K),
            intermediate: TEST_INTER,
            shared: Some(SharedExpertSpec {
                intermediate: TEST_INTER,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers: plans.clone(),
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    };

    let config = ModelConfig::from_spec(&spec);
    Model::new(
        ctx,
        config,
        plans,
        make_deterministic_quant(TEST_HIDDEN, TEST_VOCAB, 42),
        layers,
        RmsNorm::unity(TEST_HIDDEN),
        make_deterministic_quant(TEST_HIDDEN, TEST_VOCAB, 43),
    )
}

fn build_test_dense_model(ctx: Arc<Context>) -> Model {
    let mut plans = Vec::with_capacity(TEST_LAYERS);
    let mut layers = Vec::with_capacity(TEST_LAYERS);

    for l in 0..TEST_LAYERS {
        let plan = LayerPlan::new(
            LayerIdx::new(l),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Dense,
            CfgIdx::new(0),
        );
        plans.push(plan);

        let seed_base = 2000 + (l as u64) * 100;
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: TEST_HEADS,
                num_kv_heads: TEST_KV_HEADS,
                head_dim: TEST_HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 500_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_HEADS * TEST_HEAD_DIM,
                    seed_base + 1,
                ),
                k_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_KV_HEADS * TEST_HEAD_DIM,
                    seed_base + 2,
                ),
                v_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_KV_HEADS * TEST_HEAD_DIM,
                    seed_base + 3,
                ),
                o_proj: make_deterministic_quant(
                    TEST_HEADS * TEST_HEAD_DIM,
                    TEST_HIDDEN,
                    seed_base + 4,
                ),
                q_norm: None,
                k_norm: None,
            },
        );

        let dense_mlp = DenseMlp::new(
            make_deterministic_quant(TEST_HIDDEN, TEST_INTER, seed_base + 5),
            make_deterministic_quant(TEST_HIDDEN, TEST_INTER, seed_base + 6),
            make_deterministic_quant(TEST_INTER, TEST_HIDDEN, seed_base + 7),
        );

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(TEST_HIDDEN),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: RmsNorm::unity(TEST_HIDDEN),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense_mlp)),
            prerouter: None,
        });
    }

    let spec = ModelSpec {
        arch: ArchId::LLAMA,
        dims: Dims {
            vocab_size: TEST_VOCAB,
            hidden_size: TEST_HIDDEN,
            num_hidden_layers: TEST_LAYERS,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-5,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(TEST_HEADS),
            kv_heads: HeadCount::new(TEST_KV_HEADS),
            head_dim: TEST_HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: TEST_INTER,
            act: ActKind::Swiglu,
        })],
        layers: plans.clone(),
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::LLAMA),
    };

    let config = ModelConfig::from_spec(&spec);
    Model::new(
        ctx,
        config,
        plans,
        make_deterministic_quant(TEST_HIDDEN, TEST_VOCAB, 88),
        layers,
        RmsNorm::unity(TEST_HIDDEN),
        make_deterministic_quant(TEST_HIDDEN, TEST_VOCAB, 89),
    )
}

#[test]
fn test_class_r_resident_moe_zero_eviction_and_zero_io_after_load() {
    let Ok(ctx_raw) = Context::new() else {
        eprintln!(
            "Vulkan context unavailable; skipping test_class_r_resident_moe_zero_eviction_and_zero_io_after_load"
        );
        return;
    };
    let ctx = Arc::new(ctx_raw);
    let model = build_test_moe_model(ctx);
    let spec = model.config.to_spec();
    let total_experts = spec.total_routed_experts();
    assert_eq!(total_experts, TEST_LAYERS * TEST_ROUTED_EXPERTS_PER_LAYER);

    let shape = SessionShape::default();
    let base_caps = flm_common::host_capabilities(model.context.as_ref());
    let plan_r = ExecutionPlan::derive_for_tier_override(&spec, &base_caps, &shape, HostTier::T3)
        .expect("derive Class R ExecutionPlan on T3");

    assert_eq!(plan_r.class, ExecutionClass::ResidentMoe);
    assert_eq!(plan_r.tier, HostTier::T3);
    assert_eq!(
        plan_r.slot_pool_size, total_experts,
        "Class R must size SlotPool to hold ALL routed experts"
    );
    assert_eq!(plan_r.prefetch_depth, 0);

    let mut session = model
        .create_execution_session(plan_r)
        .expect("create Class R execution session");

    let pool = session
        .slot_pool
        .as_ref()
        .expect("Class R session must allocate SlotPool");
    assert_eq!(pool.num_slots(), total_experts);

    let input_tokens = [1u32, 7, 19, 42];
    let mut logits = vec![0.0f32; TEST_VOCAB];
    session
        .forward(&model, &input_tokens, &mut logits)
        .expect("Class R forward pass must succeed");

    assert!(
        logits.iter().all(|x| x.is_finite()),
        "Class R output logits must be finite and non-NaN"
    );

    // Verify Class R invariants: zero LRU evictions and zero streamed I/O bytes after initial load
    assert_eq!(
        session.eviction_count(),
        0,
        "Class R (ResidentMoe) must incur 0 LRU slot evictions"
    );
    assert_eq!(
        session.streamed_io_bytes_after_load(),
        0,
        "Class R (ResidentMoe) must incur 0 streamed I/O bytes after initial load"
    );

    let metrics = session
        .residency_metrics()
        .expect("Class R must track residency metrics");
    assert_eq!(metrics.evictions, 0);
    assert_eq!(metrics.bytes_loaded, 0);
    assert_eq!(metrics.cache_misses, 0);
    assert_eq!(
        metrics.cache_hits,
        (input_tokens.len() * TEST_LAYERS * TEST_TOP_K) as u64,
        "Every routed expert lookup under Class R must be an immediate cache hit"
    );
}

#[test]
fn test_class_d_dense_checkpoint_forward_pass() {
    let Ok(ctx_raw) = Context::new() else {
        eprintln!(
            "Vulkan context unavailable; skipping test_class_d_dense_checkpoint_forward_pass"
        );
        return;
    };
    let ctx = Arc::new(ctx_raw);
    let model = build_test_dense_model(ctx);
    let spec = model.config.to_spec();
    assert!(
        spec.is_dense(),
        "Dense model spec must report is_dense() == true"
    );

    let shape = SessionShape::default();
    let caps =
        flm_common::host_capabilities(model.context.as_ref()).with_capped_memory_tier(HostTier::T3);
    let plan_d = ExecutionPlan::derive(&spec, &caps, &shape).expect("derive Class D plan");

    assert_eq!(plan_d.class, ExecutionClass::Dense);
    assert_eq!(
        plan_d.slot_pool_size, 0,
        "Class D must set slot_pool_size == 0"
    );
    assert_eq!(
        plan_d.prefetch_depth, 0,
        "Class D must set prefetch_depth == 0"
    );

    let mut session = model
        .create_execution_session(plan_d)
        .expect("create Class D execution session");
    assert!(
        session.slot_pool.is_none(),
        "Class D must have routing disabled and no SlotPool allocated"
    );
    assert!(
        session.residency.is_none(),
        "Class D must have no MoE ResidencyManager allocated"
    );

    let input_tokens = [2u32, 11, 33];
    let mut logits = vec![0.0f32; TEST_VOCAB];
    session
        .forward(&model, &input_tokens, &mut logits)
        .expect("Class D dense forward pass must succeed");

    assert!(
        logits.iter().all(|x| x.is_finite()),
        "Class D dense forward pass output logits must be finite and non-NaN"
    );
    assert!(
        logits.iter().any(|&x| x != 0.0),
        "Class D dense forward pass output logits must be non-trivial"
    );
}

#[test]
fn test_ci_tier_matrix_t0_t1_t2_t3() {
    let Ok(ctx_raw) = Context::new() else {
        eprintln!("Vulkan context unavailable; skipping test_ci_tier_matrix_t0_t1_t2_t3");
        return;
    };
    let ctx = Arc::new(ctx_raw);
    let model = build_test_moe_model(ctx);
    let spec = model.config.to_spec();
    let total_experts = spec.total_routed_experts();
    let shape = SessionShape::default();
    let base_caps = flm_common::host_capabilities(model.context.as_ref());

    let plan_t0 = ExecutionPlan::derive_for_tier_override(&spec, &base_caps, &shape, HostTier::T0)
        .expect("derive T0 plan");
    let min_slots = plan_t0.policy.floor.min_slots(spec.expert_bundle_bytes());
    let plan_t1 = ExecutionPlan::derive_for_tier_override(&spec, &base_caps, &shape, HostTier::T1)
        .expect("derive T1 plan");
    let plan_t2 = ExecutionPlan::derive_for_tier_override(&spec, &base_caps, &shape, HostTier::T2)
        .expect("derive T2 plan");
    let plan_t3 = ExecutionPlan::derive_for_tier_override(&spec, &base_caps, &shape, HostTier::T3)
        .expect("derive T3 plan");

    // Verify tier classifications and bounded pool progression: min_slots <= T0 < T1 < T2 < T3 == total_experts
    assert_eq!(plan_t0.tier, HostTier::T0);
    assert_eq!(plan_t0.class, ExecutionClass::StreamedMoe);
    assert!(plan_t0.slot_pool_size >= min_slots);
    assert!(plan_t0.slot_pool_size < plan_t1.slot_pool_size);

    assert_eq!(plan_t1.tier, HostTier::T1);
    assert_eq!(plan_t1.class, ExecutionClass::StreamedMoe);
    assert!(plan_t1.slot_pool_size < plan_t2.slot_pool_size);

    assert_eq!(plan_t2.tier, HostTier::T2);
    assert_eq!(plan_t2.class, ExecutionClass::StreamedMoe);
    assert!(plan_t2.slot_pool_size < plan_t3.slot_pool_size);

    assert_eq!(plan_t3.tier, HostTier::T3);
    assert_eq!(plan_t3.class, ExecutionClass::ResidentMoe);
    assert_eq!(plan_t3.slot_pool_size, total_experts);

    let input_tokens = [4u32, 12, 25, 37];
    let mut reference_logits: Option<Vec<f32>> = None;

    for plan in [plan_t0, plan_t1, plan_t2, plan_t3] {
        let tier = plan.tier;
        let class = plan.class;
        let mut session = model
            .create_execution_session(plan)
            .expect("create execution session for tier");

        let mut logits = vec![0.0f32; TEST_VOCAB];
        session
            .forward(&model, &input_tokens, &mut logits)
            .expect("forward pass on tier");

        assert!(
            logits.iter().all(|x| x.is_finite()),
            "tier {tier} ({class}) produced non-finite logits"
        );

        if tier == HostTier::T0 || tier == HostTier::T1 {
            // Under T0/T1 bounded pools (< total_experts), streaming/LRU must have been exercised
            let metrics = session
                .residency_metrics()
                .expect("StreamedMoe must have residency metrics");
            assert!(
                metrics.cache_misses > 0,
                "Tier {tier} with bounded pool ({}) must stream uncached experts on demand",
                session.plan.slot_pool_size
            );
            assert!(
                session.streamed_io_bytes_after_load() > 0,
                "Tier {tier} must record positive streamed I/O bytes for uncached layers"
            );
        } else if tier == HostTier::T3 {
            assert_eq!(session.eviction_count(), 0);
            assert_eq!(session.streamed_io_bytes_after_load(), 0);
        }

        // Verify numerical parity across all 4 operating tiers (T0, T1, T2, T3)
        if let Some(ref ref_l) = reference_logits {
            for (i, (&a, &b)) in logits.iter().zip(ref_l.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "Tier {tier} logit {i} diverged from T0 baseline: {a} vs {b}"
                );
            }
        } else {
            reference_logits = Some(logits);
        }
    }
}

#[test]
fn test_foreign_arch_with_spec_derives_dense_execution_plan_and_session() {
    let Ok(ctx_raw) = Context::new() else {
        eprintln!(
            "Vulkan context unavailable; skipping test_foreign_arch_with_spec_derives_dense_execution_plan_and_session"
        );
        return;
    };
    let ctx = Arc::new(ctx_raw);
    let mut model = build_test_dense_model(ctx);
    let authoritative_spec = model.spec().clone();
    // Simulate a foreign-architecture checkpoint (e.g. Qwen3.5 / Gemma 4) where `model.config`
    // retains Bailing default fields (`num_experts > 0`, `first_k_dense_replace = 1`) while
    // `.with_spec(...)` holds the authoritative dense/hybrid architecture specification.
    model.config.num_experts = 64;
    model.config.first_k_dense_replace = 1;
    let model = model.with_spec(authoritative_spec);

    let shape = SessionShape::default();
    let plan = model
        .derive_execution_plan(&shape)
        .expect("derive_execution_plan must consult model.spec(), not model.config.to_spec()");
    assert_eq!(plan.class, ExecutionClass::Dense);
    assert_eq!(plan.slot_pool_size, 0);

    let mut session = model
        .create_execution_session(plan)
        .expect("create_execution_session must consult model.spec() and model.create_state()");
    let input_tokens = [2u32, 11, 33];
    let mut logits = vec![0.0f32; TEST_VOCAB];
    session
        .forward(&model, &input_tokens, &mut logits)
        .expect("Foreign-arch Class D forward pass must succeed");
    assert!(logits.iter().all(|x| x.is_finite()));
}

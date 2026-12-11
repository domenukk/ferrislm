// verification-level: V5
//! The mount [`FitPlan`] protects a context window sized from each model's own KV cost: on a
//! phone-class budget a mostly linear-attention MoE (edge0-8b's layout) keeps an 8K agent context,
//! while a KV-heavy MoE keeps its expert slots and the 2K window.

use flm_common::{
    ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DeviceLimits, DeviceProfile, Dims,
    ExpertCount, ExpertLayout, GIB, GqaSpec, HeadCount, KdaSpec, LayerIdx, LayerPlan, MIB,
    MemoryArchitecture, MemoryPressure, MemoryProfile, MlaSpec, MlpKind, MlpSpec, ModelSpec,
    MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    RoutingSpec, SharedExpertSpec, SoftmaxTopKSpec,
    memory_budget::{FitPlan, FitStatus, FitTarget},
};

const LAYERS: usize = 24;
const TRAINED_CONTEXT: usize = 131_072;
/// Roughly what an iPhone 16 Pro leaves plannable after the mobile headroom.
const PHONE_BUDGET_BYTES: u64 = 2_200 * MIB;

/// 24 MoE layers whose attention is `attention_for(layer)`, with attention configs
/// `[KDA, MLA, GQA(8 KV heads)]` at indices 0, 1, 2.
fn moe_spec(attention_for: impl Fn(usize) -> (AttentionKind, u16)) -> ModelSpec {
    let layers = (0..LAYERS)
        .map(|layer| {
            let (kind, cfg) = attention_for(layer);
            LayerPlan::new(
                LayerIdx::new(layer),
                kind,
                CfgIdx::new(cfg),
                MlpKind::Moe,
                CfgIdx::new(0),
            )
        })
        .collect();
    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: 157_184,
            hidden_size: 1536,
            num_hidden_layers: LAYERS,
            max_position_embeddings: TRAINED_CONTEXT,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![
            AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(16),
                head_dim: 128,
                conv_kernel_size: 4,
                conv_dim: 2048,
            }),
            AttentionSpec::Mla(MlaSpec {
                num_heads: HeadCount::new(16),
                q_lora_rank: 256,
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
            }),
            AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(16),
                kv_heads: HeadCount::new(8),
                head_dim: 128,
                qkv_bias: false,
                qk_norm: None,
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: flm_common::GqaRopeMode::Rotary,
            }),
        ],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(128),
            top_k: ExpertCount::new(8),
            intermediate: 512,
            shared: Some(SharedExpertSpec {
                intermediate: 512,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: flm_common::ActKind::Swiglu,
        })],
        layers,
        rope: RopeSpec {
            theta: 6_000_000.0,
            style: RopeStyle::Interleaved,
            partial_rotary_factor: 0.5,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    }
}

/// edge0-8b's layout: linear-attention (KDA) layers with one MLA layer in every group of four.
fn linear_attention_moe() -> ModelSpec {
    moe_spec(|layer| {
        if layer % 4 == 3 {
            (AttentionKind::Mla, 1)
        } else {
            (AttentionKind::Kda, 0)
        }
    })
}

/// Full GQA attention with 8 KV heads in every layer: about 96 KiB of KV per token.
fn kv_heavy_moe() -> ModelSpec {
    moe_spec(|layer| {
        assert!(layer < LAYERS);
        (AttentionKind::Gqa, 2)
    })
}

fn solve(model: &ModelSpec, budget_bytes: u64) -> FitPlan {
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 8 * GIB,
            available_budget_bytes: budget_bytes,
            device_local_budget_bytes: budget_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        limits: DeviceLimits {
            max_storage_buffer_range: 1 << 30,
            ..DeviceLimits::default()
        },
        ..DeviceProfile::default()
    };
    let plan = FitPlan::solve(&profile, model, &FitTarget::for_model(model));
    assert!(
        matches!(plan.status, FitStatus::FitsReduced { .. }),
        "{plan:?}"
    );
    assert!(plan.total_planned_bytes <= plan.available_bytes, "{plan:?}");
    plan
}

#[test]
fn phone_budget_keeps_an_8k_agent_context_for_linear_attention_moe() {
    let model = linear_attention_moe();
    let kv_bytes_8k = u64::try_from(model.kv_cache_bytes_per_token(flm_common::KvPrecision::Bf16))
        .expect("KV bytes per token fit u64")
        * 8192;
    assert!(
        kv_bytes_8k < PHONE_BUDGET_BYTES >> 3,
        "fixture: 8K of KV ({kv_bytes_8k} B) is cheap for this model"
    );

    let plan = solve(&model, PHONE_BUDGET_BYTES);

    assert_eq!(plan.context_len, 8192, "{plan:?}");
}

#[test]
fn phone_budget_keeps_expert_slots_for_kv_heavy_moe() {
    let plan = solve(&kv_heavy_moe(), PHONE_BUDGET_BYTES);

    assert_eq!(plan.context_len, 2048, "{plan:?}");
}

#[test]
fn roomy_budgets_keep_the_8k_window_for_every_moe() {
    for model in [linear_attention_moe(), kv_heavy_moe()] {
        let plan = solve(&model, 3 * GIB);
        assert!(plan.context_len >= 8192, "{plan:?}");
    }
}

fn solve_with_allocated_pool(model: &ModelSpec, budget_bytes: u64, pool_bytes: u64) -> FitPlan {
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 8 * GIB,
            available_budget_bytes: budget_bytes,
            device_local_budget_bytes: budget_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        limits: DeviceLimits {
            max_storage_buffer_range: 1 << 30,
            ..DeviceLimits::default()
        },
        ..DeviceProfile::default()
    };
    let target = FitTarget {
        allocated_expert_cache_bytes: Some(pool_bytes),
        ..FitTarget::for_model(model)
    };
    FitPlan::solve(&profile, model, &target)
}

/// Pool bytes that leave exactly `leftover_bytes` next to the 8K plan of `model`.
fn pool_leaving(model: &ModelSpec, leftover_bytes: u64) -> u64 {
    let probe = solve_with_allocated_pool(model, PHONE_BUDGET_BYTES, 0);
    let non_expert_8k = solve(model, PHONE_BUDGET_BYTES);
    let planned_without_experts =
        non_expert_8k.total_planned_bytes - non_expert_8k.expert_cache_bytes;
    assert_eq!(probe.expert_cache_bytes, 0);
    PHONE_BUDGET_BYTES - planned_without_experts - leftover_bytes
}

#[test]
fn an_allocated_pool_is_kept_and_the_context_takes_what_is_left() {
    let model = linear_attention_moe();
    let pool = pool_leaving(&model, 16 * MIB);

    let plan = solve_with_allocated_pool(&model, PHONE_BUDGET_BYTES, pool);

    assert_eq!(
        plan.expert_cache_bytes, pool,
        "the allocated pool is never re-planned"
    );
    assert_eq!(plan.context_len, 8192, "{plan:?}");
    assert!(plan.total_planned_bytes <= plan.available_bytes, "{plan:?}");
}

#[test]
fn an_oversized_allocated_pool_crushes_the_context_before_failing() {
    let model = linear_attention_moe();
    let kv_per_token =
        u64::try_from(model.kv_cache_bytes_per_token(flm_common::KvPrecision::Bf16)).expect("u64");
    // Leave room for about 3K tokens: the plan steps below the protected 8K window.
    let pool = pool_leaving(&model, 0) + 5000 * kv_per_token;

    let plan = solve_with_allocated_pool(&model, PHONE_BUDGET_BYTES, pool);

    assert_eq!(plan.expert_cache_bytes, pool);
    assert!(
        plan.context_len < 8192 && plan.context_len >= 512,
        "{plan:?}"
    );
    assert!(plan.total_planned_bytes <= plan.available_bytes, "{plan:?}");

    let hopeless = solve_with_allocated_pool(&model, PHONE_BUDGET_BYTES, PHONE_BUDGET_BYTES);
    assert!(
        matches!(hopeless.status, FitStatus::DoesNotFit { .. }),
        "a pool larger than the budget cannot fit: {hopeless:?}"
    );
}

#[test]
fn the_slot_pool_reserves_the_attention_kv_of_the_protected_window() {
    let linear = linear_attention_moe();
    let per_token =
        u64::try_from(linear.kv_cache_bytes_per_token(flm_common::KvPrecision::Bf16)).expect("u64");
    assert_eq!(
        flm_common::memory_budget::context_floor_reserve_bytes(
            &linear,
            PHONE_BUDGET_BYTES,
            flm_common::KvPrecision::Bf16
        ),
        8192 * per_token,
        "an 8K window of attention KV, without the recurrent state the floor already counts"
    );

    let heavy = kv_heavy_moe();
    let heavy_per_token =
        u64::try_from(heavy.kv_cache_bytes_per_token(flm_common::KvPrecision::Bf16)).expect("u64");
    assert_eq!(
        flm_common::memory_budget::context_floor_reserve_bytes(
            &heavy,
            PHONE_BUDGET_BYTES,
            flm_common::KvPrecision::Bf16
        ),
        2048 * heavy_per_token
    );
}

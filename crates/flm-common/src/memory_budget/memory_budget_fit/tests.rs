use flm_config::UnitFraction;

use super::{
    DEFAULT_PREFILL_CHUNK, DISCRETE_LOW_VRAM_BUDGET_BYTES, FIT_MIN_CONTEXT_LEN, FitPlan, FitStatus,
    FitTarget, HOST_STREAMED_TRUNK_WORKING_SET_BYTES, PREFILL_CHUNK_CLASS_S_MAX,
    PREFILL_CHUNK_CLASS_S_MIN, PREFILL_CHUNK_LOW_VRAM, PREFILL_CHUNK_MEDIUM_VRAM,
    ROOMY_BUDGET_CONTEXT_FLOOR, RUNTIME_SCRATCH_HEADROOM_BYTES, TIGHT_BUDGET_MIN_CONTEXT_FLOOR,
    TIGHT_FIT_BUDGET_BYTES, compute_io_and_prefill_staging_bytes, compute_model_kv_bytes,
    context_floor_reserve_bytes, derive_io_threads, healthy_context_floor,
};
use crate::{
    plan::{AttentionKind, LayerPlan, MlpKind},
    policy::{
        DeviceLimits, DeviceProfile, KvPrecision, MemoryArchitecture, MemoryPressure,
        MemoryProfile, SessionShape, compute_feasibility_floor,
    },
    spec::{
        ActKind, ArchId, ArchQuirks, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, ExpertLayout,
        GqaRopeMode, GqaSpec, KdaSpec, MlaSpec, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec,
        QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle, RoutingSpec,
        SharedExpertSpec, SoftmaxTopKSpec,
    },
    types::{ExpertCount, HeadCount, LayerIdx},
};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;
const TEST_MOE_LAYERS: usize = 48;
const TEST_TRAINED_CTX: usize = 65_536;

/// `AMD Radeon PRO W6400` dedicated `DEVICE_LOCAL` heap (`3.98 GiB` = `4,075 MiB`).
const W6400_DISCRETE_VRAM_BYTES: u64 = 4_075 * MIB;
/// Workstation host physical RAM (`250 GiB`) paired with the discrete 4 GiB card.
const WORKSTATION_HOST_RAM_BYTES: u64 = 250 * GIB;
/// Workstation GTT spillover budget (`125 GiB`) exposed by Linux `RADV`.
const WORKSTATION_GTT_SPILLOVER_BYTES: u64 = 125 * GIB;
/// Max storage buffer binding range on RADV (`2 GiB`).
const RADV_MAX_STORAGE_BUFFER_RANGE: u64 = 2 * GIB;
const DISCRETE_4GIB_HOST_RAM: u64 = 64 * GIB;
const DISCRETE_4GIB_SAFETY_MARGIN: u64 = 256 * MIB;

/// Canonical `edge0-8b` (`BailingMoeV3`) dimensions.
const EDGE0_8B_LAYERS: usize = 24;
const EDGE0_8B_VOCAB: usize = 157_184;
const EDGE0_8B_HIDDEN: usize = 1536;
const EDGE0_8B_DENSE_INTER: usize = 4608;
const EDGE0_8B_MOE_INTER: usize = 512;
const EDGE0_8B_EXPERTS: usize = 128;
const EDGE0_8B_TOP_K: usize = 8;
const EDGE0_8B_MAX_POS: usize = 131_072;
const EDGE0_8B_W6400_SLOTS: u64 = 644;

/// Canonical `edge0-35b` (`Qwen3.6-35B-A3B`) dimensions.
const EDGE0_35B_LAYERS: usize = 40;
const EDGE0_35B_VOCAB: usize = 248_320;
const EDGE0_35B_HIDDEN: usize = 2048;
const EDGE0_35B_MOE_INTER: usize = 512;
const EDGE0_35B_EXPERTS: usize = 256;
const EDGE0_35B_TOP_K: usize = 8;
const EDGE0_35B_MAX_POS: usize = 262_144;
const EDGE0_35B_W6400_SLOTS: u64 = 321;

fn kv_cost(bytes_per_token: u64) -> impl Fn(usize) -> u64 {
    move |tokens| u64::try_from(tokens).map_or(u64::MAX, |t| t.saturating_mul(bytes_per_token))
}

fn build_test_moe_spec(
    hidden_size: usize,
    intermediate: usize,
    kda_head_dim: usize,
    kda_every_four: bool,
) -> ModelSpec {
    let layers = (0..TEST_MOE_LAYERS)
        .map(|idx| {
            let (attn, cfg) = if kda_every_four && idx % 4 != 3 {
                (AttentionKind::Kda, CfgIdx::new(1))
            } else {
                (AttentionKind::Gqa, CfgIdx::new(0))
            };
            LayerPlan::new(LayerIdx::new(idx), attn, cfg, MlpKind::Moe, CfgIdx::new(0))
        })
        .collect();
    ModelSpec {
        arch: ArchId::QWEN36_35B,
        dims: Dims {
            vocab_size: 16_384,
            hidden_size,
            num_hidden_layers: TEST_MOE_LAYERS,
            max_position_embeddings: TEST_TRAINED_CTX,
            tie_word_embeddings: true,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![
            AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(16),
                kv_heads: HeadCount::new(2),
                head_dim: 256,
                qkv_bias: false,
                qk_norm: None,
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            }),
            AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(16),
                head_dim: kda_head_dim,
                conv_kernel_size: 4,
                conv_dim: 16 * kda_head_dim,
            }),
        ],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(64),
            top_k: ExpertCount::new(8),
            intermediate,
            shared: None,
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers,
        rope: RopeSpec {
            theta: 1_000_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 0.25,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::QWEN36_35B),
    }
}

fn build_edge0_8b_spec() -> ModelSpec {
    let layers = (0..EDGE0_8B_LAYERS)
        .map(|idx| {
            let (attn, attn_cfg) = if idx % 4 == 3 {
                (AttentionKind::Mla, CfgIdx::new(1))
            } else {
                (AttentionKind::Kda, CfgIdx::new(0))
            };
            let (mlp, mlp_cfg) = if idx == 0 {
                (MlpKind::Dense, CfgIdx::new(0))
            } else {
                (MlpKind::Moe, CfgIdx::new(1))
            };
            LayerPlan::new(LayerIdx::new(idx), attn, attn_cfg, mlp, mlp_cfg)
        })
        .collect();
    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: EDGE0_8B_VOCAB,
            hidden_size: EDGE0_8B_HIDDEN,
            num_hidden_layers: EDGE0_8B_LAYERS,
            max_position_embeddings: EDGE0_8B_MAX_POS,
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
        ],
        mlp_cfgs: vec![
            MlpSpec::Dense(DenseMlpSpec {
                intermediate: EDGE0_8B_DENSE_INTER,
                act: ActKind::Swiglu,
            }),
            MlpSpec::Moe(MoeSpec {
                n_routed: ExpertCount::new(EDGE0_8B_EXPERTS),
                top_k: ExpertCount::new(EDGE0_8B_TOP_K),
                intermediate: EDGE0_8B_MOE_INTER,
                shared: Some(SharedExpertSpec {
                    intermediate: EDGE0_8B_MOE_INTER,
                    gated: true,
                }),
                routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
                layout: ExpertLayout::Stacked,
                act: ActKind::Swiglu,
            }),
        ],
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

fn build_edge0_35b_spec() -> ModelSpec {
    let layers = (0..EDGE0_35B_LAYERS)
        .map(|idx| {
            let (attn, attn_cfg) = if idx % 4 == 3 {
                (AttentionKind::Gqa, CfgIdx::new(0))
            } else {
                (AttentionKind::Kda, CfgIdx::new(1))
            };
            LayerPlan::new(
                LayerIdx::new(idx),
                attn,
                attn_cfg,
                MlpKind::Moe,
                CfgIdx::new(0),
            )
        })
        .collect();
    ModelSpec {
        arch: ArchId::QWEN36_35B,
        dims: Dims {
            vocab_size: EDGE0_35B_VOCAB,
            hidden_size: EDGE0_35B_HIDDEN,
            num_hidden_layers: EDGE0_35B_LAYERS,
            max_position_embeddings: EDGE0_35B_MAX_POS,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![
            AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(16),
                kv_heads: HeadCount::new(2),
                head_dim: 256,
                qkv_bias: false,
                qk_norm: None,
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: true,
                rope_mode: GqaRopeMode::Rotary,
            }),
            AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(32),
                head_dim: 128,
                conv_kernel_size: 4,
                conv_dim: 4096,
            }),
        ],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(EDGE0_35B_EXPERTS),
            top_k: ExpertCount::new(EDGE0_35B_TOP_K),
            intermediate: EDGE0_35B_MOE_INTER,
            shared: Some(SharedExpertSpec {
                intermediate: EDGE0_35B_MOE_INTER,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers,
        rope: RopeSpec {
            theta: 10_000_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 0.25,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::QWEN36_35B),
    }
}

fn unified_profile(budget_bytes: u64) -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 8 * GIB,
            available_budget_bytes: budget_bytes,
            device_local_budget_bytes: budget_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        limits: DeviceLimits {
            max_storage_buffer_range: GIB,
            ..DeviceLimits::default()
        },
        ..DeviceProfile::default()
    }
}

fn w6400_discrete_profile(with_gtt_spillover: bool) -> DeviceProfile {
    let device_pool = if with_gtt_spillover {
        W6400_DISCRETE_VRAM_BYTES.saturating_add(WORKSTATION_GTT_SPILLOVER_BYTES)
    } else {
        W6400_DISCRETE_VRAM_BYTES
    };
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: WORKSTATION_HOST_RAM_BYTES,
            available_budget_bytes: if with_gtt_spillover {
                device_pool
            } else {
                190 * GIB
            },
            device_local_budget_bytes: device_pool,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        limits: DeviceLimits {
            max_storage_buffer_range: RADV_MAX_STORAGE_BUFFER_RANGE,
            max_buffer_size: RADV_MAX_STORAGE_BUFFER_RANGE,
            ..DeviceLimits::default()
        },
        ..DeviceProfile::default()
    }
}

fn discrete_4gib_profile(vram_bytes: u64) -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: DISCRETE_4GIB_HOST_RAM,
            available_budget_bytes: DISCRETE_4GIB_HOST_RAM - 4 * GIB,
            device_local_budget_bytes: vram_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        limits: DeviceLimits {
            max_storage_buffer_range: 2 * GIB,
            ..DeviceLimits::default()
        },
        ..DeviceProfile::default()
    }
}

#[test]
fn tight_budgets_protect_the_largest_context_whose_kv_is_cheap_for_this_model() {
    let tight = 2_048 * MIB;
    assert_eq!(
        healthy_context_floor(tight, kv_cost(7 * KIB)),
        8192,
        "a mostly linear-attention model keeps an 8K window for 56 MiB of KV"
    );
    assert_eq!(
        healthy_context_floor(tight, kv_cost(32 * KIB)),
        8192,
        "KV of exactly one eighth of the budget still counts as cheap"
    );
    assert_eq!(healthy_context_floor(tight, kv_cost(32 * KIB + 1)), 4096);
    assert_eq!(
        healthy_context_floor(tight, kv_cost(100 * KIB)),
        TIGHT_BUDGET_MIN_CONTEXT_FLOOR,
        "KV-heavy models keep their expert slots instead"
    );
}

#[test]
fn roomy_budgets_always_protect_the_8k_window() {
    assert_eq!(
        healthy_context_floor(TIGHT_FIT_BUDGET_BYTES, kv_cost(100 * KIB)),
        ROOMY_BUDGET_CONTEXT_FLOOR
    );
    assert_eq!(
        healthy_context_floor(64 * 1024 * MIB, kv_cost(1)),
        ROOMY_BUDGET_CONTEXT_FLOOR
    );
}

#[test]
fn floor_clamped_moe_steps_prefill_chunk_before_crushing_context() {
    let model = build_test_moe_spec(1024, 1408, 128, true);
    let probe_profile = unified_profile(1_600 * MIB);
    let floor = compute_feasibility_floor(
        &model,
        &SessionShape::default(),
        derive_io_threads(&probe_profile),
    );
    let target = FitTarget::for_model(&model);
    let planned_at = |ctx: usize, chunk: usize| {
        target
            .resident_weight_bytes
            .saturating_add(floor.min_slots_bytes)
            .saturating_add(compute_model_kv_bytes(&model, ctx, KvPrecision::Bf16, 1, 0))
            .saturating_add(compute_io_and_prefill_staging_bytes(
                &model,
                floor.io_staging_bytes,
                floor.activation_arena_bytes,
                chunk,
            ))
    };

    let budget_8k_chunk64 = planned_at(ROOMY_BUDGET_CONTEXT_FLOOR, PREFILL_CHUNK_CLASS_S_MAX);
    assert!(budget_8k_chunk64 < TIGHT_FIT_BUDGET_BYTES);
    assert!(
        UnitFraction::DEFAULT.scale_bytes(budget_8k_chunk64) < floor.min_slots_bytes,
        "fixture must start with start_expert clamped at min_slots_bytes"
    );

    let plan_8k = FitPlan::solve(&unified_profile(budget_8k_chunk64), &model, &target);
    assert!(matches!(plan_8k.status, FitStatus::FitsReduced { .. }));
    assert_eq!(plan_8k.expert_cache_bytes, floor.min_slots_bytes);
    assert_eq!(plan_8k.prefill_chunk, PREFILL_CHUNK_CLASS_S_MAX);
    assert_eq!(plan_8k.context_len, ROOMY_BUDGET_CONTEXT_FLOOR);

    let budget_1k_chunk64 = planned_at(1024, PREFILL_CHUNK_CLASS_S_MAX);
    let plan_1k = FitPlan::solve(&unified_profile(budget_1k_chunk64), &model, &target);
    assert_eq!(plan_1k.prefill_chunk, PREFILL_CHUNK_CLASS_S_MAX);
    assert_eq!(plan_1k.context_len, 1024);

    let budget_floor = planned_at(FIT_MIN_CONTEXT_LEN, PREFILL_CHUNK_CLASS_S_MIN);
    let plan_min = FitPlan::solve(&unified_profile(budget_floor), &model, &target);
    assert_eq!(plan_min.context_len, FIT_MIN_CONTEXT_LEN);
    assert_eq!(plan_min.prefill_chunk, PREFILL_CHUNK_CLASS_S_MIN);
}

#[test]
fn hybrid_kda_context_floor_excludes_fixed_recurrent_state() {
    let model = build_test_moe_spec(1024, 512, 256, true);
    let budget = 2_200 * MIB;
    let kv_per_tok = match u64::try_from(model.kv_cache_bytes_per_token(KvPrecision::Bf16)).as_ref()
    {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let recurrent_bytes = match u64::try_from(model.recurrent_state_bytes()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let attn_kv_8k = (ROOMY_BUDGET_CONTEXT_FLOOR as u64).saturating_mul(kv_per_tok);
    assert!(attn_kv_8k <= (budget >> 3));
    assert!(attn_kv_8k.saturating_add(recurrent_bytes) > (budget >> 3));

    assert_eq!(
        context_floor_reserve_bytes(&model, budget, KvPrecision::Bf16),
        attn_kv_8k
    );

    let target = FitTarget {
        resident_weight_bytes: HOST_STREAMED_TRUNK_WORKING_SET_BYTES,
        ..FitTarget::for_model(&model)
    };
    let plan = FitPlan::solve(&unified_profile(budget), &model, &target);
    assert_eq!(plan.context_len, ROOMY_BUDGET_CONTEXT_FLOOR);
}

#[test]
fn moe_context_step_down_preserves_1024_chunk_when_it_fits() {
    let model = build_test_moe_spec(2048, 1024, 512, true);
    let probe_profile = unified_profile(4 * 1024 * MIB);
    let floor = compute_feasibility_floor(
        &model,
        &SessionShape::default(),
        derive_io_threads(&probe_profile),
    );
    let mut target = FitTarget::for_model(&model);
    target.target_context_len = 131_072;
    target.target_prefill_chunk = 2048;
    let preallocated_pool = 2_200 * MIB;
    target.allocated_expert_cache_bytes = Some(preallocated_pool);
    let planned_at = |ctx: usize, chunk: usize| {
        target
            .resident_weight_bytes
            .saturating_add(preallocated_pool)
            .saturating_add(compute_model_kv_bytes(&model, ctx, KvPrecision::Bf16, 1, 0))
            .saturating_add(compute_io_and_prefill_staging_bytes(
                &model,
                floor.io_staging_bytes,
                floor.activation_arena_bytes,
                chunk,
            ))
    };
    // Budget fits 64K + chunk=1024, but not 64K + chunk=2048 or 128K + chunk=512.
    let budget = planned_at(65_536, 1024) + 4 * MIB;
    assert!(budget < planned_at(65_536, 2048));
    assert!(budget < planned_at(131_072, 512));
    let plan = FitPlan::solve(&unified_profile(budget), &model, &target);
    assert_eq!(plan.context_len, 65_536);
    assert_eq!(plan.prefill_chunk, 1024);
}

#[test]
fn discrete_4gib_w6400_profile_bounds_streaming_chunk_and_scratch_headroom_for_edge0_8b_and_35b() {
    const { assert!(W6400_DISCRETE_VRAM_BYTES <= DISCRETE_LOW_VRAM_BUDGET_BYTES) };
    let tight_w6400 = w6400_discrete_profile(false);
    let gtt_w6400 = w6400_discrete_profile(true);

    let edge0_8b = build_edge0_8b_spec();
    let edge0_35b = build_edge0_35b_spec();
    let floor_8b = compute_feasibility_floor(
        &edge0_8b,
        &SessionShape::default(),
        derive_io_threads(&tight_w6400),
    );
    let floor_35b = compute_feasibility_floor(
        &edge0_35b,
        &SessionShape::default(),
        derive_io_threads(&tight_w6400),
    );

    // 1. Tight 3.98 GiB discrete VRAM ceiling (without GTT spillover), unallocated FitTarget:
    //    - edge0-8b steps streaming prefill chunk 2048 -> 1024, preserves >= 8K context, and
    //      retains >= 128 MiB runtime scratch headroom above total_planned_bytes.
    let plan_8b_tight = FitPlan::solve(&tight_w6400, &edge0_8b, &FitTarget::for_model(&edge0_8b));
    assert_eq!(plan_8b_tight.available_bytes, W6400_DISCRETE_VRAM_BYTES);
    assert!(matches!(
        plan_8b_tight.status,
        FitStatus::FitsReduced { .. }
    ));
    assert_eq!(plan_8b_tight.prefill_chunk, PREFILL_CHUNK_MEDIUM_VRAM);
    assert!(plan_8b_tight.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
    assert!(plan_8b_tight.expert_cache_bytes >= floor_8b.min_slots_bytes);
    assert!(
        plan_8b_tight
            .available_bytes
            .saturating_sub(plan_8b_tight.total_planned_bytes)
            >= RUNTIME_SCRATCH_HEADROOM_BYTES,
        "edge0-8b tight 4 GiB discrete plan must retain >= 128 MiB scratch headroom: {plan_8b_tight:?}"
    );

    //    - edge0-35b preserves >= 8K context and >= 512 chunk without starving SlotPool below
    //      min_slots_bytes, and retains >= 128 MiB runtime scratch headroom so GpuPrefillScratch
    //      never OOMs dedicated VRAM.
    let plan_35b_tight =
        FitPlan::solve(&tight_w6400, &edge0_35b, &FitTarget::for_model(&edge0_35b));
    assert_eq!(plan_35b_tight.available_bytes, W6400_DISCRETE_VRAM_BYTES);
    assert!(matches!(
        plan_35b_tight.status,
        FitStatus::FitsReduced { .. }
    ));
    assert!(plan_35b_tight.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
    assert!(
        plan_35b_tight.prefill_chunk >= PREFILL_CHUNK_LOW_VRAM
            && plan_35b_tight.prefill_chunk <= PREFILL_CHUNK_MEDIUM_VRAM
    );
    assert!(plan_35b_tight.expert_cache_bytes >= floor_35b.min_slots_bytes);
    assert!(
        plan_35b_tight
            .available_bytes
            .saturating_sub(plan_35b_tight.total_planned_bytes)
            >= RUNTIME_SCRATCH_HEADROOM_BYTES,
        "edge0-35b tight 4 GiB discrete plan must retain >= 128 MiB scratch headroom: {plan_35b_tight:?}"
    );

    // 2. Tight 3.98 GiB discrete VRAM with post-trunk allocated SlotPool sizes (644 slots on
    //    edge0-8b, 321 slots on edge0-35b): both preserve the 1024-token streaming prefill chunk
    //    and healthy >= 8K context without re-planning or starving the allocated SlotPool.
    let pool_8b_bytes = EDGE0_8B_W6400_SLOTS
        * u64::try_from(edge0_8b.expert_bundle_bytes()).expect("8b bundle fits u64");
    let target_8b_post_pool = FitTarget {
        allocated_expert_cache_bytes: Some(pool_8b_bytes),
        ..FitTarget::for_model(&edge0_8b)
    };
    let plan_8b_post_pool = FitPlan::solve(&tight_w6400, &edge0_8b, &target_8b_post_pool);
    assert!(matches!(
        plan_8b_post_pool.status,
        FitStatus::FitsReduced { .. }
    ));
    assert_eq!(plan_8b_post_pool.expert_cache_bytes, pool_8b_bytes);
    assert_eq!(plan_8b_post_pool.prefill_chunk, PREFILL_CHUNK_MEDIUM_VRAM);
    assert!(plan_8b_post_pool.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
    assert!(plan_8b_post_pool.total_planned_bytes <= plan_8b_post_pool.available_bytes);

    let pool_35b_bytes = EDGE0_35B_W6400_SLOTS
        * u64::try_from(edge0_35b.expert_bundle_bytes()).expect("35b bundle fits u64");
    let target_35b_post_pool = FitTarget {
        allocated_expert_cache_bytes: Some(pool_35b_bytes),
        ..FitTarget::for_model(&edge0_35b)
    };
    let plan_35b_post_pool = FitPlan::solve(&tight_w6400, &edge0_35b, &target_35b_post_pool);
    assert!(matches!(
        plan_35b_post_pool.status,
        FitStatus::FitsReduced { .. }
    ));
    assert_eq!(plan_35b_post_pool.expert_cache_bytes, pool_35b_bytes);
    assert_eq!(plan_35b_post_pool.prefill_chunk, PREFILL_CHUNK_MEDIUM_VRAM);
    assert!(plan_35b_post_pool.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
    assert!(plan_35b_post_pool.total_planned_bytes <= plan_35b_post_pool.available_bytes);

    // 3. With Linux RADV GTT spillover (3.98 GiB VRAM + 125 GiB GTT), FitPlan preserves the full
    //    2048-token chunk (which flm-runtime's MAX_STREAMING_PREFILL_CHUNK_TOKENS clamps to 1024
    //    for persistent streaming MoE sessions).
    let plan_8b_gtt = FitPlan::solve(&gtt_w6400, &edge0_8b, &target_8b_post_pool);
    let plan_35b_gtt = FitPlan::solve(&gtt_w6400, &edge0_35b, &target_35b_post_pool);
    assert_eq!(plan_8b_gtt.prefill_chunk, DEFAULT_PREFILL_CHUNK);
    assert_eq!(plan_35b_gtt.prefill_chunk, DEFAULT_PREFILL_CHUNK);
    assert!(plan_8b_gtt.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
    assert!(plan_35b_gtt.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
}

#[test]
fn discrete_4gib_vram_moe_step_down_never_starves_slot_pool() {
    let model = build_test_moe_spec(1536, 768, 128, true);
    let profile = discrete_4gib_profile(DISCRETE_LOW_VRAM_BUDGET_BYTES);
    let floor = compute_feasibility_floor(
        &model,
        &SessionShape::default(),
        derive_io_threads(&profile),
    );

    // 1. Auto-sized SlotPool on 4 GiB discrete VRAM (e.g. Radeon PRO W6400):
    // steps prefill chunk down before trimming soft expert slots, leaves >= 128 MiB
    // runtime prefill scratch headroom, protects 8K context, and never starves SlotPool.
    let mut auto_target = FitTarget::for_model(&model);
    auto_target.target_context_len = 131_072;
    auto_target.target_prefill_chunk = 2048;
    auto_target.safety_margin_bytes = DISCRETE_4GIB_SAFETY_MARGIN;
    let auto_plan = FitPlan::solve(&profile, &model, &auto_target);
    assert!(
        matches!(auto_plan.status, FitStatus::FitsReduced { .. }),
        "unexpected fit status on 4 GiB discrete VRAM: {:?}",
        auto_plan.status
    );
    assert_eq!(
        auto_plan.available_bytes,
        DISCRETE_LOW_VRAM_BUDGET_BYTES - DISCRETE_4GIB_SAFETY_MARGIN
    );
    assert!(auto_plan.prefill_chunk <= PREFILL_CHUNK_MEDIUM_VRAM);
    assert!(auto_plan.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
    assert!(
        auto_plan.expert_cache_bytes >= floor.min_slots_bytes,
        "prefill scratch must never starve SlotPool below min_slots_bytes ({} < {})",
        auto_plan.expert_cache_bytes,
        floor.min_slots_bytes
    );
    assert!(
        auto_plan
            .total_planned_bytes
            .saturating_add(RUNTIME_SCRATCH_HEADROOM_BYTES)
            <= auto_plan.available_bytes,
        "4 GiB discrete VRAM trim must retain runtime scratch headroom: planned={}, avail={}",
        auto_plan.total_planned_bytes,
        auto_plan.available_bytes
    );

    // 2. Pre-allocated SlotPool with room for 2048 still caps streaming MoE chunk at 1024 on 4 GiB VRAM.
    let mut roomy_pool_target = auto_target.clone();
    roomy_pool_target.target_context_len = ROOMY_BUDGET_CONTEXT_FLOOR;
    roomy_pool_target.allocated_expert_cache_bytes = Some(1_200 * MIB);
    let roomy_plan = FitPlan::solve(&profile, &model, &roomy_pool_target);
    assert_eq!(roomy_plan.prefill_chunk, PREFILL_CHUNK_MEDIUM_VRAM);
    assert_eq!(roomy_plan.expert_cache_bytes, 1_200 * MIB);
    assert!(roomy_plan.total_planned_bytes <= roomy_plan.available_bytes);

    // 3. Tight pre-allocated SlotPool where 512-token prefill scratch would overflow 4 GiB VRAM
    // steps prefill chunk down to 256/64 while keeping 100% of SlotPool and 8K context intact.
    let non_pool_at = |chunk: usize| {
        auto_target
            .resident_weight_bytes
            .saturating_add(compute_model_kv_bytes(
                &model,
                ROOMY_BUDGET_CONTEXT_FLOOR,
                KvPrecision::Bf16,
                1,
                0,
            ))
            .saturating_add(compute_io_and_prefill_staging_bytes(
                &model,
                floor.io_staging_bytes,
                floor.activation_arena_bytes,
                chunk,
            ))
    };
    let avail = DISCRETE_LOW_VRAM_BUDGET_BYTES - DISCRETE_4GIB_SAFETY_MARGIN;
    let tight_pool = avail.saturating_sub(non_pool_at(PREFILL_CHUNK_CLASS_S_MAX) + 2 * MIB);
    assert!(tight_pool.saturating_add(non_pool_at(PREFILL_CHUNK_LOW_VRAM)) > avail);
    let mut tight_pool_target = auto_target;
    tight_pool_target.allocated_expert_cache_bytes = Some(tight_pool);
    let tight_plan = FitPlan::solve(&profile, &model, &tight_pool_target);
    assert!(matches!(tight_plan.status, FitStatus::FitsReduced { .. }));
    assert_eq!(tight_plan.expert_cache_bytes, tight_pool);
    assert_eq!(tight_plan.context_len, ROOMY_BUDGET_CONTEXT_FLOOR);
    assert_eq!(tight_plan.prefill_chunk, PREFILL_CHUNK_CLASS_S_MAX);
    assert!(tight_plan.total_planned_bytes <= tight_plan.available_bytes);
}

#[test]
fn iphone_duo_12gib_jetsam_fit_plan_edge0_8b_and_35b() {
    use crate::memory_budget::ios_system_safe_available_bytes;

    const IPHONE_16_PRO_RAM: u64 = 8 * GIB;
    const IPHONE_DUO_RAM: u64 = 12 * GIB;
    const BASELINE_APP_FOOTPRINT: u64 = 400 * MIB;
    const INCREASED_LIMIT_JETSAM_8G: u64 = 5 * GIB;
    const INCREASED_LIMIT_JETSAM_12G: u64 = 8 * GIB;

    let avail_8g = ios_system_safe_available_bytes(
        INCREASED_LIMIT_JETSAM_8G,
        IPHONE_16_PRO_RAM,
        BASELINE_APP_FOOTPRINT,
    );
    let avail_12g = ios_system_safe_available_bytes(
        INCREASED_LIMIT_JETSAM_12G,
        IPHONE_DUO_RAM,
        BASELINE_APP_FOOTPRINT,
    );
    assert_eq!(avail_8g, (4_608 - 400) * MIB);
    assert_eq!(avail_12g, (6_912 - 400) * MIB);

    let ios_profile = |total_ram: u64, avail: u64| DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: total_ram,
            available_budget_bytes: avail,
            device_local_budget_bytes: avail,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        limits: DeviceLimits {
            max_storage_buffer_range: GIB,
            ..DeviceLimits::default()
        },
        ..DeviceProfile::default()
    };

    let profile_8g = ios_profile(IPHONE_16_PRO_RAM, avail_8g);
    let profile_12g = ios_profile(IPHONE_DUO_RAM, avail_12g);

    // 1. On 12 GiB iPhone Duo, edge0-8b achieves full expert residency (all 2,944 routed experts)
    //    within the safe 9/16 system-footprint budget, whereas 8 GiB iPhone 16 Pro streams a subset.
    let edge0_8b = build_edge0_8b_spec();
    let target_8b = FitTarget::for_model(&edge0_8b);
    let plan_8b_8g = FitPlan::solve(&profile_8g, &edge0_8b, &target_8b);
    let plan_8b_12g = FitPlan::solve(&profile_12g, &edge0_8b, &target_8b);

    assert!(matches!(
        plan_8b_8g.status,
        FitStatus::Fits | FitStatus::FitsReduced { .. }
    ));
    assert!(matches!(
        plan_8b_12g.status,
        FitStatus::Fits | FitStatus::FitsReduced { .. }
    ));
    assert!(plan_8b_12g.total_planned_bytes <= plan_8b_12g.available_bytes);
    assert!(plan_8b_12g.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
    assert!(plan_8b_12g.prefill_chunk >= PREFILL_CHUNK_MEDIUM_VRAM);

    let full_8b_experts_bytes = u64::try_from(edge0_8b.total_routed_experts())
        .expect("8b routed count fits u64")
        * u64::try_from(edge0_8b.expert_bundle_bytes()).expect("8b bundle fits u64");
    assert_eq!(
        plan_8b_12g.expert_cache_bytes, full_8b_experts_bytes,
        "12 GiB iPhone Duo must hold all 2,944 edge0-8b experts resident without thrashing"
    );
    assert!(
        plan_8b_12g.expert_cache_bytes > plan_8b_8g.expert_cache_bytes,
        "12 GiB iPhone Duo must allocate strictly more expert cache than 8 GiB iPhone 16 Pro ({} vs {})",
        plan_8b_12g.expert_cache_bytes,
        plan_8b_8g.expert_cache_bytes
    );

    // 2. edge0-35b also benefits with significantly larger streaming SlotPool headroom on 12 GiB Duo.
    let edge0_35b = build_edge0_35b_spec();
    let target_35b = FitTarget::for_model(&edge0_35b);
    let plan_35b_8g = FitPlan::solve(&profile_8g, &edge0_35b, &target_35b);
    let plan_35b_12g = FitPlan::solve(&profile_12g, &edge0_35b, &target_35b);

    assert!(matches!(
        plan_35b_12g.status,
        FitStatus::Fits | FitStatus::FitsReduced { .. }
    ));
    assert!(plan_35b_12g.total_planned_bytes <= plan_35b_12g.available_bytes);
    assert!(plan_35b_12g.context_len >= ROOMY_BUDGET_CONTEXT_FLOOR);
    assert!(
        plan_35b_12g.expert_cache_bytes > plan_35b_8g.expert_cache_bytes,
        "12 GiB iPhone Duo must unlock larger edge0-35b SlotPool than 8 GiB iPhone 16 Pro ({} vs {})",
        plan_35b_12g.expert_cache_bytes,
        plan_35b_8g.expert_cache_bytes
    );
}

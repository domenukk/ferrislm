// verification-level: V5
//! Comprehensive unit and table-driven tests for execution policy planning (`docs/design/target_model.md` §2.11).

use flm_common::{
    ArchId, ArchQuirks, AttentionKind, AttentionSpec, ComputeProfile,
    DEFAULT_ACTIVATION_ARENA_BYTES, DEFAULT_IO_THREADS, DEFAULT_TOKENS_PER_PAGE, DenseMlpSpec,
    DeviceLimits, DeviceProfile, Dims, Error, ExecutionPolicy, ExpertCount, ExpertLayout, GIB,
    GqaSpec, HeadCount, KdaSpec, KvPrecision, LayerIdx, LayerPlan, MIB, MIN_SLOTS,
    MLA_CROSSOVER_QUERY_COUNT, MemoryConfig, MemoryPressure, MemoryProfile, MlaForm, MlaSpec,
    MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy,
    RopeScaling, RopeSpec, RopeStyle, RoutingSpec, Scheduling, SessionShape, SharedExpertSpec,
    SigmoidGroupTopKSpec, SlotCapacity, SpeculationPolicy, StorageProfile, StreamOptions,
    ThermalProfile, ThermalState, UNIFIED_SLOT_HEADROOM_NUMERATOR, WeightScheme,
    compute_feasibility_floor, plan_with_config,
};

const STANDARD_TEST_BUDGET_BYTES: u64 = 4 * GIB;
const DENSE_TEST_BUDGET_BYTES: u64 = 8 * GIB;
const IMPOSSIBLY_SMALL_BUDGET_BYTES: u64 = 100 * MIB;
const TOTAL_FLOOR_MAX_PHONE_BUDGET_BYTES: u64 = 1100 * MIB;

const NON_EXPERT_RESIDENT_LOWER_BOUND_BYTES: u64 = 450 * MIB;
const NON_EXPERT_RESIDENT_UPPER_BOUND_BYTES: u64 = 550 * MIB;
const RECURRENT_STATE_LOWER_BOUND_BYTES: u64 = 18 * MIB;
const RECURRENT_STATE_UPPER_BOUND_BYTES: u64 = 25 * MIB;

const SAMPLE_SPARSE_NUM_LAYERS: usize = 24;
const SAMPLE_SPARSE_HIDDEN_SIZE: usize = 1536;
const SAMPLE_SPARSE_VOCAB_SIZE: usize = 156_928;
const SAMPLE_SPARSE_HEADS: usize = 16;
const SAMPLE_SPARSE_HEAD_DIM: usize = 128;
const SAMPLE_SPARSE_CONV_KERNEL: usize = 4;
const SAMPLE_SPARSE_CONV_DIM: usize = 2048;
const SAMPLE_SPARSE_Q_LORA_RANK: usize = 256;
const SAMPLE_SPARSE_KV_LORA_RANK: usize = 512;
const SAMPLE_SPARSE_QK_NOPE_HEAD_DIM: usize = 128;
const SAMPLE_SPARSE_QK_ROPE_HEAD_DIM: usize = 64;
const SAMPLE_SPARSE_V_HEAD_DIM: usize = 128;
const SAMPLE_SPARSE_DENSE_INTERMEDIATE: usize = 4608;
const SAMPLE_SPARSE_ROUTED_EXPERTS: usize = 128;
const SAMPLE_SPARSE_TOP_K: usize = 8;
const SAMPLE_SPARSE_SHARED_INTERMEDIATE: usize = 512;
const SAMPLE_SPARSE_MOE_INTERMEDIATE: usize = 512;
const SAMPLE_SPARSE_ROUTING_GROUPS: usize = 8;
const SAMPLE_SPARSE_TOPK_GROUP: usize = 4;
const SAMPLE_SPARSE_ROUTING_SCALING: f32 = 2.5;
const SAMPLE_SPARSE_ROPE_THETA: f64 = 6_000_000.0;
const SAMPLE_SPARSE_QUANT_GROUP: usize = 64;
const SAMPLE_SPARSE_NORM_EPS: f64 = 1e-6;

const SAMPLE_DENSE_NUM_LAYERS: usize = 32;
const SAMPLE_DENSE_HIDDEN_SIZE: usize = 4096;
const SAMPLE_DENSE_VOCAB_SIZE: usize = 32000;
const SAMPLE_DENSE_Q_HEADS: usize = 32;
const SAMPLE_DENSE_KV_HEADS: usize = 8;
const SAMPLE_DENSE_HEAD_DIM: usize = 128;
const SAMPLE_DENSE_INTERMEDIATE: usize = 11008;
const SAMPLE_DENSE_ROPE_THETA: f64 = 10000.0;
const SAMPLE_DENSE_NORM_EPS: f64 = 1e-5;

const TEST_QUERY_COUNT_DECODE: usize = 1;
const TEST_QUERY_COUNT_SPEC_VERIFY: usize = 8;
const TEST_QUERY_COUNT_LARGE_PREFILL: usize = 2048;
const TEST_CONTEXT_TOKENS: usize = 4096;
const TEST_SINGLE_SESSION_COUNT: usize = 1;
const TEST_MULTI_SESSION_COUNT: usize = 4;

const F32_SIZE_BYTES: usize = 4;
const BF16_SIZE_BYTES: usize = 2;
const FP8_SIZE_BYTES: usize = 1;

fn sample_sparse_spec() -> ModelSpec {
    let mut layers = Vec::with_capacity(SAMPLE_SPARSE_NUM_LAYERS);
    for i in 0..SAMPLE_SPARSE_NUM_LAYERS {
        let attn_cfg = u16::from(i % 4 == 0);
        let mlp_cfg = u16::from(i != 0);
        layers.push(LayerPlan {
            layer_idx: LayerIdx::new(i),
            attention: if attn_cfg == 1 {
                AttentionKind::Mla
            } else {
                AttentionKind::Kda
            },
            attn_cfg: flm_common::CfgIdx::new(attn_cfg),
            mlp: if mlp_cfg == 0 {
                MlpKind::Dense
            } else {
                MlpKind::Moe
            },
            mlp_cfg: flm_common::CfgIdx::new(mlp_cfg),
        });
    }

    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            hidden_size: SAMPLE_SPARSE_HIDDEN_SIZE,
            vocab_size: SAMPLE_SPARSE_VOCAB_SIZE,
            num_hidden_layers: SAMPLE_SPARSE_NUM_LAYERS,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        layers,
        attn_cfgs: vec![
            AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(SAMPLE_SPARSE_HEADS),
                head_dim: SAMPLE_SPARSE_HEAD_DIM,
                conv_kernel_size: SAMPLE_SPARSE_CONV_KERNEL,
                conv_dim: SAMPLE_SPARSE_CONV_DIM,
            }),
            AttentionSpec::Mla(MlaSpec {
                q_lora_rank: SAMPLE_SPARSE_Q_LORA_RANK,
                kv_lora_rank: SAMPLE_SPARSE_KV_LORA_RANK,
                qk_nope_head_dim: SAMPLE_SPARSE_QK_NOPE_HEAD_DIM,
                qk_rope_head_dim: SAMPLE_SPARSE_QK_ROPE_HEAD_DIM,
                v_head_dim: SAMPLE_SPARSE_V_HEAD_DIM,
                num_heads: HeadCount::new(SAMPLE_SPARSE_HEADS),
            }),
        ],
        mlp_cfgs: vec![
            MlpSpec::Dense(DenseMlpSpec {
                intermediate: SAMPLE_SPARSE_DENSE_INTERMEDIATE,
                act: flm_common::ActKind::Silu,
            }),
            MlpSpec::Moe(MoeSpec {
                n_routed: ExpertCount::new(SAMPLE_SPARSE_ROUTED_EXPERTS),
                top_k: ExpertCount::new(SAMPLE_SPARSE_TOP_K),
                shared: Some(SharedExpertSpec {
                    intermediate: SAMPLE_SPARSE_SHARED_INTERMEDIATE,
                    gated: false,
                }),
                intermediate: SAMPLE_SPARSE_MOE_INTERMEDIATE,
                act: flm_common::ActKind::Swiglu,
                routing: RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
                    n_group: SAMPLE_SPARSE_ROUTING_GROUPS,
                    topk_group: SAMPLE_SPARSE_TOPK_GROUP,
                    expert_bias: true,
                    scaling: SAMPLE_SPARSE_ROUTING_SCALING,
                    norm_topk: true,
                })),
                layout: ExpertLayout::Stacked,
            }),
        ],
        rope: RopeSpec {
            theta: SAMPLE_SPARSE_ROPE_THETA,
            style: RopeStyle::Interleaved,
            partial_rotary_factor: 0.5,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: SAMPLE_SPARSE_NORM_EPS,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Affine4Bit {
            group_size: SAMPLE_SPARSE_QUANT_GROUP,
        },
        residency: ResidencyPolicy::StreamedExperts(StreamOptions::default()),
        quirks: ArchQuirks::default(),
    }
}

fn sample_dense_spec() -> ModelSpec {
    let mut layers = Vec::with_capacity(SAMPLE_DENSE_NUM_LAYERS);
    for i in 0..SAMPLE_DENSE_NUM_LAYERS {
        layers.push(LayerPlan {
            layer_idx: LayerIdx::new(i),
            attention: AttentionKind::Gqa,
            attn_cfg: flm_common::CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: flm_common::CfgIdx::new(0),
        });
    }

    ModelSpec {
        arch: ArchId::LLAMA,
        dims: Dims {
            hidden_size: SAMPLE_DENSE_HIDDEN_SIZE,
            vocab_size: SAMPLE_DENSE_VOCAB_SIZE,
            num_hidden_layers: SAMPLE_DENSE_NUM_LAYERS,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        layers,
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(SAMPLE_DENSE_Q_HEADS),
            kv_heads: HeadCount::new(SAMPLE_DENSE_KV_HEADS),
            head_dim: SAMPLE_DENSE_HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            attn_output_gate: false,
            sliding_window: None,
            logit_softcap: None,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: SAMPLE_DENSE_INTERMEDIATE,
            act: flm_common::ActKind::Silu,
        })],
        rope: RopeSpec {
            theta: SAMPLE_DENSE_ROPE_THETA,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: SAMPLE_DENSE_NORM_EPS,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Affine4Bit {
            group_size: SAMPLE_SPARSE_QUANT_GROUP,
        },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::default(),
    }
}

fn create_device_profile(available_budget_bytes: u64) -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: available_budget_bytes.saturating_mul(2),
            available_budget_bytes,
            device_local_budget_bytes: 0,
            pressure: MemoryPressure::Normal,
            architecture: flm_common::MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    }
}

fn budget_for_expert_fraction(spec: &ModelSpec, shape: &SessionShape, num: u64, den: u64) -> u64 {
    assert_ne!(den, 0, "fraction denominator must be non-zero");
    let floor = compute_feasibility_floor(spec, shape, DEFAULT_IO_THREADS);
    let all_experts_bytes =
        (spec.total_routed_experts() as u64).saturating_mul(spec.expert_bundle_bytes() as u64);
    floor
        .total_floor_bytes
        .saturating_add(all_experts_bytes.saturating_mul(num).div_euclid(den.max(1)))
}

#[cfg(test)]
fn plan(profile: &DeviceProfile, spec: &ModelSpec, shape: &SessionShape) -> ExecutionPolicy {
    plan_with_config(profile, spec, shape, &MemoryConfig::default())
        .expect("plan_with_config must succeed in test")
}

#[test]
fn test_unified_memory_dynamic_slot_sizing() {
    let spec = sample_sparse_spec();
    let shape = SessionShape::default();

    // Unified Memory device with 50% expert headroom budget:
    // Should allocate UNIFIED_SLOT_HEADROOM_NUMERATOR / UNIFIED_SLOT_HEADROOM_DENOMINATOR (75%)
    // of free headroom directly to zero-copy GPU SlotPool, leaving 25% for OS RssFile page cache.
    let half_expert_budget = budget_for_expert_fraction(&spec, &shape, 1, 2);
    let mut profile_unified_streamed = create_device_profile(half_expert_budget);
    profile_unified_streamed.memory.architecture = flm_common::MemoryArchitecture::Unified;
    let policy_streamed = plan(&profile_unified_streamed, &spec, &shape);
    assert!(matches!(
        policy_streamed.residency,
        ResidencyPolicy::StreamedExperts(_)
    ));

    let floor = compute_feasibility_floor(&spec, &shape, DEFAULT_IO_THREADS);
    let headroom = half_expert_budget.saturating_sub(floor.total_floor_bytes);
    let expected_unified_headroom = headroom.saturating_mul(UNIFIED_SLOT_HEADROOM_NUMERATOR)
        >> flm_common::UNIFIED_SLOT_HEADROOM_SHIFT;
    let expected_extra_slots = usize::try_from(
        expected_unified_headroom
            .checked_div(spec.expert_bundle_bytes() as u64)
            .expect("non-zero expert bundle bytes"),
    )
    .expect("extra slots fit in usize");
    let floor = compute_feasibility_floor(&spec, &shape, DEFAULT_IO_THREADS);
    assert_eq!(
        policy_streamed.slots.count(),
        floor
            .min_slots(spec.expert_bundle_bytes())
            .saturating_add(expected_extra_slots)
    );

    // Unified Memory device with full resident + chunked preload staging budget:
    // All experts preload into GPU memory (Class R).
    let full_resident_budget = budget_for_expert_fraction(&spec, &shape, 2, 1);
    let mut profile_unified_resident = create_device_profile(full_resident_budget);
    profile_unified_resident.memory.architecture = flm_common::MemoryArchitecture::Unified;
    let policy_resident = plan(&profile_unified_resident, &spec, &shape);
    assert_eq!(policy_resident.residency, ResidencyPolicy::Resident);
    assert_eq!(
        policy_resident.slots,
        SlotCapacity::AllResident(spec.total_routed_experts())
    );
}

#[test]
fn test_feasibility_floor_8b_model() {
    let spec = sample_sparse_spec();
    let shape = SessionShape::default();
    let floor = compute_feasibility_floor(&spec, &shape, DEFAULT_IO_THREADS);

    // Total routed experts across MoE layers:
    let expected_routed_experts = spec
        .num_moe_layers()
        .saturating_mul(SAMPLE_SPARSE_ROUTED_EXPERTS);
    assert_eq!(spec.total_routed_experts(), expected_routed_experts);

    // Non-expert resident weights should be within expected range
    assert!(floor.non_expert_resident_bytes > NON_EXPERT_RESIDENT_LOWER_BOUND_BYTES);
    assert!(floor.non_expert_resident_bytes < NON_EXPERT_RESIDENT_UPPER_BOUND_BYTES);

    // Min slots should match spec.min_slots * bundle_bytes
    let bundle_bytes = spec.expert_bundle_bytes() as u64;
    assert_eq!(
        spec.min_slots(),
        spec.active_experts_per_token().saturating_mul(2)
    );
    assert_eq!(
        floor.min_slots_bytes,
        (spec.min_slots() as u64).saturating_mul(bundle_bytes)
    );

    // Recurrent state for KDA layers within expected range
    assert!(floor.recurrent_state_bytes > RECURRENT_STATE_LOWER_BOUND_BYTES);
    assert!(floor.recurrent_state_bytes < RECURRENT_STATE_UPPER_BOUND_BYTES);

    // Activation arena is default per session
    assert_eq!(floor.activation_arena_bytes, DEFAULT_ACTIVATION_ARENA_BYTES);

    // I/O staging is DEFAULT_IO_THREADS * bundle_bytes
    assert_eq!(
        floor.io_staging_bytes,
        (DEFAULT_IO_THREADS as u64).saturating_mul(bundle_bytes)
    );

    // Total floor should be well within a constrained 20% expert streaming budget
    assert!(floor.total_floor_bytes < TOTAL_FLOOR_MAX_PHONE_BUDGET_BYTES);
    let constrained_budget = budget_for_expert_fraction(&spec, &shape, 1, 5);
    assert!(floor.validate_budget(constrained_budget).is_ok());

    // Fails on an impossibly small budget
    let err = floor
        .validate_budget(IMPOSSIBLY_SMALL_BUDGET_BYTES)
        .unwrap_err();
    match err {
        Error::FeasibilityFloorExceeded {
            required_bytes,
            available_bytes,
            shortfall_bytes,
        } => {
            assert_eq!(required_bytes, floor.total_floor_bytes);
            assert_eq!(available_bytes, IMPOSSIBLY_SMALL_BUDGET_BYTES);
            assert_eq!(
                shortfall_bytes,
                floor.total_floor_bytes - IMPOSSIBLY_SMALL_BUDGET_BYTES
            );
        }
        other => panic!("Expected FeasibilityFloorExceeded, got {other:?}"),
    }
}

#[test]
fn test_policy_tiers_table_driven() {
    let spec = sample_sparse_spec();
    let shape = SessionShape::default();

    // Constrained streaming budget (20% routed experts fit)
    let profile_constrained =
        create_device_profile(budget_for_expert_fraction(&spec, &shape, 1, 5));
    let policy_constrained = plan(&profile_constrained, &spec, &shape);
    assert_eq!(policy_constrained.attention, MlaForm::Absorbed);
    assert_eq!(policy_constrained.speculation, SpeculationPolicy::Off);
    assert_eq!(policy_constrained.scheduling, Scheduling::Exclusive);
    match policy_constrained.slots {
        SlotCapacity::Auto(s) => {
            assert!(s >= MIN_SLOTS);
            assert!(s <= spec.total_routed_experts());
        }
        other => panic!("Expected Auto slot capacity, got {other:?}"),
    }
    match policy_constrained.residency {
        ResidencyPolicy::StreamedExperts(opts) => {
            assert_eq!(opts.io_threads, DEFAULT_IO_THREADS);
            assert_eq!(opts.prefetch_depth, 1);
        }
        ResidencyPolicy::Resident => panic!("Expected StreamedExperts, got Resident"),
    }

    // Moderate streaming budget (50% routed experts fit)
    let profile_moderate = create_device_profile(budget_for_expert_fraction(&spec, &shape, 1, 2));
    let policy_moderate = plan(&profile_moderate, &spec, &shape);
    assert!(policy_moderate.slots.count() > policy_constrained.slots.count());
    assert!(policy_moderate.slots.count() < spec.total_routed_experts());

    // Ample discrete budget (120% routed experts fit)
    let profile_resident = create_device_profile(budget_for_expert_fraction(&spec, &shape, 6, 5));
    let policy_resident = plan(&profile_resident, &spec, &shape);
    assert_eq!(policy_resident.residency, ResidencyPolicy::Resident);
    assert_eq!(
        policy_resident.slots,
        SlotCapacity::AllResident(spec.total_routed_experts())
    );
}

#[test]
fn test_dense_model_policy_is_always_resident() {
    let spec = sample_dense_spec();
    let shape = SessionShape::default();
    let profile = create_device_profile(DENSE_TEST_BUDGET_BYTES);
    let policy = plan(&profile, &spec, &shape);

    assert_eq!(policy.residency, ResidencyPolicy::Resident);
    assert_eq!(policy.slots, SlotCapacity::AllResident(0));
    assert_eq!(policy.floor.min_slots(spec.expert_bundle_bytes()), 0);
}

#[test]
fn test_mla_form_selection_query_count_crossover() {
    let spec = sample_sparse_spec();
    let profile = create_device_profile(STANDARD_TEST_BUDGET_BYTES);

    // Decode: M = 1 -> Absorbed
    let shape_decode = SessionShape {
        expected_query_count: TEST_QUERY_COUNT_DECODE,
        ..Default::default()
    };
    assert_eq!(
        plan(&profile, &spec, &shape_decode).attention,
        MlaForm::Absorbed
    );

    // Speculative verify: M = 8 -> Absorbed
    let shape_spec = SessionShape {
        expected_query_count: TEST_QUERY_COUNT_SPEC_VERIFY,
        ..Default::default()
    };
    assert_eq!(
        plan(&profile, &spec, &shape_spec).attention,
        MlaForm::Absorbed
    );

    // Boundary: M = MLA_CROSSOVER_QUERY_COUNT -> Absorbed
    let shape_boundary = SessionShape {
        expected_query_count: MLA_CROSSOVER_QUERY_COUNT,
        ..Default::default()
    };
    assert_eq!(
        plan(&profile, &spec, &shape_boundary).attention,
        MlaForm::Absorbed
    );

    // Prefill: M = MLA_CROSSOVER_QUERY_COUNT + 1 -> Standard
    let shape_prefill_small = SessionShape {
        expected_query_count: MLA_CROSSOVER_QUERY_COUNT + 1,
        ..Default::default()
    };
    assert_eq!(
        plan(&profile, &spec, &shape_prefill_small).attention,
        MlaForm::Standard
    );

    // Large Prefill: M = 2048 -> Standard
    let shape_prefill = SessionShape {
        expected_query_count: TEST_QUERY_COUNT_LARGE_PREFILL,
        ..Default::default()
    };
    assert_eq!(
        plan(&profile, &spec, &shape_prefill).attention,
        MlaForm::Standard
    );
}

#[test]
fn test_memory_pressure_reductions() {
    let spec = sample_sparse_spec();
    let shape = SessionShape::default();

    // Normal pressure on a constrained streaming budget (20% routed experts)
    let mut profile = create_device_profile(budget_for_expert_fraction(&spec, &shape, 1, 5));
    profile.memory.pressure = MemoryPressure::Normal;
    let policy_norm = plan(&profile, &spec, &shape);

    // Moderate pressure -> slots halved
    profile.memory.pressure = MemoryPressure::Moderate;
    let policy_mod = plan(&profile, &spec, &shape);
    assert!(policy_mod.slots.count() <= policy_norm.slots.count());

    // Critical pressure -> slots clamped to minimum floor (MIN_SLOTS)
    profile.memory.pressure = MemoryPressure::Critical;
    let policy_crit = plan(&profile, &spec, &shape);
    assert_eq!(
        policy_crit.slots.count(),
        policy_crit.floor.min_slots(spec.expert_bundle_bytes())
    );
}

#[test]
fn test_thermal_throttling_adjustments() {
    let spec = sample_sparse_spec();
    let shape = SessionShape::default();

    // Constrained streaming mode (20% routed experts)
    let mut profile = create_device_profile(budget_for_expert_fraction(&spec, &shape, 1, 5));
    profile.thermal.state = ThermalState::Throttled;
    let policy_throttled = plan(&profile, &spec, &shape);
    match policy_throttled.residency {
        ResidencyPolicy::StreamedExperts(opts) => {
            assert_eq!(opts.io_threads, 2);
        }
        ResidencyPolicy::Resident => panic!("Expected StreamedExperts"),
    }

    profile.thermal.state = ThermalState::Critical;
    let policy_crit = plan(&profile, &spec, &shape);
    match policy_crit.residency {
        ResidencyPolicy::StreamedExperts(opts) => {
            assert_eq!(opts.io_threads, 1);
            assert_eq!(opts.prefetch_depth, 0);
        }
        ResidencyPolicy::Resident => panic!("Expected StreamedExperts"),
    }
}

#[test]
fn test_session_scheduling_and_page_budget() {
    let spec = sample_sparse_spec();
    let profile = create_device_profile(STANDARD_TEST_BUDGET_BYTES);

    // 1 session -> Exclusive
    let shape_single = SessionShape {
        max_context_tokens: TEST_CONTEXT_TOKENS,
        active_sessions: TEST_SINGLE_SESSION_COUNT,
        ..Default::default()
    };
    let policy_single = plan(&profile, &spec, &shape_single);
    assert_eq!(policy_single.scheduling, Scheduling::Exclusive);
    assert_eq!(
        policy_single.kv_pages.tokens_per_page(),
        DEFAULT_TOKENS_PER_PAGE
    );
    let expected_single_pages = TEST_CONTEXT_TOKENS.div_ceil(DEFAULT_TOKENS_PER_PAGE);
    assert_eq!(policy_single.kv_pages.max_pages(), expected_single_pages);

    // 4 sessions -> RoundRobin
    let shape_multi = SessionShape {
        max_context_tokens: TEST_CONTEXT_TOKENS,
        active_sessions: TEST_MULTI_SESSION_COUNT,
        ..Default::default()
    };
    let policy_multi = plan(&profile, &spec, &shape_multi);
    assert_eq!(policy_multi.scheduling, Scheduling::RoundRobin);
    let expected_multi_pages = expected_single_pages.saturating_mul(TEST_MULTI_SESSION_COUNT);
    assert_eq!(policy_multi.kv_pages.max_pages(), expected_multi_pages);
}

#[test]
fn test_quant_policy_and_kv_precision() {
    let spec = sample_sparse_spec();
    let shape = SessionShape::default();
    let profile = create_device_profile(STANDARD_TEST_BUDGET_BYTES);
    let policy = plan(&profile, &spec, &shape);

    assert_eq!(
        policy.quant.weight,
        WeightScheme::Affine4 {
            group: SAMPLE_SPARSE_QUANT_GROUP
        }
    );
    assert_eq!(policy.quant.kv, KvPrecision::Bf16);
    assert_eq!(KvPrecision::F32.size_bytes(), F32_SIZE_BYTES);
    assert_eq!(KvPrecision::Bf16.size_bytes(), BF16_SIZE_BYTES);
    assert_eq!(KvPrecision::Fp8E4m3.size_bytes(), FP8_SIZE_BYTES);
}

#[test]
fn test_policy_serde_roundtrip() {
    let spec = sample_sparse_spec();
    let shape = SessionShape::default();
    let profile = create_device_profile(budget_for_expert_fraction(&spec, &shape, 1, 2));
    let policy = plan(&profile, &spec, &shape);

    let json = serde_json::to_string(&policy).expect("serialize execution policy");
    let deserialized: ExecutionPolicy =
        serde_json::from_str(&json).expect("deserialize execution policy");
    assert_eq!(policy, deserialized);
}

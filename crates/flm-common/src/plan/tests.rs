use super::*;

#[test]
fn test_attention_kind_gqa_display_and_serde() {
    assert_eq!(AttentionKind::Gqa.as_str(), STR_ATTN_GQA);
    assert_eq!(AttentionKind::Mla.as_str(), STR_ATTN_MLA);
    assert_eq!(AttentionKind::Kda.as_str(), STR_ATTN_KDA);
    assert_eq!(AttentionKind::Mamba2.as_str(), STR_ATTN_MAMBA2);
    assert_eq!(AttentionKind::Rwkv7.as_str(), STR_ATTN_RWKV7);
    assert_eq!(format!("{}", AttentionKind::Gqa), STR_ATTN_GQA);
    assert_eq!(format!("{}", AttentionKind::Mla), STR_ATTN_MLA);
    assert_eq!(format!("{}", AttentionKind::Kda), STR_ATTN_KDA);
    assert_eq!(format!("{}", AttentionKind::Mamba2), STR_ATTN_MAMBA2);
    assert_eq!(format!("{}", AttentionKind::Rwkv7), STR_ATTN_RWKV7);
    assert_eq!(MlpKind::Dense.as_str(), STR_MLP_DENSE);
    assert_eq!(MlpKind::Moe.as_str(), STR_MLP_MOE);
    assert_eq!(format!("{}", MlpKind::Dense), STR_MLP_DENSE);
    assert_eq!(format!("{}", MlpKind::Moe), STR_MLP_MOE);
    let json = serde_json::to_string(&AttentionKind::Gqa).expect("serialize Gqa");
    let parsed: AttentionKind = serde_json::from_str(&json).expect("deserialize Gqa");
    assert_eq!(parsed, AttentionKind::Gqa);
}

#[test]
fn test_layer_plan_copy_eq_hash_serde() {
    use std::collections::HashSet;
    let p1 = LayerPlan::new(
        LayerIdx::new(0),
        AttentionKind::Gqa,
        CfgIdx::new(0),
        MlpKind::Dense,
        CfgIdx::new(0),
    );
    let p2 = p1;
    assert_eq!(p1, p2);
    let mut set = HashSet::new();
    assert!(set.insert(p1));
    assert!(!set.insert(p2));
    assert_eq!(set.len(), 1);
    let json = serde_json::to_string(&p1).expect("serialize LayerPlan");
    let deserialized: LayerPlan = serde_json::from_str(&json).expect("deserialize LayerPlan");
    assert_eq!(deserialized, p1);
}

fn qwen36_35b_spec() -> crate::spec::ModelSpec {
    use crate::{
        spec::{
            ActKind, ArchId, ArchQuirks, AttentionSpec, Dims, ExpertLayout, GqaSpec, MlpSpec,
            ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling,
            RopeSpec, RopeStyle, RoutingSpec, SharedExpertSpec, SoftmaxTopKSpec,
        },
        types::{ExpertCount, HeadCount},
    };
    let layers: Vec<LayerPlan> = (0..40)
        .map(|i| {
            LayerPlan::new(
                LayerIdx::new(i),
                AttentionKind::Gqa,
                CfgIdx::new(0),
                MlpKind::Moe,
                CfgIdx::new(0),
            )
        })
        .collect();
    ModelSpec {
        arch: ArchId::QWEN36_35B,
        dims: Dims {
            vocab_size: 248_320,
            hidden_size: 2048,
            num_hidden_layers: 40,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(16),
            kv_heads: HeadCount::new(2),
            head_dim: 256,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: true,
            rope_mode: crate::spec::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(256),
            top_k: ExpertCount::new(8),
            intermediate: 512,
            shared: Some(SharedExpertSpec {
                intermediate: 512,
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

#[test]
fn test_35b_wgpu_storage_binding_limit_and_reserve() {
    use crate::policy::{DEFAULT_IO_THREADS, SessionShape, compute_feasibility_floor};
    let model = qwen36_35b_spec();
    let shape = SessionShape::default();
    assert_eq!(
        max_required_single_buffer_bytes(&model, &shape),
        254_279_680
    );
    assert!(max_required_single_binding_bytes(&model, &shape) <= 134_217_728);
    let wgpu_caps = HostCapabilities::new(8 << 30, 134_217_728, 268_435_456, true);
    let plan = ExecutionPlan::derive(&model, &wgpu_caps, &shape).expect("derive 35B plan");
    assert_eq!(plan.class, ExecutionClass::S);
    assert!(plan.slot_pool_size >= plan.policy.floor.min_slots(model.expert_bundle_bytes()));
    let floor = compute_feasibility_floor(&model, &shape, DEFAULT_IO_THREADS);
    let reserve = floor.non_expert_reserve_bytes();
    let stride = (model.expert_bundle_bytes() as u64).next_multiple_of(256);
    let all_experts_bytes = (model.total_routed_experts() as u64).saturating_mul(stride);
    for step in 0..16_u64 {
        let budget = floor
            .total_floor_bytes
            .saturating_add(all_experts_bytes.saturating_mul(step) >> 3);
        let caps = HostCapabilities::new(budget, 134_217_728, 268_435_456, true);
        let p = ExecutionPlan::derive(&model, &caps, &shape).expect("derive plan");
        assert!(
            (p.slot_pool_size as u64)
                .saturating_mul(stride)
                .saturating_add(reserve)
                <= budget
        );
    }
    let total = model.total_routed_experts();
    let dist = MeasuredHitRateDistribution::default();
    let op_s = plan.resolve_operating_point(64, total, true, dist.clone());
    assert_eq!(op_s.execution_class, ExecutionClass::S);
    let op_r = plan.resolve_operating_point(total, total, true, dist);
    assert_eq!(op_r.execution_class, ExecutionClass::R);
}

#[test]
fn test_l165_e2_mmap_swap_aware_fit_plan_and_unified_memory_consistency() {
    use crate::{
        memory_budget::{FIT_MIN_CONTEXT_LEN, FitPlan, FitStatus, FitTarget},
        policy::{
            DEFAULT_IO_THREADS, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
            MemoryProfile, SessionShape, compute_feasibility_floor,
        },
    };

    let model = qwen36_35b_spec();
    let min_shape = SessionShape {
        max_context_tokens: FIT_MIN_CONTEXT_LEN,
        ..SessionShape::default()
    };
    let floor = compute_feasibility_floor(&model, &min_shape, DEFAULT_IO_THREADS);
    let session_kv_bytes = model.session_state_bytes(min_shape.max_context_tokens) as u64;
    let prefill_scratch_bytes = (crate::memory_budget::PREFILL_CHUNK_CLASS_S_MIN as u64)
        .saturating_mul(model.dims.hidden_size as u64)
        .saturating_mul(16);
    let anon_floor = floor
        .recurrent_state_bytes
        .max(session_kv_bytes.div_ceil(2))
        .saturating_add(floor.activation_arena_bytes)
        .saturating_add(floor.io_staging_bytes)
        .saturating_add(floor.min_slots_bytes)
        .saturating_add(prefill_scratch_bytes);
    assert!(anon_floor < floor.total_floor_bytes);

    // 1. Constrained unified-memory budget above anonymous floor (e.g. mobile mmap RssFile / desktop swap)
    let constrained_uma_bytes = anon_floor.saturating_add(128 * 1024 * 1024);
    assert!(constrained_uma_bytes < floor.total_floor_bytes);

    let raw_uma_caps = HostCapabilities::new(constrained_uma_bytes, 134_217_728, 536_870_912, true);
    let credited_caps = raw_uma_caps.with_mmap_swap_headroom(&model, &min_shape);
    assert!(credited_caps.device_memory_bytes >= floor.total_floor_bytes);

    let plan = ExecutionPlan::derive(&model, &credited_caps, &min_shape)
        .expect("mmap/swap-credited unified caps must derive ExecutionClass::S plan");
    assert_eq!(plan.class, ExecutionClass::S);

    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            available_budget_bytes: credited_caps.device_memory_bytes,
            device_local_budget_bytes: credited_caps.device_memory_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        limits: DeviceLimits {
            max_storage_buffer_range: credited_caps.max_storage_buffer_binding_size,
            ..DeviceLimits::default()
        },
        ..DeviceProfile::default()
    };
    let target = FitTarget::for_model(&model);
    let fit_plan = FitPlan::solve(&profile, &model, &target);
    assert!(
        matches!(
            fit_plan.status,
            FitStatus::Fits | FitStatus::FitsReduced { .. }
        ),
        "FitPlan must fit (or step down to FitsReduced) on mmap/swap unified memory, got {:?}",
        fit_plan.status
    );

    // 2. Budget below the anonymous runtime floor or non-unified discrete memory must still fail loudly
    let below_anon_caps = HostCapabilities::new(
        anon_floor.saturating_sub(4096),
        134_217_728,
        536_870_912,
        true,
    )
    .with_mmap_swap_headroom(&model, &min_shape);
    assert_eq!(
        below_anon_caps.device_memory_bytes,
        anon_floor.saturating_sub(4096)
    );
    assert!(ExecutionPlan::derive(&model, &below_anon_caps, &min_shape).is_err());

    let discrete_caps =
        HostCapabilities::new(constrained_uma_bytes, 134_217_728, 536_870_912, false)
            .with_mmap_swap_headroom(&model, &min_shape);
    assert_eq!(discrete_caps.device_memory_bytes, constrained_uma_bytes);
    assert!(ExecutionPlan::derive(&model, &discrete_caps, &min_shape).is_err());
}

#[test]
fn test_35b_ios_mobile_fit_plan_steps_chunk_before_context() {
    use crate::{
        memory_budget::{
            FIT_MIN_CONTEXT_LEN, FitPlan, FitStatus, FitTarget, PREFILL_CHUNK_CLASS_S_MAX,
        },
        policy::{
            DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile,
            SessionShape,
        },
    };

    const MIB: u64 = 1024 * 1024;
    let mut model = qwen36_35b_spec();
    model.dims.max_position_embeddings = 262_144;
    // Qwen3.6-35B-A3B keeps full GQA attention in one layer of every four; the other three are
    // linear attention without a KV cache.
    model
        .attn_cfgs
        .push(crate::spec::AttentionSpec::Kda(crate::spec::KdaSpec {
            num_heads: crate::types::HeadCount::new(16),
            head_dim: 128,
            conv_kernel_size: 4,
            conv_dim: 4096,
        }));
    for plan in &mut model.layers {
        if plan.layer_idx.get() % 4 != 3 {
            plan.attention = AttentionKind::Kda;
            plan.attn_cfg = CfgIdx::new(1);
        }
    }
    let min_shape = SessionShape {
        max_context_tokens: FIT_MIN_CONTEXT_LEN,
        ..SessionShape::default()
    };
    let solve = |budget_bytes: u64| {
        let caps = HostCapabilities::new(budget_bytes, 536_870_912, 536_870_912, true)
            .with_mmap_swap_headroom(&model, &min_shape);
        let profile = DeviceProfile {
            memory: MemoryProfile {
                total_ram_bytes: 8 * 1024 * MIB,
                available_budget_bytes: caps.device_memory_bytes,
                device_local_budget_bytes: caps.device_memory_bytes,
                pressure: MemoryPressure::Normal,
                architecture: MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            limits: DeviceLimits {
                max_storage_buffer_range: caps.max_storage_buffer_binding_size,
                ..DeviceLimits::default()
            },
            ..DeviceProfile::default()
        };
        FitPlan::solve(&profile, &model, &FitTarget::for_model(&model))
    };

    // iPhone Jetsam-class budgets: the 35B-A3B must still load (mmap-credited spine).
    for budget_mib in [1_536_u64, 1_850, 2_048, 2_300] {
        let plan = solve(budget_mib * MIB);
        assert!(
            matches!(plan.status, FitStatus::FitsReduced { .. }),
            "35B-A3B must fit on a {budget_mib} MiB iPhone budget, got {:?}",
            plan.status
        );
        assert!(plan.total_planned_bytes <= plan.available_bytes);
        assert!(plan.prefill_chunk <= PREFILL_CHUNK_CLASS_S_MAX);
    }

    // With the expert pool at its floor, the chunk drops to the Class S maximum before
    // the context window is crushed further.
    let tight = solve(2_300 * MIB);
    assert_eq!(tight.prefill_chunk, PREFILL_CHUNK_CLASS_S_MAX);
    assert!(tight.context_len >= 1024, "ctx {}", tight.context_len);

    // Above the mobile threshold the healthy 8192 window and 512 chunk are preserved.
    let roomy = solve(3_000 * MIB);
    assert!(roomy.context_len >= 8192 && roomy.prefill_chunk >= 512);
}

#[test]
fn test_edge0_8b_iphone_duo_12gib_jetsam_fit_plan() {
    use crate::{
        memory_budget::{FIT_MIN_CONTEXT_LEN, FitPlan, FitStatus, FitTarget},
        policy::{
            DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile,
            SessionShape,
        },
        spec::{
            ActKind, ArchId, ArchQuirks, AttentionSpec, DenseMlpSpec, Dims, ExpertLayout, MlaSpec,
            MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy,
            RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SharedExpertSpec, SoftmaxTopKSpec,
        },
        types::{ExpertCount, HeadCount},
    };

    const MIB: u64 = 1024 * 1024;
    const IPHONE_16_PRO_RAM_BYTES: u64 = 8 * 1024 * MIB;
    const IPHONE_DUO_RAM_BYTES: u64 = 12 * 1024 * MIB;
    const IOS_MAX_STORAGE_RANGE: u64 = 536_870_912;

    let mut layers = Vec::with_capacity(24);
    layers.push(LayerPlan::new(
        LayerIdx::new(0),
        AttentionKind::Mla,
        CfgIdx::new(0),
        MlpKind::Dense,
        CfgIdx::new(0),
    ));
    for i in 1..24 {
        layers.push(LayerPlan::new(
            LayerIdx::new(i),
            AttentionKind::Mla,
            CfgIdx::new(0),
            MlpKind::Moe,
            CfgIdx::new(1),
        ));
    }
    let model = ModelSpec {
        arch: ArchId::DEEPSEEK_V3,
        dims: Dims {
            vocab_size: 129_280,
            hidden_size: 1792,
            num_hidden_layers: 24,
            max_position_embeddings: 32_768,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Mla(MlaSpec {
            num_heads: HeadCount::new(16),
            kv_lora_rank: 512,
            q_lora_rank: 0,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
        })],
        mlp_cfgs: vec![
            MlpSpec::Dense(DenseMlpSpec {
                intermediate: 4864,
                act: ActKind::Swiglu,
            }),
            MlpSpec::Moe(MoeSpec {
                n_routed: ExpertCount::new(128),
                top_k: ExpertCount::new(8),
                intermediate: 512,
                shared: Some(SharedExpertSpec {
                    intermediate: 512,
                    gated: false,
                }),
                routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
                layout: ExpertLayout::Stacked,
                act: ActKind::Swiglu,
            }),
        ],
        layers,
        rope: RopeSpec {
            style: RopeStyle::Interleaved,
            theta: 10_000.0,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::DEEPSEEK_V3),
    };

    let min_shape = SessionShape {
        max_context_tokens: FIT_MIN_CONTEXT_LEN,
        ..SessionShape::default()
    };
    let solve_ios = |total_ram_bytes: u64| {
        // iOS Jetsam 9/16 usable footprint budget.
        let jetsam_budget = total_ram_bytes.div_euclid(16) * 9;
        let caps = HostCapabilities::new(
            jetsam_budget,
            IOS_MAX_STORAGE_RANGE,
            IOS_MAX_STORAGE_RANGE,
            true,
        )
        .with_mmap_swap_headroom(&model, &min_shape);
        let profile = DeviceProfile {
            memory: MemoryProfile {
                total_ram_bytes,
                available_budget_bytes: caps.device_memory_bytes,
                device_local_budget_bytes: caps.device_memory_bytes,
                pressure: MemoryPressure::Normal,
                architecture: MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            limits: DeviceLimits {
                max_storage_buffer_range: caps.max_storage_buffer_binding_size,
                ..DeviceLimits::default()
            },
            ..DeviceProfile::default()
        };
        FitPlan::solve(&profile, &model, &FitTarget::for_model(&model))
    };

    let iphone_8g = solve_ios(IPHONE_16_PRO_RAM_BYTES);
    let iphone_duo_12g = solve_ios(IPHONE_DUO_RAM_BYTES);
    assert!(
        matches!(
            iphone_duo_12g.status,
            FitStatus::Fits | FitStatus::FitsReduced { .. }
        ),
        "edge0-8b must fit cleanly on 12 GiB iPhone Duo Jetsam budget, got {:?}",
        iphone_duo_12g.status
    );
    assert!(iphone_duo_12g.total_planned_bytes <= iphone_duo_12g.available_bytes);
    assert!(
        iphone_duo_12g.context_len >= 8192,
        "12 GiB iPhone Duo must preserve >= 8192 context, got {}",
        iphone_duo_12g.context_len
    );
    assert!(
        iphone_duo_12g.prefill_chunk >= 512,
        "12 GiB iPhone Duo must preserve >= 512 prefill chunk, got {}",
        iphone_duo_12g.prefill_chunk
    );
    assert!(
        iphone_duo_12g.expert_cache_bytes >= iphone_8g.expert_cache_bytes,
        "12 GiB iPhone Duo expert cache ({}) must be >= 8 GiB iPhone ({})",
        iphone_duo_12g.expert_cache_bytes,
        iphone_8g.expert_cache_bytes
    );
    let duo_caps = HostCapabilities::new(
        IPHONE_DUO_RAM_BYTES.div_euclid(16) * 9,
        IOS_MAX_STORAGE_RANGE,
        IOS_MAX_STORAGE_RANGE,
        true,
    );
    let duo_exec = ExecutionPlan::derive(&model, &duo_caps, &SessionShape::default())
        .expect("derive edge0-8b plan for 12 GiB iPhone Duo");
    assert_eq!(
        duo_exec.slot_pool_size,
        model.total_routed_experts(),
        "12 GiB iPhone Duo Jetsam budget should hold all 2,944 edge0-8b experts resident"
    );
}

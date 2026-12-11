// verification-level: V5
//! Acceptance tests for `ExecutionPlan`, `ExecutionClass`, `HostTier`, `HostCapabilities`,
//! and fail-loud `Error::PlanShortfall` diagnostics (`DESIGN.md` §1.6, Track L41).
#![cfg(test)]

use std::num::NonZeroUsize;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DEFAULT_IO_THREADS,
    DenseMlpSpec, Dims, Error, ExecutionClass, ExecutionPlan, ExpertCount, ExpertLayout, GqaSpec,
    HOST_TIER_T0_MAX_BYTES, HOST_TIER_T1_MAX_BYTES, HOST_TIER_T2_MAX_BYTES,
    HOST_TIER_T3_REPRESENTATIVE_BYTES, HeadCount, HostCapabilities, HostTier, LayerIdx, LayerPlan,
    MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy,
    RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec, ShortfallKind,
    SoftmaxTopKSpec, compute_feasibility_floor, max_required_single_binding_bytes,
    max_required_single_buffer_bytes,
};

/// Build a canonical synthetic `MoE` `ModelSpec` for testing execution plan derivation.
fn make_test_moe_spec(num_layers: usize, n_routed: usize, top_k: usize) -> ModelSpec {
    let mut layers = Vec::with_capacity(num_layers);
    for idx in 0..num_layers {
        layers.push(LayerPlan::new(
            LayerIdx::new(idx),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Moe,
            CfgIdx::new(0),
        ));
    }

    let attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(16),
        kv_heads: HeadCount::new(4),
        head_dim: 64,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];

    let mlp_cfgs = vec![MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(n_routed),
        top_k: ExpertCount::new(top_k),
        intermediate: 512,
        shared: Some(SharedExpertSpec {
            intermediate: 512,
            gated: true,
        }),
        routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
        layout: ExpertLayout::Stacked,
        act: ActKind::Swiglu,
    })];

    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: 32_000,
            hidden_size: 1024,
            num_hidden_layers: num_layers,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs,
        mlp_cfgs,
        layers,
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    }
}

/// Build a canonical synthetic dense `ModelSpec` for testing Class D derivation.
fn make_test_dense_spec(num_layers: usize) -> ModelSpec {
    let mut layers = Vec::with_capacity(num_layers);
    for idx in 0..num_layers {
        layers.push(LayerPlan::new(
            LayerIdx::new(idx),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Dense,
            CfgIdx::new(0),
        ));
    }

    let attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(16),
        kv_heads: HeadCount::new(4),
        head_dim: 64,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];

    let mlp_cfgs = vec![MlpSpec::Dense(DenseMlpSpec {
        intermediate: 2048,
        act: ActKind::Swiglu,
    })];

    ModelSpec {
        arch: ArchId::LLAMA,
        dims: Dims {
            vocab_size: 32_000,
            hidden_size: 1024,
            num_hidden_layers: num_layers,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-5,
        },
        attn_cfgs,
        mlp_cfgs,
        layers,
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::LLAMA),
    }
}

#[test]
fn test_no_silent_downgrade_on_plan_shortfall() {
    let model = make_test_moe_spec(8, 32, 4);
    let shape = SessionShape {
        max_context_tokens: 4096,
        batch_size: 1,
        active_sessions: 1,
        expected_query_count: 1,
    };

    let floor = compute_feasibility_floor(&model, &shape, DEFAULT_IO_THREADS);
    let required_single_buf = max_required_single_buffer_bytes(&model, &shape);
    let required_single_binding = max_required_single_binding_bytes(&model, &shape);
    assert!(floor.total_floor_bytes > 0);
    assert!(required_single_buf > 0);
    assert!(required_single_binding > 0);

    // 1. DeviceMemory shortfall: device_memory_bytes below feasibility floor
    let insufficient_mem = floor.total_floor_bytes.saturating_sub(4096);
    let caps_low_mem = HostCapabilities::new(
        insufficient_mem,
        1_073_741_824, // 1 GiB binding limit
        1_073_741_824, // 1 GiB buffer limit
        false,
    );

    let err_mem = ExecutionPlan::derive(&model, &caps_low_mem, &shape)
        .expect_err("must fail loudly when device_memory_bytes < feasibility floor");
    match err_mem {
        Error::PlanShortfall {
            kind,
            required_bytes,
            available_bytes,
            shortfall_bytes,
        } => {
            assert_eq!(kind, ShortfallKind::DeviceMemory);
            assert_eq!(required_bytes, floor.total_floor_bytes);
            assert_eq!(available_bytes, insufficient_mem);
            assert_eq!(shortfall_bytes, 4096);
        }
        other => panic!("expected Error::PlanShortfall(DeviceMemory), got: {other:?}"),
    }

    // Verify helper extraction method on Error
    let shortfall_info = err_mem
        .plan_shortfall()
        .expect("plan_shortfall() must return Some");
    assert_eq!(shortfall_info.kind, ShortfallKind::DeviceMemory);
    assert_eq!(shortfall_info.shortfall_bytes, 4096);

    // 2. MaxStorageBufferBinding shortfall: max_storage_buffer_binding_size < largest single binding
    let insufficient_binding = required_single_binding.saturating_sub(1024);
    let caps_low_binding = HostCapabilities::new(
        HOST_TIER_T3_REPRESENTATIVE_BYTES,
        insufficient_binding,
        HOST_TIER_T3_REPRESENTATIVE_BYTES,
        false,
    );

    let err_binding = ExecutionPlan::derive(&model, &caps_low_binding, &shape).expect_err(
        "must fail loudly when max_storage_buffer_binding_size < required_single_binding",
    );
    match err_binding {
        Error::PlanShortfall {
            kind,
            required_bytes,
            available_bytes,
            shortfall_bytes,
        } => {
            assert_eq!(kind, ShortfallKind::MaxStorageBufferBinding);
            assert_eq!(required_bytes, required_single_binding);
            assert_eq!(available_bytes, insufficient_binding);
            assert_eq!(shortfall_bytes, 1024);
        }
        other => panic!("expected Error::PlanShortfall(MaxStorageBufferBinding), got: {other:?}"),
    }

    // 3. MaxBufferSize shortfall: max_buffer_size < largest single buffer
    let insufficient_buf = required_single_buf.saturating_sub(512);
    let caps_low_buf = HostCapabilities::new(
        HOST_TIER_T3_REPRESENTATIVE_BYTES,
        HOST_TIER_T3_REPRESENTATIVE_BYTES,
        insufficient_buf,
        false,
    );

    let err_buf = ExecutionPlan::derive(&model, &caps_low_buf, &shape)
        .expect_err("must fail loudly when max_buffer_size < required_single_buf");
    match err_buf {
        Error::PlanShortfall {
            kind,
            required_bytes,
            available_bytes,
            shortfall_bytes,
        } => {
            assert_eq!(kind, ShortfallKind::MaxBufferSize);
            assert_eq!(required_bytes, required_single_buf);
            assert_eq!(available_bytes, insufficient_buf);
            assert_eq!(shortfall_bytes, 512);
        }
        other => panic!("expected Error::PlanShortfall(MaxBufferSize), got: {other:?}"),
    }
}

#[test]
fn test_host_tier_classification_boundaries() {
    // T0: < 1.5 GiB
    assert_eq!(HostTier::from_weight_memory_bytes(0), HostTier::T0);
    assert_eq!(
        HostTier::from_weight_memory_bytes(HOST_TIER_T0_MAX_BYTES - 1),
        HostTier::T0
    );

    // T1: 1.5 GiB ..= 4.0 GiB
    assert_eq!(
        HostTier::from_weight_memory_bytes(HOST_TIER_T0_MAX_BYTES),
        HostTier::T1
    );
    assert_eq!(
        HostTier::from_weight_memory_bytes(HOST_TIER_T1_MAX_BYTES),
        HostTier::T1
    );

    // T2: > 4.0 GiB ..= 8.0 GiB
    assert_eq!(
        HostTier::from_weight_memory_bytes(HOST_TIER_T1_MAX_BYTES + 1),
        HostTier::T2
    );
    assert_eq!(
        HostTier::from_weight_memory_bytes(HOST_TIER_T2_MAX_BYTES),
        HostTier::T2
    );

    // T3: > 8.0 GiB
    assert_eq!(
        HostTier::from_weight_memory_bytes(HOST_TIER_T2_MAX_BYTES + 1),
        HostTier::T3
    );
    assert_eq!(
        HostTier::from_weight_memory_bytes(64 * 1024 * 1024 * 1024),
        HostTier::T3
    );

    // Verify representative memory bytes classify back to their own tier
    for tier in [HostTier::T0, HostTier::T1, HostTier::T2, HostTier::T3] {
        assert_eq!(
            HostTier::from_weight_memory_bytes(tier.representative_memory_bytes()),
            tier
        );
    }
}

#[test]
fn test_execution_plan_classes_s_r_d_and_banner_summary() {
    let shape = SessionShape {
        max_context_tokens: 2048,
        batch_size: 1,
        active_sessions: 1,
        expected_query_count: 1,
    };

    let base_caps = HostCapabilities::new(
        HOST_TIER_T3_REPRESENTATIVE_BYTES,
        1_073_741_824,
        1_073_741_824,
        false,
    );

    // Class D: Dense model
    let dense_spec = make_test_dense_spec(4);
    assert!(dense_spec.is_dense());
    let plan_d =
        ExecutionPlan::derive(&dense_spec, &base_caps, &shape).expect("derive Class D plan");
    assert_eq!(plan_d.class, ExecutionClass::Dense);
    assert_eq!(plan_d.class.code(), "D");
    assert_eq!(plan_d.slot_pool_size, 0);
    assert_eq!(plan_d.prefetch_depth, 0);
    let summary_d = plan_d.banner_summary();
    assert!(summary_d.contains("class=D (Dense)"));
    assert!(summary_d.contains("tier=T3"));
    assert!(summary_d.contains("slot_pool_size=0"));

    // Class R & Class S across T0, T1, T2, T3 on MoE model
    let moe_spec = make_test_moe_spec(4, 16, 2); // 4 layers * 16 experts = 64 total routed experts, min_slots = 16
    assert_eq!(moe_spec.total_routed_experts(), 64);

    let plan_t0 =
        ExecutionPlan::derive_for_tier_override(&moe_spec, &base_caps, &shape, HostTier::T0)
            .expect("derive T0 plan");
    let plan_t1 =
        ExecutionPlan::derive_for_tier_override(&moe_spec, &base_caps, &shape, HostTier::T1)
            .expect("derive T1 plan");
    let plan_t2 =
        ExecutionPlan::derive_for_tier_override(&moe_spec, &base_caps, &shape, HostTier::T2)
            .expect("derive T2 plan");
    let plan_t3 =
        ExecutionPlan::derive_for_tier_override(&moe_spec, &base_caps, &shape, HostTier::T3)
            .expect("derive T3 plan");

    assert_eq!(plan_t0.tier, HostTier::T0);
    assert_eq!(plan_t0.class, ExecutionClass::StreamedMoe);
    assert!(
        plan_t0.slot_pool_size
            >= plan_t0
                .policy
                .floor
                .min_slots(moe_spec.expert_bundle_bytes())
    );
    assert!(plan_t0.slot_pool_size < plan_t1.slot_pool_size);

    assert_eq!(plan_t1.tier, HostTier::T1);
    assert_eq!(plan_t1.class, ExecutionClass::StreamedMoe);
    assert!(plan_t1.slot_pool_size < plan_t2.slot_pool_size);

    assert_eq!(plan_t2.tier, HostTier::T2);
    assert_eq!(plan_t2.class, ExecutionClass::StreamedMoe);
    assert!(plan_t2.slot_pool_size < plan_t3.slot_pool_size);

    assert_eq!(plan_t3.tier, HostTier::T3);
    assert_eq!(plan_t3.class, ExecutionClass::ResidentMoe);
    assert_eq!(plan_t3.class.code(), "R");
    assert_eq!(plan_t3.slot_pool_size, moe_spec.total_routed_experts());
    assert_eq!(plan_t3.prefetch_depth, 0);

    // Check slot_pool_override
    let overridden = plan_t1.with_slot_pool_override(NonZeroUsize::new(24).expect("24").get());
    assert_eq!(overridden.slot_pool_size, 24);
}

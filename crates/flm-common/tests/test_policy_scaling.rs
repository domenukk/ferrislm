// verification-level: V5
//! Policy scaling verification across hardware classes (`docs/design/memory_budget_and_hot_path.md` §2.3, Track L75.H.2).
//!
//! Asserts that `prefetch_depth` and `io_threads` scale with the measured device profile
//! (`12 GiB` phone vs `64 GiB` Mac) from the exact same `plan` code path.

use flm_common::{
    ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, ComputeProfile, DeviceLimits,
    DeviceProfile, Dims, ExpertCount, ExpertLayout, GIB, HeadCount, LayerIdx, LayerPlan,
    MemoryArchitecture, MemoryConfig, MemoryPressure, MemoryProfile, MlaSpec, MlpKind, MlpSpec,
    ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec,
    RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec, SoftmaxTopKSpec, StorageProfile,
    ThermalProfile, plan_with_config,
};

fn build_large_moe_spec() -> ModelSpec {
    let layers = 40usize;
    let mut layer_plans = Vec::with_capacity(layers);
    for l in 0..layers {
        layer_plans.push(LayerPlan::new(
            LayerIdx::new(l),
            AttentionKind::Mla,
            CfgIdx::new(0),
            MlpKind::Moe,
            CfgIdx::new(0),
        ));
    }
    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: 157_184,
            hidden_size: 4096,
            num_hidden_layers: layers,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Mla(MlaSpec {
            num_heads: HeadCount::new(32),
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(256),
            top_k: ExpertCount::new(8),
            intermediate: 1536,
            shared: Some(SharedExpertSpec {
                intermediate: 1536,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: flm_common::ActKind::Swiglu,
        })],
        layers: layer_plans,
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Interleaved,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    }
}

#[cfg(test)]
fn plan(
    profile: &DeviceProfile,
    spec: &ModelSpec,
    shape: &SessionShape,
) -> flm_common::ExecutionPolicy {
    plan_with_config(profile, spec, shape, &MemoryConfig::default())
        .expect("plan_with_config must succeed in test")
}

#[test]
fn test_policy_scaling_12gb_phone_vs_64gb_mac() {
    let model = build_large_moe_spec();
    let shape = SessionShape::default();

    let phone_12gb = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 12 * GIB,
            available_budget_bytes: 10 * GIB,
            device_local_budget_bytes: 10 * GIB,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile {
            sequential_read_bytes_per_sec: 1_500_000_000,
            random_read_latency_nanos: 35_000,
            parallelism: 2,
        },
        compute: ComputeProfile {
            subgroup_size: 64,
            has_subgroup_arithmetic: true,
            has_f16_storage: true,
            has_coop_matrix: false,
            cores: 6,
        },
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    };

    let mac_64gb = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 64 * GIB,
            available_budget_bytes: 58 * GIB,
            device_local_budget_bytes: 48 * GIB,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile {
            sequential_read_bytes_per_sec: 7_000_000_000,
            random_read_latency_nanos: 8_000,
            parallelism: 8,
        },
        compute: ComputeProfile {
            subgroup_size: 32,
            has_subgroup_arithmetic: true,
            has_f16_storage: true,
            has_coop_matrix: true,
            cores: 16,
        },
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    };

    let phone_policy = plan(&phone_12gb, &model, &shape);
    let mac_policy = plan(&mac_64gb, &model, &shape);

    assert_ne!(
        phone_policy.io_threads, mac_policy.io_threads,
        "io_threads must scale between 12 GiB phone and 64 GiB Mac"
    );
    assert!(
        mac_policy.io_threads > phone_policy.io_threads,
        "64 GiB Mac ({}) must plan more io_threads than 12 GiB phone ({})",
        mac_policy.io_threads,
        phone_policy.io_threads
    );

    let phone_opts = phone_policy.stream_options();
    let mac_opts = mac_policy.stream_options();
    assert_ne!(
        phone_opts.prefetch_depth, mac_opts.prefetch_depth,
        "prefetch_depth must differ between 12 GiB phone ({}) and 64 GiB Mac ({})",
        phone_opts.prefetch_depth, mac_opts.prefetch_depth
    );
    assert_ne!(
        phone_opts.io_threads, mac_opts.io_threads,
        "StreamOptions.io_threads must reflect policy io_threads"
    );
}

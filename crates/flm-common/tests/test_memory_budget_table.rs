// verification-level: V5
//! Table-driven memory budget derivation and `ConfigError::MemoryBudgetExceedsDevice` tests (`docs/design/memory_budget_and_hot_path.md` §1.1–§1.4, Track L75.G.1).

use flm_common::{
    ArchId, ArchQuirks, AttentionKind, AttentionSpec, BudgetSource, ByteSize, CfgIdx,
    ComputeProfile, ConfigError, DeviceLimits, DeviceProfile, Dims, ExpertCount, ExpertLayout, GIB,
    HeadCount, LayerIdx, LayerPlan, MIB, MemoryArchitecture, MemoryConfig, MemoryPressure,
    MemoryProfile, MlaSpec, MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme,
    ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec,
    SlotCapacity, SoftmaxTopKSpec, StorageProfile, ThermalProfile, UnitFraction, plan_with_config,
};

fn build_moe_spec() -> ModelSpec {
    let layers = 24usize;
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
            hidden_size: 1792,
            num_hidden_layers: layers,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Mla(MlaSpec {
            num_heads: HeadCount::new(16),
            q_lora_rank: 512,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(128),
            top_k: ExpertCount::new(8),
            intermediate: 448,
            shared: Some(SharedExpertSpec {
                intermediate: 448,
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

struct DeviceRow {
    name: &'static str,
    profile: DeviceProfile,
    expected_reserve_bytes: u64,
    expected_usable_pool_bytes: u64,
    expected_experts_bytes: u64,
    expected_kv_min_bytes: u64,
    expected_kv_max_bytes: u64,
    expected_staging_bytes: u64,
    expect_all_resident: bool,
}

fn gib_f64(g: f64) -> u64 {
    flm_config::f64_to_u64_saturating((g * flm_config::u64_to_f64(GIB)).round())
}

#[test]
fn test_section_1_4_device_table_formula() {
    let model = build_moe_spec();
    let shape = SessionShape::default();

    let rows = [
        DeviceRow {
            name: "8 GiB phone, unified, reserve 1.5 GiB",
            profile: DeviceProfile {
                memory: MemoryProfile {
                    total_ram_bytes: 8 * GIB,
                    available_budget_bytes: gib_f64(6.7),
                    device_local_budget_bytes: gib_f64(6.7),
                    pressure: MemoryPressure::Normal,
                    architecture: MemoryArchitecture::Unified,
                    reclaimable_breakdown: None,
                },
                storage: StorageProfile::default(),
                compute: ComputeProfile::default(),
                limits: DeviceLimits::default(),
                thermal: ThermalProfile::default(),
            },
            expected_reserve_bytes: gib_f64(1.5),
            expected_usable_pool_bytes: gib_f64(5.2),
            expected_experts_bytes: gib_f64(3.9),
            expected_kv_min_bytes: gib_f64(0.95),
            expected_kv_max_bytes: gib_f64(1.25),
            expected_staging_bytes: 128 * MIB,
            expect_all_resident: false,
        },
        DeviceRow {
            name: "12 GiB phone, unified, reserve 2.25 GiB",
            profile: DeviceProfile {
                memory: MemoryProfile {
                    total_ram_bytes: 12 * GIB,
                    available_budget_bytes: gib_f64(10.65),
                    device_local_budget_bytes: gib_f64(10.65),
                    pressure: MemoryPressure::Normal,
                    architecture: MemoryArchitecture::Unified,
                    reclaimable_breakdown: None,
                },
                storage: StorageProfile::default(),
                compute: ComputeProfile::default(),
                limits: DeviceLimits::default(),
                thermal: ThermalProfile::default(),
            },
            expected_reserve_bytes: gib_f64(2.25),
            expected_usable_pool_bytes: gib_f64(8.4),
            expected_experts_bytes: gib_f64(6.3),
            expected_kv_min_bytes: gib_f64(1.5),
            expected_kv_max_bytes: gib_f64(1.95),
            expected_staging_bytes: 256 * MIB,
            expect_all_resident: false,
        },
        DeviceRow {
            name: "16 GiB phone, unified, reserve 3 GiB",
            profile: DeviceProfile {
                memory: MemoryProfile {
                    total_ram_bytes: 16 * GIB,
                    available_budget_bytes: gib_f64(14.6),
                    device_local_budget_bytes: gib_f64(14.6),
                    pressure: MemoryPressure::Normal,
                    architecture: MemoryArchitecture::Unified,
                    reclaimable_breakdown: None,
                },
                storage: StorageProfile::default(),
                compute: ComputeProfile::default(),
                limits: DeviceLimits::default(),
                thermal: ThermalProfile::default(),
            },
            expected_reserve_bytes: 3 * GIB,
            expected_usable_pool_bytes: gib_f64(11.6),
            expected_experts_bytes: gib_f64(8.7),
            expected_kv_min_bytes: gib_f64(2.1),
            expected_kv_max_bytes: gib_f64(2.75),
            expected_staging_bytes: 256 * MIB,
            expect_all_resident: true,
        },
        DeviceRow {
            name: "64 GiB Mac, unified",
            profile: DeviceProfile {
                memory: MemoryProfile {
                    total_ram_bytes: 64 * GIB,
                    available_budget_bytes: 60 * GIB,
                    device_local_budget_bytes: 48 * GIB,
                    pressure: MemoryPressure::Normal,
                    architecture: MemoryArchitecture::Unified,
                    reclaimable_breakdown: None,
                },
                storage: StorageProfile::default(),
                compute: ComputeProfile::default(),
                limits: DeviceLimits::default(),
                thermal: ThermalProfile::default(),
            },
            expected_reserve_bytes: 12 * GIB,
            expected_usable_pool_bytes: 48 * GIB,
            expected_experts_bytes: 36 * GIB,
            expected_kv_min_bytes: 8 * GIB,
            expected_kv_max_bytes: 8 * GIB,
            expected_staging_bytes: 512 * MIB,
            expect_all_resident: true,
        },
        DeviceRow {
            name: "Discrete 24 GiB GPU + 64 GiB host",
            profile: DeviceProfile {
                memory: MemoryProfile {
                    total_ram_bytes: 64 * GIB,
                    available_budget_bytes: 60 * GIB,
                    device_local_budget_bytes: 24 * GIB,
                    pressure: MemoryPressure::Normal,
                    architecture: MemoryArchitecture::Discrete,
                    reclaimable_breakdown: None,
                },
                storage: StorageProfile::default(),
                compute: ComputeProfile::default(),
                limits: DeviceLimits::default(),
                thermal: ThermalProfile::default(),
            },
            expected_reserve_bytes: 12 * GIB,
            expected_usable_pool_bytes: 24 * GIB,
            expected_experts_bytes: 18 * GIB,
            expected_kv_min_bytes: gib_f64(4.5),
            expected_kv_max_bytes: gib_f64(4.5),
            expected_staging_bytes: GIB,
            expect_all_resident: true,
        },
    ];

    for row in &rows {
        let policy = plan(&row.profile, &model, &shape);
        let b = &policy.memory_budget;

        assert!(
            matches!(b.source, BudgetSource::Derived { .. }),
            "{}: expected Derived source, got {:?}",
            row.name,
            b.source
        );
        assert_eq!(
            b.host_reserve.as_bytes(),
            row.expected_reserve_bytes,
            "{}: host_reserve mismatch",
            row.name
        );
        let usable_diff = b.usable_pool_bytes.abs_diff(row.expected_usable_pool_bytes);
        assert!(
            usable_diff <= 4096,
            "{}: usable_pool mismatch: got {}, expected {}",
            row.name,
            b.usable_pool_bytes,
            row.expected_usable_pool_bytes
        );
        let expert_diff = b
            .expert_cache
            .as_bytes()
            .abs_diff(row.expected_experts_bytes);
        assert!(
            expert_diff <= 4096,
            "{}: expert_cache mismatch: got {}, expected {}",
            row.name,
            b.expert_cache.as_bytes(),
            row.expected_experts_bytes
        );
        assert!(
            b.kv_cache.as_bytes() >= row.expected_kv_min_bytes
                && b.kv_cache.as_bytes() <= row.expected_kv_max_bytes,
            "{}: kv_cache {} outside expected range [{}..={}]",
            row.name,
            b.kv_cache.as_bytes(),
            row.expected_kv_min_bytes,
            row.expected_kv_max_bytes
        );
        assert_eq!(
            b.io_staging.as_bytes(),
            row.expected_staging_bytes,
            "{}: io_staging mismatch",
            row.name
        );
        if row.expect_all_resident {
            assert_eq!(
                policy.residency,
                ResidencyPolicy::Resident,
                "{}: expected Resident residency",
                row.name
            );
            assert_eq!(
                policy.slots,
                SlotCapacity::AllResident(model.total_routed_experts()),
                "{}: expected AllResident slots",
                row.name
            );
        }
    }
}

#[test]
fn test_memory_config_overrides_and_exceeds_device_rejection() {
    let model = build_moe_spec();
    let shape = SessionShape::default();
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 12 * GIB,
            available_budget_bytes: gib_f64(10.65),
            device_local_budget_bytes: gib_f64(10.65),
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    };

    // Valid configuration within measured device capacity
    let valid_cfg = MemoryConfig {
        expert_cache_max_bytes: Some(ByteSize::gib(4)),
        expert_cache_fraction: Some(UnitFraction::new(0.5).expect("valid fraction")),
        kv_cache_max_bytes: Some(ByteSize::gib(1)),
        host_reserve_bytes: Some(ByteSize::gib(2)),
        io_staging_bytes: Some(ByteSize::mib(256)),
        ..MemoryConfig::default()
    };
    let policy = plan_with_config(&profile, &model, &shape, &valid_cfg)
        .expect("valid MemoryConfig within device capacity must succeed");
    assert_eq!(policy.memory_budget.expert_cache.as_bytes(), 4 * GIB);
    assert_eq!(policy.memory_budget.kv_cache.as_bytes(), GIB);
    assert_eq!(policy.memory_budget.host_reserve.as_bytes(), 2 * GIB);
    assert_eq!(policy.memory_budget.io_staging.as_bytes(), 256 * MIB);
    assert_eq!(
        policy.memory_budget.source,
        BudgetSource::Configured {
            field: "memory.expert_cache_max_bytes".to_owned()
        }
    );

    // Over-capacity expert_cache_max_bytes MUST fail loudly with ConfigError::MemoryBudgetExceedsDevice (never clamp)
    let over_expert_cfg = MemoryConfig {
        expert_cache_max_bytes: Some(ByteSize::gib(16)),
        ..MemoryConfig::default()
    };
    let err = plan_with_config(&profile, &model, &shape, &over_expert_cfg)
        .expect_err("over-capacity expert_cache_max_bytes must be rejected");
    assert!(matches!(
        err,
        ConfigError::MemoryBudgetExceedsDevice {
            ref field,
            requested,
            ..
        } if field == "memory.expert_cache_max_bytes" && requested == 16 * GIB
    ));

    // Over-capacity kv_cache_max_bytes MUST fail loudly
    let over_kv_cfg = MemoryConfig {
        kv_cache_max_bytes: Some(ByteSize::gib(10)),
        ..MemoryConfig::default()
    };
    let err_kv = plan_with_config(&profile, &model, &shape, &over_kv_cfg)
        .expect_err("over-capacity kv_cache_max_bytes must be rejected");
    assert!(matches!(
        err_kv,
        ConfigError::MemoryBudgetExceedsDevice {
            ref field,
            requested,
            ..
        } if field == "memory.kv_cache_max_bytes" && requested == 10 * GIB
    ));

    // Invalid UnitFraction outside (0, 1] must be rejected
    assert!(UnitFraction::new(0.0).is_err());
    assert!(UnitFraction::new(-0.25).is_err());
    assert!(UnitFraction::new(1.05).is_err());
    assert!(UnitFraction::new(f64::NAN).is_err());
    assert!(UnitFraction::new(1.0).is_ok());
}

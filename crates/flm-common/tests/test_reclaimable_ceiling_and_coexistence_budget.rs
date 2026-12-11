// verification-level: V5
//! Integration tests for `ReclaimableMemoryBreakdown`, `MemoryCoexistenceMode`, and double-reserve fix (`L115.E.1` & `L115.E.2`).
#![cfg(test)]

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExpertCount,
    ExpertLayout, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, MoeSpec,
    NormKind, NormSpec, QuantScheme, ReclaimableMemoryBreakdown, ReclaimableMemoryPool,
    ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SharedExpertSpec,
    SoftmaxTopKSpec,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile, derive_memory_budget,
    },
};
use flm_config::{ByteSize, GIB_BYTES, MemoryCoexistenceMode, MemoryConfig};

fn build_test_model_spec() -> ModelSpec {
    let layers: Vec<LayerPlan> = (0..2)
        .map(|idx| {
            LayerPlan::new(
                LayerIdx::new(idx),
                AttentionKind::Gqa,
                CfgIdx::new(0),
                MlpKind::Moe,
                CfgIdx::new(0),
            )
        })
        .collect();
    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: 256,
            hidden_size: 64,
            num_hidden_layers: 2,
            max_position_embeddings: 2048,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(16),
            kv_heads: HeadCount::new(2),
            head_dim: 128,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(16),
            top_k: ExpertCount::new(2),
            intermediate: 64,
            shared: Some(SharedExpertSpec {
                intermediate: 64,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers,
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    }
}

fn build_device_profile(
    total_ram_bytes: u64,
    available_budget_bytes: u64,
    device_local_budget_bytes: u64,
    breakdown: ReclaimableMemoryBreakdown,
) -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes,
            available_budget_bytes,
            device_local_budget_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: Some(breakdown),
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        thermal: ThermalProfile::default(),
        limits: DeviceLimits {
            max_storage_buffer_range: 4 * GIB_BYTES,
            max_buffer_size: 4 * GIB_BYTES,
            ..DeviceLimits::default()
        },
    }
}

#[test]
fn test_android_16gb_with_cached_bg_apps_claims_reclaimable_ceiling_not_instant_mem_available() {
    let total_bytes = 16 * GIB_BYTES;
    let instant_available_bytes = (9 * GIB_BYTES) >> 1; // 4.5 GiB
    let wired_kernel_bytes = (18 * GIB_BYTES).div_euclid(10); // 1.8 GiB
    let active_peer_anon_bytes = (7 * GIB_BYTES).div_euclid(10); // 0.7 GiB active foreground, 7.5 GiB is cached bg apps (oom_score_adj >= 700)

    let breakdown = ReclaimableMemoryPool::new(
        total_bytes,
        instant_available_bytes,
        wired_kernel_bytes,
        active_peer_anon_bytes,
    );
    assert!(
        breakdown.reclaimable_ceiling_bytes >= 13 * GIB_BYTES,
        "expected reclaimable_ceiling_bytes >= 13 GiB, got {}",
        breakdown.reclaimable_ceiling_bytes
    );

    let profile = build_device_profile(
        total_bytes,
        instant_available_bytes,
        instant_available_bytes,
        breakdown,
    );
    let model = build_test_model_spec();
    let cfg = MemoryConfig {
        mode: Some(MemoryCoexistenceMode::MaxPerformance),
        ..MemoryConfig::default()
    };

    let budget =
        derive_memory_budget(&profile, &model, &cfg).expect("derive Android 16 GiB budget");
    // 16.0 GiB - 1.8 GiB wired - 3.0 GiB host reserve = 11.2 GiB (>= 11.0 GiB, never legacy 4.5 - 3.0 = 1.5 GiB)
    assert!(
        budget.usable_pool_bytes >= 11 * GIB_BYTES,
        "expected usable_pool_bytes >= 11.0 GiB under MaxPerformance, got {}",
        budget.usable_pool_bytes,
    );
}

#[test]
fn test_macos_32gb_with_16gb_chrome_session_coexistence_modes() {
    let total_bytes = 32 * GIB_BYTES;
    let recommended_max_working_set = 24 * GIB_BYTES;
    let wired_kernel_bytes = 4 * GIB_BYTES;
    let active_peer_anon_bytes = 16 * GIB_BYTES; // 16 GiB Chrome session
    let instant_available_bytes = 5 * GIB_BYTES;

    let breakdown = ReclaimableMemoryBreakdown::new(
        total_bytes,
        instant_available_bytes,
        wired_kernel_bytes,
        active_peer_anon_bytes,
    );
    let profile = build_device_profile(
        total_bytes,
        instant_available_bytes,
        recommended_max_working_set,
        breakdown,
    );
    let model = build_test_model_spec();

    // 1. Under BalancedAuto with host_reserve = 4 GiB:
    // usable_pool_bytes == 32 - 4 - 0.85*16 - 4 = 10.4 GiB
    let cfg_balanced = MemoryConfig {
        mode: Some(MemoryCoexistenceMode::BalancedAuto),
        host_reserve_bytes: Some(ByteSize::gib(4)),
        ..MemoryConfig::default()
    };
    let budget_balanced =
        derive_memory_budget(&profile, &model, &cfg_balanced).expect("derive BalancedAuto budget");
    let expected_10_4_gib = (104 * GIB_BYTES).div_euclid(10);
    assert_eq!(
        budget_balanced.usable_pool_bytes, expected_10_4_gib,
        "expected usable_pool_bytes == 10.4 GiB ({expected_10_4_gib}), got {}",
        budget_balanced.usable_pool_bytes
    );

    // 2. With host_reserve_bytes = Some(8 GiB) (> InstantAvailable = 5 GiB):
    // succeeds (usable_pool_bytes == 6.4 GiB) instead of throwing false MemoryBudgetExceedsDevice.
    let cfg_reserve_8 = MemoryConfig {
        mode: Some(MemoryCoexistenceMode::BalancedAuto),
        host_reserve_bytes: Some(ByteSize::gib(8)),
        ..MemoryConfig::default()
    };
    let budget_reserve_8 = derive_memory_budget(&profile, &model, &cfg_reserve_8)
        .expect("host_reserve_bytes = 8 GiB must not fail against InstantAvailable = 5 GiB");
    let expected_6_4_gib = (64 * GIB_BYTES).div_euclid(10);
    assert_eq!(
        budget_reserve_8.usable_pool_bytes, expected_6_4_gib,
        "expected usable_pool_bytes == 6.4 GiB ({expected_6_4_gib}), got {}",
        budget_reserve_8.usable_pool_bytes
    );

    // 3. With max_total_bytes = Some(6 GiB) (--max-ram 6GiB):
    // expert_cache + kv_cache + io_staging <= 6.0 GiB strictly.
    let cfg_max_6 = MemoryConfig {
        mode: Some(MemoryCoexistenceMode::BalancedAuto),
        host_reserve_bytes: Some(ByteSize::gib(4)),
        max_total_bytes: Some(ByteSize::gib(6)),
        ..MemoryConfig::default()
    };
    let budget_max_6 =
        derive_memory_budget(&profile, &model, &cfg_max_6).expect("derive capped 6 GiB budget");
    let sum_subsystems = budget_max_6.expert_cache.max_bytes()
        + budget_max_6.kv_cache.max_bytes()
        + budget_max_6.io_staging.max_bytes();
    assert!(
        sum_subsystems <= 6 * GIB_BYTES,
        "expected expert_cache + kv_cache + io_staging ({sum_subsystems}) <= 6 GiB ({})",
        6 * GIB_BYTES
    );
}

// verification-level: V5
//! Acceptance tests for `L76.E.1`: Universal Auto-Sizing for Slot Pools (`S_floor = active_experts_per_token * 2`,
//! Regime R vs Regime S `(HostAvailable - HostReserve - KvCache) * 0.40`, and `agent.toml` `MemoryConfig` overrides)
//! across 8B, 35B, and 70B synthetic specs and 4 GB, 8 GB, 16 GB, 64 GB host profiles.
#![cfg(test)]

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExpertCount,
    ExpertLayout, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, MoeSpec,
    NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    RoutingSpec, SharedExpertSpec, SoftmaxTopKSpec,
    policy::{
        ByteSize, ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryConfig,
        MemoryPressure, MemoryProfile, SlotCapacity, StorageProfile, ThermalProfile, UnitFraction,
        topology_slot_floor,
    },
};
use flm_engine::{load_memory_config_from_dir, stream_init::resolve_auto_slot_pool_for_profile};

const GIB: u64 = 1024 * 1024 * 1024;
const HOST_RAMS_GIB: [u64; 8] = [4, 6, 8, 10, 12, 16, 24, 64];

fn build_moe_tier_spec(
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    experts_per_layer: usize,
    top_k: usize,
    intermediate_size: usize,
) -> ModelSpec {
    let layers: Vec<LayerPlan> = (0..num_layers)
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
            vocab_size,
            hidden_size,
            num_hidden_layers: num_layers,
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
            head_dim: 128,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(experts_per_layer),
            top_k: ExpertCount::new(top_k),
            intermediate: intermediate_size,
            shared: Some(SharedExpertSpec {
                intermediate: intermediate_size,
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

fn host_profile(ram_gib: u64) -> DeviceProfile {
    let total_bytes = ram_gib * GIB;
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: total_bytes,
            available_budget_bytes: total_bytes,
            device_local_budget_bytes: total_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits {
            max_storage_buffer_range: 4 * GIB,
            ..DeviceLimits::default()
        },
        thermal: ThermalProfile::default(),
    }
}

#[test]
fn test_8b_35b_70b_auto_slot_budget_scaling_across_4gb_8gb_16gb_64gb() {
    // 1. 8B MoE spec (~3.9 GB routed experts): 23 layers, 128 experts/layer, top_k=8, hidden=1536, inter=512
    let spec_8b = build_moe_tier_spec(128_000, 1536, 23, 128, 8, 512);
    // 2. 35B MoE spec (~13.5 GB routed experts): 40 layers, 256 experts/layer, top_k=8, hidden=2048, inter=512
    let spec_35b = build_moe_tier_spec(152_000, 2048, 40, 256, 8, 512);
    // 3. 70B MoE spec (~34 GB routed experts): 64 layers, 256 experts/layer, top_k=8, hidden=3072, inter=768
    let spec_70b = build_moe_tier_spec(152_000, 3072, 64, 256, 8, 768);

    for (name, spec) in [("8B", &spec_8b), ("35B", &spec_35b), ("70B", &spec_70b)] {
        let expected_s_floor = spec.active_experts_per_token() * 2;
        assert_eq!(
            spec.min_slots(),
            expected_s_floor,
            "{name}: ModelSpec::min_slots() must equal active_experts_per_token() * 2"
        );
        assert_eq!(topology_slot_floor(spec), expected_s_floor);

        let mut prev_slots = 0usize;
        for ram_gib in HOST_RAMS_GIB {
            let profile = host_profile(ram_gib);
            let (policy, auto_slots) =
                resolve_auto_slot_pool_for_profile(&profile, spec, &MemoryConfig::default())
                    .expect("auto slot derivation must succeed");

            assert!(
                auto_slots >= expected_s_floor,
                "{name} on {ram_gib} GiB: auto_slots ({auto_slots}) < S_floor ({expected_s_floor})"
            );
            assert!(
                auto_slots <= spec.total_routed_experts(),
                "{name} on {ram_gib} GiB: auto_slots ({auto_slots}) > total_routed_experts ({})",
                spec.total_routed_experts()
            );
            assert!(
                auto_slots >= prev_slots,
                "{name}: slot pool must grow monotonically with RAM ({ram_gib} GiB: {auto_slots} < {prev_slots})"
            );
            prev_slots = auto_slots;

            if matches!(policy.residency, ResidencyPolicy::Resident) {
                assert_eq!(
                    policy.slots,
                    SlotCapacity::AllResident(spec.total_routed_experts())
                );
                assert_eq!(auto_slots, spec.total_routed_experts());
            } else {
                assert_eq!(policy.slots, SlotCapacity::Auto(auto_slots));
            }
        }
    }

    // Verify Regime R vs Regime S transitions across the matrix:
    // - On 4 GiB, 8B is in Regime S (streamed, slots < total_experts).
    // - On 16 GiB and 64 GiB, 8B reaches Regime R (100% resident, slots == total_experts = 2944).
    let (_, slots_8b_4g) =
        resolve_auto_slot_pool_for_profile(&host_profile(4), &spec_8b, &MemoryConfig::default())
            .expect("8B on 4 GiB");
    let (policy_8b_16g, slots_8b_16g) =
        resolve_auto_slot_pool_for_profile(&host_profile(16), &spec_8b, &MemoryConfig::default())
            .expect("8B on 16 GiB");
    assert!(slots_8b_4g < spec_8b.total_routed_experts());
    assert_eq!(slots_8b_16g, spec_8b.total_routed_experts());
    assert_eq!(policy_8b_16g.residency, ResidencyPolicy::Resident);

    // - On 16 GiB, 35B is in Regime S (streamed); on 64 GiB, 35B reaches Regime R (100% resident, slots == 10240).
    let (policy_35b_16g, slots_35b_16g) =
        resolve_auto_slot_pool_for_profile(&host_profile(16), &spec_35b, &MemoryConfig::default())
            .expect("35B on 16 GiB");
    let (policy_35b_64g, slots_35b_64g) =
        resolve_auto_slot_pool_for_profile(&host_profile(64), &spec_35b, &MemoryConfig::default())
            .expect("35B on 64 GiB");
    assert!(matches!(
        policy_35b_16g.residency,
        ResidencyPolicy::StreamedExperts(_)
    ));
    assert!(slots_35b_16g < spec_35b.total_routed_experts());
    assert_eq!(policy_35b_64g.residency, ResidencyPolicy::Resident);
    assert_eq!(slots_35b_64g, spec_35b.total_routed_experts());
}

#[test]
fn test_agent_toml_memory_config_overrides_honoured_in_stream_init() {
    let temp = tempfile::tempdir().expect("create tempdir");
    std::fs::write(
        temp.path().join("agent.toml"),
        "[memory]\nexpert_cache_fraction = 0.60\nhost_reserve_bytes = \"1 GiB\"\n",
    )
    .expect("write agent.toml");

    let loaded_cfg = load_memory_config_from_dir(temp.path());
    assert_eq!(
        loaded_cfg.expert_cache_fraction,
        Some(UnitFraction::new(0.60).expect("0.60 fraction"))
    );
    assert_eq!(loaded_cfg.host_reserve_bytes, Some(ByteSize(GIB)));

    let spec_35b = build_moe_tier_spec(152_000, 2048, 40, 256, 8, 512);
    let profile_16g = host_profile(16);

    let (_, default_slots) =
        resolve_auto_slot_pool_for_profile(&profile_16g, &spec_35b, &MemoryConfig::default())
            .expect("default 16g 35b");
    let (_, override_slots) =
        resolve_auto_slot_pool_for_profile(&profile_16g, &spec_35b, &loaded_cfg)
            .expect("override 16g 35b");

    assert!(
        override_slots < default_slots,
        "Overriding expert_cache_fraction=0.60 must yield fewer slots ({override_slots}) than default UMA 0.80 ({default_slots})"
    );
}

#[test]
fn test_l76_e_6_uma_16gib_t2_classification_and_zero_rss_duplication_budget() {
    let spec_35b = build_moe_tier_spec(152_000, 2048, 40, 256, 8, 512);
    // Simulate a 16 GiB UMA host (e.g. AMD RADV APU or Apple Silicon) where a single-heap driver query reports 3.8 GiB.
    let single_heap_3_8_gib = 3_800_000_000u64;
    let profile_16g_uma = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 16 * GIB,
            available_budget_bytes: 16 * GIB - 2 * GIB,
            device_local_budget_bytes: single_heap_3_8_gib,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits {
            max_storage_buffer_range: single_heap_3_8_gib,
            ..DeviceLimits::default()
        },
        thermal: ThermalProfile::default(),
    };

    let caps = flm_common::HostCapabilities::from_device_profile(&profile_16g_uma);
    assert_eq!(
        caps.tier(),
        flm_common::HostTier::T2,
        "16 GiB UMA host must be classified as HostTier::T2, not clamped to T0 by 3.8 GiB single-heap query"
    );

    let budget = flm_common::memory_budget::derive_memory_budget(
        &profile_16g_uma,
        &spec_35b,
        &MemoryConfig::default(),
    )
    .expect("derive memory budget on 16 GiB UMA");
    assert!(
        budget.usable_pool_bytes >= 10 * GIB,
        "UMA usable_pool_bytes ({}) must reflect 16 GiB host RAM minus reserve and non-expert resident, not 3.8 GiB single-heap limit",
        budget.usable_pool_bytes
    );

    let (policy, slots_35b) =
        resolve_auto_slot_pool_for_profile(&profile_16g_uma, &spec_35b, &MemoryConfig::default())
            .expect("resolve 35B on 16 GiB UMA");
    let ResidencyPolicy::StreamedExperts(stream_opts) = &policy.residency else {
        panic!(
            "Expected ResidencyPolicy::StreamedExperts for 35B on 16 GiB UMA, got {:?}",
            policy.residency
        );
    };
    assert!(
        !stream_opts.warm_on_start,
        "MemoryArchitecture::Unified must set warm_on_start = false (0 redundant Tier-2 RssFile duplication)"
    );
    assert!(
        slots_35b >= 2_200,
        "35B on 16 GiB UMA must allocate >= 2,200 Tier-1 GPU slots (80% of HostAvailable - HostReserve - NonExpertResident), got {slots_35b}"
    );
}

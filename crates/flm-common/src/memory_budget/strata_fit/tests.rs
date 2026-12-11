use super::*;
use crate::policy::{MemoryPressure, MemoryProfile};

fn edge0_145b_q3k_sizing() -> StrataPackSizing {
    StrataPackSizing {
        skeleton_bytes: 5_991_569_248,
        max_layer_skeleton_bytes: 161_982_336,
        lm_head_bytes: 675_430_400,
        latent_dense_q8_bytes: 3_743_416_320,
        latent_dense_q4_bytes: 1_981_808_640,
        experts_bytes: 40_076_574_720,
        max_expert_blob_bytes: 1_630_720,
        ple_table_bytes: 51_200_246_112,
        num_layers: 48,
        num_gdn_layers: 36,
        num_qsa_layers: 12,
        hidden_dim: 2560,
        latent_dim: 1792,
        num_groups: 8,
        top_k: 10,
        hc_count: 4,
        ssm_state_size: 128,
        ssm_v_heads: 48,
        ssm_conv_channels: 10240,
        ssm_d_conv: 4,
        qsa_kv_heads: 2,
        qsa_head_dim: 256,
        idx_key_dim: 128,
        idx_block: 4,
        ple_hist_rows: 9,
    }
}

#[test]
fn desktop_250gib_selects_resident_fast_with_q8_du() {
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 250 * GIB_BYTES,
            available_budget_bytes: 179 * GIB_BYTES,
            device_local_budget_bytes: 4 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let plan = StrataFitPlan::solve(
        &profile,
        &edge0_145b_q3k_sizing(),
        8_192,
        StrataResidencyMode::Auto,
        StrataDuChoice::Auto,
        None,
    );
    assert_eq!(plan.status, FitStatus::Fits);
    assert_eq!(plan.residency, ResolvedStrataResidency::ResidentFast);
    assert!(!plan.use_q4_latent_dense);
    assert_eq!(plan.ple_cache_bytes, STRATA_PLE_CACHE_RESIDENT_BYTES);
    assert!(plan.estimated_peak_rss_bytes < 48 * GIB_BYTES);
    assert!(plan.gpu_hot_weight_budget_bytes > edge0_145b_q3k_sizing().lm_head_bytes);
}

#[test]
fn pixel_fold_12gb_selects_low_ram_stream_with_q4_du_under_3_5gib() {
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 11_980 * MIB_BYTES,
            available_budget_bytes: 7_500 * MIB_BYTES,
            device_local_budget_bytes: 7_500 * MIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let plan = StrataFitPlan::solve(
        &profile,
        &edge0_145b_q3k_sizing(),
        0,
        StrataResidencyMode::Auto,
        StrataDuChoice::Auto,
        None,
    );
    assert_eq!(plan.status, FitStatus::Fits);
    assert_eq!(plan.residency, ResolvedStrataResidency::LowRamStream);
    assert!(plan.use_q4_latent_dense);
    assert_eq!(plan.context_len, STRATA_LOWRAM_DEFAULT_CONTEXT_LEN);
    assert!(
        plan.pin_latent_dense_mmap,
        "12 GB Pixel Fold should cleanly pin Q4_0 latent_dense mmap under 3.5 GiB"
    );
    assert!(
        plan.estimated_rss_anon_bytes <= 1_200 * MIB_BYTES,
        "rss_anon {} exceeds 1.2 GiB",
        plan.estimated_rss_anon_bytes
    );
    assert!(
        plan.estimated_peak_rss_bytes <= STRATA_MOBILE_TARGET_VMRSS_CAP_BYTES,
        "peak_rss {} exceeds 3.5 GiB",
        plan.estimated_peak_rss_bytes
    );

    let tight = StrataFitPlan::solve(
        &profile,
        &edge0_145b_q3k_sizing(),
        0,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        Some(1_536 * MIB_BYTES),
    );
    assert_eq!(tight.status, FitStatus::Fits);
    assert!(!tight.pin_latent_dense_mmap);
    assert!(tight.estimated_peak_rss_bytes <= 1_536 * MIB_BYTES);

    // Constrained 8 GB mobile device (`avail = 4.2 GiB < 5.2 GiB`) must NOT pin 1.85 GiB D/U mmap.
    let low_avail_profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 8 * GIB_BYTES,
            available_budget_bytes: 4_300 * MIB_BYTES,
            device_local_budget_bytes: 4_300 * MIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let low_avail_plan = StrataFitPlan::solve(
        &low_avail_profile,
        &edge0_145b_q3k_sizing(),
        0,
        StrataResidencyMode::Auto,
        StrataDuChoice::Auto,
        None,
    );
    assert_eq!(low_avail_plan.status, FitStatus::Fits);
    assert!(!low_avail_plan.pin_latent_dense_mmap);
}

#[test]
fn impossible_tiny_budget_reports_does_not_fit() {
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 2 * GIB_BYTES,
            available_budget_bytes: 512 * MIB_BYTES,
            device_local_budget_bytes: 512 * MIB_BYTES,
            pressure: MemoryPressure::Critical,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let plan = StrataFitPlan::solve(
        &profile,
        &edge0_145b_q3k_sizing(),
        4_096,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        Some(512 * MIB_BYTES),
    );
    assert!(matches!(plan.status, FitStatus::DoesNotFit { .. }));
}

#[test]
fn discrete_low_ram_exposes_full_vram_budget_beyond_lm_head() {
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 16 * GIB_BYTES,
            available_budget_bytes: 8 * GIB_BYTES,
            device_local_budget_bytes: 4 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let sizing = edge0_145b_q3k_sizing();
    let plan = StrataFitPlan::solve(
        &profile,
        &sizing,
        4_096,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        None,
    );
    assert_eq!(plan.status, FitStatus::Fits);
    assert_eq!(plan.residency, ResolvedStrataResidency::LowRamStream);
    assert!(plan.keep_lm_head_resident);
    assert_eq!(
        plan.gpu_hot_weight_budget_bytes,
        4 * GIB_BYTES - STRATA_GPU_VRAM_RESERVE_BYTES
    );
    assert!(plan.gpu_hot_weight_budget_bytes > sizing.lm_head_bytes);
}

#[test]
fn unified_wasm_and_android_budgets_stay_bounded_and_step_down_safely() {
    let sizing = edge0_145b_q3k_sizing();

    // 1. 12 GB Android Unified (`Mali-G710`) gets bounded `<= 128 MiB` GPU hot-weight budget
    //    and accounts for it inside `RssAnon` / `VmRSS`.
    let android_profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 11_980 * MIB_BYTES,
            available_budget_bytes: 7_500 * MIB_BYTES,
            device_local_budget_bytes: 7_500 * MIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let android_plan = StrataFitPlan::solve(
        &android_profile,
        &sizing,
        0,
        StrataResidencyMode::Auto,
        StrataDuChoice::Auto,
        None,
    );
    assert_eq!(android_plan.status, FitStatus::Fits);
    assert_eq!(android_plan.gpu_hot_weight_budget_bytes, 112 * MIB_BYTES);
    assert!(android_plan.gpu_hot_weight_budget_bytes <= STRATA_UNIFIED_NATIVE_MAX_GPU_BYTES);
    assert!(android_plan.estimated_rss_anon_bytes <= 1_200 * MIB_BYTES);
    assert!(android_plan.estimated_peak_rss_bytes <= STRATA_MOBILE_TARGET_VMRSS_CAP_BYTES);

    // 2. `wasm32` / `<= 4 GiB` Unified tab (`avail = 2 GiB`) gets `min(2048/8, 192) = 192 MiB`.
    let wasm_profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 4 * GIB_BYTES,
            available_budget_bytes: 2 * GIB_BYTES,
            device_local_budget_bytes: 2 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let wasm_plan = StrataFitPlan::solve(
        &wasm_profile,
        &sizing,
        4_096,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        None,
    );
    assert_eq!(wasm_plan.status, FitStatus::Fits);
    assert_eq!(
        wasm_plan.gpu_hot_weight_budget_bytes,
        STRATA_UNIFIED_WASM_MAX_GPU_BYTES
    );
    assert!(wasm_plan.estimated_peak_rss_bytes <= 2 * GIB_BYTES);

    // 3. Tight explicit Unified budget (`900 MiB`, leaving ~39 MiB above ~861 MiB base peak)
    //    steps GPU hot budget down to `32 MiB` so `FitStatus::Fits` never regresses!
    let stepped_plan = StrataFitPlan::solve(
        &wasm_profile,
        &sizing,
        4_096,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        Some(900 * MIB_BYTES),
    );
    assert_eq!(stepped_plan.status, FitStatus::Fits);
    assert!(!stepped_plan.keep_lm_head_resident);
    assert_eq!(stepped_plan.gpu_hot_weight_budget_bytes, 32 * MIB_BYTES);
    assert!(stepped_plan.estimated_peak_rss_bytes <= 900 * MIB_BYTES);

    // 4. Live 12 GB Pixel Fold (`MemAvailable = 2.60 GiB = 2,662 MiB`) maps `output.weight`
    //    cleanly (`keep_lm_head_resident == true`, `0 B` extra RssAnon) while keeping `RssAnon <= 1 GiB`!
    let live_pixel_fold = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 11_418 * MIB_BYTES,
            available_budget_bytes: 2_662 * MIB_BYTES,
            device_local_budget_bytes: 2_662 * MIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let fold_plan = StrataFitPlan::solve(
        &live_pixel_fold,
        &sizing,
        0,
        StrataResidencyMode::Auto,
        StrataDuChoice::Auto,
        None,
    );
    assert_eq!(fold_plan.status, FitStatus::Fits);
    assert_eq!(fold_plan.residency, ResolvedStrataResidency::LowRamStream);
    assert!(fold_plan.keep_lm_head_resident);
    assert!(!fold_plan.pin_latent_dense_mmap);
    assert!(fold_plan.estimated_rss_anon_bytes <= GIB_BYTES);
    assert!(fold_plan.estimated_peak_rss_bytes <= 2_662 * MIB_BYTES);
}

#[test]
fn sharded_unified_gpu_budget_override_clamps_and_rejects_invalid_values() {
    const ANDROID_TOTAL_BYTES: u64 = 16 * GIB_BYTES;
    const ANDROID_AVAIL_BYTES: u64 = 10 * GIB_BYTES;
    const EXPLICIT_SHARD_BUDGET_BYTES: u64 = 7 * GIB_BYTES;
    const AMPLE_SHARD_BUDGET_BYTES: u64 = 8 * GIB_BYTES;
    const TIGHT_BUDGET_CEILING_BYTES: u64 = 3 * GIB_BYTES;
    const DEFAULT_NATIVE_CAP_MIB: u64 = 128;
    const REQUESTED_2GIB_STR: &str = "2048";
    const REQUESTED_2GIB_BYTES: u64 = 2_048 * MIB_BYTES;
    const REQUESTED_8GIB_STR: &str = " 8192 ";
    const REQUESTED_8GIB_RAW_BYTES: u64 = 8_192 * MIB_BYTES;
    const INVALID_OVERRIDE_CASES: [&str; 8] = [
        "",
        "   ",
        "0",
        "-256",
        "+512",
        "512.5",
        "two-gib",
        "18446744073709551615",
    ];

    assert_eq!(
        STRATA_UNIFIED_NATIVE_MAX_GPU_BYTES,
        DEFAULT_NATIVE_CAP_MIB * MIB_BYTES
    );
    assert_eq!(STRATA_SHARD_GPU_BUDGET_MIB_ENV, "FLM_STRATA_GPU_BUDGET_MIB");
    assert_eq!(STRATA_SHARD_UNIFIED_MAX_GPU_BYTES, 4 * GIB_BYTES);

    // Valid parses & 4 GiB hard ceiling clamp.
    assert_eq!(
        parse_strata_unified_gpu_budget_override_mib(REQUESTED_2GIB_STR),
        Ok(REQUESTED_2GIB_BYTES)
    );
    assert_eq!(
        parse_strata_unified_gpu_budget_override_mib(REQUESTED_8GIB_STR),
        Ok(STRATA_SHARD_UNIFIED_MAX_GPU_BYTES)
    );
    assert_eq!(
        clamp_strata_unified_gpu_budget_override(
            REQUESTED_8GIB_RAW_BYTES,
            TIGHT_BUDGET_CEILING_BYTES
        ),
        TIGHT_BUDGET_CEILING_BYTES
    );

    // Zero, negative, empty, non-integer, and overflowing inputs fail loudly.
    for invalid in INVALID_OVERRIDE_CASES {
        let parsed = parse_strata_unified_gpu_budget_override_mib(invalid);
        assert!(
            parsed.is_err(),
            "expected error for invalid override '{invalid}', got {parsed:?}"
        );
    }

    // Lookup helper: unset -> Ok(None), valid -> Ok(Some), invalid -> Err, non-UTF-8 -> Err.
    assert_eq!(
        resolve_strata_unified_gpu_budget_override_with_lookup(|_key| Err(
            std::env::VarError::NotPresent
        )),
        Ok(None)
    );
    assert_eq!(
        resolve_strata_unified_gpu_budget_override_with_lookup(|_key| Ok(
            REQUESTED_2GIB_STR.to_owned()
        )),
        Ok(Some(REQUESTED_2GIB_BYTES))
    );
    let zero_res =
        resolve_strata_unified_gpu_budget_override_with_lookup(|_key| Ok("0".to_owned()));
    assert!(
        matches!(zero_res, Err(ref err) if !err.is_empty()),
        "expected error for 0 MiB override, got {zero_res:?}"
    );
    let non_utf8_res = resolve_strata_unified_gpu_budget_override_with_lookup(|_key| {
        Err(std::env::VarError::NotUnicode(std::ffi::OsString::from(
            "bad",
        )))
    });
    assert!(
        matches!(non_utf8_res, Err(ref err) if !err.is_empty()),
        "expected error for non-UTF-8 override, got {non_utf8_res:?}"
    );

    // Single-node default stays capped at 128 MiB; opt-in sharded override unlocks up to 4 GiB.
    let sizing = edge0_145b_q3k_sizing();
    let android_profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: ANDROID_TOTAL_BYTES,
            available_budget_bytes: ANDROID_AVAIL_BYTES,
            device_local_budget_bytes: ANDROID_AVAIL_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let default_plan = StrataFitPlan::solve(
        &android_profile,
        &sizing,
        0,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        Some(EXPLICIT_SHARD_BUDGET_BYTES),
    );
    assert_eq!(default_plan.status, FitStatus::Fits);
    assert_eq!(
        default_plan.gpu_hot_weight_budget_bytes,
        STRATA_UNIFIED_NATIVE_MAX_GPU_BYTES
    );

    let sharded_2g = StrataFitPlan::solve_with_unified_gpu_budget_override(
        &android_profile,
        &sizing,
        0,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        Some(EXPLICIT_SHARD_BUDGET_BYTES),
        Some(REQUESTED_2GIB_BYTES),
    );
    assert_eq!(sharded_2g.status, FitStatus::Fits);
    assert_eq!(sharded_2g.gpu_hot_weight_budget_bytes, REQUESTED_2GIB_BYTES);
    assert!(sharded_2g.estimated_peak_rss_bytes <= EXPLICIT_SHARD_BUDGET_BYTES);

    let sharded_headroom_clamped = StrataFitPlan::solve_with_unified_gpu_budget_override(
        &android_profile,
        &sizing,
        0,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        Some(EXPLICIT_SHARD_BUDGET_BYTES),
        Some(REQUESTED_8GIB_RAW_BYTES),
    );
    assert_eq!(sharded_headroom_clamped.status, FitStatus::Fits);
    assert_eq!(
        sharded_headroom_clamped.estimated_peak_rss_bytes,
        EXPLICIT_SHARD_BUDGET_BYTES
    );
    assert!(
        sharded_headroom_clamped.gpu_hot_weight_budget_bytes < STRATA_SHARD_UNIFIED_MAX_GPU_BYTES
    );

    let sharded_4g_clamped = StrataFitPlan::solve_with_unified_gpu_budget_override(
        &android_profile,
        &sizing,
        0,
        StrataResidencyMode::LowRamStream,
        StrataDuChoice::Q4,
        Some(AMPLE_SHARD_BUDGET_BYTES),
        Some(REQUESTED_8GIB_RAW_BYTES),
    );
    assert_eq!(sharded_4g_clamped.status, FitStatus::Fits);
    assert_eq!(
        sharded_4g_clamped.gpu_hot_weight_budget_bytes,
        STRATA_SHARD_UNIFIED_MAX_GPU_BYTES
    );
    assert!(sharded_4g_clamped.estimated_peak_rss_bytes <= AMPLE_SHARD_BUDGET_BYTES);
}

#[test]
fn pixel_fold_12gb_sliced_worker_shard_auto_selects_resident_fast() {
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 11_980 * MIB_BYTES,
            available_budget_bytes: 7_400 * MIB_BYTES,
            device_local_budget_bytes: 7_400 * MIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let full = edge0_145b_q3k_sizing();
    let shard_4l = StrataPackSizing {
        skeleton_bytes: 360 * MIB_BYTES,
        max_layer_skeleton_bytes: full.max_layer_skeleton_bytes,
        lm_head_bytes: 0,
        latent_dense_q8_bytes: 0,
        latent_dense_q4_bytes: full.latent_dense_q4_bytes.div_euclid(12),
        experts_bytes: full.experts_bytes.div_euclid(12),
        max_expert_blob_bytes: full.max_expert_blob_bytes,
        ple_table_bytes: 0,
        num_layers: 4,
        num_gdn_layers: 3,
        num_qsa_layers: 1,
        ..full
    };
    let plan = StrataFitPlan::solve(
        &profile,
        &shard_4l,
        0,
        StrataResidencyMode::Auto,
        StrataDuChoice::Auto,
        None,
    );
    assert_eq!(plan.status, FitStatus::Fits);
    assert_eq!(plan.residency, ResolvedStrataResidency::ResidentFast);
    assert!(plan.use_q4_latent_dense);
    assert_eq!(plan.ple_cache_bytes, 0);
    assert!(plan.estimated_peak_rss_bytes < 5_000 * MIB_BYTES);
}

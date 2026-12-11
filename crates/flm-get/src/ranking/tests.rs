use super::*;
use crate::{
    modality::ModelModalityCapabilities,
    model_meta::TAG_PREFIX_CONTEXT_LEN,
    search::{HubRepoAccessMetadata, format_parameter_count},
};

const WEIGHT_SUM_EPSILON: f64 = 1e-12;
const TEST_NOW_EPOCH_SECS: i64 = 1_796_169_600; // 2026-12-02T00:00:00Z
const GIB_40_8: u64 = 43_808_666_419;
const GIB_71_4: u64 = 76_665_166_234;
const GIB_60: u64 = 60 * BYTES_PER_GIB;
const GIB_180: u64 = 180 * BYTES_PER_GIB;
const GIB_HALF: u64 = 512 * BYTES_PER_MIB;

struct SyntheticCandidate<'a> {
    repo_id: &'a str,
    params: u64,
    disk_bytes: u64,
    trending: f64,
    likes: u64,
    downloads: u64,
    created_at: &'a str,
    last_modified: &'a str,
    context_len: u64,
    compatibility: FlmCompatibilityVerdict,
}

fn build_candidate(spec: &SyntheticCandidate<'_>) -> HubModelSummary {
    let (author, model_name) = spec
        .repo_id
        .split_once('/')
        .map_or(("", spec.repo_id), |(a, m)| (a, m));
    HubModelSummary {
        repo_id: spec.repo_id.to_owned(),
        author: author.to_owned(),
        model_name: model_name.to_owned(),
        downloads: spec.downloads,
        likes: spec.likes,
        trending_score: spec.trending,
        parameter_count: Some(spec.params),
        formatted_params: format_parameter_count(Some(spec.params)),
        estimated_disk_bytes: Some(spec.disk_bytes),
        quantization_hint: Some("4bit".to_owned()),
        pipeline_tag: Some("text-generation".to_owned()),
        tags: vec![
            "safetensors".to_owned(),
            format!("{TAG_PREFIX_CONTEXT_LEN}{}", spec.context_len),
        ],
        last_modified: Some(spec.last_modified.to_owned()),
        created_at: Some(spec.created_at.to_owned()),
        modalities: ModelModalityCapabilities::default(),
        device_fit: None,
        is_pinned_official: false,
        compatibility: spec.compatibility.clone(),
        optimal_rank: None,
        repo_access: HubRepoAccessMetadata::default(),
    }
}

#[test]
fn composite_weights_and_subshares_sum_to_one() {
    let weight_sum =
        WEIGHT_TRENDING + WEIGHT_FRESHNESS + WEIGHT_COMMUNITY + WEIGHT_EFFICIENCY + WEIGHT_FIT;
    assert!(
        (weight_sum - 1.0).abs() <= WEIGHT_SUM_EPSILON,
        "composite weights must sum to 1.0, got {weight_sum}"
    );
    let freshness_sum = FRESHNESS_CREATED_SHARE + FRESHNESS_MODIFIED_BOOST_SHARE;
    assert!((freshness_sum - 1.0).abs() <= WEIGHT_SUM_EPSILON);
    let community_sum = COMMUNITY_LIKES_SHARE + COMMUNITY_DOWNLOADS_SHARE;
    assert!((community_sum - 1.0).abs() <= WEIGHT_SUM_EPSILON);
    let efficiency_sum = EFFICIENCY_MOE_SHARE + EFFICIENCY_QUANT_SHARE + EFFICIENCY_CONTEXT_SHARE;
    assert!(
        (efficiency_sum - 1.0).abs() <= WEIGHT_SUM_EPSILON,
        "efficiency shares must sum to 1.0, got {efficiency_sum}"
    );
}

#[test]
fn fresh_9_day_old_fitting_moe_beats_16_month_old_legacy_model() {
    let ctx = OptimalRankContext::new(Some(GIB_40_8), 3, TEST_NOW_EPOCH_SECS);
    let fresh_moe = build_candidate(&SyntheticCandidate {
        repo_id: "org-a/fresh-sparse-35B-A3B-4bit",
        params: 35_000_000_000,
        disk_bytes: 22 * BYTES_PER_GIB,
        trending: 140.0,
        likes: 950,
        downloads: 120_000,
        created_at: "2026-11-23T00:00:00Z", // 9d old
        last_modified: "2026-11-30T00:00:00Z",
        context_len: 262_144,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "sparse_moe".to_owned(),
            bits: 4,
        },
    });
    let legacy_dense = build_candidate(&SyntheticCandidate {
        repo_id: "org-b/legacy-dense-32B-4bit",
        params: 32_000_000_000,
        disk_bytes: 20 * BYTES_PER_GIB,
        trending: 145.0,
        likes: 1_800,
        downloads: 4_200_000,
        created_at: "2025-08-01T00:00:00Z", // ~16mo old
        last_modified: "2025-10-01T00:00:00Z",
        context_len: 32_768,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "dense_arch".to_owned(),
            bits: 4,
        },
    });
    let mut list = vec![legacy_dense, fresh_moe];
    rank_hub_models_optimal(&mut list, &ctx);
    assert_eq!(
        list.first().map(|m| m.repo_id.as_str()),
        Some("org-a/fresh-sparse-35B-A3B-4bit")
    );
    let fresh_score = list
        .first()
        .and_then(|m| m.optimal_rank)
        .map_or(0.0, |r| r.total_score);
    let legacy_score = list
        .get(1)
        .and_then(|m| m.optimal_rank)
        .map_or(0.0, |r| r.total_score);
    assert!(
        fresh_score > legacy_score + 10.0,
        "fresh={fresh_score}, legacy={legacy_score}"
    );
    assert!((SCORE_SCALE_MIN..=SCORE_SCALE_MAX).contains(&fresh_score));
    assert!((SCORE_SCALE_MIN..=SCORE_SCALE_MAX).contains(&legacy_score));
}

#[test]
fn supported_fitting_model_strictly_beats_unsupported_higher_trending_model() {
    let ctx = OptimalRankContext::new(Some(GIB_40_8), 2, TEST_NOW_EPOCH_SECS);
    let supported = build_candidate(&SyntheticCandidate {
        repo_id: "org-a/supported-24B-4bit",
        params: 24_000_000_000,
        disk_bytes: 18 * BYTES_PER_GIB,
        trending: 40.0,
        likes: 200,
        downloads: 15_000,
        created_at: "2026-10-15T00:00:00Z",
        last_modified: "2026-11-20T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "dense_arch".to_owned(),
            bits: 4,
        },
    });
    let unsupported_hot = build_candidate(&SyntheticCandidate {
        repo_id: "org-b/unsupported-hot-24B-4bit",
        params: 24_000_000_000,
        disk_bytes: 18 * BYTES_PER_GIB,
        trending: 999.0,
        likes: 25_000,
        downloads: 20_000_000,
        created_at: "2026-12-01T00:00:00Z",
        last_modified: "2026-12-01T00:00:00Z",
        context_len: 262_144,
        compatibility: FlmCompatibilityVerdict::Unsupported {
            reason: "unsupported container".to_owned(),
        },
    });
    let mut list = vec![unsupported_hot, supported];
    rank_hub_models_optimal(&mut list, &ctx);
    assert_eq!(
        list.first().map(|m| m.repo_id.as_str()),
        Some("org-a/supported-24B-4bit")
    );
    let supported_rank = list.first().and_then(|m| m.optimal_rank);
    let unsupported_rank = list.get(1).and_then(|m| m.optimal_rank);
    assert!(supported_rank.is_some_and(|r| {
        (r.compatibility_multiplier - COMPAT_MULTIPLIER_SUPPORTED).abs() <= WEIGHT_SUM_EPSILON
    }));
    assert!(unsupported_rank.is_some_and(|r| {
        (r.compatibility_multiplier - COMPAT_MULTIPLIER_UNSUPPORTED).abs() <= WEIGHT_SUM_EPSILON
            && r.total_score <= SCORE_SCALE_MAX * COMPAT_MULTIPLIER_UNSUPPORTED + WEIGHT_SUM_EPSILON
    }));
}

#[test]
fn cluster_ram_budget_71_4_gib_prioritizes_fitting_128b_moe_over_oom_and_tiny() {
    let ctx = OptimalRankContext::new(Some(GIB_71_4), 6, TEST_NOW_EPOCH_SECS);
    let fitting_128b_moe = build_candidate(&SyntheticCandidate {
        repo_id: "org-a/cluster-128B-A12B-4bit",
        params: 128_000_000_000,
        disk_bytes: GIB_60, // ~84% of 71.4 GiB
        trending: 120.0,
        likes: 850,
        downloads: 90_000,
        created_at: "2026-11-20T00:00:00Z",
        last_modified: "2026-11-29T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "sparse_moe".to_owned(),
            bits: 4,
        },
    });
    let oom_320b_moe = build_candidate(&SyntheticCandidate {
        repo_id: "org-b/oversized-320B-A16B-4bit",
        params: 320_000_000_000,
        disk_bytes: GIB_180, // ~252% of 71.4 GiB (OOM)
        trending: 130.0,
        likes: 900,
        downloads: 110_000,
        created_at: "2026-11-20T00:00:00Z",
        last_modified: "2026-11-29T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "sparse_moe".to_owned(),
            bits: 4,
        },
    });
    let tiny_sub1b = build_candidate(&SyntheticCandidate {
        repo_id: "org-c/tiny-0.8B-4bit",
        params: 800_000_000,
        disk_bytes: GIB_HALF, // ~0.7% of 71.4 GiB
        trending: 130.0,
        likes: 900,
        downloads: 110_000,
        created_at: "2026-11-20T00:00:00Z",
        last_modified: "2026-11-29T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "dense_arch".to_owned(),
            bits: 4,
        },
    });

    let mut list = vec![oom_320b_moe, tiny_sub1b, fitting_128b_moe];
    rank_hub_models_optimal(&mut list, &ctx);
    assert_eq!(
        list.first().map(|m| m.repo_id.as_str()),
        Some("org-a/cluster-128B-A12B-4bit")
    );
    let fit_top = list
        .first()
        .and_then(|m| m.optimal_rank)
        .map_or(0.0, |r| r.fit_component);
    let fit_second = list
        .get(1)
        .and_then(|m| m.optimal_rank)
        .map_or(0.0, |r| r.fit_component);
    let fit_third = list
        .get(2)
        .and_then(|m| m.optimal_rank)
        .map_or(0.0, |r| r.fit_component);
    assert!((fit_top - FIT_PEAK_SCORE).abs() <= WEIGHT_SUM_EPSILON);
    assert!(
        fit_top > fit_second + 0.4,
        "top={fit_top}, second={fit_second}"
    );
    assert!(
        fit_top > fit_third + 0.4,
        "top={fit_top}, third={fit_third}"
    );
}

#[test]
fn parse_ram_budget_bytes_accepts_valid_and_rejects_malformed() -> Result<()> {
    assert_eq!(parse_ram_budget_bytes("40.8G")?, GIB_40_8);
    assert_eq!(parse_ram_budget_bytes("71.4G")?, GIB_71_4);
    assert_eq!(parse_ram_budget_bytes("16 GiB")?, 16 * BYTES_PER_GIB);
    assert_eq!(parse_ram_budget_bytes("512M")?, 512 * BYTES_PER_MIB);
    for invalid in [
        "",
        "   ",
        "0",
        "0G",
        "-8G",
        "40.8",
        "40.8X",
        "not-a-size",
        "NaN",
    ] {
        assert!(
            parse_ram_budget_bytes(invalid).is_err(),
            "expected invalid RAM budget '{invalid}' to fail loudly"
        );
    }
    Ok(())
}

#[test]
fn format_short_age_and_fit_labels_are_compact() {
    assert_eq!(
        format_short_age_from_epoch("2026-12-02T00:00:00Z", TEST_NOW_EPOCH_SECS).as_deref(),
        Some("today")
    );
    assert_eq!(
        format_short_age_from_epoch("2026-11-23T00:00:00Z", TEST_NOW_EPOCH_SECS).as_deref(),
        Some("9d")
    );
    assert_eq!(
        format_short_age_from_epoch("2026-09-01T00:00:00Z", TEST_NOW_EPOCH_SECS).as_deref(),
        Some("3mo")
    );
    assert_eq!(
        format_short_age_from_epoch("2025-11-01T00:00:00Z", TEST_NOW_EPOCH_SECS).as_deref(),
        Some("1y")
    );
    let fit_cand = build_candidate(&SyntheticCandidate {
        repo_id: "org-a/cluster-128B-A12B-4bit",
        params: 128_000_000_000,
        disk_bytes: GIB_60,
        trending: 100.0,
        likes: 100,
        downloads: 1_000,
        created_at: "2026-11-23T00:00:00Z",
        last_modified: "2026-11-23T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "sparse_moe".to_owned(),
            bits: 4,
        },
    });
    assert_eq!(
        format_compact_fit_label(&fit_cand, Some(GIB_71_4)),
        "84% fit"
    );
    assert_eq!(format_compact_fit_label(&fit_cand, None), "-");
}

#[test]
fn quantization_efficiency_tiers_match_bandwidth_expectations() {
    let mut base = build_candidate(&SyntheticCandidate {
        repo_id: "org-a/dense-27B",
        params: 27_000_000_000,
        disk_bytes: 16 * BYTES_PER_GIB,
        trending: 100.0,
        likes: 500,
        downloads: 50_000,
        created_at: "2026-11-25T00:00:00Z",
        last_modified: "2026-11-28T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::Supported {
            arch: "qwen3".to_owned(),
        },
    });

    base.quantization_hint = Some("Q4_K_M".to_owned());
    assert!(
        (compute_quantization_efficiency_score(&base) - QUANT_EFFICIENCY_3_TO_6_BIT).abs()
            <= WEIGHT_SUM_EPSILON
    );
    base.quantization_hint = Some("Q8_0".to_owned());
    assert!(
        (compute_quantization_efficiency_score(&base) - QUANT_EFFICIENCY_8_BIT).abs()
            <= WEIGHT_SUM_EPSILON
    );
    base.quantization_hint = Some("Q2_K".to_owned());
    assert!(
        (compute_quantization_efficiency_score(&base) - QUANT_EFFICIENCY_1_TO_2_BIT).abs()
            <= WEIGHT_SUM_EPSILON
    );
    base.quantization_hint = Some("BF16".to_owned());
    assert!(
        (compute_quantization_efficiency_score(&base) - QUANT_EFFICIENCY_UNQUANTIZED).abs()
            <= WEIGHT_SUM_EPSILON
    );
    base.quantization_hint = None;
    base.tags = vec!["gguf".to_owned()];
    assert!(
        (compute_quantization_efficiency_score(&base)
            - QUANT_EFFICIENCY_UNKNOWN_QUANTIZED_CONTAINER)
            .abs()
            <= WEIGHT_SUM_EPSILON
    );
}

#[test]
fn mobile_12gb_unified_os_reserve_ranks_edge0_8b_above_swapping_dense_models() {
    const GIB_12: u64 = 12 * BYTES_PER_GIB;
    const MEASURED_7_4_GIB: u64 = 7_945_689_497;
    let ctx_undiscounted = OptimalRankContext::new(Some(GIB_12), 1, TEST_NOW_EPOCH_SECS);

    let edge8 = build_candidate(&SyntheticCandidate {
        repo_id: "Edge0/Edge0-8B-A1B-preview",
        params: 8_000_000_000,
        disk_bytes: 4_510_000_000,
        trending: 120.0,
        likes: 800,
        downloads: 60_000,
        created_at: "2026-11-25T00:00:00Z",
        last_modified: "2026-11-29T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3_moe".to_owned(),
            bits: 4,
        },
    });
    let dense_6_8g = build_candidate(&SyntheticCandidate {
        repo_id: "org/Dense-12B-4bit",
        params: 12_000_000_000,
        disk_bytes: 6_800_000_000,
        trending: 120.0,
        likes: 800,
        downloads: 60_000,
        created_at: "2026-11-25T00:00:00Z",
        last_modified: "2026-11-29T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3".to_owned(),
            bits: 4,
        },
    });
    let dense_8_4g = build_candidate(&SyntheticCandidate {
        repo_id: "org/Dense-14B-4bit",
        params: 14_000_000_000,
        disk_bytes: 8_400_000_000,
        trending: 120.0,
        likes: 800,
        downloads: 60_000,
        created_at: "2026-11-25T00:00:00Z",
        last_modified: "2026-11-29T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3".to_owned(),
            bits: 4,
        },
    });

    let s_edge8 = score_model_optimal(&edge8, &ctx_undiscounted);
    let s_6_8g = score_model_optimal(&dense_6_8g, &ctx_undiscounted);
    let s_8_4g = score_model_optimal(&dense_8_4g, &ctx_undiscounted);
    assert!((s_edge8.fit_component - FIT_PEAK_SCORE).abs() <= WEIGHT_SUM_EPSILON);
    assert!(
        s_6_8g.fit_component < FIT_AT_CAPACITY_SCORE,
        "6.8 GB dense must incur over-budget penalty on 12 GiB phone, got {}",
        s_6_8g.fit_component
    );
    assert!(
        s_8_4g.fit_component < s_6_8g.fit_component,
        "8.4 GB dense ({}) must score lower fit than 6.8 GB dense ({})",
        s_8_4g.fit_component,
        s_6_8g.fit_component
    );
    assert!(format_compact_fit_label_for_context(&dense_6_8g, &ctx_undiscounted).contains("OOM"));
    assert!(format_compact_fit_label_for_context(&edge8, &ctx_undiscounted).contains("fit"));

    // Already-discounted measured MemAvailable (7.4 GiB of 12 GiB) must NOT be double-discounted!
    let ctx_measured = OptimalRankContext::new(Some(MEASURED_7_4_GIB), 1, TEST_NOW_EPOCH_SECS)
        .with_total_ram_bytes(Some(GIB_12));
    let s_edge8_measured = score_model_optimal(&edge8, &ctx_measured);
    assert!(
        (s_edge8_measured.fit_component - FIT_PEAK_SCORE).abs() <= WEIGHT_SUM_EPSILON,
        "measured 7.4 GiB MemAvailable must keep edge0-8b at peak fit, got {}",
        s_edge8_measured.fit_component
    );
}

#[test]
fn discrete_gpu_4gib_vram_pcie_gtt_cliff_ranks_vram_and_sparse_moe_above_oversized_dense() {
    const GIB_4: u64 = 4 * BYTES_PER_GIB;
    const GIB_250: u64 = 250 * BYTES_PER_GIB;
    let w6400_ctx = OptimalRankContext::new(Some(GIB_250), 1, TEST_NOW_EPOCH_SECS)
        .with_hardware(Some(GIB_250), Some(GIB_4));

    let qwen2b = build_candidate(&SyntheticCandidate {
        repo_id: "mlx-community/Qwen3.5-2B-MLX-4bit",
        params: 2_000_000_000,
        disk_bytes: 1_400_000_000,
        trending: 140.0,
        likes: 900,
        downloads: 100_000,
        created_at: "2026-11-24T00:00:00Z",
        last_modified: "2026-11-30T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3".to_owned(),
            bits: 4,
        },
    });
    let gemma_e2b = build_candidate(&SyntheticCandidate {
        repo_id: "mlx-community/gemma-4-e2b-it-4bit",
        params: 2_600_000_000,
        disk_bytes: 2_600_000_000,
        trending: 140.0,
        likes: 900,
        downloads: 100_000,
        created_at: "2026-11-24T00:00:00Z",
        last_modified: "2026-11-30T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "gemma4".to_owned(),
            bits: 4,
        },
    });
    let edge8 = build_candidate(&SyntheticCandidate {
        repo_id: "Edge0/Edge0-8B-A1B-preview",
        params: 8_000_000_000,
        disk_bytes: 4_510_000_000,
        trending: 140.0,
        likes: 900,
        downloads: 100_000,
        created_at: "2026-11-24T00:00:00Z",
        last_modified: "2026-11-30T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3_moe".to_owned(),
            bits: 4,
        },
    });
    let edge35 = build_candidate(&SyntheticCandidate {
        repo_id: "Edge0/Edge0-35B-A3B-preview",
        params: 35_000_000_000,
        disk_bytes: 19_250_000_000,
        trending: 140.0,
        likes: 900,
        downloads: 100_000,
        created_at: "2026-11-24T00:00:00Z",
        last_modified: "2026-11-30T00:00:00Z",
        context_len: 262_144,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3_moe".to_owned(),
            bits: 4,
        },
    });
    let mut edge120_strata = build_candidate(&SyntheticCandidate {
        repo_id: "Edge0/Edge0-120B-q3k",
        params: 120_000_000_000,
        disk_bytes: 56 * BYTES_PER_GIB,
        trending: 140.0,
        likes: 900,
        downloads: 100_000,
        created_at: "2026-11-24T00:00:00Z",
        last_modified: "2026-11-30T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3_moe".to_owned(),
            bits: 3,
        },
    });
    edge120_strata.tags.push("edge0".to_owned());
    edge120_strata.tags.push("gguf".to_owned());
    edge120_strata.tags.push("latent-moe".to_owned());
    let dense_32b = build_candidate(&SyntheticCandidate {
        repo_id: "Qwen/Qwen3-32B-MLX-4bit",
        params: 32_000_000_000,
        disk_bytes: 18_500_000_000,
        trending: 140.0,
        likes: 900,
        downloads: 100_000,
        created_at: "2026-11-24T00:00:00Z",
        last_modified: "2026-11-30T00:00:00Z",
        context_len: 131_072,
        compatibility: FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3".to_owned(),
            bits: 4,
        },
    });

    let r_qwen2b = score_model_optimal(&qwen2b, &w6400_ctx);
    let r_gemma_e2b = score_model_optimal(&gemma_e2b, &w6400_ctx);
    let r_edge8 = score_model_optimal(&edge8, &w6400_ctx);
    let r_edge35 = score_model_optimal(&edge35, &w6400_ctx);
    let r_edge120 = score_model_optimal(&edge120_strata, &w6400_ctx);
    let r_dense32 = score_model_optimal(&dense_32b, &w6400_ctx);

    assert!((r_qwen2b.fit_component - FIT_PEAK_SCORE).abs() <= WEIGHT_SUM_EPSILON);
    assert!((r_gemma_e2b.fit_component - FIT_PEAK_SCORE).abs() <= WEIGHT_SUM_EPSILON);
    assert!(
        r_edge8.fit_component > 0.85,
        "edge0-8b fit={}",
        r_edge8.fit_component
    );
    assert!(
        r_edge35.fit_component > 0.75,
        "edge0-35b fit={}",
        r_edge35.fit_component
    );
    assert!(
        r_edge120.fit_component > 0.72,
        "edge0-120b fit={}",
        r_edge120.fit_component
    );
    assert!(
        r_dense32.fit_component < 0.15,
        "oversized 32B dense over 4 GiB VRAM GTT cliff must be heavily penalized, got {}",
        r_dense32.fit_component
    );
    assert!(
        format_compact_fit_label_for_context(&dense_32b, &w6400_ctx).contains("GTT"),
        "oversized dense on small-VRAM discrete GPU should label GTT"
    );

    let mut list = vec![dense_32b, edge120_strata, edge35, edge8, gemma_e2b, qwen2b];
    rank_hub_models_optimal(&mut list, &w6400_ctx);
    assert_eq!(
        list.last().map(|m| m.repo_id.as_str()),
        Some("Qwen/Qwen3-32B-MLX-4bit"),
        "oversized GTT-spilled dense 32B must rank last behind VRAM-resident & sparse MoE models"
    );
}

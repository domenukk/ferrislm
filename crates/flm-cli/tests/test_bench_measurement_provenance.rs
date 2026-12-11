// verification-level: V8
//! Integration tests for `L79.C.2`: `MeasurementProvenanceRecord` (MPR),
//! `MeasuredHitRateDistribution` (`[p10, p50, p90]`), canonical §9.13.2 workloads,
//! §9.11.4/§9.11.5 publishing gates, and §9.13.4/§9.13.5 OS I/O cross-validation.
#![cfg(test)]

use flm_cli::{
    backend::BackendKind,
    cmd::bench::{
        BenchOptions, Dispersion, HardwareTarget, HitRateWorkload, MIN_COMPARATIVE_CLAIM_SAMPLES,
        MIN_PUBLISHED_DISPERSION_SAMPLES, MPR_SCHEMA_VERSION, Measured,
        MeasurementProvenanceRecord, SamplingPlan, Statistic, compute_dispersion,
        compute_hit_rate_distribution, record_residency_lookups, run_bench_with_options,
        try_compute_published_dispersion, validate_hit_rate_against_os_io,
        validate_lookup_denominator,
    },
};
use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExpertCount,
    ExpertLayout, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, MoeSpec,
    NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    RoutingSpec, SharedExpertSpec, SoftmaxTopKSpec,
};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::{
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use flm_stream::ResidencyManager;

fn make_quant(in_f: usize, out_f: usize, seed: u64) -> QuantLinear {
    let words = out_f.saturating_mul(in_f.div_euclid(8));
    let mut w_q = Vec::with_capacity(words);
    for idx in 0..words {
        let v = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(idx as u64 + 1);
        w_q.push((v >> 32) as u32);
    }
    let groups = out_f.saturating_mul(in_f.div_euclid(64));
    let scale_val = bytemuck::cast(0x3ca3u16);
    let bias_val = bytemuck::cast(0x0000u16);
    QuantLinear::new(
        in_f,
        out_f,
        64,
        w_q,
        vec![scale_val; groups],
        vec![bias_val; groups],
    )
}

fn build_synthetic_moe_model(
    ctx: std::sync::Arc<gpu_compute::vulkan::Context>,
    layers_count: usize,
    experts_per_layer: usize,
    top_k: usize,
) -> Model {
    const HIDDEN: usize = 64;
    const INTER: usize = 64;
    const VOCAB: usize = 128;

    let mut plans = Vec::with_capacity(layers_count);
    let mut layers = Vec::with_capacity(layers_count);

    for l in 0..layers_count {
        let plan = LayerPlan::new(
            LayerIdx::new(l),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Moe,
            CfgIdx::new(0),
        );
        plans.push(plan);
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: HIDDEN,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 10000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_quant(HIDDEN, HIDDEN, 10 + l as u64),
                k_proj: make_quant(HIDDEN, HIDDEN, 20 + l as u64),
                v_proj: make_quant(HIDDEN, HIDDEN, 30 + l as u64),
                o_proj: make_quant(HIDDEN, HIDDEN, 40 + l as u64),
                q_norm: None,
                k_norm: None,
            },
        );
        let mut experts = Vec::with_capacity(experts_per_layer);
        for e in 0..experts_per_layer {
            experts.push(ExpertBundle::new(
                e,
                make_quant(HIDDEN, INTER, 100 + e as u64),
                make_quant(HIDDEN, INTER, 200 + e as u64),
                make_quant(INTER, HIDDEN, 300 + e as u64),
            ));
        }
        let mut moe_block = MoeBlock::new(
            vec![0.01f32; experts_per_layer * HIDDEN],
            vec![0.0f32; experts_per_layer],
            make_quant(HIDDEN, INTER, 500),
            make_quant(HIDDEN, INTER, 501),
            make_quant(INTER, HIDDEN, 502),
            experts,
        )
        .expect("valid MoeBlock");
        moe_block.top_k = top_k;
        moe_block.is_softmax_routing = true;

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(HIDDEN),
            attention: AttentionModule::Gqa(gqa),
            post_self_attn_layernorm: None,
            post_attention_layernorm: RmsNorm::unity(HIDDEN),
            mlp: MlpModule::Moe(moe_block),
            post_feedforward_layernorm: None,
            prerouter: None,
        });
    }

    let spec = ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: VOCAB,
            hidden_size: HIDDEN,
            num_hidden_layers: layers_count,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(1),
            kv_heads: HeadCount::new(1),
            head_dim: HIDDEN,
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
            intermediate: INTER,
            shared: Some(SharedExpertSpec {
                intermediate: INTER,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers: plans.clone(),
        rope: RopeSpec {
            theta: 10000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    };

    let config = ModelConfig::from_spec(&spec);
    Model::new(
        ctx,
        config,
        plans,
        make_quant(HIDDEN, VOCAB, 9001),
        layers,
        RmsNorm::unity(HIDDEN),
        make_quant(HIDDEN, VOCAB, 9002),
    )
    .with_spec(spec)
}

#[test]
fn test_mpr_serialization_and_completeness_and_publishing_gates() {
    let tmp = tempfile::Builder::new()
        .prefix("flm_test_mpr_serde")
        .tempdir()
        .expect("create tempdir");
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 157_153,
        num_layers: 2,
        intermediate_size: 256,
        ..Default::default()
    };
    spec.create_in_dir(tmp.path()).expect("create tiny model");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(tmp.path(), spec.vocab_size)
        .expect("write tokenizer");

    let opts = BenchOptions {
        model_dir: tmp.path(),
        arch: None,
        tokens: 6,
        warmup_tokens: 0,
        profile_tokens: 1,
        drop_page_cache: false,
        prompt: Some("hi"),
        json_output: true,
        baseline_path: None,
        output_markdown: None,
        generate_baseline: None,
        community_json: None,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: Some(8),
        cold_cache: false,
        stream_mode: None,
        prefill_ondemand: false,
    };

    let report = run_bench_with_options(&opts).expect("run bench with options");
    assert_eq!(report.mpr.schema_version, MPR_SCHEMA_VERSION);
    assert!(
        report.mpr.is_complete(),
        "MPR must be complete; missing: {:?}",
        report.mpr.missing_fields()
    );
    assert_eq!(report.mpr.sampling.sample_count, 6);

    // Roundtrip JSON serialization of MPR
    let json = serde_json::to_string_pretty(&report.mpr).expect("serialize MPR");
    let decoded: MeasurementProvenanceRecord =
        serde_json::from_str(&json).expect("deserialize MPR");
    assert_eq!(decoded, report.mpr);

    // Dispersion computed over 6 samples passes validate_publishable when n == mpr.sampling.sample_count
    let disp_6 = try_compute_published_dispersion(&[0.2, 0.4, 0.5, 0.6, 0.7, 0.8])
        .expect("n=6 satisfies n >= 5");
    assert_eq!(disp_6.n, 6);
    assert!(report.mpr.validate_publishable(&disp_6, None).is_ok());

    // Rejection when number.dispersion.n != mpr.sampling.sample_count (§9.11.4)
    let disp_5 =
        try_compute_published_dispersion(&[0.2, 0.4, 0.5, 0.6, 0.7]).expect("n=5 satisfies n >= 5");
    let mismatch_err = report.mpr.validate_publishable(&disp_5, None);
    assert!(
        mismatch_err.is_err(),
        "must reject when number.dispersion.n (5) != mpr.sampling.sample_count (6)"
    );

    // Rejection when n < 5 (§9.11.5)
    let small_samples = [0.5, 0.6, 0.7, 0.8];
    assert!(
        try_compute_published_dispersion(&small_samples).is_err(),
        "try_compute_published_dispersion must reject n=4 < {MIN_PUBLISHED_DISPERSION_SAMPLES}"
    );
    let mut mpr_small = report.mpr.clone();
    mpr_small.sampling = SamplingPlan {
        warmup_count: 0,
        sample_count: 4,
        sample_unit: "decode-token".to_owned(),
        headline_statistic: Statistic::Median,
    };
    let raw_disp_4: Dispersion = compute_dispersion(&small_samples);
    assert!(
        mpr_small.validate_publishable(&raw_disp_4, None).is_err(),
        "validate_publishable must reject n=4 < {MIN_PUBLISHED_DISPERSION_SAMPLES}"
    );
    assert!(
        mpr_small
            .unpublishable_marker(None)
            .starts_with("[Single-sample, not publishable — MPR:")
    );
    assert_eq!(
        mpr_small.unpublishable_marker(Some(HardwareTarget::PhysicalGpu)),
        "[Pending Physical GPU Target]"
    );

    // Rejection for comparative claim when n < 20 (§9.11.5)
    assert!(
        report
            .mpr
            .validate_comparative_claim(&disp_6, &report.mpr, &disp_6)
            .is_err(),
        "comparative claim must reject n=6 < {MIN_COMPARATIVE_CLAIM_SAMPLES}"
    );
}

#[test]
fn test_measured_h_p10_p50_p90_distribution_and_workloads() {
    // 10 tokens with increasing hit rates from 0.0 to 0.9
    let deltas: Vec<(u64, u64)> = (0..10).map(|i| (i, 10 - i)).collect();
    let dist = compute_hit_rate_distribution(&deltas, false);
    assert_eq!(dist.n, 10);
    assert!(
        dist.p10 < dist.p50,
        "p10 ({}) < p50 ({})",
        dist.p10,
        dist.p50
    );
    assert!(
        dist.p50 < dist.p90,
        "p50 ({}) < p90 ({})",
        dist.p50,
        dist.p90
    );
    assert_eq!(dist.quantiles.len(), 3);
    assert!((dist.quantiles[0] - dist.p10).abs() < 1e-12);
    assert!((dist.quantiles[1] - dist.p50).abs() < 1e-12);
    assert!((dist.quantiles[2] - dist.p90).abs() < 1e-12);
    assert!((dist.median - dist.p50).abs() < 1e-12);
    assert!((dist.cumulative_h - 0.45).abs() < 1e-9);
    assert_eq!(dist.histogram_20.iter().sum::<u32>(), 10);
    assert!(dist.warmup_token_index.is_some());

    // Verify canonical §9.13.2 workload specs
    assert!(HitRateWorkload::W1ColdStart.requires_cold_pool());
    assert_eq!(HitRateWorkload::W1ColdStart.timed_tokens_per_turn(), 32);
    assert!(!HitRateWorkload::W2SteadyState.requires_cold_pool());
    assert_eq!(HitRateWorkload::W2SteadyState.warmup_tokens(), 32);
    assert_eq!(HitRateWorkload::W2SteadyState.timed_tokens_per_turn(), 200);
    assert_eq!(HitRateWorkload::W3LongContext.timed_tokens_per_turn(), 200);
    assert_eq!(HitRateWorkload::W4MultiTurn.turns(), 8);
}

#[test]
fn test_hit_rate_moves_with_slot_pool_size() {
    let Ok(ctx_raw) = gpu_compute::vulkan::Context::new() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan/Lavapipe context required for MoE residency test"
        );
        return;
    };
    let model = build_synthetic_moe_model(std::sync::Arc::new(ctx_raw), 4, 32, 4);

    // Same recurring working-set workload of 64 unique expert bundles across 4 layers (16 experts per layer)
    // With slots = 8, the pool thrashes on every token; with slots = 128, all 64 experts stay resident after pass 1.
    let run_workload_for_slots = |slots: usize| -> f64 {
        let mut residency = ResidencyManager::new(slots);
        let mut deltas = Vec::new();
        let mut prev_hits = 0u64;
        let mut prev_misses = 0u64;
        for step in 0..16usize {
            for layer in 0..4usize {
                let offset = match u32::try_from((step % 4) * 4).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let routed = [offset, offset + 1, offset + 2, offset + 3];
                record_residency_lookups(&model, &mut residency, LayerIdx::new(layer), &routed);
            }
            let m = residency.metrics();
            deltas.push((
                m.cache_hits.saturating_sub(prev_hits),
                m.cache_misses.saturating_sub(prev_misses),
            ));
            prev_hits = m.cache_hits;
            prev_misses = m.cache_misses;
        }
        let dist = compute_hit_rate_distribution(&deltas, false);
        dist.cumulative_h
    };

    let h_slots_8 = run_workload_for_slots(8);
    let h_slots_128 = run_workload_for_slots(128);
    assert!(
        h_slots_8 < h_slots_128,
        "expected h at slots=8 ({h_slots_8:.4}) to be strictly less than h at slots=128 ({h_slots_128:.4})"
    );
}

#[test]
fn test_lookup_denominator_matches_k_times_l_moe() {
    let Ok(ctx_raw) = gpu_compute::vulkan::Context::new() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan/Lavapipe context required for MoE residency test"
        );
        return;
    };
    let k = 8usize;
    let l_moe = 23usize;
    let decode_tokens = 5usize;
    let model = build_synthetic_moe_model(std::sync::Arc::new(ctx_raw), l_moe, 16, k);
    let mut residency = ResidencyManager::new(32);

    for step in 0..decode_tokens {
        for layer in 0..l_moe {
            let base = match u32::try_from((step + layer) % 8).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let k_u32 = match u32::try_from(k).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let routed: Vec<u32> = (0..k_u32).map(|i| base + i).collect();
            record_residency_lookups(&model, &mut residency, LayerIdx::new(layer), &routed);
        }
    }

    let m = residency.metrics();
    assert!(
        validate_lookup_denominator(m.cache_hits, m.cache_misses, k, l_moe, decode_tokens, 0)
            .is_ok(),
        "lookup denominator must equal k * L_moe * decode_tokens (184 * 5 = 920)"
    );
    assert_eq!(
        m.cache_hits + m.cache_misses,
        (k * l_moe * decode_tokens) as u64
    );

    // Perturbed denominator must be rejected
    assert!(
        validate_lookup_denominator(m.cache_hits + 1, m.cache_misses, k, l_moe, decode_tokens, 0)
            .is_err(),
        "perturbed lookup count must fail denominator validation"
    );
}

#[test]
fn test_bytes_loaded_matches_identity_within_tolerance() {
    let k = 8usize;
    let bundle_bytes = 1_327_104u64;
    let l_moe = 23usize;
    let decode_tokens = 10usize;
    let cumulative_h = 0.75f64;

    // Predicted bytes = (1 - 0.75) * 8 * 1_327_104 * 23 * 10 = 610_467_840 B
    let expected_bytes = 610_467_840u64;

    // 1. Reconciling software_bytes_loaded and cold-cache OS block-read counter passes
    let valid = validate_hit_rate_against_os_io(&flm_cli::cmd::bench::IoIdentityInput {
        cumulative_h,
        k,
        bundle_bytes,
        l_moe,
        decode_tokens,
        software_bytes_loaded: expected_bytes,
        os_read_bytes: Measured::Value(expected_bytes),
        ru_inblock_bytes: Measured::Value(expected_bytes),
        cold_cache: true,
        tolerance_fraction: 0.05,
    });
    assert!(valid.is_ok(), "matching counters must pass: {valid:?}");

    // 2. Rejection when software_bytes_loaded disagrees with (1 - h) * k * B * L_moe * tokens
    let bad_software = validate_hit_rate_against_os_io(&flm_cli::cmd::bench::IoIdentityInput {
        cumulative_h,
        k,
        bundle_bytes,
        l_moe,
        decode_tokens,
        software_bytes_loaded: expected_bytes.div_euclid(2),
        os_read_bytes: Measured::Value(expected_bytes),
        ru_inblock_bytes: Measured::Value(expected_bytes),
        cold_cache: true,
        tolerance_fraction: 0.05,
    });
    assert!(
        bad_software.is_err(),
        "diverging software_bytes_loaded must fail naming the residual"
    );

    // 3. Rejection when cold-cache run reports fake zero-disk streaming (OS read_bytes == 0 while misses > 0)
    let fake_zero_disk = validate_hit_rate_against_os_io(&flm_cli::cmd::bench::IoIdentityInput {
        cumulative_h,
        k,
        bundle_bytes,
        l_moe,
        decode_tokens,
        software_bytes_loaded: expected_bytes,
        os_read_bytes: Measured::Value(0),
        ru_inblock_bytes: Measured::Value(0),
        cold_cache: true,
        tolerance_fraction: 0.05,
    });
    assert!(
        fake_zero_disk.is_err(),
        "cold-cache run with OS block-read == 0 must be rejected"
    );

    // 4. Rejection when synthetic hit rate disagrees with OS block-read counter (e.g. h=0.95 vs heavy OS reads)
    let disagreed_os = validate_hit_rate_against_os_io(&flm_cli::cmd::bench::IoIdentityInput {
        cumulative_h,
        k,
        bundle_bytes,
        l_moe,
        decode_tokens,
        software_bytes_loaded: expected_bytes,
        os_read_bytes: Measured::Value(expected_bytes.div_euclid(4)),
        ru_inblock_bytes: Measured::Value(expected_bytes.div_euclid(4)),
        cold_cache: true,
        tolerance_fraction: 0.05,
    });
    assert!(
        disagreed_os.is_err(),
        "disagreement between synthetic hit rate prediction and OS block-read counter must be rejected"
    );
}

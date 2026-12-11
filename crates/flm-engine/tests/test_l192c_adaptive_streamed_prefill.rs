// verification-level: V5
//! End-to-end verification of `L192.C`:
//! 1. Strongly-typed `StreamedPrefillMode { Auto, WholeLayer, OnDemand }` and analytical crossover
//!    monotonicity (`expected_active_experts` + `should_use_ondemand_streamed_prefill`) across
//!    `8B` (`E=128, k=8`), `35B` (`E=256, k=4`), resident (`slots == total`), and explicit modes.
//! 2. GPU streamed-MoE prefill + multi-step decode parity across `Auto`, `OnDemand`, `WholeLayer`,
//!    and `Resident` (both with `--prerouter` and with `--no-prerouter`), asserting strictly fewer
//!    short-prompt expert bundle uploads under `Auto`/`OnDemand`, automatic long-prompt flip to
//!    `WholeLayer` CSR, zero mid-prefill prerouter head dispatches or prefetch ticket waste on
//!    tokens `0..M-2`, exact final-token `prev_token_topk_idx` seeding, and clean template slot
//!    restoration with zero warm pipeline compiles after multi-token prefill warm-up.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use flm_common::{DType, ExpertCount, GenerationConfig, MlpSpec, Shape};
use flm_engine::{
    Engine, PrefillChunkSize, SamplingOptions, StreamedPrefillMode, decode_step_native,
    device::DevicePreference, expected_active_experts, prefill_intermediate_chunk,
    prefill_prerouter_head_evals_total, prefill_with_streamed_mode,
    reset_prefill_prerouter_head_evals_total, reset_streamed_prefill_counters, sample_greedy,
    should_use_ondemand_streamed_prefill, state_machine::drivers::build_seeded_random_model,
    streamed_prefill_expert_uploads_total, streamed_prefill_ondemand_layers_total,
    streamed_prefill_whole_layer_layers_total,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{BatchedPrerouter, FeatureTopKMode, PrerouterHead, linear::Linear},
};
use flm_ops::kernels::EXPERT_HISTORY_EMPTY;
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_stream::{ExpertStore, StreamMode, StreamOptions};
use flm_testkit::{TinyModelSpec, gpu::serial_guard};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::ComputeDevice;

const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";

const EDGE0_8B_EXPERTS: usize = 128;
const EDGE0_8B_TOP_K: usize = 8;
const EDGE0_8B_MOE_LAYERS: usize = 23;
const EDGE0_8B_STREAMED_SLOTS: usize = 512;
const EDGE0_8B_TOTAL_EXPERTS: usize = EDGE0_8B_EXPERTS * EDGE0_8B_MOE_LAYERS;

const EDGE0_35B_EXPERTS: usize = 256;
const EDGE0_35B_TOP_K: usize = 4;
const EDGE0_35B_MOE_LAYERS: usize = 40;
const EDGE0_35B_STREAMED_SLOTS: usize = 640;
const EDGE0_35B_TOTAL_EXPERTS: usize = EDGE0_35B_EXPERTS * EDGE0_35B_MOE_LAYERS;

const BENCH_LONG_TOKENS: usize = 3271;
const MONOTONICITY_SCAN_MAX_M: usize = 4096;
const SHORT_CHAT_PROMPT_TOKENS: usize = 37;
const BENCH_SHORT_PROMPT_TOKENS: usize = 14;
const EXPECTED_ACTIVE_TOL: f64 = 1e-9;

const SEED_L192C: u64 = 0x192C_A5E0_CAFE_u64;
const SYNTH_NUM_LAYERS: usize = 4;
const SYNTH_FIRST_K_DENSE: usize = 1;
const SYNTH_MOE_LAYERS: u64 = 3;
const SYNTH_NUM_EXPERTS: usize = 16;
const SYNTH_TOP_K: usize = 2;
const SYNTH_HIDDEN_SIZE: usize = 64;
const SYNTH_INTERMEDIATE_SIZE: usize = 128;
const SYNTH_GROUP_SIZE: usize = 64;
const SYNTH_VOCAB_SIZE: usize = 128;
const SYNTH_PREROUTER_HIDDEN: usize = 16;
const SYNTH_STREAMED_SLOTS: usize = 18;
const SYNTH_RESIDENT_SLOTS: usize = SYNTH_NUM_EXPERTS * (SYNTH_NUM_LAYERS - SYNTH_FIRST_K_DENSE);
const NIBBLES_PER_U32: usize = 8;
const SHORT_PROMPT: [u32; 4] = [5, 17, 29, 41];
const MULTI_CHUNK_PROMPT: [u32; 10] = [3, 11, 19, 27, 35, 43, 51, 59, 67, 75];
const MULTI_CHUNK_SIZE: usize = 4;
const LONG_PROMPT_LEN: usize = 48;
const WARMUP_PROMPT: [u32; 6] = [2, 13, 31, 47, 61, 89];
const DECODE_STEPS: usize = 4;
const MAX_CSR_VS_WAVE_ABS_DIFF: f32 = 1e-2;
const MAX_CSR_VS_WAVE_REL_L2: f32 = 2e-3;

fn ratio(numer: usize, denom: usize) -> f64 {
    f64::from(u32::try_from(numer).expect("numer fits u32"))
        / f64::from(u32::try_from(denom).expect("denom fits u32"))
}

fn find_single_crossover(n_experts: usize, top_k: usize, resident_ratio: f64) -> usize {
    let mut first_whole_layer: Option<usize> = None;
    for m in 1..=MONOTONICITY_SCAN_MAX_M {
        let ondemand = should_use_ondemand_streamed_prefill(
            StreamedPrefillMode::Auto,
            m,
            n_experts,
            top_k,
            resident_ratio,
        );
        if let Some(cross) = first_whole_layer {
            assert!(
                !ondemand,
                "Auto crossover must be strictly monotone: flipped back to OnDemand at M={m} \
                 after WholeLayer at M={cross} (E={n_experts}, k={top_k}, r={resident_ratio})"
            );
        } else if !ondemand {
            first_whole_layer = Some(m);
        }
    }
    first_whole_layer.expect("streamed Auto mode must cross over to WholeLayer within scan window")
}

#[test]
fn test_l192c_streamed_prefill_mode_and_analytical_crossover_monotonicity() {
    assert_eq!(StreamedPrefillMode::default(), StreamedPrefillMode::Auto);
    assert_eq!(
        StreamedPrefillMode::from_ondemand_flag(false),
        StreamedPrefillMode::Auto
    );
    assert_eq!(
        StreamedPrefillMode::from_ondemand_flag(true),
        StreamedPrefillMode::OnDemand
    );
    for variant in [
        StreamedPrefillMode::Auto,
        StreamedPrefillMode::WholeLayer,
        StreamedPrefillMode::OnDemand,
    ] {
        let parsed: StreamedPrefillMode = variant
            .to_string()
            .parse()
            .expect("canonical StreamedPrefillMode string must parse");
        assert_eq!(parsed, variant);
    }
    match "invalid-mode".parse::<StreamedPrefillMode>() {
        Ok(unexpected) => panic!("invalid mode must reject, got {unexpected:?}"),
        Err(err) => assert!(err.to_string().contains("invalid streamed prefill mode")),
    }

    // Exact closed-form checks on `expected_active_experts`.
    assert!((expected_active_experts(0, EDGE0_8B_EXPERTS, EDGE0_8B_TOP_K)).abs() < f64::EPSILON);
    assert!((expected_active_experts(8, 0, EDGE0_8B_TOP_K)).abs() < f64::EPSILON);
    assert!((expected_active_experts(8, EDGE0_8B_EXPERTS, 0)).abs() < f64::EPSILON);
    assert!(
        (expected_active_experts(1, EDGE0_8B_EXPERTS, EDGE0_8B_TOP_K) - 8.0).abs()
            < EXPECTED_ACTIVE_TOL
    );
    assert!(
        (expected_active_experts(1, EDGE0_35B_EXPERTS, EDGE0_35B_TOP_K) - 4.0).abs()
            < EXPECTED_ACTIVE_TOL
    );
    let active_8b_m8 = expected_active_experts(8, EDGE0_8B_EXPERTS, EDGE0_8B_TOP_K);
    let exact_8b_m8 = 128.0 * (1.0 - (1.0 - 8.0 / 128.0_f64).powi(8));
    assert!((active_8b_m8 - exact_8b_m8).abs() < EXPECTED_ACTIVE_TOL);
    assert!(active_8b_m8 > 50.0 && active_8b_m8 < 53.0);

    let active_35b_m8 = expected_active_experts(8, EDGE0_35B_EXPERTS, EDGE0_35B_TOP_K);
    let exact_35b_m8 = 256.0 * (1.0 - (1.0 - 4.0 / 256.0_f64).powi(8));
    assert!((active_35b_m8 - exact_35b_m8).abs() < EXPECTED_ACTIVE_TOL);
    assert!(active_35b_m8 > 29.0 && active_35b_m8 < 32.0);

    let mut prev_active = 0.0_f64;
    for m in 1..=512 {
        let cur = expected_active_experts(m, EDGE0_35B_EXPERTS, EDGE0_35B_TOP_K);
        assert!(
            cur >= prev_active && cur <= 256.0,
            "expected_active_experts must be non-decreasing and <= E: m={m}, prev={prev_active}, cur={cur}"
        );
        prev_active = cur;
    }

    // 1. Edge0-8B streamed (`E = 128, k = 8, slots = 512 / 2944`).
    let r_8b = ratio(EDGE0_8B_STREAMED_SLOTS, EDGE0_8B_TOTAL_EXPERTS);
    let cross_8b = find_single_crossover(EDGE0_8B_EXPERTS, EDGE0_8B_TOP_K, r_8b);
    for short_m in [
        1,
        4,
        8,
        BENCH_SHORT_PROMPT_TOKENS,
        16,
        32,
        SHORT_CHAT_PROMPT_TOKENS,
    ] {
        assert!(
            should_use_ondemand_streamed_prefill(
                StreamedPrefillMode::Auto,
                short_m,
                EDGE0_8B_EXPERTS,
                EDGE0_8B_TOP_K,
                r_8b,
            ),
            "8B streamed M={short_m} must select OnDemand (crossover={cross_8b})"
        );
    }
    for long_m in [64, 128, 512, 2048, BENCH_LONG_TOKENS] {
        assert!(
            !should_use_ondemand_streamed_prefill(
                StreamedPrefillMode::Auto,
                long_m,
                EDGE0_8B_EXPERTS,
                EDGE0_8B_TOP_K,
                r_8b,
            ),
            "8B streamed M={long_m} must select WholeLayer CSR (crossover={cross_8b})"
        );
    }

    // 2. Edge0-35B streamed (`E = 256, k = 4, slots = 640 / 10240`).
    let r_35b = ratio(EDGE0_35B_STREAMED_SLOTS, EDGE0_35B_TOTAL_EXPERTS);
    let cross_35b = find_single_crossover(EDGE0_35B_EXPERTS, EDGE0_35B_TOP_K, r_35b);
    assert!(
        cross_35b > cross_8b,
        "sparser 35B (E=256, k=4) crossover ({cross_35b}) must exceed 8B (E=128, k=8) crossover ({cross_8b})"
    );
    for short_m in [
        1,
        4,
        8,
        BENCH_SHORT_PROMPT_TOKENS,
        16,
        SHORT_CHAT_PROMPT_TOKENS,
        64,
        128,
    ] {
        assert!(
            should_use_ondemand_streamed_prefill(
                StreamedPrefillMode::Auto,
                short_m,
                EDGE0_35B_EXPERTS,
                EDGE0_35B_TOP_K,
                r_35b,
            ),
            "35B streamed M={short_m} must select OnDemand (crossover={cross_35b})"
        );
    }
    for long_m in [256, 512, 2048, BENCH_LONG_TOKENS] {
        assert!(
            !should_use_ondemand_streamed_prefill(
                StreamedPrefillMode::Auto,
                long_m,
                EDGE0_35B_EXPERTS,
                EDGE0_35B_TOP_K,
                r_35b,
            ),
            "35B streamed M={long_m} must select WholeLayer CSR (crossover={cross_35b})"
        );
    }

    // 3. Residency-ratio monotonicity + full-residency (`slots == total`) behavior.
    let cross_cold = find_single_crossover(EDGE0_8B_EXPERTS, EDGE0_8B_TOP_K, 0.0);
    let cross_half = find_single_crossover(EDGE0_8B_EXPERTS, EDGE0_8B_TOP_K, 0.5);
    let cross_high = find_single_crossover(EDGE0_8B_EXPERTS, EDGE0_8B_TOP_K, 0.75);
    assert!(
        cross_cold <= cross_8b && cross_8b <= cross_half && cross_half <= cross_high,
        "crossover must grow monotonically with resident slot ratio: \
         cold={cross_cold}, s512={cross_8b}, half={cross_half}, high={cross_high}"
    );
    assert_eq!(
        find_single_crossover(EDGE0_8B_EXPERTS, EDGE0_8B_TOP_K, f64::NAN),
        cross_cold,
        "NaN resident_ratio must sanitize to 0.0"
    );
    for m in [1, 8, BENCH_SHORT_PROMPT_TOKENS, 64, 512, BENCH_LONG_TOKENS] {
        for mode in [
            StreamedPrefillMode::Auto,
            StreamedPrefillMode::WholeLayer,
            StreamedPrefillMode::OnDemand,
        ] {
            assert!(
                !should_use_ondemand_streamed_prefill(
                    mode,
                    m,
                    EDGE0_8B_EXPERTS,
                    EDGE0_8B_TOP_K,
                    1.0,
                ),
                "fully-resident (r=1.0) must select zero-I/O resident path for mode={mode:?}, M={m}"
            );
        }
        assert!(
            should_use_ondemand_streamed_prefill(
                StreamedPrefillMode::OnDemand,
                m,
                EDGE0_8B_EXPERTS,
                EDGE0_8B_TOP_K,
                r_8b,
            ),
            "explicit OnDemand must return true on streamed model at M={m}"
        );
        assert!(
            !should_use_ondemand_streamed_prefill(
                StreamedPrefillMode::WholeLayer,
                m,
                EDGE0_8B_EXPERTS,
                EDGE0_8B_TOP_K,
                r_8b,
            ),
            "explicit WholeLayer must return false on streamed model at M={m}"
        );
    }
}

fn build_synth_config() -> ModelConfig {
    let tiny = TinyModelSpec {
        num_layers: SYNTH_NUM_LAYERS,
        num_experts: SYNTH_NUM_EXPERTS,
        hidden_size: SYNTH_HIDDEN_SIZE,
        intermediate_size: SYNTH_INTERMEDIATE_SIZE,
        group_size: SYNTH_GROUP_SIZE,
        vocab_size: SYNTH_VOCAB_SIZE,
    };
    let mut spec = ModelConfig::from_json_str(&tiny.config_json_string())
        .expect("parse tiny config")
        .to_spec();
    for (idx, mlp_cfg) in spec.mlp_cfgs.iter_mut().enumerate() {
        if idx >= SYNTH_FIRST_K_DENSE
            && let MlpSpec::Moe(moe_spec) = mlp_cfg
        {
            moe_spec.top_k = ExpertCount::new(SYNTH_TOP_K);
        }
    }
    let mut cfg = ModelConfig::from_spec(&spec);
    cfg.num_experts = SYNTH_NUM_EXPERTS;
    cfg.num_experts_per_tok = SYNTH_TOP_K;
    cfg.n_group = 1;
    cfg.topk_group = 1;
    cfg.first_k_dense_replace = SYNTH_FIRST_K_DENSE;
    cfg
}

fn write_synth_expert_store(dir: &Path, model: &Model, cfg: &ModelConfig) -> Arc<ExpertStore> {
    let path = dir.join("l192c_experts.safetensors");
    let w_cols = cfg.hidden_size.div_euclid(NIBBLES_PER_U32);
    let g_cols = cfg.hidden_size.div_euclid(SYNTH_GROUP_SIZE);
    let down_words = cfg.moe_intermediate_size.div_euclid(NIBBLES_PER_U32);
    let down_groups = cfg.moe_intermediate_size.div_euclid(SYNTH_GROUP_SIZE);

    let mut declared = Vec::new();
    for (l_idx, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mlp, MlpModule::Moe(_)) {
            continue;
        }
        for (proj, rows, wc, gc) in [
            ("gate_proj", cfg.moe_intermediate_size, w_cols, g_cols),
            ("up_proj", cfg.moe_intermediate_size, w_cols, g_cols),
            ("down_proj", cfg.hidden_size, down_words, down_groups),
        ] {
            let stem = format!("model.layers.{l_idx}.mlp.experts.{proj}");
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.weight"),
                    DType::U32,
                    Shape::from([cfg.num_experts, rows, wc]),
                )
                .expect("declare weight"),
            );
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.scales"),
                    DType::BF16,
                    Shape::from([cfg.num_experts, rows, gc]),
                )
                .expect("declare scales"),
            );
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.biases"),
                    DType::BF16,
                    Shape::from([cfg.num_experts, rows, gc]),
                )
                .expect("declare biases"),
            );
        }
    }
    let mut writer =
        AtomicFileSafeTensorsWriter::create(&path, declared, BTreeMap::new()).expect("writer");
    for (l_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        for (p_idx, p_name) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let (mut w, mut s, mut b) = (Vec::new(), Vec::new(), Vec::new());
            for exp in &moe.experts {
                let proj = match p_idx {
                    0 => &exp.gate_proj,
                    1 => &exp.up_proj,
                    _ => &exp.down_proj,
                };
                w.extend_from_slice(bytemuck::cast_slice(proj.w_q.as_slice()));
                s.extend_from_slice(bytemuck::cast_slice(proj.scales.as_slice()));
                b.extend_from_slice(bytemuck::cast_slice(proj.biases.as_slice()));
            }
            let stem = format!("model.layers.{l_idx}.mlp.experts.{p_name}");
            writer
                .write_tensor(&format!("{stem}.weight"), &w)
                .expect("write weight");
            writer
                .write_tensor(&format!("{stem}.scales"), &s)
                .expect("write scales");
            writer
                .write_tensor(&format!("{stem}.biases"), &b)
                .expect("write biases");
        }
    }
    writer.finish().expect("finish safetensors");
    Arc::new(ExpertStore::open(&path).expect("open expert store"))
}

fn build_synth_prerouter_model(
    device: &Arc<dyn ComputeDevice>,
    dir: &Path,
) -> (ModelConfig, Arc<Model>) {
    let cfg = build_synth_config();
    let mut model = build_seeded_random_model(Arc::clone(device), &cfg, SEED_L192C);
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.norm_topk = true;
            moe.num_experts = SYNTH_NUM_EXPERTS;
            moe.top_k = SYNTH_TOP_K;
        }
    }
    let feat_dim = SYNTH_HIDDEN_SIZE + 2 * SYNTH_NUM_EXPERTS;
    for owner in 0..SYNTH_NUM_LAYERS.saturating_sub(1) {
        let bias: Vec<f32> = (0..SYNTH_NUM_EXPERTS)
            .map(|e| {
                let idx = u16::try_from((e + owner * 3) % SYNTH_NUM_EXPERTS).expect("idx fits u16");
                f32::from(idx) * 0.05
            })
            .collect();
        if let Some(layer) = model.layers.get_mut(owner) {
            layer.prerouter = Some(PrerouterHead::new(
                owner,
                Linear::new(
                    feat_dim,
                    SYNTH_NUM_EXPERTS,
                    vec![0.015_f32; SYNTH_NUM_EXPERTS * feat_dim],
                    Some(bias.clone()),
                ),
                Linear::new(
                    feat_dim,
                    SYNTH_PREROUTER_HIDDEN,
                    vec![0.02_f32; SYNTH_PREROUTER_HIDDEN * feat_dim],
                    None,
                ),
                Linear::new(
                    SYNTH_PREROUTER_HIDDEN,
                    SYNTH_NUM_EXPERTS,
                    vec![0.01_f32; SYNTH_NUM_EXPERTS * SYNTH_PREROUTER_HIDDEN],
                    Some(bias),
                ),
                FeatureTopKMode::Executed,
            ));
        }
    }
    let head_refs = model
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.prerouter.as_ref().map(|h| (i, h)));
    model.batched_prerouter = Some(BatchedPrerouter::from_head_refs(head_refs));
    model.expert_store = Some(write_synth_expert_store(dir, &model, &cfg));
    (cfg, Arc::new(model))
}

fn build_streamed_engine(
    model: &Arc<Model>,
    tok: &Arc<dyn Tokenizer>,
    slots: usize,
    mode: StreamedPrefillMode,
    no_prerouter: bool,
) -> Engine {
    let mut opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 1,
        prefill_whole_layer: true,
        warm_on_start: false,
        io_threads: 2,
        ..StreamOptions::default()
    };
    opts.set_explicit_slots(slots);
    let mut engine = Engine::with_stream_options(
        Arc::clone(model),
        Arc::clone(tok),
        GenerationConfig::default(),
        opts,
    )
    .expect("build streamed engine")
    .with_streamed_prefill_mode(mode);
    if no_prerouter {
        engine.disable_prerouter();
    }
    engine
}

struct PrefillDecodeRun {
    logits: Vec<f32>,
    generated: Vec<u32>,
    ondemand_layers: u64,
    whole_layer_layers: u64,
    expert_uploads: u64,
    prerouter_evals: u64,
}

fn run_prefill_and_greedy_decode(
    engine: &Engine,
    prompt: &[u32],
    decode_steps: usize,
) -> PrefillDecodeRun {
    let mut state = engine.create_session().expect("create session");
    state.set_sampling_options(SamplingOptions::greedy());
    state.set_cpu_logits_required(true);
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];

    reset_streamed_prefill_counters();
    reset_prefill_prerouter_head_evals_total();
    engine
        .prefill(prompt, &mut state, None, &mut logits)
        .expect("engine prefill");
    let prefill_logits = logits.clone();
    let ondemand_layers = streamed_prefill_ondemand_layers_total();
    let whole_layer_layers = streamed_prefill_whole_layer_layers_total();
    let expert_uploads = streamed_prefill_expert_uploads_total();
    let prerouter_evals = prefill_prerouter_head_evals_total();

    let mut generated = Vec::with_capacity(decode_steps);
    let mut next_tok = sample_greedy(&logits).expect("greedy sample token 0");
    generated.push(next_tok);
    for _ in 1..decode_steps {
        decode_step_native(&engine.model, next_tok, &mut state, &mut logits).expect("decode step");
        next_tok = sample_greedy(&logits).expect("greedy sample next token");
        generated.push(next_tok);
    }

    PrefillDecodeRun {
        logits: prefill_logits,
        generated,
        ondemand_layers,
        whole_layer_layers,
        expert_uploads,
        prerouter_evals,
    }
}

fn assert_logits_close(lhs: &[f32], rhs: &[f32], max_abs_tol: f32, rel_l2_tol: f32, label: &str) {
    assert_eq!(lhs.len(), rhs.len(), "{label}: logits length mismatch");
    let mut max_abs = 0.0_f32;
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite logit");
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += f64::from(a - b) * f64::from(a - b);
        ref_sq += f64::from(b) * f64::from(b);
    }
    let rel_l2 = diff_sq.sqrt() / ref_sq.sqrt().max(1e-12);
    assert!(
        max_abs <= max_abs_tol && rel_l2 <= f64::from(rel_l2_tol),
        "{label}: max_abs={max_abs} (tol {max_abs_tol}), rel_l2={rel_l2} (tol {rel_l2_tol})"
    );
}

fn select_test_gpu_device() -> Option<Arc<dyn ComputeDevice>> {
    let require_gpu =
        std::env::var(ENV_REQUIRE_GPU).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    match flm_engine::device::select_compute_device(DevicePreference::Vulkan) {
        Ok(dev) if dev.name() != "cpu" => Some(dev),
        Ok(_) => {
            assert!(
                !require_gpu,
                "{ENV_REQUIRE_GPU}=1 set but DevicePreference::Vulkan returned CPU"
            );
            None
        }
        Err(vk_err) => match flm_engine::device::select_compute_device(DevicePreference::Wgpu) {
            Ok(dev) if dev.name() != "cpu" => Some(dev),
            Ok(_) => {
                assert!(
                    !require_gpu,
                    "{ENV_REQUIRE_GPU}=1 set but Vulkan ({vk_err}) and Wgpu returned CPU"
                );
                None
            }
            Err(wgpu_err) => {
                assert!(
                    !require_gpu,
                    "{ENV_REQUIRE_GPU}=1 set but Vulkan ({vk_err}) and Wgpu ({wgpu_err}) failed"
                );
                None
            }
        },
    }
}

fn verify_boundary_only_multichunk_prerouter_and_warmup_reset(
    model: &Arc<Model>,
    tok: &Arc<dyn Tokenizer>,
    cfg: &ModelConfig,
    pristine_short_logits: &[f32],
) {
    let engine = build_streamed_engine(
        model,
        tok,
        SYNTH_STREAMED_SLOTS,
        StreamedPrefillMode::Auto,
        false,
    );
    let mut state = engine.create_session().expect("multichunk session");
    state
        .ensure_gpu_capacity(model, MULTI_CHUNK_PROMPT.len())
        .expect("ensure gpu");
    let chunk_sz = PrefillChunkSize::new(MULTI_CHUNK_SIZE).expect("chunk size");

    // Non-final chunks covering tokens `0..8` (`0..M-2`) must record ZERO prerouter head evals
    // and ZERO speculative prefetch tickets.
    reset_prefill_prerouter_head_evals_total();
    for mid_chunk in [&MULTI_CHUNK_PROMPT[..4], &MULTI_CHUNK_PROMPT[4..8]] {
        prefill_intermediate_chunk(model, mid_chunk, &mut state, Some(chunk_sz))
            .expect("intermediate prefill chunk");
        let lookahead_tickets: usize = flm_engine::prefill::gpu_batched::last_gpu_prefill_trace()
            .iter()
            .filter_map(|ev| match ev {
                flm_engine::prefill::gpu_batched::GpuPrefillTraceEvent::CrossLayerLookaheadTicketsSubmitted {
                    tickets_submitted,
                    ..
                } => Some(*tickets_submitted),
                _ => None,
            })
            .sum();
        assert_eq!(
            lookahead_tickets, 0,
            "intermediate prefill tokens 0..M-2 must submit 0 prerouter lookahead tickets"
        );
    }
    assert_eq!(
        prefill_prerouter_head_evals_total(),
        0,
        "intermediate prefill tokens 0..M-2 must record 0 prerouter head dispatches"
    );
    assert!(
        !state.is_prerouter_staged(),
        "intermediate prefill chunks must not stage prerouter predictions"
    );
    for consumer in 1..SYNTH_NUM_LAYERS {
        assert!(
            state.predicted_experts_for_layer(consumer).is_none(),
            "consumer layer {consumer} must have no staged prerouter tickets on tokens 0..M-2"
        );
    }
    assert_eq!(
        state
            .coordinator()
            .expect("coordinator")
            .residency()
            .metrics()
            .prefetch_hits,
        0,
        "intermediate prefill chunks must have 0 prerouter prefetch ticket hits"
    );

    // Final boundary chunk `[8..10]` evaluates each owner head (`0, 1, 2`) strictly once at `M - 1`
    // and seeds `gpu.prev_token_topk_idx` with final prompt token `M - 1`'s routed top-k indices.
    let mut final_logits = vec![0.0_f32; cfg.vocab_size];
    prefill_with_streamed_mode(
        model,
        &MULTI_CHUNK_PROMPT[8..],
        &mut state,
        Some(chunk_sz),
        StreamedPrefillMode::Auto,
        &mut final_logits,
    )
    .expect("final chunk");
    let expected_heads = u64::try_from(SYNTH_NUM_LAYERS - 1).expect("heads u64");
    assert_eq!(
        prefill_prerouter_head_evals_total(),
        expected_heads,
        "final chunk must evaluate each owner head strictly once at boundary token M-1"
    );
    assert!(
        state.is_prerouter_staged(),
        "prerouter must be staged for decode step 0 after boundary token M-1"
    );
    for consumer in 1..SYNTH_NUM_LAYERS {
        let staged = state
            .predicted_experts_for_layer(consumer)
            .expect("consumer layer must have staged decode-step-0 predictions");
        assert_eq!(staged.len(), SYNTH_TOP_K);
    }
    let gpu = state.gpu_state.as_ref().expect("gpu state attached");
    let prev_topk_gpu = gpu
        .prev_token_topk_idx
        .read()
        .expect("read prev_token_topk_idx");
    for moe_layer in SYNTH_FIRST_K_DENSE..SYNTH_NUM_LAYERS {
        let gpu_slice = &prev_topk_gpu[moe_layer * SYNTH_TOP_K..(moe_layer + 1) * SYNTH_TOP_K];
        let host_slice = state.model_state.prev_topk[moe_layer]
            .as_ref()
            .expect("host prev_topk recorded for final token");
        let gpu_as_usize: Vec<usize> = gpu_slice
            .iter()
            .map(|&v| {
                assert_ne!(
                    v, EXPERT_HISTORY_EMPTY,
                    "layer {moe_layer} prev_token_topk_idx must be seeded from token M-1"
                );
                usize::try_from(v).expect("usize")
            })
            .collect();
        assert_eq!(
            gpu_as_usize, *host_slice,
            "gpu.prev_token_topk_idx[{moe_layer}] must match final prompt token M-1 routing"
        );
    }

    // Template reset + zero warm pipeline compiles after untimed multi-token prefill warm-up
    // (tested across both `OnDemand` and `WholeLayer` warm-up modes on fresh engines).
    for warmup_mode in [
        StreamedPrefillMode::OnDemand,
        StreamedPrefillMode::WholeLayer,
    ] {
        let warm_engine = build_streamed_engine(
            model,
            tok,
            SYNTH_STREAMED_SLOTS,
            StreamedPrefillMode::Auto,
            false,
        );
        let mut warmed_state = warm_engine.create_session().expect("warmed session");
        let mut warm_logits = vec![0.0_f32; cfg.vocab_size];
        prefill_with_streamed_mode(
            model,
            &WARMUP_PROMPT,
            &mut warmed_state,
            None,
            warmup_mode,
            &mut warm_logits,
        )
        .expect("untimed multi-token warmup");
        let restored = warm_engine
            .reset_session_and_residency_to_template(&mut warmed_state)
            .expect("restore template residency");
        assert!(
            restored > 0,
            "warmup_mode={warmup_mode:?} must detect and restore displaced template slots"
        );
        assert_eq!(warmed_state.step, 0);
        assert_eq!(warmed_state.token_history, Vec::<u32>::new());
        let coord_metrics = warmed_state
            .coordinator()
            .expect("coordinator")
            .residency()
            .metrics();
        assert_eq!(coord_metrics.cache_hits, 0);
        assert_eq!(coord_metrics.cache_misses, 0);

        let compiles_before = model.context.compile_count();
        warm_engine
            .prefill(&SHORT_PROMPT, &mut warmed_state, None, &mut warm_logits)
            .expect("timed post-warmup prefill");
        let compiles_after = model.context.compile_count();
        assert_eq!(
            compiles_after.saturating_sub(compiles_before),
            0,
            "timed prefill after {warmup_mode:?} warm-up must incur 0 warm pipeline compiles"
        );
        assert_eq!(
            warm_logits.as_slice(),
            pristine_short_logits,
            "post-{warmup_mode:?}-warmup reset session must match pristine logits bit-for-bit"
        );
    }
}

#[test]
fn test_l192c_gpu_streamed_prefill_modes_parity_uploads_and_boundary_prerouter() {
    let _guard = serial_guard();
    let Some(device) = select_test_gpu_device() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let (cfg, model) = build_synth_prerouter_model(&device, tmp.path());
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

    let resident_engine = build_streamed_engine(
        &model,
        &tok,
        SYNTH_RESIDENT_SLOTS,
        StreamedPrefillMode::Auto,
        false,
    );
    assert!(resident_engine.is_fully_resident());
    let res_short = run_prefill_and_greedy_decode(&resident_engine, &SHORT_PROMPT, DECODE_STEPS);

    // 1. Short prompt WITH `--prerouter`: `Auto` selects `OnDemand` with strictly fewer uploads
    //    than `WholeLayer`, exact greedy token parity across all modes, and boundary-only prerouter.
    let auto_pr = build_streamed_engine(
        &model,
        &tok,
        SYNTH_STREAMED_SLOTS,
        StreamedPrefillMode::Auto,
        false,
    );
    let ondemand_pr = build_streamed_engine(
        &model,
        &tok,
        SYNTH_STREAMED_SLOTS,
        StreamedPrefillMode::Auto,
        false,
    )
    .with_prefill_ondemand(true);
    assert_eq!(
        ondemand_pr.streamed_prefill_mode(),
        StreamedPrefillMode::OnDemand
    );
    let whole_pr = build_streamed_engine(
        &model,
        &tok,
        SYNTH_STREAMED_SLOTS,
        StreamedPrefillMode::WholeLayer,
        false,
    );

    let r_auto_pr = run_prefill_and_greedy_decode(&auto_pr, &SHORT_PROMPT, DECODE_STEPS);
    let r_ondemand_pr = run_prefill_and_greedy_decode(&ondemand_pr, &SHORT_PROMPT, DECODE_STEPS);
    let r_whole_pr = run_prefill_and_greedy_decode(&whole_pr, &SHORT_PROMPT, DECODE_STEPS);

    assert_eq!(r_auto_pr.ondemand_layers, SYNTH_MOE_LAYERS);
    assert_eq!(r_auto_pr.whole_layer_layers, 0);
    assert_eq!(r_ondemand_pr.ondemand_layers, SYNTH_MOE_LAYERS);
    assert_eq!(r_whole_pr.whole_layer_layers, SYNTH_MOE_LAYERS);
    assert_eq!(r_whole_pr.ondemand_layers, 0);
    assert_eq!(r_auto_pr.expert_uploads, r_ondemand_pr.expert_uploads);
    assert!(
        r_auto_pr.expert_uploads < r_whole_pr.expert_uploads,
        "Auto/OnDemand must upload strictly fewer experts than WholeLayer on short prompt: \
         auto={} vs whole_layer={}",
        r_auto_pr.expert_uploads,
        r_whole_pr.expert_uploads
    );
    let expected_heads = u64::try_from(SYNTH_NUM_LAYERS - 1).expect("heads u64");
    assert_eq!(r_auto_pr.prerouter_evals, expected_heads);
    assert_eq!(r_whole_pr.prerouter_evals, expected_heads);

    assert_eq!(
        r_auto_pr.logits, r_ondemand_pr.logits,
        "Auto and OnDemand logits must be bit-identical on short streamed prompt"
    );
    assert_logits_close(
        &r_auto_pr.logits,
        &res_short.logits,
        MAX_CSR_VS_WAVE_ABS_DIFF,
        MAX_CSR_VS_WAVE_REL_L2,
        "Auto(pr) vs Resident short",
    );
    assert_logits_close(
        &r_whole_pr.logits,
        &res_short.logits,
        MAX_CSR_VS_WAVE_ABS_DIFF,
        MAX_CSR_VS_WAVE_REL_L2,
        "WholeLayer(pr) vs Resident short",
    );
    assert_eq!(r_auto_pr.generated, res_short.generated);
    assert_eq!(r_ondemand_pr.generated, res_short.generated);
    assert_eq!(r_whole_pr.generated, res_short.generated);

    // 2. Short prompt WITHOUT prerouter (`--no-prerouter`): 0 prerouter dispatches + exact parity.
    let auto_nopr = build_streamed_engine(
        &model,
        &tok,
        SYNTH_STREAMED_SLOTS,
        StreamedPrefillMode::Auto,
        true,
    );
    let whole_nopr = build_streamed_engine(
        &model,
        &tok,
        SYNTH_STREAMED_SLOTS,
        StreamedPrefillMode::WholeLayer,
        true,
    );
    let r_auto_nopr = run_prefill_and_greedy_decode(&auto_nopr, &SHORT_PROMPT, DECODE_STEPS);
    let r_whole_nopr = run_prefill_and_greedy_decode(&whole_nopr, &SHORT_PROMPT, DECODE_STEPS);
    assert_eq!(
        r_auto_nopr.prerouter_evals, 0,
        "--no-prerouter must execute 0 prerouter head evaluations during prefill"
    );
    assert_eq!(r_whole_nopr.prerouter_evals, 0);
    assert_eq!(r_auto_nopr.logits, r_auto_pr.logits);
    assert_eq!(r_whole_nopr.logits, r_whole_pr.logits);
    assert_eq!(r_auto_nopr.generated, res_short.generated);
    assert_eq!(r_whole_nopr.generated, res_short.generated);

    // 3. Long prompt (`M = 48 > crossover`): `Auto` flips to `WholeLayer` CSR while explicit
    //    `OnDemand` overrides back to on-demand waves, both matching `Resident`.
    let long_prompt: Vec<u32> = (0..LONG_PROMPT_LEN)
        .map(|i| u32::try_from((i * 7 + 3) % cfg.vocab_size).expect("tok u32"))
        .collect();
    let res_long = run_prefill_and_greedy_decode(&resident_engine, &long_prompt, DECODE_STEPS);
    let auto_long = run_prefill_and_greedy_decode(
        &build_streamed_engine(
            &model,
            &tok,
            SYNTH_STREAMED_SLOTS,
            StreamedPrefillMode::Auto,
            false,
        ),
        &long_prompt,
        DECODE_STEPS,
    );
    let whole_long = run_prefill_and_greedy_decode(
        &build_streamed_engine(
            &model,
            &tok,
            SYNTH_STREAMED_SLOTS,
            StreamedPrefillMode::WholeLayer,
            false,
        ),
        &long_prompt,
        DECODE_STEPS,
    );
    let ondemand_long = run_prefill_and_greedy_decode(
        &build_streamed_engine(
            &model,
            &tok,
            SYNTH_STREAMED_SLOTS,
            StreamedPrefillMode::OnDemand,
            false,
        ),
        &long_prompt,
        DECODE_STEPS,
    );
    assert_eq!(
        auto_long.whole_layer_layers, SYNTH_MOE_LAYERS,
        "Auto must flip to WholeLayer CSR above crossover (M={LONG_PROMPT_LEN})"
    );
    assert_eq!(auto_long.ondemand_layers, 0);
    assert_eq!(ondemand_long.ondemand_layers, SYNTH_MOE_LAYERS);
    assert_eq!(auto_long.prerouter_evals, expected_heads);
    assert_eq!(auto_long.logits, whole_long.logits);
    assert_logits_close(
        &auto_long.logits,
        &res_long.logits,
        MAX_CSR_VS_WAVE_ABS_DIFF,
        MAX_CSR_VS_WAVE_REL_L2,
        "Auto long vs Resident long",
    );
    assert_logits_close(
        &ondemand_long.logits,
        &res_long.logits,
        MAX_CSR_VS_WAVE_ABS_DIFF,
        MAX_CSR_VS_WAVE_REL_L2,
        "OnDemand long vs Resident long",
    );
    assert_eq!(auto_long.generated, res_long.generated);
    assert_eq!(whole_long.generated, res_long.generated);
    assert_eq!(ondemand_long.generated, res_long.generated);

    // 4. Multi-chunk boundary-only prerouter + `prev_token_topk_idx` + warm-up template reset.
    verify_boundary_only_multichunk_prerouter_and_warmup_reset(
        &model,
        &tok,
        &cfg,
        &r_auto_pr.logits,
    );
}

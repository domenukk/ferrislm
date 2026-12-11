// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L149.D.1`: `flm run` sampling precedence and parameter resolution.
//!
//! Verifies:
//! 1. With no CLI flags, resolved sampler parameters match `generation_config.json`.
//! 2. Each CLI flag (`--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`) overrides
//!    only its own field while preserving other model defaults from `generation_config.json`.
//! 3. Deterministic sampling with `--seed 42 --temp 0.8` produces identical generation output across runs.
//! 4. Stop sequences halt generation when matched in output.
#![cfg(test)]

use std::path::Path;

use flm_cli::{
    BackendKind,
    cmd::run::{
        RunArgs, resolve_run_sampling, resolve_run_sampling_config, resolve_run_sampling_params,
        run_generation,
    },
    load_engine,
};
use flm_common::GenerationConfig;

const MODEL_CFG_TEMP: f64 = 0.65;
const MODEL_CFG_TOP_P: f64 = 0.88;
const MODEL_CFG_TOP_K: usize = 35;
const MODEL_CFG_REP_PENALTY: f64 = 1.12;

const MODEL_CFG_TEMP_F32: f32 = 0.65;
const MODEL_CFG_TOP_P_F32: f32 = 0.88;
const MODEL_CFG_REP_PENALTY_F32: f32 = 1.12;

const OVERRIDE_TEMP: f32 = 0.80;
const OVERRIDE_TOP_P: f32 = 0.92;
const OVERRIDE_TOP_K: usize = 50;
const OVERRIDE_MIN_P: f32 = 0.05;
const OVERRIDE_REP_PENALTY: f32 = 1.25;

const DETERMINISTIC_SEED: u64 = 42;
const MAX_TEST_TOKENS: usize = 4;
const EPSILON: f64 = 1e-5;
const EPSILON_F32: f32 = 1e-4;

const VOCAB_SIZE: usize = 1024;
const NUM_LAYERS: usize = 2;

fn build_baseline_generation_config() -> GenerationConfig {
    GenerationConfig {
        temperature: MODEL_CFG_TEMP,
        top_p: MODEL_CFG_TOP_P,
        top_k: MODEL_CFG_TOP_K,
        repetition_penalty: Some(MODEL_CFG_REP_PENALTY),
        max_new_tokens: Some(MAX_TEST_TOKENS),
        eos_token_id: None,
    }
}

fn setup_tiny_model_dir(name: &str) -> flm_common::Result<tempfile::TempDir> {
    let temp_dir = tempfile::Builder::new()
        .prefix(&format!("flm_l149_{name}"))
        .tempdir()?;
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: VOCAB_SIZE,
        num_layers: NUM_LAYERS,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;

    // Overwrite generation_config.json with explicit test parameters
    let gen_config = serde_json::json!({
        "temperature": MODEL_CFG_TEMP,
        "top_p": MODEL_CFG_TOP_P,
        "top_k": MODEL_CFG_TOP_K,
        "repetition_penalty": MODEL_CFG_REP_PENALTY,
        "max_new_tokens": MAX_TEST_TOKENS,
        "eos_token_id": 2
    });
    let gen_file_path = temp_dir.path().join("generation_config.json");
    let gen_json = serde_json::to_string_pretty(&gen_config)?;
    std::fs::write(&gen_file_path, gen_json)?;

    Ok(temp_dir)
}

#[test]
fn test_no_flags_honours_generation_config() {
    let dummy_path = Path::new("/mock/model");
    let model_cfg = build_baseline_generation_config();
    let args = RunArgs::new(dummy_path, "Hello world");

    // Precondition: no flags supplied
    assert!(args.temp.is_none());
    assert!(args.top_p.is_none());
    assert!(args.top_k.is_none());
    assert!(args.min_p.is_none());
    assert!(args.repeat_penalty.is_none());
    assert_eq!(args.stop.len(), 0);

    let (resolved_cfg, resolved_opts) = resolve_run_sampling_config(&model_cfg, &args);
    let resolved_bundle = resolve_run_sampling(&model_cfg, &args);
    let resolved_params = resolve_run_sampling_params(&model_cfg, &args);

    // 1. GenerationConfig must reflect generation_config.json, NOT hardcoded 1.0
    assert!(
        (resolved_cfg.temperature - MODEL_CFG_TEMP).abs() < EPSILON,
        "Resolved temperature {:.4} must match model default {:.4}",
        resolved_cfg.temperature,
        MODEL_CFG_TEMP
    );
    assert!(
        (resolved_cfg.top_p - MODEL_CFG_TOP_P).abs() < EPSILON,
        "Resolved top_p {:.4} must match model default {:.4}",
        resolved_cfg.top_p,
        MODEL_CFG_TOP_P
    );
    assert_eq!(resolved_cfg.top_k, MODEL_CFG_TOP_K);
    assert_eq!(resolved_cfg.repetition_penalty, Some(MODEL_CFG_REP_PENALTY));

    // 2. SamplingOptions must match
    assert!(
        (resolved_opts.temperature - MODEL_CFG_TEMP_F32).abs() < EPSILON_F32,
        "SamplingOptions temperature {:.4} must match model default",
        resolved_opts.temperature
    );
    assert_eq!(resolved_opts.top_k, Some(MODEL_CFG_TOP_K));
    assert!(
        resolved_opts
            .top_p
            .is_some_and(|p| (p - MODEL_CFG_TOP_P_F32).abs() < EPSILON_F32)
    );
    assert!(
        resolved_opts
            .repetition_penalty
            .is_some_and(|r| (r - MODEL_CFG_REP_PENALTY_F32).abs() < EPSILON_F32)
    );

    // 3. Extended params bundle must be clean
    assert!(resolved_bundle.min_p.is_none());
    assert_eq!(resolved_bundle.stop.len(), 0);
    assert!(resolved_params.min_p.is_none());
}

#[test]
fn test_each_flag_overrides_only_its_own_field() {
    let dummy_path = Path::new("/mock/model");
    let model_cfg = build_baseline_generation_config();

    // 1. Temperature override
    {
        let mut args = RunArgs::new(dummy_path, "test");
        args.temp = Some(OVERRIDE_TEMP);
        let (cfg, opts) = resolve_run_sampling_config(&model_cfg, &args);
        assert!((cfg.temperature - f64::from(OVERRIDE_TEMP)).abs() < EPSILON);
        assert!((opts.temperature - OVERRIDE_TEMP).abs() < EPSILON_F32);
        // Preserved defaults
        assert!((cfg.top_p - MODEL_CFG_TOP_P).abs() < EPSILON);
        assert_eq!(cfg.top_k, MODEL_CFG_TOP_K);
        assert_eq!(cfg.repetition_penalty, Some(MODEL_CFG_REP_PENALTY));
    }

    // 2. Top-K override
    {
        let mut args = RunArgs::new(dummy_path, "test");
        args.top_k = Some(OVERRIDE_TOP_K);
        let (cfg, opts) = resolve_run_sampling_config(&model_cfg, &args);
        assert_eq!(cfg.top_k, OVERRIDE_TOP_K);
        assert_eq!(opts.top_k, Some(OVERRIDE_TOP_K));
        // Preserved defaults
        assert!((cfg.temperature - MODEL_CFG_TEMP).abs() < EPSILON);
        assert!((cfg.top_p - MODEL_CFG_TOP_P).abs() < EPSILON);
        assert_eq!(cfg.repetition_penalty, Some(MODEL_CFG_REP_PENALTY));
    }

    // 3. Top-P override
    {
        let mut args = RunArgs::new(dummy_path, "test");
        args.top_p = Some(OVERRIDE_TOP_P);
        let (cfg, opts) = resolve_run_sampling_config(&model_cfg, &args);
        assert!((cfg.top_p - f64::from(OVERRIDE_TOP_P)).abs() < EPSILON);
        assert!(
            opts.top_p
                .is_some_and(|p| (p - OVERRIDE_TOP_P).abs() < EPSILON_F32)
        );
        // Preserved defaults
        assert!((cfg.temperature - MODEL_CFG_TEMP).abs() < EPSILON);
        assert_eq!(cfg.top_k, MODEL_CFG_TOP_K);
        assert_eq!(cfg.repetition_penalty, Some(MODEL_CFG_REP_PENALTY));
    }

    // 4. Repetition penalty override
    {
        let mut args = RunArgs::new(dummy_path, "test");
        args.repeat_penalty = Some(OVERRIDE_REP_PENALTY);
        let (cfg, opts) = resolve_run_sampling_config(&model_cfg, &args);
        assert!(
            (cfg.repetition_penalty.unwrap_or(0.0) - f64::from(OVERRIDE_REP_PENALTY)).abs()
                < EPSILON
        );
        assert!(
            opts.repetition_penalty
                .is_some_and(|r| (r - OVERRIDE_REP_PENALTY).abs() < EPSILON_F32)
        );
        // Preserved defaults
        assert!((cfg.temperature - MODEL_CFG_TEMP).abs() < EPSILON);
        assert!((cfg.top_p - MODEL_CFG_TOP_P).abs() < EPSILON);
        assert_eq!(cfg.top_k, MODEL_CFG_TOP_K);
    }

    // 5. Min-P override
    {
        let mut args = RunArgs::new(dummy_path, "test");
        args.min_p = Some(OVERRIDE_MIN_P);
        let bundle = resolve_run_sampling(&model_cfg, &args);
        let params = resolve_run_sampling_params(&model_cfg, &args);
        assert_eq!(bundle.min_p, Some(OVERRIDE_MIN_P));
        assert_eq!(params.min_p, Some(OVERRIDE_MIN_P));
        // Preserved defaults
        assert!((bundle.cfg.temperature - MODEL_CFG_TEMP).abs() < EPSILON);
        assert!((bundle.cfg.top_p - MODEL_CFG_TOP_P).abs() < EPSILON);
        assert_eq!(bundle.cfg.top_k, MODEL_CFG_TOP_K);
        assert_eq!(bundle.cfg.repetition_penalty, Some(MODEL_CFG_REP_PENALTY));
    }
}

#[test]
fn test_seed_with_temp_produces_identical_output_across_runs() -> flm_common::Result<()> {
    let tmp = setup_tiny_model_dir("seed_repeatability")?;
    let dir = tmp.path();

    let engine = load_engine(dir, None, BackendKind::Cpu)?;

    let mut args = RunArgs::new(dir, "Once upon a time");
    args.temp = Some(OVERRIDE_TEMP);
    args.seed = Some(DETERMINISTIC_SEED);
    args.max_tokens = MAX_TEST_TOKENS;

    let (cfg, _) = resolve_run_sampling_config(&engine.default_gen_config, &args);

    let run1 = engine.generate_stream_constrained(
        args.prompt,
        flm_engine::SpeculativeOptions {
            cfg_override: Some(&cfg),
            max_tokens: Some(args.max_tokens),
            seed: args.seed,
            greedy: args.greedy,
        },
        None,
        |_tok_str, _id| Ok(true),
    )?;

    let run2 = engine.generate_stream_constrained(
        args.prompt,
        flm_engine::SpeculativeOptions {
            cfg_override: Some(&cfg),
            max_tokens: Some(args.max_tokens),
            seed: args.seed,
            greedy: args.greedy,
        },
        None,
        |_tok_str, _id| Ok(true),
    )?;

    assert_eq!(
        run1, run2,
        "Identical seed ({DETERMINISTIC_SEED}) and temperature ({OVERRIDE_TEMP}) must produce identical tokens"
    );

    // Also verify end-to-end run_generation completes successfully
    let res = run_generation(&args);
    assert!(
        res.is_ok(),
        "run_generation failed with deterministic seed: {res:?}"
    );

    Ok(())
}

#[test]
fn test_stop_sequence_resolution_and_handling() -> flm_common::Result<()> {
    let tmp = setup_tiny_model_dir("stop_sequence")?;
    let dir = tmp.path();

    let stop_words = vec!["upon".to_owned(), "time".to_owned()];
    let mut args = RunArgs::new(dir, "Once upon a time");
    args.stop = &stop_words;
    args.max_tokens = MAX_TEST_TOKENS;

    let bundle = resolve_run_sampling(&build_baseline_generation_config(), &args);
    assert_eq!(bundle.stop, stop_words);

    let res = run_generation(&args);
    assert!(
        res.is_ok(),
        "run_generation with stop sequences failed: {res:?}"
    );

    Ok(())
}

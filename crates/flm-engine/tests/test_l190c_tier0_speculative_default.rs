// verification-level: V5
//! `L190.C` V5 tests for default-on zero-VRAM Tier-0 speculative decoding (`PromptLookup` +
//! `NgramSessionCache` + single-pass `M = K + 1` GPU/CPU verification under
//! [`SpeculativeDepthController`]):
//! 1. Verifies `is_tier0_speculative_default_enabled()` defaults to `true` and toggles cleanly.
//! 2. Verifies `Tier0PromptNgramDrafter` combines `PromptLookupDrafter` + `64 KiB`
//!    `NgramSessionCache` with `0` GPU VRAM allocation.
//! 3. Verifies `SpeculativeDepthController` auto-parks to `depth = 0` on creative / zero-hit
//!    prompts and stays active on repetitive prompts.
//! 4. Verifies **100% exact greedy token-for-token bit-parity** (`Tier-0 speculative ON` vs
//!    `--no-speculative` / `depth = 0`) on BOTH CPU and physical Vulkan GPU / Lavapipe!
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    process::Command,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use flm_common::{Error, GenerationConfig, Result};
use flm_engine::{
    Drafter, Engine, SpeculativeOptions,
    speculative::{
        ENV_NO_SPECULATIVE, ExternalDraftConfig, NGRAM_SESSION_CACHE_BYTES,
        Tier0PromptNgramDrafter, is_speculative_enabled, is_tier0_speculative_default_enabled,
        reset_speculative_batched_verify_calls, select_speculative_generator,
        select_speculative_generator_with_enabled, set_speculative_enabled,
        set_tier0_speculative_default_enabled, speculative_batched_verify_calls,
        tier0_depth_controller,
    },
};
use flm_model::{ModelConfig, model::Model};
use flm_ops::CpuDevice;
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::ComputeDevice;

const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
const ENV_SPECULATIVE_ENABLED: &str = "FLM_SPECULATIVE_ENABLED";
const ENV_OPT_OUT_PROBE_MODE: &str = "FLM_L190C_OPT_OUT_PROBE_MODE";
const PROBE_MODE_NO_SPECULATIVE: &str = "no_speculative";
const PROBE_MODE_SPECULATIVE_DISABLED: &str = "speculative_disabled";
const GEN_TOKENS: usize = 20;
const DEFAULT_TEST_VOCAB_SIZE: usize = 256;
const REPETITIVE_TEST_VOCAB_SIZE: usize = 4;
const CREATIVE_PROMPT: [u32; 8] = [10, 11, 12, 13, 14, 15, 16, 17];
const REPETITIVE_PROMPT: [u32; 12] = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
/// Order-2 De Bruijn sequence over alphabet `{0, 1, 2, 3}` containing every 2-gram so any
/// continuation emitted by a `vocab_size = 4` model triggers live Tier-0 n-gram hits and
/// single-pass `M = K + 1` batched verification on both CPU and GPU.
const DE_BRUIJN_4_2_PROMPT: [u32; 17] = [0, 0, 1, 0, 2, 0, 3, 1, 1, 2, 1, 3, 2, 2, 3, 3, 0];

static SPEC_TEST_SERIAL: Mutex<()> = Mutex::new(());

fn serial_lock() -> MutexGuard<'static, ()> {
    SPEC_TEST_SERIAL
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Panic-safe guard restoring global Tier-0 and explicit speculative flags on drop.
struct Tier0DefaultResetGuard;

impl Drop for Tier0DefaultResetGuard {
    fn drop(&mut self) {
        set_speculative_enabled(false);
        set_tier0_speculative_default_enabled(true);
    }
}

fn require_gpu_env() -> bool {
    std::env::var_os(ENV_REQUIRE_GPU).is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn setup_test_tokenizer(vocab_size: usize) -> Result<Arc<dyn flm_tokenizer::Tokenizer>> {
    let vocab_u32 = u32::try_from(vocab_size).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let mut vocab = std::collections::HashMap::with_capacity(vocab_size);
    for id in 0_u32..vocab_u32 {
        let tok = match id {
            0 => "<unk>".to_owned(),
            1 => "a".to_owned(),
            2 => "b".to_owned(),
            3 => "c".to_owned(),
            4 => "d".to_owned(),
            5 => "e".to_owned(),
            6 => "f".to_owned(),
            7 => "g".to_owned(),
            8 => "h".to_owned(),
            _ => format!("t{id}"),
        };
        vocab.insert(tok, id);
    }
    let bpe = BpeTokenizer::from_vocab_and_merges(
        vocab,
        Vec::<((u32, u32), (u32, u32))>::new(),
        Some(999_999),
        None,
        None,
    );
    Ok(Arc::new(bpe))
}

fn build_tiny_model(device: Arc<dyn ComputeDevice>, seed: u64) -> Result<(ModelConfig, Model)> {
    build_tiny_model_with_vocab(device, seed, DEFAULT_TEST_VOCAB_SIZE)
}

fn build_tiny_model_with_vocab(
    device: Arc<dyn ComputeDevice>,
    seed: u64,
    vocab_size: usize,
) -> Result<(ModelConfig, Model)> {
    let spec = TinyModelSpec {
        num_layers: 2,
        vocab_size,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.eos_token_id = flm_common::types::TokenId::new(999_999);
    let mut model =
        flm_engine::state_machine::drivers::build_seeded_random_model(device, &config, seed);
    for layer in &mut model.layers {
        if let flm_model::model::MlpModule::Moe(moe) = &mut layer.mlp {
            for expert in &mut moe.experts {
                expert.up_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.up_proj.in_features,
                    expert.up_proj.out_features,
                    expert.up_proj.group_size,
                );
                expert.gate_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.gate_proj.in_features,
                    expert.gate_proj.out_features,
                    expert.gate_proj.group_size,
                );
                expert.down_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.down_proj.in_features,
                    expert.down_proj.out_features,
                    expert.down_proj.group_size,
                );
            }
        }
    }
    Ok((config, model))
}

fn collect_stream_tokens(engine: &Engine, prompt: &str, max_tokens: usize) -> Result<Vec<u32>> {
    let mut ids = Vec::with_capacity(max_tokens);
    let _text =
        engine.generate_stream(prompt, None, Some(max_tokens), Some(7), true, |_, id| {
            ids.push(id);
            Ok(true)
        })?;
    Ok(ids)
}

fn assert_greedy_parity_on_engine(engine: &Engine, rep_engine: &Engine, label: &str) -> Result<()> {
    let _reset_guard = Tier0DefaultResetGuard;
    let prompts = [
        ("repetitive", "abcdabcdabcdabcd"),
        ("creative_zero_hit", "abcdefgh"),
    ];
    for (kind, prompt) in prompts {
        set_tier0_speculative_default_enabled(false);
        assert!(
            !is_tier0_speculative_default_enabled(),
            "{label}/{kind}: set_tier0_speculative_default_enabled(false) must disable Tier-0 default"
        );
        let t_base = flm_common::Instant::now();
        let baseline_tokens = collect_stream_tokens(engine, prompt, GEN_TOKENS)?;
        let base_ms = t_base.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(
            baseline_tokens.len(),
            GEN_TOKENS,
            "{label}/{kind}: baseline must emit {GEN_TOKENS} tokens"
        );

        set_tier0_speculative_default_enabled(true);
        assert!(
            is_tier0_speculative_default_enabled(),
            "{label}/{kind}: set_tier0_speculative_default_enabled(true) must re-enable Tier-0 default"
        );
        let t_spec = flm_common::Instant::now();
        let spec_tokens = collect_stream_tokens(engine, prompt, GEN_TOKENS)?;
        let spec_ms = t_spec.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(
            spec_tokens, baseline_tokens,
            "{label}/{kind}: Tier-0 default speculative greedy output diverged from depth=0 baseline!"
        );
        println!(
            "L190C_TIER0_SPEC_PERF device={label} prompt={kind} tokens={GEN_TOKENS} baseline_ms={base_ms:.2} tier0_ms={spec_ms:.2}"
        );
    }

    // 1. Exercise explicit tier0_speculative_generator with repetitive 2-gram-complete prompt so
    //    batched single-pass M = K + 1 verification fires unconditionally and matches M = 1 bit-for-bit.
    let baseline_gen =
        rep_engine.generator(&DE_BRUIJN_4_2_PROMPT, None, Some(GEN_TOKENS), Some(7), true)?;
    let baseline_ids: Vec<u32> = baseline_gen.collect::<Result<Vec<u32>>>()?;

    reset_speculative_batched_verify_calls();
    let mut tier0_gen = rep_engine.tier0_speculative_generator(
        &DE_BRUIJN_4_2_PROMPT,
        6,
        SpeculativeOptions {
            cfg_override: None,
            max_tokens: Some(GEN_TOKENS),
            seed: Some(7),
            greedy: true,
        },
    )?;
    let tier0_ids: Vec<u32> = (&mut tier0_gen).collect::<Result<Vec<u32>>>()?;
    let batched_calls = speculative_batched_verify_calls();
    println!(
        "L190C_TIER0_REP device={label} drafts={} accepted={} batched_calls={} final_depth={:?}",
        tier0_gen.metrics().draft_tokens_total,
        tier0_gen.metrics().accepted_tokens_total,
        batched_calls,
        tier0_gen
            .depth_controller()
            .map(flm_engine::SpeculativeDepthController::selected_depth),
    );
    assert_eq!(
        tier0_ids, baseline_ids,
        "{label}: tier0_speculative_generator greedy token parity mismatch vs M=1 generator"
    );
    assert!(
        tier0_gen.depth_controller().is_some(),
        "{label}: tier0_speculative_generator must attach SpeculativeDepthController"
    );
    assert!(
        tier0_gen.metrics().speculative_rounds > 0,
        "{label}: expected >= 1 speculative round"
    );
    assert!(
        tier0_gen.metrics().draft_tokens_total > 0,
        "{label}: expected repetitive prompt to propose Tier-0 draft tokens"
    );
    assert!(
        batched_calls > 0,
        "{label}: expected batched M=K+1 verification calls on repetitive prompt"
    );

    // 2. Exercise real zero-hit creative prompt through Engine::tier0_speculative_generator and
    //    verify exact greedy parity plus genuine SpeculativeDepthController auto-park to depth=0.
    let creative_base_gen =
        engine.generator(&CREATIVE_PROMPT, None, Some(GEN_TOKENS), Some(7), true)?;
    let creative_base_ids: Vec<u32> = creative_base_gen.collect::<Result<Vec<u32>>>()?;

    let mut creative_tier0 = engine.tier0_speculative_generator(
        &CREATIVE_PROMPT,
        6,
        SpeculativeOptions {
            cfg_override: None,
            max_tokens: Some(GEN_TOKENS),
            seed: Some(7),
            greedy: true,
        },
    )?;
    let creative_tier0_ids: Vec<u32> = (&mut creative_tier0).collect::<Result<Vec<u32>>>()?;
    let creative_ctrl = creative_tier0
        .depth_controller()
        .expect("tier0_speculative_generator must attach SpeculativeDepthController");
    println!(
        "L190C_TIER0_CREATIVE device={label} drafts={} accepted={} zero_hits={} final_depth={}",
        creative_tier0.metrics().draft_tokens_total,
        creative_tier0.metrics().accepted_tokens_total,
        creative_ctrl.zero_hit_rounds(),
        creative_ctrl.selected_depth(),
    );
    assert_eq!(
        creative_tier0_ids, creative_base_ids,
        "{label}: creative zero-hit Tier-0 greedy output diverged from M=1 baseline"
    );
    assert!(
        creative_ctrl.zero_hit_rounds() > 0,
        "{label}: creative prompt must record genuine zero-hit rounds"
    );
    assert_eq!(
        creative_ctrl.selected_depth(),
        0,
        "{label}: real zero-hit creative prompt must auto-park SpeculativeDepthController to depth=0"
    );
    Ok(())
}

#[test]
fn test_l190c_tier0_drafter_and_depth_controller_zero_hit_auto_park() -> Result<()> {
    let _guard = serial_lock();
    let _reset_guard = Tier0DefaultResetGuard;
    assert!(
        is_tier0_speculative_default_enabled(),
        "Tier-0 zero-VRAM speculative decoding must be enabled by default"
    );

    let mut drafter = Tier0PromptNgramDrafter::default();
    assert_eq!(
        drafter.ngram_cache().byte_footprint(),
        NGRAM_SESSION_CACHE_BYTES
    );

    // 1. Repetitive sequence triggers PromptLookup hit.
    let rep = [10_u32, 20, 30, 40, 50, 10, 20, 30];
    let d1 = drafter.draft(&rep, 4);
    assert_eq!(d1, vec![40, 50, 10, 20]);
    assert_eq!(drafter.prompt_lookup_hits(), 1);

    // 2. Novel / zero-hit creative sequence emits 0 drafts.
    drafter.reset();
    let novel = [100_u32, 101, 102, 103, 104, 105];
    let d_none = drafter.draft(&novel, 4);
    assert_eq!(d_none, Vec::<u32>::new());
    assert_eq!(drafter.zero_hit_rounds(), 1);

    // 3. Session cache retains 2-gram/3-gram transitions across turns even when current history shifts.
    let turn1 = [7_u32, 8, 9, 11, 12];
    let turn1_drafts = drafter.draft(&turn1, 4);
    assert_eq!(turn1_drafts, Vec::<u32>::new());
    let turn2 = [7_u32, 8, 9];
    let d_cached = drafter.draft(&turn2, 4);
    assert_eq!(d_cached, vec![11, 12]);
    assert!(drafter.ngram_cache_hits() >= 1);

    // 4. Real creative/zero-hit prompt run through Engine::tier0_speculative_generator must
    //    auto-park SpeculativeDepthController to depth=0 (no synthetic manual record_round).
    let cpu: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let (cfg, model) = build_tiny_model(cpu, 17)?;
    let tokenizer = setup_test_tokenizer(cfg.vocab_size)?;
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;
    let mut creative_gen = engine.tier0_speculative_generator(
        &CREATIVE_PROMPT,
        6,
        SpeculativeOptions {
            cfg_override: None,
            max_tokens: Some(GEN_TOKENS),
            seed: Some(7),
            greedy: true,
        },
    )?;
    assert!(
        creative_gen
            .depth_controller()
            .expect("depth controller attached")
            .selected_depth()
            > 0,
        "Tier-0 controller should start active before observing zero-hit rounds"
    );
    let emitted: Vec<u32> = (&mut creative_gen).collect::<Result<Vec<u32>>>()?;
    assert_eq!(emitted.len(), GEN_TOKENS);
    assert_eq!(
        creative_gen
            .depth_controller()
            .expect("depth controller attached")
            .selected_depth(),
        0,
        "SpeculativeDepthController must auto-park to depth=0 on a real zero-hit creative prompt"
    );

    // 5. High-acceptance repetitive rounds keep depth > 0.
    let mut hot_ctrl = tier0_depth_controller(6);
    for _ in 0..8 {
        let depth = hot_ctrl.next_depth().max(1);
        hot_ctrl.record_round(depth, depth, 1.15, 0.0);
    }
    assert!(
        hot_ctrl.selected_depth() >= 2,
        "SpeculativeDepthController must maintain depth >= 2 on high-acceptance repetitive workloads"
    );
    Ok(())
}

#[test]
fn test_l190c_tier0_opt_out_toggle_and_env_overrides() -> Result<()> {
    let _guard = serial_lock();
    let _reset_guard = Tier0DefaultResetGuard;

    if let Some(mode) = std::env::var_os(ENV_OPT_OUT_PROBE_MODE) {
        let mode_str = mode.to_string_lossy();
        assert!(
            mode_str == PROBE_MODE_NO_SPECULATIVE || mode_str == PROBE_MODE_SPECULATIVE_DISABLED,
            "unexpected probe mode: {mode_str}"
        );
        assert!(
            !is_tier0_speculative_default_enabled(),
            "env opt-out ({mode_str}) must disable is_tier0_speculative_default_enabled()"
        );
        set_speculative_enabled(true);
        assert!(
            !is_speculative_enabled(),
            "env opt-out ({mode_str}) must override set_speculative_enabled(true) in dispatch"
        );

        let cpu: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
        let (cfg, model) = build_tiny_model(cpu, 17)?;
        let tokenizer = setup_test_tokenizer(cfg.vocab_size)?;
        let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;
        let selected = select_speculative_generator(
            &engine,
            &REPETITIVE_PROMPT,
            None,
            None,
            ExternalDraftConfig::default(),
            SpeculativeOptions {
                cfg_override: None,
                max_tokens: Some(8),
                seed: Some(7),
                greedy: true,
            },
        )?;
        assert!(
            selected.is_none(),
            "env opt-out ({mode_str}) must keep select_speculative_generator == None"
        );
        let selected_explicit = select_speculative_generator_with_enabled(
            &engine,
            &REPETITIVE_PROMPT,
            None,
            None,
            ExternalDraftConfig::default(),
            SpeculativeOptions {
                cfg_override: None,
                max_tokens: Some(8),
                seed: Some(7),
                greedy: true,
            },
            true,
        )?;
        assert!(
            selected_explicit.is_none(),
            "env opt-out ({mode_str}) must keep select_speculative_generator_with_enabled(..., true) == None"
        );

        let (rep_cfg, rep_model) = build_tiny_model_with_vocab(
            Arc::new(CpuDevice::new()),
            31,
            REPETITIVE_TEST_VOCAB_SIZE,
        )?;
        let rep_tokenizer = setup_test_tokenizer(rep_cfg.vocab_size)?;
        let rep_engine = Engine::new(
            Arc::new(rep_model),
            rep_tokenizer,
            GenerationConfig::default(),
        )?;
        reset_speculative_batched_verify_calls();
        let toks = collect_stream_tokens(&rep_engine, "abacbbcca", 12)?;
        assert_eq!(toks.len(), 12);
        assert_eq!(
            speculative_batched_verify_calls(),
            0,
            "env opt-out ({mode_str}) must prevent Tier-0 batched speculative verification"
        );
        return Ok(());
    }

    // In-process API toggle test (restored automatically by Tier0DefaultResetGuard).
    assert!(
        is_tier0_speculative_default_enabled(),
        "Tier-0 speculative default must start enabled"
    );
    set_tier0_speculative_default_enabled(false);
    assert!(
        !is_tier0_speculative_default_enabled(),
        "set_tier0_speculative_default_enabled(false) must report false"
    );
    set_speculative_enabled(true);
    assert!(
        !is_speculative_enabled(),
        "set_tier0_speculative_default_enabled(false) must also disable dispatch is_speculative_enabled()"
    );
    set_speculative_enabled(false);
    set_tier0_speculative_default_enabled(true);
    assert!(
        is_tier0_speculative_default_enabled(),
        "set_tier0_speculative_default_enabled(true) must re-enable Tier-0 default"
    );

    // Subprocess OS env-var verification under #![forbid(unsafe_code)] (race-free under --test-threads=8).
    let exe = std::env::current_exe().map_err(Error::Io)?;
    for (mode, disable_key, disable_val, clear_key) in [
        (
            PROBE_MODE_NO_SPECULATIVE,
            ENV_NO_SPECULATIVE,
            "1",
            ENV_SPECULATIVE_ENABLED,
        ),
        (
            PROBE_MODE_SPECULATIVE_DISABLED,
            ENV_SPECULATIVE_ENABLED,
            "0",
            ENV_NO_SPECULATIVE,
        ),
    ] {
        let output = Command::new(&exe)
            .arg("--exact")
            .arg("test_l190c_tier0_opt_out_toggle_and_env_overrides")
            .arg("--nocapture")
            .env(ENV_OPT_OUT_PROBE_MODE, mode)
            .env(disable_key, disable_val)
            .env_remove(clear_key)
            .output()
            .map_err(Error::Io)?;
        assert!(
            output.status.success(),
            "env opt-out child probe {mode} ({disable_key}={disable_val}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
    Ok(())
}

#[test]
fn test_l190c_tier0_speculative_default_exact_greedy_parity_cpu() -> Result<()> {
    let _guard = serial_lock();
    let _reset_guard = Tier0DefaultResetGuard;
    let cpu: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let (cfg, model) = build_tiny_model(Arc::clone(&cpu), 17)?;
    let tokenizer = setup_test_tokenizer(cfg.vocab_size)?;
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;
    let (rep_cfg, rep_model) = build_tiny_model_with_vocab(cpu, 31, REPETITIVE_TEST_VOCAB_SIZE)?;
    let rep_tokenizer = setup_test_tokenizer(rep_cfg.vocab_size)?;
    let rep_engine = Engine::new(
        Arc::new(rep_model),
        rep_tokenizer,
        GenerationConfig::default(),
    )?;
    assert_greedy_parity_on_engine(&engine, &rep_engine, "cpu")
}

#[test]
fn test_l190c_tier0_speculative_default_exact_greedy_parity_gpu() -> Result<()> {
    let _guard = serial_lock();
    let _reset_guard = Tier0DefaultResetGuard;
    let vk: Arc<dyn ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            if require_gpu_env() {
                return Err(Error::Compute(format!(
                    "FLM_REQUIRE_GPU=1 but Vulkan unavailable: {err}"
                )));
            }
            tracing::warn!(%err, "Vulkan unavailable; skipping GPU Tier-0 parity test");
            return Ok(());
        }
    };
    let (cfg, model) = build_tiny_model(Arc::clone(&vk), 29)?;
    let tokenizer = setup_test_tokenizer(cfg.vocab_size)?;
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;
    let (rep_cfg, rep_model) = build_tiny_model_with_vocab(vk, 41, REPETITIVE_TEST_VOCAB_SIZE)?;
    let rep_tokenizer = setup_test_tokenizer(rep_cfg.vocab_size)?;
    let rep_engine = Engine::new(
        Arc::new(rep_model),
        rep_tokenizer,
        GenerationConfig::default(),
    )?;
    assert_greedy_parity_on_engine(&engine, &rep_engine, "gpu")
}

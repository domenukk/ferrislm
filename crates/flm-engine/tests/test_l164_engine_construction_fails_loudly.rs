// verification-level: V5
//! Gate R for `L164.D.2`: [`Engine`] construction fails loudly.
//!
//! `Engine::new`, `Engine::with_stream_options` and `Engine::load` used to replace a failed
//! execution-policy derivation with a hardcoded `AllResident` policy, a default
//! `StreamOptions`, a default prefill chunk and a default `GenerationConfig`. Each test pairs the
//! failing case with a positive control on the same seeded, non-zero CPU model so it cannot pass
//! by construction.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use flm_common::GenerationConfig;
use flm_engine::{Engine, StreamOptions};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::{BpeTokenizer, Tokenizer};

/// Seed of the random tiny model shared by every test here.
const MODEL_SEED: u64 = 0x1164_D002_5EED;
/// `[memory]` expert cache request no host can satisfy (1 EiB).
const IMPOSSIBLE_EXPERT_CACHE_BYTES: u64 = 1 << 60;
/// Memory configuration file read from the model directory.
const MEMORY_CONFIG_FILE: &str = "flm.toml";
/// Generation defaults file read next to the checkpoint.
const GENERATION_CONFIG_FILE: &str = "generation_config.json";
/// A truncated JSON object that no `GenerationConfig` parser accepts.
const MALFORMED_GENERATION_CONFIG: &str = "{ \"temperature\": ";

/// Vocabulary covering every id the tiny tokenizer emits (256 bytes plus its special tokens).
const TOKENIZER_COMPATIBLE_VOCAB: usize = 320;

fn tiny_spec() -> TinyModelSpec {
    TinyModelSpec {
        vocab_size: TOKENIZER_COMPATIBLE_VOCAB,
        ..TinyModelSpec::default()
    }
}

fn seeded_cpu_model(model_dir: &Path) -> Arc<Model> {
    let config = ModelConfig::from_json_str(&tiny_spec().config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        flm_engine::device::create_cpu_device(),
        &config,
        MODEL_SEED,
    );
    Arc::new(model.with_model_dir(model_dir.to_path_buf()))
}

fn dummy_tokenizer() -> Arc<dyn Tokenizer> {
    Arc::new(BpeTokenizer::dummy())
}

fn write_unplannable_memory_config(dir: &Path) {
    std::fs::write(
        dir.join(MEMORY_CONFIG_FILE),
        format!("[memory]\nexpert_cache_max_bytes = {IMPOSSIBLE_EXPERT_CACHE_BYTES}\n"),
    )
    .expect("write flm.toml");
}

#[test]
fn engine_new_fails_instead_of_falling_back_to_all_resident_policy() {
    let plannable = tempfile::tempdir().expect("tempdir");
    let engine = Engine::new(
        seeded_cpu_model(plannable.path()),
        dummy_tokenizer(),
        GenerationConfig::default(),
    )
    .expect("positive control: a plannable model directory builds an engine");
    assert!(
        engine.policy().memory_budget.expert_cache.max < IMPOSSIBLE_EXPERT_CACHE_BYTES,
        "positive control must plan a real budget"
    );

    let unplannable = tempfile::tempdir().expect("tempdir");
    write_unplannable_memory_config(unplannable.path());
    let err = Engine::new(
        seeded_cpu_model(unplannable.path()),
        dummy_tokenizer(),
        GenerationConfig::default(),
    )
    .expect_err("an unplannable [memory] config must fail Engine::new");
    assert!(
        matches!(err, flm_common::Error::ConfigError(_)),
        "Engine::new must surface the policy ConfigError, got {err:?}"
    );
}

#[test]
fn engine_with_stream_options_fails_instead_of_falling_back_to_all_resident_policy() {
    let plannable = tempfile::tempdir().expect("tempdir");
    Engine::with_stream_options(
        seeded_cpu_model(plannable.path()),
        dummy_tokenizer(),
        GenerationConfig::default(),
        StreamOptions::default(),
    )
    .expect("positive control: a plannable model directory builds an engine");

    let unplannable = tempfile::tempdir().expect("tempdir");
    write_unplannable_memory_config(unplannable.path());
    let err = Engine::with_stream_options(
        seeded_cpu_model(unplannable.path()),
        dummy_tokenizer(),
        GenerationConfig::default(),
        StreamOptions::default(),
    )
    .expect_err("an unplannable [memory] config must fail Engine::with_stream_options");
    assert!(
        matches!(err, flm_common::Error::ConfigError(_)),
        "Engine::with_stream_options must surface the policy ConfigError, got {err:?}"
    );
}

#[test]
fn engine_load_fails_on_malformed_generation_config() {
    // `Engine::load` parses `generation_config.json` before loading the tokenizer and weights.
    // The synthetic checkpoint lacks the attention tensors a full load needs, so the well-formed
    // control fails later, on the weights; the malformed file must fail first, on the parse,
    // instead of silently falling back to `GenerationConfig::default()` and reaching the weights.
    let spec = tiny_spec();
    let dir = tempfile::tempdir().expect("tempdir");
    spec.create_in_dir(dir.path())
        .expect("write tiny checkpoint");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(dir.path(), spec.vocab_size)
        .expect("write tiny tokenizer");

    let control = Engine::load(flm_engine::device::create_cpu_device(), dir.path())
        .expect_err("the synthetic checkpoint has no attention tensors");
    assert!(
        !matches!(control, flm_common::Error::Json(_)),
        "positive control: a well-formed generation_config.json must parse, got {control:?}"
    );

    std::fs::write(
        dir.path().join(GENERATION_CONFIG_FILE),
        MALFORMED_GENERATION_CONFIG,
    )
    .expect("overwrite generation_config.json");
    let err = Engine::load(flm_engine::device::create_cpu_device(), dir.path())
        .expect_err("a malformed generation_config.json must fail Engine::load");
    assert!(
        matches!(err, flm_common::Error::Json(_)),
        "Engine::load must surface the generation config parse error, got {err:?}"
    );
}

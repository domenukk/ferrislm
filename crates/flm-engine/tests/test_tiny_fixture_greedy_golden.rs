// verification-level: V4
//! Native greedy golden parity test for `test-org/tiny-flm` (`L87.1`, `L87.2`).
//!
//! Verifies that:
//! 1. The shared golden (`tests/fixtures/tiny_flm_greedy_golden.json`) carries its generating command
//!    and commit provenance, contains at least two distinct token IDs, and is non-monotonic.
//! 2. `scripts/gen_tiny_hf_fixture.py` is 100% byte-reproducible (`L67.7.3`).
//! 3. Running the native `flm-engine` (`WgpuDevice` and CPU) greedily over `TEST_PROMPT` (`"Hello"`)
//!    and `test-org/tiny-flm` produces the exact `expected_token_ids` recorded in the shared golden.
#![cfg(test)]

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    process::Command,
    sync::Arc,
};

use flm_common::GenerationConfig;
use flm_engine::{Engine, SamplingOptions};
use flm_model::model::Model;
use flm_safetensors::{SafeTensors, SliceSource};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, wgpu::WgpuDevice};
use serde::Deserialize;

const SHARED_GOLDEN_JSON: &str =
    include_str!("../../../tests/fixtures/tiny_flm_greedy_golden.json");
const PYTHON_BIN: &str = "python3";
const GENERATOR_SCRIPT_REL: &str = "../../scripts/gen_tiny_hf_fixture.py";
const CONFIG_FILENAME: &str = "config.json";
const TOKENIZER_FILENAME: &str = "tokenizer.json";
const GEN_CONFIG_FILENAME: &str = "generation_config.json";
const SAFETENSORS_FILENAME: &str = "model.safetensors";
const EXPECTED_REPO_ID: &str = "test-org/tiny-flm";
const EXPECTED_GOLDEN_LEN: usize = 8;
const MIN_DISTINCT_TOKENS: usize = 2;

#[derive(Debug, Deserialize)]
struct TinyFixtureGreedyGolden {
    generating_command: String,
    commit: String,
    repo_id: String,
    prompt: String,
    expected_token_ids: Vec<u32>,
    model_safetensors_sha256: String,
}

fn is_monotonic(seq: &[u32]) -> bool {
    if seq.len() < 2 {
        return true;
    }
    let non_decreasing = seq.windows(2).all(|w| w[0] <= w[1]);
    let non_increasing = seq.windows(2).all(|w| w[0] >= w[1]);
    non_decreasing || non_increasing
}

fn generate_fixture_in_dir(out_dir: &Path) {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let script_path = manifest_dir.join(GENERATOR_SCRIPT_REL);
    let output = Command::new(PYTHON_BIN)
        .arg(&script_path)
        .arg(out_dir)
        .output()
        .expect("python3 scripts/gen_tiny_hf_fixture.py must execute");
    assert!(
        output.status.success(),
        "gen_tiny_hf_fixture.py failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_tiny_fixture_greedy_golden() {
    let golden: TinyFixtureGreedyGolden =
        serde_json::from_str(SHARED_GOLDEN_JSON).expect("shared golden JSON must parse");

    // 1. Assert provenance and non-degeneracy of the shared golden
    assert!(
        !golden.generating_command.trim().is_empty(),
        "Golden must carry a non-empty generating_command"
    );
    assert!(
        golden.commit.len() >= 7,
        "Golden must carry a valid git commit hash"
    );
    assert_eq!(golden.repo_id, EXPECTED_REPO_ID);
    assert_eq!(golden.expected_token_ids.len(), EXPECTED_GOLDEN_LEN);

    let distinct_tokens: BTreeSet<u32> = golden.expected_token_ids.iter().copied().collect();
    assert!(
        distinct_tokens.len() >= MIN_DISTINCT_TOKENS,
        "Golden must contain at least {MIN_DISTINCT_TOKENS} distinct token IDs, got {:?}",
        golden.expected_token_ids
    );
    assert!(
        !is_monotonic(&golden.expected_token_ids),
        "Golden token sequence must not be monotonic, got {:?}",
        golden.expected_token_ids
    );
    assert!(
        !golden.model_safetensors_sha256.is_empty(),
        "Golden must record model_safetensors_sha256"
    );

    // 2. Assert byte-reproducibility of scripts/gen_tiny_hf_fixture.py
    let dir_a = tempfile::tempdir().expect("tempdir A");
    let dir_b = tempfile::tempdir().expect("tempdir B");
    generate_fixture_in_dir(dir_a.path());
    generate_fixture_in_dir(dir_b.path());

    for filename in [
        CONFIG_FILENAME,
        TOKENIZER_FILENAME,
        GEN_CONFIG_FILENAME,
        SAFETENSORS_FILENAME,
    ] {
        let bytes_a = std::fs::read(dir_a.path().join(filename)).expect("read file A");
        let bytes_b = std::fs::read(dir_b.path().join(filename)).expect("read file B");
        assert_eq!(
            bytes_a, bytes_b,
            "Generator output for {filename} must be 100% byte-reproducible"
        );
    }

    // 3. Load test-org/tiny-flm into native Engine and assert exact greedy parity over TEST_PROMPT
    let config_bytes = std::fs::read(dir_a.path().join(CONFIG_FILENAME)).expect("read config.json");
    let tokenizer_bytes =
        std::fs::read(dir_a.path().join(TOKENIZER_FILENAME)).expect("read tokenizer.json");
    let gen_cfg_bytes =
        std::fs::read(dir_a.path().join(GEN_CONFIG_FILENAME)).expect("read generation_config.json");
    let st_bytes =
        std::fs::read(dir_a.path().join(SAFETENSORS_FILENAME)).expect("read model.safetensors");

    let tok_val: serde_json::Value =
        serde_json::from_slice(&tokenizer_bytes).expect("parse tokenizer.json");
    let tokenizer = Arc::new(BpeTokenizer::from_json(&tok_val).expect("BpeTokenizer::from_json"));
    let prompt_ids = tokenizer
        .encode(&golden.prompt, true)
        .expect("encode prompt");
    assert!(!prompt_ids.is_empty(), "prompt_ids must not be empty");

    let gen_cfg: GenerationConfig =
        serde_json::from_slice(&gen_cfg_bytes).expect("parse generation_config.json");

    let device: Arc<dyn ComputeDevice> = match WgpuDevice::new() {
        Ok(dev) if !flm_engine::device::is_software_rasterizer(&dev) => Arc::new(dev),
        Ok(dev) => {
            tracing::warn!(
                "WgpuDevice is a software rasterizer ({}); falling back to CpuDevice",
                dev.name()
            );
            Arc::new(flm_ops::CpuDevice::new())
        }
        Err(err) => {
            tracing::warn!("WgpuDevice unavailable ({err}); falling back to CpuDevice");
            Arc::new(flm_ops::CpuDevice::new())
        }
    };

    let st = Arc::new(
        SafeTensors::from_sharded_sources(
            vec![Box::new(SliceSource::new(st_bytes))],
            BTreeMap::new(),
        )
        .expect("SafeTensors::from_sharded_sources"),
    );
    let model = Arc::new(
        Model::from_safetensors_bytes(&config_bytes, &st, Arc::clone(&device))
            .expect("Model::from_safetensors_bytes"),
    );

    let tok_dyn: Arc<dyn Tokenizer> = tokenizer;
    let engine = Engine::new(model, tok_dyn, gen_cfg).expect("engine construction must succeed");

    let sampling = SamplingOptions {
        temperature: 0.0,
        top_p: Some(1.0),
        ..SamplingOptions::default()
    };

    let mut streamed_ids = Vec::new();
    let async_generated_ids = futures::executor::block_on(engine.generate_async(
        &prompt_ids,
        golden.expected_token_ids.len(),
        &sampling,
        |tok_id| {
            streamed_ids.push(tok_id);
            true
        },
    ))
    .expect("native engine.generate_async must succeed");

    assert_eq!(
        async_generated_ids, golden.expected_token_ids,
        "Native engine generate_async output must match shared golden token IDs"
    );
    assert_eq!(
        streamed_ids, golden.expected_token_ids,
        "Streamed native token IDs must match shared golden token IDs"
    );

    let sync_generated_ids: Vec<u32> = engine
        .generator(
            &prompt_ids,
            None,
            Some(golden.expected_token_ids.len()),
            None,
            true,
        )
        .expect("native engine.generator")
        .map(|r| r.expect("sync token"))
        .collect();
    assert_eq!(
        sync_generated_ids, golden.expected_token_ids,
        "Native synchronous engine.generator output must match shared golden token IDs"
    );
}

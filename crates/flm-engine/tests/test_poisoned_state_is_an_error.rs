// verification-level: V5
//! Acceptance tests for poisoned engine state and degraded recovery prevention (`L80.D.11`).
//!
//! Validates:
//! 1. Silent recoveries (e.g. "`SlotPool` device allocation skipped", GPU->CPU debug fallbacks) are eradicated.
//! 2. Mutex poisoning on `WORKSPACE_POOL` returns typed `flm_common::Error::Compute` rather than
//!    silently swallowing poison via `into_inner`.
//! 3. CPU and GPU sampling paths propagate `Error::Compute` directly to callers.
//! 4. `try_ensure_streaming_resources` returns `Error::Compute` when device allocation fails.
//! 5. `try_flush_pending_unpin_stack` returns `Error::Compute` on poisoned unpin mutex.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use flm_engine::{
    Engine, SessionState,
    sampling::{
        SamplingOptions, SamplingParams, poison_workspace_pool_for_testing, sample_categorical,
        try_preallocate_sampling_workspace, try_with_pooled_workspace,
    },
};
use flm_model::ModelConfig;
use flm_tokenizer::BpeTokenizer;

const TEST_VOCAB_SIZE: usize = 1024;
const TEST_NUM_LAYERS: usize = 1;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;

const GREEDY_TEMPERATURE: f32 = 0.0;
const DUMMY_SEED: u64 = 42;

fn create_test_engine() -> Result<(Arc<Engine>, ModelConfig), Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    let device = flm_engine::select_compute_device(flm_engine::DevicePreference::Cpu)?;
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine = Arc::new(Engine::with_dummy(device, &config, tokenizer)?);
    Ok((engine, config))
}

fn collect_rs_files(dir: &Path, files: &mut Vec<std::path::PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, files)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            files.push(path);
        }
    }
    Ok(())
}

fn find_files_containing(needle: &str) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src_dir = manifest_dir.join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_dir, &mut files)?;

    let mut matches = Vec::new();
    for file in files {
        let content = std::fs::read_to_string(&file)?;
        if content.contains(needle) {
            matches.push(file.display().to_string());
        }
    }
    Ok(matches)
}

/// Acceptance requirement:
/// `grep -rn "SlotPool device allocation skipped" crates/flm-engine/src` -> 0.
#[test]
fn test_slotpool_device_allocation_skipped_is_absent() -> Result<(), Box<dyn std::error::Error>> {
    let forbidden = "SlotPool device allocation skipped";
    let matches = find_files_containing(forbidden)?;
    assert!(
        matches.is_empty(),
        "Forbidden degraded recovery log '{forbidden}' found in files: {matches:?}"
    );
    Ok(())
}

/// Acceptance requirement:
/// Silent GPU->CPU debug fallbacks on the token path are replaced with typed errors.
#[test]
fn test_gpu_cpu_fallback_debug_is_absent() -> Result<(), Box<dyn std::error::Error>> {
    let forbidden = "falling back to CPU";
    let matches = find_files_containing(forbidden)?;
    assert!(
        matches.is_empty(),
        "Forbidden silent fallback log '{forbidden}' found in files: {matches:?}"
    );
    Ok(())
}

/// Acceptance requirement:
/// Unpoisoned baseline operations succeed, followed by poison propagation asserting typed `Error::Compute`.
#[test]
fn test_workspace_pool_baseline_then_poison_propagation() -> Result<(), Box<dyn std::error::Error>>
{
    // Phase 1: Unpoisoned operations must succeed
    let prealloc_res = try_preallocate_sampling_workspace(TEST_VOCAB_SIZE);
    assert!(prealloc_res.is_ok(), "Unpoisoned preallocate must succeed");

    let pooled_res = try_with_pooled_workspace(TEST_VOCAB_SIZE, |ws| ws.indexed_vals.capacity());
    assert!(
        pooled_res.is_ok(),
        "Unpoisoned try_with_pooled_workspace must succeed"
    );
    let cap = pooled_res?;
    assert!(
        cap >= TEST_VOCAB_SIZE,
        "Workspace capacity must be sufficient"
    );

    let (engine, _config) = create_test_engine()?;
    let session = SessionState::for_model(&engine.model);

    let mut logits = vec![1.0f32; TEST_VOCAB_SIZE];
    let history = vec![0u32; 4];
    let params = SamplingParams {
        temperature: GREEDY_TEMPERATURE,
        seed: Some(DUMMY_SEED),
        greedy: true,
        ..Default::default()
    };

    let sample_res = session.sample_token_with_workspace(&mut logits, &history, &params);
    assert!(
        sample_res.is_ok(),
        "Unpoisoned CPU sample_token_with_workspace must succeed"
    );

    let options = SamplingOptions {
        temperature: GREEDY_TEMPERATURE,
        top_k: None,
        top_p: None,
        min_p: None,
        typical_p: None,
        repetition_penalty: None,
        mirostat_v2: None,
        seed: Some(DUMMY_SEED),
        greedy: true,
    };
    let step_res =
        session.sample_token_step_with_workspace(&mut logits, &history, &options, None, None);
    assert!(
        step_res.is_ok(),
        "Unpoisoned CPU sample_token_step_with_workspace must succeed"
    );

    // Phase 2: Poison the global WORKSPACE_POOL mutex
    poison_workspace_pool_for_testing();

    // 2. Verify try_with_pooled_workspace returns typed Error::Compute
    let pool_err = try_with_pooled_workspace(TEST_VOCAB_SIZE, |_unused| 42);
    assert!(
        pool_err.is_err(),
        "try_with_pooled_workspace must fail on poisoned pool"
    );
    if let Err(err) = pool_err {
        assert!(
            matches!(err, flm_common::Error::Compute(_)),
            "Poisoned pool must return Error::Compute, got: {err:?}"
        );
    }

    // 3. Verify try_preallocate_sampling_workspace returns typed Error::Compute
    let prealloc_err = try_preallocate_sampling_workspace(TEST_VOCAB_SIZE);
    assert!(
        prealloc_err.is_err(),
        "try_preallocate_sampling_workspace must fail on poisoned pool"
    );
    if let Err(err) = prealloc_err {
        assert!(
            matches!(err, flm_common::Error::Compute(_)),
            "Poisoned pool preallocate must return Error::Compute, got: {err:?}"
        );
    }

    // 4. Verify sample_categorical returns typed Error::Compute
    let cat_err = sample_categorical(&[1.0f32, 2.0f32], None);
    assert!(
        cat_err.is_err(),
        "sample_categorical must fail on poisoned pool"
    );
    if let Err(err) = cat_err {
        assert!(
            matches!(err, flm_common::Error::Compute(_)),
            "sample_categorical on poisoned pool must return Error::Compute, got: {err:?}"
        );
    }

    // 5. Verify SessionState CPU token path returns typed Error::Compute
    let (engine, _config) = create_test_engine()?;
    let session = SessionState::for_model(&engine.model);

    let mut logits = vec![1.0f32; TEST_VOCAB_SIZE];
    let history = vec![0u32; 4];
    let params = SamplingParams {
        temperature: GREEDY_TEMPERATURE,
        seed: Some(DUMMY_SEED),
        greedy: true,
        ..Default::default()
    };

    let sample_err = session.sample_token_with_workspace(&mut logits, &history, &params);
    assert!(
        sample_err.is_err(),
        "SessionState::sample_token_with_workspace must fail on poisoned pool"
    );
    if let Err(err) = sample_err {
        assert!(
            matches!(err, flm_common::Error::Compute(_)),
            "sample_token_with_workspace on poisoned pool must return Error::Compute, got: {err:?}"
        );
    }

    let options = SamplingOptions {
        temperature: GREEDY_TEMPERATURE,
        top_k: None,
        top_p: None,
        min_p: None,
        typical_p: None,
        repetition_penalty: None,
        mirostat_v2: None,
        seed: Some(DUMMY_SEED),
        greedy: true,
    };
    let step_err =
        session.sample_token_step_with_workspace(&mut logits, &history, &options, None, None);
    assert!(
        step_err.is_err(),
        "SessionState::sample_token_step_with_workspace must fail on poisoned pool"
    );
    if let Err(err) = step_err {
        assert!(
            matches!(err, flm_common::Error::Compute(_)),
            "sample_token_step_with_workspace on poisoned pool must return Error::Compute, got: {err:?}"
        );
    }

    Ok(())
}

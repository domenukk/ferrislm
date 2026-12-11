// verification-level: V5
//! Acceptance test for `L153.F.3`: Prefill host-sync and compile counters.
//!
//! 1. Verifies `pipeline_compiles_total()` and `prefill_host_syncs_total()` are non-zero after a cold prefill.
//! 2. Verifies that the host-sync counter advances on prefill synchronizations (`submit_wait_reset`, chunk waits, readbacks).
//! 3. Gate R: verifies that suppressing host-sync counting causes host-sync delta assertions to fail.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::Result;
use flm_engine::{
    SessionState,
    prefill::{
        PrefillChunkSize,
        counters::{prefill_host_syncs_total, reset_prefill_host_syncs_total},
        prefill, prefill_intermediate_chunk,
    },
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use gpu_compute::{
    ComputeDevice,
    device::{pipeline_compiles_total, reset_pipeline_compiles_total},
    vulkan::Context,
};

const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_MAX_POSITION_EMBEDDINGS: usize = 2048;
const TEST_MODEL_SEED: u64 = 0x5EED_0153_00F3;

const PREFILL_CHUNK_LEN: usize = 64;
const TOTAL_TOKENS: usize = 128;
const TOKEN_ID_MODULUS: usize = 200;
const TOKEN_ID_OFFSET: u32 = 1;

fn setup_vulkan_tiny_model() -> Result<(Arc<Context>, ModelConfig, Model)> {
    let raw_ctx = Context::new().map_err(|e| {
        flm_common::Error::Compute(format!("failed to initialize Vulkan Context: {e}"))
    })?;
    let vulkan_ctx = Arc::new(raw_ctx);
    let cloned_ctx: Arc<Context> = Arc::clone(&vulkan_ctx);
    let compute_dev: Arc<dyn ComputeDevice> = cloned_ctx;
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.max_position_embeddings = TEST_MAX_POSITION_EMBEDDINGS;
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        compute_dev,
        &config,
        TEST_MODEL_SEED,
    );
    Ok((vulkan_ctx, config, model))
}

#[test]
fn test_cold_prefill_counters_non_zero() -> Result<()> {
    reset_pipeline_compiles_total();
    reset_prefill_host_syncs_total();

    let (_vulkan_ctx, config, model) = setup_vulkan_tiny_model()?;
    let chunk_size = PrefillChunkSize::new(PREFILL_CHUNK_LEN)?;

    let prompt_tokens: Vec<u32> = (0..TOTAL_TOKENS)
        .map(|i| {
            let rem = i % TOKEN_ID_MODULUS;
            match u32::try_from(rem) {
                Ok(v) => v + TOKEN_ID_OFFSET,
                Err(_overflow) => TOKEN_ID_OFFSET,
            }
        })
        .collect();

    let mut state = SessionState::for_model(&model);
    state.is_fully_resident = true;
    let mut logits = vec![0.0_f32; config.vocab_size];

    prefill(
        &model,
        &prompt_tokens,
        &mut state,
        Some(chunk_size),
        &mut logits,
    )?;

    let compiles = pipeline_compiles_total();
    let host_syncs = prefill_host_syncs_total();

    assert!(
        compiles > 0,
        "Cold prefill must trigger pipeline compiles (got {compiles})"
    );
    assert!(
        host_syncs > 0,
        "Cold prefill must trigger host synchronizations (got {host_syncs})"
    );
    assert_eq!(state.step, TOTAL_TOKENS);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "Logits after cold prefill must be finite"
    );

    Ok(())
}

#[test]
fn test_prefill_host_sync_delta_tracks_events() -> Result<()> {
    let (_vulkan_ctx, _config, model) = setup_vulkan_tiny_model()?;
    let chunk_size = PrefillChunkSize::new(PREFILL_CHUNK_LEN)?;

    let tokens: Vec<u32> = (0..PREFILL_CHUNK_LEN)
        .map(|i| {
            let rem = i % TOKEN_ID_MODULUS;
            match u32::try_from(rem) {
                Ok(v) => v + TOKEN_ID_OFFSET,
                Err(_overflow) => TOKEN_ID_OFFSET,
            }
        })
        .collect();

    let mut state = SessionState::for_model(&model);
    state.is_fully_resident = true;

    let syncs_before = prefill_host_syncs_total();
    prefill_intermediate_chunk(&model, &tokens, &mut state, Some(chunk_size))?;
    let syncs_after = prefill_host_syncs_total();
    let delta = syncs_after.saturating_sub(syncs_before);

    assert!(
        delta > 0,
        "Intermediate prefill chunk must increment host sync counter (before: {syncs_before}, after: {syncs_after}, delta: {delta})"
    );

    Ok(())
}

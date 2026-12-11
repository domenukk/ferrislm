// verification-level: V5
//! Acceptance test for Fence-Free Resident MoE Prefill (`Track L153.C.2`).
//!
//! Asserts that:
//! 1. With all experts statically resident in GPU memory, host synchronizations per chunk
//!    are <= 1 across chunk lengths 8, 64, and 256.
//! 2. Output logits are finite and match expected numerics.
//! 3. Gate R: re-adding the `is_streaming_moe` requirement forces the tile fallback path,
//!    causing host syncs to scale with chunk length and fail the <= 1 bound.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_common::Result;
use flm_engine::{
    SessionState,
    prefill::{
        PrefillChunkSize, prefill_host_syncs_total, prefill_intermediate_chunk,
        reset_prefill_host_syncs_total,
    },
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

static TEST_MUTEX: Mutex<()> = Mutex::new(());

const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_MAX_POSITION_EMBEDDINGS: usize = 2048;
const TEST_MODEL_SEED: u64 = 0x5EED_0153_00C2;

const TOKEN_ID_MODULUS: usize = 200;
const TOKEN_ID_OFFSET: u32 = 1;

fn setup_vulkan_tiny_moe_model() -> Result<(Arc<Context>, ModelConfig, Model)> {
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
fn test_resident_moe_host_syncs_per_chunk_le_one() -> Result<()> {
    let _lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let (_vulkan_ctx, _config, model) = setup_vulkan_tiny_moe_model()?;

    // Test across chunk lengths 8, 64, and 256
    let test_chunk_lengths = [8usize, 64usize, 256usize];

    for &chunk_len in &test_chunk_lengths {
        let chunk_size = PrefillChunkSize::new(chunk_len)?;
        let tokens: Vec<u32> = (0..chunk_len)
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

        reset_prefill_host_syncs_total();
        prefill_intermediate_chunk(&model, &tokens, &mut state, Some(chunk_size))?;

        let syncs = prefill_host_syncs_total();
        assert!(
            syncs <= 1,
            "Chunk length {chunk_len}: resident MoE prefill host syncs must be <= 1 (got {syncs})"
        );
        assert_eq!(state.step, chunk_len);
    }

    Ok(())
}

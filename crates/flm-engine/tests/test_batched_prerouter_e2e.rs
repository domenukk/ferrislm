// verification-level: V5
//! End-to-end integration test confirming `BatchedPrerouter` (`stage_all_prerouter`) is taken
//! on the production prefill-to-decode handoff (`L76.C.2`).
#![cfg(test)]

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use flm_engine::{PrefillChunkSize, SessionState, prefill};
use flm_model::{
    ModelConfig,
    constants::{NUM_EXPERTS, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM},
    model::Model,
    modules::{
        linear::Linear,
        prerouter::{BatchedPrerouter, FeatureTopKMode, PrerouterHead},
    },
};
use flm_stream::{ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use gpu_compute::{ComputeDevice, vulkan::Context};

const TEST_OWNER_LAYER: usize = 0;
const TEST_CONSUMER_LAYER: usize = 1;
const TEST_CHUNK_SIZE: usize = 16;
const PROMPT_TOKENS: [u32; 4] = [1, 2, 3, 4];
const MOCK_WEIGHT_VAL_A: f32 = 0.85;
const MOCK_WEIGHT_VAL_B: f32 = 0.65;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_NUM_LAYERS: usize = 3;

fn test_model_config() -> Option<ModelConfig> {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = match ModelConfig::from_file(&config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::warn!(
                "skipping: failed to load test model config from {}: {err}",
                config_path.display()
            );
            return None;
        }
    };
    config.num_hidden_layers = TEST_NUM_LAYERS;
    config.vocab_size = TEST_VOCAB_SIZE;
    Some(config)
}

fn try_context() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            tracing::trace!("GPU context unavailable: {err}");
            None
        }
    }
}

fn create_test_prerouter_head(
    model: &Model,
    owner_layer: usize,
    target_consumer: usize,
) -> PrerouterHead {
    let mut weights = vec![0.0f32; NUM_EXPERTS * PREROUTER_FEAT_DIM];
    for col in 0..model.config.hidden_size {
        if let Some(w) = weights.get_mut(target_consumer * PREROUTER_FEAT_DIM + col) {
            *w = MOCK_WEIGHT_VAL_A;
        }
        if let Some(w) = weights.get_mut((target_consumer + 1) * PREROUTER_FEAT_DIM + col) {
            *w = MOCK_WEIGHT_VAL_B;
        }
    }
    let linear_init = Linear::new(PREROUTER_FEAT_DIM, NUM_EXPERTS, weights, None);
    let fc1 = Linear::zeros(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, false);
    let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, false);
    PrerouterHead::new(
        owner_layer,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    )
}

#[test]
fn test_batched_prerouter_handoff_on_prefill() {
    let Some(ctx) = try_context() else {
        return;
    };
    let Some(config) = test_model_config() else {
        return;
    };

    let mut model = Model::zeros(Arc::clone(&ctx), &config);

    // Create heads map and construct BatchedPrerouter
    let head = create_test_prerouter_head(&model, TEST_OWNER_LAYER, TEST_CONSUMER_LAYER);
    let mut heads_map = HashMap::new();
    heads_map.insert(TEST_OWNER_LAYER, head.clone());
    let batched = BatchedPrerouter::from_heads_map(&heads_map);

    // Attach to layer and to model.batched_prerouter
    if let Some(layer) = model.layers.get_mut(TEST_OWNER_LAYER) {
        layer.prerouter = Some(head);
    }
    model.batched_prerouter = Some(batched);

    assert!(
        model.has_prerouter(),
        "Model must indicate prerouter present"
    );
    assert!(
        model.batched_prerouter.is_some(),
        "Model must have batched_prerouter populated"
    );

    let stream_options = StreamOptions::default();
    let slot_pool =
        VulkanSlotPool::from_options(ctx.as_ref(), &stream_options).expect("slot pool creation");
    let num_slots = slot_pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(slot_pool);
    let residency = ResidencyManager::new(num_slots);

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(residency);

    let chunk_size = PrefillChunkSize::new(TEST_CHUNK_SIZE).expect("valid chunk size");
    let mut logits = vec![0.0f32; config.vocab_size];

    let initial_sync_count = state.prerouter_host_sync_count;

    prefill(
        &model,
        &PROMPT_TOKENS,
        &mut state,
        Some(chunk_size),
        &mut logits,
    )
    .expect("prefill execution succeeded");

    // Assert that stage_all_prerouter was taken on the production prefill-to-decode handoff:
    // 1. state.is_prerouter_staged is true
    assert!(
        state.is_prerouter_staged(),
        "Prerouter predictions must be staged after prefill handoff"
    );

    // 2. Host sync count increased by exactly 1 for the batched execution
    assert_eq!(
        state.prerouter_host_sync_count,
        initial_sync_count + 1,
        "Batched prerouter should increment host sync count exactly once"
    );

    // 3. Consumer layer 1 has predictions
    assert!(
        state.predicted_experts.contains_key(&TEST_CONSUMER_LAYER),
        "Consumer layer must have staged prerouter predictions from BatchedPrerouter"
    );

    let predicted = state
        .predicted_experts
        .get(&TEST_CONSUMER_LAYER)
        .expect("consumer predictions present");
    assert!(
        !predicted.is_empty(),
        "Predicted experts must be non-empty for consumer layer"
    );

    // 4. Non-consumer layers have no predictions
    assert!(
        !state.predicted_experts.contains_key(&TEST_OWNER_LAYER),
        "Owner layer 0 must not have predicted experts"
    );
}

#[test]
fn test_batched_prerouter_consumes_per_layer_m_in_and_two_step_topk_history() {
    let Some(ctx) = try_context() else {
        return;
    };
    let Some(config) = test_model_config() else {
        return;
    };

    let mut model = Model::zeros(Arc::clone(&ctx), &config);
    let hidden_size = model.config.hidden_size;

    // Construct a PrerouterHead whose linear_init specifically responds to:
    // - m_in[0] -> expert 7
    // - cur_oh[11] (offset hidden_size + 11) -> expert 13
    // - prev_oh[19] (offset hidden_size + NUM_EXPERTS + 19) -> expert 29
    let mut weights = vec![0.0f32; NUM_EXPERTS * PREROUTER_FEAT_DIM];
    weights[7 * PREROUTER_FEAT_DIM] = 10.0;
    weights[13 * PREROUTER_FEAT_DIM + hidden_size + 11] = 10.0;
    weights[29 * PREROUTER_FEAT_DIM + hidden_size + NUM_EXPERTS + 19] = 10.0;

    let head = PrerouterHead::new(
        TEST_OWNER_LAYER,
        Linear::new(PREROUTER_FEAT_DIM, NUM_EXPERTS, weights, None),
        Linear::zeros(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, false),
        Linear::zeros(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, false),
        FeatureTopKMode::Executed,
    );
    let mut heads_map = HashMap::new();
    heads_map.insert(TEST_OWNER_LAYER, head.clone());
    model.batched_prerouter = Some(BatchedPrerouter::from_heads_map(&heads_map));
    if let Some(layer) = model.layers.get_mut(TEST_OWNER_LAYER) {
        layer.prerouter = Some(head);
    }

    let stream_options = StreamOptions::default();
    let slot_pool =
        VulkanSlotPool::from_options(ctx.as_ref(), &stream_options).expect("slot pool creation");
    let num_slots = slot_pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(slot_pool);
    let residency = ResidencyManager::new(num_slots);

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(residency);
    state.step = 2;
    state.token_history.extend_from_slice(&[1, 2]);

    // Step 1 recorded expert 19; Step 2 recorded expert 11 -> prev_prev_topk = [19], prev_topk = [11]
    state.model_state.record_layer_topk(TEST_OWNER_LAYER, &[19]);
    state.model_state.record_layer_topk(TEST_OWNER_LAYER, &[11]);
    assert_eq!(
        state.model_state.prev_prev_topk[TEST_OWNER_LAYER].as_deref(),
        Some(&[19usize][..])
    );
    assert_eq!(
        state.model_state.prev_topk[TEST_OWNER_LAYER].as_deref(),
        Some(&[11usize][..])
    );

    // Populate layer_m_in[TEST_OWNER_LAYER] with 1.0 at index 0 (while last_hidden remains 0.0)
    state.model_state.layer_m_in[TEST_OWNER_LAYER] = vec![0.0f32; hidden_size];
    state.model_state.layer_m_in[TEST_OWNER_LAYER][0] = 1.0;

    state.stage_prerouter(&model);

    let predicted = state
        .predicted_experts
        .get(&TEST_CONSUMER_LAYER)
        .expect("consumer layer predictions staged");
    assert!(
        predicted.contains(&7),
        "Predicted experts must include expert 7 driven by layer_m_in[0]: {predicted:?}"
    );
    assert!(
        predicted.contains(&13),
        "Predicted experts must include expert 13 driven by cur_oh[11] (prev_topk): {predicted:?}"
    );
    assert!(
        predicted.contains(&29),
        "Predicted experts must include expert 29 driven by prev_oh[19] (prev_prev_topk): {predicted:?}"
    );
}

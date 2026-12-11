// verification-level: V5
//! Integration tests for prerouter scoping, prefill tail warming hand-off,
//! and multi-request session reset isolation.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_common::GenerationConfig;
use flm_engine::{Engine, PrefillChunkSize, SessionState, decode_step, prefill, sample_greedy};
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
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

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
    config.num_hidden_layers = 3;
    config.vocab_size = 256;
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

fn attach_test_prerouter_head(model: &mut Model, owner_layer: usize, target_consumer: usize) {
    let mut weights = vec![0.0f32; NUM_EXPERTS * PREROUTER_FEAT_DIM];
    // Populate structured deterministic weights so top-k prediction is non-trivial
    for col in 0..model.config.hidden_size {
        if let Some(w) = weights.get_mut(target_consumer * PREROUTER_FEAT_DIM + col) {
            *w = 0.85;
        }
        if let Some(w) = weights.get_mut((target_consumer + 1) * PREROUTER_FEAT_DIM + col) {
            *w = 0.65;
        }
    }
    let linear_init = Linear::new(PREROUTER_FEAT_DIM, NUM_EXPERTS, weights, None);
    let fc1 = Linear::zeros(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, false);
    let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, false);
    let head = PrerouterHead::new(
        owner_layer,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    );

    if let Some(layer) = model.layers.get_mut(owner_layer) {
        layer.prerouter = Some(head);
    }
}

#[test]
fn test_prerouter_consumer_scoping_and_zero_drop() {
    let Some(ctx) = try_context() else {
        return;
    };
    let Some(config) = test_model_config() else {
        return;
    };

    let mut model = Model::zeros(Arc::clone(&ctx), &config);
    // Attach prerouter to layer 0 targeting consumer layer 1
    attach_test_prerouter_head(&mut model, 0, 1);

    let stream_options = StreamOptions::default();
    let slot_pool = VulkanSlotPool::from_options(ctx.as_ref(), &stream_options).expect("slot pool");
    let num_slots = slot_pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(slot_pool);
    let residency = ResidencyManager::new(num_slots);

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(residency);

    let chunk_size = PrefillChunkSize::new(16).expect("chunk size");
    let prompt_tokens = [1u32, 2, 3, 4];
    let mut logits = vec![0.0f32; config.vocab_size];

    prefill(
        &model,
        &prompt_tokens,
        &mut state,
        Some(chunk_size),
        &mut logits,
    )
    .expect("prefill execution");

    // (a) Consumer layer 1 MUST have staged expert predictions
    println!("DEBUG predicted: {:?}", state.predicted_experts);
    assert!(
        state.predicted_experts.contains_key(&1),
        "Consumer layer 1 must have staged prerouter predictions"
    );
    let staged_layer_1 = state.predicted_experts.get(&1).expect("staged layer 1");
    assert!(
        !staged_layer_1.is_empty(),
        "Staged expert set for consumer layer 1 must not be empty"
    );

    // (b) Non-consumer layers (layer 0 and layer 2) must NOT have staged predictions
    assert!(
        !state.predicted_experts.contains_key(&0),
        "Non-consumer layer 0 must not have staged predictions"
    );
    assert!(
        !state.predicted_experts.contains_key(&2),
        "Layer 2 without owner predicting it must not have staged predictions"
    );
}

#[test]
fn test_prefill_tail_cache_warming_handoff() {
    let Some(ctx) = try_context() else {
        return;
    };
    let Some(config) = test_model_config() else {
        return;
    };

    let mut model_with_prerouter = Model::zeros(Arc::clone(&ctx), &config);
    attach_test_prerouter_head(&mut model_with_prerouter, 0, 1);

    let model_without_prerouter = Model::zeros(Arc::clone(&ctx), &config);

    let stream_options = StreamOptions::default();
    let slot_pool = VulkanSlotPool::from_options(ctx.as_ref(), &stream_options).expect("slot pool");
    let num_slots = slot_pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(slot_pool);
    let residency = ResidencyManager::new(num_slots);

    let mut state_prerouter = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(residency);

    let mut state_baseline = SessionState::from_config(&config);

    let chunk_size = PrefillChunkSize::new(16).expect("chunk size");
    let prompt_tokens = [10u32, 20, 30];
    let mut logits_prerouter = vec![0.0f32; config.vocab_size];
    let mut logits_baseline = vec![0.0f32; config.vocab_size];

    prefill(
        &model_with_prerouter,
        &prompt_tokens,
        &mut state_prerouter,
        Some(chunk_size),
        &mut logits_prerouter,
    )
    .expect("prefill prerouter");

    prefill(
        &model_without_prerouter,
        &prompt_tokens,
        &mut state_baseline,
        Some(chunk_size),
        &mut logits_baseline,
    )
    .expect("prefill baseline");

    // After prefill, test decode step 0 produces identical greedy token
    let token_prerouter = sample_greedy(&logits_prerouter).expect("sample prerouter");
    let token_baseline = sample_greedy(&logits_baseline).expect("sample baseline");
    assert_eq!(
        token_prerouter, token_baseline,
        "Prefill token output must match between prerouter-enabled and baseline models"
    );

    // Run first decode step
    let mut decode_logits_prerouter = vec![0.0f32; config.vocab_size];
    let mut decode_logits_baseline = vec![0.0f32; config.vocab_size];

    decode_step(
        &model_with_prerouter,
        token_prerouter,
        &mut state_prerouter,
        &mut decode_logits_prerouter,
    )
    .expect("decode step prerouter");

    decode_step(
        &model_without_prerouter,
        token_baseline,
        &mut state_baseline,
        &mut decode_logits_baseline,
    )
    .expect("decode step baseline");

    let next_token_prerouter =
        sample_greedy(&decode_logits_prerouter).expect("sample next prerouter");
    let next_token_baseline = sample_greedy(&decode_logits_baseline).expect("sample next baseline");
    assert_eq!(
        next_token_prerouter, next_token_baseline,
        "First decode step token must match with position-0 fallback parity"
    );
}

#[test]
fn test_multi_request_session_reset_isolation() {
    let Some(ctx) = try_context() else {
        return;
    };
    let Some(config) = test_model_config() else {
        return;
    };

    let mut model = Model::zeros(Arc::clone(&ctx), &config);
    attach_test_prerouter_head(&mut model, 0, 1);
    let model = Arc::new(model);

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let gen_config = GenerationConfig::default();

    let engine = Engine::new(
        Arc::clone(&model),
        Arc::clone(&tokenizer),
        gen_config.clone(),
    )
    .expect("engine construction must succeed");
    let mut session = SessionState::from_config(&config);
    let chunk_size = PrefillChunkSize::new(16).expect("chunk size");

    // Request 1: Prompt [1, 2, 3] -> generate 3 tokens
    let prompt_1 = [1u32, 2, 3];
    let mut logits_1 = vec![0.0f32; config.vocab_size];
    prefill(
        &model,
        &prompt_1,
        &mut session,
        Some(chunk_size),
        &mut logits_1,
    )
    .expect("prefill req 1");
    let mut tokens_1 = Vec::new();
    let mut cur_token = sample_greedy(&logits_1).expect("sample req 1");
    tokens_1.push(cur_token);
    for _ in 0..2 {
        let mut step_logits = vec![0.0f32; config.vocab_size];
        decode_step(&model, cur_token, &mut session, &mut step_logits).expect("decode req 1");
        cur_token = sample_greedy(&step_logits).expect("sample step req 1");
        tokens_1.push(cur_token);
    }
    assert_eq!(tokens_1.len(), 3);

    // Verify session has accumulated state
    assert_ne!(session.token_history.len(), 0);
    assert!(session.step > 0);

    // Reset session for Request 2
    session.reset();
    assert_eq!(session.step, 0);
    assert_eq!(session.token_history.len(), 0);
    assert!(session.predicted_experts.is_empty());

    // Request 2: Prompt [4, 5, 6] -> generate 3 tokens on recycled session
    let prompt_2 = [4u32, 5, 6];
    let mut logits_2 = vec![0.0f32; config.vocab_size];
    prefill(
        &model,
        &prompt_2,
        &mut session,
        Some(chunk_size),
        &mut logits_2,
    )
    .expect("prefill req 2");
    let mut tokens_2_recycled = Vec::new();
    let mut cur_token_2 = sample_greedy(&logits_2).expect("sample req 2");
    tokens_2_recycled.push(cur_token_2);
    for _ in 0..2 {
        let mut step_logits = vec![0.0f32; config.vocab_size];
        decode_step(&model, cur_token_2, &mut session, &mut step_logits).expect("decode req 2");
        cur_token_2 = sample_greedy(&step_logits).expect("sample step req 2");
        tokens_2_recycled.push(cur_token_2);
    }

    // Fresh engine execution for Prompt [4, 5, 6]
    let fresh_engine = Engine::new(Arc::clone(&model), Arc::clone(&tokenizer), gen_config)
        .expect("engine construction must succeed");
    let mut fresh_session = SessionState::from_config(&config);
    let mut logits_fresh = vec![0.0f32; config.vocab_size];
    prefill(
        &model,
        &prompt_2,
        &mut fresh_session,
        Some(chunk_size),
        &mut logits_fresh,
    )
    .expect("prefill fresh");
    let mut tokens_2_fresh = Vec::new();
    let mut cur_token_fresh = sample_greedy(&logits_fresh).expect("sample fresh");
    tokens_2_fresh.push(cur_token_fresh);
    for _ in 0..2 {
        let mut step_logits = vec![0.0f32; config.vocab_size];
        decode_step(
            &model,
            cur_token_fresh,
            &mut fresh_session,
            &mut step_logits,
        )
        .expect("decode fresh");
        cur_token_fresh = sample_greedy(&step_logits).expect("sample step fresh");
        tokens_2_fresh.push(cur_token_fresh);
    }

    // Isolation check: Recycled session MUST match fresh session 100% bit-identically
    assert_eq!(
        tokens_2_recycled, tokens_2_fresh,
        "Recycled session after reset() must produce identical tokens to fresh session"
    );
    assert_eq!(
        fresh_engine.tokenizer.encode("test", false).is_ok(),
        engine.tokenizer.encode("test", false).is_ok()
    );
}

#[test]
fn test_stage_all_prerouter_sync_count_and_streaming_skip() {
    let Some(ctx) = try_context() else {
        return;
    };
    let Some(config) = test_model_config() else {
        return;
    };

    let mut model = Model::zeros(Arc::clone(&ctx), &config);
    attach_test_prerouter_head(&mut model, 0, 1);

    let mut heads_map = std::collections::HashMap::new();
    if let Some(ref head) = model.layers[0].prerouter {
        heads_map.insert(0, head.clone());
    }
    let batched = BatchedPrerouter::from_heads_map(&heads_map);

    // Case 1: Staged streaming disabled (no SlotPool or ResidencyManager)
    let mut state_no_streaming = SessionState::from_config(&config);
    state_no_streaming.token_history.push(1);
    state_no_streaming.step = 1;
    state_no_streaming.model_state.last_hidden = vec![0.5f32; config.hidden_size];

    state_no_streaming.stage_all_prerouter(&model, &batched);

    // Host sync count MUST be 0 when streaming is disabled
    assert_eq!(
        state_no_streaming.prerouter_host_sync_count, 0,
        "Host sync count must be 0 when streaming is disabled"
    );
    assert!(
        state_no_streaming.predicted_experts.is_empty(),
        "Predicted experts must remain empty when streaming is disabled"
    );
    assert!(
        state_no_streaming.predicted_logits.contains_key(&1),
        "Predicted logits should be populated"
    );

    // Case 2: Staged streaming enabled (SlotPool + ResidencyManager attached)
    let stream_options = StreamOptions::default();
    let slot_pool = VulkanSlotPool::from_options(ctx.as_ref(), &stream_options).expect("slot pool");
    let num_slots = slot_pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(slot_pool);
    let residency = ResidencyManager::new(num_slots);

    let mut state_streaming = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(residency);
    state_streaming.token_history.push(1);
    state_streaming.step = 1;
    state_streaming.model_state.last_hidden = vec![0.5f32; config.hidden_size];

    state_streaming.stage_all_prerouter(&model, &batched);

    // Host sync count MUST increment by 1 when streaming is enabled
    assert_eq!(
        state_streaming.prerouter_host_sync_count, 1,
        "Host sync count must increment to 1 when streaming is enabled"
    );
    assert_eq!(
        state_streaming.predicted_experts.len(),
        1,
        "Predicted experts must be populated for consumer layer 1"
    );
    assert!(
        state_streaming.predicted_experts.contains_key(&1),
        "Consumer layer 1 experts must be staged"
    );
}

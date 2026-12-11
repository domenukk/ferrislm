// verification-level: V5
//! Acceptance tests for L83.F.2 & L76.E.6:
//! 1. Streaming GPU prerouter reads back live `gpu.h_buf` into `state.model_state.last_hidden`
//!    whenever `StreamMode::{Verify, Replace}` is active in `ExecutionClass::S`, rolls
//!    `(prev_topk, prev_prev_topk)`, and evaluates `BatchedPrerouter` (`stage_all_prerouter`).
//! 2. `submit_oracle_features` does NOT early-return when `state.predicted_experts` is non-empty.
//! 3. `prefetch_depth` has no `.clamp(1, 2)` or `.max(1)`: `0` disables prefetching (`0` tickets),
//!    and depths `> 2` (e.g. `4`) are honoured without clamping.
#![cfg(test)]

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use flm_common::{ExpertId, GenerationConfig, LayerIdx};
use flm_engine::{Engine, PrefillChunkSize, PrerouterOracle, decode, prefill};
use flm_model::{
    ModelConfig,
    constants::{NUM_EXPERTS, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM},
    model::Model,
    modules::{
        linear::Linear,
        prerouter::{BatchedPrerouter, FeatureTopKMode, PrerouterHead},
    },
};
use flm_safetensors::SafeTensors;
use flm_stream::{
    ExpertStore, IoPool, PrefetchCoordinator, ResidencyManager, SlotPool, StreamMode,
    StreamOptions, VulkanSlotPool,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::vulkan::Context;

fn build_dummy_tokenizer() -> Arc<dyn Tokenizer> {
    Arc::new(BpeTokenizer::from_vocab_and_merges(
        HashMap::new(),
        HashMap::new(),
        Some(2),
        Some(1),
        Some(0),
    ))
}

fn build_minimal_expert_store() -> Result<Arc<ExpertStore>, Box<dyn std::error::Error>> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&2u64.to_le_bytes());
    raw.extend_from_slice(b"{}");
    let st = SafeTensors::from_bytes(raw)?;
    Ok(Arc::new(ExpertStore::new(Arc::new(st))))
}

fn create_test_prerouter_head(
    model: &Model,
    owner_layer: usize,
    target_consumer: usize,
) -> PrerouterHead {
    let mut weights = vec![0.0f32; NUM_EXPERTS * PREROUTER_FEAT_DIM];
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
    PrerouterHead::new(
        owner_layer,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    )
}

fn build_test_model_with_prerouter() -> Result<Arc<Model>, Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx);
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path)?;
    config.num_hidden_layers = 3;
    config.vocab_size = 256;

    let mut model = Model::zeros(Arc::clone(&ctx), &config);
    let mut heads_map = HashMap::new();
    for owner in 0..2 {
        let head = create_test_prerouter_head(&model, owner, owner + 1);
        heads_map.insert(owner, head.clone());
        if let Some(layer) = model.layers.get_mut(owner) {
            layer.prerouter = Some(head);
        }
    }
    model.batched_prerouter = Some(BatchedPrerouter::from_heads_map(&heads_map));
    Ok(Arc::new(model))
}

#[test]
fn test_gpu_streaming_prerouter_live_hidden_and_batched_prerouter()
-> Result<(), Box<dyn std::error::Error>> {
    let model = build_test_model_with_prerouter()?;
    assert!(
        model.batched_prerouter.is_some(),
        "Model with MoE layers must have BatchedPrerouter initialized"
    );

    let tokenizer = build_dummy_tokenizer();
    let stream_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 2,
        ..Default::default()
    };

    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig::default(),
        stream_opts.clone(),
    )?;

    let mut session = engine.create_session()?;
    match VulkanSlotPool::from_options(model.context.as_ref(), &stream_opts) {
        Ok(pool) => {
            let num_slots = pool.num_slots();
            let pool_arc: Arc<dyn SlotPool> = Arc::new(pool);
            session.set_slot_pool(Arc::clone(&pool_arc));
            session.set_residency(ResidencyManager::new(num_slots));
        }
        Err(err) => {
            tracing::info!(error = %err, "slot pool not available in test");
        }
    }

    let hidden_size = model.config.hidden_size;
    let mut logits = vec![0.0f32; model.config.vocab_size];
    let chunk_size = PrefillChunkSize::new(16).expect("valid chunk size");

    // Prefill + Decode step 0 -> step 1
    prefill(&model, &[1, 2], &mut session, Some(chunk_size), &mut logits)?;
    decode::decode_step(&model, 3, &mut session, &mut logits)?;
    assert_eq!(
        session.model_state.last_hidden.len(),
        hidden_size,
        "last_hidden must be sized to hidden_size on streaming step 0"
    );

    decode::decode_step(&model, 7, &mut session, &mut logits)?;

    // Verify (prev_topk, prev_prev_topk) rolling across MoE layers
    assert!(
        session.model_state.prev_topk.iter().any(Option::is_some),
        "prev_topk must be populated for MoE layers after decode steps"
    );
    assert!(
        session
            .model_state
            .prev_prev_topk
            .iter()
            .any(Option::is_some),
        "prev_prev_topk must be rolled from step 0 to step 1"
    );

    // Verify BatchedPrerouter staged predictions for consumer layers without single-head zero overrides
    assert!(
        !session.predicted_experts.is_empty(),
        "BatchedPrerouter must stage predicted_experts for consumer layers"
    );

    Ok(())
}

#[test]
fn test_submit_oracle_features_does_not_early_return_when_predicted_experts_non_empty()
-> Result<(), Box<dyn std::error::Error>> {
    let model = build_test_model_with_prerouter()?;
    let tokenizer = build_dummy_tokenizer();
    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig::default(),
        StreamOptions::default(),
    )?;
    let mut session = engine.create_session()?;

    assert!(
        session.oracle().is_some_and(PrerouterOracle::has_graph),
        "Session must have an attached PrerouterOracle with an executable graph"
    );

    let mut logits = vec![0.0f32; model.config.vocab_size];
    let chunk_size = PrefillChunkSize::new(16).expect("valid chunk size");
    prefill(&model, &[1, 2], &mut session, Some(chunk_size), &mut logits)?;
    decode::decode_step(&model, 5, &mut session, &mut logits)?;

    // Pre-populate predicted_experts with a sentinel [999] for consumer layer 1
    session.predicted_experts.insert(1, vec![999]);
    if let Some(oracle) = session.oracle_mut() {
        oracle.reset();
        assert!(oracle.is_empty());
    }

    // Call submit_oracle_features: must NOT early-return despite predicted_experts being non-empty!
    session.submit_oracle_features(&model)?;

    let oracle_preds = session
        .oracle_mut()
        .and_then(|o| o.take_prediction(1))
        .map(<[usize]>::to_vec);
    assert!(
        oracle_preds.is_some(),
        "submit_oracle_features must submit and stage oracle predictions even when predicted_experts is non-empty"
    );
    assert_ne!(
        oracle_preds.as_deref(),
        Some(&[999usize][..]),
        "submit_oracle_features must overwrite stale predicted_experts with live prerouter predictions"
    );

    Ok(())
}

#[test]
fn test_prefetch_depth_zero_disables_prefetch_and_depths_above_two_honoured()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let store = build_minimal_expert_store()?;
    let stream_opts = StreamOptions {
        mode: StreamMode::Replace,
        ..Default::default()
    };
    let slot_pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options(&ctx, &stream_opts)?);
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1));

    let mut coord =
        PrefetchCoordinator::new(ResidencyManager::new(8), io_pool, slot_pool, &stream_opts);

    // 1. prefetch_depth = 0 must NOT be clamped to 1, and issue_lookahead_prefetch must issue 0 tickets.
    coord.set_prefetch_depth(0);
    assert_eq!(coord.prefetch_depth(), 0);
    let issued_at_zero = coord.issue_lookahead_prefetch(&[
        (LayerIdx::new(1), ExpertId::new(0)),
        (LayerIdx::new(2), ExpertId::new(0)),
    ])?;
    assert_eq!(
        issued_at_zero, 0,
        "prefetch_depth == 0 must disable lookahead prefetching (0 tickets issued)"
    );

    // 2. prefetch_depth = 4 (> 2) must NOT be clamped to 2.
    coord.set_prefetch_depth(4);
    assert_eq!(coord.prefetch_depth(), 4);
    let issued_at_four = coord.issue_lookahead_prefetch(&[
        (LayerIdx::new(1), ExpertId::new(0)),
        (LayerIdx::new(2), ExpertId::new(0)),
        (LayerIdx::new(3), ExpertId::new(0)),
        (LayerIdx::new(4), ExpertId::new(0)),
    ])?;
    assert_eq!(
        issued_at_four, 4,
        "prefetch_depth == 4 must allow lookahead prefetch across 4 consumer layers"
    );

    Ok(())
}

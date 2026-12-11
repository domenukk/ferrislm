// verification-level: V4
//! Acceptance tests for L83.F.3 in `flm-engine`:
//! Automatic construction and attachment of `PrerouterOracle` during `Engine` initialization
//! when prerouter heads are present, and unification of `submit_oracle_features` with
//! `stage_layer_prerouter` on `layer.prerouter.is_some`.
#![cfg(test)]

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use flm_common::GenerationConfig;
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
use flm_stream::StreamOptions;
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

#[test]
fn test_engine_auto_attaches_prerouter_oracle_and_stages_predictions()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx);
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path)?;
    config.num_hidden_layers = 3;
    config.vocab_size = 256;

    let mut model = Model::zeros(Arc::clone(&ctx), &config);
    let head = create_test_prerouter_head(&model, 0, 1);
    let mut heads_map = HashMap::new();
    heads_map.insert(0, head.clone());
    if let Some(layer) = model.layers.get_mut(0) {
        layer.prerouter = Some(head);
    }
    model.batched_prerouter = Some(BatchedPrerouter::from_heads_map(&heads_map));
    let model = Arc::new(model);

    let tokenizer = build_dummy_tokenizer();
    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig::default(),
        StreamOptions::default(),
    )?;

    // 1. Engine must automatically construct and attach PrerouterOracle when model.has_prerouter is true.
    assert!(
        model.has_prerouter(),
        "Model must indicate prerouter heads present"
    );
    let engine_oracle = engine
        .oracle()
        .expect("Engine must automatically attach PrerouterOracle when model has prerouter heads");
    assert!(
        engine_oracle.has_graph(),
        "Automatically attached PrerouterOracle must have an executable prepared graph"
    );

    // 2. Sessions created by Engine must inherit the active PrerouterOracle.
    let mut session = engine.create_session()?;
    assert!(
        session.oracle().is_some_and(PrerouterOracle::has_graph),
        "SessionState created by Engine::create_session must inherit active PrerouterOracle"
    );

    // 3. Running decode steps must stage and resolve predictions in PrerouterOracle for consumer layers.
    let mut logits = vec![0.0f32; model.config.vocab_size];
    let chunk_size = PrefillChunkSize::new(16).expect("valid chunk size");
    prefill(&model, &[1, 2], &mut session, Some(chunk_size), &mut logits)?;
    decode::decode_step(&model, 11, &mut session, &mut logits)?;
    let oracle = session
        .oracle_mut()
        .expect("Session must retain PrerouterOracle after decode step");
    let consumer_1_preds = oracle.take_prediction(1).expect(
        "PrerouterOracle must have predictions ready for consumer layer 1 after decode step",
    );
    assert_eq!(
        consumer_1_preds.len(),
        model.config.num_experts_per_tok,
        "Predicted expert count must equal num_experts_per_tok"
    );

    Ok(())
}

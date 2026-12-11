// verification-level: V5
//! Gate R for `L164.D.1` and `L164.D.3`: single-token GPU decode finalization.
//!
//! - `D.1`: a sustained Trap T1 overflow fails the step with
//!   [`flm_common::Error::NumericOverflow`] (it used to reset the session and return `Ok`).
//! - `D.3`: every `MoE` layer records its own routed top-k each token, on both the direct
//!   (`finalize_token_sync_direct`) and the ticketed (`consume_token_readback`) path. The
//!   fully-resident fast path used to copy the last layer's `router.indices` into every layer
//!   once and never refresh it.
//!
//! All fixtures are seeded random (non-zero) models on the Vulkan device.
#![cfg(test)]

use std::{collections::BTreeSet, sync::Arc};

use flm_common::GenerationConfig;
use flm_engine::{
    Engine, SessionState, decode_step_async, decode_step_native,
    state_machine::SUSTAINED_OVERFLOW_THRESHOLD,
};
use flm_model::{MlpModule, ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

/// Seed of the random tiny model.
const MODEL_SEED: u64 = 0x1164_D013_5EED;
/// Decoder layers: layer 0 is dense, layers `1..4` are `MoE`.
const NUM_LAYERS: usize = 4;
/// Tokens decoded in sequence by the routing tests.
const DECODE_TOKENS: [u32; 2] = [42, 99];
/// Trap T1 clip bound, far above any activation of the seeded model.
const HIDDEN_CLIP: f32 = 1.0e4;
/// Guard count injected for a step that must stay below the sustained threshold.
const BELOW_THRESHOLD_FIRES: usize = 1;

fn vulkan_device() -> Arc<dyn ComputeDevice> {
    Arc::new(Context::new().expect("Vulkan Context::new must succeed in the test environment"))
}

fn seeded_model(hidden_clip: Option<f32>) -> (ModelConfig, Arc<Model>) {
    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        ..TinyModelSpec::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        vulkan_device(),
        &config,
        MODEL_SEED,
    );
    model.hidden_clip = hidden_clip;
    (config, Arc::new(model))
}

fn build_engine(model: &Arc<Model>) -> Engine {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    Engine::new(Arc::clone(model), tokenizer, GenerationConfig::default())
        .expect("engine construction")
}

fn sustained_threshold(model: &Model) -> usize {
    SUSTAINED_OVERFLOW_THRESHOLD * model.layers.len()
}

fn inject_clip_fires(session: &mut SessionState, model: &Model, fires: usize) {
    let fires = u32::try_from(fires).expect("fire count fits u32");
    session
        .ensure_gpu_state(model)
        .expect("gpu state")
        .clip_counter_buf
        .write(&[fires])
        .expect("inject clip guard fires");
}

fn assert_numeric_overflow(
    result: flm_common::Result<()>,
    threshold: usize,
    session: &SessionState,
) {
    let err = result.expect_err("sustained overflow must fail the decode step");
    assert!(
        matches!(
            err,
            flm_common::Error::NumericOverflow { fired, threshold: t } if t == threshold && fired >= threshold
        ),
        "expected NumericOverflow with threshold {threshold}, got {err:?}"
    );
    assert_eq!(session.step, 0, "overflow must reset the session step");
    assert!(
        session.token_history.is_empty(),
        "overflow must clear the token history"
    );
}

#[test]
fn sustained_overflow_fails_native_decode_with_typed_error() {
    let (config, model) = seeded_model(Some(HIDDEN_CLIP));
    let engine = build_engine(&model);
    let mut session = engine.create_session().expect("session");
    let mut logits = vec![0.0f32; config.vocab_size];
    let threshold = sustained_threshold(&model);

    inject_clip_fires(&mut session, &model, BELOW_THRESHOLD_FIRES);
    decode_step_native(&model, DECODE_TOKENS[0], &mut session, &mut logits)
        .expect("a sub-threshold guard count must not fail the step");
    assert_eq!(session.step, 1);

    inject_clip_fires(&mut session, &model, threshold);
    let result = decode_step_native(&model, DECODE_TOKENS[1], &mut session, &mut logits);
    assert_numeric_overflow(result, threshold, &session);
}

#[test]
fn sustained_overflow_fails_async_decode_with_typed_error() {
    let (config, model) = seeded_model(Some(HIDDEN_CLIP));
    let engine = build_engine(&model);
    let mut session = engine.create_session().expect("session");
    let mut logits = vec![0.0f32; config.vocab_size];
    let threshold = sustained_threshold(&model);

    inject_clip_fires(&mut session, &model, BELOW_THRESHOLD_FIRES);
    futures::executor::block_on(decode_step_async(
        &model,
        DECODE_TOKENS[0],
        &mut session,
        &mut logits,
    ))
    .expect("a sub-threshold guard count must not fail the step");
    assert_eq!(session.step, 1);

    inject_clip_fires(&mut session, &model, threshold);
    let result = futures::executor::block_on(decode_step_async(
        &model,
        DECODE_TOKENS[1],
        &mut session,
        &mut logits,
    ));
    assert_numeric_overflow(result, threshold, &session);
}

/// `(layer, recorded expert ids)` for every `MoE` layer, validated for shape and range.
fn recorded_moe_routes(model: &Model, session: &SessionState) -> Vec<(usize, Vec<usize>)> {
    model
        .layers
        .iter()
        .enumerate()
        .filter_map(|(layer, decoder_layer)| match &decoder_layer.mlp {
            MlpModule::Moe(moe) => Some((layer, moe)),
            MlpModule::Dense(_) => None,
        })
        .map(|(layer, moe)| {
            let ids = session
                .model_state
                .prev_topk
                .get(layer)
                .and_then(Option::as_ref)
                .unwrap_or_else(|| panic!("MoE layer {layer} recorded no routing"))
                .clone();
            assert_eq!(ids.len(), moe.top_k, "layer {layer} routing length");
            assert!(
                ids.iter().all(|&id| id < moe.num_experts),
                "layer {layer} routing {ids:?} out of range"
            );
            let unique: BTreeSet<usize> = ids.iter().copied().collect();
            assert_eq!(
                unique.len(),
                ids.len(),
                "layer {layer} routing has duplicates"
            );
            (layer, ids)
        })
        .collect()
}

#[test]
fn every_moe_layer_records_its_own_routing_each_token() {
    let (config, model) = seeded_model(None);
    let engine = build_engine(&model);
    let mut native = engine.create_session().expect("native session");
    let mut ticketed = engine.create_session().expect("ticketed session");
    let mut native_logits = vec![0.0f32; config.vocab_size];
    let mut ticketed_logits = vec![0.0f32; config.vocab_size];

    let mut previous: Option<Vec<(usize, Vec<usize>)>> = None;
    for token in DECODE_TOKENS {
        decode_step_native(&model, token, &mut native, &mut native_logits)
            .expect("native decode step");
        futures::executor::block_on(decode_step_async(
            &model,
            token,
            &mut ticketed,
            &mut ticketed_logits,
        ))
        .expect("async decode step");

        let routes = recorded_moe_routes(&model, &native);
        let distinct: BTreeSet<BTreeSet<usize>> = routes
            .iter()
            .map(|(_, ids)| ids.iter().copied().collect())
            .collect();
        assert!(
            distinct.len() > 1,
            "token {token}: every MoE layer recorded the same routing {routes:?}"
        );
        assert_eq!(
            recorded_moe_routes(&model, &ticketed),
            routes,
            "token {token}: ticketed finalization must record the same per-layer routing"
        );
        if let Some(prev_routes) = &previous {
            for (layer, prev_ids) in prev_routes {
                assert_eq!(
                    native
                        .model_state
                        .prev_prev_topk
                        .get(*layer)
                        .and_then(Option::as_ref),
                    Some(prev_ids),
                    "token {token}: layer {layer} must roll the previous token's routing"
                );
            }
        }
        previous = Some(routes);
    }
}

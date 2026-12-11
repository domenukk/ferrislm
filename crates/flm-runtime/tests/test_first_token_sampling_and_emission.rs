// verification-level: V5
//! Regression tests for first-token greedy decoding and the single emission of the first token.
//!
//! - Only architectures whose quirks set `first_token_greedy` decode the first token greedily; the
//!   runtime used to force greedy for every architecture through a request field defaulting to
//!   `true`.
//! - With thinking enabled, the first token used to be emitted twice: once as `Reasoning` and once
//!   as `Delta` (which the serve layer parses for think tags itself).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeSet,
    sync::{Arc, atomic::AtomicBool},
};

use flm_engine::{Engine, SessionState};
use flm_model::{Model, ModelConfig};
use flm_runtime::{FinishReason, GenerateRequest, TokenEvent, run_decode_loop};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::mpsc;

const TEST_VOCAB_SIZE: usize = 2048;
const TEST_NUM_LAYERS: usize = 1;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;

const ARGMAX_TOKEN_ID: u32 = 7;
const RUNNER_UP_TOKEN_ID: u32 = 9;
const ARGMAX_LOGIT: f32 = 10.0;
/// Close enough to the argmax that temperature-1 sampling picks it about 45% of the time.
const RUNNER_UP_LOGIT: f32 = 9.8;
const BACKGROUND_LOGIT: f32 = -30.0;
const SAMPLING_TEMPERATURE: f32 = 1.0;
/// With 32 seeds, never seeing the runner-up under stochastic sampling has probability ~1e-8.
const SEED_COUNT: u64 = 32;
const SINGLE_TOKEN: usize = 1;
const CHANNEL_CAPACITY: usize = 64;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn tiny_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    Ok(ModelConfig::from_json_str(&spec.config_json_string())?)
}

/// CPU dummy engine whose architecture quirk `first_token_greedy` is `first_token_greedy`.
fn engine_with_first_token_greedy(
    first_token_greedy: bool,
) -> Result<Engine, Box<dyn std::error::Error>> {
    let config = tiny_config()?;
    let device = flm_engine::select_compute_device(flm_engine::DevicePreference::Cpu)?;
    let model = Model::zeros(device, &config);
    let mut spec = model.spec().clone();
    spec.quirks.first_token_greedy = first_token_greedy;
    Ok(Engine::new(
        Arc::new(model.with_spec(spec)),
        Arc::new(BpeTokenizer::dummy()),
        flm_common::GenerationConfig::default(),
    )?)
}

fn two_candidate_logits() -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut logits = vec![BACKGROUND_LOGIT; TEST_VOCAB_SIZE];
    for (token, value) in [
        (ARGMAX_TOKEN_ID, ARGMAX_LOGIT),
        (RUNNER_UP_TOKEN_ID, RUNNER_UP_LOGIT),
    ] {
        let slot = logits
            .get_mut(usize::try_from(token)?)
            .ok_or("candidate token outside vocab")?;
        *slot = value;
    }
    Ok(logits)
}

fn drain(event_rx: &mut mpsc::Receiver<TokenEvent>) -> Vec<TokenEvent> {
    let mut events = Vec::new();
    while let Ok(event) = event_rx.try_recv() {
        events.push(event);
    }
    events
}

/// Decode exactly one token from `two_candidate_logits` and return the emitted events.
fn decode_first_token(
    engine: &Engine,
    req: &GenerateRequest,
) -> Result<Vec<TokenEvent>, Box<dyn std::error::Error>> {
    let mut session = SessionState::for_model(&engine.model);
    let mut logits = two_candidate_logits()?;
    let (event_tx, mut event_rx) = mpsc::channel(CHANNEL_CAPACITY);
    let cancel_token = Arc::new(AtomicBool::new(false));
    let (reason, count) = run_decode_loop(
        engine,
        req,
        &mut session,
        &mut logits,
        &event_tx,
        &cancel_token,
    );
    assert_eq!(reason, FinishReason::Length);
    assert_eq!(
        usize::try_from(count).expect("token count fits in usize"),
        SINGLE_TOKEN
    );
    Ok(drain(&mut event_rx))
}

fn delta_tokens(events: &[TokenEvent]) -> Vec<u32> {
    events
        .iter()
        .filter_map(|event| match event {
            TokenEvent::Delta { token, .. } => Some(token.get()),
            _ => None,
        })
        .collect()
}

fn first_tokens_over_seeds(engine: &Engine) -> Result<BTreeSet<u32>, Box<dyn std::error::Error>> {
    let mut seen = BTreeSet::new();
    for seed in 0..SEED_COUNT {
        let req = GenerateRequest {
            max_tokens: Some(SINGLE_TOKEN),
            temperature: SAMPLING_TEMPERATURE,
            seed: Some(seed),
            ..GenerateRequest::default()
        };
        let tokens = delta_tokens(&decode_first_token(engine, &req)?);
        assert_eq!(tokens.len(), SINGLE_TOKEN);
        seen.extend(tokens);
    }
    Ok(seen)
}

#[test]
fn first_token_is_sampled_when_architecture_does_not_force_greedy() -> TestResult {
    let engine = engine_with_first_token_greedy(false)?;
    let seen = first_tokens_over_seeds(&engine)?;
    assert_eq!(
        seen,
        BTreeSet::from([ARGMAX_TOKEN_ID, RUNNER_UP_TOKEN_ID]),
        "temperature-1 sampling of the first token must reach the runner-up"
    );
    Ok(())
}

#[test]
fn first_token_is_greedy_when_architecture_forces_it() -> TestResult {
    let engine = engine_with_first_token_greedy(true)?;
    let seen = first_tokens_over_seeds(&engine)?;
    assert_eq!(seen, BTreeSet::from([ARGMAX_TOKEN_ID]));
    Ok(())
}

#[test]
fn first_token_emitted_once_with_thinking_enabled() -> TestResult {
    let engine = engine_with_first_token_greedy(true)?;
    let req = GenerateRequest {
        max_tokens: Some(SINGLE_TOKEN),
        greedy: true,
        enable_thinking: Some(true),
        ..GenerateRequest::default()
    };
    let events = decode_first_token(&engine, &req)?;
    assert_eq!(delta_tokens(&events), vec![ARGMAX_TOKEN_ID]);
    let reasoning_events = events
        .iter()
        .filter(|event| matches!(event, TokenEvent::Reasoning { .. }))
        .count();
    assert_eq!(
        reasoning_events, 0,
        "the first token must not be duplicated on the reasoning channel"
    );
    Ok(())
}

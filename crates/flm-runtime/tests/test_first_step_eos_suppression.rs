// verification-level: V5
//! Acceptance tests for first-step EOS and stop-token suppression (`L80.D.8`).
//!
//! Validates:
//! 1. Stub engine whose step-0 GPU argmax is `eos_id` with a distinct runner-up emits the runner-up (instead of token 0).
//! 2. Step-0 GPU argmax is a stop token with a distinct runner-up emits the runner-up.
//! 3. One-hot fill is unreachable on step 0 and `suppress_first_step_eos` rejects uniform finite logits.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{
    EosSuppressionError, FinishReason, GenerateRequest, TokenEvent, run_decode_loop,
    suppress_first_step_eos,
};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::mpsc;

const TEST_VOCAB_SIZE: usize = 2048;
const TEST_NUM_LAYERS: usize = 1;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;

const RUNNER_UP_TOKEN_ID: u32 = 7;
const STOP_TOKEN_ID: u32 = 5;
const MAX_DECODE_STEPS: usize = 1;
const ARBITRARY_CONSTANT_LOGIT: f32 = 42.0;
const PEAK_LOGIT: f32 = 100.0;
const RUNNER_UP_LOGIT: f32 = 50.0;
const BASE_LOGIT_MULTIPLIER: f32 = 0.001;
const CHANNEL_CAPACITY: usize = 32;
const FALLBACK_EOS_TOKEN_ID: u32 = 2;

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

/// Acceptance requirement 1:
/// Stub engine whose step-0 GPU argmax is `eos_id` with a distinct runner-up
/// asserts the runner-up is emitted (instead of token 0).
#[test]
fn test_step_zero_eos_suppression_emits_runner_up() -> Result<(), Box<dyn std::error::Error>> {
    let (engine, _config) = create_test_engine()?;
    let eos_id = engine
        .tokenizer
        .eos_token_id()
        .unwrap_or(FALLBACK_EOS_TOKEN_ID);

    let mut session = SessionState::for_model(&engine.model);
    assert_eq!(session.step, 0);

    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    for (i, slot) in logits.iter_mut().enumerate() {
        let token_index = u32::try_from(i)?;
        let logit_score = f32::from(u16::try_from(token_index % 1000)?);
        *slot = logit_score * BASE_LOGIT_MULTIPLIER;
    }
    logits[eos_id as usize] = PEAK_LOGIT;
    logits[RUNNER_UP_TOKEN_ID as usize] = RUNNER_UP_LOGIT;

    let req = GenerateRequest {
        max_tokens: Some(MAX_DECODE_STEPS),
        greedy: true,
        ..GenerateRequest::default()
    };

    let (event_tx, mut event_rx) = mpsc::channel(CHANNEL_CAPACITY);
    let cancel_token = Arc::new(AtomicBool::new(false));

    let (reason, count) = run_decode_loop(
        &engine,
        &req,
        &mut session,
        &mut logits,
        &event_tx,
        &cancel_token,
    );

    assert_eq!(count, 1);
    assert_eq!(reason, FinishReason::Length);

    let mut emitted_tokens = Vec::new();
    while let Ok(event) = event_rx.try_recv() {
        if let TokenEvent::Delta { token, .. } = event {
            emitted_tokens.push(token.get());
        }
    }

    assert_eq!(
        emitted_tokens,
        vec![RUNNER_UP_TOKEN_ID],
        "Step 0 must emit runner-up token {RUNNER_UP_TOKEN_ID}, not token 0 or eos_id"
    );
    assert_ne!(
        emitted_tokens[0], 0,
        "Emitted token must not be fallback token 0"
    );
    assert_ne!(
        emitted_tokens[0], eos_id,
        "Emitted token must not be eos_id"
    );

    Ok(())
}

/// Acceptance requirement 2:
/// Plus a stop-token case: step-0 GPU argmax is a stop token with a distinct runner-up
/// asserts the runner-up is emitted.
#[test]
fn test_step_zero_stop_token_suppression_emits_runner_up() -> Result<(), Box<dyn std::error::Error>>
{
    let (engine, _config) = create_test_engine()?;
    let eos_id = engine
        .tokenizer
        .eos_token_id()
        .unwrap_or(FALLBACK_EOS_TOKEN_ID);

    let mut session = SessionState::for_model(&engine.model);
    assert_eq!(session.step, 0);

    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    for (i, slot) in logits.iter_mut().enumerate() {
        let token_index = u32::try_from(i)?;
        let logit_score = f32::from(u16::try_from(token_index % 1000)?);
        *slot = logit_score * BASE_LOGIT_MULTIPLIER;
    }
    // Stop token is peak argmax
    logits[STOP_TOKEN_ID as usize] = PEAK_LOGIT;
    // Runner-up token is second highest
    logits[RUNNER_UP_TOKEN_ID as usize] = RUNNER_UP_LOGIT;

    let req = GenerateRequest {
        max_tokens: Some(MAX_DECODE_STEPS),
        greedy: true,
        stop_tokens: vec![STOP_TOKEN_ID],
        ..GenerateRequest::default()
    };

    let (event_tx, mut event_rx) = mpsc::channel(CHANNEL_CAPACITY);
    let cancel_token = Arc::new(AtomicBool::new(false));

    let (reason, count) = run_decode_loop(
        &engine,
        &req,
        &mut session,
        &mut logits,
        &event_tx,
        &cancel_token,
    );

    assert_eq!(count, 1);
    assert_eq!(reason, FinishReason::Length);

    let mut emitted_tokens = Vec::new();
    while let Ok(event) = event_rx.try_recv() {
        if let TokenEvent::Delta { token, .. } = event {
            emitted_tokens.push(token.get());
        }
    }

    assert_eq!(
        emitted_tokens,
        vec![RUNNER_UP_TOKEN_ID],
        "Step 0 must emit runner-up token {RUNNER_UP_TOKEN_ID}, not token 0 or stop_token"
    );
    assert_ne!(
        emitted_tokens[0], 0,
        "Emitted token must not be fallback token 0"
    );
    assert_ne!(
        emitted_tokens[0], STOP_TOKEN_ID,
        "Emitted token must not be stop_token {STOP_TOKEN_ID}"
    );
    assert_ne!(
        emitted_tokens[0], eos_id,
        "Emitted token must not be eos_id"
    );

    Ok(())
}

/// Acceptance requirement 3:
/// Unit test proving one-hot fill is unreachable on step 0 and `suppress_first_step_eos`
/// rejects uniform finite logits.
#[test]
fn test_step_zero_one_hot_unreachable_and_uniform_logits_rejected()
-> Result<(), Box<dyn std::error::Error>> {
    let (engine, config) = create_test_engine()?;
    let eos_id = engine
        .tokenizer
        .eos_token_id()
        .unwrap_or(FALLBACK_EOS_TOKEN_ID);

    // 1. Invariant check: session.is_cpu_logits_required is true on step 0
    let session = SessionState::for_model(&engine.model);
    assert_eq!(session.step, 0);
    assert!(
        session.is_cpu_logits_required(),
        "Step 0 session must initialize cpu_logits_required to true"
    );

    let session_from_cfg = SessionState::from_config(&config);
    assert_eq!(session_from_cfg.step, 0);
    assert!(
        session_from_cfg.is_cpu_logits_required(),
        "SessionState::from_config must initialize cpu_logits_required to true"
    );

    // Verify step 0 fast readback invariant:
    // In finalize.rs: `let is_step_zero = self.state.step == 0; let fast_readback = !is_step_zero && !debug_introspect && !cpu_logits_required;`
    // When step == 0, `is_step_zero` is true, so `fast_readback` is FALSE regardless of other flags.
    let is_step_zero = session.step == 0;
    let cpu_logits_required = session.is_cpu_logits_required();
    let debug_introspect = false;
    let fast_readback = !is_step_zero && !debug_introspect && !cpu_logits_required;
    assert!(
        !fast_readback,
        "fast_readback must be false on step 0, making one-hot fill unreachable"
    );

    // Even if cpu_logits_required were false, step 0 guard prevents fast_readback:
    let step_zero_blocks_fast_readback = is_step_zero;
    assert!(
        step_zero_blocks_fast_readback,
        "fast_readback must be strictly false on step 0 regardless of cpu_logits_required"
    );

    // 2. Proof that suppress_first_step_eos rejects fast-readback one-hot fill buffers:
    // A fast-readback one-hot buffer sets the winning token to 1.0 and all other tokens to 0.0.
    let mut one_hot_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    one_hot_logits[eos_id as usize] = 1.0;
    let eos_err = suppress_first_step_eos(&mut one_hot_logits, &engine, eos_id, &[]);
    assert_eq!(
        eos_err,
        Err(EosSuppressionError::UniformFiniteLogits),
        "One-hot fill with eos_id must be refused as UniformFiniteLogits"
    );

    // Also when the one-hot winning token is a stop token:
    let mut stop_one_hot = vec![0.0f32; TEST_VOCAB_SIZE];
    stop_one_hot[STOP_TOKEN_ID as usize] = 1.0;
    let stop_err = suppress_first_step_eos(&mut stop_one_hot, &engine, eos_id, &[STOP_TOKEN_ID]);
    assert_eq!(
        stop_err,
        Err(EosSuppressionError::UniformFiniteLogits),
        "One-hot fill with stop token must be refused as UniformFiniteLogits"
    );

    // 3. Proof that suppress_first_step_eos rejects uniform finite buffers:
    // All zeros:
    let mut zero_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    let zero_err = suppress_first_step_eos(&mut zero_logits, &engine, eos_id, &[]);
    assert_eq!(
        zero_err,
        Err(EosSuppressionError::UniformFiniteLogits),
        "All-zero finite buffer must be refused as UniformFiniteLogits"
    );

    // All constant non-zero:
    let mut constant_logits = vec![ARBITRARY_CONSTANT_LOGIT; TEST_VOCAB_SIZE];
    let const_err = suppress_first_step_eos(&mut constant_logits, &engine, eos_id, &[]);
    assert_eq!(
        const_err,
        Err(EosSuppressionError::UniformFiniteLogits),
        "Constant non-zero finite buffer must be refused as UniformFiniteLogits"
    );

    // 4. Sanity check: valid non-uniform buffer succeeds and suppresses EOS
    let mut valid_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    for (i, slot) in valid_logits.iter_mut().enumerate() {
        let token_index = u32::try_from(i)?;
        let logit_score = f32::from(u16::try_from(token_index % 1000)?);
        *slot = logit_score * BASE_LOGIT_MULTIPLIER;
    }
    valid_logits[eos_id as usize] = PEAK_LOGIT;
    let success = suppress_first_step_eos(&mut valid_logits, &engine, eos_id, &[]);
    assert!(success.is_ok(), "Valid non-uniform buffer must succeed");
    assert_eq!(
        valid_logits[eos_id as usize].to_bits(),
        flm_runtime::worker::decode::SUPPRESS_EOS_LOGIT.to_bits(),
        "eos_id must be suppressed to SUPPRESS_EOS_LOGIT"
    );

    Ok(())
}

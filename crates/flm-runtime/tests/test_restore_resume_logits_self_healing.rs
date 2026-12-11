// verification-level: V5
//! Device-free regression test for "first-step EOS suppression refused: all finite logits are equal".
//!
//! On iOS the app failed every turn after a multi-turn / resume / restart because the first decode
//! step received logits that were not produced by this request's prefill: a session restored from a
//! prefix cache, anchor, cold spill, or in-flight snapshot carried stale logits (all zeros, or the
//! one-hot fast-argmax buffer: `-inf` everywhere except a single token).
//!
//! These tests recreate those restore outcomes on a real (tiny, CPU) engine and assert that the
//! runtime self-heals by recomputing the context from scratch and produces exactly the same tokens
//! as a clean run, including with several sessions decoding concurrently on one shared engine. If
//! nothing can be recomputed, the turn must fail with an explicit error instead of hanging.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{FinishReason, GenerateRequest, TokenEvent, run_decode_loop};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::mpsc;

const TEST_VOCAB_SIZE: usize = 2048;
const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const GENERATED_TOKENS: usize = 4;
const CHANNEL_CAPACITY: usize = 256;
const CONCURRENT_SESSIONS: usize = 3;
/// A multi-turn-shaped prompt (user, assistant, user) as token ids within the tiny vocab.
const PROMPT: [u32; 18] = [
    11, 42, 97, 130, 255, 301, 17, 88, 404, 512, 23, 66, 700, 901, 1024, 33, 1500, 77,
];

fn create_test_engine() -> Result<Arc<Engine>, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let device = flm_engine::select_compute_device(flm_engine::DevicePreference::Cpu)?;
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    Ok(Arc::new(Engine::with_dummy(device, &config, tokenizer)?))
}

fn greedy_request() -> GenerateRequest {
    GenerateRequest {
        max_tokens: Some(GENERATED_TOKENS),
        greedy: true,
        ..GenerateRequest::default()
    }
}

/// Prefill `PROMPT` on a fresh session exactly like the runtime's prepare step does.
fn prefilled_session(
    engine: &Engine,
) -> Result<(SessionState, Vec<f32>), Box<dyn std::error::Error>> {
    let mut session = SessionState::for_model(&engine.model);
    session.set_cpu_logits_required(true);
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    flm_engine::prefill(&engine.model, &PROMPT, &mut session, None, &mut logits)?;
    session.token_history = PROMPT.to_vec();
    Ok((session, logits))
}

struct DecodeOutcome {
    reason: FinishReason,
    tokens: Vec<u32>,
    failure: Option<String>,
}

fn decode(engine: &Engine, session: &mut SessionState, logits: &mut [f32]) -> DecodeOutcome {
    let (event_tx, mut event_rx) = mpsc::channel(CHANNEL_CAPACITY);
    let cancel = Arc::new(AtomicBool::new(false));
    let (reason, _count) = run_decode_loop(
        engine,
        &greedy_request(),
        session,
        logits,
        &event_tx,
        &cancel,
    );
    let mut tokens = Vec::new();
    let mut failure = None;
    while let Ok(event) = event_rx.try_recv() {
        match event {
            TokenEvent::Delta { token, .. } => tokens.push(token.get()),
            TokenEvent::Failed(err) => failure = Some(err.to_string()),
            _ => {}
        }
    }
    DecodeOutcome {
        reason,
        tokens,
        failure,
    }
}

fn clean_reference(engine: &Engine) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let (mut session, mut logits) = prefilled_session(engine)?;
    let out = decode(engine, &mut session, &mut logits);
    assert!(out.failure.is_none(), "clean run failed: {:?}", out.failure);
    assert!(!out.tokens.is_empty(), "clean run must emit tokens");
    Ok(out.tokens)
}

fn one_hot_fast_argmax_buffer(vocab: usize, hot: usize) -> Vec<f32> {
    let mut logits = vec![f32::NEG_INFINITY; vocab];
    logits[hot] = 1.0;
    logits
}

#[test]
fn test_restored_session_with_zeroed_logits_self_heals_to_clean_output()
-> Result<(), Box<dyn std::error::Error>> {
    let engine = create_test_engine()?;
    let reference = clean_reference(&engine)?;

    // Restore brought back KV + history but the final logits were never recomputed.
    let (mut session, mut logits) = prefilled_session(&engine)?;
    logits.fill(0.0);
    let out = decode(&engine, &mut session, &mut logits);

    assert!(
        out.failure.is_none(),
        "must self-heal, got failure {:?}",
        out.failure
    );
    assert_eq!(
        out.tokens, reference,
        "healed output must match a clean run"
    );
    Ok(())
}

#[test]
fn test_restored_one_hot_fast_argmax_buffer_self_heals_to_clean_output()
-> Result<(), Box<dyn std::error::Error>> {
    let engine = create_test_engine()?;
    let reference = clean_reference(&engine)?;

    // Logits captured while CPU logits were not materialized: a one-hot fast-argmax buffer.
    let (mut session, _real) = prefilled_session(&engine)?;
    let mut logits = one_hot_fast_argmax_buffer(engine.model.config.vocab_size, 123);
    let out = decode(&engine, &mut session, &mut logits);

    assert!(
        out.failure.is_none(),
        "must self-heal, got failure {:?}",
        out.failure
    );
    assert_eq!(
        out.tokens, reference,
        "healed output must match a clean run"
    );
    Ok(())
}

#[test]
fn test_resume_with_history_but_lost_kv_state_recomputes_everything()
-> Result<(), Box<dyn std::error::Error>> {
    let engine = create_test_engine()?;
    let reference = clean_reference(&engine)?;

    // In-flight resume after a restart: the turn's token history survived, but the session's KV /
    // recurrent state and logits did not (fresh session, nothing prefilled).
    let mut session = SessionState::for_model(&engine.model);
    session.token_history = PROMPT.to_vec();
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    let out = decode(&engine, &mut session, &mut logits);

    assert!(
        out.failure.is_none(),
        "must self-heal, got failure {:?}",
        out.failure
    );
    assert_eq!(
        out.tokens, reference,
        "recomputed output must match a clean run"
    );
    Ok(())
}

#[test]
fn test_concurrent_sessions_each_heal_independently_on_a_shared_engine()
-> Result<(), Box<dyn std::error::Error>> {
    let engine = create_test_engine()?;
    let reference = clean_reference(&engine)?;

    let handles: Vec<_> = (0..CONCURRENT_SESSIONS)
        .map(|idx| {
            let engine = Arc::clone(&engine);
            std::thread::spawn(move || -> Result<DecodeOutcome, String> {
                let (mut session, real) = prefilled_session(&engine).map_err(|e| e.to_string())?;
                // Mix healthy and broken sessions: one healthy, one zeroed, one one-hot.
                let mut logits = match idx % 3 {
                    0 => real,
                    1 => vec![0.0_f32; engine.model.config.vocab_size],
                    _ => one_hot_fast_argmax_buffer(engine.model.config.vocab_size, 9),
                };
                Ok(decode(&engine, &mut session, &mut logits))
            })
        })
        .collect();

    for (idx, handle) in handles.into_iter().enumerate() {
        let out = handle
            .join()
            .map_err(|_panic| format!("session {idx} panicked"))??;
        assert!(
            out.failure.is_none(),
            "session {idx} failed: {:?}",
            out.failure
        );
        assert_eq!(
            out.tokens, reference,
            "session {idx} diverged from a clean run"
        );
    }
    Ok(())
}

#[test]
fn test_unrecoverable_state_fails_loudly_instead_of_hanging()
-> Result<(), Box<dyn std::error::Error>> {
    let engine = create_test_engine()?;

    // Nothing to recompute from: no history and degenerate logits.
    let mut session = SessionState::for_model(&engine.model);
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    let out = decode(&engine, &mut session, &mut logits);

    assert_eq!(out.reason, FinishReason::Error);
    assert!(out.tokens.is_empty(), "must not emit garbage tokens");
    let failure = out.failure.ok_or("an explicit Failed event is required")?;
    assert!(
        failure.contains("no context to recompute"),
        "failure must explain why recovery was impossible, got: {failure}"
    );
    Ok(())
}

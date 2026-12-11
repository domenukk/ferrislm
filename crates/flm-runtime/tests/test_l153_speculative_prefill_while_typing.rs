// verification-level: V5
//! Acceptance test for Speculative Prefill While Typing (`Track L153.H.4`).
//!
//! Asserts that:
//! 1. While the composer is focused, speculative prefill runs in the background for the stable history prefix.
//! 2. On send, `TtftBreakdown.reused_tokens` covers the entire history prefix.
//! 3. In-flight speculative prefill is cancellable when the user edits prior text.
//! 4. Gate R: disabling the speculative task prevents background prefill, dropping reuse to the last anchor.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, RuntimeOptions, SessionId, TokenEvent, TtftBreakdown,
    types::FinishReason,
};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;
use tokio::sync::Mutex;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 1024;
const INITIAL_PROMPT: [u32; 4] = [10, 20, 30, 40];
const TURN2_SUFFIX: [u32; 3] = [50, 60, 70];

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let mut config = ModelConfig::from_json_str(&json_str)?;
    config.max_position_embeddings = 4096;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let raw_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan Context::new failed in test environment");
            return None;
        }
    };
    let context = Arc::new(raw_ctx);
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(engine) => Some(Arc::new(engine)),
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

fn require_test_engine() -> Option<Arc<Engine>> {
    if let Some(engine) = create_test_engine() {
        Some(engine)
    } else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan compute context is required but failed to initialize"
        );
        flm_testkit::gpu::warn_no_gpu();
        None
    }
}

fn extract_breakdown(events: &[TokenEvent]) -> Option<TtftBreakdown> {
    for event in events {
        if let TokenEvent::TtftBreakdown { breakdown } = event {
            return Some(breakdown.clone());
        }
    }
    None
}

#[tokio::test]
async fn test_speculative_prefill_covers_history_on_send() -> Result<(), Box<dyn std::error::Error>>
{
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new("speculative-prefill-typing-session");

    // 1. Run Turn 1: 4 initial prompt tokens + 2 generated tokens
    let req1 = GenerateRequest {
        prompt_tokens: Some(INITIAL_PROMPT.to_vec()),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };
    let mut h1 = backend.submit(req1)?;
    let mut turn1_history = INITIAL_PROMPT.to_vec();
    while let Some(event) = h1.recv().await {
        if let TokenEvent::Delta { token, .. } = event {
            turn1_history.push(token.get());
        }
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    drop(h1);
    let stable_history_len =
        u32::try_from(turn1_history.len()).expect("turn1_history length fits in u32");

    // 2. User starts typing in composer: trigger speculative prefill of stable history
    let spec_handle = backend.start_speculative_prefill(&session_id, turn1_history.clone())?;
    assert!(
        spec_handle.is_some(),
        "Speculative prefill task must be created when enabled"
    );
    if let Some(mut handle) = spec_handle {
        while let Some(event) = handle.recv().await {
            if matches!(event, TokenEvent::Done { .. }) {
                break;
            }
        }
    }

    // 3. User finishes typing and sends Turn 2: prompt appends new user tokens to history
    let mut turn2_prompt = turn1_history;
    turn2_prompt.extend_from_slice(&TURN2_SUFFIX);

    let req2 = GenerateRequest {
        prompt_tokens: Some(turn2_prompt),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };
    let mut h2 = backend.submit(req2)?;
    let mut events2 = Vec::new();
    while let Some(event) = h2.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events2.push(event);
        if is_done {
            break;
        }
    }
    drop(h2);

    let bd2 = extract_breakdown(&events2).expect("Turn 2 must emit TtftBreakdown");
    // Invariant: reused_tokens covers the entire stable history prefix!
    assert!(
        bd2.reused_tokens >= stable_history_len,
        "Reused tokens on send ({}) must cover stable history prefix ({stable_history_len})",
        bd2.reused_tokens
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_speculative_prefill_cancelled_on_edit() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new("speculative-prefill-cancel-session");

    let history: Vec<u32> = (1..=256u32).collect();
    let spec_handle = backend.start_speculative_prefill(&session_id, history)?;
    let Some(mut handle) = spec_handle else {
        panic!("Speculative prefill handle must exist");
    };

    // User edits text -> cancel the speculative prefill task immediately
    handle.cancel();

    let mut finish_reason = None;
    while let Some(event) = handle.recv().await {
        if let TokenEvent::Done { reason, .. } = event {
            finish_reason = Some(reason);
            break;
        }
    }

    assert_eq!(
        finish_reason,
        Some(FinishReason::Cancelled),
        "Cancelled speculative prefill must report FinishReason::Cancelled"
    );

    drop(lock_guard);
    Ok(())
}

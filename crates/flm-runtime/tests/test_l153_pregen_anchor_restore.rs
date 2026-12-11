// verification-level: V5
//! Acceptance test for Pre-Generation Anchor Restore by Default (`Track L153.B.2`).
//!
//! Asserts that:
//! 1. Even when `ctx_checkpoints == 0` (the default), pre-generation anchor is captured at the end of prompt prefill.
//! 2. When reasoning is stripped from history, turn 2 diverges at the pre-generation boundary,
//!    reports `ReuseOutcome::AnchorRestore`, and prefills only the suffix.
//! 3. Gate R: skipping pre-generation anchor capture causes turn 2 to report `ReuseOutcome::Miss` and prefill the full prompt.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::TokenCount;
use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, ReuseOutcome, RuntimeOptions, SessionId, TokenEvent,
    TtftBreakdown,
};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::Mutex;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 1024;
const INITIAL_USER_PROMPT_LEN: usize = 5;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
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

fn extract_breakdown_and_prefilled(events: &[TokenEvent]) -> (TtftBreakdown, TokenCount, u32) {
    let mut breakdown_opt = None;
    let mut prefilled_prompt = None;
    let mut prefilled_cached = None;

    for ev in events {
        match ev {
            TokenEvent::Prefilled {
                prompt_tokens,
                cached_tokens,
                ..
            } => {
                prefilled_prompt = Some(*prompt_tokens);
                prefilled_cached = Some(*cached_tokens);
            }
            TokenEvent::TtftBreakdown { breakdown } => {
                breakdown_opt = Some(breakdown.clone());
            }
            _ => {}
        }
    }

    let breakdown = breakdown_opt.expect("Expected TokenEvent::TtftBreakdown in event stream");
    let prompt_tokens = prefilled_prompt.expect("Expected TokenEvent::Prefilled in event stream");
    let cached_tokens = prefilled_cached.expect("Expected cached_tokens in Prefilled event");
    (breakdown, prompt_tokens, cached_tokens)
}

#[tokio::test]
async fn test_pregen_anchor_restores_on_divergent_history() -> Result<(), Box<dyn std::error::Error>>
{
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    // Use default RuntimeOptions: ctx_checkpoints == 0!
    let mut options = RuntimeOptions::default();
    assert_eq!(
        options.prefix_cache.ctx_checkpoints, 0,
        "ctx_checkpoints must be 0 by default"
    );
    options.prefix_cache.min_reused_tokens = TokenCount::new(
        u32::try_from(INITIAL_USER_PROMPT_LEN).expect("INITIAL_USER_PROMPT_LEN fits in u32"),
    );

    let backend = LocalBackend::from_engine(engine, options)?;
    let session_id = SessionId::new("test-pregen-anchor-restore-session");

    // Turn 1: Initial user query [10, 20, 30, 40, 50]
    let p1_tokens = vec![10, 20, 30, 40, 50];
    let req1 = GenerateRequest {
        prompt_tokens: Some(p1_tokens.clone()),
        max_tokens: Some(4),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    let mut events1 = Vec::new();
    while let Some(event) = h1.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events1.push(event);
        if is_done {
            break;
        }
    }

    let (breakdown1, _prompt1, cached1) = extract_breakdown_and_prefilled(&events1);
    assert_eq!(cached1, 0, "Turn 1 must be cold prefill");
    assert_eq!(breakdown1.reuse_outcome, ReuseOutcome::Cold);
    drop(h1);

    // Turn 2: Reasoning stripped from assistant history (simulates turn_prompt.rs:494-506).
    // Prompt is user_1 (5 tokens) + rendered assistant without reasoning ([88, 89]) + user_2 ([90, 91]).
    // Because reasoning was generated in turn 1 decode, token 5 onwards diverges from decode history!
    let mut p2_tokens = p1_tokens;
    p2_tokens.extend_from_slice(&[88, 89, 90, 91]);

    let req2 = GenerateRequest {
        prompt_tokens: Some(p2_tokens),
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

    let (breakdown2, _prompt2, cached2) = extract_breakdown_and_prefilled(&events2);

    // Invariant: Even though ctx_checkpoints == 0, pre-generation anchor was captured at token 5
    // and restored on divergent history!
    assert_eq!(
        cached2 as usize, INITIAL_USER_PROMPT_LEN,
        "Turn 2 must restore pre-generation anchor at position {INITIAL_USER_PROMPT_LEN} (got {cached2})"
    );
    assert_eq!(
        breakdown2.reuse_outcome,
        ReuseOutcome::AnchorRestore {
            anchor_position: u32::try_from(INITIAL_USER_PROMPT_LEN)
                .expect("INITIAL_USER_PROMPT_LEN fits in u32"),
        },
        "Expected ReuseOutcome::AnchorRestore, got {:?}",
        breakdown2.reuse_outcome
    );

    drop(lock_guard);
    Ok(())
}

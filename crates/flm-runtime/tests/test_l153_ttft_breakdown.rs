// verification-level: V5
//! Integration tests for `TtftBreakdown` per request (`L153.F.1`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, ReuseOutcome, RuntimeOptions, SessionId, TokenEvent,
    TtftBreakdown, worker::breakdown::record_pending_mount_and_warm_up,
};
use flm_tokenizer::BpeTokenizer;

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 1024;
const MAX_GENERATED_TOKENS: usize = 2;
const TEST_SESSION_ID: &str = "test-l153-ttft-chat-session";
const INITIAL_PROMPT_TOKENS: [u32; 3] = [10, 20, 30];
const SUFFIX_PROMPT_TOKENS: [u32; 2] = [40, 50];
const RECORDED_MOUNT_MICROS: u64 = 120;
const RECORDED_WARM_UP_MICROS: u64 = 80;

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

fn extract_breakdown_and_prefilled(
    events: &[TokenEvent],
) -> (TtftBreakdown, flm_agent::TokenCount, u32) {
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
async fn test_ttft_breakdown_tiny_model_chat_execution() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new(format!(
        "{TEST_SESSION_ID}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));

    record_pending_mount_and_warm_up(
        Duration::from_micros(RECORDED_MOUNT_MICROS),
        Duration::from_micros(RECORDED_WARM_UP_MICROS),
    );

    // Turn 1: Cold start
    let req1 = GenerateRequest {
        prompt_tokens: Some(INITIAL_PROMPT_TOKENS.to_vec()),
        max_tokens: Some(MAX_GENERATED_TOKENS),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let wall_start_turn1 = Instant::now();
    let mut h1 = backend.submit(req1)?;
    let mut events_turn1 = Vec::new();
    let mut turn1_history = INITIAL_PROMPT_TOKENS.to_vec();

    while let Some(event) = h1.recv().await {
        if let TokenEvent::Delta { token, .. } = event {
            turn1_history.push(token.get());
        }
        let is_done = matches!(event, TokenEvent::Done { .. });
        events_turn1.push(event);
        if is_done {
            break;
        }
    }
    let wall_time_turn1 = wall_start_turn1.elapsed();

    let (breakdown1, prompt1, cached1) = extract_breakdown_and_prefilled(&events_turn1);

    // Assert prompt_tokens and reused_tokens match Prefilled event
    assert_eq!(breakdown1.prompt_tokens, prompt1.get());
    assert_eq!(breakdown1.reused_tokens, cached1);
    assert_eq!(cached1, 0);
    assert_eq!(breakdown1.reuse_outcome, ReuseOutcome::Cold);
    assert_eq!(
        breakdown1.mount,
        Duration::from_micros(RECORDED_MOUNT_MICROS)
    );
    assert_eq!(
        breakdown1.warm_up_wait,
        Duration::from_micros(RECORDED_WARM_UP_MICROS)
    );

    // Non-zero prefix lookup and first_sample assertions (Gate R sensitive)
    assert!(
        breakdown1.prefix_lookup > Duration::ZERO,
        "Turn 1 prefix_lookup duration must be non-zero, got {:?}",
        breakdown1.prefix_lookup
    );
    assert!(
        breakdown1.first_sample > Duration::ZERO,
        "Turn 1 first_sample duration must be non-zero, got {:?}",
        breakdown1.first_sample
    );

    // Phase durations sum to at most measured wall time (excluding synthetic pre-turn mount/warm_up_wait)
    let phase_sum1 = breakdown1.prepare
        + breakdown1.prefix_lookup
        + breakdown1.restore
        + breakdown1.prefill
        + breakdown1.first_sample;
    assert!(
        phase_sum1 <= wall_time_turn1 + Duration::from_millis(5),
        "Turn 1 phase sum ({phase_sum1:?}) must be <= measured wall time ({wall_time_turn1:?})"
    );

    // Turn 2: Append-only extension
    let mut turn2_prompt = turn1_history;
    turn2_prompt.extend_from_slice(&SUFFIX_PROMPT_TOKENS);

    let req2 = GenerateRequest {
        prompt_tokens: Some(turn2_prompt.clone()),
        max_tokens: Some(MAX_GENERATED_TOKENS),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let wall_start_turn2 = Instant::now();
    let mut h2 = backend.submit(req2)?;
    let mut events_turn2 = Vec::new();

    while let Some(event) = h2.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events_turn2.push(event);
        if is_done {
            break;
        }
    }
    let wall_time_turn2 = wall_start_turn2.elapsed();

    let (breakdown2, prompt2, cached2) = extract_breakdown_and_prefilled(&events_turn2);

    // Assert prompt_tokens and reused_tokens match Prefilled event
    assert_eq!(breakdown2.prompt_tokens, prompt2.get());
    assert_eq!(breakdown2.reused_tokens, cached2);
    assert_eq!(breakdown2.prompt_tokens as usize, turn2_prompt.len());
    assert!(cached2 > 0, "Turn 2 must reuse cached tokens from Turn 1");

    // Turn 2 of an append-only chat reports ReuseOutcome::Extension
    assert_eq!(
        breakdown2.reuse_outcome,
        ReuseOutcome::Extension,
        "Turn 2 must report ReuseOutcome::Extension"
    );

    // Non-zero prefix lookup and first_sample assertions (Gate R sensitive)
    assert!(
        breakdown2.prefix_lookup > Duration::ZERO,
        "Turn 2 prefix_lookup duration must be non-zero, got {:?}",
        breakdown2.prefix_lookup
    );
    assert!(
        breakdown2.first_sample > Duration::ZERO,
        "Turn 2 first_sample duration must be non-zero, got {:?}",
        breakdown2.first_sample
    );

    // Phase durations sum to at most measured wall time
    let phase_sum2 = breakdown2.mount
        + breakdown2.warm_up_wait
        + breakdown2.prepare
        + breakdown2.prefix_lookup
        + breakdown2.restore
        + breakdown2.prefill
        + breakdown2.first_sample;
    assert!(
        phase_sum2 <= wall_time_turn2 + Duration::from_millis(5),
        "Turn 2 phase sum ({phase_sum2:?}) must be <= measured wall time ({wall_time_turn2:?})"
    );

    Ok(())
}

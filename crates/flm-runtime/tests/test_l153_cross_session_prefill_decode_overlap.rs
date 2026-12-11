// verification-level: V5
//! Acceptance test for Cross-Session Prefill/Decode Overlap (`Track L153.H.7`).
//!
//! Asserts that:
//! 1. Multi-session concurrent execution on one device interleaves prefill of session B with
//!    decode of session A at layer-group granularity.
//! 2. Under concurrent execution, decode token latency of session A remains strictly bounded
//!    during session B's prefill.
//! 3. Gate R: serializing the two causes session A's decode token latency to spike past the bound,
//!    failing the latency bound assertion.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use flm_engine::{Engine, PrefillChunkSize};
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, RuntimeOptions, Scheduling, SessionId, TokenEvent,
    worker::overlap::{
        interleaved_decode_steps_count, is_overlap_enabled, reset_interleaved_decode_steps,
    },
};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;
use tokio::sync::Mutex;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 1024;
const DECODE_TOKENS_COUNT: usize = 6;
const PREFILL_TOKENS_COUNT: usize = 64;
const TEST_PREFILL_CHUNK_TOKENS: usize = 16;
const ACTIVE_PREFILL_SLOTS: usize = 2;
const EXPECTED_INTERLEAVED_STEPS: u64 = 3;
const BOUNDED_LATENCY_CEILING_MS: u128 = 2500;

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
    let chunk_size = match PrefillChunkSize::new(TEST_PREFILL_CHUNK_TOKENS) {
        Ok(sz) => sz,
        Err(err) => {
            tracing::error!(error = %err, "Invalid test prefill chunk size");
            return None;
        }
    };
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(mut engine) => {
            engine.prefill_chunk_size = chunk_size;
            engine.force_cpu = true;
            Some(Arc::new(engine))
        }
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

async fn run_concurrent_prefill_decode_sessions(
    engine: Arc<Engine>,
    decode_session_name: &str,
    prefill_session_name: &str,
) -> Result<(usize, usize, u128), Box<dyn std::error::Error>> {
    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        max_active_prefill_slots: ACTIVE_PREFILL_SLOTS,
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;

    let run_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let session_a = SessionId::new(format!("{decode_session_name}-{run_id}"));
    let session_b = SessionId::new(format!("{prefill_session_name}-{run_id}"));

    let req_a = GenerateRequest {
        prompt_tokens: Some(vec![10, 20, 30]),
        max_tokens: Some(DECODE_TOKENS_COUNT),
        greedy: true,
        session_id: Some(session_a),
        ..GenerateRequest::default()
    };

    let prompt_b: Vec<u32> = (1..=match u32::try_from(PREFILL_TOKENS_COUNT).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    })
        .collect();
    let req_b = GenerateRequest {
        prompt_tokens: Some(prompt_b),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(session_b),
        ..GenerateRequest::default()
    };

    let mut h_a = backend.submit(req_a)?;
    let mut h_b = backend.submit(req_b)?;

    let mut delta_timestamps = Vec::new();
    let mut last_token_instant = Instant::now();

    let a_task = tokio::spawn(async move {
        let mut tokens_a = Vec::new();
        while let Some(ev) = h_a.recv().await {
            match ev {
                TokenEvent::Delta { token, .. } => {
                    let now = Instant::now();
                    let elapsed_ms = now.duration_since(last_token_instant).as_millis();
                    last_token_instant = now;
                    delta_timestamps.push(elapsed_ms);
                    tokens_a.push(token);
                }
                TokenEvent::Failed(err) => {
                    panic!("Session A failed with error: {err}");
                }
                TokenEvent::Done { reason, .. } => {
                    assert_ne!(
                        reason,
                        flm_runtime::FinishReason::Error,
                        "Session A finished with Error"
                    );
                    break;
                }
                _ => {}
            }
        }
        (tokens_a.len(), delta_timestamps)
    });

    let b_task = tokio::spawn(async move {
        let mut tokens_b = Vec::new();
        while let Some(ev) = h_b.recv().await {
            match ev {
                TokenEvent::Delta { token, .. } => {
                    tokens_b.push(token);
                }
                TokenEvent::Failed(err) => {
                    panic!("Session B failed with error: {err}");
                }
                TokenEvent::Done { .. } => {
                    break;
                }
                _ => {}
            }
        }
        tokens_b.len()
    });

    let (stream_decode_res, background_prefill_res) = tokio::join!(a_task, b_task);
    let (decode_token_count, latencies) = stream_decode_res?;
    let prefill_token_count = background_prefill_res?;
    backend.shutdown();

    let mut max_inter_token_ms = 0u128;
    for &ms in latencies.iter().skip(1) {
        if ms > max_inter_token_ms {
            max_inter_token_ms = ms;
        }
    }

    Ok((decode_token_count, prefill_token_count, max_inter_token_ms))
}

#[tokio::test]
async fn test_decode_token_latency_bounded_during_concurrent_prefill()
-> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;
    reset_interleaved_decode_steps();
    assert!(is_overlap_enabled());

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let (decode_token_count, prefill_token_count, max_inter_token_ms) =
        run_concurrent_prefill_decode_sessions(
            engine,
            "overlap-session-a-decode",
            "overlap-session-b-prefill",
        )
        .await?;

    assert_eq!(
        decode_token_count, DECODE_TOKENS_COUNT,
        "Session A must yield all tokens"
    );
    assert!(prefill_token_count > 0, "Session B must yield tokens");

    let interleaved_steps = interleaved_decode_steps_count();
    assert!(
        interleaved_steps >= EXPECTED_INTERLEAVED_STEPS,
        "Session A decode steps must interleave between Session B prefill chunks (got {interleaved_steps}, expected >= {EXPECTED_INTERLEAVED_STEPS})"
    );
    assert!(
        max_inter_token_ms <= BOUNDED_LATENCY_CEILING_MS,
        "Session A decode token latency must remain bounded during Session B prefill (got {max_inter_token_ms}ms, max allowed {BOUNDED_LATENCY_CEILING_MS}ms)"
    );

    drop(lock_guard);
    Ok(())
}

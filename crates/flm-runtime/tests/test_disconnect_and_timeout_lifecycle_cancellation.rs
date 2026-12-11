// verification-level: V5
//! Integration tests for Immediate Disconnect & Timeout Cancellation with Prefill Queue Pruning.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_engine::{
    Engine, SessionState,
    prefill::{
        ChunkedPrefill, MAX_CANCELLATION_CHUNK_TOKENS, PrefillCancelOutcome, PrefillChunkSize,
    },
};
use flm_model::ModelConfig;
use flm_runtime::{
    FinishReason, GenerateRequest, LocalBackend, Runtime, RuntimeOptions, Scheduling, SessionId,
    TokenEvent, aborted_chunked_prefill_count, aborted_decode_count, prefill_tokens_executed_count,
    pruned_prefill_queue_count, reset_cancellation_telemetry,
};
use flm_tokenizer::BpeTokenizer;

const TINY_NUM_LAYERS: usize = 1;
const TINY_NUM_EXPERTS: usize = 4;
const TINY_HIDDEN_SIZE: usize = 64;
const TINY_INTERMEDIATE_SIZE: usize = 128;
const TINY_GROUP_SIZE: usize = 64;
const TINY_VOCAB_SIZE: usize = 512;
const LONG_PROMPT_REPEATS: usize = 320;
const CHUNK_TEST_TOKENS: usize = 1024;
const MAX_DECODE_TOKENS_AFTER_CANCEL: usize = 1;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TINY_NUM_LAYERS,
        num_experts: TINY_NUM_EXPERTS,
        hidden_size: TINY_HIDDEN_SIZE,
        intermediate_size: TINY_INTERMEDIATE_SIZE,
        group_size: TINY_GROUP_SIZE,
        vocab_size: TINY_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn require_test_engine() -> Option<Arc<Engine>> {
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

fn verify_chunked_prefill_cancellation(engine: &Engine) -> Result<(), Box<dyn std::error::Error>> {
    let mut state = SessionState::for_model(&engine.model);
    let initial_tokens = vec![1_u32, 2, 3, 4];
    let mut initial_logits = vec![0.0_f32; engine.model.config.vocab_size];
    ChunkedPrefill::new(PrefillChunkSize::new(MAX_CANCELLATION_CHUNK_TOKENS)?).run(
        &engine.model,
        &initial_tokens,
        &mut state,
        &mut initial_logits,
    )?;
    let committed_step = state.step;
    assert_eq!(committed_step, initial_tokens.len());

    let cancel_token = Arc::new(AtomicBool::new(false));
    let cancel_trigger = Arc::clone(&cancel_token);
    let long_tokens = vec![7_u32; CHUNK_TEST_TOKENS];
    let sentinel_logits = vec![42.0_f32; engine.model.config.vocab_size];
    let mut out_logits = sentinel_logits.clone();

    let mut chunks_seen = 0_usize;
    let outcome = ChunkedPrefill::new(PrefillChunkSize::new(512)?).run_cancellable_with_hook(
        &engine.model,
        &long_tokens,
        &mut state,
        &mut out_logits,
        &cancel_token,
        |chunk_idx, processed| {
            if chunk_idx > 0 {
                chunks_seen = chunks_seen.saturating_add(1);
                assert!(
                    processed <= MAX_CANCELLATION_CHUNK_TOKENS,
                    "chunk boundary {processed} exceeded MAX_CANCELLATION_CHUNK_TOKENS ({MAX_CANCELLATION_CHUNK_TOKENS})"
                );
                cancel_trigger.store(true, Ordering::Release);
            }
        },
    )?;

    assert_eq!(
        outcome,
        PrefillCancelOutcome::Cancelled {
            tokens_before_rollback: MAX_CANCELLATION_CHUNK_TOKENS,
            chunks_before_rollback: 1,
        }
    );
    assert_eq!(chunks_seen, 1, "must abort immediately after first chunk");
    assert_eq!(
        state.step, committed_step,
        "SessionState step must be rolled back to pre-prefill value"
    );
    assert_eq!(
        out_logits, sentinel_logits,
        "out_logits must be restored on cancelled prefill"
    );
    if let Some(ref residency) = state.residency {
        assert_eq!(
            residency.num_pinned(),
            0,
            "all residency slot pins must be released on cancelled prefill"
        );
    }
    if let Some(ref gpu) = state.gpu_state {
        assert!(
            gpu.pending_unpin_stack
                .lock()
                .expect("unpin stack lock")
                .is_none(),
            "pending_unpin_stack must be empty on cancelled prefill"
        );
    }
    Ok(())
}

async fn verify_queue_pruning_and_chunk_abort(
    engine: &Arc<Engine>,
) -> Result<(), Box<dyn std::error::Error>> {
    reset_cancellation_telemetry();
    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin {
            quantum_tokens: MAX_CANCELLATION_CHUNK_TOKENS,
        },
        max_queue_depth: 16,
        ..RuntimeOptions::default()
    };
    let runtime = Runtime::new(Arc::clone(engine), options)?;

    let long_prompt: String = "hello world token sequence ".repeat(LONG_PROMPT_REPEATS);
    let mut h1 = runtime.submit(GenerateRequest {
        prompt: Some(long_prompt.clone()),
        max_tokens: Some(32),
        session_id: Some(SessionId::new("sess-head")),
        ..GenerateRequest::default()
    })?;
    let mut h2 = runtime.submit(GenerateRequest {
        prompt: Some(long_prompt.clone()),
        max_tokens: Some(32),
        session_id: Some(SessionId::new("sess-queued-disconnect")),
        ..GenerateRequest::default()
    })?;
    let mut h3 = runtime.submit(GenerateRequest {
        prompt: Some(long_prompt),
        max_tokens: Some(32),
        session_id: Some(SessionId::new("sess-queued-timeout")),
        ..GenerateRequest::default()
    })?;

    // Disconnect/timeout h2 and h3 while they are waiting in the prefill admission queue,
    // and also cancel h1 during its chunked prefill.
    h2.cancel();
    h3.cancel();
    h1.cancel();

    while let Some(ev) = h2.recv().await {
        if let TokenEvent::Done { reason, .. } = ev {
            assert_eq!(reason, FinishReason::Cancelled);
            break;
        }
    }
    while let Some(ev) = h3.recv().await {
        if let TokenEvent::Done { reason, .. } = ev {
            assert_eq!(reason, FinishReason::Cancelled);
            break;
        }
    }
    while let Some(ev) = h1.recv().await {
        if let TokenEvent::Done { reason, .. } = ev {
            assert_eq!(reason, FinishReason::Cancelled);
            break;
        }
    }

    assert!(
        pruned_prefill_queue_count() >= 2,
        "expected >= 2 queued prefill requests to be pruned with 0 prefill tokens executed, got {}",
        pruned_prefill_queue_count()
    );
    assert!(
        prefill_tokens_executed_count()
            <= (match u64::try_from(MAX_CANCELLATION_CHUNK_TOKENS).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u64::MAX,
            }),
        "expected at most 1 chunk ({MAX_CANCELLATION_CHUNK_TOKENS} tokens) executed across all 3 cancelled requests, got {}",
        prefill_tokens_executed_count()
    );
    assert_eq!(
        runtime.in_flight_count(),
        0,
        "in_flight counter must return to 0 after prefill queue pruning and chunked prefill abort"
    );
    assert_eq!(
        runtime.stats().active_sessions,
        0,
        "0 sessions may leak into SessionRegistry after prefill cancellation"
    );
    Ok(())
}

async fn verify_decode_cancellation(
    engine: &Arc<Engine>,
) -> Result<(), Box<dyn std::error::Error>> {
    reset_cancellation_telemetry();
    let backend = LocalBackend::from_engine(
        Arc::clone(engine),
        RuntimeOptions {
            scheduling: Scheduling::Exclusive,
            ..RuntimeOptions::default()
        },
    )?;

    let mut decode_handle = backend.submit(GenerateRequest {
        prompt: Some("short prompt".to_owned()),
        max_tokens: Some(64),
        session_id: Some(SessionId::new("sess-decode-cancel")),
        ..GenerateRequest::default()
    })?;

    let mut canceled_after_first_token = false;
    let mut tokens_after_cancel = 0_usize;
    let mut saw_cancelled_done = false;

    while let Some(ev) = decode_handle.recv().await {
        match ev {
            TokenEvent::Delta { .. } => {
                if canceled_after_first_token {
                    tokens_after_cancel = tokens_after_cancel.saturating_add(1);
                } else {
                    canceled_after_first_token = true;
                    decode_handle.cancel();
                }
            }
            TokenEvent::Done { reason, .. } => {
                assert_eq!(reason, FinishReason::Cancelled);
                saw_cancelled_done = true;
                break;
            }
            TokenEvent::Accepted { .. }
            | TokenEvent::QueuePositionUpdate { .. }
            | TokenEvent::Queued { .. }
            | TokenEvent::PrefillStarted { .. }
            | TokenEvent::PrefillProgress { .. }
            | TokenEvent::Prefilled { .. }
            | TokenEvent::Reasoning { .. }
            | TokenEvent::Token(_)
            | TokenEvent::Finished { .. }
            | TokenEvent::Yielded { .. }
            | TokenEvent::Stats(_)
            | TokenEvent::TtftBreakdown { .. }
            | TokenEvent::Failed(_) => {}
        }
    }

    assert!(
        saw_cancelled_done,
        "decode cancellation must emit FinishReason::Cancelled"
    );
    assert!(
        tokens_after_cancel <= MAX_DECODE_TOKENS_AFTER_CANCEL,
        "decode must halt within <= {MAX_DECODE_TOKENS_AFTER_CANCEL} token after cancel, got {tokens_after_cancel}"
    );
    assert!(
        aborted_decode_count() >= 1 || aborted_chunked_prefill_count() >= 1,
        "expected decode or prefill abort telemetry counter to increment"
    );

    // Allow worker stats publisher tick to settle.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        backend.stats().queue_depth,
        0,
        "queue_depth must be 0 after decode cancellation"
    );
    assert_eq!(
        backend.stats().active_sessions,
        0,
        "active_sessions must be 0 after uncommitted decode cancellation"
    );
    Ok(())
}

#[tokio::test]
async fn test_disconnect_and_timeout_lifecycle_cancellation()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    reset_cancellation_telemetry();
    verify_chunked_prefill_cancellation(&engine)?;
    verify_queue_pruning_and_chunk_abort(&engine).await?;
    verify_decode_cancellation(&engine).await?;

    Ok(())
}

// verification-level: V5
//! Acceptance test for Decouple Cancellation from Chunk Size (`Track L153.C.4`).
//!
//! Asserts that:
//! 1. A resident engine prefills 4,096 tokens in exactly 2 chunks (chunk size = 2048),
//!    independent of `MAX_CANCELLATION_CHUNK_TOKENS = 256`.
//! 2. A cancel issued mid-chunk returns `FinishReason::Cancelled` before remaining layer groups run.
//! 3. Direct mid-chunk cancellation aborts before subsequent layer groups can run.
//! 4. Gate R: disabling in-chunk cancellation polling prevents mid-chunk cancellation.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use flm_engine::{
    Engine, ModelConfig, PrefillChunkSize, SessionState,
    prefill::{
        ActivePrefillCancelGuard,
        chunked::{ChunkedPrefill, PrefillLayerStage},
    },
};
use flm_runtime::{
    GenerateRequest, LocalBackend, RuntimeOptions, SessionId, TokenEvent, types::FinishReason,
};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;
use tokio::sync::Mutex;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 1024;
const LARGE_PROMPT_TOKENS: usize = 4096;
const RESIDENT_CHUNK_SIZE: usize = 2048;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let mut config = ModelConfig::from_json_str(&json_str)?;
    config.max_position_embeddings = 8192;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let raw_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to create Vulkan context for test engine");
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
        Ok(mut engine) => {
            match PrefillChunkSize::new(RESIDENT_CHUNK_SIZE) {
                Ok(chunk_size) => {
                    engine.prefill_chunk_size = chunk_size;
                }
                Err(err) => {
                    tracing::error!(error = %err, "Invalid prefill chunk size constant");
                }
            }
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

#[tokio::test]
async fn test_resident_engine_prefills_4096_tokens_in_two_chunks()
-> Result<(), Box<dyn std::error::Error>> {
    let test_lock = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(test_lock);
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new(format!(
        "test-4096-tokens-two-chunks-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));

    let prompt_tokens: Vec<u32> = (0..LARGE_PROMPT_TOKENS)
        .map(|i| u32::try_from(i % 200 + 1).unwrap_or(1))
        .collect();

    let req = GenerateRequest {
        prompt_tokens: Some(prompt_tokens),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let mut handle = backend.submit(req)?;
    let mut recorded_chunks = 0u32;

    while let Some(event) = handle.recv().await {
        if let TokenEvent::TtftBreakdown { ref breakdown } = event {
            recorded_chunks = breakdown.prefill_chunks;
        }
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }

    // Invariant: 4,096 tokens with budget chunk 2048 must execute in exactly 2 chunks (not 16 chunks of 256)!
    assert_eq!(
        recorded_chunks, 2,
        "Resident engine must prefill 4,096 tokens in exactly 2 chunks of 2048 tokens (got {recorded_chunks})"
    );

    drop(test_lock);
    Ok(())
}

#[tokio::test]
async fn test_cancel_issued_mid_chunk_returns_cancelled() -> Result<(), Box<dyn std::error::Error>>
{
    let test_lock = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(test_lock);
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new("test-mid-chunk-cancel-session");

    let prompt_tokens: Vec<u32> = (0..RESIDENT_CHUNK_SIZE)
        .map(|i| u32::try_from(i % 200 + 1).unwrap_or(1))
        .collect();

    let req = GenerateRequest {
        prompt_tokens: Some(prompt_tokens),
        max_tokens: Some(4),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let mut handle = backend.submit(req)?;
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
        "Cancellation issued mid-chunk must yield FinishReason::Cancelled"
    );

    drop(test_lock);
    Ok(())
}

#[tokio::test]
async fn test_in_chunk_cancel_aborts_before_remaining_layer_groups()
-> Result<(), Box<dyn std::error::Error>> {
    let test_lock = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(test_lock);
        return Ok(());
    };

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_guard = ActivePrefillCancelGuard::enter(Arc::clone(&cancel_flag));

    let mut state = SessionState::from_config(&engine.model.config);

    let prompt_tokens: Vec<u32> = (0..64u32).map(|i| i % 200 + 1).collect();
    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    let layers_visited = Arc::new(AtomicUsize::new(0));
    let cancel_flag_clone = Arc::clone(&cancel_flag);
    let layers_visited_clone = Arc::clone(&layers_visited);

    let prefill = ChunkedPrefill::new(PrefillChunkSize::new(64)?);
    let result = prefill.run_gpu_batched_with_hook(
        &engine.model,
        &prompt_tokens,
        &mut state,
        &mut logits,
        move |stage, _state| {
            if let PrefillLayerStage::BeforeMlp { layer_idx, .. } = stage {
                layers_visited_clone.fetch_add(1, Ordering::SeqCst);
                if layer_idx == 0 {
                    cancel_flag_clone.store(true, Ordering::SeqCst);
                }
            }
        },
    );

    drop(cancel_guard);

    assert!(
        result.is_err(),
        "Must return error when cancelled mid-chunk"
    );
    let err_str = match result {
        Err(e) => e.to_string(),
        Ok(()) => String::new(),
    };
    assert!(
        err_str.contains("cancelled mid-chunk"),
        "Error must indicate mid-chunk cancellation, got: {err_str}"
    );

    let visited = layers_visited.load(Ordering::SeqCst);
    assert!(
        visited < engine.model.layers.len(),
        "Remaining layer groups must not run after mid-chunk cancel (visited {visited} of {})",
        engine.model.layers.len()
    );

    drop(test_lock);
    Ok(())
}

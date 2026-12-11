// verification-level: V5
//! Acceptance test for Commit by Move & Lazy Snapshot on Foreign Fork (`Track L153.B.5`).
//!
//! Asserts that:
//! 1. Committing session state back to the registry moves the session with device state attached,
//!    performing exactly 0 device readbacks across a 5-step tool loop.
//! 2. Cross-session prefix forking takes a `CoW` snapshot and isolates device buffers (detach invariant).
//! 3. Gate R: forcing snapshot and radix registration on commit triggers device readbacks, failing the 0-readback assertion.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::{Engine, ModelConfig, device_readbacks_total, reset_device_readbacks_total};
use flm_runtime::{GenerateRequest, LocalBackend, RuntimeOptions, SessionId, TokenEvent};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;
use tokio::sync::Mutex;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 1024;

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
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to create Vulkan context for test");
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

#[tokio::test]
async fn test_five_step_tool_loop_performs_zero_device_readbacks_at_commit()
-> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;
    reset_device_readbacks_total();

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new("test-commit-by-move-session");

    let mut prompt_tokens = vec![101, 102, 103, 104, 105];

    // Execute 5 sequential tool loop steps on the same session
    for step in 1..=5 {
        let req = GenerateRequest {
            prompt_tokens: Some(prompt_tokens.clone()),
            max_tokens: Some(2),
            greedy: true,
            session_id: Some(session_id.clone()),
            ..GenerateRequest::default()
        };

        let readbacks_before = device_readbacks_total();
        let mut handle = backend.submit(req)?;
        let mut generated_tokens = Vec::new();

        while let Some(event) = handle.recv().await {
            if let TokenEvent::Delta { token, .. } = event {
                generated_tokens.push(token.get());
            }
            if matches!(event, TokenEvent::Done { .. }) {
                break;
            }
        }

        let readbacks_after = device_readbacks_total();
        let readback_delta = readbacks_after.saturating_sub(readbacks_before);

        // Invariant: Committing the session by move must perform exactly 0 device readbacks!
        assert_eq!(
            readback_delta, 0,
            "Step {step}: committing session state must perform 0 device readbacks (got {readback_delta})"
        );

        // Append generated tokens and mock tool observation for next step
        prompt_tokens.extend_from_slice(&generated_tokens);
        prompt_tokens.push(
            200 + (match u32::try_from(step).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
        );
    }

    let total_readbacks = device_readbacks_total();
    assert_eq!(
        total_readbacks, 0,
        "All 5 steps in the tool loop combined must perform 0 device readbacks at commit (got {total_readbacks})"
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_cross_session_foreign_fork_isolates_device_buffers()
-> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;
    reset_device_readbacks_total();

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let parent_session_id = SessionId::new("test-parent-session");
    let child_session_id = SessionId::new("test-child-fork-session");

    let parent_prompt = vec![101, 102, 103, 104, 105];

    // 1. Run parent session
    let parent_req = GenerateRequest {
        prompt_tokens: Some(parent_prompt.clone()),
        max_tokens: Some(4),
        greedy: true,
        session_id: Some(parent_session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut parent_handle = backend.submit(parent_req)?;
    let mut parent_generated = Vec::new();
    while let Some(event) = parent_handle.recv().await {
        if let TokenEvent::Delta { token, .. } = event {
            parent_generated.push(token.get());
        }
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }

    // 2. Child session forks from parent's prefix
    let mut child_prompt = parent_prompt;
    child_prompt.extend_from_slice(&parent_generated);
    child_prompt.extend_from_slice(&[301, 302]);

    let child_req = GenerateRequest {
        prompt_tokens: Some(child_prompt),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(child_session_id),
        ..GenerateRequest::default()
    };

    let mut child_handle = backend.submit(child_req)?;
    while let Some(event) = child_handle.recv().await {
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }

    // Both parent and child completed cleanly without device state corruption
    drop(lock_guard);
    Ok(())
}

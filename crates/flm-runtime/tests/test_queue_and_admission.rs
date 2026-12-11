// verification-level: V5
//!
//!
//! test
//! Integration tests for request queue admission, queue positions, and backpressure.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, RuntimeError, RuntimeOptions, Scheduling, TokenEvent,
};
use flm_tokenizer::BpeTokenizer;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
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

#[test]
fn test_default_scheduling_is_exclusive() {
    let options = RuntimeOptions::default();
    assert_eq!(options.scheduling, Scheduling::Exclusive);
    assert_eq!(options.max_queue_depth, 64);
    assert_eq!(options.max_sessions, None);
    assert_eq!(options.max_active_prefill_slots, 1);
    assert_eq!(options.stats_hz, 2);
    assert_eq!(
        options.session_idle_ttl,
        Duration::from_secs(flm_runtime::DEFAULT_SESSION_IDLE_TTL_SECS)
    );
}

#[tokio::test]
async fn test_queue_positions_and_admissions() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        max_queue_depth: 2,
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;

    let req1 = GenerateRequest {
        prompt: Some("Task 1 long running prompt".to_owned()),
        max_tokens: Some(4096),
        stop_tokens: Vec::new(),
        ..GenerateRequest::default()
    };
    let req2 = GenerateRequest {
        prompt: Some("Task 2 queued prompt".to_owned()),
        max_tokens: Some(4096),
        stop_tokens: Vec::new(),
        ..GenerateRequest::default()
    };
    let req3 = GenerateRequest {
        prompt: Some("Task 3 queued prompt".to_owned()),
        max_tokens: Some(4096),
        stop_tokens: Vec::new(),
        ..GenerateRequest::default()
    };
    let req4 = GenerateRequest {
        prompt: Some("Task 4 overflow prompt".to_owned()),
        max_tokens: Some(4096),
        stop_tokens: Vec::new(),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    let ev1 = h1.recv().await.ok_or("Expected event for h1")?;
    assert!(matches!(ev1, TokenEvent::Accepted { queue_pos: 0, .. }));

    let mut h2 = backend.submit(req2)?;
    let mut h3 = backend.submit(req3)?;
    let overflow_err = backend.submit(req4);

    let ev2 = h2.recv().await.ok_or("Expected event for h2")?;
    assert!(matches!(ev2, TokenEvent::Accepted { queue_pos: 1, .. }));

    let ev3 = h3.recv().await.ok_or("Expected event for h3")?;
    assert!(matches!(ev3, TokenEvent::Accepted { queue_pos: 2, .. }));
    match overflow_err {
        Err(RuntimeError::QueueFull(max_depth)) => {
            assert_eq!(max_depth, 2);
        }
        other => return Err(format!("Expected RuntimeError::QueueFull(2), got {other:?}").into()),
    }

    h1.abort();
    h2.abort();
    h3.abort();
    Ok(())
}

#[tokio::test]
async fn test_queue_drains_and_admits_new_requests() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        max_queue_depth: 2,
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;

    let req1 = GenerateRequest {
        prompt: Some("Task A".to_owned()),
        max_tokens: Some(2),
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut h1 = backend.submit(req1)?;
    while let Some(event) = h1.recv().await {
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }

    let req2 = GenerateRequest {
        prompt: Some("Task B".to_owned()),
        max_tokens: Some(2),
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut h2 = backend.submit(req2)?;
    let ev = h2.recv().await.ok_or("Expected event for h2")?;
    assert!(matches!(ev, TokenEvent::Accepted { queue_pos: 0, .. }));

    while let Some(event) = h2.recv().await {
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    Ok(())
}

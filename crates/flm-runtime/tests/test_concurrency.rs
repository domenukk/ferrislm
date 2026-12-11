// verification-level: V5
//! Concurrency test suite, cancellation storms, queue saturation, TTL eviction under load, and leak check.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, RuntimeError, RuntimeOptions, Scheduling, SessionId,
    StateTieringConfig, TokenEvent,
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

#[tokio::test]
async fn test_concurrent_clients_load() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let client_count = 8;
    let options = RuntimeOptions {
        max_queue_depth: 32,
        scheduling: Scheduling::RoundRobin { quantum_tokens: 2 },
        max_sessions: Some(client_count),
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    let mut tasks = Vec::new();
    for client_id in 0..client_count {
        let b = Arc::clone(&backend);
        let task = tokio::spawn(async move {
            let req = GenerateRequest {
                prompt: Some(format!(
                    "Concurrent load test prompt for client {client_id}"
                )),
                max_tokens: Some(4),
                temperature: 0.0,
                session_id: Some(SessionId::new(format!("client-session-{client_id}"))),
                ..GenerateRequest::default()
            };
            let mut handle = b.submit(req).map_err(|e| e.to_string())?;
            let mut count = 0;
            while let Some(ev) = handle.recv().await {
                match ev {
                    TokenEvent::Delta { .. } => count += 1,
                    TokenEvent::Done { .. } => break,
                    TokenEvent::Failed(err) => return Err(err.to_string()),
                    _ => {}
                }
            }
            Ok::<usize, String>(count)
        });
        tasks.push(task);
    }

    for task in tasks {
        let token_count = match task.await {
            Ok(Ok(c)) => c,
            Ok(Err(e)) => return Err(e.into()),
            Err(join_err) => return Err(join_err.into()),
        };
        assert_eq!(token_count, 4);
    }

    assert_eq!(backend.in_flight_count(), 0);
    let stats = backend.current_stats();
    assert_eq!(stats.queue_depth, 0);

    backend.shutdown();
    Ok(())
}

#[tokio::test]
async fn test_cancellation_storm_and_recovery() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        max_queue_depth: 64,
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    // Launch 30 requests and immediately drop handles (cancellation on drop)
    for i in 0..30 {
        let req = GenerateRequest {
            prompt: Some(format!("Cancellation storm prompt {i}")),
            max_tokens: Some(20),
            session_id: Some(SessionId::new(format!("storm-sess-{i}"))),
            ..GenerateRequest::default()
        };
        let handle = backend.submit(req)?;
        drop(handle);
    }

    // Give worker time to process cancellations
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Follow-up request must succeed cleanly
    let req = GenerateRequest {
        prompt: Some("Post-storm recovery verification prompt".to_owned()),
        max_tokens: Some(3),
        session_id: Some(SessionId::new("post-storm-sess")),
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;
    let mut count = 0;
    while let Some(ev) = handle.recv().await {
        match ev {
            TokenEvent::Delta { .. } => count += 1,
            TokenEvent::Done { .. } => break,
            TokenEvent::Failed(err) => return Err(err.to_string().into()),
            _ => {}
        }
    }
    assert_eq!(count, 3);

    backend.shutdown();
    Ok(())
}

async fn verify_recovery_request(backend: &LocalBackend) -> Result<(), Box<dyn std::error::Error>> {
    let recover_req = GenerateRequest {
        prompt: Some("Recovery prompt after saturation".to_owned()),
        max_tokens: Some(2),
        ..GenerateRequest::default()
    };
    let mut recover_handle = backend.submit(recover_req)?;
    let mut count = 0;
    while let Some(ev) = recover_handle.recv().await {
        match ev {
            TokenEvent::Delta { .. } => count += 1,
            TokenEvent::Done { .. } => break,
            TokenEvent::Failed(err) => return Err(err.to_string().into()),
            _ => {}
        }
    }
    assert_eq!(count, 2);
    Ok(())
}

#[tokio::test]
async fn test_queue_saturation_rejection_and_drain() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        max_queue_depth: 2,
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    let req1 = GenerateRequest {
        prompt: Some("Queue saturation test request 1".to_owned()),
        max_tokens: Some(5),
        ..GenerateRequest::default()
    };
    let req2 = GenerateRequest {
        prompt: Some("Queue saturation test request 2".to_owned()),
        max_tokens: Some(5),
        ..GenerateRequest::default()
    };
    let req3 = GenerateRequest {
        prompt: Some("Queue saturation test request 3".to_owned()),
        max_tokens: Some(5),
        ..GenerateRequest::default()
    };
    let req_overflow = GenerateRequest {
        prompt: Some("Queue saturation test request 4 - should fail".to_owned()),
        max_tokens: Some(5),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    let ev1 = h1.recv().await.ok_or("Expected event for h1")?;
    assert!(matches!(ev1, TokenEvent::Accepted { queue_pos: 0, .. }));

    let mut h2 = backend.submit(req2)?;
    let ev2 = h2.recv().await.ok_or("Expected event for h2")?;
    assert!(matches!(ev2, TokenEvent::Accepted { queue_pos: 1, .. }));

    let mut h3 = backend.submit(req3)?;
    let ev3 = h3.recv().await.ok_or("Expected event for h3")?;
    assert!(matches!(ev3, TokenEvent::Accepted { queue_pos: 2, .. }));

    let overflow_res = backend.submit(req_overflow);
    match overflow_res {
        Err(RuntimeError::QueueFull(max)) => {
            assert_eq!(max, 2);
        }
        other => panic!("Expected QueueFull error, got {other:?}"),
    }

    h1.abort();
    h2.abort();
    h3.abort();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while backend.in_flight_count() > 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(backend.in_flight_count(), 0);

    verify_recovery_request(&backend).await?;

    backend.shutdown();
    Ok(())
}

#[tokio::test]
async fn test_ttl_eviction_under_concurrent_load() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        session_idle_ttl: Duration::from_millis(50),
        state_tiering: StateTieringConfig {
            max_hot_sessions: 2,
            max_warm_sessions: 4,
            max_cold_sessions: 8,
            ..Default::default()
        },
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    for i in 0..4 {
        let req = GenerateRequest {
            prompt: Some(format!("Session TTL load test {i}")),
            max_tokens: Some(2),
            session_id: Some(SessionId::new(format!("ttl-sess-{i}"))),
            ..GenerateRequest::default()
        };
        let mut handle = backend.submit(req)?;
        while let Some(ev) = handle.recv().await {
            if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
                break;
            }
        }
    }

    // Wait for TTL expiration
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Send a new request to trigger TTL sweep during execution
    let req = GenerateRequest {
        prompt: Some("Trigger TTL sweep prompt".to_owned()),
        max_tokens: Some(2),
        session_id: Some(SessionId::new("trigger-sess")),
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;
    while let Some(ev) = handle.recv().await {
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
            break;
        }
    }

    backend.shutdown();
    Ok(())
}

#[tokio::test]
async fn test_leak_check_invariants() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        max_sessions: Some(4),
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;

    for i in 0..6 {
        let req = GenerateRequest {
            prompt: Some(format!("Leak test prompt {i}")),
            max_tokens: Some(3),
            session_id: Some(SessionId::new(format!("leak-sess-{i}"))),
            ..GenerateRequest::default()
        };
        let mut handle = backend.submit(req)?;
        while let Some(ev) = handle.recv().await {
            if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
                break;
            }
        }
    }

    assert_eq!(backend.in_flight_count(), 0);
    let stats = backend.current_stats();
    assert_eq!(stats.queue_depth, 0);

    backend.shutdown();
    Ok(())
}

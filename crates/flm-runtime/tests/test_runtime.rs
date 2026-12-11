// verification-level: V5
//!
//!
//! test
//! Integration tests for `flm-runtime` and `LocalBackend`.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{Message, MessageId, Role};
use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{
    BackendCaps, DEFAULT_MODEL_NAME, FinishReason, GenerateRequest, LocalBackend, ModelInfo,
    RuntimeError, RuntimeOptions, TokenEvent,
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
async fn test_worker_start_and_metadata() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;

    let info: ModelInfo = backend.model_info();
    assert_eq!(info.name, DEFAULT_MODEL_NAME);
    assert_eq!(info.vocab_size, 1024);
    assert_eq!(info.num_layers, 1);

    let caps: BackendCaps = backend.capabilities();
    assert!(caps.supports_reasoning);
    assert!(caps.supports_tools);

    let tokens = backend.tokenize("Hello world from Flm", true)?;
    assert_ne!(tokens.len(), 0);

    let count = backend.count_tokens("Hello world from Flm")?;
    assert!(count.get() > 0);
    Ok(())
}

#[tokio::test]
async fn test_generation_flow_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;

    let req = GenerateRequest {
        prompt: Some("The capital of France is".to_owned()),
        max_tokens: Some(5),
        greedy: true,
        ..GenerateRequest::default()
    };

    let mut handle = backend.submit(req)?;
    assert!(!handle.is_cancelled());

    let mut events = Vec::new();
    while let Some(event) = handle.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events.push(event);
        if is_done {
            break;
        }
    }

    assert!(
        events.len() >= 3,
        "Expected at least Accepted, Prefilled, and Done events"
    );

    match events.first() {
        Some(TokenEvent::Accepted { queue_pos, .. }) => {
            assert_eq!(*queue_pos, 0);
        }
        other => return Err(format!("Expected Accepted event first, got {other:?}").into()),
    }

    match events
        .iter()
        .find(|ev| matches!(ev, TokenEvent::Prefilled { .. }))
    {
        Some(TokenEvent::Prefilled {
            prompt_tokens,
            ttft,
            ..
        }) => {
            assert!(prompt_tokens.get() > 0);
            assert!(ttft.as_nanos() > 0);
        }
        other => return Err(format!("Expected Prefilled event, got {other:?}").into()),
    }

    match events.last() {
        Some(TokenEvent::Done { reason, usage }) => {
            assert_eq!(*reason, FinishReason::Length);
            assert_eq!(usage.completion_tokens, 5);
            assert!(usage.total_tokens >= 5);
        }
        other => return Err(format!("Expected Done event last, got {other:?}").into()),
    }
    Ok(())
}

#[test]
fn test_decode_loop_cancellation_within_one_token_on_drop() -> Result<(), Box<dyn std::error::Error>>
{
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };
    let mut session = SessionState::from_config(&engine.model.config);
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];
    logits[1] = 10.0;
    let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(16);
    let cancel_token = Arc::new(AtomicBool::new(false));

    let req = GenerateRequest {
        prompt: Some("Hi".to_owned()),
        max_tokens: Some(100),
        greedy: true,
        ..GenerateRequest::default()
    };

    let loop_engine = Arc::clone(&engine);
    let loop_cancel = Arc::clone(&cancel_token);
    let worker_thread = std::thread::spawn(move || {
        flm_runtime::worker::run_decode_loop(
            &loop_engine,
            &req,
            &mut session,
            &mut logits,
            &event_tx,
            &loop_cancel,
        )
    });

    let first_event = event_rx.blocking_recv().ok_or("First event must arrive")?;
    assert!(matches!(first_event, TokenEvent::Delta { .. }));

    cancel_token.store(true, Ordering::Release);
    drop(event_rx);

    let (reason, count) = worker_thread
        .join()
        .map_err(|join_err| format!("Worker thread join failed: {join_err:?}"))?;
    assert_eq!(reason, FinishReason::Cancelled);
    assert!(
        count <= 2,
        "Worker generated {count} tokens; must stop within at most 1 token of cancellation"
    );
    Ok(())
}

#[tokio::test]
async fn test_cancellation_within_one_token_on_drop() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;

    let req = GenerateRequest {
        prompt: Some("Hi".to_owned()),
        max_tokens: Some(50),
        greedy: true,
        ..GenerateRequest::default()
    };

    let mut handle = backend.submit(req)?;
    let cancel_token = Arc::clone(handle.cancel_token());

    let event1 = handle.recv().await.ok_or("Expected Accepted event")?;
    assert!(matches!(event1, TokenEvent::Accepted { .. }));

    let mut event2 = handle.recv().await.ok_or("Expected Prefilled event")?;
    while matches!(
        event2,
        TokenEvent::PrefillStarted { .. }
            | TokenEvent::PrefillProgress { .. }
            | TokenEvent::Stats(_)
    ) {
        event2 = handle.recv().await.ok_or("Expected Prefilled event")?;
    }
    assert!(matches!(event2, TokenEvent::Prefilled { .. }));

    let mut event3 = handle.recv().await.ok_or("Expected first Delta event")?;
    while matches!(
        event3,
        TokenEvent::TtftBreakdown { .. } | TokenEvent::Stats(_)
    ) {
        event3 = handle.recv().await.ok_or("Expected first Delta event")?;
    }
    assert!(matches!(event3, TokenEvent::Delta { .. }));

    drop(handle);
    assert!(cancel_token.load(Ordering::Relaxed));

    let next_req = GenerateRequest {
        prompt: Some("Quick response".to_owned()),
        max_tokens: Some(2),
        greedy: true,
        ..GenerateRequest::default()
    };

    let start_time = std::time::Instant::now();
    let mut next_handle = backend.submit(next_req)?;
    let accepted_event = next_handle.recv().await.ok_or("Expected Accepted event")?;
    let time_to_accepted = start_time.elapsed();
    assert!(
        time_to_accepted < Duration::from_secs(3),
        "Subsequent request must be accepted promptly, took {time_to_accepted:?}"
    );
    assert!(matches!(accepted_event, TokenEvent::Accepted { .. }));

    let mut next_events = vec![accepted_event];
    while let Some(event) = next_handle.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        next_events.push(event);
        if is_done {
            break;
        }
    }
    match next_events.last() {
        Some(TokenEvent::Done { reason, usage }) => {
            assert_eq!(*reason, FinishReason::Length);
            assert_eq!(usage.completion_tokens, 2);
        }
        other => return Err(format!("Expected Done event last, got {other:?}").into()),
    }
    Ok(())
}

#[tokio::test]
async fn test_explicit_abort_cancellation() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;

    let req = GenerateRequest {
        prompt: Some("Infinite generation test prompt".to_owned()),
        max_tokens: Some(100),
        greedy: true,
        ..GenerateRequest::default()
    };

    let mut handle = backend.submit(req)?;
    assert!(!handle.is_cancelled());

    let event1 = handle.recv().await.ok_or("Expected Accepted event")?;
    assert!(matches!(event1, TokenEvent::Accepted { .. }));

    let mut event2 = handle.recv().await.ok_or("Expected Prefilled event")?;
    while matches!(
        event2,
        TokenEvent::PrefillStarted { .. }
            | TokenEvent::PrefillProgress { .. }
            | TokenEvent::Stats(_)
    ) {
        event2 = handle.recv().await.ok_or("Expected Prefilled event")?;
    }
    assert!(matches!(event2, TokenEvent::Prefilled { .. }));

    let mut event3 = handle.recv().await.ok_or("Expected first Delta event")?;
    while matches!(
        event3,
        TokenEvent::TtftBreakdown { .. } | TokenEvent::Stats(_)
    ) {
        event3 = handle.recv().await.ok_or("Expected first Delta event")?;
    }
    assert!(matches!(event3, TokenEvent::Delta { .. }));

    handle.abort();
    assert!(handle.is_cancelled());

    let mut count_after_abort = 0;
    while let Some(event) = handle.recv().await {
        match event {
            TokenEvent::Delta { .. } => {
                count_after_abort += 1;
            }
            TokenEvent::Done { reason, .. } => {
                assert_eq!(reason, FinishReason::Cancelled);
                break;
            }
            _ => {}
        }
    }
    assert!(
        count_after_abort <= 1,
        "Stream should stop within at most 1 token after abort, but received {count_after_abort}"
    );
    Ok(())
}

#[tokio::test]
async fn test_queue_backpressure_and_rejection() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        max_queue_depth: 1,
        ..RuntimeOptions::default()
    };

    let backend = LocalBackend::from_engine(engine, options)?;

    let req1 = GenerateRequest {
        prompt: Some("Slow task 1".to_owned()),
        max_tokens: Some(50),
        ..GenerateRequest::default()
    };

    let req2 = GenerateRequest {
        prompt: Some("Slow task 2".to_owned()),
        max_tokens: Some(50),
        ..GenerateRequest::default()
    };

    let req3 = GenerateRequest {
        prompt: Some("Slow task 3".to_owned()),
        max_tokens: Some(50),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;

    let event1 = h1.recv().await.ok_or("Expected Accepted event for req1")?;
    assert!(matches!(event1, TokenEvent::Accepted { .. }));

    let h2 = backend.submit(req2)?;

    let Err(err3) = backend.submit(req3) else {
        return Err("Request 3 must be rejected because queue depth is 1".into());
    };

    match err3 {
        RuntimeError::QueueFull(max_depth) => {
            assert_eq!(max_depth, 1);
        }
        other => return Err(format!("Expected RuntimeError::QueueFull(1), got {other:?}").into()),
    }

    h1.abort();
    let mut h2 = h2;
    h2.abort();
    Ok(())
}

#[tokio::test]
async fn test_agent_backend_integration() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;

    let agent_backend: &dyn flm_agent::InferenceBackend = &backend;
    assert!(agent_backend.caps().supports_reasoning);

    let messages = vec![Message {
        id: MessageId::new("msg-1"),
        role: Role::User,
        content: vec![flm_agent::ContentPart::Text("Say hello".to_owned())],
        meta: flm_agent::MessageMeta {
            token_count: None,
            model: None,
            created_at: None,
            stats: None,
            parent: None,
            ..Default::default()
        },
    }];

    let agent_req = flm_agent::GenerateRequest {
        messages,
        temperature: 0.0,
        top_p: 1.0,
        max_tokens: Some(flm_agent::TokenCount::new(3)),
        session_id: None,
        ..Default::default()
    };

    let mut agent_handle = agent_backend
        .generate(agent_req)
        .await
        .map_err(|e| format!("Agent generate failed: {e}"))?;

    let mut event_count = 0;
    while let Some(event) = agent_handle.next_event().await {
        event_count += 1;
        if matches!(event, flm_agent::TokenEvent::Finish) {
            break;
        }
    }

    assert!(event_count > 0);
    Ok(())
}

#[tokio::test]
async fn test_agent_backend_abort_cancellation() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;

    let agent_backend: &dyn flm_agent::InferenceBackend = &backend;

    let messages = vec![Message {
        id: MessageId::new("msg-cancel-1"),
        role: Role::User,
        content: vec![flm_agent::ContentPart::Text("Count to 100".to_owned())],
        meta: flm_agent::MessageMeta {
            token_count: None,
            model: None,
            created_at: None,
            stats: None,
            parent: None,
            ..Default::default()
        },
    }];

    let agent_req = flm_agent::GenerateRequest {
        messages,
        temperature: 0.0,
        top_p: 1.0,
        max_tokens: Some(flm_agent::TokenCount::new(100)),
        session_id: None,
        ..Default::default()
    };

    let mut agent_handle = agent_backend
        .generate(agent_req)
        .await
        .map_err(|e| format!("Agent generate failed: {e}"))?;

    let first_event = agent_handle.next_event().await;
    assert!(first_event.is_some());

    agent_handle.abort();

    let mut events_after_abort = 0;
    while let Some(event) = agent_handle.next_event().await {
        events_after_abort += 1;
        if matches!(event, flm_agent::TokenEvent::Finish) {
            break;
        }
        assert!(
            events_after_abort <= 2,
            "Received too many events after abort: {events_after_abort}"
        );
    }
    assert!(
        events_after_abort <= 2,
        "Agent stream must terminate promptly after abort"
    );
    Ok(())
}

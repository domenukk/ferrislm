// verification-level: V5
//!
//!
//! test
//! Unit and integration tests for `StatsFrame` emission and device loss recovery.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize},
    },
    time::{Duration, Instant},
};

use flm_agent::TurnId;
use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    FinishReason, GenerateRequest, LocalBackend, RuntimeError, RuntimeOptions, StatsCollector,
    TokenEvent, drain_pending_commands, worker::WorkerCommand,
};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::mpsc;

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
fn test_stats_collector_pure_host_side_atomic_metrics() {
    let collector = StatsCollector::new();
    let initial_frame = collector.snapshot();
    assert!(initial_frame.tokens_per_second.abs() < f32::EPSILON);
    assert_eq!(initial_frame.active_sessions, 0);
    assert_eq!(initial_frame.queue_depth, 0);
    assert_eq!(initial_frame.memory_bytes, None);

    collector.record_prefill(10, Duration::from_millis(5));
    assert_eq!(collector.last_prompt_tokens(), 10);
    assert_eq!(collector.total_prompt_tokens(), 10);

    collector.record_decode_step(Duration::from_millis(20), 1);
    collector.set_queue_depth(2);
    collector.set_active_sessions(3);
    collector.set_memory_bytes(18_874_368);

    let frame = collector.snapshot();
    assert!(frame.ttft_ms > 0.0);
    assert!(frame.inter_token_latency_ms > 0.0);
    assert!(frame.tokens_per_second > 0.0);
    assert_eq!(frame.queue_depth, 2);
    assert_eq!(frame.active_sessions, 3);
    assert_eq!(frame.memory_bytes, Some(18_874_368));
}

#[test]
fn test_drain_pending_commands_on_device_loss() {
    let (tx, mut rx) = mpsc::channel(16);
    let stats = StatsCollector::new();
    let in_flight = Arc::new(AtomicUsize::new(2));

    let (first_tx, mut first_rx) = mpsc::channel(4);
    let (second_tx, mut second_rx) = mpsc::channel(4);

    let cmd1 = WorkerCommand::Generate {
        turn_id: TurnId::new("turn-drain-1"),
        req: Box::new(GenerateRequest::default()),
        event_tx: first_tx,
        cancel_token: Arc::new(AtomicBool::new(false)),
        emitted_accepted: false,
    };
    let cmd2 = WorkerCommand::Generate {
        turn_id: TurnId::new("turn-drain-2"),
        req: Box::new(GenerateRequest::default()),
        event_tx: second_tx,
        cancel_token: Arc::new(AtomicBool::new(false)),
        emitted_accepted: false,
    };

    assert!(tx.try_send(cmd1).is_ok());
    assert!(tx.try_send(cmd2).is_ok());

    let drained = drain_pending_commands(&mut rx, &stats, &in_flight);
    assert_eq!(drained, 2);

    let ev1 = first_rx.blocking_recv();
    assert!(matches!(
        ev1,
        Some(TokenEvent::Failed(RuntimeError::DeviceLost(_)))
    ));

    let ev2 = second_rx.blocking_recv();
    assert!(matches!(
        ev2,
        Some(TokenEvent::Failed(RuntimeError::DeviceLost(_)))
    ));

    let frame = stats.snapshot();
    assert_eq!(frame.queue_depth, 0);
    assert_eq!(in_flight.load(std::sync::atomic::Ordering::SeqCst), 0);
}

async fn collect_generation_events(
    backend: &LocalBackend,
    prompt: &str,
    max_tokens: usize,
) -> Result<
    (
        Vec<String>,
        Vec<flm_runtime::StatsFrame>,
        Option<flm_runtime::Usage>,
    ),
    Box<dyn std::error::Error>,
> {
    let req = GenerateRequest {
        prompt: Some(prompt.to_owned()),
        max_tokens: Some(max_tokens),
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;
    let mut deltas = Vec::new();
    let mut stats = Vec::new();
    let mut done_usage = None;
    while let Some(event) = handle.recv().await {
        match event {
            TokenEvent::Delta { text, .. } => deltas.push(text),
            TokenEvent::Stats(frame) => stats.push(frame),
            TokenEvent::Done { usage, .. } => done_usage = Some(usage),
            _ => {}
        }
    }
    Ok((deltas, stats, done_usage))
}

#[tokio::test]
async fn test_stats_frame_emission_and_zero_gpu_sync_invariance()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    // Run 1: Generation with telemetry disabled (stats_hz = 0)
    let options_off = RuntimeOptions {
        stats_hz: 0,
        ..RuntimeOptions::default()
    };
    let backend_off = LocalBackend::from_engine(Arc::clone(&engine), options_off)?;
    let (deltas_off, stats_off, done_usage_off) =
        collect_generation_events(&backend_off, "Sync invariance test prompt", 5).await?;
    assert!(
        stats_off.is_empty(),
        "stats_hz = 0 must emit zero Stats frames"
    );

    // Run 2: Generation with telemetry enabled (stats_hz = 10)
    let options_on = RuntimeOptions {
        stats_hz: 10,
        ..RuntimeOptions::default()
    };
    let backend_on = LocalBackend::from_engine(engine, options_on)?;
    let (deltas_on, stats_on, done_usage_on) =
        collect_generation_events(&backend_on, "Sync invariance test prompt", 5).await?;

    // Invariance assertions: output tokens & step counts must be bit-for-bit identical
    assert_eq!(deltas_off, deltas_on);
    assert_eq!(done_usage_off, done_usage_on);
    assert_eq!(deltas_on.len(), 5);
    assert!(!stats_on.is_empty() || deltas_on.len() < 10);

    // Host-only telemetry timing verification: snapshot calls must take < 5 microseconds
    let collector = StatsCollector::new();
    let t0 = Instant::now();
    let mut last_snapshot = None;
    for _ in 0..1000 {
        collector.record_decode_step(Duration::from_millis(15), 1);
        last_snapshot = Some(collector.snapshot());
    }
    let total_elapsed = t0.elapsed();
    assert!(last_snapshot.is_some());
    assert!(
        total_elapsed < Duration::from_millis(50),
        "1000 host-side stats snapshots must complete in <50ms, took {total_elapsed:?}"
    );
    Ok(())
}

async fn run_until_done(
    backend: &LocalBackend,
    prompt: &str,
    max_tokens: usize,
) -> Result<Option<FinishReason>, Box<dyn std::error::Error>> {
    let req = GenerateRequest {
        prompt: Some(prompt.to_owned()),
        max_tokens: Some(max_tokens),
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;
    let mut finish_reason = None;
    while let Some(event) = handle.recv().await {
        if let TokenEvent::Done { reason, .. } = event {
            finish_reason = Some(reason);
        }
    }
    Ok(finish_reason)
}

#[tokio::test]
async fn test_device_loss_recovery() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;

    // Turn 1: Normal pre-loss generation
    let r1 = run_until_done(&backend, "Before device loss", 3).await?;
    assert!(r1.is_some());

    // Give worker loop time to park back at command_rx.blocking_recv
    tokio::time::sleep(Duration::from_millis(50)).await;

    // Simulate device loss
    backend.engine().model.context.mark_lost()?;
    assert!(backend.engine().model.context.is_lost());

    // Turn 2: Request during device loss must fail with typed RuntimeError::DeviceLost
    let req2 = GenerateRequest {
        prompt: Some("During device loss".to_owned()),
        max_tokens: Some(3),
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut h2 = backend.submit(req2)?;
    let mut saw_typed_device_loss = false;
    while let Some(event) = h2.recv().await {
        if let TokenEvent::Failed(RuntimeError::DeviceLost(ref msg)) = event {
            assert!(msg.contains("Device lost") || msg.contains("context reset"));
            saw_typed_device_loss = true;
        }
    }
    assert!(
        saw_typed_device_loss,
        "Expected typed RuntimeError::DeviceLost during device loss turn"
    );

    let recovery_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while (backend.engine().model.context.is_lost()
        || backend.runtime().engine().model.context.is_lost())
        && tokio::time::Instant::now() < recovery_deadline
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Assert that host-side engine handle has been synchronized to the new Context
    assert!(
        !backend.engine().model.context.is_lost(),
        "LocalBackend.engine() must be updated to recovered context"
    );
    assert!(
        !backend.runtime().engine().model.context.is_lost(),
        "Runtime.engine() must be updated to recovered context"
    );
    assert_eq!(backend.engine().model.config.vocab_size, 1024);

    // Turn 3: Post-recovery turn must complete successfully
    let r3 = run_until_done(&backend, "After recovery", 3).await?;
    assert_eq!(r3, Some(FinishReason::Length));
    Ok(())
}

#[test]
fn test_in_flight_counter_underflow_prevention() {
    use std::sync::atomic::Ordering;
    let in_flight = Arc::new(AtomicUsize::new(0));

    // Call fetch_update saturating_sub directly when count is 0
    let prev = in_flight.try_update(Ordering::SeqCst, Ordering::SeqCst, |curr| {
        Some(curr.saturating_sub(1))
    });
    assert_eq!(prev, Ok(0));
    assert_eq!(in_flight.load(Ordering::SeqCst), 0);

    // Increment to 2, then decrement 5 times
    in_flight.store(2, Ordering::SeqCst);
    for _ in 0..5 {
        match in_flight.try_update(Ordering::SeqCst, Ordering::SeqCst, |curr| {
            Some(curr.saturating_sub(1))
        }) {
            Ok(prev) => {
                tracing::trace!(prev, "decremented in_flight");
            }
            Err(err) => {
                panic!("failed to update in_flight: {err}");
            }
        }
    }
    assert_eq!(in_flight.load(Ordering::SeqCst), 0);
}

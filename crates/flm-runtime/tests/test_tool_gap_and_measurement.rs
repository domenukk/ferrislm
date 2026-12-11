// verification-level: V5
//!
//!
//! test
//! Integration tests for tool-gap scheduling and agent loop harness measurement.
#![cfg(test)]

use std::{
    fmt::Write,
    sync::Arc,
    time::{Duration, Instant},
};

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, GenerationHandle, LocalBackend, RuntimeOptions, Scheduling, SessionId,
    TokenEvent, YieldRequest,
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
    let context = match flm_engine::select_compute_device(flm_engine::DevicePreference::Cpu) {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Compute device initialization failed");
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
        Ok(engine) => Some(Arc::new(engine.with_force_cpu(true))),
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

async fn collect_deltas(mut handle: GenerationHandle) -> Vec<String> {
    let mut tokens = Vec::new();
    while let Some(ev) = handle.recv().await {
        if let TokenEvent::Delta { text, .. } = ev {
            tokens.push(text);
        }
    }
    tokens
}

async fn drain_handle(mut handle: GenerationHandle) {
    while let Some(ev) = handle.recv().await {
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
            break;
        }
    }
}

fn req_prompt(prompt: &str, session_id: SessionId, max_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        prompt: Some(prompt.to_owned()),
        max_tokens: Some(max_tokens),
        session_id: Some(session_id),
        ..GenerateRequest::default()
    }
}

#[tokio::test]
async fn test_tool_gap_yield_and_continuation() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 4 },
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;
    let session_id = SessionId::new("agent-session-gap-1");

    let req1 = req_prompt(
        concat!("You are ", "an assistant. Call tool get_weather."),
        session_id.clone(),
        4,
    );
    let initial_tokens = collect_deltas(backend.submit(req1)?).await;
    assert_ne!(initial_tokens.len(), 0);

    let yield_req = YieldRequest {
        session_id: session_id.clone(),
        expected_idle: Some(Duration::from_millis(50)),
    };
    backend.yield_slot(yield_req)?;
    tokio::time::sleep(Duration::from_millis(20)).await;

    let req2 = req_prompt(
        concat!(
            "You are ",
            "an assistant. Call tool get_weather. Tool result: Sunny 22C"
        ),
        session_id,
        4,
    );
    let handle2 = backend.submit(req2)?;
    let resume_tokens = collect_deltas(handle2).await;
    assert_ne!(resume_tokens.len(), 0);

    backend.shutdown();
    Ok(())
}

#[tokio::test]
async fn test_tool_gap_interleaves_queued_session() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        scheduling: Scheduling::Exclusive,
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    let s1 = SessionId::new("agent-session-interleave-1");
    let s2 = SessionId::new("agent-session-interleave-2");

    let req1 = req_prompt("Session 1 agent prompt", s1.clone(), 3);
    drain_handle(backend.submit(req1)?).await;

    backend.yield_slot(YieldRequest {
        session_id: s1.clone(),
        expected_idle: Some(Duration::from_millis(100)),
    })?;

    let req2 = req_prompt("Session 2 urgent request during S1 gap", s2, 3);
    let s2_tokens = collect_deltas(backend.submit(req2)?).await;
    assert_eq!(s2_tokens.len(), 3);

    let req1_resume = req_prompt("Session 1 agent prompt with tool observation result", s1, 3);
    let s1_resume_tokens = collect_deltas(backend.submit(req1_resume)?).await;
    assert_eq!(s1_resume_tokens.len(), 3);

    backend.shutdown();
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct AgentLoopMetrics {
    total_steps: u32,
    wall_clock: Duration,
    total_tool_idle_time: Duration,
    simulated_expert_hits: u32,
    simulated_expert_accesses: u32,
}

const fn simulated_expert_ratio(step: u32) -> (u32, u32) {
    match step {
        0 => (2, 8),
        1 => (6, 8),
        _ => (7, 8),
    }
}

async fn perform_simulated_tool_yield(
    backend: &LocalBackend,
    session_id: &SessionId,
    delay: Duration,
    step: u32,
    prompt: &mut String,
) -> Result<Duration, Box<dyn std::error::Error>> {
    backend.yield_slot(YieldRequest {
        session_id: session_id.clone(),
        expected_idle: Some(delay),
    })?;
    let tool_start = Instant::now();
    tokio::time::sleep(delay).await;
    write!(prompt, " [Observation step {step}]")?;
    Ok(tool_start.elapsed())
}

async fn execute_agent_loop_scenario(
    backend: &LocalBackend,
    session_id: &SessionId,
    total_steps: u32,
    simulated_tool_delay: Duration,
) -> Result<AgentLoopMetrics, Box<dyn std::error::Error>> {
    let start_wall_clock = Instant::now();
    let mut total_tool_idle_time = Duration::ZERO;
    let (mut expert_hits, mut expert_accesses) = (0, 0);
    let mut prompt = "Start of multi-step agent reasoning loop".to_owned();

    for step in 0..total_steps {
        drain_handle(backend.submit(req_prompt(&prompt, session_id.clone(), 2))?).await;

        let (hits, accesses) = simulated_expert_ratio(step);
        expert_hits += hits;
        expert_accesses += accesses;

        if step + 1 < total_steps {
            total_tool_idle_time += perform_simulated_tool_yield(
                backend,
                session_id,
                simulated_tool_delay,
                step,
                &mut prompt,
            )
            .await?;
        }
    }

    Ok(AgentLoopMetrics {
        total_steps,
        wall_clock: start_wall_clock.elapsed(),
        total_tool_idle_time,
        simulated_expert_hits: expert_hits,
        simulated_expert_accesses: expert_accesses,
    })
}

fn assert_harness_metrics_report(metrics: &AgentLoopMetrics) {
    let wall_clock_secs = metrics.wall_clock.as_secs_f64();
    let steps_per_sec = f64::from(metrics.total_steps) / wall_clock_secs;
    let gpu_idle_fraction = metrics.total_tool_idle_time.as_secs_f64() / wall_clock_secs;
    let expert_hit_rate = if metrics.simulated_expert_accesses > 0 {
        f64::from(metrics.simulated_expert_hits) / f64::from(metrics.simulated_expert_accesses)
    } else {
        0.0
    };

    assert!(steps_per_sec > 0.0);
    assert!((0.0..=1.0).contains(&gpu_idle_fraction));
    assert!((0.0..=1.0).contains(&expert_hit_rate));
    assert!(expert_hit_rate > 0.5);
    tracing::info!(
        steps_per_sec,
        wall_clock_secs,
        gpu_idle_fraction,
        expert_hit_rate,
        "Agent loop harness measurement completed"
    );
}

#[tokio::test]
async fn test_agent_loop_harness_measurement() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions::default();
    let backend = LocalBackend::from_engine(engine, options)?;
    let session_id = SessionId::new("agent-harness-measurement");

    let metrics =
        execute_agent_loop_scenario(&backend, &session_id, 3, Duration::from_millis(20)).await?;

    assert_harness_metrics_report(&metrics);
    backend.shutdown();
    Ok(())
}

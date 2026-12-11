// verification-level: V5
//! Integration tests for worker panic isolation and bounded worker respawn (`L149.B.1`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Duration};

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    FinishReason, GenerateRequest, Runtime, RuntimeError, RuntimeOptions, Scheduling, SessionId,
    ThermalState, TokenEvent,
    worker::{set_decode_step_panic_fault_once, set_worker_unexpected_exit_fault_once},
};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::Mutex;

static TEST_FAULT_MUTEX: Mutex<()> = Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 1024;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 8;
const SHORT_RESTART_INTERVAL_MS: u64 = 40;
const POST_EXIT_SETTLE_MS: u64 = 5;
const COOLDOWN_WAIT_MS: u64 = 45;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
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
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize"
            );
            flm_testkit::gpu::warn_no_gpu();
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

async fn drain_handle_events(mut handle: flm_runtime::GenerationHandle) -> Vec<TokenEvent> {
    let mut events = Vec::new();
    while let Some(ev) = handle.recv().await {
        let terminal = matches!(
            ev,
            TokenEvent::Done { .. } | TokenEvent::Finished { .. } | TokenEvent::Failed(_)
        );
        events.push(ev);
        if terminal {
            break;
        }
    }
    events
}

#[tokio::test]
async fn test_decode_panic_isolates_single_request_and_next_request_succeeds()
-> Result<(), Box<dyn std::error::Error>> {
    let _serial = TEST_FAULT_MUTEX.lock().await;
    set_decode_step_panic_fault_once("");
    set_worker_unexpected_exit_fault_once(false);

    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let runtime = Runtime::new(engine, RuntimeOptions::default())?;
    let pinned_sid = SessionId::new("sess-l149-panic-isolated");

    // 1. Seed the session in SessionRegistry with a normal turn.
    let seed_req = GenerateRequest {
        session_id: Some(pinned_sid.clone()),
        prompt_tokens: Some(vec![1, 2, 3, 4]),
        max_tokens: Some(2),
        greedy: true,
        ..GenerateRequest::default()
    };
    let seed_events = drain_handle_events(runtime.submit(seed_req)?).await;
    assert!(
        seed_events.iter().any(|ev| matches!(
            ev,
            TokenEvent::Done {
                reason: FinishReason::Length,
                ..
            }
        )),
        "Seed turn must complete normally: {seed_events:?}"
    );
    assert_eq!(
        runtime.stats().active_sessions,
        1,
        "Seeded session must reside in SessionRegistry before panic"
    );

    // 2. Arm the one-shot decode step panic fault and submit a request extending that session.
    let fault_msg = "simulated decode step panic (L149.B.1)";
    set_decode_step_panic_fault_once(fault_msg);

    let panicking_req = GenerateRequest {
        session_id: Some(pinned_sid.clone()),
        prompt_tokens: Some(vec![1, 2, 3, 4, 5, 6]),
        max_tokens: Some(3),
        greedy: true,
        ..GenerateRequest::default()
    };
    let panic_events = drain_handle_events(runtime.submit(panicking_req)?).await;

    // Half-written session state must be evicted and all slots/in-flight counters released
    // before the next request is submitted.
    let active_sessions_after_panic = runtime.stats().active_sessions;
    let in_flight_after_panic = runtime.in_flight_count();
    let active_slots_after_panic = runtime.prefill_admission_stats().active_slots;

    // 3. Submit a follow-up request on the same Runtime immediately (Gate R: without catch_unwind,
    // this second request fails with RuntimeError::WorkerChannelClosed).
    let next_req = GenerateRequest {
        session_id: Some(SessionId::new("l149-healthy-followup-session")),
        prompt_tokens: Some(vec![10, 11, 12]),
        max_tokens: Some(3),
        greedy: true,
        ..GenerateRequest::default()
    };
    let next_handle = runtime.submit(next_req)?;
    let next_events = drain_handle_events(next_handle).await;
    let anchor_after_panic = runtime.snapshot_anchor(&pinned_sid);

    let failed_err = panic_events.iter().find_map(|ev| match ev {
        TokenEvent::Failed(err) => Some(err),
        _ => None,
    });
    let Some(err) = failed_err else {
        return Err(format!(
            "Expected TokenEvent::Failed(RuntimeError::WorkerPanicked), got: {panic_events:?}"
        )
        .into());
    };
    match err {
        RuntimeError::WorkerPanicked { message } => {
            assert!(
                message.contains(fault_msg),
                "Expected panic message containing {fault_msg:?}, got {message:?}"
            );
        }
        other => {
            return Err(format!("Expected RuntimeError::WorkerPanicked, got {other:?}").into());
        }
    }
    assert_eq!(err.worker_panic_message(), Some(fault_msg));

    assert_eq!(
        active_sessions_after_panic, 0,
        "Panicked session must be evicted from SessionRegistry"
    );
    assert!(
        anchor_after_panic.is_none(),
        "Evicted session must have no retained anchor snapshot"
    );
    assert_eq!(in_flight_after_panic, 0);
    assert_eq!(active_slots_after_panic, 0);
    assert_eq!(
        runtime.worker_restarts_total(),
        0,
        "Worker loop must keep running without thread exit on caught turn panic"
    );
    let delta_count = next_events
        .iter()
        .filter(|ev| matches!(ev, TokenEvent::Delta { .. }))
        .count();
    assert!(
        delta_count > 0,
        "Follow-up request must emit decoded tokens: {next_events:?}"
    );
    match next_events.last() {
        Some(TokenEvent::Done { reason, usage }) => {
            assert_eq!(*reason, FinishReason::Length);
            assert_eq!(usage.completion_tokens, 3);
        }
        other => {
            return Err(format!(
                "Expected Done event on follow-up request after panic, got {other:?}"
            )
            .into());
        }
    }
    assert_eq!(runtime.stats().active_sessions, 1);
    Ok(())
}

#[tokio::test]
async fn test_round_robin_decode_panic_isolates_turn_and_keeps_worker_alive()
-> Result<(), Box<dyn std::error::Error>> {
    let _serial = TEST_FAULT_MUTEX.lock().await;
    set_decode_step_panic_fault_once("");
    set_worker_unexpected_exit_fault_once(false);

    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 2 },
        ..RuntimeOptions::default()
    };
    let runtime = Runtime::new(engine, options)?;

    set_decode_step_panic_fault_once("round-robin slice decode panic");
    let req1 = GenerateRequest {
        session_id: Some(SessionId::new("sess-rr-panic")),
        prompt_tokens: Some(vec![1, 2, 3]),
        max_tokens: Some(4),
        greedy: true,
        ..GenerateRequest::default()
    };
    let events1 = drain_handle_events(runtime.submit(req1)?).await;
    assert!(
        events1.iter().any(|ev| matches!(
            ev,
            TokenEvent::Failed(RuntimeError::WorkerPanicked { message })
                if message.contains("round-robin slice decode panic")
        )),
        "Expected WorkerPanicked in round-robin turn, got: {events1:?}"
    );
    assert_eq!(runtime.stats().active_sessions, 0);

    let req2 = GenerateRequest {
        session_id: Some(SessionId::new("sess-rr-healthy")),
        prompt_tokens: Some(vec![4, 5, 6]),
        max_tokens: Some(4),
        greedy: true,
        ..GenerateRequest::default()
    };
    let events2 = drain_handle_events(runtime.submit(req2)?).await;
    assert!(
        events2.iter().any(|ev| matches!(
            ev,
            TokenEvent::Done {
                reason: FinishReason::Length,
                ..
            }
        )),
        "Healthy round-robin request after panic must complete: {events2:?}"
    );
    Ok(())
}

#[tokio::test]
async fn test_worker_respawns_after_unexpected_exit_once_per_interval()
-> Result<(), Box<dyn std::error::Error>> {
    let _serial = TEST_FAULT_MUTEX.lock().await;
    set_decode_step_panic_fault_once("");
    set_worker_unexpected_exit_fault_once(false);

    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let interval = Duration::from_millis(SHORT_RESTART_INTERVAL_MS);
    let runtime =
        Runtime::new(engine, RuntimeOptions::default())?.with_worker_restart_interval(interval);
    assert_eq!(runtime.worker_restart_interval(), interval);
    assert_eq!(runtime.worker_restarts_total(), 0);

    // Trigger an unexpected worker thread exit on the next command.
    set_worker_unexpected_exit_fault_once(true);
    runtime.set_thermal_state(ThermalState::Nominal)?;
    std::thread::sleep(Duration::from_millis(POST_EXIT_SETTLE_MS));

    // Before the restart interval elapses, submitting must fail with WorkerChannelClosed.
    let early_req = GenerateRequest {
        prompt_tokens: Some(vec![1, 2]),
        max_tokens: Some(2),
        greedy: true,
        ..GenerateRequest::default()
    };
    let premature_submit = runtime.submit(early_req);
    assert!(
        matches!(premature_submit, Err(RuntimeError::WorkerChannelClosed)),
        "Expected WorkerChannelClosed before restart interval elapses, got: {premature_submit:?}"
    );
    assert_eq!(runtime.worker_restarts_total(), 0);

    // Wait for the configured restart interval to elapse; the next request must respawn the worker.
    std::thread::sleep(Duration::from_millis(COOLDOWN_WAIT_MS));
    let recovered_req = GenerateRequest {
        prompt_tokens: Some(vec![1, 2, 3]),
        max_tokens: Some(2),
        greedy: true,
        ..GenerateRequest::default()
    };
    let handle = runtime.submit(recovered_req)?;
    assert_eq!(
        runtime.worker_restarts_total(),
        1,
        "Worker restart counter must increment to 1 after respawn"
    );
    let events = drain_handle_events(handle).await;
    assert!(
        events.iter().any(|ev| matches!(
            ev,
            TokenEvent::Done {
                reason: FinishReason::Length,
                ..
            }
        )),
        "Request after worker respawn must succeed: {events:?}"
    );
    Ok(())
}

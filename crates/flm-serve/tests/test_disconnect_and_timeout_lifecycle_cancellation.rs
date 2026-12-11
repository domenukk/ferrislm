// verification-level: V5
//! End-to-end integration test for Immediate Disconnect & Timeout Cancellation
//! with Prefill Queue Pruning from Axum SSE streams down to `flm-runtime`.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use axum::{
    body::Body,
    http::{Request as HttpRequest, StatusCode},
};
use flm_runtime::{
    MAX_CANCELLATION_CHUNK_TOKENS, Runtime, RuntimeOptions, Scheduling,
    prefill_tokens_executed_count, pruned_prefill_queue_count, reset_cancellation_telemetry,
};
use flm_serve::{AppState, InferenceBackend, ServeConfig, build_router};
use flm_testkit::MockBackend;
use tower::ServiceExt as _;

const LONG_PROMPT_REPEATS: usize = 320;
const SHORT_TIMEOUT_MS: u64 = 80;
const MAX_DRAIN_WAIT_ITERATIONS: usize = 1500;
const DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(20);
const TIMEOUT_DRAIN_WAIT_ITERATIONS: usize = 300;
const TIMEOUT_POLL_INTERVAL: Duration = Duration::from_millis(10);

fn build_sse_request(
    prompt: &str,
    session_id: &str,
) -> Result<HttpRequest<Body>, Box<dyn std::error::Error>> {
    let body = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": prompt}],
        "stream": true,
        "max_tokens": 32
    });
    let req = HttpRequest::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("x-flm-session-id", session_id)
        .body(Body::from(serde_json::to_vec(&body)?))?;
    Ok(req)
}

#[tokio::test]
async fn test_disconnect_and_timeout_lifecycle_cancellation()
-> Result<(), Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 512,
    };
    let config_json = spec.config_json_string();
    let Some(runtime) = Runtime::with_dummy_engine(
        &config_json,
        RuntimeOptions {
            scheduling: Scheduling::RoundRobin {
                quantum_tokens: MAX_CANCELLATION_CHUNK_TOKENS,
            },
            max_queue_depth: 16,
            ..RuntimeOptions::default()
        },
    ) else {
        eprintln!(
            "Skipping test: Vulkan / Lavapipe dummy engine runtime not available on this host"
        );
        return Ok(());
    };

    reset_cancellation_telemetry();
    let prev_grace = flm_serve::StreamReplayHub::global().reconnect_grace_period();
    flm_serve::StreamReplayHub::global().set_reconnect_grace_period(Duration::ZERO);

    let mock_backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::with_responses(
        "mock-model",
        vec!["ok".to_owned()],
    ));
    let serve_config = ServeConfig {
        request_timeout: Duration::from_secs(5),
        ..ServeConfig::default()
    };
    let state =
        Arc::new(AppState::new(mock_backend, serve_config).with_runtime(Arc::clone(&runtime)));
    let app = build_router(Arc::clone(&state));

    // 1. Submit 3 concurrent streaming requests through Axum SSE router.
    // Drop responses 2 and 3 immediately (simulating client disconnect while queued in prefill queue),
    // and drop response 1 to abort chunked prefill at <= 256-token boundary.
    let long_prompt = "stream cancellation token ".repeat(LONG_PROMPT_REPEATS);
    let resp1 = app
        .clone()
        .oneshot(build_sse_request(&long_prompt, "axum-sess-1")?)
        .await?;
    let resp2 = app
        .clone()
        .oneshot(build_sse_request(&long_prompt, "axum-sess-2")?)
        .await?;
    let resp3 = app
        .clone()
        .oneshot(build_sse_request(&long_prompt, "axum-sess-3")?)
        .await?;

    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(resp3.status(), StatusCode::OK);

    // Drop queued client streams 2 and 3 first, then drop head-of-line stream 1.
    drop(resp2);
    drop(resp3);
    drop(resp1);

    // Wait for the runtime worker to process the atomic cancel flags and prune the queue.
    for _ in 0..MAX_DRAIN_WAIT_ITERATIONS {
        if runtime.in_flight_count() == 0 && state.active_requests_count() == 0 {
            break;
        }
        tokio::time::sleep(DRAIN_POLL_INTERVAL).await;
    }

    assert!(
        pruned_prefill_queue_count() >= 2,
        "expected >= 2 queued SSE requests to be pruned from prefill admission queue, got {}",
        pruned_prefill_queue_count()
    );
    assert!(
        prefill_tokens_executed_count() <= MAX_CANCELLATION_CHUNK_TOKENS as u64,
        "expected <= {MAX_CANCELLATION_CHUNK_TOKENS} prefill tokens executed across dropped streams, got {}",
        prefill_tokens_executed_count()
    );
    assert_eq!(
        runtime.in_flight_count(),
        0,
        "runtime in_flight_count must return to 0 after Axum stream drops"
    );
    assert_eq!(
        state.active_requests_count(),
        0,
        "AppState active_requests_count must return to 0 after Axum stream drops"
    );
    assert_eq!(
        runtime.stats().active_sessions,
        0,
        "0 sessions may leak in SessionRegistry after Axum stream drops"
    );

    // 2. Verify request_timeout cancels a slow/queued request and leaves 0 leaked sessions.
    let timeout_backend: Arc<dyn InferenceBackend> = Arc::new(
        MockBackend::with_responses("mock-model", vec!["word ".repeat(64)])
            .with_inter_token_delay(Duration::from_millis(40))
            .with_real_delay(true),
    );
    let timeout_state = Arc::new(AppState::new(
        timeout_backend,
        ServeConfig {
            request_timeout: Duration::from_millis(SHORT_TIMEOUT_MS),
            ..ServeConfig::default()
        },
    ));
    let timeout_app = build_router(Arc::clone(&timeout_state));
    let timeout_resp = timeout_app
        .oneshot(build_sse_request(
            "timeout test prompt",
            "axum-timeout-sess",
        )?)
        .await?;
    assert_eq!(timeout_resp.status(), StatusCode::OK);

    // Hold the response open past SHORT_TIMEOUT_MS so the server-side request_timeout fires.
    tokio::time::sleep(Duration::from_millis(SHORT_TIMEOUT_MS * 3)).await;
    drop(timeout_resp);

    for _ in 0..TIMEOUT_DRAIN_WAIT_ITERATIONS {
        if timeout_state.active_requests_count() == 0 {
            break;
        }
        tokio::time::sleep(TIMEOUT_POLL_INTERVAL).await;
    }

    assert_eq!(
        timeout_state.active_requests_count(),
        0,
        "active_requests_count must return to 0 after request_timeout cancellation"
    );

    flm_serve::StreamReplayHub::global().set_reconnect_grace_period(prev_grace);

    Ok(())
}

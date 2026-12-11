// verification-level: V6
//! Integration acceptance tests for `L140.B.2`:
//! Batch concurrent decode steps (`step_multi_session_decode_batch`, `flm_decode_batch_size` histogram telemetry).
//!
//! Verifies:
//! 1. Four concurrent streaming HTTP requests produce the same greedy tokens as four sequential ones;
//! 2. The histogram / batch telemetry records batches larger than one (`batch_size > 1`);
//! 3. Gate R: Capping the batch at one (`max_batch_size = 1`) causes the histogram assertion
//!    for batch sizes > 1 to fail.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_runtime::{
    Runtime, RuntimeOptions,
    worker::{
        decode_batch_size_snapshot, reset_decode_batch_size_histogram, reset_max_batch_size,
        set_max_batch_size,
    },
};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig, build_router,
    names::{HEADER_FLM_SESSION, METRIC_DECODE_BATCH_SIZE},
};
use flm_testkit::tiny_model::TinyModelSpec;
use tower::ServiceExt;

const TEST_MODEL: &str = "bailing-l140-concurrent-batching-model";
const CHAT_URI: &str = "/v1/chat/completions";
const METRICS_URI: &str = "/metrics";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_BODY_READ_BYTES: usize = 65_536;

const PROMPT_1: &str =
    "Explain the mechanics of lockstep multi-session decode batching in ferrisLM.";
const PROMPT_2: &str =
    "Describe how memory budget fitting caps continuous batch scheduling parallel slots.";
const PROMPT_3: &str =
    "Detail the Prometheus telemetry format for observed decode batch size histograms.";
const PROMPT_4: &str =
    "Show why deterministic greedy decoding produces identical tokens under batching.";

fn build_test_backend() -> Arc<RuntimeBackend> {
    let mut options = RuntimeOptions::concurrent();
    options.max_active_prefill_slots = 4;
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 4096,
    };
    let config_json = spec.config_json_string();
    let rt = Runtime::with_dummy_engine(&config_json, options)
        .expect("Failed to initialize dummy runtime engine");
    Arc::new(RuntimeBackend::new_with_model(rt, TEST_MODEL))
}

fn make_streaming_req(session_id: &str, prompt: &str) -> Request<Body> {
    let payload = serde_json::json!({
        "model": TEST_MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 4,
        "stream": true,
        "temperature": 0.0,
    });
    Request::builder()
        .method("POST")
        .uri(CHAT_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(HEADER_FLM_SESSION, session_id)
        .body(Body::from(payload.to_string()))
        .expect("Failed to construct HTTP request")
}

async fn collect_streaming_content(
    response: axum::response::Response,
) -> flm_common::Result<String> {
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), MAX_BODY_READ_BYTES)
        .await
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Failed to read body: {e}")))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| flm_common::Error::InvalidArgument(format!("UTF-8 error: {e}")))?;
    let mut full = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(data) = trimmed.strip_prefix("data: ") {
            let data = data.trim();
            if data == "[DONE]" || data.is_empty() {
                continue;
            }
            match serde_json::from_str::<serde_json::Value>(data) {
                Ok(val) => {
                    if let Some(choices) = val.get("choices").and_then(|c| c.as_array())
                        && let Some(choice) = choices.first()
                        && let Some(delta) = choice.get("delta")
                        && let Some(content) = delta.get("content").and_then(|c| c.as_str())
                    {
                        full.push_str(content);
                    }
                }
                Err(err) => {
                    panic!("failed to parse chunk json `{data}`: {err}");
                }
            }
        }
    }
    Ok(full)
}

async fn dispatch_four_concurrent(
    app: &axum::Router,
    session_prefix: &str,
) -> flm_common::Result<(String, String, String, String)> {
    let first_app = app.clone();
    let second_app = app.clone();
    let third_app = app.clone();
    let fourth_app = app.clone();
    let outbound_http_req_alpha = make_streaming_req(&format!("{session_prefix}-1"), PROMPT_1);
    let outbound_http_req_beta = make_streaming_req(&format!("{session_prefix}-2"), PROMPT_2);
    let outbound_http_req_gamma = make_streaming_req(&format!("{session_prefix}-3"), PROMPT_3);
    let outbound_http_req_delta = make_streaming_req(&format!("{session_prefix}-4"), PROMPT_4);

    let (task_alpha, task_beta, task_gamma, task_delta) = tokio::join!(
        tokio::spawn(async move { first_app.oneshot(outbound_http_req_alpha).await }),
        tokio::spawn(async move { second_app.oneshot(outbound_http_req_beta).await }),
        tokio::spawn(async move { third_app.oneshot(outbound_http_req_gamma).await }),
        tokio::spawn(async move { fourth_app.oneshot(outbound_http_req_delta).await }),
    );

    let received_stream_alpha = task_alpha
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Join error alpha: {e}")))?
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Oneshot error alpha: {e}")))?;
    let received_stream_beta = task_beta
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Join error beta: {e}")))?
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Oneshot error beta: {e}")))?;
    let received_stream_gamma = task_gamma
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Join error gamma: {e}")))?
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Oneshot error gamma: {e}")))?;
    let received_stream_delta = task_delta
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Join error delta: {e}")))?
        .map_err(|e| flm_common::Error::InvalidArgument(format!("Oneshot error delta: {e}")))?;

    let final_content_alpha = collect_streaming_content(received_stream_alpha).await?;
    let final_content_beta = collect_streaming_content(received_stream_beta).await?;
    let final_content_gamma = collect_streaming_content(received_stream_gamma).await?;
    let final_content_delta = collect_streaming_content(received_stream_delta).await?;

    Ok((
        final_content_alpha,
        final_content_beta,
        final_content_gamma,
        final_content_delta,
    ))
}

#[tokio::test]
async fn test_l140_concurrent_decode_batching_tokens_and_telemetry()
-> Result<(), Box<dyn std::error::Error>> {
    reset_max_batch_size();
    reset_decode_batch_size_histogram();

    let backend = build_test_backend();
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let mut state = AppState::new(backend_dyn, ServeConfig::default());
    if let Some(rt) = backend.runtime() {
        state = state.with_runtime(Arc::clone(rt));
    }
    let state = Arc::new(state);
    let app = build_router(Arc::clone(&state));

    // 1. Run 4 sequential streaming requests to establish baseline deterministic greedy tokens.
    let seq_1 = collect_streaming_content(
        app.clone()
            .oneshot(make_streaming_req("sess-seq-1", PROMPT_1))
            .await?,
    )
    .await?;
    let seq_2 = collect_streaming_content(
        app.clone()
            .oneshot(make_streaming_req("sess-seq-2", PROMPT_2))
            .await?,
    )
    .await?;
    let seq_3 = collect_streaming_content(
        app.clone()
            .oneshot(make_streaming_req("sess-seq-3", PROMPT_3))
            .await?,
    )
    .await?;
    let seq_4 = collect_streaming_content(
        app.clone()
            .oneshot(make_streaming_req("sess-seq-4", PROMPT_4))
            .await?,
    )
    .await?;

    assert!(!seq_1.is_empty(), "Sequential response 1 must not be empty");
    assert!(!seq_2.is_empty(), "Sequential response 2 must not be empty");
    assert!(!seq_3.is_empty(), "Sequential response 3 must not be empty");
    assert!(!seq_4.is_empty(), "Sequential response 4 must not be empty");

    // 2. Reset telemetry histogram before concurrent execution run.
    reset_decode_batch_size_histogram();

    // 3. Dispatch 4 concurrent streaming requests.
    let (con_1, con_2, con_3, con_4) = dispatch_four_concurrent(&app, "sess-con").await?;

    // 4. Verify four concurrent streaming requests produce the same greedy tokens as sequential ones.
    assert_eq!(
        con_1, seq_1,
        "Concurrent request 1 tokens must match sequential request 1 tokens"
    );
    assert_eq!(
        con_2, seq_2,
        "Concurrent request 2 tokens must match sequential request 2 tokens"
    );
    assert_eq!(
        con_3, seq_3,
        "Concurrent request 3 tokens must match sequential request 3 tokens"
    );
    assert_eq!(
        con_4, seq_4,
        "Concurrent request 4 tokens must match sequential request 4 tokens"
    );

    // 5. Verify the histogram / batch telemetry records batches larger than one (batch_size > 1).
    let snap = decode_batch_size_snapshot();
    assert!(
        snap.batches_total() > 0,
        "Batch telemetry must record at least one batch, got {snap:?}"
    );
    assert!(
        snap.batches_greater_than_one() > 0,
        "Batch telemetry must record batches larger than one (batch_size > 1), got {snap:?}"
    );

    // 6. Verify Prometheus metrics endpoint exposes flm_decode_batch_size histogram.
    let metrics_req = Request::builder()
        .method("GET")
        .uri(METRICS_URI)
        .body(Body::empty())
        .expect("metrics request");
    let metrics_resp = app.clone().oneshot(metrics_req).await?;
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_bytes = axum::body::to_bytes(metrics_resp.into_body(), MAX_BODY_READ_BYTES).await?;
    let metrics_str = std::str::from_utf8(&metrics_bytes)?;
    assert!(
        metrics_str.contains(METRIC_DECODE_BATCH_SIZE),
        "Prometheus scrape must export {METRIC_DECODE_BATCH_SIZE}:\n{metrics_str}"
    );
    assert!(
        metrics_str.contains("flm_decode_batch_size_bucket{le=\"1\"}"),
        "Prometheus scrape must export bucket 1:\n{metrics_str}"
    );
    assert!(
        metrics_str.contains("flm_decode_batch_size_count"),
        "Prometheus scrape must export count:\n{metrics_str}"
    );

    // 7. Verify Gate R: Cap the batch at one (max_batch_size = 1) -> the histogram assertion for batch sizes > 1 fails!
    set_max_batch_size(1);
    reset_decode_batch_size_histogram();

    let (gate_r_1, gate_r_2, gate_r_3, gate_r_4) =
        dispatch_four_concurrent(&app, "sess-gate-r").await?;

    assert_eq!(gate_r_1, seq_1);
    assert_eq!(gate_r_2, seq_2);
    assert_eq!(gate_r_3, seq_3);
    assert_eq!(gate_r_4, seq_4);

    let snap_r = decode_batch_size_snapshot();
    assert_eq!(
        snap_r.batches_greater_than_one(),
        0,
        "Under max_batch_size = 1, no batch with size > 1 must be recorded: {snap_r:?}"
    );

    // Verify Gate R assertion failure mechanically.
    let gate_r_failure = std::panic::catch_unwind(|| {
        assert!(
            snap_r.batches_greater_than_one() > 0,
            "Gate R failure trigger: batch_size > 1 asserted when max_batch_size = 1"
        );
    });
    assert!(
        gate_r_failure.is_err(),
        "Gate R verification: asserting batch_size > 1 MUST fail when max_batch_size = 1"
    );

    reset_max_batch_size();
    reset_decode_batch_size_histogram();
    Ok(())
}

// verification-level: V2
//! Comprehensive end-to-end integration tests for:
//! 1. Mid-stream inference stopping via `DELETE /v1/chat/completions/{id}`.
//! 2. Mid-stream inference resumption via `Last-Event-ID: {id}:{seq}` (zero re-prefill).
//! 3. Concurrent requests to the same model (serialization, isolation, active request accounting).
//! 4. Concurrent requests across different model tiers (e.g. edge0-tiny-135m vs edge0-moe-8b).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    api::chat_stream::{HEADER_COMPLETION_ID, HEADER_LAST_EVENT_ID, HEADER_STREAM_ID},
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    router::build_router,
    state::AppState,
};
use futures::StreamExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const TEST_MODEL_DEFAULT: &str = "flm-shared-default";
const TEST_MODEL_TINY: &str = "flm-tiny-135m";
const TEST_MODEL_MOE: &str = "flm-moe-8b";
const TEST_MAX_CONTEXT_LENGTH: usize = 8192;
const TEST_PER_TOKEN_DELAY_MS: u64 = 30;
const TEST_SHORT_DELAY_MS: u64 = 5;
const TEST_SETTLE_DELAY_MS: u64 = 60;
const TEST_TOKEN_COUNT_LONG: usize = 20;
const TEST_CONCURRENT_REQUESTS: usize = 4;
const HEADER_CONTENT_TYPE: &str = "content-type";
const MIME_APPLICATION_JSON: &str = "application/json";
const URI_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
const SSE_DONE_MARKER: &str = "data: [DONE]";

/// Configurable mock inference backend supporting model tier selection and token counters.
#[derive(Debug)]
struct TieredMockBackend {
    model_name: String,
    tokens: Vec<String>,
    per_token_delay: Duration,
    emitted_count: Arc<AtomicUsize>,
}

impl TieredMockBackend {
    fn new(
        model_name: &str,
        tokens: Vec<&str>,
        per_token_delay: Duration,
    ) -> (Self, Arc<AtomicUsize>) {
        let emitted_count = Arc::new(AtomicUsize::new(0));
        (
            Self {
                model_name: model_name.to_owned(),
                tokens: tokens.into_iter().map(str::to_owned).collect(),
                per_token_delay,
                emitted_count: Arc::clone(&emitted_count),
            },
            emitted_count,
        )
    }
}

impl InferenceBackend for TieredMockBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn adapter_name(&self) -> String {
        "default".to_owned()
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(TEST_MAX_CONTEXT_LENGTH)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1; text.split_whitespace().count().max(1)])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("output_tokens_{}", tokens.len()))
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let mut full_output = String::new();
        let limit = max_tokens
            .unwrap_or(self.tokens.len())
            .min(self.tokens.len());
        for (idx, piece) in self.tokens.iter().take(limit).enumerate() {
            if !self.per_token_delay.is_zero() {
                std::thread::sleep(self.per_token_delay);
            }
            self.emitted_count.fetch_add(1, Ordering::SeqCst);
            full_output.push_str(piece);
            let tid = u32::try_from(idx.saturating_add(1)).unwrap_or(1);
            let keep_going = callback(piece, tid)?;
            if !keep_going {
                break;
            }
        }
        Ok(full_output)
    }
}

fn build_test_app(backend: TieredMockBackend) -> (axum::Router, Arc<AppState>) {
    let state = Arc::new(AppState::new(Arc::new(backend), ServeConfig::default()));
    let router = build_router(Arc::clone(&state));
    (router, state)
}

#[tokio::test]
async fn test_stop_mid_stream_via_delete_endpoint() {
    let tokens: Vec<String> = (0..TEST_TOKEN_COUNT_LONG)
        .map(|i| format!("tok{i} "))
        .collect();
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let (backend, emitted_counter) = TieredMockBackend::new(
        TEST_MODEL_DEFAULT,
        token_refs,
        Duration::from_millis(TEST_PER_TOKEN_DELAY_MS),
    );
    let (app, state) = build_test_app(backend);

    // 1. Initiate streaming chat completion
    let req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
        .body(Body::from(
            json!({
                "model": TEST_MODEL_DEFAULT,
                "stream": true,
                "messages": [{ "role": "user", "content": "Generate a stream to stop." }]
            })
            .to_string(),
        ))
        .expect("build stream request");

    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("execute stream request");
    assert_eq!(resp.status(), StatusCode::OK);

    let completion_id = resp
        .headers()
        .get(HEADER_COMPLETION_ID)
        .expect("completion ID header")
        .to_str()
        .expect("valid utf8 completion ID")
        .to_owned();

    let mut body_stream = resp.into_body().into_data_stream();
    let first_chunk = body_stream
        .next()
        .await
        .expect("first chunk exists")
        .expect("valid chunk bytes");
    assert!(!first_chunk.is_empty(), "First SSE chunk must not be empty");

    // 2. Issue DELETE /v1/chat/completions/{id} to halt generation mid-stream
    let delete_uri = format!("{URI_CHAT_COMPLETIONS}/{completion_id}");
    let delete_req = Request::builder()
        .method("DELETE")
        .uri(&delete_uri)
        .body(Body::empty())
        .expect("build DELETE request");

    let delete_resp = app
        .clone()
        .oneshot(delete_req)
        .await
        .expect("execute DELETE request");
    assert_eq!(delete_resp.status(), StatusCode::OK);

    let delete_bytes = to_bytes(delete_resp.into_body(), usize::MAX)
        .await
        .expect("read DELETE response");
    let delete_json: Value = serde_json::from_slice(&delete_bytes).expect("parse DELETE JSON");
    assert_eq!(delete_json["id"].as_str(), Some(completion_id.as_str()));
    assert_eq!(delete_json["cancelled"].as_bool(), Some(true));

    // 3. Verify backend halts promptly without emitting all 20 tokens
    tokio::time::sleep(Duration::from_millis(TEST_SETTLE_DELAY_MS)).await;
    let count_after_delete = emitted_counter.load(Ordering::SeqCst);
    assert!(
        count_after_delete < TEST_TOKEN_COUNT_LONG,
        "Backend must stop before emitting all {TEST_TOKEN_COUNT_LONG} tokens (emitted={count_after_delete})"
    );
    assert_eq!(state.active_requests_count(), 0);
}

#[tokio::test]
async fn test_resume_mid_stream_via_last_event_id() {
    let tokens = vec!["PartA ", "PartB ", "PartC ", "PartD ", "PartE."];
    let (backend, _emitted) = TieredMockBackend::new(
        TEST_MODEL_DEFAULT,
        tokens,
        Duration::from_millis(TEST_SHORT_DELAY_MS),
    );
    let (app, _state) = build_test_app(backend);

    // 1. Initiate streaming chat completion
    let req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
        .body(Body::from(
            json!({
                "model": TEST_MODEL_DEFAULT,
                "stream": true,
                "messages": [{ "role": "user", "content": "Stream multi parts." }]
            })
            .to_string(),
        ))
        .expect("build request");

    let resp = app.clone().oneshot(req).await.expect("start stream");
    assert_eq!(resp.status(), StatusCode::OK);
    let completion_id = resp
        .headers()
        .get(HEADER_COMPLETION_ID)
        .expect("completion ID header")
        .to_str()
        .expect("valid utf8")
        .to_owned();

    // 2. Read first chunk and disconnect early
    let mut body_stream = resp.into_body().into_data_stream();
    let first_chunk = body_stream
        .next()
        .await
        .expect("first chunk")
        .expect("bytes");
    let first_text = String::from_utf8_lossy(&first_chunk);
    assert!(first_text.contains("data:"));
    drop(body_stream); // Client disconnects mid-stream

    // 3. Reconnect and resume with Last-Event-ID: {completion_id}:1
    let resume_event_id = format!("{completion_id}:1");
    let resume_req = Request::builder()
        .method("GET")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_LAST_EVENT_ID, &resume_event_id)
        .body(Body::empty())
        .expect("build GET resume request");

    let resume_resp = app
        .clone()
        .oneshot(resume_req)
        .await
        .expect("execute resume request");
    assert_eq!(resume_resp.status(), StatusCode::OK);
    assert_eq!(
        resume_resp
            .headers()
            .get(HEADER_STREAM_ID)
            .and_then(|v| v.to_str().ok()),
        Some(completion_id.as_str())
    );

    let resumed_bytes = to_bytes(resume_resp.into_body(), usize::MAX)
        .await
        .expect("read resumed body");
    let resumed_text = String::from_utf8_lossy(&resumed_bytes);

    // Verify resumption delivers remaining stream through [DONE]
    assert!(
        resumed_text.contains(SSE_DONE_MARKER),
        "Resumed stream must conclude with [DONE]: {resumed_text}"
    );
    assert!(
        !resumed_text.contains(&format!("id: {completion_id}:1\n")),
        "Resumed stream must not duplicate event #1: {resumed_text}"
    );
}

#[tokio::test]
async fn test_concurrent_requests_to_same_model_isolation() {
    let tokens = vec!["Hello ", "concurrent ", "world!"];
    let (backend, emitted_counter) = TieredMockBackend::new(
        TEST_MODEL_DEFAULT,
        tokens,
        Duration::from_millis(TEST_SHORT_DELAY_MS),
    );
    let (app, state) = build_test_app(backend);

    // Launch multiple requests simultaneously
    let mut handles = Vec::new();
    for i in 0..TEST_CONCURRENT_REQUESTS {
        let app_clone = app.clone();
        let prompt = format!("Concurrent prompt #{i}");
        handles.push(tokio::spawn(async move {
            let req = Request::builder()
                .method("POST")
                .uri(URI_CHAT_COMPLETIONS)
                .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
                .body(Body::from(
                    json!({
                        "model": TEST_MODEL_DEFAULT,
                        "stream": false,
                        "messages": [{ "role": "user", "content": prompt }]
                    })
                    .to_string(),
                ))
                .expect("build request");

            let resp = app_clone.oneshot(req).await.expect("execute request");
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = to_bytes(resp.into_body(), usize::MAX)
                .await
                .expect("read body");
            let json_body: Value = serde_json::from_slice(&bytes).expect("parse JSON");
            json_body
        }));
    }

    let mut results = Vec::new();
    for h in handles {
        let res = h.await.expect("join handle");
        results.push(res);
    }

    assert_eq!(results.len(), TEST_CONCURRENT_REQUESTS);
    for (idx, res) in results.iter().enumerate() {
        assert_eq!(
            res["model"].as_str(),
            Some(TEST_MODEL_DEFAULT),
            "Request #{idx} must return the correct model name"
        );
        let content = res["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        assert!(
            content.contains("Hello concurrent world!"),
            "Request #{idx} content must match expected output"
        );
    }

    // Telemetry check: active requests count must settle back to 0
    assert_eq!(
        state.active_requests_count(),
        0,
        "Active requests count must return to 0 after all concurrent requests finish"
    );
    assert_eq!(
        emitted_counter.load(Ordering::SeqCst),
        TEST_CONCURRENT_REQUESTS * 3,
        "Total emitted tokens must match across all concurrent requests"
    );
}

#[tokio::test]
async fn test_concurrent_requests_across_model_tiers() {
    let tokens = vec!["Tier ", "result."];
    let (backend, _emitted) = TieredMockBackend::new(
        TEST_MODEL_DEFAULT,
        tokens,
        Duration::from_millis(TEST_SHORT_DELAY_MS),
    );
    let (app, state) = build_test_app(backend);

    let tiers = vec![TEST_MODEL_TINY, TEST_MODEL_MOE, TEST_MODEL_DEFAULT];

    let mut handles = Vec::new();
    for tier in tiers {
        let app_clone = app.clone();
        handles.push(tokio::spawn(async move {
            let req = Request::builder()
                .method("POST")
                .uri(URI_CHAT_COMPLETIONS)
                .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
                .body(Body::from(
                    json!({
                        "model": tier,
                        "stream": false,
                        "messages": [{ "role": "user", "content": "Tier prompt." }]
                    })
                    .to_string(),
                ))
                .expect("build tier request");

            let resp = app_clone.oneshot(req).await.expect("execute tier request");
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = to_bytes(resp.into_body(), usize::MAX)
                .await
                .expect("read tier body");
            let json_val: Value = serde_json::from_slice(&bytes).expect("parse JSON");
            (tier.to_owned(), json_val)
        }));
    }

    for h in handles {
        let (expected_tier, res) = h.await.expect("join handle");
        assert_eq!(
            res["model"].as_str(),
            Some(expected_tier.as_str()),
            "Response model tier must match the requested tier"
        );
        let content = res["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string");
        assert!(content.contains("Tier result."));
    }

    assert_eq!(state.active_requests_count(), 0);
}

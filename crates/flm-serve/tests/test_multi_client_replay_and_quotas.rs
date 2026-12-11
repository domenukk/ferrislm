// verification-level: V6
//! Integration tests for `L104.C.1`: Multi-Client SSE Stream Resumption (`Last-Event-ID`),
//! `DELETE /v1/chat/completions/{id}` Cancellation, and Upfront Token Budget Reservation
//! with `x-ratelimit-*` / `x-flm-quota-*` / `retry-after-ms` Headers.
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
    http::{HeaderMap, Request, StatusCode},
};
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    api::chat_stream::{HEADER_COMPLETION_ID, HEADER_LAST_EVENT_ID, StreamReplayHub},
    auth_keys::{NamedApiKey, TokenQuotaPolicy},
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    quota::{
        HEADER_FLM_QUOTA_REMAINING_TOKENS, HEADER_FLM_QUOTA_USED_TOKENS,
        HEADER_RATELIMIT_LIMIT_REQUESTS, HEADER_RATELIMIT_LIMIT_TOKENS,
        HEADER_RATELIMIT_REMAINING_REQUESTS, HEADER_RATELIMIT_REMAINING_TOKENS,
        HEADER_RATELIMIT_RESET_REQUESTS, HEADER_RATELIMIT_RESET_TOKENS, HEADER_RETRY_AFTER_MS,
        TokenQuotaTracker, apply_quota_and_ratelimit_headers, compute_upfront_reserved_tokens,
    },
    router::build_router,
    state::AppState,
};
use futures::StreamExt;
use serde_json::{Value, json};
use tower::ServiceExt;

#[derive(Debug)]
struct ReplayAndQuotaTestBackend {
    chunks: Vec<String>,
    per_chunk_delay: Duration,
    emitted_counter: Arc<AtomicUsize>,
}

impl ReplayAndQuotaTestBackend {
    fn new(chunks: Vec<&str>, per_chunk_delay: Duration) -> (Self, Arc<AtomicUsize>) {
        let counter = Arc::new(AtomicUsize::new(0));
        (
            Self {
                chunks: chunks.into_iter().map(str::to_owned).collect(),
                per_chunk_delay,
                emitted_counter: Arc::clone(&counter),
            },
            counter,
        )
    }
}

impl InferenceBackend for ReplayAndQuotaTestBackend {
    fn model_name(&self) -> &'static str {
        "replay-quota-test-model"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1; text.split_whitespace().count().max(1)])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", tokens.len()))
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let mut full = String::new();
        for (idx, piece) in self.chunks.iter().enumerate() {
            if !self.per_chunk_delay.is_zero() {
                std::thread::sleep(self.per_chunk_delay);
            }
            self.emitted_counter.fetch_add(1, Ordering::SeqCst);
            full.push_str(piece);
            let tok_id = u32::try_from(idx + 1).unwrap_or(1);
            if !callback(piece, tok_id)? {
                break;
            }
        }
        Ok(full)
    }

    fn adapter_name(&self) -> String {
        "replay-quota-test-backend".to_owned()
    }
}

#[tokio::test]
async fn test_sse_stream_event_ids_last_event_id_resumption_and_delete_cancellation() {
    let (backend, _counter) = ReplayAndQuotaTestBackend::new(
        vec!["Alpha ", "Beta ", "Gamma ", "Delta ", "Epsilon."],
        Duration::from_millis(5),
    );
    let state = Arc::new(AppState::new(Arc::new(backend), ServeConfig::default()));
    let app = build_router(state);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "replay-quota-test-model",
                "stream": true,
                "messages": [{ "role": "user", "content": "Count five Greek letters." }]
            })
            .to_string(),
        ))
        .expect("build streaming POST request");

    let resp = app.clone().oneshot(req).await.expect("execute POST stream");
    assert_eq!(resp.status(), StatusCode::OK);

    let completion_id = resp
        .headers()
        .get(HEADER_COMPLETION_ID)
        .map(|v| v.to_str().expect("valid ASCII header"))
        .expect("response must include x-flm-completion-id header")
        .to_owned();
    assert!(
        completion_id.starts_with("chatcmpl-"),
        "unexpected completion_id format: {completion_id}"
    );

    let full_bytes = to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("collect initial SSE stream");
    let sse_text = String::from_utf8_lossy(&full_bytes);

    // Every SSE chunk must be stamped with `id: <completion_id>:<seq>`
    let first_id = format!("id: {completion_id}:1");
    let second_id = format!("id: {completion_id}:2");
    let third_id = format!("id: {completion_id}:3");
    assert!(
        sse_text.contains(&first_id),
        "initial SSE stream must contain `{first_id}`, got:\n{sse_text}"
    );
    assert!(
        sse_text.contains(&second_id),
        "initial SSE stream must contain `{second_id}`, got:\n{sse_text}"
    );
    assert!(
        sse_text.contains(&third_id),
        "initial SSE stream must contain `{third_id}`, got:\n{sse_text}"
    );

    // Simulate mobile client drop after event #2 and reconnect via `GET /v1/chat/completions`
    // with `Last-Event-ID: <completion_id>:2`
    let resume_cursor = format!("{completion_id}:2");
    let resume_req = Request::builder()
        .method("GET")
        .uri("/v1/chat/completions")
        .header(HEADER_LAST_EVENT_ID, &resume_cursor)
        .body(Body::empty())
        .expect("build GET resume request");

    let resume_resp = app
        .clone()
        .oneshot(resume_req)
        .await
        .expect("execute GET resume");
    assert_eq!(resume_resp.status(), StatusCode::OK);

    let resumed_bytes = to_bytes(resume_resp.into_body(), usize::MAX)
        .await
        .expect("collect resumed SSE stream");
    let resumed_text = String::from_utf8_lossy(&resumed_bytes);

    // Resumed stream must NOT re-emit seq 1 or seq 2, and MUST replay seq 3..=[DONE] without gaps
    assert!(
        !resumed_text.contains(&format!("id: {completion_id}:1\n")),
        "resumed stream must not duplicate event #1:\n{resumed_text}"
    );
    assert!(
        !resumed_text.contains(&format!("id: {completion_id}:2\n")),
        "resumed stream must not duplicate event #2:\n{resumed_text}"
    );
    assert!(
        resumed_text.contains(&third_id),
        "resumed stream must replay from event #3 onwards:\n{resumed_text}"
    );
    assert!(
        resumed_text.contains("Delta ") && resumed_text.contains("Epsilon."),
        "resumed stream must contain remaining tokens `Delta ` and `Epsilon.`:\n{resumed_text}"
    );
    assert!(
        resumed_text.contains("data: [DONE]"),
        "resumed stream must conclude with `data: [DONE]`:\n{resumed_text}"
    );

    // Also verify bare numeric `Last-Event-ID: 0` replays the full stream from event #1..=[DONE]
    let bare_resume_req = Request::builder()
        .method("GET")
        .uri("/v1/chat/completions")
        .header(HEADER_LAST_EVENT_ID, "0")
        .body(Body::empty())
        .expect("build bare Last-Event-ID: 0 GET resume request");
    let bare_resume_resp = app
        .clone()
        .oneshot(bare_resume_req)
        .await
        .expect("execute bare Last-Event-ID: 0 GET resume");
    assert_eq!(bare_resume_resp.status(), StatusCode::OK);
    assert_eq!(
        bare_resume_resp
            .headers()
            .get(flm_serve::api::chat_stream::HEADER_STREAM_ID)
            .and_then(|v| v.to_str().ok()),
        Some(completion_id.as_str()),
        "resumed response must include x-flm-stream-id matching completion_id"
    );
    let bare_resumed_bytes = to_bytes(bare_resume_resp.into_body(), usize::MAX)
        .await
        .expect("collect bare resumed SSE stream");
    let bare_resumed_text = String::from_utf8_lossy(&bare_resumed_bytes);
    assert!(
        bare_resumed_text.contains(&first_id) && bare_resumed_text.contains("data: [DONE]"),
        "bare Last-Event-ID: 0 must replay from event #1 through [DONE]:\n{bare_resumed_text}"
    );

    // Now test explicit cancellation via `DELETE /v1/chat/completions/{id}` on a slow stream
    let (slow_backend, slow_emitted) = ReplayAndQuotaTestBackend::new(
        vec![
            "tok1 ", "tok2 ", "tok3 ", "tok4 ", "tok5 ", "tok6 ", "tok7 ", "tok8 ", "tok9 ",
            "tok10",
        ],
        Duration::from_millis(60),
    );
    let slow_state = Arc::new(AppState::new(
        Arc::new(slow_backend),
        ServeConfig::default(),
    ));
    let slow_app = build_router(slow_state);

    let start_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "replay-quota-test-model",
                "stream": true,
                "messages": [{ "role": "user", "content": "Slow stream for cancellation." }]
            })
            .to_string(),
        ))
        .expect("build slow stream request");

    let slow_resp = slow_app
        .clone()
        .oneshot(start_req)
        .await
        .expect("start slow stream");
    let slow_id = slow_resp
        .headers()
        .get(HEADER_COMPLETION_ID)
        .expect("slow completion ID header")
        .to_str()
        .expect("slow completion ID utf8")
        .to_owned();

    let mut body_stream = slow_resp.into_body().into_data_stream();
    let first_chunk = body_stream
        .next()
        .await
        .expect("receive first SSE chunk")
        .expect("valid bytes");
    assert!(!first_chunk.is_empty());

    // Issue `DELETE /v1/chat/completions/{id}` while generation is in flight
    let del_req = Request::builder()
        .method("DELETE")
        .uri(format!("/v1/chat/completions/{slow_id}"))
        .body(Body::empty())
        .expect("build DELETE request");
    let del_resp = slow_app.oneshot(del_req).await.expect("execute DELETE");
    assert_eq!(del_resp.status(), StatusCode::OK);

    let del_bytes = to_bytes(del_resp.into_body(), usize::MAX)
        .await
        .expect("read DELETE body");
    let del_json: Value = serde_json::from_slice(&del_bytes).expect("parse DELETE JSON");
    assert_eq!(del_json["id"].as_str(), Some(slow_id.as_str()));
    assert_eq!(del_json["cancelled"].as_bool(), Some(true));

    // Wait briefly and verify backend halted early rather than emitting all 10 chunks
    tokio::time::sleep(Duration::from_millis(120)).await;
    let emitted_after_cancel = slow_emitted.load(Ordering::SeqCst);
    assert!(
        emitted_after_cancel < 10,
        "DELETE /v1/chat/completions/{{id}} must abort in-flight generation before all 10 tokens (emitted={emitted_after_cancel})"
    );
    assert!(StreamReplayHub::global().active_stream_count() < 1024);
}

#[tokio::test]
async fn test_upfront_token_budget_reservation_and_ratelimit_headers() {
    let (backend, _counter) =
        ReplayAndQuotaTestBackend::new(vec!["Short ", "reply."], Duration::ZERO);
    let mut config = ServeConfig::default();
    let client_key = NamedApiKey::new("tenant-alpha", "flm_sk_tenant_alpha_secret")
        .expect("valid NamedApiKey")
        .with_quota(TokenQuotaPolicy {
            rpm: Some(20),
            tpm: Some(500),
            daily_token_budget: Some(5_000),
            ..TokenQuotaPolicy::default()
        });
    config.named_api_keys = vec![client_key.clone()];
    let state = Arc::new(AppState::new(Arc::new(backend), config));
    let app = build_router(Arc::clone(&state));

    // 1. Verify upfront token reservation math (`prompt_tokens + min(max_tokens, 256)`)
    let upfront = compute_upfront_reserved_tokens(40, 1024);
    assert_eq!(upfront, 40 + 256);

    // 2. Reserve two in-flight budgets directly on `state.quota_tracker` to prove concurrent
    //    bursts cannot bypass `tpm_limit = 500` before completion
    let mut res1 = state
        .quota_tracker
        .reserve_budget(&client_key, 40, 256)
        .expect("first reservation (296 tokens) fits within 500 TPM");
    assert_eq!(res1.reserved_tokens(), 296);

    let second_attempt = state.quota_tracker.reserve_budget(&client_key, 40, 256);
    assert!(
        second_attempt.is_err(),
        "second concurrent reservation (296 + 296 = 592 > 500 TPM) must be rejected upfront"
    );

    // Reconcile res1 with actual usage (e.g. only 24 tokens actually generated)
    let reconciled_dto = res1.commit_actual(24);
    assert_eq!(
        reconciled_dto.tokens_last_minute, 24,
        "committing actual tokens must release the 296 in-flight reservation and record 24 actual tokens"
    );

    // 3. Send an authenticated HTTP request and assert `x-ratelimit-*` and `x-flm-quota-*` headers
    let ok_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {}", client_key.secret))
        .body(Body::from(
            json!({
                "model": "replay-quota-test-model",
                "stream": false,
                "max_tokens": 32,
                "messages": [{ "role": "user", "content": "Hello quota headers." }]
            })
            .to_string(),
        ))
        .expect("build authenticated request");

    let ok_resp = app
        .oneshot(ok_req)
        .await
        .expect("execute authenticated request");
    assert_eq!(ok_resp.status(), StatusCode::OK);

    let headers = ok_resp.headers();
    assert_eq!(
        headers
            .get(HEADER_RATELIMIT_LIMIT_REQUESTS)
            .map(|v| v.to_str().expect("valid ASCII header")),
        Some("20")
    );
    assert_eq!(
        headers
            .get(HEADER_RATELIMIT_LIMIT_TOKENS)
            .map(|v| v.to_str().expect("valid ASCII header")),
        Some("500")
    );
    assert!(headers.get(HEADER_RATELIMIT_REMAINING_REQUESTS).is_some());
    assert!(headers.get(HEADER_RATELIMIT_REMAINING_TOKENS).is_some());
    assert!(headers.get(HEADER_RATELIMIT_RESET_REQUESTS).is_some());
    assert!(headers.get(HEADER_RATELIMIT_RESET_TOKENS).is_some());
    assert!(headers.get(HEADER_FLM_QUOTA_USED_TOKENS).is_some());
    assert!(headers.get(HEADER_FLM_QUOTA_REMAINING_TOKENS).is_some());

    // 4. Verify `apply_quota_and_ratelimit_headers` on a 429 response populates `retry-after-ms`
    let mut err_headers = HeaderMap::new();
    let tracker = TokenQuotaTracker::new();
    let usage_dto = tracker.usage_for_key(&client_key);
    apply_quota_and_ratelimit_headers(&mut err_headers, &client_key, &usage_dto, Some(1));
    assert!(
        err_headers.get(HEADER_RETRY_AFTER_MS).is_some(),
        "429 headers must include `retry-after-ms`"
    );
}

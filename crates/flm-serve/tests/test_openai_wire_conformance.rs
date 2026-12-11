// verification-level: V6
//! `OpenAI` wire conformance tests for `L79.C.1` (`docs/design/serve.md` §16.2.1 & §16.3).
//!
//! Verifies:
//! 1. Unsupported `OpenAI` request parameters (`logit_bias`, `logprobs`, `top_logprobs`,
//!    `n > 1`, `service_tier`) are explicitly rejected with `400 Bad Request`
//!    (`unsupported_parameter` error body naming the rejected field) rather than dropped.
//! 2. Streaming chat completion requests with `stream_options: { "include_usage": true }`
//!    emit a final SSE chunk with `choices: []` and populated `usage: { prompt_tokens,
//!    completion_tokens, total_tokens }` immediately before `data: [DONE]`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{body::Body, http::Request};
use flm_serve::{
    AppState, ChatCompletionChunk, ErrorResponse, InferenceBackend, ServeConfig, UnsupportedField,
    build_router,
};
use flm_testkit::MockBackend;
use tower::ServiceExt;

const TEST_MODEL: &str = "mock-model";
const URI_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
const HEADER_CONTENT_TYPE: &str = "content-type";
const MIME_JSON: &str = "application/json";
const SSE_DATA_PREFIX: &str = "data: ";
const SSE_DONE_MARKER: &str = "[DONE]";
const MAX_RESPONSE_BODY_BYTES: usize = 65_536;

fn build_test_app() -> axum::Router {
    let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new(TEST_MODEL));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    build_router(state)
}

async fn post_chat_json(app: &axum::Router, json_body: &str) -> (http::StatusCode, Vec<u8>) {
    let req = Request::builder()
        .method("POST")
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(json_body.to_owned()))
        .expect("build POST /v1/chat/completions request");

    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("execute oneshot request");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), MAX_RESPONSE_BODY_BYTES)
        .await
        .expect("read response body")
        .to_vec();
    (status, bytes)
}

fn assert_unsupported_parameter_400(
    status: http::StatusCode,
    body_bytes: &[u8],
    expected_field: UnsupportedField,
) {
    let body_text = std::str::from_utf8(body_bytes).expect("valid UTF-8 body");
    assert_eq!(
        status,
        http::StatusCode::BAD_REQUEST,
        "Expected 400 Bad Request for unsupported field '{}', got {status}: {body_text}",
        expected_field.as_str()
    );

    let err_resp: ErrorResponse =
        serde_json::from_slice(body_bytes).expect("parse OpenAI ErrorResponse JSON");
    assert_eq!(
        err_resp.error.code.as_deref(),
        Some("unsupported_parameter"),
        "Error code must be 'unsupported_parameter' for field '{}': {body_text}",
        expected_field.as_str()
    );
    assert_eq!(
        err_resp.error.param.as_deref(),
        Some(expected_field.as_str()),
        "Error param must name rejected field '{}': {body_text}",
        expected_field.as_str()
    );
    assert!(
        err_resp.error.message.contains(expected_field.as_str()),
        "Error message must contain rejected field name '{}': {}",
        expected_field.as_str(),
        err_resp.error.message
    );
    assert_eq!(err_resp.error.r#type, "invalid_request_error");
}

#[tokio::test]
async fn test_unsupported_fields_are_declared_not_dropped() {
    let app = build_test_app();

    let cases: &[(&str, UnsupportedField)] = &[
        (
            r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"n":2}"#,
            UnsupportedField::N,
        ),
        (
            r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"n":0}"#,
            UnsupportedField::N,
        ),
        (
            r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"best_of":2}"#,
            UnsupportedField::BestOf,
        ),
        (
            r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"service_tier":"auto"}"#,
            UnsupportedField::ServiceTier,
        ),
        (
            r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"service_tier":"default"}"#,
            UnsupportedField::ServiceTier,
        ),
        (
            r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"stream":true,"service_tier":"scale"}"#,
            UnsupportedField::ServiceTier,
        ),
    ];

    for &(payload, expected_field) in cases {
        let (status, body_bytes) = post_chat_json(&app, payload).await;
        assert_unsupported_parameter_400(status, &body_bytes, expected_field);
    }

    // Valid L137.E.1 sampling extensions (logit_bias, logprobs, top_logprobs) succeed with 200 OK,
    // while out-of-range values return 400 Bad Request.
    for valid_ext in [
        r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"logit_bias":{"50256":-100.0}}"#,
        r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"logit_bias":{}}"#,
        r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"logprobs":true,"top_logprobs":5}"#,
        r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"logprobs":2}"#,
    ] {
        let (ext_status, ext_bytes) = post_chat_json(&app, valid_ext).await;
        let ext_text = std::str::from_utf8(&ext_bytes).expect("valid UTF-8 body");
        assert_eq!(
            ext_status,
            http::StatusCode::OK,
            "Valid L137.E.1 extension payload must succeed with 200 OK, got {ext_status}: {ext_text}"
        );
    }

    for invalid_ext in [
        r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"logit_bias":{"50256":-500.0}}"#,
        r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"logprobs":true,"top_logprobs":25}"#,
        r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"logprobs":false,"top_logprobs":5}"#,
    ] {
        let (bad_status, _bad_bytes) = post_chat_json(&app, invalid_ext).await;
        assert_eq!(bad_status, http::StatusCode::BAD_REQUEST);
    }

    // Verify benign defaults (n=1, logprobs=false, null fields) remain accepted (200 OK).
    let allowed_payload = r#"{"model":"mock-model","messages":[{"role":"user","content":"Hello"}],"n":1,"logprobs":false,"logit_bias":null,"top_logprobs":null,"service_tier":null}"#;
    let (ok_status, ok_bytes) = post_chat_json(&app, allowed_payload).await;
    let ok_text = std::str::from_utf8(&ok_bytes).expect("valid UTF-8 body");
    assert_eq!(
        ok_status,
        http::StatusCode::OK,
        "Benign defaults must succeed with 200 OK, got {ok_status}: {ok_text}"
    );
}

fn parse_sse_data_lines(raw_body: &str) -> Vec<String> {
    let mut payloads = Vec::new();
    for line in raw_body.lines() {
        let trimmed = line.trim();
        if let Some(data) = trimmed.strip_prefix(SSE_DATA_PREFIX) {
            payloads.push(data.trim().to_owned());
        }
    }
    payloads
}

#[tokio::test]
async fn test_sse_emits_usage_chunk_when_include_usage_requested() {
    let app = build_test_app();

    // 1. Streaming request with stream_options: { "include_usage": true }
    let include_usage_payload = r#"{"model":"mock-model","messages":[{"role":"user","content":"Count my tokens"}],"stream":true,"stream_options":{"include_usage":true}}"#;
    let (status, body_bytes) = post_chat_json(&app, include_usage_payload).await;
    assert_eq!(status, http::StatusCode::OK);

    let body_str = std::str::from_utf8(&body_bytes).expect("SSE body UTF-8");
    let data_lines = parse_sse_data_lines(body_str);
    assert!(
        data_lines.len() >= 4,
        "Expected initial chunk, content chunk(s), finish_reason chunk, usage chunk, and [DONE]; got: {data_lines:?}"
    );
    assert_eq!(
        data_lines.last().map(String::as_str),
        Some(SSE_DONE_MARKER),
        "Final SSE data frame must be [DONE]"
    );

    // The chunk immediately preceding `data: [DONE]` must have `choices: []` and populated `usage`.
    let usage_chunk_raw = &data_lines[data_lines.len() - 2];
    let usage_chunk: ChatCompletionChunk =
        serde_json::from_str(usage_chunk_raw).expect("deserialize final usage ChatCompletionChunk");
    assert_eq!(usage_chunk.object, "chat.completion.chunk");
    assert!(
        usage_chunk.choices.is_empty(),
        "Final usage SSE chunk must have empty choices array (choices: []), got {} choices: {usage_chunk_raw}",
        usage_chunk.choices.len()
    );
    let usage = usage_chunk
        .usage
        .expect("Final usage SSE chunk must contain populated usage object");
    assert!(
        usage.prompt_tokens > 0,
        "prompt_tokens must be > 0, got {}",
        usage.prompt_tokens
    );
    assert!(
        usage.completion_tokens > 0,
        "completion_tokens must be > 0, got {}",
        usage.completion_tokens
    );
    assert_eq!(
        usage.total_tokens,
        usage.prompt_tokens.saturating_add(usage.completion_tokens),
        "total_tokens must equal prompt_tokens + completion_tokens"
    );

    // All chunks prior to the final usage chunk must have non-empty choices and no usage object.
    for earlier_raw in &data_lines[..data_lines.len() - 2] {
        let chunk: ChatCompletionChunk =
            serde_json::from_str(earlier_raw).expect("deserialize earlier ChatCompletionChunk");
        assert!(
            !chunk.choices.is_empty(),
            "Earlier delta chunks must have non-empty choices: {earlier_raw}"
        );
        assert!(
            chunk.usage.is_none(),
            "Earlier delta chunks must not populate usage: {earlier_raw}"
        );
    }

    // 2. Streaming request with stream_options: { "include_usage": false } omits the usage chunk
    let no_usage_payload = r#"{"model":"mock-model","messages":[{"role":"user","content":"No usage chunk"}],"stream":true,"stream_options":{"include_usage":false}}"#;
    let (status_no_usage, bytes_no_usage) = post_chat_json(&app, no_usage_payload).await;
    assert_eq!(status_no_usage, http::StatusCode::OK);
    let str_no_usage = std::str::from_utf8(&bytes_no_usage).expect("SSE body UTF-8");
    let lines_no_usage = parse_sse_data_lines(str_no_usage);
    assert_eq!(
        lines_no_usage.last().map(String::as_str),
        Some(SSE_DONE_MARKER)
    );
    for raw in &lines_no_usage[..lines_no_usage.len() - 1] {
        let chunk: ChatCompletionChunk =
            serde_json::from_str(raw).expect("deserialize ChatCompletionChunk");
        assert!(
            !chunk.choices.is_empty(),
            "When include_usage is false, no empty-choices chunk should be emitted: {raw}"
        );
        assert!(
            chunk.usage.is_none(),
            "When include_usage is false, usage must be None: {raw}"
        );
    }
}

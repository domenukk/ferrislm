// verification-level: V5
//! `L149.B.2`: repeated and prefix-sharing requests through the real runtime-backed router.
//!
//! Uses the production router over a runtime-backed `flm-tiny` engine (`support/tiny_engine.rs`).
//! Before `L149.A.1`, the third identical `/v1/chat/completions` request panicked in CPU MLA
//! attention after Warm demotion, and every later request failed with
//! `runtime worker command channel closed`.
#![cfg(test)]
#![forbid(unsafe_code)]

mod real_engine;
mod tiny_engine;

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use serde_json::{Value, json};
use tiny_engine::{MODEL_NAME, build_real_engine_router};
use tower::ServiceExt;

const CHAT_COMPLETIONS_URI: &str = "/v1/chat/completions";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_BODY_BYTES: usize = 1 << 20;
/// Tokens generated per request; enough to cross decode steps without slowing the suite.
const MAX_TOKENS: u32 = 8;
/// Identical requests sent back to back; the defect fired on the third.
const IDENTICAL_REQUESTS: usize = 6;
const IDENTICAL_QUESTION: &str = "Say hello.";
const SHARED_SYSTEM_PROMPT: &str =
    "You are a terse assistant. Answer every question with one short sentence.";
const PREFIX_SHARING_QUESTIONS: [&str; 3] = ["Name a color.", "Name a fruit.", "Name a planet."];
/// Error text of a dead runtime worker.
const CLOSED_CHANNEL_MARKER: &str = "runtime worker command channel closed";

fn greedy_chat_body(system: Option<&str>, user: &str) -> Value {
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = system {
        messages.push(json!({"role": "system", "content": system}));
    }
    messages.push(json!({"role": "user", "content": user}));
    json!({
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "stream": false,
    })
}

/// Send one chat request and return the assistant text; anything but a clean `200` is an error.
async fn chat(router: &axum::Router, label: &str, body: &Value) -> Result<String, String> {
    let request = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .body(Body::from(body.to_string()))
        .map_err(|err| format!("{label}: build the request: {err}"))?;
    let response = router
        .clone()
        .oneshot(request)
        .await
        .map_err(|err| format!("{label}: {err}"))?;
    let status = response.status();
    let raw = to_bytes(response.into_body(), MAX_BODY_BYTES)
        .await
        .map_err(|err| format!("{label}: read the body: {err}"))?;
    let text = String::from_utf8_lossy(&raw);
    if text.contains(CLOSED_CHANNEL_MARKER) {
        return Err(format!("{label}: the runtime worker died: {text}"));
    }
    if status != StatusCode::OK {
        return Err(format!("{label}: {status}: {text}"));
    }
    let json: Value = serde_json::from_slice(&raw)
        .map_err(|err| format!("{label}: the response is not JSON ({err}): {text}"))?;
    if !json
        .pointer("/choices/0/finish_reason")
        .is_some_and(Value::is_string)
    {
        return Err(format!("{label}: missing finish_reason: {json}"));
    }
    json.pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("{label}: missing assistant content: {json}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn repeated_and_prefix_sharing_requests_survive_on_the_real_runtime() -> Result<(), String> {
    let spill = tempfile::tempdir().expect("create the spill directory");
    let router = build_real_engine_router(spill.path())?;

    let identical = greedy_chat_body(None, IDENTICAL_QUESTION);
    let first = chat(&router, "identical request 1", &identical).await?;
    for attempt in 2..=IDENTICAL_REQUESTS {
        let label = format!("identical request {attempt}");
        let text = chat(&router, &label, &identical).await?;
        assert_eq!(text, first, "{label}: greedy output must repeat exactly");
    }

    let mut shared_prefix_answers = Vec::with_capacity(PREFIX_SHARING_QUESTIONS.len());
    for question in PREFIX_SHARING_QUESTIONS {
        let label = format!("prefix-sharing request {question:?}");
        let body = greedy_chat_body(Some(SHARED_SYSTEM_PROMPT), question);
        shared_prefix_answers.push(chat(&router, &label, &body).await?);
    }

    let repeat_first_prefix =
        greedy_chat_body(Some(SHARED_SYSTEM_PROMPT), PREFIX_SHARING_QUESTIONS[0]);
    let again = chat(&router, "prefix-sharing repeat", &repeat_first_prefix).await?;
    assert_eq!(
        again, shared_prefix_answers[0],
        "a reused shared prefix must reproduce the cold answer"
    );

    let after = chat(
        &router,
        "identical request after prefix sharing",
        &identical,
    )
    .await?;
    assert_eq!(
        after, first,
        "the runtime stays consistent after prefix reuse"
    );
    Ok(())
}

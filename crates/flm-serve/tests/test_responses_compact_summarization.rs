// verification-level: V5
//! Integration and unit verification for `POST /v1/responses/compact` (`L128.C.1`).
//!
//! Verifies that `/v1/responses/compact` performs structured multi-turn context ledger and
//! backend-assisted summarization without 256-byte prefix truncation, preserving file paths,
//! identifiers, tool outputs, and late-turn facts from long multi-turn histories.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::{Bytes, to_bytes},
    extract::State,
    http::{HeaderMap, StatusCode},
};
use flm_serve::{
    AppState, ServeConfig,
    api::responses::{handle_openai_responses_compact, summarize_responses_context_ledger},
};
use flm_testkit::MockBackend;
use flm_tokenizer::{ChatMessage, ChatRole};
use serde_json::{Value, json};

#[test]
fn test_responses_compact_ledger_preserves_late_turns_paths_and_identifiers() {
    let filler = "background context padding ".repeat(20);
    let messages = vec![
        ChatMessage::new(
            ChatRole::System,
            format!("You are an autonomous systems agent. {filler}"),
        ),
        ChatMessage::new(
            ChatRole::User,
            format!(
                "Inspect crates/flm-serve/src/api/responses.rs and crates/flm-train/src/student/playground/distil.rs. {filler}"
            ),
        ),
        ChatMessage::new(
            ChatRole::Tool,
            "tool_result_id=call_9812 status=ok modified_symbol=summarize_responses_context_ledger",
        ),
        ChatMessage::new(
            ChatRole::Assistant,
            "Verified late turn milestone_token_omega_99 after 1200 bytes of conversation history.",
        ),
    ];

    let (ledger_text, ledger_meta) = summarize_responses_context_ledger(&messages);
    assert!(
        !ledger_text.ends_with("..."),
        "ledger summary must not be a raw 256-byte prefix truncation: {ledger_text}"
    );
    assert!(
        ledger_text.contains("crates/flm-serve/src/api/responses.rs"),
        "ledger summary must preserve file paths: {ledger_text}"
    );
    assert!(
        ledger_text.contains("crates/flm-train/src/student/playground/distil.rs"),
        "ledger summary must preserve second file path: {ledger_text}"
    );
    assert!(
        ledger_text.contains("milestone_token_omega_99"),
        "ledger summary must preserve late-turn identifier well past byte 256: {ledger_text}"
    );
    assert_eq!(ledger_meta["turn_count"], 4);
    assert_eq!(ledger_meta["roles"]["system"], 1);
    assert_eq!(ledger_meta["roles"]["user"], 1);
    assert_eq!(ledger_meta["roles"]["tool"], 1);
    assert_eq!(ledger_meta["roles"]["assistant"], 1);
}

#[tokio::test]
async fn test_responses_compact_endpoint_multi_turn_beyond_256_bytes() {
    let backend = Arc::new(MockBackend::new("mock-model"));
    let state = AppState::new(backend, ServeConfig::default());
    let long_prefix = "initial discussion segment ".repeat(16);
    let req_body = json!({
        "model": "mock-model",
        "input": [
            {
                "role": "system",
                "content": format!("System policy header. {long_prefix}")
            },
            {
                "role": "user",
                "content": format!("Please refactor crates/flm-serve/src/api/responses.rs and run test_suite_l128_c1. {long_prefix}")
            },
            {
                "role": "assistant",
                "content": "Completed refactor of handle_openai_responses_compact with final_verification_marker_7742."
            }
        ]
    });

    let response = handle_openai_responses_compact(
        State(Arc::new(state)),
        HeaderMap::new(),
        Bytes::from(req_body.to_string()),
    )
    .await
    .unwrap_or_else(|e| panic!("handle_openai_responses_compact failed: {e:?}"));

    assert_eq!(response.status(), StatusCode::OK);
    let body_bytes = to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap_or_else(|e| panic!("read response body failed: {e}"));
    let payload: Value =
        serde_json::from_slice(&body_bytes).unwrap_or_else(|e| panic!("invalid JSON body: {e}"));

    assert_eq!(payload["object"], "response.compaction");
    assert_eq!(payload["ledger"]["turn_count"], 3);
    let text = payload["output"][0]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    assert!(
        text.contains("crates/flm-serve/src/api/responses.rs"),
        "compacted response text must preserve file path from user turn: {text}"
    );
    assert!(
        text.contains("final_verification_marker_7742"),
        "compacted response text must preserve late-turn marker past 256 bytes: {text}"
    );
}

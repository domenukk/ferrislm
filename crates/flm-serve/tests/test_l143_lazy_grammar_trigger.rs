// verification-level: V5
//! Integration test suite for GBNF grammars, lazy triggers, and Gate R verification (`L143.C.1`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{str::FromStr, sync::Arc};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_serve::{AppState, InferenceBackend, ServeConfig, names, router::build_router};
use flm_testkit::mock_backend::MockBackend;
use serde_json::{Value, json};
use tower::ServiceExt;

const TEST_MODEL: &str = "flm-l143-grammar-model";
const MAX_BODY_READ_BYTES: usize = 1_048_576;

fn build_test_router(backend: Arc<dyn InferenceBackend>) -> Router {
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    build_router(state)
}

async fn post_json(router: &Router, path: &str, payload: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header(names::HEADER_CONTENT_TYPE, names::MIME_APPLICATION_JSON)
        .body(Body::from(payload.to_string()))
        .expect("request builder must succeed");
    let resp = router
        .clone()
        .oneshot(req)
        .await
        .expect("oneshot request must succeed");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), MAX_BODY_READ_BYTES)
        .await
        .expect("body collection must succeed");
    let text = String::from_utf8(bytes.to_vec()).expect("response must be valid UTF-8");
    (status, text)
}

#[tokio::test]
async fn test_l143_grammar_and_json_schema_mutually_exclusive() {
    let backend = Arc::new(MockBackend::new(TEST_MODEL));
    let router = build_test_router(backend);

    // 1. POST /completion with both grammar and json_schema -> 400
    let payload = json!({
        "prompt": "generate code",
        "grammar": "root ::= \"hello\"",
        "json_schema": {"type": "object"}
    });
    let (status, body) = post_json(&router, "/completion", payload).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert!(
        body.contains("grammar"),
        "expected error naming grammar: {body}"
    );

    // 2. POST /v1/completions with both grammar and json_schema -> 400
    let payload = json!({
        "model": TEST_MODEL,
        "prompt": "generate code",
        "grammar": "root ::= \"hello\"",
        "json_schema": {"type": "object"}
    });
    let (status, body) = post_json(&router, "/v1/completions", payload).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert!(
        body.contains("grammar"),
        "expected error naming grammar: {body}"
    );

    // 3. POST /v1/chat/completions with both grammar and json_schema -> 400
    let payload = json!({
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "grammar": "root ::= \"hello\"",
        "json_schema": {"type": "object"}
    });
    let (status, body) = post_json(&router, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert!(
        body.contains("grammar"),
        "expected error naming grammar: {body}"
    );

    // 4. POST /v1/chat/completions with both grammar and response_format json_object -> 400
    let payload = json!({
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "grammar": "root ::= \"hello\"",
        "response_format": {"type": "json_object"}
    });
    let (status, body) = post_json(&router, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert!(
        body.contains("grammar"),
        "expected error naming grammar: {body}"
    );

    // 5. POST /v1/chat/completions with both grammar and response_format json_schema -> 400
    let payload = json!({
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "grammar": "root ::= \"hello\"",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "result",
                "schema": {"type": "object"}
            }
        }
    });
    let (status, body) = post_json(&router, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert!(
        body.contains("grammar"),
        "expected error naming grammar: {body}"
    );
}

#[tokio::test]
async fn test_l143_invalid_gbnf_grammar_returns_400() {
    let backend = Arc::new(MockBackend::new(TEST_MODEL));
    let router = build_test_router(backend);

    // Malformed GBNF on /completion -> 400
    let payload = json!({
        "prompt": "test",
        "grammar": "root ::= \"a\"{,}"
    });
    let (status, body) = post_json(&router, "/completion", payload).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");

    // Malformed GBNF on /v1/completions -> 400
    let payload = json!({
        "model": TEST_MODEL,
        "prompt": "test",
        "grammar": "root ::= ((("
    });
    let (status, body) = post_json(&router, "/v1/completions", payload).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");

    // Malformed GBNF on /v1/chat/completions -> 400
    let payload = json!({
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "test"}],
        "grammar": "root ::= \"missing closing quote"
    });
    let (status, body) = post_json(&router, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
}

#[tokio::test]
async fn test_l143_endpoints_accept_grammar_triggers_and_preserved_tokens() {
    let backend = Arc::new(MockBackend::with_responses(
        TEST_MODEL,
        vec!["{\"count\": 42}".to_owned()],
    ));
    let router = build_test_router(backend);

    // 1. /completion accepts grammar, triggers, preserved_tokens
    let payload = json!({
        "prompt": "test",
        "grammar": "root ::= [0-9]+",
        "grammar_triggers": [
            {"type": "word", "value": "ACTION: "},
            {"type": "pattern", "value": r"^CALL:\s*"},
            {"type": "token", "value": "100", "token": 100}
        ],
        "preserved_tokens": ["<|special|>", "<think>"]
    });
    let (status, body) = post_json(&router, "/completion", payload).await;
    assert_eq!(status, StatusCode::OK, "completion response failed: {body}");

    // 2. /v1/completions accepts grammar, triggers, preserved_tokens
    let payload = json!({
        "model": TEST_MODEL,
        "prompt": "test",
        "grammar": "root ::= [0-9]+",
        "grammar_triggers": [
            {"type": "word", "value": "RESULT: "}
        ],
        "preserved_tokens": ["<call>"]
    });
    let (status, body) = post_json(&router, "/v1/completions", payload).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "v1/completions response failed: {body}"
    );

    // 3. /v1/chat/completions accepts grammar, triggers, preserved_tokens
    let payload = json!({
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "test"}],
        "grammar": "root ::= [0-9]+",
        "grammar_triggers": [
            {"type": "word", "value": "```json\n"}
        ],
        "preserved_tokens": ["</think>"]
    });
    let (status, body) = post_json(&router, "/v1/chat/completions", payload).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "chat completion response failed: {body}"
    );
}

#[test]
fn test_l143_lazy_grammar_trigger_execution_and_gate_r() {
    // 1. Setup grammar that strictly requires JSON-like braces: root ::= "{" [^}]* "}"
    let grammar_text = "root ::= \"{\" [^}]* \"}\"";
    let grammar = flm_engine::grammar::GbnfGrammar::from_str(grammar_text).expect("GBNF parsing");
    let automaton = flm_engine::grammar::GbnfAutomaton::new(grammar, "root").expect("automaton");

    // Vocabulary tokens
    let tokens = vec![
        "<unk>".to_owned(),
        "I".to_owned(),
        " will".to_owned(),
        " think".to_owned(),
        ":\n".to_owned(),
        "```json\n".to_owned(),
        "{\"result\": 42}".to_owned(),
        "<|special_preserved|>".to_owned(),
    ];
    let vocab = Arc::new(flm_engine::VocabTokens::from_strings(tokens, 0));

    // Configure lazy trigger: word "```json\n"
    let trigger_spec = flm_engine::grammar::LazyTriggerSpec::Word("```json\n".to_owned());
    let preserved_tokens = vec!["<|special_preserved|>".to_owned()];
    let constraint =
        flm_engine::SchemaConstraint::with_gbnf_automaton(automaton, Arc::clone(&vocab))
            .with_lazy_triggers(&[trigger_spec], &preserved_tokens)
            .expect("lazy triggers setup");

    // Gate starts inactive (waiting for trigger)
    assert!(
        !constraint.is_grammar_active(),
        "Grammar must be inactive before trigger"
    );

    // Free text tokens before trigger: "I will think:\n"
    // Token 1: "I" (does not start with '{', would fail if grammar active!)
    assert!(
        constraint.is_token_allowed(1),
        "Pre-trigger token must be allowed"
    );
    constraint.feed_text("I").expect("pre-trigger feed");
    assert!(!constraint.is_grammar_active());

    // Token 2: " will"
    assert!(constraint.is_token_allowed(2));
    constraint.feed_text(" will").expect("pre-trigger feed");
    assert!(!constraint.is_grammar_active());

    // Token 3: " think"
    assert!(constraint.is_token_allowed(3));
    constraint.feed_text(" think").expect("pre-trigger feed");
    assert!(!constraint.is_grammar_active());

    // Token 4: ":\n"
    assert!(constraint.is_token_allowed(4));
    constraint.feed_text(":\n").expect("pre-trigger feed");
    assert!(!constraint.is_grammar_active());

    // Feed trigger word: "```json\n" (Token 5)
    assert!(constraint.is_token_allowed(5));
    constraint.feed_text("```json\n").expect("trigger feed");

    // Once trigger word is fed, grammar MUST be active!
    assert!(
        constraint.is_grammar_active(),
        "Grammar must be active after trigger matches"
    );

    // Now tokens MUST conform to `root ::= "{" [^}]* "}"`!
    // Token 1 ("I") does NOT start with '{' -> MUST be rejected!
    assert!(
        !constraint.is_token_allowed(1),
        "Post-trigger token 'I' must violate grammar starting with '{{'"
    );

    // Token 6 ("{\"result\": 42}") starts with '{' and conforms -> MUST be allowed!
    assert!(
        constraint.is_token_allowed(6),
        "Post-trigger token matching grammar must be allowed"
    );
    constraint
        .feed_text("{\"result\": 42}")
        .expect("conforming post-trigger feed");

    // Preserved tokens are allowed without splitting
    assert!(
        constraint.is_token_allowed(7),
        "Preserved tokens must not be rejected/split"
    );

    // =========================================================================
    // Gate R: Activating the lazy grammar at position 0 causes the pre-trigger
    // assertion to FAIL!
    // =========================================================================
    let grammar_r = flm_engine::grammar::GbnfGrammar::from_str(grammar_text).expect("GBNF parsing");
    let automaton_r =
        flm_engine::grammar::GbnfAutomaton::new(grammar_r, "root").expect("automaton");
    let constraint_r =
        flm_engine::SchemaConstraint::with_gbnf_automaton(automaton_r, Arc::clone(&vocab));

    // Without lazy trigger delay, grammar is active at position 0!
    assert!(
        constraint_r.is_grammar_active(),
        "Active at position 0 for Gate R verification"
    );

    // Pre-trigger token 1 ("I"): does NOT start with '{' -> fails pre-trigger assertion!
    let allowed_at_pos_0 = constraint_r.is_token_allowed(1);
    assert!(
        !allowed_at_pos_0,
        "Gate R passed: activating grammar at position 0 fails pre-trigger text!"
    );

    let feed_res_at_pos_0 = constraint_r.feed_text("I");
    assert!(
        feed_res_at_pos_0.is_err(),
        "Gate R passed: feeding pre-trigger text at position 0 violates grammar!"
    );
}

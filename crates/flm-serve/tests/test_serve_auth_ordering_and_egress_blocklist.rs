// verification-level: V5
//! Security verification tests for `L85.B.6` (`SEC-03`, `SEC-04`, `SEC-05`, and egress `blocked_domains`).
//!
//! Verifies:
//! 1. `SEC-03`: `auth_middleware` executes strictly before `tenant_quota_middleware` and
//!    `ratelimit_and_admission_middleware`, so unauthenticated HTTP/WS requests never acquire
//!    admission queue slots or insert rate-limiter buckets.
//! 2. `SEC-04`: `flm_serve::auth::constant_time_eq` compares 32-byte `sha2::Sha256` digests of
//!    candidate bearer token and configured secret key without leaking secret length.
//! 3. `SEC-05`: WebSocket (`api::ws::turn`) and non-streaming (`api::chat_non_stream`) assistant
//!    responses route through `StreamingToolParser` / `<think>` stripping whenever
//!    `enable_thinking` is `false`.
//! 4. Egress `blocked_domains`: `FlmConfig.network.blocked_domains` is enforced inside
//!    `HostAllowlist` and wired into both `WebFetchTool` and `HttpRequestTool`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::Ordering};

use axum::{
    body::Body,
    http::{Request, StatusCode, header::AUTHORIZATION},
};
use flm_agent::{
    StreamEvent, Tool, ToolError,
    tools::http::{HostAllowlist, HttpRequestTool, WebFetchTool},
};
use flm_common::GenerationConfig;
use flm_config::NetworkConfig;
use flm_serve::{
    Server,
    api::{
        chat_non_stream::sanitize_non_stream_assistant_output,
        ws::turn::{filter_ws_events_for_thinking, parse_ws_assistant_turn},
    },
    auth::constant_time_eq,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    config::ServeConfig,
};
use flm_tokenizer::chat_template::ThinkingOption;
use tower::ServiceExt as _;

const TEST_API_KEY: &str = "flm_sk_sec03_valid_secret_token_987654321";

#[derive(Debug)]
struct ThinkingMockBackend;

impl InferenceBackend for ThinkingMockBackend {
    fn model_name(&self) -> &'static str {
        "mock-sec05-model"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        None
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, text: &str, _add_special_tokens: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1; text.split_whitespace().count().max(1)])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}_tokens", tokens.len()))
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _cfg: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        on_token: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let chunks = [
            "<think>",
            "private chain of thought that must not leak when enable_thinking=false",
            "</think>",
            "Clean assistant answer.",
        ];
        let mut out = String::new();
        for (idx, piece) in chunks.iter().enumerate() {
            out.push_str(piece);
            let tok_id = u32::try_from(idx + 1).unwrap_or(1);
            if !on_token(piece, tok_id)? {
                break;
            }
        }
        Ok(out)
    }

    fn adapter_name(&self) -> String {
        "mock-sec05".to_owned()
    }
}

#[tokio::test]
async fn test_sec03_auth_middleware_executes_before_admission_and_ratelimit_buckets() {
    let cfg = ServeConfig {
        api_key: Some(TEST_API_KEY.to_owned()),
        rate_limit_rpm: Some(1),
        rate_limit_burst: Some(1),
        ..ServeConfig::default()
    };

    let state = Arc::new(flm_serve::state::AppState::new(
        Arc::new(ThinkingMockBackend),
        cfg,
    ));
    let controller = Arc::new(flm_serve::auth::TenantQuotaController::from_state(&state));
    let router = flm_serve::auth::attach_tenant_quota_layer(
        flm_serve::router::build_router(Arc::clone(&state)),
        Arc::clone(&state),
        Arc::clone(&controller),
    );

    // Flood 25 unauthenticated requests (missing token + invalid tokens + spoofed IPs).
    // Because `auth_middleware` executes before `tenant_quota_middleware` and
    // `ratelimit_and_admission_middleware`, NONE of these requests may allocate a
    // rate-limiter bucket or acquire an admission / tenant slot.
    for i in 0..25 {
        let mut req_builder = Request::builder()
            .method("GET")
            .uri("/v1/models")
            .header("x-forwarded-for", format!("203.0.113.{}", (i % 200) + 1));
        if i % 2 == 1 {
            req_builder =
                req_builder.header(AUTHORIZATION, format!("Bearer flm_sk_invalid_attempt_{i}"));
        }
        let req = req_builder.body(Body::empty()).expect("build request");
        let resp = router.clone().oneshot(req).await.expect("oneshot response");
        assert_eq!(
            resp.status(),
            StatusCode::UNAUTHORIZED,
            "Unauthenticated request {i} must be rejected with 401 Unauthorized"
        );
    }

    let limiter = state
        .rate_limiter
        .as_ref()
        .expect("rate limiter configured");
    assert_eq!(
        limiter.total_tracked_buckets(),
        0,
        "SEC-03 violation: unauthenticated requests inserted rate-limiter buckets before auth!"
    );
    assert_eq!(
        state.active_requests.load(Ordering::SeqCst),
        0,
        "SEC-03 violation: unauthenticated requests acquired server admission slots!"
    );
    let scope = controller
        .scope_for_key(TEST_API_KEY)
        .expect("configured key scope");
    assert_eq!(scope.stats().active_sessions, 0);
    assert_eq!(scope.stats().queued_sessions, 0);
    assert_eq!(scope.stats().total_requests, 0);

    // Now send 1 valid authenticated request: it must pass auth and allocate exactly 1 bucket.
    let valid_req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header(AUTHORIZATION, format!("Bearer {TEST_API_KEY}"))
        .body(Body::empty())
        .expect("build valid request");
    let valid_resp = router.oneshot(valid_req).await.expect("valid oneshot");
    assert_eq!(valid_resp.status(), StatusCode::OK);
    assert_eq!(
        limiter.total_tracked_buckets(),
        1,
        "Authenticated request should insert its rate-limiter bucket after passing auth"
    );
}

#[test]
fn test_sec04_constant_time_eq_sha256_digest_comparison() {
    assert!(constant_time_eq(
        TEST_API_KEY.as_bytes(),
        TEST_API_KEY.as_bytes()
    ));
    assert!(constant_time_eq(b"", b""));
    assert!(!constant_time_eq(TEST_API_KEY.as_bytes(), b""));
    assert!(!constant_time_eq(TEST_API_KEY.as_bytes(), b"flm_sk_short"));
    assert!(!constant_time_eq(
        TEST_API_KEY.as_bytes(),
        b"flm_sk_sec03_valid_secret_token_987654321_extra_suffix"
    ));
    assert!(!constant_time_eq(
        TEST_API_KEY.as_bytes(),
        b"flm_sk_sec03_valid_secret_token_987654320"
    ));
}

#[tokio::test]
async fn test_sec05_ws_and_non_stream_strip_thinking_when_disabled() {
    let raw = "<think>secret reasoning step 1</think>Visible user response";

    // 1. WebSocket assistant turn parser strips StreamEvent::Reasoning when ThinkingOption::Off
    let (events_off, clean_off) = parse_ws_assistant_turn(raw, ThinkingOption::Off);
    assert_eq!(clean_off, "Visible user response");
    assert!(
        !events_off
            .iter()
            .any(|ev| matches!(ev, StreamEvent::Reasoning(_))),
        "SEC-05: WebSocket events must not include StreamEvent::Reasoning when enable_thinking=false"
    );

    let (events_on, clean_on) = parse_ws_assistant_turn(raw, ThinkingOption::On);
    assert_eq!(clean_on, "Visible user response");
    assert!(
        events_on
            .iter()
            .any(|ev| matches!(ev, StreamEvent::Reasoning(_))),
        "WebSocket events must preserve StreamEvent::Reasoning when enable_thinking=true"
    );

    let filtered = filter_ws_events_for_thinking(
        vec![
            StreamEvent::Reasoning("internal".to_owned()),
            StreamEvent::Content("public".to_owned()),
        ],
        ThinkingOption::Off,
    );
    assert_eq!(filtered, vec![StreamEvent::Content("public".to_owned())]);

    // 2. Non-streaming assistant sanitizer strips both <think> tags and reasoning_content when Off
    let (reasoning_off, text_off) = sanitize_non_stream_assistant_output(raw, ThinkingOption::Off);
    assert!(
        reasoning_off.is_none(),
        "SEC-05: non-streaming reasoning_content must be None when enable_thinking=false"
    );
    assert_eq!(text_off, "Visible user response");

    // 3. End-to-end non-streaming /v1/chat/completions HTTP POST with enable_thinking: false
    let cfg = ServeConfig {
        api_key: Some(TEST_API_KEY.to_owned()),
        ..ServeConfig::default()
    };
    let server =
        Server::bind("127.0.0.1:0", Arc::new(ThinkingMockBackend), cfg).expect("bind Server");
    let router = server.router();

    let body_json = serde_json::json!({
        "model": "mock-sec05-model",
        "stream": false,
        "enable_thinking": false,
        "messages": [
            { "role": "user", "content": "Hello" }
        ]
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(AUTHORIZATION, format!("Bearer {TEST_API_KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(body_json.to_string()))
        .expect("build chat request");
    let resp = router.oneshot(req).await.expect("chat completion response");
    assert_eq!(resp.status(), StatusCode::OK);
    let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("read response body");
    let payload: serde_json::Value =
        serde_json::from_slice(&body_bytes).expect("parse JSON response");
    let msg = &payload["choices"][0]["message"];
    assert_eq!(msg["content"], "Clean assistant answer.");
    assert!(
        msg.get("reasoning_content").is_none() || msg["reasoning_content"].is_null(),
        "SEC-05: non-streaming JSON response must not expose reasoning_content when enable_thinking=false: {msg}"
    );
}

#[tokio::test]
async fn test_egress_blocked_domains_enforced_in_host_allowlist_and_http_tools() {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => {
            tracing::debug!("Installed rustls default ring crypto provider");
        }
        Err(err) => {
            tracing::trace!(error = ?err, "Rustls crypto provider already set");
        }
    }
    let net_cfg = NetworkConfig {
        allow_lan_access: false,
        allowed_domains: vec!["example.com".to_owned(), "trusted.org".to_owned()],
        blocked_domains: vec![
            "blocked.example.com".to_owned(),
            "exfil.trusted.org".to_owned(),
        ],
    };

    let allowlist = HostAllowlist::from_network_config(&net_cfg);
    assert!(allowlist.is_allowed("api.example.com"));
    assert!(allowlist.is_allowed("trusted.org"));
    assert!(
        !allowlist.is_allowed("blocked.example.com"),
        "Exact match in blocked_domains must be denied even under allowed parent domain"
    );
    assert!(
        !allowlist.is_allowed("deep.sub.blocked.example.com"),
        "Subdomain of blocked_domains entry must be denied"
    );
    assert!(!allowlist.is_allowed("exfil.trusted.org"));
    assert!(!allowlist.is_allowed("unlisted.net"));

    // Wire into WebFetchTool
    let web_fetch = WebFetchTool::new().with_network_config(&net_cfg);
    let wget_err = web_fetch
        .execute(&serde_json::json!({
            "url": "https://blocked.example.com/sensitive.txt"
        }))
        .await
        .expect_err("WebFetchTool must block domain in blocked_domains");
    assert!(matches!(wget_err, ToolError::PermissionDenied { .. }));

    // Wire into HttpRequestTool
    let http_req = HttpRequestTool::new()
        .with_network_config(&net_cfg)
        .with_transport(Arc::new(|_args, _url| {
            let resp = serde_json::json!({
                "status_code": 200,
                "headers": {},
                "response_format": "raw_text",
                "text_body": "{\"status\":\"healthy\"}",
            });
            Box::pin(async move { Ok(resp) })
        }));
    let req_err = http_req
        .execute(&serde_json::json!({
            "method": "GET",
            "url": "https://sub.exfil.trusted.org/v1/leak"
        }))
        .await
        .expect_err("HttpRequestTool must block subdomain of blocked_domains");
    assert!(matches!(req_err, ToolError::PermissionDenied { .. }));

    let allowed_res = http_req
        .execute(&serde_json::json!({
            "method": "GET",
            "url": "https://api.example.com/v1/ok"
        }))
        .await
        .expect("HttpRequestTool must permit non-blocked allowed_domains entry");
    assert_eq!(allowed_res["status_code"], 200);
}

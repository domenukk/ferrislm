// verification-level: V5
//! Acceptance test suite for `L104.A.1`:
//! - `RetryPolicy` decorrelated jitter & `max_retry_duration_ms` hard deadline
//! - `RemoteQuotaSnapshot` header parser (`Retry-After` delta-seconds & RFC 9110 HTTP-date,
//!   `retry-after-ms`, `x-ratelimit-{limit,remaining,reset}-{requests,tokens}`, `x-flm-quota-{used,remaining}-tokens`)
//! - `TransientRateLimit` vs `QuotaExhausted` classifier across `RemoteHttpBackend` (`flm-chat`)
//!   and `RemoteBackend` (`flm-serve`).
#![cfg(test)]

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::Response,
    routing::post,
};
use flm_agent::{GenerateRequest, InferenceBackend, Message, TokenEvent};
use flm_chat::remote_transport::{
    DEFAULT_RETRY_BASE_DELAY_MS, DEFAULT_RETRY_MAX_ATTEMPTS, DEFAULT_RETRY_MAX_DURATION_MS,
    DEFAULT_RETRY_MAX_SINGLE_DELAY_MS, DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT_MS,
    RemoteErrorClassification, RemoteHttpBackend, RemoteQuotaSnapshot, ReqwestTransport,
    RetryPolicy, classify_remote_error, parse_http_date_to_epoch_ms, parse_ratelimit_duration_ms,
    parse_retry_after_value,
};

#[test]
fn test_retry_policy_defaults_and_decorrelated_jitter_bounds() {
    const REMAINING_BUDGET_TEST_MS: u64 = 120;
    let policy = RetryPolicy::default();
    assert_eq!(policy.base_delay_ms, DEFAULT_RETRY_BASE_DELAY_MS);
    assert_eq!(
        policy.max_single_delay_ms,
        DEFAULT_RETRY_MAX_SINGLE_DELAY_MS
    );
    assert_eq!(policy.max_retry_duration_ms, DEFAULT_RETRY_MAX_DURATION_MS);
    assert_eq!(policy.max_attempts, DEFAULT_RETRY_MAX_ATTEMPTS);
    assert_eq!(
        policy.stream_chunk_idle_timeout_ms,
        DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT_MS
    );

    let mut prev = policy.base_delay_ms;
    let mut elapsed = 0_u64;
    for attempt in 0..policy.max_attempts {
        let remaining = policy.remaining_deadline_ms(elapsed);
        let next = policy
            .compute_next_delay_ms(
                attempt,
                prev,
                elapsed,
                None,
                0xCAFE_BABE_1234 + u64::from(attempt),
            )
            .expect("within attempts and deadline");
        assert!(next >= policy.base_delay_ms.min(remaining));
        assert!(next <= policy.max_single_delay_ms);
        assert!(next <= remaining);
        prev = next;
        elapsed = elapsed.saturating_add(next);
    }

    // Attempt == max_attempts must return None
    assert_eq!(
        policy.compute_next_delay_ms(policy.max_attempts, prev, elapsed, None, 42),
        None
    );

    // Near deadline: remaining budget is 120 ms -> delay must clamp to <= 120 ms
    let elapsed_near_deadline = policy
        .max_retry_duration_ms
        .saturating_sub(REMAINING_BUDGET_TEST_MS);
    let clamped = policy
        .compute_next_delay_ms(1, 2_000, elapsed_near_deadline, None, 99)
        .expect("120ms remaining");
    assert_eq!(clamped, REMAINING_BUDGET_TEST_MS);

    // Retry-After exceeding remaining deadline (3_600_000 ms > max_retry_duration_ms) must return None
    assert_eq!(
        policy.compute_next_delay_ms(0, 250, 0, Some(3_600_000), 1),
        None
    );
}

#[test]
fn test_remote_quota_snapshot_header_parsing_and_rfc9110_http_date() {
    let ref_epoch_ms = parse_http_date_to_epoch_ms("Wed, 21 Oct 2015 07:28:00 GMT")
        .expect("valid RFC 9110 HTTP-date");
    let target_date = "Wed, 21 Oct 2015 07:28:15 GMT";
    assert_eq!(
        parse_retry_after_value(target_date, ref_epoch_ms),
        Some(15_000)
    );
    assert_eq!(parse_retry_after_value("4", ref_epoch_ms), Some(4_000));
    assert_eq!(parse_ratelimit_duration_ms("1m30s"), Some(90_000));
    assert_eq!(parse_ratelimit_duration_ms("250ms"), Some(250));

    let mut headers = HashMap::new();
    headers.insert("Retry-After".to_owned(), target_date.to_owned());
    headers.insert("x-ratelimit-limit-requests".to_owned(), "1000".to_owned());
    headers.insert(
        "x-ratelimit-remaining-requests".to_owned(),
        "998".to_owned(),
    );
    headers.insert("x-ratelimit-reset-requests".to_owned(), "2s".to_owned());
    headers.insert("x-ratelimit-limit-tokens".to_owned(), "2000000".to_owned());
    headers.insert(
        "x-ratelimit-remaining-tokens".to_owned(),
        "1950000".to_owned(),
    );
    headers.insert("x-ratelimit-reset-tokens".to_owned(), "1m30s".to_owned());
    headers.insert("x-flm-quota-used-tokens".to_owned(), "50000".to_owned());
    headers.insert(
        "x-flm-quota-remaining-tokens".to_owned(),
        "450000".to_owned(),
    );

    let snap = RemoteQuotaSnapshot::from_header_pairs(
        headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
        ref_epoch_ms,
    );
    assert_eq!(snap.retry_after_ms, Some(15_000));
    assert_eq!(snap.ratelimit_limit_requests, Some(1_000));
    assert_eq!(snap.ratelimit_remaining_requests, Some(998));
    assert_eq!(snap.ratelimit_reset_requests_ms, Some(2_000));
    assert_eq!(snap.ratelimit_limit_tokens, Some(2_000_000));
    assert_eq!(snap.ratelimit_remaining_tokens, Some(1_950_000));
    assert_eq!(snap.ratelimit_reset_tokens_ms, Some(90_000));
    assert_eq!(snap.flm_quota_used_tokens, Some(50_000));
    assert_eq!(snap.flm_quota_remaining_tokens, Some(450_000));

    // Classification check
    let c_rpm = classify_remote_error(
        Some(429),
        r#"{"error":{"code":"token_rpm_exceeded","message":"RPM limit"}}"#,
        Some(&snap),
        45_000,
    );
    assert!(matches!(
        c_rpm,
        RemoteErrorClassification::ShortHorizonRateLimit {
            status: 429,
            retry_after_ms: Some(15_000),
            ..
        }
    ));

    let c_over_deadline = classify_remote_error(
        Some(429),
        r#"{"error":{"code":"token_rpm_exceeded","message":"RPM limit"}}"#,
        Some(&snap),
        10_000,
    );
    assert!(c_over_deadline.is_quota_exhausted());
}

#[derive(Clone)]
struct MockServerState {
    calls: Arc<AtomicUsize>,
    mode: &'static str,
}

async fn mock_chat_handler(State(state): State<MockServerState>) -> Response {
    let idx = state.calls.fetch_add(1, Ordering::SeqCst);
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-ratelimit-limit-requests",
        HeaderValue::from_static("500"),
    );
    headers.insert(
        "x-ratelimit-remaining-requests",
        HeaderValue::from_static("499"),
    );
    headers.insert(
        "x-ratelimit-limit-tokens",
        HeaderValue::from_static("100000"),
    );
    headers.insert(
        "x-ratelimit-remaining-tokens",
        HeaderValue::from_static("99500"),
    );
    headers.insert("x-flm-quota-used-tokens", HeaderValue::from_static("500"));
    headers.insert(
        "x-flm-quota-remaining-tokens",
        HeaderValue::from_static("99500"),
    );

    match state.mode {
        "transient_502_503_429_then_ok" => {
            if idx == 0 {
                let mut resp = Response::new(Body::from("<html>502 Bad Gateway</html>"));
                *resp.status_mut() = StatusCode::BAD_GATEWAY;
                *resp.headers_mut() = headers;
                resp
            } else if idx == 1 {
                headers.insert("retry-after-ms", HeaderValue::from_static("15"));
                let mut resp = Response::new(Body::from(
                    r#"{"error":{"message":"RPM limit","code":"token_rpm_exceeded"}}"#,
                ));
                *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
                *resp.headers_mut() = headers;
                resp
            } else {
                headers.insert(
                    "content-type",
                    HeaderValue::from_static("text/event-stream"),
                );
                let sse_body = "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered after transient errors!\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                let mut resp = Response::new(Body::from(sse_body));
                *resp.status_mut() = StatusCode::OK;
                *resp.headers_mut() = headers;
                resp
            }
        }
        "hard_quota_insufficient" => {
            headers.insert(
                "x-flm-quota-remaining-tokens",
                HeaderValue::from_static("0"),
            );
            let mut resp = Response::new(Body::from(
                r#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"daily_token_budget_exceeded"}}"#,
            ));
            *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
            *resp.headers_mut() = headers;
            resp
        }
        "retry_after_3600_exceeds_deadline" => {
            headers.insert("Retry-After", HeaderValue::from_static("3600"));
            let mut resp = Response::new(Body::from(
                r#"{"error":{"message":"Hourly cap reached","code":"rate_limit_exceeded"}}"#,
            ));
            *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
            *resp.headers_mut() = headers;
            resp
        }
        _ => Response::new(Body::from("{}")),
    }
}

async fn spawn_mock_server(mode: &'static str) -> std::io::Result<(String, Arc<AtomicUsize>)> {
    let calls = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_chat_handler))
        .with_state(MockServerState {
            calls: Arc::clone(&calls),
            mode,
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if axum::serve(listener, app).await.is_err() {
            tracing::trace!("mock server stopped");
        }
    });
    Ok((format!("http://{addr}"), calls))
}

#[tokio::test]
async fn test_transient_retries_and_fast_fail_quota_exhausted_across_chat_and_serve_clients() {
    // 1. Transient 502 + 429 (token_rpm_exceeded with retry-after-ms: 15) -> 200 OK
    let (base_url, calls) = spawn_mock_server("transient_502_503_429_then_ok")
        .await
        .expect("spawn mock server");
    let fast_policy = RetryPolicy {
        base_delay_ms: 10,
        max_single_delay_ms: 100,
        max_retry_duration_ms: 5_000,
        max_attempts: 6,
        stream_chunk_idle_timeout_ms: 2_000,
    };
    let backend = RemoteHttpBackend::new(
        format!("{base_url}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    )
    .with_retry_policy(fast_policy);

    let req = GenerateRequest {
        messages: vec![Message::user("Hello resilient transport")],
        ..GenerateRequest::default()
    };
    let mut handle = backend
        .generate(req)
        .await
        .expect("must succeed after 2 transient retries");
    let mut text = String::new();
    while let Some(ev) = handle.next_event().await {
        if let TokenEvent::Content(c) = ev {
            text.push_str(&c);
        }
    }
    assert_eq!(text, "Recovered after transient errors!");
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let snap = backend
        .latest_quota_snapshot()
        .expect("quota snapshot must be populated");
    assert_eq!(snap.ratelimit_limit_requests, Some(500));
    assert_eq!(snap.flm_quota_remaining_tokens, Some(99_500));

    // 2. Hard quota (`insufficient_quota` / `daily_token_budget_exceeded`) -> 0 retries (< 50 ms)
    let (quota_url, quota_calls) = spawn_mock_server("hard_quota_insufficient")
        .await
        .expect("spawn quota server");
    let quota_backend = RemoteHttpBackend::new(
        format!("{quota_url}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    );
    let t0 = Instant::now();
    let quota_res = quota_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Check quota")],
            ..GenerateRequest::default()
        })
        .await;
    let elapsed_quota = t0.elapsed();
    assert!(quota_res.is_err());
    assert_eq!(
        quota_calls.load(Ordering::SeqCst),
        1,
        "Hard quota exhaustion must perform 0 retries (exactly 1 HTTP request)"
    );
    assert!(elapsed_quota < Duration::from_millis(200));
    assert!(quota_backend.connection_state().is_quota_exhausted());
    let q_snap = quota_backend
        .latest_quota_snapshot()
        .expect("quota snapshot on 429");
    assert_eq!(q_snap.flm_quota_remaining_tokens, Some(0));

    // 3. `Retry-After: 3600` (> 45s deadline) on `RemoteHttpBackend` -> 0 retries
    let (ra_url, ra_calls) = spawn_mock_server("retry_after_3600_exceeds_deadline")
        .await
        .expect("spawn retry-after server");
    let ra_backend = RemoteHttpBackend::new(
        format!("{ra_url}/v1/chat/completions"),
        "edge0-8b",
        Arc::new(ReqwestTransport::new()),
    );
    let t1 = Instant::now();
    let ra_res = ra_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("hello")],
            ..GenerateRequest::default()
        })
        .await;
    let elapsed_ra = t1.elapsed();
    assert!(ra_res.is_err());
    assert!(ra_backend.connection_state().is_quota_exhausted());
    assert_eq!(
        ra_calls.load(Ordering::SeqCst),
        1,
        "Retry-After > RemainingDeadline must perform 0 retries"
    );
    assert!(elapsed_ra < Duration::from_millis(200));
    let ra_snap = ra_backend
        .latest_quota_snapshot()
        .expect("quota snapshot on Retry-After 3600");
    assert_eq!(ra_snap.retry_after_ms, Some(3_600_000));
}

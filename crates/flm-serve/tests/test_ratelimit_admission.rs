// verification-level: V5
//! Integration tests for Rate Limiting & Admission Control.
#![cfg(test)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_serve::{InferenceBackend, ServeConfig, Server};
use flm_testkit::MockBackend;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

struct TestHarness {
    server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TestHarness {
    fn start_with_backend(
        backend: Arc<MockBackend>,
        config: ServeConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let backend_trait: Arc<dyn InferenceBackend> = backend;
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..config
        };
        let server = Server::bind("127.0.0.1:0", backend_trait, config)?;
        let port = server.local_addr()?.port();
        let server_arc = Arc::new(server);
        let s_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            if let Err(e) = s_clone.run_sync() {
                tracing::debug!("Server thread exited: {e}");
            }
        });

        let mut connected = false;
        for _ in 0..50 {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                connected = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if !connected {
            return Err("Timed out waiting for server to accept connections".into());
        }

        Ok(Self {
            server: server_arc,
            port,
            handle: Some(handle),
        })
    }

    fn start(config: ServeConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let backend = Arc::new(MockBackend::new("mock-model"));
        Self::start_with_backend(backend, config)
    }
}

impl Drop for TestHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("join server thread failed: {e:?}");
        }
    }
}

fn send_raw_http(
    port: u16,
    req: &str,
) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;

    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("Invalid status line: {status_line}"))?
        .parse()?;

    let mut headers = String::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse::<usize>().unwrap_or(content_length);
        }
        headers.push_str(&line);
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body_str = String::from_utf8_lossy(&body).into_owned();

    Ok((status_code, headers, body_str))
}

#[test]
fn test_ratelimit_token_bucket_exhaustion_429() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(2),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";

    let (code1, headers1, body1) = send_raw_http(harness.port, req).unwrap();
    assert_eq!(
        code1, 200,
        "1st request within burst should succeed: headers={headers1}, body={body1}"
    );

    let (code2, headers2, body2) = send_raw_http(harness.port, req).unwrap();
    assert_eq!(
        code2, 200,
        "2nd request within burst should succeed: headers={headers2}, body={body2}"
    );

    let (code3, headers3, body3) = send_raw_http(harness.port, req).unwrap();
    assert_eq!(
        code3, 429,
        "3rd request should exceed burst limit, got {code3}: {body3}"
    );
    let headers_lower = headers3.to_ascii_lowercase();
    assert!(
        headers_lower.contains("retry-after:"),
        "429 response must contain Retry-After header: {headers3}"
    );
    assert!(
        body3.contains("rate_limit_exceeded") || body3.contains("RATE_LIMIT_EXCEEDED"),
        "429 body must indicate rate limit: {body3}"
    );
}

#[test]
fn test_ratelimit_isolated_by_api_key() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        api_key: Some("key-client-alpha,key-client-beta".to_owned()),
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(1),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let req_client_a = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer key-client-alpha\r\n\r\n";
    let req_client_b = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer key-client-beta\r\n\r\n";

    let (status_alpha_initial, headers_a1, body_a1) =
        send_raw_http(harness.port, req_client_a).unwrap();
    assert_eq!(
        status_alpha_initial, 200,
        "Client A 1st request should succeed: headers={headers_a1}, body={body_a1}"
    );

    let (status_alpha_limited, headers_a2, body_a2) =
        send_raw_http(harness.port, req_client_a).unwrap();
    assert_eq!(
        status_alpha_limited, 429,
        "Client A 2nd request should be rate limited: headers={headers_a2}, body={body_a2}"
    );

    let (status_beta_initial, beta_headers, beta_body) =
        send_raw_http(harness.port, req_client_b).unwrap();
    assert_eq!(
        status_beta_initial, 200,
        "Client B 1st request should succeed in its own bucket: headers={beta_headers}, body={beta_body}"
    );
}

#[test]
fn test_unauthenticated_bearer_rotation_shares_ip_bucket() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        api_key: None,
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(1),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let req_random_1 =
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer random-1\r\n\r\n";
    let req_random_2 =
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer random-2\r\n\r\n";

    let (status1, headers1, body1) = send_raw_http(harness.port, req_random_1).unwrap();
    assert_eq!(
        status1, 200,
        "1st unauthenticated request within IP burst should succeed: headers={headers1}, body={body1}"
    );

    let (status2, headers2, body2) = send_raw_http(harness.port, req_random_2).unwrap();
    assert_eq!(
        status2, 429,
        "Rotating unauthenticated Bearer token must hit the SAME IP bucket and return 429: headers={headers2}, body={body2}"
    );
}

fn start_active_stream(port: u16) -> Result<BufReader<TcpStream>, Box<dyn std::error::Error>> {
    let payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true
    });
    let body_str = serde_json::to_string(&payload)?;
    let len = body_str.len();
    let stream_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n{body_str}"
    );

    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.write_all(stream_req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line.is_empty() {
            break;
        }
    }
    loop {
        line.clear();
        reader.read_line(&mut line)?;
        if line.starts_with("data:") {
            break;
        }
    }
    Ok(reader)
}

#[test]
fn test_admission_429() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

    let words: Vec<String> = (0..30).map(|i| format!("token{i} ")).collect();
    let backend = Arc::new(
        MockBackend::with_responses("mock-model", words)
            .with_inter_token_delay(Duration::from_millis(50))
            .with_real_delay(true),
    );
    let config = ServeConfig {
        max_queue_depth: 1,
        ..ServeConfig::default()
    };
    let harness = TestHarness::start_with_backend(backend, config)?;

    // Client 1: initiate streaming chat request that occupies the slot
    let reader1 = start_active_stream(harness.port)?;

    assert!(
        harness.server.state().active_requests_count() >= 1,
        "Active requests count must be at least 1 while client 1 is streaming"
    );

    // Client 2: send request while queue capacity is saturated (active_requests >= max_queue_depth)
    let probe_req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
    let (code2, headers2, body2) = send_raw_http(harness.port, probe_req)?;
    assert_eq!(
        code2, 429,
        "Admission saturation must return HTTP 429 Too Many Requests, got {code2}: {body2}"
    );
    let headers2_lower = headers2.to_ascii_lowercase();
    assert!(
        headers2_lower.contains("retry-after: 1"),
        "Admission 429 response must contain Retry-After: 1 header: {headers2}"
    );
    assert!(
        body2.contains("Server queue is full") || body2.contains("queue_full"),
        "Admission 429 body must describe queue full: {body2}"
    );

    let raw_socket1 = reader1.into_inner();
    raw_socket1.shutdown(std::net::Shutdown::Both)?;
    Ok(())
}

#[test]
fn test_unauthenticated_request_does_not_consume_rate_limit_tokens()
-> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        api_key: Some("secret-key-xyz".to_owned()),
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(2),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config)?;

    let unauth_req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
    let auth_req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key-xyz\r\n\r\n";

    // Send 5 unauthenticated requests. All must fail with 401 Unauthorized immediately.
    for i in 0..5 {
        let (code, _headers, body) = send_raw_http(harness.port, unauth_req)?;
        assert_eq!(
            code, 401,
            "Unauthenticated request #{i} must be rejected with 401: {body}"
        );
    }

    // Now send 2 valid authenticated requests. Both must succeed with 200 OK because the 5
    // unauthenticated requests were rejected by AuthLayer before consuming any RateLimitLayer tokens.
    let (code1, _headers1, body1) = send_raw_http(harness.port, auth_req)?;
    assert_eq!(
        code1, 200,
        "1st authenticated request should succeed: {body1}"
    );

    let (code2, _headers2, body2) = send_raw_http(harness.port, auth_req)?;
    assert_eq!(
        code2, 200,
        "2nd authenticated request should succeed: {body2}"
    );

    // 3rd authenticated request exceeds burst limit (2) and receives 429 Too Many Requests.
    let (code3, _headers3, body3) = send_raw_http(harness.port, auth_req)?;
    assert_eq!(
        code3, 429,
        "3rd authenticated request must be rate limited: {body3}"
    );

    Ok(())
}

#[test]
fn test_unauthenticated_request_rejected_before_admission_queue()
-> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

    let words: Vec<String> = (0..30).map(|i| format!("token{i} ")).collect();
    let backend = Arc::new(
        MockBackend::with_responses("mock-model", words)
            .with_inter_token_delay(Duration::from_millis(50))
            .with_real_delay(true),
    );
    let config = ServeConfig {
        api_key: Some("secret-key-admission".to_owned()),
        max_queue_depth: 1,
        ..ServeConfig::default()
    };
    let harness = TestHarness::start_with_backend(backend, config)?;

    // Client 1: initiate streaming chat request that occupies the admission slot with valid auth
    let payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true
    });
    let body_str = serde_json::to_string(&payload)?;
    let len = body_str.len();
    let stream_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key-admission\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n{body_str}"
    );

    let mut stream = TcpStream::connect(("127.0.0.1", harness.port))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.write_all(stream_req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line.is_empty() {
            break;
        }
    }
    loop {
        line.clear();
        reader.read_line(&mut line)?;
        if line.starts_with("data:") {
            break;
        }
    }

    assert!(
        harness.server.state().active_requests_count() >= 1,
        "Active requests count must be at least 1 while client 1 is streaming"
    );

    // Unauthenticated request arriving while queue is saturated must receive 401 Unauthorized, NOT 429.
    let unauth_probe_req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
    let (unauth_code, _headers, unauth_body) = send_raw_http(harness.port, unauth_probe_req)?;
    assert_eq!(
        unauth_code, 401,
        "Unauthenticated request must be rejected with 401 even when queue is full: {unauth_body}"
    );

    // Authenticated request arriving while queue is saturated must receive 429 Too Many Requests (queue full).
    let auth_probe_req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key-admission\r\n\r\n";
    let (auth_code, _headers, auth_body) = send_raw_http(harness.port, auth_probe_req)?;
    assert_eq!(
        auth_code, 429,
        "Authenticated request while queue is full must receive 429: {auth_body}"
    );

    let raw_socket1 = reader.into_inner();
    raw_socket1.shutdown(std::net::Shutdown::Both)?;
    Ok(())
}

#[test]
fn test_rotating_bearer_tokens_cannot_mint_new_rate_limit_buckets()
-> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let burst = 3_u32;
    let config = ServeConfig {
        api_key: None,
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(burst),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config)?;

    let mut saw_429 = false;
    for nonce in 1..=(burst + 2) {
        let req = format!(
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer random-nonce-{nonce}\r\n\r\n"
        );
        let (code, _headers, body) = send_raw_http(harness.port, &req)?;
        if nonce <= burst {
            assert_eq!(
                code, 200,
                "Request {nonce} within burst={burst} should succeed: {body}"
            );
        } else {
            assert_eq!(
                code, 429,
                "Request {nonce} past burst={burst} with rotating unauthenticated bearer must return 429: {body}"
            );
            saw_429 = true;
        }
    }
    assert!(saw_429, "Rotating bearer tokens must trigger 429");
    Ok(())
}

#[test]
fn test_forwarded_for_ignored_when_peer_not_in_trusted_proxy_allowlist()
-> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

    // 1. Default direct-exposure topology (`trusted_proxies` empty): even on loopback 127.0.0.1,
    // rotating X-Forwarded-For and X-Real-IP headers must be ignored and hit the peer IP bucket.
    let burst = 2_u32;
    let default_cfg = ServeConfig {
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(burst),
        trusted_proxies: Vec::new(),
        ..ServeConfig::default()
    };
    let harness_default = TestHarness::start(default_cfg)?;

    let mut saw_default_429 = false;
    for idx in 1..=(burst + 2) {
        let req = format!(
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 203.0.113.{idx}\r\nX-Real-IP: 198.51.100.{idx}\r\n\r\n"
        );
        let (code, _headers, body) = send_raw_http(harness_default.port, &req)?;
        if idx <= burst {
            assert_eq!(
                code, 200,
                "Attempt {idx} within burst should succeed: {body}"
            );
        } else {
            assert_eq!(
                code, 429,
                "Spoofed X-Forwarded-For on loopback without trusted_proxies must hit 429: {body}"
            );
            saw_default_429 = true;
        }
    }
    assert!(saw_default_429);
    drop(harness_default);

    // 2. Non-empty `trusted_proxies` that does NOT contain peer 127.0.0.1 (`10.0.0.0/8` only):
    // X-Forwarded-For must still be ignored and rate-limited on peer IP 127.0.0.1.
    let non_matching_proxy: flm_serve::config::TrustedCidr = "10.0.0.0/8".parse()?;
    let allowlist_cfg = ServeConfig {
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(1),
        trusted_proxies: vec![non_matching_proxy],
        ..ServeConfig::default()
    };
    let harness_allowlist = TestHarness::start(allowlist_cfg)?;
    let (code_first, _, _) = send_raw_http(
        harness_allowlist.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 203.0.113.10\r\n\r\n",
    )?;
    assert_eq!(code_first, 200);
    let (code_second, _, body_second) = send_raw_http(
        harness_allowlist.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 203.0.113.20\r\n\r\n",
    )?;
    assert_eq!(
        code_second, 429,
        "Peer outside trusted_proxies allowlist must ignore X-Forwarded-For: {body_second}"
    );
    Ok(())
}

#[test]
fn test_forwarded_for_parsed_right_to_left_behind_trusted_proxy()
-> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let loopback_proxy: flm_serve::config::TrustedCidr = "127.0.0.1/32".parse()?;
    let edge_proxy_net: flm_serve::config::TrustedCidr = "10.0.0.0/8".parse()?;
    let config = ServeConfig {
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(1),
        trusted_proxies: vec![loopback_proxy, edge_proxy_net],
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config)?;

    // Client 203.0.113.9 forges leftmost 198.51.100.1; trusted hop 10.0.0.1 is on the right.
    let (code1, _h1, body1) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 198.51.100.1, 203.0.113.9, 10.0.0.1\r\n\r\n",
    )?;
    assert_eq!(
        code1, 200,
        "First request from 203.0.113.9 should succeed: {body1}"
    );

    // Same client 203.0.113.9 forges a different leftmost IP 198.51.100.2: right-to-left walk
    // still resolves 203.0.113.9 and exhausts the same bucket (429).
    let (code2, _h2, body2) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 198.51.100.2, 203.0.113.9, 10.0.0.1\r\n\r\n",
    )?;
    assert_eq!(
        code2, 429,
        "Forging leftmost X-Forwarded-For entry must not escape right-to-left client bucket: {body2}"
    );

    // Distinct rightmost untrusted client 203.0.113.88 gets its own bucket (200).
    let (code3, _h3, body3) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 198.51.100.1, 203.0.113.88, 10.0.0.1\r\n\r\n",
    )?;
    assert_eq!(
        code3, 200,
        "Distinct rightmost untrusted IP must get an independent bucket: {body3}"
    );

    // Missing X-Forwarded-For from a trusted proxy must fail with 400 Bad Request.
    let (code_missing, _, body_missing) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )?;
    assert_eq!(
        code_missing, 400,
        "Missing X-Forwarded-For from trusted proxy must return 400: {body_missing}"
    );

    // Unparseable hop in X-Forwarded-For must fail with 400 Bad Request.
    let (code_malformed, _, body_malformed) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: not-an-ip\r\n\r\n",
    )?;
    assert_eq!(
        code_malformed, 400,
        "Malformed X-Forwarded-For hop must return 400: {body_malformed}"
    );

    // Every hop inside `trusted_proxies` leaves no untrusted client IP -> 400 Bad Request.
    let (code_all_trusted, _, body_all_trusted) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 10.0.0.2, 127.0.0.1\r\n\r\n",
    )?;
    assert_eq!(
        code_all_trusted, 400,
        "All-trusted X-Forwarded-For chain must return 400: {body_all_trusted}"
    );

    Ok(())
}

#[tokio::test]
async fn test_missing_connect_info_fails_closed() -> Result<(), Box<dyn std::error::Error>> {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use tower::ServiceExt as _;

    let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new("mock-model"));
    let config = ServeConfig {
        rate_limit_rpm: Some(60),
        rate_limit_burst: Some(5),
        ..ServeConfig::default()
    };
    let state = Arc::new(flm_serve::AppState::new(backend, config));
    let router = flm_serve::build_router(state);

    let req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-forwarded-for", "203.0.113.55")
        .body(Body::empty())?;
    let resp = router.oneshot(req).await?;
    assert_eq!(
        resp.status(),
        StatusCode::INTERNAL_SERVER_ERROR,
        "Router invoked without into_make_service_with_connect_info must fail closed with 500"
    );

    let ratelimit_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/middleware/ratelimit.rs"),
    )?;
    let forbidden_fallback = ["client", ":", "default"].concat();
    assert!(
        !ratelimit_src.contains(&forbidden_fallback),
        "ratelimit.rs must not contain shared fallback client identifier"
    );
    Ok(())
}

#[tokio::test]
async fn test_no_traversal_reaches_a_protected_handler_unauthenticated()
-> Result<(), Box<dyn std::error::Error>> {
    use axum::{body::Body, http::Request};
    use tower::ServiceExt as _;

    let traversal_uris = [
        "/health/../v1/models",
        "/v1/models/../../health",
        "/%2e%2e/v1/models",
        "//health//../v1/models",
    ];

    // 1. Live TCP server (`Server::router()`) with raw unnormalized HTTP/1.1 request-targets
    {
        let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
        let config = ServeConfig {
            api_key: Some("sec-f2-traversal-secret".to_owned()),
            ..ServeConfig::default()
        };
        let harness = TestHarness::start(config)?;
        for uri in traversal_uris {
            let raw_req = format!("GET {uri} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let (code, _headers, body) = send_raw_http(harness.port, &raw_req)?;
            assert!(
                code == 401 || code == 404,
                "Traversal URI '{uri}' without credentials returned {code} (expected 401 or 404): {body}"
            );
            assert!(
                !body.contains("mock-model"),
                "Traversal URI '{uri}' leaked protected /v1/models response body: {body}"
            );
        }
    }

    // 2. Direct in-process `build_router` oneshot probes
    let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new("mock-model"));
    let state = Arc::new(flm_serve::AppState::new(
        backend,
        ServeConfig {
            api_key: Some("sec-f2-traversal-secret".to_owned()),
            ..ServeConfig::default()
        },
    ));
    let app = flm_serve::build_router(state);
    for uri in traversal_uris {
        let req = Request::builder()
            .method("GET")
            .uri(uri)
            .body(Body::empty())?;
        let resp = app.clone().oneshot(req).await?;
        let status = resp.status().as_u16();
        let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024).await?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        assert!(
            status == 401 || status == 404,
            "Oneshot traversal URI '{uri}' returned {status} (expected 401 or 404): {body_str}"
        );
        assert!(
            !body_str.contains("mock-model"),
            "Oneshot traversal URI '{uri}' leaked protected handler body: {body_str}"
        );
    }
    Ok(())
}

#[test]
fn test_exemption_is_decided_by_matched_route() -> Result<(), Box<dyn std::error::Error>> {
    let auth_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/middleware/auth.rs"),
    )?;
    assert!(
        !auth_src.contains("fn normalize_path") && !auth_src.contains("fn normalize_route"),
        "auth.rs must not contain a second URI normalization function"
    );

    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let secret = "sec-f2-matched-route-key";
    let config = ServeConfig {
        api_key: Some(secret.to_owned()),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config)?;

    for exempt_path in ["/", "/health", "/healthz", "/readyz"] {
        let req = format!("GET {exempt_path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (code, _headers, body) = send_raw_http(harness.port, &req)?;
        assert_eq!(
            code, 200,
            "Exempt probe route '{exempt_path}' must answer 200 without credentials: {body}"
        );
    }

    for protected_path in ["/v1/models", "/v1/status", "/api/tags", "/metrics"] {
        let unauth_req = format!("GET {protected_path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (unauth_code, _headers, unauth_body) = send_raw_http(harness.port, &unauth_req)?;
        assert_eq!(
            unauth_code, 401,
            "Protected route '{protected_path}' must return 401 without credentials: {unauth_body}"
        );

        let auth_req = format!(
            "GET {protected_path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {secret}\r\n\r\n"
        );
        let (auth_code, _headers, auth_body) = send_raw_http(harness.port, &auth_req)?;
        assert_eq!(
            auth_code, 200,
            "Protected route '{protected_path}' must return 200 with valid bearer token: {auth_body}"
        );
    }

    Ok(())
}

#[test]
fn test_ws_upgrade_rejects_foreign_origin() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestHarness::start(ServeConfig::default())?;

    // 1. Cross-site browser Origin `https://evil.example` -> 403 Forbidden (no 101 upgrade)
    let evil_upgrade = format!(
        "GET /ws/v1/chat HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nOrigin: https://evil.example\r\n\r\n",
        harness.port
    );
    let (evil_code, _evil_headers, evil_body) = send_raw_http(harness.port, &evil_upgrade)?;
    assert_eq!(
        evil_code, 403,
        "Foreign Origin WebSocket upgrade must be rejected with 403 Forbidden: {evil_body}"
    );

    // 2. Opaque `Origin: null` (sandboxed iframe) -> 403 Forbidden
    let null_origin_upgrade = format!(
        "GET /ws/v1/chat HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nOrigin: null\r\n\r\n",
        harness.port
    );
    let (null_code, _null_headers, null_body) = send_raw_http(harness.port, &null_origin_upgrade)?;
    assert_eq!(
        null_code, 403,
        "Null Origin WebSocket upgrade must be rejected with 403 Forbidden: {null_body}"
    );

    // 3. Allowlisted loopback Origin `http://localhost` -> 101 Switching Protocols
    let allowed_upgrade = format!(
        "GET /ws/v1/chat HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nOrigin: http://localhost\r\n\r\n",
        harness.port
    );
    let (allowed_code, _allowed_headers, _allowed_body) =
        send_raw_http(harness.port, &allowed_upgrade)?;
    assert_eq!(
        allowed_code, 101,
        "Allowlisted Origin WebSocket upgrade must succeed with 101 Switching Protocols"
    );

    // 4. Non-browser client omitting `Origin` header -> 101 Switching Protocols
    let cli_upgrade = format!(
        "GET /ws/v1/chat HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        harness.port
    );
    let (cli_code, _cli_headers, _cli_body) = send_raw_http(harness.port, &cli_upgrade)?;
    assert_eq!(
        cli_code, 101,
        "Origin-less non-browser WebSocket upgrade must succeed with 101 Switching Protocols"
    );

    Ok(())
}

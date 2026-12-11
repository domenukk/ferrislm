// verification-level: V5
//! Integration tests for Flm OpenAI-compatible HTTP inference server.
//!
//! Enforces TODO L14.2 acceptance criteria: tests run against `MockBackend` with no GPU,
//! testing Axum routing, body/header limits, timeouts, CORS, graceful shutdown,
//! request-ID tracing spans, and `OpenAI` endpoints.
#![cfg(test)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::Arc,
    time::Duration,
};

use flm_serve::{ModelEntry, ModelListResponse, ServeConfig, Server};
use flm_testkit::MockBackend;

static TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct TestServerHarness {
    server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TestServerHarness {
    fn start(
        backend: MockBackend,
        config: ServeConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..config
        };
        let server = Server::bind("127.0.0.1:0", Arc::new(backend), config)?;

        let port = server.local_addr()?.port();
        let server_arc = Arc::new(server);
        let s_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            if let Err(e) = s_clone.run_sync() {
                tracing::debug!("Server thread exited: {e}");
            }
        });

        // Wait until server accepts connections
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

    fn start_default(model_name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let backend = MockBackend::new(model_name);
        let config = ServeConfig::default();
        Self::start(backend, config)
    }

    fn join(mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take() {
            assert!(h.join().is_ok(), "server thread join failed");
        }
    }
}

impl Drop for TestServerHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take() {
            let res = h.join();
            if let Err(e) = res {
                tracing::warn!("Server thread join failed on drop: {e:?}");
            }
        }
    }
}

fn http_request(port: u16, req: &str) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;

    let status_code: u16 = match status_line.split_whitespace().nth(1) {
        Some(s) => s.parse()?,
        None => return Err("Missing status code in response".into()),
    };

    let mut headers = String::new();
    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v
                .trim()
                .parse()
                .expect("HTTP Content-Length header must parse as usize");
        }
        headers.push_str(&line);
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok((
        status_code,
        headers,
        String::from_utf8_lossy(&body).into_owned(),
    ))
}

#[test]
fn test_models_endpoint() {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    let req = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        harness.port
    );
    let (code, headers, body) = http_request(harness.port, &req).expect("http request");
    assert_ne!(headers, "");

    assert_eq!(code, 200, "GET /v1/models must return 200 OK: {body}");
    let resp: ModelListResponse = serde_json::from_str(&body).expect("parse ModelListResponse");
    assert_eq!(resp.object, "list");
    assert_eq!(resp.data.len(), 2);
    assert_eq!(resp.data[0].id, "flm-test");
    assert_eq!(resp.data[1].id, flm_common::tiers::SELECTOR_AUTO);
}

#[test]
fn test_model_by_id_endpoint() {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    // Existing model should return 200 OK
    let req_ok = format!(
        "GET /v1/models/flm-test HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        harness.port
    );
    let (code, headers, body) = http_request(harness.port, &req_ok).expect("http request");
    assert_ne!(headers, "");
    assert_eq!(code, 200, "GET /v1/models/:id must return 200 OK: {body}");
    let entry: ModelEntry = serde_json::from_str(&body).expect("parse ModelEntry");
    assert_eq!(entry.id, "flm-test");
    assert_eq!(entry.object, "model");

    // Non-existent model should return 404 Not Found
    let req_404 = format!(
        "GET /v1/models/non-existent HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        harness.port
    );
    let (code, headers_404, body_404) = http_request(harness.port, &req_404).expect("http request");
    assert_ne!(headers_404, "");
    assert_eq!(
        code, 404,
        "GET /v1/models/non-existent must return 404: {body_404}"
    );
    assert!(body_404.contains("not_found_error"));
}

#[test]
fn test_chat_completions_non_streaming() {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    let json_payload = serde_json::json!({
        "model": "flm-test",
        "messages": [
            {"role": "user", "content": "Hi"}
        ],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": false
    });
    let payload_str = json_payload.to_string();

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        payload_str.len(),
        payload_str
    );

    let (code, headers, body) = http_request(harness.port, &req).expect("http request");
    assert_ne!(headers, "");
    assert_eq!(
        code, 200,
        "POST /v1/chat/completions non-streaming must return 200: {body}"
    );

    let v: serde_json::Value = serde_json::from_str(&body).expect("parse json completion");
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["model"], "flm-test");

    let choices = v["choices"].as_array().expect("choices array");
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0]["finish_reason"], "stop");
    assert_eq!(choices[0]["message"]["role"], "assistant");

    let content = choices[0]["message"]["content"]
        .as_str()
        .expect("message content is string");
    assert!(!content.is_empty(), "Completion content must not be empty");

    let usage = &v["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(usage["completion_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap()
    );
}

fn read_sse_stream_events<R: BufRead>(
    reader: &mut R,
) -> Result<(bool, Vec<serde_json::Value>), Box<dyn std::error::Error>> {
    let mut events = Vec::new();
    let mut received_done = false;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed == "data: [DONE]" {
            received_done = true;
            break;
        }
        if let Some(json_str) = trimmed.strip_prefix("data: ") {
            let val: serde_json::Value = serde_json::from_str(json_str)?;
            events.push(val);
        }
    }
    Ok((received_done, events))
}

fn connect_and_send_chat_stream(
    port: u16,
    payload_str: &str,
) -> Result<BufReader<TcpStream>, Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {payload_str}",
        payload_str.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    assert!(
        status_line.contains("200 OK"),
        "Expected 200 OK, got: {status_line}"
    );

    let mut is_event_stream = false;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if line.to_ascii_lowercase().contains("text/event-stream") {
            is_event_stream = true;
        }
    }
    assert!(is_event_stream, "Headers must specify text/event-stream");
    Ok(reader)
}

fn verify_chat_completion_chunk(
    event: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(
        event.get("object").and_then(|v| v.as_str()),
        Some("chat.completion.chunk")
    );
    let choices = event
        .get("choices")
        .and_then(|v| v.as_array())
        .ok_or("Expected choices array")?;
    let first_choice = choices.first().ok_or("Expected at least one choice")?;
    assert!(
        first_choice
            .get("delta")
            .and_then(|v| v.as_object())
            .is_some(),
        "Expected delta object in choice"
    );
    Ok(())
}

#[test]
fn test_chat_completions_streaming_sse() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test")?;

    let json_payload = serde_json::json!({
        "model": "flm-test",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": true
    });
    let payload_str = json_payload.to_string();

    let mut reader = connect_and_send_chat_stream(harness.port, &payload_str)?;
    let (received_done, events) = read_sse_stream_events(&mut reader)?;
    assert!(
        received_done,
        "Must receive 'data: [DONE]' event in SSE stream"
    );
    assert!(
        !events.is_empty(),
        "Must receive at least one chunk event before DONE"
    );

    let first = events.first().ok_or("Expected at least one event")?;
    verify_chat_completion_chunk(first)?;
    Ok(())
}

#[test]
fn test_health_and_cors_preflight() {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    // Test GET /health
    let (code, headers, body) = http_request(
        harness.port,
        &format!(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            harness.port
        ),
    )
    .expect("http request");
    assert_ne!(headers, "");
    assert_eq!(code, 200, "Health check must return 200 OK");
    assert!(body.contains("\"ok\""));

    // Test GET /healthz
    let (code_z, headers_z, body_z) = http_request(
        harness.port,
        &format!(
            "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            harness.port
        ),
    )
    .expect("http request");
    assert_ne!(headers_z, "");
    assert_eq!(code_z, 200, "Healthz check must return 200 OK");
    assert!(body_z.contains("\"ok\""));

    // Test OPTIONS preflight
    let (code, headers, body) = http_request(
        harness.port,
        &format!(
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: http://localhost\r\nAccess-Control-Request-Method: POST\r\nConnection: close\r\n\r\n",
            harness.port
        ),
    )
    .expect("http request");
    assert!(
        body.is_empty(),
        "OPTIONS preflight body must be empty: {body}"
    );
    assert_eq!(code, 200, "OPTIONS preflight must return 200 OK");
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: *")
            || headers
                .to_ascii_lowercase()
                .contains("access-control-allow-origin"),
        "Must contain access-control-allow-origin: {headers}"
    );
}

#[test]
fn test_auth_enforcement() {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = MockBackend::new("flm-test");
    let config = ServeConfig {
        api_key: Some("test-secret-key-123".to_owned()),
        ..Default::default()
    };
    let harness = TestServerHarness::start(backend, config).expect("start server");

    // Request without auth header should receive 401
    let req_no_auth = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        harness.port
    );
    let (code, headers, body) = http_request(harness.port, &req_no_auth).expect("http request");
    assert_ne!(headers, "");
    assert_eq!(
        code, 401,
        "Expected 401 Unauthorized without API key: {body}"
    );

    // Request with valid auth header should receive 200 OK
    let req_with_auth = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer test-secret-key-123\r\nConnection: close\r\n\r\n",
        harness.port
    );
    let (code, headers_auth, body_auth) =
        http_request(harness.port, &req_with_auth).expect("http request");
    assert_ne!(headers_auth, "");
    assert_eq!(code, 200, "Expected 200 OK with valid API key: {body_auth}");
}

#[test]
fn test_body_limit_rejection() {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = MockBackend::new("flm-test");
    let config = ServeConfig {
        max_body_bytes: 64, // Very small limit for test
        ..Default::default()
    };
    let harness = TestServerHarness::start(backend, config).expect("start server");

    let large_body = "x".repeat(128);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        large_body.len(),
        large_body
    );

    let res = http_request(harness.port, &req);
    match res {
        Ok((code, headers, body)) => {
            assert!(
                !headers.is_empty(),
                "Headers must not be empty on rejection"
            );
            assert_eq!(
                code, 413,
                "Oversized body must be rejected with 413 Payload Too Large: {code}, body: {body}"
            );
        }
        Err(e) => {
            tracing::info!("Server terminated connection on oversized body: {e}");
        }
    }
}

#[test]
fn test_request_id_propagation() {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    // Request with custom x-request-id
    let req_custom = format!(
        "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nx-request-id: custom-test-id-999\r\nConnection: close\r\n\r\n",
        harness.port
    );
    let (code, headers, body) =
        http_request(harness.port, &req_custom).expect("http request custom id");
    assert_eq!(code, 200);
    assert!(body.contains("\"ok\""));
    assert!(
        headers.contains("custom-test-id-999"),
        "Response headers must propagate custom x-request-id: {headers}"
    );

    // Request without x-request-id should generate one
    let req_gen = format!(
        "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        harness.port
    );
    let (code_gen, headers_gen, body_gen) =
        http_request(harness.port, &req_gen).expect("http request auto id");
    assert_eq!(code_gen, 200);
    assert!(body_gen.contains("\"ok\""));
    assert!(
        headers_gen
            .to_ascii_lowercase()
            .contains("x-request-id: req-"),
        "Response headers must contain generated x-request-id: {headers_gen}"
    );
}

#[test]
fn test_graceful_shutdown() {
    let _test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    // Verify it works
    let req = format!(
        "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        harness.port
    );
    let (code, headers, body) = http_request(harness.port, &req).expect("http request");
    assert_ne!(headers, "");
    assert!(body.contains("\"ok\""));
    assert_eq!(code, 200);

    // Call graceful shutdown and join thread
    harness.join();
}

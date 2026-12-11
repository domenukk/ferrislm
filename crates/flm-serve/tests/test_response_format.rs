// verification-level: V5
//! Integration tests for structured output and JSON Schema response format constraints.
//!
//! Enforces `docs/design/serve.md` §16.5 and TODO L14.9:
//! - `response_format` `text`, `json_object`, `json_schema` wired to constrained decoding
//! - Crucial Invariant: `strict: true` against a backend without `constrained_decoding` is a `400`, never best-effort.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{ChatCompletionResponse, ServeConfig, Server};
use flm_testkit::MockBackend;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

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
}

impl Drop for TestServerHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("join server thread failed: {e:?}");
        }
    }
}

fn http_post_json(
    port: u16,
    path: &str,
    body: &str,
) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;

    let req = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );

    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;

    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("No status code in response")?
        .parse::<u16>()?;

    let mut headers = String::new();
    let mut content_length = None;

    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("content-length:")
            && let Some(val) = line.split(':').nth(1)
        {
            content_length = val.trim().parse::<usize>().ok();
        }
        headers.push_str(&line);
    }

    let body_str = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        let mut s = String::new();
        reader.read_to_string(&mut s)?;
        s
    };

    Ok((status_code, headers, body_str))
}

#[test]
fn test_response_format_text_and_json_object() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let backend =
        MockBackend::with_responses("flm-format-model", vec!["{\"name\": \"Alice\"}".to_owned()]);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    // 1. response_format: text
    let req_text = serde_json::json!({
        "model": "flm-format-model",
        "messages": [{"role": "user", "content": "Tell me a name"}],
        "response_format": { "type": "text" }
    });

    let (status, headers, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req_text.to_string())?;
    assert_ne!(headers, "");
    assert_eq!(status, 200);
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(
        resp.choices[0].finish_reason,
        flm_serve::api::dto::FinishReason::Stop
    );

    // 2. response_format: json_object
    let req_json_obj = serde_json::json!({
        "model": "flm-format-model",
        "messages": [{"role": "user", "content": "Return json"}],
        "response_format": { "type": "json_object" }
    });

    let (status2, headers2, body2) = http_post_json(
        harness.port,
        "/v1/chat/completions",
        &req_json_obj.to_string(),
    )?;
    assert_ne!(headers2, "");
    assert_eq!(status2, 200);
    let resp2: ChatCompletionResponse = serde_json::from_str(&body2)?;
    assert_eq!(
        resp2.choices[0].finish_reason,
        flm_serve::api::dto::FinishReason::Stop
    );

    Ok(())
}

#[test]
fn test_strict_json_schema_refusal_when_unsupported() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    // Default MockBackend has constrained_decoding: false
    let backend = MockBackend::new("flm-unconstrained-model");
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req_strict = serde_json::json!({
        "model": "flm-unconstrained-model",
        "messages": [{"role": "user", "content": "Generate user"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "user_schema",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "username": { "type": "string" }
                    },
                    "required": ["username"],
                    "additionalProperties": false
                }
            }
        }
    });

    let (status, headers, body) = http_post_json(
        harness.port,
        "/v1/chat/completions",
        &req_strict.to_string(),
    )?;
    assert_ne!(headers, "");

    // Crucial Invariant: MUST return HTTP 400 Bad Request!
    assert_eq!(
        status, 400,
        "strict json_schema on unconstrained backend must return 400 Bad Request"
    );
    assert!(
        body.contains("strict json_schema response_format is unsupported: backend does not provide constrained decoding"),
        "error body must contain exact rejection reason: {body}"
    );

    Ok(())
}

#[test]
fn test_strict_json_schema_success_when_supported() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    // MockBackend with constrained_decoding: true
    let backend = MockBackend::new("flm-constrained-model").with_constrained_decoding(true);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req_strict = serde_json::json!({
        "model": "flm-constrained-model",
        "messages": [{"role": "user", "content": "Generate user"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "user_schema",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "username": { "type": "string" }
                    },
                    "required": ["username"]
                }
            }
        }
    });

    let (status, headers, body) = http_post_json(
        harness.port,
        "/v1/chat/completions",
        &req_strict.to_string(),
    )?;
    assert_ne!(headers, "");

    assert_eq!(
        status, 200,
        "strict json_schema on constrained backend must return 200 OK"
    );
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(
        resp.choices[0].finish_reason,
        flm_serve::api::dto::FinishReason::Stop
    );

    Ok(())
}

#[test]
fn test_non_strict_json_schema_allowed_on_default_backend() -> Result<(), Box<dyn std::error::Error>>
{
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    // Default backend without constrained decoding, but strict: false (or omitted)
    let backend = MockBackend::new("flm-default-model");
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req_non_strict = serde_json::json!({
        "model": "flm-default-model",
        "messages": [{"role": "user", "content": "Generate user"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "user_schema",
                "strict": false
            }
        }
    });

    let (status, headers, body) = http_post_json(
        harness.port,
        "/v1/chat/completions",
        &req_non_strict.to_string(),
    )?;
    assert_ne!(headers, "");

    assert_eq!(status, 200, "non-strict json_schema should be accepted");
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(
        resp.choices[0].finish_reason,
        flm_serve::api::dto::FinishReason::Stop
    );

    Ok(())
}

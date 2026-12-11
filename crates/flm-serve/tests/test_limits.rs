// verification-level: V5
//! Integration tests for Request Limits & Timeouts.
#![cfg(test)]

use std::{
    fmt::Write as _,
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
    pub backend: Arc<MockBackend>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TestHarness {
    fn start(config: ServeConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let backend = Arc::new(MockBackend::new("mock-model"));
        let backend_trait: Arc<dyn InferenceBackend> = backend.clone();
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
            backend,
            handle: Some(handle),
        })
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
fn test_body_size_limit_rejection() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        max_body_bytes: 256,
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let large_body = "x".repeat(1024);
    let len = large_body.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n{large_body}"
    );

    let (code, headers, body) = send_raw_http(harness.port, &req).unwrap();
    assert_ne!(headers, "");
    assert_eq!(
        code, 413,
        "Expected 413 Payload Too Large, got {code}: {body}"
    );
    assert_eq!(
        harness.backend.invocation_count(),
        0,
        "No generation should occur on 413"
    );
}

#[test]
fn test_header_count_limit_rejection() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        max_header_count: 5,
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config)?;

    let mut headers = String::new();
    for i in 0..10 {
        write!(headers, "X-Custom-Header-{i}: value{i}\r\n")?;
    }
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{headers}Content-Length: 2\r\n\r\n{{}}"
    );

    let (code, resp_headers, body) = send_raw_http(harness.port, &req)?;
    assert_ne!(resp_headers, "");
    assert_eq!(
        code, 400,
        "Expected 400 for header count exceeded, got {code}: {body}"
    );
    assert!(body.contains("header count") || body.contains("HEADER_LIMIT_EXCEEDED"));
    assert_eq!(
        harness.backend.invocation_count(),
        0,
        "No generation should occur on header count rejection"
    );
    Ok(())
}

#[test]
fn test_header_bytes_limit_rejection() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        max_header_bytes: 200,
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let large_header = "a".repeat(500);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Large-Header: {large_header}\r\nContent-Length: 2\r\n\r\n{{}}"
    );

    let (code, headers, body) = send_raw_http(harness.port, &req).unwrap();
    assert_ne!(headers, "");
    assert_eq!(
        code, 400,
        "Expected 400 for header size exceeded, got {code}: {body}"
    );
    assert!(body.contains("header size") || body.contains("HEADER_LIMIT_EXCEEDED"));
    assert_eq!(
        harness.backend.invocation_count(),
        0,
        "No generation should occur on header size rejection"
    );
}

#[test]
fn test_chat_messages_count_rejection() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        max_chat_messages: 2,
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let payload = serde_json::json!({
        "model": "mock-model",
        "messages": [
            {"role": "user", "content": "1"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "3"}
        ]
    });
    let body_str = serde_json::to_string(&payload).unwrap();
    let len = body_str.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n{body_str}"
    );

    let (code, headers, body) = send_raw_http(harness.port, &req).unwrap();
    assert_ne!(headers, "");
    assert_eq!(
        code, 400,
        "Expected 400 for message count exceeded, got {code}: {body}"
    );
    assert!(body.contains("exceeds") || body.contains("MESSAGE_LIMIT_EXCEEDED"));
    assert_eq!(
        harness.backend.invocation_count(),
        0,
        "No generation should occur on message count rejection"
    );
}

#[test]
fn test_prompt_tokens_limit_rejection() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        max_prompt_tokens: 5,
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let payload = serde_json::json!({
        "model": "mock-model",
        "messages": [
            {"role": "user", "content": "This is a prompt that definitely contains more than five words and tokens"}
        ]
    });
    let body_str = serde_json::to_string(&payload).unwrap();
    let len = body_str.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n{body_str}"
    );

    let (code, headers, body) = send_raw_http(harness.port, &req).unwrap();
    assert_ne!(headers, "");
    assert_eq!(
        code, 400,
        "Expected 400 for prompt token limit, got {code}: {body}"
    );
    assert!(body.contains("exceeds") || body.contains("PROMPT_LIMIT_EXCEEDED"));
    assert_eq!(
        harness.backend.invocation_count(),
        0,
        "No generation should occur on prompt token limit rejection"
    );
}

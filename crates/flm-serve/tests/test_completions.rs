// verification-level: V5
//! Integration tests for legacy completions endpoint (`POST /v1/completions`).
//!
//! Enforces TODO L14.7 and L14.10: legacy text completions, streaming SSE,
//! prompt arrays, and parameter refusal validations.
#![cfg(test)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_serve::{CompletionResponse, ServeConfig, Server};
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

fn http_request(port: u16, req: &str) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;

    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("No status code")?
        .parse()?;

    let mut headers = String::new();
    let mut content_length: Option<usize> = None;
    let mut chunked = false;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("content-length:") {
            let parts: Vec<&str> = line.split(':').collect();
            if let Some(val) = parts.get(1) {
                content_length = val.trim().parse().ok();
            }
        }
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            chunked = true;
        }
        headers.push_str(&line);
    }

    let mut body = String::new();
    if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        body = String::from_utf8_lossy(&buf).to_string();
    } else if chunked {
        loop {
            let mut size_str = String::new();
            reader.read_line(&mut size_str)?;
            let trimmed_size = size_str.trim();
            if trimmed_size.is_empty() {
                break;
            }
            let size = usize::from_str_radix(trimmed_size, 16)
                .expect("chunked HTTP response must start with valid hex length");
            if size == 0 {
                let mut trailing = String::new();
                reader.read_line(&mut trailing)?;
                break;
            }
            let mut chunk_buf = vec![0u8; size];
            reader.read_exact(&mut chunk_buf)?;
            body.push_str(&String::from_utf8_lossy(&chunk_buf));
            let mut crlf = String::new();
            reader.read_line(&mut crlf)?;
        }
    } else {
        reader.read_to_string(&mut body)?;
    }

    Ok((status_code, headers, body))
}

#[test]
fn test_completions_non_streaming() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    let payload = serde_json::json!({
        "model": "flm-test",
        "prompt": "Hello world",
        "max_tokens": 10,
        "temperature": 0.7
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        body_str.len(),
        body_str
    );

    let (code, headers, body) = http_request(harness.port, &req).expect("http request");
    assert_ne!(headers, "");
    assert_eq!(code, 200, "POST /v1/completions must return 200: {body}");

    let parsed: CompletionResponse =
        serde_json::from_str(&body).expect("valid completion response json");
    assert_eq!(parsed.object, "text_completion");
    assert_eq!(parsed.model, "flm-test");
    assert_eq!(
        parsed.choices.first().map(|c| c.finish_reason.as_str()),
        Some("stop")
    );
    assert!(parsed.usage.completion_tokens > 0);
}

#[test]
fn test_completions_multiple_prompt() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    let payload = serde_json::json!({
        "model": "flm-test",
        "prompt": ["Line 1", "Line 2"],
        "max_tokens": 5
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        body_str.len(),
        body_str
    );

    let (code, headers, body) = http_request(harness.port, &req).expect("http request");
    assert_ne!(headers, "");
    assert_eq!(code, 200, "Prompt array must return 200: {body}");
}

#[test]
fn test_completions_streaming_sse() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    let payload = serde_json::json!({
        "model": "flm-test",
        "prompt": "Test streaming",
        "stream": true,
        "max_tokens": 5
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        body_str.len(),
        body_str
    );

    let mut stream = TcpStream::connect(("127.0.0.1", harness.port)).expect("connect");
    stream.write_all(req.as_bytes()).expect("write request");
    stream.flush().expect("flush");

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).expect("read status");
    assert!(
        status_line.contains("200"),
        "SSE stream must return 200: {status_line}"
    );

    let mut saw_data = false;
    let mut saw_done = false;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read line succeeds");
        if n == 0 {
            break;
        }
        if line.starts_with("data: [DONE]") {
            saw_done = true;
            break;
        }
        if line.starts_with("data: ") {
            saw_data = true;
        }
    }

    assert!(saw_data, "Must receive at least one data: chunk");
    assert!(saw_done, "Must receive data: [DONE] terminal chunk");
}

#[test]
fn test_completions_refusals() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    // n > 1 refusal
    let p1 = serde_json::json!({ "prompt": "Hi", "n": 2 }).to_string();
    let r1 = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        harness.port,
        p1.len(),
        p1
    );
    let (code1, headers1, body1) = http_request(harness.port, &r1).expect("req");
    assert_ne!(headers1, "");
    assert_eq!(code1, 400);
    assert!(body1.contains("n > 1 is not supported"));

    // best_of > 1 refusal
    let p2 = serde_json::json!({ "prompt": "Hi", "best_of": 3 }).to_string();
    let r2 = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        harness.port,
        p2.len(),
        p2
    );
    let (code2, headers2, body2) = http_request(harness.port, &r2).expect("req");
    assert_ne!(headers2, "");
    assert_eq!(code2, 400);
    assert!(body2.contains("best_of > 1 is not supported"));

    // valid logit_bias is supported (L137.E.1), out-of-range logit_bias is refused with 400
    let p3_ok = serde_json::json!({ "prompt": "Hi", "logit_bias": { "42": 1.5 } }).to_string();
    let r3_ok = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        harness.port,
        p3_ok.len(),
        p3_ok
    );
    let (code3_ok, headers3_ok, _body3_ok) = http_request(harness.port, &r3_ok).expect("req");
    assert_ne!(headers3_ok, "");
    assert_eq!(code3_ok, 200);

    let p3 = serde_json::json!({ "prompt": "Hi", "logit_bias": { "42": 500.0 } }).to_string();
    let r3 = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        harness.port,
        p3.len(),
        p3
    );
    let (code3, headers3, body3) = http_request(harness.port, &r3).expect("req");
    assert_ne!(headers3, "");
    assert_eq!(code3, 400);
    assert!(body3.contains("logit_bias"));
}

#[test]
fn test_embeddings_refusal_501() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    for path in ["/v1/embeddings", "/embeddings"] {
        let payload = serde_json::json!({
            "input": "test embedding",
            "model": "flm-test"
        });
        let s = payload.to_string();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            harness.port,
            s.len(),
            s
        );
        let (code, headers, body) = http_request(harness.port, &req).expect("req");
        assert_ne!(headers, "");
        assert_eq!(code, 200, "POST {path} must return 200 OK embeddings");
        let parsed: serde_json::Value = serde_json::from_str(&body).expect("valid embeddings json");
        assert_eq!(parsed["object"], "list");
        assert_eq!(parsed["data"][0]["object"], "embedding");
    }
}

#[test]
fn test_chat_completions_refusals() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestServerHarness::start_default("flm-test").expect("start server");

    // n > 1 refusal
    let p1 = serde_json::json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "n": 2
    })
    .to_string();
    let r1 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        harness.port,
        p1.len(),
        p1
    );
    let (code1, headers1, body1) = http_request(harness.port, &r1).expect("req");
    assert_ne!(headers1, "");
    assert_eq!(code1, 400);
    assert!(body1.contains("n > 1 is not supported"));

    // valid logit_bias is supported (L137.E.1), out-of-range logit_bias is refused with 400
    let p2_ok = serde_json::json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "logit_bias": { "100": -2.0 }
    })
    .to_string();
    let r2_ok = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        harness.port,
        p2_ok.len(),
        p2_ok
    );
    let (code2_ok, headers2_ok, _body2_ok) = http_request(harness.port, &r2_ok).expect("req");
    assert_ne!(headers2_ok, "");
    assert_eq!(code2_ok, 200);

    let p2 = serde_json::json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "logit_bias": { "100": -500.0 }
    })
    .to_string();
    let r2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        harness.port,
        p2.len(),
        p2
    );
    let (code2, headers2, body2) = http_request(harness.port, &r2).expect("req");
    assert_ne!(headers2, "");
    assert_eq!(code2, 400);
    assert!(body2.contains("logit_bias"));
}

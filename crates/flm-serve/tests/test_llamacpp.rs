// verification-level: V5
//! Integration tests for llama.cpp compatible server endpoints.
//!
//! Enforces TODO L14.11: llama.cpp endpoints (`/health`, `/props`, `/tokenize`,
//! `/detokenize`, `/slots`, `/completion`, streaming SSE).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{
    HealthResponse, LlamaCppCompletionChunk, LlamaCppCompletionResponse,
    LlamaCppDetokenizeResponse, LlamaCppPropsResponse, LlamaCppSlotInfo, LlamaCppTokenizeResponse,
    ServeConfig, Server,
};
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
        body = String::from_utf8_lossy(&buf).into_owned();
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
fn test_llamacpp_health() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let req = format!(
        "GET /health HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Connection: close\r\n\
         \r\n",
        harness.port
    );

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "GET /health must return 200: {body}");

    let health: HealthResponse = serde_json::from_str(&body)?;
    assert_eq!(health.status, flm_serve::api::dto::HealthStatus::Ok);
    assert_eq!(health.model, "flm-llama");
    Ok(())
}

#[test]
fn test_llamacpp_props() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let req = format!(
        "GET /props HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Connection: close\r\n\
         \r\n",
        harness.port
    );

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "GET /props must return 200: {body}");

    let props: LlamaCppPropsResponse = serde_json::from_str(&body)?;
    assert_eq!(props.model_path, "flm-llama");
    assert_eq!(props.total_slots, 1);
    assert!(props.default_generation_settings.n_predict > 0);
    assert!(props.default_generation_settings.top_p > 0.0);
    Ok(())
}

#[test]
fn test_llamacpp_tokenize_ids() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let payload = serde_json::json!({
        "content": "Hello world from llama.cpp"
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /tokenize HTTP/1.1\r\n\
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

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "POST /tokenize must return 200: {body}");

    let resp: LlamaCppTokenizeResponse = serde_json::from_str(&body)?;
    assert_eq!(resp.tokens.len(), 4, "Tokens array must contain 4 tokens");
    match &resp.tokens[0] {
        flm_serve::LlamaCppTokenItem::Id(id) => assert_eq!(*id, 1),
        flm_serve::LlamaCppTokenItem::Piece(_) => panic!("Expected Id variant"),
    }
    Ok(())
}

#[test]
fn test_llamacpp_tokenize_with_pieces() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let payload_pieces = serde_json::json!({
        "content": "Hello world",
        "with_pieces": true
    });
    let body_pieces_str = payload_pieces.to_string();
    let req_pieces = format!(
        "POST /tokenize HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        body_pieces_str.len(),
        body_pieces_str
    );

    let (code_p, headers_p, body_p) = http_request(harness.port, &req_pieces)?;
    assert_ne!(headers_p, "");
    assert_eq!(
        code_p, 200,
        "POST /tokenize with_pieces must return 200: {body_p}"
    );

    let resp_pieces: LlamaCppTokenizeResponse = serde_json::from_str(&body_p)?;
    assert_eq!(resp_pieces.tokens.len(), 2);
    match &resp_pieces.tokens[0] {
        flm_serve::LlamaCppTokenItem::Piece(p) => {
            assert_eq!(p.id, 1);
            assert_eq!(p.piece, "Hello");
        }
        flm_serve::LlamaCppTokenItem::Id(_) => panic!("Expected Piece variant"),
    }
    Ok(())
}

#[test]
fn test_llamacpp_detokenize() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let payload = serde_json::json!({
        "tokens": [1, 2, 3]
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /detokenize HTTP/1.1\r\n\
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

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "POST /detokenize must return 200: {body}");

    let resp: LlamaCppDetokenizeResponse = serde_json::from_str(&body)?;
    assert_eq!(resp.content, "Hello world from");
    Ok(())
}

#[test]
fn test_llamacpp_slots() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let req = format!(
        "GET /slots HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Connection: close\r\n\
         \r\n",
        harness.port
    );

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "GET /slots must return 200: {body}");

    let slots: Vec<LlamaCppSlotInfo> = serde_json::from_str(&body)?;
    assert_eq!(slots.len(), 1);
    let slot = slots.first().ok_or("missing slot 0")?;
    assert_eq!(slot.id, 0);
    assert_eq!(slot.state, 0);
    assert!(!slot.is_processing);
    assert_eq!(slot.model, "flm-llama");
    assert!(slot.n_ctx > 0);
    Ok(())
}

#[test]
fn test_llamacpp_completion_non_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let payload = serde_json::json!({
        "prompt": "def fib(n):",
        "n_predict": 16,
        "temperature": 0.7,
        "stream": false
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /completion HTTP/1.1\r\n\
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

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "POST /completion must return 200: {body}");

    let resp: LlamaCppCompletionResponse = serde_json::from_str(&body)?;
    assert!(resp.stop);
    assert_eq!(resp.model, "flm-llama");
    assert_ne!(resp.content, "");
    assert!(resp.tokens_predicted > 0);
    assert!(resp.tokens_evaluated > 0);
    assert!(resp.timings.predicted_n > 0);
    Ok(())
}

#[test]
fn test_llamacpp_completion_streaming_sse() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let payload = serde_json::json!({
        "prompt": "def add(a, b):",
        "n_predict": 16,
        "stream": true
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /completion HTTP/1.1\r\n\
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

    let mut stream = TcpStream::connect(("127.0.0.1", harness.port))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("missing status code")?
        .parse()?;
    assert_eq!(code, 200, "Streaming completion must return 200");

    let mut had_chunks = false;
    let mut had_terminal = false;
    loop {
        let mut line = String::new();
        let bytes_read = reader.read_line(&mut line)?;
        if bytes_read == 0 {
            break;
        }
        let trimmed = line.trim();
        if let Some(data_str) = trimmed.strip_prefix("data: ") {
            if data_str.trim().is_empty() {
                continue;
            }
            let chunk: LlamaCppCompletionChunk =
                serde_json::from_str(data_str).expect("valid SSE chunk json");
            had_chunks = true;
            if chunk.stop {
                had_terminal = true;
                assert_eq!(chunk.model.as_deref(), Some("flm-llama"));
                assert!(
                    chunk
                        .tokens_predicted
                        .expect("tokens_predicted present on terminal chunk")
                        > 0
                );
            }
        }
    }

    assert!(had_chunks, "Must receive SSE chunks");
    assert!(had_terminal, "Must receive terminal stop=true chunk");
    Ok(())
}

#[test]
fn test_llamacpp_empty_prompt_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let payload = serde_json::json!({
        "prompt": ""
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /completion HTTP/1.1\r\n\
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

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(
        code, 400,
        "Empty prompt in /completion must return 400: {body}"
    );
    Ok(())
}

#[test]
fn test_llamacpp_completion_stop_words() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let payload = serde_json::json!({
        "prompt": "Hello",
        "stop": ["mock"],
        "stream": false
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /completion HTTP/1.1\r\n\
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

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "POST /completion must return 200: {body}");

    let resp: LlamaCppCompletionResponse = serde_json::from_str(&body)?;
    assert!(resp.stop);
    assert_eq!(resp.content, "Hello from Flm ");
    assert!(resp.stopped_word);
    assert_eq!(resp.stopping_word, "mock");
    assert!(!resp.stopped_eos);
    assert!(!resp.stopped_limit);
    Ok(())
}

#[test]
fn test_llamacpp_completion_stopped_limit() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-llama")?;

    let payload = serde_json::json!({
        "prompt": "Hello",
        "n_predict": 2,
        "stream": false
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /completion HTTP/1.1\r\n\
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

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "POST /completion must return 200: {body}");

    let resp: LlamaCppCompletionResponse = serde_json::from_str(&body)?;
    assert!(resp.stop);
    assert_eq!(resp.tokens_predicted, 2);
    assert!(resp.stopped_limit);
    assert!(!resp.stopped_eos);
    assert!(!resp.stopped_word);
    Ok(())
}

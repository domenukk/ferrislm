// verification-level: V5
//! Integration tests for Ollama API compatibility (`/api/*`).
//!
//! Enforces TODO L14.12: Ollama `/api/chat`, `/api/generate`, `/api/tags`,
//! `/api/show`, `/api/version`, and `/api/pull` (501 refusal).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{
    OllamaChatResponse, OllamaGenerateResponse, OllamaShowResponse, OllamaTagsResponse,
    OllamaVersionResponse, ServeConfig, Server,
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
fn test_ollama_tags() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let req = format!(
        "GET /api/tags HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Connection: close\r\n\
         \r\n",
        harness.port
    );

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "GET /api/tags must return 200: {body}");

    let tags: OllamaTagsResponse = serde_json::from_str(&body)?;
    assert_eq!(tags.models.len(), 1);
    let model = tags.models.first().ok_or("missing model tag")?;
    assert_eq!(model.name, "flm-test:latest");
    // The mock has no model directory: every metadata field is typed-absent (`L84.E.3`).
    assert_eq!(model.details.family, "");
    assert_eq!(model.details.parameter_size, "");
    assert_eq!(model.details.quantization_level, "");
    assert!(model.size.is_none());
    assert!(model.digest.is_none());
    assert!(model.modified_at.is_none());
    Ok(())
}

#[test]
fn test_ollama_show_success() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "name": "flm-test"
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/show HTTP/1.1\r\n\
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
    assert_eq!(code, 200, "POST /api/show must return 200: {body}");

    let show: OllamaShowResponse = serde_json::from_str(&body)?;
    assert!(show.modelfile.contains("FROM flm-test"));
    // The mock declares the Bailing style, so the Modelfile template carries its role markers.
    assert!(show.template.contains("<role>"), "{}", show.template);
    // No model directory → family unknown → no `general.architecture` key (`L84.E.3`).
    assert_eq!(show.details.family, "");
    assert!(!show.model_info.contains_key("general.architecture"));
    Ok(())
}

#[test]
fn test_ollama_show_not_found() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "name": "nonexistent-model"
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/show HTTP/1.1\r\n\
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
        code, 404,
        "POST /api/show for unknown model must return 404: {body}"
    );
    Ok(())
}

#[test]
fn test_ollama_version() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let req = format!(
        "GET /api/version HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Connection: close\r\n\
         \r\n",
        harness.port
    );

    let (code, headers, body) = http_request(harness.port, &req)?;
    assert_ne!(headers, "");
    assert_eq!(code, 200, "GET /api/version must return 200: {body}");

    let ver: OllamaVersionResponse = serde_json::from_str(&body)?;
    assert_ne!(ver.version, "");
    Ok(())
}

#[test]
fn test_ollama_pull_refusal_501() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "name": "flm-test"
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/pull HTTP/1.1\r\n\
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
    assert_eq!(code, 501, "POST /api/pull must return 501 refusal: {body}");
    assert!(
        body.contains("flm fetch") || body.contains("flm repack"),
        "Refusal message must mention fetch or repack: {body}"
    );
    Ok(())
}

#[test]
fn test_ollama_chat_streaming_ndjson() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "model": "flm-test",
        "messages": [
            {"role": "user", "content": "Hello Ollama"}
        ],
        "stream": true
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/chat HTTP/1.1\r\n\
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
    assert_eq!(
        code, 200,
        "POST /api/chat streaming must return 200: {body}"
    );
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("application/x-ndjson"),
        "Content-Type must be application/x-ndjson: {headers}"
    );

    let lines: Vec<&str> = body.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        !lines.is_empty(),
        "Streaming must return at least one chunk"
    );

    let mut had_done = false;
    for line in lines {
        let chunk: OllamaChatResponse = serde_json::from_str(line)?;
        assert_eq!(chunk.model, "flm-test");
        if chunk.done {
            had_done = true;
            assert_eq!(chunk.done_reason.as_deref(), Some("stop"));
            assert!(chunk.total_duration.is_some());
            assert!(chunk.prompt_eval_count.unwrap_or(0) > 0);
            assert!(chunk.prompt_eval_duration.unwrap_or(0) > 0);
            assert!(chunk.eval_count.unwrap_or(0) > 0);
            assert!(chunk.eval_duration.unwrap_or(0) > 0);
        }
    }
    assert!(had_done, "Stream must conclude with done=true");
    Ok(())
}

#[test]
fn test_ollama_chat_non_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "model": "flm-test",
        "messages": [
            {"role": "user", "content": "Hello non-streaming"}
        ],
        "stream": false
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/chat HTTP/1.1\r\n\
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
        code, 200,
        "POST /api/chat non-streaming must return 200: {body}"
    );

    let resp: OllamaChatResponse = serde_json::from_str(&body)?;
    assert!(resp.done);
    assert_eq!(resp.message.role, "assistant");
    assert_ne!(resp.message.content, "");
    assert_eq!(resp.done_reason.as_deref(), Some("stop"));
    assert!(resp.total_duration.is_some());
    assert!(resp.load_duration.is_some());
    assert!(resp.prompt_eval_count.unwrap_or(0) > 0);
    assert!(resp.prompt_eval_duration.unwrap_or(0) > 0);
    assert!(resp.eval_count.unwrap_or(0) > 0);
    assert!(resp.eval_duration.unwrap_or(0) > 0);
    Ok(())
}

#[test]
fn test_ollama_chat_with_stop() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "model": "flm-test",
        "messages": [
            {"role": "user", "content": "Hello"}
        ],
        "options": {
            "stop": ["mock"]
        },
        "stream": false
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/chat HTTP/1.1\r\n\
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
        code, 200,
        "POST /api/chat with stop must return 200: {body}"
    );

    let resp: OllamaChatResponse = serde_json::from_str(&body)?;
    assert!(resp.done);
    assert_eq!(resp.message.content, "Hello from Flm ");
    Ok(())
}

#[test]
fn test_ollama_generate_streaming_ndjson() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "model": "flm-test",
        "prompt": "Tell me a joke",
        "stream": true
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/generate HTTP/1.1\r\n\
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
    assert_eq!(
        code, 200,
        "POST /api/generate streaming must return 200: {body}"
    );
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("application/x-ndjson"),
        "Content-Type must be application/x-ndjson: {headers}"
    );

    let lines: Vec<&str> = body.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        !lines.is_empty(),
        "Streaming must return at least one chunk"
    );

    let mut had_done = false;
    for line in lines {
        let chunk: OllamaGenerateResponse = serde_json::from_str(line)?;
        assert_eq!(chunk.model, "flm-test");
        if chunk.done {
            had_done = true;
            assert_eq!(chunk.done_reason.as_deref(), Some("stop"));
            assert!(chunk.total_duration.is_some());
            assert!(chunk.prompt_eval_count.unwrap_or(0) > 0);
            assert!(chunk.prompt_eval_duration.unwrap_or(0) > 0);
            assert!(chunk.eval_count.unwrap_or(0) > 0);
            assert!(chunk.eval_duration.unwrap_or(0) > 0);
        }
    }
    assert!(had_done, "Stream must conclude with done=true");
    Ok(())
}

#[test]
fn test_ollama_generate_non_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "model": "flm-test",
        "prompt": "Complete this sentence",
        "stream": false
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/generate HTTP/1.1\r\n\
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
        code, 200,
        "POST /api/generate non-streaming must return 200: {body}"
    );

    let resp: OllamaGenerateResponse = serde_json::from_str(&body)?;
    assert!(resp.done);
    assert_ne!(resp.response, "");
    assert_eq!(resp.done_reason.as_deref(), Some("stop"));
    assert!(resp.total_duration.is_some());
    assert!(resp.load_duration.is_some());
    assert!(resp.prompt_eval_count.unwrap_or(0) > 0);
    assert!(resp.prompt_eval_duration.unwrap_or(0) > 0);
    assert!(resp.eval_count.unwrap_or(0) > 0);
    assert!(resp.eval_duration.unwrap_or(0) > 0);
    Ok(())
}

#[test]
fn test_ollama_generate_with_system_and_stop() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    let payload = serde_json::json!({
        "model": "flm-test",
        "system": concat!("You are ", "an assistant."),
        "prompt": "Hello",
        "options": {
            "stop": ["mock"]
        },
        "stream": false
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/generate HTTP/1.1\r\n\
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
        code, 200,
        "POST /api/generate with system & stop must return 200: {body}"
    );

    let resp: OllamaGenerateResponse = serde_json::from_str(&body)?;
    assert!(resp.done);
    assert_eq!(resp.response, "Hello from Flm ");
    Ok(())
}

#[test]
fn test_ollama_empty_inputs_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;
    let harness = TestServerHarness::start_default("flm-test")?;

    // Empty messages in chat -> 400
    let payload = serde_json::json!({
        "model": "flm-test",
        "messages": []
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /api/chat HTTP/1.1\r\n\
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
    assert_eq!(code, 400, "Empty chat messages must return 400: {body}");

    // Empty prompt in generate -> 400
    let payload2 = serde_json::json!({
        "model": "flm-test",
        "prompt": ""
    });
    let body_str2 = payload2.to_string();
    let req2 = format!(
        "POST /api/generate HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        body_str2.len(),
        body_str2
    );
    let (code2, headers2, body2) = http_request(harness.port, &req2)?;
    assert_ne!(headers2, "");
    assert_eq!(code2, 400, "Empty prompt must return 400: {body2}");
    Ok(())
}

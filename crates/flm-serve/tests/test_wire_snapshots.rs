// verification-level: V5
//! Wire snapshot verification tests for all Flm endpoints.
//!
//! Enforces wire protocol parity for:
//! - `OpenAI`: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/{id}`
//! - Ollama: `/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/show`
//! - llama.cpp: `/completion`, `/props`, `/tokenize`, `/detokenize`, `/slots`
//! - Native: `/v1/flm/stats`, `/v1/flm/capabilities`
//! - Streaming tool call delta schemas
#![cfg(test)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{InferenceBackend, ServeConfig, Server};
use flm_testkit::MockBackend;
use serde_json::Value;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

struct SnapshotHarness {
    server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl SnapshotHarness {
    fn start(model_name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new(model_name));
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..ServeConfig::default()
        };
        let server = Server::bind("127.0.0.1:0", backend, config)?;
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

    fn join(mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take() {
            let join_res = h.join();
            assert!(join_res.is_ok());
        }
    }
}

fn http_post(
    port: u16,
    path: &str,
    body: &str,
) -> Result<(u16, Value), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let read_status = reader.read_line(&mut status_line)?;
    assert!(read_status > 0);
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("No status")?
        .parse::<u16>()?;

    let mut in_headers = true;
    while in_headers {
        let mut line = String::new();
        let read_line = reader.read_line(&mut line)?;
        assert!(read_line > 0);
        if line == "\r\n" {
            in_headers = false;
        }
    }

    let mut resp_body = String::new();
    let read_bytes = reader.read_to_string(&mut resp_body)?;
    assert!(read_bytes > 0);
    let val: Value = serde_json::from_str(&resp_body)?;
    Ok((status_code, val))
}

fn http_get(port: u16, path: &str) -> Result<(u16, Value), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let read_status = reader.read_line(&mut status_line)?;
    assert!(read_status > 0);
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("No status")?
        .parse::<u16>()?;

    let mut in_headers = true;
    while in_headers {
        let mut line = String::new();
        let read_line = reader.read_line(&mut line)?;
        assert!(read_line > 0);
        if line == "\r\n" {
            in_headers = false;
        }
    }

    let mut resp_body = String::new();
    let read_bytes = reader.read_to_string(&mut resp_body)?;
    assert!(read_bytes > 0);
    let val: Value = serde_json::from_str(&resp_body)?;
    Ok((status_code, val))
}

fn http_stream_lines(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        ),
    };
    stream.write_all(req.as_bytes())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let read_status = reader.read_line(&mut status_line)?;
    assert!(read_status > 0);
    assert!(status_line.contains("200 OK"));

    let mut in_headers = true;
    while in_headers {
        let mut line = String::new();
        let read_line = reader.read_line(&mut line)?;
        assert!(read_line > 0);
        if line == "\r\n" {
            in_headers = false;
        }
    }

    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        let bytes_read = reader.read_line(&mut line)?;
        if bytes_read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']).to_owned();
        if !trimmed.is_empty() {
            let is_done = trimmed == "data: [DONE]"
                || (path == "/v1/flm/stats" && trimmed.starts_with("data: "));
            lines.push(trimmed);
            if is_done {
                break;
            }
        }
    }
    Ok(lines)
}

#[test]
fn test_wire_snapshot_openai_chat_and_completions() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = SnapshotHarness::start("mock-model")?;

    // 1. Non-streaming /v1/chat/completions wire format
    let chat_body = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.0,
        "stream": false
    })
    .to_string();

    let (status, chat_val) = http_post(harness.port, "/v1/chat/completions", &chat_body)?;
    assert_eq!(status, 200);
    assert!(
        chat_val["id"]
            .as_str()
            .is_some_and(|s| s.starts_with("chatcmpl-"))
    );
    assert_eq!(chat_val["object"], "chat.completion");
    assert!(chat_val["created"].is_number());
    assert_eq!(chat_val["model"], "mock-model");
    assert_eq!(chat_val["choices"][0]["index"], 0);
    assert_eq!(chat_val["choices"][0]["message"]["role"], "assistant");
    assert!(chat_val["choices"][0]["message"]["content"].is_string());
    assert_eq!(chat_val["choices"][0]["finish_reason"], "stop");
    assert!(chat_val["usage"]["prompt_tokens"].is_number());
    assert!(chat_val["usage"]["completion_tokens"].is_number());
    assert!(chat_val["usage"]["total_tokens"].is_number());

    // 2. Non-streaming /v1/completions wire format
    let comp_body = serde_json::json!({
        "model": "mock-model",
        "prompt": "Hello raw completion",
        "max_tokens": 16,
        "stream": false
    })
    .to_string();

    let (c_status, comp_val) = http_post(harness.port, "/v1/completions", &comp_body)?;
    assert_eq!(c_status, 200);
    assert!(
        comp_val["id"]
            .as_str()
            .is_some_and(|s| s.starts_with("cmpl-"))
    );
    assert_eq!(comp_val["object"], "text_completion");
    assert!(comp_val["created"].is_number());
    assert_eq!(comp_val["model"], "mock-model");
    assert_eq!(comp_val["choices"][0]["index"], 0);
    assert!(comp_val["choices"][0]["text"].is_string());
    assert_eq!(comp_val["choices"][0]["finish_reason"], "stop");
    assert!(comp_val["usage"]["total_tokens"].is_number());

    harness.join();
    Ok(())
}

#[test]
fn test_wire_snapshot_openai_streaming_chunks() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = SnapshotHarness::start("mock-model")?;

    let stream_body = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Stream me"}],
        "stream": true
    })
    .to_string();

    let raw_lines = http_stream_lines(
        harness.port,
        "POST",
        "/v1/chat/completions",
        Some(&stream_body),
    )?;
    let mut data_payloads = Vec::new();

    for line in raw_lines {
        if let Some(payload) = line.strip_prefix("data: ") {
            data_payloads.push(payload.trim().to_owned());
        }
    }

    assert!(!data_payloads.is_empty(), "Must receive data payloads");
    assert_eq!(data_payloads.last().map(String::as_str), Some("[DONE]"));

    let first_chunk: Value = serde_json::from_str(&data_payloads[0])?;
    assert!(
        first_chunk["id"]
            .as_str()
            .is_some_and(|s| s.starts_with("chatcmpl-"))
    );
    assert_eq!(first_chunk["object"], "chat.completion.chunk");
    assert!(first_chunk["created"].is_number());
    assert_eq!(first_chunk["model"], "mock-model");
    assert_eq!(first_chunk["choices"][0]["index"], 0);
    assert!(first_chunk["choices"][0]["delta"].is_object());

    harness.join();
    Ok(())
}

#[test]
fn test_wire_snapshot_openai_models() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = SnapshotHarness::start("mock-model")?;

    // 1. GET /v1/models
    let (status, list_val) = http_get(harness.port, "/v1/models")?;
    assert_eq!(status, 200);
    assert_eq!(list_val["object"], "list");
    let models = list_val["data"].as_array().ok_or("data must be array")?;
    assert_ne!(models.as_slice().len(), 0);
    assert_eq!(models[0]["id"], "mock-model");
    assert_eq!(models[0]["object"], "model");
    assert!(models[0]["created"].is_number());
    assert_eq!(models[0]["owned_by"], "flm");

    // 2. GET /v1/models/mock-model
    let (m_status, item_val) = http_get(harness.port, "/v1/models/mock-model")?;
    assert_eq!(m_status, 200);
    assert_eq!(item_val["id"], "mock-model");
    assert_eq!(item_val["object"], "model");
    assert!(item_val["created"].is_number());
    assert_eq!(item_val["owned_by"], "flm");

    harness.join();
    Ok(())
}

#[test]
fn test_wire_snapshot_ollama_endpoints() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = SnapshotHarness::start("mock-model")?;

    // 1. POST /api/chat (non-streaming)
    let chat_req = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": false
    })
    .to_string();
    let (s1, chat_val) = http_post(harness.port, "/api/chat", &chat_req)?;
    assert_eq!(s1, 200);
    assert_eq!(chat_val["model"], "mock-model");
    assert!(chat_val["created_at"].is_string());
    assert_eq!(chat_val["message"]["role"], "assistant");
    assert!(chat_val["message"]["content"].is_string());
    assert_eq!(chat_val["done"], true);
    assert!(chat_val["total_duration"].is_number());

    // 2. POST /api/generate (non-streaming)
    let gen_req = serde_json::json!({
        "model": "mock-model",
        "prompt": "Hello prompt",
        "stream": false
    })
    .to_string();
    let (s2, gen_val) = http_post(harness.port, "/api/generate", &gen_req)?;
    assert_eq!(s2, 200);
    assert_eq!(gen_val["model"], "mock-model");
    assert!(gen_val["created_at"].is_string());
    assert!(gen_val["response"].is_string());
    assert_eq!(gen_val["done"], true);

    // 3. GET /api/tags — the mock has no model directory, so on-disk metadata is typed-absent
    //    (`L84.E.3`): `size`/`digest`/`modified_at` are omitted and `details.format` is empty.
    let (s3, tags_val) = http_get(harness.port, "/api/tags")?;
    assert_eq!(s3, 200);
    let models = tags_val["models"]
        .as_array()
        .ok_or("models array expected")?;
    assert_eq!(models[0]["name"], "mock-model:latest");
    assert!(models[0].get("modified_at").is_none());
    assert!(models[0].get("size").is_none());
    assert!(models[0].get("digest").is_none());
    assert_eq!(models[0]["details"]["format"], "");

    // 4. GET /api/version
    let (s4, ver_val) = http_get(harness.port, "/api/version")?;
    assert_eq!(s4, 200);
    assert!(ver_val["version"].is_string());

    // 5. POST /api/show
    let show_req = serde_json::json!({"name": "mock-model"}).to_string();
    let (s5, show_val) = http_post(harness.port, "/api/show", &show_req)?;
    assert_eq!(s5, 200);
    assert!(show_val["modelfile"].is_string());
    assert!(show_val["parameters"].is_string());
    assert!(show_val["template"].is_string());
    assert!(show_val["system"].is_string());
    assert!(show_val["license"].is_string());
    assert!(show_val["details"]["family"].is_string());

    harness.join();
    Ok(())
}

#[test]
fn test_wire_snapshot_llamacpp_endpoints() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = SnapshotHarness::start("mock-model")?;

    // 1. POST /completion (non-streaming)
    let comp_req = serde_json::json!({
        "prompt": "Test completion",
        "stream": false
    })
    .to_string();
    let (s1, comp_val) = http_post(harness.port, "/completion", &comp_req)?;
    assert_eq!(s1, 200);
    assert!(comp_val["content"].is_string());
    assert_eq!(comp_val["stop"], true);
    assert!(comp_val["generation_settings"].is_object());
    assert!(comp_val["timings"].is_object());
    assert!(comp_val["tokens_evaluated"].is_number());
    assert!(comp_val["tokens_predicted"].is_number());

    // 2. GET /props
    let (s2, props_val) = http_get(harness.port, "/props")?;
    assert_eq!(s2, 200);
    assert!(props_val["default_generation_settings"].is_object());
    assert_eq!(props_val["total_slots"], 1);

    // 3. POST /tokenize
    let tok_req = serde_json::json!({"content": "Hello llama"}).to_string();
    let (s3, tok_val) = http_post(harness.port, "/tokenize", &tok_req)?;
    assert_eq!(s3, 200);
    assert!(tok_val["tokens"].is_array());

    // 4. POST /detokenize
    let detok_req = serde_json::json!({"tokens": [1, 2, 3]}).to_string();
    let (s4, detok_val) = http_post(harness.port, "/detokenize", &detok_req)?;
    assert_eq!(s4, 200);
    assert!(detok_val["content"].is_string());

    // 5. GET /slots
    let (s5, slots_val) = http_get(harness.port, "/slots")?;
    assert_eq!(s5, 200);
    assert!(slots_val.is_array());
    assert_eq!(slots_val[0]["id"], 0);

    harness.join();
    Ok(())
}

#[test]
fn test_wire_snapshot_native_endpoints() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = SnapshotHarness::start("mock-model")?;

    // 1. GET /v1/flm/capabilities
    let (s1, caps_val) = http_get(harness.port, "/v1/flm/capabilities")?;
    assert_eq!(s1, 200);
    assert!(caps_val["supports_reasoning"].is_boolean());
    assert!(caps_val["supports_tools"].is_boolean());
    assert!(caps_val["max_context_length"].is_number() || caps_val["max_context_length"].is_null());
    assert!(caps_val["device"]["device_name"].is_string());
    assert!(caps_val["device"]["platform"].is_string());
    assert!(caps_val["device"]["execution_path"].is_string());
    assert!(caps_val["device"]["unified_memory"].is_boolean());

    // 2. GET /v1/flm/stats (SSE)
    let stats_lines = http_stream_lines(harness.port, "GET", "/v1/flm/stats", None)?;
    assert_ne!(stats_lines.len(), 0);
    assert!(
        stats_lines
            .iter()
            .any(|l| l.starts_with("event: stats") || l.starts_with("data: "))
    );

    // 3. GET /healthz & GET /readyz
    let (s_health, health_val) = http_get(harness.port, "/healthz")?;
    assert_eq!(s_health, 200);
    assert_eq!(health_val["status"], "ok");

    let (s_ready, ready_val) = http_get(harness.port, "/readyz")?;
    assert_eq!(s_ready, 200);
    assert_eq!(ready_val["status"], "ready");

    harness.join();
    Ok(())
}

#[test]
fn test_wire_snapshot_tool_call_streaming_delta() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = SnapshotHarness::start("mock-model")?;

    let tool_body = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "What is the weather?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    }
                }
            }
        }],
        "stream": true
    })
    .to_string();

    let raw_lines = http_stream_lines(
        harness.port,
        "POST",
        "/v1/chat/completions",
        Some(&tool_body),
    )?;
    let mut chunks = Vec::new();

    for line in raw_lines {
        if let Some(payload) = line.strip_prefix("data: ") {
            let trimmed = payload.trim();
            if trimmed != "[DONE]" {
                let chunk: Value = serde_json::from_str(trimmed)?;
                chunks.push(chunk);
            }
        }
    }

    assert!(!chunks.is_empty(), "Must receive streaming chunks");
    for chunk in &chunks {
        assert!(
            chunk["id"]
                .as_str()
                .is_some_and(|s| s.starts_with("chatcmpl-"))
        );
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert!(chunk["choices"].is_array());
        assert_eq!(chunk["choices"][0]["index"], 0);
        assert!(chunk["choices"][0]["delta"].is_object());
    }

    harness.join();
    Ok(())
}

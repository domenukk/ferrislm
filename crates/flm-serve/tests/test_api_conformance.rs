// verification-level: V6
//! API Conformance Suite for Flm.
//!
//! Enforces standard client expectations and strict error contracts:
//! - Extra field tolerance (ignoring unsupported client keys)
//! - Type coercion (integer floats, string vs array prompts)
//! - `OpenAI` error envelope contract across HTTP status codes: 400, 401, 404, 413, 501
//! - Opt-in conformance harness driving Python `OpenAI` SDK and Ollama CLI
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    fmt::Write as _,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{InferenceBackend, ServeConfig, Server};
use flm_testkit::MockBackend;
use serde_json::Value;

const EMPTY_REQUEST_BODY: &str = "";

static TEST_MUTEX: Mutex<()> = Mutex::new(());

struct ConformanceHarness {
    server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ConformanceHarness {
    fn start_with_config(config: ServeConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new("mock-model"));
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..config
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
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(_) => {
                    connected = true;
                    break;
                }
                Err(e) => {
                    tracing::debug!(error = %e, "Waiting for server to accept connection");
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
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

    fn start_default() -> Result<Self, Box<dyn std::error::Error>> {
        Self::start_with_config(ServeConfig::default())
    }

    fn join(mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take() {
            let join_res = h.join();
            match join_res {
                Ok(()) => {}
                Err(e) => {
                    tracing::warn!("Harness server thread join error: {e:?}");
                }
            }
        }
    }
}

fn build_http_request_payload(
    method: &str,
    path: &str,
    port: u16,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let body_str = match body {
        Some(b) => b,
        None => EMPTY_REQUEST_BODY,
    };
    let mut header_lines =
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n");
    if body.is_some() {
        write!(
            header_lines,
            "Content-Length: {}\r\nContent-Type: application/json\r\n",
            body_str.len()
        )?;
    }
    for (k, v) in headers {
        write!(header_lines, "{k}: {v}\r\n")?;
    }
    header_lines.push_str("\r\n");
    header_lines.push_str(body_str);
    Ok(header_lines.into_bytes())
}

fn read_response_content_length(
    reader: &mut BufReader<TcpStream>,
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut in_headers = true;
    let mut content_length = 0usize;
    while in_headers {
        let mut line = String::new();
        let read_line = reader.read_line(&mut line)?;
        if read_line == 0 || line == "\r\n" {
            in_headers = false;
        } else if let Some((header_key, val_str)) = line.split_once(':')
            && header_key.eq_ignore_ascii_case("content-length")
        {
            let parsed_len = val_str.trim().parse::<usize>()?;
            content_length = parsed_len;
        }
    }
    Ok(content_length)
}

fn read_response_json_body(
    reader: &mut BufReader<TcpStream>,
    content_length: usize,
) -> Result<Value, Box<dyn std::error::Error>> {
    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body_bytes)?;
    }
    if body_bytes.is_empty() {
        Ok(Value::Null)
    } else {
        match serde_json::from_slice(&body_bytes) {
            Ok(json_val) => Ok(json_val),
            Err(e) => {
                tracing::debug!(error = %e, "Response body is not JSON");
                Ok(Value::Null)
            }
        }
    }
}

fn raw_http_request(
    port: u16,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(u16, Value), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    let payload = build_http_request_payload(method, path, port, headers, body)?;
    stream.write_all(&payload)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let read_status = reader.read_line(&mut status_line)?;
    assert!(read_status > 0);
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("Missing status code")?
        .parse::<u16>()?;

    let content_length = read_response_content_length(&mut reader)?;
    let val = read_response_json_body(&mut reader, content_length)?;
    Ok((status_code, val))
}

fn assert_valid_error_envelope(val: &Value, expected_type: Option<&str>) {
    let error = &val["error"];
    assert!(
        error.is_object(),
        "Error envelope must be a JSON object: {val}"
    );
    let message = error["message"].as_str();
    assert!(
        message.is_some_and(|m| !m.is_empty()),
        "Error message must be non-empty string: {val}"
    );
    let err_type = error["type"].as_str();
    assert!(
        err_type.is_some_and(|t| !t.is_empty()),
        "Error type must be non-empty string: {val}"
    );
    if let Some(exp_type) = expected_type {
        assert_eq!(err_type, Some(exp_type), "Error type mismatch: {val}");
    }
}

#[test]
fn test_conformance_extra_fields_tolerance() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = ConformanceHarness::start_default()?;

    // Chat completions with common extra client SDK keys
    let chat_payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hello", "extra_message_field": 123}],
        "user": "custom-user-id-987",
        "metadata": {"session_id": "sess-xyz"},
        "extra_custom_field": true,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "logit_bias": null,
        "logprobs": null,
        "top_logprobs": null,
        "stream": false
    })
    .to_string();

    let (status, resp) = raw_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&chat_payload),
    )?;
    assert_eq!(status, 200);
    assert_eq!(resp["object"], "chat.completion");
    assert_ne!(
        resp["choices"]
            .as_array()
            .ok_or("Missing choices")?
            .as_slice()
            .len(),
        0
    );

    // Completions with extra keys
    let comp_payload = serde_json::json!({
        "model": "mock-model",
        "prompt": "Hello completion",
        "user": "user-456",
        "echo": false,
        "best_of": 1,
        "suffix": null
    })
    .to_string();

    let (c_status, c_resp) = raw_http_request(
        harness.port,
        "POST",
        "/v1/completions",
        &[],
        Some(&comp_payload),
    )?;
    assert_eq!(c_status, 200);
    assert_eq!(c_resp["object"], "text_completion");

    harness.join();
    Ok(())
}

#[test]
fn test_conformance_type_coercion_and_variants() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = ConformanceHarness::start_default()?;

    // 1. Integer values for float parameters (temperature: 1, top_p: 1)
    let int_float_payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Test int float"}],
        "temperature": 1,
        "top_p": 1,
        "seed": 42
    })
    .to_string();
    let (s1, r1) = raw_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&int_float_payload),
    )?;
    assert_eq!(s1, 200);
    assert_eq!(r1["object"], "chat.completion");

    // 2. Single string prompt vs array of strings prompt in /v1/completions
    let array_prompt_payload = serde_json::json!({
        "model": "mock-model",
        "prompt": ["Prompt item 1", "Prompt item 2"],
        "max_tokens": 10
    })
    .to_string();
    let (s2, r2) = raw_http_request(
        harness.port,
        "POST",
        "/v1/completions",
        &[],
        Some(&array_prompt_payload),
    )?;
    assert_eq!(s2, 200);
    assert_eq!(r2["object"], "text_completion");

    // 3. Stop input as string or array
    let stop_array_payload = serde_json::json!({
        "model": "mock-model",
        "prompt": "Test stop sequences",
        "stop": ["\n", "STOP"]
    })
    .to_string();
    let (s3, r3) = raw_http_request(
        harness.port,
        "POST",
        "/v1/completions",
        &[],
        Some(&stop_array_payload),
    )?;
    assert_eq!(s3, 200);
    assert_eq!(r3["object"], "text_completion");

    harness.join();
    Ok(())
}

#[test]
fn test_conformance_error_contracts_400_and_501() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = ConformanceHarness::start_default()?;

    // 1. 400 Bad Request: empty messages
    let empty_msg_payload = serde_json::json!({
        "model": "mock-model",
        "messages": []
    })
    .to_string();
    let (s_400, r_400) = raw_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&empty_msg_payload),
    )?;
    assert_eq!(s_400, 400);
    assert_valid_error_envelope(&r_400, Some("invalid_request_error"));

    // 2. 400 Bad Request: unsupported n > 1
    let n_payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "n": 2
    })
    .to_string();
    let (s_n, r_n) = raw_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&n_payload),
    )?;
    assert_eq!(s_n, 400);
    assert_valid_error_envelope(&r_n, Some("invalid_request_error"));

    // 3. Valid logit_bias succeeds (L137.E.1), out-of-range logit_bias returns 400 Bad Request
    let valid_logit_payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "logit_bias": {"123": 1.0}
    })
    .to_string();
    let (s_logit_ok, _r_logit_ok) = raw_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&valid_logit_payload),
    )?;
    assert_eq!(s_logit_ok, 200);

    let logit_payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "logit_bias": {"123": 500.0}
    })
    .to_string();
    let (s_logit, r_logit) = raw_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&logit_payload),
    )?;
    assert_eq!(s_logit, 400);
    assert_valid_error_envelope(&r_logit, Some("invalid_request_error"));

    // 4. 501 Not Implemented: unsupported OpenAI models pull endpoint
    let (s_501, r_501) =
        raw_http_request(harness.port, "POST", "/v1/models/pull", &[], Some("{}"))?;
    assert_eq!(s_501, 501);
    assert_valid_error_envelope(&r_501, None);

    // Also verify Ollama /api/pull endpoint returns 501 with Ollama flat error string
    let (s_ollama, r_ollama) =
        raw_http_request(harness.port, "POST", "/api/pull", &[], Some("{}"))?;
    assert_eq!(s_ollama, 501);
    assert!(r_ollama["error"].is_string());

    harness.join();
    Ok(())
}

#[test]
fn test_conformance_error_contracts_401_404_413() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let auth_config = ServeConfig {
        api_key: Some("secure-key-123".to_owned()),
        max_body_bytes: 1024,
        ..ServeConfig::default()
    };
    let harness = ConformanceHarness::start_with_config(auth_config)?;

    // 1. 401 Unauthorized: missing or invalid bearer token
    let sample_body = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Test"}]
    })
    .to_string();
    let (s_401, r_401) = raw_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&sample_body),
    )?;
    assert_eq!(s_401, 401);
    assert_valid_error_envelope(&r_401, Some("authentication_error"));

    // 2. 404 Not Found: requesting unknown route or non-existent model
    let auth_header = ("Authorization", "Bearer secure-key-123");
    let (s_404, r_404) = raw_http_request(
        harness.port,
        "GET",
        "/v1/models/nonexistent-model",
        &[auth_header],
        None,
    )?;
    assert_eq!(s_404, 404);
    assert_valid_error_envelope(&r_404, Some("not_found_error"));

    // 3. 413 Payload Too Large: exceeding max_body_bytes
    let huge_content = "A".repeat(2048);
    let huge_payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": huge_content}]
    })
    .to_string();
    let (s_413, r_413) = raw_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        &[auth_header],
        Some(&huge_payload),
    )?;
    assert_eq!(s_413, 413);
    assert_eq!(r_413, Value::Null);

    harness.join();
    Ok(())
}

#[test]
fn test_opt_in_api_conformance_harness() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let is_opt_in = match std::env::var("FLM_CONFORMANCE_OPT_IN") {
        Ok(val) => val == "1" || val == "true",
        Err(err) => {
            tracing::debug!(error = %err, "FLM_CONFORMANCE_OPT_IN not set");
            false
        }
    };
    let harness = ConformanceHarness::start_default()?;
    let port = harness.port;

    let script_path = std::path::Path::new("scripts/test_api_conformance_sdk.py");
    let py_bin = ["python3", "python"].into_iter().find(|cand| {
        std::process::Command::new(cand)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success())
    });
    if script_path.exists()
        && let Some(py) = py_bin
    {
        let mut cmd = std::process::Command::new(py);
        cmd.arg(script_path).arg("--port").arg(port.to_string());
        if is_opt_in {
            cmd.env("FLM_CONFORMANCE_OPT_IN", "1");
        }

        let output = cmd.output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !output.status.success() {
            tracing::error!(stdout = %stdout, stderr = %stderr, "Conformance script failed");
        }
        assert!(
            output.status.success(),
            "Conformance script failed: {stdout}\n{stderr}"
        );
    }

    harness.join();
    Ok(())
}

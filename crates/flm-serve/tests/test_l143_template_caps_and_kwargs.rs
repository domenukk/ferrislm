// verification-level: V5
//! Acceptance tests for `TODO L143.A.2`: Template capabilities and kwargs with `md-tmpl`.
//!
//! Verifies:
//! 1. `tools` request sent against a template that does not support tools returns 400 with a descriptive error.
//! 2. `tools` request sent against a template that supports tools succeeds (HTTP 200).
//! 3. Unknown `chat_template_kwargs` returns 400 naming the unsupported kwarg.
//! 4. Valid `chat_template_kwargs` (e.g. `enable_thinking`) succeeds (HTTP 200).
//! 5. Gate R: skipping the tools capability check allows an incapable template to proceed, violating validation.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{
    ChatCompletionRequest, ChatCompletionResponse, ChatCompletionTool, FunctionDefinition,
    IncomingChatMessage, ServeConfig, Server,
};
use flm_testkit::{MockBackend, MockScript};
use flm_tokenizer::chat_template::ChatTemplateStyle;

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

fn read_response_headers<R: BufRead>(
    reader: &mut R,
) -> Result<(String, Option<usize>, bool), Box<dyn std::error::Error>> {
    let mut headers = String::new();
    let mut content_length = None;
    let mut is_chunked = false;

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
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            is_chunked = true;
        }
        headers.push_str(&line);
    }
    Ok((headers, content_length, is_chunked))
}

fn read_response_body<R: BufRead>(
    reader: &mut R,
    content_length: Option<usize>,
    is_chunked: bool,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut body_str = String::new();
    if is_chunked {
        loop {
            let mut size_line = String::new();
            reader.read_line(&mut size_line)?;
            let size_str = size_line.trim();
            if size_str.is_empty() {
                continue;
            }
            let chunk_size = usize::from_str_radix(size_str, 16)?;
            if chunk_size == 0 {
                break;
            }
            let mut chunk_buf = vec![0u8; chunk_size];
            reader.read_exact(&mut chunk_buf)?;
            body_str.push_str(&String::from_utf8_lossy(&chunk_buf));
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf)?;
        }
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        body_str = String::from_utf8_lossy(&buf).into_owned();
    } else {
        reader.read_to_string(&mut body_str)?;
    }
    Ok(body_str)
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

    let (headers, content_length, is_chunked) = read_response_headers(&mut reader)?;
    let body_str = read_response_body(&mut reader, content_length, is_chunked)?;

    Ok((status_code, headers, body_str))
}

fn sample_tools() -> Vec<ChatCompletionTool> {
    vec![ChatCompletionTool {
        tool_type: "function".to_owned(),
        function: FunctionDefinition {
            name: "get_current_weather".to_owned(),
            description: Some("Get current weather in a given location".to_owned()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "location": { "type": "string" }
                },
                "required": ["location"]
            })),
            strict: None,
        },
    }]
}

#[test]
fn test_tools_on_incapable_template_returns_400() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let script = MockScript::builder()
        .emit_text("Assistant response")
        .emit_done("stop")
        .build();
    let backend = MockBackend::from_script("gemma-model", script)
        .with_chat_template_style(ChatTemplateStyle::Gemma4);

    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req = serde_json::json!({
        "model": "gemma-model",
        "messages": [{"role": "user", "content": "What is the weather?"}],
        "tools": sample_tools(),
    });

    let (status, _headers, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req.to_string())?;

    assert_eq!(
        status, 400,
        "Expected HTTP 400 for tools on incapable template, got: {status}, body: {body}"
    );
    let err_json: serde_json::Value = serde_json::from_str(&body)?;
    let error_msg = err_json["error"]["message"]
        .as_str()
        .ok_or("Expected error message in response")?;

    assert!(
        error_msg.contains("Template does not support tools"),
        "Expected error message to mention 'Template does not support tools', got: {error_msg}"
    );

    Ok(())
}

#[test]
fn test_tools_on_capable_template_succeeds() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let script = MockScript::builder()
        .emit_text("Weather is sunny.")
        .emit_done("stop")
        .build();
    let backend = MockBackend::from_script("bailing-model", script)
        .with_chat_template_style(ChatTemplateStyle::Bailing);

    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req = serde_json::json!({
        "model": "bailing-model",
        "messages": [{"role": "user", "content": "What is the weather?"}],
        "tools": sample_tools(),
    });

    let (status, _headers, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req.to_string())?;

    assert_eq!(
        status, 200,
        "Expected HTTP 200 for tools on capable template, got: {status}, body: {body}"
    );
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(resp.model, "bailing-model");
    assert!(!resp.choices.is_empty());

    Ok(())
}

#[test]
fn test_unknown_chat_template_kwargs_returns_400() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let script = MockScript::builder()
        .emit_text("Assistant response")
        .emit_done("stop")
        .build();
    let backend = MockBackend::from_script("test-model", script)
        .with_chat_template_style(ChatTemplateStyle::Bailing);

    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req = serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "chat_template_kwargs": {
            "unsupported_custom_arg": "value_123"
        }
    });

    let (status, _headers, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req.to_string())?;

    assert_eq!(
        status, 400,
        "Expected HTTP 400 for unknown chat_template_kwargs, got: {status}, body: {body}"
    );
    let err_json: serde_json::Value = serde_json::from_str(&body)?;
    let error_msg = err_json["error"]["message"]
        .as_str()
        .ok_or("Expected error message in response")?;

    assert!(
        error_msg.contains("unsupported_custom_arg"),
        "Expected error message to name the unsupported kwarg 'unsupported_custom_arg', got: {error_msg}"
    );

    Ok(())
}

#[test]
fn test_supported_chat_template_kwargs_succeeds() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let script = MockScript::builder()
        .emit_text("Thinking answer.")
        .emit_done("stop")
        .build();
    let backend = MockBackend::from_script("bailing-model", script)
        .with_chat_template_style(ChatTemplateStyle::Bailing);

    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req = serde_json::json!({
        "model": "bailing-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "chat_template_kwargs": {
            "enable_thinking": true
        }
    });

    let (status, _headers, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req.to_string())?;

    assert_eq!(
        status, 200,
        "Expected HTTP 200 for valid chat_template_kwargs, got: {status}, body: {body}"
    );
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert!(!resp.choices.is_empty());

    Ok(())
}

#[test]
fn test_gate_r_skipping_tools_check_premise() {
    let backend =
        MockBackend::new("gemma-model").with_chat_template_style(ChatTemplateStyle::Gemma4);

    let req = ChatCompletionRequest {
        messages: vec![IncomingChatMessage::user("Hi")],
        tools: Some(sample_tools()),
        ..Default::default()
    };

    // Gate R: Validation MUST fail for incapable template with tools requested
    let res =
        flm_serve::api::completion_validate::validate_chat_template_caps_and_kwargs(&req, &backend);
    assert!(
        res.is_err(),
        "Gate R: skipping tools check would allow incapable template to proceed"
    );
    let err = res.unwrap_err();
    assert_eq!(err.status_code(), http::StatusCode::BAD_REQUEST);
    assert!(err.to_string().contains("Template does not support tools"));
}

#[test]
fn test_template_caps_table_per_golden_template() -> Result<(), Box<dyn std::error::Error>> {
    use flm_tokenizer::chat_template::MdTmplChatTemplate;

    let bailing = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let caps_bailing = bailing.compute_caps();
    assert!(caps_bailing.supports_system_role());
    assert!(caps_bailing.supports_tools());
    assert!(caps_bailing.supports_tool_calls());
    assert!(caps_bailing.supports_parallel_tool_calls());
    assert!(caps_bailing.supports_typed_content_parts());
    assert!(caps_bailing.supports_reasoning());

    let gemma = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Gemma4)?;
    let caps_gemma = gemma.compute_caps();
    assert!(
        !caps_gemma.supports_tools(),
        "Gemma4 template must not claim tools support"
    );

    let chatml = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::ChatMl)?;
    let caps_chatml = chatml.compute_caps();
    assert!(caps_chatml.supports_system_role());
    assert!(caps_chatml.supports_tools());
    assert!(caps_chatml.supports_tool_calls());
    assert!(caps_chatml.supports_parallel_tool_calls());
    assert!(caps_chatml.supports_typed_content_parts());

    Ok(())
}

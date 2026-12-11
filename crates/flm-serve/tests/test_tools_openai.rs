// verification-level: V5
//! Integration tests for OpenAI-compatible tool calling endpoints.
//!
//! Enforces `docs/design/serve.md` §16.5 and TODO L14.8:
//! - Request plumbing for `tools`, `tool_choice`, `parallel_tool_calls`
//! - Non-streaming tool calls with `finish_reason: "tool_calls"`
//! - Streaming SSE `delta.tool_calls` with stable indices and `finish_reason: "tool_calls"`
//! - `tool_choice: "none"` disables schema injection and treats output as text
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{
    ChatCompletionChunk, ChatCompletionResponse, ChatCompletionTool, FunctionDefinition,
    ServeConfig, Server,
};
use flm_testkit::{MockBackend, MockScript};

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

fn sample_weather_tools() -> Vec<ChatCompletionTool> {
    vec![ChatCompletionTool {
        tool_type: "function".to_owned(),
        function: FunctionDefinition {
            name: "get_weather".to_owned(),
            description: Some("Get the current weather for a city".to_owned()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string", "description": "City name" }
                },
                "required": ["city"]
            })),
            strict: None,
        },
    }]
}

#[test]
fn test_openai_tools_non_streaming_single() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let script = MockScript::builder()
        .emit_text("<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}</tool_call>")
        .emit_done("tool_calls")
        .build();
    let backend = MockBackend::from_script("flm-tool-model", script);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req_body = serde_json::json!({
        "model": "flm-tool-model",
        "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
        "tools": sample_weather_tools(),
        "stream": false
    });

    let (status, headers, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req_body.to_string())?;
    assert_ne!(headers, "");
    assert_eq!(status, 200);
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(resp.choices.len(), 1);
    assert_eq!(
        resp.choices[0].finish_reason,
        flm_serve::api::dto::FinishReason::ToolCalls
    );

    let tool_calls = resp.choices[0]
        .message
        .tool_calls
        .as_ref()
        .expect("expected tool_calls in message");
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].tool_type, "function");
    assert_eq!(tool_calls[0].function.name, "get_weather");

    let args: serde_json::Value = serde_json::from_str(&tool_calls[0].function.arguments)?;
    assert_eq!(args["city"], "Oslo");

    Ok(())
}

#[test]
fn test_openai_tools_non_streaming_parallel_and_disabled() -> Result<(), Box<dyn std::error::Error>>
{
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let dual_call_text = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}</tool_call><tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Bergen\"}}</tool_call>";
    let script = MockScript::builder()
        .emit_text(dual_call_text)
        .emit_done("tool_calls")
        .build();
    let backend = MockBackend::from_script("flm-tool-model", script);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    // 1. Parallel enabled (default)
    let req_body_parallel = serde_json::json!({
        "model": "flm-tool-model",
        "messages": [{"role": "user", "content": "Weather in Oslo and Bergen?"}],
        "tools": sample_weather_tools(),
        "parallel_tool_calls": true,
        "stream": false
    });

    let (status, headers, body) = http_post_json(
        harness.port,
        "/v1/chat/completions",
        &req_body_parallel.to_string(),
    )?;
    assert_ne!(headers, "");
    assert_eq!(status, 200);
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(
        resp.choices[0].finish_reason,
        flm_serve::api::dto::FinishReason::ToolCalls
    );
    assert_eq!(
        resp.choices[0].message.tool_calls.as_ref().unwrap().len(),
        2
    );

    // 2. Parallel disabled -> truncated to 1 tool call
    let req_body_no_parallel = serde_json::json!({
        "model": "flm-tool-model",
        "messages": [{"role": "user", "content": "Weather in Oslo and Bergen?"}],
        "tools": sample_weather_tools(),
        "parallel_tool_calls": false,
        "stream": false
    });

    let (status2, headers2, body2) = http_post_json(
        harness.port,
        "/v1/chat/completions",
        &req_body_no_parallel.to_string(),
    )?;
    assert_ne!(headers2, "");
    assert_eq!(status2, 200);
    let resp2: ChatCompletionResponse = serde_json::from_str(&body2)?;
    assert_eq!(
        resp2.choices[0].finish_reason,
        flm_serve::api::dto::FinishReason::ToolCalls
    );
    assert_eq!(
        resp2.choices[0].message.tool_calls.as_ref().unwrap().len(),
        1
    );

    Ok(())
}

#[test]
fn test_openai_tools_tool_choice_none() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let output_text = "I cannot call tools directly.";
    let script = MockScript::builder()
        .emit_text(output_text)
        .emit_done("stop")
        .build();
    let backend = MockBackend::from_script("flm-tool-model", script);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req_body = serde_json::json!({
        "model": "flm-tool-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": sample_weather_tools(),
        "tool_choice": "none",
        "stream": false
    });

    let (status, headers, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req_body.to_string())?;
    assert_ne!(headers, "");
    assert_eq!(status, 200);
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(
        resp.choices[0].finish_reason,
        flm_serve::api::dto::FinishReason::Stop
    );
    assert!(resp.choices[0].message.tool_calls.is_none());
    assert_eq!(
        resp.choices[0].message.content.as_deref(),
        Some(output_text)
    );

    Ok(())
}

struct StreamToolCheck {
    found_initial_assistant: bool,
    found_tool_call_delta: bool,
    found_terminal_finish: bool,
    combined_args: String,
}

fn inspect_tool_sse_stream(body: &str) -> StreamToolCheck {
    let mut check = StreamToolCheck {
        found_initial_assistant: false,
        found_tool_call_delta: false,
        found_terminal_finish: false,
        combined_args: String::new(),
    };

    for line in body.lines() {
        if let Some(json_str) = line.strip_prefix("data: ") {
            if json_str.trim() == "[DONE]" {
                continue;
            }
            let Ok(chunk) = serde_json::from_str::<ChatCompletionChunk>(json_str) else {
                continue;
            };
            if let Some(choice) = chunk.choices.first() {
                if choice.delta.role == Some(flm_serve::Role::Assistant) {
                    check.found_initial_assistant = true;
                }
                if let Some(tc) = &choice.delta.tool_calls
                    && let Some(first) = tc.first()
                {
                    assert_eq!(first.index, 0);
                    if let Some(func) = &first.function {
                        if func.name.as_deref() == Some("get_weather") {
                            check.found_tool_call_delta = true;
                        }
                        if let Some(arg_part) = &func.arguments {
                            check.combined_args.push_str(arg_part);
                        }
                    }
                }
                if choice.finish_reason == Some(flm_serve::FinishReason::ToolCalls) {
                    check.found_terminal_finish = true;
                }
            }
        }
    }
    check
}

#[test]
fn test_openai_tools_streaming_sse() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let script = MockScript::builder()
        .emit_text("<tool_call>")
        .emit_text("{\"name\": \"get_weather\"")
        .emit_text(", \"arguments\": {\"city\": \"Oslo\"}}")
        .emit_text("</tool_call>")
        .emit_done("tool_calls")
        .build();
    let backend = MockBackend::from_script("flm-tool-model", script);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req_body = serde_json::json!({
        "model": "flm-tool-model",
        "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
        "tools": sample_weather_tools(),
        "stream": true
    });

    let (status, headers, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req_body.to_string())?;
    assert_ne!(headers, "");
    assert_eq!(status, 200);
    assert!(body.contains("data: [DONE]"));

    let check = inspect_tool_sse_stream(&body);
    assert!(
        check.found_initial_assistant,
        "expected initial assistant role chunk"
    );
    assert!(check.found_tool_call_delta, "expected tool call name delta");
    assert!(
        check.found_terminal_finish,
        "expected terminal finish_reason: tool_calls"
    );

    let parsed_args: serde_json::Value =
        serde_json::from_str(&check.combined_args).unwrap_or_else(|err| {
            panic!(
                "failed to parse accumulated args (error: {err}): {}",
                check.combined_args
            )
        });
    assert_eq!(parsed_args["city"], "Oslo");

    Ok(())
}

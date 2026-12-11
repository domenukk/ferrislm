// verification-level: V5
//! Integration and unit tests for `<think>` tag stripping and `reasoning_content` extraction.
//!
//! Enforces `docs/design/serve.md` §16.5 and TODO L13.23:
//! - Non-streaming `/v1/chat/completions` extracts `<think>...</think>` into `reasoning_content`.
//! - No `<think>` tags leak into `message.content` when tools are enabled or disabled.
//! - Wire payload serialization omits `reasoning_content` when absent.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{
    ChatCompletionResponse, ChatCompletionTool, FunctionDefinition, ServeConfig, Server,
    extract_thinking_tags,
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
                tracing::trace!("Server thread exited: {e}");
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
        if let Some(h) = self.handle.take() {
            match h.join() {
                Ok(()) => {}
                Err(e) => tracing::trace!("join server thread failed: {e:?}"),
            }
        }
    }
}

fn http_post_json(
    port: u16,
    path: &str,
    body: &str,
) -> Result<(u16, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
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
        .ok_or("No status code")?
        .parse::<u16>()?;

    let mut content_length = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if line.to_ascii_lowercase().starts_with("content-length:")
            && let Some(val) = line.split(':').nth(1)
        {
            content_length = val.trim().parse::<usize>().ok();
        }
    }

    let body_len = match content_length.as_ref() {
        Some(&val) => val,
        None => 0,
    };
    let mut body_buf = vec![0u8; body_len];
    std::io::Read::read_exact(&mut reader, &mut body_buf)?;
    Ok((status_code, String::from_utf8(body_buf)?))
}

#[test]
fn test_unit_extract_thinking_tags() {
    // 1. Plain text with no think tags
    let (r1, c1) = extract_thinking_tags("Hello world");
    assert_eq!(r1, None);
    assert_eq!(c1, "Hello world");

    // 2. Simple think tag
    let (r2, c2) = extract_thinking_tags("<think>Let me ponder this.</think>The answer is 42.");
    assert_eq!(r2.as_deref(), Some("Let me ponder this."));
    assert_eq!(c2, "The answer is 42.");

    // 3. Think tag with whitespace and newlines
    let (r3, c3) =
        extract_thinking_tags("\n<think>\nLine 1\nLine 2\n</think>\n\nFinal response text");
    assert_eq!(r3.as_deref(), Some("Line 1\nLine 2"));
    assert_eq!(c3, "Final response text");

    // 4. Empty think tag
    let (r4, c4) = extract_thinking_tags("<think></think>Direct text");
    assert_eq!(r4, None);
    assert_eq!(c4, "Direct text");

    // 5. Unclosed think tag
    let (r5, c5) = extract_thinking_tags("<think>Still reasoning when cut off");
    assert_eq!(r5.as_deref(), Some("Still reasoning when cut off"));
    assert_eq!(c5, "");
}

#[test]
fn test_non_streaming_chat_completion_strips_think_tags_tools_disabled()
-> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let canned = "\n<think>\nStep 1: 2 + 2 = 4\nStep 2: double it = 8\n</think>\n\nThe calculated result is 8.";
    let backend = MockBackend::with_responses("flm-think-model", vec![canned.to_owned()]);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req_body = serde_json::json!({
        "model": "flm-think-model",
        "messages": [{"role": "user", "content": "What is (2 + 2) * 2?"}],
        "stream": false,
        "enable_thinking": true
    });

    let (status, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req_body.to_string())?;
    assert_eq!(status, 200);

    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(resp.choices.len(), 1);
    let choice = &resp.choices[0];
    assert_eq!(
        choice.message.reasoning_content.as_deref(),
        Some("Step 1: 2 + 2 = 4\nStep 2: double it = 8")
    );
    let content = choice.message.content.as_ref().expect("expected content");
    assert_eq!(content, "The calculated result is 8.");
    assert!(!content.contains("<think>"));
    assert!(!content.contains("</think>"));

    let raw_val: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(
        raw_val["choices"][0]["message"]["reasoning_content"],
        "Step 1: 2 + 2 = 4\nStep 2: double it = 8"
    );
    assert_eq!(
        raw_val["choices"][0]["message"]["content"],
        "The calculated result is 8."
    );
    Ok(())
}

#[test]
fn test_non_streaming_chat_completion_strips_think_tags_tools_enabled()
-> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let canned = concat!(
        "<think>\nNeed to check current temperature in London\n</think>\n",
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"London\"}}</tool_call>"
    );
    let backend = MockBackend::with_responses("flm-think-model", vec![canned.to_owned()]);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let tools = vec![ChatCompletionTool {
        tool_type: "function".to_owned(),
        function: FunctionDefinition {
            name: "get_weather".to_owned(),
            description: Some("Get weather".to_owned()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            })),
            strict: None,
        },
    }];

    let req_body = serde_json::json!({
        "model": "flm-think-model",
        "messages": [{"role": "user", "content": "Weather in London?"}],
        "tools": tools,
        "stream": false,
        "enable_thinking": true
    });

    let (status, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req_body.to_string())?;
    assert_eq!(status, 200);

    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    let choice = &resp.choices[0];

    assert_eq!(
        choice.finish_reason,
        flm_serve::api::dto::FinishReason::ToolCalls
    );
    assert_eq!(
        choice.message.reasoning_content.as_deref(),
        Some("Need to check current temperature in London")
    );
    assert!(choice.message.content.is_none());

    let tool_calls = choice.message.tool_calls.as_ref().expect("tool calls");
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].function.name, "get_weather");

    let raw_val: serde_json::Value = serde_json::from_str(&body)?;
    assert!(raw_val["choices"][0]["message"].get("content").is_none());
    assert_eq!(
        raw_val["choices"][0]["message"]["reasoning_content"],
        "Need to check current temperature in London"
    );

    Ok(())
}

#[test]
fn test_non_streaming_chat_completion_without_think_tags() -> Result<(), Box<dyn std::error::Error>>
{
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let backend = MockBackend::with_responses(
        "flm-plain-model",
        vec!["Just plain output text.".to_owned()],
    );
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let req_body = serde_json::json!({
        "model": "flm-plain-model",
        "messages": [{"role": "user", "content": "Say hello"}],
        "stream": false
    });

    let (status, body) =
        http_post_json(harness.port, "/v1/chat/completions", &req_body.to_string())?;
    assert_eq!(status, 200);

    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    assert_eq!(resp.choices[0].message.reasoning_content, None);
    assert_eq!(
        resp.choices[0].message.content.as_deref(),
        Some("Just plain output text.")
    );

    let raw_val: serde_json::Value = serde_json::from_str(&body)?;
    assert!(
        raw_val["choices"][0]["message"]
            .get("reasoning_content")
            .is_none()
    );

    Ok(())
}

// verification-level: V5
//! Integration tests for `L106.A.1`: Unified Streaming `<think>` FSM, Prefilled Prompt
//! Detection & Tag-Prefix Holdback across `/v1/chat/completions` and `/api/chat`.
//!
//! Memory footprint: Peak RSS < 50 MB (in-process mock backend + loopback HTTP server).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    sync::Arc,
    time::Duration,
};

use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig, StreamEvent, StreamingToolParser,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    build_router,
    state::AppState,
};
use flm_tokenizer::ToolSpec;

#[derive(Debug)]
struct TokenStreamBackend {
    tokens: Vec<String>,
}

impl InferenceBackend for TokenStreamBackend {
    fn model_name(&self) -> &'static str {
        "qwen3-thinking-mock"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn supports_reasoning(&self) -> bool {
        true
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn adapter_name(&self) -> String {
        "cpu_mock".to_owned()
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let len = u32::try_from(text.split_whitespace().count().max(1)).unwrap_or(1);
        Ok((0..len).collect())
    }

    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", ids.len()))
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _cfg: Option<&GenerationConfig>,
        _max_new_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let mut out = String::new();
        for (idx, tok) in self.tokens.iter().enumerate() {
            out.push_str(tok);
            let id = u32::try_from(idx).map_err(|err| format!("token index overflow: {err}"))?;
            if !callback(tok, id)? {
                break;
            }
        }
        Ok(out)
    }
}

struct LoopbackServer {
    port: u16,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl LoopbackServer {
    fn start(tokens: Vec<String>) -> Result<Self, Box<dyn std::error::Error>> {
        let backend: Arc<dyn InferenceBackend> = Arc::new(TokenStreamBackend { tokens });
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            insecure_no_auth: true,
            default_max_tokens: 128,
            max_tokens_cap: 512,
            ..ServeConfig::default()
        };
        let state = Arc::new(AppState::new(backend, config));
        let router = build_router(state);

        let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        std_listener.set_nonblocking(true)?;
        let port = std_listener.local_addr()?.port();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

        let join = std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(e) => panic!("tokio runtime build failed: {e}"),
            };
            rt.block_on(async move {
                let listener = match tokio::net::TcpListener::from_std(std_listener) {
                    Ok(l) => l,
                    Err(e) => panic!("tokio listener conversion failed: {e}"),
                };
                let serve_fut = axum::serve(listener, router).with_graceful_shutdown(async move {
                    if shutdown_rx.await.is_err() {
                        // Sender dropped
                    }
                });
                if let Err(e) = serve_fut.await {
                    panic!("axum server failed: {e}");
                }
            });
        });

        Ok(Self {
            port,
            shutdown_tx: Some(shutdown_tx),
            join: Some(join),
        })
    }
}

impl Drop for LoopbackServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take()
            && tx.send(()).is_err()
        {
            // Receiver already closed
        }
        if let Some(j) = self.join.take()
            && j.join().is_err()
        {
            // Thread finished
        }
    }
}

fn send_raw_http(port: u16, request: &str) -> Result<(u16, String), Box<dyn std::error::Error>> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(request.as_bytes())?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(slice) = buf.get(..n) {
                    raw.extend_from_slice(slice);
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(e) => return Err(Box::new(e)),
        }
    }
    let text = String::from_utf8_lossy(&raw).into_owned();
    let sep = text
        .find("\r\n\r\n")
        .ok_or("missing HTTP header separator")?;
    let headers = text.get(..sep).unwrap_or("");
    let body = text.get(sep.saturating_add(4)..).unwrap_or("").to_owned();
    let status = headers
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .ok_or("missing status code")?
        .parse::<u16>()?;
    Ok((status, body))
}

#[test]
fn test_prefilled_think_stream_openai_and_ollama_holdback() -> Result<(), Box<dyn std::error::Error>>
{
    let tokens = vec![
        "\n".to_owned(),
        "  ".to_owned(),
        "step 1".to_owned(),
        "</".to_owned(),
        "think".to_owned(),
        ">".to_owned(),
        "\n\n".to_owned(),
        "Final answer.".to_owned(),
    ];
    let server = LoopbackServer::start(tokens)?;

    // 1a. Streaming /v1/chat/completions with enable_thinking: true (renders prompt ending with `<think>\n`)
    let oai_payload = serde_json::json!({
        "model": "qwen3-thinking-mock",
        "messages": [{"role": "user", "content": "Solve this."}],
        "stream": true,
        "enable_thinking": true
    })
    .to_string();
    let oai_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        server.port,
        oai_payload.len(),
        oai_payload
    );
    let (status, oai_body) = send_raw_http(server.port, &oai_req)?;
    assert_eq!(status, 200, "OpenAI streaming chat failed: {oai_body}");

    let mut oai_reasoning = String::new();
    let mut oai_content = String::new();
    for line in oai_body.lines() {
        let trimmed = line.trim();
        if let Some(data) = trimmed.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(data)?;
            if let Some(delta) = val
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
            {
                if let Some(r) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                    oai_reasoning.push_str(r);
                }
                if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                    oai_content.push_str(c);
                }
            }
        }
    }
    assert_eq!(oai_reasoning, "step 1");
    assert_eq!(oai_content, "Final answer.");
    assert!(
        !oai_content.contains("</think>"),
        "leaked </think> into oai_content: {oai_content}"
    );

    // 1b. Streaming /api/chat with think: true (renders prompt ending with `<think>\n`)
    let ollama_payload = serde_json::json!({
        "model": "qwen3-thinking-mock",
        "messages": [{"role": "user", "content": "Solve this."}],
        "stream": true,
        "think": true
    })
    .to_string();
    let ollama_req = format!(
        "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        server.port,
        ollama_payload.len(),
        ollama_payload
    );
    let (ollama_status, ollama_body) = send_raw_http(server.port, &ollama_req)?;
    assert_eq!(
        ollama_status, 200,
        "Ollama streaming chat failed: {ollama_body}"
    );

    let mut ollama_thinking = String::new();
    let mut ollama_content = String::new();
    for line in ollama_body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        if !trimmed.starts_with('{') {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)?;
        if let Some(msg) = val.get("message") {
            if let Some(t) = msg.get("thinking").and_then(|v| v.as_str()) {
                ollama_thinking.push_str(t);
            }
            if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
                ollama_content.push_str(c);
            }
        }
    }
    assert_eq!(ollama_thinking, "step 1");
    assert_eq!(ollama_content, "Final answer.");
    assert!(
        !ollama_content.contains("</think>"),
        "leaked </think> into ollama_content: {ollama_content}"
    );

    Ok(())
}

#[test]
fn test_false_alarm_closing_prefix_and_multibyte_utf8_split()
-> Result<(), Box<dyn std::error::Error>> {
    // 2. Genuine literal `</` NOT followed by `think>`: `["x </", " y", "</think>", "z"]`
    let mut parser = StreamingToolParser::new().with_initial_thinking(true);
    let mut reasoning = String::new();
    let mut content = String::new();
    for chunk in ["x </", " y", "</think>", "z"] {
        for ev in parser.push(chunk) {
            match ev {
                StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                StreamEvent::Content(c) => content.push_str(&c),
                StreamEvent::ToolCall(_) => {}
            }
        }
    }
    for ev in parser.finish() {
        match ev {
            StreamEvent::Reasoning(r) => reasoning.push_str(&r),
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::ToolCall(_) => {}
        }
    }
    assert_eq!(reasoning, "x </ y");
    assert_eq!(content, "z");

    // 3. Split 4-byte UTF-8 emoji (`🦀` = [0xF0, 0x9F, 0xA6, 0x80]) across two byte chunks
    // inside `<think>` and inside `<tool_call>` JSON.
    let mut utf8_parser = StreamingToolParser::new().with_tools(vec![ToolSpec {
        name: "echo_crab".to_owned(),
        description: "Echoes emoji".to_owned(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": { "emoji": { "type": "string" } }
        }),
    }]);
    let byte_chunks: Vec<&[u8]> = vec![
        b"<think>Thinking about ",
        &[0xF0, 0x9F],
        &[0xA6, 0x80],
        b"</think><tool_call>{\"name\":\"echo_crab\",\"arguments\":{\"emoji\":\"",
        &[0xF0, 0x9F],
        &[0xA6, 0x80],
        b"\"}}</tool_call>",
    ];

    let mut utf8_reasoning = String::new();
    let mut tool_args = String::new();
    for raw in byte_chunks {
        for ev in utf8_parser.push_bytes(raw) {
            match ev {
                StreamEvent::Reasoning(r) => utf8_reasoning.push_str(&r),
                StreamEvent::ToolCall(tc) => {
                    if !tc.arguments_buffer.is_empty() {
                        tool_args = tc.arguments_buffer;
                    } else if !tc.arguments_delta.is_empty() {
                        tool_args.push_str(&tc.arguments_delta);
                    }
                }
                StreamEvent::Content(_) => {}
            }
        }
    }
    for ev in utf8_parser.finish() {
        match ev {
            StreamEvent::Reasoning(r) => utf8_reasoning.push_str(&r),
            StreamEvent::ToolCall(tc) => {
                if !tc.arguments_buffer.is_empty() {
                    tool_args = tc.arguments_buffer;
                } else if !tc.arguments_delta.is_empty() {
                    tool_args.push_str(&tc.arguments_delta);
                }
            }
            StreamEvent::Content(_) => {}
        }
    }
    assert!(!utf8_reasoning.contains('\u{FFFD}'));
    assert_eq!(utf8_reasoning, "Thinking about 🦀");
    assert!(!tool_args.contains('\u{FFFD}'));
    let parsed_args: serde_json::Value = serde_json::from_str(&tool_args)?;
    assert_eq!(
        parsed_args.get("emoji").and_then(|v| v.as_str()),
        Some("🦀")
    );

    Ok(())
}

#[test]
fn test_chunk_sizes_1_to_9_whitespace_and_think_holdback() {
    let input = "  step 1\nstep 2  \n\n</think>\n\n  Hello world";

    for chunk_size in 1..=9 {
        let mut parser = StreamingToolParser::new().with_initial_thinking(true);
        let mut reasoning = String::new();
        let mut content = String::new();
        let bytes = input.as_bytes();
        let mut cursor = 0;
        while cursor < bytes.len() {
            let end = cursor.saturating_add(chunk_size).min(bytes.len());
            let slice = bytes.get(cursor..end).unwrap_or(&[]);
            for ev in parser.push_bytes(slice) {
                match ev {
                    StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                    StreamEvent::Content(c) => content.push_str(&c),
                    StreamEvent::ToolCall(_) => {}
                }
            }
            cursor = end;
        }
        for ev in parser.finish() {
            match ev {
                StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                StreamEvent::Content(c) => content.push_str(&c),
                StreamEvent::ToolCall(_) => {}
            }
        }

        assert_eq!(
            reasoning, "step 1\nstep 2",
            "chunk_size {chunk_size} failed reasoning match"
        );
        assert_eq!(
            content, "Hello world",
            "chunk_size {chunk_size} failed content match"
        );
        assert!(!reasoning.contains("</think>"));
        assert!(!content.contains("</think>"));
    }

    // False-alarm tag prefixes ("wait \n\n </think_not_yet> more\n</think>\ndone")
    // preserve interior \n\n while stripping boundary \n\n
    let false_alarm_input = "wait \n\n </think_not_yet> more\n</think>\ndone";
    let mut parser = StreamingToolParser::new().with_initial_thinking(true);
    let mut reasoning = String::new();
    let mut content = String::new();
    for ev in parser.push(false_alarm_input) {
        match ev {
            StreamEvent::Reasoning(r) => reasoning.push_str(&r),
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::ToolCall(_) => {}
        }
    }
    for ev in parser.finish() {
        match ev {
            StreamEvent::Reasoning(r) => reasoning.push_str(&r),
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::ToolCall(_) => {}
        }
    }
    assert_eq!(reasoning, "wait \n\n </think_not_yet> more");
    assert_eq!(content, "done");
}

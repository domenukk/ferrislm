// verification-level: V5
//! Per-model chat template e2e (`L84.E.1`) plus the `/api/tags` CORS default check
//! (serving half of `L84.I.2`).
//!
//! Two mock backends declare different [`ChatTemplateStyle`]s. For `/v1/chat/completions`,
//! the WebSocket turn path (`/ws/v1/chat`) and `/api/chat`, the prompt the server hands to
//! `generate_stream` must carry the role markers of the declared style and none of the other.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_chat::ChatEvent;
use flm_serve::{InferenceBackend, ServeConfig, Server, backend::ChatTemplateStyle, names};
use flm_testkit::MockBackend;
use flm_tokenizer::chat_template::markers;
use futures::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message;

/// Serialises the server-spawning tests in this file (each binds an ephemeral port).
static TEST_MUTEX: Mutex<()> = Mutex::new(());
/// Serialises the async server-spawning tests.
static ASYNC_TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Model name reported by both mocks.
const MODEL_NAME: &str = "template-style-mock";
/// User turn sent through every surface.
const USER_TEXT: &str = "Which template am I rendered with?";
/// Canned mock reply.
const MOCK_REPLY: &str = "rendered";
/// Non-loopback origin that the CORS default must not echo back.
const EVIL_ORIGIN: &str = "https://evil.example";
/// Lower-cased response header emitted for an allowed origin.
const HEADER_ALLOW_ORIGIN: &str = "access-control-allow-origin";
/// Bounded wait for the listener to come up.
const CONNECT_ATTEMPTS: usize = 50;
/// Sleep between connect attempts.
const CONNECT_RETRY_SLEEP: Duration = Duration::from_millis(10);
/// Socket read timeout for one request.
const READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Marker text that identifies a prompt rendered in `style`.
const fn marker_of(style: ChatTemplateStyle) -> &'static str {
    match style {
        ChatTemplateStyle::Bailing
        | ChatTemplateStyle::DeepSeek3
        | ChatTemplateStyle::Ministral => markers::ROLE_START,
        ChatTemplateStyle::Harmony => {
            flm_tokenizer::chat_template::dialects::harmony::HARMONY_START
        }
        ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder | ChatTemplateStyle::Phi4 => {
            names::CHATML_TURN_START_MARKER
        }
        ChatTemplateStyle::Gemma2 => "<start_of_turn>",
        ChatTemplateStyle::Gemma4 => "<|turn>",
        ChatTemplateStyle::Glm4 => "[gMASK]<sop>",
        ChatTemplateStyle::Phi3 => "<|user|>",
        ChatTemplateStyle::Kimi => "<|im_middle|>",
        ChatTemplateStyle::GigaChat4 => {
            flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_ROLE_SEP_MARKER
        }
        ChatTemplateStyle::Inkling2 => {
            flm_tokenizer::chat_template::dialects::inkling2::INKLING2_MESSAGE_USER
        }
        ChatTemplateStyle::Granite => {
            flm_tokenizer::chat_template::dialects::granite::GRANITE_ROLE_START
        }
    }
}

/// The style whose marker must be absent from a prompt rendered in `style`.
const fn other_style(style: ChatTemplateStyle) -> ChatTemplateStyle {
    match style {
        ChatTemplateStyle::Bailing
        | ChatTemplateStyle::DeepSeek3
        | ChatTemplateStyle::Ministral
        | ChatTemplateStyle::Harmony => ChatTemplateStyle::ChatMl,
        ChatTemplateStyle::ChatMl
        | ChatTemplateStyle::Qwen3Coder
        | ChatTemplateStyle::Gemma2
        | ChatTemplateStyle::Gemma4
        | ChatTemplateStyle::Glm4
        | ChatTemplateStyle::Phi3
        | ChatTemplateStyle::Phi4
        | ChatTemplateStyle::Kimi
        | ChatTemplateStyle::GigaChat4
        | ChatTemplateStyle::Inkling2
        | ChatTemplateStyle::Granite => ChatTemplateStyle::Bailing,
    }
}

struct Harness {
    backend: Arc<MockBackend>,
    server: Arc<Server>,
    port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Harness {
    fn start(style: ChatTemplateStyle) -> Result<Self, Box<dyn std::error::Error>> {
        let backend = Arc::new(
            MockBackend::with_responses(MODEL_NAME, vec![MOCK_REPLY.to_owned()])
                .with_chat_template_style(style),
        );
        let cloned = Arc::clone(&backend);
        let dyn_backend: Arc<dyn InferenceBackend> = cloned;
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..ServeConfig::default()
        };
        let server = Arc::new(Server::bind("127.0.0.1:0", dyn_backend, config)?);
        let port = server.local_addr()?.port();
        let runner = Arc::clone(&server);
        let handle = std::thread::spawn(move || {
            if let Err(e) = runner.run_sync() {
                tracing::debug!("server thread exited: {e}");
            }
        });
        let mut connected = false;
        for _ in 0..CONNECT_ATTEMPTS {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(_probe) => {
                    connected = true;
                    break;
                }
                Err(err) => {
                    tracing::trace!("server not accepting connections yet: {err}");
                    std::thread::sleep(CONNECT_RETRY_SLEEP);
                }
            }
        }
        if !connected {
            return Err("timed out waiting for server to accept connections".into());
        }
        Ok(Self {
            backend,
            server,
            port,
            handle: Some(handle),
        })
    }

    /// The prompt most recently handed to `generate_stream`.
    fn last_prompt(&self) -> Result<String, Box<dyn std::error::Error>> {
        self.backend
            .last_prompt()
            .ok_or_else(|| "mock backend received no prompt".into())
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("join server thread failed: {e:?}");
        }
    }
}

/// Raw HTTP/1.1 exchange; returns `(status, lower-cased headers, body)`.
fn http_request(
    port: u16,
    method: &str,
    path: &str,
    extra_headers: &str,
    body: Option<&str>,
) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let body_str = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(READ_TIMEOUT))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("no status code")?
        .parse()?;
    let mut headers = String::new();
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(value) = lower.strip_prefix("content-length:") {
            content_length = value.trim().parse().ok();
        }
        headers.push_str(&lower);
    }
    let response_body = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        let mut s = String::new();
        reader.read_to_string(&mut s)?;
        s
    };
    Ok((status, headers, response_body))
}

fn assert_prompt_style(prompt: &str, style: ChatTemplateStyle, surface: &str) {
    assert!(
        prompt.contains(marker_of(style)),
        "[{surface}] prompt rendered for {style:?} must contain {:?}: {prompt}",
        marker_of(style)
    );
    assert!(
        !prompt.contains(marker_of(other_style(style))),
        "[{surface}] prompt rendered for {style:?} must not contain {:?}: {prompt}",
        marker_of(other_style(style))
    );
    assert!(
        prompt.contains(USER_TEXT),
        "[{surface}] prompt must contain the user turn: {prompt}"
    );
}

fn chat_completions_prompt(style: ChatTemplateStyle) -> Result<String, Box<dyn std::error::Error>> {
    let harness = Harness::start(style)?;
    let payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": USER_TEXT}],
        "stream": false,
        "max_tokens": 4
    })
    .to_string();
    let (status, _headers, body) = http_request(
        harness.port,
        "POST",
        names::PATH_V1_CHAT_COMPLETIONS,
        "",
        Some(&payload),
    )?;
    assert_eq!(status, 200, "/v1/chat/completions for {style:?}: {body}");
    harness.last_prompt()
}

fn ollama_chat_prompt(style: ChatTemplateStyle) -> Result<String, Box<dyn std::error::Error>> {
    let harness = Harness::start(style)?;
    let payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": USER_TEXT}],
        "stream": false
    })
    .to_string();
    let (status, _headers, body) = http_request(
        harness.port,
        "POST",
        names::PATH_API_CHAT,
        "",
        Some(&payload),
    )?;
    assert_eq!(status, 200, "/api/chat for {style:?}: {body}");
    harness.last_prompt()
}

async fn ws_turn_prompt(style: ChatTemplateStyle) -> Result<String, Box<dyn std::error::Error>> {
    let harness = Harness::start(style)?;
    let ws_url = format!("ws://127.0.0.1:{}{}", harness.port, names::PATH_WS_V1_CHAT);
    let (ws_stream, response) = tokio_tungstenite::connect_async(&ws_url).await?;
    assert_eq!(response.status(), 101);
    let (mut write, mut read) = ws_stream.split();
    let hello = serde_json::json!({
        "type": "hello",
        "protocol_version": 1,
        "client": "test_template_per_model"
    });
    write.send(Message::Text(hello.to_string().into())).await?;
    let send = serde_json::json!({
        "type": "send",
        "input": { "text": USER_TEXT, "attachments": [] }
    });
    write.send(Message::Text(send.to_string().into())).await?;
    let mut got_done = false;
    while let Some(frame) = read.next().await {
        let msg = frame?;
        let event: ChatEvent = serde_json::from_str(&msg.to_string())?;
        match event {
            ChatEvent::Done { .. } => {
                got_done = true;
                break;
            }
            ChatEvent::Error(err) => return Err(format!("WS turn failed: {err}").into()),
            _ => {}
        }
    }
    assert!(got_done, "WS turn for {style:?} must complete with Done");
    harness.last_prompt()
}

#[test]
fn test_chat_completions_prompt_follows_declared_style() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let bailing = chat_completions_prompt(ChatTemplateStyle::Bailing)?;
    let chatml = chat_completions_prompt(ChatTemplateStyle::ChatMl)?;
    assert_prompt_style(&bailing, ChatTemplateStyle::Bailing, "chat_completions");
    assert_prompt_style(&chatml, ChatTemplateStyle::ChatMl, "chat_completions");
    assert_ne!(bailing, chatml);
    Ok(())
}

#[test]
fn test_ollama_chat_prompt_follows_declared_style() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let bailing = ollama_chat_prompt(ChatTemplateStyle::Bailing)?;
    let chatml = ollama_chat_prompt(ChatTemplateStyle::ChatMl)?;
    assert_prompt_style(&bailing, ChatTemplateStyle::Bailing, "api_chat");
    assert_prompt_style(&chatml, ChatTemplateStyle::ChatMl, "api_chat");
    assert_ne!(bailing, chatml);
    Ok(())
}

#[tokio::test]
async fn test_ws_turn_prompt_follows_declared_style() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = ASYNC_TEST_MUTEX.lock().await;
    let bailing = ws_turn_prompt(ChatTemplateStyle::Bailing).await?;
    let chatml = ws_turn_prompt(ChatTemplateStyle::ChatMl).await?;
    assert_prompt_style(&bailing, ChatTemplateStyle::Bailing, "ws_turn");
    assert_prompt_style(&chatml, ChatTemplateStyle::ChatMl, "ws_turn");
    assert_ne!(bailing, chatml);
    Ok(())
}

#[test]
fn test_api_tags_default_cors_ignores_foreign_origin() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = Harness::start(ChatTemplateStyle::Bailing)?;
    let origin_header = format!("Origin: {EVIL_ORIGIN}\r\n");
    let (status, headers, body) = http_request(
        harness.port,
        "GET",
        names::PATH_API_TAGS,
        &origin_header,
        None,
    )?;
    assert_eq!(status, 200, "GET /api/tags: {body}");
    assert!(
        !headers.contains(HEADER_ALLOW_ORIGIN),
        "default CORS (no key, empty cors_origins) must not echo {EVIL_ORIGIN} on /api/tags: {headers}"
    );
    Ok(())
}

// verification-level: V5
//! Integration tests for `L188.F(5)` `flm-serve` `OpenAI` SSE & completions parity:
//! - Incremental UTF-8 streaming with multi-byte emoji/CJK split across tokens and trailing `U+FFFD` flush (`PR #105/#148`)
//! - `max_completion_tokens` support and precedence over deprecated `max_tokens` (`PR #147`)
//! - Exact `finish_reason: "length"` vs `"stop"` vs `"tool_calls"` across chat & legacy completions (`PR #149`)
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    build_router,
    state::AppState,
};
use serde::Deserialize;
use tower::ServiceExt as _;

#[derive(Debug)]
struct ScriptedParityBackend {
    tokens: Vec<String>,
    last_max_tokens: AtomicUsize,
}

impl ScriptedParityBackend {
    fn new(tokens: Vec<String>) -> Self {
        Self {
            tokens,
            last_max_tokens: AtomicUsize::new(0),
        }
    }

    fn last_max_tokens(&self) -> usize {
        self.last_max_tokens.load(Ordering::Acquire)
    }
}

impl InferenceBackend for ScriptedParityBackend {
    fn model_name(&self) -> &'static str {
        "flm-parity-mock"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn supports_tools(&self) -> bool {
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
        max_new_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let limit = max_new_tokens.unwrap_or(self.tokens.len());
        self.last_max_tokens.store(limit, Ordering::Release);
        let mut out = String::new();
        for (idx, tok) in self.tokens.iter().take(limit).enumerate() {
            out.push_str(tok);
            let id = u32::try_from(idx).map_err(|err| format!("token index overflow: {err}"))?;
            if !callback(tok, id)? {
                break;
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Deserialize)]
struct SseChatChunk {
    #[serde(default)]
    choices: Vec<SseChatChoice>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Debug, Deserialize)]
struct SseChatChoice {
    #[serde(default)]
    delta: SseChatDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct SseChatDelta {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WireUsage {
    completion_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct NonStreamChatResp {
    choices: Vec<NonStreamChatChoice>,
    usage: WireUsage,
}

#[derive(Debug, Deserialize)]
struct NonStreamChatChoice {
    message: NonStreamChatMsg,
    finish_reason: String,
}

#[derive(Debug, Deserialize)]
struct NonStreamChatMsg {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CompletionRespWire {
    choices: Vec<CompletionChoiceWire>,
}

#[derive(Debug, Deserialize)]
struct CompletionChoiceWire {
    text: String,
    finish_reason: Option<String>,
}

fn make_router(backend: Arc<ScriptedParityBackend>) -> axum::Router {
    let config = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        insecure_no_auth: true,
        default_max_tokens: 64,
        max_tokens_cap: 512,
        ..ServeConfig::default()
    };
    let dyn_backend: Arc<dyn InferenceBackend> = backend;
    let state = Arc::new(AppState::new(dyn_backend, config));
    build_router(state)
}

async fn post_json(router: axum::Router, uri: &str, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .expect("build HTTP request");
    let resp = router.oneshot(req).await.expect("oneshot request");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("read response body");
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("valid UTF-8 body"),
    )
}

fn parse_sse_data_lines(raw: &str) -> Vec<&str> {
    raw.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|payload| *payload != "[DONE]")
        .collect()
}

#[tokio::test]
async fn test_l188f_sse_incremental_utf8_emoji_cjk_and_trailing_fffd_flush() {
    // "Hi " + 4-byte emoji '🎉' ([F0, 9F, 8E, 89]) + 3-byte CJK '中' ([E4, B8, AD])
    // + incomplete trailing 2-byte prefix of a 4-byte sequence ([F0, 9F]) -> flushed as U+FFFD.
    let tokens: Vec<String> = [
        "Hi ", "<0xF0>", "<0x9F>", "<0x8E>", "<0x89>", "<0xE4>", "<0xB8>", "<0xAD>", "<0xF0>",
        "<0x9F>",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let expected_token_count = tokens.len();
    let backend = Arc::new(ScriptedParityBackend::new(tokens));
    let router = make_router(backend);

    let req_body = r#"{
        "model": "flm-parity-mock",
        "messages": [{"role": "user", "content": "greet"}],
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_completion_tokens": 32
    }"#;
    let (status, raw_sse) = post_json(router, "/v1/chat/completions", req_body).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        raw_sse.contains("data: [DONE]"),
        "SSE must terminate with [DONE]"
    );

    let mut content = String::new();
    let mut final_finish_reason = None;
    let mut usage_completion_tokens = None;
    for data in parse_sse_data_lines(&raw_sse) {
        let chunk: SseChatChunk = serde_json::from_str(data).expect("valid SSE chunk JSON");
        if let Some(usage) = chunk.usage {
            usage_completion_tokens = Some(usage.completion_tokens);
        }
        for choice in chunk.choices {
            if let Some(piece) = choice.delta.content {
                content.push_str(&piece);
            }
            if let Some(reason) = choice.finish_reason {
                final_finish_reason = Some(reason);
            }
        }
    }

    assert_eq!(
        content, "Hi 🎉中\u{FFFD}",
        "multi-byte UTF-8 must reassemble cleanly and trailing incomplete bytes must flush as U+FFFD"
    );
    assert_eq!(final_finish_reason.as_deref(), Some("stop"));
    assert_eq!(
        usage_completion_tokens,
        Some(expected_token_count),
        "flushing trailing incomplete UTF-8 must NOT double-count completion_tokens"
    );
}

#[tokio::test]
async fn test_l188f_max_completion_tokens_precedence_and_finish_reason_length() {
    let tokens: Vec<String> = ["one", " two", " three", " four", " five"]
        .into_iter()
        .map(str::to_owned)
        .collect();

    // 1. Streaming chat: max_completion_tokens (2) overrides deprecated max_tokens (10)
    //    and emits finish_reason = "length".
    let backend_stream = Arc::new(ScriptedParityBackend::new(tokens.clone()));
    let router_stream = make_router(Arc::clone(&backend_stream));
    let stream_req = r#"{
        "model": "flm-parity-mock",
        "messages": [{"role": "user", "content": "count"}],
        "stream": true,
        "max_tokens": 10,
        "max_completion_tokens": 2
    }"#;
    let (status, raw_sse) = post_json(router_stream, "/v1/chat/completions", stream_req).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        backend_stream.last_max_tokens(),
        2,
        "max_completion_tokens must take precedence over deprecated max_tokens"
    );
    let mut streamed_text = String::new();
    let mut stream_reason = None;
    for data in parse_sse_data_lines(&raw_sse) {
        let chunk: SseChatChunk = serde_json::from_str(data).expect("parse SSE chunk");
        for choice in chunk.choices {
            if let Some(piece) = choice.delta.content {
                streamed_text.push_str(&piece);
            }
            if let Some(reason) = choice.finish_reason {
                stream_reason = Some(reason);
            }
        }
    }
    assert_eq!(streamed_text, "one two");
    assert_eq!(
        stream_reason.as_deref(),
        Some("length"),
        "streaming chat stopped by max_completion_tokens must emit finish_reason=length"
    );

    // 2. Non-streaming chat: max_completion_tokens alone -> finish_reason = "length".
    let backend_non_stream = Arc::new(ScriptedParityBackend::new(tokens.clone()));
    let router_non_stream = make_router(Arc::clone(&backend_non_stream));
    let non_stream_req = r#"{
        "model": "flm-parity-mock",
        "messages": [{"role": "user", "content": "count"}],
        "stream": false,
        "max_completion_tokens": 3
    }"#;
    let (status, body) = post_json(router_non_stream, "/v1/chat/completions", non_stream_req).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(backend_non_stream.last_max_tokens(), 3);
    let parsed: NonStreamChatResp = serde_json::from_str(&body).expect("parse chat response");
    assert_eq!(
        parsed.choices[0].message.content.as_deref(),
        Some("one two three")
    );
    assert_eq!(parsed.choices[0].finish_reason, "length");
    assert_eq!(parsed.usage.completion_tokens, 3);

    // 3. Legacy /v1/completions streaming + non-streaming: exact finish_reason = "length" when capped.
    let backend_comp_non_stream = Arc::new(ScriptedParityBackend::new(tokens.clone()));
    let router_comp_non_stream = make_router(backend_comp_non_stream);
    let comp_req = r#"{
        "model": "flm-parity-mock",
        "prompt": "count",
        "stream": false,
        "max_tokens": 2
    }"#;
    let (status, body) = post_json(router_comp_non_stream, "/v1/completions", comp_req).await;
    assert_eq!(status, StatusCode::OK);
    let comp_parsed: CompletionRespWire = serde_json::from_str(&body).expect("parse completion");
    assert_eq!(comp_parsed.choices[0].text, "one two");
    assert_eq!(
        comp_parsed.choices[0].finish_reason.as_deref(),
        Some("length")
    );

    let backend_comp_stream = Arc::new(ScriptedParityBackend::new(tokens));
    let router_comp_stream = make_router(backend_comp_stream);
    let comp_stream_req = r#"{
        "model": "flm-parity-mock",
        "prompt": "count",
        "stream": true,
        "max_tokens": 2
    }"#;
    let (status, raw_comp_sse) =
        post_json(router_comp_stream, "/v1/completions", comp_stream_req).await;
    assert_eq!(status, StatusCode::OK);
    let mut comp_reason = None;
    for data in parse_sse_data_lines(&raw_comp_sse) {
        let chunk: CompletionRespWire = serde_json::from_str(data).expect("parse completion chunk");
        for choice in chunk.choices {
            if let Some(r) = choice.finish_reason {
                comp_reason = Some(r);
            }
        }
    }
    assert_eq!(comp_reason.as_deref(), Some("length"));
}

#[tokio::test]
async fn test_l188f_sse_finish_reason_tool_calls() {
    let tokens = vec![
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>"
            .to_owned(),
    ];
    let backend = Arc::new(ScriptedParityBackend::new(tokens));
    let router = make_router(backend);
    let req = r#"{
        "model": "flm-parity-mock",
        "messages": [{"role": "user", "content": "weather"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }],
        "stream": true,
        "max_completion_tokens": 32
    }"#;
    let (status, raw_sse) = post_json(router, "/v1/chat/completions", req).await;
    assert_eq!(status, StatusCode::OK);
    let mut reason = None;
    for data in parse_sse_data_lines(&raw_sse) {
        let chunk: SseChatChunk = serde_json::from_str(data).expect("parse SSE chunk");
        for choice in chunk.choices {
            if let Some(r) = choice.finish_reason {
                reason = Some(r);
            }
        }
    }
    assert_eq!(reason.as_deref(), Some("tool_calls"));
}

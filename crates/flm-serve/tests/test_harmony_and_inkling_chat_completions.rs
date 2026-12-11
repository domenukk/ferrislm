// verification-level: V5
//! End-to-end Gate R verification for `OpenAI` Harmony (`gpt-oss`) and `Inkling-2` on
//! `/v1/chat/completions` (both non-streaming and 1-char chunk-boundary SSE streaming):
//! - Clean `reasoning_content` vs `content` separation with zero leaked `<|...|>` tags.
//! - Stop token `<|return|>` / `<|endoftext|>` / `<|call|>` resolution (NEVER `<|end|>`!).
//! - `reasoning_effort` (`low` | `medium` | `high`) and `enable_thinking: false` -> `low`.
//! - Structured `tool_calls` extraction with `finish_reason: "tool_calls"`.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use axum::{body::Body, http::Request};
use flm_common::GenerationConfig;
use flm_serve::{
    AppState, InferenceBackend, ServeConfig,
    api::dto::{
        ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatCompletionTool,
        FinishReason, FunctionDefinition, IncomingChatMessage,
    },
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
    build_router,
    inference::template::{ArchEvidence, detect_chat_template_style, resolve_runtime_stop_tokens},
    names,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use tower::ServiceExt;

const MODEL_HARMONY: &str = "gpt-oss-20b-test";
const MODEL_INKLING: &str = "inkling-2-mini-test";
const MAX_BODY_READ_BYTES: usize = 256 * 1024;

#[derive(Debug)]
struct DialectMockBackend {
    model_name: String,
    style: ChatTemplateStyle,
    chunks: Vec<String>,
    captured_prompts: Mutex<Vec<String>>,
}

impl DialectMockBackend {
    fn new(model_name: &str, style: ChatTemplateStyle, chunks: Vec<String>) -> Self {
        Self {
            model_name: model_name.to_owned(),
            style,
            chunks,
            captured_prompts: Mutex::new(Vec::new()),
        }
    }

    fn last_prompt(&self) -> String {
        let guard = self
            .captured_prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .last()
            .expect("mock backend should have recorded at least one prompt")
            .clone()
    }
}

impl InferenceBackend for DialectMockBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(self.style)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1, 2, 3, 4])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(self.chunks.concat())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.captured_prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(prompt.to_owned());
        for (idx, chunk) in self.chunks.iter().enumerate() {
            let tok = u32::try_from(idx + 1).expect("chunk index fits u32");
            if !callback(chunk, tok)? {
                break;
            }
        }
        Ok(self.chunks.concat())
    }

    fn adapter_name(&self) -> String {
        names::MOCK_ADAPTER_NAME.to_owned()
    }
}

fn build_weather_tool() -> ChatCompletionTool {
    ChatCompletionTool {
        tool_type: names::TOOL_TYPE_FUNCTION.to_owned(),
        function: FunctionDefinition {
            name: "get_weather".to_owned(),
            description: Some("Get weather for a city".to_owned()),
            parameters: None,
            strict: None,
        },
    }
}

fn split_to_single_chars(text: &str) -> Vec<String> {
    text.chars().map(|ch| ch.to_string()).collect()
}

#[tokio::test]
async fn test_harmony_non_stream_and_sse_1char_split_reasoning_final_and_tools() {
    let raw_reply = concat!(
        "<|channel|>analysis<|message|>The user asks for the capital of France.<|end|>",
        "<|start|>assistant<|channel|>final<|message|>The capital of France is Paris.<|return|>"
    );

    // 1. Non-streaming `/v1/chat/completions` with default effort (`medium`) and 1-char chunking.
    let backend = Arc::new(DialectMockBackend::new(
        MODEL_HARMONY,
        ChatTemplateStyle::Harmony,
        split_to_single_chars(raw_reply),
    ));
    let backend_clone = Arc::clone(&backend);
    let backend_dyn: Arc<dyn InferenceBackend> = backend_clone;
    let app = build_router(Arc::new(AppState::new(backend_dyn, ServeConfig::default())));
    let payload = ChatCompletionRequest {
        model: Some(MODEL_HARMONY.to_owned()),
        messages: vec![IncomingChatMessage::user("What is the capital of France?")],
        max_tokens: Some(1024),
        ..ChatCompletionRequest::default()
    };
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&payload).expect("serialize request"),
        ))
        .expect("build request");
    let resp = app.oneshot(req).await.expect("oneshot");
    assert_eq!(resp.status(), http::StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), MAX_BODY_READ_BYTES)
        .await
        .expect("read body");
    let parsed: ChatCompletionResponse =
        serde_json::from_slice(&body).expect("parse chat completion response");
    let msg = &parsed.choices[0].message;
    assert_eq!(
        msg.reasoning_content.as_deref(),
        Some("The user asks for the capital of France.")
    );
    assert_eq!(
        msg.content.as_deref(),
        Some("The capital of France is Paris.")
    );
    assert!(msg.tool_calls.is_none());
    assert_eq!(parsed.choices[0].finish_reason, FinishReason::Stop);

    let captured_prompt = backend.last_prompt();
    assert!(
        captured_prompt.contains("Reasoning: medium\n\n"),
        "default Harmony effort must be medium: {captured_prompt}"
    );
    assert!(
        captured_prompt.ends_with("<|start|>assistant"),
        "Harmony prompt must end with bare <|start|>assistant: {captured_prompt}"
    );

    // 2. SSE streaming `/v1/chat/completions` across 1-char chunks with `reasoning_effort: "high"`.
    let sse_backend = Arc::new(DialectMockBackend::new(
        MODEL_HARMONY,
        ChatTemplateStyle::Harmony,
        split_to_single_chars(raw_reply),
    ));
    let sse_clone = Arc::clone(&sse_backend);
    let sse_backend_dyn: Arc<dyn InferenceBackend> = sse_clone;
    let sse_app = build_router(Arc::new(AppState::new(
        sse_backend_dyn,
        ServeConfig::default(),
    )));
    let sse_payload = ChatCompletionRequest {
        model: Some(MODEL_HARMONY.to_owned()),
        messages: vec![IncomingChatMessage::user("What is the capital of France?")],
        max_tokens: Some(1024),
        stream: Some(true),
        reasoning_effort: Some("high".to_owned()),
        ..ChatCompletionRequest::default()
    };
    let sse_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&sse_payload).expect("serialize sse request"),
        ))
        .expect("build sse request");
    let sse_resp = sse_app.oneshot(sse_req).await.expect("oneshot sse");
    assert_eq!(sse_resp.status(), http::StatusCode::OK);
    let sse_bytes = axum::body::to_bytes(sse_resp.into_body(), MAX_BODY_READ_BYTES)
        .await
        .expect("read sse body");
    let sse_text = String::from_utf8(sse_bytes.to_vec()).expect("utf8 sse");

    let mut streamed_reasoning = String::new();
    let mut streamed_content = String::new();
    let mut finish_reason: Option<FinishReason> = None;
    for line in sse_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let chunk: ChatCompletionChunk =
            serde_json::from_str(data).expect("parse SSE ChatCompletionChunk");
        if let Some(choice) = chunk.choices.first() {
            if let Some(ref r) = choice.delta.reasoning_content {
                streamed_reasoning.push_str(r);
            }
            if let Some(ref c) = choice.delta.content {
                streamed_content.push_str(c);
            }
            if choice.finish_reason.is_some() {
                finish_reason = choice.finish_reason;
            }
        }
    }
    assert_eq!(
        streamed_reasoning,
        "The user asks for the capital of France."
    );
    assert_eq!(streamed_content, "The capital of France is Paris.");
    assert_eq!(
        finish_reason,
        Some(FinishReason::Stop),
        "missing finish_reason in SSE stream:\n{sse_text}"
    );
    assert!(
        sse_backend.last_prompt().contains("Reasoning: high\n\n"),
        "reasoning_effort: high must render Reasoning: high"
    );
    for forbidden in [
        "<|channel|>",
        "<|message|>",
        "<|end|>",
        "<|start|>",
        "<|return|>",
        "<|call|>",
    ] {
        assert!(!streamed_content.contains(forbidden));
        assert!(!streamed_reasoning.contains(forbidden));
    }
}

#[tokio::test]
async fn test_harmony_non_stream_and_sse_1char_split_tool_calls() {
    // Tool call parsing in BOTH non-streaming and SSE streaming + `enable_thinking: false` -> `low`.
    let tool_raw = concat!(
        "<|channel|>analysis<|message|>Lookup Paris weather.<|end|>",
        "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>"
    );
    let tool_backend = Arc::new(DialectMockBackend::new(
        MODEL_HARMONY,
        ChatTemplateStyle::Harmony,
        split_to_single_chars(tool_raw),
    ));
    let tool_clone = Arc::clone(&tool_backend);
    let tool_backend_dyn: Arc<dyn InferenceBackend> = tool_clone;
    let tool_app = build_router(Arc::new(AppState::new(
        tool_backend_dyn,
        ServeConfig::default(),
    )));
    let tool_payload = ChatCompletionRequest {
        model: Some(MODEL_HARMONY.to_owned()),
        messages: vec![IncomingChatMessage::user("Weather in Paris?")],
        tools: Some(vec![build_weather_tool()]),
        max_tokens: Some(1024),
        enable_thinking: Some(false),
        ..ChatCompletionRequest::default()
    };
    let tool_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&tool_payload).expect("serialize tool request"),
        ))
        .expect("build tool request");
    let tool_resp = tool_app.oneshot(tool_req).await.expect("oneshot tool");
    assert_eq!(tool_resp.status(), http::StatusCode::OK);
    let tool_body = axum::body::to_bytes(tool_resp.into_body(), MAX_BODY_READ_BYTES)
        .await
        .expect("read tool body");
    let parsed_tool: ChatCompletionResponse =
        serde_json::from_slice(&tool_body).expect("parse tool response");
    let tmsg = &parsed_tool.choices[0].message;
    assert_eq!(
        tmsg.reasoning_content.as_deref(),
        Some("Lookup Paris weather.")
    );
    assert!(tmsg.content.is_none());
    assert_eq!(
        parsed_tool.choices[0].finish_reason,
        FinishReason::ToolCalls
    );
    let calls = tmsg.tool_calls.as_ref().expect("expected tool_calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
    assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
    assert!(
        tool_backend.last_prompt().contains("Reasoning: low\n\n"),
        "enable_thinking: false must map to Reasoning: low"
    );

    // SSE tool-call stream across 1-char splits.
    let sse_tool_backend = Arc::new(DialectMockBackend::new(
        MODEL_HARMONY,
        ChatTemplateStyle::Harmony,
        split_to_single_chars(tool_raw),
    ));
    let sse_tool_app = build_router(Arc::new(AppState::new(
        sse_tool_backend,
        ServeConfig::default(),
    )));
    let sse_tool_payload = ChatCompletionRequest {
        stream: Some(true),
        ..tool_payload
    };
    let sse_tool_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&sse_tool_payload).expect("serialize sse tool request"),
        ))
        .expect("build sse tool request");
    let sse_tool_resp = sse_tool_app
        .oneshot(sse_tool_req)
        .await
        .expect("oneshot sse tool");
    assert_eq!(sse_tool_resp.status(), http::StatusCode::OK);
    let sse_tool_bytes = axum::body::to_bytes(sse_tool_resp.into_body(), MAX_BODY_READ_BYTES)
        .await
        .expect("read sse tool body");
    let sse_tool_text = String::from_utf8(sse_tool_bytes.to_vec()).expect("utf8 sse tool");
    let mut sse_tool_name = String::new();
    let mut sse_tool_args = String::new();
    let mut sse_tool_finish = None;
    for line in sse_tool_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let chunk: ChatCompletionChunk = serde_json::from_str(data).expect("parse SSE tool chunk");
        if let Some(choice) = chunk.choices.first() {
            if let Some(ref tcs) = choice.delta.tool_calls {
                for tc in tcs {
                    if let Some(ref f) = tc.function {
                        if let Some(ref n) = f.name {
                            sse_tool_name.push_str(n);
                        }
                        if let Some(ref a) = f.arguments {
                            sse_tool_args.push_str(a);
                        }
                    }
                }
            }
            if choice.finish_reason.is_some() {
                sse_tool_finish = choice.finish_reason;
            }
        }
    }
    assert_eq!(sse_tool_name, "get_weather");
    assert_eq!(sse_tool_args, r#"{"city":"Paris"}"#);
    assert_eq!(sse_tool_finish, Some(FinishReason::ToolCalls));
}

#[test]
fn test_harmony_stop_tokens_exclude_channel_end_and_autodetect_gguf() {
    let mut vocab = HashMap::new();
    vocab.insert("a".to_owned(), 0);
    vocab.insert("<|startoftext|>".to_owned(), 199_998);
    vocab.insert("<|endoftext|>".to_owned(), 199_999);
    vocab.insert("<|return|>".to_owned(), 200_002);
    vocab.insert("<|channel|>".to_owned(), 200_005);
    vocab.insert("<|start|>".to_owned(), 200_006);
    vocab.insert("<|end|>".to_owned(), 200_007);
    vocab.insert("<|message|>".to_owned(), 200_008);
    vocab.insert("<|call|>".to_owned(), 200_012);
    let tok = BpeTokenizer::from_vocab(&vocab, Some(200_002), Some(199_998));

    let stop_ids = resolve_runtime_stop_tokens(&tok, Some(ChatTemplateStyle::Harmony), &[]);
    assert!(
        stop_ids.contains(&200_002),
        "<|return|> must be a stop token"
    );
    assert!(
        stop_ids.contains(&199_999),
        "<|endoftext|> must be a stop token"
    );
    assert!(stop_ids.contains(&200_012), "<|call|> must be a stop token");
    assert!(
        !stop_ids.contains(&200_007),
        "<|end|> MUST NOT be a stop token (breaks analysis->final transition)"
    );
    assert_eq!(
        tok.encode("<|return|>", true)
            .expect("encode <|return|>")
            .last()
            .copied(),
        Some(200_002)
    );

    let real_gguf = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/gpt-oss-20b-q4km/gpt-oss-20b-Q4_K_M.gguf");
    if real_gguf.is_file() {
        let style_file = detect_chat_template_style(&real_gguf, ArchEvidence::default())
            .expect("detect Harmony on standalone gpt-oss GGUF");
        assert_eq!(style_file, ChatTemplateStyle::Harmony);
        let style_dir = detect_chat_template_style(
            real_gguf.parent().expect("parent dir"),
            ArchEvidence::default(),
        )
        .expect("detect Harmony on gpt-oss model dir");
        assert_eq!(style_dir, ChatTemplateStyle::Harmony);
    }
}

#[tokio::test]
async fn test_inkling2_non_stream_splits_reasoning_content_and_tool_calls() {
    let backend = Arc::new(DialectMockBackend::new(
        MODEL_INKLING,
        ChatTemplateStyle::Inkling2,
        vec![
            "<|message_model|><|content_thinking|>".to_owned(),
            "Capital of France is Paris.".to_owned(),
            "<|end_message|><|message_model|><|content_text|>".to_owned(),
            "The capital of France is Paris.".to_owned(),
            "<|end_message|>".to_owned(),
        ],
    ));
    let app = build_router(Arc::new(AppState::new(backend, ServeConfig::default())));

    let payload = ChatCompletionRequest {
        model: Some(MODEL_INKLING.to_owned()),
        messages: vec![IncomingChatMessage::user("What is the capital of France?")],
        max_tokens: Some(32),
        enable_thinking: Some(true),
        ..ChatCompletionRequest::default()
    };
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&payload).expect("serialize request"),
        ))
        .expect("build request");

    let resp = app.oneshot(req).await.expect("oneshot");
    assert_eq!(resp.status(), http::StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), MAX_BODY_READ_BYTES)
        .await
        .expect("read body");
    let parsed: ChatCompletionResponse =
        serde_json::from_slice(&bytes).expect("parse chat completion response");
    let msg = &parsed.choices[0].message;
    assert_eq!(
        msg.reasoning_content.as_deref(),
        Some("Capital of France is Paris.")
    );
    assert_eq!(
        msg.content.as_deref(),
        Some("The capital of France is Paris.")
    );
    assert!(msg.tool_calls.is_none());
    assert_eq!(parsed.choices[0].finish_reason, FinishReason::Stop);

    let tool_backend = Arc::new(DialectMockBackend::new(
        MODEL_INKLING,
        ChatTemplateStyle::Inkling2,
        vec![
            "<|message_model|><|content_thinking|>Need weather.<|end_message|>".to_owned(),
            "<|message_model|>get_weather<|content_invoke_tool_json|>".to_owned(),
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>".to_owned(),
        ],
    ));
    let tool_app = build_router(Arc::new(AppState::new(
        tool_backend,
        ServeConfig::default(),
    )));
    let tool_payload = ChatCompletionRequest {
        model: Some(MODEL_INKLING.to_owned()),
        messages: vec![IncomingChatMessage::user("Weather in Paris?")],
        tools: Some(vec![build_weather_tool()]),
        max_tokens: Some(32),
        enable_thinking: Some(false),
        ..ChatCompletionRequest::default()
    };
    let tool_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&tool_payload).expect("serialize tool request"),
        ))
        .expect("build tool request");
    let tool_resp = tool_app.oneshot(tool_req).await.expect("oneshot tool");
    assert_eq!(tool_resp.status(), http::StatusCode::OK);
    let tool_bytes = axum::body::to_bytes(tool_resp.into_body(), MAX_BODY_READ_BYTES)
        .await
        .expect("read tool body");
    let parsed_tool: ChatCompletionResponse =
        serde_json::from_slice(&tool_bytes).expect("parse tool completion response");
    let tool_msg = &parsed_tool.choices[0].message;
    assert!(tool_msg.reasoning_content.is_none());
    assert!(tool_msg.content.is_none());
    assert_eq!(
        parsed_tool.choices[0].finish_reason,
        FinishReason::ToolCalls
    );
    let calls = tool_msg
        .tool_calls
        .as_ref()
        .expect("expected structured tool_calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
    assert!(calls[0].function.arguments.contains("Paris"));
}

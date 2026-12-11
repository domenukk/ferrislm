// verification-level: V5
//! Integration tests for `L104.C.2`: `OpenAI` 2025/2026 SDK Consumer Compatibility
//! (`developer` role, `input_text`/`output_text`/`refusal` content parts, and multi-turn
//! parallel `tool_calls` ID preservation).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    api::dto::{
        ChatCompletionMessageToolCall, ChatCompletionRequest, FunctionCallPayload,
        IncomingChatMessage, IncomingContentPart, IncomingMessageContent, Role,
    },
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    router::build_router,
    state::AppState,
};
use serde_json::{Value, json};
use tower::ServiceExt;

#[derive(Debug)]
struct PromptCapturingBackend {
    captured_prompts: Arc<Mutex<Vec<String>>>,
}

impl PromptCapturingBackend {
    fn new() -> (Self, Arc<Mutex<Vec<String>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                captured_prompts: Arc::clone(&captured),
            },
            captured,
        )
    }
}

impl InferenceBackend for PromptCapturingBackend {
    fn model_name(&self) -> &'static str {
        "gpt-4o-compat-test"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(16384)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1; text.split_whitespace().count().max(1)])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", tokens.len()))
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
            .expect("lock captured prompts")
            .push(prompt.to_owned());
        let pieces: &[&str] = if prompt.trim_end().ends_with("<think>") {
            &[
                "</think>",
                "Both ",
                "weather ",
                "and ",
                "time ",
                "verified.",
            ]
        } else {
            &["Both ", "weather ", "and ", "time ", "verified."]
        };
        let mut full = String::new();
        for (i, piece) in pieces.iter().enumerate() {
            full.push_str(piece);
            let tok_id = u32::try_from(i + 1).unwrap_or(1);
            if !callback(piece, tok_id)? {
                break;
            }
        }
        Ok(full)
    }

    fn adapter_name(&self) -> String {
        "prompt-capturing-backend".to_owned()
    }
}

#[tokio::test]
async fn test_openai_2025_2026_developer_role_typed_parts_and_parallel_tool_call_ids() {
    let (backend, captured_prompts) = PromptCapturingBackend::new();
    let state = Arc::new(AppState::new(Arc::new(backend), ServeConfig::default()));
    let app = build_router(state);

    // Construct an OpenAI 2025/2026 SDK payload exercising:
    // - `role: "developer"` mapped to system instruction channel
    // - `input_text`, `output_text`, and `refusal` content parts
    // - OpenAI SDK fields (`stop`, `frequency_penalty`, `presence_penalty`, `user`, `store`, `metadata`, `reasoning_effort`)
    // - Assistant message with 2 parallel `tool_calls` (`call_weather_1` and `call_time_2`)
    // - 2 corresponding `role: "tool"` messages with `tool_call_id` and `name`
    let payload = json!({
        "model": "gpt-4o-compat-test",
        "stream": false,
        "stop": ["\n\nHuman:"],
        "frequency_penalty": 0.1,
        "presence_penalty": 0.0,
        "user": "sdk-consumer-42",
        "store": false,
        "metadata": { "sdk": "openai-node-v4.85" },
        "reasoning_effort": "medium",
        "messages": [
            {
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": "DEVELOPER_POLICY_GUARDRAIL_ALPHA"
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Check the weather in Zurich and the current UTC time."
                    }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Dispatching parallel tool calls now."
                    },
                    {
                        "type": "refusal",
                        "refusal": "Prior refusal note (none)."
                    }
                ],
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_weather_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Zurich\"}"
                        }
                    },
                    {
                        "index": 1,
                        "id": "call_time_2",
                        "type": "function",
                        "function": {
                            "name": "get_utc_time",
                            "arguments": "{}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_weather_1",
                "name": "get_weather",
                "content": "{\"temp_c\": 18, \"condition\": \"sunny\"}"
            },
            {
                "role": "tool",
                "tool_call_id": "call_time_2",
                "name": "get_utc_time",
                "content": "{\"utc\": \"2026-09-23T10:00:00Z\"}"
            }
        ]
    });

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .expect("build HTTP request");

    let resp = app.oneshot(req).await.expect("execute HTTP request");
    assert_eq!(resp.status(), StatusCode::OK);

    let body_bytes = to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("read body");
    let resp_json: Value = serde_json::from_slice(&body_bytes).expect("parse completion JSON");
    assert_eq!(
        resp_json["choices"][0]["message"]["content"].as_str(),
        Some("Both weather and time verified.")
    );

    let prompts = captured_prompts.lock().expect("lock captured prompts");
    assert_eq!(prompts.len(), 1);
    let formatted_prompt = prompts[0].clone();
    drop(prompts);

    // 1. Verify `developer` role content part was folded into the system prompt block
    assert!(
        formatted_prompt.contains("DEVELOPER_POLICY_GUARDRAIL_ALPHA"),
        "formatted prompt must include developer role policy: {formatted_prompt}"
    );
    // 2. Verify `output_text` and `refusal` parts were preserved in the assistant history
    assert!(
        formatted_prompt.contains("Dispatching parallel tool calls now."),
        "formatted prompt must include assistant output_text part: {formatted_prompt}"
    );
    assert!(
        formatted_prompt.contains("Prior refusal note (none)."),
        "formatted prompt must include assistant refusal part: {formatted_prompt}"
    );
    // 3. Verify both parallel tool calls and their `call.id` (`call_weather_1`, `call_time_2`)
    //    plus `tool_call_id` / `name` correlation in `<tool_response>` were preserved
    assert!(
        formatted_prompt.contains("\"id\":\"call_weather_1\""),
        "formatted prompt must preserve first tool call ID `call_weather_1`: {formatted_prompt}"
    );
    assert!(
        formatted_prompt.contains("\"id\":\"call_time_2\""),
        "formatted prompt must preserve second tool call ID `call_time_2`: {formatted_prompt}"
    );
    assert!(
        formatted_prompt.contains("[tool_call_id: call_weather_1, name: get_weather]"),
        "formatted prompt must correlate first tool_response by id and name: {formatted_prompt}"
    );
    assert!(
        formatted_prompt.contains("[tool_call_id: call_time_2, name: get_utc_time]"),
        "formatted prompt must correlate second tool_response by id and name: {formatted_prompt}"
    );

    // Also exercise the typed Rust constructors added in `dto.rs`
    let dev_msg = IncomingChatMessage::developer("Strict schema mode");
    assert_eq!(dev_msg.role, Role::DEVELOPER);
    assert_eq!(dev_msg.role, Role::System);
    let tc_msg = IncomingChatMessage::assistant_tool_calls(vec![ChatCompletionMessageToolCall {
        id: "call_99".to_owned(),
        tool_type: "function".to_owned(),
        function: FunctionCallPayload {
            name: "ping_fn".to_owned(),
            arguments: "{}".to_owned(),
        },
    }]);
    assert_eq!(tc_msg.role, Role::Assistant);
    let tool_res = IncomingChatMessage::tool("call_99", "pong");
    assert_eq!(tool_res.tool_call_id.as_deref(), Some("call_99"));
    let part = IncomingContentPart::Refusal {
        refusal: "Cannot comply".to_owned(),
    };
    let msg_with_parts = IncomingChatMessage {
        role: Role::Assistant,
        content: Some(IncomingMessageContent::Parts(vec![part])),
        images: None,
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    };
    assert_eq!(msg_with_parts.text().as_deref(), Some("Cannot comply"));
    let _req_check: ChatCompletionRequest =
        serde_json::from_value(payload).expect("deserialize ChatCompletionRequest directly");
}

#![forbid(unsafe_code)]
//! Strongly-typed Gemini Native and `OpenAI`-compatible wire request structs for `remote_providers`.

use std::sync::Arc;

use serde::Serialize;
use serde_json::Value;

/// Dynamic (`-1`) thinking budget sentinel for Gemini `thinkingConfig.thinkingBudget`.
pub(super) const GEMINI_DYNAMIC_THINKING_BUDGET: i64 = -1;

pub(super) fn empty_json_object() -> Value {
    Value::Object(serde_json::Map::new())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum GeminiWireRole {
    User,
    Model,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct GeminiSystemPart<'a> {
    pub(super) text: &'a str,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct GeminiSystemInstruction<'a> {
    pub(super) parts: Vec<GeminiSystemPart<'a>>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct GeminiFunctionCall<'a> {
    pub(super) name: &'a str,
    pub(super) args: Value,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct GeminiFunctionResponsePayload<'a> {
    pub(super) output: &'a str,
    pub(super) is_error: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct GeminiFunctionResponse<'a> {
    pub(super) name: &'a str,
    pub(super) response: GeminiFunctionResponsePayload<'a>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GeminiInlineData {
    pub(super) mime_type: String,
    pub(super) data: Arc<str>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub(super) enum GeminiPart<'a> {
    Thought {
        thought: bool,
        text: &'a str,
        #[serde(rename = "thoughtSignature", skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
    },
    Text {
        text: String,
    },
    InlineData {
        #[serde(rename = "inlineData")]
        inline_data: GeminiInlineData,
    },
    FunctionCall {
        #[serde(rename = "functionCall")]
        function_call: GeminiFunctionCall<'a>,
        #[serde(rename = "thoughtSignature", skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
    },
    FunctionResponse {
        #[serde(rename = "functionResponse")]
        function_response: GeminiFunctionResponse<'a>,
    },
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct GeminiContent<'a> {
    pub(super) role: GeminiWireRole,
    pub(super) parts: Vec<GeminiPart<'a>>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GeminiThinkingConfig {
    pub(super) include_thoughts: bool,
    pub(super) thinking_budget: i64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GeminiGenerationConfig {
    pub(super) temperature: f32,
    pub(super) top_p: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) thinking_config: Option<GeminiThinkingConfig>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) stop_sequences: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct GeminiFunctionDeclaration<'a> {
    pub(super) name: &'a str,
    pub(super) description: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) parameters: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GeminiToolsEntry<'a> {
    pub(super) function_declarations: Vec<GeminiFunctionDeclaration<'a>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GeminiGenerateContentRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) system_instruction: Option<GeminiSystemInstruction<'a>>,
    pub(super) contents: Vec<GeminiContent<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<GeminiToolsEntry<'a>>,
    pub(super) generation_config: GeminiGenerationConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum OpenAiToolKind {
    Function,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct OpenAiToolFunctionSpec<'a> {
    pub(super) name: &'a str,
    pub(super) description: &'a str,
    pub(super) parameters: Value,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct OpenAiToolSpec<'a> {
    #[serde(rename = "type")]
    pub(super) kind: OpenAiToolKind,
    pub(super) function: OpenAiToolFunctionSpec<'a>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct OpenAiToolCallFunction<'a> {
    pub(super) name: &'a str,
    pub(super) arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct OpenAiAssistantToolCall<'a> {
    pub(super) id: &'a str,
    #[serde(rename = "type")]
    pub(super) kind: OpenAiToolKind,
    pub(super) function: OpenAiToolCallFunction<'a>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct OpenAiImageUrlPayload {
    pub(super) url: String,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct OpenAiInputAudioPayload {
    pub(super) data: Arc<str>,
    pub(super) format: String,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct OpenAiFilePayload {
    pub(super) filename: String,
    pub(super) file_data: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum OpenAiUserContentPart {
    Text {
        text: String,
    },
    ImageUrl {
        image_url: OpenAiImageUrlPayload,
    },
    InputAudio {
        input_audio: OpenAiInputAudioPayload,
    },
    File {
        file: OpenAiFilePayload,
    },
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub(super) enum OpenAiUserContent {
    Text(String),
    Parts(Vec<OpenAiUserContentPart>),
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub(super) enum OpenAiWireMessage<'a> {
    System {
        content: String,
    },
    User {
        content: OpenAiUserContent,
    },
    Assistant {
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning_content: Option<String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<OpenAiAssistantToolCall<'a>>,
    },
    Tool {
        tool_call_id: &'a str,
        content: String,
    },
}

#[derive(Debug, Serialize)]
pub(super) struct OpenAiChatCompletionsRequest<'a> {
    pub(super) model: &'a str,
    pub(super) stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) prompt_cache_key: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) thinking_budget: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) stop: Vec<String>,
    pub(super) messages: Vec<OpenAiWireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<OpenAiToolSpec<'a>>,
}

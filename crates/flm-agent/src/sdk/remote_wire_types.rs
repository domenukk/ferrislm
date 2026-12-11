//! Strongly-typed wire request and SSE payload structs for [`super::remote_wire`].

use serde::Serialize;
use serde_json::Value;

#[derive(Serialize)]
pub(super) struct SseToolCallPayload<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) id: Option<&'a str>,
    pub(super) name: &'a str,
    pub(super) arguments: Value,
}

#[derive(Serialize)]
pub(super) struct OpenAiFunctionCall<'a> {
    pub(super) name: &'a str,
    pub(super) arguments: &'a str,
}

#[derive(Serialize)]
pub(super) struct OpenAiToolCall<'a> {
    pub(super) id: &'a str,
    #[serde(rename = "type")]
    pub(super) call_type: &'static str,
    pub(super) function: OpenAiFunctionCall<'a>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum OpenAiMessage<'a> {
    Text {
        role: &'static str,
        content: String,
    },
    AssistantToolCalls {
        role: &'static str,
        content: Option<String>,
        tool_calls: Vec<OpenAiToolCall<'a>>,
    },
    ToolResult {
        role: &'static str,
        tool_call_id: &'a str,
        content: String,
    },
}

#[derive(Serialize)]
pub(super) struct OpenAiFunctionDef<'a> {
    pub(super) name: &'a str,
    pub(super) description: &'a str,
    pub(super) parameters: Value,
}

#[derive(Serialize)]
pub(super) struct OpenAiToolDef<'a> {
    #[serde(rename = "type")]
    pub(super) tool_type: &'static str,
    pub(super) function: OpenAiFunctionDef<'a>,
}

#[derive(Serialize)]
pub(super) struct OpenAiRequestBody<'a> {
    pub(super) model: &'a str,
    pub(super) messages: Vec<OpenAiMessage<'a>>,
    pub(super) stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<OpenAiToolDef<'a>>,
}

#[derive(Serialize)]
pub(super) struct GeminiTextPart {
    pub(super) text: String,
}

#[derive(Serialize)]
pub(super) struct GeminiFunctionCall<'a> {
    pub(super) name: &'a str,
    pub(super) args: Value,
}

#[derive(Serialize)]
pub(super) struct GeminiFunctionResponsePayload<'a> {
    pub(super) result: &'a str,
    pub(super) is_error: bool,
}

#[derive(Serialize)]
pub(super) struct GeminiFunctionResponse<'a> {
    pub(super) name: &'a str,
    pub(super) response: GeminiFunctionResponsePayload<'a>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum GeminiPart<'a> {
    Thought {
        thought: bool,
        text: String,
        #[serde(rename = "thoughtSignature", skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
    },
    Text {
        text: String,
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

#[derive(Serialize)]
pub(super) struct GeminiContent<'a> {
    pub(super) role: &'static str,
    pub(super) parts: Vec<GeminiPart<'a>>,
}

#[derive(Serialize)]
pub(super) struct GeminiThinkingConfig {
    #[serde(rename = "includeThoughts")]
    pub(super) include_thoughts: bool,
    #[serde(rename = "thinkingBudget")]
    pub(super) thinking_budget: i64,
}

#[derive(Serialize)]
pub(super) struct GeminiGenerationConfig {
    pub(super) temperature: f32,
    #[serde(rename = "topP")]
    pub(super) top_p: f32,
    #[serde(rename = "maxOutputTokens", skip_serializing_if = "Option::is_none")]
    pub(super) max_output_tokens: Option<u32>,
    #[serde(rename = "thinkingConfig", skip_serializing_if = "Option::is_none")]
    pub(super) thinking_config: Option<GeminiThinkingConfig>,
}

#[derive(Serialize)]
pub(super) struct GeminiSystemInstruction {
    pub(super) parts: Vec<GeminiTextPart>,
}

#[derive(Serialize)]
pub(super) struct GeminiFunctionDeclaration<'a> {
    pub(super) name: &'a str,
    pub(super) description: &'a str,
    pub(super) parameters: Value,
}

#[derive(Serialize)]
pub(super) struct GeminiToolBundle<'a> {
    #[serde(rename = "functionDeclarations")]
    pub(super) function_declarations: Vec<GeminiFunctionDeclaration<'a>>,
}

#[derive(Serialize)]
pub(super) struct GeminiRequestBody<'a> {
    pub(super) contents: Vec<GeminiContent<'a>>,
    #[serde(rename = "generationConfig")]
    pub(super) generation_config: GeminiGenerationConfig,
    #[serde(rename = "systemInstruction", skip_serializing_if = "Option::is_none")]
    pub(super) system_instruction: Option<GeminiSystemInstruction>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<GeminiToolBundle<'a>>,
}

#[derive(Clone, Serialize)]
#[serde(tag = "type")]
pub(super) enum AnthropicContentBlock<'a> {
    #[serde(rename = "thinking")]
    Thinking { thinking: String, signature: String },
    #[serde(rename = "redacted_thinking")]
    RedactedThinking { data: String },
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: &'a str,
        content: &'a str,
        is_error: bool,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum AnthropicMessageContent<'a> {
    Text(String),
    Blocks(Vec<AnthropicContentBlock<'a>>),
}

#[derive(Serialize)]
pub(super) struct AnthropicMessage<'a> {
    pub(super) role: &'static str,
    pub(super) content: AnthropicMessageContent<'a>,
}

#[derive(Serialize)]
pub(super) struct AnthropicToolDef<'a> {
    pub(super) name: &'a str,
    pub(super) description: &'a str,
    pub(super) input_schema: Value,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct AnthropicThinkingPayload {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) budget_tokens: u32,
}

#[derive(Serialize)]
pub(super) struct AnthropicRequestBody<'a> {
    pub(super) model: &'a str,
    pub(super) max_tokens: u32,
    pub(super) messages: Vec<AnthropicMessage<'a>>,
    pub(super) stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) thinking: Option<AnthropicThinkingPayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) temperature: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<AnthropicToolDef<'a>>,
}

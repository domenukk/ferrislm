#![forbid(unsafe_code)]
//! `OpenAI`-compatible SSE streaming chunk DTOs and formatters extracted from [`crate::events`].

use serde::{Deserialize, Serialize};

use crate::{
    error::ChatError,
    events::{OPENAI_CHUNK_OBJECT, OPENAI_DONE_MARKER},
    types::{FinishReason, ToolCallId, ToolName, Usage},
};

/// Strongly typed DTO representing an `OpenAI` streaming chunk response frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChunkPayload {
    /// Unique chunk identifier.
    pub id: String,
    /// Object discriminator, always `"chat.completion.chunk"`.
    pub object: String,
    /// Unix creation timestamp.
    pub created: u64,
    /// Model name.
    pub model: String,
    /// Streaming choice deltas.
    pub choices: Vec<OpenAiChunkChoice>,
    /// Optional token usage statistics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<OpenAiChunkUsage>,
}

/// Choice entry in an `OpenAI` streaming chunk DTO.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChunkChoice {
    /// Choice index.
    pub index: u32,
    /// Incremental delta payload.
    pub delta: OpenAiChunkDelta,
    /// Finish reason when generation completes (`null` or finish tag).
    pub finish_reason: Option<String>,
}

/// Content delta payload inside an `OpenAI` chunk choice DTO.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OpenAiChunkDelta {
    /// Content text snippet.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Reasoning thought text snippet.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Incremental tool call deltas.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiChunkToolCall>>,
}

/// Tool invocation delta in an `OpenAI` chunk DTO.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChunkToolCall {
    /// Index of the tool call in the response.
    pub index: u32,
    /// Tool call identifier.
    pub id: String,
    /// Type of tool call, always `"function"`.
    pub r#type: String,
    /// Function invocation delta payload.
    pub function: OpenAiChunkFunction,
}

/// Function invocation payload in an `OpenAI` chunk DTO.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChunkFunction {
    /// Function name.
    pub name: String,
    /// Function JSON arguments string delta.
    pub arguments: String,
}

/// Token usage statistics in an `OpenAI` chunk DTO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChunkUsage {
    /// Prompt tokens count.
    pub prompt_tokens: u32,
    /// Completion tokens count.
    pub completion_tokens: u32,
    /// Total tokens count.
    pub total_tokens: u32,
}

/// Error chunk envelope matching `OpenAI` SSE error frame schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiErrorChunkPayload {
    /// Inner error details.
    pub error: OpenAiErrorChunkDetails,
}

/// Detailed error payload in an `OpenAI` SSE error frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiErrorChunkDetails {
    /// Error message description.
    pub message: String,
    /// Error category type string.
    pub r#type: String,
    /// Typed chat error representation.
    pub code: ChatError,
}

pub(crate) fn sse_delta_chunk(chunk_id: &str, model: &str, timestamp: u64, text: &str) -> String {
    let payload = OpenAiChunkPayload {
        id: chunk_id.to_owned(),
        object: OPENAI_CHUNK_OBJECT.to_owned(),
        created: timestamp,
        model: model.to_owned(),
        choices: vec![OpenAiChunkChoice {
            index: 0,
            delta: OpenAiChunkDelta {
                content: Some(text.to_owned()),
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: None,
        }],
        usage: None,
    };
    match serde_json::to_string(&payload) {
        Ok(json_str) => format!("data: {json_str}\n\n"),
        Err(err) => {
            tracing::error!("failed serializing sse delta chunk: {err}");
            String::new()
        }
    }
}

pub(crate) fn sse_reasoning_chunk(
    chunk_id: &str,
    model: &str,
    timestamp: u64,
    text: &str,
) -> String {
    let payload = OpenAiChunkPayload {
        id: chunk_id.to_owned(),
        object: OPENAI_CHUNK_OBJECT.to_owned(),
        created: timestamp,
        model: model.to_owned(),
        choices: vec![OpenAiChunkChoice {
            index: 0,
            delta: OpenAiChunkDelta {
                content: None,
                reasoning_content: Some(text.to_owned()),
                tool_calls: None,
            },
            finish_reason: None,
        }],
        usage: None,
    };
    match serde_json::to_string(&payload) {
        Ok(json_str) => format!("data: {json_str}\n\n"),
        Err(err) => {
            tracing::error!("failed serializing sse reasoning chunk: {err}");
            String::new()
        }
    }
}

pub(crate) fn sse_tool_call_chunk(
    chunk_id: &str,
    model: &str,
    timestamp: u64,
    id: &ToolCallId,
    name: &ToolName,
    args_delta: &str,
) -> String {
    let payload = OpenAiChunkPayload {
        id: chunk_id.to_owned(),
        object: OPENAI_CHUNK_OBJECT.to_owned(),
        created: timestamp,
        model: model.to_owned(),
        choices: vec![OpenAiChunkChoice {
            index: 0,
            delta: OpenAiChunkDelta {
                content: None,
                reasoning_content: None,
                tool_calls: Some(vec![OpenAiChunkToolCall {
                    index: 0,
                    id: id.as_str().to_owned(),
                    r#type: "function".to_owned(),
                    function: OpenAiChunkFunction {
                        name: name.as_str().to_owned(),
                        arguments: args_delta.to_owned(),
                    },
                }]),
            },
            finish_reason: None,
        }],
        usage: None,
    };
    match serde_json::to_string(&payload) {
        Ok(json_str) => format!("data: {json_str}\n\n"),
        Err(err) => {
            tracing::error!("failed serializing sse tool call chunk: {err}");
            String::new()
        }
    }
}

pub(crate) fn sse_done_chunk(
    chunk_id: &str,
    model: &str,
    timestamp: u64,
    reason: FinishReason,
    usage: &Usage,
) -> String {
    let payload = OpenAiChunkPayload {
        id: chunk_id.to_owned(),
        object: OPENAI_CHUNK_OBJECT.to_owned(),
        created: timestamp,
        model: model.to_owned(),
        choices: vec![OpenAiChunkChoice {
            index: 0,
            delta: OpenAiChunkDelta::default(),
            finish_reason: Some(reason.as_str().to_owned()),
        }],
        usage: Some(OpenAiChunkUsage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            total_tokens: usage.total_tokens,
        }),
    };
    match serde_json::to_string(&payload) {
        Ok(json_str) => format!("data: {json_str}\n\n{OPENAI_DONE_MARKER}"),
        Err(err) => {
            tracing::error!("failed serializing sse done chunk: {err}");
            String::new()
        }
    }
}

pub(crate) fn sse_error_chunk(err: &ChatError) -> String {
    let payload = OpenAiErrorChunkPayload {
        error: OpenAiErrorChunkDetails {
            message: err.to_string(),
            r#type: "chat_error".to_owned(),
            code: err.clone(),
        },
    };
    match serde_json::to_string(&payload) {
        Ok(json_str) => format!("data: {json_str}\n\n"),
        Err(err) => {
            tracing::error!("failed serializing sse error chunk: {err}");
            String::new()
        }
    }
}

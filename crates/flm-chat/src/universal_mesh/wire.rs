//! Strongly-typed wire DTOs shared across `universal_mesh` HTTP, SSE, and JSON-RPC 2.0 handlers.

use flm_agent::mcp::transport::jsonrpc::{JSONRPC_INTERNAL_ERROR, JSONRPC_VERSION, JsonRpcError};
use serde::Serialize;
use serde_json::Value;

use super::McpJsonRpcResponse;

/// JSON-RPC 2.0 error code for MCP authentication/session failures (`-32001`).
pub(super) const JSONRPC_MCP_SESSION_OR_AUTH_ERROR: i64 = -32001;

/// JSON-RPC 2.0 error code for cancelled MCP requests (`-32800`).
pub(super) const JSONRPC_MCP_CANCELLED_ERROR: i64 = -32800;

/// HTTP error message detail inside `{"error": {"message": ...}}`.
#[derive(Debug, Serialize)]
pub(super) struct MeshHttpErrorDetail {
    pub(super) message: String,
}

/// Canonical `{"error": {"message": ...}}` HTTP error body returned by mesh routes.
#[derive(Debug, Serialize)]
pub(super) struct MeshHttpErrorEnvelope {
    pub(super) error: MeshHttpErrorDetail,
}

impl MeshHttpErrorEnvelope {
    #[must_use]
    pub(super) fn from_message(message: impl Into<String>) -> Self {
        Self {
            error: MeshHttpErrorDetail {
                message: message.into(),
            },
        }
    }
}

/// Strongly-typed JSON-RPC 2.0 error envelope serialized directly by Axum HTTP handlers.
#[derive(Debug, Serialize)]
pub(super) struct McpJsonRpcErrorEnvelope {
    jsonrpc: &'static str,
    id: Value,
    error: JsonRpcError,
}

impl McpJsonRpcErrorEnvelope {
    #[must_use]
    pub(super) fn new(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            id,
            error: JsonRpcError::new(code, message),
        }
    }
}

/// Encodes a strongly-typed JSON-RPC 2.0 success [`McpJsonRpcResponse`].
#[must_use]
pub(super) fn mcp_jsonrpc_ok<T: Serialize>(id: Value, payload: &T) -> McpJsonRpcResponse {
    match serde_json::to_value(payload) {
        Ok(result) => McpJsonRpcResponse {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: Some(result),
            error: None,
        },
        Err(err) => mcp_jsonrpc_err(
            id,
            JSONRPC_INTERNAL_ERROR,
            format!("Failed serializing MCP result payload: {err}"),
        ),
    }
}

/// Encodes a strongly-typed JSON-RPC 2.0 error [`McpJsonRpcResponse`].
#[must_use]
pub(super) fn mcp_jsonrpc_err(
    id: Value,
    code: i64,
    message: impl Into<String>,
) -> McpJsonRpcResponse {
    let err_obj = JsonRpcError::new(code, message);
    let error_value = match serde_json::to_value(&err_obj) {
        Ok(val) => val,
        Err(ser_err) => {
            tracing::warn!(error = %ser_err, "failed serializing JsonRpcError");
            Value::String(err_obj.message)
        }
    };
    McpJsonRpcResponse {
        jsonrpc: JSONRPC_VERSION.to_owned(),
        id,
        result: None,
        error: Some(error_value),
    }
}

/// Initial SSE `"endpoint"` announcement payload (`type: "session.ready"`).
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct McpSessionReadyEvent<'a> {
    #[serde(rename = "type")]
    pub(super) event_type: &'static str,
    pub(super) session_id: &'a str,
    pub(super) protocol_version: &'a str,
}

/// Builtin `app_node_status` MCP tool response payload.
#[derive(Debug, Serialize)]
pub(super) struct AppNodeStatusResponse<'a> {
    pub(super) node_label: &'a str,
    pub(super) caller: Option<String>,
    pub(super) execution_path: &'static str,
    pub(super) max_context_length: u32,
    pub(super) conversation_count: usize,
    pub(super) registered_tool_count: usize,
    pub(super) mcp_self_injection_ready: bool,
}

/// Conversation entry inside `app_list_conversations` MCP tool response.
#[derive(Debug, Serialize)]
pub(super) struct AppConversationSummaryItem {
    pub(super) id: String,
    pub(super) title: String,
}

/// Builtin `app_list_conversations` MCP tool response payload.
#[derive(Debug, Serialize)]
pub(super) struct AppListConversationsResponse<'a> {
    pub(super) node_label: &'a str,
    pub(super) conversations: Vec<AppConversationSummaryItem>,
}

/// Wrapper object returned when a peer MCP tool emits plain non-JSON text.
#[derive(Debug, Serialize)]
pub(super) struct PlainTextToolOutput<'a> {
    pub(super) output: &'a str,
}

/// Single Gemini SSE candidate content part.
#[derive(Debug, Serialize)]
pub(super) struct GeminiSsePart<'a> {
    pub(super) text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) thought: Option<bool>,
}

/// Gemini SSE candidate content object.
#[derive(Debug, Serialize)]
pub(super) struct GeminiSseContent<'a> {
    pub(super) role: &'static str,
    pub(super) parts: [GeminiSsePart<'a>; 1],
}

/// Gemini SSE candidate wrapper.
#[derive(Debug, Serialize)]
pub(super) struct GeminiSseCandidate<'a> {
    pub(super) content: GeminiSseContent<'a>,
}

/// Gemini SSE stream chunk (`{"candidates": [...]}`).
#[derive(Debug, Serialize)]
pub(super) struct GeminiSseChunk<'a> {
    pub(super) candidates: [GeminiSseCandidate<'a>; 1],
}

impl<'a> GeminiSseChunk<'a> {
    #[must_use]
    pub(super) const fn model_part(text: &'a str, thought: Option<bool>) -> Self {
        Self {
            candidates: [GeminiSseCandidate {
                content: GeminiSseContent {
                    role: "model",
                    parts: [GeminiSsePart { text, thought }],
                },
            }],
        }
    }
}

/// `OpenAI` SSE delta payload (`reasoning_content`, `content`, or empty `{}` on finish).
#[derive(Debug, Default, Serialize)]
pub(super) struct OpenAiSseDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) content: Option<&'a str>,
}

/// `OpenAI` SSE choice entry.
#[derive(Debug, Serialize)]
pub(super) struct OpenAiSseChoice<'a> {
    pub(super) index: u32,
    pub(super) delta: OpenAiSseDelta<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) finish_reason: Option<&'static str>,
}

/// `OpenAI` SSE stream chunk (`{"choices": [...]}`).
#[derive(Debug, Serialize)]
pub(super) struct OpenAiSseChunk<'a> {
    pub(super) choices: [OpenAiSseChoice<'a>; 1],
}

impl<'a> OpenAiSseChunk<'a> {
    #[must_use]
    pub(super) const fn reasoning(reasoning: &'a str) -> Self {
        Self {
            choices: [OpenAiSseChoice {
                index: 0,
                delta: OpenAiSseDelta {
                    reasoning_content: Some(reasoning),
                    content: None,
                },
                finish_reason: None,
            }],
        }
    }

    #[must_use]
    pub(super) const fn content(content: &'a str) -> Self {
        Self {
            choices: [OpenAiSseChoice {
                index: 0,
                delta: OpenAiSseDelta {
                    reasoning_content: None,
                    content: Some(content),
                },
                finish_reason: None,
            }],
        }
    }

    #[must_use]
    pub(super) const fn finish_stop() -> Self {
        Self {
            choices: [OpenAiSseChoice {
                index: 0,
                delta: OpenAiSseDelta {
                    reasoning_content: None,
                    content: None,
                },
                finish_reason: Some("stop"),
            }],
        }
    }
}

/// Model card inside `GET /v1/models`.
#[derive(Debug, Serialize)]
pub(super) struct OpenAiModelCard<'a> {
    pub(super) id: String,
    pub(super) object: &'static str,
    pub(super) owned_by: &'a str,
}

/// Response body of `GET /v1/models`.
#[derive(Debug, Serialize)]
pub(super) struct OpenAiModelListResponse<'a> {
    pub(super) object: &'static str,
    pub(super) data: [OpenAiModelCard<'a>; 1],
}

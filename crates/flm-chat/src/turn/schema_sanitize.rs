//! Thin re-export of canonical [`flm_agent::agent_loop::sanitize_schema_for_provider`] plus stop-sequence helpers (`L81.H`, `L104.D.2`, `L181.A`).

#![forbid(unsafe_code)]

use flm_agent::ToolCallingStyle;
pub use flm_agent::agent_loop::{
    DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS, DEFAULT_GOVERNOR_REMAINING_TOKENS, ProviderSchemaTarget,
    THINKING_BUDGET_TOOL_HEADROOM_TOKENS, compute_clamped_thinking_budget,
    sanitize_schema_for_provider,
};

use crate::names::{MODEL_SUBSTR_35B, MODEL_SUBSTR_DEEPSEEK, MODEL_SUBSTR_QWEN};

/// Stop token closing a canonical `<tool_call>` XML block (`L81.H`).
pub const STOP_SEQ_TOOL_CALL_END: &str = flm_agent::parsing::TAG_TOOL_CALL_END;

/// Stop token closing a `<think>` block when reasoning is suppressed (`L81.H`).
pub const STOP_SEQ_THINK_END: &str = flm_agent::parsing::TAG_THINK_END;

const SUBSTR_GEMINI: &str = "gemini";
const SUBSTR_GEMINI_API_HOST: &str = "generativelanguage.googleapis.com";
const SUBSTR_CLAUDE: &str = "claude";
const SUBSTR_ANTHROPIC: &str = "anthropic";

/// Infers the [`ProviderSchemaTarget`] dialect from a resolved [`crate::remote_providers::ApiProviderProtocol`],
/// endpoint URL, and model identifier (`L81.H`).
#[must_use]
pub fn resolve_provider_schema_target(
    protocol: crate::remote_providers::ApiProviderProtocol,
    endpoint_url: &str,
    model_id: &str,
) -> ProviderSchemaTarget {
    let ep_lower = endpoint_url.to_ascii_lowercase();
    let model_lower = model_id.to_ascii_lowercase();
    if protocol == crate::remote_providers::ApiProviderProtocol::GeminiNative
        || ep_lower.contains(SUBSTR_GEMINI_API_HOST)
        || model_lower.contains(SUBSTR_GEMINI)
    {
        ProviderSchemaTarget::Gemini
    } else if protocol == crate::remote_providers::ApiProviderProtocol::AnthropicMessages
        || ep_lower.contains(SUBSTR_ANTHROPIC)
        || model_lower.contains(SUBSTR_CLAUDE)
        || model_lower.contains(SUBSTR_ANTHROPIC)
    {
        ProviderSchemaTarget::Anthropic
    } else {
        ProviderSchemaTarget::OpenAi
    }
}

/// Computes dynamic stop sequences (`</tool_call>`, `</think>`) based on the active tool-calling style
/// and thinking configuration (`L81.H`).
#[must_use]
pub fn dynamic_stop_sequences_for_style(
    style: ToolCallingStyle,
    enable_thinking: Option<bool>,
) -> Vec<String> {
    let mut stops = Vec::new();
    if style != ToolCallingStyle::None {
        stops.push(STOP_SEQ_TOOL_CALL_END.to_owned());
    }
    if enable_thinking == Some(false) {
        stops.push(STOP_SEQ_THINK_END.to_owned());
    }
    stops
}

/// Computes dynamic stop sequences (`</tool_call>`, `</think>`) for local / `flm-serve` prompted-parser
/// models based on `model_id`, active tools, and thinking configuration (`L81.H`).
#[must_use]
pub fn dynamic_stop_sequences_for_model(
    model_id: &str,
    has_tools: bool,
    enable_thinking: Option<bool>,
) -> Vec<String> {
    let lower = model_id.to_ascii_lowercase();
    let style = if !has_tools {
        ToolCallingStyle::None
    } else if lower.contains(MODEL_SUBSTR_QWEN)
        || lower.contains(MODEL_SUBSTR_35B)
        || lower.contains(MODEL_SUBSTR_DEEPSEEK)
    {
        ToolCallingStyle::PromptedParser
    } else {
        ToolCallingStyle::Native
    };
    dynamic_stop_sequences_for_style(style, enable_thinking)
}

/// Computes outbound `stop` sequences for a remote HTTP request.
///
/// External cloud providers (`OpenAI`, Anthropic, Gemini, Groq, Mistral, `DeepSeek`, `OpenRouter`)
/// use native structured tool/thinking APIs and must NEVER receive XML stop sequences (`</tool_call>`,
/// `</think>`). Stop sequences are emitted only when targeting an `flm-serve` endpoint.
#[must_use]
pub fn provider_stop_sequences(
    is_flm_serve: bool,
    model_id: &str,
    has_tools: bool,
    enable_thinking: Option<bool>,
) -> Vec<String> {
    if is_flm_serve {
        dynamic_stop_sequences_for_model(model_id, has_tools, enable_thinking)
    } else {
        Vec::new()
    }
}

/// Normalizes a raw MCP `inputSchema` (such as empty `{}` or Pydantic `$defs` + `anyOf` schemas)
/// into a canonical self-contained root `{"type": "object", "properties": {...}}` schema (`L104.D.2`).
#[must_use]
pub fn normalize_mcp_input_schema(schema: &serde_json::Value) -> serde_json::Value {
    sanitize_schema_for_provider(schema, ProviderSchemaTarget::Anthropic)
}

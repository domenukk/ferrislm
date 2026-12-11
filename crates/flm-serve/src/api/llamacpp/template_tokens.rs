//! Template rendering (`POST /apply-template`) and token counting endpoints (`L137.F.1`).
//!
//! Implements `docs/design/llama_cpp_parity.md` §6.1:
//! - `POST /apply-template` rendering `messages` + `tools` via `flm_tokenizer::chat_template` without inference
//! - `POST /v1/chat/completions/input_tokens` and `POST /chat/completions/input_tokens`
//! - `POST /v1/responses/input_tokens` and `POST /responses/input_tokens`
//! - `POST /v1/messages/count_tokens` and `POST /messages/count_tokens`

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{Json, body::Bytes, extract::State, http::HeaderMap};
use flm_tokenizer::chat_template::{ThinkingOption, ToolSpec};
use serde::{Deserialize, Serialize};

use crate::{
    api::{
        anthropic::{MessagesRequest, build_anthropic_tool_specs, parse_anthropic_messages},
        dto::{
            ChatCompletionRequest, ChatCompletionTool, IncomingChatMessage, ResponseFormat,
            ToolChoice,
        },
        prep::{
            chat_template_for, convert_tools_to_specs, parse_incoming_roles, render_chat_prompt,
        },
        responses::{ResponseToolSpec, build_chat_messages, decode_responses_request},
    },
    backend::InferenceBackend,
    error::ApiError,
    names,
    state::AppState,
};

/// Optional `chat_template_kwargs` object accepted by `POST /apply-template`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ApplyTemplateKwargs {
    /// Whether thinking mode is enabled in the chat template.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

/// Request payload for `POST /apply-template`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ApplyTemplateRequest {
    /// Conversation messages to render through the active chat template.
    #[serde(default)]
    pub messages: Vec<IncomingChatMessage>,
    /// Optional tool declarations to inject into the system/tool preamble.
    #[serde(default)]
    pub tools: Option<Vec<ChatCompletionTool>>,
    /// Optional tool choice policy.
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,
    /// Whether to append the assistant generation prompt suffix (defaults to `true`).
    #[serde(default)]
    pub add_generation_prompt: Option<bool>,
    /// Explicit thinking toggle (`true` / `false`).
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Optional `llama.cpp` / `vLLM` `chat_template_kwargs` (`{"enable_thinking": true}`).
    #[serde(default)]
    pub chat_template_kwargs: Option<ApplyTemplateKwargs>,
    /// Optional reasoning effort (`"none"`, `"low"`, `"medium"`, `"high"`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional structured output format directive.
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
}

/// Response payload for `POST /apply-template`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplyTemplateResponse {
    /// Rendered prompt text produced by the model's chat template without executing inference.
    pub prompt: String,
}

/// Token count response payload for `/v1/chat/completions/input_tokens` and `/v1/responses/input_tokens`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputTokensCountResponse {
    /// Wire object discriminator (`"input_tokens"` or `"response.input_tokens"`).
    pub object: String,
    /// Number of input tokens after chat template and tool rendering.
    pub input_tokens: usize,
    /// Alias matching total prompt token count.
    pub total_tokens: usize,
    /// Encoded token IDs for the rendered prompt.
    pub tokens: Vec<u32>,
    /// Rendered prompt string that was tokenized.
    pub prompt: String,
}

/// Token count response payload for Anthropic-compatible `POST /v1/messages/count_tokens`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicCountTokensResponse {
    /// Number of input tokens in the rendered Anthropic conversation and tool declarations.
    pub input_tokens: usize,
    /// Encoded token IDs for the rendered prompt.
    pub tokens: Vec<u32>,
}

/// Render an [`ApplyTemplateRequest`] into a prompt string using `backend`'s chat template.
///
/// # Errors
/// Returns [`ApiError`] if `messages` is empty or chat template rendering fails.
pub fn render_apply_template(
    request: &ApplyTemplateRequest,
    backend: &dyn InferenceBackend,
) -> Result<String, ApiError> {
    if request.messages.is_empty() {
        return Err(ApiError::bad_request(names::MSG_EMPTY_MESSAGES));
    }

    let effective_thinking = request.enable_thinking.or_else(|| {
        request
            .chat_template_kwargs
            .as_ref()
            .and_then(|kw| kw.enable_thinking)
    });

    let chat_req = ChatCompletionRequest {
        messages: request.messages.clone(),
        tools: request.tools.clone(),
        tool_choice: request.tool_choice.clone(),
        enable_thinking: effective_thinking,
        reasoning_effort: request.reasoning_effort.clone(),
        response_format: request.response_format.clone(),
        ..ChatCompletionRequest::default()
    };

    let chat_messages = parse_incoming_roles(&chat_req.messages);
    let (tool_specs, tool_enabled) = convert_tools_to_specs(&chat_req);
    let add_generation_prompt = !matches!(request.add_generation_prompt, Some(false));

    if add_generation_prompt {
        render_chat_prompt(
            &chat_req,
            backend,
            &chat_messages,
            &tool_specs,
            tool_enabled,
        )
    } else {
        let thinking = match chat_req.effective_enable_thinking() {
            Some(true) => ThinkingOption::On,
            _ => ThinkingOption::Off,
        };
        let tpl = chat_template_for(backend, thinking)?;
        let res = if tool_enabled && !tool_specs.is_empty() {
            tpl.render_with_tools(&chat_messages, &tool_specs, false)
        } else {
            tpl.render(&chat_messages, false)
        };
        res.map_err(|e| {
            ApiError::internal(
                format!("Chat template rendering failed: {e}"),
                names::ERROR_TYPE_TEMPLATE,
            )
        })
    }
}

/// Handle `POST /apply-template` without running model inference.
///
/// # Errors
/// Returns [`ApiError`] if `messages` is empty or template rendering fails.
pub async fn handle_apply_template(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ApplyTemplateRequest>,
) -> Result<Json<ApplyTemplateResponse>, ApiError> {
    let prompt = render_apply_template(&request, state.backend.as_ref())?;
    Ok(Json(ApplyTemplateResponse { prompt }))
}

/// Handle `POST /v1/chat/completions/input_tokens` and `POST /chat/completions/input_tokens`.
///
/// # Errors
/// Returns [`ApiError`] if `messages` is empty, template rendering fails, or tokenization fails.
pub async fn handle_chat_completions_input_tokens(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Json<InputTokensCountResponse>, ApiError> {
    if request.messages.is_empty() {
        return Err(ApiError::bad_request(names::MSG_EMPTY_MESSAGES));
    }
    let chat_messages = parse_incoming_roles(&request.messages);
    let (tool_specs, tool_enabled) = convert_tools_to_specs(&request);
    let prompt = render_chat_prompt(
        &request,
        state.backend.as_ref(),
        &chat_messages,
        &tool_specs,
        tool_enabled,
    )?;
    let tokens = state.backend.encode(&prompt, false).map_err(|e| {
        ApiError::internal(
            format!("Prompt tokenization failed: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    let input_tokens = tokens.len();

    Ok(Json(InputTokensCountResponse {
        object: "input_tokens".to_owned(),
        input_tokens,
        total_tokens: input_tokens,
        tokens,
        prompt,
    }))
}

/// Handle `POST /v1/responses/input_tokens` and `POST /responses/input_tokens`.
///
/// # Errors
/// Returns [`ApiError`] if payload decoding, template rendering, or tokenization fails.
pub async fn handle_responses_input_tokens(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<InputTokensCountResponse>, ApiError> {
    let req = decode_responses_request(&headers, &body)?;
    let messages = build_chat_messages(&req);
    if messages.is_empty() {
        return Err(ApiError::bad_request("input must not be empty"));
    }

    let tool_specs: Vec<ToolSpec> = req.tools.as_ref().map_or_else(Vec::new, |ts| {
        ts.iter()
            .filter_map(ResponseToolSpec::to_tool_spec)
            .collect()
    });

    let thinking_opt = if req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_ref())
        .is_some_and(|e| !e.trim().is_empty() && !e.eq_ignore_ascii_case("none"))
    {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };

    let tmpl = chat_template_for(state.backend.as_ref(), thinking_opt)?;
    let prompt = tmpl
        .render_with_tools(&messages, &tool_specs, true)
        .map_err(|e| {
            ApiError::internal(
                format!("Responses template render failed: {e}"),
                names::ERROR_TYPE_TEMPLATE,
            )
        })?;

    let tokens = state.backend.encode(&prompt, false).map_err(|e| {
        ApiError::internal(
            format!("Responses tokenization failed: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    let input_tokens = tokens.len();

    Ok(Json(InputTokensCountResponse {
        object: "response.input_tokens".to_owned(),
        input_tokens,
        total_tokens: input_tokens,
        tokens,
        prompt,
    }))
}

/// Handle `POST /v1/messages/count_tokens` and `POST /messages/count_tokens`.
///
/// # Errors
/// Returns [`ApiError`] if `messages` is empty, template rendering fails, or tokenization fails.
pub async fn handle_messages_count_tokens(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MessagesRequest>,
) -> Result<Json<AnthropicCountTokensResponse>, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }

    let (chat_messages, media_slots) = parse_anthropic_messages(&req)?;
    let tool_specs = build_anthropic_tool_specs(&req);
    let thinking_enabled = req.thinking.as_ref().is_some_and(|t| {
        t.r#type.eq_ignore_ascii_case("enabled") || t.r#type.eq_ignore_ascii_case("adaptive")
    }) || req
        .output_config
        .as_ref()
        .and_then(|o| o.effort.as_ref())
        .is_some_and(|e| !e.trim().is_empty() && !e.eq_ignore_ascii_case("low"));

    let thinking_opt = if thinking_enabled {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };

    let tmpl = chat_template_for(state.backend.as_ref(), thinking_opt)?;
    let prompt = tmpl
        .render_with_tools(&chat_messages, &tool_specs, true)
        .map_err(|e| {
            ApiError::internal(
                format!("Anthropic template render failed: {e}"),
                names::ERROR_TYPE_TEMPLATE,
            )
        })?;

    let mut tokens = state.backend.encode(&prompt, false).map_err(|e| {
        ApiError::internal(
            format!("Anthropic tokenization failed: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    for slot in &media_slots {
        let t_dim = usize::from(slot.grid.t);
        let h_dim = usize::from(slot.grid.h);
        let w_dim = usize::from(slot.grid.w);
        let grid_tokens = t_dim.saturating_mul(h_dim).saturating_mul(w_dim);
        tokens.resize(tokens.len().saturating_add(grid_tokens), 0);
    }
    let input_tokens = tokens.len();

    Ok(Json(AnthropicCountTokensResponse {
        input_tokens,
        tokens,
    }))
}

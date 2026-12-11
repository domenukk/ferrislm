//! Anthropic `POST /v1/messages` compatible endpoint & `AnthropicStreamConverter` (`L106.C.1`).
//!
//! Supports polymorphic `ContentBlockParam` (`text`, `image` base64/URL, `thinking` + `signature`,
//! `tool_use`, `tool_result`), `tools`, `tool_choice` (`auto`, `any`, `none`, `tool`),
//! `thinking` (`enabled` / `disabled` / `adaptive` + `budget_tokens`), `output_config.effort`,
//! and SSE streaming via `AnthropicStreamConverter`.

#![forbid(unsafe_code)]

use std::{
    sync::{Arc, atomic::Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};
use flm_agent::{StreamEvent, StreamingToolParser};
use flm_tokenizer::chat_template::{ChatRole, ThinkingOption, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    api::{chat_non_stream::infer_thinking_from_prompt, prep::chat_template_for},
    error::ApiError,
    names,
    state::{AppState, REQUEST_COUNTER},
};

mod anthropic_tail;
mod messages_parse;
use anthropic_tail::{
    ANTHROPIC_THINKING_SIGNATURE, ANTHROPIC_TYPE_MESSAGE, AnthropicMessageDeltaBody,
    AnthropicMessageDeltaUsage, AnthropicMessageStartBody, AnthropicMessageStartUsage,
    AnthropicSseBlockDelta, AnthropicSseContentBlock, AnthropicSseEvent, AnthropicStreamTask,
    EmptyJsonObject, spawn_anthropic_sse_stream,
};
pub(crate) use messages_parse::parse_anthropic_messages;

/// System prompt in `POST /v1/messages` (accepts plain string or array of system blocks).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystemPrompt {
    /// Single system string.
    Text(String),
    /// Array of system content blocks.
    Blocks(Vec<SystemContentBlock>),
}

impl AnthropicSystemPrompt {
    /// Concatenates all system text blocks.
    #[must_use]
    pub fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Blocks(blocks) => blocks
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

/// System content block in `POST /v1/messages`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemContentBlock {
    /// Block type (typically `"text"`).
    #[serde(default)]
    pub r#type: String,
    /// System instruction text.
    pub text: String,
}

/// Image source descriptor for Anthropic `image` content blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicImageSource {
    /// Source type (`"base64"` or `"url"`).
    pub r#type: String,
    /// Optional MIME type (`"image/png"`, `"image/jpeg"`).
    #[serde(default)]
    pub media_type: Option<String>,
    /// Base64 data when `type == "base64"`.
    #[serde(default)]
    pub data: Option<String>,
    /// Image URL when `type == "url"`.
    #[serde(default)]
    pub url: Option<String>,
}

/// Polymorphic input content block in `AnthropicMessageParam` (`L106.C.1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlockParam {
    /// Text block.
    Text {
        /// Text payload.
        text: String,
    },
    /// Image attachment block (base64 or URL).
    Image {
        /// Image source descriptor.
        source: AnthropicImageSource,
    },
    /// Assistant thinking block with optional cryptographic signature.
    Thinking {
        /// Reasoning text.
        thinking: String,
        /// Optional signature string.
        #[serde(default)]
        signature: Option<String>,
    },
    /// Assistant tool invocation block.
    ToolUse {
        /// Unique tool call ID.
        id: String,
        /// Invoked tool name.
        name: String,
        /// Structured JSON arguments.
        input: Value,
    },
    /// User tool result observation block.
    ToolResult {
        /// Correlated `tool_use` ID.
        tool_use_id: String,
        /// Tool execution result text or content blocks.
        #[serde(default)]
        content: Option<Value>,
        /// Whether the tool execution returned an error.
        #[serde(default)]
        is_error: Option<bool>,
    },
}

/// Flexible message content accepting a plain string or array of [`ContentBlockParam`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicMessageContent {
    /// Plain text string.
    Text(String),
    /// Structured content block array.
    Blocks(Vec<ContentBlockParam>),
}

/// Individual conversation message in `MessagesRequest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicMessageParam {
    /// Message role (`"user"` or `"assistant"`).
    pub role: String,
    /// Message content.
    pub content: AnthropicMessageContent,
}

/// Tool definition in `MessagesRequest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicTool {
    /// Tool function name.
    pub name: String,
    /// Optional human-readable description.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema for input arguments.
    #[serde(default)]
    pub input_schema: Value,
}

/// Tool choice directive (`auto`, `any`, `none`, `tool`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicToolChoice {
    /// Selection mode (`"auto"`, `"any"`, `"none"`, `"tool"`).
    pub r#type: String,
    /// Forced tool name when `type == "tool"`.
    #[serde(default)]
    pub name: Option<String>,
}

/// Thinking configuration (`enabled` / `disabled` / `adaptive` + `budget_tokens`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicThinkingConfig {
    /// Mode (`"enabled"`, `"disabled"`, `"adaptive"`).
    pub r#type: String,
    /// Optional token budget for thinking.
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

/// Output effort configuration (`low` / `medium` / `high` / `max`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicOutputConfig {
    /// Effort level (`"low"`, `"medium"`, `"high"`, `"max"`).
    #[serde(default)]
    pub effort: Option<String>,
}

/// Request schema for `POST /v1/messages` (`L106.C.1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagesRequest {
    /// Target model name.
    #[serde(default)]
    pub model: Option<String>,
    /// Maximum output tokens to generate.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Optional system prompt.
    #[serde(default)]
    pub system: Option<AnthropicSystemPrompt>,
    /// Conversation history.
    pub messages: Vec<AnthropicMessageParam>,
    /// Available tools.
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    /// Tool selection policy.
    #[serde(default)]
    pub tool_choice: Option<AnthropicToolChoice>,
    /// Thinking configuration.
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    /// Output configuration (`effort`).
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
    /// Whether to stream via SSE (`event: <type>\ndata: <json>\n\n`).
    #[serde(default)]
    pub stream: Option<bool>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-k sampling cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Custom stop sequences.
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
}

/// Output content block in `MessagesResponse`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicResponseContentBlock {
    /// Thinking block emitted before text or tool calls.
    Thinking {
        /// Reasoning text.
        thinking: String,
        /// Verification signature.
        signature: String,
    },
    /// Text block.
    Text {
        /// Generated text.
        text: String,
    },
    /// Tool invocation block.
    ToolUse {
        /// Tool call ID (`"toolu_..."`).
        id: String,
        /// Tool name.
        name: String,
        /// Parsed JSON arguments object.
        input: Value,
    },
}

/// Token usage report in `MessagesResponse`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicUsage {
    /// Prompt input tokens.
    pub input_tokens: usize,
    /// Generated output tokens.
    pub output_tokens: usize,
}

/// Non-streaming response for `POST /v1/messages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessagesResponse {
    /// Unique message identifier (`"msg_..."`).
    pub id: String,
    /// Object type (`"message"`).
    pub r#type: String,
    /// Role (`"assistant"`).
    pub role: String,
    /// Model name.
    pub model: String,
    /// Ordered content blocks (`thinking`, `text`, `tool_use`).
    pub content: Vec<AnthropicResponseContentBlock>,
    /// Stop reason (`"end_turn"`, `"max_tokens"`, `"tool_use"`, `"stop_sequence"`).
    pub stop_reason: Option<String>,
    /// Matched stop sequence if `stop_reason == "stop_sequence"`.
    pub stop_sequence: Option<String>,
    /// Token usage counters.
    pub usage: AnthropicUsage,
}

/// Converter emitting Anthropic SSE frames (`event: <type>\ndata: <json>\n\n`, `L106.C.1`).
#[derive(Debug, Default)]
pub struct AnthropicStreamConverter {
    next_block_index: usize,
}

/// Parameters for formatting an Anthropic SSE stream.
#[derive(Debug, Clone)]
pub struct AnthropicStreamParams<'a> {
    /// Unique message identifier (e.g. `msg_...`).
    pub msg_id: &'a str,
    /// Model name handling the request.
    pub model: &'a str,
    /// Number of input prompt tokens.
    pub input_tokens: usize,
    /// Number of output generated tokens.
    pub output_tokens: usize,
    /// Optional reasoning / thinking content emitted before response text.
    pub reasoning: Option<&'a str>,
    /// Accumulated assistant text content.
    pub text: &'a str,
    /// Emitted tool calls with call ID, function name, and parsed arguments.
    pub tool_calls: &'a [(String, String, Value)],
    /// Stream termination reason (e.g. `end_turn`, `tool_use`, `max_tokens`).
    pub stop_reason: &'a str,
}

impl AnthropicStreamConverter {
    /// Creates a new [`AnthropicStreamConverter`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_block_index: 0,
        }
    }

    fn format_sse_event(event: &AnthropicSseEvent<'_>) -> String {
        let event_type = event.event_type();
        let payload = serde_json::to_string(event).unwrap_or_else(|err| {
            tracing::debug!("failed to serialize SSE data payload: {err}");
            "{}".to_owned()
        });
        format!("event: {event_type}\ndata: {payload}\n\n")
    }

    /// Formats a full sequence of Anthropic SSE events for a completed generation turn.
    #[must_use]
    pub fn build_sse_stream(&mut self, params: &AnthropicStreamParams<'_>) -> String {
        let mut out = String::new();
        out.push_str(&Self::format_sse_event(&AnthropicSseEvent::MessageStart {
            message: AnthropicMessageStartBody {
                id: params.msg_id,
                message_type: ANTHROPIC_TYPE_MESSAGE,
                role: names::ROLE_ASSISTANT,
                model: params.model,
                content: [],
                stop_reason: None,
                stop_sequence: None,
                usage: AnthropicMessageStartUsage {
                    input_tokens: params.input_tokens,
                    output_tokens: 0,
                },
            },
        }));

        if let Some(think_text) = params.reasoning.filter(|r| !r.is_empty()) {
            let idx = self.next_block_index;
            self.next_block_index = self.next_block_index.saturating_add(1);
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockStart {
                    index: idx,
                    content_block: AnthropicSseContentBlock::Thinking { thinking: "" },
                },
            ));
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockDelta {
                    index: idx,
                    delta: AnthropicSseBlockDelta::Thinking {
                        thinking: think_text,
                    },
                },
            ));
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockDelta {
                    index: idx,
                    delta: AnthropicSseBlockDelta::Signature {
                        signature: ANTHROPIC_THINKING_SIGNATURE,
                    },
                },
            ));
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockStop { index: idx },
            ));
        }

        if !params.text.is_empty() || (params.reasoning.is_none() && params.tool_calls.is_empty()) {
            let idx = self.next_block_index;
            self.next_block_index = self.next_block_index.saturating_add(1);
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockStart {
                    index: idx,
                    content_block: AnthropicSseContentBlock::Text { text: "" },
                },
            ));
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockDelta {
                    index: idx,
                    delta: AnthropicSseBlockDelta::Text { text: params.text },
                },
            ));
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockStop { index: idx },
            ));
        }

        for (call_id, call_name, call_input) in params.tool_calls {
            let idx = self.next_block_index;
            self.next_block_index = self.next_block_index.saturating_add(1);
            let partial_json = serde_json::to_string(call_input).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "failed to serialize Anthropic tool call input");
                "{}".to_owned()
            });
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockStart {
                    index: idx,
                    content_block: AnthropicSseContentBlock::ToolUse {
                        id: call_id,
                        name: call_name,
                        input: EmptyJsonObject {},
                    },
                },
            ));
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockDelta {
                    index: idx,
                    delta: AnthropicSseBlockDelta::InputJson {
                        partial_json: &partial_json,
                    },
                },
            ));
            out.push_str(&Self::format_sse_event(
                &AnthropicSseEvent::ContentBlockStop { index: idx },
            ));
        }

        out.push_str(&Self::format_sse_event(&AnthropicSseEvent::MessageDelta {
            delta: AnthropicMessageDeltaBody {
                stop_reason: params.stop_reason,
                stop_sequence: None,
            },
            usage: AnthropicMessageDeltaUsage {
                output_tokens: params.output_tokens,
            },
        }));
        out.push_str(&Self::format_sse_event(&AnthropicSseEvent::MessageStop));
        out
    }
}

fn render_anthropic_template(
    template: &flm_tokenizer::chat_template::ChatTemplate,
    messages: &[flm_tokenizer::chat_template::ChatMessage],
    tool_specs: &[ToolSpec],
) -> Result<String, ApiError> {
    if tool_specs.is_empty() {
        template.render(messages, true)
    } else {
        template.render_with_tools(messages, tool_specs, true)
    }
    .map_err(|e| {
        ApiError::internal(
            format!("Anthropic template render failed: {e}"),
            names::ERROR_TYPE_TEMPLATE,
        )
    })
}

fn render_and_lower_anthropic_prompt(
    backend: &dyn crate::backend::InferenceBackend,
    chat_messages: &[flm_tokenizer::chat_template::ChatMessage],
    media_slots: Vec<flm_tokenizer::MediaSlot>,
    tool_specs: &[ToolSpec],
    think_opt: ThinkingOption,
) -> Result<(String, flm_tokenizer::PromptPlan, usize), ApiError> {
    let template = chat_template_for(backend, think_opt)?;
    let prompt = render_anthropic_template(&template, chat_messages, tool_specs)?;
    if chat_messages
        .iter()
        .any(flm_tokenizer::chat_template::ChatMessage::has_media)
    {
        let inline_images: Vec<Option<Vec<u8>>> = media_slots
            .into_iter()
            .map(|slot| match slot.source {
                flm_tokenizer::MediaSource::Bytes(bytes) if !bytes.is_empty() => Some(bytes),
                _ => slot.resolve_payload_bytes(),
            })
            .collect();
        let (sentinel_messages, attachments) =
            crate::api::multimodal_plan::substitute_media_parts_with_sentinels(
                chat_messages,
                &inline_images,
                &[],
                &[],
            );
        let sentinel_prompt = render_anthropic_template(&template, &sentinel_messages, tool_specs)?;
        let plan = crate::api::multimodal_plan::lower_rendered_sentinels_for_backend(
            backend,
            &sentinel_prompt,
            &attachments,
        )
        .map_err(|e| {
            ApiError::internal(
                format!("Anthropic prompt encode failed: {e}"),
                names::ERROR_TYPE_TOKENIZER,
            )
        })?;
        let total_len = plan.len();
        return Ok((prompt, plan, total_len));
    }
    let prompt_tokens = backend.encode(&prompt, true).map_err(|e| {
        ApiError::internal(
            format!("Anthropic prompt encode failed: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    let input_tokens = prompt_tokens.len();
    Ok((
        prompt,
        flm_tokenizer::PromptPlan::from_tokens(prompt_tokens),
        input_tokens,
    ))
}

/// Helper to build tool specs from Anthropic request.
pub(crate) fn build_anthropic_tool_specs(req: &MessagesRequest) -> Vec<ToolSpec> {
    req.tools.as_ref().map_or_else(Vec::new, |tools| {
        tools
            .iter()
            .map(|t| {
                ToolSpec::new(
                    t.name.clone(),
                    t.description.as_deref().unwrap_or("").to_owned(),
                    if t.input_schema.is_null() {
                        ToolSpec::empty_parameters()
                    } else {
                        t.input_schema.clone()
                    },
                )
            })
            .collect()
    })
}

/// Helper to parse output stream events into reasoning, content, and tool calls.
fn extract_anthropic_events(
    full_text: &str,
    tool_specs: Vec<ToolSpec>,
    initial_thinking: bool,
) -> (String, String, Vec<(String, String, Value)>) {
    let mut parser = StreamingToolParser::new()
        .with_initial_thinking(initial_thinking)
        .with_tools(tool_specs);
    let mut events = parser.push(full_text);
    events.extend(parser.finish());

    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut tool_calls_acc = Vec::new();

    for ev in events {
        match ev {
            StreamEvent::Reasoning(r) => reasoning_acc.push_str(&r),
            StreamEvent::Content(c) => content_acc.push_str(&c),
            StreamEvent::ToolCall(tc) => {
                if tc.is_complete {
                    let id = format!("toolu_{:04x}", tc.index.saturating_add(1));
                    let name = tc.name.unwrap_or_else(|| "tool".to_owned());
                    let args = tc
                        .parsed_arguments
                        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                    tool_calls_acc.push((id, name, args));
                }
            }
        }
    }
    (reasoning_acc, content_acc, tool_calls_acc)
}

fn record_anthropic_quota(
    state: &AppState,
    client_ext: Option<&axum::Extension<crate::middleware::auth::AuthenticatedClient>>,
    input_tokens: usize,
    output_tokens: usize,
) {
    let Some(axum::Extension(auth_client)) = client_ext else {
        return;
    };
    match state.key_ring() {
        Ok(ring) => {
            if let Some(key) = ring.find_by_client(auth_client) {
                let total_u64 = (input_tokens as u64).saturating_add(output_tokens as u64);
                let usage = state.quota_tracker.record_tokens(key, total_u64);
                tracing::trace!(recorded_tokens = ?usage, "Recorded anthropic quota usage");
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed to acquire key_ring for quota tracking");
        }
    }
}

/// Handler for `POST /v1/messages` (`L106.C.1`, `L128.A.1`).
fn resolve_anthropic_thinking_options(
    req: &MessagesRequest,
    backend: &dyn crate::backend::InferenceBackend,
) -> Result<(Option<usize>, bool), ApiError> {
    let reasoning_budget = req
        .thinking
        .as_ref()
        .and_then(|t| t.budget_tokens)
        .or_else(|| {
            req.output_config
                .as_ref()
                .and_then(|oc| oc.effort.as_deref())
                .and_then(crate::api::reasoning_budget::parse_reasoning_effort_to_budget)
        });
    crate::api::reasoning_budget::validate_thinking_channel_if_budget_requested(
        reasoning_budget,
        backend,
    )?;

    let thinking_on = req
        .thinking
        .as_ref()
        .is_some_and(|t| matches!(t.r#type.as_str(), "enabled" | "adaptive"))
        || req.output_config.as_ref().is_some_and(|oc| {
            oc.effort
                .as_deref()
                .is_some_and(|e| matches!(e, "low" | "medium" | "high" | "max"))
        });
    Ok((reasoning_budget, thinking_on))
}

struct AnthropicSyncParams {
    prompt: String,
    prompt_plan: flm_tokenizer::PromptPlan,
    cfg: flm_common::GenerationConfig,
    max_tokens: usize,
    greedy: bool,
    tool_specs: Vec<ToolSpec>,
    stop_seqs: Vec<String>,
    reasoning_budget: Option<usize>,
    input_tokens: usize,
    resolved_backend: Arc<dyn crate::backend::InferenceBackend>,
}

async fn resolve_anthropic_backend(
    state: &Arc<AppState>,
    requested_model: Option<&str>,
) -> Result<Arc<dyn crate::backend::InferenceBackend>, ApiError> {
    if state.backend.hosted_model_entries().len() > 1 {
        let state_for_switch = Arc::clone(state);
        let model_owned = requested_model.map(str::to_owned);
        tokio::task::spawn_blocking(move || {
            state_for_switch.resolve_backend_for_model(model_owned.as_deref())
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Multi-model Anthropic switch failed: {join_err}"),
                names::ERROR_TYPE_SERVER,
            )
        })?
    } else {
        state.resolve_backend_for_model(requested_model)
    }
}

fn find_trailing_stop_match<'a>(
    accumulated: &str,
    prev_len: usize,
    stop_seqs: &'a [String],
) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for seq in stop_seqs {
        if seq.is_empty() {
            continue;
        }
        let raw_window_start = prev_len.saturating_sub(seq.len());
        let window_start = accumulated.floor_char_boundary(raw_window_start);
        if let Some(window) = accumulated.get(window_start..)
            && let Some(rel_idx) = window.find(seq.as_str())
        {
            let abs_pos = window_start.saturating_add(rel_idx);
            if best.is_none_or(|(best_pos, _)| abs_pos < best_pos) {
                best = Some((abs_pos, seq.as_str()));
            }
        }
    }
    best
}

fn run_anthropic_sync_generation(
    state: &Arc<AppState>,
    params: &AnthropicSyncParams,
    caller_cancelled: &Arc<std::sync::atomic::AtomicBool>,
) -> Result<(String, usize, Option<String>), ApiError> {
    let prefill_cancel_guard =
        flm_runtime::ActivePrefillCancelGuard::enter(Arc::clone(caller_cancelled));
    let mut output_tokens = 0usize;
    let mut accumulated = String::new();
    let mut utf8_decoder = crate::detokenize::Utf8ByteDecoder::new();
    let mut matched_stop: Option<String> = None;

    let infer_guard = state.acquire_inference_lock();
    state.track_prompt_tokens(params.input_tokens);
    let active_backend = params.resolved_backend.as_ref();
    let dfa = if crate::api::reasoning_budget::model_has_thinking_channel(active_backend) {
        Some(
            crate::api::reasoning_budget::build_thinking_dfa_for_generation(
                params.reasoning_budget,
                active_backend,
            ),
        )
    } else {
        None
    };
    let raw_out = crate::api::reasoning_budget::with_active_thinking_dfa(dfa, || {
        active_backend.generate_stream_with_plan(
            &params.prompt,
            &crate::backend::StreamGenerationOptions {
                prompt_plan: &params.prompt_plan,
                config: Some(&params.cfg),
                max_tokens: Some(params.max_tokens),
                seed: None,
                greedy: params.greedy,
                tools: &params.tool_specs,
                tool_choice: None,
                session_id: None,
            },
            &mut |tok_str, tok_id| {
                if state.is_shutting_down()
                    || caller_cancelled.load(Ordering::Acquire)
                    || tok_id == u32::MAX
                {
                    return Ok(false);
                }
                output_tokens = output_tokens.saturating_add(1);
                if let Some(piece) = utf8_decoder.feed_token(tok_str) {
                    let prev_len = accumulated.len();
                    accumulated.push_str(&piece);
                    if let Some((pos, stop_match)) =
                        find_trailing_stop_match(&accumulated, prev_len, &params.stop_seqs)
                    {
                        accumulated.truncate(pos);
                        matched_stop = Some(stop_match.to_owned());
                        return Ok(false);
                    }
                }
                Ok(output_tokens < params.max_tokens)
            },
        )
    })
    .map_err(|e| {
        ApiError::internal(
            format!("Anthropic generation failed: {e}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })?;
    state.track_completion_tokens(output_tokens);
    drop(infer_guard);
    drop(prefill_cancel_guard);

    if matched_stop.is_none()
        && let Some(tail) = utf8_decoder.flush()
    {
        let prev_len = accumulated.len();
        accumulated.push_str(&tail);
        if let Some((pos, stop_match)) =
            find_trailing_stop_match(&accumulated, prev_len, &params.stop_seqs)
        {
            accumulated.truncate(pos);
            matched_stop = Some(stop_match.to_owned());
        }
    }

    let full_text = if accumulated.is_empty() && matched_stop.is_none() {
        raw_out
    } else {
        accumulated
    };
    Ok((full_text, output_tokens, matched_stop))
}

fn assemble_anthropic_content_blocks(
    reasoning_opt: Option<String>,
    clean_content: String,
    tool_calls_acc: Vec<(String, String, Value)>,
) -> Vec<AnthropicResponseContentBlock> {
    let mut content_blocks = Vec::new();
    if let Some(r_text) = reasoning_opt {
        content_blocks.push(AnthropicResponseContentBlock::Thinking {
            thinking: r_text,
            signature: "sig_ferrislm_v1".to_owned(),
        });
    }
    if !clean_content.is_empty() || (content_blocks.is_empty() && tool_calls_acc.is_empty()) {
        content_blocks.push(AnthropicResponseContentBlock::Text {
            text: clean_content,
        });
    }
    for (id, name, input) in tool_calls_acc {
        content_blocks.push(AnthropicResponseContentBlock::ToolUse { id, name, input });
    }
    content_blocks
}
/// Handle `POST /v1/messages` (`Anthropic` Messages API).
///
/// # Errors
/// Returns [`ApiError`] if messages are empty, image base64 is invalid, or generation fails.
pub async fn handle_anthropic_messages(
    State(state): State<Arc<AppState>>,
    client_ext: Option<axum::Extension<crate::middleware::auth::AuthenticatedClient>>,
    headers: http::HeaderMap,
    Json(mut req): Json<MessagesRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request(names::MSG_EMPTY_MESSAGES));
    }

    let (chat_messages, media_slots) = parse_anthropic_messages(&req)?;
    let last_user_text: String = match chat_messages
        .iter()
        .rev()
        .find(|m| m.role == ChatRole::User)
    {
        Some(m) => m.text_cow().into_owned(),
        None => String::new(),
    };
    let routing_trace = crate::api::models::resolve_routed_model_selector(
        &state,
        &headers,
        req.model.as_deref(),
        &last_user_text,
        last_user_text.len().div_ceil(4).max(16),
    )
    .await?;
    if let Some(ref trace) = routing_trace {
        req.model = Some(trace.final_model_id.clone());
    }
    let active_backend = resolve_anthropic_backend(&state, req.model.as_deref()).await?;
    let (reasoning_budget, thinking_on) =
        resolve_anthropic_thinking_options(&req, active_backend.as_ref())?;
    let tool_specs = build_anthropic_tool_specs(&req);

    let think_opt = if thinking_on {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };
    let (prompt, prompt_plan, input_tokens) = render_and_lower_anthropic_prompt(
        active_backend.as_ref(),
        &chat_messages,
        media_slots,
        &tool_specs,
        think_opt,
    )?;

    let requested_max_tokens = req
        .max_tokens
        .unwrap_or(state.config.default_max_tokens)
        .min(state.config.max_tokens_cap);
    let model = req
        .model
        .unwrap_or_else(|| active_backend.model_name().to_owned());
    let (max_tokens, mut budget_reservation) = state.authorize_and_reserve_model_quota(
        client_ext.as_ref().map(|axum::Extension(c)| c),
        Some(model.as_str()),
        input_tokens,
        requested_max_tokens,
    )?;

    let mut cfg = active_backend.default_gen_config();
    cfg.max_new_tokens = Some(max_tokens);
    cfg.temperature = f64::from(req.temperature.unwrap_or(0.0));
    cfg.top_p = f64::from(req.top_p.unwrap_or(1.0));
    if let Some(k) = req.top_k {
        cfg.top_k = k;
    }

    let mut stop_seqs = req.stop_sequences.clone().unwrap_or_else(Vec::new);
    let internal_turn_close_marker = match active_backend.chat_template_style() {
        Ok(style) => {
            let marker = style.turn_close_marker();
            if !marker.is_empty() && !stop_seqs.iter().any(|s| s == marker) {
                stop_seqs.push(marker.to_owned());
                Some(marker.to_owned())
            } else {
                None
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "chat template style unavailable for Anthropic stop markers");
            None
        }
    };
    let seq_num = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let subsec_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let msg_id = format!("msg_{seq_num:08x}_{}", subsec_nanos & 0xFFFF);
    let greedy = req.temperature.unwrap_or(0.0) <= 0.0;
    let initial_thinking = infer_thinking_from_prompt(&prompt) == ThinkingOption::On || thinking_on;

    if req.stream.unwrap_or(false) {
        let mut resp = spawn_anthropic_sse_stream(
            state,
            AnthropicStreamTask {
                prompt,
                prompt_plan,
                cfg,
                max_tokens,
                greedy,
                tool_specs,
                stop_seqs,
                internal_turn_close_marker,
                model,
                msg_id,
                input_tokens,
                initial_thinking,
                reasoning_budget,
                budget_reservation,
                resolved_backend: Some(active_backend),
            },
        );
        if let Some(ref trace) = routing_trace {
            crate::api::models::stamp_routing_trace_headers(&mut resp, trace);
        }
        return Ok(resp);
    }

    let caller_cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let req_guard =
        crate::state::RequestGuard::new(Arc::clone(&state), Arc::clone(&caller_cancelled));
    let state_for_worker = Arc::clone(&state);
    let cancel_for_worker = Arc::clone(&caller_cancelled);
    let sync_params = AnthropicSyncParams {
        prompt,
        prompt_plan,
        cfg,
        max_tokens,
        greedy,
        tool_specs: tool_specs.clone(),
        stop_seqs,
        reasoning_budget,
        input_tokens,
        resolved_backend: active_backend,
    };
    let (full_text, output_tokens, matched_stop) = tokio::task::spawn_blocking(move || {
        run_anthropic_sync_generation(&state_for_worker, &sync_params, &cancel_for_worker)
    })
    .await
    .map_err(|e| {
        ApiError::internal(
            format!("Anthropic inference worker task failed: {e}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })??;
    drop(req_guard);

    let (reasoning_acc, content_acc, tool_calls_acc) =
        extract_anthropic_events(&full_text, tool_specs, initial_thinking);

    let (user_matched_stop, stopped_on_internal_turn_close) = match matched_stop {
        Some(seq) if internal_turn_close_marker.as_deref() == Some(seq.as_str()) => (None, true),
        other => (other, false),
    };
    let stop_reason = if !tool_calls_acc.is_empty() {
        "tool_use"
    } else if user_matched_stop.is_some() {
        "stop_sequence"
    } else if stopped_on_internal_turn_close {
        "end_turn"
    } else if output_tokens >= max_tokens {
        "max_tokens"
    } else {
        "end_turn"
    };

    let reasoning_opt = (!reasoning_acc.trim().is_empty()).then(|| reasoning_acc.trim().to_owned());
    let clean_content = content_acc.trim().to_owned();
    if let Some(ref mut reservation) = budget_reservation {
        let total_u64 = (input_tokens.saturating_add(output_tokens)) as u64;
        let usage = reservation.commit_actual(total_u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed anthropic messages quota usage"
        );
    } else {
        record_anthropic_quota(&state, client_ext.as_ref(), input_tokens, output_tokens);
    }

    let content_blocks =
        assemble_anthropic_content_blocks(reasoning_opt, clean_content, tool_calls_acc);

    let mut resp = Json(MessagesResponse {
        id: msg_id,
        r#type: "message".to_owned(),
        role: "assistant".to_owned(),
        model,
        content: content_blocks,
        stop_reason: Some(stop_reason.to_owned()),
        stop_sequence: user_matched_stop,
        usage: AnthropicUsage {
            input_tokens,
            output_tokens,
        },
    })
    .into_response();
    if let Some(ref trace) = routing_trace {
        crate::api::models::stamp_routing_trace_headers(&mut resp, trace);
    }
    Ok(resp)
}

pub use handle_anthropic_messages as handle_messages;

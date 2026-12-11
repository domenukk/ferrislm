//! Wire data transfer objects (DTOs) for `OpenAI`-compatible REST API endpoints.
//!
//! Enforces `docs/design/serve.md` §16.6: wire schemas match the byte-level contract pinned
//! by existing server behavior.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

pub use crate::api::{multimodal_dto::*, tool_dto::*};

/// Role of the message author.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// System or developer instruction message (`"system"` or `"developer"`).
    #[serde(alias = "developer", alias = "SYSTEM", alias = "DEVELOPER")]
    System,
    /// User prompt message.
    #[serde(alias = "USER")]
    User,
    /// Assistant response message.
    #[serde(alias = "ASSISTANT")]
    Assistant,
    /// Tool invocation response message.
    #[serde(alias = "TOOL")]
    Tool,
}

impl Role {
    /// Alias for [`Self::System`] matching the `OpenAI` `"developer"` role (`L104.C.2`).
    pub const DEVELOPER: Self = Self::System;
}

/// Status of the service health.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthStatus {
    /// Service is healthy and operational.
    Ok,
    /// Service is returning an error or not ready.
    Error,
}

/// Reason the completion finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Normal completion.
    Stop,
    /// Model emitted tool calls.
    ToolCalls,
    /// Reached maximum token limit.
    Length,
    /// Filtered by moderation policy.
    ContentFilter,
    /// Generation was cancelled.
    Cancel,
}

/// Response schema for `GET /v1/models` listing available models.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelListResponse {
    /// Object type identifier, always `"list"`.
    pub object: String,
    /// List of available model entries.
    pub data: Vec<ModelEntry>,
}

/// Advertised modality and feature capabilities for a locally served model entry (`L208.B`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilitiesDto {
    /// Whether the model accepts visual image inputs.
    #[serde(default)]
    pub vision: bool,
    /// Whether the model accepts audio inputs.
    #[serde(default)]
    pub audio: bool,
    /// Whether the model accepts video inputs.
    #[serde(default)]
    pub video: bool,
    /// Whether the model supports tool / function calling.
    #[serde(default)]
    pub tools: bool,
    /// Whether the model supports reasoning / thinking blocks.
    #[serde(default)]
    pub thinking: bool,
    /// Optional model architecture family slug.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
}

/// Summary descriptor of one locally hosted model returned by [`crate::backend::InferenceBackend::hosted_model_entries`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostedModelSummary {
    /// Model identifier exposed in `GET /v1/models`.
    pub id: String,
    /// Optional capability metadata (`None` for legacy single-model wire compatibility).
    pub capabilities: Option<ModelCapabilitiesDto>,
}

/// A single model entry descriptor in [`ModelListResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Identifier of the model.
    pub id: String,
    /// Object type identifier, always `"model"`.
    pub object: String,
    /// Unix timestamp of creation.
    pub created: u64,
    /// Owning organization or system.
    pub owned_by: String,
    /// Cluster node slugs (`"local"` and/or paired peer names) hosting this model (`L162.B.1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flm_cluster_nodes: Vec<String>,
    /// Optional modality and feature capabilities advertised for this model (`L208.B`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<ModelCapabilitiesDto>,
}

pub use crate::routes::chat::{UnsupportedField, validate_unsupported_chat_fields};

/// Streaming options for `POST /v1/chat/completions` (`docs/design/serve.md` §16.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StreamOptions {
    /// Whether to emit a final SSE chunk with `choices: []` and token `usage` before `data: [DONE]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
}

/// Flexible wire representation for `logprobs` accepting boolean or count values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WireLogprobs {
    /// Boolean flag (`true` / `false`).
    Bool(bool),
    /// Numeric top-logprobs count (`0..=20`).
    Count(u8),
}

impl WireLogprobs {
    /// Return whether logprobs were enabled in the request.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Count(_) => true,
        }
    }
}

/// Request schema for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    /// Target model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Array of input conversation messages.
    pub messages: Vec<IncomingChatMessage>,
    /// Sampling temperature (default: 1.0).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling probability cutoff (top-p).
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-k token cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Maximum new tokens to generate.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Modern `OpenAI` alias for `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Whether to stream partial message deltas via SSE.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Options for streaming response chunks (`include_usage`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    /// Number of completions to generate (only n=1 is supported).
    #[serde(default)]
    pub n: Option<usize>,
    /// Modify likelihood of specified tokens appearing in completion (unsupported).
    #[serde(default)]
    pub logit_bias: Option<std::collections::HashMap<String, f32>>,
    /// Whether to return log probabilities of output tokens (unsupported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<WireLogprobs>,
    /// Number of most likely tokens to return at each token position (unsupported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<usize>,
    /// `OpenAI` latency/processing tier selection (unsupported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Seed for deterministic random sampling.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Enforce greedy argmax sampling.
    #[serde(default)]
    pub greedy: Option<bool>,
    /// Available tools that the model may call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ChatCompletionTool>>,
    /// Policy governing tool selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Whether parallel tool execution is permitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// Constrained structured output format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// Whether detailed reasoning (`<think>`) mode is enabled (default: `false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// `OpenAI` standard `reasoning_effort` (`"none"|"minimal"|"low"|"medium"|"high"`, `L106.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// `OpenAI` nested `reasoning` configuration (`{"effort": "high"}`, `L106.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ChatReasoningConfig>,
    /// Optional reasoning budget tokens (llama.cpp `reasoning_budget_tokens`, `L140.C.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget_tokens: Option<usize>,
    /// Optional thinking budget tokens (llama.cpp `thinking_budget_tokens`, `L140.C.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget_tokens: Option<usize>,
    /// Optional reasoning budget tokens (`reasoning_budget`, `L140.C.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<usize>,
    /// Optional template kwargs passed to chat templating engine (`L143.A.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<std::collections::HashMap<String, serde_json::Value>>,
    /// Optional stop sequence or array of up to 4 stop sequences (`L102.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopSequence>,
    /// Optional frequency penalty in `[-2.0, 2.0]` (`L102.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    /// Optional presence penalty in `[-2.0, 2.0]` (`L102.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// Legacy multi-candidate completion count (`best_of > 1` is rejected with `400 Bad Request`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_of: Option<usize>,
    /// End-user identifier for abuse monitoring and audit logging (`L102.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Min-p probability threshold relative to the top token probability (`[0.0, 1.0]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    /// Locally typical sampling mass cutoff (`(0.0, 1.0]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,
    /// Top-n-sigma cutoff threshold (`> 0.0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_n_sigma: Option<f32>,
    /// DRY repetition penalty multiplier (`>= 0.0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,
    /// DRY exponential base (`>= 1.0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_base: Option<f32>,
    /// DRY minimum allowed repetition length before penalty applies (`>= 1`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_allowed_length: Option<i64>,
    /// DRY token history window (`-1` for full context, `>= 0` for explicit window, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_penalty_last_n: Option<i32>,
    /// DRY sequence-breaker entries (`L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_sequence_breakers: Option<Vec<crate::api::completion_dto::DrySequenceBreaker>>,
    /// XTC removal probability (`[0.0, 1.0]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtc_probability: Option<f32>,
    /// XTC probability threshold (`(0.0, 0.5]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtc_threshold: Option<f32>,
    /// Mirostat mode (`0` disabled, `2` Mirostat v2, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat: Option<i32>,
    /// Mirostat target entropy `tau` (`> 0.0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat_tau: Option<f32>,
    /// Mirostat learning rate `eta` (`(0.0, 1.0]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat_eta: Option<f32>,
    /// Explicit sampler stage ordering (`L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samplers: Option<Vec<String>>,
    /// Top token probabilities count per step (`0..=20`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_probs: Option<i64>,
    /// Repetition penalty (`> 0.0`, `L140.C.4`).
    #[serde(
        default,
        alias = "repetition_penalty",
        skip_serializing_if = "Option::is_none"
    )]
    pub repeat_penalty: Option<f32>,
    /// Repetition penalty token window (`-1` or `>= 0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<i32>,
    /// Optional GBNF grammar text specification (`L143.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,
    /// Lazy grammar trigger patterns (`L143.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar_triggers: Option<Vec<GrammarTrigger>>,
    /// Preserved token strings that must not be split (`L143.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserved_tokens: Option<Vec<String>>,
    /// Optional JSON schema object (`L143.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<serde_json::Value>,
    /// Include `timings` on every streamed SSE chunk (`L145.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings_per_token: Option<bool>,
    /// Per-request `LoRA` adapter overrides (`[{"id": 0, "scale": 0.5}]`, `L145.D.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
    /// Requested output modalities (`["text"]`, `["text", "audio"]`, `["text", "image"]`, `L207.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<OutputModality>>,
    /// Audio output configuration (`voice`, `format`) when `modalities` includes `"audio"` (`L207.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<ChatAudioOutputConfig>,
}

/// Grammar trigger type variant for lazy grammar activation (`L143.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarTriggerType {
    /// String word trigger (exact substring match).
    Word,
    /// Regular expression pattern trigger.
    Pattern,
    /// Token identifier trigger.
    Token,
}

/// Grammar trigger specification for lazy activation (`L143.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrammarTrigger {
    /// Trigger type: `word`, `pattern`, or `token`.
    #[serde(rename = "type")]
    pub trigger_type: GrammarTriggerType,
    /// String representation of trigger word, regex pattern, or token ID.
    pub value: String,
    /// Optional explicit token ID if trigger type is `token`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<u32>,
}

#[cfg(not(target_arch = "wasm32"))]
impl GrammarTrigger {
    /// Convert this trigger into an engine [`flm_engine::grammar::LazyTriggerSpec`].
    #[must_use]
    pub fn to_engine_spec(&self) -> flm_engine::grammar::LazyTriggerSpec {
        match self.trigger_type {
            GrammarTriggerType::Word => {
                flm_engine::grammar::LazyTriggerSpec::Word(self.value.clone())
            }
            GrammarTriggerType::Pattern => {
                flm_engine::grammar::LazyTriggerSpec::Pattern(self.value.clone())
            }
            GrammarTriggerType::Token => {
                let tid = match self.token {
                    Some(t) => t,
                    None => match self.value.parse::<u32>() {
                        Ok(t) => t,
                        Err(err) => {
                            tracing::debug!(error = %err, "invalid token trigger id");
                            0
                        }
                    },
                };
                flm_engine::grammar::LazyTriggerSpec::Token(tid)
            }
        }
    }
}

/// Nested `OpenAI` `reasoning` configuration (`{"effort": "low"|"medium"|"high"}`, `L106.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ChatReasoningConfig {
    /// Reasoning effort level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
}

/// Flexible `OpenAI` `stop` parameter supporting either a single string or an array of up to 4 strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopSequence {
    /// Single stop string.
    Single(String),
    /// Multiple stop strings.
    Multiple(Vec<String>),
}

impl StopSequence {
    /// Convert this [`StopSequence`] into a list of non-empty stop strings.
    #[must_use]
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            Self::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

impl ChatCompletionRequest {
    /// Extract a borrowed [`crate::api::completion_dto::WireExtendedSamplerFields`] view from this request.
    #[must_use]
    pub fn extended_sampler_fields(
        &self,
    ) -> crate::api::completion_dto::WireExtendedSamplerFields<'_> {
        crate::api::completion_dto::WireExtendedSamplerFields {
            min_p: self.min_p,
            typical_p: self.typical_p,
            top_n_sigma: self.top_n_sigma,
            dry_multiplier: self.dry_multiplier,
            dry_base: self.dry_base,
            dry_allowed_length: self.dry_allowed_length,
            dry_penalty_last_n: self.dry_penalty_last_n,
            dry_sequence_breakers: self.dry_sequence_breakers.as_deref(),
            xtc_probability: self.xtc_probability,
            xtc_threshold: self.xtc_threshold,
            mirostat: self.mirostat,
            mirostat_tau: self.mirostat_tau,
            mirostat_eta: self.mirostat_eta,
            samplers: self.samplers.as_deref(),
            n_probs: self.n_probs,
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: self.repeat_last_n,
        }
    }

    /// Return the effective maximum completion token limit (`max_completion_tokens` takes
    /// precedence over deprecated `max_tokens`, matching the `OpenAI` Chat Completions API).
    #[must_use]
    pub const fn effective_max_tokens(&self) -> Option<usize> {
        match self.max_completion_tokens {
            Some(limit) => Some(limit),
            None => self.max_tokens,
        }
    }

    /// Return whether an unsupported `logit_bias` parameter was provided.
    #[must_use]
    pub const fn has_unsupported_logit_bias(&self) -> bool {
        self.logit_bias.is_some()
    }

    /// Return the requested `logprobs` setting, if provided.
    #[must_use]
    pub const fn logprobs(&self) -> Option<bool> {
        match self.logprobs {
            Some(lp) => Some(lp.is_enabled()),
            None => None,
        }
    }

    /// Return the requested `top_logprobs` count, if provided.
    #[must_use]
    pub const fn top_logprobs(&self) -> Option<usize> {
        self.top_logprobs
    }

    /// Return the requested `service_tier` string, if provided.
    #[must_use]
    pub fn service_tier(&self) -> Option<&str> {
        self.service_tier.as_deref()
    }

    /// Return the requested [`StreamOptions`], if configured.
    #[must_use]
    pub const fn stream_options(&self) -> Option<StreamOptions> {
        self.stream_options
    }

    /// Return whether `stream_options.include_usage` is enabled.
    #[must_use]
    pub const fn include_usage(&self) -> bool {
        matches!(
            self.stream_options,
            Some(StreamOptions {
                include_usage: Some(true)
            })
        )
    }

    /// Configure [`StreamOptions`] (`include_usage`) on this request.
    #[must_use]
    pub const fn with_stream_options(mut self, options: StreamOptions) -> Self {
        self.stream_options = Some(options);
        self
    }

    /// Configure `logprobs` on this request.
    #[must_use]
    pub const fn with_logprobs(mut self, logprobs: bool) -> Self {
        self.logprobs = Some(WireLogprobs::Bool(logprobs));
        self
    }

    /// Configure `top_logprobs` on this request.
    #[must_use]
    pub const fn with_top_logprobs(mut self, top_logprobs: usize) -> Self {
        self.top_logprobs = Some(top_logprobs);
        self
    }

    /// Configure `service_tier` on this request.
    #[must_use]
    pub fn with_service_tier(mut self, service_tier: impl Into<String>) -> Self {
        self.service_tier = Some(service_tier.into());
        self
    }

    /// Return effective thinking toggle combining `enable_thinking`, `reasoning_effort`, and `reasoning.effort` (`L106.C.1`).
    #[must_use]
    pub fn effective_enable_thinking(&self) -> Option<bool> {
        if let Some(b) = self.enable_thinking {
            return Some(b);
        }
        if let Some(ref kwargs) = self.chat_template_kwargs
            && let Some(serde_json::Value::Bool(b)) = kwargs
                .get("enable_thinking")
                .or_else(|| kwargs.get("think"))
                .or_else(|| kwargs.get("reasoning"))
        {
            return Some(*b);
        }
        let effort = self
            .reasoning_effort
            .as_deref()
            .or_else(|| self.reasoning.as_ref().and_then(|r| r.effort.as_deref()));
        match effort.map(str::to_ascii_lowercase).as_deref() {
            Some("none" | "off" | "disabled" | "false") => Some(false),
            Some("minimal" | "low" | "medium" | "high" | "max" | "true") => Some(true),
            _ => None,
        }
    }

    /// Return effective Harmony (`gpt-oss`) reasoning effort combining `reasoning_effort`,
    /// `reasoning.effort`, `chat_template_kwargs["reasoning_effort"]`, and `enable_thinking`
    /// (`enable_thinking: false` -> `Low`, default -> `Medium`).
    #[must_use]
    pub fn effective_harmony_reasoning_effort(
        &self,
    ) -> flm_tokenizer::chat_template::HarmonyReasoningEffort {
        const KEY_REASONING_EFFORT: &str = "reasoning_effort";
        let raw_effort = self
            .reasoning_effort
            .as_deref()
            .or_else(|| self.reasoning.as_ref().and_then(|r| r.effort.as_deref()))
            .or_else(|| {
                self.chat_template_kwargs
                    .as_ref()
                    .and_then(|kw| kw.get(KEY_REASONING_EFFORT))
                    .and_then(serde_json::Value::as_str)
            });
        if let Some(effort) =
            raw_effort.and_then(flm_tokenizer::chat_template::HarmonyReasoningEffort::parse_lossy)
        {
            return effort;
        }
        match self.effective_enable_thinking() {
            Some(false) => flm_tokenizer::chat_template::HarmonyReasoningEffort::Low,
            Some(true) | None => flm_tokenizer::chat_template::HarmonyReasoningEffort::Medium,
        }
    }

    /// Return effective reasoning budget tokens if specified on this request (`L140.C.3`).
    #[must_use]
    pub fn effective_reasoning_budget(&self) -> Option<usize> {
        if let Some(b) = self.reasoning_budget_tokens {
            return Some(b);
        }
        if let Some(b) = self.thinking_budget_tokens {
            return Some(b);
        }
        if let Some(b) = self.reasoning_budget {
            return Some(b);
        }
        if let Some(ref effort) = self.reasoning_effort
            && let Some(b) = crate::api::reasoning_budget::parse_reasoning_effort_to_budget(effort)
        {
            return Some(b);
        }
        if let Some(ref r) = self.reasoning
            && let Some(ref effort) = r.effort
            && let Some(b) = crate::api::reasoning_budget::parse_reasoning_effort_to_budget(effort)
        {
            return Some(b);
        }
        None
    }

    /// Validate that no unsupported `OpenAI` parameters were requested.
    ///
    /// # Errors
    /// Returns [`UnsupportedField`] if an unsupported parameter is present.
    pub fn validate_supported_fields(&self) -> Result<(), UnsupportedField> {
        validate_unsupported_chat_fields(self)
    }
}

/// Incoming wire content part for `OpenAI` multimodal requests (`docs/design/multimodal_tokenizer.md` §4.4, `L93.C.1`, `L104.C.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IncomingContentPart {
    /// Text content part (`"text"`, `"input_text"`, or `"output_text"`).
    #[serde(alias = "input_text", alias = "output_text")]
    Text {
        /// Text string.
        text: String,
    },
    /// Assistant refusal content part (`"refusal"`).
    Refusal {
        /// Refusal text string.
        refusal: String,
    },
    /// Image attachment content part.
    ImageUrl {
        /// Image URL or base64 data payload.
        image_url: ImageUrlPayload,
    },
    /// Audio attachment content part (`audio_url`).
    AudioUrl {
        /// Audio URL or base64 data payload.
        audio_url: AudioUrlPayload,
    },
    /// OpenAI-compatible `input_audio` attachment content part (`{"data": "<base64>", "format": "wav"}`, `L93.C.1`).
    InputAudio {
        /// Base64 audio payload and format descriptor.
        input_audio: InputAudioPayload,
    },
    /// Video attachment content part (`video_url`).
    VideoUrl {
        /// Video URL or base64 data payload.
        video_url: VideoUrlPayload,
    },
    /// OpenAI-compatible `file` / document attachment content part (`{"filename": "doc.pdf", "file_data": "..."}`, `L93.C.1`).
    File {
        /// File attachment descriptor.
        file: FileContentPayload,
    },
}

/// Payload for `image_url` content parts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrlPayload {
    /// URL, file path, or base64 data URI (`data:image/jpeg;base64,...`).
    pub url: String,
    /// Detail level (`auto`, `low`, `high`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Payload for `audio_url` content parts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioUrlPayload {
    /// Audio URL or base64 data URI.
    pub url: String,
}

fn default_input_audio_format() -> String {
    "wav".to_owned()
}

/// Payload for `OpenAI` `input_audio` content parts (`L93.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputAudioPayload {
    /// Base64-encoded audio bytes or data URI.
    pub data: String,
    /// Audio encoding format (`"wav"`, `"mp3"`, `"pcm16"`).
    #[serde(default = "default_input_audio_format")]
    pub format: String,
}

/// Payload for `video_url` content parts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoUrlPayload {
    /// Video URL or base64 data URI.
    pub url: String,
}

/// Payload for `OpenAI` `file` content parts (`L93.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileContentPayload {
    /// Original filename (e.g. `"spec.pdf"`, `"lib.rs"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    /// Inline base64 / data URI / UTF-8 text payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_data: Option<String>,
    /// Optional content-addressed or uploaded file identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_id: Option<String>,
}

/// Flexible incoming message content supporting both single strings and multimodal parts arrays.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum IncomingMessageContent {
    /// Plain string content.
    Text(String),
    /// Array of typed content parts.
    Parts(Vec<IncomingContentPart>),
}

impl IncomingMessageContent {
    /// Concatenates all text parts of this message content into a single string.
    #[must_use]
    pub fn as_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => {
                let mut out = String::new();
                for part in parts {
                    if let IncomingContentPart::Text { text } = part {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(text);
                    }
                }
                out
            }
        }
    }
}

impl From<String> for IncomingMessageContent {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<&str> for IncomingMessageContent {
    fn from(s: &str) -> Self {
        Self::Text(s.to_owned())
    }
}

impl From<Vec<IncomingContentPart>> for IncomingMessageContent {
    fn from(parts: Vec<IncomingContentPart>) -> Self {
        Self::Parts(parts)
    }
}

/// An individual incoming message in a chat completion request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncomingChatMessage {
    /// Role identifier (e.g. `"user"`, `"system"`, `"assistant"`).
    pub role: Role,
    /// Text or multimodal parts content of the message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<IncomingMessageContent>,
    /// Optional Ollama image attachments (base64 strings or URLs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
    /// Optional explicit reasoning content (`reasoning_content` or `reasoning` alias, `L106.C.1`).
    #[serde(default, alias = "reasoning", skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Optional participant or function name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Optional tool call identifier matching previous assistant tool invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional tool calls generated by assistant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatCompletionMessageToolCall>>,
}

impl IncomingChatMessage {
    /// Create a new system message with text content.
    #[must_use]
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: Some(IncomingMessageContent::Text(text.into())),
            images: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create a new `OpenAI` developer message (`role: "developer"`, mapped to [`Role::System`]).
    #[must_use]
    pub fn developer(text: impl Into<String>) -> Self {
        Self {
            role: Role::DEVELOPER,
            content: Some(IncomingMessageContent::Text(text.into())),
            images: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create a new user message with text content.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: Some(IncomingMessageContent::Text(text.into())),
            images: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create a new assistant message with text content.
    #[must_use]
    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: Some(IncomingMessageContent::Text(text.into())),
            images: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create a new assistant message carrying tool calls (`content: None`).
    #[must_use]
    pub const fn assistant_tool_calls(tool_calls: Vec<ChatCompletionMessageToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: None,
            images: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Some(tool_calls),
        }
    }

    /// Create a new tool result message correlated to `tool_call_id`.
    #[must_use]
    pub fn tool(
        tool_call_id: impl Into<String>,
        content: impl Into<IncomingMessageContent>,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            images: None,
            reasoning_content: None,
            name: None,
            tool_call_id: Some(tool_call_id.into()),
            tool_calls: None,
        }
    }

    /// Return the concatenated text content, if any.
    #[must_use]
    pub fn text(&self) -> Option<String> {
        match &self.content {
            Some(IncomingMessageContent::Text(s)) => Some(s.clone()),
            Some(IncomingMessageContent::Parts(parts)) => {
                let mut out = String::new();
                for p in parts {
                    match p {
                        IncomingContentPart::Text { text } => out.push_str(text),
                        IncomingContentPart::Refusal { refusal } => out.push_str(refusal),
                        IncomingContentPart::ImageUrl { .. }
                        | IncomingContentPart::AudioUrl { .. }
                        | IncomingContentPart::InputAudio { .. }
                        | IncomingContentPart::VideoUrl { .. }
                        | IncomingContentPart::File { .. } => {}
                    }
                }
                Some(out)
            }
            None => None,
        }
    }
}

/// Unified timing metrics returned in `timings` across `/completion`, `/v1/completions`, and `/v1/chat/completions` (`L145.B.1`).
pub use crate::api::llamacpp_dto::LlamaCppTimings as ResponseTimings;

/// Non-streaming response schema for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Unique completion identifier.
    pub id: String,
    /// Object type, always `"chat.completion"`.
    pub object: String,
    /// Unix timestamp of completion generation.
    pub created: u64,
    /// Model name used for completion.
    pub model: String,
    /// List of completion choices.
    pub choices: Vec<ChatChoice>,
    /// Token usage statistics.
    pub usage: UsageInfo,
    /// Execution timing diagnostics (`L145.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<ResponseTimings>,
}

/// Choice entry in a non-streaming chat completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    /// Choice index.
    pub index: usize,
    /// Completed assistant message.
    pub message: ChatResponseMessage,
    /// Reason completion finished (e.g. `"stop"`, `"tool_calls"`).
    pub finish_reason: FinishReason,
}

/// Completed assistant message content, tool calls, and role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatResponseMessage {
    /// Assistant role name.
    pub role: Role,
    /// Completed generated text content.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Reasoning / thought content extracted from `<think>...</think>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Completed tool call invocations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatCompletionMessageToolCall>>,
    /// Synthesized audio response when `modalities` includes `"audio"` (`L207.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<ChatAudioResponse>,
    /// Synthesized image attachment(s) when `modalities` includes `"image"` (`L207.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<ChatGeneratedImageOutput>>,
}

/// Prompt token breakdown details (`OpenAI` `prompt_tokens_details` schema).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PromptTokensDetails {
    /// Number of prompt tokens served from prefix cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<usize>,
}

/// Token usage statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageInfo {
    /// Number of tokens in prompt.
    pub prompt_tokens: usize,
    /// Number of tokens generated in completion.
    pub completion_tokens: usize,
    /// Total tokens evaluated and generated.
    pub total_tokens: usize,
    /// Detailed prompt token statistics including cached tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

/// Server-Sent Events (SSE) chunk response schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    /// Unique chunk completion identifier.
    pub id: String,
    /// Object type, always `"chat.completion.chunk"`.
    pub object: String,
    /// Unix timestamp of creation.
    pub created: u64,
    /// Model identifier.
    pub model: String,
    /// Streaming choice deltas.
    pub choices: Vec<ChunkChoice>,
    /// Token usage statistics, populated on the final chunk when `stream_options.include_usage` is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageInfo>,
    /// Execution timing diagnostics, populated on the final chunk and on every chunk when `timings_per_token: true` (`L145.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<ResponseTimings>,
}

/// Choice entry in an SSE stream chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    /// Choice index.
    pub index: usize,
    /// Incremental token content or role delta.
    pub delta: ChunkDelta,
    /// Finish reason when generation completes (`"stop"`, `"tool_calls"`, or null).
    pub finish_reason: Option<FinishReason>,
}

/// Content delta payload inside a chunk choice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ChunkDelta {
    /// Optional role emitted on first chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    /// Incremental token text string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Incremental reasoning text string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Incremental tool call deltas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatCompletionChunkDeltaToolCall>>,
    /// Incremental synthesized audio delta (`L207.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<ChatAudioDelta>,
    /// Incremental synthesized image attachments (`L207.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<ChatGeneratedImageOutput>>,
}

/// Health check endpoint response schema (`GET /health`, `GET /healthz`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Service operational status string.
    pub status: HealthStatus,
    /// Currently loaded model identifier.
    pub model: String,
}

/// Streaming mode configuration for chat completion requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamMode {
    /// Server-sent events streaming mode without final usage chunk.
    Streaming,
    /// Server-sent events streaming mode with a final `usage` chunk (`stream_options.include_usage = true`).
    StreamingWithUsage,
    /// Standard non-streaming JSON response mode.
    NonStreaming,
}

impl StreamMode {
    /// Return whether streaming mode is enabled.
    #[must_use]
    pub const fn is_streaming(self) -> bool {
        matches!(self, Self::Streaming | Self::StreamingWithUsage)
    }

    /// Return whether a final SSE usage chunk (`choices: []`, `usage: {...}`) should be emitted before `data: [DONE]`.
    #[must_use]
    pub const fn includes_usage(self) -> bool {
        matches!(self, Self::StreamingWithUsage)
    }
}

/// Sampling strategy for token generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingMode {
    /// Deterministic greedy argmax token selection.
    Greedy,
    /// Stochastic sampling with temperature and top-p.
    Stochastic,
}

impl SamplingMode {
    /// Return whether greedy sampling is enforced.
    #[must_use]
    pub const fn is_greedy(self) -> bool {
        matches!(self, Self::Greedy)
    }
}

/// Policy governing incremental tool call parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolParsingPolicy {
    /// Tool calling and tool parsing are disabled.
    Disabled,
    /// At most a single tool call is parsed.
    Single,
    /// Multiple concurrent tool calls are parsed.
    Parallel,
}

impl ToolParsingPolicy {
    /// Return whether tool parsing is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Return whether multiple parallel tool calls are permitted.
    #[must_use]
    pub const fn allows_parallel(self) -> bool {
        matches!(self, Self::Parallel)
    }
}

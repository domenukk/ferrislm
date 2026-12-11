//! Wire DTO schemas for legacy text completion endpoints (`POST /v1/completions`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::api::dto::UsageInfo;

/// Prompt input schema for legacy text completion (string or array of strings).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PromptInput {
    /// Single prompt text string.
    Single(String),
    /// Array of prompt text strings.
    Multiple(Vec<String>),
}

impl Default for PromptInput {
    fn default() -> Self {
        Self::Single(String::new())
    }
}

/// Stop sequences schema for completions (string or array of strings).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopInput {
    /// Single stop sequence.
    Single(String),
    /// Array of stop sequences.
    Multiple(Vec<String>),
}

/// Sequence-breaker entry for the DRY (Don't Repeat Yourself) penalty stage (`L140.C.4`).
///
/// Accepts either a raw token ID (`u32`) or a string fragment that is encoded via the active
/// model tokenizer into one or more token IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DrySequenceBreaker {
    /// Raw vocabulary token ID (`u32`).
    TokenId(u32),
    /// String sequence breaker to encode into vocabulary token IDs.
    Text(String),
}

/// Borrowed view of extended sampler chain fields across `OpenAI`, `llama.cpp`, and Ollama DTOs (`L140.C.4`).
#[derive(Debug, Clone, Default)]
pub struct WireExtendedSamplerFields<'a> {
    /// Min-p probability threshold relative to the top token probability (`[0.0, 1.0]`).
    pub min_p: Option<f32>,
    /// Locally typical sampling mass cutoff (`(0.0, 1.0]`).
    pub typical_p: Option<f32>,
    /// Top-n-sigma cutoff threshold (`> 0.0`).
    pub top_n_sigma: Option<f32>,
    /// DRY repetition penalty multiplier (`>= 0.0`).
    pub dry_multiplier: Option<f32>,
    /// DRY exponential base (`>= 1.0`).
    pub dry_base: Option<f32>,
    /// DRY minimum allowed repetition length before penalty applies (`>= 1`).
    pub dry_allowed_length: Option<i64>,
    /// DRY token history window (`-1` for full context, `>= 0` for explicit token window).
    pub dry_penalty_last_n: Option<i32>,
    /// DRY sequence-breaker entries (token IDs or text strings).
    pub dry_sequence_breakers: Option<&'a [DrySequenceBreaker]>,
    /// XTC removal probability (`[0.0, 1.0]`).
    pub xtc_probability: Option<f32>,
    /// XTC probability threshold (`(0.0, 0.5]`).
    pub xtc_threshold: Option<f32>,
    /// Mirostat mode (`0` disabled, `2` Mirostat v2).
    pub mirostat: Option<i32>,
    /// Mirostat target entropy `tau` (`> 0.0`).
    pub mirostat_tau: Option<f32>,
    /// Mirostat learning rate `eta` (`(0.0, 1.0]`).
    pub mirostat_eta: Option<f32>,
    /// Explicit sampler stage ordering (`samplers`).
    pub samplers: Option<&'a [String]>,
    /// Top token probabilities count per step (`n_probs`, `0..=20`).
    pub n_probs: Option<i64>,
    /// Repetition penalty (`> 0.0`).
    pub repeat_penalty: Option<f32>,
    /// Repetition penalty window (`-1` or `>= 0`).
    pub repeat_last_n: Option<i32>,
}

/// Request schema for legacy `POST /v1/completions`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompletionRequest {
    /// Target model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Prompt text to complete.
    #[serde(default)]
    pub prompt: PromptInput,
    /// Maximum new tokens to generate (default: 16).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-p probability cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-k token cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Number of completions (only n=1 is supported).
    #[serde(default)]
    pub n: Option<usize>,
    /// Whether to stream tokens via SSE.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Include top-logprobs per token.
    #[serde(default)]
    pub logprobs: Option<usize>,
    /// Echo prompt back in completion.
    #[serde(default)]
    pub echo: Option<bool>,
    /// Stop sequences.
    #[serde(default)]
    pub stop: Option<StopInput>,
    /// Presence penalty.
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Frequency penalty.
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// Best of N completions (only `best_of=1` is supported).
    #[serde(default)]
    pub best_of: Option<usize>,
    /// Modify token likelihoods.
    #[serde(default)]
    pub logit_bias: Option<std::collections::HashMap<String, f32>>,
    /// User identifier.
    #[serde(default)]
    pub user: Option<String>,
    /// Random seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Greedy argmax decoding.
    #[serde(default)]
    pub greedy: Option<bool>,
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
    pub dry_sequence_breakers: Option<Vec<DrySequenceBreaker>>,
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
    pub grammar_triggers: Option<Vec<crate::api::dto::GrammarTrigger>>,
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
}

impl CompletionRequest {
    /// Extract a borrowed [`WireExtendedSamplerFields`] view from this completion request.
    #[must_use]
    pub fn extended_sampler_fields(&self) -> WireExtendedSamplerFields<'_> {
        WireExtendedSamplerFields {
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
}

/// Non-streaming response schema for legacy `POST /v1/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    /// Unique completion identifier.
    pub id: String,
    /// Object type, always `"text_completion"`.
    pub object: String,
    /// Unix timestamp of creation.
    pub created: u64,
    /// Model used for completion.
    pub model: String,
    /// Completion choices.
    pub choices: Vec<CompletionChoice>,
    /// Token usage metrics.
    pub usage: UsageInfo,
    /// Execution timing diagnostics (`L145.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<crate::api::llamacpp_dto::LlamaCppTimings>,
}

/// Log probability information for legacy text completions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletionLogprobs {
    /// Token text strings.
    #[serde(default)]
    pub tokens: Vec<String>,
    /// Log probabilities for each token.
    #[serde(default)]
    pub token_logprobs: Vec<Option<f64>>,
    /// Top log probabilities dictionary per token position.
    #[serde(default)]
    pub top_logprobs: Vec<Option<std::collections::HashMap<String, f64>>>,
    /// Character offset of each token.
    #[serde(default)]
    pub text_offset: Vec<usize>,
}

/// A choice in a legacy completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    /// Generated text.
    pub text: String,
    /// Choice index.
    pub index: usize,
    /// Token log probabilities.
    pub logprobs: Option<CompletionLogprobs>,
    /// Reason completion finished (`"stop"` or `"length"`).
    pub finish_reason: String,
}

/// Streaming chunk for legacy `POST /v1/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChunk {
    /// Unique completion identifier.
    pub id: String,
    /// Object type, always `"text_completion"`.
    pub object: String,
    /// Unix timestamp of creation.
    pub created: u64,
    /// Model used for completion.
    pub model: String,
    /// Streaming choice delta.
    pub choices: Vec<CompletionChunkChoice>,
    /// Execution timing diagnostics (`L145.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<crate::api::llamacpp_dto::LlamaCppTimings>,
}

impl CompletionChunk {
    /// Create a new streaming chunk choice.
    #[must_use]
    pub fn new_choice(
        id: String,
        model: String,
        created: u64,
        text: String,
        finish_reason: Option<String>,
    ) -> Self {
        let choice = CompletionChunkChoice {
            text,
            index: 0,
            logprobs: None,
            finish_reason,
        };
        Self {
            id,
            object: crate::names::OBJECT_TEXT_COMPLETION.to_owned(),
            created,
            model,
            choices: vec![choice],
            timings: None,
        }
    }

    /// Attach [`crate::api::llamacpp_dto::LlamaCppTimings`] to this chunk (`L145.B.1`).
    #[must_use]
    pub const fn with_timings(
        mut self,
        timings: crate::api::llamacpp_dto::LlamaCppTimings,
    ) -> Self {
        self.timings = Some(timings);
        self
    }
}

/// Choice in a streaming legacy completion chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChunkChoice {
    /// Incremental token text.
    pub text: String,
    /// Choice index.
    pub index: usize,
    /// Token log probabilities.
    pub logprobs: Option<CompletionLogprobs>,
    /// Finish reason when generation completes (`"stop"`, `"length"`, or null).
    pub finish_reason: Option<String>,
}

#[cfg(not(target_arch = "wasm32"))]
pub use crate::api::completion_validate::PreparedCompletion;

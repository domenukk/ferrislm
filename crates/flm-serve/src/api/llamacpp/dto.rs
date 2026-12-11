//! Wire data transfer objects (DTOs) for llama.cpp-server compatible endpoints.
//!
//! Enforces `docs/design/serve.md` §16.6 and TODO L14.12: wire schemas matching the `llama.cpp`-server subset.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Server properties and default generation parameters for `GET /props`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaCppPropsResponse {
    /// Default generation parameters configured on the server.
    pub default_generation_settings: LlamaCppGenSettings,
    /// Total concurrent slot count.
    pub total_slots: usize,
    /// Loaded model path or identifier.
    pub model_path: String,
    /// Loaded model identifier alias.
    pub model: String,
}

/// Generation hyperparameter settings for llama.cpp requests and server properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LlamaCppGenSettings {
    /// Number of tokens to predict.
    pub n_predict: usize,
    /// Random seed for sampling.
    pub seed: u64,
    /// Sampling temperature.
    pub temperature: f32,
    /// Top-k token candidate limit.
    pub top_k: usize,
    /// Nucleus sampling probability cutoff (top-p).
    pub top_p: f32,
}

/// Request payload for `POST /tokenize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct LlamaCppTokenizeRequest {
    /// Text content to tokenize.
    pub content: String,
    /// Whether to prepend/append special tokens (BOS/EOS).
    #[serde(default)]
    pub add_special: Option<bool>,
    /// Whether to return token piece strings.
    #[serde(default)]
    pub with_pieces: Option<bool>,
}

/// An individual token item with piece string in [`LlamaCppTokenizeResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaCppTokenPiece {
    /// Token identifier number.
    pub id: u32,
    /// Token string piece.
    pub piece: String,
}

/// Token representation variant in [`LlamaCppTokenizeResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LlamaCppTokenItem {
    /// Bare token identifier integer.
    Id(u32),
    /// Token identifier with decoded piece string.
    Piece(LlamaCppTokenPiece),
}

impl LlamaCppTokenItem {
    /// Return the token identifier regardless of variant.
    #[must_use]
    pub const fn id(&self) -> u32 {
        match self {
            Self::Id(id) => *id,
            Self::Piece(p) => p.id,
        }
    }
}

/// Response payload for `POST /tokenize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaCppTokenizeResponse {
    /// Array of token identifier numbers or piece items.
    pub tokens: Vec<LlamaCppTokenItem>,
}

/// Request payload for `POST /detokenize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct LlamaCppDetokenizeRequest {
    /// Token identifier numbers to detokenize.
    pub tokens: Vec<u32>,
}

/// Response payload for `POST /detokenize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaCppDetokenizeResponse {
    /// Reconstructed text string.
    pub content: String,
}

/// Request payload for `POST /completion`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LlamaCppCompletionRequest {
    /// Input prompt text.
    pub prompt: String,
    /// Number of tokens to predict (alias for `max_tokens`).
    #[serde(default)]
    pub n_predict: Option<usize>,
    /// Standard alias for `n_predict`.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-k token candidate limit.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Nucleus sampling probability cutoff (top-p).
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Whether to stream partial responses via SSE.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Stop string sequences.
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    /// Random seed for generation.
    #[serde(default)]
    pub seed: Option<u64>,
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
    /// Presence penalty (`L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// Frequency penalty (`L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    /// Optional reasoning budget in tokens (`reasoning_budget_tokens`, `L140.C.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget_tokens: Option<usize>,
    /// Optional thinking budget in tokens (`thinking_budget_tokens`, `L140.C.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget_tokens: Option<usize>,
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

impl LlamaCppCompletionRequest {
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
}

/// Non-streaming response payload for `POST /completion`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaCppCompletionResponse {
    /// Generated completion text.
    pub content: String,
    /// Execution slot index.
    pub id_slot: usize,
    /// Whether generation has stopped.
    pub stop: bool,
    /// Model identifier.
    pub model: String,
    /// Number of predicted output tokens.
    pub tokens_predicted: usize,
    /// Number of evaluated prompt tokens.
    pub tokens_evaluated: usize,
    /// Generation settings applied.
    pub generation_settings: LlamaCppGenSettings,
    /// Original prompt text.
    pub prompt: String,
    /// Whether the prompt or context was truncated.
    pub truncated: bool,
    /// Whether generation stopped due to EOS token.
    pub stopped_eos: bool,
    /// Whether generation stopped due to token limit.
    pub stopped_limit: bool,
    /// Whether generation stopped due to a stop word.
    pub stopped_word: bool,
    /// The stop sequence that halted generation.
    pub stopping_word: String,
    /// Execution timing diagnostics.
    pub timings: LlamaCppTimings,
}

/// Streaming SSE chunk for `POST /completion`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaCppCompletionChunk {
    /// Incremental generated text delta.
    pub content: String,
    /// Execution slot index.
    pub id_slot: usize,
    /// Whether generation has stopped.
    pub stop: bool,
    /// Model identifier (present on terminal chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Predicted tokens count (present on terminal chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_predicted: Option<usize>,
    /// Evaluated tokens count (present on terminal chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_evaluated: Option<usize>,
    /// Whether context was truncated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    /// Whether stopped by EOS.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped_eos: Option<bool>,
    /// Whether stopped by limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped_limit: Option<bool>,
    /// Whether stopped by word.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped_word: Option<bool>,
    /// Stopping word matched.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopping_word: Option<String>,
    /// Execution timing diagnostics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<LlamaCppTimings>,
}

/// Timing metrics for `/completion`, `/v1/completions`, and `/v1/chat/completions` (`L145.B.1`).
///
/// Enforces `prompt_n + cache_n == usage.prompt_tokens` (`prompt_n` counts only newly evaluated
/// prompt tokens after subtracting cached prefix/chunk tokens) and `predicted_n == usage.completion_tokens`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LlamaCppTimings {
    /// Number of prompt tokens satisfied from prefix or chunk cache (`cache_n`).
    #[serde(default)]
    pub cache_n: usize,
    /// Number of prompt tokens newly evaluated (`usage.prompt_tokens - cache_n`).
    pub prompt_n: usize,
    /// Duration of prompt evaluation in milliseconds.
    pub prompt_ms: f64,
    /// Prompt evaluation throughput in tokens per second.
    #[serde(default)]
    pub prompt_per_second: f64,
    /// Number of completion tokens generated (`usage.completion_tokens`).
    pub predicted_n: usize,
    /// Duration of token generation in milliseconds.
    pub predicted_ms: f64,
    /// Token generation throughput in tokens per second.
    #[serde(default)]
    pub predicted_per_second: f64,
    /// Number of speculative draft tokens proposed during this request.
    #[serde(default)]
    pub draft_n: usize,
    /// Number of speculative draft tokens accepted during this request.
    #[serde(default)]
    pub draft_n_accepted: usize,
}

impl LlamaCppTimings {
    /// Construct [`LlamaCppTimings`] from cached prompt tokens (`cache_n`), evaluated prompt tokens
    /// (`prompt_n`), predicted tokens (`predicted_n`), and measured durations (`L145.B.1`).
    #[must_use]
    pub fn from_counts(
        cache_n: usize,
        prompt_n: usize,
        prompt_ms: f64,
        predicted_n: usize,
        predicted_ms: f64,
        draft_n: usize,
        draft_n_accepted: usize,
    ) -> Self {
        let clean_prompt_ms = if prompt_ms.is_finite() && prompt_ms >= 0.0 {
            prompt_ms
        } else {
            0.0
        };
        let clean_predicted_ms = if predicted_ms.is_finite() && predicted_ms >= 0.0 {
            predicted_ms
        } else {
            0.0
        };
        let prompt_n_f64 =
            u32::try_from(prompt_n).map_or_else(|_err| f64::from(u32::MAX), f64::from);
        let predicted_n_f64 =
            u32::try_from(predicted_n).map_or_else(|_err| f64::from(u32::MAX), f64::from);
        let prompt_per_second = if clean_prompt_ms > 0.0 {
            prompt_n_f64 / (clean_prompt_ms / 1000.0)
        } else {
            0.0
        };
        let predicted_per_second = if clean_predicted_ms > 0.0 {
            predicted_n_f64 / (clean_predicted_ms / 1000.0)
        } else {
            0.0
        };
        Self {
            cache_n,
            prompt_n,
            prompt_ms: clean_prompt_ms,
            prompt_per_second,
            predicted_n,
            predicted_ms: clean_predicted_ms,
            predicted_per_second,
            draft_n,
            draft_n_accepted: draft_n_accepted.min(draft_n),
        }
    }
}

/// Slot operational descriptor for `GET /slots`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaCppSlotInfo {
    /// Unique slot index.
    pub id: usize,
    /// Active task identifier.
    pub id_task: usize,
    /// Processing state code (0 = idle, 1 = processing).
    pub state: usize,
    /// Whether slot is actively generating.
    pub is_processing: bool,
    /// Loaded model name.
    pub model: String,
    /// Configured context capacity.
    pub n_ctx: usize,
}

#[cfg(not(target_arch = "wasm32"))]
pub use crate::api::{
    llamacpp::{
        infill::{
            BuiltInfillPrompt, FimModelFamily, FimTokens, Infill, InfillExtraChunk, InfillRequest,
            build_infill_prompt,
        },
        slots::{
            SlotActionQuery, SlotActionRequest, SlotEraseResponse, SlotRestoreResponse,
            SlotRestoreTimings, SlotSaveResponse, SlotSaveTimings, resolve_slot_save_path,
            set_slot_save_dir_for_state, slot_save_dir_for_state, validate_slot_filename,
        },
        template_tokens::{
            AnthropicCountTokensResponse, ApplyTemplateKwargs, ApplyTemplateRequest,
            ApplyTemplateResponse, InputTokensCountResponse, render_apply_template,
        },
    },
    lora::{LoraAdapterScaleEntry, LoraAdapterScalePatch, lora_adapter_scale},
    rerank::{
        Rerank, RerankDocument, RerankDocumentInput, RerankRequest, RerankResponse,
        RerankResultItem, RerankTemplateStyle, RerankUsage, build_rerank_prefill_super_chunks,
        execute_rerank, score_rerank_pair,
    },
};

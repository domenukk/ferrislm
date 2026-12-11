//! Fill-in-the-Middle (FIM) code completion endpoint (`POST /infill`, `POST /v1/infill`).
//!
//! Implements `docs/design/llama_cpp_parity.md` §6.1 (`L137.F.1`):
//! - Model-family FIM special token resolution (`FimTokens { pre, suf, mid, pad, rep, sep }`)
//! - Repository-level `input_extra: [{ filename, text }]` context chunk budgeting before `<FIM_PRE>`
//! - Streaming and non-streaming completion execution through the `llama.cpp` completion pipeline

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{Json, extract::State, response::Response};
use serde::{Deserialize, Serialize};

use crate::{
    api::llamacpp::{completion::handle_completion, dto::LlamaCppCompletionRequest},
    error::ApiError,
    state::AppState,
};

/// Default reserve of context tokens kept available for infill generation when budgeting `input_extra`.
const DEFAULT_INFILL_GENERATION_RESERVE_TOKENS: usize = 256;

/// Minimum context token budget enforced when `n_ctx` is small.
const MIN_INFILL_CONTEXT_BUDGET_TOKENS: usize = 128;

/// Model family taxonomy for Fill-in-the-Middle (FIM) token vocabulary selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FimModelFamily {
    /// Qwen / Qwen2.5-Coder / `Qwen3FIM` token set.
    Qwen,
    /// `StarCoder` / `StarCoder2` / `SantaCoder` token set.
    StarCoder,
    /// DeepSeek-Coder / DeepSeek-V2-Coder token set.
    DeepSeek,
    /// `CodeGemma` / Gemma-Code token set.
    CodeGemma,
    /// Mistral Codestral token set.
    Codestral,
    /// `CodeLlama` / Llama-3 FIM token set.
    Llama,
}

impl FimModelFamily {
    /// Infer the [`FimModelFamily`] from a model identifier or GGUF architecture string.
    #[must_use]
    pub fn from_model_name(model_name: &str) -> Self {
        let lower = model_name.to_ascii_lowercase();
        if lower.contains("starcoder") || lower.contains("santacoder") {
            Self::StarCoder
        } else if lower.contains("deepseek") {
            Self::DeepSeek
        } else if lower.contains("codegemma") || lower.contains("gemma") {
            Self::CodeGemma
        } else if lower.contains("codestral") || lower.contains("mistral") {
            Self::Codestral
        } else if lower.contains("codellama") {
            Self::Llama
        } else {
            Self::Qwen
        }
    }
}

/// Resolved Fill-in-the-Middle (FIM) special token strings for a model family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FimTokens {
    /// Prefix marker (`<FIM_PRE>`).
    pub pre: String,
    /// Suffix marker (`<FIM_SUF>`).
    pub suf: String,
    /// Middle marker (`<FIM_MID>`).
    pub mid: String,
    /// Padding marker (`<FIM_PAD>`).
    pub pad: String,
    /// Repository name / root marker (`<FIM_REP>`).
    pub rep: String,
    /// File separator marker (`<FIM_SEP>`).
    pub sep: String,
}

impl FimTokens {
    /// Construct the canonical [`FimTokens`] for a specific [`FimModelFamily`].
    #[must_use]
    pub fn for_family(family: FimModelFamily) -> Self {
        match family {
            FimModelFamily::Qwen => Self {
                pre: "<|fim_prefix|>".to_owned(),
                suf: "<|fim_suffix|>".to_owned(),
                mid: "<|fim_middle|>".to_owned(),
                pad: "<|fim_pad|>".to_owned(),
                rep: "<|repo_name|>".to_owned(),
                sep: "<|file_sep|>".to_owned(),
            },
            FimModelFamily::StarCoder => Self {
                pre: "<fim_prefix>".to_owned(),
                suf: "<fim_suffix>".to_owned(),
                mid: "<fim_middle>".to_owned(),
                pad: "<fim_pad>".to_owned(),
                rep: "<reponame>".to_owned(),
                sep: "<filename>".to_owned(),
            },
            FimModelFamily::DeepSeek => Self {
                pre: "<｜fim▁begin｜>".to_owned(),
                suf: "<｜fim▁hole｜>".to_owned(),
                mid: "<｜fim▁end｜>".to_owned(),
                pad: "<｜fim▁pad｜>".to_owned(),
                rep: "<｜repo▁name｜>".to_owned(),
                sep: "<｜file▁sep｜>".to_owned(),
            },
            FimModelFamily::CodeGemma => Self {
                pre: "<|fim_prefix|>".to_owned(),
                suf: "<|fim_suffix|>".to_owned(),
                mid: "<|fim_middle|>".to_owned(),
                pad: "<pad>".to_owned(),
                rep: "<|repo_name|>".to_owned(),
                sep: "<|file_separator|>".to_owned(),
            },
            FimModelFamily::Codestral => Self {
                pre: "[PREFIX]".to_owned(),
                suf: "[SUFFIX]".to_owned(),
                mid: "[MIDDLE]".to_owned(),
                pad: "<pad>".to_owned(),
                rep: "[REPO]".to_owned(),
                sep: "[FILE]".to_owned(),
            },
            FimModelFamily::Llama => Self {
                pre: "<PRE>".to_owned(),
                suf: "<SUF>".to_owned(),
                mid: "<MID>".to_owned(),
                pad: "<PAD>".to_owned(),
                rep: "<REPO>".to_owned(),
                sep: "<SEP>".to_owned(),
            },
        }
    }

    /// Resolve [`FimTokens`] from a model identifier string.
    #[must_use]
    pub fn resolve_for_model(model_name: &str) -> Self {
        Self::for_family(FimModelFamily::from_model_name(model_name))
    }

    /// Return the default FIM stop sequences that terminate middle-hole generation cleanly.
    #[must_use]
    pub fn default_stop_sequences(&self) -> Vec<String> {
        vec![
            self.pad.clone(),
            self.rep.clone(),
            self.sep.clone(),
            self.pre.clone(),
            self.suf.clone(),
            self.mid.clone(),
            "<|eot_id|>".to_owned(),
            "<|endoftext|>".to_owned(),
        ]
    }
}

/// Repository-level cross-file context chunk supplied in [`InfillRequest::input_extra`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct InfillExtraChunk {
    /// Relative file path within the workspace or repository.
    pub filename: String,
    /// Cross-file snippet text to prepend before `<FIM_PRE>`.
    pub text: String,
}

/// Request payload for `POST /infill` and `POST /v1/infill`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct InfillRequest {
    /// Code text preceding the cursor.
    #[serde(default)]
    pub input_prefix: String,
    /// Code text following the cursor.
    #[serde(default)]
    pub input_suffix: String,
    /// Cross-file repository context chunks budgeted before `<FIM_PRE>`.
    #[serde(default)]
    pub input_extra: Vec<InfillExtraChunk>,
    /// Optional immediate prompt continuation placed after `<FIM_MID>`.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Optional model identifier or family hint.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional repository name placed after `<FIM_REP>`.
    #[serde(default)]
    pub repo_name: Option<String>,
    /// Optional maximum context token budget for `input_extra` packing.
    #[serde(default)]
    pub max_context_tokens: Option<usize>,
    /// Number of tokens to predict.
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
    /// Custom stop sequences.
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    /// Random seed for sampling.
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Alias for [`InfillRequest`] matching the `llama.cpp` parity matrix.
pub type Infill = InfillRequest;

/// Result of assembling a budgeted FIM prompt via [`build_infill_prompt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuiltInfillPrompt {
    /// Final formatted FIM prompt string ready for tokenization and completion.
    pub prompt: String,
    /// Resolved model-family FIM special tokens.
    pub fim_tokens: FimTokens,
    /// Number of `input_extra` chunks included within the context budget.
    pub included_extra_chunks: usize,
    /// Number of `input_extra` chunks dropped due to context budget exhaustion.
    pub dropped_extra_chunks: usize,
    /// Estimated or tokenized prompt token count.
    pub total_prompt_tokens: usize,
}

/// Assemble a Fill-in-the-Middle prompt with `<FIM_REP>` / `<FIM_SEP>` `input_extra` budgeting
/// before `<FIM_PRE>{input_prefix}<FIM_SUF>{input_suffix}<FIM_MID>{prompt}`.
pub fn build_infill_prompt<F>(
    request: &InfillRequest,
    model_name: &str,
    context_budget_tokens: usize,
    mut count_tokens: F,
) -> BuiltInfillPrompt
where
    F: FnMut(&str) -> usize,
{
    let effective_model = request.model.as_deref().unwrap_or(model_name);
    let fim_tokens = FimTokens::resolve_for_model(effective_model);
    let trailing_prompt = request.prompt.as_deref().unwrap_or("");

    let core_fim = format!(
        "{}{}{}{}{}{}",
        fim_tokens.pre,
        request.input_prefix,
        fim_tokens.suf,
        request.input_suffix,
        fim_tokens.mid,
        trailing_prompt
    );
    let core_tokens = count_tokens(&core_fim);
    let effective_budget = request
        .max_context_tokens
        .unwrap_or(context_budget_tokens)
        .max(MIN_INFILL_CONTEXT_BUDGET_TOKENS);

    let mut remaining_extra_budget = effective_budget.saturating_sub(core_tokens);
    let mut extra_segment = String::new();
    let mut included_extra_chunks = 0usize;
    let mut dropped_extra_chunks = 0usize;
    let mut extra_tokens_used = 0usize;

    if !request.input_extra.is_empty() {
        let repo_header = if let Some(repo) = request
            .repo_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            std::borrow::Cow::Owned(format!("{}{}\n", fim_tokens.rep, repo.trim()))
        } else {
            std::borrow::Cow::Borrowed(fim_tokens.rep.as_str())
        };
        let header_tokens = count_tokens(&repo_header);
        if header_tokens <= remaining_extra_budget {
            for chunk in &request.input_extra {
                let formatted_chunk = format!(
                    "{}{}\n{}",
                    fim_tokens.sep,
                    chunk.filename.trim(),
                    chunk.text
                );
                let formatted_with_newline = if formatted_chunk.ends_with('\n') {
                    formatted_chunk
                } else {
                    format!("{formatted_chunk}\n")
                };
                let chunk_tokens = count_tokens(&formatted_with_newline);
                let required = if included_extra_chunks == 0 {
                    header_tokens.saturating_add(chunk_tokens)
                } else {
                    chunk_tokens
                };
                if required <= remaining_extra_budget {
                    if included_extra_chunks == 0 {
                        extra_segment.push_str(&repo_header);
                    }
                    extra_segment.push_str(&formatted_with_newline);
                    remaining_extra_budget = remaining_extra_budget.saturating_sub(required);
                    extra_tokens_used = extra_tokens_used.saturating_add(required);
                    included_extra_chunks += 1;
                } else {
                    dropped_extra_chunks += 1;
                }
            }
        } else {
            dropped_extra_chunks = request.input_extra.len();
        }
    }

    let full_prompt = format!("{extra_segment}{core_fim}");
    BuiltInfillPrompt {
        prompt: full_prompt,
        fim_tokens,
        included_extra_chunks,
        dropped_extra_chunks,
        total_prompt_tokens: core_tokens.saturating_add(extra_tokens_used),
    }
}

/// Handle `POST /infill` and `POST /v1/infill` requests.
///
/// # Errors
/// Returns [`ApiError`] if both `input_prefix` and `input_suffix` (and `prompt`) are empty
/// or if downstream completion generation fails.
pub async fn handle_infill(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: http::HeaderMap,
    Json(mut request): Json<InfillRequest>,
) -> Result<Response, ApiError> {
    if request.input_extra.is_empty() {
        let hub = crate::api::ide_context::ide_context_hub_for_request(
            &state,
            client.as_ref().map(|axum::Extension(c)| c),
        );
        if let Some(ide_extra) = hub.latest_infill_extra_chunk() {
            request.input_extra.push(ide_extra);
        }
    }

    for chunk in &request.input_extra {
        if chunk.filename.trim().is_empty() {
            return Err(ApiError::bad_request(
                "input_extra filename cannot be empty or whitespace",
            ));
        }
    }

    if request.input_prefix.is_empty()
        && request.input_suffix.is_empty()
        && request.prompt.as_deref().is_none_or(str::is_empty)
        && request.input_extra.is_empty()
    {
        return Err(ApiError::bad_request(
            "Infill request requires at least one of input_prefix, input_suffix, prompt, or input_extra",
        ));
    }

    let reserve = request
        .n_predict
        .or(request.max_tokens)
        .unwrap_or(DEFAULT_INFILL_GENERATION_RESERVE_TOKENS);
    let context_budget = state
        .config
        .max_tokens_cap
        .saturating_sub(reserve)
        .max(MIN_INFILL_CONTEXT_BUDGET_TOKENS);

    let built = build_infill_prompt(
        &request,
        state.backend.model_name(),
        context_budget,
        |segment| match state.backend.encode(segment, false) {
            Ok(tokens) => tokens.len(),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Fallback to byte-estimate token count during infill budgeting"
                );
                segment.len().div_ceil(4).max(1)
            }
        },
    );

    let mut merged_stop = built.fim_tokens.default_stop_sequences();
    if let Some(user_stops) = &request.stop {
        for stop_seq in user_stops {
            if !stop_seq.is_empty() && !merged_stop.contains(stop_seq) {
                merged_stop.push(stop_seq.clone());
            }
        }
    }

    let completion_req = LlamaCppCompletionRequest {
        prompt: built.prompt,
        n_predict: request.n_predict,
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        top_k: request.top_k,
        top_p: request.top_p,
        stream: request.stream,
        stop: Some(merged_stop),
        seed: request.seed,
        ..LlamaCppCompletionRequest::default()
    };

    handle_completion(State(state), client, headers, Json(completion_req)).await
}

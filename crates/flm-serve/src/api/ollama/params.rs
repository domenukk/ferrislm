//! Internal parameter parsing and configuration helpers for Ollama endpoints.

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::GenerationConfig;

use crate::{
    api::ollama::dto::OllamaOptions, backend::InferenceBackend, config::DEFAULT_TEMPERATURE,
    state::AppState,
};

/// Internal bundled parameters for Ollama generation dispatch.
#[derive(Debug, Clone)]
pub struct OllamaGenParams {
    /// Rendered prompt string.
    pub prompt: String,
    /// Number of tokens evaluated in the prompt.
    pub prompt_tokens: usize,
    /// Measured prompt evaluation duration in nanoseconds.
    pub prompt_eval_duration: u64,
    /// Chosen model identifier string.
    pub chosen_model: String,
    /// Resolved generation hyperparameters.
    pub cfg: GenerationConfig,
    /// Maximum new tokens to produce.
    pub max_tokens: usize,
    /// Optional random seed.
    pub seed: Option<u64>,
    /// Whether to force greedy token selection.
    pub greedy: bool,
    /// Custom stop sequences.
    pub stop: Vec<String>,
    /// Whether `<think>` reasoning extraction is enabled (`L106.C.2`).
    pub think: bool,
    /// Declared tool specifications for tool-call extraction (`L106.C.2`).
    pub tools: Vec<flm_tokenizer::ToolSpec>,
    /// Parser dialect derived from backend chat template style (`L106.B.1`).
    pub parser_dialect: flm_tokenizer::chat_template::ParserDialect,
    /// Canonical engine [`flm_common::sampling::SamplingParams`] resolved for this request (`L140.C.4`).
    pub sampling_params: flm_common::sampling::SamplingParams,
    /// Optional token budget limit for reasoning/thinking channels (`L140.C.3`).
    pub reasoning_budget: Option<usize>,
    /// Per-request `keep_alive` policy to apply when generation finishes (`L145.B.2`).
    pub keep_alive: Option<crate::api::ollama::dto::OllamaDuration>,
    /// Optional per-request `LoRA` adapter overrides (`L185.D`).
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
    /// Optional lowered multimodal [`flm_tokenizer::PromptPlan`] (`L209.B`).
    pub prompt_plan: Option<flm_tokenizer::PromptPlan>,
    /// Optional resolved per-request backend on multi-model servers (`L209.B`).
    pub resolved_backend: Option<Arc<dyn InferenceBackend>>,
}

/// Constructs [`OllamaGenParams`] from request options and server state.
///
/// # Errors
/// Returns [`crate::error::ApiError::BadRequest`] if any sampler parameter in `options` is out of range.
pub(super) fn build_gen_params(
    options: Option<&OllamaOptions>,
    state: &AppState,
    prompt: String,
    prompt_tokens: usize,
    prompt_eval_duration: u64,
) -> Result<OllamaGenParams, crate::error::ApiError> {
    build_gen_params_for_backend(
        options,
        state,
        state.backend.as_ref(),
        prompt,
        prompt_tokens,
        prompt_eval_duration,
    )
}

/// Constructs [`OllamaGenParams`] from request options, server state, and an explicit resolved backend.
///
/// # Errors
/// Returns [`crate::error::ApiError::BadRequest`] if any sampler parameter in `options` is out of range.
pub(super) fn build_gen_params_for_backend(
    options: Option<&OllamaOptions>,
    state: &AppState,
    backend: &dyn InferenceBackend,
    prompt: String,
    prompt_tokens: usize,
    prompt_eval_duration: u64,
) -> Result<OllamaGenParams, crate::error::ApiError> {
    let max_tokens = options
        .and_then(|o| o.num_predict)
        .unwrap_or(state.config.default_max_tokens)
        .min(state.config.max_tokens_cap);

    let temp = options
        .and_then(|o| o.temperature)
        .unwrap_or(DEFAULT_TEMPERATURE);
    let greedy = temp <= 0.0;
    let seed = options.and_then(|o| o.seed);

    let mut cfg = backend.default_gen_config();
    cfg.temperature = f64::from(temp);
    if let Some(p) = options.and_then(|o| o.top_p) {
        cfg.top_p = f64::from(p);
    }
    if let Some(k) = options.and_then(|o| o.top_k) {
        cfg.top_k = k;
    }
    if let Some(rp) = options.and_then(|o| o.repeat_penalty) {
        cfg.repetition_penalty = Some(f64::from(rp));
    }
    cfg.max_new_tokens = Some(max_tokens);

    let mut sampling_params =
        flm_common::sampling::SamplingOptions::from_generation_config(&cfg, seed, greedy)
            .to_sampling_params();
    if let Some(opts) = options {
        if let Some(freq) = opts.frequency_penalty {
            sampling_params.frequency_penalty = Some(freq);
        }
        if let Some(pres) = opts.presence_penalty {
            sampling_params.presence_penalty = Some(pres);
        }
        crate::api::completion_validate::apply_extended_sampler_fields(
            &mut sampling_params,
            &opts.extended_sampler_fields(),
            backend,
        )?;
    }

    let mut stop = options
        .and_then(|o| o.stop.as_ref())
        .map_or_else(Vec::new, Clone::clone);
    match backend.chat_template_style() {
        Ok(style) => {
            let marker = style.turn_close_marker();
            if !marker.is_empty() && !stop.iter().any(|s| s == marker) {
                stop.push(marker.to_owned());
            }
        }
        Err(err) => {
            tracing::debug!("chat template style unavailable for stop markers: {err}");
        }
    }
    let parser_dialect = backend
        .chat_template_style()
        .map_or(flm_tokenizer::chat_template::ParserDialect::Standard, |s| {
            s.parser_dialect()
        });

    Ok(OllamaGenParams {
        prompt,
        prompt_tokens,
        prompt_eval_duration,
        chosen_model: backend.model_name().to_owned(),
        cfg,
        max_tokens,
        seed,
        greedy,
        stop,
        think: false,
        tools: Vec::new(),
        parser_dialect,
        sampling_params,
        reasoning_budget: None,
        keep_alive: None,
        lora: options.and_then(|o| o.lora.clone()),
        prompt_plan: None,
        resolved_backend: None,
    })
}

/// Safely converts [`std::time::Duration`] to nanoseconds as `u64`.
pub(super) fn duration_as_nanos_u64(dur: std::time::Duration) -> u64 {
    match u64::try_from(dur.as_nanos()) {
        Ok(ns) => ns,
        Err(err) => {
            tracing::warn!(error = %err, "duration nanos overflowed u64");
            u64::MAX
        }
    }
}

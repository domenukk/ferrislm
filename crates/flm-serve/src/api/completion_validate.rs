//! Validation and request preparation for legacy text completions (`POST /v1/completions`).
//!
//! Enforces `docs/design/serve.md` §16.6 and `docs/design/llama_cpp_parity.md` §5.4–§5.5:
//! modular request validation, token budgeting, `logit_bias` / `logprobs` wiring, and metadata resolution.

#![forbid(unsafe_code)]

use std::sync::atomic::Ordering;

use crate::{
    api::completion_dto::{
        CompletionRequest, DrySequenceBreaker, PromptInput, WireExtendedSamplerFields,
    },
    backend::InferenceBackend,
    config::ServeConfig,
    error::ApiError,
    names,
    state::REQUEST_COUNTER,
};

/// Minimum allowed `OpenAI` `logit_bias` value (`-100.0`).
pub const MIN_LOGIT_BIAS: f32 = -100.0;
/// Maximum allowed `OpenAI` `logit_bias` value (`100.0`).
pub const MAX_LOGIT_BIAS: f32 = 100.0;

fn invalid_sampler_param(param: &str, reason: impl std::fmt::Display) -> ApiError {
    ApiError::BadRequest {
        message: format!("Invalid parameter '{param}': {reason}"),
        param: Some(param.to_owned()),
        code: Some("invalid_parameter".to_owned()),
    }
}

/// Parse a wire sampler stage name into [`flm_common::sampling::SamplerStage`] (`L140.C.4`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] naming `"samplers"` if the stage name is unknown.
pub fn parse_sampler_stage(raw: &str) -> Result<flm_common::sampling::SamplerStage, ApiError> {
    use flm_common::sampling::SamplerStage;
    match raw.trim() {
        "logit_bias" => Ok(SamplerStage::LogitBias),
        "penalties" => Ok(SamplerStage::Penalties),
        "dry" => Ok(SamplerStage::Dry),
        "top_n_sigma" => Ok(SamplerStage::TopNSigma),
        "top_k" => Ok(SamplerStage::TopK),
        "typical" | "typical_p" => Ok(SamplerStage::Typical),
        "top_p" => Ok(SamplerStage::TopP),
        "min_p" => Ok(SamplerStage::MinP),
        "xtc" => Ok(SamplerStage::Xtc),
        "temp_ext" | "temp" | "temperature" => Ok(SamplerStage::TempExt),
        "adaptive_p" => Ok(SamplerStage::AdaptiveP),
        "mirostat_v2" | "mirostat" => Ok(SamplerStage::MirostatV2),
        "grammar_lazy" | "grammar" => Ok(SamplerStage::GrammarLazy),
        "infill" => Ok(SamplerStage::Infill),
        "dist" | "softmax" => Ok(SamplerStage::Dist),
        other => Err(invalid_sampler_param(
            "samplers",
            format!("unknown sampler stage '{other}'"),
        )),
    }
}

fn validate_and_apply_dry_fields(
    params: &mut flm_common::sampling::SamplingParams,
    fields: &WireExtendedSamplerFields<'_>,
    backend: &dyn InferenceBackend,
) -> Result<(), ApiError> {
    if let Some(m) = fields.dry_multiplier
        && (!m.is_finite() || m < 0.0)
    {
        return Err(invalid_sampler_param(
            "dry_multiplier",
            format!("must be finite and >= 0.0, got {m}"),
        ));
    }
    if let Some(b) = fields.dry_base
        && (!b.is_finite() || b < 1.0)
    {
        return Err(invalid_sampler_param(
            "dry_base",
            format!("must be finite and >= 1.0, got {b}"),
        ));
    }
    if let Some(len) = fields.dry_allowed_length
        && len < 1
    {
        return Err(invalid_sampler_param(
            "dry_allowed_length",
            format!("must be >= 1, got {len}"),
        ));
    }
    if let Some(last_n) = fields.dry_penalty_last_n
        && last_n < -1
    {
        return Err(invalid_sampler_param(
            "dry_penalty_last_n",
            format!("must be >= -1, got {last_n}"),
        ));
    }
    let mut dry_breakers = Vec::new();
    if let Some(breakers) = fields.dry_sequence_breakers {
        for entry in breakers {
            match entry {
                DrySequenceBreaker::TokenId(tid) => dry_breakers.push(*tid),
                DrySequenceBreaker::Text(text) => {
                    if text.is_empty() {
                        return Err(invalid_sampler_param(
                            "dry_sequence_breakers",
                            "sequence breaker text entry cannot be empty",
                        ));
                    }
                    let encoded = backend.encode(text, false).map_err(|err| {
                        invalid_sampler_param(
                            "dry_sequence_breakers",
                            format!("failed to encode sequence breaker '{text}': {err}"),
                        )
                    })?;
                    dry_breakers.extend(encoded);
                }
            }
        }
    }
    if fields.dry_multiplier.is_some()
        || fields.dry_base.is_some()
        || fields.dry_allowed_length.is_some()
        || fields.dry_penalty_last_n.is_some()
        || fields.dry_sequence_breakers.is_some()
    {
        let defaults = flm_common::sampling::DryConfig::default();
        let allowed_length = match fields.dry_allowed_length {
            Some(n) => usize::try_from(n).unwrap_or(defaults.allowed_length),
            None => defaults.allowed_length,
        };
        let penalty_last_n = match fields.dry_penalty_last_n.or(fields.repeat_last_n) {
            None | Some(-1 | 0) => 0,
            Some(n) => usize::try_from(n).map_err(|err| {
                invalid_sampler_param(
                    "dry_penalty_last_n",
                    format!("must fit in usize, got {n}: {err}"),
                )
            })?,
        };
        params.dry_config = Some(flm_common::sampling::DryConfig {
            multiplier: fields.dry_multiplier.unwrap_or(defaults.multiplier),
            base: fields.dry_base.unwrap_or(defaults.base),
            allowed_length,
            penalty_last_n,
            seq_breakers: dry_breakers,
        });
    }
    Ok(())
}

fn apply_basic_extended_sampler_fields(
    params: &mut flm_common::sampling::SamplingParams,
    fields: &WireExtendedSamplerFields<'_>,
) -> Result<(), ApiError> {
    if let Some(rp) = fields.repeat_penalty {
        if !rp.is_finite() || rp <= 0.0 {
            return Err(invalid_sampler_param(
                "repeat_penalty",
                format!("must be finite and > 0.0, got {rp}"),
            ));
        }
        params.repetition_penalty = Some(rp);
    }
    if let Some(last_n) = fields.repeat_last_n {
        if last_n < -1 {
            return Err(invalid_sampler_param(
                "repeat_last_n",
                format!("must be >= -1, got {last_n}"),
            ));
        }
        if last_n == 0 {
            params.repetition_penalty = None;
            params.frequency_penalty = None;
            params.presence_penalty = None;
        }
    }
    if let Some(mp) = fields.min_p {
        if !mp.is_finite() || !(0.0..=1.0).contains(&mp) {
            return Err(invalid_sampler_param(
                "min_p",
                format!("must be in [0.0, 1.0], got {mp}"),
            ));
        }
        params.min_p = (mp > 0.0).then_some(mp);
    }
    if let Some(tp) = fields.typical_p {
        if !tp.is_finite() || tp <= 0.0 || tp > 1.0 {
            return Err(invalid_sampler_param(
                "typical_p",
                format!("must be in (0.0, 1.0], got {tp}"),
            ));
        }
        params.typical_p = Some(tp);
    }
    if let Some(sigma) = fields.top_n_sigma {
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(invalid_sampler_param(
                "top_n_sigma",
                format!("must be finite and > 0.0, got {sigma}"),
            ));
        }
        params.top_n_sigma = Some(sigma);
    }
    Ok(())
}

fn apply_xtc_and_mirostat_fields(
    params: &mut flm_common::sampling::SamplingParams,
    fields: &WireExtendedSamplerFields<'_>,
) -> Result<(), ApiError> {
    if let Some(p) = fields.xtc_probability
        && (!p.is_finite() || !(0.0..=1.0).contains(&p))
    {
        return Err(invalid_sampler_param(
            "xtc_probability",
            format!("must be in [0.0, 1.0], got {p}"),
        ));
    }
    if let Some(t) = fields.xtc_threshold
        && (!t.is_finite() || t <= 0.0 || t > 0.5)
    {
        return Err(invalid_sampler_param(
            "xtc_threshold",
            format!("must be in (0.0, 0.5], got {t}"),
        ));
    }
    if fields.xtc_probability.is_some() || fields.xtc_threshold.is_some() {
        let defaults = flm_common::sampling::XtcConfig::default();
        params.xtc_config = Some(flm_common::sampling::XtcConfig {
            probability: fields.xtc_probability.unwrap_or(defaults.probability),
            threshold: fields.xtc_threshold.unwrap_or(defaults.threshold),
        });
    }
    if let Some(m) = fields.mirostat
        && m != 0
        && m != 2
    {
        return Err(invalid_sampler_param(
            "mirostat",
            format!("must be 0 (disabled) or 2 (Mirostat v2), got {m}"),
        ));
    }
    if let Some(tau) = fields.mirostat_tau
        && (!tau.is_finite() || tau <= 0.0)
    {
        return Err(invalid_sampler_param(
            "mirostat_tau",
            format!("must be finite and > 0.0, got {tau}"),
        ));
    }
    if let Some(eta) = fields.mirostat_eta
        && (!eta.is_finite() || eta <= 0.0 || eta > 1.0)
    {
        return Err(invalid_sampler_param(
            "mirostat_eta",
            format!("must be in (0.0, 1.0], got {eta}"),
        ));
    }
    if fields.mirostat == Some(2)
        || (fields.mirostat.is_none()
            && (fields.mirostat_tau.is_some() || fields.mirostat_eta.is_some()))
    {
        let defaults = flm_common::sampling::MirostatV2Config::default();
        params.mirostat_v2 = Some(flm_common::sampling::MirostatV2Config {
            tau: fields.mirostat_tau.unwrap_or(defaults.tau),
            eta: fields.mirostat_eta.unwrap_or(defaults.eta),
        });
    } else if fields.mirostat == Some(0) {
        params.mirostat_v2 = None;
    }
    Ok(())
}

/// Validate and apply [`WireExtendedSamplerFields`] onto a canonical [`flm_common::sampling::SamplingParams`] (`L140.C.4`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] (`400 Bad Request`) naming the invalid field if any parameter
/// is out of its valid range or if any `dry_sequence_breakers` / `samplers` entry is invalid.
pub fn apply_extended_sampler_fields(
    params: &mut flm_common::sampling::SamplingParams,
    fields: &WireExtendedSamplerFields<'_>,
    backend: &dyn InferenceBackend,
) -> Result<(), ApiError> {
    apply_basic_extended_sampler_fields(params, fields)?;
    validate_and_apply_dry_fields(params, fields, backend)?;
    apply_xtc_and_mirostat_fields(params, fields)?;
    if let Some(raw_stages) = fields.samplers {
        if raw_stages.is_empty() {
            return Err(invalid_sampler_param(
                "samplers",
                "samplers array cannot be empty",
            ));
        }
        let mut parsed = Vec::with_capacity(raw_stages.len());
        for stage in raw_stages {
            parsed.push(parse_sampler_stage(stage)?);
        }
        params.sampler_chain = parsed;
    }
    if let Some(np) = fields.n_probs {
        let max_probs = i64::try_from(flm_common::sampling::MAX_TOP_LOGPROBS).unwrap_or(20);
        if np < 0 || np > max_probs {
            return Err(invalid_sampler_param(
                "n_probs",
                format!("must be between 0 and {max_probs}, got {np}"),
            ));
        }
        let np_usize = usize::try_from(np).map_err(|err| {
            invalid_sampler_param("n_probs", format!("must fit in usize, got {np}: {err}"))
        })?;
        if np_usize > 0 {
            params.logprobs = true;
            params.top_logprobs = Some(np_usize);
        }
    }
    Ok(())
}

/// Prepared completion request metadata and parameters.
#[derive(Debug, Clone)]
pub struct PreparedCompletion {
    /// Rendered prompt text string.
    pub prompt: String,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Clamped maximum new tokens.
    pub max_tokens: usize,
    /// Unique completion identifier.
    pub completion_id: String,
    /// Unix timestamp of creation.
    pub now: u64,
    /// Model identifier.
    pub model_name: String,
    /// Generation configuration.
    pub gen_cfg: flm_common::GenerationConfig,
    /// Random seed.
    pub seed: Option<u64>,
    /// Greedy argmax flag.
    pub greedy: bool,
    /// Parsed sparse `(TokenId, bias)` pairs (`docs/design/llama_cpp_parity.md` §5.4).
    pub logit_bias: Vec<(flm_common::TokenId, f32)>,
    /// Requested top-logprobs count (`<= 20`, `docs/design/llama_cpp_parity.md` §5.5).
    pub logprobs: Option<usize>,
    /// Unified [`flm_common::sampling::SamplingParams`] resolved for this completion request.
    pub sampling_params: flm_common::sampling::SamplingParams,
    /// Optional schema/grammar constraint for structured generation (`L143.C.1`).
    pub schema_constraint: Option<flm_engine::SchemaConstraint>,
    /// Whether to include `timings` on every streamed chunk (`L145.B.1`).
    pub timings_per_token: bool,
    /// Number of prompt tokens served from prefix/chunk cache (`L145.B.1`).
    pub cached_prefix_tokens: Option<usize>,
    /// Optional `x-flm-session` identifier (`L145.B.1`).
    pub session_id: Option<String>,
    /// Optional per-request `LoRA` adapter overrides (`L145.D.2`).
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
}

/// Parse and validate an `OpenAI` `logit_bias` map (`{"token_id": bias}`) into deterministic
/// sorted `(TokenId, f32)` pairs (`docs/design/llama_cpp_parity.md` §5.4).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if any key is not a valid `u32` token ID or if any bias value
/// is non-finite or outside `[-100.0, 100.0]`.
pub fn parse_logit_bias_map<S: std::hash::BuildHasher>(
    raw: Option<&std::collections::HashMap<String, f32, S>>,
) -> Result<Vec<(flm_common::TokenId, f32)>, ApiError> {
    let Some(map) = raw else {
        return Ok(Vec::new());
    };
    let mut pairs = Vec::with_capacity(map.len());
    for (key, &bias) in map {
        let token_raw = key.trim().parse::<u32>().map_err(|err| {
            ApiError::bad_request(format!(
                "Invalid token ID '{key}' in logit_bias (must be u32): {err}"
            ))
        })?;
        if !bias.is_finite() || !(MIN_LOGIT_BIAS..=MAX_LOGIT_BIAS).contains(&bias) {
            return Err(ApiError::bad_request(format!(
                "logit_bias value {bias} for token {token_raw} must be finite and within [{MIN_LOGIT_BIAS}, {MAX_LOGIT_BIAS}]"
            )));
        }
        pairs.push((flm_common::TokenId::new(token_raw), bias));
    }
    pairs.sort_by_key(|&(tid, _)| tid.get());
    Ok(pairs)
}

fn validate_completion_request(
    request: &CompletionRequest,
    model_name: &str,
) -> Result<(String, Vec<(flm_common::TokenId, f32)>), ApiError> {
    if request.grammar.is_some() && request.json_schema.is_some() {
        return Err(ApiError::invalid_parameter(
            "grammar",
            "cannot specify both grammar and json_schema",
        ));
    }
    if let Some(n) = request.n
        && n != 1
    {
        return Err(crate::routes::chat::UnsupportedField::N.into_api_error());
    }
    if let Some(best_of) = request.best_of
        && best_of > 1
    {
        return Err(crate::routes::chat::UnsupportedField::BestOf.into_api_error());
    }
    if request.echo == Some(true) && request.logprobs.is_some_and(|n| n > 0) {
        return Err(ApiError::bad_request(
            "echo combined with logprobs > 0 is not supported for prompt tokens",
        ));
    }
    if let Some(lp) = request.logprobs
        && lp > flm_common::sampling::MAX_TOP_LOGPROBS
    {
        return Err(ApiError::bad_request(format!(
            "logprobs ({lp}) cannot exceed {}",
            flm_common::sampling::MAX_TOP_LOGPROBS
        )));
    }
    let logit_bias = parse_logit_bias_map(request.logit_bias.as_ref())?;
    if let Some(ref m) = request.model
        && m != model_name
    {
        return Err(ApiError::not_found(format!(
            "Model '{m}' not found. Available model: '{model_name}'"
        )));
    }
    let prompt = match &request.prompt {
        PromptInput::Single(s) => s.clone(),
        PromptInput::Multiple(v) if v.is_empty() => {
            return Err(ApiError::bad_request(names::ERR_MSG_EMPTY_PROMPT));
        }
        PromptInput::Multiple(v) => v.join(names::NEWLINE),
    };
    Ok((prompt, logit_bias))
}

fn resolve_completion_config(
    request: &CompletionRequest,
    backend: &dyn InferenceBackend,
    config: &ServeConfig,
    logit_bias: &[(flm_common::TokenId, f32)],
) -> Result<
    (
        usize,
        flm_common::GenerationConfig,
        bool,
        flm_common::sampling::SamplingParams,
    ),
    ApiError,
> {
    let max_tokens = request
        .max_tokens
        .unwrap_or(config.default_max_tokens)
        .min(config.max_tokens_cap);

    let mut gen_cfg = backend.default_gen_config();
    if let Some(t) = request.temperature {
        gen_cfg.temperature = f64::from(t);
    }
    if let Some(p) = request.top_p {
        gen_cfg.top_p = f64::from(p);
    }
    if let Some(k) = request.top_k {
        gen_cfg.top_k = k;
    }
    if let Some(rp) = request.repeat_penalty {
        gen_cfg.repetition_penalty = Some(f64::from(rp));
    }
    gen_cfg.max_new_tokens = Some(max_tokens);
    let greedy = match request.greedy {
        Some(true) => true,
        _ => request.temperature.is_some_and(|t| t <= 0.0),
    };
    let top_logprobs = match request.logprobs {
        Some(n) => n.min(flm_common::sampling::MAX_TOP_LOGPROBS),
        None => 0,
    };
    let mut sampling_params = flm_common::sampling::SamplingOptions::from_generation_config(
        &gen_cfg,
        request.seed,
        greedy,
    )
    .to_sampling_params();
    if let Some(freq) = request.frequency_penalty {
        sampling_params.frequency_penalty = Some(freq);
    }
    if let Some(pres) = request.presence_penalty {
        sampling_params.presence_penalty = Some(pres);
    }
    sampling_params.logit_bias = logit_bias.to_vec();
    sampling_params.logprobs = top_logprobs > 0;
    sampling_params.top_logprobs = (top_logprobs > 0).then_some(top_logprobs);
    apply_extended_sampler_fields(
        &mut sampling_params,
        &request.extended_sampler_fields(),
        backend,
    )?;
    Ok((max_tokens, gen_cfg, greedy, sampling_params))
}

impl PreparedCompletion {
    /// Validate and prepare parameters for legacy text completion.
    ///
    /// # Errors
    /// Returns [`ApiError`] if parameters are unsupported, prompt is empty, or encoding fails.
    pub fn prepare(
        request: &CompletionRequest,
        backend: &dyn InferenceBackend,
        config: &ServeConfig,
    ) -> Result<Self, ApiError> {
        let model_name = backend.model_name().to_owned();
        let (prompt, logit_bias) = validate_completion_request(request, &model_name)?;

        if prompt.len() > config.max_prompt_tokens.saturating_mul(64) {
            return Err(ApiError::bad_request(names::MSG_PROMPT_TOO_LONG));
        }

        let prompt_tokens = backend
            .encode(&prompt, false)
            .map_err(|e| ApiError::bad_request(format!("Failed to encode prompt: {e}")))?
            .len();

        if prompt_tokens > config.max_prompt_tokens {
            return Err(ApiError::bad_request(names::MSG_PROMPT_TOO_LONG));
        }

        let (max_tokens, gen_cfg, greedy, sampling_params) =
            resolve_completion_config(request, backend, config, &logit_bias)?;
        let schema_constraint = if let Some(ref grammar_str) = request.grammar {
            let vocab = crate::api::prep::resolve_vocab_tokens_for_backend(backend);
            let parsed =
                flm_engine::grammar::GbnfGrammar::parse_gbnf(grammar_str).map_err(|err| {
                    ApiError::invalid_parameter(
                        "grammar",
                        format!("failed to parse GBNF grammar: {err}"),
                    )
                })?;
            let automaton =
                flm_engine::grammar::GbnfAutomaton::new(parsed, "root").map_err(|err| {
                    ApiError::invalid_parameter(
                        "grammar",
                        format!("failed to initialize GBNF automaton: {err}"),
                    )
                })?;
            let mut constraint =
                flm_engine::SchemaConstraint::with_gbnf_automaton(automaton, vocab);
            if let Some(ref triggers) = request.grammar_triggers
                && !triggers.is_empty()
            {
                let specs: Vec<_> = triggers
                    .iter()
                    .map(crate::api::dto::GrammarTrigger::to_engine_spec)
                    .collect();
                let mut preserved = Vec::new();
                if let Some(tokens) = &request.preserved_tokens {
                    preserved.clone_from(tokens);
                }
                constraint = constraint
                    .with_lazy_triggers(&specs, &preserved)
                    .map_err(|err| {
                        ApiError::invalid_parameter("grammar_triggers", err.to_string())
                    })?;
            }
            Some(constraint)
        } else {
            None
        };
        let effective_logprobs = sampling_params.top_logprobs.or(request.logprobs);
        let counter = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed) % 0x10000;
        let elapsed = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => d,
            Err(err) => {
                tracing::warn!(error = %err, "system time before UNIX epoch");
                std::time::Duration::ZERO
            }
        };
        let completion_id = format!(
            "{}{:x}{:04x}",
            names::PREFIX_COMPLETION_ID,
            elapsed.as_millis(),
            counter
        );

        Ok(Self {
            prompt,
            prompt_tokens,
            max_tokens,
            completion_id,
            now: elapsed.as_secs(),
            model_name,
            gen_cfg,
            seed: request.seed,
            greedy,
            logit_bias,
            logprobs: effective_logprobs,
            sampling_params,
            schema_constraint,
            timings_per_token: request.timings_per_token == Some(true),
            cached_prefix_tokens: None,
            session_id: None,
            lora: request.lora.clone(),
        })
    }
}

/// Validate chat completion request against active model template capabilities and kwargs (`L143.A.2`).
///
/// # Errors
/// - Returns [`ApiError::invalid_parameter`] (`400`) if `tools` or `tool_choice` is specified but
///   the active model's template lacks `supports_tools`.
/// - Returns [`ApiError::invalid_parameter`] (`400`) naming the unsupported kwarg if
///   `chat_template_kwargs` contains arguments not declared in `supported_kwargs`.
pub fn validate_chat_template_caps_and_kwargs(
    request: &crate::api::dto::ChatCompletionRequest,
    backend: &dyn InferenceBackend,
) -> Result<(), ApiError> {
    let caps = backend.template_caps().map_err(|err| {
        tracing::warn!(error = %err, "failed to compute chat template capabilities");
        ApiError::internal(err.to_string(), names::ERROR_TYPE_TEMPLATE)
    })?;

    // 1. Check tools capability
    let has_tools = request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty());
    let has_tool_choice = request.tool_choice.is_some();
    if (has_tools || has_tool_choice) && !caps.supports_tools() {
        let param = if has_tools { "tools" } else { "tool_choice" };
        return Err(ApiError::invalid_parameter(
            param,
            "Template does not support tools",
        ));
    }

    // 2. Check typed content parts capability
    let has_typed_parts = request.messages.iter().any(|m| match &m.content {
        Some(crate::api::dto::IncomingMessageContent::Parts(parts)) => {
            parts.len() > 1
                || parts
                    .iter()
                    .any(|p| !matches!(p, crate::api::dto::IncomingContentPart::Text { .. }))
        }
        _ => false,
    });
    if has_typed_parts && !caps.supports_typed_content_parts() {
        return Err(ApiError::invalid_parameter(
            "messages",
            "Template does not support typed content parts",
        ));
    }

    // 3. Check chat_template_kwargs against supported_kwargs
    if let Some(ref kwargs) = request.chat_template_kwargs {
        for key in kwargs.keys() {
            if !caps.supported_kwargs.contains(key) {
                return Err(ApiError::invalid_parameter(
                    "chat_template_kwargs",
                    format!("unsupported template argument '{key}'"),
                ));
            }
        }
    }

    Ok(())
}

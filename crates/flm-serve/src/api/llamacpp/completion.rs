//! llama.cpp completion request parameters and entry point handler.

#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use axum::{Json, extract::State, response::Response};
use flm_common::GenerationConfig;

use crate::{
    api::llamacpp::{
        dto::LlamaCppCompletionRequest, non_stream::handle_non_stream_llamacpp_completion,
        stream::stream_llamacpp_completion,
    },
    config::DEFAULT_TEMPERATURE,
    error::ApiError,
    names,
    state::AppState,
};

/// Internal bundled parameters for llama.cpp completion generation.
#[derive(Debug, Clone)]
pub struct LlamaCppGenParams {
    /// Input prompt text.
    pub prompt: String,
    /// Number of prompt tokens.
    pub prompt_tokens_len: usize,
    /// Measured prompt evaluation duration in milliseconds.
    pub prompt_eval_ms: f64,
    /// Resolved generation hyperparameters.
    pub cfg: GenerationConfig,
    /// Maximum new tokens to produce.
    pub max_tokens: usize,
    /// Optional random seed.
    pub seed: Option<u64>,
    /// Whether greedy selection is enforced.
    pub greedy: bool,
    /// Sampling temperature used for reporting.
    pub temperature: f32,
    /// Top-k candidate limit used for reporting.
    pub top_k: usize,
    /// Nucleus probability cutoff used for reporting.
    pub top_p: f32,
    /// Custom stop sequences.
    pub stop: Vec<String>,
    /// Canonical engine [`flm_common::sampling::SamplingParams`] resolved for this request (`L140.C.4`).
    pub sampling_params: flm_common::sampling::SamplingParams,
    /// Optional schema/grammar constraint for structured generation (`L143.C.1`).
    pub schema_constraint: Option<flm_engine::SchemaConstraint>,
    /// Optional reasoning token budget limit (`L140.C.3`).
    pub reasoning_budget: Option<usize>,
    /// Whether to include `timings` on every streamed chunk (`L145.B.1`).
    pub timings_per_token: bool,
    /// Number of prompt tokens served from prefix/chunk cache (`L145.B.1`).
    pub cached_prefix_tokens: Option<usize>,
    /// Optional `x-flm-session` identifier (`L145.B.1`).
    pub session_id: Option<String>,
    /// Optional per-request `LoRA` adapter overrides (`L145.D.2`).
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
}

fn extract_session_header(headers: &http::HeaderMap) -> Result<Option<String>, ApiError> {
    crate::api::chat::extract_validated_session_id_header(headers)
}

fn build_completion_params(
    request: &LlamaCppCompletionRequest,
    state: &AppState,
    prompt_tokens_len: usize,
    prompt_eval_ms: f64,
    session_id: Option<String>,
    cached_prefix_tokens: Option<usize>,
) -> Result<LlamaCppGenParams, ApiError> {
    let reasoning_budget = request
        .reasoning_budget_tokens
        .or(request.thinking_budget_tokens);
    crate::api::reasoning_budget::validate_thinking_channel_if_budget_requested(
        reasoning_budget,
        state.backend.as_ref(),
    )?;

    if request.grammar.is_some() && request.json_schema.is_some() {
        return Err(ApiError::invalid_parameter(
            "grammar",
            "cannot specify both grammar and json_schema",
        ));
    }

    let max_tokens = request
        .n_predict
        .or(request.max_tokens)
        .unwrap_or(state.config.default_max_tokens)
        .min(state.config.max_tokens_cap);

    let temp = request.temperature.unwrap_or(DEFAULT_TEMPERATURE);
    let greedy = temp <= 0.0;

    let mut cfg = state.backend.default_gen_config();
    cfg.temperature = f64::from(temp);
    if let Some(p) = request.top_p {
        cfg.top_p = f64::from(p);
    } else {
        cfg.top_p = f64::from(names::LLAMACPP_DEFAULT_TOP_P);
    }
    if let Some(k) = request.top_k {
        cfg.top_k = k;
    } else {
        cfg.top_k = names::LLAMACPP_DEFAULT_TOP_K;
    }
    if let Some(rp) = request.repeat_penalty {
        cfg.repetition_penalty = Some(f64::from(rp));
    }
    cfg.max_new_tokens = Some(max_tokens);

    let mut sampling_params =
        flm_common::sampling::SamplingOptions::from_generation_config(&cfg, request.seed, greedy)
            .to_sampling_params();
    if let Some(freq) = request.frequency_penalty {
        sampling_params.frequency_penalty = Some(freq);
    }
    if let Some(pres) = request.presence_penalty {
        sampling_params.presence_penalty = Some(pres);
    }
    crate::api::completion_validate::apply_extended_sampler_fields(
        &mut sampling_params,
        &request.extended_sampler_fields(),
        &*state.backend,
    )?;

    let schema_constraint = if let Some(ref grammar_str) = request.grammar {
        let vocab = crate::api::prep::resolve_vocab_tokens_for_backend(&*state.backend);
        let parsed = flm_engine::grammar::GbnfGrammar::parse_gbnf(grammar_str).map_err(|err| {
            ApiError::invalid_parameter("grammar", format!("failed to parse GBNF grammar: {err}"))
        })?;
        let automaton = flm_engine::grammar::GbnfAutomaton::new(parsed, "root").map_err(|err| {
            ApiError::invalid_parameter(
                "grammar",
                format!("failed to initialize GBNF automaton: {err}"),
            )
        })?;
        let mut constraint = flm_engine::SchemaConstraint::with_gbnf_automaton(automaton, vocab);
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
                .map_err(|err| ApiError::invalid_parameter("grammar_triggers", err.to_string()))?;
        }
        Some(constraint)
    } else {
        None
    };

    let stop = request.stop.as_ref().map_or_else(Vec::new, Clone::clone);

    Ok(LlamaCppGenParams {
        prompt: request.prompt.clone(),
        prompt_tokens_len,
        prompt_eval_ms,
        cfg,
        max_tokens,
        seed: request.seed,
        greedy,
        temperature: temp,
        top_k: request.top_k.unwrap_or(names::LLAMACPP_DEFAULT_TOP_K),
        top_p: request.top_p.unwrap_or(names::LLAMACPP_DEFAULT_TOP_P),
        stop,
        sampling_params,
        schema_constraint,
        reasoning_budget,
        timings_per_token: request.timings_per_token == Some(true),
        cached_prefix_tokens,
        session_id,
        lora: request.lora.clone(),
    })
}

/// Handle `POST /completion` request (streaming SSE or non-streaming JSON).
///
/// # Errors
/// Returns [`ApiError`] if prompt is empty or generation fails.
pub async fn handle_completion(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: http::HeaderMap,
    Json(request): Json<LlamaCppCompletionRequest>,
) -> Result<Response, ApiError> {
    if state.is_shutting_down() {
        return Err(ApiError::internal(
            names::STATUS_INTERNAL_SERVER_ERROR_TEXT,
            names::ERROR_TYPE_SERVER,
        ));
    }
    if request.prompt.is_empty() {
        return Err(ApiError::bad_request(names::ERR_MSG_EMPTY_PROMPT));
    }
    let session_id = extract_session_header(&headers)?;
    crate::api::lora::validate_request_lora_adapters(&state.lora_manager, request.lora.as_deref())?;

    let prompt_start = Instant::now();
    let prompt_tokens = state.backend.encode(&request.prompt, true).map_err(|e| {
        ApiError::internal(
            format!("Prompt tokenization failed: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    let auth_client = client.as_ref().map(|axum::Extension(c)| c);
    let tenant_name = auth_client.and_then(|c| {
        state
            .key_ring()
            .map_or(None, |ring| ring.find_by_client(c).map(|k| k.name.clone()))
    });
    let cached_prefix_tokens = {
        let state_for_turn = Arc::clone(&state);
        let session_for_turn = session_id.clone();
        let tenant_for_turn = tenant_name;
        let lora_for_turn = request.lora.clone();
        let prompt_for_turn = request.prompt.clone();
        let checkpoint_policy = if matches!(request.stream, Some(true)) {
            crate::backend::SessionTurnCheckpointPolicy::DeferToRuntime
        } else {
            crate::backend::SessionTurnCheckpointPolicy::EagerRollingCheckpoint
        };
        tokio::task::spawn_blocking(move || {
            crate::inference::with_active_tenant_scope(tenant_for_turn.as_deref(), || {
                crate::inference::with_active_lora_context(
                    &state_for_turn.lora_manager,
                    lora_for_turn.as_deref(),
                    || {
                        state_for_turn.backend.prepare_session_turn_with_policy(
                            session_for_turn.as_deref(),
                            tenant_for_turn.as_deref(),
                            &prompt_for_turn,
                            checkpoint_policy,
                        )
                    },
                )
            })
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("prepare_session_turn blocking worker failed: {join_err}"),
                names::ERROR_TYPE_SERVER,
            )
        })??
    };
    let prompt_eval_ms = prompt_start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;

    let is_stream = matches!(request.stream, Some(true));
    let mut params = build_completion_params(
        &request,
        &state,
        prompt_tokens.len(),
        prompt_eval_ms,
        session_id,
        cached_prefix_tokens,
    )?;
    let (clamped_max, budget_reservation) = state.authorize_and_reserve_model_quota(
        auth_client,
        None,
        params.prompt_tokens_len,
        params.max_tokens,
    )?;
    params.max_tokens = clamped_max;
    params.cfg.max_new_tokens = Some(clamped_max);

    if is_stream {
        Ok(stream_llamacpp_completion(
            state,
            params,
            budget_reservation,
        ))
    } else {
        handle_non_stream_llamacpp_completion(state, params, budget_reservation).await
    }
}

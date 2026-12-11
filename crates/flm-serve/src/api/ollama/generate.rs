//! Ollama text generation endpoint handler.
//!
//! Handles `POST /api/generate` with honest timing telemetry and explicit error logging.

#![forbid(unsafe_code)]

use std::{
    sync::Arc,
    time::{Instant, SystemTime},
};

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};

use crate::{
    api::ollama::{
        dto::{OllamaGenerateRequest, OllamaGenerateResponse, OllamaThinkValue},
        generate_stream::stream_ollama_generate,
        iso8601::format_iso8601,
        params::{OllamaGenParams, build_gen_params, duration_as_nanos_u64},
        tags::check_model_match,
    },
    error::ApiError,
    names,
    state::AppState,
};

/// Handle `POST /api/generate` request (streaming NDJSON or non-streaming JSON).
///
/// # Errors
/// Returns [`ApiError`] if model is unknown, prompt is empty without `keep_alive`, or generation fails.
pub async fn handle_generate(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(request): Json<OllamaGenerateRequest>,
) -> Result<Response, ApiError> {
    let start_instant = Instant::now();
    if state.is_shutting_down() {
        return Err(ApiError::internal(
            names::STATUS_INTERNAL_SERVER_ERROR_TEXT,
            names::ERROR_TYPE_SERVER,
        ));
    }

    let current_model = state.backend.model_name();
    let is_alias = request.model.as_deref().is_some_and(|m| {
        crate::api::ollama::lifecycle::find_ollama_alias_for_state(&state, m).is_some()
    });
    if !is_alias && !check_model_match(request.model.as_deref(), current_model) {
        return Err(ApiError::not_found(format!(
            "{}: '{}'",
            names::MSG_MODEL_NOT_FOUND,
            request.model.as_deref().unwrap_or("")
        )));
    }

    let prompt_text = if let Some(sys) = &request.system
        && !request.raw.unwrap_or(false)
        && !sys.is_empty()
    {
        format!("{sys}\n\n{}", request.prompt)
    } else {
        request.prompt.clone()
    };

    if prompt_text.trim().is_empty() {
        if let Some(ref ka) = request.keep_alive {
            let is_unload = ka.is_zero();
            crate::api::ollama::lifecycle::apply_ollama_keep_alive_for_state(&state, Some(ka));
            let reason = if is_unload { "unload" } else { "load" };
            let resp = OllamaGenerateResponse {
                model: current_model.to_owned(),
                created_at: format_iso8601(SystemTime::now()),
                response: String::new(),
                thinking: None,
                done_reason: Some(reason.to_owned()),
                done: true,
                total_duration: Some(0),
                load_duration: Some(0),
                prompt_eval_count: None,
                prompt_eval_duration: None,
                eval_count: None,
                eval_duration: None,
            };
            return Ok(Json(resp).into_response());
        }
        return Err(ApiError::bad_request(names::ERR_MSG_EMPTY_PROMPT));
    }
    crate::api::ollama::lifecycle::mark_ollama_model_loaded_for_state(&state);

    let prompt_start = Instant::now();
    let prompt_tokens = state.backend.encode(&prompt_text, true).map_err(|e| {
        ApiError::internal(
            format!("Prompt tokenization failed: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    let prompt_eval_dur_nanos = duration_as_nanos_u64(prompt_start.elapsed());

    let think_budget = request
        .think
        .as_ref()
        .and_then(OllamaThinkValue::budget_tokens);
    if think_budget.is_some()
        || request
            .think
            .as_ref()
            .is_some_and(OllamaThinkValue::is_enabled)
    {
        crate::api::reasoning_budget::validate_thinking_channel_if_budget_requested(
            think_budget.or(Some(0)),
            state.backend.as_ref(),
        )?;
    }

    let mut params = build_gen_params(
        request.options.as_ref(),
        &state,
        prompt_text,
        prompt_tokens.len(),
        prompt_eval_dur_nanos,
    )?;
    let (clamped_max, budget_reservation) = state.authorize_and_reserve_model_quota(
        client.as_ref().map(|axum::Extension(c)| c),
        request.model.as_deref(),
        params.prompt_tokens,
        params.max_tokens,
    )?;
    params.max_tokens = clamped_max;
    params.cfg.max_new_tokens = Some(clamped_max);
    params.think = !matches!(request.think, Some(OllamaThinkValue::Bool(false)));
    params.reasoning_budget = think_budget;
    params.keep_alive = request.keep_alive;
    if request.lora.is_some() {
        params.lora = request.lora;
    }
    crate::api::lora::validate_request_lora_adapters(&state.lora_manager, params.lora.as_deref())?;
    let is_stream = !matches!(request.stream, Some(false));

    if is_stream {
        Ok(stream_ollama_generate(
            state,
            params,
            start_instant,
            budget_reservation,
        ))
    } else {
        handle_non_stream_ollama_generate(state, params, start_instant, budget_reservation).await
    }
}

fn execute_non_stream_generate(
    state: &Arc<AppState>,
    params: &OllamaGenParams,
) -> Result<(String, usize, u64, u64), ApiError> {
    let req_guard = crate::state::RequestGuard::new(
        Arc::clone(state),
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    );
    let lock_start = Instant::now();
    let guard = state.acquire_inference_lock();
    state.track_prompt_tokens(params.prompt_tokens);
    let load_duration_nanos = duration_as_nanos_u64(lock_start.elapsed());
    let gen_start = Instant::now();
    let mut generated_count = 0usize;
    let mut accumulated = String::new();

    let thinking_dfa =
        if crate::api::reasoning_budget::model_has_thinking_channel(state.backend.as_ref()) {
            Some(
                crate::api::reasoning_budget::build_thinking_dfa_for_generation(
                    params.reasoning_budget,
                    state.backend.as_ref(),
                ),
            )
        } else {
            None
        };

    let gen_res = crate::api::reasoning_budget::with_active_thinking_dfa(thinking_dfa, || {
        crate::inference::with_active_lora_context(
            &state.lora_manager,
            params.lora.as_deref(),
            || {
                crate::inference::with_active_sampling_params(&params.sampling_params, || {
                    state.backend.generate_stream(
                        &params.prompt,
                        Some(&params.cfg),
                        Some(params.max_tokens),
                        params.seed,
                        params.greedy,
                        &mut |token_str, token_id| {
                            if state.is_shutting_down() || token_id == u32::MAX {
                                return Ok(false);
                            }
                            generated_count = generated_count.saturating_add(1);
                            accumulated.push_str(token_str);

                            for stop_seq in &params.stop {
                                let seq = stop_seq.as_str();
                                if seq.is_empty() {
                                    continue;
                                }
                                if let Some(pos) = accumulated.find(seq) {
                                    accumulated.truncate(pos);
                                    return Ok(false);
                                }
                            }

                            Ok(generated_count < params.max_tokens)
                        },
                    )
                })
            },
        )
    });

    let generated_text = match gen_res {
        Ok(text) => {
            if !accumulated.is_empty() && accumulated.len() < text.len() {
                accumulated
            } else {
                text
            }
        }
        Err(e) => {
            tracing::error!("Text generation failed: {e}");
            return Err(ApiError::internal(
                format!("Text generation failed: {e}"),
                names::ERROR_TYPE_INFERENCE,
            ));
        }
    };

    state.track_completion_tokens(generated_count);
    let eval_duration_nanos = duration_as_nanos_u64(gen_start.elapsed());
    drop(guard);
    drop(req_guard);
    Ok((
        generated_text,
        generated_count,
        load_duration_nanos,
        eval_duration_nanos,
    ))
}

fn build_non_stream_generate_response(
    params: OllamaGenParams,
    response_text: String,
    thinking: Option<String>,
    count: usize,
    load_nanos: u64,
    eval_nanos: u64,
    total_nanos: u64,
) -> OllamaGenerateResponse {
    let done_reason = if count >= params.max_tokens {
        names::FINISH_REASON_LENGTH
    } else {
        names::FINISH_REASON_STOP
    };

    OllamaGenerateResponse {
        model: params.chosen_model,
        created_at: format_iso8601(SystemTime::now()),
        response: response_text,
        thinking,
        done_reason: Some(done_reason.to_owned()),
        done: true,
        total_duration: Some(total_nanos),
        load_duration: Some(load_nanos),
        prompt_eval_count: Some(params.prompt_tokens),
        prompt_eval_duration: Some(params.prompt_eval_duration),
        eval_count: Some(count),
        eval_duration: Some(eval_nanos),
    }
}

async fn handle_non_stream_ollama_generate(
    state: Arc<AppState>,
    params: OllamaGenParams,
    start_instant: Instant,
    mut budget_reservation: Option<crate::quota::TokenBudgetReservation>,
) -> Result<Response, ApiError> {
    let (response_text, count, load_nanos, eval_nanos) = {
        let (state_ref, params_ref) = (Arc::clone(&state), params.clone());
        tokio::task::spawn_blocking(move || execute_non_stream_generate(&state_ref, &params_ref))
            .await
            .map_err(|e| {
                ApiError::internal(
                    format!("Inference task failed: {e}"),
                    names::ERROR_TYPE_SERVER,
                )
            })??
    };
    if let Some(ref mut reservation) = budget_reservation {
        let total_u64 = (params.prompt_tokens.saturating_add(count)) as u64;
        let usage = reservation.commit_actual(total_u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed ollama generate quota usage"
        );
    }

    let total_nanos = duration_as_nanos_u64(start_instant.elapsed());
    crate::api::ollama::lifecycle::apply_ollama_keep_alive_for_state(
        &state,
        params.keep_alive.as_ref(),
    );
    let (reasoning_opt, cleaned_text) =
        crate::api::chat_non_stream::extract_thinking_tags(&response_text);
    let thinking = if params.think { reasoning_opt } else { None };
    let response = build_non_stream_generate_response(
        params,
        cleaned_text,
        thinking,
        count,
        load_nanos,
        eval_nanos,
        total_nanos,
    );

    Ok(Json(response).into_response())
}

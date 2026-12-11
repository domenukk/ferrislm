//! Non-streaming generation handler for llama.cpp completion endpoint.

#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use axum::{
    Json,
    response::{IntoResponse, Response},
};

use crate::{
    api::llamacpp::{
        completion::LlamaCppGenParams,
        dto::{LlamaCppCompletionResponse, LlamaCppGenSettings, LlamaCppTimings},
    },
    error::ApiError,
    names,
    state::AppState,
};

struct NonStreamGenOutcome {
    final_text: String,
    generated_count: usize,
    stopped_word: bool,
    stopping_word: String,
    first_token_ms: Option<f64>,
    total_gen_ms: f64,
    cached_prefix_tokens: Option<usize>,
    draft_n: usize,
    draft_n_accepted: usize,
}

fn build_completion_response(
    model_name: String,
    params: LlamaCppGenParams,
    outcome: NonStreamGenOutcome,
) -> LlamaCppCompletionResponse {
    let (prefill_ms, raw_predicted_ms) = crate::api::completions::split_measured_completion_timings(
        outcome.total_gen_ms,
        outcome.first_token_ms,
    );
    let prompt_ms = params.prompt_eval_ms.max(0.0) + prefill_ms;
    let predicted_ms = if outcome.generated_count > 0 {
        raw_predicted_ms
    } else {
        0.0
    };

    let cache_n = match outcome.cached_prefix_tokens {
        Some(n) => n.min(params.prompt_tokens_len),
        None => 0,
    };
    let prompt_n = params.prompt_tokens_len.saturating_sub(cache_n);

    let stopped_limit = !outcome.stopped_word && outcome.generated_count >= params.max_tokens;
    let stopped_eos = !outcome.stopped_word && !stopped_limit;

    LlamaCppCompletionResponse {
        content: outcome.final_text,
        id_slot: 0,
        stop: true,
        model: model_name,
        tokens_predicted: outcome.generated_count,
        tokens_evaluated: params.prompt_tokens_len,
        generation_settings: LlamaCppGenSettings {
            n_predict: params.max_tokens,
            seed: params.seed.unwrap_or(names::LLAMACPP_DEFAULT_SEED),
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
        },
        prompt: params.prompt,
        truncated: false,
        stopped_eos,
        stopped_limit,
        stopped_word: outcome.stopped_word,
        stopping_word: outcome.stopping_word,
        timings: LlamaCppTimings::from_counts(
            cache_n,
            prompt_n,
            prompt_ms,
            outcome.generated_count,
            predicted_ms,
            outcome.draft_n,
            outcome.draft_n_accepted,
        ),
    }
}

fn check_stop_seqs(
    accumulated_text: &mut String,
    prev_len: usize,
    stop: &[String],
    stopped_word: &mut bool,
    stopping_word: &mut String,
) -> bool {
    if let Some((pos, matched)) =
        crate::api::completions::find_trailing_stop_sequence(accumulated_text, prev_len, stop)
    {
        accumulated_text.truncate(pos);
        *stopped_word = true;
        stopping_word.clear();
        stopping_word.push_str(matched);
        return true;
    }
    false
}

struct NonStreamAccumulator<'a> {
    params: &'a LlamaCppGenParams,
    generated_count: usize,
    accumulated_text: String,
    decoder: crate::detokenize::Utf8ByteDecoder,
    stopped_word: bool,
    stopping_word: String,
    first_token_ms: Option<f64>,
}

impl<'a> NonStreamAccumulator<'a> {
    const fn new(params: &'a LlamaCppGenParams) -> Self {
        Self {
            params,
            generated_count: 0,
            accumulated_text: String::new(),
            decoder: crate::detokenize::Utf8ByteDecoder::new(),
            stopped_word: false,
            stopping_word: String::new(),
            first_token_ms: None,
        }
    }

    fn step(&mut self, token_str: &str, elapsed_ms: f64) -> bool {
        if self.first_token_ms.is_none() {
            self.first_token_ms = Some(elapsed_ms);
        }
        self.generated_count = self.generated_count.saturating_add(1);
        if let Some(valid_str) = self.decoder.feed_token(token_str) {
            let prev_len = self.accumulated_text.len();
            self.accumulated_text.push_str(&valid_str);
            if check_stop_seqs(
                &mut self.accumulated_text,
                prev_len,
                &self.params.stop,
                &mut self.stopped_word,
                &mut self.stopping_word,
            ) {
                return false;
            }
        }

        self.generated_count < self.params.max_tokens
    }
}

fn execute_non_stream_generation(
    state: &AppState,
    params: &LlamaCppGenParams,
) -> Result<NonStreamGenOutcome, ApiError> {
    state.track_request_start();
    state.track_prompt_tokens(params.prompt_tokens_len);
    let guard = state.acquire_inference_lock();
    let gen_start = Instant::now();
    let mut acc = NonStreamAccumulator::new(params);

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
        crate::inference::with_active_schema_constraint(params.schema_constraint.as_ref(), || {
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
                                let elapsed_ms =
                                    gen_start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;
                                Ok(acc.step(token_str, elapsed_ms))
                            },
                        )
                    })
                },
            )
        })
    });

    let final_text = match gen_res {
        Ok(text) => {
            if acc.stopped_word {
                acc.accumulated_text
            } else {
                text
            }
        }
        Err(e) => {
            drop(guard);
            state.track_request_end();
            tracing::error!("Text generation failed: {e}");
            return Err(ApiError::internal(
                format!("Text generation failed: {e}"),
                names::ERROR_TYPE_INFERENCE,
            ));
        }
    };

    let total_gen_ms = gen_start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;
    let (prefill_ms, raw_predicted_ms) = crate::api::completions::split_measured_completion_timings(
        total_gen_ms,
        acc.first_token_ms,
    );
    let prompt_ms = params.prompt_eval_ms.max(0.0) + prefill_ms;
    let predicted_ms = if acc.generated_count > 0 {
        raw_predicted_ms
    } else {
        0.0
    };
    let cached_prefix_tokens = params
        .cached_prefix_tokens
        .or_else(|| {
            state
                .backend
                .last_cached_prefix_tokens(params.session_id.as_deref())
        })
        .filter(|&n| n > 0)
        .map(|n| n.min(params.prompt_tokens_len));
    let cache_n = match cached_prefix_tokens {
        Some(c) => {
            state.track_prefix_reuse(c);
            c
        }
        None => 0,
    };
    state.track_completion_tokens(acc.generated_count);
    let draft_n = usize::try_from(state.spec_draft_tokens_total()).unwrap_or_else(|err| {
        tracing::debug!(error = %err, "draft_n usize conversion overflow");
        0
    });
    let draft_n_accepted =
        usize::try_from(state.spec_accepted_tokens_total()).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "draft_n_accepted usize conversion overflow");
            0
        });
    let prompt_n = params.prompt_tokens_len.saturating_sub(cache_n);
    let timings = LlamaCppTimings::from_counts(
        cache_n,
        prompt_n,
        prompt_ms,
        acc.generated_count,
        predicted_ms,
        draft_n,
        draft_n_accepted,
    );
    state.record_turn_timings(&timings, 0.0);
    drop(guard);
    state.track_request_end();
    Ok(NonStreamGenOutcome {
        final_text,
        generated_count: acc.generated_count,
        stopped_word: acc.stopped_word,
        stopping_word: acc.stopping_word,
        first_token_ms: acc.first_token_ms,
        total_gen_ms,
        cached_prefix_tokens,
        draft_n,
        draft_n_accepted,
    })
}

pub(super) async fn handle_non_stream_llamacpp_completion(
    state: Arc<AppState>,
    params: LlamaCppGenParams,
    mut budget_reservation: Option<crate::quota::TokenBudgetReservation>,
) -> Result<Response, ApiError> {
    let model_name = state.backend.model_name().to_owned();
    let params_for_response = params.clone();

    tokio::task::yield_now().await;
    let mut outcome =
        tokio::task::spawn_blocking(move || execute_non_stream_generation(&state, &params))
            .await
            .map_err(|e| {
                ApiError::internal(
                    format!("Inference task failed: {e}"),
                    names::ERROR_TYPE_SERVER,
                )
            })??;

    if let Some(ref mut reservation) = budget_reservation {
        let total_u64 = (params_for_response
            .prompt_tokens_len
            .saturating_add(outcome.generated_count)) as u64;
        let usage = reservation.commit_actual(total_u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed llamacpp non-stream quota usage"
        );
    }

    let (_reasoning_opt, cleaned_text) =
        crate::api::chat_non_stream::extract_thinking_tags(&outcome.final_text);
    outcome.final_text = cleaned_text;

    let response = build_completion_response(model_name, params_for_response, outcome);
    Ok(Json(response).into_response())
}

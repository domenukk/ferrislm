//! SSE streaming generation handler for llama.cpp completion endpoint.

#![forbid(unsafe_code)]

use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use axum::response::{
    IntoResponse, Response,
    sse::{Event, KeepAlive, Sse},
};

use crate::{
    api::llamacpp::{
        completion::LlamaCppGenParams,
        dto::{LlamaCppCompletionChunk, LlamaCppTimings},
    },
    config::{DEFAULT_SSE_KEEPALIVE_SECS, DEFAULT_STREAM_CHANNEL_CAPACITY},
    detokenize::ContentStreamDecoder,
    names,
    sse::CancelOnDrop,
    state::{AppState, RequestGuard},
};

struct StreamLoopTracker<'a> {
    stopped_word: &'a mut bool,
    stopping_word: &'a mut String,
    first_token_ms: &'a mut Option<f64>,
    gen_start: Instant,
}

fn build_llamacpp_stream_timings(
    state: &AppState,
    params: &LlamaCppGenParams,
    prompt_ms: f64,
    predicted_n: usize,
    predicted_ms: f64,
) -> LlamaCppTimings {
    let cache_n = match params
        .cached_prefix_tokens
        .or_else(|| {
            state
                .backend
                .last_cached_prefix_tokens(params.session_id.as_deref())
        })
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    }
    .min(params.prompt_tokens_len);
    let prompt_n = params.prompt_tokens_len.saturating_sub(cache_n);
    let draft_n = usize::try_from(state.spec_draft_tokens_total()).unwrap_or_else(|err| {
        tracing::debug!(error = %err, "draft_n usize conversion overflow");
        0
    });
    let draft_n_accepted =
        usize::try_from(state.spec_accepted_tokens_total()).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "draft_n_accepted usize conversion overflow");
            0
        });
    LlamaCppTimings::from_counts(
        cache_n,
        prompt_n,
        prompt_ms.max(0.0),
        predicted_n,
        predicted_ms.max(0.0),
        draft_n,
        draft_n_accepted,
    )
}

fn send_token_chunk(
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    valid_str: String,
    timings: Option<LlamaCppTimings>,
) -> bool {
    let chunk = LlamaCppCompletionChunk {
        content: valid_str,
        id_slot: 0,
        stop: false,
        model: None,
        tokens_predicted: None,
        tokens_evaluated: None,
        truncated: None,
        stopped_eos: None,
        stopped_limit: None,
        stopped_word: None,
        stopping_word: None,
        timings,
    };
    match serde_json::to_string(&chunk) {
        Ok(json) => match tx.blocking_send(Ok(Event::default().data(json))) {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("Client disconnected during llama.cpp stream: {e}");
                false
            }
        },
        Err(e) => {
            tracing::error!("Failed to serialize llama.cpp chunk: {e}");
            false
        }
    }
}

fn execute_llamacpp_stream_loop(
    state: &AppState,
    params: &LlamaCppGenParams,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    decoder: &mut ContentStreamDecoder,
    tracker: &mut StreamLoopTracker<'_>,
    cancel_token: &AtomicBool,
) -> usize {
    let mut count = 0usize;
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
                                if state.is_shutting_down()
                                    || cancel_token.load(Ordering::Relaxed)
                                    || token_id == u32::MAX
                                {
                                    return Ok(false);
                                }
                                let elapsed_ms = tracker.gen_start.elapsed().as_secs_f64()
                                    * names::MILLIS_PER_SEC_F64;
                                if tracker.first_token_ms.is_none() {
                                    *tracker.first_token_ms = Some(elapsed_ms);
                                }
                                count = count.saturating_add(1);
                                let (prefill_ms, predicted_ms) =
                                    crate::api::completions::split_measured_completion_timings(
                                        elapsed_ms,
                                        *tracker.first_token_ms,
                                    );
                                let prompt_ms = params.prompt_eval_ms.max(0.0) + prefill_ms;
                                for valid_str in decoder.feed_token(token_str) {
                                    let prev_len = accumulated.len();
                                    accumulated.push_str(&valid_str);
                                    if !params.stop.is_empty()
                                        && let Some((match_pos, matched)) =
                                            crate::api::completions::find_trailing_stop_sequence(
                                                &accumulated,
                                                prev_len,
                                                &params.stop,
                                            )
                                    {
                                        if match_pos > prev_len
                                            && let Some(prefix) =
                                                accumulated.get(prev_len..match_pos)
                                            && !prefix.is_empty()
                                        {
                                            let chunk_timings =
                                                params.timings_per_token.then(|| {
                                                    build_llamacpp_stream_timings(
                                                        state,
                                                        params,
                                                        prompt_ms,
                                                        count,
                                                        predicted_ms,
                                                    )
                                                });
                                            if !send_token_chunk(
                                                tx,
                                                prefix.to_owned(),
                                                chunk_timings,
                                            ) {
                                                cancel_token.store(true, Ordering::Release);
                                            }
                                        }
                                        accumulated.truncate(match_pos);
                                        *tracker.stopped_word = true;
                                        tracker.stopping_word.clear();
                                        tracker.stopping_word.push_str(matched);
                                        return Ok(false);
                                    }

                                    let chunk_timings = params.timings_per_token.then(|| {
                                        build_llamacpp_stream_timings(
                                            state,
                                            params,
                                            prompt_ms,
                                            count,
                                            predicted_ms,
                                        )
                                    });
                                    if !send_token_chunk(tx, valid_str, chunk_timings) {
                                        cancel_token.store(true, Ordering::Release);
                                        return Ok(false);
                                    }
                                }

                                Ok(!(count >= params.max_tokens
                                    || cancel_token.load(Ordering::Relaxed)))
                            },
                        )
                    })
                },
            )
        })
    });

    if let Err(e) = gen_res {
        tracing::warn!("Streaming generation interrupted or failed: {e}");
    }
    count
}

fn send_flushed_chunk(
    state: &AppState,
    params: &LlamaCppGenParams,
    tracker: &StreamLoopTracker<'_>,
    generated_count: usize,
    decoder: &mut ContentStreamDecoder,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
) {
    let total_gen_ms = tracker.gen_start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;
    let (prefill_ms, raw_predicted_ms) = crate::api::completions::split_measured_completion_timings(
        total_gen_ms,
        *tracker.first_token_ms,
    );
    let prompt_ms = params.prompt_eval_ms.max(0.0) + prefill_ms;
    let predicted_ms = if generated_count > 0 {
        raw_predicted_ms
    } else {
        0.0
    };
    if !*tracker.stopped_word {
        for flushed in decoder.flush() {
            let timings = params.timings_per_token.then(|| {
                build_llamacpp_stream_timings(
                    state,
                    params,
                    prompt_ms,
                    generated_count,
                    predicted_ms,
                )
            });
            let chunk = LlamaCppCompletionChunk {
                content: flushed,
                id_slot: 0,
                stop: false,
                model: None,
                tokens_predicted: None,
                tokens_evaluated: None,
                truncated: None,
                stopped_eos: None,
                stopped_limit: None,
                stopped_word: None,
                stopping_word: None,
                timings,
            };
            match serde_json::to_string(&chunk) {
                Ok(json) => {
                    if let Err(e) = tx.blocking_send(Ok(Event::default().data(json))) {
                        tracing::warn!("Client disconnected during flush send: {e}");
                    }
                }
                Err(e) => {
                    tracing::error!("Failed to serialize flushed llama.cpp chunk: {e}");
                }
            }
        }
    }
}

fn send_final_llamacpp_chunk(
    state: &AppState,
    params: &LlamaCppGenParams,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    tracker: &StreamLoopTracker<'_>,
    generated_count: usize,
) {
    let total_gen_ms = tracker.gen_start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;
    let (prefill_ms, raw_predicted_ms) = crate::api::completions::split_measured_completion_timings(
        total_gen_ms,
        *tracker.first_token_ms,
    );
    let prompt_ms = params.prompt_eval_ms.max(0.0) + prefill_ms;
    let predicted_ms = if generated_count > 0 {
        raw_predicted_ms
    } else {
        0.0
    };
    let final_timings =
        build_llamacpp_stream_timings(state, params, prompt_ms, generated_count, predicted_ms);
    if final_timings.cache_n > 0 {
        state.track_prefix_reuse(final_timings.cache_n);
    }
    state.record_turn_timings(&final_timings, 0.0);

    let stopped_word = *tracker.stopped_word;
    let stopped_limit = !stopped_word && generated_count >= params.max_tokens;
    let stopped_eos = !stopped_word && !stopped_limit;

    let final_chunk = LlamaCppCompletionChunk {
        content: String::new(),
        id_slot: 0,
        stop: true,
        model: Some(state.backend.model_name().to_owned()),
        tokens_predicted: Some(generated_count),
        tokens_evaluated: Some(params.prompt_tokens_len),
        truncated: Some(false),
        stopped_eos: Some(stopped_eos),
        stopped_limit: Some(stopped_limit),
        stopped_word: Some(stopped_word),
        stopping_word: Some(tracker.stopping_word.clone()),
        timings: Some(final_timings),
    };

    match serde_json::to_string(&final_chunk) {
        Ok(json) => {
            if let Err(e) = tx.blocking_send(Ok(Event::default().data(json))) {
                tracing::warn!("Client disconnected before terminal completion chunk: {e}");
            }
        }
        Err(e) => {
            tracing::error!("Failed to serialize terminal llama.cpp completion chunk: {e}");
        }
    }
}

pub(super) fn stream_llamacpp_completion(
    state: Arc<AppState>,
    params: LlamaCppGenParams,
    mut budget_reservation: Option<crate::quota::TokenBudgetReservation>,
) -> Response {
    let (tx, rx) =
        tokio::sync::mpsc::channel::<Result<Event, Infallible>>(DEFAULT_STREAM_CHANNEL_CAPACITY);
    let cancel_token = Arc::new(AtomicBool::new(false));
    let cancel_guard = CancelOnDrop(Arc::clone(&cancel_token));

    let cancel_worker = Arc::clone(&cancel_token);
    tokio::task::spawn_blocking(move || {
        let guard = RequestGuard::new(Arc::clone(&state), cancel_worker);
        let infer_lock = state.acquire_inference_lock();
        state.track_prompt_tokens(params.prompt_tokens_len);
        let mut decoder = ContentStreamDecoder::new();
        let gen_start = Instant::now();
        let mut stopped_word = false;
        let mut stopping_word = String::new();
        let mut first_token_ms = None;

        let mut tracker = StreamLoopTracker {
            stopped_word: &mut stopped_word,
            stopping_word: &mut stopping_word,
            first_token_ms: &mut first_token_ms,
            gen_start,
        };

        let generated_count = execute_llamacpp_stream_loop(
            &state,
            &params,
            &tx,
            &mut decoder,
            &mut tracker,
            guard.cancel_token(),
        );
        send_flushed_chunk(
            &state,
            &params,
            &tracker,
            generated_count,
            &mut decoder,
            &tx,
        );
        send_final_llamacpp_chunk(&state, &params, &tx, &tracker, generated_count);
        state.track_completion_tokens(generated_count);
        if let Some(ref mut reservation) = budget_reservation {
            let total_u64 = (params.prompt_tokens_len.saturating_add(generated_count)) as u64;
            let usage = reservation.commit_actual(total_u64);
            tracing::trace!(
                requests_last_minute = usage.requests_last_minute,
                "committed llamacpp stream quota usage"
            );
        }
        drop(infer_lock);
        drop(guard);
    });

    let stream = futures::stream::unfold((rx, cancel_guard), |(mut rx, guard)| async move {
        let item = rx.recv().await?;
        Some((item, (rx, guard)))
    });

    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(DEFAULT_SSE_KEEPALIVE_SECS))
                .text(names::SSE_KEEPALIVE_COMMENT),
        )
        .into_response()
}

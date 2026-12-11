//! Ollama text generation streaming (NDJSON) implementation.

#![forbid(unsafe_code)]

use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Instant, SystemTime},
};

use axum::{
    http::{HeaderValue, header},
    response::{IntoResponse, Response},
};
use flm_agent::{StreamEvent, StreamingToolParser};

use crate::{
    api::{
        chat_non_stream::infer_thinking_from_prompt,
        ollama::{
            dto::OllamaGenerateResponse,
            iso8601::format_iso8601,
            params::{OllamaGenParams, duration_as_nanos_u64},
        },
    },
    config::DEFAULT_STREAM_CHANNEL_CAPACITY,
    detokenize::ContentStreamDecoder,
    names,
    sse::CancelOnDrop,
    state::{AppState, RequestGuard},
};

fn send_generate_stream_chunk(
    tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, Infallible>>,
    model: &str,
    now_str: &str,
    valid_str: String,
    thinking: Option<String>,
) -> Result<bool, String> {
    let chunk = OllamaGenerateResponse {
        model: model.to_owned(),
        created_at: now_str.to_owned(),
        response: valid_str,
        thinking,
        done_reason: None,
        done: false,
        total_duration: None,
        load_duration: None,
        prompt_eval_count: None,
        prompt_eval_duration: None,
        eval_count: None,
        eval_duration: None,
    };
    match serde_json::to_string(&chunk) {
        Ok(mut json) => {
            json.push('\n');
            if let Err(e) = tx.blocking_send(Ok(axum::body::Bytes::from(json))) {
                tracing::warn!("Client disconnected during Ollama generate streaming: {e}");
                Ok(false)
            } else {
                Ok(true)
            }
        }
        Err(e) => {
            tracing::error!("Failed to serialize Ollama generate chunk: {e}");
            Err(format!("Chunk serialization error: {e}"))
        }
    }
}

fn dispatch_generate_events(
    events: Vec<StreamEvent>,
    tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, Infallible>>,
    model: &str,
    now_str: &str,
    think_enabled: bool,
) -> Result<bool, String> {
    for event in events {
        match event {
            StreamEvent::Content(c) => {
                if c.is_empty() {
                    continue;
                }
                if !send_generate_stream_chunk(tx, model, now_str, c, None)? {
                    return Ok(false);
                }
            }
            StreamEvent::Reasoning(r) => {
                if r.is_empty() || !think_enabled {
                    continue;
                }
                if !send_generate_stream_chunk(tx, model, now_str, String::new(), Some(r))? {
                    return Ok(false);
                }
            }
            StreamEvent::ToolCall(_) => {}
        }
    }
    Ok(true)
}

fn execute_generate_stream_loop(
    state: &AppState,
    params: &OllamaGenParams,
    tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, Infallible>>,
    decoder: &mut ContentStreamDecoder,
    now_str: &str,
    cancel_token: &AtomicBool,
) -> usize {
    let initial_thinking = infer_thinking_from_prompt(&params.prompt)
        == flm_tokenizer::chat_template::ThinkingOption::On;
    let mut parser = StreamingToolParser::new()
        .with_initial_thinking(initial_thinking)
        .with_dialect(params.parser_dialect);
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
                            count = count.saturating_add(1);
                            accumulated.push_str(token_str);

                            for stop_seq in &params.stop {
                                let seq = stop_seq.as_str();
                                if !seq.is_empty() && accumulated.contains(seq) {
                                    return Ok(false);
                                }
                            }

                            for valid_str in decoder.feed_token(token_str) {
                                let events = parser.push(&valid_str);
                                if !dispatch_generate_events(
                                    events,
                                    tx,
                                    &params.chosen_model,
                                    now_str,
                                    params.think,
                                )? {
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
    });

    if let Err(e) = gen_res {
        tracing::warn!("Streaming text generation interrupted or failed: {e}");
    }

    for flushed in decoder.flush() {
        let events = parser.push(&flushed);
        if let Err(e) =
            dispatch_generate_events(events, tx, &params.chosen_model, now_str, params.think)
        {
            tracing::warn!("Failed to dispatch flushed generate stream events: {e}");
        }
    }
    let final_events = parser.finish();
    if let Err(e) = dispatch_generate_events(
        final_events,
        tx,
        &params.chosen_model,
        now_str,
        params.think,
    ) {
        tracing::warn!("Failed to dispatch finished generate stream events: {e}");
    }

    count
}

fn send_final_ollama_generate_chunk(
    tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, Infallible>>,
    params: &OllamaGenParams,
    now_str: &str,
    generated_count: usize,
    load_duration_nanos: u64,
    eval_duration_nanos: u64,
    total_duration_nanos: u64,
) {
    let done_reason = if generated_count >= params.max_tokens {
        names::FINISH_REASON_LENGTH
    } else {
        names::FINISH_REASON_STOP
    };

    let final_chunk = OllamaGenerateResponse {
        model: params.chosen_model.clone(),
        created_at: now_str.to_owned(),
        response: String::new(),
        thinking: None,
        done_reason: Some(done_reason.to_owned()),
        done: true,
        total_duration: Some(total_duration_nanos),
        load_duration: Some(load_duration_nanos),
        prompt_eval_count: Some(params.prompt_tokens),
        prompt_eval_duration: Some(params.prompt_eval_duration),
        eval_count: Some(generated_count),
        eval_duration: Some(eval_duration_nanos),
    };

    match serde_json::to_string(&final_chunk) {
        Ok(mut json) => {
            json.push('\n');
            if let Err(e) = tx.blocking_send(Ok(axum::body::Bytes::from(json))) {
                tracing::warn!("Client disconnected before final Ollama chunk: {e}");
            }
        }
        Err(e) => {
            tracing::error!("Failed to serialize final Ollama generate chunk: {e}");
        }
    }
}

pub(super) fn stream_ollama_generate(
    state: Arc<AppState>,
    params: OllamaGenParams,
    start_instant: Instant,
    mut budget_reservation: Option<crate::quota::TokenBudgetReservation>,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, Infallible>>(
        DEFAULT_STREAM_CHANNEL_CAPACITY,
    );
    let cancel_token = Arc::new(AtomicBool::new(false));
    let cancel_guard = CancelOnDrop(Arc::clone(&cancel_token));

    let cancel_worker = Arc::clone(&cancel_token);
    tokio::task::spawn_blocking(move || {
        let guard = RequestGuard::new(Arc::clone(&state), cancel_worker);
        let lock_start = Instant::now();
        let infer_lock = state.acquire_inference_lock();
        state.track_prompt_tokens(params.prompt_tokens);
        let load_duration_nanos = duration_as_nanos_u64(lock_start.elapsed());
        let mut decoder = ContentStreamDecoder::new();
        let now_str = format_iso8601(SystemTime::now());
        let gen_start = Instant::now();

        let generated_count = execute_generate_stream_loop(
            &state,
            &params,
            &tx,
            &mut decoder,
            &now_str,
            guard.cancel_token(),
        );

        let eval_duration_nanos = duration_as_nanos_u64(gen_start.elapsed());
        let total_duration_nanos = duration_as_nanos_u64(start_instant.elapsed());

        crate::api::ollama::lifecycle::apply_ollama_keep_alive_for_state(
            &state,
            params.keep_alive.as_ref(),
        );

        send_final_ollama_generate_chunk(
            &tx,
            &params,
            &now_str,
            generated_count,
            load_duration_nanos,
            eval_duration_nanos,
            total_duration_nanos,
        );
        state.track_completion_tokens(generated_count);
        if let Some(ref mut reservation) = budget_reservation {
            let total_u64 = (params.prompt_tokens.saturating_add(generated_count)) as u64;
            let usage = reservation.commit_actual(total_u64);
            tracing::trace!(
                requests_last_minute = usage.requests_last_minute,
                "committed ollama stream generate quota usage"
            );
        }
        drop(infer_lock);
        drop(guard);
    });

    let stream = futures::stream::unfold((rx, cancel_guard), |(mut rx, guard)| async move {
        let item = rx.recv().await?;
        Some((item, (rx, guard)))
    });

    let mut response = axum::body::Body::from_stream(stream).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(names::MIME_APPLICATION_X_NDJSON),
    );
    response
}

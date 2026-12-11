//! Ollama chat streaming (NDJSON) implementation.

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
use flm_agent::{StreamEvent, StreamingToolParser, ToolCallId};

use crate::{
    api::{
        chat_non_stream::infer_thinking_from_prompt,
        ollama::{
            dto::{OllamaChatMessage, OllamaChatResponse, OllamaToolCall, OllamaToolCallFunction},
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

fn send_chat_stream_message_chunk(
    tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, Infallible>>,
    model: &str,
    now_str: &str,
    message: OllamaChatMessage,
) -> Result<bool, String> {
    let chunk = OllamaChatResponse {
        model: model.to_owned(),
        created_at: now_str.to_owned(),
        message,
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
                tracing::warn!("Client disconnected during Ollama chat streaming: {e}");
                Ok(false)
            } else {
                Ok(true)
            }
        }
        Err(e) => {
            tracing::error!("Failed to serialize Ollama chat chunk: {e}");
            Err(format!("Chunk serialization error: {e}"))
        }
    }
}

const TOOL_CALL_TYPE_FUNCTION: &str = "function";
const OLLAMA_NDJSON_HEARTBEAT: &[u8] = b"\n";
const DEFAULT_OLLAMA_KEEPALIVE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(15);
const MIN_OLLAMA_KEEPALIVE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

fn resolve_ollama_keepalive_interval(write_timeout: std::time::Duration) -> std::time::Duration {
    if write_timeout.is_zero() {
        return DEFAULT_OLLAMA_KEEPALIVE_INTERVAL;
    }
    let half_ms = match u64::try_from(write_timeout.as_millis().div_euclid(2)) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::debug!(error = %err, "write_timeout millis overflowed u64");
            15_000
        }
    };
    std::time::Duration::from_millis(half_ms)
        .min(DEFAULT_OLLAMA_KEEPALIVE_INTERVAL)
        .max(MIN_OLLAMA_KEEPALIVE_INTERVAL)
}

fn resolve_completed_tool_arguments(tc: &flm_agent::ToolCallDelta) -> serde_json::Value {
    if let Some(ref parsed) = tc.parsed_arguments {
        return parsed.clone();
    }
    let args_raw = if tc.arguments_buffer.is_empty() {
        &tc.arguments_delta
    } else {
        &tc.arguments_buffer
    };
    match serde_json::from_str::<serde_json::Value>(args_raw) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(
                error = %err,
                tool_id = %tc.id,
                "Falling back to empty JSON object for unparseable Ollama tool arguments"
            );
            serde_json::Value::Object(serde_json::Map::new())
        }
    }
}

fn dispatch_stream_events(
    events: Vec<StreamEvent>,
    tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, Infallible>>,
    model: &str,
    now_str: &str,
    tool_index: &mut usize,
    tool_names_by_id: &mut std::collections::HashMap<ToolCallId, String>,
) -> Result<bool, String> {
    for event in events {
        let message = match event {
            StreamEvent::Content(content) => {
                if content.is_empty() {
                    continue;
                }
                OllamaChatMessage {
                    role: names::ROLE_ASSISTANT.to_owned(),
                    content,
                    thinking: None,
                    images: None,
                    tool_calls: None,
                }
            }
            StreamEvent::Reasoning(thinking) => {
                if thinking.is_empty() {
                    continue;
                }
                OllamaChatMessage {
                    role: names::ROLE_ASSISTANT.to_owned(),
                    content: String::new(),
                    thinking: Some(thinking),
                    images: None,
                    tool_calls: None,
                }
            }
            StreamEvent::ToolCall(tc) => {
                if let Some(ref name) = tc.name
                    && !name.is_empty()
                {
                    tool_names_by_id.insert(tc.id.clone(), name.clone());
                }
                if !tc.is_complete {
                    continue;
                }
                let args_val = resolve_completed_tool_arguments(&tc);
                let idx = *tool_index;
                *tool_index = tool_index.saturating_add(1);
                let resolved_name = tc
                    .name
                    .as_deref()
                    .or_else(|| tool_names_by_id.get(&tc.id).map(String::as_str))
                    .unwrap_or("")
                    .to_owned();
                OllamaChatMessage {
                    role: names::ROLE_ASSISTANT.to_owned(),
                    content: String::new(),
                    thinking: None,
                    images: None,
                    tool_calls: Some(vec![OllamaToolCall {
                        id: Some(tc.id.to_string()),
                        call_type: Some(TOOL_CALL_TYPE_FUNCTION.to_owned()),
                        function: OllamaToolCallFunction {
                            index: Some(idx),
                            name: resolved_name,
                            arguments: args_val,
                        },
                    }]),
                }
            }
        };
        if !send_chat_stream_message_chunk(tx, model, now_str, message)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Runs the Ollama chat token streaming loop with prefilled `<think>` detection and
/// [`StreamingToolParser`] reasoning/tool extraction (`L106.A.1`, `L106.C.2`).
pub(super) fn run_ollama_chat_stream_tokens(
    state: &AppState,
    params: &OllamaGenParams,
    tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, Infallible>>,
    _decoder: &mut ContentStreamDecoder,
    now_str: &str,
    cancel_token: &AtomicBool,
) -> usize {
    let mut utf8_decoder = crate::detokenize::Utf8ByteDecoder::new();
    let initial_thinking = infer_thinking_from_prompt(&params.prompt)
        == flm_tokenizer::chat_template::ThinkingOption::On;
    let mut parser = StreamingToolParser::new()
        .with_initial_thinking(initial_thinking)
        .with_dialect(params.parser_dialect)
        .with_tools(params.tools.clone());
    let mut tool_index = 0usize;
    let mut tool_names_by_id = std::collections::HashMap::new();
    let mut count = 0usize;
    let mut stop_filter = crate::api::stop_holdback::StopHoldbackFilter::new(params.stop.clone());
    let active_backend = params
        .resolved_backend
        .as_deref()
        .unwrap_or_else(|| state.backend.as_ref());
    let thinking_dfa = if crate::api::reasoning_budget::model_has_thinking_channel(active_backend) {
        Some(
            crate::api::reasoning_budget::build_thinking_dfa_for_generation(
                params.reasoning_budget,
                active_backend,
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
                    let mut on_token = |token_str: &str, token_id: u32| {
                        if state.is_shutting_down()
                            || cancel_token.load(Ordering::Acquire)
                            || tx.is_closed()
                            || token_id == u32::MAX
                        {
                            cancel_token.store(true, Ordering::Release);
                            return Ok(false);
                        }
                        count = count.saturating_add(1);
                        let mut stop_now = false;
                        if let Some(valid_str) = utf8_decoder.feed_token(token_str) {
                            let emit_piece = match stop_filter.push(&valid_str) {
                                crate::api::stop_holdback::StopPushOutcome::Continue { emit } => {
                                    emit
                                }
                                crate::api::stop_holdback::StopPushOutcome::Stopped {
                                    prefix,
                                    ..
                                } => {
                                    stop_now = true;
                                    prefix
                                }
                            };
                            if !emit_piece.is_empty() {
                                let events = parser.push(&emit_piece);
                                if !dispatch_stream_events(
                                    events,
                                    tx,
                                    &params.chosen_model,
                                    now_str,
                                    &mut tool_index,
                                    &mut tool_names_by_id,
                                )? {
                                    cancel_token.store(true, Ordering::Release);
                                    return Ok(false);
                                }
                            }
                        }

                        Ok(!(stop_now
                            || count >= params.max_tokens
                            || cancel_token.load(Ordering::Relaxed)))
                    };
                    if let Some(ref prompt_plan) = params.prompt_plan {
                        active_backend.generate_stream_with_plan(
                            &params.prompt,
                            &crate::backend::StreamGenerationOptions {
                                prompt_plan,
                                config: Some(&params.cfg),
                                max_tokens: Some(params.max_tokens),
                                seed: params.seed,
                                greedy: params.greedy,
                                tools: &[],
                                tool_choice: None,
                                session_id: None,
                            },
                            &mut on_token,
                        )
                    } else {
                        active_backend.generate_stream(
                            &params.prompt,
                            Some(&params.cfg),
                            Some(params.max_tokens),
                            params.seed,
                            params.greedy,
                            &mut on_token,
                        )
                    }
                })
            },
        )
    });

    if let Err(e) = gen_res {
        tracing::warn!("Streaming chat generation interrupted or failed: {e}");
    }

    if !stop_filter.is_stopped() && !cancel_token.load(Ordering::Acquire) {
        if let Some(flushed) = utf8_decoder.flush() {
            let chunk = match stop_filter.push(&flushed) {
                crate::api::stop_holdback::StopPushOutcome::Continue { emit } => emit,
                crate::api::stop_holdback::StopPushOutcome::Stopped { prefix, .. } => prefix,
            };
            if !chunk.is_empty() {
                let events = parser.push(&chunk);
                if let Err(e) = dispatch_stream_events(
                    events,
                    tx,
                    &params.chosen_model,
                    now_str,
                    &mut tool_index,
                    &mut tool_names_by_id,
                ) {
                    tracing::warn!("Failed to dispatch flushed chat stream events: {e}");
                }
            }
        }
        let tail = match stop_filter.finish() {
            crate::api::stop_holdback::StopPushOutcome::Continue { emit } => emit,
            crate::api::stop_holdback::StopPushOutcome::Stopped { prefix, .. } => prefix,
        };
        if !tail.is_empty() {
            let events = parser.push(&tail);
            if let Err(e) = dispatch_stream_events(
                events,
                tx,
                &params.chosen_model,
                now_str,
                &mut tool_index,
                &mut tool_names_by_id,
            ) {
                tracing::warn!("Failed to dispatch trailing holdback chat stream events: {e}");
            }
        }
    }
    let final_events = parser.finish();
    if let Err(e) = dispatch_stream_events(
        final_events,
        tx,
        &params.chosen_model,
        now_str,
        &mut tool_index,
        &mut tool_names_by_id,
    ) {
        tracing::warn!("Failed to dispatch finished chat stream events: {e}");
    }

    count
}

fn send_final_ollama_chat_chunk(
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

    let final_chunk = OllamaChatResponse {
        model: params.chosen_model.clone(),
        created_at: now_str.to_owned(),
        message: OllamaChatMessage {
            role: names::ROLE_ASSISTANT.to_owned(),
            content: String::new(),
            thinking: None,
            images: None,
            tool_calls: None,
        },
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
            tracing::error!("Failed to serialize final Ollama chat chunk: {e}");
        }
    }
}

pub(super) fn stream_ollama_chat(
    state: Arc<AppState>,
    params: OllamaGenParams,
    start_instant: Instant,
    mut budget_reservation: Option<crate::quota::TokenBudgetReservation>,
) -> Response {
    let keepalive_interval = resolve_ollama_keepalive_interval(state.config.write_timeout);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, Infallible>>(
        DEFAULT_STREAM_CHANNEL_CAPACITY,
    );
    let cancel_token = Arc::new(AtomicBool::new(false));
    let cancel_guard = CancelOnDrop(Arc::clone(&cancel_token));

    let cancel_worker = Arc::clone(&cancel_token);
    tokio::task::spawn_blocking(move || {
        let prefill_cancel_guard =
            flm_runtime::ActivePrefillCancelGuard::enter(Arc::clone(&cancel_worker));
        let guard = RequestGuard::new(Arc::clone(&state), cancel_worker);
        let lock_start = Instant::now();
        let infer_lock = state.acquire_inference_lock();
        state.track_prompt_tokens(params.prompt_tokens);
        let load_duration_nanos = duration_as_nanos_u64(lock_start.elapsed());
        let mut decoder = ContentStreamDecoder::new();
        let now_str = format_iso8601(SystemTime::now());
        let gen_start = Instant::now();

        let generated_count = run_ollama_chat_stream_tokens(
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

        if !guard.cancel_token().load(Ordering::Acquire) && !tx.is_closed() {
            send_final_ollama_chat_chunk(
                &tx,
                &params,
                &now_str,
                generated_count,
                load_duration_nanos,
                eval_duration_nanos,
                total_duration_nanos,
            );
        }
        state.track_completion_tokens(generated_count);
        if let Some(ref mut reservation) = budget_reservation {
            let total_u64 = (params.prompt_tokens.saturating_add(generated_count)) as u64;
            let usage = reservation.commit_actual(total_u64);
            tracing::trace!(
                total_tokens = usage.total_tokens_used,
                "committed Ollama stream token budget"
            );
        }
        drop(infer_lock);
        drop(prefill_cancel_guard);
        drop(guard);
    });

    let stream = futures::stream::unfold(
        (rx, cancel_guard, keepalive_interval),
        |(mut rx, guard, interval)| async move {
            tokio::select! {
                biased;
                maybe_item = rx.recv() => maybe_item.map(|item| (item, (rx, guard, interval))),
                () = tokio::time::sleep(interval) => Some((
                    Ok(axum::body::Bytes::from_static(OLLAMA_NDJSON_HEARTBEAT)),
                    (rx, guard, interval),
                )),
            }
        },
    );

    let mut response = axum::body::Body::from_stream(stream).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(names::MIME_APPLICATION_X_NDJSON),
    );
    response
}

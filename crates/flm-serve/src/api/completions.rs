//! Legacy text completions endpoint (`POST /v1/completions`).
//!
//! Enforces TODO L14.7: legacy completions without chat templating,
//! supporting prompt as string or list of strings, temperature, `max_tokens`,
//! stop sequences, streaming SSE, and non-streaming JSON.
//! Enforces TODO L14.10: clean refusals for `n > 1`, `best_of`, and `logit_bias`.

#![forbid(unsafe_code)]

use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::{
    Json,
    extract::State,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};

pub use crate::api::completion_dto::{
    CompletionChoice, CompletionChunk, CompletionChunkChoice, CompletionRequest,
    CompletionResponse, PreparedCompletion, PromptInput, StopInput,
};
use crate::{
    api::dto::UsageInfo,
    config::{DEFAULT_SSE_KEEPALIVE_SECS, DEFAULT_STREAM_CHANNEL_CAPACITY},
    detokenize::{ContentStreamDecoder, Utf8ByteDecoder},
    error::ApiError,
    names,
    sse::CancelOnDrop,
    state::{AppState, RequestGuard},
};

fn extract_session_header(headers: &http::HeaderMap) -> Result<Option<String>, ApiError> {
    crate::api::chat::extract_validated_session_id_header(headers)
}

fn extract_stop_sequences(stop: Option<&StopInput>) -> Vec<String> {
    match stop {
        None => Vec::new(),
        Some(StopInput::Single(s)) => {
            if s.is_empty() {
                Vec::new()
            } else {
                vec![s.clone()]
            }
        }
        Some(StopInput::Multiple(items)) => {
            items.iter().filter(|s| !s.is_empty()).cloned().collect()
        }
    }
}

/// Split measured total generation duration into `(prompt_ms, predicted_ms)` without synthetic
/// multipliers or floor constants (`L176.C.1`).
///
/// When `first_token_ms` was observed (`Some(ttft_ms)`), `prompt_ms = ttft_ms.clamp(0.0, total)`
/// and `predicted_ms = (total - prompt_ms).max(0.0)` so `prompt_ms + predicted_ms == total`.
/// When `first_token_ms` is `None` (e.g., 0-token generation where only prefill ran),
/// `prompt_ms = total` and `predicted_ms = 0.0`.
#[must_use]
pub fn split_measured_completion_timings(total_ms: f64, first_token_ms: Option<f64>) -> (f64, f64) {
    let clean_total = if total_ms.is_finite() {
        total_ms.max(0.0)
    } else {
        0.0
    };
    match first_token_ms {
        Some(ttft_ms) if ttft_ms.is_finite() => {
            let prompt_ms = ttft_ms.clamp(0.0, clean_total);
            let predicted_ms = (clean_total - prompt_ms).max(0.0);
            (prompt_ms, predicted_ms)
        }
        _ => (clean_total, 0.0),
    }
}

/// Scan only the newly affected trailing window of `accumulated` (which had byte length
/// `prev_len` prior to appending the latest UTF-8 delta) for any non-empty stop sequence in
/// `stops` (`L176.C.1`).
///
/// Checks at most `delta_len + stop_len + 3` bytes per stop sequence ($O(1)$ per token step).
#[must_use]
pub fn find_trailing_stop_sequence<'a>(
    accumulated: &str,
    prev_len: usize,
    stops: &'a [String],
) -> Option<(usize, &'a str)> {
    let clamped_prev = prev_len.min(accumulated.len());
    for stop in stops {
        let seq = stop.as_str();
        if seq.is_empty() {
            continue;
        }
        let overlap = seq.len().saturating_sub(1);
        let mut window_start = clamped_prev.saturating_sub(overlap);
        while window_start > 0 && !accumulated.is_char_boundary(window_start) {
            window_start -= 1;
        }
        if let Some(window) = accumulated.get(window_start..)
            && let Some(rel_pos) = window.find(seq)
        {
            return Some((window_start + rel_pos, seq));
        }
    }
    None
}

/// Handler for `POST /v1/completions` and `/completions`.
///
/// # Errors
/// Returns [`ApiError`] if request parameters are unsupported, validation fails, or model is absent.
pub async fn completions_handler(
    State(state): State<Arc<AppState>>,
    client_ext: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: http::HeaderMap,
    Json(request): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    if state.is_shutting_down() {
        return Err(ApiError::internal(
            names::STATUS_INTERNAL_SERVER_ERROR_TEXT,
            names::ERROR_TYPE_SERVER,
        ));
    }

    let session_id = extract_session_header(&headers)?;
    let is_stream = matches!(request.stream, Some(true));
    let prompt_for_hash = match &request.prompt {
        PromptInput::Single(s) => s.as_str(),
        PromptInput::Multiple(items) => items.first().map_or("", String::as_str),
    };
    let est_prompt_tokens = match &request.prompt {
        PromptInput::Single(s) => s.len().div_euclid(4).max(1),
        PromptInput::Multiple(items) => items
            .iter()
            .map(|s| s.len().div_euclid(4).max(1))
            .sum::<usize>()
            .max(1),
    };
    let requested_max_tokens = request
        .max_tokens
        .unwrap_or(state.config.default_max_tokens)
        .min(state.config.max_tokens_cap);
    let auth_client = client_ext.as_ref().map(|axum::Extension(c)| c);
    let (clamped_quota_max, mut upfront_reservation) = state.authorize_and_reserve_model_quota(
        auth_client,
        request.model.as_deref(),
        est_prompt_tokens,
        requested_max_tokens,
    )?;

    let prefix_hash =
        crate::api::cluster_router::compute_completion_prefix_hash(&headers, prompt_for_hash);
    if let crate::api::cluster_router::ClusterRouteDecision::ForwardToPeer(peer) =
        crate::api::cluster_router::select_cluster_route_target(
            &state,
            &headers,
            request.model.as_deref(),
            prefix_hash,
        )
        .await?
    {
        let mut forward_req = request.clone();
        forward_req.max_tokens = Some(clamped_quota_max);
        let body_json = serde_json::to_value(&forward_req).map_err(|err| {
            ApiError::internal(
                format!("Failed to serialize completion request for cluster forwarding: {err}"),
                names::ERROR_TYPE_SERVER,
            )
        })?;
        if let Some(forwarded_resp) =
            crate::api::cluster_router::forward_or_failover_cluster_request(
                &state,
                &peer,
                request.model.as_deref(),
                names::PATH_V1_COMPLETIONS,
                &headers,
                &body_json,
                is_stream,
            )
            .await?
        {
            if let Some(ref mut reservation) = upfront_reservation {
                let usage = reservation.commit_actual(est_prompt_tokens as u64);
                tracing::trace!(
                    requests_last_minute = usage.requests_last_minute,
                    "committed cluster-forwarded completion quota usage"
                );
            }
            return Ok(forwarded_resp);
        }
    }

    if let Some(ref mut reservation) = upfront_reservation {
        let usage = reservation.commit_actual(0);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "released upfront completion reservation before exact tokenization"
        );
    }

    let stop_sequences = extract_stop_sequences(request.stop.as_ref());
    crate::api::lora::validate_request_lora_adapters(&state.lora_manager, request.lora.as_deref())?;
    let active_backend = if state.backend.hosted_model_entries().len() > 1 {
        let state_for_switch = Arc::clone(&state);
        let requested_model = request.model.clone();
        tokio::task::spawn_blocking(move || {
            state_for_switch.resolve_backend_for_model(requested_model.as_deref())
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Multi-model switch worker failed: {join_err}"),
                names::ERROR_TYPE_SERVER,
            )
        })??
    } else {
        state.resolve_backend_for_model(request.model.as_deref())?
    };
    let mut prep = PreparedCompletion::prepare(&request, &*active_backend, &state.config)?;
    let (clamped_max, budget_reservation) = state.authorize_and_reserve_model_quota(
        auth_client,
        request.model.as_deref(),
        prep.prompt_tokens,
        prep.max_tokens,
    )?;
    prep.max_tokens = clamped_max;
    prep.gen_cfg.max_new_tokens = Some(clamped_max);
    let tenant_name = auth_client.and_then(|c| {
        state
            .key_ring()
            .map_or(None, |ring| ring.find_by_client(c).map(|k| k.name.clone()))
    });
    let cached_prefix = {
        let state_for_turn = Arc::clone(&state);
        let backend_for_turn = Arc::clone(&active_backend);
        let session_for_turn = session_id.clone();
        let tenant_for_turn = tenant_name;
        let lora_for_turn = prep.lora.clone();
        let prompt_for_turn = prep.prompt.clone();
        let checkpoint_policy = if is_stream {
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
                        backend_for_turn.prepare_session_turn_with_policy(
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
    prep.session_id = session_id;
    prep.cached_prefix_tokens = cached_prefix;

    let mut final_resp = if is_stream {
        stream_completion(
            state,
            active_backend,
            prep,
            stop_sequences,
            budget_reservation,
        )
    } else {
        handle_non_streaming(
            state,
            active_backend,
            prep,
            stop_sequences,
            budget_reservation,
        )
        .await?
    };
    crate::api::cluster_router::stamp_routed_node_header(
        &mut final_resp,
        crate::cluster_pool::LOCAL_CLUSTER_NODE_SLUG,
    );
    Ok(final_resp)
}

struct CompletionStreamTimingCtx<'a> {
    gen_start: std::time::Instant,
    first_token_ms: &'a mut Option<f64>,
    tokens_generated: &'a mut usize,
    stop_sequences: &'a [String],
    cancel_token: &'a AtomicBool,
}

fn build_completion_timings_snapshot(
    state: &AppState,
    prep: &PreparedCompletion,
    prompt_ms: f64,
    predicted_n: usize,
    predicted_ms: f64,
) -> crate::api::llamacpp_dto::LlamaCppTimings {
    let cache_n = match prep
        .cached_prefix_tokens
        .or_else(|| {
            state
                .backend
                .last_cached_prefix_tokens(prep.session_id.as_deref())
        })
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    }
    .min(prep.prompt_tokens);
    let prompt_n = prep.prompt_tokens.saturating_sub(cache_n);
    crate::api::llamacpp_dto::LlamaCppTimings::from_counts(
        cache_n,
        prompt_n,
        prompt_ms,
        predicted_n,
        predicted_ms,
        usize::try_from(state.spec_draft_tokens_total()).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "draft_n usize conversion overflow");
            0
        }),
        usize::try_from(state.spec_accepted_tokens_total()).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "draft_n_accepted usize conversion overflow");
            0
        }),
    )
}

fn emit_stream_text_piece(
    state: &AppState,
    prep: &PreparedCompletion,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    text: String,
    timings: (f64, usize, f64),
) -> bool {
    let (prefill_ms, predicted_n, predicted_ms) = timings;
    let mut chunk = CompletionChunk::new_choice(
        prep.completion_id.clone(),
        prep.model_name.clone(),
        prep.now,
        text,
        None,
    );
    if prep.timings_per_token {
        chunk = chunk.with_timings(build_completion_timings_snapshot(
            state,
            prep,
            prefill_ms,
            predicted_n,
            predicted_ms,
        ));
    }
    let json = match serde_json::to_string(&chunk) {
        Ok(j) => j,
        Err(e) => {
            tracing::warn!("Failed to serialize text completion chunk: {e}");
            return false;
        }
    };
    if let Err(e) = tx.blocking_send(Ok(Event::default().data(json))) {
        tracing::debug!("Subscriber disconnected during text completion stream: {e}");
        return false;
    }
    true
}

fn run_completion_stream_worker(
    state: &AppState,
    backend: &dyn crate::backend::InferenceBackend,
    prep: &PreparedCompletion,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    decoder: &mut ContentStreamDecoder,
    timing_ctx: &mut CompletionStreamTimingCtx<'_>,
) -> bool {
    let mut accumulated = String::new();
    let mut stopped_by_sequence = false;
    let gen_res =
        crate::inference::with_active_schema_constraint(prep.schema_constraint.as_ref(), || {
            crate::inference::with_active_lora_context(
                &state.lora_manager,
                prep.lora.as_deref(),
                || {
                    crate::inference::with_active_sampling_params(&prep.sampling_params, || {
                        backend.generate_stream(
                            &prep.prompt,
                            Some(&prep.gen_cfg),
                            Some(prep.max_tokens),
                            prep.seed,
                            prep.greedy,
                            &mut |token_str, token_id| {
                                if state.is_shutting_down()
                                    || timing_ctx.cancel_token.load(Ordering::Relaxed)
                                    || token_id == u32::MAX
                                {
                                    return Ok(false);
                                }
                                let elapsed_ms = timing_ctx.gen_start.elapsed().as_secs_f64()
                                    * names::MILLIS_PER_SEC_F64;
                                if timing_ctx.first_token_ms.is_none() {
                                    *timing_ctx.first_token_ms = Some(elapsed_ms);
                                }
                                *timing_ctx.tokens_generated =
                                    timing_ctx.tokens_generated.saturating_add(1);
                                let (prefill_ms, predicted_ms) = split_measured_completion_timings(
                                    elapsed_ms,
                                    *timing_ctx.first_token_ms,
                                );
                                for valid_str in decoder.feed_token(token_str) {
                                    if !timing_ctx.stop_sequences.is_empty() {
                                        let prev_len = accumulated.len();
                                        accumulated.push_str(&valid_str);
                                        if let Some((match_pos, _matched)) =
                                            find_trailing_stop_sequence(
                                                &accumulated,
                                                prev_len,
                                                timing_ctx.stop_sequences,
                                            )
                                        {
                                            if match_pos > prev_len
                                                && let Some(prefix) =
                                                    accumulated.get(prev_len..match_pos)
                                                && !prefix.is_empty()
                                                && !emit_stream_text_piece(
                                                    state,
                                                    prep,
                                                    tx,
                                                    prefix.to_owned(),
                                                    (
                                                        prefill_ms,
                                                        *timing_ctx.tokens_generated,
                                                        predicted_ms,
                                                    ),
                                                )
                                            {
                                                timing_ctx
                                                    .cancel_token
                                                    .store(true, Ordering::Release);
                                            }
                                            accumulated.truncate(match_pos);
                                            stopped_by_sequence = true;
                                            return Ok(false);
                                        }
                                    }
                                    if !emit_stream_text_piece(
                                        state,
                                        prep,
                                        tx,
                                        valid_str,
                                        (prefill_ms, *timing_ctx.tokens_generated, predicted_ms),
                                    ) {
                                        timing_ctx.cancel_token.store(true, Ordering::Release);
                                        return Ok(false);
                                    }
                                }
                                Ok(!timing_ctx.cancel_token.load(Ordering::Relaxed))
                            },
                        )
                    })
                },
            )
        });

    if let Err(e) = gen_res {
        tracing::warn!("Streaming generation interrupted or failed: {e}");
    }
    stopped_by_sequence
}

fn send_chunk(tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>, chunk: &CompletionChunk) {
    match serde_json::to_string(chunk) {
        Ok(json) => {
            if let Err(e) = tx.blocking_send(Ok(Event::default().data(json))) {
                tracing::debug!("Client disconnected during completion send: {e}");
            }
        }
        Err(err) => {
            tracing::warn!("Failed to serialize completion chunk: {err}");
        }
    }
}

fn flush_and_finalize_completion(
    state: &AppState,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    decoder: Option<&mut ContentStreamDecoder>,
    prep: &PreparedCompletion,
    timing_ctx: &CompletionStreamTimingCtx<'_>,
    stopped_by_seq: bool,
) {
    let total_ms = timing_ctx.gen_start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;
    let (prompt_ms, predicted_ms) =
        split_measured_completion_timings(total_ms, *timing_ctx.first_token_ms);
    let final_timings = build_completion_timings_snapshot(
        state,
        prep,
        prompt_ms,
        *timing_ctx.tokens_generated,
        predicted_ms,
    );
    if final_timings.cache_n > 0 {
        state.track_prefix_reuse(final_timings.cache_n);
    }
    state.record_turn_timings(&final_timings, 0.0);

    if let Some(dec) = decoder {
        for flushed in dec.flush() {
            let mut chunk = CompletionChunk::new_choice(
                prep.completion_id.clone(),
                prep.model_name.clone(),
                prep.now,
                flushed,
                None,
            );
            if prep.timings_per_token {
                chunk = chunk.with_timings(final_timings.clone());
            }
            send_chunk(tx, &chunk);
        }
    }
    let hit_length_limit =
        !stopped_by_seq && prep.max_tokens > 0 && *timing_ctx.tokens_generated >= prep.max_tokens;
    let finish_reason = if hit_length_limit {
        names::FINISH_REASON_LENGTH
    } else {
        names::FINISH_REASON_STOP
    };
    let terminal = CompletionChunk::new_choice(
        prep.completion_id.clone(),
        prep.model_name.clone(),
        prep.now,
        String::new(),
        Some(finish_reason.to_owned()),
    )
    .with_timings(final_timings);
    send_chunk(tx, &terminal);
    if let Err(e) = tx.blocking_send(Ok(Event::default().data(names::SSE_DONE_PAYLOAD))) {
        tracing::debug!("Client disconnected before SSE DONE send: {e}");
    }
}

fn stream_completion(
    state: Arc<AppState>,
    backend: Arc<dyn crate::backend::InferenceBackend>,
    prep: PreparedCompletion,
    stop_sequences: Vec<String>,
    mut budget_reservation: Option<crate::quota::TokenBudgetReservation>,
) -> Response {
    let (tx, rx) =
        tokio::sync::mpsc::channel::<Result<Event, Infallible>>(DEFAULT_STREAM_CHANNEL_CAPACITY);
    let cancel_token = Arc::new(AtomicBool::new(false));
    let cancel_guard = CancelOnDrop(Arc::clone(&cancel_token));

    let cancel_worker = Arc::clone(&cancel_token);
    tokio::task::spawn_blocking(move || {
        let guard = RequestGuard::new(Arc::clone(&state), cancel_worker);
        let gen_start = std::time::Instant::now();
        let mut first_token_ms = None;
        let mut tokens_generated = 0usize;
        let mut init_chunk = CompletionChunk::new_choice(
            prep.completion_id.clone(),
            prep.model_name.clone(),
            prep.now,
            String::new(),
            None,
        );
        if prep.timings_per_token {
            init_chunk = init_chunk.with_timings(build_completion_timings_snapshot(
                &state, &prep, 0.0, 0, 0.0,
            ));
        }
        send_chunk(&tx, &init_chunk);
        let infer_guard = state.acquire_inference_lock();
        state.track_prompt_tokens(prep.prompt_tokens);
        let mut decoder = ContentStreamDecoder::new();
        let mut timing_ctx = CompletionStreamTimingCtx {
            gen_start,
            first_token_ms: &mut first_token_ms,
            tokens_generated: &mut tokens_generated,
            stop_sequences: &stop_sequences,
            cancel_token: guard.cancel_token(),
        };
        let stopped_by_seq = run_completion_stream_worker(
            &state,
            &*backend,
            &prep,
            &tx,
            &mut decoder,
            &mut timing_ctx,
        );
        let flush_decoder = if stopped_by_seq {
            None
        } else {
            Some(&mut decoder)
        };
        flush_and_finalize_completion(
            &state,
            &tx,
            flush_decoder,
            &prep,
            &timing_ctx,
            stopped_by_seq,
        );
        state.track_completion_tokens(tokens_generated);
        if let Some(ref mut reservation) = budget_reservation {
            let total_u64 = (prep.prompt_tokens.saturating_add(tokens_generated)) as u64;
            let usage = reservation.commit_actual(total_u64);
            tracing::trace!(
                requests_last_minute = usage.requests_last_minute,
                "committed streaming completions quota usage"
            );
        }
        drop(infer_guard);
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

fn execute_non_stream_completion(
    state: &AppState,
    backend: &dyn crate::backend::InferenceBackend,
    prep: &PreparedCompletion,
    stop_sequences: &[String],
) -> Result<(String, usize, f64, f64, bool), ApiError> {
    let infer_guard = state.acquire_inference_lock();
    let gen_start = std::time::Instant::now();
    let mut first_token_ms = None;
    let mut generated = String::new();
    let mut generated_tokens = 0usize;
    let mut stopped_by_sequence = false;
    let mut decoder = Utf8ByteDecoder::new();

    let gen_result =
        crate::inference::with_active_schema_constraint(prep.schema_constraint.as_ref(), || {
            crate::inference::with_active_lora_context(
                &state.lora_manager,
                prep.lora.as_deref(),
                || {
                    crate::inference::with_active_sampling_params(&prep.sampling_params, || {
                        backend.generate_stream(
                            &prep.prompt,
                            Some(&prep.gen_cfg),
                            Some(prep.max_tokens),
                            prep.seed,
                            prep.greedy,
                            &mut |token_str, token_id| {
                                if state.is_shutting_down() || token_id == u32::MAX {
                                    return Ok(false);
                                }
                                if first_token_ms.is_none() {
                                    first_token_ms = Some(
                                        gen_start.elapsed().as_secs_f64()
                                            * names::MILLIS_PER_SEC_F64,
                                    );
                                }
                                generated_tokens += 1;
                                if let Some(valid_str) = decoder.feed_token(token_str) {
                                    let prev_len = generated.len();
                                    generated.push_str(&valid_str);
                                    if !stop_sequences.is_empty()
                                        && let Some((match_pos, _matched)) =
                                            find_trailing_stop_sequence(
                                                &generated,
                                                prev_len,
                                                stop_sequences,
                                            )
                                    {
                                        generated.truncate(match_pos);
                                        stopped_by_sequence = true;
                                        return Ok(false);
                                    }
                                }
                                Ok(true)
                            },
                        )
                    })
                },
            )
        });

    let total_ms = gen_start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;
    let (prompt_ms, predicted_ms) = split_measured_completion_timings(total_ms, first_token_ms);
    drop(infer_guard);

    match gen_result {
        Ok(_) => {
            if !stopped_by_sequence && let Some(flushed) = decoder.flush() {
                let prev_len = generated.len();
                generated.push_str(&flushed);
                if !stop_sequences.is_empty()
                    && let Some((match_pos, _matched)) =
                        find_trailing_stop_sequence(&generated, prev_len, stop_sequences)
                {
                    generated.truncate(match_pos);
                    stopped_by_sequence = true;
                }
            }
            Ok((
                generated,
                generated_tokens,
                prompt_ms,
                predicted_ms,
                stopped_by_sequence,
            ))
        }
        Err(e) => {
            tracing::error!("Text generation failed: {e}");
            Err(ApiError::internal(
                format!("Text generation failed: {e}"),
                names::ERROR_TYPE_INFERENCE,
            ))
        }
    }
}

async fn handle_non_streaming(
    state: Arc<AppState>,
    backend: Arc<dyn crate::backend::InferenceBackend>,
    prep: PreparedCompletion,
    stop_sequences: Vec<String>,
    mut budget_reservation: Option<crate::quota::TokenBudgetReservation>,
) -> Result<Response, ApiError> {
    let prompt_tokens = prep.prompt_tokens;
    let completion_id = prep.completion_id.clone();
    let now = prep.now;
    let model_name = prep.model_name.clone();

    let max_tokens_limit = prep.max_tokens;
    tokio::task::yield_now().await;
    let (text, completion_tokens, cached_prefix_tokens, timings, stopped_by_sequence) =
        tokio::task::spawn_blocking(move || {
            let cancel_token = Arc::new(AtomicBool::new(false));
            let req_guard = RequestGuard::new(Arc::clone(&state), cancel_token);
            state.track_prompt_tokens(prep.prompt_tokens);
            let (gen_text, comp_toks, prompt_ms, predicted_ms, stopped_seq) =
                execute_non_stream_completion(&state, &*backend, &prep, &stop_sequences)?;
            state.track_completion_tokens(comp_toks);
            let cached = prep
                .cached_prefix_tokens
                .or_else(|| backend.last_cached_prefix_tokens(prep.session_id.as_deref()))
                .filter(|&n| n > 0)
                .map(|n| n.min(prep.prompt_tokens));
            if let Some(c) = cached {
                state.track_prefix_reuse(c);
            }
            let timings = build_completion_timings_snapshot(
                &state,
                &prep,
                prompt_ms,
                comp_toks,
                predicted_ms,
            );
            state.record_turn_timings(&timings, 0.0);
            drop(req_guard);
            Ok::<_, ApiError>((gen_text, comp_toks, cached, timings, stopped_seq))
        })
        .await
        .map_err(|e| {
            ApiError::internal(
                format!("Task execution failed: {e}"),
                names::ERROR_TYPE_SERVER,
            )
        })??;

    if let Some(ref mut reservation) = budget_reservation {
        let total_u64 = (prompt_tokens.saturating_add(completion_tokens)) as u64;
        let usage = reservation.commit_actual(total_u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed non-stream completions quota usage"
        );
    }

    let (_reasoning_opt, cleaned_text) = crate::api::chat_non_stream::extract_thinking_tags(&text);

    let prompt_tokens_details =
        cached_prefix_tokens.map(|cached| crate::api::dto::PromptTokensDetails {
            cached_tokens: Some(cached),
        });

    let finish_reason =
        if !stopped_by_sequence && max_tokens_limit > 0 && completion_tokens >= max_tokens_limit {
            names::FINISH_REASON_LENGTH
        } else {
            names::FINISH_REASON_STOP
        };

    let response = CompletionResponse {
        id: completion_id,
        object: names::OBJECT_TEXT_COMPLETION.to_owned(),
        created: now,
        model: model_name,
        choices: vec![CompletionChoice {
            text: cleaned_text,
            index: 0,
            logprobs: None,
            finish_reason: finish_reason.to_owned(),
        }],
        usage: UsageInfo {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details,
        },
        timings: Some(timings),
    };

    Ok(Json(response).into_response())
}

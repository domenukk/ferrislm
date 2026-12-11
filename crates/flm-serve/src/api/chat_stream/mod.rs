//! Server-Sent Events (SSE) streaming handler for chat completions.
//!
//! Enforces `docs/design/serve.md` §16.3, §16.5, and TODO L14.8, L14.21, L174.D.1: streams `OpenAI`
//! chunk deltas, incremental `tool_calls` deltas with stable indices, keepalive pulses, per-stream
//! [`ReplayStreamSlot`] buffering, and active KV reservation tracking.

#![forbid(unsafe_code)]

mod stop_holdback;
mod worker;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::response::{
    IntoResponse, Response,
    sse::{KeepAlive, Sse},
};
use futures::stream;
use tokio::sync::mpsc;

use self::worker::{StreamWorker, StreamWorkerInit};
pub use crate::api::replay_hub::{
    self as replay_hub, BufferedSseEvent, DEFAULT_RECONNECT_GRACE_PERIOD, HEADER_COMPLETION_ID,
    HEADER_LAST_EVENT_ID, HEADER_STREAM_ID, REPLAY_RING_MAX_BYTES, REPLAY_RING_MAX_CHUNKS,
    ReplayAttachError, ReplayCursorSubscriber, ReplayStreamSlot, ReplaySubscriberGuard,
    StreamReplayHub, handle_delete_chat_completion, has_resume_headers, try_resume_from_headers,
    try_resume_from_headers_checked, try_resume_from_headers_scoped,
};
use crate::{
    api::{
        prep::PreparedChat,
        sse_buffer_pool::{PooledSseChunk, SseByteBufferPool},
    },
    names,
    quota::TokenBudgetReservation,
    state::{ActiveKvReservationGuard, AppState},
};

pub(super) const SSE_CHANNEL_BUFFER: usize = 256;
const MIN_SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_millis(25);
const TOKEN_SEND_POLL_SLICE: Duration = Duration::from_millis(10);

fn send_pooled_token_cancellable(
    token_tx: &mpsc::Sender<PooledSseChunk>,
    item: PooledSseChunk,
    cancel_token: &AtomicBool,
    token_id: u32,
) -> bool {
    match crate::sse::send_blocking_with_bounded_backpressure(
        token_tx,
        item,
        TOKEN_SEND_POLL_SLICE,
        crate::sse::MAX_STREAM_BACKPRESSURE_WAIT,
        || cancel_token.load(Ordering::Acquire),
    ) {
        crate::sse::BackpressureSendOutcome::Sent => !cancel_token.load(Ordering::Acquire),
        crate::sse::BackpressureSendOutcome::Cancelled => false,
        crate::sse::BackpressureSendOutcome::Closed => {
            tracing::debug!("Receiver disconnected before token {token_id}");
            cancel_token.store(true, Ordering::Release);
            false
        }
        crate::sse::BackpressureSendOutcome::TimedOut => {
            tracing::warn!(
                token_id,
                "Chat SSE backpressure timed out; cancelling stalled stream"
            );
            cancel_token.store(true, Ordering::Release);
            false
        }
    }
}

pub(super) type BackendGenJoinHandle =
    tokio::task::JoinHandle<Result<(String, Option<usize>), String>>;

pub(super) fn spawn_backend_generation_task(
    state: &Arc<AppState>,
    prep: &PreparedChat,
    cancel_token: &Arc<AtomicBool>,
) -> (mpsc::Receiver<PooledSseChunk>, BackendGenJoinHandle) {
    let backend = prep
        .resolved_backend
        .as_ref()
        .map_or_else(|| Arc::clone(&state.backend), Arc::clone);
    let prompt = prep.prompt.clone();
    let prompt_plan = prep.prompt_plan.clone();
    let cfg = prep.cfg.clone();
    let max_tokens = prep.max_tokens;
    let seed = prep.seed;
    let greedy = prep.sampling_mode.is_greedy();
    let sampling_params = prep.sampling_params.clone();
    let reasoning_budget = prep.reasoning_budget;
    let schema_constraint = prep.schema_constraint.clone();
    let lora_manager = Arc::clone(&state.lora_manager);
    let request_lora = prep.lora.clone();
    let session_id = prep.session_id.clone();
    let tenant_scope = prep.tenant_scope.clone();

    let cancel_clone = Arc::clone(cancel_token);
    let token_pool = SseByteBufferPool::global().clone();
    let (token_tx, token_rx) = mpsc::channel::<PooledSseChunk>(SSE_CHANNEL_BUFFER);
    let gen_handle = tokio::task::spawn_blocking(move || {
        let prefill_cancel_guard =
            flm_runtime::ActivePrefillCancelGuard::enter(Arc::clone(&cancel_clone));
        let mut cb = |token_str: &str, token_id: u32| {
            if cancel_clone.load(Ordering::Acquire) || token_id == u32::MAX {
                return Ok(false);
            }
            let pooled_token = token_pool.acquire_with_text(token_str);
            Ok(send_pooled_token_cancellable(
                &token_tx,
                pooled_token,
                &cancel_clone,
                token_id,
            ))
        };
        let thinking_dfa =
            if crate::api::reasoning_budget::model_has_thinking_channel(backend.as_ref()) {
                Some(
                    crate::api::reasoning_budget::build_thinking_dfa_for_generation(
                        reasoning_budget,
                        backend.as_ref(),
                    ),
                )
            } else {
                None
            };
        crate::inference::clear_current_turn_prefilled_tokens();
        let gen_res = crate::inference::with_active_tenant_scope(tenant_scope.as_deref(), || {
            crate::api::reasoning_budget::with_active_thinking_dfa(thinking_dfa, || {
                crate::inference::with_active_schema_constraint(schema_constraint.as_ref(), || {
                    crate::inference::with_active_lora_context(
                        &lora_manager,
                        request_lora.as_deref(),
                        || {
                            crate::inference::with_active_sampling_params(&sampling_params, || {
                                backend.generate_stream_with_plan(
                                    &prompt,
                                    &crate::backend::StreamGenerationOptions {
                                        prompt_plan: &prompt_plan,
                                        config: Some(&cfg),
                                        max_tokens: Some(max_tokens),
                                        seed,
                                        greedy,
                                        tools: &[],
                                        tool_choice: None,
                                        session_id: session_id.as_deref(),
                                    },
                                    &mut cb,
                                )
                            })
                        },
                    )
                })
            })
        });
        let prefilled_tokens = crate::inference::take_current_turn_prefilled_tokens();
        drop(prefill_cancel_guard);
        gen_res.map(|output| (output, prefilled_tokens))
    });
    (token_rx, gen_handle)
}

fn resolve_runtime_stream_enable_thinking(
    prep_thinking: flm_tokenizer::chat_template::ThinkingOption,
    effective_prompt: &str,
) -> bool {
    prep_thinking == flm_tokenizer::chat_template::ThinkingOption::On
        || crate::api::chat_non_stream::infer_thinking_from_prompt(effective_prompt)
            == flm_tokenizer::chat_template::ThinkingOption::On
}

fn try_submit_runtime_stream(
    state: &AppState,
    prep: &PreparedChat,
    effective_prompt: String,
) -> Result<Option<flm_runtime::GenerationHandle>, crate::error::ApiError> {
    let resolved_lora = state
        .lora_manager
        .resolve_effective_adapters(prep.lora.as_deref())
        .map_err(|err| crate::error::ApiError::bad_request(err.to_string()))?;
    if let Some(ref rt) = state.runtime
        && !resolved_lora.is_empty()
    {
        let engine = rt.engine();
        flm_runtime::lora::validate_resolved_for_model(&engine.model, &resolved_lora)
            .map_err(|err| crate::error::ApiError::bad_request(err.to_string()))?;
    }
    if prep.prompt_plan.has_media()
        || prep
            .resolved_backend
            .as_ref()
            .is_some_and(|b| !Arc::ptr_eq(b, &state.backend))
        || crate::inference::requires_direct_sampler_chain(&prep.sampling_params)
        || prep.schema_constraint.is_some()
    {
        return Ok(None);
    }
    let Some(ref rt) = state.runtime else {
        return Ok(None);
    };
    if !Arc::ptr_eq(&state.lora_manager, rt.lora_manager()) {
        return Ok(None);
    }
    let enable_thinking = resolve_runtime_stream_enable_thinking(prep.thinking, &effective_prompt);
    let scope = flm_runtime::PrincipalScope::from_api_key(prep.tenant_scope.as_deref());
    let plan_tokens = prep.prompt_plan.flatten_tokens();
    let engine = rt.engine();
    let prompt_tokens = if plan_tokens.is_empty() {
        engine
            .tokenizer
            .encode(&effective_prompt, true)
            .map_err(|err| crate::error::ApiError::bad_request(err.to_string()))?
    } else {
        plan_tokens
    };
    let active_adapter =
        flm_runtime::lora::adapter_identity_for_resolved(&resolved_lora, Some(&prompt_tokens));
    let config_fingerprint = flm_runtime::ConfigFingerprint::from_config_with_adapter(
        &engine.model.config,
        active_adapter,
        None,
        engine.model.config.max_position_embeddings,
    );
    let style = match state.backend.chat_template_style() {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::debug!(error = %err, "chat_template_style unavailable while assembling SSE stop_tokens");
            None
        }
    };
    let stop_tokens = crate::inference::template::resolve_runtime_stop_tokens(
        engine.tokenizer.as_ref(),
        style,
        &prep.stop_sequences,
    );
    drop(engine);

    let greedy = prep.sampling_mode.is_greedy();
    let temperature = if greedy {
        0.0
    } else {
        prep.sampling_params.temperature
    };
    let rt_req = flm_runtime::GenerateRequest {
        prompt: Some(effective_prompt),
        prompt_tokens: (!prompt_tokens.is_empty()).then_some(prompt_tokens),
        config_fingerprint: Some(config_fingerprint),
        lora_adapters: prep.lora.clone(),
        temperature,
        top_p: prep.sampling_params.top_p,
        top_k: prep.sampling_params.top_k,
        repetition_penalty: prep.sampling_params.repetition_penalty,
        max_tokens: Some(prep.max_tokens),
        seed: prep.seed,
        greedy,
        session_id: prep.session_id.as_deref().map(flm_runtime::SessionId::new),
        scope,
        mode: flm_runtime::SessionExecutionMode::Standard,
        enable_thinking: Some(enable_thinking),
        reasoning_budget: prep.reasoning_budget,
        stop_tokens,
        ..flm_runtime::GenerateRequest::default()
    };
    match rt.submit(rt_req) {
        Ok(handle) => Ok(Some(handle)),
        Err(flm_runtime::RuntimeError::InvalidRequest(msg)) => {
            Err(crate::error::ApiError::bad_request(msg))
        }
        Err(err) => {
            tracing::warn!("Runtime submission failed in SSE stream: {err}");
            Ok(None)
        }
    }
}

struct StreamQuotaAccepted {
    reservation: Option<TokenBudgetReservation>,
    quota_headers: Option<(
        crate::auth_keys::NamedApiKey,
        crate::quota::TokenQuotaUsageDto,
    )>,
}

fn reserve_stream_quota(
    state: &AppState,
    prep: &PreparedChat,
) -> Result<StreamQuotaAccepted, Box<Response>> {
    let Some(ref auth_key) = prep.authenticated_key else {
        return Ok(StreamQuotaAccepted {
            reservation: None,
            quota_headers: None,
        });
    };
    match state
        .quota_tracker
        .reserve_budget(auth_key, prep.prompt_tokens_count, prep.max_tokens)
    {
        Ok(reservation) => {
            let usage = state.quota_tracker.usage_for_key(auth_key);
            Ok(StreamQuotaAccepted {
                reservation: Some(reservation),
                quota_headers: Some((auth_key.clone(), usage)),
            })
        }
        Err(violation) => {
            let retry_secs = violation.retry_after_secs();
            let usage = state.quota_tracker.usage_for_key(auth_key);
            let mut err_resp = violation.into_api_error().into_response();
            crate::quota::apply_quota_and_ratelimit_headers(
                err_resp.headers_mut(),
                auth_key,
                &usage,
                retry_secs,
            );
            Err(Box::new(err_resp))
        }
    }
}

fn track_stream_admission_metrics(
    state: &Arc<AppState>,
    prep: &PreparedChat,
) -> (usize, ActiveKvReservationGuard) {
    state.track_request_start();
    let kv_reservation = state.reserve_active_kv_tokens(prep.prompt_tokens_count);
    state.track_prompt_tokens(prep.prompt_tokens_count);
    let cached_prefix_tokens = prep
        .cached_prefix_tokens
        .or_else(|| {
            crate::inference::with_active_lora_context(
                &state.lora_manager,
                prep.lora.as_deref(),
                || {
                    state
                        .backend
                        .last_cached_prefix_tokens(prep.session_id.as_deref())
                },
            )
        })
        .filter(|&n| n > 0);
    if let Some(hits) = cached_prefix_tokens {
        state.track_prefix_reuse(hits);
    } else if prep.session_id.is_some() {
        state.track_prefix_miss();
    }
    let cached_count = cached_prefix_tokens.unwrap_or(0);
    (cached_count, kv_reservation)
}

/// Execute streaming chat completion returning an SSE response.
pub fn stream_chat_completion(state: Arc<AppState>, prep: PreparedChat) -> Response {
    let StreamQuotaAccepted {
        reservation: budget_reservation,
        quota_headers: quota_headers_snapshot,
    } = match reserve_stream_quota(&state, &prep) {
        Ok(accepted) => accepted,
        Err(err_resp) => return *err_resp,
    };

    let (cached_tokens_header_val, kv_reservation) = track_stream_admission_metrics(&state, &prep);
    let tracked_active = Arc::new(AtomicBool::new(true));
    let completion_id_header = prep.completion_id.clone();
    let resolved_session = prep
        .session_id
        .as_deref()
        .unwrap_or(prep.completion_id.as_str())
        .to_owned();
    let response_tenant_header = prep.tenant_scope.clone();

    let mut effective_prompt = prep.prompt.clone();
    if let Some(ref fmt) = prep.response_format
        && matches!(
            fmt,
            crate::api::dto::ResponseFormat::JsonObject
                | crate::api::dto::ResponseFormat::JsonSchema { .. }
        )
        && !effective_prompt.contains(names::INSTRUCTION_JSON_OBJECT_OUTPUT)
    {
        effective_prompt.push_str(names::INSTRUCTION_JSON_OBJECT_OUTPUT);
    }

    let spec_draft_baseline = state.spec_draft_tokens_total();
    let spec_accepted_baseline = state.spec_accepted_tokens_total();
    let runtime_handle = match try_submit_runtime_stream(&state, &prep, effective_prompt) {
        Ok(handle) => handle,
        Err(api_err) => {
            if tracked_active.swap(false, Ordering::AcqRel) {
                state.track_request_end();
            }
            drop(kv_reservation);
            if let Some(mut res) = budget_reservation {
                let usage = res.commit_actual(0);
                tracing::trace!(
                    requests_last_minute = usage.requests_last_minute,
                    "released rejected LoRA stream quota reservation"
                );
            }
            return api_err.into_response();
        }
    };
    let cancel_token = runtime_handle.as_ref().map_or_else(
        || Arc::new(AtomicBool::new(false)),
        |handle| Arc::clone(handle.cancel_token()),
    );
    let owner_tenant = prep
        .authenticated_key
        .as_ref()
        .map(|k| k.name.as_str())
        .or(prep.tenant_scope.as_deref());
    let (replay_slot, cursor_subscriber) = StreamReplayHub::global().register_cursor_stream_scoped(
        &prep.completion_id,
        prep.session_id.as_deref(),
        Some(state.state_id()),
        owner_tenant,
        Arc::clone(&cancel_token),
    );

    let keepalive_interval = state
        .config
        .read_timeout
        .min(Duration::from_secs(
            crate::config::DEFAULT_SSE_KEEPALIVE_SECS,
        ))
        .max(MIN_SSE_KEEPALIVE_INTERVAL);
    let worker = StreamWorker::new(StreamWorkerInit {
        state,
        prep,
        replay_slot,
        cancel_token,
        tracked_active,
        kv_reservation,
        runtime_handle,
        budget_reservation,
        spec_draft_baseline,
        spec_accepted_baseline,
    });
    tokio::spawn(worker.run());

    let stream = stream::unfold(cursor_subscriber, |mut sub| async move {
        let item = sub.next_sse_event().await?;
        Some((item, sub))
    });
    let mut http_resp = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(keepalive_interval)
                .text(names::SSE_KEEPALIVE_COMMENT),
        )
        .into_response();
    apply_stream_response_headers(
        &mut http_resp,
        StreamResponseHeaders {
            completion_id: completion_id_header,
            tenant_scope: response_tenant_header,
            resolved_session,
            cached_tokens: cached_tokens_header_val,
            quota: quota_headers_snapshot,
        },
    );
    http_resp
}

struct StreamResponseHeaders {
    completion_id: String,
    tenant_scope: Option<String>,
    resolved_session: String,
    cached_tokens: usize,
    quota: Option<(
        crate::auth_keys::NamedApiKey,
        crate::quota::TokenQuotaUsageDto,
    )>,
}

fn apply_stream_response_headers(resp: &mut Response, headers: StreamResponseHeaders) {
    if let Some((ref key, ref usage)) = headers.quota {
        crate::quota::apply_quota_and_ratelimit_headers(resp.headers_mut(), key, usage, None);
    }
    match http::HeaderValue::try_from(headers.completion_id) {
        Ok(comp_val) => {
            resp.headers_mut().insert(
                http::HeaderName::from_static(HEADER_COMPLETION_ID),
                comp_val.clone(),
            );
            resp.headers_mut()
                .insert(http::HeaderName::from_static(HEADER_STREAM_ID), comp_val);
        }
        Err(err) => {
            tracing::debug!(error = %err, "invalid completion_id header value");
        }
    }
    if let Some(tenant_str) = headers.tenant_scope {
        match http::HeaderValue::try_from(tenant_str) {
            Ok(val) => {
                resp.headers_mut().insert(
                    http::HeaderName::from_static(crate::server::HEADER_TENANT_ID),
                    val,
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "invalid tenant header value");
            }
        }
    }
    match http::HeaderValue::try_from(headers.resolved_session) {
        Ok(session_val) => {
            resp.headers_mut().insert(
                http::HeaderName::from_static(names::HEADER_FLM_SESSION),
                session_val,
            );
        }
        Err(err) => {
            tracing::debug!(error = %err, "invalid session header value");
        }
    }
    match http::HeaderValue::try_from(headers.cached_tokens.to_string()) {
        Ok(cached_val) => {
            resp.headers_mut().insert(
                http::HeaderName::from_static(names::HEADER_FLM_CACHED_TOKENS),
                cached_val,
            );
        }
        Err(err) => {
            tracing::debug!(error = %err, "invalid cached tokens header value");
        }
    }
}

#[cfg(test)]
mod tests {
    use flm_tokenizer::chat_template::ThinkingOption;

    use super::resolve_runtime_stream_enable_thinking;

    #[test]
    fn test_runtime_stream_enable_thinking_stays_on_turn2_after_prior_closed_think() {
        let turn2_open_think = "<|im_start|>user\nTurn 1<|im_end|>\n\
            <|im_start|>assistant\n<think>earlier reasoning</think>\nFirst answer<|im_end|>\n\
            <|im_start|>user\nTurn 2<|im_end|>\n\
            <|im_start|>assistant\n<think>\n";
        assert!(
            resolve_runtime_stream_enable_thinking(ThinkingOption::Off, turn2_open_think),
            "Turn 2 opening <think> after an earlier <think>...</think> must keep thinking enabled"
        );
        assert!(
            resolve_runtime_stream_enable_thinking(ThinkingOption::On, turn2_open_think),
            "Explicit ThinkingOption::On must remain enabled on Turn 2+"
        );

        let turn2_closed_think = "<|im_start|>user\nTurn 1<|im_end|>\n\
            <|im_start|>assistant\n<think>earlier reasoning</think>\nFirst answer<|im_end|>\n\
            <|im_start|>user\nTurn 2<|im_end|>\n\
            <|im_start|>assistant\n<think>\n</think>\n";
        assert!(
            !resolve_runtime_stream_enable_thinking(ThinkingOption::Off, turn2_closed_think),
            "Closed <think></think> with ThinkingOption::Off must stay disabled"
        );
        assert!(
            resolve_runtime_stream_enable_thinking(ThinkingOption::On, turn2_closed_think),
            "Explicit ThinkingOption::On must stay enabled even without an unclosed prompt tag"
        );
    }
}

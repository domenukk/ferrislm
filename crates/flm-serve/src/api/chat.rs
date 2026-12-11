//! `OpenAI`-compatible chat completion endpoint handlers.
//!
//! Enforces `docs/design/serve.md` §16.5, §16.6, `docs/design/llama_cpp_parity.md` §5.4–§5.5,
//! and TODO L14.4, L14.8, L14.9, L137.E.1: `POST /v1/chat/completions` supporting tool calling,
//! structured outputs, `logit_bias`, `logprobs` / `top_logprobs`, streaming, and non-streaming modes.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Json, Response},
};
use serde::{Deserialize, Serialize};

use crate::{
    api::{
        chat_stream::stream_chat_completion,
        completion_validate::parse_logit_bias_map,
        dto::{ChatCompletionRequest, WireLogprobs},
        prep::prepare_chat_request_with_session,
    },
    error::ApiError,
    names,
    state::AppState,
};

/// Maximum response body size buffered when attaching `logprobs` metadata (`1 MiB`).
const MAX_LOGPROBS_RESPONSE_BYTES: usize = 1_048_576;

/// Single top-logprob candidate entry in `OpenAI` and `Ollama` chat logprob payloads (`L137.E.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatTokenTopLogprob {
    /// Decoded token text piece.
    pub token: String,
    /// Natural log-probability of this candidate token.
    pub logprob: f32,
    /// Raw UTF-8 byte values of `token`.
    pub bytes: Vec<u8>,
}

/// Per-position token log-probability entry in `OpenAI` `choices[].logprobs.content[]` (`L137.E.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatTokenLogprobEntry {
    /// Chosen token text piece.
    pub token: String,
    /// Natural log-probability of the chosen token.
    pub logprob: f32,
    /// Raw UTF-8 byte values of `token`.
    pub bytes: Vec<u8>,
    /// Most likely tokens and their log-probabilities (`<= 20`) at this position.
    pub top_logprobs: Vec<ChatTokenTopLogprob>,
}

/// `OpenAI` `choices[].logprobs` container (`{"content": [...]}`, `docs/design/llama_cpp_parity.md` §5.5).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChatChoiceLogprobs {
    /// Per-token log-probability entries for the assistant message content.
    pub content: Vec<ChatTokenLogprobEntry>,
}

/// `Ollama` `server/logprob.go`-compatible token logprob entry (`docs/design/llama_cpp_parity.md` §5.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaLogprobEntry {
    /// Emitted token text piece.
    pub token: String,
    /// Natural log-probability of the emitted token.
    pub logprob: f32,
    /// Raw UTF-8 byte values of `token`.
    pub bytes: Vec<u8>,
    /// Optional top candidate log-probabilities at this step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_logprobs: Vec<ChatTokenTopLogprob>,
}

/// Resolved `logit_bias`, `logprobs`, and unified [`flm_common::sampling::SamplingParams`] for a chat request (`L137.E.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ChatSamplingExtensions {
    /// Unified [`flm_common::sampling::SamplingParams`] configured from the request.
    pub sampling_params: flm_common::sampling::SamplingParams,
    /// Validated sparse `(TokenId, f32)` bias pairs.
    pub logit_bias: Vec<(flm_common::TokenId, f32)>,
    /// Whether token log-probabilities were requested.
    pub logprobs: bool,
    /// Requested number of top log-probabilities per token (`0..=20`).
    pub top_logprobs: usize,
}

/// Extract and validate `logit_bias`, `logprobs`, and `top_logprobs` (`<= 20`) from a
/// [`ChatCompletionRequest`], constructing its unified [`flm_common::sampling::SamplingParams`] (`L137.E.1`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if `logit_bias` contains invalid token IDs or out-of-range biases,
/// if `top_logprobs > 20`, or if `top_logprobs` is set while `logprobs` is explicitly `false`.
pub fn extract_chat_sampling_params(
    request: &mut ChatCompletionRequest,
    backend: &dyn crate::backend::InferenceBackend,
) -> Result<ChatSamplingExtensions, ApiError> {
    let raw_logit_bias = request.logit_bias.take();
    let raw_logprobs = request.logprobs.take();
    let raw_top_logprobs = request.top_logprobs.take();

    let logit_bias = parse_logit_bias_map(raw_logit_bias.as_ref())?;

    if let Some(top_n) = raw_top_logprobs {
        if matches!(raw_logprobs, Some(WireLogprobs::Bool(false))) {
            return Err(ApiError::bad_request(
                "top_logprobs cannot be specified when logprobs is false",
            ));
        }
        if top_n > flm_common::sampling::MAX_TOP_LOGPROBS {
            return Err(ApiError::bad_request(format!(
                "top_logprobs ({top_n}) cannot exceed {}",
                flm_common::sampling::MAX_TOP_LOGPROBS
            )));
        }
    }

    if let Some(WireLogprobs::Count(cnt)) = raw_logprobs
        && usize::from(cnt) > flm_common::sampling::MAX_TOP_LOGPROBS
    {
        return Err(ApiError::bad_request(format!(
            "logprobs count ({cnt}) cannot exceed {}",
            flm_common::sampling::MAX_TOP_LOGPROBS
        )));
    }

    let logprobs_enabled = match raw_logprobs {
        Some(lp) => lp.is_enabled(),
        None => raw_top_logprobs.is_some(),
    };
    let top_logprobs = match (raw_top_logprobs, raw_logprobs) {
        (Some(top_n), _) => top_n,
        (None, Some(WireLogprobs::Count(cnt))) => usize::from(cnt),
        (None, _) => 0,
    };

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
    let greedy = match request.greedy {
        Some(true) => true,
        _ => request.temperature.is_some_and(|t| t <= 0.0),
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
    sampling_params.logit_bias.clone_from(&logit_bias);
    sampling_params.logprobs = logprobs_enabled;
    sampling_params.top_logprobs = (top_logprobs > 0).then_some(top_logprobs);
    crate::api::completion_validate::apply_extended_sampler_fields(
        &mut sampling_params,
        &request.extended_sampler_fields(),
        backend,
    )?;
    let logprobs_enabled = sampling_params.logprobs;
    let top_logprobs = sampling_params.top_logprobs.unwrap_or(top_logprobs);

    Ok(ChatSamplingExtensions {
        sampling_params,
        logit_bias,
        logprobs: logprobs_enabled,
        top_logprobs,
    })
}

/// Build `OpenAI` and `Ollama` logprob payloads from real per-step logits (`L137.E.1`, `L174.D.1`).
///
/// Populates `choices[].logprobs.content[]` (with UTF-8 `bytes`) and [`OllamaLogprobEntry`] items.
/// Returns `None` when `logits_per_step` is empty or lacks any step's logit vector instead of
/// synthesizing fabricated logits.
#[must_use]
pub fn build_chat_and_ollama_logprobs(
    emitted_tokens: &[(flm_common::TokenId, String)],
    logits_per_step: &[Vec<f32>],
    params: &flm_common::sampling::SamplingParams,
    decode_token: &dyn Fn(flm_common::TokenId) -> String,
) -> Option<(ChatChoiceLogprobs, Vec<OllamaLogprobEntry>)> {
    if logits_per_step.is_empty() || logits_per_step.len() < emitted_tokens.len() {
        return None;
    }
    let mut content = Vec::with_capacity(emitted_tokens.len());
    let mut ollama_entries = Vec::with_capacity(emitted_tokens.len());
    let top_n = params.top_logprobs.unwrap_or(0);

    for (step_idx, (chosen_id, chosen_text)) in emitted_tokens.iter().enumerate() {
        let mut step_logits = logits_per_step
            .get(step_idx)
            .filter(|v| !v.is_empty())?
            .clone();
        for &(tok, bias) in &params.logit_bias {
            if bias.is_finite()
                && let Some(logit) =
                    usize::try_from(tok.get()).map_or(None, |idx| step_logits.get_mut(idx))
                && !logit.is_nan()
            {
                *logit += bias;
            }
        }
        let (chosen_lp, top_pairs) =
            flm_common::sampling::compute_logprobs(&step_logits, *chosen_id, top_n);

        let top_entries: Vec<ChatTokenTopLogprob> = top_pairs
            .into_iter()
            .map(|(tid, lp)| {
                let tok_str = if tid == *chosen_id {
                    chosen_text.clone()
                } else {
                    decode_token(tid)
                };
                let bytes = tok_str.as_bytes().to_vec();
                ChatTokenTopLogprob {
                    token: tok_str,
                    logprob: lp,
                    bytes,
                }
            })
            .collect();

        let chosen_bytes = chosen_text.as_bytes().to_vec();
        content.push(ChatTokenLogprobEntry {
            token: chosen_text.clone(),
            logprob: chosen_lp,
            bytes: chosen_bytes.clone(),
            top_logprobs: top_entries.clone(),
        });
        ollama_entries.push(OllamaLogprobEntry {
            token: chosen_text.clone(),
            logprob: chosen_lp,
            bytes: chosen_bytes,
            top_logprobs: top_entries,
        });
    }

    Some((ChatChoiceLogprobs { content }, ollama_entries))
}

fn build_logprobs_from_sample_outputs(
    outputs: &[flm_common::sampling::SampleOutput],
    backend: &dyn crate::backend::InferenceBackend,
) -> Option<(ChatChoiceLogprobs, Vec<OllamaLogprobEntry>)> {
    if outputs.is_empty() {
        return None;
    }
    let mut content = Vec::with_capacity(outputs.len());
    let mut ollama_entries = Vec::with_capacity(outputs.len());

    for step in outputs {
        let chosen_lp = step.logprob?;
        let chosen_text = match backend.decode(&[step.token_id.get()]) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    token_id = step.token_id.get(),
                    "Failed to decode sampled token for logprobs"
                );
                return None;
            }
        };
        let mut top_entries = Vec::with_capacity(step.top_logprobs.len());
        for &(tid, lp) in &step.top_logprobs {
            let tok_str = if tid == step.token_id {
                chosen_text.clone()
            } else {
                match backend.decode(&[tid.get()]) {
                    Ok(s) => s,
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            token_id = tid.get(),
                            "Failed to decode top_logprobs candidate token"
                        );
                        return None;
                    }
                }
            };
            let bytes = tok_str.as_bytes().to_vec();
            top_entries.push(ChatTokenTopLogprob {
                token: tok_str,
                logprob: lp,
                bytes,
            });
        }
        let chosen_bytes = chosen_text.as_bytes().to_vec();
        content.push(ChatTokenLogprobEntry {
            token: chosen_text.clone(),
            logprob: chosen_lp,
            bytes: chosen_bytes.clone(),
            top_logprobs: top_entries.clone(),
        });
        ollama_entries.push(OllamaLogprobEntry {
            token: chosen_text,
            logprob: chosen_lp,
            bytes: chosen_bytes,
            top_logprobs: top_entries,
        });
    }

    Some((ChatChoiceLogprobs { content }, ollama_entries))
}

async fn attach_logprobs_to_chat_response(
    resp: Response,
    backend: &dyn crate::backend::InferenceBackend,
    sampling_ext: &ChatSamplingExtensions,
    turn_sample_outputs: Option<&[flm_common::sampling::SampleOutput]>,
) -> Response {
    if !sampling_ext.logprobs {
        return resp;
    }
    let (parts, body) = resp.into_parts();
    let bytes = match axum::body::to_bytes(body, MAX_LOGPROBS_RESPONSE_BYTES).await {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to read chat response body for logprobs injection");
            return Response::from_parts(parts, axum::body::Body::empty());
        }
    };
    let mut json_val: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to parse chat response JSON for logprobs injection");
            return Response::from_parts(parts, axum::body::Body::from(bytes));
        }
    };

    let real_logprobs = turn_sample_outputs
        .and_then(|outputs| build_logprobs_from_sample_outputs(outputs, backend));

    if let Some((choice_logprobs, ollama_logprobs)) = real_logprobs {
        if let Some(choice0) = json_val
            .get_mut("choices")
            .and_then(serde_json::Value::as_array_mut)
            .and_then(|arr| arr.get_mut(0))
            .and_then(serde_json::Value::as_object_mut)
        {
            match serde_json::to_value(&choice_logprobs) {
                Ok(lp_val) => {
                    choice0.insert("logprobs".to_owned(), lp_val);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to serialize choice_logprobs");
                }
            }
        }
        if let Some(root_obj) = json_val.as_object_mut() {
            match serde_json::to_value(&ollama_logprobs) {
                Ok(ol_val) => {
                    root_obj.insert("ollama_logprobs".to_owned(), ol_val);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to serialize ollama_logprobs");
                }
            }
        }
    } else {
        tracing::debug!(
            "Backend did not supply real step logits; setting choices[0].logprobs = null without synthetic fabrication"
        );
        if let Some(choice0) = json_val
            .get_mut("choices")
            .and_then(serde_json::Value::as_array_mut)
            .and_then(|arr| arr.get_mut(0))
            .and_then(serde_json::Value::as_object_mut)
        {
            choice0.insert("logprobs".to_owned(), serde_json::Value::Null);
        }
    }

    let mut updated_resp = Json(json_val).into_response();
    *updated_resp.status_mut() = parts.status;
    for (k, v) in &parts.headers {
        if k != http::header::CONTENT_LENGTH {
            updated_resp.headers_mut().insert(k.clone(), v.clone());
        }
    }
    updated_resp
}

const MAX_SESSION_ID_HEADER_LEN: usize = 128;

/// Validate `x-flm-session` strictly against `^[A-Za-z0-9_.-]{1,128}$` rejecting leading `.`,
/// `..`, `/`, and `\` (`B-09`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if `raw` violates the session identifier grammar.
pub fn validate_session_id_header_value(raw: &str) -> Result<String, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_SESSION_ID_HEADER_LEN
        || trimmed.starts_with('.')
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return Err(ApiError::bad_request(
            "invalid x-flm-session header: must match ^[A-Za-z0-9_.-]{1,128}$ without leading '.' or '..'",
        ));
    }
    Ok(trimmed.to_owned())
}

/// Extract and validate the optional `x-flm-session` request header (`B-09`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] (`400`) if the header contains non-UTF8 bytes or fails
/// [`validate_session_id_header_value`].
pub fn extract_validated_session_id_header(
    headers: &HeaderMap,
) -> Result<Option<String>, ApiError> {
    let Some(v) = headers.get(names::HEADER_FLM_SESSION) else {
        return Ok(None);
    };
    let s = v.to_str().map_err(|_err| {
        ApiError::bad_request("invalid x-flm-session header: non-UTF8 header value")
    })?;
    Ok(Some(validate_session_id_header_value(s)?))
}

fn extract_session_and_request_headers(
    headers: &HeaderMap,
) -> Result<(Option<String>, Option<String>), ApiError> {
    let session_id = extract_validated_session_id_header(headers)?;
    let request_id_alias = match headers
        .get(names::HEADER_X_REQUEST_ID)
        .or_else(|| headers.get(crate::api::chat_stream::HEADER_STREAM_ID))
    {
        Some(v) => match v.to_str() {
            Ok(s) => {
                let trimmed = s.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to parse x-request-id header as UTF-8");
                None
            }
        },
        None => None,
    };
    Ok((session_id, request_id_alias))
}

fn enforce_authenticated_key_policy(
    state: &AppState,
    auth_ext: Option<&axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    prep: &mut crate::api::prep::PreparedChat,
) -> Result<(), ApiError> {
    let Some(axum::Extension(client)) = auth_ext else {
        return Ok(());
    };
    let ring = match state.key_ring() {
        Ok(ring) => ring,
        Err(err) => {
            tracing::error!(
                error = %err,
                client = %client.0,
                "API key ring unavailable during chat policy enforcement; failing closed"
            );
            return Err(ApiError::internal(
                format!("API key ring unavailable for authenticated policy enforcement: {err}"),
                names::ERROR_TYPE_SERVER,
            ));
        }
    };
    if let Some(named_key) = ring.find_by_client(client) {
        if !named_key.quota.allowed_models.is_empty()
            && !named_key
                .quota
                .allowed_models
                .iter()
                .any(|m| m.eq_ignore_ascii_case(prep.chosen_model.trim()))
        {
            return Err(crate::quota::QuotaViolation::ModelForbidden {
                client_name: named_key.name.clone(),
                model: prep.chosen_model.clone(),
            }
            .into_api_error());
        }
        if let Some(token_cap) = named_key.quota.max_tokens_per_request {
            prep.max_tokens = prep.max_tokens.min(token_cap);
            prep.cfg.max_new_tokens = Some(prep.max_tokens);
        }
        prep.authenticated_key = Some(named_key.clone());
    }
    Ok(())
}

async fn resolve_active_backend_for_chat(
    state: &Arc<AppState>,
    requested_model: Option<&str>,
) -> Result<Arc<dyn crate::backend::InferenceBackend>, ApiError> {
    if state.backend.hosted_model_entries().len() > 1 {
        let state_for_switch = Arc::clone(state);
        let model_owned = requested_model.map(str::to_owned);
        tokio::task::spawn_blocking(move || {
            state_for_switch.resolve_backend_for_model(model_owned.as_deref())
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Multi-model switch worker failed: {join_err}"),
                names::ERROR_TYPE_SERVER,
            )
        })?
    } else {
        state.resolve_backend_for_model(requested_model)
    }
}

/// Handle `POST /v1/chat/completions` request.
///
/// # Errors
/// Returns [`ApiError`] if payload validation, strict schema constraint checking,
/// chat templating, or inference execution fails.
pub async fn handle_chat_completions(
    State(state): State<Arc<AppState>>,
    auth_ext: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: HeaderMap,
    Json(mut request): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let last_user_text = match request
        .messages
        .iter()
        .rev()
        .find(|m| m.role == crate::api::dto::Role::User)
    {
        Some(m) => match m.content.as_ref() {
            Some(c) => c.as_text(),
            None => String::new(),
        },
        None => String::new(),
    };
    let est_tokens = last_user_text.len().div_ceil(4).max(16);
    let routing_trace = crate::api::models::resolve_routed_model_selector(
        &state,
        &headers,
        request.model.as_deref(),
        &last_user_text,
        est_tokens,
    )
    .await?;
    if let Some(ref trace) = routing_trace {
        request.model = Some(trace.final_model_id.clone());
        if request.enable_thinking.is_none()
            && request.reasoning_effort.is_none()
            && request.reasoning.is_none()
            && trace.applied_thinking_mode.is_enabled()
        {
            request.enable_thinking = Some(true);
        }
    }

    let (session_id, request_id_alias) = extract_session_and_request_headers(&headers)?;

    let est_prompt_tokens = request
        .messages
        .iter()
        .filter_map(crate::api::dto::IncomingChatMessage::text)
        .map(|t| t.len().div_euclid(4).saturating_add(4))
        .sum::<usize>()
        .max(1);
    let requested_max_tokens = request
        .effective_max_tokens()
        .unwrap_or(state.config.default_max_tokens)
        .min(state.config.max_tokens_cap);
    let auth_client_ref = auth_ext.as_ref().map(|axum::Extension(c)| c);
    let (clamped_quota_max, mut upfront_reservation) = state.authorize_and_reserve_model_quota(
        auth_client_ref,
        request.model.as_deref(),
        est_prompt_tokens,
        requested_max_tokens,
    )?;

    let prefix_hash = crate::api::cluster_router::compute_chat_prefix_hash(&headers, &request);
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
        if forward_req.max_completion_tokens.is_some() {
            forward_req.max_completion_tokens = Some(clamped_quota_max);
        } else {
            forward_req.max_tokens = Some(clamped_quota_max);
        }
        let body_json = serde_json::to_value(&forward_req).map_err(|err| {
            ApiError::internal(
                format!("Failed to serialize chat request for cluster forwarding: {err}"),
                names::ERROR_TYPE_SERVER,
            )
        })?;
        let is_stream = matches!(request.stream, Some(true));
        if let Some(forwarded_resp) =
            crate::api::cluster_router::forward_or_failover_cluster_request(
                &state,
                &peer,
                request.model.as_deref(),
                names::PATH_V1_CHAT_COMPLETIONS,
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
                    "committed cluster-forwarded chat completion quota usage"
                );
            }
            return Ok(forwarded_resp);
        }
    }

    if crate::api::chat_stream::has_resume_headers(&headers) {
        return Err(ApiError::replay_stream_expired(
            "Requested SSE replay stream has expired, never existed, or is outside caller scope",
        ));
    }

    crate::api::lora::validate_request_lora_adapters(&state.lora_manager, request.lora.as_deref())?;
    let active_backend = resolve_active_backend_for_chat(&state, request.model.as_deref()).await?;
    let sampling_ext = extract_chat_sampling_params(&mut request, &*active_backend)?;
    crate::routes::chat::validate_unsupported_chat_fields(&request)?;
    let mut prep =
        prepare_chat_request_with_session(&request, &*active_backend, &state.config, session_id)?;
    prep.sampling_params = sampling_ext.sampling_params.clone();
    prep.resolved_backend = Some(Arc::clone(&active_backend));
    enforce_authenticated_key_policy(&state, auth_ext.as_ref(), &mut prep)?;

    crate::routes::chat::coordinate_runtime_chat_turn(&state, &mut prep, &headers).await?;

    if let Some(unavailable_resp) =
        crate::api::chat_multimodal_out::preflight_multimodal_output_availability(&state, &prep)
    {
        return Ok(unavailable_resp);
    }

    if state.config.verbose {
        tracing::info!(id = %prep.completion_id, "Starting generation");
    }

    let mut final_resp = if prep.stream_mode.is_streaming() {
        if let Some(ref mut reservation) = upfront_reservation {
            // `stream_chat_completion` acquires its own stream-lifetime budget reservation.
            let usage = reservation.commit_actual(0);
            tracing::trace!(
                requests_last_minute = usage.requests_last_minute,
                "handed off upfront chat reservation to streaming budget guard"
            );
        }
        let completion_id = prep.completion_id.clone();
        let owner_state_id = state.state_id();
        let owner_tenant = prep
            .authenticated_key
            .as_ref()
            .map(|k| k.name.clone())
            .or_else(|| prep.tenant_scope.clone())
            .or_else(|| {
                crate::api::replay_hub::resolve_authenticated_tenant_name(&state, auth_ext.as_ref())
            });
        let stream_session_alias = request_id_alias.as_deref().or(prep.session_id.as_deref());
        crate::api::llamacpp::record_active_stream_started_scoped(
            &completion_id,
            stream_session_alias,
            &prep.chosen_model,
            Some(owner_state_id),
            owner_tenant.as_deref(),
        );
        if let Some(ref sid) = prep.session_id {
            crate::api::llamacpp::register_stream_alias_scoped(
                &completion_id,
                sid,
                Some(owner_state_id),
                owner_tenant.as_deref(),
            );
        }
        let resp = stream_chat_completion(state, prep);
        crate::api::llamacpp::wrap_controlled_sse_response(completion_id, resp)
    } else {
        let (resp, sample_outputs) =
            crate::api::chat_non_stream::non_stream_chat_completion_with_outputs(
                Arc::clone(&state),
                prep,
            )
            .await?;
        if let Some(ref mut reservation) = upfront_reservation {
            let usage = reservation.commit_actual(0);
            tracing::trace!(
                requests_last_minute = usage.requests_last_minute,
                "released upfront non-stream chat reservation after recording actual tokens"
            );
        }
        attach_logprobs_to_chat_response(
            resp,
            &*active_backend,
            &sampling_ext,
            sample_outputs.as_deref(),
        )
        .await
    };
    crate::api::cluster_router::stamp_routed_node_header(
        &mut final_resp,
        crate::cluster_pool::LOCAL_CLUSTER_NODE_SLUG,
    );
    if let Some(ref trace) = routing_trace {
        crate::api::models::stamp_routing_trace_headers(&mut final_resp, trace);
    }
    Ok(final_resp)
}

/// Default merged image grid `(1, 16, 16)` (`256` visual tokens).
pub const DEFAULT_SERVE_IMAGE_GRID: flm_tokenizer::MediaGrid =
    flm_tokenizer::MediaGrid::new(1, 16, 16);
/// Default merged audio grid `(1, 1, 128)` (`128` `<|audio_pad|>` tokens).
pub const DEFAULT_SERVE_AUDIO_GRID: flm_tokenizer::MediaGrid =
    flm_tokenizer::MediaGrid::new(1, 1, 128);
/// Default merged video grid `(4, 8, 8)` (`256` `<|video_pad|>` tokens).
pub const DEFAULT_SERVE_VIDEO_GRID: flm_tokenizer::MediaGrid =
    flm_tokenizer::MediaGrid::new(4, 8, 8);

/// Lower parsed [`flm_tokenizer::chat_template::ChatMessage`] parts into a [`flm_tokenizer::PromptPlan`].
///
/// Populates `MediaSlot`s and `PlanSegment::Media` spans alongside encoded text tokens (`L93.C.1`).
#[must_use]
pub fn lower_chat_messages_to_prompt_plan(
    messages: &[flm_tokenizer::chat_template::ChatMessage],
    mut text_tokens: Vec<u32>,
) -> flm_tokenizer::PromptPlan {
    let mut media_segments = Vec::new();
    let mut media = Vec::new();

    for msg in messages {
        for part in &msg.content {
            let (kind, grid, media_ref) = match part {
                flm_tokenizer::ContentPart::Image(m) => (
                    flm_tokenizer::MediaKind::Image,
                    DEFAULT_SERVE_IMAGE_GRID,
                    *m,
                ),
                flm_tokenizer::ContentPart::Audio(m) => (
                    flm_tokenizer::MediaKind::Audio,
                    DEFAULT_SERVE_AUDIO_GRID,
                    *m,
                ),
                flm_tokenizer::ContentPart::Video(m) => (
                    flm_tokenizer::MediaKind::Video,
                    DEFAULT_SERVE_VIDEO_GRID,
                    *m,
                ),
                flm_tokenizer::ContentPart::Text(_) => continue,
            };
            let raw_slot_id = match u32::try_from(media.len()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(error = %err, "Media slot index overflowed u32");
                    u32::MAX
                }
            };
            let slot_id = flm_tokenizer::MediaSlotId::new(raw_slot_id);
            media.push(flm_tokenizer::MediaSlot::new(
                media_ref.as_bytes(),
                kind,
                grid,
                flm_tokenizer::MediaSource::StoreRef(media_ref.as_bytes()),
            ));
            media_segments.push(flm_tokenizer::PlanSegment::Media {
                slot: slot_id,
                kind,
                grid,
            });
        }
    }

    let mut segments = Vec::new();
    if media_segments.is_empty() {
        if !text_tokens.is_empty() {
            let end_idx = match u32::try_from(text_tokens.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            };
            segments.push(flm_tokenizer::PlanSegment::Text { ids: 0..end_idx });
        }
    } else {
        while text_tokens.len() <= media_segments.len() {
            text_tokens.push(0);
        }
        let end_idx = match u32::try_from(text_tokens.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        let media_count = media_segments.len();
        for (idx, m_seg) in media_segments.into_iter().enumerate() {
            let start_u32 = match u32::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let next_u32 = start_u32.saturating_add(1);
            segments.push(flm_tokenizer::PlanSegment::Text {
                ids: start_u32..next_u32,
            });
            segments.push(m_seg);
            if idx + 1 == media_count {
                segments.push(flm_tokenizer::PlanSegment::Text {
                    ids: next_u32..end_idx,
                });
            }
        }
    }

    flm_tokenizer::PromptPlan::new(
        text_tokens,
        segments,
        media,
        flm_tokenizer::PositionPlan::Linear,
    )
}

/// Validate and lower an `OpenAI`-compatible [`ChatCompletionRequest`] containing `image_url`,
/// `input_audio`, and `file` content parts directly into a [`flm_tokenizer::PromptPlan`] (`L93.C.1`).
///
/// # Errors
/// Returns [`ApiError`] if payload validation, template rendering, or tokenization fails.
pub fn lower_chat_request_to_prompt_plan(
    request: &ChatCompletionRequest,
    backend: &dyn crate::backend::InferenceBackend,
    config: &crate::config::ServeConfig,
) -> Result<flm_tokenizer::PromptPlan, ApiError> {
    let mut sanitized = request.clone();
    let sampling_ext = extract_chat_sampling_params(&mut sanitized, backend)?;
    tracing::trace!(
        logprobs = sampling_ext.logprobs,
        top_logprobs = sampling_ext.top_logprobs,
        "Validated chat sampling extensions for PromptPlan lowering"
    );
    let prep = prepare_chat_request_with_session(&sanitized, backend, config, None)?;
    Ok(prep.prompt_plan)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use flm_common::GenerationConfig;

    use super::*;
    use crate::{api::dto::IncomingChatMessage, backend::InferenceBackend};

    #[derive(Debug)]
    struct SamplingTestBackend;

    impl InferenceBackend for SamplingTestBackend {
        fn model_name(&self) -> &'static str {
            "flm-test"
        }

        fn chat_template_style(
            &self,
        ) -> Result<crate::backend::ChatTemplateStyle, crate::backend::ChatTemplateStyleError>
        {
            Ok(crate::backend::ChatTemplateStyle::Bailing)
        }

        fn model_descriptor(&self) -> crate::backend::ModelDescriptor {
            crate::backend::ModelDescriptor::unknown()
        }

        fn max_context_length(&self) -> Option<usize> {
            None
        }

        fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(vec![1, 2, 3])
        }

        fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
            Ok("ok".to_owned())
        }

        fn default_gen_config(&self) -> GenerationConfig {
            GenerationConfig::default()
        }

        fn generate_stream(
            &self,
            _prompt: &str,
            _config: Option<&GenerationConfig>,
            _max_tokens: Option<usize>,
            _seed: Option<u64>,
            _greedy: bool,
            callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
        ) -> Result<String, String> {
            let cont = callback("ok", 1)?;
            assert!(cont);
            Ok("ok".to_owned())
        }

        fn adapter_name(&self) -> String {
            names::MOCK_ADAPTER_NAME.to_owned()
        }
    }

    #[test]
    fn test_extract_chat_sampling_params_before_validate_unsupported_chat_fields() {
        let backend = SamplingTestBackend;
        let mut logit_bias = HashMap::new();
        logit_bias.insert("1".to_owned(), 2.5_f32);
        let mut req = ChatCompletionRequest {
            model: Some(backend.model_name().to_owned()),
            messages: vec![IncomingChatMessage::user("hello")],
            logit_bias: Some(logit_bias),
            logprobs: Some(WireLogprobs::Bool(true)),
            top_logprobs: Some(3),
            ..ChatCompletionRequest::default()
        };

        let ext = extract_chat_sampling_params(&mut req, &backend)
            .expect("extract_chat_sampling_params should succeed");
        assert!(ext.logprobs);
        assert_eq!(ext.top_logprobs, 3);
        assert_eq!(ext.logit_bias.len(), 1);
        crate::routes::chat::validate_unsupported_chat_fields(&req).expect(
            "validate_unsupported_chat_fields should succeed after sampling params extraction",
        );
    }
}

//! Axum HTTP router assembling endpoints and middleware layers.
//!
//! Enforces `docs/design/serve.md` §16.6: central routing configuration attaching endpoints,
//! authentication, CORS, timeout, limits, rate limiting, and request-ID tracing.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    Extension, Json, Router,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, Uri},
    middleware::Next,
    response::Response,
    routing::{delete, get, post},
};

use crate::{
    api::{
        audio::{handle_audio_speech, handle_audio_transcriptions},
        chat::handle_chat_completions,
        chat_stream::{handle_delete_chat_completion, try_resume_from_headers_checked},
        dto::ChatCompletionRequest,
        flm::{handle_capabilities, handle_quotas, handle_stats},
        health::{handle_health, handle_readyz},
        llamacpp::{
            handle_apply_template, handle_chat_completions_input_tokens, handle_completion,
            handle_detokenize, handle_infill, handle_messages_count_tokens, handle_props,
            handle_responses_input_tokens, handle_slot_action, handle_slots, handle_tokenize,
        },
        lora::{handle_get_lora_adapters, handle_post_lora_adapters},
        metrics::handle_metrics,
        models::{handle_get_model_by_id, handle_get_models, handle_post_model_pull},
        ollama::{
            handle_chat as handle_ollama_chat, handle_generate as handle_ollama_generate,
            handle_pull as handle_ollama_pull, handle_show as handle_ollama_show,
            handle_tags as handle_ollama_tags, handle_version as handle_ollama_version,
        },
        rerank::handle_rerank,
        status::handle_status,
        trajectory::{
            handle_get_session_state, handle_get_trajectory_message, handle_get_trajectory_page,
            handle_put_session_state,
        },
        ws::handle_ws_chat,
    },
    error::ApiError,
    middleware::{
        auth::AuthenticatedClient, auth_middleware, body_limit_layer, cors_layer,
        header_limits_middleware, http_gzip_middleware, propagate_request_id_layer,
        ratelimit_and_admission_middleware, set_request_id_layer, trace_layer,
        write_timeout_middleware,
    },
    names,
    quota::apply_quota_and_ratelimit_headers,
    state::AppState,
};

/// Computes the effective head/router request and SSE first-token timeout (`L203.F(5)`).
///
/// Single-node servers retain `base` (`120s` default) verbatim. When distributed layer-range
/// worker peers or `[placement].worker_request_timeout_secs` are configured, scales using
/// [`flm_engine::device::layer_range::compute_layer_range_request_timeout`] so dense multi-phone
/// prefill (`64L`, `13p`) does not cancel at `120s` inside the head SSE worker or Axum router.
#[must_use]
pub(crate) fn compute_effective_request_timeout(
    placement: &flm_config::placement::PlacementConfig,
    base: std::time::Duration,
) -> std::time::Duration {
    let worker_peers = placement
        .peers
        .iter()
        .filter(|peer| peer.roles.layer_range_worker && peer.layer_range.is_some())
        .count();
    if worker_peers == 0 && placement.worker_request_timeout_secs.is_none() {
        return base;
    }
    let peer_max_end = placement
        .peers
        .iter()
        .filter_map(|peer| peer.layer_range.map(|spec| spec.end))
        .fold(0usize, usize::max);
    let local_end = placement.layer_range.map_or(0, |spec| spec.end);
    let total_layers = peer_max_end.max(local_end);
    let scaled = flm_engine::device::layer_range::compute_layer_range_request_timeout(
        worker_peers,
        total_layers,
        flm_engine::device::layer_range::LAYER_RANGE_PREFILL_TOKEN_CAP,
        placement.worker_request_timeout_secs,
        true,
    );
    scaled.max(base)
}

/// Convenience wrapper reading `placement` and `config.request_timeout` from [`AppState`].
#[must_use]
pub(crate) fn effective_request_timeout(state: &AppState) -> std::time::Duration {
    compute_effective_request_timeout(&state.placement, state.config.request_timeout)
}

async fn fallback_handler(uri: Uri) -> ApiError {
    ApiError::not_found(format!(
        "{}: '{}'",
        names::MSG_ENDPOINT_NOT_FOUND,
        uri.path()
    ))
}

/// Handle `GET /v1/chat/completions` for SSE stream resumption via `Last-Event-ID` (`L104.C.1`, `SEC-19`).
async fn handle_get_chat_completions_resume(
    State(state): State<Arc<AppState>>,
    client_ext: Option<Extension<AuthenticatedClient>>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if let Some(Extension(ref auth_client)) = client_ext
        && let Ok(ring) = state.key_ring()
        && let Some(key) = ring.find_by_client(auth_client)
    {
        let mut guard = state
            .quota_tracker
            .reserve_budget(key, 1, 0)
            .map_err(crate::quota::QuotaViolation::into_api_error)?;
        let usage = guard.commit_actual(0);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "verified resume budget on GET /v1/chat/completions"
        );
    }
    if crate::api::chat_stream::has_resume_headers(&headers) {
        if let Some(res) = try_resume_from_headers_checked(&headers, &state, client_ext.as_ref())? {
            return Ok(res);
        }
        return Err(ApiError::replay_stream_expired(
            "Requested SSE replay stream has expired, never existed, or is outside caller scope",
        ));
    }
    Err(ApiError::bad_request(
        "Missing or unauthorized Last-Event-ID header for GET /v1/chat/completions stream resumption",
    ))
}

/// Handle `POST /v1/chat/completions` with `Last-Event-ID` / `x-flm-resume-completion-id` fast-path replay and upfront token budget reservation (`L104.C.1`, `L137.F.2`, `SEC-19`).
async fn handle_post_chat_completions_with_replay(
    State(state): State<Arc<AppState>>,
    client_ext: Option<Extension<AuthenticatedClient>>,
    headers: HeaderMap,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if crate::api::chat_stream::has_resume_headers(&headers) {
        if let Some(Extension(ref auth_client)) = client_ext
            && let Ok(ring) = state.key_ring()
            && let Some(key) = ring.find_by_client(auth_client)
        {
            let mut guard = state
                .quota_tracker
                .reserve_budget(key, 1, 0)
                .map_err(crate::quota::QuotaViolation::into_api_error)?;
            let usage = guard.commit_actual(0);
            tracing::trace!(
                requests_last_minute = usage.requests_last_minute,
                "verified resume budget on POST /v1/chat/completions"
            );
        }
        if let Some(res) = try_resume_from_headers_checked(&headers, &state, client_ext.as_ref())? {
            return Ok(res);
        }
        if state.config.cluster_peers.is_empty() {
            return Err(ApiError::replay_stream_expired(
                "Requested SSE replay stream has expired, never existed, or is outside caller scope",
            ));
        }
    }

    Box::pin(handle_chat_completions(
        State(state),
        client_ext,
        headers,
        Json(request),
    ))
    .await
}

/// Middleware enriching both `200 OK` and `429 Too Many Requests` responses with standard
/// `x-ratelimit-*`, `x-flm-quota-*`, `Retry-After`, and `retry-after-ms` headers (`L104.C.1`).
async fn quota_and_ratelimit_headers_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let auth_client = req.extensions().get::<AuthenticatedClient>().cloned();
    let mut response = next.run(req).await;
    if let Some(ref client) = auth_client
        && let Ok(ring) = state.key_ring()
        && let Some(key) = ring.find_by_client(client)
    {
        let is_rate_limited = response.status() == StatusCode::TOO_MANY_REQUESTS;
        let usage = state.quota_tracker.usage_for_key(key);
        let retry_after_secs = is_rate_limited.then_some(1);
        apply_quota_and_ratelimit_headers(response.headers_mut(), key, &usage, retry_after_secs);
    }
    response
}

pub use crate::api::audio::{
    AudioSpeechRequest, DecodedAudioTranscriptionInput, RiffWavPcm16Header,
};

fn exempt_health_routes() -> Router<Arc<AppState>> {
    Router::new()
        .route(names::PATH_HEALTH, get(handle_health))
        .route(names::PATH_HEALTHZ, get(handle_health))
        .route(names::PATH_READYZ, get(handle_readyz))
        .route(names::PATH_ROOT, get(handle_health))
}

fn register_system_and_health_routes(router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
    router
        .route(names::PATH_V1_STATUS, get(handle_status))
        .route(names::PATH_WS_V1_CHAT, get(handle_ws_chat))
        .route(names::PATH_METRICS, get(handle_metrics))
        .route(names::PATH_V1_FLM_CAPABILITIES, get(handle_capabilities))
        .route(names::PATH_V1_FLM_QUOTAS, get(handle_quotas))
        .route(names::PATH_V1_FLM_STATS, get(handle_stats))
        .route(
            names::PATH_V1_FLM_CLUSTER_PEERS,
            get(crate::cluster_pool::handle_cluster_peers),
        )
}

fn register_model_and_tier_routes(router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
    router
        .route(names::PATH_V1_MODELS, get(handle_get_models))
        .route(names::PATH_MODELS, get(handle_get_models))
        .route(names::PATH_V1_MODELS_PULL, post(handle_post_model_pull))
        .route(
            names::PATH_MODELS_LOAD,
            post(crate::api::llamacpp::handle_models_load),
        )
        .route(
            names::PATH_V1_MODELS_LOAD,
            post(crate::api::llamacpp::handle_models_load),
        )
        .route(
            names::PATH_MODELS_UNLOAD,
            post(crate::api::llamacpp::handle_models_unload),
        )
        .route(
            names::PATH_V1_MODELS_UNLOAD,
            post(crate::api::llamacpp::handle_models_unload),
        )
        .route(
            names::PATH_MODELS_SSE,
            get(crate::api::llamacpp::handle_models_sse),
        )
        .route(
            names::PATH_V1_MODELS_SSE,
            get(crate::api::llamacpp::handle_models_sse),
        )
        .route(
            names::PATH_V1_STREAMS_LOOKUP,
            get(crate::api::llamacpp::handle_streams_lookup),
        )
        .route(
            names::PATH_V1_STREAM,
            get(crate::api::llamacpp::handle_streams_lookup),
        )
        .route(
            names::PATH_V1_CHAT_COMPLETIONS_CONTROL,
            post(crate::api::llamacpp::handle_chat_completions_control),
        )
        .route(
            names::PATH_CHAT_COMPLETIONS_CONTROL,
            post(crate::api::llamacpp::handle_chat_completions_control),
        )
        .route(
            "/v1/flm/models/probe-remote",
            post(crate::api::models::handle_probe_remote_model),
        )
        .route(
            "/v1/flm/models/add-remote",
            post(crate::api::models::handle_add_remote_catalogue_model),
        )
        .route(
            "/v1/flm/models/set-tier",
            post(crate::api::models::handle_set_active_tier_model),
        )
        .route(
            "/v1/flm/tiers/schedule-turn",
            post(crate::api::models::handle_schedule_turn_with_pre_agent),
        )
        .route(names::PATH_V1_MODELS_ID, get(handle_get_model_by_id))
        .route(names::PATH_MODELS_ID, get(handle_get_model_by_id))
        .route(
            names::PATH_V1_FLM_LAYER_RANGE_STREAM,
            get(crate::api::layer_range::handle_layer_range_stream),
        )
        .route(
            names::PATH_V1_FLM_LAYER_RANGE_RETURN,
            get(crate::api::layer_range::handle_layer_range_return),
        )
        .route(
            names::PATH_V1_FLM_STRATA_SHARD_STREAM,
            get(crate::api::strata_shard::handle_strata_shard_stream),
        )
        .route(
            names::PATH_V1_FLM_SHARDS_INVENTORY,
            get(crate::api::shard_peer::handle_shards_inventory),
        )
        .route(
            names::PATH_V1_FLM_SHARDS_RANGE,
            get(crate::api::shard_peer::handle_shards_range),
        )
        .route(
            names::PATH_V1_FLM_RECOMMENDATIONS,
            get(crate::api::flm::handle_recommendations),
        )
}

fn register_workspace_and_trajectory_routes(
    router: Router<Arc<AppState>>,
) -> Router<Arc<AppState>> {
    router
        .route(
            names::PATH_V1_FLM_CONVERSATION_MESSAGES,
            get(handle_get_trajectory_page),
        )
        .route(
            names::PATH_V1_FLM_CONVERSATION_MESSAGE,
            get(handle_get_trajectory_message),
        )
        .route(
            names::PATH_V1_FLM_CONVERSATION_FORK,
            post(crate::api::flm::handle_fork_conversation),
        )
        .route(
            names::PATH_V1_FLM_SESSION,
            get(handle_get_session_state).put(handle_put_session_state),
        )
        .route(
            "/v1/flm/workspace/roots",
            get(crate::api::flm::handle_workspace_roots),
        )
        .route(
            "/v1/flm/workspace/list_dir",
            post(crate::api::flm::handle_workspace_list_dir),
        )
        .route(
            "/v1/flm/workspace/read_file",
            post(crate::api::flm::handle_workspace_read_file),
        )
        .route(
            "/v1/flm/workspace/write_file",
            post(crate::api::flm::handle_workspace_write_file),
        )
        .route(
            "/v1/flm/scripts/run",
            post(crate::api::flm::handle_run_script),
        )
        .route(
            "/v1/flm/scripts/tasks",
            get(crate::api::flm::handle_list_scheduled_tasks),
        )
        .route(
            "/v1/flm/hub/search",
            get(crate::api::flm::handle_hub_search),
        )
        .route(
            names::PATH_V1_FLM_SLASH,
            post(crate::api::flm::handle_slash_command),
        )
}

fn register_inference_and_chat_routes(router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
    router
        .route(
            names::PATH_V1_CHAT_COMPLETIONS,
            post(handle_post_chat_completions_with_replay).get(handle_get_chat_completions_resume),
        )
        .route(
            names::PATH_CHAT_COMPLETIONS,
            post(handle_post_chat_completions_with_replay).get(handle_get_chat_completions_resume),
        )
        .route(
            "/v1/chat/completions/{id}",
            delete(handle_delete_chat_completion),
        )
        .route(
            "/chat/completions/{id}",
            delete(handle_delete_chat_completion),
        )
        .route(
            names::PATH_V1_COMPLETIONS,
            post(crate::api::completions::completions_handler),
        )
        .route(
            names::PATH_COMPLETIONS,
            post(crate::api::completions::completions_handler),
        )
        .route(
            names::PATH_V1_EMBEDDINGS,
            post(crate::api::embeddings::embeddings_handler),
        )
        .route(
            names::PATH_EMBEDDINGS,
            post(crate::api::embeddings::embeddings_handler),
        )
        .route(
            names::PATH_V1_LORA_LOAD,
            post(crate::api::lora::handle_load_lora),
        )
        .route(
            names::PATH_V1_LORA_UNLOAD,
            post(crate::api::lora::handle_unload_lora),
        )
        .route(
            names::PATH_V1_LORA_LIST,
            get(crate::api::lora::handle_list_lora),
        )
        .route("/v1/messages", post(crate::api::anthropic::handle_messages))
        .route("/messages", post(crate::api::anthropic::handle_messages))
        .route(
            "/v1/responses",
            post(crate::api::responses::handle_responses),
        )
        .route("/responses", post(crate::api::responses::handle_responses))
        .route(
            "/v1/responses/compact",
            post(crate::api::responses::handle_responses_compact),
        )
        .route(
            "/responses/compact",
            post(crate::api::responses::handle_responses_compact),
        )
}

fn register_audio_and_telemetry_routes(router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
    router
        .route(
            names::PATH_V1_TELEMETRY_FLIGHT_RECORDER,
            get(crate::api::telemetry::handle_flight_recorder)
                .delete(crate::api::telemetry::handle_clear_flight_recorder),
        )
        .route(
            "/v1/flm/telemetry/flight_recorder",
            get(crate::api::telemetry::handle_flight_recorder)
                .delete(crate::api::telemetry::handle_clear_flight_recorder),
        )
        .route(
            "/v1/audio/transcriptions",
            post(handle_audio_transcriptions),
        )
        .route("/audio/transcriptions", post(handle_audio_transcriptions))
        .route("/v1/audio/speech", post(handle_audio_speech))
        .route("/audio/speech", post(handle_audio_speech))
        .route(
            names::PATH_V1_IMAGES_GENERATIONS,
            post(crate::api::images::handle_images_generations),
        )
        .route(
            names::PATH_IMAGES_GENERATIONS,
            post(crate::api::images::handle_images_generations),
        )
        .route(
            names::PATH_V1_IMAGES_EDITS,
            post(crate::api::images::handle_images_edits),
        )
        .route(
            names::PATH_IMAGES_EDITS,
            post(crate::api::images::handle_images_edits),
        )
}

fn register_core_routes(router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
    register_audio_and_telemetry_routes(register_inference_and_chat_routes(
        register_workspace_and_trajectory_routes(register_model_and_tier_routes(
            register_system_and_health_routes(router),
        )),
    ))
}

fn register_compat_routes(router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
    use crate::api::ollama;
    router
        .route(
            names::PATH_API_TAGS,
            get(handle_ollama_tags).head(ollama::handle_head_tags),
        )
        .route(names::PATH_API_CREATE, post(ollama::handle_create))
        .route(names::PATH_API_COPY, post(ollama::handle_copy))
        .route(
            names::PATH_API_DELETE,
            delete(ollama::handle_delete).post(ollama::handle_delete),
        )
        .route(names::PATH_API_SHOW, post(handle_ollama_show))
        .route(names::PATH_API_CHAT, post(handle_ollama_chat))
        .route(names::PATH_API_GENERATE, post(handle_ollama_generate))
        .route(
            names::PATH_API_VERSION,
            get(handle_ollama_version).head(ollama::handle_head_version),
        )
        .route(names::PATH_API_PULL, post(handle_ollama_pull))
        .route(names::PATH_API_PS, get(ollama::handle_ps))
        .route(names::PATH_API_EMBED, post(ollama::handle_embed))
        .route(names::PATH_API_EMBEDDINGS, post(ollama::handle_embed))
        .route(
            names::PATH_API_EXPERIMENTAL_WEB_SEARCH,
            post(ollama::handle_experimental_web_search),
        )
        .route(
            names::PATH_API_EXPERIMENTAL_WEB_FETCH,
            post(ollama::handle_experimental_web_fetch),
        )
        .route(names::PATH_PROPS, get(handle_props))
        .route(names::PATH_TOKENIZE, post(handle_tokenize))
        .route(names::PATH_DETOKENIZE, post(handle_detokenize))
        .route(names::PATH_COMPLETION, post(handle_completion))
        .route(names::PATH_SLOTS, get(handle_slots))
        .route(names::PATH_SLOTS_ID, post(handle_slot_action))
        .route(names::PATH_V1_RERANK, post(handle_rerank))
        .route(names::PATH_V1_RERANKING, post(handle_rerank))
        .route(names::PATH_RERANK, post(handle_rerank))
        .route(names::PATH_RERANKING, post(handle_rerank))
        .route(names::PATH_INFILL, post(handle_infill))
        .route(names::PATH_V1_INFILL, post(handle_infill))
        .route(names::PATH_APPLY_TEMPLATE, post(handle_apply_template))
        .route(
            names::PATH_V1_CHAT_COMPLETIONS_INPUT_TOKENS,
            post(handle_chat_completions_input_tokens),
        )
        .route(
            names::PATH_CHAT_COMPLETIONS_INPUT_TOKENS,
            post(handle_chat_completions_input_tokens),
        )
        .route(
            names::PATH_V1_RESPONSES_INPUT_TOKENS,
            post(handle_responses_input_tokens),
        )
        .route(
            names::PATH_RESPONSES_INPUT_TOKENS,
            post(handle_responses_input_tokens),
        )
        .route(
            names::PATH_V1_MESSAGES_COUNT_TOKENS,
            post(handle_messages_count_tokens),
        )
        .route(
            names::PATH_MESSAGES_COUNT_TOKENS,
            post(handle_messages_count_tokens),
        )
        .route(
            names::PATH_LORA_ADAPTERS,
            get(handle_get_lora_adapters).post(handle_post_lora_adapters),
        )
}

#[derive(Debug)]
struct RingWsRouterGuard(tokio::sync::watch::Sender<bool>);

impl Drop for RingWsRouterGuard {
    fn drop(&mut self) {
        if let Err(err) = self.0.send(true) {
            tracing::trace!(error = %err, "no active ring WS listeners on router drop");
        }
    }
}

/// Construct the primary [`Router`] configured with routes, state, and middlewares.
pub fn build_router(state: Arc<AppState>) -> Router {
    use axum::middleware::{from_fn, from_fn_with_state};
    let ring_ws_guard = Arc::new(RingWsRouterGuard(state.ring_ws_shutdown.clone()));
    let auth_layer = from_fn_with_state(Arc::clone(&state), auth_middleware);
    let quota_headers_layer =
        from_fn_with_state(Arc::clone(&state), quota_and_ratelimit_headers_middleware);
    let ratelimit_layer =
        from_fn_with_state(Arc::clone(&state), ratelimit_and_admission_middleware);
    let header_limits = from_fn_with_state(Arc::clone(&state), header_limits_middleware);
    let http_gzip_layer = from_fn_with_state(Arc::clone(&state), http_gzip_middleware);
    let write_timeout_layer = from_fn_with_state(Arc::clone(&state), write_timeout_middleware);
    let inference_log_layer = from_fn_with_state(
        Arc::clone(&state),
        crate::middleware::logging::inference_request_logging_middleware,
    );
    let ollama_error_layer = from_fn(crate::api::ollama::ollama_flat_error_middleware);
    let layer_range_forward_timeout_secs = state
        .placement
        .worker_request_timeout_secs
        .unwrap_or(flm_engine::device::layer_range::LAYER_RANGE_AUTO_MAX_TIMEOUT_SECS)
        .max(state.config.request_timeout.as_secs());
    let layer_range_timeout_layer = tower_http::timeout::TimeoutLayer::with_status_code(
        StatusCode::REQUEST_TIMEOUT,
        std::time::Duration::from_secs(layer_range_forward_timeout_secs),
    );
    let layer_range_forward_routes = Router::new()
        .route(
            names::PATH_V1_FLM_LAYER_RANGE_FORWARD,
            post(crate::api::layer_range::handle_layer_range_forward),
        )
        .route(
            names::PATH_V1_FLM_STRATA_SHARD_FORWARD,
            post(crate::api::strata_shard::handle_strata_shard_forward),
        )
        .layer(inference_log_layer.clone())
        .layer(ratelimit_layer.clone())
        .layer(quota_headers_layer.clone())
        .layer(auth_layer.clone())
        .layer(body_limit_layer(&state.config))
        .layer(http_gzip_layer.clone())
        .layer(header_limits.clone())
        .layer(write_timeout_layer.clone())
        .layer(layer_range_timeout_layer);
    let router = register_compat_routes(register_core_routes(Router::new()))
        .merge(crate::api::mesh_tunnel::mesh_tunnel_routes())
        .merge(crate::api::mcp::mcp_routes())
        .merge(crate::api::ide_context::state_scoped_ide_context_router())
        .layer(inference_log_layer)
        .merge(crate::api::webhooks::webhook_routes())
        .layer(ratelimit_layer)
        .layer(quota_headers_layer)
        .layer(auth_layer)
        .merge(exempt_health_routes())
        .fallback(fallback_handler)
        .layer(body_limit_layer(&state.config))
        .layer(http_gzip_layer)
        .layer(header_limits)
        .layer(ollama_error_layer)
        .layer(write_timeout_layer)
        .layer(tower_http::timeout::TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            effective_request_timeout(&state),
        ));
    router
        .merge(layer_range_forward_routes)
        .layer(cors_layer(&state.config))
        .layer(trace_layer())
        .layer(propagate_request_id_layer())
        .layer(set_request_id_layer())
        .layer(Extension(ring_ws_guard))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use flm_config::placement::{
        ClusterPeerConfig, ClusterPeerRoles, LayerRangeSpec, PlacementConfig,
    };

    use super::compute_effective_request_timeout;

    #[test]
    fn test_effective_request_timeout_scales_for_distributed_layer_range_head() {
        let base = Duration::from_secs(120);
        let single_node = PlacementConfig::default();
        assert_eq!(compute_effective_request_timeout(&single_node, base), base);

        let mut ring_64l = PlacementConfig {
            layer_range: Some(LayerRangeSpec { start: 0, end: 1 }),
            ..PlacementConfig::default()
        };
        for idx in 0..12 {
            ring_64l.peers.push(ClusterPeerConfig {
                name: format!("phone-{idx:02}"),
                url: format!("http://127.0.0.1:{}", 18221 + idx),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles {
                    layer_range_worker: true,
                    ..ClusterPeerRoles::default()
                },
                layer_range: Some(LayerRangeSpec {
                    start: 1 + idx * 5,
                    end: if idx == 11 { 64 } else { 6 + idx * 5 },
                }),
            });
        }
        assert!(
            compute_effective_request_timeout(&ring_64l, base) >= Duration::from_secs(1_000),
            "64L 13p ring must expand head/SSE timeout above 1000s"
        );

        let override_cfg = PlacementConfig {
            worker_request_timeout_secs: Some(900),
            ..PlacementConfig::default()
        };
        assert_eq!(
            compute_effective_request_timeout(&override_cfg, base),
            Duration::from_mins(15)
        );
    }
}

//! `POST /v1/flm/strata-shard/forward`: worker endpoint and ring-chaining server adapter for
//! distributed 1..=64-phone `qwen4exp` / `Strata` Latent Sparse MoE serving.

#![forbid(unsafe_code)]

pub mod pipeline;
mod replica;
mod speculative;
mod stream;
mod stream_client;
mod transport;
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
mod wavefront;
mod worker;

use std::{collections::HashSet, sync::Arc, time::Duration};

use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
};
use flm_common::{Error, GenerationConfig};
use flm_config::placement::{DEFAULT_MAX_WORKER_SESSIONS, WireActivationDType};
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
    HEADER_END_LAYER, HEADER_FLM_RING_HOPS, HEADER_SEQ_POS, HEADER_START_LAYER, RingHopSpec,
};
use flm_model::strata::forward::StrataShardBatchPacket;
use flm_tokenizer::Tokenizer;
pub use pipeline::{
    STRATA_PIPELINE_ADAPTER_NAME, StrataPipelineBackend, StrataPipelineOptions,
    build_strata_pipeline_backend,
};
pub use speculative::StrataSpeculativeStats;
pub use stream::handle_strata_shard_stream;
pub use transport::StrataRemoteShardError;
#[cfg(feature = "client")]
pub use transport::compute_strata_ring_timeout;
pub use worker::StrataLayerRangeWorker;
pub(crate) use worker::StrataModelHandle;

pub use crate::api::layer_range::{HEADER_FLM_RING_DEPTH, MAX_RING_HOPS};
use crate::{
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
        StreamGenerationOptions,
    },
    error::ApiError,
    names,
    state::AppState,
};

/// Default maximum concurrent session KV/GDN/PLE state slots retained per Strata phone worker.
pub const DEFAULT_STRATA_WORKER_SESSIONS: usize = DEFAULT_MAX_WORKER_SESSIONS;
/// Diagnostic phrase emitted when a cold worker session receives `start_pos > 0`.
pub const STRATA_COLD_SESSION_DIAGNOSTIC: &str = "exceeds the worker sequence position";
/// Error text returned when the server was not started with a Strata layer range.
pub const MSG_STRATA_SHARD_NOT_SERVED: &str = "This server does not serve a Strata shard; start it with `flm serve <strata_pack> --layers a..b`";
/// Error text returned when the request body MIME type is not `application/octet-stream`.
pub const MSG_STRATA_SHARD_CONTENT_TYPE: &str =
    "strata-shard activations must be sent as application/octet-stream";
/// Error text returned when a required header is absent.
pub const MSG_STRATA_SHARD_HEADER_MISSING: &str = "required header is missing";
/// Maximum batch size (`K + 1 <= 16`) capturing per-token speculative rollback snapshots on Strata workers.
pub const MAX_STRATA_SPECULATIVE_BATCH: usize = 16;

/// Parses a Strata shard wire activation dtype token (`f32`, `bf16`, or `q8_0`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] if `raw` is not one of `f32`, `bf16`, or `q8_0`.
pub fn parse_strata_activation_dtype(raw: &str) -> flm_common::Result<ActivationDType> {
    validate_strata_activation_dtype(ActivationDType::parse(raw)?)
}

/// Validates that `dtype` is natively supported by [`StrataShardBatchPacket`] wire encoding.
///
/// # Errors
/// Returns [`Error::InvalidDType`] when `dtype` is [`ActivationDType::F16`].
pub fn validate_strata_activation_dtype(
    dtype: ActivationDType,
) -> flm_common::Result<ActivationDType> {
    match dtype {
        ActivationDType::F32 | ActivationDType::Bf16 | ActivationDType::Q8_0 => Ok(dtype),
        ActivationDType::F16 => Err(Error::InvalidDType(
            "Strata shard wire framing supports 'f32', 'bf16', or 'q8_0' (got 'f16')".to_owned(),
        )),
    }
}

/// Resolves a [`WireActivationDType`] into a concrete Strata [`ActivationDType`] for `remote_hops`.
#[must_use]
pub const fn resolve_strata_wire_dtype(
    dtype: WireActivationDType,
    remote_hops: usize,
) -> ActivationDType {
    wire_to_strata_dtype(dtype.resolve_for_hop_count(remote_hops))
}

/// Resolves a [`WireActivationDType`] using both `remote_hops` and `activation_elems`.
#[must_use]
pub const fn resolve_strata_wire_dtype_for_payload(
    dtype: WireActivationDType,
    remote_hops: usize,
    activation_elems: usize,
) -> ActivationDType {
    wire_to_strata_dtype(dtype.resolve_for_payload(remote_hops, activation_elems))
}

const fn wire_to_strata_dtype(resolved: WireActivationDType) -> ActivationDType {
    match resolved {
        WireActivationDType::Auto | WireActivationDType::F32 => ActivationDType::F32,
        WireActivationDType::Bf16 | WireActivationDType::F16 => ActivationDType::Bf16,
        WireActivationDType::Q8_0 => ActivationDType::Q8_0,
    }
}

/// Serializes `packet` into its binary `STSB` wire frame using `dtype` (`f32`, `bf16`, or `q8_0`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported dtypes or [`Error::InvalidShape`] on invalid shape.
pub fn encode_strata_batch_packet(
    packet: &StrataShardBatchPacket,
    dtype: ActivationDType,
) -> flm_common::Result<Vec<u8>> {
    match validate_strata_activation_dtype(dtype)? {
        ActivationDType::F32 => packet.encode_wire_f32(),
        ActivationDType::Bf16 => packet.encode_wire_bf16(),
        ActivationDType::Q8_0 => packet.encode_wire_q8_0(),
        ActivationDType::F16 => Err(Error::InvalidDType(
            "Strata shard wire framing does not support f16".to_owned(),
        )),
    }
}

fn header_str<'h>(headers: &'h HeaderMap, name: &'static str) -> Result<&'h str, ApiError> {
    headers
        .get(name)
        .ok_or_else(|| ApiError::invalid_parameter(name, MSG_STRATA_SHARD_HEADER_MISSING))?
        .to_str()
        .map_err(|err| ApiError::invalid_parameter(name, err.to_string()))
}

fn header_usize(headers: &HeaderMap, name: &'static str) -> Result<usize, ApiError> {
    header_str(headers, name)?
        .trim()
        .parse::<usize>()
        .map_err(|err| ApiError::invalid_parameter(name, err.to_string()))
}

pub(super) fn strata_error_to_api(err: &Error) -> ApiError {
    match err {
        Error::InvalidShape(msg) | Error::InvalidArgument(msg) | Error::InvalidDType(msg) => {
            ApiError::bad_request(msg.clone())
        }
        other => ApiError::internal(other.to_string(), names::ERROR_TYPE_INFERENCE),
    }
}

fn parse_ring_depth(headers: &HeaderMap) -> Result<usize, ApiError> {
    let Some(val) = headers.get(HEADER_FLM_RING_DEPTH) else {
        return Ok(0);
    };
    let depth = val
        .to_str()
        .map_err(|err| ApiError::invalid_parameter(HEADER_FLM_RING_DEPTH, err.to_string()))?
        .trim()
        .parse::<usize>()
        .map_err(|err| ApiError::invalid_parameter(HEADER_FLM_RING_DEPTH, err.to_string()))?;
    if depth >= MAX_RING_HOPS {
        return Err(ApiError::forbidden(format!(
            "ring hop depth ({depth}) reached or exceeded maximum allowed ({MAX_RING_HOPS})"
        )));
    }
    Ok(depth)
}

fn parse_and_authorize_ring_hops(
    state: &AppState,
    headers: &HeaderMap,
    incoming_depth: usize,
    local_end_layer: usize,
) -> Result<Vec<RingHopSpec>, ApiError> {
    let Some(raw_hdr) = headers.get(HEADER_FLM_RING_HOPS) else {
        return Ok(Vec::new());
    };
    let trimmed = raw_hdr
        .to_str()
        .map_err(|err| ApiError::invalid_parameter(HEADER_FLM_RING_HOPS, err.to_string()))?
        .trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let hops = serde_json::from_str::<Vec<RingHopSpec>>(trimmed)
        .map_err(|err| ApiError::invalid_parameter(HEADER_FLM_RING_HOPS, err.to_string()))?;
    authorize_strata_downstream_hops(state, &hops, incoming_depth, local_end_layer)?;
    Ok(hops)
}

pub(super) fn authorize_strata_downstream_hops(
    state: &AppState,
    hops: &[RingHopSpec],
    incoming_depth: usize,
    local_end_layer: usize,
) -> Result<(), ApiError> {
    if hops.len() > MAX_RING_HOPS {
        return Err(ApiError::invalid_parameter(
            HEADER_FLM_RING_HOPS,
            format!(
                "ring hop count ({}) exceeds maximum ({MAX_RING_HOPS})",
                hops.len()
            ),
        ));
    }
    if incoming_depth.saturating_add(hops.len()) > MAX_RING_HOPS {
        return Err(ApiError::forbidden(format!(
            "ring hop depth ({incoming_depth}) + downstream hops ({}) exceeds maximum ({MAX_RING_HOPS})",
            hops.len()
        )));
    }

    let mut seen_origins = HashSet::with_capacity(hops.len().saturating_add(1));
    if state.config.port != 0 {
        let scheme = if state.config.tls_cert.is_some() {
            names::SCHEME_HTTPS
        } else {
            names::SCHEME_HTTP
        };
        let self_host = state
            .config
            .host
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or_else(|| state.config.host.trim())
            .to_ascii_lowercase();
        seen_origins.insert((scheme.to_owned(), self_host, state.config.port));
    }

    let mut expected_start = local_end_layer;
    for (hop_idx, hop) in hops.iter().enumerate() {
        let lower = hop.endpoint.trim().to_ascii_lowercase();
        let has_scheme =
            lower.starts_with(names::PREFIX_HTTP) || lower.starts_with(names::PREFIX_HTTPS);
        let has_host = crate::config::extract_host_from_url(hop.endpoint.trim())
            .is_some_and(|h| !h.is_empty());
        if !has_scheme || !has_host {
            return Err(ApiError::invalid_parameter(
                HEADER_FLM_RING_HOPS,
                format!("invalid ring hop endpoint '{}'", hop.endpoint),
            ));
        }
        validate_strata_activation_dtype(hop.dtype)
            .map_err(|err| ApiError::invalid_parameter(HEADER_FLM_RING_HOPS, err.to_string()))?;
        if hop.start_layer != expected_start || hop.start_layer >= hop.end_layer {
            return Err(ApiError::invalid_parameter(
                HEADER_FLM_RING_HOPS,
                format!(
                    "non-contiguous ring hop [{}, {}) at index {hop_idx}; expected start_layer={expected_start}",
                    hop.start_layer, hop.end_layer
                ),
            ));
        }
        expected_start = hop.end_layer;
        let origin = crate::cluster_tls::canonical_peer_origin(&hop.endpoint).ok_or_else(|| {
            ApiError::invalid_parameter(HEADER_FLM_RING_HOPS, format!("bad URL '{}'", hop.endpoint))
        })?;
        if !seen_origins.insert(origin) {
            return Err(ApiError::bad_request(format!(
                "duplicate or cyclic ring hop origin in {HEADER_FLM_RING_HOPS}: '{}'",
                hop.endpoint
            )));
        }
        if hop_idx == 0
            && !state
                .cluster_pool
                .is_configured_peer_endpoint(&hop.endpoint)
        {
            return Err(ApiError::forbidden(format!(
                "ring hop '{}' is not registered in [placement.peers]",
                hop.endpoint
            )));
        }
    }
    Ok(())
}

fn encode_strata_http_response(
    packet: &StrataShardBatchPacket,
    dtype: ActivationDType,
    start_layer: usize,
    end_layer: usize,
    incoming_depth: usize,
) -> Result<Response, ApiError> {
    let body = encode_strata_batch_packet(packet, dtype).map_err(|e| strata_error_to_api(&e))?;
    let mut response = (StatusCode::OK, body).into_response();
    let h = response.headers_mut();
    h.insert(
        CONTENT_TYPE,
        HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
    );
    h.insert(
        HEADER_ACTIVATION_DTYPE,
        HeaderValue::from_static(dtype.as_str()),
    );
    h.insert(HEADER_START_LAYER, HeaderValue::from(start_layer));
    h.insert(HEADER_END_LAYER, HeaderValue::from(end_layer));
    h.insert(HEADER_BATCH_TOKENS, HeaderValue::from(packet.batch_tokens));
    h.insert(HEADER_SEQ_POS, HeaderValue::from(packet.start_pos));
    h.insert(HEADER_FLM_RING_DEPTH, HeaderValue::from(incoming_depth));
    Ok(response)
}

/// Handle `POST /v1/flm/strata-shard/forward`.
///
/// # Errors
/// Returns `501` when no Strata shard worker is attached, `400` on malformed headers/wire frames,
/// `403` on ring-depth or unconfigured-peer violations, and `500` on execution/transport failure.
pub async fn handle_strata_shard_forward(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let session_id = crate::api::chat::extract_validated_session_id_header(&headers)?;
    let Some(worker) = state.backend.strata_layer_range_worker() else {
        return Err(ApiError::not_implemented(MSG_STRATA_SHARD_NOT_SERVED));
    };
    let content_type = header_str(&headers, names::HEADER_CONTENT_TYPE)?;
    if !content_type
        .trim()
        .to_ascii_lowercase()
        .starts_with(CONTENT_TYPE_OCTET_STREAM)
    {
        return Err(ApiError::bad_request(format!(
            "{MSG_STRATA_SHARD_CONTENT_TYPE} (got '{content_type}')"
        )));
    }

    let incoming_depth = parse_ring_depth(&headers)?;
    let start_layer = header_usize(&headers, HEADER_START_LAYER)?;
    let end_layer = header_usize(&headers, HEADER_END_LAYER)?;
    if start_layer >= end_layer {
        return Err(ApiError::invalid_parameter(
            HEADER_END_LAYER,
            format!("end_layer ({end_layer}) must be greater than start_layer ({start_layer})"),
        ));
    }
    let req_dtype =
        parse_strata_activation_dtype(header_str(&headers, HEADER_ACTIVATION_DTYPE)?)
            .map_err(|err| ApiError::invalid_parameter(HEADER_ACTIVATION_DTYPE, err.to_string()))?;

    let packet = StrataShardBatchPacket::decode_wire(&body).map_err(|e| strata_error_to_api(&e))?;
    let batch_tokens = packet.batch_tokens.max(1);
    let client_ref = client.as_ref().map(|axum::Extension(c)| c);
    let (_max_tokens, mut budget_reservation) =
        state.authorize_and_reserve_model_quota(client_ref, None, batch_tokens, 0)?;

    let downstream_hops =
        parse_and_authorize_ring_hops(&state, &headers, incoming_depth, end_layer)?;
    let response_dtype = downstream_hops
        .last()
        .map_or(req_dtype, |last_hop| last_hop.dtype);

    let local_packet = worker
        .forward_batch_async(session_id.clone(), start_layer..end_layer, packet)
        .await
        .map_err(|err| strata_error_to_api(&err))?;

    let (final_packet, final_end_layer) =
        if let Some((next_hop, remaining_hops)) = downstream_hops.split_first() {
            #[cfg(feature = "client")]
            {
                transport::forward_downstream_strata_hop(
                    &state,
                    next_hop,
                    &local_packet,
                    session_id.as_deref(),
                    remaining_hops,
                    incoming_depth.saturating_add(1),
                )
                .await?
            }
            #[cfg(not(feature = "client"))]
            {
                tracing::debug!(
                    endpoint = %next_hop.endpoint,
                    remaining = remaining_hops.len(),
                    "strata ring forwarding requested without client feature"
                );
                return Err(ApiError::not_implemented(
                    "strata ring hop forwarding requires flm-serve 'client' feature",
                ));
            }
        } else {
            (local_packet, end_layer)
        };

    if let Some(ref mut reservation) = budget_reservation {
        let usage = reservation.commit_actual(batch_tokens as u64);
        tracing::trace!(
            rpm = usage.requests_last_minute,
            "committed strata-shard quota"
        );
    }

    encode_strata_http_response(
        &final_packet,
        response_dtype,
        start_layer,
        final_end_layer,
        incoming_depth,
    )
}

/// Decorates an [`InferenceBackend`] with an active [`StrataLayerRangeWorker`] for
/// `POST /v1/flm/strata-shard/forward` and `GET /v1/flm/capabilities`.
#[derive(Debug)]
pub struct StrataShardServingBackend {
    inner: Arc<dyn InferenceBackend>,
    worker: Arc<StrataLayerRangeWorker>,
}

impl StrataShardServingBackend {
    /// Wraps `inner` with `worker` for `flm serve <strata_pack> --layers a..b`.
    #[must_use]
    pub fn new(inner: Arc<dyn InferenceBackend>, worker: Arc<StrataLayerRangeWorker>) -> Self {
        Self { inner, worker }
    }

    /// Underlying [`StrataLayerRangeWorker`].
    #[must_use]
    pub const fn worker(&self) -> &Arc<StrataLayerRangeWorker> {
        &self.worker
    }
}

impl InferenceBackend for StrataShardServingBackend {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }
    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        self.inner.chat_template_style()
    }
    fn template_caps(
        &self,
    ) -> Result<flm_tokenizer::chat_template::TemplateCaps, ChatTemplateStyleError> {
        self.inner.template_caps()
    }
    fn model_descriptor(&self) -> ModelDescriptor {
        self.inner.model_descriptor()
    }
    fn tokenizer(&self) -> Option<Arc<dyn Tokenizer>> {
        self.inner.tokenizer()
    }
    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        self.inner.encode(prompt, add_special)
    }
    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        self.inner.decode(tokens)
    }
    fn default_gen_config(&self) -> GenerationConfig {
        self.inner.default_gen_config()
    }
    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner
            .generate_stream(prompt, config, max_tokens, seed, greedy, callback)
    }
    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner.generate_stream_with_plan(prompt, opts, callback)
    }
    fn generate_stream_with_tools(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner
            .generate_stream_with_tools(prompt, opts, callback)
    }
    fn embed(&self, tokens: &[u32], dims: usize) -> Result<Vec<f32>, String> {
        self.inner.embed(tokens, dims)
    }
    fn is_encoder(&self) -> bool {
        self.inner.is_encoder()
    }
    fn score_cross_encoder(&self, pair_tokens: &[u32]) -> Result<Option<f32>, String> {
        self.inner.score_cross_encoder(pair_tokens)
    }
    fn has_constrained_decoding(&self) -> bool {
        self.inner.has_constrained_decoding()
    }
    fn supports_reasoning(&self) -> bool {
        self.inner.supports_reasoning()
    }
    fn supports_tools(&self) -> bool {
        self.inner.supports_tools()
    }
    fn max_context_length(&self) -> Option<usize> {
        self.inner.max_context_length()
    }
    fn quantization_method(&self) -> &str {
        self.inner.quantization_method()
    }
    fn adapter_name(&self) -> String {
        self.inner.adapter_name()
    }
    fn platform(&self) -> crate::api::tool_dto::Platform {
        self.inner.platform()
    }
    fn execution_path(&self) -> &'static str {
        self.inner.execution_path()
    }
    fn unified_memory(&self) -> bool {
        self.inner.unified_memory()
    }
    fn device_info(&self) -> crate::api::tool_dto::DeviceInfoReport {
        self.inner.device_info()
    }
    fn apply_serve_session_limits(&self, max_sessions: usize, session_idle_ttl: Duration) {
        self.inner
            .apply_serve_session_limits(max_sessions, session_idle_ttl);
    }
    fn queue_depth(&self) -> usize {
        self.inner.queue_depth()
    }
    fn strata_layer_range_worker(&self) -> Option<Arc<StrataLayerRangeWorker>> {
        Some(Arc::clone(&self.worker))
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn attach_direct_return_endpoint(
        &self,
        endpoint: flm_runtime::ring_stream::DirectReturnEndpoint,
    ) {
        self.inner.attach_direct_return_endpoint(endpoint);
    }
}

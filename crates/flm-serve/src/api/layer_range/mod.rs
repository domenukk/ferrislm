//! `POST /v1/flm/layer-range/forward`: the worker side of remote layer-range pipelining
//! (`docs/design/llama_cpp_parity.md` §2.7, `L148.B.1`).
//!
//! The request body is the raw little-endian `[batch_tokens, hidden_size]` residual activation
//! (`application/octet-stream`); its element type and shape travel in the typed headers defined
//! once in `flm_engine::device::layer_range` and shared with the client in
//! `flm_runtime::remote_layer_range`. The route is registered inside the authenticated router
//! (`crate::router::build_router`), so it sits behind the same bearer-token and bind-mode guard
//! as every other endpoint.
//!
//! A server only answers this route when its [`InferenceBackend`] exposes a
//! [`LayerRangeExecutor`]; [`LayerRangeServingBackend`] decorates any backend with one.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
};
use flm_common::GenerationConfig;
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
    HEADER_END_LAYER, HEADER_EXECUTED_DEVICE, HEADER_FLM_SPEC_SNAPSHOTS,
    HEADER_FLM_SPEC_SNAPSHOTS_ENABLED, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS, HEADER_START_LAYER,
    LayerRangeExecutor, LayerRangeWireHeader, RemoteLayerRangeRequest, RemoteLayerRangeResponse,
    layer_range::{HEADER_FLM_AUX_BYTES, LayerRangeAuxiliaryState, MAX_AUX_WIRE_BYTES},
};
use flm_tokenizer::Tokenizer;

use crate::{
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
        StreamGenerationOptions,
    },
    error::ApiError,
    names,
    state::AppState,
};

/// Maximum allowed downstream ring hops in a single `x-flm-ring-hops` header (`64`),
/// covering 20..64-phone rings (including 61-layer 1-layer-per-phone DeepSeek-V3/R1 deployments).
pub const MAX_RING_HOPS: usize = 64;

/// Monotonic hop-depth header propagated across `POST /v1/flm/layer-range/forward` (`B-08`).
pub const HEADER_FLM_RING_DEPTH: &str = "x-flm-ring-depth";

/// Error text when the server has no layer-range executor attached.
pub const MSG_LAYER_RANGE_NOT_SERVED: &str =
    "This server does not serve a layer range; start it with `flm serve --layers a..b`";
/// Error text when the request body is not `application/octet-stream`.
pub const MSG_LAYER_RANGE_CONTENT_TYPE: &str =
    "layer-range activations must be sent as application/octet-stream";
/// Error text when a required typed header is absent.
pub const MSG_LAYER_RANGE_HEADER_MISSING: &str = "required header is missing";

/// Parses the six typed activation headers into a [`LayerRangeWireHeader`].
///
/// # Errors
/// Returns [`ApiError::BadRequest`] (`invalid_parameter`) naming the first missing or
/// unparsable header.
pub fn parse_layer_range_headers(headers: &HeaderMap) -> Result<LayerRangeWireHeader, ApiError> {
    let dtype = ActivationDType::parse(header_str(headers, HEADER_ACTIVATION_DTYPE)?)
        .map_err(|e| ApiError::invalid_parameter(HEADER_ACTIVATION_DTYPE, e.to_string()))?;
    Ok(LayerRangeWireHeader {
        dtype,
        batch_tokens: header_usize(headers, HEADER_BATCH_TOKENS)?,
        hidden_size: header_usize(headers, HEADER_HIDDEN_SIZE)?,
        start_layer: header_usize(headers, HEADER_START_LAYER)?,
        end_layer: header_usize(headers, HEADER_END_LAYER)?,
        seq_pos: header_usize(headers, HEADER_SEQ_POS)?,
    })
}

pub(super) fn header_str<'h>(
    headers: &'h HeaderMap,
    name: &'static str,
) -> Result<&'h str, ApiError> {
    let value = headers
        .get(name)
        .ok_or_else(|| ApiError::invalid_parameter(name, MSG_LAYER_RANGE_HEADER_MISSING))?;
    value
        .to_str()
        .map_err(|e| ApiError::invalid_parameter(name, e.to_string()))
}

pub(super) fn header_usize(headers: &HeaderMap, name: &'static str) -> Result<usize, ApiError> {
    header_str(headers, name)?
        .trim()
        .parse::<usize>()
        .map_err(|e| ApiError::invalid_parameter(name, e.to_string()))
}

/// Maps an executor error onto the HTTP status: shape / argument / dtype problems are the
/// caller's fault (`400`), everything else is a server-side inference failure (`500`).
fn executor_error_to_api(err: &flm_common::Error) -> ApiError {
    match err {
        flm_common::Error::InvalidShape(msg)
        | flm_common::Error::InvalidArgument(msg)
        | flm_common::Error::InvalidDType(msg) => ApiError::bad_request(msg.clone()),
        other => ApiError::internal(other.to_string(), names::ERROR_TYPE_INFERENCE),
    }
}

/// Encodes `resp` (plus optional binary `FLMA` auxiliary trailer) with typed shape headers.
fn encode_layer_range_response_with_aux(
    resp: &RemoteLayerRangeResponse,
    aux: &LayerRangeAuxiliaryState,
    dtype: ActivationDType,
    batch_tokens: usize,
    hidden_size: usize,
) -> Result<Response, ApiError> {
    let mut body = Vec::new();
    dtype.encode(&resp.hidden_state, &mut body);
    let aux_len = if aux.is_empty() {
        0usize
    } else {
        let aux_bytes = aux
            .encode_wire(dtype)
            .map_err(|e| executor_error_to_api(&e))?;
        let len = aux_bytes.len();
        body.extend_from_slice(&aux_bytes);
        len
    };
    let mut response = (StatusCode::OK, body).into_response();
    let headers = response.headers_mut();
    headers.insert(
        CONTENT_TYPE,
        HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
    );
    headers.insert(
        HEADER_ACTIVATION_DTYPE,
        HeaderValue::from_static(dtype.as_str()),
    );
    headers.insert(HEADER_BATCH_TOKENS, HeaderValue::from(batch_tokens));
    headers.insert(HEADER_HIDDEN_SIZE, HeaderValue::from(hidden_size));
    headers.insert(HEADER_START_LAYER, HeaderValue::from(resp.start_layer));
    headers.insert(HEADER_END_LAYER, HeaderValue::from(resp.end_layer));
    headers.insert(HEADER_EXECUTED_DEVICE, HeaderValue::from(resp.device));
    if aux_len > 0 {
        headers.insert(HEADER_FLM_AUX_BYTES, HeaderValue::from(aux_len));
    }
    Ok(response)
}

fn decode_request_and_aux(
    headers: &HeaderMap,
    wire: &LayerRangeWireHeader,
    body: &[u8],
) -> Result<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState), ApiError> {
    let aux_len = match headers.get(HEADER_FLM_AUX_BYTES) {
        Some(_) => {
            let parsed = header_usize(headers, HEADER_FLM_AUX_BYTES)?;
            if parsed > MAX_AUX_WIRE_BYTES {
                return Err(ApiError::invalid_parameter(
                    HEADER_FLM_AUX_BYTES,
                    format!(
                        "auxiliary payload ({parsed} B) exceeds maximum ({MAX_AUX_WIRE_BYTES} B)"
                    ),
                ));
            }
            parsed
        }
        None => 0,
    };
    let act_len = wire.wire_byte_len();
    let expected = act_len.saturating_add(aux_len);
    if body.len() != expected {
        return Err(ApiError::bad_request(format!(
            "layer-range request body holds {} B, expected {act_len} activation + {aux_len} aux = {expected} B",
            body.len()
        )));
    }
    let (act_bytes, aux_bytes) = body.split_at(act_len);
    let req = wire
        .decode_request(act_bytes)
        .map_err(|e| executor_error_to_api(&e))?;
    let aux = if aux_len > 0 {
        LayerRangeAuxiliaryState::decode_wire(aux_bytes).map_err(|e| executor_error_to_api(&e))?
    } else {
        LayerRangeAuxiliaryState::default()
    };
    Ok((req, aux))
}

fn parse_optional_tokens_header(headers: &HeaderMap) -> Result<Option<Vec<u32>>, ApiError> {
    let Some(v) = headers.get(flm_engine::device::HEADER_FLM_TOKENS) else {
        return Ok(None);
    };
    let raw = v.to_str().map_err(|e| {
        ApiError::invalid_parameter(flm_engine::device::HEADER_FLM_TOKENS, e.to_string())
    })?;
    let mut parsed = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tok = trimmed.parse::<u32>().map_err(|e| {
            ApiError::invalid_parameter(flm_engine::device::HEADER_FLM_TOKENS, e.to_string())
        })?;
        parsed.push(tok);
    }
    Ok((!parsed.is_empty()).then_some(parsed))
}

const HEADER_SPEC_TRUE: &str = "true";
const HEADER_SPEC_FALSE: &str = "false";
const HEADER_SPEC_ZERO: &str = "0";

fn parse_optional_spec_snapshots_header(headers: &HeaderMap) -> Result<bool, ApiError> {
    let Some(v) = headers.get(HEADER_FLM_SPEC_SNAPSHOTS) else {
        return Ok(false);
    };
    let raw = v
        .to_str()
        .map_err(|e| ApiError::invalid_parameter(HEADER_FLM_SPEC_SNAPSHOTS, e.to_string()))?;
    match raw.trim() {
        HEADER_FLM_SPEC_SNAPSHOTS_ENABLED | HEADER_SPEC_TRUE => Ok(true),
        HEADER_SPEC_ZERO | HEADER_SPEC_FALSE | "" => Ok(false),
        other => Err(ApiError::invalid_parameter(
            HEADER_FLM_SPEC_SNAPSHOTS,
            format!("invalid boolean header value '{other}'"),
        )),
    }
}

pub mod control;
mod ring_forward;
pub(crate) mod ring_return;
mod ring_stream;

pub use control::{WorkerRingTelemetry, WorkerRingTelemetrySnapshot};
#[cfg(feature = "client")]
use ring_forward::forward_downstream_ring_hop_with_depth_and_aux;
use ring_forward::{
    parse_and_validate_ring_hops, parse_ring_depth_header, validate_configured_ring_hops,
};
pub use ring_return::handle_layer_range_return;
pub use ring_stream::handle_layer_range_stream;

/// Handle `POST /v1/flm/layer-range/forward`.
///
/// # Errors
/// Returns `501` when no layer range is served, `400` for a wrong content type, a missing or
/// malformed header, or a `hidden_size` / `batch_tokens` / body-length mismatch, and `500`
/// when the executor fails.
pub async fn handle_layer_range_forward(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let session_id = crate::api::chat::extract_validated_session_id_header(&headers)?;
    let Some(executor) = state.backend.layer_range_executor() else {
        return Err(ApiError::not_implemented(MSG_LAYER_RANGE_NOT_SERVED));
    };
    let content_type = header_str(&headers, names::HEADER_CONTENT_TYPE)?;
    if !content_type
        .trim()
        .to_ascii_lowercase()
        .starts_with(CONTENT_TYPE_OCTET_STREAM)
    {
        return Err(ApiError::bad_request(format!(
            "{MSG_LAYER_RANGE_CONTENT_TYPE} (got '{content_type}')"
        )));
    }
    let incoming_depth = parse_ring_depth_header(&headers)?;
    let wire = parse_layer_range_headers(&headers)?;
    let (mut req, in_aux) = decode_request_and_aux(&headers, &wire, &body)?;
    let client_ref = client.as_ref().map(|axum::Extension(c)| c);
    let (_max_tokens, mut budget_reservation) =
        state.authorize_and_reserve_model_quota(client_ref, None, req.batch_tokens.max(1), 0)?;

    req.session_id = session_id;
    req.tokens = parse_optional_tokens_header(&headers)?;
    req.capture_speculative_snapshots = parse_optional_spec_snapshots_header(&headers)?;
    let downstream_hops = parse_and_validate_ring_hops(&headers)?;
    validate_configured_ring_hops(&state, &downstream_hops, incoming_depth)?;

    let batch_tokens = req.batch_tokens;
    let hidden_size = req.hidden_size;
    let response_dtype = downstream_hops.last().map_or(wire.dtype, |last| last.dtype);
    let local_start = req.start_layer;
    let seq_pos = req.seq_pos;
    let session_id_clone = req.session_id.clone();
    let tokens_clone = req.tokens.clone();
    let capture_spec_clone = req.capture_speculative_snapshots;

    let local_executed = tokio::task::spawn_blocking(
        move || -> flm_common::Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
            executor.forward_layer_range_with_aux(&req, &in_aux)
        },
    )
    .await
    .map_err(|join_err| {
        ApiError::internal(
            format!("layer-range executor task failed: {join_err}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })?;
    let (local_resp, local_aux) = local_executed.map_err(|e| executor_error_to_api(&e))?;
    if let Err(nan_msg) = control::scan_hidden_amax_and_finiteness(
        &local_resp.hidden_state,
        local_start,
        local_resp.end_layer,
        seq_pos,
        hidden_size,
    ) {
        return Err(ApiError::internal(nan_msg, names::ERROR_TYPE_INFERENCE));
    }

    let (resp, resp_aux) = if let Some((next_hop, remaining_hops)) = downstream_hops.split_first() {
        let next_req = RemoteLayerRangeRequest {
            start_layer: next_hop.start_layer,
            end_layer: next_hop.end_layer,
            seq_pos,
            batch_tokens,
            hidden_size,
            hidden_state: local_resp.hidden_state,
            session_id: session_id_clone,
            tokens: tokens_clone,
            capture_speculative_snapshots: capture_spec_clone,
        };
        #[cfg(feature = "client")]
        {
            let (mut chain_resp, chain_aux) = forward_downstream_ring_hop_with_depth_and_aux(
                &state,
                next_hop,
                &next_req,
                &local_aux,
                remaining_hops,
                incoming_depth.saturating_add(1),
            )
            .await?;
            chain_resp.start_layer = local_start;
            (chain_resp, chain_aux)
        }
        #[cfg(not(feature = "client"))]
        {
            tracing::debug!(
                endpoint = %next_hop.endpoint,
                batch_tokens = next_req.batch_tokens,
                remaining_hops = remaining_hops.len(),
                has_aux = !local_aux.is_empty(),
                "ring hop forwarding requested without flm-serve client feature"
            );
            return Err(ApiError::not_implemented(
                "ring hop forwarding requires flm-serve 'client' feature",
            ));
        }
    } else {
        (local_resp, local_aux)
    };

    if let Some(ref mut reservation) = budget_reservation {
        let committed = reservation.commit_actual((batch_tokens.max(1)) as u64);
        tracing::trace!(
            requests_last_minute = committed.requests_last_minute,
            "committed layer-range forward quota usage"
        );
    }

    let mut http_resp = encode_layer_range_response_with_aux(
        &resp,
        &resp_aux,
        response_dtype,
        batch_tokens,
        hidden_size,
    )?;
    http_resp
        .headers_mut()
        .insert(HEADER_FLM_RING_DEPTH, HeaderValue::from(incoming_depth));
    Ok(http_resp)
}

/// Decorates an [`InferenceBackend`] with a served [`LayerRangeExecutor`].
///
/// The wrapped server answers `POST /v1/flm/layer-range/forward` while every other route keeps
/// the inner backend's behaviour. This is what `flm serve --layers a..b` installs.
#[derive(Debug)]
pub struct LayerRangeServingBackend {
    inner: Arc<dyn InferenceBackend>,
    executor: Arc<dyn LayerRangeExecutor>,
}

impl LayerRangeServingBackend {
    /// Wraps `inner` so it serves `executor`'s layer range.
    #[must_use]
    pub fn new(inner: Arc<dyn InferenceBackend>, executor: Arc<dyn LayerRangeExecutor>) -> Self {
        Self { inner, executor }
    }
}

impl InferenceBackend for LayerRangeServingBackend {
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

    fn last_cached_prefix_tokens(&self, session_id: Option<&str>) -> Option<usize> {
        self.inner.last_cached_prefix_tokens(session_id)
    }

    fn prepare_session_turn(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
    ) -> Result<Option<usize>, ApiError> {
        self.inner
            .prepare_session_turn(session_id, tenant_id, prompt)
    }

    fn prepare_session_turn_with_policy(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
        checkpoint_policy: crate::backend::SessionTurnCheckpointPolicy,
    ) -> Result<Option<usize>, ApiError> {
        self.inner.prepare_session_turn_with_policy(
            session_id,
            tenant_id,
            prompt,
            checkpoint_policy,
        )
    }

    fn cache_reuse_min_tokens(&self) -> usize {
        self.inner.cache_reuse_min_tokens()
    }

    fn set_cache_reuse_min_tokens(&self, min_tokens: usize) {
        self.inner.set_cache_reuse_min_tokens(min_tokens);
    }

    fn apply_serve_session_limits(
        &self,
        max_sessions: usize,
        session_idle_ttl: std::time::Duration,
    ) {
        self.inner
            .apply_serve_session_limits(max_sessions, session_idle_ttl);
    }

    fn enter_prefill_slot<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        self.inner.enter_prefill_slot(session_id, priority)
    }

    fn acquire_prefill_slot<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> std::pin::Pin<Box<dyn Future<Output = crate::backend::PrefillTurnSlotPermit> + Send + 'a>>
    {
        self.inner.acquire_prefill_slot(session_id, priority)
    }

    fn queue_depth(&self) -> usize {
        self.inner.queue_depth()
    }

    fn lora_manager(&self) -> Option<Arc<flm_runtime::lora::AdapterHotSwapManager>> {
        self.inner.lora_manager()
    }

    fn layer_range_executor(&self) -> Option<Arc<dyn LayerRangeExecutor>> {
        Some(Arc::clone(&self.executor))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::{SocketAddr, TcpListener, TcpStream},
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread::JoinHandle,
    };

    use flm_common::GenerationConfig;
    use flm_engine::{
        Engine, ModelConfig,
        device::{
            ActivationDType, CONTENT_TYPE_OCTET_STREAM, DevicePlacementPlan,
            HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS, HEADER_END_LAYER, HEADER_EXECUTED_DEVICE,
            HEADER_FLM_RING_HOPS, HEADER_FLM_SESSION, HEADER_FLM_TOKENS, HEADER_HIDDEN_SIZE,
            HEADER_SEQ_POS, HEADER_START_LAYER, LayerRange, LayerRangeExecutor, LayerRangePipeline,
            LayerRangeWireHeader, LocalLayerRangeExecutor, RemoteLayerRangeRequest, RingHopSpec,
            SplitMode,
        },
        state_machine::drivers::build_seeded_random_model,
    };
    use flm_runtime::remote_layer_range::{
        RemoteLayerRangeDevice, RemotePeerAuth, forward_ring_hop,
    };
    use flm_tokenizer::BpeTokenizer;

    const TEST_NUM_LAYERS: usize = 4;
    const TEST_HIDDEN_SIZE: usize = 64;
    const TEST_VOCAB_SIZE: usize = 64;
    const TEST_SEED: u64 = 0x162F_9901;

    type RawHttpRequest = (std::collections::BTreeMap<String, String>, Vec<u8>);

    struct RingWorkerServer {
        addr: SocketAddr,
        attempts: Arc<AtomicUsize>,
        fail_next_503: Arc<AtomicUsize>,
        last_resp_dtype: Arc<std::sync::Mutex<Option<ActivationDType>>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl RingWorkerServer {
        fn spawn(executor: Arc<LocalLayerRangeExecutor>) -> Result<Self, String> {
            let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
            let addr = listener.local_addr().map_err(|e| e.to_string())?;
            let attempts = Arc::new(AtomicUsize::new(0));
            let fail_next_503 = Arc::new(AtomicUsize::new(0));
            let last_resp_dtype = Arc::new(std::sync::Mutex::new(None));
            let shutdown = Arc::new(AtomicBool::new(false));

            let att_c = Arc::clone(&attempts);
            let fail_c = Arc::clone(&fail_next_503);
            let dtype_c = Arc::clone(&last_resp_dtype);
            let shut_c = Arc::clone(&shutdown);
            let handle = std::thread::spawn(move || {
                for incoming in listener.incoming() {
                    if shut_c.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(stream) = incoming else {
                        break;
                    };
                    let exec_c = Arc::clone(&executor);
                    let att_req = Arc::clone(&att_c);
                    let fail_req = Arc::clone(&fail_c);
                    let dtype_req = Arc::clone(&dtype_c);
                    std::thread::spawn(move || {
                        if let Err(err) =
                            Self::serve_conn(stream, &exec_c, &att_req, &fail_req, &dtype_req)
                        {
                            tracing::debug!(error = %err, "RingWorkerServer connection closed");
                        }
                    });
                }
            });
            Ok(Self {
                addr,
                attempts,
                fail_next_503,
                last_resp_dtype,
                shutdown,
                handle: Some(handle),
            })
        }

        fn base_url(&self) -> String {
            format!("http://{}", self.addr)
        }

        fn attempts(&self) -> usize {
            self.attempts.load(Ordering::SeqCst)
        }

        fn inject_503_failures(&self, count: usize) {
            self.fail_next_503.store(count, Ordering::SeqCst);
        }

        fn last_response_dtype(&self) -> Option<ActivationDType> {
            *self
                .last_resp_dtype
                .lock()
                .expect("last_resp_dtype mutex not poisoned")
        }

        fn read_http_request(stream: &TcpStream) -> Result<Option<RawHttpRequest>, String> {
            let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
                return Ok(None);
            }
            let mut headers = std::collections::BTreeMap::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                    break;
                }
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if trimmed.is_empty() {
                    break;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
                }
            }
            let content_len = headers
                .get("content-length")
                .ok_or_else(|| "missing content-length".to_owned())?
                .parse::<usize>()
                .map_err(|e| e.to_string())?;
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body).map_err(|e| e.to_string())?;
            Ok(Some((headers, body)))
        }

        fn parse_wire_and_request(
            headers: &std::collections::BTreeMap<String, String>,
            body: &[u8],
        ) -> Result<
            (
                LayerRangeWireHeader,
                Vec<RingHopSpec>,
                RemoteLayerRangeRequest,
            ),
            String,
        > {
            let parse_usize = |name: &str| -> Result<usize, String> {
                headers
                    .get(name)
                    .ok_or_else(|| format!("missing {name}"))?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())
            };
            let wire = LayerRangeWireHeader {
                start_layer: parse_usize(HEADER_START_LAYER)?,
                end_layer: parse_usize(HEADER_END_LAYER)?,
                seq_pos: parse_usize(HEADER_SEQ_POS)?,
                batch_tokens: parse_usize(HEADER_BATCH_TOKENS)?,
                hidden_size: parse_usize(HEADER_HIDDEN_SIZE)?,
                dtype: ActivationDType::parse(
                    headers
                        .get(HEADER_ACTIVATION_DTYPE)
                        .ok_or_else(|| "missing dtype".to_owned())?,
                )
                .map_err(|e| e.to_string())?,
            };
            let mut hidden = vec![0.0_f32; wire.element_count()];
            wire.dtype
                .decode(body, &mut hidden)
                .map_err(|e| e.to_string())?;
            let tokens = match headers.get(HEADER_FLM_TOKENS) {
                Some(raw) if !raw.trim().is_empty() => Some(
                    raw.split(',')
                        .map(|p| p.trim().parse::<u32>().map_err(|e| e.to_string()))
                        .collect::<Result<Vec<u32>, String>>()?,
                ),
                _ => None,
            };
            let downstream_hops: Vec<RingHopSpec> = match headers.get(HEADER_FLM_RING_HOPS) {
                Some(raw) if !raw.trim().is_empty() => {
                    serde_json::from_str(raw.trim()).map_err(|e| e.to_string())?
                }
                _ => Vec::new(),
            };
            let capture_spec = headers
                .get(flm_engine::device::HEADER_FLM_SPEC_SNAPSHOTS)
                .is_some_and(|raw| {
                    matches!(
                        raw.trim(),
                        flm_engine::device::HEADER_FLM_SPEC_SNAPSHOTS_ENABLED
                            | super::HEADER_SPEC_TRUE
                    )
                });
            let req = RemoteLayerRangeRequest {
                start_layer: wire.start_layer,
                end_layer: wire.end_layer,
                seq_pos: wire.seq_pos,
                batch_tokens: wire.batch_tokens,
                hidden_size: wire.hidden_size,
                hidden_state: hidden,
                session_id: headers.get(HEADER_FLM_SESSION).cloned(),
                tokens,
                capture_speculative_snapshots: capture_spec,
            };
            Ok((wire, downstream_hops, req))
        }

        fn serve_conn(
            mut stream: TcpStream,
            executor: &Arc<LocalLayerRangeExecutor>,
            attempts: &AtomicUsize,
            fail_next_503: &AtomicUsize,
            last_resp_dtype: &std::sync::Mutex<Option<ActivationDType>>,
        ) -> Result<(), String> {
            let Some((headers, body)) = Self::read_http_request(&stream)? else {
                return Ok(());
            };

            attempts.fetch_add(1, Ordering::SeqCst);
            let prev_fail =
                fail_next_503.try_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1));
            if prev_fail.is_ok() {
                let msg = b"transient 503 injected";
                let resp = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    msg.len()
                );
                stream
                    .write_all(resp.as_bytes())
                    .map_err(|e| e.to_string())?;
                stream.write_all(msg).map_err(|e| e.to_string())?;
                return Ok(());
            }

            let (wire, downstream_hops, req) = Self::parse_wire_and_request(&headers, &body)?;
            let response_dtype = downstream_hops.last().map_or(wire.dtype, |last| last.dtype);
            *last_resp_dtype
                .lock()
                .expect("last_resp_dtype mutex not poisoned") = Some(response_dtype);
            let local_resp = executor
                .forward_layer_range(&req)
                .map_err(|e| e.to_string())?;
            let final_resp = if let Some((next_hop, rest)) = downstream_hops.split_first() {
                let next_req = RemoteLayerRangeRequest {
                    start_layer: next_hop.start_layer,
                    end_layer: next_hop.end_layer,
                    seq_pos: req.seq_pos,
                    batch_tokens: req.batch_tokens,
                    hidden_size: req.hidden_size,
                    hidden_state: local_resp.hidden_state,
                    session_id: req.session_id,
                    tokens: req.tokens,
                    capture_speculative_snapshots: req.capture_speculative_snapshots,
                };
                let mut chain =
                    forward_ring_hop(next_hop, &next_req, rest).map_err(|e| e.to_string())?;
                chain.start_layer = wire.start_layer;
                chain
            } else {
                local_resp
            };
            let mut out_bytes =
                Vec::with_capacity(response_dtype.wire_byte_len(final_resp.hidden_state.len()));
            response_dtype.encode(&final_resp.hidden_state, &mut out_bytes);
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {CONTENT_TYPE_OCTET_STREAM}\r\n{HEADER_START_LAYER}: {}\r\n{HEADER_END_LAYER}: {}\r\n{HEADER_BATCH_TOKENS}: {}\r\n{HEADER_HIDDEN_SIZE}: {}\r\n{HEADER_ACTIVATION_DTYPE}: {}\r\n{HEADER_EXECUTED_DEVICE}: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                final_resp.start_layer,
                final_resp.end_layer,
                wire.batch_tokens,
                wire.hidden_size,
                response_dtype.as_str(),
                final_resp.device,
                out_bytes.len(),
            );
            stream
                .write_all(hdr.as_bytes())
                .map_err(|e| e.to_string())?;
            stream.write_all(&out_bytes).map_err(|e| e.to_string())?;
            Ok(())
        }
    }

    impl Drop for RingWorkerServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            drop(TcpStream::connect(self.addr));
            if let Some(h) = self.handle.take() {
                drop(h.join());
            }
        }
    }

    fn build_ring_test_model_and_policy() -> Result<
        (
            Arc<flm_engine::Model>,
            flm_common::policy::ExecutionPolicy,
            Vec<LayerRange>,
        ),
        String,
    > {
        let mut cfg =
            ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
                .map_err(|e| e.to_string())?;
        cfg.num_hidden_layers = TEST_NUM_LAYERS;
        cfg.layer_group_size = 2;
        cfg.first_k_dense_replace = 1;
        cfg.hidden_size = TEST_HIDDEN_SIZE;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 4;
        cfg.head_dim = 16;
        cfg.intermediate_size = 128;
        cfg.moe_intermediate_size = 64;
        cfg.moe_shared_expert_intermediate_size = 64;
        cfg.num_experts = 4;
        cfg.num_experts_per_tok = 2;
        cfg.vocab_size = TEST_VOCAB_SIZE;
        cfg.max_position_embeddings = 128;

        let dev = flm_engine::device::create_cpu_device();
        let model = Arc::new(build_seeded_random_model(dev, &cfg, TEST_SEED));
        let tok: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
        let engine = Engine::new(Arc::clone(&model), tok, GenerationConfig::default())
            .map_err(|e| e.to_string())?
            .with_force_cpu(true);
        let mut policy = engine.policy;
        policy.quant.kv = flm_common::KvPrecision::F32;

        let ranges: Vec<LayerRange> = (0..TEST_NUM_LAYERS)
            .map(|i| LayerRange {
                start: i,
                end: i + 1,
                device: i,
            })
            .collect();
        Ok((model, policy, ranges))
    }

    fn build_mixed_test_pipeline(
        model: &Arc<flm_engine::Model>,
        policy: &flm_common::policy::ExecutionPolicy,
        ranges: &[LayerRange],
        w1_url: &str,
        w2_url: &str,
    ) -> Result<LayerRangePipeline, String> {
        let e0: Arc<dyn LayerRangeExecutor> = Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(model), ranges[0], policy.clone())
                .map_err(|e| e.to_string())?,
        );
        let e1: Arc<dyn LayerRangeExecutor> = Arc::new(
            RemoteLayerRangeDevice::new(
                w1_url,
                ranges[1],
                TEST_HIDDEN_SIZE,
                ActivationDType::Q8_0,
                &RemotePeerAuth::None,
            )
            .map_err(|e| e.to_string())?,
        );
        let e2: Arc<dyn LayerRangeExecutor> = Arc::new(
            RemoteLayerRangeDevice::new(
                w2_url,
                ranges[2],
                TEST_HIDDEN_SIZE,
                ActivationDType::Bf16,
                &RemotePeerAuth::None,
            )
            .map_err(|e| e.to_string())?,
        );
        let e3: Arc<dyn LayerRangeExecutor> = Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(model), ranges[3], policy.clone())
                .map_err(|e| e.to_string())?,
        );
        LayerRangePipeline::new(
            Arc::clone(model),
            DevicePlacementPlan {
                split_mode: SplitMode::Layer,
                ranges: ranges.to_vec(),
                embed_device: 0,
                head_device: 3,
            },
            vec![e0, e1, e2, e3],
        )
        .map_err(|e| e.to_string())
    }

    #[test]
    fn test_complex_hybrid_ring_heterogeneous_dtypes_local_remote_mix_and_transient_503_retry()
    -> Result<(), String> {
        let (model, policy, ranges) = build_ring_test_model_and_policy()?;

        let w1 = RingWorkerServer::spawn(Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(&model), ranges[1], policy.clone())
                .map_err(|e| e.to_string())?,
        ))?;
        let w2 = RingWorkerServer::spawn(Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(&model), ranges[2], policy.clone())
                .map_err(|e| e.to_string())?,
        ))?;

        let build_mixed_pipeline =
            || build_mixed_test_pipeline(&model, &policy, &ranges, &w1.base_url(), &w2.base_url());

        let mut pipe = build_mixed_pipeline()?.with_session_id("sess-alpha");
        let mut ref_pipe = build_mixed_pipeline()?.with_session_id("sess-ref");

        // 1. Prefill [3, 7, 11]: W1 & W2 are coalesced into a 2-hop daisy chain (`Q8_0` -> `Bf16`),
        //    and W1 returns the leaf hop's `Bf16` wire dtype to Node 0 before local Stage 3 runs.
        let mut logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        let mut ref_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        pipe.forward(&[3, 7, 11], &mut logits)
            .map_err(|e| e.to_string())?;
        assert_eq!(w1.attempts(), 1);
        assert_eq!(w2.attempts(), 1);
        assert_eq!(w1.last_response_dtype(), Some(ActivationDType::Bf16));
        ref_pipe
            .forward(&[3, 7, 11], &mut ref_logits)
            .map_err(|e| e.to_string())?;
        for (a, b) in logits.iter().zip(ref_logits.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 2. Inject a transient HTTP 503 failure on W2 during a speculative verification batch with
        //    mid-batch rejection: W1 forwards to W2, W2 returns 503 once, `forward_ring_hop` retries
        //    W2 automatically, and both KDA (`Stage 0` local + `W2` remote) and MLA (`W1` remote +
        //    `Stage 3` local) roll back cleanly to `committed_seq_pos = 5`!
        let mut probe_pipe = build_mixed_pipeline()?.with_session_id("sess-probe");
        let mut probe_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        probe_pipe
            .forward(&[3, 7, 11, 13], &mut probe_logits)
            .map_err(|e| e.to_string())?;
        let greedy_t0 =
            flm_engine::sampling::sample_greedy(&probe_logits).map_err(|e| e.to_string())?;
        let wrong_t1 =
            (greedy_t0 + 1) % u32::try_from(TEST_VOCAB_SIZE).map_err(|e| e.to_string())?;
        w2.inject_503_failures(1);
        let prev_w1 = w1.attempts();
        let prev_w2 = w2.attempts();

        let mut spec_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        let verify = pipe
            .verify_speculative_draft_batch(13, &[greedy_t0, wrong_t1, 29], &mut spec_logits)
            .map_err(|e| e.to_string())?;
        assert_eq!(verify.draft_accepted_count, 1);
        assert_eq!(verify.committed_seq_pos, 5);
        assert_eq!(w1.attempts() - prev_w1, 1);
        assert_eq!(w2.attempts() - prev_w2, 2);

        let mut ref_spec_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        let ref_verify = ref_pipe
            .verify_speculative_draft_batch(13, &[greedy_t0, wrong_t1, 29], &mut ref_spec_logits)
            .map_err(|e| e.to_string())?;
        assert_eq!(verify.accepted_tokens, ref_verify.accepted_tokens);
        for (a, b) in spec_logits.iter().zip(ref_spec_logits.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let bonus_tok = verify.accepted_tokens[1];
        pipe.forward(&[bonus_tok], &mut logits)
            .map_err(|e| e.to_string())?;
        ref_pipe
            .forward(&[bonus_tok], &mut ref_logits)
            .map_err(|e| e.to_string())?;
        for (a, b) in logits.iter().zip(ref_logits.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "post-503-retry + KDA/MLA rollback decode must be bit-identical"
            );
        }

        // 3. Multi-turn prefix reuse (`forward_reusing_prefix`) rolling back from seq_pos=6 to seq_pos=2
        let (reused, _) = pipe
            .forward_reusing_prefix(&[3, 7, 19, 23], &mut logits)
            .map_err(|e| e.to_string())?;
        assert_eq!(reused, 2);
        let (ref_reused, _) = ref_pipe
            .forward_reusing_prefix(&[3, 7, 19, 23], &mut ref_logits)
            .map_err(|e| e.to_string())?;
        assert_eq!(ref_reused, 2);
        for (a, b) in logits.iter().zip(ref_logits.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        Ok(())
    }
}

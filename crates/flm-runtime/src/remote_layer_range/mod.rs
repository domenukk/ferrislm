//! Remote layer-range device: the `ggml-rpc` analogue of `docs/design/llama_cpp_parity.md`
//! §2.7 (`L148.B.1`).
//!
//! [`RemoteLayerRangeDevice`] implements [`LayerRangeExecutor`] by issuing persistent binary
//! WebSocket ring frames (`GET /v1/flm/layer-range/stream`) or pooled HTTP/1.1 forwards
//! (`POST /v1/flm/layer-range/forward`) per range boundary per token to a peer running
//! `flm serve --layers a..b`. Activations travel as raw little-endian bytes (`application/octet-stream`)
//! described by the typed headers in `flm_engine::device::layer_range`; JSON number arrays are never used.
//!
//! The device lives above the engine because the engine is HTTP- and `tokio`-free
//! (AGENTS.md §0.15); the synchronous decode loop calls [`LayerRangeExecutor::forward_layer_range`]
//! on its own worker thread, so a pooled [`reqwest::blocking::Client`] and background ring WS pool
//! drive the transport.

mod error;
mod http;

use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};

pub use error::RemoteLayerRangeError;
use flm_config::placement::{RingTransportMode, WireActivationDType};
pub use flm_engine::device::layer_range::{
    compute_layer_range_request_timeout, total_chain_layers,
};
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, LAYER_RANGE_FORWARD_PATH, LayerRange,
    LayerRangeExecutor, RemoteLayerRangeRequest, RemoteLayerRangeResponse, RingHopSpec,
    layer_range::{
        LAYER_RANGE_AUTO_MAX_TIMEOUT_SECS, LAYER_RANGE_BASE_TIMEOUT_SECS,
        LAYER_RANGE_HEAD_MIN_TIMEOUT, LAYER_RANGE_PER_STAGE_TIMEOUT_SECS, LayerRangeAuxiliaryState,
    },
    validate_layer_range_request,
};
use http::{HttpHopTransport, send_layer_range_http_with_aux};
pub use http::{forward_ring_hop, forward_ring_hop_with_aux};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};

use crate::{
    layer_range_placement::resolve_wire_activation_dtype_for_payload,
    ring_stream::{
        BinaryRingTelemetry, BinaryRingTelemetrySnapshot, BinaryRingWsPool, DirectReturnEndpoint,
        LAYER_RANGE_STREAM_PATH, LocalDirectReturnListener, RingFrameControl,
        RingKeepAliveSnapshot, RingLapTelemetrySnapshot,
        device_client::{
            LayerRangeWsClientCtx, decode_layer_range_ws_result_with_aux, map_ring_stream_error,
            pipeline_layer_range_ws_direct_stream_with_aux,
            pipeline_layer_range_ws_direct_with_aux, rewrite_hops_for_frame_dtype,
            send_gpu_prewake_ws, send_layer_range_ws_chain_raw, send_layer_range_ws_direct_raw,
        },
        global_binary_ring_pool, http_to_ws_endpoint,
    },
};

/// TCP connect timeout for a layer-range peer.
pub const REMOTE_LAYER_RANGE_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// End-to-end request timeout floor (send + peer compute + read) for one head-initiated forward.
pub const REMOTE_LAYER_RANGE_READ_TIMEOUT: Duration = LAYER_RANGE_HEAD_MIN_TIMEOUT;
/// How long an idle pooled connection to a peer is kept open.
pub const REMOTE_LAYER_RANGE_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(90);
/// Maximum idle pooled connections per peer host.
pub const REMOTE_LAYER_RANGE_POOL_MAX_IDLE_PER_HOST: usize = 8;
/// Default bounded transient-transport / 502-504 retry count per peer hop (`1` retry = `2` attempts).
pub const REMOTE_LAYER_RANGE_MAX_TRANSIENT_RETRIES: usize = 1;
/// Base request timeout in seconds for multi-hop ring forwarding.
pub const RING_CHAIN_BASE_TIMEOUT_SECS: u64 = LAYER_RANGE_BASE_TIMEOUT_SECS;
/// Additional timeout in seconds granted per active stage in a downstream ring chain.
pub const RING_CHAIN_PER_HOP_TIMEOUT_SECS: u64 = LAYER_RANGE_PER_STAGE_TIMEOUT_SECS;
/// Maximum automatically scaled timeout in seconds for deep multi-phone ring prefill chains.
pub const RING_CHAIN_MAX_TIMEOUT_SECS: u64 = LAYER_RANGE_AUTO_MAX_TIMEOUT_SECS;
/// Short backoff before retrying an idempotent transient Wi-Fi/LAN transport failure.
const REMOTE_LAYER_RANGE_RETRY_BACKOFF: Duration = Duration::from_millis(20);
/// `Authorization` scheme prefix used for peer bearer tokens.
const BEARER_SCHEME_PREFIX: &str = "Bearer ";
/// Upper bound on the peer error body echoed into a [`RemoteLayerRangeError::PeerStatus`].
const PEER_ERROR_BODY_MAX_BYTES: usize = 4096;

/// Diagnostic error message when in-band checkpoint controls encounter HTTP-only transport.
const MSG_CHECKPOINT_REQUIRES_WS: &str =
    "in-band checkpoint control requires binary WebSocket ring transport";

/// Computes a depth-scaled request timeout delegating to the SSOT
/// [`compute_layer_range_request_timeout`] formula.
#[must_use]
pub fn compute_chain_request_timeout(downstream_hops: usize) -> Duration {
    compute_layer_range_request_timeout(downstream_hops, 0, 1, None, true)
}

/// Credential presented to a layer-range peer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemotePeerAuth {
    /// The peer runs without a configured token (loopback / `--allow-insecure-no-auth`).
    None,
    /// `Authorization: Bearer <token>` on every request.
    Bearer(String),
}

type PendingControlEntry = Option<(Option<String>, RingFrameControl)>;

/// [`LayerRangeExecutor`] that forwards a layer range to a peer over persistent binary WebSocket
/// (with optional 1-hop direct `Tail -> Head` return) or pooled HTTP/1.1.
#[derive(Debug)]
pub struct RemoteLayerRangeDevice {
    endpoint: reqwest::Url,
    ws_endpoint: String,
    range: LayerRange,
    dtype: ActivationDType,
    hidden_size: usize,
    bearer_token: Option<String>,
    max_transient_retries: usize,
    ring_transport: RingTransportMode,
    auto_dtype_remote_hops: Option<usize>,
    gpu_prewake_enabled: bool,
    keepalive_ms: Option<u16>,
    lap_timeout_override: Option<Duration>,
    pending_control: Mutex<PendingControlEntry>,
    ws_pool: Arc<BinaryRingWsPool>,
    explicit_return: Option<DirectReturnEndpoint>,
    auto_return: OnceLock<Result<LocalDirectReturnListener, String>>,
    auto_downgraded_to_chain: AtomicBool,
    auto_downgraded_to_http: AtomicBool,
    telemetry: Arc<BinaryRingTelemetry>,
    client: reqwest::blocking::Client,
}

impl RemoteLayerRangeDevice {
    /// Creates a device that sends `[range.start, range.end)` of a model with `hidden_size`
    /// to `base_url` (scheme + host + optional port), encoding activations as `dtype`.
    ///
    /// # Errors
    /// Returns [`RemoteLayerRangeError::InvalidUrl`] if `base_url` does not parse or cannot be
    /// joined with the forward path, [`RemoteLayerRangeError::InvalidBearerToken`] if the
    /// token is not a valid header value, and [`RemoteLayerRangeError::ClientBuild`] if the
    /// pooled client cannot be built.
    pub fn new(
        base_url: &str,
        range: LayerRange,
        hidden_size: usize,
        dtype: ActivationDType,
        auth: &RemotePeerAuth,
    ) -> Result<Self, RemoteLayerRangeError> {
        let endpoint = reqwest::Url::parse(base_url)
            .and_then(|base| base.join(LAYER_RANGE_FORWARD_PATH))
            .map_err(|e| RemoteLayerRangeError::InvalidUrl {
                url: base_url.to_owned(),
                reason: e.to_string(),
            })?;
        let ws_endpoint =
            http_to_ws_endpoint(endpoint.as_str(), LAYER_RANGE_STREAM_PATH).map_err(|err| {
                RemoteLayerRangeError::InvalidUrl {
                    url: base_url.to_owned(),
                    reason: err.to_string(),
                }
            })?;
        let mut default_headers = HeaderMap::new();
        default_headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
        );
        let bearer_token = match auth {
            RemotePeerAuth::None => None,
            RemotePeerAuth::Bearer(token) => {
                let mut value = HeaderValue::from_str(&format!("{BEARER_SCHEME_PREFIX}{token}"))
                    .map_err(|e| RemoteLayerRangeError::InvalidBearerToken {
                        url: endpoint.to_string(),
                        reason: e.to_string(),
                    })?;
                value.set_sensitive(true);
                default_headers.insert(AUTHORIZATION, value);
                Some(token.clone())
            }
        };
        match rustls::crypto::CryptoProvider::install_default(
            rustls::crypto::aws_lc_rs::default_provider(),
        ) {
            Ok(()) => {
                tracing::debug!(
                    "Installed rustls default ring crypto provider for RemoteLayerRangeDevice"
                );
            }
            Err(err) => {
                tracing::trace!(error = ?err, "Rustls crypto provider already configured");
            }
        }
        let client = reqwest::blocking::Client::builder()
            .tcp_nodelay(true)
            .connect_timeout(REMOTE_LAYER_RANGE_CONNECT_TIMEOUT)
            .pool_idle_timeout(REMOTE_LAYER_RANGE_POOL_IDLE_TIMEOUT)
            .pool_max_idle_per_host(REMOTE_LAYER_RANGE_POOL_MAX_IDLE_PER_HOST)
            .default_headers(default_headers)
            .build()
            .map_err(|source| RemoteLayerRangeError::ClientBuild {
                url: endpoint.to_string(),
                source,
            })?;
        Ok(Self {
            endpoint,
            ws_endpoint,
            range,
            dtype,
            hidden_size,
            bearer_token,
            max_transient_retries: REMOTE_LAYER_RANGE_MAX_TRANSIENT_RETRIES,
            ring_transport: RingTransportMode::Auto,
            auto_dtype_remote_hops: None,
            gpu_prewake_enabled: false,
            keepalive_ms: None,
            lap_timeout_override: None,
            pending_control: Mutex::new(None),
            ws_pool: Arc::clone(global_binary_ring_pool()),
            explicit_return: None,
            auto_return: OnceLock::new(),
            auto_downgraded_to_chain: AtomicBool::new(false),
            auto_downgraded_to_http: AtomicBool::new(false),
            telemetry: Arc::new(BinaryRingTelemetry::new()),
            client,
        })
    }

    /// Configures the number of bounded transient transport retries per forward call.
    #[must_use]
    pub const fn with_max_transient_retries(mut self, max_retries: usize) -> Self {
        self.max_transient_retries = max_retries;
        self
    }

    /// Configures the wire ring transport policy (`Auto`, `BinaryDirect`, `BinaryChain`, `Http`).
    #[must_use]
    pub const fn with_ring_transport(mut self, mode: RingTransportMode) -> Self {
        self.ring_transport = mode;
        self
    }

    /// Attaches an explicit [`DirectReturnEndpoint`] (such as `Phone 0`'s `AppState` return route
    /// or a pre-bound [`LocalDirectReturnListener`]) for 1-hop `Tail -> Head` delivery.
    #[must_use]
    pub fn with_direct_return(mut self, endpoint: DirectReturnEndpoint) -> Self {
        self.explicit_return = Some(endpoint);
        self
    }

    /// Attaches a shared [`BinaryRingTelemetry`] accumulator across a multi-stage pipeline.
    #[must_use]
    pub fn with_shared_telemetry(mut self, telemetry: Arc<BinaryRingTelemetry>) -> Self {
        self.telemetry = telemetry;
        self
    }

    /// Attaches a dedicated [`BinaryRingWsPool`] instance (defaults to [`global_binary_ring_pool`]).
    #[must_use]
    pub fn with_ws_pool(mut self, pool: Arc<BinaryRingWsPool>) -> Self {
        self.ws_pool = pool;
        self
    }

    /// Overrides the per-peer active keep-alive interval in ms (`Some(0)` disables cleanly).
    #[must_use]
    pub const fn with_keepalive_ms(mut self, keepalive_ms: Option<u16>) -> Self {
        self.keepalive_ms = keepalive_ms;
        self
    }

    /// Enables byte-aware per-frame [`WireActivationDType::Auto`] resolution across `remote_hops`.
    ///
    /// Frames with `batch_tokens * hidden_size * 2 <= 16 KiB` ride as `Bf16`; larger verify, HC,
    /// and prefill frames on `>= 9`-hop rings automatically promote to `Q8_0`.
    #[must_use]
    pub const fn with_auto_frame_dtype(mut self, remote_hops: usize) -> Self {
        self.auto_dtype_remote_hops = Some(remote_hops);
        self
    }

    /// Enables or disables strictly opt-in `RingFrameKind::GpuWake` transmission (default `false`).
    #[must_use]
    pub const fn with_gpu_prewake(mut self, enabled: bool) -> Self {
        self.gpu_prewake_enabled = enabled;
        self
    }

    /// Overrides the per-lap WebSocket and HTTP request timeout.
    #[must_use]
    pub const fn with_lap_timeout(mut self, timeout: Duration) -> Self {
        self.lap_timeout_override = Some(timeout);
        self
    }

    /// Returns the explicit per-request / per-lap timeout override, if configured.
    #[must_use]
    pub const fn lap_timeout_override(&self) -> Option<Duration> {
        self.lap_timeout_override
    }

    /// Resolves the concrete wire [`ActivationDType`] for a frame carrying `activation_elems`.
    #[must_use]
    pub const fn resolve_frame_dtype(&self, activation_elems: usize) -> ActivationDType {
        match self.auto_dtype_remote_hops {
            Some(hops) => resolve_wire_activation_dtype_for_payload(
                WireActivationDType::Auto,
                hops,
                activation_elems,
            ),
            None => self.dtype,
        }
    }

    /// Returns `true` iff opt-in GPU pre-wake hints are enabled on this client (`false` by default).
    #[must_use]
    pub const fn is_gpu_prewake_enabled(&self) -> bool {
        self.gpu_prewake_enabled
    }

    fn lock_pending_control(&self) -> std::sync::MutexGuard<'_, PendingControlEntry> {
        match self.pending_control.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(
                    error = %poisoned,
                    "RemoteLayerRangeDevice pending_control mutex poisoned; recovering"
                );
                poisoned.into_inner()
            }
        }
    }

    fn mutate_pending_control(
        &self,
        session_id: Option<&str>,
        mutate: impl FnOnce(&mut RingFrameControl),
    ) {
        let mut guard = self.lock_pending_control();
        match guard.as_mut() {
            Some((existing_sid, ctrl)) if existing_sid.as_deref() == session_id => {
                mutate(ctrl);
            }
            _ => {
                if let Some((prev_sid, prev_ctrl)) = guard.as_ref()
                    && !prev_ctrl.is_empty()
                {
                    tracing::warn!(
                        previous_session = ?prev_sid,
                        next_session = ?session_id,
                        "Replacing unconsumed pending RingFrameControl from different session"
                    );
                }
                let mut ctrl = RingFrameControl::default();
                mutate(&mut ctrl);
                *guard = Some((session_id.map(str::to_owned), ctrl));
            }
        }
    }

    /// Queues in-band [`RingFrameControl`] directives for the default (`None`) session.
    pub fn queue_next_frame_control(&self, control: RingFrameControl) {
        self.queue_next_frame_control_for_session(None, control);
    }

    /// Queues in-band [`RingFrameControl`] directives scoped strictly to `session_id`.
    pub fn queue_next_frame_control_for_session(
        &self,
        session_id: Option<&str>,
        control: RingFrameControl,
    ) {
        let mut guard = self.lock_pending_control();
        if control.is_empty() {
            let matches = guard
                .as_ref()
                .is_some_and(|(existing_sid, _)| existing_sid.as_deref() == session_id);
            if matches {
                *guard = None;
            }
        } else {
            *guard = Some((session_id.map(str::to_owned), control));
        }
    }

    /// Sends an opt-in 12-byte `GpuWake` hint iff [`Self::is_gpu_prewake_enabled`] is `true`.
    ///
    /// Returns `Ok(false)` with zero network traffic when disabled (the default).
    ///
    /// # Errors
    /// Returns [`RemoteLayerRangeError`] if enabled and the WebSocket send fails.
    pub fn send_gpu_prewake(
        &self,
        seq_pos: u32,
        budget_ms: u16,
    ) -> Result<bool, RemoteLayerRangeError> {
        if !self.gpu_prewake_enabled {
            return Ok(false);
        }
        send_gpu_prewake_ws(
            &self.ws_pool,
            &self.ws_endpoint,
            self.bearer_token.as_deref(),
            self.keepalive_ms,
            seq_pos,
            budget_ms,
        )
        .map_err(|err| map_ring_stream_error(&self.ws_endpoint, err))?;
        Ok(true)
    }

    /// Configured [`RingTransportMode`].
    #[must_use]
    pub const fn ring_transport(&self) -> RingTransportMode {
        self.ring_transport
    }

    /// Returns a live atomic snapshot of binary WS, direct-return, chained, dtype, and HTTP counters.
    #[must_use]
    pub fn ring_telemetry(&self) -> BinaryRingTelemetrySnapshot {
        let mut snap = self.telemetry.snapshot();
        let pool_ka = self.ws_pool.keepalive_snapshot();
        snap.keepalive_frames_sent = snap
            .keepalive_frames_sent
            .saturating_add(pool_ka.keepalive_frames_sent);
        let ret_rx = self
            .explicit_return
            .as_ref()
            .map_or(0, |ep| {
                ep.registry().keepalive_snapshot().keepalive_frames_received
            })
            .saturating_add(self.auto_return.get().map_or(0, |res| match res {
                Ok(l) => l.registry().keepalive_snapshot().keepalive_frames_received,
                Err(_e) => 0,
            }));
        snap.keepalive_frames_received = snap
            .keepalive_frames_received
            .saturating_add(pool_ka.keepalive_frames_received)
            .saturating_add(ret_rx);
        snap
    }

    /// Returns the underlying outbound WebSocket pool's keep-alive counter snapshot.
    #[must_use]
    pub fn keepalive_snapshot(&self) -> RingKeepAliveSnapshot {
        self.ws_pool.keepalive_snapshot()
    }

    /// Returns the latest ground-truth [`RingLapTelemetrySnapshot`] measured from worker hops.
    #[must_use]
    pub fn latest_lap_telemetry(&self) -> Option<RingLapTelemetrySnapshot> {
        self.telemetry.latest_lap_telemetry()
    }

    /// Full HTTP forward endpoint URL of the peer.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        self.endpoint.as_str()
    }

    /// Full binary WebSocket stream endpoint URL of the peer.
    #[must_use]
    pub fn ws_endpoint(&self) -> &str {
        &self.ws_endpoint
    }

    /// Activation element type used on the wire.
    #[must_use]
    pub const fn dtype(&self) -> ActivationDType {
        self.dtype
    }

    fn resolve_direct_return(&self) -> Result<&DirectReturnEndpoint, RemoteLayerRangeError> {
        if let Some(ref explicit) = self.explicit_return {
            return Ok(explicit);
        }
        let init = self.auto_return.get_or_init(|| {
            LocalDirectReturnListener::bind_for_first_hop(&self.ws_endpoint)
                .map_err(|err| err.to_string())
        });
        match init {
            Ok(listener) => Ok(listener.endpoint()),
            Err(reason) => Err(RemoteLayerRangeError::PeerStatus {
                url: self.ws_endpoint.clone(),
                status: 503,
                body: format!("direct_return local listener unavailable: {reason}"),
            }),
        }
    }

    fn take_pending_control(&self, session_id: Option<&str>) -> RingFrameControl {
        let mut guard = self.lock_pending_control();
        let matches = guard
            .as_ref()
            .is_some_and(|(existing_sid, _)| existing_sid.as_deref() == session_id);
        if matches {
            match guard.take() {
                Some((_sid, ctrl)) => ctrl,
                None => RingFrameControl::default(),
            }
        } else {
            RingFrameControl::default()
        }
    }

    fn ws_client_ctx(&self, control: RingFrameControl) -> LayerRangeWsClientCtx<'_> {
        LayerRangeWsClientCtx {
            pool: &self.ws_pool,
            ws_url: &self.ws_endpoint,
            bearer_token: self.bearer_token.as_deref(),
            dtype: self.dtype,
            auto_dtype_remote_hops: self.auto_dtype_remote_hops,
            control,
            keepalive_ms: self.keepalive_ms,
            lap_timeout_override: self.lap_timeout_override,
            telemetry: &self.telemetry,
        }
    }

    /// Executes a ring chain forward carrying explicit in-band [`RingFrameControl`] directives.
    ///
    /// # Errors
    /// Returns [`RemoteLayerRangeError`] on validation, codec, transport, or worker failure.
    pub fn forward_chain_with_control(
        &self,
        req: &RemoteLayerRangeRequest,
        downstream_hops: &[RingHopSpec],
        control: RingFrameControl,
    ) -> Result<RemoteLayerRangeResponse, RemoteLayerRangeError> {
        self.post_chain_inner_with_aux(
            req,
            &LayerRangeAuxiliaryState::default(),
            downstream_hops,
            control,
        )
        .map(|(resp, _aux)| resp)
    }

    pub(crate) fn post_chain_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
        downstream_hops: &[RingHopSpec],
    ) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), RemoteLayerRangeError> {
        let control = self.take_pending_control(req.session_id.as_deref());
        self.post_chain_inner_with_aux(req, aux, downstream_hops, control)
    }

    fn post_chain_inner_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
        downstream_hops: &[RingHopSpec],
        control: RingFrameControl,
    ) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), RemoteLayerRangeError> {
        validate_layer_range_request(req, self.range, self.hidden_size)?;
        let expected_end = downstream_hops
            .last()
            .map_or(req.end_layer, |hop| hop.end_layer);

        let try_ws = match self.ring_transport {
            RingTransportMode::Http => false,
            RingTransportMode::BinaryDirect | RingTransportMode::BinaryChain => true,
            RingTransportMode::Auto => !self.auto_downgraded_to_http.load(Ordering::Acquire),
        };
        if try_ws {
            let ctx = self.ws_client_ctx(control);
            let allow_fb = self.ring_transport.allows_fallback();
            let try_direct = match self.ring_transport {
                RingTransportMode::BinaryDirect => true,
                RingTransportMode::Auto => {
                    (!downstream_hops.is_empty() || self.explicit_return.is_some())
                        && !self.auto_downgraded_to_chain.load(Ordering::Acquire)
                }
                RingTransportMode::BinaryChain | RingTransportMode::Http => false,
            };
            if try_direct {
                match self.resolve_direct_return() {
                    Ok(ret_ep) => {
                        match send_layer_range_ws_direct_raw(
                            &ctx,
                            req,
                            aux,
                            downstream_hops,
                            ret_ep,
                        ) {
                            Ok((req_id, raw, lap_ms)) => {
                                return decode_layer_range_ws_result_with_aux(
                                    &self.ws_endpoint,
                                    &raw,
                                    req_id,
                                    req,
                                    expected_end,
                                    lap_ms,
                                    &self.telemetry,
                                );
                            }
                            Err(err) if allow_fb && err.allows_auto_direct_to_chain_fallback() => {
                                tracing::debug!(
                                    url = %self.ws_endpoint,
                                    error = %err,
                                    "Peer rejected direct_return in Auto mode; falling back to BinaryChain"
                                );
                                self.auto_downgraded_to_chain.store(true, Ordering::Release);
                            }
                            Err(err) if allow_fb && err.allows_auto_ws_to_http_fallback() => {
                                tracing::debug!(
                                    url = %self.ws_endpoint,
                                    error = %err,
                                    "Peer rejected binary WS upgrade in Auto mode; falling back to HTTP"
                                );
                                self.auto_downgraded_to_http.store(true, Ordering::Release);
                                return self.send_http_with_telemetry(
                                    req,
                                    aux,
                                    downstream_hops,
                                    expected_end,
                                    control,
                                );
                            }
                            Err(err) => return Err(map_ring_stream_error(&self.ws_endpoint, err)),
                        }
                    }
                    Err(ret_err) if allow_fb => {
                        tracing::debug!(
                            url = %self.ws_endpoint,
                            error = %ret_err,
                            "Local direct-return listener unavailable; falling back to BinaryChain"
                        );
                        self.auto_downgraded_to_chain.store(true, Ordering::Release);
                    }
                    Err(ret_err) => return Err(ret_err),
                }
            }

            match send_layer_range_ws_chain_raw(&ctx, req, aux, downstream_hops) {
                Ok((req_id, raw, lap_ms)) => {
                    return decode_layer_range_ws_result_with_aux(
                        &self.ws_endpoint,
                        &raw,
                        req_id,
                        req,
                        expected_end,
                        lap_ms,
                        &self.telemetry,
                    );
                }
                Err(err) if allow_fb && err.allows_auto_ws_to_http_fallback() => {
                    tracing::debug!(
                        url = %self.ws_endpoint,
                        error = %err,
                        "Peer lacks binary WS stream route in Auto mode; falling back to HTTP"
                    );
                    self.auto_downgraded_to_http.store(true, Ordering::Release);
                }
                Err(err) => return Err(map_ring_stream_error(&self.ws_endpoint, err)),
            }
        }

        self.send_http_with_telemetry(req, aux, downstream_hops, expected_end, control)
    }

    /// Streams multiple ordered prefill micro-batches (`requests`) back-to-back around a one-way
    /// binary ring so adjacent phones compute consecutive chunks concurrently with zero reverse
    /// relay hops, returning each micro-batch's tail activation in exact order.
    ///
    /// # Errors
    /// Propagates any request validation, transport, or worker execution error.
    pub fn forward_chain_wavefront(
        &self,
        requests: &[RemoteLayerRangeRequest],
        downstream_hops: &[RingHopSpec],
    ) -> Result<Vec<RemoteLayerRangeResponse>, RemoteLayerRangeError> {
        let wrapped: Vec<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)> = requests
            .iter()
            .map(|r| (r.clone(), LayerRangeAuxiliaryState::default()))
            .collect();
        self.forward_chain_wavefront_with_aux(&wrapped, downstream_hops)
            .map(|out| out.into_iter().map(|(r, _)| r).collect())
    }

    /// Auxiliary-state variant of [`Self::forward_chain_wavefront`] (`L203.F(2)`).
    ///
    /// # Errors
    /// Propagates any request validation, transport, or worker execution error.
    pub fn forward_chain_wavefront_with_aux(
        &self,
        requests: &[(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)],
        downstream_hops: &[RingHopSpec],
    ) -> Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>, RemoteLayerRangeError>
    {
        for (req, _) in requests {
            validate_layer_range_request(req, self.range, self.hidden_size)?;
        }
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let can_pipeline_direct = match self.ring_transport {
            RingTransportMode::BinaryDirect => true,
            RingTransportMode::Auto => {
                !self.auto_downgraded_to_http.load(Ordering::Acquire)
                    && !self.auto_downgraded_to_chain.load(Ordering::Acquire)
                    && (!downstream_hops.is_empty() || self.explicit_return.is_some())
            }
            RingTransportMode::BinaryChain | RingTransportMode::Http => false,
        };
        let mut pending_first_control: Option<RingFrameControl> = None;
        if can_pipeline_direct {
            let first_sid = requests.first().and_then(|(r, _)| r.session_id.as_deref());
            let control = self.take_pending_control(first_sid);
            let ctx = self.ws_client_ctx(control);
            let allow_fb = self.ring_transport.allows_fallback();
            match self.resolve_direct_return() {
                Ok(ret_ep) => {
                    match pipeline_layer_range_ws_direct_with_aux(
                        &ctx,
                        requests,
                        downstream_hops,
                        ret_ep,
                    ) {
                        Ok(out) => return Ok(out),
                        Err(Ok(err)) if allow_fb && err.allows_auto_direct_to_chain_fallback() => {
                            self.auto_downgraded_to_chain.store(true, Ordering::Release);
                            pending_first_control = Some(control);
                        }
                        Err(Ok(err)) if allow_fb && err.allows_auto_ws_to_http_fallback() => {
                            self.auto_downgraded_to_http.store(true, Ordering::Release);
                            pending_first_control = Some(control);
                        }
                        Err(Ok(err)) => return Err(map_ring_stream_error(&self.ws_endpoint, err)),
                        Err(Err(mapped)) => return Err(mapped),
                    }
                }
                Err(err) if allow_fb => {
                    tracing::debug!(error = %err, "Wavefront direct-return fallback to sequential");
                    self.auto_downgraded_to_chain.store(true, Ordering::Release);
                    pending_first_control = Some(control);
                }
                Err(err) => return Err(err),
            }
        }
        self.forward_sequential_wavefront_reqs_with_aux(
            requests,
            downstream_hops,
            pending_first_control,
        )
    }

    /// Streams ordered prefill micro-batches from `rx` into the one-way binary ring as each
    /// upstream stage finishes, overlapping head-stage GPU compute with all downstream phones.
    ///
    /// # Errors
    /// Propagates any request validation, transport, or worker execution error.
    pub fn forward_chain_wavefront_stream(
        &self,
        rx: mpsc::Receiver<RemoteLayerRangeRequest>,
        expected_count: usize,
        downstream_hops: &[RingHopSpec],
    ) -> Result<Vec<RemoteLayerRangeResponse>, RemoteLayerRangeError> {
        let mut reqs = Vec::with_capacity(expected_count.max(1));
        for req in rx {
            reqs.push((req, LayerRangeAuxiliaryState::default()));
        }
        self.forward_chain_wavefront_with_aux(&reqs, downstream_hops)
            .map(|out| out.into_iter().map(|(r, _)| r).collect())
    }

    /// Auxiliary-state streaming variant of [`Self::forward_chain_wavefront_stream`] (`L203.F(2)`).
    ///
    /// # Errors
    /// Propagates any request validation, transport, or worker execution error.
    pub fn forward_chain_wavefront_stream_with_aux(
        &self,
        rx: mpsc::Receiver<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)>,
        expected_count: usize,
        downstream_hops: &[RingHopSpec],
    ) -> Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>, RemoteLayerRangeError>
    {
        let first_item = match rx.recv() {
            Ok(item) => item,
            Err(_closed) => return Ok(Vec::new()),
        };
        validate_layer_range_request(&first_item.0, self.range, self.hidden_size)?;
        let can_pipeline_direct = match self.ring_transport {
            RingTransportMode::BinaryDirect => true,
            RingTransportMode::Auto => {
                !self.auto_downgraded_to_http.load(Ordering::Acquire)
                    && !self.auto_downgraded_to_chain.load(Ordering::Acquire)
                    && (!downstream_hops.is_empty() || self.explicit_return.is_some())
            }
            RingTransportMode::BinaryChain | RingTransportMode::Http => false,
        };
        let pending_first_control: Option<RingFrameControl>;
        let fallback_reqs: Option<Vec<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)>>;
        if can_pipeline_direct {
            let control = self.take_pending_control(first_item.0.session_id.as_deref());
            let ctx = self.ws_client_ctx(control);
            let allow_fb = self.ring_transport.allows_fallback();
            match self.resolve_direct_return() {
                Ok(ret_ep) => {
                    let direct_proven = self.telemetry.snapshot().direct_return_frames > 0;
                    let mut saved = (allow_fb && !direct_proven)
                        .then(|| Vec::with_capacity(expected_count.max(1)));
                    match pipeline_layer_range_ws_direct_stream_with_aux(
                        &ctx,
                        rx,
                        first_item,
                        (self.range, self.hidden_size, expected_count),
                        downstream_hops,
                        ret_ep,
                        saved.as_mut(),
                    ) {
                        Ok(out) => return Ok(out),
                        Err(Ok(err))
                            if allow_fb
                                && err.allows_auto_direct_to_chain_fallback()
                                && saved.is_some() =>
                        {
                            self.auto_downgraded_to_chain.store(true, Ordering::Release);
                            pending_first_control = Some(control);
                            fallback_reqs = saved;
                        }
                        Err(Ok(err))
                            if allow_fb
                                && err.allows_auto_ws_to_http_fallback()
                                && saved.is_some() =>
                        {
                            self.auto_downgraded_to_http.store(true, Ordering::Release);
                            pending_first_control = Some(control);
                            fallback_reqs = saved;
                        }
                        Err(Ok(err)) => return Err(map_ring_stream_error(&self.ws_endpoint, err)),
                        Err(Err(mapped)) => return Err(mapped),
                    }
                }
                Err(err) if allow_fb => {
                    tracing::debug!(error = %err, "Wavefront stream direct-return fallback to sequential");
                    self.auto_downgraded_to_chain.store(true, Ordering::Release);
                    pending_first_control = Some(control);
                    let mut all = Vec::with_capacity(expected_count.max(1));
                    all.push(first_item);
                    all.extend(rx);
                    fallback_reqs = Some(all);
                }
                Err(err) => return Err(err),
            }
        } else {
            let mut sequential = Vec::with_capacity(expected_count.max(1));
            sequential.push(self.post_chain_with_aux(
                &first_item.0,
                &first_item.1,
                downstream_hops,
            )?);
            for (req, aux) in rx {
                validate_layer_range_request(&req, self.range, self.hidden_size)?;
                sequential.push(self.post_chain_with_aux(&req, &aux, downstream_hops)?);
            }
            return Ok(sequential);
        }
        let Some(reqs) = fallback_reqs else {
            return Ok(Vec::new());
        };
        self.forward_sequential_wavefront_reqs_with_aux(
            &reqs,
            downstream_hops,
            pending_first_control,
        )
    }

    fn forward_sequential_wavefront_reqs_with_aux(
        &self,
        reqs: &[(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)],
        downstream_hops: &[RingHopSpec],
        mut pending_first_control: Option<RingFrameControl>,
    ) -> Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>, RemoteLayerRangeError>
    {
        let mut sequential = Vec::with_capacity(reqs.len());
        for (idx, (req, aux)) in reqs.iter().enumerate() {
            validate_layer_range_request(req, self.range, self.hidden_size)?;
            let resp = if idx == 0
                && let Some(ctrl) = pending_first_control.take()
            {
                self.post_chain_inner_with_aux(req, aux, downstream_hops, ctrl)?
            } else {
                self.post_chain_with_aux(req, aux, downstream_hops)?
            };
            sequential.push(resp);
        }
        Ok(sequential)
    }

    fn send_http_with_telemetry(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
        downstream_hops: &[RingHopSpec],
        expected_end: usize,
        control: RingFrameControl,
    ) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), RemoteLayerRangeError> {
        if control.has_checkpoint_or_state_op() {
            return Err(RemoteLayerRangeError::Engine(flm_common::Error::Config(
                MSG_CHECKPOINT_REQUIRES_WS.to_owned(),
            )));
        }
        let frame_dtype = self.resolve_frame_dtype(req.hidden_state.len());
        let hops = rewrite_hops_for_frame_dtype(
            downstream_hops,
            frame_dtype,
            self.auto_dtype_remote_hops.is_some(),
        );
        self.telemetry.record_http_fallback();
        self.telemetry.record_forward_dtype(frame_dtype, 1);
        send_layer_range_http_with_aux(
            &HttpHopTransport {
                client: &self.client,
                endpoint: &self.endpoint,
                dtype: frame_dtype,
                bearer_override: None,
                max_retries: self.max_transient_retries,
                timeout_override: self.lap_timeout_override,
                apply_head_floor: true,
            },
            req,
            aux,
            &hops,
            expected_end,
        )
    }
}

impl LayerRangeExecutor for RemoteLayerRangeDevice {
    fn served_range(&self) -> LayerRange {
        self.range
    }

    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        self.post_chain_with_aux(req, &LayerRangeAuxiliaryState::default(), &[])
            .map(|(resp, _)| resp)
            .map_err(flm_common::Error::from)
    }

    fn forward_layer_range_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
    ) -> flm_common::Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
        self.post_chain_with_aux(req, aux, &[])
            .map_err(flm_common::Error::from)
    }

    fn ring_hop_spec(&self, start_layer: usize, end_layer: usize) -> Option<RingHopSpec> {
        Some(RingHopSpec {
            endpoint: self.endpoint.to_string(),
            start_layer,
            end_layer,
            dtype: self.dtype,
            bearer_token: self.bearer_token.clone(),
        })
    }

    fn forward_layer_range_chain(
        &self,
        req: &RemoteLayerRangeRequest,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        self.post_chain_with_aux(req, &LayerRangeAuxiliaryState::default(), downstream_hops)
            .map(|(resp, _)| resp)
            .map_err(flm_common::Error::from)
    }

    fn forward_layer_range_chain_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
        self.post_chain_with_aux(req, aux, downstream_hops)
            .map_err(flm_common::Error::from)
    }

    fn forward_layer_range_chain_wavefront(
        &self,
        requests: &[RemoteLayerRangeRequest],
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<RemoteLayerRangeResponse>> {
        self.forward_chain_wavefront(requests, downstream_hops)
            .map_err(flm_common::Error::from)
    }

    fn forward_layer_range_chain_wavefront_with_aux(
        &self,
        requests: &[(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)],
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>> {
        self.forward_chain_wavefront_with_aux(requests, downstream_hops)
            .map_err(flm_common::Error::from)
    }

    fn forward_layer_range_chain_wavefront_stream(
        &self,
        rx: mpsc::Receiver<RemoteLayerRangeRequest>,
        expected_count: usize,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<RemoteLayerRangeResponse>> {
        self.forward_chain_wavefront_stream(rx, expected_count, downstream_hops)
            .map_err(flm_common::Error::from)
    }

    fn forward_layer_range_chain_wavefront_stream_with_aux(
        &self,
        rx: mpsc::Receiver<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)>,
        expected_count: usize,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>> {
        self.forward_chain_wavefront_stream_with_aux(rx, expected_count, downstream_hops)
            .map_err(flm_common::Error::from)
    }

    fn save_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> flm_common::Result<()> {
        if slot == flm_engine::device::CHECKPOINT_DROP_ALL_SLOTS {
            return Err(flm_common::Error::InvalidArgument(format!(
                "invalid remote checkpoint save_slot {slot} (expected 0..=65534)"
            )));
        }
        self.mutate_pending_control(session_id, |ctrl| ctrl.save_slot = Some(slot));
        Ok(())
    }

    fn load_checkpoint_slot(
        &self,
        session_id: Option<&str>,
        slot: u16,
    ) -> flm_common::Result<bool> {
        if slot == flm_engine::device::CHECKPOINT_DROP_ALL_SLOTS {
            return Ok(false);
        }
        self.mutate_pending_control(session_id, |ctrl| ctrl.load_slot = Some(slot));
        Ok(true)
    }

    fn drop_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> flm_common::Result<()> {
        self.mutate_pending_control(session_id, |ctrl| ctrl.push_drop_slot(slot));
        Ok(())
    }

    fn rollback_session(&self, session_id: Option<&str>, seq_pos: usize) -> flm_common::Result<()> {
        let pos = u32::try_from(seq_pos).map_err(|err| {
            flm_common::Error::InvalidArgument(format!(
                "rollback seq_pos {seq_pos} overflows u32: {err}"
            ))
        })?;
        self.mutate_pending_control(session_id, |ctrl| ctrl.rollback_to_pos = Some(pos));
        Ok(())
    }

    fn reset_session(&self, session_id: Option<&str>) -> flm_common::Result<()> {
        self.mutate_pending_control(session_id, |ctrl| ctrl.reset_before = true);
        Ok(())
    }

    fn clear_pending_control(&self, session_id: Option<&str>) {
        let mut guard = self.lock_pending_control();
        let matches = guard
            .as_ref()
            .is_some_and(|(existing_sid, _)| existing_sid.as_deref() == session_id);
        if matches {
            *guard = None;
        }
    }

    fn queue_spec_verify(&self, session_id: Option<&str>) {
        self.mutate_pending_control(session_id, |ctrl| ctrl.spec_verify = true);
    }

    fn prewake_gpu(&self, budget_ms: u16) -> bool {
        if !self.gpu_prewake_enabled {
            return false;
        }
        match self.send_gpu_prewake(0, budget_ms) {
            Ok(sent) => sent,
            Err(err) => {
                tracing::debug!(url = %self.ws_endpoint, error = %err, "Remote GPU prewake failed");
                false
            }
        }
    }

    fn latest_network_share(&self) -> Option<(f32, f32)> {
        self.latest_lap_telemetry()
            .map(|snap| (snap.last_lap_ms, snap.total_worker_compute_ms))
    }
}

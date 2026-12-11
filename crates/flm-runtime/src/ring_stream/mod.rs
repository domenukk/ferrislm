//! Persistent binary WebSocket one-way ring streaming and direct `Tail -> Head` return transport.
//!
//! Provides:
//! - [`codec`]: Compact little-endian `FLMR` v1 binary frames for `LayerRangePipeline` and
//!   `StrataPipelineBackend` with zero JSON on the activation hot path.
//! - [`pool`]: Cached persistent `.tcp_nodelay(true)` `tokio-tungstenite` outbound binary WS pool
//!   supporting both one-way non-blocking forwards and multiplexed request/response chains.
//! - [`return_hub`]: Capability-guarded [`DirectReturnRegistry`] and ephemeral
//!   [`LocalDirectReturnListener`] enabling 1-hop `Phone (N-1) -> Phone 0` delivery.

pub mod codec;
mod codec_strata;
pub(crate) mod device_client;
pub mod keepalive;
pub mod pool;
mod pool_tls;
pub mod return_hub;
#[cfg(test)]
mod tests;

use std::{
    net::IpAddr,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

pub use codec::{
    DirectReturnTarget, LayerRangeBinaryForwardFrame, LayerRangeBinaryForwardView,
    LayerRangeBinaryResultFrame, MAX_WIRE_DOWNSTREAM_HOPS, MAX_WIRE_PAYLOAD_BYTES,
    MAX_WIRE_SESSION_ID_BYTES, MAX_WIRE_URL_BYTES, RING_FRAME_HEADER_BYTES, RING_FRAME_MAGIC,
    RING_FRAME_VERSION, RingBinaryErrorFrame, RingBinaryForwardAckFrame, RingBinaryFrame,
    RingFrameKind, StrataBinaryForwardFrame, StrataBinaryForwardView, StrataBinaryResultFrame,
    peek_frame_kind, peek_return_envelope,
};
pub use keepalive::{
    ACTIVE_KEEPALIVE_WINDOW, ACTIVE_KEEPALIVE_WINDOW_MS, DEFAULT_RING_KEEPALIVE_MS,
    DROP_ALL_CHECKPOINT_SLOTS, KEEPALIVE_WIRE_FRAME, MAX_CHECKPOINT_SLOT_ID, MAX_GPU_PREWAKE_MS,
    MAX_RING_KEEPALIVE_MS, RingBinaryGpuWakeFrame, RingFrameControl, RingKeepAliveSnapshot,
    RingKeepAliveTelemetry, RingLapTelemetrySnapshot, RingStageTelemetry, current_epoch_ms,
    encode_keepalive_frame, is_keepalive_frame, next_keepalive_deadline, update_stage_ema_ms,
};
pub use pool::{
    BinaryRingWsPool, ErrorRelayCallback, WsPeerTarget, block_on_ring_ws, global_binary_ring_pool,
    spawn_on_ring_ws,
};
pub use return_hub::{
    DEFAULT_MAX_PENDING_RETURNS, DirectReturnEndpoint, DirectReturnRegistry,
    DirectReturnTicketGuard, LocalDirectReturnListener,
};
use ring::rand::{SecureRandom as _, SystemRandom};
use thiserror::Error;

/// Authenticated binary WebSocket endpoint for worker layer-range ring streaming.
pub const LAYER_RANGE_STREAM_PATH: &str = "/v1/flm/layer-range/stream";

/// Authenticated binary WebSocket endpoint receiving direct `Tail -> Head` return frames.
pub const LAYER_RANGE_RETURN_PATH: &str = "/v1/flm/layer-range/return";

/// Authenticated binary WebSocket endpoint for worker `Strata` shard ring streaming.
pub const STRATA_SHARD_STREAM_PATH: &str = "/v1/flm/strata-shard/stream";

/// Maximum binary WebSocket message and frame byte size (`64 MiB`) for activation batches.
pub const MAX_RING_WS_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// Default WebSocket TCP/TLS port for cleartext `ws://` endpoints.
pub const DEFAULT_WS_PORT: u16 = 80;

/// Default WebSocket TLS port for encrypted `wss://` endpoints.
pub const DEFAULT_WSS_PORT: u16 = 443;

const SCHEME_WS_PREFIX: &str = "ws://";
const SCHEME_WSS_PREFIX: &str = "wss://";
const SCHEME_HTTP_PREFIX: &str = "http://";
const SCHEME_HTTPS_PREFIX: &str = "https://";
const HOST_LOCALHOST: &str = "localhost";

/// Typed error across binary ring frame encoding, WebSocket pooling, and direct-return delivery.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RingStreamError {
    /// Malformed, truncated, corrupt, or oversized binary wire frame.
    #[error("binary ring codec error: {0}")]
    Codec(String),
    /// Malformed or unsupported HTTP/WebSocket peer URL.
    #[error("invalid ring WebSocket URL '{url}': {reason}")]
    InvalidUrl {
        /// Offending URL string.
        url: String,
        /// Validation diagnostic.
        reason: String,
    },
    /// HTTP upgrade to WebSocket was rejected with a non-101 HTTP status.
    #[error("ring WebSocket upgrade to '{url}' rejected with HTTP {status}: {reason}")]
    UpgradeRejected {
        /// Target WebSocket URL.
        url: String,
        /// HTTP status code returned by peer.
        status: u16,
        /// Optional status diagnostic.
        reason: String,
    },
    /// TCP, TLS, or WebSocket frame read/write failure.
    #[error("ring WebSocket transport error on '{url}': {reason}")]
    Transport {
        /// Target WebSocket URL.
        url: String,
        /// Underlying socket/protocol diagnostic.
        reason: String,
    },
    /// Structured application/worker error frame returned by a ring stage.
    #[error("ring worker failed with status {status_code}: {message}")]
    PeerError {
        /// HTTP-equivalent status code (`400`, `401`, `403`, `429`, `500`, `501`, `503`).
        status_code: u16,
        /// Diagnostic error text from the failing phone.
        message: String,
    },
    /// Timed out waiting for a multiplexed reply or direct tail return frame.
    #[error("ring WebSocket request to '{url}' timed out after {elapsed_ms} ms")]
    Timeout {
        /// Target WebSocket URL.
        url: String,
        /// Elapsed timeout budget in milliseconds.
        elapsed_ms: u64,
    },
    /// Inbound authentication failed on a return listener or peer handshake.
    #[error("ring WebSocket authentication failed: {0}")]
    AuthFailed(String),
    /// Pending request/return registry reached its bounded capacity.
    #[error("ring stream pending table full (max {max_pending} in-flight requests)")]
    CapacityExceeded {
        /// Configured upper bound on simultaneous pending entries.
        max_pending: usize,
    },
    /// Return frame carried an unknown `request_id` or forged `return_ticket`.
    #[error("rejected direct-return frame for request_id {request_id:#034x}: invalid capability")]
    TicketMismatch {
        /// Request identifier named by the rejected frame.
        request_id: u128,
    },
}

impl RingStreamError {
    /// Returns `true` when `RingTransportMode::Auto` may fall back from `BinaryDirect` to `BinaryChain`.
    #[must_use]
    pub fn allows_auto_direct_to_chain_fallback(&self) -> bool {
        match self {
            Self::PeerError {
                status_code: 403 | 502 | 503,
                message,
            } => message.contains("direct_return"),
            _ => false,
        }
    }

    /// Returns `true` when `RingTransportMode::Auto` may fall back from WebSocket to legacy HTTP `POST`.
    #[must_use]
    pub const fn allows_auto_ws_to_http_fallback(&self) -> bool {
        matches!(
            self,
            Self::UpgradeRejected {
                status: 400 | 404 | 405 | 426 | 501,
                ..
            }
        )
    }
}

/// Point-in-time snapshot of [`BinaryRingTelemetry`] counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BinaryRingTelemetrySnapshot {
    /// Outbound binary WebSocket forward frames transmitted by this head.
    pub ws_forward_frames: u64,
    /// Result frames delivered directly from the tail worker to this head's return channel.
    pub direct_return_frames: u64,
    /// Result frames received over multiplexed chained binary WebSocket responses.
    pub ws_chained_result_frames: u64,
    /// Requests sent over legacy HTTP `POST` (explicit `Http` mode or `Auto` fallback).
    pub http_fallback_requests: u64,
    /// Outbound 6-byte active Wi-Fi `KeepAlive` frames sent on ring sockets.
    pub keepalive_frames_sent: u64,
    /// Inbound 6-byte active Wi-Fi `KeepAlive` frames observed on ring/return sockets.
    pub keepalive_frames_received: u64,
    /// Forward frames serialized as `bf16` (including byte-aware `Auto` small decode steps).
    pub bf16_forward_frames: u64,
    /// Forward frames serialized as `q8_0` (including byte-aware `Auto` large batch/prefill steps).
    pub q8_0_forward_frames: u64,
}

/// Lock-free atomic transport telemetry counters and latest lap snapshot tracked by ring heads.
#[derive(Debug, Default)]
pub struct BinaryRingTelemetry {
    ws_forward_frames: AtomicU64,
    direct_return_frames: AtomicU64,
    ws_chained_result_frames: AtomicU64,
    http_fallback_requests: AtomicU64,
    keepalive: RingKeepAliveTelemetry,
    bf16_forward_frames: AtomicU64,
    q8_0_forward_frames: AtomicU64,
    latest_lap: Mutex<Option<RingLapTelemetrySnapshot>>,
}

impl BinaryRingTelemetry {
    /// Creates zero-initialized telemetry counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ws_forward_frames: AtomicU64::new(0),
            direct_return_frames: AtomicU64::new(0),
            ws_chained_result_frames: AtomicU64::new(0),
            http_fallback_requests: AtomicU64::new(0),
            keepalive: RingKeepAliveTelemetry::new(),
            bf16_forward_frames: AtomicU64::new(0),
            q8_0_forward_frames: AtomicU64::new(0),
            latest_lap: Mutex::new(None),
        }
    }

    /// Increments `ws_forward_frames` by `delta`.
    pub fn add_ws_forward_frames(&self, delta: u64) {
        self.ws_forward_frames.fetch_add(delta, Ordering::Relaxed);
    }

    /// Records `delta` forward frames emitted with wire activation format `dtype`.
    pub fn record_forward_dtype(&self, dtype: flm_engine::device::ActivationDType, delta: u64) {
        match dtype {
            flm_engine::device::ActivationDType::Bf16 => {
                self.bf16_forward_frames.fetch_add(delta, Ordering::Relaxed);
            }
            flm_engine::device::ActivationDType::Q8_0 => {
                self.q8_0_forward_frames.fetch_add(delta, Ordering::Relaxed);
            }
            flm_engine::device::ActivationDType::F16 | flm_engine::device::ActivationDType::F32 => {
            }
        }
    }

    /// Increments `direct_return_frames` by `1`.
    pub fn record_direct_return(&self) {
        self.direct_return_frames.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `ws_chained_result_frames` by `1`.
    pub fn record_ws_chained_result(&self) {
        self.ws_chained_result_frames
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `http_fallback_requests` by `1`.
    pub fn record_http_fallback(&self) {
        self.http_fallback_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one transmitted 6-byte `KeepAlive` frame.
    pub fn record_keepalive_sent(&self) {
        self.keepalive.record_sent();
    }

    /// Records one received 6-byte `KeepAlive` frame and updates `last_rx_epoch_ms`.
    pub fn record_keepalive_received(&self) {
        self.keepalive.record_received();
    }

    /// Returns the embedded keep-alive counter block.
    #[must_use]
    pub const fn keepalive(&self) -> &RingKeepAliveTelemetry {
        &self.keepalive
    }

    /// Stores the ground-truth per-lap worker compute and network-share snapshot.
    pub fn record_lap_telemetry(&self, lap_ms: f32, stage: RingStageTelemetry) {
        if stage.hop_count == 0 {
            return;
        }
        let snap = RingLapTelemetrySnapshot::from_stage(lap_ms, stage);
        match self.latest_lap.lock() {
            Ok(mut guard) => *guard = Some(snap),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "BinaryRingTelemetry latest_lap mutex poisoned");
                *poisoned.into_inner() = Some(snap);
            }
        }
    }

    /// Returns the most recently completed [`RingLapTelemetrySnapshot`], if any.
    #[must_use]
    pub fn latest_lap_telemetry(&self) -> Option<RingLapTelemetrySnapshot> {
        match self.latest_lap.lock() {
            Ok(guard) => *guard,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "BinaryRingTelemetry latest_lap mutex poisoned");
                *poisoned.into_inner()
            }
        }
    }

    /// Reads an atomic snapshot of all transport and keep-alive counters.
    #[must_use]
    pub fn snapshot(&self) -> BinaryRingTelemetrySnapshot {
        let ka = self.keepalive.snapshot();
        BinaryRingTelemetrySnapshot {
            ws_forward_frames: self.ws_forward_frames.load(Ordering::Relaxed),
            direct_return_frames: self.direct_return_frames.load(Ordering::Relaxed),
            ws_chained_result_frames: self.ws_chained_result_frames.load(Ordering::Relaxed),
            http_fallback_requests: self.http_fallback_requests.load(Ordering::Relaxed),
            keepalive_frames_sent: ka.keepalive_frames_sent,
            keepalive_frames_received: ka.keepalive_frames_received,
            bf16_forward_frames: self.bf16_forward_frames.load(Ordering::Relaxed),
            q8_0_forward_frames: self.q8_0_forward_frames.load(Ordering::Relaxed),
        }
    }
}

/// Parsed and validated components of a `ws://` or `wss://` endpoint URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedWsEndpoint {
    /// `true` for `wss://`, `false` for `ws://`.
    pub tls: bool,
    /// Unbracketed lowercase hostname or IP literal.
    pub host: String,
    /// Explicit or default TCP port (`1..=65535`).
    pub port: u16,
    /// Path component (always starts with `'/'`, excludes query/fragment).
    pub path: String,
    /// Normalized `http` or `https` base URL (`scheme://host:port`) for peer allowlist checks.
    pub http_origin_url: String,
}

impl ParsedWsEndpoint {
    /// Returns `true` when [`Self::host`] is a loopback IP (`127.0.0.0/8`, `::1`) or `localhost`.
    #[must_use]
    pub fn is_loopback(&self) -> bool {
        if self.host.eq_ignore_ascii_case(HOST_LOCALHOST) {
            return true;
        }
        match self.host.parse::<IpAddr>() {
            Ok(ip) => ip.is_loopback(),
            Err(_not_ip) => false,
        }
    }

    /// Formats `host:port` suitable for `tokio::net::lookup_host` (brackets IPv6 literals).
    #[must_use]
    pub fn socket_target(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

/// Parses and validates a `ws://` or `wss://` URL, rejecting whitespace, userinfo, backslashes,
/// query/fragment components, empty hosts, and port `0`.
///
/// # Errors
/// Returns [`RingStreamError::InvalidUrl`] when validation fails.
pub fn parse_ws_endpoint(raw_url: &str) -> Result<ParsedWsEndpoint, RingStreamError> {
    let bad = |reason: &str| RingStreamError::InvalidUrl {
        url: raw_url.to_owned(),
        reason: reason.to_owned(),
    };
    let trimmed = raw_url.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(bad("URL must be non-empty and contain no whitespace"));
    }
    if trimmed.contains('?') || trimmed.contains('#') || trimmed.contains('\\') {
        return Err(bad(
            "URL must not contain query, fragment, or backslash characters",
        ));
    }
    let (tls, after_scheme, default_port) = if trimmed
        .get(..SCHEME_WSS_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(SCHEME_WSS_PREFIX))
        && let Some(rest) = trimmed.get(SCHEME_WSS_PREFIX.len()..)
    {
        (true, rest, DEFAULT_WSS_PORT)
    } else if trimmed
        .get(..SCHEME_WS_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(SCHEME_WS_PREFIX))
        && let Some(rest) = trimmed.get(SCHEME_WS_PREFIX.len()..)
    {
        (false, rest, DEFAULT_WS_PORT)
    } else {
        return Err(bad("URL must start with ws:// or wss://"));
    };

    let (authority, path) = match after_scheme.find('/') {
        Some(slash_idx) => {
            let auth = after_scheme.get(..slash_idx).unwrap_or("");
            let p = after_scheme.get(slash_idx..).unwrap_or("/");
            (auth, p)
        }
        None => (after_scheme, "/"),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(bad("URL authority must be non-empty without userinfo"));
    }
    let (host, port) = if let Some(v6_rest) = authority.strip_prefix('[') {
        let Some((v6_host, after_bracket)) = v6_rest.split_once(']') else {
            return Err(bad("unterminated bracketed IPv6 literal"));
        };
        let parsed_port = if after_bracket.is_empty() {
            default_port
        } else if let Some(port_s) = after_bracket.strip_prefix(':') {
            port_s.parse::<u16>().map_err(|_e| bad("invalid port"))?
        } else {
            return Err(bad("unexpected trailing characters after IPv6 host"));
        };
        (v6_host.to_ascii_lowercase(), parsed_port)
    } else if let Some((h, port_s)) = authority.rsplit_once(':') {
        let parsed_port = port_s.parse::<u16>().map_err(|_e| bad("invalid port"))?;
        (h.to_ascii_lowercase(), parsed_port)
    } else {
        (authority.to_ascii_lowercase(), default_port)
    };
    if host.is_empty() || port == 0 {
        return Err(bad("host must be non-empty and port must be non-zero"));
    }
    let http_scheme = if tls { "https" } else { "http" };
    let bracketed = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.clone()
    };
    Ok(ParsedWsEndpoint {
        tls,
        host,
        port,
        path: path.to_owned(),
        http_origin_url: format!("{http_scheme}://{bracketed}:{port}"),
    })
}

/// Converts a peer `http://`, `https://`, `ws://`, or `wss://` endpoint URL into a canonical
/// WebSocket URL ending with `stream_path` (stripping any existing path on `peer_url`).
///
/// # Errors
/// Returns [`RingStreamError::InvalidUrl`] when `peer_url` is invalid.
pub fn http_to_ws_endpoint(peer_url: &str, stream_path: &str) -> Result<String, RingStreamError> {
    let trimmed = peer_url.trim();
    let candidate = if trimmed
        .get(..SCHEME_HTTPS_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(SCHEME_HTTPS_PREFIX))
        && let Some(rest) = trimmed.get(SCHEME_HTTPS_PREFIX.len()..)
    {
        format!("{SCHEME_WSS_PREFIX}{rest}")
    } else if trimmed
        .get(..SCHEME_HTTP_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(SCHEME_HTTP_PREFIX))
        && let Some(rest) = trimmed.get(SCHEME_HTTP_PREFIX.len()..)
    {
        format!("{SCHEME_WS_PREFIX}{rest}")
    } else {
        trimmed.to_owned()
    };
    let parsed = parse_ws_endpoint(&candidate)?;
    let ws_scheme = if parsed.tls { "wss" } else { "ws" };
    let target = parsed.socket_target();
    Ok(format!("{ws_scheme}://{target}{stream_path}"))
}

/// Generates a cryptographically strong 128-bit non-zero identifier or single-use capability.
///
/// # Errors
/// Returns [`RingStreamError::Transport`] if the OS CSPRNG fails.
pub fn generate_capability_u128() -> Result<u128, RingStreamError> {
    let rng = SystemRandom::new();
    let mut buf = [0_u8; 16];
    rng.fill(&mut buf)
        .map_err(|_err| RingStreamError::Transport {
            url: "csprng".to_owned(),
            reason: "SystemRandom failed generating 128-bit ring capability".to_owned(),
        })?;
    let val = u128::from_le_bytes(buf);
    Ok(if val == 0 { 1 } else { val })
}

/// Compares two 128-bit return tickets in constant time without early exit.
#[must_use]
pub fn constant_time_eq_u128(lhs: u128, rhs: u128) -> bool {
    constant_time_eq_bytes(&lhs.to_le_bytes(), &rhs.to_le_bytes())
}

/// Compares two byte slices in constant time without short-circuiting on content.
#[must_use]
pub fn constant_time_eq_bytes(lhs: &[u8], rhs: &[u8]) -> bool {
    if lhs.len() != rhs.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}

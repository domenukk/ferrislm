//! Pooled `.tcp_nodelay(true)` keep-alive HTTP ring transport shared by worker-to-worker hop
//! chaining (`handle_strata_shard_forward`) and head-to-ring dispatch (`StrataPipelineBackend`).

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Mutex, OnceLock},
    time::Duration,
};

use flm_common::{Error, Result};
use flm_config::placement::RemoteLayerRangePeerConfig;
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_END_LAYER,
    HEADER_FLM_RING_HOPS, HEADER_FLM_SESSION, HEADER_START_LAYER, RingHopSpec,
};
use flm_model::strata::forward::StrataShardBatchPacket;
use flm_runtime::{
    layer_range_placement::resolve_peer_auth,
    remote_layer_range::{REMOTE_LAYER_RANGE_MAX_TRANSIENT_RETRIES, RemotePeerAuth},
};
use thiserror::Error;

use super::{
    HEADER_FLM_RING_DEPTH, STRATA_COLD_SESSION_DIAGNOSTIC, encode_strata_batch_packet,
    strata_error_to_api, validate_strata_activation_dtype,
};
#[cfg(feature = "client")]
use crate::state::AppState;
use crate::{error::ApiError, names};

/// HTTP connect timeout for outbound peer-to-peer Strata ring hops.
#[cfg(feature = "client")]
const STRATA_RING_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Idle connection retention window in the shared `.tcp_nodelay(true)` keep-alive pool.
#[cfg(feature = "client")]
const STRATA_RING_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(90);
/// Maximum pooled keep-alive sockets per downstream phone origin.
#[cfg(feature = "client")]
const STRATA_RING_POOL_MAX_IDLE_PER_HOST: usize = 8;
/// Base timeout in seconds for a Strata shard ring forward request.
#[cfg(feature = "client")]
const STRATA_RING_BASE_TIMEOUT_SECS: u64 = 30;
/// Additional timeout in seconds added per downstream stage in a Strata ring chain
/// (allows cold first-token HTTP `206` Range shard cache warmup across multi-phone rings).
#[cfg(feature = "client")]
const STRATA_RING_PER_STAGE_TIMEOUT_SECS: u64 = 24;
/// Maximum depth-scaled ring timeout in seconds (`10 min`) for 20..64-phone prefill chains.
#[cfg(feature = "client")]
const STRATA_RING_MAX_TIMEOUT_SECS: u64 = 600;
/// Maximum pinned-certificate `reqwest::Client` instances cached per process.
#[cfg(feature = "client")]
const MAX_CACHED_PINNED_STRATA_CLIENTS: usize = 64;
/// Short retry backoff between transient Wi-Fi/LAN transport attempts.
#[cfg(feature = "client")]
const STRATA_RETRY_BACKOFF: Duration = Duration::from_millis(20);
/// Timeout when probing `/health` to pinpoint a dropped phone inside a ring chain.
#[cfg(feature = "client")]
const RING_HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// Maximum peer error body bytes echoed in diagnostics.
#[cfg(feature = "client")]
const MAX_PEER_ERROR_BYTES: usize = 2048;

/// Typed transport and protocol error for a remote Strata shard hop.
#[derive(Debug, Error)]
pub enum StrataRemoteShardError {
    /// Invalid peer URL or unsupported configuration.
    #[error("invalid Strata shard peer configuration for '{url}': {reason}")]
    Config {
        /// Peer URL.
        url: String,
        /// Failure detail.
        reason: String,
    },
    /// Network connect, timeout, or body read failure.
    #[error("Strata shard request to '{url}' failed: {reason}")]
    Transport {
        /// Target URL.
        url: String,
        /// Underlying network diagnostic.
        reason: String,
    },
    /// Non-2xx HTTP status returned by a worker shard or downstream ring hop.
    #[error("Strata shard peer '{url}' returned HTTP {status}: {body}")]
    PeerStatus {
        /// Target URL.
        url: String,
        /// HTTP status code.
        status: u16,
        /// Truncated diagnostic response body.
        body: String,
    },
    /// Missing/invalid response header, range mismatch, or corrupt `STSB` wire frame.
    #[error("Strata shard protocol mismatch from '{url}': {reason}")]
    Protocol {
        /// Target URL.
        url: String,
        /// Mismatch reason.
        reason: String,
    },
}

impl StrataRemoteShardError {
    pub(super) const fn is_failover_eligible(&self) -> bool {
        match self {
            Self::Transport { .. } | Self::Protocol { .. } => true,
            Self::PeerStatus { status, .. } => *status >= 500 || *status == 408 || *status == 429,
            Self::Config { .. } => false,
        }
    }

    pub(super) fn is_cold_standby_rejection(&self, start_pos: usize) -> bool {
        start_pos > 0
            && matches!(
                self,
                Self::PeerStatus { status: 400, body, .. }
                    if body.contains(STRATA_COLD_SESSION_DIAGNOSTIC)
            )
    }

    pub(super) fn is_unconfigured_ring_neighbor(&self) -> bool {
        matches!(self, Self::PeerStatus { status: 403, body, .. } if body.contains("ring hop"))
    }

    pub(super) fn into_core_error(self) -> Error {
        match self {
            Self::Config { .. } => Error::Config(self.to_string()),
            Self::Transport { .. } | Self::PeerStatus { .. } | Self::Protocol { .. } => {
                Error::Compute(self.to_string())
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct StrataRemotePeer {
    pub(super) base_url: String,
    pub(super) forward_url: String,
    pub(super) range: Range<usize>,
    pub(super) dtype: ActivationDType,
    pub(super) bearer_token: Option<String>,
    pub(super) tls_cert_fp: Option<String>,
    pub(super) max_retries: usize,
}

impl StrataRemotePeer {
    pub(super) fn from_peer_config(
        peer: &RemoteLayerRangePeerConfig,
        tls_cert_fp: Option<String>,
        dtype: ActivationDType,
    ) -> Result<Self> {
        let valid_dtype = validate_strata_activation_dtype(dtype)?;
        let auth = resolve_peer_auth(peer).map_err(Error::from)?;
        let bearer_token = match auth {
            RemotePeerAuth::None => None,
            RemotePeerAuth::Bearer(tok) => Some(tok),
        };
        crate::cluster_tls::validate_cluster_peer_transport(
            &peer.url,
            tls_cert_fp.as_deref(),
            bearer_token.is_some(),
        )
        .map_err(Error::Config)?;
        let base_url = peer.url.trim().trim_end_matches('/').to_owned();
        let forward_url = resolve_strata_forward_url(&base_url);
        Ok(Self {
            base_url,
            forward_url,
            range: peer.layers.start..peer.layers.end,
            dtype: valid_dtype,
            bearer_token,
            tls_cert_fp,
            max_retries: REMOTE_LAYER_RANGE_MAX_TRANSIENT_RETRIES,
        })
    }

    pub(super) fn with_dtype(&self, dtype: ActivationDType) -> Self {
        let mut cloned = self.clone();
        cloned.dtype = dtype;
        cloned
    }

    pub(super) fn as_ring_hop_with_dtype(&self, dtype: ActivationDType) -> RingHopSpec {
        RingHopSpec {
            endpoint: self.base_url.clone(),
            start_layer: self.range.start,
            end_layer: self.range.end,
            dtype,
            bearer_token: self.bearer_token.clone(),
        }
    }
}

pub(super) fn resolve_strata_forward_url(endpoint: &str) -> String {
    let trimmed = endpoint.trim().trim_end_matches('/');
    if trimmed.ends_with(names::PATH_V1_FLM_STRATA_SHARD_FORWARD) {
        trimmed.to_owned()
    } else if let Some(prefix) = trimmed.strip_suffix(names::PATH_V1_FLM_LAYER_RANGE_FORWARD) {
        format!("{prefix}{}", names::PATH_V1_FLM_STRATA_SHARD_FORWARD)
    } else {
        format!("{trimmed}{}", names::PATH_V1_FLM_STRATA_SHARD_FORWARD)
    }
}

/// Computes the depth-scaled Strata ring forward timeout:
/// `30s + 24s * (remaining_hops_len + 1)`, capped at `600s`.
#[cfg(feature = "client")]
#[must_use]
pub fn compute_strata_ring_timeout(remaining_hops_len: usize) -> Duration {
    let stages = remaining_hops_len.saturating_add(1) as u64;
    let secs = STRATA_RING_BASE_TIMEOUT_SECS
        .saturating_add(STRATA_RING_PER_STAGE_TIMEOUT_SECS.saturating_mul(stages))
        .min(STRATA_RING_MAX_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

#[cfg(feature = "client")]
pub(super) fn shared_strata_http_client() -> std::result::Result<reqwest::Client, String> {
    static CLIENT: OnceLock<std::result::Result<reqwest::Client, String>> = OnceLock::new();
    let init = CLIENT.get_or_init(|| {
        match rustls::crypto::CryptoProvider::install_default(
            rustls::crypto::aws_lc_rs::default_provider(),
        ) {
            Ok(()) => tracing::debug!("installed rustls crypto provider for Strata ring client"),
            Err(err) => tracing::trace!(error = ?err, "rustls crypto provider already active"),
        }
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .tcp_nodelay(true)
            .connect_timeout(STRATA_RING_CONNECT_TIMEOUT)
            .pool_idle_timeout(STRATA_RING_POOL_IDLE_TIMEOUT)
            .pool_max_idle_per_host(STRATA_RING_POOL_MAX_IDLE_PER_HOST)
            .build()
            .map_err(|err| format!("failed building pooled Strata ring HTTP client: {err}"))
    });
    match init {
        Ok(client) => Ok(client.clone()),
        Err(msg) => Err(msg.clone()),
    }
}

#[cfg(feature = "client")]
pub(super) fn shared_pinned_strata_http_client(
    fingerprint: &str,
) -> std::result::Result<reqwest::Client, String> {
    static PINNED: OnceLock<Mutex<BTreeMap<String, reqwest::Client>>> = OnceLock::new();
    let key = fingerprint.trim().to_ascii_lowercase();
    let cache = PINNED.get_or_init(|| Mutex::new(BTreeMap::new()));
    match cache.lock() {
        Ok(guard) => {
            if let Some(found) = guard.get(&key) {
                return Ok(found.clone());
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "Pinned Strata TLS client cache mutex poisoned on read");
        }
    }
    let client = crate::cluster_tls::build_pinned_peer_http_client(
        fingerprint,
        STRATA_RING_CONNECT_TIMEOUT,
        None,
    )?;
    match cache.lock() {
        Ok(mut guard) => {
            if guard.len() >= MAX_CACHED_PINNED_STRATA_CLIENTS
                && !guard.contains_key(&key)
                && let Some(evict_key) = guard.keys().next().cloned()
            {
                guard.remove(&evict_key);
            }
            guard.insert(key, client.clone());
        }
        Err(err) => {
            tracing::warn!(error = %err, "Pinned Strata TLS client cache mutex poisoned on write");
        }
    }
    Ok(client)
}

#[cfg(feature = "client")]
fn parse_resp_usize(
    headers: &reqwest::header::HeaderMap,
    url: &str,
    name: &'static str,
) -> std::result::Result<usize, StrataRemoteShardError> {
    let raw = headers
        .get(name)
        .ok_or_else(|| StrataRemoteShardError::Protocol {
            url: url.to_owned(),
            reason: format!("missing response header '{name}'"),
        })?
        .to_str()
        .map_err(|err| StrataRemoteShardError::Protocol {
            url: url.to_owned(),
            reason: format!("invalid UTF-8 in '{name}': {err}"),
        })?;
    raw.trim()
        .parse::<usize>()
        .map_err(|err| StrataRemoteShardError::Protocol {
            url: url.to_owned(),
            reason: format!("invalid integer in '{name}': {err}"),
        })
}

#[cfg(feature = "client")]
fn decode_and_verify_reply(
    url: &str,
    headers: &reqwest::header::HeaderMap,
    bytes: &[u8],
    sent: &StrataShardBatchPacket,
    want_start: usize,
    want_end: usize,
) -> std::result::Result<(StrataShardBatchPacket, usize), StrataRemoteShardError> {
    let got_start = parse_resp_usize(headers, url, HEADER_START_LAYER)?;
    let got_end = parse_resp_usize(headers, url, HEADER_END_LAYER)?;
    if got_start != want_start || got_end != want_end {
        return Err(StrataRemoteShardError::Protocol {
            url: url.to_owned(),
            reason: format!(
                "executed [{got_start}..{got_end}) instead of [{want_start}..{want_end})"
            ),
        });
    }
    let decoded = StrataShardBatchPacket::decode_wire(bytes).map_err(|err| {
        StrataRemoteShardError::Protocol {
            url: url.to_owned(),
            reason: err.to_string(),
        }
    })?;
    if decoded.batch_tokens != sent.batch_tokens
        || decoded.hc_dim != sent.hc_dim
        || (decoded.ple_dim != 0 && decoded.ple_dim != sent.ple_dim)
    {
        return Err(StrataRemoteShardError::Protocol {
            url: url.to_owned(),
            reason: format!(
                "shape mismatch: got (tokens={}, hc={}, ple={}), expected (tokens={}, hc={}, ple={})",
                decoded.batch_tokens,
                decoded.hc_dim,
                decoded.ple_dim,
                sent.batch_tokens,
                sent.hc_dim,
                sent.ple_dim
            ),
        });
    }
    Ok((decoded, got_end))
}

#[cfg(feature = "client")]
pub(super) async fn forward_downstream_strata_hop(
    state: &AppState,
    next_hop: &RingHopSpec,
    packet: &StrataShardBatchPacket,
    session_id: Option<&str>,
    remaining_hops: &[RingHopSpec],
    next_depth: usize,
) -> std::result::Result<(StrataShardBatchPacket, usize), ApiError> {
    let hop_origin =
        crate::cluster_tls::canonical_peer_origin(&next_hop.endpoint).ok_or_else(|| {
            ApiError::invalid_parameter(
                HEADER_FLM_RING_HOPS,
                format!("invalid ring hop URL '{}'", next_hop.endpoint),
            )
        })?;
    let matched_peer = state.cluster_pool.peers_snapshot().into_iter().find(|p| {
        crate::cluster_tls::canonical_peer_origin(&p.config.url).as_ref() == Some(&hop_origin)
    });
    let has_bearer = next_hop
        .bearer_token
        .as_deref()
        .is_some_and(|tok| !tok.trim().is_empty());
    let peer_fp = matched_peer
        .as_ref()
        .and_then(|p| p.config.tls_cert_fp.as_deref());
    crate::cluster_tls::validate_cluster_peer_transport(&next_hop.endpoint, peer_fp, has_bearer)
        .map_err(|err| ApiError::internal(err, names::ERROR_TYPE_INFERENCE))?;

    let client = match peer_fp {
        Some(fp) => shared_pinned_strata_http_client(fp),
        None => shared_strata_http_client(),
    }
    .map_err(|err| ApiError::internal(err, names::ERROR_TYPE_INFERENCE))?;

    let url = resolve_strata_forward_url(&next_hop.endpoint);
    let wire_body =
        encode_strata_batch_packet(packet, next_hop.dtype).map_err(|e| strata_error_to_api(&e))?;
    let mut req = client
        .post(&url)
        .timeout(compute_strata_ring_timeout(remaining_hops.len()))
        .header(reqwest::header::CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_START_LAYER, next_hop.start_layer.to_string())
        .header(HEADER_END_LAYER, next_hop.end_layer.to_string())
        .header(HEADER_ACTIVATION_DTYPE, next_hop.dtype.as_str())
        .header(HEADER_FLM_RING_DEPTH, next_depth.to_string())
        .body(wire_body);
    if let Some(sid) = session_id {
        req = req.header(HEADER_FLM_SESSION, sid);
    }
    if !remaining_hops.is_empty() {
        let hops_json = serde_json::to_string(remaining_hops).map_err(|err| {
            ApiError::internal(
                format!("failed serializing downstream Strata ring hops: {err}"),
                names::ERROR_TYPE_INFERENCE,
            )
        })?;
        req = req.header(HEADER_FLM_RING_HOPS, hops_json);
    }
    if let Some(ref bearer) = next_hop.bearer_token
        && !bearer.trim().is_empty()
    {
        req = req.bearer_auth(bearer.trim());
    }

    let resp = req.send().await.map_err(|err| {
        ApiError::internal(
            format!("downstream strata ring hop '{url}' failed: {err}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })?;
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let resp_bytes = resp.bytes().await.map_err(|err| {
        ApiError::internal(
            format!("failed reading downstream strata ring hop '{url}' response: {err}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })?;
    if !status.is_success() {
        let detail = String::from_utf8_lossy(&resp_bytes);
        let msg = format!("downstream strata ring hop '{url}' returned HTTP {status}: {detail}");
        return Err(match status.as_u16() {
            400 => ApiError::bad_request(msg),
            401 => ApiError::unauthorized(msg),
            403 => ApiError::forbidden(msg),
            404 => ApiError::not_found(msg),
            413 => ApiError::PayloadTooLarge { message: msg },
            429 => ApiError::rate_limited(msg, None, Some(1)),
            _ => ApiError::internal(msg, names::ERROR_TYPE_INFERENCE),
        });
    }
    let want_end = remaining_hops
        .last()
        .map_or(next_hop.end_layer, |last| last.end_layer);
    decode_and_verify_reply(
        &url,
        &resp_headers,
        &resp_bytes,
        packet,
        next_hop.start_layer,
        want_end,
    )
    .map_err(|err| ApiError::internal(err.to_string(), names::ERROR_TYPE_INFERENCE))
}

#[cfg(feature = "client")]
struct StrataHttpJob {
    peer: StrataRemotePeer,
    packet: StrataShardBatchPacket,
    session_id: Option<String>,
    downstream_hops: Vec<RingHopSpec>,
    reply: std::sync::mpsc::SyncSender<
        std::result::Result<StrataShardBatchPacket, StrataRemoteShardError>,
    >,
}

#[cfg(feature = "client")]
enum StrataDriverCmd {
    Forward(Box<StrataHttpJob>),
    Health {
        base_url: String,
        tls_cert_fp: Option<String>,
        reply: std::sync::mpsc::SyncSender<bool>,
    },
}

#[cfg(feature = "client")]
fn shared_strata_driver()
-> std::result::Result<tokio::sync::mpsc::UnboundedSender<StrataDriverCmd>, String> {
    static DRIVER: OnceLock<
        std::result::Result<tokio::sync::mpsc::UnboundedSender<StrataDriverCmd>, String>,
    > = OnceLock::new();
    let res = DRIVER.get_or_init(|| {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<StrataDriverCmd>();
        let spawn_res = std::thread::Builder::new()
            .name("flm-strata-ring".to_owned())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(err) => {
                        tracing::error!(error = %err, "Failed starting Strata HTTP runtime");
                        return;
                    }
                };
                rt.block_on(async move {
                    while let Some(cmd) = rx.recv().await {
                        match cmd {
                            StrataDriverCmd::Forward(job) => {
                                tokio::spawn(async move {
                                    let out = execute_strata_http_job(
                                        &job.peer,
                                        &job.packet,
                                        job.session_id.as_deref(),
                                        &job.downstream_hops,
                                    )
                                    .await;
                                    if let Err(err) = job.reply.send(out) {
                                        tracing::trace!(error = %err, "Strata caller closed reply");
                                    }
                                });
                            }
                            StrataDriverCmd::Health {
                                base_url,
                                tls_cert_fp,
                                reply,
                            } => {
                                tokio::spawn(async move {
                                    let healthy =
                                        probe_peer_health_async(&base_url, tls_cert_fp.as_deref())
                                            .await;
                                    if let Err(err) = reply.send(healthy) {
                                        tracing::trace!(error = %err, "Strata health caller gone");
                                    }
                                });
                            }
                        }
                    }
                });
            });
        match spawn_res {
            Ok(_handle) => Ok(tx),
            Err(err) => Err(format!(
                "failed spawning Strata HTTP transport thread: {err}"
            )),
        }
    });
    match res {
        Ok(sender) => Ok(sender.clone()),
        Err(msg) => Err(msg.clone()),
    }
}

#[cfg(feature = "client")]
async fn probe_peer_health_async(base_url: &str, tls_cert_fp: Option<&str>) -> bool {
    let client_res = match tls_cert_fp {
        Some(fp) => shared_pinned_strata_http_client(fp),
        None => shared_strata_http_client(),
    };
    let client = match client_res {
        Ok(c) => c,
        Err(err) => {
            tracing::debug!(error = %err, "Strata health probe client init failed");
            return false;
        }
    };
    let health_url = format!("{}{}", base_url.trim_end_matches('/'), names::PATH_HEALTH);
    match client
        .get(&health_url)
        .timeout(RING_HEALTH_PROBE_TIMEOUT)
        .send()
        .await
    {
        Ok(resp) => resp.status().is_success(),
        Err(err) => {
            tracing::debug!(url = %health_url, error = %err, "Strata peer health probe failed");
            false
        }
    }
}

#[cfg(feature = "client")]
async fn execute_strata_http_job(
    peer: &StrataRemotePeer,
    packet: &StrataShardBatchPacket,
    session_id: Option<&str>,
    downstream_hops: &[RingHopSpec],
) -> std::result::Result<StrataShardBatchPacket, StrataRemoteShardError> {
    let client = match peer.tls_cert_fp.as_deref() {
        Some(fp) => shared_pinned_strata_http_client(fp),
        None => shared_strata_http_client(),
    }
    .map_err(|reason| StrataRemoteShardError::Config {
        url: peer.forward_url.clone(),
        reason,
    })?;
    let wire_body = encode_strata_batch_packet(packet, peer.dtype).map_err(|err| {
        StrataRemoteShardError::Config {
            url: peer.forward_url.clone(),
            reason: err.to_string(),
        }
    })?;
    let encoded_hops = if downstream_hops.is_empty() {
        None
    } else {
        Some(serde_json::to_string(downstream_hops).map_err(|err| {
            StrataRemoteShardError::Config {
                url: peer.forward_url.clone(),
                reason: format!("failed encoding ring hops JSON: {err}"),
            }
        })?)
    };
    let req_timeout = compute_strata_ring_timeout(downstream_hops.len());
    let want_end = downstream_hops
        .last()
        .map_or(peer.range.end, |last| last.end_layer);

    let mut last_err: Option<StrataRemoteShardError> = None;
    let mut http_reply: Option<(reqwest::StatusCode, reqwest::header::HeaderMap, Vec<u8>)> = None;
    for attempt in 0..=peer.max_retries {
        if attempt > 0 {
            tokio::time::sleep(STRATA_RETRY_BACKOFF).await;
        }
        let mut builder = client
            .post(&peer.forward_url)
            .timeout(req_timeout)
            .header(reqwest::header::CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
            .header(HEADER_START_LAYER, peer.range.start.to_string())
            .header(HEADER_END_LAYER, peer.range.end.to_string())
            .header(HEADER_ACTIVATION_DTYPE, peer.dtype.as_str());
        if let Some(sid) = session_id {
            builder = builder.header(HEADER_FLM_SESSION, sid);
        }
        if let Some(ref hops_json) = encoded_hops {
            builder = builder.header(HEADER_FLM_RING_HOPS, hops_json);
        }
        if let Some(ref token) = peer.bearer_token
            && !token.trim().is_empty()
        {
            builder = builder.bearer_auth(token.trim());
        }
        match builder.body(wire_body.clone()).send().await {
            Ok(resp) => {
                let status = resp.status();
                let headers = resp.headers().clone();
                match resp.bytes().await {
                    Ok(bytes) => {
                        if matches!(status.as_u16(), 502..=504) && attempt < peer.max_retries {
                            continue;
                        }
                        http_reply = Some((status, headers, bytes.to_vec()));
                        break;
                    }
                    Err(err) => {
                        let retryable = (err.is_connect() || err.is_timeout() || err.is_body())
                            && attempt < peer.max_retries;
                        last_err = Some(StrataRemoteShardError::Transport {
                            url: peer.forward_url.clone(),
                            reason: err.to_string(),
                        });
                        if !retryable {
                            break;
                        }
                    }
                }
            }
            Err(err) => {
                let retryable = (err.is_connect() || err.is_timeout() || err.is_request())
                    && attempt < peer.max_retries;
                last_err = Some(StrataRemoteShardError::Transport {
                    url: peer.forward_url.clone(),
                    reason: err.to_string(),
                });
                if !retryable {
                    break;
                }
            }
        }
    }

    let Some((status, headers, bytes)) = http_reply else {
        return Err(
            last_err.unwrap_or_else(|| StrataRemoteShardError::PeerStatus {
                url: peer.forward_url.clone(),
                status: 503,
                body: "Strata shard hop exhausted retries".to_owned(),
            }),
        );
    };
    if !status.is_success() {
        let cap = bytes.len().min(MAX_PEER_ERROR_BYTES);
        let snippet = bytes.get(..cap).unwrap_or(&[]);
        return Err(StrataRemoteShardError::PeerStatus {
            url: peer.forward_url.clone(),
            status: status.as_u16(),
            body: String::from_utf8_lossy(snippet).into_owned(),
        });
    }
    let (decoded, _end) = decode_and_verify_reply(
        &peer.forward_url,
        &headers,
        &bytes,
        packet,
        peer.range.start,
        want_end,
    )?;
    Ok(decoded)
}

pub(super) fn post_strata_shard_blocking(
    peer: &StrataRemotePeer,
    packet: &StrataShardBatchPacket,
    session_id: Option<&str>,
    downstream_hops: &[RingHopSpec],
) -> std::result::Result<StrataShardBatchPacket, StrataRemoteShardError> {
    #[cfg(feature = "client")]
    {
        let driver = shared_strata_driver().map_err(|reason| StrataRemoteShardError::Config {
            url: peer.forward_url.clone(),
            reason,
        })?;
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .send(StrataDriverCmd::Forward(Box::new(StrataHttpJob {
                peer: peer.clone(),
                packet: packet.clone(),
                session_id: session_id.map(str::to_owned),
                downstream_hops: downstream_hops.to_vec(),
                reply: reply_tx,
            })))
            .map_err(|err| StrataRemoteShardError::Transport {
                url: peer.forward_url.clone(),
                reason: format!("Strata HTTP driver unavailable: {err}"),
            })?;
        reply_rx
            .recv()
            .map_err(|err| StrataRemoteShardError::Transport {
                url: peer.forward_url.clone(),
                reason: format!("Strata HTTP driver task terminated: {err}"),
            })?
    }
    #[cfg(not(feature = "client"))]
    {
        tracing::debug!(
            url = %peer.forward_url,
            tokens = packet.batch_tokens,
            has_session = session_id.is_some(),
            hops = downstream_hops.len(),
            "Strata remote shard forward called without client feature"
        );
        Err(StrataRemoteShardError::Config {
            url: peer.forward_url.clone(),
            reason: "flm-serve compiled without 'client' feature".to_owned(),
        })
    }
}

pub(super) fn probe_strata_peer_health_blocking(peer: &StrataRemotePeer) -> bool {
    #[cfg(feature = "client")]
    {
        let Ok(driver) = shared_strata_driver() else {
            return false;
        };
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        if let Err(err) = driver.send(StrataDriverCmd::Health {
            base_url: peer.base_url.clone(),
            tls_cert_fp: peer.tls_cert_fp.clone(),
            reply: tx,
        }) {
            tracing::debug!(error = %err, "Failed dispatching Strata health check");
            return false;
        }
        match rx.recv() {
            Ok(healthy) => healthy,
            Err(err) => {
                tracing::debug!(error = %err, "Strata health check channel closed");
                false
            }
        }
    }
    #[cfg(not(feature = "client"))]
    {
        tracing::trace!(url = %peer.base_url, "Health probe skipped without client feature");
        false
    }
}

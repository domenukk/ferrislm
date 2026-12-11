//! Downstream ring-hop validation and forwarding for `POST /v1/flm/layer-range/forward` (`B-08`).

#![forbid(unsafe_code)]

use axum::http::{HeaderMap, header::CONTENT_TYPE};
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
    HEADER_END_LAYER, HEADER_EXECUTED_DEVICE, HEADER_FLM_RING_HOPS, HEADER_FLM_SPEC_SNAPSHOTS,
    HEADER_FLM_SPEC_SNAPSHOTS_ENABLED, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS, HEADER_START_LAYER,
    RemoteLayerRangeRequest, RemoteLayerRangeResponse, RingHopSpec,
    layer_range::{
        HEADER_FLM_AUX_BYTES, LayerRangeAuxiliaryState, MAX_AUX_WIRE_BYTES,
        compute_layer_range_request_timeout, total_chain_layers,
    },
};

use super::{
    HEADER_FLM_RING_DEPTH, MAX_RING_HOPS, executor_error_to_api, header_str, header_usize,
};
use crate::{error::ApiError, names, state::AppState};

pub(super) fn parse_ring_depth_header(headers: &HeaderMap) -> Result<usize, ApiError> {
    let Some(val) = headers.get(HEADER_FLM_RING_DEPTH) else {
        return Ok(0);
    };
    let raw = val
        .to_str()
        .map_err(|e| ApiError::invalid_parameter(HEADER_FLM_RING_DEPTH, e.to_string()))?;
    let depth = raw
        .trim()
        .parse::<usize>()
        .map_err(|e| ApiError::invalid_parameter(HEADER_FLM_RING_DEPTH, e.to_string()))?;
    if depth >= MAX_RING_HOPS {
        return Err(ApiError::forbidden(format!(
            "ring hop depth ({depth}) reached or exceeded maximum allowed ({MAX_RING_HOPS})"
        )));
    }
    Ok(depth)
}

pub(super) fn validate_configured_ring_hops(
    state: &AppState,
    hops: &[RingHopSpec],
    incoming_depth: usize,
) -> Result<(), ApiError> {
    if incoming_depth.saturating_add(hops.len()) > MAX_RING_HOPS {
        return Err(ApiError::forbidden(format!(
            "ring hop depth ({incoming_depth}) plus downstream hops ({}) exceeds maximum ({MAX_RING_HOPS})",
            hops.len()
        )));
    }
    let mut seen_origins = std::collections::HashSet::with_capacity(hops.len() + 1);
    let self_scheme = if state.config.tls_cert.is_some() {
        "https"
    } else {
        "http"
    };
    if state.config.port != 0 {
        let self_host = state
            .config
            .host
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or_else(|| state.config.host.trim())
            .to_ascii_lowercase();
        seen_origins.insert((self_scheme.to_owned(), self_host, state.config.port));
    }

    for (hop_idx, hop) in hops.iter().enumerate() {
        validate_ring_hop_base_url(&hop.endpoint)?;
        let Some(origin) = crate::cluster_tls::canonical_peer_origin(&hop.endpoint) else {
            return Err(ApiError::invalid_parameter(
                HEADER_FLM_RING_HOPS,
                format!("invalid ring hop URL '{}'", hop.endpoint),
            ));
        };
        if !seen_origins.insert(origin) {
            return Err(ApiError::bad_request(format!(
                "duplicate or cyclic ring hop origin in {HEADER_FLM_RING_HOPS}: '{}'",
                hop.endpoint
            )));
        }
        // O(1) ring topology authorization: this worker only opens an outbound connection to
        // `hops[0]` (its immediate downstream neighbor); each subsequent phone enforces its own
        // `hops[0]` allowlist check before forwarding, avoiding O(N^2) peer lists on 20..64 phones.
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

pub(super) fn validate_ring_hop_base_url(base_url: &str) -> Result<(), ApiError> {
    let trimmed = base_url.trim();
    let lower = trimmed.to_ascii_lowercase();
    let has_http_scheme =
        lower.starts_with(names::PREFIX_HTTP) || lower.starts_with(names::PREFIX_HTTPS);
    let has_host =
        crate::config::extract_host_from_url(trimmed).is_some_and(|host| !host.is_empty());
    if !has_http_scheme || !has_host {
        return Err(ApiError::invalid_parameter(
            HEADER_FLM_RING_HOPS,
            format!(
                "ring hop endpoint '{base_url}' must start with http:// or https:// and contain a non-empty host"
            ),
        ));
    }
    Ok(())
}

pub(super) fn parse_and_validate_ring_hops(
    headers: &HeaderMap,
) -> Result<Vec<RingHopSpec>, ApiError> {
    let Some(v) = headers.get(HEADER_FLM_RING_HOPS) else {
        return Ok(Vec::new());
    };
    let raw = v
        .to_str()
        .map_err(|e| ApiError::invalid_parameter(HEADER_FLM_RING_HOPS, e.to_string()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let hops = serde_json::from_str::<Vec<RingHopSpec>>(trimmed)
        .map_err(|e| ApiError::invalid_parameter(HEADER_FLM_RING_HOPS, e.to_string()))?;
    if hops.len() > MAX_RING_HOPS {
        return Err(ApiError::invalid_parameter(
            HEADER_FLM_RING_HOPS,
            format!(
                "ring hop count ({}) exceeds maximum allowed ({MAX_RING_HOPS})",
                hops.len()
            ),
        ));
    }
    for hop in &hops {
        validate_ring_hop_base_url(&hop.endpoint)?;
    }
    Ok(hops)
}

#[cfg(feature = "client")]
struct LayerRangeResponseHeaders {
    dtype: ActivationDType,
    batch_tokens: usize,
    hidden_size: usize,
    start_layer: usize,
    end_layer: usize,
}

#[cfg(feature = "client")]
fn parse_layer_range_response_headers(
    headers: &HeaderMap,
) -> Result<LayerRangeResponseHeaders, ApiError> {
    let dtype = ActivationDType::parse(header_str(headers, HEADER_ACTIVATION_DTYPE)?)
        .map_err(|e| ApiError::invalid_parameter(HEADER_ACTIVATION_DTYPE, e.to_string()))?;
    Ok(LayerRangeResponseHeaders {
        dtype,
        batch_tokens: header_usize(headers, HEADER_BATCH_TOKENS)?,
        hidden_size: header_usize(headers, HEADER_HIDDEN_SIZE)?,
        start_layer: header_usize(headers, HEADER_START_LAYER)?,
        end_layer: header_usize(headers, HEADER_END_LAYER)?,
    })
}

#[cfg(feature = "client")]
const RING_HOP_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

#[cfg(feature = "client")]
const RING_HOP_POOL_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(90);

#[cfg(feature = "client")]
const RING_HOP_POOL_MAX_IDLE_PER_HOST: usize = 8;

#[cfg(feature = "client")]
const MAX_CACHED_PINNED_RING_CLIENTS: usize = 64;

/// Computes the per-request ring forward timeout via [`compute_layer_range_request_timeout`].
///
/// Scales monotonically with remaining stages, decoder layers, and prefill `batch_tokens` while
/// honoring `[placement].worker_request_timeout_secs`.
#[cfg(feature = "client")]
#[must_use]
pub(super) fn compute_ring_hop_timeout(
    state: &AppState,
    next_hop: &RingHopSpec,
    remaining_hops: &[RingHopSpec],
    batch_tokens: usize,
) -> std::time::Duration {
    let downstream_layers =
        total_chain_layers(next_hop.start_layer, next_hop.end_layer, remaining_hops);
    compute_layer_range_request_timeout(
        remaining_hops.len(),
        downstream_layers,
        batch_tokens,
        state.placement.worker_request_timeout_secs,
        false,
    )
}

#[cfg(feature = "client")]
fn shared_standard_ring_client() -> Result<reqwest::Client, ApiError> {
    static STANDARD_CLIENT: std::sync::OnceLock<Result<reqwest::Client, String>> =
        std::sync::OnceLock::new();
    let res = STANDARD_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .tcp_nodelay(true)
            .connect_timeout(RING_HOP_CONNECT_TIMEOUT)
            .pool_idle_timeout(RING_HOP_POOL_IDLE_TIMEOUT)
            .pool_max_idle_per_host(RING_HOP_POOL_MAX_IDLE_PER_HOST)
            .build()
            .map_err(|err| format!("failed building pooled HTTP client for ring hop: {err}"))
    });
    match res {
        Ok(client) => Ok(client.clone()),
        Err(msg) => Err(ApiError::internal(msg.clone(), names::ERROR_TYPE_INFERENCE)),
    }
}

#[cfg(feature = "client")]
fn shared_pinned_ring_client(fingerprint: &str) -> Result<reqwest::Client, ApiError> {
    static PINNED_CLIENTS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::BTreeMap<String, reqwest::Client>>,
    > = std::sync::OnceLock::new();
    let key = fingerprint.trim().to_ascii_lowercase();
    let cache =
        PINNED_CLIENTS.get_or_init(|| std::sync::Mutex::new(std::collections::BTreeMap::new()));
    match cache.lock() {
        Ok(guard) => {
            if let Some(existing) = guard.get(&key) {
                return Ok(existing.clone());
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "Pinned ring-hop TLS client cache mutex poisoned on read");
        }
    }
    let built = crate::cluster_tls::build_pinned_peer_http_client(
        fingerprint,
        RING_HOP_CONNECT_TIMEOUT,
        None,
    )
    .map_err(|err| ApiError::internal(err, names::ERROR_TYPE_INFERENCE))?;
    match cache.lock() {
        Ok(mut guard) => {
            if guard.len() >= MAX_CACHED_PINNED_RING_CLIENTS
                && !guard.contains_key(&key)
                && let Some(evict_key) = guard.keys().next().cloned()
            {
                guard.remove(&evict_key);
            }
            guard.insert(key, built.clone());
        }
        Err(err) => {
            tracing::warn!(error = %err, "Pinned ring-hop TLS client cache mutex poisoned on insert");
        }
    }
    Ok(built)
}

#[cfg(feature = "client")]
pub(super) async fn forward_downstream_ring_hop_with_depth_and_aux(
    state: &AppState,
    next_hop: &RingHopSpec,
    next_req: &RemoteLayerRangeRequest,
    next_aux: &LayerRangeAuxiliaryState,
    remaining_hops: &[RingHopSpec],
    next_depth: usize,
) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), ApiError> {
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
        .is_some_and(|t| !t.trim().is_empty());
    let peer_fp = matched_peer
        .as_ref()
        .and_then(|p| p.config.tls_cert_fp.as_deref());
    crate::cluster_tls::validate_cluster_peer_transport(&next_hop.endpoint, peer_fp, has_bearer)
        .map_err(|err| ApiError::internal(err, names::ERROR_TYPE_INFERENCE))?;

    let client = match peer_fp {
        Some(fp) => shared_pinned_ring_client(fp)?,
        None => shared_standard_ring_client()?,
    };
    let hop_timeout =
        compute_ring_hop_timeout(state, next_hop, remaining_hops, next_req.batch_tokens);

    let base = next_hop.endpoint.trim_end_matches('/');
    let url = if base.ends_with(names::PATH_V1_FLM_LAYER_RANGE_FORWARD) {
        base.to_owned()
    } else {
        format!("{base}{}", names::PATH_V1_FLM_LAYER_RANGE_FORWARD)
    };
    let mut wire_body =
        Vec::with_capacity(next_hop.dtype.wire_byte_len(next_req.hidden_state.len()));
    next_hop
        .dtype
        .encode(&next_req.hidden_state, &mut wire_body);
    let aux_len = if next_aux.is_empty() {
        0usize
    } else {
        let aux_bytes = next_aux
            .encode_wire(next_hop.dtype)
            .map_err(|e| executor_error_to_api(&e))?;
        let len = aux_bytes.len();
        wire_body.extend_from_slice(&aux_bytes);
        len
    };

    let mut builder = client
        .post(&url)
        .timeout(hop_timeout)
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_ACTIVATION_DTYPE, next_hop.dtype.as_str())
        .header(HEADER_BATCH_TOKENS, next_req.batch_tokens.to_string())
        .header(HEADER_HIDDEN_SIZE, next_req.hidden_size.to_string())
        .header(HEADER_START_LAYER, next_req.start_layer.to_string())
        .header(HEADER_END_LAYER, next_req.end_layer.to_string())
        .header(HEADER_SEQ_POS, next_req.seq_pos.to_string())
        .header(HEADER_FLM_RING_DEPTH, next_depth.to_string())
        .body(wire_body);

    if let Some(ref sid) = next_req.session_id {
        builder = builder.header(flm_engine::device::HEADER_FLM_SESSION, sid);
    }
    if let Some(ref toks) = next_req.tokens
        && !toks.is_empty()
    {
        let joined = toks
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        builder = builder.header(flm_engine::device::HEADER_FLM_TOKENS, joined);
    }
    if next_req.capture_speculative_snapshots {
        builder = builder.header(HEADER_FLM_SPEC_SNAPSHOTS, HEADER_FLM_SPEC_SNAPSHOTS_ENABLED);
    }
    if aux_len > 0 {
        builder = builder.header(HEADER_FLM_AUX_BYTES, aux_len.to_string());
    }
    if !remaining_hops.is_empty() {
        let hops_json = serde_json::to_string(remaining_hops).map_err(|e| {
            ApiError::internal(
                format!("failed encoding remaining ring hops: {e}"),
                names::ERROR_TYPE_INFERENCE,
            )
        })?;
        builder = builder.header(HEADER_FLM_RING_HOPS, hops_json);
    }
    if let Some(ref tok) = next_hop.bearer_token
        && !tok.trim().is_empty()
    {
        builder = builder.bearer_auth(tok.trim());
    }

    let resp = builder.send().await.map_err(|err| {
        ApiError::internal(
            format!("downstream ring hop '{url}' failed: {err}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })?;
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let resp_bytes = resp.bytes().await.map_err(|err| {
        ApiError::internal(
            format!("failed reading downstream ring hop response from '{url}': {err}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })?;
    decode_downstream_ring_hop_response(&url, status, &resp_headers, &resp_bytes, next_req)
}

#[cfg(feature = "client")]
fn decode_downstream_ring_hop_response(
    url: &str,
    status: reqwest::StatusCode,
    resp_headers: &HeaderMap,
    resp_bytes: &[u8],
    next_req: &RemoteLayerRangeRequest,
) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), ApiError> {
    if !status.is_success() {
        let detail = String::from_utf8_lossy(resp_bytes);
        let msg = format!("downstream ring hop '{url}' returned HTTP {status}: {detail}");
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
    let resp_wire = parse_layer_range_response_headers(resp_headers)?;
    if resp_wire.batch_tokens != next_req.batch_tokens
        || resp_wire.hidden_size != next_req.hidden_size
    {
        return Err(ApiError::internal(
            format!(
                "downstream ring hop '{url}' shape mismatch: got ({}, {}), expected ({}, {})",
                resp_wire.batch_tokens,
                resp_wire.hidden_size,
                next_req.batch_tokens,
                next_req.hidden_size
            ),
            names::ERROR_TYPE_INFERENCE,
        ));
    }
    let elem_count = resp_wire
        .batch_tokens
        .checked_mul(resp_wire.hidden_size)
        .ok_or_else(|| {
            ApiError::internal(
                "downstream ring hop element count overflow",
                names::ERROR_TYPE_INFERENCE,
            )
        })?;
    let resp_aux_len = match resp_headers.get(HEADER_FLM_AUX_BYTES) {
        Some(_) => {
            let parsed = header_usize(resp_headers, HEADER_FLM_AUX_BYTES)?;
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
    let act_byte_len = resp_wire.dtype.wire_byte_len(elem_count);
    let expected_total = act_byte_len.saturating_add(resp_aux_len);
    if resp_bytes.len() != expected_total {
        return Err(ApiError::internal(
            format!(
                "downstream ring hop '{url}' body holds {} B, expected {act_byte_len} activation + {resp_aux_len} aux = {expected_total} B",
                resp_bytes.len()
            ),
            names::ERROR_TYPE_INFERENCE,
        ));
    }
    let (act_bytes, aux_bytes) = resp_bytes.split_at(act_byte_len);
    let mut hidden_out = vec![0.0_f32; elem_count];
    resp_wire
        .dtype
        .decode(act_bytes, &mut hidden_out)
        .map_err(|e| executor_error_to_api(&e))?;
    let out_aux = if resp_aux_len > 0 {
        LayerRangeAuxiliaryState::decode_wire(aux_bytes).map_err(|e| executor_error_to_api(&e))?
    } else {
        LayerRangeAuxiliaryState::default()
    };
    let device_idx = match resp_headers
        .get(HEADER_EXECUTED_DEVICE)
        .and_then(|v| match v.to_str() {
            Ok(s) => match s.trim().parse::<usize>() {
                Ok(idx) => Some(idx),
                Err(err) => {
                    tracing::trace!(error = %err, "ignoring invalid executed device header");
                    None
                }
            },
            Err(err) => {
                tracing::trace!(error = %err, "ignoring non-UTF8 executed device header");
                None
            }
        })
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    Ok((
        RemoteLayerRangeResponse {
            start_layer: resp_wire.start_layer,
            end_layer: resp_wire.end_layer,
            hidden_state: hidden_out,
            device: device_idx,
        },
        out_aux,
    ))
}

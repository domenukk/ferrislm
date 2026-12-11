//! Pooled HTTP/1.1 layer-range transport fallback and daisy-chained `forward_ring_hop` helper.

use std::{sync::OnceLock, time::Duration};

use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
    HEADER_END_LAYER, HEADER_EXECUTED_DEVICE, HEADER_FLM_RING_HOPS, HEADER_FLM_SPEC_SNAPSHOTS,
    HEADER_FLM_SPEC_SNAPSHOTS_ENABLED, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS, HEADER_START_LAYER,
    LayerRangeWireHeader, RemoteLayerRangeRequest, RemoteLayerRangeResponse, RingHopSpec,
    layer_range::{
        HEADER_FLM_AUX_BYTES, LayerRangeAuxiliaryState, MAX_AUX_WIRE_BYTES,
        compute_layer_range_request_timeout, total_chain_layers,
    },
};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};

use super::{
    BEARER_SCHEME_PREFIX, PEER_ERROR_BODY_MAX_BYTES, REMOTE_LAYER_RANGE_CONNECT_TIMEOUT,
    REMOTE_LAYER_RANGE_MAX_TRANSIENT_RETRIES, REMOTE_LAYER_RANGE_POOL_IDLE_TIMEOUT,
    REMOTE_LAYER_RANGE_POOL_MAX_IDLE_PER_HOST, REMOTE_LAYER_RANGE_RETRY_BACKOFF,
    RemoteLayerRangeError,
};

pub(super) struct HttpHopTransport<'a> {
    pub(super) client: &'a reqwest::blocking::Client,
    pub(super) endpoint: &'a reqwest::Url,
    pub(super) dtype: ActivationDType,
    pub(super) bearer_override: Option<&'a str>,
    pub(super) max_retries: usize,
    pub(super) timeout_override: Option<Duration>,
    pub(super) apply_head_floor: bool,
}

/// Forwards a completed worker shard's output activation directly to the next peer in a
/// daisy-chained ring (`L162.F.2`).
///
/// # Errors
/// Returns [`RemoteLayerRangeError`] if the hop URL/auth header is invalid or the downstream peer fails.
pub fn forward_ring_hop(
    hop: &RingHopSpec,
    req: &RemoteLayerRangeRequest,
    remaining_hops: &[RingHopSpec],
) -> Result<RemoteLayerRangeResponse, RemoteLayerRangeError> {
    let (resp, _aux) = forward_ring_hop_with_aux(
        hop,
        req,
        &LayerRangeAuxiliaryState::default(),
        remaining_hops,
    )?;
    Ok(resp)
}

/// Forwards a completed worker shard's output activation and cross-shard auxiliary state directly
/// to the next peer in a daisy-chained ring (`L162.F.2`, `L203.F(2)`).
///
/// # Errors
/// Returns [`RemoteLayerRangeError`] if the hop URL/auth header is invalid or the downstream peer fails.
pub fn forward_ring_hop_with_aux(
    hop: &RingHopSpec,
    req: &RemoteLayerRangeRequest,
    aux: &LayerRangeAuxiliaryState,
    remaining_hops: &[RingHopSpec],
) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), RemoteLayerRangeError> {
    static RING_CLIENT: OnceLock<Result<reqwest::blocking::Client, String>> = OnceLock::new();
    let endpoint =
        reqwest::Url::parse(&hop.endpoint).map_err(|e| RemoteLayerRangeError::InvalidUrl {
            url: hop.endpoint.clone(),
            reason: e.to_string(),
        })?;
    let client_res = RING_CLIENT.get_or_init(|| {
        let mut default_headers = HeaderMap::new();
        default_headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
        );
        reqwest::blocking::Client::builder()
            .tcp_nodelay(true)
            .connect_timeout(REMOTE_LAYER_RANGE_CONNECT_TIMEOUT)
            .pool_idle_timeout(REMOTE_LAYER_RANGE_POOL_IDLE_TIMEOUT)
            .pool_max_idle_per_host(REMOTE_LAYER_RANGE_POOL_MAX_IDLE_PER_HOST)
            .default_headers(default_headers)
            .build()
            .map_err(|e| e.to_string())
    });
    let client = match client_res {
        Ok(c) => c,
        Err(msg) => {
            return Err(RemoteLayerRangeError::Engine(flm_common::Error::Compute(
                format!("ring HTTP client initialization failed: {msg}"),
            )));
        }
    };
    let expected_end = remaining_hops
        .last()
        .map_or(req.end_layer, |next| next.end_layer);
    send_layer_range_http_with_aux(
        &HttpHopTransport {
            client,
            endpoint: &endpoint,
            dtype: hop.dtype,
            bearer_override: hop.bearer_token.as_deref(),
            max_retries: REMOTE_LAYER_RANGE_MAX_TRANSIENT_RETRIES,
            timeout_override: None,
            apply_head_floor: false,
        },
        req,
        aux,
        remaining_hops,
        expected_end,
    )
}

fn is_transient_transport_error(err: &reqwest::Error) -> bool {
    err.is_connect() || err.is_timeout() || err.is_request() || err.is_body()
}

pub(super) fn send_layer_range_http_with_aux(
    transport: &HttpHopTransport<'_>,
    req: &RemoteLayerRangeRequest,
    aux: &LayerRangeAuxiliaryState,
    downstream_hops: &[RingHopSpec],
    expected_end_layer: usize,
) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), RemoteLayerRangeError> {
    let header = LayerRangeWireHeader::for_request(req, transport.dtype);
    let mut body = header.encode_body(&req.hidden_state);
    let aux_len = if aux.is_empty() {
        0usize
    } else {
        let aux_bytes = aux.encode_wire(transport.dtype)?;
        let len = aux_bytes.len();
        body.extend_from_slice(&aux_bytes);
        len
    };
    let url = transport.endpoint.to_string();
    let total_layers = total_chain_layers(req.start_layer, req.end_layer, downstream_hops);
    let request_timeout = transport.timeout_override.unwrap_or_else(|| {
        compute_layer_range_request_timeout(
            downstream_hops.len(),
            total_layers,
            req.batch_tokens,
            None,
            transport.apply_head_floor,
        )
    });
    let encoded_tokens = req.tokens.as_ref().and_then(|tokens| {
        (!tokens.is_empty()).then(|| {
            tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        })
    });
    let encoded_hops = if downstream_hops.is_empty() {
        None
    } else {
        Some(serde_json::to_string(downstream_hops).map_err(|e| {
            RemoteLayerRangeError::InvalidHeader {
                url: url.clone(),
                header: HEADER_FLM_RING_HOPS,
                reason: e.to_string(),
            }
        })?)
    };
    let auth_header = match transport.bearer_override {
        Some(token) => {
            let mut val = HeaderValue::from_str(&format!("{BEARER_SCHEME_PREFIX}{token}"))
                .map_err(|e| RemoteLayerRangeError::InvalidBearerToken {
                    url: url.clone(),
                    reason: e.to_string(),
                })?;
            val.set_sensitive(true);
            Some(val)
        }
        None => None,
    };

    let mut last_err: Option<RemoteLayerRangeError> = None;
    let mut status_and_resp: Option<(reqwest::StatusCode, HeaderMap, Vec<u8>)> = None;

    for attempt in 0..=transport.max_retries {
        if attempt > 0 {
            std::thread::sleep(REMOTE_LAYER_RANGE_RETRY_BACKOFF);
        }
        let mut req_builder = transport
            .client
            .post(transport.endpoint.clone())
            .timeout(request_timeout)
            .header(HEADER_ACTIVATION_DTYPE, header.dtype.as_str())
            .header(HEADER_BATCH_TOKENS, header.batch_tokens)
            .header(HEADER_HIDDEN_SIZE, header.hidden_size)
            .header(HEADER_START_LAYER, header.start_layer)
            .header(HEADER_END_LAYER, header.end_layer)
            .header(HEADER_SEQ_POS, header.seq_pos);
        if let Some(ref auth_val) = auth_header {
            req_builder = req_builder.header(AUTHORIZATION, auth_val.clone());
        }
        if let Some(ref sid) = req.session_id {
            req_builder = req_builder.header(flm_engine::device::HEADER_FLM_SESSION, sid);
        }
        if let Some(ref encoded) = encoded_tokens {
            req_builder = req_builder.header(flm_engine::device::HEADER_FLM_TOKENS, encoded);
        }
        if req.capture_speculative_snapshots {
            req_builder =
                req_builder.header(HEADER_FLM_SPEC_SNAPSHOTS, HEADER_FLM_SPEC_SNAPSHOTS_ENABLED);
        }
        if aux_len > 0 {
            req_builder = req_builder.header(HEADER_FLM_AUX_BYTES, aux_len);
        }
        if let Some(ref hops_json) = encoded_hops {
            req_builder = req_builder.header(HEADER_FLM_RING_HOPS, hops_json);
        }
        match req_builder.body(body.clone()).send() {
            Ok(response) => {
                let status = response.status();
                let headers = response.headers().clone();
                match response.bytes() {
                    Ok(bytes) => {
                        if matches!(status.as_u16(), 502..=504) && attempt < transport.max_retries {
                            tracing::warn!(
                                url = %url,
                                status = status.as_u16(),
                                attempt,
                                "Transient 5xx from layer-range peer; retrying idempotent hop"
                            );
                            continue;
                        }
                        status_and_resp = Some((status, headers, bytes.to_vec()));
                        break;
                    }
                    Err(source) => {
                        let retryable = is_transient_transport_error(&source)
                            && attempt < transport.max_retries;
                        tracing::warn!(
                            url = %url,
                            error = %source,
                            attempt,
                            retryable,
                            "Reading layer-range response body failed"
                        );
                        last_err = Some(RemoteLayerRangeError::Transport {
                            url: url.clone(),
                            source,
                        });
                        if !retryable {
                            break;
                        }
                    }
                }
            }
            Err(source) => {
                let retryable =
                    is_transient_transport_error(&source) && attempt < transport.max_retries;
                tracing::warn!(
                    url = %url,
                    error = %source,
                    attempt,
                    retryable,
                    "Sending layer-range request failed"
                );
                last_err = Some(RemoteLayerRangeError::Transport {
                    url: url.clone(),
                    source,
                });
                if !retryable {
                    break;
                }
            }
        }
    }

    let Some((status, headers, bytes)) = status_and_resp else {
        return Err(
            last_err.unwrap_or_else(|| RemoteLayerRangeError::PeerStatus {
                url: url.clone(),
                status: 503,
                body: "layer-range request exhausted retries".to_owned(),
            }),
        );
    };
    decode_http_layer_range_response(url, status, &headers, &bytes, req, expected_end_layer)
}

fn decode_http_layer_range_response(
    url: String,
    status: reqwest::StatusCode,
    headers: &HeaderMap,
    bytes: &[u8],
    req: &RemoteLayerRangeRequest,
    expected_end_layer: usize,
) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), RemoteLayerRangeError> {
    if !status.is_success() {
        let body_prefix = bytes.get(..bytes.len().min(PEER_ERROR_BODY_MAX_BYTES));
        return Err(RemoteLayerRangeError::PeerStatus {
            url,
            status: status.as_u16(),
            body: String::from_utf8_lossy(body_prefix.unwrap_or(&[])).into_owned(),
        });
    }
    let got_dtype = ActivationDType::parse(header_str(headers, &url, HEADER_ACTIVATION_DTYPE)?)?;
    let got_batch_tokens = header_usize(headers, &url, HEADER_BATCH_TOKENS)?;
    let got_hidden_size = header_usize(headers, &url, HEADER_HIDDEN_SIZE)?;
    let got_start = header_usize(headers, &url, HEADER_START_LAYER)?;
    let got_end = header_usize(headers, &url, HEADER_END_LAYER)?;
    let device = header_usize(headers, &url, HEADER_EXECUTED_DEVICE)?;
    if got_batch_tokens != req.batch_tokens || got_hidden_size != req.hidden_size {
        return Err(RemoteLayerRangeError::ShapeMismatch {
            url,
            got_batch_tokens,
            got_hidden_size,
            want_batch_tokens: req.batch_tokens,
            want_hidden_size: req.hidden_size,
        });
    }
    if got_start != req.start_layer || got_end != expected_end_layer {
        return Err(RemoteLayerRangeError::RangeMismatch {
            url,
            got_start,
            got_end,
            want_start: req.start_layer,
            want_end: expected_end_layer,
        });
    }
    let resp_aux_len = match headers.get(HEADER_FLM_AUX_BYTES) {
        Some(_) => {
            let parsed = header_usize(headers, &url, HEADER_FLM_AUX_BYTES)?;
            if parsed > MAX_AUX_WIRE_BYTES {
                return Err(RemoteLayerRangeError::InvalidHeader {
                    url,
                    header: HEADER_FLM_AUX_BYTES,
                    reason: format!(
                        "auxiliary payload ({parsed} B) exceeds maximum ({MAX_AUX_WIRE_BYTES} B)"
                    ),
                });
            }
            parsed
        }
        None => 0,
    };
    let act_byte_len = got_dtype.wire_byte_len(req.hidden_state.len());
    let expected_total = act_byte_len.saturating_add(resp_aux_len);
    if bytes.len() != expected_total {
        return Err(RemoteLayerRangeError::Engine(
            flm_common::Error::InvalidShape(format!(
                "layer-range HTTP response body holds {} B, expected {act_byte_len} activation + {resp_aux_len} aux = {expected_total} B",
                bytes.len()
            )),
        ));
    }
    let (act_bytes, aux_bytes) = bytes.split_at(act_byte_len);
    let mut hidden_state = vec![0.0_f32; req.hidden_state.len()];
    got_dtype.decode(act_bytes, &mut hidden_state)?;
    let out_aux = if resp_aux_len > 0 {
        LayerRangeAuxiliaryState::decode_wire(aux_bytes)?
    } else {
        LayerRangeAuxiliaryState::default()
    };
    Ok((
        RemoteLayerRangeResponse {
            start_layer: got_start,
            end_layer: got_end,
            device,
            hidden_state,
        },
        out_aux,
    ))
}

fn header_str<'h>(
    headers: &'h HeaderMap,
    url: &str,
    name: &'static str,
) -> Result<&'h str, RemoteLayerRangeError> {
    let value = headers
        .get(name)
        .ok_or_else(|| RemoteLayerRangeError::MissingHeader {
            url: url.to_owned(),
            header: name,
        })?;
    value
        .to_str()
        .map_err(|e| RemoteLayerRangeError::InvalidHeader {
            url: url.to_owned(),
            header: name,
            reason: e.to_string(),
        })
}

fn header_usize(
    headers: &HeaderMap,
    url: &str,
    name: &'static str,
) -> Result<usize, RemoteLayerRangeError> {
    header_str(headers, url, name)?
        .trim()
        .parse::<usize>()
        .map_err(|e| RemoteLayerRangeError::InvalidHeader {
            url: url.to_owned(),
            header: name,
            reason: e.to_string(),
        })
}

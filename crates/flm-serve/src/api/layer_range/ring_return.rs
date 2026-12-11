//! `GET /v1/flm/layer-range/return` direct tail-to-head WebSocket endpoint plus shared SSRF,
//! peer-role, session-ID, and error-delivery guards for both `LayerRange` and `Strata` streams.

#![forbid(unsafe_code)]

use std::{net::IpAddr, sync::Arc};

use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::{HeaderMap, HeaderValue, header::ORIGIN},
    response::{IntoResponse, Response},
};
use flm_runtime::ring_stream::{
    DirectReturnTarget, LAYER_RANGE_RETURN_PATH, MAX_RING_WS_MESSAGE_BYTES, RingBinaryErrorFrame,
    RingStreamError, parse_ws_endpoint,
};

use crate::{error::ApiError, names, state::AppState};

const MSG_WS_ORIGIN_FORBIDDEN: &str =
    "WebSocket upgrade rejected: Origin header is not in the configured CORS allowlist";
const MIN_UNPRIVILEGED_RETURN_PORT: u16 = 1024;
const STATUS_BAD_REQUEST: u16 = 400;
const STATUS_FORBIDDEN: u16 = 403;

/// Computes the effective binary WebSocket frame/message limit (`>= 64 MiB`).
#[must_use]
pub(crate) const fn ring_ws_max_bytes(state: &AppState) -> usize {
    if state.config.max_body_bytes > MAX_RING_WS_MESSAGE_BYTES {
        state.config.max_body_bytes
    } else {
        MAX_RING_WS_MESSAGE_BYTES
    }
}

/// Validates CORS `Origin` header on a ring WebSocket upgrade request.
pub(crate) fn verify_ring_ws_origin(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    if crate::middleware::cors::is_allowed_ws_origin(&state.config, headers.get(ORIGIN)) {
        Ok(())
    } else {
        Err(ApiError::forbidden(MSG_WS_ORIGIN_FORBIDDEN))
    }
}

/// Validates an optional binary-frame `session_id` with the identical rules enforced on
/// `x-flm-session` HTTP headers.
pub(crate) fn validate_frame_session_id(raw: Option<&str>) -> Result<Option<String>, ApiError> {
    let Some(sid) = raw else {
        return Ok(None);
    };
    let mut hdrs = HeaderMap::with_capacity(1);
    let val = HeaderValue::from_str(sid).map_err(|_err| {
        ApiError::bad_request("invalid session_id in binary ring frame: illegal header characters")
    })?;
    hdrs.insert(names::HEADER_FLM_SESSION, val);
    crate::api::chat::extract_validated_session_id_header(&hdrs)
}

/// Validates that `endpoint` is registered in `state.cluster_pool` with `roles.layer_range_worker`
/// enabled (`O(1)` immediate neighbor check), verifies TLS/bearer transport safety, and returns
/// any pinned 32-byte SHA-256 leaf TLS certificate digest.
pub(crate) fn authorize_pipeline_neighbor(
    state: &AppState,
    endpoint: &str,
    has_bearer: bool,
) -> Result<Option<[u8; 32]>, ApiError> {
    let Some(origin) = crate::cluster_tls::canonical_peer_origin(endpoint) else {
        return Err(ApiError::bad_request(format!(
            "invalid ring hop URL '{endpoint}'"
        )));
    };
    let matched = state.cluster_pool.peers_snapshot().into_iter().find(|p| {
        crate::cluster_tls::canonical_peer_origin(&p.config.url).as_ref() == Some(&origin)
    });
    let Some(peer) = matched else {
        return Err(ApiError::forbidden(format!(
            "ring hop '{endpoint}' is not registered in [placement.peers]"
        )));
    };
    if !peer.config.roles.layer_range_worker {
        return Err(ApiError::forbidden(format!(
            "ring hop '{endpoint}' does not have the pipeline role enabled in [placement.peers]"
        )));
    }
    let fp_str = peer.config.tls_cert_fp.as_deref();
    crate::cluster_tls::validate_cluster_peer_transport(endpoint, fp_str, has_bearer)
        .map_err(ApiError::forbidden)?;
    parse_optional_cert_fp(fp_str)
}

fn parse_optional_cert_fp(raw: Option<&str>) -> Result<Option<[u8; 32]>, ApiError> {
    match raw {
        Some(fp) => crate::cluster_tls::parse_sha256_cert_fingerprint(fp)
            .map(Some)
            .map_err(ApiError::bad_request),
        None => Ok(None),
    }
}

fn is_self_endpoint(state: &AppState, host: &str, port: u16) -> bool {
    if state.config.port == 0 || state.config.port != port {
        return false;
    }
    let self_host = state
        .config
        .host
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| state.config.host.trim());
    self_host.eq_ignore_ascii_case(host)
}

/// Enforces strict SSRF and capability policy on [`DirectReturnTarget::return_ws_url`]:
///
/// 1. Non-zero 128-bit `return_ticket`.
/// 2. Syntactically valid `ws://` or `wss://` URL with non-empty host, non-zero port, no
///    userinfo/query/fragment/backslash, and exact path `/v1/flm/layer-range/return`.
/// 3. Must not point back at this worker's own `(host, port)`.
/// 4. Must match the exact `(scheme, host, port)` origin of a cluster peer registered in
///    `state.config.cluster_peers` (with `layer_range_worker` or `request_routing` role enabled),
///    OR — strictly when `state.config.cluster_peers` is empty AND `incoming_depth == 0` — match
///    the directly authenticated caller's TCP peer IP on an unprivileged port (`>= 1024`).
///    Unregistered third-party hosts and unregistered local ports are unconditionally rejected.
/// 5. Enforces `validate_cluster_peer_transport` (no cleartext bearer tokens to non-loopback
///    hosts; `wss://` required whenever `tls_cert_fp` is pinned).
pub(crate) fn authorize_direct_return_target(
    state: &AppState,
    target: &DirectReturnTarget,
    incoming_depth: usize,
    caller_peer_ip: Option<IpAddr>,
) -> Result<Option<[u8; 32]>, ApiError> {
    if target.return_ticket == 0 {
        return Err(ApiError::bad_request(
            "direct_return.return_ticket must be a non-zero 128-bit capability",
        ));
    }
    let parsed = parse_ws_endpoint(&target.return_ws_url).map_err(|err| {
        ApiError::bad_request(format!(
            "invalid direct_return URL '{}': {err}",
            target.return_ws_url
        ))
    })?;
    if parsed.path != LAYER_RANGE_RETURN_PATH {
        return Err(ApiError::bad_request(format!(
            "direct_return URL '{}' path must equal {LAYER_RANGE_RETURN_PATH}",
            target.return_ws_url
        )));
    }
    if is_self_endpoint(state, &parsed.host, parsed.port) {
        return Err(ApiError::bad_request(format!(
            "direct_return URL '{}' must not target this worker itself",
            target.return_ws_url
        )));
    }
    let has_bearer = target
        .bearer_token
        .as_deref()
        .is_some_and(|tok| !tok.trim().is_empty());

    let Some(wanted_origin) = crate::cluster_tls::canonical_peer_origin(&parsed.http_origin_url)
    else {
        return Err(ApiError::bad_request(format!(
            "invalid direct_return origin '{}'",
            target.return_ws_url
        )));
    };
    let matched_peer = state.cluster_pool.peers_snapshot().into_iter().find(|p| {
        (p.config.roles.layer_range_worker || p.config.roles.request_routing)
            && crate::cluster_tls::canonical_peer_origin(&p.config.url).as_ref()
                == Some(&wanted_origin)
    });
    if let Some(peer) = matched_peer {
        let fp = peer.config.tls_cert_fp.as_deref();
        crate::cluster_tls::validate_cluster_peer_transport(
            &parsed.http_origin_url,
            fp,
            has_bearer,
        )
        .map_err(ApiError::forbidden)?;
        return parse_optional_cert_fp(fp);
    }

    let direct_caller_match = state.config.cluster_peers.is_empty()
        && incoming_depth == 0
        && parsed.port >= MIN_UNPRIVILEGED_RETURN_PORT
        && caller_peer_ip.is_some_and(|caller_ip| match parsed.host.parse::<IpAddr>() {
            Ok(ret_ip) => ret_ip.to_canonical() == caller_ip.to_canonical(),
            Err(_not_ip) => false,
        });
    if direct_caller_match {
        crate::cluster_tls::validate_cluster_peer_transport(
            &parsed.http_origin_url,
            None,
            has_bearer,
        )
        .map_err(ApiError::forbidden)?;
        return Ok(None);
    }

    Err(ApiError::forbidden(format!(
        "direct_return URL '{}' is not registered in [placement.peers]",
        target.return_ws_url
    )))
}

/// Sends a [`RingBinaryErrorFrame`] back on an open inbound WebSocket stream.
pub(crate) async fn send_inbound_ws_error(
    socket: &mut WebSocket,
    request_id: u128,
    status_code: u16,
    message: String,
) -> bool {
    let bytes = RingBinaryErrorFrame {
        request_id,
        return_ticket: 0,
        status_code,
        message,
    }
    .encode();
    match socket.send(Message::Binary(bytes.into())).await {
        Ok(()) => true,
        Err(err) => {
            tracing::debug!(error = %err, "Failed writing binary error frame to ring caller");
            false
        }
    }
}

/// Delivers a [`RingBinaryErrorFrame`] directly to an already-authorized `Phone 0` return URL so
/// `Phone 0` wakes up immediately when any intermediate worker `Phone k` fails.
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
pub(crate) async fn deliver_direct_return_error(
    target: &DirectReturnTarget,
    tls_sha256: Option<[u8; 32]>,
    request_id: u128,
    status_code: u16,
    message: String,
) -> Result<(), RingStreamError> {
    let bytes = RingBinaryErrorFrame {
        request_id,
        return_ticket: target.return_ticket,
        status_code,
        message,
    }
    .encode();
    let peer = flm_runtime::ring_stream::WsPeerTarget::new(
        &target.return_ws_url,
        target.bearer_token.as_deref(),
    )
    .with_tls_cert_sha256(tls_sha256);
    flm_runtime::ring_stream::global_binary_ring_pool()
        .send_one_way(&peer, bytes)
        .await
}

/// Builds a callback that forwards any immediate error frame returned on `Phone k -> Phone k+1`
/// straight to the authorized `direct_return` channel on `Phone 0`.
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
pub(crate) fn build_direct_error_relay(
    target: DirectReturnTarget,
    tls_sha256: Option<[u8; 32]>,
) -> flm_runtime::ring_stream::ErrorRelayCallback {
    Arc::new(move |err_frame: RingBinaryErrorFrame| {
        let ret = target.clone();
        let spawn_res = flm_runtime::ring_stream::spawn_on_ring_ws(async move {
            if let Err(send_err) = deliver_direct_return_error(
                &ret,
                tls_sha256,
                err_frame.request_id,
                err_frame.status_code,
                err_frame.message,
            )
            .await
            {
                tracing::debug!(
                    return_url = %ret.return_ws_url,
                    error = %send_err,
                    "Failed relaying downstream error frame to Phone 0 direct_return"
                );
            }
        });
        if let Err(err) = spawn_res {
            tracing::warn!(error = %err, "Failed spawning direct_return error relay task");
        }
    })
}

/// Handle `GET /v1/flm/layer-range/return` authenticated binary WebSocket return upgrades.
///
/// # Errors
/// Returns [`ApiError::Forbidden`] if `Origin` violates CORS policy (authentication is enforced
/// upstream by `auth_middleware`).
pub async fn handle_layer_range_return(
    headers: HeaderMap,
    State(state): State<Arc<AppState>>,
    ws_upgrade: Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Result<Response, ApiError> {
    verify_ring_ws_origin(&state, &headers)?;
    let max_bytes = ring_ws_max_bytes(&state);
    match ws_upgrade {
        Ok(ws) => Ok(ws
            .max_message_size(max_bytes)
            .max_frame_size(max_bytes)
            .on_upgrade(move |socket| serve_return_socket(socket, state))),
        Err(rejection) => Ok(rejection.into_response()),
    }
}

async fn serve_return_socket(mut socket: WebSocket, state: Arc<AppState>) {
    let mut stop_rx = state.ring_ws_shutdown.subscribe();
    if *stop_rx.borrow() || state.shutdown.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    loop {
        let item = tokio::select! {
            biased;
            changed = stop_rx.changed() => {
                tracing::trace!(closed = ?changed, "Closing return WebSocket on server shutdown");
                if let Err(err) = socket.send(Message::Close(None)).await {
                    tracing::trace!(error = %err, "Return socket close frame failed");
                }
                break;
            }
            next = socket.recv() => match next {
                Some(msg) => msg,
                None => break,
            },
        };
        if state.shutdown.load(std::sync::atomic::Ordering::Acquire) {
            break;
        }
        match item {
            Ok(Message::Binary(bytes)) => {
                if flm_runtime::ring_stream::is_keepalive_frame(&bytes) {
                    state.ring_telemetry.record_keepalive_rx();
                    state.direct_return_registry.record_keepalive_received();
                    continue;
                }
                if matches!(
                    flm_runtime::ring_stream::peek_frame_kind(&bytes),
                    Ok(flm_runtime::ring_stream::RingFrameKind::GpuWake)
                ) {
                    match flm_runtime::ring_stream::RingBinaryGpuWakeFrame::decode(&bytes) {
                        Ok(wake) => {
                            if let Some(executor) = state.backend.layer_range_executor() {
                                super::control::handle_worker_gpu_prewake(&state, &executor, wake)
                                    .await;
                            } else {
                                state.ring_telemetry.touch_rx();
                            }
                        }
                        Err(err) => {
                            tracing::debug!(
                                error = %err,
                                "Ignoring malformed GpuWake frame on /v1/flm/layer-range/return"
                            );
                        }
                    }
                    continue;
                }
                state.ring_telemetry.touch_rx();
                if let Err(err) = state.direct_return_registry.deliver_frame(bytes.to_vec()) {
                    let (req_id, code) = match &err {
                        RingStreamError::TicketMismatch { request_id } => {
                            (*request_id, STATUS_FORBIDDEN)
                        }
                        _ => (0, STATUS_BAD_REQUEST),
                    };
                    tracing::warn!(error = %err, "Rejected inbound frame on /v1/flm/layer-range/return");
                    if !send_inbound_ws_error(&mut socket, req_id, code, err.to_string()).await {
                        break;
                    }
                }
            }
            Ok(Message::Ping(payload)) => {
                if let Err(err) = socket.send(Message::Pong(payload)).await {
                    tracing::debug!(error = %err, "Failed sending Pong on return WebSocket");
                    break;
                }
            }
            Ok(Message::Pong(_) | Message::Text(_)) => {}
            Ok(Message::Close(_)) => break,
            Err(err) => {
                tracing::debug!(error = %err, "Return WebSocket connection closed");
                break;
            }
        }
    }
}

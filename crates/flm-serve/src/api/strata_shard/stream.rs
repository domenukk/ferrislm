//! `GET /v1/flm/strata-shard/stream` persistent binary WebSocket worker endpoint with automatic
//! hop-ahead CPU DVFS pre-wake and one-way `direct_return` / chained dispatch.

#![forbid(unsafe_code)]

use std::{
    net::{IpAddr, SocketAddr},
    sync::{Arc, atomic::Ordering},
};

use axum::{
    extract::{
        ConnectInfo, State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use flm_engine::device::{ActivationDType, RingHopSpec};
use flm_model::strata::forward::StrataShardBatchPacket;
use flm_runtime::ring_stream::{
    DirectReturnTarget, MAX_GPU_PREWAKE_MS, RingBinaryForwardAckFrame, RingBinaryGpuWakeFrame,
    RingFrameKind, StrataBinaryForwardFrame, StrataBinaryResultFrame, is_keepalive_frame,
    peek_frame_kind,
};
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use flm_runtime::ring_stream::{
    RingStreamError, STRATA_SHARD_STREAM_PATH, WsPeerTarget, global_binary_ring_pool,
    http_to_ws_endpoint, spawn_on_ring_ws,
};

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use super::transport::compute_strata_ring_timeout;
use super::{
    MAX_RING_HOPS, MSG_STRATA_SHARD_NOT_SERVED, StrataLayerRangeWorker,
    authorize_strata_downstream_hops, encode_strata_batch_packet, strata_error_to_api,
    validate_strata_activation_dtype,
};
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use crate::api::layer_range::{
    control::effective_worker_wire_keepalive_ms,
    ring_return::{build_direct_error_relay, deliver_direct_return_error},
};
use crate::{
    api::layer_range::{
        control::{evaluate_worker_gpu_prewake_gate, scan_hidden_amax_and_finiteness},
        ring_return::{
            authorize_direct_return_target, authorize_pipeline_neighbor, ring_ws_max_bytes,
            send_inbound_ws_error, validate_frame_session_id, verify_ring_ws_origin,
        },
    },
    auth_keys::AuthenticatedClient,
    error::ApiError,
    state::AppState,
};

const STATUS_BAD_REQUEST: u16 = 400;
const STATUS_INTERNAL: u16 = 500;
const STATUS_BAD_GATEWAY: u16 = 502;
/// Pre-wake budget (`2 ms`) sent 1 hop ahead so the next phone ramps CPU DVFS before activation arrival.
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
const STRATA_HOP_AHEAD_WAKE_BUDGET_MS: u16 = 2;

struct VerifiedStrataReturn {
    target: DirectReturnTarget,
    tls_sha256: Option<[u8; 32]>,
}

struct StrataFrameFields {
    request_id: u128,
    dtype: ActivationDType,
    origin_start_layer: u32,
    start_layer: usize,
    end_layer: usize,
    session_id: Option<String>,
    downstream_hops: Vec<RingHopSpec>,
}

/// Handle `GET /v1/flm/strata-shard/stream` authenticated binary ring WebSocket upgrades.
///
/// # Errors
/// Returns `501` when no Strata worker is attached and `403` on disallowed `Origin`.
pub async fn handle_strata_shard_stream(
    headers: HeaderMap,
    client: Option<axum::Extension<AuthenticatedClient>>,
    peer_info: Option<axum::Extension<ConnectInfo<SocketAddr>>>,
    State(state): State<Arc<AppState>>,
    ws_upgrade: Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Result<Response, ApiError> {
    verify_ring_ws_origin(&state, &headers)?;
    let Some(worker) = state.backend.strata_layer_range_worker() else {
        return Err(ApiError::not_implemented(MSG_STRATA_SHARD_NOT_SERVED));
    };
    let auth_client = client.map(|axum::Extension(c)| c);
    let caller_ip = peer_info.map(|axum::Extension(ConnectInfo(addr))| addr.ip());
    let max_bytes = ring_ws_max_bytes(&state);
    match ws_upgrade {
        Ok(ws) => Ok(ws
            .max_message_size(max_bytes)
            .max_frame_size(max_bytes)
            .on_upgrade(move |socket| {
                serve_strata_stream(socket, state, worker, auth_client, caller_ip)
            })),
        Err(rejection) => Ok(rejection.into_response()),
    }
}

async fn serve_strata_stream(
    mut socket: WebSocket,
    state: Arc<AppState>,
    worker: Arc<StrataLayerRangeWorker>,
    auth_client: Option<AuthenticatedClient>,
    caller_ip: Option<IpAddr>,
) {
    let mut stop_rx = state.ring_ws_shutdown.subscribe();
    if *stop_rx.borrow() || state.shutdown.load(Ordering::Acquire) {
        return;
    }
    loop {
        let item = tokio::select! {
            biased;
            changed = stop_rx.changed() => {
                tracing::trace!(closed = ?changed, "Closing Strata stream on server shutdown");
                if let Err(err) = socket.send(Message::Close(None)).await {
                    tracing::trace!(error = %err, "Strata stream close frame failed");
                }
                break;
            }
            next = socket.recv() => match next {
                Some(msg) => msg,
                None => break,
            },
        };
        if state.shutdown.load(Ordering::Acquire) {
            break;
        }
        match item {
            Ok(Message::Binary(raw)) => {
                let keep_open = process_strata_frame(
                    &mut socket,
                    &state,
                    &worker,
                    auth_client.as_ref(),
                    caller_ip,
                    &raw,
                )
                .await;
                if !keep_open {
                    break;
                }
            }
            Ok(Message::Ping(payload)) => {
                if let Err(err) = socket.send(Message::Pong(payload)).await {
                    tracing::debug!(error = %err, "Failed sending Pong on strata stream");
                    break;
                }
            }
            Ok(Message::Pong(_) | Message::Text(_)) => {}
            Ok(Message::Close(_)) => break,
            Err(err) => {
                tracing::debug!(error = %err, "Strata binary stream closed");
                break;
            }
        }
    }
}

async fn report_strata_failure(
    socket: &mut WebSocket,
    request_id: u128,
    incoming_depth: usize,
    verified_return: Option<&VerifiedStrataReturn>,
    status_code: u16,
    message: String,
) -> bool {
    if let Some(vr) = verified_return {
        #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
        {
            match deliver_direct_return_error(
                &vr.target,
                vr.tls_sha256,
                request_id,
                status_code,
                message.clone(),
            )
            .await
            {
                Ok(()) => return true,
                Err(err) => {
                    tracing::warn!(
                        return_url = %vr.target.return_ws_url,
                        error = %err,
                        "Strata direct error delivery failed; falling back to inbound socket"
                    );
                    if incoming_depth == 0 {
                        return send_inbound_ws_error(socket, request_id, status_code, message)
                            .await;
                    }
                    return true;
                }
            }
        }
        #[cfg(not(all(feature = "client", not(target_arch = "wasm32"))))]
        {
            tracing::debug!(
                url = %vr.target.return_ws_url,
                has_tls = vr.tls_sha256.is_some(),
                incoming_depth,
                "Strata direct error delivery unavailable without client feature"
            );
        }
    }
    send_inbound_ws_error(socket, request_id, status_code, message).await
}

fn api_pair(err: &ApiError) -> (u16, String) {
    (err.status_code(), err.to_string())
}

async fn process_strata_frame(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    worker: &Arc<StrataLayerRangeWorker>,
    auth_client: Option<&AuthenticatedClient>,
    caller_ip: Option<IpAddr>,
    raw: &[u8],
) -> bool {
    if is_keepalive_frame(raw) {
        state.ring_telemetry.record_keepalive_rx();
        return true;
    }
    if matches!(peek_frame_kind(raw), Ok(RingFrameKind::GpuWake)) {
        return match RingBinaryGpuWakeFrame::decode(raw) {
            Ok(wake) => {
                if evaluate_worker_gpu_prewake_gate(state) {
                    let clamped_ms = wake.budget_ms.clamp(1, MAX_GPU_PREWAKE_MS);
                    tracing::trace!(
                        seq_pos = wake.seq_pos,
                        budget_ms = clamped_ms,
                        "Accepted opt-in Strata worker GPU prewake hint"
                    );
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let triggered = worker.trigger_cpu_dvfs_prewake(state, wake.seq_pos);
                    tracing::trace!(
                        seq_pos = wake.seq_pos,
                        triggered,
                        "Processed Strata hop-ahead CPU DVFS prewake frame"
                    );
                }
                true
            }
            Err(err) => send_inbound_ws_error(socket, 0, STATUS_BAD_REQUEST, err.to_string()).await,
        };
    }
    state.ring_telemetry.touch_rx();
    let view = match StrataBinaryForwardFrame::decode_view(raw) {
        Ok(v) => v,
        Err(err) => {
            return send_inbound_ws_error(socket, 0, STATUS_BAD_REQUEST, err.to_string()).await;
        }
    };
    let request_id = view.request_id;
    let incoming_depth = usize::from(view.ring_depth);
    if incoming_depth >= MAX_RING_HOPS {
        let err = ApiError::forbidden(format!(
            "ring hop depth ({incoming_depth}) reached or exceeded maximum ({MAX_RING_HOPS})"
        ));
        return send_inbound_ws_error(socket, request_id, err.status_code(), err.to_string()).await;
    }

    let verified_return = match view.direct_return {
        Some(target) => {
            match authorize_direct_return_target(state, &target, incoming_depth, caller_ip) {
                Ok(tls_sha256) => Some(VerifiedStrataReturn { target, tls_sha256 }),
                Err(err) => {
                    return send_inbound_ws_error(
                        socket,
                        request_id,
                        err.status_code(),
                        err.to_string(),
                    )
                    .await;
                }
            }
        }
        None => None,
    };

    let outcome = async {
        let dtype = validate_strata_activation_dtype(view.dtype)
            .map_err(|e| api_pair(&strata_error_to_api(&e)))?;
        let start_layer =
            usize::try_from(view.start_layer).map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
        let end_layer =
            usize::try_from(view.end_layer).map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
        if start_layer >= end_layer {
            return Err((
                STATUS_BAD_REQUEST,
                format!("end_layer ({end_layer}) must exceed start_layer ({start_layer})"),
            ));
        }
        execute_strata_stream_step(
            state,
            worker,
            auth_client,
            incoming_depth,
            verified_return.as_ref(),
            StrataFrameFields {
                request_id,
                dtype,
                origin_start_layer: view.origin_start_layer,
                start_layer,
                end_layer,
                session_id: view.session_id,
                downstream_hops: view.downstream_hops,
            },
            view.payload,
        )
        .await
    }
    .await;

    match outcome {
        Ok(None) => {
            let ack = RingBinaryForwardAckFrame {
                request_id,
                ring_depth: view.ring_depth,
            }
            .encode_strata();
            if let Err(err) = socket.send(Message::Binary(ack.into())).await {
                tracing::trace!(error = %err, "Upstream Strata ring socket closed before forward ack");
            }
            true
        }
        Ok(Some(reply)) => match socket.send(Message::Binary(reply.into())).await {
            Ok(()) => true,
            Err(err) => {
                tracing::debug!(error = %err, "Failed writing Strata chained result frame");
                false
            }
        },
        Err((code, msg)) => {
            report_strata_failure(
                socket,
                request_id,
                incoming_depth,
                verified_return.as_ref(),
                code,
                msg,
            )
            .await
        }
    }
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn fire_strata_hop_ahead_cpu_wake(
    state: &Arc<AppState>,
    next_hop: &RingHopSpec,
    next_peer_tls: Option<[u8; 32]>,
    start_pos: usize,
) {
    let ws_url = match http_to_ws_endpoint(&next_hop.endpoint, STRATA_SHARD_STREAM_PATH) {
        Ok(url) => url,
        Err(err) => {
            tracing::debug!(
                error = %err,
                endpoint = %next_hop.endpoint,
                "Skipped Strata hop-ahead CPU wake for unparseable endpoint"
            );
            return;
        }
    };
    let seq_pos = match u32::try_from(start_pos) {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(error = %err, start_pos, "Strata hop-ahead seq_pos saturated u32::MAX");
            u32::MAX
        }
    };
    let wake_bytes = RingBinaryGpuWakeFrame {
        seq_pos,
        budget_ms: STRATA_HOP_AHEAD_WAKE_BUDGET_MS,
    }
    .encode();
    let bearer = next_hop.bearer_token.clone();
    let hop_range = (next_hop.start_layer, next_hop.end_layer);
    let keepalive_ms = Some(effective_worker_wire_keepalive_ms(state));
    let shutdown = Arc::clone(&state.shutdown);
    if let Err(err) = spawn_on_ring_ws(async move {
        if shutdown.load(Ordering::Acquire) {
            return;
        }
        let peer = WsPeerTarget::new(&ws_url, bearer.as_deref())
            .with_tls_cert_sha256(next_peer_tls)
            .with_stage_range(hop_range.0, hop_range.1)
            .with_keepalive_ms(keepalive_ms);
        if let Err(send_err) = global_binary_ring_pool()
            .send_one_way(&peer, wake_bytes)
            .await
        {
            tracing::debug!(
                error = %send_err,
                endpoint = %ws_url,
                "Strata hop-ahead CPU DVFS prewake send failed"
            );
        }
    }) {
        tracing::debug!(error = %err, "Failed spawning Strata hop-ahead CPU wake task");
    }
}

async fn execute_strata_stream_step(
    state: &Arc<AppState>,
    worker: &Arc<StrataLayerRangeWorker>,
    auth_client: Option<&AuthenticatedClient>,
    incoming_depth: usize,
    verified_return: Option<&VerifiedStrataReturn>,
    fields: StrataFrameFields,
    payload: &[u8],
) -> Result<Option<Vec<u8>>, (u16, String)> {
    let session_id =
        validate_frame_session_id(fields.session_id.as_deref()).map_err(|e| api_pair(&e))?;
    authorize_strata_downstream_hops(
        state,
        &fields.downstream_hops,
        incoming_depth,
        fields.end_layer,
    )
    .map_err(|e| api_pair(&e))?;
    let next_peer_tls = if let Some(first_hop) = fields.downstream_hops.first() {
        let has_bearer = first_hop
            .bearer_token
            .as_deref()
            .is_some_and(|t| !t.trim().is_empty());
        Some(
            authorize_pipeline_neighbor(state, &first_hop.endpoint, has_bearer)
                .map_err(|e| api_pair(&e))?,
        )
    } else {
        None
    };

    let packet = StrataShardBatchPacket::decode_wire(payload)
        .map_err(|e| api_pair(&strata_error_to_api(&e)))?;
    let batch_tokens = packet.batch_tokens.max(1);
    let (_cap, mut reservation) = state
        .authorize_and_reserve_model_quota(auth_client, None, batch_tokens, 0)
        .map_err(|e| api_pair(&e))?;

    #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
    if let Some(first_hop) = fields.downstream_hops.first() {
        fire_strata_hop_ahead_cpu_wake(state, first_hop, next_peer_tls.flatten(), packet.start_pos);
    }

    let range = fields.start_layer..fields.end_layer;
    let local_packet = worker
        .forward_batch_async(session_id.clone(), range, packet)
        .await
        .map_err(|e| api_pair(&strata_error_to_api(&e)))?;

    let hc_amax = scan_hidden_amax_and_finiteness(
        &local_packet.residual_hc,
        fields.start_layer,
        fields.end_layer,
        local_packet.start_pos,
        local_packet.hc_dim,
    )
    .map_err(|msg| (STATUS_INTERNAL, msg))?;
    let ple_amax = if local_packet.ple_emb.is_empty() {
        0.0_f32
    } else {
        scan_hidden_amax_and_finiteness(
            &local_packet.ple_emb,
            fields.start_layer,
            fields.end_layer,
            local_packet.start_pos,
            local_packet.ple_dim,
        )
        .map_err(|msg| (STATUS_INTERNAL, msg))?
    };
    tracing::trace!(
        start_layer = fields.start_layer,
        end_layer = fields.end_layer,
        wire_amax = hc_amax.max(ple_amax),
        "Validated finite Strata shard output activations"
    );

    if let Some(ref mut guard) = reservation {
        let usage = guard.commit_actual(batch_tokens as u64);
        tracing::trace!(
            rpm = usage.requests_last_minute,
            "committed strata stream quota"
        );
    }

    dispatch_strata_post_local(
        state,
        incoming_depth,
        next_peer_tls.flatten(),
        verified_return,
        &fields,
        session_id,
        &local_packet,
    )
    .await
}

async fn dispatch_strata_post_local(
    state: &AppState,
    incoming_depth: usize,
    next_peer_tls: Option<[u8; 32]>,
    verified_return: Option<&VerifiedStrataReturn>,
    fields: &StrataFrameFields,
    session_id: Option<String>,
    local_packet: &StrataShardBatchPacket,
) -> Result<Option<Vec<u8>>, (u16, String)> {
    if let Some((next_hop, remaining)) = fields.downstream_hops.split_first() {
        #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
        {
            let ws_url = http_to_ws_endpoint(&next_hop.endpoint, STRATA_SHARD_STREAM_PATH)
                .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
            let next_depth = u16::try_from(incoming_depth.saturating_add(1))
                .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
            let start_u32 = u32::try_from(next_hop.start_layer)
                .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
            let end_u32 = u32::try_from(next_hop.end_layer)
                .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
            let wire_pkt = encode_strata_batch_packet(local_packet, next_hop.dtype)
                .map_err(|e| api_pair(&strata_error_to_api(&e)))?;
            let next_bytes = StrataBinaryForwardFrame {
                request_id: fields.request_id,
                ring_depth: next_depth,
                dtype: next_hop.dtype,
                origin_start_layer: fields.origin_start_layer,
                start_layer: start_u32,
                end_layer: end_u32,
                session_id,
                downstream_hops: remaining.to_vec(),
                direct_return: verified_return.map(|vr| vr.target.clone()),
                payload: wire_pkt,
            }
            .encode()
            .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;

            let keepalive_ms = Some(effective_worker_wire_keepalive_ms(state));
            let peer = WsPeerTarget::new(&ws_url, next_hop.bearer_token.as_deref())
                .with_tls_cert_sha256(next_peer_tls)
                .with_stage_range(next_hop.start_layer, next_hop.end_layer)
                .with_keepalive_ms(keepalive_ms);
            let pool = global_binary_ring_pool();
            if let Some(vr) = verified_return {
                let relay = build_direct_error_relay(vr.target.clone(), vr.tls_sha256);
                pool.send_one_way_with_error_relay(
                    &peer,
                    next_bytes,
                    Some((fields.request_id, relay)),
                )
                .await
                .map_err(|err| {
                    (
                        STATUS_BAD_GATEWAY,
                        format!(
                            "ring link lost to downstream stage {}..{}: {err}",
                            next_hop.start_layer, next_hop.end_layer
                        ),
                    )
                })?;
                state.one_way_forward_frames.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }

            let timeout = compute_strata_ring_timeout(remaining.len());
            let reply = pool
                .request_multiplexed(&peer, fields.request_id, next_bytes, timeout)
                .await
                .map_err(|err| match err {
                    RingStreamError::PeerError {
                        status_code,
                        message,
                    } => (status_code, message),
                    other => (
                        STATUS_BAD_GATEWAY,
                        format!(
                            "ring link lost to downstream stage {}..{}: {other}",
                            next_hop.start_layer, next_hop.end_layer
                        ),
                    ),
                })?;
            state.reverse_relay_frames.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(reply));
        }
        #[cfg(not(all(feature = "client", not(target_arch = "wasm32"))))]
        {
            tracing::debug!(
                endpoint = %next_hop.endpoint,
                remaining = remaining.len(),
                incoming_depth,
                has_tls = next_peer_tls.is_some(),
                has_session = session_id.is_some(),
                "Strata binary ring forwarding requires client feature"
            );
            return Err(api_pair(&ApiError::not_implemented(
                "strata binary ring forwarding requires flm-serve 'client' feature",
            )));
        }
    }

    let wire_out = encode_strata_batch_packet(local_packet, fields.dtype)
        .map_err(|e| api_pair(&strata_error_to_api(&e)))?;
    let end_u32 =
        u32::try_from(fields.end_layer).map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let batch_u32 = u32::try_from(local_packet.batch_tokens)
        .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let seq_u32 =
        u32::try_from(local_packet.start_pos).map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let result_bytes = StrataBinaryResultFrame {
        request_id: fields.request_id,
        return_ticket: verified_return.map_or(0, |vr| vr.target.return_ticket),
        dtype: fields.dtype,
        start_layer: fields.origin_start_layer,
        end_layer: end_u32,
        batch_tokens: batch_u32,
        seq_pos: seq_u32,
        payload: wire_out,
    }
    .encode()
    .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;

    if let Some(vr) = verified_return {
        #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
        {
            let ret_peer =
                WsPeerTarget::new(&vr.target.return_ws_url, vr.target.bearer_token.as_deref())
                    .with_tls_cert_sha256(vr.tls_sha256)
                    .with_keepalive_ms(Some(effective_worker_wire_keepalive_ms(state)));
            global_binary_ring_pool()
                .send_one_way(&ret_peer, result_bytes)
                .await
                .map_err(|err| {
                    (
                        STATUS_BAD_GATEWAY,
                        format!("direct_return strata tail delivery failed: {err}"),
                    )
                })?;
            state.direct_tail_deliveries.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        #[cfg(not(all(feature = "client", not(target_arch = "wasm32"))))]
        {
            tracing::debug!(url = %vr.target.return_ws_url, "Strata direct return requires client");
            return Err(api_pair(&ApiError::not_implemented(
                "strata direct_return requires flm-serve 'client' feature",
            )));
        }
    }

    Ok(Some(result_bytes))
}

//! `GET /v1/flm/layer-range/stream`: persistent binary WebSocket worker handler supporting both
//! one-way ring forwarding with 1-hop `Tail Phone (N-1) -> Head Phone (0)` direct return and
//! multiplexed binary chained replies.

#![forbid(unsafe_code)]

use std::{
    net::{IpAddr, SocketAddr},
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

use axum::{
    extract::{
        ConnectInfo, State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use flm_engine::device::{
    LayerRangeExecutor, LayerRangeWireHeader, RemoteLayerRangeResponse, RingHopSpec,
    layer_range::LayerRangeAuxiliaryState,
};
use flm_runtime::ring_stream::{
    DirectReturnTarget, LayerRangeBinaryForwardFrame, LayerRangeBinaryResultFrame,
    RingBinaryForwardAckFrame, RingBinaryGpuWakeFrame, RingFrameControl, RingFrameKind,
    RingStageTelemetry, is_keepalive_frame, peek_frame_kind,
};
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use flm_runtime::ring_stream::{
    LAYER_RANGE_STREAM_PATH, WsPeerTarget, global_binary_ring_pool, http_to_ws_endpoint,
};

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use super::control::effective_worker_wire_keepalive_ms;
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use super::ring_forward::compute_ring_hop_timeout;
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use super::ring_return::{build_direct_error_relay, deliver_direct_return_error};
use super::{
    MAX_RING_HOPS, MSG_LAYER_RANGE_NOT_SERVED,
    control::{
        apply_ring_frame_control, handle_worker_gpu_prewake, scan_hidden_amax_and_finiteness,
    },
    executor_error_to_api,
    ring_forward::validate_configured_ring_hops,
    ring_return::{
        authorize_direct_return_target, authorize_pipeline_neighbor, ring_ws_max_bytes,
        send_inbound_ws_error, validate_frame_session_id, verify_ring_ws_origin,
    },
};
use crate::{auth_keys::AuthenticatedClient, error::ApiError, names, state::AppState};

const STATUS_BAD_REQUEST: u16 = 400;
const STATUS_INTERNAL: u16 = 500;
const STATUS_BAD_GATEWAY: u16 = 502;
/// Target lead time (`18 ms`) ahead of activation arrival for delayed hop-ahead / tail-to-head
/// GPU DVFS prewake so mobile GPUs clock up just before compute arrives instead of cooling down.
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
const GPU_WAKE_LEAD_MS: f32 = 18.0;
/// GPU prewake spin budget (`12 ms`) sent in hop-ahead and tail-to-head `GpuWake` frames.
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
const HOP_AHEAD_GPU_PREWAKE_BUDGET_MS: u16 = 12;
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
const MAX_GPU_WAKE_DELAY_SECS: f32 = 5.0;
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
const MS_PER_SECOND_F32: f32 = 1_000.0;

/// Handle `GET /v1/flm/layer-range/stream` persistent binary ring WebSocket upgrades.
///
/// # Errors
/// Returns `501` when no layer-range executor is attached and `403` on disallowed `Origin`.
pub async fn handle_layer_range_stream(
    headers: HeaderMap,
    client: Option<axum::Extension<AuthenticatedClient>>,
    peer_info: Option<axum::Extension<ConnectInfo<SocketAddr>>>,
    State(state): State<Arc<AppState>>,
    ws_upgrade: Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Result<Response, ApiError> {
    verify_ring_ws_origin(&state, &headers)?;
    let Some(executor) = state.backend.layer_range_executor() else {
        return Err(ApiError::not_implemented(MSG_LAYER_RANGE_NOT_SERVED));
    };
    let auth_client = client.map(|axum::Extension(c)| c);
    let caller_ip = peer_info.map(|axum::Extension(ConnectInfo(addr))| addr.ip());
    let max_bytes = ring_ws_max_bytes(&state);
    match ws_upgrade {
        Ok(ws) => Ok(ws
            .max_message_size(max_bytes)
            .max_frame_size(max_bytes)
            .on_upgrade(move |socket| {
                serve_layer_range_stream(socket, state, executor, auth_client, caller_ip)
            })),
        Err(rejection) => Ok(rejection.into_response()),
    }
}

async fn serve_layer_range_stream(
    mut socket: WebSocket,
    state: Arc<AppState>,
    executor: Arc<dyn LayerRangeExecutor>,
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
                tracing::trace!(closed = ?changed, "Closing layer-range stream on server shutdown");
                if let Err(err) = socket.send(Message::Close(None)).await {
                    tracing::trace!(error = %err, "Layer-range stream close frame failed");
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
                // Execute frames strictly in arrival order per connection so pipelined prefill
                // micro-batches `[chunk_0, chunk_1, ...]` preserve causal KV/KDA sequence state,
                // then immediately push one-way forwards downstream without awaiting `k+1..N-1`.
                let keep_open = process_layer_range_frame(
                    &mut socket,
                    &state,
                    &executor,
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
                    tracing::debug!(error = %err, "Failed sending Pong on layer-range stream");
                    break;
                }
            }
            Ok(Message::Pong(_) | Message::Text(_)) => {}
            Ok(Message::Close(_)) => break,
            Err(err) => {
                tracing::debug!(error = %err, "Layer-range stream connection closed");
                break;
            }
        }
    }
}

struct VerifiedReturn {
    target: DirectReturnTarget,
    tls_sha256: Option<[u8; 32]>,
}

async fn report_frame_failure(
    socket: &mut WebSocket,
    request_id: u128,
    incoming_depth: usize,
    verified_return: Option<&VerifiedReturn>,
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
                        "Direct error delivery to Phone 0 failed; falling back to inbound socket"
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
                return_url = %vr.target.return_ws_url,
                has_tls = vr.tls_sha256.is_some(),
                incoming_depth,
                "Direct error delivery unavailable without client feature"
            );
        }
    }
    send_inbound_ws_error(socket, request_id, status_code, message).await
}

async fn process_layer_range_frame(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    executor: &Arc<dyn LayerRangeExecutor>,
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
                handle_worker_gpu_prewake(state, executor, wake).await;
                true
            }
            Err(err) => send_inbound_ws_error(socket, 0, STATUS_BAD_REQUEST, err.to_string()).await,
        };
    }
    state.ring_telemetry.touch_rx();
    let (view, aux_bytes) = match LayerRangeBinaryForwardFrame::decode_view_with_aux(raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            return send_inbound_ws_error(socket, 0, STATUS_BAD_REQUEST, err.to_string()).await;
        }
    };
    let in_aux = match aux_bytes {
        Some(bytes) if !bytes.is_empty() => match LayerRangeAuxiliaryState::decode_wire(bytes) {
            Ok(decoded) => decoded,
            Err(err) => {
                return send_inbound_ws_error(
                    socket,
                    view.request_id,
                    STATUS_BAD_REQUEST,
                    err.to_string(),
                )
                .await;
            }
        },
        _ => LayerRangeAuxiliaryState::default(),
    };
    let request_id = view.request_id;
    let incoming_depth = usize::from(view.ring_depth);
    if incoming_depth >= MAX_RING_HOPS {
        let err = ApiError::forbidden(format!(
            "ring hop depth ({incoming_depth}) reached or exceeded maximum ({MAX_RING_HOPS})"
        ));
        return send_inbound_ws_error(socket, request_id, err.status_code(), err.to_string()).await;
    }

    // Validate `direct_return` FIRST; if invalid/SSRF, reply only on the inbound socket and
    // NEVER open a TCP connection to the untrusted `return_ws_url`.
    let verified_return = match view.direct_return {
        Some(target) => {
            match authorize_direct_return_target(state, &target, incoming_depth, caller_ip) {
                Ok(tls_sha256) => Some(VerifiedReturn { target, tls_sha256 }),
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

    let step_res = execute_verified_frame(
        state,
        executor,
        auth_client,
        incoming_depth,
        verified_return.as_ref(),
        LayerRangeFrameFields {
            request_id,
            dtype: view.dtype,
            origin_start_layer: view.origin_start_layer,
            start_layer: view.start_layer,
            end_layer: view.end_layer,
            seq_pos: view.seq_pos,
            batch_tokens: view.batch_tokens,
            hidden_size: view.hidden_size,
            session_id: view.session_id,
            tokens: view.tokens,
            downstream_hops: view.downstream_hops,
            control: view.control,
            stage_telemetry: view.stage_telemetry,
            in_aux,
        },
        view.payload,
    )
    .await;

    match step_res {
        Ok(None) => {
            let ack = RingBinaryForwardAckFrame {
                request_id,
                ring_depth: view.ring_depth,
            }
            .encode_layer_range();
            if let Err(err) = socket.send(Message::Binary(ack.into())).await {
                tracing::trace!(error = %err, "Upstream ring socket closed before forward ack");
            }
            true
        }
        Ok(Some(reply_bytes)) => match socket.send(Message::Binary(reply_bytes.into())).await {
            Ok(()) => true,
            Err(err) => {
                tracing::debug!(error = %err, "Failed writing chained binary result to caller");
                false
            }
        },
        Err((status, msg)) => {
            report_frame_failure(
                socket,
                request_id,
                incoming_depth,
                verified_return.as_ref(),
                status,
                msg,
            )
            .await
        }
    }
}

struct LayerRangeFrameFields {
    request_id: u128,
    dtype: flm_engine::device::ActivationDType,
    origin_start_layer: u32,
    start_layer: u32,
    end_layer: u32,
    seq_pos: u32,
    batch_tokens: u32,
    hidden_size: u32,
    session_id: Option<String>,
    tokens: Option<Vec<u32>>,
    downstream_hops: Vec<RingHopSpec>,
    control: RingFrameControl,
    stage_telemetry: RingStageTelemetry,
    in_aux: LayerRangeAuxiliaryState,
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn expected_stage_ema_ms(state: &AppState, batch_tokens: usize, spec_verify: bool) -> f32 {
    let snap = state.ring_telemetry.snapshot();
    let bucket = if spec_verify {
        snap.spec_ema_ms
    } else if batch_tokens <= 1 {
        snap.one_ema_ms
    } else {
        snap.prefill_ema_ms
    };
    if bucket.is_finite() && bucket > 0.0 {
        bucket
    } else if snap.one_ema_ms.is_finite() && snap.one_ema_ms > 0.0 {
        snap.one_ema_ms
    } else {
        0.0
    }
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn schedule_delayed_gpu_prewake(
    state: &Arc<AppState>,
    fields: &LayerRangeFrameFields,
    next_peer_tls: Option<[u8; 32]>,
    verified_return: Option<&VerifiedReturn>,
    batch_tokens: usize,
) {
    if !state.placement.gpu_prewake {
        return;
    }
    let target = if let Some(next_hop) = fields.downstream_hops.first() {
        match http_to_ws_endpoint(&next_hop.endpoint, LAYER_RANGE_STREAM_PATH) {
            Ok(ws_url) => Some((
                ws_url,
                next_hop.bearer_token.clone(),
                next_peer_tls,
                "next hop",
            )),
            Err(err) => {
                tracing::debug!(error = %err, endpoint = %next_hop.endpoint, "Skipped hop-ahead GPU prewake for unparseable endpoint");
                None
            }
        }
    } else {
        verified_return.map(|vr| {
            (
                vr.target.return_ws_url.clone(),
                vr.target.bearer_token.clone(),
                vr.tls_sha256,
                "head return",
            )
        })
    };
    let Some((target_ws_url, bearer, tls_fp, role_label)) = target else {
        return;
    };
    let stage_ema_ms = expected_stage_ema_ms(state, batch_tokens, fields.control.spec_verify);
    let delay_ms = (stage_ema_ms - GPU_WAKE_LEAD_MS).max(0.0);
    let delay_secs = if delay_ms.is_finite() && delay_ms > 0.0 {
        (delay_ms / MS_PER_SECOND_F32).clamp(0.0, MAX_GPU_WAKE_DELAY_SECS)
    } else {
        0.0
    };
    let wake_bytes = RingBinaryGpuWakeFrame {
        seq_pos: fields.seq_pos,
        budget_ms: HOP_AHEAD_GPU_PREWAKE_BUDGET_MS,
    }
    .encode();
    let keepalive_ms = effective_worker_wire_keepalive_ms(state);
    let state_c = Arc::clone(state);
    tokio::spawn(async move {
        if delay_secs > 0.0 {
            tokio::time::sleep(std::time::Duration::from_secs_f32(delay_secs)).await;
        }
        if state_c.shutdown.load(Ordering::Acquire) {
            return;
        }
        let peer = WsPeerTarget::new(&target_ws_url, bearer.as_deref())
            .with_tls_cert_sha256(tls_fp)
            .with_keepalive_ms((keepalive_ms > 0).then_some(keepalive_ms));
        if let Err(err) = global_binary_ring_pool()
            .send_one_way(&peer, wake_bytes)
            .await
        {
            tracing::debug!(
                error = %err,
                endpoint = %target_ws_url,
                target_role = role_label,
                "Delayed GPU prewake send failed"
            );
        }
    });
}

fn api_err_pair(err: &ApiError) -> (u16, String) {
    (err.status_code(), err.to_string())
}

async fn execute_verified_frame(
    state: &Arc<AppState>,
    executor: &Arc<dyn LayerRangeExecutor>,
    auth_client: Option<&AuthenticatedClient>,
    incoming_depth: usize,
    verified_return: Option<&VerifiedReturn>,
    fields: LayerRangeFrameFields,
    payload: &[u8],
) -> Result<Option<Vec<u8>>, (u16, String)> {
    let session_id =
        validate_frame_session_id(fields.session_id.as_deref()).map_err(|e| api_err_pair(&e))?;
    validate_configured_ring_hops(state, &fields.downstream_hops, incoming_depth)
        .map_err(|e| api_err_pair(&e))?;
    let next_peer_tls = if let Some(first_hop) = fields.downstream_hops.first() {
        let has_bearer = first_hop
            .bearer_token
            .as_deref()
            .is_some_and(|t| !t.trim().is_empty());
        Some(
            authorize_pipeline_neighbor(state, &first_hop.endpoint, has_bearer)
                .map_err(|e| api_err_pair(&e))?,
        )
    } else {
        None
    };

    let wire = LayerRangeWireHeader {
        dtype: fields.dtype,
        batch_tokens: usize::try_from(fields.batch_tokens)
            .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?,
        hidden_size: usize::try_from(fields.hidden_size)
            .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?,
        start_layer: usize::try_from(fields.start_layer)
            .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?,
        end_layer: usize::try_from(fields.end_layer)
            .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?,
        seq_pos: usize::try_from(fields.seq_pos)
            .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?,
    };
    let mut req = wire
        .decode_request(payload)
        .map_err(|e| api_err_pair(&executor_error_to_api(&e)))?;
    let (_max_toks, mut reservation) = state
        .authorize_and_reserve_model_quota(auth_client, None, req.batch_tokens.max(1), 0)
        .map_err(|e| api_err_pair(&e))?;

    req.session_id = session_id.clone();
    req.tokens = fields.tokens.clone();
    req.capture_speculative_snapshots = fields.control.spec_verify;
    let batch_tokens = req.batch_tokens;
    let hidden_size = req.hidden_size;
    let start_layer = req.start_layer;
    let end_layer = req.end_layer;
    let frame_control = fields.control;
    #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
    schedule_delayed_gpu_prewake(
        state,
        &fields,
        next_peer_tls.flatten(),
        verified_return,
        batch_tokens,
    );
    let exec_c = Arc::clone(executor);
    let state_c = Arc::clone(state);
    let in_aux = fields.in_aux.clone();
    let (local_resp, local_aux, effective_seq_pos, local_compute_ms) = tokio::task::spawn_blocking(
        move || -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState, usize, f32), (u16, String)> {
            let t0 = Instant::now();
            state_c.ring_telemetry.record_gpu_active();
            apply_ring_frame_control(&*exec_c, &mut req, frame_control, &state_c.ring_telemetry)?;
            let eff_pos = req.seq_pos;
            let (resp, out_aux) = exec_c
                .forward_layer_range_with_aux(&req, &in_aux)
                .map_err(|e| api_err_pair(&executor_error_to_api(&e)))?;
            state_c.ring_telemetry.record_gpu_active();
            let compute_ms = (t0.elapsed().as_secs_f32() * 1_000.0).max(f32::MIN_POSITIVE);
            Ok((resp, out_aux, eff_pos, compute_ms))
        },
    )
    .await
    .map_err(|join_err| {
        let err = ApiError::internal(
            format!("layer-range stream executor failed: {join_err}"),
            names::ERROR_TYPE_INFERENCE,
        );
        api_err_pair(&err)
    })??;

    let local_amax = scan_hidden_amax_and_finiteness(
        &local_resp.hidden_state,
        start_layer,
        end_layer,
        effective_seq_pos,
        hidden_size,
    )
    .map_err(|msg| (STATUS_INTERNAL, msg))?;

    let updated_telemetry = state.ring_telemetry.record_stage_compute(
        fields.stage_telemetry,
        batch_tokens,
        frame_control.spec_verify,
        local_compute_ms,
        local_amax,
    );

    if let Some(ref mut guard) = reservation {
        let usage = guard.commit_actual((batch_tokens.max(1)) as u64);
        tracing::trace!(
            rpm = usage.requests_last_minute,
            "committed layer-range stream quota"
        );
    }

    dispatch_post_local(
        state,
        incoming_depth,
        next_peer_tls.flatten(),
        verified_return,
        &fields,
        session_id,
        (local_resp, local_aux, updated_telemetry),
    )
    .await
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn encode_downstream_forward(
    incoming_depth: usize,
    next_hop: &RingHopSpec,
    remaining: &[RingHopSpec],
    fields: &LayerRangeFrameFields,
    session_id: Option<String>,
    direct_return: Option<DirectReturnTarget>,
    output: (&[f32], &LayerRangeAuxiliaryState, RingStageTelemetry),
) -> Result<(String, Vec<u8>), (u16, String)> {
    let (hidden_state, out_aux, stage_telemetry) = output;
    let ws_url = http_to_ws_endpoint(&next_hop.endpoint, LAYER_RANGE_STREAM_PATH)
        .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let next_depth = u16::try_from(incoming_depth.saturating_add(1))
        .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let start_u32 =
        u32::try_from(next_hop.start_layer).map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let end_u32 =
        u32::try_from(next_hop.end_layer).map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let mut next_payload = Vec::with_capacity(next_hop.dtype.wire_byte_len(hidden_state.len()));
    next_hop.dtype.encode(hidden_state, &mut next_payload);
    let aux_bytes = if out_aux.is_empty() {
        None
    } else {
        Some(
            out_aux
                .encode_wire(next_hop.dtype)
                .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?,
        )
    };
    let next_bytes = LayerRangeBinaryForwardFrame {
        request_id: fields.request_id,
        ring_depth: next_depth,
        dtype: next_hop.dtype,
        origin_start_layer: fields.origin_start_layer,
        start_layer: start_u32,
        end_layer: end_u32,
        seq_pos: fields.seq_pos,
        batch_tokens: fields.batch_tokens,
        hidden_size: fields.hidden_size,
        session_id,
        tokens: fields.tokens.clone(),
        downstream_hops: remaining.to_vec(),
        direct_return,
        control: fields.control,
        stage_telemetry,
        payload: next_payload,
    }
    .encode_with_meta_and_aux(fields.control, stage_telemetry, aux_bytes.as_deref())
    .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    Ok((ws_url, next_bytes))
}

async fn dispatch_post_local(
    state: &AppState,
    incoming_depth: usize,
    next_peer_tls: Option<[u8; 32]>,
    verified_return: Option<&VerifiedReturn>,
    fields: &LayerRangeFrameFields,
    session_id: Option<String>,
    output: (
        RemoteLayerRangeResponse,
        LayerRangeAuxiliaryState,
        RingStageTelemetry,
    ),
) -> Result<Option<Vec<u8>>, (u16, String)> {
    let (local_resp, local_aux, stage_telemetry) = output;
    if let Some((next_hop, remaining)) = fields.downstream_hops.split_first() {
        #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
        {
            let (ws_url, next_bytes) = encode_downstream_forward(
                incoming_depth,
                next_hop,
                remaining,
                fields,
                session_id,
                verified_return.map(|vr| vr.target.clone()),
                (&local_resp.hidden_state, &local_aux, stage_telemetry),
            )?;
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

            let batch_tokens = usize::try_from(fields.batch_tokens)
                .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
            let timeout = compute_ring_hop_timeout(state, next_hop, remaining, batch_tokens);
            let reply = pool
                .request_multiplexed(&peer, fields.request_id, next_bytes, timeout)
                .await
                .map_err(|err| match err {
                    flm_runtime::ring_stream::RingStreamError::PeerError {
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
                has_aux = !local_aux.is_empty(),
                hops_recorded = stage_telemetry.hop_count,
                "Binary ring forwarding requires flm-serve client feature"
            );
            let err = ApiError::not_implemented(
                "binary ring forwarding requires flm-serve 'client' feature",
            );
            return Err(api_err_pair(&err));
        }
    }

    let end_u32 =
        u32::try_from(local_resp.end_layer).map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let dev_u32 =
        u32::try_from(local_resp.device).map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?;
    let mut out_payload =
        Vec::with_capacity(fields.dtype.wire_byte_len(local_resp.hidden_state.len()));
    fields
        .dtype
        .encode(&local_resp.hidden_state, &mut out_payload);
    let out_aux_bytes = if local_aux.is_empty() {
        None
    } else {
        Some(
            local_aux
                .encode_wire(fields.dtype)
                .map_err(|e| (STATUS_BAD_REQUEST, e.to_string()))?,
        )
    };
    let result_bytes = LayerRangeBinaryResultFrame {
        request_id: fields.request_id,
        return_ticket: verified_return.map_or(0, |vr| vr.target.return_ticket),
        dtype: fields.dtype,
        start_layer: fields.origin_start_layer,
        end_layer: end_u32,
        batch_tokens: fields.batch_tokens,
        hidden_size: fields.hidden_size,
        device: dev_u32,
        payload: out_payload,
    }
    .encode_with_telemetry_and_aux(stage_telemetry, out_aux_bytes.as_deref())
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
                        format!("direct_return tail delivery failed: {err}"),
                    )
                })?;
            state.direct_tail_deliveries.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        #[cfg(not(all(feature = "client", not(target_arch = "wasm32"))))]
        {
            tracing::debug!(url = %vr.target.return_ws_url, "Direct return requires client feature");
            let err = ApiError::not_implemented(
                "direct_return delivery requires flm-serve 'client' feature",
            );
            return Err(api_err_pair(&err));
        }
    }

    Ok(Some(result_bytes))
}

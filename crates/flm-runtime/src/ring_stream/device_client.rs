//! Synchronous-to-async bridge executing [`RemoteLayerRangeRequest`] forwards, in-band control
//! headers, opt-in `GpuWake` hints, and chained-timeout wavefront batches over [`BinaryRingWsPool`].

use std::{
    sync::{Arc, mpsc as std_mpsc},
    time::{Duration, Instant},
};

use flm_config::placement::WireActivationDType;
use flm_engine::device::{
    ActivationDType, LayerRange, RemoteLayerRangeRequest, RemoteLayerRangeResponse, RingHopSpec,
    layer_range::{
        LayerRangeAuxiliaryState, compute_layer_range_request_timeout, total_chain_layers,
    },
    validate_layer_range_request,
};

use super::{
    BinaryRingTelemetry, BinaryRingWsPool, DirectReturnEndpoint, DirectReturnTarget,
    LayerRangeBinaryForwardFrame, LayerRangeBinaryResultFrame, MAX_GPU_PREWAKE_MS,
    RingBinaryGpuWakeFrame, RingFrameControl, RingStageTelemetry, RingStreamError, WsPeerTarget,
    block_on_ring_ws, generate_capability_u128, pool::ring_ws_runtime_handle,
};
use crate::{
    layer_range_placement::resolve_wire_activation_dtype_for_payload,
    remote_layer_range::RemoteLayerRangeError,
};

const MIN_STREAM_IN_FLIGHT: usize = 2;
const MAX_STREAM_IN_FLIGHT: usize = 16;
const STREAM_HOP_HEADROOM: usize = 2;

#[derive(Clone, Copy)]
struct StreamReqMeta {
    request_id: u128,
    dtype: ActivationDType,
    start_layer: usize,
    end_layer: usize,
    batch_tokens: usize,
    hidden_size: usize,
    hidden_elems: usize,
}

impl StreamReqMeta {
    const fn from_request(
        request_id: u128,
        dtype: ActivationDType,
        req: &RemoteLayerRangeRequest,
    ) -> Self {
        Self {
            request_id,
            dtype,
            start_layer: req.start_layer,
            end_layer: req.end_layer,
            batch_tokens: req.batch_tokens,
            hidden_size: req.hidden_size,
            hidden_elems: req.hidden_state.len(),
        }
    }
}

/// Rewrites all `downstream_hops` wire dtypes when byte-aware `WireActivationDType::Auto` is active.
pub(crate) fn rewrite_hops_for_frame_dtype(
    downstream_hops: &[RingHopSpec],
    frame_dtype: ActivationDType,
    override_hops: bool,
) -> Vec<RingHopSpec> {
    if !override_hops {
        return downstream_hops.to_vec();
    }
    downstream_hops
        .iter()
        .map(|hop| RingHopSpec {
            endpoint: hop.endpoint.clone(),
            start_layer: hop.start_layer,
            end_layer: hop.end_layer,
            dtype: frame_dtype,
            bearer_token: hop.bearer_token.clone(),
        })
        .collect()
}

/// Encodes a [`RemoteLayerRangeRequest`], optional [`LayerRangeAuxiliaryState`], and in-band
/// [`RingFrameControl`] into `FLMR` frame bytes.
pub(crate) fn encode_layer_range_ws_forward_with_aux(
    request_id: u128,
    dtype: ActivationDType,
    req: &RemoteLayerRangeRequest,
    aux: &LayerRangeAuxiliaryState,
    downstream_hops: Vec<RingHopSpec>,
    direct_return: Option<DirectReturnTarget>,
    control: RingFrameControl,
) -> Result<Vec<u8>, RingStreamError> {
    let start_layer = u32::try_from(req.start_layer)
        .map_err(|_e| RingStreamError::Codec("start_layer overflows u32".to_owned()))?;
    let end_layer = u32::try_from(req.end_layer)
        .map_err(|_e| RingStreamError::Codec("end_layer overflows u32".to_owned()))?;
    let seq_pos = u32::try_from(req.seq_pos)
        .map_err(|_e| RingStreamError::Codec("seq_pos overflows u32".to_owned()))?;
    let batch_tokens = u32::try_from(req.batch_tokens)
        .map_err(|_e| RingStreamError::Codec("batch_tokens overflows u32".to_owned()))?;
    let hidden_size = u32::try_from(req.hidden_size)
        .map_err(|_e| RingStreamError::Codec("hidden_size overflows u32".to_owned()))?;
    let mut payload = Vec::with_capacity(dtype.wire_byte_len(req.hidden_state.len()));
    dtype.encode(&req.hidden_state, &mut payload);
    let aux_bytes = if aux.is_empty() {
        None
    } else {
        Some(
            aux.encode_wire(dtype)
                .map_err(|err| RingStreamError::Codec(err.to_string()))?,
        )
    };
    let tokens = req.tokens.as_ref().filter(|toks| !toks.is_empty()).cloned();
    let mut wire_control = control;
    if req.capture_speculative_snapshots {
        wire_control.spec_verify = true;
    }
    LayerRangeBinaryForwardFrame {
        request_id,
        ring_depth: 0,
        dtype,
        origin_start_layer: start_layer,
        start_layer,
        end_layer,
        seq_pos,
        batch_tokens,
        hidden_size,
        session_id: req.session_id.clone(),
        tokens,
        downstream_hops,
        direct_return,
        control: wire_control,
        stage_telemetry: RingStageTelemetry::default(),
        payload,
    }
    .encode_with_meta_and_aux(
        wire_control,
        RingStageTelemetry::default(),
        aux_bytes.as_deref(),
    )
}

/// Decodes and validates a [`LayerRangeBinaryResultFrame`], its optional auxiliary state, and
/// records any [`RingStageTelemetry`].
pub(crate) fn decode_layer_range_ws_result_with_aux(
    ws_url: &str,
    raw_frame: &[u8],
    expected_request_id: u128,
    req: &RemoteLayerRangeRequest,
    expected_end_layer: usize,
    lap_ms: f32,
    telemetry: &BinaryRingTelemetry,
) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), RemoteLayerRangeError> {
    let meta = StreamReqMeta::from_request(expected_request_id, ActivationDType::F32, req);
    decode_layer_range_ws_result_meta_with_aux(
        ws_url,
        raw_frame,
        meta,
        expected_end_layer,
        lap_ms,
        telemetry,
    )
}

fn decode_layer_range_ws_result_meta_with_aux(
    ws_url: &str,
    raw_frame: &[u8],
    meta: StreamReqMeta,
    expected_end_layer: usize,
    lap_ms: f32,
    telemetry: &BinaryRingTelemetry,
) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState), RemoteLayerRangeError> {
    let (frame, stage_tel, aux_bytes) =
        LayerRangeBinaryResultFrame::decode_with_telemetry_and_aux(raw_frame)
            .map_err(|err| map_ring_stream_error(ws_url, err))?;
    if frame.request_id != meta.request_id {
        return Err(RemoteLayerRangeError::InvalidHeader {
            url: ws_url.to_owned(),
            header: "flmr.request_id",
            reason: format!(
                "result request_id {:#034x} did not match {:#034x}",
                frame.request_id, meta.request_id
            ),
        });
    }
    let got_batch_tokens = usize::try_from(frame.batch_tokens).map_err(|err| {
        RemoteLayerRangeError::InvalidHeader {
            url: ws_url.to_owned(),
            header: "flmr.batch_tokens",
            reason: err.to_string(),
        }
    })?;
    let got_hidden_size =
        usize::try_from(frame.hidden_size).map_err(|err| RemoteLayerRangeError::InvalidHeader {
            url: ws_url.to_owned(),
            header: "flmr.hidden_size",
            reason: err.to_string(),
        })?;
    let got_start =
        usize::try_from(frame.start_layer).map_err(|err| RemoteLayerRangeError::InvalidHeader {
            url: ws_url.to_owned(),
            header: "flmr.start_layer",
            reason: err.to_string(),
        })?;
    let got_end =
        usize::try_from(frame.end_layer).map_err(|err| RemoteLayerRangeError::InvalidHeader {
            url: ws_url.to_owned(),
            header: "flmr.end_layer",
            reason: err.to_string(),
        })?;
    let device =
        usize::try_from(frame.device).map_err(|err| RemoteLayerRangeError::InvalidHeader {
            url: ws_url.to_owned(),
            header: "flmr.device",
            reason: err.to_string(),
        })?;
    if got_batch_tokens != meta.batch_tokens || got_hidden_size != meta.hidden_size {
        return Err(RemoteLayerRangeError::ShapeMismatch {
            url: ws_url.to_owned(),
            got_batch_tokens,
            got_hidden_size,
            want_batch_tokens: meta.batch_tokens,
            want_hidden_size: meta.hidden_size,
        });
    }
    if got_start != meta.start_layer || got_end != expected_end_layer {
        return Err(RemoteLayerRangeError::RangeMismatch {
            url: ws_url.to_owned(),
            got_start,
            got_end,
            want_start: meta.start_layer,
            want_end: expected_end_layer,
        });
    }
    let mut hidden_state = vec![0.0_f32; meta.hidden_elems];
    frame.dtype.decode(&frame.payload, &mut hidden_state)?;
    let out_aux = match aux_bytes {
        Some(ref bytes) if !bytes.is_empty() => LayerRangeAuxiliaryState::decode_wire(bytes)?,
        _ => LayerRangeAuxiliaryState::default(),
    };
    telemetry.record_lap_telemetry(lap_ms, stage_tel);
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

/// Converts a [`RingStreamError`] into a [`RemoteLayerRangeError`], preserving HTTP-equivalent
/// status codes so `FailoverLayerRangeDevice` standby promotion and cold-session replay work identically.
pub(crate) fn map_ring_stream_error(url: &str, err: RingStreamError) -> RemoteLayerRangeError {
    match err {
        RingStreamError::InvalidUrl { url: bad, reason } => {
            RemoteLayerRangeError::InvalidUrl { url: bad, reason }
        }
        RingStreamError::PeerError {
            status_code,
            message,
        } => RemoteLayerRangeError::PeerStatus {
            url: url.to_owned(),
            status: status_code,
            body: message,
        },
        RingStreamError::UpgradeRejected {
            url: target,
            status,
            reason,
        } => RemoteLayerRangeError::PeerStatus {
            url: target,
            status,
            body: reason,
        },
        RingStreamError::Timeout {
            url: target,
            elapsed_ms,
        } => RemoteLayerRangeError::PeerStatus {
            url: target,
            status: 408,
            body: format!("binary ring WebSocket timed out after {elapsed_ms} ms"),
        },
        RingStreamError::Transport {
            url: target,
            reason,
        } => RemoteLayerRangeError::PeerStatus {
            url: target,
            status: 503,
            body: reason,
        },
        RingStreamError::AuthFailed(msg) => RemoteLayerRangeError::PeerStatus {
            url: url.to_owned(),
            status: 401,
            body: msg,
        },
        RingStreamError::TicketMismatch { .. } => RemoteLayerRangeError::PeerStatus {
            url: url.to_owned(),
            status: 403,
            body: err.to_string(),
        },
        RingStreamError::CapacityExceeded { .. } => RemoteLayerRangeError::PeerStatus {
            url: url.to_owned(),
            status: 429,
            body: err.to_string(),
        },
        RingStreamError::Codec(reason) => RemoteLayerRangeError::InvalidHeader {
            url: url.to_owned(),
            header: "flmr.frame",
            reason,
        },
    }
}

/// Shared connection context for outbound `RemoteLayerRangeDevice` WebSocket forwards.
pub(crate) struct LayerRangeWsClientCtx<'a> {
    pub(crate) pool: &'a Arc<BinaryRingWsPool>,
    pub(crate) ws_url: &'a str,
    pub(crate) bearer_token: Option<&'a str>,
    pub(crate) dtype: ActivationDType,
    pub(crate) auto_dtype_remote_hops: Option<usize>,
    pub(crate) control: RingFrameControl,
    pub(crate) keepalive_ms: Option<u16>,
    pub(crate) lap_timeout_override: Option<Duration>,
    pub(crate) telemetry: &'a BinaryRingTelemetry,
}

impl LayerRangeWsClientCtx<'_> {
    const fn resolve_dtype(&self, activation_elems: usize) -> ActivationDType {
        match self.auto_dtype_remote_hops {
            Some(hops) => resolve_wire_activation_dtype_for_payload(
                WireActivationDType::Auto,
                hops,
                activation_elems,
            ),
            None => self.dtype,
        }
    }

    fn lap_timeout(
        &self,
        start_layer: usize,
        end_layer: usize,
        batch_tokens: usize,
        downstream_hops: &[RingHopSpec],
    ) -> Duration {
        self.lap_timeout_override.unwrap_or_else(|| {
            let layers = total_chain_layers(start_layer, end_layer, downstream_hops);
            compute_layer_range_request_timeout(
                downstream_hops.len(),
                layers,
                batch_tokens,
                None,
                true,
            )
        })
    }
}

/// Sends an opt-in 12-byte [`RingBinaryGpuWakeFrame`] to `ws_url`.
pub(crate) fn send_gpu_prewake_ws(
    pool: &Arc<BinaryRingWsPool>,
    ws_url: &str,
    bearer_token: Option<&str>,
    keepalive_ms: Option<u16>,
    seq_pos: u32,
    budget_ms: u16,
) -> Result<(), RingStreamError> {
    let clamped = budget_ms.clamp(1, MAX_GPU_PREWAKE_MS);
    let frame_bytes = RingBinaryGpuWakeFrame {
        seq_pos,
        budget_ms: clamped,
    }
    .encode();
    let pool_c = Arc::clone(pool);
    let url_c = ws_url.to_owned();
    let bearer_c = bearer_token.map(str::to_owned);
    block_on_ring_ws(async move {
        let peer = WsPeerTarget::new(&url_c, bearer_c.as_deref()).with_keepalive_ms(keepalive_ms);
        pool_c.send_one_way(&peer, frame_bytes).await
    })
}

/// Executes a single one-way binary WS forward awaiting 1-hop `Tail -> Head` direct return.
pub(crate) fn send_layer_range_ws_direct_raw(
    ctx: &LayerRangeWsClientCtx<'_>,
    req: &RemoteLayerRangeRequest,
    aux: &LayerRangeAuxiliaryState,
    downstream_hops: &[RingHopSpec],
    return_ep: &DirectReturnEndpoint,
) -> Result<(u128, Vec<u8>, f32), RingStreamError> {
    let request_id = generate_capability_u128()?;
    let (target, guard) = return_ep.issue_target(request_id)?;
    let frame_dtype = ctx.resolve_dtype(req.hidden_state.len());
    let hops = rewrite_hops_for_frame_dtype(
        downstream_hops,
        frame_dtype,
        ctx.auto_dtype_remote_hops.is_some(),
    );
    let frame_bytes = encode_layer_range_ws_forward_with_aux(
        request_id,
        frame_dtype,
        req,
        aux,
        hops,
        Some(target),
        ctx.control,
    )?;
    let timeout = ctx.lap_timeout(
        req.start_layer,
        req.end_layer,
        req.batch_tokens,
        downstream_hops,
    );
    let pool_c = Arc::clone(ctx.pool);
    let url_c = ctx.ws_url.to_owned();
    let bearer_c = ctx.bearer_token.map(str::to_owned);
    let start_layer = req.start_layer;
    let end_layer = req.end_layer;
    let keepalive_ms = ctx.keepalive_ms;
    let started = Instant::now();
    let raw = block_on_ring_ws(async move {
        let peer = WsPeerTarget::new(&url_c, bearer_c.as_deref())
            .with_stage_range(start_layer, end_layer)
            .with_keepalive_ms(keepalive_ms);
        pool_c
            .send_one_way_await_return(&peer, frame_bytes, guard, timeout)
            .await
    })?;
    let lap_ms = started.elapsed().as_secs_f32() * 1_000.0;
    ctx.telemetry.add_ws_forward_frames(1);
    ctx.telemetry.record_forward_dtype(frame_dtype, 1);
    ctx.telemetry.record_direct_return();
    Ok((request_id, raw, lap_ms))
}

/// Executes a single multiplexed binary WS ring chain without a separate return URL.
pub(crate) fn send_layer_range_ws_chain_raw(
    ctx: &LayerRangeWsClientCtx<'_>,
    req: &RemoteLayerRangeRequest,
    aux: &LayerRangeAuxiliaryState,
    downstream_hops: &[RingHopSpec],
) -> Result<(u128, Vec<u8>, f32), RingStreamError> {
    let request_id = generate_capability_u128()?;
    let frame_dtype = ctx.resolve_dtype(req.hidden_state.len());
    let hops = rewrite_hops_for_frame_dtype(
        downstream_hops,
        frame_dtype,
        ctx.auto_dtype_remote_hops.is_some(),
    );
    let frame_bytes = encode_layer_range_ws_forward_with_aux(
        request_id,
        frame_dtype,
        req,
        aux,
        hops,
        None,
        ctx.control,
    )?;
    let timeout = ctx.lap_timeout(
        req.start_layer,
        req.end_layer,
        req.batch_tokens,
        downstream_hops,
    );
    let pool_c = Arc::clone(ctx.pool);
    let url_c = ctx.ws_url.to_owned();
    let bearer_c = ctx.bearer_token.map(str::to_owned);
    let start_layer = req.start_layer;
    let end_layer = req.end_layer;
    let keepalive_ms = ctx.keepalive_ms;
    let started = Instant::now();
    let raw = block_on_ring_ws(async move {
        let peer = WsPeerTarget::new(&url_c, bearer_c.as_deref())
            .with_stage_range(start_layer, end_layer)
            .with_keepalive_ms(keepalive_ms);
        pool_c
            .request_multiplexed(&peer, request_id, frame_bytes, timeout)
            .await
    })?;
    let lap_ms = started.elapsed().as_secs_f32() * 1_000.0;
    ctx.telemetry.add_ws_forward_frames(1);
    ctx.telemetry.record_forward_dtype(frame_dtype, 1);
    ctx.telemetry.record_ws_chained_result();
    Ok((request_id, raw, lap_ms))
}

/// Pipelines multiple ordered micro-batches concurrently around a one-way binary ring with
/// chained per-lap timeouts (`lapWait`: chunk `k`'s timeout starts strictly after chunk `k - 1`).
pub(crate) fn pipeline_layer_range_ws_direct_with_aux(
    ctx: &LayerRangeWsClientCtx<'_>,
    requests: &[(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)],
    downstream_hops: &[RingHopSpec],
    return_ep: &DirectReturnEndpoint,
) -> Result<
    Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>,
    Result<RingStreamError, RemoteLayerRangeError>,
> {
    let mut ids = Vec::with_capacity(requests.len());
    let mut dtypes = Vec::with_capacity(requests.len());
    let mut batch = Vec::with_capacity(requests.len());
    let mut max_batch_tokens = 1usize;
    for (idx, (req, aux)) in requests.iter().enumerate() {
        max_batch_tokens = max_batch_tokens.max(req.batch_tokens);
        let req_id = generate_capability_u128().map_err(Ok)?;
        let (target, guard) = return_ep.issue_target(req_id).map_err(Ok)?;
        let frame_dtype = ctx.resolve_dtype(req.hidden_state.len());
        let hops = rewrite_hops_for_frame_dtype(
            downstream_hops,
            frame_dtype,
            ctx.auto_dtype_remote_hops.is_some(),
        );
        let ctrl = if idx == 0 {
            ctx.control
        } else {
            RingFrameControl {
                spec_verify: ctx.control.spec_verify,
                ..RingFrameControl::default()
            }
        };
        let bytes = encode_layer_range_ws_forward_with_aux(
            req_id,
            frame_dtype,
            req,
            aux,
            hops,
            Some(target),
            ctrl,
        )
        .map_err(Ok)?;
        ids.push(req_id);
        dtypes.push(frame_dtype);
        batch.push((bytes, guard));
    }
    let stage = requests.first().map(|(r, _)| (r.start_layer, r.end_layer));
    let (s_start, s_end) = stage.unwrap_or((0, 0));
    let per_lap_timeout = ctx.lap_timeout(s_start, s_end, max_batch_tokens, downstream_hops);
    let pool_c = Arc::clone(ctx.pool);
    let url_c = ctx.ws_url.to_owned();
    let bearer_c = ctx.bearer_token.map(str::to_owned);
    let keepalive_ms = ctx.keepalive_ms;
    let started = Instant::now();
    let raw_frames = block_on_ring_ws(async move {
        let mut peer =
            WsPeerTarget::new(&url_c, bearer_c.as_deref()).with_keepalive_ms(keepalive_ms);
        if let Some((start_l, end_l)) = stage {
            peer = peer.with_stage_range(start_l, end_l);
        }
        pool_c
            .pipeline_one_way_batch(&peer, batch, per_lap_timeout)
            .await
    })
    .map_err(Ok)?;
    let mean_lap_ms = match u16::try_from(requests.len()) {
        Ok(0) => 0.0,
        Ok(n) => (started.elapsed().as_secs_f32() * 1_000.0) / f32::from(n),
        Err(_overflow) => started.elapsed().as_secs_f32() * 1_000.0,
    };

    ctx.telemetry.add_ws_forward_frames(requests.len() as u64);
    for dt in dtypes {
        ctx.telemetry.record_forward_dtype(dt, 1);
    }
    let mut responses = Vec::with_capacity(requests.len());
    for (((req, _), req_id), raw) in requests.iter().zip(ids).zip(raw_frames) {
        let expected_end = downstream_hops
            .last()
            .map_or(req.end_layer, |hop| hop.end_layer);
        let decoded = decode_layer_range_ws_result_with_aux(
            ctx.ws_url,
            &raw,
            req_id,
            req,
            expected_end,
            mean_lap_ms,
            ctx.telemetry,
        )
        .map_err(Err)?;
        ctx.telemetry.record_direct_return();
        responses.push(decoded);
    }
    Ok(responses)
}

fn encode_stream_wavefront_item(
    ctx: &LayerRangeWsClientCtx<'_>,
    req: &RemoteLayerRangeRequest,
    aux: &LayerRangeAuxiliaryState,
    idx: usize,
    downstream_hops: &[RingHopSpec],
    return_ep: &DirectReturnEndpoint,
) -> Result<(StreamReqMeta, Vec<u8>, super::DirectReturnTicketGuard), RingStreamError> {
    let req_id = generate_capability_u128()?;
    let (target, guard) = return_ep.issue_target(req_id)?;
    let frame_dtype = ctx.resolve_dtype(req.hidden_state.len());
    let hops = rewrite_hops_for_frame_dtype(
        downstream_hops,
        frame_dtype,
        ctx.auto_dtype_remote_hops.is_some(),
    );
    let ctrl = if idx == 0 {
        ctx.control
    } else {
        RingFrameControl {
            spec_verify: ctx.control.spec_verify,
            ..RingFrameControl::default()
        }
    };
    let bytes = encode_layer_range_ws_forward_with_aux(
        req_id,
        frame_dtype,
        req,
        aux,
        hops,
        Some(target),
        ctrl,
    )?;
    Ok((
        StreamReqMeta::from_request(req_id, frame_dtype, req),
        bytes,
        guard,
    ))
}

fn decode_stream_wavefront_frames(
    ctx: &LayerRangeWsClientCtx<'_>,
    metas: Vec<StreamReqMeta>,
    raw_frames: Vec<Vec<u8>>,
    downstream_hops: &[RingHopSpec],
    elapsed: Duration,
) -> Result<
    Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>,
    Result<RingStreamError, RemoteLayerRangeError>,
> {
    if raw_frames.len() != metas.len() {
        return Err(Ok(RingStreamError::Codec(format!(
            "binary ring WS stream returned {} frames for {} requests",
            raw_frames.len(),
            metas.len()
        ))));
    }
    let mean_lap_ms = match u16::try_from(metas.len()) {
        Ok(0) => 0.0,
        Ok(n) => (elapsed.as_secs_f32() * 1_000.0) / f32::from(n),
        Err(_overflow) => elapsed.as_secs_f32() * 1_000.0,
    };
    ctx.telemetry.add_ws_forward_frames(metas.len() as u64);
    let mut responses = Vec::with_capacity(metas.len());
    for (meta, raw) in metas.into_iter().zip(raw_frames) {
        ctx.telemetry.record_forward_dtype(meta.dtype, 1);
        let expected_end = downstream_hops
            .last()
            .map_or(meta.end_layer, |hop| hop.end_layer);
        let decoded = decode_layer_range_ws_result_meta_with_aux(
            ctx.ws_url,
            &raw,
            meta,
            expected_end,
            mean_lap_ms,
            ctx.telemetry,
        )
        .map_err(Err)?;
        ctx.telemetry.record_direct_return();
        responses.push(decoded);
    }
    Ok(responses)
}

/// Streams ordered prefill micro-batches from `rx` onto a one-way direct-return binary ring as
/// soon as each upstream micro-batch finishes, overlapping head-stage compute with downstream
/// worker stages while bounding in-flight ring frames.
pub(crate) fn pipeline_layer_range_ws_direct_stream_with_aux(
    ctx: &LayerRangeWsClientCtx<'_>,
    rx: std_mpsc::Receiver<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)>,
    first_item: (RemoteLayerRangeRequest, LayerRangeAuxiliaryState),
    range_and_hidden: (LayerRange, usize, usize),
    downstream_hops: &[RingHopSpec],
    return_ep: &DirectReturnEndpoint,
    mut capture_for_fallback: Option<&mut Vec<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)>>,
) -> Result<
    Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>,
    Result<RingStreamError, RemoteLayerRangeError>,
> {
    let (served_range, hidden_size, expected_count) = range_and_hidden;
    let max_in_flight = downstream_hops
        .len()
        .saturating_add(STREAM_HOP_HEADROOM)
        .clamp(MIN_STREAM_IN_FLIGHT, MAX_STREAM_IN_FLIGHT);
    let rt_handle = ring_ws_runtime_handle().map_err(Ok)?;
    let stage = (first_item.0.start_layer, first_item.0.end_layer);
    let per_lap_timeout =
        ctx.lap_timeout(stage.0, stage.1, first_item.0.batch_tokens, downstream_hops);
    let (tokio_tx, tokio_rx) = tokio::sync::mpsc::channel(max_in_flight);
    let (done_tx, done_rx) = std_mpsc::sync_channel(1);
    let pool_c = Arc::clone(ctx.pool);
    let url_c = ctx.ws_url.to_owned();
    let bearer_c = ctx.bearer_token.map(str::to_owned);
    let keepalive_ms = ctx.keepalive_ms;
    let started = Instant::now();
    rt_handle.spawn(async move {
        let peer = WsPeerTarget::new(&url_c, bearer_c.as_deref())
            .with_stage_range(stage.0, stage.1)
            .with_keepalive_ms(keepalive_ms);
        let out = pool_c
            .pipeline_one_way_stream(&peer, tokio_rx, max_in_flight, per_lap_timeout)
            .await;
        if let Err(err) = done_tx.send(out) {
            tracing::trace!(error = %err, "Wavefront stream caller dropped result receiver");
        }
    });

    let mut metas = Vec::with_capacity(expected_count.max(1));
    let mut feed_err: Option<Result<RingStreamError, RemoteLayerRangeError>> = None;
    let mut idx = 0usize;
    let mut req_iter = std::iter::once(first_item).chain(rx);
    for (req, aux) in req_iter.by_ref() {
        if let Err(err) = validate_layer_range_request(&req, served_range, hidden_size) {
            feed_err = Some(Err(RemoteLayerRangeError::Engine(err)));
            break;
        }
        let (meta, bytes, guard) =
            match encode_stream_wavefront_item(ctx, &req, &aux, idx, downstream_hops, return_ep) {
                Ok(item) => item,
                Err(err) => {
                    feed_err = Some(Ok(err));
                    break;
                }
            };
        metas.push(meta);
        if let Some(ref mut saved) = capture_for_fallback {
            saved.push((req, aux));
        }
        if let Err(_closed) = tokio_tx.blocking_send(Ok((bytes, guard))) {
            break;
        }
        idx = idx.saturating_add(1);
    }
    drop(tokio_tx);

    let raw_frames = match done_rx.recv() {
        Ok(Ok(frames)) => frames,
        Ok(Err(stream_err)) => {
            if let Some(ref mut saved) = capture_for_fallback {
                saved.extend(req_iter);
            }
            return Err(Ok(stream_err));
        }
        Err(recv_err) => {
            return Err(Ok(RingStreamError::Transport {
                url: ctx.ws_url.to_owned(),
                reason: format!("binary ring WS stream task terminated unexpectedly: {recv_err}"),
            }));
        }
    };
    if let Some(err) = feed_err {
        return Err(err);
    }
    decode_stream_wavefront_frames(ctx, metas, raw_frames, downstream_hops, started.elapsed())
}

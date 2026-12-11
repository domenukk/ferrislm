//! Head-side persistent binary WebSocket client transport, direct-return resolution, and
//! concurrent one-way wavefront streaming for [`super::StrataPipelineBackend`].

#![forbid(unsafe_code)]

use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, Ordering},
};

use flm_config::placement::RingTransportMode;
use flm_engine::device::RingHopSpec;
use flm_model::strata::forward::StrataShardBatchPacket;
use flm_runtime::ring_stream::{
    BinaryRingTelemetry, BinaryRingTelemetrySnapshot, DirectReturnEndpoint,
    LocalDirectReturnListener,
};
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use flm_runtime::ring_stream::{
    DirectReturnTarget, DirectReturnTicketGuard, RingStreamError, STRATA_SHARD_STREAM_PATH,
    StrataBinaryForwardFrame, StrataBinaryResultFrame, WsPeerTarget, block_on_ring_ws,
    generate_capability_u128, global_binary_ring_pool, http_to_ws_endpoint, spawn_on_ring_ws,
};

use super::transport::{StrataRemotePeer, StrataRemoteShardError, post_strata_shard_blocking};
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
use super::{encode_strata_batch_packet, transport::compute_strata_ring_timeout};

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
const MIN_WAVEFRONT_IN_FLIGHT: usize = 2;
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
const MAX_WAVEFRONT_IN_FLIGHT: usize = 16;
#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
const WAVEFRONT_HOP_HEADROOM: usize = 2;

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Copy)]
struct StrataSentPacketMeta {
    request_id: u128,
    batch_tokens: usize,
    hc_dim: usize,
    ple_dim: usize,
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
impl StrataSentPacketMeta {
    const fn from_packet(request_id: u128, pkt: &StrataShardBatchPacket) -> Self {
        Self {
            request_id,
            batch_tokens: pkt.batch_tokens,
            hc_dim: pkt.hc_dim,
            ple_dim: pkt.ple_dim,
        }
    }
}

/// Head-side binary WebSocket state and telemetry owned by [`super::StrataPipelineBackend`].
#[derive(Debug)]
pub(super) struct StrataRingClientState {
    mode: RingTransportMode,
    explicit_return: Option<DirectReturnEndpoint>,
    attached_return: Mutex<Option<DirectReturnEndpoint>>,
    auto_return: OnceLock<Result<LocalDirectReturnListener, String>>,
    downgraded_to_chain: AtomicBool,
    downgraded_to_http: AtomicBool,
    telemetry: Arc<BinaryRingTelemetry>,
}

impl StrataRingClientState {
    pub(super) fn new(
        mode: RingTransportMode,
        explicit_return: Option<DirectReturnEndpoint>,
    ) -> Self {
        Self {
            mode,
            explicit_return,
            attached_return: Mutex::new(None),
            auto_return: OnceLock::new(),
            downgraded_to_chain: AtomicBool::new(false),
            downgraded_to_http: AtomicBool::new(false),
            telemetry: Arc::new(BinaryRingTelemetry::new()),
        }
    }

    pub(super) fn set_mode(&mut self, mode: RingTransportMode) {
        self.mode = mode;
        self.downgraded_to_chain.store(false, Ordering::Release);
        self.downgraded_to_http.store(false, Ordering::Release);
    }

    pub(super) fn set_direct_return(&mut self, endpoint: DirectReturnEndpoint) {
        self.explicit_return = Some(endpoint);
        self.downgraded_to_chain.store(false, Ordering::Release);
    }

    /// Stores (or refreshes) the server's bound `AppState::direct_return_endpoint` and clears any
    /// prior `Auto` downgrade to `BinaryChain`.
    pub(super) fn attach_direct_return(&self, endpoint: DirectReturnEndpoint) {
        match self.attached_return.lock() {
            Ok(mut guard) => *guard = Some(endpoint),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "Strata attached_return mutex poisoned; recovering");
                *poisoned.into_inner() = Some(endpoint);
            }
        }
        self.downgraded_to_chain.store(false, Ordering::Release);
    }

    pub(super) const fn mode(&self) -> RingTransportMode {
        self.mode
    }

    pub(super) fn snapshot(&self) -> BinaryRingTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    pub(super) fn has_configured_return(&self) -> bool {
        if self.explicit_return.is_some() {
            return true;
        }
        match self.attached_return.lock() {
            Ok(guard) => guard.is_some(),
            Err(poisoned) => poisoned.into_inner().is_some(),
        }
    }

    #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
    pub(super) fn can_pipeline_direct(&self, has_downstream_hops: bool) -> bool {
        match self.mode {
            RingTransportMode::BinaryDirect => true,
            RingTransportMode::Auto => {
                !self.downgraded_to_http.load(Ordering::Acquire)
                    && !self.downgraded_to_chain.load(Ordering::Acquire)
                    && (has_downstream_hops || self.has_configured_return())
            }
            RingTransportMode::BinaryChain | RingTransportMode::Http => false,
        }
    }

    #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
    fn resolve_return(&self, first_ws_url: &str) -> Result<DirectReturnEndpoint, RingStreamError> {
        if let Some(ref ep) = self.explicit_return {
            return Ok(ep.clone());
        }
        let attached = match self.attached_return.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "Strata attached_return mutex poisoned on read");
                poisoned.into_inner().clone()
            }
        };
        if let Some(ep) = attached {
            return Ok(ep);
        }
        let init = self.auto_return.get_or_init(|| {
            LocalDirectReturnListener::bind_for_first_hop(first_ws_url)
                .map_err(|err| err.to_string())
        });
        match init {
            Ok(listener) => Ok(listener.endpoint().clone()),
            Err(msg) => Err(RingStreamError::PeerError {
                status_code: 503,
                message: format!("direct_return listener unavailable: {msg}"),
            }),
        }
    }

    pub(super) fn forward_shard(
        &self,
        peer: &StrataRemotePeer,
        packet: &StrataShardBatchPacket,
        session_id: Option<&str>,
        downstream_hops: &[RingHopSpec],
    ) -> Result<StrataShardBatchPacket, StrataRemoteShardError> {
        #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
        {
            let try_ws = match self.mode {
                RingTransportMode::Http => false,
                RingTransportMode::BinaryDirect | RingTransportMode::BinaryChain => true,
                RingTransportMode::Auto => !self.downgraded_to_http.load(Ordering::Acquire),
            };
            if try_ws {
                let ws_url = http_to_ws_endpoint(&peer.base_url, STRATA_SHARD_STREAM_PATH)
                    .map_err(|err| StrataRemoteShardError::Config {
                        url: peer.base_url.clone(),
                        reason: err.to_string(),
                    })?;
                let tls_fp = parse_peer_tls_fp(peer)?;
                let want_end = downstream_hops
                    .last()
                    .map_or(peer.range.end, |last| last.end_layer);
                let allow_fb = self.mode.allows_fallback();
                let try_direct = match self.mode {
                    RingTransportMode::BinaryDirect => true,
                    RingTransportMode::Auto => {
                        (!downstream_hops.is_empty() || self.has_configured_return())
                            && !self.downgraded_to_chain.load(Ordering::Acquire)
                    }
                    RingTransportMode::BinaryChain | RingTransportMode::Http => false,
                };
                if try_direct {
                    let req_ctx = StrataWsDispatch {
                        ws_url: &ws_url,
                        peer,
                        tls_fp,
                        packet,
                        session_id,
                        downstream_hops,
                        telemetry: &self.telemetry,
                    };
                    match self
                        .resolve_return(&ws_url)
                        .and_then(|ret_ep| send_strata_ws_one(&req_ctx, Some(&ret_ep)))
                    {
                        Ok((req_id, raw)) => {
                            let meta = StrataSentPacketMeta::from_packet(req_id, packet);
                            return decode_strata_ws_result(
                                &ws_url,
                                &raw,
                                meta,
                                peer.range.start,
                                want_end,
                            );
                        }
                        Err(err) if allow_fb && err.allows_auto_direct_to_chain_fallback() => {
                            self.downgraded_to_chain.store(true, Ordering::Release);
                        }
                        Err(err) if allow_fb && err.allows_auto_ws_to_http_fallback() => {
                            self.downgraded_to_http.store(true, Ordering::Release);
                            self.telemetry.record_http_fallback();
                            return post_strata_shard_blocking(
                                peer,
                                packet,
                                session_id,
                                downstream_hops,
                            );
                        }
                        Err(err) => return Err(map_strata_ws_err(&ws_url, err)),
                    }
                }

                let chain_ctx = StrataWsDispatch {
                    ws_url: &ws_url,
                    peer,
                    tls_fp,
                    packet,
                    session_id,
                    downstream_hops,
                    telemetry: &self.telemetry,
                };
                match send_strata_ws_one(&chain_ctx, None) {
                    Ok((req_id, raw)) => {
                        let meta = StrataSentPacketMeta::from_packet(req_id, packet);
                        return decode_strata_ws_result(
                            &ws_url,
                            &raw,
                            meta,
                            peer.range.start,
                            want_end,
                        );
                    }
                    Err(err) if allow_fb && err.allows_auto_ws_to_http_fallback() => {
                        self.downgraded_to_http.store(true, Ordering::Release);
                    }
                    Err(err) => return Err(map_strata_ws_err(&ws_url, err)),
                }
            }
        }
        #[cfg(not(all(feature = "client", not(target_arch = "wasm32"))))]
        if self.has_configured_return()
            || self.auto_return.get().is_some()
            || self.downgraded_to_chain.load(Ordering::Relaxed)
            || self.downgraded_to_http.load(Ordering::Relaxed)
        {
            tracing::trace!("Strata binary WS state inactive without client feature");
        }

        self.telemetry.record_http_fallback();
        post_strata_shard_blocking(peer, packet, session_id, downstream_hops)
    }

    /// Streams ordered prefill micro-batches concurrently around a one-way binary `Strata` ring
    /// using [`flm_runtime::ring_stream::BinaryRingWsPool::pipeline_one_way_stream`], overlapping
    /// head-stage compute (`produce_next`) with downstream phone stages.
    ///
    /// Returns `Ok(None)` when direct pipelining is disabled or downgraded under `Auto`.
    #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
    pub(super) fn try_pipeline_direct_stream<F>(
        &self,
        peer: &StrataRemotePeer,
        first_packet: StrataShardBatchPacket,
        total_chunks: usize,
        session_id: Option<&str>,
        downstream_hops: &[RingHopSpec],
        mut produce_next: F,
    ) -> flm_common::Result<Option<Vec<StrataShardBatchPacket>>>
    where
        F: FnMut(usize) -> flm_common::Result<StrataShardBatchPacket>,
    {
        if !self.can_pipeline_direct(!downstream_hops.is_empty()) || total_chunks <= 1 {
            return Ok(None);
        }
        let ws_url =
            http_to_ws_endpoint(&peer.base_url, STRATA_SHARD_STREAM_PATH).map_err(|err| {
                StrataRemoteShardError::Config {
                    url: peer.base_url.clone(),
                    reason: err.to_string(),
                }
                .into_core_error()
            })?;
        let tls_fp = parse_peer_tls_fp(peer).map_err(StrataRemoteShardError::into_core_error)?;
        let allow_fb = self.mode.allows_fallback();
        let ret_ep = match self.resolve_return(&ws_url) {
            Ok(ep) => ep,
            Err(err) if allow_fb => {
                tracing::warn!(%ws_url, error = %err, "strata ring return unavailable; falling back to chain");
                self.downgraded_to_chain.store(true, Ordering::Release);
                return Ok(None);
            }
            Err(err) => return Err(map_strata_ws_err(&ws_url, err).into_core_error()),
        };

        let max_in_flight = downstream_hops
            .len()
            .saturating_add(WAVEFRONT_HOP_HEADROOM)
            .clamp(MIN_WAVEFRONT_IN_FLIGHT, MAX_WAVEFRONT_IN_FLIGHT);
        let timeout =
            compute_strata_ring_timeout(downstream_hops.len().saturating_add(total_chunks));
        let (tokio_tx, tokio_rx) = tokio::sync::mpsc::channel(max_in_flight);
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let url_c = ws_url.clone();
        let bearer_c = peer.bearer_token.clone();
        let stage_range = (peer.range.start, peer.range.end);
        spawn_on_ring_ws(async move {
            let ws_peer = WsPeerTarget::new(&url_c, bearer_c.as_deref())
                .with_tls_cert_sha256(tls_fp)
                .with_stage_range(stage_range.0, stage_range.1);
            let out = global_binary_ring_pool()
                .pipeline_one_way_stream(&ws_peer, tokio_rx, max_in_flight, timeout)
                .await;
            if let Err(err) = done_tx.send(out) {
                tracing::trace!(error = %err, "Strata wavefront stream caller dropped receiver");
            }
        })
        .map_err(|err| map_strata_ws_err(&ws_url, err).into_core_error())?;

        let mut metas = Vec::with_capacity(total_chunks);
        let mut feed_err: Option<flm_common::Error> = None;
        let mut next_pkt_opt = Some(first_packet);
        for chunk_idx in 0..total_chunks {
            let pkt = match next_pkt_opt.take() {
                Some(p) => p,
                None => match produce_next(chunk_idx) {
                    Ok(p) => p,
                    Err(err) => {
                        feed_err = Some(err);
                        break;
                    }
                },
            };
            let req_id = match generate_capability_u128() {
                Ok(id) => id,
                Err(err) => {
                    feed_err = Some(map_strata_ws_err(&ws_url, err).into_core_error());
                    break;
                }
            };
            let (target, guard) = match ret_ep.issue_target(req_id) {
                Ok(pair) => pair,
                Err(err) => {
                    feed_err = Some(map_strata_ws_err(&ws_url, err).into_core_error());
                    break;
                }
            };
            let frame_bytes = match encode_strata_forward_frame(
                req_id,
                peer,
                &pkt,
                session_id,
                downstream_hops,
                Some(target),
            ) {
                Ok(b) => b,
                Err(err) => {
                    feed_err = Some(map_strata_ws_err(&ws_url, err).into_core_error());
                    break;
                }
            };
            metas.push(StrataSentPacketMeta::from_packet(req_id, &pkt));
            if !send_wavefront_item(&tokio_tx, (frame_bytes, guard)) {
                break;
            }
        }
        drop(tokio_tx);

        let raw_res = done_rx.recv().map_err(|err| {
            map_strata_ws_err(
                &ws_url,
                RingStreamError::Transport {
                    url: ws_url.clone(),
                    reason: format!("strata wavefront stream task terminated: {err}"),
                },
            )
            .into_core_error()
        })?;
        if let Some(err) = feed_err {
            return Err(err);
        }
        let raw_frames = match raw_res {
            Ok(frames) => frames,
            Err(err) if allow_fb && err.allows_auto_direct_to_chain_fallback() => {
                self.downgraded_to_chain.store(true, Ordering::Release);
                return Ok(None);
            }
            Err(err) if allow_fb && err.allows_auto_ws_to_http_fallback() => {
                self.downgraded_to_http.store(true, Ordering::Release);
                return Ok(None);
            }
            Err(err) => return Err(map_strata_ws_err(&ws_url, err).into_core_error()),
        };

        if raw_frames.len() != metas.len() {
            return Err(StrataRemoteShardError::Protocol {
                url: ws_url,
                reason: format!(
                    "Strata wavefront returned {} frames for {} sent chunks",
                    raw_frames.len(),
                    metas.len()
                ),
            }
            .into_core_error());
        }
        self.telemetry.add_ws_forward_frames(metas.len() as u64);
        let want_end = downstream_hops
            .last()
            .map_or(peer.range.end, |last| last.end_layer);
        let mut decoded = Vec::with_capacity(metas.len());
        for (meta, raw) in metas.into_iter().zip(raw_frames) {
            let out = decode_strata_ws_result(&ws_url, &raw, meta, peer.range.start, want_end)
                .map_err(StrataRemoteShardError::into_core_error)?;
            self.telemetry.record_direct_return();
            decoded.push(out);
        }
        Ok(Some(decoded))
    }
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn send_wavefront_item(
    tx: &tokio::sync::mpsc::Sender<Result<(Vec<u8>, DirectReturnTicketGuard), RingStreamError>>,
    item: (Vec<u8>, DirectReturnTicketGuard),
) -> bool {
    match tx.try_send(Ok(item)) {
        Ok(()) => true,
        Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => false,
        Err(tokio::sync::mpsc::error::TrySendError::Full(full_item)) => {
            let tx_c = tx.clone();
            match block_on_ring_ws(async move {
                match tx_c.send(full_item).await {
                    Ok(()) => Ok(true),
                    Err(closed_err) => {
                        tracing::debug!(error = %closed_err, "Wavefront receiver closed during backpressure send");
                        Ok(false)
                    }
                }
            }) {
                Ok(sent) => sent,
                Err(err) => {
                    tracing::debug!(error = %err, "Wavefront backpressure send failed");
                    false
                }
            }
        }
    }
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn parse_peer_tls_fp(peer: &StrataRemotePeer) -> Result<Option<[u8; 32]>, StrataRemoteShardError> {
    peer.tls_cert_fp
        .as_deref()
        .map(crate::cluster_tls::parse_sha256_cert_fingerprint)
        .transpose()
        .map_err(|reason| StrataRemoteShardError::Config {
            url: peer.base_url.clone(),
            reason,
        })
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn encode_strata_forward_frame(
    request_id: u128,
    peer: &StrataRemotePeer,
    packet: &StrataShardBatchPacket,
    session_id: Option<&str>,
    downstream_hops: &[RingHopSpec],
    direct_return: Option<DirectReturnTarget>,
) -> Result<Vec<u8>, RingStreamError> {
    let payload = encode_strata_batch_packet(packet, peer.dtype)
        .map_err(|e| RingStreamError::Codec(e.to_string()))?;
    let start_u32 = u32::try_from(peer.range.start)
        .map_err(|_e| RingStreamError::Codec("start_layer overflows u32".to_owned()))?;
    let end_u32 = u32::try_from(peer.range.end)
        .map_err(|_e| RingStreamError::Codec("end_layer overflows u32".to_owned()))?;
    StrataBinaryForwardFrame {
        request_id,
        ring_depth: 0,
        dtype: peer.dtype,
        origin_start_layer: start_u32,
        start_layer: start_u32,
        end_layer: end_u32,
        session_id: session_id.map(str::to_owned),
        downstream_hops: downstream_hops.to_vec(),
        direct_return,
        payload,
    }
    .encode()
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
struct StrataWsDispatch<'a> {
    ws_url: &'a str,
    peer: &'a StrataRemotePeer,
    tls_fp: Option<[u8; 32]>,
    packet: &'a StrataShardBatchPacket,
    session_id: Option<&'a str>,
    downstream_hops: &'a [RingHopSpec],
    telemetry: &'a BinaryRingTelemetry,
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn send_strata_ws_one(
    ctx: &StrataWsDispatch<'_>,
    direct_return: Option<&DirectReturnEndpoint>,
) -> Result<(u128, Vec<u8>), RingStreamError> {
    let req_id = generate_capability_u128()?;
    let timeout = compute_strata_ring_timeout(ctx.downstream_hops.len());
    let url_c = ctx.ws_url.to_owned();
    let bearer_c = ctx.peer.bearer_token.clone();
    let tls_fp = ctx.tls_fp;
    let stage_range = (ctx.peer.range.start, ctx.peer.range.end);
    if let Some(ret_ep) = direct_return {
        let (target, guard) = ret_ep.issue_target(req_id)?;
        let bytes = encode_strata_forward_frame(
            req_id,
            ctx.peer,
            ctx.packet,
            ctx.session_id,
            ctx.downstream_hops,
            Some(target),
        )?;
        let raw = block_on_ring_ws(async move {
            let ws_peer = WsPeerTarget::new(&url_c, bearer_c.as_deref())
                .with_tls_cert_sha256(tls_fp)
                .with_stage_range(stage_range.0, stage_range.1);
            global_binary_ring_pool()
                .send_one_way_await_return(&ws_peer, bytes, guard, timeout)
                .await
        })?;
        ctx.telemetry.add_ws_forward_frames(1);
        ctx.telemetry.record_direct_return();
        Ok((req_id, raw))
    } else {
        let bytes = encode_strata_forward_frame(
            req_id,
            ctx.peer,
            ctx.packet,
            ctx.session_id,
            ctx.downstream_hops,
            None,
        )?;
        let raw = block_on_ring_ws(async move {
            let ws_peer = WsPeerTarget::new(&url_c, bearer_c.as_deref())
                .with_tls_cert_sha256(tls_fp)
                .with_stage_range(stage_range.0, stage_range.1);
            global_binary_ring_pool()
                .request_multiplexed(&ws_peer, req_id, bytes, timeout)
                .await
        })?;
        ctx.telemetry.add_ws_forward_frames(1);
        ctx.telemetry.record_ws_chained_result();
        Ok((req_id, raw))
    }
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn decode_strata_ws_result(
    ws_url: &str,
    raw: &[u8],
    sent: StrataSentPacketMeta,
    want_start: usize,
    want_end: usize,
) -> Result<StrataShardBatchPacket, StrataRemoteShardError> {
    let frame =
        StrataBinaryResultFrame::decode(raw).map_err(|err| StrataRemoteShardError::Protocol {
            url: ws_url.to_owned(),
            reason: err.to_string(),
        })?;
    if frame.request_id != sent.request_id {
        return Err(StrataRemoteShardError::Protocol {
            url: ws_url.to_owned(),
            reason: "mismatched Strata result request_id".to_owned(),
        });
    }
    let got_start =
        usize::try_from(frame.start_layer).map_err(|err| StrataRemoteShardError::Protocol {
            url: ws_url.to_owned(),
            reason: err.to_string(),
        })?;
    let got_end =
        usize::try_from(frame.end_layer).map_err(|err| StrataRemoteShardError::Protocol {
            url: ws_url.to_owned(),
            reason: err.to_string(),
        })?;
    if got_start != want_start || got_end != want_end {
        return Err(StrataRemoteShardError::Protocol {
            url: ws_url.to_owned(),
            reason: format!(
                "executed [{got_start}..{got_end}) instead of [{want_start}..{want_end})"
            ),
        });
    }
    let decoded = StrataShardBatchPacket::decode_wire(&frame.payload).map_err(|err| {
        StrataRemoteShardError::Protocol {
            url: ws_url.to_owned(),
            reason: err.to_string(),
        }
    })?;
    if decoded.batch_tokens != sent.batch_tokens
        || decoded.hc_dim != sent.hc_dim
        || (decoded.ple_dim != 0 && decoded.ple_dim != sent.ple_dim)
    {
        return Err(StrataRemoteShardError::Protocol {
            url: ws_url.to_owned(),
            reason: format!(
                "Strata WS shape mismatch: got ({}, {}, {}), want ({}, {}, {})",
                decoded.batch_tokens,
                decoded.hc_dim,
                decoded.ple_dim,
                sent.batch_tokens,
                sent.hc_dim,
                sent.ple_dim
            ),
        });
    }
    Ok(decoded)
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
fn map_strata_ws_err(ws_url: &str, err: RingStreamError) -> StrataRemoteShardError {
    match err {
        RingStreamError::InvalidUrl { url, reason } => {
            StrataRemoteShardError::Config { url, reason }
        }
        RingStreamError::UpgradeRejected {
            url,
            status,
            reason,
        } => StrataRemoteShardError::PeerStatus {
            url,
            status,
            body: reason,
        },
        RingStreamError::PeerError {
            status_code,
            message,
        } => StrataRemoteShardError::PeerStatus {
            url: ws_url.to_owned(),
            status: status_code,
            body: message,
        },
        RingStreamError::Timeout { url, elapsed_ms } => StrataRemoteShardError::Transport {
            url,
            reason: format!("Strata binary WS timed out after {elapsed_ms} ms"),
        },
        RingStreamError::Transport { url, reason } => {
            StrataRemoteShardError::Transport { url, reason }
        }
        RingStreamError::AuthFailed(body) => StrataRemoteShardError::PeerStatus {
            url: ws_url.to_owned(),
            status: 401,
            body,
        },
        RingStreamError::TicketMismatch { .. } => StrataRemoteShardError::PeerStatus {
            url: ws_url.to_owned(),
            status: 403,
            body: err.to_string(),
        },
        RingStreamError::CapacityExceeded { .. } => StrataRemoteShardError::PeerStatus {
            url: ws_url.to_owned(),
            status: 429,
            body: err.to_string(),
        },
        RingStreamError::Codec(reason) => StrataRemoteShardError::Protocol {
            url: ws_url.to_owned(),
            reason,
        },
    }
}

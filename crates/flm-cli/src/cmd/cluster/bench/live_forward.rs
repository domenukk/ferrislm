//! Live end-to-end HTTP ring and persistent binary WebSocket (`binary_direct` / `binary_chain`)
//! benchmark driver for `flm cluster bench --live-forward`.

#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use flm_common::{Error, Result};
use flm_config::placement::{
    LayerRangeSpec, PipelineTopology, RingTransportMode, WireActivationDType,
};
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
    HEADER_END_LAYER, HEADER_FLM_RING_HOPS, HEADER_FLM_SESSION, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS,
    HEADER_START_LAYER, LAYER_RANGE_FORWARD_PATH, RingHopSpec,
};
use flm_model::strata::forward::StrataShardBatchPacket;
use flm_runtime::{
    layer_range_placement::resolve_wire_activation_dtype,
    ring_stream::{
        BinaryRingWsPool, DirectReturnEndpoint, LAYER_RANGE_STREAM_PATH,
        LayerRangeBinaryForwardFrame, LayerRangeBinaryResultFrame, LocalDirectReturnListener,
        RingStreamError, STRATA_SHARD_STREAM_PATH, StrataBinaryForwardFrame,
        StrataBinaryResultFrame, WsPeerTarget, generate_capability_u128, http_to_ws_endpoint,
    },
};
use flm_serve::{
    api::strata_shard::{encode_strata_batch_packet, resolve_strata_wire_dtype},
    names::PATH_V1_FLM_STRATA_SHARD_FORWARD,
};
use reqwest::header::CONTENT_TYPE;

use super::{
    BENCH_CONNECT_TIMEOUT, ClusterBenchCliArgs, EXPECTED_ACCEPTED_TOKENS_K4, LiveRingForwardReport,
    MS_PER_SECOND, ProbedWorkerMeta, SPECULATIVE_BATCH_TOKENS_K4, TOPOLOGY_RING, TOPOLOGY_STAR,
    compute_latency_stats, usize_to_f64,
};

const BENCH_LIVE_BASE_TIMEOUT_SECS: u64 = 30;
const BENCH_LIVE_PER_HOP_SECS: u64 = 10;
const BENCH_LIVE_MAX_TIMEOUT_SECS: u64 = 300;
const DEFAULT_STRATA_HC_STREAMS: usize = 4;
const BENCH_SIGNAL_TABLE: [f32; 8] = [
    -0.25, -0.1875, -0.125, -0.0625, 0.03125, 0.09375, 0.15625, 0.21875,
];

fn synthetic_activation_vec(elem_count: usize) -> Vec<f32> {
    (0..elem_count)
        .map(|idx| {
            BENCH_SIGNAL_TABLE
                .get(idx.rem_euclid(BENCH_SIGNAL_TABLE.len()))
                .copied()
                .unwrap_or(0.03125)
        })
        .collect()
}

fn live_timeout(downstream_len: usize) -> Duration {
    let stages_u64 = downstream_len.saturating_add(1) as u64;
    let secs = BENCH_LIVE_BASE_TIMEOUT_SECS
        .saturating_add(BENCH_LIVE_PER_HOP_SECS.saturating_mul(stages_u64))
        .min(BENCH_LIVE_MAX_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

fn build_downstream_hops(stages: &[ProbedWorkerMeta], dtype: ActivationDType) -> Vec<RingHopSpec> {
    stages
        .iter()
        .skip(1)
        .filter_map(|stage| {
            let range = stage.range?;
            Some(RingHopSpec {
                endpoint: stage.entry.url.trim().trim_end_matches('/').to_owned(),
                start_layer: range.start,
                end_layer: range.end,
                dtype,
                bearer_token: stage.bearer_token.clone(),
            })
        })
        .collect()
}

struct LiveHopPost<'a> {
    shared_client: &'a reqwest::Client,
    stage: &'a ProbedWorkerMeta,
    path: &'static str,
    range: LayerRangeSpec,
    dtype: ActivationDType,
    std_shape: Option<(usize, usize)>,
    body: Vec<u8>,
    session_id: &'a str,
    downstream_hops: &'a [RingHopSpec],
}

async fn post_live_hop(spec: LiveHopPost<'_>) -> Result<(u16, Vec<u8>)> {
    let pinned = match spec.stage.tls_cert_fp.as_deref() {
        Some(fp) => Some(
            flm_serve::cluster_tls::build_pinned_peer_http_client(fp, BENCH_CONNECT_TIMEOUT, None)
                .map_err(Error::Config)?,
        ),
        None => None,
    };
    let cli = pinned.as_ref().unwrap_or(spec.shared_client);
    let url = format!(
        "{}{}",
        spec.stage.entry.url.trim().trim_end_matches('/'),
        spec.path
    );
    let mut req = cli
        .post(&url)
        .timeout(live_timeout(spec.downstream_hops.len()))
        .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_ACTIVATION_DTYPE, spec.dtype.as_str())
        .header(HEADER_START_LAYER, spec.range.start.to_string())
        .header(HEADER_END_LAYER, spec.range.end.to_string())
        .header(HEADER_FLM_SESSION, spec.session_id);
    if let Some((batch_tokens, hidden_size)) = spec.std_shape {
        req = req
            .header(HEADER_BATCH_TOKENS, batch_tokens.to_string())
            .header(HEADER_HIDDEN_SIZE, hidden_size.to_string())
            .header(HEADER_SEQ_POS, "0");
    }
    if !spec.downstream_hops.is_empty() {
        let hops_json = serde_json::to_string(spec.downstream_hops)
            .map_err(|err| Error::Config(format!("failed serializing ring hops: {err}")))?;
        req = req.header(HEADER_FLM_RING_HOPS, hops_json);
    }
    if let Some(ref tok) = spec.stage.bearer_token {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .body(spec.body)
        .send()
        .await
        .map_err(|err| Error::Compute(format!("live forward to '{url}' failed: {err}")))?;
    let status = resp.status().as_u16();
    let bytes = resp
        .bytes()
        .await
        .map_err(|err| Error::Compute(format!("live forward body '{url}' failed: {err}")))?;
    Ok((status, bytes.to_vec()))
}

struct LiveHttpCtx<'a> {
    client: &'a reqwest::Client,
    stages: &'a [ProbedWorkerMeta],
    dtype: ActivationDType,
    hidden_size: usize,
    batch_tokens: usize,
    session_id: &'a str,
    ring_enabled: bool,
}

async fn execute_http_pass(ctx: &LiveHttpCtx<'_>) -> Result<bool> {
    let first = ctx
        .stages
        .first()
        .ok_or_else(|| Error::Config("no active pipeline stages".to_owned()))?;
    let first_range = first
        .range
        .ok_or_else(|| Error::Config("missing first stage layer range".to_owned()))?;

    if first.is_strata {
        let ple_dim = ctx.hidden_size.div_euclid(DEFAULT_STRATA_HC_STREAMS);
        let mut pkt = StrataShardBatchPacket {
            start_pos: 0,
            batch_tokens: ctx.batch_tokens,
            hc_dim: ctx.hidden_size,
            ple_dim,
            residual_hc: synthetic_activation_vec(ctx.batch_tokens.saturating_mul(ctx.hidden_size)),
            ple_emb: synthetic_activation_vec(ctx.batch_tokens.saturating_mul(ple_dim)),
        };
        if ctx.ring_enabled && ctx.stages.len() > 1 {
            let hops = build_downstream_hops(ctx.stages, ctx.dtype);
            let (status, bytes) = post_live_hop(LiveHopPost {
                shared_client: ctx.client,
                stage: first,
                path: PATH_V1_FLM_STRATA_SHARD_FORWARD,
                range: first_range,
                dtype: ctx.dtype,
                std_shape: None,
                body: encode_strata_batch_packet(&pkt, ctx.dtype)?,
                session_id: ctx.session_id,
                downstream_hops: &hops,
            })
            .await?;
            if (200..300).contains(&status) {
                let decoded = StrataShardBatchPacket::decode_wire(&bytes)?;
                if decoded.batch_tokens != ctx.batch_tokens {
                    return Err(Error::InvalidShape(
                        "strata live bench batch mismatch".to_owned(),
                    ));
                }
                return Ok(true);
            }
            if status != 403 {
                return Err(Error::Compute(format!(
                    "Strata ring forward returned HTTP {status}: {}",
                    String::from_utf8_lossy(&bytes)
                )));
            }
        }
        for stage in ctx.stages {
            let Some(range) = stage.range else { continue };
            let (status, bytes) = post_live_hop(LiveHopPost {
                shared_client: ctx.client,
                stage,
                path: PATH_V1_FLM_STRATA_SHARD_FORWARD,
                range,
                dtype: ctx.dtype,
                std_shape: None,
                body: encode_strata_batch_packet(&pkt, ctx.dtype)?,
                session_id: ctx.session_id,
                downstream_hops: &[],
            })
            .await?;
            if !(200..300).contains(&status) {
                return Err(Error::Compute(format!(
                    "Strata forward to '{}' HTTP {status}: {}",
                    stage.entry.name,
                    String::from_utf8_lossy(&bytes)
                )));
            }
            pkt = StrataShardBatchPacket::decode_wire(&bytes)?;
        }
        return Ok(false);
    }

    let elems = ctx.batch_tokens.saturating_mul(ctx.hidden_size);
    let mut wire_buf = Vec::with_capacity(ctx.dtype.wire_byte_len(elems));
    ctx.dtype
        .encode(&synthetic_activation_vec(elems), &mut wire_buf);
    let std_shape = Some((ctx.batch_tokens, ctx.hidden_size));

    if ctx.ring_enabled && ctx.stages.len() > 1 {
        let hops = build_downstream_hops(ctx.stages, ctx.dtype);
        let (status, bytes) = post_live_hop(LiveHopPost {
            shared_client: ctx.client,
            stage: first,
            path: LAYER_RANGE_FORWARD_PATH,
            range: first_range,
            dtype: ctx.dtype,
            std_shape,
            body: wire_buf.clone(),
            session_id: ctx.session_id,
            downstream_hops: &hops,
        })
        .await?;
        if (200..300).contains(&status) {
            if bytes.len() != ctx.dtype.wire_byte_len(elems) {
                return Err(Error::InvalidShape(
                    "live ring reply size mismatch".to_owned(),
                ));
            }
            return Ok(true);
        }
        if status != 403 {
            return Err(Error::Compute(format!(
                "live ring forward returned HTTP {status}: {}",
                String::from_utf8_lossy(&bytes)
            )));
        }
    }
    let mut cur = wire_buf;
    for stage in ctx.stages {
        let Some(range) = stage.range else { continue };
        let (status, bytes) = post_live_hop(LiveHopPost {
            shared_client: ctx.client,
            stage,
            path: LAYER_RANGE_FORWARD_PATH,
            range,
            dtype: ctx.dtype,
            std_shape,
            body: cur,
            session_id: ctx.session_id,
            downstream_hops: &[],
        })
        .await?;
        if !(200..300).contains(&status) {
            return Err(Error::Compute(format!(
                "live forward to '{}' HTTP {status}: {}",
                stage.entry.name,
                String::from_utf8_lossy(&bytes)
            )));
        }
        cur = bytes;
    }
    Ok(false)
}

async fn execute_binary_ws_pass(
    pool: &BinaryRingWsPool,
    stages: &[ProbedWorkerMeta],
    dtype: ActivationDType,
    hidden_size: usize,
    batch_tokens: usize,
    session_id: &str,
    direct_return: Option<&DirectReturnEndpoint>,
) -> std::result::Result<(), RingStreamError> {
    let first = stages.first().ok_or_else(|| {
        RingStreamError::Codec("no active stages for binary WS live forward".to_owned())
    })?;
    let first_range = first
        .range
        .ok_or_else(|| RingStreamError::Codec("missing first stage range".to_owned()))?;
    let tls_fp = first
        .tls_cert_fp
        .as_deref()
        .map(flm_serve::cluster_tls::parse_sha256_cert_fingerprint)
        .transpose()
        .map_err(|reason| RingStreamError::InvalidUrl {
            url: first.entry.url.clone(),
            reason,
        })?;
    let hops = build_downstream_hops(stages, dtype);
    let req_id = generate_capability_u128()?;
    let start_u32 = u32::try_from(first_range.start)
        .map_err(|_e| RingStreamError::Codec("start_layer overflow".to_owned()))?;
    let end_u32 = u32::try_from(first_range.end)
        .map_err(|_e| RingStreamError::Codec("end_layer overflow".to_owned()))?;
    let timeout = live_timeout(hops.len());

    let (target, guard_opt) = match direct_return {
        Some(ep) => {
            let (tgt, g) = ep.issue_target(req_id)?;
            (Some(tgt), Some(g))
        }
        None => (None, None),
    };

    let (ws_url, frame_bytes) = if first.is_strata {
        let ple_dim = hidden_size.div_euclid(DEFAULT_STRATA_HC_STREAMS);
        let pkt = StrataShardBatchPacket {
            start_pos: 0,
            batch_tokens,
            hc_dim: hidden_size,
            ple_dim,
            residual_hc: synthetic_activation_vec(batch_tokens.saturating_mul(hidden_size)),
            ple_emb: synthetic_activation_vec(batch_tokens.saturating_mul(ple_dim)),
        };
        let payload = encode_strata_batch_packet(&pkt, dtype)
            .map_err(|e| RingStreamError::Codec(e.to_string()))?;
        let url = http_to_ws_endpoint(&first.entry.url, STRATA_SHARD_STREAM_PATH)?;
        let bytes = StrataBinaryForwardFrame {
            request_id: req_id,
            ring_depth: 0,
            dtype,
            origin_start_layer: start_u32,
            start_layer: start_u32,
            end_layer: end_u32,
            session_id: Some(session_id.to_owned()),
            downstream_hops: hops,
            direct_return: target,
            payload,
        }
        .encode()?;
        (url, bytes)
    } else {
        let elems = batch_tokens.saturating_mul(hidden_size);
        let mut payload = Vec::with_capacity(dtype.wire_byte_len(elems));
        dtype.encode(&synthetic_activation_vec(elems), &mut payload);
        let batch_u32 = u32::try_from(batch_tokens)
            .map_err(|_e| RingStreamError::Codec("batch_tokens overflow".to_owned()))?;
        let hid_u32 = u32::try_from(hidden_size)
            .map_err(|_e| RingStreamError::Codec("hidden_size overflow".to_owned()))?;
        let url = http_to_ws_endpoint(&first.entry.url, LAYER_RANGE_STREAM_PATH)?;
        let bytes = LayerRangeBinaryForwardFrame {
            request_id: req_id,
            ring_depth: 0,
            dtype,
            origin_start_layer: start_u32,
            start_layer: start_u32,
            end_layer: end_u32,
            seq_pos: 0,
            batch_tokens: batch_u32,
            hidden_size: hid_u32,
            session_id: Some(session_id.to_owned()),
            tokens: None,
            downstream_hops: hops,
            direct_return: target,
            control: flm_runtime::ring_stream::RingFrameControl::default(),
            stage_telemetry: flm_runtime::ring_stream::RingStageTelemetry::default(),
            payload,
        }
        .encode()?;
        (url, bytes)
    };

    let peer =
        WsPeerTarget::new(&ws_url, first.bearer_token.as_deref()).with_tls_cert_sha256(tls_fp);
    let raw = if let Some(guard) = guard_opt {
        pool.send_one_way_await_return(&peer, frame_bytes, guard, timeout)
            .await?
    } else {
        pool.request_multiplexed(&peer, req_id, frame_bytes, timeout)
            .await?
    };

    if first.is_strata {
        let decoded = StrataBinaryResultFrame::decode(&raw)?;
        if usize::try_from(decoded.batch_tokens) != Ok(batch_tokens) {
            return Err(RingStreamError::Codec(
                "Strata binary WS batch mismatch".to_owned(),
            ));
        }
    } else {
        let decoded = LayerRangeBinaryResultFrame::decode(&raw)?;
        if usize::try_from(decoded.batch_tokens) != Ok(batch_tokens) {
            return Err(RingStreamError::Codec(
                "layer-range binary WS batch mismatch".to_owned(),
            ));
        }
    }
    Ok(())
}

struct MeasuredTimings {
    topology: &'static str,
    transport: RingTransportMode,
    dec_p50: f64,
    dec_p95: f64,
    spec_p50: f64,
    spec_p95: f64,
}

fn measure_http_timings(
    rt: &tokio::runtime::Runtime,
    client: &reqwest::Client,
    stages: &[ProbedWorkerMeta],
    args: &ClusterBenchCliArgs,
    dtype: ActivationDType,
    session_id: &str,
    topology: PipelineTopology,
) -> Result<MeasuredTimings> {
    let mut ring_active = topology.uses_ring_chaining() && stages.len() > 1;
    let total = args.warmup.saturating_add(args.iters);
    let mut dec_samples = Vec::with_capacity(args.iters);
    for round in 0..total {
        let t0 = Instant::now();
        let chained = rt.block_on(execute_http_pass(&LiveHttpCtx {
            client,
            stages,
            dtype,
            hidden_size: args.hidden_size,
            batch_tokens: args.batch_tokens,
            session_id,
            ring_enabled: ring_active,
        }))?;
        let dt = t0.elapsed().as_secs_f64() * MS_PER_SECOND;
        ring_active = chained;
        if round >= args.warmup {
            dec_samples.push(dt);
        }
    }
    let mut spec_samples = Vec::with_capacity(args.iters);
    for round in 0..total {
        let t0 = Instant::now();
        let chained = rt.block_on(execute_http_pass(&LiveHttpCtx {
            client,
            stages,
            dtype,
            hidden_size: args.hidden_size,
            batch_tokens: SPECULATIVE_BATCH_TOKENS_K4,
            session_id,
            ring_enabled: ring_active,
        }))?;
        let dt = t0.elapsed().as_secs_f64() * MS_PER_SECOND;
        tracing::trace!(round, chained, "completed HTTP live speculative pass");
        if round >= args.warmup {
            spec_samples.push(dt);
        }
    }
    let (dec_p50, dec_p95, _, _) = compute_latency_stats(&dec_samples)
        .ok_or_else(|| Error::Compute("missing HTTP live decode samples".to_owned()))?;
    let (spec_p50, spec_p95, _, _) = compute_latency_stats(&spec_samples)
        .ok_or_else(|| Error::Compute("missing HTTP live speculative samples".to_owned()))?;
    Ok(MeasuredTimings {
        topology: if ring_active {
            TOPOLOGY_RING
        } else {
            TOPOLOGY_STAR
        },
        transport: RingTransportMode::Http,
        dec_p50,
        dec_p95,
        spec_p50,
        spec_p95,
    })
}

fn measure_binary_ws_timings(
    rt: &tokio::runtime::Runtime,
    stages: &[ProbedWorkerMeta],
    args: &ClusterBenchCliArgs,
    dtype: ActivationDType,
    session_id: &str,
    want_direct: bool,
    allow_chain_fallback: bool,
) -> std::result::Result<MeasuredTimings, RingStreamError> {
    let first = stages
        .first()
        .ok_or_else(|| RingStreamError::Codec("no stages".to_owned()))?;
    let first_ws = http_to_ws_endpoint(&first.entry.url, LAYER_RANGE_STREAM_PATH)?;
    let listener = if want_direct {
        match LocalDirectReturnListener::bind_for_first_hop(&first_ws) {
            Ok(l) => Some(l),
            Err(err) if allow_chain_fallback => {
                tracing::debug!(error = %err, "bench direct_return listener fallback to chain");
                None
            }
            Err(err) => return Err(err),
        }
    } else {
        None
    };

    let pool = BinaryRingWsPool::new();
    let mut using_direct = listener.is_some();
    let total = args.warmup.saturating_add(args.iters);
    let mut dec_samples = Vec::with_capacity(args.iters);
    for round in 0..total {
        let t0 = Instant::now();
        let ret_ep = if using_direct {
            listener.as_ref().map(LocalDirectReturnListener::endpoint)
        } else {
            None
        };
        let res = rt.block_on(execute_binary_ws_pass(
            &pool,
            stages,
            dtype,
            args.hidden_size,
            args.batch_tokens,
            session_id,
            ret_ep,
        ));
        let dt = match res {
            Ok(()) => t0.elapsed().as_secs_f64() * MS_PER_SECOND,
            Err(err)
                if using_direct
                    && allow_chain_fallback
                    && err.allows_auto_direct_to_chain_fallback() =>
            {
                using_direct = false;
                let t1 = Instant::now();
                rt.block_on(execute_binary_ws_pass(
                    &pool,
                    stages,
                    dtype,
                    args.hidden_size,
                    args.batch_tokens,
                    session_id,
                    None,
                ))?;
                t1.elapsed().as_secs_f64() * MS_PER_SECOND
            }
            Err(err) => return Err(err),
        };
        if round >= args.warmup {
            dec_samples.push(dt);
        }
    }

    let mut spec_samples = Vec::with_capacity(args.iters);
    for round in 0..total {
        let ret_ep = if using_direct {
            listener.as_ref().map(LocalDirectReturnListener::endpoint)
        } else {
            None
        };
        let t0 = Instant::now();
        rt.block_on(execute_binary_ws_pass(
            &pool,
            stages,
            dtype,
            args.hidden_size,
            SPECULATIVE_BATCH_TOKENS_K4,
            session_id,
            ret_ep,
        ))?;
        let dt = t0.elapsed().as_secs_f64() * MS_PER_SECOND;
        if round >= args.warmup {
            spec_samples.push(dt);
        }
    }

    let (dec_p50, dec_p95, _, _) = compute_latency_stats(&dec_samples)
        .ok_or_else(|| RingStreamError::Codec("missing binary WS decode samples".to_owned()))?;
    let (spec_p50, spec_p95, _, _) = compute_latency_stats(&spec_samples).ok_or_else(|| {
        RingStreamError::Codec("missing binary WS speculative samples".to_owned())
    })?;
    Ok(MeasuredTimings {
        topology: TOPOLOGY_RING,
        transport: if using_direct {
            RingTransportMode::BinaryDirect
        } else {
            RingTransportMode::BinaryChain
        },
        dec_p50,
        dec_p95,
        spec_p50,
        spec_p95,
    })
}

fn rate_from_ms(tokens: f64, p50_ms: f64) -> f64 {
    if p50_ms > 0.0 {
        (tokens * MS_PER_SECOND) / p50_ms
    } else {
        0.0
    }
}

pub(super) fn measure_live_ring_forward(
    client: &reqwest::Client,
    stages: &[ProbedWorkerMeta],
    args: &ClusterBenchCliArgs,
    topology: PipelineTopology,
    wire_pref: WireActivationDType,
    transport_mode: RingTransportMode,
) -> Result<LiveRingForwardReport> {
    if stages.is_empty() {
        return Err(Error::Config(
            "`--live-forward` requires >= 1 healthy worker serving `--layers a..b`".to_owned(),
        ));
    }
    let dtype = if stages.first().is_some_and(|s| s.is_strata) {
        resolve_strata_wire_dtype(wire_pref, stages.len())
    } else {
        resolve_wire_activation_dtype(wire_pref, stages.len())
    };
    let session_id = format!("flm-cluster-bench-{}", std::process::id());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| Error::Config(format!("live-forward runtime init failed: {err}")))?;

    let (primary, http_baseline) = match transport_mode {
        RingTransportMode::Http => (
            measure_http_timings(&rt, client, stages, args, dtype, &session_id, topology)?,
            None,
        ),
        RingTransportMode::BinaryDirect => {
            let ws = measure_binary_ws_timings(&rt, stages, args, dtype, &session_id, true, false)
                .map_err(|e| Error::Compute(e.to_string()))?;
            (ws, None)
        }
        RingTransportMode::BinaryChain => {
            let ws = measure_binary_ws_timings(&rt, stages, args, dtype, &session_id, false, false)
                .map_err(|e| Error::Compute(e.to_string()))?;
            (ws, None)
        }
        RingTransportMode::Auto => {
            let http =
                measure_http_timings(&rt, client, stages, args, dtype, &session_id, topology)?;
            if topology.uses_ring_chaining() {
                let ws_sid = format!("{session_id}-ws");
                match measure_binary_ws_timings(&rt, stages, args, dtype, &ws_sid, true, true) {
                    Ok(ws) => (ws, Some(http)),
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            "Binary WS live benchmark unavailable on cluster; reporting HTTP ring"
                        );
                        (http, None)
                    }
                }
            } else {
                (http, None)
            }
        }
    };

    let total_layers = stages
        .iter()
        .filter_map(|s| s.range)
        .fold(0usize, |acc, r| acc.saturating_add(r.len()));
    let batch_f64 = usize_to_f64(args.batch_tokens);
    let (http_p50, http_p95, http_tps, speedup) = match http_baseline {
        Some(h) => {
            let ratio = if primary.dec_p50 > 0.0 {
                Some(h.dec_p50 / primary.dec_p50)
            } else {
                None
            };
            (
                Some(h.dec_p50),
                Some(h.dec_p95),
                Some(rate_from_ms(batch_f64, h.dec_p50)),
                ratio,
            )
        }
        None => (None, None, None, None),
    };

    Ok(LiveRingForwardReport {
        topology: primary.topology.to_owned(),
        transport: primary.transport.as_str().to_owned(),
        stages_traversed: stages.len(),
        total_layers_traversed: total_layers,
        decode_step_p50_ms: primary.dec_p50,
        decode_step_p95_ms: primary.dec_p95,
        decode_tok_per_s: rate_from_ms(batch_f64, primary.dec_p50),
        http_decode_step_p50_ms: http_p50,
        http_decode_step_p95_ms: http_p95,
        http_decode_tok_per_s: http_tps,
        binary_speedup_ratio: speedup,
        speculative_k4_step_p50_ms: primary.spec_p50,
        speculative_k4_step_p95_ms: primary.spec_p95,
        speculative_k4_effective_tok_per_s: rate_from_ms(
            EXPECTED_ACCEPTED_TOKENS_K4,
            primary.spec_p50,
        ),
        speculative_k4_peak_tok_per_s: rate_from_ms(
            usize_to_f64(SPECULATIVE_BATCH_TOKENS_K4),
            primary.spec_p50,
        ),
    })
}

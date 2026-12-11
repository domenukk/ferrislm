//! `flm cluster bench`: Day-1 multi-phone RTT/jitter straggler detector, wire-payload estimator,
//! and `--live-forward` HTTP vs persistent binary WebSocket one-way ring benchmark.

#![forbid(unsafe_code)]

mod live_forward;

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

use clap::Args;
use flm_common::{Error, Result};
use flm_config::{
    FlmConfig,
    placement::{
        ClusterPeerConfig, LAYER_RANGE_SEPARATOR, LayerRangeSpec, PLACEMENT_LAYER_RANGE_KEY,
        RingTransportMode, WireActivationDType,
    },
};
use flm_runtime::layer_range_placement::resolve_wire_activation_dtype;
use serde::{Deserialize, Serialize};

use super::{
    load_workspace_flm_config,
    probe::{MAX_PARALLEL_PEER_PROBES, PATH_FLM_CAPABILITIES, PeerReachability},
    secrets::resolve_peer_bearer_token,
};
use crate::cmd::assistant_cmd::resolve_workdir_or_current;

/// Default measured capability RTT iterations per phone (`10`).
pub const DEFAULT_BENCH_ITERS: usize = 10;
/// Default unmeasured warmup iterations per phone (`2`).
pub const DEFAULT_BENCH_WARMUP: usize = 2;
/// Default activation hidden dimension `D` (`4096`).
pub const DEFAULT_BENCH_HIDDEN_SIZE: usize = 4096;
/// Default single-step decode batch size `M` (`1`).
pub const DEFAULT_BENCH_BATCH_TOKENS: usize = 1;
/// Default prefill micro-batch token count `M` (`256`).
pub const DEFAULT_BENCH_PREFILL_TOKENS: usize = 256;
/// Default wire activation precision selector (`"auto"`).
pub const DEFAULT_BENCH_DTYPE: &str = "auto";
/// Default live ring transport selector (`"auto"`).
pub const DEFAULT_BENCH_TRANSPORT: &str = "auto";
/// Speculative draft lookahead `K = 4` (`M = 5` tokens per batched verification ring step).
pub const BENCH_SPECULATIVE_DRAFT_K: usize = 4;
/// Relative `p95 / cluster_median_p50` ratio above which a phone is flagged as a straggler.
pub const STRAGGLER_P95_TO_MEDIAN_RATIO: f64 = 2.0;
/// Absolute minimum `p95_ms` (`5.0 ms`) required before flagging a phone as a straggler.
pub const STRAGGLER_MIN_P95_MS: f64 = 5.0;

pub(super) const SPECULATIVE_BATCH_TOKENS_K4: usize = BENCH_SPECULATIVE_DRAFT_K + 1;
pub(super) const EXPECTED_ACCEPTED_TOKENS_K4: f64 = 2.7731;
pub(super) const MS_PER_SECOND: f64 = 1_000.0;
pub(super) const BENCH_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
pub(super) const TOPOLOGY_RING: &str = "ring";
pub(super) const TOPOLOGY_STAR: &str = "star";

const P95_NUMERATOR: usize = 95;
const P95_DENOMINATOR: usize = 100;
const BENCH_CAPABILITY_TIMEOUT: Duration = Duration::from_secs(5);
const BENCH_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const BENCH_POOL_MAX_IDLE: usize = 8;
const STRATA_QUANT_PREFIX: &str = "strata-";
const BYTES_PER_KIB: usize = 1024;
const BYTES_PER_MIB: usize = 1024 * 1024;

/// CLI flags for `flm cluster bench`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct ClusterBenchCliArgs {
    /// Number of measured iterations per phone (and per live ring step).
    #[arg(long, default_value_t = DEFAULT_BENCH_ITERS, value_name = "N")]
    pub iters: usize,
    /// Number of unmeasured warmup probes before timing begins.
    #[arg(long, default_value_t = DEFAULT_BENCH_WARMUP, value_name = "N")]
    pub warmup: usize,
    /// Hidden state width `D` used for wire-payload sizing and `--live-forward` packets.
    #[arg(long, default_value_t = DEFAULT_BENCH_HIDDEN_SIZE, value_name = "D")]
    pub hidden_size: usize,
    /// Decode batch token count `M` (`1` for single-stream decode).
    #[arg(long, default_value_t = DEFAULT_BENCH_BATCH_TOKENS, value_name = "M")]
    pub batch_tokens: usize,
    /// Prefill micro-batch token count `M` for wire-payload reporting.
    #[arg(long, default_value_t = DEFAULT_BENCH_PREFILL_TOKENS, value_name = "M")]
    pub prefill_tokens: usize,
    /// Wire activation dtype (`auto`, `q8_0`, `bf16`, `f16`, `f32`).
    #[arg(long, default_value = DEFAULT_BENCH_DTYPE, value_name = "DTYPE")]
    pub activation_dtype: String,
    /// Live ring transport (`auto`, `binary_direct`, `binary_chain`, `http`).
    #[arg(long, default_value = DEFAULT_BENCH_TRANSPORT, value_name = "MODE")]
    pub transport: String,
    /// Time real end-to-end 1-token decode and `K = 4` speculative batch forwards across live workers.
    #[arg(long)]
    pub live_forward: bool,
    /// Optional workspace directory override containing `agent.toml`.
    #[arg(long)]
    pub workdir: Option<PathBuf>,
}

impl Default for ClusterBenchCliArgs {
    fn default() -> Self {
        Self {
            iters: DEFAULT_BENCH_ITERS,
            warmup: DEFAULT_BENCH_WARMUP,
            hidden_size: DEFAULT_BENCH_HIDDEN_SIZE,
            batch_tokens: DEFAULT_BENCH_BATCH_TOKENS,
            prefill_tokens: DEFAULT_BENCH_PREFILL_TOKENS,
            activation_dtype: DEFAULT_BENCH_DTYPE.to_owned(),
            transport: DEFAULT_BENCH_TRANSPORT.to_owned(),
            live_forward: false,
            workdir: None,
        }
    }
}

/// Per-phone RTT distribution, capability metadata, and straggler diagnosis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhoneBenchEntry {
    /// Configured peer slug (`[[placement.peers]].name`).
    pub name: String,
    /// Peer base HTTP(S) URL.
    pub url: String,
    /// Reachability state (`healthy` or `unreachable`).
    pub reachability: PeerReachability,
    /// Median (`p50`) capability RTT in milliseconds.
    pub p50_ms: Option<f64>,
    /// 95th-percentile (`p95`) capability RTT in milliseconds.
    pub p95_ms: Option<f64>,
    /// Worst-case (`max`) capability RTT in milliseconds.
    pub max_ms: Option<f64>,
    /// Tail jitter (`p95_ms - p50_ms`) in milliseconds.
    pub jitter_ms: Option<f64>,
    /// Compute device name reported by `/v1/flm/capabilities`.
    pub device_name: Option<String>,
    /// Free device VRAM / unified memory in MiB reported by `/v1/flm/capabilities`.
    pub vram_free_mb: Option<u64>,
    /// Active layer slice served by this phone (e.g. `"6..9"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_layers: Option<String>,
    /// `true` when this phone mirrors an earlier phone's `served_layers` as a hot standby.
    #[serde(default)]
    pub is_standby: bool,
    /// `true` when `p95_ms > 2.0 * cluster_median_p50_ms && p95_ms > 5.0`.
    pub straggler: bool,
    /// Diagnostic message when unreachable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Wire payload byte counts per hop for the resolved activation dtype and shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WirePayloadSummary {
    /// Concrete resolved activation dtype (`q8_0`, `bf16`, `f16`, or `f32`).
    pub activation_dtype: String,
    /// Decode step payload (`batch_tokens * hidden_size`) in bytes.
    pub decode_bytes: usize,
    /// Speculative `K = 4` (`M = 5`) batch payload in bytes.
    pub speculative_k4_bytes: usize,
    /// Wavefront prefill micro-batch (`prefill_tokens * hidden_size`) payload in bytes.
    pub prefill_bytes: usize,
}

/// Real end-to-end pipeline forward latencies and throughput measured under `--live-forward`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveRingForwardReport {
    /// Dispatch topology executed (`"ring"` or `"star"`).
    pub topology: String,
    /// Active wire transport executed (`"binary_direct"`, `"binary_chain"`, or `"http"`).
    #[serde(default)]
    pub transport: String,
    /// Number of primary pipeline stages traversed per step.
    pub stages_traversed: usize,
    /// Total decoder layers traversed across the pipeline.
    pub total_layers_traversed: usize,
    /// Median (`p50`) end-to-end decode forward step time in milliseconds.
    pub decode_step_p50_ms: f64,
    /// 95th-percentile (`p95`) end-to-end decode forward step time in milliseconds.
    pub decode_step_p95_ms: f64,
    /// Measured decode throughput (`tok/s`).
    pub decode_tok_per_s: f64,
    /// Legacy HTTP ring decode `p50` (ms) measured alongside binary WS under `--transport auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_decode_step_p50_ms: Option<f64>,
    /// Legacy HTTP ring decode `p95` (ms) measured alongside binary WS under `--transport auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_decode_step_p95_ms: Option<f64>,
    /// Legacy HTTP ring decode throughput (`tok/s`) under `--transport auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_decode_tok_per_s: Option<f64>,
    /// Speedup ratio (`http_decode_step_p50_ms / decode_step_p50_ms`) of binary WS over HTTP ring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_speedup_ratio: Option<f64>,
    /// Median (`p50`) end-to-end `K = 4` (`M = 5`) speculative ring step time in milliseconds.
    pub speculative_k4_step_p50_ms: f64,
    /// 95th-percentile (`p95`) end-to-end `K = 4` speculative ring step time in milliseconds.
    pub speculative_k4_step_p95_ms: f64,
    /// Measured effective speculative throughput at 70% acceptance (`tok/s`).
    pub speculative_k4_effective_tok_per_s: f64,
    /// Measured peak 100%-acceptance `K = 4` (`5 tok/step`) throughput (`tok/s`).
    pub speculative_k4_peak_tok_per_s: f64,
}

/// Structured report emitted by `flm cluster bench` (and serialized for `--json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterBenchReport {
    /// Measured iteration count per phone.
    pub iters: usize,
    /// Unmeasured warmup count per phone.
    pub warmup: usize,
    /// Hidden size `D` evaluated.
    pub hidden_size: usize,
    /// Decode batch token count `M`.
    pub batch_tokens: usize,
    /// Prefill micro-batch token count `M`.
    pub prefill_tokens: usize,
    /// Total configured peers.
    pub total_peers: usize,
    /// Healthy peer count.
    pub healthy_peers: usize,
    /// Unreachable peer count.
    pub unreachable_peers: usize,
    /// Active primary ring stage count (standbys deduplicated).
    pub active_ring_stages: usize,
    /// Standby failover replica count.
    pub standby_replicas: usize,
    /// Cluster median of per-phone `p50_ms` across healthy phones.
    pub cluster_median_p50_ms: f64,
    /// Sum of `p50_ms` across active primary ring phones.
    pub ring_rtt_sum_p50_ms: f64,
    /// Sum of `p95_ms` across active primary ring phones.
    pub ring_rtt_sum_p95_ms: f64,
    /// Network-RTT ceiling decode throughput (`tok/s`).
    pub network_ceiling_decode_tok_per_s: f64,
    /// Network-RTT ceiling speculative `K = 4` throughput (`tok/s`).
    pub network_ceiling_speculative_k4_tok_per_s: f64,
    /// Number of flagged straggler phones.
    pub straggler_count: usize,
    /// Names of flagged straggler phones.
    pub straggler_phones: Vec<String>,
    /// Per-hop activation wire payload sizes.
    pub wire_payload: WirePayloadSummary,
    /// Optional live end-to-end ring forward report (`--live-forward`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_forward: Option<LiveRingForwardReport>,
    /// Per-phone RTT entries in exact configuration order.
    pub phones: Vec<PhoneBenchEntry>,
}

#[derive(Debug, Default, Deserialize)]
struct BenchDeviceDto {
    device_name: String,
    #[serde(default)]
    vram_free_mb: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct BenchLayerInfoDto {
    start_layer: usize,
    end_layer: usize,
}

#[derive(Debug, Default, Deserialize)]
struct BenchCapsDto {
    #[serde(default)]
    quantization: String,
    device: BenchDeviceDto,
    #[serde(default)]
    vram_free_mb: Option<u64>,
    #[serde(default)]
    layer_range_info: Option<BenchLayerInfoDto>,
}

#[derive(Debug, Clone)]
pub(super) struct ProbedWorkerMeta {
    pub(super) entry: PhoneBenchEntry,
    pub(super) range: Option<LayerRangeSpec>,
    pub(super) bearer_token: Option<String>,
    pub(super) tls_cert_fp: Option<String>,
    pub(super) is_strata: bool,
}

pub(super) fn usize_to_f64(val: usize) -> f64 {
    let as_u64 = val as u64;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = as_u64.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi).mul_add(4_294_967_296.0, f64::from(lo))
}

pub(super) fn compute_latency_stats(samples: &[f64]) -> Option<(f64, f64, f64, f64)> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let mid = n.div_euclid(2);
    let p50 = if n.is_multiple_of(2) {
        f64::midpoint(sorted.get(mid - 1).copied()?, sorted.get(mid).copied()?)
    } else {
        sorted.get(mid).copied()?
    };
    let p95_idx = n
        .saturating_mul(P95_NUMERATOR)
        .div_ceil(P95_DENOMINATOR)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = sorted.get(p95_idx).copied()?;
    let max_val = sorted.last().copied()?;
    Some((p50, p95, max_val, (p95 - p50).max(0.0)))
}

fn build_pooled_bench_client() -> Result<reqwest::Client> {
    let bootstrap = flm_get::ReqwestHubTransport::from_config(&flm_get::HubClientConfig::default());
    tracing::trace!(ready = ?bootstrap.client(), "initialized TLS provider for cluster bench");
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .tcp_nodelay(true)
        .connect_timeout(BENCH_CONNECT_TIMEOUT)
        .pool_idle_timeout(BENCH_POOL_IDLE_TIMEOUT)
        .pool_max_idle_per_host(BENCH_POOL_MAX_IDLE)
        .build()
        .map_err(|err| Error::Config(format!("failed building benchmark HTTP client: {err}")))
}

fn unreachable_meta(peer: &ClusterPeerConfig, err: String) -> ProbedWorkerMeta {
    ProbedWorkerMeta {
        entry: PhoneBenchEntry {
            name: peer.name.clone(),
            url: peer.url.clone(),
            reachability: PeerReachability::Unreachable,
            p50_ms: None,
            p95_ms: None,
            max_ms: None,
            jitter_ms: None,
            device_name: None,
            vram_free_mb: None,
            served_layers: peer.layer_range.map(|r| r.to_string()),
            is_standby: false,
            straggler: false,
            error: Some(err),
        },
        range: peer.layer_range,
        bearer_token: None,
        tls_cert_fp: peer.tls_cert_fp.clone(),
        is_strata: false,
    }
}

async fn bench_single_phone_rtt(
    shared_client: &reqwest::Client,
    peer: &ClusterPeerConfig,
    bearer_token: Option<&str>,
    warmup: usize,
    iters: usize,
) -> ProbedWorkerMeta {
    let base_url = peer.url.trim().trim_end_matches('/');
    if let Err(err) = flm_serve::cluster_tls::validate_cluster_peer_transport(
        base_url,
        peer.tls_cert_fp.as_deref(),
        bearer_token.is_some(),
    ) {
        return unreachable_meta(peer, err);
    }
    let pinned = match peer.tls_cert_fp.as_deref() {
        Some(fp) => match flm_serve::cluster_tls::build_pinned_peer_http_client(
            fp,
            BENCH_CONNECT_TIMEOUT,
            Some(BENCH_CAPABILITY_TIMEOUT),
        ) {
            Ok(c) => Some(c),
            Err(err) => return unreachable_meta(peer, err),
        },
        None => None,
    };
    let client = pinned.as_ref().unwrap_or(shared_client);
    let caps_url = format!("{base_url}{PATH_FLM_CAPABILITIES}");
    let mut samples = Vec::with_capacity(iters);
    let mut last_caps: Option<BenchCapsDto> = None;

    for round in 0..warmup.saturating_add(iters) {
        let mut req = client.get(&caps_url).timeout(BENCH_CAPABILITY_TIMEOUT);
        if let Some(tok) = bearer_token {
            req = req.bearer_auth(tok);
        }
        let started = Instant::now();
        let resp = match req.send().await {
            Ok(r) => r,
            Err(err) => return unreachable_meta(peer, format!("round {round} failed: {err}")),
        };
        let status = resp.status();
        let body = match resp.bytes().await {
            Ok(b) => b,
            Err(err) => return unreachable_meta(peer, format!("body read failed: {err}")),
        };
        let elapsed_ms = started.elapsed().as_secs_f64() * MS_PER_SECOND;
        if !status.is_success() {
            return unreachable_meta(peer, format!("HTTP {}", status.as_u16()));
        }
        if last_caps.is_none() {
            match serde_json::from_slice::<BenchCapsDto>(&body) {
                Ok(parsed) => last_caps = Some(parsed),
                Err(err) => return unreachable_meta(peer, format!("bad capabilities JSON: {err}")),
            }
        }
        if round >= warmup {
            samples.push(elapsed_ms);
        }
    }

    let Some((p50, p95, max_v, jitter)) = compute_latency_stats(&samples) else {
        return unreachable_meta(peer, "zero RTT samples collected".to_owned());
    };
    let Some(caps) = last_caps else {
        return unreachable_meta(peer, "missing capabilities response body".to_owned());
    };
    let probed_range = caps.layer_range_info.and_then(|info| {
        let spec = format!(
            "{}{LAYER_RANGE_SEPARATOR}{}",
            info.start_layer, info.end_layer
        );
        LayerRangeSpec::parse(&spec, PLACEMENT_LAYER_RANGE_KEY).map_or_else(
            |err| {
                tracing::debug!(error = %err, "ignoring malformed layer_range_info");
                None
            },
            Some,
        )
    });
    let effective_range = probed_range.or(peer.layer_range);
    let is_strata = caps.quantization.starts_with(STRATA_QUANT_PREFIX);

    ProbedWorkerMeta {
        entry: PhoneBenchEntry {
            name: peer.name.clone(),
            url: peer.url.clone(),
            reachability: PeerReachability::Healthy,
            p50_ms: Some(p50),
            p95_ms: Some(p95),
            max_ms: Some(max_v),
            jitter_ms: Some(jitter),
            device_name: Some(caps.device.device_name),
            vram_free_mb: caps.device.vram_free_mb.or(caps.vram_free_mb),
            served_layers: effective_range.map(|r| r.to_string()),
            is_standby: false,
            straggler: false,
            error: None,
        },
        range: effective_range,
        bearer_token: bearer_token.map(str::to_owned),
        tls_cert_fp: peer.tls_cert_fp.clone(),
        is_strata,
    }
}

fn bench_all_phones_parallel(
    config: &FlmConfig,
    workdir: &Path,
    warmup: usize,
    iters: usize,
) -> Result<(reqwest::Client, Vec<ProbedWorkerMeta>)> {
    let client = build_pooled_bench_client()?;
    let peers = &config.placement.peers;
    let tokens: Vec<Option<String>> = peers
        .iter()
        .map(|peer| resolve_peer_bearer_token(peer, config, workdir))
        .collect();
    let workers = peers.len().clamp(1, MAX_PARALLEL_PEER_PROBES);
    let cursor = AtomicUsize::new(0);

    let mut indexed: Vec<(usize, ProbedWorkerMeta)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let cli = client.clone();
            let cur = &cursor;
            let toks = &tokens;
            handles.push(
                scope.spawn(move || -> Result<Vec<(usize, ProbedWorkerMeta)>> {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|err| {
                            Error::Config(format!("bench runtime init failed: {err}"))
                        })?;
                    let mut out = Vec::new();
                    loop {
                        let idx = cur.fetch_add(1, Ordering::Relaxed);
                        let Some(peer) = peers.get(idx) else {
                            break;
                        };
                        let bearer = toks.get(idx).and_then(Option::as_deref);
                        out.push((
                            idx,
                            rt.block_on(bench_single_phone_rtt(&cli, peer, bearer, warmup, iters)),
                        ));
                    }
                    Ok(out)
                }),
            );
        }
        let mut merged = Vec::with_capacity(peers.len());
        for handle in handles {
            match handle.join() {
                Ok(res) => merged.extend(res?),
                Err(payload) => {
                    tracing::warn!(?payload, "Cluster bench worker panicked");
                    return Err(Error::Config("cluster bench worker panicked".to_owned()));
                }
            }
        }
        Ok(merged)
    })?;
    indexed.sort_by_key(|(idx, _m)| *idx);
    Ok((client, indexed.into_iter().map(|(_i, m)| m).collect()))
}

/// Executes `flm cluster bench` and returns the measured [`ClusterBenchReport`].
///
/// # Errors
/// Returns [`flm_common::Error`] on invalid flags, missing peers, or `--live-forward` failure.
pub fn execute_cluster_bench_command(args: &ClusterBenchCliArgs) -> Result<ClusterBenchReport> {
    if args.iters == 0
        || args.hidden_size == 0
        || args.batch_tokens == 0
        || args.prefill_tokens == 0
    {
        return Err(Error::Config(
            "`--iters`, `--hidden-size`, `--batch-tokens`, and `--prefill-tokens` must be >= 1"
                .to_owned(),
        ));
    }
    let wire_pref = WireActivationDType::parse(&args.activation_dtype)
        .map_err(|err| Error::Config(err.to_string()))?;
    let cli_transport =
        RingTransportMode::parse(&args.transport).map_err(|err| Error::Config(err.to_string()))?;
    let workdir = resolve_workdir_or_current(args.workdir.as_deref());
    let (cfg_path, config) = load_workspace_flm_config(&workdir)?;
    if config.placement.peers.is_empty() {
        return Err(Error::Config(format!(
            "no cluster peers configured in `{}`; pair phones with `flm pair` first",
            cfg_path.display()
        )));
    }
    let effective_transport = if cli_transport.is_default() {
        config.placement.ring_transport
    } else {
        cli_transport
    };

    let (client, mut probed) =
        bench_all_phones_parallel(&config, &workdir, args.warmup, args.iters)?;
    let mut seen_ranges = Vec::new();
    let mut primary_stages = Vec::new();
    let mut standby_replicas = 0usize;
    let mut p50_pool = Vec::new();
    let mut healthy_peers = 0usize;

    for meta in &mut probed {
        if let Some(range) = meta.range {
            if seen_ranges.contains(&range) {
                meta.entry.is_standby = true;
                standby_replicas = standby_replicas.saturating_add(1);
            } else {
                seen_ranges.push(range);
                if meta.entry.reachability == PeerReachability::Healthy {
                    primary_stages.push(meta.clone());
                }
            }
        }
        if meta.entry.reachability == PeerReachability::Healthy {
            healthy_peers = healthy_peers.saturating_add(1);
            if let Some(p50) = meta.entry.p50_ms {
                p50_pool.push(p50);
            }
        }
    }
    primary_stages.sort_by_key(|s| s.range.map_or(usize::MAX, |r| r.start));

    let cluster_median_p50_ms = compute_latency_stats(&p50_pool).map_or(0.0, |(med, _, _, _)| med);
    let mut straggler_phones = Vec::new();
    let mut ring_rtt_sum_p50_ms = 0.0_f64;
    let mut ring_rtt_sum_p95_ms = 0.0_f64;
    let mut active_ring_stages = 0usize;
    for meta in &mut probed {
        if let Some(p95) = meta.entry.p95_ms
            && p95 > STRAGGLER_P95_TO_MEDIAN_RATIO * cluster_median_p50_ms
            && p95 > STRAGGLER_MIN_P95_MS
        {
            meta.entry.straggler = true;
            straggler_phones.push(meta.entry.name.clone());
        }
        if meta.entry.reachability == PeerReachability::Healthy && !meta.entry.is_standby {
            active_ring_stages = active_ring_stages.saturating_add(1);
            ring_rtt_sum_p50_ms += meta.entry.p50_ms.unwrap_or(0.0);
            ring_rtt_sum_p95_ms += meta.entry.p95_ms.unwrap_or(0.0);
        }
    }

    let resolved_dtype = resolve_wire_activation_dtype(wire_pref, active_ring_stages);
    let wire_payload = WirePayloadSummary {
        activation_dtype: resolved_dtype.as_str().to_owned(),
        decode_bytes: resolved_dtype
            .wire_byte_len(args.batch_tokens.saturating_mul(args.hidden_size)),
        speculative_k4_bytes: resolved_dtype
            .wire_byte_len(SPECULATIVE_BATCH_TOKENS_K4.saturating_mul(args.hidden_size)),
        prefill_bytes: resolved_dtype
            .wire_byte_len(args.prefill_tokens.saturating_mul(args.hidden_size)),
    };
    let net_dec = if ring_rtt_sum_p50_ms > 0.0 {
        (usize_to_f64(args.batch_tokens) * MS_PER_SECOND) / ring_rtt_sum_p50_ms
    } else {
        0.0
    };
    let net_spec = if ring_rtt_sum_p50_ms > 0.0 {
        (EXPECTED_ACCEPTED_TOKENS_K4 * MS_PER_SECOND) / ring_rtt_sum_p50_ms
    } else {
        0.0
    };

    let live_forward = if args.live_forward {
        let topo = config.placement.topology;
        Some(std::thread::scope(|scope| {
            match scope
                .spawn(|| {
                    live_forward::measure_live_ring_forward(
                        &client,
                        &primary_stages,
                        args,
                        topo,
                        wire_pref,
                        effective_transport,
                    )
                })
                .join()
            {
                Ok(res) => res,
                Err(payload) => {
                    tracing::warn!(?payload, "Live forward bench thread panicked");
                    Err(Error::Compute(
                        "live forward bench thread panicked".to_owned(),
                    ))
                }
            }
        })?)
    } else {
        None
    };

    let total_peers = probed.len();
    let straggler_count = straggler_phones.len();
    Ok(ClusterBenchReport {
        iters: args.iters,
        warmup: args.warmup,
        hidden_size: args.hidden_size,
        batch_tokens: args.batch_tokens,
        prefill_tokens: args.prefill_tokens,
        total_peers,
        healthy_peers,
        unreachable_peers: total_peers.saturating_sub(healthy_peers),
        active_ring_stages,
        standby_replicas,
        cluster_median_p50_ms,
        ring_rtt_sum_p50_ms,
        ring_rtt_sum_p95_ms,
        network_ceiling_decode_tok_per_s: net_dec,
        network_ceiling_speculative_k4_tok_per_s: net_spec,
        straggler_count,
        straggler_phones,
        wire_payload,
        live_forward,
        phones: probed.into_iter().map(|m| m.entry).collect(),
    })
}

fn format_wire_size(bytes: usize) -> String {
    if bytes >= BYTES_PER_MIB {
        format!(
            "{:.2} MiB",
            usize_to_f64(bytes) / usize_to_f64(BYTES_PER_MIB)
        )
    } else if bytes >= BYTES_PER_KIB {
        format!(
            "{:.1} KiB",
            usize_to_f64(bytes) / usize_to_f64(BYTES_PER_KIB)
        )
    } else {
        format!("{bytes} B")
    }
}

fn push_line(buf: &mut String, args: std::fmt::Arguments<'_>) {
    if let Err(err) = buf.write_fmt(args).and_then(|()| buf.write_char('\n')) {
        tracing::trace!(error = %err, "Failed formatting cluster bench table line");
    }
}

/// Formats a [`ClusterBenchReport`] as an aligned terminal diagnostic table.
#[must_use]
pub fn format_cluster_bench_table(report: &ClusterBenchReport) -> String {
    let mut out = String::new();
    push_line(
        &mut out,
        format_args!(
            "Cluster Bench ({} iters, {} warmup) | Phones: {}/{} healthy ({} primary, {} standby) | Median p50: {:.2} ms | Stragglers: {}",
            report.iters,
            report.warmup,
            report.healthy_peers,
            report.total_peers,
            report.active_ring_stages,
            report.standby_replicas,
            report.cluster_median_p50_ms,
            report.straggler_count
        ),
    );
    push_line(
        &mut out,
        format_args!(
            "{:<12} {:<11} {:<9} {:<9} {:<9} {:<9} {:<12} {:<11} {:<20} {:<10}",
            "PHONE",
            "STATUS",
            "P50",
            "P95",
            "MAX",
            "JITTER",
            "LAYERS",
            "FREE RAM",
            "DEVICE",
            "FLAG"
        ),
    );
    let fmt_ms = |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.2}ms"));
    for p in &report.phones {
        let layers = match (&p.served_layers, p.is_standby) {
            (Some(r), true) => format!("{r}[sb]"),
            (Some(r), false) => r.clone(),
            (None, _) => "-".to_owned(),
        };
        let vram = p
            .vram_free_mb
            .map_or_else(|| "-".to_owned(), |m| format!("{m} MiB"));
        push_line(
            &mut out,
            format_args!(
                "{:<12} {:<11} {:<9} {:<9} {:<9} {:<9} {:<12} {:<11} {:<20} {:<10}",
                p.name,
                p.reachability.as_str(),
                fmt_ms(p.p50_ms),
                fmt_ms(p.p95_ms),
                fmt_ms(p.max_ms),
                fmt_ms(p.jitter_ms),
                layers,
                vram,
                p.device_name.as_deref().unwrap_or("-"),
                if p.straggler { "STRAGGLER" } else { "ok" }
            ),
        );
        if let Some(ref err) = p.error {
            push_line(&mut out, format_args!("  error: {err}"));
        }
    }
    let wp = &report.wire_payload;
    push_line(
        &mut out,
        format_args!(
            "\nWire Payload (D={}, dtype={}): decode(M={})={} | speculative(K={})={} | prefill(M={})={}",
            report.hidden_size,
            wp.activation_dtype,
            report.batch_tokens,
            format_wire_size(wp.decode_bytes),
            BENCH_SPECULATIVE_DRAFT_K,
            format_wire_size(wp.speculative_k4_bytes),
            report.prefill_tokens,
            format_wire_size(wp.prefill_bytes),
        ),
    );
    push_line(
        &mut out,
        format_args!(
            "Ring Network Sum: p50={:.2} ms, p95={:.2} ms | Net-Ceiling: decode={:.1} tok/s, speculative(K={})={:.1} tok/s",
            report.ring_rtt_sum_p50_ms,
            report.ring_rtt_sum_p95_ms,
            report.network_ceiling_decode_tok_per_s,
            BENCH_SPECULATIVE_DRAFT_K,
            report.network_ceiling_speculative_k4_tok_per_s,
        ),
    );
    if let Some(ref live) = report.live_forward {
        let transport_label = if live.transport.is_empty() {
            "http"
        } else {
            live.transport.as_str()
        };
        push_line(
            &mut out,
            format_args!(
                "Live Forward ({}, {} stages, {} layers) [transport={}]: decode p50={:.2} ms (p95={:.2} ms, {:.2} tok/s) | spec(K={}) p50={:.2} ms (p95={:.2} ms, eff={:.2} tok/s, peak={:.2} tok/s)",
                live.topology,
                live.stages_traversed,
                live.total_layers_traversed,
                transport_label,
                live.decode_step_p50_ms,
                live.decode_step_p95_ms,
                live.decode_tok_per_s,
                BENCH_SPECULATIVE_DRAFT_K,
                live.speculative_k4_step_p50_ms,
                live.speculative_k4_step_p95_ms,
                live.speculative_k4_effective_tok_per_s,
                live.speculative_k4_peak_tok_per_s,
            ),
        );
        if let (Some(hp50), Some(hp95), Some(htps), Some(ratio)) = (
            live.http_decode_step_p50_ms,
            live.http_decode_step_p95_ms,
            live.http_decode_tok_per_s,
            live.binary_speedup_ratio,
        ) {
            push_line(
                &mut out,
                format_args!(
                    "  HTTP Baseline vs {transport_label}: HTTP p50={hp50:.2} ms (p95={hp95:.2} ms, {htps:.2} tok/s) -> Binary p50={:.2} ms ({ratio:.2}x speedup)",
                    live.decode_step_p50_ms,
                ),
            );
        }
    }
    if !report.straggler_phones.is_empty() {
        push_line(
            &mut out,
            format_args!(
                "Straggler Alert: [{}] exceeded 2x median p50 and 5 ms — check 2.4 GHz Wi-Fi or battery saver.",
                report.straggler_phones.join(", ")
            ),
        );
    }
    out.trim_end_matches('\n').to_owned()
}

/// Runs `flm cluster bench` and emits either `--json` or the formatted terminal table.
///
/// # Errors
/// Propagates any validation or execution error from [`execute_cluster_bench_command`].
pub fn run_cluster_bench_cmd(args: &ClusterBenchCliArgs, json: bool) -> Result<ClusterBenchReport> {
    let report = execute_cluster_bench_command(args)?;
    if json {
        crate::out_json!(&report);
    } else {
        let table = format_cluster_bench_table(&report);
        crate::out_println!("{table}");
    }
    Ok(report)
}

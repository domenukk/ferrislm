//! Bounded parallel HTTP peer probing and pipeline coverage aggregation for `flm cluster status`.

use std::{
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

use flm_common::{Error, Result};
use flm_config::{
    FlmConfig,
    placement::{
        ClusterPeerConfig, LAYER_RANGE_SEPARATOR, LayerRangeSpec, PLACEMENT_LAYER_RANGE_KEY,
    },
};
use flm_serve::DevicePowerTelemetryDto;
use serde::{Deserialize, Serialize};

use super::secrets::resolve_peer_bearer_token;

/// Maximum concurrent OS worker threads spawned when probing 20..=64 cluster phones.
pub const MAX_PARALLEL_PEER_PROBES: usize = 16;

/// Default timeout for probing each peer's `/v1/flm/capabilities` and `/v1/flm/stats` endpoints.
const PEER_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// Capabilities endpoint path on an `flm serve` peer.
pub(super) const PATH_FLM_CAPABILITIES: &str = "/v1/flm/capabilities";
/// Non-streaming stats endpoint path on an `flm serve` peer.
const PATH_FLM_STATS_SNAPSHOT: &str = "/v1/flm/stats?stream=false";
/// Binary mebibyte (`1024 * 1024` bytes).
const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Live reachability state of a configured cluster peer (`L162.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerReachability {
    /// Peer responded with HTTP 200 to `GET /v1/flm/capabilities`.
    Healthy,
    /// Peer failed to connect, timed out, or returned a non-200 status.
    Unreachable,
}

impl PeerReachability {
    /// Canonical lowercase status label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Unreachable => "unreachable",
        }
    }
}

/// Per-peer status entry in [`ClusterStatusReport`] (`L162.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterPeerStatusEntry {
    /// Unique peer name (`[placement].peers[].name`).
    pub name: String,
    /// Base HTTP/HTTPS URL of the peer (`[placement].peers[].url`).
    pub url: String,
    /// Enabled role tokens (`routing`, `pipeline`, `mcp`).
    pub roles: Vec<String>,
    /// Reachability state from probing `/v1/flm/capabilities`.
    pub reachability: PeerReachability,
    /// Round-trip capability probe latency in milliseconds.
    pub latency_ms: Option<f64>,
    /// Loaded model identifier reported by `/v1/flm/capabilities`.
    pub model: Option<String>,
    /// Compute adapter name reported by `/v1/flm/capabilities`.
    pub device_name: Option<String>,
    /// Free device VRAM/unified memory in MiB reported by `/v1/flm/capabilities`.
    pub vram_free_mb: Option<u64>,
    /// Total device VRAM/unified memory in MiB reported by `/v1/flm/capabilities`.
    pub vram_total_mb: Option<u64>,
    /// Free flash/SSD storage bytes reported by `/v1/flm/capabilities` (for `28.8 GiB` PLE placement).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_disk_bytes: Option<u64>,
    /// Granted GPU `maxStorageBufferBindingSize` / `maxStorageBufferRange` limit in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_storage_binding_bytes: Option<u64>,
    /// Prior silent load-death (`afterLoadDeath`) memory cap reported by `/v1/flm/capabilities`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_crash_cap: Option<flm_serve::api::tool_dto::LoadCrashCapDto>,
    /// Half-open decoder layer range served by this worker (e.g. `"12..15"`), when active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_layers: Option<String>,
    /// Resident weight footprint in MiB for the active worker layer slice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_layer_weight_mb: Option<u64>,
    /// Live KV/recurrent session slots currently resident on the worker shard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_sessions: Option<usize>,
    /// Maximum concurrent session slots retained by the worker shard before LRU eviction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_sessions: Option<usize>,
    /// `true` when this peer mirrors an earlier peer's exact `served_layers` as a hot standby.
    #[serde(default)]
    pub is_standby: bool,
    /// Active requests / sessions reported by `/v1/flm/stats`.
    pub active_requests: Option<usize>,
    /// Pending prefill/inference queue depth reported by `/v1/flm/stats`.
    pub queue_depth: Option<usize>,
    /// Live battery, charging, thermal, and preferred transport telemetry reported by a phone worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_power: Option<DevicePowerTelemetryDto>,
    /// Diagnostic message when `reachability == PeerReachability::Unreachable`.
    pub error: Option<String>,
}

/// Structured report emitted by `flm cluster status` and `flm cluster peers` (`L162.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterStatusReport {
    /// Configured `[placement].routing_mode` (`auto`, `data_parallel_pair`, `layer_range_pipeline`).
    pub routing_mode: String,
    /// Total number of configured peers in `[placement].peers`.
    pub total_peers: usize,
    /// Number of peers in `PeerReachability::Healthy` state.
    pub healthy_peers: usize,
    /// Number of peers in `PeerReachability::Unreachable` state.
    pub unreachable_peers: usize,
    /// Aggregate free VRAM/unified memory in MiB summed across healthy peers.
    #[serde(default)]
    pub total_vram_free_mb: u64,
    /// Aggregate total VRAM/unified memory in MiB summed across healthy peers.
    #[serde(default)]
    pub total_vram_total_mb: u64,
    /// Distinct decoder layers covered across healthy layer-range workers (standbys deduplicated).
    #[serde(default)]
    pub pipeline_covered_layers: usize,
    /// Number of hot-standby failover replica peers configured/online for duplicate layer ranges.
    #[serde(default)]
    pub standby_replica_count: usize,
    /// Per-peer status entries in exact configuration order.
    pub peers: Vec<ClusterPeerStatusEntry>,
}

#[derive(Debug, Default, Deserialize)]
struct PeerDeviceInfoDto {
    device_name: String,
    #[serde(default)]
    vram_free_mb: Option<u64>,
    #[serde(default)]
    vram_total_mb: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct PeerLayerRangeInfoDto {
    start_layer: usize,
    end_layer: usize,
    #[serde(default)]
    active_layer_weight_bytes: u64,
    #[serde(default)]
    active_sessions: usize,
    #[serde(default)]
    max_sessions: usize,
}

#[derive(Debug, Default, Deserialize)]
struct PeerCapabilitiesDto {
    model: String,
    device: PeerDeviceInfoDto,
    #[serde(default)]
    vram_free_mb: Option<u64>,
    #[serde(default)]
    vram_total_mb: Option<u64>,
    #[serde(default)]
    free_disk_bytes: Option<u64>,
    #[serde(default)]
    max_storage_binding_bytes: Option<u64>,
    #[serde(default)]
    load_crash_cap: Option<flm_serve::api::tool_dto::LoadCrashCapDto>,
    #[serde(default)]
    layer_range_info: Option<PeerLayerRangeInfoDto>,
    #[serde(default)]
    device_power: Option<DevicePowerTelemetryDto>,
}

#[derive(Debug, Default, Deserialize)]
struct PeerStatsSnapshotDto {
    #[serde(default, alias = "active_sessions")]
    active_requests: usize,
    #[serde(default)]
    queue_depth: usize,
}

fn unreachable_peer_entry(
    peer: &ClusterPeerConfig,
    roles: Vec<String>,
    latency_ms: Option<f64>,
    error: String,
) -> ClusterPeerStatusEntry {
    ClusterPeerStatusEntry {
        name: peer.name.clone(),
        url: peer.url.clone(),
        roles,
        reachability: PeerReachability::Unreachable,
        latency_ms,
        model: None,
        device_name: None,
        vram_free_mb: None,
        vram_total_mb: None,
        free_disk_bytes: None,
        max_storage_binding_bytes: None,
        load_crash_cap: None,
        served_layers: peer.layer_range.map(|r| r.to_string()),
        active_layer_weight_mb: None,
        active_sessions: None,
        max_sessions: None,
        is_standby: false,
        active_requests: None,
        queue_depth: None,
        device_power: None,
        error: Some(error),
    }
}

async fn probe_single_cluster_peer(
    default_client: &reqwest::Client,
    peer: &ClusterPeerConfig,
    bearer_token: Option<&str>,
) -> ClusterPeerStatusEntry {
    let base_url = peer.url.trim().trim_end_matches('/');
    let caps_url = format!("{base_url}{PATH_FLM_CAPABILITIES}");
    let stats_url = format!("{base_url}{PATH_FLM_STATS_SNAPSHOT}");
    let roles: Vec<String> = peer
        .roles
        .enabled_tokens()
        .into_iter()
        .map(str::to_owned)
        .collect();

    let Some(host) = flm_serve::config::extract_host_from_url(base_url) else {
        return unreachable_peer_entry(
            peer,
            roles,
            None,
            format!("invalid cluster peer URL '{}'", peer.url),
        );
    };
    let is_https = base_url.to_ascii_lowercase().starts_with("https://");
    let is_loopback = flm_serve::config::is_loopback_host(host);
    if bearer_token.is_some() && !is_https && !is_loopback {
        return unreachable_peer_entry(
            peer,
            roles,
            None,
            format!(
                "refusing to transmit bearer token over non-loopback cleartext HTTP to '{}'",
                peer.url
            ),
        );
    }

    let pinned_client_holder: Option<reqwest::Client> = if let Some(ref fp) = peer.tls_cert_fp {
        if !is_https {
            return unreachable_peer_entry(
                peer,
                roles,
                None,
                format!(
                    "peer '{}' specifies tls_cert_fp but URL '{}' is not HTTPS",
                    peer.name, peer.url
                ),
            );
        }
        match flm_serve::cluster_tls::build_pinned_peer_http_client(
            fp,
            PEER_PROBE_TIMEOUT,
            Some(PEER_PROBE_TIMEOUT),
        ) {
            Ok(pinned) => Some(pinned),
            Err(err) => {
                return unreachable_peer_entry(
                    peer,
                    roles,
                    None,
                    format!(
                        "failed building pinned TLS client for peer '{}': {err}",
                        peer.name
                    ),
                );
            }
        }
    } else {
        None
    };
    let active_client = pinned_client_holder.as_ref().unwrap_or(default_client);

    let mut caps_req = active_client.get(&caps_url).timeout(PEER_PROBE_TIMEOUT);
    if let Some(tok) = bearer_token {
        caps_req = caps_req.bearer_auth(tok);
    }
    let start = Instant::now();
    let caps_resp = match caps_req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            return unreachable_peer_entry(
                peer,
                roles,
                None,
                format!("capabilities request failed: {err}"),
            );
        }
    };
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let status = caps_resp.status();
    if !status.is_success() {
        return unreachable_peer_entry(
            peer,
            roles,
            Some(latency_ms),
            format!(
                "GET {PATH_FLM_CAPABILITIES} returned HTTP {}",
                status.as_u16()
            ),
        );
    }

    let caps: PeerCapabilitiesDto = match caps_resp.json().await {
        Ok(parsed) => parsed,
        Err(err) => {
            return unreachable_peer_entry(
                peer,
                roles,
                Some(latency_ms),
                format!("malformed capabilities JSON: {err}"),
            );
        }
    };

    let mut stats_req = active_client.get(&stats_url).timeout(PEER_PROBE_TIMEOUT);
    if let Some(tok) = bearer_token {
        stats_req = stats_req.bearer_auth(tok);
    }
    let (active_requests, queue_depth) = match stats_req.send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<PeerStatsSnapshotDto>().await {
            Ok(snapshot) => (Some(snapshot.active_requests), Some(snapshot.queue_depth)),
            Err(err) => {
                tracing::debug!(peer = %peer.name, %err, "Failed to decode peer stats snapshot JSON");
                (None, None)
            }
        },
        Ok(_) => (None, None),
        Err(err) => {
            tracing::debug!(peer = %peer.name, %err, "Peer stats snapshot probe failed");
            (None, None)
        }
    };

    let (served_layers, active_layer_weight_mb, active_sessions, max_sessions) =
        match caps.layer_range_info {
            Some(info) => (
                Some(format!(
                    "{}{LAYER_RANGE_SEPARATOR}{}",
                    info.start_layer, info.end_layer
                )),
                Some(info.active_layer_weight_bytes.div_ceil(BYTES_PER_MIB)),
                Some(info.active_sessions),
                Some(info.max_sessions),
            ),
            None => (peer.layer_range.map(|r| r.to_string()), None, None, None),
        };

    ClusterPeerStatusEntry {
        name: peer.name.clone(),
        url: peer.url.clone(),
        roles,
        reachability: PeerReachability::Healthy,
        latency_ms: Some(latency_ms),
        model: Some(caps.model),
        device_name: Some(caps.device.device_name),
        vram_free_mb: caps.device.vram_free_mb.or(caps.vram_free_mb),
        vram_total_mb: caps.device.vram_total_mb.or(caps.vram_total_mb),
        free_disk_bytes: caps.free_disk_bytes,
        max_storage_binding_bytes: caps.max_storage_binding_bytes,
        load_crash_cap: caps.load_crash_cap,
        served_layers,
        active_layer_weight_mb,
        active_sessions,
        max_sessions,
        is_standby: false,
        active_requests,
        queue_depth,
        device_power: caps.device_power,
        error: None,
    }
}

fn parse_served_range(raw: &str) -> Option<LayerRangeSpec> {
    match LayerRangeSpec::parse(raw, PLACEMENT_LAYER_RANGE_KEY) {
        Ok(spec) => Some(spec),
        Err(err) => {
            tracing::debug!(raw, %err, "Ignoring non-standard served_layers in coverage tally");
            None
        }
    }
}

fn count_union_covered_layers(mut intervals: Vec<(usize, usize)>) -> usize {
    intervals.retain(|&(start, end)| start < end);
    if intervals.is_empty() {
        return 0;
    }
    intervals.sort_unstable_by_key(|&(start, end)| (start, end));
    let mut covered = 0usize;
    let mut cur_start = 0usize;
    let mut cur_end = 0usize;
    for (idx, (start, end)) in intervals.into_iter().enumerate() {
        if idx == 0 {
            cur_start = start;
            cur_end = end;
        } else if start <= cur_end {
            cur_end = cur_end.max(end);
        } else {
            covered = covered.saturating_add(cur_end.saturating_sub(cur_start));
            cur_start = start;
            cur_end = end;
        }
    }
    covered.saturating_add(cur_end.saturating_sub(cur_start))
}

pub(super) fn build_report_from_entries(
    routing_mode: &str,
    mut entries: Vec<ClusterPeerStatusEntry>,
) -> ClusterStatusReport {
    let mut claimed_primary_ranges: Vec<LayerRangeSpec> = Vec::new();
    let mut healthy_intervals: Vec<(usize, usize)> = Vec::new();
    let mut total_vram_free_mb = 0_u64;
    let mut total_vram_total_mb = 0_u64;
    let mut healthy_peers = 0usize;
    let mut standby_replica_count = 0usize;

    for entry in &mut entries {
        let parsed_range = entry.served_layers.as_deref().and_then(parse_served_range);
        if let Some(range) = parsed_range {
            if claimed_primary_ranges.contains(&range) {
                entry.is_standby = true;
                standby_replica_count = standby_replica_count.saturating_add(1);
            } else {
                entry.is_standby = false;
                claimed_primary_ranges.push(range);
            }
        }
        if entry.reachability == PeerReachability::Healthy {
            healthy_peers = healthy_peers.saturating_add(1);
            if let Some(free_mb) = entry.vram_free_mb {
                total_vram_free_mb = total_vram_free_mb.saturating_add(free_mb);
            }
            if let Some(tot_mb) = entry.vram_total_mb {
                total_vram_total_mb = total_vram_total_mb.saturating_add(tot_mb);
            }
            if let Some(range) = parsed_range {
                healthy_intervals.push((range.start, range.end));
            }
        }
    }

    let total_peers = entries.len();
    let unreachable_peers = total_peers.saturating_sub(healthy_peers);
    let pipeline_covered_layers = count_union_covered_layers(healthy_intervals);

    ClusterStatusReport {
        routing_mode: routing_mode.to_owned(),
        total_peers,
        healthy_peers,
        unreachable_peers,
        total_vram_free_mb,
        total_vram_total_mb,
        pipeline_covered_layers,
        standby_replica_count,
        peers: entries,
    }
}

pub(super) fn list_peers_without_probing(config: &FlmConfig) -> ClusterStatusReport {
    let entries = config
        .placement
        .peers
        .iter()
        .map(|peer| ClusterPeerStatusEntry {
            name: peer.name.clone(),
            url: peer.url.clone(),
            roles: peer
                .roles
                .enabled_tokens()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            reachability: PeerReachability::Healthy,
            latency_ms: None,
            model: None,
            device_name: None,
            vram_free_mb: None,
            vram_total_mb: None,
            free_disk_bytes: None,
            max_storage_binding_bytes: None,
            load_crash_cap: None,
            served_layers: peer.layer_range.map(|r| r.to_string()),
            active_layer_weight_mb: None,
            active_sessions: None,
            max_sessions: None,
            is_standby: false,
            active_requests: None,
            queue_depth: None,
            device_power: None,
            error: None,
        })
        .collect();
    build_report_from_entries(config.placement.routing_mode.as_str(), entries)
}

/// Probes every configured `[[placement.peers]]` concurrently across up to
/// [`MAX_PARALLEL_PEER_PROBES`] (`16`) scoped threads while preserving exact configuration order.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if a worker thread cannot build its HTTP runtime or panics.
pub fn probe_all_peers_parallel(config: &FlmConfig, workdir: &Path) -> Result<ClusterStatusReport> {
    let peers = &config.placement.peers;
    if peers.is_empty() {
        return Ok(build_report_from_entries(
            config.placement.routing_mode.as_str(),
            Vec::new(),
        ));
    }

    let resolved_tokens: Vec<Option<String>> = peers
        .iter()
        .map(|peer| resolve_peer_bearer_token(peer, config, workdir))
        .collect();
    let shared_client =
        flm_get::ReqwestHubTransport::from_config(&flm_get::HubClientConfig::default())
            .client()
            .clone();
    let worker_count = peers.len().clamp(1, MAX_PARALLEL_PEER_PROBES);
    let next_index = AtomicUsize::new(0);

    let indexed_results: Vec<(usize, ClusterPeerStatusEntry)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let client = shared_client.clone();
            let cursor = &next_index;
            let tokens_ref = &resolved_tokens;
            handles.push(
                scope.spawn(move || -> Result<Vec<(usize, ClusterPeerStatusEntry)>> {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| {
                            Error::Config(format!("peer probe runtime init failed: {e}"))
                        })?;
                    let mut local_entries = Vec::new();
                    loop {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(peer) = peers.get(idx) else {
                            break;
                        };
                        let token = tokens_ref.get(idx).and_then(Option::as_deref);
                        let entry = rt.block_on(probe_single_cluster_peer(&client, peer, token));
                        local_entries.push((idx, entry));
                    }
                    Ok(local_entries)
                }),
            );
        }

        let mut merged = Vec::with_capacity(peers.len());
        for handle in handles {
            match handle.join() {
                Ok(worker_res) => merged.extend(worker_res?),
                Err(panic_payload) => {
                    tracing::warn!(?panic_payload, "Parallel cluster probe worker panicked");
                    return Err(Error::Config(
                        "parallel cluster probe worker panicked".to_owned(),
                    ));
                }
            }
        }
        Ok(merged)
    })?;

    let mut ordered = indexed_results;
    ordered.sort_by_key(|(idx, _)| *idx);
    let entries: Vec<ClusterPeerStatusEntry> =
        ordered.into_iter().map(|(_idx, entry)| entry).collect();
    Ok(build_report_from_entries(
        config.placement.routing_mode.as_str(),
        entries,
    ))
}

/// Formats a mobile worker's [`DevicePowerTelemetryDto`] as a concise status string
/// (e.g. `"84%⚡ ethernet"` or `"31% unplugged wifi_24ghz [THERMAL THROTTLE]"`).
#[must_use]
pub fn format_peer_device_power(power: &DevicePowerTelemetryDto) -> String {
    use std::fmt::Write as _;

    let mut out = if power.is_charging {
        format!("{}%⚡", power.battery_percent)
    } else {
        format!("{}% unplugged", power.battery_percent)
    };
    if let Some(transport) = power
        .preferred_transport
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && let Err(err) = write!(out, " {transport}")
    {
        tracing::trace!(error = %err, "peer power transport format failed");
    }
    if power.thermal_throttling {
        out.push_str(" [THERMAL THROTTLE]");
    }
    out
}

/// Formats a [`ClusterStatusReport`] as a human-readable table (`L162.A.1`).
#[must_use]
pub fn format_cluster_status_table(report: &ClusterStatusReport) -> String {
    use std::fmt::Write as _;

    let mut header = format!(
        "Cluster Routing Mode: {} | Peers: {} total ({} healthy, {} unreachable)",
        report.routing_mode, report.total_peers, report.healthy_peers, report.unreachable_peers
    );
    if report.total_vram_total_mb > 0
        && let Err(err) = write!(
            header,
            " | VRAM: {}/{} MiB free",
            report.total_vram_free_mb, report.total_vram_total_mb
        )
    {
        tracing::debug!(error = %err, "cluster header VRAM format failed");
    }
    if (report.pipeline_covered_layers > 0 || report.standby_replica_count > 0)
        && let Err(err) = write!(
            header,
            " | Covered Layers: {} | Standbys: {}",
            report.pipeline_covered_layers, report.standby_replica_count
        )
    {
        tracing::debug!(error = %err, "cluster header coverage format failed");
    }
    let throttled_count = report
        .peers
        .iter()
        .filter(|peer| {
            peer.device_power
                .as_ref()
                .is_some_and(|pw| pw.thermal_throttling)
        })
        .count();
    if throttled_count > 0
        && let Err(err) = write!(header, " | Throttled: {throttled_count} [THERMAL THROTTLE]")
    {
        tracing::debug!(error = %err, "cluster header thermal format failed");
    }
    let mut lines = vec![header];
    if report.peers.is_empty() {
        lines.push(
            "No cluster peers configured. Pair a node with `flm pair \"flm-node://pair?...\"`."
                .to_owned(),
        );
        return lines.join("\n");
    }
    let any_device_power = report.peers.iter().any(|peer| peer.device_power.is_some());
    if any_device_power {
        lines.push(format!(
            "{:<14} {:<26} {:<16} {:<11} {:<8} {:<14} {:<18} {:<16} {:<10} POWER",
            "NAME",
            "URL",
            "ROLES",
            "STATUS",
            "RTT",
            "LAYERS",
            "MODEL",
            "VRAM (FREE/TOT)",
            "SESSIONS"
        ));
    } else {
        lines.push(format!(
            "{:<14} {:<26} {:<16} {:<11} {:<8} {:<14} {:<18} {:<16} {:<10}",
            "NAME",
            "URL",
            "ROLES",
            "STATUS",
            "RTT",
            "LAYERS",
            "MODEL",
            "VRAM (FREE/TOT)",
            "SESSIONS"
        ));
    }
    for peer in &report.peers {
        let roles_str = peer.roles.join(",");
        let latency_str = peer
            .latency_ms
            .map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1}ms"));
        let layers_str = match (&peer.served_layers, peer.is_standby) {
            (Some(range), true) => format!("{range} [sb]"),
            (Some(range), false) => range.clone(),
            (None, _) => "-".to_owned(),
        };
        let model_str = peer.model.as_deref().unwrap_or("-");
        let vram_str = match (peer.vram_free_mb, peer.vram_total_mb) {
            (Some(free), Some(tot)) => format!("{free}/{tot} MiB"),
            _ => "-".to_owned(),
        };
        let active_str = match (
            peer.active_sessions,
            peer.max_sessions,
            peer.active_requests,
            peer.queue_depth,
        ) {
            (Some(s), Some(cap), _, _) if cap > 0 => format!("{s}/{cap}"),
            (_, _, Some(act), Some(q)) => format!("{act} (q={q})"),
            (_, _, Some(act), None) => act.to_string(),
            _ => "-".to_owned(),
        };
        if any_device_power {
            let power_str = peer
                .device_power
                .as_ref()
                .map_or_else(|| "-".to_owned(), format_peer_device_power);
            lines.push(format!(
                "{:<14} {:<26} {:<16} {:<11} {:<8} {:<14} {:<18} {:<16} {:<10} {power_str}",
                peer.name,
                peer.url,
                roles_str,
                peer.reachability.as_str(),
                latency_str,
                layers_str,
                model_str,
                vram_str,
                active_str
            ));
        } else {
            lines.push(format!(
                "{:<14} {:<26} {:<16} {:<11} {:<8} {:<14} {:<18} {:<16} {:<10}",
                peer.name,
                peer.url,
                roles_str,
                peer.reachability.as_str(),
                latency_str,
                layers_str,
                model_str,
                vram_str,
                active_str
            ));
        }
        if let Some(ref err) = peer.error {
            lines.push(format!("  error: {err}"));
        }
    }
    lines.join("\n")
}

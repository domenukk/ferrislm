//! Cluster peer pool, live health/load/model probing, and bounded prefix-affinity tracker
//! (`docs/design/serve.md` §16.17.2, `L162.B.1`).
//!
//! Tracks paired `flm serve` peers (`[placement].peers`), probes their `/v1/models`,
//! `/v1/flm/capabilities`, and `/v1/flm/stats?stream=false` endpoints with `1`-hop loop
//! guards (`x-flm-hop: 1`), and maintains a bounded `PrefixAffinityMap` (`prefix_hash ->
//! (node_slug, Instant)`) for NVIDIA `PAIR`-style data-parallel request routing.

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, RwLock},
    time::{Duration, Instant},
};

use axum::{extract::State, response::Json};
use flm_config::placement::{ClusterPeerConfig, ClusterRoutingMode, PlacementConfig};
use serde::{Deserialize, Serialize};

use crate::{api::dto::ModelListResponse, names, state::AppState};

/// Maximum number of prefix-hash affinity entries retained in [`PrefixAffinityMap`] (`L162.B.1`).
pub const MAX_PREFIX_AFFINITY_ENTRIES: usize = 256;

/// Default time-to-live (`10 minutes`) for a prefix-affinity mapping in [`PrefixAffinityMap`] (`L162.B.1`).
pub const DEFAULT_PREFIX_AFFINITY_TTL: Duration = Duration::from_mins(10);

/// Default per-peer HTTP probe timeout (`2 seconds`) during [`ClusterPeerPool::refresh_peers`] (`L162.B.1`).
pub const DEFAULT_CLUSTER_PEER_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Canonical cluster node slug representing in-process execution on the local server (`"local"`).
pub const LOCAL_CLUSTER_NODE_SLUG: &str = "local";

/// Value stamped in the `x-flm-hop` loop-prevention header (`"1"`).
pub const FLM_HOP_ONE_VALUE: &str = "1";

/// Query suffix for one-shot JSON stats snapshot on `GET /v1/flm/stats?stream=false`.
const STATS_SNAPSHOT_QUERY_PATH: &str = "/v1/flm/stats?stream=false";

/// Bytes per mebibyte (`1 MiB = 1,048,576 bytes`) used when converting `vram_free_mb`.
const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Live health classification of a configured cluster peer (`L162.B.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterPeerHealthStatus {
    /// Peer responded cleanly to model/capability and live load probes.
    Healthy,
    /// Peer responded to model/capability discovery but failed live stats probing.
    Degraded,
    /// Peer failed to connect, timed out, or rejected probes.
    #[default]
    Unreachable,
}

impl ClusterPeerHealthStatus {
    /// Canonical lowercase status label (`"healthy"`, `"degraded"`, `"unreachable"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Degraded => "degraded",
            Self::Unreachable => "unreachable",
        }
    }

    /// Returns `true` when the peer is eligible to receive routed requests (`Healthy` or `Degraded`).
    #[must_use]
    pub const fn is_routable(self) -> bool {
        matches!(self, Self::Healthy | Self::Degraded)
    }
}

impl fmt::Display for ClusterPeerHealthStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Live probed state of a paired cluster peer (`L162.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterPeerLiveState {
    /// Static peer configuration (`name`, `url`, `token_ref`, `roles`).
    pub config: ClusterPeerConfig,
    /// Latest probed health status.
    pub status: ClusterPeerHealthStatus,
    /// Model identifiers hosted on this peer (`GET /v1/models`).
    pub hosted_models: Vec<String>,
    /// Active concurrent requests reported by this peer (`GET /v1/flm/stats?stream=false`).
    pub active_requests: usize,
    /// Pending prefill/decode queue depth reported by this peer.
    pub queue_depth: usize,
    /// Available device VRAM or unified memory in bytes (`GET /v1/flm/capabilities`).
    pub available_vram_bytes: u64,
    /// Latest decode throughput in tokens/sec reported by this peer.
    pub tokens_per_second: f64,
    /// Last transport or HTTP probe error message when `status != Healthy`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

impl ClusterPeerLiveState {
    /// Initializes an unprobed [`ClusterPeerLiveState`] from a [`ClusterPeerConfig`].
    #[must_use]
    pub const fn from_config(config: ClusterPeerConfig) -> Self {
        Self {
            config,
            status: ClusterPeerHealthStatus::Unreachable,
            hosted_models: Vec::new(),
            active_requests: 0,
            queue_depth: 0,
            available_vram_bytes: 0,
            tokens_per_second: 0.0,
            last_error: None,
        }
    }

    /// Returns the normalized peer slug (`self.config.name`).
    #[must_use]
    pub fn slug(&self) -> &str {
        &self.config.name
    }

    /// Returns combined in-flight and queued load (`active_requests + queue_depth`).
    #[must_use]
    pub const fn total_load(&self) -> usize {
        self.active_requests.saturating_add(self.queue_depth)
    }

    /// Returns `true` when this peer has the `request_routing` role enabled and is routable.
    #[must_use]
    pub const fn is_routing_candidate(&self) -> bool {
        self.config.roles.request_routing && self.status.is_routable()
    }

    /// Returns `true` when `model_id` is listed in `self.hosted_models` (matching `<model>:latest` against `<model>`).
    #[must_use]
    pub fn hosts_model(&self, model_id: &str) -> bool {
        let wanted = normalize_cluster_model_id(model_id);
        !wanted.is_empty()
            && self
                .hosted_models
                .iter()
                .any(|m| normalize_cluster_model_id(m) == wanted)
    }
}

/// Strips an optional `:latest` tag suffix after trimming whitespace so `<model>:latest` matches `<model>`.
#[must_use]
pub fn normalize_cluster_model_id(model_id: &str) -> &str {
    let trimmed = model_id.trim();
    trimmed.strip_suffix(names::TAG_LATEST).unwrap_or(trimmed)
}

/// Response payload for `GET /v1/flm/cluster/peers` (`L162.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterPeersResponse {
    /// Live status snapshots of all configured cluster peers.
    pub peers: Vec<ClusterPeerLiveState>,
    /// Active cluster routing mode (`auto`, `data_parallel_pair`, or `layer_range_pipeline`).
    pub routing_mode: ClusterRoutingMode,
    /// Current number of active requests executing on the local node.
    pub local_active_requests: usize,
    /// Model identifier hosted on the local node.
    pub local_model: String,
}

/// Bounded map from 64-bit FNV-1a prompt prefix hash to `(node_slug, Instant)` (`L162.B.1`).
#[derive(Debug, Clone)]
pub struct PrefixAffinityMap {
    entries: HashMap<u64, (String, Instant)>,
    max_entries: usize,
    ttl: Duration,
}

impl Default for PrefixAffinityMap {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixAffinityMap {
    /// Creates a new [`PrefixAffinityMap`] bounded to [`MAX_PREFIX_AFFINITY_ENTRIES`] and [`DEFAULT_PREFIX_AFFINITY_TTL`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity_and_ttl(MAX_PREFIX_AFFINITY_ENTRIES, DEFAULT_PREFIX_AFFINITY_TTL)
    }

    /// Creates a [`PrefixAffinityMap`] with custom capacity and entry TTL.
    #[must_use]
    pub fn with_capacity_and_ttl(max_entries: usize, ttl: Duration) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: HashMap::with_capacity(cap),
            max_entries: cap,
            ttl,
        }
    }

    fn evict_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        self.entries
            .retain(|_hash, (_slug, ts)| now.saturating_duration_since(*ts) < ttl);
    }

    /// Looks up the warm node slug recorded for `prefix_hash`, evicting expired entries first.
    #[must_use]
    pub fn lookup(&mut self, prefix_hash: u64) -> Option<String> {
        let now = Instant::now();
        self.evict_expired(now);
        self.entries
            .get(&prefix_hash)
            .map(|(slug, _ts)| slug.clone())
    }

    /// Records or refreshes the affinity mapping from `prefix_hash` to `node_slug`.
    pub fn record(&mut self, prefix_hash: u64, node_slug: impl Into<String>) {
        let now = Instant::now();
        self.evict_expired(now);
        if !self.entries.contains_key(&prefix_hash)
            && self.entries.len() >= self.max_entries
            && let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_k, (_slug, ts))| *ts)
                .map(|(k, _v)| *k)
        {
            self.entries.remove(&oldest_key);
        }
        self.entries.insert(prefix_hash, (node_slug.into(), now));
    }

    /// Removes all affinity mappings targeting `node_slug`.
    pub fn remove_node(&mut self, node_slug: &str) {
        self.entries.retain(|_hash, (slug, _ts)| slug != node_slug);
    }

    /// Returns the number of currently stored affinity entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the affinity map contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all stored prefix affinity entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[derive(Debug, Default, Deserialize)]
struct PeerDeviceCapabilitiesProbeDto {
    #[serde(default)]
    vram_free_mb: Option<u64>,
    #[serde(default)]
    available_vram_bytes: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct PeerCapabilitiesProbeDto {
    #[serde(default)]
    model: String,
    #[serde(default)]
    device: PeerDeviceCapabilitiesProbeDto,
    #[serde(default)]
    vram_free_mb: Option<u64>,
    #[serde(default)]
    available_vram_bytes: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct PeerStatsProbeDto {
    #[serde(default, alias = "active_sessions")]
    active_requests: usize,
    #[serde(default)]
    queue_depth: usize,
    #[serde(default)]
    tokens_per_second: f64,
}

/// Ensures the process-wide `rustls` ring `CryptoProvider` is installed before constructing a `reqwest::Client`.
pub fn ensure_rustls_crypto_provider() {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => {
            tracing::debug!("Installed rustls default ring crypto provider for cluster client");
        }
        Err(err) => {
            tracing::trace!(error = ?err, "rustls default crypto provider already installed");
        }
    }
}

/// Resolves the optional Bearer token configured on a [`ClusterPeerConfig`] (`env:VAR` or `keychain:KEY`).
#[must_use]
pub fn resolve_peer_bearer_token(peer: &ClusterPeerConfig) -> Option<String> {
    let secret_ref = peer.token_ref.as_ref()?;
    match secret_ref.resolve() {
        Ok(Some(tok)) => {
            let trimmed = tok.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Ok(None) => None,
        Err(err) => {
            tracing::warn!(
                peer = %peer.name,
                error = %err,
                "Failed resolving cluster peer token_ref"
            );
            None
        }
    }
}

fn build_probe_http_client(timeout: Duration) -> Result<reqwest::Client, String> {
    ensure_rustls_crypto_provider();
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(timeout)
        .build()
        .map_err(|err| {
            tracing::error!(error = %err, "Failed building timed cluster probe reqwest::Client");
            format!("failed building timed cluster probe HTTP client: {err}")
        })
}

/// Default TTL (`250ms`) for cached cluster peer probe results during high-QPS routing (`L162.B.1`).
pub const DEFAULT_CLUSTER_PEER_REFRESH_TTL: Duration = Duration::from_millis(250);

/// Base exponential backoff cooldown (`500ms`) applied after a peer fails probing or forwarding (`L177.B.1`).
pub const DEFAULT_CLUSTER_PEER_BASE_COOLDOWN: Duration = Duration::from_millis(500);

/// Maximum exponential backoff cooldown (`15s`) applied to a repeatedly failing peer (`L177.B.1`).
pub const MAX_CLUSTER_PEER_COOLDOWN: Duration = Duration::from_secs(15);

const MAX_BACKOFF_SHIFT_EXPONENT: u32 = 5;
const MSG_PEER_UNREACHABLE_DEFAULT: &str = "peer unreachable";
const MSG_PEER_COOLDOWN_SKIPPED: &str = "peer skipped during backoff cooldown";

/// Controls whether [`ClusterPeerPool::refresh_peers_with_mode`] respects per-peer failure cooldowns
/// or forces an immediate HTTP probe of all configured routing/worker peers (`L177.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefreshMode {
    /// Skip network probing for peers whose exponential backoff `cooldown_until` has not yet elapsed.
    RespectCooldown,
    /// Probe every configured routing/worker peer immediately regardless of active cooldown.
    ForceProbeAll,
}

#[derive(Debug, Clone, Copy, Default)]
struct PeerBackoffState {
    consecutive_failures: u32,
    cooldown_until: Option<Instant>,
}

#[derive(Debug)]
enum PeerProbeOutcome {
    NonRoutable(ClusterPeerLiveState),
    SkippedCooldown(ClusterPeerLiveState),
    Probed(ClusterPeerLiveState),
}

fn compute_peer_cooldown(base_cooldown: Duration, consecutive_failures: u32) -> Duration {
    let shift = consecutive_failures
        .saturating_sub(1)
        .min(MAX_BACKOFF_SHIFT_EXPONENT);
    let multiplier = 1_u32 << shift;
    base_cooldown
        .saturating_mul(multiplier)
        .min(MAX_CLUSTER_PEER_COOLDOWN)
}

/// Thread-safe cluster peer pool managing paired nodes, live telemetry snapshots, and prefix affinity (`L162.B.1`).
#[derive(Debug)]
pub struct ClusterPeerPool {
    routing_mode: RwLock<ClusterRoutingMode>,
    peers: RwLock<Vec<ClusterPeerLiveState>>,
    prefix_affinity: Mutex<PrefixAffinityMap>,
    peer_backoff: Mutex<HashMap<String, PeerBackoffState>>,
    last_refresh: Mutex<Option<Instant>>,
    refresh_singleflight: tokio::sync::Mutex<()>,
    refresh_ttl: Duration,
    base_cooldown: Duration,
    http_client: Result<reqwest::Client, String>,
    probe_timeout: Duration,
}

impl Default for ClusterPeerPool {
    fn default() -> Self {
        Self::new(ClusterRoutingMode::Auto, Vec::new())
    }
}

impl ClusterPeerPool {
    /// Creates a new [`ClusterPeerPool`] initialized with `routing_mode` and `peers`.
    #[must_use]
    pub fn new(routing_mode: ClusterRoutingMode, peers: Vec<ClusterPeerConfig>) -> Self {
        let initial_states = peers
            .into_iter()
            .map(ClusterPeerLiveState::from_config)
            .collect();
        let probe_timeout = DEFAULT_CLUSTER_PEER_PROBE_TIMEOUT;
        Self {
            routing_mode: RwLock::new(routing_mode),
            peers: RwLock::new(initial_states),
            prefix_affinity: Mutex::new(PrefixAffinityMap::new()),
            peer_backoff: Mutex::new(HashMap::new()),
            last_refresh: Mutex::new(None),
            refresh_singleflight: tokio::sync::Mutex::new(()),
            refresh_ttl: DEFAULT_CLUSTER_PEER_REFRESH_TTL,
            base_cooldown: DEFAULT_CLUSTER_PEER_BASE_COOLDOWN,
            http_client: build_probe_http_client(probe_timeout),
            probe_timeout,
        }
    }

    /// Creates a [`ClusterPeerPool`] from a [`PlacementConfig`].
    #[must_use]
    pub fn from_placement_config(placement: &PlacementConfig) -> Self {
        Self::new(placement.routing_mode, placement.peers.clone())
    }

    /// Overrides the per-peer HTTP probe timeout.
    #[must_use]
    pub fn with_probe_timeout(mut self, timeout: Duration) -> Self {
        self.probe_timeout = timeout;
        self.http_client = build_probe_http_client(timeout);
        self
    }

    /// Overrides the peer probe cache TTL used by [`Self::refresh_peers_cached`].
    #[must_use]
    pub const fn with_refresh_ttl(mut self, ttl: Duration) -> Self {
        self.refresh_ttl = ttl;
        self
    }

    /// Overrides the base exponential backoff cooldown applied to unreachable peers (`L177.B.1`).
    #[must_use]
    pub const fn with_base_cooldown(mut self, base_cooldown: Duration) -> Self {
        self.base_cooldown = base_cooldown;
        self
    }

    /// Returns the number of consecutive failures recorded for `slug` (`L177.B.1`).
    #[must_use]
    pub fn peer_consecutive_failures(&self, slug: &str) -> u32 {
        let guard = match self.peer_backoff.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(slug).map_or(0, |st| st.consecutive_failures)
    }

    /// Returns `true` if `slug` currently has an active backoff `cooldown_until > Instant::now()` (`L177.B.1`).
    #[must_use]
    pub fn is_peer_in_cooldown(&self, slug: &str) -> bool {
        self.is_peer_cooled_down_at(slug, Instant::now())
    }

    fn is_peer_cooled_down_at(&self, slug: &str, now: Instant) -> bool {
        let guard = match self.peer_backoff.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .get(slug)
            .and_then(|st| st.cooldown_until)
            .is_some_and(|until| until > now)
    }

    fn record_peer_failure(&self, slug: &str) {
        let now = Instant::now();
        let mut guard = match self.peer_backoff.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        {
            let entry = guard.entry(slug.to_owned()).or_default();
            entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
            let delay = compute_peer_cooldown(self.base_cooldown, entry.consecutive_failures);
            entry.cooldown_until = Some(now + delay);
        }
        drop(guard);
    }

    fn clear_peer_backoff(&self, slug: &str) {
        let mut guard = match self.peer_backoff.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.remove(slug);
    }

    fn clear_all_peer_backoffs(&self) {
        let mut guard = match self.peer_backoff.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clear();
    }

    /// Returns the active [`ClusterRoutingMode`].
    #[must_use]
    pub fn routing_mode(&self) -> ClusterRoutingMode {
        match self.routing_mode.read() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Updates the active [`ClusterRoutingMode`].
    pub fn set_routing_mode(&self, mode: ClusterRoutingMode) {
        let mut guard = match self.routing_mode.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = mode;
    }

    /// Returns `true` if at least one peer is configured in the pool.
    #[must_use]
    pub fn has_peers(&self) -> bool {
        match self.peers.read() {
            Ok(guard) => !guard.is_empty(),
            Err(poisoned) => !poisoned.into_inner().is_empty(),
        }
    }

    /// Returns `true` if at least one configured peer has `roles.request_routing` enabled.
    #[must_use]
    pub fn has_routing_peers(&self) -> bool {
        match self.peers.read() {
            Ok(guard) => guard.iter().any(|p| p.config.roles.request_routing),
            Err(poisoned) => poisoned
                .into_inner()
                .iter()
                .any(|p| p.config.roles.request_routing),
        }
    }

    /// Returns `true` if `candidate_url` matches the origin (`scheme`, `host`, `port`) of any configured peer.
    #[must_use]
    pub fn is_configured_peer_endpoint(&self, candidate_url: &str) -> bool {
        let Some(wanted) = crate::cluster_tls::canonical_peer_origin(candidate_url) else {
            return false;
        };
        let guard = match self.peers.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().any(|p| {
            crate::cluster_tls::canonical_peer_origin(&p.config.url) == Some(wanted.clone())
        })
    }

    /// Returns a snapshot of the current [`ClusterPeerLiveState`] entries without network probing.
    #[must_use]
    pub fn peers_snapshot(&self) -> Vec<ClusterPeerLiveState> {
        match self.peers.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Invalidates the cached peer refresh timestamp so the next [`Self::refresh_peers_cached`] probes immediately.
    pub fn invalidate_refresh_cache(&self) {
        let mut guard = match self.last_refresh.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = None;
    }

    /// Marks a peer as [`ClusterPeerHealthStatus::Unreachable`] immediately upon transport failure,
    /// applies per-peer exponential backoff cooldown, and purges its prefix affinity entries
    /// without invalidating healthy peers' cached refresh state (`L162.B.2`, `L177.B.1`).
    pub fn mark_peer_unreachable(&self, slug: &str, error_msg: impl Into<String>) {
        let raw_err = error_msg.into();
        let err_str = if raw_err.trim().is_empty() {
            MSG_PEER_UNREACHABLE_DEFAULT.to_owned()
        } else {
            raw_err
        };
        {
            let mut guard = match self.peers.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for peer in guard.iter_mut() {
                if peer.slug() == slug || peer.config.name == slug {
                    peer.status = ClusterPeerHealthStatus::Unreachable;
                    peer.active_requests = 0;
                    peer.queue_depth = 0;
                    peer.last_error = Some(err_str.clone());
                }
            }
        }
        self.record_peer_failure(slug);
        {
            let mut aff = match self.prefix_affinity.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            aff.remove_node(slug);
        }
    }

    /// Replaces the configured peer list, preserving live state for peers whose `name` and `url` match
    /// and clearing failure cooldowns so updated peers can be probed immediately.
    pub fn set_peers(&self, peers: Vec<ClusterPeerConfig>) {
        let mut guard = match self.peers.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut next = Vec::with_capacity(peers.len());
        for cfg in peers {
            if let Some(existing) = guard
                .iter()
                .find(|p| p.config.name == cfg.name && p.config.url == cfg.url)
            {
                let mut preserved = existing.clone();
                preserved.config = cfg;
                next.push(preserved);
            } else {
                next.push(ClusterPeerLiveState::from_config(cfg));
            }
        }
        *guard = next;
        drop(guard);
        self.clear_all_peer_backoffs();
        self.invalidate_refresh_cache();
    }

    /// Inserts or updates a single [`ClusterPeerConfig`] by `name` and clears its failure cooldown.
    pub fn upsert_peer(&self, peer: ClusterPeerConfig) {
        let peer_name = peer.name.clone();
        let mut guard = match self.peers.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(slot) = guard.iter_mut().find(|p| p.config.name == peer.name) {
            if slot.config.url == peer.url {
                slot.config = peer;
            } else {
                *slot = ClusterPeerLiveState::from_config(peer);
            }
        } else {
            guard.push(ClusterPeerLiveState::from_config(peer));
        }
        drop(guard);
        self.clear_peer_backoff(&peer_name);
        self.invalidate_refresh_cache();
    }

    /// Removes a peer by `name` and purges any prefix affinity or backoff entries targeting it.
    pub fn remove_peer(&self, name: &str) -> bool {
        let removed = {
            let mut guard = match self.peers.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let before = guard.len();
            guard.retain(|p| p.config.name != name);
            guard.len() < before
        };
        if removed {
            let mut aff = match self.prefix_affinity.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            aff.remove_node(name);
            drop(aff);
            self.clear_peer_backoff(name);
            self.invalidate_refresh_cache();
        }
        removed
    }

    /// Looks up the warm node slug for `prefix_hash` in the bounded [`PrefixAffinityMap`].
    #[must_use]
    pub fn lookup_prefix_affinity(&self, prefix_hash: u64) -> Option<String> {
        let mut guard = match self.prefix_affinity.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.lookup(prefix_hash)
    }

    /// Records a warm node slug (`"local"` or peer slug) for `prefix_hash` in [`PrefixAffinityMap`].
    pub fn record_prefix_affinity(&self, prefix_hash: u64, node_slug: impl Into<String>) {
        let mut guard = match self.prefix_affinity.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.record(prefix_hash, node_slug);
    }

    /// Clears all entries in the [`PrefixAffinityMap`].
    pub fn clear_prefix_affinity(&self) {
        let mut guard = match self.prefix_affinity.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clear();
    }

    /// Returns the current number of entries in the [`PrefixAffinityMap`].
    #[must_use]
    pub fn prefix_affinity_len(&self) -> usize {
        let guard = match self.prefix_affinity.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.len()
    }

    fn cached_snapshot_if_fresh(&self) -> Option<Vec<ClusterPeerLiveState>> {
        let is_fresh = {
            let ts_guard = match self.last_refresh.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            ts_guard.is_some_and(|ts| ts.elapsed() < self.refresh_ttl)
        };
        if !is_fresh {
            return None;
        }
        let snap = self.peers_snapshot();
        let all_probed = snap.iter().all(|p| {
            (!p.config.roles.request_routing && !p.config.roles.layer_range_worker)
                || p.status != ClusterPeerHealthStatus::Unreachable
                || p.last_error.is_some()
        });
        all_probed.then_some(snap)
    }

    /// Returns cached peer state if refreshed within `self.refresh_ttl` and all routing peers have
    /// been probed at least once; otherwise runs a singleflight [`Self::refresh_peers_with_mode`]
    /// (`RefreshMode::RespectCooldown`, `L177.B.1`).
    pub async fn refresh_peers_cached(&self) -> Vec<ClusterPeerLiveState> {
        if let Some(snap) = self.cached_snapshot_if_fresh() {
            return snap;
        }
        let singleflight_guard = self.refresh_singleflight.lock().await;
        if let Some(snap) = self.cached_snapshot_if_fresh() {
            drop(singleflight_guard);
            return snap;
        }
        let refreshed = self
            .refresh_peers_with_mode(RefreshMode::RespectCooldown)
            .await;
        drop(singleflight_guard);
        refreshed
    }

    /// Probes configured routing/pipeline peers concurrently while respecting per-peer exponential
    /// backoff cooldowns (`RefreshMode::RespectCooldown`, `L177.B.1`).
    pub async fn refresh_peers(&self) -> Vec<ClusterPeerLiveState> {
        self.refresh_peers_with_mode(RefreshMode::RespectCooldown)
            .await
    }

    /// Probes configured routing/pipeline peers concurrently according to `mode` (`GET /v1/models`,
    /// `GET /v1/flm/capabilities`, `GET /v1/flm/stats?stream=false`), updates live pool state, and
    /// returns the refreshed snapshot (`L162.B.1`, `L177.B.1`).
    pub async fn refresh_peers_with_mode(&self, mode: RefreshMode) -> Vec<ClusterPeerLiveState> {
        let current_peers = self.peers_snapshot();
        if current_peers.is_empty() {
            return Vec::new();
        }

        let now = Instant::now();
        let client = match self.http_client.as_ref() {
            Ok(c) => c,
            Err(init_err) => {
                let failed: Vec<ClusterPeerLiveState> = current_peers
                    .into_iter()
                    .map(|mut peer_state| {
                        if peer_state.config.roles.request_routing
                            || peer_state.config.roles.layer_range_worker
                        {
                            peer_state.status = ClusterPeerHealthStatus::Unreachable;
                            peer_state.active_requests = 0;
                            peer_state.queue_depth = 0;
                            peer_state.last_error = Some(init_err.clone());
                            self.record_peer_failure(&peer_state.config.name);
                        }
                        peer_state
                    })
                    .collect();
                {
                    let mut guard = match self.peers.write() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard.clone_from(&failed);
                }
                {
                    let mut ts_guard = match self.last_refresh.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    *ts_guard = Some(Instant::now());
                }
                return failed;
            }
        };
        let probe_timeout = self.probe_timeout;
        let probe_futures = current_peers.into_iter().map(|mut peer_state| async move {
            if !peer_state.config.roles.request_routing
                && !peer_state.config.roles.layer_range_worker
            {
                return PeerProbeOutcome::NonRoutable(ClusterPeerLiveState::from_config(
                    peer_state.config,
                ));
            }
            if mode == RefreshMode::RespectCooldown
                && self.is_peer_cooled_down_at(peer_state.slug(), now)
            {
                peer_state.status = ClusterPeerHealthStatus::Unreachable;
                peer_state.active_requests = 0;
                peer_state.queue_depth = 0;
                if peer_state.last_error.is_none() {
                    peer_state.last_error = Some(MSG_PEER_COOLDOWN_SKIPPED.to_owned());
                }
                return PeerProbeOutcome::SkippedCooldown(peer_state);
            }
            PeerProbeOutcome::Probed(
                probe_single_cluster_peer(client, probe_timeout, peer_state.config).await,
            )
        });

        let outcomes = futures::future::join_all(probe_futures).await;
        let mut updated = Vec::with_capacity(outcomes.len());
        for outcome in outcomes {
            match outcome {
                PeerProbeOutcome::NonRoutable(state) | PeerProbeOutcome::SkippedCooldown(state) => {
                    updated.push(state);
                }
                PeerProbeOutcome::Probed(live) => {
                    if live.status == ClusterPeerHealthStatus::Unreachable {
                        self.record_peer_failure(&live.config.name);
                        let mut aff = match self.prefix_affinity.lock() {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        aff.remove_node(&live.config.name);
                    } else {
                        self.clear_peer_backoff(&live.config.name);
                    }
                    updated.push(live);
                }
            }
        }

        {
            let mut guard = match self.peers.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone_from(&updated);
        }
        {
            let mut ts_guard = match self.last_refresh.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *ts_guard = Some(Instant::now());
        }
        updated
    }
}

fn attach_probe_headers(
    mut req: reqwest::RequestBuilder,
    bearer_token: Option<&str>,
) -> reqwest::RequestBuilder {
    req = req.header(names::HEADER_FLM_HOP, FLM_HOP_ONE_VALUE);
    if let Some(tok) = bearer_token {
        req = req.header(
            names::HEADER_AUTHORIZATION,
            format!("{}{tok}", names::HEADER_BEARER_PREFIX),
        );
    }
    req
}

async fn probe_peer_models(
    client: &reqwest::Client,
    models_url: &str,
    token_ref: Option<&str>,
) -> Result<Vec<String>, String> {
    let resp = attach_probe_headers(client.get(models_url), token_ref)
        .send()
        .await
        .map_err(|err| format!("GET {models_url} failed: {err}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {models_url} returned HTTP {}", resp.status()));
    }
    let list = resp
        .json::<ModelListResponse>()
        .await
        .map_err(|err| format!("GET {models_url} decode error: {err}"))?;
    let mut models = Vec::new();
    for entry in list.data {
        let trimmed = entry.id.trim();
        if !trimmed.is_empty() && !models.iter().any(|m| m == trimmed) {
            models.push(trimmed.to_owned());
        }
    }
    Ok(models)
}

async fn probe_peer_capabilities(
    client: &reqwest::Client,
    caps_url: &str,
    token_ref: Option<&str>,
) -> Result<(Option<String>, u64), String> {
    let resp = attach_probe_headers(client.get(caps_url), token_ref)
        .send()
        .await
        .map_err(|err| format!("GET {caps_url} failed: {err}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {caps_url} returned HTTP {}", resp.status()));
    }
    let caps = resp
        .json::<PeerCapabilitiesProbeDto>()
        .await
        .map_err(|err| format!("GET {caps_url} decode error: {err}"))?;
    let cap_model = {
        let trimmed = caps.model.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };
    let resolved_vram = caps
        .available_vram_bytes
        .or(caps.device.available_vram_bytes)
        .or_else(|| {
            caps.vram_free_mb
                .or(caps.device.vram_free_mb)
                .map(|mb| mb.saturating_mul(BYTES_PER_MIB))
        })
        .unwrap_or(0);
    Ok((cap_model, resolved_vram))
}

async fn probe_peer_stats(
    client: &reqwest::Client,
    stats_url: &str,
    token_ref: Option<&str>,
) -> Result<PeerStatsProbeDto, String> {
    let resp = attach_probe_headers(client.get(stats_url), token_ref)
        .send()
        .await
        .map_err(|err| format!("GET {stats_url} failed: {err}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {stats_url} returned HTTP {}", resp.status()));
    }
    resp.json::<PeerStatsProbeDto>()
        .await
        .map_err(|err| format!("GET {stats_url} decode error: {err}"))
}

async fn probe_single_cluster_peer(
    default_client: &reqwest::Client,
    probe_timeout: Duration,
    config: ClusterPeerConfig,
) -> ClusterPeerLiveState {
    let token = resolve_peer_bearer_token(&config);
    let token_ref = token.as_deref();
    if let Err(err) = crate::cluster_tls::validate_cluster_peer_transport(
        &config.url,
        config.tls_cert_fp.as_deref(),
        token_ref.is_some(),
    ) {
        let mut failed = ClusterPeerLiveState::from_config(config);
        failed.status = ClusterPeerHealthStatus::Unreachable;
        failed.last_error = Some(err);
        return failed;
    }
    let pinned_client_holder: Option<reqwest::Client> = match config.tls_cert_fp.as_deref() {
        Some(fp) => match crate::cluster_tls::build_pinned_peer_http_client(
            fp,
            probe_timeout,
            Some(probe_timeout),
        ) {
            Ok(c) => Some(c),
            Err(err) => {
                let mut failed = ClusterPeerLiveState::from_config(config);
                failed.status = ClusterPeerHealthStatus::Unreachable;
                failed.last_error = Some(err);
                return failed;
            }
        },
        None => None,
    };
    let client = pinned_client_holder.as_ref().unwrap_or(default_client);
    let base = config.url.trim_end_matches('/');

    let models_url = format!("{base}{}", names::PATH_V1_MODELS);
    let caps_url = format!("{base}{}", names::PATH_V1_FLM_CAPABILITIES);
    let (models_res, caps_res) = tokio::join!(
        probe_peer_models(client, &models_url, token_ref),
        probe_peer_capabilities(client, &caps_url, token_ref),
    );

    let mut hosted_models = Vec::new();
    let mut first_error: Option<String> = None;
    let models_ok = match models_res {
        Ok(models) => {
            hosted_models = models;
            true
        }
        Err(err) => {
            first_error = Some(err);
            false
        }
    };

    let mut available_vram_bytes = 0_u64;
    let caps_ok = match caps_res {
        Ok((maybe_model, vram)) => {
            if let Some(cap_model) = maybe_model
                && !hosted_models.iter().any(|m| m == &cap_model)
            {
                hosted_models.push(cap_model);
            }
            available_vram_bytes = vram;
            true
        }
        Err(err) => {
            if first_error.is_none() {
                first_error = Some(err);
            }
            false
        }
    };

    if !models_ok && !caps_ok {
        return ClusterPeerLiveState {
            config,
            status: ClusterPeerHealthStatus::Unreachable,
            hosted_models,
            active_requests: 0,
            queue_depth: 0,
            available_vram_bytes: 0,
            tokens_per_second: 0.0,
            last_error: first_error.or_else(|| Some(MSG_PEER_UNREACHABLE_DEFAULT.to_owned())),
        };
    }

    let stats_url = format!("{base}{STATS_SNAPSHOT_QUERY_PATH}");
    let (stats_ok, active_requests, queue_depth, tokens_per_second) =
        match probe_peer_stats(client, &stats_url, token_ref).await {
            Ok(stats) => (
                true,
                stats.active_requests,
                stats.queue_depth,
                stats.tokens_per_second,
            ),
            Err(err) => {
                if first_error.is_none() {
                    first_error = Some(err);
                }
                (false, 0, 0, 0.0)
            }
        };

    let status = if models_ok && stats_ok {
        ClusterPeerHealthStatus::Healthy
    } else {
        ClusterPeerHealthStatus::Degraded
    };
    let last_error = if status == ClusterPeerHealthStatus::Healthy {
        None
    } else {
        first_error
    };

    ClusterPeerLiveState {
        config,
        status,
        hosted_models,
        active_requests,
        queue_depth,
        available_vram_bytes,
        tokens_per_second,
        last_error,
    }
}

/// Handle `GET /v1/flm/cluster/peers` requests (`L162.B.1`, `L177.B.1`).
pub async fn handle_cluster_peers(
    State(state): State<Arc<AppState>>,
) -> Json<ClusterPeersResponse> {
    let peers = state
        .cluster_pool
        .refresh_peers_with_mode(RefreshMode::ForceProbeAll)
        .await;
    Json(ClusterPeersResponse {
        peers,
        routing_mode: state.cluster_pool.routing_mode(),
        local_active_requests: state.active_requests_count(),
        local_model: state.backend.model_name().to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use flm_config::placement::ClusterPeerRoles;

    use super::*;

    #[test]
    fn test_prefix_affinity_map_lookup_eviction_and_remove_node() {
        let mut map = PrefixAffinityMap::with_capacity_and_ttl(2, Duration::from_mins(1));
        assert!(map.is_empty());

        map.record(101, "node-a");
        map.record(202, "node-b");
        assert_eq!(map.len(), 2);
        assert_eq!(map.lookup(101).as_deref(), Some("node-a"));
        assert_eq!(map.lookup(202).as_deref(), Some("node-b"));

        // Recording a 3rd distinct key evicts the oldest entry
        map.record(303, "node-c");
        assert_eq!(map.len(), 2);
        assert_eq!(map.lookup(303).as_deref(), Some("node-c"));

        // Removing a node purges its affinity entries
        map.remove_node("node-c");
        assert!(map.lookup(303).is_none());
    }

    #[test]
    fn test_prefix_affinity_map_ttl_expiry() {
        let mut map = PrefixAffinityMap::with_capacity_and_ttl(4, Duration::ZERO);
        map.record(999, "node-expired");
        assert!(map.lookup(999).is_none());
        assert!(map.is_empty());
    }

    #[test]
    fn test_cluster_peer_pool_crud_and_routing_mode() {
        let peer_a = ClusterPeerConfig {
            name: "node-a".to_owned(),
            url: "http://127.0.0.1:19001".to_owned(),
            token_ref: None,
            tls_cert_fp: None,
            roles: ClusterPeerRoles::all(),
            layer_range: None,
        };
        let pool = ClusterPeerPool::new(ClusterRoutingMode::Auto, vec![peer_a]);
        assert!(pool.has_peers());
        assert!(pool.has_routing_peers());
        assert_eq!(pool.routing_mode(), ClusterRoutingMode::Auto);

        pool.set_routing_mode(ClusterRoutingMode::DataParallelPair);
        assert_eq!(pool.routing_mode(), ClusterRoutingMode::DataParallelPair);

        pool.record_prefix_affinity(42, "node-a");
        assert_eq!(pool.lookup_prefix_affinity(42).as_deref(), Some("node-a"));

        assert!(pool.remove_peer("node-a"));
        assert!(!pool.has_peers());
        assert!(pool.lookup_prefix_affinity(42).is_none());
    }
}

//! Builds the head-side [`LayerRangePipeline`] from the `[placement]` configuration section
//! (`L148.B.1`, `docs/design/llama_cpp_parity.md` §2.7).
//!
//! Every `[placement] remote = [{ url, layers = "a..b" }]` entry becomes one
//! [`RemoteLayerRangeDevice`]; layers not claimed by any peer are executed in-process by a
//! [`LocalLayerRangeExecutor`]. The resulting [`DevicePlacementPlan`] tiles `0..num_layers`
//! contiguously in ascending layer order, so remote ranges enter the decode path exactly where
//! the model would otherwise run them locally.

use std::{sync::Arc, time::Duration};

use flm_common::policy::ExecutionPolicy;
use flm_config::{
    error::ConfigError,
    placement::{
        ClusterRoutingMode, DEFAULT_MAX_WORKER_SESSIONS, LayerRangeSpec,
        PLACEMENT_REMOTE_LAYERS_KEY, PlacementConfig, RemoteLayerRangePeerConfig,
        WireActivationDType, validate_peer_url,
    },
    secrets::SecretRef,
};
use flm_engine::{
    Model,
    device::{
        ActivationDType, DevicePlacementPlan, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor, SplitMode,
    },
};
use thiserror::Error;

use crate::{
    failover_layer_range::FailoverLayerRangeDevice,
    remote_layer_range::{RemoteLayerRangeDevice, RemoteLayerRangeError, RemotePeerAuth},
    ring_stream::{BinaryRingTelemetry, DirectReturnEndpoint},
};

/// Usable VRAM capacity and connection metadata for a remote cluster peer (`L162.C.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterNodeCapacity {
    /// Base URL of the remote peer (e.g. `"http://192.168.1.42:8080"`).
    pub url: String,
    /// Usable VRAM/memory budget in bytes on this peer.
    pub usable_vram_bytes: u64,
    /// Optional bearer token reference (`env:VAR` or `keychain:KEY`).
    pub token_ref: Option<SecretRef>,
}

/// Typed failure while turning `[placement]` into an executable pipeline.
#[derive(Debug, Error)]
pub enum LayerRangePlacementError {
    /// `[placement].remote` is empty, so there is no remote range to place.
    #[error("[placement].remote declares no peers; nothing to place remotely")]
    NoRemotePeers,
    /// The model has fewer layers than required to split across the head node and active peers.
    #[error(
        "cluster layer split requires at least {min_required} layers for head + peers, but model has {num_layers} layers"
    )]
    InsufficientLayers {
        /// Layer count of the model.
        num_layers: usize,
        /// Minimum required layers (`1` local + `1` per active peer).
        min_required: usize,
    },
    /// All peer VRAM budgets are zero.
    #[error("cluster layer split requires positive usable VRAM on at least one remote peer")]
    ZeroClusterVram,
    /// A peer configuration entry failed URL or range validation.
    #[error("invalid cluster peer configuration: {source}")]
    InvalidPeerConfig {
        /// Underlying config validation error.
        #[source]
        source: ConfigError,
    },
    /// A peer claims layers outside the loaded model.
    #[error(
        "layer-range peer {url} claims layers [{start}, {end}) but the model has {num_layers} layers"
    )]
    PeerRangeOutOfBounds {
        /// Peer base URL.
        url: String,
        /// Claimed start layer.
        start: usize,
        /// Claimed end layer (exclusive).
        end: usize,
        /// Layer count of the loaded model.
        num_layers: usize,
    },
    /// The peer's `token_ref` resolved to no value (unset variable / missing keychain entry).
    #[error("layer-range peer {url} token_ref '{token_ref}' resolved to no value")]
    PeerTokenUnresolved {
        /// Peer base URL.
        url: String,
        /// The secret reference as written in `agent.toml`.
        token_ref: String,
    },
    /// Resolving the peer's `token_ref` failed.
    #[error("layer-range peer {url} token_ref could not be resolved: {source}")]
    PeerTokenResolve {
        /// Peer base URL.
        url: String,
        /// Underlying secret-store error.
        #[source]
        source: ConfigError,
    },
    /// Building the remote device failed.
    #[error(transparent)]
    Remote(#[from] RemoteLayerRangeError),
    /// Building a local executor or the pipeline failed.
    #[error(transparent)]
    Engine(#[from] flm_common::Error),
}

impl From<LayerRangePlacementError> for flm_common::Error {
    fn from(err: LayerRangePlacementError) -> Self {
        match err {
            LayerRangePlacementError::Remote(inner) => inner.into(),
            LayerRangePlacementError::Engine(inner) => inner,
            LayerRangePlacementError::NoRemotePeers
            | LayerRangePlacementError::InsufficientLayers { .. }
            | LayerRangePlacementError::ZeroClusterVram
            | LayerRangePlacementError::InvalidPeerConfig { .. }
            | LayerRangePlacementError::PeerRangeOutOfBounds { .. }
            | LayerRangePlacementError::PeerTokenUnresolved { .. }
            | LayerRangePlacementError::PeerTokenResolve { .. } => Self::Config(err.to_string()),
        }
    }
}

/// Number of transformer layers `[placement].remote` (or pipeline-enabled `[[placement.peers]]`)
/// moves off this host; feeds `FitTarget::remote_layers` so remote ranges count as zero local
/// resident bytes.
#[must_use]
pub fn remote_layer_count(placement: &PlacementConfig) -> usize {
    placement
        .effective_remote_layer_range_peers()
        .iter()
        .fold(0usize, |acc, peer| acc.saturating_add(peer.layers.len()))
}

/// Solves a proportional contiguous layer split across the local head node (`local_vram_bytes`)
/// and `peers` (`L162.C.3`).
///
/// Guarantees at least `1` local layer (`0..local_end`, `local_end >= 1`) on the head node so
/// embedding and local layers have a valid anchor, and assigns contiguous non-empty
/// [`LayerRangeSpec`]s to each participating peer in order, tiling `0..num_layers` with
/// `end == num_layers` on the last peer.
///
/// # Errors
/// Returns [`LayerRangePlacementError::NoRemotePeers`] if `peers` is empty,
/// [`LayerRangePlacementError::InvalidPeerConfig`] if any peer URL is invalid,
/// [`LayerRangePlacementError::ZeroClusterVram`] if no peer has `usable_vram_bytes > 0`, or
/// [`LayerRangePlacementError::InsufficientLayers`] if `num_layers` is too small to allocate at
/// least one layer to the head and each active peer.
pub fn solve_cluster_layer_split(
    num_layers: usize,
    local_vram_bytes: u64,
    peers: &[ClusterNodeCapacity],
) -> Result<PlacementConfig, LayerRangePlacementError> {
    if peers.is_empty() {
        return Err(LayerRangePlacementError::NoRemotePeers);
    }
    let mut active_peers: Vec<&ClusterNodeCapacity> = Vec::with_capacity(peers.len());
    for peer in peers {
        validate_peer_url(&peer.url)
            .map_err(|source| LayerRangePlacementError::InvalidPeerConfig { source })?;
        if peer.usable_vram_bytes > 0 {
            active_peers.push(peer);
        }
    }
    if active_peers.is_empty() {
        return Err(LayerRangePlacementError::ZeroClusterVram);
    }
    let node_count = active_peers.len().saturating_add(1);
    if num_layers < node_count {
        return Err(LayerRangePlacementError::InsufficientLayers {
            num_layers,
            min_required: node_count,
        });
    }

    let mut budgets: Vec<u128> = Vec::with_capacity(node_count);
    budgets.push(u128::from(local_vram_bytes));
    for peer in &active_peers {
        budgets.push(u128::from(peer.usable_vram_bytes));
    }
    let total_vram: u128 = budgets.iter().copied().sum();
    if total_vram == 0 {
        return Err(LayerRangePlacementError::ZeroClusterVram);
    }

    let num_layers_u128 = u128::try_from(num_layers).map_err(|e| {
        LayerRangePlacementError::Engine(flm_common::Error::Config(format!(
            "num_layers overflow: {e}"
        )))
    })?;
    let half_total = total_vram.div_euclid(2);

    let mut boundaries: Vec<usize> = Vec::with_capacity(node_count.saturating_add(1));
    boundaries.push(0);
    let mut cum_vram = 0_u128;
    let mut prev_end = 0usize;

    for (node_idx, &budget) in budgets.iter().enumerate() {
        cum_vram = cum_vram.saturating_add(budget);
        let boundary_idx = node_idx.saturating_add(1);
        let end = if boundary_idx == node_count {
            num_layers
        } else {
            let scaled = cum_vram
                .saturating_mul(num_layers_u128)
                .saturating_add(half_total)
                .div_euclid(total_vram);
            let ideal_end = usize::try_from(scaled).unwrap_or(num_layers);
            let min_end = prev_end.saturating_add(1);
            let remaining_nodes = node_count.saturating_sub(boundary_idx);
            let max_end = num_layers.saturating_sub(remaining_nodes);
            ideal_end.clamp(min_end, max_end)
        };
        boundaries.push(end);
        prev_end = end;
    }

    let mut remote: Vec<RemoteLayerRangePeerConfig> = Vec::with_capacity(active_peers.len());
    for (peer_idx, peer) in active_peers.iter().enumerate() {
        let start = boundaries
            .get(peer_idx.saturating_add(1))
            .copied()
            .ok_or_else(|| {
                LayerRangePlacementError::Engine(flm_common::Error::Config(
                    "missing start boundary for peer".to_owned(),
                ))
            })?;
        let end = boundaries
            .get(peer_idx.saturating_add(2))
            .copied()
            .ok_or_else(|| {
                LayerRangePlacementError::Engine(flm_common::Error::Config(
                    "missing end boundary for peer".to_owned(),
                ))
            })?;
        remote.push(RemoteLayerRangePeerConfig {
            url: peer.url.clone(),
            layers: LayerRangeSpec { start, end },
            token_ref: peer.token_ref.clone(),
        });
    }

    let config = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        remote,
        ..PlacementConfig::default()
    };
    config
        .validate()
        .map_err(|source| LayerRangePlacementError::InvalidPeerConfig { source })?;
    Ok(config)
}

/// Solves a proportional VRAM layer split across `local_vram_bytes` and `peers` via
/// [`solve_cluster_layer_split`] and builds the executable [`LayerRangePipeline`] (`L162.C.3`).
///
/// # Errors
/// Propagates any error from [`solve_cluster_layer_split`] or [`build_layer_range_pipeline`].
pub fn build_auto_split_layer_range_pipeline(
    model: Arc<Model>,
    policy: &ExecutionPolicy,
    local_vram_bytes: u64,
    peers: &[ClusterNodeCapacity],
    dtype: ActivationDType,
) -> Result<(PlacementConfig, LayerRangePipeline), LayerRangePlacementError> {
    let placement = solve_cluster_layer_split(model.layers.len(), local_vram_bytes, peers)?;
    let pipeline = build_layer_range_pipeline(model, policy, &placement, dtype)?;
    Ok((placement, pipeline))
}

/// Resolves the credential presented to `peer`: `token_ref` absent → [`RemotePeerAuth::None`];
/// present but resolving to nothing → error (never silent anonymity).
///
/// # Errors
/// Returns [`LayerRangePlacementError::PeerTokenResolve`] or
/// [`LayerRangePlacementError::PeerTokenUnresolved`].
pub fn resolve_peer_auth(
    peer: &RemoteLayerRangePeerConfig,
) -> Result<RemotePeerAuth, LayerRangePlacementError> {
    let Some(token_ref) = &peer.token_ref else {
        return Ok(RemotePeerAuth::None);
    };
    let resolved =
        token_ref
            .resolve()
            .map_err(|source| LayerRangePlacementError::PeerTokenResolve {
                url: peer.url.clone(),
                source,
            })?;
    match resolved {
        Some(token) => Ok(RemotePeerAuth::Bearer(token)),
        None => Err(LayerRangePlacementError::PeerTokenUnresolved {
            url: peer.url.clone(),
            token_ref: token_ref.to_string(),
        }),
    }
}

/// Resolves a configured [`WireActivationDType`] into the concrete engine [`ActivationDType`]
/// for a pipeline containing `remote_hops` remote stages (`bf16` for `1..=8`, `q8_0` for `>= 9`).
#[must_use]
pub const fn resolve_wire_activation_dtype(
    dtype: WireActivationDType,
    remote_hops: usize,
) -> ActivationDType {
    match dtype.resolve_for_hop_count(remote_hops) {
        WireActivationDType::Auto | WireActivationDType::F32 => ActivationDType::F32,
        WireActivationDType::Bf16 => ActivationDType::Bf16,
        WireActivationDType::F16 => ActivationDType::F16,
        WireActivationDType::Q8_0 => ActivationDType::Q8_0,
    }
}

/// Resolves a configured [`WireActivationDType`] for a specific payload element count.
///
/// Small decode frames (`<= 16 KiB` as `bf16`) stay in `Bf16`, while multi-token verify batches,
/// multi-stream HC frames, and prefill micro-batches promote to `Q8_0` on `>= 9`-hop rings.
#[must_use]
pub const fn resolve_wire_activation_dtype_for_payload(
    dtype: WireActivationDType,
    remote_hops: usize,
    activation_elems: usize,
) -> ActivationDType {
    match dtype.resolve_for_payload(remote_hops, activation_elems) {
        WireActivationDType::Auto | WireActivationDType::F32 => ActivationDType::F32,
        WireActivationDType::Bf16 => ActivationDType::Bf16,
        WireActivationDType::F16 => ActivationDType::F16,
        WireActivationDType::Q8_0 => ActivationDType::Q8_0,
    }
}

/// Builds the head-side pipeline for `model` from `placement`, encoding activations to remote
/// peers as `dtype`. Executor index `i` corresponds to `plan.ranges[i].device`.
///
/// # Errors
/// Returns [`LayerRangePlacementError`] when no peers are declared, a peer range exceeds the
/// model, a peer token cannot be resolved, a remote device cannot be built, or the resulting
/// ranges do not tile the model.
pub fn build_layer_range_pipeline(
    model: Arc<Model>,
    policy: &ExecutionPolicy,
    placement: &PlacementConfig,
    dtype: ActivationDType,
) -> Result<LayerRangePipeline, LayerRangePlacementError> {
    build_layer_range_pipeline_with_options(model, policy, placement, Some(dtype))
}

/// Builds the head-side pipeline for `model` from `placement` using transport & failover settings.
///
/// Resolves [`WireActivationDType`] (unless overridden by `dtype_override`), applies
/// [`PlacementConfig::topology`], enforces [`PlacementConfig::max_worker_sessions`] on local
/// ranges, and wraps multi-replica layer groups in [`FailoverLayerRangeDevice`] for automatic
/// hot-standby phone failover.
///
/// Supports `0` local decoder layers cleanly when remote shards tile the entire `0..num_layers`
/// stack on a thin coordinator head.
///
/// # Errors
/// Returns [`LayerRangePlacementError`] when no peers are declared, ranges overlap or exceed
/// `model.layers.len()`, a peer token cannot be resolved, or device creation fails.
pub fn build_layer_range_pipeline_with_options(
    model: Arc<Model>,
    policy: &ExecutionPolicy,
    placement: &PlacementConfig,
    dtype_override: Option<ActivationDType>,
) -> Result<LayerRangePipeline, LayerRangePlacementError> {
    build_layer_range_pipeline_with_return(model, policy, placement, dtype_override, None, None)
}

/// Builds the head-side [`LayerRangePipeline`] with optional direct-return and telemetry handles.
///
/// Accepts `Phone 0`'s `GET /v1/flm/layer-range/return` endpoint (or a
/// [`crate::ring_stream::LocalDirectReturnListener`]) plus shared [`BinaryRingTelemetry`] counters.
///
/// # Errors
/// Returns [`LayerRangePlacementError`] on empty peers, invalid ranges, unresolved tokens, or client errors.
pub fn build_layer_range_pipeline_with_return(
    model: Arc<Model>,
    policy: &ExecutionPolicy,
    placement: &PlacementConfig,
    dtype_override: Option<ActivationDType>,
    direct_return: Option<&DirectReturnEndpoint>,
    telemetry: Option<Arc<BinaryRingTelemetry>>,
) -> Result<LayerRangePipeline, LayerRangePlacementError> {
    let groups = placement.effective_layer_range_replica_groups();
    if groups.is_empty() {
        return Err(LayerRangePlacementError::NoRemotePeers);
    }
    let num_layers = model.layers.len();
    let hidden_size = model.config.hidden_size;
    let dtype = dtype_override
        .unwrap_or_else(|| resolve_wire_activation_dtype(placement.activation_dtype, groups.len()));
    let use_auto_frame_dtype =
        dtype_override.is_none() && placement.activation_dtype == WireActivationDType::Auto;
    let remote_hops = groups.len();
    let gpu_prewake = placement.gpu_prewake;
    let effective_keepalive_ms = placement.effective_wire_keepalive_ms();
    let custom_pool = placement
        .wire_keepalive_ms
        .map(|ms| Arc::new(crate::ring_stream::BinaryRingWsPool::with_keepalive_ms(ms)));
    let ring_transport = placement.ring_transport;
    let worker_timeout_override = placement
        .worker_request_timeout_secs
        .map(Duration::from_secs);
    let shared_tel = telemetry.unwrap_or_else(|| Arc::new(BinaryRingTelemetry::new()));
    let max_local_sessions = placement
        .max_worker_sessions
        .unwrap_or(DEFAULT_MAX_WORKER_SESSIONS)
        .max(1);

    let mut ranges: Vec<LayerRange> = Vec::new();
    let mut executors: Vec<Arc<dyn LayerRangeExecutor>> = Vec::new();
    let mut cursor = 0usize;
    for group in &groups {
        if group.layers.start < cursor {
            return Err(LayerRangePlacementError::InvalidPeerConfig {
                source: ConfigError::InvalidValue {
                    key: PLACEMENT_REMOTE_LAYERS_KEY.to_owned(),
                    value: group.layers.to_string(),
                    expected: format!("disjoint layer range starting at or after layer {cursor}"),
                },
            });
        }
        if group.layers.end > num_layers {
            return Err(LayerRangePlacementError::PeerRangeOutOfBounds {
                url: group.primary.url.clone(),
                start: group.layers.start,
                end: group.layers.end,
                num_layers,
            });
        }
        if group.layers.start > cursor {
            push_local_range(
                &model,
                policy,
                max_local_sessions,
                gpu_prewake,
                &mut ranges,
                &mut executors,
                cursor..group.layers.start,
            )?;
        }
        let device = executors.len();
        let range = LayerRange {
            start: group.layers.start,
            end: group.layers.end,
            device,
        };
        let configure_dev = |dev: RemoteLayerRangeDevice| -> RemoteLayerRangeDevice {
            let mut dev = dev
                .with_ring_transport(ring_transport)
                .with_gpu_prewake(gpu_prewake)
                .with_keepalive_ms(Some(effective_keepalive_ms))
                .with_shared_telemetry(Arc::clone(&shared_tel));
            if use_auto_frame_dtype {
                dev = dev.with_auto_frame_dtype(remote_hops);
            }
            if let Some(timeout) = worker_timeout_override {
                dev = dev.with_lap_timeout(timeout);
            }
            if let Some(ref pool) = custom_pool {
                dev = dev.with_ws_pool(Arc::clone(pool));
            }
            match direct_return {
                Some(ep) => dev.with_direct_return(ep.clone()),
                None => dev,
            }
        };
        let primary_auth = resolve_peer_auth(&group.primary)?;
        let primary_dev = configure_dev(RemoteLayerRangeDevice::new(
            &group.primary.url,
            range,
            hidden_size,
            dtype,
            &primary_auth,
        )?);
        if group.standbys.is_empty() {
            executors.push(Arc::new(primary_dev));
        } else {
            let mut replicas = Vec::with_capacity(group.standbys.len().saturating_add(1));
            replicas.push(primary_dev);
            for standby in &group.standbys {
                if standby.layers.end > num_layers {
                    return Err(LayerRangePlacementError::PeerRangeOutOfBounds {
                        url: standby.url.clone(),
                        start: standby.layers.start,
                        end: standby.layers.end,
                        num_layers,
                    });
                }
                let standby_auth = resolve_peer_auth(standby)?;
                let standby_dev = configure_dev(RemoteLayerRangeDevice::new(
                    &standby.url,
                    range,
                    hidden_size,
                    dtype,
                    &standby_auth,
                )?);
                replicas.push(standby_dev);
            }
            let failover = FailoverLayerRangeDevice::new(replicas)?;
            executors.push(Arc::new(failover));
        }
        ranges.push(range);
        cursor = group.layers.end;
    }
    if cursor < num_layers {
        push_local_range(
            &model,
            policy,
            max_local_sessions,
            gpu_prewake,
            &mut ranges,
            &mut executors,
            cursor..num_layers,
        )?;
    }
    let embed_device = ranges.first().map_or(0, |range| range.device);
    let head_device = ranges.last().map_or(0, |range| range.device);
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges,
        embed_device,
        head_device,
    };
    let mut pipeline =
        LayerRangePipeline::new(model, plan, executors)?.with_topology(placement.topology);
    pipeline.set_gpu_prewake_enabled(placement.gpu_prewake);
    Ok(pipeline)
}

fn push_local_range(
    model: &Arc<Model>,
    policy: &ExecutionPolicy,
    max_sessions: usize,
    gpu_prewake: bool,
    ranges: &mut Vec<LayerRange>,
    executors: &mut Vec<Arc<dyn LayerRangeExecutor>>,
    span: std::ops::Range<usize>,
) -> Result<(), LayerRangePlacementError> {
    let device = executors.len();
    let range = LayerRange {
        start: span.start,
        end: span.end,
        device,
    };
    let local = LocalLayerRangeExecutor::new(Arc::clone(model), range, policy.clone())?
        .with_max_sessions(max_sessions)
        .with_gpu_prewake(gpu_prewake);
    ranges.push(range);
    executors.push(Arc::new(local));
    Ok(())
}

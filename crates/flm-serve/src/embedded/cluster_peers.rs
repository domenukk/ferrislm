#![forbid(unsafe_code)]
//! Cluster peer pairing (`flm-node://pair?...&roles=routing,pipeline,mcp`), summary projection,
//! and config mutation helpers (`L138.C.1`, `L162.D.1`, `L181.A`).

use flm_chat::universal_mesh::{
    MeshPairingUri, register_cluster_peer_in_config, remove_cluster_peer_from_config,
};
use flm_config::{
    FlmConfig,
    placement::{
        ClusterPeerConfig, LayerRangeSpec, PLACEMENT_REMOTE_LAYERS_KEY, PlacementConfig,
        RemoteLayerRangePeerConfig,
    },
};
use serde::{Deserialize, Serialize};

/// Canonical peer status label reported for statically paired cluster peers.
pub const CONFIGURED_CLUSTER_PEER_STATUS: &str = "configured";

/// Summary of a paired cluster peer node for Tier 1 (`PAIR` request routing), Tier 2
/// (layer-range pipeline sharding), and peripheral MCP tools (`L162.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterPeerSummaryDto {
    /// Unique normalized peer node slug (e.g. `"dgx-spark"`, `"mac-studio"`).
    pub slug: String,
    /// Base HTTP/HTTPS URL of the peer `flm serve` instance (e.g. `"http://192.168.1.42:8080"`).
    pub url: String,
    /// Streamable HTTP MCP endpoint URL (e.g. `"http://192.168.1.42:8080/mcp"`).
    pub mcp_endpoint: String,
    /// Whether Tier 1 data-parallel request routing (`PAIR`) is enabled.
    pub routing_enabled: bool,
    /// Whether Tier 2 layer-range pipeline execution is enabled.
    pub pipeline_enabled: bool,
    /// Whether peripheral MCP tool integration is enabled.
    pub mcp_enabled: bool,
    /// Optional assigned layer range (`"start..end"`) when configured as a remote pipeline peer.
    pub layers: Option<String>,
    /// Optional secret reference (`"env:..."` or `"keychain:..."`) for Bearer authentication.
    pub token_ref: Option<String>,
    /// Current peer status string (e.g. `"healthy"` or `"configured"`).
    pub status: String,
    /// Models known to be hosted on this peer.
    pub hosted_models: Vec<String>,
}

/// Projects a [`ClusterPeerConfig`] and [`PlacementConfig`] into a [`ClusterPeerSummaryDto`].
#[must_use]
pub fn cluster_peer_to_summary(
    peer: &ClusterPeerConfig,
    placement: &PlacementConfig,
) -> ClusterPeerSummaryDto {
    let trimmed_url = peer.url.trim_end_matches('/');
    let mcp_endpoint = format!("{trimmed_url}/mcp");
    let layers = peer.layer_range.map(|r| r.to_string()).or_else(|| {
        placement
            .remote
            .iter()
            .find(|r| r.url.trim_end_matches('/') == trimmed_url)
            .map(|r| r.layers.to_string())
    });
    let token_ref = peer.token_ref.as_ref().map(ToString::to_string);
    ClusterPeerSummaryDto {
        slug: peer.name.clone(),
        url: peer.url.clone(),
        mcp_endpoint,
        routing_enabled: peer.roles.request_routing,
        pipeline_enabled: peer.roles.layer_range_worker,
        mcp_enabled: peer.roles.mcp_tools,
        layers,
        token_ref,
        status: CONFIGURED_CLUSTER_PEER_STATUS.to_owned(),
        hosted_models: Vec::new(),
    }
}

/// Extracts an optional `layers=start..end` query parameter from a `flm-node://pair?...` URI.
///
/// # Errors
/// Returns an error string if a non-empty `layers` / `layer_range` query parameter is malformed.
pub fn extract_optional_layers_query(raw_uri: &str) -> Result<Option<LayerRangeSpec>, String> {
    let Some((_, query)) = raw_uri.trim().split_once('?') else {
        return Ok(None);
    };
    for pair in query.split('&') {
        let Some((raw_k, raw_v)) = pair.split_once('=') else {
            continue;
        };
        if matches!(
            raw_k.trim().to_ascii_lowercase().as_str(),
            "layers" | "layer_range"
        ) {
            let trimmed_v = raw_v.trim();
            if trimmed_v.is_empty() {
                continue;
            }
            let spec = LayerRangeSpec::parse(trimmed_v, PLACEMENT_REMOTE_LAYERS_KEY)
                .map_err(|e| e.to_string())?;
            return Ok(Some(spec));
        }
    }
    Ok(None)
}

/// Validates and registers a `flm-node://pair?...` URI into `cfg.placement` and `cfg.mcp` (`L162.D.1`).
///
/// # Errors
/// Returns an error string if `raw_uri` is invalid or fails cluster validation.
pub fn pair_cluster_node_into_config(
    cfg: &mut FlmConfig,
    raw_uri: &str,
) -> Result<ClusterPeerSummaryDto, String> {
    let parsed = MeshPairingUri::parse(raw_uri)?;
    let optional_layers = extract_optional_layers_query(raw_uri)?;
    let mut peer = register_cluster_peer_in_config(cfg, &parsed)?;
    if let Some(layers) = optional_layers {
        peer.layer_range = Some(layers);
        if let Some(existing_peer) = cfg.placement.peers.iter_mut().find(|p| p.name == peer.name) {
            existing_peer.layer_range = Some(layers);
        }
        let remote_entry = RemoteLayerRangePeerConfig {
            url: peer.url.clone(),
            layers,
            token_ref: peer.token_ref.clone(),
        };
        if let Some(existing) = cfg
            .placement
            .remote
            .iter_mut()
            .find(|r| r.url.trim_end_matches('/') == peer.url.trim_end_matches('/'))
        {
            *existing = remote_entry;
        } else {
            cfg.placement.remote.push(remote_entry);
        }
    }
    Ok(cluster_peer_to_summary(&peer, &cfg.placement))
}

/// Removes a paired cluster peer from `cfg.placement` and `cfg.mcp` by slug, `node_<slug>` ID, or URL (`L162.D.1`).
pub fn remove_cluster_peer_from_full_config(cfg: &mut FlmConfig, slug_or_url: &str) -> bool {
    let trimmed = slug_or_url.trim();
    let mut removed = remove_cluster_peer_from_config(cfg, trimmed);
    let normalized_url = trimmed
        .trim_end_matches('/')
        .strip_suffix("/mcp")
        .unwrap_or_else(|| trimmed.trim_end_matches('/'));
    let matching_slugs: Vec<String> = cfg
        .placement
        .peers
        .iter()
        .filter(|p| p.url.trim_end_matches('/') == normalized_url)
        .map(|p| p.name.clone())
        .collect();
    for slug in matching_slugs {
        if remove_cluster_peer_from_config(cfg, &slug) {
            removed = true;
        }
    }
    let before_remote = cfg.placement.remote.len();
    cfg.placement
        .remote
        .retain(|r| r.url.trim_end_matches('/') != normalized_url);
    if cfg.placement.remote.len() < before_remote {
        removed = true;
    }
    removed
}

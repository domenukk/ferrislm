#![forbid(unsafe_code)]
//! Thin FFI boundary for cluster peer pairing and embedded server JSON-RPC dispatch (`L138.C.1`, `L162.D.1`, `L181.A`).

use std::sync::{Mutex, OnceLock};

use flm_chat::ChatError;
pub use flm_chat::universal_mesh::PairedMeshNodeSummary;
use flm_config::{FlmConfig, mcp::McpConfig, placement::PlacementConfig};
#[flutter_rust_bridge::frb(ignore)]
pub use flm_serve::embedded::ClusterPeerSummaryDto;
use flm_serve::embedded::{
    cluster_peer_to_summary, pair_cluster_node_into_config, remove_cluster_peer_from_full_config,
};
use serde::{Deserialize, Serialize};

use super::{
    EmbeddedServerMobilePolicyDto, MobileAdmissionDecision, MobileDeviceTelemetryDto,
    get_embedded_server_mobile_admission_decision, set_embedded_server_mobile_policy,
    update_embedded_server_mobile_telemetry,
};
pub use crate::names::CONFIGURED_CLUSTER_PEER_STATUS;
use crate::{
    names::TARGET_FLM_FFI,
    state::{get_app, run_boundary_sync},
};

static CLUSTER_PAIRING_STATE: OnceLock<Mutex<FlmConfig>> = OnceLock::new();

/// Returns the active [`PlacementConfig`] synchronized with [`flm_chat::ChatApp::config_service`] (`L162.D.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn active_placement_config() -> PlacementConfig {
    with_cluster_cfg(|cfg| cfg.placement.clone())
}

fn with_cluster_cfg<T>(f: impl FnOnce(&mut FlmConfig) -> T) -> T {
    let mutex = CLUSTER_PAIRING_STATE.get_or_init(|| {
        let cfg = get_app().map_or_else(
            |err| {
                tracing::debug!(
                    target: TARGET_FLM_FFI,
                    error = %err,
                    "using default FlmConfig for standalone cluster pairing state"
                );
                FlmConfig::default()
            },
            |app| app.config_snapshot(),
        );
        Mutex::new(cfg)
    });
    let mut guard = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match get_app() {
        Ok(app) => {
            let app_snap = app.config_snapshot();
            if app_snap.placement != guard.placement || app_snap.mcp != guard.mcp {
                *guard = app_snap;
            }
            let before = guard.clone();
            let out = f(&mut guard);
            if *guard != before
                && let Err(err) = app
                    .config_service()
                    .hot_reload()
                    .commit_updated_config(&guard)
            {
                tracing::warn!(
                    target: TARGET_FLM_FFI,
                    error = %err,
                    "failed to persist updated cluster pairing config to ConfigService"
                );
            }
            drop(guard);
            out
        }
        Err(err) => {
            tracing::debug!(
                target: TARGET_FLM_FFI,
                error = %err,
                "ChatApp not initialized during with_cluster_cfg; using in-memory cluster state"
            );
            f(&mut guard)
        }
    }
}

fn with_mesh_cfg<T>(f: impl FnOnce(&mut McpConfig) -> T) -> T {
    with_cluster_cfg(|cfg| f(&mut cfg.mcp))
}

/// Generates a compact `flm-node://pair?...&roles=routing,pipeline,mcp` URI (`L138.C.1`, `L162.D.1`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `endpoint`, `token`, or `node_slug` is invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn generate_mesh_pairing_uri(
    endpoint: String,
    token: String,
    node_slug: String,
    cert_fingerprint_sha256: Option<String>,
) -> Result<String, ChatError> {
    run_boundary_sync(move || {
        flm_chat::universal_mesh::generate_mesh_pairing_uri(
            &endpoint,
            &token,
            &node_slug,
            cert_fingerprint_sha256.as_deref(),
        )
        .map_err(|reason| ChatError::InvalidArgument { reason })
    })
}

/// Alias for [`generate_mesh_pairing_uri`] generating a unified cluster pairing URI (`L162.D.1`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `endpoint`, `token`, or `node_slug` is invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn generate_cluster_pairing_uri(
    endpoint: String,
    token: String,
    node_slug: String,
    cert_fingerprint_sha256: Option<String>,
) -> Result<String, ChatError> {
    generate_mesh_pairing_uri(endpoint, token, node_slug, cert_fingerprint_sha256)
}

/// Pairs a peripheral mesh node from a `flm-node://pair?...` URI (`L138.C.1`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `uri` is malformed.
#[flutter_rust_bridge::frb(ignore)]
pub fn pair_mesh_node_uri(uri: String) -> Result<PairedMeshNodeSummary, ChatError> {
    run_boundary_sync(move || {
        let parsed = flm_chat::universal_mesh::MeshPairingUri::parse(&uri)
            .map_err(|reason| ChatError::InvalidArgument { reason })?;
        with_cluster_cfg(|cfg| {
            let _peer = flm_chat::universal_mesh::register_cluster_peer_in_config(cfg, &parsed)
                .map_err(|reason| ChatError::InvalidArgument { reason })?;
            let summary =
                flm_chat::universal_mesh::pair_mesh_node_into_mcp_config(&mut cfg.mcp, &parsed)
                    .map_err(|reason| ChatError::InvalidArgument { reason })?;
            flm_serve::embedded::set_embedded_paired_peer_count(cfg.placement.peers.len());
            Ok(summary)
        })
    })
}

/// Lists all paired peripheral mesh nodes (`node_<slug>`) (`L138.C.1`).
///
/// # Errors
/// Returns [`ChatError::Internal`] only if a panic is caught across the FFI boundary.
#[flutter_rust_bridge::frb(ignore)]
pub fn list_paired_mesh_nodes() -> Result<Vec<PairedMeshNodeSummary>, ChatError> {
    run_boundary_sync(|| {
        Ok(with_mesh_cfg(|cfg| {
            flm_chat::universal_mesh::list_paired_mesh_nodes(cfg)
        }))
    })
}

/// Removes a paired peripheral mesh node (`node_<slug>`) by slug or server ID (`L138.C.1`).
///
/// # Errors
/// Returns [`ChatError::Internal`] only if a panic is caught across the FFI boundary.
#[flutter_rust_bridge::frb(ignore)]
pub fn remove_paired_mesh_node(node_slug_or_id: String) -> Result<bool, ChatError> {
    run_boundary_sync(move || {
        Ok(with_cluster_cfg(|cfg| {
            let removed =
                flm_chat::universal_mesh::remove_cluster_peer_from_config(cfg, &node_slug_or_id);
            flm_serve::embedded::set_embedded_paired_peer_count(cfg.placement.peers.len());
            if cfg.placement.peers.is_empty() {
                flm_serve::embedded::set_embedded_gpu_prewake_opt_in(false);
                super::sync_active_embedded_gpu_prewake();
            }
            removed
        }))
    })
}

/// Validates and pairs a cluster peer from a `flm-node://pair?...` URI (`L162.D.1`).
///
/// # Errors
/// Returns a descriptive error string if `uri` is malformed or fails cluster validation.
#[flutter_rust_bridge::frb(ignore)]
pub fn pair_cluster_node_uri(uri: String) -> Result<ClusterPeerSummaryDto, String> {
    run_boundary_sync(move || {
        with_cluster_cfg(|cfg| {
            let summary = pair_cluster_node_into_config(cfg, &uri)
                .map_err(|reason| ChatError::InvalidArgument { reason })?;
            flm_serve::embedded::set_embedded_paired_peer_count(cfg.placement.peers.len());
            Ok(summary)
        })
    })
    .map_err(|err| err.to_string())
}

/// Lists all currently configured cluster peers in `[placement].peers` (`L162.D.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn list_cluster_peers() -> Vec<ClusterPeerSummaryDto> {
    with_cluster_cfg(|cfg| {
        cfg.placement
            .peers
            .iter()
            .map(|peer| cluster_peer_to_summary(peer, &cfg.placement))
            .collect()
    })
}

/// Removes a paired cluster peer by its slug, `node_<slug>` server ID, or base URL (`L162.D.1`).
///
/// # Errors
/// Returns an error string if `slug_or_url` is empty.
#[flutter_rust_bridge::frb(ignore)]
pub fn remove_cluster_peer(slug_or_url: String) -> Result<bool, String> {
    let trimmed = slug_or_url.trim().to_owned();
    if trimmed.is_empty() {
        return Err("cluster peer slug or URL must not be empty".to_owned());
    }
    run_boundary_sync(move || {
        Ok(with_cluster_cfg(|cfg| {
            let removed = remove_cluster_peer_from_full_config(cfg, &trimmed);
            flm_serve::embedded::set_embedded_paired_peer_count(cfg.placement.peers.len());
            if cfg.placement.peers.is_empty() {
                flm_serve::embedded::set_embedded_gpu_prewake_opt_in(false);
                super::sync_active_embedded_gpu_prewake();
            }
            removed
        }))
    })
    .map_err(|err| err.to_string())
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum EmbeddedServerRpcRequest {
    #[serde(alias = "generate_cluster_pairing_uri")]
    GenerateMeshPairingUri {
        endpoint: String,
        token: String,
        node_slug: String,
        cert_fingerprint_sha256: Option<String>,
    },
    PairMeshNodeUri {
        uri: String,
    },
    ListPairedMeshNodes,
    RemovePairedMeshNode {
        node_slug_or_id: String,
    },
    PairClusterNodeUri {
        uri: String,
    },
    ListClusterPeers,
    RemoveClusterPeer {
        slug_or_url: String,
    },
    SetEmbeddedServerMobilePolicy {
        policy: EmbeddedServerMobilePolicyDto,
    },
    UpdateEmbeddedServerMobileTelemetry {
        telemetry: MobileDeviceTelemetryDto,
    },
    GetEmbeddedServerMobileAdmissionDecision,
}

#[derive(Debug, Serialize)]
struct MobileAdmissionDecisionResponseDto {
    allow_request: bool,
    admitted: bool,
    effective_speculative_depth: usize,
    http_status: u16,
    retry_after_seconds: Option<u32>,
    reason: Option<String>,
}

impl From<MobileAdmissionDecision> for MobileAdmissionDecisionResponseDto {
    fn from(d: MobileAdmissionDecision) -> Self {
        Self {
            allow_request: d.allow_request,
            admitted: d.allow_request,
            effective_speculative_depth: d.effective_speculative_depth,
            http_status: d.http_status,
            retry_after_seconds: d.retry_after_seconds,
            reason: d.reason,
        }
    }
}

#[derive(Serialize)]
struct PairingUriWireResponse {
    uri: String,
}

#[derive(Serialize)]
struct PeerRemovedWireResponse {
    removed: bool,
}

#[flutter_rust_bridge::frb(ignore)]
pub(crate) fn handle_embedded_server_rpc_json(payload: &str) -> Result<String, String> {
    let req: EmbeddedServerRpcRequest = serde_json::from_str(payload)
        .map_err(|e| format!("Invalid __embedded_server__ JSON payload: {e}"))?;
    match req {
        EmbeddedServerRpcRequest::GenerateMeshPairingUri {
            endpoint,
            token,
            node_slug,
            cert_fingerprint_sha256,
        } => {
            let uri =
                generate_cluster_pairing_uri(endpoint, token, node_slug, cert_fingerprint_sha256)
                    .map_err(|e| e.to_string())?;
            serde_json::to_string(&PairingUriWireResponse { uri }).map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::PairMeshNodeUri { uri } => {
            let node = pair_mesh_node_uri(uri).map_err(|e| e.to_string())?;
            serde_json::to_string(&node).map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::ListPairedMeshNodes => {
            let nodes = list_paired_mesh_nodes().map_err(|e| e.to_string())?;
            serde_json::to_string(&nodes).map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::RemovePairedMeshNode { node_slug_or_id } => {
            let removed = remove_paired_mesh_node(node_slug_or_id).map_err(|e| e.to_string())?;
            serde_json::to_string(&PeerRemovedWireResponse { removed }).map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::PairClusterNodeUri { uri } => {
            let summary = pair_cluster_node_uri(uri)?;
            serde_json::to_string(&summary).map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::ListClusterPeers => {
            serde_json::to_string(&list_cluster_peers()).map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::RemoveClusterPeer { slug_or_url } => {
            let removed = remove_cluster_peer(slug_or_url)?;
            serde_json::to_string(&PeerRemovedWireResponse { removed }).map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::SetEmbeddedServerMobilePolicy { policy } => {
            set_embedded_server_mobile_policy(policy.clone());
            super::sync_active_embedded_gpu_prewake();
            serde_json::to_string(&policy).map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::UpdateEmbeddedServerMobileTelemetry { telemetry } => {
            let decision = update_embedded_server_mobile_telemetry(telemetry);
            serde_json::to_string(&MobileAdmissionDecisionResponseDto::from(decision))
                .map_err(|e| e.to_string())
        }
        EmbeddedServerRpcRequest::GetEmbeddedServerMobileAdmissionDecision => {
            let decision = get_embedded_server_mobile_admission_decision();
            serde_json::to_string(&MobileAdmissionDecisionResponseDto::from(decision))
                .map_err(|e| e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONFIGURED_CLUSTER_PEER_STATUS, generate_cluster_pairing_uri, list_cluster_peers,
        pair_cluster_node_uri, remove_cluster_peer,
    };

    #[test]
    fn generate_pair_list_and_remove_cluster_peer_round_trip() -> Result<(), String> {
        let uri = generate_cluster_pairing_uri(
            "http://192.168.1.42:8080/mcp".to_owned(),
            "flm_sk_test123".to_owned(),
            "dgx-spark".to_owned(),
            None,
        )
        .map_err(|e| e.to_string())?;
        assert!(uri.contains("roles=routing,pipeline,mcp"));

        let summary = pair_cluster_node_uri(format!("{uri}&layers=16..32"))?;
        assert_eq!(summary.slug, "dgx-spark");
        assert_eq!(summary.layers.as_deref(), Some("16..32"));
        assert_eq!(summary.status, CONFIGURED_CLUSTER_PEER_STATUS);
        assert!(list_cluster_peers().iter().any(|p| p.slug == "dgx-spark"));
        assert!(remove_cluster_peer("dgx-spark".to_owned())?);
        assert!(!list_cluster_peers().iter().any(|p| p.slug == "dgx-spark"));
        assert!(pair_cluster_node_uri("http://192.168.1.42:8080".to_owned()).is_err());
        Ok(())
    }
}

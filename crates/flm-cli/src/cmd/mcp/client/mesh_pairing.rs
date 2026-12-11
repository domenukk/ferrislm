#![forbid(unsafe_code)]
//! Mesh peripheral pairing and unified cluster peer registration helpers (`L138.C.1`, `L162.A.1`).

use flm_config::FlmConfig;

/// Generates a compact `flm-node://pair?...` URI for QR / clipboard pairing (`L138.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if endpoint, token, or node slug validation fails.
pub fn generate_mesh_pairing_uri(
    endpoint: &str,
    token: &str,
    node_slug: &str,
    cert_fingerprint_sha256: Option<&str>,
) -> flm_common::Result<String> {
    flm_chat::universal_mesh::generate_mesh_pairing_uri(
        endpoint,
        token,
        node_slug,
        cert_fingerprint_sha256,
    )
    .map_err(flm_common::Error::Config)
}

/// Parses a `flm-node://pair?...` URI and registers `node_<slug>` in `mcp_config` (`L138.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the pairing URI is malformed.
pub fn pair_mesh_node_uri(
    mcp_config: &mut flm_config::mcp::McpConfig,
    uri: &str,
) -> flm_common::Result<flm_chat::universal_mesh::PairedMeshNodeSummary> {
    flm_chat::universal_mesh::pair_mesh_node_uri(mcp_config, uri).map_err(flm_common::Error::Config)
}

/// Lists all paired peripheral mesh nodes (`node_<slug>`) from `mcp_config` (`L138.C.1`).
#[must_use]
pub fn list_paired_mesh_nodes(
    mcp_config: &flm_config::mcp::McpConfig,
) -> Vec<flm_chat::universal_mesh::PairedMeshNodeSummary> {
    flm_chat::universal_mesh::list_paired_mesh_nodes(mcp_config)
}

/// Removes a paired peripheral mesh node (`node_<slug>`) from `mcp_config` (`L138.C.1`).
#[must_use]
pub fn remove_paired_mesh_node(
    mcp_config: &mut flm_config::mcp::McpConfig,
    node_slug_or_id: &str,
) -> bool {
    flm_chat::universal_mesh::remove_paired_mesh_node(mcp_config, node_slug_or_id)
}

/// Parses a `flm-node://pair?...` URI and registers both `[placement].peers` and `[mcp].servers`
/// when `mcp` role is enabled (`L162.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the pairing URI is malformed.
pub fn register_cluster_peer_uri(
    config: &mut FlmConfig,
    uri: &str,
) -> flm_common::Result<flm_config::placement::ClusterPeerConfig> {
    let parsed =
        flm_chat::universal_mesh::MeshPairingUri::parse(uri).map_err(flm_common::Error::Config)?;
    flm_chat::universal_mesh::register_cluster_peer_in_config(config, &parsed)
        .map_err(flm_common::Error::Config)
}

/// Removes a unified cluster peer from both `[placement].peers` and `[mcp].servers` (`L162.A.1`).
#[must_use]
pub fn remove_cluster_peer(config: &mut FlmConfig, peer_name: &str) -> bool {
    flm_chat::universal_mesh::remove_cluster_peer_from_config(config, peer_name)
}

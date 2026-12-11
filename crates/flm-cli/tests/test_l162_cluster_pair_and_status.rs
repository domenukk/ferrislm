// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L162.A.1`: Unified `ClusterPeerConfig` (`[placement].peers`),
//! `MeshPairingUri` role flags, `flm pair <uri>`, `flm serve --pair-listen`, and `flm cluster status`.

use axum::{
    Json, Router,
    http::{HeaderMap, StatusCode},
    routing::get,
};
use flm_cli::cmd::{
    cluster::{
        ClusterCliArgs, ClusterSubcommand, PairCliArgs, PeerReachability, execute_cluster_command,
        execute_pair_command, format_cluster_status_table,
    },
    serve::{build_serve_pairing_uri, detect_serve_pair_listen_flags_from_iter},
};
use flm_config::{FlmConfig, placement::ClusterRoutingMode};
use serde_json::json;

const TEST_PORT_WORKSTATION_B: u16 = 18_410;
const TEST_VRAM_FREE_MB: u64 = 16_384;
const TEST_VRAM_TOTAL_MB: u64 = 24_576;
const TEST_ACTIVE_REQUESTS: usize = 2;
const TEST_QUEUE_DEPTH: usize = 1;
const TEST_BEARER_TOKEN: &str = "tok_test_abc";

#[test]
fn test_pair_command_registers_unified_peer_and_mcp_roles() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let uri = build_serve_pairing_uri(
        "127.0.0.1",
        TEST_PORT_WORKSTATION_B,
        "workstation-b",
        Some(TEST_BEARER_TOKEN),
        None,
    )?;
    assert_eq!(uri.endpoint, "http://127.0.0.1:18410/mcp");
    assert_eq!(uri.roles.to_query_value(), "routing,pipeline,mcp");

    let report = execute_pair_command(&PairCliArgs {
        uri: uri.to_uri_string(),
        roles: None,
        workdir: Some(dir.path().to_path_buf()),
    })?;

    assert_eq!(report.peer_name, "workstation-b");
    assert_eq!(report.peer_url, "http://127.0.0.1:18410");
    assert_eq!(report.mcp_server_id, Some("node_workstation-b".to_owned()));
    assert_eq!(report.roles, vec!["routing", "pipeline", "mcp"]);

    let raw_toml = std::fs::read_to_string(dir.path().join("agent.toml"))?;
    let config = FlmConfig::from_toml(&raw_toml)?;
    assert_eq!(config.placement.routing_mode, ClusterRoutingMode::Auto);
    assert_eq!(config.placement.peers.len(), 1);
    let peer = &config.placement.peers[0];
    assert_eq!(peer.name, "workstation-b");
    assert_eq!(peer.url, "http://127.0.0.1:18410");
    assert!(peer.roles.request_routing);
    assert!(peer.roles.layer_range_worker);
    assert!(peer.roles.mcp_tools);
    assert!(config.mcp.servers.contains_key("node_workstation-b"));

    let (pair_listen, node_name) = detect_serve_pair_listen_flags_from_iter([
        "flm",
        "serve",
        "--pair-listen",
        "--node-name",
        "workstation-b",
    ]);
    assert!(pair_listen);
    assert_eq!(node_name.as_deref(), Some("workstation-b"));

    let wildcard_uri =
        build_serve_pairing_uri("0.0.0.0", TEST_PORT_WORKSTATION_B, "node-a", None, None)?;
    assert!(!wildcard_uri.endpoint.contains("0.0.0.0"));
    assert!(wildcard_uri.token.starts_with("flm_pair_"));
    Ok(())
}

#[test]
fn test_pair_command_respects_roles_subset_without_mcp() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let uri = build_serve_pairing_uri(
        "127.0.0.1",
        TEST_PORT_WORKSTATION_B,
        "pipeline-worker",
        Some(TEST_BEARER_TOKEN),
        None,
    )?;

    let report = execute_pair_command(&PairCliArgs {
        uri: uri.to_uri_string(),
        roles: Some("routing,pipeline".to_owned()),
        workdir: Some(dir.path().to_path_buf()),
    })?;

    assert_eq!(report.peer_name, "pipeline-worker");
    assert!(report.mcp_server_id.is_none());
    assert_eq!(report.roles, vec!["routing", "pipeline"]);

    let raw_toml = std::fs::read_to_string(dir.path().join("agent.toml"))?;
    let config = FlmConfig::from_toml(&raw_toml)?;
    assert_eq!(config.placement.peers.len(), 1);
    let peer = &config.placement.peers[0];
    assert!(peer.roles.request_routing);
    assert!(peer.roles.layer_range_worker);
    assert!(!peer.roles.mcp_tools);
    assert!(!config.mcp.servers.contains_key("node_pipeline-worker"));

    // Negative check: invalid role string must fail cleanly
    let bad_roles = execute_pair_command(&PairCliArgs {
        uri: uri.to_uri_string(),
        roles: Some("invalid_role".to_owned()),
        workdir: Some(dir.path().to_path_buf()),
    });
    assert!(bad_roles.is_err());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cluster_status_probes_live_and_unreachable_peers()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;

    let app = Router::new()
        .route(
            "/v1/flm/capabilities",
            get(|headers: HeaderMap| async move {
                let expected_auth = format!("Bearer {TEST_BEARER_TOKEN}");
                let auth_matches = headers
                    .get(axum::http::header::AUTHORIZATION)
                    .map(axum::http::HeaderValue::as_bytes)
                    == Some(expected_auth.as_bytes());
                if !auth_matches {
                    return (
                        StatusCode::UNAUTHORIZED,
                        Json(json!({"error": "missing or invalid bearer token"})),
                    );
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "model": "edge0-8b",
                        "supports_reasoning": true,
                        "supports_tools": true,
                        "constrained_decoding": true,
                        "max_context_length": 32768,
                        "quantization": "Q4_K_M",
                        "device": {
                            "device_name": "Test GPU",
                            "platform": "linux_vulkan",
                            "execution_path": "gpu_vulkan",
                            "unified_memory": false,
                            "vram_free_mb": TEST_VRAM_FREE_MB,
                            "vram_total_mb": TEST_VRAM_TOTAL_MB
                        }
                    })),
                )
            }),
        )
        .route(
            "/v1/flm/stats",
            get(|| async move {
                Json(json!({
                    "active_requests": TEST_ACTIVE_REQUESTS,
                    "queue_depth": TEST_QUEUE_DEPTH
                }))
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let live_port = listener.local_addr()?.port();
    let server_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "test axum server exited");
        }
    });

    // Obtain a guaranteed unused local port by binding and immediately dropping a TcpListener.
    let dead_port = {
        let ephemeral = std::net::TcpListener::bind("127.0.0.1:0")?;
        ephemeral.local_addr()?.port()
    };

    let live_uri = build_serve_pairing_uri(
        "127.0.0.1",
        live_port,
        "live-peer",
        Some(TEST_BEARER_TOKEN),
        None,
    )?;
    let live_paired = execute_pair_command(&PairCliArgs {
        uri: live_uri.to_uri_string(),
        roles: None,
        workdir: Some(dir.path().to_path_buf()),
    })?;
    assert_eq!(live_paired.peer_name, "live-peer");

    let dead_uri = build_serve_pairing_uri(
        "127.0.0.1",
        dead_port,
        "dead-peer",
        Some(TEST_BEARER_TOKEN),
        None,
    )?;
    let dead_paired = execute_pair_command(&PairCliArgs {
        uri: dead_uri.to_uri_string(),
        roles: None,
        workdir: Some(dir.path().to_path_buf()),
    })?;
    assert_eq!(dead_paired.peer_name, "dead-peer");

    let status = execute_cluster_command(&ClusterCliArgs {
        command: Some(ClusterSubcommand::Status),
        workdir: Some(dir.path().to_path_buf()),
    })?;

    assert_eq!(status.routing_mode, "auto");
    assert_eq!(status.total_peers, 2);
    assert_eq!(status.healthy_peers, 1);
    assert_eq!(status.unreachable_peers, 1);

    let live_entry = status
        .peers
        .iter()
        .find(|p| p.name == "live-peer")
        .ok_or("missing live-peer in status")?;
    assert_eq!(live_entry.reachability, PeerReachability::Healthy);
    assert_eq!(live_entry.model.as_deref(), Some("edge0-8b"));
    assert_eq!(live_entry.device_name.as_deref(), Some("Test GPU"));
    assert_eq!(live_entry.vram_free_mb, Some(TEST_VRAM_FREE_MB));
    assert_eq!(live_entry.vram_total_mb, Some(TEST_VRAM_TOTAL_MB));
    assert_eq!(live_entry.active_requests, Some(TEST_ACTIVE_REQUESTS));
    assert_eq!(live_entry.queue_depth, Some(TEST_QUEUE_DEPTH));
    assert!(live_entry.latency_ms.is_some());
    assert!(live_entry.error.is_none());

    let dead_entry = status
        .peers
        .iter()
        .find(|p| p.name == "dead-peer")
        .ok_or("missing dead-peer in status")?;
    assert_eq!(dead_entry.reachability, PeerReachability::Unreachable);
    assert!(dead_entry.error.is_some());

    let rendered = format_cluster_status_table(&status);
    assert!(rendered.contains("live-peer"));
    assert!(rendered.contains("dead-peer"));
    assert!(rendered.contains("edge0-8b"));

    server_task.abort();
    Ok(())
}

#[test]
fn test_cluster_remove_deletes_peer_and_mcp_server() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let uri = build_serve_pairing_uri(
        "127.0.0.1",
        TEST_PORT_WORKSTATION_B,
        "live-peer",
        Some(TEST_BEARER_TOKEN),
        None,
    )?;
    let paired = execute_pair_command(&PairCliArgs {
        uri: uri.to_uri_string(),
        roles: None,
        workdir: Some(dir.path().to_path_buf()),
    })?;
    assert_eq!(paired.peer_name, "live-peer");

    let after_remove = execute_cluster_command(&ClusterCliArgs {
        command: Some(ClusterSubcommand::Remove {
            name: "live-peer".to_owned(),
        }),
        workdir: Some(dir.path().to_path_buf()),
    })?;
    assert_eq!(after_remove.total_peers, 0);

    let raw_toml = std::fs::read_to_string(dir.path().join("agent.toml"))?;
    let config = FlmConfig::from_toml(&raw_toml)?;
    assert_eq!(config.placement.peers.len(), 0);
    assert!(!config.mcp.servers.contains_key("node_live-peer"));

    // Removing a peer that does not exist must return an error
    let remove_missing = execute_cluster_command(&ClusterCliArgs {
        command: Some(ClusterSubcommand::Remove {
            name: "live-peer".to_owned(),
        }),
        workdir: Some(dir.path().to_path_buf()),
    });
    assert!(remove_missing.is_err());
    Ok(())
}

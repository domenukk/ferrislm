// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration test for `L138.G.3`: `flm mcp tunnel-connect` outbound reverse MCP tunnel
//! CLI command and `flm_cli::cmd::mcp::client::connect_reverse_mcp_tunnel_once` (`docs/design/personal_assistant_and_channels.md` §4.1–§4.2).
#![cfg(test)]

use std::{
    process::{Command, Stdio},
    sync::Arc,
    time::Duration,
};

use flm_agent::mcp::{McpContent, ReverseMcpTunnelHub};
use flm_cli::cmd::mcp::client::{
    McpToolInfo, connect_reverse_mcp_tunnel_once, generate_mesh_pairing_uri,
    list_paired_mesh_nodes, pair_mesh_node_uri, remove_paired_mesh_node,
};
use flm_serve::api::mesh_tunnel::mesh_tunnel_router_with_hub;
use serde_json::json;

const TEST_AUTH_TOKEN: &str = "flm_sk_mesh_tunnel_e2e_secret";
const NODE_PIXEL9: &str = "pixel9";
const NODE_ROAMING: &str = "roaming_laptop";
const POLL_INTERVAL: Duration = Duration::from_millis(20);
const WAIT_LIMIT_ITERS: usize = 250;

const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

async fn wait_for_node_registration(hub: &ReverseMcpTunnelHub, expected_slug: &str) {
    for _ in 0..WAIT_LIMIT_ITERS {
        if hub
            .registered_node_slugs()
            .iter()
            .any(|slug| slug == expected_slug)
        {
            return;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    panic!(
        "timed out waiting for '{expected_slug}' to register on ReverseMcpTunnelHub; registered={:?}",
        hub.registered_node_slugs()
    );
}

#[tokio::test]
async fn cli_mesh_tunnel_connect_strips_dangerous_tools_and_services_remote_tool_calls() {
    let hub = ReverseMcpTunnelHub::new();
    hub.set_expected_auth_token(Some(TEST_AUTH_TOKEN.to_owned()));

    let app = mesh_tunnel_router_with_hub(Arc::clone(&hub));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener for mesh_tunnel_router_with_hub");
    let local_addr = listener.local_addr().expect("read local_addr");
    let hub_url = format!("http://{local_addr}");

    let server_handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "loopback mesh tunnel test server exited");
        }
    });

    // 1. Verify pairing URI helpers in `flm_cli::cmd::mcp::client`.
    let pairing_uri = generate_mesh_pairing_uri(
        &format!("{hub_url}/mcp"),
        TEST_AUTH_TOKEN,
        NODE_PIXEL9,
        None,
    )
    .expect("generate_mesh_pairing_uri must succeed");
    let mut mcp_cfg = flm_config::mcp::McpConfig::default();
    let paired = pair_mesh_node_uri(&mut mcp_cfg, &pairing_uri)
        .expect("pair_mesh_node_uri must register node_pixel9");
    assert_eq!(paired.node_slug, NODE_PIXEL9);
    assert_eq!(list_paired_mesh_nodes(&mcp_cfg).len(), 1);
    assert!(remove_paired_mesh_node(&mut mcp_cfg, NODE_PIXEL9));
    assert_eq!(list_paired_mesh_nodes(&mcp_cfg).len(), 0);

    // 2. Call `connect_reverse_mcp_tunnel_once` with a mix of safe (`device_location`, `camera_snap`)
    //    and dangerous (`shell`, `bash`) tools.
    let tools = vec![
        McpToolInfo {
            name: "device_location".to_owned(),
            description: "Read GPS coordinates from HostDeviceBridge".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": { "accuracy": { "type": "string" } }
            }),
            annotations: None,
        },
        McpToolInfo {
            name: "camera_snap".to_owned(),
            description: "Capture peripheral camera frame".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": { "lens": { "type": "string" } }
            }),
            annotations: None,
        },
        McpToolInfo {
            name: "shell".to_owned(),
            description: "Dangerous host shell tool that must be stripped".to_owned(),
            input_schema: json!({ "type": "object" }),
            annotations: None,
        },
        McpToolInfo {
            name: "bash".to_owned(),
            description: "Dangerous bash tool that must be stripped".to_owned(),
            input_schema: json!({ "type": "object" }),
            annotations: None,
        },
    ];

    let hub_url_for_task = hub_url.clone();
    let tunnel_task = tokio::spawn(async move {
        connect_reverse_mcp_tunnel_once(&hub_url_for_task, TEST_AUTH_TOKEN, NODE_PIXEL9, tools, 1)
            .await
    });

    wait_for_node_registration(&hub, NODE_PIXEL9).await;

    let transport = hub
        .mcp_manager()
        .transport(NODE_PIXEL9)
        .expect("pixel9 reverse tunnel transport must be registered on hub");
    let registered_specs = transport
        .list_tools()
        .await
        .expect("list_tools on registered reverse tunnel must succeed");
    let registered_names: Vec<&str> = registered_specs.iter().map(|s| s.name.as_str()).collect();
    assert!(
        registered_names.contains(&"device_location"),
        "safe tool device_location must be registered: {registered_names:?}"
    );
    assert!(
        registered_names.contains(&"camera_snap"),
        "safe tool camera_snap must be registered: {registered_names:?}"
    );
    assert!(
        !registered_names.contains(&"shell") && !registered_names.contains(&"bash"),
        "dangerous tools shell and bash must be stripped before registration: {registered_names:?}"
    );

    // Dispatch remote tool call through hub and verify response over POST /v1/flm/mesh/respond.
    let call_result = transport
        .call_tool("device_location", &json!({ "accuracy": "fine" }))
        .await
        .expect("remote tool call over reverse tunnel must succeed");
    assert!(!call_result.is_error);
    let text = match call_result.content.first() {
        Some(McpContent::Text { text }) => text.as_str(),
        other => panic!("expected McpContent::Text response, got {other:?}"),
    };
    assert!(text.contains("device_location"), "{text}");
    assert!(text.contains("HostDeviceBridge"), "{text}");

    let serviced_count = tunnel_task
        .await
        .expect("tunnel_task join must succeed")
        .expect("connect_reverse_mcp_tunnel_once must succeed");
    assert_eq!(serviced_count, 1);

    // 3. Exercise the `flm mcp tunnel-connect` CLI subcommand binary end-to-end and verify exit code 0.
    let mut child = Command::new(flm_bin())
        .args([
            "--json",
            "mcp",
            "tunnel-connect",
            "--hub-url",
            &hub_url,
            "--token",
            TEST_AUTH_TOKEN,
            "--node-slug",
            NODE_ROAMING,
            "--max-polls",
            "1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn `flm mcp tunnel-connect` process");

    wait_for_node_registration(&hub, NODE_ROAMING).await;

    let cli_transport = hub
        .mcp_manager()
        .transport(NODE_ROAMING)
        .expect("roaming_laptop reverse tunnel transport must be registered on hub");
    let cli_specs = cli_transport
        .list_tools()
        .await
        .expect("list_tools for CLI tunnel node must succeed");
    assert!(
        cli_specs
            .iter()
            .all(|t| t.name != "shell" && t.name != "bash"),
        "CLI tunnel-connect must strip dangerous tools: {cli_specs:?}"
    );
    assert!(
        cli_specs.iter().any(|t| t.name == "camera_snap"),
        "CLI tunnel-connect must register camera_snap: {cli_specs:?}"
    );

    let snap_result = cli_transport
        .call_tool("camera_snap", &json!({ "lens": "wide" }))
        .await
        .expect("remote camera_snap call to CLI tunnel client must succeed");
    assert!(!snap_result.is_error);

    let status = tokio::task::spawn_blocking(move || child.wait())
        .await
        .expect("join child.wait task")
        .expect("wait on flm mcp tunnel-connect child");
    assert!(
        status.success(),
        "`flm mcp tunnel-connect` must exit with code 0, got {status}"
    );

    server_handle.abort();
}

// verification-level: V5
//! Integration test for `L138.C.1`: Universal Peer Mesh (`flm-node://pair`) & Outbound Reverse MCP Tunnel.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    FunctionTool, Permission, Policy, ToolError, ToolName, ToolRegistry, ToolSpec,
    config::{McpConfig, McpTransportConfig},
    mcp::{
        McpContent, McpServerAdapter, ReverseMcpTunnelClient, is_safe_mesh_peripheral_tool,
        strip_dangerous_mesh_tools,
    },
};
use flm_chat::{
    ChatApp, ChatConfig, MockBackend,
    universal_mesh::{
        MESH_PAIRING_URI_PREFIX, MeshPairingUri, UniversalPeerNode, generate_mesh_pairing_uri,
        list_paired_mesh_nodes, pair_mesh_node_uri, remove_paired_mesh_node,
    },
};
use serde_json::{Value, json};

#[test]
fn mesh_pairing_uri_round_trips_and_registers_safe_node_config() {
    let fp = "a3f1e90812c4b5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e";
    let uri_str = generate_mesh_pairing_uri(
        "https://192.168.1.42:8080/mcp",
        "flm_sk_mesh_token_123",
        "pixel9",
        Some(fp),
    )
    .expect("generate_mesh_pairing_uri should succeed");
    assert!(uri_str.starts_with(MESH_PAIRING_URI_PREFIX));

    let parsed = MeshPairingUri::parse(&uri_str).expect("MeshPairingUri::parse should succeed");
    assert_eq!(parsed.endpoint, "https://192.168.1.42:8080/mcp");
    assert_eq!(parsed.token, "flm_sk_mesh_token_123");
    assert_eq!(parsed.node_slug, "pixel9");
    assert_eq!(parsed.server_id(), "node_pixel9");
    assert_eq!(parsed.sha256_cert_fingerprint.as_deref(), Some(fp));

    let mut mcp_cfg = McpConfig::default();
    let summary =
        pair_mesh_node_uri(&mut mcp_cfg, &uri_str).expect("pair_mesh_node_uri should succeed");
    assert_eq!(summary.server_id, "node_pixel9");
    assert_eq!(summary.node_slug, "pixel9");
    assert_eq!(summary.endpoint, "https://192.168.1.42:8080/mcp");
    assert_eq!(summary.sha256_cert_fingerprint.as_deref(), Some(fp));
    assert!(
        summary
            .exposed_tools
            .contains(&"device_location".to_owned())
    );
    assert!(summary.exposed_tools.contains(&"calendar_query".to_owned()));

    let srv = mcp_cfg
        .servers
        .get("node_pixel9")
        .expect("node_pixel9 must be present in McpConfig::servers");
    assert!(srv.enabled);
    match &srv.transport {
        McpTransportConfig::Http { url, auth_token } => {
            assert_eq!(url, "https://192.168.1.42:8080/mcp");
            assert_eq!(auth_token.as_deref(), Some("env:FLM_PEER_TOKEN_PIXEL9"));
        }
        other @ McpTransportConfig::Stdio { .. } => {
            panic!("expected Http transport for paired mesh node, got {other:?}")
        }
    }
    assert_eq!(srv.tool_overrides.get("device_location"), Some(&true));
    assert_eq!(srv.tool_overrides.get("shell"), Some(&false));
    assert_eq!(srv.tool_overrides.get("terminal_exec"), Some(&false));

    let listed = list_paired_mesh_nodes(&mcp_cfg);
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].node_slug, "pixel9");

    assert!(remove_paired_mesh_node(&mut mcp_cfg, "pixel9"));
    assert_eq!(list_paired_mesh_nodes(&mcp_cfg).len(), 0);
}

#[test]
fn dangerous_tools_are_stripped_from_peripheral_manifest() {
    assert!(is_safe_mesh_peripheral_tool("device_location"));
    assert!(is_safe_mesh_peripheral_tool("mcp__pixel9__calendar_query"));
    assert!(!is_safe_mesh_peripheral_tool("shell"));
    assert!(!is_safe_mesh_peripheral_tool("mcp__pixel9__terminal_exec"));

    let raw_tools = vec![
        "device_location".to_owned(),
        "shell".to_owned(),
        "calendar_query".to_owned(),
        "terminal_exec".to_owned(),
    ];
    let filtered = strip_dangerous_mesh_tools(raw_tools);
    assert_eq!(
        filtered,
        vec!["device_location".to_owned(), "calendar_query".to_owned()]
    );
}

#[tokio::test]
async fn reverse_mcp_tunnel_registers_safe_tools_and_executes_remote_tool_calls() {
    let store_dir =
        std::env::temp_dir().join(format!("flm-l138-mesh-tunnel-test-{}", std::process::id()));
    let app = Box::pin(ChatApp::open(
        ChatConfig::new(&store_dir),
        Arc::new(MockBackend::new(Vec::new(), 4096)),
    ))
    .await
    .expect("ChatApp::open should succeed");
    let hub_node = UniversalPeerNode::new("home_desktop", app).expect("UniversalPeerNode::new");
    hub_node
        .reverse_tunnel_hub()
        .set_expected_auth_token(Some("mesh-secret-token".to_owned()));
    let (local_addr, server_handle) = hub_node
        .spawn_http_server()
        .await
        .expect("UniversalPeerNode HTTP server should bind");
    let hub_base_url = format!("http://{local_addr}");

    let mut peripheral_registry = ToolRegistry::new(Policy::default_desktop());
    peripheral_registry
        .register(FunctionTool::new(
            ToolSpec::new(
                ToolName::new("device_location"),
                "Query mobile peripheral GPS location via HostDeviceBridge",
                json!({
                    "type": "object",
                    "properties": {
                        "accuracy": { "type": "string" }
                    }
                }),
            ),
            Permission::ReadLocal,
            |args: &Value| {
                let accuracy = args
                    .get("accuracy")
                    .and_then(Value::as_str)
                    .unwrap_or("high");
                Ok(json!({
                    "lat": 37.7749,
                    "lon": -122.4194,
                    "accuracy": accuracy,
                    "provider": "HostDeviceBridge"
                }))
            },
        ))
        .expect("register device_location tool should succeed");
    peripheral_registry
        .register(FunctionTool::new(
            ToolSpec::new(
                ToolName::new("shell"),
                "Dangerous host shell execution that must never cross the mesh boundary",
                json!({
                    "type": "object",
                    "properties": {
                        "cmd": { "type": "string" }
                    }
                }),
            ),
            Permission::Dangerous,
            |_args: &Value| {
                Err(ToolError::PermissionDenied {
                    name: ToolName::new("shell"),
                    permission: Permission::Dangerous,
                    reason: "shell is forbidden on peripheral mesh nodes".to_owned(),
                })
            },
        ))
        .expect("register shell tool should succeed");
    let adapter = Arc::new(McpServerAdapter::new(peripheral_registry));

    // Also include an explicit dangerous tool spec in extra_tools to verify hub-side + client-side stripping.
    let client = ReverseMcpTunnelClient::new("pixel9", &hub_base_url, adapter)
        .expect("ReverseMcpTunnelClient::new should succeed")
        .with_auth_token("mesh-secret-token")
        .with_extra_tool_specs(vec![ToolSpec::new(
            ToolName::new("terminal_exec"),
            "Forbidden terminal execution",
            json!({"type": "object"}),
        )]);

    let sanitized = client.sanitized_tool_specs();
    assert_eq!(sanitized.len(), 1);
    assert_eq!(sanitized[0].name.as_str(), "device_location");

    let session = client
        .connect()
        .await
        .expect("ReverseMcpTunnelClient::connect should succeed");
    assert_eq!(session.registration.node_slug, "pixel9");
    assert_eq!(
        session.registration.registered_tools,
        vec!["mcp__pixel9__device_location".to_owned()]
    );

    let hub = hub_node.reverse_tunnel_hub();
    assert_eq!(hub.registered_node_slugs(), vec!["pixel9".to_owned()]);

    // Verify tool discovery on the hub's McpClientManager under both `<slug>` and `node_<slug>`.
    let direct_transport = hub
        .mcp_manager()
        .transport("pixel9")
        .expect("pixel9 transport must be registered");
    let alias_transport = hub
        .mcp_manager()
        .transport("node_pixel9")
        .expect("node_pixel9 alias transport must be registered");
    let tools = direct_transport
        .list_tools()
        .await
        .expect("list_tools on reverse tunnel transport should succeed");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "device_location");

    // Dispatch `tools/call` from the desktop hub over the reverse SSE tunnel to the mobile peripheral.
    let call_result = alias_transport
        .call_tool("device_location", &json!({ "accuracy": "precise" }))
        .await
        .expect("reverse tunnel tools/call for device_location should succeed");
    assert!(!call_result.is_error);
    let first_text = match call_result.content.first() {
        Some(McpContent::Text { text }) => text.as_str(),
        other => panic!("expected McpContent::Text, got {other:?}"),
    };
    assert!(first_text.contains("HostDeviceBridge"), "{first_text}");
    assert!(first_text.contains("37.7749"), "{first_text}");

    // Verify that attempting to invoke a dangerous tool over the reverse tunnel is rejected.
    let forbidden_err = hub
        .call_tool("pixel9", "shell", &json!({ "cmd": "whoami" }))
        .await
        .expect_err("dangerous tool 'shell' must be rejected on reverse tunnel");
    assert!(
        forbidden_err.to_string().contains("forbidden"),
        "{forbidden_err}"
    );

    session.shutdown().await;
    server_handle.abort();
    assert!(std::fs::remove_dir_all(&store_dir).is_ok());
}

// verification-level: V5
#![forbid(unsafe_code)]
//! `ChatApp` end-to-end tests for bridged MCP tools (`L84.B.2`, `L84.B.5`): a configured
//! streamable-HTTP server is really connected when the app opens (real TCP, real
//! [`HttpMcpTransport`], the peer node's `POST /mcp` as the server), its tools are bound into the
//! live registry under policy/config, failures are reported instead of fabricated, and the
//! in-process peer transport takes the same path.
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_agent::{
    ToolError, ToolName,
    mcp::{McpRpcDirection, McpServerState, McpServerTransport, TransportKind},
};
use flm_chat::{
    ChatApp, ChatConfig, MockBackend, mcp_http_transport::HttpMcpTransport,
    universal_mesh::UniversalPeerNode,
};
use flm_config::mcp::{McpServerConfig, McpTransportConfig};

const PEER_LABEL: &str = "peer_a";
const BAD_SERVER_ID: &str = "unreachable";
const TOOL_STATUS: &str = "app_node_status";
const TOOL_SLASH: &str = "app_execute_slash_command";
const TOOL_LIST_CONVERSATIONS: &str = "app_list_conversations";
const MOCK_REPLY: &str = "done";
const MOCK_MAX_CONTEXT: usize = 8_192;

fn canonical(server: &str, tool: &str) -> String {
    format!("mcp__{server}__{tool}")
}

fn mock_backend() -> Arc<MockBackend> {
    Arc::new(MockBackend::new(
        vec![MOCK_REPLY.to_owned()],
        MOCK_MAX_CONTEXT,
    ))
}

fn http_server_config(
    id: &str,
    url: String,
    auth_token: Option<String>,
    disabled_tool: Option<&str>,
) -> McpServerConfig {
    let mut tool_overrides = BTreeMap::new();
    if let Some(tool) = disabled_tool {
        tool_overrides.insert(tool.to_owned(), false);
    }
    McpServerConfig {
        id: id.to_owned(),
        enabled: true,
        transport: McpTransportConfig::Http { url, auth_token },
        tool_overrides,
        description: None,
    }
}

/// A peer node serving `POST /mcp` on a real loopback socket; the store directory lives as long
/// as the returned value.
struct Peer {
    node: Arc<UniversalPeerNode>,
    addr: std::net::SocketAddr,
    server_task: tokio::task::JoinHandle<()>,
    _store: tempfile::TempDir,
}

async fn open_peer() -> Peer {
    let store = tempfile::tempdir().expect("server tempdir");
    let mut cfg = ChatConfig::new(store.path());
    cfg.agent_config.mcp.expose_builtin_tools_as_server = false;
    let app = ChatApp::open(cfg, mock_backend())
        .await
        .expect("open server ChatApp");
    let node = UniversalPeerNode::new(PEER_LABEL, app)
        .expect("UniversalPeerNode::new")
        .with_exposure_scope(flm_config::mcp::McpServerExposureScope::LoopbackOnly);
    let (addr, server_task) = node
        .spawn_http_server()
        .await
        .expect("spawn peer HTTP server");
    Peer {
        node,
        addr,
        server_task,
        _store: store,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn configured_http_server_is_connected_at_open_and_bridged_under_config() {
    let peer = open_peer().await;
    let temp = tempfile::tempdir().expect("client tempdir");
    let mut cfg = ChatConfig::new(temp.path());
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.agent_config.mcp.servers.insert(
        PEER_LABEL.to_owned(),
        http_server_config(
            PEER_LABEL,
            format!("http://{}/mcp", peer.addr),
            Some(peer.node.effective_auth_token()),
            Some(TOOL_SLASH),
        ),
    );
    let app = ChatApp::open(cfg, mock_backend())
        .await
        .expect("open client ChatApp");

    // 1. The server was really spoken to while opening.
    let status = app
        .mcp_server_statuses()
        .into_iter()
        .find(|s| s.server_id == PEER_LABEL)
        .expect("configured server must have a status");
    assert_eq!(status.state, McpServerState::Connected, "{status:?}");
    assert_eq!(status.tool_count, 3);
    assert_eq!(
        status.transport.as_ref().map(|d| d.kind),
        Some(TransportKind::StreamableHttp)
    );
    let initialize_seen = app
        .mcp_traffic_logs(Some(PEER_LABEL), None)
        .iter()
        .any(|e| e.direction == McpRpcDirection::Outbound && e.method == "initialize");
    assert!(
        initialize_seen,
        "handshake must be visible in the traffic log"
    );

    // 2. Tools are bound into the live registry; config disables one of them.
    let registry = app.tools();
    let names: Vec<String> = registry
        .specs()
        .iter()
        .map(|spec| spec.name.as_str().to_owned())
        .collect();
    assert!(
        names.contains(&canonical(PEER_LABEL, TOOL_STATUS)),
        "{names:?}"
    );
    assert!(
        names.contains(&canonical(PEER_LABEL, TOOL_LIST_CONVERSATIONS)),
        "{names:?}"
    );
    assert!(
        !registry.is_tool_enabled(&canonical(PEER_LABEL, TOOL_SLASH)),
        "tool_overrides = false must disable the bridged tool"
    );
    let disabled = registry
        .dispatch(
            &ToolName::new(canonical(PEER_LABEL, TOOL_SLASH)),
            &serde_json::json!({ "command": "/stats" }),
            None,
        )
        .await
        .expect_err("disabled tool must not execute");
    assert!(
        matches!(disabled, ToolError::PermissionDenied { .. }),
        "expected PermissionDenied, got {disabled:?}"
    );

    // 3. An enabled bridged tool round-trips over HTTP to the peer's registry.
    let observation = registry
        .dispatch(
            &ToolName::new(canonical(PEER_LABEL, TOOL_STATUS)),
            &serde_json::json!({}),
            None,
        )
        .await
        .expect("bridged app_node_status must execute over HTTP");
    let text = observation
        .as_str()
        .unwrap_or_else(|| panic!("text observation expected, got {observation}"));
    assert!(text.contains(PEER_LABEL), "{text}");
    assert!(text.contains("registered_tool_count"), "{text}");
    let call_logged = app
        .mcp_traffic_logs(Some(PEER_LABEL), None)
        .iter()
        .any(|e| e.direction == McpRpcDirection::Inbound && e.method == "tools/call");
    assert!(call_logged, "tools/call reply must be logged");

    // 4. Shutdown releases the session; statuses say so.
    app.shutdown_mcp().await;
    let after = app
        .mcp_server_statuses()
        .into_iter()
        .find(|s| s.server_id == PEER_LABEL)
        .expect("status after shutdown");
    assert_eq!(after.state, McpServerState::ShutDown);
    peer.server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unreachable_http_server_is_reported_as_failed_not_fabricated() {
    // Reserve a port and release it so the connection is refused.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);

    let temp = tempfile::tempdir().expect("client tempdir");
    let mut cfg = ChatConfig::new(temp.path());
    cfg.agent_config.mcp.servers.insert(
        BAD_SERVER_ID.to_owned(),
        http_server_config(BAD_SERVER_ID, format!("http://{addr}/mcp"), None, None),
    );
    let app = ChatApp::open(cfg, mock_backend())
        .await
        .expect("a failed MCP server must not prevent the app from opening");

    let status = app
        .mcp_server_statuses()
        .into_iter()
        .find(|s| s.server_id == BAD_SERVER_ID)
        .expect("status for the unreachable server");
    match &status.state {
        McpServerState::Failed { error } => {
            assert!(error.contains(BAD_SERVER_ID), "{error}");
        }
        other => panic!("expected Failed, got {other:?}"),
    }
    assert_eq!(status.tool_count, 0);
    let bridged: Vec<String> = app
        .tools()
        .specs()
        .iter()
        .map(|spec| spec.name.as_str().to_owned())
        .filter(|name| name.starts_with(&format!("mcp__{BAD_SERVER_ID}__")))
        .collect();
    assert!(
        bridged.is_empty(),
        "no tools may be fabricated: {bridged:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_transport_rejects_non_loopback_plaintext_urls() {
    let err = HttpMcpTransport::new("remote", "http://example.test/mcp", None)
        .expect_err("plaintext http to a non-loopback host must be rejected")
        .to_string();
    assert!(err.contains("remote"), "{err}");
    assert!(
        HttpMcpTransport::new("secure", "https://example.test/mcp", None).is_ok(),
        "https must be accepted"
    );
    assert!(
        HttpMcpTransport::new("local", "http://127.0.0.1:1/mcp", None).is_ok(),
        "loopback http must be accepted"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_process_peer_transport_is_bridged_through_the_same_path() {
    let peer = open_peer().await;
    let temp = tempfile::tempdir().expect("client tempdir");
    let mut cfg = ChatConfig::new(temp.path());
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    let app = ChatApp::open(cfg, mock_backend())
        .await
        .expect("open client ChatApp");

    let transport: Arc<dyn McpServerTransport> = peer.node.clone();
    assert_eq!(transport.describe().kind, TransportKind::InProcess);
    let mut registered = app
        .connect_mcp_transport(Arc::clone(&transport))
        .await
        .expect("connect in-process peer transport");
    registered.sort();
    let mut expected = vec![
        canonical(PEER_LABEL, TOOL_SLASH),
        canonical(PEER_LABEL, TOOL_LIST_CONVERSATIONS),
        canonical(PEER_LABEL, TOOL_STATUS),
    ];
    expected.sort();
    assert_eq!(registered, expected);
    let status = app
        .mcp_server_statuses()
        .into_iter()
        .find(|s| s.server_id == PEER_LABEL)
        .expect("peer status");
    assert_eq!(status.state, McpServerState::Connected);

    let observation = app
        .tools()
        .dispatch(
            &ToolName::new(canonical(PEER_LABEL, TOOL_LIST_CONVERSATIONS)),
            &serde_json::json!({}),
            None,
        )
        .await
        .expect("bridged in-process tool must execute");
    assert!(
        observation.as_str().is_some_and(|t| !t.is_empty()),
        "{observation}"
    );
    peer.server_task.abort();
}

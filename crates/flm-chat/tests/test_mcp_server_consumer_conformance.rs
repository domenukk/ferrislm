// verification-level: V6
//! Integration tests for `L104.D.1`: MCP `2024-11-05` & `2025-03-26` Streamable HTTP Server
//! Conformance (`Mcp-Session-Id` lifecycle across `POST /mcp`, `GET /mcp` with `Last-Event-ID`
//! SSE replay, `DELETE /mcp` session termination + `404 Not Found` on expired session,
//! `202 Accepted` for notifications, `ping`, and `notifications/cancelled` in-flight tool abort).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Duration};

use flm_chat::{
    ChatApp, ChatConfig, MockBackend,
    universal_mesh::{
        UniversalPeerNode,
        mcp_session::{HEADER_LAST_EVENT_ID, HEADER_MCP_SESSION_ID, MCP_PROTOCOL_VERSION_2025},
    },
};
use futures::StreamExt;
use serde_json::{Value, json};

#[tokio::test]
async fn test_mcp_2025_03_26_streamable_http_session_lifecycle_replay_and_cancellation() {
    let store = tempfile::tempdir().expect("server tempdir");
    let app = ChatApp::open(
        ChatConfig::new(store.path()),
        Arc::new(MockBackend::new(Vec::new(), 4096)),
    )
    .await
    .expect("init ChatApp");
    let peer = UniversalPeerNode::new("conformance_peer", app)
        .expect("UniversalPeerNode::new")
        .with_exposure_scope(flm_config::mcp::McpServerExposureScope::LoopbackOnly);
    let peer_token = peer.effective_auth_token();
    let (addr, server_handle) = peer
        .spawn_http_server()
        .await
        .expect("spawn UniversalPeerNode HTTP server");
    let mcp_url = format!("http://{addr}/mcp");
    let mut default_headers = reqwest::header::HeaderMap::new();
    default_headers.insert(
        reqwest::header::AUTHORIZATION,
        reqwest::header::HeaderValue::from_str(&format!("Bearer {peer_token}"))
            .expect("valid bearer header"),
    );
    let client = reqwest::Client::builder()
        .default_headers(default_headers)
        .build()
        .expect("build conformance client");

    // 1. POST /mcp `initialize` requesting protocolVersion "2025-03-26"
    let init_resp = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION_2025,
                "capabilities": {},
                "clientInfo": { "name": "claude-desktop-conformance", "version": "1.0.0" }
            }
        }))
        .send()
        .await
        .expect("send initialize");
    assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
    let session_id = init_resp
        .headers()
        .get(HEADER_MCP_SESSION_ID)
        .expect("initialize must return Mcp-Session-Id header")
        .to_str()
        .expect("valid ASCII session_id")
        .to_owned();
    assert!(session_id.starts_with("mcp-sess-conformance_peer-"));
    let init_json: Value = init_resp.json().await.expect("parse initialize JSON");
    assert_eq!(
        init_json["result"]["protocolVersion"],
        MCP_PROTOCOL_VERSION_2025
    );

    // 2. POST /mcp `notifications/initialized` -> MUST return HTTP 202 Accepted with empty body
    let notif_resp = client
        .post(&mcp_url)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .expect("send notifications/initialized");
    assert_eq!(notif_resp.status(), reqwest::StatusCode::ACCEPTED);
    let notif_body = notif_resp.bytes().await.expect("read 202 body");
    assert!(
        notif_body.is_empty(),
        "202 Accepted notification response body must be empty"
    );

    // 3. POST /mcp `ping` -> MUST return 200 OK with empty result `{}`
    let ping_resp = client
        .post(&mcp_url)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "ping"
        }))
        .send()
        .await
        .expect("send ping");
    assert_eq!(ping_resp.status(), reqwest::StatusCode::OK);
    let ping_json: Value = ping_resp.json().await.expect("parse ping JSON");
    assert_eq!(ping_json["id"], 2);
    assert_eq!(ping_json["result"], json!({}));

    // 4. POST /mcp `tools/list` and `tools/call` (recording events seq 2, 3, 4 in session replay log)
    let list_resp = client
        .post(&mcp_url)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await
        .expect("send tools/list");
    assert_eq!(list_resp.status(), reqwest::StatusCode::OK);
    let list_json: Value = list_resp.json().await.expect("parse tools/list JSON");
    let tools = list_json["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert!(tools.len() >= 3);

    // 5. GET /mcp with Mcp-Session-Id and Last-Event-ID: <session_id>:1 -> replays missed events (seq > 1)
    let get_sse_resp = client
        .get(&mcp_url)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .header(HEADER_LAST_EVENT_ID, format!("{session_id}:1"))
        .send()
        .await
        .expect("send GET /mcp SSE");
    assert_eq!(get_sse_resp.status(), reqwest::StatusCode::OK);
    let mut sse_stream = get_sse_resp.bytes_stream();
    let mut replayed_sse = String::new();
    while let Ok(Some(Ok(chunk))) =
        tokio::time::timeout(Duration::from_millis(120), sse_stream.next()).await
    {
        replayed_sse.push_str(&String::from_utf8_lossy(&chunk));
        if replayed_sse.contains("app_node_status") {
            break;
        }
    }
    drop(sse_stream);
    assert!(
        replayed_sse.contains(&format!("id: {session_id}:2"))
            && replayed_sse.contains("app_node_status"),
        "GET /mcp with Last-Event-ID must replay missed session JSON-RPC responses; got: {replayed_sse}"
    );

    verify_mcp_cancellation_and_session_delete(&client, &mcp_url, &session_id, &peer).await;

    server_handle.abort();
}

async fn verify_mcp_cancellation_and_session_delete(
    client: &reqwest::Client,
    mcp_url: &str,
    session_id: &str,
    peer: &Arc<UniversalPeerNode>,
) {
    // 6. Start a slow `tools/call` (id: 99, simulate_delay_ms: 5000) and cancel it via `notifications/cancelled`
    let client_for_slow = client.clone();
    let url_for_slow = mcp_url.to_owned();
    let sid_for_slow = session_id.to_owned();
    let slow_task = tokio::spawn(async move {
        client_for_slow
            .post(&url_for_slow)
            .header(HEADER_MCP_SESSION_ID, &sid_for_slow)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "app_node_status",
                    "arguments": {
                        "caller": "slow_cancellable",
                        "simulate_delay_ms": 5000
                    }
                }
            }))
            .send()
            .await
            .expect("send slow tools/call")
            .json::<Value>()
            .await
            .expect("parse slow tools/call response")
    });

    // Give slow request 40ms to register as in-flight, then send notifications/cancelled
    tokio::time::sleep(Duration::from_millis(40)).await;
    let cancel_started = std::time::Instant::now();
    let cancel_notif = client
        .post(mcp_url)
        .header(HEADER_MCP_SESSION_ID, session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {
                "requestId": 99,
                "reason": "User pressed Stop in MCP Inspector"
            }
        }))
        .send()
        .await
        .expect("send notifications/cancelled");
    assert_eq!(cancel_notif.status(), reqwest::StatusCode::ACCEPTED);

    let cancelled_rpc = tokio::time::timeout(Duration::from_millis(500), slow_task)
        .await
        .expect("slow_task must abort within 500ms of notifications/cancelled")
        .expect("slow_task join");
    assert!(
        cancel_started.elapsed() < Duration::from_millis(500),
        "Cancellation took too long: {:?}",
        cancel_started.elapsed()
    );
    assert_eq!(cancelled_rpc["id"], 99);
    assert_eq!(cancelled_rpc["error"]["code"], -32800);
    assert_eq!(peer.sessions().cancelled_tool_call_count(), 1);

    // 7. DELETE /mcp with Mcp-Session-Id -> terminates session (204 No Content), subsequent requests -> 404 Not Found
    let del_resp = client
        .delete(mcp_url)
        .header(HEADER_MCP_SESSION_ID, session_id)
        .send()
        .await
        .expect("send DELETE /mcp");
    assert_eq!(del_resp.status(), reqwest::StatusCode::NO_CONTENT);

    let post_after_delete = client
        .post(mcp_url)
        .header(HEADER_MCP_SESSION_ID, session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 100,
            "method": "ping"
        }))
        .send()
        .await
        .expect("send POST after DELETE");
    assert_eq!(post_after_delete.status(), reqwest::StatusCode::NOT_FOUND);

    let get_after_delete = client
        .get(mcp_url)
        .header(HEADER_MCP_SESSION_ID, session_id)
        .send()
        .await
        .expect("send GET after DELETE");
    assert_eq!(get_after_delete.status(), reqwest::StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_universal_peer_node_mcp_exposure_scope_and_auth_token_enforcement() {
    use flm_config::{ConfigPatch, mcp::McpServerExposureScope};

    let store = tempfile::tempdir().expect("server tempdir");
    let app = ChatApp::open(
        ChatConfig::new(store.path()),
        Arc::new(MockBackend::new(Vec::new(), 4096)),
    )
    .await
    .expect("init ChatApp");

    // 1. Configure LoopbackOnly exposure and an MCP server auth token via ConfigPatch
    app.inner()
        .config_service
        .apply(ConfigPatch::McpServerExposureScope(
            McpServerExposureScope::LoopbackOnly,
        ))
        .await
        .expect("set LoopbackOnly exposure scope");
    app.inner()
        .config_service
        .apply(ConfigPatch::McpServerAuthToken(Some(
            "peer-secret-token-77".to_owned(),
        )))
        .await
        .expect("set server_auth_token");

    let peer = UniversalPeerNode::new("auth_conformance_peer", app.clone())
        .expect("UniversalPeerNode::new");
    let (addr, server_handle) = peer
        .spawn_http_server()
        .await
        .expect("spawn UniversalPeerNode HTTP server");
    let mcp_url = format!("http://{addr}/mcp");
    let client = reqwest::Client::new();

    // 2. Unauthenticated initialize -> rejected with -32001 and no session header created
    let unauth_resp = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION_2025,
                "capabilities": {},
                "clientInfo": { "name": "unauth-probe", "version": "1.0.0" }
            }
        }))
        .send()
        .await
        .expect("send unauth initialize");
    assert!(
        unauth_resp.headers().get(HEADER_MCP_SESSION_ID).is_none(),
        "unauthenticated initialize must not mint Mcp-Session-Id"
    );
    let unauth_json: Value = unauth_resp.json().await.expect("parse unauth JSON");
    assert_eq!(unauth_json["error"]["code"], -32001);

    // 3. Authenticated initialize via HTTP Authorization: Bearer <token> -> succeeds
    let auth_init = client
        .post(&mcp_url)
        .header("Authorization", "Bearer peer-secret-token-77")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION_2025,
                "capabilities": {},
                "clientInfo": { "name": "auth-probe", "version": "1.0.0" }
            }
        }))
        .send()
        .await
        .expect("send auth initialize");
    let session_id = auth_init
        .headers()
        .get(HEADER_MCP_SESSION_ID)
        .expect("authenticated initialize must return Mcp-Session-Id")
        .to_str()
        .expect("valid ASCII session_id")
        .to_owned();

    // 4. tools/list with X-Mcp-Token header -> exposes agent ToolRegistry tools (calculator) but NEVER shell
    let list_json: Value = client
        .post(&mcp_url)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .header("X-Mcp-Token", "peer-secret-token-77")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await
        .expect("send tools/list")
        .json()
        .await
        .expect("parse tools/list JSON");
    let tool_names: Vec<&str> = list_json["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    assert!(
        tool_names.contains(&"calculator"),
        "LoopbackOnly exposure must expose built-in calculator tool; got: {tool_names:?}"
    );
    assert!(
        !tool_names.contains(&"shell"),
        "Permission::Dangerous (`shell`) must never be exposed over MCP"
    );

    // 5. tools/call `calculator` over HTTP MCP succeeds
    let calc_json: Value = client
        .post(&mcp_url)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .header("Authorization", "Bearer peer-secret-token-77")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "calculator",
                "arguments": { "expression": "9 * 9" }
            }
        }))
        .send()
        .await
        .expect("send calculator tools/call")
        .json()
        .await
        .expect("parse calculator response");
    assert_eq!(calc_json["result"]["isError"], false);
    let calc_text = calc_json["result"]["content"][0]["text"]
        .as_str()
        .expect("calculator content text");
    assert!(calc_text.contains("81"), "expected 81, got: {calc_text}");

    // 6. Switch exposure scope to Disabled -> agent ToolRegistry tools (`calculator`) are hidden and rejected
    app.inner()
        .config_service
        .apply(ConfigPatch::McpServerExposureScope(
            McpServerExposureScope::Disabled,
        ))
        .await
        .expect("set Disabled exposure scope");

    let disabled_list: Value = client
        .post(&mcp_url)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .header("Authorization", "Bearer peer-secret-token-77")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await
        .expect("send tools/list when disabled")
        .json()
        .await
        .expect("parse disabled tools/list");
    let disabled_names: Vec<&str> = disabled_list["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    assert!(
        !disabled_names.contains(&"calculator"),
        "Disabled exposure scope must hide ToolRegistry tools; got: {disabled_names:?}"
    );

    let disabled_call: Value = client
        .post(&mcp_url)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .header("Authorization", "Bearer peer-secret-token-77")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "calculator",
                "arguments": { "expression": "9 * 9" }
            }
        }))
        .send()
        .await
        .expect("send calculator tools/call when disabled")
        .json()
        .await
        .expect("parse disabled tools/call");
    assert_eq!(disabled_call["result"]["isError"], true);

    server_handle.abort();
}

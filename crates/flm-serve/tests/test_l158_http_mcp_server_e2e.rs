// verification-level: V5
//! End-to-end integration tests for `POST /mcp` Streamable HTTP JSON-RPC Server & Scoped `McpServerAdapter`.
//!
//! Enforces `docs/agent/mcp.md` §3.1, §5.3, `L158.D.2`:
//! 1. `initialize` capability handshake.
//! 2. `tools/list` returning non-dangerous tools and excluding `shell` (`Permission::Dangerous`).
//! 3. Authorized `tools/call` with session conversation ID (`mcp-session-id` / `x-mcp-session-id`).
//! 4. 403 Forbidden when `McpServerExposureScope::Disabled`.
//! 5. 403 Forbidden when `McpServerExposureScope::UnixSocketOnly` rejects TCP connections.
//! 6. 403 Forbidden when `McpServerExposureScope::LoopbackOnly` rejects non-loopback IPs.
//! 7. 401 Unauthorized when missing or mismatched Bearer token (`Authorization: Bearer <token>` or `X-Mcp-Token: <token>`).
//! 8. Gate R red-before-green security proof (denial of `Permission::Dangerous` shell invocations).

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::Arc,
};

use axum::{
    body::Body,
    extract::ConnectInfo,
    http::{HeaderMap, HeaderName, HeaderValue, Request, StatusCode, header},
};
use flm_config::mcp::{McpConfig, McpServerExposureScope};
use flm_serve::{
    AppState, InferenceBackend, ServeConfig, TransportSource,
    api::mcp::{HEADER_MCP_SESSION_ID, HEADER_X_MCP_SESSION_ID, HEADER_X_MCP_TOKEN, PATH_MCP},
    build_router,
};
use flm_testkit::MockBackend;
use tower::ServiceExt;

const TEST_MODEL: &str = "test-mcp-model";
const TEST_VALID_TOKEN: &str = "flm_mcp_secret_token_12345";
const TEST_INVALID_TOKEN: &str = "flm_mcp_wrong_token";
const TEST_SESSION_ID: &str = "conv_mcp_session_alpha";
const TEST_ALT_SESSION_ID: &str = "conv_mcp_session_beta";
const CONTENT_TYPE_JSON: &str = "application/json";
const METHOD_INITIALIZE: &str = "initialize";
const METHOD_TOOLS_LIST: &str = "tools/list";
const METHOD_TOOLS_CALL: &str = "tools/call";
const METHOD_PING: &str = "ping";
const METHOD_UNKNOWN: &str = "custom/unknown_method";
const TOOL_BATCH: &str = "batch";
const TOOL_CALCULATOR: &str = "calculator";
const TOOL_SHELL: &str = "shell";
const MAX_TEST_BODY_BYTES: usize = 1_048_576;

const REMOTE_IP_BYTES: [u8; 4] = [192, 168, 1, 100];
const LOOPBACK_IP_BYTES: [u8; 4] = [127, 0, 0, 1];
const TEST_PORT: u16 = 8080;

fn build_test_router(mcp_config: Option<McpConfig>) -> axum::Router {
    let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new(TEST_MODEL));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let router = build_router(state);
    if let Some(cfg) = mcp_config {
        router.layer(axum::Extension(cfg))
    } else {
        router
    }
}

async fn execute_post_mcp(
    app: &axum::Router,
    payload: &str,
    session_header: Option<(&str, &str)>,
    auth_header: Option<(&str, &str)>,
    connect_addr: Option<SocketAddr>,
    is_unix_socket: bool,
) -> (StatusCode, serde_json::Value, HeaderMap) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(PATH_MCP)
        .header(header::HOST, format!("127.0.0.1:{TEST_PORT}"))
        .header(header::CONTENT_TYPE, CONTENT_TYPE_JSON);

    if let Some((name, val)) = session_header {
        let header_name = HeaderName::try_from(name).expect("valid session header name");
        builder = builder.header(
            header_name,
            HeaderValue::from_str(val).expect("valid session header value"),
        );
    }

    if let Some((name, val)) = auth_header {
        let header_name = HeaderName::try_from(name).expect("valid auth header name");
        builder = builder.header(
            header_name,
            HeaderValue::from_str(val).expect("valid auth header value"),
        );
    }

    let mut req = builder
        .body(Body::from(payload.to_owned()))
        .expect("build request");

    if is_unix_socket {
        req.extensions_mut()
            .insert(TransportSource::UnixDomainSocket);
    }

    if let Some(addr) = connect_addr {
        req.extensions_mut().insert(ConnectInfo(addr));
    }

    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("execute oneshot request");
    let status = resp.status();
    let headers = resp.headers().clone();

    let bytes = axum::body::to_bytes(resp.into_body(), MAX_TEST_BODY_BYTES)
        .await
        .expect("read body");

    let val = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, val, headers)
}

#[tokio::test]
async fn test_mcp_initialize_capability_handshake() {
    let router = build_test_router(None);
    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": METHOD_INITIALIZE,
        "params": {}
    })
    .to_string();

    let (status, body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        None,
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)),
            TEST_PORT,
        )),
        false,
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"], 1);
    assert!(body["result"]["protocolVersion"].is_string());
    assert_eq!(body["result"]["serverInfo"]["name"], "ferrislm");
    assert!(body["result"]["capabilities"]["tools"].is_object());
}

#[tokio::test]
async fn test_mcp_tools_list_excludes_dangerous_tools() {
    let router = build_test_router(None);
    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": METHOD_TOOLS_LIST,
        "params": {}
    })
    .to_string();

    let (status, body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        None,
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)),
            TEST_PORT,
        )),
        false,
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    let tools = body["result"]["tools"]
        .as_array()
        .expect("tools array in result");
    assert!(
        !tools.is_empty(),
        "tools list should contain built-in tools"
    );

    let has_calculator = tools.iter().any(|t| t["name"] == TOOL_CALCULATOR);
    assert!(
        has_calculator,
        "tools/list must include safe Pure 'calculator' tool"
    );

    let has_batch = tools.iter().any(|t| t["name"] == TOOL_BATCH);
    assert!(
        !has_batch,
        "meta-execution tool ('batch') must be excluded from MCP tools/list under default policy"
    );

    let has_shell = tools.iter().any(|t| t["name"] == TOOL_SHELL);
    assert!(
        !has_shell,
        "Permission::Dangerous tool ('shell') must NEVER appear in MCP tools/list (§3.3 rule 3)"
    );
}

#[tokio::test]
async fn test_mcp_authorized_tools_call_with_session_conv_id() {
    let router = build_test_router(None);
    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": METHOD_TOOLS_CALL,
        "params": {
            "name": TOOL_CALCULATOR,
            "arguments": {
                "expression": "6 * 7"
            }
        }
    })
    .to_string();

    let (status, body, headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        Some((HEADER_MCP_SESSION_ID, TEST_SESSION_ID)),
        None,
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)),
            TEST_PORT,
        )),
        false,
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"], 3);
    assert_eq!(body["result"]["isError"], false);
    assert!(body["result"]["content"].is_array());

    let returned_session = headers
        .get(HEADER_MCP_SESSION_ID)
        .and_then(|v| v.to_str().ok());
    assert_eq!(
        returned_session,
        Some(TEST_SESSION_ID),
        "Response header mcp-session-id must match requested session"
    );
}

#[tokio::test]
async fn test_mcp_tools_call_with_alt_session_header() {
    let router = build_test_router(None);
    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": METHOD_TOOLS_CALL,
        "params": {
            "name": TOOL_CALCULATOR,
            "arguments": {
                "expression": "6 * 7"
            }
        }
    })
    .to_string();

    let (status, body, headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        Some((HEADER_X_MCP_SESSION_ID, TEST_ALT_SESSION_ID)),
        None,
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)),
            TEST_PORT,
        )),
        false,
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"], 4);
    assert_eq!(body["result"]["isError"], false);

    let returned_session = headers
        .get(HEADER_MCP_SESSION_ID)
        .and_then(|v| v.to_str().ok());
    assert_eq!(
        returned_session,
        Some(TEST_ALT_SESSION_ID),
        "Response header mcp-session-id must reflect x-mcp-session-id"
    );
}

#[tokio::test]
async fn test_mcp_exposure_scope_disabled_returns_403() {
    let cfg = McpConfig {
        server_exposure_scope: McpServerExposureScope::Disabled,
        ..Default::default()
    };
    let router = build_test_router(Some(cfg));

    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": METHOD_INITIALIZE,
        "params": {}
    })
    .to_string();

    let (status, body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        None,
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)),
            TEST_PORT,
        )),
        false,
    )
    .await;

    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "McpServerExposureScope::Disabled must return 403 Forbidden"
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("disabled"),
        "Error message must cite disabled exposure scope"
    );
}

#[tokio::test]
async fn test_mcp_exposure_scope_unix_socket_only_rejects_tcp_with_403() {
    let cfg = McpConfig {
        server_exposure_scope: McpServerExposureScope::UnixSocketOnly,
        ..Default::default()
    };
    let router = build_test_router(Some(cfg));

    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": METHOD_INITIALIZE,
        "params": {}
    })
    .to_string();

    // TCP request (even on loopback) must be rejected with 403
    let (tcp_status, tcp_body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        None,
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)),
            TEST_PORT,
        )),
        false,
    )
    .await;

    assert_eq!(
        tcp_status,
        StatusCode::FORBIDDEN,
        "McpServerExposureScope::UnixSocketOnly must reject TCP requests with 403"
    );
    assert!(
        tcp_body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("unix_socket_only")
    );

    // Unix Domain Socket request must succeed
    let (unix_status, unix_body, _headers) =
        execute_post_mcp(&router, &rpc_payload, None, None, None, true).await;

    assert_eq!(
        unix_status,
        StatusCode::OK,
        "Unix socket request must succeed under UnixSocketOnly scope"
    );
    assert_eq!(unix_body["id"], 6);
}

#[tokio::test]
async fn test_mcp_exposure_scope_loopback_only_rejects_remote_ip_with_403() {
    let cfg = McpConfig {
        server_exposure_scope: McpServerExposureScope::LoopbackOnly,
        ..Default::default()
    };
    let router = build_test_router(Some(cfg));

    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": METHOD_INITIALIZE,
        "params": {}
    })
    .to_string();

    // Non-loopback LAN request must be rejected with 403
    let (remote_status, remote_body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        None,
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::from(REMOTE_IP_BYTES)),
            TEST_PORT,
        )),
        false,
    )
    .await;

    assert_eq!(
        remote_status,
        StatusCode::FORBIDDEN,
        "LoopbackOnly scope must reject non-loopback IP with 403 Forbidden"
    );
    assert!(
        remote_body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("loopback_only")
    );

    // Loopback IP request must succeed
    let (loop_status, loop_body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        None,
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)),
            TEST_PORT,
        )),
        false,
    )
    .await;

    assert_eq!(loop_status, StatusCode::OK);
    assert_eq!(loop_body["id"], 7);
}

#[tokio::test]
async fn test_mcp_bearer_auth_token_enforcement_and_headers() {
    let cfg = McpConfig {
        server_auth_token: Some(TEST_VALID_TOKEN.to_owned()),
        ..Default::default()
    };
    let router = build_test_router(Some(cfg));

    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 8,
        "method": METHOD_INITIALIZE,
        "params": {}
    })
    .to_string();

    let loopback_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)), TEST_PORT);

    // 1. Missing auth token -> 401 Unauthorized
    let (status_no_auth, _body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        None,
        Some(loopback_addr),
        false,
    )
    .await;
    assert_eq!(status_no_auth, StatusCode::UNAUTHORIZED);

    // 2. Invalid auth token -> 401 Unauthorized
    let bad_bearer = format!("Bearer {TEST_INVALID_TOKEN}");
    let (status_bad_auth, _body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        Some(("authorization", &bad_bearer)),
        Some(loopback_addr),
        false,
    )
    .await;
    assert_eq!(status_bad_auth, StatusCode::UNAUTHORIZED);

    // 3. Valid Bearer auth token -> 200 OK
    let good_bearer = format!("Bearer {TEST_VALID_TOKEN}");
    let (status_good_auth, body_good, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        Some(("authorization", &good_bearer)),
        Some(loopback_addr),
        false,
    )
    .await;
    assert_eq!(status_good_auth, StatusCode::OK);
    assert_eq!(body_good["id"], 8);

    // 4. Valid X-Mcp-Token header -> 200 OK
    let (status_x_token, body_x, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        Some((HEADER_X_MCP_TOKEN, TEST_VALID_TOKEN)),
        Some(loopback_addr),
        false,
    )
    .await;
    assert_eq!(status_x_token, StatusCode::OK);
    assert_eq!(body_x["id"], 8);
}

#[tokio::test]
async fn test_mcp_general_scope_unconditionally_requires_bearer_auth() {
    let cfg = McpConfig {
        server_exposure_scope: McpServerExposureScope::General,
        server_auth_token: Some(TEST_VALID_TOKEN.to_owned()),
        ..Default::default()
    };
    let router = build_test_router(Some(cfg));

    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": METHOD_INITIALIZE,
        "params": {}
    })
    .to_string();

    let remote_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::from(REMOTE_IP_BYTES)), TEST_PORT);

    // Request without token on General scope -> 401 Unauthorized
    let (no_auth_status, _body, _headers) =
        execute_post_mcp(&router, &rpc_payload, None, None, Some(remote_addr), false).await;
    assert_eq!(no_auth_status, StatusCode::UNAUTHORIZED);

    // Request with valid token on General scope -> 200 OK
    let good_bearer = format!("Bearer {TEST_VALID_TOKEN}");
    let (auth_status, body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        Some(("authorization", &good_bearer)),
        Some(remote_addr),
        false,
    )
    .await;
    assert_eq!(auth_status, StatusCode::OK);
    assert_eq!(body["id"], 9);
}

#[tokio::test]
async fn test_gate_r_dangerous_tool_rejected_over_mcp() {
    // Gate R red-before-green verification:
    // Calling 'shell' over MCP must fail with permission denied.
    let router = build_test_router(None);
    let rpc_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": METHOD_TOOLS_CALL,
        "params": {
            "name": TOOL_SHELL,
            "arguments": {
                "command": "echo gate_r_exploit"
            }
        }
    })
    .to_string();

    let loopback_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)), TEST_PORT);

    let (status, body, _headers) = execute_post_mcp(
        &router,
        &rpc_payload,
        None,
        None,
        Some(loopback_addr),
        false,
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    // JSON-RPC level error reporting permission denial
    assert_eq!(
        body["result"]["isError"], true,
        "Gate R verification failed: shell tool call over MCP must be denied"
    );
    let content_text = body["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        content_text.contains("Dangerous") || content_text.contains("denied"),
        "Gate R verification: response must cite dangerous permission or policy denial"
    );
}

#[tokio::test]
async fn test_mcp_ping_and_unknown_method() {
    let router = build_test_router(None);
    let loopback_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::from(LOOPBACK_IP_BYTES)), TEST_PORT);

    // 1. ping
    let ping_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 11,
        "method": METHOD_PING,
        "params": {}
    })
    .to_string();

    let (status, body, _headers) = execute_post_mcp(
        &router,
        &ping_payload,
        None,
        None,
        Some(loopback_addr),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"], 11);
    assert_eq!(body["result"], serde_json::json!({}));

    // 2. unknown method
    let unknown_payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 12,
        "method": METHOD_UNKNOWN,
        "params": {}
    })
    .to_string();

    let (status, body, _headers) = execute_post_mcp(
        &router,
        &unknown_payload,
        None,
        None,
        Some(loopback_addr),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["id"], 12);
    assert_eq!(body["error"]["code"], -32601);
}

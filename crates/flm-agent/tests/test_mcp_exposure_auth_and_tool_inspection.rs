// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end verification of:
//! 1. MCP server exposure scopes (`Disabled`, `UnixSocketOnly`, `LoopbackOnly`, `General`)
//!    and optional constant-time MCP server auth token (`[mcp].server_auth_token`).
//! 2. Live MCP server connection probing (`initialize` + `tools/list`), RTT & traffic logging,
//!    diving into discovered tool schemas, per-tool enable/disable (`tool_overrides`),
//!    exclusion of `Permission::Dangerous` (`shell`), and live `tools/call` execution over HTTP.
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
    time::Duration,
};

use flm_agent::{
    Policy, ToolError, ToolName, ToolRegistry,
    mcp::{
        McpClientManager, McpError, McpServerAdapter, McpServerState,
        transport::jsonrpc::{JsonRpcError, JsonRpcId, JsonRpcRequest, JsonRpcResponse},
    },
    tools::{CalculatorTool, FileReadTool, ListDirTool, ShellTool},
};
use flm_config::mcp::{McpConfig, McpServerConfig, McpServerExposureScope, McpTransportConfig};
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::TcpListener,
};

/// Evaluates a JSON-RPC MCP request against `McpConfig` exposure scope + `server_auth_token`
/// and dispatches authorized calls to `McpServerAdapter`, mirroring `UniversalPeerNode` and
/// `handle_embedded_mcp_jsonrpc`.
async fn dispatch_mcp_with_policy(
    mcp_cfg: &McpConfig,
    adapter: &McpServerAdapter,
    raw_json: &str,
    presented_token: Option<&str>,
    is_loopback: bool,
    is_unix_socket: bool,
) -> String {
    let parsed_val: serde_json::Value =
        serde_json::from_str(raw_json).unwrap_or(serde_json::Value::Null);
    let req_id = parsed_val.get("id").and_then(|v| match v {
        serde_json::Value::Number(n) => n.as_i64().map(JsonRpcId::Number),
        serde_json::Value::String(s) => Some(JsonRpcId::Text(s.clone())),
        _ => None,
    });
    let effective_token = presented_token.or_else(|| {
        parsed_val
            .get("params")
            .and_then(|p| p.get("_meta"))
            .and_then(|m| m.get("authToken"))
            .and_then(serde_json::Value::as_str)
    });

    if !mcp_cfg.verify_server_auth_token(effective_token) {
        let resp = JsonRpcResponse::failure(
            req_id,
            JsonRpcError::new(
                -32001,
                "Unauthorized MCP request: missing or invalid MCP auth token ([mcp].server_auth_token)",
            ),
        );
        return match serde_json::to_string(&resp) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "serialize auth error");
                "{}".to_owned()
            }
        };
    }

    let scope = mcp_cfg.effective_exposure_scope();
    let scope_allowed = match scope {
        McpServerExposureScope::Disabled => false,
        McpServerExposureScope::UnixSocketOnly => is_unix_socket,
        McpServerExposureScope::LoopbackOnly => is_unix_socket || is_loopback,
        McpServerExposureScope::General => true,
    };
    if !scope_allowed {
        let msg = match scope {
            McpServerExposureScope::Disabled => {
                "MCP server exposure is disabled ([mcp].server_exposure_scope = \"disabled\")"
            }
            McpServerExposureScope::UnixSocketOnly => {
                "MCP server is restricted to Unix domain sockets / local stdio ([mcp].server_exposure_scope = \"unix_socket_only\")"
            }
            McpServerExposureScope::LoopbackOnly => {
                "MCP server is restricted to localhost loopback ([mcp].server_exposure_scope = \"loopback_only\")"
            }
            McpServerExposureScope::General => "MCP server access denied",
        };
        let resp = JsonRpcResponse::failure(req_id, JsonRpcError::new(-32003, msg));
        return match serde_json::to_string(&resp) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "serialize scope error");
                "{}".to_owned()
            }
        };
    }

    let Ok(rpc_req) = serde_json::from_str::<JsonRpcRequest>(raw_json) else {
        let resp = JsonRpcResponse::failure(req_id, JsonRpcError::new(-32700, "Parse error"));
        return match serde_json::to_string(&resp) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "serialize parse error");
                "{}".to_owned()
            }
        };
    };
    let resp = adapter.handle_jsonrpc_request(&rpc_req).await;
    match serde_json::to_string(&resp) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "serialize response error");
            "{}".to_owned()
        }
    }
}

fn build_test_adapter(
    workspace: &std::path::Path,
) -> Result<Arc<McpServerAdapter>, Box<dyn std::error::Error>> {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let sandbox = flm_agent::tools::FsSandbox::new(workspace)?;
    registry.register_or_replace(Arc::new(CalculatorTool::new()))?;
    registry.register_or_replace(Arc::new(FileReadTool::new(sandbox.clone())))?;
    registry.register_or_replace(Arc::new(ListDirTool::new(sandbox)))?;
    registry.register_or_replace(Arc::new(ShellTool::new(flm_config::FlmConfig::default())))?;
    Ok(Arc::new(McpServerAdapter::new(registry)))
}

/// Spawns a lightweight HTTP/1.1 MCP endpoint on `127.0.0.1:0` backed by `shared_cfg` and `adapter`.
async fn spawn_http_mcp_test_server(
    shared_cfg: Arc<RwLock<McpConfig>>,
    adapter: Arc<McpServerAdapter>,
) -> std::io::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        while let Ok((mut stream, peer_addr)) = listener.accept().await {
            let cfg_clone = Arc::clone(&shared_cfg);
            let adapter_clone = Arc::clone(&adapter);
            tokio::spawn(async move {
                let mut buf = Vec::with_capacity(4096);
                let mut chunk = [0u8; 4096];
                let mut expected_total_len: Option<usize> = None;

                loop {
                    let n = match stream.read(&mut chunk).await {
                        Ok(0) => break,
                        Ok(n) => n,
                        Err(err) => {
                            tracing::debug!(error = %err, "stream read error");
                            return;
                        }
                    };
                    buf.extend_from_slice(&chunk[..n]);

                    if expected_total_len.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let header_bytes = &buf[..pos];
                        let headers_str = String::from_utf8_lossy(header_bytes);
                        let mut content_length = 0usize;
                        for line in headers_str.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                                && let Ok(cl) = v.trim().parse::<usize>()
                            {
                                content_length = cl;
                            }
                        }
                        expected_total_len = Some(pos + 4 + content_length);
                    }

                    if let Some(total) = expected_total_len
                        && buf.len() >= total
                    {
                        break;
                    }
                }

                if buf.is_empty() {
                    return;
                }

                let raw = String::from_utf8_lossy(&buf);
                let (headers_str, body_str) = raw.split_once("\r\n\r\n").unwrap_or(("", &raw));
                let mut token: Option<String> = None;
                for line in headers_str.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim().to_ascii_lowercase();
                        let val = v.trim();
                        if key == "x-mcp-token" || key == "x-flm-mcp-token" {
                            token = Some(val.to_owned());
                            break;
                        } else if key == "authorization" {
                            token = Some(
                                val.strip_prefix("Bearer ")
                                    .or_else(|| val.strip_prefix("bearer "))
                                    .unwrap_or(val)
                                    .trim()
                                    .to_owned(),
                            );
                        }
                    }
                }
                let trimmed_body = body_str.trim();
                let http_reply = if trimmed_body.contains("\"notifications/initialized\"") {
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".to_owned()
                } else {
                    let cfg_snapshot = match cfg_clone.read() {
                        Ok(guard) => guard.clone(),
                        Err(err) => {
                            tracing::debug!(error = %err, "read cfg lock poisoned");
                            return;
                        }
                    };
                    let response_json = dispatch_mcp_with_policy(
                        &cfg_snapshot,
                        &adapter_clone,
                        trimmed_body,
                        token.as_deref(),
                        peer_addr.ip().is_loopback(),
                        false,
                    )
                    .await;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        response_json.len(),
                        response_json
                    )
                };

                if let Err(err) = stream.write_all(http_reply.as_bytes()).await {
                    tracing::debug!(error = %err, "write mcp http reply failed");
                }
                if let Err(err) = stream.flush().await {
                    tracing::debug!(error = %err, "flush mcp stream failed");
                }
                if let Err(err) = stream.shutdown().await {
                    tracing::debug!(error = %err, "shutdown mcp stream failed");
                }
                let mut drain = [0u8; 128];
                while let Ok(n) = stream.read(&mut drain).await {
                    if n == 0 {
                        break;
                    }
                }
            });
        }
    });
    Ok(format!("http://{addr}/mcp"))
}

#[tokio::test]
async fn test_mcp_exposure_scopes_auth_token_and_tool_inspection_e2e() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        temp_dir.path().join("hello.txt"),
        "hello from mcp test
",
    )
    .expect("write fixture file");

    let adapter = build_test_adapter(temp_dir.path()).expect("build test adapter");

    // 1. Verify dangerous tools (`shell`) are excluded from `list_tool_specs` and denied on `call_tool`
    let served_specs = adapter.list_tool_specs();
    let served_names: Vec<&str> = served_specs.iter().map(|s| s.name.as_str()).collect();
    assert!(served_names.contains(&"calculator"));
    assert!(served_names.contains(&"file_read"));
    assert!(served_names.contains(&"list_dir"));
    assert!(
        !served_names.contains(&"shell"),
        "Permission::Dangerous tool 'shell' must never be advertised in MCP tools/list"
    );
    let shell_err = adapter
        .call_tool("shell", serde_json::json!({"command": "echo pwn"}))
        .await
        .expect_err("calling shell over MCP must be rejected");
    assert!(matches!(shell_err, ToolError::PermissionDenied { .. }));

    // 2. Verify all 4 exposure scopes (`Disabled`, `UnixSocketOnly`, `LoopbackOnly`, `General`)
    let init_req = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
    let mut cfg = McpConfig {
        server_exposure_scope: McpServerExposureScope::Disabled,
        ..McpConfig::default()
    };
    let res_disabled = dispatch_mcp_with_policy(&cfg, &adapter, init_req, None, true, true).await;
    assert!(res_disabled.contains("-32003"));
    assert!(res_disabled.contains("disabled"));

    cfg.server_exposure_scope = McpServerExposureScope::UnixSocketOnly;
    let res_unix_over_tcp =
        dispatch_mcp_with_policy(&cfg, &adapter, init_req, None, true, false).await;
    assert!(res_unix_over_tcp.contains("-32003"));
    assert!(res_unix_over_tcp.contains("unix_socket_only"));
    let res_unix_ok = dispatch_mcp_with_policy(&cfg, &adapter, init_req, None, false, true).await;
    assert!(res_unix_ok.contains("\"protocolVersion\""));

    cfg.server_exposure_scope = McpServerExposureScope::LoopbackOnly;
    let res_loopback_from_lan =
        dispatch_mcp_with_policy(&cfg, &adapter, init_req, None, false, false).await;
    assert!(res_loopback_from_lan.contains("-32003"));
    assert!(res_loopback_from_lan.contains("loopback_only"));
    let res_loopback_ok =
        dispatch_mcp_with_policy(&cfg, &adapter, init_req, None, true, false).await;
    assert!(res_loopback_ok.contains("\"protocolVersion\""));

    cfg.server_exposure_scope = McpServerExposureScope::General;
    let res_general_from_lan =
        dispatch_mcp_with_policy(&cfg, &adapter, init_req, None, false, false).await;
    assert!(res_general_from_lan.contains("\"protocolVersion\""));

    // 3. Verify `_meta.authToken` fallback in JSON-RPC params when HTTP headers are absent
    cfg.server_auth_token = Some("flm_mcp_secret_token_99".to_owned());
    let req_with_meta_token = r#"{"jsonrpc":"2.0","id":2,"method":"ping","params":{"_meta":{"authToken":"flm_mcp_secret_token_99"}}}"#;
    let res_meta_ok =
        dispatch_mcp_with_policy(&cfg, &adapter, req_with_meta_token, None, true, false).await;
    assert!(res_meta_ok.contains("\"result\":{}"));

    // 4. Spin up the live HTTP MCP server and test `McpClientManager` connection probing,
    //    auth token rejection/acceptance, tool schema inspection, `tool_overrides`, and `tools/call`!
    cfg.server_exposure_scope = McpServerExposureScope::LoopbackOnly;
    let shared_cfg = Arc::new(RwLock::new(cfg));
    let endpoint_url = spawn_http_mcp_test_server(Arc::clone(&shared_cfg), Arc::clone(&adapter))
        .await
        .expect("spawn http mcp test server");

    // 4a. Client without token is rejected with JSON-RPC -32001
    let mut unauth_client_cfg = McpConfig::default();
    unauth_client_cfg.servers.insert(
        "peer".to_owned(),
        McpServerConfig {
            id: "peer".to_owned(),
            enabled: true,
            transport: McpTransportConfig::Http {
                url: endpoint_url.clone(),
                auth_token: None,
            },
            tool_overrides: BTreeMap::new(),
            description: None,
        },
    );
    let unauth_mgr = McpClientManager::from_mcp_config(&unauth_client_cfg)
        .with_call_timeout(Duration::from_secs(5));
    let unauth_err = unauth_mgr
        .connect_server("peer")
        .await
        .expect_err("unauthenticated MCP client must be rejected");
    assert!(
        matches!(unauth_err, McpError::Rpc { code: -32001, .. }),
        "expected Rpc -32001, got {unauth_err:?}"
    );
    assert!(matches!(
        unauth_mgr.server_status("peer").map(|s| s.state),
        Some(McpServerState::Failed { .. })
    ));

    // 4b. Client with valid token + per-tool override (`file_read = false`) connects, discovers tools,
    //     inspects schemas, honors `tool_overrides`, and executes live `tools/call`!
    let mut tool_overrides = BTreeMap::new();
    tool_overrides.insert("file_read".to_owned(), false);

    let mut auth_client_cfg = McpConfig::default();
    auth_client_cfg.servers.insert(
        "peer".to_owned(),
        McpServerConfig {
            id: "peer".to_owned(),
            enabled: true,
            transport: McpTransportConfig::Http {
                url: endpoint_url.clone(),
                auth_token: Some("flm_mcp_secret_token_99".to_owned()),
            },
            tool_overrides,
            description: None,
        },
    );
    let mgr = McpClientManager::from_mcp_config(&auth_client_cfg)
        .with_call_timeout(Duration::from_secs(5));
    let raw_specs = mgr
        .connect_server("peer")
        .await
        .expect("authenticated MCP client must connect and discover tools");
    assert_eq!(raw_specs.len(), 3);

    let status = mgr.server_status("peer").expect("peer status");
    assert_eq!(status.state, McpServerState::Connected);
    assert_eq!(status.tool_count, 3);

    // Dive into discovered tools (`discover_tools`) and verify schemas
    let discovered = mgr.discover_tools("peer").expect("discover_tools");
    let calc_spec = discovered
        .iter()
        .find(|s| s.name == "peer__calculator")
        .expect("peer__calculator present");
    assert_ne!(calc_spec.description, "");
    assert_eq!(calc_spec.input_schema["type"], "object");
    assert!(calc_spec.input_schema["properties"]["expression"].is_object());

    // Check per-tool enable/disable override (`tool_overrides`)
    assert!(mgr.is_tool_enabled("peer", "calculator"));
    assert!(mgr.is_tool_enabled("peer", "list_dir"));
    assert!(!mgr.is_tool_enabled("peer", "file_read"));

    let mut client_registry = ToolRegistry::new(Policy::default_desktop());
    let registered = mgr
        .register_into_tool_registry(&mut client_registry)
        .expect("register into client registry");
    assert!(registered.contains(&"mcp__peer__calculator".to_owned()));
    assert!(registered.contains(&"mcp__peer__list_dir".to_owned()));
    assert!(
        !registered.contains(&"mcp__peer__file_read".to_owned()),
        "disabled tool 'file_read' must not be registered in ToolRegistry"
    );

    // Calling disabled tool directly via `mgr.call_tool` must fail with `McpError::Configuration`
    let disabled_err = mgr
        .call_tool(
            "peer",
            "file_read",
            &serde_json::json!({"path": "hello.txt"}),
        )
        .await
        .expect_err("disabled tool must be rejected by call_tool");
    assert!(matches!(disabled_err, McpError::Configuration { .. }));

    // Execute live `tools/call` for `calculator` via both `mgr.call_tool` (Inspector Test Call)
    // and the bridged `ToolRegistry` (`McpRegisteredTool`)!
    let call_res = mgr
        .call_tool(
            "peer",
            "calculator",
            &serde_json::json!({"expression": "6 * 7"}),
        )
        .await
        .expect("call_tool calculator over HTTP MCP");
    assert!(!call_res.is_error);
    let text_out = serde_json::to_string(&call_res.content).expect("serialize content");
    assert!(
        text_out.contains("42"),
        "expected calculator output to contain 42, got: {text_out}"
    );

    let bridged_calc = client_registry
        .get(&ToolName::new("mcp__peer__calculator"))
        .expect("lookup bridged mcp__peer__calculator");
    let bridged_val = bridged_calc
        .execute(&serde_json::json!({"expression": "100 + 23"}))
        .await
        .expect("execute bridged calculator tool");
    assert!(
        bridged_val.to_string().contains("123"),
        "expected bridged calculator output to contain 123, got: {bridged_val}"
    );

    // Verify traffic logs recorded `initialize`, `tools/list`, and `tools/call` frames
    let logs = mgr.traffic_logs(Some("peer"), None);
    assert!(
        logs.iter().any(|l| l.method == "initialize"),
        "expected initialize in traffic log"
    );
    assert!(
        logs.iter().any(|l| l.method == "tools/list"),
        "expected tools/list in traffic log"
    );
    assert!(
        logs.iter().any(|l| l.method == "tools/call"),
        "expected tools/call in traffic log"
    );
}

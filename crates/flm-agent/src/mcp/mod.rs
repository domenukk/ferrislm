//! Bidirectional MCP client and server foundation (`L30.4`, `L38.A6`, `L84.B`).
//!
//! Provides the client manager, live transports (stdio, streamable HTTP, in-process),
//! bridged tools, consent digests, traffic log, and server adapter.
//!
//! Module layout:
//! - [`error`] — [`McpError`].
//! - [`log`] — bounded JSON-RPC traffic ring buffer.
//! - [`consent`] — canonical names, SHA-256 schema digests, persisted `ConsentRecord`s.
//! - [`transport`] — [`McpServerTransport`] trait, typed JSON-RPC/MCP payloads, framing engine,
//!   stdio transport.
//! - [`tool`] — [`McpRegisteredTool`] bridging one server tool into the `ToolRegistry`.
//! - [`manager`] — [`McpClientManager`].
//! - [`server`] — [`McpServerAdapter`] exposing the agent's registry to external clients.

pub mod composer;
pub mod consent;
pub mod error;
pub mod log;
pub mod manager;
#[cfg(not(target_arch = "wasm32"))]
pub mod oauth_pkce;
#[cfg(not(target_arch = "wasm32"))]
pub mod reverse_tunnel;
#[cfg(not(target_arch = "wasm32"))]
mod reverse_tunnel_http;
pub mod server;
pub mod tool;
pub mod transport;
pub use consent::{
    ConsentStore, ConsentVerdict, MCP_CANONICAL_SEPARATOR, MCP_CANONICAL_TOOL_PREFIX,
    MCP_CONSENT_FILENAME, MUTATING_TOKENS, McpToolAccessMode, READ_ONLY_VERBS,
    canonical_json_string, canonical_mcp_tool_name, compute_mcp_tool_sha256, infer_access_mode,
    infer_access_mode_with_annotations, strip_server_prefix, verify_consent,
};
pub use error::McpError;
pub use log::{DEFAULT_MCP_LOG_CAPACITY, McpRpcDirection, McpRpcLogEntry, McpTrafficLog};
pub use manager::{McpClientManager, McpServerState, McpServerStatus};
#[cfg(not(target_arch = "wasm32"))]
pub use oauth_pkce::*;
#[cfg(not(target_arch = "wasm32"))]
pub use reverse_tunnel::*;
pub use server::McpServerAdapter;
pub use tool::McpRegisteredTool;
#[cfg(not(target_arch = "wasm32"))]
pub use transport::stdio::{StdioMcpTransport, StdioServerCommand};
pub use transport::{
    BACKOFF_BASE, DEFAULT_REQUEST_TIMEOUT, MAX_RESTARTS, McpServerTransport, McpTransportFuture,
    TransportDescription, TransportKind, discover_with_timeout,
    jsonrpc::{
        MCP_ACCEPTED_PROTOCOL_VERSIONS, MCP_CLIENT_NAME, MCP_PROTOCOL_VERSION, McpContent,
        McpJsonRpcToolsResponse, McpToolAnnotations, McpToolSpec, McpToolsListResult,
        ToolsCallResult,
    },
    restart_with_backoff,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::registry::ToolRegistry;

    #[derive(Debug)]
    struct FixtureMcpTransport {
        server_id: String,
        tools: Vec<McpToolSpec>,
    }

    impl McpServerTransport for FixtureMcpTransport {
        fn server_id(&self) -> &str {
            &self.server_id
        }

        fn describe(&self) -> TransportDescription {
            TransportDescription::in_process("fixture")
        }

        fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
            Box::pin(async move { Ok(self.tools.clone()) })
        }

        fn call_tool<'a>(
            &'a self,
            tool_name: &'a str,
            arguments: &'a serde_json::Value,
        ) -> McpTransportFuture<'a, ToolsCallResult> {
            Box::pin(async move {
                let mut structured = serde_json::Map::new();
                structured.insert(
                    "tool".to_owned(),
                    serde_json::Value::String(tool_name.to_owned()),
                );
                structured.insert("arguments".to_owned(), arguments.clone());
                Ok(ToolsCallResult {
                    content: vec![McpContent::text(format!("echo {tool_name}"))],
                    is_error: false,
                    structured_content: Some(serde_json::Value::Object(structured)),
                })
            })
        }
    }

    #[tokio::test]
    async fn mcp_client_discover_tools_is_not_fabricated() {
        let manager = McpClientManager::new();

        // 1. Unregistered server MUST fail cleanly with ServerNotConnected, never fabricate dummy_tool
        let err = manager
            .discover_tools("unregistered_srv")
            .expect_err("unregistered server must error");
        assert_eq!(
            err,
            McpError::ServerNotConnected {
                server_id: "unregistered_srv".to_owned()
            }
        );

        // 2. A registered-but-undiscovered transport reports NotDiscovered instead of guessing
        let fixture_tools = vec![
            McpToolSpec::new(
                "git_status",
                "Show working tree status",
                serde_json::Value::Object(serde_json::Map::new()),
            ),
            McpToolSpec::new(
                "git_diff",
                "Show changes between commits",
                serde_json::Value::Object(serde_json::Map::new()),
            ),
        ];
        manager.register_transport(
            "git_srv",
            Box::new(FixtureMcpTransport {
                server_id: "git_srv".to_owned(),
                tools: fixture_tools.clone(),
            }),
        );
        assert_eq!(
            manager.discover_tools("git_srv"),
            Err(McpError::NotDiscovered {
                server_id: "git_srv".to_owned()
            })
        );

        // 3. Connecting the transport discovers exactly the fixture tools
        let transport: Arc<dyn McpServerTransport> = Arc::new(FixtureMcpTransport {
            server_id: "git_srv".to_owned(),
            tools: fixture_tools,
        });
        let connected = manager
            .connect_transport(transport)
            .await
            .expect("connect fixture transport");
        assert_eq!(connected.len(), 2);
        let discovered = manager
            .discover_tools("git_srv")
            .expect("discover_tools on connected transport");
        assert_eq!(discovered.len(), 2);
        assert_eq!(discovered[0].name, "git_srv__git_status");
        assert_eq!(discovered[0].description, "Show working tree status");
        assert_eq!(discovered[1].name, "git_srv__git_diff");
        assert!(
            discovered.iter().all(|t| !t.name.contains("dummy_tool")),
            "discover_tools must never fabricate dummy_tool"
        );
        let status = manager
            .server_status("git_srv")
            .expect("status for connected server");
        assert_eq!(status.state, McpServerState::Connected);
        assert_eq!(status.tool_count, 2);
        assert_eq!(
            status.transport.map(|t| t.kind),
            Some(TransportKind::InProcess)
        );

        // 4. Verify JSON-RPC 2.0 tools/list handler registration and discovery
        let jsonrpc_payload = r#"{
            "jsonrpc": "2.0",
            "id": 42,
            "result": {
                "tools": [
                    {
                        "name": "query_db",
                        "description": "Execute read-only SQL query",
                        "inputSchema": {"type": "object"}
                    }
                ]
            }
        }"#;
        let rpc_discovered = manager
            .handle_tools_list_response("sqlite_srv", jsonrpc_payload)
            .expect("handle valid JSON-RPC tools/list response");
        assert_eq!(rpc_discovered.len(), 1);
        assert_eq!(rpc_discovered[0].name, "sqlite_srv__query_db");
        assert_eq!(rpc_discovered[0].description, "Execute read-only SQL query");

        // Verify that handle_tools_list_response logged the inbound frame
        let logs = manager.traffic_logs(Some("sqlite_srv"), None);
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].direction, McpRpcDirection::Inbound);
        assert_eq!(logs[0].method, "tools/list");
        assert_eq!(logs[0].server_id, "sqlite_srv");
    }

    #[tokio::test]
    async fn mcp_traffic_logs_ring_buffer_and_tool_execution() {
        let manager = McpClientManager::new();

        // 1. Manually record traffic entries and verify bounded capacity
        for i in 0..300 {
            manager.record_traffic_log(McpRpcLogEntry {
                timestamp_ms: 1000 + i,
                direction: McpRpcDirection::Outbound,
                server_id: if i % 2 == 0 {
                    "srv_a".to_owned()
                } else {
                    "srv_b".to_owned()
                },
                method: format!("method_{i}"),
                json_payload: format!("{{\"i\":{i}}}"),
                latency_ms: i,
            });
        }

        // Bounded capacity check
        let all_logs = manager.traffic_logs(None, None);
        assert_eq!(all_logs.len(), DEFAULT_MCP_LOG_CAPACITY);
        // The earliest log should have rolled off (300 - 256 = 44)
        assert_eq!(all_logs[0].method, "method_44");
        assert_eq!(
            all_logs.last().map(|e| e.method.as_str()),
            Some("method_299")
        );

        // Server filtering check
        let srv_a_logs = manager.traffic_logs(Some("srv_a"), None);
        assert!(srv_a_logs.iter().all(|e| e.server_id == "srv_a"));
        assert_eq!(srv_a_logs.len(), DEFAULT_MCP_LOG_CAPACITY.div_euclid(2));

        // Limit check
        let limited = manager.traffic_logs(Some("srv_a"), Some(5));
        assert_eq!(limited.len(), 5);
        assert_eq!(
            limited.last().map(|e| e.method.as_str()),
            Some("method_298")
        );

        // Clear logs
        manager.clear_traffic_logs();
        assert_eq!(manager.traffic_logs(None, None).len(), 0);

        // 2. A catalog-only tool (no transport) must fail loudly instead of echoing arguments
        let mut registry = ToolRegistry::new(crate::policy::Policy::default_desktop());
        let echo_spec = McpToolSpec::new(
            "echo",
            "Echo parameters",
            serde_json::json!({
                "type": "object",
                "properties": { "msg": { "type": "string" } }
            }),
        )
        .with_annotations(Some(McpToolAnnotations {
            read_only_hint: Some(true),
            destructive_hint: Some(false),
        }));
        manager.register_server_tools("echo_srv", vec![echo_spec.clone()]);
        let registered = manager
            .register_into_tool_registry(&mut registry)
            .expect("register into tool registry");
        assert_eq!(registered.len(), 1);
        let canonical_name = crate::types::ToolName::new(&registered[0]);
        let args = serde_json::json!({ "msg": "hello mcp" });
        let catalog_only = registry
            .get(&canonical_name)
            .expect("lookup registered tool");
        let err = catalog_only
            .execute(&args)
            .await
            .expect_err("catalog-only MCP tool must not fabricate a result");
        assert!(
            matches!(err, crate::tool::ToolError::Unavailable { .. }),
            "expected Unavailable, got {err:?}"
        );

        // 3. With a connected transport the bridged tool returns the server's structured result
        let transport: Arc<dyn McpServerTransport> = Arc::new(FixtureMcpTransport {
            server_id: "echo_srv".to_owned(),
            tools: vec![echo_spec],
        });
        manager
            .connect_transport(transport)
            .await
            .expect("connect echo transport");
        let registered = manager
            .register_into_tool_registry(&mut registry)
            .expect("re-register into tool registry");
        assert_eq!(registered, vec!["mcp__echo_srv__echo".to_owned()]);
        let tool = registry
            .get(&canonical_name)
            .expect("lookup connected tool");
        let result = tool.execute(&args).await.expect("execute tool");
        assert_eq!(result["arguments"]["msg"], "hello mcp");
        assert_eq!(result["tool"], "echo");
    }

    #[test]
    fn server_adapter_gates_calls_through_registry_policy() {
        let registry = ToolRegistry::new(crate::policy::Policy::default_desktop());
        let adapter = McpServerAdapter::new(registry);
        let unknown = adapter
            .authorize(&crate::types::ToolName::new("no_such_tool"))
            .expect_err("unknown tool must be rejected");
        assert!(matches!(
            unknown,
            crate::tool::ToolError::UnknownTool { .. }
        ));
    }
}

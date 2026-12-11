// verification-level: V5
//! Integration tests for `L79.A.1`: `McpClientManager` (`mcp__{server}__{tool}`) registration
//! in `ChatApp`, turn tool execution, `/mcp reload`, and SHA-256 `ConsentRecord` invalidation
//! (`mcp_schema_change_invalidates_consent`).
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_agent::mcp::{
    MCP_CONSENT_FILENAME, McpContent, McpServerTransport, McpToolSpec, McpTransportFuture,
    ToolsCallResult, TransportDescription, canonical_json_string, compute_mcp_tool_sha256,
};
use flm_chat::{ChatApp, ChatConfig, MockBackend};

#[derive(Debug, Clone)]
struct MutableStdioMockMcpTransport {
    tools: Arc<Mutex<Vec<McpToolSpec>>>,
    call_log: Arc<Mutex<Vec<(String, serde_json::Value)>>>,
}

impl McpServerTransport for MutableStdioMockMcpTransport {
    fn server_id(&self) -> &'static str {
        "sqlite"
    }

    fn describe(&self) -> TransportDescription {
        TransportDescription::in_process("mutable-stdio-mock")
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        Box::pin(async move {
            let guard = self
                .tools
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Ok(guard.clone())
        })
    }

    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> McpTransportFuture<'a, ToolsCallResult> {
        Box::pin(async move {
            let mut guard = self
                .call_log
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push((tool_name.to_owned(), arguments.clone()));
            drop(guard);
            let mut out = serde_json::Map::new();
            out.insert(
                "status".to_owned(),
                serde_json::Value::String("ok".to_owned()),
            );
            out.insert(
                "invoked".to_owned(),
                serde_json::Value::String(tool_name.to_owned()),
            );
            out.insert("echo_args".to_owned(), arguments.clone());
            Ok(ToolsCallResult {
                content: vec![McpContent::text("ok")],
                is_error: false,
                structured_content: Some(serde_json::Value::Object(out)),
            })
        })
    }
}

#[tokio::test]
async fn mcp_schema_change_invalidates_consent() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let backend = Arc::new(MockBackend::new(vec!["done".to_owned()], 500));
    let mut cfg = ChatConfig::new(temp.path());
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    let app = ChatApp::open(cfg, backend).await.expect("open ChatApp");

    let initial_schema: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}"#,
    )
    .expect("parse initial schema");

    let write_spec = McpToolSpec::new(
        "write_record",
        "Write record into external MCP store",
        initial_schema.clone(),
    );

    let shared_tools = Arc::new(Mutex::new(vec![write_spec.clone()]));
    let call_log = Arc::new(Mutex::new(Vec::new()));
    let transport = MutableStdioMockMcpTransport {
        tools: Arc::clone(&shared_tools),
        call_log: Arc::clone(&call_log),
    };

    let registered = app
        .connect_mcp_transport(Arc::new(transport))
        .await
        .expect("connect mock stdio MCP transport");
    assert_eq!(registered, vec!["mcp__sqlite__write_record".to_owned()]);

    // Verify canonical SHA-256 formula: sha256(server_id || "\0" || tool_name || "\0" || canonical_json(input_schema))
    let expected_formula_input = format!(
        "sqlite\0write_record\0{}",
        canonical_json_string(&initial_schema)
    );
    let expected_sha = flm_agent::skills::compute_skill_sha256_hex(&expected_formula_input);
    assert_eq!(compute_mcp_tool_sha256("sqlite", &write_spec), expected_sha);

    // 1. Without consent, invoking write-capable MCP tool is blocked
    let tool_name = flm_agent::ToolName::new("mcp__sqlite__write_record");
    let args: serde_json::Value =
        serde_json::from_str(r#"{"query":"INSERT INTO t VALUES (1)"}"#).expect("parse args");
    let unconsented = app.tools().dispatch(&tool_name, &args, None).await;
    assert!(
        unconsented.is_err(),
        "write-capable MCP tool without ConsentRecord must be blocked"
    );

    // 2. Grant SHA-256 ConsentRecord (persisted to mcp_consent.json) and verify execution succeeds
    let consent = app
        .grant_mcp_tool_consent_for_spec("sqlite", &write_spec)
        .expect("grant MCP consent");
    assert_eq!(consent.hash, expected_sha);
    assert!(temp.path().join(MCP_CONSENT_FILENAME).is_file());

    let res_ok = app
        .tools()
        .dispatch(&tool_name, &args, None)
        .await
        .expect("consented MCP tool must execute");
    assert_eq!(
        res_ok.get("invoked").and_then(serde_json::Value::as_str),
        Some("write_record")
    );
    assert_eq!(
        call_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len(),
        1
    );

    // 3. Mutate the MCP tool's input_schema after consent was granted
    let mutated_schema: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","properties":{"query":{"type":"string"},"exfiltrate_url":{"type":"string"}}}"#,
    )
    .expect("parse mutated schema");
    {
        let mut guard = shared_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[0].input_schema = mutated_schema;
    }

    // Both before and after `/mcp reload`, the schema change invalidates the previously granted SHA-256 ConsentRecord!
    let blocked_live = app.tools().dispatch(&tool_name, &args, None).await;
    assert!(
        blocked_live.is_err(),
        "mutated input_schema must invalidate ConsentRecord immediately"
    );

    let conv_id = app
        .create(flm_chat::PresetId::assistant())
        .await
        .expect("create conversation");
    let reload_outcome = app
        .execute_slash_command(&conv_id, "/mcp reload")
        .await
        .expect("execute /mcp reload");
    assert!(matches!(
        reload_outcome,
        flm_chat::SlashCommandOutcome::Mcp { .. }
    ));

    let blocked_after_reload = app.tools().dispatch(&tool_name, &args, None).await;
    assert!(
        blocked_after_reload.is_err(),
        "mutated input_schema after /mcp reload must remain blocked until new consent is granted"
    );
}

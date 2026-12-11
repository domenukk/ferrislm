// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end tests for [`StdioMcpTransport`] against a real child process (`L84.B.1`).
//!
//! The server is this very test binary re-executed in *fixture mode*: [`fixture_server_entry`]
//! turns into a minimal NDJSON MCP server when [`FIXTURE_ROLE_ENV`] is set (no Python, no
//! external binary). The libtest banner the child prints before the fixture runs is not a
//! JSON-RPC frame; the client is required to ignore such lines (real servers print banners too),
//! which these tests therefore exercise as well.
#![cfg(test)]

use std::{
    io::{BufRead, Write},
    sync::Arc,
    time::Duration,
};

use flm_agent::{
    Policy, ToolName, ToolRegistry,
    mcp::{
        McpClientManager, McpError, McpRpcDirection, McpServerState, McpServerTransport,
        McpToolSpec, McpTrafficLog, StdioMcpTransport, StdioServerCommand, TransportKind,
        transport::jsonrpc::{
            EmptyResult, Implementation, IncomingFrame, InitializeResult, JsonRpcResponse,
            MCP_ACCEPTED_PROTOCOL_VERSIONS, MCP_PROTOCOL_VERSION, METHOD_INITIALIZE, METHOD_PING,
            METHOD_TOOLS_CALL, METHOD_TOOLS_LIST, McpContent, ServerCapabilities, ToolsCallParams,
            ToolsCallResult, ToolsCapability, ToolsListResult, parse_incoming_frame,
        },
    },
};

/// Environment variable selecting fixture mode for the re-executed test binary.
const FIXTURE_ROLE_ENV: &str = "FLM_MCP_STDIO_FIXTURE_ROLE";
/// libtest name of the fixture entry point (must match the function below).
const FIXTURE_TEST_NAME: &str = "fixture_server_entry";
const SERVER_ID: &str = "fixture";
const TOOL_ECHO: &str = "echo";
const TOOL_WRITE_NOTE: &str = "write_note";
const ARG_KEY: &str = "payload";
const ARG_VALUE: &str = "round trip through a child process";
const FIXTURE_CRASH_EXIT_CODE: i32 = 101;
const SLOW_CALL_DELAY: Duration = Duration::from_secs(2);
const SHORT_TIMEOUT: Duration = Duration::from_millis(300);
const CONFIG_TOML: &str = r#"
[mcp]
enabled = true

[mcp.servers.fixture]
id = "fixture"
enabled = true

[mcp.servers.fixture.transport]
type = "stdio"
command = "replaced-at-runtime"
"#;

/// Behaviour of the fixture server, selected through [`FIXTURE_ROLE_ENV`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FixtureRole {
    /// Compliant server: two tools, echoing calls.
    Compliant,
    /// Exits with [`FIXTURE_CRASH_EXIT_CODE`] on the first `tools/call`.
    CrashOnCall,
    /// Sleeps [`SLOW_CALL_DELAY`] before answering `tools/call`.
    SlowCall,
}

impl FixtureRole {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Compliant => "compliant",
            Self::CrashOnCall => "crash_on_call",
            Self::SlowCall => "slow_call",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        [Self::Compliant, Self::CrashOnCall, Self::SlowCall]
            .into_iter()
            .find(|role| role.as_str() == raw)
    }
}

fn fixture_tools() -> Vec<McpToolSpec> {
    vec![
        McpToolSpec {
            name: TOOL_ECHO.to_owned(),
            description: "Echoes its arguments back as structured content".to_owned(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": { ARG_KEY: { "type": "string" } },
                "required": [ARG_KEY]
            }),
            annotations: Some(flm_agent::mcp::McpToolAnnotations {
                read_only_hint: Some(true),
                destructive_hint: Some(false),
            }),
        },
        McpToolSpec {
            name: TOOL_WRITE_NOTE.to_owned(),
            description: "Pretends to persist a note (write-capable by name)".to_owned(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": { "note": { "type": "string" } },
                "required": ["note"]
            }),
            annotations: None,
        },
    ]
}

fn write_frame(out: &mut impl Write, frame: &JsonRpcResponse) -> std::io::Result<()> {
    let mut line = serde_json::to_string(frame).map_err(std::io::Error::other)?;
    line.push('\n');
    out.write_all(line.as_bytes())?;
    out.flush()
}

/// Minimal blocking NDJSON MCP server used as the child process.
fn run_fixture_server(role: FixtureRole) -> std::io::Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(IncomingFrame::Request(request)) = parse_incoming_frame(&line) else {
            continue;
        };
        let id = Some(request.id.clone());
        let result = match request.method.as_str() {
            METHOD_INITIALIZE => {
                let requested = request
                    .params
                    .as_ref()
                    .and_then(|params| params.get("protocolVersion"))
                    .and_then(serde_json::Value::as_str)
                    .filter(|version| MCP_ACCEPTED_PROTOCOL_VERSIONS.contains(version))
                    .unwrap_or(MCP_PROTOCOL_VERSION)
                    .to_owned();
                serde_json::to_value(InitializeResult {
                    protocol_version: requested,
                    capabilities: ServerCapabilities {
                        tools: Some(ToolsCapability {
                            list_changed: false,
                        }),
                    },
                    server_info: Implementation {
                        name: "flm-stdio-fixture".to_owned(),
                        version: env!("CARGO_PKG_VERSION").to_owned(),
                    },
                    instructions: None,
                })
            }
            METHOD_PING => serde_json::to_value(EmptyResult {}),
            METHOD_TOOLS_LIST => serde_json::to_value(ToolsListResult {
                tools: fixture_tools(),
                next_cursor: None,
            }),
            METHOD_TOOLS_CALL => {
                match role {
                    FixtureRole::CrashOnCall => {
                        return Err(std::io::Error::other("simulated crash on tools/call"));
                    }
                    FixtureRole::SlowCall => std::thread::sleep(SLOW_CALL_DELAY),
                    FixtureRole::Compliant => {}
                }
                let params: ToolsCallParams = request
                    .params
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(std::io::Error::other)?
                    .ok_or_else(|| std::io::Error::other("tools/call without params"))?;
                let arguments = params.arguments.unwrap_or(serde_json::Value::Null);
                serde_json::to_value(ToolsCallResult {
                    content: vec![McpContent::Text {
                        text: format!("{} handled", params.name),
                    }],
                    is_error: false,
                    structured_content: Some(serde_json::json!({ "echo": arguments })),
                })
            }
            _ => continue,
        }
        .map_err(std::io::Error::other)?;
        write_frame(&mut stdout, &JsonRpcResponse::success(id, result))?;
    }
    Ok(())
}

/// Child-process entry point: a no-op in normal runs, the NDJSON server in fixture mode.
#[test]
fn fixture_server_entry() -> std::io::Result<()> {
    let Some(raw_role) = std::env::var_os(FIXTURE_ROLE_ENV) else {
        return Ok(());
    };
    let role = FixtureRole::parse(&raw_role.to_string_lossy()).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("unknown fixture role {raw_role:?}"),
        )
    })?;
    run_fixture_server(role)
}

fn fixture_command(role: FixtureRole) -> std::io::Result<StdioServerCommand> {
    let exe = std::env::current_exe()?;
    let mut command = StdioServerCommand::new(
        exe.to_string_lossy().into_owned(),
        vec![
            "--exact".to_owned(),
            FIXTURE_TEST_NAME.to_owned(),
            "--nocapture".to_owned(),
            "--test-threads=1".to_owned(),
            "--quiet".to_owned(),
        ],
    );
    command
        .env
        .insert(FIXTURE_ROLE_ENV.to_owned(), role.as_str().to_owned());
    Ok(command)
}

fn spawn_fixture(
    role: FixtureRole,
    log: McpTrafficLog,
    timeout: Duration,
) -> Result<StdioMcpTransport, McpError> {
    let command = fixture_command(role).map_err(|err| McpError::Spawn {
        server_id: SERVER_ID.to_owned(),
        command: String::new(),
        reason: err.to_string(),
    })?;
    StdioMcpTransport::spawn_with_timeout(SERVER_ID, command, log, timeout)
}

#[tokio::test]
async fn stdio_transport_discovers_and_calls_tools_of_a_child_process() {
    let log = McpTrafficLog::default();
    let transport = spawn_fixture(
        FixtureRole::Compliant,
        log.clone(),
        flm_agent::mcp::DEFAULT_REQUEST_TIMEOUT,
    )
    .expect("spawn fixture server");
    assert_eq!(transport.describe().kind, TransportKind::Stdio);
    assert!(
        transport.describe().endpoint.contains(FIXTURE_TEST_NAME),
        "description must carry the command line"
    );

    let tools = transport.list_tools().await.expect("tools/list over stdio");
    assert_eq!(
        tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
        vec![TOOL_ECHO, TOOL_WRITE_NOTE]
    );

    let arguments = serde_json::json!({ ARG_KEY: ARG_VALUE });
    let result = transport
        .call_tool(TOOL_ECHO, &arguments)
        .await
        .expect("tools/call over stdio");
    assert!(!result.is_error);
    assert_eq!(
        result.structured_content,
        Some(serde_json::json!({ "echo": arguments }))
    );
    assert_eq!(result.rendered_text(), format!("{TOOL_ECHO} handled"));

    let entries = log.entries(Some(SERVER_ID), None);
    let outbound_methods: Vec<&str> = entries
        .iter()
        .filter(|e| e.direction == McpRpcDirection::Outbound)
        .map(|e| e.method.as_str())
        .collect();
    assert_eq!(
        outbound_methods,
        vec![
            METHOD_INITIALIZE,
            "notifications/initialized",
            METHOD_TOOLS_LIST,
            METHOD_TOOLS_CALL
        ]
    );

    transport
        .shutdown()
        .await
        .expect("shutdown reaps the child");
    let after = transport
        .list_tools()
        .await
        .expect_err("requests after shutdown must fail");
    assert!(
        matches!(after, McpError::Disconnected { .. }),
        "expected Disconnected after shutdown, got {after:?}"
    );
}

#[tokio::test]
async fn manager_bridges_child_tools_into_registry_under_policy() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut config: flm_config::FlmConfig = toml::from_str(CONFIG_TOML).expect("parse config");
    let manager = McpClientManager::from_mcp_config(&config.mcp)
        .with_consent_file(temp.path().join(flm_agent::mcp::MCP_CONSENT_FILENAME));
    assert_eq!(
        manager.server_status(SERVER_ID).map(|status| status.state),
        Some(McpServerState::Configured)
    );

    let transport: Arc<dyn McpServerTransport> = Arc::new(
        spawn_fixture(
            FixtureRole::Compliant,
            manager.traffic_log(),
            flm_agent::mcp::DEFAULT_REQUEST_TIMEOUT,
        )
        .expect("spawn fixture server"),
    );
    let discovered = manager
        .connect_transport(Arc::clone(&transport))
        .await
        .expect("connect fixture over stdio");
    assert_eq!(discovered.len(), 2);
    let status = manager.server_status(SERVER_ID).expect("status");
    assert_eq!(status.state, McpServerState::Connected);
    assert_eq!(status.tool_count, 2);
    assert_eq!(
        status.transport.map(|desc| desc.kind),
        Some(TransportKind::Stdio)
    );

    // Desktop policy: MCP tools are `Network` (read-only) / `Dangerous` (write-capable) and
    // therefore not auto-approved.
    let mut guarded = ToolRegistry::new(Policy::default_desktop());
    let names = manager
        .register_into_tool_registry(&mut guarded)
        .expect("register bridged tools");
    assert_eq!(
        names,
        vec![
            format!("mcp__{SERVER_ID}__{TOOL_ECHO}"),
            format!("mcp__{SERVER_ID}__{TOOL_WRITE_NOTE}")
        ]
    );
    let echo_name = ToolName::new(format!("mcp__{SERVER_ID}__{TOOL_ECHO}"));
    let arguments = serde_json::json!({ ARG_KEY: ARG_VALUE });
    let denied = guarded
        .dispatch(&echo_name, &arguments, None)
        .await
        .expect_err("desktop policy must not auto-approve a network tool");
    assert!(
        matches!(denied, flm_agent::ToolError::PermissionDenied { .. }),
        "expected PermissionDenied, got {denied:?}"
    );

    // Yolo policy approves; the call really reaches the child.
    let mut open = ToolRegistry::new(Policy::yolo());
    manager
        .register_into_tool_registry(&mut open)
        .expect("register bridged tools");
    let observation = open
        .dispatch(&echo_name, &arguments, None)
        .await
        .expect("bridged echo must execute through the child");
    assert_eq!(observation, serde_json::json!({ "echo": arguments }));

    // Write-capable tool: blocked until a SHA-256 consent for the live schema is recorded.
    let write_name = ToolName::new(format!("mcp__{SERVER_ID}__{TOOL_WRITE_NOTE}"));
    let note = serde_json::json!({ "note": "remember" });
    let unconsented = open
        .dispatch(&write_name, &note, None)
        .await
        .expect_err("write-capable tool without consent must be blocked");
    assert!(
        unconsented.to_string().contains("consent"),
        "error must explain the missing consent, got {unconsented}"
    );
    let live_spec = discovered
        .iter()
        .find(|spec| spec.name == TOOL_WRITE_NOTE)
        .expect("write_note spec");
    manager.grant_tool_consent_for_spec(SERVER_ID, live_spec, 1);
    let consented = open
        .dispatch(&write_name, &note, None)
        .await
        .expect("consented write tool must execute");
    assert_eq!(consented, serde_json::json!({ "echo": note }));

    // Disabling the server in config hides its tools from the registry.
    let disabled_server = config
        .mcp
        .servers
        .get_mut(SERVER_ID)
        .expect("server config");
    disabled_server.enabled = false;
    let mut filtered = ToolRegistry::new(Policy::yolo());
    filtered.apply_flm_config(&config);
    manager
        .register_into_tool_registry(&mut filtered)
        .expect("register bridged tools");
    assert!(
        !filtered.is_tool_enabled(echo_name.as_str()),
        "disabled server must hide its bridged tools"
    );

    manager.shutdown_all().await;
    assert_eq!(
        manager.server_status(SERVER_ID).map(|s| s.state),
        Some(McpServerState::ShutDown)
    );
    let gone = transport
        .list_tools()
        .await
        .expect_err("child must be gone after shutdown_all");
    assert!(matches!(gone, McpError::Disconnected { .. }), "{gone:?}");
}

#[tokio::test]
async fn crashing_child_surfaces_server_exited_and_restart_recovers() {
    let transport = spawn_fixture(
        FixtureRole::CrashOnCall,
        McpTrafficLog::default(),
        flm_agent::mcp::DEFAULT_REQUEST_TIMEOUT,
    )
    .expect("spawn fixture server");
    assert_eq!(transport.list_tools().await.expect("tools/list").len(), 2);

    let crashed = transport
        .call_tool(TOOL_ECHO, &serde_json::json!({ ARG_KEY: "boom" }))
        .await
        .expect_err("a crashing child must fail the call");
    match crashed {
        McpError::ServerExited { server_id, code } => {
            assert_eq!(server_id, SERVER_ID);
            assert_eq!(code, Some(FIXTURE_CRASH_EXIT_CODE));
        }
        other => panic!("expected ServerExited, got {other:?}"),
    }

    transport
        .restart()
        .await
        .expect("restart re-spawns the child");
    assert_eq!(
        transport
            .list_tools()
            .await
            .expect("tools/list after restart")
            .len(),
        2
    );
    transport.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn slow_child_call_times_out_and_shutdown_still_reaps_it() {
    let transport = spawn_fixture(
        FixtureRole::SlowCall,
        McpTrafficLog::default(),
        SHORT_TIMEOUT,
    )
    .expect("spawn fixture server");
    assert_eq!(transport.list_tools().await.expect("tools/list").len(), 2);
    let timed_out = transport
        .call_tool(TOOL_ECHO, &serde_json::json!({ ARG_KEY: "slow" }))
        .await
        .expect_err("a slow child must time out");
    match timed_out {
        McpError::Timeout {
            server_id,
            method,
            timeout_ms,
        } => {
            assert_eq!(server_id, SERVER_ID);
            assert_eq!(method, METHOD_TOOLS_CALL);
            assert_eq!(timeout_ms, 300);
        }
        other => panic!("expected Timeout, got {other:?}"),
    }
    transport
        .shutdown()
        .await
        .expect("shutdown must kill a child that is still sleeping");
}

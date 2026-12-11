// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end tests for the MCP *client* (`L84.B.1`, `L84.B.3`, `L84.B.5`): `flm mcp serve` is
//! dogfooded as the stdio server, spoken to through the real [`StdioMcpTransport`] and through
//! the operator verbs `flm mcp servers | tools | call | doctor` (human and `--json` output).
#![cfg(test)]

use std::{
    error::Error,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::Arc,
    time::Duration,
};

use flm_agent::mcp::{
    McpContent, McpRpcDirection, McpServerTransport, McpTrafficLog, StdioMcpTransport,
    StdioServerCommand, TransportKind,
};
use serde::Deserialize;

const SERVER_ID: &str = "flm_self";
const TOOL_CALCULATOR: &str = "calculator";
const CALC_EXPRESSION: &str = "40 + 2";
const CALC_EXPECTED: &str = "42";
const UNKNOWN_SERVER: &str = "does_not_exist";
const XDG_CONFIG_HOME: &str = "XDG_CONFIG_HOME";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(20);

const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

fn serve_args() -> Vec<String> {
    vec!["mcp".to_owned(), "serve".to_owned(), "--stdio".to_owned()]
}

/// Workspace with `.ferrislm/mcp.json` pointing at `flm mcp serve` plus an isolated user
/// config dir (so the developer's own `agent.toml` cannot leak servers into the run).
struct Workspace {
    root: tempfile::TempDir,
}

impl Workspace {
    fn create() -> Result<Self, Box<dyn Error>> {
        let root = tempfile::tempdir()?;
        let dot = root.path().join(".ferrislm");
        std::fs::create_dir_all(&dot)?;
        let xdg_dir = root.path().join("xdg");
        let store_dir = root.path().join("store");
        std::fs::create_dir_all(&xdg_dir)?;
        std::fs::create_dir_all(&store_dir)?;
        let mut trust = flm_config::workspace::WorkspaceTrustStore::default();
        trust.trust(root.path());
        trust.save(&flm_config::workspace::WorkspaceTrustStore::path_in(
            &store_dir,
        ))?;
        let mcp_json = serde_json::json!({
            "mcpServers": {
                SERVER_ID: {
                    "command": flm_bin(),
                    "args": serve_args(),
                }
            }
        });
        std::fs::write(
            dot.join("mcp.json"),
            serde_json::to_string_pretty(&mcp_json)?,
        )?;
        Ok(Self { root })
    }

    fn path(&self) -> &Path {
        self.root.path()
    }

    fn flm(&self, args: &[&str]) -> Result<Output, Box<dyn Error>> {
        const FLM_STORE_DIR_ENV: &str = "FLM_STORE_DIR";
        Ok(Command::new(flm_bin())
            .args(args)
            .current_dir(self.path())
            .env(XDG_CONFIG_HOME, self.path().join("xdg"))
            .env(FLM_STORE_DIR_ENV, self.path().join("store"))
            .output()?)
    }
}

fn stdout_of(output: &Output) -> Result<String, Box<dyn Error>> {
    Ok(String::from_utf8(output.stdout.clone())?)
}

fn stderr_of(output: &Output) -> Result<String, Box<dyn Error>> {
    Ok(String::from_utf8(output.stderr.clone())?)
}

#[derive(Debug, Deserialize)]
struct ServerRow {
    id: String,
    enabled: bool,
    transport: String,
    endpoint: String,
}

#[derive(Debug, Deserialize)]
struct ServersReport {
    mcp_enabled: bool,
    mcp_json: Option<PathBuf>,
    servers: Vec<ServerRow>,
}

#[derive(Debug, Deserialize)]
struct ToolRow {
    name: String,
    canonical_name: String,
    access_mode: String,
    enabled: bool,
}

#[derive(Debug, Deserialize)]
struct ToolsReport {
    server: String,
    transport: String,
    tools: Vec<ToolRow>,
}

#[derive(Debug, Deserialize)]
struct CallReport {
    server: String,
    tool: String,
    canonical_name: String,
    result: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct DoctorRow {
    id: String,
    verdict: String,
    tool_count: usize,
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DoctorReport {
    healthy: usize,
    failed: usize,
    disabled: usize,
    servers: Vec<DoctorRow>,
}

#[test]
fn stdio_transport_dogfoods_flm_mcp_serve() -> Result<(), Box<dyn Error>> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let log = McpTrafficLog::default();
        let transport = StdioMcpTransport::spawn_with_timeout(
            SERVER_ID,
            StdioServerCommand::new(flm_bin(), serve_args()),
            log.clone(),
            REQUEST_TIMEOUT,
        )?;
        assert_eq!(transport.describe().kind, TransportKind::Stdio);

        let tools = transport.list_tools().await?;
        assert!(
            tools.iter().any(|t| t.name == TOOL_CALCULATOR),
            "flm mcp serve must advertise {TOOL_CALCULATOR}, got {:?}",
            tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>()
        );

        let result = transport
            .call_tool(
                TOOL_CALCULATOR,
                &serde_json::json!({ "expression": CALC_EXPRESSION }),
            )
            .await?;
        assert!(!result.is_error, "{result:?}");
        let text = result
            .content
            .iter()
            .find_map(|part| match part {
                McpContent::Text { text } => Some(text.clone()),
                _ => None,
            })
            .ok_or("calculator reply must carry a text block")?;
        assert!(text.contains(CALC_EXPECTED), "{text}");

        let entries = log.entries(Some(SERVER_ID), None);
        assert!(
            entries
                .iter()
                .any(|e| e.direction == McpRpcDirection::Inbound && e.method == "tools/call"),
            "traffic log must show the tools/call reply"
        );

        transport.shutdown().await?;
        let shared: Arc<dyn McpServerTransport> = Arc::new(transport);
        assert!(
            shared.list_tools().await.is_err(),
            "requests after shutdown must fail"
        );
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn cli_servers_verb_lists_workspace_configuration() -> Result<(), Box<dyn Error>> {
    let ws = Workspace::create()?;

    let human = ws.flm(&["mcp", "servers"])?;
    assert!(human.status.success(), "{}", stderr_of(&human)?);
    let text = stdout_of(&human)?;
    assert!(text.contains(SERVER_ID), "{text}");
    assert!(text.contains("stdio"), "{text}");

    let json = ws.flm(&["mcp", "servers", "--json"])?;
    assert!(json.status.success(), "{}", stderr_of(&json)?);
    let report: ServersReport = serde_json::from_str(&stdout_of(&json)?)?;
    assert!(report.mcp_enabled);
    assert!(
        report
            .mcp_json
            .as_deref()
            .is_some_and(|p| p.ends_with(Path::new(".ferrislm").join("mcp.json"))),
        "{:?}",
        report.mcp_json
    );
    assert_eq!(report.servers.len(), 1);
    let row = &report.servers[0];
    assert_eq!(row.id, SERVER_ID);
    assert!(row.enabled);
    assert_eq!(row.transport, "stdio");
    assert!(
        row.endpoint.contains("mcp serve --stdio"),
        "{}",
        row.endpoint
    );
    Ok(())
}

#[test]
fn cli_tools_verb_discovers_live_tools_from_dogfooded_server() -> Result<(), Box<dyn Error>> {
    let ws = Workspace::create()?;

    let json = ws.flm(&["mcp", "tools", SERVER_ID, "--json"])?;
    assert!(json.status.success(), "{}", stderr_of(&json)?);
    let report: ToolsReport = serde_json::from_str(&stdout_of(&json)?)?;
    assert_eq!(report.server, SERVER_ID);
    assert!(
        report.transport.starts_with("stdio"),
        "{}",
        report.transport
    );
    let calculator = report
        .tools
        .iter()
        .find(|t| t.name == TOOL_CALCULATOR)
        .ok_or("calculator must be discovered")?;
    assert_eq!(
        calculator.canonical_name,
        format!("mcp__{SERVER_ID}__{TOOL_CALCULATOR}")
    );
    assert_eq!(calculator.access_mode, "read_only");
    assert!(calculator.enabled);

    let human = ws.flm(&["mcp", "tools", SERVER_ID])?;
    assert!(human.status.success(), "{}", stderr_of(&human)?);
    let text = stdout_of(&human)?;
    assert!(text.contains(TOOL_CALCULATOR), "{text}");

    let unknown = ws.flm(&["mcp", "tools", UNKNOWN_SERVER])?;
    assert!(!unknown.status.success(), "unknown server must fail");
    let err = stderr_of(&unknown)?;
    assert!(err.contains("not configured"), "{err}");
    assert!(
        err.contains(SERVER_ID),
        "known servers must be listed: {err}"
    );
    Ok(())
}

#[test]
fn cli_call_verb_dispatches_through_policy_gated_registry() -> Result<(), Box<dyn Error>> {
    let ws = Workspace::create()?;
    let args = serde_json::json!({ "expression": CALC_EXPRESSION }).to_string();

    let json = ws.flm(&[
        "mcp",
        "call",
        SERVER_ID,
        TOOL_CALCULATOR,
        "--args",
        &args,
        "--json",
    ])?;
    assert!(json.status.success(), "{}", stderr_of(&json)?);
    let report: CallReport = serde_json::from_str(&stdout_of(&json)?)?;
    assert_eq!(report.server, SERVER_ID);
    assert_eq!(report.tool, TOOL_CALCULATOR);
    assert_eq!(
        report.canonical_name,
        format!("mcp__{SERVER_ID}__{TOOL_CALCULATOR}")
    );
    assert!(
        report.result.to_string().contains(CALC_EXPECTED),
        "{}",
        report.result
    );

    // --args-file path and human output.
    let args_path = ws.path().join("args.json");
    std::fs::write(&args_path, &args)?;
    let human = ws.flm(&[
        "mcp",
        "call",
        SERVER_ID,
        TOOL_CALCULATOR,
        "--args-file",
        &args_path.to_string_lossy(),
    ])?;
    assert!(human.status.success(), "{}", stderr_of(&human)?);
    assert!(stdout_of(&human)?.contains(CALC_EXPECTED));

    // Unknown tool: the live catalog is consulted, offered tools are listed.
    let missing = ws.flm(&["mcp", "call", SERVER_ID, "no_such_tool"])?;
    assert!(!missing.status.success());
    let err = stderr_of(&missing)?;
    assert!(err.contains("does not offer tool 'no_such_tool'"), "{err}");

    // Malformed arguments never reach the server.
    let malformed = ws.flm(&[
        "mcp",
        "call",
        SERVER_ID,
        TOOL_CALCULATOR,
        "--args",
        "[1,2,3]",
    ])?;
    assert!(!malformed.status.success());
    assert!(
        stderr_of(&malformed)?.contains("must be a JSON object"),
        "{}",
        stderr_of(&malformed)?
    );
    Ok(())
}

#[test]
fn cli_doctor_verb_reports_health_and_exit_code() -> Result<(), Box<dyn Error>> {
    let ws = Workspace::create()?;

    let json = ws.flm(&["mcp", "doctor", "--json"])?;
    assert!(json.status.success(), "{}", stderr_of(&json)?);
    let report: DoctorReport = serde_json::from_str(&stdout_of(&json)?)?;
    assert_eq!(report.healthy, 1);
    assert_eq!(report.failed, 0);
    assert_eq!(report.disabled, 0);
    let row = &report.servers[0];
    assert_eq!(row.id, SERVER_ID);
    assert_eq!(row.verdict, "ok");
    assert!(row.tool_count > 0);
    assert!(row.error.is_none());

    // Add a server whose command cannot start: doctor reports it and exits non-zero.
    let broken = serde_json::json!({
        "mcpServers": {
            SERVER_ID: { "command": flm_bin(), "args": serve_args() },
            "broken": { "command": ws.path().join("missing-binary").to_string_lossy() }
        }
    });
    std::fs::write(
        ws.path().join(".ferrislm").join("mcp.json"),
        serde_json::to_string_pretty(&broken)?,
    )?;
    let mixed = ws.flm(&["mcp", "doctor", "--json"])?;
    assert!(!mixed.status.success(), "a failed server must fail doctor");
    let report: DoctorReport = serde_json::from_str(&stdout_of(&mixed)?)?;
    assert_eq!(report.healthy, 1);
    assert_eq!(report.failed, 1);
    let failed = report
        .servers
        .iter()
        .find(|row| row.id == "broken")
        .ok_or("broken row")?;
    assert_eq!(failed.verdict, "failed");
    assert!(failed.error.is_some());

    let human = ws.flm(&["mcp", "doctor"])?;
    assert!(!human.status.success());
    let text = stdout_of(&human)?;
    assert!(text.contains("MCP Doctor"), "{text}");
    assert!(text.contains(SERVER_ID), "{text}");
    assert!(text.contains("broken"), "{text}");
    Ok(())
}

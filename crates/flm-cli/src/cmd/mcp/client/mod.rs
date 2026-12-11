#![forbid(unsafe_code)]
//! Operator-facing MCP *client* verbs: `flm mcp servers | tools | call | doctor` (`L84.B.3`).
//!
//! Every verb reads the same configuration the agent uses (`[mcp]` in the `agent.toml` layers
//! plus a discovered `mcp.json`), speaks to the configured server over its real transport
//! ([`build_mcp_transport`]: stdio child process or streamable HTTP) and honours the global
//! `--json` flag by emitting one typed report document instead of the human listing.
//!
//! `flm mcp call` never bypasses the agent's gates: the discovered tool is bound into a
//! [`ToolRegistry`] exactly as for the model and dispatched through
//! [`ToolRegistry::dispatch_authorized`], so `[tools]` / `tool_overrides` enablement, global
//! policy denies, argument validation, output limits and write-consent digests all apply.

mod config_edit;
mod mesh_pairing;
mod tunnel;

use std::{
    borrow::Cow,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub(super) use config_edit::{run_add_server, run_remove_server};
use flm_agent::{
    Policy, ToolName, ToolRegistry,
    mcp::{
        DEFAULT_REQUEST_TIMEOUT, MCP_CONSENT_FILENAME, McpClientManager, McpError,
        McpServerTransport, McpToolSpec, McpTrafficLog, canonical_mcp_tool_name,
        discover_with_timeout, strip_server_prefix,
    },
};
use flm_chat::agent_subsystems::{MCP_STARTUP_CONNECT_TIMEOUT, build_mcp_transport};
use flm_config::{
    ConfigLoader, FlmConfig, discover_workspace_files,
    mcp::{McpServerConfig, McpTransportConfig},
};
pub use mesh_pairing::{
    generate_mesh_pairing_uri, list_paired_mesh_nodes, pair_mesh_node_uri,
    register_cluster_peer_uri, remove_cluster_peer, remove_paired_mesh_node,
};
use serde::Serialize;
use serde_json::Value;
pub use tunnel::{
    McpToolInfo, McpTunnelConnectCliArgs, connect_reverse_mcp_tunnel_once, run_mcp_tunnel_connect,
};

/// Label used for the stdio transport kind in reports.
const TRANSPORT_LABEL_STDIO: &str = "stdio";
/// Label used for the streamable HTTP transport kind in reports.
const TRANSPORT_LABEL_HTTP: &str = "http";
/// Human marker for an enabled server.
const ENABLED_LABEL: &str = "enabled";
/// Human marker for a disabled server.
const DISABLED_LABEL: &str = "disabled";
/// Human marker for a healthy server in `doctor`.
const HEALTHY_LABEL: &str = "ok";
/// Human marker for a failed server in `doctor`.
const FAILED_LABEL: &str = "failed";
/// Human marker appended to tools disabled through `tool_overrides` / `[tools]`.
const TOOL_DISABLED_SUFFIX: &str = " (disabled by config)";
/// Empty suffix for enabled tools.
const EMPTY_SUFFIX: &str = "";
/// Placeholder when no server is configured.
const NONE_LABEL: &str = "none";
/// Separator for joined comma lists.
const COMMA_LIST_SEP: &str = ", ";
/// Space character separating command arguments.
const ARG_SPACE_SEP: char = ' ';
/// Human glyph for a healthy server in `doctor`.
const GLYPH_OK: &str = "✓";
/// Human glyph for a failed server in `doctor`.
const GLYPH_FAILED: &str = "✗";
/// Human glyph for a disabled server in `doctor`.
const GLYPH_DISABLED: &str = "–";
/// Reason recorded for every server when the global `[mcp].enabled` switch is off.
const REASON_MCP_GLOBALLY_DISABLED: &str = "[mcp].enabled = false";
/// Error message when `--args` and `--args-file` are both supplied.
const ERR_ARGS_MUTUALLY_EXCLUSIVE: &str = "--args and --args-file are mutually exclusive";
/// Error message when parsed tool arguments are not a JSON object.
const ERR_ARGS_MUST_BE_JSON_OBJECT: &str = "tool arguments must be a JSON object";
/// Milliseconds per second, for latency reporting.
const MILLIS_PER_SECOND: u64 = 1_000;

/// Arguments of `flm mcp call`.
#[derive(Debug, Clone, Copy)]
pub(super) struct CallArgs<'a> {
    pub(super) server: &'a str,
    pub(super) tool: &'a str,
    pub(super) args_json: Option<&'a str>,
    pub(super) args_file: Option<&'a Path>,
    pub(super) consent: bool,
}

/// Health verdict of one server in `flm mcp doctor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DoctorVerdict {
    #[serde(rename = "ok")]
    Healthy,
    Failed,
    Disabled,
}

impl DoctorVerdict {
    #[must_use]
    const fn glyph(self) -> &'static str {
        match self {
            Self::Healthy => GLYPH_OK,
            Self::Failed => GLYPH_FAILED,
            Self::Disabled => GLYPH_DISABLED,
        }
    }

    #[must_use]
    const fn label(self) -> &'static str {
        match self {
            Self::Healthy => HEALTHY_LABEL,
            Self::Failed => FAILED_LABEL,
            Self::Disabled => DISABLED_LABEL,
        }
    }
}

#[must_use]
fn elapsed_millis(elapsed: Duration) -> u64 {
    elapsed
        .as_secs()
        .saturating_mul(MILLIS_PER_SECOND)
        .saturating_add(u64::from(elapsed.subsec_millis()))
}

#[derive(Debug, Serialize)]
struct ServerRow {
    id: String,
    enabled: bool,
    transport: &'static str,
    endpoint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    tool_overrides: usize,
}

#[derive(Debug, Serialize)]
struct ServersReport {
    mcp_enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    mcp_json: Option<PathBuf>,
    servers: Vec<ServerRow>,
}

#[derive(Debug, Serialize)]
struct ToolRow {
    name: String,
    canonical_name: String,
    access_mode: &'static str,
    enabled: bool,
    description: String,
    input_schema: Value,
}

#[derive(Debug, Serialize)]
struct ToolsReport {
    server: String,
    transport: String,
    elapsed_ms: u64,
    tools: Vec<ToolRow>,
}

#[derive(Debug, Serialize)]
struct CallReport {
    server: String,
    tool: String,
    canonical_name: String,
    consent_recorded: bool,
    elapsed_ms: u64,
    result: Value,
}

#[derive(Debug, Serialize)]
struct DoctorRow {
    id: String,
    transport: &'static str,
    endpoint: String,
    verdict: DoctorVerdict,
    tool_count: usize,
    elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct DoctorReport {
    healthy: usize,
    failed: usize,
    disabled: usize,
    servers: Vec<DoctorRow>,
}

pub(super) struct LoadedMcpConfig {
    pub(super) config: FlmConfig,
    pub(super) mcp_json: Option<PathBuf>,
    pub(super) workdir: PathBuf,
}

struct LiveServer {
    transport: Arc<dyn McpServerTransport>,
    tools: Vec<McpToolSpec>,
    elapsed: Duration,
}

#[must_use]
fn transport_label(cfg: &McpServerConfig) -> (&'static str, String) {
    match &cfg.transport {
        McpTransportConfig::Stdio { command, args, .. } => {
            let mut endpoint = command.clone();
            for arg in args {
                endpoint.push(ARG_SPACE_SEP);
                endpoint.push_str(arg);
            }
            (TRANSPORT_LABEL_STDIO, endpoint)
        }
        McpTransportConfig::Http { url, .. } => (TRANSPORT_LABEL_HTTP, url.clone()),
    }
}

pub(super) fn load_mcp_config() -> flm_common::Result<LoadedMcpConfig> {
    let workdir = std::env::current_dir()?;
    let loaded = ConfigLoader::new()
        .with_workdir(&workdir)
        .load()
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let discovered = discover_workspace_files(&workdir);
    Ok(LoadedMcpConfig {
        config: loaded.config,
        mcp_json: discovered.mcp_json,
        workdir,
    })
}

fn require_enabled_server<'a>(
    config: &'a FlmConfig,
    server_id: &str,
) -> flm_common::Result<&'a McpServerConfig> {
    if !config.mcp.enabled {
        return Err(flm_common::Error::Config(format!(
            "MCP client connections are disabled ({REASON_MCP_GLOBALLY_DISABLED})"
        )));
    }
    let Some(server) = config.mcp.servers.get(server_id) else {
        let known: Vec<&str> = config.mcp.servers.keys().map(String::as_str).collect();
        let known = if known.is_empty() {
            NONE_LABEL.to_owned()
        } else {
            known.join(COMMA_LIST_SEP)
        };
        return Err(flm_common::Error::Config(format!(
            "MCP server '{server_id}' is not configured (known servers: {known})"
        )));
    };
    if !server.enabled {
        return Err(flm_common::Error::Config(format!(
            "MCP server '{server_id}' is disabled in configuration"
        )));
    }
    Ok(server)
}

pub(super) fn build_runtime() -> flm_common::Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| {
            flm_common::Error::Config(format!("failed to initialize tokio runtime: {err}"))
        })
}

#[must_use]
pub(super) fn mcp_error(server_id: &str, err: &McpError) -> flm_common::Error {
    flm_common::Error::Config(format!("MCP server '{server_id}': {err}"))
}

#[must_use]
fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

async fn shutdown_quietly(transport: &dyn McpServerTransport) {
    if let Err(err) = transport.shutdown().await {
        tracing::warn!(
            server_id = transport.server_id(),
            error = %err,
            "MCP transport shutdown failed"
        );
    }
}

async fn connect_server(
    server_id: &str,
    cfg: &McpServerConfig,
    log: McpTrafficLog,
    timeout: Duration,
) -> Result<LiveServer, McpError> {
    let started = Instant::now();
    let transport = build_mcp_transport(server_id, cfg, log, timeout)?;
    match discover_with_timeout(transport.as_ref(), timeout).await {
        Ok(tools) => Ok(LiveServer {
            transport,
            tools,
            elapsed: started.elapsed(),
        }),
        Err(err) => {
            shutdown_quietly(transport.as_ref()).await;
            Err(err)
        }
    }
}

#[must_use]
fn policy_registry(config: &FlmConfig) -> ToolRegistry {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry.apply_flm_config(config);
    registry
}

/// Lists the MCP servers configured for the current workspace without connecting to them.
pub(super) fn run_servers() -> flm_common::Result<()> {
    let loaded = load_mcp_config()?;
    let paired_mesh = list_paired_mesh_nodes(&loaded.config.mcp);
    if !paired_mesh.is_empty() {
        tracing::debug!(
            count = paired_mesh.len(),
            "loaded paired mesh peripheral nodes"
        );
    }
    let servers = loaded
        .config
        .mcp
        .servers
        .values()
        .map(|cfg| {
            let (transport, endpoint) = transport_label(cfg);
            ServerRow {
                id: cfg.id.clone(),
                enabled: cfg.enabled,
                transport,
                endpoint,
                description: cfg.description.clone(),
                tool_overrides: cfg.tool_overrides.len(),
            }
        })
        .collect();
    let report = ServersReport {
        mcp_enabled: loaded.config.mcp.enabled,
        mcp_json: loaded.mcp_json,
        servers,
    };
    if crate::output::is_json() {
        crate::out_json!(&report);
        return Ok(());
    }
    if report.servers.is_empty() {
        if let Some(path) = &report.mcp_json
            && !flm_config::workspace::WorkspaceTrustStore::load_default()
                .is_workdir_and_root_trusted(&loaded.workdir)
        {
            crate::out_println!(
                "Found {} but workspace '{}' is untrusted; workspace MCP servers are skipped until trusted (re-run `flm mcp add` or trust the workspace).",
                path.display(),
                loaded.workdir.display()
            );
        } else {
            crate::out_println!(
                "No MCP servers configured (add .ferrislm/mcp.json or [mcp.servers.<id>] in agent.toml)."
            );
        }
        return Ok(());
    }
    crate::out_println!(
        "=== Configured MCP Servers ({} total, mcp {}) ===",
        report.servers.len(),
        if report.mcp_enabled {
            ENABLED_LABEL
        } else {
            DISABLED_LABEL
        }
    );
    for row in &report.servers {
        let state = if row.enabled {
            ENABLED_LABEL
        } else {
            DISABLED_LABEL
        };
        crate::out_println!(
            "• {:<16} {:<9} {:<6} {}",
            row.id,
            state,
            row.transport,
            row.endpoint
        );
    }
    if let Some(path) = &report.mcp_json {
        crate::out_println!("source: {}", path.display());
    }
    Ok(())
}

/// Connects to one configured server and lists the tools it advertises (live `tools/list`).
pub(super) fn run_tools(server_id: &str) -> flm_common::Result<()> {
    let loaded = load_mcp_config()?;
    let server_cfg = require_enabled_server(&loaded.config, server_id)?;
    let registry = policy_registry(&loaded.config);
    let traffic_log = McpTrafficLog::default();
    let runtime = build_runtime()?;
    let report = runtime.block_on(async {
        let live = connect_server(
            server_id,
            server_cfg,
            traffic_log.clone(),
            MCP_STARTUP_CONNECT_TIMEOUT,
        )
        .await
        .map_err(|err| mcp_error(server_id, &err))?;
        let transport = live.transport.describe().to_string();
        shutdown_quietly(live.transport.as_ref()).await;
        let tools = live
            .tools
            .into_iter()
            .map(|spec| {
                let canonical_name = canonical_mcp_tool_name(server_id, &spec.name);
                let name = strip_server_prefix(server_id, &spec.name).to_owned();
                let access_mode = flm_agent::mcp::infer_access_mode_with_annotations(
                    &spec.name,
                    spec.annotations.as_ref(),
                )
                .as_str();
                ToolRow {
                    name,
                    access_mode,
                    enabled: registry.is_tool_enabled(&canonical_name),
                    canonical_name,
                    description: spec.description,
                    input_schema: spec.input_schema,
                }
            })
            .collect();
        Ok::<ToolsReport, flm_common::Error>(ToolsReport {
            server: server_id.to_owned(),
            transport,
            elapsed_ms: elapsed_millis(live.elapsed),
            tools,
        })
    })?;
    super::append_mcp_traffic_logs_to_disk(&loaded.workdir, &traffic_log.entries(None, None));
    if crate::output::is_json() {
        crate::out_json!(&report);
        return Ok(());
    }
    crate::out_println!(
        "=== Tools on MCP server '{}' via {} ({} total, {} ms) ===",
        report.server,
        report.transport,
        report.tools.len(),
        report.elapsed_ms
    );
    for row in &report.tools {
        let suffix = if row.enabled {
            EMPTY_SUFFIX
        } else {
            TOOL_DISABLED_SUFFIX
        };
        crate::out_println!(
            "• {:<24} [{}]{} {}",
            row.name,
            row.access_mode,
            suffix,
            row.description
        );
    }
    Ok(())
}

fn parse_call_arguments(
    args_json: Option<&str>,
    args_file: Option<&Path>,
) -> flm_common::Result<Value> {
    let raw: Cow<'_, str> = match (args_json, args_file) {
        (Some(_), Some(_)) => {
            return Err(flm_common::Error::InvalidArgument(
                ERR_ARGS_MUTUALLY_EXCLUSIVE.to_owned(),
            ));
        }
        (Some(inline), None) => Cow::Borrowed(inline),
        (None, Some(path)) => Cow::Owned(std::fs::read_to_string(path)?),
        (None, None) => return Ok(Value::Object(serde_json::Map::new())),
    };
    let value: Value = serde_json::from_str(raw.trim()).map_err(|err| {
        flm_common::Error::InvalidArgument(format!("tool arguments are not valid JSON: {err}"))
    })?;
    if value.is_object() {
        Ok(value)
    } else {
        Err(flm_common::Error::InvalidArgument(
            ERR_ARGS_MUST_BE_JSON_OBJECT.to_owned(),
        ))
    }
}

fn find_live_spec<'a>(
    server_id: &str,
    tool: &str,
    tools: &'a [McpToolSpec],
) -> flm_common::Result<&'a McpToolSpec> {
    let wanted = strip_server_prefix(server_id, tool);
    tools
        .iter()
        .find(|spec| strip_server_prefix(server_id, &spec.name) == wanted)
        .ok_or_else(|| {
            let offered: Vec<&str> = tools
                .iter()
                .map(|spec| strip_server_prefix(server_id, &spec.name))
                .collect();
            let offered = if offered.is_empty() {
                NONE_LABEL.to_owned()
            } else {
                offered.join(COMMA_LIST_SEP)
            };
            flm_common::Error::Config(format!(
                "MCP server '{server_id}' does not offer tool '{wanted}' (offered: {offered})"
            ))
        })
}

/// Connects to one configured server and dispatches one tool call through the policy-gated [`ToolRegistry`].
///
/// Operator authorization; enablement, denies, validation and write-consent digests still apply.
pub(super) fn run_call(call: CallArgs<'_>) -> flm_common::Result<()> {
    let loaded = load_mcp_config()?;
    let server_cfg = require_enabled_server(&loaded.config, call.server)?;
    let arguments = parse_call_arguments(call.args_json, call.args_file)?;
    let manager = McpClientManager::from_mcp_config(&loaded.config.mcp)
        .with_consent_file(loaded.workdir.join(MCP_CONSENT_FILENAME));
    let mut registry = policy_registry(&loaded.config);
    let report = build_runtime()?.block_on(async {
        let live = connect_server(
            call.server,
            server_cfg,
            manager.traffic_log(),
            MCP_STARTUP_CONNECT_TIMEOUT,
        )
        .await
        .map_err(|err| mcp_error(call.server, &err))?;
        let (canonical_name, short_tool_name) =
            match find_live_spec(call.server, call.tool, &live.tools) {
                Ok(spec) => {
                    if call.consent {
                        manager.grant_tool_consent_for_spec(call.server, spec, now_unix_secs());
                    }
                    (
                        canonical_mcp_tool_name(call.server, &spec.name),
                        strip_server_prefix(call.server, &spec.name).to_owned(),
                    )
                }
                Err(err) => {
                    shutdown_quietly(live.transport.as_ref()).await;
                    return Err(err);
                }
            };
        manager.attach_connected_server(live.transport, live.tools);
        let bound = manager
            .register_into_tool_registry(&mut registry)
            .map_err(|err| flm_common::Error::Config(err.to_string()));
        let outcome = match bound {
            Ok(_) => {
                let started = Instant::now();
                match tokio::time::timeout(
                    DEFAULT_REQUEST_TIMEOUT,
                    registry.dispatch_authorized(&ToolName::new(&canonical_name), &arguments),
                )
                .await
                {
                    Ok(Ok(result)) => Ok(CallReport {
                        server: call.server.to_owned(),
                        tool: short_tool_name,
                        canonical_name: canonical_name.clone(),
                        consent_recorded: call.consent,
                        elapsed_ms: elapsed_millis(started.elapsed()),
                        result,
                    }),
                    Ok(Err(err)) => Err(flm_common::Error::Config(format!(
                        "tool '{canonical_name}' failed: {err}"
                    ))),
                    Err(elapsed) => Err(flm_common::Error::Config(format!(
                        "tool '{canonical_name}' timed out after {} ms ({elapsed})",
                        DEFAULT_REQUEST_TIMEOUT.as_millis()
                    ))),
                }
            }
            Err(err) => Err(err),
        };
        let recorded_traffic = manager.traffic_logs(None, None);
        manager.shutdown_all().await;
        super::append_mcp_traffic_logs_to_disk(&loaded.workdir, &recorded_traffic);
        outcome
    })?;
    if crate::output::is_json() {
        crate::out_json!(&report);
        return Ok(());
    }
    crate::out_println!(
        "=== {} on '{}' ({} ms) ===",
        report.canonical_name,
        report.server,
        report.elapsed_ms
    );
    match &report.result {
        Value::String(text) => crate::out_println!("{text}"),
        other => crate::out_println!("{}", serde_json::to_string_pretty(other)?),
    }
    Ok(())
}

async fn probe_server(config: &FlmConfig, cfg: &McpServerConfig) -> DoctorRow {
    let (transport, endpoint) = transport_label(cfg);
    let mut row = DoctorRow {
        id: cfg.id.clone(),
        transport,
        endpoint,
        verdict: DoctorVerdict::Disabled,
        tool_count: 0,
        elapsed_ms: 0,
        error: None,
    };
    if !config.mcp.enabled {
        row.error = Some(REASON_MCP_GLOBALLY_DISABLED.to_owned());
        return row;
    }
    if !cfg.enabled {
        return row;
    }
    match connect_server(
        &cfg.id,
        cfg,
        McpTrafficLog::default(),
        MCP_STARTUP_CONNECT_TIMEOUT,
    )
    .await
    {
        Ok(live) => {
            row.verdict = DoctorVerdict::Healthy;
            row.tool_count = live.tools.len();
            row.elapsed_ms = elapsed_millis(live.elapsed);
            shutdown_quietly(live.transport.as_ref()).await;
        }
        Err(err) => {
            row.verdict = DoctorVerdict::Failed;
            row.error = Some(err.to_string());
        }
    }
    row
}

/// Connects to every configured server in turn and reports reachability and tool counts.
pub(super) fn run_doctor() -> flm_common::Result<()> {
    let loaded = load_mcp_config()?;
    let servers: Vec<DoctorRow> = build_runtime()?.block_on(async {
        let mut rows = Vec::with_capacity(loaded.config.mcp.servers.len());
        for cfg in loaded.config.mcp.servers.values() {
            rows.push(probe_server(&loaded.config, cfg).await);
        }
        rows
    });
    let count_verdict = |v| servers.iter().filter(|row| row.verdict == v).count();
    let report = DoctorReport {
        healthy: count_verdict(DoctorVerdict::Healthy),
        failed: count_verdict(DoctorVerdict::Failed),
        disabled: count_verdict(DoctorVerdict::Disabled),
        servers,
    };
    if crate::output::is_json() {
        crate::out_json!(&report);
    } else {
        crate::out_println!(
            "=== MCP Doctor ({} ok, {} failed, {} disabled) ===",
            report.healthy,
            report.failed,
            report.disabled
        );
        for row in &report.servers {
            let detail = match (&row.verdict, &row.error) {
                (DoctorVerdict::Healthy, _) => {
                    format!("{} tools in {} ms", row.tool_count, row.elapsed_ms)
                }
                (_, Some(err)) => err.clone(),
                (verdict, None) => verdict.label().to_owned(),
            };
            crate::out_println!(
                "{} {:<16} {:<6} {} — {}",
                row.verdict.glyph(),
                row.id,
                row.transport,
                row.endpoint,
                detail
            );
        }
    }
    if report.failed > 0 {
        return Err(flm_common::Error::Config(format!(
            "{} of {} MCP server(s) failed the health check",
            report.failed,
            report.servers.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn stdio_server(id: &str, enabled: bool) -> McpServerConfig {
        McpServerConfig {
            id: id.to_owned(),
            enabled,
            transport: McpTransportConfig::Stdio {
                command: "flm".to_owned(),
                args: vec!["mcp".to_owned(), "serve".to_owned()],
                env: BTreeMap::new(),
            },
            tool_overrides: BTreeMap::new(),
            description: None,
        }
    }

    #[test]
    fn transport_label_renders_command_line_and_url() {
        let (kind, endpoint) = transport_label(&stdio_server("a", true));
        assert_eq!(
            (kind, endpoint.as_str()),
            (TRANSPORT_LABEL_STDIO, "flm mcp serve")
        );
        let http = McpServerConfig {
            transport: McpTransportConfig::Http {
                url: "https://example.test/mcp".to_owned(),
                auth_token: None,
            },
            ..stdio_server("b", true)
        };
        let (kind, endpoint) = transport_label(&http);
        assert_eq!(
            (kind, endpoint.as_str()),
            (TRANSPORT_LABEL_HTTP, "https://example.test/mcp")
        );
    }

    #[test]
    fn require_enabled_server_reports_unknown_disabled_and_global_switch() {
        let mut config = FlmConfig::default();
        config
            .mcp
            .servers
            .insert("off".to_owned(), stdio_server("off", false));
        config
            .mcp
            .servers
            .insert("on".to_owned(), stdio_server("on", true));
        assert!(require_enabled_server(&config, "on").is_ok());
        let unknown = require_enabled_server(&config, "nope")
            .expect_err("unknown server must be rejected")
            .to_string();
        assert!(unknown.contains("not configured") && unknown.contains("off, on"));
        let disabled = require_enabled_server(&config, "off")
            .expect_err("disabled server must be rejected")
            .to_string();
        assert!(disabled.contains("disabled"));
        config.mcp.enabled = false;
        let global = require_enabled_server(&config, "on")
            .expect_err("global switch must reject every server")
            .to_string();
        assert!(global.contains(REASON_MCP_GLOBALLY_DISABLED));
    }

    #[test]
    fn parse_call_arguments_requires_a_json_object() {
        assert!(parse_call_arguments(None, None).is_ok_and(|v| v.is_object()));
        assert!(parse_call_arguments(Some(r#"{"expression":"1+1"}"#), None).is_ok());
        assert!(parse_call_arguments(Some("[1,2]"), None).is_err());
        assert!(parse_call_arguments(Some("not json"), None).is_err());
        assert!(parse_call_arguments(Some("{}"), Some(Path::new("unused.json"))).is_err());
    }

    #[test]
    fn find_live_spec_accepts_raw_and_canonical_names() {
        let spec = McpToolSpec::new("calculator", "", Value::Object(serde_json::Map::new()));
        let tools = vec![spec];
        assert!(find_live_spec("flm", "calculator", &tools).is_ok());
        assert!(find_live_spec("flm", "mcp__flm__calculator", &tools).is_ok());
        let missing = find_live_spec("flm", "clock", &tools)
            .expect_err("unknown tool must be rejected")
            .to_string();
        assert!(missing.contains("does not offer tool 'clock'") && missing.contains("calculator"));
    }
}

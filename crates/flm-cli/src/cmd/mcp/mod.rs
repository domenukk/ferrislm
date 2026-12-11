#![forbid(unsafe_code)]
//! Model Context Protocol (MCP) JSON-RPC 2.0 server transport & tool catalog CLI.
//!
//! Exposes native `FerrisLM` agent tools (`read_file`, `edit_file`, `list_dir`, `shell`, etc.)
//! directly to external agents, Claude Code, Cursor, and IDEs over standard input/output (stdio).
//! The operator-facing *client* verbs (`servers`, `tools`, `call`, `doctor`) live in `client`.

pub mod cli;
pub mod client;
pub mod runtime;

use std::{
    io::{BufRead, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use clap::Subcommand;
use flm_agent::{
    Policy, ToolRegistry,
    config::AgentConfig,
    mcp::{McpServerAdapter, McpToolSpec},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "flm";
const METHOD_INITIALIZE: &str = "initialize";
const METHOD_INITIALIZED: &str = "notifications/initialized";
const METHOD_PING: &str = "ping";
const METHOD_TOOLS_LIST: &str = "tools/list";
const METHOD_TOOLS_CALL: &str = "tools/call";

const JSONRPC_VERSION: &str = "2.0";
const ERR_PARSE: i32 = -32700;
const ERR_METHOD_NOT_FOUND: i32 = -32601;
const ERR_INVALID_PARAMS: i32 = -32602;
const ERR_UNAUTHORIZED: i32 = -32001;

const META_FIELD_KEY: &str = "_meta";
const AUTH_TOKEN_CAMEL_KEY: &str = "authToken";
const AUTH_TOKEN_SNAKE_KEY: &str = "auth_token";
const ERR_UNAUTHORIZED_MESSAGE: &str = "Unauthorized: valid MCP server auth token required";
const ERR_MISSING_TOOLS_CALL_PARAMS: &str = "Missing parameters for tools/call";
const CONTENT_TYPE_TEXT: &str = "text";
const CURRENT_DIR_FALLBACK: &str = ".";
const DEFAULT_LOGS_LIMIT: usize = 50;
const DIR_INBOUND_LABEL: &str = "<- IN ";
const DIR_OUTBOUND_LABEL: &str = "-> OUT";
const NDJSON_LINE_FEED: u8 = b'\n';

/// Subcommands for `flm mcp`.
#[derive(Subcommand, Debug, Clone)]
pub enum McpSubcommand {
    /// Serve native agent tools over MCP JSON-RPC 2.0.
    Serve {
        /// Use standard input and output (stdio) JSON-RPC 2.0 transport.
        #[arg(long, default_value_t = true)]
        stdio: bool,
        /// Override MCP server exposure scope (`disabled`, `unix_socket_only`, `loopback_only`, `general`).
        #[arg(long)]
        exposure: Option<String>,
        /// Optional Bearer / auth token required in JSON-RPC `_meta.authToken` (or `FLM_MCP_AUTH_TOKEN`).
        #[arg(long)]
        auth_token: Option<String>,
    },
    /// View or update the built-in MCP server exposure scope (`disabled`, `unix_socket_only`, `loopback_only`, `general`) and optional auth token.
    Exposure {
        /// Set `[mcp].server_exposure_scope` (`disabled`, `unix_socket_only`, `loopback_only`, `general`).
        #[arg(long)]
        scope: Option<String>,
        /// Set `[mcp].server_auth_token` required by `/mcp` and `flm mcp serve`.
        #[arg(long)]
        auth_token: Option<String>,
        /// Clear `[mcp].server_auth_token`.
        #[arg(long)]
        clear_auth_token: bool,
    },
    /// List all native tools available to be exposed over MCP.
    List,
    /// View recorded MCP JSON-RPC traffic frames.
    Logs {
        /// Optional MCP server filter.
        #[arg(long, short)]
        server: Option<String>,
        /// Maximum number of traffic log entries to display.
        #[arg(long, default_value_t = DEFAULT_LOGS_LIMIT)]
        limit: usize,
    },
    /// List the MCP servers configured for this workspace (`mcp.json` / `[mcp.servers]`).
    Servers,
    /// Connect to one configured MCP server and list the tools it advertises (live `tools/list`).
    Tools {
        /// Configured server id.
        server: String,
    },
    /// Connect to one configured MCP server and call one of its tools through the agent's
    /// policy-gated tool registry (live `tools/call`).
    Call {
        /// Configured server id.
        server: String,
        /// Tool name as advertised by the server (or its canonical `mcp__<server>__<tool>` form).
        tool: String,
        /// Inline JSON object with the tool arguments.
        #[arg(long, conflicts_with = "args_file")]
        args: Option<String>,
        /// Path to a file containing the JSON object with the tool arguments.
        #[arg(long, value_name = "PATH")]
        args_file: Option<PathBuf>,
        /// Record SHA-256 schema consent for the live tool spec before calling
        /// (required once for write-capable tools).
        #[arg(long)]
        consent: bool,
    },
    /// Connect to every configured MCP server and report reachability and tool counts.
    Doctor,
    /// Add or update an MCP server entry in the workspace `mcp.json`.
    Add {
        /// Unique server identifier (e.g., `github`, `sqlite`, `filesystem`).
        id: String,
        /// Command executable for a stdio MCP server (mutually exclusive with `--url`).
        #[arg(long, conflicts_with = "url")]
        command: Option<String>,
        /// Command-line arguments passed to `--command`.
        #[arg(long = "arg", allow_hyphen_values = true)]
        args: Vec<String>,
        /// HTTP/SSE endpoint URL for a remote MCP server (mutually exclusive with `--command`).
        #[arg(long, conflicts_with = "command")]
        url: Option<String>,
        /// Optional Bearer token for an HTTP/SSE MCP server.
        #[arg(long)]
        auth_token: Option<String>,
        /// Optional human-readable description of the MCP server.
        #[arg(long)]
        description: Option<String>,
    },
    /// Remove an MCP server entry from the workspace `mcp.json`.
    Remove {
        /// Configured server identifier to remove.
        id: String,
    },
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Option<Value>,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse<T> {
    jsonrpc: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<T>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

#[derive(Debug, Serialize)]
struct InitializeResult {
    #[serde(rename = "protocolVersion")]
    protocol_version: &'static str,
    capabilities: ServerCapabilities,
    #[serde(rename = "serverInfo")]
    server_info: ServerInfo,
}

#[derive(Debug, Serialize)]
struct ServerCapabilities {
    tools: ToolsCapability,
}

#[derive(Debug, Serialize)]
struct ToolsCapability {
    #[serde(rename = "listChanged")]
    list_changed: bool,
}

#[derive(Debug, Serialize)]
struct ServerInfo {
    name: &'static str,
    version: &'static str,
}

#[derive(Debug, Serialize)]
struct ToolsListResult {
    tools: Vec<McpToolSpec>,
}

#[derive(Debug, Serialize)]
struct ToolCallResult {
    content: Vec<ToolCallContent>,
    #[serde(rename = "isError")]
    is_error: bool,
}

#[derive(Debug, Serialize)]
struct ToolCallContent {
    #[serde(rename = "type")]
    content_type: &'static str,
    text: String,
}

#[derive(Debug, Deserialize)]
struct ToolCallParams {
    name: String,
    #[serde(default)]
    arguments: Option<Value>,
}

const ENV_MCP_SERVER_AUTH_TOKEN: &str = "FLM_MCP_SERVER_AUTH_TOKEN";

#[must_use]
fn load_cli_flm_config() -> flm_config::FlmConfig {
    if let Some(store_dir) = flm_config::cli_store_dir_override() {
        let override_toml = store_dir.join(flm_config::CONFIG_FILE_NAME);
        if override_toml.is_file()
            && let Ok(raw) = std::fs::read_to_string(&override_toml)
            && let Ok(parsed) = flm_config::FlmConfig::from_toml(&raw)
        {
            return parsed;
        }
    }
    let workdir = std::env::current_dir().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "failed to read current_dir; defaulting to '.'");
        PathBuf::from(CURRENT_DIR_FALLBACK)
    });
    match flm_config::ConfigLoader::new()
        .with_workdir(&workdir)
        .load()
    {
        Ok(loaded) => loaded.config,
        Err(err) => {
            tracing::debug!(error = %err, "failed to load flm config for MCP server; using defaults");
            flm_config::FlmConfig::default()
        }
    }
}

fn resolve_mcp_config_persistence_dir() -> PathBuf {
    if let Some(store_dir) = flm_config::cli_store_dir_override() {
        return store_dir;
    }
    let workdir = std::env::current_dir().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "failed to read current_dir; defaulting to '.'");
        PathBuf::from(CURRENT_DIR_FALLBACK)
    });
    let dot_flm = workdir.join(".flm");
    if dot_flm.is_dir() {
        return dot_flm;
    }
    if workdir.join(flm_config::CONFIG_FILE_NAME).is_file() {
        return workdir;
    }
    dot_flm
}

fn build_server_adapter_with_overrides(
    exposure_override: Option<&str>,
) -> flm_common::Result<(McpServerAdapter, flm_config::mcp::McpConfig)> {
    let policy = Policy::default_desktop();
    let mut flm_cfg = load_cli_flm_config();
    if let Some(raw_scope) = exposure_override {
        let parsed = flm_config::mcp::McpServerExposureScope::parse_scope(raw_scope).ok_or_else(
            || {
                flm_common::Error::Config(format!(
                    "Invalid MCP exposure scope '{raw_scope}' (expected disabled, unix_socket_only, loopback_only, or general)"
                ))
            },
        )?;
        flm_cfg.mcp.server_exposure_scope = parsed;
        flm_cfg.mcp.expose_builtin_tools_as_server =
            parsed != flm_config::mcp::McpServerExposureScope::Disabled;
    }
    let scope = flm_cfg.mcp.effective_exposure_scope();
    let registry = if scope.allows_stdio_or_unix_socket() {
        let config = AgentConfig {
            tools: flm_cfg.tools,
            ..AgentConfig::default()
        };
        ToolRegistry::with_builtins_and_config(policy, &config)
    } else {
        ToolRegistry::new(policy)
    };
    Ok((McpServerAdapter::new(registry), flm_cfg.mcp))
}

#[must_use]
fn build_server_adapter() -> McpServerAdapter {
    match build_server_adapter_with_overrides(None) {
        Ok((adapter, _)) => adapter,
        Err(err) => {
            tracing::debug!(error = %err, "fallback to default desktop adapter");
            McpServerAdapter::new(ToolRegistry::with_builtins(Policy::default_desktop()))
        }
    }
}

#[derive(Debug, Serialize)]
struct McpListReportJson<'a> {
    count: usize,
    tools: &'a [McpToolSpec],
}

#[derive(Debug, Serialize)]
struct McpLogsReportJson<'a> {
    server: Option<&'a str>,
    limit: usize,
    count: usize,
    logs: &'a [flm_agent::mcp::McpRpcLogEntry],
}

#[derive(Debug, Serialize)]
struct McpTransportPermissionsJson {
    allows_stdio_or_unix_socket: bool,
    allows_loopback_tcp: bool,
    allows_lan_tcp: bool,
}

#[derive(Debug, Serialize)]
struct McpExposureReportJson<'a> {
    exposure_scope: &'a str,
    #[serde(flatten)]
    transports: McpTransportPermissionsJson,
    auth_token_required: bool,
}

fn run_mcp_list_command() {
    let adapter = build_server_adapter();
    let specs = adapter.list_tool_specs();
    if crate::output::is_json() {
        crate::out_json!(&McpListReportJson {
            count: specs.len(),
            tools: &specs,
        });
        return;
    }
    crate::out_println!(
        "=== Registered Native Tools Exposed via MCP ({} total) ===",
        specs.len()
    );
    for spec in &specs {
        crate::out_println!("• {:<20} {}", spec.name, spec.description);
    }
}

const MCP_TRAFFIC_LOG_FILENAME: &str = "mcp_traffic.jsonl";
const MAX_PERSISTED_MCP_TRAFFIC_LINES: usize = 500;

/// Resolves the preferred on-disk `.flm/mcp_traffic.jsonl` path for persisting MCP client traffic (`B-12`).
#[must_use]
pub fn resolve_mcp_traffic_log_write_path(workdir: &Path) -> PathBuf {
    let ws_flm = workdir.join(".flm");
    if ws_flm.is_dir() {
        return ws_flm.join(MCP_TRAFFIC_LOG_FILENAME);
    }
    crate::cmd::state_cmd::resolve_shared_store_dir(None).join(MCP_TRAFFIC_LOG_FILENAME)
}

/// Appends [`flm_agent::mcp::McpRpcLogEntry`] records to disk (`0o600` JSONL, bounded to 500 lines, `B-12`).
pub fn append_mcp_traffic_logs_to_disk(workdir: &Path, entries: &[flm_agent::mcp::McpRpcLogEntry]) {
    use std::io::Write as _;
    if entries.is_empty() {
        return;
    }
    let log_path = resolve_mcp_traffic_log_write_path(workdir);
    if let Some(parent) = log_path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = std::fs::create_dir_all(parent)
    {
        tracing::debug!(error = %err, dir = %parent.display(), "failed creating MCP traffic log directory");
        return;
    }
    let mut lines: Vec<String> = match std::fs::read_to_string(&log_path) {
        Ok(existing) => existing
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(str::to_owned)
            .collect(),
        Err(err) => {
            tracing::trace!(error = %err, path = %log_path.display(), "creating fresh MCP traffic log");
            Vec::new()
        }
    };
    for entry in entries {
        match serde_json::to_string(entry) {
            Ok(serialized) => lines.push(serialized),
            Err(err) => {
                tracing::debug!(error = %err, "failed serializing McpRpcLogEntry");
            }
        }
    }
    if lines.len() > MAX_PERSISTED_MCP_TRAFFIC_LINES {
        let drop_count = lines.len().saturating_sub(MAX_PERSISTED_MCP_TRAFFIC_LINES);
        lines.drain(..drop_count);
    }
    let mut body = lines.join("\n");
    if !body.is_empty() {
        body.push('\n');
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    match opts.open(&log_path) {
        Ok(mut f) => {
            if let Err(err) = f.write_all(body.as_bytes()) {
                tracing::debug!(error = %err, path = %log_path.display(), "failed writing MCP traffic log");
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, path = %log_path.display(), "failed opening MCP traffic log");
        }
    }
}

/// Reads persisted [`flm_agent::mcp::McpRpcLogEntry`] records from workspace `.flm/mcp_traffic.jsonl`,
/// `~/.flm/mcp_traffic.jsonl`, and the shared store directory (`B-12`).
#[must_use]
pub fn read_persisted_mcp_traffic_logs(
    workdir: &Path,
    server: Option<&str>,
    limit: usize,
) -> Vec<flm_agent::mcp::McpRpcLogEntry> {
    const HOME_ENV_KEYS: [&str; 2] = ["HOME", "USERPROFILE"];
    let mut candidates = vec![
        workdir.join(".flm").join(MCP_TRAFFIC_LOG_FILENAME),
        crate::cmd::state_cmd::resolve_shared_store_dir(None).join(MCP_TRAFFIC_LOG_FILENAME),
    ];
    for home_key in HOME_ENV_KEYS {
        if let Some(home_os) = std::env::var_os(home_key) {
            let home_pb = PathBuf::from(home_os);
            if !home_pb.as_os_str().is_empty() {
                candidates.push(home_pb.join(".flm").join(MCP_TRAFFIC_LOG_FILENAME));
            }
        }
    }
    let mut all_entries: Vec<flm_agent::mcp::McpRpcLogEntry> = Vec::new();
    let mut seen_paths = std::collections::HashSet::new();
    for path in candidates {
        let canon = std::fs::canonicalize(&path).unwrap_or_else(|_err| path.clone());
        if !seen_paths.insert(canon) {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<flm_agent::mcp::McpRpcLogEntry>(trimmed) {
                Ok(entry) => {
                    if server.is_none_or(|wanted| entry.server_id == wanted) {
                        all_entries.push(entry);
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, path = %path.display(), "skipping malformed mcp_traffic.jsonl line");
                }
            }
        }
    }
    all_entries.sort_by_key(|e| e.timestamp_ms);
    if all_entries.len() > limit {
        let start = all_entries.len().saturating_sub(limit);
        all_entries.drain(..start);
    }
    all_entries
}

fn run_mcp_logs_command(server: Option<&str>, limit: usize) {
    let workdir = std::env::current_dir().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "current_dir fallback in run_mcp_logs_command");
        PathBuf::from(".")
    });
    let logs = read_persisted_mcp_traffic_logs(&workdir, server, limit.max(1));
    if crate::output::is_json() {
        crate::out_json!(&McpLogsReportJson {
            server,
            limit,
            count: logs.len(),
            logs: &logs,
        });
        return;
    }
    if logs.is_empty() {
        if let Some(srv) = server {
            crate::out_println!("No MCP JSON-RPC traffic logged for server '{srv}'.");
        } else {
            crate::out_println!("No MCP JSON-RPC traffic logged yet.");
        }
    } else {
        crate::out_println!("=== MCP JSON-RPC Traffic Logs ({} entries) ===", logs.len());
        for entry in &logs {
            let dir_str = match entry.direction {
                flm_agent::mcp::McpRpcDirection::Inbound => DIR_INBOUND_LABEL,
                flm_agent::mcp::McpRpcDirection::Outbound => DIR_OUTBOUND_LABEL,
            };
            crate::out_println!(
                "[{}] {} [{}] {} (latency: {}ms): {}",
                entry.timestamp_ms,
                dir_str,
                entry.server_id,
                entry.method,
                entry.latency_ms,
                entry.json_payload
            );
        }
    }
}

fn run_mcp_exposure_command(
    scope: Option<&str>,
    auth_token: Option<&str>,
    clear_auth_token: bool,
) -> flm_common::Result<()> {
    let mut cfg = load_cli_flm_config();
    let mutated = scope.is_some() || auth_token.is_some() || clear_auth_token;
    if let Some(raw_scope) = scope {
        let parsed =
            flm_config::mcp::McpServerExposureScope::parse_scope(raw_scope).ok_or_else(|| {
                flm_common::Error::Config(format!(
                    "Invalid MCP exposure scope '{raw_scope}' (expected disabled, unix_socket_only, loopback_only, or general)"
                ))
            })?;
        cfg.mcp.server_exposure_scope = parsed;
        cfg.mcp.expose_builtin_tools_as_server =
            parsed != flm_config::mcp::McpServerExposureScope::Disabled;
    }
    let target_dir = resolve_mcp_config_persistence_dir();
    if clear_auth_token {
        cfg.mcp.server_auth_token = None;
    } else if let Some(tok) = auth_token {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            cfg.mcp.server_auth_token = None;
        } else if trimmed.starts_with("env:") || trimmed.starts_with("keychain:") {
            cfg.mcp.server_auth_token = Some(trimmed.to_owned());
        } else {
            let local_secret_path = target_dir.join("agent.local.toml");
            crate::cmd::cluster::upsert_secret_in_local_toml(
                &local_secret_path,
                ENV_MCP_SERVER_AUTH_TOKEN,
                trimmed,
            )?;
            cfg.mcp.server_auth_token = Some(format!("env:{ENV_MCP_SERVER_AUTH_TOKEN}"));
        }
    }
    if mutated {
        std::fs::create_dir_all(&target_dir).map_err(flm_common::Error::Io)?;
        let serialized = cfg.to_toml().map_err(|e| {
            flm_common::Error::Config(format!("failed serializing agent.toml: {e}"))
        })?;
        std::fs::write(target_dir.join(flm_config::CONFIG_FILE_NAME), serialized)
            .map_err(flm_common::Error::Io)?;
    }
    let effective = cfg.mcp.effective_exposure_scope();
    let has_token = cfg
        .mcp
        .server_auth_token
        .as_deref()
        .is_some_and(|t| !t.trim().is_empty());
    if crate::output::is_json() {
        crate::out_json!(&McpExposureReportJson {
            exposure_scope: effective.as_str(),
            transports: McpTransportPermissionsJson {
                allows_stdio_or_unix_socket: effective.allows_stdio_or_unix_socket(),
                allows_loopback_tcp: effective.allows_loopback_tcp(),
                allows_lan_tcp: effective.allows_lan_tcp(),
            },
            auth_token_required: has_token,
        });
        return Ok(());
    }
    crate::out_println!(
        "MCP Server Exposure Scope: {} (stdio/unix_socket={}, loopback_tcp={}, lan_tcp={}, auth_token_required={})",
        effective.as_str(),
        effective.allows_stdio_or_unix_socket(),
        effective.allows_loopback_tcp(),
        effective.allows_lan_tcp(),
        has_token,
    );
    Ok(())
}

/// Executes an MCP CLI subcommand.
///
/// # Errors
/// Returns [`flm_common::Error`] if transport I/O fails, the workspace configuration cannot be
/// loaded, the addressed server is unknown/disabled/unreachable, or a called tool fails.
pub fn run_mcp_command(cmd: &McpSubcommand) -> flm_common::Result<()> {
    match cmd {
        McpSubcommand::List => {
            run_mcp_list_command();
            Ok(())
        }
        McpSubcommand::Logs { server, limit } => {
            run_mcp_logs_command(server.as_deref(), *limit);
            Ok(())
        }
        McpSubcommand::Serve {
            stdio: _,
            exposure,
            auth_token,
        } => {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| {
                    flm_common::Error::Config(format!("failed to initialize tokio runtime: {e}"))
                })?;
            rt.block_on(run_stdio_server(exposure.as_deref(), auth_token.as_deref()))
        }
        McpSubcommand::Exposure {
            scope,
            auth_token,
            clear_auth_token,
        } => run_mcp_exposure_command(scope.as_deref(), auth_token.as_deref(), *clear_auth_token),
        McpSubcommand::Servers => client::run_servers(),
        McpSubcommand::Tools { server } => client::run_tools(server),
        McpSubcommand::Call {
            server,
            tool,
            args,
            args_file,
            consent,
        } => client::run_call(client::CallArgs {
            server,
            tool,
            args_json: args.as_deref(),
            args_file: args_file.as_deref(),
            consent: *consent,
        }),
        McpSubcommand::Doctor => client::run_doctor(),
        McpSubcommand::Add {
            id,
            command,
            args,
            url,
            auth_token,
            description,
        } => client::run_add_server(
            id,
            command.as_deref(),
            args,
            url.as_deref(),
            auth_token.as_deref(),
            description.as_deref(),
        ),
        McpSubcommand::Remove { id } => client::run_remove_server(id),
    }
}

async fn run_stdio_server(
    exposure_override: Option<&str>,
    auth_token_override: Option<&str>,
) -> flm_common::Result<()> {
    let (adapter_inner, mut mcp_cfg) = build_server_adapter_with_overrides(exposure_override)?;
    if let Some(tok) = auth_token_override {
        let trimmed = tok.trim();
        mcp_cfg.server_auth_token = (!trimmed.is_empty()).then(|| trimmed.to_owned());
    }
    let adapter = Arc::new(adapter_inner);
    let mut reader = std::io::BufReader::new(std::io::stdin());
    let mut stdout = std::io::stdout();

    tracing::info!("MCP stdio server listening on stdin...");
    serve_stdio_streams(&mut reader, &mut stdout, &adapter, &mcp_cfg).await?;
    tracing::info!("MCP stdio server stopped on EOF");
    Ok(())
}

#[must_use]
fn extract_presented_auth_token(params: Option<&Value>) -> Option<&str> {
    params
        .and_then(|p| {
            p.get(META_FIELD_KEY)
                .and_then(|m| {
                    m.get(AUTH_TOKEN_CAMEL_KEY)
                        .or_else(|| m.get(AUTH_TOKEN_SNAKE_KEY))
                })
                .or_else(|| p.get(AUTH_TOKEN_CAMEL_KEY))
        })
        .and_then(Value::as_str)
}

async fn serve_stdio_streams<R: BufRead, W: Write>(
    reader: &mut R,
    stdout: &mut W,
    adapter: &Arc<McpServerAdapter>,
    mcp_cfg: &flm_config::mcp::McpConfig,
) -> flm_common::Result<()> {
    let mut line_buf = String::new();
    let mut out_buf: Vec<u8> = Vec::new();

    loop {
        line_buf.clear();
        let bytes_read = reader
            .read_line(&mut line_buf)
            .map_err(|e| flm_common::Error::Config(format!("stdin read error: {e}")))?;
        if bytes_read == 0 {
            break;
        }
        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }

        let request: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(req) => req,
            Err(err) => {
                let err_resp: JsonRpcResponse<()> = JsonRpcResponse {
                    jsonrpc: JSONRPC_VERSION,
                    id: None,
                    result: None,
                    error: Some(JsonRpcError {
                        code: ERR_PARSE,
                        message: format!("Parse error: {err}"),
                    }),
                };
                if serialize_rpc_response_into(&err_resp, &mut out_buf) {
                    flush_ndjson_frame(stdout, &mut out_buf)?;
                }
                continue;
            }
        };

        let presented_tok = extract_presented_auth_token(request.params.as_ref());
        if !mcp_cfg.verify_server_auth_token(presented_tok) {
            let err_resp: JsonRpcResponse<()> = JsonRpcResponse {
                jsonrpc: JSONRPC_VERSION,
                id: request.id,
                result: None,
                error: Some(JsonRpcError {
                    code: ERR_UNAUTHORIZED,
                    message: ERR_UNAUTHORIZED_MESSAGE.to_owned(),
                }),
            };
            if serialize_rpc_response_into(&err_resp, &mut out_buf) {
                flush_ndjson_frame(stdout, &mut out_buf)?;
            }
            continue;
        }
        if handle_request(adapter, request, &mut out_buf).await {
            flush_ndjson_frame(stdout, &mut out_buf)?;
        }
    }

    Ok(())
}

fn flush_ndjson_frame<W: Write>(stdout: &mut W, out_buf: &mut Vec<u8>) -> std::io::Result<()> {
    out_buf.push(NDJSON_LINE_FEED);
    stdout.write_all(out_buf)?;
    stdout.flush()
}

fn serialize_rpc_response_into<T: Serialize>(
    resp: &JsonRpcResponse<T>,
    out_buf: &mut Vec<u8>,
) -> bool {
    out_buf.clear();
    match serde_json::to_writer(&mut *out_buf, resp) {
        Ok(()) => true,
        Err(err) => {
            tracing::error!(error = %err, "Failed to serialize JSON-RPC response");
            false
        }
    }
}

async fn handle_tools_call_request(
    adapter: &Arc<McpServerAdapter>,
    id: Option<Value>,
    raw_params: Option<Value>,
    out_buf: &mut Vec<u8>,
) -> bool {
    let params = if let Some(p) = raw_params {
        match serde_json::from_value::<ToolCallParams>(p) {
            Ok(parsed) => parsed,
            Err(err) => {
                let resp: JsonRpcResponse<()> = JsonRpcResponse {
                    jsonrpc: JSONRPC_VERSION,
                    id,
                    result: None,
                    error: Some(JsonRpcError {
                        code: ERR_INVALID_PARAMS,
                        message: format!("Invalid tool call parameters: {err}"),
                    }),
                };
                return serialize_rpc_response_into(&resp, out_buf);
            }
        }
    } else {
        let resp: JsonRpcResponse<()> = JsonRpcResponse {
            jsonrpc: JSONRPC_VERSION,
            id,
            result: None,
            error: Some(JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: ERR_MISSING_TOOLS_CALL_PARAMS.to_owned(),
            }),
        };
        return serialize_rpc_response_into(&resp, out_buf);
    };

    let args = params
        .arguments
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    let call_res = adapter.call_tool(&params.name, args).await;

    let (text, is_error) = match call_res {
        Ok(val) => match serde_json::to_string_pretty(&val) {
            Ok(formatted) => (formatted, false),
            Err(err) => {
                tracing::debug!(error = %err, "Fallback to Display formatting for tool result");
                (val.to_string(), false)
            }
        },
        Err(err) => (err.to_string(), true),
    };

    let res = ToolCallResult {
        content: vec![ToolCallContent {
            content_type: CONTENT_TYPE_TEXT,
            text,
        }],
        is_error,
    };

    let resp = JsonRpcResponse {
        jsonrpc: JSONRPC_VERSION,
        id,
        result: Some(res),
        error: None,
    };
    serialize_rpc_response_into(&resp, out_buf)
}

async fn handle_request(
    adapter: &Arc<McpServerAdapter>,
    request: JsonRpcRequest,
    out_buf: &mut Vec<u8>,
) -> bool {
    let id = request.id;
    if request.jsonrpc != JSONRPC_VERSION {
        let resp: JsonRpcResponse<()> = JsonRpcResponse {
            jsonrpc: JSONRPC_VERSION,
            id,
            result: None,
            error: Some(JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: format!("Unsupported jsonrpc version '{}'", request.jsonrpc),
            }),
        };
        return serialize_rpc_response_into(&resp, out_buf);
    }
    let method = request.method.as_str();

    match method {
        METHOD_INITIALIZE => {
            let res = InitializeResult {
                protocol_version: PROTOCOL_VERSION,
                capabilities: ServerCapabilities {
                    tools: ToolsCapability {
                        list_changed: false,
                    },
                },
                server_info: ServerInfo {
                    name: SERVER_NAME,
                    version: env!("CARGO_PKG_VERSION"),
                },
            };
            let resp = JsonRpcResponse {
                jsonrpc: JSONRPC_VERSION,
                id,
                result: Some(res),
                error: None,
            };
            serialize_rpc_response_into(&resp, out_buf)
        }
        METHOD_INITIALIZED => false,
        METHOD_PING => {
            let resp: JsonRpcResponse<serde_json::Map<String, Value>> = JsonRpcResponse {
                jsonrpc: JSONRPC_VERSION,
                id,
                result: Some(serde_json::Map::new()),
                error: None,
            };
            serialize_rpc_response_into(&resp, out_buf)
        }
        METHOD_TOOLS_LIST => {
            let res = ToolsListResult {
                tools: adapter.list_tool_specs(),
            };
            let resp = JsonRpcResponse {
                jsonrpc: JSONRPC_VERSION,
                id,
                result: Some(res),
                error: None,
            };
            serialize_rpc_response_into(&resp, out_buf)
        }
        METHOD_TOOLS_CALL => handle_tools_call_request(adapter, id, request.params, out_buf).await,
        unknown => {
            let resp: JsonRpcResponse<()> = JsonRpcResponse {
                jsonrpc: JSONRPC_VERSION,
                id,
                result: None,
                error: Some(JsonRpcError {
                    code: ERR_METHOD_NOT_FOUND,
                    message: format!("Method '{unknown}' not found"),
                }),
            };
            serialize_rpc_response_into(&resp, out_buf)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[tokio::test]
    async fn serve_stdio_streams_reuses_buffers_and_enforces_meta_auth_tokens()
    -> Result<(), Box<dyn std::error::Error>> {
        let adapter = Arc::new(McpServerAdapter::new(ToolRegistry::with_builtins(
            Policy::default_desktop(),
        )));
        let mcp_cfg = flm_config::mcp::McpConfig {
            server_auth_token: Some("sec_tok_99".to_owned()),
            ..flm_config::mcp::McpConfig::default()
        };

        let ndjson_input = concat!(
            "\n",
            "not-valid-json\n",
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\",\"params\":{\"_meta\":{\"authToken\":\"sec_tok_99\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\",\"params\":{\"_meta\":{\"auth_token\":\"sec_tok_99\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\",\"params\":{\"authToken\":\"sec_tok_99\"}}\n",
        );
        let mut reader = Cursor::new(ndjson_input.as_bytes());
        let mut output: Vec<u8> = Vec::new();

        serve_stdio_streams(&mut reader, &mut output, &adapter, &mcp_cfg).await?;
        let text = String::from_utf8(output)?;
        let frames: Vec<Value> = text
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(frames.len(), 4);
        assert_eq!(
            frames.first().and_then(|f| f["error"]["code"].as_i64()),
            Some(i64::from(ERR_PARSE))
        );
        assert_eq!(
            frames.get(1).and_then(|f| f["error"]["code"].as_i64()),
            Some(i64::from(ERR_UNAUTHORIZED))
        );
        assert_eq!(frames.get(2).and_then(|f| f["id"].as_i64()), Some(2));
        assert!(frames.get(2).is_some_and(|f| f["result"].is_object()));
        assert_eq!(frames.get(3).and_then(|f| f["id"].as_i64()), Some(3));
        assert!(frames.get(3).is_some_and(|f| f["result"].is_object()));
        Ok(())
    }
}

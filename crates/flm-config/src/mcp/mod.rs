#![forbid(unsafe_code)]
//! Model Context Protocol (`MCP`) client/server configuration schema (`mcp.json` / `[mcp]`)
//! and unified tool enablement / disablement controls (`[tools]`) for `FlmConfig`.
//!
//! Supports both canonical TOML configuration inside `agent.toml` and direct importing/exporting
//! of standard Claude/Cursor/IDE `mcp.json` (`{"mcpServers": { ... }}`) blocks.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// Canonical JSON key used by standard MCP configuration files (`mcp.json`).
pub const MCP_SERVERS_JSON_KEY: &str = "mcpServers";

/// Transport protocol for connecting to a third-party MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpTransportConfig {
    /// Local child process communicating over standard input/output (`stdio`).
    Stdio {
        /// Executable command (e.g. `"npx"`, `"uvx"`, `"python3"`).
        command: String,
        /// Command-line arguments passed to the process.
        #[serde(default)]
        args: Vec<String>,
        /// Optional environment variables passed to the spawned process.
        #[serde(default)]
        env: BTreeMap<String, String>,
    },
    /// Remote HTTP + Server-Sent Events (`SSE`) MCP server endpoint.
    Http {
        /// Full HTTP/HTTPS URL of the MCP server endpoint.
        url: String,
        /// Optional secret reference or bearer token header.
        #[serde(default)]
        auth_token: Option<String>,
    },
}

impl Default for McpTransportConfig {
    fn default() -> Self {
        Self::Stdio {
            command: String::new(),
            args: Vec::new(),
            env: BTreeMap::new(),
        }
    }
}

/// Configuration for a single Model Context Protocol (`MCP`) server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerConfig {
    /// Unique identifier for the server (e.g. `"github"`, `"filesystem"`, `"sqlite"`).
    pub id: String,
    /// Whether this MCP server is actively enabled. When `false`, its tools are excluded from the agent registry.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Transport configuration (`stdio` command/args/env or `http` url).
    #[serde(default)]
    pub transport: McpTransportConfig,
    /// Per-tool enable/disable map for tools discovered from this server (`tool_name -> enabled`).
    #[serde(default)]
    pub tool_overrides: BTreeMap<String, bool>,
    /// Optional human-readable description or notes.
    #[serde(default)]
    pub description: Option<String>,
}

/// Network and IPC exposure scope for ferrisLM's built-in MCP server (`/mcp` and `flm mcp serve`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpServerExposureScope {
    /// Do not expose built-in agent tools over MCP (`tools/list` returns empty, `tools/call` rejected).
    Disabled,
    /// Expose only over local IPC (`flm mcp serve` stdio and `0600` owner-only Unix domain socket `/tmp/flm.sock`).
    /// Rejects TCP `/mcp` requests even on `127.0.0.1`.
    UnixSocketOnly,
    /// Expose over local IPC (stdio + Unix domain socket) and loopback TCP (`127.0.0.1` / `::1`).
    /// Rejects `/mcp` requests arriving from non-loopback LAN/Mesh interfaces even if `flm serve` is bound to `0.0.0.0`.
    #[default]
    LoopbackOnly,
    /// Expose over all active listeners: local IPC, loopback TCP, and LAN / Peer Mesh (`0.0.0.0:<port>/mcp`).
    General,
}

impl McpServerExposureScope {
    /// Returns the canonical `snake_case` wire string for this exposure scope.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::UnixSocketOnly => "unix_socket_only",
            Self::LoopbackOnly => "loopback_only",
            Self::General => "general",
        }
    }

    /// Parses a wire string or CLI alias into an [`McpServerExposureScope`].
    #[must_use]
    pub fn parse_scope(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "disabled" | "off" | "none" | "false" => Some(Self::Disabled),
            "unix_socket_only" | "unix_socket" | "unix" | "ipc" => Some(Self::UnixSocketOnly),
            "loopback_only" | "loopback" | "localhost" | "local" | "127.0.0.1" => {
                Some(Self::LoopbackOnly)
            }
            "general" | "lan" | "mesh" | "all" | "0.0.0.0" => Some(Self::General),
            _ => None,
        }
    }

    /// Returns `true` if `stdio` and local Unix domain socket MCP connections are permitted.
    #[must_use]
    pub const fn allows_stdio_or_unix_socket(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Returns `true` if loopback TCP (`127.0.0.1` / `::1`) `/mcp` requests are permitted.
    #[must_use]
    pub const fn allows_loopback_tcp(self) -> bool {
        matches!(self, Self::LoopbackOnly | Self::General)
    }

    /// Returns `true` if non-loopback LAN/Mesh TCP (`0.0.0.0`) `/mcp` requests are permitted.
    #[must_use]
    pub const fn allows_lan_tcp(self) -> bool {
        matches!(self, Self::General)
    }
}

/// Top-level `[mcp]` configuration section in `agent.toml` and `mcp.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpConfig {
    /// Master switch to enable or disable all MCP client connections globally.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Whether ferrisLM's own enabled built-in tools (`ToolRegistry`) are exposed over the MCP server (`POST /mcp` and `flm mcp serve`).
    #[serde(default = "default_true")]
    pub expose_builtin_tools_as_server: bool,
    /// Exposure scope for ferrisLM's built-in MCP server (`disabled`, `unix_socket_only`, `loopback_only`, `general`).
    #[serde(default)]
    pub server_exposure_scope: McpServerExposureScope,
    /// Optional dedicated authentication token required by the built-in MCP server (`Authorization: Bearer <token>` or `X-Mcp-Token: <token>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_auth_token: Option<String>,
    /// Map of configured MCP servers keyed by their server ID.
    #[serde(default)]
    pub servers: BTreeMap<String, McpServerConfig>,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            expose_builtin_tools_as_server: true,
            server_exposure_scope: McpServerExposureScope::LoopbackOnly,
            server_auth_token: None,
            servers: BTreeMap::new(),
        }
    }
}

/// Standard external `mcp.json` entry format (`{"command": "...", "args": [...], "env": {...}, "disabled": false}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandardMcpJsonEntry {
    /// Command executable for stdio transport.
    #[serde(default)]
    pub command: Option<String>,
    /// Command arguments.
    #[serde(default)]
    pub args: Vec<String>,
    /// Environment variables map.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Optional HTTP SSE URL if remote.
    #[serde(default)]
    pub url: Option<String>,
    /// Whether the server is disabled (`disabled: true` in some IDE formats).
    #[serde(default)]
    pub disabled: Option<bool>,
    /// Explicit enabled flag (`enabled: true`).
    #[serde(default)]
    pub enabled: Option<bool>,
    /// Optional Bearer / auth token for HTTP MCP servers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token: Option<String>,
    /// Optional per-tool enable/disable overrides (`tool_name -> enabled`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tool_overrides: BTreeMap<String, bool>,
}

/// Standard external `mcp.json` document format (`{"mcpServers": { "<id>": { ... } }}`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandardMcpJsonDocument {
    /// Map of server identifier to server entry.
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: BTreeMap<String, StandardMcpJsonEntry>,
}

/// Strongly-typed envelope for `mcp.json` files supporting both `{"mcpServers": { ... }}` and direct `{ "<id>": { ... } }` maps.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
enum RawMcpJsonEnvelope {
    /// Standard wrapped format (`{"mcpServers": { ... }}`).
    Wrapped {
        /// Map of server identifier to server entry.
        #[serde(rename = "mcpServers")]
        mcp_servers: BTreeMap<String, StandardMcpJsonEntry>,
    },
    /// Direct top-level map of server IDs to server configurations.
    Direct(BTreeMap<String, StandardMcpJsonEntry>),
}

impl McpConfig {
    /// Parses a standard `mcp.json` string (either wrapped in `{"mcpServers": { ... }}` or a direct server map)
    /// and merges/replaces the servers in this `McpConfig`.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if the JSON is malformed or neither a server map nor a `mcpServers` object.
    pub fn import_mcp_json(&mut self, json_str: &str) -> Result<usize, ConfigError> {
        let trimmed = json_str.trim();
        if trimmed.is_empty() {
            return Err(ConfigError::InvalidValue {
                key: format!("mcp.{MCP_SERVERS_JSON_KEY}"),
                value: String::new(),
                expected: "non-empty JSON object containing 'mcpServers' or server entries"
                    .to_owned(),
            });
        }

        let envelope: RawMcpJsonEnvelope =
            serde_json::from_str(trimmed).map_err(|err| ConfigError::InvalidValue {
                key: format!("mcp.{MCP_SERVERS_JSON_KEY}"),
                value: trimmed.chars().take(80).collect(),
                expected: format!("valid MCP JSON object ({err})"),
            })?;

        let servers_map = match envelope {
            RawMcpJsonEnvelope::Wrapped { mcp_servers }
            | RawMcpJsonEnvelope::Direct(mcp_servers) => mcp_servers,
        };

        let mut imported_count = 0usize;
        for (server_id, entry) in servers_map {
            let enabled = match (entry.enabled, entry.disabled) {
                (Some(en), _) => en,
                (None, Some(dis)) => !dis,
                (None, None) => true,
            };

            let transport = if let Some(url) = entry.url.filter(|u| !u.trim().is_empty()) {
                McpTransportConfig::Http {
                    url,
                    auth_token: entry.auth_token.filter(|t| !t.trim().is_empty()),
                }
            } else {
                let Some(cmd) = entry.command.filter(|c| !c.trim().is_empty()) else {
                    return Err(ConfigError::InvalidValue {
                        key: format!("mcp.servers.{server_id}.command"),
                        value: String::new(),
                        expected: "non-empty 'command' string or 'url' string".to_owned(),
                    });
                };
                McpTransportConfig::Stdio {
                    command: cmd,
                    args: entry.args,
                    env: entry.env,
                }
            };

            let mut existing_overrides = self
                .servers
                .get(&server_id)
                .map_or_else(BTreeMap::new, |s| s.tool_overrides.clone());
            for (tool_k, tool_v) in entry.tool_overrides {
                existing_overrides.insert(tool_k, tool_v);
            }

            self.servers.insert(
                server_id.clone(),
                McpServerConfig {
                    id: server_id,
                    enabled,
                    transport,
                    tool_overrides: existing_overrides,
                    description: None,
                },
            );
            imported_count += 1;
        }

        Ok(imported_count)
    }

    /// Exports the current MCP server configurations to canonical `mcp.json` format (`{"mcpServers": { ... }}`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if serialization fails.
    pub fn export_mcp_json(&self) -> Result<String, ConfigError> {
        let mut mcp_servers = BTreeMap::new();
        for (id, server) in &self.servers {
            match &server.transport {
                McpTransportConfig::Stdio { command, args, env } => {
                    mcp_servers.insert(
                        id.clone(),
                        StandardMcpJsonEntry {
                            command: Some(command.clone()),
                            args: args.clone(),
                            env: env.clone(),
                            url: None,
                            disabled: Some(!server.enabled),
                            enabled: Some(server.enabled),
                            auth_token: None,
                            tool_overrides: server.tool_overrides.clone(),
                        },
                    );
                }
                McpTransportConfig::Http { url, auth_token } => {
                    mcp_servers.insert(
                        id.clone(),
                        StandardMcpJsonEntry {
                            command: None,
                            args: Vec::new(),
                            env: BTreeMap::new(),
                            url: Some(url.clone()),
                            disabled: Some(!server.enabled),
                            enabled: Some(server.enabled),
                            auth_token: auth_token.clone(),
                            tool_overrides: server.tool_overrides.clone(),
                        },
                    );
                }
            }
        }

        let doc = StandardMcpJsonDocument { mcp_servers };
        serde_json::to_string_pretty(&doc).map_err(|err| ConfigError::InvalidValue {
            key: "mcp.json".to_owned(),
            value: String::new(),
            expected: format!("serializable MCP JSON ({err})"),
        })
    }

    /// Returns `true` if a specific MCP server and optional tool on that server are enabled.
    #[must_use]
    pub fn is_server_tool_enabled(&self, server_id: &str, tool_name: Option<&str>) -> bool {
        if !self.enabled {
            return false;
        }
        let Some(server) = self.servers.get(server_id) else {
            return false;
        };
        if !server.enabled {
            return false;
        }
        if let Some(t_name) = tool_name
            && let Some(&override_val) = server.tool_overrides.get(t_name)
        {
            return override_val;
        }
        true
    }

    /// Validates every server declared under `[mcp.servers]` (`L84.A.2`).
    ///
    /// # Errors
    /// Returns the first [`ConfigError::InvalidValue`] reported by
    /// [`McpServerConfig::validate`]; its `key` names the offending server
    /// (`mcp.servers.<id>...`).
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (key, server) in &self.servers {
            server.validate(key)?;
        }
        Ok(())
    }

    /// Validates and inserts or replaces a single [`McpServerConfig`] entry in `self.servers`.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `server.id` or its transport fails validation.
    pub fn upsert_server(&mut self, server: McpServerConfig) -> Result<(), ConfigError> {
        let key = server.id.clone();
        server.validate(&key)?;
        let _prev = self.servers.insert(key, server);
        Ok(())
    }

    /// Removes a configured MCP server by `server_id`, returning `true` if it was present.
    pub fn remove_server(&mut self, server_id: &str) -> bool {
        self.servers.remove(server_id).is_some()
    }

    /// Returns the effective [`McpServerExposureScope`] taking `expose_builtin_tools_as_server` into account.
    #[must_use]
    pub const fn effective_exposure_scope(&self) -> McpServerExposureScope {
        if self.expose_builtin_tools_as_server {
            self.server_exposure_scope
        } else {
            McpServerExposureScope::Disabled
        }
    }

    /// Verifies an incoming MCP client token (`Authorization: Bearer <token>` or `X-Mcp-Token: <token>`)
    /// against `self.server_auth_token` in constant time.
    ///
    /// When `self.server_auth_token` is `None` or blank, returns `true`.
    #[must_use]
    pub fn verify_server_auth_token(&self, presented: Option<&str>) -> bool {
        let Some(expected) = self
            .server_auth_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return true;
        };
        let Some(raw_presented) = presented.map(str::trim).filter(|s| !s.is_empty()) else {
            return false;
        };
        let actual = raw_presented
            .strip_prefix("Bearer ")
            .or_else(|| raw_presented.strip_prefix("bearer "))
            .map_or(raw_presented, str::trim);
        if expected.len() != actual.len() {
            return false;
        }
        expected
            .bytes()
            .zip(actual.bytes())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0
    }
}

/// Dotted key prefix of the server map, used in error keys (`mcp.servers.<id>.<field>`).
const MCP_SERVERS_KEY_PREFIX: &str = "mcp.servers";
/// Error-key suffix of the `id` field.
const SERVER_FIELD_ID: &str = "id";
/// Error-key suffix of the stdio command.
const SERVER_FIELD_TRANSPORT_COMMAND: &str = "transport.command";
/// Error-key suffix of the http URL.
const SERVER_FIELD_TRANSPORT_URL: &str = "transport.url";
/// Error-key suffix of the per-tool override map.
const SERVER_FIELD_TOOL_OVERRIDES: &str = "tool_overrides";

/// Separator of canonical bridged tool names (`mcp__<server>__<tool>`); a server id containing
/// it could not be split back into server and tool.
const SERVER_ID_FORBIDDEN_SEPARATOR: &str = "__";
/// Human-readable grammar of a server id, reported as the `expected` value.
const EXPECTED_SERVER_ID: &str = "a non-empty server id without whitespace or `__`";
/// Reported when the `id` field disagrees with the `[mcp.servers.<key>]` table key.
const EXPECTED_ID_MATCHES_KEY: &str = "an `id` equal to the server's `[mcp.servers.<key>]` key";
/// Reported for an empty stdio command.
const EXPECTED_STDIO_COMMAND: &str = "a non-empty executable command for the stdio transport";
/// Reported for an empty `tool_overrides` key.
const EXPECTED_TOOL_OVERRIDE_KEY: &str = "a non-empty tool name as `tool_overrides` key";

/// URL schemes accepted by [`McpTransportConfig::Http`], including the `://` delimiter.
const HTTP_URL_SCHEMES: [&str; 2] = ["http://", "https://"];
/// Characters that end the authority component of a URL.
const URL_AUTHORITY_TERMINATORS: [char; 3] = ['/', '?', '#'];
/// Separator between user information and the host inside the authority.
const URL_USERINFO_SEPARATOR: char = '@';
/// Separator between host and port.
const URL_PORT_SEPARATOR: char = ':';
/// Delimiters of an IPv6 host literal (`[::1]`).
const URL_IPV6_OPEN: char = '[';
const URL_IPV6_CLOSE: char = ']';

/// Why a string is not an acceptable `http` transport URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpUrlProblem {
    /// The URL contains whitespace.
    Whitespace,
    /// The URL does not start with `http://` or `https://`.
    Scheme,
    /// The authority has no host (`http://`, `https:///sse`, unterminated `[`).
    EmptyHost,
    /// The port after the host is not a `u16`.
    Port,
}

impl HttpUrlProblem {
    /// The `expected` text reported for this problem.
    const fn expected(self) -> &'static str {
        match self {
            Self::Whitespace => "an http(s) URL without whitespace",
            Self::Scheme => "a URL starting with `http://` or `https://`",
            Self::EmptyHost => "an http(s) URL with a non-empty host",
            Self::Port => "an http(s) URL whose port is a number in 0..=65535",
        }
    }
}

/// Strict manual check for an `http://` / `https://` URL with a host and an optional numeric
/// port (the `url` crate is not a workspace dependency).
fn http_url_problem(url: &str) -> Option<HttpUrlProblem> {
    if url.chars().any(char::is_whitespace) {
        return Some(HttpUrlProblem::Whitespace);
    }
    let Some(after_scheme) = HTTP_URL_SCHEMES
        .iter()
        .find_map(|scheme| url.strip_prefix(scheme))
    else {
        return Some(HttpUrlProblem::Scheme);
    };
    authority_problem(after_scheme)
}

/// Checks the authority component that follows the scheme (`user@host:port/...`).
fn authority_problem(after_scheme: &str) -> Option<HttpUrlProblem> {
    let authority = after_scheme
        .split_once(URL_AUTHORITY_TERMINATORS)
        .map_or(after_scheme, |(authority, _)| authority);
    let host_port = authority
        .rsplit_once(URL_USERINFO_SEPARATOR)
        .map_or(authority, |(_, host_port)| host_port);
    let (host, port) = split_host_port(host_port);
    if host.is_empty() {
        return Some(HttpUrlProblem::EmptyHost);
    }
    match port {
        Some(port) if port.parse::<u16>().is_err() => Some(HttpUrlProblem::Port),
        Some(_) | None => None,
    }
}

/// Splits `host:port` into host and optional port, honouring IPv6 literals (`[::1]:8080`).
/// A malformed IPv6 literal yields an empty host.
fn split_host_port(host_port: &str) -> (&str, Option<&str>) {
    let Some(after_open) = host_port.strip_prefix(URL_IPV6_OPEN) else {
        return match host_port.rsplit_once(URL_PORT_SEPARATOR) {
            Some((host, port)) => (host, Some(port)),
            None => (host_port, None),
        };
    };
    match after_open.split_once(URL_IPV6_CLOSE) {
        Some((host, "")) => (host, None),
        Some((host, tail)) => match tail.strip_prefix(URL_PORT_SEPARATOR) {
            Some(port) => (host, Some(port)),
            None => ("", None),
        },
        None => ("", None),
    }
}

/// Error key `mcp.servers.<server_id>`.
fn server_key(server_id: &str) -> String {
    format!("{MCP_SERVERS_KEY_PREFIX}.{server_id}")
}

/// Error key `mcp.servers.<server_id>.<field>`.
fn server_field_key(server_id: &str, field: &str) -> String {
    format!("{MCP_SERVERS_KEY_PREFIX}.{server_id}.{field}")
}

/// Checks the server id grammar: non-empty, no whitespace, no `__`.
fn validate_server_id(server_id: &str) -> Result<(), ConfigError> {
    let well_formed = !server_id.is_empty()
        && !server_id.chars().any(char::is_whitespace)
        && !server_id.contains(SERVER_ID_FORBIDDEN_SEPARATOR);
    if well_formed {
        Ok(())
    } else {
        Err(ConfigError::InvalidValue {
            key: server_key(server_id),
            value: server_id.to_owned(),
            expected: EXPECTED_SERVER_ID.to_owned(),
        })
    }
}

impl McpTransportConfig {
    /// Validates the transport of the server `server_id`.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] keyed `mcp.servers.<id>.transport.command` when a
    /// stdio command is empty or whitespace, or keyed `mcp.servers.<id>.transport.url` when an
    /// http URL is not a parseable `http://` / `https://` URL.
    pub fn validate(&self, server_id: &str) -> Result<(), ConfigError> {
        match self {
            Self::Stdio { command, .. } if command.trim().is_empty() => {
                Err(ConfigError::InvalidValue {
                    key: server_field_key(server_id, SERVER_FIELD_TRANSPORT_COMMAND),
                    value: command.clone(),
                    expected: EXPECTED_STDIO_COMMAND.to_owned(),
                })
            }
            Self::Stdio { .. } => Ok(()),
            Self::Http { url, .. } => match http_url_problem(url) {
                Some(problem) => Err(ConfigError::InvalidValue {
                    key: server_field_key(server_id, SERVER_FIELD_TRANSPORT_URL),
                    value: url.clone(),
                    expected: problem.expected().to_owned(),
                }),
                None => Ok(()),
            },
        }
    }
}

impl McpServerConfig {
    /// Validates this server as declared under `[mcp.servers.<key>]`.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] when `key` violates the id grammar (empty,
    /// whitespace, `__`), when `id` differs from `key` (bridged tool names are derived from the
    /// key), when the transport is invalid ([`McpTransportConfig::validate`]) or when a
    /// `tool_overrides` key is empty.
    pub fn validate(&self, key: &str) -> Result<(), ConfigError> {
        validate_server_id(key)?;
        if self.id != key {
            return Err(ConfigError::InvalidValue {
                key: server_field_key(key, SERVER_FIELD_ID),
                value: self.id.clone(),
                expected: EXPECTED_ID_MATCHES_KEY.to_owned(),
            });
        }
        self.transport.validate(key)?;
        if let Some(tool) = self
            .tool_overrides
            .keys()
            .find(|tool| tool.trim().is_empty())
        {
            return Err(ConfigError::InvalidValue {
                key: server_field_key(key, SERVER_FIELD_TOOL_OVERRIDES),
                value: tool.clone(),
                expected: EXPECTED_TOOL_OVERRIDE_KEY.to_owned(),
            });
        }
        Ok(())
    }
}

mod tools_config;
pub use tools_config::*;

const fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_import_and_export_standard_mcp_json() {
        let raw_json = r#"{
            "mcpServers": {
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/workspace"],
                    "env": { "NODE_ENV": "production" }
                },
                "remote_search": {
                    "url": "https://mcp.example.com/sse",
                    "disabled": true
                }
            }
        }"#;

        let mut mcp = McpConfig::default();
        let count = mcp.import_mcp_json(raw_json).expect("import mcp json");
        assert_eq!(count, 2);
        assert!(mcp.is_server_tool_enabled("filesystem", Some("read_file")));
        assert!(!mcp.is_server_tool_enabled("remote_search", None));

        let exported = mcp.export_mcp_json().expect("export mcp json");
        assert!(exported.contains("\"mcpServers\""));
        assert!(exported.contains("\"@modelcontextprotocol/server-filesystem\""));
    }

    #[test]
    fn test_mcp_server_exposure_scope_and_auth_token_verification() {
        assert_eq!(
            McpServerExposureScope::parse_scope("disabled"),
            Some(McpServerExposureScope::Disabled)
        );
        assert_eq!(
            McpServerExposureScope::parse_scope("unix_socket_only"),
            Some(McpServerExposureScope::UnixSocketOnly)
        );
        assert_eq!(
            McpServerExposureScope::parse_scope("loopback"),
            Some(McpServerExposureScope::LoopbackOnly)
        );
        assert_eq!(
            McpServerExposureScope::parse_scope("general"),
            Some(McpServerExposureScope::General)
        );

        let mut cfg = McpConfig::default();
        assert_eq!(
            cfg.effective_exposure_scope(),
            McpServerExposureScope::LoopbackOnly
        );
        assert!(cfg.effective_exposure_scope().allows_stdio_or_unix_socket());
        assert!(cfg.effective_exposure_scope().allows_loopback_tcp());
        assert!(!cfg.effective_exposure_scope().allows_lan_tcp());

        cfg.server_exposure_scope = McpServerExposureScope::UnixSocketOnly;
        assert!(cfg.effective_exposure_scope().allows_stdio_or_unix_socket());
        assert!(!cfg.effective_exposure_scope().allows_loopback_tcp());
        assert!(!cfg.effective_exposure_scope().allows_lan_tcp());

        cfg.expose_builtin_tools_as_server = false;
        assert_eq!(
            cfg.effective_exposure_scope(),
            McpServerExposureScope::Disabled
        );
        assert!(!cfg.effective_exposure_scope().allows_stdio_or_unix_socket());

        // When no server_auth_token is configured, any or no token is accepted
        assert!(cfg.verify_server_auth_token(None));
        assert!(cfg.verify_server_auth_token(Some("anything")));

        // When server_auth_token is configured, constant-time match is required
        cfg.server_auth_token = Some("flm_mcp_secret_99".to_owned());
        assert!(!cfg.verify_server_auth_token(None));
        assert!(!cfg.verify_server_auth_token(Some("")));
        assert!(!cfg.verify_server_auth_token(Some("wrong_token")));
        assert!(cfg.verify_server_auth_token(Some("flm_mcp_secret_99")));
        assert!(cfg.verify_server_auth_token(Some("Bearer flm_mcp_secret_99")));
    }

    #[test]
    fn test_mcp_json_roundtrips_auth_token_and_tool_overrides() {
        let raw_json = r#"{
            "mcpServers": {
                "sqlite": {
                    "url": "http://127.0.0.1:8080/mcp",
                    "auth_token": "tok_sqlite_123",
                    "tool_overrides": {
                        "drop_table": false,
                        "read_query": true
                    }
                }
            }
        }"#;
        let mut mcp = McpConfig::default();
        mcp.import_mcp_json(raw_json).expect("import mcp json");
        assert!(!mcp.is_server_tool_enabled("sqlite", Some("drop_table")));
        assert!(mcp.is_server_tool_enabled("sqlite", Some("read_query")));
        let exported = mcp.export_mcp_json().expect("export mcp json");
        assert!(exported.contains("tok_sqlite_123"));
        assert!(exported.contains("drop_table"));
    }
}

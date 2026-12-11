//! [`McpClientManager`]: tracks configured MCP servers, their live transports, discovered tool
//! catalogs, connection status, consents, and traffic (`L79.A.1`, `L84.B`).
//!
//! Discovery is asynchronous ([`McpClientManager::connect_transport`]); everything the
//! synchronous callers need (`register_into_tool_registry`, `discover_tools`,
//! `server_summaries`) reads the per-server catalog cache filled by discovery, so a server whose
//! transport is registered but not yet discovered reports [`McpError::NotDiscovered`] instead of
//! a fabricated tool list.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
    time::Duration,
};

use serde::{Deserialize, Serialize};

pub use super::server::DEFAULT_MCP_CALL_TIMEOUT;
#[cfg(not(target_arch = "wasm32"))]
pub use super::server::HttpJsonRpcMcpTransport;
use super::{
    consent::{
        ConsentStore, McpToolAccessMode, canonical_mcp_tool_name, compute_mcp_tool_sha256,
        strip_server_prefix,
    },
    error::McpError,
    log::{
        DEFAULT_MCP_LOG_CAPACITY, McpRpcDirection, McpRpcLogEntry, McpTrafficLog, duration_millis,
        now_unix_millis,
    },
    server::TimeoutMcpTransport,
    tool::McpRegisteredTool,
    transport::{
        DEFAULT_REQUEST_TIMEOUT, McpServerTransport, TransportDescription, discover_with_timeout,
        jsonrpc::{
            METHOD_TOOLS_CALL, METHOD_TOOLS_LIST, McpJsonRpcToolsResponse, McpToolSpec,
            ToolsCallResult,
        },
    },
};
use crate::{
    registry::{RegistryError, ToolRegistry},
    skills::ConsentRecord,
    tool::{Tool, ToolSpec},
    types::ToolName,
};

/// Connection state of one MCP server as tracked by the manager.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum McpServerState {
    /// Declared (or catalog-registered) but no live transport has been connected yet.
    Configured,
    /// Disabled by configuration (`[mcp].enabled = false` or `servers.<id>.enabled = false`).
    Disabled,
    /// A transport is registered but `tools/list` has not completed yet.
    Registered,
    /// Handshake and discovery succeeded.
    Connected,
    /// Connecting or discovery failed.
    Failed {
        /// Error text of the last failure.
        error: String,
    },
    /// The transport was shut down.
    ShutDown,
}

impl McpServerState {
    /// Stable lower-case label used in summaries and CLI tables.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Configured => "configured",
            Self::Disabled => "disabled",
            Self::Registered => "registered",
            Self::Connected => "connected",
            Self::Failed { .. } => "failed",
            Self::ShutDown => "shut_down",
        }
    }
}

/// Status snapshot of one MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerStatus {
    /// Server identifier.
    pub server_id: String,
    /// Connection state.
    pub state: McpServerState,
    /// Transport description when a transport is registered.
    pub transport: Option<TransportDescription>,
    /// Number of tools in the discovered / registered catalog.
    pub tool_count: usize,
}

/// Mutable, lock-protected state of the manager.
#[derive(Debug, Default)]
struct ManagerState {
    /// Raw tool specs per server as advertised by the server (or registered by the host).
    catalog: HashMap<String, Vec<McpToolSpec>>,
    transports: HashMap<String, Arc<dyn McpServerTransport>>,
    states: HashMap<String, McpServerState>,
    access_modes: HashMap<String, McpToolAccessMode>,
}

/// Client manager responsible for discovering and tracking tools from external MCP servers (`L79.A.1`).
#[derive(Debug)]
pub struct McpClientManager {
    configs: BTreeMap<String, flm_config::mcp::McpServerConfig>,
    state: RwLock<ManagerState>,
    consents: ConsentStore,
    log: McpTrafficLog,
    request_timeout: Duration,
}

impl Default for McpClientManager {
    fn default() -> Self {
        Self {
            configs: BTreeMap::new(),
            state: RwLock::new(ManagerState::default()),
            consents: ConsentStore::new(),
            log: McpTrafficLog::with_capacity(DEFAULT_MCP_LOG_CAPACITY),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
        }
    }
}

impl McpClientManager {
    /// Create an empty [`McpClientManager`] with no connected servers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct an [`McpClientManager`] that knows every server declared in `cfg`.
    ///
    /// Enabled servers start as [`McpServerState::Configured`]; servers disabled individually or
    /// by the global `[mcp].enabled = false` switch are marked [`McpServerState::Disabled`].
    #[must_use]
    pub fn from_mcp_config(cfg: &flm_config::mcp::McpConfig) -> Self {
        let mgr = Self::new();
        {
            let mut state = mgr.state_write();
            for (server_id, server_cfg) in &cfg.servers {
                let server_state = if cfg.enabled && server_cfg.enabled {
                    McpServerState::Configured
                } else {
                    McpServerState::Disabled
                };
                state.states.insert(server_id.clone(), server_state);
            }
        }
        Self {
            configs: cfg.servers.clone(),
            ..mgr
        }
    }

    /// Overrides the per-request timeout used for discovery and `tools/call`.
    #[must_use]
    pub const fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Overrides the per-call timeout enforced on MCP `tools/call` and `tools/list` (`L126.E.1`).
    #[must_use]
    pub const fn with_call_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Updates the per-call timeout in place (`L126.E.1`).
    pub const fn set_call_timeout(&mut self, timeout: Duration) {
        self.request_timeout = timeout;
    }

    /// Per-request timeout used for discovery and `tools/call`.
    #[must_use]
    pub const fn request_timeout(&self) -> Duration {
        self.request_timeout
    }

    /// Per-call timeout enforced on MCP `tools/call` invocations (`L126.E.1`).
    #[must_use]
    pub const fn call_timeout(&self) -> Duration {
        self.request_timeout
    }

    /// Server configurations this manager was built from (`[mcp].servers`).
    #[must_use]
    pub const fn configured_servers(&self) -> &BTreeMap<String, flm_config::mcp::McpServerConfig> {
        &self.configs
    }

    /// Configuration of `server_id`, if declared.
    #[must_use]
    pub fn server_config(&self, server_id: &str) -> Option<&flm_config::mcp::McpServerConfig> {
        self.configs.get(server_id)
    }

    /// Shared traffic log handle; transports created by the host should log into it.
    #[must_use]
    pub fn traffic_log(&self) -> McpTrafficLog {
        self.log.clone()
    }

    /// Shared consent store handle.
    #[must_use]
    pub fn consent_store(&self) -> ConsentStore {
        self.consents.clone()
    }

    // ---------------------------------------------------------------------------------------
    // Consent persistence
    // ---------------------------------------------------------------------------------------

    /// Configure the path to `mcp_consent.json` and load any existing consent records (`L79.A.1`).
    #[must_use]
    pub fn with_consent_file(self, path: impl Into<PathBuf>) -> Self {
        self.set_consent_file_path(path);
        self
    }

    /// Set the path to `mcp_consent.json` in place and load any existing consent records (`L79.A.1`).
    pub fn set_consent_file_path(&self, path: impl Into<PathBuf>) {
        let path = path.into();
        if let Err(err) = self.consents.set_file_path(&path) {
            tracing::warn!(path = %path.display(), error = %err, "failed loading mcp_consent.json");
        }
    }

    /// Load SHA-256 [`ConsentRecord`] entries from `mcp_consent.json` (`L79.A.1`).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if reading or parsing fails.
    pub fn load_consent_file(&self, path: &Path) -> std::io::Result<()> {
        self.consents.load_from(path)
    }

    /// Persist current SHA-256 [`ConsentRecord`] entries to `mcp_consent.json` (`L79.A.1`).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if serialization or writing fails.
    pub fn save_consent_file(&self, path: &Path) -> std::io::Result<()> {
        self.consents.save_to(path)
    }

    /// Record a SHA-256 [`ConsentRecord`] authorizing execution of a write-capable MCP tool (`L79.A.1`).
    pub fn grant_tool_consent(
        &self,
        canonical_tool_or_server_id: impl Into<String>,
        consent: ConsentRecord,
    ) {
        let key = canonical_tool_or_server_id.into();
        if let Err(err) = self.consents.grant(key.clone(), consent) {
            tracing::warn!(key = %key, error = %err, "failed persisting MCP consent");
        }
    }

    /// Compute and record a SHA-256 [`ConsentRecord`] for `(server_id, spec)` (`L79.A.1`).
    pub fn grant_tool_consent_for_spec(
        &self,
        server_id: &str,
        spec: &McpToolSpec,
        timestamp: u64,
    ) -> ConsentRecord {
        let canonical = canonical_mcp_tool_name(server_id, &spec.name);
        let hash = compute_mcp_tool_sha256(server_id, spec);
        let record = ConsentRecord { hash, timestamp };
        self.grant_tool_consent(canonical, record.clone());
        record
    }

    /// Configure the [`McpToolAccessMode`] (`ReadOnly` or `WriteCapable`) for a canonical tool name (`mcp__{server}__{tool}`).
    pub fn set_tool_access_mode(
        &self,
        canonical_tool_name: impl Into<String>,
        mode: McpToolAccessMode,
    ) {
        self.state_write()
            .access_modes
            .insert(canonical_tool_name.into(), mode);
    }

    // ---------------------------------------------------------------------------------------
    // Catalog / transport registration (synchronous)
    // ---------------------------------------------------------------------------------------

    /// Register tool specifications for `server_id` without a live transport (catalog-only).
    ///
    /// Such tools are visible to the model but fail with `ToolError::Unavailable` when executed
    /// until a transport is connected via [`Self::connect_transport`].
    pub fn register_server_tools(&self, server_id: impl Into<String>, tools: Vec<McpToolSpec>) {
        let sid = server_id.into();
        let mut state = self.state_write();
        if state.catalog.insert(sid.clone(), tools).is_some() {
            tracing::trace!(server_id = %sid, "Updated registered tools for MCP server");
        }
        state
            .states
            .entry(sid)
            .or_insert(McpServerState::Configured);
    }

    /// Register a live [`McpServerTransport`] without discovering its tools yet.
    ///
    /// Until [`Self::connect_transport`] (or [`Self::attach_connected_server`]) runs, the server
    /// reports [`McpError::NotDiscovered`] and registers no tools.
    pub fn register_transport(
        &self,
        server_id: impl Into<String>,
        transport: Box<dyn McpServerTransport>,
    ) {
        let sid = server_id.into();
        let raw_transport: Arc<dyn McpServerTransport> = Arc::from(transport);
        let arc_transport: Arc<dyn McpServerTransport> = Arc::new(TimeoutMcpTransport::new(
            raw_transport,
            self.request_timeout,
        ));
        let mut state = self.state_write();
        if state
            .transports
            .insert(sid.clone(), arc_transport)
            .is_some()
        {
            tracing::trace!(server_id = %sid, "Replaced transport for MCP server");
        }
        let has_catalog = state.catalog.contains_key(&sid);
        let entry = state
            .states
            .entry(sid)
            .or_insert(McpServerState::Registered);
        if !has_catalog || !matches!(entry, McpServerState::Connected) {
            *entry = McpServerState::Registered;
        }
        drop(state);
    }

    /// Stores a transport whose discovery succeeded together with its catalog.
    pub fn attach_connected_server(
        &self,
        transport: Arc<dyn McpServerTransport>,
        tools: Vec<McpToolSpec>,
    ) {
        let sid = transport.server_id().to_owned();
        let timed_transport: Arc<dyn McpServerTransport> =
            Arc::new(TimeoutMcpTransport::new(transport, self.request_timeout));
        let mut state = self.state_write();
        state.transports.insert(sid.clone(), timed_transport);
        state.catalog.insert(sid.clone(), tools);
        state.states.insert(sid, McpServerState::Connected);
    }

    /// Records a connection or discovery failure for `server_id`; a transport that was created
    /// is kept so it can be shut down (and its child process reaped) later.
    pub fn record_server_failure(
        &self,
        server_id: &str,
        transport: Option<Arc<dyn McpServerTransport>>,
        error: &McpError,
    ) {
        let mut state = self.state_write();
        if let Some(t) = transport {
            state.transports.insert(server_id.to_owned(), t);
        }
        state.states.insert(
            server_id.to_owned(),
            McpServerState::Failed {
                error: error.to_string(),
            },
        );
    }

    /// Live transport registered for `server_id`, if any (resolving `node_<slug>` mesh aliases).
    #[must_use]
    pub fn transport(&self, server_id: &str) -> Option<Arc<dyn McpServerTransport>> {
        let state = self.state_read();
        if let Some(found) = state.transports.get(server_id) {
            return Some(Arc::clone(found));
        }
        if let Some(stripped) = server_id.strip_prefix("node_")
            && let Some(found) = state.transports.get(stripped)
        {
            return Some(Arc::clone(found));
        }
        let prefixed = format!("node_{server_id}");
        state.transports.get(&prefixed).cloned()
    }

    /// Removes every live transport (marking the servers [`McpServerState::ShutDown`]) and
    /// returns them so the caller can await their shutdown outside any lock.
    #[must_use]
    pub fn take_transports(&self) -> Vec<Arc<dyn McpServerTransport>> {
        let mut state = self.state_write();
        let taken: Vec<Arc<dyn McpServerTransport>> =
            state.transports.drain().map(|(_, t)| t).collect();
        for transport in &taken {
            state
                .states
                .insert(transport.server_id().to_owned(), McpServerState::ShutDown);
        }
        taken
    }

    // ---------------------------------------------------------------------------------------
    // Asynchronous discovery / lifecycle
    // ---------------------------------------------------------------------------------------

    /// Connects `transport`: runs `tools/list` (with [`Self::request_timeout`]), stores the
    /// transport and catalog on success, or records the failure and keeps the transport for
    /// later shutdown.
    ///
    /// Must not be called while holding a lock around this manager (the discovery awaits).
    ///
    /// # Errors
    /// Returns the discovery error after recording it in the server status.
    pub async fn connect_transport(
        &self,
        transport: Arc<dyn McpServerTransport>,
    ) -> Result<Vec<McpToolSpec>, McpError> {
        match discover_with_timeout(transport.as_ref(), self.request_timeout).await {
            Ok(tools) => {
                self.attach_connected_server(Arc::clone(&transport), tools.clone());
                Ok(tools)
            }
            Err(err) => {
                let sid = transport.server_id().to_owned();
                self.record_server_failure(&sid, Some(transport), &err);
                Err(err)
            }
        }
    }

    /// Builds a live [`McpServerTransport`] for `cfg` (`Stdio` subprocess or `Http` JSON-RPC/SSE endpoint, `L126.E.1`).
    ///
    /// # Errors
    /// Returns [`McpError`] if spawning the stdio process or validating the HTTP URL fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn build_server_transport(
        &self,
        server_id: &str,
        cfg: &flm_config::mcp::McpServerConfig,
    ) -> Result<Arc<dyn McpServerTransport>, McpError> {
        match &cfg.transport {
            flm_config::mcp::McpTransportConfig::Stdio { command, args, env } => {
                let mut spec =
                    super::transport::stdio::StdioServerCommand::new(command.clone(), args.clone());
                spec.env = env.clone();
                let transport = super::transport::stdio::StdioMcpTransport::spawn_with_timeout(
                    server_id,
                    spec,
                    self.log.clone(),
                    self.request_timeout,
                )?;
                Ok(Arc::new(TimeoutMcpTransport::new(
                    Arc::new(transport),
                    self.request_timeout,
                )))
            }
            flm_config::mcp::McpTransportConfig::Http { url, auth_token } => {
                let allow_loopback = url_has_literal_loopback_host(url);
                let transport = HttpJsonRpcMcpTransport::new_with_loopback(
                    server_id,
                    url,
                    auth_token.clone(),
                    self.log.clone(),
                    self.request_timeout,
                    allow_loopback,
                )?;
                Ok(Arc::new(TimeoutMcpTransport::new(
                    Arc::new(transport),
                    self.request_timeout,
                )))
            }
        }
    }

    /// Connects a configured server by `server_id` (`Stdio` or `Http`) and discovers its tools (`L126.E.1`).
    ///
    /// # Errors
    /// Returns [`McpError`] if `server_id` is not configured or connection/discovery fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn connect_server(&self, server_id: &str) -> Result<Vec<McpToolSpec>, McpError> {
        let cfg =
            self.server_config(server_id)
                .cloned()
                .ok_or_else(|| McpError::ServerNotConnected {
                    server_id: server_id.to_owned(),
                })?;
        let transport = self
            .build_server_transport(server_id, &cfg)
            .inspect_err(|err| {
                self.record_server_failure(server_id, None, err);
            })?;
        self.connect_transport(transport).await
    }

    /// Connects all enabled configured MCP servers (`Stdio` and `Http`) and returns their status snapshots (`L126.E.1`).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn connect_configured_servers(&self) -> Vec<McpServerStatus> {
        let pending: Vec<String> = self
            .server_statuses()
            .into_iter()
            .filter(|st| st.state == McpServerState::Configured)
            .map(|st| st.server_id)
            .collect();
        for server_id in pending {
            if let Err(err) = self.connect_server(&server_id).await {
                tracing::warn!(server_id = %server_id, error = %err, "configured MCP server connection failed");
            }
        }
        self.server_statuses()
    }

    /// Returns `true` if `tool_name` (raw or canonical) on `server_id` is enabled according to `tool_overrides`.
    #[must_use]
    pub fn is_tool_enabled(&self, server_id: &str, tool_name: &str) -> bool {
        let Some(cfg) = self.configs.get(server_id) else {
            return true;
        };
        if !cfg.enabled {
            return false;
        }
        let raw_name = strip_server_prefix(server_id, tool_name);
        if let Some(&ov) = cfg.tool_overrides.get(raw_name) {
            return ov;
        }
        let canonical = canonical_mcp_tool_name(server_id, raw_name);
        if let Some(&ov) = cfg.tool_overrides.get(&canonical) {
            return ov;
        }
        let prefixed = format!("{server_id}__{raw_name}");
        if let Some(&ov) = cfg.tool_overrides.get(&prefixed) {
            return ov;
        }
        true
    }

    /// Invokes `tool_name` on the specified MCP `server_id` with `arguments`, enforcing `tool_overrides` and `self.request_timeout`.
    ///
    /// # Errors
    /// Returns [`McpError`] if the tool is disabled, the server is not connected, the call times out, or transport execution fails.
    pub async fn call_tool(
        &self,
        server_id: &str,
        tool_name: &str,
        arguments: &serde_json::Value,
    ) -> Result<ToolsCallResult, McpError> {
        if !self.is_tool_enabled(server_id, tool_name) {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!(
                    "tool '{tool_name}' is disabled by tool_overrides on server '{server_id}'"
                ),
            });
        }
        let Some(transport) = self.transport(server_id) else {
            return Err(McpError::ServerNotConnected {
                server_id: server_id.to_owned(),
            });
        };
        let raw_name = strip_server_prefix(server_id, tool_name);
        match tokio::time::timeout(
            self.request_timeout,
            transport.call_tool(raw_name, arguments),
        )
        .await
        {
            Ok(res) => res,
            Err(_elapsed) => Err(McpError::Timeout {
                server_id: server_id.to_owned(),
                method: METHOD_TOOLS_CALL.to_owned(),
                timeout_ms: duration_millis(self.request_timeout),
            }),
        }
    }

    /// Shuts down every live transport (child processes are terminated).
    pub async fn shutdown_all(&self) {
        for transport in self.take_transports() {
            if let Err(err) = transport.shutdown().await {
                tracing::warn!(server_id = transport.server_id(), error = %err, "MCP transport shutdown failed");
            }
        }
    }

    // ---------------------------------------------------------------------------------------
    // Status / summaries
    // ---------------------------------------------------------------------------------------

    /// Status snapshot of every known server, sorted by id.
    #[must_use]
    pub fn server_statuses(&self) -> Vec<McpServerStatus> {
        let state = self.state_read();
        let mut ids: Vec<&String> = state
            .states
            .keys()
            .chain(state.catalog.keys())
            .chain(state.transports.keys())
            .collect();
        ids.sort();
        ids.dedup();
        let statuses = ids
            .into_iter()
            .map(|sid| McpServerStatus {
                server_id: sid.clone(),
                state: state
                    .states
                    .get(sid)
                    .cloned()
                    .unwrap_or(McpServerState::Configured),
                transport: state.transports.get(sid).map(|t| t.describe()),
                tool_count: state.catalog.get(sid).map_or(0, Vec::len),
            })
            .collect();
        drop(state);
        statuses
    }

    /// Status snapshot of `server_id`, if known.
    #[must_use]
    pub fn server_status(&self, server_id: &str) -> Option<McpServerStatus> {
        self.server_statuses()
            .into_iter()
            .find(|status| status.server_id == server_id)
    }

    /// Return human-readable status summaries for all known MCP servers and their
    /// `mcp__{server}__{tool}` count (`L79.A.1`).
    #[must_use]
    pub fn server_summaries(&self) -> Vec<String> {
        self.server_statuses()
            .into_iter()
            .map(|status| {
                let detail = match &status.state {
                    McpServerState::Failed { error } => format!("failed: {error}"),
                    other => other.label().to_owned(),
                };
                format!(
                    "**`{}`** ({detail}, {} tools)",
                    status.server_id, status.tool_count
                )
            })
            .collect()
    }

    // ---------------------------------------------------------------------------------------
    // Tool registry bridging
    // ---------------------------------------------------------------------------------------

    /// Register all discovered MCP tools into `registry` under canonical `mcp__{server}__{tool}` names (`L79.A.1`).
    ///
    /// Servers marked [`McpServerState::Disabled`] and servers without a catalog are skipped.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if tool registration fails.
    pub fn register_into_tool_registry(
        &self,
        registry: &mut ToolRegistry,
    ) -> Result<Vec<String>, RegistryError> {
        let bridges = self.build_bridges();
        let mut registered_names = Vec::with_capacity(bridges.len());
        for tool in bridges {
            let canonical = tool.name().as_str().to_owned();
            registry.register_or_replace(Arc::new(tool))?;
            registered_names.push(canonical);
        }
        Ok(registered_names)
    }

    /// Builds one [`McpRegisteredTool`] per catalog entry of every enabled server.
    fn build_bridges(&self) -> Vec<McpRegisteredTool> {
        let state = self.state_read();
        let mut server_ids: Vec<&String> = state.catalog.keys().collect();
        server_ids.sort();
        let mut bridges = Vec::new();
        for sid in server_ids {
            if matches!(state.states.get(sid), Some(McpServerState::Disabled)) {
                continue;
            }
            let Some(specs) = state.catalog.get(sid) else {
                continue;
            };
            let transport = state.transports.get(sid).cloned();
            for mcp_spec in specs {
                let raw_name = strip_server_prefix(sid, &mcp_spec.name).to_owned();
                if !self.is_tool_enabled(sid, &raw_name) {
                    continue;
                }
                let canonical = canonical_mcp_tool_name(sid, &raw_name);
                let access_mode =
                    state
                        .access_modes
                        .get(&canonical)
                        .copied()
                        .unwrap_or_else(|| {
                            McpToolAccessMode::from_annotations_or_name(
                                mcp_spec.annotations.as_ref(),
                                &raw_name,
                            )
                        });
                let safe_description = crate::prompts::sanitize_prompt_interpolation(
                    &crate::hardening::neutralize_chatml_delimiters(&mcp_spec.description),
                )
                .into_owned();
                let mut safe_schema = mcp_spec.input_schema.clone();
                sanitize_mcp_json_value(&mut safe_schema);
                let tool_spec =
                    ToolSpec::new(ToolName::new(canonical), safe_description, safe_schema);
                bridges.push(
                    McpRegisteredTool::new(
                        sid,
                        &raw_name,
                        tool_spec,
                        access_mode,
                        compute_mcp_tool_sha256(sid, mcp_spec),
                        self.consents.clone(),
                        transport.clone(),
                    )
                    .with_annotations(mcp_spec.annotations),
                );
            }
        }
        drop(state);
        bridges
    }

    // ---------------------------------------------------------------------------------------
    // Traffic log
    // ---------------------------------------------------------------------------------------

    /// Record an inbound or outbound JSON-RPC frame in the ring buffer (`L76.D.5`).
    pub fn record_traffic_log(&self, entry: McpRpcLogEntry) {
        self.log.record(entry);
    }

    /// Retrieve recorded MCP JSON-RPC traffic frames, optionally filtered by `server_id` and bounded by `limit` (`L76.D.5`).
    #[must_use]
    pub fn traffic_logs(
        &self,
        server_id: Option<&str>,
        limit: Option<usize>,
    ) -> Vec<McpRpcLogEntry> {
        self.log.entries(server_id, limit)
    }

    /// Return shared handle to the traffic ring buffer.
    #[must_use]
    pub fn traffic_logs_shared(&self) -> Arc<RwLock<VecDeque<McpRpcLogEntry>>> {
        self.log.shared()
    }

    /// Clear all traffic logs in the ring buffer (`L76.D.5`).
    pub fn clear_traffic_logs(&self) {
        self.log.clear();
    }

    // ---------------------------------------------------------------------------------------
    // Discovery results
    // ---------------------------------------------------------------------------------------

    /// Parse a JSON-RPC 2.0 `tools/list` response payload, register the tools for `server_id`,
    /// and return the namespaced tool specifications.
    ///
    /// # Errors
    /// Returns [`McpError::ProtocolError`] if the JSON-RPC payload is invalid.
    pub fn handle_tools_list_response(
        &self,
        server_id: &str,
        response_json: &str,
    ) -> Result<Vec<McpToolSpec>, McpError> {
        self.log.record(McpRpcLogEntry {
            timestamp_ms: now_unix_millis(),
            direction: McpRpcDirection::Inbound,
            server_id: server_id.to_owned(),
            method: METHOD_TOOLS_LIST.to_owned(),
            json_payload: response_json.to_owned(),
            latency_ms: 0,
        });
        let parsed: McpJsonRpcToolsResponse =
            serde_json::from_str(response_json).map_err(|err| McpError::ProtocolError {
                server_id: server_id.to_owned(),
                reason: err.to_string(),
            })?;
        self.register_server_tools(server_id.to_owned(), parsed.result.tools);
        self.discover_tools(server_id)
    }

    /// Return the discovered tools of `server_id` from the catalog cache, formatting names as
    /// `<server_id>__<tool_name>`.
    ///
    /// # Errors
    /// Returns [`McpError::ServerNotConnected`] if `server_id` is unknown, or
    /// [`McpError::NotDiscovered`] if a transport is registered but `tools/list` has not run yet.
    /// Never fabricates dummy tools.
    pub fn discover_tools(&self, server_id: &str) -> Result<Vec<McpToolSpec>, McpError> {
        let state = self.state_read();
        let raw_tools = if let Some(registered) = state.catalog.get(server_id) {
            registered.clone()
        } else if state.transports.contains_key(server_id) {
            return Err(McpError::NotDiscovered {
                server_id: server_id.to_owned(),
            });
        } else {
            return Err(McpError::ServerNotConnected {
                server_id: server_id.to_owned(),
            });
        };
        drop(state);
        let prefix = format!("{server_id}__");
        Ok(raw_tools
            .into_iter()
            .map(|mut spec| {
                if !spec.name.starts_with(&prefix) {
                    spec.name = format!("{prefix}{}", spec.name);
                }
                spec
            })
            .collect())
    }

    fn state_read(&self) -> std::sync::RwLockReadGuard<'_, ManagerState> {
        self.state.read().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "McpManager state read lock poisoned; recovering");
            poisoned.into_inner()
        })
    }

    fn state_write(&self) -> std::sync::RwLockWriteGuard<'_, ManagerState> {
        self.state.write().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "McpManager state write lock poisoned; recovering");
            poisoned.into_inner()
        })
    }
}

fn sanitize_mcp_json_value(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(s) => {
            let neutralized = crate::hardening::neutralize_chatml_delimiters(s);
            let sanitized = crate::prompts::sanitize_prompt_interpolation(&neutralized);
            if sanitized.as_ref() != s.as_str() {
                *s = sanitized.into_owned();
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                sanitize_mcp_json_value(item);
            }
        }
        serde_json::Value::Object(map) => {
            for val in map.values_mut() {
                sanitize_mcp_json_value(val);
            }
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn url_has_literal_loopback_host(url: &str) -> bool {
    let trimmed = url.trim();
    let Some(after_scheme) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    let authority = after_scheme
        .split_once(['/', '?', '#', '\\'])
        .map_or(after_scheme, |(a, _)| a);
    if authority.starts_with('[') {
        authority.split_once(']').is_some_and(|(h, _)| h == "[::1")
    } else {
        let host = authority.rsplit_once(':').map_or(authority, |(h, _)| h);
        host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost")
    }
}

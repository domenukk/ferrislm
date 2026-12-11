//! Outbound NAT-traversing Reverse MCP Tunnel (`docs/design/personal_assistant_and_channels.md` §4.1–§4.2, `L138.C.1`).

mod client;

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicI64, Ordering},
    },
    time::Duration,
};

pub use client::{ReverseMcpTunnelClient, ReverseMcpTunnelSession};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::{
    error::McpError,
    log::duration_millis,
    manager::McpClientManager,
    server::DEFAULT_MCP_CALL_TIMEOUT,
    transport::{
        McpServerTransport, McpTransportFuture, TransportDescription, TransportKind,
        jsonrpc::{
            JsonRpcId, JsonRpcRequest, JsonRpcResponse, METHOD_TOOLS_CALL, McpContent, McpToolSpec,
            ToolsCallParams, ToolsCallResult,
        },
    },
};
use crate::tool::ToolSpec;

/// Route path for peripheral node registration on the hub (`POST /v1/flm/mesh/register`).
pub const MESH_ROUTE_REGISTER: &str = "/v1/flm/mesh/register";
/// Route path for the outbound reverse SSE tunnel stream (`GET /v1/flm/mesh/tunnel`).
pub const MESH_ROUTE_TUNNEL: &str = "/v1/flm/mesh/tunnel";
/// Route path for posting JSON-RPC 2.0 tool execution responses back to the hub (`POST /v1/flm/mesh/respond`).
pub const MESH_ROUTE_RESPOND: &str = "/v1/flm/mesh/respond";
/// Canonical `McpConfig::servers` key prefix for paired mesh peripheral nodes (`node_<slug>`).
pub const MESH_NODE_SERVER_PREFIX: &str = "node_";

/// Safe `HostDeviceBridge` tools exposed by paired peripheral mesh nodes (`§4.1`).
pub const DEFAULT_MESH_HOST_DEVICE_TOOLS: &[&str] = &[
    "calendar_query",
    "calendar_create",
    "contacts_search",
    "device_location",
    "health_summary",
    "media_ocr",
    "ios_shortcut",
    "android_intent",
    "notify_user",
];

/// Dangerous / host-mutating tool identifiers forbidden on mesh peripheral nodes (`§4.1–§4.2`).
pub const FORBIDDEN_DANGEROUS_MESH_TOOLS: &[&str] = &[
    "shell",
    "terminal_exec",
    "terminal_send_input",
    "bash",
    "sh",
    "cmd",
    "powershell",
    "exec",
    "exec_command",
    "spawn_subagent",
    "subagent_spawn",
    "python",
    "batch",
    "config_set",
    "write_file",
    "file_write",
    "edit_file",
    "multiedit",
    "apply_patch",
    "delete_file",
    "fs_write",
    "fs_delete",
    "fs_move",
    "fs_copy",
    "schedule",
    "manage_tasks",
    "http_request",
    "http_fetch",
    "web_fetch",
    "web_search",
    "wikipedia",
    "wget",
    "memory_put",
    "memory_condense",
    "storage_recovery",
    "external_intent",
    "ai_intent_reply",
    "webview_inspect",
];

/// Maximum HTTP response payload accepted by [`ReverseMcpTunnelClient`] (`4 MiB`, `SEC-03`).
pub const MAX_TUNNEL_HTTP_RESPONSE_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum single SSE line/frame accepted by [`ReverseMcpTunnelClient`] (`4 MiB`, `SEC-03`).
pub const MAX_TUNNEL_FRAME_BYTES: u64 = 4 * 1024 * 1024;
/// Default idle read watchdog timeout (`45s`) on the outbound reverse tunnel SSE stream.
pub const DEFAULT_TUNNEL_IDLE_READ_TIMEOUT: Duration = Duration::from_secs(45);
/// Default timeout (`20s`) on reverse tunnel HTTP registration, handshake, and response POSTs.
pub const DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(20);
/// Initial decorrelated-jitter reconnect delay (`250 ms`).
pub const BASE_TUNNEL_RECONNECT_DELAY_MS: u64 = 250;
/// Maximum single decorrelated-jitter reconnect delay (`15,000 ms`).
pub const MAX_TUNNEL_RECONNECT_DELAY_MS: u64 = 15_000;

pub(super) fn cfg_err(server_id: &str, reason: impl fmt::Display) -> McpError {
    McpError::Configuration {
        server_id: server_id.to_owned(),
        reason: reason.to_string(),
    }
}

pub(super) fn transport_err(server_id: &str, reason: impl fmt::Display) -> McpError {
    McpError::Transport {
        server_id: server_id.to_owned(),
        reason: reason.to_string(),
    }
}

/// Trait implemented by tool specification types (`ToolSpec`, `McpToolSpec`, `String`, `&str`).
pub trait MeshToolDescriptor {
    /// Returns the raw or namespaced tool name.
    fn tool_name_str(&self) -> &str;
}

impl MeshToolDescriptor for ToolSpec {
    fn tool_name_str(&self) -> &str {
        self.name.as_str()
    }
}
impl MeshToolDescriptor for McpToolSpec {
    fn tool_name_str(&self) -> &str {
        self.name.as_str()
    }
}
impl MeshToolDescriptor for String {
    fn tool_name_str(&self) -> &str {
        self.as_str()
    }
}
impl MeshToolDescriptor for &str {
    fn tool_name_str(&self) -> &str {
        self
    }
}

/// Returns `true` if `tool_name` is safe to expose on a peripheral mesh node (`Permission::Dangerous` tools such as `shell` and `terminal_exec` are always rejected).
#[must_use]
pub fn is_safe_mesh_peripheral_tool(tool_name: &str) -> bool {
    let trimmed = tool_name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let short = trimmed
        .rsplit_once("__")
        .map_or(trimmed, |(_, r)| r)
        .trim()
        .to_ascii_lowercase();
    !short.is_empty()
        && !FORBIDDEN_DANGEROUS_MESH_TOOLS.contains(&short.as_str())
        && !short.starts_with("vcs_")
        && !short.contains("shell")
        && !short.contains("terminal_exec")
}

/// Filters a list of tool descriptors, stripping any `Permission::Dangerous` (`shell`, `terminal_exec`, etc.) tools.
#[must_use]
pub fn strip_dangerous_mesh_tools<T: MeshToolDescriptor>(tools: Vec<T>) -> Vec<T> {
    tools
        .into_iter()
        .filter(|t| is_safe_mesh_peripheral_tool(t.tool_name_str()))
        .collect()
}

/// Validates and normalizes a mesh peripheral node slug (strips optional `node_` prefix, rejects empty/whitespace/`__`).
///
/// # Errors
/// Returns a descriptive error string if the slug is empty or contains forbidden characters.
pub fn normalize_mesh_node_slug(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let slug = trimmed
        .strip_prefix(MESH_NODE_SERVER_PREFIX)
        .unwrap_or(trimmed);
    if slug.is_empty() || slug.chars().any(char::is_whitespace) || slug.contains("__") {
        return Err(format!(
            "invalid mesh node slug '{slug}' (empty, whitespace, or '__')"
        ));
    }
    if !slug
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(format!(
            "mesh node slug '{slug}' must be ASCII alphanumeric, '_', or '-'"
        ));
    }
    Ok(slug.to_owned())
}

/// Formats the `McpConfig::servers` key (`node_<slug>`) for a peripheral mesh node.
#[must_use]
pub fn mesh_node_server_id(node_slug: &str) -> String {
    let trimmed = node_slug.trim();
    if trimmed.starts_with(MESH_NODE_SERVER_PREFIX) {
        trimmed.to_owned()
    } else {
        format!("{MESH_NODE_SERVER_PREFIX}{trimmed}")
    }
}

/// Registration payload sent by a peripheral node to `POST /v1/flm/mesh/register`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshTunnelRegisterRequest {
    /// Peripheral node slug (e.g. `"pixel9"`, `"iphone16"`).
    pub node_slug: String,
    /// Optional Bearer authentication token for the hub.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token: Option<String>,
    /// Tool specifications advertised by the peripheral node.
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
}

/// Registration response returned by `POST /v1/flm/mesh/register`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshTunnelRegisterResponse {
    /// Normalized node slug registered on the hub.
    pub node_slug: String,
    /// Server identifier registered in [`McpClientManager`].
    pub server_id: String,
    /// Canonical tool names (`mcp__<node_slug>__<tool>`) registered on the hub.
    pub registered_tools: Vec<String>,
    /// Count of dangerous tools stripped during registration.
    pub stripped_dangerous_count: usize,
}

/// Response payload posted by a peripheral node to `POST /v1/flm/mesh/respond`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshTunnelRespondRequest {
    /// Peripheral node slug sending the response.
    pub node_slug: String,
    /// Optional Bearer authentication token for the hub.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token: Option<String>,
    /// JSON-RPC 2.0 response envelope for the completed tool call.
    pub response: JsonRpcResponse,
}

/// Acknowledgement returned by `POST /v1/flm/mesh/respond`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshTunnelRespondAck {
    /// Whether an in-flight request was matched and resolved.
    pub delivered: bool,
}

#[derive(Debug)]
struct RegisteredTunnelNode {
    tx: Mutex<mpsc::UnboundedSender<JsonRpcRequest>>,
    rx: Mutex<Option<mpsc::UnboundedReceiver<JsonRpcRequest>>>,
    tools: RwLock<Vec<McpToolSpec>>,
}

/// Hub-side coordinator for outbound NAT-traversing Reverse MCP Tunnels (`L138.C.1`).
#[derive(Debug)]
pub struct ReverseMcpTunnelHub {
    manager: Arc<McpClientManager>,
    nodes: RwLock<HashMap<String, Arc<RegisteredTunnelNode>>>,
    pending: Mutex<HashMap<(String, String), oneshot::Sender<JsonRpcResponse>>>,
    next_request_id: AtomicI64,
    expected_auth_token: RwLock<Option<String>>,
    call_timeout: Duration,
}

impl Default for ReverseMcpTunnelHub {
    fn default() -> Self {
        Self {
            manager: Arc::new(McpClientManager::new()),
            nodes: RwLock::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            next_request_id: AtomicI64::new(1),
            expected_auth_token: RwLock::new(None),
            call_timeout: DEFAULT_MCP_CALL_TIMEOUT,
        }
    }
}

impl ReverseMcpTunnelHub {
    /// Creates a new [`ReverseMcpTunnelHub`] with a fresh [`McpClientManager`].
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Creates a new [`ReverseMcpTunnelHub`] backed by an existing [`McpClientManager`].
    #[must_use]
    pub fn with_manager(manager: Arc<McpClientManager>) -> Arc<Self> {
        let call_timeout = manager.call_timeout();
        Arc::new(Self {
            manager,
            call_timeout,
            ..Self::default()
        })
    }

    /// Configures an optional Bearer token required from peripheral nodes.
    pub fn set_expected_auth_token(&self, token: Option<String>) {
        *self
            .expected_auth_token
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            token.filter(|t| !t.trim().is_empty());
    }

    /// Returns the configured Bearer token required from peripheral nodes, if any.
    #[must_use]
    pub fn expected_auth_token(&self) -> Option<String> {
        self.expected_auth_token
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns a reference to the underlying [`McpClientManager`].
    #[must_use]
    pub const fn mcp_manager(&self) -> &Arc<McpClientManager> {
        &self.manager
    }

    /// Returns all currently registered peripheral node slugs, sorted lexicographically.
    #[must_use]
    pub fn registered_node_slugs(&self) -> Vec<String> {
        let mut slugs: Vec<String> = self
            .nodes
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .cloned()
            .collect();
        slugs.sort();
        slugs
    }

    fn verify_token(&self, node_slug: &str, presented: Option<&str>) -> Result<(), McpError> {
        use sha2::Digest;
        let expected_opt = self
            .expected_auth_token
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let Some(expected) = expected_opt else {
            return Err(transport_err(
                node_slug,
                "mesh reverse tunnel authentication required: no auth token configured on hub",
            ));
        };
        let actual = presented
            .map(str::trim)
            .and_then(|s| {
                s.strip_prefix("Bearer ")
                    .or_else(|| s.strip_prefix("bearer "))
                    .or(Some(s))
            })
            .map_or("", str::trim);
        let expected_hash = sha2::Sha256::digest(expected.as_bytes());
        let actual_hash = sha2::Sha256::digest(actual.as_bytes());
        let matches = expected_hash
            .iter()
            .zip(actual_hash.iter())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0;
        if matches {
            Ok(())
        } else {
            Err(transport_err(
                node_slug,
                "unauthorized mesh reverse tunnel bearer token",
            ))
        }
    }

    /// Registers a peripheral node and its safe tool catalog (`POST /v1/flm/mesh/register`).
    ///
    /// # Errors
    /// Returns [`McpError`] if authentication fails or `node_slug` is invalid.
    pub fn register_node(
        self: &Arc<Self>,
        request: MeshTunnelRegisterRequest,
    ) -> Result<MeshTunnelRegisterResponse, McpError> {
        let slug = normalize_mesh_node_slug(&request.node_slug)
            .map_err(|r| cfg_err(&request.node_slug, r))?;
        self.verify_token(&slug, request.auth_token.as_deref())?;

        let total_tools = request.tools.len();
        let safe_tools = strip_dangerous_mesh_tools(request.tools);
        let stripped_dangerous_count = total_tools.saturating_sub(safe_tools.len());

        let mcp_specs: Vec<McpToolSpec> = safe_tools
            .into_iter()
            .map(|spec| McpToolSpec {
                name: spec.name.as_str().to_owned(),
                description: spec.description,
                input_schema: spec.parameters,
                annotations: None,
            })
            .collect();
        let registered_tools: Vec<String> = mcp_specs
            .iter()
            .map(|spec| format!("mcp__{slug}__{}", spec.name))
            .collect();

        {
            let mut guard = self
                .nodes
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = guard.get(&slug) {
                existing
                    .tools
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone_from(&mcp_specs);
            } else {
                let (tx, rx) = mpsc::unbounded_channel();
                guard.insert(
                    slug.clone(),
                    Arc::new(RegisteredTunnelNode {
                        tx: Mutex::new(tx),
                        rx: Mutex::new(Some(rx)),
                        tools: RwLock::new(mcp_specs.clone()),
                    }),
                );
            }
        }

        for sid in [slug.clone(), mesh_node_server_id(&slug)] {
            let transport: Arc<dyn McpServerTransport> = Arc::new(ReverseTunnelMcpTransport {
                server_id: sid,
                node_slug: slug.clone(),
                hub: Arc::clone(self),
            });
            self.manager
                .attach_connected_server(transport, mcp_specs.clone());
        }

        Ok(MeshTunnelRegisterResponse {
            node_slug: slug.clone(),
            server_id: slug,
            registered_tools,
            stripped_dangerous_count,
        })
    }

    fn get_node(&self, slug: &str) -> Result<Arc<RegisteredTunnelNode>, McpError> {
        self.nodes
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(slug)
            .cloned()
            .ok_or_else(|| McpError::ServerNotConnected {
                server_id: slug.to_owned(),
            })
    }

    fn remove_pending(
        &self,
        slug: &str,
        req_key: &str,
    ) -> Option<oneshot::Sender<JsonRpcResponse>> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(slug.to_owned(), req_key.to_owned()))
    }

    /// Acquires the outbound JSON-RPC request receiver stream for `node_slug` (`GET /v1/flm/mesh/tunnel`).
    ///
    /// # Errors
    /// Returns [`McpError`] if authentication fails or `node_slug` is not registered.
    pub fn open_tunnel_stream(
        &self,
        node_slug: &str,
        presented_token: Option<&str>,
    ) -> Result<mpsc::UnboundedReceiver<JsonRpcRequest>, McpError> {
        let slug = normalize_mesh_node_slug(node_slug).map_err(|r| cfg_err(node_slug, r))?;
        self.verify_token(&slug, presented_token)?;
        let node = self.get_node(&slug)?;
        let mut rx_guard = node
            .rx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(rx) = rx_guard.take() {
            Ok(rx)
        } else {
            let (tx, rx) = mpsc::unbounded_channel();
            *node
                .tx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = tx;
            Ok(rx)
        }
    }

    /// Delivers a peripheral node's `JsonRpcResponse` (`POST /v1/flm/mesh/respond`).
    ///
    /// # Errors
    /// Returns [`McpError`] if authentication fails or `node_slug` is malformed.
    pub fn submit_response(
        &self,
        payload: MeshTunnelRespondRequest,
    ) -> Result<MeshTunnelRespondAck, McpError> {
        let slug = normalize_mesh_node_slug(&payload.node_slug)
            .map_err(|r| cfg_err(&payload.node_slug, r))?;
        self.verify_token(&slug, payload.auth_token.as_deref())?;
        let req_key = request_id_key(payload.response.id.as_ref());
        let delivered = self.remove_pending(&slug, &req_key).is_some_and(|tx| {
            match tx.send(payload.response) {
                Ok(()) => true,
                Err(undelivered) => {
                    tracing::debug!(
                        node_slug = %slug,
                        request_id = ?undelivered.id,
                        "reverse tunnel response receiver dropped before delivery"
                    );
                    false
                }
            }
        });
        Ok(MeshTunnelRespondAck { delivered })
    }

    /// Dispatches an MCP `tools/call` invocation over the reverse tunnel to `node_slug`.
    ///
    /// # Errors
    /// Returns [`McpError`] if the tool is forbidden (`Permission::Dangerous`), the node is not
    /// connected, the tunnel stream is closed, or the call times out.
    pub async fn call_tool(
        &self,
        node_slug: &str,
        tool_name: &str,
        arguments: &Value,
    ) -> Result<ToolsCallResult, McpError> {
        let slug = normalize_mesh_node_slug(node_slug).map_err(|r| cfg_err(node_slug, r))?;
        let raw_tool = tool_name.rsplit_once("__").map_or(tool_name, |(_, r)| r);
        if !is_safe_mesh_peripheral_tool(raw_tool) {
            return Err(cfg_err(
                &slug,
                format!("dangerous tool '{raw_tool}' is forbidden on peripheral mesh nodes"),
            ));
        }
        let node = self.get_node(&slug)?;
        let numeric_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let req_key = numeric_id.to_string();
        let params = serde_json::to_value(ToolsCallParams {
            name: raw_tool.to_owned(),
            arguments: Some(arguments.clone()),
        })
        .map_err(|e| McpError::ProtocolError {
            server_id: slug.clone(),
            reason: e.to_string(),
        })?;
        let rpc_req = JsonRpcRequest::new(
            JsonRpcId::Number(numeric_id),
            METHOD_TOOLS_CALL,
            Some(params),
        );

        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((slug.clone(), req_key.clone()), tx);

        let send_res = node
            .tx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .send(rpc_req);
        if let Err(err) = send_res {
            if self.remove_pending(&slug, &req_key).is_none() {
                tracing::trace!(
                    node_slug = %slug,
                    req_key = %req_key,
                    "pending tunnel entry already cleared on send error"
                );
            }
            return Err(transport_err(
                &slug,
                format!("reverse tunnel stream closed: {err}"),
            ));
        }

        let response = match tokio::time::timeout(self.call_timeout, rx).await {
            Ok(Ok(resp)) => resp,
            Ok(Err(recv_err)) => {
                return Err(transport_err(
                    &slug,
                    format!("reverse tunnel response channel dropped: {recv_err}"),
                ));
            }
            Err(elapsed) => {
                tracing::debug!(node_slug = %slug, %elapsed, "reverse tunnel tools/call timed out");
                if self.remove_pending(&slug, &req_key).is_none() {
                    tracing::trace!(
                        node_slug = %slug,
                        req_key = %req_key,
                        "pending tunnel entry already cleared on timeout"
                    );
                }
                return Err(McpError::Timeout {
                    server_id: slug,
                    method: METHOD_TOOLS_CALL.to_owned(),
                    timeout_ms: duration_millis(self.call_timeout),
                });
            }
        };

        let val = response.into_result(&slug, METHOD_TOOLS_CALL)?;
        match serde_json::from_value::<ToolsCallResult>(val.clone()) {
            Ok(parsed) => return Ok(parsed),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "tools/call response is not a direct ToolsCallResult; wrapping as text content"
                );
            }
        }
        let text = match &val {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        Ok(ToolsCallResult {
            content: vec![McpContent::text(text)],
            is_error: false,
            structured_content: Some(val),
        })
    }
}

fn request_id_key(id: Option<&JsonRpcId>) -> String {
    match id {
        Some(JsonRpcId::Number(n)) => n.to_string(),
        Some(JsonRpcId::Text(s)) => s.clone(),
        None => "null".to_owned(),
    }
}

#[derive(Debug)]
struct ReverseTunnelMcpTransport {
    server_id: String,
    node_slug: String,
    hub: Arc<ReverseMcpTunnelHub>,
}

impl McpServerTransport for ReverseTunnelMcpTransport {
    fn server_id(&self) -> &str {
        &self.server_id
    }

    fn describe(&self) -> TransportDescription {
        TransportDescription::new(
            TransportKind::StreamableHttp,
            format!("reverse-tunnel://{}", self.node_slug),
        )
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        Box::pin(async move {
            let node = self.hub.get_node(&self.node_slug)?;
            Ok(node
                .tools
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone())
        })
    }

    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a Value,
    ) -> McpTransportFuture<'a, ToolsCallResult> {
        Box::pin(async move {
            self.hub
                .call_tool(&self.node_slug, tool_name, arguments)
                .await
        })
    }
}

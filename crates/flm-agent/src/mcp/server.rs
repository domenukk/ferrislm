//! [`McpServerAdapter`]: exposes the agent's own [`ToolRegistry`] to external MCP clients
//! (`flm mcp serve`, `/mcp`).
//!
//! Gates every `tools/call` through the registry's real policy decision and enforces
//! `docs/agent/mcp.md` §3.3 (`Permission::Dangerous` is never reachable over MCP).

use std::{sync::Arc, time::Duration};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    sync::{
        RwLock,
        atomic::{AtomicI64, Ordering},
    },
    time::Instant,
};

use super::{
    error::McpError,
    log::duration_millis,
    transport::{
        McpServerTransport, McpTransportFuture, TransportDescription,
        jsonrpc::{
            Implementation, InitializeResult, JSONRPC_INTERNAL_ERROR, JSONRPC_INVALID_PARAMS,
            JSONRPC_METHOD_NOT_FOUND, JsonRpcError, JsonRpcRequest, JsonRpcResponse,
            METHOD_INITIALIZE, METHOD_PING, METHOD_TOOLS_CALL, METHOD_TOOLS_LIST, McpContent,
            McpToolAnnotations, McpToolSpec, ServerCapabilities, ToolsCallParams, ToolsCallResult,
            ToolsCapability, ToolsListResult,
        },
    },
};
#[cfg(not(target_arch = "wasm32"))]
use super::{
    log::{McpRpcLogEntry, McpTrafficLog},
    transport::{
        TransportKind,
        jsonrpc::{
            InitializeParams, JsonRpcId, JsonRpcNotification, MCP_ACCEPTED_PROTOCOL_VERSIONS,
            METHOD_INITIALIZED, ToolsListParams,
        },
    },
};
use crate::{
    permission::Permission,
    policy::Decision,
    registry::ToolRegistry,
    tool::ToolError,
    types::{ConversationId, ToolName},
};

/// Default conversation scope attributed to MCP server calls when no explicit session ID is supplied (`docs/agent/mcp.md` §5.3).
pub const DEFAULT_MCP_SERVER_CONVERSATION_ID: &str = "mcp_server_session";

/// Default per-call timeout enforced on MCP `tools/call` invocations (`30s`, `L126.E.1`).
pub const DEFAULT_MCP_CALL_TIMEOUT: Duration = Duration::from_secs(30);

/// Reason reported when the policy denies a tool outright.
const REASON_POLICY_DENIED: &str = "execution denied by security policy";

/// Reason reported when a `Permission::Dangerous` tool (`shell`) is invoked over MCP (`docs/agent/mcp.md` §3.3).
const REASON_DANGEROUS_FORBIDDEN_OVER_MCP: &str =
    "Permission::Dangerous tools (such as shell) are never reachable over MCP";

/// Reason reported when the policy requires interactive approval, which an MCP client cannot give.
const REASON_APPROVAL_REQUIRED: &str =
    "execution requires explicit user authorization; MCP clients cannot approve interactively";

/// Server adapter exposing the agent's tool registry over JSON-RPC 2.0 (MCP).
#[derive(Debug)]
pub struct McpServerAdapter {
    /// The tool registry we adapt; its [`crate::policy::Policy`] is the permission broker.
    pub registry: ToolRegistry,
    /// Conversation scope attributed to MCP tool invocations (`docs/agent/mcp.md` §5.3).
    pub conversation_id: ConversationId,
    /// Per-call execution timeout enforced on [`Self::call_tool`].
    pub call_timeout: Duration,
}

impl McpServerAdapter {
    /// Creates a new MCP server adapter wrapping the given registry with the default MCP session scope.
    #[must_use]
    pub fn new(registry: ToolRegistry) -> Self {
        Self {
            registry,
            conversation_id: ConversationId::new(DEFAULT_MCP_SERVER_CONVERSATION_ID),
            call_timeout: DEFAULT_MCP_CALL_TIMEOUT,
        }
    }

    /// Creates a new MCP server adapter from a shared [`Arc<ToolRegistry>`].
    #[must_use]
    pub fn from_ref(registry: Arc<ToolRegistry>) -> Self {
        Self::new(Arc::unwrap_or_clone(registry))
    }

    /// Overrides the conversation scope attributed to MCP tool invocations.
    #[must_use]
    pub fn with_conversation_id(mut self, conversation_id: ConversationId) -> Self {
        self.conversation_id = conversation_id;
        self
    }

    /// Overrides the per-call execution timeout enforced on [`Self::call_tool`].
    #[must_use]
    pub const fn with_call_timeout(mut self, timeout: Duration) -> Self {
        self.call_timeout = timeout;
        self
    }

    /// Returns the configured per-call execution timeout.
    #[must_use]
    pub const fn call_timeout(&self) -> Duration {
        self.call_timeout
    }

    /// Lists the specifications of all available non-dangerous tools in the registry as strongly-typed [`McpToolSpec`]s.
    ///
    /// Per `docs/agent/mcp.md` §3.3 rule 3, `Permission::Dangerous` tools (`shell`) are excluded from the served tool set.
    #[must_use]
    pub fn list_tool_specs(&self) -> Vec<McpToolSpec> {
        self.registry
            .llm_definitions()
            .into_iter()
            .filter_map(|def| {
                let tname = ToolName::new(&def.name);
                let perm = self.registry.get(&tname).map(|tool| tool.permission());
                if perm == Some(Permission::Dangerous) {
                    return None;
                }
                if matches!(
                    def.name.as_str(),
                    crate::TOOL_NAME_PYTHON | crate::names::TOOL_NAME_BATCH
                ) && self.registry.policy().execution_mode
                    != flm_config::SessionExecutionMode::Yolo
                    && self.registry.policy().overrides.get(&tname) != Some(&Decision::Approve)
                {
                    return None;
                }
                let is_read_only = matches!(
                    perm,
                    Some(Permission::Pure | Permission::ReadLocal | Permission::Network)
                );
                Some(McpToolSpec {
                    name: def.name,
                    description: def.description,
                    input_schema: def.parameter_schema,
                    annotations: Some(McpToolAnnotations {
                        read_only_hint: Some(is_read_only),
                        destructive_hint: Some(!is_read_only),
                    }),
                })
            })
            .collect()
    }

    /// Lists the specifications of all available tools in the registry serialized as JSON values.
    #[must_use]
    pub fn list_tools(&self) -> Vec<serde_json::Value> {
        self.list_tool_specs()
            .into_iter()
            .filter_map(|spec| match serde_json::to_value(spec) {
                Ok(val) => Some(val),
                Err(err) => {
                    tracing::error!(error = %err, "Failed to serialize McpToolSpec");
                    None
                }
            })
            .collect()
    }

    /// Evaluates the registry's policy for `name` within an optional explicit conversation scope.
    ///
    /// # Errors
    /// Returns [`ToolError::UnknownTool`] for unregistered tools and
    /// [`ToolError::PermissionDenied`] when the tool is `Permission::Dangerous` or the policy answers `Deny` / `AskUser`.
    pub fn authorize_scoped(
        &self,
        name: &ToolName,
        conversation_id: Option<&ConversationId>,
    ) -> Result<(), ToolError> {
        let permission = self
            .registry
            .get(name)
            .map(|tool| tool.permission())
            .ok_or_else(|| ToolError::UnknownTool { name: name.clone() })?;
        if permission == Permission::Dangerous {
            return Err(ToolError::PermissionDenied {
                name: name.clone(),
                permission,
                reason: REASON_DANGEROUS_FORBIDDEN_OVER_MCP.to_owned(),
            });
        }
        if matches!(
            name.as_str(),
            crate::TOOL_NAME_PYTHON | crate::names::TOOL_NAME_BATCH
        ) && self.registry.policy().execution_mode != flm_config::SessionExecutionMode::Yolo
            && self.registry.policy().overrides.get(name) != Some(&Decision::Approve)
        {
            return Err(ToolError::PermissionDenied {
                name: name.clone(),
                permission,
                reason: REASON_APPROVAL_REQUIRED.to_owned(),
            });
        }
        let conv = conversation_id.unwrap_or(&self.conversation_id);
        match self.registry.check_permission(name, Some(conv))? {
            Decision::Approve => Ok(()),
            Decision::Deny => Err(ToolError::PermissionDenied {
                name: name.clone(),
                permission,
                reason: REASON_POLICY_DENIED.to_owned(),
            }),
            Decision::AskUser => Err(ToolError::PermissionDenied {
                name: name.clone(),
                permission,
                reason: REASON_APPROVAL_REQUIRED.to_owned(),
            }),
        }
    }

    /// Evaluates the registry's policy for `name` without executing anything.
    ///
    /// # Errors
    /// Returns [`ToolError::UnknownTool`] for unregistered tools and
    /// [`ToolError::PermissionDenied`] when the tool is `Permission::Dangerous` or the policy answers `Deny` / `AskUser`.
    pub fn authorize(&self, name: &ToolName) -> Result<(), ToolError> {
        self.authorize_scoped(name, Some(&self.conversation_id))
    }

    /// Dispatches a requested tool call within an explicit conversation scope, enforcing [`Self::call_timeout`].
    ///
    /// Resolves and authorizes the [`crate::tool::Tool`] synchronously so the returned future is `Send + 'static`
    /// and does not borrow `&self` across `.await`.
    ///
    /// # Errors
    /// Returns `ToolError` when the policy denies the call, when execution exceeds [`Self::call_timeout`],
    /// or on dispatch/execution failure.
    pub fn call_tool_scoped(
        &self,
        name: &str,
        arguments: serde_json::Value,
        conversation_id: Option<&ConversationId>,
    ) -> impl Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static {
        let tool_name = ToolName::new(name);
        let conv_owned = conversation_id
            .cloned()
            .unwrap_or_else(|| self.conversation_id.clone());
        let prepared = self
            .authorize_scoped(&tool_name, Some(&conv_owned))
            .and_then(|()| {
                let tool = self
                    .registry
                    .get(&tool_name)
                    .ok_or_else(|| ToolError::UnknownTool {
                        name: tool_name.clone(),
                    })?;
                let normalized = if tool.name().as_str() == crate::names::TOOL_NAME_BATCH {
                    crate::tools::batch::normalize_batch_args(&arguments)
                } else {
                    arguments
                };
                let active_policy = self.registry.effective_policy();
                let res_decision = active_policy.decide_resources_for_args(
                    &tool_name,
                    tool.permission(),
                    &normalized,
                    active_policy.active_workspace.as_deref(),
                    Some(&conv_owned),
                );
                match res_decision {
                    Decision::Approve => {}
                    Decision::Deny => {
                        return Err(ToolError::PermissionDenied {
                            name: tool_name.clone(),
                            permission: tool.permission(),
                            reason: REASON_POLICY_DENIED.to_owned(),
                        });
                    }
                    Decision::AskUser => {
                        return Err(ToolError::PermissionDenied {
                            name: tool_name.clone(),
                            permission: tool.permission(),
                            reason: REASON_APPROVAL_REQUIRED.to_owned(),
                        });
                    }
                }
                ToolRegistry::validate_and_check_size(tool.as_ref(), &normalized)?;
                Ok((tool, normalized))
            });
        let timeout = self.call_timeout;
        async move {
            let (tool, normalized_args) = prepared?;
            let timeout_ms = duration_millis(timeout);
            let effective_timeout = timeout.min(tool.timeout_for(&normalized_args));
            let result =
                match tokio::time::timeout(effective_timeout, tool.execute(&normalized_args)).await
                {
                    Ok(res) => res?,
                    Err(_elapsed) => {
                        return Err(ToolError::Timeout {
                            name: tool_name,
                            timeout_ms,
                        });
                    }
                };
            ToolRegistry::check_result_size(&tool_name, &result)?;
            Ok(result)
        }
    }

    /// Dispatches a requested tool call after [`Self::authorize`] approved it, enforcing [`Self::call_timeout`].
    ///
    /// Resolves and authorizes the [`crate::tool::Tool`] synchronously so the returned future is `Send + 'static`
    /// and does not borrow `&self` across `.await`.
    ///
    /// # Errors
    /// Returns `ToolError` when the policy denies the call, when execution exceeds [`Self::call_timeout`],
    /// or on dispatch/execution failure.
    pub fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Value,
    ) -> impl Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static {
        self.call_tool_scoped(name, arguments, Some(&self.conversation_id))
    }

    /// Handles a single JSON-RPC 2.0 MCP request within an optional explicit conversation scope.
    pub async fn handle_jsonrpc_request_scoped(
        &self,
        request: &JsonRpcRequest,
        conversation_id: Option<&ConversationId>,
    ) -> JsonRpcResponse {
        let req_id = Some(request.id.clone());
        match request.method.as_str() {
            METHOD_INITIALIZE => {
                let init = InitializeResult {
                    protocol_version: super::transport::jsonrpc::MCP_PROTOCOL_VERSION.to_owned(),
                    capabilities: ServerCapabilities {
                        tools: Some(ToolsCapability {
                            list_changed: false,
                        }),
                    },
                    server_info: Implementation::ferrislm_client(),
                    instructions: None,
                };
                match serde_json::to_value(init) {
                    Ok(val) => JsonRpcResponse::success(req_id, val),
                    Err(err) => JsonRpcResponse::failure(
                        req_id,
                        JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.to_string()),
                    ),
                }
            }
            METHOD_PING => {
                #[derive(serde::Serialize)]
                struct PingAckResult {}

                match serde_json::to_value(PingAckResult {}) {
                    Ok(val) => JsonRpcResponse::success(req_id, val),
                    Err(err) => JsonRpcResponse::failure(
                        req_id,
                        JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.to_string()),
                    ),
                }
            }
            METHOD_TOOLS_LIST => {
                let list = ToolsListResult {
                    tools: self.list_tool_specs(),
                    next_cursor: None,
                };
                match serde_json::to_value(list) {
                    Ok(val) => JsonRpcResponse::success(req_id, val),
                    Err(err) => JsonRpcResponse::failure(
                        req_id,
                        JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.to_string()),
                    ),
                }
            }
            METHOD_TOOLS_CALL => {
                let Some(params_val) = request.params.clone() else {
                    return JsonRpcResponse::failure(
                        req_id,
                        JsonRpcError::new(JSONRPC_INVALID_PARAMS, "missing tools/call params"),
                    );
                };
                let parsed: ToolsCallParams = match serde_json::from_value(params_val) {
                    Ok(p) => p,
                    Err(err) => {
                        return JsonRpcResponse::failure(
                            req_id,
                            JsonRpcError::new(
                                JSONRPC_INVALID_PARAMS,
                                format!("invalid tools/call params: {err}"),
                            ),
                        );
                    }
                };
                let args = parsed
                    .arguments
                    .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
                match self
                    .call_tool_scoped(&parsed.name, args, conversation_id)
                    .await
                {
                    Ok(val) => {
                        let text = match &val {
                            serde_json::Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        let result = ToolsCallResult {
                            content: vec![McpContent::text(text)],
                            is_error: false,
                            structured_content: Some(val),
                        };
                        match serde_json::to_value(result) {
                            Ok(v) => JsonRpcResponse::success(req_id, v),
                            Err(err) => JsonRpcResponse::failure(
                                req_id,
                                JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.to_string()),
                            ),
                        }
                    }
                    Err(ToolError::Timeout { timeout_ms, .. }) => JsonRpcResponse::failure(
                        req_id,
                        JsonRpcError::new(
                            JSONRPC_INTERNAL_ERROR,
                            format!("tool '{}' timed out after {timeout_ms} ms", parsed.name),
                        ),
                    ),
                    Err(err) => {
                        let result = ToolsCallResult::error_text(err.to_string());
                        match serde_json::to_value(result) {
                            Ok(v) => JsonRpcResponse::success(req_id, v),
                            Err(ser_err) => JsonRpcResponse::failure(
                                req_id,
                                JsonRpcError::new(JSONRPC_INTERNAL_ERROR, ser_err.to_string()),
                            ),
                        }
                    }
                }
            }
            other => JsonRpcResponse::failure(
                req_id,
                JsonRpcError::new(
                    JSONRPC_METHOD_NOT_FOUND,
                    format!("unsupported MCP method '{other}'"),
                ),
            ),
        }
    }

    /// Handles a single JSON-RPC 2.0 MCP request (`initialize`, `ping`, `tools/list`, `tools/call`).
    pub async fn handle_jsonrpc_request(&self, request: &JsonRpcRequest) -> JsonRpcResponse {
        self.handle_jsonrpc_request_scoped(request, Some(&self.conversation_id))
            .await
    }
}

/// Transport wrapper that enforces a configurable per-call timeout on `list_tools` and `call_tool` (`L126.E.1`).
#[derive(Debug)]
pub struct TimeoutMcpTransport {
    inner: Arc<dyn McpServerTransport>,
    call_timeout: Duration,
}

impl TimeoutMcpTransport {
    /// Wraps `inner` with `call_timeout`.
    #[must_use]
    pub fn new(inner: Arc<dyn McpServerTransport>, call_timeout: Duration) -> Self {
        Self {
            inner,
            call_timeout,
        }
    }
}

impl McpServerTransport for TimeoutMcpTransport {
    fn server_id(&self) -> &str {
        self.inner.server_id()
    }

    fn describe(&self) -> TransportDescription {
        self.inner.describe()
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        let timeout = self.call_timeout;
        Box::pin(async move {
            match tokio::time::timeout(timeout, self.inner.list_tools()).await {
                Ok(res) => res,
                Err(_elapsed) => Err(McpError::Timeout {
                    server_id: self.inner.server_id().to_owned(),
                    method: METHOD_TOOLS_LIST.to_owned(),
                    timeout_ms: duration_millis(timeout),
                }),
            }
        })
    }

    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> McpTransportFuture<'a, ToolsCallResult> {
        let timeout = self.call_timeout;
        Box::pin(async move {
            match tokio::time::timeout(timeout, self.inner.call_tool(tool_name, arguments)).await {
                Ok(res) => res,
                Err(_elapsed) => Err(McpError::Timeout {
                    server_id: self.inner.server_id().to_owned(),
                    method: METHOD_TOOLS_CALL.to_owned(),
                    timeout_ms: duration_millis(timeout),
                }),
            }
        })
    }

    fn shutdown(&self) -> McpTransportFuture<'_, ()> {
        self.inner.shutdown()
    }

    fn restart(&self) -> McpTransportFuture<'_, ()> {
        self.inner.restart()
    }
}

/// Built-in HTTP/1.1 JSON-RPC + SSE MCP transport for `http://` and `https://` endpoints (`L126.E.1`, `SEC-03`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct HttpJsonRpcMcpTransport {
    server_id: String,
    url: String,
    is_tls: bool,
    allow_loopback: bool,
    tls_host: String,
    host_header: String,
    connect_addr: String,
    path: String,
    auth_token: Option<String>,
    log: McpTrafficLog,
    timeout: Duration,
    next_id: AtomicI64,
    session_id: RwLock<Option<String>>,
    initialized: tokio::sync::Mutex<bool>,
}

#[cfg(not(target_arch = "wasm32"))]
impl HttpJsonRpcMcpTransport {
    /// Creates a new HTTP/HTTPS JSON-RPC MCP transport for `server_id` at `url` with strict SSRF protection (`allow_loopback = false`).
    ///
    /// # Errors
    /// Returns [`McpError::Configuration`] if `url` is not a valid `http://` or `https://` URL,
    /// contains forbidden CR/LF/control characters, or targets a blocked SSRF/loopback host.
    pub fn new(
        server_id: &str,
        url: &str,
        auth_token: Option<String>,
        log: McpTrafficLog,
        timeout: Duration,
    ) -> Result<Self, McpError> {
        Self::new_with_loopback(server_id, url, auth_token, log, timeout, false)
    }

    /// Creates a new HTTP/HTTPS JSON-RPC MCP transport, optionally allowing literal loopback endpoints (`127.0.0.1` / `[::1]`)
    /// when explicitly configured by the user or local test harness (`SEC-03`).
    ///
    /// # Errors
    /// Returns [`McpError::Configuration`] if `url` is malformed or targets a blocked SSRF address.
    pub fn new_with_loopback(
        server_id: &str,
        url: &str,
        auth_token: Option<String>,
        log: McpTrafficLog,
        timeout: Duration,
        allow_loopback: bool,
    ) -> Result<Self, McpError> {
        if let Some(ref tok) = auth_token
            && tok.chars().any(|c| matches!(c, '\r' | '\n' | '\0'))
        {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: "auth_token contains forbidden CR/LF/NUL characters".to_owned(),
            });
        }
        let (is_tls, tls_host, connect_addr, host_header, path) =
            parse_http_endpoint_with_options(server_id, url, allow_loopback)?;
        Ok(Self {
            server_id: server_id.to_owned(),
            url: url.to_owned(),
            is_tls,
            allow_loopback,
            tls_host,
            host_header,
            connect_addr,
            path,
            auth_token,
            log,
            timeout,
            next_id: AtomicI64::new(1),
            session_id: RwLock::new(None),
            initialized: tokio::sync::Mutex::new(false),
        })
    }

    async fn ensure_initialized(&self) -> Result<(), McpError> {
        {
            let mut init_guard = self.initialized.lock().await;
            if *init_guard {
                return Ok(());
            }
            let params = serde_json::to_value(InitializeParams::default()).map_err(|e| {
                McpError::ProtocolError {
                    server_id: self.server_id.clone(),
                    reason: e.to_string(),
                }
            })?;
            match self.send_rpc_request(METHOD_INITIALIZE, Some(params)).await {
                Ok(val) => {
                    match serde_json::from_value::<InitializeResult>(val) {
                        Ok(init_res) => {
                            if !init_res.is_protocol_version_accepted() {
                                return Err(McpError::UnsupportedProtocolVersion {
                                    server_id: self.server_id.clone(),
                                    version: init_res.protocol_version,
                                    supported: MCP_ACCEPTED_PROTOCOL_VERSIONS.join(", "),
                                });
                            }
                        }
                        Err(err) => {
                            tracing::warn!(server_id = %self.server_id, error = %err, "failed to parse initialize result");
                        }
                    }
                    let notif = JsonRpcNotification::new(METHOD_INITIALIZED, None);
                    match serde_json::to_string(&notif) {
                        Ok(notif_body) => {
                            if let Err(err) =
                                self.post_http_raw(METHOD_INITIALIZED, &notif_body).await
                            {
                                tracing::debug!(server_id = %self.server_id, error = %err, "notifications/initialized optional post ignored");
                            }
                        }
                        Err(err) => {
                            tracing::warn!(server_id = %self.server_id, error = %err, "failed to serialize initialized notification");
                        }
                    }
                    *init_guard = true;
                }
                Err(McpError::Rpc { code, .. }) if code == JSONRPC_METHOD_NOT_FOUND => {
                    // Stateless JSON-RPC servers that only implement tools/list and tools/call
                    *init_guard = true;
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    async fn send_rpc_request(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, McpError> {
        let id = JsonRpcId::Number(self.next_id.fetch_add(1, Ordering::Relaxed));
        let req = JsonRpcRequest::new(id, method, params);
        let body = serde_json::to_string(&req).map_err(|e| McpError::ProtocolError {
            server_id: self.server_id.clone(),
            reason: e.to_string(),
        })?;
        self.log
            .record(McpRpcLogEntry::outbound(&self.server_id, method, &req));
        let started = Instant::now();
        let raw_reply =
            match tokio::time::timeout(self.timeout, self.post_http_raw(method, &body)).await {
                Ok(Ok(reply)) => reply,
                Ok(Err(err)) => return Err(err),
                Err(_elapsed) => {
                    return Err(McpError::Timeout {
                        server_id: self.server_id.clone(),
                        method: method.to_owned(),
                        timeout_ms: duration_millis(self.timeout),
                    });
                }
            };
        let payload_str = extract_jsonrpc_body(&raw_reply);
        let response: JsonRpcResponse =
            serde_json::from_str(&payload_str).map_err(|e| McpError::ProtocolError {
                server_id: self.server_id.clone(),
                reason: format!("invalid JSON-RPC response for '{method}': {e}"),
            })?;
        self.log.record(McpRpcLogEntry::inbound(
            &self.server_id,
            method,
            &response,
            started.elapsed(),
        ));
        response.into_result(&self.server_id, method)
    }

    async fn post_http_raw(&self, method: &str, json_body: &str) -> Result<String, McpError> {
        const MAX_MCP_HTTP_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let resolved_addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host(&self.connect_addr)
            .await
            .map_err(|e| McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!("DNS lookup for {} failed: {e}", self.connect_addr),
            })?
            .collect();
        if resolved_addrs.is_empty() {
            return Err(McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!("DNS lookup for {} returned no addresses", self.connect_addr),
            });
        }
        for sock_addr in &resolved_addrs {
            if flm_config::ssrf::is_ssrf_blocked_ip_with_options(
                &sock_addr.ip(),
                self.allow_loopback,
            ) {
                return Err(McpError::Configuration {
                    server_id: self.server_id.clone(),
                    reason: format!(
                        "SSRF policy blocked MCP endpoint '{}' resolved IP {}",
                        self.url,
                        sock_addr.ip()
                    ),
                });
            }
        }
        let tcp = tokio::net::TcpStream::connect(&resolved_addrs[..])
            .await
            .map_err(|e| McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!("connect {} failed: {e}", self.connect_addr),
            })?;
        let mut stream = if self.is_tls {
            let connector =
                tokio_rustls::TlsConnector::from(crate::tools::http::client::get_tls_config());
            let server_name = rustls::pki_types::ServerName::try_from(self.tls_host.clone())
                .map_err(|e| McpError::Configuration {
                    server_id: self.server_id.clone(),
                    reason: format!("invalid TLS server name '{}': {e}", self.tls_host),
                })?;
            let tls_stream =
                connector
                    .connect(server_name, tcp)
                    .await
                    .map_err(|e| McpError::Transport {
                        server_id: self.server_id.clone(),
                        reason: format!("TLS handshake with '{}' failed: {e}", self.tls_host),
                    })?;
            crate::tools::http::client::HttpStream::Tls(Box::new(tls_stream))
        } else {
            crate::tools::http::client::HttpStream::Plain(tcp)
        };

        let mut req_head = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.path,
            self.host_header,
            json_body.len()
        );
        if let Some(ref token) = self.auth_token {
            req_head.push_str("Authorization: Bearer ");
            req_head.push_str(token);
            req_head.push_str("\r\nX-Mcp-Token: ");
            req_head.push_str(token);
            req_head.push_str("\r\n");
        }
        let session_opt = self
            .session_id
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(session) = session_opt
            && !session.chars().any(|c| matches!(c, '\r' | '\n' | '\0'))
        {
            req_head.push_str("Mcp-Session-Id: ");
            req_head.push_str(&session);
            req_head.push_str("\r\n");
        }
        req_head.push_str("\r\n");
        stream
            .write_all(req_head.as_bytes())
            .await
            .map_err(|e| McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!("write headers for '{method}' failed: {e}"),
            })?;
        stream
            .write_all(json_body.as_bytes())
            .await
            .map_err(|e| McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!("write body for '{method}' failed: {e}"),
            })?;
        stream.flush().await.map_err(|e| McpError::Transport {
            server_id: self.server_id.clone(),
            reason: format!("flush request for '{method}' failed: {e}"),
        })?;

        let mut raw_bytes = Vec::new();
        let read_len = stream
            .take(MAX_MCP_HTTP_RESPONSE_BYTES + 1)
            .read_to_end(&mut raw_bytes)
            .await
            .map_err(|e| McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!("read response for '{method}' failed: {e}"),
            })?;
        let exceeded_cap = match u64::try_from(read_len) {
            Ok(n) => n > MAX_MCP_HTTP_RESPONSE_BYTES,
            Err(conv_err) => {
                tracing::warn!(error = %conv_err, "MCP HTTP response read_len exceeded u64");
                true
            }
        };
        if exceeded_cap {
            return Err(McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!(
                    "MCP HTTP response for '{method}' exceeded maximum {MAX_MCP_HTTP_RESPONSE_BYTES} bytes"
                ),
            });
        }
        let raw_text = String::from_utf8_lossy(&raw_bytes).into_owned();
        let (headers_part, body_part) = raw_text
            .split_once("\r\n\r\n")
            .or_else(|| raw_text.split_once("\n\n"))
            .ok_or_else(|| McpError::ProtocolError {
                server_id: self.server_id.clone(),
                reason: format!("missing HTTP header delimiter for '{method}'"),
            })?;
        let status_code = headers_part
            .lines()
            .next()
            .and_then(|l| {
                let mut parts = l.split_whitespace();
                match parts.next() {
                    Some(proto) if proto.starts_with("HTTP/1.") => parts.next(),
                    _ => None,
                }
            })
            .and_then(|s| match s.parse::<u16>() {
                Ok(code) => Some(code),
                Err(err) => {
                    tracing::debug!(server_id = %self.server_id, raw_status = %s, error = %err, "failed to parse HTTP status code");
                    None
                }
            })
            .ok_or_else(|| McpError::ProtocolError {
                server_id: self.server_id.clone(),
                reason: format!("malformed HTTP status line for '{method}'"),
            })?;
        for line in headers_part.lines().skip(1) {
            if let Some((k, v)) = line.split_once(':')
                && k.trim().eq_ignore_ascii_case("mcp-session-id")
            {
                let clean_sess = v.trim();
                if !clean_sess.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
                    *self
                        .session_id
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        Some(clean_sess.to_owned());
                }
            }
        }
        if !(200..300).contains(&status_code) {
            return Err(McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!("HTTP {status_code} for '{method}': {body_part}"),
            });
        }
        Ok(body_part.to_owned())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_http_endpoint_with_options(
    server_id: &str,
    url: &str,
    allow_loopback: bool,
) -> Result<(bool, String, String, String, String), McpError> {
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) || url.contains('\\') {
        return Err(McpError::Configuration {
            server_id: server_id.to_owned(),
            reason: format!(
                "URL '{url}' contains forbidden whitespace, backslash, or control characters"
            ),
        });
    }
    let (is_tls, after_scheme, default_port) = if let Some(rest) = url.strip_prefix("http://") {
        (false, rest, 80_u16)
    } else if let Some(rest) = url.strip_prefix("https://") {
        (true, rest, 443_u16)
    } else {
        return Err(McpError::Configuration {
            server_id: server_id.to_owned(),
            reason: format!("URL '{url}' must start with http:// or https://"),
        });
    };
    let (authority, raw_tail) = match after_scheme.find(['/', '?', '#', '\\']) {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, "/"),
    };
    let path_without_frag = raw_tail.split_once('#').map_or(raw_tail, |(p, _)| p);
    let path = if path_without_frag.is_empty() {
        "/".to_owned()
    } else if path_without_frag.starts_with('/') {
        path_without_frag.to_owned()
    } else {
        format!("/{path_without_frag}")
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(McpError::Configuration {
            server_id: server_id.to_owned(),
            reason: format!("URL '{url}' has an empty or invalid authority"),
        });
    }
    let (tls_host, port) = if authority.contains(']') || authority.starts_with('[') {
        if !authority.starts_with('[') {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!("URL '{url}' has malformed IPv6 bracket authority"),
            });
        }
        let Some(bracket_end) = authority.find(']') else {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!("URL '{url}' has unterminated IPv6 bracket"),
            });
        };
        let host_v6 = &authority[1..bracket_end];
        if host_v6.is_empty() {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!("URL '{url}' has empty IPv6 host literal"),
            });
        }
        if let Err(v6_err) = host_v6.parse::<std::net::Ipv6Addr>() {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!("URL '{url}' has invalid IPv6 host literal: {v6_err}"),
            });
        }
        let after_bracket = &authority[bracket_end + 1..];
        let parsed_port = if after_bracket.is_empty() {
            default_port
        } else if let Some(port_s) = after_bracket.strip_prefix(':') {
            parse_mcp_port_1_to_65535(server_id, url, port_s)?
        } else {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!("URL '{url}' has trailing garbage after IPv6 literal"),
            });
        };
        (host_v6.to_owned(), parsed_port)
    } else if let Some((h, port_s)) = authority.rsplit_once(':') {
        if h.is_empty() || h.contains(':') || h.contains('[') {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!("URL '{url}' has invalid host before port"),
            });
        }
        let parsed_port = parse_mcp_port_1_to_65535(server_id, url, port_s)?;
        (h.to_owned(), parsed_port)
    } else {
        if authority.contains('[') {
            return Err(McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!("URL '{url}' has invalid host"),
            });
        }
        (authority.to_owned(), default_port)
    };
    if tls_host.is_empty() {
        return Err(McpError::Configuration {
            server_id: server_id.to_owned(),
            reason: format!("URL '{url}' has an empty host"),
        });
    }
    validate_mcp_endpoint_ssrf(server_id, url, &tls_host, allow_loopback)?;
    let connect_addr = if tls_host.contains(':') {
        format!("[{tls_host}]:{port}")
    } else {
        format!("{tls_host}:{port}")
    };
    Ok((is_tls, tls_host, connect_addr, authority.to_owned(), path))
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_mcp_port_1_to_65535(server_id: &str, url: &str, port_s: &str) -> Result<u16, McpError> {
    let port = port_s.parse::<u16>().map_err(|e| McpError::Configuration {
        server_id: server_id.to_owned(),
        reason: format!("invalid port in URL '{url}': {e}"),
    })?;
    if port == 0 {
        return Err(McpError::Configuration {
            server_id: server_id.to_owned(),
            reason: format!("port in URL '{url}' must be in 1..=65535"),
        });
    }
    Ok(port)
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_mcp_endpoint_ssrf(
    server_id: &str,
    url: &str,
    host: &str,
    allow_loopback: bool,
) -> Result<(), McpError> {
    let lower = host.trim().trim_end_matches('.').to_ascii_lowercase();
    let is_literal_loopback = lower == "127.0.0.1" || lower == "::1" || lower == "localhost";
    if (!allow_loopback || !is_literal_loopback) && flm_config::is_ssrf_blocked_hostname(host) {
        return Err(McpError::Configuration {
            server_id: server_id.to_owned(),
            reason: format!("SSRF protection blocked MCP URL '{url}' hostname '{host}'"),
        });
    }
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(host)
        && flm_config::ssrf::is_ssrf_blocked_ip_with_options(&ip, allow_loopback)
    {
        return Err(McpError::Configuration {
            server_id: server_id.to_owned(),
            reason: format!("SSRF protection blocked MCP URL '{url}' IP '{ip}'"),
        });
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_jsonrpc_body(raw_body: &str) -> String {
    let trimmed = raw_body.trim();
    if trimmed.starts_with('{') {
        return trimmed.to_owned();
    }
    let mut sse_data_lines = Vec::new();
    for line in trimmed.lines() {
        if let Some(rest) = line.strip_prefix("data:") {
            let data = rest.trim();
            if !data.is_empty() && data != "[DONE]" {
                sse_data_lines.push(data);
            }
        } else if line.trim_start().starts_with('{') && line.trim_end().ends_with('}') {
            return line.trim().to_owned();
        }
    }
    if let Some(last) = sse_data_lines.last() {
        (*last).to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl McpServerTransport for HttpJsonRpcMcpTransport {
    fn server_id(&self) -> &str {
        &self.server_id
    }

    fn describe(&self) -> TransportDescription {
        TransportDescription::new(TransportKind::StreamableHttp, self.url.clone())
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        Box::pin(async move {
            self.ensure_initialized().await?;
            let params = serde_json::to_value(ToolsListParams { cursor: None }).map_err(|e| {
                McpError::ProtocolError {
                    server_id: self.server_id.clone(),
                    reason: e.to_string(),
                }
            })?;
            let val = self
                .send_rpc_request(METHOD_TOOLS_LIST, Some(params))
                .await?;
            match serde_json::from_value::<ToolsListResult>(val.clone()) {
                Ok(page) => Ok(page.tools),
                Err(page_err) => match serde_json::from_value::<Vec<McpToolSpec>>(val) {
                    Ok(specs) => Ok(specs),
                    Err(specs_err) => Err(McpError::ProtocolError {
                        server_id: self.server_id.clone(),
                        reason: format!(
                            "unable to decode tools/list result as ToolsListResult ({page_err}) or Vec<McpToolSpec> ({specs_err})"
                        ),
                    }),
                },
            }
        })
    }

    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> McpTransportFuture<'a, ToolsCallResult> {
        Box::pin(async move {
            self.ensure_initialized().await?;
            let params = serde_json::to_value(ToolsCallParams {
                name: tool_name.to_owned(),
                arguments: Some(arguments.clone()),
            })
            .map_err(|e| McpError::ProtocolError {
                server_id: self.server_id.clone(),
                reason: e.to_string(),
            })?;
            let val = self
                .send_rpc_request(METHOD_TOOLS_CALL, Some(params))
                .await?;
            let has_mcp_result_shape = val.as_object().is_some_and(|obj| {
                obj.contains_key("content")
                    || obj.contains_key("structuredContent")
                    || obj.contains_key("isError")
            });
            if has_mcp_result_shape
                && let Ok(res) = serde_json::from_value::<ToolsCallResult>(val.clone())
            {
                return Ok(res);
            }
            let rendered = match &val {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            Ok(ToolsCallResult {
                content: vec![McpContent::text(rendered)],
                is_error: false,
                structured_content: Some(val),
            })
        })
    }
}

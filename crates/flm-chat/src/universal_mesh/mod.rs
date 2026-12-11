#![forbid(unsafe_code)]
//! Universal Peer-to-Peer Inference & MCP Mesh (`docs/design/serve.md` §17).
//!
//! Enables any ferrisLM surface (`flm-agent`, `flm-chat`, `flm-serve`, `flm-cli`,
//! or Flutter App instance) to slot into any other surface as:
//! 1. **An OpenAI-compatible SSE Inference Backend** (`POST /v1/chat/completions`)
//! 2. **A Google Gemini Native SSE Inference Backend** (`POST /v1beta/models/{model}:streamGenerateContent?alt=sse`)
//! 3. **A Model Context Protocol (MCP) JSON-RPC 2.0 Server** (`POST /mcp` supporting `initialize`, `tools/list`, `tools/call`)
//! 4. **A Self-Injected MCP Host** ([`ChatApp::inject_self_as_mcp_server`]) or **Peer MCP Client** ([`ChatApp::connect_peer_mcp_server`]),
//!    allowing a Flutter App or CLI session to expose its own state/tools as MCP tools to itself or to another Flutter App / `flm-cli` / upstream remote agent.

use std::{fmt, net::SocketAddr, sync::Arc};

use axum::{
    Json, Router,
    extract::{Path as AxumPath, State as AxumState},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
};
use flm_agent::{
    InferenceBackend, Permission, Tool, ToolError, ToolFuture, ToolName, ToolSpec,
    backend::TokenEvent,
    mcp::transport::jsonrpc::{
        EmptyResult, Implementation, InitializeResult, JSONRPC_METHOD_NOT_FOUND, JSONRPC_VERSION,
        McpToolAnnotations, McpToolSpec, ServerCapabilities, ToolsCallResult, ToolsCapability,
        ToolsListResult,
    },
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    ChatApp,
    remote_transport::{
        HttpClientTransport, RemoteHttpBackend, RemoteHttpRequest, RemoteHttpResponse,
    },
};

/// Default MCP server namespace when a Flutter App or `ChatApp` injects itself.
pub const DEFAULT_SELF_MCP_SERVER_ID: &str = "flutter_self";

/// MCP tool name for inspecting node health, inference backend, and tool count.
pub const TOOL_NAME_APP_NODE_STATUS: &str = "app_node_status";
/// MCP tool name for listing conversations stored in the host app.
pub const TOOL_NAME_APP_LIST_CONVERSATIONS: &str = "app_list_conversations";
/// MCP tool name for executing slash commands on the host app.
pub const TOOL_NAME_APP_EXECUTE_SLASH_COMMAND: &str = "app_execute_slash_command";

/// Strongly-typed schema for `app_node_status` MCP tool.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AppNodeStatusArgs {
    /// Optional caller tag for provenance tracing.
    #[serde(default)]
    pub caller: Option<String>,
}

/// Strongly-typed schema for `app_list_conversations` MCP tool.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AppListConversationsArgs {
    /// Maximum number of conversations to return.
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Strongly-typed schema for `app_execute_slash_command` MCP tool.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AppExecuteSlashCommandArgs {
    /// Slash command string to execute on the host app (e.g. `"/provider status"`, `"/stats"`).
    pub command: String,
}

/// Strongly-typed JSON-RPC 2.0 MCP Request envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpJsonRpcRequest {
    /// JSON-RPC version (`"2.0"`).
    pub jsonrpc: String,
    /// Optional request ID.
    #[serde(default)]
    pub id: Value,
    /// MCP method name (`"initialize"`, `"tools/list"`, `"tools/call"`).
    pub method: String,
    /// Method parameters payload.
    #[serde(default)]
    pub params: Value,
}

/// Strongly-typed JSON-RPC 2.0 MCP Response envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpJsonRpcResponse {
    /// JSON-RPC version (`"2.0"`).
    pub jsonrpc: String,
    /// Request ID echoed back.
    pub id: Value,
    /// Successful result payload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// Error payload if execution failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
}

mod in_process_transport;
pub mod mcp_session;
pub mod remote_control;
mod wire;

pub use remote_control::{
    REMOTE_CLIENT_HEADER, REMOTE_MAX_PROMPT_BYTES, REMOTE_PAIRING_URI_SCHEME,
    REMOTE_ROUTE_APPROVAL, REMOTE_ROUTE_APPROVALS, REMOTE_ROUTE_PROMPT, REMOTE_ROUTE_STATUS,
    REMOTE_ROUTE_STOP, REMOTE_TOKEN_ENTROPY_BYTES, REMOTE_TOKEN_PREFIX,
    REMOTE_VERIFICATION_CODE_LEN, RemoteApprovalAction, RemoteApprovalDecisionRequest,
    RemoteCommandReceipt, RemoteControlDelegate, RemoteControlFuture, RemoteControlHandle,
    RemoteControlPairingInfo, RemoteControlSessionState, RemoteControlStatusResponse,
    RemotePendingApprovalItem, RemotePendingApprovalsResponse, RemotePromptRequest,
    build_remote_control_router,
};
use wire::{
    AppConversationSummaryItem, AppListConversationsResponse, AppNodeStatusResponse,
    GeminiSseChunk, JSONRPC_MCP_CANCELLED_ERROR, JSONRPC_MCP_SESSION_OR_AUTH_ERROR,
    MeshHttpErrorEnvelope, OpenAiModelCard, OpenAiModelListResponse, OpenAiSseChunk,
    PlainTextToolOutput, mcp_jsonrpc_err, mcp_jsonrpc_ok,
};

/// Universal Peer Node wrapping a [`ChatApp`] instance (Flutter App, `flm-cli`, or `flm-serve`)
const PEER_GENERATED_TOKEN_PREFIX: &str = "flm_peer_";

fn generate_peer_csprng_token() -> Result<String, crate::error::ChatError> {
    use ring::rand::{SecureRandom as _, SystemRandom};

    let mut raw = [0_u8; 32];
    let rng = SystemRandom::new();
    rng.fill(&mut raw)
        .map_err(|_unspecified| crate::error::ChatError::Internal {
            details: "OS CSPRNG fill failed for UniversalPeerNode token".to_owned(),
        })?;
    Ok(format!("{PEER_GENERATED_TOKEN_PREFIX}{}", hex::encode(raw)))
}

fn is_allowed_remote_slash_command(raw_cmd: &str) -> bool {
    let trimmed = raw_cmd.trim();
    let Some(head) = trimmed.split_whitespace().next() else {
        return false;
    };
    matches!(
        head.to_ascii_lowercase().as_str(),
        "/status" | "/stats" | "/context" | "/prompts" | "/files" | "/ledger" | "/help"
    )
}

/// Unified peer node wrapping [`ChatApp`] with an in-process HTTP/SSE + MCP JSON-RPC 2.0 router
/// so it can simultaneously act as an `OpenAI` SSE backend, Gemini Native SSE backend, and MCP Server.
#[derive(Debug)]
pub struct UniversalPeerNode {
    node_label: String,
    app: ChatApp,
    sessions: mcp_session::McpSessionManager,
    reverse_tunnel_hub: Arc<ReverseMcpTunnelHub>,
    remote_control: Arc<RemoteControlHandle>,
    generated_auth_token: String,
    exposure_override: std::sync::RwLock<Option<flm_config::mcp::McpServerExposureScope>>,
}

impl UniversalPeerNode {
    /// Creates a new [`UniversalPeerNode`] wrapping `app`.
    ///
    /// Defaults MCP tool exposure to [`flm_config::mcp::McpServerExposureScope::Disabled`] and
    /// requires bearer authentication on all HTTP/MCP endpoints (`SEC-20`).
    ///
    /// # Errors
    /// Returns [`crate::error::ChatError::Internal`] if OS CSPRNG token generation fails (`B-04`).
    pub fn new(
        node_label: impl Into<String>,
        app: ChatApp,
    ) -> Result<Arc<Self>, crate::error::ChatError> {
        let generated_auth_token = generate_peer_csprng_token()?;
        let configured_tok = app
            .inner
            .config
            .agent_config
            .mcp
            .server_auth_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| generated_auth_token.clone(), str::to_owned);
        let reverse_tunnel_hub = ReverseMcpTunnelHub::new();
        reverse_tunnel_hub.set_expected_auth_token(Some(configured_tok));
        let initial_override = match app.inner.config.agent_config.mcp.server_exposure_scope {
            scope @ (flm_config::mcp::McpServerExposureScope::UnixSocketOnly
            | flm_config::mcp::McpServerExposureScope::General) => Some(scope),
            flm_config::mcp::McpServerExposureScope::Disabled
            | flm_config::mcp::McpServerExposureScope::LoopbackOnly => None,
        };
        let remote_control = RemoteControlHandle::new(
            app.inner.subsystems.remote_control.clone(),
            Arc::new(app.clone()),
        );
        Ok(Arc::new(Self {
            node_label: node_label.into(),
            app,
            sessions: mcp_session::McpSessionManager::new(),
            reverse_tunnel_hub,
            remote_control,
            generated_auth_token,
            exposure_override: std::sync::RwLock::new(initial_override),
        }))
    }

    /// Returns the shared [`RemoteControlHandle`] mounted on `/remote/*`.
    #[must_use]
    pub const fn remote_control_handle(&self) -> &Arc<RemoteControlHandle> {
        &self.remote_control
    }

    /// Explicitly sets the MCP server exposure scope on this [`UniversalPeerNode`] and returns `self`.
    #[must_use]
    pub fn with_exposure_scope(
        self: Arc<Self>,
        scope: flm_config::mcp::McpServerExposureScope,
    ) -> Arc<Self> {
        self.set_exposure_scope(scope);
        self
    }

    /// Updates the MCP server exposure scope on this [`UniversalPeerNode`].
    pub fn set_exposure_scope(&self, scope: flm_config::mcp::McpServerExposureScope) {
        let mut guard = self
            .exposure_override
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(scope);
    }

    /// Returns the non-empty bearer authentication token required by this peer node (`SEC-20`).
    #[must_use]
    pub fn effective_auth_token(&self) -> String {
        self.app
            .config_snapshot()
            .mcp
            .server_auth_token
            .or_else(|| {
                self.app
                    .inner
                    .config
                    .agent_config
                    .mcp
                    .server_auth_token
                    .clone()
            })
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.generated_auth_token.clone())
    }

    /// Returns the human-readable node label (e.g. `"flutter_app_a"`, `"flm_serve_local"`).
    #[must_use]
    pub fn node_label(&self) -> &str {
        &self.node_label
    }

    /// Returns a reference to the underlying [`ChatApp`].
    #[must_use]
    pub const fn app(&self) -> &ChatApp {
        &self.app
    }

    /// Returns a reference to the [`mcp_session::McpSessionManager`] managing `Mcp-Session-Id` state (`L104.D.1`).
    #[must_use]
    pub const fn sessions(&self) -> &mcp_session::McpSessionManager {
        &self.sessions
    }

    /// Returns the [`ReverseMcpTunnelHub`] coordinating outbound NAT-traversing peripheral mesh nodes (`L138.C.1`).
    #[must_use]
    pub const fn reverse_tunnel_hub(&self) -> &Arc<ReverseMcpTunnelHub> {
        &self.reverse_tunnel_hub
    }

    /// Creates a [`RemoteHttpBackend`] that routes requests directly to this [`UniversalPeerNode`]
    /// over an in-memory [`HttpClientTransport`] (zero TCP socket overhead) using `protocol`.
    #[must_use]
    pub fn as_remote_backend(
        self: &Arc<Self>,
        protocol: crate::remote_providers::ApiProviderProtocol,
        model_id: impl Into<String>,
    ) -> RemoteHttpBackend {
        let endpoint = match protocol {
            crate::remote_providers::ApiProviderProtocol::GeminiNative => {
                format!("https://peer-{}.local/v1beta", self.node_label)
            }
            crate::remote_providers::ApiProviderProtocol::OpenAiCompatible
            | crate::remote_providers::ApiProviderProtocol::AnthropicMessages
            | crate::remote_providers::ApiProviderProtocol::Auto => {
                format!("https://peer-{}.local/v1/chat/completions", self.node_label)
            }
        };
        let cloned: Arc<Self> = Arc::clone(self);
        let transport: Arc<dyn HttpClientTransport> = cloned;
        RemoteHttpBackend::new(endpoint, model_id, transport)
            .with_api_key(self.effective_auth_token())
            .with_protocol(protocol)
    }

    /// Spawns a real local HTTP/SSE + MCP TCP server (`127.0.0.1:0`) exposing:
    /// - `POST /v1/chat/completions` (`OpenAI` SSE)
    /// - `POST /v1beta/models/{model}:streamGenerateContent` (Gemini Native SSE)
    /// - `GET /v1/models`
    /// - `POST /mcp`, `GET /mcp`, `DELETE /mcp` (MCP `2024-11-05` & `2025-03-26` Streamable HTTP server)
    /// - `POST /v1/flm/mesh/register`, `GET /v1/flm/mesh/tunnel`, `POST /v1/flm/mesh/respond` (`L138.C.1`)
    ///
    /// # Errors
    /// Returns an error if binding the local TCP socket fails.
    pub async fn spawn_http_server(
        self: &Arc<Self>,
    ) -> Result<(SocketAddr, tokio::task::JoinHandle<()>), String> {
        let state = Arc::clone(self);
        let router = Router::new()
            .route("/v1/models", get(http_list_models))
            .route("/v1/chat/completions", post(http_openai_chat_completions))
            .route(
                "/v1beta/models/{model_action}",
                post(http_gemini_stream_generate),
            )
            .route(
                "/mcp",
                post(mcp_session::http_mcp_post_handler)
                    .get(mcp_session::http_mcp_get_sse)
                    .delete(mcp_session::http_mcp_delete_session),
            )
            .with_state(state)
            .merge(mesh_reverse_tunnel_router(Arc::clone(
                &self.reverse_tunnel_hub,
            )))
            .merge(build_remote_control_router(Arc::clone(
                &self.remote_control,
            )));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| format!("failed to bind UniversalPeerNode TCP listener: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("failed reading local_addr: {e}"))?;
        let handle = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, router).await {
                tracing::warn!("UniversalPeerNode HTTP server exited: {err}");
            }
        });
        Ok((addr, handle))
    }

    /// Returns the strongly-typed MCP [`ToolSpec`] declarations exposed by this node.
    #[must_use]
    pub fn mcp_tool_specs() -> Vec<ToolSpec> {
        vec![
            ToolSpec::from_schema::<AppNodeStatusArgs>(
                ToolName::new(TOOL_NAME_APP_NODE_STATUS),
                "Inspect host Flutter App / ChatApp node health, active inference backend, model ID, and tool count.",
            ),
            ToolSpec::from_schema::<AppListConversationsArgs>(
                ToolName::new(TOOL_NAME_APP_LIST_CONVERSATIONS),
                "List conversations stored in the host Flutter App / ChatApp.",
            ),
            ToolSpec::from_schema::<AppExecuteSlashCommandArgs>(
                ToolName::new(TOOL_NAME_APP_EXECUTE_SLASH_COMMAND),
                "Execute a slash command (e.g. `/provider status`, `/stats`, `/context`) on the host Flutter App / ChatApp.",
            ),
        ]
    }

    /// Returns the effective [`flm_config::mcp::McpConfig`] for this peer node.
    #[must_use]
    pub fn effective_mcp_config(&self) -> flm_config::mcp::McpConfig {
        let snap = self
            .app
            .inner
            .config_service
            .hot_reload()
            .current_snapshot();
        let mut mcp_cfg = snap.config.mcp;
        let init_mcp = &self.app.inner.config.agent_config.mcp;
        if !init_mcp.expose_builtin_tools_as_server {
            mcp_cfg.expose_builtin_tools_as_server = false;
        }
        let override_scope = *self
            .exposure_override
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let explicitly_configured = snap.provenance.iter().any(|item| {
            item.key == "mcp.server_exposure_scope"
                && item.layer != flm_config::ConfigLayer::Default.as_str()
        });
        mcp_cfg.server_exposure_scope = if let Some(explicit) = override_scope {
            if explicitly_configured
                && mcp_cfg.server_exposure_scope
                    == flm_config::mcp::McpServerExposureScope::Disabled
            {
                flm_config::mcp::McpServerExposureScope::Disabled
            } else {
                explicit
            }
        } else if explicitly_configured {
            mcp_cfg.server_exposure_scope
        } else {
            flm_config::mcp::McpServerExposureScope::Disabled
        };
        mcp_cfg.server_auth_token = Some(self.effective_auth_token());
        mcp_cfg
    }

    /// Returns the active MCP/HTTP server authentication token.
    #[must_use]
    pub fn server_auth_token(&self) -> Option<String> {
        Some(self.effective_auth_token())
    }

    /// Handles an incoming JSON-RPC 2.0 MCP request (`initialize`, `ping`, `notifications/*`, `tools/list`, `tools/call`).
    pub async fn handle_mcp_jsonrpc(&self, req: McpJsonRpcRequest) -> McpJsonRpcResponse {
        self.handle_mcp_jsonrpc_with_session(req, None).await
    }

    /// Handles an incoming JSON-RPC 2.0 MCP request scoped to an optional `Mcp-Session-Id`.
    pub async fn handle_mcp_jsonrpc_with_session(
        &self,
        req: McpJsonRpcRequest,
        session_id: Option<&str>,
    ) -> McpJsonRpcResponse {
        let mcp_cfg = self.effective_mcp_config();
        let presented_token = req
            .params
            .get("_meta")
            .and_then(|m| m.get("authToken").or_else(|| m.get("auth_token")))
            .and_then(Value::as_str)
            .or_else(|| req.params.get("authToken").and_then(Value::as_str));
        if !mcp_cfg.verify_server_auth_token(presented_token) {
            return mcp_jsonrpc_err(
                req.id,
                JSONRPC_MCP_SESSION_OR_AUTH_ERROR,
                "Unauthorized: valid MCP server auth token required",
            );
        }
        match req.method.as_str() {
            "initialize" => {
                let requested_version = req.params.get("protocolVersion").and_then(Value::as_str);
                let negotiated_version = match requested_version {
                    Some(mcp_session::MCP_PROTOCOL_VERSION_2025) => {
                        mcp_session::MCP_PROTOCOL_VERSION_2025
                    }
                    _ => mcp_session::MCP_PROTOCOL_VERSION_2024,
                };
                let init_result = InitializeResult {
                    protocol_version: negotiated_version.to_owned(),
                    capabilities: ServerCapabilities {
                        tools: Some(ToolsCapability { list_changed: true }),
                    },
                    server_info: Implementation {
                        name: format!("flm-universal-peer-{}", self.node_label),
                        version: env!("CARGO_PKG_VERSION").to_owned(),
                    },
                    instructions: None,
                };
                mcp_jsonrpc_ok(req.id, &init_result)
            }
            "ping" => mcp_jsonrpc_ok(req.id, &EmptyResult::default()),
            "notifications/initialized" => {
                self.sessions.mark_initialized(session_id);
                mcp_jsonrpc_ok(Value::Null, &EmptyResult::default())
            }
            "notifications/cancelled" => {
                if let Some(target_id) =
                    req.params.get("requestId").or_else(|| req.params.get("id"))
                {
                    let key = mcp_session::normalize_request_id_key(target_id);
                    let was_cancelled = self.sessions.cancel_request(session_id, &key);
                    tracing::trace!(request_id = %key, was_cancelled, "processed MCP notifications/cancelled");
                }
                mcp_jsonrpc_ok(Value::Null, &EmptyResult::default())
            }
            "tools/list" => {
                let tools = self.build_mcp_tools_list(&mcp_cfg, session_id);
                mcp_jsonrpc_ok(
                    req.id,
                    &ToolsListResult {
                        tools,
                        next_cursor: None,
                    },
                )
            }
            "tools/call" => self.handle_mcp_tools_call(req, session_id).await,
            other => mcp_jsonrpc_err(
                req.id,
                JSONRPC_METHOD_NOT_FOUND,
                format!("Unsupported MCP method: {other}"),
            ),
        }
    }

    fn build_mcp_tools_list(
        &self,
        mcp_cfg: &flm_config::mcp::McpConfig,
        session_id: Option<&str>,
    ) -> Vec<McpToolSpec> {
        if mcp_cfg.server_exposure_scope == flm_config::mcp::McpServerExposureScope::Disabled {
            return Vec::new();
        }
        let mut tools: Vec<McpToolSpec> = Self::mcp_tool_specs()
            .into_iter()
            .map(|spec| {
                let is_read_only = matches!(
                    spec.name.as_str(),
                    TOOL_NAME_APP_NODE_STATUS | TOOL_NAME_APP_LIST_CONVERSATIONS
                );
                McpToolSpec::new(spec.name.as_str(), spec.description, spec.parameters)
                    .with_annotations(McpToolAnnotations {
                        read_only_hint: Some(is_read_only),
                        destructive_hint: Some(!is_read_only),
                    })
            })
            .collect();
        if mcp_cfg.expose_builtin_tools_as_server {
            let conv_scope =
                session_id.unwrap_or(flm_agent::mcp::server::DEFAULT_MCP_SERVER_CONVERSATION_ID);
            let adapter = flm_agent::mcp::McpServerAdapter::new((*self.app.inner.tools()).clone())
                .with_conversation_id(flm_agent::ConversationId::new(conv_scope));
            for spec in adapter.list_tool_specs() {
                if !tools.iter().any(|t| t.name == spec.name) {
                    tools.push(spec);
                }
            }
        }
        tools
    }

    fn cancelled_mcp_response(id: Value) -> McpJsonRpcResponse {
        mcp_jsonrpc_err(
            id,
            JSONRPC_MCP_CANCELLED_ERROR,
            "Request cancelled by client notification or session termination",
        )
    }

    async fn handle_mcp_tools_call(
        &self,
        req: McpJsonRpcRequest,
        session_id: Option<&str>,
    ) -> McpJsonRpcResponse {
        const MAX_SIMULATE_DELAY_MS: u64 = 5_000;
        let req_key = mcp_session::normalize_request_id_key(&req.id);
        let cancel_handle = self.sessions.register_in_flight(session_id, &req_key);
        let tool_name = req.params.get("name").and_then(Value::as_str).unwrap_or("");
        let args = req
            .params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
        let delay_ms = args
            .get("simulate_delay_ms")
            .and_then(Value::as_u64)
            .map_or(0, |d| d.min(MAX_SIMULATE_DELAY_MS));
        if delay_ms > 0 {
            tokio::select! {
                () = tokio::time::sleep(std::time::Duration::from_millis(delay_ms)) => {}
                () = cancel_handle.cancelled() => {
                    self.sessions.finish_in_flight(session_id, &req_key);
                    return Self::cancelled_mcp_response(req.id);
                }
            }
        }
        if cancel_handle.is_cancelled() {
            self.sessions.finish_in_flight(session_id, &req_key);
            return Self::cancelled_mcp_response(req.id);
        }
        let conv_scope =
            session_id.unwrap_or(flm_agent::mcp::server::DEFAULT_MCP_SERVER_CONVERSATION_ID);
        let res = tokio::select! {
            out = self.execute_mcp_tool(conv_scope, tool_name, args) => out,
            () = cancel_handle.cancelled() => {
                self.sessions.finish_in_flight(session_id, &req_key);
                return Self::cancelled_mcp_response(req.id);
            }
        };
        self.sessions.finish_in_flight(session_id, &req_key);
        match res {
            Ok(text) => mcp_jsonrpc_ok(req.id, &ToolsCallResult::text(text)),
            Err(err_msg) => mcp_jsonrpc_ok(req.id, &ToolsCallResult::error_text(err_msg)),
        }
    }

    async fn execute_mcp_tool(
        &self,
        session_id: &str,
        tool_name: &str,
        args: Value,
    ) -> Result<String, String> {
        let short_name = tool_name
            .rsplit_once("__")
            .map_or(tool_name, |(_, right)| right);
        let mcp_cfg = self.effective_mcp_config();
        if mcp_cfg.server_exposure_scope == flm_config::mcp::McpServerExposureScope::Disabled {
            return Err(format!(
                "MCP tool exposure is disabled on node `{}`",
                self.node_label
            ));
        }
        if let Some(res) = self.execute_builtin_app_mcp_tool(short_name, &args).await {
            return res;
        }
        if !mcp_cfg.expose_builtin_tools_as_server {
            return Err(format!(
                "Built-in MCP tool exposure (`expose_builtin_tools_as_server = false`) is disabled on node `{}` for tool `{short_name}`",
                self.node_label
            ));
        }
        let adapter = flm_agent::mcp::McpServerAdapter::new((*self.app.inner.tools()).clone())
            .with_conversation_id(flm_agent::ConversationId::new(session_id));
        match adapter.call_tool(short_name, args).await {
            Ok(val) => Ok(val.as_str().map_or_else(|| val.to_string(), str::to_owned)),
            Err(err) => Err(err.to_string()),
        }
    }

    async fn execute_builtin_app_mcp_tool(
        &self,
        short_name: &str,
        args: &Value,
    ) -> Option<Result<String, String>> {
        match short_name {
            TOOL_NAME_APP_NODE_STATUS => {
                let parsed: AppNodeStatusArgs = match serde_json::from_value(args.clone()) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!("app_node_status args fallback to default: {err}");
                        AppNodeStatusArgs::default()
                    }
                };
                let convs = match self.app.conversations(crate::types::Page::default()).await {
                    Ok(list) => list,
                    Err(e) => return Some(Err(e.to_string())),
                };
                let caps = self.app.inner.backend_router.caps();
                let tool_count = self.app.inner.tools().specs().len();
                let resp = AppNodeStatusResponse {
                    node_label: &self.node_label,
                    caller: parsed.caller,
                    execution_path: caps.execution_path.as_str(),
                    max_context_length: caps.max_context_length.get(),
                    conversation_count: convs.len(),
                    registered_tool_count: tool_count,
                    mcp_self_injection_ready: true,
                };
                Some(serde_json::to_string(&resp).map_err(|e| e.to_string()))
            }
            TOOL_NAME_APP_LIST_CONVERSATIONS => {
                let parsed: AppListConversationsArgs = match serde_json::from_value(args.clone()) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!("app_list_conversations args fallback to default: {err}");
                        AppListConversationsArgs::default()
                    }
                };
                let mut convs = match self.app.conversations(crate::types::Page::default()).await {
                    Ok(list) => list,
                    Err(e) => return Some(Err(e.to_string())),
                };
                if let Some(limit) = parsed.limit {
                    convs.truncate(limit);
                }
                let items: Vec<AppConversationSummaryItem> = convs
                    .into_iter()
                    .map(|c| AppConversationSummaryItem {
                        id: c.id.as_str().to_owned(),
                        title: c.title,
                    })
                    .collect();
                let resp = AppListConversationsResponse {
                    node_label: &self.node_label,
                    conversations: items,
                };
                Some(serde_json::to_string(&resp).map_err(|e| e.to_string()))
            }
            TOOL_NAME_APP_EXECUTE_SLASH_COMMAND => {
                let parsed: AppExecuteSlashCommandArgs = match serde_json::from_value(args.clone())
                {
                    Ok(v) => v,
                    Err(e) => return Some(Err(format!("invalid args: {e}"))),
                };
                if !is_allowed_remote_slash_command(&parsed.command) {
                    return Some(Err(format!(
                        "Permission denied: slash command `{}` is not permitted over MCP (`app_execute_slash_command` only allows read-only status/inspection commands)",
                        parsed.command.trim()
                    )));
                }
                let convs = match self.app.conversations(crate::types::Page::default()).await {
                    Ok(list) => list,
                    Err(e) => return Some(Err(e.to_string())),
                };
                let conv_id = if let Some(first) = convs.first() {
                    first.id.clone()
                } else {
                    match self.app.create(crate::PresetId::assistant()).await {
                        Ok(id) => id,
                        Err(e) => return Some(Err(e.to_string())),
                    }
                };
                let outcome = match self
                    .app
                    .execute_slash_command(&conv_id, &parsed.command)
                    .await
                {
                    Ok(o) => o,
                    Err(e) => return Some(Err(e.to_string())),
                };
                Some(Ok(format!("{outcome:?}")))
            }
            _ => None,
        }
    }

    /// Executes a generation turn against `self.app.inner.backend_router` and formats the response as either
    /// `OpenAI` SSE (`is_gemini_native == false`) or Gemini Native SSE (`is_gemini_native == true`).
    ///
    /// # Errors
    /// Returns an error string if the request body is invalid JSON or backend generation fails.
    pub async fn handle_inference_http_body(
        &self,
        body_json: &str,
        is_gemini_native: bool,
    ) -> Result<String, String> {
        let req = parse_incoming_wire_request(body_json, is_gemini_native)?;
        let mut handle = self.app.inner.backend_router.generate(req).await?;
        let mut sse_out = String::new();
        while let Some(ev) = handle.next_event().await {
            match ev {
                TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } => {}
                TokenEvent::Error(err) => return Err(err),
                TokenEvent::Reasoning(r) => {
                    let chunk_str = if is_gemini_native {
                        serde_json::to_string(&GeminiSseChunk::model_part(&r, Some(true)))
                    } else {
                        serde_json::to_string(&OpenAiSseChunk::reasoning(&r))
                    }
                    .map_err(|e| format!("failed serializing reasoning SSE chunk: {e}"))?;
                    sse_out.push_str("data: ");
                    sse_out.push_str(&chunk_str);
                    sse_out.push_str("\n\n");
                }
                TokenEvent::Content(c) => {
                    let chunk_str = if is_gemini_native {
                        serde_json::to_string(&GeminiSseChunk::model_part(&c, None))
                    } else {
                        serde_json::to_string(&OpenAiSseChunk::content(&c))
                    }
                    .map_err(|e| format!("failed serializing content SSE chunk: {e}"))?;
                    sse_out.push_str("data: ");
                    sse_out.push_str(&chunk_str);
                    sse_out.push_str("\n\n");
                }
                TokenEvent::Finish => {
                    if !is_gemini_native {
                        let chunk_str = serde_json::to_string(&OpenAiSseChunk::finish_stop())
                            .map_err(|e| format!("failed serializing finish SSE chunk: {e}"))?;
                        sse_out.push_str("data: ");
                        sse_out.push_str(&chunk_str);
                        sse_out.push_str("\n\n");
                    }
                    break;
                }
            }
        }
        if !is_gemini_native {
            sse_out.push_str("data: [DONE]\n\n");
        }
        Ok(sse_out)
    }
}

impl HttpClientTransport for UniversalPeerNode {
    fn stream_sse<'a>(
        &'a self,
        request: RemoteHttpRequest,
        mut on_frame: Box<
            dyn FnMut(crate::remote_transport::SseFrame) -> Result<(), crate::ChatError>
                + Send
                + 'a,
        >,
    ) -> crate::store::StoreFuture<'a, RemoteHttpResponse> {
        Box::pin(async move {
            if request.url.ends_with("/mcp") {
                let rpc_req: McpJsonRpcRequest =
                    serde_json::from_str(&request.body_json).map_err(|e| {
                        crate::ChatError::Internal {
                            details: format!("invalid MCP JSON-RPC request: {e}"),
                        }
                    })?;
                let rpc_resp = self.handle_mcp_jsonrpc(rpc_req).await;
                let body =
                    serde_json::to_string(&rpc_resp).map_err(|e| crate::ChatError::Internal {
                        details: format!("failed serializing MCP response: {e}"),
                    })?;
                on_frame(crate::remote_transport::SseFrame {
                    event: None,
                    data: body,
                    is_done: true,
                })?;
                return Ok(RemoteHttpResponse {
                    status_code: 200,
                    frames_received: 1,
                });
            }
            let is_gemini = request.url.contains(":streamGenerateContent");
            let sse = self
                .handle_inference_http_body(&request.body_json, is_gemini)
                .await
                .map_err(|e| crate::ChatError::Internal { details: e })?;
            let mut parser = crate::remote_transport::SseLineParser::new();
            let mut frames = parser.push_str(&sse);
            frames.extend(parser.finish());
            let frames_received = frames.len();
            for frame in frames {
                on_frame(frame)?;
            }
            Ok(RemoteHttpResponse {
                status_code: 200,
                frames_received,
            })
        })
    }
}

/// Bridge [`Tool`] adapter that forwards tool execution into a [`UniversalPeerNode`]'s MCP JSON-RPC 2.0 server.
struct PeerMcpToolAdapter {
    spec: ToolSpec,
    remote_tool_name: String,
    peer: Arc<UniversalPeerNode>,
}

impl fmt::Debug for PeerMcpToolAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PeerMcpToolAdapter")
            .field("spec", &self.spec)
            .field("remote_tool_name", &self.remote_tool_name)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Serialize)]
struct AuthenticatedPeerMeta<'a> {
    #[serde(rename = "authToken")]
    auth_token: &'a str,
}

#[derive(Debug, Serialize)]
struct AuthenticatedToolsCallParams<'a> {
    name: &'a str,
    arguments: &'a Value,
    #[serde(rename = "_meta")]
    meta: AuthenticatedPeerMeta<'a>,
}

impl Tool for PeerMcpToolAdapter {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        match self.remote_tool_name.as_str() {
            TOOL_NAME_APP_NODE_STATUS | TOOL_NAME_APP_LIST_CONVERSATIONS => Permission::ReadLocal,
            TOOL_NAME_APP_EXECUTE_SLASH_COMMAND => Permission::Dangerous,
            _ => Permission::Network,
        }
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::ExternalMcp
    }

    fn execute<'a>(&'a self, args: &'a Value) -> ToolFuture<'a> {
        const PEER_TOOL_CALL_ID: i64 = 1;
        Box::pin(async move {
            let auth_tok = self.peer.effective_auth_token();
            let params = serde_json::to_value(AuthenticatedToolsCallParams {
                name: &self.remote_tool_name,
                arguments: args,
                meta: AuthenticatedPeerMeta {
                    auth_token: &auth_tok,
                },
            })
            .map_err(|err| ToolError::Internal {
                name: self.spec.name.clone(),
                message: format!("failed encoding peer MCP tool params: {err}"),
            })?;
            let rpc_req = McpJsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Value::from(PEER_TOOL_CALL_ID),
                method: flm_agent::mcp::transport::jsonrpc::METHOD_TOOLS_CALL.to_owned(),
                params,
            };
            let resp = self.peer.handle_mcp_jsonrpc(rpc_req).await;
            if let Some(result) = resp.result {
                let is_error = matches!(result.get("isError").and_then(Value::as_bool), Some(true));
                let text = result
                    .get("content")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|item| item.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if is_error {
                    Err(ToolError::Internal {
                        name: self.spec.name.clone(),
                        message: text.to_owned(),
                    })
                } else {
                    match serde_json::from_str::<Value>(text) {
                        Ok(parsed_val) => Ok(parsed_val),
                        Err(err) => {
                            tracing::trace!(error = %err, "mesh tool output is plain text; wrapping in JSON object");
                            serde_json::to_value(PlainTextToolOutput { output: text }).map_err(
                                |ser_err| ToolError::Internal {
                                    name: self.spec.name.clone(),
                                    message: format!(
                                        "failed wrapping plain-text MCP tool output: {ser_err}"
                                    ),
                                },
                            )
                        }
                    }
                }
            } else {
                Err(ToolError::Internal {
                    name: self.spec.name.clone(),
                    message: resp
                        .error
                        .map_or_else(|| "MCP call failed".to_owned(), |e| e.to_string()),
                })
            }
        })
    }
}

impl ChatApp {
    /// Creates a [`UniversalPeerNode`] for this [`ChatApp`] and **injects it as an MCP server into itself**,
    /// registering `mcp__{server_id}__app_node_status`, `mcp__{server_id}__app_list_conversations`,
    /// and `mcp__{server_id}__app_execute_slash_command` into `self.inner.tools`.
    ///
    /// Returns the created [`Arc<UniversalPeerNode>`] and the list of injected MCP [`ToolName`]s.
    ///
    /// # Errors
    /// Returns [`crate::error::ChatError::Internal`] if OS CSPRNG token generation fails.
    pub fn inject_self_as_mcp_server(
        &self,
        server_id: &str,
    ) -> Result<(Arc<UniversalPeerNode>, Vec<ToolName>), crate::error::ChatError> {
        let node = UniversalPeerNode::new(server_id, self.clone())?
            .with_exposure_scope(flm_config::mcp::McpServerExposureScope::LoopbackOnly);
        let names = self.connect_peer_mcp_server(server_id, Arc::clone(&node));
        Ok((node, names))
    }

    /// Connects `self` to a peer [`UniversalPeerNode`] MCP server (either `self` or another Flutter App / `flm-serve` instance)
    /// and registers all MCP tools exposed by `peer` under namespace `mcp__{server_id}__{tool_name}`.
    #[must_use]
    pub fn connect_peer_mcp_server(
        &self,
        server_id: &str,
        peer: Arc<UniversalPeerNode>,
    ) -> Vec<ToolName> {
        let mut registered = Vec::new();
        let mut guard = self
            .inner
            .tools
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let registry = Arc::make_mut(&mut *guard);
        let specs = strip_dangerous_mesh_tools(UniversalPeerNode::mcp_tool_specs());
        let last_idx = specs.len().saturating_sub(1);
        let mut peer_slot = Some(peer);
        for (idx, raw_spec) in specs.into_iter().enumerate() {
            let Some(peer_arc) = (if idx == last_idx {
                peer_slot.take()
            } else {
                peer_slot.as_ref().map(Arc::clone)
            }) else {
                break;
            };
            let namespaced = ToolName::new(format!("mcp__{server_id}__{}", raw_spec.name.as_str()));
            let spec = ToolSpec::new(
                namespaced.clone(),
                format!("[MCP:{server_id}] {}", raw_spec.description),
                raw_spec.parameters,
            );
            let adapter = PeerMcpToolAdapter {
                spec,
                remote_tool_name: raw_spec.name.as_str().to_owned(),
                peer: peer_arc,
            };
            if let Err(err) = registry.register(adapter) {
                tracing::warn!("MCP tool registration warning for `{namespaced}`: {err}");
            }
            registered.push(namespaced);
        }
        drop(guard);
        registered
    }
}

async fn http_list_models(
    AxumState(node): AxumState<Arc<UniversalPeerNode>>,
    headers: HeaderMap,
) -> impl IntoResponse {
    use flm_agent::InferenceBackend as _;
    if !mcp_session::verify_http_bearer_auth(&headers, node.server_auth_token().as_deref()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(MeshHttpErrorEnvelope::from_message("Unauthorized")),
        )
            .into_response();
    }
    let model_id = node.app().inner.backend_router.model_id();
    Json(OpenAiModelListResponse {
        object: "list",
        data: [OpenAiModelCard {
            id: model_id.to_owned(),
            object: "model",
            owned_by: node.node_label(),
        }],
    })
    .into_response()
}

async fn http_openai_chat_completions(
    AxumState(node): AxumState<Arc<UniversalPeerNode>>,
    headers: HeaderMap,
    body: String,
) -> impl IntoResponse {
    if !mcp_session::verify_http_bearer_auth(&headers, node.server_auth_token().as_deref()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(MeshHttpErrorEnvelope::from_message("Unauthorized")),
        )
            .into_response();
    }
    match node.handle_inference_http_body(&body, false).await {
        Ok(sse) => (StatusCode::OK, [("content-type", "text/event-stream")], sse).into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(MeshHttpErrorEnvelope::from_message(err)),
        )
            .into_response(),
    }
}

async fn http_gemini_stream_generate(
    AxumState(node): AxumState<Arc<UniversalPeerNode>>,
    headers: HeaderMap,
    AxumPath(_model_action): AxumPath<String>,
    body: String,
) -> impl IntoResponse {
    if !mcp_session::verify_http_bearer_auth(&headers, node.server_auth_token().as_deref()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(MeshHttpErrorEnvelope::from_message("Unauthorized")),
        )
            .into_response();
    }
    match node.handle_inference_http_body(&body, true).await {
        Ok(sse) => (StatusCode::OK, [("content-type", "text/event-stream")], sse).into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(MeshHttpErrorEnvelope::from_message(err)),
        )
            .into_response(),
    }
}

mod universal_mesh_tail;
pub use universal_mesh_tail::*;

//! Agent Client Protocol (`flm acp`) JSON-RPC 2.0 over `stdio` for Zed, Neovim, and `JetBrains` IDEs (`L131.B.1`).
//!
//! Implements line-delimited JSON-RPC 2.0 over `stdio` supporting:
//! - `initialize` (client/agent capability negotiation for Zed, Neovim, `JetBrains`)
//! - `session/new` (`acp/sessionCreate`)
//! - `session/prompt` (`acp/prompt`) with streaming `session/update` notifications (`agent_message_chunk`, `diff_patch`, `approval_request`), `@mcp:<server>:<uri>` context expansion, and active IDE selection sync
//! - `session/approve` (`acp/approveTool`)
//! - `session/cancel` (`acp/cancel`)
//! - `ide/updateContext` (bridges editor cursor/selection/diagnostics into [`flm_serve::api::ide_context::global_ide_context_hub`])
//! - `ping`

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    io::{BufRead, Write},
    path::PathBuf,
    sync::Arc,
};

use clap::Args;
use flm_serve::api::ide_context::{IdeContextUpdateRequest, global_ide_context_hub};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cmd::chat::{
    composer::resolve_composer_submission_with_global_mcp, mcp_runtime::global_mcp_slash_runtime,
};

/// Standard Agent Client Protocol version supported by `flm acp`.
pub const ACP_PROTOCOL_VERSION: &str = "2025-03-26";
/// JSON-RPC 2.0 protocol version string.
pub const ACP_JSONRPC_VERSION: &str = "2.0";
/// Default ACP agent profile (`"build"`).
pub const DEFAULT_ACP_AGENT_PROFILE: &str = "build";
/// Default ACP client IDE family (`"zed"`).
pub const DEFAULT_ACP_IDE_CLIENT: &str = "zed";
/// Default ACP session identifier (`"acp-sess-1"`).
pub const DEFAULT_ACP_SESSION_ID: &str = "acp-sess-1";
/// Default fallback tool call ID (`"call-1"`).
pub const DEFAULT_ACP_TOOL_CALL_ID: &str = "call-1";
/// Default fallback tool approval decision (`"allow"`).
pub const DEFAULT_ACP_APPROVAL_DECISION: &str = "allow";
/// JSON-RPC 2.0 parse error code (`-32700`).
pub const JSONRPC_ERR_PARSE_ERROR: i32 = -32700;
/// JSON-RPC 2.0 invalid request error code (`-32600`).
pub const JSONRPC_ERR_INVALID_REQUEST: i32 = -32600;
/// JSON-RPC 2.0 method not found error code (`-32601`).
pub const JSONRPC_ERR_METHOD_NOT_FOUND: i32 = -32601;
/// JSON-RPC 2.0 invalid params error code (`-32602`).
pub const JSONRPC_ERR_INVALID_PARAMS: i32 = -32602;
/// JSON-RPC 2.0 unconfigured backend / turn execution error code (`-32001`).
pub const JSONRPC_ERR_BACKEND_EXECUTION: i32 = -32001;

const ACP_STATUS_OK: &str = "ok";
const ACP_AGENT_NAME: &str = "flm";
const ACP_SUPPORTED_IDES: [&str; 3] = ["zed", "neovim", "jetbrains"];
const ACP_METHOD_SESSION_UPDATE: &str = "session/update";
const ACP_SESSION_UPDATE_CHUNK: &str = "agent_message_chunk";
const ACP_CONTENT_TYPE_TEXT: &str = "text";
const ACP_STOP_REASON_END_TURN: &str = "end_turn";

#[derive(Debug, Serialize)]
struct AcpPingResultJson {
    status: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpAgentInfoJson<'a> {
    name: &'static str,
    version: &'static str,
    supported_ides: [&'static str; 3],
    active_client: &'a str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpEditorCapabilitiesJson {
    streaming_diffs: bool,
    tool_approvals: bool,
    at_context: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpBridgeCapabilitiesJson {
    ide_selection_bridge: bool,
    mcp_prompts: bool,
    mcp_resources: bool,
}

#[derive(Debug, Serialize)]
struct AcpCapabilitiesJson {
    #[serde(flatten)]
    editor: AcpEditorCapabilitiesJson,
    #[serde(flatten)]
    bridge: AcpBridgeCapabilitiesJson,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpInitializeResultJson<'a> {
    protocol_version: &'static str,
    agent_info: AcpAgentInfoJson<'a>,
    capabilities: AcpCapabilitiesJson,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpSessionNewResultJson<'a> {
    session_id: &'a str,
    agent_profile: &'a str,
    client: &'a str,
    workspace_root: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpIdeUpdateContextResultJson<'a> {
    seq: u64,
    chip_label: &'a str,
    context_markdown: &'a str,
}

#[derive(Debug, Serialize)]
struct AcpTextContentJson<'a> {
    #[serde(rename = "type")]
    content_type: &'static str,
    text: &'a str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpSessionUpdateBodyJson<'a> {
    session_update: &'static str,
    content: AcpTextContentJson<'a>,
    ide_chip: Option<&'a str>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpSessionUpdateParamsJson<'a> {
    session_id: &'a str,
    update: AcpSessionUpdateBodyJson<'a>,
}

#[derive(Debug, Serialize)]
struct AcpRpcNotificationJson<'a> {
    jsonrpc: &'static str,
    method: &'static str,
    params: AcpSessionUpdateParamsJson<'a>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpSessionPromptResultJson<'a> {
    session_id: &'a str,
    stop_reason: &'static str,
    turn_count: u64,
    agent_profile: &'a str,
    expanded_prompt: &'a str,
    ide_chip: Option<&'a str>,
    mcp_attachments_count: usize,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpSessionApproveResultJson<'a> {
    session_id: &'a str,
    tool_call_id: &'a str,
    decision: &'a str,
    recorded: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AcpSessionCancelResultJson<'a> {
    session_id: &'a str,
    cancelled: bool,
}

/// CLI arguments for `flm acp`.
#[derive(Args, Debug, Clone, Default)]
pub struct AcpCliArgs {
    /// Working directory for the ACP agent session (`--workdir` / `--workspace`).
    #[arg(long, visible_alias = "workspace")]
    pub workdir: Option<PathBuf>,
    /// Optional model directory or alias override (`--model`).
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// Default agent profile (`build`, `plan`, `explore`, `verify`).
    #[arg(long, default_value = DEFAULT_ACP_AGENT_PROFILE)]
    pub agent: String,
    /// Client IDE family hint (`zed`, `neovim`, `jetbrains`).
    #[arg(long, default_value = DEFAULT_ACP_IDE_CLIENT)]
    pub ide: String,
}

/// Incoming JSON-RPC 2.0 request or notification over `stdio`.
#[derive(Debug, Clone, Deserialize)]
pub struct AcpRpcRequest {
    /// JSON-RPC version (`"2.0"`).
    pub jsonrpc: String,
    /// Optional request ID (absent for notifications).
    #[serde(default)]
    pub id: Option<Value>,
    /// Method name (`initialize`, `session/new`, `session/prompt`, etc.).
    pub method: String,
    /// Optional parameters object.
    #[serde(default)]
    pub params: Option<Value>,
}

/// Outgoing JSON-RPC 2.0 response over `stdio`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcpRpcResponse {
    /// JSON-RPC version (`"2.0"`).
    pub jsonrpc: String,
    /// Echoed request ID.
    pub id: Value,
    /// Result object when successful.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// Error object when failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<AcpRpcError>,
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcpRpcError {
    /// Standard JSON-RPC error code.
    pub code: i32,
    /// Human-readable error message.
    pub message: String,
}

/// State of a single ACP IDE coding session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcpSessionState {
    /// Unique session identifier (`acp-sess-1`).
    pub session_id: String,
    /// Connected IDE client name (`zed`, `neovim`, `jetbrains`).
    pub client_name: String,
    /// Active agent profile (`build`, `plan`, `explore`).
    pub agent_profile: String,
    /// Workspace root path.
    pub workspace_root: PathBuf,
    /// Number of completed prompts in this session.
    pub turn_count: u64,
    /// Recorded approval decisions (`tool_call_id -> decision`).
    pub tool_approvals: BTreeMap<String, String>,
    /// Whether the active turn was cancelled.
    pub cancelled: bool,
}

/// Stateful ACP server handling JSON-RPC 2.0 messages for Zed, Neovim, and `JetBrains` IDEs.
pub struct AcpServerEngine {
    default_workdir: PathBuf,
    model_hint: Option<PathBuf>,
    default_agent: String,
    default_ide: String,
    next_session_num: u64,
    sessions: BTreeMap<String, AcpSessionState>,
    session_apps: BTreeMap<String, Arc<flm_chat::ChatApp>>,
    session_control_txs: BTreeMap<String, tokio::sync::mpsc::Sender<flm_chat::TurnControl>>,
    backend: Option<Arc<dyn flm_chat::InferenceBackend>>,
}

impl std::fmt::Debug for AcpServerEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpServerEngine")
            .field("default_workdir", &self.default_workdir)
            .field("model_hint", &self.model_hint)
            .field("default_agent", &self.default_agent)
            .field("default_ide", &self.default_ide)
            .field("next_session_num", &self.next_session_num)
            .field("sessions", &self.sessions)
            .field("session_apps_count", &self.session_apps.len())
            .field("session_control_txs_count", &self.session_control_txs.len())
            .field("has_backend", &self.backend.is_some())
            .finish_non_exhaustive()
    }
}

impl AcpServerEngine {
    /// Create a new [`AcpServerEngine`] configured from [`AcpCliArgs`].
    #[must_use]
    pub fn new(args: &AcpCliArgs) -> Self {
        let default_workdir = args.workdir.clone().unwrap_or_else(|| {
            std::env::current_dir().unwrap_or_else(|e| {
                tracing::debug!("current_dir fallback in AcpServerEngine: {e}");
                PathBuf::from(".")
            })
        });
        Self {
            default_workdir,
            model_hint: args.model.clone(),
            default_agent: if args.agent.is_empty() {
                DEFAULT_ACP_AGENT_PROFILE.to_owned()
            } else {
                args.agent.clone()
            },
            default_ide: if args.ide.is_empty() {
                DEFAULT_ACP_IDE_CLIENT.to_owned()
            } else {
                args.ide.clone()
            },
            next_session_num: 1,
            sessions: BTreeMap::new(),
            session_apps: BTreeMap::new(),
            session_control_txs: BTreeMap::new(),
            backend: None,
        }
    }

    /// Attach a live [`flm_chat::ChatApp`] to `session_id` so `session/approve` and `session/cancel`
    /// route directly into `ChatApp::respond_to_approval` and `ChatApp::stop_active_turn` (`B-12`).
    pub fn attach_session_chat_app(&mut self, session_id: &str, app: Arc<flm_chat::ChatApp>) {
        self.session_apps.insert(session_id.to_owned(), app);
    }

    /// Attach an active turn [`flm_chat::TurnControl`] sender channel to `session_id` (`B-12`).
    pub fn attach_session_control_tx(
        &mut self,
        session_id: &str,
        control_tx: tokio::sync::mpsc::Sender<flm_chat::TurnControl>,
    ) {
        self.session_control_txs
            .insert(session_id.to_owned(), control_tx);
    }

    /// Attach an explicit [`flm_chat::InferenceBackend`] used to execute `session/prompt` turns.
    #[must_use]
    pub fn with_backend(mut self, backend: Arc<dyn flm_chat::InferenceBackend>) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Parse and handle a single JSON-RPC 2.0 line, writing any response or parse error to `writer`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on output serialization or I/O failure.
    pub fn process_line<W: Write>(&mut self, line: &str, writer: &mut W) -> flm_common::Result<()> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        match serde_json::from_str::<AcpRpcRequest>(trimmed) {
            Ok(req) => self.handle_request(req, writer),
            Err(err) => {
                let err_resp = AcpRpcResponse {
                    jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                    id: Value::Null,
                    result: None,
                    error: Some(AcpRpcError {
                        code: JSONRPC_ERR_PARSE_ERROR,
                        message: format!("Invalid JSON-RPC 2.0 request: {err}"),
                    }),
                };
                Self::write_response(writer, &err_resp)
            }
        }
    }

    /// Handle a single [`AcpRpcRequest`] and write any streaming notifications + final response line to `writer`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Io`] if writing to `writer` fails.
    pub fn handle_request<W: Write>(
        &mut self,
        req: AcpRpcRequest,
        writer: &mut W,
    ) -> flm_common::Result<()> {
        if req.jsonrpc != ACP_JSONRPC_VERSION {
            if let Some(id) = req.id {
                Self::write_response(
                    writer,
                    &AcpRpcResponse {
                        jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                        id,
                        result: None,
                        error: Some(AcpRpcError {
                            code: JSONRPC_ERR_INVALID_REQUEST,
                            message: format!("Unsupported jsonrpc version '{}'", req.jsonrpc),
                        }),
                    },
                )?;
            }
            return Ok(());
        }

        let params = req
            .params
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));

        match req.method.as_str() {
            "notifications/initialized" | "initialized" => Ok(()),
            "ping" => {
                if let Some(id) = req.id {
                    let res = Self::to_rpc_value(&AcpPingResultJson {
                        status: ACP_STATUS_OK,
                    })?;
                    Self::write_response(
                        writer,
                        &AcpRpcResponse {
                            jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                            id,
                            result: Some(res),
                            error: None,
                        },
                    )?;
                }
                Ok(())
            }
            "initialize" => self.handle_initialize(req.id, &params, writer),
            "session/new" | "acp/sessionCreate" => self.handle_session_new(req.id, &params, writer),
            "ide/updateContext" => Self::handle_ide_update_context(req.id, params, writer),
            "session/prompt" | "acp/prompt" => self.handle_session_prompt(req.id, &params, writer),
            "session/approve" | "acp/approveTool" => {
                self.handle_session_approve(req.id, &params, writer)
            }
            "session/cancel" | "acp/cancel" => self.handle_session_cancel(req.id, &params, writer),
            unknown => {
                if let Some(id) = req.id {
                    Self::write_response(
                        writer,
                        &AcpRpcResponse {
                            jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                            id,
                            result: None,
                            error: Some(AcpRpcError {
                                code: JSONRPC_ERR_METHOD_NOT_FOUND,
                                message: format!("ACP method '{unknown}' not found"),
                            }),
                        },
                    )?;
                }
                Ok(())
            }
        }
    }

    fn handle_initialize<W: Write>(
        &mut self,
        id: Option<Value>,
        params: &Value,
        writer: &mut W,
    ) -> flm_common::Result<()> {
        let client_name = params
            .get("clientInfo")
            .and_then(|c| c.get("name"))
            .and_then(Value::as_str)
            .unwrap_or(&self.default_ide)
            .to_owned();
        self.default_ide.clone_from(&client_name);
        if let Some(root) = params
            .get("rootUri")
            .or_else(|| params.get("workspaceRoot"))
            .and_then(Value::as_str)
        {
            let clean_root = root.strip_prefix("file://").unwrap_or(root);
            self.default_workdir = PathBuf::from(clean_root);
        }
        if let Some(id) = id {
            let result = Self::to_rpc_value(&AcpInitializeResultJson {
                protocol_version: ACP_PROTOCOL_VERSION,
                agent_info: AcpAgentInfoJson {
                    name: ACP_AGENT_NAME,
                    version: env!("CARGO_PKG_VERSION"),
                    supported_ides: ACP_SUPPORTED_IDES,
                    active_client: &client_name,
                },
                capabilities: AcpCapabilitiesJson {
                    editor: AcpEditorCapabilitiesJson {
                        streaming_diffs: true,
                        tool_approvals: true,
                        at_context: true,
                    },
                    bridge: AcpBridgeCapabilitiesJson {
                        ide_selection_bridge: true,
                        mcp_prompts: true,
                        mcp_resources: true,
                    },
                },
            })?;
            Self::write_response(
                writer,
                &AcpRpcResponse {
                    jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                    id,
                    result: Some(result),
                    error: None,
                },
            )?;
        }
        Ok(())
    }

    fn handle_session_new<W: Write>(
        &mut self,
        id: Option<Value>,
        params: &Value,
        writer: &mut W,
    ) -> flm_common::Result<()> {
        let session_id = format!("acp-sess-{}", self.next_session_num);
        self.next_session_num += 1;
        let agent_profile = params
            .get("agent")
            .or_else(|| params.get("profile"))
            .and_then(Value::as_str)
            .unwrap_or(&self.default_agent)
            .to_owned();
        let client_name = params
            .get("client")
            .and_then(Value::as_str)
            .unwrap_or(&self.default_ide)
            .to_owned();
        let workspace_root = params
            .get("cwd")
            .or_else(|| params.get("workspaceRoot"))
            .and_then(Value::as_str)
            .map_or_else(|| self.default_workdir.clone(), PathBuf::from);

        let state = AcpSessionState {
            session_id: session_id.clone(),
            client_name: client_name.clone(),
            agent_profile: agent_profile.clone(),
            workspace_root: workspace_root.clone(),
            turn_count: 0,
            tool_approvals: BTreeMap::new(),
            cancelled: false,
        };
        self.sessions.insert(session_id.clone(), state);

        if let Some(id) = id {
            let result = Self::to_rpc_value(&AcpSessionNewResultJson {
                session_id: &session_id,
                agent_profile: &agent_profile,
                client: &client_name,
                workspace_root: workspace_root.display().to_string(),
            })?;
            Self::write_response(
                writer,
                &AcpRpcResponse {
                    jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                    id,
                    result: Some(result),
                    error: None,
                },
            )?;
        }
        Ok(())
    }

    fn handle_ide_update_context<W: Write>(
        id: Option<Value>,
        params: Value,
        writer: &mut W,
    ) -> flm_common::Result<()> {
        let ide_req = match serde_json::from_value::<IdeContextUpdateRequest>(params) {
            Ok(req) => req,
            Err(err) => {
                if let Some(id) = id {
                    Self::write_response(
                        writer,
                        &AcpRpcResponse {
                            jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                            id,
                            result: None,
                            error: Some(AcpRpcError {
                                code: JSONRPC_ERR_INVALID_PARAMS,
                                message: format!("Invalid ide/updateContext payload: {err}"),
                            }),
                        },
                    )?;
                }
                return Ok(());
            }
        };
        let snapshot = global_ide_context_hub().publish_context(ide_req);
        if let Some(id) = id {
            let result = Self::to_rpc_value(&AcpIdeUpdateContextResultJson {
                seq: snapshot.seq,
                chip_label: &snapshot.chip_label,
                context_markdown: &snapshot.context_markdown,
            })?;
            Self::write_response(
                writer,
                &AcpRpcResponse {
                    jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                    id,
                    result: Some(result),
                    error: None,
                },
            )?;
        }
        Ok(())
    }

    fn resolve_prompt_submission(
        params: &Value,
    ) -> crate::cmd::chat::composer::ComposerResolvedSubmission {
        let raw_prompt = params
            .get("prompt")
            .or_else(|| params.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();

        if let Some(ide_ctx_val) = params.get("ideContext") {
            match serde_json::from_value::<IdeContextUpdateRequest>(ide_ctx_val.clone()) {
                Ok(ide_req) => {
                    let snap = global_ide_context_hub().publish_context(ide_req);
                    tracing::trace!(seq = snap.seq, "published inline ACP ideContext snapshot");
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "Failed parsing inline ideContext in session/prompt"
                    );
                }
            }
        }

        let ide_snap = global_ide_context_hub().latest_snapshot();
        let ide_pair = ide_snap
            .as_ref()
            .map(|s| (s.chip_label.as_str(), s.context_markdown.as_str()));

        let slash_expanded = if raw_prompt.trim_start().starts_with("/mcp:") {
            match global_mcp_slash_runtime().execute_mcp_slash_command(raw_prompt.trim()) {
                Ok(exp) => exp.rendered_prompt,
                Err(err) => {
                    tracing::debug!(error = %err, "mcp slash execution failed, retaining raw prompt");
                    raw_prompt
                }
            }
        } else {
            raw_prompt
        };

        match resolve_composer_submission_with_global_mcp(&slash_expanded, ide_pair) {
            Ok(res) => res,
            Err(err) => {
                tracing::debug!(error = %err, "resolve_composer_submission_with_global_mcp failed, falling back to basic submission");
                crate::cmd::chat::composer::ComposerResolvedSubmission {
                    original_text: slash_expanded.clone(),
                    expanded_prompt: slash_expanded,
                    mcp_mentions: Vec::new(),
                    mcp_attachments: Vec::new(),
                    ide_chip: ide_pair.map(|(c, _)| c.to_owned()),
                }
            }
        }
    }

    fn handle_session_prompt<W: Write>(
        &mut self,
        id: Option<Value>,
        params: &Value,
        writer: &mut W,
    ) -> flm_common::Result<()> {
        let session_id = params
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_ACP_SESSION_ID)
            .to_owned();
        let resolved = Self::resolve_prompt_submission(params);

        let (agent_profile, workspace_root, turn_count) = {
            let sess = self
                .sessions
                .entry(session_id.clone())
                .or_insert_with(|| AcpSessionState {
                    session_id: session_id.clone(),
                    client_name: self.default_ide.clone(),
                    agent_profile: self.default_agent.clone(),
                    workspace_root: self.default_workdir.clone(),
                    turn_count: 0,
                    tool_approvals: BTreeMap::new(),
                    cancelled: false,
                });
            sess.turn_count += 1;
            sess.cancelled = false;
            (
                sess.agent_profile.clone(),
                sess.workspace_root.clone(),
                sess.turn_count,
            )
        };

        let explicit_backend = self.backend.clone();
        let model_hint = self
            .model_hint
            .as_ref()
            .map_or_else(|| ".".to_owned(), |p| p.to_string_lossy().into_owned());
        let expanded_prompt = resolved.expanded_prompt.clone();
        let profile_for_turn = agent_profile.clone();
        let run_turn = move || -> flm_common::Result<String> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(flm_common::Error::Io)?;
            let (assistant_text, _chunks) =
                rt.block_on(crate::cmd::mcp::runtime::execute_chat_app_turn_in_workdir(
                    explicit_backend,
                    &model_hint,
                    &profile_for_turn,
                    &workspace_root,
                    &expanded_prompt,
                ))?;
            Ok(assistant_text)
        };
        let turn_res = if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::scope(|s| {
                s.spawn(run_turn).join().map_err(|_panic| {
                    flm_common::Error::Config("ACP turn worker thread panicked".to_owned())
                })?
            })
        } else {
            run_turn()
        };

        let chunk_text = match turn_res {
            Ok(text) => text,
            Err(err) => {
                if let Some(id) = id {
                    Self::write_response(
                        writer,
                        &AcpRpcResponse {
                            jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                            id,
                            result: None,
                            error: Some(AcpRpcError {
                                code: JSONRPC_ERR_BACKEND_EXECUTION,
                                message: format!("ACP prompt turn failed: {err}"),
                            }),
                        },
                    )?;
                }
                return Ok(());
            }
        };

        let chunk_notification = AcpRpcNotificationJson {
            jsonrpc: ACP_JSONRPC_VERSION,
            method: ACP_METHOD_SESSION_UPDATE,
            params: AcpSessionUpdateParamsJson {
                session_id: &session_id,
                update: AcpSessionUpdateBodyJson {
                    session_update: ACP_SESSION_UPDATE_CHUNK,
                    content: AcpTextContentJson {
                        content_type: ACP_CONTENT_TYPE_TEXT,
                        text: &chunk_text,
                    },
                    ide_chip: resolved.ide_chip.as_deref(),
                },
            },
        };
        Self::write_raw_json(writer, &chunk_notification)?;

        if let Some(id) = id {
            let result = Self::to_rpc_value(&AcpSessionPromptResultJson {
                session_id: &session_id,
                stop_reason: ACP_STOP_REASON_END_TURN,
                turn_count,
                agent_profile: &agent_profile,
                expanded_prompt: &resolved.expanded_prompt,
                ide_chip: resolved.ide_chip.as_deref(),
                mcp_attachments_count: resolved.mcp_attachments.len(),
            })?;
            Self::write_response(
                writer,
                &AcpRpcResponse {
                    jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                    id,
                    result: Some(result),
                    error: None,
                },
            )?;
        }
        Ok(())
    }

    fn parse_acp_approval_decision(raw: &str) -> Option<flm_chat::ApprovalDecision> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "allow" | "approve" | "allow_once" | "approve_once" | "once" => {
                Some(flm_chat::ApprovalDecision::AllowOnce)
            }
            "allow_always"
            | "always"
            | "always_allow_prefix"
            | "allow_conversation"
            | "allow_session"
            | "approve_session" => Some(flm_chat::ApprovalDecision::AllowConversation),
            "deny" | "reject" | "deny_once" => Some(flm_chat::ApprovalDecision::Deny),
            _ => None,
        }
    }

    fn run_acp_control_future<F, T>(fut: F) -> flm_common::Result<T>
    where
        F: Future<Output = flm_common::Result<T>> + Send,
        T: Send,
    {
        if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::scope(|s| {
                s.spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(flm_common::Error::Io)?;
                    rt.block_on(fut)
                })
                .join()
                .map_err(|_panic| {
                    flm_common::Error::Config("ACP control worker thread panicked".to_owned())
                })?
            })
        } else {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(flm_common::Error::Io)?;
            rt.block_on(fut)
        }
    }

    fn handle_session_approve<W: Write>(
        &mut self,
        id: Option<Value>,
        params: &Value,
        writer: &mut W,
    ) -> flm_common::Result<()> {
        let session_id = params
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_ACP_SESSION_ID);
        let tool_call_id = params
            .get("toolCallId")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_ACP_TOOL_CALL_ID)
            .to_owned();
        let decision = params
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_ACP_APPROVAL_DECISION)
            .to_owned();

        let Some(parsed_decision) = Self::parse_acp_approval_decision(&decision) else {
            if let Some(id) = id {
                Self::write_response(
                    writer,
                    &AcpRpcResponse {
                        jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                        id,
                        result: None,
                        error: Some(AcpRpcError {
                            code: -32602,
                            message: format!("Invalid ACP approval decision '{decision}'"),
                        }),
                    },
                )?;
            }
            return Ok(());
        };

        if let Some(sess) = self.sessions.get_mut(session_id) {
            sess.tool_approvals
                .insert(tool_call_id.clone(), decision.clone());
        }

        let attached_app = self.session_apps.get(session_id).cloned();
        let attached_tx = self.session_control_txs.get(session_id).cloned();
        let approval_id = flm_chat::ApprovalId::new(&tool_call_id);
        if attached_app.is_some() || attached_tx.is_some() {
            Self::run_acp_control_future(async move {
                if let Some(tx) = attached_tx
                    && let Err(err) = tx
                        .send(flm_chat::TurnControl::Approval {
                            id: approval_id.clone(),
                            decision: parsed_decision,
                        })
                        .await
                {
                    tracing::debug!(error = %err, "ACP session TurnControl::Approval channel closed");
                }
                if let Some(app) = attached_app
                    && let Err(err) = app.respond_to_approval(approval_id, parsed_decision).await
                {
                    tracing::debug!(error = %err, "ChatApp::respond_to_approval returned error in ACP");
                }
                Ok(())
            })?;
        }

        if let Some(id) = id {
            let result = Self::to_rpc_value(&AcpSessionApproveResultJson {
                session_id,
                tool_call_id: &tool_call_id,
                decision: &decision,
                recorded: true,
            })?;
            Self::write_response(
                writer,
                &AcpRpcResponse {
                    jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                    id,
                    result: Some(result),
                    error: None,
                },
            )?;
        }
        Ok(())
    }

    fn handle_session_cancel<W: Write>(
        &mut self,
        id: Option<Value>,
        params: &Value,
        writer: &mut W,
    ) -> flm_common::Result<()> {
        let session_id = params
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_ACP_SESSION_ID);
        if let Some(sess) = self.sessions.get_mut(session_id) {
            sess.cancelled = true;
        }

        let attached_tx = self.session_control_txs.get(session_id).cloned();
        let attached_app = self.session_apps.get(session_id).cloned();
        if attached_tx.is_some() || attached_app.is_some() {
            Self::run_acp_control_future(async move {
                if let Some(tx) = attached_tx
                    && let Err(err) = tx
                        .send(flm_chat::TurnControl::Cancel {
                            scope: flm_chat::CancellationScope::Turn,
                            by: flm_chat::CancelInitiator::User,
                        })
                        .await
                {
                    tracing::debug!(error = %err, "ACP session TurnControl::Cancel channel closed");
                }
                if let Some(app) = attached_app
                    && let Err(err) = app.stop_active_turn().await
                {
                    tracing::debug!(error = %err, "ChatApp::stop_active_turn returned error in ACP");
                }
                Ok(())
            })?;
        }

        if let Some(id) = id {
            let result = Self::to_rpc_value(&AcpSessionCancelResultJson {
                session_id,
                cancelled: true,
            })?;
            Self::write_response(
                writer,
                &AcpRpcResponse {
                    jsonrpc: ACP_JSONRPC_VERSION.to_owned(),
                    id,
                    result: Some(result),
                    error: None,
                },
            )?;
        }
        Ok(())
    }

    fn to_rpc_value<T: Serialize>(payload: &T) -> flm_common::Result<Value> {
        serde_json::to_value(payload)
            .map_err(|e| flm_common::Error::Config(format!("ACP JSON serialize error: {e}")))
    }

    fn write_response<W: Write>(writer: &mut W, resp: &AcpRpcResponse) -> flm_common::Result<()> {
        let serialized = serde_json::to_string(resp)
            .map_err(|e| flm_common::Error::Config(format!("ACP JSON serialize error: {e}")))?;
        writeln!(writer, "{serialized}").map_err(flm_common::Error::Io)?;
        writer.flush().map_err(flm_common::Error::Io)
    }

    fn write_raw_json<W: Write, T: Serialize + ?Sized>(
        writer: &mut W,
        val: &T,
    ) -> flm_common::Result<()> {
        let serialized = serde_json::to_string(val)
            .map_err(|e| flm_common::Error::Config(format!("ACP JSON serialize error: {e}")))?;
        writeln!(writer, "{serialized}").map_err(flm_common::Error::Io)?;
        writer.flush().map_err(flm_common::Error::Io)
    }
}

/// Process a stream of JSON-RPC 2.0 lines from `reader` and write responses to `writer`.
///
/// # Errors
/// Returns [`flm_common::Error`] on I/O failure.
pub fn run_acp_jsonrpc_stream<R: BufRead, W: Write>(
    reader: R,
    writer: &mut W,
    args: &AcpCliArgs,
) -> flm_common::Result<usize> {
    run_acp_jsonrpc_stream_with_backend(reader, writer, args, None)
}

/// Process a stream of JSON-RPC 2.0 lines from `reader` using an optional [`flm_chat::InferenceBackend`].
///
/// # Errors
/// Returns [`flm_common::Error`] on I/O failure.
pub fn run_acp_jsonrpc_stream_with_backend<R: BufRead, W: Write>(
    reader: R,
    writer: &mut W,
    args: &AcpCliArgs,
    backend: Option<Arc<dyn flm_chat::InferenceBackend>>,
) -> flm_common::Result<usize> {
    let mut engine = AcpServerEngine::new(args);
    if let Some(b) = backend {
        engine = engine.with_backend(b);
    }
    let mut processed = 0usize;

    for line_res in reader.lines() {
        let line = line_res.map_err(flm_common::Error::Io)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<AcpRpcRequest>(trimmed) {
            Ok(req) => {
                engine.handle_request(req, writer)?;
                processed += 1;
            }
            Err(_parse_err) => {
                engine.process_line(trimmed, writer)?;
            }
        }
    }

    Ok(processed)
}

/// Entrypoint for `flm acp` driving JSON-RPC 2.0 over standard input and output (`stdio`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `stdio` reading or writing fails.
pub fn run_acp_stdio(args: &AcpCliArgs) -> flm_common::Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    let count = run_acp_jsonrpc_stream(stdin.lock(), &mut stdout, args)?;
    tracing::debug!(processed_requests = count, "ACP stdio session finished");
    Ok(())
}

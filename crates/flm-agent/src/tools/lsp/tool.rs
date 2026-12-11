//! Agent `lsp` tool exposing language-server navigation, inspection, and diagnostics.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::{
    fmt,
    sync::{Arc, RwLock},
};

use flm_config::LspConfig;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::client::LspClientManager;
#[cfg(not(target_arch = "wasm32"))]
use super::{
    METHOD_DEFINITION, METHOD_DOCUMENT_SYMBOL, METHOD_HOVER, METHOD_INCOMING_CALLS,
    METHOD_OUTGOING_CALLS, METHOD_PREPARE_CALL_HIERARCHY, METHOD_REFERENCES,
    METHOD_WORKSPACE_SYMBOL,
    client::{
        DEFAULT_LSP_MAX_RESULTS, LspClientError, LspQueryRequest, LspSession, MAX_LSP_RESULTS_LIMIT,
    },
    lsp_severity_to_diagnostic, lsp_symbol_kind_name,
    protocol::{
        LspCallHierarchyIncomingCall, LspCallHierarchyItem, LspCallHierarchyOutgoingCall,
        LspDiagnosticCode, LspDocumentSymbol, LspHoverContents, LspHoverResult, LspLocation,
        LspMarkedString, LspPosition, LspRange, LspReferenceContext, LspReferenceParams,
        LspSymbolInformation, LspTextDocumentIdentifier, LspTextDocumentPositionParams,
        file_uri_to_relative_path,
    },
    wire::{
        CallHierarchyParams, DefinitionPayload, DocSymbolParams, DocSymbolPayload,
        WorkspaceSymbolParams,
    },
};
use crate::{
    permission::Permission,
    post_edit_hook::DiagnosticSeverity,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::fs::FsSandbox,
};

/// Canonical wire name for [`LspTool`].
pub const TOOL_NAME_LSP: &str = "lsp";
/// Error detail returned on `wasm32` targets where stdio LSP child processes are unsupported.
pub const ERR_LSP_UNAVAILABLE_WASM: &str = "stdio LSP tool is unavailable on wasm32 targets";

#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_INCLUDE_DECLARATION: bool = true;
#[cfg(not(target_arch = "wasm32"))]
const FIELD_PATH: &str = "path";
#[cfg(not(target_arch = "wasm32"))]
const FIELD_LINE: &str = "line";
#[cfg(not(target_arch = "wasm32"))]
const FIELD_CHARACTER: &str = "character";

/// Semantic code-intelligence operations supported by [`LspTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LspOperation {
    /// Jump to symbol definition (`textDocument/definition`).
    GoToDefinition,
    /// Find all symbol references (`textDocument/references`).
    FindReferences,
    /// Inspect type signature and documentation at position (`textDocument/hover`).
    Hover,
    /// List symbols declared in a document (`textDocument/documentSymbol`).
    DocumentSymbols,
    /// Search symbols across the workspace (`workspace/symbol`).
    WorkspaceSymbols,
    /// List callers of the symbol at position (`callHierarchy/incomingCalls`).
    IncomingCalls,
    /// List callees invoked by the symbol at position (`callHierarchy/outgoingCalls`).
    OutgoingCalls,
    /// Collect language-server diagnostics for a document (`textDocument/publishDiagnostics`).
    Diagnostics,
}
impl LspOperation {
    /// Returns the canonical `snake_case` identifier for this operation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GoToDefinition => "go_to_definition",
            Self::FindReferences => "find_references",
            Self::Hover => "hover",
            Self::DocumentSymbols => "document_symbols",
            Self::WorkspaceSymbols => "workspace_symbols",
            Self::IncomingCalls => "incoming_calls",
            Self::OutgoingCalls => "outgoing_calls",
            Self::Diagnostics => "diagnostics",
        }
    }
}
impl fmt::Display for LspOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strongly-typed input arguments for [`LspTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LspToolArgs {
    /// Language server operation to execute.
    pub operation: LspOperation,
    /// Workspace-relative file path (optional only for `workspace_symbols`).
    #[serde(default)]
    pub path: Option<String>,
    /// 1-based line number (required for position-based operations).
    #[serde(default)]
    pub line: Option<u32>,
    /// 1-based column/character offset (required for position-based operations).
    #[serde(default)]
    pub character: Option<u32>,
    /// Symbol query string (used by `workspace_symbols`).
    #[serde(default)]
    pub query: Option<String>,
    /// Whether `find_references` includes the symbol declaration (defaults to `true`).
    #[serde(default)]
    pub include_declaration: Option<bool>,
    /// Maximum number of result entries returned (defaults to `DEFAULT_LSP_MAX_RESULTS`).
    #[serde(default)]
    pub max_results: Option<usize>,
}
/// 1-based workspace location returned by `go_to_definition` and `find_references`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LspLocationResult {
    /// Workspace-relative file path (or absolute path for external libraries).
    pub path: String,
    /// 1-based starting line number.
    pub line: u32,
    /// 1-based starting column number.
    pub character: u32,
    /// 1-based ending line number.
    pub end_line: u32,
    /// 1-based ending column number.
    pub end_character: u32,
}
/// Symbol item returned by `document_symbols` and `workspace_symbols`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LspSymbolResult {
    /// Symbol identifier.
    pub name: String,
    /// Human-readable symbol kind (`function`, `struct`, `method`, etc.).
    pub kind: String,
    /// Workspace-relative file path.
    pub path: String,
    /// 1-based starting line number.
    pub line: u32,
    /// 1-based starting column number.
    pub character: u32,
    /// 1-based ending line number.
    pub end_line: u32,
    /// 1-based ending column number.
    pub end_character: u32,
    /// Optional enclosing container name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container_name: Option<String>,
    /// Optional signature or detail text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}
/// Caller or callee item returned by `incoming_calls` and `outgoing_calls`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LspCallHierarchyResult {
    /// Symbol identifier.
    pub name: String,
    /// Human-readable symbol kind.
    pub kind: String,
    /// Workspace-relative file path.
    pub path: String,
    /// 1-based symbol definition line.
    pub line: u32,
    /// 1-based symbol definition column.
    pub character: u32,
    /// Optional detail or container signature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// 1-based line numbers of the call sites.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub call_site_lines: Vec<u32>,
}
/// Single diagnostic returned by `diagnostics`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LspDiagnosticResult {
    /// Workspace-relative file path.
    pub path: String,
    /// 1-based starting line number.
    pub line: u32,
    /// 1-based starting column number.
    pub character: u32,
    /// Diagnostic severity (`ERROR`, `WARN`, `INFO`, `HINT`).
    pub severity: DiagnosticSeverity,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional compiler or analyzer diagnostic code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Optional diagnostic source (e.g. `"rustc"`, `"pyright"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}
/// Strongly-typed structured response returned by [`LspTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LspToolOutput {
    /// Operation that produced this output.
    pub operation: LspOperation,
    /// Identifier of the configured language server that answered the query.
    pub server_name: String,
    /// Resolved locations (`go_to_definition`, `find_references`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locations: Vec<LspLocationResult>,
    /// Rendered Markdown hover payload (`hover`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hover_markdown: Option<String>,
    /// Resolved symbols (`document_symbols`, `workspace_symbols`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub symbols: Vec<LspSymbolResult>,
    /// Resolved call hierarchy entries (`incoming_calls`, `outgoing_calls`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<LspCallHierarchyResult>,
    /// Resolved file diagnostics (`diagnostics`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<LspDiagnosticResult>,
    /// Whether results were capped by `max_results`.
    pub truncated: bool,
}
impl LspToolOutput {
    /// Creates an empty [`LspToolOutput`] for `operation` and `server_name`.
    #[must_use]
    pub fn empty(operation: LspOperation, server_name: impl Into<String>) -> Self {
        Self {
            operation,
            server_name: server_name.into(),
            locations: Vec::new(),
            hover_markdown: None,
            symbols: Vec::new(),
            calls: Vec::new(),
            diagnostics: Vec::new(),
            truncated: false,
        }
    }
}
/// Sandboxed Language Server Protocol tool (`lsp`) backed by [`LspClientManager`].
#[derive(Debug, Clone)]
pub struct LspTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
    manager: Arc<LspClientManager>,
    config: Arc<RwLock<LspConfig>>,
}
impl LspTool {
    /// Creates a new [`LspTool`] bound to `sandbox` using default [`LspConfig`].
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let config = Arc::new(RwLock::new(LspConfig::default()));
        let manager = Arc::new(LspClientManager::new(Arc::clone(&config)));
        Self::with_manager_and_config(sandbox, manager, config)
    }
    /// Creates a new [`LspTool`] bound to `sandbox` and shared `config`.
    #[must_use]
    pub fn with_config(sandbox: FsSandbox, config: Arc<RwLock<LspConfig>>) -> Self {
        let manager = Arc::new(LspClientManager::new(Arc::clone(&config)));
        Self::with_manager_and_config(sandbox, manager, config)
    }
    /// Creates a new [`LspTool`] bound to `sandbox`, shared `manager`, and shared `config`.
    #[must_use]
    pub fn with_manager_and_config(
        sandbox: FsSandbox,
        manager: Arc<LspClientManager>,
        config: Arc<RwLock<LspConfig>>,
    ) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_lsp_description())
            .with_idempotent(true);
        Self {
            spec,
            sandbox,
            manager,
            config,
        }
    }
    /// Returns the [`FsSandbox`] confining file paths for this tool.
    #[must_use]
    pub const fn sandbox(&self) -> &FsSandbox {
        &self.sandbox
    }
    /// Returns the shared [`LspClientManager`] managing active language-server sessions.
    #[must_use]
    pub const fn manager(&self) -> &Arc<LspClientManager> {
        &self.manager
    }
    /// Returns the shared [`LspConfig`] handle.
    #[must_use]
    pub const fn config(&self) -> &Arc<RwLock<LspConfig>> {
        &self.config
    }
    /// Updates the live [`LspConfig`] in-place when configuration hot-reloads.
    pub fn update_live_config(&self, lsp_cfg: LspConfig) {
        let mut guard = self
            .config
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = lsp_cfg;
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn execute_native(
        &self,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        let parsed = LspToolArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid lsp arguments: {err}"),
        })?;
        let resolved_path = match parsed.path.as_deref().map(str::trim) {
            Some(raw) if !raw.is_empty() => {
                let resolved = self.sandbox.resolve_read_path(self.name(), raw)?;
                if crate::tools::fs::outside_access::is_sensitive_outside_path(Path::new(raw))
                    || crate::tools::fs::outside_access::is_sensitive_outside_path(&resolved)
                    || self.sandbox.is_path_hard_denied(Path::new(raw))
                    || self.sandbox.is_path_hard_denied(&resolved)
                {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::ReadLocal,
                        reason: format!(
                            "LSP access to sensitive/hard-denied path '{raw}' is prohibited"
                        ),
                    });
                }
                Some(resolved)
            }
            _ if parsed.operation == LspOperation::WorkspaceSymbols => None,
            _ => {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!(
                        "operation '{}' requires a non-empty 'path'",
                        parsed.operation
                    ),
                });
            }
        };
        let include_declaration = parsed
            .include_declaration
            .unwrap_or(DEFAULT_INCLUDE_DECLARATION);
        let max_results = parsed.max_results.map_or(DEFAULT_LSP_MAX_RESULTS, |n| {
            n.clamp(1, MAX_LSP_RESULTS_LIMIT)
        });
        let cfg = super::read_lsp_config(&self.config);
        let request = LspQueryRequest {
            operation: parsed.operation,
            workspace_root: self.sandbox.root(),
            path: resolved_path.as_deref(),
            line_1based: parsed.line,
            col_1based: parsed.character,
            query: parsed.query.as_deref(),
            include_declaration,
            max_results,
        };
        let output = self
            .manager
            .query_with_config(&cfg, request)
            .await
            .map_err(|err| map_client_error(self.name(), &err))?;
        serde_json::to_value(output).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing LspToolOutput: {err}"),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn map_client_error(tool_name: &crate::types::ToolName, err: &LspClientError) -> ToolError {
    match err {
        LspClientError::MissingArgument(_) | LspClientError::InvalidPosition(_) => {
            ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: err.to_string(),
            }
        }
        LspClientError::Timeout { timeout_ms, .. } => ToolError::Timeout {
            name: tool_name.clone(),
            timeout_ms: *timeout_ms,
        },
        LspClientError::Disabled
        | LspClientError::NoServerForPath(_)
        | LspClientError::NoServerConfigured
        | LspClientError::SpawnFailed(_) => ToolError::Unavailable {
            name: tool_name.clone(),
            detail: err.to_string(),
        },
        LspClientError::UnsupportedPlatform(_)
        | LspClientError::HandshakeFailed(_)
        | LspClientError::Io(_)
        | LspClientError::Protocol(_)
        | LspClientError::Rpc { .. }
        | LspClientError::Disconnected(_) => ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: err.to_string(),
        },
    }
}

crate::impl_stateful_llm_tool!(
    LspTool,
    LspToolArgs,
    TOOL_NAME_LSP,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_lsp_description
);

impl Tool for LspTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    #[cfg(target_arch = "wasm32")]
    fn execute<'a>(&'a self, _args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(std::future::ready(Err(ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: ERR_LSP_UNAVAILABLE_WASM.to_owned(),
        })))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(self.execute_native(args))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn or_empty<T>(opt: Option<Vec<T>>) -> Vec<T> {
    let Some(items) = opt else {
        return Vec::new();
    };
    items
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn dispatch_lsp_operation(
    session: &LspSession,
    server_name: String,
    request: &LspQueryRequest<'_>,
    max_results: usize,
) -> Result<LspToolOutput, LspClientError> {
    let mut out = LspToolOutput::empty(request.operation, server_name);
    match request.operation {
        LspOperation::GoToDefinition => {
            let params = synced_pos_params(session, request).await?;
            let raw: Option<DefinitionPayload> =
                session.request(METHOD_DEFINITION, Some(&params)).await?;
            let locs = match raw {
                Some(DefinitionPayload::Single(loc)) => vec![loc],
                Some(DefinitionPayload::Multiple(locs)) => locs,
                Some(DefinitionPayload::Links(links)) => links
                    .into_iter()
                    .map(|l| LspLocation {
                        uri: l.target_uri,
                        range: l.target_selection_range,
                    })
                    .collect(),
                None => Vec::new(),
            };
            (out.locations, out.truncated) =
                map_locations(locs, request.workspace_root, max_results);
        }
        LspOperation::FindReferences => {
            let base = synced_pos_params(session, request).await?;
            let params = LspReferenceParams {
                text_document: base.text_document,
                position: base.position,
                context: LspReferenceContext {
                    include_declaration: request.include_declaration,
                },
            };
            let locs = or_empty(session.request(METHOD_REFERENCES, Some(&params)).await?);
            (out.locations, out.truncated) =
                map_locations(locs, request.workspace_root, max_results);
        }
        LspOperation::Hover => {
            let params = synced_pos_params(session, request).await?;
            let hover: Option<LspHoverResult> =
                session.request(METHOD_HOVER, Some(&params)).await?;
            out.hover_markdown = hover.map(|h| hover_to_markdown(&h.contents));
        }
        LspOperation::DocumentSymbols => {
            let (uri, act) = session.sync_document(require_path(request)?).await?;
            tracing::trace!(?act, uri = %uri, "synced document for document_symbols");
            let params = DocSymbolParams {
                text_document: LspTextDocumentIdentifier { uri: uri.clone() },
            };
            let payload: Option<DocSymbolPayload> = session
                .request(METHOD_DOCUMENT_SYMBOL, Some(&params))
                .await?;
            let rel = file_uri_to_relative_path(&uri, request.workspace_root);
            let mut syms = Vec::new();
            match payload {
                Some(DocSymbolPayload::Hierarchical(nodes)) => {
                    flatten_document_symbols(&nodes, &rel, None, &mut syms);
                }
                Some(DocSymbolPayload::Flat(infos)) => {
                    syms.extend(
                        infos
                            .into_iter()
                            .map(|s| symbol_info_to_result(s, request.workspace_root)),
                    );
                }
                None => {}
            }
            (out.symbols, out.truncated) = cap_vec(syms, max_results);
        }
        LspOperation::WorkspaceSymbols => {
            let params = WorkspaceSymbolParams {
                query: request.query.map_or("", str::trim),
            };
            let infos: Vec<LspSymbolInformation> = or_empty(
                session
                    .request(METHOD_WORKSPACE_SYMBOL, Some(&params))
                    .await?,
            );
            let mapped = infos
                .into_iter()
                .map(|s| symbol_info_to_result(s, request.workspace_root))
                .collect();
            (out.symbols, out.truncated) = cap_vec(mapped, max_results);
        }
        LspOperation::IncomingCalls | LspOperation::OutgoingCalls => {
            let calls = query_call_hierarchy(session, request).await?;
            (out.calls, out.truncated) = cap_vec(calls, max_results);
        }
        LspOperation::Diagnostics => {
            let (uri, raw_diags) = session.diagnostics_for_file(require_path(request)?).await?;
            let rel = file_uri_to_relative_path(&uri, request.workspace_root);
            let mapped = raw_diags
                .into_iter()
                .map(|d| LspDiagnosticResult {
                    path: rel.clone(),
                    line: d.range.start.line.saturating_add(1),
                    character: d.range.start.character.saturating_add(1),
                    severity: lsp_severity_to_diagnostic(d.severity),
                    message: d.message,
                    code: d.code.map(|c| match c {
                        LspDiagnosticCode::Integer(n) => n.to_string(),
                        LspDiagnosticCode::String(s) => s,
                    }),
                    source: d.source,
                })
                .collect();
            (out.diagnostics, out.truncated) = cap_vec(mapped, max_results);
        }
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
async fn query_call_hierarchy(
    session: &LspSession,
    request: &LspQueryRequest<'_>,
) -> Result<Vec<LspCallHierarchyResult>, LspClientError> {
    let prep = synced_pos_params(session, request).await?;
    let items: Vec<LspCallHierarchyItem> = or_empty(
        session
            .request(METHOD_PREPARE_CALL_HIERARCHY, Some(&prep))
            .await?,
    );
    let mut out = Vec::new();
    let root = request.workspace_root;
    for item in items {
        let p = CallHierarchyParams { item };
        if request.operation == LspOperation::IncomingCalls {
            let calls: Vec<LspCallHierarchyIncomingCall> =
                or_empty(session.request(METHOD_INCOMING_CALLS, Some(&p)).await?);
            for c in calls {
                out.push(call_item_to_result(c.from, c.from_ranges, root));
            }
        } else {
            let calls: Vec<LspCallHierarchyOutgoingCall> =
                or_empty(session.request(METHOD_OUTGOING_CALLS, Some(&p)).await?);
            for c in calls {
                out.push(call_item_to_result(c.to, c.from_ranges, root));
            }
        }
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn require_path<'a>(r: &LspQueryRequest<'a>) -> Result<&'a Path, LspClientError> {
    r.path.ok_or_else(|| {
        LspClientError::MissingArgument(format!("'{}' requires '{FIELD_PATH}'", r.operation))
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_1based(op: LspOperation, field: &str, val: Option<u32>) -> Result<u32, LspClientError> {
    let raw =
        val.ok_or_else(|| LspClientError::MissingArgument(format!("'{op}' requires '{field}'")))?;
    raw.checked_sub(1).ok_or_else(|| {
        LspClientError::InvalidPosition(format!("'{field}' must be >= 1, got {raw}"))
    })
}

#[cfg(not(target_arch = "wasm32"))]
async fn synced_pos_params(
    session: &LspSession,
    r: &LspQueryRequest<'_>,
) -> Result<LspTextDocumentPositionParams, LspClientError> {
    let line = parse_1based(r.operation, FIELD_LINE, r.line_1based)?;
    let character = parse_1based(r.operation, FIELD_CHARACTER, r.col_1based)?;
    let (uri, act) = session.sync_document(require_path(r)?).await?;
    tracing::trace!(?act, uri = %uri, "synced document for position query");
    Ok(LspTextDocumentPositionParams {
        text_document: LspTextDocumentIdentifier { uri },
        position: LspPosition { line, character },
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn cap_vec<T>(mut items: Vec<T>, max_results: usize) -> (Vec<T>, bool) {
    let truncated = items.len() > max_results;
    items.truncate(max_results);
    (items, truncated)
}
#[cfg(not(target_arch = "wasm32"))]
fn map_locations(
    locs: Vec<LspLocation>,
    root: &Path,
    max_results: usize,
) -> (Vec<LspLocationResult>, bool) {
    let mapped = locs
        .into_iter()
        .map(|l| LspLocationResult {
            path: file_uri_to_relative_path(&l.uri, root),
            line: l.range.start.line.saturating_add(1),
            character: l.range.start.character.saturating_add(1),
            end_line: l.range.end.line.saturating_add(1),
            end_character: l.range.end.character.saturating_add(1),
        })
        .collect();
    cap_vec(mapped, max_results)
}
#[cfg(not(target_arch = "wasm32"))]
fn flatten_document_symbols(
    nodes: &[LspDocumentSymbol],
    rel_path: &str,
    container: Option<&str>,
    out: &mut Vec<LspSymbolResult>,
) {
    for s in nodes {
        out.push(LspSymbolResult {
            name: s.name.clone(),
            kind: lsp_symbol_kind_name(s.kind).to_owned(),
            path: rel_path.to_owned(),
            line: s.selection_range.start.line.saturating_add(1),
            character: s.selection_range.start.character.saturating_add(1),
            end_line: s.range.end.line.saturating_add(1),
            end_character: s.range.end.character.saturating_add(1),
            container_name: container.map(ToOwned::to_owned),
            detail: s.detail.clone(),
        });
        flatten_document_symbols(&s.children, rel_path, Some(&s.name), out);
    }
}
#[cfg(not(target_arch = "wasm32"))]
fn symbol_info_to_result(info: LspSymbolInformation, root: &Path) -> LspSymbolResult {
    LspSymbolResult {
        name: info.name,
        kind: lsp_symbol_kind_name(info.kind).to_owned(),
        path: file_uri_to_relative_path(&info.location.uri, root),
        line: info.location.range.start.line.saturating_add(1),
        character: info.location.range.start.character.saturating_add(1),
        end_line: info.location.range.end.line.saturating_add(1),
        end_character: info.location.range.end.character.saturating_add(1),
        container_name: info.container_name,
        detail: None,
    }
}
#[cfg(not(target_arch = "wasm32"))]
fn call_item_to_result(
    item: LspCallHierarchyItem,
    ranges: Vec<LspRange>,
    root: &Path,
) -> LspCallHierarchyResult {
    LspCallHierarchyResult {
        name: item.name,
        kind: lsp_symbol_kind_name(item.kind).to_owned(),
        path: file_uri_to_relative_path(&item.uri, root),
        line: item.selection_range.start.line.saturating_add(1),
        character: item.selection_range.start.character.saturating_add(1),
        detail: item.detail,
        call_site_lines: ranges
            .into_iter()
            .map(|r| r.start.line.saturating_add(1))
            .collect(),
    }
}
#[cfg(not(target_arch = "wasm32"))]
fn hover_to_markdown(contents: &LspHoverContents) -> String {
    let fmt_one = |m: &LspMarkedString| match m {
        LspMarkedString::Plain(s) => s.clone(),
        LspMarkedString::LanguageString { language, value } => {
            format!("```{language}\n{value}\n```")
        }
    };
    match contents {
        LspHoverContents::Markup(m) => m.value.clone(),
        LspHoverContents::Scalar(item) => fmt_one(item),
        LspHoverContents::Array(items) => items
            .iter()
            .map(fmt_one)
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<String>>()
            .join("\n\n"),
    }
}

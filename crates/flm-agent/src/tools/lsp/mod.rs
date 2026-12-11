#![forbid(unsafe_code)]
//! Pure-Rust stdio JSON-RPC 2.0 Language Server Protocol (LSP) client and `lsp` agent tool.
//!
//! Architecture:
//! - [`protocol`] — `Content-Length` wire framing, typed JSON-RPC 2.0 / LSP 3.17 structs, and URI helpers.
//! - [`client`] — [`LspSession`] process/duplex transport and [`LspClientManager`] workspace cache.
//! - [`tool`] — Sandboxed [`LspTool`] implementing [`crate::tool::Tool`] and [`llm_tool::RustTool`].

pub mod client;
pub mod protocol;
pub mod tool;

#[cfg(test)]
#[cfg(not(target_arch = "wasm32"))]
mod tests;

#[cfg(not(target_arch = "wasm32"))]
pub use client::LspSession;
pub use client::{
    DEFAULT_LSP_MAX_RESULTS, DEFAULT_LSP_REQUEST_TIMEOUT_SECS, LspClientError, LspClientManager,
    LspQueryRequest, MAX_LSP_RESULTS_LIMIT,
};
#[cfg(not(target_arch = "wasm32"))]
pub use protocol::read_lsp_frame;
pub use protocol::{
    FILE_URI_SCHEME, HEADER_CONTENT_LENGTH, HEADER_SEPARATOR, HEADER_TERMINATOR, JSONRPC_VERSION,
    JsonRpcError, JsonRpcId, JsonRpcNotification, JsonRpcRequest, JsonRpcResponse, LSP_CLIENT_NAME,
    LSP_CLIENT_VERSION, LspCallHierarchyIncomingCall, LspCallHierarchyItem,
    LspCallHierarchyOutgoingCall, LspClientCapabilities, LspClientInfo, LspDiagnostic,
    LspDiagnosticCode, LspDocumentSymbol, LspFrameError, LspHoverContents, LspHoverResult,
    LspInitializeParams, LspLocation, LspLocationLink, LspMarkedString, LspMarkupContent,
    LspPosition, LspPublishDiagnosticsParams, LspRange, LspReferenceContext, LspReferenceParams,
    LspSymbolInformation, LspTextDocumentIdentifier, LspTextDocumentPositionParams,
    LspVersionedTextDocumentItem, LspWorkspaceFolder, MAX_LSP_FRAME_BYTES, MAX_LSP_HEADER_COUNT,
    MAX_LSP_HEADER_LINE_BYTES, encode_lsp_frame, file_uri_to_relative_path, path_to_file_uri,
};
pub use tool::{
    ERR_LSP_UNAVAILABLE_WASM, LspCallHierarchyResult, LspDiagnosticResult, LspLocationResult,
    LspOperation, LspSymbolResult, LspTool, LspToolArgs, LspToolOutput, TOOL_NAME_LSP,
};

/// LSP diagnostic severity numeric constant for `Error` (`1`).
pub const LSP_SEVERITY_ERROR: u32 = 1;
/// LSP diagnostic severity numeric constant for `Warning` (`2`).
pub const LSP_SEVERITY_WARNING: u32 = 2;
/// LSP diagnostic severity numeric constant for `Information` (`3`).
pub const LSP_SEVERITY_INFORMATION: u32 = 3;
/// LSP diagnostic severity numeric constant for `Hint` (`4`).
pub const LSP_SEVERITY_HINT: u32 = 4;

const SYMBOL_KIND_NAMES: [&str; 26] = [
    "file",
    "module",
    "namespace",
    "package",
    "class",
    "method",
    "property",
    "field",
    "constructor",
    "enum",
    "interface",
    "function",
    "variable",
    "constant",
    "string",
    "number",
    "boolean",
    "array",
    "object",
    "key",
    "null",
    "enum_member",
    "struct",
    "event",
    "operator",
    "type_parameter",
];
const SYMBOL_KIND_UNKNOWN: &str = "unknown";

/// Maps a numeric LSP `SymbolKind` (`1`..=`26`) to a `snake_case` label.
#[must_use]
pub fn lsp_symbol_kind_name(kind: u32) -> &'static str {
    let Some(zero_based) = kind.checked_sub(1) else {
        return SYMBOL_KIND_UNKNOWN;
    };
    let idx = match usize::try_from(zero_based) {
        Ok(i) => i,
        Err(err) => {
            tracing::trace!(error = %err, kind, "LSP symbol kind index overflowed usize");
            return SYMBOL_KIND_UNKNOWN;
        }
    };
    match SYMBOL_KIND_NAMES.get(idx) {
        Some(&name) => name,
        None => SYMBOL_KIND_UNKNOWN,
    }
}

/// Maps an optional LSP numeric diagnostic severity (`1`..=`4`) to [`crate::post_edit_hook::DiagnosticSeverity`].
#[must_use]
pub const fn lsp_severity_to_diagnostic(
    severity: Option<u32>,
) -> crate::post_edit_hook::DiagnosticSeverity {
    match severity {
        Some(LSP_SEVERITY_ERROR) => crate::post_edit_hook::DiagnosticSeverity::Error,
        Some(LSP_SEVERITY_WARNING) => crate::post_edit_hook::DiagnosticSeverity::Warning,
        Some(LSP_SEVERITY_HINT) => crate::post_edit_hook::DiagnosticSeverity::Hint,
        Some(LSP_SEVERITY_INFORMATION | _) | None => {
            crate::post_edit_hook::DiagnosticSeverity::Information
        }
    }
}

pub(crate) fn read_lsp_config(
    lock: &std::sync::RwLock<flm_config::LspConfig>,
) -> flm_config::LspConfig {
    match lock.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "LspConfig RwLock poisoned; recovering");
            poisoned.into_inner().clone()
        }
    }
}

/// LSP `initialize` request method.
pub const METHOD_INITIALIZE: &str = "initialize";
/// LSP `initialized` notification method.
pub const METHOD_INITIALIZED: &str = "initialized";
/// LSP `shutdown` request method.
pub const METHOD_SHUTDOWN: &str = "shutdown";
/// LSP `exit` notification method.
pub const METHOD_EXIT: &str = "exit";
/// LSP `textDocument/didOpen` notification method.
pub const METHOD_DID_OPEN: &str = "textDocument/didOpen";
/// LSP `textDocument/didChange` notification method.
pub const METHOD_DID_CHANGE: &str = "textDocument/didChange";
/// LSP `textDocument/definition` request method.
pub const METHOD_DEFINITION: &str = "textDocument/definition";
/// LSP `textDocument/references` request method.
pub const METHOD_REFERENCES: &str = "textDocument/references";
/// LSP `textDocument/hover` request method.
pub const METHOD_HOVER: &str = "textDocument/hover";
/// LSP `textDocument/documentSymbol` request method.
pub const METHOD_DOCUMENT_SYMBOL: &str = "textDocument/documentSymbol";
/// LSP `workspace/symbol` request method.
pub const METHOD_WORKSPACE_SYMBOL: &str = "workspace/symbol";
/// LSP `textDocument/prepareCallHierarchy` request method.
pub const METHOD_PREPARE_CALL_HIERARCHY: &str = "textDocument/prepareCallHierarchy";
/// LSP `callHierarchy/incomingCalls` request method.
pub const METHOD_INCOMING_CALLS: &str = "callHierarchy/incomingCalls";
/// LSP `callHierarchy/outgoingCalls` request method.
pub const METHOD_OUTGOING_CALLS: &str = "callHierarchy/outgoingCalls";
/// LSP `textDocument/publishDiagnostics` notification method.
pub const METHOD_PUBLISH_DIAGNOSTICS: &str = "textDocument/publishDiagnostics";

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod wire {
    use std::{
        collections::HashMap,
        path::Path,
        sync::{Arc, Mutex, MutexGuard},
        time::Duration,
    };

    use flm_config::{LspConfig, LspServerConfig};
    use serde::{Deserialize, Serialize, de::DeserializeOwned};
    use tokio::{
        io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader},
        process::{Child, ChildStderr},
        sync::{Notify, oneshot},
    };

    use super::{
        METHOD_PUBLISH_DIAGNOSTICS,
        client::LspClientError,
        protocol::{
            JSONRPC_VERSION, JsonRpcError, JsonRpcId, JsonRpcResponse, LSP_CLIENT_NAME,
            LSP_CLIENT_VERSION, LspCallHierarchyItem, LspClientCapabilities, LspClientInfo,
            LspDiagnostic, LspDocumentSymbol, LspFrameError, LspInitializeParams, LspLocation,
            LspLocationLink, LspPublishDiagnosticsParams, LspSymbolInformation,
            LspTextDocumentIdentifier, LspVersionedTextDocumentItem, LspWorkspaceFolder,
            deserialize_present_value, encode_lsp_frame, path_to_file_uri, read_lsp_frame,
        },
    };

    pub(crate) const FIRST_LSP_REQUEST_ID: i64 = 1;
    pub(crate) const INITIAL_DOCUMENT_VERSION: i32 = 1;
    pub(crate) const DIAGNOSTICS_WAIT_MS: u64 = 150;
    pub(crate) const GRACEFUL_SHUTDOWN_WAIT_MS: u64 = 500;
    pub(crate) const REASON_SESSION_CLOSED: &str = "LSP session was shut down";
    pub(crate) const REASON_CHANNEL_DROPPED: &str =
        "LSP response channel closed before reply arrived";
    pub(crate) const REASON_MISSING_PIPES: &str =
        "child process spawned without stdin/stdout pipes";
    const KILL_REAP_WAIT_MS: u64 = 1_500;
    pub(crate) const METHOD_CLIENT_REGISTER_CAPABILITY: &str = "client/registerCapability";
    const METHOD_CLIENT_UNREGISTER_CAPABILITY: &str = "client/unregisterCapability";
    const METHOD_WORK_DONE_PROGRESS_CREATE: &str = "window/workDoneProgress/create";
    const METHOD_WORKSPACE_CONFIGURATION: &str = "workspace/configuration";
    const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
    const DEFAULT_WORKSPACE_FOLDER_NAME: &str = "workspace";
    const REASON_STREAM_CLOSED: &str = "LSP server closed stdout";
    const REASON_UNSUPPORTED_METHOD: &str = "method not supported by ferrislm LSP client";
    const WORKSPACE_SERVER_MARKERS: &[(&str, &str)] = &[
        ("Cargo.toml", "rust-analyzer"),
        ("go.mod", "gopls"),
        ("pubspec.yaml", "dart"),
        ("tsconfig.json", "typescript"),
        ("package.json", "typescript"),
        ("pyproject.toml", "pyright"),
    ];

    pub(crate) type PendingReply = Result<JsonRpcResponse, LspClientError>;
    pub(crate) type SharedWriter =
        Arc<tokio::sync::Mutex<Option<Box<dyn AsyncWrite + Send + Unpin>>>>;

    pub(crate) struct SessionShared {
        pub(crate) server_name: String,
        pub(crate) pending: Mutex<HashMap<i64, oneshot::Sender<PendingReply>>>,
        pub(crate) closed: Mutex<Option<LspClientError>>,
        pub(crate) diagnostics: Mutex<HashMap<String, Vec<LspDiagnostic>>>,
        pub(crate) diagnostics_gen_by_uri: Mutex<HashMap<String, u64>>,
        pub(crate) diagnostics_notify: Notify,
    }

    impl SessionShared {
        pub(crate) fn new(server_name: String) -> Self {
            Self {
                server_name,
                pending: Mutex::new(HashMap::new()),
                closed: Mutex::new(None),
                diagnostics: Mutex::new(HashMap::new()),
                diagnostics_gen_by_uri: Mutex::new(HashMap::new()),
                diagnostics_notify: Notify::new(),
            }
        }

        pub(crate) fn uri_diagnostics_gen(&self, uri: &str) -> u64 {
            lock_mutex(&self.diagnostics_gen_by_uri, "diagnostics_gen_by_uri")
                .get(uri)
                .map_or(0, |v| *v)
        }
        pub(crate) fn close_with(&self, error: &LspClientError) {
            let waiters: Vec<oneshot::Sender<PendingReply>> = {
                let mut pending = lock_mutex(&self.pending, "pending");
                let mut closed = lock_mutex(&self.closed, "closed");
                if closed.is_none() {
                    *closed = Some(error.clone());
                }
                drop(closed);
                pending.drain().map(|(_, tx)| tx).collect()
            };
            for tx in waiters {
                if tx.send(Err(error.clone())).is_err() {
                    tracing::trace!(server = %self.server_name, "LSP waiter dropped");
                }
            }
        }
        pub(crate) fn closed_error(&self) -> Option<LspClientError> {
            lock_mutex(&self.closed, "closed").clone()
        }
    }

    pub(crate) fn lock_mutex<'a, T>(mutex: &'a Mutex<T>, label: &'static str) -> MutexGuard<'a, T> {
        match mutex.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, mutex = label, "LSP mutex poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }

    pub(crate) fn duration_to_ms(duration: Duration) -> u64 {
        match u64::try_from(duration.as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::warn!(error = %err, "LSP timeout exceeded u64::MAX ms");
                u64::MAX
            }
        }
    }

    #[derive(Debug, Serialize)]
    #[serde(rename_all = "camelCase")]
    pub(crate) struct DidOpenParams {
        pub(crate) text_document: LspVersionedTextDocumentItem,
    }
    #[derive(Debug, Serialize)]
    pub(crate) struct VersionedDocId {
        pub(crate) uri: String,
        pub(crate) version: i32,
    }
    #[derive(Debug, Serialize)]
    pub(crate) struct ContentChange {
        pub(crate) text: String,
    }
    #[derive(Debug, Serialize)]
    #[serde(rename_all = "camelCase")]
    pub(crate) struct DidChangeParams {
        pub(crate) text_document: VersionedDocId,
        pub(crate) content_changes: Vec<ContentChange>,
    }
    #[derive(Debug, Serialize)]
    #[serde(rename_all = "camelCase")]
    pub(crate) struct DocSymbolParams {
        pub(crate) text_document: LspTextDocumentIdentifier,
    }
    #[derive(Debug, Serialize)]
    pub(crate) struct WorkspaceSymbolParams<'a> {
        pub(crate) query: &'a str,
    }
    #[derive(Debug, Serialize)]
    pub(crate) struct CallHierarchyParams {
        pub(crate) item: LspCallHierarchyItem,
    }
    #[derive(Debug, Serialize)]
    pub(crate) struct InitializedParams {}

    #[derive(Debug, Serialize)]
    struct ServerOkReply<R> {
        jsonrpc: &'static str,
        id: JsonRpcId,
        result: R,
    }
    #[derive(Debug, Serialize)]
    struct ServerErrReply {
        jsonrpc: &'static str,
        id: JsonRpcId,
        error: JsonRpcError,
    }
    #[derive(Debug, Deserialize)]
    struct ConfigurationParams {
        #[serde(default)]
        items: Vec<serde_json::Value>,
    }
    #[derive(Debug, Deserialize)]
    #[serde(untagged)]
    pub(crate) enum DefinitionPayload {
        Single(LspLocation),
        Multiple(Vec<LspLocation>),
        Links(Vec<LspLocationLink>),
    }
    #[derive(Debug, Deserialize)]
    #[serde(untagged)]
    pub(crate) enum DocSymbolPayload {
        Hierarchical(Vec<LspDocumentSymbol>),
        Flat(Vec<LspSymbolInformation>),
    }
    #[derive(Debug, Deserialize)]
    struct RawIncoming {
        #[serde(default)]
        jsonrpc: Option<String>,
        #[serde(default)]
        id: Option<JsonRpcId>,
        #[serde(default)]
        method: Option<String>,
        #[serde(default, deserialize_with = "deserialize_present_value")]
        params: Option<serde_json::Value>,
        #[serde(default, deserialize_with = "deserialize_present_value")]
        result: Option<serde_json::Value>,
        #[serde(default)]
        error: Option<JsonRpcError>,
    }
    enum IncomingMessage {
        Response(JsonRpcResponse),
        ServerRequest {
            id: JsonRpcId,
            method: String,
            params: Option<serde_json::Value>,
        },
        Notification {
            method: String,
            params: Option<serde_json::Value>,
        },
    }

    fn parse_incoming_message(bytes: &[u8]) -> Result<IncomingMessage, LspFrameError> {
        let raw: RawIncoming = serde_json::from_slice(bytes)
            .map_err(|e| LspFrameError::InvalidPayload(e.to_string()))?;
        if let Some(ver) = raw.jsonrpc.as_deref()
            && ver != JSONRPC_VERSION
        {
            return Err(LspFrameError::InvalidPayload(format!(
                "unsupported jsonrpc version '{ver}'"
            )));
        }
        match (raw.method, raw.id) {
            (Some(method), Some(id)) => Ok(IncomingMessage::ServerRequest {
                id,
                method,
                params: raw.params,
            }),
            (Some(method), None) => Ok(IncomingMessage::Notification {
                method,
                params: raw.params,
            }),
            (None, id) if raw.result.is_some() || raw.error.is_some() => {
                Ok(IncomingMessage::Response(JsonRpcResponse {
                    jsonrpc: JSONRPC_VERSION.to_owned(),
                    id,
                    result: raw.result,
                    error: raw.error,
                }))
            }
            (None, _) => Err(LspFrameError::InvalidPayload(
                "JSON-RPC message missing method and result/error".to_owned(),
            )),
        }
    }

    pub(crate) fn build_initialize_params(
        workspace_root: &Path,
        initialization_options: Option<serde_json::Value>,
    ) -> LspInitializeParams {
        let root_uri = path_to_file_uri(workspace_root);
        let folder_name = workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .map_or_else(
                || DEFAULT_WORKSPACE_FOLDER_NAME.to_owned(),
                ToOwned::to_owned,
            );
        LspInitializeParams {
            process_id: Some(std::process::id()),
            client_info: Some(LspClientInfo {
                name: LSP_CLIENT_NAME.to_owned(),
                version: LSP_CLIENT_VERSION.to_owned(),
            }),
            root_uri: Some(root_uri.clone()),
            capabilities: LspClientCapabilities::default(),
            initialization_options,
            workspace_folders: vec![LspWorkspaceFolder {
                uri: root_uri,
                name: folder_name,
            }],
        }
    }

    pub(crate) fn language_id_for_path(path: &Path) -> &'static str {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return "plaintext";
        };
        match ext.to_ascii_lowercase().as_str() {
            "rs" => "rust",
            "py" | "pyi" => "python",
            "ts" | "mts" | "cts" => "typescript",
            "tsx" => "typescriptreact",
            "js" | "mjs" | "cjs" => "javascript",
            "jsx" => "javascriptreact",
            "go" => "go",
            "dart" => "dart",
            "c" | "h" => "c",
            "cc" | "cpp" | "cxx" | "hpp" | "hxx" => "cpp",
            "json" => "json",
            "toml" => "toml",
            _ => "plaintext",
        }
    }

    pub(crate) fn resolve_workspace_server(
        config: &LspConfig,
        workspace_root: &Path,
    ) -> Result<(String, LspServerConfig), LspClientError> {
        for &(marker, preferred_id) in WORKSPACE_SERVER_MARKERS {
            if workspace_root.join(marker).exists()
                && let Some(srv) = config.servers.get(preferred_id)
                && !srv.disabled
            {
                return Ok((preferred_id.to_owned(), srv.clone()));
            }
        }
        for (id, srv) in &config.servers {
            if !srv.disabled {
                return Ok((id.clone(), srv.clone()));
            }
        }
        Err(LspClientError::NoServerConfigured)
    }

    pub(crate) fn decode_rpc_result<R: DeserializeOwned>(
        server_name: &str,
        method: &str,
        resp: JsonRpcResponse,
    ) -> Result<R, LspClientError> {
        if let Some(err) = resp.error {
            return Err(LspClientError::Rpc {
                method: method.to_owned(),
                code: err.code,
                message: format!("{server_name}: {}", err.message),
            });
        }
        let Some(val) = resp.result else {
            return Err(LspClientError::Protocol(format!(
                "{server_name}: response to '{method}' contained neither result nor error"
            )));
        };
        serde_json::from_value(val).map_err(|err| {
            LspClientError::Protocol(format!(
                "{server_name}: failed decoding '{method}' response: {err}"
            ))
        })
    }

    pub(crate) async fn write_wire_frame<T: Serialize + Sync>(
        writer: &SharedWriter,
        server_name: &str,
        payload: &T,
    ) -> Result<(), LspClientError> {
        let bytes = encode_lsp_frame(payload)
            .map_err(|err| LspClientError::Protocol(format!("{server_name}: {err}")))?;
        let mut guard = writer.lock().await;
        let Some(sink) = guard.as_mut() else {
            return Err(LspClientError::Disconnected(format!(
                "{server_name}: {REASON_SESSION_CLOSED}"
            )));
        };
        let io_err = |err: std::io::Error| LspClientError::Io(format!("{server_name}: {err}"));
        sink.write_all(&bytes).await.map_err(io_err)?;
        let res = sink.flush().await.map_err(io_err);
        drop(guard);
        res
    }

    pub(crate) async fn run_reader<R>(shared: Arc<SessionShared>, writer: SharedWriter, reader: R)
    where
        R: AsyncRead + Send + Unpin + 'static,
    {
        let mut buf = BufReader::new(reader);
        loop {
            match read_lsp_frame(&mut buf).await {
                Ok(bytes) => match parse_incoming_message(&bytes) {
                    Ok(IncomingMessage::Response(resp)) => deliver_response(&shared, resp),
                    Ok(IncomingMessage::Notification { method, params }) => {
                        handle_notification(&shared, &method, params);
                    }
                    Ok(IncomingMessage::ServerRequest { id, method, params }) => {
                        answer_server_request(&shared.server_name, &writer, id, &method, params)
                            .await;
                    }
                    Err(err) => {
                        tracing::warn!(server = %shared.server_name, error = %err, "ignoring malformed LSP frame");
                    }
                },
                Err(LspFrameError::Eof) => {
                    shared.close_with(&LspClientError::Disconnected(format!(
                        "{}: {REASON_STREAM_CLOSED}",
                        shared.server_name
                    )));
                    return;
                }
                Err(err) => {
                    shared.close_with(&LspClientError::Protocol(format!(
                        "{}: {err}",
                        shared.server_name
                    )));
                    return;
                }
            }
        }
    }

    fn deliver_response(shared: &SessionShared, resp: JsonRpcResponse) {
        let Some(JsonRpcId::Number(id)) = resp.id else {
            tracing::debug!(server = %shared.server_name, "ignoring LSP response without numeric id");
            return;
        };
        let waiter = lock_mutex(&shared.pending, "pending").remove(&id);
        if let Some(tx) = waiter {
            if tx.send(Ok(resp)).is_err() {
                tracing::trace!(server = %shared.server_name, id, "LSP response arrived after timeout");
            }
        } else {
            tracing::debug!(server = %shared.server_name, id, "LSP response for unknown request id");
        }
    }

    fn handle_notification(
        shared: &SessionShared,
        method: &str,
        params: Option<serde_json::Value>,
    ) {
        if method == METHOD_PUBLISH_DIAGNOSTICS
            && let Some(raw) = params
        {
            match serde_json::from_value::<LspPublishDiagnosticsParams>(raw) {
                Ok(pub_diag) => {
                    let uri = pub_diag.uri;
                    let mut map = lock_mutex(&shared.diagnostics, "diagnostics");
                    if let Some(prev) = map.insert(uri.clone(), pub_diag.diagnostics) {
                        tracing::trace!(prev_count = prev.len(), "replaced cached LSP diagnostics");
                    }
                    drop(map);
                    let mut gens =
                        lock_mutex(&shared.diagnostics_gen_by_uri, "diagnostics_gen_by_uri");
                    let entry = gens.entry(uri).or_insert(0);
                    *entry = entry.wrapping_add(1);
                    drop(gens);
                    shared.diagnostics_notify.notify_waiters();
                }
                Err(err) => {
                    tracing::warn!(server = %shared.server_name, error = %err, "invalid publishDiagnostics payload");
                }
            }
        } else {
            tracing::trace!(server = %shared.server_name, method, "LSP server notification");
        }
    }

    async fn answer_server_request(
        server_name: &str,
        writer: &SharedWriter,
        id: JsonRpcId,
        method: &str,
        params: Option<serde_json::Value>,
    ) {
        let send_res = match method {
            METHOD_WORKSPACE_CONFIGURATION => {
                let count = match params {
                    Some(raw) => match serde_json::from_value::<ConfigurationParams>(raw) {
                        Ok(cfg) => cfg.items.len(),
                        Err(err) => {
                            tracing::debug!(server = %server_name, error = %err, "invalid workspace/configuration params");
                            0
                        }
                    },
                    None => 0,
                };
                let reply = ServerOkReply {
                    jsonrpc: JSONRPC_VERSION,
                    id,
                    result: vec![Option::<()>::None; count],
                };
                write_wire_frame(writer, server_name, &reply).await
            }
            METHOD_CLIENT_REGISTER_CAPABILITY
            | METHOD_CLIENT_UNREGISTER_CAPABILITY
            | METHOD_WORK_DONE_PROGRESS_CREATE => {
                let reply = ServerOkReply {
                    jsonrpc: JSONRPC_VERSION,
                    id,
                    result: Option::<()>::None,
                };
                write_wire_frame(writer, server_name, &reply).await
            }
            _ => {
                let reply = ServerErrReply {
                    jsonrpc: JSONRPC_VERSION,
                    id,
                    error: JsonRpcError {
                        code: JSONRPC_METHOD_NOT_FOUND,
                        message: format!("{REASON_UNSUPPORTED_METHOD}: {method}"),
                        data: None,
                    },
                };
                write_wire_frame(writer, server_name, &reply).await
            }
        };
        if let Err(err) = send_res {
            tracing::debug!(server = %server_name, method, error = %err, "failed replying to LSP server request");
        }
    }

    pub(crate) async fn drain_stderr(server_name: String, stderr: ChildStderr) {
        let mut lines = BufReader::new(stderr).lines();
        loop {
            match lines.next_line().await {
                Ok(Some(line)) => tracing::debug!(server = %server_name, "lsp stderr: {line}"),
                Ok(None) => return,
                Err(err) => {
                    tracing::debug!(server = %server_name, error = %err, "reading lsp stderr failed");
                    return;
                }
            }
        }
    }

    pub(crate) async fn reap_child(server_name: &str, child: &mut Child) {
        let grace = Duration::from_millis(GRACEFUL_SHUTDOWN_WAIT_MS);
        match tokio::time::timeout(grace, child.wait()).await {
            Ok(Ok(status)) => {
                tracing::debug!(server = %server_name, %status, "LSP server exited cleanly");
                return;
            }
            Ok(Err(e)) => tracing::debug!(server = %server_name, error = %e, "LSP wait failed"),
            Err(e) => tracing::debug!(server = %server_name, error = %e, "LSP exit timeout"),
        }
        if let Err(err) = child.start_kill() {
            tracing::debug!(server = %server_name, error = %err, "LSP start_kill failed");
        }
        let kill_wait = Duration::from_millis(KILL_REAP_WAIT_MS);
        match tokio::time::timeout(kill_wait, child.wait()).await {
            Ok(Ok(st)) => tracing::debug!(server = %server_name, %st, "LSP server reaped"),
            Ok(Err(e)) => tracing::warn!(server = %server_name, error = %e, "LSP reap failed"),
            Err(e) => tracing::warn!(server = %server_name, error = %e, "LSP stayed alive"),
        }
    }
}

//! Async stdio JSON-RPC 2.0 LSP session and multi-workspace [`LspClientManager`].

#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::HashMap,
    path::PathBuf,
    process::Stdio,
    sync::{
        Mutex,
        atomic::{AtomicI64, Ordering},
    },
    time::Duration,
};
use std::{
    fmt,
    path::Path,
    sync::{Arc, RwLock},
};

use flm_config::LspConfig;
#[cfg(not(target_arch = "wasm32"))]
use flm_config::LspServerConfig;
#[cfg(not(target_arch = "wasm32"))]
use serde::{Serialize, de::DeserializeOwned};
#[cfg(not(target_arch = "wasm32"))]
use tokio::{
    io::{AsyncRead, AsyncWrite, AsyncWriteExt},
    process::{Child, Command},
    sync::oneshot,
    task::JoinHandle,
};

#[cfg(target_arch = "wasm32")]
use super::tool::ERR_LSP_UNAVAILABLE_WASM;
#[cfg(not(target_arch = "wasm32"))]
use super::{
    METHOD_DID_CHANGE, METHOD_DID_OPEN, METHOD_EXIT, METHOD_INITIALIZE, METHOD_INITIALIZED,
    METHOD_SHUTDOWN,
    protocol::{
        JsonRpcNotification, JsonRpcRequest, LspDiagnostic, LspInitializeParams,
        LspVersionedTextDocumentItem, path_to_file_uri,
    },
    tool::dispatch_lsp_operation,
    wire::{
        ContentChange, DIAGNOSTICS_WAIT_MS, DidChangeParams, DidOpenParams, FIRST_LSP_REQUEST_ID,
        GRACEFUL_SHUTDOWN_WAIT_MS, INITIAL_DOCUMENT_VERSION, InitializedParams,
        REASON_CHANNEL_DROPPED, REASON_MISSING_PIPES, REASON_SESSION_CLOSED, SessionShared,
        SharedWriter, VersionedDocId, build_initialize_params, decode_rpc_result, drain_stderr,
        duration_to_ms, language_id_for_path, lock_mutex, reap_child, resolve_workspace_server,
        run_reader, write_wire_frame,
    },
};
use super::{
    read_lsp_config,
    tool::{LspOperation, LspToolOutput},
};
use crate::post_edit_hook::FileDiagnostic;

/// Default per-request LSP timeout in seconds (`15s`).
pub const DEFAULT_LSP_REQUEST_TIMEOUT_SECS: u64 = 15;
/// Default maximum items returned by [`LspClientManager::query`].
pub const DEFAULT_LSP_MAX_RESULTS: usize = 50;
/// Hard ceiling on `max_results` accepted by the LSP tool.
pub const MAX_LSP_RESULTS_LIMIT: usize = 500;

const DEFAULT_INCLUDE_DECLARATION: bool = true;

/// Typed error taxonomy for LSP session lifecycle and RPC execution.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LspClientError {
    /// LSP integration is disabled in configuration.
    #[error("LSP integration is disabled in configuration")]
    Disabled,
    /// No enabled language server matches the requested file path extension.
    #[error("no enabled LSP server configured for '{0}'")]
    NoServerForPath(String),
    /// No enabled language server exists in configuration.
    #[error("no enabled LSP server configured")]
    NoServerConfigured,
    /// Failed to spawn the configured LSP server binary.
    #[error("failed spawning LSP server: {0}")]
    SpawnFailed(String),
    /// LSP `initialize` / `initialized` handshake failed.
    #[error("LSP handshake failed: {0}")]
    HandshakeFailed(String),
    /// Stream or file I/O failure.
    #[error("LSP I/O error: {0}")]
    Io(String),
    /// Wire framing or JSON decoding violation.
    #[error("LSP protocol error: {0}")]
    Protocol(String),
    /// Server returned a JSON-RPC error response.
    #[error("LSP RPC error on '{method}' (code {code}): {message}")]
    Rpc {
        /// JSON-RPC method invoked.
        method: String,
        /// JSON-RPC error code.
        code: i64,
        /// Server error message.
        message: String,
    },
    /// Request exceeded its configured timeout.
    #[error("LSP request '{method}' timed out after {timeout_ms}ms")]
    Timeout {
        /// JSON-RPC method invoked.
        method: String,
        /// Timeout in milliseconds.
        timeout_ms: u64,
    },
    /// Underlying session disconnected or was shut down.
    #[error("LSP session disconnected: {0}")]
    Disconnected(String),
    /// Operation omitted a required parameter.
    #[error("missing required LSP argument: {0}")]
    MissingArgument(String),
    /// Supplied 1-based line or character offset was invalid (`0`).
    #[error("invalid 1-based LSP position: {0}")]
    InvalidPosition(String),
    /// Stdio LSP processes are unavailable on the current platform (e.g. `wasm32`).
    #[error("{0}")]
    UnsupportedPlatform(String),
}

/// Complete typed query descriptor passed to [`LspClientManager::query_with_options`].
#[derive(Debug, Clone, Copy)]
pub struct LspQueryRequest<'a> {
    /// LSP operation to invoke.
    pub operation: LspOperation,
    /// Canonical workspace root path.
    pub workspace_root: &'a Path,
    /// Optional resolved absolute file path inside `workspace_root`.
    pub path: Option<&'a Path>,
    /// Optional 1-based line number.
    pub line_1based: Option<u32>,
    /// Optional 1-based character/column number.
    pub col_1based: Option<u32>,
    /// Optional symbol query string (`workspace_symbols`).
    pub query: Option<&'a str>,
    /// Whether `find_references` includes the symbol declaration.
    pub include_declaration: bool,
    /// Maximum result entries returned before setting `truncated = true`.
    pub max_results: usize,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DocumentSyncAction {
    Opened,
    Changed,
    Unchanged,
}
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
struct OpenedDocument {
    version: i32,
    sha256: String,
}
/// Active stdio or duplex JSON-RPC 2.0 session with a single LSP server instance.
#[cfg(not(target_arch = "wasm32"))]
pub struct LspSession {
    server_name: String,
    request_timeout: Duration,
    shared: Arc<SessionShared>,
    writer: SharedWriter,
    next_id: AtomicI64,
    opened_docs: tokio::sync::Mutex<HashMap<String, OpenedDocument>>,
    reader_task: JoinHandle<()>,
    child: Mutex<Option<Child>>,
}
#[cfg(not(target_arch = "wasm32"))]
impl fmt::Debug for LspSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LspSession")
            .field("server_name", &self.server_name)
            .field("closed", &self.is_closed())
            .finish_non_exhaustive()
    }
}
#[cfg(not(target_arch = "wasm32"))]
impl Drop for LspSession {
    fn drop(&mut self) {
        self.reader_task.abort();
        let child_opt = lock_mutex(&self.child, "child").take();
        if let Some(mut child) = child_opt {
            if let Err(err) = child.start_kill() {
                tracing::debug!(server = %self.server_name, error = %err, "LSP kill on drop");
            }
            if let Err(err) = child.try_wait() {
                tracing::debug!(server = %self.server_name, error = %err, "LSP wait on drop");
            }
        }
    }
}
#[cfg(not(target_arch = "wasm32"))]
impl LspSession {
    /// Spawns a configured stdio LSP server process and completes `initialize` -> `initialized`.
    ///
    /// # Errors
    /// Returns [`LspClientError::SpawnFailed`] or [`LspClientError::HandshakeFailed`] on failure.
    pub async fn spawn(
        server_name: impl Into<String>,
        config: &LspServerConfig,
        workspace_root: &Path,
        request_timeout: Duration,
    ) -> Result<Self, LspClientError> {
        const SAFE_LSP_ENV_KEYS: &[&str] = &[
            "PATH",
            "HOME",
            "USER",
            "LOGNAME",
            "LANG",
            "LC_ALL",
            "TERM",
            "TMPDIR",
            "TEMP",
            "TMP",
            "RUSTUP_HOME",
            "CARGO_HOME",
            "GOPATH",
            "GOROOT",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
            "NODE_PATH",
            "SYSTEMROOT",
            "APPDATA",
            "LOCALAPPDATA",
            "USERPROFILE",
        ];
        let name = server_name.into();
        let mut cmd = Command::new(&config.command);
        cmd.env_clear();
        for key in SAFE_LSP_ENV_KEYS {
            if let Some(val) = std::env::var_os(key) {
                cmd.env(key, val);
            }
        }
        let mut child = cmd
            .args(&config.args)
            .envs(&config.env)
            .current_dir(workspace_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| {
                LspClientError::SpawnFailed(format!("{name} ({}): {e}", config.command))
            })?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            return Err(LspClientError::SpawnFailed(format!(
                "{name}: {REASON_MISSING_PIPES}"
            )));
        };
        if let Some(stderr) = child.stderr.take() {
            tokio::spawn(drain_stderr(name.clone(), stderr));
        }
        let init = build_initialize_params(workspace_root, config.initialization_options.clone());
        Self::from_streams(name, stdout, stdin, Some(child), init, request_timeout).await
    }

    /// Connects an [`LspSession`] over an arbitrary async stream pair (e.g. `tokio::io::duplex`).
    ///
    /// # Errors
    /// Returns [`LspClientError::HandshakeFailed`] if `initialize` or `initialized` fails.
    pub async fn connect_duplex<R, W>(
        server_name: impl Into<String>,
        workspace_root: &Path,
        reader: R,
        writer: W,
        initialization_options: Option<serde_json::Value>,
        request_timeout: Duration,
    ) -> Result<Self, LspClientError>
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        let init = build_initialize_params(workspace_root, initialization_options);
        Self::from_streams(
            server_name.into(),
            reader,
            writer,
            None,
            init,
            request_timeout,
        )
        .await
    }

    async fn from_streams<R, W>(
        server_name: String,
        reader: R,
        writer: W,
        child: Option<Child>,
        init: LspInitializeParams,
        request_timeout: Duration,
    ) -> Result<Self, LspClientError>
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        let shared = Arc::new(SessionShared::new(server_name.clone()));
        let writer: SharedWriter = Arc::new(tokio::sync::Mutex::new(Some(Box::new(writer))));
        let reader_task =
            tokio::spawn(run_reader(Arc::clone(&shared), Arc::clone(&writer), reader));
        let session = Self {
            server_name: server_name.clone(),
            request_timeout,
            shared,
            writer,
            next_id: AtomicI64::new(FIRST_LSP_REQUEST_ID),
            opened_docs: tokio::sync::Mutex::new(HashMap::new()),
            reader_task,
            child: Mutex::new(child),
        };
        let handshake = async {
            let res: serde_json::Value = session.request(METHOD_INITIALIZE, Some(&init)).await?;
            tracing::debug!(server = %server_name, ok = !res.is_null(), "LSP initialized");
            session
                .notify(METHOD_INITIALIZED, Some(&InitializedParams {}))
                .await
        };
        if let Err(err) = handshake.await {
            session.shutdown().await;
            return Err(LspClientError::HandshakeFailed(format!(
                "{server_name}: {err}"
            )));
        }
        Ok(session)
    }

    /// Returns `true` if the underlying stream closed or `shutdown()` ran.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.shared.closed_error().is_some()
    }

    fn clear_pending(&self, id: i64) {
        if lock_mutex(&self.shared.pending, "pending")
            .remove(&id)
            .is_none()
        {
            tracing::trace!(id, "LSP pending entry already removed");
        }
    }

    /// Sends a typed JSON-RPC 2.0 request and awaits the matching decoded response.
    ///
    /// # Errors
    /// Returns [`LspClientError`] on timeout, disconnect, JSON-RPC error, or decode failure.
    pub async fn request<P: Serialize + Sync, R: DeserializeOwned>(
        &self,
        method: &str,
        params: Option<&P>,
    ) -> Result<R, LspClientError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut pending = lock_mutex(&self.shared.pending, "pending");
            if let Some(err) = self.shared.closed_error() {
                return Err(err);
            }
            if let Some(prev) = pending.insert(id, tx) {
                let err = LspClientError::Protocol(format!("superseded id {id}"));
                if prev.send(Err(err)).is_err() {
                    tracing::trace!(id, "superseded LSP waiter gone");
                }
            }
            drop(pending);
        }
        let frame = JsonRpcRequest::new(id, method, params);
        if let Err(err) = write_wire_frame(&self.writer, &self.server_name, &frame).await {
            self.clear_pending(id);
            return Err(err);
        }
        match tokio::time::timeout(self.request_timeout, rx).await {
            Ok(Ok(Ok(resp))) => decode_rpc_result(&self.server_name, method, resp),
            Ok(Ok(Err(err))) => Err(err),
            Ok(Err(e)) => {
                tracing::debug!(error = %e, server = %self.server_name, "LSP channel closed");
                let msg = format!("{}: {REASON_CHANNEL_DROPPED}", self.server_name);
                Err(LspClientError::Disconnected(msg))
            }
            Err(elapsed) => {
                tracing::debug!(error = %elapsed, server = %self.server_name, method, "LSP timeout");
                self.clear_pending(id);
                let timeout_ms = duration_to_ms(self.request_timeout);
                Err(LspClientError::Timeout {
                    method: method.to_owned(),
                    timeout_ms,
                })
            }
        }
    }
    /// Sends a typed JSON-RPC 2.0 notification (no reply expected).
    ///
    /// # Errors
    /// Returns [`LspClientError`] if the session is closed or writing fails.
    pub async fn notify<P: Serialize + Sync>(
        &self,
        method: &str,
        params: Option<&P>,
    ) -> Result<(), LspClientError> {
        if let Some(err) = self.shared.closed_error() {
            return Err(err);
        }
        let frame = JsonRpcNotification::new(method, params);
        write_wire_frame(&self.writer, &self.server_name, &frame).await
    }
    pub(crate) async fn sync_document(
        &self,
        abs_path: &Path,
    ) -> Result<(String, DocumentSyncAction), LspClientError> {
        let text = tokio::fs::read_to_string(abs_path).await.map_err(|e| {
            LspClientError::Io(format!(
                "{}: '{}': {e}",
                self.server_name,
                abs_path.display()
            ))
        })?;
        let sha256 = crate::tools::fs::compute_sha256_hex(text.as_bytes());
        let uri = path_to_file_uri(abs_path);
        let mut docs = self.opened_docs.lock().await;
        if let Some(existing) = docs.get_mut(&uri) {
            if existing.sha256 == sha256 {
                drop(docs);
                return Ok((uri, DocumentSyncAction::Unchanged));
            }
            let version = existing.version.saturating_add(1);
            let params = DidChangeParams {
                text_document: VersionedDocId {
                    uri: uri.clone(),
                    version,
                },
                content_changes: vec![ContentChange { text }],
            };
            self.notify(METHOD_DID_CHANGE, Some(&params)).await?;
            existing.version = version;
            existing.sha256 = sha256;
            drop(docs);
            return Ok((uri, DocumentSyncAction::Changed));
        }
        let params = DidOpenParams {
            text_document: LspVersionedTextDocumentItem {
                uri: uri.clone(),
                language_id: language_id_for_path(abs_path).to_owned(),
                version: INITIAL_DOCUMENT_VERSION,
                text,
            },
        };
        self.notify(METHOD_DID_OPEN, Some(&params)).await?;
        let doc = OpenedDocument {
            version: INITIAL_DOCUMENT_VERSION,
            sha256,
        };
        if let Some(prev) = docs.insert(uri.clone(), doc) {
            tracing::debug!(uri = %uri, prev_version = prev.version, "replaced LSP doc");
        }
        drop(docs);
        Ok((uri, DocumentSyncAction::Opened))
    }
    /// Returns cached `textDocument/publishDiagnostics` entries currently stored for `uri`.
    #[must_use]
    pub fn cached_diagnostics(&self, uri: &str) -> Vec<LspDiagnostic> {
        match lock_mutex(&self.shared.diagnostics, "diagnostics").get(uri) {
            Some(items) => items.clone(),
            None => Vec::new(),
        }
    }
    /// Syncs `abs_path` and collects buffered `publishDiagnostics` for that file.
    ///
    /// # Errors
    /// Returns [`LspClientError`] if reading or syncing the document fails.
    pub async fn diagnostics_for_file(
        &self,
        abs_path: &Path,
    ) -> Result<(String, Vec<LspDiagnostic>), LspClientError> {
        let target_uri = path_to_file_uri(abs_path);
        let before_gen = self.shared.uri_diagnostics_gen(&target_uri);
        let (uri, action) = self.sync_document(abs_path).await?;
        if action != DocumentSyncAction::Unchanged {
            let deadline = tokio::time::Instant::now() + Duration::from_millis(DIAGNOSTICS_WAIT_MS);
            while self.shared.uri_diagnostics_gen(&uri) == before_gen {
                let notified = self.shared.diagnostics_notify.notified();
                tokio::pin!(notified);
                let armed = notified.as_mut().enable();
                tracing::trace!(server = %self.server_name, armed, "diagnostics waiter armed");
                if self.shared.uri_diagnostics_gen(&uri) != before_gen {
                    break;
                }
                let Some(rem) = deadline.checked_duration_since(tokio::time::Instant::now()) else {
                    break;
                };
                if let Err(el) = tokio::time::timeout(rem, notified).await {
                    tracing::debug!(server = %self.server_name, uri = %uri, error = %el, "no diagnostics in window");
                    break;
                }
            }
        }
        Ok((uri.clone(), self.cached_diagnostics(&uri)))
    }
    /// Gracefully shuts down the LSP session, closes stdin, and kills/reaps the child process.
    pub async fn shutdown(&self) {
        if !self.is_closed() {
            let short = Duration::from_millis(GRACEFUL_SHUTDOWN_WAIT_MS);
            let req = self.request::<InitializedParams, serde_json::Value>(METHOD_SHUTDOWN, None);
            match tokio::time::timeout(short, req).await {
                Ok(Ok(v)) => tracing::trace!(?v, server = %self.server_name, "LSP shutdown ok"),
                Ok(Err(e)) => tracing::debug!(server = %self.server_name, error = %e, "shutdown"),
                Err(el) => tracing::debug!(server = %self.server_name, error = %el, "shutdown t/o"),
            }
            if let Err(err) = self.notify::<InitializedParams>(METHOD_EXIT, None).await {
                tracing::debug!(server = %self.server_name, error = %err, "LSP exit failed");
            }
        }
        let msg = format!("{}: {REASON_SESSION_CLOSED}", self.server_name);
        self.shared.close_with(&LspClientError::Disconnected(msg));
        let mut writer = self.writer.lock().await;
        if let Some(mut sink) = writer.take()
            && let Err(err) = sink.shutdown().await
        {
            tracing::debug!(server = %self.server_name, error = %err, "LSP stdin shutdown failed");
        }
        drop(writer);
        self.reader_task.abort();
        let child = lock_mutex(&self.child, "child").take();
        if let Some(mut child) = child {
            reap_child(&self.server_name, &mut child).await;
        }
    }
}

/// Multi-workspace cache and dispatcher for active [`LspSession`] instances.
pub struct LspClientManager {
    config: Arc<RwLock<LspConfig>>,
    #[cfg(not(target_arch = "wasm32"))]
    sessions: tokio::sync::Mutex<HashMap<(PathBuf, String), Arc<LspSession>>>,
    #[cfg(not(target_arch = "wasm32"))]
    spawn_lock: tokio::sync::Mutex<()>,
}
impl fmt::Debug for LspClientManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LspClientManager").finish_non_exhaustive()
    }
}
impl Default for LspClientManager {
    fn default() -> Self {
        Self::with_default_config()
    }
}

impl LspClientManager {
    /// Creates an [`LspClientManager`] backed by a shared [`LspConfig`].
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn new(config: Arc<RwLock<LspConfig>>) -> Self {
        Self {
            config,
            sessions: tokio::sync::Mutex::new(HashMap::new()),
            spawn_lock: tokio::sync::Mutex::new(()),
        }
    }
    /// Creates an [`LspClientManager`] backed by a shared [`LspConfig`].
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn new(config: Arc<RwLock<LspConfig>>) -> Self {
        Self { config }
    }
    /// Creates an [`LspClientManager`] with default [`LspConfig`].
    #[must_use]
    pub fn with_default_config() -> Self {
        Self::new(Arc::new(RwLock::new(LspConfig::default())))
    }
    /// Returns the shared [`LspConfig`] handle.
    #[must_use]
    pub const fn config(&self) -> &Arc<RwLock<LspConfig>> {
        &self.config
    }
    /// Registers a pre-connected [`LspSession`] (for deterministic duplex tests or bridges).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn register_session(
        &self,
        workspace_root: PathBuf,
        server_name: impl Into<String>,
        session: Arc<LspSession>,
    ) {
        let key = (workspace_root, server_name.into());
        let old = { self.sessions.lock().await.insert(key, session) };
        if let Some(old) = old {
            old.shutdown().await;
        }
    }
    /// Executes an LSP query using this manager's active [`LspConfig`] and default limits.
    ///
    /// # Errors
    /// Returns [`LspClientError`] on invalid arguments, spawn/handshake failure, or RPC failure.
    pub async fn query(
        &self,
        operation: LspOperation,
        workspace_root: &Path,
        path: Option<&Path>,
        line_1based: Option<u32>,
        col_1based: Option<u32>,
        query_str: Option<&str>,
    ) -> Result<LspToolOutput, LspClientError> {
        let req = LspQueryRequest {
            operation,
            workspace_root,
            path,
            line_1based,
            col_1based,
            query: query_str,
            include_declaration: DEFAULT_INCLUDE_DECLARATION,
            max_results: DEFAULT_LSP_MAX_RESULTS,
        };
        self.query_with_options(req).await
    }
    /// Executes an [`LspQueryRequest`] using this manager's [`LspConfig`].
    ///
    /// # Errors
    /// Returns [`LspClientError`] on invalid arguments, missing server, or RPC failure.
    pub async fn query_with_options(
        &self,
        request: LspQueryRequest<'_>,
    ) -> Result<LspToolOutput, LspClientError> {
        let cfg = read_lsp_config(&self.config);
        self.query_with_config(&cfg, request).await
    }
    /// Executes an [`LspQueryRequest`] against an explicit [`LspConfig`] snapshot.
    ///
    /// # Errors
    /// Returns [`LspClientError`] on invalid arguments, missing server, or RPC failure.
    #[cfg(target_arch = "wasm32")]
    pub fn query_with_config(
        &self,
        _config: &LspConfig,
        _request: LspQueryRequest<'_>,
    ) -> std::future::Ready<Result<LspToolOutput, LspClientError>> {
        std::future::ready(Err(LspClientError::UnsupportedPlatform(
            ERR_LSP_UNAVAILABLE_WASM.to_owned(),
        )))
    }
    /// Executes an [`LspQueryRequest`] against an explicit [`LspConfig`] snapshot.
    ///
    /// # Errors
    /// Returns [`LspClientError`] on invalid arguments, missing server, or RPC failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn query_with_config(
        &self,
        config: &LspConfig,
        request: LspQueryRequest<'_>,
    ) -> Result<LspToolOutput, LspClientError> {
        let (name, session) = self
            .resolve_and_get_session(config, request.workspace_root, request.path)
            .await?;
        let cap = request.max_results.clamp(1, MAX_LSP_RESULTS_LIMIT);
        dispatch_lsp_operation(&session, name, &request, cap).await
    }
    /// Collects live LSP server diagnostics for `path` as [`FileDiagnostic`] entries.
    ///
    /// # Errors
    /// Returns [`LspClientError`] if no server is configured or document sync fails.
    pub async fn collect_server_diagnostics(
        &self,
        workspace_root: &Path,
        path: &Path,
    ) -> Result<Vec<FileDiagnostic>, LspClientError> {
        let diag_op = LspOperation::Diagnostics;
        let out = self
            .query(diag_op, workspace_root, Some(path), None, None, None)
            .await?;
        Ok(out
            .diagnostics
            .into_iter()
            .map(|d| FileDiagnostic {
                file: d.path,
                line: usize::try_from(d.line).map_or(1, |n| n.max(1)),
                column: usize::try_from(d.character).map_or(1, |n| n.max(1)),
                severity: d.severity,
                message: d.message,
                code: d.code,
            })
            .collect())
    }
    /// Shuts down and clears all cached language-server sessions.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn shutdown_all(&self) {
        let drained: Vec<Arc<LspSession>> =
            self.sessions.lock().await.drain().map(|(_, s)| s).collect();
        for session in drained {
            session.shutdown().await;
        }
    }
    /// Shuts down and clears all cached language-server sessions (no-op on `wasm32`).
    #[cfg(target_arch = "wasm32")]
    pub fn shutdown_all(&self) -> std::future::Ready<()> {
        std::future::ready(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    async fn resolve_and_get_session(
        &self,
        config: &LspConfig,
        workspace_root: &Path,
        path: Option<&Path>,
    ) -> Result<(String, Arc<LspSession>), LspClientError> {
        if !config.enabled {
            return Err(LspClientError::Disabled);
        }
        let (server_name, server_cfg) = if let Some(p) = path {
            match config.server_for_path(p) {
                Some((id, srv)) => (id.to_owned(), srv.clone()),
                None => return Err(LspClientError::NoServerForPath(p.display().to_string())),
            }
        } else {
            let active = self.sessions.lock().await.iter().find_map(|((r, n), s)| {
                (r == workspace_root && !s.is_closed()).then(|| (n.clone(), Arc::clone(s)))
            });
            if let Some(hit) = active {
                return Ok(hit);
            }
            resolve_workspace_server(config, workspace_root)?
        };
        let key = (workspace_root.to_path_buf(), server_name.clone());
        let _spawn_guard = self.spawn_lock.lock().await;
        let cached = {
            let mut guard = self.sessions.lock().await;
            let found = match guard.get(&key) {
                Some(existing) if !existing.is_closed() => Some(Arc::clone(existing)),
                Some(_) => {
                    if let Some(stale) = guard.remove(&key) {
                        tracing::debug!(server = %server_name, closed = stale.is_closed(), "evicted LSP");
                    }
                    None
                }
                None => None,
            };
            drop(guard);
            found
        };
        if let Some(session) = cached {
            return Ok((server_name, session));
        }
        let timeout = if config.timeout_ms > 0 {
            Duration::from_millis(config.timeout_ms)
        } else {
            Duration::from_secs(DEFAULT_LSP_REQUEST_TIMEOUT_SECS)
        };
        let spawned =
            Arc::new(LspSession::spawn(&server_name, &server_cfg, workspace_root, timeout).await?);
        let old = { self.sessions.lock().await.insert(key, Arc::clone(&spawned)) };
        if let Some(old) = old {
            old.shutdown().await;
        }
        Ok((server_name, spawned))
    }
}

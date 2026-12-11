//! Generic NDJSON JSON-RPC 2.0 client engine over any async byte-stream pair.
//!
//! [`JsonRpcClient`] owns a background reader task that demultiplexes incoming frames by request
//! id into per-request oneshot channels, answers server-initiated `ping` requests, rejects other
//! server-initiated requests with `-32601`, and records every frame in the shared
//! [`McpTrafficLog`]. [`stdio::StdioMcpTransport`](super::stdio::StdioMcpTransport) drives it
//! over child-process pipes; tests drive it over [`tokio::io::duplex`].

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicI64, Ordering},
    },
    time::{Duration, Instant},
};

use serde::{Serialize, de::DeserializeOwned};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader},
    sync::oneshot,
    task::JoinHandle,
};

use super::jsonrpc::{
    EmptyResult, IncomingFrame, InitializeParams, InitializeResult, JSONRPC_METHOD_NOT_FOUND,
    JsonRpcError, JsonRpcId, JsonRpcNotificationRef, JsonRpcRequest, JsonRpcRequestRef,
    JsonRpcResponse, MCP_ACCEPTED_PROTOCOL_VERSIONS, METHOD_INITIALIZE, METHOD_INITIALIZED,
    METHOD_PING, METHOD_TOOLS_CALL, METHOD_TOOLS_LIST, McpToolSpec, ToolsCallParamsRef,
    ToolsCallResult, ToolsListParams, ToolsListResult, parse_incoming_frame,
};
use crate::mcp::{
    error::McpError,
    log::{McpRpcLogEntry, McpTrafficLog, duration_millis},
};

/// Upper bound on `tools/list` pages followed before the cursor chain is declared cyclic.
const MAX_TOOLS_LIST_PAGES: usize = 64;

/// First request id handed out by a fresh client.
const FIRST_REQUEST_ID: i64 = 1;

/// Method label recorded for frames that could not be parsed.
const UNPARSEABLE_FRAME_METHOD: &str = "<unparseable>";

/// Reason recorded when the server closed its output stream.
const REASON_STREAM_CLOSED: &str = "server closed its output stream";

/// Reason recorded when the client itself tore the session down.
const REASON_CLIENT_CLOSED: &str = "client closed the session";

/// Reason recorded when a response channel vanished without a reply.
const REASON_CHANNEL_DROPPED: &str = "response channel dropped before a reply arrived";

/// Message returned to servers that call a method this client does not serve.
const UNSUPPORTED_SERVER_REQUEST_MESSAGE: &str = "method not supported by ferrislm MCP client";

/// Result slot delivered to a waiting request.
type PendingReply = Result<JsonRpcResponse, McpError>;

/// In-flight requests keyed by id.
type PendingMap = HashMap<JsonRpcId, oneshot::Sender<PendingReply>>;

/// Boxed sink shared by the request side (requests, notifications) and the reader task
/// (replies to server-initiated requests). `None` once the session is closed.
type SharedWriter = Arc<tokio::sync::Mutex<Option<Box<dyn AsyncWrite + Send + Unpin>>>>;

/// State shared between the request side and the reader task.
struct Shared {
    server_id: String,
    pending: Mutex<PendingMap>,
    /// Set exactly once when the reader task ends; every later request fails with it.
    closed: Mutex<Option<McpError>>,
    log: McpTrafficLog,
}

impl Shared {
    /// Fails every pending request with `error` and marks the session closed.
    fn close_with(&self, error: &McpError) {
        let drained: Vec<oneshot::Sender<PendingReply>> = {
            let mut pending = self.pending.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp framing pending mutex poisoned; recovering");
                poisoned.into_inner()
            });
            let mut closed = self.closed.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp framing closed mutex poisoned; recovering");
                poisoned.into_inner()
            });
            if closed.is_none() {
                *closed = Some(error.clone());
            }
            drop(closed);
            pending.drain().map(|(_, tx)| tx).collect()
        };
        for tx in drained {
            if tx.send(Err(error.clone())).is_err() {
                tracing::trace!(server_id = %self.server_id, "pending MCP request already gone");
            }
        }
    }

    /// Registers a waiter for `id` unless the session is already closed.
    fn register_pending(
        &self,
        id: JsonRpcId,
        tx: oneshot::Sender<PendingReply>,
    ) -> Result<(), McpError> {
        let mut pending = self.pending.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "mcp framing pending mutex poisoned; recovering");
            poisoned.into_inner()
        });
        let closed_err = self
            .closed
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp framing closed mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .clone();
        if let Some(err) = closed_err {
            return Err(err);
        }
        pending.insert(id, tx);
        drop(pending);
        Ok(())
    }

    fn take_pending(&self, id: &JsonRpcId) -> Option<oneshot::Sender<PendingReply>> {
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp framing pending mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .remove(id)
    }

    fn closed_error(&self) -> Option<McpError> {
        self.closed
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp framing closed mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .clone()
    }
}

/// NDJSON JSON-RPC 2.0 client bound to one server over one reader/writer pair.
pub struct JsonRpcClient {
    shared: Arc<Shared>,
    writer: SharedWriter,
    next_id: AtomicI64,
    timeout: Duration,
    reader_task: JoinHandle<()>,
    /// Result of the lazy `initialize` handshake; `None` until the first request.
    handshake: tokio::sync::Mutex<Option<InitializeResult>>,
}

impl fmt::Debug for JsonRpcClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsonRpcClient")
            .field("server_id", &self.shared.server_id)
            .field("timeout", &self.timeout)
            .field("closed", &self.shared.closed_error())
            .finish_non_exhaustive()
    }
}

impl Drop for JsonRpcClient {
    fn drop(&mut self) {
        self.reader_task.abort();
    }
}

impl JsonRpcClient {
    /// Binds a client for `server_id` to `reader`/`writer`, spawning the reader task on the
    /// current Tokio runtime. The MCP handshake is performed lazily on the first request.
    #[must_use]
    pub fn connect<R, W>(
        server_id: &str,
        reader: R,
        writer: W,
        log: McpTrafficLog,
        timeout: Duration,
    ) -> Self
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        let shared = Arc::new(Shared {
            server_id: server_id.to_owned(),
            pending: Mutex::new(HashMap::new()),
            closed: Mutex::new(None),
            log,
        });
        let writer: SharedWriter = Arc::new(tokio::sync::Mutex::new(Some(Box::new(writer))));
        let reader_task =
            tokio::spawn(run_reader(Arc::clone(&shared), Arc::clone(&writer), reader));
        Self {
            shared,
            writer,
            next_id: AtomicI64::new(FIRST_REQUEST_ID),
            timeout,
            reader_task,
            handshake: tokio::sync::Mutex::new(None),
        }
    }

    /// Identifier of the server this client speaks to.
    #[must_use]
    pub fn server_id(&self) -> &str {
        &self.shared.server_id
    }

    /// Per-request timeout.
    #[must_use]
    pub const fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Error that closed the session, if the reader task has ended.
    #[must_use]
    pub fn closed_error(&self) -> Option<McpError> {
        self.shared.closed_error()
    }

    /// Performs the `initialize` / `notifications/initialized` handshake once and returns the
    /// server's `initialize` result (cached for the session lifetime).
    ///
    /// # Errors
    /// Returns [`McpError`] if the request fails, times out, or the server selects a protocol
    /// version outside [`MCP_ACCEPTED_PROTOCOL_VERSIONS`].
    pub async fn initialize(&self) -> Result<InitializeResult, McpError> {
        let mut guard = self.handshake.lock().await;
        if let Some(done) = guard.as_ref() {
            return Ok(done.clone());
        }
        let init_params = InitializeParams::default();
        let result: InitializeResult = self
            .request_with_params(METHOD_INITIALIZE, Some(&init_params))
            .await?;
        if !result.is_protocol_version_accepted() {
            return Err(McpError::UnsupportedProtocolVersion {
                server_id: self.shared.server_id.clone(),
                version: result.protocol_version,
                supported: MCP_ACCEPTED_PROTOCOL_VERSIONS.join(", "),
            });
        }
        self.notify_with_params::<serde_json::Value>(METHOD_INITIALIZED, None)
            .await?;
        *guard = Some(result.clone());
        drop(guard);
        Ok(result)
    }

    /// Sends `ping` and waits for the empty acknowledgement.
    ///
    /// # Errors
    /// Returns [`McpError`] if the request fails or times out.
    pub async fn ping(&self) -> Result<(), McpError> {
        self.initialize().await?;
        let _ack: EmptyResult = self
            .request_with_params::<serde_json::Value, EmptyResult>(METHOD_PING, None)
            .await?;
        Ok(())
    }

    /// Fetches every `tools/list` page after ensuring the handshake completed.
    ///
    /// # Errors
    /// Returns [`McpError`] on transport failure, or [`McpError::ProtocolError`] when the cursor
    /// chain exceeds `MAX_TOOLS_LIST_PAGES` pages.
    pub async fn list_all_tools(&self) -> Result<Vec<McpToolSpec>, McpError> {
        self.initialize().await?;
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _page in 0..MAX_TOOLS_LIST_PAGES {
            let list_params = ToolsListParams {
                cursor: cursor.take(),
            };
            let page: ToolsListResult = self
                .request_with_params(METHOD_TOOLS_LIST, Some(&list_params))
                .await?;
            tools.extend(page.tools);
            match page.next_cursor {
                Some(next) => cursor = Some(next),
                None => return Ok(tools),
            }
        }
        Err(self.protocol_error(format!(
            "tools/list pagination exceeded {MAX_TOOLS_LIST_PAGES} pages without a final page"
        )))
    }

    /// Invokes `tools/call` for `tool_name` after ensuring the handshake completed, borrowing
    /// `tool_name` and `arguments` directly without intermediate heap clones (`L176.D.1`).
    ///
    /// # Errors
    /// Returns [`McpError`] on transport failure, timeout, or a JSON-RPC error reply.
    pub async fn call_tool(
        &self,
        tool_name: &str,
        arguments: &serde_json::Value,
    ) -> Result<ToolsCallResult, McpError> {
        self.initialize().await?;
        let params = ToolsCallParamsRef::new(tool_name, arguments);
        self.request_with_params(METHOD_TOOLS_CALL, Some(&params))
            .await
    }

    /// Sends a JSON-RPC request and decodes the `result` into `T`.
    ///
    /// # Errors
    /// Returns [`McpError::Timeout`] after [`Self::timeout`], [`McpError::Rpc`] for an error
    /// reply, [`McpError::ProtocolError`] for an undecodable result, or the session's closing
    /// error when the reader has ended.
    pub async fn request<T: DeserializeOwned>(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<T, McpError> {
        self.request_with_params(method, params.as_ref()).await
    }

    /// Sends a JSON-RPC request serializing borrowed `params` directly onto the wire without
    /// allocating an intermediate [`serde_json::Value`].
    ///
    /// # Errors
    /// Returns [`McpError::Timeout`], [`McpError::Rpc`], [`McpError::ProtocolError`], or the
    /// session's closing error when the reader has ended.
    pub async fn request_with_params<P: Serialize + Sync, T: DeserializeOwned>(
        &self,
        method: &str,
        params: Option<&P>,
    ) -> Result<T, McpError> {
        let id = JsonRpcId::Number(self.next_id.fetch_add(1, Ordering::Relaxed));
        let (tx, rx) = oneshot::channel();
        self.shared.register_pending(id.clone(), tx)?;
        let request = JsonRpcRequestRef::new(&id, method, params);
        self.shared
            .log
            .record(McpRpcLogEntry::outbound(self.server_id(), method, &request));
        let started = Instant::now();
        if let Err(err) = write_frame(&self.writer, &self.shared.server_id, &request).await {
            drop(self.shared.take_pending(&id));
            return Err(err);
        }
        match tokio::time::timeout(self.timeout, rx).await {
            Ok(Ok(Ok(response))) => {
                self.shared.log.record(McpRpcLogEntry::inbound(
                    self.server_id(),
                    method,
                    &response,
                    started.elapsed(),
                ));
                let value = response.into_result(self.server_id(), method)?;
                serde_json::from_value(value).map_err(|err| {
                    self.protocol_error(format!("cannot decode '{method}' result: {err}"))
                })
            }
            Ok(Ok(Err(err))) => Err(err),
            Ok(Err(recv_error)) => {
                tracing::debug!(error = %recv_error, server_id = %self.shared.server_id, "MCP response oneshot channel dropped");
                Err(McpError::Disconnected {
                    server_id: self.shared.server_id.clone(),
                    reason: REASON_CHANNEL_DROPPED.to_owned(),
                })
            }
            Err(elapsed) => {
                tracing::debug!(error = %elapsed, server_id = %self.shared.server_id, method, "MCP request timed out");
                drop(self.shared.take_pending(&id));
                let err = McpError::Timeout {
                    server_id: self.shared.server_id.clone(),
                    method: method.to_owned(),
                    timeout_ms: duration_millis(self.timeout),
                };
                self.shared.log.record(McpRpcLogEntry::inbound(
                    self.server_id(),
                    method,
                    &err.to_string(),
                    started.elapsed(),
                ));
                Err(err)
            }
        }
    }

    /// Sends a JSON-RPC notification (no reply expected).
    ///
    /// # Errors
    /// Returns [`McpError`] if the frame cannot be written or the session is closed.
    pub async fn notify(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<(), McpError> {
        self.notify_with_params(method, params.as_ref()).await
    }

    /// Sends a JSON-RPC notification borrowing `params` without cloning.
    ///
    /// # Errors
    /// Returns [`McpError`] if the frame cannot be written or the session is closed.
    pub async fn notify_with_params<P: Serialize + Sync>(
        &self,
        method: &str,
        params: Option<&P>,
    ) -> Result<(), McpError> {
        if let Some(err) = self.shared.closed_error() {
            return Err(err);
        }
        let notification = JsonRpcNotificationRef::new(method, params);
        self.shared.log.record(McpRpcLogEntry::outbound(
            self.server_id(),
            method,
            &notification,
        ));
        write_frame(&self.writer, &self.shared.server_id, &notification).await
    }

    /// Closes the session: drops the writer (signalling EOF to the server), stops the reader
    /// task, and fails every pending request with [`McpError::Disconnected`].
    pub async fn close(&self) {
        self.shared.close_with(&McpError::Disconnected {
            server_id: self.shared.server_id.clone(),
            reason: REASON_CLIENT_CLOSED.to_owned(),
        });
        let mut writer = self.writer.lock().await;
        if let Some(mut sink) = writer.take()
            && let Err(err) = sink.shutdown().await
        {
            tracing::debug!(server_id = %self.shared.server_id, error = %err, "MCP writer shutdown failed");
        }
        drop(writer);
        self.reader_task.abort();
    }

    fn protocol_error(&self, reason: String) -> McpError {
        McpError::ProtocolError {
            server_id: self.shared.server_id.clone(),
            reason,
        }
    }
}

/// Serializes `frame` as one NDJSON line and writes it to the shared sink.
async fn write_frame<T: Serialize + Sync>(
    writer: &SharedWriter,
    server_id: &str,
    frame: &T,
) -> Result<(), McpError> {
    let mut line = serde_json::to_string(frame).map_err(|err| McpError::ProtocolError {
        server_id: server_id.to_owned(),
        reason: format!("cannot encode JSON-RPC frame: {err}"),
    })?;
    line.push('\n');
    let mut guard = writer.lock().await;
    let Some(sink) = guard.as_mut() else {
        return Err(McpError::Disconnected {
            server_id: server_id.to_owned(),
            reason: REASON_CLIENT_CLOSED.to_owned(),
        });
    };
    let io_error = |err: std::io::Error| McpError::Transport {
        server_id: server_id.to_owned(),
        reason: err.to_string(),
    };
    sink.write_all(line.as_bytes()).await.map_err(io_error)?;
    let res = sink.flush().await.map_err(io_error);
    drop(guard);
    res
}

/// Reader task: demultiplexes frames until EOF or an I/O error, reusing a single line buffer (`L176.D.1`).
async fn run_reader<R>(shared: Arc<Shared>, writer: SharedWriter, reader: R)
where
    R: AsyncRead + Send + Unpin + 'static,
{
    let mut buf_reader = BufReader::new(reader);
    let mut line = String::new();
    loop {
        line.clear();
        match buf_reader.read_line(&mut line).await {
            Ok(0) => {
                shared.close_with(&McpError::Disconnected {
                    server_id: shared.server_id.clone(),
                    reason: REASON_STREAM_CLOSED.to_owned(),
                });
                return;
            }
            Ok(_bytes_read) => {
                let without_newline = line.trim_end_matches(['\r', '\n']);
                if without_newline.trim().is_empty() {
                    continue;
                }
                handle_line(&shared, &writer, without_newline).await;
            }
            Err(err) => {
                shared.close_with(&McpError::Transport {
                    server_id: shared.server_id.clone(),
                    reason: err.to_string(),
                });
                return;
            }
        }
    }
}

/// Routes one incoming frame.
async fn handle_line(shared: &Arc<Shared>, writer: &SharedWriter, line: &str) {
    match parse_incoming_frame(line) {
        Ok(IncomingFrame::Response(response)) => deliver_response(shared, response),
        Ok(IncomingFrame::Request(request)) => {
            shared.log.record(McpRpcLogEntry::inbound(
                &shared.server_id,
                &request.method,
                &request,
                Duration::ZERO,
            ));
            answer_server_request(shared, writer, request).await;
        }
        Ok(IncomingFrame::Notification(notification)) => {
            shared.log.record(McpRpcLogEntry::inbound(
                &shared.server_id,
                &notification.method,
                &notification,
                Duration::ZERO,
            ));
            tracing::debug!(
                server_id = %shared.server_id,
                method = %notification.method,
                "MCP server notification"
            );
        }
        Err(err) => {
            shared.log.record(McpRpcLogEntry::inbound(
                &shared.server_id,
                UNPARSEABLE_FRAME_METHOD,
                &line,
                Duration::ZERO,
            ));
            tracing::warn!(server_id = %shared.server_id, error = %err, "ignoring unparseable MCP frame");
        }
    }
}

/// Hands a response to the request waiting for its id.
fn deliver_response(shared: &Arc<Shared>, response: JsonRpcResponse) {
    let Some(id) = response.id.clone() else {
        tracing::warn!(server_id = %shared.server_id, "MCP response without id ignored");
        return;
    };
    match shared.take_pending(&id) {
        Some(tx) => {
            if tx.send(Ok(response)).is_err() {
                tracing::trace!(server_id = %shared.server_id, %id, "MCP request waiter gone (timed out)");
            }
        }
        None => {
            tracing::warn!(server_id = %shared.server_id, %id, "MCP response for unknown request id");
        }
    }
}

/// Answers a server-initiated request: `ping` with `{}`, anything else with `-32601`.
async fn answer_server_request(
    shared: &Arc<Shared>,
    writer: &SharedWriter,
    request: JsonRpcRequest,
) {
    let response = if request.method == METHOD_PING {
        match serde_json::to_value(EmptyResult {}) {
            Ok(empty) => JsonRpcResponse::success(Some(request.id), empty),
            Err(err) => JsonRpcResponse::failure(
                Some(request.id),
                JsonRpcError::new(JSONRPC_METHOD_NOT_FOUND, err.to_string()),
            ),
        }
    } else {
        JsonRpcResponse::failure(
            Some(request.id),
            JsonRpcError::new(
                JSONRPC_METHOD_NOT_FOUND,
                format!("{UNSUPPORTED_SERVER_REQUEST_MESSAGE}: {}", request.method),
            ),
        )
    };
    shared.log.record(McpRpcLogEntry::outbound(
        &shared.server_id,
        &request.method,
        &response,
    ));
    if let Err(err) = write_frame(writer, &shared.server_id, &response).await {
        tracing::warn!(server_id = %shared.server_id, error = %err, "failed answering MCP server request");
    }
}

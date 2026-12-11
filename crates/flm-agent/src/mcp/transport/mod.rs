//! Async transport abstraction over which the MCP client speaks to external servers.
//!
//! Concrete transports: [`stdio::StdioMcpTransport`] (child process, NDJSON over pipes),
//! `flm_chat::mcp_http_transport::HttpMcpTransport` (streamable HTTP), the in-process
//! `UniversalPeerNode` bridge, and test fixtures. Every implementation is spoken to through
//! [`McpServerTransport`]; nothing in the client fabricates tool results.

pub mod jsonrpc;

#[cfg(not(target_arch = "wasm32"))]
pub mod framing;
#[cfg(not(target_arch = "wasm32"))]
pub mod stdio;

use std::{fmt, future::Future, pin::Pin, time::Duration};

use serde::{Deserialize, Serialize};

use self::jsonrpc::{McpToolSpec, ToolsCallResult};
use super::error::McpError;

/// Default timeout for a single JSON-RPC request (handshake, `tools/list`, `tools/call`).
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum number of restart attempts made by [`restart_with_backoff`].
pub const MAX_RESTARTS: u32 = 3;

/// Delay before the first restart attempt; doubled after every failed attempt.
pub const BACKOFF_BASE: Duration = Duration::from_millis(500);

/// Boxed, `Send` future returned by every [`McpServerTransport`] method.
pub type McpTransportFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, McpError>> + Send + 'a>>;

/// Wire mechanism of a transport, reported by [`McpServerTransport::describe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportKind {
    /// Child process speaking NDJSON over stdin/stdout.
    Stdio,
    /// MCP streamable HTTP endpoint (`POST` JSON-RPC, JSON or SSE replies).
    StreamableHttp,
    /// Same-process bridge (no wire); used by the universal mesh peer node and tests.
    InProcess,
}

impl TransportKind {
    /// Stable lower-case label (`stdio` / `streamable_http` / `in_process`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stdio => "stdio",
            Self::StreamableHttp => "streamable_http",
            Self::InProcess => "in_process",
        }
    }
}

impl fmt::Display for TransportKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Human- and machine-readable description of how a transport reaches its server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportDescription {
    /// Wire mechanism.
    pub kind: TransportKind,
    /// Command line, URL, or in-process label (never contains secrets).
    pub endpoint: String,
}

impl TransportDescription {
    /// Builds a description for `kind` reaching `endpoint`.
    #[must_use]
    pub fn new(kind: TransportKind, endpoint: impl Into<String>) -> Self {
        Self {
            kind,
            endpoint: endpoint.into(),
        }
    }

    /// Description of an in-process transport labelled `label`.
    #[must_use]
    pub fn in_process(label: impl Into<String>) -> Self {
        Self::new(TransportKind::InProcess, label)
    }
}

impl fmt::Display for TransportDescription {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.kind, self.endpoint)
    }
}

/// Transport handler trait for an external MCP server capable of serving `tools/list` and
/// `tools/call`.
///
/// All methods are asynchronous and return boxed `Send` futures so that the trait stays
/// object-safe (`Arc<dyn McpServerTransport>` is what the client manager stores).
pub trait McpServerTransport: Send + Sync + fmt::Debug {
    /// Identifier of the server this transport speaks to.
    fn server_id(&self) -> &str;

    /// Describes the wire mechanism and endpoint (for status displays and diagnostics).
    fn describe(&self) -> TransportDescription;

    /// Query the server's `tools/list` endpoint (all pages) and return its raw tool definitions.
    ///
    /// # Errors
    /// Returns [`McpError`] if the transport fails, the handshake is rejected, or the server
    /// returns a malformed payload.
    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>>;

    /// Invoke a named tool on the MCP server (`tools/call`) and return its typed result.
    ///
    /// # Errors
    /// Returns [`McpError`] if the request cannot be delivered, times out, or the server answers
    /// with a JSON-RPC error. A tool-level failure (`isError: true`) is returned as `Ok` with
    /// [`ToolsCallResult::is_error`] set so the caller can render the server's message.
    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> McpTransportFuture<'a, ToolsCallResult>;

    /// Release the connection (close pipes, terminate the child process, drop the session).
    ///
    /// Transports that hold no external resources (in-process bridges) keep this no-op default.
    ///
    /// # Errors
    /// Returns [`McpError`] if teardown of an external resource fails.
    fn shutdown(&self) -> McpTransportFuture<'_, ()> {
        Box::pin(async { Ok(()) })
    }

    /// Tear down and re-establish the connection (re-spawn the process, redo the handshake).
    ///
    /// Transports that cannot be restarted keep this default, which reports
    /// [`McpError::RestartUnsupported`].
    ///
    /// # Errors
    /// Returns [`McpError::RestartUnsupported`] by default, or the restart failure.
    fn restart(&self) -> McpTransportFuture<'_, ()> {
        Box::pin(async move {
            Err(McpError::RestartUnsupported {
                server_id: self.server_id().to_owned(),
            })
        })
    }
}

/// Runs `tools/list` on `transport`, failing with [`McpError::Timeout`] after `timeout`.
///
/// # Errors
/// Returns the transport's error, or [`McpError::Timeout`] when discovery exceeds `timeout`.
pub async fn discover_with_timeout(
    transport: &dyn McpServerTransport,
    timeout: Duration,
) -> Result<Vec<McpToolSpec>, McpError> {
    match tokio::time::timeout(timeout, transport.list_tools()).await {
        Ok(result) => result,
        Err(elapsed) => {
            tracing::debug!(error = %elapsed, server_id = %transport.server_id(), "MCP tool discovery timed out");
            Err(McpError::Timeout {
                server_id: transport.server_id().to_owned(),
                method: jsonrpc::METHOD_TOOLS_LIST.to_owned(),
                timeout_ms: super::log::duration_millis(timeout),
            })
        }
    }
}

/// Restarts `transport` with exponential backoff (`BACKOFF_BASE`, doubled per attempt, at most
/// [`MAX_RESTARTS`] attempts).
///
/// # Errors
/// Returns [`McpError::RestartUnsupported`] immediately when the transport cannot restart, or
/// the last restart error after [`MAX_RESTARTS`] failed attempts.
pub async fn restart_with_backoff(transport: &dyn McpServerTransport) -> Result<(), McpError> {
    let mut delay = BACKOFF_BASE;
    let mut last_error = McpError::RestartUnsupported {
        server_id: transport.server_id().to_owned(),
    };
    for attempt in 0..MAX_RESTARTS {
        if attempt > 0 {
            tokio::time::sleep(delay).await;
            delay = delay.saturating_mul(2);
        }
        match transport.restart().await {
            Ok(()) => return Ok(()),
            Err(err @ McpError::RestartUnsupported { .. }) => return Err(err),
            Err(err) => {
                tracing::warn!(
                    server_id = transport.server_id(),
                    attempt = attempt.saturating_add(1),
                    error = %err,
                    "MCP transport restart failed"
                );
                last_error = err;
            }
        }
    }
    Err(last_error)
}

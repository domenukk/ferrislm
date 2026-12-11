//! Typed MCP client errors shared by transports, the client manager, and bridged tools.

/// Errors occurring during MCP client discovery, handshake, or JSON-RPC transport interaction.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpError {
    /// Requested server ID is not registered or connected.
    #[error("MCP server '{server_id}' is not registered or connected")]
    ServerNotConnected {
        /// Unregistered server identifier.
        server_id: String,
    },
    /// A transport is registered for the server but `tools/list` has not completed yet.
    #[error(
        "MCP server '{server_id}' is registered but its tools have not been discovered yet (run connect/refresh)"
    )]
    NotDiscovered {
        /// Server identifier.
        server_id: String,
    },
    /// Invalid or malformed JSON-RPC / MCP payload.
    #[error("MCP protocol error for server '{server_id}': {reason}")]
    ProtocolError {
        /// Server identifier.
        server_id: String,
        /// Detailed failure reason.
        reason: String,
    },
    /// The underlying byte transport (pipe, socket, HTTP connection) failed.
    #[error("MCP transport failure for server '{server_id}': {reason}")]
    Transport {
        /// Server identifier.
        server_id: String,
        /// Detailed failure reason.
        reason: String,
    },
    /// The server answered a request with a JSON-RPC error object.
    #[error("MCP server '{server_id}' returned JSON-RPC error {code} for '{method}': {message}")]
    Rpc {
        /// Server identifier.
        server_id: String,
        /// JSON-RPC method that failed.
        method: String,
        /// JSON-RPC error code.
        code: i64,
        /// JSON-RPC error message.
        message: String,
    },
    /// A request did not receive a response within the configured timeout.
    #[error("MCP request '{method}' to server '{server_id}' timed out after {timeout_ms} ms")]
    Timeout {
        /// Server identifier.
        server_id: String,
        /// JSON-RPC method that timed out.
        method: String,
        /// Timeout that elapsed, in milliseconds.
        timeout_ms: u64,
    },
    /// The stdio server process exited; pending requests were failed.
    #[error("MCP server '{server_id}' process exited ({})", describe_exit_code(*.code))]
    ServerExited {
        /// Server identifier.
        server_id: String,
        /// Process exit code when the OS reported one (`None` when killed by a signal).
        code: Option<i32>,
    },
    /// The transport is not connected (stream closed, never spawned, or shut down).
    #[error("MCP server '{server_id}' is disconnected: {reason}")]
    Disconnected {
        /// Server identifier.
        server_id: String,
        /// Human-readable reason.
        reason: String,
    },
    /// The server negotiated a protocol version this client does not speak.
    #[error(
        "MCP server '{server_id}' negotiated unsupported protocol version '{version}' (supported: {supported})"
    )]
    UnsupportedProtocolVersion {
        /// Server identifier.
        server_id: String,
        /// Version string returned by the server.
        version: String,
        /// Comma-separated list of versions this client accepts.
        supported: String,
    },
    /// Spawning the stdio child process failed.
    #[error("failed to spawn MCP server '{server_id}' command '{command}': {reason}")]
    Spawn {
        /// Server identifier.
        server_id: String,
        /// Executable that could not be started.
        command: String,
        /// OS error text.
        reason: String,
    },
    /// The server configuration is invalid for the requested transport.
    #[error("invalid MCP configuration for server '{server_id}': {reason}")]
    Configuration {
        /// Server identifier.
        server_id: String,
        /// Detailed failure reason.
        reason: String,
    },
    /// The tool is registered from a static catalog and has no live transport to execute against.
    #[error("MCP server '{server_id}' has no live transport (catalog-only registration)")]
    NoTransport {
        /// Server identifier.
        server_id: String,
    },
    /// The server executed the tool but reported `isError: true`.
    #[error("MCP tool '{tool_name}' on server '{server_id}' reported an error: {message}")]
    ToolFailed {
        /// Server identifier.
        server_id: String,
        /// Raw tool name on the server.
        tool_name: String,
        /// Rendered error text returned by the server.
        message: String,
    },
    /// The transport cannot be restarted (in-process or HTTP transports).
    #[error("MCP transport for server '{server_id}' does not support restart")]
    RestartUnsupported {
        /// Server identifier.
        server_id: String,
    },
}

impl McpError {
    /// Returns the server identifier this error refers to.
    #[must_use]
    pub fn server_id(&self) -> &str {
        match self {
            Self::ServerNotConnected { server_id }
            | Self::NotDiscovered { server_id }
            | Self::ProtocolError { server_id, .. }
            | Self::Transport { server_id, .. }
            | Self::Rpc { server_id, .. }
            | Self::Timeout { server_id, .. }
            | Self::ServerExited { server_id, .. }
            | Self::Disconnected { server_id, .. }
            | Self::UnsupportedProtocolVersion { server_id, .. }
            | Self::Spawn { server_id, .. }
            | Self::Configuration { server_id, .. }
            | Self::NoTransport { server_id }
            | Self::ToolFailed { server_id, .. }
            | Self::RestartUnsupported { server_id } => server_id,
        }
    }

    /// Returns `true` when the error means the connection is gone and a restart may help.
    #[must_use]
    pub const fn is_connection_lost(&self) -> bool {
        matches!(
            self,
            Self::ServerExited { .. } | Self::Disconnected { .. } | Self::Transport { .. }
        )
    }
}

/// Human-readable exit code fragment used in [`McpError::ServerExited`].
fn describe_exit_code(code: Option<i32>) -> String {
    match code {
        Some(c) => format!("exit code {c}"),
        None => "terminated by signal".to_owned(),
    }
}

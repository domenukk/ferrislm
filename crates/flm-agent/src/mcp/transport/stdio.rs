//! Stdio MCP transport: spawns the configured server command and speaks NDJSON JSON-RPC over
//! its stdin/stdout through [`JsonRpcClient`].
//!
//! Lifecycle: [`StdioMcpTransport::spawn`] starts the child (`kill_on_drop`), the MCP handshake
//! happens lazily on the first request, [`McpServerTransport::shutdown`] closes stdin, waits
//! briefly for a graceful exit and then kills, and [`McpServerTransport::restart`] re-spawns.
//! When the child exits, pending and later requests fail with [`McpError::ServerExited`].

use std::{collections::BTreeMap, process::Stdio, time::Duration};

use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::{Child, ChildStderr, Command},
};

use super::{
    DEFAULT_REQUEST_TIMEOUT, McpServerTransport, McpTransportFuture, TransportDescription,
    TransportKind,
    framing::JsonRpcClient,
    jsonrpc::{McpToolSpec, ToolsCallResult},
};
use crate::mcp::{error::McpError, log::McpTrafficLog};

/// How long to wait for the child to exit on its own after stdin is closed before killing it.
const GRACEFUL_EXIT_WAIT: Duration = Duration::from_secs(1);

/// How long to wait for the child to be reaped after `kill`.
const KILL_WAIT: Duration = Duration::from_secs(2);

/// How long to wait for the exit status when a request failed because the pipe closed, so the
/// error can carry the real exit code instead of a generic disconnect.
const EXIT_STATUS_GRACE: Duration = Duration::from_millis(250);

/// Reason recorded when a request is issued after `shutdown`.
const REASON_SHUT_DOWN: &str = "transport was shut down";

/// Reason recorded when the child was spawned without the expected pipes.
const REASON_MISSING_PIPES: &str = "child process was spawned without stdin/stdout pipes";

/// One live child process plus the JSON-RPC session bound to its pipes.
#[derive(Debug)]
struct StdioSession {
    client: JsonRpcClient,
    child: tokio::sync::Mutex<Child>,
}

/// Command line used to (re)spawn the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StdioServerCommand {
    /// Executable (e.g. `npx`, `uvx`, `flm`).
    pub command: String,
    /// Arguments passed to the executable.
    pub args: Vec<String>,
    /// Extra environment variables for the child.
    pub env: BTreeMap<String, String>,
}

impl StdioServerCommand {
    /// Builds a command line without extra environment.
    #[must_use]
    pub fn new(command: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            command: command.into(),
            args,
            env: BTreeMap::new(),
        }
    }

    /// Single-line rendering (`command arg1 arg2`) used in descriptions and errors.
    #[must_use]
    pub fn display_line(&self) -> String {
        let mut line = self.command.clone();
        for arg in &self.args {
            line.push(' ');
            line.push_str(arg);
        }
        line
    }
}

/// MCP transport over a child process's stdin/stdout.
#[derive(Debug)]
pub struct StdioMcpTransport {
    server_id: String,
    command: StdioServerCommand,
    timeout: Duration,
    log: McpTrafficLog,
    /// `None` after [`McpServerTransport::shutdown`] until [`McpServerTransport::restart`].
    session: tokio::sync::RwLock<Option<StdioSession>>,
}

impl StdioMcpTransport {
    /// Spawns `command` for `server_id` with [`DEFAULT_REQUEST_TIMEOUT`].
    ///
    /// Must be called from within a Tokio runtime (the child is registered with the reactor).
    ///
    /// # Errors
    /// Returns [`McpError::Spawn`] if the executable cannot be started.
    pub fn spawn(
        server_id: &str,
        command: StdioServerCommand,
        log: McpTrafficLog,
    ) -> Result<Self, McpError> {
        Self::spawn_with_timeout(server_id, command, log, DEFAULT_REQUEST_TIMEOUT)
    }

    /// Spawns `command` for `server_id` with an explicit per-request `timeout`.
    ///
    /// # Errors
    /// Returns [`McpError::Spawn`] if the executable cannot be started.
    pub fn spawn_with_timeout(
        server_id: &str,
        command: StdioServerCommand,
        log: McpTrafficLog,
        timeout: Duration,
    ) -> Result<Self, McpError> {
        let session = start_session(server_id, &command, &log, timeout)?;
        Ok(Self {
            server_id: server_id.to_owned(),
            command,
            timeout,
            log,
            session: tokio::sync::RwLock::new(Some(session)),
        })
    }

    /// Command line this transport spawns.
    #[must_use]
    pub const fn command(&self) -> &StdioServerCommand {
        &self.command
    }

    /// Read-locks the live session, failing with [`McpError::Disconnected`] after `shutdown`.
    async fn session(&self) -> Result<tokio::sync::RwLockReadGuard<'_, StdioSession>, McpError> {
        let guard = self.session.read().await;
        tokio::sync::RwLockReadGuard::try_map(guard, Option::as_ref).map_err(|_absent| {
            McpError::Disconnected {
                server_id: self.server_id.clone(),
                reason: REASON_SHUT_DOWN.to_owned(),
            }
        })
    }

    /// Terminates the current session, if any: close stdin, wait for a graceful exit, then kill.
    async fn terminate_session(&self) {
        let taken = self.session.write().await.take();
        let Some(session) = taken else {
            return;
        };
        session.client.close().await;
        let mut child = session.child.lock().await;
        match tokio::time::timeout(GRACEFUL_EXIT_WAIT, child.wait()).await {
            Ok(Ok(status)) => {
                tracing::debug!(server_id = %self.server_id, %status, "MCP server exited after stdin close");
                return;
            }
            Ok(Err(err)) => {
                tracing::debug!(server_id = %self.server_id, error = %err, "waiting for MCP server failed");
            }
            Err(elapsed) => {
                tracing::debug!(server_id = %self.server_id, error = %elapsed, "MCP server did not exit on stdin close; killing");
            }
        }
        if let Err(err) = child.start_kill() {
            tracing::debug!(server_id = %self.server_id, error = %err, "kill of MCP server failed");
        }
        match tokio::time::timeout(KILL_WAIT, child.wait()).await {
            Ok(Ok(status)) => {
                tracing::debug!(server_id = %self.server_id, %status, "MCP server killed");
            }
            Ok(Err(err)) => {
                tracing::warn!(server_id = %self.server_id, error = %err, "reaping killed MCP server failed");
            }
            Err(elapsed) => {
                tracing::warn!(server_id = %self.server_id, error = %elapsed, "MCP server did not exit after kill");
            }
        }
    }
}

impl McpServerTransport for StdioMcpTransport {
    fn server_id(&self) -> &str {
        &self.server_id
    }

    fn describe(&self) -> TransportDescription {
        TransportDescription::new(TransportKind::Stdio, self.command.display_line())
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        Box::pin(async move {
            let session = self.session().await?;
            let result = session.client.list_all_tools().await;
            let refined = refine_result(&session, result).await;
            drop(session);
            refined
        })
    }

    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> McpTransportFuture<'a, ToolsCallResult> {
        Box::pin(async move {
            let session = self.session().await?;
            let result = session.client.call_tool(tool_name, arguments).await;
            let refined = refine_result(&session, result).await;
            drop(session);
            refined
        })
    }

    fn shutdown(&self) -> McpTransportFuture<'_, ()> {
        Box::pin(async move {
            self.terminate_session().await;
            Ok(())
        })
    }

    fn restart(&self) -> McpTransportFuture<'_, ()> {
        Box::pin(async move {
            self.terminate_session().await;
            let session = start_session(&self.server_id, &self.command, &self.log, self.timeout)?;
            *self.session.write().await = Some(session);
            Ok(())
        })
    }
}

/// Spawns the child and binds a [`JsonRpcClient`] to its pipes.
fn start_session(
    server_id: &str,
    command: &StdioServerCommand,
    log: &McpTrafficLog,
    timeout: Duration,
) -> Result<StdioSession, McpError> {
    let spawn_error = |reason: String| McpError::Spawn {
        server_id: server_id.to_owned(),
        command: command.display_line(),
        reason,
    };
    let mut child = Command::new(&command.command)
        .args(&command.args)
        .envs(&command.env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|err| spawn_error(err.to_string()))?;
    let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        return Err(spawn_error(REASON_MISSING_PIPES.to_owned()));
    };
    if let Some(stderr) = child.stderr.take() {
        tokio::spawn(forward_stderr(server_id.to_owned(), stderr));
    }
    let client = JsonRpcClient::connect(server_id, stdout, stdin, log.clone(), timeout);
    Ok(StdioSession {
        client,
        child: tokio::sync::Mutex::new(child),
    })
}

/// Forwards the child's stderr lines to tracing so server logs are neither lost nor block the
/// pipe.
async fn forward_stderr(server_id: String, stderr: ChildStderr) {
    let mut lines = BufReader::new(stderr).lines();
    loop {
        match lines.next_line().await {
            Ok(Some(line)) => tracing::debug!(server_id = %server_id, "mcp-server stderr: {line}"),
            Ok(None) => return,
            Err(err) => {
                tracing::debug!(server_id = %server_id, error = %err, "reading MCP server stderr failed");
                return;
            }
        }
    }
}

/// Passes successes and ordinary errors through; a pipe-closed error becomes
/// [`McpError::ServerExited`] carrying the real exit code when the child has exited.
async fn refine_result<T>(
    session: &StdioSession,
    result: Result<T, McpError>,
) -> Result<T, McpError> {
    let original = match result {
        Ok(value) => return Ok(value),
        Err(err) if err.is_connection_lost() => err,
        Err(err) => return Err(err),
    };
    let mut child = session.child.lock().await;
    match tokio::time::timeout(EXIT_STATUS_GRACE, child.wait()).await {
        Ok(Ok(status)) => Err(McpError::ServerExited {
            server_id: original.server_id().to_owned(),
            code: status.code(),
        }),
        Ok(Err(wait_err)) => {
            tracing::debug!(
                server_id = %original.server_id(),
                error = %wait_err,
                "waiting for the exited MCP server failed; reporting the original error"
            );
            Err(original)
        }
        Err(elapsed) => {
            tracing::debug!(
                server_id = %original.server_id(),
                grace = ?EXIT_STATUS_GRACE,
                error = %elapsed,
                "MCP server did not exit within the grace period; reporting the original error"
            );
            Err(original)
        }
    }
}

//! [`McpRegisteredTool`]: a [`crate::tool::Tool`] bridging one MCP server tool into the
//! `ToolRegistry` under the canonical name `mcp__{server}__{tool}` (`L79.A.1`).
//!
//! Execution always goes through the server's live [`McpServerTransport`]; a catalog-only
//! registration (no transport) fails with [`ToolError::Unavailable`] instead of echoing the
//! arguments back.

use std::sync::Arc;

use super::{
    consent::{
        ConsentStore, ConsentVerdict, McpToolAccessMode, McpToolAnnotations,
        compute_mcp_tool_sha256, strip_server_prefix, verify_consent,
    },
    error::McpError,
    transport::{
        McpServerTransport, TransportDescription, jsonrpc::ToolsCallResult, restart_with_backoff,
    },
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    types::ToolName,
};

/// Dynamic [`Tool`] adapter for an MCP server tool registered as `mcp__{server}__{tool}` (`L79.A.1`).
#[derive(Debug)]
pub struct McpRegisteredTool {
    canonical_name: ToolName,
    server_id: String,
    raw_tool_name: String,
    spec: ToolSpec,
    access_mode: McpToolAccessMode,
    annotations: Option<McpToolAnnotations>,
    expected_sha256_hex: String,
    consents: ConsentStore,
    transport: Option<Arc<dyn McpServerTransport>>,
}

impl McpRegisteredTool {
    /// Builds the bridge for `raw_tool_name` on `server_id`.
    #[must_use]
    pub fn new(
        server_id: &str,
        raw_tool_name: &str,
        spec: ToolSpec,
        access_mode: McpToolAccessMode,
        expected_sha256_hex: String,
        consents: ConsentStore,
        transport: Option<Arc<dyn McpServerTransport>>,
    ) -> Self {
        Self {
            canonical_name: spec.name.clone(),
            server_id: server_id.to_owned(),
            raw_tool_name: raw_tool_name.to_owned(),
            spec,
            access_mode,
            annotations: None,
            expected_sha256_hex,
            consents,
            transport,
        }
    }

    /// Attaches MCP 2025-03-26 [`McpToolAnnotations`] (`readOnlyHint`, `destructiveHint`) to this bridged tool (`L139.D.1`).
    #[must_use]
    pub const fn with_annotations(mut self, annotations: Option<McpToolAnnotations>) -> Self {
        self.annotations = annotations;
        self
    }

    /// Optional MCP tool annotations (`readOnlyHint`, `destructiveHint`) advertised by the server (`L139.D.1`).
    #[must_use]
    pub const fn annotations(&self) -> Option<&McpToolAnnotations> {
        self.annotations.as_ref()
    }

    /// Server this tool belongs to.
    #[must_use]
    pub fn server_id(&self) -> &str {
        &self.server_id
    }

    /// Tool name as the server knows it (without the `mcp__{server}__` prefix).
    #[must_use]
    pub fn raw_tool_name(&self) -> &str {
        &self.raw_tool_name
    }

    /// Configured or inferred access mode.
    #[must_use]
    pub const fn access_mode(&self) -> McpToolAccessMode {
        self.access_mode
    }

    /// SHA-256 digest of the schema this tool was registered with.
    #[must_use]
    pub fn expected_sha256_hex(&self) -> &str {
        &self.expected_sha256_hex
    }

    /// Description of the live transport backing this MCP tool, if connected.
    #[must_use]
    pub fn transport_description(&self) -> Option<TransportDescription> {
        self.transport.as_deref().map(McpServerTransport::describe)
    }

    /// Verifies the write-capable consent against the server's *live* schema.
    ///
    /// The transport is asked for `tools/list` again so a schema that drifted since consent was
    /// granted is rejected even before the call is made.
    async fn verify_write_consent(
        &self,
        transport: &dyn McpServerTransport,
    ) -> Result<(), ToolError> {
        let live_tools = transport
            .list_tools()
            .await
            .map_err(|err| self.map_mcp_error(err))?;
        let Some(live_spec) = live_tools
            .into_iter()
            .find(|spec| strip_server_prefix(&self.server_id, &spec.name) == self.raw_tool_name)
        else {
            return Err(ToolError::NotFound {
                name: self.canonical_name.clone(),
                detail: format!(
                    "server '{}' no longer advertises tool '{}'",
                    self.server_id, self.raw_tool_name
                ),
            });
        };
        let live_sha256 = compute_mcp_tool_sha256(&self.server_id, &live_spec);
        let record = self
            .consents
            .lookup(self.canonical_name.as_str(), &self.server_id);
        match verify_consent(record.as_ref(), &live_sha256, &self.expected_sha256_hex) {
            ConsentVerdict::Verified => Ok(()),
            ConsentVerdict::Rejected {
                live_sha256,
                registered_sha256,
                consented_sha256,
            } => Err(ToolError::ExecutionFailed {
                name: self.canonical_name.clone(),
                message: format!(
                    "SHA-256 ConsentRecord verification failed for write-capable MCP tool '{}' (live_sha256={live_sha256}, registered_sha256={registered_sha256}, consented_sha256={})",
                    self.canonical_name,
                    consented_sha256.as_deref().unwrap_or("<none>")
                ),
            }),
        }
    }

    /// Calls the tool, restarting the transport once (with backoff) if the connection was lost.
    async fn call_with_recovery(
        &self,
        transport: &dyn McpServerTransport,
        args: &serde_json::Value,
    ) -> Result<ToolsCallResult, McpError> {
        match transport.call_tool(&self.raw_tool_name, args).await {
            Ok(result) => Ok(result),
            Err(err) if err.is_connection_lost() => {
                tracing::warn!(
                    server_id = %self.server_id,
                    tool = %self.raw_tool_name,
                    error = %err,
                    "MCP connection lost during tools/call; restarting transport"
                );
                restart_with_backoff(transport)
                    .await
                    .map_err(|restart_err| {
                        if matches!(restart_err, McpError::RestartUnsupported { .. }) {
                            err
                        } else {
                            restart_err
                        }
                    })?;
                transport.call_tool(&self.raw_tool_name, args).await
            }
            Err(err) => Err(err),
        }
    }

    /// Maps a transport error onto the closest [`ToolError`] so the agent loop and the model see
    /// a truthful category (timeout vs. unavailable vs. failed).
    fn map_mcp_error(&self, err: McpError) -> ToolError {
        let name = self.canonical_name.clone();
        match err {
            McpError::Timeout { timeout_ms, .. } => ToolError::Timeout { name, timeout_ms },
            McpError::Disconnected { .. }
            | McpError::ServerExited { .. }
            | McpError::NoTransport { .. }
            | McpError::ServerNotConnected { .. }
            | McpError::Spawn { .. }
            | McpError::Transport { .. } => ToolError::Unavailable {
                name,
                detail: err.to_string(),
            },
            other => ToolError::ExecutionFailed {
                name,
                message: other.to_string(),
            },
        }
    }

    /// Converts the server's typed result into the registry observation: `structuredContent`
    /// when present, otherwise the rendered text; `isError` becomes a typed failure.
    fn observation_from_result(
        &self,
        result: ToolsCallResult,
    ) -> Result<serde_json::Value, ToolError> {
        if result.is_error {
            return Err(ToolError::ExecutionFailed {
                name: self.canonical_name.clone(),
                message: McpError::ToolFailed {
                    server_id: self.server_id.clone(),
                    tool_name: self.raw_tool_name.clone(),
                    message: result.rendered_text(),
                }
                .to_string(),
            });
        }
        Ok(match result.structured_content {
            Some(structured) => structured,
            None => serde_json::Value::String(result.rendered_text()),
        })
    }
}

impl Tool for McpRegisteredTool {
    fn name(&self) -> &ToolName {
        &self.canonical_name
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        match self.access_mode {
            McpToolAccessMode::ReadOnly => Permission::Network,
            McpToolAccessMode::WriteCapable => Permission::Dangerous,
        }
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::ExternalMcp
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let Some(transport) = self.transport.as_deref() else {
                return Err(self.map_mcp_error(McpError::NoTransport {
                    server_id: self.server_id.clone(),
                }));
            };
            if self.access_mode == McpToolAccessMode::WriteCapable {
                self.verify_write_consent(transport).await?;
            }
            let result = self
                .call_with_recovery(transport, args)
                .await
                .map_err(|err| self.map_mcp_error(err))?;
            self.observation_from_result(result)
        })
    }
}

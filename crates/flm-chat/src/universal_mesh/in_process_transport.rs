//! In-process [`McpServerTransport`] implementation for [`UniversalPeerNode`] (`B-10`).

#![forbid(unsafe_code)]

use flm_agent::mcp::{
    McpError, McpServerTransport, McpToolSpec, McpTransportFuture, ToolsCallResult,
    TransportDescription,
    transport::jsonrpc::{
        JSONRPC_VERSION, JsonRpcError, METHOD_TOOLS_CALL, METHOD_TOOLS_LIST, ToolsListResult,
    },
};
use serde::Serialize;
use serde_json::Value;

use super::{McpJsonRpcRequest, McpJsonRpcResponse, UniversalPeerNode};

const IN_PROCESS_REQUEST_ID: i64 = 1;

/// Unwraps a peer JSON-RPC response into its `result`, mapping `error` to [`McpError::Rpc`].
fn peer_rpc_result(
    server_id: &str,
    method: &str,
    response: McpJsonRpcResponse,
) -> Result<Value, McpError> {
    match (response.result, response.error) {
        (Some(result), _) => Ok(result),
        (None, Some(error)) => {
            let error: JsonRpcError =
                serde_json::from_value(error).map_err(|err| McpError::ProtocolError {
                    server_id: server_id.to_owned(),
                    reason: format!(
                        "peer error for '{method}' is not a JSON-RPC error object: {err}"
                    ),
                })?;
            Err(McpError::Rpc {
                server_id: server_id.to_owned(),
                method: method.to_owned(),
                code: error.code,
                message: error.message,
            })
        }
        (None, None) => Err(McpError::ProtocolError {
            server_id: server_id.to_owned(),
            reason: format!("peer response to '{method}' carries neither result nor error"),
        }),
    }
}

#[derive(Serialize)]
struct InProcessMcpAuthMeta<'a> {
    #[serde(rename = "authToken")]
    auth_token: &'a str,
}

#[derive(Serialize)]
struct InProcessToolsListParams<'a> {
    #[serde(rename = "_meta")]
    meta: InProcessMcpAuthMeta<'a>,
}

#[derive(Serialize)]
struct InProcessToolsCallParams<'a> {
    name: &'a str,
    arguments: &'a Value,
    #[serde(rename = "_meta")]
    meta: InProcessMcpAuthMeta<'a>,
}

impl McpServerTransport for UniversalPeerNode {
    fn server_id(&self) -> &str {
        &self.node_label
    }

    fn describe(&self) -> TransportDescription {
        TransportDescription::in_process(format!("universal-peer:{}", self.node_label))
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        Box::pin(async move {
            let auth_token = self.effective_auth_token();
            let params = serde_json::to_value(InProcessToolsListParams {
                meta: InProcessMcpAuthMeta {
                    auth_token: &auth_token,
                },
            })
            .map_err(|err| McpError::ProtocolError {
                server_id: self.node_label.clone(),
                reason: format!("cannot encode peer tools/list params: {err}"),
            })?;
            let response = self
                .handle_mcp_jsonrpc(McpJsonRpcRequest {
                    jsonrpc: JSONRPC_VERSION.to_owned(),
                    id: Value::from(IN_PROCESS_REQUEST_ID),
                    method: METHOD_TOOLS_LIST.to_owned(),
                    params,
                })
                .await;
            let result = peer_rpc_result(&self.node_label, METHOD_TOOLS_LIST, response)?;
            let page: ToolsListResult =
                serde_json::from_value(result).map_err(|err| McpError::ProtocolError {
                    server_id: self.node_label.clone(),
                    reason: format!("cannot decode peer tools/list result: {err}"),
                })?;
            Ok(page.tools)
        })
    }

    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a Value,
    ) -> McpTransportFuture<'a, ToolsCallResult> {
        Box::pin(async move {
            let auth_token = self.effective_auth_token();
            let params = serde_json::to_value(InProcessToolsCallParams {
                name: tool_name,
                arguments,
                meta: InProcessMcpAuthMeta {
                    auth_token: &auth_token,
                },
            })
            .map_err(|err| McpError::ProtocolError {
                server_id: self.node_label.clone(),
                reason: format!("cannot encode peer tools/call params: {err}"),
            })?;
            let response = self
                .handle_mcp_jsonrpc(McpJsonRpcRequest {
                    jsonrpc: JSONRPC_VERSION.to_owned(),
                    id: Value::from(IN_PROCESS_REQUEST_ID),
                    method: METHOD_TOOLS_CALL.to_owned(),
                    params,
                })
                .await;
            let result = peer_rpc_result(&self.node_label, METHOD_TOOLS_CALL, response)?;
            serde_json::from_value(result).map_err(|err| McpError::ProtocolError {
                server_id: self.node_label.clone(),
                reason: format!("cannot decode peer tools/call result: {err}"),
            })
        })
    }
}

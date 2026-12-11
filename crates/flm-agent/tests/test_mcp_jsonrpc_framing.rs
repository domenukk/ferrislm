// verification-level: V5
#![forbid(unsafe_code)]
//! JSON-RPC framing tests for the MCP client engine (`L84.B.1`).
//!
//! A scripted NDJSON server runs on the far end of a [`tokio::io::duplex`] pipe — no child
//! process, no Python fixture — and every assertion is on the bytes the client really sent or
//! the typed errors it really surfaced.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_agent::mcp::{
    MCP_CLIENT_NAME, MCP_PROTOCOL_VERSION, McpError, McpRpcDirection, McpTrafficLog,
    transport::{
        framing::JsonRpcClient,
        jsonrpc::{
            IncomingFrame, JSONRPC_INVALID_PARAMS, JSONRPC_VERSION, JsonRpcError, JsonRpcId,
            JsonRpcRequest, JsonRpcResponse, METHOD_INITIALIZE, METHOD_INITIALIZED, METHOD_PING,
            METHOD_TOOLS_CALL, METHOD_TOOLS_LIST, McpToolSpec, ToolsCallResult, ToolsListResult,
            parse_incoming_frame,
        },
    },
};
use serde::Deserialize;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream},
    sync::Mutex,
};

const SERVER_ID: &str = "scripted";
const PIPE_CAPACITY: usize = 64 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const SHORT_TIMEOUT: Duration = Duration::from_millis(200);
const PAGE_CURSOR: &str = "page-2";
const TOOL_ECHO: &str = "echo";
const TOOL_SECOND: &str = "second";
const ARG_KEY: &str = "payload";
const ARG_VALUE: &str = "hello over duplex";
const RPC_ERROR_MESSAGE: &str = "scripted failure";
const SERVER_PING_ID: i64 = 9_001;

/// Every frame the scripted server received, in order.
type FrameLog = Arc<Mutex<Vec<IncomingFrame>>>;

/// Typed view of the `initialize` params the client sends.
#[derive(Debug, Deserialize)]
struct SeenInitializeParams {
    #[serde(rename = "protocolVersion")]
    protocol_version: String,
    #[serde(rename = "clientInfo")]
    client_info: SeenClientInfo,
}

#[derive(Debug, Deserialize)]
struct SeenClientInfo {
    name: String,
}

/// Typed view of the `tools/list` params the client sends.
#[derive(Debug, Deserialize, Default)]
struct SeenToolsListParams {
    #[serde(default)]
    cursor: Option<String>,
}

/// Typed view of the `tools/call` params the client sends.
#[derive(Debug, Deserialize)]
struct SeenToolsCallParams {
    name: String,
    #[serde(default)]
    arguments: Option<serde_json::Value>,
}

/// What the scripted server does when it receives a request.
#[derive(Debug, Clone, Copy)]
enum ServerScript {
    /// Answers every method like a compliant MCP server (two `tools/list` pages).
    Compliant,
    /// Selects a protocol version the client does not speak.
    UnsupportedProtocol,
    /// Answers `initialize` but never answers anything else.
    SilentAfterInitialize,
    /// Answers `initialize`, then returns a JSON-RPC error for `tools/list`.
    RpcErrorOnToolsList,
    /// Answers `initialize`, sends a server-initiated `ping`, then answers `tools/list`
    /// only after the client acknowledged the ping.
    ServerPingBeforeToolsList,
    /// Closes its output stream right after `initialize`.
    CloseAfterInitialize,
}

fn initialize_result(protocol_version: &str) -> serde_json::Value {
    serde_json::json!({
        "protocolVersion": protocol_version,
        "capabilities": { "tools": { "listChanged": false } },
        "serverInfo": { "name": "scripted-server", "version": "0.0.1" }
    })
}

fn tool(name: &str) -> McpToolSpec {
    McpToolSpec::new(
        name,
        format!("scripted tool {name}"),
        serde_json::json!({ "type": "object", "properties": {} }),
    )
}

async fn write_line(
    writer: &mut tokio::io::WriteHalf<DuplexStream>,
    frame: &JsonRpcResponse,
) -> std::io::Result<()> {
    let mut line = serde_json::to_string(frame).map_err(std::io::Error::other)?;
    line.push('\n');
    writer.write_all(line.as_bytes()).await?;
    writer.flush().await
}

async fn write_request(
    writer: &mut tokio::io::WriteHalf<DuplexStream>,
    frame: &JsonRpcRequest,
) -> std::io::Result<()> {
    let mut line = serde_json::to_string(frame).map_err(std::io::Error::other)?;
    line.push('\n');
    writer.write_all(line.as_bytes()).await?;
    writer.flush().await
}

/// Runs the scripted server until the client closes its side or the script ends the session.
async fn run_scripted_server(
    stream: DuplexStream,
    script: ServerScript,
    frames: FrameLog,
) -> std::io::Result<()> {
    let (read_half, mut write_half) = tokio::io::split(stream);
    let mut lines = BufReader::new(read_half).lines();
    let mut ping_acknowledged = false;
    let mut deferred_tools_list: Option<JsonRpcId> = None;
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let frame = parse_incoming_frame(&line).map_err(std::io::Error::other)?;
        frames.lock().await.push(frame.clone());
        match frame {
            IncomingFrame::Request(request) => {
                let id = Some(request.id.clone());
                match (request.method.as_str(), script) {
                    (METHOD_INITIALIZE, ServerScript::UnsupportedProtocol) => {
                        write_line(
                            &mut write_half,
                            &JsonRpcResponse::success(id, initialize_result("1999-01-01")),
                        )
                        .await?;
                    }
                    (METHOD_INITIALIZE, _) => {
                        write_line(
                            &mut write_half,
                            &JsonRpcResponse::success(id, initialize_result(MCP_PROTOCOL_VERSION)),
                        )
                        .await?;
                        if matches!(script, ServerScript::CloseAfterInitialize) {
                            write_half.shutdown().await?;
                            return Ok(());
                        }
                    }
                    (_, ServerScript::SilentAfterInitialize) => {}
                    (METHOD_TOOLS_LIST, ServerScript::RpcErrorOnToolsList) => {
                        write_line(
                            &mut write_half,
                            &JsonRpcResponse::failure(
                                id,
                                JsonRpcError::new(JSONRPC_INVALID_PARAMS, RPC_ERROR_MESSAGE),
                            ),
                        )
                        .await?;
                    }
                    (METHOD_TOOLS_LIST, ServerScript::ServerPingBeforeToolsList)
                        if !ping_acknowledged =>
                    {
                        deferred_tools_list = id;
                        write_request(
                            &mut write_half,
                            &JsonRpcRequest::new(
                                JsonRpcId::Number(SERVER_PING_ID),
                                METHOD_PING,
                                None,
                            ),
                        )
                        .await?;
                    }
                    (METHOD_TOOLS_LIST, _) => {
                        let params = match request.params {
                            Some(value) => serde_json::from_value::<SeenToolsListParams>(value)
                                .map_err(std::io::Error::other)?,
                            None => SeenToolsListParams { cursor: None },
                        };
                        let page = if params.cursor.as_deref() == Some(PAGE_CURSOR) {
                            ToolsListResult {
                                tools: vec![tool(TOOL_SECOND)],
                                next_cursor: None,
                            }
                        } else {
                            ToolsListResult {
                                tools: vec![tool(TOOL_ECHO)],
                                next_cursor: Some(PAGE_CURSOR.to_owned()),
                            }
                        };
                        let value = serde_json::to_value(page).map_err(std::io::Error::other)?;
                        write_line(&mut write_half, &JsonRpcResponse::success(id, value)).await?;
                    }
                    (METHOD_TOOLS_CALL, _) => {
                        let params: SeenToolsCallParams = request
                            .params
                            .map(serde_json::from_value)
                            .transpose()
                            .map_err(std::io::Error::other)?
                            .ok_or_else(|| std::io::Error::other("tools/call without params"))?;
                        let echoed = params.arguments.unwrap_or(serde_json::Value::Null);
                        let result = ToolsCallResult {
                            content: vec![flm_agent::mcp::McpContent::Text {
                                text: format!("called {}", params.name),
                            }],
                            is_error: false,
                            structured_content: Some(echoed),
                        };
                        let value = serde_json::to_value(result).map_err(std::io::Error::other)?;
                        write_line(&mut write_half, &JsonRpcResponse::success(id, value)).await?;
                    }
                    (other, _) => {
                        return Err(std::io::Error::other(format!(
                            "scripted server got unexpected method {other}"
                        )));
                    }
                }
            }
            IncomingFrame::Response(response) => {
                // The only response the server ever expects is the ack of its own ping.
                if response.id == Some(JsonRpcId::Number(SERVER_PING_ID)) {
                    ping_acknowledged = true;
                    if let Some(id) = deferred_tools_list.take() {
                        let page = ToolsListResult {
                            tools: vec![tool(TOOL_ECHO)],
                            next_cursor: None,
                        };
                        let value = serde_json::to_value(page).map_err(std::io::Error::other)?;
                        write_line(&mut write_half, &JsonRpcResponse::success(Some(id), value))
                            .await?;
                    }
                }
            }
            IncomingFrame::Notification(_) => {}
        }
    }
    Ok(())
}

struct Harness {
    client: JsonRpcClient,
    frames: FrameLog,
    log: McpTrafficLog,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
}

fn start(script: ServerScript, timeout: Duration) -> Harness {
    let (client_side, server_side) = tokio::io::duplex(PIPE_CAPACITY);
    let frames: FrameLog = Arc::new(Mutex::new(Vec::new()));
    let server = tokio::spawn(run_scripted_server(
        server_side,
        script,
        Arc::clone(&frames),
    ));
    let (reader, writer) = tokio::io::split(client_side);
    let log = McpTrafficLog::default();
    let client = JsonRpcClient::connect(SERVER_ID, reader, writer, log.clone(), timeout);
    Harness {
        client,
        frames,
        log,
        server,
    }
}

fn method_sequence(frames: &[IncomingFrame]) -> Vec<String> {
    frames
        .iter()
        .filter_map(|frame| match frame {
            IncomingFrame::Request(request) => Some(request.method.clone()),
            IncomingFrame::Notification(notification) => Some(notification.method.clone()),
            IncomingFrame::Response(_) => None,
        })
        .collect()
}

#[tokio::test]
async fn handshake_pagination_and_call_round_trip_over_duplex() -> Result<(), McpError> {
    let harness = start(ServerScript::Compliant, REQUEST_TIMEOUT);

    let tools = harness.client.list_all_tools().await?;
    assert_eq!(
        tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
        vec![TOOL_ECHO, TOOL_SECOND],
        "both tools/list pages must be merged in order"
    );

    let arguments = serde_json::json!({ ARG_KEY: ARG_VALUE });
    let call = harness.client.call_tool(TOOL_ECHO, &arguments).await?;
    assert!(!call.is_error);
    assert_eq!(call.structured_content, Some(arguments.clone()));
    assert_eq!(call.rendered_text(), format!("called {TOOL_ECHO}"));

    // A second call must not redo the handshake.
    let again = harness.client.call_tool(TOOL_SECOND, &arguments).await?;
    assert_eq!(again.rendered_text(), format!("called {TOOL_SECOND}"));

    harness.client.close().await;
    let frames = harness.frames.lock().await.clone();
    assert_eq!(
        method_sequence(&frames),
        vec![
            METHOD_INITIALIZE.to_owned(),
            METHOD_INITIALIZED.to_owned(),
            METHOD_TOOLS_LIST.to_owned(),
            METHOD_TOOLS_LIST.to_owned(),
            METHOD_TOOLS_CALL.to_owned(),
            METHOD_TOOLS_CALL.to_owned(),
        ]
    );

    let Some(IncomingFrame::Request(init)) = frames.first() else {
        panic!("first frame must be the initialize request");
    };
    assert_eq!(init.jsonrpc, JSONRPC_VERSION);
    assert_eq!(init.id, JsonRpcId::Number(1), "request ids start at 1");
    let init_params: SeenInitializeParams =
        serde_json::from_value(init.params.clone().ok_or_else(|| McpError::ProtocolError {
            server_id: SERVER_ID.to_owned(),
            reason: "initialize without params".to_owned(),
        })?)
        .map_err(|err| McpError::ProtocolError {
            server_id: SERVER_ID.to_owned(),
            reason: err.to_string(),
        })?;
    assert_eq!(init_params.protocol_version, MCP_PROTOCOL_VERSION);
    assert_eq!(init_params.client_info.name, MCP_CLIENT_NAME);

    let second_list = frames.iter().filter_map(|frame| match frame {
        IncomingFrame::Request(request) if request.method == METHOD_TOOLS_LIST => {
            request.params.clone()
        }
        _ => None,
    });
    let cursors = second_list
        .map(|params| serde_json::from_value::<SeenToolsListParams>(params).map(|p| p.cursor))
        .collect::<Result<Vec<Option<String>>, _>>()
        .map_err(|err| McpError::ProtocolError {
            server_id: SERVER_ID.to_owned(),
            reason: format!("invalid tools/list params: {err}"),
        })?;
    assert_eq!(cursors, vec![None, Some(PAGE_CURSOR.to_owned())]);

    let Some(IncomingFrame::Request(call_frame)) = frames.get(4) else {
        panic!("fifth frame must be the first tools/call request");
    };
    let call_params: SeenToolsCallParams =
        serde_json::from_value(call_frame.params.clone().ok_or_else(|| {
            McpError::ProtocolError {
                server_id: SERVER_ID.to_owned(),
                reason: "tools/call without params".to_owned(),
            }
        })?)
        .map_err(|err| McpError::ProtocolError {
            server_id: SERVER_ID.to_owned(),
            reason: err.to_string(),
        })?;
    assert_eq!(call_params.name, TOOL_ECHO);
    assert_eq!(call_params.arguments, Some(arguments));

    // Traffic log: every request has an outbound and an inbound entry, verbatim payloads.
    let entries = harness.log.entries(Some(SERVER_ID), None);
    let outbound = entries
        .iter()
        .filter(|e| e.direction == McpRpcDirection::Outbound)
        .count();
    let inbound = entries
        .iter()
        .filter(|e| e.direction == McpRpcDirection::Inbound)
        .count();
    assert_eq!(
        outbound, 6,
        "initialize + initialized + 2 tools/list + 2 tools/call outbound"
    );
    assert_eq!(
        inbound, 5,
        "every request (not the notification) got a reply"
    );
    assert!(
        entries
            .iter()
            .any(|e| e.method == METHOD_TOOLS_CALL && e.json_payload.contains(ARG_VALUE)),
        "outbound tools/call payload must be logged verbatim"
    );

    let server_outcome = harness.server.await.map_err(|err| McpError::Transport {
        server_id: SERVER_ID.to_owned(),
        reason: err.to_string(),
    })?;
    assert!(server_outcome.is_ok(), "{server_outcome:?}");
    Ok(())
}

#[tokio::test]
async fn unsupported_protocol_version_is_a_typed_error() {
    let harness = start(ServerScript::UnsupportedProtocol, REQUEST_TIMEOUT);
    let err = harness
        .client
        .list_all_tools()
        .await
        .expect_err("a foreign protocol version must be rejected");
    match err {
        McpError::UnsupportedProtocolVersion {
            server_id,
            version,
            supported,
        } => {
            assert_eq!(server_id, SERVER_ID);
            assert_eq!(version, "1999-01-01");
            assert!(supported.contains(MCP_PROTOCOL_VERSION), "{supported}");
        }
        other => panic!("expected UnsupportedProtocolVersion, got {other:?}"),
    }
    harness.client.close().await;
}

#[tokio::test]
async fn request_times_out_when_server_stays_silent() {
    let harness = start(ServerScript::SilentAfterInitialize, SHORT_TIMEOUT);
    let err = harness
        .client
        .list_all_tools()
        .await
        .expect_err("a silent server must produce a timeout");
    match err {
        McpError::Timeout {
            server_id,
            method,
            timeout_ms,
        } => {
            assert_eq!(server_id, SERVER_ID);
            assert_eq!(method, METHOD_TOOLS_LIST);
            assert_eq!(timeout_ms, 200);
        }
        other => panic!("expected Timeout, got {other:?}"),
    }
    let logged_timeout = harness
        .log
        .entries(Some(SERVER_ID), None)
        .into_iter()
        .any(|e| e.direction == McpRpcDirection::Inbound && e.json_payload.contains("timed out"));
    assert!(
        logged_timeout,
        "the timeout must be visible in the traffic log"
    );
    harness.client.close().await;
}

#[tokio::test]
async fn json_rpc_error_reply_becomes_rpc_error() {
    let harness = start(ServerScript::RpcErrorOnToolsList, REQUEST_TIMEOUT);
    let err = harness
        .client
        .list_all_tools()
        .await
        .expect_err("an error reply must surface");
    match err {
        McpError::Rpc {
            server_id,
            method,
            code,
            message,
        } => {
            assert_eq!(server_id, SERVER_ID);
            assert_eq!(method, METHOD_TOOLS_LIST);
            assert_eq!(code, JSONRPC_INVALID_PARAMS);
            assert_eq!(message, RPC_ERROR_MESSAGE);
        }
        other => panic!("expected Rpc, got {other:?}"),
    }
    harness.client.close().await;
}

#[tokio::test]
async fn server_initiated_ping_is_acknowledged_with_matching_id() -> Result<(), McpError> {
    let harness = start(ServerScript::ServerPingBeforeToolsList, REQUEST_TIMEOUT);
    let tools = harness.client.list_all_tools().await?;
    assert_eq!(tools.len(), 1);
    harness.client.close().await;

    let frames = harness.frames.lock().await.clone();
    let ack = frames.iter().find_map(|frame| match frame {
        IncomingFrame::Response(response)
            if response.id == Some(JsonRpcId::Number(SERVER_PING_ID)) =>
        {
            Some(response.clone())
        }
        _ => None,
    });
    let ack = ack.ok_or_else(|| McpError::ProtocolError {
        server_id: SERVER_ID.to_owned(),
        reason: "client never acknowledged the server ping".to_owned(),
    })?;
    assert!(ack.error.is_none());
    assert_eq!(ack.result, Some(serde_json::json!({})));
    Ok(())
}

#[tokio::test]
async fn server_closing_its_stream_fails_pending_and_future_requests() {
    let harness = start(ServerScript::CloseAfterInitialize, REQUEST_TIMEOUT);
    let err = harness
        .client
        .list_all_tools()
        .await
        .expect_err("tools/list after the server hung up must fail");
    assert!(
        matches!(err, McpError::Disconnected { .. }),
        "expected Disconnected, got {err:?}"
    );
    assert!(
        harness.client.closed_error().is_some(),
        "the session must remember why it closed"
    );
    let again = harness
        .client
        .ping()
        .await
        .expect_err("later requests must fail fast");
    assert!(
        matches!(again, McpError::Disconnected { .. }),
        "expected Disconnected, got {again:?}"
    );
    harness.client.close().await;
}

#[tokio::test]
async fn concurrent_requests_are_demultiplexed_by_id() -> Result<(), McpError> {
    let harness = start(ServerScript::Compliant, REQUEST_TIMEOUT);
    harness.client.initialize().await?;
    let first = serde_json::json!({ ARG_KEY: 1 });
    let second = serde_json::json!({ ARG_KEY: 2 });
    let (a, b) = tokio::join!(
        harness.client.call_tool(TOOL_ECHO, &first),
        harness.client.call_tool(TOOL_SECOND, &second),
    );
    assert_eq!(a?.structured_content, Some(first));
    assert_eq!(b?.structured_content, Some(second));
    harness.client.close().await;
    Ok(())
}

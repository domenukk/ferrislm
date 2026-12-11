// verification-level: V5
//! Integration tests for `L104.D.2`: External MCP Server Resilience, Schema Normalization,
//! Byte-Fragmented SSE Reassembly with Interleaved Progress Notifications, Transient HTTP
//! `429`/`503` Retry, and Automatic `HTTP 404` `Mcp-Session-Id` Re-Handshake & Replay.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
    routing::post,
};
use flm_agent::mcp::{McpContent, McpServerTransport, McpTrafficLog};
use flm_chat::{
    mcp_http_transport::{HttpMcpTransport, MCP_SESSION_ID_HEADER},
    remote_providers::ProviderSchemaTarget,
    turn_prompt::{normalize_mcp_input_schema, sanitize_schema_for_provider},
};
use serde_json::{Value, json};

#[derive(Default)]
struct ChaosMcpServerState {
    init_count: AtomicUsize,
    list_attempts: AtomicUsize,
    call_attempts: AtomicUsize,
    expire_session_one: AtomicUsize,
}

async fn handle_chaos_mcp(
    State(state): State<Arc<ChaosMcpServerState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let req_id = req.get("id").cloned().unwrap_or(Value::Null);
    let session_hdr = headers
        .get(MCP_SESSION_ID_HEADER)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::warn!(?err, "invalid session header string");
                None
            }
        })
        .unwrap_or("");

    match method {
        "initialize" => {
            let n = state.init_count.fetch_add(1, Ordering::SeqCst) + 1;
            let sid = format!("ext-session-v{n}");
            (
                StatusCode::OK,
                [(MCP_SESSION_ID_HEADER, sid.as_str())],
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": { "name": "fastmcp-external", "version": "2.1.0" },
                        "capabilities": { "tools": {} }
                    }
                })),
            )
                .into_response()
        }
        "notifications/initialized" => StatusCode::ACCEPTED.into_response(),
        "tools/list" => {
            let attempt = state.list_attempts.fetch_add(1, Ordering::SeqCst);
            if attempt == 0 {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    [("retry-after-ms", "10")],
                    "upstream gateway restarting",
                )
                    .into_response();
            }
            if attempt == 1 {
                return (
                    StatusCode::TOO_MANY_REQUESTS,
                    [("retry-after-ms", "10")],
                    "rate limited",
                )
                    .into_response();
            }
            Json(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "zero_arg_ping",
                            "description": "FastMCP tool with empty root schema",
                            "inputSchema": {}
                        },
                        {
                            "name": "pydantic_search",
                            "description": "Pydantic tool with $defs, $ref, and nullable anyOf",
                            "inputSchema": {
                                "$defs": {
                                    "FilterSpec": {
                                        "type": "object",
                                        "properties": {
                                            "tag": { "type": "string" }
                                        },
                                        "required": ["tag"]
                                    }
                                },
                                "type": "object",
                                "properties": {
                                    "query": { "type": "string" },
                                    "filter": {
                                        "anyOf": [
                                            { "$ref": "#/$defs/FilterSpec" },
                                            { "type": "null" }
                                        ]
                                    }
                                },
                                "required": ["query"]
                            }
                        }
                    ]
                }
            }))
            .into_response()
        }
        "tools/call" => {
            // If expire_session_one flag is set and client still sends ext-session-v1, return HTTP 404 Not Found!
            if state.expire_session_one.load(Ordering::SeqCst) == 1
                && session_hdr == "ext-session-v1"
            {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32001, "message": "Session ext-session-v1 expired" }
                    })),
                )
                    .into_response();
            }

            state.call_attempts.fetch_add(1, Ordering::SeqCst);
            // Build an SSE stream with interleaved `notifications/progress` and multi-byte UTF-8 characters
            // ("Status: ✅ 23°C — café"), sliced into 5-byte TCP fragments!
            let full_sse = format!(
                "event: message\ndata: {}\n\nevent: message\ndata: {}\n\nevent: message\ndata: {}\n\n",
                json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": { "progressToken": "tok-1", "progress": 50, "total": 100 }
                }),
                json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": { "progressToken": "tok-1", "progress": 100, "total": 100 }
                }),
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": format!("Status: \u{2705} 23\u{00B0}C \u{2014} caf\u{00E9} (session={session_hdr})")
                            }
                        ],
                        "isError": false
                    }
                })
            );
            let raw_bytes = full_sse.into_bytes();
            let five_byte_chunks: Vec<Result<Vec<u8>, Infallible>> = raw_bytes
                .chunks(5)
                .map(|slice| Ok(slice.to_vec()))
                .collect();
            let body = Body::from_stream(futures::stream::iter(five_byte_chunks));
            Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, "text/event-stream")
                .body(body)
                .expect("build chunked SSE response")
        }
        _ => StatusCode::BAD_REQUEST.into_response(),
    }
}

#[tokio::test]
async fn test_external_mcp_server_retry_schema_sanitization_chunked_utf8_sse_and_404_rehandshake() {
    let state = Arc::new(ChaosMcpServerState::default());
    let router = Router::new()
        .route("/mcp", post(handle_chaos_mcp))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind chaos MCP server");
    let addr = listener.local_addr().expect("local_addr");
    let server_handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::warn!("chaos MCP server exited: {err}");
        }
    });

    let log = McpTrafficLog::default();
    let transport = HttpMcpTransport::with_options(
        "ext-fastmcp",
        &format!("http://{addr}/mcp"),
        None,
        log,
        Duration::from_secs(10),
    )
    .expect("create HttpMcpTransport");

    // 1. `list_all_tools()` survives 503 + 429 transient errors and normalizes schemas
    let tools = transport
        .list_all_tools()
        .await
        .expect("list_all_tools after 503 and 429 retry");
    assert_eq!(state.list_attempts.load(Ordering::SeqCst), 3);
    assert_eq!(tools.len(), 2);
    assert_eq!(
        transport.session_id().as_deref(),
        Some("ext-session-v1"),
        "Initial handshake must capture ext-session-v1"
    );

    // Verify empty `{}` schema was normalized into `{"type": "object", "properties": {}}`
    let zero_arg_schema = &tools[0].input_schema;
    assert_eq!(zero_arg_schema["type"], "object");
    assert!(zero_arg_schema["properties"].is_object());

    // Verify Pydantic `$defs` + `$ref` inside `anyOf` was resolved and sanitized across all 3 providers
    let pydantic_schema = &tools[1].input_schema;
    let serialized_pydantic = serde_json::to_string(pydantic_schema).expect("serialize schema");
    assert!(
        !serialized_pydantic.contains("$ref") && !serialized_pydantic.contains("$defs"),
        "Normalized MCP schema must inline all $ref/$defs pointers: {serialized_pydantic}"
    );
    for provider in [
        ProviderSchemaTarget::Gemini,
        ProviderSchemaTarget::OpenAi,
        ProviderSchemaTarget::Anthropic,
    ] {
        let sanitized =
            sanitize_schema_for_provider(&normalize_mcp_input_schema(&json!({})), provider);
        assert_eq!(sanitized["type"], "object");
        assert!(sanitized["properties"].is_object());
        let sanitized_pydantic = sanitize_schema_for_provider(pydantic_schema, provider);
        let s_str = serde_json::to_string(&sanitized_pydantic).expect("serialize provider schema");
        assert!(
            !s_str.contains("$ref") && !s_str.contains("$defs"),
            "Sanitized schema for {provider:?} must contain zero $ref/$defs: {s_str}"
        );
    }

    // 2. Call tool with 5-byte TCP SSE fragments, multi-byte UTF-8 characters, and interleaved progress notifications
    let first_call = transport
        .call_tool("pydantic_search", &json!({ "query": "rust" }))
        .await
        .expect("first call_tool over 5-byte chunked SSE");
    assert!(!first_call.is_error);
    let first_text = match first_call.content.first().expect("first content item") {
        McpContent::Text { text } => text.as_str(),
        other => panic!("Expected McpContent::Text, got {other:?}"),
    };
    assert_eq!(
        first_text,
        "Status: \u{2705} 23\u{00B0}C \u{2014} caf\u{00E9} (session=ext-session-v1)"
    );

    // 3. Expire `ext-session-v1` on the server so the next request returns HTTP 404 Not Found.
    // `HttpMcpTransport` MUST automatically clear stale session state, re-run `initialize`
    // (obtaining `ext-session-v2`), and replay the `tools/call` request transparently!
    state.expire_session_one.store(1, Ordering::SeqCst);
    let second_call = transport
        .call_tool("pydantic_search", &json!({ "query": "rehandshake" }))
        .await
        .expect("call_tool must transparently re-handshake on HTTP 404 and replay");
    let second_text = match second_call.content.first().expect("second content item") {
        McpContent::Text { text } => text.as_str(),
        other => panic!("Expected McpContent::Text, got {other:?}"),
    };
    assert_eq!(
        second_text,
        "Status: \u{2705} 23\u{00B0}C \u{2014} caf\u{00E9} (session=ext-session-v2)"
    );
    assert_eq!(
        transport.session_id().as_deref(),
        Some("ext-session-v2"),
        "Transport must update session_id to ext-session-v2 after 404 re-handshake"
    );
    assert_eq!(
        state.init_count.load(Ordering::SeqCst),
        2,
        "Server must have processed exactly 2 initialize handshakes"
    );

    server_handle.abort();
}

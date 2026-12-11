// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L176.D.1` (`flm-chat` & `flm-agent` prompt/transport optimality):
//! 1. `strip_inline_think_blocks_cow` returns `Cow::Borrowed` pointing inside `text` when neither
//!    `<think>` nor `</think>` is present, and `Cow::Owned` stripped text when think blocks exist.
//! 2. `OnceLock` static `md-tmpl` prompt caches return identical `'static` slice pointers across
//!    repeated invocations in both `flm_agent::prompts` and `flm_chat::turn_prompt`.
//! 3. `HttpMcpTransport` borrows `params: Option<&serde_json::Value>` across `encode_jsonrpc_request`,
//!    `send_jsonrpc`, `call_tool`, SSE chunk draining, and HTTP 404 session-expiry replay.

use std::{
    borrow::Cow,
    error::Error as StdError,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::mcp::{
    McpServerTransport, McpTrafficLog,
    transport::jsonrpc::{
        InitializeResult, JSONRPC_VERSION, JsonRpcId, JsonRpcResponse, MCP_PROTOCOL_VERSION,
        METHOD_INITIALIZE, METHOD_INITIALIZED, METHOD_TOOLS_CALL, McpContent, ServerCapabilities,
        ToolsCallResult,
    },
};
use flm_chat::{
    mcp_http_transport::{HttpMcpTransport, MCP_SESSION_ID_HEADER},
    turn_prompt::{
        cached_default_concise_persona_prompt, cached_local_compact_assistant_prompt,
        strip_inline_think_blocks, strip_inline_think_blocks_cow,
    },
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

#[test]
fn strip_inline_think_blocks_cow_borrows_plain_text_and_strips_think_spans() {
    let raw = "   Concise assistant reply without reasoning tags.   ";
    let cow = strip_inline_think_blocks_cow(raw);
    assert!(
        matches!(cow, Cow::Borrowed(_)),
        "plain text without <think>/</think> must return Cow::Borrowed"
    );
    let raw_start = raw.as_ptr() as usize;
    let raw_end = raw_start + raw.len();
    let cow_start = cow.as_ptr() as usize;
    let cow_end = cow_start + cow.len();
    assert!(
        cow_start >= raw_start && cow_end <= raw_end,
        "Cow::Borrowed pointer range [{cow_start}..{cow_end}] must lie inside input [{raw_start}..{raw_end}]"
    );
    assert_eq!(
        cow.as_ref(),
        "Concise assistant reply without reasoning tags."
    );
    assert_eq!(strip_inline_think_blocks(raw), cow.as_ref());

    let with_think = "<think>step 1\nstep 2</think>\nVerified answer <think>extra</think>done.";
    let stripped_cow = strip_inline_think_blocks_cow(with_think);
    assert!(
        matches!(stripped_cow, Cow::Owned(_)),
        "text containing <think>...</think> must return Cow::Owned"
    );
    assert_eq!(stripped_cow.as_ref(), "Verified answer done.");
    assert_eq!(
        strip_inline_think_blocks(with_think),
        "Verified answer done."
    );

    let orphan_close = "prefilled reasoning trace</think>\nDirect answer.";
    let orphan_stripped = strip_inline_think_blocks_cow(orphan_close);
    assert!(matches!(orphan_stripped, Cow::Owned(_)));
    assert_eq!(orphan_stripped.as_ref(), "Direct answer.");
}

#[test]
fn once_lock_static_prompts_share_single_allocation_across_calls() {
    let compact_a = cached_local_compact_assistant_prompt();
    let compact_b = cached_local_compact_assistant_prompt();
    assert_ne!(compact_a, "");
    assert!(std::ptr::eq(compact_a.as_ptr(), compact_b.as_ptr()));
    assert_eq!(compact_a.len(), compact_b.len());

    let concise_a = cached_default_concise_persona_prompt();
    let concise_b = cached_default_concise_persona_prompt();
    assert_ne!(concise_a, "");
    assert!(std::ptr::eq(concise_a.as_ptr(), concise_b.as_ptr()));

    let header_a = flm_agent::prompts::cached_system_agent_default_header();
    let header_b = flm_agent::prompts::cached_system_agent_default_header();
    assert_ne!(header_a, "");
    assert!(std::ptr::eq(header_a.as_ptr(), header_b.as_ptr()));

    let contract_a = flm_agent::prompts::cached_system_agent_contract_line();
    let contract_b = flm_agent::prompts::cached_system_agent_contract_line();
    assert_ne!(contract_a, "");
    assert!(std::ptr::eq(contract_a.as_ptr(), contract_b.as_ptr()));
}

async fn read_single_http_request(
    stream: &mut tokio::net::TcpStream,
) -> Result<(String, String), String> {
    let mut buf = Vec::with_capacity(4_096);
    let mut header_end = None;
    let mut chunk = [0u8; 1024];
    while header_end.is_none() {
        let n = stream.read(&mut chunk).await.map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if let Some(read_bytes) = chunk.get(..n) {
            buf.extend_from_slice(read_bytes);
        }
        header_end = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|p| p.saturating_add(4));
    }
    let Some(body_offset) = header_end else {
        return Ok((String::new(), String::new()));
    };
    let header_slice = buf
        .get(..body_offset)
        .ok_or_else(|| "header slice out of bounds".to_owned())?;
    let headers_str = String::from_utf8_lossy(header_slice).into_owned();
    let mut content_len: usize = 0;
    for line in headers_str.lines() {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid content-length: {e}"))?;
            break;
        }
    }
    let target_end = body_offset.saturating_add(content_len);
    while buf.len() < target_end {
        let n = stream.read(&mut chunk).await.map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if let Some(read_bytes) = chunk.get(..n) {
            buf.extend_from_slice(read_bytes);
        }
    }
    let clamped_end = buf.len().min(target_end);
    let body_slice = buf
        .get(body_offset..clamped_end)
        .ok_or_else(|| "body slice out of bounds".to_owned())?;
    let body_str = String::from_utf8_lossy(body_slice).into_owned();
    Ok((headers_str, body_str))
}

async fn run_mock_mcp_http_server(
    listener: TcpListener,
    call_attempt_srv: Arc<AtomicUsize>,
) -> Result<(), String> {
    let mut session_seq = 0usize;
    loop {
        let Ok((mut socket, _peer)) = listener.accept().await else {
            break;
        };
        let (headers, body) = read_single_http_request(&mut socket).await?;
        if headers.starts_with("DELETE ") {
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .map_err(|e| e.to_string())?;
            break;
        }
        let frame: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
        let method = frame
            .get("method")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if method == METHOD_INITIALIZED {
            socket
                .write_all(
                    b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await
                .map_err(|e| e.to_string())?;
            continue;
        }
        let id_val = frame
            .get("id")
            .cloned()
            .ok_or_else(|| "missing id field".to_owned())?;
        let req_id: JsonRpcId = serde_json::from_value(id_val).map_err(|e| e.to_string())?;
        match method {
            METHOD_INITIALIZE => {
                session_seq = session_seq.saturating_add(1);
                let init = InitializeResult {
                    protocol_version: MCP_PROTOCOL_VERSION.to_owned(),
                    capabilities: ServerCapabilities::default(),
                    server_info: flm_agent::mcp::transport::jsonrpc::Implementation {
                        name: "http-sse-mcp".to_owned(),
                        version: "1.0.0".to_owned(),
                    },
                    instructions: None,
                };
                let resp = JsonRpcResponse::success(
                    Some(req_id),
                    serde_json::to_value(init).map_err(|e| e.to_string())?,
                );
                let json_body = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{MCP_SESSION_ID_HEADER}: sess-{session_seq}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
                    json_body.len()
                );
                socket
                    .write_all(http.as_bytes())
                    .await
                    .map_err(|e| e.to_string())?;
            }
            "custom/echo" => {
                let attempt = call_attempt_srv.fetch_add(1, Ordering::SeqCst);
                if attempt == 0 {
                    let msg = "session expired";
                    let http = format!(
                        "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{msg}",
                        msg.len()
                    );
                    socket
                        .write_all(http.as_bytes())
                        .await
                        .map_err(|e| e.to_string())?;
                    continue;
                }
                let echo_params = frame
                    .get("params")
                    .cloned()
                    .ok_or_else(|| "missing echo params".to_owned())?;
                let resp = JsonRpcResponse::success(Some(req_id), echo_params);
                let encoded = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
                let sse_payload = format!(": keepalive comment\ndata: {encoded}\n\n");
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_payload}",
                    sse_payload.len()
                );
                socket
                    .write_all(http.as_bytes())
                    .await
                    .map_err(|e| e.to_string())?;
            }
            METHOD_TOOLS_CALL => {
                let tool_name = frame
                    .get("params")
                    .and_then(|p| p.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("missing");
                let res = ToolsCallResult {
                    content: vec![McpContent::text(format!("sse-tool:{tool_name} €"))],
                    is_error: false,
                    structured_content: frame
                        .get("params")
                        .and_then(|p| p.get("arguments"))
                        .cloned(),
                };
                let resp = JsonRpcResponse::success(
                    Some(req_id),
                    serde_json::to_value(res).map_err(|e| e.to_string())?,
                );
                let encoded = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
                let sse_payload = format!("event: message\ndata: {encoded}\n\n");
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_payload}",
                    sse_payload.len()
                );
                socket
                    .write_all(http.as_bytes())
                    .await
                    .map_err(|e| e.to_string())?;
            }
            other => return Err(format!("unexpected HTTP MCP method: {other}")),
        }
    }
    Ok(())
}

#[tokio::test]
async fn http_mcp_transport_borrowed_send_jsonrpc_sse_drain_and_404_replay()
-> Result<(), Box<dyn StdError>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let url = format!("http://127.0.0.1:{}/mcp", addr.port());

    let transport = HttpMcpTransport::with_options(
        "l176-http",
        &url,
        None,
        McpTrafficLog::default(),
        Duration::from_secs(5),
    )?;

    let borrowed_params = serde_json::json!({
        "query": "borrowed_payload",
        "limit": 4
    });
    let encoded_req = transport.encode_jsonrpc_request(
        &JsonRpcId::Number(42),
        "custom/search",
        Some(&borrowed_params),
    )?;
    let parsed_req: serde_json::Value = serde_json::from_str(&encoded_req)?;
    assert_eq!(
        parsed_req
            .get("jsonrpc")
            .and_then(serde_json::Value::as_str),
        Some(JSONRPC_VERSION)
    );
    assert_eq!(
        parsed_req.get("method").and_then(serde_json::Value::as_str),
        Some("custom/search")
    );
    assert_eq!(parsed_req.get("params"), Some(&borrowed_params));

    let call_attempt = Arc::new(AtomicUsize::new(0));
    let call_attempt_srv = Arc::clone(&call_attempt);

    let server_handle =
        tokio::spawn(async move { run_mock_mcp_http_server(listener, call_attempt_srv).await });

    transport.initialize().await?;
    assert_eq!(transport.session_id().as_deref(), Some("sess-1"));

    let echoed: serde_json::Value = transport
        .send_jsonrpc("custom/echo", Some(&borrowed_params))
        .await?;
    assert_eq!(echoed, borrowed_params);
    assert_eq!(call_attempt.load(Ordering::SeqCst), 2);
    assert_eq!(transport.session_id().as_deref(), Some("sess-2"));

    let tool_res = transport
        .call_tool("inspect_frame", &borrowed_params)
        .await?;
    assert_eq!(tool_res.rendered_text(), "sse-tool:inspect_frame €");
    assert_eq!(tool_res.structured_content.as_ref(), Some(&borrowed_params));

    transport.shutdown().await?;
    let srv_res = server_handle.await?;
    assert!(srv_res.is_ok(), "mock server failed: {srv_res:?}");
    Ok(())
}

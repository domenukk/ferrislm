// verification-level: V5
//! End-to-end resilience verification for `flm-agent`.
//!
//! 1. `ReverseMcpTunnelClient` idle read watchdog, automatic decorrelated-jitter reconnect,
//!    post-reconnect JSON-RPC dispatch, and clean `<500ms` `shutdown()`.
//! 2. `SdkRemoteBackend` WHATWG SSE §9.2.6 mid-line TCP `FIN` discard and `GeminiNative`
//!    `x-goog-api-key`-only header hygiene + `thoughtSignature` echo.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    ContentPart, GenerateRequest, InferenceBackend, Message, MessageId, MessageMeta, Role,
    TokenEvent, ToolCallId, ToolRegistry,
    mcp::{McpServerAdapter, ReverseMcpTunnelClient},
    sdk::{ModelSpec, SdkRemoteBackend},
};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn parse_content_length(head_str: &str) -> usize {
    for l in head_str.lines() {
        if let Some((k, v)) = l.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            match v.trim().parse::<usize>() {
                Ok(n) => return n,
                Err(err) => tracing::trace!(error = %err, "bad content-length"),
            }
        }
    }
    0
}

#[tokio::test]
async fn test_reverse_mcp_tunnel_watchdog_reconnects_and_shuts_down_cleanly() {
    let register_calls = Arc::new(AtomicUsize::new(0));
    let tunnel_calls = Arc::new(AtomicUsize::new(0));
    let respond_bodies: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let reg_c = Arc::clone(&register_calls);
    let tun_c = Arc::clone(&tunnel_calls);
    let resp_c = Arc::clone(&respond_bodies);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock mesh hub");
    let hub_addr = listener.local_addr().expect("hub addr");

    let hub_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let reg_c = Arc::clone(&reg_c);
            let tun_c = Arc::clone(&tun_c);
            let resp_c = Arc::clone(&resp_c);
            tokio::spawn(async move {
                let mut hdr_buf = Vec::new();
                let mut b = [0u8; 1];
                while !hdr_buf.ends_with(b"\r\n\r\n") {
                    match sock.read(&mut b).await {
                        Ok(0) => return,
                        Ok(_) => hdr_buf.push(b[0]),
                        Err(err) => {
                            tracing::trace!(error = %err, "mock hub header read closed");
                            return;
                        }
                    }
                }
                let head_str = String::from_utf8_lossy(&hdr_buf).into_owned();
                let first_line = head_str.lines().next().unwrap_or("");
                let content_len = parse_content_length(&head_str);
                let mut body_bytes = vec![0u8; content_len];
                if content_len > 0
                    && let Err(err) = sock.read_exact(&mut body_bytes).await
                {
                    tracing::trace!(error = %err, "mock hub body read closed");
                    return;
                }

                if first_line.starts_with("POST /v1/flm/mesh/register") {
                    reg_c.fetch_add(1, Ordering::SeqCst);
                    let json = r#"{"node_slug":"edge_watch_node","server_id":"node_edge_watch_node","registered_tools":[],"stripped_dangerous_count":0}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
                        json.len()
                    );
                    if let Err(err) = sock.write_all(resp.as_bytes()).await {
                        tracing::trace!(error = %err, "register write closed");
                    }
                } else if first_line.starts_with("GET /v1/flm/mesh/tunnel") {
                    let idx = tun_c.fetch_add(1, Ordering::SeqCst);
                    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n";
                    if let Err(err) = sock.write_all(head.as_bytes()).await {
                        tracing::trace!(error = %err, "tunnel head write closed");
                        return;
                    }
                    if idx == 0 {
                        // First stream stalls silently past 120ms idle_read_timeout!
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    } else {
                        // Reconnected stream dispatches a real JSON-RPC tools/list frame!
                        let rpc_frame = "data: {\"jsonrpc\":\"2.0\",\"id\":77,\"method\":\"tools/list\"}\r\n\r\n";
                        if let Err(err) = sock.write_all(rpc_frame.as_bytes()).await {
                            tracing::trace!(error = %err, "tunnel rpc write closed");
                            return;
                        }
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                } else if first_line.starts_with("POST /v1/flm/mesh/respond") {
                    resp_c
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(String::from_utf8_lossy(&body_bytes).into_owned());
                    let json = r#"{"ok":true}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
                        json.len()
                    );
                    if let Err(err) = sock.write_all(resp.as_bytes()).await {
                        tracing::trace!(error = %err, "respond write closed");
                    }
                }
            });
        }
    });

    let adapter = Arc::new(McpServerAdapter::new(ToolRegistry::new(
        flm_agent::Policy::default(),
    )));
    let client =
        ReverseMcpTunnelClient::new("edge_watch_node", format!("http://{hub_addr}"), adapter)
            .expect("valid tunnel client")
            .with_auth_token("tok_mesh_watchdog_test")
            .with_idle_read_timeout(Duration::from_millis(120));

    let session = client.connect().await.expect("initial tunnel connect");
    assert_eq!(session.registration.node_slug, "edge_watch_node");

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let got_response = !respond_bodies
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty();
        if got_response {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "ReverseMcpTunnelClient did not reconnect after 120ms idle stall (register_calls={}, tunnel_calls={})",
            register_calls.load(Ordering::SeqCst),
            tunnel_calls.load(Ordering::SeqCst)
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    assert!(register_calls.load(Ordering::SeqCst) >= 2);
    assert!(tunnel_calls.load(Ordering::SeqCst) >= 2);
    let posted = respond_bodies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert!(posted[0].contains("\"id\":77"));

    let t_shut = Instant::now();
    session.shutdown().await;
    assert!(
        t_shut.elapsed() < Duration::from_millis(500),
        "ReverseMcpTunnelSession::shutdown must terminate cleanly under 500ms"
    );
    hub_task.abort();
}

#[tokio::test]
async fn test_sdk_remote_backend_gemini_signature_echo_and_mid_line_fin_discard() {
    let captured_reqs: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured_reqs);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind sdk stub");
    let addr = listener.local_addr().expect("addr");

    let srv = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let cap = Arc::clone(&cap_clone);
            tokio::spawn(async move {
                let mut hdr_buf = Vec::new();
                let mut b = [0u8; 1];
                while !hdr_buf.ends_with(b"\r\n\r\n") {
                    match sock.read(&mut b).await {
                        Ok(0) => return,
                        Ok(_) => hdr_buf.push(b[0]),
                        Err(err) => {
                            tracing::trace!(error = %err, "sdk stub header read closed");
                            return;
                        }
                    }
                }
                let head_str = String::from_utf8_lossy(&hdr_buf).into_owned();
                let content_len = parse_content_length(&head_str);
                let mut body = vec![0u8; content_len];
                if content_len > 0
                    && let Err(err) = sock.read_exact(&mut body).await
                {
                    tracing::trace!(error = %err, "sdk stub body read closed");
                    return;
                }
                let parsed: Value = serde_json::from_slice(&body).expect("json body");
                let idx = {
                    let mut g = cap
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let i = g.len();
                    g.push((head_str, parsed));
                    i
                };
                let resp = if idx == 0 {
                    concat!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"Step1 thought\",\"thoughtSignature\":\"sig_sdk_t1\"},{\"functionCall\":{\"name\":\"lookup\",\"args\":{\"k\":\"v\"}},\"thoughtSignature\":\"sig_sdk_fc1\"}]},\"finishReason\":\"STOP\"}]}\r\n\r\n",
                        "data: {\"candidates\":[{\"TRUNCATED_WITHOUT_NEWLINE"
                    )
                } else {
                    concat!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Step2 complete\"}]},\"finishReason\":\"STOP\"}]}\r\n\r\n"
                    )
                };
                if let Err(err) = sock.write_all(resp.as_bytes()).await {
                    tracing::trace!(error = %err, "sdk stub write closed");
                }
            });
        }
    });

    let mut raw_spec = ModelSpec::gemini("gemini-2.5-pro");
    raw_spec.set_base_url(format!("http://{addr}/v1beta"));
    raw_spec.set_api_key("AIzaSdkDirectKey");
    let remote_spec = match raw_spec {
        ModelSpec::Remote(r) => r,
        other => panic!("expected Remote, got {other:?}"),
    };
    let backend = SdkRemoteBackend::new(remote_spec);

    let step1_msgs = vec![Message::user("Run lookup")];
    let step1_key = flm_agent::types::next_step_handoff_key();
    let mut h1 = flm_agent::types::with_step_handoff_key(
        &step1_key,
        backend.generate(GenerateRequest {
            messages: step1_msgs.clone(),
            ..GenerateRequest::default()
        }),
    )
    .await
    .expect("step1 generate");
    let mut step1_content = String::new();
    let mut step1_reasoning = String::new();
    while let Some(ev) = h1.next_event().await {
        match ev {
            TokenEvent::Content(c) => step1_content.push_str(&c),
            TokenEvent::Reasoning(r) => step1_reasoning.push_str(&r),
            TokenEvent::Finish => break,
            other => panic!("unexpected step1 event: {other:?}"),
        }
    }
    assert!(!step1_content.contains("TRUNCATED_WITHOUT_NEWLINE"));
    assert!(step1_content.contains("<tool_call>"));
    assert_eq!(step1_reasoning, "Step1 thought");

    let asst_id = MessageId::new("asst_step1_sdk");
    if let Some(meta) = flm_agent::types::take_step_provider_meta(&step1_key) {
        flm_agent::types::record_message_provider_meta(&asst_id, meta);
    }

    let step2_msgs = vec![
        Message::user("Run lookup"),
        Message {
            id: asst_id,
            role: Role::Assistant,
            content: vec![
                ContentPart::Reasoning(step1_reasoning),
                ContentPart::ToolCall {
                    id: ToolCallId::new("c_0"),
                    name: "lookup".to_owned(),
                    arguments: r#"{"k":"v"}"#.to_owned(),
                },
            ],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("tool_step1_sdk"),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: ToolCallId::new("c_0"),
                output: "found".to_owned(),
                is_error: false,
            }],
            meta: MessageMeta::default(),
        },
    ];
    let mut h2 = backend
        .generate(GenerateRequest {
            messages: step2_msgs,
            ..GenerateRequest::default()
        })
        .await
        .expect("step2 generate");
    while let Some(ev) = h2.next_event().await {
        if matches!(ev, TokenEvent::Finish) {
            break;
        }
    }

    let reqs = captured_reqs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(reqs.len(), 2);
    let hdr_lower = reqs[0].0.to_ascii_lowercase();
    assert!(hdr_lower.contains("x-goog-api-key: aizasdkdirectkey"));
    assert!(!hdr_lower.contains("authorization:"));

    let model_parts = reqs[1].1["contents"][1]["parts"]
        .as_array()
        .expect("step2 model parts");
    assert_eq!(model_parts[0]["thoughtSignature"], "sig_sdk_t1");
    assert_eq!(model_parts[1]["thoughtSignature"], "sig_sdk_fc1");

    srv.abort();
}

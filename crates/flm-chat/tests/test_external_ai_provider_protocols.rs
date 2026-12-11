// verification-level: V5
//! Integration tests for `L104.F.1`: `ApiProviderProtocol::AnthropicMessages` &
//! Mid-Stream SSE Error Detection Across External Providers.
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
    routing::post,
};
use flm_agent::{GenerateRequest, InferenceBackend, Message, Role, TokenEvent, ToolSpec};
use flm_chat::{
    remote_providers::{
        ANTHROPIC_API_KEY_HEADER, ANTHROPIC_API_VERSION_2023_06_01, ANTHROPIC_API_VERSION_HEADER,
        ANTHROPIC_MESSAGES_URL, ApiProviderProtocol, ProviderStreamAccumulator,
        build_provider_http_request, extract_mid_stream_sse_error,
    },
    remote_transport::{RemoteHttpBackend, ReqwestTransport, RetryPolicy, SseFrame},
};
use serde_json::json;

fn mpsc_to_sse_body(rx: tokio::sync::mpsc::Receiver<axum::body::Bytes>) -> Body {
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        let chunk = rx.recv().await?;
        Some((Ok::<axum::body::Bytes, std::io::Error>(chunk), rx))
    });
    Body::from_stream(stream)
}

#[test]
fn test_anthropic_messages_request_headers_and_system_prompt_formatting() {
    let req = GenerateRequest {
        messages: vec![
            Message::new(Role::System, "Be concise and accurate."),
            Message::user("Hello Claude"),
        ],
        tools: vec![ToolSpec::new(
            "search_docs".into(),
            "Search project documentation",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" }
                },
                "required": ["query"]
            }),
        )],
        ..GenerateRequest::default()
    };

    let (protocol, http_req) = build_provider_http_request(
        ApiProviderProtocol::Auto,
        ANTHROPIC_MESSAGES_URL,
        "claude-3-7-sonnet-20250219",
        Some("sk-ant-api03-secret"),
        &req,
    )
    .expect("build Anthropic request");

    assert_eq!(protocol, ApiProviderProtocol::AnthropicMessages);
    assert_eq!(http_req.url, ANTHROPIC_MESSAGES_URL);
    assert_eq!(
        http_req
            .headers
            .get(ANTHROPIC_API_KEY_HEADER)
            .map(String::as_str),
        Some("sk-ant-api03-secret")
    );
    assert_eq!(
        http_req
            .headers
            .get(ANTHROPIC_API_VERSION_HEADER)
            .map(String::as_str),
        Some(ANTHROPIC_API_VERSION_2023_06_01)
    );

    let parsed: serde_json::Value =
        serde_json::from_str(&http_req.body_json).expect("valid JSON body");
    assert_eq!(
        parsed.get("system").and_then(serde_json::Value::as_str),
        Some("Be concise and accurate.")
    );
    assert_eq!(
        parsed.get("stream").and_then(serde_json::Value::as_bool),
        Some(true)
    );
    let tools = parsed
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .expect("tools array");
    assert_eq!(tools.len(), 1);
    assert_eq!(
        tools[0].get("name").and_then(serde_json::Value::as_str),
        Some("search_docs")
    );
    assert!(tools[0].get("input_schema").is_some());
}

#[test]
fn test_anthropic_sse_thinking_text_and_tool_use_streaming() {
    let mut acc = ProviderStreamAccumulator::new();
    let mut events = VecDeque::new();

    // 1. Thinking block delta
    acc.process_frame(
        &SseFrame {
            event: Some("content_block_start".to_owned()),
            data: r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#.to_owned(),
            is_done: false,
        },
        &mut events,
    );
    assert!(events.is_empty());

    acc.process_frame(
        &SseFrame {
            event: Some("content_block_delta".to_owned()),
            data: r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Step 1: analyze."}}"#.to_owned(),
            is_done: false,
        },
        &mut events,
    );
    assert_eq!(
        events.pop_front(),
        Some(TokenEvent::Reasoning("Step 1: analyze.".to_owned()))
    );

    // 2. Text block delta
    acc.process_frame(
        &SseFrame {
            event: Some("content_block_delta".to_owned()),
            data: r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Final answer."}}"#.to_owned(),
            is_done: false,
        },
        &mut events,
    );
    assert_eq!(
        events.pop_front(),
        Some(TokenEvent::Content("Final answer.".to_owned()))
    );

    // 3. Tool use block + input_json_delta + message_delta(stop_reason=tool_use)
    acc.process_frame(
        &SseFrame {
            event: Some("content_block_start".to_owned()),
            data: r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_abc","name":"search_docs"}}"#.to_owned(),
            is_done: false,
        },
        &mut events,
    );
    assert!(events.is_empty());
    assert!(acc.has_uncommitted_tool_calls());

    acc.process_frame(
        &SseFrame {
            event: Some("content_block_delta".to_owned()),
            data: r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"rust\"}"}}"#.to_owned(),
            is_done: false,
        },
        &mut events,
    );
    assert!(events.is_empty());

    acc.process_frame(
        &SseFrame {
            event: Some("message_delta".to_owned()),
            data: r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#.to_owned(),
            is_done: false,
        },
        &mut events,
    );
    assert_eq!(events.len(), 1);
    match events.pop_front().expect("tool call event") {
        TokenEvent::Content(block) => {
            assert!(block.contains("<tool_call>"));
            assert!(block.contains("\"name\":\"search_docs\""));
            assert!(block.contains("\"query\":\"rust\""));
        }
        other => panic!("Expected canonical <tool_call> Content event, got {other:?}"),
    }
    assert!(!acc.has_uncommitted_tool_calls());
}

#[tokio::test]
async fn test_mid_stream_sse_error_detection_and_automatic_recovery() {
    let overloaded = extract_mid_stream_sse_error(&SseFrame {
        event: Some("error".to_owned()),
        data: r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#
            .to_owned(),
        is_done: false,
    })
    .expect("detect overloaded_error");
    assert!(overloaded.is_retryable());
    assert!(!overloaded.is_hard_quota_exhausted());

    let quota_err = extract_mid_stream_sse_error(&SseFrame {
        event: None,
        data:
            r#"{"error":{"code":"insufficient_quota","message":"You exceeded your current quota"}}"#
                .to_owned(),
        is_done: false,
    })
    .expect("detect insufficient_quota");
    assert!(quota_err.is_hard_quota_exhausted());
    assert!(!quota_err.is_retryable());

    // End-to-end live stream recovery when Anthropic emits mid-stream `event: error` (`overloaded_error`)
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = Arc::clone(&attempts);

    let app = Router::new()
        .route(
            "/v1/messages",
            post(
                move |State(counter): State<Arc<AtomicUsize>>,
                      headers: HeaderMap,
                      body: String| async move {
                    assert_eq!(
                        headers
                            .get(ANTHROPIC_API_KEY_HEADER)
                            .expect("x-api-key header present")
                            .to_str()
                            .expect("valid UTF-8 header"),
                        "sk-ant-live-key"
                    );
                    let call_idx = counter.fetch_add(1, Ordering::SeqCst);
                    if call_idx == 0 {
                        let (tx, rx) = tokio::sync::mpsc::channel(8);
                        tokio::spawn(async move {
                            tx.send(axum::body::Bytes::from(concat!(
                                "event: message_start\r\n",
                                "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_pre\",\"role\":\"assistant\"}}\r\n\r\n",
                                "event: error\r\n",
                                "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Anthropic overloaded mid-stream\"}}\r\n\r\n"
                            )))
                            .await
                            .expect("send SSE chunk");
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(mpsc_to_sse_body(rx))
                            .expect("valid SSE response")
                    } else if call_idx == 1 {
                        assert!(
                            !body.contains("msg_partial_assistant_continuation"),
                            "Cloud Anthropic retry must NOT inject synthetic assistant prefill:\n{body}"
                        );
                        let (tx, rx) = tokio::sync::mpsc::channel(8);
                        tokio::spawn(async move {
                            tx.send(axum::body::Bytes::from(concat!(
                                "event: content_block_delta\r\n",
                                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Claude recovered!\"}}\r\n\r\n",
                                "event: message_stop\r\n",
                                "data: {\"type\":\"message_stop\"}\r\n\r\n"
                            )))
                            .await
                            .expect("send SSE continuation chunk");
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(mpsc_to_sse_body(rx))
                            .expect("valid SSE response")
                    } else {
                        // Post-token mid-stream error on call_idx == 2 must fail cleanly without Tier-2 prefill retry
                        let (tx, rx) = tokio::sync::mpsc::channel(8);
                        tokio::spawn(async move {
                            tx.send(axum::body::Bytes::from(concat!(
                                "event: content_block_delta\r\n",
                                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Partial \"}}\r\n\r\n",
                                "event: error\r\n",
                                "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded after partial token\"}}\r\n\r\n"
                            )))
                            .await
                            .expect("send partial SSE chunk");
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(mpsc_to_sse_body(rx))
                            .expect("valid SSE response")
                    }
                },
            ),
        )
        .with_state(attempts_clone);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local addr");
    let server_task = tokio::spawn(async move {
        let serve_res = axum::serve(listener, app).await;
        assert!(serve_res.is_ok());
    });

    let policy = RetryPolicy {
        base_delay_ms: 15,
        max_single_delay_ms: 40,
        max_retry_duration_ms: 4_000,
        max_attempts: 4,
        stream_chunk_idle_timeout_ms: 2_000,
    };

    let backend = RemoteHttpBackend::new(
        format!("http://{addr}/v1/messages"),
        "claude-3-7-sonnet",
        Arc::new(ReqwestTransport::new()),
    )
    .with_api_key("sk-ant-live-key")
    .with_protocol(ApiProviderProtocol::AnthropicMessages)
    .with_retry_policy(policy);

    let mut handle = backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Hello Claude")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start Anthropic stream");

    let mut combined = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => combined.push_str(&c),
            TokenEvent::Finish => break,
            other => panic!("Unexpected token event: {other:?}"),
        }
    }

    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(combined, "Claude recovered!");

    let mut post_tok_handle = backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Partial drop test")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start partial stream");
    let mut partial_err = None;
    while let Some(ev) = post_tok_handle.next_event().await {
        if let TokenEvent::Error(e) = ev {
            partial_err = Some(e);
            break;
        }
    }
    assert!(
        partial_err.is_some(),
        "Post-token stateless cloud drop must surface actionable error without unsigned assistant prefill"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 3);

    server_task.abort();
}

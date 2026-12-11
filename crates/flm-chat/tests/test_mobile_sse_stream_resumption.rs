// verification-level: V5
//! Integration tests for `L104.B.1`: Zero-Buffer Live SSE Streaming, `12s` Watchdog,
//! `RemoteConnectionState`, & Two-Tier Mid-Stream Resumption.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
    routing::post,
};
use flm_agent::{GenerateRequest, InferenceBackend, Message, TokenEvent};
use flm_chat::{
    remote_providers::ApiProviderProtocol,
    remote_transport::{
        HEADER_LAST_EVENT_ID, RemoteConnectionState, RemoteHttpBackend, ReqwestTransport,
        RetryPolicy, SseLineParser,
    },
};

fn mpsc_to_sse_body(rx: tokio::sync::mpsc::Receiver<axum::body::Bytes>) -> Body {
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        let chunk = rx.recv().await?;
        Some((Ok::<axum::body::Bytes, std::io::Error>(chunk), rx))
    });
    Body::from_stream(stream)
}

#[test]
fn test_sse_parser_extracts_event_id_and_event_name() {
    let mut parser = SseLineParser::new();
    let frames = parser
        .push_bytes(b"id: cmpl-99:3\r\nevent: message_delta\r\ndata: {\"delta\":\"hi\"}\r\n\r\n");
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].event_id(), Some("cmpl-99:3"));
    assert_eq!(frames[0].event_name(), Some("message_delta"));
    assert_eq!(frames[0].data, "{\"delta\":\"hi\"}");
}

#[tokio::test]
async fn test_zero_buffer_live_sse_streaming_time_to_first_token() {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async move {
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            tokio::spawn(async move {
                assert!(
                    tx.send(axum::body::Bytes::from(
                        "id: cmpl-1:0\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"First\"}}]}\r\n\r\n",
                    ))
                    .await
                    .is_ok()
                );
                tokio::time::sleep(Duration::from_millis(450)).await;
                assert!(
                    tx.send(axum::body::Bytes::from(
                        "id: cmpl-1:1\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"Second\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n",
                    ))
                    .await
                    .is_ok()
                );
            });
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(mpsc_to_sse_body(rx))
                .expect("valid SSE response")
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local addr");
    let server_task = tokio::spawn(async move {
        let serve_res = axum::serve(listener, app).await;
        assert!(serve_res.is_ok());
    });

    let backend = RemoteHttpBackend::new(
        format!("http://{addr}/v1/chat/completions"),
        "gpt-4o-mini",
        Arc::new(ReqwestTransport::new()),
    )
    .with_protocol(ApiProviderProtocol::OpenAiCompatible);

    let started = Instant::now();
    let mut handle = backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Stream incrementally")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start live generation");

    let first_ev = handle.next_event().await.expect("first token event");
    let ttft = started.elapsed();
    assert_eq!(first_ev, TokenEvent::Content("First".to_owned()));
    // Proves zero-buffer live delivery before the 450ms sleep completes!
    assert!(
        ttft < Duration::from_millis(320),
        "Expected first token before 320ms (while stream still open), got {ttft:?}"
    );

    let second_ev = handle.next_event().await.expect("second token event");
    assert_eq!(second_ev, TokenEvent::Content("Second".to_owned()));

    let finish_ev = handle.next_event().await.expect("finish event");
    assert_eq!(finish_ev, TokenEvent::Finish);

    server_task.abort();
}

#[tokio::test]
async fn test_tier1_flm_self_hosted_last_event_id_exact_replay_resumption() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = Arc::clone(&attempts);

    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                move |State(counter): State<Arc<AtomicUsize>>, headers: HeaderMap| async move {
                    let call_idx = counter.fetch_add(1, Ordering::SeqCst);
                    if call_idx == 0 {
                        // First connection emits 2 chunks with SSE id: cmpl-tier1:0 and cmpl-tier1:1,
                        // then stalls past stream_chunk_idle_timeout_ms (150ms) so the watchdog fires!
                        let (tx, rx) = tokio::sync::mpsc::channel(8);
                        tokio::spawn(async move {
                            assert!(
                                tx.send(axum::body::Bytes::from(
                                    "id: cmpl-tier1:0\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"Alpha \"}}]}\r\n\r\nid: cmpl-tier1:1\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"Beta \"}}]}\r\n\r\n",
                                ))
                                .await
                                .is_ok()
                            );
                            tokio::time::sleep(Duration::from_millis(400)).await;
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(mpsc_to_sse_body(rx))
                            .expect("valid SSE stream")
                    } else {
                        // Second connection: verify Last-Event-ID header is sent for Tier 1 exact resumption
                        let last_event_id = headers
                            .get(HEADER_LAST_EVENT_ID)
                            .expect("Last-Event-ID header present")
                            .to_str()
                            .expect("valid UTF-8 header");
                        assert_eq!(
                            last_event_id, "cmpl-tier1:1",
                            "Expected Tier 1 reconnect with Last-Event-ID: cmpl-tier1:1"
                        );
                        let (tx, rx) = tokio::sync::mpsc::channel(8);
                        tokio::spawn(async move {
                            assert!(
                                tx.send(axum::body::Bytes::from(
                                    "id: cmpl-tier1:2\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"Gamma\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n",
                                ))
                                .await
                                .is_ok()
                            );
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(mpsc_to_sse_body(rx))
                            .expect("valid SSE stream")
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
        stream_chunk_idle_timeout_ms: 150,
    };

    let backend = RemoteHttpBackend::new(
        format!("http://{addr}/v1/chat/completions"),
        "ferrislm-tier1",
        Arc::new(ReqwestTransport::new()),
    )
    .with_protocol(ApiProviderProtocol::OpenAiCompatible)
    .with_retry_policy(policy);

    let mut handle = backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Count Greek letters")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start Tier 1 stream");

    let mut combined = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => combined.push_str(&c),
            TokenEvent::Finish => break,
            other => panic!("Unexpected token event: {other:?}"),
        }
    }

    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(combined, "Alpha Beta Gamma");
    assert_eq!(backend.connection_state(), RemoteConnectionState::Connected);
    assert!(
        backend
            .connection_state_history()
            .iter()
            .any(RemoteConnectionState::is_reconnecting)
    );

    server_task.abort();
}

#[tokio::test]
async fn test_tier2_stateless_provider_partial_assistant_continuation_and_tool_fragment_discard() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = Arc::clone(&attempts);

    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                move |State(counter): State<Arc<AtomicUsize>>, body: String| async move {
                    let call_idx = counter.fetch_add(1, Ordering::SeqCst);
                    if call_idx == 0 {
                        // Stateless provider (no `id:` lines) emits partial text + uncommitted tool call fragment,
                        // then closes the HTTP body without [DONE]
                        let (tx, rx) = tokio::sync::mpsc::channel(8);
                        tokio::spawn(async move {
                            tx.send(axum::body::Bytes::from(concat!(
                                "data: {\"choices\":[{\"delta\":{\"content\":\"Hello world, \"}}]}\r\n\r\n",
                                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_half\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\r\n\r\n"
                            )))
                            .await
                            .expect("send SSE chunk");
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(mpsc_to_sse_body(rx))
                            .expect("valid SSE stream")
                    } else {
                        // Tier 2 continuation must include the partial_text ("Hello world, ") as a synthetic Assistant message
                        assert!(
                            body.contains("Hello world, "),
                            "Expected Tier 2 synthetic Assistant continuation with 'Hello world, ', got:\n{body}"
                        );
                        let (tx, rx) = tokio::sync::mpsc::channel(8);
                        tokio::spawn(async move {
                            assert!(
                                tx.send(axum::body::Bytes::from(
                                    "data: {\"choices\":[{\"delta\":{\"content\":\"resumed cleanly!\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n",
                                ))
                                .await
                                .is_ok()
                            );
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(mpsc_to_sse_body(rx))
                            .expect("valid SSE stream")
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
        format!("http://{addr}/v1/chat/completions"),
        "stateless-tier2",
        Arc::new(ReqwestTransport::new()),
    )
    .with_protocol(ApiProviderProtocol::OpenAiCompatible)
    .with_flm_serve_mode(true)
    .with_retry_policy(policy);

    let mut handle = backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Say hello")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start Tier 2 stream");

    let mut combined = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => combined.push_str(&c),
            TokenEvent::Finish => break,
            other => panic!("Unexpected token event: {other:?}"),
        }
    }

    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(combined, "Hello world, resumed cleanly!");
    assert!(
        !combined.contains("<tool_call>"),
        "Uncommitted tool call fragment from dropped connection must be discarded"
    );

    server_task.abort();
}

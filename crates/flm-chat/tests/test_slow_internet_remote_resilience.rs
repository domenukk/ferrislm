// verification-level: V5
//! Integration tests for Slow-Internet & Flaky-Network Resilience in `flm-chat`:
//! 1. Separate connect timeout vs. per-chunk stall/idle timeout (`: keepalive` heartbeats &
//!    slow byte-by-byte / multi-chunk UTF-8 delivery never kill an active slow stream).
//! 2. Mid-stream TCP drop recovery via `Last-Event-ID` + `x-flm-resume-completion-id` +
//!    `x-flm-session` with exponential backoff and zero duplicate tokens.
//! 3. Instant `stop_turn` cancellation (`< 200ms`) while blocked on a stalled/slow remote model connection.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::Response,
    routing::post,
};
use flm_agent::{InferenceBackend, Role};
use flm_chat::{
    ChatApp, ChatEvent, FinishReason, PresetId, TurnExecutionStatus, UserInput,
    app_mount::ChatConfig,
    catalogue::{DEFAULT_MODEL_NAME, ModelStatus},
    remote_providers::ApiProviderProtocol,
    remote_transport::{
        HEADER_FLM_COMPLETION_ID, HEADER_FLM_RESUME_COMPLETION_ID, HEADER_FLM_SESSION,
        HEADER_LAST_EVENT_ID, RemoteConnectionState, RemoteHttpBackend, ReqwestTransport,
        RetryPolicy,
    },
};

fn mpsc_to_sse_body(rx: tokio::sync::mpsc::Receiver<axum::body::Bytes>) -> Body {
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        let chunk = rx.recv().await?;
        Some((Ok::<axum::body::Bytes, std::io::Error>(chunk), rx))
    });
    Body::from_stream(stream)
}

async fn open_chat_app_with_remote(
    dir: &std::path::Path,
    remote: Arc<RemoteHttpBackend>,
) -> Result<ChatApp, flm_chat::ChatError> {
    let backend: Arc<dyn InferenceBackend> = remote;
    let mut cfg = ChatConfig::new(dir);
    cfg.workdir = dir.to_path_buf();
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await?;
    app.catalogue()
        .write()
        .await
        .set_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None);
    Ok(app)
}

#[tokio::test]
async fn test_slow_internet_sse_streaming_with_keepalives_and_split_byte_chunks() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = Arc::clone(&attempts);

    let app_router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let counter = Arc::clone(&attempts_clone);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                // Simulate delayed TTFT (50ms) before HTTP response headers
                tokio::time::sleep(Duration::from_millis(50)).await;

                let (tx, rx) = tokio::sync::mpsc::channel(32);
                tokio::spawn(async move {
                    // Per-chunk idle timeout is 120ms. Emit 3 `: keepalive` heartbeats spaced 45ms apart
                    // (135ms total > 120ms idle timeout) so only keepalive activity keeps the stream alive.
                    for _ in 0..3 {
                        tokio::time::sleep(Duration::from_millis(45)).await;
                        if let Err(err) = tx
                            .send(axum::body::Bytes::from(": keepalive\r\n\r\n"))
                            .await
                        {
                            tracing::trace!(error = %err, "keepalive send closed");
                            return;
                        }
                    }

                    // Stream a frame containing multi-byte UTF-8 ("Satellite link — 100% intact 🚀")
                    // split into small slices including mid-codepoint splits, spaced 25ms apart.
                    let full_sse = concat!(
                        "id: cmpl-slow:0\r\n",
                        "data: {\"id\":\"cmpl-slow\",\"choices\":[{\"delta\":{\"content\":\"Satellite link — 100% intact 🚀\"}}]}\r\n\r\n",
                        "data: [DONE]\r\n\r\n"
                    );
                    let raw_bytes = full_sse.as_bytes();
                    let mut offset = 0usize;
                    let step = 11usize;
                    while offset < raw_bytes.len() {
                        let end = (offset + step).min(raw_bytes.len());
                        let slice = raw_bytes
                            .get(offset..end)
                            .map_or_else(Vec::new, <[u8]>::to_vec);
                        offset = end;
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        if let Err(err) = tx.send(axum::body::Bytes::from(slice)).await {
                            tracing::trace!(error = %err, "slice send closed");
                            return;
                        }
                    }
                });

                let mut resp = Response::new(mpsc_to_sse_body(rx));
                *resp.status_mut() = StatusCode::OK;
                resp.headers_mut().insert(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                );
                resp.headers_mut().insert(
                    HEADER_FLM_COMPLETION_ID,
                    HeaderValue::from_static("cmpl-slow"),
                );
                resp
            }
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local addr");
    let server_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app_router).await {
            tracing::trace!(error = %err, "slow internet test server stopped");
        }
    });

    // Per-chunk idle timeout is 120ms, while total stream duration is ~450ms!
    let policy = RetryPolicy {
        base_delay_ms: 20,
        max_single_delay_ms: 50,
        max_retry_duration_ms: 3_000,
        max_attempts: 3,
        stream_chunk_idle_timeout_ms: 120,
    };
    let transport = Arc::new(
        ReqwestTransport::new()
            .with_connect_timeout(Duration::from_secs(2))
            .with_chunk_idle_timeout(Duration::from_millis(120)),
    );
    let remote = Arc::new(
        RemoteHttpBackend::new(
            format!("http://{addr}/v1/chat/completions"),
            DEFAULT_MODEL_NAME,
            transport,
        )
        .with_protocol(ApiProviderProtocol::OpenAiCompatible)
        .with_retry_policy(policy),
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let chat_app = open_chat_app_with_remote(dir.path(), remote)
        .await
        .expect("open ChatApp");
    let conv = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create conv");

    let mut stream = chat_app
        .send(conv.clone(), UserInput::text("Ping satellite"))
        .await
        .expect("send turn");

    let mut deltas = String::new();
    let mut done_reason = None;
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), stream.next()).await {
        match ev {
            ChatEvent::Delta { text } | ChatEvent::AssistantDelta { text, .. } => {
                deltas.push_str(&text);
            }
            ChatEvent::Done { reason, .. } => {
                done_reason = Some(reason);
                break;
            }
            ChatEvent::Error(err) => panic!("unexpected error on slow stream: {err:?}"),
            _ => {}
        }
    }

    assert_eq!(done_reason, Some(FinishReason::Stop));
    assert_eq!(deltas, "Satellite link — 100% intact 🚀");
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "Healthy slow stream with keepalives and chunked bytes must complete in 1 attempt without timing out"
    );

    chat_app.shutdown().await.expect("shutdown");
    server_task.abort();
}

type ObservedAttemptHeaders = (Option<String>, Option<String>, Option<String>);

#[tokio::test]
async fn test_mid_stream_tcp_drop_reconnects_with_last_event_id_and_completion_id_without_duplicate_tokens()
 {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = Arc::clone(&attempts);
    let observed_headers: Arc<Mutex<Vec<ObservedAttemptHeaders>>> =
        Arc::new(Mutex::new(Vec::new()));
    let observed_headers_clone = Arc::clone(&observed_headers);

    let app_router = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap| {
            let counter = Arc::clone(&attempts_clone);
            let recorded = Arc::clone(&observed_headers_clone);
            async move {
                let call_idx = counter.fetch_add(1, Ordering::SeqCst);
                let last_evt = headers
                    .get(HEADER_LAST_EVENT_ID)
                    .and_then(|v| match v.to_str() {
                        Ok(s) => Some(s.to_owned()),
                        Err(err) => {
                            tracing::trace!(error = %err, "non-utf8 header");
                            None
                        }
                    });
                let resume_cid = headers
                    .get(HEADER_FLM_RESUME_COMPLETION_ID)
                    .and_then(|v| match v.to_str() {
                        Ok(s) => Some(s.to_owned()),
                        Err(err) => {
                            tracing::trace!(error = %err, "non-utf8 header");
                            None
                        }
                    });
                let session_hdr = headers
                    .get(HEADER_FLM_SESSION)
                    .and_then(|v| match v.to_str() {
                        Ok(s) => Some(s.to_owned()),
                        Err(err) => {
                            tracing::trace!(error = %err, "non-utf8 header");
                            None
                        }
                    });
                recorded
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((last_evt, resume_cid, session_hdr));

                if call_idx == 0 {
                    // First attempt: emit 2 events, then drop TCP stream before [DONE]
                    let (tx, rx) = tokio::sync::mpsc::channel(8);
                    tokio::spawn(async move {
                        if let Err(err) = tx
                            .send(axum::body::Bytes::from(concat!(
                                "id: cmpl-drop-42:1\r\n",
                                "data: {\"id\":\"cmpl-drop-42\",\"choices\":[{\"delta\":{\"content\":\"Alpha \"}}]}\r\n\r\n",
                                "id: cmpl-drop-42:2\r\n",
                                "data: {\"id\":\"cmpl-drop-42\",\"choices\":[{\"delta\":{\"content\":\"Beta \"}}]}\r\n\r\n",
                            )))
                            .await
                        {
                            tracing::trace!(error = %err, "send initial SSE chunk closed");
                        }
                        // Drop tx without [DONE] to simulate mid-stream TCP reset/EOF
                    });
                    let mut resp = Response::new(mpsc_to_sse_body(rx));
                    *resp.status_mut() = StatusCode::OK;
                    resp.headers_mut().insert(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp.headers_mut().insert(
                        HEADER_FLM_COMPLETION_ID,
                        HeaderValue::from_static("cmpl-drop-42"),
                    );
                    resp
                } else {
                    // Second attempt: replay seq 1 and 2 (which client must deduplicate) + send seq 3 and 4 + [DONE]
                    let (tx, rx) = tokio::sync::mpsc::channel(8);
                    tokio::spawn(async move {
                        if let Err(err) = tx
                            .send(axum::body::Bytes::from(concat!(
                                "id: cmpl-drop-42:1\r\n",
                                "data: {\"id\":\"cmpl-drop-42\",\"choices\":[{\"delta\":{\"content\":\"Alpha \"}}]}\r\n\r\n",
                                "id: cmpl-drop-42:2\r\n",
                                "data: {\"id\":\"cmpl-drop-42\",\"choices\":[{\"delta\":{\"content\":\"Beta \"}}]}\r\n\r\n",
                                "id: cmpl-drop-42:3\r\n",
                                "data: {\"id\":\"cmpl-drop-42\",\"choices\":[{\"delta\":{\"content\":\"Gamma \"}}]}\r\n\r\n",
                                "id: cmpl-drop-42:4\r\n",
                                "data: {\"id\":\"cmpl-drop-42\",\"choices\":[{\"delta\":{\"content\":\"Delta\"}}]}\r\n\r\n",
                                "data: [DONE]\r\n\r\n",
                            )))
                            .await
                        {
                            tracing::trace!(error = %err, "send resumed SSE chunk closed");
                        }
                    });
                    let mut resp = Response::new(mpsc_to_sse_body(rx));
                    *resp.status_mut() = StatusCode::OK;
                    resp.headers_mut().insert(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp.headers_mut().insert(
                        HEADER_FLM_COMPLETION_ID,
                        HeaderValue::from_static("cmpl-drop-42"),
                    );
                    resp
                }
            }
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local addr");
    let server_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app_router).await {
            tracing::trace!(error = %err, "slow internet test server stopped");
        }
    });

    let policy = RetryPolicy {
        base_delay_ms: 15,
        max_single_delay_ms: 40,
        max_retry_duration_ms: 3_000,
        max_attempts: 4,
        stream_chunk_idle_timeout_ms: 1_000,
    };
    let remote = Arc::new(
        RemoteHttpBackend::new(
            format!("http://{addr}/v1/chat/completions"),
            DEFAULT_MODEL_NAME,
            Arc::new(ReqwestTransport::new()),
        )
        .with_protocol(ApiProviderProtocol::OpenAiCompatible)
        .with_retry_policy(policy),
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let chat_app = open_chat_app_with_remote(dir.path(), Arc::clone(&remote))
        .await
        .expect("open ChatApp");
    let conv = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create conv");

    let mut stream = chat_app
        .send(conv.clone(), UserInput::text("Stream across disconnect"))
        .await
        .expect("send turn");

    let mut collected = String::new();
    let mut done_reason = None;
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), stream.next()).await {
        match ev {
            ChatEvent::Delta { text } | ChatEvent::AssistantDelta { text, .. } => {
                collected.push_str(&text);
            }
            ChatEvent::Done { reason, .. } => {
                done_reason = Some(reason);
                break;
            }
            ChatEvent::Error(err) => panic!("unexpected error during reconnect: {err:?}"),
            _ => {}
        }
    }

    assert_eq!(done_reason, Some(FinishReason::Stop));
    assert_eq!(
        collected, "Alpha Beta Gamma Delta",
        "Must resume seamlessly without duplicate tokens"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert!(
        remote
            .connection_state_history()
            .iter()
            .any(RemoteConnectionState::is_reconnecting),
        "Backend must record Reconnecting transition"
    );

    let recorded = observed_headers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(recorded.len(), 2);
    let first_attempt = recorded.first().expect("attempt 0");
    let second_attempt = recorded.get(1).expect("attempt 1");
    // Attempt 0: has x-flm-session, no Last-Event-ID
    assert_eq!(first_attempt.0, None);
    assert!(
        first_attempt.2.as_deref().is_some_and(|s| !s.is_empty()),
        "Initial request must carry x-flm-session header"
    );
    // Attempt 1: has Last-Event-ID, x-flm-resume-completion-id, and matching x-flm-session
    assert_eq!(second_attempt.0.as_deref(), Some("cmpl-drop-42:2"));
    assert_eq!(second_attempt.1.as_deref(), Some("cmpl-drop-42"));
    assert_eq!(second_attempt.2, first_attempt.2);

    let tree = chat_app
        .get_conversation(&conv)
        .await
        .expect("get_conversation");
    let asst_text: String = tree
        .active_messages()
        .into_iter()
        .filter(|m| m.role == Role::Assistant)
        .map(|m| m.content_text())
        .collect::<String>();
    assert_eq!(asst_text, "Alpha Beta Gamma Delta");

    chat_app.shutdown().await.expect("shutdown");
    server_task.abort();
}

#[tokio::test]
async fn test_instant_stop_turn_cancellation_on_stalled_remote_connection_under_200ms() {
    let mode = Arc::new(AtomicUsize::new(0));
    let mode_clone = Arc::clone(&mode);

    let app_router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let m = mode_clone.load(Ordering::SeqCst);
            async move {
                if m == 0 {
                    // Mode 0: Send 1 token, then stall for 10 seconds
                    let (tx, rx) = tokio::sync::mpsc::channel(8);
                    tokio::spawn(async move {
                        if let Err(err) = tx
                            .send(axum::body::Bytes::from(
                                "id: cmpl-stall:1\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"PartialToken \"}}]}\r\n\r\n",
                            ))
                            .await
                        {
                            tracing::trace!(error = %err, "stall token send closed");
                            return;
                        }
                        tokio::time::sleep(Duration::from_secs(10)).await;
                        if let Err(err) = tx
                            .send(axum::body::Bytes::from("data: [DONE]\r\n\r\n"))
                            .await
                        {
                            tracing::trace!(error = %err, "stall done send closed");
                        }
                    });
                    let mut resp = Response::new(mpsc_to_sse_body(rx));
                    *resp.status_mut() = StatusCode::OK;
                    resp.headers_mut().insert(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp
                } else {
                    // Mode 1: Stall for 10 seconds before even sending HTTP response headers (slow prefill)
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    let mut resp = Response::new(Body::from("data: [DONE]\r\n\r\n"));
                    *resp.status_mut() = StatusCode::OK;
                    resp.headers_mut().insert(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp
                }
            }
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local addr");
    let server_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app_router).await {
            tracing::trace!(error = %err, "slow internet test server stopped");
        }
    });

    // Configure a long 5-second idle timeout so we prove cancellation does NOT wait for socket timeout
    let policy = RetryPolicy {
        base_delay_ms: 500,
        max_single_delay_ms: 2_000,
        max_retry_duration_ms: 15_000,
        max_attempts: 4,
        stream_chunk_idle_timeout_ms: 5_000,
    };
    let remote = Arc::new(
        RemoteHttpBackend::new(
            format!("http://{addr}/v1/chat/completions"),
            DEFAULT_MODEL_NAME,
            Arc::new(ReqwestTransport::new()),
        )
        .with_protocol(ApiProviderProtocol::OpenAiCompatible)
        .with_retry_policy(policy),
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let chat_app = open_chat_app_with_remote(dir.path(), remote)
        .await
        .expect("open ChatApp");

    // Case A: Cancel mid-stream while stalled after first token
    let first_conv = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create first_conv");
    let mut first_stream = chat_app
        .send(
            first_conv.clone(),
            UserInput::text("Stall after first token"),
        )
        .await
        .expect("send first_conv");

    let mut first_turn_id = None;
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(2), first_stream.next()).await
    {
        match ev {
            ChatEvent::TurnStarted { turn, .. } => {
                first_turn_id = Some(turn);
            }
            ChatEvent::Delta { ref text } if text.contains("PartialToken") => {
                break;
            }
            _ => {}
        }
    }
    let tid_first = first_turn_id.expect("TurnStarted received for first_conv");

    let cancel_start_first = Instant::now();
    chat_app
        .stop(tid_first)
        .await
        .expect("stop first_conv turn");
    let mut done_reason_first = None;
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(1), first_stream.next()).await
    {
        if let ChatEvent::Done { reason, .. } = ev {
            done_reason_first = Some(reason);
            break;
        }
    }
    let cancel_elapsed_first = cancel_start_first.elapsed();
    assert_eq!(done_reason_first, Some(FinishReason::Cancelled));
    assert!(
        cancel_elapsed_first < Duration::from_millis(200),
        "Mid-stream stop_turn on stalled remote connection must complete in < 200ms, took {cancel_elapsed_first:?}"
    );

    let first_tree = chat_app
        .get_conversation(&first_conv)
        .await
        .expect("first_tree");
    let first_cursor = first_tree.cursor.as_ref().expect("first_cursor");
    assert_eq!(
        first_tree
            .nodes
            .get(first_cursor)
            .and_then(|n| n.execution_status),
        Some(TurnExecutionStatus::StoppedByUser)
    );

    // Case B: Cancel while blocked waiting for slow HTTP headers / prefill
    mode.store(1, Ordering::SeqCst);
    let second_conv = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create second_conv");
    let mut second_stream = chat_app
        .send(second_conv.clone(), UserInput::text("Stall during prefill"))
        .await
        .expect("send second_conv");

    let mut second_turn_id = None;
    while let Ok(Some(ev)) =
        tokio::time::timeout(Duration::from_secs(2), second_stream.next()).await
    {
        if let ChatEvent::TurnStarted { turn, .. } = ev {
            second_turn_id = Some(turn);
            break;
        }
    }
    let tid_second = second_turn_id.expect("TurnStarted received for second_conv");
    tokio::time::sleep(Duration::from_millis(25)).await;

    let cancel_start_second = Instant::now();
    chat_app
        .stop(tid_second)
        .await
        .expect("stop second_conv turn");
    let mut done_reason_second = None;
    while let Ok(Some(ev)) =
        tokio::time::timeout(Duration::from_secs(1), second_stream.next()).await
    {
        if let ChatEvent::Done { reason, .. } = ev {
            done_reason_second = Some(reason);
            break;
        }
    }
    let cancel_elapsed_second = cancel_start_second.elapsed();
    assert_eq!(done_reason_second, Some(FinishReason::Cancelled));
    assert!(
        cancel_elapsed_second < Duration::from_millis(200),
        "Prefill-wait stop_turn on stalled remote connection must complete in < 200ms, took {cancel_elapsed_second:?}"
    );

    chat_app.shutdown().await.expect("shutdown");
    server_task.abort();
}

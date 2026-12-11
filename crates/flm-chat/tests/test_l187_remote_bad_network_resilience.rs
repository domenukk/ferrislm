// verification-level: V5
#![forbid(unsafe_code)]
//! Track `L187.B` remote model & bad-internet resilience integration suite:
//! 1. Dynamic `flm-serve` `StreamReplayHub` detection for non-`flm-*` slugs (`qwen3.5-0.8b`,
//!    `gemma-4-e2b-it-4bit`) over real TCP sockets: zero `x-flm-*` headers on initial request,
//!    automatic Tier-1 `Last-Event-ID` + `x-flm-resume-completion-id` + `x-flm-session` upgrade on
//!    mid-stream TCP drop, and exact sequence deduplication.
//! 2. Stateless third-party cloud endpoint (`gpt-4o`, no `id: <cid>:<seq>`) still fails loudly on
//!    mid-stream TCP drop with zero `Last-Event-ID` or unsigned assistant prefill continuation.
//! 3. 3G throttled + jittery + HTTP `503` + `429 Retry-After` + `: keepalive` heartbeat resilience.
//! 4. Zombie half-open socket stall (`stream_chunk_idle_timeout_ms`) watchdog + seamless recovery.

use std::{
    error::Error as StdError,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::Response,
    routing::post,
};
use flm_agent::{GenerateRequest, InferenceBackend, Message, SessionId, backend::TokenEvent};
use flm_chat::{
    remote_providers::ApiProviderProtocol,
    remote_transport::{
        HEADER_FLM_COMPLETION_ID, HEADER_FLM_RESUME_COMPLETION_ID, HEADER_FLM_SESSION,
        HEADER_LAST_EVENT_ID, RemoteConnectionState, RemoteHttpBackend, ReqwestTransport,
        RetryPolicy,
    },
};

type TestResult = Result<(), Box<dyn StdError>>;

const MODEL_QWEN_0_8B: &str = "qwen3.5-0.8b";
const MODEL_CLOUD_STATELESS: &str = "gpt-4o-mini";
const COMPLETION_ID_QWEN: &str = "chatcmpl-qwen-badnet-1";
const COMPLETION_ID_STALL: &str = "chatcmpl-gemma-stall-1";
const SESSION_ID_BADNET: &str = "sess-bad-net-1";
const HEADER_RETRY_AFTER: &str = "retry-after";
const CONTENT_TYPE_SSE: &str = "text/event-stream";

#[derive(Clone, Debug)]
struct CapturedAttemptHeaders {
    last_event_id: Option<String>,
    resume_completion_id: Option<String>,
    flm_session: Option<String>,
}

impl CapturedAttemptHeaders {
    fn from_map(headers: &HeaderMap) -> Self {
        let get_hdr = |name: &str| {
            headers.get(name).and_then(|v| match v.to_str() {
                Ok(s) => Some(s.to_owned()),
                Err(err) => {
                    tracing::trace!(error = %err, "non-utf8 header ignored");
                    None
                }
            })
        };
        Self {
            last_event_id: get_hdr(HEADER_LAST_EVENT_ID),
            resume_completion_id: get_hdr(HEADER_FLM_RESUME_COMPLETION_ID),
            flm_session: get_hdr(HEADER_FLM_SESSION),
        }
    }
}

fn mpsc_to_sse_body(
    rx: tokio::sync::mpsc::Receiver<Result<axum::body::Bytes, std::io::Error>>,
) -> Body {
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        let item = rx.recv().await?;
        Some((item, rx))
    });
    Body::from_stream(stream)
}

async fn spawn_router(
    router: Router,
) -> Result<(std::net::SocketAddr, tokio::task::JoinHandle<()>), std::io::Error> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::trace!(error = %err, "test axum server stopped");
        }
    });
    Ok((addr, handle))
}

fn build_user_request(prompt: &str, session_id: &str) -> GenerateRequest {
    GenerateRequest {
        messages: vec![Message::user(prompt)],
        session_id: Some(SessionId::new(session_id)),
        ..GenerateRequest::default()
    }
}

async fn drain_handle_text_and_errors(
    mut handle: Box<dyn flm_agent::backend::GenerationHandle>,
) -> (String, String, Vec<String>) {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut errors = Vec::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => content.push_str(&c),
            TokenEvent::Reasoning(r) => reasoning.push_str(&r),
            TokenEvent::Error(e) => errors.push(e),
            TokenEvent::Finish => break,
            TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } => {}
        }
    }
    (content, reasoning, errors)
}

#[tokio::test]
async fn non_flm_qwen_model_dynamically_upgrades_to_tier1_replay_on_mid_stream_tcp_drop()
-> TestResult {
    let attempts = Arc::new(Mutex::new(Vec::<CapturedAttemptHeaders>::new()));
    let attempts_srv = Arc::clone(&attempts);

    let router = Router::new().route(
        "/v1/chat/completions",
        post(
            move |headers: HeaderMap| {
                let attempts_ref = Arc::clone(&attempts_srv);
                async move {
                    let captured = CapturedAttemptHeaders::from_map(&headers);
                    let attempt_idx = {
                        let mut guard = attempts_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        let idx = guard.len();
                        guard.push(captured);
                        idx
                    };
                    let (tx, rx) = tokio::sync::mpsc::channel(16);
                    tokio::spawn(async move {
                        if attempt_idx == 0 {
                            let frames = [
                                format!(": flm-completion-id={COMPLETION_ID_QWEN}\n\n"),
                                format!(
                                    "id: {COMPLETION_ID_QWEN}:0\ndata: {{\"id\":\"{COMPLETION_ID_QWEN}\",\"choices\":[{{\"delta\":{{\"content\":\"Hello\"}}}}]}}\n\n"
                                ),
                                format!(
                                    "id: {COMPLETION_ID_QWEN}:1\ndata: {{\"id\":\"{COMPLETION_ID_QWEN}\",\"choices\":[{{\"delta\":{{\"content\":\" from\"}}}}]}}\n\n"
                                ),
                            ];
                            for f in frames {
                                if tx.send(Ok(axum::body::Bytes::from(f))).await.is_err() {
                                    return;
                                }
                                tokio::time::sleep(Duration::from_millis(15)).await;
                            }
                            tokio::time::sleep(Duration::from_millis(35)).await;
                            if let Err(send_err) = tx
                                .send(Err(std::io::Error::new(
                                    std::io::ErrorKind::ConnectionReset,
                                    "simulated cellular TCP RST",
                                )))
                                .await
                            {
                                tracing::trace!(error = %send_err, "receiver closed before RST");
                            }
                        } else {
                            let frames = [
                                format!(": flm-completion-id={COMPLETION_ID_QWEN}\n\n"),
                                // Replay seq 1 to verify deduplication, then emit seq 2 + [DONE]
                                format!(
                                    "id: {COMPLETION_ID_QWEN}:1\ndata: {{\"id\":\"{COMPLETION_ID_QWEN}\",\"choices\":[{{\"delta\":{{\"content\":\" from\"}}}}]}}\n\n"
                                ),
                                format!(
                                    "id: {COMPLETION_ID_QWEN}:2\ndata: {{\"id\":\"{COMPLETION_ID_QWEN}\",\"choices\":[{{\"delta\":{{\"content\":\" Qwen under bad internet!\"}}}},{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n"
                                ),
                                "data: [DONE]\n\n".to_owned(),
                            ];
                            for f in frames {
                                if tx.send(Ok(axum::body::Bytes::from(f))).await.is_err() {
                                    return;
                                }
                            }
                        }
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", CONTENT_TYPE_SSE)
                        .header(
                            HEADER_FLM_COMPLETION_ID,
                            HeaderValue::from_static(COMPLETION_ID_QWEN),
                        )
                        .body(mpsc_to_sse_body(rx))
                        .expect("valid SSE response")
                }
            },
        ),
    );

    let (addr, server_task) = spawn_router(router).await?;
    let states = Arc::new(Mutex::new(Vec::<RemoteConnectionState>::new()));
    let states_cb = Arc::clone(&states);
    let policy = RetryPolicy {
        max_attempts: 4,
        base_delay_ms: 15,
        max_single_delay_ms: 60,
        max_retry_duration_ms: 5_000,
        stream_chunk_idle_timeout_ms: 1_000,
    };
    let backend = RemoteHttpBackend::new(
        format!("http://{addr}"),
        MODEL_QWEN_0_8B,
        Arc::new(ReqwestTransport::new()),
    )
    .with_protocol(ApiProviderProtocol::OpenAiCompatible)
    .with_retry_policy(policy)
    .with_connection_state_listener(move |st| {
        states_cb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(st);
    });

    let req = build_user_request("Explain MoE routing", SESSION_ID_BADNET);
    let handle = backend.generate(req).await?;
    let (content, _reasoning, errors) = drain_handle_text_and_errors(handle).await;
    server_task.abort();

    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    assert_eq!(content, "Hello from Qwen under bad internet!");

    let recorded_attempts = attempts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(recorded_attempts.len(), 2);
    assert_eq!(recorded_attempts[0].last_event_id, None);
    assert_eq!(recorded_attempts[0].resume_completion_id, None);
    assert_eq!(recorded_attempts[0].flm_session, None);

    assert_eq!(
        recorded_attempts[1].last_event_id.as_deref(),
        Some("chatcmpl-qwen-badnet-1:1")
    );
    assert_eq!(
        recorded_attempts[1].resume_completion_id.as_deref(),
        Some(COMPLETION_ID_QWEN)
    );
    assert_eq!(
        recorded_attempts[1].flm_session.as_deref(),
        Some(SESSION_ID_BADNET)
    );

    let observed_states = states
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert!(
        observed_states
            .iter()
            .any(|s| matches!(s, RemoteConnectionState::Reconnecting { .. })),
        "expected Reconnecting state transition, got: {observed_states:?}"
    );
    Ok(())
}

#[tokio::test]
async fn stateless_cloud_endpoint_still_fails_loudly_on_mid_stream_drop_without_flm_headers()
-> TestResult {
    let attempts = Arc::new(Mutex::new(Vec::<CapturedAttemptHeaders>::new()));
    let attempts_srv = Arc::clone(&attempts);

    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap| {
            let attempts_ref = Arc::clone(&attempts_srv);
            async move {
                attempts_ref
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(CapturedAttemptHeaders::from_map(&headers));
                let (tx, rx) = tokio::sync::mpsc::channel(8);
                tokio::spawn(async move {
                    let frame = "data: {\"id\":\"chatcmpl-stateless-1\",\"choices\":[{\"delta\":{\"content\":\"Partial \"}}]}\n\n";
                    if tx.send(Ok(axum::body::Bytes::from(frame))).await.is_ok() {
                        tokio::time::sleep(Duration::from_millis(45)).await;
                        if let Err(send_err) = tx
                            .send(Err(std::io::Error::new(
                                std::io::ErrorKind::BrokenPipe,
                                "stateless drop",
                            )))
                            .await
                        {
                            tracing::trace!(error = %send_err, "receiver closed before broken pipe");
                        }
                    }
                });
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", CONTENT_TYPE_SSE)
                    .body(mpsc_to_sse_body(rx))
                    .expect("valid stateless SSE response")
            }
        }),
    );

    let (addr, server_task) = spawn_router(router).await?;
    let backend = RemoteHttpBackend::new(
        format!("http://{addr}"),
        MODEL_CLOUD_STATELESS,
        Arc::new(ReqwestTransport::new()),
    )
    .with_protocol(ApiProviderProtocol::OpenAiCompatible);

    let req = build_user_request("Hello cloud", SESSION_ID_BADNET);
    let handle = backend.generate(req).await?;
    let (content, _reasoning, errors) = drain_handle_text_and_errors(handle).await;
    server_task.abort();

    assert_eq!(content, "Partial ");
    assert_eq!(
        errors.len(),
        1,
        "expected 1 loud mid-stream error: {errors:?}"
    );
    assert!(
        errors[0].contains("stateless cloud provider"),
        "expected stateless provider interruption reason, got: {}",
        errors[0]
    );
    let recorded = attempts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        recorded.len(),
        1,
        "stateless cloud provider must not retry mid-stream after partial output"
    );
    assert_eq!(recorded[0].last_event_id, None);
    assert_eq!(recorded[0].resume_completion_id, None);
    assert_eq!(recorded[0].flm_session, None);
    Ok(())
}

#[tokio::test]
async fn throttled_3g_503_429_retry_after_and_zombie_stall_recover_cleanly() -> TestResult {
    let call_count = Arc::new(AtomicUsize::new(0));
    let attempts = Arc::new(Mutex::new(Vec::<CapturedAttemptHeaders>::new()));
    let attempts_srv = Arc::clone(&attempts);
    let counter_srv = Arc::clone(&call_count);

    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap| {
            let attempts_ref = Arc::clone(&attempts_srv);
            let counter_ref = Arc::clone(&counter_srv);
            async move {
                attempts_ref
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(CapturedAttemptHeaders::from_map(&headers));
                let idx = counter_ref.fetch_add(1, Ordering::SeqCst);
                if idx == 0 {
                    return Response::builder()
                        .status(StatusCode::SERVICE_UNAVAILABLE)
                        .body(Body::from("{\"error\":{\"message\":\"upstream gateway 503\"}}"))
                        .expect("503 response");
                }
                if idx == 1 {
                    return Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .header(HEADER_RETRY_AFTER, HeaderValue::from_static("0"))
                        .body(Body::from("{\"error\":{\"message\":\"rate limited 429\"}}"))
                        .expect("429 response");
                }
                let (tx, rx) = tokio::sync::mpsc::channel(16);
                tokio::spawn(async move {
                    if idx == 2 {
                        // Emit keepalive + token 0, then stall past the 120ms chunk-idle watchdog!
                        let frames = [
                            format!(": flm-completion-id={COMPLETION_ID_STALL}\n\n"),
                            format!(
                                "id: {COMPLETION_ID_STALL}:0\ndata: {{\"id\":\"{COMPLETION_ID_STALL}\",\"choices\":[{{\"delta\":{{\"reasoning_content\":\"Think... \",\"content\":\"Resilient \"}}}}]}}\n\n"
                            ),
                        ];
                        for f in frames {
                            if tx.send(Ok(axum::body::Bytes::from(f))).await.is_err() {
                                return;
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(400)).await;
                    } else {
                        // Attempt 3: slow 3G chunks separated by keepalives < 120ms idle timeout
                        for _ in 0..2 {
                            tokio::time::sleep(Duration::from_millis(35)).await;
                            if tx
                                .send(Ok(axum::body::Bytes::from(": keepalive\n\n")))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        let frames = [
                            format!(
                                "id: {COMPLETION_ID_STALL}:0\ndata: {{\"id\":\"{COMPLETION_ID_STALL}\",\"choices\":[{{\"delta\":{{\"content\":\"Resilient \"}}}}]}}\n\n"
                            ),
                            format!(
                                "id: {COMPLETION_ID_STALL}:1\ndata: {{\"id\":\"{COMPLETION_ID_STALL}\",\"choices\":[{{\"delta\":{{\"content\":\"Gemma-4 stream!\"}}}},{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n"
                            ),
                            "data: [DONE]\n\n".to_owned(),
                        ];
                        for f in frames {
                            tokio::time::sleep(Duration::from_millis(30)).await;
                            if tx.send(Ok(axum::body::Bytes::from(f))).await.is_err() {
                                return;
                            }
                        }
                    }
                });
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", CONTENT_TYPE_SSE)
                    .body(mpsc_to_sse_body(rx))
                    .expect("SSE response")
            }
        }),
    );

    let (addr, server_task) = spawn_router(router).await?;
    let states = Arc::new(Mutex::new(Vec::<RemoteConnectionState>::new()));
    let states_cb = Arc::clone(&states);
    let policy = RetryPolicy {
        max_attempts: 6,
        base_delay_ms: 15,
        max_single_delay_ms: 50,
        max_retry_duration_ms: 5_000,
        stream_chunk_idle_timeout_ms: 120,
    };
    let backend = RemoteHttpBackend::new(
        format!("http://{addr}"),
        "gemma-4-e2b-it-4bit",
        Arc::new(ReqwestTransport::new()),
    )
    .with_protocol(ApiProviderProtocol::Auto)
    .with_retry_policy(policy)
    .with_connection_state_listener(move |st| {
        states_cb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(st);
    });

    let req = build_user_request("Test 503 + 429 + zombie stall", SESSION_ID_BADNET);
    let handle = backend.generate(req).await?;
    let (content, reasoning, errors) = drain_handle_text_and_errors(handle).await;
    server_task.abort();

    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    assert_eq!(reasoning, "Think... ");
    assert_eq!(content, "Resilient Gemma-4 stream!");

    let recorded = attempts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(recorded.len(), 4);
    assert_eq!(
        recorded[3].last_event_id.as_deref(),
        Some("chatcmpl-gemma-stall-1:0")
    );
    assert_eq!(
        recorded[3].resume_completion_id.as_deref(),
        Some(COMPLETION_ID_STALL)
    );

    let observed_states = states
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert!(
        observed_states
            .iter()
            .any(|s| matches!(s, RemoteConnectionState::RateLimited { .. })),
        "expected RateLimited state transition, got: {observed_states:?}"
    );
    Ok(())
}

#[test]
fn composite_branch_session_ids_sanitize_to_strict_flm_serve_header_grammar() {
    use flm_chat::remote_transport::sanitize_flm_session_header_id;

    let branch_sid = "4c165517-b83c-4e0d-b140-aed517750dd0:b_1:d0e995b72b6eb131";
    assert_eq!(
        sanitize_flm_session_header_id(branch_sid).as_deref(),
        Some("4c165517-b83c-4e0d-b140-aed517750dd0_b_1_d0e995b72b6eb131")
    );
    assert_eq!(
        sanitize_flm_session_header_id("..leading.dots").as_deref(),
        Some("_.leading.dots")
    );
    assert_eq!(sanitize_flm_session_header_id("   "), None);
}

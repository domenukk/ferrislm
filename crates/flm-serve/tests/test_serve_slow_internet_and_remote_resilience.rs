// verification-level: V5
//! End-to-end integration tests for `flm-serve` slow-internet & remote model resilience:
//! 1. Periodic `: keepalive` SSE comments emitted on both `/v1/chat/completions` and `/v1/responses`
//!    during slow prefill / slow token generation.
//! 2. `RemoteBackend` activity-based per-chunk read timeouts (surviving streams whose total duration
//!    exceeds `stream_chunk_idle_timeout_ms` when chunks/keepalives arrive within the window) and
//!    automatic mid-stream disconnect recovery using `Last-Event-ID`.
//! 3. `ClusterRouter` peer failover when the primary peer drops or returns HTTP 503 under flaky
//!    network conditions, plus `Last-Event-ID` header forwarding across cluster hops.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Router,
    body::{Body, Bytes, to_bytes},
    extract::State,
    http::{HeaderMap, Request, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use flm_common::GenerationConfig;
use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode};
use flm_serve::{
    AppState, InferenceBackend, RemoteBackend, RemoteConfig, ServeConfig,
    api::chat_stream::{HEADER_COMPLETION_ID, HEADER_LAST_EVENT_ID},
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
    build_router,
    client::{RemoteTokenEvent, RetryPolicy},
    names::HEADER_FLM_ROUTED_NODE,
};
use futures::StreamExt;
use serde_json::json;
use tower::ServiceExt;

const TEST_MODEL_ID: &str = "flm-slow-net-model";

#[derive(Debug)]
struct SlowPrefillBackend {
    model_name: String,
    prefill_delay: Duration,
    token_delay: Duration,
    tokens: Vec<String>,
}

impl SlowPrefillBackend {
    fn new(prefill_delay: Duration, token_delay: Duration, tokens: Vec<String>) -> Self {
        Self {
            model_name: TEST_MODEL_ID.to_owned(),
            prefill_delay,
            token_delay,
            tokens,
        }
    }
}

impl InferenceBackend for SlowPrefillBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn adapter_name(&self) -> String {
        "slow-prefill-mock".to_owned()
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1; text.split_whitespace().count().max(1)])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", tokens.len()))
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        if !self.prefill_delay.is_zero() {
            std::thread::sleep(self.prefill_delay);
        }
        let mut out = String::new();
        let limit = max_tokens
            .unwrap_or(self.tokens.len())
            .min(self.tokens.len());
        for (idx, tok) in self.tokens.iter().take(limit).enumerate() {
            if !self.token_delay.is_zero() {
                std::thread::sleep(self.token_delay);
            }
            out.push_str(tok);
            let tid = u32::try_from(idx.saturating_add(1)).unwrap_or(1);
            if !callback(tok, tid)? {
                break;
            }
        }
        Ok(out)
    }
}

/// 1. Verify that both `/v1/chat/completions` and `/v1/responses` emit periodic `: keepalive`
///    SSE comments during slow prefill and slow token generation.
#[tokio::test]
async fn test_sse_keepalive_emitted_during_slow_prefill_on_chat_and_responses() {
    let backend = Arc::new(SlowPrefillBackend::new(
        Duration::from_millis(160),
        Duration::from_millis(20),
        vec!["Hello ".to_owned(), "world!".to_owned()],
    ));
    let config = ServeConfig {
        read_timeout: Duration::from_millis(40),
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend, config));
    let app = build_router(state);

    // (a) Check POST /v1/chat/completions SSE stream includes `: keepalive`
    let chat_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": TEST_MODEL_ID,
                "stream": true,
                "messages": [{ "role": "user", "content": "Slow prefill chat test" }]
            })
            .to_string(),
        ))
        .expect("build chat request");
    let chat_resp = app.clone().oneshot(chat_req).await.expect("chat response");
    assert_eq!(chat_resp.status(), StatusCode::OK);
    let chat_bytes = to_bytes(chat_resp.into_body(), usize::MAX)
        .await
        .expect("read chat SSE body");
    let chat_text = String::from_utf8_lossy(&chat_bytes);
    assert!(
        chat_text.contains(": keepalive"),
        "Expected `: keepalive` comment during slow prefill on /v1/chat/completions, got:\n{chat_text}"
    );
    assert!(chat_text.contains("data: [DONE]"));

    // (b) Check POST /v1/responses SSE stream includes `: keepalive`
    let responses_req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": TEST_MODEL_ID,
                "stream": true,
                "input": "Slow prefill responses test"
            })
            .to_string(),
        ))
        .expect("build responses request");
    let responses_resp = app
        .oneshot(responses_req)
        .await
        .expect("responses response");
    assert_eq!(responses_resp.status(), StatusCode::OK);
    let responses_bytes = to_bytes(responses_resp.into_body(), usize::MAX)
        .await
        .expect("read responses SSE body");
    let responses_text = String::from_utf8_lossy(&responses_bytes);
    assert!(
        responses_text.contains(": keepalive"),
        "Expected `: keepalive` comment during slow prefill on /v1/responses, got:\n{responses_text}"
    );
    assert!(responses_text.contains("event: response.completed"));
}

#[derive(Clone)]
struct FlakySseServerState {
    calls: Arc<AtomicUsize>,
    observed_last_event_ids: Arc<Mutex<Vec<Option<String>>>>,
}

fn format_sse_token_frame(comp_id: &str, seq: u64, token: &str) -> String {
    let payload = json!({
        "id": comp_id,
        "object": "chat.completion.chunk",
        "created": 1_700_000_000_u64,
        "model": TEST_MODEL_ID,
        "choices": [{
            "index": 0,
            "delta": { "content": token },
            "finish_reason": serde_json::Value::Null
        }]
    });
    format!("id: {comp_id}:{seq}\ndata: {payload}\n\n")
}

async fn handle_flaky_sse_chat(
    State(state): State<FlakySseServerState>,
    headers: HeaderMap,
) -> Response {
    let call_idx = state.calls.fetch_add(1, Ordering::SeqCst);
    let last_event_id = headers
        .get(HEADER_LAST_EVENT_ID)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s.to_owned()),
            Err(err) => {
                tracing::debug!(error = %err, "invalid utf8 in Last-Event-ID");
                None
            }
        });
    state
        .observed_last_event_ids
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(last_event_id.clone());

    let comp_id = "chatcmpl-flaky-1";
    let all_tokens = ["tok0 ", "tok1 ", "tok2 ", "tok3 ", "tok4 "];

    if call_idx == 0 {
        // First connection: drip 3 tokens + keepalive comments slowly (total time ~160ms > 100ms idle timeout),
        // then drop the connection mid-stream before [DONE]!
        let frames = vec![
            ": keepalive\n\n".to_owned(),
            format_sse_token_frame(comp_id, 1, all_tokens[0]),
            ": keepalive\n\n".to_owned(),
            format_sse_token_frame(comp_id, 2, all_tokens[1]),
            format_sse_token_frame(comp_id, 3, all_tokens[2]),
        ];
        let stream = futures::stream::unfold((frames, 0usize), |(frames, idx)| async move {
            let frame = frames.get(idx)?.clone();
            tokio::time::sleep(Duration::from_millis(35)).await;
            Some((
                Ok::<Bytes, std::io::Error>(Bytes::from(frame)),
                (frames, idx + 1),
            ))
        });
        let mut resp = Response::new(Body::from_stream(stream));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        resp.headers_mut().insert(
            HEADER_COMPLETION_ID,
            http::HeaderValue::from_static(comp_id),
        );
        return resp;
    }

    // Reconnection with Last-Event-ID: parse the last sequence number and send remaining tokens + [DONE]
    let resumed_after_seq = last_event_id
        .as_deref()
        .and_then(|raw| raw.rsplit_once(':'))
        .map_or(0usize, |(_, seq_s)| match seq_s.parse::<usize>() {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "invalid Last-Event-ID seq");
                0
            }
        });

    let mut frames = Vec::new();
    for (idx, &tok) in all_tokens.iter().enumerate() {
        let seq = idx + 1;
        if seq > resumed_after_seq {
            frames.push(format_sse_token_frame(comp_id, seq as u64, tok));
        }
    }
    frames.push(format!("id: {comp_id}:6\ndata: [DONE]\n\n"));

    let stream = futures::stream::unfold((frames, 0usize), |(frames, idx)| async move {
        let frame = frames.get(idx)?.clone();
        tokio::time::sleep(Duration::from_millis(25)).await;
        Some((
            Ok::<Bytes, std::io::Error>(Bytes::from(frame)),
            (frames, idx + 1),
        ))
    });
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    resp.headers_mut().insert(
        HEADER_COMPLETION_ID,
        http::HeaderValue::from_static(comp_id),
    );
    resp
}

/// 2. Verify that `RemoteBackend::stream_chat_events` uses activity-based per-chunk read timeouts
///    (surviving streams longer than `stream_chunk_idle_timeout_ms` when chunks/keepalives arrive)
///    and automatically reconnects with `Last-Event-ID` when the TCP stream drops mid-generation.
#[tokio::test]
async fn test_remote_backend_slow_drip_sse_and_midstream_last_event_id_reconnect() {
    let flaky_state = FlakySseServerState {
        calls: Arc::new(AtomicUsize::new(0)),
        observed_last_event_ids: Arc::new(Mutex::new(Vec::new())),
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(handle_flaky_sse_chat))
        .with_state(flaky_state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!(error = %err, "flaky SSE server failed");
        }
    });

    let retry_policy = RetryPolicy {
        base_delay_ms: 15,
        max_single_delay_ms: 100,
        max_retry_duration_ms: 5_000,
        max_attempts: 4,
        // Per-chunk idle timeout is 100ms, while total stream duration across 7 chunks is >220ms!
        stream_chunk_idle_timeout_ms: 100,
    };
    let remote_cfg = RemoteConfig::builder(format!("http://{addr}"))
        .model_name(TEST_MODEL_ID)
        .retry_policy(retry_policy)
        .build()
        .expect("build RemoteConfig");
    let client = RemoteBackend::new(remote_cfg).expect("create RemoteBackend");

    let req = flm_serve::api::dto::ChatCompletionRequest {
        model: Some(TEST_MODEL_ID.to_owned()),
        messages: vec![flm_serve::api::dto::IncomingChatMessage::user(
            "Stream across mid-stream drop",
        )],
        stream: Some(true),
        ..flm_serve::api::dto::ChatCompletionRequest::default()
    };

    let mut stream = client
        .stream_chat_events(&req)
        .await
        .expect("start remote stream");
    let mut collected_content = String::new();
    let mut saw_done = false;
    while let Some(item) = stream.next().await {
        match item.expect("stream event must succeed") {
            RemoteTokenEvent::Content(delta) => collected_content.push_str(&delta),
            RemoteTokenEvent::Done { .. } => {
                saw_done = true;
                break;
            }
            _ => {}
        }
    }

    assert!(saw_done, "Resumed stream must reach RemoteTokenEvent::Done");
    assert_eq!(
        collected_content, "tok0 tok1 tok2 tok3 tok4 ",
        "Stream must deliver all 5 tokens in order without duplication across mid-stream reconnect"
    );
    let recorded_ids = flaky_state
        .observed_last_event_ids
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        recorded_ids,
        vec![None, Some("chatcmpl-flaky-1:3".to_owned())],
        "Second request must carry Last-Event-ID: chatcmpl-flaky-1:3"
    );
}

async fn spawn_peer_server(
    model_id: &'static str,
    fail_with_503: bool,
    observed_last_event_id: Arc<Mutex<Option<String>>>,
) -> std::io::Result<SocketAddr> {
    let app = Router::new()
        .route(
            "/v1/models",
            get(move || async move {
                Json(json!({
                    "object": "list",
                    "data": [{ "id": model_id, "object": "model", "created": 0, "owned_by": "flm" }]
                }))
            }),
        )
        .route(
            "/v1/flm/capabilities",
            get(move || async move {
                Json(json!({
                    "model": model_id,
                    "available_vram_bytes": 8_589_934_592_u64
                }))
            }),
        )
        .route(
            "/v1/flm/stats",
            get(move || async move {
                Json(json!({
                    "active_requests": usize::from(!fail_with_503),
                    "queue_depth": 0,
                    "tokens_per_second": 50.0
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap| {
                let obs = Arc::clone(&observed_last_event_id);
                async move {
                    if let Some(val) = headers.get(HEADER_LAST_EVENT_ID)
                        && let Ok(s) = val.to_str()
                    {
                        *obs.lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) =
                            Some(s.to_owned());
                    }
                    if fail_with_503 {
                        return (
                            StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({ "error": { "message": "peer overloaded" } })),
                        )
                            .into_response();
                    }
                    let sse_body = format!(
                        "{}data: [DONE]\n\n",
                        format_sse_token_frame("chatcmpl-peer-ok", 1, "from-healthy-peer")
                    );
                    let mut resp = Response::new(Body::from(sse_body));
                    *resp.status_mut() = StatusCode::OK;
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        http::HeaderValue::from_static("text/event-stream"),
                    );
                    resp.headers_mut().insert(
                        HEADER_COMPLETION_ID,
                        http::HeaderValue::from_static("chatcmpl-peer-ok"),
                    );
                    resp
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!(error = %err, "peer server error");
        }
    });
    Ok(addr)
}

use axum::Json;

/// 3. Verify that `ClusterRouter` fails over cleanly from a flaky/503 primary peer to a healthy
///    secondary peer and forwards `Last-Event-ID` across cluster hops.
#[tokio::test]
async fn test_cluster_router_peer_failover_and_last_event_id_forwarding() {
    let observed_primary_id = Arc::new(Mutex::new(None));
    let observed_backup_id = Arc::new(Mutex::new(None));
    let flaky_addr = spawn_peer_server("remote-70b", true, observed_primary_id)
        .await
        .expect("spawn flaky peer");
    let healthy_addr = spawn_peer_server("remote-70b", false, Arc::clone(&observed_backup_id))
        .await
        .expect("spawn healthy peer");

    let local_backend = Arc::new(SlowPrefillBackend::new(
        Duration::ZERO,
        Duration::ZERO,
        vec!["local".to_owned()],
    ));
    let config = ServeConfig {
        cluster_routing_mode: ClusterRoutingMode::Auto,
        cluster_peers: vec![
            ClusterPeerConfig {
                name: "peer-flaky".to_owned(),
                url: format!("http://{flaky_addr}"),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles {
                    request_routing: true,
                    layer_range_worker: false,
                    mcp_tools: false,
                },
                layer_range: None,
            },
            ClusterPeerConfig {
                name: "peer-healthy".to_owned(),
                url: format!("http://{healthy_addr}"),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles {
                    request_routing: true,
                    layer_range_worker: false,
                    mcp_tools: false,
                },
                layer_range: None,
            },
        ],
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(local_backend, config));
    let app = build_router(Arc::clone(&state));

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header(HEADER_LAST_EVENT_ID, "chatcmpl-prev:2")
        .body(Body::from(
            json!({
                "model": "remote-70b",
                "stream": true,
                "messages": [{ "role": "user", "content": "Route to remote-70b with failover" }]
            })
            .to_string(),
        ))
        .expect("build cluster request");

    let resp = app.oneshot(req).await.expect("execute cluster request");
    assert_eq!(resp.status(), StatusCode::OK);
    let routed_node = resp
        .headers()
        .get(HEADER_FLM_ROUTED_NODE)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid routed_node header");
                None
            }
        });
    assert_eq!(
        routed_node,
        Some("peer-healthy"),
        "ClusterRouter must fail over from 503 peer-flaky to peer-healthy"
    );

    let body_bytes = to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("read failover SSE body");
    let body_text = String::from_utf8_lossy(&body_bytes);
    assert!(body_text.contains("from-healthy-peer"));

    let forwarded_id = observed_backup_id
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        forwarded_id.as_deref(),
        Some("chatcmpl-prev:2"),
        "ClusterRouter must forward Last-Event-ID header to the target cluster peer"
    );
}

// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! End-to-end `V5` verification for `L177.B.1`:
//! 1. Mid-stream inference error propagation on `/v1/responses`, `/v1/chat/completions`, and
//!    `/ws/v1/chat` without false `response.completed`, `finish_reason: "stop"`, `[DONE]`, or `ChatEvent::Done`.
//! 2. Singleflight concurrent `ClusterPeerPool::refresh_peers_cached`, concurrent peer/endpoint
//!    probing, and per-peer exponential backoff cooldown without invalidating healthy peers' cache.
//! 3. Private `0700` UDS fallback directory resolution (`$XDG_RUNTIME_DIR/flm` and `<temp_dir>/flm-<uid>`),
//!    non-socket/symlink unlink refusal, and bounded TLS handshake timeout on silent TCP clients.
//! 4. Zero-clone `Arc<str>` `BufferedSseEvent` retention in `StreamReplayHub`.

#[cfg(unix)]
use std::path::{Path, PathBuf};
use std::{
    convert::Infallible,
    fs,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{Request, StatusCode},
    routing::get,
};
use flm_chat::{ChatError, ChatEvent};
use flm_common::GenerationConfig;
use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode};
#[cfg(unix)]
use flm_serve::endpoint::{
    MAX_UNIX_SOCKET_PATH_BYTES, PRIVATE_UDS_SUBDIR, PRIVATE_UDS_TEMP_PREFIX,
    resolve_safe_unix_socket_path, resolve_safe_unix_socket_path_with_xdg,
    validate_unix_socket_path,
};
use flm_serve::{
    AppState, ClusterPeerHealthStatus, ClusterPeerPool, InferenceBackend, NamedApiKey, RefreshMode,
    ServeConfig, Server, StreamReplayHub, TokenQuotaPolicy,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
    build_router,
};
use flm_testkit::MockBackend;
use futures::{SinkExt, StreamExt};
use serde::Serialize;
use tokio::{io::AsyncReadExt, sync::mpsc};
use tokio_tungstenite::tungstenite::Message as TungsteniteMessage;
use tower::ServiceExt;

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

const MODEL_ID: &str = "flm-l177-b1-model";
const MAX_SSE_BODY_BYTES: usize = 262_144;

const TEST_SERVER_CERT_PEM: &str = "\
-----BEGIN CERTIFICATE-----\n\
MIIDRDCCAiygAwIBAgIUApCwkk0DRDNbNadTPbUziSy22KAwDQYJKoZIhvcNAQEL\n\
BQAwEjEQMA4GA1UEAwwHVGVzdCBDQTAeFw0yNjA5MTUwMjUyMThaFw0zNjA5MTIw\n\
MjUyMThaMBQxEjAQBgNVBAMMCWxvY2FsaG9zdDCCASIwDQYJKoZIhvcNAQEBBQAD\n\
ggEPADCCAQoCggEBAMtxDYiBXVHRHpUcGTiZc1iH5yqBBDajHTE110dLmYJSUUae\n\
3ZCsro8zmT1/fcWW9ZDcDIGqxCjhQ7Ms6YqQ489zHUYZksvuOwDDEegtgi0McNyW\n\
TOmFoPFsgRSb+RBZTyZqTgRYhRI2c5UzM6zzv+apuZBcs3VXLiDWxp7oOk/zUf/D\n\
OsYiaJ54owquf2ZpbFnIaInv8OunTI82YfaGlilg1drK/aL++wZFFYTvkvHY5/Bs\n\
dcl7tXmNVQyBbxdHnR5EHDA9IMnxGx0KfaWn7PN5bPCb7+wSSxHWbXJU3PoxTNQO\n\
zlIJ87SfVBXkDVr7eLQ9mMu6+2JnB1dDEIc/j3MCAwEAAaOBjzCBjDAMBgNVHRMB\n\
Af8EAjAAMAsGA1UdDwQEAwIFoDATBgNVHSUEDDAKBggrBgEFBQcDATAaBgNVHREE\n\
EzARgglsb2NhbGhvc3SHBH8AAAEwHQYDVR0OBBYEFJCuZJSOCT9MhxAsUcJDAHK2\n\
0IqWMB8GA1UdIwQYMBaAFLrTFHjd23VAJtXzjaDqD8ggd0caMA0GCSqGSIb3DQEB\n\
CwUAA4IBAQAt0Pn/6Ug0JPVan8e1Tl2w7q7ysM81nEoZJPXisps3brkBaSGwkmTV\n\
2wg5gnlWlRCcVLtcoh8By/a+SlhBT09KQn0A5CasKlqgd4uehkWjot5G6STv313m\n\
NNxnNnR9o3oEJ7oRRMvgJH4sAoAw1vkjBStOPypDyi2OKN9qR6CM8Co3ljU5bCv9\n\
3VXpDsn8UN666ymUt5fL5rxdH0tigg39WGsBkRJM1URze7TyjqzQZFEhZA/myt3b\n\
U05qNohRiFam/6knLJNl/pK8l1KyW3qBRRt+/w23PjJ4r2+9RWLeZOOLgGN/m7Z8\n\
YXfYtmlT6Mx9Gm9QBFKwwlmd1uUFpSd2\n\
-----END CERTIFICATE-----\n";

const TEST_SERVER_KEY_PEM: &str = "\
-----BEGIN PRIVATE KEY-----\n\
MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYwggSiAgEAAoIBAQDLcQ2IgV1R0R6V\n\
HBk4mXNYh+cqgQQ2ox0xNddHS5mCUlFGnt2QrK6PM5k9f33FlvWQ3AyBqsQo4UOz\n\
LOmKkOPPcx1GGZLL7jsAwxHoLYItDHDclkzphaDxbIEUm/kQWU8mak4EWIUSNnOV\n\
MzOs87/mqbmQXLN1Vy4g1sae6DpP81H/wzrGImieeKMKrn9maWxZyGiJ7/Drp0yP\n\
NmH2hpYpYNXayv2i/vsGRRWE75Lx2OfwbHXJe7V5jVUMgW8XR50eRBwwPSDJ8Rsd\n\
Cn2lp+zzeWzwm+/sEksR1m1yVNz6MUzUDs5SCfO0n1QV5A1a+3i0PZjLuvtiZwdX\n\
QxCHP49zAgMBAAECggEAFulH0Y8QHWi5qFKecdtbkXrXXoK3y2zEmt1/aHjBHwYk\n\
6m51xsH2dAt8PzVzyqQySlAd2x803DhnpsQba7mJjmazw0iaBFFzX6XtsazTs5MV\n\
Gs0/zYTObUyqSic5U3gGC+4o6csLoX4fDOHT+K8IIPK4V+O4v4bum6V/KjeTvvEV\n\
Fw3IHrltEarAZSABqDhOpg3J35u2AStJeMJ9m/tuAiR0bEy52ZsejomYYn7b6ogK\n\
u2IOk9ku5XoLR20hHhTRNrbDDuBeU/+VIlXCtbHykvb7YXYJXQUl8D1yeNudBHNf\n\
2486hxyqKD0xnoJzDwZEaNbmocS7hu2m7c22z1uV8QKBgQD/wqhAJgG15ELfSRD6\n\
5uLM2bYMTJQLmHvKQbS9W7mKKGmFlDXxUREyGIWwdlUmFYvPLPMPUUUyrHSUUQZ8\n\
VBPJSMfmO9/rgnkwIbgMSGTlFdn1p/FDrQEYB3KtzLBQTiM+HkcAZ3ejtwsDWLoQ\n\
9RWzQwmdUmDtUMsOGi4h1dPRdwKBgQDLodjly/xPGL65De6Vn/I7kjtKmCIN5jDC\n\
SKbb5k8vpuJSKzXd4Ge7gYBZ7nb2cXjfNMB7s0FmPnA/vq4l3qEQaRs3NzvkQ9Fp\n\
p60wecASuah+yJsg3h2nHlfoZzTYJRe8SesEtQW/QKMG3qT4t25hmlcr5P2P9xGh\n\
exOdvzBQ5QKBgCS2DS6ABhjUteCU/VH2WDGtQltLlqh/b61ddxMDGoPBPzxEROXp\n\
i/1T1cS5h4la6GGJgy38rWETrfwoETVBYEGxJ7hdecu1Q63r+R4SOiFD3LBNNe1P\n\
5OtNDmHyEpDEVnyxHeHp+BtQx8zoLHUIqN+9TKD/VRhbU3onud1zct8LAoGAWmx+\n\
Ulzop38HgklrfsnN2SIwbglsZduoHz3/ynpVA4YJzg8eFm7F4X+6LTU1Ym41DHjy\n\
WHvbOLnVQpk739kikJT73uMKF2z+Gvq4b2RBJI+JAPO33zqC1GknBC6AStL93UC9\n\
uhNgf/MF8dEAVOmvfGv69aTz6+/8xkZPCaeSnvkCgYBTr/R5q+ZzQYZ10HBHNd4V\n\
GzzV1Sz270ZWzxeu4G/zNgt+KdkARAitX6eD0Ll5lqwxhATzck+KlTQwBBLOClHK\n\
PC7Nl49+uuXFXjkPweGeb0PAVyg6f/8B5Z4JskGcZ93RtjP4cfg70W4TRx0pW4j+\n\
t/zqH5qjH5ddAjjSuEnBwQ==\n\
-----END PRIVATE KEY-----\n";

#[derive(Debug)]
struct ControllableFailureBackend {
    model: String,
    partial_tokens: Vec<String>,
    fail_encode: AtomicBool,
    fail_mid_stream: AtomicBool,
    error_message: String,
    active_entries: AtomicUsize,
    max_concurrent_entries: AtomicUsize,
}

impl ControllableFailureBackend {
    fn new(partial_tokens: Vec<&str>, error_message: &str) -> Self {
        Self {
            model: MODEL_ID.to_owned(),
            partial_tokens: partial_tokens.into_iter().map(str::to_owned).collect(),
            fail_encode: AtomicBool::new(false),
            fail_mid_stream: AtomicBool::new(true),
            error_message: error_message.to_owned(),
            active_entries: AtomicUsize::new(0),
            max_concurrent_entries: AtomicUsize::new(0),
        }
    }

    fn record_entry(&self) {
        let current = self.active_entries.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_concurrent_entries
            .fetch_max(current, Ordering::AcqRel);
    }

    fn record_exit(&self) {
        self.active_entries.fetch_sub(1, Ordering::AcqRel);
    }
}

impl InferenceBackend for ControllableFailureBackend {
    fn model_name(&self) -> &str {
        &self.model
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

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        if self.fail_encode.load(Ordering::Acquire) {
            return Err("synthetic tokenizer vocabulary corruption".to_owned());
        }
        let count = u32::try_from(prompt.split_whitespace().count().max(4)).unwrap_or(4);
        Ok((1..=count).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("tok_{}", tokens.len()))
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.record_entry();
        let mut out = String::new();
        for (idx, piece) in self.partial_tokens.iter().enumerate() {
            out.push_str(piece);
            let tok_id = u32::try_from(idx + 1).unwrap_or(1);
            match callback(piece, tok_id) {
                Ok(true) => {}
                Ok(false) => {
                    self.record_exit();
                    return Ok(out);
                }
                Err(cb_err) => {
                    self.record_exit();
                    return Err(cb_err);
                }
            }
        }
        if self.fail_mid_stream.load(Ordering::Acquire) {
            self.record_exit();
            return Err(self.error_message.clone());
        }
        self.record_exit();
        Ok(out)
    }

    fn adapter_name(&self) -> String {
        "ControllableFailureBackend".to_owned()
    }
}

#[tokio::test]
async fn test_responses_mid_stream_error_emits_failed_not_completed() -> TestResult {
    let quota_key =
        NamedApiKey::generate("responses-err-key", 7001)?.with_quota(TokenQuotaPolicy {
            total_token_budget: Some(10_000),
            ..TokenQuotaPolicy::default()
        });
    let cfg = ServeConfig {
        named_api_keys: vec![quota_key.clone()],
        ..ServeConfig::default()
    };
    let backend = Arc::new(ControllableFailureBackend::new(
        vec!["partial ", "chunk "],
        "CUDA device lost mid-decode",
    ));
    let state = Arc::new(AppState::new(backend, cfg));
    let app = build_router(Arc::clone(&state));

    let body_bytes = serde_json::to_vec(&serde_json::json!({
        "model": MODEL_ID,
        "input": "Explain speculative decoding",
        "stream": true,
        "max_output_tokens": 128
    }))?;
    let req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {}", quota_key.secret))
        .body(Body::from(body_bytes))?;

    let resp = app.oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let raw_bytes = axum::body::to_bytes(resp.into_body(), MAX_SSE_BODY_BYTES).await?;
    let sse_text = std::str::from_utf8(&raw_bytes)?;

    assert!(
        sse_text.contains("partial ") && sse_text.contains("chunk "),
        "Expected streamed partial output deltas before failure, got:\n{sse_text}"
    );
    assert!(
        sse_text.contains("event: response.failed") || sse_text.contains("event: error"),
        "Expected response.failed / error SSE event on mid-stream failure, got:\n{sse_text}"
    );
    assert!(
        sse_text.contains("CUDA device lost mid-decode"),
        "Expected backend error details in SSE failure event, got:\n{sse_text}"
    );
    assert!(
        !sse_text.contains("event: response.completed"),
        "Must NEVER emit response.completed when backend fails mid-stream:\n{sse_text}"
    );
    assert!(
        !sse_text.contains("\"status\":\"completed\""),
        "Must NEVER report status=completed when backend fails mid-stream:\n{sse_text}"
    );

    let usage = state.quota_tracker.usage_for_key(&quota_key);
    assert!(
        usage.total_tokens_used > 0 && usage.total_tokens_used < 64,
        "Token reservation must commit actual input+partial tokens rather than full 128 max_output_tokens, got {}",
        usage.total_tokens_used
    );
    Ok(())
}

#[tokio::test]
async fn test_chat_completions_mid_stream_error_emits_error_not_stop_or_done() -> TestResult {
    let backend = Arc::new(ControllableFailureBackend::new(
        vec!["hello ", "world "],
        "KV page fault mid-stream",
    ));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    let body_bytes = serde_json::to_vec(&serde_json::json!({
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": "Stream until error"}],
        "stream": true,
        "max_tokens": 64
    }))?;
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body_bytes))?;

    let resp = app.oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let raw_bytes = axum::body::to_bytes(resp.into_body(), MAX_SSE_BODY_BYTES).await?;
    let sse_text = std::str::from_utf8(&raw_bytes)?;

    assert!(
        sse_text.contains("hello ") && sse_text.contains("world "),
        "Expected partial chat completion deltas before error, got:\n{sse_text}"
    );
    assert!(
        sse_text.contains("event: error"),
        "Expected `event: error` SSE frame on mid-stream failure, got:\n{sse_text}"
    );
    assert!(
        sse_text.contains("\"KV page fault mid-stream\"")
            && sse_text.contains("\"type\":\"server_error\""),
        "Expected typed JSON error envelope in SSE stream, got:\n{sse_text}"
    );
    assert!(
        !sse_text.contains("\"finish_reason\":\"stop\""),
        "Must NEVER emit finish_reason=stop on backend mid-stream error:\n{sse_text}"
    );
    assert!(
        !sse_text.contains("data: [DONE]"),
        "Must NEVER emit [DONE] marker on backend mid-stream error:\n{sse_text}"
    );
    Ok(())
}

async fn recv_ws_events_until_terminal(
    ws_stream: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) -> Result<Vec<ChatEvent>, Box<dyn std::error::Error + Send + Sync>> {
    let mut events = Vec::new();
    while let Some(frame_res) =
        tokio::time::timeout(Duration::from_secs(3), ws_stream.next()).await?
    {
        let frame = frame_res?;
        if let TungsteniteMessage::Text(txt) = frame {
            let parsed = ChatEvent::from_ws_json(txt.as_str())?;
            let is_terminal = matches!(parsed, ChatEvent::Done { .. } | ChatEvent::Error(_));
            events.push(parsed);
            if is_terminal {
                break;
            }
        }
    }
    Ok(events)
}

#[tokio::test]
async fn test_ws_chat_encode_error_and_mid_stream_error() -> TestResult {
    let backend = Arc::new(ControllableFailureBackend::new(
        vec!["ws-tok-1 ", "ws-tok-2 "],
        "WS engine failure mid-turn",
    ));
    let backend_concrete = Arc::clone(&backend);
    let dyn_backend: Arc<dyn InferenceBackend> = backend_concrete;
    let server = Arc::new(Server::bind(
        "127.0.0.1:0",
        dyn_backend,
        ServeConfig::default(),
    )?);
    let addr = server.local_addr()?;
    let state = Arc::clone(server.state());
    let srv_clone = Arc::clone(&server);
    let srv_handle = tokio::spawn(async move { srv_clone.run().await });
    tokio::time::sleep(Duration::from_millis(20)).await;

    let ws_url = format!("ws://{addr}/ws/v1/chat");
    let (mut ws_stream, upgrade_resp) = tokio_tungstenite::connect_async(&ws_url).await?;
    assert_eq!(upgrade_resp.status(), StatusCode::SWITCHING_PROTOCOLS);

    // 1. Encode failure must emit ChatEvent::Error(BackendError) and NOT fabricate prompt_tokens = 1.
    backend.fail_encode.store(true, Ordering::Release);
    let send_payload = serde_json::to_string(&serde_json::json!({
        "type": "send",
        "input": {"text": "trigger encode failure"}
    }))?;
    ws_stream
        .send(TungsteniteMessage::Text(send_payload.into()))
        .await?;
    let encode_events = recv_ws_events_until_terminal(&mut ws_stream).await?;
    assert!(
        encode_events.iter().any(|ev| {
            matches!(
                ev,
                ChatEvent::Error(ChatError::BackendError { details })
                    if details.contains("Failed to encode prompt")
            )
        }),
        "Expected ChatEvent::Error on encode failure, got: {encode_events:?}"
    );
    assert!(
        !encode_events
            .iter()
            .any(|ev| matches!(ev, ChatEvent::Done { .. })),
        "Must NOT emit ChatEvent::Done on encode failure: {encode_events:?}"
    );
    assert_eq!(
        state.total_prompt_tokens.load(Ordering::Acquire),
        0,
        "Encode failure must not record fabricated prompt_tokens = 1"
    );

    // 2. Mid-stream backend failure must emit ChatEvent::Error and NOT ChatEvent::Done.
    backend.fail_encode.store(false, Ordering::Release);
    backend.fail_mid_stream.store(true, Ordering::Release);
    let mid_err_payload = serde_json::to_string(&serde_json::json!({
        "type": "send",
        "input": {"text": "trigger mid stream failure"}
    }))?;
    ws_stream
        .send(TungsteniteMessage::Text(mid_err_payload.into()))
        .await?;
    let stream_err_events = recv_ws_events_until_terminal(&mut ws_stream).await?;
    assert!(
        stream_err_events
            .iter()
            .any(|ev| matches!(ev, ChatEvent::Delta { text } if text.contains("ws-tok-1"))),
        "Expected streamed partial WS delta before error, got: {stream_err_events:?}"
    );
    assert!(
        stream_err_events.iter().any(|ev| {
            matches!(
                ev,
                ChatEvent::Error(ChatError::BackendError { details })
                    if details.contains("WS engine failure mid-turn")
            )
        }),
        "Expected ChatEvent::Error on mid-stream failure, got: {stream_err_events:?}"
    );
    assert!(
        !stream_err_events
            .iter()
            .any(|ev| matches!(ev, ChatEvent::Done { .. })),
        "Must NOT emit ChatEvent::Done on mid-stream failure: {stream_err_events:?}"
    );

    server.shutdown();
    srv_handle.abort();
    Ok(())
}

#[tokio::test]
async fn test_ws_chat_acquires_inference_lock_before_backend_generation() -> TestResult {
    let backend = Arc::new(ControllableFailureBackend::new(
        vec!["serialized-ok"],
        "unused",
    ));
    backend.fail_mid_stream.store(false, Ordering::Release);
    let backend_concrete = Arc::clone(&backend);
    let dyn_backend: Arc<dyn InferenceBackend> = backend_concrete;
    let server = Arc::new(Server::bind(
        "127.0.0.1:0",
        dyn_backend,
        ServeConfig::default(),
    )?);
    let addr = server.local_addr()?;
    let state = Arc::clone(server.state());
    let srv_clone = Arc::clone(&server);
    let srv_handle = tokio::spawn(async move { srv_clone.run().await });
    tokio::time::sleep(Duration::from_millis(20)).await;

    let ws_url = format!("ws://{addr}/ws/v1/chat");
    let (mut ws_stream, upgrade_resp) = tokio_tungstenite::connect_async(&ws_url).await?;
    assert_eq!(upgrade_resp.status(), StatusCode::SWITCHING_PROTOCOLS);

    let lock_clone = Arc::clone(&state.inference_lock);
    let (locked_tx, locked_rx) = tokio::sync::oneshot::channel::<()>();
    let blocker = std::thread::spawn(move || {
        let guard = match lock_clone.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Err(err) = locked_tx.send(()) {
            tracing::debug!("locked_tx receiver dropped: {err:?}");
        }
        std::thread::sleep(Duration::from_millis(80));
        drop(guard);
    });
    locked_rx.await?;
    let clean_payload = serde_json::to_string(&serde_json::json!({
        "type": "send",
        "input": {"text": "verify inference_lock"}
    }))?;
    ws_stream
        .send(TungsteniteMessage::Text(clean_payload.into()))
        .await?;
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert_eq!(
        backend.active_entries.load(Ordering::Acquire),
        0,
        "WS generator must block on state.inference_lock while held by another turn"
    );
    let clean_events = recv_ws_events_until_terminal(&mut ws_stream).await?;
    if let Err(join_err) = blocker.join() {
        tracing::warn!("blocker thread panicked: {join_err:?}");
    }
    assert!(
        clean_events
            .iter()
            .any(|ev| matches!(ev, ChatEvent::Done { .. })),
        "Expected clean ChatEvent::Done once inference_lock released, got: {clean_events:?}"
    );
    assert_eq!(backend.max_concurrent_entries.load(Ordering::Acquire), 1);

    server.shutdown();
    srv_handle.abort();
    Ok(())
}

#[derive(Debug)]
struct MockPeerProbeState {
    model_id: String,
    models_hits: AtomicUsize,
    caps_hits: AtomicUsize,
    stats_hits: AtomicUsize,
    probe_delay: Duration,
    fail_probes: AtomicBool,
}

#[derive(Debug, Serialize)]
struct MockModelEntry {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

#[derive(Debug, Serialize)]
struct MockModelsPayload {
    object: &'static str,
    data: Vec<MockModelEntry>,
}

#[derive(Debug, Serialize)]
struct MockCapsPayload {
    model: String,
    available_vram_bytes: u64,
}

#[derive(Debug, Serialize)]
struct MockStatsPayload {
    active_requests: usize,
    queue_depth: usize,
    tokens_per_second: f64,
}

async fn spawn_counting_mock_peer(
    model_id: &str,
    probe_delay: Duration,
) -> Result<
    (String, Arc<MockPeerProbeState>, tokio::task::JoinHandle<()>),
    Box<dyn std::error::Error + Send + Sync>,
> {
    let state = Arc::new(MockPeerProbeState {
        model_id: model_id.to_owned(),
        models_hits: AtomicUsize::new(0),
        caps_hits: AtomicUsize::new(0),
        stats_hits: AtomicUsize::new(0),
        probe_delay,
        fail_probes: AtomicBool::new(false),
    });
    let router = Router::new()
        .route(
            "/v1/models",
            get(|State(st): State<Arc<MockPeerProbeState>>| async move {
                st.models_hits.fetch_add(1, Ordering::AcqRel);
                tokio::time::sleep(st.probe_delay).await;
                if st.fail_probes.load(Ordering::Acquire) {
                    return Err(StatusCode::SERVICE_UNAVAILABLE);
                }
                Ok(Json(MockModelsPayload {
                    object: "list",
                    data: vec![MockModelEntry {
                        id: st.model_id.clone(),
                        object: "model",
                        created: 1,
                        owned_by: "flm",
                    }],
                }))
            }),
        )
        .route(
            "/v1/flm/capabilities",
            get(|State(st): State<Arc<MockPeerProbeState>>| async move {
                st.caps_hits.fetch_add(1, Ordering::AcqRel);
                tokio::time::sleep(st.probe_delay).await;
                if st.fail_probes.load(Ordering::Acquire) {
                    return Err(StatusCode::SERVICE_UNAVAILABLE);
                }
                Ok(Json(MockCapsPayload {
                    model: st.model_id.clone(),
                    available_vram_bytes: 8 * 1024 * 1024 * 1024,
                }))
            }),
        )
        .route(
            "/v1/flm/stats",
            get(|State(st): State<Arc<MockPeerProbeState>>| async move {
                st.stats_hits.fetch_add(1, Ordering::AcqRel);
                tokio::time::sleep(st.probe_delay).await;
                if st.fail_probes.load(Ordering::Acquire) {
                    return Err(StatusCode::SERVICE_UNAVAILABLE);
                }
                Ok(Json(MockStatsPayload {
                    active_requests: 0,
                    queue_depth: 0,
                    tokens_per_second: 120.0,
                }))
            }),
        )
        .with_state(Arc::clone(&state));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let url = format!("http://{addr}");
    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::debug!(error = %err, "mock peer server exited");
        }
    });
    Ok((url, state, handle))
}

fn make_routing_peer_config(name: &str, url: &str) -> ClusterPeerConfig {
    ClusterPeerConfig {
        name: name.to_owned(),
        url: url.to_owned(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles {
            request_routing: true,
            layer_range_worker: false,
            mcp_tools: false,
        },
        layer_range: None,
    }
}

#[tokio::test]
async fn test_cluster_pool_singleflight_concurrent_probing_and_per_peer_cooldown() -> TestResult {
    let (url_healthy, state_healthy, handle_healthy) =
        spawn_counting_mock_peer("cluster-qwen-8b", Duration::from_millis(25)).await?;
    let (url_flaky, state_flaky, handle_flaky) =
        spawn_counting_mock_peer("cluster-qwen-8b", Duration::from_millis(25)).await?;

    let peer_healthy_cfg = make_routing_peer_config("peer-healthy", &url_healthy);
    let peer_flaky_cfg = make_routing_peer_config("peer-flaky", &url_flaky);

    let pool = Arc::new(
        ClusterPeerPool::new(
            ClusterRoutingMode::Auto,
            vec![peer_healthy_cfg, peer_flaky_cfg.clone()],
        )
        .with_refresh_ttl(Duration::from_millis(600))
        .with_base_cooldown(Duration::from_secs(2)),
    );

    // 1. Launch 8 concurrent callers on a cold cache: singleflight must coalesce to 1 probe round per peer!
    let barrier = Arc::new(tokio::sync::Barrier::new(8));
    let mut tasks = Vec::with_capacity(8);
    for _ in 0..8 {
        let pool_clone = Arc::clone(&pool);
        let bar_clone = Arc::clone(&barrier);
        tasks.push(tokio::spawn(async move {
            bar_clone.wait().await;
            pool_clone.refresh_peers_cached().await
        }));
    }
    for task in tasks {
        let peers = task.await?;
        assert_eq!(peers.len(), 2);
        assert!(
            peers
                .iter()
                .all(|p| p.status == ClusterPeerHealthStatus::Healthy)
        );
    }
    assert_eq!(
        state_healthy.models_hits.load(Ordering::Acquire),
        1,
        "8 concurrent refresh_peers_cached callers must issue exactly 1 /v1/models probe to peer-healthy"
    );
    assert_eq!(state_healthy.caps_hits.load(Ordering::Acquire), 1);
    assert_eq!(state_healthy.stats_hits.load(Ordering::Acquire), 1);
    assert_eq!(
        state_flaky.models_hits.load(Ordering::Acquire),
        1,
        "8 concurrent refresh_peers_cached callers must issue exactly 1 /v1/models probe to peer-flaky"
    );

    // 2. Mark peer-flaky unreachable: must set per-peer cooldown WITHOUT invalidating peer-healthy's cache!
    pool.mark_peer_unreachable("peer-flaky", "HTTP 503 upstream overloaded");
    assert!(pool.is_peer_in_cooldown("peer-flaky"));
    assert_eq!(pool.peer_consecutive_failures("peer-flaky"), 1);

    let cached_after_mark = pool.refresh_peers_cached().await;
    assert_eq!(
        state_healthy.models_hits.load(Ordering::Acquire),
        1,
        "mark_peer_unreachable must NOT invalidate healthy peers' refresh cache"
    );
    assert_eq!(state_flaky.models_hits.load(Ordering::Acquire), 1);
    assert!(
        cached_after_mark.iter().any(
            |p| p.config.name == "peer-healthy" && p.status == ClusterPeerHealthStatus::Healthy
        )
    );
    assert!(
        cached_after_mark
            .iter()
            .any(|p| p.config.name == "peer-flaky"
                && p.status == ClusterPeerHealthStatus::Unreachable)
    );

    // 3. Expire cache TTL while peer-flaky is still in cooldown: RespectCooldown probes peer-healthy ONLY!
    pool.invalidate_refresh_cache();
    let cooldown_respecting = pool.refresh_peers_cached().await;
    assert_eq!(
        state_healthy.models_hits.load(Ordering::Acquire),
        2,
        "peer-healthy should be probed once cache TTL expires"
    );
    assert_eq!(
        state_flaky.models_hits.load(Ordering::Acquire),
        1,
        "peer-flaky must be skipped during active exponential backoff cooldown"
    );
    assert!(
        cooldown_respecting
            .iter()
            .any(|p| p.config.name == "peer-flaky"
                && p.status == ClusterPeerHealthStatus::Unreachable)
    );

    // 4. ForceProbeAll (used by GET /v1/flm/cluster/peers) probes peer-flaky immediately and clears cooldown!
    let forced = pool
        .refresh_peers_with_mode(RefreshMode::ForceProbeAll)
        .await;
    assert_eq!(state_flaky.models_hits.load(Ordering::Acquire), 2);
    assert!(!pool.is_peer_in_cooldown("peer-flaky"));
    assert_eq!(pool.peer_consecutive_failures("peer-flaky"), 0);
    assert!(
        forced
            .iter()
            .all(|p| p.status == ClusterPeerHealthStatus::Healthy)
    );

    // 5. upsert_peer clears active cooldown on an updated peer.
    pool.mark_peer_unreachable("peer-flaky", "transient reset");
    assert!(pool.is_peer_in_cooldown("peer-flaky"));
    pool.upsert_peer(peer_flaky_cfg);
    assert!(!pool.is_peer_in_cooldown("peer-flaky"));

    handle_healthy.abort();
    handle_flaky.abort();
    Ok(())
}

#[cfg(unix)]
fn build_long_app_data_dir(root: &Path) -> PathBuf {
    root.join("Containers")
        .join("Shared")
        .join("AppGroup")
        .join("8F9C2E1A-4B5D-4E6F-9A8B-1C2D3E4F5A6B")
        .join("Library")
        .join("Application Support")
        .join("dev.ferrislm.long.socket.directory")
}

#[cfg(unix)]
#[tokio::test]
async fn test_private_uds_fallback_directory_resolution_and_0700_permissions() -> TestResult {
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

    let tmp_guard = tempfile::tempdir()?;
    let long_base_dir = build_long_app_data_dir(tmp_guard.path());
    let euid = flm_serve::endpoint::current_effective_uid();

    let default_resolved = resolve_safe_unix_socket_path(&long_base_dir);
    validate_unix_socket_path(&default_resolved)?;
    let default_parent = default_resolved
        .parent()
        .ok_or("missing parent on resolved UDS path")?;
    assert_ne!(
        default_parent,
        Path::new("/tmp"),
        "Fallback UDS socket must never be placed directly inside world-writable /tmp: {}",
        default_resolved.display()
    );

    let fake_xdg = tmp_guard.path().join("xdg-run");
    fs::create_dir_all(&fake_xdg)?;
    let xdg_sock = resolve_safe_unix_socket_path_with_xdg(&long_base_dir, Some(&fake_xdg));
    validate_unix_socket_path(&xdg_sock)?;
    assert_eq!(
        xdg_sock.parent(),
        Some(fake_xdg.join(PRIVATE_UDS_SUBDIR).as_path())
    );

    let srv_xdg = Server::bind(
        "127.0.0.1:0",
        Arc::new(MockBackend::new(MODEL_ID)),
        ServeConfig {
            unix_socket_path: Some(xdg_sock),
            ..ServeConfig::default()
        },
    )?;
    let xdg_subdir_meta = fs::symlink_metadata(fake_xdg.join(PRIVATE_UDS_SUBDIR))?;
    assert!(xdg_subdir_meta.is_dir() && !xdg_subdir_meta.file_type().is_symlink());
    assert_eq!(xdg_subdir_meta.uid(), euid);
    assert_eq!(xdg_subdir_meta.permissions().mode() & 0o777, 0o700);
    srv_xdg.shutdown();

    let uid_sock = resolve_safe_unix_socket_path_with_xdg(&long_base_dir, None);
    assert!(uid_sock.to_string_lossy().len() <= MAX_UNIX_SOCKET_PATH_BYTES);
    let expected_uid_dirname = format!("{PRIVATE_UDS_TEMP_PREFIX}{euid}");
    assert_eq!(
        uid_sock
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str()),
        Some(expected_uid_dirname.as_str())
    );
    let srv_uid = Server::bind(
        "127.0.0.1:0",
        Arc::new(MockBackend::new(MODEL_ID)),
        ServeConfig {
            unix_socket_path: Some(uid_sock.clone()),
            ..ServeConfig::default()
        },
    )?;
    let uid_parent = uid_sock.parent().ok_or("missing uid_sock parent")?;
    let uid_dir_meta = fs::symlink_metadata(uid_parent)?;
    assert_eq!(uid_dir_meta.uid(), euid);
    assert_eq!(uid_dir_meta.permissions().mode() & 0o777, 0o700);
    srv_uid.shutdown();
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn test_uds_refuses_non_socket_unlink_and_symlink_parent() -> TestResult {
    let tmp_guard = tempfile::tempdir()?;
    let regular_file = tmp_guard.path().join("important_regular_file.sock");
    fs::write(&regular_file, b"do-not-delete")?;
    let bind_regular = Server::bind(
        "127.0.0.1:0",
        Arc::new(MockBackend::new(MODEL_ID)),
        ServeConfig {
            unix_socket_path: Some(regular_file.clone()),
            ..ServeConfig::default()
        },
    );
    assert!(
        bind_regular.is_err(),
        "Server::bind must refuse to unlink an existing regular file at unix_socket_path"
    );
    assert_eq!(fs::read(&regular_file)?, b"do-not-delete");

    let symlink_sock = tmp_guard.path().join("symlink_to_regular.sock");
    std::os::unix::fs::symlink(&regular_file, &symlink_sock)?;
    let bind_symlink = Server::bind(
        "127.0.0.1:0",
        Arc::new(MockBackend::new(MODEL_ID)),
        ServeConfig {
            unix_socket_path: Some(symlink_sock.clone()),
            ..ServeConfig::default()
        },
    );
    assert!(
        bind_symlink.is_err(),
        "Server::bind must refuse to unlink a symlink at unix_socket_path"
    );
    assert!(
        fs::symlink_metadata(&symlink_sock)?
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read(&regular_file)?, b"do-not-delete");

    let real_dir = tmp_guard.path().join("real_dir");
    fs::create_dir_all(&real_dir)?;
    let symlink_parent = tmp_guard.path().join("symlink_dir");
    std::os::unix::fs::symlink(&real_dir, &symlink_parent)?;
    let bind_sym_parent = Server::bind(
        "127.0.0.1:0",
        Arc::new(MockBackend::new(MODEL_ID)),
        ServeConfig {
            unix_socket_path: Some(symlink_parent.join("flm.sock")),
            ..ServeConfig::default()
        },
    );
    assert!(
        bind_sym_parent.is_err(),
        "Server::bind must reject symlink parent directory for unix_socket_path"
    );
    Ok(())
}

#[tokio::test]
async fn test_tls_handshake_timeout_closes_silent_tcp_client() -> TestResult {
    let tmp_dir = tempfile::tempdir()?;
    let cert_path = tmp_dir.path().join("server-cert.pem");
    let key_path = tmp_dir.path().join("server-key.pem");
    fs::write(&cert_path, TEST_SERVER_CERT_PEM)?;
    fs::write(&key_path, TEST_SERVER_KEY_PEM)?;

    let cfg = ServeConfig {
        tls_cert: Some(cert_path),
        tls_key: Some(key_path),
        read_timeout: Duration::from_millis(150),
        ..ServeConfig::default()
    };
    let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new(MODEL_ID));
    let server = Arc::new(Server::bind("127.0.0.1:0", backend, cfg)?);
    let addr = server.local_addr()?;
    let srv_clone = Arc::clone(&server);
    let srv_task = tokio::spawn(async move { srv_clone.run().await });
    tokio::time::sleep(Duration::from_millis(20)).await;

    let mut silent_client = tokio::net::TcpStream::connect(addr).await?;
    let mut probe_buf = [0_u8; 16];
    let read_outcome =
        tokio::time::timeout(Duration::from_secs(2), silent_client.read(&mut probe_buf)).await;

    server.shutdown();
    srv_task.abort();

    let bytes_read = read_outcome.map_err(|elapsed| {
        format!("Silent TCP client hung past TLS handshake read_timeout: {elapsed}")
    })??;
    assert_eq!(
        bytes_read, 0,
        "Server must drop silent TCP connection on TLS handshake timeout (EOF == 0 bytes)"
    );
    Ok(())
}

#[test]
fn test_replay_hub_zero_clone_arc_str_retention() -> TestResult {
    let hub = StreamReplayHub::new(Duration::from_secs(15));
    let cancel_token = Arc::new(AtomicBool::new(false));
    let (live_tx, mut live_rx) = mpsc::channel::<Result<axum::response::sse::Event, Infallible>>(8);
    let slot = hub.register_stream_slot("chatcmpl-l177-arc", cancel_token, live_tx);

    assert!(slot.append_event(Some("flm.stats"), "{\"tps\":99.5}"));
    let first_live = live_rx
        .try_recv()
        .map_err(|e| format!("expected live event: {e}"))?;
    let live_ev = first_live?;
    drop(live_ev);

    let snap_a = slot.retained_events_snapshot();
    let snap_b = slot.retained_events_snapshot();
    let ev_a = snap_a.first().ok_or("missing snap_a[0]")?;
    let ev_b = snap_b.first().ok_or("missing snap_b[0]")?;

    assert!(
        Arc::ptr_eq(&ev_a.event_id, &ev_b.event_id),
        "BufferedSseEvent::event_id must share Arc<str> allocation across clones"
    );
    assert!(
        Arc::ptr_eq(&ev_a.data, &ev_b.data),
        "BufferedSseEvent::data must share Arc<str> allocation across clones"
    );
    let name_a = ev_a.event_name.as_ref().ok_or("missing event_name a")?;
    let name_b = ev_b.event_name.as_ref().ok_or("missing event_name b")?;
    assert!(
        Arc::ptr_eq(name_a, name_b),
        "BufferedSseEvent::event_name must share Arc<str> allocation across clones"
    );
    Ok(())
}

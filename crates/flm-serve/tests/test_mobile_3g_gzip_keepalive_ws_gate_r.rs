// verification-level: V5
//! Gate R integration tests for `flm-serve` mobile / 3G streaming, HTTP `gzip` compression,
//! `410 Gone` replay expiry, `PrefillTurnSlotGuard` admission lifetime, `/v1/messages` & `/api/chat`
//! keepalives + disconnect cancellation, protocol message conversion, `/ws/v1/chat` mid-turn `Stop`,
//! and `flm-serve::client` resilience.
#![cfg(test)]

use std::{
    io::Read as _,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    body::{Body, to_bytes},
    extract::ConnectInfo,
    http::{Request, StatusCode, header},
};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use flm_agent::GenerationHandle as _;
use flm_chat::{ChatEvent, FinishReason as WsFinishReason};
use flm_common::GenerationConfig;
use flm_serve::{
    InferenceBackend, RuntimeBackend, ServeConfig, Server,
    api::{
        chat_stream::{
            DEFAULT_RECONNECT_GRACE_PERIOD, HEADER_COMPLETION_ID, HEADER_LAST_EVENT_ID,
            StreamReplayHub,
        },
        dto::{
            ChatCompletionChunkDeltaToolCall, ChatCompletionRequest, FunctionCallDeltaPayload,
            IncomingChatMessage,
        },
        ollama::lifecycle::set_expose_web_for_state,
        replay_hub::HEADER_RESUME_COMPLETION_ID,
    },
    auth_keys::NamedApiKey,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
    build_router,
    client::{
        RemoteAgentHandle, RemoteBackend, RemoteConfig, RemoteTokenEvent, RetryPolicy,
        stream::create_remote_event_stream,
    },
    names,
    state::AppState,
};
use futures::{SinkExt as _, StreamExt as _};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::TcpStream,
};
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tower::ServiceExt as _;

#[derive(Debug)]
struct ScriptedStreamBackend {
    model: &'static str,
    prefill_delay: Duration,
    token_delay: Duration,
    chunk_count: usize,
    emitted_tokens: Arc<AtomicUsize>,
    started_generations: Arc<AtomicUsize>,
    last_prompt: Arc<Mutex<String>>,
}

impl ScriptedStreamBackend {
    fn new(
        prefill_delay: Duration,
        token_delay: Duration,
        chunk_count: usize,
    ) -> (
        Arc<Self>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<Mutex<String>>,
    ) {
        let emitted = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(AtomicUsize::new(0));
        let last_prompt = Arc::new(Mutex::new(String::new()));
        let backend = Arc::new(Self {
            model: "flm-mobile-gate-r",
            prefill_delay,
            token_delay,
            chunk_count,
            emitted_tokens: Arc::clone(&emitted),
            started_generations: Arc::clone(&started),
            last_prompt: Arc::clone(&last_prompt),
        });
        (backend, emitted, started, last_prompt)
    }
}

impl InferenceBackend for ScriptedStreamBackend {
    fn model_name(&self) -> &str {
        self.model
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok((0..prompt.len().clamp(1, 64))
            .map(|i| u32::try_from(i + 1).unwrap_or(1))
            .collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", tokens.len()))
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        _config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        prompt.clone_into(&mut self.last_prompt.lock().expect("lock last_prompt"));
        self.started_generations.fetch_add(1, Ordering::SeqCst);
        if !self.prefill_delay.is_zero() {
            std::thread::sleep(self.prefill_delay);
        }
        let limit = max_tokens.unwrap_or(self.chunk_count).min(self.chunk_count);
        let mut full = String::new();
        for idx in 0..limit {
            if !self.token_delay.is_zero() {
                std::thread::sleep(self.token_delay);
            }
            let piece = format!("tok_{idx:03} ");
            let tok_id = u32::try_from(idx + 1).unwrap_or(1);
            self.emitted_tokens.fetch_add(1, Ordering::SeqCst);
            full.push_str(&piece);
            if !callback(&piece, tok_id)? {
                break;
            }
        }
        Ok(full)
    }

    fn adapter_name(&self) -> String {
        "gate-r-adapter".to_owned()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_slow_3g_sse_reader_receives_all_320_chunks_through_done_without_false_disconnect() {
    assert_eq!(
        DEFAULT_RECONNECT_GRACE_PERIOD,
        Duration::from_secs(90),
        "DEFAULT_RECONNECT_GRACE_PERIOD must be 90s for mobile elevator/tunnel drops"
    );

    let prev_grace = StreamReplayHub::global().reconnect_grace_period();
    StreamReplayHub::global().set_reconnect_grace_period(Duration::from_secs(2));

    let total_chunks = 320usize;
    let (backend, emitted, _started, _prompt) =
        ScriptedStreamBackend::new(Duration::ZERO, Duration::from_millis(2), total_chunks);
    let backend_dyn: Arc<dyn InferenceBackend> = backend;
    let server = Arc::new(
        Server::bind(
            "127.0.0.1:0",
            backend_dyn,
            ServeConfig {
                max_tokens_cap: 1024,
                default_max_tokens: 512,
                ..ServeConfig::default()
            },
        )
        .expect("bind server"),
    );
    let addr = server.local_addr().expect("local_addr");
    let srv_runner = Arc::clone(&server);
    let srv_task = tokio::spawn(async move {
        if let Err(err) = srv_runner.run().await {
            tracing::debug!(error = %err, "server exited");
        }
    });

    let req_json = json!({
        "model": "flm-mobile-gate-r",
        "stream": true,
        "max_tokens": total_chunks,
        "messages": [{ "role": "user", "content": "Stream 320 tokens to a 4 KiB/s 3G socket" }]
    })
    .to_string();

    let mut tcp = TcpStream::connect(addr).await.expect("connect 3G socket");
    let raw_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req_json}",
        req_json.len()
    );
    tcp.write_all(raw_http.as_bytes())
        .await
        .expect("write HTTP request");

    // Simulate a slow 3G reader draining at ~4 KiB/s (128 bytes every 32ms -> ~20s for ~80 KiB SSE)
    let mut raw_resp = Vec::new();
    let mut small_buf = [0_u8; 128];
    loop {
        let n = tcp.read(&mut small_buf).await.expect("read 3G chunk");
        if n == 0 {
            break;
        }
        raw_resp.extend_from_slice(&small_buf[..n]);
        tokio::time::sleep(Duration::from_millis(32)).await;
    }

    StreamReplayHub::global().set_reconnect_grace_period(prev_grace);
    server.shutdown();
    if let Err(err) = srv_task.await {
        tracing::debug!(error = %err, "join server task");
    }

    let full_text = String::from_utf8_lossy(&raw_resp);
    assert!(
        full_text.contains("data: [DONE]"),
        "Slow 3G reader must receive terminal data: [DONE], tail:\n{}",
        &full_text[full_text.len().saturating_sub(400)..]
    );
    assert!(
        !full_text.contains("flm.replay_gap"),
        "Active slow 3G reader must never suffer flm.replay_gap truncation"
    );
    assert_eq!(emitted.load(Ordering::SeqCst), total_chunks);

    let mut assembled_content = String::new();
    for line in full_text.lines() {
        let trimmed = line.trim();
        if let Some(data_str) = trimmed.strip_prefix("data: ") {
            if data_str == "[DONE]" {
                continue;
            }
            let val: serde_json::Value =
                serde_json::from_str(data_str).expect("parse SSE data JSON");
            if let Some(piece) = val["choices"][0]["delta"]["content"].as_str() {
                assembled_content.push_str(piece);
            }
        }
    }

    let mut expected_content = String::with_capacity(total_chunks * 8);
    for idx in 0..total_chunks {
        std::fmt::Write::write_fmt(&mut expected_content, format_args!("tok_{idx:03} "))
            .expect("write expected token");
    }
    assert_eq!(
        assembled_content, expected_content,
        "Slow 3G reader must receive 100% of 320 generated tokens in exact order"
    );
}

#[tokio::test]
async fn test_expired_and_cross_tenant_last_event_id_on_post_returns_http_410_gone() {
    let mut alpha_key = NamedApiKey::generate("alpha", 1).expect("alpha key");
    alpha_key.quota.rpm = None;
    let beta_key = NamedApiKey::generate("beta", 2).expect("beta key");
    let alpha_secret = alpha_key.secret.clone();
    let beta_secret = beta_key.secret.clone();

    let (backend, _emitted, started_generations, _prompt) =
        ScriptedStreamBackend::new(Duration::ZERO, Duration::ZERO, 4);
    let backend_dyn: Arc<dyn InferenceBackend> = backend;
    let state = Arc::new(AppState::new(
        backend_dyn,
        ServeConfig {
            named_api_keys: vec![alpha_key, beta_key],
            ..ServeConfig::default()
        },
    ));
    let app = build_router(Arc::clone(&state));

    let expired_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::AUTHORIZATION, format!("Bearer {alpha_secret}"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(HEADER_LAST_EVENT_ID, "chatcmpl-expired-xyz:4")
        .extension(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 45001))))
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "stream": true,
                "messages": [{ "role": "user", "content": "Hello" }]
            })
            .to_string(),
        ))
        .expect("build expired req");

    let expired_resp = app.clone().oneshot(expired_req).await.expect("oneshot");
    assert_eq!(
        expired_resp.status(),
        StatusCode::GONE,
        "Expired Last-Event-ID on POST /v1/chat/completions must return 410 Gone"
    );
    let expired_bytes = to_bytes(expired_resp.into_body(), 16_384)
        .await
        .expect("read 410 body");
    let expired_json: serde_json::Value =
        serde_json::from_slice(&expired_bytes).expect("parse 410 json");
    assert_eq!(
        expired_json["error"]["code"].as_str(),
        Some("replay_stream_expired")
    );
    assert_eq!(
        started_generations.load(Ordering::SeqCst),
        0,
        "410 Gone must NEVER fall through and spawn a new cmpl_B generation"
    );

    let unknown_resume_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::AUTHORIZATION, format!("Bearer {alpha_secret}"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(HEADER_RESUME_COMPLETION_ID, "chatcmpl-missing-999")
        .extension(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 45002))))
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "stream": true,
                "messages": [{ "role": "user", "content": "Hello" }]
            })
            .to_string(),
        ))
        .expect("build unknown resume req");
    let unknown_resume_resp = app
        .clone()
        .oneshot(unknown_resume_req)
        .await
        .expect("oneshot");
    assert_eq!(unknown_resume_resp.status(), StatusCode::GONE);
    assert_eq!(started_generations.load(Ordering::SeqCst), 0);

    let alpha_start = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::AUTHORIZATION, format!("Bearer {alpha_secret}"))
        .header(header::CONTENT_TYPE, "application/json")
        .extension(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 45003))))
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "stream": true,
                "messages": [{ "role": "user", "content": "Alpha secret turn" }]
            })
            .to_string(),
        ))
        .expect("alpha start");
    let alpha_resp = app.clone().oneshot(alpha_start).await.expect("alpha resp");
    assert_eq!(alpha_resp.status(), StatusCode::OK);
    let alpha_cid = alpha_resp
        .headers()
        .get(HEADER_COMPLETION_ID)
        .expect("cid")
        .to_str()
        .expect("utf8")
        .to_owned();
    let alpha_bytes = to_bytes(alpha_resp.into_body(), 65_536)
        .await
        .expect("drain alpha");
    assert!(!alpha_bytes.is_empty());
    let gens_after_alpha = started_generations.load(Ordering::SeqCst);
    assert_eq!(gens_after_alpha, 1);

    let beta_hijack = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::AUTHORIZATION, format!("Bearer {beta_secret}"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(HEADER_LAST_EVENT_ID, format!("{alpha_cid}:1"))
        .extension(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 45004))))
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "stream": true,
                "messages": [{ "role": "user", "content": "Hijack" }]
            })
            .to_string(),
        ))
        .expect("beta hijack");
    let beta_resp = app.oneshot(beta_hijack).await.expect("beta resp");
    assert_eq!(beta_resp.status(), StatusCode::GONE);
    assert_eq!(
        started_generations.load(Ordering::SeqCst),
        gens_after_alpha,
        "Cross-tenant POST Last-Event-ID must return 410 Gone without spawning generation"
    );
}

#[tokio::test]
async fn test_gzip_sse_streaming_gzip_request_decompression_zip_bomb_and_web_search_501() {
    let (backend, _emitted, _started, _prompt) =
        ScriptedStreamBackend::new(Duration::ZERO, Duration::from_millis(5), 40);
    let backend_dyn: Arc<dyn InferenceBackend> = backend;
    let state = Arc::new(AppState::new(
        backend_dyn,
        ServeConfig {
            max_body_bytes: 64 * 1024,
            ..ServeConfig::default()
        },
    ));
    set_expose_web_for_state(&state, true);
    let app = build_router(Arc::clone(&state));

    let plain_req = json!({
        "model": "flm-mobile-gate-r",
        "stream": true,
        "max_tokens": 40,
        "messages": [{ "role": "user", "content": "Compress SSE chunks with Sync flush!" }]
    })
    .to_string();
    let mut req_gz = GzEncoder::new(Vec::new(), Compression::fast());
    std::io::Write::write_all(&mut req_gz, plain_req.as_bytes()).expect("gzip write");
    let gz_req_bytes = req_gz.finish().expect("gzip finish");

    let sse_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "gzip")
        .header(header::ACCEPT_ENCODING, "gzip")
        .body(Body::from(gz_req_bytes))
        .expect("build gzip sse req");

    let sse_resp = app.clone().oneshot(sse_req).await.expect("sse resp");
    assert_eq!(sse_resp.status(), StatusCode::OK);
    assert_eq!(
        sse_resp
            .headers()
            .get(header::CONTENT_ENCODING)
            .map(|v| v.to_str().expect("utf8 encoding")),
        Some("gzip")
    );
    let vary_hdr = sse_resp
        .headers()
        .get(header::VARY)
        .map_or("", |v| v.to_str().expect("utf8 vary"));
    assert!(
        vary_hdr.to_ascii_lowercase().contains("accept-encoding"),
        "Expected Vary: Accept-Encoding, got '{vary_hdr}'"
    );
    assert!(
        sse_resp.headers().get(header::CONTENT_LENGTH).is_none(),
        "Compressed streaming response must not carry stale Content-Length"
    );

    let mut data_stream = sse_resp.into_body().into_data_stream();
    let mut compressed_chunks = Vec::new();
    while let Some(chunk_res) = data_stream.next().await {
        let b = chunk_res.expect("read compressed SSE chunk");
        if !b.is_empty() {
            compressed_chunks.push(b);
        }
    }
    assert!(
        compressed_chunks.len() >= 5,
        "Streaming gzip SSE must flush incremental chunks (Sync flush) rather than buffering whole stream into 1 chunk (got {} chunks)",
        compressed_chunks.len()
    );
    let total_wire_bytes: usize = compressed_chunks.iter().map(axum::body::Bytes::len).sum();
    let concatenated_gz: Vec<u8> = compressed_chunks
        .into_iter()
        .flat_map(|b| b.to_vec())
        .collect();
    let mut decompressed_sse = String::new();
    GzDecoder::new(concatenated_gz.as_slice())
        .read_to_string(&mut decompressed_sse)
        .expect("gunzip SSE stream");
    assert!(decompressed_sse.contains("tok_000 "));
    assert!(decompressed_sse.contains("tok_039 "));
    assert!(decompressed_sse.contains("data: [DONE]"));
    assert!(
        total_wire_bytes < decompressed_sse.len().div_euclid(2),
        "Gzip SSE wire size ({total_wire_bytes} B) must compress repetitive JSON substantially vs raw ({} B)",
        decompressed_sse.len()
    );

    let models_req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header(header::ACCEPT_ENCODING, "br;q=1.0, gzip;q=0.8")
        .body(Body::empty())
        .expect("models req");
    let models_resp = app.clone().oneshot(models_req).await.expect("models resp");
    assert_eq!(models_resp.status(), StatusCode::OK);
    assert_eq!(
        models_resp
            .headers()
            .get(header::CONTENT_ENCODING)
            .map(|v| v.to_str().expect("utf8 encoding")),
        Some("gzip")
    );
    let models_gz = to_bytes(models_resp.into_body(), 65_536)
        .await
        .expect("models bytes");
    let mut models_json_str = String::new();
    GzDecoder::new(models_gz.as_ref())
        .read_to_string(&mut models_json_str)
        .expect("gunzip /v1/models");
    let models_val: serde_json::Value =
        serde_json::from_str(&models_json_str).expect("parse /v1/models JSON");
    assert_eq!(models_val["object"].as_str(), Some("list"));

    let bomb_plain = vec![b' '; 256 * 1024];
    let mut bomb_gz = GzEncoder::new(Vec::new(), Compression::best());
    std::io::Write::write_all(&mut bomb_gz, &bomb_plain).expect("write bomb");
    let bomb_compressed = bomb_gz.finish().expect("finish bomb");
    assert!(bomb_compressed.len() < 4096);

    let bomb_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "gzip")
        .body(Body::from(bomb_compressed))
        .expect("bomb req");
    let bomb_resp = app.clone().oneshot(bomb_req).await.expect("bomb resp");
    assert_eq!(
        bomb_resp.status(),
        StatusCode::PAYLOAD_TOO_LARGE,
        "Decompressed gzip zip-bomb exceeding max_body_bytes must be rejected with 413"
    );

    let ws_req = Request::builder()
        .method("POST")
        .uri(names::PATH_API_EXPERIMENTAL_WEB_SEARCH)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({ "query": "ferrislm" }).to_string()))
        .expect("web_search req");
    let ws_resp = app.oneshot(ws_req).await.expect("web_search resp");
    assert!(
        ws_resp.status() == StatusCode::NOT_IMPLEMENTED
            || ws_resp.status() == StatusCode::SERVICE_UNAVAILABLE,
        "Unconfigured web_search must return 501 or 503 instead of 500, got {}",
        ws_resp.status()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_v1_messages_and_ollama_chat_keepalive_and_disconnect_stop() {
    let (slow_prefill_backend, _emitted, _started, _prompt) =
        ScriptedStreamBackend::new(Duration::from_millis(1100), Duration::ZERO, 3);
    let slow_dyn: Arc<dyn InferenceBackend> = slow_prefill_backend;
    let state_keepalive = Arc::new(AppState::new(
        slow_dyn,
        ServeConfig {
            write_timeout: Duration::from_millis(450),
            ..ServeConfig::default()
        },
    ));
    let app_keepalive = build_router(state_keepalive);

    let anth_req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "max_tokens": 3,
                "stream": true,
                "messages": [{ "role": "user", "content": "Slow prefill keepalive check" }]
            })
            .to_string(),
        ))
        .expect("anth req");
    let anth_resp = app_keepalive
        .clone()
        .oneshot(anth_req)
        .await
        .expect("anth resp");
    assert_eq!(anth_resp.status(), StatusCode::OK);
    let anth_bytes = to_bytes(anth_resp.into_body(), 65_536)
        .await
        .expect("/v1/messages stream must survive slow prefill > write_timeout via ping keepalive");
    let anth_text = String::from_utf8_lossy(&anth_bytes);
    assert!(
        anth_text.contains("event: ping\ndata: {\"type\":\"ping\"}"),
        "Expected Anthropic SSE ping frame during slow prefill, got:\n{anth_text}"
    );
    assert!(anth_text.contains("event: message_stop"));

    let ollama_req = Request::builder()
        .method("POST")
        .uri(names::PATH_API_CHAT)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "stream": true,
                "messages": [{ "role": "user", "content": "Slow prefill ollama check" }]
            })
            .to_string(),
        ))
        .expect("ollama req");
    let ollama_resp = app_keepalive
        .oneshot(ollama_req)
        .await
        .expect("ollama resp");
    assert_eq!(ollama_resp.status(), StatusCode::OK);
    let ollama_bytes = to_bytes(ollama_resp.into_body(), 65_536)
        .await
        .expect("/api/chat stream must survive slow prefill > write_timeout via heartbeat");
    let ollama_text = String::from_utf8_lossy(&ollama_bytes);
    assert!(ollama_text.contains("\"done\":true"));

    let (disc_backend, disc_emitted, _disc_started, _disc_prompt) =
        ScriptedStreamBackend::new(Duration::ZERO, Duration::from_millis(15), 200);
    let disc_dyn: Arc<dyn InferenceBackend> = disc_backend;
    let state_disc = Arc::new(AppState::new(disc_dyn, ServeConfig::default()));
    let app_disc = build_router(state_disc);

    let disc_req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "max_tokens": 200,
                "stream": true,
                "messages": [{ "role": "user", "content": "Disconnect early" }]
            })
            .to_string(),
        ))
        .expect("disc req");
    let disc_resp = app_disc.oneshot(disc_req).await.expect("disc resp");
    let mut disc_stream = disc_resp.into_body().into_data_stream();
    let first = disc_stream
        .next()
        .await
        .expect("chunk 1")
        .expect("chunk 1 ok");
    assert!(!first.is_empty());
    let second = disc_stream
        .next()
        .await
        .expect("chunk 2")
        .expect("chunk 2 ok");
    assert!(!second.is_empty());
    drop(disc_stream);

    tokio::time::sleep(Duration::from_millis(120)).await;
    let total_after_drop = disc_emitted.load(Ordering::SeqCst);
    assert!(
        total_after_drop < 30,
        "Client disconnect on /v1/messages must halt generation immediately (emitted {total_after_drop} of 200 tokens)"
    );
}

#[tokio::test]
async fn test_anthropic_tool_result_ordering_and_responses_assistant_turn_consolidation() {
    let (backend, _emitted, _started, last_prompt) =
        ScriptedStreamBackend::new(Duration::ZERO, Duration::ZERO, 2);
    let backend_dyn: Arc<dyn InferenceBackend> = backend;
    let app = build_router(Arc::new(AppState::new(backend_dyn, ServeConfig::default())));

    // 1. Anthropic POST /v1/messages with [Text("BEFORE_MARKER"), ToolResult(id="toolu_42", is_error=true), Text("AFTER_MARKER")]
    let anth_req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "max_tokens": 8,
                "stream": false,
                "messages": [{
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "BEFORE_MARKER" },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_42",
                            "content": [{ "type": "text", "text": "Connection refused" }],
                            "is_error": true
                        },
                        { "type": "text", "text": "AFTER_MARKER" }
                    ]
                }]
            })
            .to_string(),
        ))
        .expect("build anth req");
    let anth_resp = app.clone().oneshot(anth_req).await.expect("anth resp");
    assert_eq!(anth_resp.status(), StatusCode::OK);
    let rendered_anth = last_prompt.lock().expect("lock prompt").clone();
    let before_pos = rendered_anth
        .find("BEFORE_MARKER")
        .expect("BEFORE_MARKER in prompt");
    let tool_pos = rendered_anth
        .find("Connection refused")
        .expect("tool result in prompt");
    let after_pos = rendered_anth
        .find("AFTER_MARKER")
        .expect("AFTER_MARKER in prompt");
    assert!(
        before_pos < tool_pos && tool_pos < after_pos,
        "Anthropic blocks must preserve exact [BEFORE -> tool_result -> AFTER] order in rendered prompt:\n{rendered_anth}"
    );
    assert!(
        rendered_anth.contains("toolu_42") && rendered_anth.to_ascii_lowercase().contains("error"),
        "Rendered Anthropic tool_result must preserve tool_use_id and is_error:\n{rendered_anth}"
    );

    // 2. OpenAI POST /v1/responses consolidating consecutive reasoning + assistant text + parallel function_calls
    let resp_req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "flm-mobile-gate-r",
                "stream": false,
                "input": [
                    { "type": "message", "role": "user", "content": "Compare Zurich and Tokyo" },
                    { "type": "reasoning", "summary": "Need two weather calls" },
                    { "type": "message", "role": "assistant", "content": "Checking both cities." },
                    { "type": "function_call", "call_id": "call_zrh", "name": "get_weather", "arguments": "{\"city\":\"Zurich\"}" },
                    { "type": "function_call", "call_id": "call_tyo", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}" },
                    { "type": "function_call_output", "call_id": "call_zrh", "output": "Zurich: 18C" }
                ]
            })
            .to_string(),
        ))
        .expect("build responses req");
    let r_resp = app.oneshot(resp_req).await.expect("responses resp");
    assert_eq!(r_resp.status(), StatusCode::OK);
    let rendered_resp = last_prompt.lock().expect("lock prompt").clone();
    // ChatML wraps each assistant message with `<|im_start|>assistant` plus a trailing generation prompt `<|im_start|>assistant`.
    // Consolidated history = 1 historical assistant turn + 1 trailing assistant generation header = 2 occurrences (NOT 5!).
    let assistant_header_count = rendered_resp.matches("<|im_start|>assistant").count();
    assert_eq!(
        assistant_header_count, 2,
        "Expected 1 consolidated historical assistant turn (+1 generation prompt = 2 total), got {assistant_header_count} in:\n{rendered_resp}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_ws_v1_chat_mid_turn_stop_aborts_immediately_and_rejects_fabricated_approval() {
    let (backend, emitted, _started, _prompt) =
        ScriptedStreamBackend::new(Duration::ZERO, Duration::from_millis(25), 200);
    let backend_dyn: Arc<dyn InferenceBackend> = backend;
    let server = Arc::new(
        Server::bind("127.0.0.1:0", backend_dyn, ServeConfig::default()).expect("bind ws server"),
    );
    let addr = server.local_addr().expect("addr");
    let srv_runner = Arc::clone(&server);
    let srv_task = tokio::spawn(async move {
        if let Err(err) = srv_runner.run().await {
            tracing::debug!(error = %err, "ws server stopped");
        }
    });

    let ws_url = format!("ws://{addr}/ws/v1/chat");
    let (ws_stream, _) = tokio_tungstenite::connect_async(&ws_url)
        .await
        .expect("connect ws");
    let (mut write, mut read) = ws_stream.split();

    write
        .send(WsMessage::Text(
            json!({
                "type": "send",
                "input": { "text": "Generate 200 slow tokens", "attachments": [] }
            })
            .to_string()
            .into(),
        ))
        .await
        .expect("send turn");

    let mut deltas = 0usize;
    while let Some(Ok(msg)) = read.next().await {
        let ev: ChatEvent = serde_json::from_str(&msg.to_string()).expect("parse ChatEvent");
        if matches!(ev, ChatEvent::Delta { .. }) {
            deltas += 1;
            if deltas >= 2 {
                break;
            }
        }
    }

    let stop_sent_at = Instant::now();
    write
        .send(WsMessage::Text(
            json!({ "type": "stop" }).to_string().into(),
        ))
        .await
        .expect("send stop frame");

    let mut saw_cancelled_done = false;
    while let Some(Ok(msg)) = tokio::time::timeout(Duration::from_millis(1200), read.next())
        .await
        .expect("mid-turn Stop must cancel promptly without waiting 5s for all 200 tokens")
    {
        let ev: ChatEvent = serde_json::from_str(&msg.to_string()).expect("parse ChatEvent");
        if let ChatEvent::Done { reason, .. } = ev {
            assert_eq!(
                reason,
                WsFinishReason::Cancelled,
                "Mid-turn Stop must terminate active turn with FinishReason::Cancelled"
            );
            saw_cancelled_done = true;
            break;
        }
    }
    assert!(saw_cancelled_done);
    assert!(stop_sent_at.elapsed() < Duration::from_millis(800));
    assert!(
        emitted.load(Ordering::SeqCst) < 40,
        "Backend must stop decoding promptly after WS Stop"
    );

    write
        .send(WsMessage::Text(
            json!({
                "type": "approval",
                "id": "nonexistent_tool_999",
                "decision": "allow_once"
            })
            .to_string()
            .into(),
        ))
        .await
        .expect("send bogus approval");

    let next_frame = tokio::time::timeout(Duration::from_secs(1), read.next())
        .await
        .expect("approval reply timeout")
        .expect("ws open")
        .expect("ws msg");
    let approval_ev: ChatEvent =
        serde_json::from_str(&next_frame.to_string()).expect("parse approval reply");
    match approval_ev {
        ChatEvent::Error(_) => {}
        ChatEvent::ToolResult { ok, preview, .. } => {
            assert!(
                !ok && preview != "Approved",
                "Must never fabricate fake ok:true 'Approved' tool execution, got preview='{preview}'"
            );
        }
        other => panic!("Unexpected event for unknown approval id: {other:?}"),
    }

    server.shutdown();
    if let Err(err) = srv_task.await {
        tracing::debug!(error = %err, "ws server join");
    }
}

#[tokio::test]
async fn test_remote_client_timeouts_529_stream_truncated_and_parallel_tool_calls() {
    let policy = RetryPolicy::default();
    assert_eq!(policy.stream_chunk_idle_timeout_ms, 40_000);

    let truncated_bytes: Vec<Result<&'static [u8], reqwest::Error>> = vec![Ok(
        b"id: chatcmpl-1:1\ndata: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n",
    )];
    let mut truncated_stream = create_remote_event_stream(futures::stream::iter(truncated_bytes));
    let first_ev = truncated_stream
        .next()
        .await
        .expect("first event")
        .expect("content ok");
    assert_eq!(first_ev, RemoteTokenEvent::Content("Hello".to_owned()));
    let second_ev = truncated_stream
        .next()
        .await
        .expect("must emit Err on premature EOF instead of silent None");
    assert!(
        second_ev.is_err(),
        "Expected error on premature EOF without [DONE], got {second_ev:?}"
    );

    let interleaved = vec![
        Ok(RemoteTokenEvent::ToolCall(
            ChatCompletionChunkDeltaToolCall {
                index: 0,
                id: Some("call_a".to_owned()),
                tool_type: Some("function".to_owned()),
                function: Some(FunctionCallDeltaPayload {
                    name: Some("read_file".to_owned()),
                    arguments: Some("{\"path\":".to_owned()),
                }),
            },
        )),
        Ok(RemoteTokenEvent::ToolCall(
            ChatCompletionChunkDeltaToolCall {
                index: 1,
                id: Some("call_b".to_owned()),
                tool_type: Some("function".to_owned()),
                function: Some(FunctionCallDeltaPayload {
                    name: Some("list_dir".to_owned()),
                    arguments: Some("{\"dir\":".to_owned()),
                }),
            },
        )),
        Ok(RemoteTokenEvent::ToolCall(
            ChatCompletionChunkDeltaToolCall {
                index: 0,
                id: None,
                tool_type: None,
                function: Some(FunctionCallDeltaPayload {
                    name: None,
                    arguments: Some("\"src/lib.rs\"}".to_owned()),
                }),
            },
        )),
        Ok(RemoteTokenEvent::ToolCall(
            ChatCompletionChunkDeltaToolCall {
                index: 1,
                id: None,
                tool_type: None,
                function: Some(FunctionCallDeltaPayload {
                    name: None,
                    arguments: Some("\"crates\"}".to_owned()),
                }),
            },
        )),
        Ok(RemoteTokenEvent::Done {
            finish_reason: Some("tool_calls".to_owned()),
        }),
    ];
    let mut agent_handle =
        RemoteAgentHandle::from_stream(futures::stream::iter(interleaved).boxed());
    let mut assembled_xml = String::new();
    while let Some(ev) = agent_handle.next_event().await {
        match ev {
            flm_agent::TokenEvent::Content(c) => assembled_xml.push_str(&c),
            flm_agent::TokenEvent::Finish => break,
            other => panic!("unexpected event: {other:?}"),
        }
    }
    let (_plain, parsed_calls) = flm_serve::client::parse_remote_tool_calls(&assembled_xml);
    assert_eq!(
        parsed_calls.len(),
        2,
        "Both interleaved parallel tool calls must parse cleanly from assembled='{assembled_xml}'"
    );
    assert_eq!(parsed_calls[0].id.as_str(), "call_a");
    assert_eq!(parsed_calls[0].name, "read_file");
    assert_eq!(parsed_calls[0].arguments["path"], "src/lib.rs");
    assert_eq!(parsed_calls[1].id.as_str(), "call_b");
    assert_eq!(parsed_calls[1].name, "list_dir");
    assert_eq!(parsed_calls[1].arguments["dir"], "crates");

    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_c = Arc::clone(&attempts);
    let mock_upstream = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let ctr = Arc::clone(&attempts_c);
            async move {
                use axum::response::IntoResponse as _;
                let n = ctr.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    return axum::response::Response::builder()
                        .status(StatusCode::from_u16(529).expect("529"))
                        .header("retry-after-ms", "20")
                        .body(Body::from("overloaded"))
                        .expect("529 resp");
                }
                axum::Json(json!({
                    "id": "chatcmpl-529-ok",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "m",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "Recovered from 529!" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5 }
                }))
                .into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind 529");
    let addr = listener.local_addr().expect("addr 529");
    let t = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, mock_upstream).await {
            tracing::debug!(error = %err, "529 server stopped");
        }
    });

    let remote_cfg = RemoteConfig::builder(format!("http://{addr}"))
        .model_name("m")
        .build()
        .expect("build remote cfg");
    let client = RemoteBackend::new(remote_cfg).expect("new RemoteBackend");
    let resp = client
        .chat_completions(&ChatCompletionRequest {
            model: Some("m".to_owned()),
            messages: vec![IncomingChatMessage::user("hi")],
            ..ChatCompletionRequest::default()
        })
        .await
        .expect("HTTP 529 must be retried and succeed");
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(
        resp.choices[0].message.content.as_deref(),
        Some("Recovered from 529!")
    );
    t.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_prefill_turn_slot_guard_held_across_real_prefill_execution() {
    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");

    let device =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Cpu)
            .expect("select CPU compute device");
    let engine =
        Arc::new(flm_engine::Engine::load(device, &model_dir).expect("load flm-tiny CPU Engine"));
    let rt_opts = flm_runtime::RuntimeOptions {
        max_sessions: None,
        max_active_prefill_slots: 1,
        max_queue_depth: 32,
        ..flm_runtime::RuntimeOptions::default()
    };
    let runtime = Arc::new(flm_runtime::Runtime::new(engine, rt_opts).expect("start Runtime"));
    let runtime_backend = Arc::new(
        RuntimeBackend::new_with_model(runtime, "tiny-prefill-guard")
            .with_chat_template_style(ChatTemplateStyle::ChatMl),
    );
    let backend_dyn: Arc<dyn InferenceBackend> = runtime_backend.clone();
    let state = Arc::new(AppState::new(backend_dyn, ServeConfig::default()));
    let app = build_router(state);

    // Notice prefill_gate_delay is ZERO! Fire 6 concurrent multi-token prefill requests
    // with max_active_prefill_slots = 1: if PrefillTurnSlotGuard stays held across actual prefill
    // execution instead of dropping inside enter_prefill_slot_impl, peak_queued_requests MUST be >= 1!
    let mut handles = Vec::new();
    for idx in 0..6usize {
        let app_c = app.clone();
        let long_prompt = "prefill token sequence ".repeat(8);
        handles.push(tokio::spawn(async move {
            let req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-flm-session", format!("prefill-sess-{idx}"))
                .body(Body::from(
                    json!({
                        "model": "tiny-prefill-guard",
                        "stream": false,
                        "max_tokens": 2,
                        "messages": [{ "role": "user", "content": long_prompt }]
                    })
                    .to_string(),
                ))
                .expect("build prefill req");
            app_c.oneshot(req).await.expect("prefill resp")
        }));
    }
    for h in handles {
        let r = h.await.expect("join");
        assert_eq!(r.status(), StatusCode::OK);
    }
    let admission_snapshot = runtime_backend.prefill_admission_stats();
    assert!(
        admission_snapshot.peak_queued_requests >= 1,
        "With max_active_prefill_slots=1 and 6 concurrent real prefills (prefill_gate_delay=0), PrefillTurnSlotGuard must hold the slot across prefill so peak_queued_requests >= 1, got {admission_snapshot:?}"
    );
}

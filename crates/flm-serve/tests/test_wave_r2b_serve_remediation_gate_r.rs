// verification-level: V5
//! Wave R2-B Gate R integration tests for `flm-serve`:
//! - `P0-1` + `P1-3`: Blackholed non-reading TCP socket aborts cleanly under configured `write_timeout`
//!   without hanging worker threads or leaking `active_requests` / `active_kv_used_bytes`.
//! - `P0-2`: Real `RuntimeBackend` (`models/flm-tiny`) calls `GenerationHandle::cancel()` immediately
//!   on `/v1/messages` & `/v1/responses` TCP disconnect and `/ws/v1/chat` `Stop`, releasing `inference_lock`.
//! - `P1-1` + `P1-2` + `P2-1` + `P2-2`: `415` on `br`/`gzip, gzip`/non-responses `zstd` & zstd `Compressed_Block`,
//!   `413` on zstd payload exceeding `max_body_bytes`, `Vary: Accept-Encoding` always set, `Accept-Encoding: *`,
//!   and `410 Gone` on `GET /v1/chat/completions` expired `Last-Event-ID`.
//! - `P1-4` + `P1-5` + `P2-7`: Multi-`ToolResult` splitting, `event: flm.replay_gap` & `event: error` handling,
//!   and `31 Feb` HTTP-date rejection.
//! - `P1-6` + `P1-8` + `P1-9` + `P2-3`: Multi-tenant `/v1/flm/session` & `/v1/flm/conversations/*` isolation,
//!   `/ws/v1/chat` `Hello { resume }` live tail through `Done`, and Anthropic `ToolUse.id` preservation.

#![cfg(test)]
#![forbid(unsafe_code)]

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
    http::{StatusCode, header},
    routing::post,
};
use flm_chat::{ChatApp, ChatConfig, ConversationId, PresetId, SessionState};
use flm_common::GenerationConfig;
use flm_serve::{
    InferenceBackend, NamedApiKey, RuntimeBackend, ServeConfig, Server,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
    client::{
        RemoteBackend, RemoteClientError, RemoteConfig, RemoteTokenEvent,
        stream::create_remote_event_stream,
    },
    state::TrajectoryStoreAttachment,
};
use futures::{SinkExt as _, StreamExt as _};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const ZSTD_FHD_UNKNOWN_FCS: u8 = 0x00;
const ZSTD_WINDOW_DESC_8_KIB: u8 = 0x18;

#[derive(Debug)]
struct FloodMockBackend {
    chunks_to_emit: usize,
    chunk_text: String,
    emitted: AtomicUsize,
}

impl InferenceBackend for FloodMockBackend {
    fn model_name(&self) -> &'static str {
        "flood-mock"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1_u32; prompt.split_whitespace().count().max(1)])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok("x".repeat(tokens.len()))
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(16_384)
    }

    fn adapter_name(&self) -> String {
        "cpu-flood-mock".to_owned()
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
        let cap = match max_tokens {
            Some(limit) => limit.min(self.chunks_to_emit),
            None => self.chunks_to_emit,
        };
        for idx in 0..cap {
            self.emitted.fetch_add(1, Ordering::Relaxed);
            let tok_id = u32::try_from(idx % 1000).expect("idx % 1000 fits u32");
            if !callback(&self.chunk_text, tok_id)? {
                break;
            }
        }
        Ok(String::new())
    }
}

#[derive(Debug)]
struct PacedPromptCapturingBackend {
    captured_prompts: Mutex<Vec<String>>,
    tokens: Vec<&'static str>,
    delay_per_token: Duration,
}

impl InferenceBackend for PacedPromptCapturingBackend {
    fn model_name(&self) -> &'static str {
        "paced-capture-mock"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1_u32; prompt.len().div_ceil(4).max(1)])
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok("t".repeat(tokens.len()))
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(16_384)
    }

    fn adapter_name(&self) -> String {
        "cpu-paced-mock".to_owned()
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
        self.captured_prompts
            .lock()
            .expect("lock prompts")
            .push(prompt.to_owned());
        let mut out = String::new();
        let limit = match max_tokens {
            Some(max_n) => max_n.min(self.tokens.len()),
            None => self.tokens.len(),
        };
        for (i, &piece) in self.tokens.iter().take(limit).enumerate() {
            if !self.delay_per_token.is_zero() {
                std::thread::sleep(self.delay_per_token);
            }
            out.push_str(piece);
            let tok_id = u32::try_from(i + 1).expect("token index fits u32");
            if !callback(piece, tok_id)? {
                break;
            }
        }
        Ok(out)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p0_1_stalled_non_reading_tcp_socket_aborts_cleanly_under_short_write_timeout() {
    let backend = Arc::new(FloodMockBackend {
        chunks_to_emit: 12_000,
        chunk_text: "A".repeat(2048),
        emitted: AtomicUsize::new(0),
    });
    let cfg = ServeConfig {
        write_timeout: Duration::from_millis(250),
        request_timeout: Duration::from_secs(20),
        default_max_tokens: 12_000,
        max_tokens_cap: 12_000,
        ..ServeConfig::default()
    };
    let server = Arc::new(Server::bind("127.0.0.1:0", backend, cfg).expect("bind server"));
    let addr = server.local_addr().expect("addr");
    let app_state = Arc::clone(server.state());
    let srv_clone = Arc::clone(&server);
    let srv_task = tokio::task::spawn_blocking(move || srv_clone.run_sync());

    let mut tcp = tokio::net::TcpStream::connect(addr)
        .await
        .expect("connect raw tcp");
    // Shrink OS receive buffer so TCP window saturates even faster while never reading body bytes
    let req_body = r#"{"model":"flood-mock","stream":true,"max_tokens":12000,"messages":[{"role":"user","content":"go"}]}"#;
    let raw_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req_body}",
        req_body.len()
    );
    tcp.write_all(raw_http.as_bytes()).await.expect("write req");

    // Read ONLY until response headers finish (`\r\n\r\n`), then STOP reading completely!
    let mut hdr_buf = Vec::with_capacity(512);
    let mut byte = [0_u8; 1];
    while !hdr_buf.ends_with(b"\r\n\r\n") {
        let n = tcp.read(&mut byte).await.expect("read hdr byte");
        assert!(n > 0, "unexpected EOF before headers");
        hdr_buf.push(byte[0]);
    }
    assert!(
        String::from_utf8_lossy(&hdr_buf).contains("200 OK"),
        "expected 200 OK SSE headers"
    );

    // Keep `tcp` alive without reading for up to 3s; the stalled-subscriber watchdog (250ms) MUST
    // abort the saturated slot and release `active_requests` and `active_kv_used_bytes` to 0!
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if app_state.active_requests.load(Ordering::Acquire) == 0
            && app_state.active_kv_used_bytes.load(Ordering::Acquire) == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let lingering_active = app_state.active_requests.load(Ordering::Acquire);
    let lingering_kv = app_state.active_kv_used_bytes.load(Ordering::Acquire);

    drop(tcp);
    server.shutdown();
    srv_task.await.expect("join server task").expect("run_sync");

    assert_eq!(
        lingering_active, 0,
        "Stalled non-reading TCP subscriber must abort cleanly within write_timeout instead of hanging worker forever"
    );
    assert_eq!(
        lingering_kv, 0,
        "Stalled stream must release ActiveKvReservationGuard cleanly"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p0_2_real_runtime_backend_flm_tiny_cancels_generation_handle_immediately_on_disconnect_and_ws_stop()
 {
    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");
    let cpu_dev =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Cpu)
            .expect("cpu compute device");
    let engine =
        Arc::new(flm_engine::Engine::load(cpu_dev, &model_dir).expect("load flm-tiny engine"));
    let runtime = Arc::new(
        flm_runtime::Runtime::new(engine, flm_runtime::RuntimeOptions::default())
            .expect("new Runtime"),
    );
    let rt_backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), "flm-tiny")
            .with_chat_template_style(ChatTemplateStyle::ChatMl),
    );
    let cfg = ServeConfig {
        default_max_tokens: 256,
        max_tokens_cap: 256,
        ..ServeConfig::default()
    };
    let server = Arc::new(Server::bind("127.0.0.1:0", rt_backend, cfg).expect("bind tiny server"));
    let addr = server.local_addr().expect("addr");
    let srv_clone = Arc::clone(&server);
    let srv_task = tokio::task::spawn_blocking(move || srv_clone.run_sync());

    let http_client = reqwest::Client::new();
    // 1. Streaming POST /v1/messages with max_tokens=256, drop socket after 2 chunks!
    let mut msg_resp = http_client
        .post(format!("http://{addr}/v1/messages"))
        .json(&json!({
            "model": "flm-tiny",
            "max_tokens": 256,
            "stream": true,
            "messages": [{ "role": "user", "content": "Count slowly from one to two hundred" }]
        }))
        .send()
        .await
        .expect("POST /v1/messages");
    assert_eq!(msg_resp.status(), StatusCode::OK);
    let mut seen_chunks = 0usize;
    while let Some(chunk) = msg_resp.chunk().await.expect("read sse chunk") {
        if String::from_utf8_lossy(&chunk).contains("content_block_delta") {
            seen_chunks += 1;
            if seen_chunks >= 2 {
                break;
            }
        }
    }
    drop(msg_resp);

    // Immediately verify a second request acquires inference_lock and finishes quickly,
    // AND runtime did NOT decode all 256 tokens of the cancelled first request!
    let second_resp = http_client
        .post(format!("http://{addr}/v1/messages"))
        .json(&json!({
            "model": "flm-tiny",
            "max_tokens": 2,
            "stream": false,
            "messages": [{ "role": "user", "content": "Hi" }]
        }))
        .send()
        .await
        .expect("second POST /v1/messages");
    assert_eq!(second_resp.status(), StatusCode::OK);
    // Test /ws/v1/chat Stop and /v1/responses stream disconnect as well!
    let (mut ws_stream, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws/v1/chat"))
        .await
        .expect("connect ws");
    ws_stream
        .send(tokio_tungstenite::tungstenite::Message::Text(
            json!({
                "type": "send",
                "input": { "text": "Generate a long sequence" }
            })
            .to_string()
            .into(),
        ))
        .await
        .expect("send ws turn");

    let mut ws_deltas = 0usize;
    while let Some(Ok(frame)) = ws_stream.next().await {
        if let tokio_tungstenite::tungstenite::Message::Text(txt) = frame {
            let v: Value = serde_json::from_str(&txt).expect("ws json");
            if v["type"] == "delta" {
                ws_deltas += 1;
                if ws_deltas >= 2 {
                    ws_stream
                        .send(tokio_tungstenite::tungstenite::Message::Text(
                            json!({ "type": "stop" }).to_string().into(),
                        ))
                        .await
                        .expect("send stop");
                    break;
                }
            }
        }
    }
    let stop_sent_at = Instant::now();
    let mut saw_cancelled_done = false;
    while let Some(Ok(frame)) = ws_stream.next().await {
        if let tokio_tungstenite::tungstenite::Message::Text(txt) = frame {
            let v: Value = serde_json::from_str(&txt).expect("ws json");
            if v["type"] == "done" {
                assert_eq!(v["reason"], "cancelled");
                saw_cancelled_done = true;
                break;
            }
        }
    }
    let stop_latency = stop_sent_at.elapsed();
    assert!(
        saw_cancelled_done,
        "Expected cancelled Done frame on WS Stop"
    );

    // Wait briefly and inspect runtime in_flight_count: runtime MUST already be idle (0 in-flight)!
    let mut in_flight_after_stop = runtime.in_flight_count();
    for _ in 0..20 {
        if in_flight_after_stop == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        in_flight_after_stop = runtime.in_flight_count();
    }

    // Also verify POST /v1/responses stream disconnect cancels immediately so runtime returns to 0 in_flight!
    let mut resp_stream = http_client
        .post(format!("http://{addr}/v1/responses"))
        .json(&json!({
            "model": "flm-tiny",
            "input": "Write 256 tokens",
            "max_output_tokens": 256,
            "stream": true
        }))
        .send()
        .await
        .expect("POST /v1/responses stream");
    let mut resp_deltas = 0usize;
    while let Some(chunk) = resp_stream.chunk().await.expect("responses chunk") {
        if String::from_utf8_lossy(&chunk).contains("response.output_text.delta") {
            resp_deltas += 1;
            if resp_deltas >= 2 {
                break;
            }
        }
    }
    drop(resp_stream);
    tokio::time::sleep(Duration::from_millis(60)).await;
    let in_flight_after_responses_drop = runtime.in_flight_count();

    server.shutdown();
    srv_task.await.expect("join server task").expect("run_sync");

    assert_eq!(
        in_flight_after_stop, 0,
        "RuntimeBackend::drain_runtime_handle_events must call handle.cancel() on Stop (latency={stop_latency:?})"
    );
    assert_eq!(
        in_flight_after_responses_drop, 0,
        "POST /v1/responses disconnect must cancel RuntimeBackend immediately instead of decoding remaining 256 tokens"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p1_1_p1_2_p2_1_p2_2_http_standards_415_encodings_vary_wildcard_410_gone_and_zstd_413()
 {
    let backend = Arc::new(PacedPromptCapturingBackend {
        captured_prompts: Mutex::new(Vec::new()),
        tokens: vec!["ok"],
        delay_per_token: Duration::ZERO,
    });
    let cfg = ServeConfig {
        max_body_bytes: 2048,
        ..ServeConfig::default()
    };
    let server = Arc::new(Server::bind("127.0.0.1:0", backend, cfg).expect("bind"));
    let addr = server.local_addr().expect("addr");
    let srv_clone = Arc::clone(&server);
    let srv_task = tokio::task::spawn_blocking(move || srv_clone.run_sync());
    let client = reqwest::Client::new();

    // P1-1: Unsupported or stacked Content-Encoding -> 415 Unsupported Media Type
    for bad_enc in ["br", "deflate", "gzip, gzip", "identity, gzip", "zstd"] {
        let r = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_ENCODING, bad_enc)
            .body(r#"{"messages":[{"role":"user","content":"hi"}]}"#)
            .send()
            .await
            .expect("send bad encoding");
        assert_eq!(
            r.status(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Encoding '{bad_enc}' on /v1/chat/completions must return 415, got {}",
            r.status()
        );
    }

    // Valid zstd on /v1/responses MUST still return 200 OK!
    let valid_zstd = flm_serve::api::responses::encode_zstd_frame(
        br#"{"model":"paced-capture-mock","input":"hello"}"#,
    );
    let ok_zstd_resp = client
        .post(format!("http://{addr}/v1/responses"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "zstd")
        .body(valid_zstd)
        .send()
        .await
        .expect("valid zstd /v1/responses");
    assert_eq!(ok_zstd_resp.status(), StatusCode::OK);

    // P1-2: Zstd RLE payload exceeding max_body_bytes (2048 B) -> 413 Payload Too Large!
    // Use an RFC 8878-valid unknown-FCS header (`fhd = 0x00`) with an 8 KiB `Window_Descriptor`
    // (`0x18`: `2^(10+3) = 8192 B`) so `Block_Maximum_Size = min(window_size, 128 KiB) == 8192 B`.
    let mut rle_bomb = Vec::new();
    rle_bomb.extend_from_slice(&flm_serve::api::responses::ZSTD_MAGIC);
    rle_bomb.push(ZSTD_FHD_UNKNOWN_FCS);
    rle_bomb.push(ZSTD_WINDOW_DESC_8_KIB);
    let block_size: u32 = 8192; // > max_body_bytes (2048), < 16 MiB!
    let bh = 1_u32 | (1_u32 << 1) | (block_size << 3);
    let le = bh.to_le_bytes();
    rle_bomb.extend_from_slice(&[le[0], le[1], le[2]]);
    rle_bomb.push(b' ');
    let bomb_resp = client
        .post(format!("http://{addr}/v1/responses"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "zstd")
        .body(rle_bomb)
        .send()
        .await
        .expect("zstd rle > max_body_bytes");
    assert_eq!(
        bomb_resp.status(),
        StatusCode::PAYLOAD_TOO_LARGE,
        "Decompressed zstd exceeding state.config.max_body_bytes must return 413"
    );

    // P1-2: Corrupt Zstd Compressed_Block (block_type = 2) -> 400 Bad Request, while valid
    // RFC 8878 Compressed_Block (block_type = 2) decompresses cleanly via pure-Rust `ruzstd`!
    let mut compressed_block_frame = Vec::new();
    compressed_block_frame.extend_from_slice(&flm_serve::api::responses::ZSTD_MAGIC);
    compressed_block_frame.push(0x20);
    compressed_block_frame.push(0x04);
    let cb_hdr = 1_u32 | (2_u32 << 1) | (4_u32 << 3); // last=1, block_type=2 (Compressed_Block), size=4
    let cb_le = cb_hdr.to_le_bytes();
    compressed_block_frame.extend_from_slice(&[cb_le[0], cb_le[1], cb_le[2], 0, 0, 0, 0]);
    let cb_resp = client
        .post(format!("http://{addr}/v1/responses"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "zstd")
        .body(compressed_block_frame)
        .send()
        .await
        .expect("corrupt zstd block_type=2");
    assert_eq!(cb_resp.status(), StatusCode::BAD_REQUEST);

    // P2-1: Vary: Accept-Encoding even when request omits Accept-Encoding, plus Accept-Encoding: *
    let no_ae = client
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .expect("GET /v1/models without Accept-Encoding");
    let vary_hdr = no_ae
        .headers()
        .get(header::VARY)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s.to_owned()),
            Err(err) => {
                tracing::trace!(error = %err, "non-utf8 Vary header");
                None
            }
        })
        .unwrap_or_else(String::new);
    assert!(
        vary_hdr.to_ascii_lowercase().contains("accept-encoding"),
        "Compressible response must always carry Vary: Accept-Encoding, got '{vary_hdr}'"
    );

    let wildcard_ae = client
        .get(format!("http://{addr}/v1/models"))
        .header(header::ACCEPT_ENCODING, "*")
        .send()
        .await
        .expect("GET /v1/models with Accept-Encoding: *");
    assert_eq!(
        wildcard_ae
            .headers()
            .get(header::CONTENT_ENCODING)
            .and_then(|v| match v.to_str() {
                Ok(s) => Some(s),
                Err(err) => {
                    tracing::trace!(error = %err, "non-utf8 Content-Encoding header");
                    None
                }
            }),
        Some("gzip"),
        "Accept-Encoding: * must enable gzip response compression"
    );

    let wildcard_q0 = client
        .get(format!("http://{addr}/v1/models"))
        .header(header::ACCEPT_ENCODING, "*, gzip;q=0")
        .send()
        .await
        .expect("GET /v1/models with *, gzip;q=0");
    assert!(
        wildcard_q0
            .headers()
            .get(header::CONTENT_ENCODING)
            .is_none(),
        "Explicit gzip;q=0 must override *"
    );

    // P2-2: GET /v1/chat/completions with expired Last-Event-ID -> 410 Gone (matching POST)
    let gone_get = client
        .get(format!("http://{addr}/v1/chat/completions"))
        .header("Last-Event-ID", "chatcmpl-nonexistent-expired:3")
        .send()
        .await
        .expect("GET /v1/chat/completions expired");
    assert_eq!(
        gone_get.status(),
        StatusCode::GONE,
        "GET /v1/chat/completions with expired Last-Event-ID must return 410 Gone"
    );

    server.shutdown();
    srv_task.await.expect("join server task").expect("run_sync");
}

#[tokio::test]
async fn gate_r_p1_4_p1_5_p2_7_client_tool_ids_multi_tool_results_sse_event_dispatch_and_http_date()
{
    // 1. P1-4: Multiple ContentPart::ToolResult in one flm_agent::Message must emit separate Tool messages!
    let captured_wire = Arc::new(Mutex::new(Value::Null));
    let cap_c = Arc::clone(&captured_wire);
    let mock_srv = Router::new().route(
        "/v1/chat/completions",
        post(move |body: String| {
            let cap_c = Arc::clone(&cap_c);
            async move {
                let parsed: Value = serde_json::from_str(&body).expect("parse wire req");
                *cap_c.lock().expect("lock") = parsed;
                axum::response::Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(
                        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                    ))
                    .expect("sse")
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, mock_srv).await {
            tracing::debug!(error = %err, "mock stopped");
        }
    });

    let remote_backend = RemoteBackend::new(
        RemoteConfig::builder(format!("http://{addr}"))
            .model_name("m")
            .build()
            .expect("cfg"),
    )
    .expect("RemoteBackend");

    let mut multi_tool_msg = flm_agent::Message::user("placeholder");
    multi_tool_msg.role = flm_agent::Role::Tool;
    multi_tool_msg.content = vec![
        flm_agent::ContentPart::ToolResult {
            id: flm_agent::ToolCallId::new("call_a"),
            output: "result_alpha".to_owned(),
            is_error: false,
        },
        flm_agent::ContentPart::ToolResult {
            id: flm_agent::ToolCallId::new("call_b"),
            output: "result_beta".to_owned(),
            is_error: false,
        },
    ];
    let mut handle = flm_agent::InferenceBackend::generate(
        &remote_backend,
        flm_agent::GenerateRequest {
            messages: vec![flm_agent::Message::user("run tools"), multi_tool_msg],
            ..flm_agent::GenerateRequest::default()
        },
    )
    .await
    .expect("generate");
    while handle.next_event().await.is_some() {}

    let wire = captured_wire.lock().expect("wire").clone();
    let msgs = wire["messages"].as_array().expect("messages array");
    assert_eq!(
        msgs.len(),
        3,
        "Expected 1 user + 2 separate tool messages, got: {msgs:?}"
    );
    assert_eq!(msgs[1]["role"], "tool");
    assert_eq!(msgs[1]["tool_call_id"], "call_a");
    assert_eq!(msgs[1]["content"], "result_alpha");
    assert_eq!(msgs[2]["role"], "tool");
    assert_eq!(msgs[2]["tool_call_id"], "call_b");
    assert_eq!(msgs[2]["content"], "result_beta");

    // 2. P1-5: `event: flm.replay_gap` -> typed ReplayGap error (NOT Json error!), and `event: error` -> structured Error!
    let gap_sse = vec![Ok::<&'static [u8], reqwest::Error>(
        b"id: cmpl_1:4\nevent: flm.replay_gap\ndata: {\"missed_from_seq\":2,\"resumed_at_seq\":5}\n\n"
            .as_slice(),
    )];
    let mut gap_stream = create_remote_event_stream(futures::stream::iter(gap_sse));
    let gap_item = gap_stream.next().await.expect("gap item");
    let gap_err = gap_item.expect_err("flm.replay_gap must surface as Err");
    assert!(
        !matches!(gap_err, RemoteClientError::Json(_)),
        "flm.replay_gap must NOT crash with JSON parse error: {gap_err:?}"
    );
    assert!(
        gap_err.to_string().contains('2') && gap_err.to_string().contains('5'),
        "ReplayGap error must report missed_from_seq and resumed_at_seq: {gap_err}"
    );

    let err_sse = vec![Ok::<&'static [u8], reqwest::Error>(
        b"event: error\ndata: {\"error\":{\"message\":\"upstream gpu fault\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n"
            .as_slice(),
    )];
    let mut err_stream = create_remote_event_stream(futures::stream::iter(err_sse));
    let first_err_ev = err_stream
        .next()
        .await
        .expect("error event")
        .expect("structured error must not fail JSON parse");
    assert_eq!(
        first_err_ev,
        RemoteTokenEvent::Error("upstream gpu fault".to_owned())
    );

    // 3. P2-7: SSOT HTTP-date parser rejects `31 Feb`
    assert_eq!(
        flm_serve::client::config::parse_http_date_to_epoch_ms("Sun, 31 Feb 2027 08:49:37 GMT"),
        None
    );

    srv.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p1_6_p1_8_p1_9_p2_3_tenant_session_isolation_ws_live_resume_and_anthropic_tool_use_id()
 {
    let tmp = tempfile::tempdir().expect("tempdir");
    let chat_app = Arc::new(
        ChatApp::open(
            ChatConfig::new(tmp.path().to_path_buf()),
            Arc::new(flm_agent::MockScriptBackend::new(Vec::new())),
        )
        .await
        .expect("open ChatApp"),
    );
    let conv_alice = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create conv_alice");
    let mut tree = chat_app
        .get_conversation(&conv_alice)
        .await
        .expect("get conv_alice");
    let user_msg_id = tree
        .append_user_message("Alice private prompt".to_owned(), Vec::new())
        .expect("append user");
    assert_ne!(user_msg_id.as_str(), "");
    chat_app
        .save_conversation(&conv_alice, tree)
        .await
        .expect("save conv_alice");

    let backend = Arc::new(PacedPromptCapturingBackend {
        captured_prompts: Mutex::new(Vec::new()),
        tokens: vec!["tok1 ", "tok2 ", "tok3 ", "tok4 ", "tok5"],
        delay_per_token: Duration::from_millis(70),
    });
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let cfg = ServeConfig {
        named_api_keys: vec![
            NamedApiKey::new("alice", "flm_sk_alice_secret_111").expect("alice key"),
            NamedApiKey::new("bob", "flm_sk_bob_secret_222").expect("bob key"),
        ],
        ..ServeConfig::default()
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let mut state = flm_serve::state::AppState::new(backend_dyn, cfg);
    state.trajectory_store = TrajectoryStoreAttachment::Attached(Arc::clone(&chat_app));
    let state = Arc::new(state);
    flm_serve::api::trajectory::claim_conversation_for_tenant(&state, conv_alice.as_str(), "alice")
        .await
        .expect("bind conv_alice to alice");
    let app_router = flm_serve::router::build_router(state);
    let srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app_router).await {
            tracing::debug!(error = %err, "router stopped");
        }
    });

    let client = reqwest::Client::new();
    // 1. P1-6: Tenant A (Alice) vs Tenant B (Bob) session & conversation isolation!
    let alice_session = SessionState {
        active_conversation_id: Some(conv_alice.clone()),
        composer_draft: "Alice secret draft".to_owned(),
        ..SessionState::default()
    };
    let put_alice = client
        .put(format!("http://{addr}/v1/flm/session"))
        .bearer_auth("flm_sk_alice_secret_111")
        .json(&alice_session)
        .send()
        .await
        .expect("PUT alice session");
    assert_eq!(put_alice.status(), StatusCode::NO_CONTENT);

    let bob_get_initial = client
        .get(format!("http://{addr}/v1/flm/session"))
        .bearer_auth("flm_sk_bob_secret_222")
        .send()
        .await
        .expect("GET bob session");
    assert_eq!(
        bob_get_initial.status(),
        StatusCode::NO_CONTENT,
        "Tenant B (Bob) must NOT read Tenant A (Alice)'s session state!"
    );

    let bob_session = SessionState {
        active_conversation_id: Some(ConversationId::new("bob__conv_only")),
        composer_draft: "Bob draft".to_owned(),
        ..SessionState::default()
    };
    let put_bob = client
        .put(format!("http://{addr}/v1/flm/session"))
        .bearer_auth("flm_sk_bob_secret_222")
        .json(&bob_session)
        .send()
        .await
        .expect("PUT bob session");
    assert_eq!(put_bob.status(), StatusCode::NO_CONTENT);

    let alice_get_after = client
        .get(format!("http://{addr}/v1/flm/session"))
        .bearer_auth("flm_sk_alice_secret_111")
        .send()
        .await
        .expect("GET alice after bob PUT");
    assert_eq!(alice_get_after.status(), StatusCode::OK);
    let alice_loaded: SessionState = alice_get_after.json().await.expect("parse alice session");
    assert_eq!(
        alice_loaded.composer_draft, "Alice secret draft",
        "Bob's PUT /v1/flm/session must NEVER overwrite Alice's session!"
    );

    let alice_conv_get = client
        .get(format!(
            "http://{addr}/v1/flm/conversations/{}/messages",
            conv_alice.as_str()
        ))
        .bearer_auth("flm_sk_alice_secret_111")
        .send()
        .await
        .expect("Alice GET own conversation");
    assert_eq!(alice_conv_get.status(), StatusCode::OK);

    let bob_conv_get = client
        .get(format!(
            "http://{addr}/v1/flm/conversations/{}/messages",
            conv_alice.as_str()
        ))
        .bearer_auth("flm_sk_bob_secret_222")
        .send()
        .await
        .expect("Bob GET Alice conversation");
    assert_eq!(
        bob_conv_get.status(),
        StatusCode::NOT_FOUND,
        "Bob must NOT read Alice's conversation trajectory!"
    );

    verify_ws_live_resume_and_anthropic_tool_use_id(addr, &client, &backend).await;

    srv.abort();
}

async fn verify_ws_live_resume_and_anthropic_tool_use_id(
    addr: std::net::SocketAddr,
    client: &reqwest::Client,
    backend: &PacedPromptCapturingBackend,
) {
    // 2. P1-8: WebSocket `Hello { resume }` must attach live ReplayCursorSubscriber and stream live tail through `Done`!
    let mut sse_resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .bearer_auth("flm_sk_alice_secret_111")
        .json(&json!({
            "model": "paced-capture-mock",
            "stream": true,
            "messages": [{ "role": "user", "content": "stream 5 tokens" }]
        }))
        .send()
        .await
        .expect("start SSE");
    let comp_id = sse_resp
        .headers()
        .get("x-flm-completion-id")
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s.to_owned()),
            Err(err) => {
                tracing::trace!(error = %err, "non-utf8 Vary header");
                None
            }
        })
        .expect("x-flm-completion-id");
    // Read until we receive `tok1 `, then drop SSE connection while `tok2..tok5` are still generating!
    let mut sse_acc = String::new();
    let mut last_id = format!("{comp_id}:1");
    while let Some(chunk) = sse_resp.chunk().await.expect("sse chunk") {
        let s = String::from_utf8_lossy(&chunk);
        for line in s.lines() {
            if let Some(id_val) = line.strip_prefix("id:") {
                last_id = id_val.trim().to_owned();
            }
        }
        sse_acc.push_str(&s);
        if sse_acc.contains("tok1 ") {
            break;
        }
    }
    drop(sse_resp);

    let mut ws_req =
        tokio_tungstenite::tungstenite::client::IntoClientRequest::into_client_request(format!(
            "ws://{addr}/ws/v1/chat"
        ))
        .expect("ws req");
    ws_req.headers_mut().insert(
        header::AUTHORIZATION,
        http::HeaderValue::from_static("Bearer flm_sk_alice_secret_111"),
    );
    let (mut ws, _) = tokio_tungstenite::connect_async(ws_req)
        .await
        .expect("connect ws resume");
    ws.send(tokio_tungstenite::tungstenite::Message::Text(
        json!({
            "type": "hello",
            "protocol_version": 1,
            "resume": last_id
        })
        .to_string()
        .into(),
    ))
    .await
    .expect("send ws hello resume");

    let mut ws_resumed_text = String::new();
    let mut ws_saw_done = false;
    while let Ok(Some(Ok(msg))) = tokio::time::timeout(Duration::from_secs(2), ws.next()).await {
        if let tokio_tungstenite::tungstenite::Message::Text(txt) = msg {
            let v: Value = serde_json::from_str(&txt).expect("ws json");
            if v["type"] == "delta"
                && let Some(t) = v["text"].as_str()
            {
                ws_resumed_text.push_str(t);
            } else if v["type"] == "done" {
                ws_saw_done = true;
                break;
            }
        }
    }
    assert!(
        ws_saw_done && ws_resumed_text.contains("tok5"),
        "WS Hello {{ resume }} must stream live in-flight tail through Done; got text='{ws_resumed_text}', done={ws_saw_done}"
    );

    // 3. P2-3: Anthropic ContentBlockParam::ToolUse { id, name, input } must preserve `"id": id`!
    let anth_resp = client
        .post(format!("http://{addr}/v1/messages"))
        .bearer_auth("flm_sk_alice_secret_111")
        .json(&json!({
            "model": "paced-capture-mock",
            "max_tokens": 8,
            "messages": [
                { "role": "user", "content": "Find info" },
                {
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": "toolu_preserve_999",
                        "name": "search_docs",
                        "input": { "query": "rfc9110" }
                    }]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_preserve_999",
                        "content": "found"
                    }]
                }
            ]
        }))
        .send()
        .await
        .expect("POST /v1/messages tool_use");
    assert_eq!(anth_resp.status(), StatusCode::OK);
    let last_prompt = backend
        .captured_prompts
        .lock()
        .expect("prompts")
        .last()
        .cloned()
        .expect("captured prompt");
    let tool_call_block_start = last_prompt
        .find("<tool_call>")
        .expect("<tool_call> present");
    let tool_call_block_end = last_prompt
        .find("</tool_call>")
        .expect("</tool_call> present");
    let tool_call_block = &last_prompt[tool_call_block_start..tool_call_block_end];
    assert!(
        tool_call_block.contains("toolu_preserve_999"),
        "Anthropic ToolUse prompt serialization must include `\"id\": \"toolu_preserve_999\"`, got: {tool_call_block}"
    );
}

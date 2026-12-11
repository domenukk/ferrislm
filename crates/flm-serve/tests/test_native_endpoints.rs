// verification-level: V5
//! Integration tests for Flm native serving endpoints.
//!
//! Enforces `docs/design/serve.md` §16.2 and TODO L14.13:
//! - `GET /v1/flm/capabilities` returning `BackendCaps` + `DeviceInfoReport`
//! - `GET /v1/flm/stats` SSE `StatsFrame` stream
//! - `GET /healthz` and `GET /readyz` (200 OK and 503 on shutdown)
//! - `GET /metrics` Prometheus text format with named metric constants
//! - `GET /ws/v1/chat` WebSocket `ChatEvent` protocol
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::Arc,
    time::Duration,
};

use flm_chat::{ChatEvent, FinishReason, StatsFrame};
use flm_serve::{CapabilitiesResponse, HealthResponse, ReadyResponse, ServeConfig, Server};
use flm_testkit::MockBackend;
use futures::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message;

static TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
static ASYNC_TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct TestServerHarness {
    pub server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TestServerHarness {
    fn start(
        backend: MockBackend,
        config: ServeConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..config
        };
        let server = Server::bind("127.0.0.1:0", Arc::new(backend), config)?;

        let port = server.local_addr()?.port();
        let server_arc = Arc::new(server);
        let s_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            if let Err(e) = s_clone.run_sync() {
                tracing::debug!("Server thread exited: {e}");
            }
        });

        let mut connected = false;
        for _ in 0..50 {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                connected = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if !connected {
            return Err("Timed out waiting for server to accept connections".into());
        }

        Ok(Self {
            server: server_arc,
            port,
            handle: Some(handle),
        })
    }
}

impl Drop for TestServerHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("join server thread failed: {e:?}");
        }
    }
}

fn http_get(port: u16, path: &str) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;

    let req = format!(
        "GET {path} HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Connection: close\r\n\r\n"
    );

    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;

    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("No status code in response")?
        .parse::<u16>()?;

    let mut headers = String::new();
    let mut content_length = None;

    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("content-length:")
            && let Some(val) = line.split(':').nth(1)
        {
            content_length = val.trim().parse::<usize>().ok();
        }
        headers.push_str(&line);
    }

    let body_str = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        let mut s = String::new();
        reader.read_to_string(&mut s)?;
        s
    };

    Ok((status_code, headers, body_str))
}

#[test]
fn test_native_capabilities_endpoint() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let backend = MockBackend::new("flm-native-model");
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let (status, headers, body) = http_get(harness.port, "/v1/flm/capabilities")?;
    assert_ne!(headers, "");
    assert_eq!(status, 200);

    let caps: CapabilitiesResponse = serde_json::from_str(&body)?;
    assert_eq!(caps.model, "flm-native-model");
    assert!(!caps.supports_reasoning);
    assert!(caps.supports_tools);
    assert!(!caps.constrained_decoding);
    assert_eq!(caps.max_context_length, None);
    assert_eq!(caps.quantization, "4-bit affine");
    assert_eq!(caps.device.platform, flm_serve::api::dto::Platform::Cpu);
    assert_eq!(caps.device.execution_path, "cpu_reference");

    Ok(())
}

#[test]
fn test_native_capabilities_with_constrained_decoding() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let backend = MockBackend::new("flm-native-model").with_constrained_decoding(true);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let (status, headers, body) = http_get(harness.port, "/v1/flm/capabilities")?;
    assert_ne!(headers, "");
    assert_eq!(status, 200);

    let caps: CapabilitiesResponse = serde_json::from_str(&body)?;
    assert!(caps.constrained_decoding);

    Ok(())
}

#[test]
fn test_native_stats_sse_endpoint() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let backend = MockBackend::new("flm-native-model");
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let mut stream = TcpStream::connect(("127.0.0.1", harness.port))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;

    let req = format!(
        "GET /v1/flm/stats HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Connection: close\r\n\r\n",
        harness.port
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    assert!(status_line.contains("200 OK"));

    // Find the first SSE data event containing StatsFrame
    let mut found_frame = false;
    for _ in 0..20 {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.is_empty() {
            break;
        }
        if let Some(data_str) = line.strip_prefix("data:") {
            let trimmed = data_str.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<StatsFrame>(trimmed) {
                Ok(frame) => {
                    assert_eq!(frame.queue_depth, 0);
                    found_frame = true;
                    break;
                }
                Err(err) => {
                    tracing::trace!("Non-StatsFrame SSE line ignored in test: {err}");
                }
            }
        }
    }

    assert!(
        found_frame,
        "expected at least one valid StatsFrame in SSE stream"
    );

    Ok(())
}

#[test]
fn test_native_health_and_readyz_probes() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let backend = MockBackend::new("flm-native-model");
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    // 1. GET /health and GET /healthz
    let (health_status, health_hdrs, health_body) = http_get(harness.port, "/health")?;
    assert_ne!(health_hdrs, "");
    assert_eq!(health_status, 200);
    let health_doc: HealthResponse = serde_json::from_str(&health_body)?;
    assert_eq!(health_doc.status, flm_serve::api::dto::HealthStatus::Ok);
    assert_eq!(health_doc.model, "flm-native-model");

    let (healthz_code, hz_headers, healthz_raw) = http_get(harness.port, "/healthz")?;
    assert_ne!(hz_headers, "");
    assert_eq!(healthz_code, 200);
    let z_probe: HealthResponse = serde_json::from_str(&healthz_raw)?;
    assert_eq!(z_probe.status, flm_serve::api::dto::HealthStatus::Ok);

    // 2. GET /readyz when server is active
    let (active_ready_code, active_ready_hdrs, active_ready_raw) =
        http_get(harness.port, "/readyz")?;
    assert_ne!(active_ready_hdrs, "");
    assert_eq!(active_ready_code, 200);
    let active_ready_payload: ReadyResponse = serde_json::from_str(&active_ready_raw)?;
    assert_eq!(
        active_ready_payload.status,
        flm_serve::api::dto::ReadyStatus::Ready
    );
    assert_eq!(active_ready_payload.model, "flm-native-model");
    assert_eq!(active_ready_payload.slots_free, 1);

    // 3. GET /readyz after shutdown signal
    harness
        .server
        .shutdown_handle()
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let (shutdown_ready_code, shutdown_ready_hdrs, shutdown_ready_raw) =
        http_get(harness.port, "/readyz")?;
    assert_ne!(shutdown_ready_hdrs, "");
    assert_eq!(
        shutdown_ready_code, 503,
        "readyz must return 503 Service Unavailable when shutting down"
    );
    let shutdown_ready_payload: ReadyResponse = serde_json::from_str(&shutdown_ready_raw)?;
    assert_eq!(
        shutdown_ready_payload.status,
        flm_serve::api::dto::ReadyStatus::NotReady
    );
    assert_eq!(shutdown_ready_payload.slots_free, 0);

    Ok(())
}

#[test]
fn test_native_metrics_prometheus() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().map_err(|e| e.to_string())?;

    let backend = MockBackend::new("flm-native-model");
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let (status, headers, body) = http_get(harness.port, "/metrics")?;
    assert_eq!(status, 200);
    assert!(headers.to_ascii_lowercase().contains("text/plain"));

    assert!(body.contains("flm_up 1"));
    assert!(body.contains("flm_active_requests"));
    assert!(body.contains("flm_sessions_active"));
    assert!(body.contains("flm_queue_depth 0"));
    assert!(body.contains("flm_requests_total"));
    assert!(body.contains("flm_tokens_generated_total"));
    assert!(body.contains("flm_prompt_tokens_total"));

    Ok(())
}

async fn verify_ws_handshake_and_ping<W, R>(
    write: &mut W,
    read: &mut R,
) -> Result<(), Box<dyn std::error::Error>>
where
    W: SinkExt<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
    R: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let hello = serde_json::json!({
        "type": "hello",
        "protocol_version": 1,
        "client": "test_suite"
    });
    write.send(Message::Text(hello.to_string().into())).await?;

    let ping = serde_json::json!({ "type": "ping" });
    write.send(Message::Text(ping.to_string().into())).await?;

    let pong_msg = read.next().await.ok_or("expected pong message")??;
    let pong_val: serde_json::Value = serde_json::from_str(&pong_msg.to_string())?;
    assert_eq!(pong_val.get("type").and_then(|v| v.as_str()), Some("pong"));
    Ok(())
}

async fn verify_ws_send_turn<W, R>(
    write: &mut W,
    read: &mut R,
) -> Result<(), Box<dyn std::error::Error>>
where
    W: SinkExt<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
    R: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let send_msg = serde_json::json!({
        "type": "send",
        "input": { "text": "Hello", "attachments": [] }
    });
    write
        .send(Message::Text(send_msg.to_string().into()))
        .await?;

    let (mut got_turn_started, mut got_delta, mut got_done) = (false, false, false);
    while let Some(res) = read.next().await {
        let msg = res?;
        let event: ChatEvent = serde_json::from_str(&msg.to_string())?;
        match event {
            ChatEvent::TurnStarted { .. } => got_turn_started = true,
            ChatEvent::Delta { .. } => got_delta = true,
            ChatEvent::Done { reason, .. } => {
                assert_eq!(reason, FinishReason::Stop);
                got_done = true;
                break;
            }
            _ => {}
        }
    }
    assert!(got_turn_started, "expected turn_started event");
    assert!(got_delta, "expected delta event");
    assert!(got_done, "expected done event");
    Ok(())
}

async fn verify_ws_approval<W, R>(
    write: &mut W,
    read: &mut R,
) -> Result<(), Box<dyn std::error::Error>>
where
    W: SinkExt<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
    R: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let approval_msg = serde_json::json!({
        "type": "approval",
        "id": "apr_123",
        "decision": "allow_once"
    });
    write
        .send(Message::Text(approval_msg.to_string().into()))
        .await?;

    let mut got_typed_error = false;
    while let Some(res) = read.next().await {
        let msg = res?;
        let event: ChatEvent = serde_json::from_str(&msg.to_string())?;
        match &event {
            ChatEvent::Error(flm_chat::ChatError::InvalidArgument { reason }) => {
                assert!(
                    reason.contains("apr_123"),
                    "expected InvalidArgument naming unknown approval id 'apr_123', got: {reason}"
                );
                got_typed_error = true;
                break;
            }
            ChatEvent::ToolResult { .. } => {
                return Err("unattached WS approval must never fabricate a ToolResult".into());
            }
            _ => {}
        }
    }
    assert!(
        got_typed_error,
        "expected typed InvalidArgument error rather than fabricated 'Approved' tool execution"
    );
    Ok(())
}

#[tokio::test]
async fn test_native_ws_chat_protocol() -> Result<(), Box<dyn std::error::Error>> {
    let _async_lock = ASYNC_TEST_MUTEX.lock().await;

    let backend =
        MockBackend::with_responses("flm-native-model", vec!["Hello from Flm!".to_owned()]);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let ws_url = format!("ws://127.0.0.1:{}/ws/v1/chat", harness.port);
    let (ws_stream, ws_resp) = tokio_tungstenite::connect_async(&ws_url).await?;
    assert_eq!(ws_resp.status(), 101);
    let (mut write, mut read) = ws_stream.split();

    verify_ws_handshake_and_ping(&mut write, &mut read).await?;
    verify_ws_send_turn(&mut write, &mut read).await?;
    verify_ws_approval(&mut write, &mut read).await?;

    Ok(())
}

#[tokio::test]
async fn test_native_ws_chat_multi_turn_history() -> Result<(), Box<dyn std::error::Error>> {
    let _async_lock = ASYNC_TEST_MUTEX.lock().await;

    let responses = vec![
        "Response 1 to user greeting".to_owned(),
        "Response 2 acknowledging previous context".to_owned(),
    ];
    let backend = MockBackend::with_responses("flm-native-model", responses);
    let harness = TestServerHarness::start(backend, ServeConfig::default())?;

    let ws_url = format!("ws://127.0.0.1:{}/ws/v1/chat", harness.port);
    let (ws_stream, ws_resp) = tokio_tungstenite::connect_async(&ws_url).await?;
    assert_eq!(ws_resp.status(), 101);
    let (mut write, mut read) = ws_stream.split();

    verify_ws_handshake_and_ping(&mut write, &mut read).await?;

    // Turn 1
    let send_msg_1 = serde_json::json!({
        "type": "send",
        "conversation": "conv_multi_turn_1",
        "input": { "text": "Turn 1 question", "attachments": [] }
    });
    write
        .send(Message::Text(send_msg_1.to_string().into()))
        .await?;

    let mut turn1_done = false;
    while let Some(res) = read.next().await {
        let msg = res?;
        let event: ChatEvent = serde_json::from_str(&msg.to_string())?;
        if let ChatEvent::Done { reason, .. } = event {
            assert_eq!(reason, FinishReason::Stop);
            turn1_done = true;
            break;
        }
    }
    assert!(turn1_done, "Turn 1 must complete");

    // Turn 2 in same conversation
    let send_msg_2 = serde_json::json!({
        "type": "send",
        "conversation": "conv_multi_turn_1",
        "input": { "text": "Turn 2 followup", "attachments": [] }
    });
    write
        .send(Message::Text(send_msg_2.to_string().into()))
        .await?;

    let mut turn2_done = false;
    while let Some(res) = read.next().await {
        let msg = res?;
        let event: ChatEvent = serde_json::from_str(&msg.to_string())?;
        if let ChatEvent::Done { reason, .. } = event {
            assert_eq!(reason, FinishReason::Stop);
            turn2_done = true;
            break;
        }
    }
    assert!(turn2_done, "Turn 2 must complete");

    Ok(())
}

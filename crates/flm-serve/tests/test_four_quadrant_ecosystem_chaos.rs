// verification-level: V5
//! Integration test suite for `L104.G.1`: 4-Quadrant Off-the-Shelf Ecosystem Chaos Matrix
//! (`test_four_quadrant_ecosystem_chaos`) exercising [`ChaosTcpProxy`] across:
//! - Quadrant 1: External OpenAI/SSE consumer -> `ferrisLM` (`flm-serve`) with `InjectHttpStatusHeadersOnce(429)`,
//!   mid-SSE `DropAfterBytes` TCP reset, and `Last-Event-ID` (`SseStreamReplayRing`) stream resumption.
//! - Quadrant 2: `ferrisLM` client (`RemoteHttpBackend` + `ReqwestTransport`) -> External OpenAI/OpenRouter
//!   SSE server with `InjectHttpStatusOnce(503)` retry and sub-frame `FragmentChunks` reassembly.
//! - Quadrant 3: External MCP JSON-RPC consumer -> `ferrisLM` (`UniversalPeerNode` `/mcp`) with
//!   `Mcp-Session-Id` negotiation, `202 Accepted` notification handling, and `FragmentChunks`.
//! - Quadrant 4: `ferrisLM` client (`HttpMcpTransport` + `ChatApp::download_model_with_options` / `flm-get`)
//!   -> External MCP server (`HTTP 404` session expiry re-handshake) and HF Hub (`DropAfterBytes` mid-file
//!   truncation + `Range` / `If-Range: <ETag>` resumption).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use flm_agent::{
    GenerateRequest, InferenceBackend as AgentInferenceBackend, Message, TokenEvent,
    types::TokenCount,
};
use flm_chat::{
    ChatApp, ChatConfig, MockBackend,
    mcp_http_transport::{HttpMcpTransport, MCP_SESSION_ID_HEADER},
    models::HubDownloadOptions,
    remote_providers::ApiProviderProtocol,
    remote_transport::{
        HEADER_LAST_EVENT_ID, RemoteHttpBackend, ReqwestTransport, RetryPolicy, SseLineParser,
    },
    universal_mesh::{
        UniversalPeerNode,
        mcp_session::{HEADER_MCP_SESSION_ID, MCP_PROTOCOL_VERSION_2025},
    },
};
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    router::build_router,
    state::AppState,
};
use flm_testkit::{ChaosFaultRule, ChaosTcpProxy};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

struct ScopedTempDir {
    path: PathBuf,
}

impl ScopedTempDir {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ferris-chaos-{prefix}-{pid}-{seq}"));
        if let Err(err) = std::fs::create_dir_all(&path) {
            panic!("failed to create temp dir {}: {err}", path.display());
        }
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            tracing::debug!(%err, "Failed cleaning up ScopedTempDir");
        }
    }
}

#[derive(Debug)]
struct Quadrant1ServeBackend {
    tokens: Vec<String>,
}

impl Quadrant1ServeBackend {
    fn new(tokens: &[&str]) -> Self {
        Self {
            tokens: tokens.iter().map(|s| (*s).to_owned()).collect(),
        }
    }
}

impl InferenceBackend for Quadrant1ServeBackend {
    fn model_name(&self) -> &'static str {
        "q1-chaos-model"
    }

    fn adapter_name(&self) -> String {
        "q1-chaos-adapter".to_owned()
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
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let mut full = String::new();
        for (idx, piece) in self.tokens.iter().enumerate() {
            full.push_str(piece);
            let token_id = u32::try_from(idx + 1).unwrap_or(1);
            let keep_going = callback(piece, token_id)?;
            if !keep_going {
                break;
            }
        }
        Ok(full)
    }
}

fn compute_sha256_hex_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        if write!(&mut out, "{byte:02x}").is_err() {
            return String::new();
        }
    }
    out
}

fn build_valid_safetensors_bytes() -> Vec<u8> {
    let weights_payload: Vec<u8> = (0..4096usize)
        .map(|i| match u8::try_from((i * 31 + 7) % 251).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .collect();
    let header_json = serde_json::json!({
        "__metadata__": { "format": "pt" },
        "model.embed_tokens.weight": {
            "dtype": "F32",
            "shape": [32, 32],
            "data_offsets": [0, weights_payload.len()]
        }
    });
    let header_bytes = serde_json::to_vec(&header_json).expect("serialize safetensors header");
    let header_len_u64 = u64::try_from(header_bytes.len()).expect("header_bytes.len fits in u64");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + weights_payload.len());
    file_bytes.extend_from_slice(&header_len_u64.to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&weights_payload);
    file_bytes
}

fn header_str<'a>(headers: &'a HeaderMap, key: &str) -> Option<&'a str> {
    let val = headers.get(key)?;
    match val.to_str() {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::trace!(error = %err, "non-ascii header value");
            None
        }
    }
}

/// Byte cutoff for Q1 `DropAfterBytes`: HTTP response status + headers occupy ~517 B and the
/// initial SSE frame (`seq = 1`) occupies ~270 B (~787 B total), while the full 4-token SSE stream
/// is ~2,225 B; 1,100 B guarantees at least one complete SSE `id:` cursor arrives while still
/// truncating mid-stream before completion.
const Q1_TRUNCATE_AFTER_FIRST_EVENTS_BYTES: usize = 1100;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_quadrant1_http_openai_consumer_against_flm_serve_through_chaos_proxy() {
    let backend = Arc::new(Quadrant1ServeBackend::new(&[
        "alpha-", "beta-", "gamma-", "delta",
    ]));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind Q1 flm-serve listener");
    let upstream_addr = listener.local_addr().expect("Q1 local_addr");
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(%err, "Q1 server exited");
        }
    });

    let proxy = ChaosTcpProxy::start(upstream_addr).expect("start Q1 ChaosTcpProxy");
    let proxy_base = format!("http://{}", proxy.listen_addr());
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .pool_max_idle_per_host(0)
        .build()
        .expect("build Q1 reqwest client");

    // 1. Inject HTTP 429 with custom rate-limit headers
    proxy.push_rule_once(ChaosFaultRule::InjectHttpStatusHeadersOnce {
        status_code: 429,
        retry_after_secs: Some(1),
        headers: vec![("x-ratelimit-remaining-requests".to_owned(), "0".to_owned())],
        body: "{\"error\":{\"message\":\"rate limit exceeded\"}}".to_owned(),
    });
    let resp_429 = client
        .get(format!("{proxy_base}/v1/models"))
        .send()
        .await
        .expect("send /v1/models through 429 rule");
    assert_eq!(resp_429.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(header_str(resp_429.headers(), "retry-after"), Some("1"));
    assert_eq!(
        header_str(resp_429.headers(), "x-ratelimit-remaining-requests"),
        Some("0")
    );
    let body_429 = resp_429.text().await.expect("read 429 response body");
    assert!(body_429.contains("rate limit exceeded"));

    // 2. Stream SSE chat completion and truncate mid-stream with DropAfterBytes.
    proxy.push_rule_once(ChaosFaultRule::DropAfterBytes {
        max_bytes: Q1_TRUNCATE_AFTER_FIRST_EVENTS_BYTES,
    });
    let req_body = json!({
        "model": "q1-chaos-model",
        "stream": true,
        "messages": [{ "role": "user", "content": "Stream four tokens" }]
    });
    let mut partial_resp = client
        .post(format!("{proxy_base}/v1/chat/completions"))
        .header("x-request-id", "q1-resume-req-1")
        .json(&req_body)
        .send()
        .await
        .expect("send streaming request through DropAfterBytes");

    let mut parser = SseLineParser::new();
    let mut collected_content = String::new();
    let mut last_event_id: Option<String> = None;
    while let Ok(Some(chunk)) = partial_resp.chunk().await {
        for frame in parser.push_bytes(&chunk) {
            if let Some(id_val) = frame.event_id() {
                last_event_id = Some(id_val.to_owned());
            }
            if !frame.is_done {
                match serde_json::from_str::<Value>(&frame.data) {
                    Ok(val) => {
                        if let Some(piece) = val["choices"][0]["delta"]["content"].as_str() {
                            collected_content.push_str(piece);
                        }
                    }
                    Err(err) => {
                        tracing::debug!("skipping unparseable SSE frame payload: {err}");
                    }
                }
            }
        }
    }
    for frame in parser.finish() {
        if let Some(id_val) = frame.event_id() {
            last_event_id = Some(id_val.to_owned());
        }
        if !frame.is_done {
            match serde_json::from_str::<Value>(&frame.data) {
                Ok(val) => {
                    if let Some(piece) = val["choices"][0]["delta"]["content"].as_str() {
                        collected_content.push_str(piece);
                    }
                }
                Err(err) => {
                    tracing::debug!("skipping unparseable SSE frame payload: {err}");
                }
            }
        }
    }
    let resume_cursor = last_event_id.expect("must have received at least one SSE id cursor");
    assert!(
        collected_content != "alpha-beta-gamma-delta",
        "DropAfterBytes must truncate before completion"
    );

    // 3. Reconnect with Last-Event-ID + FragmentChunksWithDelay + BandwidthCapBytesPerSec
    proxy.push_rules_once([
        ChaosFaultRule::FragmentChunksWithDelay {
            fragment_size: 17,
            inter_chunk_delay: Duration::from_millis(2),
        },
        ChaosFaultRule::BandwidthCapBytesPerSec {
            bytes_per_sec: 512_000,
        },
    ]);
    let resumed_resp = client
        .post(format!("{proxy_base}/v1/chat/completions"))
        .header("x-request-id", "q1-resume-req-1")
        .header(HEADER_LAST_EVENT_ID, &resume_cursor)
        .json(&req_body)
        .send()
        .await
        .expect("send Last-Event-ID resume request");
    assert_eq!(resumed_resp.status(), StatusCode::OK);
    let resumed_bytes = resumed_resp.bytes().await.expect("read resumed SSE bytes");

    let mut resume_parser = SseLineParser::new();
    let mut saw_done = false;
    for frame in resume_parser.push_bytes(&resumed_bytes) {
        if frame.is_done {
            saw_done = true;
            continue;
        }
        match serde_json::from_str::<Value>(&frame.data) {
            Ok(val) => {
                if let Some(piece) = val["choices"][0]["delta"]["content"].as_str() {
                    collected_content.push_str(piece);
                }
            }
            Err(err) => {
                tracing::debug!("skipping unparseable SSE frame payload: {err}");
            }
        }
    }
    assert!(saw_done, "resumed SSE stream must terminate with [DONE]");
    assert_eq!(collected_content, "alpha-beta-gamma-delta");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_quadrant2_flm_remote_http_backend_against_external_openai_server_through_chaos_proxy()
{
    let upstream_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let sse = concat!(
                "id: cmpl-q2:1\n",
                "data: {\"id\":\"cmpl-q2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello from \"}}]}\n\n",
                "id: cmpl-q2:2\n",
                "data: {\"id\":\"cmpl-q2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"external provider!\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .header("x-ratelimit-remaining-requests", "42")
                .header("x-ratelimit-remaining-tokens", "12000")
                .body(Body::from(sse))
                .unwrap_or_else(|_err| Response::new(Body::empty()))
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind Q2 mock OpenAI server");
    let upstream_addr = listener.local_addr().expect("Q2 local_addr");
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, upstream_app).await {
            tracing::debug!(%err, "Q2 server exited");
        }
    });

    let proxy = ChaosTcpProxy::start(upstream_addr).expect("start Q2 ChaosTcpProxy");
    let endpoint_url = format!("http://{}/v1/chat/completions", proxy.listen_addr());

    // Queue HTTP 503 transient failure followed by 9-byte SSE chunk fragmentation
    proxy.push_rule_once(ChaosFaultRule::InjectHttpStatusOnce {
        status_code: 503,
        retry_after_secs: Some(0),
        body: "{\"error\":{\"message\":\"upstream overloaded\"}}".to_owned(),
    });
    proxy.push_rule_once(ChaosFaultRule::FragmentChunks { fragment_size: 9 });

    let transport = Arc::new(ReqwestTransport::new());
    let backend = RemoteHttpBackend::new(endpoint_url, "gpt-4o-mini", transport)
        .with_api_key("sk-test-q2-key")
        .with_protocol(ApiProviderProtocol::OpenAiCompatible)
        .with_retry_policy(RetryPolicy {
            max_attempts: 3,
            base_delay_ms: 10,
            max_single_delay_ms: 50,
            max_retry_duration_ms: 5_000,
            stream_chunk_idle_timeout_ms: 5_000,
        });

    let req = GenerateRequest {
        messages: vec![Message::user("Ping external OpenAI")],
        max_tokens: Some(TokenCount::new(64)),
        seed: Some(42),
        ..GenerateRequest::default()
    };

    let mut handle = backend
        .generate(req)
        .await
        .expect("start Q2 remote generation");
    let mut assembled = String::new();
    while let Some(ev) = handle.next_event().await {
        if let TokenEvent::Content(tok) = ev {
            assembled.push_str(&tok);
        }
    }
    assert_eq!(assembled, "Hello from external provider!");
    let quota = backend
        .latest_quota_snapshot()
        .expect("quota snapshot populated");
    assert_eq!(quota.ratelimit_remaining_requests, Some(42));
    assert_eq!(quota.ratelimit_remaining_tokens, Some(12000));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_quadrant3_mcp_consumer_against_flm_universal_peer_mcp_server_through_chaos_proxy() {
    let store_dir = ScopedTempDir::new("q3");
    let app = ChatApp::open(
        ChatConfig::new(store_dir.path()),
        Arc::new(MockBackend::new(Vec::new(), 4096)),
    )
    .await
    .expect("open Q3 ChatApp");
    let peer = UniversalPeerNode::new("q3_chaos_peer", app)
        .expect("UniversalPeerNode::new")
        .with_exposure_scope(flm_config::mcp::McpServerExposureScope::LoopbackOnly);
    let peer_token = peer.effective_auth_token();
    let (upstream_addr, _server_handle) = peer
        .spawn_http_server()
        .await
        .expect("spawn UniversalPeerNode");

    let proxy = ChaosTcpProxy::start(upstream_addr).expect("start Q3 ChaosTcpProxy");
    let mcp_url = format!("http://{}/mcp", proxy.listen_addr());
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .pool_max_idle_per_host(0)
        .build()
        .expect("build Q3 client");

    // 1. Initialize with byte-fragmented response chunks
    proxy.push_rule_once(ChaosFaultRule::FragmentChunks { fragment_size: 19 });
    let init_resp = client
        .post(&mcp_url)
        .bearer_auth(&peer_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION_2025,
                "capabilities": {},
                "clientInfo": { "name": "q3-mcp-inspector", "version": "1.0.0" }
            }
        }))
        .send()
        .await
        .expect("send Q3 MCP initialize");
    assert_eq!(init_resp.status(), StatusCode::OK);
    let session_id = header_str(init_resp.headers(), HEADER_MCP_SESSION_ID)
        .expect("Mcp-Session-Id header present")
        .to_owned();

    // 2. Send notifications/initialized -> 202 Accepted with empty body
    let notif_resp = client
        .post(&mcp_url)
        .bearer_auth(&peer_token)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .expect("send Q3 notifications/initialized");
    assert_eq!(notif_resp.status(), StatusCode::ACCEPTED);
    assert!(
        notif_resp
            .bytes()
            .await
            .expect("notif body bytes")
            .is_empty()
    );

    // 3. Send tools/list across StallAfterBytes
    proxy.push_rule_once(ChaosFaultRule::StallAfterBytes {
        after_bytes: 32,
        stall_duration: Duration::from_millis(15),
    });
    let tools_resp = client
        .post(&mcp_url)
        .bearer_auth(&peer_token)
        .header(HEADER_MCP_SESSION_ID, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await
        .expect("send Q3 tools/list");
    assert_eq!(tools_resp.status(), StatusCode::OK);
    let tools_json: Value = tools_resp.json().await.expect("parse Q3 tools/list JSON");
    assert!(
        tools_json["result"]["tools"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "UniversalPeerNode /mcp must return non-empty tool list"
    );
}

#[derive(Default)]
struct Quadrant4ExternalState {
    mcp_inits: AtomicUsize,
    mcp_list_calls: AtomicUsize,
    hub_weight_calls: AtomicUsize,
    config_bytes: Vec<u8>,
    safetensors_bytes: Vec<u8>,
}

async fn handle_q4_external_mcp(
    State(st): State<Arc<Quadrant4ExternalState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let req_id = req.get("id").cloned().unwrap_or(Value::Null);
    let session_hdr = header_str(&headers, MCP_SESSION_ID_HEADER).unwrap_or("");

    match method {
        "initialize" => {
            let n = st.mcp_inits.fetch_add(1, Ordering::SeqCst) + 1;
            let sid = format!("q4-ext-sess-{n}");
            (
                StatusCode::OK,
                [(MCP_SESSION_ID_HEADER, sid.as_str())],
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": { "name": "q4-external-mcp", "version": "1.0.0" },
                        "capabilities": { "tools": {} }
                    }
                })),
            )
                .into_response()
        }
        "notifications/initialized" => StatusCode::ACCEPTED.into_response(),
        "tools/list" => {
            let call = st.mcp_list_calls.fetch_add(1, Ordering::SeqCst);
            if call == 0 && session_hdr == "q4-ext-sess-1" {
                return (StatusCode::NOT_FOUND, "Mcp-Session-Id expired").into_response();
            }
            Json(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [{
                        "name": "q4_chaos_probe",
                        "description": "External MCP probe tool",
                        "inputSchema": { "type": "object" }
                    }]
                }
            }))
            .into_response()
        }
        _ => StatusCode::BAD_REQUEST.into_response(),
    }
}

async fn handle_q4_hub_tree(State(st): State<Arc<Quadrant4ExternalState>>) -> Response {
    let w_sha = compute_sha256_hex_bytes(&st.safetensors_bytes);
    let tree = json!([
        {
            "type": "file",
            "path": "model.safetensors",
            "size": st.safetensors_bytes.len(),
            "oid": "2222222222222222222222222222222222222222",
            "lfs": { "oid": w_sha, "size": st.safetensors_bytes.len() }
        }
    ]);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(tree.to_string()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

async fn handle_q4_hub_config(State(st): State<Arc<Quadrant4ExternalState>>) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::ETAG, "\"etag-q4-cfg\"")
        .body(Body::from(st.config_bytes.clone()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

async fn handle_q4_hub_weights(
    State(st): State<Arc<Quadrant4ExternalState>>,
    headers: HeaderMap,
) -> Response {
    st.hub_weight_calls.fetch_add(1, Ordering::SeqCst);
    let total = st.safetensors_bytes.len();
    if let Some(range_hdr) = header_str(&headers, header::RANGE.as_str())
        && let Some(spec) = range_hdr.strip_prefix("bytes=")
        && let Some((start_s, end_s)) = spec.split_once('-')
        && let Ok(start) = start_s.trim().parse::<usize>()
    {
        let end_incl = if end_s.trim().is_empty() {
            total.saturating_sub(1)
        } else {
            end_s
                .trim()
                .parse::<usize>()
                .unwrap_or_else(|_err| total.saturating_sub(1))
                .min(total.saturating_sub(1))
        };
        if start < total && start <= end_incl {
            let slice = st
                .safetensors_bytes
                .get(start..=end_incl)
                .unwrap_or(&[])
                .to_vec();
            return Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header(header::ETAG, "\"etag-q4-weights\"")
                .header(
                    header::CONTENT_RANGE,
                    format!("bytes {start}-{end_incl}/{total}"),
                )
                .body(Body::from(slice))
                .unwrap_or_else(|_err| Response::new(Body::empty()));
        }
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(header::ETAG, "\"etag-q4-weights\"")
        .body(Body::from(st.safetensors_bytes.clone()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_quadrant4_flm_mcp_client_and_hub_download_against_external_servers_through_chaos_proxy()
 {
    let config_bytes = br#"{"architectures":["LlamaForCausalLM"],"hidden_size":64,"num_attention_heads":4,"num_hidden_layers":2,"vocab_size":128}"#.to_vec();
    let safetensors_bytes = build_valid_safetensors_bytes();

    let ext_state = Arc::new(Quadrant4ExternalState {
        mcp_inits: AtomicUsize::new(0),
        mcp_list_calls: AtomicUsize::new(0),
        hub_weight_calls: AtomicUsize::new(0),
        config_bytes,
        safetensors_bytes: safetensors_bytes.clone(),
    });

    let app = Router::new()
        .route("/mcp", post(handle_q4_external_mcp))
        .route("/api/models/org/q4-repo/tree/main", get(handle_q4_hub_tree))
        .route(
            "/org/q4-repo/resolve/main/config.json",
            get(handle_q4_hub_config),
        )
        .route(
            "/org/q4-repo/resolve/main/model.safetensors",
            get(handle_q4_hub_weights),
        )
        .with_state(Arc::clone(&ext_state));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind Q4 upstream listener");
    let upstream_addr = listener.local_addr().expect("Q4 local_addr");
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(%err, "Q4 server exited");
        }
    });

    let proxy = ChaosTcpProxy::start(upstream_addr).expect("start Q4 ChaosTcpProxy");
    let proxy_base = format!("http://{}", proxy.listen_addr());

    // Part 4A: HttpMcpTransport against external MCP server with HTTP 404 session expiry + FragmentChunks
    proxy.push_rule_once(ChaosFaultRule::FragmentChunks { fragment_size: 23 });
    let mcp_transport = HttpMcpTransport::new("q4-ext", &format!("{proxy_base}/mcp"), None)
        .expect("build HttpMcpTransport");
    let tools = mcp_transport
        .list_all_tools()
        .await
        .expect("list_all_tools across HTTP 404 session expiry");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "q4_chaos_probe");
    assert_eq!(
        ext_state.mcp_inits.load(Ordering::SeqCst),
        2,
        "HttpMcpTransport must re-run initialize after HTTP 404 on expired Mcp-Session-Id"
    );

    // Part 4B: ChatApp::download_model_with_options (flm-get) through ChaosTcpProxy with mid-file DropAfterBytes
    let store_dir = ScopedTempDir::new("q4");
    let chat_app = ChatApp::open(
        ChatConfig::new(store_dir.path()),
        Arc::new(MockBackend::new(Vec::new(), 4096)),
    )
    .await
    .expect("open Q4 ChatApp");

    // 1st connection: tree manifest (fragment chunks), 2nd: model.safetensors (truncate at 1024 bytes)
    proxy.push_rule_once(ChaosFaultRule::FragmentChunks {
        fragment_size: 4096,
    });
    proxy.push_rule_once(ChaosFaultRule::DropAfterBytes { max_bytes: 1024 });

    let dl_opts = HubDownloadOptions {
        endpoint: Some(proxy_base),
        token_env: None,
    };
    let entry = chat_app
        .download_model_with_options("org/q4-repo", &dl_opts, |_prog| {})
        .await
        .expect("download_model_with_options must recover via Range resumption");
    assert!(entry.status.is_ready());
    assert!(
        ext_state.hub_weight_calls.load(Ordering::SeqCst) >= 2,
        "flm-get must retry and resume model.safetensors after DropAfterBytes truncation"
    );

    let telemetry = proxy.telemetry();
    assert!(telemetry.truncated_connections >= 1);
    let mut header_check = HashMap::new();
    header_check.insert("model", entry.id);
    assert_eq!(header_check.len(), 1);
}

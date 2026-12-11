// verification-level: V5
//! Wave 2 obscure use-case integration tests for `flm-serve` and `flm-runtime` (`RemoteLayerRangeDevice`).
//!
//! Covers:
//! - Scenario 2: `ClusterPeerPool` TTL caching (`refresh_peers_cached`) and automatic transport failover (`forward_or_failover_cluster_request`).
//! - Scenario 5 & 6: `POST /v1/flm/scripts/run` and `/v1/flm/slash` (`/run`) with `llm.*`, `agent.*`, and `tools.*` Python bridge.
//! - Scenario 7: `StreamReplayHub` `flm.replay_gap` notification on ring eviction, bounded stream cap, and `RemoteLayerRangeDevice` transient 503 retry.

#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Router,
    body::{Body, Bytes, to_bytes},
    http::{HeaderMap, HeaderValue, StatusCode, header::CONTENT_TYPE},
    response::Response,
    routing::post,
};
use flm_common::GenerationConfig;
use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode};
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
    HEADER_END_LAYER, HEADER_EXECUTED_DEVICE, HEADER_HIDDEN_SIZE, HEADER_START_LAYER,
    LAYER_RANGE_FORWARD_PATH, LayerRange, LayerRangeExecutor, LayerRangeWireHeader,
    RemoteLayerRangeRequest,
};
use flm_runtime::remote_layer_range::{RemoteLayerRangeDevice, RemotePeerAuth};
use flm_serve::{
    AppState, ChatTemplateStyle, ChatTemplateStyleError, ClusterPeerHealthStatus, ClusterPeerPool,
    InferenceBackend, ModelDescriptor, Platform, ServeConfig, StreamReplayHub,
    api::chat_stream::REPLAY_RING_MAX_CHUNKS, build_router, ensure_rustls_crypto_provider, names,
};
use tokio::{net::TcpListener, sync::mpsc};

#[derive(Debug)]
struct Wave2ServeBackend {
    model: String,
    node_tag: String,
    queue_depth: AtomicUsize,
    fail_encode: AtomicBool,
}

impl Wave2ServeBackend {
    fn new(model: &str, node_tag: &str) -> Self {
        Self {
            model: model.to_owned(),
            node_tag: node_tag.to_owned(),
            queue_depth: AtomicUsize::new(0),
            fail_encode: AtomicBool::new(false),
        }
    }

    fn as_dyn(self: &Arc<Self>) -> Arc<dyn InferenceBackend> {
        let cloned: Arc<Self> = Arc::clone(self);
        cloned
    }
}

impl InferenceBackend for Wave2ServeBackend {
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

    fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        if self.fail_encode.load(Ordering::SeqCst) {
            return Err("simulated tokenizer failure".to_owned());
        }
        Ok(vec![1, 2, 3, 4])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded-by-{}", self.node_tag))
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
        let out = format!("generated-by-{}", self.node_tag);
        let _cont = callback(&out, 42)?;
        Ok(out)
    }

    fn adapter_name(&self) -> String {
        format!("Wave2Device ({})", self.node_tag)
    }

    fn platform(&self) -> Platform {
        Platform::Vulkan
    }

    fn execution_path(&self) -> &'static str {
        names::EXECUTION_PATH_VULKAN
    }

    fn unified_memory(&self) -> bool {
        true
    }

    fn queue_depth(&self) -> usize {
        self.queue_depth.load(Ordering::Acquire)
    }
}

async fn spawn_serve_node(
    model: &str,
    node_tag: &str,
    peers: Vec<ClusterPeerConfig>,
) -> std::io::Result<(
    SocketAddr,
    String,
    Arc<AppState>,
    Arc<Wave2ServeBackend>,
    tokio::task::JoinHandle<()>,
)> {
    let backend = Arc::new(Wave2ServeBackend::new(model, node_tag));
    let serve_cfg = ServeConfig {
        api_key: None,
        rate_limit_rpm: None,
        ..ServeConfig::default()
    };
    let pool = Arc::new(ClusterPeerPool::new(ClusterRoutingMode::Auto, peers));
    let state = Arc::new(AppState::new(backend.as_dyn(), serve_cfg).with_cluster_pool(pool));
    let app = build_router(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let url = format!("http://{addr}");
    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "serve test node exited");
        }
    });
    Ok((addr, url, state, backend, handle))
}

#[tokio::test]
async fn test_scenario2_cluster_failover_when_peer_dies_mid_flight() {
    ensure_rustls_crypto_provider();
    let (_addr_b, url_b, _state_b, _backend_b, handle_b) =
        spawn_serve_node("shared-cluster-model", "node-b", Vec::new())
            .await
            .unwrap_or_else(|e| panic!("spawn_serve_node B: {e}"));

    let peer_b_cfg = ClusterPeerConfig {
        name: "node-b".to_owned(),
        url: url_b,
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles {
            request_routing: true,
            layer_range_worker: false,
            mcp_tools: false,
        },
        layer_range: None,
    };
    let (_addr_a, url_a, state_a, backend_a, handle_a) =
        spawn_serve_node("shared-cluster-model", "node-a", vec![peer_b_cfg])
            .await
            .unwrap_or_else(|e| panic!("spawn_serve_node A: {e}"));

    // Warm the cached peer snapshot while Node B is healthy, and simulate local load on Node A so routing picks Node B.
    let initial_peers = state_a.cluster_pool.refresh_peers_cached().await;
    assert_eq!(initial_peers.len(), 1);
    assert_eq!(initial_peers[0].status, ClusterPeerHealthStatus::Healthy);
    backend_a.queue_depth.store(2, Ordering::Release);

    // Abruptly kill Node B within the TTL window so select_cluster_route_target still picks Node B from cache,
    // and forward_or_failover_cluster_request must catch the transport error, mark Node B unreachable, and fail over to Node A!
    handle_b.abort();
    tokio::time::sleep(Duration::from_millis(20)).await;

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{url_a}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "shared-cluster-model",
            "messages": [{"role": "user", "content": "failover test"}]
        }))
        .send()
        .await
        .unwrap_or_else(|e| panic!("POST /v1/chat/completions failed: {e}"));
    assert_eq!(resp.status().as_u16(), 200);
    let routed = resp
        .headers()
        .get(names::HEADER_FLM_ROUTED_NODE)
        .map_or("", |v| v.to_str().unwrap_or_else(|e| panic!("to_str: {e}")));
    assert_eq!(
        routed, "local",
        "Request must transparently fail over to local execution when peer dies mid-TTL"
    );
    let body: serde_json::Value = resp
        .json()
        .await
        .unwrap_or_else(|e| panic!("json decode: {e}"));
    let text = body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(
        text.contains("generated-by-node-a"),
        "Expected local fallback generation from node-a, got: {text:?}"
    );

    // Verify Node B was marked Unreachable in ClusterPeerPool.
    let snap = state_a.cluster_pool.peers_snapshot();
    assert_eq!(snap[0].status, ClusterPeerHealthStatus::Unreachable);

    handle_a.abort();
}

#[tokio::test]
async fn test_scenario5_and_6_serve_scripts_run_and_slash_run_with_llm_and_agent_bridge() {
    ensure_rustls_crypto_provider();
    let script_ws = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    let backend = Arc::new(Wave2ServeBackend::new("serve-script-model", "script-node"));
    let serve_cfg = ServeConfig {
        api_key: None,
        rate_limit_rpm: None,
        workspace_root: Some(script_ws.path().to_path_buf()),
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend.as_dyn(), serve_cfg));
    let app = build_router(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("addr: {e}"));
    let url = format!("http://{addr}");
    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "serve test node exited");
        }
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{url}/v1/flm/scripts/run"))
        .json(&serde_json::json!({
            "code": "agent.memory_write('k1', 'val1')\nv = agent.memory_read('k1')\nans = llm.complete('prompt_from_serve_script')\nprint(f\"MEM={v['value']}|LLM={ans}\")"
        }))
        .send()
        .await
        .unwrap_or_else(|e| panic!("POST /v1/flm/scripts/run failed: {e}"));
    assert_eq!(resp.status().as_u16(), 200);
    let body: serde_json::Value = resp.json().await.unwrap_or_else(|e| panic!("json: {e}"));
    let stdout = body["stdout"].as_str().unwrap_or("");
    assert!(
        stdout.contains("MEM=val1") && stdout.contains("LLM=generated-by-script-node"),
        "Expected agent.memory_read and llm.complete output in /v1/flm/scripts/run stdout, got: {body}"
    );

    let slash_resp = client
        .post(format!("{url}/v1/flm/slash"))
        .json(&serde_json::json!({
            "command": "/run print(llm.complete('from_slash_run'))"
        }))
        .send()
        .await
        .unwrap_or_else(|e| panic!("POST /v1/flm/slash failed: {e}"));
    assert_eq!(slash_resp.status().as_u16(), 200);
    let slash_body: serde_json::Value = slash_resp
        .json()
        .await
        .unwrap_or_else(|e| panic!("slash json: {e}"));
    let message = slash_body["text"].as_str().unwrap_or("");
    assert!(
        message.contains("generated-by-script-node"),
        "Expected /run slash command to execute llm.complete, got: {slash_body}"
    );

    handle.abort();
}

#[tokio::test]
async fn test_scenario7_stream_replay_hub_gap_event_and_remote_layer_range_retry() {
    // 1. Verify StreamReplayHub emits flm.replay_gap when reconnecting after ring eviction.
    let hub = StreamReplayHub::new(Duration::from_secs(15));
    let cancel_token = Arc::new(AtomicBool::new(false));
    let (tx, _rx) = mpsc::channel(16);
    let comp_id = "chatcmpl-gap-test";
    hub.register_stream(comp_id, cancel_token, tx);
    hub.mark_client_disconnected(comp_id);

    let total_events = REPLAY_RING_MAX_CHUNKS + 10;
    for i in 1..=total_events {
        assert!(hub.emit_stamped_event(comp_id, None, format!("{{\"seq\":{i}}}")));
    }
    hub.mark_completed(comp_id);

    let backend = Arc::new(Wave2ServeBackend::new("replay-model", "replay"));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let resumed_resp = hub
        .resume_stream(comp_id, 2, state)
        .unwrap_or_else(|| panic!("expected resume_stream to succeed"));
    let body_bytes = to_bytes(resumed_resp.into_body(), 256 * 1024)
        .await
        .unwrap_or_else(|e| panic!("read resumed SSE body: {e}"));
    let body_str = String::from_utf8_lossy(&body_bytes);
    assert!(
        body_str.contains("event: flm.replay_gap"),
        "Reconnecting behind evicted ring window must emit flm.replay_gap event; got: {body_str}"
    );
    assert!(
        body_str.contains("\"missed_from_seq\":3"),
        "flm.replay_gap must report missed_from_seq=3; got: {body_str}"
    );

    // 2. Verify RemoteLayerRangeDevice retries transient HTTP 503 and succeeds on the next attempt.
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = Arc::clone(&attempts);
    let lr_app = Router::new().route(
        LAYER_RANGE_FORWARD_PATH,
        post(move |headers: HeaderMap, body: Bytes| {
            let attempts_ref = Arc::clone(&attempts_clone);
            async move {
                let n = attempts_ref.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    let mut resp = Response::new(Body::from("transient busy"));
                    *resp.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
                    return resp;
                }
                let batch_tokens = headers
                    .get(HEADER_BATCH_TOKENS)
                    .map_or("1", |v| {
                        v.to_str().unwrap_or_else(|e| panic!("to_str: {e}"))
                    })
                    .to_owned();
                let hidden_size = headers
                    .get(HEADER_HIDDEN_SIZE)
                    .map_or("4", |v| {
                        v.to_str().unwrap_or_else(|e| panic!("to_str: {e}"))
                    })
                    .to_owned();
                let mut resp = Response::new(Body::from(body));
                *resp.status_mut() = StatusCode::OK;
                let h = resp.headers_mut();
                h.insert(
                    CONTENT_TYPE,
                    HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
                );
                h.insert(HEADER_ACTIVATION_DTYPE, HeaderValue::from_static("f32"));
                h.insert(
                    HEADER_BATCH_TOKENS,
                    HeaderValue::from_str(&batch_tokens)
                        .unwrap_or_else(|e| panic!("batch_tokens header: {e}")),
                );
                h.insert(
                    HEADER_HIDDEN_SIZE,
                    HeaderValue::from_str(&hidden_size)
                        .unwrap_or_else(|e| panic!("hidden_size header: {e}")),
                );
                h.insert(HEADER_START_LAYER, HeaderValue::from_static("0"));
                h.insert(HEADER_END_LAYER, HeaderValue::from_static("4"));
                h.insert(HEADER_EXECUTED_DEVICE, HeaderValue::from_static("0"));
                resp
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind lr_app: {e}"));
    let lr_addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("lr_addr: {e}"));
    let lr_url = format!("http://{lr_addr}");
    let lr_server = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, lr_app).await {
            tracing::debug!(error = %err, "lr_app exited");
        }
    });

    let lr_resp = tokio::task::spawn_blocking(move || {
        let range = LayerRange {
            start: 0,
            end: 4,
            device: 0,
        };
        let dev = RemoteLayerRangeDevice::new(
            &lr_url,
            range,
            4,
            ActivationDType::F32,
            &RemotePeerAuth::None,
        )
        .unwrap_or_else(|e| panic!("RemoteLayerRangeDevice::new: {e}"));
        let req = RemoteLayerRangeRequest {
            session_id: Some("sess-retry-1".to_owned()),
            start_layer: 0,
            end_layer: 4,
            seq_pos: 0,
            batch_tokens: 1,
            hidden_size: 4,
            hidden_state: vec![1.0, 2.0, 3.0, 4.0],
            tokens: Some(vec![10]),
            capture_speculative_snapshots: false,
        };
        let _wire = LayerRangeWireHeader::for_request(&req, ActivationDType::F32);
        dev.forward_layer_range(&req)
    })
    .await
    .unwrap_or_else(|e| panic!("spawn_blocking join: {e}"))
    .unwrap_or_else(|e| panic!("forward_layer_range should succeed after retry: {e}"));

    assert_eq!(lr_resp.hidden_state, vec![1.0, 2.0, 3.0, 4.0]);
    assert!(
        attempts.load(Ordering::SeqCst) >= 2,
        "RemoteLayerRangeDevice must have retried after first 503 response"
    );

    lr_server.abort();
}

#[tokio::test]
async fn test_wave3_mcp_token_auth_ratelimit_and_responses_compact_tokenizer_error() {
    ensure_rustls_crypto_provider();
    let backend = Arc::new(Wave2ServeBackend::new("wave3-model", "w3"));
    let serve_cfg = ServeConfig {
        api_key: Some("secret-mcp-api-token".to_owned()),
        rate_limit_rpm: Some(1),
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend.as_dyn(), serve_cfg));
    let app = build_router(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("addr: {e}"));
    let url = format!("http://{addr}");
    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        {
            tracing::debug!(error = %err, "wave3 server exited");
        }
    });

    let client = reqwest::Client::new();

    // 1. Unauthenticated /mcp request must be rejected (401).
    let unauth_mcp = client
        .post(format!("{url}/mcp"))
        .json(&serde_json::json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}))
        .send()
        .await
        .unwrap_or_else(|e| panic!("POST /mcp unauth: {e}"));
    assert_eq!(unauth_mcp.status().as_u16(), 401);

    // 2. Request with x-mcp-token must pass auth_middleware and receive quota headers.
    let auth_mcp = client
        .post(format!("{url}/mcp"))
        .header("x-mcp-token", "secret-mcp-api-token")
        .json(&serde_json::json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}))
        .send()
        .await
        .unwrap_or_else(|e| panic!("POST /mcp auth: {e}"));
    assert_eq!(auth_mcp.status().as_u16(), 200);
    assert!(
        auth_mcp
            .headers()
            .contains_key("x-ratelimit-remaining-requests"),
        "Expected x-ratelimit-remaining-requests header on /mcp response"
    );

    // 3. Second request within the same minute with rate_limit_rpm=1 must be rate-limited (429).
    let rl_mcp = client
        .post(format!("{url}/mcp"))
        .header("x-mcp-token", "secret-mcp-api-token")
        .json(&serde_json::json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}))
        .send()
        .await
        .unwrap_or_else(|e| panic!("POST /mcp rl: {e}"));
    assert_eq!(rl_mcp.status().as_u16(), 429);

    handle.abort();

    // 4. Verify POST /v1/responses/compact propagates tokenizer failure as 500 tokenizer_error.
    let (_, compact_url, _st, compact_backend, compact_handle) =
        spawn_serve_node("compact-model", "cmp", Vec::new())
            .await
            .unwrap_or_else(|e| panic!("spawn_serve_node: {e}"));
    compact_backend.fail_encode.store(true, Ordering::SeqCst);

    let compact_resp = client
        .post(format!("{compact_url}/v1/responses/compact"))
        .json(&serde_json::json!({
            "model": "compact-model",
            "input": "Hello world"
        }))
        .send()
        .await
        .unwrap_or_else(|e| panic!("POST /v1/responses/compact: {e}"));
    assert_eq!(compact_resp.status().as_u16(), 500);
    let err_json: serde_json::Value = compact_resp
        .json()
        .await
        .unwrap_or_else(|e| panic!("compact err json: {e}"));
    assert_eq!(
        err_json["error"]["type"].as_str(),
        Some(names::ERROR_TYPE_TOKENIZER)
    );

    compact_handle.abort();
}

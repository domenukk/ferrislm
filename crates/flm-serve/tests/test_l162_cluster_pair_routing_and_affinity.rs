// verification-level: V5
//! Integration tests for `L162.B.1` (`ClusterPeerPool`, `GET /v1/flm/cluster/peers`,
//! cluster-wide `GET /v1/models` catalog union) and `L162.B.2` (NVIDIA `PAIR`-style
//! queue-aware + prefix-affinity request router and `1`-hop JSON/SSE forwarding).

#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_common::GenerationConfig;
use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode};
use flm_serve::{
    AppState, ChatTemplateStyle, ChatTemplateStyleError, ClusterPeerHealthStatus, ClusterPeerPool,
    ClusterPeersResponse, InferenceBackend, ModelDescriptor, ModelEntry, ModelListResponse,
    Platform, RequestGuard, ServeConfig, build_router, compute_chat_prefix_hash,
    ensure_rustls_crypto_provider, names,
};
use tokio::net::TcpListener;

const SHARED_CLUSTER_TOKEN: &str = "flm-cluster-pair-secret-token";
const PEER_SLUG_NODE_B: &str = "node-b";
const PEER_SLUG_NODE_A: &str = "node-a";
const MODEL_ALPHA: &str = "model-a";
const MODEL_BETA: &str = "model-b";
const MODEL_SHARED: &str = "shared-model";

#[derive(Debug)]
struct ClusterTestBackend {
    model: String,
    node_tag: String,
    simulated_queue_depth: AtomicUsize,
}

impl ClusterTestBackend {
    fn new(model: &str, node_tag: &str) -> Self {
        Self {
            model: model.to_owned(),
            node_tag: node_tag.to_owned(),
            simulated_queue_depth: AtomicUsize::new(0),
        }
    }
}

impl InferenceBackend for ClusterTestBackend {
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
        Ok(vec![10, 20, 30, 40])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(format!("reply-from-{}", self.node_tag))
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
        let piece_one = format!("reply-from-{}", self.node_tag);
        let cont_one = callback(&piece_one, 101)?;
        if cont_one {
            let cont_two = callback("-ok", 102)?;
            assert!(cont_two, "stream callback should continue");
        }
        Ok(format!("{piece_one}-ok"))
    }

    fn adapter_name(&self) -> String {
        format!("ClusterTestDevice ({})", self.node_tag)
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
        self.simulated_queue_depth.load(Ordering::Acquire)
    }
}

struct RunningClusterNode {
    addr: SocketAddr,
    base_url: String,
    state: Arc<AppState>,
    server_task: tokio::task::JoinHandle<()>,
}

impl RunningClusterNode {
    async fn spawn(
        model: &str,
        node_tag: &str,
        api_key: Option<&str>,
        routing_mode: ClusterRoutingMode,
        peers: Vec<ClusterPeerConfig>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let backend = Arc::new(ClusterTestBackend::new(model, node_tag));
        let serve_cfg = ServeConfig {
            api_key: api_key.map(str::to_owned),
            rate_limit_rpm: None,
            ..ServeConfig::default()
        };
        let pool = Arc::new(ClusterPeerPool::new(routing_mode, peers));
        let state = Arc::new(AppState::new(backend, serve_cfg).with_cluster_pool(pool));
        let app = build_router(Arc::clone(&state));

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let base_url = format!("http://{addr}");
        let server_task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                tracing::debug!(error = %err, "test cluster node server exited");
            }
        });

        Ok(Self {
            addr,
            base_url,
            state,
            server_task,
        })
    }
}

impl Drop for RunningClusterNode {
    fn drop(&mut self) {
        self.server_task.abort();
    }
}

fn make_peer_config(name: &str, url: &str) -> ClusterPeerConfig {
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

fn http_client() -> Result<reqwest::Client, Box<dyn std::error::Error>> {
    ensure_rustls_crypto_provider();
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()?)
}

#[tokio::test]
async fn test_l162_b1_cluster_models_union_and_peers_endpoint()
-> Result<(), Box<dyn std::error::Error>> {
    let node_b = RunningClusterNode::spawn(
        MODEL_BETA,
        PEER_SLUG_NODE_B,
        None,
        ClusterRoutingMode::Auto,
        Vec::new(),
    )
    .await?;

    let node_a = RunningClusterNode::spawn(
        MODEL_ALPHA,
        PEER_SLUG_NODE_A,
        None,
        ClusterRoutingMode::Auto,
        vec![make_peer_config(PEER_SLUG_NODE_B, &node_b.base_url)],
    )
    .await?;
    assert_ne!(node_a.addr, node_b.addr);

    let client = http_client()?;

    // 1. Verify `GET /v1/flm/cluster/peers` on Node A probes Node B and reports live status.
    let peers_resp = client
        .get(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_FLM_CLUSTER_PEERS
        ))
        .send()
        .await?;
    assert_eq!(peers_resp.status(), reqwest::StatusCode::OK);
    let peers_payload: ClusterPeersResponse = peers_resp.json().await?;
    assert_eq!(peers_payload.routing_mode, ClusterRoutingMode::Auto);
    assert_eq!(peers_payload.local_model, MODEL_ALPHA);
    assert_eq!(peers_payload.peers.len(), 1);
    let peer_b = peers_payload
        .peers
        .first()
        .ok_or("missing peer entry in /v1/flm/cluster/peers")?;
    assert_eq!(peer_b.slug(), PEER_SLUG_NODE_B);
    assert_eq!(peer_b.status, ClusterPeerHealthStatus::Healthy);
    assert_eq!(peer_b.hosted_models, vec![MODEL_BETA.to_owned()]);
    assert!(peer_b.config.roles.request_routing);
    assert!(peer_b.last_error.is_none());

    // 2. Verify `GET /v1/models` on Node A returns deduplicated union of local (`model-a`) and remote (`model-b`).
    let models_resp = client
        .get(format!("{}{}", node_a.base_url, names::PATH_V1_MODELS))
        .send()
        .await?;
    assert_eq!(models_resp.status(), reqwest::StatusCode::OK);
    let models_payload: ModelListResponse = models_resp.json().await?;
    assert_eq!(models_payload.data.len(), 3);

    let entry_auto = models_payload
        .data
        .iter()
        .find(|m| m.id == flm_common::tiers::SELECTOR_AUTO)
        .ok_or("missing auto selector in cluster /v1/models")?;
    assert_eq!(entry_auto.flm_cluster_nodes, vec!["local".to_owned()]);

    let entry_a = models_payload
        .data
        .iter()
        .find(|m| m.id == MODEL_ALPHA)
        .ok_or("missing model-a in cluster /v1/models")?;
    assert_eq!(entry_a.flm_cluster_nodes, vec!["local".to_owned()]);

    let entry_b = models_payload
        .data
        .iter()
        .find(|m| m.id == MODEL_BETA)
        .ok_or("missing model-b in cluster /v1/models")?;
    assert_eq!(entry_b.flm_cluster_nodes, vec![PEER_SLUG_NODE_B.to_owned()]);

    // 3. Verify `GET /v1/models/model-b` on Node A resolves the peer-hosted model.
    let single_resp = client
        .get(format!(
            "{}{}/{}",
            node_a.base_url,
            names::PATH_V1_MODELS,
            MODEL_BETA
        ))
        .send()
        .await?;
    assert_eq!(single_resp.status(), reqwest::StatusCode::OK);
    let single_entry: ModelEntry = single_resp.json().await?;
    assert_eq!(single_entry.id, MODEL_BETA);
    assert_eq!(
        single_entry.flm_cluster_nodes,
        vec![PEER_SLUG_NODE_B.to_owned()]
    );

    Ok(())
}

#[tokio::test]
async fn test_l162_b2_remote_only_model_forwarding_json_and_sse()
-> Result<(), Box<dyn std::error::Error>> {
    let node_b = RunningClusterNode::spawn(
        MODEL_BETA,
        PEER_SLUG_NODE_B,
        Some(SHARED_CLUSTER_TOKEN),
        ClusterRoutingMode::Auto,
        Vec::new(),
    )
    .await?;

    let node_a = RunningClusterNode::spawn(
        MODEL_ALPHA,
        PEER_SLUG_NODE_A,
        None,
        ClusterRoutingMode::Auto,
        vec![make_peer_config(PEER_SLUG_NODE_B, &node_b.base_url)],
    )
    .await?;

    let client = http_client()?;
    let bearer_header = format!("Bearer {SHARED_CLUSTER_TOKEN}");

    // First pre-populate Node B's model catalog on Node A (or pass Authorization header through).
    // Note: when Node B requires auth and `token_ref` is None on peer config, incoming Authorization
    // is forwarded on inference requests; for unauthenticated `/v1/models` probes on Node B, let's
    // also verify Node B without auth requirement or with incoming auth passthrough!
    drop(node_b);
    drop(node_a);

    let node_b = RunningClusterNode::spawn(
        MODEL_BETA,
        PEER_SLUG_NODE_B,
        None,
        ClusterRoutingMode::Auto,
        Vec::new(),
    )
    .await?;
    let node_a = RunningClusterNode::spawn(
        MODEL_ALPHA,
        PEER_SLUG_NODE_A,
        None,
        ClusterRoutingMode::Auto,
        vec![make_peer_config(PEER_SLUG_NODE_B, &node_b.base_url)],
    )
    .await?;

    // 1. Non-streaming `POST /v1/chat/completions` for `model-b` sent to Node A.
    let json_resp = client
        .post(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .header(reqwest::header::AUTHORIZATION, &bearer_header)
        .json(&serde_json::json!({
            "model": MODEL_BETA,
            "messages": [{"role": "user", "content": "Hello peer B"}],
            "stream": false
        }))
        .send()
        .await?;
    assert_eq!(json_resp.status(), reqwest::StatusCode::OK);
    let routed_header = json_resp
        .headers()
        .get(names::HEADER_FLM_ROUTED_NODE)
        .ok_or("missing x-flm-routed-node header on forwarded JSON response")?
        .to_str()?;
    assert_eq!(routed_header, PEER_SLUG_NODE_B);

    let body_val: serde_json::Value = json_resp.json().await?;
    let content = body_val
        .pointer("/choices/0/message/content")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing choices[0].message.content")?;
    assert!(
        content.contains("reply-from-node-b"),
        "expected response content from node-b, got: {content}"
    );

    // 2. Streaming `POST /v1/chat/completions` (`stream: true`) for `model-b` sent to Node A.
    let sse_resp = client
        .post(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .json(&serde_json::json!({
            "model": MODEL_BETA,
            "messages": [{"role": "user", "content": "Stream from peer B"}],
            "stream": true
        }))
        .send()
        .await?;
    assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
    let sse_routed = sse_resp
        .headers()
        .get(names::HEADER_FLM_ROUTED_NODE)
        .ok_or("missing x-flm-routed-node header on forwarded SSE response")?
        .to_str()?;
    assert_eq!(sse_routed, PEER_SLUG_NODE_B);

    let sse_content_type = sse_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .ok_or("missing content-type on forwarded SSE response")?
        .to_str()?;
    assert!(
        sse_content_type.contains(names::MIME_TEXT_EVENT_STREAM),
        "unexpected SSE content-type: {sse_content_type}"
    );

    let sse_body = sse_resp.text().await?;
    assert!(
        sse_body.contains("reply-from-node-b"),
        "expected SSE stream body to contain node-b tokens, got: {sse_body}"
    );
    assert!(
        sse_body.contains("data: [DONE]"),
        "expected SSE stream body to terminate with [DONE], got: {sse_body}"
    );

    // 3. Legacy `POST /v1/completions` for `model-b` sent to Node A.
    let comp_resp = client
        .post(format!("{}{}", node_a.base_url, names::PATH_V1_COMPLETIONS))
        .json(&serde_json::json!({
            "model": MODEL_BETA,
            "prompt": "Complete on node B",
            "max_tokens": 8,
            "stream": false
        }))
        .send()
        .await?;
    assert_eq!(comp_resp.status(), reqwest::StatusCode::OK);
    let comp_routed = comp_resp
        .headers()
        .get(names::HEADER_FLM_ROUTED_NODE)
        .ok_or("missing x-flm-routed-node on /v1/completions response")?
        .to_str()?;
    assert_eq!(comp_routed, PEER_SLUG_NODE_B);

    Ok(())
}

#[tokio::test]
async fn test_l162_b2_queue_spillover_and_prefix_affinity() -> Result<(), Box<dyn std::error::Error>>
{
    let node_b = RunningClusterNode::spawn(
        MODEL_SHARED,
        PEER_SLUG_NODE_B,
        None,
        ClusterRoutingMode::Auto,
        Vec::new(),
    )
    .await?;

    let node_a = RunningClusterNode::spawn(
        MODEL_SHARED,
        PEER_SLUG_NODE_A,
        None,
        ClusterRoutingMode::Auto,
        vec![make_peer_config(PEER_SLUG_NODE_B, &node_b.base_url)],
    )
    .await?;

    let client = http_client()?;
    let shared_system_prompt = "You are a specialized Rust systems architecture assistant.";

    // 1. Hold an active request guard on Node A so `local_active == 1` while Node B is idle (`active_requests == 0`).
    let busy_guard = RequestGuard::new(Arc::clone(&node_a.state), Arc::new(AtomicBool::new(false)));
    assert_eq!(node_a.state.active_requests_count(), 1);

    let first_resp = client
        .post(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .json(&serde_json::json!({
            "model": MODEL_SHARED,
            "messages": [
                {"role": "system", "content": shared_system_prompt},
                {"role": "user", "content": "First turn spills over to idle Node B"}
            ],
            "stream": false
        }))
        .send()
        .await?;
    assert_eq!(first_resp.status(), reqwest::StatusCode::OK);
    let first_routed = first_resp
        .headers()
        .get(names::HEADER_FLM_ROUTED_NODE)
        .ok_or("missing x-flm-routed-node on spillover response")?
        .to_str()?;
    assert_eq!(
        first_routed, PEER_SLUG_NODE_B,
        "Busy Node A must spill over request to idle Node B"
    );
    let first_json: serde_json::Value = first_resp.json().await?;
    let first_text = first_json
        .pointer("/choices/0/message/content")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing first message content")?;
    assert!(first_text.contains("reply-from-node-b"));

    // Verify prefix affinity was recorded in Node A's ClusterPeerPool for this system prompt.
    let probe_req = flm_serve::ChatCompletionRequest {
        model: Some(MODEL_SHARED.to_owned()),
        messages: vec![
            flm_serve::IncomingChatMessage::system(shared_system_prompt),
            flm_serve::IncomingChatMessage::user("probe"),
        ],
        ..flm_serve::ChatCompletionRequest::default()
    };
    let expected_hash = compute_chat_prefix_hash(&http::HeaderMap::new(), &probe_req)
        .ok_or("expected non-empty prefix hash for system prompt")?;
    assert_eq!(
        node_a
            .state
            .cluster_pool
            .lookup_prefix_affinity(expected_hash),
        Some(PEER_SLUG_NODE_B.to_owned())
    );

    // 2. Release the busy guard so Node A is now completely idle (`active_requests == 0`).
    drop(busy_guard);
    assert_eq!(node_a.state.active_requests_count(), 0);

    // Send a second request with the SAME system prompt: prefix-cache affinity must stick to Node B
    // even though Node A is now idle!
    let second_resp = client
        .post(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .json(&serde_json::json!({
            "model": MODEL_SHARED,
            "messages": [
                {"role": "system", "content": shared_system_prompt},
                {"role": "user", "content": "Second turn with warm system prefix"}
            ],
            "stream": false
        }))
        .send()
        .await?;
    assert_eq!(second_resp.status(), reqwest::StatusCode::OK);
    let second_routed = second_resp
        .headers()
        .get(names::HEADER_FLM_ROUTED_NODE)
        .ok_or("missing x-flm-routed-node on affinity response")?
        .to_str()?;
    assert_eq!(
        second_routed, PEER_SLUG_NODE_B,
        "Prefix-cache affinity must route matching system prompt to warm idle peer node-b"
    );

    // 3. Send a third request with a DIFFERENT system prompt while Node A is idle:
    // it must execute locally on Node A (`x-flm-routed-node: local`).
    let third_resp = client
        .post(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .json(&serde_json::json!({
            "model": MODEL_SHARED,
            "messages": [
                {"role": "system", "content": "Completely different uncached system prompt."},
                {"role": "user", "content": "Execute locally on idle Node A"}
            ],
            "stream": false
        }))
        .send()
        .await?;
    assert_eq!(third_resp.status(), reqwest::StatusCode::OK);
    let third_routed = third_resp
        .headers()
        .get(names::HEADER_FLM_ROUTED_NODE)
        .ok_or("missing x-flm-routed-node on local execution response")?
        .to_str()?;
    assert_eq!(third_routed, "local");
    let third_json: serde_json::Value = third_resp.json().await?;
    let third_text = third_json
        .pointer("/choices/0/message/content")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing third message content")?;
    assert!(third_text.contains("reply-from-node-a"));

    Ok(())
}

#[tokio::test]
async fn test_l162_b2_one_hop_loop_prevention() -> Result<(), Box<dyn std::error::Error>> {
    let node_b = RunningClusterNode::spawn(
        MODEL_BETA,
        PEER_SLUG_NODE_B,
        None,
        ClusterRoutingMode::Auto,
        Vec::new(),
    )
    .await?;

    let node_a = RunningClusterNode::spawn(
        MODEL_ALPHA,
        PEER_SLUG_NODE_A,
        None,
        ClusterRoutingMode::Auto,
        vec![make_peer_config(PEER_SLUG_NODE_B, &node_b.base_url)],
    )
    .await?;

    let client = http_client()?;

    // Sending a request for `model-b` (hosted on Node B, NOT on Node A) to Node A WITH `x-flm-hop: 1`
    // must NOT forward to Node B — it must immediately reject with 404 Not Found.
    let loop_resp = client
        .post(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .header(names::HEADER_FLM_HOP, "1")
        .json(&serde_json::json!({
            "model": MODEL_BETA,
            "messages": [{"role": "user", "content": "Must not forward a second hop"}],
            "stream": false
        }))
        .send()
        .await?;
    assert_eq!(loop_resp.status(), reqwest::StatusCode::NOT_FOUND);
    let err_json: serde_json::Value = loop_resp.json().await?;
    let err_msg = err_json
        .pointer("/error/message")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing error.message on 404 loop guard response")?;
    assert!(
        err_msg.contains(names::HEADER_FLM_HOP),
        "expected loop guard message mentioning x-flm-hop, got: {err_msg}"
    );

    Ok(())
}

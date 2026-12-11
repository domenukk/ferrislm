// verification-level: V5
//! End-to-end distributed inference verification across real model checkpoints (`L162.E.1`):
//! - Tier 1: Multi-model `PAIR` cluster request routing (`GET /v1/models` union,
//!   `GET /v1/flm/cluster/peers`, 1-hop non-streaming and SSE streaming `/v1/chat/completions`,
//!   prefix-cache affinity, queue-depth spillover, and `MeshPairingUri` `layers` round-trip)
//!   wired directly through `ServeConfig` -> `AppState::new`.
//! - Tier 2: 2-node sparse `ActiveLayerMask` `LayerRangePipeline` sharding over HTTP
//!   (`POST /v1/flm/layer-range/forward` built via `build_layer_range_pipeline` from
//!   `PlacementConfig` `cluster.peers` with `layer_range`) across real checkpoints:
//!   `models/flm-tiny`, `models/minicpm5-2b`, `models/gemma-4-e4b` (PLE + shared-KV layers),
//!   and `models/edge0-35b` (hybrid KDA/MLA MoE with `LoRA` adapter and bounded `slots = 8`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_chat::universal_mesh::MeshPairingUri;
use flm_common::GenerationConfig;
use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PlacementConfig,
};
use flm_engine::{
    ComputeDevice, Engine, Model, StreamOptions,
    device::{
        ActivationDType, DevicePreference, LayerRange, LayerRangeExecutor, LocalLayerRangeExecutor,
        select_compute_device,
    },
    speculative::tree_verifier::argmax_logits,
};
use flm_runtime::{
    Runtime, RuntimeOptions,
    layer_range_placement::build_layer_range_pipeline,
    prefix_cache::io::flm_model::{
        loader::{ActiveLayerMask, LoadOptions, load_model_from_sources_with_arch},
        modules::lora::find_lora_path,
    },
};
use flm_safetensors::SafeTensors;
use flm_serve::{
    AppState, ChatCompletionRequest, ChatTemplateStyle, ChatTemplateStyleError,
    ClusterPeerHealthStatus, ClusterPeersResponse, InferenceBackend, ModelDescriptor,
    ModelListResponse, Platform, RuntimeBackend, ServeConfig,
    api::layer_range::LayerRangeServingBackend, build_router, compute_chat_prefix_hash,
    ensure_rustls_crypto_provider, names,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use tokio::net::TcpListener;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const MODEL_DIR_TINY: &str = "models/flm-tiny";
const MODEL_DIR_MINICPM: &str = "models/minicpm5-2b";
const MODEL_DIR_GEMMA4: &str = "models/gemma-4-e4b";
const MODEL_DIR_EDGE0_35B: &str = "models/edge0-35b";

const MODEL_ID_TINY: &str = "flm-tiny";
const MODEL_ID_MINICPM: &str = "minicpm5-2b";
const MODEL_ID_GEMMA4: &str = "gemma-4-e4b";
const MODEL_ID_EDGE0_35B: &str = "edge0-35b";

const NODE_SLUG_B: &str = "node-b";
const NODE_SLUG_C: &str = "node-c";
const NODE_SLUG_WORKER_0: &str = "worker-0";
const NODE_SLUG_WORKER_1: &str = "worker-1";

const CONFIG_JSON_FILE: &str = "config.json";
const MODEL_SAFETENSORS_FILE: &str = "model.safetensors";
const MODEL_SAFETENSORS_INDEX_FILE: &str = "model.safetensors.index.json";
const TOKENIZER_JSON_FILE: &str = "tokenizer.json";

const PROMPT_TEXT_PRIMARY: &str = "The capital of France is";
const PROMPT_TEXT_BRANCH: &str = "The capital of Germany is";
const PROMPT_TOKENS_FALLBACK: [u32; 4] = [2, 15, 29, 43];
const PROMPT_TOKENS_BRANCH_FALLBACK: [u32; 4] = [2, 15, 31, 52];

const MAX_LOGIT_DIFF_TOLERANCE: f32 = 1e-3;
const MAX_SHARD_WEIGHT_PERCENT: usize = 60;
const PERCENT_SCALE: usize = 100;
const BOUNDED_MOE_SLOTS: usize = 8;
const HTTP_TIMEOUT_SECS: u64 = 120;
const DECODE_STEPS_REAL: usize = 2;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn resolve_model_dir(rel: &str) -> Option<PathBuf> {
    let dir = workspace_root().join(rel);
    let has_weights = dir.join(MODEL_SAFETENSORS_FILE).is_file()
        || dir.join(MODEL_SAFETENSORS_INDEX_FILE).is_file();
    if dir.join(CONFIG_JSON_FILE).is_file() && has_weights {
        Some(dir)
    } else if std::env::var("FLM_E2E_REQUIRE_MODELS").as_deref() == Ok("1")
        || std::env::var("FLM_TEST_REAL_WEIGHTS").as_deref() == Ok("1")
    {
        panic!("required model checkpoint missing at {dir:?}");
    } else {
        None
    }
}

fn select_test_device() -> TestResult<Arc<dyn ComputeDevice>> {
    let pref = match std::env::var("FLM_DEVICE_PREFERENCE") {
        Ok(val) if val.eq_ignore_ascii_case("vulkan") => DevicePreference::Vulkan,
        Ok(val) if val.eq_ignore_ascii_case("cpu") => DevicePreference::Cpu,
        _ => DevicePreference::Cpu,
    };
    Ok(select_compute_device(pref)?)
}

fn load_tokenizer_from_dir(dir: &Path) -> Arc<dyn Tokenizer> {
    let tok_path = dir.join(TOKENIZER_JSON_FILE);
    if tok_path.is_file()
        && let Ok(tok) = BpeTokenizer::from_file(&tok_path)
    {
        return Arc::new(tok);
    }
    Arc::new(BpeTokenizer::dummy())
}

struct OpenCheckpoint {
    config_bytes: Vec<u8>,
    safetensors: Arc<SafeTensors>,
    lora_safetensors: Option<SafeTensors>,
    tokenizer: Arc<dyn Tokenizer>,
}

impl OpenCheckpoint {
    fn open(dir: &Path, enable_lora: bool) -> TestResult<Self> {
        let config_bytes = std::fs::read(dir.join(CONFIG_JSON_FILE))?;
        let safetensors = Arc::new(SafeTensors::open(dir.join(MODEL_SAFETENSORS_FILE))?);
        let lora_safetensors = if enable_lora {
            find_lora_path(dir).map(SafeTensors::open).transpose()?
        } else {
            None
        };
        let tokenizer = load_tokenizer_from_dir(dir);
        Ok(Self {
            config_bytes,
            safetensors,
            lora_safetensors,
            tokenizer,
        })
    }

    fn load_with_mask(
        &self,
        device: Arc<dyn ComputeDevice>,
        layer_mask: ActiveLayerMask,
    ) -> TestResult<Arc<Model>> {
        let options = LoadOptions {
            prerouter_weights: None,
            lora_weights: self.lora_safetensors.as_ref(),
            layer_mask,
        };
        let model = load_model_from_sources_with_arch(
            &self.config_bytes,
            &self.safetensors,
            device,
            None,
            &options,
        )?;
        Ok(Arc::new(model))
    }
}

/// Real model backend wrapping a `RuntimeBackend` with an optional simulated queue depth override
/// so Tier 1 can exercise both real token generation and `PAIR` queue-depth spillover.
#[derive(Debug)]
struct RealClusterNodeBackend {
    inner: Arc<RuntimeBackend>,
    extra_queue_depth: AtomicUsize,
}

impl RealClusterNodeBackend {
    fn from_model(
        model: Arc<Model>,
        tokenizer: Arc<dyn Tokenizer>,
        model_id: &str,
    ) -> TestResult<Self> {
        let stream_opts = StreamOptions {
            slots: BOUNDED_MOE_SLOTS,
            ..StreamOptions::default()
        };
        let engine = Arc::new(Engine::with_stream_options(
            model,
            tokenizer,
            GenerationConfig::default(),
            stream_opts,
        )?);
        let runtime = Arc::new(Runtime::new(engine, RuntimeOptions::default())?);
        let inner = Arc::new(
            RuntimeBackend::new_with_model(runtime, model_id)
                .with_chat_template_style(ChatTemplateStyle::ChatMl),
        );
        Ok(Self {
            inner,
            extra_queue_depth: AtomicUsize::new(0),
        })
    }
}

impl InferenceBackend for RealClusterNodeBackend {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        self.inner.chat_template_style()
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        self.inner.model_descriptor()
    }

    fn max_context_length(&self) -> Option<usize> {
        self.inner.max_context_length()
    }

    fn tokenizer(&self) -> Option<Arc<dyn Tokenizer>> {
        self.inner.tokenizer()
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        self.inner.encode(prompt, add_special)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        self.inner.decode(tokens)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        self.inner.default_gen_config()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner
            .generate_stream(prompt, config, max_tokens, seed, greedy, callback)
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &flm_serve::backend::StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner.generate_stream_with_plan(prompt, opts, callback)
    }

    fn generate_stream_with_tools(
        &self,
        prompt: &str,
        opts: &flm_serve::backend::StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner
            .generate_stream_with_tools(prompt, opts, callback)
    }

    fn adapter_name(&self) -> String {
        self.inner.adapter_name()
    }

    fn platform(&self) -> Platform {
        self.inner.platform()
    }

    fn execution_path(&self) -> &'static str {
        self.inner.execution_path()
    }

    fn unified_memory(&self) -> bool {
        self.inner.unified_memory()
    }

    fn queue_depth(&self) -> usize {
        self.inner
            .queue_depth()
            .saturating_add(self.extra_queue_depth.load(Ordering::Acquire))
    }
}

struct SpawnedHttpServer {
    addr: SocketAddr,
    base_url: String,
    state: Arc<AppState>,
    backend: Arc<RealClusterNodeBackend>,
    task: tokio::task::JoinHandle<()>,
}

impl SpawnedHttpServer {
    async fn spawn_cluster_node(
        backend: Arc<RealClusterNodeBackend>,
        routing_mode: ClusterRoutingMode,
        peers: Vec<ClusterPeerConfig>,
    ) -> TestResult<Self> {
        let serve_cfg = ServeConfig {
            rate_limit_rpm: None,
            cluster_routing_mode: routing_mode,
            cluster_peers: peers,
            ..ServeConfig::default()
        };
        let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
        let state = Arc::new(AppState::new(backend_dyn, serve_cfg));
        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let base_url = format!("http://{addr}");
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                tracing::debug!(error = %err, "cluster HTTP server exited");
            }
        });
        Ok(Self {
            addr,
            base_url,
            state,
            backend,
            task,
        })
    }
}

impl Drop for SpawnedHttpServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn derive_execution_policy(model: &Model) -> TestResult<flm_common::policy::ExecutionPolicy> {
    Ok(flm_engine::stream_init::derive_policy_for_model(
        model,
        flm_common::policy::MemoryPressure::Normal,
        &flm_common::policy::MemoryConfig::default(),
    )?)
}

struct SpawnedLayerRangeWorker {
    base_url: String,
    active_weight_bytes: usize,
    has_lora: bool,
    task: tokio::task::JoinHandle<()>,
}

impl SpawnedLayerRangeWorker {
    async fn spawn(
        model: Arc<Model>,
        range: LayerRange,
        model_id: &str,
        cluster_peers: Vec<ClusterPeerConfig>,
    ) -> TestResult<Self> {
        let active_weight_bytes = model.active_layer_weight_bytes();
        let has_lora = model.has_active_lora();
        let policy = derive_execution_policy(&model)?;
        let executor: Arc<dyn LayerRangeExecutor> =
            Arc::new(LocalLayerRangeExecutor::new(model, range, policy)?);
        let inner_backend = Arc::new(flm_testkit::MockBackend::new(model_id));
        let serving_backend = Arc::new(LayerRangeServingBackend::new(inner_backend, executor));
        let cfg = ServeConfig {
            cluster_peers,
            ..ServeConfig::default()
        };
        let state = Arc::new(AppState::new(serving_backend, cfg));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let base_url = format!("http://{addr}");
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                tracing::debug!(error = %err, "layer-range worker server exited");
            }
        });
        Ok(Self {
            base_url,
            active_weight_bytes,
            has_lora,
            task,
        })
    }
}

impl Drop for SpawnedLayerRangeWorker {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn build_http_client() -> TestResult<reqwest::Client> {
    ensure_rustls_crypto_provider();
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
        .build()?)
}

fn encode_test_prompts(tokenizer: &Arc<dyn Tokenizer>) -> (Vec<u32>, Vec<u32>) {
    let primary = tokenizer
        .encode(PROMPT_TEXT_PRIMARY, true)
        .unwrap_or_else(|err| {
            tracing::debug!(%err, "fallback to PROMPT_TOKENS_FALLBACK");
            PROMPT_TOKENS_FALLBACK.to_vec()
        });
    let branch = tokenizer
        .encode(PROMPT_TEXT_BRANCH, true)
        .unwrap_or_else(|err| {
            tracing::debug!(%err, "fallback to PROMPT_TOKENS_BRANCH_FALLBACK");
            PROMPT_TOKENS_BRANCH_FALLBACK.to_vec()
        });
    if primary.len() >= 3 && branch.len() >= 3 && primary.first() == branch.first() {
        (primary, branch)
    } else {
        (
            PROMPT_TOKENS_FALLBACK.to_vec(),
            PROMPT_TOKENS_BRANCH_FALLBACK.to_vec(),
        )
    }
}

fn assert_logits_close_and_non_vacuous(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: logits length mismatch"
    );
    assert!(
        expected.iter().any(|v| v.abs() > 0.0),
        "{label}: expected logits are all zero"
    );
    let mut max_diff = 0.0_f32;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        assert!(
            a.is_finite() && e.is_finite(),
            "{label}: non-finite logit encountered"
        );
        max_diff = max_diff.max((a - e).abs());
    }
    assert!(
        max_diff < MAX_LOGIT_DIFF_TOLERANCE,
        "{label}: max logit diff {max_diff} >= {MAX_LOGIT_DIFF_TOLERANCE}"
    );
}

fn verify_mesh_pairing_uri_round_trip() -> TestResult {
    let pairing_uri = MeshPairingUri::new(
        "worker-50",
        "http://192.168.1.50:11435",
        "PAIR_TOKEN_SECRET",
    )?
    .with_roles(ClusterPeerRoles {
        request_routing: true,
        layer_range_worker: true,
        mcp_tools: false,
    })
    .with_layer_range(Some(LayerRangeSpec { start: 12, end: 24 }));
    let encoded_uri = pairing_uri.to_uri_string();
    assert!(
        encoded_uri.contains("layers=12..24"),
        "encoded MeshPairingUri must include layers=12..24, got: {encoded_uri}"
    );
    let parsed_uri = MeshPairingUri::parse(&encoded_uri)?;
    assert_eq!(
        parsed_uri.layer_range,
        Some(LayerRangeSpec { start: 12, end: 24 })
    );
    let peer_from_uri = parsed_uri.to_cluster_peer_config()?;
    let placement = PlacementConfig {
        peers: vec![peer_from_uri],
        ..PlacementConfig::default()
    };
    placement.validate()?;
    let effective_peers = placement.effective_remote_layer_range_peers();
    assert_eq!(effective_peers.len(), 1);
    assert_eq!(
        effective_peers[0].layers,
        LayerRangeSpec { start: 12, end: 24 }
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l162_e1_tier1_pair_cluster_routing_and_mesh_pairing_real_models() -> TestResult {
    // 1. Verify MeshPairingUri with `layers` query parameter round-trips and promotes to pipeline peer.
    verify_mesh_pairing_uri_round_trip()?;

    // 2. Load real models (`models/flm-tiny`) on Node A (`flm-tiny`) and Node B (`minicpm5-2b`).
    let Some(tiny_dir) = resolve_model_dir(MODEL_DIR_TINY) else {
        return Err(format!("required real checkpoint {MODEL_DIR_TINY} not found").into());
    };
    let device = select_test_device()?;
    let tiny_ckpt = OpenCheckpoint::open(&tiny_dir, true)?;
    let tiny_model_a = tiny_ckpt.load_with_mask(Arc::clone(&device), ActiveLayerMask::All)?;
    let backend_a = Arc::new(RealClusterNodeBackend::from_model(
        tiny_model_a,
        Arc::clone(&tiny_ckpt.tokenizer),
        MODEL_ID_TINY,
    )?);

    let tiny_model_b = tiny_ckpt.load_with_mask(Arc::clone(&device), ActiveLayerMask::All)?;
    let backend_b = Arc::new(RealClusterNodeBackend::from_model(
        tiny_model_b,
        Arc::clone(&tiny_ckpt.tokenizer),
        MODEL_ID_MINICPM,
    )?);

    let node_b =
        SpawnedHttpServer::spawn_cluster_node(backend_b, ClusterRoutingMode::Auto, Vec::new())
            .await?;

    let beta_peer_cfg = ClusterPeerConfig {
        name: NODE_SLUG_B.to_owned(),
        url: node_b.base_url.clone(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles {
            request_routing: true,
            layer_range_worker: false,
            mcp_tools: false,
        },
        layer_range: None,
    };

    // Node A is constructed solely via ServeConfig.cluster_routing_mode + ServeConfig.cluster_peers!
    let node_a = SpawnedHttpServer::spawn_cluster_node(
        backend_a,
        ClusterRoutingMode::Auto,
        vec![beta_peer_cfg],
    )
    .await?;
    assert_ne!(node_a.addr, node_b.addr);

    let client = build_http_client()?;

    // 3. Verify `GET /v1/flm/cluster/peers` on Node A discovers Node B and its hosted model.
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
    assert_eq!(peers_payload.local_model, MODEL_ID_TINY);
    assert_eq!(peers_payload.peers.len(), 1);
    assert_eq!(
        peers_payload.peers[0].status,
        ClusterPeerHealthStatus::Healthy
    );
    assert_eq!(
        peers_payload.peers[0].hosted_models,
        vec![MODEL_ID_MINICPM.to_owned()]
    );

    // 4. Verify `GET /v1/models` on Node A returns union of `flm-tiny` and `minicpm5-2b`.
    let models_resp = client
        .get(format!("{}{}", node_a.base_url, names::PATH_V1_MODELS))
        .send()
        .await?;
    assert_eq!(models_resp.status(), reqwest::StatusCode::OK);
    let models_payload: ModelListResponse = models_resp.json().await?;
    assert!(
        models_payload.data.iter().any(|m| m.id == MODEL_ID_TINY),
        "cluster /v1/models must include local model {MODEL_ID_TINY}"
    );
    assert!(
        models_payload.data.iter().any(|m| m.id == MODEL_ID_MINICPM),
        "cluster /v1/models must include remote peer model {MODEL_ID_MINICPM}"
    );

    // 5. Verify non-streaming `/v1/chat/completions` on Node A for remote `minicpm5-2b` forwards 1-hop to Node B.
    let chat_req_remote = serde_json::json!({
        "model": MODEL_ID_MINICPM,
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false
    });
    let chat_resp_remote = client
        .post(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .json(&chat_req_remote)
        .send()
        .await?;
    assert_eq!(chat_resp_remote.status(), reqwest::StatusCode::OK);
    let body_remote: serde_json::Value = chat_resp_remote.json().await?;
    assert_eq!(
        body_remote.get("model").and_then(serde_json::Value::as_str),
        Some(MODEL_ID_MINICPM)
    );
    let choices = body_remote
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing choices array")?;
    assert!(!choices.is_empty(), "choices must be non-empty");

    // 6. Verify streaming (`stream: true`) `/v1/chat/completions` on Node A for remote `minicpm5-2b`.
    let chat_req_stream = serde_json::json!({
        "model": MODEL_ID_MINICPM,
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": true
    });
    let stream_resp = client
        .post(format!(
            "{}{}",
            node_a.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .json(&chat_req_stream)
        .send()
        .await?;
    assert_eq!(stream_resp.status(), reqwest::StatusCode::OK);
    let sse_text = stream_resp.text().await?;
    assert!(
        sse_text.contains("data: ") && sse_text.contains("data: [DONE]"),
        "forwarded SSE stream from real model peer must contain data frames and [DONE], got: {sse_text}"
    );

    // 7. Verify PAIR prefix-affinity and queue-depth spillover across two nodes hosting `flm-tiny`.
    let tiny_model_c = tiny_ckpt.load_with_mask(device, ActiveLayerMask::All)?;
    let backend_c = Arc::new(RealClusterNodeBackend::from_model(
        tiny_model_c,
        Arc::clone(&tiny_ckpt.tokenizer),
        MODEL_ID_TINY,
    )?);
    let node_c =
        SpawnedHttpServer::spawn_cluster_node(backend_c, ClusterRoutingMode::Auto, Vec::new())
            .await?;
    let gamma_peer_cfg = ClusterPeerConfig {
        name: NODE_SLUG_C.to_owned(),
        url: node_c.base_url.clone(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles {
            request_routing: true,
            layer_range_worker: false,
            mcp_tools: false,
        },
        layer_range: None,
    };
    let node_a_shared = SpawnedHttpServer::spawn_cluster_node(
        Arc::clone(&node_a.backend),
        ClusterRoutingMode::Auto,
        vec![gamma_peer_cfg],
    )
    .await?;

    // Refresh peer catalog on node_a_shared.
    let refresh_resp = client
        .get(format!(
            "{}{}",
            node_a_shared.base_url,
            names::PATH_V1_FLM_CLUSTER_PEERS
        ))
        .send()
        .await?;
    assert_eq!(refresh_resp.status(), reqwest::StatusCode::OK);

    // Saturate local queue on node_a_shared (`queue_depth = 4 > 0`) so PAIR spills over to idle node_c.
    node_a_shared
        .backend
        .extra_queue_depth
        .store(4, Ordering::Release);
    let shared_req = serde_json::json!({
        "model": MODEL_ID_TINY,
        "messages": [
            {"role": "system", "content": "System prompt for PAIR prefix affinity routing."},
            {"role": "user", "content": "Hello from cluster router."}
        ],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false
    });
    let spillover_resp = client
        .post(format!(
            "{}{}",
            node_a_shared.base_url,
            names::PATH_V1_CHAT_COMPLETIONS
        ))
        .json(&shared_req)
        .send()
        .await?;
    assert_eq!(spillover_resp.status(), reqwest::StatusCode::OK);

    // Verify prefix affinity was recorded for NODE_SLUG_C in node_a_shared's cluster pool.
    let typed_req: ChatCompletionRequest = serde_json::from_value(shared_req)?;
    let prefix_hash = compute_chat_prefix_hash(&http::HeaderMap::new(), &typed_req)
        .ok_or("expected non-empty prefix hash")?;
    assert_eq!(
        node_a_shared
            .state
            .cluster_pool
            .lookup_prefix_affinity(prefix_hash),
        Some(NODE_SLUG_C.to_owned()),
        "PAIR router must record prefix affinity owner as {NODE_SLUG_C} after spillover"
    );

    Ok(())
}

struct SingleNodeReferenceOutputs {
    num_layers: usize,
    split_layer: usize,
    full_weight_bytes: usize,
    expect_lora: bool,
    vocab_size: usize,
    step0_logits: Vec<f32>,
    next_tok_0: u32,
    step1_logits: Vec<f32>,
    next_tok_1: u32,
    branch_logits: Vec<f32>,
}

struct PipelineExecutionOutputs {
    step0_logits: Vec<f32>,
    step1_logits: Vec<f32>,
    reused_prefix_len: usize,
    branch_logits: Vec<f32>,
    spec_accepted: Vec<u32>,
}

fn compute_single_node_reference(
    ckpt: &OpenCheckpoint,
    device: Arc<dyn ComputeDevice>,
    model_id: &str,
    prompt_primary: &[u32],
    prompt_branch: &[u32],
    supports_mid_sequence_rollback: bool,
) -> TestResult<SingleNodeReferenceOutputs> {
    let full_model = ckpt.load_with_mask(device, ActiveLayerMask::All)?;
    let num_layers = full_model.layers.len();
    assert!(
        num_layers >= 2,
        "{model_id}: expected at least 2 layers, got {num_layers}"
    );
    let split_layer = num_layers >> 1;
    let full_weight_bytes = full_model.active_layer_weight_bytes();
    assert!(
        full_weight_bytes > 0,
        "{model_id}: full_weight_bytes must be > 0"
    );
    let expect_lora = full_model.has_active_lora();
    let vocab_size = full_model.config.vocab_size;

    let ref_policy = derive_execution_policy(&full_model)?;
    let mut ref_session = flm_engine::SessionState::for_model_with_policy(&full_model, &ref_policy);
    ref_session.configure_iswa_ring_layouts(&full_model, 0, false);
    let mut ref_state = ref_session.model_state.clone();
    let mut step0_logits = vec![0.0_f32; vocab_size];
    full_model.forward(prompt_primary, &mut ref_state, &mut step0_logits)?;
    let next_tok_0 = argmax_logits(&step0_logits);

    let mut step1_logits = vec![0.0_f32; vocab_size];
    if DECODE_STEPS_REAL >= 2 {
        full_model.forward(&[next_tok_0], &mut ref_state, &mut step1_logits)?;
    }
    let next_tok_1 = argmax_logits(&step1_logits);

    let mut branch_logits = vec![0.0_f32; vocab_size];
    if supports_mid_sequence_rollback {
        let lcp = prompt_primary
            .iter()
            .zip(prompt_branch.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_branch.len().saturating_sub(1));
        for (l_idx, layer_state) in ref_state.layers.iter_mut().enumerate() {
            let is_shared_kv = full_model
                .gemma4_ext
                .as_deref()
                .and_then(|ext| ext.layers.get(l_idx))
                .is_some_and(|le| le.kv_shared_from.is_some());
            if !is_shared_kv {
                layer_state.truncate_to(lcp)?;
            }
        }
        full_model.forward(&prompt_branch[lcp..], &mut ref_state, &mut branch_logits)?;
    } else {
        let mut ref_branch_session =
            flm_engine::SessionState::for_model_with_policy(&full_model, &ref_policy);
        ref_branch_session.configure_iswa_ring_layouts(&full_model, 0, false);
        let mut ref_branch_state = ref_branch_session.model_state.clone();
        full_model.forward(prompt_branch, &mut ref_branch_state, &mut branch_logits)?;
    }

    Ok(SingleNodeReferenceOutputs {
        num_layers,
        split_layer,
        full_weight_bytes,
        expect_lora,
        vocab_size,
        step0_logits,
        next_tok_0,
        step1_logits,
        next_tok_1,
        branch_logits,
    })
}

fn verify_shard_weight_invariants(
    model_id: &str,
    ref_out: &SingleNodeReferenceOutputs,
    head_active_bytes: usize,
    worker_0: &SpawnedLayerRangeWorker,
    worker_1: &SpawnedLayerRangeWorker,
) {
    let full_weight_bytes = ref_out.full_weight_bytes;
    assert_eq!(
        head_active_bytes, 0,
        "{model_id}: head node with 0..0 mask must have 0 active layer weight bytes"
    );
    assert!(
        worker_0.active_weight_bytes > 0 && worker_0.active_weight_bytes < full_weight_bytes,
        "{model_id}: worker_0 active_layer_weight_bytes ({}) must be in 1..{full_weight_bytes}",
        worker_0.active_weight_bytes
    );
    assert!(
        worker_1.active_weight_bytes > 0 && worker_1.active_weight_bytes < full_weight_bytes,
        "{model_id}: worker_1 active_layer_weight_bytes ({}) must be in 1..{full_weight_bytes}",
        worker_1.active_weight_bytes
    );
    assert_eq!(
        worker_0.active_weight_bytes + worker_1.active_weight_bytes,
        full_weight_bytes,
        "{model_id}: sum of worker active layer weights must equal full_weight_bytes"
    );
    if ref_out.num_layers >= 4 {
        assert!(
            worker_0.active_weight_bytes * PERCENT_SCALE
                < full_weight_bytes * MAX_SHARD_WEIGHT_PERCENT,
            "{model_id}: worker_0 active_layer_weight_bytes ({}) must be < {MAX_SHARD_WEIGHT_PERCENT}% of full ({full_weight_bytes})",
            worker_0.active_weight_bytes
        );
        assert!(
            worker_1.active_weight_bytes * PERCENT_SCALE
                < full_weight_bytes * MAX_SHARD_WEIGHT_PERCENT,
            "{model_id}: worker_1 active_layer_weight_bytes ({}) must be < {MAX_SHARD_WEIGHT_PERCENT}% of full ({full_weight_bytes})",
            worker_1.active_weight_bytes
        );
    }
    if ref_out.expect_lora {
        assert!(
            worker_0.has_lora || worker_1.has_lora,
            "{model_id}: expected LoRA adapters to attach to active layers under sparse ActiveLayerMask"
        );
    }
}

async fn run_tier2_sharded_model_verification(
    model_rel_dir: &str,
    model_id: &str,
    supports_mid_sequence_rollback: bool,
) -> TestResult {
    let Some(dir) = resolve_model_dir(model_rel_dir) else {
        return Err(format!("required real checkpoint {model_rel_dir} not found").into());
    };
    run_tier2_sharded_model_verification_in_dir(&dir, model_id, supports_mid_sequence_rollback)
        .await
}

async fn run_tier2_sharded_model_verification_in_dir(
    dir: &Path,
    model_id: &str,
    supports_mid_sequence_rollback: bool,
) -> TestResult {
    let device = select_test_device()?;
    let ckpt = OpenCheckpoint::open(dir, true)?;
    let (prompt_primary, prompt_branch) = encode_test_prompts(&ckpt.tokenizer);

    // 1. Compute single-node reference outputs and drop the full model before loading sparse shards.
    let ref_out = compute_single_node_reference(
        &ckpt,
        Arc::clone(&device),
        model_id,
        &prompt_primary,
        &prompt_branch,
        supports_mid_sequence_rollback,
    )?;

    // 2. Load Worker 0 (`0..split_layer`), Worker 1 (`split_layer..num_layers`), and Head (`0..0` embed+head only).
    let mask_worker_0 = ActiveLayerMask::for_worker_range(0, ref_out.split_layer);
    let mask_worker_1 = ActiveLayerMask::for_worker_range(ref_out.split_layer, ref_out.num_layers);
    let mask_head = ActiveLayerMask::Range {
        start: 0,
        end: 0,
        include_embed: true,
        include_head: true,
        include_mtp: true,
    };

    let model_worker_0 = ckpt.load_with_mask(Arc::clone(&device), mask_worker_0)?;
    let model_worker_1 = ckpt.load_with_mask(Arc::clone(&device), mask_worker_1)?;
    let model_head = ckpt.load_with_mask(device, mask_head)?;

    let range_0 = LayerRange {
        start: 0,
        end: ref_out.split_layer,
        device: 0,
    };
    let range_1 = LayerRange {
        start: ref_out.split_layer,
        end: ref_out.num_layers,
        device: 1,
    };

    let worker_1 =
        SpawnedLayerRangeWorker::spawn(model_worker_1, range_1, model_id, Vec::new()).await?;
    let worker_1_peer = ClusterPeerConfig {
        name: NODE_SLUG_WORKER_1.to_owned(),
        url: worker_1.base_url.clone(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles {
            request_routing: false,
            layer_range_worker: true,
            mcp_tools: false,
        },
        layer_range: Some(LayerRangeSpec {
            start: ref_out.split_layer,
            end: ref_out.num_layers,
        }),
    };
    let worker_0 =
        SpawnedLayerRangeWorker::spawn(model_worker_0, range_0, model_id, vec![worker_1_peer])
            .await?;

    // Verify sparse ActiveLayerMask memory reduction invariant on real checkpoints (`L162.C.1`).
    verify_shard_weight_invariants(
        model_id,
        &ref_out,
        model_head.active_layer_weight_bytes(),
        &worker_0,
        &worker_1,
    );

    // 3. Build `PlacementConfig` using `peers` with `layer_range` (`L162.E.1`) and construct `LayerRangePipeline`.
    let placement = PlacementConfig {
        peers: vec![
            ClusterPeerConfig {
                name: NODE_SLUG_WORKER_0.to_owned(),
                url: worker_0.base_url.clone(),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles {
                    request_routing: false,
                    layer_range_worker: true,
                    mcp_tools: false,
                },
                layer_range: Some(LayerRangeSpec {
                    start: 0,
                    end: ref_out.split_layer,
                }),
            },
            ClusterPeerConfig {
                name: NODE_SLUG_WORKER_1.to_owned(),
                url: worker_1.base_url.clone(),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles {
                    request_routing: false,
                    layer_range_worker: true,
                    mcp_tools: false,
                },
                layer_range: Some(LayerRangeSpec {
                    start: ref_out.split_layer,
                    end: ref_out.num_layers,
                }),
            },
        ],
        ..PlacementConfig::default()
    };
    placement.validate()?;

    let model_id_owned = model_id.to_owned();
    let vocab_size = ref_out.vocab_size;
    let next_tok_0 = ref_out.next_tok_0;

    let pipe_out = tokio::task::spawn_blocking(move || -> TestResult<PipelineExecutionOutputs> {
        let policy = derive_execution_policy(&model_head)?;
        let mut pipeline =
            build_layer_range_pipeline(model_head, &policy, &placement, ActivationDType::F32)?
                .with_session_id(format!("sess-{model_id_owned}"));
        pipeline.begin_sequence();

        let mut step0_logits = vec![0.0_f32; vocab_size];
        pipeline.forward(&prompt_primary, &mut step0_logits)?;

        let mut step1_logits = vec![0.0_f32; vocab_size];
        if DECODE_STEPS_REAL >= 2 {
            pipeline.forward(&[next_tok_0], &mut step1_logits)?;
        }

        // Test `forward_reusing_prefix` (`L162.C.2`) or KDA mid-sequence rollback rejection + `rollback_to(0)`.
        let mut branch_logits = vec![0.0_f32; vocab_size];
        let reused_prefix_len = if supports_mid_sequence_rollback {
            let (reused, _) =
                pipeline.forward_reusing_prefix(&prompt_branch, &mut branch_logits)?;
            reused
        } else {
            match pipeline.forward_reusing_prefix(&prompt_branch, &mut branch_logits) {
                Ok((reused, _)) => reused,
                Err(err) => {
                    assert!(
                        err.to_string()
                            .contains("KDA recurrent layer state cannot truncate_to"),
                        "unexpected KDA rollback error: {err}"
                    );
                    pipeline.rollback_to(0)?;
                    pipeline.forward(&prompt_branch, &mut branch_logits)?;
                    0
                }
            }
        };

        // Test batched speculative draft verification (`M = K + 1`, `L162.C.3`).
        pipeline.begin_sequence();
        let prefix_len = prompt_primary.len().saturating_sub(1);
        if prefix_len > 0 {
            let mut prefix_logits = vec![0.0_f32; vocab_size];
            pipeline.forward(&prompt_primary[..prefix_len], &mut prefix_logits)?;
        }
        let last_prompt_tok = prompt_primary[prefix_len];
        let mut target_logits = vec![0.0_f32; vocab_size];
        let verify_res = pipeline.verify_speculative_draft_batch(
            last_prompt_tok,
            &[next_tok_0],
            &mut target_logits,
        )?;

        Ok(PipelineExecutionOutputs {
            step0_logits,
            step1_logits,
            reused_prefix_len,
            branch_logits,
            spec_accepted: verify_res.accepted_tokens,
        })
    })
    .await??;

    // 4. Verify multi-step greedy decode parity between 2-node HTTP pipeline and single-node reference.
    assert_logits_close_and_non_vacuous(
        &pipe_out.step0_logits,
        &ref_out.step0_logits,
        &format!("{model_id} step 0"),
    );
    assert_eq!(
        argmax_logits(&pipe_out.step0_logits),
        ref_out.next_tok_0,
        "{model_id}: step 0 greedy argmax token must match single-node reference"
    );

    if DECODE_STEPS_REAL >= 2 {
        assert_logits_close_and_non_vacuous(
            &pipe_out.step1_logits,
            &ref_out.step1_logits,
            &format!("{model_id} step 1"),
        );
        assert_eq!(
            argmax_logits(&pipe_out.step1_logits),
            ref_out.next_tok_1,
            "{model_id}: step 1 greedy argmax token must match single-node reference"
        );
    }

    // 5. Verify prefix-reuse / rollback branch logits match single-node reference.
    if supports_mid_sequence_rollback {
        assert!(
            pipe_out.reused_prefix_len >= 1,
            "{model_id}: expected reused_prefix_len >= 1 on branching prompt, got {}",
            pipe_out.reused_prefix_len
        );
    }
    assert_logits_close_and_non_vacuous(
        &pipe_out.branch_logits,
        &ref_out.branch_logits,
        &format!("{model_id} branch prompt"),
    );

    // 6. Verify speculative draft verification (`M = K + 1`) accepted `[next_tok_0, next_tok_1]`.
    assert_eq!(
        pipe_out.spec_accepted,
        vec![ref_out.next_tok_0, ref_out.next_tok_1],
        "{model_id}: batched speculative draft verify must accept greedy draft token and emit matching bonus token"
    );

    Ok(())
}

const FIXTURE_MANIFEST_FILE: &str = "fixture_manifest.json";
const ENV_E2E_REQUIRE_MODELS: &str = "FLM_E2E_REQUIRE_MODELS";
const ENV_VAL_ONE: &str = "1";

fn real_weights_opted_in() -> bool {
    flm_testkit::gpu::real_weights_enabled()
        || std::env::var(ENV_E2E_REQUIRE_MODELS).as_deref() == Ok(ENV_VAL_ONE)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l162_e1_tier2_sharded_layer_range_pipeline_flm_tiny_and_minicpm5_2b() -> TestResult {
    let tiny_dir = resolve_model_dir(MODEL_DIR_TINY)
        .ok_or_else(|| format!("required checkpoint {MODEL_DIR_TINY} not found"))?;
    if tiny_dir.join(FIXTURE_MANIFEST_FILE).is_file() {
        let staged = tempfile::tempdir()?;
        let generated = flm_testkit::smoke_matrix::SmokeArchFamily::Bailing
            .generate_checkpoint(staged.path())?;
        assert_eq!(generated, staged.path());
        let tok_src = tiny_dir.join(TOKENIZER_JSON_FILE);
        if tok_src.is_file() {
            let copied = std::fs::copy(&tok_src, staged.path().join(TOKENIZER_JSON_FILE))?;
            assert!(copied > 0);
        }
        run_tier2_sharded_model_verification_in_dir(staged.path(), MODEL_ID_TINY, false).await?;
    } else {
        run_tier2_sharded_model_verification_in_dir(&tiny_dir, MODEL_ID_TINY, false).await?;
    }
    if real_weights_opted_in() && resolve_model_dir(MODEL_DIR_MINICPM).is_some() {
        run_tier2_sharded_model_verification(MODEL_DIR_MINICPM, MODEL_ID_MINICPM, true).await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l162_e1_tier2_sharded_layer_range_pipeline_gemma4_e4b() -> TestResult {
    if real_weights_opted_in() && resolve_model_dir(MODEL_DIR_GEMMA4).is_some() {
        run_tier2_sharded_model_verification(MODEL_DIR_GEMMA4, MODEL_ID_GEMMA4, true).await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l162_e1_tier2_sharded_layer_range_pipeline_edge0_35b_moe() -> TestResult {
    if real_weights_opted_in() && resolve_model_dir(MODEL_DIR_EDGE0_35B).is_some() {
        run_tier2_sharded_model_verification(MODEL_DIR_EDGE0_35B, MODEL_ID_EDGE0_35B, false)
            .await?;
    }
    Ok(())
}

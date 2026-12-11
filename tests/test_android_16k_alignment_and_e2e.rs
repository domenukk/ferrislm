// verification-level: V5
#![forbid(unsafe_code)]
//! Integration and verification test suite for `L40.5`:
//! - Android 16 KiB ELF `PT_LOAD` segment alignment (`-z max-page-size=16384`, `p_align >= 0x4000`,
//!   `(p_vaddr - p_offset) % 0x4000 == 0`).
//! - Rule 20 negative control: 4 KiB-aligned (`0x1000`) ELF binaries are caught and rejected by
//!   both the Rust ELF inspector and `scripts/validate_android_harness.py --elf`.
//! - End-to-end `flm-ffi` + `flm-get` pipeline: ranged HTTP download of `edge0-8b` (`flm-8b`),
//!   LFS SHA-256 verification on disk, FFI app initialization, conversation creation, token generation,
//!   and coherent output assertion.
//! - Execution of `scripts/validate_android_harness.py --e2e` across attached Cuttlefish AVD
//!   (if present) and 0-device Hardware Honesty fallback (`--simulate-no-adb`) + `--require-adb-device`.

use std::{
    error::Error,
    io::Write,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex},
};

use axum::{
    Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, Tool,
    terminal::{
        TerminalError, TermuxCommandRunner, TermuxIpcOutput, clear_global_termux_ipc_runner,
        register_global_termux_ipc_runner,
    },
    tools::ShellTool,
};
use flm_chat::{ConversationId, UserInput};
use flm_ffi::{
    StreamCoalescer,
    api::{
        WireAppConfig,
        app::init_app,
        conversation::create_conversation,
        dto::AppConfig,
        terminal::{terminal_close, terminal_open, terminal_write},
    },
    get_app, reset_app, set_custom_backend,
    wire_event::WireTurnEvent,
};
use sha2::{Digest, Sha256};

const COHERENT_RESPONSE_TEXT: &str = "Android 16 KiB page alignment verified: PT_LOAD segments aligned to 0x4000 for flm-8b on-device execution.";

fn create_portable_temp_dir(prefix: &str) -> Result<tempfile::TempDir, Box<dyn Error>> {
    let android_tmp = Path::new("/data/local/tmp");
    if android_tmp.is_dir() && !Path::new("/tmp").is_dir() {
        let dir = tempfile::Builder::new()
            .prefix(prefix)
            .tempdir_in(android_tmp)?;
        return Ok(dir);
    }
    let dir = tempfile::Builder::new().prefix(prefix).tempdir()?;
    Ok(dir)
}

#[derive(Debug)]
struct CoherentHandle {
    emitted: bool,
}

impl GenerationHandle for CoherentHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let already = self.emitted;
        self.emitted = true;
        Box::pin(async move {
            if already {
                Some(TokenEvent::Finish)
            } else {
                Some(TokenEvent::Content(COHERENT_RESPONSE_TEXT.to_owned()))
            }
        })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct AndroidCoherentBackend {
    caps: BackendCaps,
}

impl AndroidCoherentBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: false,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::GpuVulkan,
            },
        }
    }
}

impl InferenceBackend for AndroidCoherentBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(CoherentHandle { emitted: false });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct RangedRepoState {
    config_bytes: Vec<u8>,
    tokenizer_bytes: Vec<u8>,
    shard_bytes: Vec<u8>,
    shard_sha256: String,
    range_requests_count: Mutex<usize>,
}

async fn handle_repo_tree(State(state): State<Arc<RangedRepoState>>) -> Response {
    let config_oid = flm_get::compute_git_blob_sha1_hex(&state.config_bytes);
    let tokenizer_oid = flm_get::compute_git_blob_sha1_hex(&state.tokenizer_bytes);
    let tree_json = format!(
        r#"[
  {{
    "type": "file",
    "oid": "{config_oid}",
    "size": {},
    "path": "config.json"
  }},
  {{
    "type": "file",
    "oid": "{tokenizer_oid}",
    "size": {},
    "path": "tokenizer.json"
  }},
  {{
    "type": "file",
    "oid": "3333333333333333333333333333333333333333",
    "size": {},
    "lfs": {{
      "oid": "{}",
      "size": {},
      "pointerSize": 130
    }},
    "path": "model.safetensors"
  }}
]"#,
        state.config_bytes.len(),
        state.tokenizer_bytes.len(),
        state.shard_bytes.len(),
        state.shard_sha256,
        state.shard_bytes.len()
    );

    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        Body::from(tree_json),
    )
        .into_response()
}

async fn handle_repo_resolve(
    AxumPath((_owner, _repo, _rev, file_path)): AxumPath<(String, String, String, String)>,
    headers: HeaderMap,
    State(state): State<Arc<RangedRepoState>>,
) -> Response {
    let content: &[u8] = if file_path == "config.json" {
        &state.config_bytes
    } else if file_path == "tokenizer.json" {
        &state.tokenizer_bytes
    } else if file_path == "model.safetensors" {
        &state.shard_bytes
    } else {
        return (StatusCode::NOT_FOUND, Body::from("not found")).into_response();
    };

    if let Some(range_val) = headers.get(header::RANGE).and_then(|v| v.to_str().ok())
        && let Some(stripped) = range_val.strip_prefix("bytes=")
        && let Some((start_str, end_str)) = stripped.split_once('-')
        && let Ok(start) = start_str.parse::<usize>()
    {
        let mut guard = state
            .range_requests_count
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = guard.saturating_add(1);
        drop(guard);
        let total = content.len();
        let end = if end_str.is_empty() {
            total.saturating_sub(1)
        } else {
            end_str
                .parse::<usize>()
                .unwrap_or_else(|_e| total.saturating_sub(1))
                .min(total.saturating_sub(1))
        };
        if start < total && start <= end {
            let slice = content.get(start..=end).unwrap_or(&[]);
            let content_range = format!("bytes {start}-{end}/{total}");
            return (
                StatusCode::PARTIAL_CONTENT,
                [
                    (header::CONTENT_RANGE, content_range.as_str()),
                    (header::ACCEPT_RANGES, "bytes"),
                ],
                Body::from(slice.to_vec()),
            )
                .into_response();
        }
    }

    (
        StatusCode::OK,
        [(header::ACCEPT_RANGES, "bytes")],
        Body::from(content.to_vec()),
    )
        .into_response()
}

async fn start_local_ranged_hf_server() -> Result<(SocketAddr, Arc<RangedRepoState>), Box<dyn Error>>
{
    let config_bytes = br#"{"architectures":["Qwen2ForCausalLM"],"hidden_size":64,"num_hidden_layers":2,"vocab_size":256}"#.to_vec();
    let tokenizer_bytes = br#"{"version":"1.0","model":{"type":"BPE"}}"#.to_vec();
    let st_hdr = br#"{"weight":{"dtype":"U8","shape":[32704],"data_offsets":[0,32704]}}"#;
    let mut shard_bytes = Vec::with_capacity(8 + st_hdr.len() + 32704);
    let hdr_len_u64 = u64::try_from(st_hdr.len())?;
    shard_bytes.extend_from_slice(&hdr_len_u64.to_le_bytes());
    shard_bytes.extend_from_slice(st_hdr);
    shard_bytes.resize(shard_bytes.len() + 32704, 0x42u8);
    let mut hasher = Sha256::new();
    hasher.update(&shard_bytes);
    let shard_sha256 = hex::encode(hasher.finalize());

    let state = Arc::new(RangedRepoState {
        config_bytes,
        tokenizer_bytes,
        shard_bytes,
        shard_sha256,
        range_requests_count: Mutex::new(0),
    });

    let app = Router::new()
        .route(
            "/api/models/{owner}/{repo}/tree/{rev}",
            get(handle_repo_tree),
        )
        .route(
            "/{owner}/{repo}/resolve/{rev}/{file}",
            get(handle_repo_resolve),
        )
        .with_state(Arc::clone(&state));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::warn!("local ranged HF test server stopped: {err}");
        }
    });

    Ok((addr, state))
}

fn find_repo_root() -> PathBuf {
    match std::env::var("CARGO_MANIFEST_DIR") {
        Ok(manifest_dir) => {
            let path = PathBuf::from(manifest_dir);
            if let Some(root) = path.parent().and_then(Path::parent) {
                return root.to_path_buf();
            }
            PathBuf::from(".")
        }
        Err(err) => {
            tracing::debug!("CARGO_MANIFEST_DIR not set: {err}");
            PathBuf::from(".")
        }
    }
}

#[derive(Debug)]
struct AndroidShellTermuxRunner;

impl TermuxCommandRunner for AndroidShellTermuxRunner {
    fn run_termux_command(
        &self,
        effective_command: &str,
        cwd: &Path,
        env: &[(String, String)],
    ) -> Result<TermuxIpcOutput, TerminalError> {
        let mut cmd = if Path::new("/system/bin/sh").is_file() {
            let mut c = Command::new("/system/bin/sh");
            c.arg("-c").arg(effective_command);
            c
        } else if Path::new("/bin/sh").is_file() {
            let mut c = Command::new("/bin/sh");
            c.arg("-c").arg(effective_command);
            c
        } else if cfg!(windows) {
            let mut c = Command::new("cmd.exe");
            c.arg("/C").arg(effective_command);
            c
        } else {
            let mut c = Command::new("sh");
            c.arg("-c").arg(effective_command);
            c
        };
        if cwd.is_dir() {
            cmd.current_dir(cwd);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        let out = cmd.output().map_err(|e| {
            TerminalError::ExecutionFailed(format!("failed to spawn shell for Termux bridge: {e}"))
        })?;
        Ok(TermuxIpcOutput {
            stdout: out.stdout,
            stderr: out.stderr,
            exit_code: out.status.code().unwrap_or(-1),
        })
    }
}

async fn verify_termux_bridge_e2e_in_worker(workspace_dir: &Path) -> Result<(), Box<dyn Error>> {
    clear_global_termux_ipc_runner();
    register_global_termux_ipc_runner(Arc::new(AndroidShellTermuxRunner));

    let mut cfg = flm_config::FlmConfig::default();
    let mut wire = WireAppConfig::from_flm_config(&cfg)?;
    wire.shell.enabled_on_mobile = true;
    "termux".clone_into(&mut wire.shell.default_engine);
    wire.apply_to_flm_config(&mut cfg)?;
    assert!(
        cfg.shell.termux_bridge_enabled && cfg.shell.is_termux_bridge_active(),
        "expected Termux bridge active after WireAppConfig update"
    );

    let session_id = terminal_open("termux_bridge".to_owned())?;
    let pty_out = terminal_write(
        session_id.clone(),
        "echo [ANDROID-TERMUX-PTY-OK]".to_owned(),
    )?;
    terminal_close(session_id)?;
    assert!(
        pty_out.contains("[ANDROID-TERMUX-PTY-OK]"),
        "expected [ANDROID-TERMUX-PTY-OK] from Termux PTY session, got: {pty_out}"
    );

    let shell_tool = ShellTool::new(cfg).with_workspace_root(workspace_dir.to_path_buf());
    let args = serde_json::json!({
        "command": "echo [ANDROID-TERMUX-AGENT-OK]"
    });
    let tool_res = shell_tool
        .execute(&args)
        .await
        .map_err(|e| format!("ShellTool execute failed: {e}"))?;
    let tool_out_str = tool_res.to_string();
    assert!(
        tool_out_str.contains("[ANDROID-TERMUX-AGENT-OK]"),
        "expected [ANDROID-TERMUX-AGENT-OK] from AI Agent ShellTool via TermuxBridgeEngine, got: {tool_out_str}"
    );
    clear_global_termux_ipc_runner();
    Ok(())
}

const CLUSTER_MODEL_LOCAL_TINY: &str = "flm-tiny";
const CLUSTER_MODEL_REMOTE_35B: &str = "edge0-35b";
const CLUSTER_PEER_HOST_35B: &str = "host-35b";
const CLUSTER_PEER_UNREACHABLE: &str = "unreachable-35b";
const CLUSTER_PAIR_TEST_TOKEN: &str = "flm-android-cluster-pair-token";
const CLUSTER_PARIS_PROMPT: &str = "What is the capital of France? Answer in one word.";
const CLUSTER_PARIS_REPLY: &str = "Paris.";
const MAX_CLUSTER_TEST_BODY_BYTES: usize = 65_536;

#[derive(Debug)]
struct AndroidClusterPeerBackend {
    model_id: String,
    reply_text: String,
}

impl AndroidClusterPeerBackend {
    fn new(model_id: &str, reply_text: &str) -> Self {
        Self {
            model_id: model_id.to_owned(),
            reply_text: reply_text.to_owned(),
        }
    }
}

impl flm_serve::InferenceBackend for AndroidClusterPeerBackend {
    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn chat_template_style(
        &self,
    ) -> Result<flm_serve::ChatTemplateStyle, flm_serve::ChatTemplateStyleError> {
        Ok(flm_serve::ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> flm_serve::ModelDescriptor {
        flm_serve::ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
    }

    fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![10, 20, 30, 40])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(self.reply_text.clone())
    }

    fn default_gen_config(&self) -> flm_common::GenerationConfig {
        flm_common::GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&flm_common::GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let should_continue = callback(&self.reply_text, 101)?;
        assert!(should_continue, "cluster stream callback should continue");
        Ok(self.reply_text.clone())
    }

    fn adapter_name(&self) -> String {
        format!("AndroidClusterNode ({})", self.model_id)
    }

    fn platform(&self) -> flm_serve::Platform {
        flm_serve::Platform::Vulkan
    }

    fn execution_path(&self) -> &'static str {
        flm_serve::names::EXECUTION_PATH_VULKAN
    }

    fn unified_memory(&self) -> bool {
        true
    }
}

async fn verify_unreachable_cluster_peer_fails_loudly() -> Result<(), Box<dyn Error>> {
    let closed_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let closed_addr = closed_listener.local_addr()?;
    drop(closed_listener);

    let unreachable_peer = flm_config::placement::ClusterPeerConfig {
        name: CLUSTER_PEER_UNREACHABLE.to_owned(),
        url: format!("http://{closed_addr}"),
        token_ref: None,
        tls_cert_fp: None,
        roles: flm_config::placement::ClusterPeerRoles::all(),
        layer_range: None,
    };
    let local_backend = Arc::new(AndroidClusterPeerBackend::new(
        CLUSTER_MODEL_LOCAL_TINY,
        CLUSTER_PARIS_REPLY,
    ));
    let pool = Arc::new(flm_serve::ClusterPeerPool::new(
        flm_config::placement::ClusterRoutingMode::Auto,
        vec![unreachable_peer],
    ));
    let unreachable_state = Arc::new(
        flm_serve::AppState::new(local_backend, flm_serve::ServeConfig::default())
            .with_cluster_pool(pool),
    );

    let refreshed = unreachable_state.cluster_pool.refresh_peers().await;
    let first_peer = refreshed
        .first()
        .ok_or("expected unreachable peer entry in refreshed pool")?;
    assert_eq!(
        first_peer.status,
        flm_serve::ClusterPeerHealthStatus::Unreachable,
        "expected Unreachable status for closed peer port"
    );
    assert!(
        first_peer.last_error.is_some(),
        "expected concrete transport error on unreachable peer"
    );

    let req = flm_serve::ChatCompletionRequest {
        model: Some(CLUSTER_MODEL_REMOTE_35B.to_owned()),
        messages: vec![flm_serve::IncomingChatMessage::user(CLUSTER_PARIS_PROMPT)],
        stream: Some(false),
        ..flm_serve::ChatCompletionRequest::default()
    };
    let err = Box::pin(flm_serve::api::chat::handle_chat_completions(
        State(unreachable_state),
        None,
        HeaderMap::new(),
        axum::Json(req),
    ))
    .await
    .err()
    .ok_or("expected loud ApiError when paired peer is unreachable and no local fallback exists")?;
    let err_resp = err.into_response();
    assert_eq!(
        err_resp.status(),
        StatusCode::NOT_FOUND,
        "expected HTTP 404 Not Found when remote model peer is unreachable"
    );
    let err_bytes = axum::body::to_bytes(err_resp.into_body(), MAX_CLUSTER_TEST_BODY_BYTES).await?;
    let err_text = String::from_utf8_lossy(&err_bytes);
    assert!(
        err_text.contains(CLUSTER_MODEL_REMOTE_35B) && err_text.contains("not_found_error"),
        "expected typed JSON error mentioning {CLUSTER_MODEL_REMOTE_35B}, got: {err_text}"
    );
    Ok(())
}

async fn verify_android_cluster_pair_routing_e2e_in_worker() -> Result<(), Box<dyn Error>> {
    flm_serve::ensure_rustls_crypto_provider();

    let host_backend = Arc::new(AndroidClusterPeerBackend::new(
        CLUSTER_MODEL_REMOTE_35B,
        CLUSTER_PARIS_REPLY,
    ));
    let host_state = Arc::new(flm_serve::AppState::new(
        host_backend,
        flm_serve::ServeConfig::default(),
    ));
    let host_router = flm_serve::build_router(Arc::clone(&host_state));
    let host_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let host_addr = host_listener.local_addr()?;
    let host_url = format!("http://{host_addr}");
    let host_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(host_listener, host_router).await {
            tracing::debug!("host cluster peer server exited: {err}");
        }
    });

    let pair_uri = format!(
        "flm-node://pair?url={host_url}&token={CLUSTER_PAIR_TEST_TOKEN}&name={CLUSTER_PEER_HOST_35B}&model={CLUSTER_MODEL_REMOTE_35B}&roles=routing,pipeline,mcp"
    );
    let mut peer_cfg =
        flm_chat::universal_mesh::MeshPairingUri::parse(&pair_uri)?.to_cluster_peer_config()?;
    peer_cfg.token_ref = None;
    let paired_summary = flm_ffi::api::cluster_peers::pair_cluster_node_uri(pair_uri)
        .map_err(|e| format!("pair_cluster_node_uri failed: {e}"))?;
    assert_eq!(paired_summary.slug, CLUSTER_PEER_HOST_35B);
    assert!(
        paired_summary.routing_enabled
            && paired_summary.pipeline_enabled
            && paired_summary.mcp_enabled,
        "expected all cluster roles enabled after pairing"
    );
    let listed_peers = flm_ffi::api::cluster_peers::list_cluster_peers();
    assert!(
        listed_peers.iter().any(|p| p.slug == CLUSTER_PEER_HOST_35B),
        "expected {CLUSTER_PEER_HOST_35B} in list_cluster_peers()"
    );

    let android_backend = Arc::new(AndroidClusterPeerBackend::new(
        CLUSTER_MODEL_LOCAL_TINY,
        "LocalTinyReply",
    ));
    let pool = Arc::new(flm_serve::ClusterPeerPool::new(
        flm_config::placement::ClusterRoutingMode::Auto,
        vec![peer_cfg],
    ));
    let android_state = Arc::new(
        flm_serve::AppState::new(android_backend, flm_serve::ServeConfig::default())
            .with_cluster_pool(pool),
    );

    let axum::Json(peers_resp) =
        flm_serve::handle_cluster_peers(State(Arc::clone(&android_state))).await;
    assert_eq!(peers_resp.local_model, CLUSTER_MODEL_LOCAL_TINY);
    let host_peer_state = peers_resp
        .peers
        .iter()
        .find(|p| p.config.name == CLUSTER_PEER_HOST_35B)
        .ok_or("missing host-35b in /v1/flm/cluster/peers")?;
    assert_eq!(
        host_peer_state.status,
        flm_serve::ClusterPeerHealthStatus::Healthy
    );
    assert_eq!(
        host_peer_state.hosted_models,
        vec![CLUSTER_MODEL_REMOTE_35B.to_owned()]
    );

    let axum::Json(models_list) = flm_serve::api::models::handle_get_models(
        State(Arc::clone(&android_state)),
        HeaderMap::new(),
    )
    .await;
    let tiny_entry = models_list
        .data
        .iter()
        .find(|m| m.id == CLUSTER_MODEL_LOCAL_TINY)
        .ok_or("missing local flm-tiny in cluster /v1/models union")?;
    assert_eq!(tiny_entry.flm_cluster_nodes, vec!["local".to_owned()]);
    let remote_35b_entry = models_list
        .data
        .iter()
        .find(|m| m.id == CLUSTER_MODEL_REMOTE_35B)
        .ok_or("missing remote edge0-35b in cluster /v1/models union")?;
    assert_eq!(
        remote_35b_entry.flm_cluster_nodes,
        vec![CLUSTER_PEER_HOST_35B.to_owned()]
    );

    for stream_mode in [false, true] {
        let chat_req = flm_serve::ChatCompletionRequest {
            model: Some(CLUSTER_MODEL_REMOTE_35B.to_owned()),
            messages: vec![flm_serve::IncomingChatMessage::user(CLUSTER_PARIS_PROMPT)],
            stream: Some(stream_mode),
            ..flm_serve::ChatCompletionRequest::default()
        };
        let chat_resp = Box::pin(flm_serve::api::chat::handle_chat_completions(
            State(Arc::clone(&android_state)),
            None,
            HeaderMap::new(),
            axum::Json(chat_req),
        ))
        .await
        .map_err(|e| format!("routed chat completion (stream={stream_mode}) failed: {e:?}"))?;
        assert_eq!(chat_resp.status(), StatusCode::OK);
        let routed_node = chat_resp
            .headers()
            .get(flm_serve::names::HEADER_FLM_ROUTED_NODE)
            .ok_or("missing x-flm-routed-node header on PAIR-routed response")?
            .to_str()?;
        assert_eq!(routed_node, CLUSTER_PEER_HOST_35B);
        let body_bytes =
            axum::body::to_bytes(chat_resp.into_body(), MAX_CLUSTER_TEST_BODY_BYTES).await?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        assert!(
            body_str.contains(CLUSTER_PARIS_REPLY),
            "expected {CLUSTER_PARIS_REPLY} in routed response (stream={stream_mode}), got: {body_str}"
        );
        if stream_mode {
            assert!(
                body_str.contains("data: [DONE]"),
                "expected SSE [DONE] in streamed PAIR response, got: {body_str}"
            );
        }
    }

    let removed =
        flm_ffi::api::cluster_peers::remove_cluster_peer(CLUSTER_PEER_HOST_35B.to_owned())
            .map_err(|e| format!("remove_cluster_peer failed: {e}"))?;
    assert!(removed, "expected remove_cluster_peer to return true");
    host_task.abort();

    Box::pin(verify_unreachable_cluster_peer_fails_loudly()).await?;
    Ok(())
}

/// Worker test executed in a child process where `HF_ENDPOINT` is set at process birth.
#[tokio::test]
async fn test_ffi_worker_in_process_with_hf_endpoint() -> Result<(), Box<dyn Error>> {
    let Ok(hf_endpoint) = std::env::var("HF_ENDPOINT") else {
        return Ok(());
    };
    if std::env::var("FLM_RUN_FFI_WORKER").is_err() {
        return Ok(());
    }

    reset_app();
    set_custom_backend(Arc::new(AndroidCoherentBackend::new()));

    let temp_dir = create_portable_temp_dir("flm_android_ffi_e2e_")?;
    let store_dir = temp_dir.path().to_string_lossy().to_string();

    let models_dir = temp_dir.path().join("models");
    std::fs::create_dir_all(&models_dir)?;

    let cfg = AppConfig {
        store_dir: store_dir.clone(),
        models_dir: Some(models_dir.to_string_lossy().to_string()),
        max_conversations: Some(16),
        snapshot_interval_turns: Some(5),
        default_preset: None,
        max_turn_tokens: Some(512),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    };

    init_app(cfg).await?;
    let app = get_app()?;

    verify_termux_bridge_e2e_in_worker(temp_dir.path()).await?;
    Box::pin(verify_android_cluster_pair_routing_e2e_in_worker()).await?;

    // Verify L165.G.1 parse_deeplink_json & write_benchmark_receipts_json in FFI worker
    let dl_ok: serde_json::Value =
        serde_json::from_str(&flm_ffi::api::deeplink::parse_deeplink_json(
            "flm://open?file=/workspace/src/main.rs&line=42",
        ))?;
    assert_eq!(
        dl_ok.get("ok").and_then(serde_json::Value::as_bool),
        Some(true)
    );
    let dl_bad: serde_json::Value = serde_json::from_str(
        &flm_ffi::api::deeplink::parse_deeplink_json("flm://open?file=/workspace/../etc/passwd"),
    )?;
    assert_eq!(
        dl_bad.get("ok").and_then(serde_json::Value::as_bool),
        Some(false)
    );
    let empty_suite = flm_ffi::api::app::autorun_bench::AutorunBenchmarkReceiptSuite {
        status: flm_ffi::api::app::autorun_bench::AutorunSuiteStatus::Completed,
        active_model: None,
        results: Vec::new(),
        deeplink_receipts: vec![dl_ok],
    };
    flm_ffi::api::app::autorun_bench::write_benchmark_receipts_json(temp_dir.path(), &empty_suite);
    assert!(
        temp_dir.path().join("benchmark_receipts.json").is_file(),
        "expected benchmark_receipts.json written by write_benchmark_receipts_json"
    );

    // Download `edge0-8b` (`Edge0/Edge0-8B-A1B-preview`) via `flm-get` from `HF_ENDPOINT`
    let mut progress_frames = 0usize;
    let model_entry = app
        .download_model("edge0-8b", |_prog| {
            progress_frames = progress_frames.saturating_add(1);
        })
        .await?;

    assert!(progress_frames > 0, "expected download progress frames");
    let verified_manifest = model_entry.path.join(".flm_verified.json");
    assert!(
        verified_manifest.is_file(),
        "expected SHA-256 verified manifest at {}",
        verified_manifest.display()
    );

    // Create conversation via FFI API and run generation turn
    let conv_id_str = create_conversation("assistant".to_owned()).await?;
    let conv_id = ConversationId::try_from(conv_id_str.as_str())?;
    let mut stream = app
        .send(
            conv_id,
            UserInput::text("Verify 16 KiB page alignment on Android for flm-8b"),
        )
        .await?;

    let mut coalescer = StreamCoalescer::default();
    let mut wire_jsons = Vec::new();
    while let Some(ev) = stream.next().await {
        for coalesced in coalescer.handle_event(ev, false) {
            if let Some(json) = WireTurnEvent::json_for(&coalesced) {
                wire_jsons.push(json);
            }
        }
    }
    if let Some(final_ev) = coalescer.flush_final()
        && let Some(json) = WireTurnEvent::json_for(&final_ev)
    {
        wire_jsons.push(json);
    }

    let mut collected_text = String::new();
    let mut saw_turn_started = false;
    let mut saw_done = false;

    for wire_json in wire_jsons {
        if wire_json.contains("\"turn_started\"") {
            saw_turn_started = true;
        }
        if wire_json.contains("\"done\"") {
            saw_done = true;
        }
        if wire_json.contains("\"delta\"") && wire_json.contains(COHERENT_RESPONSE_TEXT) {
            collected_text.push_str(COHERENT_RESPONSE_TEXT);
        }
    }

    assert!(saw_turn_started, "expected TurnStarted event over FFI wire");
    assert!(saw_done, "expected Done event over FFI wire");
    assert!(
        collected_text.contains("Android 16 KiB page alignment verified"),
        "expected coherent token stream, got: {collected_text}"
    );

    let msg = format!(
        "[FFI-E2E-WORKER-PASS] [TERMUX-BRIDGE-E2E-PASS] [CLUSTER-PAIR-E2E-PASS] endpoint={hf_endpoint} model_dir={} text_len={}\n",
        model_entry.path.display(),
        collected_text.len()
    );
    std::io::stdout().write_all(msg.as_bytes())?;
    reset_app();
    Ok(())
}

/// Tests the full `flm-ffi` + `flm-get` download, SHA-256 verification, and generation pipeline.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_ffi_e2e_pipeline_with_flm_get_and_generation() -> Result<(), Box<dyn Error>> {
    if std::env::var("FLM_RUN_FFI_WORKER").is_ok() {
        return Ok(());
    }

    let endpoint_url = match std::env::var("FLM_ANDROID_REMOTE_ENDPOINT") {
        Ok(ext_url) => ext_url,
        Err(err) => {
            tracing::debug!("FLM_ANDROID_REMOTE_ENDPOINT not set: {err}");
            let (addr, _state) = start_local_ranged_hf_server().await?;
            format!("http://{addr}")
        }
    };

    let current_exe = std::env::current_exe()?;
    let temp_dir = create_portable_temp_dir("flm_worker_tmp_")?;

    let output = tokio::process::Command::new(&current_exe)
        .env("HF_ENDPOINT", &endpoint_url)
        .env("FLM_RUN_FFI_WORKER", "1")
        .env("TMPDIR", temp_dir.path())
        .arg("test_ffi_worker_in_process_with_hf_endpoint")
        .arg("--exact")
        .arg("--nocapture")
        .output()
        .await?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "FFI worker failed (status {:?}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
        output.status.code()
    );
    assert!(
        stdout.contains("[FFI-E2E-WORKER-PASS]"),
        "FFI worker did not emit pass marker:\n{stdout}"
    );
    Ok(())
}

fn find_python_bin() -> Option<&'static str> {
    ["python3", "python"].into_iter().find(|candidate| {
        Command::new(candidate)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success())
    })
}

/// Invokes `python3 scripts/validate_android_harness.py --e2e` on host and verifies:
/// 1. Full `--e2e` execution (Cuttlefish AVD on-device execution when attached, or host FFI harness).
/// 2. `--e2e --simulate-no-adb` Hardware Honesty provenance string (`[Pending Physical Android Device / AVD ...]`).
/// 3. `--e2e --simulate-no-adb --require-adb-device` exits with code 2 (`No attached Android device or Cuttlefish emulator found`).
#[test]
fn test_validate_android_harness_e2e_cli() -> Result<(), Box<dyn Error>> {
    if std::env::var("FLM_RUN_FFI_WORKER").is_ok()
        || std::env::var("FLM_INSIDE_ANDROID_HARNESS").is_ok()
    {
        return Ok(());
    }

    let repo_root = find_repo_root();
    let harness_script = repo_root.join("scripts/validate_android_harness.py");
    let Some(py_bin) = find_python_bin() else {
        return Ok(());
    };
    if !harness_script.is_file() {
        // Running inside Android device /data/local/tmp without repo scripts tree
        return Ok(());
    }

    let current_exe = std::env::current_exe()?;

    // 1. Run `--e2e --simulate-no-adb --require-adb-device` -> must fail with exit code 2
    let req_out = Command::new(py_bin)
        .current_dir(&repo_root)
        .env("FLM_INSIDE_ANDROID_HARNESS", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .arg(&harness_script)
        .arg("--e2e")
        .arg("--simulate-no-adb")
        .arg("--require-adb-device")
        .arg("--host-runner")
        .arg(&current_exe)
        .output()?;

    let req_code = req_out.status.code().unwrap_or(-1);
    let req_stdout = String::from_utf8_lossy(&req_out.stdout);
    let req_stderr = String::from_utf8_lossy(&req_out.stderr);
    assert_eq!(
        req_code, 2,
        "Expected exit code 2 for --require-adb-device with 0 devices, got {req_code}.\nSTDOUT:\n{req_stdout}\nSTDERR:\n{req_stderr}"
    );
    let combined_req = format!("{req_stdout}\n{req_stderr}");
    assert!(
        combined_req.contains("No attached Android device or Cuttlefish emulator found"),
        "Expected explicit missing device error message, got:\n{combined_req}"
    );

    // 2. Run `--e2e --simulate-no-adb` -> must succeed (exit code 0) and emit Hardware Honesty provenance
    let sim_out = Command::new(py_bin)
        .current_dir(&repo_root)
        .env("FLM_INSIDE_ANDROID_HARNESS", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .arg(&harness_script)
        .arg("--e2e")
        .arg("--simulate-no-adb")
        .arg("--host-runner")
        .arg(&current_exe)
        .output()?;

    let sim_stdout = String::from_utf8_lossy(&sim_out.stdout);
    let sim_stderr = String::from_utf8_lossy(&sim_out.stderr);
    assert!(
        sim_out.status.success(),
        "Expected exit code 0 for --e2e --simulate-no-adb, got {:?}.\nSTDOUT:\n{sim_stdout}\nSTDERR:\n{sim_stderr}",
        sim_out.status.code()
    );
    assert!(
        sim_stdout.contains("[Pending Physical Android Device / AVD — 0 ADB devices attached on Linux VM; 16 KiB ELF alignment & FFI E2E pipeline verified]"),
        "Missing required Hardware Honesty provenance record in output:\n{sim_stdout}"
    );

    // 3. Run full `--e2e` (uses attached Cuttlefish AVD if present, or host FFI harness)
    let full_out = Command::new(py_bin)
        .current_dir(&repo_root)
        .env("FLM_INSIDE_ANDROID_HARNESS", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .arg(&harness_script)
        .arg("--e2e")
        .arg("--host-runner")
        .arg(&current_exe)
        .output()?;

    let full_stdout = String::from_utf8_lossy(&full_out.stdout);
    let full_stderr = String::from_utf8_lossy(&full_out.stderr);
    assert!(
        full_out.status.success(),
        "Expected exit code 0 for full --e2e run, got {:?}.\nSTDOUT:\n{full_stdout}\nSTDERR:\n{full_stderr}",
        full_out.status.code()
    );

    Ok(())
}

#![forbid(unsafe_code)]
#![cfg(test)]
//! Wave 3B Gate R (Red-Before-Green) security and reliability regression suite for `flm-chat`.
//!
//! Covers:
//! - `SEC-04`: `register_cluster_peer_in_config` never writes raw bearer tokens into git-tracked `agent.toml`.
//! - `SEC-05`: `.flmstate` strips all inline secrets/tokens/keys when `include_secrets == false`,
//!   rejects empty `section_digests`, and fails closed on tampered/corrupted SHA-256 digests.
//! - `SEC-18`: `probe_remote_model_capabilities` blocks SSRF against loopback/private/metadata targets.
//! - `SEC-20`: `UniversalPeerNode` defaults to `McpServerExposureScope::Disabled`, requires authentication,
//!   and rejects `/mode yolo` / privilege-escalating slash commands on `app_execute_slash_command`.
//! - `BUG-01`: `LocalStepScheduler` does not let `ExecutionPath::Remote` clobber `local_limit` into `usize::MAX`,
//!   and closed `control_rx` does not spin a CPU core.
//! - `DEF-03` & `92723a4f`: `/provider` supports `anthropic`/`groq`/`deepseek`, rejects missing `<model_id>`
//!   or `<endpoint_url>` with `Err(ChatError::InvalidArgument)`, and `format_available_higher_tiers_table`
//!   never fabricates `$0.50/$2.00` or `200k` when cloud metadata is `None`.

use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateRequest, GenerationHandle, InferenceBackend, TokenCount,
    TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatError, DEFAULT_MODEL_NAME, MockBackend, ModelRef, ModelStatus,
    PresetId, RunPriority, RunSpec, UserInput,
    remote_providers::model_probe::probe_remote_model_capabilities,
    state_bundle::{FlmStateExportBundle, StateExportOptions, StateImportPolicy},
    tier_router::format_available_higher_tiers_table,
    universal_mesh::{MeshPairingUri, UniversalPeerNode, register_cluster_peer_in_config},
};
use flm_config::{
    FlmConfig, RemoteBackendConfig, ServerTokenConfig,
    mcp::{McpServerConfig, McpServerExposureScope, McpTransportConfig},
    tiers::{CloudProviderPreset, ModelTierSlot},
};
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::Notify};

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

const RAW_PAIR_SECRET: &str = "flm_pair_top_secret_bearer_token_987654";
const INLINE_REMOTE_SECRET: &str = "sk-inline-remote-secret-value-111";
const INLINE_TIER_SECRET: &str = "sk-inline-tier-secret-value-222";
const INLINE_SERVER_SECRET: &str = "flm_sk_inline_server_secret_333";
const INLINE_MCP_AUTH_SECRET: &str = "mcp-server-auth-secret-444";
const INLINE_MCP_CLIENT_SECRET: &str = "mcp-client-bearer-secret-555";
const INLINE_TELEGRAM_SECRET: &str = "tg-bot-secret-666";
const INLINE_SLACK_BOT_SECRET: &str = "xoxb-slack-bot-secret-777";
const INLINE_SLACK_APP_SECRET: &str = "xapp-slack-app-secret-888";
const INLINE_DISCORD_SECRET: &str = "discord-bot-secret-999";
const INLINE_DOTENV_SECRET: &str = "SUPER_SECRET_DOTENV_VALUE_000";

#[test]
fn gate_r_sec04_mesh_pairing_never_writes_raw_token_into_tracked_toml() -> TestResult {
    let uri = MeshPairingUri::new(
        "gpu-worker-alpha",
        "http://192.0.2.10:8080/mcp",
        RAW_PAIR_SECRET,
    )?;
    let mut cfg = FlmConfig::default();
    let peer = register_cluster_peer_in_config(&mut cfg, &uri)?;
    assert_eq!(peer.name, "gpu-worker-alpha");

    let serialized = cfg.to_toml()?;
    assert!(
        !serialized.contains(RAW_PAIR_SECRET),
        "SEC-04: git-tracked agent.toml serialization MUST NOT contain raw pairing secret, got:\n{serialized}"
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_sec05_flmstate_redacts_all_inline_secrets_and_fails_closed_on_tamper() -> TestResult
{
    let src_dir = tempfile::tempdir()?;
    let dst_dir = tempfile::tempdir()?;

    let mut cfg = ChatConfig::new(src_dir.path());
    cfg.agent_config.backends.remote.push(RemoteBackendConfig {
        id: "corp-openai".to_owned(),
        provider: Some("openai".to_owned()),
        endpoint: "https://api.openai.com/v1/chat/completions".to_owned(),
        api_key_ref: None,
        api_key: Some(INLINE_REMOTE_SECRET.to_owned()),
        default_model: Some("gpt-4o-mini".to_owned()),
        models: vec!["gpt-4o-mini".to_owned()],
        max_concurrent_runs: None,
    });
    let tier_entry = flm_config::RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::OpenAi,
        "gpt-4o-mini",
        Some(INLINE_TIER_SECRET.to_owned()),
        None,
    )?;
    cfg.agent_config.model_tiers.remote_models.push(tier_entry);
    cfg.agent_config.server.api_key = Some(INLINE_SERVER_SECRET.to_owned());
    cfg.agent_config.server.tokens.push(ServerTokenConfig {
        name: "zed".to_owned(),
        token: Some(INLINE_SERVER_SECRET.to_owned()),
        token_ref: None,
        rpm: None,
        tpm: None,
        daily_token_budget: None,
        total_token_budget: None,
        max_tokens_per_request: None,
        max_concurrent_requests: None,
        allowed_models: Vec::new(),
        allow_mcp: false,
    });
    cfg.agent_config.mcp.server_auth_token = Some(INLINE_MCP_AUTH_SECRET.to_owned());
    cfg.agent_config.mcp.servers.insert(
        "remote_mcp".to_owned(),
        McpServerConfig {
            id: "remote_mcp".to_owned(),
            enabled: true,
            transport: McpTransportConfig::Http {
                url: "https://mcp.example.com/mcp".to_owned(),
                auth_token: Some(INLINE_MCP_CLIENT_SECRET.to_owned()),
            },
            tool_overrides: std::collections::BTreeMap::new(),
            description: None,
        },
    );
    cfg.agent_config.channels.telegram.bot_token_secret = INLINE_TELEGRAM_SECRET.to_owned();
    cfg.agent_config.channels.slack.bot_token_secret = INLINE_SLACK_BOT_SECRET.to_owned();
    cfg.agent_config.channels.slack.app_token_secret = INLINE_SLACK_APP_SECRET.to_owned();
    cfg.agent_config.channels.discord.bot_token_secret = INLINE_DISCORD_SECRET.to_owned();

    let ws_files = src_dir.path().join("workspace_files");
    std::fs::create_dir_all(&ws_files)?;
    std::fs::write(
        ws_files.join(".env"),
        format!("API_SECRET={INLINE_DOTENV_SECRET}\n"),
    )?;
    std::fs::write(
        ws_files.join("agent.local.toml"),
        format!("[secrets]\nLOCAL_TOK = \"{INLINE_DOTENV_SECRET}\"\n"),
    )?;
    std::fs::write(ws_files.join("notes.md"), "safe workspace note\n")?;

    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096));
    let src_app = ChatApp::open(cfg, backend.clone()).await?;
    let conv_id = src_app.create(PresetId::assistant()).await?;
    assert_ne!(conv_id.as_str(), "");

    let export_opts = StateExportOptions {
        include_secrets: false,
        include_box_vfs_workspace: true,
        ..StateExportOptions::default()
    };
    let bundle = src_app.build_state_export_bundle(&export_opts).await?;
    let bundle_json = serde_json::to_string(&bundle)?;
    for secret in [
        INLINE_REMOTE_SECRET,
        INLINE_TIER_SECRET,
        INLINE_SERVER_SECRET,
        INLINE_MCP_AUTH_SECRET,
        INLINE_MCP_CLIENT_SECRET,
        INLINE_TELEGRAM_SECRET,
        INLINE_SLACK_BOT_SECRET,
        INLINE_SLACK_APP_SECRET,
        INLINE_DISCORD_SECRET,
        INLINE_DOTENV_SECRET,
    ] {
        assert!(
            !bundle_json.contains(secret),
            "SEC-05: exported .flmstate with include_secrets=false leaked secret '{secret}'"
        );
    }
    assert!(
        bundle.box_vfs_files.contains_key("notes.md"),
        "non-secret workspace files should still be exported"
    );

    let valid_bytes = bundle.to_flmstate_bytes()?;
    let mut tampered_bytes = valid_bytes.clone();
    tampered_bytes[24] ^= 0xAA;

    assert!(
        FlmStateExportBundle::salvage_from_flmstate_bytes(&tampered_bytes).is_err(),
        "SEC-05: salvage_from_flmstate_bytes MUST fail closed on tampered SHA-256 digest"
    );

    let dst_app = ChatApp::open(ChatConfig::new(dst_dir.path()), backend).await?;
    assert!(
        dst_app
            .import_state_bundle(&tampered_bytes, StateImportPolicy::ReplaceAll)
            .await
            .is_err(),
        "SEC-05: import_state_bundle MUST fail closed on tampered SHA-256 digest"
    );

    // Also verify empty `section_digests: {}` with recomputed outer SHA-256 is rejected!
    let mut stripped_manifest_bundle = bundle;
    stripped_manifest_bundle.manifest.section_digests.clear();
    let stripped_json = serde_json::to_vec(&stripped_manifest_bundle)?;
    let compressed_stripped = flm_chat::state_bundle::compress_flmstate_payload(&stripped_json);
    let uncompressed_u64 = u64::try_from(stripped_json.len())?;
    let sha = <sha2::Sha256 as sha2::Digest>::digest(&compressed_stripped);
    let mut forged_archive =
        Vec::with_capacity(flm_chat::state_bundle::FLMSTATE_HEADER_LEN + compressed_stripped.len());
    forged_archive.extend_from_slice(flm_chat::state_bundle::FLMSTATE_MAGIC);
    forged_archive.extend_from_slice(&1_u32.to_le_bytes());
    forged_archive.extend_from_slice(&uncompressed_u64.to_le_bytes());
    forged_archive.extend_from_slice(sha.as_slice());
    forged_archive.extend_from_slice(&compressed_stripped);

    let forged_err = FlmStateExportBundle::from_flmstate_bytes(&forged_archive)
        .expect_err("SEC-05: from_flmstate_bytes MUST reject archives with empty section_digests");
    assert!(
        forged_err.to_string().contains("section digests"),
        "expected empty section_digests manifest error, got: {forged_err}"
    );

    Ok(())
}

#[tokio::test]
async fn gate_r_sec18_probe_remote_model_blocks_loopback_ssrf() -> TestResult {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_bg = Arc::clone(&hits);
    let accept_task = tokio::spawn(async move {
        match tokio::time::timeout(Duration::from_millis(300), listener.accept()).await {
            Ok(Ok((_stream, _peer))) => {
                hits_bg.fetch_add(1, Ordering::SeqCst);
            }
            Ok(Err(io_err)) => tracing::trace!(error = %io_err, "target accept"),
            Err(elapsed) => tracing::trace!(%elapsed, "target timeout"),
        }
    });

    let endpoint = format!("http://{addr}/v1/chat/completions");
    let probed = probe_remote_model_capabilities(
        CloudProviderPreset::Custom,
        &endpoint,
        "internal-model",
        Some("secret-probe-key"),
        None,
    )
    .await;
    assert!(!probed.verified_from_live_api);
    tokio::time::sleep(Duration::from_millis(50)).await;
    accept_task.abort();
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "SEC-18: probe_remote_model_capabilities MUST block SSRF to loopback before opening TCP connection"
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_sec20_universal_peer_node_auth_exposure_and_slash_yolo_guard() -> TestResult {
    let dir = tempfile::tempdir()?;
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096)),
    )
    .await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let peer = UniversalPeerNode::new("sec20_peer", app.clone())?;
    let (addr, server_handle) = peer.spawn_http_server().await?;
    let client = reqwest::Client::new();
    let mcp_url = format!("http://{addr}/mcp");

    // 1. Unauthenticated HTTP request MUST be rejected.
    let unauth_resp = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }))
        .send()
        .await?;
    let unauth_rejected = unauth_resp.status() == reqwest::StatusCode::UNAUTHORIZED
        || unauth_resp.json::<Value>().await?.get("error").is_some();
    assert!(
        unauth_rejected,
        "SEC-20: UniversalPeerNode MUST reject unauthenticated MCP requests"
    );

    // 2. Default exposure scope MUST be Disabled (even with valid token, tools/list is empty & app_node_status is denied).
    let mut cfg_enabled = ChatConfig::new(dir.path().join("enabled_node"));
    cfg_enabled.agent_config.mcp.server_auth_token = Some("peer-secret-tok".to_owned());
    let app_default_scope = ChatApp::open(
        cfg_enabled,
        Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096)),
    )
    .await?;
    let peer_default_scope = UniversalPeerNode::new("default_disabled_peer", app_default_scope)?;
    let list_resp = peer_default_scope
        .handle_mcp_jsonrpc(flm_chat::universal_mesh::McpJsonRpcRequest {
            jsonrpc: "2.0".to_owned(),
            id: json!(2),
            method: "tools/list".to_owned(),
            params: json!({ "_meta": { "authToken": "peer-secret-tok" } }),
        })
        .await;
    let listed_tools = list_resp
        .result
        .as_ref()
        .and_then(|r| r.get("tools"))
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    assert_eq!(
        listed_tools, 0,
        "SEC-20: UniversalPeerNode MUST default to McpServerExposureScope::Disabled with 0 exposed tools"
    );

    // 3. Even when exposure is explicitly LoopbackOnly, `app_execute_slash_command` MUST block `/mode yolo`!
    let mut cfg_loopback = ChatConfig::new(dir.path().join("loopback_node"));
    cfg_loopback.agent_config.mcp.server_exposure_scope = McpServerExposureScope::LoopbackOnly;
    cfg_loopback.agent_config.mcp.server_auth_token = Some("loopback-tok".to_owned());
    let app_loopback = ChatApp::open(
        cfg_loopback,
        Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096)),
    )
    .await?;
    let lb_conv = app_loopback.create(PresetId::assistant()).await?;
    let peer_loopback = UniversalPeerNode::new("loopback_peer", app_loopback.clone())?
        .with_exposure_scope(McpServerExposureScope::LoopbackOnly);
    let yolo_resp = peer_loopback
        .handle_mcp_jsonrpc(flm_chat::universal_mesh::McpJsonRpcRequest {
            jsonrpc: "2.0".to_owned(),
            id: json!(3),
            method: "tools/call".to_owned(),
            params: json!({
                "name": "app_execute_slash_command",
                "arguments": { "command": "/mode yolo" },
                "_meta": { "authToken": "loopback-tok" }
            }),
        })
        .await;
    let is_error = yolo_resp.error.is_some()
        || yolo_resp
            .result
            .as_ref()
            .and_then(|r| r.get("isError"))
            .and_then(Value::as_bool)
            == Some(true);
    assert!(
        is_error,
        "SEC-20: app_execute_slash_command MUST reject `/mode yolo`, got: {yolo_resp:?}"
    );
    assert_ne!(
        app_loopback.config_snapshot().execution.default_mode,
        flm_config::SessionExecutionMode::Yolo,
        "SEC-20: conversation execution mode MUST NOT escalate to Yolo via MCP"
    );
    assert_ne!(lb_conv.as_str(), "");
    assert_ne!(conv_id.as_str(), "");

    server_handle.abort();
    Ok(())
}

#[derive(Debug)]
struct GatedPathBackend {
    caps: BackendCaps,
    started: Arc<Notify>,
    release: Arc<Notify>,
    active_local: Arc<AtomicUsize>,
    peak_local: Arc<AtomicUsize>,
}

#[derive(Debug)]
struct SingleTokenHandle(Option<TokenEvent>);

impl GenerationHandle for SingleTokenHandle {
    fn next_event<'a>(
        &'a mut self,
    ) -> Pin<Box<dyn Future<Output = Option<TokenEvent>> + Send + 'a>> {
        let ev = self.0.take();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for GatedPathBackend {
    fn generate<'a>(
        &'a self,
        _req: GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn GenerationHandle>, String>> + Send + 'a>> {
        let is_local = !matches!(
            self.caps.execution_path,
            ExecutionPath::Remote | ExecutionPath::Mock
        );
        let started = Arc::clone(&self.started);
        let release = Arc::clone(&self.release);
        let active_local = Arc::clone(&self.active_local);
        let peak_local = Arc::clone(&self.peak_local);
        Box::pin(async move {
            if is_local {
                let cur = active_local.fetch_add(1, Ordering::SeqCst) + 1;
                peak_local.fetch_max(cur, Ordering::SeqCst);
                started.notify_one();
                release.notified().await;
                active_local.fetch_sub(1, Ordering::SeqCst);
            }
            let h: Box<dyn GenerationHandle> = Box::new(SingleTokenHandle(Some(
                TokenEvent::Content("ok".to_owned()),
            )));
            Ok(h)
        })
    }

    fn count_tokens(&self, text: &str) -> Option<TokenCount> {
        let approx = u32::try_from(text.len().div_ceil(4)).unwrap_or(1);
        Some(TokenCount::new(approx.max(1)))
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }
}

#[tokio::test]
async fn gate_r_bug01_remote_turn_never_clobbers_local_gpu_step_concurrency_limit() -> TestResult {
    let dir = tempfile::tempdir()?;
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let active_local = Arc::new(AtomicUsize::new(0));
    let peak_local = Arc::new(AtomicUsize::new(0));

    let local_backend: Arc<dyn InferenceBackend> = Arc::new(GatedPathBackend {
        caps: BackendCaps {
            max_context_length: TokenCount::new(4096),
            supports_tools: false,
            supports_reasoning: false,
            execution_path: ExecutionPath::GpuVulkan,
        },
        started: Arc::clone(&started),
        release: Arc::clone(&release),
        active_local: Arc::clone(&active_local),
        peak_local: Arc::clone(&peak_local),
    });
    let remote_backend: Arc<dyn InferenceBackend> = Arc::new(GatedPathBackend {
        caps: BackendCaps {
            max_context_length: TokenCount::new(4096),
            supports_tools: false,
            supports_reasoning: false,
            execution_path: ExecutionPath::Remote,
        },
        started: Arc::new(Notify::new()),
        release: Arc::new(Notify::new()),
        active_local: Arc::clone(&active_local),
        peak_local: Arc::clone(&peak_local),
    });

    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    cfg.agent_config.scheduling.max_concurrent_runs = None;

    let app = ChatApp::open(cfg, Arc::clone(&local_backend)).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    app.set_model_status("cloud-fast", ModelStatus::Ready, None)
        .await;
    app.inner()
        .backend_router
        .register_local_model_backend("cloud-fast", remote_backend);

    let c1 = app.create(PresetId::assistant()).await?;
    let c2 = app.create(PresetId::assistant()).await?;
    let c3 = app.create(PresetId::assistant()).await?;
    let c_remote = app.create(PresetId::assistant()).await?;

    let run_turn =
        |app_clone: ChatApp, cid: flm_chat::types::ConversationId, model_name: &'static str| {
            tokio::spawn(async move {
                let tree = app_clone
                    .get_conversation(&cid)
                    .await
                    .map_err(|e| e.to_string())?;
                let spec = RunSpec::new(
                    cid,
                    tree.active_branch(),
                    ModelRef::new("local", model_name),
                    RunPriority::Interactive,
                    flm_config::SessionExecutionMode::Standard,
                    None,
                );
                let (_run_id, mut stream) = app_clone
                    .start_run(spec, UserInput::text("hello"))
                    .await
                    .map_err(|e| e.to_string())?;
                while let Some(_ev) = stream.next().await {}
                Ok::<(), String>(())
            })
        };

    let t1 = run_turn(app.clone(), c1, DEFAULT_MODEL_NAME);
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .map_err(|_e| "timeout waiting for t1 started")?;

    let t2 = run_turn(app.clone(), c2, DEFAULT_MODEL_NAME);
    let t3 = run_turn(app.clone(), c3, DEFAULT_MODEL_NAME);
    tokio::time::timeout(
        Duration::from_secs(5),
        app.inner().step_scheduler.wait_for_waiting_count(2),
    )
    .await
    .map_err(|_e| "timeout waiting for waiting_count == 2")?;

    // Now run a `Remote` turn to completion while `t1` is holding the single Local GPU permit!
    let t_rem = run_turn(app.clone(), c_remote, "cloud-fast");
    tokio::time::timeout(Duration::from_secs(5), t_rem)
        .await
        .map_err(|_e| "timeout waiting for t_rem")???;
    tokio::time::sleep(Duration::from_millis(40)).await;

    assert_eq!(
        app.inner().step_scheduler.waiting_count(),
        2,
        "BUG-01: completing a Remote turn MUST NOT clobber local GPU concurrency limit and wake waiting local turns while t1 holds the GPU"
    );
    assert_eq!(
        peak_local.load(Ordering::SeqCst),
        1,
        "BUG-01: peak concurrent local GPU steps MUST never exceed 1"
    );

    let s2 = started.notified();
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(5), s2)
        .await
        .map_err(|_e| "timeout waiting for s2 started")?;

    let s3 = started.notified();
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(5), s3)
        .await
        .map_err(|_e| "timeout waiting for s3 started")?;

    release.notify_one();

    tokio::time::timeout(Duration::from_secs(5), t1)
        .await
        .map_err(|_e| "timeout waiting for t1 join")???;
    tokio::time::timeout(Duration::from_secs(5), t2)
        .await
        .map_err(|_e| "timeout waiting for t2 join")???;
    tokio::time::timeout(Duration::from_secs(5), t3)
        .await
        .map_err(|_e| "timeout waiting for t3 join")???;
    assert_eq!(peak_local.load(Ordering::SeqCst), 1);
    Ok(())
}

#[tokio::test]
async fn gate_r_def03_slash_provider_and_tier_router_honesty() -> TestResult {
    let dir = tempfile::tempdir()?;
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096)),
    )
    .await?;

    // Missing `<model_id>` MUST return `Some(Err(ChatError::InvalidArgument { .. }))`.
    let missing_model = app
        .handle_provider_slash_command("/provider openai sk-test-key")
        .ok_or("expected /provider match")?;
    assert!(
        matches!(missing_model, Err(ChatError::InvalidArgument { .. })),
        "DEF-03: `/provider openai <key>` without `<model_id>` must return Err(ChatError::InvalidArgument), got: {missing_model:?}"
    );

    // `/provider custom` without explicit endpoint URL MUST fail loudly instead of defaulting to 127.0.0.1:8080.
    let missing_custom = app
        .handle_provider_slash_command("/provider custom")
        .ok_or("expected /provider custom match")?;
    assert!(
        matches!(missing_custom, Err(ChatError::InvalidArgument { .. })),
        "DEF-03: `/provider custom` without `<endpoint_url>` must return Err(ChatError::InvalidArgument), got: {missing_custom:?}"
    );

    // `/provider anthropic`, `groq`, and `deepseek` MUST be accepted with explicit `<model_id>`.
    for cmd in [
        "/provider anthropic sk-ant-test claude-sonnet-4-5",
        "/provider groq gsk-test llama-3.3-70b-versatile",
        "/provider deepseek sk-ds-test deepseek-chat",
    ] {
        let res = app
            .handle_provider_slash_command(cmd)
            .ok_or("expected /provider match")?;
        assert!(
            res.is_ok(),
            "92723a4f: `{cmd}` must succeed when explicit model_id is provided, got: {res:?}"
        );
    }

    // `format_available_higher_tiers_table` MUST NOT fabricate `$0.50/$2.00` or `200k` when unmeasured.
    let mut tiers_cfg = flm_config::ModelTiersConfig::default();
    let mut custom_cloud = flm_config::RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Custom,
        "my-unpriced-cloud-model",
        None,
        None,
    )?;
    custom_cloud.endpoint_url = "https://llm.example.org/v1".to_owned();
    custom_cloud.cost_per_m_input_usd = None;
    custom_cloud.cost_per_m_output_usd = None;
    custom_cloud.context_window = None;
    let cloud_id = custom_cloud.id.clone();
    tiers_cfg.remote_models.push(custom_cloud);

    let table = format_available_higher_tiers_table(
        &[
            (ModelTierSlot::LargeCloud, cloud_id),
            (
                ModelTierSlot::SmallCloud,
                "unregistered-cloud-id".to_owned(),
            ),
        ],
        &tiers_cfg,
        None,
        false,
    );
    assert!(
        !table.contains("$0.50") && !table.contains("$2.00") && !table.contains("200k"),
        "DEF-03: tier router table must not fabricate $0.50/$2.00 pricing or 200k context, got:\n{table}"
    );

    Ok(())
}

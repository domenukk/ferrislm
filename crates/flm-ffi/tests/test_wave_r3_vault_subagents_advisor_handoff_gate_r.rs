// verification-level: V5
#![forbid(unsafe_code)]
//! Wave R3 Gate R end-to-end verification suite:
//! 1. Vault-backed multi-provider API keys (`0` plaintext `api_key` in `agent.toml`, `E0ENC` in `keystore_vault.enc`, clean vault delete on remove).
//! 2. Live cloud subagent routing (`spawn_subagent(role="verifier")` -> `small_cloud` server B) + real `/advisor` routing (`large_cloud` server A) + per-turn counter reset across turns.
//! 3. Race-free per-turn tier routing preserving `FailoverPolicy::StrictRemote` and sibling local conversations + `/btw` remote honesty + `/rewind` `SummarizeRange` bounding.
//! 4. Encrypted `.flmstate` round-trip of `model_tiers.remote_models` (`0` plaintext keys), `active` slots, `subagent_role_tiers`, `goal_summaries`, and nested `src/sub/file.rs` `BoxVfs` files while rejecting `../escape.txt` traversal.
#![cfg(test)]

use std::{
    collections::VecDeque,
    error::Error,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
    routing::{get, post},
};
use flm_agent::{
    BackendCaps, BookmarkKind, BookmarkStore, ContentPart, ExecutionPath, GenerateFuture,
    GenerateRequest, GenerationHandle, InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_box::BoxVfs;
use flm_chat::{
    ChatApp, ChatConfig, ChatError, ChatEvent, ConversationTree, FlmStateExportBundle,
    HostCallbackConversationStore, RewindMode, SharedHostDatabase, StateExportOptions,
    StateImportPolicy, SummarizeDirection, UserInput, backend::FailoverPolicy,
    encryption::StorageKey, execute_rewind, import_state_bundle_to_web_or_mobile_target,
    ledger_store::OpfsIndexedDbLedgerStore, slash_commands::SlashCommandOutcome, types::PresetId,
};
use flm_config::{
    ConfigPatch, RemoteModelEntryConfig,
    tiers::{CloudProviderPreset, ModelTierSlot},
};
use flm_ffi::{
    AppConfig,
    api::{
        app::init_app,
        catalogue::{
            RemoteModelRegistrationDto, add_remote_catalogue_model, remove_remote_catalogue_model,
        },
        vault::{vault_list_ciphertexts, vault_read_secret},
    },
    get_app, reset_app,
};
use flm_vcs::WorkspaceCheckpointStore;

static WAVE_R3_FFI_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const KEY_A_ANTHROPIC: &str = "sk-ant-r3-live-secret-alpha-991122";
const KEY_B_CLOUD: &str = "AIzaSyR3LiveSecretBeta883344";
const LOCAL_WORKER_MODEL_ID: &str = "qwen3.5-4b";
const ANTHROPIC_CATALOGUE_ID: &str = "anthropic/claude-opus-4-6";
const GEMINI_CATALOGUE_ID: &str = "google/gemini-2.5-flash";
const OPENAI_SMALL_CATALOGUE_ID: &str = "openai/gpt-4.1-mini";

#[derive(Debug, Clone, Default)]
struct RecordedHttpCall {
    path: String,
    auth_header: Option<String>,
    api_key_header: Option<String>,
    goog_key_header: Option<String>,
    body: String,
}

#[derive(Default)]
struct LoopbackProviderState {
    expected_key: String,
    calls: Mutex<Vec<RecordedHttpCall>>,
    hit_count: AtomicUsize,
    scripted_sse_bodies: Mutex<VecDeque<String>>,
}

impl LoopbackProviderState {
    fn new(expected_key: &str, scripted: Vec<String>) -> Arc<Self> {
        Arc::new(Self {
            expected_key: expected_key.to_owned(),
            calls: Mutex::new(Vec::new()),
            hit_count: AtomicUsize::new(0),
            scripted_sse_bodies: Mutex::new(scripted.into()),
        })
    }

    fn calls(&self) -> Vec<RecordedHttpCall> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

fn json_quote(raw: &str) -> String {
    serde_json::to_string(raw).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing test JSON string");
        "\"ok\"".to_owned()
    })
}

fn header_ascii(headers: &HeaderMap, name: &str) -> Option<String> {
    let val = headers.get(name)?;
    match val.to_str() {
        Ok(s) => Some(s.to_owned()),
        Err(err) => {
            tracing::warn!(header = name, error = %err, "non-ascii header in test server");
            None
        }
    }
}

fn build_sse_or_err_response(
    status: StatusCode,
    content_type: Option<&str>,
    body: String,
) -> Response {
    let mut builder = Response::builder().status(status);
    if let Some(ct) = content_type {
        builder = builder.header("content-type", ct);
    }
    builder.body(Body::from(body)).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed building loopback HTTP response");
        Response::new(Body::empty())
    })
}

fn anthropic_text_sse(text: &str) -> String {
    let escaped = json_quote(text);
    format!(
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_r3\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{{\"input_tokens\":24,\"output_tokens\":1}}}}}}\n\n\
         event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n\
         event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{escaped}}}}}\n\n\
         event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
         event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    )
}

fn gemini_text_sse(text: &str) -> String {
    let escaped = json_quote(text);
    format!(
        "data: {{\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"text\":{escaped}}}]}},\"finishReason\":\"STOP\"}}]}}\n\n"
    )
}

fn openai_text_sse(text: &str) -> String {
    let escaped = json_quote(text);
    format!(
        "data: {{\"id\":\"chatcmpl_r3\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{escaped}}},\"finish_reason\":null}}]}}\n\n\
         data: {{\"id\":\"chatcmpl_r3\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
         data: [DONE]\n\n"
    )
}

fn openai_report_to_parent_sse(summary: &str) -> String {
    let args_str = format!(
        "{{\"status\":\"completed\",\"summary\":\"{summary}\",\"key_findings\":[\"{summary}\"]}}"
    );
    let escaped_args = json_quote(&args_str);
    format!(
        "data: {{\"id\":\"chatcmpl_sub\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_sub_rep_1\",\"type\":\"function\",\"function\":{{\"name\":\"report_to_parent\",\"arguments\":{escaped_args}}}}}]}},\"finish_reason\":null}}]}}\n\n\
         data: {{\"id\":\"chatcmpl_sub\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\n\
         data: [DONE]\n\n"
    )
}

async fn handle_anthropic_sse(
    State(state): State<Arc<LoopbackProviderState>>,
    headers: HeaderMap,
    uri: axum::http::Uri,
    body: String,
) -> Response {
    let api_key = header_ascii(&headers, "x-api-key");
    state
        .calls
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(RecordedHttpCall {
            path: uri.to_string(),
            auth_header: header_ascii(&headers, "authorization"),
            api_key_header: api_key.clone(),
            goog_key_header: None,
            body,
        });
    if api_key.as_deref() != Some(state.expected_key.as_str()) {
        return build_sse_or_err_response(
            StatusCode::UNAUTHORIZED,
            None,
            "invalid x-api-key".to_owned(),
        );
    }
    state.hit_count.fetch_add(1, Ordering::SeqCst);
    let payload = state
        .scripted_sse_bodies
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .pop_front()
        .unwrap_or_else(|| anthropic_text_sse("Advisor guidance: enforce invariant at boundary."));
    build_sse_or_err_response(StatusCode::OK, Some("text/event-stream"), payload)
}

async fn handle_gemini_sse(
    State(state): State<Arc<LoopbackProviderState>>,
    headers: HeaderMap,
    uri: axum::http::Uri,
    body: String,
) -> Response {
    let goog_key = header_ascii(&headers, "x-goog-api-key");
    state
        .calls
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(RecordedHttpCall {
            path: uri.to_string(),
            auth_header: None,
            api_key_header: None,
            goog_key_header: goog_key.clone(),
            body,
        });
    if goog_key.as_deref() != Some(state.expected_key.as_str()) {
        return build_sse_or_err_response(
            StatusCode::UNAUTHORIZED,
            None,
            "invalid x-goog-api-key".to_owned(),
        );
    }
    state.hit_count.fetch_add(1, Ordering::SeqCst);
    let payload = state
        .scripted_sse_bodies
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .pop_front()
        .unwrap_or_else(|| gemini_text_sse("Gemini cloud response verified."));
    build_sse_or_err_response(StatusCode::OK, Some("text/event-stream"), payload)
}

async fn handle_openai_sse(
    State(state): State<Arc<LoopbackProviderState>>,
    headers: HeaderMap,
    uri: axum::http::Uri,
    body: String,
) -> Response {
    let auth = header_ascii(&headers, "authorization");
    state
        .calls
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(RecordedHttpCall {
            path: uri.to_string(),
            auth_header: auth.clone(),
            api_key_header: None,
            goog_key_header: None,
            body,
        });
    let expected_bearer = format!("Bearer {}", state.expected_key);
    if auth.as_deref() != Some(expected_bearer.as_str()) {
        return build_sse_or_err_response(
            StatusCode::UNAUTHORIZED,
            None,
            "invalid bearer token".to_owned(),
        );
    }
    state.hit_count.fetch_add(1, Ordering::SeqCst);
    let payload = state
        .scripted_sse_bodies
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .pop_front()
        .unwrap_or_else(|| openai_text_sse("Cloud verifier finished."));
    build_sse_or_err_response(StatusCode::OK, Some("text/event-stream"), payload)
}

async fn spawn_loopback_router(router: Router) -> Result<String, Box<dyn Error>> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::debug!(error = %err, "loopback test server stopped");
        }
    });
    Ok(format!("http://127.0.0.1:{}", addr.port()))
}

#[derive(Debug)]
struct StaticEventsHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for StaticEventsHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct ScriptedLocalWorkerBackend {
    model_id: String,
    caps: BackendCaps,
    replies: Mutex<VecDeque<String>>,
    recorded_prompts: Mutex<Vec<String>>,
}

impl ScriptedLocalWorkerBackend {
    fn new(model_id: &str, replies: Vec<String>) -> Arc<Self> {
        Arc::new(Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::GpuVulkan,
            },
            replies: Mutex::new(replies.into()),
            recorded_prompts: Mutex::new(Vec::new()),
        })
    }

    fn recorded_prompts(&self) -> Vec<String> {
        self.recorded_prompts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl InferenceBackend for ScriptedLocalWorkerBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let mut joined = String::new();
        for msg in &req.messages {
            for part in &msg.content {
                if let ContentPart::Text(t) = part {
                    joined.push_str(t);
                    joined.push('\n');
                }
            }
        }
        self.recorded_prompts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(joined);
        let reply = self
            .replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| "Local worker final reply.".to_owned());
        let events = vec![TokenEvent::Content(reply), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(StaticEventsHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

async fn collect_backend_reply(
    backend: &Arc<dyn InferenceBackend>,
    prompt: &str,
) -> Result<String, String> {
    let req = GenerateRequest {
        messages: vec![flm_agent::Message::user(prompt)],
        max_tokens: Some(TokenCount::new(128)),
        ..GenerateRequest::default()
    };
    let mut stream = backend.generate(req).await?;
    let mut out = String::new();
    while let Some(ev) = stream.next_event().await {
        match ev {
            TokenEvent::Content(delta) => out.push_str(&delta),
            TokenEvent::Error(err) => return Err(err),
            TokenEvent::Finish => break,
            _ => {}
        }
    }
    Ok(out)
}

#[tokio::test]
async fn gate_r_1_vault_backed_multi_provider_keys_zero_plaintext_in_agent_toml_and_clean_delete()
-> Result<(), Box<dyn Error>> {
    let lock_guard = WAVE_R3_FFI_LOCK.lock().await;
    reset_app();

    let anthropic_provider = LoopbackProviderState::new(
        KEY_A_ANTHROPIC,
        vec![anthropic_text_sse("Anthropic authenticated via Key A")],
    );
    let anthropic_base_url = spawn_loopback_router(
        Router::new()
            .route("/v1/messages", post(handle_anthropic_sse))
            .with_state(Arc::clone(&anthropic_provider)),
    )
    .await?;

    let gemini_provider = LoopbackProviderState::new(
        KEY_B_CLOUD,
        vec![gemini_text_sse("Gemini authenticated via Key B")],
    );
    let gemini_base_url = spawn_loopback_router(
        Router::new()
            .route(
                "/v1beta/models/gemini-2.5-flash:streamGenerateContent",
                post(handle_gemini_sse),
            )
            .route(
                "/v1beta/models/gemini-2.5-flash",
                get(|| async { StatusCode::OK }),
            )
            .with_state(Arc::clone(&gemini_provider)),
    )
    .await?;

    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store_r3_vault");
    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some("empty_models".to_owned()),
        max_conversations: Some(8),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(128),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    let id_a = add_remote_catalogue_model(RemoteModelRegistrationDto {
        preset: "anthropic".to_owned(),
        endpoint_url: format!("{anthropic_base_url}/v1/messages"),
        remote_model_id: "claude-opus-4-6".to_owned(),
        display_name: Some("Claude Opus Vault".to_owned()),
        api_key: Some(KEY_A_ANTHROPIC.to_owned()),
        context_window: Some(200_000),
        supports_vision: Some(true),
        supports_audio: None,
        supports_video: None,
        supports_tools: Some(true),
        supports_thinking: Some(true),
        assign_active_tier: Some("large_cloud".to_owned()),
        use_case_tags: vec!["coding".to_owned()],
    })
    .await?;
    assert_eq!(id_a, ANTHROPIC_CATALOGUE_ID);

    let id_b = add_remote_catalogue_model(RemoteModelRegistrationDto {
        preset: "google".to_owned(),
        endpoint_url: format!("{gemini_base_url}/v1beta"),
        remote_model_id: "gemini-2.5-flash".to_owned(),
        display_name: Some("Gemini Flash Vault".to_owned()),
        api_key: Some(KEY_B_CLOUD.to_owned()),
        context_window: Some(1_000_000),
        supports_vision: Some(true),
        supports_audio: Some(true),
        supports_video: None,
        supports_tools: Some(true),
        supports_thinking: Some(true),
        assign_active_tier: Some("small_cloud".to_owned()),
        use_case_tags: vec!["general_chat".to_owned()],
    })
    .await?;
    assert_eq!(id_b, GEMINI_CATALOGUE_ID);

    let agent_toml_raw = std::fs::read_to_string(store_dir.join("agent.toml"))?;
    assert!(
        !agent_toml_raw.contains(KEY_A_ANTHROPIC),
        "agent.toml must contain ZERO occurrences of raw Anthropic API key:\n{agent_toml_raw}"
    );
    assert!(
        !agent_toml_raw.contains(KEY_B_CLOUD),
        "agent.toml must contain ZERO occurrences of raw Gemini API key:\n{agent_toml_raw}"
    );
    assert!(
        agent_toml_raw.contains("vault:flm_remote_model_api_key:anthropic/claude-opus-4-6"),
        "agent.toml must persist vault reference for Anthropic model:\n{agent_toml_raw}"
    );
    assert!(
        agent_toml_raw.contains("vault:flm_remote_model_api_key:google/gemini-2.5-flash"),
        "agent.toml must persist vault reference for Gemini model:\n{agent_toml_raw}"
    );

    let vault_path_str = store_dir
        .join("keystore_vault.enc")
        .to_string_lossy()
        .into_owned();
    let ciphertexts = vault_list_ciphertexts(vault_path_str.clone(), None)?;
    assert_eq!(ciphertexts.len(), 2);
    for entry in &ciphertexts {
        assert!(
            entry.ciphertext.starts_with(b"E0ENC"),
            "vault entry `{}` must be an E0ENC AES-256-GCM envelope",
            entry.wire_key
        );
    }
    assert_eq!(
        vault_read_secret(
            vault_path_str.clone(),
            "flm_remote_model_api_key:anthropic/claude-opus-4-6".to_owned(),
            None,
        )?
        .as_deref(),
        Some(KEY_A_ANTHROPIC)
    );
    assert_eq!(
        vault_read_secret(
            vault_path_str.clone(),
            "flm_remote_model_api_key:google/gemini-2.5-flash".to_owned(),
            None,
        )?
        .as_deref(),
        Some(KEY_B_CLOUD)
    );

    // Resolve both remote backends simultaneously and verify each sends its distinct provider key!
    let app = get_app()?;
    let backend_a = app
        .resolve_remote_or_peer_backend(ANTHROPIC_CATALOGUE_ID)
        .ok_or("missing resolved Anthropic backend")?;
    let backend_b = app
        .resolve_remote_or_peer_backend(GEMINI_CATALOGUE_ID)
        .ok_or("missing resolved Gemini backend")?;

    let reply_a = collect_backend_reply(&backend_a, "ping anthropic").await?;
    let reply_b = collect_backend_reply(&backend_b, "ping gemini").await?;
    assert!(reply_a.contains("Anthropic authenticated via Key A"));
    assert!(reply_b.contains("Gemini authenticated via Key B"));
    assert_eq!(anthropic_provider.hit_count.load(Ordering::SeqCst), 1);
    assert_eq!(gemini_provider.hit_count.load(Ordering::SeqCst), 1);
    let ant_calls = anthropic_provider.calls();
    assert_eq!(ant_calls[0].path, "/v1/messages");
    assert_eq!(
        ant_calls[0].api_key_header.as_deref(),
        Some(KEY_A_ANTHROPIC)
    );
    let gem_calls = gemini_provider.calls();
    assert_eq!(gem_calls[0].goog_key_header.as_deref(), Some(KEY_B_CLOUD));

    // Removing Anthropic model deletes Key A from keystore_vault.enc while preserving Key B!
    let removed = remove_remote_catalogue_model(ANTHROPIC_CATALOGUE_ID.to_owned()).await?;
    assert!(removed);
    assert_eq!(
        vault_read_secret(
            vault_path_str.clone(),
            "flm_remote_model_api_key:anthropic/claude-opus-4-6".to_owned(),
            None,
        )?,
        None,
        "remove_remote_catalogue_model must delete Key A from keystore_vault.enc"
    );
    assert_eq!(
        vault_read_secret(
            vault_path_str,
            "flm_remote_model_api_key:google/gemini-2.5-flash".to_owned(),
            None,
        )?
        .as_deref(),
        Some(KEY_B_CLOUD),
        "removing Anthropic model must preserve sibling Gemini Key B in vault"
    );

    drop(app);
    reset_app();
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn gate_r_2_hybrid_cloud_verifier_subagent_and_real_advisor_with_per_turn_reset()
-> Result<(), Box<dyn Error>> {
    let advisor_provider = LoopbackProviderState::new(
        KEY_A_ANTHROPIC,
        vec![
            anthropic_text_sse("Advisor A1: lock hierarchy verified."),
            anthropic_text_sse("Advisor A2: use bounded channel."),
            anthropic_text_sse("Advisor A3: turn 2 guidance alpha."),
            anthropic_text_sse("Advisor A4: turn 2 guidance beta."),
        ],
    );
    let advisor_base_url = spawn_loopback_router(
        Router::new()
            .route("/v1/messages", post(handle_anthropic_sse))
            .with_state(Arc::clone(&advisor_provider)),
    )
    .await?;

    let verifier_provider = LoopbackProviderState::new(
        KEY_B_CLOUD,
        vec![
            openai_report_to_parent_sse("Verifier subagent confirmed invariants on Server B"),
            openai_text_sse("Done."),
        ],
    );
    let verifier_base_url = spawn_loopback_router(
        Router::new()
            .route("/v1/chat/completions", post(handle_openai_sse))
            .with_state(Arc::clone(&verifier_provider)),
    )
    .await?;

    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store_r3_hybrid");
    let local_worker = ScriptedLocalWorkerBackend::new(
        LOCAL_WORKER_MODEL_ID,
        vec![
            // Turn 1 Step 0: spawn `verifier` subagent + 2 `consult_advisor` calls
            concat!(
                "<tool_call>{\"name\":\"spawn_subagent\",\"arguments\":{\"role\":\"verifier\",\"prompt\":\"Verify memory safety invariants\",\"wait\":true,\"timeout_ms\":5000}}</tool_call>\n",
                "<tool_call>{\"name\":\"consult_advisor\",\"arguments\":{\"question\":\"Verify lock order Q1\"}}</tool_call>\n",
                "<tool_call>{\"name\":\"consult_advisor\",\"arguments\":{\"question\":\"Verify channel bound Q2\"}}</tool_call>"
            )
            .to_owned(),
            // Turn 1 Step 1: final Turn 1 synthesis
            "Turn 1 complete with verifier and 2 advisor consultations.".to_owned(),
            // Turn 2 Step 0: 2 MORE `consult_advisor` calls (total = 4 > 3 across 2 turns!)
            concat!(
                "<tool_call>{\"name\":\"consult_advisor\",\"arguments\":{\"question\":\"Turn 2 architecture Q3\"}}</tool_call>\n",
                "<tool_call>{\"name\":\"consult_advisor\",\"arguments\":{\"question\":\"Turn 2 edge case Q4\"}}</tool_call>"
            )
            .to_owned(),
            // Turn 2 Step 1: final Turn 2 synthesis
            "Turn 2 complete with 2 more advisor consultations.".to_owned(),
        ],
    );

    let mut chat_cfg = ChatConfig::new(&store_dir);
    chat_cfg.auto_title = false;
    let local_dyn: Arc<dyn InferenceBackend> = local_worker.clone();
    let app = ChatApp::open(chat_cfg, local_dyn).await?;
    app.set_model_status(LOCAL_WORKER_MODEL_ID, flm_chat::ModelStatus::Ready, None)
        .await;

    // Upsert Server A (`large_cloud`) and Server B (`small_cloud`) via ChatApp directly —
    // plaintext `api_key` must automatically migrate into vault with 0 plaintext in agent.toml!
    let mut entry_a = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-opus-4-6",
        Some(KEY_A_ANTHROPIC.to_owned()),
        Some("Server A Advisor".to_owned()),
    )?;
    entry_a.endpoint_url = format!("{advisor_base_url}/v1/messages");
    app.upsert_remote_catalogue_model(entry_a, Some(ModelTierSlot::LargeCloud))
        .await?;

    let mut entry_b = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::OpenAi,
        "gpt-4.1-mini",
        Some(KEY_B_CLOUD.to_owned()),
        Some("Server B Verifier".to_owned()),
    )?;
    entry_b.endpoint_url = format!("{verifier_base_url}/v1/chat/completions");
    app.upsert_remote_catalogue_model(entry_b, Some(ModelTierSlot::SmallCloud))
        .await?;

    app.config_service()
        .apply(ConfigPatch::SubagentRoleTier {
            role: "verifier".to_owned(),
            slot: ModelTierSlot::SmallCloud,
        })
        .await?;

    let disk_toml = std::fs::read_to_string(store_dir.join("agent.toml"))?;
    assert!(!disk_toml.contains(KEY_A_ANTHROPIC));
    assert!(!disk_toml.contains(KEY_B_CLOUD));

    let conv_id = app.create(PresetId::assistant()).await?;

    // Unconfigured advisor model must fail loudly instead of silently calling local worker!
    let ghost_err = app
        .execute_slash_command(&conv_id, "/advisor ghost-nonexistent-model-999")
        .await;
    assert!(
        ghost_err.is_err(),
        "setting an unconfigured advisor model must fail loudly, got: {ghost_err:?}"
    );

    // Configure `/advisor large_cloud` -> routes to Server A (`anthropic/claude-opus-4-6`)!
    let set_adv = app
        .execute_slash_command(&conv_id, "/advisor large_cloud")
        .await?;
    assert!(matches!(
        set_adv,
        SlashCommandOutcome::AdvisorConfigured {
            advisor_model: Some(_),
            ..
        }
    ));

    // Turn 1: executes verifier subagent (Server B) + 2 advisor calls (Server A)
    let mut stream1 = app
        .send(
            conv_id.clone(),
            UserInput::text("Audit concurrency and consult advisor"),
        )
        .await?;
    let mut turn1_tool_errors = Vec::new();
    while let Some(ev) = stream1.next().await {
        match ev {
            ChatEvent::ToolResult { preview, ok, .. } if !ok => {
                turn1_tool_errors.push(preview);
            }
            ChatEvent::Done { .. } => break,
            ChatEvent::Error(err) => return Err(format!("Turn 1 error: {err}").into()),
            _ => {}
        }
    }
    assert!(
        turn1_tool_errors.is_empty(),
        "Turn 1 tool calls must succeed without errors, got: {turn1_tool_errors:?} (verifier_hits={}, advisor_hits={}, local_calls={})",
        verifier_provider.hit_count.load(Ordering::SeqCst),
        advisor_provider.hit_count.load(Ordering::SeqCst),
        local_worker.recorded_prompts().len(),
    );
    assert!(
        verifier_provider.hit_count.load(Ordering::SeqCst) >= 1,
        "spawn_subagent(role=\"verifier\") must hit Server B (small_cloud)"
    );
    assert_eq!(
        advisor_provider.hit_count.load(Ordering::SeqCst),
        2,
        "Turn 1 consult_advisor calls must hit Server A (large_cloud) twice"
    );

    // Verify ZERO advisor or verifier prompts leaked to the local worker!
    for local_prompt in local_worker.recorded_prompts() {
        assert!(
            !local_prompt.contains("[ADVISOR_CONSULTATION"),
            "advisor consultation must NEVER leak to local worker, got prompt:\n{local_prompt}"
        );
        assert!(
            !local_prompt.contains("<subagent_identity>"),
            "cloud verifier subagent must NEVER leak to local worker, got prompt:\n{local_prompt}"
        );
    }

    // Turn 2: executes 2 MORE consult_advisor calls (4 total across session, 2 per turn!)
    let mut stream2 = app
        .send(
            conv_id.clone(),
            UserInput::text("Follow-up turn consulting advisor twice more"),
        )
        .await?;
    let mut turn2_tool_errors = Vec::new();
    while let Some(ev) = stream2.next().await {
        match ev {
            ChatEvent::ToolResult { preview, ok, .. } if !ok => {
                turn2_tool_errors.push(preview);
            }
            ChatEvent::Done { .. } => break,
            ChatEvent::Error(err) => return Err(format!("Turn 2 error: {err}").into()),
            _ => {}
        }
    }
    assert!(
        turn2_tool_errors.is_empty(),
        "Turn 2 consult_advisor calls #3 and #4 must succeed after per-turn reset, got errors: {turn2_tool_errors:?}"
    );
    assert_eq!(
        advisor_provider.hit_count.load(Ordering::SeqCst),
        4,
        "all 4 advisor consultations across Turn 1 and Turn 2 must hit Server A"
    );
    assert_eq!(
        app.inner()
            .execution_context
            .advisor_tracker
            .total_consultations(),
        4
    );

    Ok(())
}

#[tokio::test]
async fn gate_r_3_concurrent_turn_tier_routing_preserves_strict_remote_and_btw_rewind_honesty()
-> Result<(), Box<dyn Error>> {
    let server_cloud = LoopbackProviderState::new(
        KEY_B_CLOUD,
        vec![
            openai_text_sse("Cloud turn reply on small_cloud."),
            openai_text_sse("Ephemeral cloud btw reply."),
        ],
    );
    let server_cloud_url = spawn_loopback_router(
        Router::new()
            .route("/v1/chat/completions", post(handle_openai_sse))
            .with_state(Arc::clone(&server_cloud)),
    )
    .await?;

    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store_r3_routing");
    let local_worker = ScriptedLocalWorkerBackend::new(
        LOCAL_WORKER_MODEL_ID,
        vec![
            "Local conv turn 1 reply.".to_owned(),
            "Local conv turn 2 reply still on local!".to_owned(),
        ],
    );

    let mut chat_cfg = ChatConfig::new(&store_dir);
    chat_cfg.auto_title = false;
    let local_dyn: Arc<dyn InferenceBackend> = local_worker.clone();
    let app = ChatApp::open(chat_cfg, local_dyn).await?;
    app.set_model_status(LOCAL_WORKER_MODEL_ID, flm_chat::ModelStatus::Ready, None)
        .await;
    app.inner()
        .backend_router
        .set_failover_policy(FailoverPolicy::StrictRemote);

    let mut cloud_entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::OpenAi,
        "gpt-4.1-mini",
        Some(KEY_B_CLOUD.to_owned()),
        Some("Cloud Small".to_owned()),
    )?;
    cloud_entry.endpoint_url = format!("{server_cloud_url}/v1/chat/completions");
    app.upsert_remote_catalogue_model(cloud_entry, Some(ModelTierSlot::SmallCloud))
        .await?;

    let conv_local = app.create(PresetId::assistant()).await?;
    let conv_cloud = app.create(PresetId::assistant()).await?;

    // 1. Run local turn on conv_local
    let mut s_local_1 = app
        .send(conv_local.clone(), UserInput::text("Hello local worker"))
        .await?;
    while let Some(ev) = s_local_1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    // 2. Run cloud-routed turn on conv_cloud via `tier:small_cloud`
    let mut s_cloud = app
        .send(
            conv_cloud.clone(),
            UserInput::text("Hello small_cloud").with_model_override("tier:small_cloud"),
        )
        .await?;
    while let Some(ev) = s_cloud.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    assert_eq!(server_cloud.hit_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        app.inner().backend_router.failover_policy(),
        FailoverPolicy::StrictRemote,
        "per-turn cloud tier routing must NEVER clobber FailoverPolicy::StrictRemote"
    );
    assert_eq!(
        app.inner().backend_router.active_backend().model_id(),
        LOCAL_WORKER_MODEL_ID,
        "per-turn cloud tier routing must NEVER clobber global BackendRouter.active"
    );

    // 3. Subsequent plain turn on conv_local still runs on local worker without clobbering!
    let mut s_local_2 = app
        .send(conv_local.clone(), UserInput::text("Second local turn"))
        .await?;
    while let Some(ev) = s_local_2.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(local_worker.recorded_prompts().len(), 2);

    // 4. `/btw` on Remote `conv_cloud`: preserves Role::System AND reports 0 fake reused_prefix_tokens!
    let btw_out = app
        .execute_slash_command(&conv_cloud, "/btw summarize cloud answer")
        .await?;
    match btw_out {
        SlashCommandOutcome::BtwAnswer {
            answer,
            reused_prefix_tokens,
            ..
        } => {
            assert!(answer.contains("Ephemeral cloud btw reply"));
            assert_eq!(
                reused_prefix_tokens, 0,
                "Remote /btw without provider cached-token report must NOT fabricate local radix reused_prefix_tokens"
            );
        }
        other => return Err(format!("expected BtwAnswer, got {other:?}").into()),
    }
    let cloud_calls = server_cloud.calls();
    assert_eq!(cloud_calls.len(), 2);
    assert_eq!(
        cloud_calls[1].auth_header.as_deref(),
        Some(format!("Bearer {KEY_B_CLOUD}").as_str())
    );
    let btw_body: serde_json::Value = serde_json::from_str(&cloud_calls[1].body)?;
    let has_system_msg = btw_body
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|msgs| {
            msgs.iter()
                .any(|m| m.get("role").and_then(serde_json::Value::as_str) == Some("system"))
        });
    assert!(
        has_system_msg,
        "/btw on Remote conversation must preserve Role::System message in request"
    );

    // 5. `/rewind` `SummarizeRange` on oversized messages actually reduces token/char footprint!
    let ws_dir = temp.path().join("rewind_ws");
    std::fs::create_dir_all(&ws_dir)?;
    let cp_store = WorkspaceCheckpointStore::new(None, true);
    let bookmarks = BookmarkStore::new();
    let _bm_id = bookmarks.add(
        BookmarkKind::Constraint {
            source: "spec".to_owned(),
        },
        "Keep StrictRemote",
        "Never clobber StrictRemote",
        1,
    );
    let mut bloated_tree = ConversationTree::new(
        flm_chat::ConversationId::new("conv_bloat"),
        PresetId::assistant(),
    );
    let u1 = bloated_tree.append_user_message("A".repeat(6_000), Vec::new())?;
    let _a1 = bloated_tree.append_assistant_message("B".repeat(6_000))?;
    let raw_total_chars: usize = bloated_tree
        .active_messages()
        .iter()
        .map(|m| {
            m.content
                .iter()
                .map(|p| match p {
                    ContentPart::Text(t) => t.len(),
                    _ => 0,
                })
                .sum::<usize>()
        })
        .sum();
    let rewind_out = execute_rewind(
        &mut bloated_tree,
        &u1,
        RewindMode::SummarizeRange {
            direction: SummarizeDirection::FromHere,
            focus_instructions: Some("preserve key invariants".to_owned()),
        },
        &ws_dir,
        &cp_store,
        Some(&bookmarks),
    )?;
    let summary_id = rewind_out
        .injected_node_id
        .ok_or("missing SummarizeRange node")?;
    let compacted_text = bloated_tree
        .nodes
        .get(&summary_id)
        .ok_or("missing summary node in tree")?
        .content_text();
    assert!(compacted_text.contains("<range_summary>"));
    assert!(compacted_text.contains("Keep StrictRemote"));
    assert!(
        compacted_text.len().saturating_mul(3) < raw_total_chars,
        "SummarizeRange must genuinely compact oversized messages (raw={raw_total_chars}, compacted={})",
        compacted_text.len()
    );

    Ok(())
}

#[tokio::test]
async fn gate_r_4_encrypted_flmstate_roundtrips_model_tiers_goals_nested_vfs_and_rejects_traversal()
-> Result<(), Box<dyn Error>> {
    let src_temp = tempfile::tempdir()?;
    let dst_temp = tempfile::tempdir()?;
    let web_temp = tempfile::tempdir()?;

    let local_worker = ScriptedLocalWorkerBackend::new(LOCAL_WORKER_MODEL_ID, Vec::new());
    let local_dyn: Arc<dyn InferenceBackend> = local_worker;
    let src_app = ChatApp::open(ChatConfig::new(src_temp.path()), Arc::clone(&local_dyn)).await?;

    let mut anthropic_entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-opus-4-6",
        Some(KEY_A_ANTHROPIC.to_owned()),
        Some("Portable Opus".to_owned()),
    )?;
    anthropic_entry.endpoint_url = "https://api.anthropic.com/v1/messages".to_owned();
    src_app
        .upsert_remote_catalogue_model(anthropic_entry, Some(ModelTierSlot::LargeCloud))
        .await?;

    let mut openai_entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::OpenAi,
        "gpt-4.1-mini",
        Some(KEY_B_CLOUD.to_owned()),
        Some("Portable Mini".to_owned()),
    )?;
    openai_entry.endpoint_url = "https://api.openai.com/v1/chat/completions".to_owned();
    src_app
        .upsert_remote_catalogue_model(openai_entry, Some(ModelTierSlot::SmallCloud))
        .await?;

    src_app
        .config_service()
        .apply(ConfigPatch::SubagentRoleTier {
            role: "coder".to_owned(),
            slot: ModelTierSlot::LargeCloud,
        })
        .await?;

    let conv_id = src_app.create(PresetId::assistant()).await?;
    let _goal_res = src_app
        .execute_slash_command(&conv_id, "/goal set ship wave r3 handoff cleanly")
        .await?;

    // Write nested file into BoxVfs (`src/sub/file.rs`)
    let vfs = &src_app.inner().runtime_persistence.box_vfs;
    let vfs_root = vfs.root_path().trim_end_matches('/').to_owned();
    vfs.create_dir_all(&format!("{vfs_root}/src/sub"))?;
    let nested_content = b"pub const HANDOFF_OK: bool = true;\n";
    vfs.write_file(&format!("{vfs_root}/src/sub/file.rs"), nested_content)?;

    let bundle_key = StorageKey::from_bytes([0x5C_u8; 32]);
    let encrypted_bytes = src_app
        .export_encrypted_state_bundle(StateExportOptions::default(), &bundle_key)
        .await?;

    let decoded =
        FlmStateExportBundle::from_encrypted_flmstate_bytes(&encrypted_bytes, &bundle_key)?;
    let serialized_cfg = serde_json::to_string(&decoded.config)?;
    assert!(
        !serialized_cfg.contains(KEY_A_ANTHROPIC) && !serialized_cfg.contains(KEY_B_CLOUD),
        "exported bundle.config must contain ZERO plaintext API keys: {serialized_cfg}"
    );
    assert_eq!(decoded.config.model_tiers.remote_models.len(), 2);
    assert_eq!(
        decoded
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        Some(ANTHROPIC_CATALOGUE_ID)
    );
    assert_eq!(
        decoded
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::SmallCloud),
        Some(OPENAI_SMALL_CATALOGUE_ID)
    );
    assert_eq!(
        decoded.config.model_tiers.subagent_tier_for_role("coder"),
        ModelTierSlot::LargeCloud
    );
    assert!(
        !decoded.goal_summaries.is_empty(),
        "exported bundle must include real persisted goal_summaries"
    );
    assert_eq!(
        decoded
            .box_vfs_files
            .get("src/sub/file.rs")
            .map(Vec::as_slice),
        Some(&nested_content[..]),
        "exported box_vfs_files must preserve nested forward-slash relative path `src/sub/file.rs`"
    );

    // Import onto a clean destination ChatApp!
    let dst_app = ChatApp::open(ChatConfig::new(dst_temp.path()), local_dyn).await?;
    let import_summary = dst_app
        .import_encrypted_state_bundle(&encrypted_bytes, StateImportPolicy::ReplaceAll, &bundle_key)
        .await?;
    assert_eq!(import_summary.conversations_imported, 1);

    let dst_cfg = dst_app.config_snapshot();
    assert_eq!(dst_cfg.model_tiers.remote_models.len(), 2);
    assert_eq!(
        dst_cfg.model_tiers.active.get(ModelTierSlot::LargeCloud),
        Some(ANTHROPIC_CATALOGUE_ID)
    );
    assert_eq!(
        dst_cfg.model_tiers.active.get(ModelTierSlot::SmallCloud),
        Some(OPENAI_SMALL_CATALOGUE_ID)
    );
    assert_eq!(
        dst_cfg.model_tiers.subagent_tier_for_role("coder"),
        ModelTierSlot::LargeCloud
    );
    let dst_toml_raw = std::fs::read_to_string(dst_temp.path().join("agent.toml"))?;
    assert!(!dst_toml_raw.contains(KEY_A_ANTHROPIC));
    assert!(!dst_toml_raw.contains(KEY_B_CLOUD));

    // Verify goal_summaries restored onto dst_app!
    let goal_view = dst_app
        .execute_slash_command(&conv_id, "/goal view")
        .await?;
    let SlashCommandOutcome::Message(goal_msg) = goal_view else {
        return Err(format!("expected /goal view Message, got {goal_view:?}").into());
    };
    assert!(
        goal_msg.contains("ship wave r3 handoff cleanly"),
        "restored ChatApp must recover imported goal summary, got: {goal_msg}"
    );

    // Verify nested BoxVfs file restored both in BoxVfs and workspace_files/src/sub/file.rs!
    let dst_vfs = &dst_app.inner().runtime_persistence.box_vfs;
    let dst_vfs_root = dst_vfs.root_path().trim_end_matches('/').to_owned();
    assert_eq!(
        dst_vfs.read_file(&format!("{dst_vfs_root}/src/sub/file.rs"))?,
        nested_content
    );
    assert_eq!(
        std::fs::read(
            dst_temp
                .path()
                .join("workspace_files")
                .join("src")
                .join("sub")
                .join("file.rs")
        )?,
        nested_content
    );

    // Verify `../escape.txt` traversal is STRICTLY REJECTED on both desktop/mobile and web targets!
    let mut malicious_bundle = decoded;
    malicious_bundle.manifest.includes_secrets = false;
    malicious_bundle
        .box_vfs_files
        .insert("../escape.txt".to_owned(), b"pwned".to_vec());
    let malicious_encrypted = malicious_bundle.to_encrypted_flmstate_bytes(&bundle_key)?;
    let traversal_err = dst_app
        .import_encrypted_state_bundle(
            &malicious_encrypted,
            StateImportPolicy::MergeKeepNewer,
            &bundle_key,
        )
        .await
        .expect_err("`../escape.txt` in box_vfs_files must be rejected on ChatApp import");
    assert!(
        matches!(traversal_err, ChatError::InvalidArgument { .. }),
        "expected InvalidArgument for traversal path, got: {traversal_err:?}"
    );
    assert!(!dst_temp.path().join("escape.txt").exists());
    assert!(
        !dst_temp
            .path()
            .join("workspace_files")
            .join("escape.txt")
            .exists()
    );

    let malicious_unencrypted = malicious_bundle.to_flmstate_bytes()?;
    let shared_db = SharedHostDatabase::new();
    let web_conv_store = HostCallbackConversationStore::from_shared_host_db(&shared_db);
    let web_ledger = OpfsIndexedDbLedgerStore::open_in_dir(web_temp.path())?;
    let web_traversal_err = import_state_bundle_to_web_or_mobile_target(
        &malicious_unencrypted,
        StateImportPolicy::ReplaceAll,
        &web_conv_store,
        &web_ledger,
        web_temp.path(),
    )
    .await
    .expect_err("`../escape.txt` must also be rejected on web/mobile target import");
    assert!(matches!(
        web_traversal_err,
        ChatError::InvalidArgument { .. }
    ));

    Ok(())
}

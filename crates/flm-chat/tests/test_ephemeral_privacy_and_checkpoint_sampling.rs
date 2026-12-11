// verification-level: V1
#![forbid(unsafe_code)]
//! Tests for orthogonal ephemeral session privacy (`[ext]."session.ephemeral"` +
//! `SessionExecutionMode::Anonymous`) and checkpoint `generation_config.json` sampling defaults
//! (`per_model > global override > specialist preset > checkpoint default_sampling > assistant default`).

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ExecutionPath, GENERATION_CONFIG_JSON_FILENAME, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, ModelDefaultSampling, NextEventFuture, TokenCount,
    TokenEvent,
};
use flm_chat::{
    BackendRouter, ChatApp, ChatConfig, ChatEvent, ModelEntry, ModelStatus, Page, Preset, PresetId,
    SessionExecutionMode, UserInput,
    turn_prompt::{derive_turn_session, prepare_turn_request},
};
use flm_config::{
    ConfigPatch,
    ext_registry::{SESSION_EPHEMERAL, is_session_ephemeral_enabled},
};

#[derive(Debug)]
struct VecStreamHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for VecStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct ScriptedSamplingBackend {
    model_id: String,
    caps: BackendCaps,
    ckpt_sampling: Option<ModelDefaultSampling>,
    responses: Vec<String>,
    cursor: AtomicUsize,
    recorded_requests: Mutex<Vec<GenerateRequest>>,
}

impl ScriptedSamplingBackend {
    fn new(
        model_id: &str,
        execution_path: ExecutionPath,
        supports_reasoning: bool,
        ckpt_sampling: Option<ModelDefaultSampling>,
        responses: Vec<String>,
    ) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning,
                supports_tools: true,
                max_context_length: TokenCount::new(16_384),
                execution_path,
            },
            ckpt_sampling,
            responses,
            cursor: AtomicUsize::new(0),
            recorded_requests: Mutex::new(Vec::new()),
        }
    }
}

#[cfg(test)]
impl InferenceBackend for ScriptedSamplingBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn default_sampling(&self) -> Option<ModelDefaultSampling> {
        self.ckpt_sampling
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.recorded_requests
            .lock()
            .expect("recorded_requests mutex must not be poisoned")
            .push(req);
        let idx = self.cursor.fetch_add(1, Ordering::SeqCst);
        let text = self
            .responses
            .get(idx)
            .cloned()
            .unwrap_or_else(|| "Ephemeral acknowledgement.".to_owned());
        let mut events = VecDeque::new();
        events.push_back(TokenEvent::content_with_token_id(text, Some(1)));
        events.push_back(TokenEvent::Finish);
        let handle: Box<dyn GenerationHandle> = Box::new(VecStreamHandle { events });
        Box::pin(async move { Ok(handle) })
    }
}

#[cfg(test)]
async fn open_test_app_with_mode_and_ephemeral(
    store_dir: &std::path::Path,
    work_dir: &std::path::Path,
    mode: SessionExecutionMode,
    ephemeral: Option<&str>,
    backend: Arc<ScriptedSamplingBackend>,
) -> ChatApp {
    let mut cfg = ChatConfig::new(store_dir);
    cfg.workdir = work_dir.to_path_buf();
    cfg.agent_config.sandbox.app_local_root = work_dir.to_string_lossy().into_owned();
    cfg.agent_config.execution.default_mode = mode;
    cfg.agent_config.backends.local.default_model = Some(backend.model_id.clone());
    if let Some(val) = ephemeral {
        SESSION_EPHEMERAL
            .set(&mut cfg.agent_config.ext, val.to_owned())
            .expect("set [ext].session.ephemeral");
    }
    let app = ChatApp::open(cfg, backend.clone())
        .await
        .expect("open ChatApp");
    let mut patches = vec![ConfigPatch::DefaultSessionMode(mode)];
    if let Some(val) = ephemeral {
        patches.push(ConfigPatch::ExtSet {
            key: SESSION_EPHEMERAL.key_name().expect("ext key"),
            value: toml::Value::String(val.to_owned()),
        });
    }
    app.config_service()
        .apply(ConfigPatch::Batch(patches))
        .await
        .expect("apply live mode + session.ephemeral patch");
    app.catalogue()
        .write()
        .await
        .register_model(ModelEntry::new(
            &backend.model_id,
            work_dir.to_path_buf(),
            ModelStatus::Ready,
            0,
            None,
        ));
    app
}

async fn drain_turn(mut stream: flm_chat::TurnStream) -> Vec<ChatEvent> {
    let mut out = Vec::new();
    let deadline = std::time::Duration::from_secs(10);
    while let Ok(Some(ev)) = tokio::time::timeout(deadline, stream.next()).await {
        let is_terminal = matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_));
        out.push(ev);
        if is_terminal {
            break;
        }
    }
    out
}

#[test]
fn test_session_ephemeral_ext_key_validation() {
    let mut table = flm_config::ExtTable::default();
    assert!(!is_session_ephemeral_enabled(&table));
    SESSION_EPHEMERAL
        .set(&mut table, "true".to_owned())
        .expect("accept 'true'");
    assert!(is_session_ephemeral_enabled(&table));
    SESSION_EPHEMERAL
        .set(&mut table, "false".to_owned())
        .expect("accept 'false'");
    assert!(!is_session_ephemeral_enabled(&table));
    assert!(
        SESSION_EPHEMERAL
            .set(&mut table, "sometimes".to_owned())
            .is_err(),
        "invalid session.ephemeral value must fail loudly"
    );
    assert!(
        flm_config::ExtKeyName::parse("session.autoresume").is_err(),
        "first-class [session] keys must still be rejected in [ext]"
    );
}

#[tokio::test]
async fn test_plan_read_only_plus_session_ephemeral_blocks_writes_and_saves_nothing_to_disk() {
    let store_tmp = tempfile::tempdir().expect("store tempdir");
    let work_tmp = tempfile::tempdir().expect("work tempdir");
    std::fs::write(work_tmp.path().join("notes.txt"), "public note\n").expect("seed notes.txt");

    let backend = Arc::new(ScriptedSamplingBackend::new(
        "mock-plan-ephemeral",
        ExecutionPath::Mock,
        true,
        None,
        vec![
            "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"blocked.txt\",\"content\":\"nope\"}}</tool_call>".to_owned(),
            "Blocked as expected in read-only plan mode.".to_owned(),
        ],
    ));

    let app = open_test_app_with_mode_and_ephemeral(
        store_tmp.path(),
        work_tmp.path(),
        SessionExecutionMode::PlanReadOnly,
        Some("true"),
        backend.clone(),
    )
    .await;

    let conv = app
        .create(PresetId::assistant())
        .await
        .expect("create ephemeral conversation");
    assert!(app.is_session_ephemeral(&conv, SessionExecutionMode::PlanReadOnly));
    assert!(app.is_conversation_ephemeral(&conv));

    let events = drain_turn(
        app.send(conv.clone(), UserInput::text("Try writing blocked.txt"))
            .await
            .expect("send turn"),
    )
    .await;

    // 1. PlanReadOnly MUST still block mutating tools!
    assert!(
        !work_tmp.path().join("blocked.txt").exists(),
        "PlanReadOnly + session.ephemeral=true must block write_file"
    );
    let saw_denied_tool = events
        .iter()
        .any(|ev| matches!(ev, ChatEvent::ToolResult { ok: false, .. }));
    assert!(saw_denied_tool, "expected denied tool event in {events:?}");

    // 2. In-RAM conversation remains readable during the live session.
    let live_tree = app
        .get_conversation(&conv)
        .await
        .expect("load live ephemeral tree");
    assert!(live_tree.active_messages().len() >= 2);

    // 3. Zero persistence to disk: reopening a fresh ChatApp on the same store_dir sees 0 conversations!
    drop(app);
    let reopened = open_test_app_with_mode_and_ephemeral(
        store_tmp.path(),
        work_tmp.path(),
        SessionExecutionMode::Standard,
        Some("false"),
        backend,
    )
    .await;
    let persisted = reopened
        .conversations(Page {
            offset: 0,
            limit: 50,
        })
        .await
        .expect("list persisted conversations");
    assert!(
        persisted.is_empty(),
        "PlanReadOnly + session.ephemeral=true must persist zero conversations to disk, found: {persisted:?}"
    );
    assert!(
        reopened.get_conversation(&conv).await.is_err(),
        "ephemeral conversation snapshot must not exist on disk"
    );
}

#[tokio::test]
async fn test_yolo_plus_ephemeral_and_anonymous_backwards_compat_save_nothing_to_disk() {
    let store_tmp = tempfile::tempdir().expect("store tempdir");
    let work_tmp = tempfile::tempdir().expect("work tempdir");
    let vault_dir = store_tmp.path().join("vault");

    let backend = Arc::new(ScriptedSamplingBackend::new(
        "mock-yolo-ephemeral",
        ExecutionPath::Mock,
        true,
        None,
        vec![
            concat!(
                "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"created.txt\",\"content\":\"yolo-ok\"}}</tool_call>",
                "<tool_call>{\"name\":\"memory_put\",\"arguments\":{\"key\":\"secret_note\",\"value\":\"ram-only\"}}</tool_call>"
            )
            .to_owned(),
            "Wrote workspace file without persisting session.".to_owned(),
            "Anonymous reply kept purely in RAM.".to_owned(),
        ],
    ));

    let app = open_test_app_with_mode_and_ephemeral(
        store_tmp.path(),
        work_tmp.path(),
        SessionExecutionMode::Yolo,
        Some("true"),
        backend.clone(),
    )
    .await;
    app.attach_workspace_memory_vault(&vault_dir)
        .expect("attach memory vault");

    let yolo_conv = app
        .create(PresetId::assistant())
        .await
        .expect("create yolo ephemeral conversation");
    assert!(app.is_session_ephemeral(&yolo_conv, SessionExecutionMode::Yolo));

    let yolo_events = drain_turn(
        app.send(yolo_conv.clone(), UserInput::text("Create created.txt"))
            .await
            .expect("send yolo turn"),
    )
    .await;
    assert!(
        yolo_events
            .iter()
            .any(|ev| matches!(ev, ChatEvent::Done { .. })),
        "Yolo turn must complete without blocking on approvals: {yolo_events:?}"
    );
    assert_eq!(
        std::fs::read_to_string(work_tmp.path().join("created.txt")).expect("read created.txt"),
        "yolo-ok",
        "Yolo + session.ephemeral=true must auto-approve safe workspace writes"
    );
    assert!(
        app.memory_store().get("secret_note").is_none(),
        "ephemeral session memory_put must not write to durable file-backed MemoryStore"
    );

    // Verify `SessionExecutionMode::Anonymous` remains 100% backwards-compatible when `session.ephemeral == "false"`.
    drop(app);
    let anon_app = open_test_app_with_mode_and_ephemeral(
        store_tmp.path(),
        work_tmp.path(),
        SessionExecutionMode::Anonymous,
        Some("false"),
        backend.clone(),
    )
    .await;
    let anon_conv = anon_app
        .create(PresetId::assistant())
        .await
        .expect("create anonymous conversation");
    assert!(anon_app.is_session_ephemeral(&anon_conv, SessionExecutionMode::Anonymous));
    assert!(
        !anon_app.is_session_ephemeral(
            &flm_chat::ConversationId::new("standard-conv"),
            SessionExecutionMode::Standard
        ),
        "non-anonymous conversation with session.ephemeral=false must remain persistent"
    );
    let anon_tree = anon_app
        .get_conversation(&anon_conv)
        .await
        .expect("get anon tree");
    let resolved = derive_turn_session(anon_app.inner(), &anon_tree.preset, &anon_tree, None).await;
    assert_eq!(resolved.mode, SessionExecutionMode::Anonymous);
    assert_eq!(resolved.request_session_id, None);

    let _anon_events = drain_turn(
        anon_app
            .send(anon_conv.clone(), UserInput::text("Incognito question"))
            .await
            .expect("send anonymous turn"),
    )
    .await;
    drop(anon_app);

    // Reopen in normal Standard mode: NEITHER the Yolo+ephemeral NOR Anonymous conversation touched disk!
    let verify_app = open_test_app_with_mode_and_ephemeral(
        store_tmp.path(),
        work_tmp.path(),
        SessionExecutionMode::Standard,
        Some("false"),
        backend,
    )
    .await;
    let disk_convs = verify_app
        .conversations(Page {
            offset: 0,
            limit: 50,
        })
        .await
        .expect("list disk conversations");
    assert!(
        disk_convs.is_empty(),
        "neither Yolo+ephemeral nor Anonymous may persist to disk, found: {disk_convs:?}"
    );
    assert!(verify_app.get_conversation(&yolo_conv).await.is_err());
    assert!(verify_app.get_conversation(&anon_conv).await.is_err());
}

#[tokio::test]
async fn test_checkpoint_generation_config_sampling_defaults_and_full_precedence_chain() {
    // 1. Load `ModelDefaultSampling` directly from a checkpoint's `generation_config.json`.
    let ckpt_dir = tempfile::tempdir().expect("checkpoint tempdir");
    assert_eq!(ModelDefaultSampling::from_model_dir(ckpt_dir.path()), None);

    std::fs::write(
        ckpt_dir.path().join(GENERATION_CONFIG_JSON_FILENAME),
        r#"{
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "repetition_penalty": 1.05,
            "min_p": 0.05
        }"#,
    )
    .expect("write generation_config.json");

    let ckpt_defaults = ModelDefaultSampling::from_model_dir(ckpt_dir.path())
        .expect("parse generation_config.json sampling defaults");
    assert!((ckpt_defaults.temperature.expect("temp") - 0.6).abs() < 1e-5);
    assert!((ckpt_defaults.top_p.expect("top_p") - 0.95).abs() < 1e-5);
    assert_eq!(ckpt_defaults.top_k, Some(20));
    assert!((ckpt_defaults.repetition_penalty.expect("rep") - 1.05).abs() < 1e-5);
    assert!((ckpt_defaults.min_p.expect("min_p") - 0.05).abs() < 1e-5);

    // 2. Verify `BackendRouter` forwards `default_sampling()`.
    let model_a = Arc::new(ScriptedSamplingBackend::new(
        "checkpoint-alpha",
        ExecutionPath::GpuVulkan,
        true,
        Some(ckpt_defaults),
        Vec::new(),
    ));
    let router = BackendRouter::new(model_a.clone());
    assert_eq!(router.default_sampling(), Some(ckpt_defaults));

    // 3. Open ChatApp with default `SamplingConfig` and verify full precedence:
    //    `per_model > global override > specialist preset > checkpoint default_sampling > assistant default`.
    let store_tmp = tempfile::tempdir().expect("store tempdir");
    let mut cfg = ChatConfig::new(store_tmp.path());
    cfg.agent_config.backends.local.default_model = Some("checkpoint-alpha".to_owned());
    let app = ChatApp::open(cfg, model_a)
        .await
        .expect("open ChatApp with checkpoint defaults");

    let conv_asst = app
        .create(PresetId::assistant())
        .await
        .expect("create asst");
    let mut tree_asst = app.get_conversation(&conv_asst).await.expect("get asst");
    tree_asst
        .append_user_message("Explain borrow checking".to_owned(), Vec::new())
        .expect("append user msg");

    // 3a. Default `assistant` preset inherits checkpoint `generation_config.json` defaults!
    let req_asst =
        prepare_turn_request(app.inner(), &PresetId::assistant(), &tree_asst, None).await;
    assert!((req_asst.temperature - 0.6).abs() < 1e-5, "{req_asst:?}");
    assert!((req_asst.top_p - 0.95).abs() < 1e-5, "{req_asst:?}");
    assert_eq!(req_asst.top_k, Some(20));
    assert!((req_asst.repetition_penalty.expect("rep") - 1.05).abs() < 1e-5);
    assert!((req_asst.min_p.expect("min_p") - 0.05).abs() < 1e-5);

    // 3b. Custom registered specialist presets override checkpoint `default_sampling`!
    let custom_coder_id = PresetId::new("custom_coder");
    let custom_coder_preset = Preset::from_agent_profile(
        &custom_coder_id,
        &flm_config::AgentProfileConfig {
            name: "Custom Coder".to_owned(),
            description: "Systems engineering preset".to_owned(),
            mode: flm_config::AgentProfileMode::Primary,
            model: None,
            temperature: Some(0.2),
            top_p: Some(0.95),
            thinking_budget: None,
            max_tokens: Some(8192),
            max_steps: None,
            execution_mode: None,
            allow_file_mutations: true,
            allowed_tools: Vec::new(),
            denied_tools: Vec::new(),
            permissions: std::collections::BTreeMap::new(),
            system_prompt: Some("Write clean, idiomatic code.".to_owned()),
            source_path: None,
            isolation: flm_config::AgentIsolationMode::None,
            memory_scope: flm_config::AgentMemoryScope::None,
            background: false,
            effort: None,
        },
    );
    let custom_reviewer_id = PresetId::new("custom_reviewer");
    let mut custom_reviewer_preset = Preset::default_assistant();
    custom_reviewer_preset.id = custom_reviewer_id.clone();
    custom_reviewer_preset.name = "Custom Reviewer".to_owned();
    custom_reviewer_preset.temperature = 0.18;
    custom_reviewer_preset.top_p = 0.88;
    custom_reviewer_preset.top_k = None;
    custom_reviewer_preset.min_p = None;
    {
        let mut presets = app.presets().write().await;
        presets.register(custom_coder_preset.clone());
        presets.register(custom_reviewer_preset.clone());
    }

    let req_coder = prepare_turn_request(app.inner(), &custom_coder_id, &tree_asst, None).await;
    assert!((req_coder.temperature - custom_coder_preset.temperature).abs() < 1e-5);
    assert!((req_coder.top_p - custom_coder_preset.top_p).abs() < 1e-5);
    assert_eq!(req_coder.top_k, Some(40));
    assert_eq!(req_coder.repetition_penalty, None);
    assert!((req_coder.min_p.expect("preserved base min_p") - 0.1).abs() < 1e-5);

    let req_reviewer =
        prepare_turn_request(app.inner(), &custom_reviewer_id, &tree_asst, None).await;
    assert!((req_reviewer.temperature - custom_reviewer_preset.temperature).abs() < 1e-5);
    assert!((req_reviewer.top_p - custom_reviewer_preset.top_p).abs() < 1e-5);
    assert_eq!(req_reviewer.top_k, None);
    assert_eq!(req_reviewer.min_p, None);

    // 3c. Explicit user global `[sampling]` overrides checkpoint `default_sampling` AND specialist preset!
    app.config_service()
        .apply(ConfigPatch::SamplingDefaults {
            temperature: Some(0.42),
            top_p: Some(0.85),
            top_k: Some(64),
            max_tokens: None,
        })
        .await
        .expect("apply global sampling override");

    let req_global =
        prepare_turn_request(app.inner(), &PresetId::assistant(), &tree_asst, None).await;
    assert!((req_global.temperature - 0.42).abs() < 1e-5);
    assert!((req_global.top_p - 0.85).abs() < 1e-5);
    assert_eq!(req_global.top_k, Some(64));

    let req_coder_global =
        prepare_turn_request(app.inner(), &custom_coder_id, &tree_asst, None).await;
    assert!((req_coder_global.temperature - 0.42).abs() < 1e-5);
    assert!((req_coder_global.top_p - 0.85).abs() < 1e-5);
    assert_eq!(req_coder_global.top_k, Some(64));

    // 3d. Per-model `[sampling.per_model."checkpoint-alpha"]` overrides global, preset, and checkpoint!
    let mut raw_toml = app.config_service().snapshot().expect("snapshot").toml_text;
    raw_toml.push_str(
        "\n[sampling.per_model.\"checkpoint-alpha\"]\ntemperature = 0.12\ntop_p = 0.72\ntop_k = 8\n",
    );
    app.config_service()
        .apply(ConfigPatch::from_raw_toml_or_json(raw_toml))
        .await
        .expect("apply per-model sampling override");

    let req_per_model =
        prepare_turn_request(app.inner(), &PresetId::assistant(), &tree_asst, None).await;
    assert!((req_per_model.temperature - 0.12).abs() < 1e-5);
    assert!((req_per_model.top_p - 0.72).abs() < 1e-5);
    assert_eq!(req_per_model.top_k, Some(8));
}

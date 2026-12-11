// verification-level: V5
//! Integration tests for `L179.B` items 1, 2, and 3 in `flm-chat`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    error::Error,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, FnYieldHandler, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, Role, SessionId, TokenCount, TokenEvent,
    YieldHandler, Yielded,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, Preset, UserInput, slash_commands::SlashCommandOutcome,
    types::PresetId,
};
use tempfile::tempdir;

const CTX_TOKENS: u32 = 8192;
const MIN_SHARED_BTW_PREFIX_TOKENS: usize = 64;
const MODEL_ALPHA: &str = "edge0-8b";
const MODEL_QWEN_XML: &str = "Qwen3.5-4B-Instruct";

#[derive(Debug, Clone, PartialEq, Eq)]
enum LiveSessionPhase {
    Running,
    Yielded { expected_idle: Option<Duration> },
}

#[derive(Debug)]
struct VecStreamHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for VecStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

type YieldEventLog = Vec<(String, Option<Duration>)>;

#[derive(Debug)]
struct StrictLiveSessionBackend {
    active_model: Mutex<String>,
    caps: BackendCaps,
    scripted: Mutex<Vec<String>>,
    live_sessions: Arc<Mutex<HashMap<String, LiveSessionPhase>>>,
    yield_log: Arc<Mutex<YieldEventLog>>,
    generate_sessions: Mutex<Vec<Option<String>>>,
    recorded_messages: Mutex<Vec<Vec<flm_agent::Message>>>,
}

impl StrictLiveSessionBackend {
    fn new(initial_model: &str, scripted: Vec<String>) -> Self {
        Self {
            active_model: Mutex::new(initial_model.to_owned()),
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(CTX_TOKENS),
                execution_path: ExecutionPath::GpuVulkan,
            },
            scripted: Mutex::new(scripted),
            live_sessions: Arc::new(Mutex::new(HashMap::new())),
            yield_log: Arc::new(Mutex::new(Vec::new())),
            generate_sessions: Mutex::new(Vec::new()),
            recorded_messages: Mutex::new(Vec::new()),
        }
    }

    fn switch_model(&self, next_model: &str) {
        *self
            .active_model
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = next_model.to_owned();
    }

    fn yield_events(&self) -> Vec<(String, Option<Duration>)> {
        self.yield_log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn generated_session_ids(&self) -> Vec<Option<String>> {
        self.generate_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn session_phase(&self, sid: &str) -> Option<LiveSessionPhase> {
        self.live_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(sid)
            .cloned()
    }

    fn recorded_messages(&self) -> Vec<Vec<flm_agent::Message>> {
        self.recorded_messages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl InferenceBackend for StrictLiveSessionBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        let current = self
            .active_model
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        match current.as_str() {
            MODEL_ALPHA => MODEL_ALPHA,
            MODEL_QWEN_XML => MODEL_QWEN_XML,
            _ => "",
        }
    }

    fn create_yield_handler(&self, session_id: &SessionId) -> Option<Arc<dyn YieldHandler>> {
        let key = session_id.as_str().to_owned();
        let is_live = self
            .live_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&key);
        if !is_live {
            return None;
        }
        let sessions = Arc::clone(&self.live_sessions);
        let log = Arc::clone(&self.yield_log);
        Some(Arc::new(FnYieldHandler::new(move |yielded: Yielded| {
            if let Some(phase) = sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_mut(&key)
            {
                *phase = LiveSessionPhase::Yielded {
                    expected_idle: yielded.expected_idle,
                };
                log.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((key.clone(), yielded.expected_idle));
            }
        })))
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let sid_str = req.session_id.as_ref().map(|s| s.as_str().to_owned());
        if let Some(ref key) = sid_str {
            self.live_sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key.clone(), LiveSessionPhase::Running);
        }
        self.generate_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(sid_str);
        self.recorded_messages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(req.messages);
        let reply = {
            let mut q = self.scripted.lock().unwrap_or_else(PoisonError::into_inner);
            if q.is_empty() {
                String::new()
            } else {
                q.remove(0)
            }
        };
        let events = vec![TokenEvent::Content(reply), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(VecStreamHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn tool_gap_yield_handler_resolves_and_transitions_live_session_across_default_and_switched_turns()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let note_path = dir.path().join("note.txt");
    std::fs::write(&note_path, "tool gap session parity\n")?;

    let backend = Arc::new(StrictLiveSessionBackend::new(
        MODEL_ALPHA,
        vec![
            "<tool_call>{\"name\":\"file_read\",\"arguments\":{\"path\":\"note.txt\"}}</tool_call>"
                .to_owned(),
            "Read note.txt on alpha.".to_owned(),
            String::new(),
            "<tool_call>\n<function=file_read>\n<parameter=path>\nnote.txt\n</parameter>\n</function>\n</tool_call>"
                .to_owned(),
            "Read note.txt on qwen xml.".to_owned(),
        ],
    ));

    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = dir.path().to_string_lossy().into_owned();
    let backend_clone = Arc::clone(&backend);
    let backend_dyn: Arc<dyn InferenceBackend> = backend_clone;
    let app = ChatApp::open(cfg, backend_dyn).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut s1 = app
        .send(conv_id.clone(), UserInput::text("Read file note.txt"))
        .await?;
    while let Some(ev) = s1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let gen_sids_t1 = backend.generated_session_ids();
    assert_eq!(gen_sids_t1.len(), 2);
    let t1_sid = gen_sids_t1[0]
        .clone()
        .ok_or("Turn 1 step 0 must set scoped SessionId")?;
    assert_eq!(gen_sids_t1[1].as_deref(), Some(t1_sid.as_str()));

    let yields_t1 = backend.yield_events();
    assert_eq!(yields_t1.len(), 1);
    assert_eq!(yields_t1[0].0, t1_sid);
    assert!(yields_t1[0].1.is_some());
    assert_eq!(
        backend.session_phase(&t1_sid),
        Some(LiveSessionPhase::Running)
    );

    let spec_started = app.start_speculative_prefill(&conv_id).await?;
    assert!(spec_started);
    tokio::time::sleep(Duration::from_millis(40)).await;
    let gen_after_spec = backend.generated_session_ids();
    assert_eq!(gen_after_spec.len(), 3);
    assert_eq!(gen_after_spec[2].as_deref(), Some(t1_sid.as_str()));

    backend.switch_model(MODEL_QWEN_XML);
    let mut switched_preset = Preset::default_assistant();
    switched_preset.model = Some(MODEL_QWEN_XML.to_owned());
    app.presets().write().await.register(switched_preset);

    let mut s2 = app
        .send(conv_id, UserInput::text("Read file note.txt again"))
        .await?;
    while let Some(ev) = s2.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let gen_sids_all = backend.generated_session_ids();
    assert_eq!(gen_sids_all.len(), 5);
    let t2_sid = gen_sids_all[3]
        .clone()
        .ok_or("Turn 2 step 0 must set scoped SessionId")?;
    assert_ne!(t2_sid, t1_sid);
    assert_eq!(gen_sids_all[4].as_deref(), Some(t2_sid.as_str()));

    let yields_all = backend.yield_events();
    assert_eq!(yields_all.len(), 2);
    assert_eq!(yields_all[1].0, t2_sid);
    Ok(())
}

#[tokio::test]
async fn chat_turn_injects_xml_dialect_observation_on_malformed_qwen_xml_tool_call()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let note_path = dir.path().join("hello.txt");
    std::fs::write(&note_path, "xml recovery\n")?;

    let backend = Arc::new(StrictLiveSessionBackend::new(
        MODEL_QWEN_XML,
        vec![
            "<tool_call>{\"arguments\":\"not_object\"}</tool_call>".to_owned(),
            "<tool_call>\n<function=file_read>\n<parameter=path>\nhello.txt\n</parameter>\n</function>\n</tool_call>"
                .to_owned(),
            "Recovered via QwenXml format.".to_owned(),
        ],
    ));

    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = dir.path().to_string_lossy().into_owned();
    let backend_clone = Arc::clone(&backend);
    let backend_dyn: Arc<dyn InferenceBackend> = backend_clone;
    let app = ChatApp::open(cfg, backend_dyn).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id, UserInput::text("Read file hello.txt"))
        .await?;
    while let Some(ev) = stream.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let step_msgs = backend.recorded_messages();
    assert_eq!(step_msgs.len(), 3);
    let injected = step_msgs[1]
        .iter()
        .filter(|m| m.role == Role::User)
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            ContentPart::Text(t) if t.contains("<tool_error>") => Some(t.as_str()),
            _ => None,
        })
        .ok_or("step 1 must include <tool_error> corrective message")?;
    assert!(injected.contains("<function=<tool>>") && injected.contains("<parameter=<arg>>"));
    assert!(!injected.contains(r#""arguments": {...}"#));
    Ok(())
}

#[tokio::test]
async fn btw_strips_unexecuted_tool_calls_across_all_dialects_without_executing_tools()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let sentinel = dir.path().join("must_not_exist.txt");

    let backend = Arc::new(StrictLiveSessionBackend::new(
        MODEL_QWEN_XML,
        vec![
            "Initial turn ready.".to_owned(),
            "Side answer A. <function=file_write><parameter=path>must_not_exist.txt</parameter><parameter=content>bad</parameter></function>".to_owned(),
            "Side answer B. <tool_call>file_write\n<arg_key>path</arg_key>\n<arg_value>must_not_exist.txt</arg_value></tool_call>".to_owned(),
            "<|start|>assistant<|channel|>commentary to=functions.file_write<|constrain|>json<|message|>{\"path\":\"must_not_exist.txt\"}<|call|><|start|>assistant<|channel|>final<|message|>Side answer C.<|return|>".to_owned(),
        ],
    ));

    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = dir.path().to_string_lossy().into_owned();
    let backend_dyn: Arc<dyn InferenceBackend> = backend;
    let app = ChatApp::open(cfg, backend_dyn).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut s1 = app
        .send(
            conv_id.clone(),
            UserInput::text("Write file notes if asked later."),
        )
        .await?;
    while let Some(ev) = s1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    for expected_clean in ["Side answer A.", "Side answer B.", "Side answer C."] {
        let out = app
            .execute_slash_command(&conv_id, "/btw summarize in three words")
            .await?;
        let SlashCommandOutcome::BtwAnswer { answer, .. } = out else {
            return Err(format!("expected BtwAnswer, got {out:?}").into());
        };
        assert_eq!(answer.trim(), expected_clean);
        assert!(!answer.contains("file_write"));
        assert!(!sentinel.exists(), "/btw must never execute tool calls");
    }
    Ok(())
}

fn build_ascii_bpe_llama_runtime(
    preference: flm_engine::device::DevicePreference,
) -> Result<Arc<flm_runtime::Runtime>, Box<dyn Error>> {
    let context = flm_engine::device::select_compute_device(preference)?;
    let mut spec =
        flm_testkit::tiny::llama::TinyLlamaSpec::new(flm_testkit::tiny::llama::LlamaVariant::Llama);
    spec.num_layers = 1;
    spec.vocab_size = 128;
    let config_json = spec.config_json_string().replace(
        "\"max_position_embeddings\": 512",
        "\"max_position_embeddings\": 8192",
    );
    let config = flm_model::ModelConfig::from_json_str(&config_json)?;
    let byte_map = flm_tokenizer::bpe_constants::bytes_to_unicode();
    let mut vocab = HashMap::with_capacity(128);
    for b in 0_u8..128 {
        if !(1..=7).contains(&b) {
            let ch = byte_map.get(usize::from(b)).copied().unwrap_or('?');
            vocab.insert(ch.to_string(), u32::from(b));
        }
    }
    for (tok, id) in [
        ("<unk>", 1_u32),
        ("<s>", 2),
        ("</s>", 3),
        ("<|im_start|>", 4),
        ("<|im_end|>", 5),
        ("<|endoftext|>", 6),
        ("<|role_end|>", 7),
    ] {
        vocab.insert(tok.to_owned(), id);
    }
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::from_vocab_and_merges(
            vocab,
            HashMap::new(),
            Some(5),
            Some(2),
            None,
        ));
    let engine = Arc::new(flm_engine::Engine::with_dummy(context, &config, tokenizer)?);
    Ok(Arc::new(flm_runtime::Runtime::new(
        engine,
        flm_runtime::RuntimeOptions::default(),
    )?))
}

async fn verify_btw_prefix_reuse_on_runtime(
    runtime: Arc<flm_runtime::Runtime>,
    expected_path: ExecutionPath,
) -> Result<(), Box<dyn Error>> {
    let local_backend: Arc<dyn InferenceBackend> =
        Arc::new(flm_runtime::LocalBackend::new(Arc::clone(&runtime)));
    assert_eq!(
        local_backend.caps().execution_path,
        expected_path,
        "unexpected LocalBackend execution path"
    );

    let dir = tempdir()?;
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    cfg.max_turn_tokens = Some(4);
    let app = ChatApp::open(cfg, local_backend).await?;
    let mut greedy_preset = Preset::default_assistant();
    greedy_preset.temperature = 0.0;
    greedy_preset.repetition_penalty = None;
    greedy_preset.thinking_mode = flm_chat::types::ThinkingMode::Off;
    greedy_preset.thinking_enabled = false;
    app.presets().write().await.register(greedy_preset);
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut s1 = app
        .send(
            conv_id.clone(),
            UserInput::text(
                "Explain how file_read and prefix caching avoid redundant prefill work across multi-turn chats.",
            ),
        )
        .await?;
    while let Some(ev) = s1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let tree_before = app.get_conversation(&conv_id).await?;
    assert_eq!(tree_before.active_messages().len(), 2);
    let stats_before_btw = runtime.stats();

    let outcome = app
        .execute_slash_command(&conv_id, "/btw give a one-line definition of KV cache")
        .await?;
    let SlashCommandOutcome::BtwAnswer {
        reused_prefix_tokens,
        ..
    } = outcome
    else {
        runtime.shutdown();
        return Err(format!("expected BtwAnswer on {expected_path:?}, got {outcome:?}").into());
    };
    let stats_after_btw = runtime.stats();
    let reused_before_btw = match stats_before_btw.prefix_reused_tokens.as_ref() {
        Some(&val) => val,
        None => 0,
    };
    let reused_after_btw = match stats_after_btw.prefix_reused_tokens.as_ref() {
        Some(&val) => val,
        None => 0,
    };
    assert!(
        reused_prefix_tokens >= MIN_SHARED_BTW_PREFIX_TOKENS,
        "expected reused_prefix_tokens >= {MIN_SHARED_BTW_PREFIX_TOKENS} on {expected_path:?}, got {reused_prefix_tokens}"
    );
    assert!(
        reused_after_btw >= reused_before_btw + MIN_SHARED_BTW_PREFIX_TOKENS as u64,
        "expected runtime prefix_reused_tokens to advance by >= {MIN_SHARED_BTW_PREFIX_TOKENS} on {expected_path:?}: before={reused_before_btw}, after={reused_after_btw}"
    );

    let tree_after = app.get_conversation(&conv_id).await?;
    assert_eq!(tree_after.nodes.len(), tree_before.nodes.len());
    assert_eq!(tree_after.active_messages(), tree_before.active_messages());
    let all_convs = app.conversations(flm_chat::Page::default()).await?;
    assert_eq!(all_convs.len(), 1);
    assert_eq!(all_convs[0].id, conv_id);

    let mut s2 = app
        .send(
            conv_id,
            UserInput::text("And how does page alignment help?"),
        )
        .await?;
    while let Some(ev) = s2.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let stats_after_t2 = runtime.stats();
    let reused_after_t2 = match stats_after_t2.prefix_reused_tokens.as_ref() {
        Some(&val) => val,
        None => 0,
    };
    assert!(
        reused_after_t2 > reused_after_btw,
        "expected Turn 2 to continue reusing untouched parent prefix on {expected_path:?}: after_btw={reused_after_btw}, after_t2={reused_after_t2}"
    );

    runtime.shutdown();
    Ok(())
}

#[tokio::test]
async fn btw_achieves_genuine_prefix_reuse_on_real_cpu_local_backend() -> Result<(), Box<dyn Error>>
{
    let cpu_runtime = build_ascii_bpe_llama_runtime(flm_engine::device::DevicePreference::Cpu)?;
    verify_btw_prefix_reuse_on_runtime(cpu_runtime, ExecutionPath::CpuReference).await
}

#[tokio::test]
async fn btw_achieves_genuine_prefix_reuse_on_physical_vulkan_gpu_local_backend()
-> Result<(), Box<dyn Error>> {
    let vulkan_dev = match flm_engine::device::select_compute_device(
        flm_engine::device::DevicePreference::Vulkan,
    ) {
        Ok(dev) => dev,
        Err(err) => {
            tracing::info!(error = %err, "Vulkan compute device unavailable; skipping GPU /btw test");
            return Ok(());
        }
    };
    let gpu_name = vulkan_dev.name().to_owned();
    assert!(
        !gpu_name.is_empty(),
        "expected non-empty Vulkan GPU adapter name"
    );
    eprintln!("verified physical Vulkan GPU adapter for /btw prefix reuse: {gpu_name}");
    drop(vulkan_dev);

    let gpu_runtime = build_ascii_bpe_llama_runtime(flm_engine::device::DevicePreference::Vulkan)?;
    verify_btw_prefix_reuse_on_runtime(gpu_runtime, ExecutionPath::GpuVulkan).await
}

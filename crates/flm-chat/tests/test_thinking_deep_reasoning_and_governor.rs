// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R integration tests for Deep Reasoning parser dialect & prompt-prefill parity
//! (`Gemma4` vs `ChatML`), direct-answer non-trapping, and explicit reasoning budget forwarding.

use std::{
    collections::VecDeque,
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, ParserDialect, Role, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, ModelEntry, ModelStatus, PresetId, TurnStream, UserInput,
};
use flm_config::ReasoningEffortLevel;

const TEST_MAX_CONTEXT_TOKENS: u32 = 16_384;
const TEST_STREAM_TIMEOUT_SECS: u64 = 10;

const MODEL_ID_GEMMA4: &str = "gemma4-deep-reasoning-test";
const MODEL_ID_CHATML: &str = "qwen-deep-reasoning-test";

const PROMPT_GEMMA4_REASONED: &str = "Solve this step by step.";
const PROMPT_GEMMA4_DIRECT: &str = "Reply directly without extra steps.";
const PROMPT_CHATML_EFFORT: &str = "Analyze the tradeoffs carefully.";
const PROMPT_CHATML_SAMPLING_BUDGET: &str = "Provide a concise bounded analysis.";

const GEMMA4_CHANNEL_OPEN_CHUNK: &str = "<|channel>thought\n";
const GEMMA4_REASON_CHUNK: &str = "Reason step.\n";
const GEMMA4_CHANNEL_CLOSE_CHUNK: &str = "<channel|>";
const GEMMA4_FINAL_ANSWER_CHUNK: &str = "Final visible answer.";

const EXPECTED_GEMMA4_REASONING: &str = "Reason step.";
const EXPECTED_GEMMA4_ANSWER: &str = "Final visible answer.";

const DIRECT_ANSWER_CHUNK_1: &str = "Direct ";
const DIRECT_ANSWER_CHUNK_2: &str = "answer.";
const EXPECTED_DIRECT_ANSWER: &str = "Direct answer.";

const CHATML_REASON_CHUNK: &str = "Thinking...\n";
const CHATML_CLOSE_CHUNK: &str = "</think>\n";
const CHATML_ANSWER_CHUNK: &str = "Visible answer";
const EXPECTED_CHATML_REASONING: &str = "Thinking...";
const EXPECTED_CHATML_ANSWER: &str = "Visible answer";

const SLASH_EFFORT_LOW: &str = "/effort low";
const EFFORT_LOW_NAME: &str = "low";
const EXPLICIT_SAMPLING_REASONING_BUDGET: usize = 768;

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

#[derive(Debug, Clone)]
struct ScriptedBackendConfig {
    model_id: &'static str,
    default_thinking: bool,
    dialect: ParserDialect,
    prefills_open_think: bool,
    chunks: Vec<&'static str>,
}

#[derive(Debug)]
struct ScriptedReasoningBackend {
    model_id: String,
    caps: BackendCaps,
    default_thinking: bool,
    dialect: ParserDialect,
    prefills_open_think: bool,
    chunks: Vec<String>,
    recorded_requests: Mutex<Vec<GenerateRequest>>,
}

impl ScriptedReasoningBackend {
    fn new(config: ScriptedBackendConfig) -> Self {
        Self {
            model_id: config.model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_MAX_CONTEXT_TOKENS),
                execution_path: ExecutionPath::GpuVulkan,
            },
            default_thinking: config.default_thinking,
            dialect: config.dialect,
            prefills_open_think: config.prefills_open_think,
            chunks: config.chunks.into_iter().map(str::to_owned).collect(),
            recorded_requests: Mutex::new(Vec::new()),
        }
    }

    fn recorded_requests(&self) -> Vec<GenerateRequest> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl InferenceBackend for ScriptedReasoningBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn default_thinking_enabled(&self) -> bool {
        self.default_thinking
    }

    fn parser_dialect(&self) -> ParserDialect {
        self.dialect
    }

    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        enable_thinking && self.prefills_open_think
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req);
        let mut events = VecDeque::with_capacity(self.chunks.len().saturating_add(1));
        for (token_id, chunk) in (1_u32..).zip(&self.chunks) {
            events.push_back(TokenEvent::content_with_token_id(
                chunk.clone(),
                Some(token_id),
            ));
        }
        events.push_back(TokenEvent::Finish);
        let handle: Box<dyn GenerationHandle> = Box::new(VecStreamHandle { events });
        Box::pin(async move { Ok(handle) })
    }
}

#[derive(Debug, Default)]
struct CollectedTurnOutput {
    reasoning: String,
    content: String,
    errors: Vec<String>,
    saw_done: bool,
}

async fn open_test_app(
    store_dir: &Path,
    work_dir: &Path,
    backend: Arc<ScriptedReasoningBackend>,
    sampling_reasoning_budget: Option<usize>,
) -> Result<ChatApp, flm_chat::ChatError> {
    let mut cfg = ChatConfig::new(store_dir);
    cfg.workdir = work_dir.to_path_buf();
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = work_dir.to_string_lossy().into_owned();
    cfg.agent_config.backends.local.default_model = Some(backend.model_id.clone());
    cfg.agent_config.sampling.reasoning_budget = sampling_reasoning_budget;
    let model_id = backend.model_id.clone();
    let dyn_backend: Arc<dyn InferenceBackend> = backend;
    let app = ChatApp::open(cfg, dyn_backend).await?;
    app.catalogue()
        .write()
        .await
        .register_model(ModelEntry::new(
            &model_id,
            work_dir.to_path_buf(),
            ModelStatus::Ready,
            0,
            None,
        ));
    Ok(app)
}

async fn drain_turn(mut stream: TurnStream) -> CollectedTurnOutput {
    let mut output = CollectedTurnOutput::default();
    let deadline = Duration::from_secs(TEST_STREAM_TIMEOUT_SECS);
    while let Ok(Some(ev)) = tokio::time::timeout(deadline, stream.next()).await {
        match ev {
            ChatEvent::Reasoning { text } => output.reasoning.push_str(&text),
            ChatEvent::Delta { text } => output.content.push_str(&text),
            ChatEvent::Done { .. } => {
                output.saw_done = true;
                break;
            }
            ChatEvent::Error(err) => {
                output.errors.push(err.to_string());
                break;
            }
            _ => {}
        }
    }
    output
}

#[tokio::test]
async fn gemma4_deep_reasoning_splits_channel_thought_and_visible_answer() {
    let store_tmp = tempfile::tempdir().expect("create store tempdir");
    let work_tmp = tempfile::tempdir().expect("create work tempdir");
    let backend = Arc::new(ScriptedReasoningBackend::new(ScriptedBackendConfig {
        model_id: MODEL_ID_GEMMA4,
        default_thinking: false,
        dialect: ParserDialect::Gemma4,
        prefills_open_think: false,
        chunks: vec![
            GEMMA4_CHANNEL_OPEN_CHUNK,
            GEMMA4_REASON_CHUNK,
            GEMMA4_CHANNEL_CLOSE_CHUNK,
            GEMMA4_FINAL_ANSWER_CHUNK,
        ],
    }));

    let app = open_test_app(
        store_tmp.path(),
        work_tmp.path(),
        Arc::clone(&backend),
        None,
    )
    .await
    .expect("open ChatApp");
    let conv = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");

    let output = drain_turn(
        app.send(
            conv,
            UserInput::text(PROMPT_GEMMA4_REASONED).with_thinking(true),
        )
        .await
        .expect("send Gemma4 deep reasoning turn"),
    )
    .await;

    assert!(
        output.errors.is_empty(),
        "unexpected errors: {:?}",
        output.errors
    );
    assert!(output.saw_done, "turn must terminate with ChatEvent::Done");
    assert!(
        output.reasoning.contains(EXPECTED_GEMMA4_REASONING),
        "expected reasoning to contain {EXPECTED_GEMMA4_REASONING:?}, got {:?}",
        output.reasoning
    );
    assert!(
        output.content.contains(EXPECTED_GEMMA4_ANSWER),
        "expected visible content to contain {EXPECTED_GEMMA4_ANSWER:?}, got {:?}",
        output.content
    );
    assert!(
        !output.content.contains(GEMMA4_CHANNEL_CLOSE_CHUNK),
        "closing channel delimiter must not leak into visible content: {:?}",
        output.content
    );
    assert!(
        !output.reasoning.contains(EXPECTED_GEMMA4_ANSWER),
        "visible answer must not stay trapped in reasoning: {:?}",
        output.reasoning
    );

    let requests = backend.recorded_requests();
    let req = requests.first().expect("expected one GenerateRequest");
    assert_eq!(req.enable_thinking, Some(true));
    assert_eq!(
        req.reasoning_budget, None,
        "without explicit effort or sampling override, reasoning_budget stays None so runtime streaming cap applies"
    );
}

#[tokio::test]
async fn gemma4_deep_reasoning_direct_answer_is_not_trapped_in_reasoning() {
    let store_tmp = tempfile::tempdir().expect("create store tempdir");
    let work_tmp = tempfile::tempdir().expect("create work tempdir");
    let backend = Arc::new(ScriptedReasoningBackend::new(ScriptedBackendConfig {
        model_id: MODEL_ID_GEMMA4,
        default_thinking: false,
        dialect: ParserDialect::Gemma4,
        prefills_open_think: false,
        chunks: vec![DIRECT_ANSWER_CHUNK_1, DIRECT_ANSWER_CHUNK_2],
    }));

    let app = open_test_app(
        store_tmp.path(),
        work_tmp.path(),
        Arc::clone(&backend),
        None,
    )
    .await
    .expect("open ChatApp");
    let conv = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");

    let output = drain_turn(
        app.send(
            conv.clone(),
            UserInput::text(PROMPT_GEMMA4_DIRECT).with_thinking(true),
        )
        .await
        .expect("send Gemma4 direct-answer turn"),
    )
    .await;

    assert!(
        output.errors.is_empty(),
        "unexpected errors: {:?}",
        output.errors
    );
    assert!(output.saw_done, "turn must terminate with ChatEvent::Done");
    assert!(
        output.content.contains(EXPECTED_DIRECT_ANSWER),
        "direct answer must arrive as visible content, got {:?}",
        output.content
    );
    assert!(
        output.reasoning.trim().is_empty(),
        "direct answer must not be swallowed into reasoning, got {:?}",
        output.reasoning
    );

    let tree = app
        .get_conversation(&conv)
        .await
        .expect("load conversation tree");
    let persisted_answer = tree.active_messages().into_iter().any(|msg| {
        msg.role == Role::Assistant
            && msg.content.iter().any(
                |part| matches!(part, ContentPart::Text(t) if t.contains(EXPECTED_DIRECT_ANSWER)),
            )
    });
    assert!(
        persisted_answer,
        "persisted assistant message must contain direct visible answer"
    );
}

#[tokio::test]
async fn chatml_deep_reasoning_splits_prefilled_think_and_forwards_explicit_budgets() {
    let store_tmp = tempfile::tempdir().expect("create store tempdir");
    let work_tmp = tempfile::tempdir().expect("create work tempdir");
    let backend = Arc::new(ScriptedReasoningBackend::new(ScriptedBackendConfig {
        model_id: MODEL_ID_CHATML,
        default_thinking: true,
        dialect: ParserDialect::Standard,
        prefills_open_think: true,
        chunks: vec![CHATML_REASON_CHUNK, CHATML_CLOSE_CHUNK, CHATML_ANSWER_CHUNK],
    }));

    let app = open_test_app(
        store_tmp.path(),
        work_tmp.path(),
        Arc::clone(&backend),
        None,
    )
    .await
    .expect("open ChatApp");
    let conv = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");

    let effort_outcome = app
        .execute_slash_command(&conv, SLASH_EFFORT_LOW)
        .await
        .expect("apply /effort low");
    assert!(
        matches!(
            effort_outcome,
            flm_chat::SlashCommandOutcome::Message(ref msg) if msg.contains(EFFORT_LOW_NAME)
        ),
        "expected /effort low confirmation message, got {effort_outcome:?}"
    );

    let output = drain_turn(
        app.send(
            conv,
            UserInput::text(PROMPT_CHATML_EFFORT).with_thinking(true),
        )
        .await
        .expect("send ChatML deep reasoning turn"),
    )
    .await;

    assert!(
        output.errors.is_empty(),
        "unexpected errors: {:?}",
        output.errors
    );
    assert!(output.saw_done, "turn must terminate with ChatEvent::Done");
    assert!(
        output.reasoning.contains(EXPECTED_CHATML_REASONING),
        "expected ChatML reasoning to contain {EXPECTED_CHATML_REASONING:?}, got {:?}",
        output.reasoning
    );
    assert!(
        output.content.contains(EXPECTED_CHATML_ANSWER),
        "expected ChatML visible content to contain {EXPECTED_CHATML_ANSWER:?}, got {:?}",
        output.content
    );
    assert!(
        !output.reasoning.contains(EXPECTED_CHATML_ANSWER),
        "ChatML visible answer must not leak into reasoning: {:?}",
        output.reasoning
    );
    assert!(
        !output.content.contains(EXPECTED_CHATML_REASONING),
        "ChatML reasoning must not leak into visible content: {:?}",
        output.content
    );

    let expected_low_budget = usize::try_from(ReasoningEffortLevel::Low.default_thinking_budget())
        .expect("low effort budget fits usize");
    let requests = backend.recorded_requests();
    let req = requests.first().expect("expected one GenerateRequest");
    assert_eq!(req.enable_thinking, Some(true));
    assert_eq!(
        req.reasoning_budget,
        Some(expected_low_budget),
        "explicit /effort low budget must flow into GenerateRequest.reasoning_budget"
    );

    // Also verify `[sampling].reasoning_budget` flows through when no `/effort` override is set.
    let store_sampling = tempfile::tempdir().expect("create sampling store tempdir");
    let work_sampling = tempfile::tempdir().expect("create sampling work tempdir");
    let sampling_backend = Arc::new(ScriptedReasoningBackend::new(ScriptedBackendConfig {
        model_id: MODEL_ID_CHATML,
        default_thinking: true,
        dialect: ParserDialect::Standard,
        prefills_open_think: true,
        chunks: vec![CHATML_REASON_CHUNK, CHATML_CLOSE_CHUNK, CHATML_ANSWER_CHUNK],
    }));
    let sampling_app = open_test_app(
        store_sampling.path(),
        work_sampling.path(),
        Arc::clone(&sampling_backend),
        Some(EXPLICIT_SAMPLING_REASONING_BUDGET),
    )
    .await
    .expect("open ChatApp with explicit sampling reasoning_budget");
    let sampling_conv = sampling_app
        .create(PresetId::assistant())
        .await
        .expect("create sampling conversation");
    let sampling_output = drain_turn(
        sampling_app
            .send(
                sampling_conv,
                UserInput::text(PROMPT_CHATML_SAMPLING_BUDGET).with_thinking(true),
            )
            .await
            .expect("send ChatML sampling-budget turn"),
    )
    .await;
    assert!(
        sampling_output.errors.is_empty(),
        "unexpected errors: {:?}",
        sampling_output.errors
    );
    assert!(sampling_output.saw_done);
    let sampling_requests = sampling_backend.recorded_requests();
    let sampling_req = sampling_requests
        .first()
        .expect("expected one sampling GenerateRequest");
    assert_eq!(sampling_req.enable_thinking, Some(true));
    assert_eq!(
        sampling_req.reasoning_budget,
        Some(EXPLICIT_SAMPLING_REASONING_BUDGET),
        "explicit live_sampling.reasoning_budget must flow into GenerateRequest.reasoning_budget"
    );
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Prompt history of completed turns (`L172.C.3`). Every step of a multi-step tool turn renders
//! each earlier tool call once. For templates that preserve reasoning (Bailing V3
//! `preserved_thinking`), each step's prompt and the next turn's prompt also extend the prompt and
//! output that the previous step left in the KV cache.
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ChatEvent, ConversationId, DEFAULT_MODEL_NAME,
    ModelStatus, PresetId, UserInput,
};

/// `model_type` that resolves the Bailing V3 renderer (edge0-8b).
const BAILING_MODEL_TYPE: &str = "bailing_moe_v3";
const PROBE_FILE: &str = "probe.txt";
const PROBE_CONTENT: &str = "ferris-ok-42";
const WRITE_REASONING: &str = "I should write the file first.";
const READ_REASONING: &str = "Now read it back.";
const ANSWER_REASONING: &str = "The read matches.";
const FINAL_ANSWER: &str = "The file says ferris-ok-42.";
const TOOL_REQUEST: &str = "Use your tools: create a file named probe.txt containing exactly the \
    text ferris-ok-42, then read the file back and tell me its exact contents.";
const QUESTION: &str = "Explain step by step what the capital of France is.";
const QUESTION_REASONING: &str = "France's capital city is Paris.";
const QUESTION_ANSWER: &str = "Paris.";
const FOLLOW_UP: &str = "Thanks!";
const FOLLOW_UP_ANSWER: &str = "You're welcome.";
const WRITE_CALL_OPEN: &str = "<tool_call>file_write";
const READ_CALL_OPEN: &str = "<tool_call>file_read";
const THINK_CLOSE: &str = "</think>";
const CONTEXT_TOKENS: u32 = 131_072;
const TURN_TIMEOUT: Duration = Duration::from_secs(30);

/// A two-argument call exactly as edge0-8b emits it (and as the Bailing V3 template renders it).
fn write_call() -> String {
    format!(
        "{WRITE_CALL_OPEN}\n<arg_key>path</arg_key>\n<arg_value>{PROBE_FILE}</arg_value>\
         <arg_key>content</arg_key>\n<arg_value>{PROBE_CONTENT}</arg_value>\n</tool_call>"
    )
}

fn read_call() -> String {
    format!(
        "{READ_CALL_OPEN}\n<arg_key>path</arg_key>\n<arg_value>{PROBE_FILE}</arg_value>\n</tool_call>"
    )
}

/// How a backend streams a step's reasoning.
#[derive(Debug, Clone, Copy)]
enum ReasoningStream {
    /// Local decoding: the think block arrives as text, closed by `</think>` (thinking on).
    Inline,
    /// Backends that report reasoning as separate `TokenEvent::Reasoning` events.
    Separate,
}

impl ReasoningStream {
    fn execution_path(self) -> ExecutionPath {
        match self {
            Self::Inline => ExecutionPath::GpuVulkan,
            Self::Separate => ExecutionPath::Mock,
        }
    }

    /// One generation step: its reasoning, then its tool call or answer.
    fn step(self, reasoning: &str, content: &str) -> Vec<TokenEvent> {
        match self {
            Self::Inline => vec![TokenEvent::Content(format!(
                "{reasoning}{THINK_CLOSE}{content}"
            ))],
            Self::Separate => vec![
                TokenEvent::Reasoning(reasoning.to_owned()),
                TokenEvent::Content(content.to_owned()),
            ],
        }
    }
}

/// A scripted turn: the output of each step as the KV cache holds it after the step's prompt.
struct Script {
    steps: Vec<(&'static str, String)>,
}

impl Script {
    fn tool_turn() -> Self {
        Self {
            steps: vec![
                (WRITE_REASONING, write_call()),
                (READ_REASONING, read_call()),
                (ANSWER_REASONING, FINAL_ANSWER.to_owned()),
            ],
        }
    }

    fn thinking_turn() -> Self {
        Self {
            steps: vec![(QUESTION_REASONING, QUESTION_ANSWER.to_owned())],
        }
    }

    /// Text step `index` generated after its prompt (which ends in the open think block).
    fn generated(&self, index: usize) -> String {
        let (reasoning, content) = &self.steps[index];
        format!("{reasoning}{THINK_CLOSE}{content}")
    }

    /// Backend events for every step, then the follow-up's reply.
    fn events(&self, stream: ReasoningStream) -> VecDeque<Vec<TokenEvent>> {
        self.steps
            .iter()
            .map(|(reasoning, content)| stream.step(reasoning, content))
            .chain(std::iter::once(vec![TokenEvent::Content(
                FOLLOW_UP_ANSWER.to_owned(),
            )]))
            .collect()
    }
}

#[derive(Debug)]
struct EventHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for EventHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

/// Plays scripted generation steps and records every request it was asked to generate from.
#[derive(Debug)]
struct RecordingBackend {
    caps: BackendCaps,
    preserves_reasoning: bool,
    steps: Mutex<VecDeque<Vec<TokenEvent>>>,
    requests: Mutex<Vec<GenerateRequest>>,
}

impl RecordingBackend {
    fn new(
        preserves_reasoning: bool,
        execution_path: ExecutionPath,
        steps: VecDeque<Vec<TokenEvent>>,
    ) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(CONTEXT_TOKENS),
                execution_path,
            },
            preserves_reasoning,
            steps: Mutex::new(steps),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn requests(&self) -> Vec<GenerateRequest> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl InferenceBackend for RecordingBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn preserves_historical_reasoning(&self) -> bool {
        self.preserves_reasoning
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(req);
        let mut events: VecDeque<TokenEvent> = self
            .steps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| vec![TokenEvent::Content(FOLLOW_UP_ANSWER.to_owned())])
            .into();
        events.push_back(TokenEvent::Finish);
        let handle: Box<dyn GenerationHandle> = Box::new(EventHandle { events });
        Box::pin(async move { Ok(handle) })
    }
}

async fn run_turn(app: &ChatApp, conv_id: &ConversationId, text: &str) {
    let mut stream = Box::pin(app.send(conv_id.clone(), UserInput::text(text)))
        .await
        .expect("start turn");
    let drain = async {
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::ApprovalRequest { id, .. } => {
                    app.respond_to_approval(id, ApprovalDecision::AllowOnce)
                        .await
                        .expect("approve tool call");
                }
                ChatEvent::Done { .. } => return,
                ChatEvent::Error(err) => panic!("turn failed: {err:?}"),
                _ => {}
            }
        }
        panic!("turn stream ended without Done");
    };
    tokio::time::timeout(TURN_TIMEOUT, drain)
        .await
        .expect("turn finishes within the timeout");
}

/// Runs `first_prompt` (answered by `script`) and then [`FOLLOW_UP`] in one conversation and
/// returns the generation requests: one per step of the first turn, then the follow-up's.
async fn turn_then_follow_up(
    preserves_reasoning: bool,
    stream: ReasoningStream,
    script: &Script,
    first_prompt: &str,
) -> Vec<GenerateRequest> {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut cfg = ChatConfig::new(temp.path());
    cfg.auto_title = false;
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.agent_config.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();
    let backend = Arc::new(RecordingBackend::new(
        preserves_reasoning,
        stream.execution_path(),
        script.events(stream),
    ));
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let app = Box::pin(ChatApp::open(cfg, dyn_backend))
        .await
        .expect("open ChatApp");
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");
    run_turn(&app, &conv_id, first_prompt).await;
    run_turn(&app, &conv_id, FOLLOW_UP).await;
    let requests = backend.requests();
    assert_eq!(
        requests.len(),
        script.steps.len() + 1,
        "one request per scripted step plus the follow-up"
    );
    requests
}

/// Renders `req` with the Bailing V3 template, as edge0-8b sees it.
fn render_bailing(req: &GenerateRequest) -> String {
    assert_eq!(req.enable_thinking, Some(true));
    flm_runtime::backend::format_messages_to_prompt_with_tools(
        BAILING_MODEL_TYPE,
        &req.messages,
        &req.tools,
        req.tool_choice.as_ref(),
        !matches!(req.enable_thinking, Some(false)),
    )
    .expect("render Bailing prompt")
}

/// Asserts that `next_prompt` starts with the KV text step `index` left: its prompt plus output.
fn assert_extends_kv_text(script: &Script, index: usize, prompts: &[String]) {
    let kv_text = format!("{}{}", prompts[index], script.generated(index));
    let next_prompt = &prompts[index + 1];
    let common = kv_text
        .bytes()
        .zip(next_prompt.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    assert!(
        next_prompt.starts_with(&kv_text),
        "request {} must extend the KV text of request {index}; they diverge at byte {common}.\n\
         KV text:\n{kv_text}\n\nnext prompt:\n{next_prompt}",
        index + 1
    );
}

fn assert_each_tool_call_rendered_once(prompt: &str, which: &str) {
    for call_open in [WRITE_CALL_OPEN, READ_CALL_OPEN] {
        assert_eq!(
            prompt.matches(call_open).count(),
            1,
            "{which} must render `{call_open}` exactly once:\n{prompt}"
        );
    }
}

#[tokio::test]
async fn test_tool_turn_steps_and_follow_up_extend_kv_text_when_template_preserves_reasoning() {
    let script = Script::tool_turn();
    let requests = turn_then_follow_up(true, ReasoningStream::Inline, &script, TOOL_REQUEST).await;
    let prompts: Vec<String> = requests.iter().map(render_bailing).collect();
    for index in 0..script.steps.len() {
        assert_extends_kv_text(&script, index, &prompts);
    }
    let follow_up_prompt = prompts.last().expect("follow-up prompt");
    assert_each_tool_call_rendered_once(follow_up_prompt, "the follow-up");
}

#[tokio::test]
async fn test_thinking_turn_follow_up_extends_kv_text_when_template_preserves_reasoning() {
    let script = Script::thinking_turn();
    for stream in [ReasoningStream::Inline, ReasoningStream::Separate] {
        let requests = turn_then_follow_up(true, stream, &script, QUESTION).await;
        let prompts: Vec<String> = requests.iter().map(render_bailing).collect();
        assert_extends_kv_text(&script, 0, &prompts);
    }
}

#[tokio::test]
async fn test_separately_streamed_tool_turn_follow_up_extends_kv_text() {
    let script = Script::tool_turn();
    let requests =
        turn_then_follow_up(true, ReasoningStream::Separate, &script, TOOL_REQUEST).await;
    let prompts: Vec<String> = requests.iter().map(render_bailing).collect();
    assert_extends_kv_text(&script, script.steps.len() - 1, &prompts);
    let follow_up_prompt = prompts.last().expect("follow-up prompt");
    assert_each_tool_call_rendered_once(follow_up_prompt, "the follow-up");
}

#[tokio::test]
async fn test_tool_turn_history_renders_once_and_drops_reasoning_by_default() {
    let script = Script::tool_turn();
    let requests = turn_then_follow_up(false, ReasoningStream::Inline, &script, TOOL_REQUEST).await;
    let follow_up_prompt = render_bailing(requests.last().expect("follow-up request"));
    assert_each_tool_call_rendered_once(&follow_up_prompt, "the follow-up");
    for (reasoning, _) in &script.steps {
        assert!(
            !follow_up_prompt.contains(reasoning),
            "earlier-turn reasoning `{reasoning}` must stay out of the prompt by default"
        );
    }
    assert!(
        follow_up_prompt.contains(FINAL_ANSWER),
        "the tool turn's answer stays in the history"
    );
}

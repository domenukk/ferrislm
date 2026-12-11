// verification-level: V5
#![forbid(unsafe_code)]
//! Cross-turn KV prefix reuse of local tool turns (`L173`). A follow-up turn whose words select
//! more tools (`ls` -> `list_dir`, `grep`) must not change the system block or the `tools` list
//! the chat template renders at the top of the prompt: the follow-up's first prompt has to extend
//! the prompt and output the previous turn left in the KV cache, or the engine prefills the whole
//! conversation again (observed on an iPhone with edge0-8b: `0/1629` tokens reused, 38.8 s).
//! Tools a later turn gains are announced at that turn's message boundary instead.
//!
//! The mounted engine backend reports `ExecutionPath::GpuVulkan` with a 65 536-token context,
//! which unlocks the six-tool local budget, so turn 2 has room to gain tools; the two-tool
//! `WebGpu` budget is covered as well.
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
/// Context window of edge0-8b on the iPhone where the miss was observed.
const CONTEXT_TOKENS: u32 = 65_536;
const TURN_TIMEOUT: Duration = Duration::from_secs(30);
const THINK_CLOSE: &str = "</think>";

const TURN1_PROMPT: &str = "Use the shell tool to run this command: echo flm-box-ok-91 > \
    l173_box.txt && cat l173_box.txt";
const TURN1_COMMAND: &str = "echo flm-box-ok-91 > l173_box.txt && cat l173_box.txt";
const TURN2_PROMPT: &str =
    "Now use the shell tool to run this command: ls && grep -n flm-box l173_box.txt";
const TURN2_COMMAND: &str = "ls && grep -n flm-box l173_box.txt";

const TURN1_CALL_REASONING: &str = "I will run the command with the shell tool.";
const TURN1_ANSWER_REASONING: &str = "The command printed the marker.";
const TURN1_ANSWER: &str = "The file l173_box.txt contains flm-box-ok-91.";
const TURN2_CALL_REASONING: &str = "I will list the files and grep the marker.";
const TURN2_ANSWER_REASONING: &str = "The grep found the marker on line 1.";
const TURN2_ANSWER: &str = "grep found flm-box-ok-91 on line 1 of l173_box.txt.";

/// A `shell` call exactly as edge0-8b emits it (and as the Bailing V3 template renders it).
fn shell_call(command: &str) -> String {
    format!(
        "<tool_call>shell\n<arg_key>command</arg_key>\n<arg_value>{command}</arg_value>\n</tool_call>"
    )
}

/// The scripted steps of both turns: `(reasoning, tool call or answer)`.
fn script() -> Vec<(&'static str, String)> {
    vec![
        (TURN1_CALL_REASONING, shell_call(TURN1_COMMAND)),
        (TURN1_ANSWER_REASONING, TURN1_ANSWER.to_owned()),
        (TURN2_CALL_REASONING, shell_call(TURN2_COMMAND)),
        (TURN2_ANSWER_REASONING, TURN2_ANSWER.to_owned()),
    ]
}

/// Text step `index` generated after its prompt (which ends in the open think block).
fn generated(index: usize) -> String {
    let steps = script();
    let (reasoning, content) = &steps[index];
    format!("{reasoning}{THINK_CLOSE}{content}")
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

/// A local GPU backend that plays the scripted steps (think block inline, as local decoding
/// streams it) and records every request.
#[derive(Debug)]
struct RecordingLocalBackend {
    caps: BackendCaps,
    steps: Mutex<VecDeque<Vec<TokenEvent>>>,
    requests: Mutex<Vec<GenerateRequest>>,
}

impl RecordingLocalBackend {
    fn new(execution_path: ExecutionPath) -> Self {
        let steps = (0..script().len())
            .map(|index| vec![TokenEvent::Content(generated(index))])
            .collect();
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(CONTEXT_TOKENS),
                execution_path,
            },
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

impl InferenceBackend for RecordingLocalBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn preserves_historical_reasoning(&self) -> bool {
        true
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
            .unwrap_or_else(|| vec![TokenEvent::Content(TURN2_ANSWER.to_owned())])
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

/// Runs both shell turns in one conversation and returns one request per scripted step.
async fn run_two_shell_turns(execution_path: ExecutionPath) -> Vec<GenerateRequest> {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut cfg = ChatConfig::new(temp.path());
    cfg.auto_title = false;
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.agent_config.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();
    let backend = Arc::new(RecordingLocalBackend::new(execution_path));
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
    run_turn(&app, &conv_id, TURN1_PROMPT).await;
    run_turn(&app, &conv_id, TURN2_PROMPT).await;
    let requests = backend.requests();
    assert_eq!(
        requests.len(),
        script().len(),
        "one request per scripted step (tool call + answer, twice)"
    );
    requests
}

/// Renders `req` with the Bailing V3 template, as edge0-8b sees it.
fn render_bailing(req: &GenerateRequest) -> String {
    flm_runtime::backend::format_messages_to_prompt_with_tools(
        BAILING_MODEL_TYPE,
        &req.messages,
        &req.tools,
        req.tool_choice.as_ref(),
        !matches!(req.enable_thinking, Some(false)),
    )
    .expect("render Bailing prompt")
}

fn tool_names(req: &GenerateRequest) -> Vec<String> {
    req.tools
        .iter()
        .map(|t| t.name.as_str().to_owned())
        .collect()
}

/// Asserts that request `index + 1` starts with the KV text request `index` left behind.
fn assert_extends_kv_text(index: usize, prompts: &[String]) {
    let kv_text = format!("{}{}", prompts[index], generated(index));
    let next_prompt = &prompts[index + 1];
    let common = kv_text
        .bytes()
        .zip(next_prompt.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    assert!(
        next_prompt.starts_with(&kv_text),
        "request {} must extend the KV text of request {index}; they diverge at byte {common} \
         of {}.\nKV text:\n{kv_text}\n\nnext prompt:\n{next_prompt}",
        index + 1,
        kv_text.len()
    );
}

/// Asserts that turn 2 keeps turn 1's system block and rendered tools and extends its KV text.
///
/// `gained` are the tools turn 2's words add to the conversation: they must reach the model as
/// boundary announcements (with their schema) instead of through the rendered `tools` list.
async fn assert_follow_up_extends_previous_turn(execution_path: ExecutionPath, gained: &[&str]) {
    let requests = run_two_shell_turns(execution_path).await;
    let turn1_last = &requests[1];
    let turn2_first = &requests[2];

    assert_eq!(
        turn2_first.messages.first(),
        turn1_last.messages.first(),
        "{execution_path:?}: the follow-up turn must keep the exact system message of turn 1"
    );
    let turn1_tools = tool_names(turn1_last);
    let turn2_tools = tool_names(turn2_first);
    assert!(
        turn1_tools.iter().any(|t| t == "shell"),
        "{execution_path:?}: turn 1 must offer the shell tool: {turn1_tools:?}"
    );
    assert_eq!(
        turn2_tools, turn1_tools,
        "{execution_path:?}: the follow-up turn must render turn 1's tools list unchanged"
    );

    let prompts: Vec<String> = requests.iter().map(render_bailing).collect();
    for index in 0..prompts.len() - 1 {
        assert_extends_kv_text(index, &prompts);
    }

    let turn2_prompt = &prompts[2];
    for tool in gained {
        assert!(
            turn2_prompt.contains(&format!("- {tool}: ")),
            "{execution_path:?}: turn 2 must announce the gained `{tool}` tool at its message \
             boundary:\n{turn2_prompt}"
        );
        assert!(
            turn2_first
                .grammar_schema
                .as_deref()
                .is_none_or(|schema| schema.contains(tool)),
            "{execution_path:?}: the tool-call grammar must still admit the gained `{tool}` tool"
        );
    }
}

#[tokio::test]
async fn test_follow_up_shell_turn_with_new_tool_keywords_extends_previous_turn_kv_prefix() {
    assert_follow_up_extends_previous_turn(ExecutionPath::GpuVulkan, &["grep", "list_dir"]).await;
}

#[tokio::test]
async fn test_follow_up_shell_turn_on_two_tool_webgpu_budget_extends_previous_turn_kv_prefix() {
    assert_follow_up_extends_previous_turn(ExecutionPath::WebGpu, &[]).await;
}

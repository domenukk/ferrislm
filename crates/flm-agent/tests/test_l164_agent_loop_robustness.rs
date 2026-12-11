// verification-level: V5
//! `L164.B` agent loop robustness: malformed tool calls (B.1), nudge-first loop detection with
//! workspace epochs and text repetition abort (B.2), approval timeout / concurrency / output
//! alignment / missing workspace (B.3), unique IDs, real token accounting, mid-stream cancellation
//! and wall-clock-clamped idle watchdog (B.4).
#![cfg(test)]

use std::{
    collections::{HashSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    SharedWorkspaceContext, WorkspaceContext,
    agent_loop::{
        APPROVAL_TIMEOUT_REASON, AgentBudgets, AgentLoop, ApprovalFuture, ApprovalProvider,
        FinishReason, LoopDetector, LoopVerdict, MAX_MALFORMED_TOOL_CALL_RETRIES,
        MIN_REPETITION_SPAN_BYTES,
    },
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    message::{ContentPart, Message, Role},
    parser::{MalformedToolCallReason, ParsedToolCall, parse_tool_calls_outcome},
    permission::Permission,
    policy::Policy,
    registry::ToolRegistry,
    tool::{FunctionTool, ToolSpec},
    types::{ConversationId, MessageId, TokenCount, ToolCallId, ToolName},
};
use serde_json::json;

const MOCK_CONTEXT_TOKENS: u32 = 8192;
const CALC_CALL: &str =
    r#"<tool_call>{"name": "calculator", "arguments": {"expression": "6 * 7"}}</tool_call>"#;
const NAMELESS_CALL: &str = r#"<tool_call>{"arguments": {"expression": "6 * 7"}}</tool_call>"#;
const UNPARSEABLE_ARGS_CALL: &str =
    r#"<tool_call>{"name": "calculator", "arguments": {"expression": tru}}</tool_call>"#;
const FINAL_ANSWER: &str = "The answer is 42.";
const TEST_TIMEOUT: Duration = Duration::from_secs(10);
const SHORT_APPROVAL_TIMEOUT: Duration = Duration::from_millis(60);
const LONG_STREAM_IDLE: Duration = Duration::from_mins(1);

/// What the scripted generation does after its events run out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    Finish,
    Stall,
}

#[derive(Debug, Clone)]
struct ScriptedBackend {
    caps: BackendCaps,
    turns: Arc<Mutex<VecDeque<Vec<TokenEvent>>>>,
    tail: Tail,
    aborts: Arc<AtomicUsize>,
    pulled: Arc<AtomicUsize>,
}

impl ScriptedBackend {
    fn new(turns: Vec<Vec<TokenEvent>>, tail: Tail) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_TOKENS),
                execution_path: ExecutionPath::Mock,
            },
            turns: Arc::new(Mutex::new(turns.into())),
            tail,
            aborts: Arc::new(AtomicUsize::new(0)),
            pulled: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn texts(texts: &[&str]) -> Self {
        Self::new(
            texts
                .iter()
                .map(|t| vec![TokenEvent::Content((*t).to_owned()), TokenEvent::Finish])
                .collect(),
            Tail::Finish,
        )
    }
}

#[derive(Debug)]
struct ScriptedHandle {
    events: VecDeque<TokenEvent>,
    tail: Tail,
    aborts: Arc<AtomicUsize>,
    pulled: Arc<AtomicUsize>,
}

impl GenerationHandle for ScriptedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        match self.events.pop_front() {
            Some(event) => {
                self.pulled.fetch_add(1, Ordering::SeqCst);
                Box::pin(std::future::ready(Some(event)))
            }
            None if self.tail == Tail::Stall => Box::pin(std::future::pending()),
            None => Box::pin(std::future::ready(None)),
        }
    }

    fn abort(&mut self) {
        self.aborts.fetch_add(1, Ordering::SeqCst);
        self.events.clear();
        self.tail = Tail::Finish;
    }
}

impl InferenceBackend for ScriptedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = match self.turns.lock() {
            Ok(mut guard) => guard
                .pop_front()
                .unwrap_or_else(|| vec![TokenEvent::Finish]),
            Err(err) => {
                return Box::pin(std::future::ready(Err(format!(
                    "scripted backend mutex poisoned: {err}"
                ))));
            }
        };
        let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle {
            events: events.into(),
            tail: self.tail,
            aborts: Arc::clone(&self.aborts),
            pulled: Arc::clone(&self.pulled),
        });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

struct Workspace {
    dir: tempfile::TempDir,
}

impl Workspace {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().expect("create workspace tempdir"),
        }
    }

    fn registry(&self) -> ToolRegistry {
        let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
        let ctx = WorkspaceContext::new(self.dir.path()).expect("workspace context");
        registry.set_workspace_context(SharedWorkspaceContext::new(ctx));
        registry
    }
}

fn user_message(text: &str) -> Message {
    let mut msg = Message::user(text);
    msg.id = MessageId::new(format!("user_{text}"));
    msg
}

fn user(text: &str) -> Vec<Message> {
    vec![user_message(text)]
}

fn tool_results(messages: &[Message]) -> Vec<(ToolCallId, String, bool)> {
    messages
        .iter()
        .filter(|m| m.role == Role::Tool)
        .flat_map(|m| &m.content)
        .filter_map(|part| match part {
            ContentPart::ToolResult {
                id,
                output,
                is_error,
            } => Some((id.clone(), output.clone(), *is_error)),
            _ => None,
        })
        .collect()
}

fn tool_call_ids(messages: &[Message]) -> Vec<ToolCallId> {
    messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|part| match part {
            ContentPart::ToolCall { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect()
}

fn texts_of_role(messages: &[Message], role: Role) -> Vec<String> {
    messages
        .iter()
        .filter(|m| m.role == role)
        .flat_map(|m| &m.content)
        .filter_map(|part| match part {
            ContentPart::Text(text) => Some(text.clone()),
            _ => None,
        })
        .collect()
}

fn counting_tool(
    name: &str,
    permission: Permission,
    counter: &Arc<AtomicUsize>,
) -> impl flm_agent::tool::Tool + use<> {
    let spec = ToolSpec::new(
        ToolName::new(name),
        "L164 counting fixture tool",
        ToolSpec::empty_parameters(),
    );
    let counter = Arc::clone(counter);
    FunctionTool::new(spec, permission, move |_args| {
        let n = counter.fetch_add(1, Ordering::SeqCst);
        Ok(json!({ "invocation": n }))
    })
}

fn call_text(name: &str) -> String {
    format!(r#"<tool_call>{{"name": "{name}", "arguments": {{}}}}</tool_call>"#)
}

// ---------------------------------------------------------------- B.1 malformed tool calls

#[test]
fn parser_classifies_malformed_blocks_instead_of_dropping_them() {
    let text = format!("{NAMELESS_CALL}{UNPARSEABLE_ARGS_CALL}{CALC_CALL}");
    let outcome = parse_tool_calls_outcome(&text, 0, &|i| ToolCallId::new(format!("t{i}")));
    let reasons: Vec<_> = outcome.malformed.iter().map(|m| m.reason).collect();
    assert_eq!(
        reasons,
        vec![
            MalformedToolCallReason::MissingName,
            MalformedToolCallReason::UnparseableArguments
        ]
    );
    assert_eq!(outcome.calls.len(), 1);
    let call = outcome.calls.first().expect("valid call");
    assert_eq!(call.name, "calculator");
    assert_eq!(
        call.id.as_str(),
        "t0",
        "malformed blocks consume no call index"
    );
    assert_eq!(
        outcome.malformed.get(1).and_then(|m| m.name.as_deref()),
        Some("calculator")
    );

    let not_object = r#"<tool_call>{"name": "calculator", "arguments": [1, 2]}</tool_call>"#;
    let outcome = parse_tool_calls_outcome(not_object, 0, &|i| ToolCallId::new(format!("t{i}")));
    assert_eq!(outcome.calls.len(), 0);
    assert_eq!(
        outcome.malformed.first().map(|m| m.reason),
        Some(MalformedToolCallReason::ArgumentsNotObject)
    );
}

#[tokio::test]
async fn malformed_tool_call_gets_error_observation_and_retry() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry());
    let backend = ScriptedBackend::texts(&[NAMELESS_CALL, CALC_CALL, FINAL_ANSWER]);
    let outcome = agent.run(&backend, user("what is 6*7?")).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let observations = texts_of_role(&outcome.messages, Role::User);
    let error_obs = observations
        .iter()
        .find(|t| t.contains("<tool_error>"))
        .expect("malformed call must produce a <tool_error> observation");
    assert!(error_obs.contains(MalformedToolCallReason::MissingName.as_str()));
    assert!(error_obs.contains("calculator"), "lists valid tool names");
    assert!(
        error_obs.contains(r#""arguments": {...}"#),
        "shows expected shape"
    );
    let results = tool_results(&outcome.messages);
    assert_eq!(results.len(), 1, "the retried call executed");
    assert!(
        results
            .iter()
            .all(|(_, out, is_error)| !is_error && out.contains("42"))
    );
}

#[tokio::test]
async fn malformed_tool_calls_exhaust_bounded_retries() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry());
    let attempts = MAX_MALFORMED_TOOL_CALL_RETRIES + 1;
    let script: Vec<&str> = std::iter::repeat_n(UNPARSEABLE_ARGS_CALL, attempts + 1).collect();
    let backend = ScriptedBackend::texts(&script);
    let outcome = agent.run(&backend, user("compute")).await;

    assert_eq!(
        outcome.finish_reason,
        FinishReason::MalformedToolCalls { attempts }
    );
    assert_eq!(outcome.stats.steps, attempts);
    assert!(
        tool_results(&outcome.messages).is_empty(),
        "nothing executed"
    );
}

#[tokio::test]
async fn malformed_block_next_to_valid_call_still_executes_valid_one() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry());
    let mixed = format!("{CALC_CALL}{NAMELESS_CALL}");
    let backend = ScriptedBackend::texts(&[&mixed, FINAL_ANSWER]);
    let outcome = agent.run(&backend, user("compute")).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let results = tool_results(&outcome.messages);
    assert_eq!(results.len(), 1);
    let tool_idx = outcome
        .messages
        .iter()
        .position(|m| m.role == Role::Tool)
        .expect("tool message");
    let next = outcome
        .messages
        .get(tool_idx + 1)
        .expect("observation after tools");
    assert_eq!(next.role, Role::User);
    assert!(
        texts_of_role(std::slice::from_ref(next), Role::User)
            .iter()
            .any(|t| t.contains("<tool_error>"))
    );
}

// ---------------------------------------------------------------- B.2 loop detection

#[test]
fn loop_detector_nudges_once_then_aborts() {
    let mut detector = LoopDetector::new();
    let args = json!({"path": "src/lib.rs"});
    assert_eq!(detector.check("file_read", &args), LoopVerdict::Fresh);
    assert!(matches!(
        detector.check("file_read", &args),
        LoopVerdict::Nudge { .. }
    ));
    assert!(matches!(
        detector.check("file_read", &args),
        LoopVerdict::Abort(FinishReason::LoopDetected { .. })
    ));
}

#[test]
fn workspace_mutation_epoch_makes_rerun_fresh() {
    let mut detector = LoopDetector::new();
    let args = json!({"command": "cargo test"});
    assert_eq!(detector.check("shell", &args), LoopVerdict::Fresh);
    detector.note_workspace_mutation();
    assert_eq!(
        detector.check("shell", &args),
        LoopVerdict::Fresh,
        "same command after an edit is progress, not a loop"
    );
}

#[tokio::test]
async fn duplicate_call_is_nudged_not_executed_and_turn_continues() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry());
    let backend = ScriptedBackend::texts(&[CALC_CALL, CALC_CALL, FINAL_ANSWER]);
    let outcome = agent.run(&backend, user("compute")).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let results = tool_results(&outcome.messages);
    assert_eq!(results.len(), 2);
    let (_, nudge, nudge_is_error) = results.get(1).expect("nudge result");
    assert!(*nudge_is_error);
    assert!(nudge.contains("<loop_nudge>"), "got {nudge}");
}

#[tokio::test]
async fn repeated_call_after_nudge_aborts() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry());
    let backend = ScriptedBackend::texts(&[CALC_CALL, CALC_CALL, CALC_CALL, FINAL_ANSWER]);
    let outcome = agent.run(&backend, user("compute")).await;
    assert!(matches!(
        outcome.finish_reason,
        FinishReason::LoopDetected { .. }
    ));
}

#[tokio::test]
async fn reread_after_successful_write_is_not_a_loop() {
    let ws = Workspace::new();
    let mut registry = ws.registry();
    let probes = Arc::new(AtomicUsize::new(0));
    let touches = Arc::new(AtomicUsize::new(0));
    registry
        .register(counting_tool("probe", Permission::ReadLocal, &probes))
        .expect("register fixture tool");
    registry
        .register(counting_tool("touch", Permission::WriteLocal, &touches))
        .expect("register fixture tool");
    let agent = AgentLoop::new(registry).with_budgets(AgentBudgets::default().with_max_steps(8));
    let probe = call_text("probe");
    let touch = call_text("touch");
    let backend = ScriptedBackend::texts(&[&probe, &touch, &probe, &touch, &probe, FINAL_ANSWER]);
    let outcome = agent.run(&backend, user("edit loop")).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(
        probes.load(Ordering::SeqCst),
        3,
        "every probe after a write executed"
    );
    assert_eq!(touches.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn degenerate_text_repetition_aborts_stream_early() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry())
        .with_budgets(AgentBudgets::default().with_token_budget(usize::MAX));
    let unit = "I will check the file again. ";
    let total_chunks = (4 * MIN_REPETITION_SPAN_BYTES).div_euclid(unit.len());
    let events: Vec<TokenEvent> = std::iter::repeat_with(|| TokenEvent::Content(unit.to_owned()))
        .take(total_chunks)
        .chain(std::iter::once(TokenEvent::Finish))
        .collect();
    let backend = ScriptedBackend::new(vec![events], Tail::Finish);
    let outcome = agent.run(&backend, user("go")).await;

    match &outcome.finish_reason {
        FinishReason::LoopDetected { details } => assert!(details.contains("repetition")),
        other => panic!("expected LoopDetected for degenerate repetition, got {other:?}"),
    }
    assert!(backend.aborts.load(Ordering::SeqCst) >= 1, "stream aborted");
    assert!(
        backend.pulled.load(Ordering::SeqCst) < total_chunks,
        "aborted before the stream ended"
    );
}

// ---------------------------------------------------------------- B.3 approvals & workspace

/// Approval provider that never answers.
#[derive(Debug)]
struct NeverAnswers;

impl ApprovalProvider for NeverAnswers {
    fn request_approval<'a>(
        &'a self,
        _tool_call: &'a ParsedToolCall,
        _permission: Permission,
    ) -> ApprovalFuture<'a> {
        Box::pin(std::future::pending())
    }
}

/// Approval provider that only approves once `expected` requests are in flight at the same time.
#[derive(Debug)]
struct RendezvousApprover {
    barrier: Arc<tokio::sync::Barrier>,
}

impl ApprovalProvider for RendezvousApprover {
    fn request_approval<'a>(
        &'a self,
        _tool_call: &'a ParsedToolCall,
        _permission: Permission,
    ) -> ApprovalFuture<'a> {
        let barrier = Arc::clone(&self.barrier);
        Box::pin(async move {
            let wait_result = barrier.wait().await;
            tracing::debug!(
                leader = wait_result.is_leader(),
                "approval rendezvous reached"
            );
            true
        })
    }
}

fn ask_policy_registry(ws: &Workspace, name: &str, counter: &Arc<AtomicUsize>) -> ToolRegistry {
    let mut registry = ws.registry();
    registry
        .register(counting_tool(name, Permission::Dangerous, counter))
        .expect("register fixture tool");
    let policy = Policy::default_desktop();
    assert!(
        policy.ask.contains(&Permission::Dangerous),
        "desktop policy asks before Dangerous tools"
    );
    registry.set_policy(policy);
    registry
}

#[tokio::test]
async fn approval_timeout_becomes_permission_denied() {
    let ws = Workspace::new();
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = AgentLoop::new(ask_policy_registry(&ws, "wipe", &runs))
        .with_approval_provider(Arc::new(NeverAnswers))
        .with_approval_timeout(SHORT_APPROVAL_TIMEOUT);
    let backend = ScriptedBackend::texts(&[&call_text("wipe"), FINAL_ANSWER]);
    let outcome = tokio::time::timeout(TEST_TIMEOUT, agent.run(&backend, user("wipe")))
        .await
        .expect("turn must not hang on an unanswered approval");

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    let results = tool_results(&outcome.messages);
    let (_, output, is_error) = results.first().expect("denial observation");
    assert!(*is_error);
    assert!(output.contains("permission"), "got {output}");
    assert!(output.contains(APPROVAL_TIMEOUT_REASON), "got {output}");
}

#[tokio::test]
async fn approvals_for_one_batch_are_requested_concurrently() {
    let ws = Workspace::new();
    let runs = Arc::new(AtomicUsize::new(0));
    let mut registry = ask_policy_registry(&ws, "wipe", &runs);
    registry
        .register(counting_tool("purge", Permission::Dangerous, &runs))
        .expect("register fixture tool");
    let agent = AgentLoop::new(registry)
        .with_approval_provider(Arc::new(RendezvousApprover {
            barrier: Arc::new(tokio::sync::Barrier::new(2)),
        }))
        .with_approval_timeout(Duration::from_secs(2));
    let batch = format!("{}{}", call_text("wipe"), call_text("purge"));
    let backend = ScriptedBackend::texts(&[&batch, FINAL_ANSWER]);
    let outcome = tokio::time::timeout(TEST_TIMEOUT, agent.run(&backend, user("both")))
        .await
        .expect("turn finished");

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(runs.load(Ordering::SeqCst), 2, "both approved together");
}

#[tokio::test]
async fn tool_results_stay_aligned_with_calls_across_nudge_and_timeout() {
    let ws = Workspace::new();
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = AgentLoop::new(ask_policy_registry(&ws, "wipe", &runs))
        .with_approval_provider(Arc::new(NeverAnswers))
        .with_approval_timeout(SHORT_APPROVAL_TIMEOUT);
    let batch = format!("{CALC_CALL}{}{CALC_CALL}", call_text("wipe"));
    let backend = ScriptedBackend::texts(&[CALC_CALL, &batch, FINAL_ANSWER]);
    let outcome = tokio::time::timeout(TEST_TIMEOUT, agent.run(&backend, user("mix")))
        .await
        .expect("turn finished");

    let calls = tool_call_ids(&outcome.messages);
    let results: Vec<ToolCallId> = tool_results(&outcome.messages)
        .into_iter()
        .map(|(id, _, _)| id)
        .collect();
    assert_eq!(calls, results, "one result per call, in call order");
}

#[tokio::test]
async fn missing_workspace_is_a_hard_error_not_a_temp_dir() {
    let runs = Arc::new(AtomicUsize::new(0));
    let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
    registry
        .register(counting_tool("probe", Permission::Pure, &runs))
        .expect("register fixture tool");
    let agent = AgentLoop::new(registry);
    let backend = ScriptedBackend::texts(&[&call_text("probe"), FINAL_ANSWER]);
    let outcome = agent.run(&backend, user("probe")).await;

    match &outcome.finish_reason {
        FinishReason::Error(msg) => assert!(msg.contains("workspace"), "got {msg}"),
        other => panic!("expected workspace error, got {other:?}"),
    }
    assert_eq!(
        runs.load(Ordering::SeqCst),
        0,
        "no tool ran without a workspace"
    );
}

// ---------------------------------------------------------------- B.4 ids, tokens, cancel, idle

#[tokio::test]
async fn message_and_tool_call_ids_are_unique_across_turns() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry()).with_conversation_id(ConversationId::new("l164"));
    let backend = ScriptedBackend::texts(&[CALC_CALL, FINAL_ANSWER, CALC_CALL, FINAL_ANSWER]);
    let first = agent.run(&backend, user("first")).await;
    let mut history = first.messages.clone();
    history.push(user_message("second"));
    let second = agent.run(&backend, history).await;

    let message_ids: Vec<_> = second.messages.iter().map(|m| m.id.clone()).collect();
    let unique: HashSet<_> = message_ids.iter().collect();
    assert_eq!(
        unique.len(),
        message_ids.len(),
        "message ids collide: {message_ids:?}"
    );
    let call_ids = tool_call_ids(&second.messages);
    let unique_calls: HashSet<_> = call_ids.iter().collect();
    assert_eq!(call_ids.len(), 2);
    assert_eq!(unique_calls.len(), 2, "tool call ids collide: {call_ids:?}");
}

#[tokio::test]
async fn token_budget_counts_tokens_not_chunks() {
    let ws = Workspace::new();
    let budget = 5;
    let agent = AgentLoop::new(ws.registry())
        .with_budgets(AgentBudgets::default().with_token_budget(budget));
    let one_chunk = vec![
        TokenEvent::Content("one two three four five six seven".to_owned()),
        TokenEvent::Finish,
    ];
    let backend = ScriptedBackend::new(vec![one_chunk], Tail::Finish);
    let outcome = agent.run(&backend, user("talk")).await;
    assert_eq!(
        outcome.finish_reason,
        FinishReason::BudgetExceeded(flm_agent::agent_loop::BudgetKind::Tokens)
    );

    let sampled: Vec<TokenEvent> = (0..budget)
        .map(|i| TokenEvent::content_with_token_id(format!("multi word piece {i} "), Some(7)))
        .chain(std::iter::once(TokenEvent::Finish))
        .collect();
    let backend = ScriptedBackend::new(vec![sampled], Tail::Finish);
    let outcome = agent.run(&backend, user("talk")).await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(
        outcome.stats.tokens_consumed, budget,
        "one token per sampled event"
    );
}

#[tokio::test]
async fn stop_request_cancels_a_stalled_stream() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry()).with_stream_idle_timeout(LONG_STREAM_IDLE);
    let control = agent.registry().execution_control().clone();
    let backend = ScriptedBackend::new(
        vec![vec![TokenEvent::Content("thinking".to_owned())]],
        Tail::Stall,
    );
    let stopper = tokio::spawn(async move {
        tokio::time::sleep(SHORT_APPROVAL_TIMEOUT).await;
        control.stop();
    });
    let outcome = tokio::time::timeout(TEST_TIMEOUT, agent.run(&backend, user("go")))
        .await
        .expect("cancellation must interrupt the stream");
    stopper.await.expect("stopper task");

    assert_eq!(outcome.finish_reason, FinishReason::Cancelled);
    assert!(backend.aborts.load(Ordering::SeqCst) >= 1);
    let partial = texts_of_role(&outcome.messages, Role::Assistant);
    assert_eq!(partial, vec!["thinking".to_owned()], "partial output kept");
}

#[tokio::test]
async fn idle_watchdog_is_clamped_to_remaining_wall_clock() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry())
        .with_stream_idle_timeout(LONG_STREAM_IDLE)
        .with_budgets(AgentBudgets::default().with_wall_clock_timeout(SHORT_APPROVAL_TIMEOUT));
    let backend = ScriptedBackend::new(vec![Vec::new()], Tail::Stall);
    let outcome = tokio::time::timeout(TEST_TIMEOUT, agent.run(&backend, user("go")))
        .await
        .expect("wall clock must bound a stalled stream");
    assert_eq!(outcome.finish_reason, FinishReason::Timeout);
    assert!(backend.aborts.load(Ordering::SeqCst) >= 1);
}

#[tokio::test]
async fn degenerate_word_salad_and_reasoning_repetition_abort_stream_early() {
    let ws = Workspace::new();
    let agent = AgentLoop::new(ws.registry())
        .with_budgets(AgentBudgets::default().with_token_budget(usize::MAX));

    // 1. Non-periodic word-salad loop in Content ("wait", "maybe", "let" with no fixed byte period)
    let word_salad_chunks = [
        "wait maybe wait ",
        "let wait maybe ",
        "wait wait let ",
        "maybe wait wait ",
        "wait maybe let ",
        "wait wait maybe ",
        "wait let wait ",
        "maybe wait wait ",
        "let wait maybe ",
        "wait wait wait ",
        "maybe wait let ",
        "wait wait maybe ",
    ];
    let salad_events: Vec<TokenEvent> = word_salad_chunks
        .iter()
        .map(|s| TokenEvent::Content((*s).to_owned()))
        .chain(std::iter::once(TokenEvent::Finish))
        .collect();
    let total_salad = salad_events.len();
    let backend_salad = ScriptedBackend::new(vec![salad_events], Tail::Finish);
    let outcome_salad = agent.run(&backend_salad, user("go")).await;
    match &outcome_salad.finish_reason {
        FinishReason::LoopDetected { details } => {
            assert!(details.contains("content repetition"), "got {details}");
        }
        other => panic!("expected LoopDetected for word-salad repetition, got {other:?}"),
    }
    assert!(backend_salad.aborts.load(Ordering::SeqCst) >= 1);
    assert!(backend_salad.pulled.load(Ordering::SeqCst) < total_salad);

    // 2. Periodic repetition on the Reasoning stream (`TokenEvent::Reasoning`)
    let reasoning_unit = "Let me reconsider the exact boundary condition. ";
    let total_reasoning_chunks = (4 * MIN_REPETITION_SPAN_BYTES).div_euclid(reasoning_unit.len());
    let reasoning_events: Vec<TokenEvent> =
        std::iter::repeat_with(|| TokenEvent::Reasoning(reasoning_unit.to_owned()))
            .take(total_reasoning_chunks)
            .chain(std::iter::once(TokenEvent::Finish))
            .collect();
    let backend_reasoning = ScriptedBackend::new(vec![reasoning_events], Tail::Finish);
    let outcome_reasoning = agent.run(&backend_reasoning, user("think")).await;
    match &outcome_reasoning.finish_reason {
        FinishReason::LoopDetected { details } => {
            assert!(details.contains("reasoning repetition"), "got {details}");
        }
        other => panic!("expected LoopDetected for reasoning repetition, got {other:?}"),
    }
    assert!(backend_reasoning.aborts.load(Ordering::SeqCst) >= 1);
    assert!(backend_reasoning.pulled.load(Ordering::SeqCst) < total_reasoning_chunks);
}

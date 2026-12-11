// verification-level: V5
//! Comprehensive integration and unit tests for the agent loop
//! and tool-execution hardening.
#![cfg(test)]

mod workspace_support;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    agent_loop::{
        ASST_STEP_ID_PREFIX, AgentBudgets, AgentLoop, AgentLoopEvent, AgentPhase, AutoDenier,
        BudgetKind, DEFAULT_GENERATION_TEMPERATURE, DEFAULT_GENERATION_TOP_P, FinishReason,
        FnApprovalProvider, FnYieldHandler, LoopDetector, SYSTEM_MESSAGE_ID, TOOL_STEP_ID_PREFIX,
        Yielded, canonical_json, compute_tool_call_hash,
    },
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    hardening::{
        HardenedToolOutput, TRUNCATION_MARKER_EXTRA_CAPACITY, TRUNCATION_MARKER_PREFIX,
        TRUNCATION_MARKER_SUFFIX, format_tool_error, format_tool_response,
        format_tool_result_value, prevalidate_tool_args, truncate_tool_result,
    },
    message::{ContentPart, Message, MessageMeta, Role},
    permission::Permission,
    policy::Policy,
    registry::ToolRegistry,
    tool::{
        AsyncFunctionTool, DEFAULT_TOOL_TIMEOUT, FunctionTool, TOOL_ARGS_MAX_BYTES,
        TOOL_RESULT_MAX_BYTES, ToolError, ToolSpec,
    },
    types::{ConversationId, MessageId, TokenCount, ToolCallId, ToolName},
};

#[derive(Debug, Clone)]
struct MockBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
}

impl MockBackend {
    fn new(responses: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(responses)),
        }
    }

    fn from_text_responses(texts: &[&str]) -> Self {
        let responses = texts
            .iter()
            .map(|&t| vec![TokenEvent::Content(t.to_owned()), TokenEvent::Finish])
            .collect();
        Self::new(responses)
    }
}

#[derive(Debug)]
struct MockGenerationHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
    delay: Duration,
}

impl GenerationHandle for MockGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let delay = self.delay;
        let event = if self.cursor < self.events.len() {
            let ev = self.events.get(self.cursor).cloned();
            self.cursor = self.cursor.saturating_add(1);
            ev
        } else {
            None
        };
        Box::pin(async move {
            if delay > Duration::ZERO {
                tokio::time::sleep(delay).await;
            }
            event
        })
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = match self.responses.lock() {
            Ok(mut guard) => {
                if guard.is_empty() {
                    vec![TokenEvent::Finish]
                } else {
                    guard.remove(0)
                }
            }
            Err(e) => {
                return Box::pin(std::future::ready(Err(format!(
                    "mock backend responses mutex lock poisoned: {e}"
                ))));
            }
        };
        let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle {
            events,
            cursor: 0,
            delay: Duration::ZERO,
        });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

#[derive(Debug, Clone)]
struct DelayedBackend {
    caps: BackendCaps,
    delay: Duration,
}

impl DelayedBackend {
    const fn new(delay: Duration) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            delay,
        }
    }
}

impl InferenceBackend for DelayedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle {
            events: vec![
                TokenEvent::Content("slow token 1".to_owned()),
                TokenEvent::Content("slow token 2".to_owned()),
                TokenEvent::Finish,
            ],
            cursor: 0,
            delay: self.delay,
        });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

fn make_user_message(text: &str) -> Message {
    Message {
        id: MessageId::new("msg_user_1"),
        role: Role::User,
        content: vec![ContentPart::Text(text.to_owned())],
        meta: MessageMeta {
            token_count: None,
            model: None,
            created_at: None,
            stats: None,
            parent: None,
            ..Default::default()
        },
    }
}

#[tokio::test]
async fn test_normal_agent_loop_multistep_lifecycle() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"40 + 2\"}}</tool_call>",
        "The result of 40 + 2 is 42.",
    ]);

    let initial = vec![make_user_message("What is 40 + 2?")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.steps, 2);
    assert_eq!(outcome.stats.tool_calls, 1);
    assert_eq!(outcome.messages.len(), 4);

    let Some(asst_call_msg) = outcome.messages.get(1) else {
        panic!("missing assistant call message");
    };
    assert_eq!(asst_call_msg.role, Role::Assistant);
    assert!(asst_call_msg.id.as_str().starts_with(ASST_STEP_ID_PREFIX));
    assert!(matches!(
        &asst_call_msg.content.first(),
        Some(ContentPart::ToolCall { name, .. }) if name == "calculator"
    ));

    let Some(tool_res_msg) = outcome.messages.get(2) else {
        panic!("missing tool response message");
    };
    assert_eq!(tool_res_msg.role, Role::Tool);
    assert!(tool_res_msg.id.as_str().starts_with(TOOL_STEP_ID_PREFIX));
    if let Some(ContentPart::ToolResult {
        output, is_error, ..
    }) = tool_res_msg.content.first()
    {
        assert!(!*is_error);
        assert!(output.contains("42"));
    } else {
        panic!("expected ToolResult content part");
    }

    let Some(final_msg) = outcome.messages.get(3) else {
        panic!("missing final assistant message");
    };
    assert_eq!(final_msg.role, Role::Assistant);
    assert_eq!(
        final_msg.content.first(),
        Some(&ContentPart::Text("The result of 40 + 2 is 42.".to_owned()))
    );
}

fn assert_diagnostic_events_contain(events: &[AgentLoopEvent]) {
    assert!(events.iter().any(|e| matches!(
        e,
        AgentLoopEvent::PhaseTransition {
            phase: AgentPhase::Render,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        AgentLoopEvent::PhaseTransition {
            phase: AgentPhase::Generate,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        AgentLoopEvent::PhaseTransition {
            phase: AgentPhase::Parse,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        AgentLoopEvent::PhaseTransition {
            phase: AgentPhase::Approve,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        AgentLoopEvent::PhaseTransition {
            phase: AgentPhase::Execute,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        AgentLoopEvent::PhaseTransition {
            phase: AgentPhase::Observe,
            ..
        }
    )));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentLoopEvent::Yielded(_)))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentLoopEvent::ToolExecutionStarted { .. }))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentLoopEvent::ToolExecutionCompleted { .. }))
    );
}

#[tokio::test]
async fn test_diagnostic_events_stream() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"clock\", \"arguments\": {}}</tool_call>",
        "Current time confirmed.",
    ]);

    let captured_events = Arc::new(Mutex::new(Vec::new()));
    let event_sink = captured_events.clone();

    let initial = vec![make_user_message("What time is it?")];
    let outcome = agent_loop
        .run_with_events(&backend, initial, move |ev: AgentLoopEvent| {
            let mut guard = match event_sink.lock() {
                Ok(guard) => guard,
                Err(e) => panic!("event sink mutex lock poisoned: {e}"),
            };
            guard.push(ev);
        })
        .await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);

    let events = match captured_events.lock() {
        Ok(guard) => guard.clone(),
        Err(e) => panic!("captured events mutex lock poisoned: {e}"),
    };
    assert_diagnostic_events_contain(&events);
}

#[tokio::test]
async fn test_loop_detection_consecutive_duplicate() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));

    // Nudge-first (`L164.B.2`): the 2nd identical call is answered with a nudge, the 3rd aborts.
    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2 + 2\"}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2 + 2\"}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2 + 2\"}}</tool_call>",
    ]);

    let initial = vec![make_user_message("Calculate 2 + 2 repeatedly")];
    let outcome = agent_loop.run(&backend, initial).await;

    match outcome.finish_reason {
        FinishReason::LoopDetected { details } => {
            assert!(details.contains("consecutive duplicate tool call"));
            assert!(details.contains("calculator"));
        }
        other => panic!("expected LoopDetected, got {other:?}"),
    }
}

#[tokio::test]
async fn test_loop_detection_canonical_json_invariance() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {  \"expression\":   \"1 + 1\"  }}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {  \"expression\":   \"1 + 1\"  }}</tool_call>",
    ]);

    let initial = vec![make_user_message("Calculate 1 + 1")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert!(matches!(
        outcome.finish_reason,
        FinishReason::LoopDetected { .. }
    ));
}

#[tokio::test]
async fn test_loop_detection_two_cycle_repetition() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"clock\", \"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}</tool_call>",
        "<tool_call>{\"name\": \"clock\", \"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}</tool_call>",
    ]);

    let initial = vec![make_user_message("Cycle between clock and calculator")];
    let outcome = agent_loop.run(&backend, initial).await;

    match outcome.finish_reason {
        FinishReason::LoopDetected { details } => {
            assert!(details.contains("repeating 2-step cycle detected"));
        }
        other => panic!("expected LoopDetected 2-step cycle, got {other:?}"),
    }
}

#[tokio::test]
async fn test_loop_detection_three_cycle_repetition() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"clock\", \"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}</tool_call>",
        "<tool_call>{\"name\": \"random\", \"arguments\": {\"kind\": \"integer\", \"min\": 1, \"max\": 10}}</tool_call>",
        "<tool_call>{\"name\": \"clock\", \"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}</tool_call>",
        "<tool_call>{\"name\": \"random\", \"arguments\": {\"kind\": \"integer\", \"min\": 1, \"max\": 10}}</tool_call>",
        "<tool_call>{\"name\": \"random\", \"arguments\": {\"kind\": \"integer\", \"min\": 1, \"max\": 10}}</tool_call>",
    ]);

    let initial = vec![make_user_message("Cycle through 3 tools")];
    let outcome = agent_loop.run(&backend, initial).await;

    match outcome.finish_reason {
        FinishReason::LoopDetected { details } => {
            assert!(details.contains("repeating 3-step cycle detected"));
        }
        other => panic!("expected LoopDetected 3-step cycle, got {other:?}"),
    }
}

#[test]
fn test_loop_detector_unit_and_canonical_json() {
    let mut detector = LoopDetector::new();
    assert_eq!(detector.len(), 0);
    assert!(detector.is_empty());

    let val1 = serde_json::json!({"b": 2, "a": 1, "nested": {"z": 10, "y": 9}});
    let val2 = serde_json::json!({"nested": {"y": 9, "z": 10}, "a": 1, "b": 2});

    let canonical1 = canonical_json(&val1);
    let canonical2 = canonical_json(&val2);
    assert_eq!(canonical1, canonical2);

    let hash1 = compute_tool_call_hash("test_tool", &val1);
    let hash2 = compute_tool_call_hash("test_tool", &val2);
    assert_eq!(hash1, hash2);

    assert!(
        detector
            .check_and_record("tool_a", &serde_json::json!({}))
            .is_ok()
    );
    assert_eq!(detector.len(), 1);
    assert!(!detector.is_empty());

    detector.clear();
    assert_eq!(detector.len(), 0);
    assert!(detector.is_empty());
}

#[tokio::test]
async fn test_budget_exhaustion_max_steps() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let budgets = AgentBudgets::default().with_max_steps(3);
    let agent_loop =
        AgentLoop::new(workspace_support::with_test_workspace(registry)).with_budgets(budgets);

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2 + 2\"}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"3 + 3\"}}</tool_call>",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"4 + 4\"}}</tool_call>",
    ]);

    let initial = vec![make_user_message("Count to infinity")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(
        outcome.finish_reason,
        FinishReason::BudgetExceeded(BudgetKind::Steps)
    );
    assert_eq!(outcome.stats.steps, 3);
}

#[tokio::test]
async fn test_budget_exhaustion_max_tool_calls() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let budgets = AgentBudgets::default().with_max_tool_calls(2);
    let agent_loop =
        AgentLoop::new(workspace_support::with_test_workspace(registry)).with_budgets(budgets);

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}</tool_call><tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2 + 2\"}}</tool_call><tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"3 + 3\"}}</tool_call>",
    ]);

    let initial = vec![make_user_message("Run 3 parallel calculators")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(
        outcome.finish_reason,
        FinishReason::BudgetExceeded(BudgetKind::ToolCalls)
    );
}

#[tokio::test]
async fn test_budget_exhaustion_tokens() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let budgets = AgentBudgets::default().with_token_budget(5);
    let agent_loop =
        AgentLoop::new(workspace_support::with_test_workspace(registry)).with_budgets(budgets);

    let long_response = vec![
        TokenEvent::Content("one ".to_owned()),
        TokenEvent::Content("two ".to_owned()),
        TokenEvent::Content("three ".to_owned()),
        TokenEvent::Content("four ".to_owned()),
        TokenEvent::Content("five ".to_owned()),
        TokenEvent::Content("six ".to_owned()),
        TokenEvent::Content("seven ".to_owned()),
    ];
    let backend = MockBackend::new(vec![long_response]);

    let initial = vec![make_user_message("Generate long text")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(
        outcome.finish_reason,
        FinishReason::BudgetExceeded(BudgetKind::Tokens)
    );
}

#[tokio::test]
async fn test_budget_exhaustion_wall_clock_timeout() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let budgets = AgentBudgets::default().with_wall_clock_timeout(Duration::from_millis(20));
    let agent_loop =
        AgentLoop::new(workspace_support::with_test_workspace(registry)).with_budgets(budgets);

    let backend = DelayedBackend::new(Duration::from_millis(30));
    let initial = vec![make_user_message("Hello")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Timeout);
}

#[tokio::test]
async fn test_tool_gap_yielding_event() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let captured_yields = Arc::new(Mutex::new(Vec::new()));
    let yield_sink = captured_yields.clone();

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_yield_handler(Arc::new(FnYieldHandler::new(move |y: Yielded| {
            let mut guard = match yield_sink.lock() {
                Ok(guard) => guard,
                Err(e) => panic!("yield sink mutex lock poisoned: {e}"),
            };
            guard.push(y);
        })));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"clock\", \"arguments\": {}}</tool_call>",
        "The clock is checked.",
    ]);

    let initial = vec![make_user_message("Check the clock")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let yields = match captured_yields.lock() {
        Ok(guard) => guard.clone(),
        Err(e) => panic!("captured yields mutex lock poisoned: {e}"),
    };
    assert_eq!(yields.len(), 1);
    assert_eq!(
        yields.first().and_then(|y| y.expected_idle),
        Some(DEFAULT_TOOL_TIMEOUT)
    );
}

#[tokio::test]
async fn test_approval_denial_synthesizes_error_observation_without_execution() {
    let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let spy_invocations = Arc::new(AtomicUsize::new(0));
    let spy_counter = spy_invocations.clone();

    let dangerous_spec = ToolSpec::new(
        ToolName::new("dangerous_wipe"),
        "Dangerous wipe tool",
        ToolSpec::empty_parameters(),
    );
    let dangerous_tool = FunctionTool::new(dangerous_spec, Permission::Dangerous, move |_args| {
        spy_counter.fetch_add(1, Ordering::SeqCst);
        Ok(serde_json::json!({"status": "wiped"}))
    });
    assert!(registry.register(dangerous_tool).is_ok());

    let mut policy = Policy::default_desktop();
    policy.ask.insert(Permission::Dangerous);
    registry.set_policy(policy);

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_approval_provider(Arc::new(AutoDenier));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"dangerous_wipe\", \"arguments\": {}}</tool_call>",
        "I understand the wipe was denied.",
    ]);

    let initial = vec![make_user_message("Wipe everything")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(spy_invocations.load(Ordering::SeqCst), 0);

    let Some(tool_msg) = outcome.messages.get(2) else {
        panic!("missing tool response message");
    };
    assert_eq!(tool_msg.role, Role::Tool);
    if let Some(ContentPart::ToolResult {
        output, is_error, ..
    }) = tool_msg.content.first()
    {
        assert!(*is_error);
        assert!(output.contains("permission_denied") || output.contains("permission denied"));
    } else {
        panic!("expected ToolResult error observation");
    }
}

#[tokio::test]
async fn test_approval_provider_dynamic_filter() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let dangerous_spec = ToolSpec::new(
        ToolName::new("custom_exec"),
        "Custom execution",
        ToolSpec::empty_parameters(),
    );
    let tool = FunctionTool::new(dangerous_spec, Permission::Dangerous, |_args| {
        Ok(serde_json::json!({"executed": true}))
    });
    assert!(registry.register(tool).is_ok());

    let mut policy = Policy::default_desktop();
    policy.ask.insert(Permission::Dangerous);
    registry.set_policy(policy);

    let approver = FnApprovalProvider::new(|call, _perm| call.name == "custom_exec");
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_approval_provider(Arc::new(approver));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"custom_exec\", \"arguments\": {}}</tool_call>",
        "Done.",
    ]);

    let initial = vec![make_user_message("Run custom exec")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let Some(tool_msg) = outcome.messages.get(2) else {
        panic!("missing tool response message");
    };
    if let Some(ContentPart::ToolResult { is_error, .. }) = tool_msg.content.first() {
        assert!(!*is_error);
    } else {
        panic!("expected ToolResult success");
    }
}

#[tokio::test]
async fn test_schema_prevalidation_rejection_without_invocation() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let spy_invocations = Arc::new(AtomicUsize::new(0));
    let spy_counter = spy_invocations.clone();

    let strict_spec = ToolSpec::new(
        ToolName::new("strict_op"),
        "Requires required_key of type integer",
        serde_json::json!({
            "type": "object",
            "required": ["count"],
            "properties": {
                "count": { "type": "integer" }
            }
        }),
    );
    let strict_tool = FunctionTool::new(strict_spec.clone(), Permission::Pure, move |_args| {
        spy_counter.fetch_add(1, Ordering::SeqCst);
        Ok(serde_json::json!({"ok": true}))
    });
    assert!(registry.register(strict_tool).is_ok());

    assert!(prevalidate_tool_args(&strict_spec, &serde_json::json!({"count": 5})).is_ok());
    assert!(prevalidate_tool_args(&strict_spec, &serde_json::json!({})).is_err());
    let huge_str = "x".repeat(TOOL_ARGS_MAX_BYTES.saturating_add(1));
    assert!(
        prevalidate_tool_args(
            &strict_spec,
            &serde_json::json!({"count": 1, "pad": huge_str})
        )
        .is_err()
    );

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"strict_op\", \"arguments\": {\"wrong_key\": 123}}</tool_call>",
        "Failed due to invalid arguments.",
    ]);

    let initial = vec![make_user_message("Run strict op")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(spy_invocations.load(Ordering::SeqCst), 0);

    let Some(tool_msg) = outcome.messages.get(2) else {
        panic!("missing tool response message");
    };
    if let Some(ContentPart::ToolResult {
        output, is_error, ..
    }) = tool_msg.content.first()
    {
        assert!(*is_error);
        assert!(output.contains("invalid_args"));
        assert!(output.contains("missing required argument"));
    } else {
        panic!("expected ToolResult invalid_args");
    }
}

#[tokio::test]
async fn test_tool_result_truncation_marker() {
    let (normal, was_trunc, trunc_bytes) = truncate_tool_result("hello world", 100);
    assert_eq!(normal, "hello world");
    assert!(!was_trunc);
    assert_eq!(trunc_bytes, 0);

    let large_text = "a".repeat(40_000);
    let (truncated, was_trunc, trunc_bytes) =
        truncate_tool_result(&large_text, TOOL_RESULT_MAX_BYTES);
    assert!(was_trunc);
    let expected_trunc = 40_000_usize
        .saturating_sub(TOOL_RESULT_MAX_BYTES.saturating_sub(TRUNCATION_MARKER_EXTRA_CAPACITY * 2));
    assert_eq!(trunc_bytes, expected_trunc);
    assert!(truncated.contains(TRUNCATION_MARKER_PREFIX));
    assert!(truncated.contains(&format!(
        "{TRUNCATION_MARKER_PREFIX}{expected_trunc}{TRUNCATION_MARKER_SUFFIX}"
    )));

    let val = serde_json::json!({"data": "x".repeat(40_000)});
    let (val_formatted, val_trunc, _) = format_tool_result_value(&val, TOOL_RESULT_MAX_BYTES);
    assert!(val_trunc);
    assert!(val_formatted.contains(TRUNCATION_MARKER_PREFIX));

    assert_eq!(TRUNCATION_MARKER_EXTRA_CAPACITY, 32);
    assert!((DEFAULT_GENERATION_TEMPERATURE - 0.7).abs() < f32::EPSILON);
    assert!((DEFAULT_GENERATION_TOP_P - 0.9).abs() < f32::EPSILON);
}

#[tokio::test]
async fn test_tool_execution_timeout_enforcement() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());

    let slow_spec = ToolSpec::new(
        ToolName::new("slow_tool"),
        "Sleeps longer than timeout",
        ToolSpec::empty_parameters(),
    );
    let slow_tool = AsyncFunctionTool::new(slow_spec, Permission::Pure, |_args| {
        Box::pin(async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            Ok(serde_json::json!({"status": "done"}))
        })
    })
    .with_timeout(Duration::from_millis(20));
    assert!(registry.register(slow_tool).is_ok());

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"slow_tool\", \"arguments\": {}}</tool_call>",
        "Slow tool failed as expected.",
    ]);

    let initial = vec![make_user_message("Run slow tool")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let Some(tool_msg) = outcome.messages.get(2) else {
        panic!("missing tool response message");
    };
    if let Some(ContentPart::ToolResult {
        output, is_error, ..
    }) = tool_msg.content.first()
    {
        assert!(*is_error);
        assert!(output.contains("timeout"));
    } else {
        panic!("expected ToolResult timeout error");
    }
}

#[tokio::test]
async fn test_async_function_tool_and_parallel_execution() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());

    let async_spec = ToolSpec::new(
        ToolName::new("async_fetch"),
        "Async mock fetch",
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": { "type": "integer" }
            }
        }),
    );
    let async_tool = AsyncFunctionTool::new(async_spec, Permission::Pure, |_args| {
        Box::pin(async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            Ok(serde_json::json!({"fetched": true}))
        })
    });
    assert!(registry.register(async_tool).is_ok());

    let budgets = AgentBudgets::default().with_max_parallel_tool_calls(2);
    let agent_loop =
        AgentLoop::new(workspace_support::with_test_workspace(registry)).with_budgets(budgets);

    let backend = MockBackend::from_text_responses(&[
        "<tool_call>{\"name\": \"async_fetch\", \"arguments\": {\"id\": 1}}</tool_call><tool_call>{\"name\": \"async_fetch\", \"arguments\": {\"id\": 2}}</tool_call>",
        "Both fetched.",
    ]);

    let initial = vec![make_user_message("Fetch two items concurrently")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.tool_calls, 2);
}

#[tokio::test]
async fn test_conversation_id_and_system_prompt_configuration() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let conv_id = ConversationId::new("conv_12345");
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_conversation_id(conv_id)
        .with_system_prompt(concat!("You are ", "a helpful assistant."));

    let backend = MockBackend::from_text_responses(&["Hello, world!"]);
    let initial = vec![make_user_message("Hi")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let Some(first_msg) = outcome.messages.first() else {
        panic!("missing system message");
    };
    assert_eq!(first_msg.role, Role::System);
    assert_eq!(first_msg.id.as_str(), SYSTEM_MESSAGE_ID);
    assert_eq!(
        first_msg.content.first().and_then(|p| match p {
            ContentPart::Text(t) => Some(t.trim()),
            _ => None,
        }),
        Some("You are a helpful assistant.")
    );
}

#[tokio::test]
async fn test_reasoning_channel_interleaving() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));

    let reasoning_response = vec![
        TokenEvent::Reasoning("I should check the time first.\n".to_owned()),
        TokenEvent::Content(
            "<tool_call>{\"name\": \"clock\", \"arguments\": {}}</tool_call>".to_owned(),
        ),
        TokenEvent::Finish,
    ];
    let final_response = vec![
        TokenEvent::Content("The time check is done.".to_owned()),
        TokenEvent::Finish,
    ];
    let backend = MockBackend::new(vec![reasoning_response, final_response]);

    let initial = vec![make_user_message("What time is it?")];
    let outcome = agent_loop.run(&backend, initial).await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let Some(asst_msg) = outcome.messages.get(1) else {
        panic!("missing assistant message");
    };
    assert_eq!(asst_msg.role, Role::Assistant);

    let mut found_reasoning = false;
    let mut found_call = false;
    for part in &asst_msg.content {
        match part {
            ContentPart::Reasoning(r) => {
                assert!(r.contains("check the time"));
                found_reasoning = true;
            }
            ContentPart::ToolCall { name, .. } => {
                assert_eq!(name, "clock");
                found_call = true;
            }
            _ => {}
        }
    }
    assert!(found_reasoning);
    assert!(found_call);
}

#[test]
fn test_hardening_helpers_and_errors() {
    let err = ToolError::UnknownTool {
        name: ToolName::new("missing_tool"),
    };
    let formatted_err = format_tool_error(&err);
    assert!(formatted_err.contains("unknown_tool"));
    assert!(formatted_err.contains("missing_tool"));

    let response_tag = format_tool_response("test output");
    assert!(response_tag.starts_with("<tool_response>"));
    assert!(response_tag.ends_with("</tool_response>"));

    let output_success = HardenedToolOutput::success(
        ToolCallId::new("call_1"),
        ToolName::new("my_tool"),
        "success output".to_owned(),
        false,
        0,
        flm_agent::Provenance::Local,
    );
    assert_eq!(
        output_success.to_tool_response(),
        "<tool_response>success output</tool_response>"
    );
    assert!(output_success.provenance.is_local());

    let output_err = HardenedToolOutput::error(
        ToolCallId::new("call_2"),
        ToolName::new("my_tool"),
        &err,
        flm_agent::Provenance::Local,
    );
    assert!(output_err.is_error);
    assert!(output_err.to_tool_response().contains("unknown_tool"));
    assert!(output_err.provenance.is_local());
}

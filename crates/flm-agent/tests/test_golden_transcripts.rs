// verification-level: V4
#![forbid(unsafe_code)]
//! Golden transcript integration tests.
//!
//! Verifies 9 deterministic agent scenarios against golden `.jsonl` transcripts
//! using `TranscriptHarness` and `MockScriptBackend` with zero GPU usage and < 50 MB RSS.
#![cfg(test)]

mod workspace_support;

use std::{path::PathBuf, sync::Arc, time::Duration};

use flm_agent::{
    agent_loop::{AgentBudgets, AgentLoop, AutoDenier, BudgetKind, FinishReason},
    context::{CharTokenEstimator, ContextBudgetConfig, ContextPlanner},
    message::{ContentPart, Message, MessageMeta, Role},
    permission::Permission,
    policy::Policy,
    registry::ToolRegistry,
    task::{MemTaskStore, TaskCheckpoint, TaskId, TaskKind, TaskRecord, TaskStatus},
    tool::{AsyncFunctionTool, FunctionTool, ToolSpec},
    tools::CalculatorTool,
    transcript::{DirectiveKind, MockScriptBackend, ScriptDirective, TranscriptHarness},
    types::{MessageId, ToolName, TurnId},
};

fn resolve_golden_file(test_name: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root_golden = manifest_dir
        .join("../../tests/agent")
        .join(format!("{test_name}.jsonl"));
    if root_golden.exists() {
        root_golden
    } else {
        manifest_dir
            .join("tests/agent")
            .join(format!("{test_name}.jsonl"))
    }
}

fn verify_golden(test_name: &str, actual_lines: &[String]) {
    let file_path = resolve_golden_file(test_name);
    assert!(
        file_path.exists(),
        "golden transcript fixture '{}' must exist on disk",
        file_path.display()
    );
    let result = TranscriptHarness::verify_file(actual_lines, &file_path);
    assert!(
        result.is_ok(),
        "Golden transcript mismatch for {test_name}: {:?}",
        result.err()
    );
}

fn make_user_message(text: &str) -> Vec<Message> {
    vec![Message {
        id: MessageId::new("msg_user_1"),
        role: Role::User,
        content: vec![ContentPart::Text(text.to_owned())],
        meta: MessageMeta::default(),
    }]
}

#[tokio::test]
async fn test_golden_single_tool_call() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Reasoning),
            text: Some("Calculating sum of 40 and 2.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"40 + 2\"}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some("The sum of 40 and 2 is 42.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("stop".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    let reg_result = registry.register(CalculatorTool::new());
    assert!(reg_result.is_ok());

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let harness = TranscriptHarness::new();
    let messages = make_user_message("Calculate 40 + 2");

    let (outcome, lines) = harness
        .run_transcript(&agent_loop, &backend, messages)
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.steps, 2);
    assert_eq!(outcome.stats.tool_calls, 1);

    verify_golden("single_tool_call", &lines);
}

#[tokio::test]
async fn test_golden_parallel_tool_calls() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"10 + 20\"}}</tool_call><tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"30 + 40\"}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some("The results are 30 and 70.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("stop".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    assert!(registry.register(CalculatorTool::new()).is_ok());

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let harness = TranscriptHarness::new();
    let messages = make_user_message("Calculate 10+20 and 30+40");

    let (outcome, lines) = harness
        .run_transcript(&agent_loop, &backend, messages)
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.steps, 2);
    assert_eq!(outcome.stats.tool_calls, 2);

    verify_golden("parallel_tool_calls", &lines);
}

#[tokio::test]
async fn test_golden_denied_approval() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"dangerous_action\", \"arguments\": {\"target\": \"all\"}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some("The action was denied.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("stop".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    let spec = ToolSpec::new(
        ToolName::new("dangerous_action"),
        "dangerous action",
        ToolSpec::empty_parameters(),
    );
    let dangerous_tool = FunctionTool::new(spec, Permission::Dangerous, |_args| {
        Ok(serde_json::json!({"status": "deleted"}))
    });
    assert!(registry.register(dangerous_tool).is_ok());

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_approval_provider(Arc::new(AutoDenier));
    let harness = TranscriptHarness::new();
    let messages = make_user_message("Delete everything");

    let (outcome, lines) = harness
        .run_transcript(&agent_loop, &backend, messages)
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.steps, 2);
    assert_eq!(outcome.stats.tool_calls, 1);

    verify_golden("denied_approval", &lines);
}

#[tokio::test]
async fn test_golden_tool_timeout() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"slow_tool\", \"arguments\": {}}</tool_call>".to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some("Operation timed out.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("stop".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    let spec = ToolSpec::new(
        ToolName::new("slow_tool"),
        "slow tool",
        ToolSpec::empty_parameters(),
    );
    let slow_tool = AsyncFunctionTool::new(spec, Permission::Pure, |_args| {
        Box::pin(async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            Ok(serde_json::json!({"status": "done"}))
        })
    })
    .with_timeout(Duration::from_millis(5));
    assert!(registry.register(slow_tool).is_ok());

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let harness = TranscriptHarness::new();
    let messages = make_user_message("Execute slow tool");

    let (outcome, lines) = harness
        .run_transcript(&agent_loop, &backend, messages)
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.steps, 2);
    assert_eq!(outcome.stats.tool_calls, 1);

    verify_golden("tool_timeout", &lines);
}

#[tokio::test]
async fn test_golden_malformed_json_repair() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"5 * 5\",,}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some("5 * 5 = 25.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("stop".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    assert!(registry.register(CalculatorTool::new()).is_ok());

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let harness = TranscriptHarness::new();
    let messages = make_user_message("Compute 5 * 5");

    let (outcome, lines) = harness
        .run_transcript(&agent_loop, &backend, messages)
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    // Unrepairable arguments are a typed malformed call answered with a `<tool_error>`
    // observation, never executed with silently emptied arguments (`L164.B.1`).
    assert_eq!(outcome.stats.steps, 2);
    assert_eq!(outcome.stats.tool_calls, 0);

    verify_golden("malformed_json_repair", &lines);
}

#[tokio::test]
async fn test_golden_loop_detection() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1+1\"}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1+1\"}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1+1\"}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    assert!(registry.register(CalculatorTool::new()).is_ok());

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let harness = TranscriptHarness::new();
    let messages = make_user_message("Repeat 1+1");

    let (outcome, lines) = harness
        .run_transcript(&agent_loop, &backend, messages)
        .await;
    match outcome.finish_reason {
        FinishReason::LoopDetected { .. } => {}
        other => panic!("expected LoopDetected, got {other:?}"),
    }
    // Nudge-first (`L164.B.2`): step 1 is answered with a nudge, step 2 aborts.
    assert_eq!(outcome.stats.steps, 3);
    assert_eq!(outcome.stats.tool_calls, 2);

    verify_golden("loop_detection", &lines);
}

#[tokio::test]
async fn test_golden_budget_exhaustion() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"10\"}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    assert!(registry.register(CalculatorTool::new()).is_ok());

    let budgets = AgentBudgets {
        max_steps: 1,
        ..AgentBudgets::default()
    };
    let agent_loop =
        AgentLoop::new(workspace_support::with_test_workspace(registry)).with_budgets(budgets);
    let harness = TranscriptHarness::new();
    let messages = make_user_message("Run single step limit");

    let (outcome, lines) = harness
        .run_transcript(&agent_loop, &backend, messages)
        .await;
    assert_eq!(
        outcome.finish_reason,
        FinishReason::BudgetExceeded(BudgetKind::Steps)
    );
    assert_eq!(outcome.stats.steps, 1);
    assert_eq!(outcome.stats.tool_calls, 1);

    verify_golden("budget_exhaustion", &lines);
}

#[tokio::test]
async fn test_golden_checkpoint_resume() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(
                "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"21 * 2\"}}</tool_call>"
                    .to_owned(),
            ),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("tool_calls".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some("The result is 42.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("stop".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    assert!(registry.register(CalculatorTool::new()).is_ok());

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let store = MemTaskStore::new();

    let initial_checkpoint = TaskCheckpoint::new_initial(
        MessageId::new("msg_user_1"),
        make_user_message("Calculate 21 * 2"),
        AgentBudgets::default(),
    );
    let mut task = TaskRecord::new(
        TaskId::new("task_golden_1"),
        TaskKind::Generation {
            turn: TurnId::new("turn_1"),
        },
        initial_checkpoint,
    );

    let harness = TranscriptHarness::new();
    let result = harness
        .run_transcript_durable(&agent_loop, &backend, &mut task, &store)
        .await;
    assert!(result.is_ok());
    let (outcome, lines) = result.expect("durable run failed");

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.steps, 2);
    assert_eq!(outcome.stats.tool_calls, 1);
    assert_eq!(task.status, TaskStatus::Completed);

    verify_golden("checkpoint_resume", &lines);
}

fn create_golden_compaction_messages() -> Vec<Message> {
    let long_user =
        "Tell me the extended history of ancient algorithms and compute machinery in detail. "
            .repeat(6);
    let long_asst = "Here is the comprehensive chronological summary of compute machinery from abacus to modern GPUs. ".repeat(6);

    vec![
        Message {
            id: MessageId::new("msg_sys"),
            role: Role::System,
            content: vec![ContentPart::Text(
                concat!("You are ", "an assistant.").to_owned(),
            )],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("msg_u1"),
            role: Role::User,
            content: vec![ContentPart::Text(long_user)],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("msg_a1"),
            role: Role::Assistant,
            content: vec![
                ContentPart::Reasoning("Reasoning step through compute history".repeat(5)),
                ContentPart::Text(long_asst),
            ],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("msg_u2"),
            role: Role::User,
            content: vec![ContentPart::Text("What is the next topic?".to_owned())],
            meta: MessageMeta::default(),
        },
    ]
}

#[tokio::test]
async fn test_golden_context_compaction() {
    let directives = vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some("Summary of ancient algorithms and compute machinery.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("stop".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some("Compacted context handled successfully.".to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            reason: Some("stop".to_owned()),
            ..Default::default()
        },
    ];

    let backend = MockScriptBackend::new(directives);
    let mut registry = ToolRegistry::new(Policy::default());
    registry.set_tool_enabled(flm_agent::names::TOOL_NAME_READ_OBSERVATION, false);

    let config = ContextBudgetConfig::new(200, 50, 10);
    let counter = Arc::new(CharTokenEstimator);
    let planner = ContextPlanner::new(config, counter);
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_context_planner(planner);

    let messages = create_golden_compaction_messages();
    let harness = TranscriptHarness::new();
    let (outcome, lines) = harness
        .run_transcript(&agent_loop, &backend, messages)
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.steps, 1);

    verify_golden("context_compaction", &lines);
}

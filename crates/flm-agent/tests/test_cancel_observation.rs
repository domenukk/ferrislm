// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `ToolOutcome::CancelledByUser`, `prompts/tools/tool_result_cancelled.tmpl.md`,
//! and `MAX_POST_CANCEL_STEPS = 1` with `tool_choice = none` (`L75.B.2`).
#![cfg(test)]

mod workspace_support;

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AgentConfig, AgentLoop, BackendCaps, CancellationToken, ContentPart, ExecutionControlHandle,
    ExecutionPath, FinishReason, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, Message, MessageId, MessageMeta, NextEventFuture, Policy, Role,
    SessionExecutionMode, TokenCount, TokenEvent, ToolCtx, ToolRegistry, ToolStreamEvent,
    WorkspaceContext, with_tool_ctx,
};

const CANCEL_TEST_TIMEOUT: Duration = Duration::from_secs(15);
const CANCEL_TEST_LINE_THRESHOLD: usize = 2;
const CANCEL_TEST_ASYNC_UPGRADE_THRESHOLD_MS: u64 = 60_000;

#[derive(Debug)]
struct SingleTurnHandle {
    events: std::collections::VecDeque<TokenEvent>,
}

impl GenerationHandle for SingleTurnHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.events.pop_front();
        Box::pin(async move { next })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct CancelTestBackend {
    step_counter: AtomicUsize,
}

impl InferenceBackend for CancelTestBackend {
    fn caps(&self) -> &BackendCaps {
        static CAPS: std::sync::OnceLock<BackendCaps> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| BackendCaps {
            supports_reasoning: false,
            supports_tools: true,
            max_context_length: TokenCount::new(4096),
            execution_path: ExecutionPath::Mock,
        })
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let step = self.step_counter.fetch_add(1, Ordering::SeqCst);
        let text = if step == 0 {
            r#"<tool_call>{"id":"call_shell_cancel_1","name":"shell","arguments":{"command":"printf 'line_one\nline_two\n'; sleep 60"}}</tool_call>"#.to_owned()
        } else {
            // Even if the model attempts a retry tool_call alongside its acknowledgement text,
            // MAX_POST_CANCEL_STEPS = 1 with tool_choice = none must suppress tool re-invocation.
            r#"I see that you cancelled the shell command after receiving line_one and line_two. I will not retry the command.<tool_call>{"id":"call_shell_retry_forbidden","name":"shell","arguments":{"command":"echo should_not_run"}}</tool_call>"#.to_owned()
        };
        let mut events = std::collections::VecDeque::new();
        events.push_back(TokenEvent::Content(text));
        events.push_back(TokenEvent::Finish);
        let boxed: Box<dyn GenerationHandle> = Box::new(SingleTurnHandle { events });
        Box::pin(async move { Ok(boxed) })
    }
}

#[tokio::test]
async fn test_cancel_shell_after_two_lines_records_observation_and_acknowledgement_without_reinvocation()
 {
    let temp = tempfile::tempdir().expect("create tempdir");
    let mut cfg = AgentConfig::default();
    cfg.execution.default_mode = SessionExecutionMode::Yolo;
    cfg.agent.async_upgrade_threshold_ms = CANCEL_TEST_ASYNC_UPGRADE_THRESHOLD_MS;
    cfg.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();

    let policy = Policy::yolo();
    let exec_control = ExecutionControlHandle::new(64 * 1024 * 1024);
    let mut registry = ToolRegistry::with_builtins_and_config(policy, &cfg);
    registry.set_execution_control(exec_control.clone());

    let workspace = Arc::new(WorkspaceContext::new(temp.path()).expect("workspace context"));
    let cancel_token = CancellationToken::new();
    let (tool_ctx, mut stream_rx) = ToolCtx::with_channel(cancel_token.clone(), workspace);

    let cancel_token_for_watcher = cancel_token.clone();
    let watcher = flm_agent::ownership::spawn_managed(
        flm_agent::ownership::AsyncTaskKind::BackgroundJob,
        async move {
            let mut seen_lines = Vec::new();
            while let Some(ev) = stream_rx.recv().await {
                if let ToolStreamEvent::Stdout { line, .. } = ev {
                    seen_lines.push(line);
                    if seen_lines.len() >= CANCEL_TEST_LINE_THRESHOLD {
                        cancel_token_for_watcher.cancel();
                        break;
                    }
                }
            }
            seen_lines
        },
    );

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_mode(SessionExecutionMode::Yolo);
    let backend = CancelTestBackend {
        step_counter: AtomicUsize::new(0),
    };
    let initial_messages = vec![Message {
        id: MessageId::new("user_msg_1"),
        role: Role::User,
        content: vec![ContentPart::Text(
            "Run the streaming shell task.".to_owned(),
        )],
        meta: MessageMeta::default(),
    }];

    let outcome = tokio::time::timeout(
        CANCEL_TEST_TIMEOUT,
        with_tool_ctx(tool_ctx, async {
            let res = agent_loop.run(&backend, initial_messages).await;
            Ok(serde_json::to_value(res).expect("serialize AgentOutcome"))
        }),
    )
    .await
    .expect("AgentLoop should finish promptly on cancel")
    .expect("ToolFuture wrapper succeeds");

    let seen_lines = watcher.await.expect("watcher task completes");
    assert_eq!(
        seen_lines,
        vec!["line_one".to_owned(), "line_two".to_owned()],
        "must stream both stdout lines before cancellation fires"
    );

    let parsed_outcome: flm_agent::AgentOutcome =
        serde_json::from_value(outcome).expect("deserialize AgentOutcome");
    assert_eq!(parsed_outcome.finish_reason, FinishReason::Stop);
    assert_eq!(
        parsed_outcome.stats.tool_calls, 1,
        "shell tool must be invoked exactly once and never re-invoked after user cancel"
    );

    let tool_msg = parsed_outcome
        .messages
        .iter()
        .find(|m| m.role == Role::Tool)
        .expect("trajectory must contain Role::Tool observation");
    let tool_output = tool_msg
        .content
        .iter()
        .find_map(|part| match part {
            ContentPart::ToolResult { output, .. } => Some(output.as_str()),
            _ => None,
        })
        .expect("Role::Tool message must contain ContentPart::ToolResult");

    assert!(
        tool_output.contains("[Tool Execution Cancelled]"),
        "Role::Tool observation must render tool_result_cancelled.tmpl.md, got: {tool_output}"
    );
    assert!(
        tool_output.contains("line_one") && tool_output.contains("line_two"),
        "Role::Tool observation must contain both partial stdout lines, got: {tool_output}"
    );

    let final_msg = parsed_outcome
        .messages
        .last()
        .expect("trajectory must have final message");
    assert_eq!(
        final_msg.role,
        Role::Assistant,
        "final message after user tool cancel must be an Assistant acknowledgement"
    );
    let has_tool_call_in_final = final_msg
        .content
        .iter()
        .any(|p| matches!(p, ContentPart::ToolCall { .. }));
    assert!(
        !has_tool_call_in_final,
        "post-cancel acknowledgement step must enforce tool_choice = none (zero tool calls)"
    );
}

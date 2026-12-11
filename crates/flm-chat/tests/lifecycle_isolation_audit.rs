// verification-level: V5
//! End-to-end integration tests for the `flm-chat` & `flm-agent` lifecycle and multi-conversation
//! isolation audit (`F1.1`–`F1.8`, `F2.1`–`F2.6`, `F3.1`–`F3.4`).

#![forbid(unsafe_code)]

use std::{future::Future, pin::Pin, sync::Arc, time::Duration};

use flm_agent::{
    BackendCaps, ExecutionControlHandle, ExecutionPath, ExecutionState, GenerateRequest,
    GenerationHandle, InferenceBackend, Permission, Role, TokenCount, TokenEvent, Tool, ToolError,
    ToolName, ToolSpec,
};
use flm_chat::{
    ChatApp, ChatEvent, PresetId, UserInput,
    app_mount::ChatConfig,
    catalogue::{DEFAULT_MODEL_NAME, ModelStatus},
    types::TurnExecutionStatus,
};
use serde_json::{Value, json};
use tokio::sync::Mutex;

// ============================================================================
// Mock Backend & Tool Helpers
// ============================================================================

#[derive(Debug)]
struct SlowToolThenFinalStepBackend {
    step: Mutex<usize>,
    caps: BackendCaps,
}

impl SlowToolThenFinalStepBackend {
    fn new() -> Self {
        Self {
            step: Mutex::new(0),
            caps: BackendCaps {
                max_context_length: TokenCount::new(8192),
                supports_tools: true,
                supports_reasoning: false,
                execution_path: ExecutionPath::CpuReference,
            },
        }
    }
}

#[derive(Debug)]
struct StaticChunkStream {
    events: Vec<TokenEvent>,
    idx: usize,
}

impl GenerationHandle for StaticChunkStream {
    fn next_event<'a>(
        &'a mut self,
    ) -> Pin<Box<dyn Future<Output = Option<TokenEvent>> + Send + 'a>> {
        Box::pin(async move {
            let ev = self.events.get(self.idx).cloned();
            if ev.is_some() {
                self.idx += 1;
            }
            ev
        })
    }

    fn abort(&mut self) {
        self.idx = self.events.len();
    }
}

impl InferenceBackend for SlowToolThenFinalStepBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate<'a>(
        &'a self,
        _req: GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn GenerationHandle>, String>> + Send + 'a>> {
        Box::pin(async move {
            let mut step = self.step.lock().await;
            let current = *step;
            *step += 1;
            drop(step);
            let content = if current == 0 {
                "Step0Prefix <tool_call>{\"name\": \"slow_mock_tool\", \"arguments\": {}}</tool_call>"
            } else {
                "Step1FinalAnswer"
            };
            let handle: Box<dyn GenerationHandle> = Box::new(StaticChunkStream {
                events: vec![TokenEvent::Content(content.to_owned()), TokenEvent::Finish],
                idx: 0,
            });
            Ok(handle)
        })
    }
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct SlowMockToolArgs {}

#[derive(Debug)]
struct SlowMockTool {
    spec: ToolSpec,
    delay: Duration,
}

impl SlowMockTool {
    fn new(delay: Duration) -> Self {
        Self {
            spec: ToolSpec::from_schema::<SlowMockToolArgs>(
                ToolName::new("slow_mock_tool"),
                "Sleeps for a configurable delay to test mid-tool cancellation",
            )
            .with_idempotent(true),
            delay,
        }
    }
}

impl Tool for SlowMockTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute<'a>(
        &'a self,
        _args: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<Value, ToolError>> + Send + 'a>> {
        let delay = self.delay;
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            Ok(Value::String("slow_mock_tool completed".to_owned()))
        })
    }
}

async fn open_test_app(dir: &std::path::Path) -> Result<ChatApp, flm_chat::ChatError> {
    let canon = dir.canonicalize().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "canonicalize fallback in open_test_app");
        dir.to_path_buf()
    });
    let backend: Arc<dyn InferenceBackend> = Arc::new(SlowToolThenFinalStepBackend::new());
    let mut cfg = ChatConfig::new(&canon);
    cfg.workdir = canon;
    let app = ChatApp::open(cfg, backend).await?;
    app.catalogue()
        .write()
        .await
        .set_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None);
    Ok(app)
}

// ============================================================================
// Scenario 1: Concurrent Multi-Conversation Tool & Inbox Isolation
// ============================================================================

#[tokio::test]
async fn scenario_1_concurrent_multi_conversation_tool_and_inbox_isolation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let canon_dir = dir.path().canonicalize().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "canonicalize fallback in scenario_1");
        dir.path().to_path_buf()
    });
    let app = open_test_app(&canon_dir).await.expect("open ChatApp");

    let conv_a = app
        .create(PresetId::assistant())
        .await
        .expect("create conv_a");
    let conv_b = app
        .create(PresetId::assistant())
        .await
        .expect("create conv_b");

    let tools_a = app.tools_for_conversation(&conv_a);
    let tools_b = app.tools_for_conversation(&conv_b);

    // 1. Async tool completion inbox messages must route to their owning conversation_id
    assert_eq!(tools_a.execution_context().run_id, conv_a.as_str());
    assert_eq!(tools_b.execution_context().run_id, conv_b.as_str());

    let schedule_a = tools_a
        .get(&ToolName::new("schedule"))
        .expect("schedule tool in conv_a");
    let schedule_b = tools_b
        .get(&ToolName::new("schedule"))
        .expect("schedule tool in conv_b");

    let ws_ctx =
        Arc::new(flm_agent::WorkspaceContext::new(dir.path()).expect("WorkspaceContext::new"));
    let (tx_a, _rx_a) = tokio::sync::mpsc::channel(4);
    let ctx_a = flm_agent::ToolCtx::new(
        tx_a,
        flm_agent::CancellationToken::new(),
        Arc::clone(&ws_ctx),
    )
    .with_tool_call_id("schedule-call-a");
    let res_a = flm_agent::with_tool_ctx(
        ctx_a,
        schedule_a.execute(&json!({ "prompt": "wakeup-a", "delay_seconds": 0 })),
    )
    .await;
    assert!(res_a.is_ok(), "schedule_a failed: {res_a:?}");

    let (tx_b, _rx_b) = tokio::sync::mpsc::channel(4);
    let ctx_b = flm_agent::ToolCtx::new(
        tx_b,
        flm_agent::CancellationToken::new(),
        Arc::clone(&ws_ctx),
    )
    .with_tool_call_id("schedule-call-b");
    let res_b = flm_agent::with_tool_ctx(
        ctx_b,
        schedule_b.execute(&json!({ "prompt": "wakeup-b", "delay_seconds": 0 })),
    )
    .await;
    assert!(res_b.is_ok(), "schedule_b failed: {res_b:?}");

    let _fired = tools_a.execution_context().timer_wheel.tick(u64::MAX >> 1);

    let drained_a = tools_a.execution_context().inbox.drain_messages_bounded(
        conv_a.as_str(),
        "turn-a",
        u64::MAX,
    );
    let drained_b = tools_b.execution_context().inbox.drain_messages_bounded(
        conv_b.as_str(),
        "turn-b",
        u64::MAX,
    );
    assert!(
        !drained_a.items.is_empty(),
        "conv_a should receive its own schedule timer inbox wakeup"
    );
    assert!(
        !drained_b.items.is_empty(),
        "conv_b should receive its own schedule timer inbox wakeup"
    );

    // 2. TodoWrite / TodoRead isolation when session_id is omitted
    let todowrite_a = tools_a
        .get(&ToolName::new("todowrite"))
        .expect("todowrite in conv_a");
    let todoread_b = tools_b
        .get(&ToolName::new("todoread"))
        .expect("todoread in conv_b");

    let (tx_todo_a, _rx_todo_a) = tokio::sync::mpsc::channel(1);
    let ctx_todo_a = flm_agent::ToolCtx::new(
        tx_todo_a,
        flm_agent::CancellationToken::new(),
        Arc::clone(&ws_ctx),
    )
    .with_run_id(conv_a.as_str().to_owned());
    let write_out = flm_agent::with_tool_ctx(
        ctx_todo_a,
        todowrite_a.execute(&json!({
            "todos": [{
                "id": "1",
                "content": "Secret task for conv_a only",
                "status": "in_progress",
                "priority": "high"
            }]
        })),
    )
    .await
    .expect("todowrite_a");
    assert!(
        write_out
            .to_string()
            .contains("Secret task for conv_a only")
    );

    let (tx_todo_b, _rx_todo_b) = tokio::sync::mpsc::channel(1);
    let ctx_todo_b = flm_agent::ToolCtx::new(
        tx_todo_b,
        flm_agent::CancellationToken::new(),
        Arc::clone(&ws_ctx),
    )
    .with_run_id(conv_b.as_str().to_owned());
    let read_b_out = flm_agent::with_tool_ctx(ctx_todo_b, todoread_b.execute(&json!({})))
        .await
        .expect("todoread_b");
    assert!(
        !read_b_out
            .to_string()
            .contains("Secret task for conv_a only"),
        "conv_b todoread leaked conv_a's todos: {read_b_out}"
    );

    // 3. PlanEnter / PlanExit isolation when session_id is omitted
    let plan_enter_a = tools_a
        .get(&ToolName::new("plan_enter"))
        .expect("plan_enter in conv_a");
    let plan_exit_b = tools_b
        .get(&ToolName::new("plan_exit"))
        .expect("plan_exit in conv_b");

    let (tx_plan_a, _rx_plan_a) = tokio::sync::mpsc::channel(1);
    let ctx_plan_a = flm_agent::ToolCtx::new(
        tx_plan_a,
        flm_agent::CancellationToken::new(),
        Arc::clone(&ws_ctx),
    )
    .with_run_id(conv_a.as_str().to_owned());
    let _enter_res = flm_agent::with_tool_ctx(
        ctx_plan_a,
        plan_enter_a.execute(&json!({ "goal": "Plan for conv_a" })),
    )
    .await
    .expect("plan_enter_a");

    let (tx_plan_b, _rx_plan_b) = tokio::sync::mpsc::channel(1);
    let ctx_plan_b = flm_agent::ToolCtx::new(
        tx_plan_b,
        flm_agent::CancellationToken::new(),
        Arc::clone(&ws_ctx),
    )
    .with_run_id(conv_b.as_str().to_owned());
    let exit_b_res = flm_agent::with_tool_ctx(
        ctx_plan_b,
        plan_exit_b.execute(&json!({ "summary": "Attempt exit from conv_b" })),
    )
    .await;
    assert!(
        exit_b_res.is_err(),
        "conv_b should not be in plan mode just because conv_a entered plan mode"
    );

    // 4. ShellTool working directory (`cd`) isolation across conversations
    let subdir_a = canon_dir.join("subdir_a");
    let subdir_b = canon_dir.join("subdir_b");
    std::fs::create_dir_all(&subdir_a).expect("mkdir subdir_a");
    std::fs::create_dir_all(&subdir_b).expect("mkdir subdir_b");

    let bash_a = tools_a
        .get(&ToolName::new(flm_agent::TOOL_NAME_SHELL))
        .expect("shell in conv_a");
    let bash_b = tools_b
        .get(&ToolName::new(flm_agent::TOOL_NAME_SHELL))
        .expect("shell in conv_b");

    let _cd_a = bash_a
        .execute(&json!({ "command": format!("cd {}", subdir_a.display()) }))
        .await
        .expect("bash_a cd");
    let _cd_b = bash_b
        .execute(&json!({ "command": format!("cd {}", subdir_b.display()) }))
        .await
        .expect("bash_b cd");

    let pwd_a = bash_a
        .execute(&json!({ "command": "pwd" }))
        .await
        .expect("bash_a pwd");
    let pwd_b = bash_b
        .execute(&json!({ "command": "pwd" }))
        .await
        .expect("bash_b pwd");
    let first_pwd_str = pwd_a.to_string();
    let second_pwd_str = pwd_b.to_string();
    assert!(
        first_pwd_str.contains("subdir_a") && !first_pwd_str.contains("subdir_b"),
        "bash_a pwd was clobbered: {first_pwd_str}"
    );
    assert!(
        second_pwd_str.contains("subdir_b") && !second_pwd_str.contains("subdir_a"),
        "bash_b pwd was clobbered: {second_pwd_str}"
    );

    // 5. SubagentSupervisor @role resolution scoped to caller conversation
    let supervisor = &tools_a.execution_context().subagent_supervisor;
    let (_tok, _identity) =
        supervisor.spawn_subagent_run("sub_a001", conv_a.as_str(), "researcher", "small");
    let resolved_from_a = supervisor.resolve_subagent_handle("@researcher", Some(conv_a.as_str()));
    let resolved_from_b = supervisor.resolve_subagent_handle("@researcher", Some(conv_b.as_str()));
    assert_eq!(resolved_from_a.as_deref(), Some("sub_a001"));
    assert_eq!(
        resolved_from_b, None,
        "@researcher spawned by conv_a must not resolve inside conv_b"
    );

    app.shutdown().await.expect("shutdown");
}

// ============================================================================
// Scenario 2: Mid-Tool Cancellation & Trajectory Persistence
// ============================================================================

#[tokio::test]
async fn scenario_2_mid_tool_cancellation_and_multi_step_raw_persistence() {
    // Part A: Mid-tool cancellation persists ToolCall and CancelledByUser ToolResult
    let dir = tempfile::tempdir().expect("tempdir");
    let app = open_test_app(dir.path()).await.expect("open ChatApp");
    app.register_tool(Arc::new(SlowMockTool::new(Duration::from_secs(10))))
        .expect("register_tool");

    let conv = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");
    let mut stream = app
        .send(conv.clone(), UserInput::text("Run slow tool and cancel"))
        .await
        .expect("send");

    let mut turn_id_opt = None;
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), stream.next()).await {
        match ev {
            ChatEvent::TurnStarted { turn, .. } => {
                turn_id_opt = Some(turn);
            }
            ChatEvent::ToolCall { name, .. } if name.as_str() == "slow_mock_tool" => {
                break;
            }
            _ => {}
        }
    }
    let turn_id = turn_id_opt.expect("TurnStarted received");
    tokio::time::sleep(Duration::from_millis(80)).await;

    app.stop(turn_id).await.expect("stop turn");

    // Drain remaining events up to Done/Error
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), stream.next()).await {
        if matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
            break;
        }
    }

    let tree = app.get_conversation(&conv).await.expect("get_conversation");
    let cursor_id = tree.cursor.as_ref().expect("cursor exists");
    let node = tree.nodes.get(cursor_id).expect("cursor node");
    assert_eq!(
        node.execution_status,
        Some(TurnExecutionStatus::StoppedByUser),
        "Stopped turn cursor node should have StoppedByUser status"
    );

    let active_msgs = tree.active_messages();
    let has_tool_call = active_msgs.iter().any(|m| {
        m.role == Role::Assistant
            && m.content
                .iter()
                .any(|p| matches!(p, flm_agent::ContentPart::ToolCall { .. }))
    });
    let has_cancelled_tool_result = active_msgs.iter().any(|m| {
        m.content.iter().any(|p| {
            matches!(
                p,
                flm_agent::ContentPart::ToolResult { output, .. }
                    if output.contains("Cancelled") || output.contains("cancelled")
            )
        })
    });
    assert!(
        has_tool_call,
        "Persisted trajectory after mid-tool stop must contain the Assistant ToolCall: {active_msgs:?}"
    );
    assert!(
        has_cancelled_tool_result,
        "Persisted trajectory after mid-tool stop must contain the cancelled ToolResult: {active_msgs:?}"
    );
    app.shutdown().await.expect("shutdown app");

    // Part B: Multi-step turn preserves cumulative all_steps_raw_text in assistant_raw
    let dir2 = tempfile::tempdir().expect("tempdir2");
    let app2 = open_test_app(dir2.path()).await.expect("open ChatApp2");
    app2.register_tool(Arc::new(SlowMockTool::new(Duration::from_millis(10))))
        .expect("register_tool");
    let conv2 = app2
        .create(PresetId::assistant())
        .await
        .expect("create conv2");
    let mut stream2 = app2
        .send(conv2.clone(), UserInput::text("Run fast tool and complete"))
        .await
        .expect("send2");
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), stream2.next()).await {
        if matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
            break;
        }
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    let tree2 = app2
        .get_conversation(&conv2)
        .await
        .expect("get_conversation2");
    let raw_concat: String = tree2
        .nodes
        .values()
        .filter_map(|n| {
            n.message
                .meta
                .assistant_raw
                .as_ref()
                .map(|r| r.text.as_str())
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        raw_concat.contains("Step0Prefix") && raw_concat.contains("Step1FinalAnswer"),
        "Multi-step turn should preserve both step 0 tool call raw text and step 1 final answer raw text, got: {raw_concat:?}, nodes: {:?}",
        tree2
            .nodes
            .values()
            .map(|n| (
                &n.message.role,
                &n.execution_status,
                &n.message.content,
                &n.message.meta.assistant_raw
            ))
            .collect::<Vec<_>>()
    );
    app2.shutdown().await.expect("shutdown app2");
}

// ============================================================================
// Scenario 3: Subagent & Subprocess Pause/Resume & Steer
// ============================================================================

#[tokio::test]
async fn scenario_3_subagent_and_subprocess_pause_resume_and_steer() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Subprocess pause/resume via ExecutionControlHandle + ShellTool
    let ctrl = ExecutionControlHandle::new(512 * 1024 * 1024);
    let shell = flm_agent::ShellTool::default()
        .with_workspace_root(dir.path())
        .with_execution_control(ctrl.clone());

    let ctrl_pause = ctrl.clone();
    let pause_task = tokio::spawn(async move {
        // Wait until child pid is registered
        for _ in 0..50 {
            if ctrl_pause.active_child_pid() > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            ctrl_pause.active_child_pid() > 0,
            "ShellTool must register active_child_pid with ExecutionControlHandle"
        );
        ctrl_pause.pause();
        tokio::time::sleep(Duration::from_millis(120)).await;
        ctrl_pause.resume();
    });

    let out = shell
        .execute(&json!({
            "command": "sleep 0.1 && echo SUBPROCESS_RESUMED_OK",
            "timeout_ms": 2000
        }))
        .await
        .expect("shell execute across pause/resume");
    pause_task.await.expect("pause_task");
    let out_str = out.to_string();
    assert!(
        out_str.contains("SUBPROCESS_RESUMED_OK"),
        "Paused and resumed subprocess must finish cleanly: {out_str}"
    );
    assert!(
        ctrl.paused_duration() >= Duration::from_millis(100),
        "ExecutionControlHandle must track accumulated paused_duration: {:?}",
        ctrl.paused_duration()
    );

    // 2. SubagentSupervisor pause_run / resume_run / steer_run propagation
    let supervisor = flm_agent::SubagentSupervisor::new();
    let (sub_id, _tok, _identity, _ring) =
        supervisor.spawn_subagent_compact("conv-parent", "auditor", "small", 1000);
    let run_id = sub_id.as_str().to_owned();

    let run_ctrl = supervisor
        .execution_control_for_run(&run_id)
        .expect("execution_control_for_run");
    assert_eq!(run_ctrl.state(), ExecutionState::Running);

    assert!(supervisor.pause_run(&run_id), "pause_run must succeed");
    assert_eq!(
        run_ctrl.state(),
        ExecutionState::Paused,
        "SubagentSupervisor::pause_run must pause the run's ExecutionControlHandle"
    );

    assert!(
        supervisor.steer_run(&run_id, "Focus on race conditions"),
        "steer_run must succeed"
    );
    let notes = supervisor.take_pending_notes(&run_id);
    assert_eq!(notes.len(), 1);
    assert_eq!(
        notes.first().map(|n| n.note.as_str()),
        Some("Focus on race conditions")
    );
    assert_eq!(supervisor.take_pending_notes(&run_id).len(), 0);

    assert!(supervisor.resume_run(&run_id), "resume_run must succeed");
    assert_eq!(
        run_ctrl.state(),
        ExecutionState::Running,
        "SubagentSupervisor::resume_run must resume the run's ExecutionControlHandle"
    );
}

// ============================================================================
// Scenario 4: Shutdown & Crash-Resume Reconciliation
// ============================================================================

#[tokio::test]
async fn scenario_4_shutdown_and_crash_resume_reconciliation() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Create a conversation with an orphaned `Streaming` node (simulating SIGKILL before turn finish)
    let conv_orphan = {
        let app = open_test_app(dir.path()).await.expect("open ChatApp");
        let conv = app
            .create(PresetId::assistant())
            .await
            .expect("create conv");
        let mut tree = app.get_conversation(&conv).await.expect("get tree");
        let msg_id = tree
            .append_user_message("Hello before crash".to_owned(), Vec::new())
            .expect("append user");
        assert_ne!(msg_id.as_str(), "");
        let asst_id = tree
            .append_assistant_placeholder(None)
            .expect("append assistant");
        if let Some(node) = tree.nodes.get_mut(&asst_id) {
            node.execution_status = Some(TurnExecutionStatus::Streaming);
        }
        app.save_conversation(&conv, tree)
            .await
            .expect("save streaming tree");
        app.shutdown().await.expect("shutdown app 1");
        conv
    };

    // 2. Reopen ChatApp at the same path: finish_open must reconcile orphaned `Streaming` -> `Interrupted`
    {
        let app2 = open_test_app(dir.path()).await.expect("open ChatApp2");
        let tree2 = app2
            .get_conversation(&conv_orphan)
            .await
            .expect("get reconciled tree");
        let has_streaming = tree2
            .nodes
            .values()
            .any(|n| n.execution_status == Some(TurnExecutionStatus::Streaming));
        let has_interrupted = tree2
            .nodes
            .values()
            .any(|n| n.execution_status == Some(TurnExecutionStatus::Interrupted));
        assert!(
            !has_streaming && has_interrupted,
            "Reopened store must reconcile orphaned Streaming nodes to Interrupted, got nodes: {:?}",
            tree2
                .nodes
                .values()
                .map(|n| (&n.message.role, &n.execution_status))
                .collect::<Vec<_>>()
        );
        app2.shutdown().await.expect("shutdown app 2");
    }
}

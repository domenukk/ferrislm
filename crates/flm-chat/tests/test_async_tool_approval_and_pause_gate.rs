// verification-level: V5
//! Integration tests verifying async tool approval suspension, pause-bypass prevention,
//! and input-aware policy evaluation (`evaluate_tool_with_input` + `decide_with_taint`)
//! in `flm-chat` (`turn_tool_dispatch.rs`, `turn_tool_dispatch_tail.rs`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AsyncFunctionTool, CancellationToken, ParsedToolCall, Permission, ToolCallId, ToolName,
    ToolSpec, TurnTaint, agent_loop::LoopDetector,
};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ChatEvent, ConversationId, ConversationTree,
    HeadlessNoopBackend, PresetId, TurnControl, TurnId,
    turn_exec::{TurnContext, TurnGenState, TurnRuntimeState},
    turn_tool_dispatch::{execute_step_tool_waves, handle_interactive_approval},
};
use flm_config::PermissionRuleDecision;
use tokio::sync::mpsc;

fn make_turn_state(conv_id: &ConversationId) -> TurnRuntimeState {
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    if let Err(err) = tree.append_user_message("run tool".to_owned(), Vec::new()) {
        panic!("append_user_message failed: {err}");
    }
    if let Err(err) = tree.append_assistant_placeholder(None) {
        panic!("append_assistant_placeholder failed: {err}");
    }
    TurnRuntimeState {
        tree,
        metrics: TurnGenState {
            turn_start_time: std::time::Instant::now(),
            first_token_time: None,
            prompt_tokens: 0,
            generated_tokens: 0,
            tool_invocations: 0,
            cancelled: false,
            accumulated_full_text: String::new(),
            all_steps_raw_text: String::new(),
            recorded_events: Vec::new(),
            step_limit_reached: false,
            malformed_streak: 0,
            interrupted_tool_call_repetition: None,
            served_by_direct_reply: false,
            direct_reply_timings: None,
            prefix_restore_reported: false,
            terminal_tool_executed: false,
            steered_mid_turn: false,
            termination_point: None,
            nerd_stats: None,
        },
        commit_buffer: None,
        resume_prefix_remaining: String::new(),
        step_tool_ids: None,
    }
}

fn register_counting_tool(app: &ChatApp, name: &str, perm: Permission, counter: &Arc<AtomicUsize>) {
    let schema: serde_json::Value = match serde_json::from_str(
        r#"{"type":"object","properties":{"command":{"type":"string"},"path":{"type":"string"}}}"#,
    ) {
        Ok(v) => v,
        Err(err) => panic!("valid tool schema required: {err}"),
    };
    let spec = ToolSpec::new(ToolName::new(name), "Test counting tool", schema);
    let counter_clone = Arc::clone(counter);
    let tool = AsyncFunctionTool::new(spec, perm, move |_args| {
        let c = Arc::clone(&counter_clone);
        Box::pin(async move {
            c.fetch_add(1, Ordering::SeqCst);
            Ok(serde_json::json!({ "executed": true }))
        })
    });
    if let Err(err) = app.register_or_replace_tool(Arc::new(tool)) {
        panic!("register_or_replace_tool failed: {err}");
    }
}

#[tokio::test]
async fn test_ask_user_suspends_until_resolved_and_pause_never_bypasses_approval() {
    let temp = match tempfile::tempdir() {
        Ok(d) => d,
        Err(err) => panic!("tempdir failed: {err}"),
    };
    let mut cfg = ChatConfig::new(temp.path());
    cfg.workdir = temp.path().join("workspace");
    if let Err(err) = std::fs::create_dir_all(&cfg.workdir) {
        panic!("create workdir failed: {err}");
    }

    let app = match ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::default())).await {
        Ok(a) => a,
        Err(err) => panic!("open ChatApp failed: {err}"),
    };

    let exec_count = Arc::new(AtomicUsize::new(0));
    register_counting_tool(&app, "write_file", Permission::WriteLocal, &exec_count);

    // Subscribe to app.event_tx so the session is treated as interactive (not headless).
    let _event_rx = app.inner().event_tx.subscribe();

    let conv_id = ConversationId::new("conv_async_gate");
    let turn_id = TurnId::new("turn_async_gate");

    // Pre-pause the turn BEFORE tool approval is requested: this must NOT bypass approval!
    app.inner()
        .pre_paused_turns
        .lock()
        .await
        .insert(turn_id.clone());

    let (stream_tx, mut stream_rx) = mpsc::channel::<ChatEvent>(64);
    let (ctrl_tx, mut ctrl_rx) = mpsc::channel::<TurnControl>(16);
    let cancel_token = CancellationToken::new();

    let app_clone = app.clone();
    let conv_clone = conv_id.clone();
    let turn_clone = turn_id.clone();

    let approval_task = tokio::spawn(async move {
        let mut state = make_turn_state(&conv_clone);
        let mut turn_taint = TurnTaint::new();
        let ctx = TurnContext {
            app: app_clone.inner(),
            conv_id: &conv_clone,
            turn_id: &turn_clone,
            run_id: None,
            stream_tx: &stream_tx,
        };
        let tool_call = ParsedToolCall {
            id: ToolCallId::new("call_write_1"),
            name: "write_file".to_owned(),
            arguments: serde_json::json!({ "path": "src/main.rs" }),
            arguments_raw: r#"{"path":"src/main.rs"}"#.to_owned(),
            index: 0,
            was_repaired: false,
        };
        handle_interactive_approval(
            &ctx,
            &mut state,
            &tool_call,
            Permission::WriteLocal,
            &mut turn_taint,
            &cancel_token,
            Some(&mut ctrl_rx),
        )
        .await;
        state
    });

    // 1. Wait for ApprovalRequest event on stream_rx.
    let mut approval_id_opt = None;
    while let Some(ev) = stream_rx.recv().await {
        if let ChatEvent::ApprovalRequest { id, tool, .. } = ev {
            assert_eq!(tool.as_str(), "write_file");
            approval_id_opt = Some(id);
            break;
        }
    }
    let Some(approval_id) = approval_id_opt else {
        panic!("Expected ChatEvent::ApprovalRequest to be emitted even when pre-paused");
    };

    // 2. Send TurnControl::Pause while approval is pending — this must NOT auto-approve!
    if let Err(err) = ctrl_tx.send(TurnControl::Pause).await {
        panic!("send TurnControl::Pause failed: {err}");
    }
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(
        exec_count.load(Ordering::SeqCst),
        0,
        "Tool must NOT execute while waiting for interactive approval or upon TurnControl::Pause"
    );
    assert!(
        !approval_task.is_finished(),
        "Turn task must remain suspended until explicit user approval is resolved"
    );

    // 3. Clear pre-pause and resolve approval with AllowOnce; tool should now execute.
    app.inner().pre_paused_turns.lock().await.clear();
    if let Err(err) = app
        .respond_to_approval(approval_id, ApprovalDecision::AllowOnce)
        .await
    {
        panic!("respond_to_approval failed: {err}");
    }

    // If the step gate caught the earlier Pause, send Step so execution proceeds.
    if let Err(err) = ctrl_tx.send(TurnControl::Step { mutated_args: None }).await {
        tracing::debug!("step control send after approval: {err}");
    }

    let final_state = match tokio::time::timeout(Duration::from_secs(2), approval_task).await {
        Ok(Ok(state)) => state,
        Ok(Err(join_err)) => panic!("approval_task panicked: {join_err}"),
        Err(elapsed) => panic!("approval_task timed out after AllowOnce: {elapsed}"),
    };

    assert_eq!(
        exec_count.load(Ordering::SeqCst),
        1,
        "Tool must execute exactly once after AllowOnce"
    );
    let has_ok_result = final_state.metrics.recorded_events.iter().any(|rec| {
        matches!(
            &rec.event,
            ChatEvent::ToolResult { id, ok: true, .. } if id.as_str() == "call_write_1"
        )
    });
    assert!(
        has_ok_result,
        "Recorded events must include a successful ToolResult after approval"
    );
}

#[tokio::test]
async fn test_denying_pending_approval_skips_execution_and_records_denial() {
    let temp = match tempfile::tempdir() {
        Ok(d) => d,
        Err(err) => panic!("tempdir failed: {err}"),
    };
    let mut cfg = ChatConfig::new(temp.path());
    cfg.workdir = temp.path().join("workspace");
    if let Err(err) = std::fs::create_dir_all(&cfg.workdir) {
        panic!("create workdir failed: {err}");
    }

    let app = match ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::default())).await {
        Ok(a) => a,
        Err(err) => panic!("open ChatApp failed: {err}"),
    };

    let exec_count = Arc::new(AtomicUsize::new(0));
    register_counting_tool(&app, "shell", Permission::Dangerous, &exec_count);
    let _event_rx = app.inner().event_tx.subscribe();

    let conv_id = ConversationId::new("conv_deny_gate");
    let turn_id = TurnId::new("turn_deny_gate");
    let (stream_tx, mut stream_rx) = mpsc::channel::<ChatEvent>(64);
    let (_ctrl_tx, mut ctrl_rx) = mpsc::channel::<TurnControl>(16);
    let cancel_token = CancellationToken::new();

    let app_clone = app.clone();
    let conv_clone = conv_id.clone();
    let turn_clone = turn_id.clone();

    let deny_task = tokio::spawn(async move {
        let mut state = make_turn_state(&conv_clone);
        let mut turn_taint = TurnTaint::new();
        let mut loop_detector = LoopDetector::new();
        let ctx = TurnContext {
            app: app_clone.inner(),
            conv_id: &conv_clone,
            turn_id: &turn_clone,
            run_id: None,
            stream_tx: &stream_tx,
        };
        let calls = vec![ParsedToolCall {
            id: ToolCallId::new("call_shell_deny"),
            name: "shell".to_owned(),
            arguments: serde_json::json!({ "command": "git push origin main" }),
            arguments_raw: r#"{"command":"git push origin main"}"#.to_owned(),
            index: 0,
            was_repaired: false,
        }];
        execute_step_tool_waves(
            &ctx,
            &mut state,
            calls,
            &mut loop_detector,
            &mut turn_taint,
            &cancel_token,
            Some(&mut ctrl_rx),
        )
        .await;
        state
    });

    let mut approval_id_opt = None;
    while let Some(ev) = stream_rx.recv().await {
        if let ChatEvent::ApprovalRequest { id, .. } = ev {
            approval_id_opt = Some(id);
            break;
        }
    }
    let Some(approval_id) = approval_id_opt else {
        panic!("Expected ApprovalRequest before denial");
    };

    if let Err(err) = app
        .respond_to_approval(approval_id, ApprovalDecision::Deny)
        .await
    {
        panic!("respond_to_approval(Deny) failed: {err}");
    }

    let final_state = match tokio::time::timeout(Duration::from_secs(2), deny_task).await {
        Ok(Ok(state)) => state,
        Ok(Err(join_err)) => panic!("deny_task panicked: {join_err}"),
        Err(elapsed) => panic!("deny_task timed out: {elapsed}"),
    };

    assert_eq!(
        exec_count.load(Ordering::SeqCst),
        0,
        "Denied tool must never execute"
    );
    let has_tool_denied = final_state.metrics.recorded_events.iter().any(|rec| {
        matches!(
            &rec.event,
            ChatEvent::ToolResult { id, ok: false, .. } if id.as_str() == "call_shell_deny"
        )
    });
    assert!(
        has_tool_denied,
        "Denying interactive approval must emit a failed ChatEvent::ToolResult"
    );
}

#[tokio::test]
async fn test_execute_step_tool_waves_honors_input_aware_glob_policy_rules() {
    let temp = match tempfile::tempdir() {
        Ok(d) => d,
        Err(err) => panic!("tempdir failed: {err}"),
    };
    let mut cfg = ChatConfig::new(temp.path());
    cfg.workdir = temp.path().join("workspace");
    if let Err(err) = std::fs::create_dir_all(&cfg.workdir) {
        panic!("create workdir failed: {err}");
    }

    let app = match ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::default())).await {
        Ok(a) => a,
        Err(err) => panic!("open ChatApp failed: {err}"),
    };

    let exec_count = Arc::new(AtomicUsize::new(0));
    register_counting_tool(&app, "shell", Permission::Dangerous, &exec_count);
    let _event_rx = app.inner().event_tx.subscribe();

    // Configure `[permissions.shell]` glob rules on the active policy:
    // - "cargo check*" = "allow"
    // - "rm -rf *" = "deny"
    {
        let mut policy = app.inner().policy.write().await;
        policy.permissions_matrix.set_rule(
            "shell",
            "cargo check*".to_owned(),
            PermissionRuleDecision::Allow,
        );
        policy.permissions_matrix.set_rule(
            "shell",
            "rm -rf *".to_owned(),
            PermissionRuleDecision::Deny,
        );
    }

    let conv_id = ConversationId::new("conv_glob_rules");
    let turn_id = TurnId::new("turn_glob_rules");
    let (stream_tx, _stream_rx) = mpsc::channel::<ChatEvent>(64);
    let (_ctrl_tx, mut ctrl_rx) = mpsc::channel::<TurnControl>(16);
    let cancel_token = CancellationToken::new();

    let mut state = make_turn_state(&conv_id);
    let mut turn_taint = TurnTaint::new();
    let mut loop_detector = LoopDetector::new();
    let ctx = TurnContext {
        app: app.inner(),
        conv_id: &conv_id,
        turn_id: &turn_id,
        run_id: None,
        stream_tx: &stream_tx,
    };

    // 1. "rm -rf /tmp/test" must be denied immediately by the glob rule without prompting.
    let deny_calls = vec![ParsedToolCall {
        id: ToolCallId::new("call_rm"),
        name: "shell".to_owned(),
        arguments: serde_json::json!({ "command": "rm -rf /tmp/test" }),
        arguments_raw: r#"{"command":"rm -rf /tmp/test"}"#.to_owned(),
        index: 0,
        was_repaired: false,
    }];
    execute_step_tool_waves(
        &ctx,
        &mut state,
        deny_calls,
        &mut loop_detector,
        &mut turn_taint,
        &cancel_token,
        Some(&mut ctrl_rx),
    )
    .await;
    assert_eq!(
        exec_count.load(Ordering::SeqCst),
        0,
        "rm -rf command matched by deny glob rule must not execute"
    );

    // 2. "cargo check --lib" matched by allow glob rule must execute when untainted.
    let allow_calls = vec![ParsedToolCall {
        id: ToolCallId::new("call_cargo_check"),
        name: "shell".to_owned(),
        arguments: serde_json::json!({ "command": "cargo check --lib" }),
        arguments_raw: r#"{"command":"cargo check --lib"}"#.to_owned(),
        index: 0,
        was_repaired: false,
    }];
    execute_step_tool_waves(
        &ctx,
        &mut state,
        allow_calls,
        &mut loop_detector,
        &mut turn_taint,
        &cancel_token,
        Some(&mut ctrl_rx),
    )
    .await;
    assert_eq!(
        exec_count.load(Ordering::SeqCst),
        1,
        "cargo check command matched by allow glob rule must execute when untainted"
    );
}

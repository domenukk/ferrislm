// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.B.7`: Unified Async Event Bus (`SubagentReported`, `PeerAgentMessage`,
//! `UserQuestionResolved`, `IntentResultReceived`, `EventSubscriptionTriggered`, & `PythonTool`
//! Incremental `stdout` Streaming).
#![cfg(test)]

mod common;

use std::{collections::HashMap, sync::Arc, time::Duration};

use common::TestDeviceBridge as MockDeviceBridge;
use flm_agent::{
    AsyncExecutionContext, InboxPriorityTier, Tool, ToolIdempotencyClass,
    durable::{AsyncHandle, SubscriptionId},
    inbox::{AgentInboxMessage, AsyncToolLaunchSpec, ToolCallOutcome},
    policy::Policy,
    subagent::{ReportToParentArgs, SubagentOutcomeStatus},
    tools::{
        ask_question::{AskQuestionTool, UserQuestionAnswer},
        clock::ClockTool,
        device::{ExternalIntentKind, ExternalIntentSpec, HostDeviceBridge},
        python::{ByteCountWatermark, PythonLogStreamSink, PythonTool},
        schedule::{
            NonEmptyVec, WakePolicy, manage::ParkTimeoutBudget, wait_for::execute_wait_for,
        },
    },
    types::ToolName,
};

const WAIT_TIMEOUT_MS: u64 = 2_000;

async fn verify_sources_one_to_three(
    ctx: &AsyncExecutionContext,
    now_ms: u64,
) -> Result<(), String> {
    // =========================================================================
    // Source 1: SubagentSupervisor (`AgentInboxMessage::SubagentReported`)
    // =========================================================================
    let (_task_id, sub_id) =
        ctx.runtime
            .register_subagent_task(&ctx.run_id, "auditor", "reasoning", 8, now_ms);
    let (_sub_tok, _identity) = ctx.subagent_supervisor.spawn_subagent_run(
        sub_id.as_str(),
        &ctx.run_id,
        "auditor",
        "reasoning",
    );
    let _park_sub = execute_wait_for(
        &ctx.runtime,
        &ctx.timer_wheel,
        &flm_agent::tools::schedule::WaitForArgs {
            owner_run_id: &ctx.run_id,
            tool_name: &ToolName::new("manage_tasks"),
            handles: &NonEmptyVec::singleton(AsyncHandle::Subagent(sub_id)),
            wake: WakePolicy::Any,
            timeout: ParkTimeoutBudget(WAIT_TIMEOUT_MS),
            now_ms,
        },
    )
    .map_err(|e| format!("park on subagent: {e:?}"))?;

    let _report_evt = ctx
        .subagent_supervisor
        .record_report_to_parent(
            sub_id.as_str(),
            ReportToParentArgs {
                status: SubagentOutcomeStatus::Completed,
                summary: "Audit completed cleanly".to_owned(),
                key_findings: vec!["Zero unsafe blocks".to_owned()],
                modified_files: Vec::new(),
                artifacts: Vec::new(),
            },
        )
        .map_err(|e| format!("record_report_to_parent must succeed: {e}"))?;

    let woke_sub = tokio::time::timeout(
        Duration::from_millis(WAIT_TIMEOUT_MS),
        ctx.inbox
            .await_next_wakeup(&ctx.run_id, "turn_sub", now_ms + 10),
    )
    .await
    .map_err(|e| format!("SubagentReported must wake parked turn: {e}"))?;
    assert_eq!(woke_sub.len(), 1);
    assert!(matches!(
        woke_sub.first(),
        Some(AgentInboxMessage::SubagentReported { subagent_run_id, status: SubagentOutcomeStatus::Completed, .. })
        if subagent_run_id == sub_id.as_str()
    ));

    // =========================================================================
    // Source 2: AgentMailboxHub::send (`AgentInboxMessage::PeerAgentMessage`)
    // =========================================================================
    ctx.inbox.set_idle_awaiting(flm_agent::IdleAwaitingInbox {
        run_id: ctx.run_id.clone(),
        pending_task_ids: Vec::new(),
        armed_timer_ids: Vec::new(),
        pending_handles: NonEmptyVec::singleton(AsyncHandle::Subagent(sub_id)),
        wake_policy: WakePolicy::Any,
        next_check_in_at_ms: now_ms + WAIT_TIMEOUT_MS,
        radix_kv_snapshot_id: None,
        entered_idle_at_ms: now_ms,
    });
    let queued_peer = ctx.mailbox_hub.send(
        "peer_researcher",
        &ctx.run_id,
        "Preempt with updated kernel bounds",
        true,
    );
    assert!(queued_peer.id.starts_with("amsg_"));
    let batch_peer = ctx
        .inbox
        .drain_messages_bounded(&ctx.run_id, "turn_peer", now_ms + 20);
    assert_eq!(batch_peer.items.len(), 1);
    let first_peer = batch_peer.items.first().ok_or("missing peer item")?;
    assert_eq!(first_peer.priority, InboxPriorityTier::P0_PreemptSteering);
    assert!(matches!(
        &first_peer.message,
        AgentInboxMessage::PeerAgentMessage { sender_id, interrupt: true, content, .. }
        if sender_id == "peer_researcher" && content == "Preempt with updated kernel bounds"
    ));

    // =========================================================================
    // Source 3: AskQuestionTool non-blocking Park + `UserQuestionResolved` (`qst_0001`)
    // =========================================================================
    let ask_tool = AskQuestionTool::new(ctx.question_broker.clone());
    let ask_res = tokio::time::timeout(
        Duration::from_millis(200),
        ask_tool.execute(&serde_json::json!({
            "question": "Select KV cache quantization:",
            "options": ["Q8_0", "Q4_0"],
            "allow_multiple": false
        })),
    )
    .await
    .map_err(|e| format!("AskQuestionTool::execute timed out: {e}"))?
    .map_err(|e| format!("AskQuestionTool::execute failed: {e}"))?;
    assert_eq!(
        ask_res.get("status").and_then(serde_json::Value::as_str),
        Some("parked")
    );
    assert_eq!(
        ask_res
            .get("step_control")
            .and_then(serde_json::Value::as_str),
        Some("park")
    );
    let qid_str = ask_res
        .get("question_id")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "question_id string".to_owned())?
        .to_owned();
    assert!(
        qid_str.starts_with("qst_"),
        "expected qst_* CompactId, got {qid_str}"
    );

    ctx.question_broker
        .submit_answer(UserQuestionAnswer {
            question_id: qid_str.clone(),
            selected_options: vec!["Q8_0".to_owned()],
            write_in_text: None,
            skipped: false,
            per_question_answers: Vec::new(),
        })
        .map_err(|e| format!("submit_answer failed: {e:?}"))?;

    let woke_qst = tokio::time::timeout(
        Duration::from_millis(WAIT_TIMEOUT_MS),
        ctx.inbox
            .await_next_wakeup(&ctx.run_id, "turn_qst", now_ms + 30),
    )
    .await
    .map_err(|e| format!("UserQuestionResolved must wake parked turn: {e}"))?;
    assert_eq!(woke_qst.len(), 1);
    assert!(matches!(
        woke_qst.first(),
        Some(AgentInboxMessage::UserQuestionResolved { question_id, selected_options, skipped: false, .. })
        if question_id.as_str() == qid_str && selected_options == &vec!["Q8_0".to_owned()]
    ));
    Ok(())
}

async fn verify_sources_four_to_six(
    ctx: &AsyncExecutionContext,
    now_ms: u64,
) -> Result<(), String> {
    // =========================================================================
    // Source 4: HostDeviceBridge::launch_external_intent + `IntentResultReceived` (`int_0001`)
    // =========================================================================
    let device_bridge = MockDeviceBridge::new().with_inbox(ctx.inbox.clone(), &ctx.run_id);
    let intent_out = device_bridge
        .launch_external_intent(&ExternalIntentSpec {
            kind: ExternalIntentKind::NavigationMaps,
            target_uri: "maps://?q=Zurich".to_owned(),
            title: Some("Navigate to Zurich".to_owned()),
            body: None,
        })
        .map_err(|e| format!("launch_external_intent failed: {e}"))?;
    let intent_id = intent_out
        .intent_id
        .ok_or_else(|| "IntentId int_0001 must be assigned".to_owned())?;
    assert!(intent_id.as_str().starts_with("int_"));

    device_bridge.complete_external_intent(
        intent_id,
        "com.google.android.apps.maps",
        r#"{"route_eta_mins":14}"#,
        false,
    );

    let woke_intent = tokio::time::timeout(
        Duration::from_millis(WAIT_TIMEOUT_MS),
        ctx.inbox
            .await_next_wakeup(&ctx.run_id, "turn_intent", now_ms + 40),
    )
    .await
    .map_err(|e| format!("IntentResultReceived must wake parked turn: {e}"))?;
    assert_eq!(woke_intent.len(), 1);
    assert!(matches!(
        woke_intent.first(),
        Some(AgentInboxMessage::IntentResultReceived { intent_id: id, cancelled: false, result_payload, .. })
        if *id == intent_id && result_payload.contains("route_eta_mins")
    ));

    // =========================================================================
    // Source 5: EventSubscriptionTriggered (`evt_0001`)
    // =========================================================================
    let evt_id = SubscriptionId::from_seq(1);
    ctx.inbox.set_idle_awaiting(flm_agent::IdleAwaitingInbox {
        run_id: ctx.run_id.clone(),
        pending_task_ids: Vec::new(),
        armed_timer_ids: Vec::new(),
        pending_handles: NonEmptyVec::singleton(AsyncHandle::Subscription(evt_id)),
        wake_policy: WakePolicy::Any,
        next_check_in_at_ms: now_ms + WAIT_TIMEOUT_MS,
        radix_kv_snapshot_id: None,
        entered_idle_at_ms: now_ms,
    });
    let _evt_msg_id = ctx.inbox.deliver_event_subscription_trigger(
        &ctx.run_id,
        evt_id,
        "fs.watch",
        r#"{"changed":"src/inbox_sources.rs"}"#,
        now_ms + 50,
    );
    let woke_evt = tokio::time::timeout(
        Duration::from_millis(WAIT_TIMEOUT_MS),
        ctx.inbox
            .await_next_wakeup(&ctx.run_id, "turn_evt", now_ms + 55),
    )
    .await
    .map_err(|e| format!("EventSubscriptionTriggered must wake parked turn: {e}"))?;
    assert_eq!(woke_evt.len(), 1);
    assert!(matches!(
        woke_evt.first(),
        Some(AgentInboxMessage::EventSubscriptionTriggered { subscription_id, topic, .. })
        if *subscription_id == evt_id && topic == "fs.watch"
    ));

    // =========================================================================
    // Source 6: PythonTool (`monty`) incremental stdout streaming + `AsyncToolMilestone`
    // =========================================================================
    let py_launch = ctx
        .runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: ctx.run_id.clone(),
                tool_name: "python".to_owned(),
                args_json: "{}".to_owned(),
                idempotency: ToolIdempotencyClass::IdempotentRetryable,
                run_async: true,
                started_at_ms: now_ms + 60,
            },
            async move {
                tokio::time::sleep(Duration::from_secs(30)).await;
                Ok(serde_json::json!({}))
            },
        )
        .await;
    let ToolCallOutcome::PendingAsync {
        task_id: py_task_id,
        ..
    } = py_launch
    else {
        return Err("expected PendingAsync for python task".to_owned());
    };

    let clock_tool: Arc<dyn Tool> = Arc::new(ClockTool::new());
    let mut bridged_tools = HashMap::new();
    bridged_tools.insert(clock_tool.name().clone(), clock_tool);

    let py_tool = PythonTool::new().with_log_stream_sink(PythonLogStreamSink {
        runtime: ctx.runtime.clone(),
        owner_run_id: ctx.run_id.clone(),
        task_id: py_task_id,
        notify_on_log_bytes: Some(ByteCountWatermark(12)),
        terminal_sink: None,
        block_id: None,
    });
    py_tool.update_bridge_state(bridged_tools, Policy::default_desktop(), None, None, false);

    ctx.inbox.set_idle_awaiting(flm_agent::IdleAwaitingInbox {
        run_id: ctx.run_id.clone(),
        pending_task_ids: vec![py_task_id],
        armed_timer_ids: Vec::new(),
        pending_handles: NonEmptyVec::singleton(AsyncHandle::Task(py_task_id)),
        wake_policy: WakePolicy::Any,
        next_check_in_at_ms: now_ms + WAIT_TIMEOUT_MS,
        radix_kv_snapshot_id: None,
        entered_idle_at_ms: now_ms,
    });

    let py_out = py_tool
        .execute(&serde_json::json!({
            "code": "print('streaming_watermark_line_1')\nt = tools.clock()\nprint('done')\nt"
        }))
        .await
        .map_err(|e| format!("PythonTool script failed: {e}"))?;
    let stdout_str = py_out
        .get("stdout")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "stdout string missing".to_owned())?;
    assert!(stdout_str.contains("streaming_watermark_line_1"));

    let ring = ctx
        .runtime
        .task_log_ring(py_task_id.as_str())
        .map_err(|e| format!("task LogRingBuffer must exist: {e}"))?;
    assert!(
        ring.latest_tail().contains("streaming_watermark_line_1"),
        "LogRingBuffer must contain incremental stdout flushed at RunProgress::FunctionCall suspension"
    );

    let woke_py = tokio::time::timeout(
        Duration::from_millis(WAIT_TIMEOUT_MS),
        ctx.inbox
            .await_next_wakeup(&ctx.run_id, "turn_py_milestone", now_ms + 70),
    )
    .await
    .map_err(|e| format!("AsyncToolMilestone from PythonTool must wake parked turn: {e}"))?;
    assert!(
        woke_py.iter().any(|m| matches!(
            m,
            AgentInboxMessage::AsyncToolMilestone { task_id, tool_name, bytes_emitted, preview }
            if *task_id == py_task_id && tool_name == "python" && *bytes_emitted >= 12 && preview.contains("streaming_watermark_line_1")
        )),
        "expected AsyncToolMilestone for python task, got {woke_py:?}"
    );

    let _cancelled = ctx.runtime.cancel_task(py_task_id.as_str(), now_ms + 80);
    Ok(())
}

#[tokio::test]
async fn test_unified_inbox_sources_all_six_wake_parked_agent_turn() {
    let ctx = AsyncExecutionContext::new("run_unified_sources");
    let now_ms = 10_000_u64;
    verify_sources_one_to_three(&ctx, now_ms)
        .await
        .expect("sources 1..=3 must succeed");
    verify_sources_four_to_six(&ctx, now_ms)
        .await
        .expect("sources 4..=6 must succeed");
}

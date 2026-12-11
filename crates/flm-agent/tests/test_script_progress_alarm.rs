// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end tests for non-blocking background promotion (`ExecutionAffinity::Backgroundable`),
//! single-line 30-second progress alarms (`AgentInboxMessage::AsyncToolMilestone`), and on-demand
//! `manage_tasks(action="logs")` retrieval (`crates/flm-agent/src/inbox/inbox_tail.rs`).
#![cfg(test)]

use std::time::Duration;

use flm_agent::{
    ALARM_SINGLE_LINE_MAX_CHARS, DEFAULT_PROGRESS_ALARM_INTERVAL, ExecutionAffinity,
    HttpRequestTool, ManageTasksTool, PythonTool, ShellTool, TimerWheelService, Tool, WebFetchTool,
    append_to_active_task_log_ring,
    durable::ToolIdempotencyClass,
    inbox::{
        AgentInbox, AgentInboxMessage, AsyncToolLaunchSpec, AsyncToolRuntime, ToolCallOutcome,
    },
};
#[cfg(unix)]
use flm_agent::{
    AsyncExecutionContext, Decision, ParsedToolCall, Policy, ToolCallId, ToolRegistry,
    execute_single_hardened,
};
use serde_json::json;

#[test]
fn test_all_long_running_tools_have_backgroundable_affinity() {
    let shell_tool = ShellTool::default();
    let python_tool = PythonTool::new();
    let http_tool = HttpRequestTool::new();
    let web_fetch_tool = WebFetchTool::new();

    assert_eq!(
        shell_tool.execution_affinity(),
        ExecutionAffinity::Backgroundable,
        "ShellTool must be Backgroundable so long shell commands never block the agent turn"
    );
    assert_eq!(
        python_tool.execution_affinity(),
        ExecutionAffinity::Backgroundable,
        "PythonTool must be Backgroundable so long scripts auto-promote instead of blocking"
    );
    assert_eq!(
        http_tool.execution_affinity(),
        ExecutionAffinity::Backgroundable,
        "HttpRequestTool must be Backgroundable"
    );
    assert_eq!(
        web_fetch_tool.execution_affinity(),
        ExecutionAffinity::Backgroundable,
        "WebFetchTool must be Backgroundable"
    );
}

#[tokio::test]
async fn test_periodic_alarm_delivers_single_line_and_manage_tasks_logs_retrieves_full_output() {
    let inbox = AgentInbox::default();
    let default_rt = AsyncToolRuntime::new(inbox.clone());
    assert_eq!(
        default_rt.progress_alarm_interval(),
        DEFAULT_PROGRESS_ALARM_INTERVAL,
        "Default progress alarm interval must be 30 seconds"
    );
    assert_eq!(DEFAULT_PROGRESS_ALARM_INTERVAL, Duration::from_secs(30));

    let run_id = "run_single_line_alarm_test";
    let runtime = AsyncToolRuntime::new(inbox.clone())
        .with_upgrade_threshold_ms(20)
        .with_progress_alarm_interval(Duration::from_millis(35));

    let spec = AsyncToolLaunchSpec {
        owner_run_id: run_id.to_owned(),
        tool_name: "python".to_owned(),
        args_json: "{\"code\":\"heavy_analysis()\"}".to_owned(),
        idempotency: ToolIdempotencyClass::ExternalSideEffect,
        run_async: false,
        started_at_ms: 1_000,
    };

    // Emit 40 lines (~2.8 KiB) before promotion and another line while in background.
    let outcome = runtime
        .execute_or_promote(spec, async move {
            for idx in 1..=40 {
                append_to_active_task_log_ring(&format!(
                    "[step {idx:02}/40] processing shard_{idx:02} with intermediate telemetry payload...\n"
                ));
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
            append_to_active_task_log_ring(
                "[step 41/50] latest progress checkpoint line with status=OK\n",
            );
            tokio::time::sleep(Duration::from_millis(90)).await;
            Ok(json!({"status": "completed", "shards": 50}))
        })
        .await;

    let (task_id, status_summary) = match outcome {
        ToolCallOutcome::PendingAsync {
            task_id,
            status_summary,
            ..
        } => (task_id, status_summary),
        ToolCallOutcome::Completed { .. } => {
            panic!("expected PendingAsync after 20ms threshold, got Completed")
        }
    };

    // 1. Verify PendingAsync status_summary is optimal:
    //    - Zero internal Rust struct jargon ("IdleAwaitingInbox")
    //    - Includes single-line preview of output already emitted in the first 20ms
    //    - Includes actionable manage_tasks commands (wait_for, logs, send_input, cancel)
    assert!(
        !status_summary.contains("IdleAwaitingInbox"),
        "PendingAsync summary must not leak internal Rust type names: {status_summary}"
    );
    assert!(
        !status_summary.contains('\n'),
        "PendingAsync summary must be single-line: {status_summary}"
    );
    assert!(
        status_summary.contains("[step 40/40]") || status_summary.contains("[step 41/50]"),
        "PendingAsync summary should surface the latest initial line: {status_summary}"
    );
    assert!(
        status_summary.contains("manage_tasks(action=\"wait_for\"")
            && status_summary.contains("manage_tasks(action=\"logs\"")
            && status_summary.contains("manage_tasks(action=\"send_input\"")
            && status_summary.contains("manage_tasks(action=\"cancel\""),
        "PendingAsync summary must provide all 4 follow-up manage_tasks actions: {status_summary}"
    );

    // 2. Wait ~55ms so the periodic alarm fires while the task is still running in the background.
    tokio::time::sleep(Duration::from_millis(55)).await;
    let msgs = inbox.drain_messages(run_id, "turn_alarm_check", 1_080);
    let milestone_previews: Vec<&str> = msgs
        .iter()
        .filter_map(|m| match m {
            AgentInboxMessage::AsyncToolMilestone {
                task_id: tid,
                preview,
                ..
            } if *tid == task_id => Some(preview.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        !milestone_previews.is_empty(),
        "Expected at least one periodic progress alarm in AgentInbox while script is running, got: {msgs:?}"
    );

    for preview in &milestone_previews {
        assert!(
            !preview.contains('\n') && !preview.contains('\r'),
            "Progress alarm MUST be strictly a single line so context is never overwhelmed: {preview:?}"
        );
        assert!(
            preview.len() <= ALARM_SINGLE_LINE_MAX_CHARS + 180,
            "Progress alarm must stay compact (got {} bytes): {preview}",
            preview.len()
        );
        assert!(
            preview.contains("[step 41/50] latest progress checkpoint line with status=OK"),
            "Progress alarm must show the single most recent non-empty log line: {preview}"
        );
        assert!(
            !preview.contains("[step 01/40]"),
            "Progress alarm must NOT dump earlier log lines into context: {preview}"
        );
        assert!(
            preview.contains(&format!("manage_tasks(action=\"logs\", id=\"{task_id}\")")),
            "Progress alarm must instruct the agent how to fetch more logs on demand: {preview}"
        );
    }

    // 3. Verify the agent can use `manage_tasks(action="logs")` to fetch more lines on demand.
    let wheel = TimerWheelService::new(inbox.clone());
    let manage_tool = ManageTasksTool::new(runtime.clone(), wheel).with_owner_run_id(run_id);
    let logs_resp = manage_tool
        .execute(&json!({
            "action": "logs",
            "id": task_id.to_string(),
            "window": {
                "tail_lines": 5
            }
        }))
        .await
        .expect("manage_tasks(action=logs) should succeed");
    let logs_text = serde_json::to_string(&logs_resp).expect("serialize logs_resp");
    assert!(
        logs_text.contains("[step 38/40]")
            && logs_text.contains("[step 40/40]")
            && logs_text.contains("[step 41/50]"),
        "manage_tasks(action=logs, tail_lines=5) must return the multi-line tail on demand, got: {logs_text}"
    );

    // 4. Wait for background completion and verify AsyncToolCompleted is delivered.
    tokio::time::sleep(Duration::from_millis(90)).await;
    let final_msgs = inbox.drain_messages(run_id, "turn_completion_check", 1_200);
    let completed = final_msgs.iter().any(|m| {
        matches!(
            m,
            AgentInboxMessage::AsyncToolCompleted {
                task_id: tid,
                is_error: false,
                ..
            } if *tid == task_id
        )
    });
    assert!(
        completed,
        "Expected AsyncToolCompleted after background script finished, got: {final_msgs:?}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn test_real_shell_tool_auto_promotes_streams_to_log_ring_and_fires_single_line_alarm() {
    let run_id = "run_shell_auto_promote";
    let mut exec_ctx = AsyncExecutionContext::new(run_id);
    exec_ctx.runtime = exec_ctx
        .runtime
        .with_upgrade_threshold_ms(25)
        .with_progress_alarm_interval(Duration::from_millis(40));
    let inbox = exec_ctx.inbox.clone();
    let runtime = exec_ctx.runtime.clone();

    let mut registry =
        ToolRegistry::new(Policy::default_desktop()).with_execution_context(exec_ctx);
    registry
        .register(ShellTool::default())
        .expect("register ShellTool");

    let call = ParsedToolCall {
        id: ToolCallId("call_shell_1".to_owned()),
        name: "shell".to_owned(),
        arguments: json!({
            "command": "echo 'phase-1-compiling'; echo 'phase-2-linking'; sleep 0.14; echo 'phase-3-done'"
        }),
        arguments_raw: String::new(),
        index: 0,
        was_repaired: false,
    };

    let output = execute_single_hardened(&registry, &call, Decision::Approve, None).await;
    assert!(
        !output.is_error,
        "Shell auto-promotion should not error: {}",
        output.output
    );

    let parsed_env: serde_json::Value =
        serde_json::from_str(&output.output).expect("valid PendingAsync JSON envelope");
    assert_eq!(parsed_env["status"], "PendingAsync");
    let task_id_str = parsed_env["task_id"]
        .as_str()
        .expect("task_id string")
        .to_owned();
    let summary_str = parsed_env["status_summary"]
        .as_str()
        .expect("status_summary string");
    assert!(
        summary_str.contains("manage_tasks(action=\"logs\""),
        "PendingAsync envelope must advertise manage_tasks(action=\"logs\"): {summary_str}"
    );

    // Wait ~65ms for child stdout flush + periodic alarm tick
    tokio::time::sleep(Duration::from_millis(65)).await;
    let drained = inbox.drain_messages(run_id, "turn_shell_alarm", 2_000);
    let alarm = drained
        .iter()
        .find_map(|m| match m {
            AgentInboxMessage::AsyncToolMilestone { preview, .. } => Some(preview.as_str()),
            _ => None,
        })
        .expect("Expected single-line alarm from running ShellTool");

    assert!(
        !alarm.contains('\n'),
        "Shell alarm must be strictly 1 line: {alarm}"
    );
    assert!(
        alarm.contains("last: phase-2-linking"),
        "Shell alarm must show only the newest stdout line ('phase-2-linking'): {alarm}"
    );
    assert!(
        !alarm.contains("phase-1-compiling"),
        "Shell alarm must not include older lines ('phase-1-compiling'): {alarm}"
    );

    // Verify full multi-line stdout is available via runtime.slice_task_logs
    let (full_logs, total_bytes, _) = runtime
        .slice_task_logs(
            &task_id_str,
            flm_agent::tools::schedule::manage::LogWindow::default(),
        )
        .expect("slice_task_logs should succeed");
    assert!(total_bytes > 0);
    assert!(
        full_logs.contains("phase-1-compiling") && full_logs.contains("phase-2-linking"),
        "Full logs via manage_tasks must retain both lines: {full_logs}"
    );
}

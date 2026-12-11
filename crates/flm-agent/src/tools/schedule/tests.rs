use super::*;
use crate::{
    durable::{DurableTimerRecord, DurableTimerState, ToolIdempotencyClass},
    inbox::{AgentInbox, AgentInboxMessage, AsyncToolLaunchSpec, AsyncToolRuntime},
    tool::{Tool, ToolError},
};

#[test]
fn test_posix_5_field_cron_parser_and_next_fire_calculation() {
    let cron = CronSchedule::parse("*/5 * * * *").expect("valid 5-field cron");
    // At t = 60_000ms (00:01:00), next */5 minute is 00:05:00 (300_000ms)
    let next_ms = cron
        .next_fire_after_unix_ms(60_000)
        .expect("next fire timestamp");
    assert_eq!(next_ms, 300_000);
}

#[tokio::test]
async fn test_schedule_fire_at_iso_accepts_iso8601_and_epoch_ms_and_rejects_garbage() {
    let inbox = AgentInbox::default();
    let wheel = TimerWheelService::new(inbox);
    let schedule_tool = ScheduleTool::new("run_iso", wheel.clone());

    // 1. RFC-3339 / ISO-8601 UTC string ("2026-11-05T19:00:00Z" == 1_793_905_200_000 ms)
    let iso_utc = schedule_tool
        .execute(&serde_json::json!({
            "prompt": "wake_iso_utc",
            "fire_at_iso": "2026-11-05T19:00:00Z"
        }))
        .await
        .expect("RFC-3339 / ISO-8601 UTC string must be accepted");
    let rec_iso: DurableTimerRecord = serde_json::from_value(iso_utc).expect("record");
    assert_eq!(rec_iso.fire_at_unix_ms, 1_793_905_200_000);

    // 2. ISO-8601 with timezone offset + fractional milliseconds ("2026-11-05T20:00:00.250+01:00")
    let iso_offset = schedule_tool
        .execute(&serde_json::json!({
            "prompt": "wake_iso_offset",
            "fire_at_iso": "2026-11-05T20:00:00.250+01:00"
        }))
        .await
        .expect("ISO-8601 offset string must be accepted");
    let rec_off: DurableTimerRecord = serde_json::from_value(iso_offset).expect("record");
    assert_eq!(rec_off.fire_at_unix_ms, 1_793_905_200_250);

    // 3. String and integer Unix epoch milliseconds (`fire_at_iso` and `fire_at_unix_ms`)
    let ok_str = schedule_tool
        .execute(&serde_json::json!({
            "prompt": "wake_str_ms",
            "fire_at_iso": " 1000 "
        }))
        .await
        .expect("numeric string unix ms is accepted");
    let rec_str: DurableTimerRecord = serde_json::from_value(ok_str).expect("record");
    assert_eq!(rec_str.fire_at_unix_ms, 1_000);

    let ok_int = schedule_tool
        .execute(&serde_json::json!({
            "prompt": "wake_int_ms",
            "fire_at_unix_ms": 1_793_905_200_000_u64
        }))
        .await
        .expect("integer fire_at_unix_ms is accepted");
    let rec_int: DurableTimerRecord = serde_json::from_value(ok_int).expect("record");
    assert_eq!(rec_int.fire_at_unix_ms, 1_793_905_200_000);

    // 4. Malformed non-timestamp input is still rejected loudly
    let prev_count = wheel.list_timers().len();
    let err = schedule_tool
        .execute(&serde_json::json!({
            "prompt": "wake_bad",
            "fire_at_iso": "not-a-valid-timestamp"
        }))
        .await
        .expect_err("malformed input must be rejected");
    assert!(
        matches!(err, ToolError::InvalidArgs { .. }),
        "unexpected error: {err:?}"
    );
    assert_eq!(wheel.list_timers().len(), prev_count);
}

#[tokio::test]
async fn test_schedule_tool_liveness_cancellation_and_manage_tasks_unified_control() {
    let inbox = AgentInbox::default();
    let runtime = AsyncToolRuntime::new(inbox.clone());
    let wheel = TimerWheelService::new(inbox.clone());

    let schedule_tool = ScheduleTool::new("run_01", wheel.clone());
    let manage_tool = ManageTasksTool::new(runtime.clone(), wheel.clone());

    // 1. Schedule a watchdog timer with OnAnyInboxMessage and an OS reminder timer
    let tmr_1_val = schedule_tool
        .execute(&serde_json::json!({
            "prompt": "Check on subagent liveness",
            "delay_seconds": 30,
            "cancel_condition": "on_any_inbox_message",
            "notify_user_os": false
        }))
        .await
        .expect("schedule tmr_1");
    let tmr_1: DurableTimerRecord = serde_json::from_value(tmr_1_val).expect("record");

    let tmr_2_val = schedule_tool
        .execute(&serde_json::json!({
            "prompt": "Standup reminder",
            "cron_expr": "*/5 * * * *",
            "notify_user_os": true
        }))
        .await
        .expect("schedule tmr_2");
    let tmr_2: DurableTimerRecord = serde_json::from_value(tmr_2_val).expect("record");
    assert_eq!(wheel.os_notifications().len(), 1);

    // 2. Spawn an async background task
    let outcome = runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: "run_01".to_owned(),
                tool_name: "run_command".to_owned(),
                args_json: r#"{"command":"cargo test"}"#.to_owned(),
                idempotency: ToolIdempotencyClass::IdempotentRetryable,
                run_async: true,
                started_at_ms: 0,
            },
            async move {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                Ok(serde_json::json!({}))
            },
        )
        .await;
    let crate::inbox::ToolCallOutcome::PendingAsync { task_id, .. } = outcome else {
        panic!("expected PendingAsync");
    };

    // 3. Verify manage_tasks(action="list") returns both the background task and armed timers
    let list_val = manage_tool
        .execute(&serde_json::json!({ "action": "list" }))
        .await
        .expect("manage_tasks list");
    assert_eq!(
        list_val
            .get("tasks")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(1)
    );
    assert_eq!(
        list_val
            .get("timers")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(2)
    );

    // 4. Deliver an inbox message to run_01 and verify tmr_1 (OnAnyInboxMessage) auto-disarms!
    inbox.deliver(
        "run_01",
        AgentInboxMessage::UserFollowUpMessage {
            message_id: "m1".to_owned(),
            content: "Status update".to_owned(),
        },
        1000,
    );
    let timers_after_msg = wheel.list_timers();
    let t1_state = timers_after_msg
        .iter()
        .find(|t| t.timer_id == tmr_1.timer_id)
        .map(|t| &t.state);
    assert!(matches!(t1_state, Some(DurableTimerState::Disarmed { .. })));

    // 5. Cancel both the running task and tmr_2 via manage_tasks(action="cancel")
    let cancel_task_res = manage_tool
        .execute(&serde_json::json!({ "action": "cancel", "id": task_id }))
        .await
        .expect("cancel task");
    assert_eq!(
        cancel_task_res
            .get("cancelled")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );

    let cancel_tmr_res = manage_tool
        .execute(&serde_json::json!({ "action": "cancel", "id": tmr_2.timer_id }))
        .await
        .expect("cancel timer");
    assert_eq!(
        cancel_tmr_res
            .get("cancelled")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
}

mod manage_tasks_typed {
    use super::*;
    use crate::{
        tool::ToolError,
        tools::schedule::manage::{MAX_TASK_SUMMARY_ROW_BYTES, TaskSummary},
    };

    #[tokio::test]
    async fn subagent_lifecycle_and_typed_manage_tasks_contracts() {
        let inbox = AgentInbox::default();
        let wheel = TimerWheelService::new(inbox.clone());
        let runtime = AsyncToolRuntime::new(inbox);
        let manage_tool = ManageTasksTool::new(runtime.clone(), wheel.clone());

        let (task_id, sub_id) =
            runtime.register_subagent_task("run_parent", "researcher", "reasoning", 16, 1000);
        let written = runtime
            .append_task_log(sub_id.as_str(), "Step 1: audited auth.rs\n")
            .expect("append task log");
        assert!(written > 0);

        let tmr_args = serde_json::from_value::<ScheduleToolArgs>(
            serde_json::json!({ "prompt": "Check subagent", "delay_seconds": 30 }),
        )
        .expect("args");
        let tmr = wheel.schedule("run_parent", &tmr_args, 1000).expect("tmr");

        // 1. List subagents_only and verify TaskSummary <= 384 B with zero args_json / live_output_tail
        let list_val = manage_tool
            .execute(&serde_json::json!({ "action": "list", "filter": "subagents_only" }))
            .await
            .expect("list subagents_only");
        let rows = list_val["tasks"].as_array().expect("tasks array");
        assert_eq!(rows.len(), 1);
        let row_json = serde_json::to_string(&rows[0]).expect("serialize row");
        assert!(row_json.len() <= MAX_TASK_SUMMARY_ROW_BYTES);
        assert!(!row_json.contains("args_json") && !row_json.contains("live_output_tail"));
        let summary: TaskSummary = serde_json::from_value(rows[0].clone()).expect("decode summary");
        assert_eq!(summary.subagent_run_id, Some(sub_id));
        assert_eq!(summary.task_id, task_id);
        assert_eq!(summary.kind, "subagent");

        // 2. Status by SubagentRunId
        let status_val = manage_tool
            .execute(&serde_json::json!({ "action": "status", "id": sub_id.as_str() }))
            .await
            .expect("status sub_id");
        assert_eq!(status_val["kind"].as_str(), Some("subagent"));

        // 3. Logs by SubagentRunId returns OutputWindowCompleteness::CompleteInline
        let logs_val = manage_tool
            .execute(&serde_json::json!({
                "action": "logs",
                "id": sub_id.as_str(),
                "window": { "since_byte_offset": 0, "max_bytes": 4096 }
            }))
            .await
            .expect("logs sub_id");
        assert_eq!(
            logs_val["completeness"]["status"].as_str(),
            Some("complete_inline")
        );

        // 4. SendInput with SteeringDeliveryMode::PreemptInFlightTurn
        let steer_val = manage_tool
            .execute(&serde_json::json!({
                "action": "send_input",
                "id": sub_id.as_str(),
                "input": "Focus on token validation",
                "delivery_mode": "preempt_in_flight_turn"
            }))
            .await
            .expect("steer sub_id");
        assert_eq!(
            steer_val["delivery_mode"].as_str(),
            Some("preempt_in_flight_turn")
        );

        // 5. WaitFor rejects empty handles: [] via NonEmptyVec, accepts ["sub_0001", tmr]
        let empty_wait = manage_tool
            .execute(&serde_json::json!({ "action": "wait_for", "handles": [] }))
            .await;
        assert!(matches!(empty_wait, Err(ToolError::InvalidArgs { .. })));
        let ok_wait = manage_tool
            .execute(&serde_json::json!({
                "action": "wait_for",
                "handles": [sub_id.as_str(), tmr.timer_id],
                "wake": "all"
            }))
            .await
            .expect("wait_for non-empty");
        assert_eq!(ok_wait["status"].as_str(), Some("parked"));

        // 6. Cancel subagent with CancellationScope::CascadeDescendants
        let cancel_val = manage_tool
            .execute(&serde_json::json!({
                "action": "cancel",
                "id": sub_id.as_str(),
                "cascade": "cascade_descendants",
                "reason": "Superseded"
            }))
            .await
            .expect("cancel sub_id");
        assert_eq!(cancel_val["cancelled"].as_bool(), Some(true));

        // 7. Unknown handle returns ToolError::NotFound
        let not_found = manage_tool
            .execute(&serde_json::json!({ "action": "status", "id": "sub_9999" }))
            .await;
        assert!(matches!(not_found, Err(ToolError::NotFound { .. })));
    }
}

#[test]
fn clock_drift() {
    let inbox = AgentInbox::default();
    let wheel = TimerWheelService::new(inbox.clone());
    let run_id = "run_clock_drift";

    // Case 1: Forward wall-clock jump (`LifecycleTransition::WallClockJump`).
    // Armed at mono = 1_000 ms, wall = 100_000 ms with delay = 10s (`target_delay_ms = 10_000`, `fire_at = 110_000`).
    let args_fwd = serde_json::from_value::<ScheduleToolArgs>(
        serde_json::json!({ "prompt": "forward_jump_timer", "delay_seconds": 10 }),
    )
    .expect("valid forward args");
    let rec_fwd = wheel
        .schedule_with_basis(
            run_id,
            &args_fwd,
            MonotonicInstant::from_millis(1_000),
            100_000,
        )
        .expect("schedule forward timer");
    let tid_fwd = TimerId::parse(&rec_fwd.timer_id).expect("valid TimerId");
    let basis_fwd = wheel
        .scheduled_timer_record(tid_fwd)
        .expect("scheduled record");
    assert_eq!(
        basis_fwd.armed_monotonic_ms,
        MonotonicInstant::from_millis(1_000)
    );
    assert_eq!(basis_fwd.armed_wall_unix_ms, 100_000);
    assert_eq!(basis_fwd.target_delay_ms, 10_000);

    // Monotonic only advances by 1_000 ms (to 2_000 ms), but wall clock jumps forward to 125_000 ms (+25s).
    let fired_fwd = wheel.reconcile_lifecycle(LifecycleTransition::WallClockJump {
        monotonic_ms: 2_000,
        previous_wall_unix_ms: 101_000,
        new_wall_unix_ms: 125_000,
    });
    assert_eq!(fired_fwd, vec![tid_fwd]);
    let msgs_fwd = inbox.drain_messages(run_id, "turn_fwd", 125_000);
    assert_eq!(msgs_fwd.len(), 1);
    match &msgs_fwd[0] {
        AgentInboxMessage::TimerFired {
            timer_id,
            overdue_by_ms,
            ..
        } => {
            assert_eq!(*timer_id, tid_fwd);
            assert_eq!(
                *overdue_by_ms, 15_000,
                "forward jump must report exact overdue_by_ms = 15_000"
            );
        }
        other => panic!("expected TimerFired, got {other:?}"),
    }

    // Case 2: Backward wall-clock jump (`LifecycleTransition::WallClockJump`).
    // Armed at mono = 10_000 ms, wall = 200_000 ms with delay = 10s (`target_delay_ms = 10_000`, `fire_at = 210_000`).
    let args_back = serde_json::from_value::<ScheduleToolArgs>(
        serde_json::json!({ "prompt": "backward_jump_timer", "delay_seconds": 10 }),
    )
    .expect("valid backward args");
    let rec_back = wheel
        .schedule_with_basis(
            run_id,
            &args_back,
            MonotonicInstant::from_millis(10_000),
            200_000,
        )
        .expect("schedule backward timer");
    let tid_back = TimerId::parse(&rec_back.timer_id).expect("valid TimerId");

    // Monotonic advances by 12_500 ms (to 22_500 ms), while NTP steps wall clock backward to 195_000 ms (< 210_000!).
    let fired_back = wheel.reconcile_lifecycle(LifecycleTransition::WallClockJump {
        monotonic_ms: 22_500,
        previous_wall_unix_ms: 212_500,
        new_wall_unix_ms: 195_000,
    });
    assert_eq!(fired_back, vec![tid_back]);
    let msgs_back = inbox.drain_messages(run_id, "turn_bwd", 195_000);
    assert_eq!(msgs_back.len(), 1);
    match &msgs_back[0] {
        AgentInboxMessage::TimerFired {
            timer_id,
            overdue_by_ms,
            ..
        } => {
            assert_eq!(*timer_id, tid_back);
            assert_eq!(
                *overdue_by_ms, 2_500,
                "backward wall jump must fire on monotonic basis with exact overdue_by_ms = 2_500"
            );
        }
        other => panic!("expected TimerFired, got {other:?}"),
    }

    // Case 3: OS Suspend/Resume span (`LifecycleTransition::Suspend` + `LifecycleTransition::Resume`).
    // Armed at mono = 30_000 ms, wall = 300_000 ms with delay = 10s (`target_delay_ms = 10_000`, `fire_at = 310_000`).
    let args_susp = serde_json::from_value::<ScheduleToolArgs>(
        serde_json::json!({ "prompt": "suspend_resume_timer", "delay_seconds": 10 }),
    )
    .expect("valid suspend args");
    let rec_susp = wheel
        .schedule_with_basis(
            run_id,
            &args_susp,
            MonotonicInstant::from_millis(30_000),
            300_000,
        )
        .expect("schedule suspend timer");
    let tid_susp = TimerId::parse(&rec_susp.timer_id).expect("valid TimerId");

    // Host suspends 2s later at mono = 32_000 ms, wall = 302_000 ms (not due yet).
    let fired_on_suspend = wheel.reconcile_lifecycle(LifecycleTransition::Suspend {
        monotonic_ms: 32_000,
        wall_unix_ms: 302_000,
    });
    assert_eq!(fired_on_suspend.len(), 0);

    // Host sleeps for 30_000 ms: monotonic clock remains frozen at 32_000 ms, wall clock is 332_000 ms.
    let fired_on_resume = wheel.reconcile_lifecycle(LifecycleTransition::Resume {
        monotonic_ms: 32_000,
        wall_unix_ms: 332_000,
        suspended_duration_ms: 30_000,
    });
    assert_eq!(fired_on_resume, vec![tid_susp]);
    let msgs_susp = inbox.drain_messages(run_id, "turn_susp", 332_000);
    assert_eq!(msgs_susp.len(), 1);
    match &msgs_susp[0] {
        AgentInboxMessage::TimerFired {
            timer_id,
            overdue_by_ms,
            ..
        } => {
            assert_eq!(*timer_id, tid_susp);
            assert_eq!(
                *overdue_by_ms, 22_000,
                "OS resume must fire overdue timer with exact overdue_by_ms = 22_000"
            );
        }
        other => panic!("expected TimerFired, got {other:?}"),
    }
}

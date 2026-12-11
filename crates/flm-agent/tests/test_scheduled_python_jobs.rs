// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L73.C.1`: One Timer Wheel for Scheduled Scripts (`ScheduledPayload` in `TimerWheelService` & `ScheduleTool`).
#![cfg(test)]

mod common;

use std::sync::{Arc, Mutex};

use common::TestDeviceBridge as SampleDeviceBridge;
use flm_agent::{
    AgentInbox, AgentInboxMessage, AsyncToolRuntime, DeviceStatusTool, DurableOrchestrator,
    HostDeviceBridge, Policy, PythonTool, ScheduleTool, ScheduledPayload, TimerWheelService, Tool,
    ToolRegistry, durable::DurableAsyncTaskState, tools::schedule::LogWindow,
};

const OWNER_RUN_ID: &str = "run_l73_c1";
#[tokio::test]
async fn test_schedule_tool_runs_oneshot_and_cron_python_scripts_on_unified_wheel() {
    let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(Arc::clone(&orchestrator));
    let runtime = AsyncToolRuntime::new(inbox.clone());

    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::default());
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry
        .register(DeviceStatusTool::new(Arc::clone(&bridge)))
        .expect("register DeviceStatusTool");

    let mut py_tool = PythonTool::new();
    py_tool.sync_from_registry(&registry);

    let wheel = TimerWheelService::new(inbox.clone())
        .with_python_tool(py_tool)
        .with_async_runtime(runtime.clone());
    let schedule_tool = ScheduleTool::new(OWNER_RUN_ID, wheel.clone());

    // 1. Schedule a one-shot Python script via the `schedule` tool (`delay_seconds = 10`).
    let oneshot_resp = schedule_tool
        .execute(&serde_json::json!({
            "delay_seconds": 10,
            "prompt": "oneshot_health_check",
            "python_code": "status = tools.device_status()\nprint('oneshot_battery=' + str(status['battery_percent']))"
        }))
        .await
        .expect("schedule one-shot python script");
    let oneshot_timer_id = oneshot_resp
        .get("timer_id")
        .and_then(serde_json::Value::as_str)
        .expect("oneshot timer_id")
        .to_owned();

    // Verify DurableTimerRecord stores typed ScheduledPayload::PythonScript.
    let stored_timer = wheel
        .get_timer(&oneshot_timer_id)
        .expect("oneshot timer stored");
    assert!(matches!(
        stored_timer.payload(),
        ScheduledPayload::PythonScript { .. }
    ));

    // 2. Schedule a recurring cron Python script via the `schedule` tool (`cron_expr = "*/5 * * * *"`).
    let cron_resp = schedule_tool
        .execute(&serde_json::json!({
            "cron_expr": "*/5 * * * *",
            "prompt": "cron_network_probe",
            "python_code": "st = tools.device_status()\nprint('cron_metered=' + str(st['is_metered_network']))"
        }))
        .await
        .expect("schedule cron python script");
    let cron_timer_id = cron_resp
        .get("timer_id")
        .and_then(serde_json::Value::as_str)
        .expect("cron timer_id")
        .to_owned();

    // Advance clock by +10 minutes from current wall clock so both one-shot and cron fire.
    let fire_wall_ms = flm_agent::tools::schedule::UnixTimestampMs::now()
        .as_u64()
        .saturating_add(600_000);
    let fired = wheel.tick(fire_wall_ms);
    assert_eq!(fired.len(), 2, "both one-shot and cron scripts should fire");

    // Verify both runs executed as tracked AsyncTaskId records and journaled their output.
    let tasks = runtime.list_tasks();
    assert_eq!(
        tasks.len(),
        2,
        "two Python script task records should be tracked"
    );
    for rec in &tasks {
        assert_eq!(rec.tool_name, "python");
        match &rec.state {
            DurableAsyncTaskState::Completed {
                output_text,
                is_error,
                ..
            } => {
                assert!(
                    !is_error,
                    "scheduled python script should succeed: {output_text}"
                );
                assert!(
                    output_text.contains("oneshot_battery=85")
                        || output_text
                            .to_ascii_lowercase()
                            .contains("cron_metered=false"),
                    "unexpected output_text: {output_text}"
                );
            }
            other => panic!("expected Completed state, got {other:?}"),
        }
        let (log_slice, total_bytes, completeness) = runtime
            .slice_task_logs(rec.task_id.as_str(), LogWindow::default())
            .expect("slice task logs from LogRingBuffer");
        assert!(matches!(
            completeness,
            flm_agent::tools::schedule::manage::OutputWindowCompleteness::CompleteInline { .. }
        ));
        assert!(total_bytes > 0, "LogRingBuffer must contain script stdout");
        assert!(
            log_slice.contains("oneshot_battery=85")
                || log_slice
                    .to_ascii_lowercase()
                    .contains("cron_metered=false"),
            "unexpected LogRingBuffer slice: {log_slice}"
        );
    }

    // Verify cron timer automatically re-armed while one-shot transitioned to Fired.
    let oneshot_after = wheel.get_timer(&oneshot_timer_id).expect("oneshot after");
    assert!(matches!(
        oneshot_after.state,
        flm_agent::durable::DurableTimerState::Fired { .. }
    ));
    let cron_after = wheel.get_timer(&cron_timer_id).expect("cron after");
    assert_eq!(
        cron_after.state,
        flm_agent::durable::DurableTimerState::Armed
    );
    assert!(cron_after.fire_at_unix_ms > fire_wall_ms);

    // Verify AgentInbox received both TimerFired and AsyncToolCompleted messages.
    let drained = inbox.drain_messages(OWNER_RUN_ID, "test_consumer", fire_wall_ms);
    let completed_count = drained
        .iter()
        .filter(|m| {
            matches!(
                m,
                AgentInboxMessage::AsyncToolCompleted {
                    is_error: false,
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        completed_count, 2,
        "expected 2 AsyncToolCompleted messages in inbox"
    );
}

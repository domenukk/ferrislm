// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive End-to-End Integration & Restart-Recovery Tests for Scheduled Tasks,
//! Background Python Scripts, & Subagent Supervision (`L73.H.1`).
#![cfg(test)]

mod common;

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

use common::TestDeviceBridge as SampleDeviceBridge;
use flm_agent::{
    AgentInbox, AgentInboxMessage, AsyncToolRuntime, BackendCaps, DeviceStatusTool,
    DurableOrchestrator, ExecutionPath, GenerateFuture, GenerateRequest, HostDeviceBridge,
    InferenceBackend, Permission, Policy, PythonTool, ScheduleToolArgs, ScheduledPayload,
    SpawnSubagentTool, TimerWheelService, TokenCount, ToolRegistry,
    delivery_guard::AsyncExecutionContext,
    durable::{AsyncTaskKind, DurableAsyncTaskState, DurableTimerState},
    tools::schedule::LogWindow,
};

#[derive(Debug)]
struct PendingSubagentBackend {
    caps: BackendCaps,
}

impl Default for PendingSubagentBackend {
    fn default() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for PendingSubagentBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(std::future::pending())
    }
}

const OWNER_RUN_ID: &str = "run_l73_h1";
const START_MS: u64 = 1_700_000_000_000;

fn build_registry_synced_python_tool(
    runtime: &AsyncToolRuntime,
    bridge: Arc<dyn HostDeviceBridge>,
) -> Result<PythonTool, flm_agent::registry::RegistryError> {
    let mut allowed = HashSet::new();
    allowed.insert(Permission::Pure);
    allowed.insert(Permission::ReadLocal);

    let spawn_tool = SpawnSubagentTool::new(Policy::default_desktop(), allowed)
        .with_async_runtime(runtime.clone(), OWNER_RUN_ID);
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry.register(DeviceStatusTool::new(bridge))?;
    registry.register(spawn_tool)?;

    let mut py_tool = PythonTool::new().with_async_runtime(runtime.clone(), OWNER_RUN_ID);
    py_tool.sync_from_registry(&registry);
    Ok(py_tool)
}

#[tokio::test]
async fn test_e2e_scenario_a_oneshot_and_cron_python_jobs_with_host_device_tools() {
    let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(Arc::clone(&orchestrator));
    let runtime = AsyncToolRuntime::new(inbox.clone());
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::default());
    let py_tool = build_registry_synced_python_tool(&runtime, bridge).expect("build python tool");

    let wheel = TimerWheelService::new(inbox)
        .with_python_tool(py_tool)
        .with_async_runtime(runtime.clone());

    let mut oneshot_args = ScheduleToolArgs::new_delay(5, "battery_report");
    oneshot_args.python_code = Some(
        "st = tools.device_status()\nprint('battery_pct=' + str(st['battery_percent']))".to_owned(),
    );
    let t1 = wheel
        .schedule(OWNER_RUN_ID, &oneshot_args, START_MS)
        .expect("schedule oneshot");

    let mut cron_args = ScheduleToolArgs::new_cron("*/5 * * * *", "periodic_health");
    cron_args.python_code =
        Some("st = tools.device_status()\nprint('thermal=' + str(st['thermal_state']))".to_owned());
    let t2 = wheel
        .schedule(OWNER_RUN_ID, &cron_args, START_MS)
        .expect("schedule cron");

    let fired = wheel.tick(START_MS + 300_000);
    assert_eq!(fired.len(), 2);

    let tasks = runtime.list_tasks();
    assert_eq!(tasks.len(), 2);
    for task in &tasks {
        let (logs, bytes, _) = runtime
            .slice_task_logs(task.task_id.as_str(), LogWindow::default())
            .expect("slice logs");
        assert!(bytes > 0);
        assert!(logs.contains("battery_pct=85") || logs.contains("thermal=nominal"));
    }

    assert!(matches!(
        wheel.get_timer(&t1.timer_id).expect("t1").state,
        DurableTimerState::Fired { .. }
    ));
    assert_eq!(
        wheel.get_timer(&t2.timer_id).expect("t2").state,
        DurableTimerState::Armed
    );
}

#[test]
fn test_e2e_scenario_b_crash_and_reboot_durability_recovery() {
    let persisted_timers = {
        let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
        let inbox = AgentInbox::new(Arc::clone(&orchestrator));
        let wheel = TimerWheelService::new(inbox);

        let mut overdue_oneshot = ScheduleToolArgs::new_delay(30, "overdue_recovery_job");
        overdue_oneshot.python_code = Some("print('recovered_oneshot_ok')".to_owned());
        let _r1 = wheel
            .schedule(OWNER_RUN_ID, &overdue_oneshot, START_MS)
            .expect("schedule overdue oneshot");

        let mut recurring = ScheduleToolArgs::new_interval(60, "recurring_recovery_job");
        recurring.python_code = Some("print('recovered_interval_ok')".to_owned());
        let _r2 = wheel
            .schedule(OWNER_RUN_ID, &recurring, START_MS)
            .expect("schedule recurring");

        orchestrator.lock().expect("lock").list_timers()
    };
    assert_eq!(persisted_timers.len(), 2);

    // Simulate process restart: initialize fresh DurableOrchestrator, AgentInbox, AsyncToolRuntime, and TimerWheelService.
    let new_orch = Arc::new(Mutex::new(DurableOrchestrator::new()));
    for rec in persisted_timers {
        new_orch.lock().expect("lock").schedule_timer(rec);
    }
    let new_inbox = AgentInbox::new(Arc::clone(&new_orch));
    let new_runtime = AsyncToolRuntime::new(new_inbox.clone());
    let new_wheel =
        TimerWheelService::new(new_inbox.clone()).with_async_runtime(new_runtime.clone());

    let reboot_ms = START_MS + 90_000;
    let recovered_ids = new_wheel.recover_from_orchestrator(reboot_ms);
    assert_eq!(
        recovered_ids.len(),
        2,
        "both persisted timers must be recovered on reboot"
    );

    // Tick at reboot_ms (+90s): overdue one-shot (due at +30s) fires with overdue_by_ms == 60_000,
    // and recurring interval timer fires and re-arms for reboot_ms + 60_000.
    let fired_after_reboot = new_wheel.tick(reboot_ms);
    assert_eq!(fired_after_reboot.len(), 2);

    let inbox_msgs = new_inbox.drain_messages(OWNER_RUN_ID, "test_consumer", reboot_ms);
    let overdue_fired = inbox_msgs.iter().any(|m| {
        matches!(
            m,
            AgentInboxMessage::TimerFired {
                overdue_by_ms: 60_000,
                ..
            }
        )
    });
    assert!(
        overdue_fired,
        "overdue one-shot must report exact overdue_by_ms == 60_000"
    );
    assert_eq!(new_runtime.list_tasks().len(), 2);
}

#[test]
fn test_e2e_scenario_c_pause_enable_and_unregister_controls() {
    let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(Arc::clone(&orchestrator));
    let runtime = AsyncToolRuntime::new(inbox.clone());
    let wheel = TimerWheelService::new(inbox).with_async_runtime(runtime.clone());

    let mut args = ScheduleToolArgs::new_interval(10, "pausable_job");
    args.python_code = Some("print('tick_ran')".to_owned());
    let rec = wheel
        .schedule(OWNER_RUN_ID, &args, START_MS)
        .expect("schedule interval job");

    // 1. Pause the scheduled task (`set_scheduled_task_enabled(id, false)`).
    assert!(wheel.set_scheduled_task_enabled(&rec.timer_id, false));
    assert_eq!(wheel.is_scheduled_task_enabled(&rec.timer_id), Some(false));

    // Advance clock past multiple intervals while paused: verify 0 executions occur.
    assert_eq!(wheel.tick(START_MS + 15_000).len(), 0);
    assert_eq!(wheel.tick(START_MS + 30_000).len(), 0);
    assert!(
        runtime.list_tasks().is_empty(),
        "paused job must not execute"
    );

    // 2. Re-enable the scheduled task (`set_scheduled_task_enabled(id, true)`).
    assert!(wheel.set_scheduled_task_enabled(&rec.timer_id, true));
    let fired = wheel.tick(START_MS + 35_000);
    assert_eq!(fired.len(), 1, "re-enabled job must resume firing");
    assert_eq!(runtime.list_tasks().len(), 1);

    // 3. Unregister (`remove_scheduled_task` / `unregister_scheduled_task`): verify timer is disarmed & removed.
    assert!(wheel.unregister_scheduled_task(&rec.timer_id, START_MS + 36_000));
    assert!(wheel.get_timer(&rec.timer_id).is_none());
    assert!(
        orchestrator
            .lock()
            .expect("lock")
            .list_timers()
            .iter()
            .all(|t| t.timer_id != rec.timer_id)
    );
    assert_eq!(wheel.tick(START_MS + 60_000).len(), 0);
}

#[tokio::test]
async fn test_e2e_scenario_d_scheduled_python_spawns_subagent_and_cascades_cancel() {
    let exec_ctx = AsyncExecutionContext::new(OWNER_RUN_ID);
    exec_ctx
        .subagent_supervisor
        .set_backend(Arc::new(PendingSubagentBackend::default()));
    let runtime = exec_ctx.runtime.clone();
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(SampleDeviceBridge::default());
    let mut allowed = HashSet::new();
    allowed.insert(Permission::Pure);
    allowed.insert(Permission::ReadLocal);
    let spawn_tool = SpawnSubagentTool::new(Policy::default_desktop(), allowed)
        .with_execution_context(exec_ctx.clone());
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry
        .register(DeviceStatusTool::new(bridge))
        .expect("register device status");
    registry
        .register(spawn_tool)
        .expect("register spawn_subagent");
    let mut py_tool = PythonTool::new().with_async_runtime(runtime.clone(), OWNER_RUN_ID);
    py_tool.sync_from_registry(&registry);

    let wheel = TimerWheelService::new(exec_ctx.inbox)
        .with_python_tool(py_tool)
        .with_async_runtime(runtime.clone());

    let mut args = ScheduleToolArgs::new_delay(5, "bg_subagent_launcher");
    args.python_code = Some(
        "child = tools.spawn_subagent(prompt='background research', role='worker', model_tier='compact')\nprint('spawned_child=' + str(child['task_id']))"
            .to_owned(),
    );
    let _rec = wheel
        .schedule(OWNER_RUN_ID, &args, START_MS)
        .expect("schedule subagent launcher");

    let fired = wheel.tick(START_MS + 5_000);
    assert_eq!(fired.len(), 1);

    // Find the parent scheduled Python task and the child Subagent task in `runtime.list_tasks`.
    let all_tasks = runtime.list_tasks();
    let parent_py = all_tasks
        .iter()
        .find(|t| t.tool_name == "python")
        .expect("parent scheduled python task");
    let child_sub = all_tasks
        .iter()
        .find(|t| matches!(t.kind, AsyncTaskKind::Subagent { .. }))
        .expect("child subagent task");
    assert_eq!(
        child_sub.parent(),
        Some(parent_py.task_id),
        "child subagent must link to scheduled Python script's AsyncTaskId"
    );

    // Cancel parent Python task and verify child subagent is immediately cancelled via cascade.
    assert!(runtime.cancel_task(parent_py.task_id.as_str(), START_MS + 6_000));
    let updated_sub = runtime
        .list_tasks()
        .into_iter()
        .find(|t| t.task_id == child_sub.task_id)
        .expect("updated child subagent");
    assert!(matches!(
        updated_sub.state,
        DurableAsyncTaskState::Cancelled { .. }
    ));
}

#[test]
fn test_e2e_scenario_e_background_ram_budget_terminates_runaway_allocation_cleanly() {
    let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(Arc::clone(&orchestrator));
    let runtime = AsyncToolRuntime::new(inbox.clone());

    // Cap background Python heap at 1 MiB.
    let wheel = TimerWheelService::new(inbox)
        .with_async_runtime(runtime.clone())
        .with_background_python_heap_limit_mb(1);

    // 1. Schedule a runaway background job that allocates > 4 MiB in `background_service` budget class.
    let mut runaway_args = ScheduleToolArgs::new_delay(5, "runaway_alloc_job");
    runaway_args.ram_budget_class = Some("background_service".to_owned());
    runaway_args.python_code = Some("big = 'X' * (4 * 1024 * 1024)\nprint(len(big))".to_owned());
    let _runaway = wheel
        .schedule(OWNER_RUN_ID, &runaway_args, START_MS)
        .expect("schedule runaway job");

    // 2. Schedule a well-behaved follow-up job to prove the wheel remains healthy after the OOM abort.
    let mut healthy_args = ScheduleToolArgs::new_delay(10, "healthy_followup_job");
    healthy_args.ram_budget_class = Some("background_service".to_owned());
    healthy_args.python_code = Some("print('healthy_after_oom=ok')".to_owned());
    let _healthy = wheel
        .schedule(OWNER_RUN_ID, &healthy_args, START_MS)
        .expect("schedule healthy follow-up");

    // Fire the runaway job at +5s: it must fail cleanly (`is_error == true`).
    let fired_1 = wheel.tick(START_MS + 5_000);
    assert_eq!(fired_1.len(), 1);
    let tasks_after_1 = runtime.list_tasks();
    assert_eq!(tasks_after_1.len(), 1);
    assert!(matches!(
        tasks_after_1[0].state,
        DurableAsyncTaskState::Completed { is_error: true, .. }
    ));

    // Fire the healthy follow-up job at +10s: it must complete with `is_error == false`.
    let fired_2 = wheel.tick(START_MS + 10_000);
    assert_eq!(fired_2.len(), 1);
    let tasks_after_2 = runtime.list_tasks();
    assert_eq!(tasks_after_2.len(), 2);
    let healthy_rec = tasks_after_2
        .iter()
        .find(|t| t.task_id != tasks_after_1[0].task_id)
        .expect("healthy task record");
    assert!(matches!(
        healthy_rec.state,
        DurableAsyncTaskState::Completed {
            is_error: false,
            ref output_text,
            ..
        } if output_text.contains("healthy_after_oom=ok")
    ));
}

#[test]
fn test_scheduled_payload_roundtrip_wire_encoding() {
    let payload = ScheduledPayload::PythonScript {
        code: "print(42)".to_owned(),
        description: Some("answer_job".to_owned()),
    };
    let wire = payload.to_wire_prompt();
    let decoded = ScheduledPayload::from_wire_prompt(&wire);
    assert_eq!(decoded, payload);
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L109.C.1`: Unified Watermark & Headless Rust Wake-Up Bridge
//! (`scheduled_script_wakeup_plan`, `fire_due_scheduled_tasks`, `fire_due_scheduled_tasks_headless_sync`,
//! and `get_or_init_headless_app`).
#![cfg(test)]

use flm_agent::{DurableTimerRecord, DurableTimerState, ScheduledPayload};
use flm_chat::scripts::{RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunner};
use flm_ffi::{
    api::scripts_wakeups::{
        fire_due_scheduled_tasks, fire_due_scheduled_tasks_headless_sync, init_app_headless,
        scheduled_script_wakeup_plan,
    },
    get_or_init_headless_app,
};

#[tokio::test]
async fn unified_watermark_and_headless_wakeup_fires_both_script_scheduler_and_durable_orchestrator()
 {
    let dir = tempfile::tempdir().expect("tempdir");
    let store_dir = dir.path().to_string_lossy().into_owned();
    let scripts_dir = dir.path().join("scripts");
    std::fs::create_dir_all(&scripts_dir).expect("create scripts dir");
    std::fs::write(scripts_dir.join("wake_job.py"), "print('wake_job_ok')\n")
        .expect("write wake_job.py");

    init_app_headless(store_dir.clone())
        .await
        .expect("init_app_headless");
    let app = get_or_init_headless_app(&store_dir)
        .await
        .expect("get_or_init_headless_app succeeds");
    let scheduler = flm_ffi::api::scripts::scheduler_for(&app).expect("scheduler_for succeeds");

    let now_ms = u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_millis(),
    )
    .expect("unix ms fits in u64");

    // 1. Schedule a Python script in ScriptScheduler (`scheduled_scripts`) due at `now_ms - 500` (already due)
    let due_script = scheduler
        .schedule(
            ScheduleScriptRequest {
                script: RunScriptRequest {
                    root_id: "workspace".to_owned(),
                    rel_path: "wake_job.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec: ScheduleSpec::DelaySeconds { seconds: 0 },
                label: "Due ScriptScheduler job".to_owned(),
            },
            now_ms.saturating_sub(1_000),
        )
        .expect("schedule due script");

    // 2. Schedule a Python task in DurableOrchestrator (`scheduled_tasks`) due at `now_ms - 200` (already due)
    let due_durable_id = "tmr_durable_py_due".to_owned();
    app.durable_orchestrator()
        .lock()
        .expect("lock orchestrator")
        .schedule_timer(DurableTimerRecord {
            timer_id: due_durable_id.clone(),
            owner_run_id: "headless_wakeup_run".to_owned(),
            fire_at_unix_ms: now_ms.saturating_sub(200),
            repeat_interval_ms: None,
            prompt: (ScheduledPayload::PythonScript {
                code: "print('durable_py_ok')".to_owned(),
                description: Some("Due DurableOrchestrator Python job".to_owned()),
            })
            .to_wire_prompt(),
            cancel_condition: flm_agent::TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });

    // 3. Schedule a future task in DurableOrchestrator due at `now_ms + 60_000` to test min(...) watermark
    let future_due_ms = now_ms + 60_000;
    app.durable_orchestrator()
        .lock()
        .expect("lock orchestrator")
        .schedule_timer(DurableTimerRecord {
            timer_id: "tmr_durable_future".to_owned(),
            owner_run_id: "headless_wakeup_run".to_owned(),
            fire_at_unix_ms: future_due_ms,
            repeat_interval_ms: None,
            prompt: (ScheduledPayload::PythonScript {
                code: "print('future_ok')".to_owned(),
                description: Some("Future DurableOrchestrator job".to_owned()),
            })
            .to_wire_prompt(),
            cancel_condition: flm_agent::TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });

    // Verify `scheduled_script_wakeup_plan()` sees all 3 armed tasks across both tables and selects the earliest watermark.
    let plan_before = scheduled_script_wakeup_plan().await.expect("wakeup plan");
    assert_eq!(plan_before.armed_count, 3);
    assert!(plan_before.next_due_at_ms.is_some());
    assert!(plan_before.next_due_at_ms.unwrap() <= now_ms);

    // Fire due tasks via `fire_due_scheduled_tasks()`
    let fired = fire_due_scheduled_tasks()
        .await
        .expect("fire_due_scheduled_tasks");
    assert!(
        fired.contains(&due_script.task_id),
        "expected ScriptScheduler task {} in fired {fired:?}",
        due_script.task_id,
    );
    assert!(
        fired.contains(&due_durable_id),
        "expected DurableOrchestrator task {due_durable_id} in fired {fired:?}",
    );

    // After firing the two due tasks, the remaining watermark must be `future_due_ms`.
    let plan_after = scheduled_script_wakeup_plan()
        .await
        .expect("wakeup plan after");
    assert_eq!(plan_after.armed_count, 1);
    assert_eq!(plan_after.next_due_at_ms, Some(future_due_ms));

    // Also verify the synchronous JNI/headless entrypoint `fire_due_scheduled_tasks_headless_sync` returns `Some(future_due_ms)`.
    let (_fired_sync, plan_sync) =
        fire_due_scheduled_tasks_headless_sync(&store_dir).expect("headless sync call");
    assert_eq!(plan_sync.next_due_at_ms, Some(future_due_ms));
}

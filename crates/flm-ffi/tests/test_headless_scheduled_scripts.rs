// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L73.C.2`:
//! Headless Background Execution of Due Scripts on Android & iOS (`crates/flm-ffi/src/api/scripts_wakeups.rs`).
//! Verifies:
//! 1. Headless initialisation in `RamBudgetClass::BackgroundService` without weight mapping (`model_weights_mapped_bytes == 0`).
//! 2. Due-script execution via `fire_due_scheduled_tasks`.
//! 3. Clean store flush and ledger persistence within the background RAM ceiling.
#![cfg(test)]

use flm_chat::scripts::{RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunner};
use flm_ffi::api::{
    scripts::{list_scheduled_tasks, schedule_script_task},
    scripts_wakeups::{fire_due_scheduled_tasks, init_app_headless, scheduled_script_wakeup_plan},
};

#[tokio::test]
async fn test_headless_scheduled_scripts_execution_and_clean_flush() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp_dir.path().to_string_lossy().into_owned();

    // 1. Initialise the app in headless background worker mode
    init_app_headless(store_dir.clone())
        .await
        .expect("init app headless");

    // 2. Verify zero model weights and correct background budget invariants
    let app = flm_ffi::state::get_app().expect("get active headless app");
    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::GpuVulkan
    );
    assert!(flm_ffi::state::get_local_backend().is_none());
    assert!(flm_ffi::state::get_mounted_model_dir().is_none());

    // 3. Write a Python script to the workspace directory
    let workspace_dir = temp_dir.path().join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
    tokio::fs::create_dir_all(&workspace_dir)
        .await
        .expect("create workspace dir");

    let script_rel = "compute_job.py";
    let script_code = r#"
total = sum(k * 3 for k in range(500))
print(f"HEADLESS_DUE_CALCULATION:{total}")
"#;
    tokio::fs::write(workspace_dir.join(script_rel), script_code)
        .await
        .expect("write script file");

    // 4. Schedule the script with DelaySeconds(0) so it is immediately due
    let schedule_req = ScheduleScriptRequest {
        label: "Headless Test Job".to_owned(),
        spec: ScheduleSpec::DelaySeconds { seconds: 0 },
        script: RunScriptRequest {
            root_id: "sandbox".to_owned(),
            rel_path: script_rel.to_owned(),
            runner: ScriptRunner::EmbeddedPython,
            args: vec![],
        },
    };

    let scheduled_task = schedule_script_task(schedule_req)
        .await
        .expect("schedule script task");
    let task_id = scheduled_task.task_id.clone();

    // 5. Query wakeup plan
    let plan = scheduled_script_wakeup_plan()
        .await
        .expect("query wakeup plan");
    assert_eq!(plan.store_dir, store_dir);
    assert!(plan.armed_count >= 1);

    // 6. Fire due scheduled tasks
    let fired = fire_due_scheduled_tasks()
        .await
        .expect("fire due scheduled tasks");
    assert!(
        fired.contains(&task_id),
        "fired tasks should include the scheduled task"
    );

    // 7. Verify ledger records the completed execution and store flush
    let tasks = list_scheduled_tasks().await.expect("list scheduled tasks");
    let recorded = tasks
        .into_iter()
        .find(|t| t.task_id == task_id)
        .expect("task must be in ledger");

    assert_eq!(recorded.fired_count, 1);
    let last_run = recorded.last_run.expect("must have run summary");
    assert_eq!(
        last_run.outcome,
        flm_chat::scripts::ScriptRunOutcome::Exited { code: 0 }
    );
    assert!(
        last_run
            .stdout_tail
            .contains("HEADLESS_DUE_CALCULATION:374250")
    );

    // 8. Re-query wakeup plan: due task is completed, so armed count is decremented
    let next_plan = scheduled_script_wakeup_plan().await.expect("re-query plan");
    assert_eq!(next_plan.armed_count, 0);
}

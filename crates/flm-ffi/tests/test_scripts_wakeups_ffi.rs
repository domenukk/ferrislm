// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for the OS wake-up FFI entrypoints.
//!
//! Verifies:
//! - Uninitialized app returns a typed error.
//! - The plan reports the store dir, armed count, and earliest armed instant.
//! - `fire_due_scheduled_tasks` runs an overdue task and re-plans to nothing.
#![cfg(test)]

use std::error::Error;

use flm_chat::{
    scripts::{
        EXIT_CODE_SUCCESS, RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunOutcome,
        ScriptRunner,
    },
    workspace::{SANDBOX_WORKSPACE_ROOT_ID, WorkspaceService},
};
use flm_ffi::{
    api::{
        app::init_app,
        dto::AppConfig,
        scripts::{list_scheduled_tasks, schedule_script_task, start_script_scheduler},
        scripts_wakeups::{fire_due_scheduled_tasks, scheduled_script_wakeup_plan},
    },
    reset_app,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const SCRIPT_NAME: &str = "wakeup_hello.py";
const SCRIPT_SOURCE: &str = "print(\"wakeup hello\")\n";
const ONE_DAY_SECS: u64 = 86_400;
const ONE_HOUR_SECS: u64 = 3_600;
/// Delay that is already in the past by the time the wake-up fires.
const IMMEDIATE_SECS: u64 = 0;
const LEDGER_POLL_ATTEMPTS: u32 = 50;
const LEDGER_POLL_INTERVAL_MS: u64 = 100;

fn create_test_config(temp_dir: &tempfile::TempDir) -> Result<AppConfig, Box<dyn Error>> {
    let store_dir = temp_dir
        .path()
        .to_str()
        .ok_or("temp dir is not valid UTF-8")?
        .to_owned();
    Ok(AppConfig {
        store_dir,
        models_dir: None,
        max_conversations: Some(50),
        snapshot_interval_turns: Some(5),
        default_preset: Some("assistant".to_owned()),
        max_turn_tokens: Some(2048),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    })
}

fn write_script(temp_dir: &tempfile::TempDir) -> Result<(), Box<dyn Error>> {
    let service = WorkspaceService::for_store_dir(temp_dir.path())?;
    std::fs::write(service.sandbox_root().join(SCRIPT_NAME), SCRIPT_SOURCE)?;
    Ok(())
}

fn schedule_request(seconds: u64, label: &str) -> ScheduleScriptRequest {
    ScheduleScriptRequest {
        script: RunScriptRequest {
            root_id: SANDBOX_WORKSPACE_ROOT_ID.to_owned(),
            rel_path: SCRIPT_NAME.to_owned(),
            runner: ScriptRunner::EmbeddedPython,
            args: Vec::new(),
        },
        spec: ScheduleSpec::DelaySeconds { seconds },
        label: label.to_owned(),
    }
}

#[tokio::test]
async fn wakeup_api_requires_initialized_app() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let plan = scheduled_script_wakeup_plan().await;
    assert!(plan.is_err(), "expected uninitialized error, got {plan:?}");
    let fired = fire_due_scheduled_tasks().await;
    assert!(
        fired.is_err(),
        "expected uninitialized error, got {fired:?}"
    );
    Ok(())
}

#[tokio::test]
async fn plan_reports_store_dir_and_earliest_armed_instant() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    write_script(&temp_dir)?;
    let cfg = create_test_config(&temp_dir)?;
    let expected_store_dir = cfg.store_dir.clone();
    init_app(cfg).await?;
    start_script_scheduler().await?;

    let empty = scheduled_script_wakeup_plan().await?;
    assert_eq!(empty.store_dir, expected_store_dir);
    assert_eq!(empty.next_due_at_ms, None);
    assert_eq!(empty.armed_count, 0);

    let later = schedule_script_task(schedule_request(ONE_DAY_SECS, "daily")).await?;
    let sooner = schedule_script_task(schedule_request(ONE_HOUR_SECS, "hourly")).await?;

    let plan = scheduled_script_wakeup_plan().await?;
    assert_eq!(plan.armed_count, 2);
    assert_eq!(plan.next_due_at_ms, Some(sooner.fire_at_unix_ms));
    assert!(sooner.fire_at_unix_ms < later.fire_at_unix_ms);
    assert!(plan.now_ms >= sooner.created_at_ms, "plan: {plan:?}");
    assert!(
        plan.next_due_at_ms.is_some_and(|due| due > plan.now_ms),
        "next due must lie in the future: {plan:?}"
    );
    reset_app();
    Ok(())
}

#[tokio::test]
async fn fire_due_runs_overdue_task_and_replans() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    write_script(&temp_dir)?;
    init_app(create_test_config(&temp_dir)?).await?;
    start_script_scheduler().await?;

    let task = schedule_script_task(schedule_request(IMMEDIATE_SECS, "now")).await?;
    // Ensure wall-clock has moved past the fire instant before firing.
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;

    let fired = fire_due_scheduled_tasks().await?;
    // The in-process ticker shares the same scheduler and may have fired the task first;
    // either way exactly this task must end up with a recorded successful run.
    assert!(
        fired.is_empty() || fired == vec![task.task_id.clone()],
        "unexpected fired set: {fired:?}"
    );

    let mut last_run = None;
    for _attempt in 0..LEDGER_POLL_ATTEMPTS {
        let listed = list_scheduled_tasks().await?;
        last_run = listed
            .iter()
            .find(|t| t.task_id == task.task_id)
            .and_then(|t| t.last_run.clone());
        if last_run.is_some() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(LEDGER_POLL_INTERVAL_MS)).await;
    }
    let last_run = last_run.ok_or("fired task has no recorded run")?;
    assert_eq!(
        last_run.outcome,
        ScriptRunOutcome::Exited {
            code: EXIT_CODE_SUCCESS
        },
        "run: {last_run:?}"
    );

    let plan = scheduled_script_wakeup_plan().await?;
    assert_eq!(
        plan.armed_count, 0,
        "one-shot task must not re-arm: {plan:?}"
    );
    assert_eq!(plan.next_due_at_ms, None);

    let again = fire_due_scheduled_tasks().await?;
    assert!(again.is_empty(), "nothing due on second fire: {again:?}");
    reset_app();
    Ok(())
}

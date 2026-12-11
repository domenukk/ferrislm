// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for the FFI script execution and scheduling entrypoints.
//!
//! Verifies:
//! - Uninitialized app returns a typed error.
//! - Runtime runner capability detection.
//! - Schedule / list / run-now / cancel / remove round trip through the FFI boundary.
//! - Scheduled tasks survive an `init_app` restart against the same store directory.
#![cfg(test)]

use std::error::Error;

use flm_chat::{
    scripts::{
        EXIT_CODE_SUCCESS, RunScriptRequest, SCHEDULED_SCRIPTS_LEDGER_FILE, ScheduleScriptRequest,
        ScheduleSpec, ScheduledTaskState, ScriptRunOutcome, ScriptRunner,
    },
    workspace::{SANDBOX_WORKSPACE_ROOT_ID, WorkspaceService},
};
use flm_ffi::{
    api::{
        app::init_app,
        dto::AppConfig,
        scripts::{
            cancel_scheduled_task, list_scheduled_tasks, remove_scheduled_task,
            run_scheduled_task_now, schedule_script_task, script_runner_capabilities,
            start_script_scheduler,
        },
    },
    reset_app,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const ROOT_ID: &str = SANDBOX_WORKSPACE_ROOT_ID;
const SCRIPT_NAME: &str = "ffi_hello.py";
const SCRIPT_MARKER: &str = "ffi hello";
const SCRIPT_SOURCE: &str = "print(\"ffi hello\")\n";
const ONE_DAY_SECS: u64 = 86_400;

fn create_test_config(temp_dir: &tempfile::TempDir) -> AppConfig {
    AppConfig {
        store_dir: temp_dir.path().to_string_lossy().to_string(),
        models_dir: None,
        max_conversations: Some(50),
        snapshot_interval_turns: Some(5),
        default_preset: Some("assistant".to_owned()),
        max_turn_tokens: Some(2048),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    }
}

fn write_script(temp_dir: &tempfile::TempDir) -> Result<(), Box<dyn Error>> {
    let service = WorkspaceService::for_store_dir(temp_dir.path())?;
    std::fs::write(service.sandbox_root().join(SCRIPT_NAME), SCRIPT_SOURCE)?;
    Ok(())
}

fn schedule_request(seconds: u64, label: &str) -> ScheduleScriptRequest {
    ScheduleScriptRequest {
        script: RunScriptRequest {
            root_id: ROOT_ID.to_owned(),
            rel_path: SCRIPT_NAME.to_owned(),
            runner: ScriptRunner::EmbeddedPython,
            args: Vec::new(),
        },
        spec: ScheduleSpec::DelaySeconds { seconds },
        label: label.to_owned(),
    }
}

#[tokio::test]
async fn test_scripts_api_requires_initialized_app() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let caps = script_runner_capabilities().await;
    assert!(caps.is_err(), "expected uninitialized error, got {caps:?}");
    let listed = list_scheduled_tasks().await;
    assert!(
        listed.is_err(),
        "expected uninitialized error, got {listed:?}"
    );
    Ok(())
}

#[tokio::test]
async fn test_capabilities_are_detected_at_runtime() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    init_app(create_test_config(&temp_dir)).await?;

    let caps = script_runner_capabilities().await?;
    assert!(caps.embedded_python, "caps: {caps:?}");
    assert_eq!(caps.embedded_python_reason, None);
    match &caps.system_python {
        Some(path) => {
            assert!(std::path::Path::new(path).is_file(), "python path: {path}");
            assert_eq!(caps.system_python_reason, None);
        }
        None => assert!(caps.system_python_reason.is_some(), "caps: {caps:?}"),
    }
    assert_eq!(caps.system_shell, caps.system_shell_reason.is_none());
    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_schedule_list_run_now_cancel_remove_roundtrip() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    write_script(&temp_dir)?;
    init_app(create_test_config(&temp_dir)).await?;
    start_script_scheduler().await?;

    let task = schedule_script_task(schedule_request(ONE_DAY_SECS, "daily")).await?;
    assert_eq!(task.state, ScheduledTaskState::Armed);
    assert_eq!(task.label, "daily");

    let listed = list_scheduled_tasks().await?;
    assert!(
        listed.iter().any(|t| t.task_id == task.task_id),
        "{listed:?}"
    );

    let summary = run_scheduled_task_now(task.task_id.clone()).await?;
    assert_eq!(
        summary.outcome,
        ScriptRunOutcome::Exited {
            code: EXIT_CODE_SUCCESS
        }
    );
    assert!(summary.stdout_tail.contains(SCRIPT_MARKER), "{summary:?}");

    let after_run = list_scheduled_tasks().await?;
    let recorded = after_run
        .iter()
        .find(|t| t.task_id == task.task_id)
        .ok_or("task missing after run")?;
    assert!(recorded.last_run.is_some());
    assert_eq!(recorded.state, ScheduledTaskState::Armed);

    assert!(cancel_scheduled_task(task.task_id.clone()).await?);
    assert!(!cancel_scheduled_task(task.task_id.clone()).await?);
    let cancelled = list_scheduled_tasks().await?;
    assert!(matches!(
        cancelled
            .iter()
            .find(|t| t.task_id == task.task_id)
            .map(|t| &t.state),
        Some(ScheduledTaskState::Disarmed { .. })
    ));

    let removed = remove_scheduled_task(task.task_id.clone()).await?;
    assert_eq!(removed.task_id, task.task_id);
    assert_eq!(list_scheduled_tasks().await?.len(), 0);

    let unknown = cancel_scheduled_task("sst_does_not_exist".to_owned()).await;
    assert!(unknown.is_err(), "expected typed error, got {unknown:?}");

    let bad_cron = schedule_script_task(ScheduleScriptRequest {
        spec: ScheduleSpec::Cron {
            expr: "99 99 * * *".to_owned(),
        },
        ..schedule_request(0, "bad cron")
    })
    .await;
    assert!(bad_cron.is_err(), "expected typed error, got {bad_cron:?}");
    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_scheduled_task_survives_init_app_restart() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    write_script(&temp_dir)?;

    init_app(create_test_config(&temp_dir)).await?;
    let task = schedule_script_task(schedule_request(ONE_DAY_SECS, "survives restart")).await?;
    assert!(
        temp_dir
            .path()
            .join(SCHEDULED_SCRIPTS_LEDGER_FILE)
            .is_file()
    );

    // Simulated process restart: tear down global app state and re-initialize on the same dir.
    reset_app();
    init_app(create_test_config(&temp_dir)).await?;
    let listed = list_scheduled_tasks().await?;
    let restored = listed
        .iter()
        .find(|t| t.task_id == task.task_id)
        .ok_or("task missing after restart")?;
    assert_eq!(restored.state, ScheduledTaskState::Armed);
    assert_eq!(restored.fire_at_unix_ms, task.fire_at_unix_ms);
    assert_eq!(restored.script, task.script);
    reset_app();
    Ok(())
}

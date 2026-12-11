// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L80.J.2`: cancelling an active script run over FFI (`cancel_script_run`)
//! kills the child process in `< 100 ms` and emits a cancelled outcome.
#![cfg(test)]

use std::{
    error::Error,
    time::{Duration, Instant},
};

use flm_chat::{
    scripts::{
        RunScriptRequest, SCRIPT_CANCELLED_OUTCOME_REASON, SCRIPT_CANCELLED_STDERR_LINE,
        ScriptRunEvent, ScriptRunOutcome, ScriptRunner, collect_run_summary, spawn_script_run,
    },
    workspace::{SANDBOX_WORKSPACE_ROOT_ID, WorkspaceService},
};
use flm_ffi::{
    api::{
        app::init_app,
        dto::AppConfig,
        scripts::{cancel_script_run, script_runner_capabilities},
    },
    reset_app,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const ROOT_ID: &str = SANDBOX_WORKSPACE_ROOT_ID;
const LONG_RUNNING_SHELL_SCRIPT: &str = "long_sleep.sh";
const LONG_RUNNING_SHELL_SOURCE: &str = "#!/bin/sh\nexec sleep 60\n";
const LONG_RUNNING_PYTHON_SCRIPT: &str = "long_sleep.py";
const LONG_RUNNING_PYTHON_SOURCE: &str = "import time\ntime.sleep(60)\n";
const MAX_CANCEL_LATENCY_MS: u128 = 100;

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

#[tokio::test]
async fn test_cancel_script_run_kills_child_within_100ms_and_emits_cancelled_outcome()
-> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let service = WorkspaceService::for_store_dir(temp_dir.path())?;
    init_app(create_test_config(&temp_dir)).await?;
    let caps = script_runner_capabilities().await?;

    let (script_name, script_source, runner) = if caps.system_shell {
        (
            LONG_RUNNING_SHELL_SCRIPT,
            LONG_RUNNING_SHELL_SOURCE,
            ScriptRunner::SystemShell,
        )
    } else if caps.system_python.is_some() {
        (
            LONG_RUNNING_PYTHON_SCRIPT,
            LONG_RUNNING_PYTHON_SOURCE,
            ScriptRunner::SystemPython,
        )
    } else {
        panic!("either system_shell or system_python must be available on test host: {caps:?}");
    };

    let script_path = service.sandbox_root().join(script_name);
    std::fs::write(&script_path, script_source)?;

    let app = flm_ffi::get_app()?;
    let req = RunScriptRequest {
        root_id: ROOT_ID.to_owned(),
        rel_path: script_name.to_owned(),
        runner,
        args: Vec::new(),
    };

    let mut rx = spawn_script_run((*app).clone(), req);

    // Wait for the child process to report Started before issuing cancel_script_run.
    let first_event = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .map_err(|_unused| "timed out waiting for ScriptRunEvent::Started")?
        .ok_or("script event stream closed before Started")?;
    assert!(
        matches!(first_event, ScriptRunEvent::Started { .. }),
        "expected Started event first, got {first_event:?}"
    );

    let cancel_started = Instant::now();
    let signalled = cancel_script_run().await?;
    assert!(
        signalled,
        "cancel_script_run must signal the active script run"
    );

    let summary = tokio::time::timeout(Duration::from_secs(2), collect_run_summary(rx))
        .await
        .map_err(|_unused| "script run did not terminate after cancel_script_run")?;
    let cancel_elapsed = cancel_started.elapsed();

    assert!(
        cancel_elapsed.as_millis() < MAX_CANCEL_LATENCY_MS,
        "cancel_script_run must kill child and finish stream in < {MAX_CANCEL_LATENCY_MS} ms, took {} ms",
        cancel_elapsed.as_millis()
    );
    assert_eq!(
        summary.outcome,
        ScriptRunOutcome::Failed {
            reason: SCRIPT_CANCELLED_OUTCOME_REASON.to_owned(),
        },
        "cancelled script run must produce Failed {{ reason: {:?} }} outcome, got {:?}",
        SCRIPT_CANCELLED_OUTCOME_REASON,
        summary.outcome
    );
    assert!(
        summary.stderr_tail.contains(SCRIPT_CANCELLED_STDERR_LINE),
        "stderr_tail must record cancellation diagnostic '{}', got {:?}",
        SCRIPT_CANCELLED_STDERR_LINE,
        summary.stderr_tail
    );

    reset_app();
    Ok(())
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L109.D.1`: Desktop Background Daemon Ticker (`flm serve` / `flm tasks tick`)
//! and `systemd` / `launchd` service unit generation.
#![cfg(test)]

use flm_agent::{DurableTimerRecord, DurableTimerState, ScheduledPayload};
use flm_chat::{
    HeadlessBackgroundWorker,
    scripts::{
        RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScheduledTaskState, ScriptRunner,
        ScriptScheduler,
    },
};
use flm_cli::cmd::{generate_desktop_daemon_service_unit, run_daemon_scheduled_script_tick};

#[tokio::test]
async fn daemon_scheduled_script_tick_fires_both_script_scheduler_and_durable_orchestrator_when_window_closed()
 {
    let dir = tempfile::tempdir().expect("tempdir");
    let scripts_dir = dir.path().join("scripts");
    std::fs::create_dir_all(&scripts_dir).expect("create scripts dir");
    std::fs::write(
        scripts_dir.join("daemon_job.py"),
        "print('daemon_tick_ok')\n",
    )
    .expect("write daemon_job.py");

    let now_ms = u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_millis(),
    )
    .expect("millis fit u64");

    let script_task_id = {
        let worker = Box::pin(HeadlessBackgroundWorker::open(
            dir.path(),
            flm_config::FlmConfig::default(),
        ))
        .await
        .expect("open worker");
        let scheduler = ScriptScheduler::open(dir.path()).expect("open scheduler");
        let rec = scheduler
            .schedule(
                ScheduleScriptRequest {
                    script: RunScriptRequest {
                        root_id: "workspace".to_owned(),
                        rel_path: "daemon_job.py".to_owned(),
                        runner: ScriptRunner::EmbeddedPython,
                        args: Vec::new(),
                    },
                    spec: ScheduleSpec::DelaySeconds { seconds: 0 },
                    label: "Desktop daemon scheduled script".to_owned(),
                },
                now_ms.saturating_sub(2_000),
            )
            .expect("schedule script");
        worker
            .app()
            .durable_orchestrator()
            .lock()
            .expect("lock orchestrator")
            .schedule_timer(DurableTimerRecord {
                timer_id: "tmr_desktop_daemon_py".to_owned(),
                owner_run_id: "desktop_daemon_test_run".to_owned(),
                fire_at_unix_ms: now_ms.saturating_sub(500),
                repeat_interval_ms: None,
                prompt: (ScheduledPayload::PythonScript {
                    code: "print('durable_daemon_ok')".to_owned(),
                    description: Some("Desktop daemon durable python".to_owned()),
                })
                .to_wire_prompt(),
                cancel_condition: flm_agent::TimerCancelCondition::Never,
                notify_user_os: false,
                state: DurableTimerState::Armed,
            });
        worker
            .app()
            .commit_durable_ledger()
            .expect("commit durable ledger");
        rec.task_id
    };

    // Simulate the Flutter desktop window being closed and `flm serve` / `flm tasks tick` running in the background.
    let fired = Box::pin(run_daemon_scheduled_script_tick(dir.path()))
        .await
        .expect("run_daemon_scheduled_script_tick");
    assert!(fired.contains(&script_task_id));
    assert!(fired.contains(&"tmr_desktop_daemon_py".to_owned()));

    let _worker = Box::pin(HeadlessBackgroundWorker::open(
        dir.path(),
        flm_config::FlmConfig::default(),
    ))
    .await
    .expect("reopen worker");
    let scheduler = ScriptScheduler::open(dir.path()).expect("open scheduler");
    let completed = scheduler
        .list()
        .into_iter()
        .find(|t| t.task_id == script_task_id)
        .expect("completed script record");
    assert!(matches!(completed.state, ScheduledTaskState::Fired { .. }));
}

#[test]
fn desktop_daemon_service_unit_generates_systemd_and_launchd_templates() {
    let bin = std::path::Path::new("/usr/local/bin/flm");
    let store = std::path::Path::new("var/lib/ferrislm");

    let systemd_unit = generate_desktop_daemon_service_unit("linux", bin, store);
    assert!(systemd_unit.contains("[Unit]"));
    assert!(
        systemd_unit
            .contains("ExecStart=/usr/local/bin/flm tasks --store-dir var/lib/ferrislm tick")
    );
    assert!(systemd_unit.contains("WantedBy=default.target"));

    let launchd_plist = generate_desktop_daemon_service_unit("macos", bin, store);
    assert!(launchd_plist.contains("<string>com.ferrislm.daemon</string>"));
    assert!(launchd_plist.contains("<string>/usr/local/bin/flm</string>"));
    assert!(launchd_plist.contains("<string>var/lib/ferrislm</string>"));
}

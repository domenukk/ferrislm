// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L73.D.3`: Instant User Cancel, Stop, Pause, & Unregister Controls
//! in `ChatApp`.
//!
//! Verifies:
//! 1. `cancel_task` and `cancel_all_tasks` stop background tasks and cascade to child subagents.
//! 2. `cancel_subagent` and `cancel_all_subagents` cancel subagents with `CancelledByUser`.
//! 3. `set_scheduled_task_enabled`, `unregister_scheduled_task`, and `unregister_all_scheduled_tasks`
//!    update `TimerWheelService` and `RedbDurableLedgerStore` (`TABLE_SCHEDULED_TIMERS`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{ScheduleToolArgs, SubagentOutcomeStatus, TimerId};
use flm_chat::{
    ChatApp, HeadlessNoopBackend,
    app_mount::ChatConfig,
    ledger_store::RedbDurableLedgerStore,
    scripts::{
        RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunner, ScriptScheduler,
    },
};

const TEST_NOW_MS: u64 = 1_710_000_000_000;

#[tokio::test]
async fn test_cancel_task_subagent_and_unregister_scheduled_controls() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp");

    let tools_reg = app.tools();
    let ctx = tools_reg.execution_context();

    // 1. Test `cancel_subagent` and `cancel_all_subagents`.
    let (sub_a, tok_a, _id_a, _ring_a) = ctx.subagent_supervisor.spawn_subagent_compact(
        "run_main",
        "worker_a",
        "edge0-8b",
        TEST_NOW_MS,
    );
    let (_sub_b, tok_b, _id_b, _ring_b) = ctx.subagent_supervisor.spawn_subagent_compact(
        "run_main",
        "worker_b",
        "edge0-8b",
        TEST_NOW_MS,
    );
    let (_sub_c, tok_c, _id_c, _ring_c) = ctx.subagent_supervisor.spawn_subagent_compact(
        "run_main",
        "worker_c",
        "edge0-8b",
        TEST_NOW_MS,
    );

    let cancelled_a = app.cancel_subagent(sub_a).expect("cancel_subagent(sub_a)");
    assert!(cancelled_a);
    assert!(tok_a.is_cancelled());
    assert!(!tok_b.is_cancelled());
    assert_eq!(
        ctx.subagent_supervisor.run_status(sub_a.as_str()),
        Some(SubagentOutcomeStatus::CancelledByUser)
    );

    let cancelled_remaining = app.cancel_all_subagents().expect("cancel_all_subagents");
    assert_eq!(cancelled_remaining, 2);
    assert!(tok_b.is_cancelled());
    assert!(tok_c.is_cancelled());

    // 2. Test `cancel_task` cascading to child subagents and `cancel_all_tasks`.
    let (task_1, task_1_tok) = ctx.runtime.register_background_task_record(
        "run_main",
        "python",
        r#"{"description":"parent script"}"#.to_owned(),
        TEST_NOW_MS,
    );
    let (child_sub, child_sub_tok, _id_cs, _ring_cs) = ctx
        .subagent_supervisor
        .spawn_subagent_compact("run_main", "nested_worker", "edge0-8b", TEST_NOW_MS);
    ctx.subagent_supervisor
        .set_parent_task_id(child_sub.as_str(), task_1);

    let cancelled_t1 = app.cancel_task(task_1).expect("cancel_task(task_1)");
    assert!(cancelled_t1);
    assert!(task_1_tok.is_cancelled());
    assert!(
        child_sub_tok.is_cancelled(),
        "cancelling parent task must cascade to child subagent"
    );

    let (_task_2, task_2_tok) = ctx.runtime.register_background_task_record(
        "run_main",
        "shell",
        r#"{"command":"sleep 30"}"#.to_owned(),
        TEST_NOW_MS,
    );
    let cancelled_all_tasks = app.cancel_all_tasks().expect("cancel_all_tasks");
    assert_eq!(cancelled_all_tasks, 1);
    assert!(task_2_tok.is_cancelled());

    // 3. Test `set_scheduled_task_enabled`, `unregister_scheduled_task`, and `unregister_all_scheduled_tasks`.
    let sched_args = ScheduleToolArgs {
        delay_seconds: Some(120),
        prompt: "Periodic check".to_owned(),
        python_code: Some("print('tick')".to_owned()),
        ..ScheduleToolArgs::default()
    };
    let wheel_rec = ctx
        .timer_wheel
        .schedule("run_main", &sched_args, TEST_NOW_MS)
        .expect("schedule wheel timer");
    let wheel_tid = TimerId::parse(&wheel_rec.timer_id).expect("parse TimerId");

    // Pause the timer
    let paused = app
        .set_scheduled_task_enabled(wheel_tid, false)
        .expect("pause timer");
    assert!(paused);
    let snap_paused = app.activity_snapshot();
    let paused_summary = snap_paused
        .timers
        .iter()
        .find(|t| t.timer_id == wheel_tid)
        .expect("wheel_tid present");
    assert!(!paused_summary.enabled);

    // Resume the timer
    let resumed = app
        .set_scheduled_task_enabled(wheel_tid, true)
        .expect("resume timer");
    assert!(resumed);
    let snap_resumed = app.activity_snapshot();
    let resumed_summary = snap_resumed
        .timers
        .iter()
        .find(|t| t.timer_id == wheel_tid)
        .expect("wheel_tid present");
    assert!(resumed_summary.enabled);

    // Also persist a scheduled script in `TABLE_SCHEDULED_TIMERS` via `ScriptScheduler`.
    let scheduler = ScriptScheduler::open(app.store_dir()).expect("open ScriptScheduler");
    let _persisted_task = scheduler
        .schedule(
            ScheduleScriptRequest {
                script: RunScriptRequest {
                    root_id: "root_ws".to_owned(),
                    rel_path: "check.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec: ScheduleSpec::DelaySeconds { seconds: 300 },
                label: "Persisted check".to_owned(),
            },
            TEST_NOW_MS,
        )
        .expect("schedule persisted script");

    let snap_with_both = app.activity_snapshot();
    assert_eq!(snap_with_both.timers.len(), 2);

    // Unregister the first timer (`wheel_tid`)
    let unregistered_one = app
        .unregister_scheduled_task(wheel_tid)
        .expect("unregister wheel_tid");
    assert!(unregistered_one);
    assert_eq!(app.activity_snapshot().timers.len(), 1);

    // Unregister all remaining scheduled tasks and verify `TABLE_SCHEDULED_TIMERS` is empty.
    let unregistered_rest = app
        .unregister_all_scheduled_tasks()
        .expect("unregister_all_scheduled_tasks");
    assert_eq!(unregistered_rest, 1);
    assert!(app.activity_snapshot().timers.is_empty());

    let ledger = RedbDurableLedgerStore::open_in_dir(app.store_dir()).expect("open redb ledger");
    let remaining_records = ledger
        .load_scheduled_scripts()
        .expect("load_scheduled_scripts");
    assert!(
        remaining_records.is_empty(),
        "TABLE_SCHEDULED_TIMERS must be empty after unregister_all_scheduled_tasks"
    );
}

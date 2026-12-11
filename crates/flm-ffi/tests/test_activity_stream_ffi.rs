// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L72.E.3`: FFI `AgentActivitySnapshot` stream (`poll_activity_snapshot_json`)
//! and one-click handle cancellation (`cancel_activity_handle`).
#![cfg(test)]

use flm_agent::tools::schedule::{ScheduleToolArgs, WakePolicy};
use flm_ffi::api::app::{
    cancel_activity_handle, ffi_async_execution_context, poll_activity_snapshot_json,
};

#[tokio::test]
async fn test_activity_snapshot_ffi_polling_and_one_click_cancel_actions() {
    let ctx = ffi_async_execution_context();
    let now_ms = 1_700_000_000_000_u64;

    // 1. Register a running background task + subagent, a timer, a goal, and a parked turn
    let (task_id, sub_id, _tok, _prompt) = ctx.spawn_subagent("auditor", "edge0-8b", 6, now_ms);
    let timer_rec = ctx
        .timer_wheel
        .schedule(
            ctx.run_id.clone(),
            &ScheduleToolArgs {
                delay_seconds: Some(120),
                fire_at_iso: None,
                interval_seconds: None,
                cron_expr: None,
                max_iterations: Some(1),
                prompt: "Check build".to_owned(),
                cancel_condition: None,
                notify_user_os: false,
                ..Default::default()
            },
            now_ms,
        )
        .expect("schedule timer");
    let _goal = ctx.start_persistent_goal(
        "goal_ffi_test",
        "Verify FFI activity snapshot and cancellation",
        4,
        now_ms,
    );
    let pending_handles = flm_agent::tools::schedule::NonEmptyVec::new(vec![
        flm_agent::durable::AsyncHandle::Task(task_id),
        flm_agent::durable::AsyncHandle::Subagent(sub_id),
    ])
    .expect("non-empty pending handles");
    ctx.inbox
        .set_idle_awaiting(flm_agent::inbox::IdleAwaitingInbox {
            run_id: ctx.run_id.clone(),
            pending_handles,
            pending_task_ids: vec![task_id],
            armed_timer_ids: Vec::new(),
            wake_policy: WakePolicy::Any,
            next_check_in_at_ms: now_ms + 60_000,
            radix_kv_snapshot_id: None,
            entered_idle_at_ms: now_ms,
        });

    // 2. Poll the activity snapshot over FFI JSON
    let json_str = poll_activity_snapshot_json().expect("poll_activity_snapshot_json");
    let parsed: serde_json::Value =
        serde_json::from_str(&json_str).expect("valid AgentActivitySnapshot JSON");

    let tasks = parsed["tasks"].as_array().expect("tasks array");
    assert!(
        tasks
            .iter()
            .any(|t| t["task_id"] == task_id.as_str() || t["handle"] == task_id.as_str()),
        "tasks array must include spawned task {task_id}: {json_str}"
    );
    let subagents = parsed["subagents"].as_array().expect("subagents array");
    assert!(
        subagents
            .iter()
            .any(|s| s["run_id"] == sub_id.as_str() || s["subagent_run_id"] == sub_id.as_str()),
        "subagents array must include spawned subagent {sub_id}: {json_str}"
    );
    let timers = parsed["timers"].as_array().expect("timers array");
    assert!(
        timers.iter().any(|t| t["timer_id"] == timer_rec.timer_id),
        "timers array must include armed timer {}: {json_str}",
        timer_rec.timer_id
    );
    let goals = parsed["goals"].as_array().expect("goals array");
    assert!(
        goals.iter().any(|g| g["goal_id"] == "goal_ffi_test"),
        "goals array must include goal_ffi_test: {json_str}"
    );
    assert!(
        parsed["parked"].is_object(),
        "parked turn must be present before unpark: {json_str}"
    );

    // 3. First verify explicit one-click Unpark ("parked") over FFI returns true and clears parked state
    assert!(
        cancel_activity_handle("parked".to_owned()).expect("unpark turn over FFI"),
        "clearing parked turn must return true"
    );
    let after_unpark_json = poll_activity_snapshot_json().expect("poll after unpark");
    let after_unpark: serde_json::Value =
        serde_json::from_str(&after_unpark_json).expect("valid JSON after unpark");
    assert!(
        after_unpark["parked"].is_null(),
        "parked turn must be null after cancel_activity_handle('parked'): {after_unpark_json}"
    );

    // 4. Re-park on [task_id, sub_id] and verify cancelling task, subagent, and timer over FFI succeeds
    // and automatically wakes the parked turn!
    let repark_handles = flm_agent::tools::schedule::NonEmptyVec::new(vec![
        flm_agent::durable::AsyncHandle::Task(task_id),
        flm_agent::durable::AsyncHandle::Subagent(sub_id),
    ])
    .expect("non-empty repark handles");
    ctx.inbox
        .set_idle_awaiting(flm_agent::inbox::IdleAwaitingInbox {
            run_id: ctx.run_id.clone(),
            pending_handles: repark_handles,
            pending_task_ids: vec![task_id],
            armed_timer_ids: Vec::new(),
            wake_policy: WakePolicy::Any,
            next_check_in_at_ms: now_ms + 60_000,
            radix_kv_snapshot_id: None,
            entered_idle_at_ms: now_ms,
        });
    assert!(
        cancel_activity_handle(task_id.to_string()).expect("cancel task over FFI"),
        "cancelling running task must return true"
    );
    assert!(
        cancel_activity_handle(sub_id.to_string()).expect("cancel subagent over FFI"),
        "stopping active subagent must return true"
    );
    assert!(
        cancel_activity_handle(timer_rec.timer_id).expect("cancel timer over FFI"),
        "unregistering armed timer must return true"
    );

    // 5. Re-poll snapshot and verify parked turn was automatically woken by handle cancellation
    let updated_json = poll_activity_snapshot_json().expect("poll updated snapshot");
    let updated: serde_json::Value =
        serde_json::from_str(&updated_json).expect("valid updated JSON");
    assert!(
        updated["parked"].is_null(),
        "parked turn must be null after awaited handle cancellation: {updated_json}"
    );
}

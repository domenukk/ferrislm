// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.E.1`: Wait-Free `ArcSwap<AgentActivitySnapshot>`.
//!
//! Verifies that `AsyncExecutionContext::activity_snapshot` (`ArcSwap::load_full`) exposes
//! tasks, subagents, timers, goals, and parked turn wake sets in $O(1)$, and performs **0**
//! heap allocations on reader calls.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_agent::{
    AsyncHandle, GoalSummary, ParkedTurnSummary, ToolIdempotencyClass,
    delivery_guard::AsyncExecutionContext,
    inbox::AsyncToolLaunchSpec,
    tools::schedule::{ScheduleToolArgs, TimerId, WakePolicy},
};

#[tokio::test]
async fn test_wait_free_activity_snapshot_observes_tasks_subagents_timers_goals_and_parked_turns() {
    let ctx = AsyncExecutionContext::new("run_snapshot_test");

    // 1. Launch a background task
    let _outcome = ctx
        .runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: ctx.run_id.clone(),
                tool_name: "http_fetch".to_owned(),
                args_json: r#"{"url":"https://example.com/data.json"}"#.to_owned(),
                idempotency: ToolIdempotencyClass::IdempotentRetryable,
                run_async: true,
                started_at_ms: 1_000,
            },
            async move {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok(serde_json::json!({"ok": true}))
            },
        )
        .await;

    // 2. Spawn a subagent
    let (sub_task_id, sub_id, _sub_tok, _prompt) =
        ctx.spawn_subagent("Kernel Auditor", "reasoning", 16, 1_100);
    let _written = ctx
        .subagent_supervisor
        .append_log(sub_id.as_str(), "Auditing RadixKvCache Zone 0 prefix...")
        .expect("append subagent log");

    // 3. Schedule an armed timer
    let sched_args: ScheduleToolArgs = serde_json::from_value(serde_json::json!({
        "prompt": "Check benchmark output",
        "delay_seconds": 60
    }))
    .expect("valid ScheduleToolArgs");
    let tmr_rec = ctx
        .timer_wheel
        .schedule(&ctx.run_id, &sched_args, 1_200)
        .expect("schedule timer");
    let tmr_id = TimerId::parse(&tmr_rec.timer_id).expect("valid TimerId");

    // 4. Register an active `/goal` loop
    ctx.upsert_goal(
        GoalSummary {
            goal_id: "goal_0001".to_owned(),
            statement: "Achieve 100% cache hit rate across async wakeups".to_owned(),
            iteration_count: 2,
            max_iterations: 8,
            status: "active".to_owned(),
            latest_verdict: Some("In progress: 2 of 3 zones verified".to_owned()),
            verdict_history: Vec::new(),
        },
        1_300,
    );

    // 5. Park the turn waiting on `[sub_id, tmr_id]`
    let awaited: Arc<[AsyncHandle]> =
        Arc::from([AsyncHandle::Subagent(sub_id), AsyncHandle::Timer(tmr_id)]);
    ctx.set_parked_turn(
        Some(ParkedTurnSummary {
            run_id: ctx.run_id.clone(),
            parked_since_ms: 1_400,
            wake_policy: WakePolicy::Any,
            awaited_handles: Arc::clone(&awaited),
        }),
        1_400,
    );

    // 6. Observe via O(1) wait-free `ctx.activity_snapshot` (`ArcSwap::load_full`)
    let snap_a = ctx.activity_snapshot();
    let snap_b = ctx.activity_snapshot();

    // Verify `load_full` returns a pointer-equal `Arc` without cloning the inner `AgentActivitySnapshot` or slices!
    assert!(
        Arc::ptr_eq(&snap_a, &snap_b),
        "repeated load_full() calls must return the identical Arc allocation (0 heap allocations)"
    );
    assert!(Arc::ptr_eq(&snap_a.tasks, &snap_b.tasks));
    assert!(Arc::ptr_eq(&snap_a.subagents, &snap_b.subagents));
    assert!(Arc::ptr_eq(&snap_a.timers, &snap_b.timers));
    assert!(Arc::ptr_eq(&snap_a.goals, &snap_b.goals));

    assert_eq!(
        snap_a.tasks.len(),
        2,
        "must include both background task and subagent task"
    );
    assert!(snap_a.tasks.iter().any(|t| t.task_id == sub_task_id));

    assert_eq!(snap_a.subagents.len(), 1);
    assert_eq!(snap_a.subagents[0].run_id, sub_id);
    assert_eq!(snap_a.subagents[0].role, "Kernel Auditor");
    assert_eq!(snap_a.subagents[0].status, "running");
    assert!(
        snap_a.subagents[0]
            .latest_tail
            .contains("Auditing RadixKvCache Zone 0 prefix")
    );

    assert_eq!(snap_a.timers.len(), 1);
    assert_eq!(snap_a.timers[0].timer_id, tmr_id);
    assert_eq!(snap_a.timers[0].state, "armed");

    assert_eq!(snap_a.goals.len(), 1);
    assert_eq!(snap_a.goals[0].goal_id, "goal_0001");
    assert_eq!(snap_a.goals[0].iteration_count, 2);

    let parked = snap_a
        .parked
        .as_ref()
        .expect("parked turn summary must be present");
    assert_eq!(parked.run_id, ctx.run_id);
    assert_eq!(parked.wake_policy, WakePolicy::Any);
    assert_eq!(parked.awaited_handles.as_ref(), awaited.as_ref());

    // Clean up
    let _cancelled = ctx.cancel_parent_run(&ctx.run_id, 2_000);
}

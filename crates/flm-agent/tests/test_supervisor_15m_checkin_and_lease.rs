// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L72.B.6`: Mandatory 15-Minute Supervisor Check-In
//! (`MAX_UNSUPERVISED_PARK_MS = 900_000`), Renewable `TaskLease`, & Zero-Orphan Sweep.
#![cfg(test)]

use std::time::Duration;

use flm_agent::{
    AsyncExecutionContext, MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES, TaskLease,
    inbox::{AgentInboxMessage, AsyncToolLaunchSpec, ToolCallOutcome},
    tools::schedule::{
        AsyncHandle, NonEmptyVec, ScheduleToolArgs, WakePolicy,
        manage::{MAX_UNSUPERVISED_PARK_MS, ParkTimeoutBudget},
        wait_for::execute_wait_for,
    },
    types::ToolName,
};

const VIRTUAL_T0_MS: u64 = 1_000_000;
const MIN_10_MS: u64 = 10 * 60 * 1000;
const MIN_15_MS: u64 = MAX_UNSUPERVISED_PARK_MS;
const MIN_25_MS: u64 = 25 * 60 * 1000;
const MIN_30_MS: u64 = 30 * 60 * 1000;
const MIN_45_MS: u64 = 45 * 60 * 1000;
const THREE_HOURS_SECONDS: u64 = 3 * 60 * 60;
const THREE_HOURS_MS: u64 = THREE_HOURS_SECONDS * 1000;

#[tokio::test]
async fn test_supervisor_15m_checkin_wakes_at_15m_30m_45m_and_reaps_unrenewed_lease() {
    let ctx = AsyncExecutionContext::new("run_supervisor_15m");

    // 1. Schedule a 3-hour timer (`10,800,000 ms`).
    let timer_rec = ctx
        .timer_wheel
        .schedule(
            &ctx.run_id,
            &ScheduleToolArgs {
                delay_seconds: Some(THREE_HOURS_SECONDS),
                max_iterations: Some(1),
                prompt: "3-hour horizon timer".to_owned(),
                ..Default::default()
            },
            VIRTUAL_T0_MS,
        )
        .expect("3h timer should schedule");
    let timer_handle: AsyncHandle = timer_rec.timer_id.parse().expect("valid timer handle");

    // 2. Spawn `healthy_task` (renewed every 10 minutes) and `wedged_task` (never renewed, 25m lease).
    let healthy_outcome = ctx
        .runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: ctx.run_id.clone(),
                tool_name: "healthy_worker".to_owned(),
                args_json: "{}".to_owned(),
                idempotency: flm_agent::durable::ToolIdempotencyClass::from_tool_metadata(
                    "worker",
                    true,
                    &serde_json::Value::Null,
                ),
                run_async: true,
                started_at_ms: VIRTUAL_T0_MS,
            },
            async move {
                tokio::time::sleep(Duration::from_mins(10)).await;
                Ok(serde_json::json!({"ok": true}))
            },
        )
        .await;
    let ToolCallOutcome::PendingAsync { task_id, .. } = healthy_outcome else {
        panic!("expected PendingAsync for healthy_worker, got {healthy_outcome:?}");
    };
    let healthy_handle = AsyncHandle::Task(task_id);

    let wedged_outcome = ctx
        .runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: ctx.run_id.clone(),
                tool_name: "wedged_worker".to_owned(),
                args_json: "{}".to_owned(),
                idempotency: flm_agent::durable::ToolIdempotencyClass::from_tool_metadata(
                    "worker",
                    true,
                    &serde_json::Value::Null,
                ),
                run_async: true,
                started_at_ms: VIRTUAL_T0_MS,
            },
            async move {
                tokio::time::sleep(Duration::from_mins(10)).await;
                Ok(serde_json::json!({"ok": true}))
            },
        )
        .await;
    let ToolCallOutcome::PendingAsync { task_id, .. } = wedged_outcome else {
        panic!("expected PendingAsync for wedged_worker, got {wedged_outcome:?}");
    };
    let wedged_handle = AsyncHandle::Task(task_id);

    // Configure `wedged_handle` with a 25-minute lease (`VIRTUAL_T0_MS + 25m`), while `healthy_handle` has a 15-minute sliding lease.
    ctx.runtime.set_task_lease(
        wedged_handle,
        TaskLease::new(VIRTUAL_T0_MS, MIN_25_MS, THREE_HOURS_MS),
    );
    ctx.runtime.set_task_lease(
        healthy_handle,
        TaskLease::new(VIRTUAL_T0_MS, MIN_15_MS, THREE_HOURS_MS),
    );

    // 3. Park on the 3-hour timer via `execute_wait_for` requesting a 3-hour timeout.
    // Assert that `next_check_in_at_ms` is clamped to `VIRTUAL_T0_MS + 15m` (`900_000 ms`).
    let wait_outcome = execute_wait_for(
        &ctx.runtime,
        &ctx.timer_wheel,
        &flm_agent::tools::schedule::WaitForArgs {
            owner_run_id: &ctx.run_id,
            tool_name: &ToolName::new("manage_tasks"),
            handles: &NonEmptyVec::singleton(timer_handle),
            wake: WakePolicy::All,
            timeout: ParkTimeoutBudget(THREE_HOURS_MS),
            now_ms: VIRTUAL_T0_MS,
        },
    )
    .expect("wait_for should park");

    let flm_agent::tools::schedule::wait_for::WaitForOutcome::Parked {
        next_check_in_at_ms,
        ..
    } = wait_outcome
    else {
        panic!("expected WaitForOutcome::Parked, got {wait_outcome:?}");
    };
    assert_eq!(
        next_check_in_at_ms,
        VIRTUAL_T0_MS + MIN_15_MS,
        "3-hour park timeout must clamp to t0 + MAX_UNSUPERVISED_PARK_MS (15m)"
    );

    // Renew `healthy_handle` at t = +10m (`VIRTUAL_T0_MS + 10m`).
    assert!(
        ctx.runtime
            .renew_task_lease(healthy_handle, VIRTUAL_T0_MS + MIN_10_MS)
    );

    // 4. Advance virtual clock to t = 15m (`VIRTUAL_T0_MS + 900_000`).
    let digest_15m = ctx
        .runtime
        .supervisor_check_in_tick(&ctx.timer_wheel, &ctx.run_id, VIRTUAL_T0_MS + MIN_15_MS)
        .expect("supervisor check-in must fire at t = 15m");
    assert!(
        digest_15m.rendered_digest.len() <= MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES,
        "15m digest must be <= 2 KiB, got {} B",
        digest_15m.rendered_digest.len()
    );
    assert!(
        digest_15m.reaped_handles.is_empty(),
        "neither task has expired at t = 15m"
    );
    assert_eq!(digest_15m.active_summaries.len(), 2);

    // Renew `healthy_handle` at t = +20m. `wedged_handle` is NOT renewed and expires at t = +25m!
    assert!(
        ctx.runtime
            .renew_task_lease(healthy_handle, VIRTUAL_T0_MS + 2 * MIN_10_MS)
    );

    // 5. Advance virtual clock to t = 30m (`VIRTUAL_T0_MS + 1_800_000`).
    let digest_30m = ctx
        .runtime
        .supervisor_check_in_tick(&ctx.timer_wheel, &ctx.run_id, VIRTUAL_T0_MS + MIN_30_MS)
        .expect("supervisor check-in must fire at t = 30m");
    assert!(
        digest_30m.rendered_digest.len() <= MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES,
        "30m digest must be <= 2 KiB"
    );
    assert_eq!(
        digest_30m.reaped_handles,
        vec![wedged_handle],
        "wedged_handle whose lease expired at 25m must be reaped at 30m check-in"
    );
    assert_eq!(
        digest_30m.active_summaries.len(),
        1,
        "only healthy_handle remains active after wedged_handle is reaped"
    );

    // Renew `healthy_handle` at t = +35m and +40m.
    assert!(
        ctx.runtime
            .renew_task_lease(healthy_handle, VIRTUAL_T0_MS + 35 * 60 * 1000)
    );

    // 6. Advance virtual clock to t = 45m (`VIRTUAL_T0_MS + 2_700_000`).
    let digest_45m = ctx
        .runtime
        .supervisor_check_in_tick(&ctx.timer_wheel, &ctx.run_id, VIRTUAL_T0_MS + MIN_45_MS)
        .expect("supervisor check-in must fire at t = 45m");
    assert!(
        digest_45m.rendered_digest.len() <= MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES,
        "45m digest must be <= 2 KiB"
    );
    assert_eq!(digest_45m.active_summaries.len(), 1);

    // 7. Verify the inbox received the 3 `SupervisorCheckInDue` events AND the `LeaseExpired` terminal message for `wedged_handle`.
    let raw_drained = ctx.inbox.drain_messages(
        &ctx.run_id,
        "turn_verify_supervisor",
        VIRTUAL_T0_MS + MIN_45_MS,
    );
    let check_in_timestamps: Vec<u64> = raw_drained
        .iter()
        .filter_map(|msg| match msg {
            AgentInboxMessage::SupervisorCheckInDue { check_in_at_ms, .. } => Some(*check_in_at_ms),
            _ => None,
        })
        .collect();
    assert_eq!(
        check_in_timestamps,
        vec![
            VIRTUAL_T0_MS + MIN_15_MS,
            VIRTUAL_T0_MS + MIN_30_MS,
            VIRTUAL_T0_MS + MIN_45_MS,
        ],
        "SupervisorCheckInDue must wake the agent at t = 15m, 30m, and 45m"
    );

    let lease_expired_delivered = raw_drained.iter().any(|msg| match msg {
        AgentInboxMessage::AsyncToolCompleted {
            task_id,
            is_error: true,
            output_text,
            ..
        } => AsyncHandle::Task(*task_id) == wedged_handle && output_text.contains("LeaseExpired"),
        _ => false,
    });
    assert!(
        lease_expired_delivered,
        "wedged worker must deliver TerminalOutcome::LeaseExpired inbox message, got {raw_drained:?}"
    );

    // 8. Verify dropping `RunScopeGuard` sweeps and cancels `healthy_handle`.
    {
        let _scope_guard = ctx.run_scope_guard();
    }
    let post_sweep_status = ctx
        .runtime
        .task_status(healthy_handle.as_str())
        .expect("healthy task record exists");
    assert!(
        matches!(
            post_sweep_status.state,
            flm_agent::durable::DurableAsyncTaskState::Cancelled { .. }
        ),
        "dropping RunScopeGuard must sweep and cancel remaining child tasks"
    );
}

#[tokio::test]
async fn test_timer_wheel_driver_ticks_supervisor_15m_checkin_and_await_tasks_parks() {
    use std::sync::Arc;

    use flm_agent::{ManageTasksTool, Tool, VirtualClock, tools::schedule::TimerWheelDriver};

    let clock = Arc::new(VirtualClock::new(VIRTUAL_T0_MS));
    let ctx = AsyncExecutionContext::new("run_driver_15m").with_clock(clock.clone());
    let driver = TimerWheelDriver::spawn_with_clock(ctx.timer_wheel.clone(), clock.clone());

    let timer_rec = ctx
        .timer_wheel
        .schedule(
            &ctx.run_id,
            &ScheduleToolArgs {
                delay_seconds: Some(THREE_HOURS_SECONDS),
                max_iterations: Some(1),
                prompt: "distant timer".to_owned(),
                ..Default::default()
            },
            VIRTUAL_T0_MS,
        )
        .expect("schedule 3h timer");

    let manage_tool = ManageTasksTool::new(ctx.runtime.clone(), ctx.timer_wheel.clone())
        .with_owner_run_id(ctx.run_id.clone())
        .with_clock(clock.clone());

    // Invoke `manage_tasks` with `"action": "await_tasks"` alias and verify it parks the turn!
    let wait_res = manage_tool
        .execute(&serde_json::json!({
            "action": "await_tasks",
            "handles": [timer_rec.timer_id]
        }))
        .await
        .expect("await_tasks must succeed");
    assert_eq!(
        wait_res.get("status").and_then(serde_json::Value::as_str),
        Some("parked"),
        "manage_tasks(await_tasks) must park the turn"
    );
    assert!(
        ctx.inbox.idle_state(&ctx.run_id).is_some(),
        "IdleAwaitingInbox must be registered on AgentInbox"
    );

    // Advance virtual clock by 15 minutes and wake TimerWheelDriver so it ticks supervisor_check_in_tick!
    clock.set_ms(VIRTUAL_T0_MS + MIN_15_MS);
    ctx.timer_wheel.wakeup_notify().notify_one();
    ctx.timer_wheel.wakeup_notify().notify_waiters();

    let drained = tokio::time::timeout(
        Duration::from_secs(1),
        ctx.inbox.await_next_wakeup(
            &ctx.run_id,
            "turn_driver_15m_wake",
            VIRTUAL_T0_MS + MIN_15_MS,
        ),
    )
    .await
    .expect("TimerWheelDriver must deliver SupervisorCheckInDue at 15m deadline");

    assert!(
        drained
            .iter()
            .any(|m| matches!(m, AgentInboxMessage::SupervisorCheckInDue { .. })),
        "expected SupervisorCheckInDue from TimerWheelDriver, got {drained:?}"
    );
    driver.stop();
}

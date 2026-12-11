// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.C.2`: `TimerWheelDriver` — Deadline-Sleeping, Abort-on-Drop Driver
//! for `TimerWheelService::tick`.
#![cfg(test)]

use std::{sync::atomic::Ordering, time::Duration};

use flm_agent::{
    AsyncExecutionContext,
    durable::TimerId,
    inbox::AgentInboxMessage,
    tools::schedule::{
        AsyncHandle, NonEmptyVec, ScheduleToolArgs, TimerWheelDriver, UnixTimestampMs, WakePolicy,
        manage::ParkTimeoutBudget, wait_for::execute_wait_for,
    },
};

const ONE_SHOT_DELAY_MS: u64 = 25;
const WAIT_TIMEOUT_MS: u64 = 2_000;

#[tokio::test]
async fn test_timer_wheel_driver_fires_oneshot_and_cron_wakes_parked_run_and_aborts_on_drop() {
    let ctx = AsyncExecutionContext::new("run_timer_driver");
    let driver = TimerWheelDriver::spawn(ctx.timer_wheel.clone());
    assert!(driver.is_running());

    let now_ms = UnixTimestampMs::now().as_u64();

    // 1. Schedule a one-shot timer (fire_at_iso = now_ms + 25 ms) and a recurring timer (interval_seconds = 1).
    let oneshot_args = serde_json::from_value::<ScheduleToolArgs>(serde_json::json!({
        "prompt": "oneshot_driver_wakeup",
        "fire_at_iso": (now_ms + ONE_SHOT_DELAY_MS).to_string()
    }))
    .expect("valid oneshot args");
    let oneshot_rec = ctx
        .timer_wheel
        .schedule(&ctx.run_id, &oneshot_args, now_ms)
        .expect("schedule oneshot");
    let oneshot_tid = TimerId::parse(&oneshot_rec.timer_id).expect("valid TimerId");

    let cron_args = serde_json::from_value::<ScheduleToolArgs>(serde_json::json!({
        "prompt": "recurring_driver_tick",
        "interval_seconds": 1,
        "max_iterations": 2
    }))
    .expect("valid recurring args");
    // Schedule recurring timer anchored 980ms in the past so its first 1000ms interval fires in ~20ms!
    let cron_rec = ctx
        .timer_wheel
        .schedule(&ctx.run_id, &cron_args, now_ms.saturating_sub(980))
        .expect("schedule recurring");
    let cron_tid = TimerId::parse(&cron_rec.timer_id).expect("valid TimerId");

    // 2. Park the run awaiting both timers (`WakePolicy::All`) via `execute_wait_for`.
    let handles = NonEmptyVec::new(vec![
        AsyncHandle::Timer(oneshot_tid),
        AsyncHandle::Timer(cron_tid),
    ])
    .expect("non-empty handles");
    let _wait_outcome = execute_wait_for(
        &ctx.runtime,
        &ctx.timer_wheel,
        &flm_agent::tools::schedule::WaitForArgs {
            owner_run_id: &ctx.run_id,
            tool_name: &flm_agent::types::ToolName::new("manage_tasks"),
            handles: &handles,
            wake: WakePolicy::All,
            timeout: ParkTimeoutBudget(WAIT_TIMEOUT_MS),
            now_ms,
        },
    )
    .expect("execute_wait_for must park");

    // 3. Without calling `timer_wheel.tick` manually, wait for `TimerWheelDriver` to wake the parked run!
    let drained = tokio::time::timeout(
        Duration::from_millis(WAIT_TIMEOUT_MS),
        ctx.inbox.await_next_wakeup(
            &ctx.run_id,
            "turn_driver_wake",
            UnixTimestampMs::now().as_u64(),
        ),
    )
    .await
    .expect("TimerWheelDriver must wake parked run before timeout");

    assert!(
        drained.len() >= 2,
        "expected both one-shot and recurring TimerFired events, got {drained:?}"
    );
    let fired_tids: Vec<TimerId> = drained
        .iter()
        .filter_map(|m| match m {
            AgentInboxMessage::TimerFired { timer_id, .. } => Some(*timer_id),
            _ => None,
        })
        .collect();
    assert!(fired_tids.contains(&oneshot_tid));
    assert!(fired_tids.contains(&cron_tid));

    // 4. Verify `Drop` cancels the background driver task with no lingering handle.
    let running_flag = driver.running_flag();
    let abort_handle = driver.abort_handle().expect("native AbortHandle");
    drop(driver);

    assert!(
        !running_flag.load(Ordering::SeqCst),
        "TimerWheelDriver Drop must immediately clear running_flag"
    );
    // Yield once so tokio registers task abort completion.
    tokio::task::yield_now().await;
    assert!(
        abort_handle.is_finished(),
        "TimerWheelDriver Drop must abort the underlying background tokio task"
    );
}

#[tokio::test]
async fn test_schedule_tool_uses_injected_clock_and_real_run_id() {
    use std::sync::Arc;

    use flm_agent::{
        CancellationToken, ScheduleTool, Tool, ToolCtx, VirtualClock, WorkspaceContext,
        with_tool_ctx,
    };

    const ANCHOR_MS: u64 = 1_760_000_000_000;
    let clock = Arc::new(VirtualClock::new(ANCHOR_MS));
    let ctx = AsyncExecutionContext::new("fallback_run").with_clock(clock.clone());
    let tool = ScheduleTool::new("fallback_run", ctx.timer_wheel.clone()).with_clock(clock);

    let ws = Arc::new(WorkspaceContext::new(std::env::temp_dir()).expect("valid workspace"));
    let (tool_ctx, _rx) = ToolCtx::with_channel(CancellationToken::new(), ws);
    let tool_ctx = tool_ctx.with_run_id("turn_run_real_42");

    let args = serde_json::json!({
        "prompt": "check deployment",
        "delay_seconds": 10
    });
    let res = with_tool_ctx(tool_ctx, tool.execute(&args))
        .await
        .expect("schedule tool must succeed");

    assert_eq!(
        res.get("owner_run_id").and_then(serde_json::Value::as_str),
        Some("turn_run_real_42"),
        "ScheduleTool must bind timer to active turn RunId from ToolCtx"
    );
    assert_eq!(
        res.get("fire_at_unix_ms")
            .and_then(serde_json::Value::as_u64),
        Some(ANCHOR_MS + 10_000),
        "ScheduleTool must use injected Clock::now_ms() (never 0)"
    );
}

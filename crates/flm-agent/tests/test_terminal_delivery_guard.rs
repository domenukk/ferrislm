// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L72.B.5` (`Consuming RAII TerminalDeliveryGuard (complete(self) -> DeliveredReceipt + Drop) & Empty-Wake-Set Immunity`).
//!
//! Parks an agent on `[task_1, sub_1, tmr_1]` (`WakePolicy::All`), cancels `task_1`, panics `sub_1`,
//! and disarms `tmr_1`, and asserts 3 terminal `AgentInboxMessage`s arrive and the parked agent
//! wakes within `< 10 ms` with zero stalls.
#![cfg(test)]

use std::time::{Duration, Instant};

use flm_agent::{
    AsyncExecutionContext,
    durable::{AsyncHandle, ToolIdempotencyClass},
    inbox::{AgentInboxMessage, AsyncToolLaunchSpec, ToolCallOutcome},
    tools::{
        ScheduleToolArgs,
        schedule::{
            NonEmptyVec, WaitForOutcome, WakePolicy, execute_wait_for, manage::ParkTimeoutBudget,
        },
    },
    types::ToolName,
};
use serde_json::json;

const TEST_RUN_ID: &str = "run_l72_b5_guard";
#[cfg(windows)]
const MAX_WAKEUP_LATENCY_MS: u128 = 50;
#[cfg(not(windows))]
const MAX_WAKEUP_LATENCY_MS: u128 = 10;

#[tokio::test]
async fn test_terminal_delivery_guard_cancel_panic_disarm_wakes_all_parked_agent_under_10ms() {
    let ctx = AsyncExecutionContext::new(TEST_RUN_ID);

    // 1. Spawn `task_1` in the background (`run_async: true`)
    let outcome = ctx
        .runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: TEST_RUN_ID.to_owned(),
                tool_name: "long_task".to_owned(),
                args_json: "{}".to_owned(),
                idempotency: ToolIdempotencyClass::IdempotentRetryable,
                run_async: true,
                started_at_ms: 1_000,
            },
            async move {
                tokio::time::sleep(Duration::from_mins(1)).await;
                Ok(json!({ "done": true }))
            },
        )
        .await;
    let ToolCallOutcome::PendingAsync {
        task_id: task_1, ..
    } = outcome
    else {
        panic!("expected PendingAsync for task_1");
    };

    // 2. Register `sub_1` in runtime + supervisor
    let (_sub_task_id, sub_1) =
        ctx.runtime
            .register_subagent_task(TEST_RUN_ID, "PanicWorker", "edge0-8b", 16, 1_000);

    // 3. Schedule `tmr_1` for 60s in the future
    let timer_rec = ctx
        .timer_wheel
        .schedule(
            TEST_RUN_ID,
            &ScheduleToolArgs {
                delay_seconds: Some(60),
                prompt: "Long timer".to_owned(),
                ..Default::default()
            },
            1_000,
        )
        .expect("schedule tmr_1");
    let tmr_1 = flm_agent::durable::TimerId::parse(&timer_rec.timer_id).expect("valid TimerId");

    // 4. Park the agent on `[task_1, sub_1, tmr_1]` with `WakePolicy::All`
    let handles = NonEmptyVec::new(vec![
        AsyncHandle::Task(task_1),
        AsyncHandle::Subagent(sub_1),
        AsyncHandle::Timer(tmr_1),
    ])
    .expect("non-empty handles");
    let wait_outcome = execute_wait_for(
        &ctx.runtime,
        &ctx.timer_wheel,
        &flm_agent::tools::schedule::WaitForArgs {
            owner_run_id: TEST_RUN_ID,
            tool_name: &ToolName::new("manage_tasks"),
            handles: &handles,
            wake: WakePolicy::All,
            timeout: ParkTimeoutBudget::default(),
            now_ms: 1_050,
        },
    )
    .expect("execute_wait_for must succeed");
    assert!(matches!(wait_outcome, WaitForOutcome::Parked { .. }));
    assert!(ctx.inbox.idle_state(TEST_RUN_ID).is_some());

    // 5. Spawn the parked agent wakeup waiter task
    let inbox_waiter = ctx.inbox.clone();
    let waiter_join = tokio::spawn(async move {
        let start = Instant::now();
        let batch = inbox_waiter
            .await_next_wakeup(TEST_RUN_ID, "turn_after_park", 1_100)
            .await;
        (start.elapsed(), batch)
    });
    tokio::task::yield_now().await;

    // 6. Cancel `task_1`, panic `sub_1` (inside a spawned future wrapped by TerminalDeliveryGuard),
    // and disarm `tmr_1`.
    assert!(ctx.runtime.cancel_task(task_1.as_str(), 1_060));

    // Spawn `sub_1` future that immediately panics; its TerminalDeliveryGuard Drop must commit
    // `TerminalOutcome::Cancelled { by: FutureDroppedOrCancelled }` and deliver SubagentReported!
    ctx.subagent_supervisor.spawn_subagent_future(
        sub_1,
        TEST_RUN_ID,
        "PanicWorker",
        "edge0-8b",
        async move {
            panic!("simulated sub_1 worker panic");
        },
    );
    // Yield on the current-thread executor so the spawned panic task unwinds and runs TerminalDeliveryGuard::drop
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;

    let settle_start = Instant::now();
    assert!(ctx.timer_wheel.cancel_timer(tmr_1.as_str(), 1_070));

    let (_waiter_total_elapsed, messages) =
        tokio::time::timeout(Duration::from_millis(200), waiter_join)
            .await
            .expect("parked agent must not stall when all 3 handles terminate")
            .expect("waiter task join");
    let wakeup_latency = settle_start.elapsed();

    assert!(
        wakeup_latency.as_millis() < MAX_WAKEUP_LATENCY_MS,
        "parked agent must wake within < {MAX_WAKEUP_LATENCY_MS} ms once pending_handles reaches 0 live items (actual: {wakeup_latency:?})"
    );
    assert!(
        ctx.inbox.idle_state(TEST_RUN_ID).is_none(),
        "idle_state must be cleared when pending_handles reaches 0 live items"
    );

    // 7. Assert all 3 terminal `AgentInboxMessage`s arrived
    assert_eq!(
        messages.len(),
        3,
        "all 3 terminal AgentInboxMessages (cancelled task_1, panicked sub_1, disarmed tmr_1) must arrive: {messages:?}"
    );

    let has_task_cancelled = messages.iter().any(|m| {
        matches!(
            m,
            AgentInboxMessage::AsyncToolCompleted {
                task_id,
                is_error: true,
                output_text,
                ..
            } if *task_id == task_1 && output_text.contains("ExplicitCancel")
        )
    });
    let has_subagent_panicked = messages.iter().any(|m| {
        matches!(
            m,
            AgentInboxMessage::SubagentReported {
                subagent_run_id,
                summary,
                ..
            } if subagent_run_id == sub_1.as_str() && summary.contains("FutureDroppedOrCancelled")
        )
    });
    let has_timer_disarmed = messages.iter().any(|m| {
        matches!(
            m,
            AgentInboxMessage::TimerFired {
                timer_id,
                prompt,
                ..
            } if *timer_id == tmr_1 && prompt.contains("disarmed")
        )
    });

    assert!(
        has_task_cancelled,
        "missing terminal message for cancelled task_1: {messages:?}"
    );
    assert!(
        has_subagent_panicked,
        "missing terminal message for panicked sub_1: {messages:?}"
    );
    assert!(
        has_timer_disarmed,
        "missing terminal message for disarmed tmr_1: {messages:?}"
    );
}

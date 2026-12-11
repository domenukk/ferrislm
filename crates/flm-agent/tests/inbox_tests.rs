// verification-level: V5
#![forbid(unsafe_code)]
//! Unit tests for `AgentInbox`, `AsyncToolRuntime`, `LogRingBuffer`, and `park_delivery_race` (`L72.B.2`, `L72.F.2`).
#![cfg(test)]

use std::{sync::atomic::Ordering, time::Duration};

use flm_agent::{
    HandleError,
    durable::*,
    inbox::*,
    log_ring::{LOG_RING_BUFFER_CAPACITY_BYTES, RunParkState},
    tools::schedule::{
        NonEmptyVec, WakePolicy, manage::OutputWindowCompleteness, summary::LogWindow,
    },
};

#[tokio::test]
async fn test_async_tool_runtime_auto_promotion_and_reactive_inbox_wakeup() {
    let inbox = AgentInbox::default();
    let runtime = AsyncToolRuntime::new(inbox.clone()).with_upgrade_threshold_ms(60);
    let outcome = runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: "run_main".to_owned(),
                tool_name: "http_request".to_owned(),
                args_json: r#"{"url":"https://example.com"}"#.to_owned(),
                idempotency: ToolIdempotencyClass::IdempotentRetryable,
                run_async: false,
                started_at_ms: 1000,
            },
            async move {
                tokio::time::sleep(Duration::from_millis(180)).await;
                Ok(serde_json::json!({ "status": 200, "data": "finished_in_bg" }))
            },
        )
        .await;

    let ToolCallOutcome::PendingAsync {
        task_id, tool_name, ..
    } = outcome
    else {
        panic!("Expected slow tool call to auto-promote to PendingAsync")
    };
    assert_eq!(tool_name, "http_request");

    inbox.set_idle_awaiting(IdleAwaitingInbox {
        run_id: "run_main".to_owned(),
        pending_handles: NonEmptyVec::singleton(AsyncHandle::Task(task_id)),
        pending_task_ids: vec![task_id],
        armed_timer_ids: Vec::new(),
        wake_policy: WakePolicy::Any,
        next_check_in_at_ms: 31_060,
        radix_kv_snapshot_id: Some("snap_kv_01".to_owned()),
        entered_idle_at_ms: 1060,
    });
    assert!(inbox.idle_state("run_main").is_some());

    let messages = inbox.await_next_wakeup("run_main", "turn_02", 1200).await;
    assert_eq!(messages.len(), 1);
    match messages.first().expect("expected one message") {
        AgentInboxMessage::AsyncToolCompleted {
            task_id: completed_id,
            is_error,
            output_text,
            ..
        } => {
            assert_eq!(completed_id, &task_id);
            assert!(!is_error);
            assert!(output_text.contains("finished_in_bg"));
        }
        other => panic!("Unexpected inbox message: {other:?}"),
    }
}

#[test]
fn log_ring_buffer_bound() {
    const TEN_MIB: usize = 10 * 1024 * 1024;
    let runtime = AsyncToolRuntime::new(AgentInbox::default());
    let (task_id, sub_id) =
        runtime.register_subagent_task("run_parent", "LogStreamer", "edge0-8b", 32, 1_000);
    assert_eq!(runtime.active_log_ring_count(), 1);
    assert_eq!(
        runtime.append_task_log("task_9999", "orphan chunk\n"),
        Err(HandleError::UnknownTaskId {
            task_id: "task_9999".to_owned()
        })
    );

    let ring = runtime
        .task_log_ring(task_id.as_str())
        .expect("ring exists");
    let initial_ptr = ring.data_ptr_addr();
    let mut chunk = String::with_capacity(1024);
    while chunk.len() + 32 <= 1024 {
        chunk.push_str("line-🦀-⚡-metric=0123456789\n");
    }
    assert_eq!(chunk.len(), 1024);
    for _ in 0..TEN_MIB.div_euclid(chunk.len()) {
        assert!(
            runtime
                .append_task_log(sub_id.as_str(), &chunk)
                .expect("append")
                > 0
        );
    }
    assert_eq!(ring.total_bytes_written(), TEN_MIB as u64);
    assert_eq!(ring.retained_bytes(), LOG_RING_BUFFER_CAPACITY_BYTES);
    assert!(ring.has_zero_reallocations());
    assert_eq!(ring.data_ptr_addr(), initial_ptr);

    let straddle_chunk = "A🦀B\n";
    for _ in 0..17 {
        let _total = runtime
            .append_task_log(task_id.as_str(), straddle_chunk)
            .expect("straddle");
    }
    let latest = ring.latest_tail();
    assert!(latest.len() <= LOG_RING_BUFFER_CAPACITY_BYTES);
    assert!(latest.len() >= LOG_RING_BUFFER_CAPACITY_BYTES - 4);
    assert!(latest.ends_with("A🦀B\n"));

    let (tail_slice, total_bytes, completeness) = runtime
        .slice_task_logs(task_id.as_str(), LogWindow::tail_lines(3))
        .expect("slice TailLines");
    assert_eq!(total_bytes, (TEN_MIB + 17 * straddle_chunk.len()) as u64);
    assert_eq!(tail_slice.lines().count(), 3);
    assert!(matches!(
        completeness,
        OutputWindowCompleteness::TruncatedWithPointer { .. }
    ));
    let (byte_slice, _, _) = runtime
        .slice_task_logs(task_id.as_str(), LogWindow::byte_range(TEN_MIB as u64, 14))
        .expect("slice ByteRange");
    assert_eq!(byte_slice, "A🦀B\nA🦀B\n");

    assert!(runtime.cancel_task(task_id.as_str(), 2_000));
    assert_eq!(runtime.reap_persisted_terminal_tasks(), 1);
    assert_eq!(runtime.active_log_ring_count(), 0);
    assert!(runtime.task_status(task_id.as_str()).is_none());
}

#[tokio::test]
async fn park_delivery_race() {
    use flm_agent::{
        tools::schedule::{
            TimerWheelService, WaitForOutcome, execute_wait_for, manage::ParkTimeoutBudget,
        },
        types::ToolName,
    };

    let inbox = AgentInbox::default();
    let runtime = AsyncToolRuntime::new(inbox.clone());
    let wheel = TimerWheelService::new(inbox.clone());
    let tool_name = ToolName::new("manage_tasks");

    // 1. Interleaving: register -> deliver -> check
    let (task_a, _sub_a) =
        runtime.register_subagent_task("run_race_1", "WorkerA", "edge0-8b", 16, 1_000);
    let outcome_1 = execute_wait_for(
        &runtime,
        &wheel,
        &flm_agent::tools::schedule::WaitForArgs {
            owner_run_id: "run_race_1",
            tool_name: &tool_name,
            handles: &NonEmptyVec::singleton(AsyncHandle::Task(task_a)),
            wake: WakePolicy::Any,
            timeout: ParkTimeoutBudget::default(),
            now_ms: 1_100,
        },
    )
    .expect("execute_wait_for must succeed for task_a");
    assert!(matches!(outcome_1, WaitForOutcome::Parked { .. }));
    assert!(inbox.idle_state("run_race_1").is_some());
    assert_eq!(
        inbox
            .slot_for_run("run_race_1")
            .park_state()
            .load(Ordering::Acquire),
        RunParkState::Parked
    );
    let _msg_id_1 = inbox.deliver(
        "run_race_1",
        AgentInboxMessage::AsyncToolCompleted {
            task_id: task_a,
            tool_name: "bash".to_owned(),
            duration_ms: 45,
            is_error: false,
            output_text: "done_1".to_owned(),
        },
        1_145,
    );
    assert_eq!(
        inbox
            .slot_for_run("run_race_1")
            .park_state()
            .load(Ordering::Acquire),
        RunParkState::Waking
    );
    assert!(
        inbox.idle_state("run_race_1").is_none(),
        "register -> deliver -> check: deliver() must transition Parked -> Waking and clear idle_state"
    );
    assert_eq!(inbox.drain_messages("run_race_1", "turn_1", 1_150).len(), 1);

    // 2. Interleaving: register -> check -> deliver
    let (task_b, _sub_b) =
        runtime.register_subagent_task("run_race_2", "WorkerB", "edge0-8b", 16, 2_000);
    let outcome_2 = execute_wait_for(
        &runtime,
        &wheel,
        &flm_agent::tools::schedule::WaitForArgs {
            owner_run_id: "run_race_2",
            tool_name: &tool_name,
            handles: &NonEmptyVec::singleton(AsyncHandle::Task(task_b)),
            wake: WakePolicy::Any,
            timeout: ParkTimeoutBudget::default(),
            now_ms: 2_100,
        },
    )
    .expect("execute_wait_for must succeed for task_b");
    assert!(matches!(outcome_2, WaitForOutcome::Parked { .. }));
    assert!(inbox.idle_state("run_race_2").is_some());
    let _msg_id_2 = inbox.deliver(
        "run_race_2",
        AgentInboxMessage::AsyncToolCompleted {
            task_id: task_b,
            tool_name: "bash".to_owned(),
            duration_ms: 80,
            is_error: false,
            output_text: "done_2".to_owned(),
        },
        2_180,
    );
    assert_eq!(
        inbox
            .slot_for_run("run_race_2")
            .park_state()
            .load(Ordering::Acquire),
        RunParkState::Waking
    );
    assert!(inbox.idle_state("run_race_2").is_none());
    assert_eq!(
        inbox
            .await_next_wakeup("run_race_2", "turn_2", 2_200)
            .await
            .len(),
        1
    );

    // 3. Interleaving: already-settled before wait_for
    let (task_c, _sub_c) =
        runtime.register_subagent_task("run_race_3", "WorkerC", "edge0-8b", 16, 3_000);
    assert!(runtime.complete_task(task_c.as_str(), "already finished", false, 3_050));
    let outcome_3 = execute_wait_for(
        &runtime,
        &wheel,
        &flm_agent::tools::schedule::WaitForArgs {
            owner_run_id: "run_race_3",
            tool_name: &tool_name,
            handles: &NonEmptyVec::singleton(AsyncHandle::Task(task_c)),
            wake: WakePolicy::Any,
            timeout: ParkTimeoutBudget::default(),
            now_ms: 3_100,
        },
    )
    .expect("execute_wait_for must succeed for settled task_c");
    assert!(matches!(outcome_3, WaitForOutcome::Settled { .. }));
    assert!(inbox.idle_state("run_race_3").is_none());
}

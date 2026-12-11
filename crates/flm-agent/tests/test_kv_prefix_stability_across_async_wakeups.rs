// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L72.F.4`: `RadixKvCache` 3-Zone Static-to-Dynamic Prompt Stratification.
//!
//! Runs a 10-turn conversation with 4 background tasks, 2 subagents, and 2 timers completing
//! out-of-order and asserts `100%` of Zone 0 + Zone 1 token blocks hit `StratifiedRadixKvCache`
//! (`0` history tokens re-tokenized or re-prefilled).
#![cfg(test)]

use flm_agent::{
    durable::{AsyncHandle, AsyncTaskId, SubagentRunId, TimerId},
    inbox::AgentInboxMessage,
    policy::Policy,
    prompt_zones::{
        FrozenToolResult, InboxPriorityTier, StratifiedRadixKvCache, ThreeZonePromptPlan,
        WakeupEnvelope, ZoneViolationError,
    },
    registry::ToolRegistry,
    subagent::{SubagentCompletedEvent, SubagentOutcomeStatus},
    types::UnixTimestampMs,
};

struct TurnHandles {
    t1: AsyncTaskId,
    t2: AsyncTaskId,
    t3: AsyncTaskId,
    t4: AsyncTaskId,
    sub1: SubagentRunId,
    sub2: SubagentRunId,
    tmr1: TimerId,
    tmr2: TimerId,
}

fn build_turn_tool_results(turn_idx: usize, h: &TurnHandles) -> Vec<FrozenToolResult> {
    match turn_idx {
        0 => vec![
            FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Task(h.t1),
                tool_name: "shell".to_owned(),
            },
            FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Task(h.t2),
                tool_name: "shell".to_owned(),
            },
        ],
        1 => vec![
            FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Subagent(h.sub1),
                tool_name: "spawn_subagent".to_owned(),
            },
            FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Timer(h.tmr1),
                tool_name: "schedule".to_owned(),
            },
        ],
        2 => vec![
            FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Task(h.t3),
                tool_name: "http_request".to_owned(),
            },
            FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Subagent(h.sub2),
                tool_name: "spawn_subagent".to_owned(),
            },
        ],
        3 => vec![
            FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Task(h.t4),
                tool_name: "python".to_owned(),
            },
            FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Timer(h.tmr2),
                tool_name: "schedule".to_owned(),
            },
        ],
        _ => vec![FrozenToolResult::InlineCompleted {
            tool_name: "calculator".to_owned(),
            output: format!("step_{turn_idx}_ok").into(),
        }],
    }
}

fn build_wakeup_envelopes(turn_idx: usize, h: &TurnHandles) -> Vec<WakeupEnvelope> {
    match turn_idx {
        4 => vec![
            WakeupEnvelope {
                priority: InboxPriorityTier::P3_BackgroundTerminal,
                timestamp_ms: UnixTimestampMs::from_raw(1_700_000_004_500),
                msg_id: "msg_000002".to_owned(),
                message: AgentInboxMessage::TimerFired {
                    timer_id: h.tmr2,
                    prompt: "Timer 2 fired first".to_owned(),
                    scheduled_at_ms: 1_700_000_004_000,
                    fired_at_ms: 1_700_000_004_500,
                    overdue_by_ms: 500,
                },
            },
            WakeupEnvelope {
                priority: InboxPriorityTier::P1_AwaitedTerminal,
                timestamp_ms: UnixTimestampMs::from_raw(1_700_000_004_100),
                msg_id: "msg_000001".to_owned(),
                message: AgentInboxMessage::AsyncToolCompleted {
                    task_id: h.t3,
                    tool_name: "http_request".to_owned(),
                    duration_ms: 210,
                    is_error: false,
                    output_text: "200 OK".to_owned(),
                },
            },
        ],
        5 => vec![
            WakeupEnvelope {
                priority: InboxPriorityTier::P1_AwaitedTerminal,
                timestamp_ms: UnixTimestampMs::from_raw(1_700_000_005_200),
                msg_id: "msg_000004".to_owned(),
                message: AgentInboxMessage::SubagentReported {
                    subagent_run_id: h.sub2.to_string(),
                    role: "verifier".to_owned(),
                    status: SubagentOutcomeStatus::Completed,
                    summary: "Subagent 2 finished before Subagent 1".to_owned(),
                    report: Box::new(SubagentCompletedEvent {
                        subagent_id: h.sub2.to_string(),
                        parent_run_id: "run_main".to_owned(),
                        role: "verifier".to_owned(),
                        status: SubagentOutcomeStatus::Completed,
                        summary: "Subagent 2 finished before Subagent 1".to_owned(),
                        key_findings: Vec::new(),
                        modified_files: Vec::new(),
                        artifacts: Vec::new(),
                        final_taint: flm_agent::taint::TurnTaint::Trusted,
                    }),
                },
            },
            WakeupEnvelope {
                priority: InboxPriorityTier::P1_AwaitedTerminal,
                timestamp_ms: UnixTimestampMs::from_raw(1_700_000_005_050),
                msg_id: "msg_000003".to_owned(),
                message: AgentInboxMessage::AsyncToolCompleted {
                    task_id: h.t1,
                    tool_name: "shell".to_owned(),
                    duration_ms: 800,
                    is_error: false,
                    output_text: "build pass".to_owned(),
                },
            },
        ],
        6 => vec![
            WakeupEnvelope {
                priority: InboxPriorityTier::P3_BackgroundTerminal,
                timestamp_ms: UnixTimestampMs::from_raw(1_700_000_006_000),
                msg_id: "msg_000005".to_owned(),
                message: AgentInboxMessage::TimerFired {
                    timer_id: h.tmr1,
                    prompt: "Timer 1 fired".to_owned(),
                    scheduled_at_ms: 1_700_000_006_000,
                    fired_at_ms: 1_700_000_006_000,
                    overdue_by_ms: 0,
                },
            },
            WakeupEnvelope {
                priority: InboxPriorityTier::P1_AwaitedTerminal,
                timestamp_ms: UnixTimestampMs::from_raw(1_700_000_006_100),
                msg_id: "msg_000006".to_owned(),
                message: AgentInboxMessage::AsyncToolCompleted {
                    task_id: h.t4,
                    tool_name: "python".to_owned(),
                    duration_ms: 320,
                    is_error: false,
                    output_text: "script result 42".to_owned(),
                },
            },
        ],
        7 => vec![
            WakeupEnvelope {
                priority: InboxPriorityTier::P1_AwaitedTerminal,
                timestamp_ms: UnixTimestampMs::from_raw(1_700_000_007_000),
                msg_id: "msg_000007".to_owned(),
                message: AgentInboxMessage::SubagentReported {
                    subagent_run_id: h.sub1.to_string(),
                    role: "researcher".to_owned(),
                    status: SubagentOutcomeStatus::Completed,
                    summary: "Subagent 1 completed".to_owned(),
                    report: Box::new(SubagentCompletedEvent {
                        subagent_id: h.sub1.to_string(),
                        parent_run_id: "run_main".to_owned(),
                        role: "researcher".to_owned(),
                        status: SubagentOutcomeStatus::Completed,
                        summary: "Subagent 1 completed".to_owned(),
                        key_findings: Vec::new(),
                        modified_files: Vec::new(),
                        artifacts: Vec::new(),
                        final_taint: flm_agent::taint::TurnTaint::Trusted,
                    }),
                },
            },
            WakeupEnvelope {
                priority: InboxPriorityTier::P1_AwaitedTerminal,
                timestamp_ms: UnixTimestampMs::from_raw(1_700_000_007_050),
                msg_id: "msg_000008".to_owned(),
                message: AgentInboxMessage::AsyncToolCompleted {
                    task_id: h.t2,
                    tool_name: "shell".to_owned(),
                    duration_ms: 950,
                    is_error: false,
                    output_text: "test suite green".to_owned(),
                },
            },
        ],
        _ => Vec::new(),
    }
}

#[test]
fn test_10_turn_kv_prefix_stability_with_out_of_order_tasks_subagents_and_timers() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());

    // 1. Verify Zone 0 rejects volatile telemetry markers
    let bad_zone0 =
        registry.build_zone0_static_prefix("You are ferrisLM. unix_timestamp_ms=1700000000");
    assert_eq!(
        bad_zone0,
        Err(ZoneViolationError::VolatileMarkerInZone0 {
            marker: "unix_timestamp_ms="
        })
    );

    // 2. Build immutable Zone 0 prefix and pin in StratifiedRadixKvCache
    let zone0 = registry
        .build_zone0_static_prefix("You are ferrisLM, an elite systems engineering assistant.")
        .expect("clean Zone 0 static prefix");
    assert!(zone0.num_blocks() >= 4);

    let mut kv_cache = StratifiedRadixKvCache::new_with_pinned_zone0(&zone0);
    let mut plan = ThreeZonePromptPlan::new(zone0);

    let handles = TurnHandles {
        t1: AsyncTaskId::from_seq(1),
        t2: AsyncTaskId::from_seq(2),
        t3: AsyncTaskId::from_seq(3),
        t4: AsyncTaskId::from_seq(4),
        sub1: SubagentRunId::parse("sub_0000000000000001").expect("sub1"),
        sub2: SubagentRunId::parse("sub_0000000000000002").expect("sub2"),
        tmr1: TimerId::from_seq(1),
        tmr2: TimerId::from_seq(2),
    };

    // Execute 10 turns where tasks, subagents, and timers are spawned in Turns 0..3 and
    // complete out-of-order in Turns 4..9 via Zone 2 <inbox_batch> without ever mutating Zone 1!
    for turn_idx in 0..10_usize {
        let tool_results = build_turn_tool_results(turn_idx, &handles);

        plan.append_zone1_turn(
            format!("User turn #{turn_idx} instruction"),
            format!("Assistant turn #{turn_idx} reasoning and tool dispatch"),
            tool_results,
        );

        // Out-of-order completions arrive in Zone 2 <inbox_batch>
        let wakeup_envelopes = build_wakeup_envelopes(turn_idx, &handles);

        let tail = plan.set_zone2_wakeup_batch(
            wakeup_envelopes,
            if turn_idx % 2 == 1 {
                Some("cwd=/workspace/ferrislm")
            } else {
                None
            },
        );
        assert!(tail.contains("<inbox_batch>"));
        if turn_idx == 4 {
            // Verify P2AsyncCompletion (t3) was sorted ahead of P3ScheduledTimer (tmr2)!
            let pos_t3 = tail.find("task_0003").expect("task_0003 in tail");
            let pos_tmr2 = tail.find("tmr_0002").expect("tmr_0002 in tail");
            assert!(
                pos_t3 < pos_tmr2,
                "P2AsyncCompletion must sort before P3ScheduledTimer in Zone 2 <inbox_batch>"
            );
        }

        let report = kv_cache.evaluate_turn(&plan);
        assert!(
            report.is_full_prefix_hit(),
            "Turn #{turn_idx} must achieve 100% Zone 0 + Zone 1 RadixKvCache prefix hit (got {report:?})"
        );
        assert_eq!(report.history_tokens_retokenized, 0);
        assert_eq!(report.history_tokens_reprefilled, 0);
    }
}

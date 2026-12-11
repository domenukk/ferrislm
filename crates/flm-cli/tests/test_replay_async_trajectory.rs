// verification-level: V6
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.F.7`: Deterministic Async Trajectory Replay (`TrajectoryEvent::InboxBatchDrained`
//! in `flm replay`).
//!
//! Verifies that `flm replay` replays recorded `Vec<(DurableMsgId, AgentInboxMessage)>` wakeup
//! batches and `VirtualClock` timestamps bit-identically across multi-task, subagent, and timer
//! interleavings without live side effects, and detects any tampered batch or clock drift.
#![cfg(test)]

use flm_agent::{
    durable::{AsyncTaskId, DurableMsgId, SubagentRunId, TimerId},
    inbox::AgentInboxMessage,
    subagent::{SubagentCompletedEvent, SubagentOutcomeStatus},
};
use flm_cli::cmd::replay::{
    RecordedToolCall, RecordedToolOutput, RecordedTrajectory, RecordedTrajectoryTurn, ReplayMode,
    TrajectoryEvent, compute_inbox_batch_checksum, compute_turn_prng_checksum,
    evaluate_trajectory_replay,
};

#[test]
fn test_replay_async_trajectory_replays_inbox_batches_and_detects_tampering() {
    let sub_id = SubagentRunId::from_seq(0x202);
    let batch_turn_1: Vec<(DurableMsgId, AgentInboxMessage)> = vec![
        (
            "msg_0001".to_owned(),
            AgentInboxMessage::AsyncToolCompleted {
                task_id: AsyncTaskId::from_seq(0x101),
                tool_name: "shell".to_owned(),
                duration_ms: 420,
                is_error: false,
                output_text: "cargo check passed".to_owned(),
            },
        ),
        (
            "msg_0002".to_owned(),
            AgentInboxMessage::SubagentReported {
                subagent_run_id: sub_id.as_str().to_owned(),
                role: "verifier".to_owned(),
                status: SubagentOutcomeStatus::Completed,
                summary: "All 7 gates verified".to_owned(),
                report: Box::new(SubagentCompletedEvent {
                    subagent_id: sub_id.as_str().to_owned(),
                    parent_run_id: "run-root".to_owned(),
                    role: "verifier".to_owned(),
                    status: SubagentOutcomeStatus::Completed,
                    summary: "All 7 gates verified".to_owned(),
                    key_findings: vec!["0 warnings".to_owned()],
                    modified_files: Vec::new(),
                    artifacts: Vec::new(),
                    final_taint: flm_agent::security::TurnTaint::default(),
                }),
            },
        ),
        (
            "msg_0003".to_owned(),
            AgentInboxMessage::TimerFired {
                timer_id: TimerId::from_seq(0x303),
                prompt: "15m check-in pulse".to_owned(),
                scheduled_at_ms: 1_700_000_015_000,
                fired_at_ms: 1_700_000_015_000,
                overdue_by_ms: 0,
            },
        ),
    ];
    let clock_turn_1 = 1_700_000_015_000_u64;
    let checksum_turn_1 = compute_inbox_batch_checksum(clock_turn_1, &batch_turn_1);

    let prompt_0 = "Launch build task, subagent verifier, and check-in timer.";
    let prompt_1 = "<inbox_wakeup_batch>...</inbox_wakeup_batch>";
    let prompt_0_tokens: Vec<u32> = prompt_0.bytes().map(u32::from).collect();
    let prompt_1_tokens: Vec<u32> = prompt_1.bytes().map(u32::from).collect();
    let tokens_turn_0 = flm_cli::cmd::replay::execute_deterministic_model_turn(
        "edge0-8b",
        &prompt_0_tokens,
        4,
        0x1111_2222_3333_4444,
    );
    let tokens_turn_1 = flm_cli::cmd::replay::execute_deterministic_model_turn(
        "edge0-8b",
        &prompt_1_tokens,
        5,
        0x5555_6666_7777_8888,
    );

    let trajectory = RecordedTrajectory {
        trajectory_id: "traj-async-multi-interleaving".to_owned(),
        source_model: "edge0-8b".to_owned(),
        turns: vec![
            RecordedTrajectoryTurn {
                turn_index: 0,
                prompt: "Launch build task, subagent verifier, and check-in timer.".to_owned(),
                prng_seed: 0x1111_2222_3333_4444,
                expected_prng_checksum: Some(compute_turn_prng_checksum(
                    0x1111_2222_3333_4444,
                    tokens_turn_0.len(),
                )),
                expected_tokens: tokens_turn_0,
                candidate_tokens: None,
                expected_tool_calls: vec![RecordedToolCall {
                    call_id: "call-wait-1".to_owned(),
                    tool_name: "manage_tasks".to_owned(),
                    arguments_json:
                        r#"{"action":"wait_for","handles":["task_0101","sub_0202","tmr_0303"]}"#
                            .to_owned(),
                }],
                candidate_tool_calls: None,
                mock_tool_outputs: vec![RecordedToolOutput {
                    call_id: "call-wait-1".to_owned(),
                    output_json: r#"{"status":"settled"}"#.to_owned(),
                    is_error: false,
                }],
                trajectory_events: Vec::new(),
            },
            RecordedTrajectoryTurn {
                turn_index: 1,
                prompt: "<inbox_wakeup_batch>...</inbox_wakeup_batch>".to_owned(),
                prng_seed: 0x5555_6666_7777_8888,
                expected_prng_checksum: Some(compute_turn_prng_checksum(
                    0x5555_6666_7777_8888,
                    tokens_turn_1.len(),
                )),
                expected_tokens: tokens_turn_1,
                candidate_tokens: None,
                expected_tool_calls: Vec::new(),
                candidate_tool_calls: None,
                mock_tool_outputs: Vec::new(),
                trajectory_events: vec![TrajectoryEvent::InboxBatchDrained {
                    virtual_clock_ms: clock_turn_1,
                    drained_batch: batch_turn_1,
                    expected_batch_checksum: Some(checksum_turn_1),
                }],
            },
        ],
    };

    // 1. Exact replay must match 100% of turns, tokens, tool calls, and async inbox batches
    let report = evaluate_trajectory_replay(&trajectory, &ReplayMode::VerifyExact);
    assert_eq!(report.total_turns, 2);
    assert_eq!(report.exact_matched_turns, 2);
    assert_eq!(report.diverged_turns, 0);
    assert!((report.overall_token_agreement - 1.0).abs() < f64::EPSILON);
    assert!((report.overall_tool_agreement - 1.0).abs() < f64::EPSILON);

    // 2. StepThrough mode logs the inbox_batch_drained event
    let step_report = evaluate_trajectory_replay(&trajectory, &ReplayMode::StepThrough);
    assert!(
        step_report.turn_reports[1]
            .step_log
            .iter()
            .any(|line| line.contains("inbox_batch_drained virtual_clock_ms=1700000015000 count=3")),
        "StepThrough log must include inbox_batch_drained summary: {:?}",
        step_report.turn_reports[1].step_log
    );

    // 3. Perturbing the virtual_clock_ms without updating expected_batch_checksum must flag divergence
    let mut tampered = trajectory;
    let TrajectoryEvent::InboxBatchDrained {
        ref mut virtual_clock_ms,
        ..
    } = tampered.turns[1].trajectory_events[0];
    *virtual_clock_ms += 1;
    let tampered_report = evaluate_trajectory_replay(&tampered, &ReplayMode::VerifyExact);
    assert_eq!(
        tampered_report.diverged_turns, 1,
        "tampering with VirtualClock or InboxBatchDrained must be detected by replay verification"
    );
    assert!(!tampered_report.turn_reports[1].tool_calls_matched);
}

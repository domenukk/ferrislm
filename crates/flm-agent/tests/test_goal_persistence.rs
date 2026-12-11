// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.E.4`: Persist & Display Goal Progress Alongside Tasks.
//!
//! Starts a `/goal` backed by [`DurableGoalLedger`], records multiple judge verdicts across
//! iterations, simulates a mid-goal crash/restart by dropping the `AsyncExecutionContext`
//! and reopening the `DurableGoalLedger` from disk into a fresh `AsyncExecutionContext`,
//! and asserts that goal statement, verdict history, and iteration count survive and populate
//! `AgentActivitySnapshot.goals`.
#![cfg(test)]

use flm_agent::{DurableGoalLedger, delivery_guard::AsyncExecutionContext};

#[test]
fn test_goal_persistence_survives_restart_and_populates_activity_snapshot() {
    let temp_dir =
        std::env::temp_dir().join(format!("flm_goal_persistence_test_{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir).expect("create temp dir");
    let ledger_path = temp_dir.join("durable_goal_ledger.json");
    if ledger_path.exists() {
        std::fs::remove_file(&ledger_path).expect("remove stale ledger file");
    }

    let goal_id = "goal_kv_prefix_100";
    let statement = "Achieve 100% RadixKvCache prefix reuse across async wakeups";

    // Phase 1: Start goal and record 2 judge verdicts before simulated crash
    {
        let ledger = DurableGoalLedger::open(&ledger_path).expect("open ledger phase 1");
        let ctx = AsyncExecutionContext::new("run_goal_01").with_goal_ledger(ledger, 1_000);

        let initial = ctx
            .start_persistent_goal(goal_id, statement, 5, 1_000)
            .expect("start persistent goal");
        assert_eq!(initial.iteration_count, 0);
        assert_eq!(initial.status, "active");

        let v1 = ctx
            .record_goal_verdict(
                goal_id,
                "NotYetMet",
                false,
                "Zone 0 static prefix pinned; Zone 1 trajectory slot freeze still pending",
                2_000,
            )
            .expect("record iteration 1 verdict");
        assert_eq!(v1.iteration_count, 1);
        assert_eq!(v1.verdict_history.len(), 1);
        assert_eq!(v1.status, "active");

        let v2 = ctx
            .record_goal_verdict(
                goal_id,
                "NotYetMet",
                false,
                "Zone 1 frozen; Zone 2 tail delta sorting verified at 98%",
                3_000,
            )
            .expect("record iteration 2 verdict");
        assert_eq!(v2.iteration_count, 2);
        assert_eq!(v2.verdict_history.len(), 2);

        let snap = ctx.activity_snapshot();
        assert_eq!(snap.goals.len(), 1);
        assert_eq!(snap.goals[0].goal_id, goal_id);
        assert_eq!(snap.goals[0].iteration_count, 2);
    }

    // Phase 2: Restart from disk (`DurableGoalLedger::open`) and attach to a brand-new `AsyncExecutionContext`
    let reopened_ledger = DurableGoalLedger::open(&ledger_path).expect("reopen ledger after crash");
    let restarted_ctx = AsyncExecutionContext::new("run_goal_01_restarted")
        .with_goal_ledger(reopened_ledger, 4_000);

    let snap_after_restart = restarted_ctx.activity_snapshot();
    assert_eq!(
        snap_after_restart.goals.len(),
        1,
        "AgentActivitySnapshot.goals must be populated immediately upon restart"
    );
    let restored_goal = &snap_after_restart.goals[0];
    assert_eq!(restored_goal.goal_id, goal_id);
    assert_eq!(restored_goal.statement, statement);
    assert_eq!(restored_goal.iteration_count, 2);
    assert_eq!(restored_goal.max_iterations, 5);
    assert_eq!(restored_goal.status, "active");
    assert_eq!(restored_goal.verdict_history.len(), 2);
    assert_eq!(restored_goal.verdict_history[0].iteration, 1);
    assert_eq!(restored_goal.verdict_history[0].status, "NotYetMet");
    assert!(
        restored_goal.verdict_history[0]
            .reason
            .contains("Zone 0 static prefix pinned")
    );
    assert_eq!(restored_goal.verdict_history[1].iteration, 2);
    assert!(
        restored_goal.verdict_history[1]
            .reason
            .contains("Zone 2 tail delta sorting")
    );

    // Phase 3: Complete iteration 3 with `Met` verdict after restart
    let final_summary = restarted_ctx
        .record_goal_verdict(
            goal_id,
            "Met",
            true,
            "All 3 zones verified with 0 history tokens re-prefilled",
            5_000,
        )
        .expect("record iteration 3 Met verdict");
    assert_eq!(final_summary.iteration_count, 3);
    assert_eq!(final_summary.status, "satisfied");
    assert_eq!(final_summary.verdict_history.len(), 3);
    assert!(final_summary.verdict_history[2].met);

    let final_snap = restarted_ctx.activity_snapshot();
    assert_eq!(final_snap.goals[0].status, "satisfied");
    assert_eq!(final_snap.goals[0].iteration_count, 3);

    std::fs::remove_dir_all(&temp_dir).expect("remove temp_dir");
}

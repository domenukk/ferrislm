// verification-level: V5
//! Test suite for subagent supervision.
#![cfg(test)]
use flm_agent::supervision::{
    AttachMode, ResultContract, RunBudget, RunHandle, RunState, SuspendReason,
};

#[test]
fn test_subagent_supervision_budget_and_steer() {
    let mut handle = RunHandle::new(RunBudget {
        max_tokens: 100,
        max_tool_calls: 5,
        max_wall_clock_ms: 1000,
    });

    // Simulate steer
    handle.steer("Be careful!".to_owned());

    let view = handle.attach(AttachMode::LiveOnly);
    assert_eq!(view.queued_notes, 1);

    // Simulate budget exhaust
    handle.exhaust_budget();
    assert!(matches!(
        handle.attach(AttachMode::LiveOnly).state,
        RunState::Suspended(SuspendReason::BudgetExhausted)
    ));

    // Grant budget
    handle.grant_budget(RunBudget {
        max_tokens: 50,
        max_tool_calls: 2,
        max_wall_clock_ms: 500,
    });
    assert!(matches!(
        handle.attach(AttachMode::LiveOnly).state,
        RunState::Running
    ));

    // Finish with ResultContract (Context Isolation)
    let contract = ResultContract {
        summary: "Done".to_owned(),
        citations: vec![],
        artifacts: vec![],
    };
    handle.finish(contract);
    let view = handle.attach(AttachMode::LiveOnly);
    if let RunState::Completed(res) = view.state {
        assert_eq!(res.summary, "Done");
    } else {
        panic!("Not completed");
    }
}

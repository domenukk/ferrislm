// verification-level: V5
//! Subagent supervision and `report_to_parent` unit tests (`L113.B.1`).
#![cfg(test)]

use flm_agent::{subagent::*, tool::Tool};

#[test]
fn test_subagent_identity_prompt_rendering() {
    let supervisor = SubagentSupervisor::new();
    let (_token, identity) =
        supervisor.spawn_subagent_run("sub_alpha", "parent_main", "Security Auditor", "fast");

    assert!(identity.contains("<subagent_identity>"));
    assert!(identity.contains("id: sub_alpha"));
    assert!(identity.contains("role: Security Auditor"));
    assert!(identity.contains("worker_model: fast"));
    assert!(identity.contains("parent_main"));
    assert!(identity.contains("report_to_parent"));
    assert!(identity.contains("</subagent_identity>"));
}

#[tokio::test]
async fn test_report_to_parent_tool_execution_delivers_event() {
    let supervisor = SubagentSupervisor::new();
    let _root_tok = supervisor.register_root_run("parent_01");
    let (_sub_tok, _identity) =
        supervisor.spawn_subagent_run("sub_01", "parent_01", "Kernel Researcher", "reasoning");

    let tool = ReportToParentTool::new("sub_01", supervisor.clone());
    let args = serde_json::json!({
        "status": "completed",
        "summary": "Verified subgroup reduction parity across workgroup sizes.",
        "key_findings": ["Subgroup size 32 matches portable shared-memory reduction within 1e-6"],
        "modified_files": ["crates/flm-agent/src/subagent.rs"],
        "artifacts": ["bench_report.md"]
    });

    let result_val = tool
        .execute(&args)
        .await
        .expect("report_to_parent should succeed");
    let event: SubagentCompletedEvent =
        serde_json::from_value(result_val).expect("valid SubagentCompletedEvent");

    assert_eq!(event.subagent_id, "sub_01");
    assert_eq!(event.parent_run_id, "parent_01");
    assert_eq!(event.status, SubagentOutcomeStatus::Completed);
    assert_eq!(
        event.modified_files,
        vec!["crates/flm-agent/src/subagent.rs"]
    );

    let parent_events = supervisor.parent_events("parent_01");
    assert_eq!(parent_events.len(), 1);
    assert_eq!(parent_events.first(), Some(&event));
}

#[tokio::test]
async fn test_stop_run_cancels_subagent_2_of_3_while_1_and_3_complete_and_parent_cascades() {
    let supervisor = SubagentSupervisor::new();
    let parent_token = supervisor.register_root_run("parent_orchestrator");

    let (tok_1, _) =
        supervisor.spawn_subagent_run("sub_1", "parent_orchestrator", "Worker 1", "fast");
    let (tok_2, _) =
        supervisor.spawn_subagent_run("sub_2", "parent_orchestrator", "Worker 2", "fast");
    let (tok_3, _) =
        supervisor.spawn_subagent_run("sub_3", "parent_orchestrator", "Worker 3", "reasoning");

    // Cancel ONLY subagent #2
    let cancelled = supervisor.stop_run("sub_2");
    assert_eq!(cancelled.len(), 1);
    assert_eq!(
        cancelled.first().map(|c| c.subagent_id.as_str()),
        Some("sub_2")
    );
    assert_eq!(
        cancelled.first().map(|c| c.status),
        Some(SubagentOutcomeStatus::CancelledByUser)
    );

    // Verify token states: #2 is cancelled, while parent, #1, and #3 are NOT cancelled
    assert!(tok_2.is_cancelled());
    assert!(!parent_token.is_cancelled());
    assert!(!tok_1.is_cancelled());
    assert!(!tok_3.is_cancelled());

    // Subagents #1 and #3 complete normally via report_to_parent
    let tool_1 = ReportToParentTool::new("sub_1", supervisor.clone());
    let tool_3 = ReportToParentTool::new("sub_3", supervisor.clone());

    tool_1
        .execute(&serde_json::json!({
            "status": "completed",
            "summary": "Subagent 1 finished cleanly",
            "key_findings": ["Finding 1"],
            "modified_files": [],
            "artifacts": ["worker1_receipt.md"]
        }))
        .await
        .expect("sub_1 report_to_parent should succeed");

    tool_3
        .execute(&serde_json::json!({
            "status": "completed",
            "summary": "Subagent 3 finished cleanly",
            "key_findings": ["Finding 3"],
            "modified_files": [],
            "artifacts": ["worker3_receipt.md"]
        }))
        .await
        .expect("sub_3 report_to_parent should succeed");

    assert_eq!(
        supervisor.run_status("sub_1"),
        Some(SubagentOutcomeStatus::Completed)
    );
    assert_eq!(
        supervisor.run_status("sub_2"),
        Some(SubagentOutcomeStatus::CancelledByUser)
    );
    assert_eq!(
        supervisor.run_status("sub_3"),
        Some(SubagentOutcomeStatus::Completed)
    );

    let events = supervisor.parent_events("parent_orchestrator");
    assert_eq!(events.len(), 3);

    // Also verify cascading cancellation when stopping a parent run with active descendants
    let (tok_4, _) =
        supervisor.spawn_subagent_run("sub_4", "parent_orchestrator", "Worker 4", "fast");
    let (tok_4_child, _) =
        supervisor.spawn_subagent_run("sub_4_nested", "sub_4", "Nested Worker", "fast");
    assert!(!tok_4.is_cancelled());
    assert!(!tok_4_child.is_cancelled());

    let cascaded = supervisor.stop_run("parent_orchestrator");
    assert!(parent_token.is_cancelled());
    assert!(tok_4.is_cancelled());
    assert!(tok_4_child.is_cancelled());
    assert_eq!(cascaded.len(), 2);
}

#[tokio::test]
async fn test_report_to_parent_tool_validation_and_permission() {
    let supervisor = SubagentSupervisor::new();
    let _root = supervisor.register_root_run("parent_02");
    let (_sub_tok, _) = supervisor.spawn_subagent_run("sub_02", "parent_02", "Worker", "fast");

    let tool = ReportToParentTool::new("sub_02", supervisor);

    assert_eq!(tool.name().as_str(), "report_to_parent");
    assert_eq!(tool.permission(), flm_agent::permission::Permission::Pure);

    // Empty summary must fail with InvalidArgs
    let err_empty = tool
        .execute(&serde_json::json!({
            "status": "completed",
            "summary": "   ",
            "key_findings": [],
            "modified_files": [],
            "artifacts": ["receipt.json"]
        }))
        .await
        .expect_err("should reject empty summary");
    assert!(matches!(
        err_empty,
        flm_agent::tool::ToolError::InvalidArgs { .. }
    ));

    // Empty artifacts must fail with InvalidArgs (subagents cannot end without notifying parent with an artifact)
    let err_no_artifacts = tool
        .execute(&serde_json::json!({
            "status": "completed",
            "summary": "Finished task with no artifacts",
            "key_findings": [],
            "modified_files": [],
            "artifacts": []
        }))
        .await
        .expect_err("should reject empty artifacts");
    assert!(matches!(
        err_no_artifacts,
        flm_agent::tool::ToolError::InvalidArgs { .. }
    ));

    // Missing status must fail with InvalidArgs
    let err_missing = tool
        .execute(&serde_json::json!({
            "summary": "Some valid summary"
        }))
        .await
        .expect_err("should reject missing required fields");
    assert!(matches!(
        err_missing,
        flm_agent::tool::ToolError::InvalidArgs { .. }
    ));
}

#[test]
fn test_cancellation_token_prunes_cancelled_children_and_drains_on_cancel() {
    let parent = CancellationToken::new();

    for _ in 0..10 {
        let child = parent.child_token();
        child.cancel();
    }

    // Creating a new child token must prune already-cancelled weak child references.
    let active_child = parent.child_token();
    assert!(!active_child.is_cancelled());
    assert_eq!(
        parent.child_count(),
        1,
        "child_token() must prune dead/cancelled Weak child pointers so long-running parent runs do not accumulate cancelled entries"
    );

    // Cancelling the parent must cascade to active_child and drain the children vector.
    parent.cancel();
    assert!(parent.is_cancelled());
    assert!(active_child.is_cancelled());
    assert_eq!(
        parent.child_count(),
        0,
        "cancel() must drain child weak references via std::mem::take"
    );
}

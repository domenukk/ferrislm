// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L73.H.2`: Python `tools.spawn_subagent(...)` Hierarchy, Live Visibility,
//! & Cancellation Cascade Test Suite.
//!
//! Verifies:
//! 1. Live visibility of a parent Python task and its spawned child subagents in `AgentActivitySnapshot`.
//! 2. Cancelling a single child subagent (`cancel_subagent(child_id)`) without killing the parent
//!    Python task or sibling subagents.
//! 3. Cancelling the parent Python task (`cancel_task(parent_task_id)`) and asserting all remaining
//!    spawned child subagents terminate immediately with zero leaked active runs.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::SubagentOutcomeStatus;
use flm_chat::{ChatApp, HeadlessNoopBackend, app_mount::ChatConfig};

const TEST_NOW_MS: u64 = 1_710_000_000_000;

#[tokio::test]
async fn test_python_subagent_hierarchy_live_visibility_and_cancellation_cascade() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp");

    let tools_reg = app.tools();
    let ctx = tools_reg.execution_context();

    // 1. Register a parent Python script task that spawns two child subagents.
    let (parent_task_id, parent_cancel_tok) = ctx.runtime.register_background_task_record(
        "run_main",
        "python",
        r#"{"description":"Multi-subagent orchestrator script","code":"tools.spawn_subagent(...)"}"#
            .to_owned(),
        TEST_NOW_MS,
    );
    ctx.runtime
        .set_active_nested_tool(parent_task_id, Some("spawn_subagent".to_owned()));

    let (child_1, child_1_tok, _id_1, _ring_1) = ctx.subagent_supervisor.spawn_subagent_compact(
        "run_main",
        "analyzer_1",
        "edge0-8b",
        TEST_NOW_MS,
    );
    ctx.subagent_supervisor
        .set_parent_task_id(child_1.as_str(), parent_task_id);
    ctx.subagent_supervisor
        .record_tokens_generated(child_1.as_str(), 128);

    let (child_2, child_2_tok, _id_2, _ring_2) = ctx.subagent_supervisor.spawn_subagent_compact(
        "run_main",
        "analyzer_2",
        "edge0-8b",
        TEST_NOW_MS,
    );
    ctx.subagent_supervisor
        .set_parent_task_id(child_2.as_str(), parent_task_id);
    ctx.subagent_supervisor
        .record_tokens_generated(child_2.as_str(), 192);

    // Verify step 1: Live visibility of parent Python task + both child subagents.
    let snap_initial = app.activity_snapshot();
    let parent_summary = snap_initial
        .tasks
        .iter()
        .find(|t| t.task_id == parent_task_id)
        .expect("parent Python task present");
    assert_eq!(parent_summary.child_subagent_runs.len(), 2);
    assert_eq!(
        snap_initial
            .subagents
            .iter()
            .filter(|s| s.state == "running")
            .count(),
        2
    );

    // Verify step 2: Cancel only `child_1` via `cancel_subagent(child_1)`; `child_2` and parent stay running.
    let cancelled_child_1 = app
        .cancel_subagent(child_1)
        .expect("cancel_subagent(child_1)");
    assert!(cancelled_child_1);
    assert!(child_1_tok.is_cancelled());
    assert!(!child_2_tok.is_cancelled());
    assert!(!parent_cancel_tok.is_cancelled());
    assert_eq!(
        ctx.subagent_supervisor.run_status(child_1.as_str()),
        Some(SubagentOutcomeStatus::CancelledByUser)
    );

    let snap_after_single_cancel = app.activity_snapshot();
    assert_eq!(
        snap_after_single_cancel
            .subagents
            .iter()
            .filter(|s| s.state == "running")
            .count(),
        1
    );

    // Verify step 3: Cancel parent Python task via `cancel_task(parent_task_id)` and assert
    // cascading termination of `child_2` with zero leaked running subagents.
    let cancelled_parent = app
        .cancel_task(parent_task_id)
        .expect("cancel_task(parent_task_id)");
    assert!(cancelled_parent);
    assert!(parent_cancel_tok.is_cancelled());
    assert!(
        child_2_tok.is_cancelled(),
        "cancelling parent Python task must immediately cancel all remaining child subagents"
    );
    assert_eq!(
        ctx.subagent_supervisor.run_status(child_2.as_str()),
        Some(SubagentOutcomeStatus::CancelledByUser)
    );

    let snap_final = app.activity_snapshot();
    let running_subagents_left = snap_final
        .subagents
        .iter()
        .filter(|s| s.state == "running")
        .count();
    assert_eq!(running_subagents_left, 0, "zero leaked running subagents");
}

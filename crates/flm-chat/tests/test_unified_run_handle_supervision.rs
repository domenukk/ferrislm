// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for unified `RunHandle` and `SubagentSupervisor` supervision (`L79.B.2`).
//!
//! Verifies:
//! 1. `RunHandle::with_supervision_and_depth` capability-subset and recursion-depth enforcement.
//! 2. `RunHandle::record_usage_and_check_budget` automatic transition to `RunStatus::Suspended`
//!    (`SuspendReason::BudgetExhausted`) with in-place KV & trajectory preservation, followed by
//!    `grant_budget` resumption and `RunRegistry::restore_snapshots` cold-start recovery.
//! 3. `ChatApp::pause_subagent`, `ChatApp::resume_subagent`, `ChatApp::steer_subagent`, and
//!    `ChatApp::cancel_subagent` end-to-end with live `AgentActivitySnapshot` synchronization.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    CapabilitySet, SubagentOutcomeStatus, TargetPlatformMask,
    supervision::{AttachMode, ResultContract, RunBudget, RunState, SuspendReason},
};
use flm_chat::{
    ChatApp, HeadlessNoopBackend,
    app_mount::ChatConfig,
    run::{RunHandle, RunId, RunRegistry, RunSpec, RunStatus, SupervisionBounds},
    types::{BranchId, ConversationId, TurnId},
};

const TEST_NOW_MS: u64 = 1_710_000_000_000;

#[tokio::test]
async fn test_unified_run_handle_depth_budget_kv_preservation_and_restore_snapshots() {
    let spec = RunSpec::standard(ConversationId::new("conv_sup"), BranchId::new("main"));
    let parent_caps = CapabilitySet {
        needs_native_subprocess: false,
        needs_box_vfs: true,
        needs_fs_write: false,
        needs_host_device_bridge: false,
        needs_os_notifications: true,
        needs_background_scheduler: false,
        allowed_platforms: TargetPlatformMask::ANY,
    };
    let child_caps = CapabilitySet {
        needs_native_subprocess: false,
        needs_box_vfs: true,
        needs_fs_write: false,
        needs_host_device_bridge: false,
        needs_os_notifications: false,
        needs_background_scheduler: false,
        allowed_platforms: TargetPlatformMask::ANY,
    };
    let budget = RunBudget {
        max_tokens: 100,
        max_tool_calls: 2,
        max_wall_clock_ms: 10_000,
    };

    // 1. Depth exceeding max_depth must fail loudly.
    let depth_err = RunHandle::with_supervision_and_depth(
        RunId::new("run_too_deep"),
        TurnId::new("turn_1"),
        flm_agent::CancellationToken::new(),
        spec.clone(),
        budget,
        SupervisionBounds {
            parent_depth: 3,
            max_depth: 3,
            parent_caps,
            requested_caps: child_caps,
        },
    )
    .expect_err("depth 4 > max_depth 3 must be rejected");
    assert!(depth_err.to_string().contains("exceeds max_depth"));

    // 2. Valid depth and capability subset succeeds.
    let handle = RunHandle::with_supervision_and_depth(
        RunId::new("run_supervised"),
        TurnId::new("turn_1"),
        flm_agent::CancellationToken::new(),
        spec.clone(),
        budget,
        SupervisionBounds {
            parent_depth: 1,
            max_depth: 3,
            parent_caps,
            requested_caps: child_caps,
        },
    )
    .expect("depth 2 <= max_depth 3 must succeed");
    assert_eq!(handle.depth, 2);
    assert_eq!(handle.max_depth, 3);
    assert_eq!(handle.capability_set, child_caps);

    // 3. Record usage within budget -> stays Running; second step hits budget -> Suspended(BudgetExhausted)
    //    while preserving KV and trajectory state in-place.
    let st1 = handle
        .record_usage_and_check_budget(60, 1, Some("step 1: read_file".to_owned()))
        .await;
    assert_eq!(st1, RunStatus::Running);

    let st2 = handle
        .record_usage_and_check_budget(50, 1, Some("step 2: grep".to_owned()))
        .await;
    assert_eq!(
        st2,
        RunStatus::Suspended {
            reason: SuspendReason::BudgetExhausted,
        }
    );
    let (kv_preserved, trajectory) = handle.kv_and_trajectory_state();
    assert!(kv_preserved, "KV state must be preserved across suspension");
    assert_eq!(
        trajectory,
        vec!["step 1: read_file".to_owned(), "step 2: grep".to_owned()]
    );

    // 4. Granting additional budget resumes the run in-place to Running.
    handle
        .grant_budget(RunBudget {
            max_tokens: 200,
            max_tool_calls: 4,
            max_wall_clock_ms: 10_000,
        })
        .await;
    assert_eq!(handle.snapshot.read().await.status, RunStatus::Running);
    assert_eq!(
        handle.attach_view(AttachMode::LiveOnly).state,
        RunState::Running
    );

    // 5. Cold-start RunRegistry::restore_snapshots converts interrupted in-flight runs to Stopped
    //    while preserving Completed runs.
    let registry = RunRegistry::new();
    let in_flight_snap = handle.snapshot.read().await.clone();

    let completed_handle = RunHandle::new(RunId::new("run_done"), TurnId::new("turn_2"), spec);
    completed_handle
        .complete_with_contract(ResultContract {
            summary: "Completed cleanly".to_owned(),
            citations: vec![],
            artifacts: vec![],
        })
        .await;
    let completed_snap = completed_handle.snapshot.read().await.clone();

    registry
        .restore_snapshots(vec![in_flight_snap, completed_snap])
        .await;
    assert_eq!(
        registry
            .get_snapshot(&RunId::new("run_supervised"))
            .await
            .expect("restored in-flight run")
            .status,
        RunStatus::Stopped
    );
    assert_eq!(
        registry
            .get_snapshot(&RunId::new("run_done"))
            .await
            .expect("restored completed run")
            .status,
        RunStatus::Completed
    );
}

#[tokio::test]
async fn test_chat_app_subagent_pause_resume_steer_and_cancel_controls() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp");

    let tools_reg = app.tools();
    let ctx = tools_reg.execution_context();

    let (sub_id, sub_cancel_tok, _numeric_id, _log_ring) = ctx
        .subagent_supervisor
        .spawn_subagent_compact("run_parent", "researcher", "edge0-8b", TEST_NOW_MS);

    // 1. Pause subagent cooperatively via ChatApp::pause_subagent.
    assert!(app.pause_subagent(sub_id.as_str()));
    assert_eq!(
        ctx.subagent_supervisor.get_suspend_reason(sub_id.as_str()),
        Some(SuspendReason::UserPaused)
    );
    let snap_paused = app.activity_snapshot();
    let sub_summary_paused = snap_paused
        .subagents
        .iter()
        .find(|s| s.run_id == sub_id)
        .expect("subagent summary present");
    assert_eq!(sub_summary_paused.state, "paused");

    // 2. Steer subagent via ChatApp::steer_subagent while paused.
    assert!(app.steer_subagent(sub_id.as_str(), "Focus on crash_resume.rs"));
    let notes = ctx.subagent_supervisor.pending_notes(sub_id.as_str());
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0].note, "Focus on crash_resume.rs");

    let snap_steered = app.activity_snapshot();
    let sub_summary_steered = snap_steered
        .subagents
        .iter()
        .find(|s| s.run_id == sub_id)
        .expect("subagent summary present");
    assert!(
        sub_summary_steered
            .live_delta_preview
            .contains("Focus on crash_resume.rs"),
        "expected steered preview, got: {}",
        sub_summary_steered.live_delta_preview
    );

    // 3. Resume subagent via ChatApp::resume_subagent.
    assert!(app.resume_subagent(sub_id.as_str()));
    assert_eq!(
        ctx.subagent_supervisor.get_suspend_reason(sub_id.as_str()),
        None
    );
    let snap_resumed = app.activity_snapshot();
    let sub_summary_resumed = snap_resumed
        .subagents
        .iter()
        .find(|s| s.run_id == sub_id)
        .expect("subagent summary present");
    assert_eq!(sub_summary_resumed.state, "running");

    // 4. Cancel subagent via ChatApp::cancel_subagent.
    assert!(app.cancel_subagent(sub_id).expect("cancel_subagent"));
    assert!(sub_cancel_tok.is_cancelled());
    assert_eq!(
        ctx.subagent_supervisor.run_status(sub_id.as_str()),
        Some(SubagentOutcomeStatus::CancelledByUser)
    );
}

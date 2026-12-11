// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.E.5`: End-to-End Subagent Lifecycle Wiring
//! (`SubagentSupervisor` + `RunRegistry` + `AgentActivitySnapshot` + `manage_tasks` Unified Dispatch).
//!
//! Verifies:
//! 1. `SpawnSubagentTool` (`spawn_subagent`) generates a `CompactId` (`sub_<16-hex>` via `fast_rands`).
//! 2. Every spawned subagent is registered in `DurableOrchestrator` (`AsyncTaskKind::Subagent`),
//!    `SubagentSupervisor`, and `AgentActivitySnapshot`.
//! 3. Subagent live output streams into a dedicated `64 KiB` `LogRingBuffer` and is queryable via
//!    `manage_tasks(action="logs", id="sub_<hex>")` and `manage_tasks(action="status", id="sub_<hex>")`.
//! 4. `manage_tasks(action="wait_for", handles=["sub_<hex>"])` and `manage_tasks(action="cancel", id="sub_<hex>")`
//!    route directly to `SubagentSupervisor` + `AsyncToolRuntime`.
//! 5. Cancelling a parent run calls `SubagentSupervisor::cancel_children_of(parent_run_id)` and
//!    cascades cancellation to all child and nested grandchild subagents.
#![cfg(test)]

use std::collections::HashSet;

use flm_agent::{
    Permission, Policy, SubagentRunId, Tool,
    delivery_guard::AsyncExecutionContext,
    durable::AsyncTaskKind,
    tools::{ManageTasksTool, SpawnSubagentTool},
};

#[tokio::test]
async fn test_subagent_full_lifecycle_compact_id_logs_manage_tasks_and_cascading_cancel() {
    let ctx = AsyncExecutionContext::new("run_parent_l72_e5");

    let mut perms = HashSet::new();
    perms.insert(Permission::Pure);
    perms.insert(Permission::ReadLocal);
    let spawn_tool =
        SpawnSubagentTool::new(Policy::default(), perms).with_execution_context(ctx.clone());
    let manage_tool = ManageTasksTool::new(ctx.runtime.clone(), ctx.timer_wheel.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_owner_run_id(ctx.run_id.clone());

    // 1. Spawn Subagent #1 via `SpawnSubagentTool` and verify `sub_<16-hex>` CompactId
    let spawn_out = spawn_tool
        .execute(&serde_json::json!({
            "task_description": "Audit Landlock and seccomp rules",
            "requested_capabilities": ["pure", "read_local"]
        }))
        .await
        .expect("spawn_subagent must succeed");

    assert_eq!(spawn_out["status"].as_str(), Some("spawned"));
    let sub_id_str = spawn_out["subagent_id"]
        .as_str()
        .expect("subagent_id string");
    assert!(
        sub_id_str.starts_with("sub_"),
        "subagent_id must start with 'sub_': got {sub_id_str}"
    );
    assert_eq!(
        sub_id_str.len(),
        20,
        "subagent_id must be 'sub_' + 16 lowercase hex digits (20 chars): got {sub_id_str}"
    );
    let sub_id = SubagentRunId::parse(sub_id_str).expect("valid SubagentRunId CompactId");

    // 2. Verify registration in AsyncToolRuntime / DurableOrchestrator (`AsyncTaskKind::Subagent`) and `AgentActivitySnapshot`
    let orch_tasks = ctx.runtime.list_tasks();
    assert!(
        orch_tasks.iter().any(|t| matches!(
            &t.kind,
            AsyncTaskKind::Subagent {
                subagent_run_id,
                ..
            } if sub_id == *subagent_run_id
        )),
        "DurableOrchestrator / AsyncToolRuntime must contain AsyncTaskKind::Subagent for {sub_id}"
    );

    let snap = ctx.activity_snapshot();
    assert_eq!(snap.subagents.len(), 1);
    assert_eq!(snap.subagents[0].run_id, sub_id);
    assert_eq!(snap.subagents[0].status, "running");

    // 3. Stream live output into the subagent's 64 KiB LogRingBuffer and query via `manage_tasks(logs/status)`
    let log_line = "Line 1: verified Landlock ABI v3 path_beneath rules.\nLine 2: verified process_group(0).\n";
    let total_bytes = ctx
        .subagent_supervisor
        .append_log(sub_id.as_str(), log_line)
        .expect("append_log to subagent 64 KiB LogRingBuffer");
    assert_eq!(total_bytes, log_line.len() as u64);

    let status_resp = manage_tool
        .execute(&serde_json::json!({
            "action": "status",
            "id": sub_id.as_str()
        }))
        .await
        .expect("manage_tasks status on sub_<hex>");
    assert_eq!(status_resp["kind"].as_str(), Some("subagent"));
    assert_eq!(status_resp["state"].as_str(), Some("running"));

    let logs_resp = manage_tool
        .execute(&serde_json::json!({
            "action": "logs",
            "id": sub_id.as_str(),
            "window": { "tail_lines": 5 }
        }))
        .await
        .expect("manage_tasks logs on sub_<hex>");
    assert!(
        logs_resp["logs"]
            .as_str()
            .is_some_and(|s| s.contains("verified Landlock ABI v3")),
        "manage_tasks(logs) must return output from subagent's 64 KiB LogRingBuffer"
    );

    // 4. Verify `manage_tasks(wait_for)` parks on `sub_<16-hex>`
    let wait_resp = manage_tool
        .execute(&serde_json::json!({
            "action": "wait_for",
            "handles": [sub_id.as_str()],
            "wake": "any"
        }))
        .await
        .expect("manage_tasks wait_for on sub_<hex>");
    assert_eq!(wait_resp["status"].as_str(), Some("parked"));

    // 5. Verify `manage_tasks(cancel)` on `sub_<16-hex>` routes to SubagentSupervisor::cancel
    let cancel_resp = manage_tool
        .execute(&serde_json::json!({
            "action": "cancel",
            "id": sub_id.as_str(),
            "reason": "Completed inspection early"
        }))
        .await
        .expect("manage_tasks cancel on sub_<hex>");
    assert_eq!(cancel_resp["cancelled"].as_bool(), Some(true));
    assert!(ctx.subagent_supervisor.is_run_cancelled(sub_id.as_str()));

    // 6. Spawn two new child subagents (and a nested grandchild under child A), then cancel the parent run
    let (_task_a, sub_a, tok_a, _) = ctx.spawn_subagent("Child Worker A", "fast", 16, 2_000);
    let (_task_b, _sub_b, tok_b, _) = ctx.spawn_subagent("Child Worker B", "reasoning", 16, 2_100);
    let sub_grandchild = SubagentRunId::random_hex16();
    let (tok_grandchild, _) = ctx.subagent_supervisor.spawn_subagent_run(
        sub_grandchild.as_str(),
        sub_a.as_str(),
        "Nested Grandchild Worker",
        "fast",
    );

    assert!(!tok_a.is_cancelled());
    assert!(!tok_b.is_cancelled());
    assert!(!tok_grandchild.is_cancelled());

    // Cancel the parent run -> must cascade to `sub_a`, `sub_b`, AND `sub_grandchild`!
    let cascaded = ctx.cancel_parent_run(&ctx.run_id, 3_000);
    assert!(
        cascaded.len() >= 3,
        "expected at least 3 cascaded subagent cancellation events (sub_a, sub_b, sub_grandchild), got {}",
        cascaded.len()
    );
    assert!(tok_a.is_cancelled());
    assert!(tok_b.is_cancelled());
    assert!(tok_grandchild.is_cancelled());

    let final_snap = ctx.activity_snapshot();
    for s in final_snap.subagents.iter() {
        assert_eq!(
            s.status, "cancelled",
            "all subagents in AgentActivitySnapshot must transition to 'cancelled' after parent cancellation"
        );
    }
}

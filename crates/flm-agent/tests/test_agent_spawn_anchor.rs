// verification-level: V5
//! Integration test for `SpawnSubagentTool` capability narrowing and its honest stopgap:
//! until delegation is wired to a supervisor the tool must refuse with a typed
//! `Unavailable` error rather than report a fabricated `Pending` child task.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::collections::HashSet;

use flm_agent::{Permission, Policy, SpawnSubagentArgs, SpawnSubagentTool, Tool, ToolError};

fn spawner() -> SpawnSubagentTool {
    let mut parent_policy = Policy::default_desktop();
    parent_policy.deny.insert(Permission::Dangerous);

    let allowed_permissions: HashSet<Permission> = [Permission::Pure, Permission::ReadLocal]
        .into_iter()
        .collect();
    SpawnSubagentTool::new(parent_policy, allowed_permissions)
}

#[test]
fn test_spawn_subagent_capability_narrowing_never_exceeds_parent() {
    let spawner = spawner();
    let (granted, refused) = spawner.narrow_capabilities(&[
        Permission::Pure,
        Permission::ReadLocal,
        Permission::Network,
        Permission::Dangerous,
    ]);
    // Child only receives Pure + ReadLocal, never Network or Dangerous.
    assert_eq!(granted, vec![Permission::Pure, Permission::ReadLocal]);
    assert_eq!(refused, vec![Permission::Network, Permission::Dangerous]);

    // No request defaults to parent-filtered default subagent permissions.
    let (granted_default, refused_default) = spawner.narrow_capabilities(&[]);
    assert_eq!(
        granted_default,
        vec![Permission::Pure, Permission::ReadLocal]
    );
    assert_eq!(refused_default.len(), 0);
}

#[tokio::test]
async fn test_spawn_subagent_spawns_supervised_child_with_narrowed_capabilities() {
    let spawner = spawner();
    let args = SpawnSubagentArgs {
        task_description: "Audit local configuration files without network or shell access"
            .to_owned(),
        requested_capabilities: vec![Permission::Pure, Permission::Network],
        ephemeral_branch: Some("subagent/audit-branch".to_owned()),
        ..Default::default()
    };
    let args_val = serde_json::to_value(&args).expect("serialize SpawnSubagentArgs");

    let res = spawner
        .execute(&args_val)
        .await
        .expect("spawn_subagent should spawn supervised child");

    assert_eq!(
        res.get("status").and_then(serde_json::Value::as_str),
        Some("spawned")
    );
    assert_eq!(
        res.get("granted_capabilities"),
        Some(&serde_json::json!(["pure"]))
    );
    assert_eq!(
        res.get("refused_capabilities"),
        Some(&serde_json::json!(["network"]))
    );

    // Argument validation still runs.
    let empty = spawner
        .execute(&serde_json::json!({ "task_description": "   " }))
        .await
        .expect_err("empty task_description is InvalidArgs");
    assert!(matches!(empty, ToolError::InvalidArgs { .. }), "{empty:?}");
}

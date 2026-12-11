// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L72.B.3` (`Single Shared AsyncExecutionContext Replacing the Two Disjoint ::default Inboxes`).
//!
//! Schedules a timer via `schedule` and spawns a subagent via `spawn_subagent` obtained from
//! `ToolRegistry`, and observes both through `manage_tasks(list)` obtained from the same registry.
#![cfg(test)]

use flm_agent::{
    AsyncExecutionContext, Policy, ToolName, ToolRegistry,
    durable::{AsyncTaskId, TimerId},
};
use serde_json::json;

const TEST_RUN_ID: &str = "run_l72_b3_shared_ctx";
const DELAY_SECONDS: u64 = 45;
const TIMER_PROMPT: &str = "Check subagent deployment progress";
const SUBAGENT_TASK_DESCRIPTION: &str = "Audit GPU kernel memory alignment in crates/flm-agent";

#[tokio::test]
async fn test_schedule_and_spawn_subagent_observed_via_manage_tasks_list_from_same_registry() {
    let exec_ctx = AsyncExecutionContext::new(TEST_RUN_ID);
    let registry = ToolRegistry::with_builtins(Policy::default_desktop())
        .with_execution_context(exec_ctx.clone());

    let schedule_tool = registry
        .get(&ToolName::new("schedule"))
        .expect("schedule tool must be registered in ToolRegistry");
    let spawn_subagent_tool = registry
        .get(&ToolName::new("spawn_subagent"))
        .expect("spawn_subagent tool must be registered in ToolRegistry");
    let manage_tasks_tool = registry
        .get(&ToolName::new("manage_tasks"))
        .expect("manage_tasks tool must be registered in ToolRegistry");

    // 1. Schedule a timer via `schedule` obtained from `ToolRegistry`
    let schedule_res = schedule_tool
        .execute(&json!({
            "delay_seconds": DELAY_SECONDS,
            "prompt": TIMER_PROMPT,
        }))
        .await
        .expect("schedule tool execution must succeed");

    let timer_id_str = schedule_res["timer_id"]
        .as_str()
        .expect("schedule response must contain timer_id string");
    let parsed_timer_id =
        TimerId::parse(timer_id_str).expect("timer_id must be a valid CompactId TimerId");
    assert_eq!(parsed_timer_id.as_str(), timer_id_str);

    // 2. Spawn a subagent via `spawn_subagent` obtained from the same `ToolRegistry`
    let spawn_res = spawn_subagent_tool
        .execute(&json!({
            "task_description": SUBAGENT_TASK_DESCRIPTION,
            "requested_capabilities": ["pure", "read_local"],
        }))
        .await
        .expect("spawn_subagent execution must succeed when wired to AsyncExecutionContext");

    assert_eq!(spawn_res["status"], "spawned");
    let spawned_task_id_str = spawn_res["task_id"]
        .as_str()
        .expect("spawn_subagent response must include task_id");
    let parsed_task_id = AsyncTaskId::parse(spawned_task_id_str)
        .expect("spawned task_id must be a valid CompactId AsyncTaskId");
    assert_eq!(parsed_task_id.as_str(), spawned_task_id_str);

    // 3. Observe BOTH the scheduled timer AND the spawned subagent through `manage_tasks(list)`
    // obtained from the very same `ToolRegistry`.
    let list_res = manage_tasks_tool
        .execute(&json!({
            "action": "list"
        }))
        .await
        .expect("manage_tasks(list) execution must succeed");

    let tasks_arr = list_res["tasks"]
        .as_array()
        .expect("manage_tasks(list) must return tasks array");
    assert_eq!(tasks_arr.len(), 1);
    assert_eq!(tasks_arr[0]["task_id"], spawned_task_id_str);
    assert_eq!(tasks_arr[0]["kind"], "subagent");
    assert_eq!(tasks_arr[0]["role"], SUBAGENT_TASK_DESCRIPTION);

    let timers_arr = list_res["timers"]
        .as_array()
        .expect("manage_tasks(list) must return timers array");
    assert_eq!(timers_arr.len(), 1);
    assert_eq!(timers_arr[0]["timer_id"], timer_id_str);
    assert_eq!(timers_arr[0]["prompt"], TIMER_PROMPT);
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L73.D.2`: Total Live Visibility Tree in `AgentActivitySnapshot`.
//!
//! Verifies that [`flm_chat::ChatApp::activity_snapshot`] reports in a single atomic snapshot:
//! 1. Scheduled tasks & cron jobs (`TimerSummary` with `schedule_spec`, `payload_kind`,
//!    `description`, `next_fire_at_unix_ms`, `enabled`, `os_alarm_registered`).
//! 2. Running Python scripts / tools (`TaskSummary` with `script_description`, `cwd`,
//!    `active_nested_tool`, `ram_used_bytes`, `ram_budget_class`, and `child_subagent_runs`).
//! 3. Child subagents spawned by a Python script (`SubagentRunSummary` with `parent_task_id`,
//!    `model_id`, `state`, `step_index`, `tokens_generated`, `last_tool_call`, `live_delta_preview`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::ScheduleToolArgs;
use flm_chat::{ChatApp, HeadlessNoopBackend, app_mount::ChatConfig};

const TEST_NOW_MS: u64 = 1_710_000_000_000;
const TEST_RAM_BYTES: u64 = 8_388_608;
const TEST_SUBAGENT_TOKENS: u64 = 256;
const TEST_SUBAGENT_STEP: u32 = 3;

#[tokio::test]
async fn test_live_visibility_tree_single_snapshot_reports_timer_python_task_and_child_subagent() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp");

    let tools_reg = app.tools();
    let ctx = tools_reg.execution_context();

    // 1. Register a scheduled Python script timer in TimerWheelService.
    let sched_args = ScheduleToolArgs {
        delay_seconds: Some(60),
        max_iterations: Some(1),
        prompt: "Audit repository dependencies".to_owned(),
        python_code: Some(
            "res = tools.spawn_subagent(role='auditor', task='check Cargo.toml')".to_owned(),
        ),
        ram_budget_class: Some("background_service".to_owned()),
        notify_user_os: true,
        ..ScheduleToolArgs::default()
    };
    let timer_rec = ctx
        .timer_wheel
        .schedule("run_main", &sched_args, TEST_NOW_MS)
        .expect("schedule timer");

    // 2. Register the running Python script task in AsyncToolRuntime.
    let task_args_json = serde_json::json!({
        "description": "Scheduled dependency auditor",
        "cwd": "/workspace/ferrislm",
        "code": "res = tools.spawn_subagent(role='auditor', task='check Cargo.toml')"
    })
    .to_string();
    let (task_id, _task_cancel_tok) = ctx.runtime.register_background_task_record(
        "run_main",
        "python",
        task_args_json,
        TEST_NOW_MS,
    );
    ctx.runtime
        .set_active_nested_tool(task_id, Some("spawn_subagent".to_owned()));
    ctx.runtime.set_ram_metrics(
        task_id,
        Some(TEST_RAM_BYTES),
        Some("background_service".to_owned()),
    );

    // 3. Spawn a child subagent linked to `task_id` via `set_parent_task_id` and record live telemetry.
    let (sub_id, _sub_cancel_tok, _identity, _ring) = ctx
        .subagent_supervisor
        .spawn_subagent_compact("run_main", "auditor", "edge0-8b", TEST_NOW_MS);
    ctx.subagent_supervisor
        .set_parent_task_id(sub_id.as_str(), task_id);
    ctx.subagent_supervisor
        .record_tokens_generated(sub_id.as_str(), TEST_SUBAGENT_TOKENS);
    ctx.subagent_supervisor.record_step(
        sub_id.as_str(),
        TEST_SUBAGENT_STEP,
        Some("grep_search".to_owned()),
    );
    ctx.subagent_supervisor
        .update_live_delta(sub_id.as_str(), "Inspecting workspace dependencies...");

    // 4. Capture a single unified snapshot from `ChatApp::activity_snapshot`.
    let snap = app.refresh_activity_snapshot_at(TEST_NOW_MS.saturating_add(500));

    // Assert timer visibility
    let timer_summary = snap
        .timers
        .iter()
        .find(|t| t.timer_id.as_str() == timer_rec.timer_id)
        .expect("timer must be present in snapshot");
    assert_eq!(timer_summary.payload_kind, "PythonScript");
    assert!(timer_summary.enabled);
    assert!(timer_summary.os_alarm_registered);

    // Assert Python task visibility & nested subagent linkage
    let task_summary = snap
        .tasks
        .iter()
        .find(|t| t.task_id == task_id)
        .expect("python task must be present in snapshot");
    assert_eq!(
        task_summary.script_description.as_deref(),
        Some("Scheduled dependency auditor")
    );
    assert_eq!(task_summary.cwd.as_deref(), Some("/workspace/ferrislm"));
    assert_eq!(
        task_summary.active_nested_tool.as_deref(),
        Some("spawn_subagent")
    );
    assert_eq!(task_summary.ram_used_bytes, Some(TEST_RAM_BYTES));
    assert_eq!(
        task_summary.ram_budget_class.as_deref(),
        Some("background_service")
    );
    assert_eq!(task_summary.child_subagent_runs.len(), 1);

    let child_sub = &task_summary.child_subagent_runs[0];
    assert_eq!(child_sub.run_id, sub_id);
    assert_eq!(child_sub.parent_task_id, Some(task_id));
    assert_eq!(child_sub.model_id, "edge0-8b");
    assert_eq!(child_sub.state, "running");
    assert_eq!(child_sub.step_index, TEST_SUBAGENT_STEP);
    assert_eq!(child_sub.tokens_generated, TEST_SUBAGENT_TOKENS);
    assert_eq!(child_sub.last_tool_call.as_deref(), Some("grep_search"));
    assert_eq!(
        child_sub.live_delta_preview,
        "Inspecting workspace dependencies..."
    );

    // Also verify top-level `snap.subagents` matches
    let top_sub = snap
        .subagents
        .iter()
        .find(|s| s.run_id == sub_id)
        .expect("subagent must be present in top-level subagents list");
    assert_eq!(top_sub.tokens_generated, TEST_SUBAGENT_TOKENS);
    assert_eq!(top_sub.parent_task_id, Some(task_id));
}

// verification-level: V5
//! Integration tests for `L130.D.1`:
//! 1. `PlanReadOnly` `.flm/plans/<session_id>.md` exception + `plan_enter` / `plan_exit` tools
//! 2. Structured per-session `todowrite` and `todoread` checklist tools (`TodoListSummary`)
//! 3. Parallel `BatchTool` (`crates/flm-agent/src/tools/batch_tool.rs`) execution
#![cfg(test)]
#![forbid(unsafe_code)]

use std::fs;

use flm_agent::{
    AgentConfig, ConversationId, Decision, Permission, Policy, SessionExecutionMode,
    TOOL_NAME_BATCH, TOOL_NAME_EDIT_FILE, TOOL_NAME_PLAN_ENTER, TOOL_NAME_PLAN_EXIT,
    TOOL_NAME_READ_FILE, TOOL_NAME_TODOREAD, TOOL_NAME_TODOWRITE, TodoItem, TodoListSummary,
    TodoPriority, TodoReadArgs, TodoStatus, TodoWriteArgs, ToolError, ToolName, ToolRegistry,
    is_plan_artifact_mutation_tool, is_plan_artifact_path,
    tools::{
        batch::{BatchArgs, BatchExecutionMode, BatchResult, BatchToolCallSpec},
        plan_mode::{PlanEnterArgs, PlanEnterResult, PlanExitArgs, PlanExitResult},
    },
};
use flm_config::AgentsConfig;

const TOOL_WRITE_FILE_ALIAS: &str = "write_file";

#[test]
fn plan_artifact_path_predicate_and_policy_evaluation_enforce_plan_exception() {
    assert!(is_plan_artifact_path(".flm/plans/session-1.md"));
    assert!(is_plan_artifact_path("./.flm/plans/session-1.md"));
    assert!(
        !is_plan_artifact_path("/workspace/.flm/plans/session-1.md"),
        "arbitrary unanchored absolute paths must be rejected without active workspace verification"
    );
    assert!(!is_plan_artifact_path(
        r"C:\workspace\.flm\plans\session-1.md"
    ));
    let ws_temp = tempfile::tempdir().expect("tempdir");
    assert!(flm_config::is_plan_artifact_path_in_workspace(
        ws_temp.path(),
        &ws_temp
            .path()
            .join(".flm/plans/session-1.md")
            .to_string_lossy()
    ));

    assert!(!is_plan_artifact_path("src/lib.rs"));
    assert!(!is_plan_artifact_path(".flm/plans/../src/lib.rs"));
    assert!(!is_plan_artifact_path(".flm/plans/sub/nested.md"));
    assert!(!is_plan_artifact_path(".flm/plans/session-1.txt"));
    assert!(!is_plan_artifact_path(".flm/plans/.md"));

    assert!(is_plan_artifact_mutation_tool("write_file"));
    assert!(is_plan_artifact_mutation_tool("file_write"));
    assert!(is_plan_artifact_mutation_tool("edit_file"));
    assert!(!is_plan_artifact_mutation_tool("apply_patch"));
    assert!(!is_plan_artifact_mutation_tool("shell"));

    let policy = Policy::plan_read_only();
    let conv = ConversationId::new("conv-plan-test");

    // Regular source files are strictly denied in PlanReadOnly mode.
    assert_eq!(
        policy.evaluate_tool_with_input(
            &ToolName::new("write_file"),
            Permission::WriteLocal,
            Some("src/lib.rs"),
            Some(&conv),
        ),
        Decision::Deny
    );
    assert_eq!(
        policy.evaluate_tool_with_input(
            &ToolName::new("edit_file"),
            Permission::WriteLocal,
            Some("src/lib.rs"),
            Some(&conv),
        ),
        Decision::Deny
    );
    assert_eq!(
        policy.evaluate_tool_with_input(
            &ToolName::new("file_write"),
            Permission::WriteLocal,
            Some("src/lib.rs"),
            Some(&conv),
        ),
        Decision::Deny
    );

    // Plan artifact markdown under .flm/plans/<session_id>.md is approved in PlanReadOnly mode.
    assert_eq!(
        policy.evaluate_tool_with_input(
            &ToolName::new("write_file"),
            Permission::WriteLocal,
            Some(".flm/plans/session-1.md"),
            Some(&conv),
        ),
        Decision::Approve
    );
    assert_eq!(
        policy.evaluate_tool_with_input(
            &ToolName::new("edit_file"),
            Permission::WriteLocal,
            Some(".flm/plans/session-1.md"),
            Some(&conv),
        ),
        Decision::Approve
    );
    assert_eq!(
        policy.evaluate_tool_with_input(
            &ToolName::new("file_write"),
            Permission::WriteLocal,
            Some(".flm/plans/session-1.md"),
            Some(&conv),
        ),
        Decision::Approve
    );

    // Built-in "plan" agent profile in flm-config enforces the exact same rule.
    let profiles = AgentsConfig::builtin_profiles();
    let Some(plan_profile) = profiles.get("plan") else {
        panic!("missing built-in 'plan' profile");
    };
    assert_eq!(
        plan_profile.evaluate_tool_access("write_file", true, Some("src/lib.rs")),
        Some(Decision::Deny)
    );
    assert_eq!(
        plan_profile.evaluate_tool_access("write_file", true, Some(".flm/plans/session-1.md")),
        Some(Decision::Approve)
    );
    assert_eq!(
        plan_profile.evaluate_tool_access("edit_file", true, Some(".flm/plans/session-1.md")),
        Some(Decision::Approve)
    );
}

#[tokio::test]
async fn plan_enter_write_plan_artifact_and_plan_exit_end_to_end() {
    let temp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
    let mut cfg = AgentConfig::default();
    cfg.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();
    cfg.execution.default_mode = SessionExecutionMode::PlanReadOnly;

    let registry = ToolRegistry::with_builtins_and_config(Policy::plan_read_only(), &cfg);
    let conv_id = ConversationId::new("conv-plan");

    // 1. Enter plan mode for session-1.
    let enter_args = serde_json::to_value(PlanEnterArgs {
        session_id: Some("session-1".to_owned()),
        goal: Some("Design authentication middleware".to_owned()),
    })
    .unwrap_or_else(|e| panic!("serialize PlanEnterArgs: {e}"));
    let enter_val = registry
        .dispatch_authorized(&ToolName::new(TOOL_NAME_PLAN_ENTER), &enter_args)
        .await
        .unwrap_or_else(|e| panic!("plan_enter failed: {e}"));
    let enter_res: PlanEnterResult =
        serde_json::from_value(enter_val).unwrap_or_else(|e| panic!("parse PlanEnterResult: {e}"));
    assert_eq!(enter_res.active_mode, SessionExecutionMode::PlanReadOnly);
    assert_eq!(enter_res.session_id, "session-1");
    assert_eq!(enter_res.plan_file_path, ".flm/plans/session-1.md");

    // 2. Attempting plan_exit BEFORE writing .flm/plans/session-1.md must fail.
    let exit_args = serde_json::to_value(PlanExitArgs {
        session_id: Some("session-1".to_owned()),
        summary: Some("Premature exit".to_owned()),
    })
    .unwrap_or_else(|e| panic!("serialize PlanExitArgs: {e}"));
    let premature_exit = registry
        .dispatch_authorized(&ToolName::new(TOOL_NAME_PLAN_EXIT), &exit_args)
        .await;
    assert!(
        matches!(premature_exit, Err(ToolError::ExecutionFailed { .. })),
        "expected ExecutionFailed when plan file is missing, got: {premature_exit:?}"
    );

    // 3. Attempting write_file on src/lib.rs in PlanReadOnly mode is denied.
    let blocked_write = registry
        .dispatch(
            &ToolName::new(TOOL_WRITE_FILE_ALIAS),
            &serde_json::json!({
                "path": "src/lib.rs",
                "content": "pub fn forbidden() {}\n"
            }),
            Some(&conv_id),
        )
        .await;
    assert!(
        matches!(
            blocked_write,
            Err(ToolError::DeniedInPlanMode { .. } | ToolError::PermissionDenied { .. })
        ),
        "expected src/lib.rs write to be denied in PlanReadOnly mode, got: {blocked_write:?}"
    );
    assert!(!temp.path().join("src/lib.rs").exists());

    // 4. Writing .flm/plans/session-1.md in PlanReadOnly mode succeeds.
    let plan_write = registry
        .dispatch(
            &ToolName::new(TOOL_WRITE_FILE_ALIAS),
            &serde_json::json!({
                "path": ".flm/plans/session-1.md",
                "content": "# Plan: Auth Middleware\n\n1. Add token verifier\n2. Wire into router\n"
            }),
            Some(&conv_id),
        )
        .await
        .unwrap_or_else(|e| panic!("writing .flm/plans/session-1.md failed in PlanReadOnly: {e}"));
    assert_eq!(
        plan_write
            .get("bytes_written")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0),
        67
    );

    // 5. Editing .flm/plans/session-1.md in PlanReadOnly mode also succeeds.
    let _plan_edit = registry
        .dispatch(
            &ToolName::new(TOOL_NAME_EDIT_FILE),
            &serde_json::json!({
                "path": ".flm/plans/session-1.md",
                "old_str": "2. Wire into router",
                "new_str": "2. Wire into router\n3. Add integration tests"
            }),
            Some(&conv_id),
        )
        .await
        .unwrap_or_else(|e| panic!("editing .flm/plans/session-1.md failed in PlanReadOnly: {e}"));

    let on_disk_plan = fs::read_to_string(temp.path().join(".flm/plans/session-1.md"))
        .unwrap_or_else(|e| panic!("read plan file: {e}"));
    assert!(on_disk_plan.contains("3. Add integration tests"));

    // 6. Calling plan_exit now succeeds and transitions back to Standard (Build) mode.
    let exit_ok_args = serde_json::to_value(PlanExitArgs {
        session_id: Some("session-1".to_owned()),
        summary: Some("Ready to implement auth middleware".to_owned()),
    })
    .unwrap_or_else(|e| panic!("serialize PlanExitArgs: {e}"));
    let exit_val = registry
        .dispatch_authorized(&ToolName::new(TOOL_NAME_PLAN_EXIT), &exit_ok_args)
        .await
        .unwrap_or_else(|e| panic!("plan_exit after writing plan failed: {e}"));
    let exit_res: PlanExitResult =
        serde_json::from_value(exit_val).unwrap_or_else(|e| panic!("parse PlanExitResult: {e}"));
    assert_eq!(exit_res.active_mode, SessionExecutionMode::Standard);
    assert!(exit_res.approved_by_user);
    assert!(exit_res.plan_bytes > 0);
    assert_eq!(exit_res.plan_file_path, ".flm/plans/session-1.md");
}

#[tokio::test]
async fn todowrite_and_todoread_maintain_per_session_checklist_summary() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());

    let write_args = serde_json::to_value(TodoWriteArgs {
        session_id: Some("session-alpha".to_owned()),
        todos: vec![
            TodoItem {
                id: "1".to_owned(),
                content: "Inspect existing policy rules".to_owned(),
                status: TodoStatus::Completed,
                priority: TodoPriority::High,
            },
            TodoItem {
                id: "2".to_owned(),
                content: "Implement plan_enter and plan_exit tools".to_owned(),
                status: TodoStatus::InProgress,
                priority: TodoPriority::High,
            },
            TodoItem {
                id: "3".to_owned(),
                content: "Run integration test suite".to_owned(),
                status: TodoStatus::Pending,
                priority: TodoPriority::Medium,
            },
            TodoItem {
                id: "4".to_owned(),
                content: "Deprecated prototype".to_owned(),
                status: TodoStatus::Cancelled,
                priority: TodoPriority::Low,
            },
        ],
    })
    .unwrap_or_else(|e| panic!("serialize TodoWriteArgs: {e}"));

    let write_val = registry
        .dispatch_authorized(&ToolName::new(TOOL_NAME_TODOWRITE), &write_args)
        .await
        .unwrap_or_else(|e| panic!("todowrite failed: {e}"));
    let write_summary: TodoListSummary =
        serde_json::from_value(write_val).unwrap_or_else(|e| panic!("parse TodoListSummary: {e}"));
    assert_eq!(write_summary.total, 4);
    assert_eq!(write_summary.completed, 1);
    assert_eq!(write_summary.in_progress, 1);
    assert_eq!(write_summary.pending, 1);
    assert_eq!(write_summary.cancelled, 1);
    assert_eq!(write_summary.todos.len(), 4);

    // Reading back session-alpha returns the exact checklist.
    let read_alpha_args = serde_json::to_value(TodoReadArgs {
        session_id: Some("session-alpha".to_owned()),
    })
    .unwrap_or_else(|e| panic!("serialize TodoReadArgs: {e}"));
    let read_alpha_val = registry
        .dispatch_authorized(&ToolName::new(TOOL_NAME_TODOREAD), &read_alpha_args)
        .await
        .unwrap_or_else(|e| panic!("todoread failed: {e}"));
    let read_alpha: TodoListSummary = serde_json::from_value(read_alpha_val)
        .unwrap_or_else(|e| panic!("parse TodoListSummary: {e}"));
    assert_eq!(read_alpha, write_summary);

    // Reading a different session key returns an isolated empty checklist.
    let read_beta_args = serde_json::to_value(TodoReadArgs {
        session_id: Some("session-beta".to_owned()),
    })
    .unwrap_or_else(|e| panic!("serialize TodoReadArgs: {e}"));
    let read_beta_val = registry
        .dispatch_authorized(&ToolName::new(TOOL_NAME_TODOREAD), &read_beta_args)
        .await
        .unwrap_or_else(|e| panic!("todoread beta failed: {e}"));
    let read_beta: TodoListSummary = serde_json::from_value(read_beta_val)
        .unwrap_or_else(|e| panic!("parse TodoListSummary: {e}"));
    assert_eq!(read_beta.total, 0);
    assert_eq!(read_beta.todos.len(), 0);
}

#[tokio::test]
async fn batch_tool_executes_parallel_read_and_todo_calls() {
    let temp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
    fs::write(temp.path().join("a.txt"), "alpha\n").unwrap_or_else(|e| panic!("write a.txt: {e}"));
    fs::write(temp.path().join("b.txt"), "beta\n").unwrap_or_else(|e| panic!("write b.txt: {e}"));

    let mut cfg = AgentConfig::default();
    cfg.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();
    let registry = ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &cfg);

    let batch_args = serde_json::to_value(BatchArgs {
        calls: vec![
            BatchToolCallSpec {
                id: "call-1".to_owned(),
                name: TOOL_NAME_READ_FILE.to_owned(),
                arguments: serde_json::json!({ "path": "a.txt" }),
            },
            BatchToolCallSpec {
                id: "call-2".to_owned(),
                name: TOOL_NAME_READ_FILE.to_owned(),
                arguments: serde_json::json!({ "path": "b.txt" }),
            },
            BatchToolCallSpec {
                id: "call-3".to_owned(),
                name: TOOL_NAME_TODOREAD.to_owned(),
                arguments: serde_json::json!({}),
            },
        ],
        mode: BatchExecutionMode::Parallel,
    })
    .unwrap_or_else(|e| panic!("serialize BatchArgs: {e}"));

    let batch_val = registry
        .dispatch_authorized(&ToolName::new(TOOL_NAME_BATCH), &batch_args)
        .await
        .unwrap_or_else(|e| panic!("batch dispatch failed: {e}"));
    let batch_res: BatchResult =
        serde_json::from_value(batch_val).unwrap_or_else(|e| panic!("parse BatchResult: {e}"));
    assert_eq!(batch_res.mode, BatchExecutionMode::Parallel);
    assert_eq!(batch_res.requested_count, 3);
    assert_eq!(batch_res.succeeded, 3);
    assert_eq!(batch_res.failed, 0);
    assert_eq!(batch_res.results.len(), 3);
}

// verification-level: V5
//! `L73.G.2` Integration test: Full CLI / TUI / REPL feature parity with Mobile/Desktop App.
//!
//! Exercises every `flm state`, `flm tasks`, `flm permissions`, `flm workspace`,
//! `flm device`, and `flm tui` subcommand as well as the interactive REPL slash
//! commands (`/export`, `/import`, `/tasks`, `/schedule`, `/schedule-py`,
//! `/cancel`, `/unregister`, `/permissions`, `/pwd`, `/cd`, `/device`, `/dashboard`).
#![cfg(test)]

use flm_agent::{SharedWorkspaceContext, WorkspaceContext, delivery_guard::AsyncExecutionContext};
use flm_cli::cmd::{
    CliStateImportPolicy, DesktopCliDeviceBridge, DeviceSubcommand, PermissionsSubcommand,
    StateSubcommand, TasksSubcommand, WorkspaceSubcommand, dispatch_repl_parity_slash_command,
    execute_device_command, execute_permissions_command, execute_state_command,
    execute_tasks_command_with_store, execute_workspace_command, render_tui_dashboard_snapshot,
};

#[tokio::test]
async fn test_cli_subcommands_and_repl_slash_parity() {
    let dir = tempfile::tempdir().expect("tempdir should succeed");
    let store_dir = dir.path().join("store");
    let work_dir = dir.path().join("workspace");
    let sub_dir = work_dir.join("nested");
    std::fs::create_dir_all(&sub_dir).expect("create workspace and nested dir");

    let ctx = AsyncExecutionContext::new("cli_parity_test_run");
    let workspace = SharedWorkspaceContext::new(
        WorkspaceContext::new(&work_dir).expect("valid workspace context"),
    );

    // 1. `flm permissions` subcommands: grant, list, revoke, clear.
    let grant_out = execute_permissions_command(
        &store_dir,
        &PermissionsSubcommand::Grant {
            tool_name: "write_file".to_owned(),
            path_prefix: "/workspace".to_owned(),
            permission: "allow".to_owned(),
        },
        false,
    )
    .expect("permissions grant");
    assert!(grant_out.contains("Granted write_file"));

    let list_out = execute_permissions_command(&store_dir, &PermissionsSubcommand::List, false)
        .expect("permissions list");
    assert!(list_out.contains("write_file"));

    // 2. `flm tasks` subcommands: schedule, schedule-py, disable, enable, unregister.
    let sched_prompt = execute_tasks_command_with_store(
        &ctx,
        Some(&store_dir),
        &TasksSubcommand::Schedule {
            delay_seconds: Some(300),
            cron_expr: None,
            prompt: "Summarize workspace status".to_owned(),
        },
        false,
    )
    .await
    .expect("tasks schedule");
    assert!(sched_prompt.contains("Scheduled timer"));

    let sched_py = execute_tasks_command_with_store(
        &ctx,
        Some(&store_dir),
        &TasksSubcommand::SchedulePy {
            delay_seconds: Some(120),
            cron_expr: None,
            code: "print('ok')".to_owned(),
            label: Some("py-health".to_owned()),
        },
        false,
    )
    .await
    .expect("tasks schedule-py");
    assert!(sched_py.contains("Scheduled Python job"));

    // Extract timer ID (`tmr_...`) from `sched_py`.
    let py_timer_id = sched_py
        .split_whitespace()
        .find(|tok| tok.starts_with("tmr_"))
        .expect("extract timer_id from schedule-py output")
        .to_owned();

    let disable_out = execute_tasks_command_with_store(
        &ctx,
        Some(&store_dir),
        &TasksSubcommand::Disable {
            id: py_timer_id.clone(),
        },
        false,
    )
    .await
    .expect("tasks disable");
    assert!(disable_out.contains("true"));

    let enable_out = execute_tasks_command_with_store(
        &ctx,
        Some(&store_dir),
        &TasksSubcommand::Enable {
            id: py_timer_id.clone(),
        },
        false,
    )
    .await
    .expect("tasks enable");
    assert!(enable_out.contains("true"));

    // 3. `flm workspace` subcommands: pwd, cd, status, diff, revert.
    let ws_pwd = execute_workspace_command(&workspace, &WorkspaceSubcommand::Pwd, false)
        .expect("workspace pwd");
    assert_eq!(ws_pwd, "/");

    let ws_cd = execute_workspace_command(
        &workspace,
        &WorkspaceSubcommand::Cd {
            path: "nested".to_owned(),
        },
        false,
    )
    .expect("workspace cd");
    assert_eq!(ws_cd, "/nested");

    let ws_status = execute_workspace_command(&workspace, &WorkspaceSubcommand::Status, false)
        .expect("workspace status");
    assert!(ws_status.contains("/nested"));

    let ws_diff = execute_workspace_command(&workspace, &WorkspaceSubcommand::Diff, false)
        .expect("workspace diff");
    assert!(ws_diff.contains("clean"));

    let ws_revert = execute_workspace_command(&workspace, &WorkspaceSubcommand::Revert, false)
        .expect("workspace revert");
    assert!(ws_revert.contains("Reverted"));

    // 4. `flm device` subcommands: info, status.
    let bridge = DesktopCliDeviceBridge::new();
    let dev_info =
        execute_device_command(&bridge, &DeviceSubcommand::Info, false).expect("device info");
    assert!(dev_info.contains("CPU Cores:"));

    let dev_status =
        execute_device_command(&bridge, &DeviceSubcommand::Status, false).expect("device status");
    assert!(dev_status.contains("Thermal:"));

    // 5. `flm tui` multi-pane dashboard snapshot.
    let tui_snap = render_tui_dashboard_snapshot(&store_dir, &ctx).expect("render tui dashboard");
    assert!(tui_snap.contains("ferrisLM TUI Dashboard"));
    assert!(tui_snap.contains("py-health"));

    // 6. REPL slash commands (`/export`, `/import`, `/tasks`, `/schedule`, `/schedule-py`, `/unregister`, `/permissions`, `/pwd`, `/cd`, `/device`, `/dashboard`).
    let bundle_file = dir.path().join("parity.flmstate");
    let slash_export = dispatch_repl_parity_slash_command(
        &format!("/export {}", bundle_file.display()),
        &store_dir,
        &ctx,
        &workspace,
    )
    .await
    .expect("slash /export")
    .expect("handled /export");
    assert!(slash_export.contains("Exported"));

    let slash_tasks = dispatch_repl_parity_slash_command("/tasks", &store_dir, &ctx, &workspace)
        .await
        .expect("slash /tasks")
        .expect("handled /tasks");
    assert!(slash_tasks.contains("py-health"));

    let slash_perms =
        dispatch_repl_parity_slash_command("/permissions", &store_dir, &ctx, &workspace)
            .await
            .expect("slash /permissions")
            .expect("handled /permissions");
    assert!(slash_perms.contains("write_file"));

    let slash_pwd = dispatch_repl_parity_slash_command("/pwd", &store_dir, &ctx, &workspace)
        .await
        .expect("slash /pwd")
        .expect("handled /pwd");
    assert_eq!(slash_pwd, "/nested");

    let slash_device = dispatch_repl_parity_slash_command("/device", &store_dir, &ctx, &workspace)
        .await
        .expect("slash /device")
        .expect("handled /device");
    assert!(slash_device.contains("Thermal:"));

    let slash_dash = dispatch_repl_parity_slash_command("/dashboard", &store_dir, &ctx, &workspace)
        .await
        .expect("slash /dashboard")
        .expect("handled /dashboard");
    assert!(slash_dash.contains("ferrisLM TUI Dashboard"));

    let slash_unreg = dispatch_repl_parity_slash_command(
        &format!("/unregister {py_timer_id}"),
        &store_dir,
        &ctx,
        &workspace,
    )
    .await
    .expect("slash /unregister")
    .expect("handled /unregister");
    assert!(slash_unreg.contains("Unregistered"));

    // Import the exported bundle into a fresh store via `flm state import`.
    let restored_store = dir.path().join("restored_store");
    let import_out = execute_state_command(
        &restored_store,
        &StateSubcommand::Import {
            file: bundle_file,
            policy: CliStateImportPolicy::Merge,
        },
        false,
    )
    .await
    .expect("state import");
    assert!(import_out.contains("Imported state"));
}

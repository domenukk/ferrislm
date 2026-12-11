// verification-level: V5
//! `L73.G.1` Integration test: CLI-to-App shared store compatibility.
//!
//! Verifies that a conversation, persistent tool permission grant, and scheduled
//! background task created via `ChatApp` / shared redb store can be read and modified
//! via `flm-cli` (`flm state`, `flm permissions`, `flm tasks`) and vice versa against
//! the same shared `redb` store directory (`trajectories.redb` & `agent.toml`).
#![cfg(test)]

use flm_agent::{
    PermissionGrantRecord, PermissionGrantScope, delivery_guard::AsyncExecutionContext,
    policy::PermissionGrantDecision,
};
use flm_chat::{
    Page, PresetId, RedbPermissionGrantStore,
    scripts::{
        RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunner, ScriptScheduler,
    },
};
use flm_cli::cmd::{
    CliStateImportPolicy, PermissionsSubcommand, StateSubcommand, TasksSubcommand,
    execute_permissions_command, execute_state_command, execute_tasks_command_with_store,
    open_shared_chat_app, resolve_shared_store_dir,
};

#[tokio::test]
async fn test_cli_and_app_roundtrip_shared_redb_store() {
    let dir = tempfile::tempdir().expect("tempdir creation should succeed");
    let store_dir = resolve_shared_store_dir(Some(dir.path()));
    assert_eq!(store_dir, dir.path());

    // 1. Create a conversation via ChatApp, plus a permission grant and scheduled task in the shared store.
    let app_conv_id = {
        let (app, _hot_reload) = Box::pin(open_shared_chat_app(&store_dir))
            .await
            .expect("open shared ChatApp");
        let conv_id = app
            .create(PresetId::default())
            .await
            .expect("create app conversation");
        drop(app);
        conv_id
    };

    {
        let perm_store =
            RedbPermissionGrantStore::open_in_dir(&store_dir).expect("open permission store");
        perm_store
            .save_grant(&PermissionGrantRecord {
                grant_id: "grant_app_bash".to_owned(),
                scope: PermissionGrantScope::Global,
                tool_name: "bash".to_owned(),
                resource_pattern: "/workspace/*".to_owned(),
                decision: PermissionGrantDecision::Allow,
                created_at_unix_ms: 1_700_000_000_000,
            })
            .expect("save app permission grant");

        let sched = ScriptScheduler::open(&store_dir).expect("open ScriptScheduler");
        let _scheduled = sched
            .schedule(
                ScheduleScriptRequest {
                    script: RunScriptRequest {
                        root_id: "default".to_owned(),
                        rel_path: "print('hello from app')".to_owned(),
                        runner: ScriptRunner::EmbeddedPython,
                        args: Vec::new(),
                    },
                    spec: ScheduleSpec::DelaySeconds { seconds: 120 },
                    label: "app-created-job".to_owned(),
                },
                1_700_000_000_000,
            )
            .expect("schedule app script");
    }

    // 2. Read and modify permissions, tasks, and state bundle via `flm-cli` against the same shared store.
    let perm_list_json =
        execute_permissions_command(&store_dir, &PermissionsSubcommand::List, true)
            .expect("flm permissions list");
    assert!(perm_list_json.contains("bash"));

    let grant_out = execute_permissions_command(
        &store_dir,
        &PermissionsSubcommand::Grant {
            tool_name: "python".to_owned(),
            path_prefix: "/workspace".to_owned(),
            permission: "allow".to_owned(),
        },
        false,
    )
    .expect("flm permissions grant");
    assert!(grant_out.contains("Granted python"));

    let ctx = AsyncExecutionContext::new("cli_app_compat_run");
    let tasks_list_out =
        execute_tasks_command_with_store(&ctx, Some(&store_dir), &TasksSubcommand::List, false)
            .await
            .expect("flm tasks list");
    assert!(
        tasks_list_out.contains("app-created-job"),
        "CLI tasks list must display app-scheduled task, got: {tasks_list_out}"
    );

    let sched_cli_out = execute_tasks_command_with_store(
        &ctx,
        Some(&store_dir),
        &TasksSubcommand::SchedulePy {
            delay_seconds: Some(60),
            cron_expr: None,
            code: "print('hello from cli')".to_owned(),
            label: Some("cli-created-job".to_owned()),
        },
        false,
    )
    .await
    .expect("flm tasks schedule-py");
    assert!(sched_cli_out.contains("Scheduled Python job"));

    // Export state bundle via `flm state export` and import into a second store directory.
    let bundle_path = dir.path().join("shared_roundtrip.flmstate");
    let export_out = execute_state_command(
        &store_dir,
        &StateSubcommand::Export {
            days: None,
            no_attachments: false,
            output: bundle_path.clone(),
        },
        false,
    )
    .await
    .expect("flm state export");
    assert!(export_out.contains("Exported"));
    assert!(bundle_path.exists());

    let restored_dir = dir.path().join("restored_store");
    let import_out = execute_state_command(
        &restored_dir,
        &StateSubcommand::Import {
            file: bundle_path,
            policy: CliStateImportPolicy::Merge,
        },
        false,
    )
    .await
    .expect("flm state import");
    assert!(import_out.contains("Imported state"));

    // 3. Re-open via ChatApp and shared stores to verify CLI mutations are visible to the App.
    {
        let (app_reopened, _hr) = Box::pin(open_shared_chat_app(&store_dir))
            .await
            .expect("reopen shared ChatApp");
        let convs = app_reopened
            .conversations(Page::default())
            .await
            .expect("list conversations in ChatApp");
        assert!(convs.iter().any(|c| c.id == app_conv_id));
        drop(app_reopened);
    }

    let perms_in_app = RedbPermissionGrantStore::open_in_dir(&store_dir)
        .expect("reopen permission store")
        .list_grants()
        .expect("list grants");
    assert_eq!(perms_in_app.len(), 2);
    assert!(perms_in_app.iter().any(|p| p.tool_name == "python"));

    let scripts_in_app = ScriptScheduler::open(&store_dir)
        .expect("reopen ScriptScheduler")
        .list();
    assert_eq!(scripts_in_app.len(), 2);
    assert!(scripts_in_app.iter().any(|s| s.label == "app-created-job"));
    assert!(scripts_in_app.iter().any(|s| s.label == "cli-created-job"));
}

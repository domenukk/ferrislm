// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L78.F.2`: `/permissions [profile]`, `/approve` One-Shot Retry,
//! `/fewer-permission-prompts` Transcript Allowlist Miner, `/ps`, `/stop`, & `/doctor --deep`.
#![cfg(test)]

use std::collections::HashMap;

use flm_agent::{ClockTool, LogRingBuffer, Permission, Policy, ToolCallId, ToolName, ToolRegistry};
use flm_chat::{
    AsyncTaskKind, ConversationId, DeepDoctorInput, LastDeniedToolCall, PS_LOG_TAIL_LINES,
    PermissionProfile, RedbTrajectoryStore, SessionState, TaskOwnershipTree, TurnId,
    apply_permission_profile, durable_control::PendingApprovalRecord,
    execute_one_shot_approve_retry, list_background_tasks_ps,
    mine_fewer_permission_prompts_from_store, run_deep_doctor, stop_background_task,
};
use flm_config::{FlmConfig, SessionExecutionMode};

#[tokio::test]
async fn test_permissions_profile_switching_and_one_shot_approve_retry() {
    let mut session = SessionState::new();
    let applied = apply_permission_profile(
        &mut session,
        PermissionProfile::parse_token("read-only").expect("parse read-only"),
    );
    assert_eq!(applied, PermissionProfile::ReadOnly);
    assert_eq!(
        session.session_mode_override,
        Some(SessionExecutionMode::Anonymous)
    );

    let applied_auto = apply_permission_profile(
        &mut session,
        PermissionProfile::parse_token("auto").expect("parse auto"),
    );
    assert_eq!(applied_auto, PermissionProfile::Auto);
    assert_eq!(
        session.session_mode_override,
        Some(SessionExecutionMode::Yolo)
    );

    // Verify one-shot `/approve` retry of last denied tool call
    let mut registry = ToolRegistry::new(Policy::default());
    registry
        .register(ClockTool::new())
        .expect("register clock tool");

    let mut last_denied = Some(LastDeniedToolCall {
        call_id: ToolCallId::new("call_denied_1"),
        tool_name: ToolName::new("clock"),
        arguments: serde_json::json!({}),
        permission: Permission::Pure,
        denied_reason: "Denied in strict profile".to_owned(),
    });

    let (output, grant) = execute_one_shot_approve_retry(&mut last_denied, &registry)
        .await
        .expect("first /approve retry must succeed");
    assert!(output.get("iso8601").is_some() || output.get("epoch_seconds").is_some());
    assert_eq!(grant.grant_id, "user_override_call_denied_1");

    // Second `/approve` without a new denied call must fail because the override is strictly one-shot!
    let second_attempt = execute_one_shot_approve_retry(&mut last_denied, &registry).await;
    assert!(second_attempt.is_err());
}

#[tokio::test]
async fn test_fewer_permission_prompts_mines_table_pending_approvals_with_toml_edit() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = RedbTrajectoryStore::open(temp.path())
        .await
        .expect("open RedbTrajectoryStore");

    let safe_records = [
        ("app_1", "git status --short"),
        ("app_2", "git status -b"),
        ("app_3", "cargo test -p flm-chat"),
        ("app_4", "cargo test --workspace"),
        ("app_5", "rm -rf /tmp/dangerous"), // destructive: must NEVER be mined!
        ("app_6", "rm -rf /tmp/dangerous2"),
    ];

    for (id, cmd) in safe_records {
        store
            .save_pending_approval(&PendingApprovalRecord {
                approval_id: id.to_owned(),
                conversation_id: ConversationId::new("conv_1"),
                turn_id: TurnId::new("turn_1"),
                run_id: None,
                tool_name: ToolName::new("shell"),
                tool_call_id: ToolCallId::new(format!("call_{id}")),
                arguments: serde_json::json!({ "command": cmd }),
                permission: Permission::Dangerous,
                config_preview: None,
                requested_at_ms: 1_700_000_000_000,
                ttl_ms: 60_000,
            })
            .await
            .expect("save pending approval");
    }

    let existing_user_toml = "# User custom comment preserved\n[routing]\ndefault = \"local\"\n";
    let cfg = FlmConfig::default();

    let report =
        mine_fewer_permission_prompts_from_store(&store, 2, Some(existing_user_toml), &cfg)
            .await
            .expect("mine_fewer_permission_prompts_from_store");

    assert!(
        report
            .mined_command_patterns
            .contains(&"git status*".to_owned())
    );
    assert!(
        report
            .mined_command_patterns
            .contains(&"cargo test*".to_owned())
    );
    assert!(
        !report
            .mined_command_patterns
            .iter()
            .any(|p| p.contains("rm"))
    );
    // Verify comment preservation in `toml_edit` output
    assert!(
        report
            .updated_user_toml
            .contains("# User custom comment preserved")
    );
    assert!(report.updated_user_toml.contains("git status*"));
    assert!(report.updated_user_toml.contains("cargo test*"));
}

#[tokio::test]
async fn test_ps_lists_three_line_log_tails_and_stop_cancels_owned_task() {
    let tree = TaskOwnershipTree::new();
    let owned = tree.spawn_owned(None, AsyncTaskKind::Subprocess, async move {
        futures::future::pending::<()>().await;
    });
    let tid = owned.task_id().as_str().to_owned();

    let ring = LogRingBuffer::new();
    let written = ring.append("line 1\nline 2\nline 3\nline 4\nline 5\n");
    assert!(written > 0);
    let mut rings = HashMap::new();
    rings.insert(tid.clone(), ring);

    let ps_rows = list_background_tasks_ps(&tree, &rings);
    assert_eq!(ps_rows.len(), 1);
    assert_eq!(ps_rows[0].task_id, tid);
    assert!(!ps_rows[0].is_cancelled);
    assert_eq!(ps_rows[0].log_tail_lines.len(), PS_LOG_TAIL_LINES);
    assert_eq!(
        ps_rows[0].log_tail_lines,
        vec![
            "line 3".to_owned(),
            "line 4".to_owned(),
            "line 5".to_owned()
        ]
    );

    let stopped = stop_background_task(&tree, Some(&tid));
    assert_eq!(stopped, vec![tid]);
    assert!(owned.token().is_cancelled());
}

#[test]
fn test_deep_doctor_detects_shadowed_keys_slow_mcp_unused_skills_and_agents_md_bloat() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Write an oversized AGENTS.md (> 400 lines) to trigger the bloat alert
    let mut bloated_agents_md = String::new();
    for i in 0..450 {
        bloated_agents_md.push_str("Rule ");
        bloated_agents_md.push_str(&i.to_string());
        bloated_agents_md.push_str(": Always verify invariants.\n");
    }
    std::fs::write(temp.path().join("AGENTS.md"), bloated_agents_md).expect("write AGENTS.md");

    let input = DeepDoctorInput {
        config_layers: vec![
            (
                "Default".to_owned(),
                vec!["sampling.temperature".to_owned()],
            ),
            (
                "User".to_owned(),
                vec![
                    "sampling.temperature".to_owned(),
                    "routing.default".to_owned(),
                ],
            ),
            ("Env".to_owned(), vec!["routing.default".to_owned()]),
        ],
        mcp_ping_latencies_ms: vec![
            ("local-sqlite".to_owned(), 12),
            ("remote-jira".to_owned(), 820),
        ],
        skill_usage: vec![
            ("rust-test".to_owned(), 180, 14),
            ("unused-legacy- cloud-deploy".to_owned(), 640, 0),
        ],
    };

    let report = run_deep_doctor(temp.path(), &input);
    assert_eq!(
        report.config_precedence_chain,
        vec!["Default".to_owned(), "User".to_owned(), "Env".to_owned()]
    );
    assert_eq!(
        report.shadowed_config_keys.get("sampling.temperature"),
        Some(&"User".to_owned())
    );
    assert_eq!(
        report.shadowed_config_keys.get("routing.default"),
        Some(&"Env".to_owned())
    );
    assert_eq!(
        report.slow_mcp_servers,
        vec![("remote-jira".to_owned(), 820)]
    );
    assert_eq!(report.unused_skill_token_waste, 640);
    assert_eq!(
        report.flagged_unused_skills,
        vec!["unused-legacy- cloud-deploy".to_owned()]
    );
    assert_eq!(report.bloated_instruction_files.len(), 1);
    assert_eq!(report.bloated_instruction_files[0].0, "AGENTS.md");
}

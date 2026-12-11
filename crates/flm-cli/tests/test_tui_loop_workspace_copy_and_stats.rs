// verification-level: V2
#![forbid(unsafe_code)]
//! Integration tests for `L131.D.1`:
//! 1. Interactive multi-pane `flm tui` event loop (`[s]`, `[d]`, `[t]`, `[Enter]`, `[p]`, `[c]`, `[q]`)
//! 2. Real `flm workspace diff` and `flm workspace revert` over `flm-vcs` (`JjWorkspaceEngine`) and Git
//! 3. `/copy` with native OS clipboard + OSC 52 (`\x1b]52;c;<base64>\x07`)
//! 4. `flm export --sanitize` and `flm stats [--days N]`
//! 5. Per-session worktree isolation (`/worktree` and `materialize_session_worktree`)
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    ContentPart, SharedWorkspaceContext, WorkspaceContext, delivery_guard::AsyncExecutionContext,
};
use flm_box::ROOT_SLASH;
use flm_chat::{
    ChatApp, ChatConfig, ConversationStore, DEFAULT_MODEL_NAME, HeadlessNoopBackend, ModelStatus,
    PresetId, RedbTrajectoryStore, encode_osc52_clipboard_sequence,
};
use flm_cli::cmd::{
    ExportCliArgs, StatsCliArgs, WorkspaceSubcommand, WorkspaceUsageStats,
    drive_tui_event_sequence, execute_export_command, execute_stats_command,
    execute_workspace_command,
};
use flm_common::Result;

#[test]
fn test_tui_interactive_loop_pane_switching_inspect_pause_resume_cancel() -> Result<()> {
    let temp_dir = tempfile::tempdir().map_err(flm_common::Error::Io)?;
    let store_dir = temp_dir.path().join("store");
    std::fs::create_dir_all(&store_dir).map_err(flm_common::Error::Io)?;

    let ctx = AsyncExecutionContext::new("tui_test_session");
    let sub_id = "sub_00000001";
    let (_tok, _identity_prompt) =
        ctx.subagent_supervisor
            .spawn_subagent_run(sub_id, "conv-main", "Kernel Auditor", "pro");
    ctx.subagent_supervisor
        .record_step(sub_id, 4, Some("view_file".to_owned()));
    ctx.subagent_supervisor
        .record_tokens_generated(sub_id, 1024);
    ctx.subagent_supervisor
        .update_live_delta(sub_id, "Checking RMSNorm fusion");

    let keys = ['s', '\n', 'q', 'p', 'p', 'c', 'd', 't', 'q'];
    let frames = drive_tui_event_sequence(&store_dir, &ctx, &keys)?;
    assert_eq!(
        frames.len(),
        keys.len() + 1,
        "Expected initial frame plus one frame per key event"
    );

    assert!(
        frames[1].contains("Active Pane: Subagents")
            && frames[1].contains("[Subagents Pane]")
            && frames[1].contains(sub_id),
        "Frame after 's' must show Subagents pane with {sub_id}, got:\n{}",
        frames[1]
    );
    assert!(
        frames[2].contains("[Subagent Inspector Pane (#0)]")
            && frames[2].contains("Kernel Auditor")
            && frames[2].contains("Checking RMSNorm fusion"),
        "Frame after Enter must show Subagent Inspector details, got:\n{}",
        frames[2]
    );
    assert!(
        frames[3].contains("Active Pane: Subagents")
            && frames[3].contains("Returned from Inspector to Subagents pane"),
        "Frame after 'q' inside Inspector must return to Subagents pane, got:\n{}",
        frames[3]
    );
    assert!(
        frames[4].contains(&format!("Paused subagent `{sub_id}`")),
        "Frame after first 'p' must pause {sub_id}, got:\n{}",
        frames[4]
    );
    assert!(
        frames[5].contains(&format!("Resumed subagent `{sub_id}`")),
        "Frame after second 'p' must resume {sub_id}, got:\n{}",
        frames[5]
    );
    assert!(
        frames[6].contains(&format!("Cancelled subagent `{sub_id}` (stopped=true)")),
        "Frame after 'c' must cancel {sub_id}, got:\n{}",
        frames[6]
    );
    assert!(
        frames[7].contains("[Diff Review Pane]"),
        "Frame after 'd' must switch to Diff Review pane, got:\n{}",
        frames[7]
    );
    assert!(
        frames[8].contains("[Tasks & Timers Pane]"),
        "Frame after 't' must switch to Tasks & Timers pane, got:\n{}",
        frames[8]
    );
    assert!(
        frames[9].contains("Exited TUI dashboard loop"),
        "Final 'q' must exit the TUI loop, got:\n{}",
        frames[9]
    );
    Ok(())
}

#[test]
fn test_workspace_diff_and_revert_real_vcs_and_git() -> Result<()> {
    let temp_dir = tempfile::tempdir().map_err(flm_common::Error::Io)?;
    let ws_root = temp_dir.path();
    let sample_file = ws_root.join("lib.rs");
    std::fs::write(&sample_file, "pub fn answer() -> u32 {\n    41\n}\n")
        .map_err(flm_common::Error::Io)?;

    let root_str = ws_root.to_string_lossy().into_owned();
    let _engine = flm_vcs::JjWorkspaceEngine::new_native_colocated(&root_str, ROOT_SLASH)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let ws_ctx = SharedWorkspaceContext::new(
        WorkspaceContext::new(ws_root).map_err(|e| flm_common::Error::Config(e.to_string()))?,
    );

    let clean_diff = execute_workspace_command(&ws_ctx, &WorkspaceSubcommand::Diff, false)?;
    assert!(
        clean_diff.contains("Workspace diff clean"),
        "Expected clean workspace diff before edits, got: {clean_diff}"
    );

    std::fs::write(&sample_file, "pub fn answer() -> u32 {\n    42\n}\n")
        .map_err(flm_common::Error::Io)?;

    let status_dirty = execute_workspace_command(&ws_ctx, &WorkspaceSubcommand::Status, false)?;
    assert!(
        status_dirty.contains("Workspace / (")
            && status_dirty.contains(&ws_root.display().to_string())
            && status_dirty.contains("changed: 1"),
        "Workspace status must report VFS pwd, host root, and changed file count, got: {status_dirty}"
    );
    let status_dirty_json: serde_json::Value = serde_json::from_str(&execute_workspace_command(
        &ws_ctx,
        &WorkspaceSubcommand::Status,
        true,
    )?)
    .map_err(flm_common::Error::Json)?;
    assert_eq!(
        status_dirty_json
            .get("changed_files")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(1)
    );

    let dirty_diff = execute_workspace_command(&ws_ctx, &WorkspaceSubcommand::Diff, false)?;
    assert!(
        dirty_diff.contains("-    41") && dirty_diff.contains("+    42"),
        "Workspace diff must report real unified diff of modified file, got:\n{dirty_diff}"
    );

    let revert_out = execute_workspace_command(&ws_ctx, &WorkspaceSubcommand::Revert, false)?;
    assert!(
        revert_out.contains("Reverted workspace") && revert_out.contains("lib.rs"),
        "Workspace revert must report reverted file lib.rs, got: {revert_out}"
    );

    let restored_content = std::fs::read_to_string(&sample_file).map_err(flm_common::Error::Io)?;
    assert_eq!(
        restored_content, "pub fn answer() -> u32 {\n    41\n}\n",
        "File content on disk must be restored after WorkspaceSubcommand::Revert"
    );

    let after_revert_diff = execute_workspace_command(&ws_ctx, &WorkspaceSubcommand::Diff, false)?;
    assert!(
        after_revert_diff.contains("Workspace diff clean"),
        "Workspace diff must be clean after revert, got: {after_revert_diff}"
    );
    Ok(())
}

#[tokio::test]
async fn test_copy_slash_command_emits_osc52_and_writes_clipboard() -> Result<()> {
    let osc = encode_osc52_clipboard_sequence("Answer: 42");
    assert_eq!(osc, "\x1b]52;c;QW5zd2VyOiA0Mg==\x07");

    let temp_dir = tempfile::tempdir().map_err(flm_common::Error::Io)?;
    let store_dir = temp_dir.path().join("store");
    let mut cfg = ChatConfig::new(store_dir.clone());
    cfg.workdir = temp_dir.path().to_path_buf();
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::new()))
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let redb = RedbTrajectoryStore::open(&store_dir)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let _user_id = tree
        .append_user_message("What is the answer?".to_owned(), Vec::new())
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let _asst_id = tree
        .append_assistant_message("Answer: 42".to_owned())
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    redb.save_snapshot(&tree.conversation_id, &tree)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    // Re-open ChatApp so the store actor reloads the persisted conversation tree.
    let mut cfg2 = ChatConfig::new(store_dir.clone());
    cfg2.workdir = temp_dir.path().to_path_buf();
    cfg2.auto_title = false;
    let app2 = ChatApp::open(cfg2, Arc::new(HeadlessNoopBackend::new()))
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let outcome = app2
        .execute_slash_command(&conv_id, "/copy")
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let msg = outcome.to_display_markdown();
    assert!(
        msg.contains("Answer: 42") && msg.contains(&osc),
        "/copy outcome must include assistant text and OSC 52 sequence, got: {msg}"
    );
    let clip_file = std::fs::read_to_string(store_dir.join("clipboard_latest.txt"))
        .map_err(flm_common::Error::Io)?;
    assert_eq!(clip_file, "Answer: 42");
    Ok(())
}

#[tokio::test]
async fn test_export_with_sanitize_and_workspace_stats() -> Result<()> {
    let temp_dir = tempfile::tempdir().map_err(flm_common::Error::Io)?;
    let store_dir = temp_dir.path().join("store");
    let workdir = temp_dir.path().join("project_root");
    std::fs::create_dir_all(&store_dir).map_err(flm_common::Error::Io)?;
    std::fs::create_dir_all(&workdir).map_err(flm_common::Error::Io)?;

    let redb = RedbTrajectoryStore::open(&store_dir)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let mut tree = flm_chat::ConversationTree::new(
        flm_chat::ConversationId::new("conv-stats-1"),
        PresetId::assistant(),
    );
    tree.title = "Security & Stats Audit".to_owned();
    let user_id = tree
        .append_user_message(
            format!(
                "Inspect {}/src/main.rs using key sk-proj-supersecretkey987654 and token ghp_abcdef1234567890",
                workdir.display()
            ),
            Vec::new(),
        )
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if let Some(unode) = tree.nodes.get_mut(&user_id) {
        unode.message.meta.token_count = Some(flm_agent::TokenCount::new(48));
        unode.message.meta.model = Some("flm-26b".to_owned());
    }

    let asst_id = tree
        .append_assistant_placeholder(Some("flm-26b".to_owned()))
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if let Some(anode) = tree.nodes.get_mut(&asst_id) {
        anode.message.content = vec![
            ContentPart::ToolCall {
                id: flm_agent::ToolCallId::new("call-1"),
                name: "read_file".to_owned(),
                arguments: "{\"path\":\"src/main.rs\"}".to_owned(),
            },
            ContentPart::Text("Checked file contents safely.".to_owned()),
        ];
        anode.message.meta.token_count = Some(flm_agent::TokenCount::new(92));
        anode.message.meta.model = Some("flm-26b".to_owned());
    }

    redb.save_snapshot(&tree.conversation_id, &tree)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    redb.save_index(&[tree.summary()])
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let export_out = execute_export_command(
        &ExportCliArgs {
            conversation_id: Some("conv-stats-1".to_owned()),
            format: "markdown".to_owned(),
            sanitize: true,
            output: None,
            store_dir: Some(store_dir.clone()),
        },
        Some(&workdir),
    )
    .await?;

    assert!(
        !export_out.contains("sk-proj-supersecretkey987654")
            && export_out.contains("sk-proj-[REDACTED]"),
        "Sanitized export must redact sk-proj-... key, got:\n{export_out}"
    );
    assert!(
        !export_out.contains("ghp_abcdef1234567890") && export_out.contains("ghp_[REDACTED]"),
        "Sanitized export must redact ghp_... token, got:\n{export_out}"
    );
    assert!(
        export_out.contains("<WORKSPACE>/src/main.rs"),
        "Sanitized export must normalize workspace path to <WORKSPACE>, got:\n{export_out}"
    );

    let stats_json = execute_stats_command(
        &StatsCliArgs {
            days: Some(7),
            store_dir: Some(store_dir.clone()),
            json: true,
        },
        true,
    )
    .await?;
    let parsed_stats: WorkspaceUsageStats =
        serde_json::from_str(&stats_json).map_err(flm_common::Error::Json)?;
    assert_eq!(parsed_stats.conversations_count, 1);
    assert_eq!(parsed_stats.messages_count, 2);
    assert_eq!(parsed_stats.prompt_tokens, 48);
    assert_eq!(parsed_stats.completion_tokens, 92);
    assert_eq!(parsed_stats.total_tokens, 140);
    assert_eq!(parsed_stats.tool_calls_count, 1);
    assert_eq!(parsed_stats.tool_calls_by_name.get("read_file"), Some(&1));
    assert_eq!(parsed_stats.models_used.get("flm-26b"), Some(&2));
    Ok(())
}

#[tokio::test]
async fn test_session_worktree_isolation_slash_command_and_materialize() -> Result<()> {
    let temp_dir = tempfile::tempdir().map_err(flm_common::Error::Io)?;
    let workdir = temp_dir.path().join("repo");
    let store_dir = temp_dir.path().join("store");
    std::fs::create_dir_all(&workdir).map_err(flm_common::Error::Io)?;
    std::fs::write(workdir.join("README.md"), "# Main Workspace\n")
        .map_err(flm_common::Error::Io)?;

    let mut cfg = ChatConfig::new(store_dir);
    cfg.workdir = workdir.clone();
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::new()))
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let create_out = app
        .execute_slash_command(&conv_id, "/worktree create iso-branch")
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    assert!(
        create_out
            .to_display_markdown()
            .contains("Switched to isolated session worktree `iso-branch`"),
        "Unexpected /worktree create output: {create_out:?}"
    );

    let wt_path = workdir.join(".flm").join("worktrees").join("iso-branch");
    assert!(
        wt_path.join("README.md").is_file(),
        "Isolated worktree must contain snapshot of README.md"
    );

    std::fs::write(wt_path.join("README.md"), "# Isolated Edit\n")
        .map_err(flm_common::Error::Io)?;
    let main_readme =
        std::fs::read_to_string(workdir.join("README.md")).map_err(flm_common::Error::Io)?;
    assert_eq!(
        main_readme, "# Main Workspace\n",
        "Edits inside isolated worktree must not mutate main workspace file"
    );

    let list_out = app
        .execute_slash_command(&conv_id, "/worktree list")
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    assert!(
        list_out.to_display_markdown().contains("iso-branch"),
        "/worktree list must include iso-branch"
    );

    let rm_out = app
        .execute_slash_command(&conv_id, "/worktree remove iso-branch")
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    assert!(
        rm_out.to_display_markdown().contains("removed=true") && !wt_path.exists(),
        "/worktree remove must delete the isolated worktree directory"
    );
    Ok(())
}

// verification-level: V5
//! Integration tests for live slash command state (`L102.F.1`) and
//! `ConversationTree::append_user_message` `AttachmentRef` resolution (`L102.F.1`).
//!
//! Peak RSS budget: < 64 MB (uses `MockBackend` and a temporary `RedbTrajectoryStore` directory).
#![cfg(test)]

use std::sync::Arc;

use flm_chat::{
    AsyncTaskKind, AttachmentStore, ChatApp, ChatConfig, ConversationId, ConversationTree,
    LastDeniedToolCall, MockBackend, PresetId, SlashCommandOutcome,
    durable_control::PendingApprovalRecord,
};

const TEST_PNG_BYTES: &[u8] = &[
    0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R',
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xDE,
];

const TEST_WAV_BYTES: &[u8] = &[
    b'R', b'I', b'F', b'F', 0x24, 0x00, 0x00, 0x00, b'W', b'A', b'V', b'E', b'f', b'm', b't', b' ',
    0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x40, 0x1F, 0x00, 0x00, 0x80, 0x3E, 0x00, 0x00,
    0x02, 0x00, 0x10, 0x00, b'd', b'a', b't', b'a', 0x00, 0x00, 0x00, 0x00,
];

#[tokio::test]
async fn test_live_slash_commands_state_wiring() -> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let mut cfg = ChatConfig::new(temp.path().join("store"));
    cfg.workdir = temp.path().join("workspace");
    std::fs::create_dir_all(&cfg.workdir)?;

    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096));
    let app = ChatApp::open(cfg, backend).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    // 1. /ps and /stop against live TaskOwnershipTree
    let guard = app
        .ownership_tree()
        .spawn_owned(None, AsyncTaskKind::Daemon, async {
            futures::future::pending::<()>().await;
        });
    let spawned_task_id = guard.task_id().as_str().to_owned();

    let ps_out = app.execute_slash_command(&conv_id, "/ps").await?;
    assert!(
        matches!(&ps_out, SlashCommandOutcome::Message(msg) if msg.contains(&spawned_task_id)),
        "expected /ps to report live task {spawned_task_id}, got: {ps_out:?}"
    );

    let stop_out = app
        .execute_slash_command(&conv_id, &format!("/stop {spawned_task_id}"))
        .await?;
    assert!(
        matches!(&stop_out, SlashCommandOutcome::Message(msg) if msg.contains(&spawned_task_id)),
        "expected /stop to cancel live task {spawned_task_id}, got: {stop_out:?}"
    );
    assert!(
        guard.token().is_cancelled(),
        "live task token must be cancelled after /stop"
    );
    drop(guard);

    // 2. /permissions persists in live SessionState across calls
    let perm_set = app
        .execute_slash_command(&conv_id, "/permissions read-only")
        .await?;
    assert!(
        matches!(&perm_set, SlashCommandOutcome::Message(msg) if msg.contains("read-only")),
        "expected /permissions read-only to set read-only profile, got: {perm_set:?}"
    );
    let perm_query = app.execute_slash_command(&conv_id, "/permissions").await?;
    assert!(
        matches!(&perm_query, SlashCommandOutcome::Message(msg) if msg.contains("read-only")),
        "expected /permissions without args to read persisted `read-only` profile from self.inner, got: {perm_query:?}"
    );

    // 3. /fewer-permission-prompts mines from live TABLE_PENDING_APPROVALS in redb_store
    let approval = PendingApprovalRecord {
        approval_id: "appr_1".to_owned(),
        conversation_id: conv_id.clone(),
        turn_id: flm_chat::TurnId::new("turn_1"),
        run_id: None,
        tool_name: flm_agent::ToolName::new("bash"),
        tool_call_id: flm_agent::ToolCallId::new("call_1"),
        arguments: serde_json::json!({ "command": "cargo test --workspace" }),
        permission: flm_agent::Permission::Pure,
        config_preview: None,
        requested_at_ms: 1_700_000_000_000,
        ttl_ms: 60_000,
    };
    app.redb_store().save_pending_approval(&approval).await?;
    let mine_out = app
        .execute_slash_command(&conv_id, "/fewer-permission-prompts")
        .await?;
    assert!(
        matches!(&mine_out, SlashCommandOutcome::Message(msg) if msg.contains("Mined 1 safe read-only allowlist patterns") && msg.contains("cargo test")),
        "expected /fewer-permission-prompts to mine cargo test from redb_store, got: {mine_out:?}"
    );

    // 4. /approve retries recorded denied tool call from live state
    let first_tool_name = app
        .inner()
        .tools()
        .llm_definitions()
        .first()
        .map_or_else(|| "file_read".to_owned(), |d| d.name.clone());
    app.record_denied_tool_call(LastDeniedToolCall {
        call_id: flm_agent::ToolCallId::new("call_denied_1"),
        tool_name: flm_agent::ToolName::new(first_tool_name),
        arguments: serde_json::json!({}),
        permission: flm_agent::Permission::Pure,
        denied_reason: "policy ask_user".to_owned(),
    });
    let approve_out = app.execute_slash_command(&conv_id, "/approve").await?;
    assert!(
        matches!(&approve_out, SlashCommandOutcome::Message(msg) if msg.contains("Approved and retried") || msg.contains("UserOverride")),
        "expected /approve to process live denied tool call, got: {approve_out:?}"
    );

    // 5. /schedule registers armed timer in live DurableOrchestrator
    let sched_out = app
        .execute_slash_command(&conv_id, "/schedule */5 * * * *")
        .await?;
    assert!(
        matches!(&sched_out, SlashCommandOutcome::Message(msg) if msg.contains("tmr_slash_")),
        "expected /schedule to return durable timer ID, got: {sched_out:?}"
    );
    let timers = app
        .durable_orchestrator()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .list_timers();
    assert!(
        timers.iter().any(|t| t.prompt == "*/5 * * * *"),
        "expected durable_orchestrator to contain scheduled timer"
    );

    // 6. /simplify, /verify, /security-review, /doctor --deep, /cancel
    let simp_out = app
        .execute_slash_command(&conv_id, "/simplify src/lib.rs")
        .await?;
    assert!(
        matches!(&simp_out, SlashCommandOutcome::Message(msg) if msg.contains("snap_simplify_") && msg.contains("4 read-only subagent passes")),
        "expected /simplify to execute 4 subagent passes via live SubagentSupervisor, got: {simp_out:?}"
    );

    let verify_out = app
        .execute_slash_command(&conv_id, "/verify smoke --save-skill")
        .await?;
    assert!(
        matches!(&verify_out, SlashCommandOutcome::Message(msg) if msg.contains("probe_passed=true") && msg.contains("save_skill=true")),
        "expected /verify to run live VerifyRecipe, got: {verify_out:?}"
    );

    let sec_out = app
        .execute_slash_command(&conv_id, "/security-review HEAD")
        .await?;
    assert!(
        matches!(&sec_out, SlashCommandOutcome::Review { feedback } if feedback.contains("Security review against `HEAD` completed")),
        "expected /security-review to run live security review, got: {sec_out:?}"
    );

    let doc_out = app
        .execute_slash_command(&conv_id, "/doctor --deep")
        .await?;
    assert!(
        matches!(&doc_out, SlashCommandOutcome::Doctor { report } if report.contains("Deep Diagnostics") && report.contains("Config Layers")),
        "expected /doctor --deep to include live config layers, got: {doc_out:?}"
    );

    let cancel_out = app
        .execute_slash_command(&conv_id, "/cancel run_live_test")
        .await?;
    assert!(
        matches!(&cancel_out, SlashCommandOutcome::Message(msg) if msg.contains("supervisor_cancelled=")),
        "expected /cancel to invoke live SubagentSupervisor and TaskOwnershipTree, got: {cancel_out:?}"
    );

    // 7. /context overview (with UTF-8 bytes) and /context <target> on-demand drilldown
    let ctx_overview = app.execute_slash_command(&conv_id, "/context").await?;
    assert!(
        matches!(&ctx_overview, SlashCommandOutcome::Message(msg) if msg.contains("Context Window Visualization") && msg.contains("Bytes")),
        "expected /context to include byte breakdown, got: {ctx_overview:?}"
    );

    let ctx_sys = app
        .execute_slash_command(&conv_id, "/context system")
        .await?;
    assert!(
        matches!(&ctx_sys, SlashCommandOutcome::Message(msg) if msg.contains("System Prompt & Rules") && msg.contains("Zone 0 (Pinned KV)")),
        "expected /context system to return system prompt drilldown, got: {ctx_sys:?}"
    );

    let ctx_skill = app
        .execute_slash_command(&conv_id, "/context code_review")
        .await?;
    assert!(
        matches!(&ctx_skill, SlashCommandOutcome::Message(msg) if msg.contains("Skill: code_review") && msg.contains("```yaml")),
        "expected /context code_review to return SKILL.md drilldown, got: {ctx_skill:?}"
    );

    Ok(())
}

#[tokio::test]
async fn test_append_user_message_resolves_attachments_into_typed_content_parts()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let store = AttachmentStore::new(temp.path(), 10 * 1024 * 1024);

    let img_ref = store
        .store("diagram.png", TEST_PNG_BYTES, Some("image/png"))
        .await?;
    let audio_ref = store
        .store("voice.wav", TEST_WAV_BYTES, Some("audio/wav"))
        .await?;
    let txt_ref = store
        .store("notes.txt", b"resolved text body", Some("text/plain"))
        .await?;

    let mut tree =
        ConversationTree::new(ConversationId::new("conv_att_test"), PresetId::assistant());
    let msg_id = tree.append_user_message(
        "Analyze these files".to_owned(),
        vec![img_ref.clone(), audio_ref.clone(), txt_ref],
    )?;

    let node = tree
        .nodes
        .get(&msg_id)
        .ok_or("expected inserted user MessageNode")?;
    let resolved = node.resolved_content_parts();
    assert_eq!(
        resolved.len(),
        4,
        "expected 1 prompt text + 3 resolved attachment ContentParts"
    );

    assert!(
        matches!(resolved.first(), Some(flm_tokenizer::ContentPart::Text(t)) if t == "Analyze these files"),
        "first resolved part must be user prompt text"
    );
    assert!(
        matches!(resolved.get(1), Some(flm_tokenizer::ContentPart::Image(m)) if m.to_hex() == img_ref.hash),
        "second resolved part must be ContentPart::Image with matching SHA-256 MediaRef"
    );
    assert!(
        matches!(resolved.get(2), Some(flm_tokenizer::ContentPart::Audio(m)) if m.to_hex() == audio_ref.hash),
        "third resolved part must be ContentPart::Audio with matching SHA-256 MediaRef"
    );
    assert!(
        matches!(resolved.get(3), Some(flm_tokenizer::ContentPart::Text(t)) if t == "resolved text body"),
        "fourth resolved part must be ContentPart::Text decoded from AttachmentStore blob"
    );

    let full_text = node.content_text();
    assert!(
        full_text.contains(&format!("sha256={}", img_ref.hash))
            && full_text.contains(&format!("sha256={}", audio_ref.hash))
            && full_text.contains("resolved text body"),
        "node message.content must embed resolved Image/Audio digests and decoded text body, got: {full_text}"
    );

    Ok(())
}

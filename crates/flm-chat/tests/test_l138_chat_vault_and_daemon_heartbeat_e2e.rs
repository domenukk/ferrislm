// verification-level: V5
//! End-to-end integration tests for `Track L138.G.2`:
//! 1. `ChatApp::attach_workspace_memory_vault` attaches `app.memory_store()` and `app.tool_registry()`
//!    (`memory_put`, `memory_get`, `memory_search`) to `<workspace>/.flm/memory`, reloading existing
//!    `.flm/memory/<slug>.md` YAML-frontmatter files and sharing the exact same file-backed `MemoryStore`.
//! 2. `ScriptScheduler::evaluate_heartbeat_for_app` and `ChatApp::tick_unified_scheduled_tasks` with
//!    `[heartbeat] enabled = true` deterministically evaluate `.flm/HEARTBEAT.md` when `tiny_backend` is `None`,
//!    emitting `0` inbox messages when all checklist items are `- [x]` and escalating a high-priority
//!    `heartbeat` message to `app.agent_inbox()` when an unchecked `- [ ] URGENT: ...` or `WAKE: ...` item is present.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_agent::{AgentInboxMessage, Decision, ParsedToolCall, ToolCallId, tools::MemoryValue};
use flm_chat::{ChatApp, ChatConfig, backend::MockBackend, scripts::ScriptScheduler};
use flm_config::{FlmConfig, HeartbeatAction, HeartbeatConfig, InboxPriority};

#[tokio::test]
async fn chat_app_attach_workspace_memory_vault_shares_persistent_markdown_vault_across_tools() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp.path().join("store");
    let ws_dir = temp.path().join("workspace");
    let vault_dir = ws_dir.join(".flm").join("memory");
    std::fs::create_dir_all(&vault_dir).expect("create .flm/memory directory");

    // Pre-populate an existing Markdown topic file before attaching the workspace vault
    let existing_md = "---\ndescription: Preferred local quantization settings\ntags: [quantization, gguf]\nupdated_at: 2026-09-28T10:00:00Z\n---\n\nAlways default to Q4_K_M on 16 GiB unified memory machines.\n";
    std::fs::write(vault_dir.join("quant_policy.md"), existing_md).expect("write quant_policy.md");

    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096));
    let app = ChatApp::open(ChatConfig::new(&store_dir), backend)
        .await
        .expect("open ChatApp");

    let loaded_count = app
        .attach_workspace_memory_vault(&ws_dir)
        .expect("attach_workspace_memory_vault must succeed");
    assert!(
        loaded_count >= 1,
        "pre-existing .flm/memory/quant_policy.md must be loaded on attach"
    );
    assert_eq!(app.memory_store().vault_dir(), Some(vault_dir.clone()));

    // Verify pre-existing topic is readable from app.memory_store()
    let preloaded = app
        .memory_store()
        .get("quant_policy")
        .expect("quant_policy must be loaded into app.memory_store()");
    assert_eq!(
        preloaded,
        MemoryValue::Text("Always default to Q4_K_M on 16 GiB unified memory machines.".to_owned())
    );

    // Execute memory_put through app.tool_registry() and verify disk persistence + app.memory_store() visibility
    let registry = app.tool_registry();
    let put_args = serde_json::json!({
        "key": "ci_deployment_runbook",
        "value": "---\ndescription: Production deployment verification checklist\ntags: [ci, deploy, smoke]\n---\n\nRun smoke tests against staging before promoting canary.",
    });
    let put_call = ParsedToolCall {
        id: ToolCallId::new("call_mem_put_1"),
        index: 0,
        name: "memory_put".to_owned(),
        arguments_raw: put_args.to_string(),
        arguments: put_args,
        was_repaired: false,
    };
    let put_out =
        flm_agent::execute_single_hardened(&registry, &put_call, Decision::Approve, None).await;
    assert!(
        !put_out.is_error,
        "memory_put tool call failed: {}",
        put_out.output
    );

    let persisted_md_path = vault_dir.join("ci_deployment_runbook.md");
    assert!(
        persisted_md_path.is_file(),
        "MemoryPutTool must persist <workspace>/.flm/memory/ci_deployment_runbook.md on disk"
    );
    let disk_content =
        std::fs::read_to_string(&persisted_md_path).expect("read persisted markdown topic");
    assert!(disk_content.contains("description: Production deployment verification checklist"));
    assert!(disk_content.contains("Run smoke tests against staging before promoting canary."));

    // Immediately visible via app.memory_store().get(...)
    let from_store = app
        .memory_store()
        .get("ci_deployment_runbook")
        .expect("ci_deployment_runbook must be immediately visible in app.memory_store()");
    assert_eq!(
        from_store,
        MemoryValue::Text("Run smoke tests against staging before promoting canary.".to_owned())
    );

    // Immediately visible via memory_get in app.tool_registry()
    let get_args = serde_json::json!({
        "key": "ci_deployment_runbook"
    });
    let get_call = ParsedToolCall {
        id: ToolCallId::new("call_mem_get_1"),
        index: 1,
        name: "memory_get".to_owned(),
        arguments_raw: get_args.to_string(),
        arguments: get_args,
        was_repaired: false,
    };
    let get_out =
        flm_agent::execute_single_hardened(&registry, &get_call, Decision::Approve, None).await;
    assert!(
        !get_out.is_error,
        "memory_get tool call failed: {}",
        get_out.output
    );
    assert!(
        get_out
            .output
            .contains("Run smoke tests against staging before promoting canary."),
        "unexpected memory_get output: {}",
        get_out.output
    );

    // Immediately searchable via memory_search in app.tool_registry()
    let search_args = serde_json::json!({
        "query": "staging canary smoke deployment",
        "limit": 5
    });
    let search_call = ParsedToolCall {
        id: ToolCallId::new("call_mem_search_1"),
        index: 2,
        name: "memory_search".to_owned(),
        arguments_raw: search_args.to_string(),
        arguments: search_args,
        was_repaired: false,
    };
    let search_out =
        flm_agent::execute_single_hardened(&registry, &search_call, Decision::Approve, None).await;
    assert!(
        !search_out.is_error,
        "memory_search tool call failed: {}",
        search_out.output
    );
    assert!(
        search_out.output.contains("ci_deployment_runbook"),
        "memory_search must rank ci_deployment_runbook: {}",
        search_out.output
    );
}

#[tokio::test]
async fn evaluate_heartbeat_for_app_and_unified_tick_deterministically_triage_heartbeat_md_without_tiny_backend()
 {
    let temp = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp.path().join("store");
    let ws_dir = temp.path().join("workspace");
    std::fs::create_dir_all(&store_dir).expect("create store_dir");
    std::fs::create_dir_all(ws_dir.join(".flm")).expect("create .flm dir");

    let checklist_path = ws_dir.join(".flm").join("HEARTBEAT.md");
    std::fs::write(
        &checklist_path,
        "# Proactive Checklist\n- [x] Verify nightly backup completed\n- [x] Rotate TLS certificates\n",
    )
    .expect("write completed HEARTBEAT.md");

    let flm_cfg = FlmConfig {
        heartbeat: HeartbeatConfig {
            enabled: true,
            interval_secs: 300,
            checklist_path: Some(PathBuf::from(".flm/HEARTBEAT.md")),
            gatekeeper_script: None,
            quiet_hours_utc: None,
            target_conversation_id: "conv_hb_e2e".to_owned(),
        },
        ..Default::default()
    };

    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096));
    let chat_cfg = ChatConfig::new(&store_dir)
        .with_workdir(&ws_dir)
        .with_agent_config(flm_cfg);
    let app = ChatApp::open(chat_cfg, backend)
        .await
        .expect("open ChatApp with heartbeat enabled");
    let attached_entries = app
        .attach_workspace_memory_vault(&ws_dir)
        .expect("attach workspace memory vault");
    assert_eq!(attached_entries, 0);

    let scheduler = ScriptScheduler::open(&store_dir).expect("open ScriptScheduler");
    let now_ms = 12 * 3600 * 1000;

    // 1. All checklist items are `[x]` -> 0 model calls, 0 inbox messages
    let outcome_done = scheduler
        .evaluate_heartbeat_for_app(&app, &ws_dir, now_ms)
        .await
        .expect("evaluate_heartbeat_for_app with completed checklist");
    assert!(outcome_done.enabled);
    assert!(!outcome_done.escalated_to_inbox);
    assert_eq!(outcome_done.tiny_model_calls, 0);
    assert_eq!(outcome_done.main_model_calls, 0);
    let stage0_done = outcome_done.stage0.expect("stage0 output present");
    assert_eq!(stage0_done.action, HeartbeatAction::None);

    let drained_none = app
        .agent_inbox()
        .drain_messages("conv_hb_e2e", "turn_check_1", now_ms);
    assert!(
        drained_none.is_empty(),
        "app.agent_inbox() must have 0 messages when all HEARTBEAT.md items are [x]"
    );

    // 2. Add an unchecked `- [ ] URGENT: ...` item -> evaluate_heartbeat_for_app escalates to app.agent_inbox()
    std::fs::write(
        &checklist_path,
        "# Proactive Checklist\n- [x] Verify nightly backup completed\n- [ ] URGENT: Production database replica lag exceeded 30s\n",
    )
    .expect("write urgent HEARTBEAT.md");

    let outcome_urgent = scheduler
        .evaluate_heartbeat_for_app(&app, &ws_dir, now_ms + 1_000)
        .await
        .expect("evaluate_heartbeat_for_app with urgent item");
    assert!(outcome_urgent.escalated_to_inbox);
    assert_eq!(outcome_urgent.tiny_model_calls, 0);
    assert_eq!(outcome_urgent.main_model_calls, 0);
    let inbox_msg = outcome_urgent
        .inbox_message
        .expect("structured InboxMessage emitted");
    assert_eq!(inbox_msg.from, "heartbeat");
    assert_eq!(inbox_msg.subject, "heartbeat_wake");
    assert_eq!(inbox_msg.priority, InboxPriority::High);
    assert!(
        inbox_msg
            .body
            .contains("URGENT: Production database replica lag exceeded 30s")
    );

    let drained_urgent =
        app.agent_inbox()
            .drain_messages("conv_hb_e2e", "turn_check_2", now_ms + 1_000);
    assert_eq!(drained_urgent.len(), 1);
    match &drained_urgent[0] {
        AgentInboxMessage::PeerAgentMessage {
            sender_id,
            sender_model_id,
            interrupt,
            mode,
            content,
        } => {
            assert_eq!(sender_id, "heartbeat");
            assert_eq!(sender_model_id, "heartbeat_wake");
            assert!(*interrupt);
            assert_eq!(*mode, flm_agent::mailbox::SteerMode::Interrupt);
            assert!(content.contains("URGENT: Production database replica lag exceeded 30s"));
        }
        other => panic!("expected PeerAgentMessage from heartbeat, got {other:?}"),
    }

    // 3. Test `tick_unified_scheduled_tasks` with `- [ ] WAKE: ...` item in HEARTBEAT.md
    std::fs::write(
        &checklist_path,
        "# Proactive Checklist\n- [ ] WAKE: Security advisory published for dependency\n",
    )
    .expect("write WAKE HEARTBEAT.md");

    let fired = app
        .tick_unified_scheduled_tasks(&scheduler, now_ms + 2_000)
        .await
        .expect("tick_unified_scheduled_tasks must succeed");
    assert!(
        fired.iter().any(|id| id == "heartbeat_wake"),
        "tick_unified_scheduled_tasks must record heartbeat_wake when HEARTBEAT.md wakes: {fired:?}"
    );

    let drained_wake =
        app.agent_inbox()
            .drain_messages("conv_hb_e2e", "turn_check_3", now_ms + 2_000);
    assert_eq!(drained_wake.len(), 1);
    match &drained_wake[0] {
        AgentInboxMessage::PeerAgentMessage {
            sender_id,
            sender_model_id,
            interrupt,
            mode,
            content,
        } => {
            assert_eq!(sender_id, "heartbeat");
            assert_eq!(sender_model_id, "heartbeat_wake");
            assert!(*interrupt);
            assert_eq!(*mode, flm_agent::mailbox::SteerMode::Interrupt);
            assert!(content.contains("WAKE: Security advisory published for dependency"));
        }
        other => panic!("expected PeerAgentMessage from heartbeat, got {other:?}"),
    }
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Verification suite for `L139.D.1`:
//! 1. `McpToolAccessMode` conservative default (`WriteCapable` for unknown verbs), explicit
//!    `READ_ONLY_VERBS` allowlist + `MUTATING_TOKENS` denylist, and `McpToolAnnotations`
//!    (`readOnlyHint` / `destructiveHint`) precedence across `McpClientManager` and `ToolRegistry`.
//! 2. `InspectSiblingBranchTool` built-in registration in `ToolRegistry::with_builtins` and
//!    context rebinding via `register_ensemble_inspection_tool` / `with_ensemble_inspection`.
//! 3. `SubscriptionEngine` (`EventSubscriptionEngine`) attachment on `AgentInbox` and automatic
//!    `flush_ready` delivery during `AgentInbox::drain_messages`.
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_agent::{
    AgentInbox, AgentInboxMessage, COALESCE_WINDOW_MS, EnsembleInspectionContext,
    InspectSiblingBranchResult, InspectSiblingMode, McpClientManager, McpToolAccessMode,
    McpToolAnnotations, Permission, Policy, SiblingBranchRecord, SubscriptionEngine,
    SubscriptionRegistration, TOOL_NAME_INSPECT_SIBLING_BRANCH, ToolError, ToolName, ToolRegistry,
    infer_access_mode, infer_access_mode_with_annotations,
};
use flm_vcs::{CommitId, ROOT_COMMIT_ID_HEX};

#[test]
fn mcp_access_mode_defaults_unknown_and_mutating_verbs_to_write_capable() {
    for read_only_name in [
        "get_user",
        "list_tables",
        "read_file",
        "search_documents",
        "query_metrics",
        "inspect_state",
        "mcp__Analytics__Get_Dashboard",
    ] {
        assert_eq!(
            infer_access_mode(read_only_name),
            McpToolAccessMode::ReadOnly,
            "expected explicit read-only verb '{read_only_name}' to classify as ReadOnly"
        );
    }

    for unknown_or_mutating in [
        "sync_database",
        "transfer_funds",
        "truncate_table",
        "drop_collection",
        "deploy_service",
        "exec_command",
        "echo",
        "get_and_delete",
        "read_write_record",
        "list_or_create_topic",
        "search_and_update",
        "inspect_and_purge",
        "mcp__billing__transfer_balance",
    ] {
        assert_eq!(
            infer_access_mode(unknown_or_mutating),
            McpToolAccessMode::WriteCapable,
            "expected '{unknown_or_mutating}' to default to WriteCapable"
        );
    }
}

#[test]
fn mcp_annotations_override_name_heuristics_with_destructive_precedence() {
    let read_only_ann = McpToolAnnotations {
        read_only_hint: Some(true),
        destructive_hint: Some(false),
    };
    assert_eq!(
        infer_access_mode_with_annotations("sync_database", Some(&read_only_ann)),
        McpToolAccessMode::ReadOnly
    );

    let destructive_ann = McpToolAnnotations {
        read_only_hint: Some(true),
        destructive_hint: Some(true),
    };
    assert_eq!(
        infer_access_mode_with_annotations("get_user", Some(&destructive_ann)),
        McpToolAccessMode::WriteCapable,
        "destructiveHint=true must force WriteCapable even when readOnlyHint=true or verb is get_*"
    );

    let explicit_non_readonly = McpToolAnnotations {
        read_only_hint: Some(false),
        destructive_hint: None,
    };
    assert_eq!(
        infer_access_mode_with_annotations("get_status", Some(&explicit_non_readonly)),
        McpToolAccessMode::WriteCapable
    );

    let empty_ann = McpToolAnnotations::default();
    assert_eq!(
        infer_access_mode_with_annotations("list_items", Some(&empty_ann)),
        McpToolAccessMode::ReadOnly
    );
    assert_eq!(
        infer_access_mode_with_annotations("sync_items", Some(&empty_ann)),
        McpToolAccessMode::WriteCapable
    );
}

#[test]
fn mcp_client_manager_parses_annotations_and_sets_bridge_permissions() {
    let manager = McpClientManager::new();
    let payload = r#"{
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "tools": [
                {
                    "name": "sync_ro_snapshot",
                    "description": "Annotated read-only snapshot check",
                    "inputSchema": {"type": "object"},
                    "annotations": {"readOnlyHint": true, "destructiveHint": false}
                },
                {
                    "name": "get_with_side_effect",
                    "description": "Annotated destructive operation despite get_ prefix",
                    "inputSchema": {"type": "object"},
                    "annotations": {"readOnlyHint": false, "destructiveHint": true}
                },
                {
                    "name": "reconcile_ledger",
                    "description": "Unannotated unknown verb must be write-capable",
                    "inputSchema": {"type": "object"}
                }
            ]
        }
    }"#;

    let discovered = manager
        .handle_tools_list_response("bank_srv", payload)
        .expect("parse tools/list JSON-RPC response");
    assert_eq!(discovered.len(), 3);

    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let names = manager
        .register_into_tool_registry(&mut registry)
        .expect("register bridged MCP tools");
    assert_eq!(names.len(), 3);

    let ro_tool = registry
        .get(&ToolName::new("mcp__bank_srv__sync_ro_snapshot"))
        .expect("lookup sync_ro_snapshot");
    assert_eq!(ro_tool.permission(), Permission::Network);

    let destructive_tool = registry
        .get(&ToolName::new("mcp__bank_srv__get_with_side_effect"))
        .expect("lookup get_with_side_effect");
    assert_eq!(destructive_tool.permission(), Permission::Dangerous);

    let unknown_verb_tool = registry
        .get(&ToolName::new("mcp__bank_srv__reconcile_ledger"))
        .expect("lookup reconcile_ledger");
    assert_eq!(unknown_verb_tool.permission(), Permission::Dangerous);
}

#[test]
fn inspect_sibling_branch_is_registered_in_builtins_and_rebindable() {
    let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let tool_name = ToolName::new(TOOL_NAME_INSPECT_SIBLING_BRANCH);

    let default_tool = registry
        .get(&tool_name)
        .expect("inspect_sibling_branch must be registered by ToolRegistry::with_builtins");
    assert_eq!(default_tool.permission(), Permission::ReadLocal);

    let unbound_err = default_tool
        .execute_sync(&serde_json::json!({
            "branch_id": "branch_alpha",
            "mode": "summary_and_diff"
        }))
        .expect_err("unregistered branch in default ensemble context must be denied");
    assert!(
        matches!(unbound_err, ToolError::PermissionDenied { .. }),
        "expected PermissionDenied for non-member branch, got {unbound_err:?}"
    );

    let mut ctx =
        EnsembleInspectionContext::new("turn_l139", CommitId(ROOT_COMMIT_ID_HEX.to_owned()));
    ctx.register_branch(SiblingBranchRecord {
        branch_id: "branch_alpha".to_owned(),
        agent_role: "Security Auditor".to_owned(),
        final_summary: "Audited MCP access mode classification.".to_owned(),
        raw_tool_transcripts: vec!["INTERNAL_TRANSCRIPT_SECRET_DO_NOT_LEAK".to_owned()],
        commit_id: None,
        vcs_attribution: None,
        modified_files: vec!["crates/flm-agent/src/mcp/consent.rs".to_owned()],
    });
    registry.register_ensemble_inspection_tool(Arc::new(Mutex::new(ctx)));

    let bound_tool = registry
        .get(&tool_name)
        .expect("lookup rebound inspect_sibling_branch");
    let raw_output = bound_tool
        .execute_sync(&serde_json::json!({
            "branch_id": "branch_alpha",
            "mode": "summary_and_diff"
        }))
        .expect("execute inspect_sibling_branch on registered sibling branch");
    let serialized = raw_output.to_string();
    assert!(
        !serialized.contains("INTERNAL_TRANSCRIPT_SECRET_DO_NOT_LEAK"),
        "intermediate tool transcripts must never leak into inspect_sibling_branch output"
    );

    let parsed: InspectSiblingBranchResult =
        serde_json::from_value(raw_output).expect("deserialize InspectSiblingBranchResult");
    assert_eq!(parsed.turn_id, "turn_l139");
    assert_eq!(parsed.sibling_branch_id, "branch_alpha");
    assert_eq!(parsed.agent_role, "Security Auditor");
    assert_eq!(parsed.mode, InspectSiblingMode::SummaryAndDiff);
    assert_eq!(
        parsed.final_summary,
        "Audited MCP access mode classification."
    );
    assert_eq!(parsed.vcs_attribution_files.len(), 1);
    assert_eq!(
        parsed.vcs_attribution_files[0].path,
        "crates/flm-agent/src/mcp/consent.rs"
    );
}

#[test]
fn agent_inbox_wires_subscription_engine_and_flushes_on_drain() {
    let inbox = AgentInbox::default();
    let engine: &Arc<SubscriptionEngine> = inbox.subscription_engine();

    let sub = engine.register_subscription(SubscriptionRegistration {
        owner_run_id: "run_sub_owner".to_owned(),
        source_topic: "vfs.watch:src/**/*.rs".to_owned(),
        filter_expr: Some("lib.rs".to_owned()),
        max_deliveries: 2,
        expires_at_ms: Some(10_000),
        park_turn: true,
        now_ms: 1_000,
    });
    assert!(inbox.is_run_idle_awaiting("run_sub_owner"));

    let staged_first = engine.notify_vfs_file_change("src/lib.rs", "write", 1_100);
    let staged_second = engine.notify_vfs_file_change("src/lib.rs", "chmod", 1_200);
    assert_eq!(staged_first, 1);
    assert_eq!(staged_second, 1);

    // Before the 300ms debounce window elapses (1_100 + 300 = 1_400), drain returns empty.
    let early = inbox.drain_messages("run_sub_owner", "turn_1", 1_100 + COALESCE_WINDOW_MS - 1);
    assert_eq!(early.len(), 0);

    // Once the 300ms coalesce window elapses, drain_messages automatically flushes the engine.
    let drained = inbox.drain_messages("run_sub_owner", "turn_1", 1_100 + COALESCE_WINDOW_MS);
    assert_eq!(drained.len(), 1);
    match &drained[0] {
        AgentInboxMessage::EventSubscriptionTriggered {
            subscription_id,
            topic,
            payload,
            ..
        } => {
            assert_eq!(*subscription_id, sub.id);
            assert_eq!(topic, "vfs.watch:src/**/*.rs");
            assert!(payload.contains("\"coalesced_count\":2"), "{payload}");
        }
        other => panic!("expected EventSubscriptionTriggered, got {other:?}"),
    }
    assert!(!inbox.is_run_idle_awaiting("run_sub_owner"));
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L78.D.2`: Hard Read-Only `/plan` Dispatcher Policy Gate
//! (`SessionExecutionMode::PlanReadOnly`) & `/plan approve` Bookmark Promotion.
#![cfg(test)]

use flm_agent::{
    BookmarkKind, BookmarkStore, ContentPart, ContextPlanner, Message, MessageId, MessageMeta,
    Role, SUMMARY_MESSAGE_PREFIX, ToolError,
};
use flm_chat::{
    CapabilitySet, PlanArtifact, PlanCommand, SessionExecutionMode, approve_plan,
    enforce_plan_mode_gate, parse_plan_command,
};

#[test]
fn test_plan_mode_readonly_gate_blocks_mutating_tools_and_promotes_bookmark_on_approve() {
    // 1. Activate PlanReadOnly via `/plan on <prompt>`
    let cmd = parse_plan_command("on Design 4-way rewind and stop-hook evaluator");
    assert_eq!(
        cmd,
        PlanCommand::On {
            prompt: Some("Design 4-way rewind and stop-hook evaluator".to_owned())
        }
    );
    let mut mode = SessionExecutionMode::PlanReadOnly;
    assert!(mode.is_plan_read_only());

    // 2. All mutating tools (`file_write`, `edit_file`, `shell`, `python`) MUST fail with ToolError::DeniedInPlanMode
    for mutating_tool in ["file_write", "edit_file", "shell", "python"] {
        let res = enforce_plan_mode_gate(mode, mutating_tool);
        assert!(
            matches!(
                res,
                Err(ToolError::DeniedInPlanMode { ref name, ref guidance })
                if name.as_str() == mutating_tool && guidance.contains(".flm/plans/")
            ),
            "mutating tool '{mutating_tool}' must be rejected with ToolError::DeniedInPlanMode, got {res:?}"
        );
    }

    // 3. Read-only tools in `CapabilitySet::READ_ONLY` MUST be permitted in PlanReadOnly mode
    for ro_tool in CapabilitySet::READ_ONLY.allowed_tools() {
        assert!(
            enforce_plan_mode_gate(mode, ro_tool).is_ok(),
            "read-only tool '{ro_tool}' must be allowed in PlanReadOnly mode"
        );
    }

    // 4. `/plan approve` transitions mode -> SessionExecutionMode::Standard, pins PlanArtifact
    //    as a durable BookmarkKind::Constraint, and unlocks mutating tools.
    let bookmarks = BookmarkStore::new();
    let plan = PlanArtifact::new(
        "plan_l78",
        "Track L78 Wave 2 Implementation Plan",
        vec![
            "Implement WorkspaceCheckpointStore in crates/flm-vcs/src/checkpoint.rs".to_owned(),
            "Enforce CapabilitySet::READ_ONLY in turn_tool_dispatch.rs".to_owned(),
        ],
        "Ensure all mutating tools are gated before reaching the sandbox.",
    );

    let (pinned_bookmark, kickoff_prompt) =
        approve_plan(&mut mode, &plan, &bookmarks, 3).expect("approve_plan must succeed");

    assert_eq!(
        mode,
        SessionExecutionMode::Standard,
        "/plan approve must transition SessionExecutionMode back to Standard"
    );
    assert!(
        matches!(
            pinned_bookmark.kind,
            BookmarkKind::Constraint { ref source } if source == "plan_artifact:plan_l78"
        ),
        "PlanArtifact must be pinned as BookmarkKind::Constraint"
    );
    assert!(kickoff_prompt.contains("Proceed with Step 1"));

    // 5. Mutating tools are now unlocked in Standard mode:
    for mutating_tool in ["file_write", "edit_file", "shell", "python"] {
        assert!(
            enforce_plan_mode_gate(mode, mutating_tool).is_ok(),
            "mutating tool '{mutating_tool}' must be unlocked after /plan approve"
        );
    }

    // 6. Verify the pinned constraint bookmark survives context compaction (`ContextPlanner::force_compact`):
    let mut messages = vec![
        Message {
            id: MessageId::new("sys"),
            role: Role::System,
            content: vec![ContentPart::Text("System prompt".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("u1"),
            role: Role::User,
            content: vec![ContentPart::Text("Create implementation plan".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("a1"),
            role: Role::Assistant,
            content: vec![ContentPart::Text("Drafted plan_l78".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("u2"),
            role: Role::User,
            content: vec![ContentPart::Text("Execute Step 1".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("a2"),
            role: Role::Assistant,
            content: vec![ContentPart::Text("Completed Step 1".to_owned())],
            meta: MessageMeta::default(),
        },
    ];
    let planner = ContextPlanner::default();
    let compact_ev = planner.force_compact(&mut messages, &[], &bookmarks);
    assert_eq!(compact_ev.preserved_bookmarks_count, 1);
    let summary_msg = messages
        .iter()
        .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
        .expect("summary node must exist after compaction");
    let Some(ContentPart::Text(summary_xml)) = summary_msg.content.first() else {
        panic!("expected text summary");
    };
    assert!(
        summary_xml.contains("Approved Plan: Track L78 Wave 2 Implementation Plan"),
        "approved plan constraint bookmark must survive context compaction: {summary_xml}"
    );
}

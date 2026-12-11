// verification-level: V5
//! Integration and Gate R verification tests for `L112.D.1`:
//! - `#[llm_tool] inspect_sibling_branch` (`mode = "summary_and_diff"` and `mode = "read_file"`)
//!   with context-bounded cross-read (excluding intermediate tool transcripts) and active
//!   `EnsembleTurnGroup` authorization check.
//! - `/ensemble <K> <prompt>` and `/split [roleA | roleB] <prompt>` slash command parsing and
//!   `EnsembleTurnGroup` initialization in `crates/flm-chat/src/slash_commands_ext.rs`.
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use flm_agent::{
    Tool, ToolError,
    tools::{
        EnsembleInspectionContext, InspectSiblingBranchResult, InspectSiblingBranchTool,
        InspectSiblingMode, SiblingBranchRecord,
    },
};
use flm_box::InMemoryBoxVfs;
use flm_chat::{
    ChatApp,
    ensemble::EnsembleTurnGroup,
    tree::ConversationTree,
    types::{ConversationId, MessageId, PresetId, TurnId},
};
use flm_vcs::{
    ChangeId, CommitId, JjWorkspaceEngine, MerkleTreeSnapshot, VcsActorKind, VcsAttribution,
    provenance::compute_tree_digest,
};
use serde_json::json;

fn create_test_merkle_tree(files: &[(&str, &[u8])]) -> MerkleTreeSnapshot {
    let mut file_map = BTreeMap::new();
    for (path, content) in files {
        let _prev = file_map.insert((*path).to_owned(), Arc::from(*content));
    }
    let tree_digest = compute_tree_digest(&file_map);
    MerkleTreeSnapshot {
        tree_digest,
        files: file_map,
    }
}

#[test]
fn test_inspect_sibling_branch_summary_diff_conflicts_and_read_file_without_tool_transcripts() {
    let vfs = Arc::new(InMemoryBoxVfs::new("/workspace"));
    let mut engine =
        JjWorkspaceEngine::new_virtual("/workspace", vfs).expect("new_virtual must succeed");

    let base_source_text =
        "pub fn compute_rate(base: u32) -> u32 {\n    let factor = 1;\n    base * factor\n}\n";
    let base_merkle_tree =
        create_test_merkle_tree(&[("/workspace/src/lib.rs", base_source_text.as_bytes())]);
    let base_commit_id = engine.record_snapshot_commit_attributed(
        vec![engine.jj_commit_id().clone()],
        ChangeId("ch_c0".to_owned()),
        base_merkle_tree,
        "base C0 snapshot",
        None,
    );

    // Branch A (caller) modifies `let factor = 1;` -> `let factor = 2;`
    let caller_code =
        "pub fn compute_rate(base: u32) -> u32 {\n    let factor = 2;\n    base * factor\n}\n";
    let caller_merkle =
        create_test_merkle_tree(&[("/workspace/src/lib.rs", caller_code.as_bytes())]);
    let caller_commit = engine.record_snapshot_commit_attributed(
        vec![base_commit_id.clone()],
        ChangeId("ch_branch_a".to_owned()),
        caller_merkle,
        "branch_a mutation",
        None,
    );

    // Branch B (sibling) modifies `let factor = 1;` -> `let factor = 3;` (colliding hunk!)
    let sibling_code =
        "pub fn compute_rate(base: u32) -> u32 {\n    let factor = 3;\n    base * factor\n}\n";
    let sibling_merkle =
        create_test_merkle_tree(&[("/workspace/src/lib.rs", sibling_code.as_bytes())]);
    let attr_b = VcsAttribution {
        actor_kind: VcsActorKind::Subagent,
        agent_id: "ensemble:branch_b".to_owned(),
        agent_role: "Security Auditor".to_owned(),
        conversation_id: None,
        turn_id: Some("turn_ens_1".to_owned()),
        tool_name: Some("edit_file".to_owned()),
        tool_call_id: None,
        script_or_command: None,
        timestamp_epoch_secs: 1_700_000_000,
    };
    let sibling_commit = engine.record_snapshot_commit_attributed(
        vec![base_commit_id.clone()],
        ChangeId("ch_branch_b".to_owned()),
        sibling_merkle,
        "branch_b mutation",
        Some(attr_b.clone()),
    );

    let vcs_arc = Arc::new(Mutex::new(engine));
    let mut ctx = EnsembleInspectionContext::new("turn_ens_1", base_commit_id)
        .with_caller_branch("branch_a")
        .with_vcs_engine(vcs_arc);

    ctx.register_branch(SiblingBranchRecord {
        branch_id: "branch_a".to_owned(),
        agent_role: "Minimal Coder".to_owned(),
        final_summary: "Updated factor to 2.".to_owned(),
        raw_tool_transcripts: vec![
            "raw_tool_transcript: edit_file(src/lib.rs) -> 14500 tokens".to_owned(),
        ],
        commit_id: Some(caller_commit),
        vcs_attribution: None,
        modified_files: vec!["/workspace/src/lib.rs".to_owned()],
    });
    ctx.register_branch(SiblingBranchRecord {
        branch_id: "branch_b".to_owned(),
        agent_role: "Security Auditor".to_owned(),
        final_summary: "Updated factor to 3 with bounds check.".to_owned(),
        raw_tool_transcripts: vec![
            "raw_tool_transcript: edit_file(src/lib.rs) -> 18200 tokens".to_owned(),
        ],
        commit_id: Some(sibling_commit),
        vcs_attribution: Some(attr_b),
        modified_files: vec!["/workspace/src/lib.rs".to_owned()],
    });

    let tool = InspectSiblingBranchTool::new(Arc::new(Mutex::new(ctx)));

    // 1. Verify summary_and_diff mode returns exact C0 -> CB unified diff and AlgebraicConflictHunks
    let summary_val = tool
        .execute_sync(&json!({
            "branch_id": "branch_b",
            "mode": "summary_and_diff",
        }))
        .expect("inspect_sibling_branch summary_and_diff must succeed");
    let raw_json_str = summary_val.to_string();
    assert!(
        !raw_json_str.contains("raw_tool_transcript"),
        "inspect_sibling_branch MUST NOT include intermediate tool-call transcripts in its output"
    );
    let parsed: InspectSiblingBranchResult =
        serde_json::from_value(summary_val).expect("deserialize InspectSiblingBranchResult");
    assert_eq!(parsed.mode, InspectSiblingMode::SummaryAndDiff);
    assert_eq!(parsed.sibling_branch_id, "branch_b");
    assert_eq!(parsed.agent_role, "Security Auditor");
    assert_eq!(
        parsed.final_summary,
        "Updated factor to 3 with bounds check."
    );
    assert_eq!(parsed.vcs_attribution_files.len(), 1);
    assert_eq!(
        parsed.vcs_attribution_files[0]
            .attribution
            .as_ref()
            .expect("must have attribution")
            .agent_id,
        "ensemble:branch_b"
    );
    assert!(
        parsed.unified_diff.contains("-    let factor = 1;")
            && parsed.unified_diff.contains("+    let factor = 3;"),
        "unified_diff must contain exact C0 -> CB hunk, got:\n{}",
        parsed.unified_diff
    );
    assert!(
        !parsed.conflict_hunks.is_empty(),
        "3-way conflict between CA (factor=2) and CB (factor=3) must produce AlgebraicConflictHunks"
    );

    // 2. Verify read_file mode returns exact file contents from CB
    let read_val = tool
        .execute_sync(&json!({
            "branch_id": "branch_b",
            "mode": "read_file",
            "path": "src/lib.rs",
        }))
        .expect("inspect_sibling_branch read_file must succeed");
    let read_parsed: InspectSiblingBranchResult =
        serde_json::from_value(read_val).expect("deserialize read_file result");
    assert_eq!(read_parsed.file_content.as_deref(), Some(sibling_code));
}

#[test]
fn test_ensemble_and_split_slash_commands_parse_and_initialize_turn_group() {
    let (specs_ens, prompt_ens) =
        ChatApp::parse_ensemble_or_split_command("/ensemble 2 Optimize attention kernel")
            .expect("parse /ensemble 2 must succeed")
            .expect("must match /ensemble command");
    assert_eq!(specs_ens.len(), 2);
    assert_eq!(specs_ens[0].branch_id.as_str(), "branch_1");
    assert_eq!(specs_ens[1].branch_id.as_str(), "branch_2");
    assert_eq!(prompt_ens, "Optimize attention kernel");

    let (specs_split, prompt_split) =
        ChatApp::parse_ensemble_or_split_command("/split [coder | auditor] Verify memory safety")
            .expect("parse /split [coder | auditor] must succeed")
            .expect("must match /split command");
    assert_eq!(specs_split.len(), 2);
    assert_eq!(specs_split[0].branch_id.as_str(), "branch_coder");
    assert_eq!(specs_split[0].agent_role, "coder");
    assert_eq!(specs_split[1].branch_id.as_str(), "branch_auditor");
    assert_eq!(specs_split[1].agent_role, "auditor");
    assert_eq!(prompt_split, "Verify memory safety");

    let mut tree = ConversationTree::new(
        ConversationId::new("conv_slash_test"),
        PresetId::new("default"),
    );
    let _user_msg_id = tree
        .append_user_message(prompt_split.clone(), Vec::new())
        .expect("append user prompt");
    let group = EnsembleTurnGroup::new(
        TurnId::new("turn_split_1"),
        MessageId::new("msg_ensemble_slot_1"),
        CommitId("c0_root".to_owned()),
        &specs_split,
    );
    let slot_id = tree
        .append_ensemble_turn(group, prompt_split)
        .expect("append_ensemble_turn must succeed");
    let _slot_node = tree.nodes.get(&slot_id).expect("ensemble slot node");
    let stored_group = tree
        .ensemble_turns
        .get(&slot_id)
        .expect("must store EnsembleTurnGroup");
    assert_eq!(stored_group.branches.len(), 2);
    assert_eq!(stored_group.branches[0].branch_id.as_str(), "branch_coder");
    assert_eq!(
        stored_group.branches[1].branch_id.as_str(),
        "branch_auditor"
    );
}

#[test]
fn test_gate_r_inspect_sibling_branch_outside_turn_group_returns_permission_denied() {
    let ctx = EnsembleInspectionContext::new("turn_ens_gate_r", CommitId("c0_base".to_owned()));
    let tool = InspectSiblingBranchTool::new(Arc::new(Mutex::new(ctx)));

    let err = tool
        .execute_sync(&json!({
            "branch_id": "rogue_external_branch",
            "mode": "summary_and_diff",
        }))
        .expect_err(
            "Gate R: attempting inspect_sibling_branch on a branch outside active EnsembleTurnGroup MUST fail",
        );

    match err {
        ToolError::PermissionDenied { reason, .. } => {
            assert!(
                reason.contains("outside the active EnsembleTurnGroup"),
                "expected explicit EnsembleTurnGroup permission error, got: {reason}"
            );
        }
        other => panic!("expected ToolError::PermissionDenied, got: {other:?}"),
    }
}

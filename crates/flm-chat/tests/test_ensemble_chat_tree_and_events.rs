// verification-level: V5
//! Integration tests for Ensemble & Parallel Split Turns: single-slot timeline node,
//! branch switcher state, and fork provenance (`Track L112.C`).
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_chat::{
    ensemble::{EnsembleBranchSpec, EnsembleResolutionOutcome, EnsembleTurnGroup},
    events::ChatEvent,
    tree::ConversationTree,
    types::{BranchId, ConversationId, MessageId, PresetId, TurnId},
};
use flm_vcs::engine::CommitId;

#[test]
fn test_ensemble_single_slot_timeline_node_and_branch_switching() {
    let conv_id = ConversationId::new("test_ensemble_conv");
    let mut tree = ConversationTree::new(conv_id, PresetId::new("default"));

    // User prompt
    let user_msg_id = tree
        .append_user_message("Refactor parser for zero allocation".to_owned(), Vec::new())
        .expect("user message");

    let branch_a = BranchId::new("branch_a_fast");
    let branch_b = BranchId::new("branch_b_safe");

    let specs = vec![
        EnsembleBranchSpec {
            branch_id: branch_a.clone(),
            agent_role: "Zero-Copy Optimizer".to_owned(),
            model_override: None,
            system_prompt_override: None,
        },
        EnsembleBranchSpec {
            branch_id: branch_b.clone(),
            agent_role: "Defensive Auditor".to_owned(),
            model_override: None,
            system_prompt_override: None,
        },
    ];

    let base_msg_id = MessageId::new("asst_ensemble_node");
    let base_commit = CommitId("commit_pre_turn_0".to_owned());
    let turn_id = TurnId::new("turn_ensemble_1");

    let turn_group = EnsembleTurnGroup::new(turn_id, base_msg_id.clone(), base_commit, &specs);
    assert_eq!(turn_group.branches.len(), 2);
    assert_eq!(turn_group.active_view_branch, branch_a);
    assert!(!turn_group.is_all_complete());

    // Append as a single timeline node
    let appended_id = tree
        .append_ensemble_turn(
            turn_group,
            "Evaluating two implementations in parallel...".to_owned(),
        )
        .expect("append ensemble turn");

    assert_eq!(appended_id, base_msg_id);

    // Assert that the conversation tree cursor points to the base message
    assert_eq!(tree.cursor.as_ref(), Some(&base_msg_id));

    // Verify exactly one message node was appended for the assistant turn (single-slot timeline)
    let parent_node = tree.nodes.get(&user_msg_id).expect("user node");
    assert_eq!(
        parent_node.children.len(),
        1,
        "ensemble turn must occupy exactly one child slot under the user prompt"
    );
    assert_eq!(parent_node.children[0], base_msg_id);

    // Verify retrieved group
    let retrieved_group = tree
        .ensemble_turns
        .get(&base_msg_id)
        .expect("ensemble turn group must be stored on tree");
    assert_eq!(retrieved_group.branches.len(), 2);
    assert_eq!(retrieved_group.active_view_branch, branch_a);

    // Test in-place branch view switching without altering tree hierarchy
    let mut mutable_group = retrieved_group.clone();
    mutable_group.switch_active_view(branch_b.clone());
    assert_eq!(mutable_group.active_view_branch, branch_b);

    // Complete generation on both branches
    mutable_group.branches[0].is_complete = true;
    mutable_group.branches[0].tok_per_sec = 42.5;
    mutable_group.branches[1].is_complete = true;
    mutable_group.branches[1].tok_per_sec = 44.0;
    assert!(mutable_group.is_all_complete());

    // Resolve by picking Branch A
    let resolution = EnsembleResolutionOutcome::AcceptedWinner {
        winner_branch: branch_a,
        applied_commit: CommitId("commit_branch_a_accepted".to_owned()),
    };

    tree.resolve_ensemble_turn_outcome(&base_msg_id, resolution.clone())
        .expect("resolve outcome");

    let resolved_node = tree.nodes.get(&base_msg_id).expect("resolved node");
    assert_eq!(
        resolved_node.execution_status,
        Some(flm_chat::types::TurnExecutionStatus::Completed),
        "resolved ensemble turn must be marked Completed"
    );

    let final_group = tree.ensemble_turns.get(&base_msg_id).expect("final group");
    assert_eq!(final_group.resolution, Some(resolution));
}

#[test]
fn test_ensemble_hard_split_fork_conversation_provenance() {
    let source_conv_id = ConversationId::new("source_parent_conv");
    let mut source_tree = ConversationTree::new(source_conv_id.clone(), PresetId::new("default"));
    source_tree.title = "Main Project Exploration".to_owned();

    let _u1 = source_tree
        .append_user_message("Explore alternatives".to_owned(), Vec::new())
        .expect("user msg");

    let branch_b = BranchId::new("branch_b_alternative");
    let target_conv_id = ConversationId::new("forked_child_conv");

    // Perform fork_conversation_from_node to fork Branch B into an independent conversation
    let forked_tree = source_tree.fork_conversation_from_node(
        target_conv_id.clone(),
        branch_b.clone(),
        Some(128),
    );

    assert_eq!(
        forked_tree.active_branch_override.as_ref(),
        Some(&branch_b),
        "forked tree must inherit target branch override"
    );
    assert_eq!(
        forked_tree.forked_from_conversation_id.as_ref(),
        Some(&source_conv_id),
        "forked conversation must record provenance link to parent"
    );
    assert_eq!(
        forked_tree.parent_conversation_id.as_ref(),
        Some(&source_conv_id)
    );
    assert_eq!(forked_tree.shared_kv_prefix_tokens, Some(128));
    assert_eq!(forked_tree.conversation_id, target_conv_id);
}

#[test]
fn test_ensemble_chat_events_serialization() {
    let turn_id = TurnId::new("turn_123");
    let base_msg_id = MessageId::new("msg_456");
    let branch_id = BranchId::new("branch_fast");

    let event_created = ChatEvent::EnsembleTurnCreated {
        turn_id: turn_id.clone(),
        base_message_id: base_msg_id,
        branch_count: 2,
    };

    let event_updated = ChatEvent::EnsembleBranchUpdated {
        turn_id: turn_id.clone(),
        branch_id,
        tok_per_sec: 48.2,
        is_complete: true,
    };

    let event_resolved = ChatEvent::EnsembleTurnResolved {
        turn_id,
        resolution_kind: "accepted_winner".to_owned(),
    };

    let json_created = serde_json::to_string(&event_created).expect("serialize created");
    assert!(json_created.contains("\"type\":\"ensemble_turn_created\""));
    assert!(json_created.contains("\"branch_count\":2"));

    let json_updated = serde_json::to_string(&event_updated).expect("serialize updated");
    assert!(json_updated.contains("\"type\":\"ensemble_branch_updated\""));
    assert!(json_updated.contains("\"branch_id\":\"branch_fast\""));

    let json_resolved = serde_json::to_string(&event_resolved).expect("serialize resolved");
    assert!(json_resolved.contains("\"type\":\"ensemble_turn_resolved\""));
    assert!(json_resolved.contains("\"resolution_kind\":\"accepted_winner\""));
}

#[test]
fn test_ensemble_gate_r_red_before_green_single_slot_check() {
    let conv_id = ConversationId::new("gate_r_conv");
    let mut tree = ConversationTree::new(conv_id, PresetId::new("default"));

    let u_id = tree
        .append_user_message("prompt".to_owned(), Vec::new())
        .expect("user");

    // Invariant holds for any K >= 1: here K=3 branches in ensemble
    let turn_group = EnsembleTurnGroup::new(
        TurnId::new("t1"),
        MessageId::new("ensemble_base"),
        CommitId("c0".to_owned()),
        &[
            EnsembleBranchSpec {
                branch_id: BranchId::new("b1"),
                agent_role: "Role 1".to_owned(),
                model_override: None,
                system_prompt_override: None,
            },
            EnsembleBranchSpec {
                branch_id: BranchId::new("b2"),
                agent_role: "Role 2".to_owned(),
                model_override: None,
                system_prompt_override: None,
            },
            EnsembleBranchSpec {
                branch_id: BranchId::new("b3"),
                agent_role: "Role 3".to_owned(),
                model_override: None,
                system_prompt_override: None,
            },
        ],
    );

    tree.append_ensemble_turn(turn_group, "running".to_owned())
        .expect("append");

    let user_node = tree.nodes.get(&u_id).expect("node");

    // Gate R Invariant: Children count must be exactly 1 (NEVER multiple top-level siblings directly under prompt)
    assert_eq!(
        user_node.children.len(),
        1,
        "Gate R Red-Before-Green: ensemble turn MUST occupy exactly 1 child slot"
    );
}

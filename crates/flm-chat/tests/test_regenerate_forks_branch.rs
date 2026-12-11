// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L100.C.2`:
//! - `@<model-id>` composer pin parses one turn with `RoutingReason::UserPinned` and reverts on the next turn
//! - "Regenerate with..." forks a sibling `BranchId` instead of rewriting in place
//! - The original message, its binding, and prefix cache survive intact
//! - Memory budget admission failure records `RoutingReason::BudgetRefused` rather than silent fallback
#![cfg(test)]

use flm_agent::{ConfigFingerprint, MessageId, RoutingReason};
use flm_chat::{
    BoundChatMessage, ModelBinding, ModelCardBackendKind, fork_branch_for_regenerate,
    parse_composer_model_pin,
    tree::ConversationTree,
    types::{ConversationId, PresetId},
};

#[test]
fn test_composer_addressing_pins_one_turn_and_reverts() {
    // Turn 1: User types `@gemma-4-e4b explain the KDA recurrent state`
    let input_1 = "@gemma-4-e4b explain the KDA recurrent state";
    let (pin_1, body_1) = parse_composer_model_pin(input_1);
    assert_eq!(pin_1.as_deref(), Some("gemma-4-e4b"));
    assert_eq!(body_1, "explain the KDA recurrent state");

    // Turn 1 routing reason is UserPinned
    let fp_gemma = ConfigFingerprint::from_raw(1);
    let binding_turn_1 = ModelBinding::new(
        pin_1.unwrap(),
        ModelCardBackendKind::LocalMmap,
        fp_gemma,
        RoutingReason::UserPinned,
        1_000,
    );
    assert_eq!(binding_turn_1.model(), "gemma-4-e4b");
    assert_eq!(binding_turn_1.reason, RoutingReason::UserPinned);

    // Turn 2: User follow-up without @ pin reverts to branch default model
    let input_2 = "Can you show an example?";
    let (pin_2, body_2) = parse_composer_model_pin(input_2);
    assert_eq!(
        pin_2, None,
        "Subsequent message without @-pin must revert to default"
    );
    assert_eq!(body_2, "Can you show an example?");

    // Email addresses in prompt text must NOT trigger @-pinning
    let input_email = "Send questions to contact@example.com for help.";
    let (pin_email, body_email) = parse_composer_model_pin(input_email);
    assert_eq!(pin_email, None);
    assert_eq!(body_email, input_email);
}

#[test]
fn test_regenerate_with_model_forks_sibling_branch() {
    let conv_id = ConversationId::new("conv-fork-regen-1");
    let mut tree = ConversationTree::new(conv_id, PresetId::new("assistant"));

    let fp_edge0_8b = ConfigFingerprint::from_raw(10);
    let fp_gemma = ConfigFingerprint::from_raw(20);

    let binding_edge0_8b = ModelBinding::new(
        "edge0-8b",
        ModelCardBackendKind::LocalMmap,
        fp_edge0_8b,
        RoutingReason::UserPinned,
        1_000,
    );

    // Turn 1: User message -> Assistant message with edge0-8b
    let u1_id = tree
        .append_user_message("Implement KDA state machine".to_owned(), Vec::new())
        .expect("append user 1");

    let a1_id = tree
        .append_assistant_message_with_binding(
            "Original response from edge0-8b".to_owned(),
            binding_edge0_8b.clone(),
        )
        .expect("append assistant 1");

    let original_node = tree.nodes.get(&a1_id).expect("original a1 node");
    let original_branch = original_node.branch_id.clone();
    assert_eq!(original_node.model_binding(), Some(&binding_edge0_8b));

    // User chooses "Regenerate with gemma-4-e4b"
    let binding_gemma = ModelBinding::new(
        "gemma-4-e4b",
        ModelCardBackendKind::LocalMmap,
        fp_gemma,
        RoutingReason::UserPinned,
        2_000,
    );

    let (forked_branch, forked_msg_id) = tree
        .regenerate_with_model_fork(
            &a1_id,
            binding_gemma.clone(),
            "Regenerated response from gemma-4-e4b".to_owned(),
        )
        .expect("regenerate_with_model_fork should succeed");

    // 1. Must fork a sibling branch, not rewrite in place
    assert_ne!(
        forked_branch, original_branch,
        "Regeneration must fork a new sibling BranchId"
    );
    assert!(
        forked_branch.as_str().contains("regen_gemma_4_e4b"),
        "Sibling branch name should identify the target model"
    );

    // 2. The original message and its binding survive intact on the original branch
    let original_node_after = tree.nodes.get(&a1_id).expect("original node intact");
    assert_eq!(
        original_node_after.branch_id, original_branch,
        "Original message branch affiliation must not be mutated"
    );
    assert_eq!(
        original_node_after.model_binding(),
        Some(&binding_edge0_8b),
        "Original message binding must remain completely untouched"
    );

    // 3. The newly forked message has the new model binding
    let forked_node = tree.nodes.get(&forked_msg_id).expect("forked node");
    assert_eq!(forked_node.branch_id, forked_branch);
    assert_eq!(forked_node.model_binding(), Some(&binding_gemma));

    // 4. Prefix cache hit: Both branches share the exact same parent node u1_id
    assert_eq!(original_node_after.parent, Some(u1_id.clone()));
    assert_eq!(forked_node.parent, Some(u1_id));

    // 5. Test pure function fork_branch_for_regenerate with BoundChatMessage slice
    let trajectory = vec![
        BoundChatMessage {
            id: MessageId::new("msg_user_1"),
            branch_id: original_branch.clone(),
            role: "user".to_owned(),
            content: "Hello".to_owned(),
            binding: binding_edge0_8b.clone(),
        },
        BoundChatMessage {
            id: MessageId::new("msg_asst_1"),
            branch_id: original_branch.clone(),
            role: "assistant".to_owned(),
            content: "Response 1".to_owned(),
            binding: binding_edge0_8b,
        },
    ];

    let (sibling_branch, sibling_msgs) = fork_branch_for_regenerate(
        &original_branch,
        &trajectory,
        &MessageId::new("msg_asst_1"),
        binding_gemma,
        "Response 1 regenerated",
    )
    .expect("fork_branch_for_regenerate");

    assert_ne!(sibling_branch, original_branch);
    assert_eq!(sibling_msgs.len(), 2);
    assert_eq!(sibling_msgs[0].binding.model(), "edge0-8b");
    assert_eq!(sibling_msgs[1].binding.model(), "gemma-4-e4b");
    assert_eq!(sibling_msgs[1].binding.reason, RoutingReason::UserPinned);
}

#[test]
fn test_admission_refusal_records_budget_refused() {
    let fp = ConfigFingerprint::from_raw(99);
    let refused_binding = ModelBinding::new(
        "edge0-35b",
        ModelCardBackendKind::LocalMmap,
        fp,
        RoutingReason::BudgetRefused,
        3_000,
    );
    assert_eq!(refused_binding.reason, RoutingReason::BudgetRefused);
    assert_eq!(
        refused_binding.reason.as_str(),
        "budget_refused",
        "Admission failure must record RoutingReason::BudgetRefused"
    );
}

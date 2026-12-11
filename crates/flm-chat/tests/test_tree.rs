// verification-level: V5
//! Unit and integration tests for `ConversationTree`, non-destructive branching, and cursor navigation.
#![cfg(test)]

use std::error::Error;

use flm_agent::ContentPart;
use flm_chat::{
    ConversationTree, FinishReason, MessageId, PresetId, TurnStats, Usage,
    error::ChatError,
    events::ChatEvent,
    types::{BranchId, ConversationId, DEFAULT_BRANCH_ID, INITIAL_ROOT_BRANCH_ID},
};

#[test]
fn test_tree_linear_conversation() -> Result<(), Box<dyn Error>> {
    let conv_id = ConversationId::new("conv_linear_1");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());

    assert_eq!(tree.conversation_id, conv_id);
    assert!(tree.root.is_none());
    assert!(tree.cursor.is_none());
    assert_eq!(tree.total_message_count(), 0);

    let user_msg_id = tree.append_user_message("Hello from user".to_owned(), Vec::new())?;

    assert_eq!(tree.title, "Hello from user");
    assert_eq!(tree.root, Some(user_msg_id.clone()));
    assert_eq!(tree.cursor, Some(user_msg_id.clone()));
    assert_eq!(tree.total_message_count(), 1);

    let asst_msg_id = tree.append_assistant_placeholder(Some("edge0-8b".to_owned()))?;

    assert_eq!(tree.cursor, Some(asst_msg_id.clone()));
    assert_eq!(tree.total_message_count(), 2);

    let delta_ev = ChatEvent::Delta {
        text: "Hello! How can I help you?".to_owned(),
    };
    tree.apply_event_to_active_message(&delta_ev)?;

    let done_ev = ChatEvent::Done {
        reason: FinishReason::Stop,
        usage: Usage {
            prompt_tokens: 5,
            completion_tokens: 7,
            total_tokens: 12,
        },
        stats: TurnStats {
            ttft_ms: 10.0,
            decode_tok_s: 80.0,
            total_duration_ms: 90.0,
            tool_call_count: 0,
            tokens_generated: 7,
            prompt_tokens: 5,
        },
    };
    tree.apply_event_to_active_message(&done_ev)?;

    tree.validate_invariants()?;

    let path = tree.path_to_cursor();
    assert_eq!(path.len(), 2);
    assert_eq!(path.first().map(|n| &n.id), Some(&user_msg_id));
    assert_eq!(path.get(1).map(|n| &n.id), Some(&asst_msg_id));

    let messages = tree.active_messages();
    assert_eq!(messages.len(), 2);
    assert_eq!(
        messages.first().map(|m| &m.content),
        Some(&vec![ContentPart::Text("Hello from user".to_owned())])
    );
    assert_eq!(
        messages.get(1).map(|m| &m.content),
        Some(&vec![ContentPart::Text(
            "Hello! How can I help you?".to_owned()
        )])
    );
    Ok(())
}

#[test]
fn test_tree_regenerate_assistant_creates_sibling() -> Result<(), Box<dyn Error>> {
    let conv_id = ConversationId::new("conv_regen_1");
    let mut tree = ConversationTree::new(conv_id, PresetId::assistant());

    let u1 = tree.append_user_message("What is 2+2?".to_owned(), Vec::new())?;
    let a1 = tree.append_assistant_placeholder(None)?;

    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "2+2 is 4.".to_owned(),
    })?;

    // Regenerate a1
    let a2 = tree.regenerate_assistant_message(&a1, None)?;
    assert_ne!(a1, a2);
    assert_eq!(tree.cursor, Some(a2.clone()));

    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "The sum of 2 and 2 is equal to 4.".to_owned(),
    })?;

    tree.validate_invariants()?;

    // Verify parent has 2 children (siblings)
    let parent_node = tree.nodes.get(&u1).ok_or("u1 node not found")?;
    assert_eq!(parent_node.children.len(), 2);
    assert_eq!(parent_node.children.first(), Some(&a1));
    assert_eq!(parent_node.children.get(1), Some(&a2));

    // Verify sibling info calculation: ‹ 1/2 › and ‹ 2/2 ›
    let sib_info_a1 = tree.sibling_info(&a1)?;
    assert_eq!(sib_info_a1, (1, 2));

    let sib_info_a2 = tree.sibling_info(&a2)?;
    assert_eq!(sib_info_a2, (2, 2));

    // Verify path to cursor reflects active branch (u1 -> a2)
    let active_path = tree.path_to_cursor();
    assert_eq!(active_path.len(), 2);
    assert_eq!(active_path.first().map(|n| &n.id), Some(&u1));
    assert_eq!(active_path.get(1).map(|n| &n.id), Some(&a2));

    // Switching back to a1 restores original active path
    tree.set_cursor(a1.clone())?;
    let reverted_path = tree.path_to_cursor();
    assert_eq!(reverted_path.len(), 2);
    assert_eq!(reverted_path.get(1).map(|n| &n.id), Some(&a1));
    Ok(())
}

#[test]
fn test_tree_edit_user_message_branching() -> Result<(), Box<dyn Error>> {
    let conv_id = ConversationId::new("conv_edit_branch_1");
    let mut tree = ConversationTree::new(conv_id, PresetId::assistant());

    let u1 = tree.append_user_message("First user question".to_owned(), Vec::new())?;
    let a1 = tree.append_assistant_placeholder(None)?;
    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "First answer".to_owned(),
    })?;

    let u2 = tree.append_user_message("Second user question".to_owned(), Vec::new())?;
    let a2 = tree.append_assistant_placeholder(None)?;
    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "Second answer".to_owned(),
    })?;

    assert_eq!(tree.total_message_count(), 4);
    assert_eq!(tree.cursor, Some(a2.clone()));

    // Edit u2 into u2_alt
    let (u2_alt, a2_alt) = tree.branch_user_message(&u2, "Edited second question".to_owned())?;

    assert_eq!(tree.total_message_count(), 6);
    assert_eq!(tree.cursor, Some(a2_alt.clone()));

    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "Edited second answer".to_owned(),
    })?;

    tree.validate_invariants()?;

    // Verify a1 has 2 children: u2 and u2_alt
    let a1_node = tree.nodes.get(&a1).ok_or("a1 node not found")?;
    assert_eq!(a1_node.children.len(), 2);
    assert_eq!(a1_node.children.first(), Some(&u2));
    assert_eq!(a1_node.children.get(1), Some(&u2_alt));

    // Active path now is: u1 -> a1 -> u2_alt -> a2_alt
    let active_path = tree.path_to_cursor();
    assert_eq!(active_path.len(), 4);
    assert_eq!(active_path.first().map(|n| &n.id), Some(&u1));
    assert_eq!(active_path.get(1).map(|n| &n.id), Some(&a1));
    assert_eq!(active_path.get(2).map(|n| &n.id), Some(&u2_alt));
    assert_eq!(active_path.get(3).map(|n| &n.id), Some(&a2_alt));

    // Verify original branch u1 -> a1 -> u2 -> a2 is still present and intact
    let orig_path = tree.path_to_node(&a2)?;
    assert_eq!(orig_path.len(), 4);
    assert_eq!(orig_path.get(2).map(|n| &n.id), Some(&u2));
    assert_eq!(orig_path.get(3).map(|n| &n.id), Some(&a2));
    Ok(())
}

#[test]
fn test_tree_deep_branching_and_invariants() -> Result<(), Box<dyn Error>> {
    let conv_id = ConversationId::new("conv_deep_tree");
    let mut tree = ConversationTree::new(conv_id, PresetId::assistant());

    let mut current_leaf: Option<MessageId> = None;
    let mut checkpoints = Vec::new();

    for i in 0..10 {
        let user_id = tree.append_user_message(format!("User step {i}"), Vec::new())?;
        let asst_id = tree.append_assistant_placeholder(None)?;
        tree.apply_event_to_active_message(&ChatEvent::Delta {
            text: format!("Asst step {i}"),
        })?;

        checkpoints.push((user_id, asst_id.clone()));
        current_leaf = Some(asst_id);
    }

    assert_eq!(tree.total_message_count(), 20);
    tree.validate_invariants()?;

    // Branch from step 4
    let step4_asst = checkpoints.get(4).map(|c| &c.1).ok_or("step 4 missing")?;
    let new_asst = tree.regenerate_assistant_message(step4_asst, None)?;
    assert_ne!(new_asst.as_str(), "");
    tree.apply_event_to_active_message(&ChatEvent::Delta {
        text: "Regenerated step 4".to_owned(),
    })?;

    // Continue this new branch for 3 more steps
    for j in 0..3 {
        let branch_user_id =
            tree.append_user_message(format!("New branch user {j}"), Vec::new())?;
        assert_ne!(branch_user_id.as_str(), "");
        let branch_asst_id = tree.append_assistant_placeholder(None)?;
        assert_ne!(branch_asst_id.as_str(), "");
        tree.apply_event_to_active_message(&ChatEvent::Delta {
            text: format!("New branch asst {j}"),
        })?;
    }

    tree.validate_invariants()?;

    // Switch back to original deepest leaf
    if let Some(orig_leaf) = current_leaf {
        tree.switch_branch(&orig_leaf)?;
        assert_eq!(tree.cursor, Some(orig_leaf));
        assert_eq!(tree.path_to_cursor().len(), 20);
    }
    Ok(())
}

#[test]
fn test_switch_to_branch_strict_without_legacy() -> Result<(), Box<dyn Error>> {
    const UNKNOWN_LEGACY_BRANCH_ID: &str = "b_0";
    const NON_EXISTENT_BRANCH_ID: &str = "b_999";
    const USER_MSG_FIRST: &str = "Message 1";
    const USER_MSG_SECOND: &str = "Message 2";

    let conv_id = ConversationId::new("conv_branch_switch_strict");
    let mut tree = ConversationTree::new(conv_id, PresetId::assistant());

    // 1. Empty tree allows switching to DEFAULT_BRANCH_ID only
    tree.switch_to_branch(&BranchId::new(DEFAULT_BRANCH_ID))?;
    assert!(tree.cursor.is_none());

    // Empty tree rejects any unknown/legacy branch ID without falling back
    let err_legacy = tree.switch_to_branch(&BranchId::new(UNKNOWN_LEGACY_BRANCH_ID));
    assert!(matches!(err_legacy, Err(ChatError::BranchNotFound { .. })));

    let err_nonexistent = tree.switch_to_branch(&BranchId::new(NON_EXISTENT_BRANCH_ID));
    assert!(matches!(
        err_nonexistent,
        Err(ChatError::BranchNotFound { .. })
    ));

    // 2. Add message under INITIAL_ROOT_BRANCH_ID
    let _msg1_id = tree.append_user_message(USER_MSG_FIRST.to_owned(), Vec::new())?;
    let asst1_id = tree.append_assistant_placeholder(None)?;

    // Switching to INITIAL_ROOT_BRANCH_ID succeeds and positions cursor
    tree.switch_to_branch(&BranchId::new(INITIAL_ROOT_BRANCH_ID))?;
    assert!(tree.cursor.is_some());

    // Attempting to switch to b_0 MUST fail, not alias/fallback to b_1
    let err_legacy_after_populated =
        tree.switch_to_branch(&BranchId::new(UNKNOWN_LEGACY_BRANCH_ID));
    assert!(matches!(
        err_legacy_after_populated,
        Err(ChatError::BranchNotFound { .. })
    ));

    // 3. Create a second branch from asst1_id
    let branch2_asst = tree.regenerate_assistant_message(&asst1_id, None)?;
    let branch2_id = tree
        .nodes
        .get(&branch2_asst)
        .map(|n| n.branch_id.clone())
        .ok_or("branch2 node missing")?;
    assert_ne!(branch2_id.as_str(), INITIAL_ROOT_BRANCH_ID);

    let branch2_user = tree.append_user_message(USER_MSG_SECOND.to_owned(), Vec::new())?;

    // Switching back and forth strictly targets the respective branch leaves
    tree.switch_to_branch(&BranchId::new(INITIAL_ROOT_BRANCH_ID))?;
    assert_eq!(tree.cursor, Some(asst1_id));

    tree.switch_to_branch(&branch2_id)?;
    assert_eq!(tree.cursor, Some(branch2_user));

    Ok(())
}

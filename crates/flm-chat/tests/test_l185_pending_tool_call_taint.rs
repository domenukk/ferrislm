// verification-level: V5
#![forbid(unsafe_code)]
//! On-device `L173` scenario 6 regression: the step's own not-yet-executed network tool call
//! (streamed into the tree as a live tool card before dispatch) must not taint its turn, or a
//! headless `http_fetch` / `web_fetch` is denied by `TaintedHeadlessAutoApprover` before it runs.

use flm_agent::{ContentPart, ToolCallId};
use flm_chat::{
    PresetId,
    resume::{
        ResumedTurnTaintTier, derive_resumed_turn_taint_from_tree,
        derive_turn_taint_from_tree_excluding_pending,
    },
    tree::ConversationTree,
    types::ConversationId,
};

fn tree_with_tool_calls(calls: &[(&str, &str)]) -> Result<ConversationTree, String> {
    let mut tree = ConversationTree::new(
        ConversationId::new("conv_pending_taint"),
        PresetId::assistant(),
    );
    tree.append_user_message("serve the page and fetch it".to_owned(), Vec::new())
        .map_err(|e| format!("append_user_message: {e}"))?;
    let asst_id = tree
        .append_assistant_placeholder(None)
        .map_err(|e| format!("append_assistant_placeholder: {e}"))?;
    let node = tree
        .nodes
        .get_mut(&asst_id)
        .ok_or_else(|| format!("assistant node {asst_id:?} missing"))?;
    for (id, name) in calls {
        node.message.content.push(ContentPart::ToolCall {
            id: ToolCallId::new(*id),
            name: (*name).to_owned(),
            arguments: "{}".to_owned(),
        });
    }
    Ok(tree)
}

#[test]
fn pending_network_call_does_not_taint_its_own_turn() -> Result<(), String> {
    let tree = tree_with_tool_calls(&[("call_py", "python"), ("call_fetch", "http_fetch")])?;
    let pending = ToolCallId::new("call_fetch");

    assert_eq!(
        derive_resumed_turn_taint_from_tree(&tree, None),
        ResumedTurnTaintTier::UntrustedNetwork,
        "an executed http_fetch call keeps tainting resumed turns"
    );
    assert_eq!(
        derive_turn_taint_from_tree_excluding_pending(&tree, None, &[&pending]),
        ResumedTurnTaintTier::Trusted,
        "the step's own pending http_fetch must not taint the turn before it runs"
    );
    Ok(())
}

#[test]
fn earlier_network_calls_still_taint_when_a_later_call_is_pending() -> Result<(), String> {
    let tree = tree_with_tool_calls(&[("call_earlier", "web_fetch"), ("call_now", "http_fetch")])?;
    let pending = ToolCallId::new("call_now");

    assert_eq!(
        derive_turn_taint_from_tree_excluding_pending(&tree, None, &[&pending]),
        ResumedTurnTaintTier::UntrustedNetwork,
        "a network call from an earlier step must still taint the turn"
    );
    Ok(())
}

#[test]
fn executed_loopback_fetch_stays_workspace_local_while_external_url_taints() -> Result<(), String> {
    let mut tree = ConversationTree::new(
        ConversationId::new("conv_loopback_taint"),
        PresetId::assistant(),
    );
    tree.append_user_message("fetch local server".to_owned(), Vec::new())
        .map_err(|e| format!("append_user_message: {e}"))?;
    let asst_id = tree
        .append_assistant_placeholder(None)
        .map_err(|e| format!("append_assistant_placeholder: {e}"))?;
    if let Some(node) = tree.nodes.get_mut(&asst_id) {
        node.message.content.push(ContentPart::ToolCall {
            id: ToolCallId::new("call_local_web"),
            name: "web_fetch".to_owned(),
            arguments: r#"{"url":"http://127.0.0.1:8765/index.html"}"#.to_owned(),
        });
    }
    assert_eq!(
        derive_resumed_turn_taint_from_tree(&tree, None),
        ResumedTurnTaintTier::WorkspaceLocal,
        "a loopback web_fetch call must stay WorkspaceLocal rather than blocking later tools"
    );

    if let Some(node) = tree.nodes.get_mut(&asst_id) {
        node.message.content.push(ContentPart::ToolCall {
            id: ToolCallId::new("call_remote"),
            name: "web_fetch".to_owned(),
            arguments: r#"{"url":"https://example.invalid/page"}"#.to_owned(),
        });
    }
    assert_eq!(
        derive_resumed_turn_taint_from_tree(&tree, None),
        ResumedTurnTaintTier::UntrustedNetwork,
        "an external HTTPS web_fetch must escalate to UntrustedNetwork"
    );
    Ok(())
}

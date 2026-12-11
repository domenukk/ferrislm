// verification-level: V3
//! Canonical `.flm.jsonl` trajectory round-trip and crash tolerance (`Track L165.D.4`, `L165.D.6`).
//!
//! Covers multi-branch trees, tool call IDs, sync + async tool results, reasoning traces, the
//! todo/plan/bookmark sidecar, and recovery from cut-off or partially corrupted files.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_agent::{
    BookmarkEntry, BookmarkKind, ContentPart, Role,
    tools::todo_tool::{TodoItem, TodoPriority, TodoStatus},
    types::ToolCallId,
};
use flm_chat::{
    ConversationTree, CursorRecovery, MessageId, SkippedLine, SkippedLineKind, TrajectorySidecar,
    export_to_jsonl, export_to_markdown, import_from_jsonl,
    types::{ConversationId, PresetId},
};

const CONV_ID: &str = "test_l165_trajectory_roundtrip";
const CALL_SYNC: &str = "call_sync_42";
const CALL_ASYNC: &str = "call_async_43";
const TOOL_NAME: &str = "file_read";
const TOOL_ARGS: &str = r#"{"path":"src/lib.rs"}"#;
const REASONING: &str = "Need to inspect lib.rs first.";
const PLAN_MD: &str = "# Plan\n1. Read lib.rs\n";
const CORRUPT_LINE: &str = "{\"type\":\"node\",\"node\":{\"id\":";

/// Linear chain: user -> assistant(tool calls) -> tool(sync) -> tool(async), plus a sibling branch
/// under the user message. Returns the tree and the ids in creation order.
fn build_tree() -> (ConversationTree, Vec<MessageId>) {
    let mut tree = ConversationTree::new(ConversationId::new(CONV_ID), PresetId::assistant());
    let user = tree
        .append_user_message("Read lib.rs".to_owned(), Vec::new())
        .expect("user");
    let asst = tree
        .append_assistant_message(String::new())
        .expect("assistant");
    tree.nodes
        .get_mut(&asst)
        .expect("assistant node")
        .message
        .content = vec![
        ContentPart::Reasoning(REASONING.to_owned()),
        ContentPart::ToolCall {
            id: ToolCallId::new(CALL_SYNC),
            name: TOOL_NAME.to_owned(),
            arguments: TOOL_ARGS.to_owned(),
        },
        ContentPart::ToolCall {
            id: ToolCallId::new(CALL_ASYNC),
            name: TOOL_NAME.to_owned(),
            arguments: TOOL_ARGS.to_owned(),
        },
    ];
    let mut ids = vec![user.clone(), asst];
    for (call, out) in [(CALL_SYNC, "sync ok"), (CALL_ASYNC, "async ok")] {
        let tool = tree
            .append_tool_result_message(out.to_owned())
            .expect("tool result");
        tree.nodes
            .get_mut(&tool)
            .expect("tool node")
            .message
            .content = vec![ContentPart::ToolResult {
            id: ToolCallId::new(call),
            output: out.to_owned(),
            is_error: false,
        }];
        ids.push(tool);
    }
    // Second branch: regenerate from the user message; cursor ends here.
    tree.set_cursor(user).expect("cursor to user");
    ids.push(
        tree.append_assistant_message("Alternative answer".to_owned())
            .expect("branch assistant"),
    );
    (tree, ids)
}

fn sidecar() -> TrajectorySidecar {
    TrajectorySidecar {
        todos: vec![TodoItem {
            id: "1".to_owned(),
            content: "Read lib.rs".to_owned(),
            status: TodoStatus::InProgress,
            priority: TodoPriority::High,
        }],
        plan_markdown: Some(PLAN_MD.to_owned()),
        bookmarks: vec![BookmarkEntry {
            id: "bm_1".to_owned(),
            kind: BookmarkKind::ToolOutput {
                tool_call_id: CALL_SYNC.to_owned(),
                tool_name: TOOL_NAME.to_owned(),
            },
            title: "lib.rs contents".to_owned(),
            content: "sync ok".to_owned(),
            created_at_turn: 1,
        }],
    }
}

fn export_lines(tree: &ConversationTree) -> Vec<String> {
    let bytes = export_to_jsonl(tree, &TrajectorySidecar::default()).expect("export");
    String::from_utf8(bytes)
        .expect("utf8")
        .lines()
        .map(str::to_owned)
        .collect()
}

/// Line index (0-based, header = 0) of the node with `id`.
fn line_of(lines: &[String], id: &MessageId) -> usize {
    let needle = format!("\"id\":\"{}\"", id.as_str());
    lines
        .iter()
        .position(|l| l.contains(&needle))
        .expect("node line present")
}

#[test]
fn roundtrip_is_lossless_with_branches_tool_ids_and_sidecar() {
    let (tree, _) = build_tree();
    let side = sidecar();
    let bytes = export_to_jsonl(&tree, &side).expect("export jsonl");
    let text = std::str::from_utf8(&bytes).expect("utf8");

    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines.len(),
        1 + tree.nodes.len(),
        "header + one line per node"
    );
    for line in &lines {
        let _v: serde_json::Value = serde_json::from_str(line).expect("every line is JSON");
    }

    let imported = import_from_jsonl(&bytes).expect("import");
    assert!(imported.report.is_lossless(), "{:?}", imported.report);
    assert_eq!(
        serde_json::to_value(&tree).expect("a"),
        serde_json::to_value(&imported.tree).expect("b"),
    );
    assert_eq!(imported.sidecar, side);

    let md = export_to_markdown(&imported.tree).expect("export markdown");
    let md_text = std::str::from_utf8(&md).expect("markdown utf8");
    assert!(md_text.contains("Read lib.rs") && md_text.contains("Alternative answer"));

    let results: Vec<&str> = imported
        .tree
        .nodes
        .values()
        .filter(|n| n.message.role == Role::Tool)
        .flat_map(|n| n.message.content.iter())
        .filter_map(|p| match p {
            ContentPart::ToolResult { id, .. } => Some(id.as_str()),
            _ => None,
        })
        .collect();
    assert!(results.contains(&CALL_SYNC) && results.contains(&CALL_ASYNC));
}

#[test]
fn parents_are_written_before_children() {
    let (tree, _) = build_tree();
    let lines = export_lines(&tree);
    for node in tree.nodes.values() {
        if let Some(parent) = &node.parent {
            assert!(line_of(&lines, parent) < line_of(&lines, &node.id));
        }
    }
}

#[test]
fn truncated_tail_loads_every_complete_line() {
    let (tree, _) = build_tree();
    let bytes = export_to_jsonl(&tree, &TrajectorySidecar::default()).expect("export");
    // Cut the file in the middle of its final record (simulates a crash / partial download).
    let cut = bytes.len() - 7;
    let imported = import_from_jsonl(&bytes[..cut]).expect("truncated import");

    let total_lines = String::from_utf8_lossy(&bytes).lines().count();
    assert_eq!(
        imported.report.skipped_lines,
        vec![SkippedLine {
            line: total_lines,
            kind: SkippedLineKind::TruncatedTail,
        }]
    );
    assert_eq!(imported.tree.nodes.len(), tree.nodes.len() - 1);
    imported
        .tree
        .validate_invariants()
        .expect("repaired tree is valid");
}

#[test]
fn corrupt_middle_line_prunes_only_its_subtree() {
    let (tree, ids) = build_tree();
    let [user, asst, first_tool, second_tool, branch] = ids.as_slice() else {
        panic!("expected 5 nodes");
    };
    let mut lines = export_lines(&tree);
    let asst_line = line_of(&lines, asst);
    lines[asst_line] = CORRUPT_LINE.to_owned();
    let bytes = format!("{}\n", lines.join("\n"));

    let imported = import_from_jsonl(bytes.as_bytes()).expect("import");
    assert_eq!(
        imported.report.skipped_lines,
        vec![SkippedLine {
            line: asst_line + 1,
            kind: SkippedLineKind::Malformed,
        }]
    );
    // Both tool results hung below the lost assistant node.
    assert_eq!(imported.report.pruned_orphan_nodes, 2);
    assert!(imported.tree.nodes.contains_key(user));
    assert!(imported.tree.nodes.contains_key(branch));
    assert!(!imported.tree.nodes.contains_key(first_tool));
    assert!(!imported.tree.nodes.contains_key(second_tool));
    let user_node = &imported.tree.nodes[user];
    assert_eq!(
        user_node.children,
        vec![branch.clone()],
        "dangling child removed"
    );
    // The cursor (sibling branch) survived untouched.
    assert_eq!(imported.report.cursor, CursorRecovery::Intact);
    assert_eq!(imported.tree.cursor.as_ref(), Some(branch));
}

#[test]
fn lost_cursor_is_repaired_to_latest_surviving_node() {
    let (tree, ids) = build_tree();
    let branch = ids.last().expect("branch id");
    let mut lines = export_lines(&tree);
    let branch_line = line_of(&lines, branch);
    lines.remove(branch_line);
    let bytes = format!("{}\n", lines.join("\n"));

    let imported = import_from_jsonl(bytes.as_bytes()).expect("import");
    assert_eq!(imported.report.cursor, CursorRecovery::Repaired);
    let cursor = imported.tree.cursor.clone().expect("cursor set");
    assert!(imported.tree.nodes.contains_key(&cursor));
    imported.tree.validate_invariants().expect("valid");
}

#[test]
fn fatal_cases_header_root_and_versions() {
    let (tree, ids) = build_tree();
    // Empty / garbage header.
    assert!(import_from_jsonl(b"").is_err());
    assert!(import_from_jsonl(b"not json at all\n").is_err());
    // Future schema version.
    let future = br#"{"type":"header","format":"flm.trajectory.jsonl","version":999,"tree":{}}"#;
    assert!(import_from_jsonl(future).is_err());
    // Root node lost: nothing can be anchored.
    let mut lines = export_lines(&tree);
    let root_line = line_of(&lines, &ids[0]);
    lines[root_line] = CORRUPT_LINE.to_owned();
    assert!(import_from_jsonl(format!("{}\n", lines.join("\n")).as_bytes()).is_err());
}

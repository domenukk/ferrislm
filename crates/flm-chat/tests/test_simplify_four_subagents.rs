// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L78.E.2`: `/simplify [target]` 4-Subagent Prefix-Shared Parallel Review.
#![cfg(test)]

use std::collections::HashMap;

use flm_agent::{AgentInbox, SubagentSupervisor, subagent_fork::HybridKvRecurrentSnapshot};
use flm_chat::{
    SIMPLIFY_READONLY_CAPABILITIES, SIMPLIFY_SUBAGENT_COUNT, SimplifyAuditorRole, SimplifyHunk,
    execute_four_subagent_simplify,
};

#[test]
fn test_simplify_four_subagents_fork_parent_prefix_zero_reprefill_and_merge_hunks() {
    let supervisor = SubagentSupervisor::new();
    let inbox = AgentInbox::default();

    // Build a warm parent KV prefix + KDA recurrent snapshot (64 Zone 0 tokens, 128 total tokens).
    let zone0_tokens: Vec<u32> = (1..=64).collect();
    let full_tokens: Vec<u32> = (1..=128).collect();
    let parent_snapshot = HybridKvRecurrentSnapshot::from_parent_trajectory(
        "kv_snap_simplify_01",
        "run_parent_simplify",
        &zone0_tokens,
        &full_tokens,
        4,
        16,
        32,
    );

    let initial_file = "\
pub fn process_items(items: &[String]) -> usize {
    let mut total = 0;
    if !items.is_empty() {
        for item in items {
            let cloned = item.clone();
            if cloned.len() > 42 {
                total += 1;
            }
        }
    }
    total
}
";

    let mut workspace_files = HashMap::new();
    workspace_files.insert("src/lib.rs".to_owned(), initial_file.to_owned());

    let mut per_role_hunks: HashMap<SimplifyAuditorRole, Vec<SimplifyHunk>> = HashMap::new();

    // 1. ReuseAuditor proposes replacing lines 3..=4
    per_role_hunks.insert(
        SimplifyAuditorRole::ReuseAuditor,
        vec![SimplifyHunk {
            auditor: SimplifyAuditorRole::ReuseAuditor,
            file: "src/lib.rs".to_owned(),
            start_line: 3,
            end_line: 4,
            original: "    if !items.is_empty() {\n        for item in items {".to_owned(),
            replacement: "    for item in items.iter() {".to_owned(),
            rationale: "Iterating over an empty slice is already a zero-op.".to_owned(),
        }],
    );

    // 2. ControlFlowSimplifier proposes an overlapping hunk on line 3 (must be deduplicated!)
    per_role_hunks.insert(
        SimplifyAuditorRole::ControlFlowSimplifier,
        vec![SimplifyHunk {
            auditor: SimplifyAuditorRole::ControlFlowSimplifier,
            file: "src/lib.rs".to_owned(),
            start_line: 3,
            end_line: 3,
            original: "    if !items.is_empty() {".to_owned(),
            replacement: "    if items.len() > 0 {".to_owned(),
            rationale: "Overlapping control-flow candidate.".to_owned(),
        }],
    );

    // 3. HotPathEfficiencyAuditor proposes removing the redundant `.clone` on line 5
    per_role_hunks.insert(
        SimplifyAuditorRole::HotPathEfficiencyAuditor,
        vec![SimplifyHunk {
            auditor: SimplifyAuditorRole::HotPathEfficiencyAuditor,
            file: "src/lib.rs".to_owned(),
            start_line: 5,
            end_line: 5,
            original: "            let cloned = item.clone();".to_owned(),
            replacement: "            let cloned = item.as_str();".to_owned(),
            rationale: "Avoid per-iteration String allocation on hot path.".to_owned(),
        }],
    );

    // 4. TypeHygieneAuditor proposes replacing magic number 42 on line 6 and closing brace on line 10
    per_role_hunks.insert(
        SimplifyAuditorRole::TypeHygieneAuditor,
        vec![
            SimplifyHunk {
                auditor: SimplifyAuditorRole::TypeHygieneAuditor,
                file: "src/lib.rs".to_owned(),
                start_line: 6,
                end_line: 6,
                original: "            if cloned.len() > 42 {".to_owned(),
                replacement: "            const MAX_ITEM_LEN: usize = 42;\n            if cloned.len() > MAX_ITEM_LEN {".to_owned(),
                rationale: "Replace magic number 42 with named constant MAX_ITEM_LEN.".to_owned(),
            },
            SimplifyHunk {
                auditor: SimplifyAuditorRole::TypeHygieneAuditor,
                file: "src/lib.rs".to_owned(),
                start_line: 10,
                end_line: 10,
                original: "    }".to_owned(),
                replacement: String::new(),
                rationale: "Remove extra closing brace from flattened outer `if`.".to_owned(),
            },
        ],
    );

    let report = execute_four_subagent_simplify(
        &supervisor,
        &inbox,
        &parent_snapshot,
        "src/lib.rs",
        initial_file,
        &per_role_hunks,
        &mut workspace_files,
    )
    .expect("execute_four_subagent_simplify must succeed");

    assert_eq!(report.subagent_receipts.len(), SIMPLIFY_SUBAGENT_COUNT);
    for (idx, receipt) in report.subagent_receipts.iter().enumerate() {
        assert_eq!(receipt.role, SimplifyAuditorRole::ALL[idx]);
        // Every subagent must fork the full 128-token parent KV prefix with 0 re-prefilled tokens!
        assert_eq!(receipt.shared_prefix_tokens, 128);
        assert_eq!(receipt.parent_prefix_tokens_reprefilled, 0);
        assert_eq!(
            receipt.requested_capabilities,
            SIMPLIFY_READONLY_CAPABILITIES.to_vec()
        );
        assert_ne!(receipt.result_contract.summary, "");
    }

    // ControlFlowSimplifier's overlapping hunk on line 3 must be rejected during deduplication
    assert_eq!(report.skipped_overlapping_hunks.len(), 1);
    assert_eq!(
        report.skipped_overlapping_hunks[0].auditor,
        SimplifyAuditorRole::ControlFlowSimplifier
    );
    assert_eq!(report.merged_hunks.len(), 4);
    assert_eq!(report.modified_files, vec!["src/lib.rs".to_owned()]);

    let updated = workspace_files
        .get("src/lib.rs")
        .expect("updated src/lib.rs");
    assert!(updated.contains("for item in items.iter() {"));
    assert!(updated.contains("let cloned = item.as_str();"));
    assert!(updated.contains("const MAX_ITEM_LEN: usize = 42;"));
    assert!(!updated.contains("item.clone()"));
}

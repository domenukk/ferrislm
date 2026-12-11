// verification-level: V1
//! Integration tests for L130.B.1: 9-Tier Fuzzy Replacement Cascade (`edit_file.rs`),
//! atomic sequential `MultiEditTool` (`multiedit.rs`), `CodeSearchTool` (`codesearch.rs`),
//! and `DoomLoopDetector` (`DOOM_LOOP_THRESHOLD = 3`, `hardening.rs`).
#![cfg(test)]

use std::{error::Error, fs};

use flm_agent::{
    Tool,
    agent_loop::{LoopDetector, LoopVerdict, MAX_IDENTICAL_TOOL_CALLS},
    hardening::{
        BLOCK_ANCHOR_MIN_SIMILARITY, CodeSearchSymbolKind, CodeSearchTool, EditFileTool,
        FuzzyReplaceTier, MultiEditTool, apply_9_tier_fuzzy_cascade,
        normalized_levenshtein_similarity,
    },
    parser::ParsedToolCall,
    tools::fs::FsSandbox,
    types::ToolCallId,
};

#[test]
fn all_nine_fuzzy_replacement_cascade_tiers_match_accurately() -> Result<(), Box<dyn Error>> {
    assert!((BLOCK_ANCHOR_MIN_SIMILARITY - 0.85).abs() < f64::EPSILON);

    // Tier 1: Exact
    let t1 = apply_9_tier_fuzzy_cascade(
        "fn alpha() {\n    return 1;\n}\n",
        "return 1;",
        "return 2;",
        false,
        None,
    )?;
    assert_eq!(t1.matched_tier, FuzzyReplaceTier::Exact);
    assert!(t1.new_content.contains("return 2;"));

    // Tier 2: LineTrimmed (leading indentation differs on single line)
    let t2 = apply_9_tier_fuzzy_cascade(
        "fn beta() {\n        let value = 42;\n}\n",
        "  let value = 42;",
        "  let value = 99;",
        false,
        None,
    )?;
    assert_eq!(t2.matched_tier, FuzzyReplaceTier::LineTrimmed);
    assert!(t2.new_content.contains("let value = 99;"));

    // Tier 3: BlockAnchor (first & last lines match, middle line has minor typo with Levenshtein >= 0.85)
    let block_src = "fn compute_total(items: &[i32]) -> i32 {\n    let mut accumulator_value = 0;\n    for item in items { accumulator_value += *item; }\n    accumulator_value\n}\n";
    let block_old = "fn compute_total(items: &[i32]) -> i32 {\n    let mut accumulator_val = 0;\n    for item in items { accumulator_value += *item; }\n    accumulator_value\n}";
    let sim = normalized_levenshtein_similarity(block_src.trim(), block_old.trim());
    assert!(sim >= 0.85, "expected similarity >= 0.85, got {sim}");
    let t3 = apply_9_tier_fuzzy_cascade(
        block_src,
        block_old,
        "fn compute_total(items: &[i32]) -> i32 {\n    items.iter().sum()\n}",
        false,
        None,
    )?;
    assert_eq!(t3.matched_tier, FuzzyReplaceTier::BlockAnchor);
    assert!(t3.new_content.contains("items.iter().sum()"));

    // Tier 4: WhitespaceNormalized (internal multiple spaces/tabs collapsed)
    let t4 = apply_9_tier_fuzzy_cascade(
        "let   alpha_beta   =   100;\n",
        "let alpha_beta = 100;",
        "let alpha_beta = 200;",
        false,
        None,
    )?;
    assert_eq!(t4.matched_tier, FuzzyReplaceTier::WhitespaceNormalized);
    assert!(t4.new_content.contains("let alpha_beta = 200;"));

    // Tier 5: IndentationFlexible (multi-line relative indentation delta preserved)
    let indent_src =
        "mod inner {\n        if condition {\n            let   x   =   1;\n        }\n}\n";
    let indent_old = "if condition {\n    let x = 1;\n}";
    let indent_new = "if condition {\n    let x = 2;\n}";
    let t5 = apply_9_tier_fuzzy_cascade(indent_src, indent_old, indent_new, false, None)?;
    assert_eq!(t5.matched_tier, FuzzyReplaceTier::IndentationFlexible);
    assert!(
        t5.new_content
            .contains("        if condition {\n            let x = 2;\n        }")
    );

    // Tier 6: EscapeNormalized (model double-escaped \n and \t)
    let esc_src = "fn greet() {\n\tprintln!(\"hi\");\n}\n";
    let esc_old = "fn greet() {\\n\\tprintln!(\\\"hi\\\");\\n}";
    let esc_new = "fn greet() {\\n\\tprintln!(\\\"hello\\\");\\n}";
    let t6 = apply_9_tier_fuzzy_cascade(esc_src, esc_old, esc_new, false, None)?;
    assert_eq!(t6.matched_tier, FuzzyReplaceTier::EscapeNormalized);
    assert!(t6.new_content.contains("println!(\"hello\");"));

    // Tier 7: TrimmedBoundary (leading/trailing blank lines around old_str)
    let bound_src = "fn run() {\n    step_one();\n    step_two();\n}\n";
    let bound_old = "\n\n    step_one();\n    step_two();\n\n";
    let bound_new = "\n    step_one();\n    step_three();\n";
    let t7 = apply_9_tier_fuzzy_cascade(bound_src, bound_old, bound_new, false, None)?;
    assert_eq!(t7.matched_tier, FuzzyReplaceTier::TrimmedBoundary);
    assert!(t7.new_content.contains("step_three();"));

    // Tier 8: ContextAware (disambiguates duplicate candidates using line_hint)
    let ctx_src = "fn first() {\n    let target = 10;\n}\nfn second() {\n    let target = 10;\n}\n";
    let t8 = apply_9_tier_fuzzy_cascade(
        ctx_src,
        "let target = 10;",
        "let target = 20;",
        false,
        Some((5, 5)),
    )?;
    assert_eq!(t8.matched_tier, FuzzyReplaceTier::ContextAware);
    assert!(
        t8.new_content.contains(
            "fn first() {\n    let target = 10;\n}\nfn second() {\n    let target = 20;\n}"
        )
    );

    // Tier 9: MultiOccurrence (replace_all: true)
    let multi_src = "let tag = \"v1\";\nlet other = \"v1\";\n";
    let t9 = apply_9_tier_fuzzy_cascade(multi_src, "\"v1\"", "\"v2\"", true, None)?;
    assert_eq!(t9.matched_tier, FuzzyReplaceTier::MultiOccurrence);
    assert_eq!(t9.replacements_made, 2);
    assert_eq!(t9.new_content, "let tag = \"v2\";\nlet other = \"v2\";\n");
    Ok(())
}

#[tokio::test]
async fn multiedit_applies_sequentially_and_rolls_back_atomically_on_conflict()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(dir.path())?;
    let file_path = dir.path().join("src/service.rs");
    fs::create_dir_all(file_path.parent().ok_or("missing parent")?)?;
    let original = "pub fn a() -> i32 {\n    1\n}\npub fn b() -> i32 {\n    2\n}\n";
    fs::write(&file_path, original)?;

    let multiedit = MultiEditTool::new(sandbox.clone());

    // 1. Overlapping conflict or failing second hunk must leave on-disk file untouched
    let failed = multiedit
        .execute(&serde_json::json!({
            "path": "src/service.rs",
            "edits": [
                { "old_string": "pub fn a() -> i32 {\n    1\n}", "new_string": "pub fn a() -> i32 {\n    10\n}" },
                { "old_string": "non_existent_block()", "new_string": "replacement()" }
            ]
        }))
        .await;
    assert!(
        failed.is_err(),
        "multiedit must fail when a hunk cannot be matched"
    );
    assert_eq!(
        fs::read_to_string(&file_path)?,
        original,
        "atomic rollback must preserve exact original file on disk"
    );

    // 2. Valid sequential multiedit succeeds and runs PostEditPipeline once
    let res = multiedit
        .execute(&serde_json::json!({
            "path": "src/service.rs",
            "edits": [
                { "old_string": "pub fn a() -> i32 {\n    1\n}", "new_string": "pub fn a() -> i32 {\n    10\n}" },
                { "old_string": "pub fn b() -> i32 {\n    2\n}", "new_string": "pub fn b() -> i32 {\n    20\n}" }
            ]
        }))
        .await?;
    assert_eq!(res["status"], "edited");
    assert_eq!(res["hunks_applied"], 2);
    let updated = fs::read_to_string(&file_path)?;
    assert!(updated.contains("10") && updated.contains("20"));

    // Also verify EditFileTool works with fuzzy matching directly
    let edit_tool = EditFileTool::new(sandbox);
    let fuzzy_res = edit_tool
        .execute(&serde_json::json!({
            "path": "src/service.rs",
            "old_string": "  10",
            "new_string": "    100"
        }))
        .await?;
    assert_eq!(fuzzy_res["status"], "edited");
    Ok(())
}

#[tokio::test]
async fn codesearch_and_doom_loop_detector_enforce_l130_b_contracts() -> Result<(), Box<dyn Error>>
{
    let dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(dir.path())?;
    fs::create_dir_all(dir.path().join("src"))?;
    fs::write(
        dir.path().join("src/engine.rs"),
        "pub struct QuantumRouter {\n    pub channels: usize,\n}\n\npub fn dispatch_quantum_packet() -> bool {\n    true\n}\n",
    )?;

    let cs_tool = CodeSearchTool::new(sandbox);
    let cs_res = cs_tool
        .execute(&serde_json::json!({
            "query": "QuantumRouter",
            "symbol_kind": "struct_or_class"
        }))
        .await?;
    let hits = cs_res["hits"].as_array().ok_or("missing hits array")?;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["symbol_name"], "QuantumRouter");
    assert_eq!(
        serde_json::from_value::<CodeSearchSymbolKind>(hits[0]["symbol_kind"].clone())?,
        CodeSearchSymbolKind::StructOrClass
    );

    // Verify canonical SSOT LoopDetector (`agent_loop::LoopDetector`)
    assert_eq!(MAX_IDENTICAL_TOOL_CALLS, 3);
    let mut detector = LoopDetector::new();
    let args_a = serde_json::json!({"path": "src/engine.rs", "old_str": "foo", "new_str": "bar"});
    let args_b = serde_json::json!({"new_str": "bar", "old_str": "foo", "path": "src/engine.rs"});
    let call_a = ParsedToolCall {
        id: ToolCallId::new("c1"),
        index: 0,
        name: "edit_file".to_owned(),
        arguments_raw: args_a.to_string(),
        arguments: args_a,
        was_repaired: false,
    };
    let call_b = ParsedToolCall {
        id: ToolCallId::new("c2"),
        index: 0,
        name: "edit_file".to_owned(),
        arguments_raw: args_b.to_string(),
        arguments: args_b,
        was_repaired: false,
    };

    assert_eq!(
        detector.check(&call_a.name, &call_a.arguments),
        LoopVerdict::Fresh
    );
    assert!(matches!(
        detector.check(&call_b.name, &call_b.arguments),
        LoopVerdict::Nudge { .. }
    ));
    assert!(matches!(
        detector.check(&call_a.name, &call_a.arguments),
        LoopVerdict::Abort(_)
    ));
    Ok(())
}

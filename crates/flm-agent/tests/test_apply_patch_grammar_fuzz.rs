// verification-level: V1
#![forbid(unsafe_code)]
//! Integration tests for `L98.A.3`, `L98.A.4`, and `L98.D.4` (§10):
//! - Advisory numeric hunk headers & whole-file proximity matching
//! - Bare `@@` and semantic anchor `@@ fn ... @@` headers
//! - Ambiguity detection listing candidate 1-indexed lines
//! - Atomic file lifecycle verbs: `*** Add File:`, `*** Delete File:`, `*** Move File: <from> -> <to>`
//! - Atomic rollback across all lifecycle verbs on failure
//! - Differential roundtrip with corrupted headers
//! - Grammar fuzz smoke testing (zero panics, zero sandbox escapes)
#![cfg(test)]

use std::{error::Error, fs};

use flm_agent::{
    tool::Tool,
    tools::{ApplyPatchTool, EditReceipt, FsSandbox},
};
use serde_json::json;

const FILE_TARGET_RS: &str = "target.rs";
const FILE_ADD_TXT: &str = "added.txt";
const FILE_DEL_TXT: &str = "delete_target.txt";
const FILE_MOVE_OLD_TXT: &str = "old_name.txt";
const FILE_MOVE_NEW_TXT: &str = "new_name.txt";

const CONTENT_ADD_FILE: &str = "Newly added file content\nLine two\n";
const CONTENT_DEL_FILE: &str = "File doomed for deletion\n";
const CONTENT_MOVE_OLD: &str = "Original file to be renamed and updated\n";

#[test]
fn test_apply_patch_advisory_headers_corrupted_numbers_and_bare_header()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_TARGET_RS);

    let initial = concat!(
        "fn alpha() -> i32 {\n",
        "    10\n",
        "}\n",
        "\n",
        "fn beta() -> i32 {\n",
        "    20\n",
        "}\n",
        "\n",
        "fn gamma() -> i32 {\n",
        "    30\n",
        "}\n",
    );
    fs::write(&path, initial)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    // 1. Wildly corrupted numeric header (line 9999 instead of line 5)
    let patch_corrupted_header = concat!(
        "--- a/target.rs\n",
        "+++ b/target.rs\n",
        "@@ -9999,5 +9999,5 @@\n",
        " fn beta() -> i32 {\n",
        "-    20\n",
        "+    200\n",
        " }\n",
    );

    let res = patch_tool.execute_sync(&json!({
        "patch": patch_corrupted_header
    }))?;
    let receipt: EditReceipt = serde_json::from_value(res)?;
    assert_eq!(receipt.status, "applied");
    assert_eq!(receipt.hunks_applied, 1);

    let on_disk = fs::read_to_string(&path)?;
    assert!(
        on_disk.contains("200\n"),
        "corrupted numeric header must apply using context search"
    );

    // 2. Bare @@ header with zero line numbers
    let patch_bare_header = concat!(
        "--- a/target.rs\n",
        "+++ b/target.rs\n",
        "@@\n",
        " fn gamma() -> i32 {\n",
        "-    30\n",
        "+    300\n",
        " }\n",
    );

    let res2 = patch_tool.execute_sync(&json!({
        "patch": patch_bare_header
    }))?;
    let receipt2: EditReceipt = serde_json::from_value(res2)?;
    assert_eq!(receipt2.status, "applied");

    let on_disk2 = fs::read_to_string(&path)?;
    assert!(
        on_disk2.contains("300\n"),
        "bare @@ header must apply successfully"
    );

    // 3. Semantic anchor header @@ fn alpha @@
    let patch_semantic_header = concat!(
        "--- a/target.rs\n",
        "+++ b/target.rs\n",
        "@@ fn alpha() @@\n",
        " fn alpha() -> i32 {\n",
        "-    10\n",
        "+    100\n",
        " }\n",
    );

    let res3 = patch_tool.execute_sync(&json!({
        "patch": patch_semantic_header
    }))?;
    let receipt3: EditReceipt = serde_json::from_value(res3)?;
    assert_eq!(receipt3.status, "applied");

    let on_disk3 = fs::read_to_string(&path)?;
    assert!(
        on_disk3.contains("100\n"),
        "semantic header must apply successfully"
    );
    Ok(())
}

#[test]
fn test_apply_patch_large_drift_applied_and_reported() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_TARGET_RS);

    // Create a 60-line file where target hunk is shifted down by ~45 lines
    let mut lines = Vec::new();
    for i in 0..45 {
        lines.push(format!("// Spacer comment line {i}"));
    }
    lines.push("fn drifted_target() -> &'static str {".to_owned());
    lines.push("    \"original value\"".to_owned());
    lines.push("}".to_owned());
    fs::write(&path, lines.join("\n") + "\n")?;

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    // Patch says hunk is at line 1, but it is at line 46 (drift of ~45)
    let patch_drift = concat!(
        "--- a/target.rs\n",
        "+++ b/target.rs\n",
        "@@ -1,3 +1,3 @@\n",
        " fn drifted_target() -> &'static str {\n",
        "-    \"original value\"\n",
        "+    \"updated value\"\n",
        " }\n",
    );

    let res = patch_tool.execute_sync(&json!({
        "patch": patch_drift
    }))?;
    let receipt: EditReceipt = serde_json::from_value(res)?;
    assert_eq!(receipt.status, "applied");
    assert!(
        receipt.max_line_drift >= 40,
        "max_line_drift must report drift beyond MAX_FUZZY_LINE_DRIFT: {}",
        receipt.max_line_drift
    );

    let on_disk = fs::read_to_string(&path)?;
    assert!(on_disk.contains("\"updated value\""));
    Ok(())
}

#[test]
fn test_apply_patch_ambiguous_context_fails_with_candidate_lines() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("ambiguous.rs");

    // File has identical duplicated blocks with nothing to disambiguate bare header
    let content = concat!(
        "// Block A\n",
        "fn item() {\n",
        "    duplicate_action();\n",
        "}\n",
        "\n",
        "// Middle spacer\n",
        "\n",
        "// Block B\n",
        "fn item() {\n",
        "    duplicate_action();\n",
        "}\n",
    );
    fs::write(&path, content)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    // Bare @@ header targeting the duplicate block with no line number hint
    let patch_ambiguous = concat!(
        "--- a/ambiguous.rs\n",
        "+++ b/ambiguous.rs\n",
        "@@\n",
        " fn item() {\n",
        "-    duplicate_action();\n",
        "+    new_action();\n",
        " }\n",
    );

    let err = patch_tool
        .execute_sync(&json!({
            "patch": patch_ambiguous
        }))
        .expect_err("ambiguous hunk match without proximity hint must fail");

    let err_str = err.to_string();
    assert!(
        err_str.contains("ambiguous") && err_str.contains("candidate"),
        "error must cite ambiguity and candidate lines: {err_str}"
    );
    Ok(())
}

#[test]
fn test_apply_patch_lifecycle_verbs_atomic_success_and_rollback() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;

    let del_file = dir.path().join(FILE_DEL_TXT);
    let move_old_file = dir.path().join(FILE_MOVE_OLD_TXT);
    let move_new_file = dir.path().join(FILE_MOVE_NEW_TXT);
    let add_file = dir.path().join(FILE_ADD_TXT);

    fs::write(&del_file, CONTENT_DEL_FILE)?;
    fs::write(&move_old_file, CONTENT_MOVE_OLD)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    // Patch performing: Add, Delete, and Move in one transaction
    let multi_verb_patch = concat!(
        "*** Add File: added.txt\n",
        "+Newly added file content\n",
        "+Line two\n",
        "*** Delete File: delete_target.txt\n",
        "*** Move File: old_name.txt -> new_name.txt\n",
    );

    let res = patch_tool.execute_sync(&json!({
        "patch": multi_verb_patch
    }))?;
    let receipt: EditReceipt = serde_json::from_value(res)?;
    assert_eq!(receipt.status, "applied");

    assert!(add_file.exists(), "added.txt must exist");
    assert_eq!(fs::read_to_string(&add_file)?, CONTENT_ADD_FILE);
    assert!(!del_file.exists(), "delete_target.txt must be deleted");
    assert!(!move_old_file.exists(), "old_name.txt must not exist");
    assert!(move_new_file.exists(), "new_name.txt must exist");
    assert_eq!(fs::read_to_string(&move_new_file)?, CONTENT_MOVE_OLD);

    // Rollback test: A patch that adds a file and then fails on a non-existent delete
    // must roll back cleanly, leaving nothing behind.
    let doomed_add_file = dir.path().join("doomed.txt");
    let rollback_patch = concat!(
        "*** Add File: doomed.txt\n",
        "+Doomed text\n",
        "*** Delete File: does_not_exist_at_all.txt\n",
    );

    let err = patch_tool
        .execute_sync(&json!({
            "patch": rollback_patch
        }))
        .expect_err("failing verb must cause transaction failure");

    assert!(err.to_string().contains("does_not_exist_at_all.txt"));
    assert!(
        !doomed_add_file.exists(),
        "doomed.txt must be rolled back and NOT exist on disk"
    );
    Ok(())
}

#[test]
fn test_apply_patch_differential_roundtrip_with_and_without_headers() -> Result<(), Box<dyn Error>>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("code.rs");

    let initial = "line 1\nline 2\nline 3\nline 4\nline 5\n";
    let target = "line 1\nline 2 modified\nline 3\nline 4 updated\nline 5\n";

    fs::write(&path, initial)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    // Corrupted headers patch
    let corrupted_patch = concat!(
        "--- a/code.rs\n",
        "+++ b/code.rs\n",
        "@@ -1000,3 +1000,3 @@\n",
        " line 1\n",
        "-line 2\n",
        "+line 2 modified\n",
        " line 3\n",
        "@@ -2000,3 +2000,3 @@\n",
        " line 3\n",
        "-line 4\n",
        "+line 4 updated\n",
        " line 5\n",
    );

    let res = patch_tool.execute_sync(&json!({
        "patch": corrupted_patch
    }))?;
    let receipt: EditReceipt = serde_json::from_value(res)?;
    assert_eq!(receipt.status, "applied");

    let disk_content = fs::read_to_string(&path)?;
    assert_eq!(
        disk_content, target,
        "corrupted header patch must yield byte-identical target"
    );
    Ok(())
}

#[test]
fn test_apply_patch_grammar_fuzz_smoke() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let base_file = dir.path().join("base.txt");
    fs::write(&base_file, "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\n")?;

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    let seed_payloads = [
        "",
        "not a valid patch at all",
        "--- a/base.txt\n",
        "--- a/base.txt\n+++ b/base.txt\n",
        "--- a/base.txt\n+++ b/base.txt\n@@ @@\n",
        "--- a/base.txt\n+++ b/base.txt\n@@ -1,1 +1,1 @@\n",
        "--- a/base.txt\n+++ b/base.txt\n@@ -1,1 +1,1 @@\n-Nonexistent\n+Replaced\n",
        "--- a/../../../outside.txt\n+++ b/../../../outside.txt\n@@ -1,1 +1,1 @@\n",
        "*** Add File: ../../../escape.txt\n+Escape content\n",
        "*** Delete File: ../../../root.txt\n",
        "*** Move File: a -> ../../../b\n",
        "*** Move File: ../../../a -> b\n",
        "@@ -0,0 +0,0 @@\n",
        "@@ -9999999999999999999999999999,0 +0,0 @@\n",
        "@@ -1,5 +1,5 @@\n \n-\n+\n",
        "*** Add File: valid.txt\n+Line 1\n\\ No newline at end of file\n",
    ];

    for payload in &seed_payloads {
        // Must never panic or escape sandbox
        let result = patch_tool.execute_sync(&json!({
            "patch": payload,
            "path": "base.txt"
        }));
        // Result is either Ok or Err(ToolError), never a panic
        drop(result);
    }

    // Verify sandbox integrity: no files outside tempdir
    let parent = dir.path().parent().expect("parent dir");
    assert!(!parent.join("escape.txt").exists());
    assert!(!parent.join("outside.txt").exists());
    Ok(())
}

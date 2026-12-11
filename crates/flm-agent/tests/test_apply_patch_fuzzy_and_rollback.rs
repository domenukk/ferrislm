// verification-level: V1
//! Integration tests for `L91.A.3` — Unified Diff / Patch Tool (`apply_patch`)
//! with fuzzy hunk application (±3 lines drift) and atomic multi-file rollback.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, fs};

use flm_agent::{
    tool::Tool,
    tools::{ApplyPatchResult, ApplyPatchTool, FsSandbox, ToolVisualizationPayload},
};
use serde_json::json;

#[test]
fn test_apply_patch_multi_hunk_with_two_line_fuzzy_drift() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let file_path = dir.path().join("engine.rs");

    // Notice two extra header comment lines at the top shifting all lines down by +2
    // relative to the hunk coordinates in the patch (`@@ -1,4 +1,4 @@` and `@@ -8,4 +8,4 @@`).
    let initial = concat!(
        "// Extra header line 1 (drift +1)\n",
        "// Extra header line 2 (drift +2)\n",
        "fn first_step() -> u32 {\n",
        "    let a = 1;\n",
        "    a\n",
        "}\n",
        "\n",
        "// Middle spacer\n",
        "\n",
        "fn second_step() -> u32 {\n",
        "    let b = 2;\n",
        "    b\n",
        "}\n",
    );
    fs::write(&file_path, initial)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    let unified_patch = concat!(
        "--- a/engine.rs\n",
        "+++ b/engine.rs\n",
        "@@ -1,4 +1,4 @@\n",
        " fn first_step() -> u32 {\n",
        "-    let a = 1;\n",
        "+    let a = 10;\n",
        "     a\n",
        " }\n",
        "@@ -8,4 +8,4 @@\n",
        " fn second_step() -> u32 {\n",
        "-    let b = 2;\n",
        "+    let b = 20;\n",
        "     b\n",
        " }\n",
    );

    let out = patch_tool.execute_sync(&json!({
        "patch": unified_patch
    }))?;
    let parsed: ApplyPatchResult = serde_json::from_value(out)?;

    assert_eq!(parsed.status, "applied");
    assert_eq!(parsed.files_modified, 1);
    assert_eq!(parsed.hunks_applied, 2);
    assert_eq!(parsed.max_line_drift, 2);
    assert_eq!(parsed.lines_added, 2);
    assert_eq!(parsed.lines_removed, 2);
    assert!(matches!(
        parsed.visualization,
        Some(ToolVisualizationPayload::FileDiff(_))
    ));

    let updated = fs::read_to_string(&file_path)?;
    assert!(updated.contains("let a = 10;"));
    assert!(updated.contains("let b = 20;"));
    assert!(updated.starts_with("// Extra header line 1 (drift +1)\n"));
    Ok(())
}

#[test]
fn test_apply_patch_atomic_rollback_on_conflicting_hunk() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let file_a = dir.path().join("alpha.rs");
    let file_b = dir.path().join("beta.rs");

    let orig_a = "fn alpha() {\n    let x = 1;\n}\n";
    let orig_b = "fn beta() {\n    let y = 2;\n}\n";
    fs::write(&file_a, orig_a)?;
    fs::write(&file_b, orig_b)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    // Multi-file patch where `alpha.rs` applies cleanly, but `beta.rs` has a conflicting hunk
    // that does not match `beta.rs` content.
    let conflicting_patch = concat!(
        "--- a/alpha.rs\n",
        "+++ b/alpha.rs\n",
        "@@ -1,3 +1,3 @@\n",
        " fn alpha() {\n",
        "-    let x = 1;\n",
        "+    let x = 999;\n",
        " }\n",
        "--- a/beta.rs\n",
        "+++ b/beta.rs\n",
        "@@ -1,3 +1,3 @@\n",
        " fn beta() {\n",
        "-    let non_existent_variable = 404;\n",
        "+    let non_existent_variable = 500;\n",
        " }\n",
    );

    let res = patch_tool.execute_sync(&json!({
        "patch": conflicting_patch
    }));
    assert!(
        res.is_err(),
        "patch must fail when the second file's hunk conflicts"
    );

    // Verify atomic rollback: `alpha.rs` and `beta.rs` must both remain byte-for-byte identical to their original contents.
    let after_a = fs::read_to_string(&file_a)?;
    let after_b = fs::read_to_string(&file_b)?;
    assert_eq!(
        after_a, orig_a,
        "alpha.rs must be atomically rolled back to its original content when beta.rs fails"
    );
    assert_eq!(after_b, orig_b);
    Ok(())
}

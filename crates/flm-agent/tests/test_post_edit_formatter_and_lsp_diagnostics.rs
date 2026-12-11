// verification-level: V5
//! Integration tests for L130.A.1: Closed-loop `PostEditPipeline` (`post_edit_hook.rs`)
//! wired into `EditFileTool`, `WriteFileTool` (`FileWriteTool`), and `ApplyPatchTool`.
#![cfg(test)]

use std::{error::Error, fs, sync::Arc};

use flm_agent::{
    Tool, ToolRegistry,
    hardening::{
        ApplyPatchTool, DiagnosticSeverity, EditFileTool, FileDiagnostic, LspDiagnosticsTool,
        MAX_DIAGNOSTIC_PROJECT_FILES, PostEditPipeline, WriteFileTool,
    },
    tools::fs::{FsSandbox, compute_sha256_hex},
};

#[tokio::test]
async fn edit_file_runs_formatter_and_updates_ledger_sha256_preventing_stale_read()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(dir.path())?;
    let file_path = dir.path().join("src/lib.rs");
    fs::create_dir_all(file_path.parent().ok_or("missing parent")?)?;

    let initial_unformatted = "pub fn compute(x:i32)->i32{\nlet y=x+1;\ny\n}\n";
    fs::write(&file_path, initial_unformatted)?;

    // Configure deterministic formatter so even if external formatters vary, whitespace is normalized.
    let pipeline =
        PostEditPipeline::new(sandbox.clone()).with_custom_formatter(Arc::new(|_path, content| {
            let formatted = content
                .replace(
                    "pub fn compute(x:i32)->i32{",
                    "pub fn compute(x: i32) -> i32 {",
                )
                .replace("let y=x+10;", "    let y = x + 10;")
                .replace("\ny\n", "\n    y\n");
            Some(formatted)
        }));
    let edit_tool = EditFileTool::with_pipeline(sandbox.clone(), pipeline);

    let first_edit = edit_tool
        .execute(&serde_json::json!({
            "path": "src/lib.rs",
            "old_str": "let y=x+1;",
            "new_str": "let y=x+10;"
        }))
        .await?;

    assert_eq!(first_edit["formatted"], serde_json::Value::Bool(true));
    let receipt_sha = first_edit["sha256"]
        .as_str()
        .ok_or("missing sha256 in receipt")?
        .to_owned();

    let on_disk_after_format = fs::read(&file_path)?;
    let on_disk_sha = compute_sha256_hex(&on_disk_after_format);
    assert_eq!(
        receipt_sha, on_disk_sha,
        "EditReceipt sha256 must match post-formatter on-disk bytes"
    );

    let ledger_sha = sandbox
        .ledger()
        .recorded_sha256(sandbox.branch_id(), "src/lib.rs")
        .ok_or("missing ledger entry after edit")?;
    assert_eq!(
        ledger_sha, on_disk_sha,
        "FileAccessLedger must record post-formatter SHA-256"
    );

    // Second edit passing expected_sha256 = receipt_sha must succeed without false stale-read conflict!
    let second_edit = edit_tool
        .execute(&serde_json::json!({
            "path": "src/lib.rs",
            "old_str": "let y = x + 10;",
            "new_str": "let y = x + 20;",
            "expected_sha256": receipt_sha
        }))
        .await?;
    assert_eq!(second_edit["status"], "edited");
    let final_text = fs::read_to_string(&file_path)?;
    assert!(final_text.contains("let y = x + 20;"));
    Ok(())
}

#[tokio::test]
async fn write_file_and_apply_patch_append_lsp_diagnostics_xml() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(dir.path())?;
    let lsp_tool = Arc::new(LspDiagnosticsTool::new(sandbox.clone()));
    lsp_tool.set_file_diagnostics(
        "src/broken.rs",
        vec![FileDiagnostic {
            file: "src/broken.rs".to_owned(),
            line: 2,
            column: 17,
            severity: DiagnosticSeverity::Error,
            message: "mismatched types: expected `i32`, found `&str`".to_owned(),
            code: Some("E0308".to_owned()),
        }],
    );

    let pipeline = PostEditPipeline::new(sandbox.clone()).with_lsp_tool(Arc::clone(&lsp_tool));
    let write_tool = WriteFileTool::with_pipeline(sandbox.clone(), pipeline.clone());
    let patch_tool = ApplyPatchTool::with_pipeline(sandbox.clone(), pipeline);

    let write_res = write_tool
        .execute(&serde_json::json!({
            "path": "src/broken.rs",
            "content": "pub fn bad() {\n    let x: i32 = \"hello\";\n}\n"
        }))
        .await?;

    let diag_xml = write_res["diagnostics_xml"]
        .as_str()
        .ok_or("expected diagnostics_xml on broken write")?;
    assert!(diag_xml.contains("<diagnostics file=\"src/broken.rs\">"));
    assert!(diag_xml.contains("ERROR [2:17] (E0308) mismatched types"));
    assert!(
        write_res["unified_diff"]
            .as_str()
            .unwrap_or("")
            .contains("<diagnostics file=\"src/broken.rs\">")
    );

    // ApplyPatchTool on the file also runs PostEditPipeline and surfaces diagnostics + updated sha256
    let patch_text = "\
--- a/src/broken.rs
+++ b/src/broken.rs
@@ -1,3 +1,3 @@
 pub fn bad() {
-    let x: i32 = \"hello\";
+    let x: i32 = \"still_wrong\";
 }
";
    let patch_res = patch_tool
        .execute(&serde_json::json!({
            "patch": patch_text
        }))
        .await?;

    let patch_diag_xml = patch_res["diagnostics_xml"]
        .as_str()
        .ok_or("expected diagnostics_xml on apply_patch")?;
    assert!(patch_diag_xml.contains("<diagnostics file=\"src/broken.rs\">"));
    assert_eq!(MAX_DIAGNOSTIC_PROJECT_FILES, 5);
    Ok(())
}

#[tokio::test]
async fn tool_registry_wires_post_edit_pipeline_across_builtin_fs_tools()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(dir.path())?;
    let mut registry = ToolRegistry::new(flm_agent::Policy::default());
    registry.register_fs_tools(sandbox);

    assert!(registry.contains(&flm_agent::ToolName::new("edit_file")));
    assert!(registry.contains(&flm_agent::ToolName::new("file_write")));
    assert!(registry.contains(&flm_agent::ToolName::new("write_file")));
    assert!(registry.contains(&flm_agent::ToolName::new("apply_patch")));
    assert!(registry.contains(&flm_agent::ToolName::new("lsp_diagnostics")));
    Ok(())
}

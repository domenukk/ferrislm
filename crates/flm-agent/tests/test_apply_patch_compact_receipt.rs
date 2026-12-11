// verification-level: V5
//! Integration test for `L113.D.1` — Bound `apply_patch` Tool Result Payload to a Compact
//! Hunk-Only `EditReceipt` (`<= 4 KiB` JSON) & Spill Full File Snapshots to `WorkspaceCheckpointStore`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, fs};

use flm_agent::{
    tool::{TOOL_RESULT_MAX_BYTES, Tool},
    tools::{
        ApplyPatchResult, ApplyPatchTool, FsSandbox,
        fs::{
            compute_sha256_hex,
            patch::{MAX_APPLY_PATCH_RECEIPT_BYTES, global_workspace_checkpoint_store},
        },
    },
};
use serde_json::json;

#[test]
fn test_apply_patch_18kib_css_and_512kib_source_produce_compact_receipt_under_4kib()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let landing_dir = dir.path().join("landing");
    let src_dir = dir.path().join("src");
    fs::create_dir_all(&landing_dir)?;
    fs::create_dir_all(&src_dir)?;

    // 1. Build an 18 KiB CSS file (`landing/styles.css`, ~18,432 bytes).
    let mut css_lines = Vec::with_capacity(420);
    for idx in 0..400 {
        css_lines.push(format!(
            ".card-section-{idx:03} {{ display: flex; padding: 12px 16px; color: #112233; }}"
        ));
    }
    let css_before = format!("{}\n", css_lines.join("\n"));
    assert!(
        css_before.len() >= 18 * 1024,
        "CSS fixture must be >= 18 KiB (got {} bytes)",
        css_before.len()
    );
    let css_path = landing_dir.join("styles.css");
    fs::write(&css_path, &css_before)?;
    let expected_css_pre_sha = compute_sha256_hex(css_before.as_bytes());

    let sandbox = FsSandbox::new(dir.path())?;
    let patch_tool = ApplyPatchTool::new(sandbox);

    let css_diff_text = concat!(
        "--- a/landing/styles.css\n",
        "+++ b/landing/styles.css\n",
        "@@ -200,3 +200,3 @@\n",
        " .card-section-199 { display: flex; padding: 12px 16px; color: #112233; }\n",
        "-.card-section-200 { display: flex; padding: 12px 16px; color: #112233; }\n",
        "+.card-section-200 { display: grid; padding: 16px 24px; color: #ff5500; }\n",
        " .card-section-201 { display: flex; padding: 12px 16px; color: #112233; }\n",
    );

    let css_val = patch_tool.execute_sync(&json!({
        "patch": css_diff_text,
        "path": "landing/styles.css",
        "expected_sha256": expected_css_pre_sha,
    }))?;
    let css_json = serde_json::to_string(&css_val)?;
    assert!(
        css_json.len() < MAX_APPLY_PATCH_RECEIPT_BYTES,
        "18 KiB CSS patch receipt JSON ({} bytes) must be < {} bytes (4 KiB)",
        css_json.len(),
        MAX_APPLY_PATCH_RECEIPT_BYTES
    );
    assert!(
        css_json.len() < TOOL_RESULT_MAX_BYTES,
        "18 KiB CSS patch receipt JSON ({} bytes) must be << TOOL_RESULT_MAX_BYTES ({} bytes)",
        css_json.len(),
        TOOL_RESULT_MAX_BYTES
    );

    let css_receipt: ApplyPatchResult = serde_json::from_value(css_val)?;
    let css_after_bytes = fs::read(&css_path)?;
    let expected_css_post_sha = compute_sha256_hex(&css_after_bytes);
    assert_eq!(css_receipt.sha256, expected_css_post_sha);
    assert_eq!(css_receipt.files.len(), 1);
    let css_summary = css_receipt.files.first().ok_or("missing css summary")?;
    assert_eq!(css_summary.path, "landing/styles.css");
    assert_eq!(css_summary.pre_sha256, expected_css_pre_sha);
    assert_eq!(css_summary.sha256, expected_css_post_sha);
    assert_eq!(css_summary.hunk_ranges.len(), 1);
    let css_hunk = css_summary.hunk_ranges.first().ok_or("missing css hunk")?;
    assert_eq!(css_hunk.pre_start_line, 200);
    assert_eq!(css_hunk.post_start_line, 200);

    let css_ckpt_key = css_summary
        .checkpoint_key
        .as_deref()
        .ok_or("missing checkpoint_key on PatchedFileSummary")?;
    let spilled_css = global_workspace_checkpoint_store()
        .get(css_ckpt_key)
        .ok_or("spilled CSS snapshot not found in WorkspaceCheckpointStore")?;
    assert_eq!(spilled_css.pre_sha256, expected_css_pre_sha);
    assert_eq!(spilled_css.post_sha256, expected_css_post_sha);
    assert_eq!(
        spilled_css.before_content.as_deref(),
        Some(css_before.as_str())
    );

    // 2. Build a 512 KiB source file (`src/large_module.rs`, >= 524,288 bytes).
    let mut rs_lines = Vec::with_capacity(9_600);
    for idx in 0..9_600 {
        rs_lines.push(format!(
            "pub const REGISTRY_ROW_{idx:04}: (u32, u64) = ({idx}, {});",
            idx * 17
        ));
    }
    let rs_before = format!("{}\n", rs_lines.join("\n"));
    assert!(
        rs_before.len() >= 512 * 1024,
        "512 KiB source fixture must be >= 524,288 bytes (got {} bytes)",
        rs_before.len()
    );
    let rs_path = src_dir.join("large_module.rs");
    fs::write(&rs_path, &rs_before)?;
    let expected_rs_pre_sha = compute_sha256_hex(rs_before.as_bytes());

    let rs_diff_text = concat!(
        "--- a/src/large_module.rs\n",
        "+++ b/src/large_module.rs\n",
        "@@ -4400,3 +4400,3 @@\n",
        " pub const REGISTRY_ROW_4399: (u32, u64) = (4399, 74783);\n",
        "-pub const REGISTRY_ROW_4400: (u32, u64) = (4400, 74800);\n",
        "+pub const REGISTRY_ROW_4400: (u32, u64) = (4400, 999999);\n",
        " pub const REGISTRY_ROW_4401: (u32, u64) = (4401, 74817);\n",
    );

    let rs_val = patch_tool.execute_sync(&json!({
        "patch": rs_diff_text,
        "path": "src/large_module.rs",
        "expected_sha256": expected_rs_pre_sha,
    }))?;
    let rs_json = serde_json::to_string(&rs_val)?;
    assert!(
        rs_json.len() < MAX_APPLY_PATCH_RECEIPT_BYTES,
        "512 KiB source patch receipt JSON ({} bytes) must be < {} bytes (4 KiB)",
        rs_json.len(),
        MAX_APPLY_PATCH_RECEIPT_BYTES
    );
    assert!(
        rs_json.len() < TOOL_RESULT_MAX_BYTES,
        "512 KiB source patch receipt JSON ({} bytes) must be << TOOL_RESULT_MAX_BYTES ({} bytes)",
        rs_json.len(),
        TOOL_RESULT_MAX_BYTES
    );

    let rs_receipt: ApplyPatchResult = serde_json::from_value(rs_val)?;
    let rs_after_bytes = fs::read(&rs_path)?;
    let expected_rs_post_sha = compute_sha256_hex(&rs_after_bytes);
    assert_eq!(rs_receipt.sha256, expected_rs_post_sha);
    assert_eq!(rs_receipt.files.len(), 1);
    let rs_summary = rs_receipt.files.first().ok_or("missing rs summary")?;
    assert_eq!(rs_summary.path, "src/large_module.rs");
    assert_eq!(rs_summary.pre_sha256, expected_rs_pre_sha);
    assert_eq!(rs_summary.sha256, expected_rs_post_sha);
    assert_eq!(rs_summary.hunk_ranges.len(), 1);
    let rs_hunk = rs_summary.hunk_ranges.first().ok_or("missing rs hunk")?;
    assert_eq!(rs_hunk.pre_start_line, 4400);
    assert_eq!(rs_hunk.post_start_line, 4400);

    let rs_ckpt_key = rs_summary
        .checkpoint_key
        .as_deref()
        .ok_or("missing checkpoint_key on 512 KiB PatchedFileSummary")?;
    let spilled_rs = global_workspace_checkpoint_store()
        .get(rs_ckpt_key)
        .ok_or("spilled 512 KiB snapshot not found in WorkspaceCheckpointStore")?;
    assert_eq!(spilled_rs.pre_sha256, expected_rs_pre_sha);
    assert_eq!(spilled_rs.post_sha256, expected_rs_post_sha);
    assert_eq!(
        spilled_rs.after_content.as_ref().map(String::len),
        Some(rs_after_bytes.len())
    );

    Ok(())
}

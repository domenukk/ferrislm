// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L98.B.1`, `L98.B.3`, `L98.C.1`, and `L98.D.1` (§10):
//! - Write preconditions (`expected_sha256`), read-before-write invariant, overwrite guard, no-op rejection
//! - Byte fidelity: CRLF, UTF-8 BOM, no-final-newline, binary null byte refusal
//! - `fs_delete` and `fs_move` sandboxed operations and ledger integration
//! - Unified bounded `EditReceipt` with observation store elision spill
#![cfg(test)]

use std::{error::Error, fs};

use flm_agent::{
    observation::ObservationStore,
    tool::Tool,
    tools::{
        EditFileTool, EditReceipt, FileReadTool, FileWriteTool, FsDeleteTool, FsMoveTool, FsSandbox,
    },
};
use serde_json::json;

const FILE_EXISTING_TXT: &str = "existing.txt";
const FILE_BRAND_NEW_TXT: &str = "brand_new.txt";
const FILE_PRECONDITION_TXT: &str = "precondition.txt";
const FILE_OVERWRITE_TXT: &str = "overwrite_target.txt";
const FILE_NOOP_TXT: &str = "noop.txt";
const FILE_EDIT_RS: &str = "edit_target.rs";
const FILE_CRLF_TXT: &str = "crlf.txt";
const FILE_BOM_TXT: &str = "bom.txt";
const FILE_NO_NEWLINE_TXT: &str = "no_newline.txt";
const FILE_BINARY_BIN: &str = "blob.bin";
const FILE_TO_DELETE_TXT: &str = "delete_me.txt";
const FILE_MOVE_SRC_TXT: &str = "source.txt";
const FILE_MOVE_DST_TXT: &str = "dest.txt";
const FILE_LARGE_TXT: &str = "large.txt";

const CONTENT_INITIAL_HELLO: &str = "hello world\n";
const CONTENT_NEW_VERSION: &str = "new content\n";
const CONTENT_STABLE_BASE: &str = "stable base\n";
const CONTENT_MODIFIED_BASE: &str = "modified base\n";
const CONTENT_OVERWRITE_BASE: &str = "important content\n";
const CONTENT_NOOP_BASE: &str = "exact same content\n";
const CONTENT_EDIT_INITIAL: &str = "fn compute() -> i32 {\n    let val = 42;\n    val\n}\n";
const TARGET_42: &str = "42";
const REPLACEMENT_100: &str = "100";
const STALE_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";

const CRLF_LINE1: &str = "line one\r\n";
const CRLF_LINE2: &str = "line two\r\n";
const CRLF_LINE2_REPLACEMENT: &str = "line two updated\r\n";
const BOM_PREFIX: &str = "\u{feff}";
const NO_NEWLINE_CONTENT: &str = "plain text without trailing newline";

#[test]
fn test_file_write_read_before_write_invariant_refuses_unread_existing_file()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_EXISTING_TXT);
    fs::write(&path, CONTENT_INITIAL_HELLO)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let write_tool = FileWriteTool::new(sandbox);

    let err = write_tool
        .execute_sync(&json!({
            "path": FILE_EXISTING_TXT,
            "content": CONTENT_NEW_VERSION,
            "overwrite": true
        }))
        .expect_err("writing to an unread existing file must fail with read-before-write invariant violation");

    let err_str = err.to_string();
    assert!(
        err_str.contains("read-before-write") || err_str.contains("file_read"),
        "error must cite read-before-write invariant or required file_read: {err_str}"
    );

    let on_disk = fs::read_to_string(&path)?;
    assert_eq!(
        on_disk, CONTENT_INITIAL_HELLO,
        "file must not be mutated on disk"
    );
    Ok(())
}

#[test]
fn test_file_write_succeeds_after_file_read() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_EXISTING_TXT);
    fs::write(&path, CONTENT_INITIAL_HELLO)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    let _read_val = read_tool.execute_sync(&json!({ "path": FILE_EXISTING_TXT }))?;

    let write_val = write_tool.execute_sync(&json!({
        "path": FILE_EXISTING_TXT,
        "content": CONTENT_NEW_VERSION,
        "overwrite": true
    }))?;

    let receipt: EditReceipt = serde_json::from_value(write_val)?;
    assert_eq!(receipt.path, FILE_EXISTING_TXT);
    assert_eq!(receipt.status, "written");

    let on_disk = fs::read_to_string(&path)?;
    assert_eq!(on_disk, CONTENT_NEW_VERSION);
    Ok(())
}

#[test]
fn test_file_write_new_file_does_not_require_prior_read() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_BRAND_NEW_TXT);
    assert!(!path.exists());

    let sandbox = FsSandbox::new(dir.path())?;
    let write_tool = FileWriteTool::new(sandbox);

    let res = write_tool.execute_sync(&json!({
        "path": FILE_BRAND_NEW_TXT,
        "content": CONTENT_INITIAL_HELLO
    }))?;

    let receipt: EditReceipt = serde_json::from_value(res)?;
    assert_eq!(receipt.path, FILE_BRAND_NEW_TXT);

    let on_disk = fs::read_to_string(&path)?;
    assert_eq!(on_disk, CONTENT_INITIAL_HELLO);
    Ok(())
}

#[test]
fn test_file_write_expected_sha256_precondition_aborts_on_mismatch() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_PRECONDITION_TXT);
    fs::write(&path, CONTENT_STABLE_BASE)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    let read_res = read_tool.execute_sync(&json!({ "path": FILE_PRECONDITION_TXT }))?;
    let actual_sha = read_res["sha256"]
        .as_str()
        .expect("sha256 present in read result");

    let err = write_tool
        .execute_sync(&json!({
            "path": FILE_PRECONDITION_TXT,
            "content": CONTENT_MODIFIED_BASE,
            "overwrite": true,
            "expected_sha256": STALE_SHA256
        }))
        .expect_err("stale expected_sha256 must abort");

    let err_msg = err.to_string();
    assert!(
        err_msg.contains("precondition failed")
            || err_msg.contains("conflict")
            || err_msg.contains("mismatch"),
        "error must explain sha256 precondition mismatch: {err_msg}"
    );

    let on_disk = fs::read_to_string(&path)?;
    assert_eq!(
        on_disk, CONTENT_STABLE_BASE,
        "file must not change on precondition failure"
    );

    let success_val = write_tool.execute_sync(&json!({
        "path": FILE_PRECONDITION_TXT,
        "content": CONTENT_MODIFIED_BASE,
        "overwrite": true,
        "expected_sha256": actual_sha
    }))?;

    let receipt: EditReceipt = serde_json::from_value(success_val)?;
    assert_eq!(receipt.status, "written");
    let updated_disk = fs::read_to_string(&path)?;
    assert_eq!(updated_disk, CONTENT_MODIFIED_BASE);

    let new_file_name = "brand_new_with_hallucinated_sha.txt";
    let new_file_val = write_tool.execute_sync(&json!({
        "path": new_file_name,
        "content": CONTENT_STABLE_BASE,
        "overwrite": true,
        "expected_sha256": STALE_SHA256
    }))?;
    let new_receipt: EditReceipt = serde_json::from_value(new_file_val)?;
    assert_eq!(new_receipt.status, "written");
    assert_eq!(
        fs::read_to_string(dir.path().join(new_file_name))?,
        CONTENT_STABLE_BASE
    );
    Ok(())
}

#[test]
fn test_file_write_overwrite_guard_refuses_truncation() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_OVERWRITE_TXT);
    fs::write(&path, CONTENT_OVERWRITE_BASE)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    let _read_res = read_tool.execute_sync(&json!({ "path": FILE_OVERWRITE_TXT }))?;

    let err = write_tool
        .execute_sync(&json!({
            "path": FILE_OVERWRITE_TXT,
            "content": CONTENT_NEW_VERSION
        }))
        .expect_err("overwrite: false must refuse overwriting an existing file");

    let err_str = err.to_string();
    assert!(
        err_str.contains("overwrite: true") || err_str.contains("already exists"),
        "error must cite overwrite guard: {err_str}"
    );

    let on_disk = fs::read_to_string(&path)?;
    assert_eq!(on_disk, CONTENT_OVERWRITE_BASE);
    Ok(())
}

#[test]
fn test_file_write_and_edit_reject_no_op_identical_content() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_NOOP_TXT);
    fs::write(&path, CONTENT_NOOP_BASE)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox.clone());
    let edit_tool = EditFileTool::new(sandbox);

    let _read_res = read_tool.execute_sync(&json!({ "path": FILE_NOOP_TXT }))?;

    let write_err = write_tool
        .execute_sync(&json!({
            "path": FILE_NOOP_TXT,
            "content": CONTENT_NOOP_BASE,
            "overwrite": true
        }))
        .expect_err("no-op file_write must fail");

    assert!(
        write_err.to_string().contains("no-op") || write_err.to_string().contains("byte-identical"),
        "error must report no-op rejection: {write_err}"
    );

    let edit_err = edit_tool
        .execute_sync(&json!({
            "path": FILE_NOOP_TXT,
            "old_str": CONTENT_NOOP_BASE,
            "new_str": CONTENT_NOOP_BASE
        }))
        .expect_err("no-op edit_file must fail");

    assert!(
        edit_err.to_string().contains("no-op") || edit_err.to_string().contains("identical"),
        "error must report no-op rejection: {edit_err}"
    );
    Ok(())
}

#[test]
fn test_edit_file_precondition_conflict_and_success() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_EDIT_RS);
    fs::write(&path, CONTENT_EDIT_INITIAL)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox.clone());
    let edit_tool = EditFileTool::new(sandbox);

    let read_res = read_tool.execute_sync(&json!({ "path": FILE_EDIT_RS }))?;
    let sha = read_res["sha256"].as_str().expect("sha256 string");

    let err = edit_tool
        .execute_sync(&json!({
            "path": FILE_EDIT_RS,
            "old_str": TARGET_42,
            "new_str": REPLACEMENT_100,
            "expected_sha256": STALE_SHA256
        }))
        .expect_err("stale expected_sha256 in edit_file must fail");

    assert!(
        err.to_string().contains("precondition failed") || err.to_string().contains("conflict")
    );

    let ok_res = edit_tool.execute_sync(&json!({
        "path": FILE_EDIT_RS,
        "old_str": TARGET_42,
        "new_str": REPLACEMENT_100,
        "expected_sha256": sha
    }))?;

    let receipt: EditReceipt = serde_json::from_value(ok_res)?;
    assert_eq!(receipt.status, "edited");
    assert!(receipt.lines_added >= 1);

    let on_disk = fs::read_to_string(&path)?;
    assert!(on_disk.contains("let val = 100;"));
    Ok(())
}

#[test]
fn test_byte_fidelity_crlf_bom_no_newline_preservation() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;

    // 1. CRLF
    let crlf_path = dir.path().join(FILE_CRLF_TXT);
    let initial_crlf = format!("{CRLF_LINE1}{CRLF_LINE2}");
    fs::write(&crlf_path, &initial_crlf)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox.clone());
    let edit_tool = EditFileTool::new(sandbox);

    let _read_crlf = read_tool.execute_sync(&json!({ "path": FILE_CRLF_TXT }))?;
    let _edit_crlf = edit_tool.execute_sync(&json!({
        "path": FILE_CRLF_TXT,
        "old_str": "line two",
        "new_str": "line two updated"
    }))?;

    let on_disk_crlf = fs::read_to_string(&crlf_path)?;
    assert!(on_disk_crlf.contains("\r\n"), "CRLF must be preserved");
    assert!(
        !on_disk_crlf.contains("[^\r]\n"),
        "No naked LF should be injected"
    );
    assert_eq!(
        on_disk_crlf,
        format!("{CRLF_LINE1}{CRLF_LINE2_REPLACEMENT}")
    );

    // 2. UTF-8 BOM
    let bom_path = dir.path().join(FILE_BOM_TXT);
    let initial_bom = format!("{BOM_PREFIX}hello world\n");
    fs::write(&bom_path, initial_bom.as_bytes())?;

    let _read_bom = read_tool.execute_sync(&json!({ "path": FILE_BOM_TXT }))?;
    let _edit_bom = edit_tool.execute_sync(&json!({
        "path": FILE_BOM_TXT,
        "old_str": "world",
        "new_str": "ferris"
    }))?;

    let on_disk_bom_bytes = fs::read(&bom_path)?;
    assert!(
        on_disk_bom_bytes.starts_with(b"\xef\xbb\xbf"),
        "UTF-8 BOM must be preserved on disk"
    );

    // 3. No final newline
    let no_nl_path = dir.path().join(FILE_NO_NEWLINE_TXT);
    fs::write(&no_nl_path, NO_NEWLINE_CONTENT)?;

    let _read_res = read_tool.execute_sync(&json!({ "path": FILE_NO_NEWLINE_TXT }))?;
    let _edit_res = edit_tool.execute_sync(&json!({
        "path": FILE_NO_NEWLINE_TXT,
        "old_str": "plain text",
        "new_str": "exact text"
    }))?;

    let on_disk_no_nl = fs::read_to_string(&no_nl_path)?;
    assert!(
        !on_disk_no_nl.ends_with('\n'),
        "Missing final newline must NOT have a newline appended"
    );
    assert_eq!(on_disk_no_nl, "exact text without trailing newline");
    Ok(())
}

#[test]
fn test_binary_refusal_returns_typed_error() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let bin_path = dir.path().join(FILE_BINARY_BIN);
    let bin_bytes = [0x48, 0x65, 0x6c, 0x00, 0x6f, 0x0a];
    fs::write(&bin_path, bin_bytes)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox.clone());
    let edit_tool = EditFileTool::new(sandbox);

    let read_err = read_tool
        .execute_sync(&json!({ "path": FILE_BINARY_BIN }))
        .expect_err("read on binary file must be refused");
    assert!(read_err.to_string().contains("binary") || read_err.to_string().contains("null"));

    let edit_err = edit_tool
        .execute_sync(&json!({
            "path": FILE_BINARY_BIN,
            "old_str": "Hel",
            "new_str": "Won"
        }))
        .expect_err("edit on binary file must be refused");
    assert!(edit_err.to_string().contains("binary") || edit_err.to_string().contains("null"));
    Ok(())
}

#[test]
fn test_fs_delete_and_move_tools_lifecycle() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let del_path = dir.path().join(FILE_TO_DELETE_TXT);
    fs::write(&del_path, CONTENT_INITIAL_HELLO)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let del_tool = FsDeleteTool::new(sandbox.clone());
    let move_tool = FsMoveTool::new(sandbox);

    // 1. Delete without confirm or sha fails
    let err_unconfirmed = del_tool
        .execute_sync(&json!({ "path": FILE_TO_DELETE_TXT }))
        .expect_err("delete without confirmation or expected_sha256 must fail");
    assert!(
        err_unconfirmed.to_string().contains("confirm: true")
            || err_unconfirmed.to_string().contains("expected_sha256")
    );
    assert!(del_path.exists());

    // 2. Delete with confirm succeeds
    let del_res = del_tool.execute_sync(&json!({
        "path": FILE_TO_DELETE_TXT,
        "confirm": true
    }))?;
    let del_receipt: EditReceipt = serde_json::from_value(del_res)?;
    assert_eq!(del_receipt.status, "deleted");
    assert!(!del_path.exists());

    // 3. Move source to dest
    let src_path = dir.path().join(FILE_MOVE_SRC_TXT);
    let dst_path = dir.path().join(FILE_MOVE_DST_TXT);
    fs::write(&src_path, CONTENT_INITIAL_HELLO)?;

    let move_res = move_tool.execute_sync(&json!({
        "from_path": FILE_MOVE_SRC_TXT,
        "to_path": FILE_MOVE_DST_TXT
    }))?;
    let move_receipt: EditReceipt = serde_json::from_value(move_res)?;
    assert_eq!(move_receipt.status, "moved");
    assert!(!src_path.exists());
    assert!(dst_path.exists());
    assert_eq!(fs::read_to_string(&dst_path)?, CONTENT_INITIAL_HELLO);
    Ok(())
}

#[test]
fn test_unified_edit_receipt_diff_bounding_and_observation_store() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_LARGE_TXT);

    // Generate 300 lines
    let mut initial_lines = Vec::new();
    for i in 0..300 {
        initial_lines.push(format!("initial line entry {i}"));
    }
    fs::write(&path, initial_lines.join("\n") + "\n")?;

    let store = ObservationStore::in_memory();
    let sandbox = FsSandbox::new(dir.path())?.with_observation_store(store.clone());
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    let _read_val = read_tool.execute_sync(&json!({ "path": FILE_LARGE_TXT }))?;

    // Replace all 300 lines with new content to generate a 600-line diff
    let mut new_lines = Vec::new();
    for i in 0..300 {
        new_lines.push(format!("replaced line entry {i}"));
    }
    let res = write_tool.execute_sync(&json!({
        "path": FILE_LARGE_TXT,
        "content": new_lines.join("\n") + "\n",
        "overwrite": true
    }))?;

    let receipt: EditReceipt = serde_json::from_value(res)?;
    assert_eq!(receipt.status, "written");
    assert!(
        receipt.unified_diff.contains("elided"),
        "diff exceeding budget must contain elision summary: {}",
        receipt.unified_diff
    );

    let obs_key = receipt
        .observation_key
        .expect("observation key must be present when elided");
    assert_ne!(obs_key, "");
    assert!(
        store.entry_count() >= 1,
        "observation store must retain full diff"
    );
    assert!(
        store.total_bytes() > receipt.unified_diff.len(),
        "retained diff must be larger than bounded diff"
    );
    Ok(())
}

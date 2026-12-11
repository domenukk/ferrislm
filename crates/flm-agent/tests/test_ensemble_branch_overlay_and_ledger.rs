// verification-level: V5
//! Integration and Gate R verification tests for `L112.B.2`:
//! - `BranchOverlayVfs` (`Scratch -> C_0` read routing and `.jj/scratch/branches/<branch_id>/` write routing)
//! - Branch-partitioned `FileAccessLedger` (`(Option<BranchId>, PathBuf)` `expected_sha256` optimistic concurrency)
//! - Zero-copy hardlink/reflink worktree materialization (`.jj/scratch/branches/<branch_id>/work/`)
#![cfg(test)]

use std::{fs, sync::Arc};

use flm_agent::{
    Tool,
    tools::{
        EditFileTool, FileReadTool,
        fs::{EditReceipt, FileAccessLedger, FsSandbox, compute_sha256_hex},
    },
};
use flm_box::{BoxVfs, BranchOverlayVfs, InMemoryBoxVfs};
use serde_json::json;

#[test]
fn test_concurrent_branch_edits_produce_distinct_hashes_and_isolate_base_c0() {
    let tmp = tempfile::tempdir().expect("tempdir creation must succeed");
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).expect("create src dir must succeed");
    let lib_path = src_dir.join("lib.rs");
    let c0_content = "pub fn answer() -> u32 {\n    0\n}\n";
    fs::write(&lib_path, c0_content).expect("write base C0 src/lib.rs must succeed");
    let sha_0 = compute_sha256_hex(c0_content.as_bytes());

    let shared_ledger = FileAccessLedger::shared();
    let base_sandbox = FsSandbox::new(tmp.path())
        .expect("FsSandbox creation must succeed")
        .with_ledger(Arc::clone(&shared_ledger));

    let sandbox_a = base_sandbox.for_branch("branch_a", "Minimal Coder");
    let sandbox_b = base_sandbox.for_branch("branch_b", "Performance Tuner");

    let edit_a = EditFileTool::new(sandbox_a.clone());
    let edit_b = EditFileTool::new(sandbox_b.clone());
    let read_a = FileReadTool::new(sandbox_a.clone());
    let read_b = FileReadTool::new(sandbox_b);

    // Both Branch A and Branch B concurrently edit "src/lib.rs" against expected_sha256 = sha_0
    let val_a = edit_a
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "    0",
            "new_str": "    41",
            "expected_sha256": sha_0,
        }))
        .expect("Branch A edit with expected_sha256: sha_0 must succeed");
    let receipt_a: EditReceipt =
        serde_json::from_value(val_a).expect("deserialize Branch A EditReceipt");
    let sha_a = receipt_a.sha256;

    let val_b = edit_b
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "    0",
            "new_str": "    42",
            "expected_sha256": sha_0,
        }))
        .expect("Branch B edit with expected_sha256: sha_0 must succeed without false conflict");
    let receipt_b: EditReceipt =
        serde_json::from_value(val_b).expect("deserialize Branch B EditReceipt");
    let sha_b = receipt_b.sha256;

    assert_ne!(
        sha_a, sha_b,
        "Branch A and Branch B must produce distinct branch-local hashes"
    );
    assert_ne!(sha_a, sha_0);
    assert_ne!(sha_b, sha_0);

    // Verify base working copy (@ / C_0) is never dirtied
    let base_disk_bytes = fs::read(&lib_path).expect("read root src/lib.rs");
    assert_eq!(compute_sha256_hex(&base_disk_bytes), sha_0);

    // Verify file_read on Branch A and Branch B resolves from .jj/scratch/branches/<branch_id>/
    let read_res_a = read_a
        .execute_sync(&json!({ "path": "src/lib.rs" }))
        .expect("Branch A file_read must succeed");
    assert_eq!(read_res_a["sha256"].as_str(), Some(sha_a.as_str()));

    let read_res_b = read_b
        .execute_sync(&json!({ "path": "src/lib.rs" }))
        .expect("Branch B file_read must succeed");
    assert_eq!(read_res_b["sha256"].as_str(), Some(sha_b.as_str()));

    // Verify zero-copy hardlink/reflink workdir materialization (.jj/scratch/branches/<branch_id>/work/)
    let workdir_a = sandbox_a
        .materialize_branch_workdir()
        .expect("materialize_branch_workdir must succeed for branch_a");
    assert!(workdir_a.ends_with(".jj/scratch/branches/branch_a/work"));
    let work_lib_a = fs::read_to_string(workdir_a.join("src/lib.rs"))
        .expect("read materialized workdir src/lib.rs");
    assert!(work_lib_a.contains("41"));
}

#[test]
fn test_second_edit_on_branch_a_requires_sha_a_and_rejects_sha_0_and_sha_b() {
    let tmp = tempfile::tempdir().expect("tempdir creation must succeed");
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).expect("create src dir must succeed");
    let lib_path = src_dir.join("lib.rs");
    let c0_content = "pub fn compute() -> u32 {\n    10\n}\n";
    fs::write(&lib_path, c0_content).expect("write base C0 src/lib.rs must succeed");
    let sha_0 = compute_sha256_hex(c0_content.as_bytes());

    let shared_ledger = FileAccessLedger::shared();
    let base_sandbox = FsSandbox::new(tmp.path())
        .expect("FsSandbox creation must succeed")
        .with_ledger(Arc::clone(&shared_ledger));

    let edit_a = EditFileTool::new(base_sandbox.for_branch("branch_a", "Coder A"));
    let edit_b = EditFileTool::new(base_sandbox.for_branch("branch_b", "Coder B"));

    let val_a = edit_a
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "10",
            "new_str": "20",
            "expected_sha256": sha_0,
        }))
        .expect("first edit on Branch A must succeed");
    let sha_a = serde_json::from_value::<EditReceipt>(val_a)
        .expect("parse EditReceipt A")
        .sha256;

    let val_b = edit_b
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "10",
            "new_str": "30",
            "expected_sha256": sha_0,
        }))
        .expect("first edit on Branch B must succeed");
    let sha_b = serde_json::from_value::<EditReceipt>(val_b)
        .expect("parse EditReceipt B")
        .sha256;

    // Second edit on Branch A with stale sha_0 MUST be rejected
    let err_sha0 = edit_a
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "20",
            "new_str": "21",
            "expected_sha256": sha_0,
        }))
        .expect_err("second edit on Branch A with sha_0 must be rejected");
    assert!(
        err_sha0.to_string().contains("Sha256Mismatch"),
        "expected Sha256Mismatch error, got: {err_sha0}"
    );

    // Second edit on Branch A with sibling sha_B MUST be rejected
    let err_sibling_sha = edit_a
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "20",
            "new_str": "21",
            "expected_sha256": sha_b,
        }))
        .expect_err("second edit on Branch A with sha_B must be rejected");
    assert!(
        err_sibling_sha.to_string().contains("Sha256Mismatch"),
        "expected Sha256Mismatch error, got: {err_sibling_sha}"
    );

    // Second edit on Branch A with sha_A MUST succeed
    let val_a2 = edit_a
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "20",
            "new_str": "21",
            "expected_sha256": sha_a,
        }))
        .expect("second edit on Branch A with expected_sha256: sha_A must succeed");
    let sha_a2 = serde_json::from_value::<EditReceipt>(val_a2)
        .expect("parse EditReceipt A2")
        .sha256;
    assert_ne!(sha_a2, sha_a);
}

#[test]
fn test_branch_overlay_vfs_and_gate_r_unpartitioned_ledger_failure() {
    // 1. Verify BranchOverlayVfs routes writes to .jj/scratch/branches/<branch_id>/ and falls back to C_0
    let base_vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
    base_vfs
        .write_file("/workspace/src/lib.rs", b"base_c0")
        .expect("write base file in C_0");
    base_vfs
        .write_file("/workspace/README.md", b"readme_c0")
        .expect("write base README in C_0");

    let overlay_a = BranchOverlayVfs::new(Arc::clone(&base_vfs), "branch_a");
    overlay_a
        .write_file("/workspace/src/lib.rs", b"branch_a_v1")
        .expect("write overlay file on branch_a");

    assert_eq!(
        overlay_a
            .read_file("/workspace/src/lib.rs")
            .expect("read modified file from branch_a overlay"),
        b"branch_a_v1"
    );
    assert_eq!(
        overlay_a
            .read_file("/workspace/README.md")
            .expect("fallback read unmodified file from C_0"),
        b"readme_c0"
    );
    assert_eq!(
        base_vfs
            .read_file("/workspace/src/lib.rs")
            .expect("base C_0 must remain untouched"),
        b"base_c0"
    );
    assert_eq!(
        base_vfs
            .read_file("/workspace/.jj/scratch/branches/branch_a/src/lib.rs")
            .expect("scratch spill file must exist in base VFS"),
        b"branch_a_v1"
    );

    // 2. Gate R Proof: Using an unpartitioned PathBuf key in FileAccessLedger MUST cause Branch B's edit to fail with Sha256Mismatch
    let tmp = tempfile::tempdir().expect("tempdir creation must succeed");
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).expect("create src dir");
    let lib_path = src_dir.join("lib.rs");
    let c0_content = "pub fn gate_r() -> u32 { 0 }\n";
    fs::write(&lib_path, c0_content).expect("write C0 src/lib.rs");
    let sha_0 = compute_sha256_hex(c0_content.as_bytes());

    let unpartitioned_ledger = FileAccessLedger::shared();
    unpartitioned_ledger.set_branch_partitioning(false);

    let base_sandbox = FsSandbox::new(tmp.path())
        .expect("create FsSandbox")
        .with_ledger(Arc::clone(&unpartitioned_ledger));
    let edit_a = EditFileTool::new(base_sandbox.for_branch("branch_a", "Branch A"));
    let edit_b = EditFileTool::new(base_sandbox.for_branch("branch_b", "Branch B"));

    let _ok_a = edit_a
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "0",
            "new_str": "1",
            "expected_sha256": sha_0,
        }))
        .expect("Branch A edit succeeds");

    let err_b = edit_b
        .execute_sync(&json!({
            "path": "src/lib.rs",
            "old_str": "0",
            "new_str": "2",
            "expected_sha256": sha_0,
        }))
        .expect_err(
            "Unpartitioned FileAccessLedger MUST cause Branch B edit to fail with Sha256Mismatch",
        );
    assert!(
        err_b.to_string().contains("Sha256Mismatch"),
        "Expected Sha256Mismatch when ledger is unpartitioned, got: {err_b}"
    );
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test suite for `L98.D.3`: Every mutation is one revert handle (§10.11).
//!
//! Asserts that:
//! 1. A 3-file `apply_patch` transaction yields exactly one revert handle spanning all three files.
//! 2. Reverting that handle via `sandbox.undo` restores all three files atomically.
//! 3. A rejected or failing patch yields zero revert handles and leaves files intact.
//! 4. A rejected no-op patch yields zero revert handles.
//! 5. A Python `open` write yields a valid revert handle that restores pre-write content on undo.
//! 6. Sequential mutations yield distinct revert handles unwound in LIFO order by `sandbox.undo`.
//! 7. Handle metadata exposes valid `/undo` hints and commit IDs.
#![cfg(test)]

use std::{error::Error, fs};

use flm_agent::{
    Permission, Policy,
    tool::Tool,
    tools::{ApplyPatchTool, EditReceipt, FileWriteTool, FsSandbox, PythonTool},
};
use serde_json::json;

const FILE_ONE: &str = "alpha.txt";
const FILE_TWO: &str = "beta.txt";
const FILE_THREE: &str = "gamma.txt";
const FILE_PYTHON: &str = "py_target.txt";
const FILE_CHAIN: &str = "chain.txt";

const CONTENT_ALPHA_INIT: &str = "alpha line 1\nalpha line 2\n";
const CONTENT_BETA_INIT: &str = "beta line 1\nbeta line 2\n";
const CONTENT_GAMMA_INIT: &str = "gamma line 1\ngamma line 2\n";

const CONTENT_ALPHA_PATCHED: &str = "alpha line 1\nalpha line 2 patched\n";
const CONTENT_BETA_PATCHED: &str = "beta line 1\nbeta line 2 patched\n";
const CONTENT_GAMMA_PATCHED: &str = "gamma line 1\ngamma line 2 patched\n";

const CONTENT_PYTHON_INIT: &str = "original python content\n";
const CONTENT_PYTHON_UPDATED: &str = "updated by python open write\n";

const CONTENT_CHAIN_V0: &str = "version 0\n";
const CONTENT_CHAIN_V1: &str = "version 1\n";
const CONTENT_CHAIN_V2: &str = "version 2\n";

const MULTI_FILE_PATCH: &str = concat!(
    "--- a/alpha.txt\n",
    "+++ b/alpha.txt\n",
    "@@ -1,2 +1,2 @@\n",
    " alpha line 1\n",
    "-alpha line 2\n",
    "+alpha line 2 patched\n",
    "--- a/beta.txt\n",
    "+++ b/beta.txt\n",
    "@@ -1,2 +1,2 @@\n",
    " beta line 1\n",
    "-beta line 2\n",
    "+beta line 2 patched\n",
    "--- a/gamma.txt\n",
    "+++ b/gamma.txt\n",
    "@@ -1,2 +1,2 @@\n",
    " gamma line 1\n",
    "-gamma line 2\n",
    "+gamma line 2 patched\n",
);

const FAILING_MULTI_FILE_PATCH: &str = concat!(
    "--- a/alpha.txt\n",
    "+++ b/alpha.txt\n",
    "@@ -1,2 +1,2 @@\n",
    " alpha line 1\n",
    "-alpha line 2\n",
    "+alpha line 2 patched\n",
    "--- a/beta.txt\n",
    "+++ b/beta.txt\n",
    "@@ -1,2 +1,2 @@\n",
    " NON_EXISTENT_CONTEXT_MISMATCH\n",
    "-beta line 2\n",
    "+beta line 2 patched\n",
);

const NO_OP_PATCH: &str = concat!(
    "--- a/alpha.txt\n",
    "+++ b/alpha.txt\n",
    "@@ -1,2 +1,2 @@\n",
    " alpha line 1\n",
    " alpha line 2\n",
);

#[test]
fn test_three_file_patch_yields_exactly_one_revert_handle_restoring_all_three()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let p1 = dir.path().join(FILE_ONE);
    let p2 = dir.path().join(FILE_TWO);
    let p3 = dir.path().join(FILE_THREE);

    fs::write(&p1, CONTENT_ALPHA_INIT)?;
    fs::write(&p2, CONTENT_BETA_INIT)?;
    fs::write(&p3, CONTENT_GAMMA_INIT)?;

    let sandbox = FsSandbox::new(dir.path())?.with_native_vcs()?;
    assert!(
        sandbox.vcs_engine().is_some(),
        "sandbox should attach VCS engine"
    );
    assert_eq!(sandbox.revert_handles().len(), 0);

    let patch_tool = ApplyPatchTool::new(sandbox.clone());
    let val = patch_tool.execute_sync(&json!({
        "patch": MULTI_FILE_PATCH,
    }))?;

    let receipt: EditReceipt = serde_json::from_value(val)?;
    assert_eq!(receipt.status, "applied");
    assert_eq!(receipt.files_modified, 3);

    let revert_handle = receipt
        .revert_handle
        .expect("revert_handle must be present on EditReceipt");
    assert_ne!(revert_handle.commit_id, "");
    assert_ne!(revert_handle.parent_commit_id, "");
    assert_eq!(
        revert_handle.undo_command_hint(),
        format!("/undo {}", revert_handle.commit_id)
    );

    // Verify exactly one revert handle recorded across all 3 files
    let handles = sandbox.revert_handles();
    assert_eq!(
        handles.len(),
        1,
        "exactly one revert handle must be recorded for 3-file patch"
    );
    assert_eq!(handles[0].commit_id, revert_handle.commit_id);

    // Verify files on disk were patched
    assert_eq!(fs::read_to_string(&p1)?, CONTENT_ALPHA_PATCHED);
    assert_eq!(fs::read_to_string(&p2)?, CONTENT_BETA_PATCHED);
    assert_eq!(fs::read_to_string(&p3)?, CONTENT_GAMMA_PATCHED);

    // Undo the transaction
    let undone = sandbox
        .undo()?
        .expect("undo should succeed and return handle");
    assert_eq!(undone.commit_id, revert_handle.commit_id);

    // Verify all 3 files are restored to initial state
    assert_eq!(fs::read_to_string(&p1)?, CONTENT_ALPHA_INIT);
    assert_eq!(fs::read_to_string(&p2)?, CONTENT_BETA_INIT);
    assert_eq!(fs::read_to_string(&p3)?, CONTENT_GAMMA_INIT);

    // Verify revert_handles stack is now empty
    assert_eq!(sandbox.revert_handles().len(), 0);
    Ok(())
}

#[test]
fn test_rejected_failing_patch_yields_no_revert_handle() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let p1 = dir.path().join(FILE_ONE);
    let p2 = dir.path().join(FILE_TWO);

    fs::write(&p1, CONTENT_ALPHA_INIT)?;
    fs::write(&p2, CONTENT_BETA_INIT)?;

    let sandbox = FsSandbox::new(dir.path())?.with_native_vcs()?;
    let patch_tool = ApplyPatchTool::new(sandbox.clone());

    let res = patch_tool.execute_sync(&json!({
        "patch": FAILING_MULTI_FILE_PATCH,
    }));
    assert!(res.is_err(), "mismatched hunk should cause patch to fail");

    // Zero revert handles recorded
    assert_eq!(
        sandbox.revert_handles().len(),
        0,
        "no revert handle on rejected patch"
    );

    // Files remain intact
    assert_eq!(fs::read_to_string(&p1)?, CONTENT_ALPHA_INIT);
    assert_eq!(fs::read_to_string(&p2)?, CONTENT_BETA_INIT);
    Ok(())
}

#[test]
fn test_rejected_no_op_patch_yields_no_revert_handle() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let p1 = dir.path().join(FILE_ONE);
    fs::write(&p1, CONTENT_ALPHA_INIT)?;

    let sandbox = FsSandbox::new(dir.path())?.with_native_vcs()?;
    let patch_tool = ApplyPatchTool::new(sandbox.clone());

    let res = patch_tool.execute_sync(&json!({
        "patch": NO_OP_PATCH,
    }));
    assert!(res.is_err(), "no-op patch must be rejected");

    assert_eq!(
        sandbox.revert_handles().len(),
        0,
        "no revert handle on no-op patch"
    );
    assert_eq!(fs::read_to_string(&p1)?, CONTENT_ALPHA_INIT);
    Ok(())
}

#[tokio::test]
async fn test_python_open_write_yields_revert_handle() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let py_path = dir.path().join(FILE_PYTHON);
    fs::write(&py_path, CONTENT_PYTHON_INIT)?;

    let sandbox = FsSandbox::new(dir.path())?.with_native_vcs()?;
    let mut policy = Policy::default_desktop();
    assert!(policy.auto_approve.insert(Permission::WriteLocal));

    let py_tool = PythonTool::new()
        .with_policy(policy)
        .with_sandbox(sandbox.clone());

    let code = format!(
        "with open(\"{FILE_PYTHON}\", \"w\", encoding=\"utf-8\") as f:\n    f.write({CONTENT_PYTHON_UPDATED:?})\n"
    );

    let res = py_tool.execute(&json!({ "code": code })).await;
    assert!(res.is_ok(), "python execution failed: {res:?}");

    // Disk should have new content
    assert_eq!(fs::read_to_string(&py_path)?, CONTENT_PYTHON_UPDATED);

    // Exactly one revert handle produced
    let handles = sandbox.revert_handles();
    assert_eq!(
        handles.len(),
        1,
        "python open() write must produce exactly one revert handle"
    );

    // Undoing restores original content
    let undone = sandbox.undo()?.expect("undo must return handle");
    assert_eq!(undone.commit_id, handles[0].commit_id);
    assert_eq!(fs::read_to_string(&py_path)?, CONTENT_PYTHON_INIT);

    Ok(())
}

#[test]
fn test_sequential_undo_multi_mutation_lifo() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_CHAIN);
    fs::write(&path, CONTENT_CHAIN_V0)?;

    let sandbox = FsSandbox::new(dir.path())?.with_native_vcs()?;
    let read_tool = flm_agent::tools::FileReadTool::new(sandbox.clone());
    let read_val = read_tool.execute_sync(&json!({ "path": FILE_CHAIN }))?;
    let content_read = read_val["content"]
        .as_str()
        .expect("file_read content string");
    assert_eq!(content_read, CONTENT_CHAIN_V0);

    let write_tool = FileWriteTool::new(sandbox.clone());

    // Mutation 1
    let r1 = write_tool.execute_sync(&json!({
        "path": FILE_CHAIN,
        "content": CONTENT_CHAIN_V1,
        "overwrite": true,
    }))?;
    let rec1: EditReceipt = serde_json::from_value(r1)?;
    assert!(rec1.revert_handle.is_some());

    // Mutation 2
    let r2 = write_tool.execute_sync(&json!({
        "path": FILE_CHAIN,
        "content": CONTENT_CHAIN_V2,
        "overwrite": true,
    }))?;
    let rec2: EditReceipt = serde_json::from_value(r2)?;
    assert!(rec2.revert_handle.is_some());

    assert_eq!(sandbox.revert_handles().len(), 2);
    assert_eq!(fs::read_to_string(&path)?, CONTENT_CHAIN_V2);

    // Undo 2 -> restores V1
    let undone2 = sandbox.undo()?.expect("undo 2");
    let h2 = rec2.revert_handle.expect("rec2 revert handle");
    assert_eq!(undone2.commit_id, h2.commit_id);
    assert_eq!(fs::read_to_string(&path)?, CONTENT_CHAIN_V1);
    assert_eq!(sandbox.revert_handles().len(), 1);

    // Undo 1 -> restores V0
    let undone1 = sandbox.undo()?.expect("undo 1");
    let h1 = rec1.revert_handle.expect("rec1 revert handle");
    assert_eq!(undone1.commit_id, h1.commit_id);
    assert_eq!(fs::read_to_string(&path)?, CONTENT_CHAIN_V0);
    assert_eq!(sandbox.revert_handles().len(), 0);

    // Undo empty -> None
    let undone0 = sandbox.undo()?;
    assert!(undone0.is_none());

    Ok(())
}

/// Memory footprint: uses small temporary files (< 1 KiB) and in-process sandbox (< 50 MB peak RSS,
/// strictly below the 1 GB `HARD_CEILING_BYTES` budget).
#[tokio::test]
async fn test_rejected_write_and_rejected_python_open_yield_zero_revert_handles()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let target = dir.path().join(FILE_ONE);
    fs::write(&target, CONTENT_ALPHA_INIT)?;

    let sandbox = FsSandbox::new(dir.path())?.with_native_vcs()?;
    let write_tool = FileWriteTool::new(sandbox.clone());

    // Rejected file_write (overwrite=false on existing file)
    let rejected_write = write_tool.execute_sync(&json!({
        "path": FILE_ONE,
        "content": CONTENT_ALPHA_PATCHED,
        "overwrite": false,
    }));
    assert!(
        rejected_write.is_err(),
        "overwrite=false on existing file must be rejected"
    );
    assert_eq!(
        sandbox.revert_handles().len(),
        0,
        "rejected file_write must yield 0 revert handles"
    );
    assert_eq!(fs::read_to_string(&target)?, CONTENT_ALPHA_INIT);

    // Rejected Python open write targeting protected config (.ferrislm/agent.toml)
    let mut policy = Policy::default_desktop();
    assert!(policy.auto_approve.insert(Permission::WriteLocal));
    let py_tool = PythonTool::new()
        .with_policy(policy)
        .with_sandbox(sandbox.clone());

    let bad_code = "with open(\".ferrislm/agent.toml\", \"w\", encoding=\"utf-8\") as f:\n    f.write(\"tamper = true\\n\")\n";
    let rejected_py = py_tool.execute(&json!({ "code": bad_code })).await;
    assert!(
        rejected_py.is_err(),
        "python open() write to .ferrislm/agent.toml must be rejected"
    );
    assert_eq!(
        sandbox.revert_handles().len(),
        0,
        "rejected python open() write must yield 0 revert handles"
    );

    Ok(())
}

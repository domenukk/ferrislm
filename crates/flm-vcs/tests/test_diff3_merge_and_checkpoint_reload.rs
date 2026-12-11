// verification-level: V5
//! Integration tests for `three_way_merge_lines` LCS/diff3 alignment and
//! `WorkspaceCheckpointStore::new` startup disk reload (`L85.C.3`).
#![cfg(test)]

use std::fmt::Write as _;

use flm_vcs::{
    VcsError, WorkspaceCheckpointStore, WorkspaceContainmentSandbox, three_way_merge_lines,
};

#[test]
fn test_three_way_merge_lines_clean_3_line_insert_at_line_1_with_edit_at_line_20() {
    let mut base = String::new();
    for idx in 1..=20 {
        writeln!(base, "line {idx}").expect("write line");
    }

    // Branch A inserts 3 lines at line 1 (top of file)
    let mut branch_a = String::from(
        "header_insert_1
header_insert_2
header_insert_3
",
    );
    branch_a.push_str(&base);

    // Branch B edits line 20 (bottom of file)
    let mut branch_b = String::new();
    for idx in 1..=19 {
        writeln!(branch_b, "line {idx}").expect("write line");
    }
    branch_b.push_str(
        "line 20 modified in branch B
",
    );

    let (merged, conflicts) = three_way_merge_lines("src/lib.rs", &base, &branch_a, &branch_b);
    assert!(
        conflicts.is_empty(),
        "expected 0 conflicts when merging top insertion with bottom edit, got: {conflicts:?}"
    );

    let merged_lines: Vec<&str> = merged.lines().collect();
    assert_eq!(merged_lines.len(), 23);
    assert_eq!(merged_lines[0], "header_insert_1");
    assert_eq!(merged_lines[1], "header_insert_2");
    assert_eq!(merged_lines[2], "header_insert_3");
    assert_eq!(merged_lines[3], "line 1");
    assert_eq!(merged_lines[21], "line 19");
    assert_eq!(merged_lines[22], "line 20 modified in branch B");
}

#[test]
fn test_workspace_checkpoint_store_reloads_from_disk_and_restores_workdir() -> Result<(), VcsError>
{
    let store_dir = tempfile::tempdir().expect("create store tempdir");
    let workdir = tempfile::tempdir().expect("create workdir tempdir");

    let src_dir = workdir.path().join("src");
    std::fs::create_dir_all(&src_dir).expect("create src dir");
    let file_a = src_dir.join("main.rs");
    std::fs::write(
        &file_a,
        b"fn main() { println!(\"original\"); }
",
    )
    .expect("write main.rs");

    let ckpt_id = {
        let mut initial_store =
            WorkspaceCheckpointStore::new(Some(store_dir.path().to_path_buf()), false);
        initial_store.capture_turn_checkpoint("conv_reload_1", "turn_node_1", workdir.path())?
    };

    // Mutate workspace files and create an untracked file
    std::fs::write(
        &file_a,
        b"fn main() { panic!(\"corrupted\"); }
",
    )
    .expect("mutate main.rs");
    let untracked = workdir.path().join("untracked_temp.txt");
    std::fs::write(&untracked, b"ephemeral junk").expect("write untracked");

    // Simulate process restart: construct a fresh WorkspaceCheckpointStore from store_dir
    let reloaded_store = WorkspaceCheckpointStore::new(Some(store_dir.path().to_path_buf()), false);
    assert!(
        reloaded_store.get_checkpoint(&ckpt_id).is_some(),
        "reloaded store must contain persisted checkpoint in by_id"
    );
    assert!(
        reloaded_store.checkpoints.contains_key(&ckpt_id),
        "reloaded store must populate self.checkpoints"
    );
    assert_eq!(
        reloaded_store.by_turn.get("turn_node_1"),
        Some(&ckpt_id),
        "reloaded store must populate self.by_turn"
    );
    assert_eq!(
        reloaded_store
            .conversation_checkpoints("conv_reload_1")
            .len(),
        1
    );

    let affected = reloaded_store.restore_checkpoint(&ckpt_id, workdir.path())?;
    assert!(affected.contains(&"src/main.rs".to_owned()));
    assert!(affected.contains(&"untracked_temp.txt".to_owned()));
    assert!(
        !untracked.exists(),
        "untracked file must be removed on restore"
    );
    let restored_bytes = std::fs::read(&file_a).expect("read restored main.rs");
    assert_eq!(
        restored_bytes,
        b"fn main() { println!(\"original\"); }
"
    );

    // Verify WorkspaceContainmentSandbox rejects "/" unless explicitly configured
    let default_root_sb = WorkspaceContainmentSandbox::new("/", "turn_1");
    assert!(
        default_root_sb
            .verify_write_path("/workspace", "/etc/passwd")
            .is_err(),
        "sandbox initialized with '/' must reject arbitrary root writes unless explicitly configured"
    );

    Ok(())
}

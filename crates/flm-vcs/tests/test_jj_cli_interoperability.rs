// verification-level: V5
//! Jujutsu CLI and Colocated Native Git interoperability tests (`L71.C.1`).
#![cfg(test)]

use std::{
    path::Path,
    process::Command,
    sync::{Arc, Mutex},
};

use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, execute_pipeline};
use flm_vcs::{
    CommitNode, JJ_GIT_TARGET_DEFAULT, JJ_OP_HEADS_DIR_SUBPATH, JJ_OP_STORE_OPERATIONS_DIR_SUBPATH,
    JJ_STORE_COMMITS_DIR_SUBPATH, JJ_STORE_GIT_TARGET_SUBPATH, JJ_STORE_TREES_DIR_SUBPATH,
    JJ_STORE_TYPE_GIT, JJ_STORE_TYPE_SIMPLE, JJ_STORE_TYPE_SUBPATH,
    JJ_WORKING_COPY_CHECKOUT_SUBPATH, JjVcsBoxCommandHandler, JjWorkspaceEngine,
    MerkleTreeSnapshot, OperationRecord,
};

const INITIAL_COMMIT_MSG: &str = "initial workspace snapshot";
const POST_TOOL_COMMIT_MSG: &str = "post-tool working copy snapshot";
const AGENT_CODE_SAMPLE: &[u8] = b"pub fn solve() -> u32 {\n    42\n}\n";
const README_SAMPLE: &[u8] = b"# FerrisLM Virtual Workspace\n";

#[test]
fn test_native_colocated_jj_and_git_store_layout_and_git_cli()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let host_path = temp_dir.path();
    let host_path_str = host_path.to_str().ok_or("non-utf8 path")?;

    let mut engine = JjWorkspaceEngine::new_native_colocated(host_path_str, "/")?;
    let vfs = engine.vfs().clone();

    // 1. Validate Jujutsu store type and git target
    let type_content = vfs.read_file(&format!("/{JJ_STORE_TYPE_SUBPATH}"))?;
    assert_eq!(
        std::str::from_utf8(&type_content)?,
        format!("{JJ_STORE_TYPE_GIT}\n")
    );

    let target_content = vfs.read_file(&format!("/{JJ_STORE_GIT_TARGET_SUBPATH}"))?;
    assert_eq!(
        std::str::from_utf8(&target_content)?,
        format!("{JJ_GIT_TARGET_DEFAULT}\n")
    );

    // 2. Validate initial checkout and commit records in Jujutsu store
    let checkout_content = vfs.read_file(&format!("/{JJ_WORKING_COPY_CHECKOUT_SUBPATH}"))?;
    let checkout_cid = std::str::from_utf8(&checkout_content)?.trim();
    assert_eq!(checkout_cid, engine.jj_commit_id().as_str());

    let commit_record_path = format!("/{JJ_STORE_COMMITS_DIR_SUBPATH}/{checkout_cid}");
    let commit_bytes = vfs.read_file(&commit_record_path)?;
    let initial_node: CommitNode = serde_json::from_slice(&commit_bytes)?;
    assert_eq!(initial_node.description, INITIAL_COMMIT_MSG);

    let tree_record_path = format!(
        "/{JJ_STORE_TREES_DIR_SUBPATH}/{}",
        initial_node.tree.tree_digest
    );
    let tree_bytes = vfs.read_file(&tree_record_path)?;
    let initial_tree: MerkleTreeSnapshot = serde_json::from_slice(&tree_bytes)?;
    assert_eq!(initial_tree.tree_digest, initial_node.tree.tree_digest);

    let op_record_path = format!(
        "/{JJ_OP_STORE_OPERATIONS_DIR_SUBPATH}/{}",
        engine.current_operation_id().as_str()
    );
    let op_bytes = vfs.read_file(&op_record_path)?;
    let initial_op: OperationRecord = serde_json::from_slice(&op_bytes)?;
    assert_eq!(initial_op.wc_commit_id, *engine.jj_commit_id());

    let head_path = format!(
        "/{JJ_OP_HEADS_DIR_SUBPATH}/{}",
        engine.current_operation_id().as_str()
    );
    assert!(vfs.exists(&head_path));

    // 3. Validate colocated .git repository initialization & info/exclude
    let git_dir = host_path.join(".git");
    assert!(git_dir.is_dir());
    let exclude_path = git_dir.join("info").join("exclude");
    let exclude_content = std::fs::read_to_string(&exclude_path)?;
    assert!(exclude_content.contains(".jj/"));

    // 4. Mutate workspace files and commit turn
    let guard = engine.begin_tool_step()?;
    vfs.write_file("/src/agent.rs", AGENT_CODE_SAMPLE)?;
    let diff = engine.finish_tool_step(&guard)?;
    let new_commit_id = diff.commit_after;

    // Verify updated Jujutsu checkout pointer and new commit record
    let updated_checkout = vfs.read_file(&format!("/{JJ_WORKING_COPY_CHECKOUT_SUBPATH}"))?;
    assert_eq!(
        std::str::from_utf8(&updated_checkout)?.trim(),
        new_commit_id.as_str()
    );

    let new_commit_path = format!("/{JJ_STORE_COMMITS_DIR_SUBPATH}/{}", new_commit_id.as_str());
    assert!(vfs.exists(&new_commit_path));

    let new_op_path = format!(
        "/{JJ_OP_STORE_OPERATIONS_DIR_SUBPATH}/{}",
        engine.current_operation_id().as_str()
    );
    assert!(vfs.exists(&new_op_path));

    // 5. Interoperability with native git CLI
    let git_log = Command::new("git")
        .args(["log", "-n", "2", "--pretty=medium"])
        .current_dir(host_path)
        .output()?;
    assert!(git_log.status.success());
    let log_str = String::from_utf8_lossy(&git_log.stdout);
    assert!(log_str.contains(POST_TOOL_COMMIT_MSG));
    assert!(log_str.contains("Change-Id:"));

    let git_diff = Command::new("git")
        .args(["diff", "HEAD~1", "HEAD"])
        .current_dir(host_path)
        .output()?;
    assert!(git_diff.status.success());
    let diff_str = String::from_utf8_lossy(&git_diff.stdout);
    assert!(diff_str.contains("+pub fn solve() -> u32 {"));

    // 6. Verify git fsck, in-process `jj` CLI (`JjVcsBoxCommandHandler`), and host `jj` interop
    let git_fsck = Command::new("git")
        .args(["fsck", "--full"])
        .current_dir(host_path)
        .output()?;
    assert!(
        git_fsck.status.success(),
        "git fsck --full failed: {}",
        String::from_utf8_lossy(&git_fsck.stderr)
    );

    let shared_engine = Arc::new(Mutex::new(engine));
    let mut box_env = BoxEnv::new("/").with_external_handler(Arc::new(
        JjVcsBoxCommandHandler::new(Arc::clone(&shared_engine)),
    ));
    let box_jj_status = execute_pipeline("jj status", vfs.as_ref(), &mut box_env)?;
    assert!(box_jj_status.is_success());
    let box_jj_log = execute_pipeline("jj log", vfs.as_ref(), &mut box_env)?;
    assert!(box_jj_log.is_success());
    assert!(box_jj_log.stdout.contains(POST_TOOL_COMMIT_MSG));

    validate_jj_cli_if_installed(host_path)?;

    Ok(())
}

#[test]
fn test_virtual_box_vfs_jj_store_layout() -> Result<(), Box<dyn std::error::Error>> {
    let vfs = Arc::new(InMemoryBoxVfs::new("/workspace"));
    let mut engine = JjWorkspaceEngine::new_box_vfs(vfs.clone(), "/workspace")?;

    // 1. Validate Jujutsu store type is "simple" and git_target does not exist
    let type_content = vfs.read_file(&format!("/workspace/{JJ_STORE_TYPE_SUBPATH}"))?;
    assert_eq!(
        std::str::from_utf8(&type_content)?,
        format!("{JJ_STORE_TYPE_SIMPLE}\n")
    );
    assert!(!vfs.exists(&format!("/workspace/{JJ_STORE_GIT_TARGET_SUBPATH}")));

    // 2. Validate initial checkout and commit records
    let checkout_content =
        vfs.read_file(&format!("/workspace/{JJ_WORKING_COPY_CHECKOUT_SUBPATH}"))?;
    let checkout_cid = std::str::from_utf8(&checkout_content)?.trim();
    assert_eq!(checkout_cid, engine.jj_commit_id().as_str());

    let commit_record_path = format!("/workspace/{JJ_STORE_COMMITS_DIR_SUBPATH}/{checkout_cid}");
    let commit_bytes = vfs.read_file(&commit_record_path)?;
    let initial_node: CommitNode = serde_json::from_slice(&commit_bytes)?;
    assert_eq!(initial_node.description, INITIAL_COMMIT_MSG);

    let tree_record_path = format!(
        "/workspace/{JJ_STORE_TREES_DIR_SUBPATH}/{}",
        initial_node.tree.tree_digest
    );
    assert!(vfs.exists(&tree_record_path));

    let op_record_path = format!(
        "/workspace/{JJ_OP_STORE_OPERATIONS_DIR_SUBPATH}/{}",
        engine.current_operation_id().as_str()
    );
    assert!(vfs.exists(&op_record_path));

    let op_head_path = format!(
        "/workspace/{JJ_OP_HEADS_DIR_SUBPATH}/{}",
        engine.current_operation_id().as_str()
    );
    assert!(vfs.exists(&op_head_path));

    // 3. Mutate virtual workspace and finish tool step
    let guard = engine.begin_tool_step()?;
    vfs.write_file("/workspace/README.md", README_SAMPLE)?;
    let diff = engine.finish_tool_step(&guard)?;
    let second_commit_id = diff.commit_after;

    // 4. Verify updated state persisted in virtual VFS
    let updated_checkout =
        vfs.read_file(&format!("/workspace/{JJ_WORKING_COPY_CHECKOUT_SUBPATH}"))?;
    assert_eq!(
        std::str::from_utf8(&updated_checkout)?.trim(),
        second_commit_id.as_str()
    );

    let second_commit_path = format!(
        "/workspace/{JJ_STORE_COMMITS_DIR_SUBPATH}/{}",
        second_commit_id.as_str()
    );
    assert!(vfs.exists(&second_commit_path));

    let second_op_path = format!(
        "/workspace/{JJ_OP_STORE_OPERATIONS_DIR_SUBPATH}/{}",
        engine.current_operation_id().as_str()
    );
    assert!(vfs.exists(&second_op_path));

    let second_op_head = format!(
        "/workspace/{JJ_OP_HEADS_DIR_SUBPATH}/{}",
        engine.current_operation_id().as_str()
    );
    assert!(vfs.exists(&second_op_head));

    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry_res in std::fs::read_dir(src)? {
        let entry = entry_res?;
        let file_type = entry.file_type()?;
        let target = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_recursive(&entry.path(), &target)?;
        } else if file_type.is_file() {
            let expected_len = entry.metadata()?.len();
            let copied_bytes = std::fs::copy(entry.path(), &target)?;
            assert_eq!(copied_bytes, expected_len);
        }
    }
    Ok(())
}

fn verify_jj_colocated_import(host_path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    // `host_path/.jj` stores flm-vcs's cross-platform JSON store (`wasm32`/iOS/Desktop),
    // while `host_path/.git` stores standard Git objects/refs with `Change-Id:` trailers.
    // Stage `host_path/.git` + working tree into an isolated directory so host `jj`
    // (`jj git init --colocate .`) imports the pure-Rust Git history without colliding on `.jj/`.
    let jj_verify_dir = tempfile::tempdir()?;
    copy_dir_recursive(&host_path.join(".git"), &jj_verify_dir.path().join(".git"))?;
    copy_dir_recursive(&host_path.join("src"), &jj_verify_dir.path().join("src"))?;

    let jj_init = Command::new("jj")
        .args(["git", "init", "--colocate", "."])
        .current_dir(jj_verify_dir.path())
        .output()?;
    assert!(
        jj_init.status.success(),
        "host `jj git init --colocate .` failed on pure-Rust `.git`: {}",
        String::from_utf8_lossy(&jj_init.stderr)
    );

    let jj_status = Command::new("jj")
        .arg("status")
        .current_dir(jj_verify_dir.path())
        .output()?;
    assert!(
        jj_status.status.success(),
        "host `jj status` failed after colocated import: {}",
        String::from_utf8_lossy(&jj_status.stderr)
    );

    let jj_log = Command::new("jj")
        .args(["log", "--no-graph", "-r", "main", "-T", "description"])
        .current_dir(jj_verify_dir.path())
        .output()?;
    assert!(
        jj_log.status.success(),
        "host `jj log -r main` failed: {}",
        String::from_utf8_lossy(&jj_log.stderr)
    );
    let jj_log_stdout = String::from_utf8_lossy(&jj_log.stdout);
    assert!(
        jj_log_stdout.contains(POST_TOOL_COMMIT_MSG),
        "host `jj log -r main` did not import pure-Rust commit description: {jj_log_stdout}"
    );
    Ok(())
}

fn verify_jj_git_clone(host_path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let clone_tmp = tempfile::tempdir()?;
    let clone_dst = clone_tmp.path().join("jj_imported");
    let jj_clone = Command::new("jj")
        .arg("git")
        .arg("clone")
        .arg(host_path)
        .arg(&clone_dst)
        .output()?;
    assert!(
        jj_clone.status.success(),
        "native jj git clone failed: {}",
        String::from_utf8_lossy(&jj_clone.stderr)
    );

    let jj_status = Command::new("jj")
        .arg("status")
        .current_dir(&clone_dst)
        .output()?;
    assert!(
        jj_status.status.success(),
        "native jj status failed: {}",
        String::from_utf8_lossy(&jj_status.stderr)
    );

    let jj_log = Command::new("jj")
        .args([
            "log",
            "-r",
            "all()",
            "--no-graph",
            "-T",
            "description ++ \"\\n\"",
        ])
        .current_dir(&clone_dst)
        .output()?;
    assert!(
        jj_log.status.success(),
        "native jj log failed: {}",
        String::from_utf8_lossy(&jj_log.stderr)
    );
    let jj_log_str = String::from_utf8_lossy(&jj_log.stdout);
    assert!(jj_log_str.contains(POST_TOOL_COMMIT_MSG));
    assert!(jj_log_str.contains("Change-Id:"));

    let jj_diff = Command::new("jj")
        .args(["diff", "-r", "@-", "--git"])
        .current_dir(&clone_dst)
        .output()?;
    assert!(
        jj_diff.status.success(),
        "native jj diff failed: {}",
        String::from_utf8_lossy(&jj_diff.stderr)
    );
    let jj_diff_str = String::from_utf8_lossy(&jj_diff.stdout);
    assert!(jj_diff_str.contains("+pub fn solve() -> u32 {"));
    Ok(())
}

fn validate_jj_cli_if_installed(host_path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    match Command::new("jj").arg("--version").output() {
        Ok(version_out) if version_out.status.success() => {
            verify_jj_colocated_import(host_path)?;
            verify_jj_git_clone(host_path)?;
        }
        Ok(_non_zero) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    Ok(())
}

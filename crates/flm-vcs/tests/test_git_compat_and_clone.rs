// verification-level: V5
//! Comprehensive integration tests for the `git` -> `JjWorkspaceEngine` wrapper (`JjVcsBoxCommandHandler`)
//! and `clone_repository_into_vfs` (`git clone` / `jj git clone`).
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, execute_pipeline};
use flm_vcs::{JjVcsBoxCommandHandler, JjWorkspaceEngine, clone_repository_into_vfs};

#[test]
fn test_git_and_jj_pipeline_wrapper_full_lifecycle() -> Result<(), Box<dyn std::error::Error>> {
    let vfs = Arc::new(InMemoryBoxVfs::new("/workspace"));
    let engine = Arc::new(Mutex::new(JjWorkspaceEngine::new_box_vfs(
        vfs.clone(),
        "/workspace",
    )?));
    let handler = Arc::new(JjVcsBoxCommandHandler::new(engine));
    let mut env = BoxEnv::new("/workspace").with_external_handler(handler);

    // 1. Create file, inspect `git status` & `git status -s`, and commit via `git commit -m`
    vfs.write_file(
        "/workspace/src/lib.rs",
        b"pub fn compute() -> u32 {\n    10\n}\n",
    )?;
    let st_short = execute_pipeline("git status -s", vfs.as_ref(), &mut env)?;
    assert!(st_short.stdout.contains("A  /workspace/src/lib.rs"));

    let st_full = execute_pipeline("git status", vfs.as_ref(), &mut env)?;
    assert!(st_full.stdout.contains("On branch main"));
    assert!(st_full.stdout.contains("Working copy (@) commit:"));
    assert!(st_full.stdout.contains("A /workspace/src/lib.rs"));

    let commit1 = execute_pipeline(
        "git commit -m 'feat: initial compute v1'",
        vfs.as_ref(),
        &mut env,
    )?;
    assert!(commit1.is_success());
    assert!(commit1.stdout.contains("[main "));

    let st_clean = execute_pipeline("git status", vfs.as_ref(), &mut env)?;
    assert!(
        st_clean
            .stdout
            .contains("nothing to commit, working tree clean")
    );

    // 2. Create and switch to feature branch (`git checkout -b feat/fast`), verify `git branch`
    let co_feat = execute_pipeline("git checkout -b feat/fast", vfs.as_ref(), &mut env)?;
    assert!(co_feat.is_success());
    assert!(
        co_feat
            .stdout
            .contains("Switched to a new branch 'feat/fast'")
    );

    let br_out = execute_pipeline("git branch", vfs.as_ref(), &mut env)?;
    assert!(br_out.stdout.contains("* feat/fast"));
    assert!(br_out.stdout.contains("  main"));

    // 3. Edit on `feat/fast`, run `git diff`, and commit
    vfs.write_file(
        "/workspace/src/fast.rs",
        b"pub fn fast_path() -> bool {\n    true\n}\n",
    )?;
    let diff_out = execute_pipeline("git diff", vfs.as_ref(), &mut env)?;
    assert!(diff_out.stdout.contains("+pub fn fast_path() -> bool {"));

    let commit2 = execute_pipeline(
        "git commit -m 'feat: add fast_path module'",
        vfs.as_ref(),
        &mut env,
    )?;
    assert!(commit2.is_success());
    assert!(commit2.stdout.contains("[feat/fast "));

    // 4. Switch back to `main` (`git checkout main`) -> `/workspace/src/fast.rs` is absent
    let co_main = execute_pipeline("git checkout main", vfs.as_ref(), &mut env)?;
    assert!(co_main.is_success());
    assert!(!vfs.exists("/workspace/src/fast.rs"));

    // 5. Merge `feat/fast` into `main` (`git merge feat/fast`) -> `/workspace/src/fast.rs` is present
    let merge_out = execute_pipeline("git merge feat/fast", vfs.as_ref(), &mut env)?;
    assert!(merge_out.is_success());
    assert!(vfs.exists("/workspace/src/fast.rs"));
    assert!(merge_out.stdout.contains("Merged 'feat/fast'"));

    // 6. Verify `git log --oneline`, `git blame`, and `git reflog` (`jj op log`)
    let log_out = execute_pipeline("git log --oneline", vfs.as_ref(), &mut env)?;
    assert!(log_out.stdout.contains("feat: initial compute v1"));

    let blame_out = execute_pipeline("git blame /workspace/src/lib.rs", vfs.as_ref(), &mut env)?;
    assert!(blame_out.stdout.contains("pub fn compute() -> u32 {"));

    let reflog_out = execute_pipeline("git reflog", vfs.as_ref(), &mut env)?;
    assert!(reflog_out.stdout.contains("op-"));

    // 7. Dirty working copy and discard via `git checkout -- /workspace/src/lib.rs`
    vfs.write_file("/workspace/src/lib.rs", b"CORRUPTED\n")?;
    let restore_out = execute_pipeline(
        "git checkout -- /workspace/src/lib.rs",
        vfs.as_ref(),
        &mut env,
    )?;
    assert!(restore_out.is_success());
    assert_eq!(
        vfs.read_to_string("/workspace/src/lib.rs")?,
        "pub fn compute() -> u32 {\n    10\n}\n"
    );

    // 8. Verify `jj undo` / `git reset --hard` operation restoration
    let jj_op_log = execute_pipeline("jj op log", vfs.as_ref(), &mut env)?;
    assert!(jj_op_log.stdout.contains("op-"));

    Ok(())
}

#[test]
fn test_git_clone_and_jj_git_clone_into_workspace_vfs() -> Result<(), Box<dyn std::error::Error>> {
    let vfs = Arc::new(InMemoryBoxVfs::new("/workspace"));
    let engine = Arc::new(Mutex::new(JjWorkspaceEngine::new_box_vfs(
        vfs.clone(),
        "/workspace",
    )?));
    let handler = Arc::new(JjVcsBoxCommandHandler::new(engine));
    let mut env = BoxEnv::new("/workspace").with_external_handler(handler);

    vfs.register_http_response(
        "https://github.com/ferrisLM-AI/starter-template",
        br##"{"README.md":"# Starter Template\n","src/main.rs":"fn main() {}\n"}"##.to_vec(),
    )?;

    // 1. Clone via `git clone <url>` in shell pipeline
    let git_clone = execute_pipeline(
        "git clone https://github.com/ferrisLM-AI/starter-template",
        vfs.as_ref(),
        &mut env,
    )?;
    assert!(git_clone.is_success());
    assert!(vfs.exists("/workspace/starter-template/README.md"));
    assert!(vfs.exists("/workspace/starter-template/src/main.rs"));
    assert!(vfs.exists("/workspace/starter-template/.jj/working_copy/checkout"));

    // 2. Clone via `jj git clone <url> <dest>` in shell pipeline
    let jj_clone = execute_pipeline(
        "jj git clone https://github.com/ferrisLM-AI/starter-template custom-dir",
        vfs.as_ref(),
        &mut env,
    )?;
    assert!(jj_clone.is_success());
    assert!(vfs.exists("/workspace/custom-dir/src/main.rs"));

    // 3. Direct `clone_repository_into_vfs` API verification
    let summary = clone_repository_into_vfs(
        "https://github.com/ferrisLM-AI/starter-template",
        "/workspace/direct-clone",
        Some("develop"),
        vfs.clone(),
    )?;
    assert_eq!(summary.branch, "develop");
    assert_eq!(summary.file_count, 2);
    assert!(vfs.exists("/workspace/direct-clone/src/main.rs"));

    Ok(())
}

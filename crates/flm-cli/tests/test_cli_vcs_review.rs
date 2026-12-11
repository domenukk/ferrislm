// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `flm diff` and `flm revert` with `JjWorkspaceEngine`.
#![cfg(test)]

use std::{error::Error, fs, path::Path};

use flm_agent::{FileReadTool, FileWriteTool, FsSandbox, Tool};
use flm_cli::cmd::{run_changes_in_dir, run_diff_in_dir, run_revert_in_dir, run_review_in_dir};
use serde_json::json;

const FILE_HELLO_RS: &str = "src/hello.rs";
const FILE_NEW_RS: &str = "src/new_file.rs";
const FILE_ANOTHER_RS: &str = "src/another.rs";
const INITIAL_HELLO_CONTENT: &str = "fn main() {\n    println!(\"hello\");\n}\n";
const MUTATED_HELLO_CONTENT: &str = "fn main() {\n    println!(\"greetings from flm!\");\n}\n";
const SECOND_HELLO_CONTENT: &str = "fn main() {\n    println!(\"second edit\");\n}\n";
const NEW_FILE_CONTENT: &str = "pub fn answer() -> u32 { 42 }\n";
const ANOTHER_FILE_CONTENT: &str = "pub const VALUE: i32 = 100;\n";
const TURN_HEAD: &str = "HEAD";
const VERDICT_APPROVE: &str = "approve";
const COMMENT_APPROVE: &str = "looks good";
const DIFF_SNIPPET_ORIGINAL: &str = "-    println!(\"hello\");";
const DIFF_SNIPPET_MUTATED: &str = "+    println!(\"greetings from flm!\");";

#[tokio::test]
async fn test_vcs_review_diff_revert_and_restore_mutated_files() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempfile::tempdir()?;
    let workdir = temp_dir.path();

    // 1. Set up initial file in workspace
    let src_dir = workdir.join("src");
    fs::create_dir_all(&src_dir)?;
    let hello_path = workdir.join(FILE_HELLO_RS);
    fs::write(&hello_path, INITIAL_HELLO_CONTENT)?;

    // 2. Initialize sandbox with native JjWorkspaceEngine
    let sandbox = FsSandbox::new(workdir)?.with_native_vcs()?;
    assert!(
        sandbox.vcs_engine().is_some(),
        "sandbox must have attached JjWorkspaceEngine"
    );

    // 3. Mutate hello.rs via FileWriteTool (first tool step)
    let read_tool = FileReadTool::new(sandbox.clone());
    read_tool.execute_sync(&json!({
        "path": FILE_HELLO_RS
    }))?;
    let write_tool = FileWriteTool::new(sandbox.clone());
    let write_res1 = write_tool.execute_sync(&json!({
        "path": FILE_HELLO_RS,
        "content": MUTATED_HELLO_CONTENT,
        "overwrite": true,
        "append": false
    }))?;
    assert!(
        write_res1.to_string().contains("written"),
        "file_write must succeed"
    );
    assert_eq!(fs::read_to_string(&hello_path)?, MUTATED_HELLO_CONTENT);

    let hello_commit_id = {
        let vcs_arc = sandbox
            .vcs_engine()
            .ok_or("missing vcs engine on sandbox")?;
        let engine = vcs_arc.lock().map_err(|e| format!("lock poisoned: {e}"))?;
        engine.jj_commit_id().as_str().to_owned()
    };

    // 4. Test flm diff for hello mutation commit
    let diff_output1 = run_diff_in_dir(&hello_commit_id, workdir)?;
    assert!(
        diff_output1.contains(DIFF_SNIPPET_ORIGINAL),
        "diff must show removed initial line"
    );
    assert!(
        diff_output1.contains(DIFF_SNIPPET_MUTATED),
        "diff must show added mutated line"
    );

    // 5. Create new_file.rs via FileWriteTool (second tool step)
    let write_res2 = write_tool.execute_sync(&json!({
        "path": FILE_NEW_RS,
        "content": NEW_FILE_CONTENT,
        "append": false
    }))?;
    assert!(
        write_res2.to_string().contains("written"),
        "file_write must succeed"
    );
    assert_eq!(
        fs::read_to_string(workdir.join(FILE_NEW_RS))?,
        NEW_FILE_CONTENT
    );

    // Test flm diff for HEAD commit (should include new_file.rs)
    let diff_output2 = run_diff_in_dir(TURN_HEAD, workdir)?;
    assert!(
        diff_output2.contains(FILE_NEW_RS),
        "diff must include newly added file"
    );

    // 6. Test flm changes
    run_changes_in_dir(workdir)?;

    // 7. Test flm review (persists structured ReviewFeedback into workspace metadata)
    run_review_in_dir(
        TURN_HEAD,
        Some(VERDICT_APPROVE),
        Some(COMMENT_APPROVE),
        workdir,
    )?;

    // 8. Test flm revert on HEAD (reverts new_file.rs commit)
    let reverted_head = run_revert_in_dir(TURN_HEAD, None, workdir)?;
    assert!(
        !reverted_head.is_empty(),
        "revert HEAD must report restored files"
    );
    assert!(
        !workdir.join(FILE_NEW_RS).exists(),
        "flm revert must remove files added by the reverted commit"
    );

    // 9. Test flm revert on hello_commit_id (restores hello.rs to INITIAL_HELLO_CONTENT)
    let reverted_hello = run_revert_in_dir(&hello_commit_id, None, workdir)?;
    assert!(
        !reverted_hello.is_empty(),
        "revert must report restored files"
    );
    let restored_hello = fs::read_to_string(&hello_path)?;
    assert_eq!(
        restored_hello, INITIAL_HELLO_CONTENT,
        "flm revert must restore mutated file to its original pre-tool content"
    );

    // 10. Test per-file revert:
    // Mutate hello.rs again and create another.rs
    read_tool.execute_sync(&json!({
        "path": FILE_HELLO_RS
    }))?;
    let write_res3 = write_tool.execute_sync(&json!({
        "path": FILE_HELLO_RS,
        "content": SECOND_HELLO_CONTENT,
        "overwrite": true,
        "append": false
    }))?;
    assert!(
        write_res3.to_string().contains("written"),
        "file_write must succeed"
    );
    let second_hello_commit_id = {
        let vcs_arc = sandbox
            .vcs_engine()
            .ok_or("missing vcs engine on sandbox")?;
        let engine = vcs_arc.lock().map_err(|e| format!("lock poisoned: {e}"))?;
        engine.jj_commit_id().as_str().to_owned()
    };
    let write_res4 = write_tool.execute_sync(&json!({
        "path": FILE_ANOTHER_RS,
        "content": ANOTHER_FILE_CONTENT,
        "append": false
    }))?;
    assert!(
        write_res4.to_string().contains("written"),
        "file_write must succeed"
    );

    assert_eq!(fs::read_to_string(&hello_path)?, SECOND_HELLO_CONTENT);
    assert_eq!(
        fs::read_to_string(workdir.join(FILE_ANOTHER_RS))?,
        ANOTHER_FILE_CONTENT
    );

    // Revert ONLY hello.rs from second_hello_commit_id
    let per_file_reverted = run_revert_in_dir(
        &second_hello_commit_id,
        Some(Path::new(FILE_HELLO_RS)),
        workdir,
    )?;
    assert!(
        !per_file_reverted.is_empty(),
        "per-file revert must report restored file"
    );

    // hello.rs should be restored to INITIAL_HELLO_CONTENT
    assert_eq!(
        fs::read_to_string(&hello_path)?,
        INITIAL_HELLO_CONTENT,
        "per-file revert must restore hello.rs"
    );

    // another.rs must still exist on disk
    assert_eq!(
        fs::read_to_string(workdir.join(FILE_ANOTHER_RS))?,
        ANOTHER_FILE_CONTENT,
        "per-file revert must preserve other files"
    );

    Ok(())
}

#[test]
fn test_cli_workspace_ssh_vault_and_clone_without_flutter() -> Result<(), Box<dyn Error>> {
    use std::collections::BTreeMap;

    use flm_agent::{SharedWorkspaceContext, WorkspaceContext};
    use flm_box::{ROOT_SLASH, normalize_vfs_path};
    use flm_cli::cmd::{WorkspaceSubcommand, execute_workspace_command};
    use flm_vcs::workspace_ssh_vault;

    let temp_dir = tempfile::tempdir()?;
    let workdir = temp_dir.path();
    let ctx = SharedWorkspaceContext::new(WorkspaceContext::new(workdir)?);

    // 1. Generate an Ed25519 key via `flm workspace ssh-keygen`
    let keygen_json = execute_workspace_command(
        &ctx,
        &WorkspaceSubcommand::SshKeygen {
            label: "CLI Rust Key".to_owned(),
            allowed_hosts: vec!["github.com".to_owned()],
        },
        true,
    )?;
    assert!(keygen_json.contains("ssh-ed25519 "));
    assert!(keygen_json.contains("SHA256:"));

    // 2. List keys via `flm workspace ssh-list`
    let list_json = execute_workspace_command(&ctx, &WorkspaceSubcommand::SshList, true)?;
    assert!(list_json.contains("CLI Rust Key"));

    // 3. Set canonical transport mode via `flm workspace ssh-mode` and verify synonyms fail
    let mode_out = execute_workspace_command(
        &ctx,
        &WorkspaceSubcommand::SshMode {
            mode: Some("in_process_pure_rust_ssh".to_owned()),
        },
        false,
    )?;
    assert_eq!(mode_out, "in_process_pure_rust_ssh");

    let bad_mode = execute_workspace_command(
        &ctx,
        &WorkspaceSubcommand::SshMode {
            mode: Some("rust".to_owned()),
        },
        false,
    );
    assert!(
        bad_mode.is_err(),
        "Non-canonical transport mode synonym must fail in CLI"
    );

    // 4. Register a virtual SSH repository on the workspace vault and clone it via `flm workspace clone`
    let root_str = normalize_vfs_path(ROOT_SLASH, &ctx.snapshot().root.path.to_string_lossy())?;
    let vault = workspace_ssh_vault(&root_str);
    let mut remote_files = BTreeMap::new();
    remote_files.insert("README.md".to_owned(), b"# CLI Cloned Repo\n".to_vec());
    remote_files.insert(
        "src/lib.rs".to_owned(),
        b"pub const CLI_OK: bool = true;\n".to_vec(),
    );
    vault.register_virtual_ssh_repository("git@github.com:org/cli-repo.git", remote_files)?;

    let clone_json = execute_workspace_command(
        &ctx,
        &WorkspaceSubcommand::Clone {
            url: "git@github.com:org/cli-repo.git".to_owned(),
            dest: Some("cli-repo".to_owned()),
            branch: None,
        },
        true,
    )?;
    assert!(clone_json.contains("\"file_count\": 2"));
    assert!(workdir.join("cli-repo/src/lib.rs").exists());

    Ok(())
}

#[test]
fn test_vcs_review_invalid_verdict_rejected_and_json_output_emitted() -> Result<(), Box<dyn Error>>
{
    use std::process::Command;

    let temp_dir = tempfile::tempdir()?;
    let workdir = temp_dir.path();
    let src_dir = workdir.join("src");
    fs::create_dir_all(&src_dir)?;
    let hello_path = workdir.join(FILE_HELLO_RS);
    fs::write(&hello_path, INITIAL_HELLO_CONTENT)?;

    let sandbox = FsSandbox::new(workdir)?.with_native_vcs()?;
    let read_tool = FileReadTool::new(sandbox.clone());
    read_tool.execute_sync(&json!({ "path": FILE_HELLO_RS }))?;
    let write_tool = FileWriteTool::new(sandbox);
    write_tool.execute_sync(&json!({
        "path": FILE_HELLO_RS,
        "content": MUTATED_HELLO_CONTENT,
        "overwrite": true,
        "append": false
    }))?;

    // 1. Invalid verdict must fail loudly instead of silently falling back to CommentOnly
    let invalid_res = run_review_in_dir(
        TURN_HEAD,
        Some("invalid_verdict_typo"),
        Some("should fail"),
        workdir,
    );
    let Err(err) = invalid_res else {
        return Err("invalid review verdict must be rejected with an error".into());
    };
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("invalid review verdict"),
        "unexpected error message: {err_msg}"
    );

    // 2. Verify `--json` output for `flm diff`, `flm review`, and `flm revert`
    let flm_bin = env!("CARGO_BIN_EXE_flm");

    let diff_out = Command::new(flm_bin)
        .args(["--json", "diff", TURN_HEAD])
        .current_dir(workdir)
        .output()?;
    assert!(
        diff_out.status.success(),
        "flm --json diff failed: {}",
        String::from_utf8_lossy(&diff_out.stderr)
    );
    let diff_json: serde_json::Value = serde_json::from_slice(&diff_out.stdout)?;
    assert_eq!(diff_json["turn_id"], TURN_HEAD);
    assert!(
        diff_json["unified_diff"]
            .as_str()
            .is_some_and(|s| s.contains(DIFF_SNIPPET_MUTATED))
    );

    let review_out = Command::new(flm_bin)
        .args([
            "--json",
            "review",
            TURN_HEAD,
            "--verdict",
            VERDICT_APPROVE,
            "--comment",
            COMMENT_APPROVE,
        ])
        .current_dir(workdir)
        .output()?;
    assert!(
        review_out.status.success(),
        "flm --json review failed: {}",
        String::from_utf8_lossy(&review_out.stderr)
    );
    let review_json: serde_json::Value = serde_json::from_slice(&review_out.stdout)?;
    assert_eq!(review_json["turn_id"], TURN_HEAD);
    assert_eq!(review_json["verdict"], "Approve");
    assert_eq!(review_json["summary"], COMMENT_APPROVE);

    let revert_out = Command::new(flm_bin)
        .args(["--json", "revert", TURN_HEAD])
        .current_dir(workdir)
        .output()?;
    assert!(
        revert_out.status.success(),
        "flm --json revert failed: {}",
        String::from_utf8_lossy(&revert_out.stderr)
    );
    let revert_json: serde_json::Value = serde_json::from_slice(&revert_out.stdout)?;
    assert_eq!(revert_json["turn_id"], TURN_HEAD);
    assert_eq!(revert_json["reverted_count"], 1);

    Ok(())
}

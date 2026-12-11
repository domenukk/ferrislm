// verification-level: V2
//! Acceptance test for [`ShellTool`] Linux Landlock and macOS Seatbelt OS kernel containment (`L71.C.2`).
#![cfg(test)]
#![cfg(all(feature = "tool-shell", any(target_os = "linux", target_os = "macos")))]

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use fast_rands::Rand;
use flm_agent::{
    AgentConfig,
    names::ARG_COMMAND,
    tool::{Tool, ToolError},
    tools::ShellTool,
};
use flm_box::OsBoxVfs;
use flm_vcs::LockedWorkingCopy;
use serde_json::json;

const INSIDE_FILE_NAME: &str = "inside_file.txt";
const INSIDE_FILE_CONTENT: &str = "hello landlock inside\n";
const NESTED_SUBDIR: &str = "nested/sub";
const NESTED_FILE_NAME: &str = "nested/sub/nested_file.txt";
const NESTED_FILE_CONTENT: &str = "nested workspace content\n";
const PERMISSION_DENIED_TEXT: &str = "Permission denied";
const EXIT_CODE_NONZERO_PREFIX: &str = "process exited with non-zero code";

fn setup_test_workspace() -> Result<(tempfile::TempDir, PathBuf), std::io::Error> {
    let temp_dir = tempfile::tempdir()?;
    let ws_path = temp_dir.path().canonicalize()?;
    Ok((temp_dir, ws_path))
}

fn create_unique_outside_path(prefix: &str) -> String {
    let rand_suffix = fast_rands::RomuDuoJrRand::new().next();
    format!("/tmp/{prefix}_{rand_suffix}.txt")
}

#[tokio::test]
async fn test_shell_kernel_landlock_blocks_outside_writes_and_allows_inside_writes() {
    let (_temp_dir, ws_path) = setup_test_workspace().expect("setup test workspace");
    let ws_path_str = ws_path.to_string_lossy().into_owned();

    let os_vfs = OsBoxVfs::with_virtual_root(&ws_path_str, &ws_path_str);
    let locked_wc = LockedWorkingCopy::new(&os_vfs, &ws_path_str);

    let shell = ShellTool::new(AgentConfig::default())
        .with_execution_mode(flm_agent::config::SessionExecutionMode::Yolo)
        .with_workspace_root(&ws_path);
    assert!(shell.is_workspace_containment_enabled());
    assert_eq!(shell.workspace_root(), Some(ws_path.as_path()));

    let outside_escape = create_unique_outside_path("outside_escape");
    assert!(
        !Path::new(&outside_escape).exists(),
        "escape test path should not pre-exist"
    );

    // 1. Attempt write outside workspace root: must fail at OS kernel boundary (EACCES)
    let outside_cmd = format!("touch {outside_escape}");
    let outside_args = json!({ ARG_COMMAND: outside_cmd });
    let outside_res = shell.execute(&outside_args).await;

    match outside_res {
        Ok(val) => {
            let exit_code = val
                .get("exit_code")
                .and_then(serde_json::Value::as_i64)
                .expect("exit_code integer");
            let stderr = val
                .get("stderr")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            assert_ne!(
                exit_code, 0,
                "expected out-of-workspace write to fail with non-zero exit code, got: {val:?}"
            );
            assert!(
                stderr.contains(PERMISSION_DENIED_TEXT)
                    || stderr.contains("Operation not permitted"),
                "expected Permission denied or Operation not permitted on stderr, got: {stderr:?}"
            );
        }
        Err(ToolError::ExecutionFailed { message, .. }) => {
            assert!(
                message.contains(PERMISSION_DENIED_TEXT)
                    || message.contains("Operation not permitted")
                    || message.contains(EXIT_CODE_NONZERO_PREFIX),
                "expected Permission denied or non-zero exit, got: {message}"
            );
        }
        Err(other) => {
            panic!("unexpected error: {other:?}");
        }
    }

    assert!(
        !Path::new(&outside_escape).exists(),
        "outside file must NOT exist on host filesystem after Landlock denial"
    );

    // 2. Write inside workspace root: must succeed and be captured by LockedWorkingCopy::snapshot
    let inside_cmd = format!("echo -n '{INSIDE_FILE_CONTENT}' > {INSIDE_FILE_NAME}");
    let inside_args = json!({ ARG_COMMAND: inside_cmd });
    let inside_res = shell.execute(&inside_args).await;
    assert!(
        inside_res.is_ok(),
        "inside write should succeed, error: {inside_res:?}"
    );

    let target_inside_path = ws_path.join(INSIDE_FILE_NAME);
    assert!(
        target_inside_path.exists(),
        "target file should exist inside workspace_root"
    );

    let read_back =
        std::fs::read_to_string(&target_inside_path).expect("should read inside file successfully");
    assert_eq!(read_back, INSIDE_FILE_CONTENT);

    // 3. Verify LockedWorkingCopy snapshot captures inside_file
    let snapshot = locked_wc
        .snapshot()
        .expect("snapshot scanning should succeed");
    let matching_keys: Vec<_> = snapshot
        .files
        .keys()
        .filter(|k| k.ends_with(INSIDE_FILE_NAME))
        .collect();
    assert!(
        !matching_keys.is_empty(),
        "LockedWorkingCopy snapshot must contain inside_file.txt, found files: {:?}",
        snapshot.files.keys()
    );
    let captured_bytes = snapshot
        .files
        .get(*matching_keys.first().expect("matching key exists"))
        .expect("file bytes exist");
    assert_eq!(captured_bytes.as_ref(), INSIDE_FILE_CONTENT.as_bytes());
}

#[tokio::test]
async fn test_shell_kernel_landlock_allows_reading_system_paths() {
    let (_temp_dir, ws_path) = setup_test_workspace().expect("setup test workspace");

    let shell = ShellTool::new(AgentConfig::default())
        .with_execution_mode(flm_agent::config::SessionExecutionMode::Yolo)
        .with_workspace_root(&ws_path)
        .with_timeout(Duration::from_secs(10));

    // Executing standard system commands reading system files must succeed
    let args = json!({ ARG_COMMAND: "cat /proc/version" });
    let res = shell.execute(&args).await;
    assert!(
        res.is_ok(),
        "reading system files should succeed under Landlock read access: {res:?}"
    );
}

#[tokio::test]
async fn test_shell_kernel_landlock_allows_nested_subdirectories_in_workspace() {
    let (_temp_dir, ws_path) = setup_test_workspace().expect("setup test workspace");
    let ws_path_str = ws_path.to_string_lossy().into_owned();

    let os_vfs = OsBoxVfs::with_virtual_root(&ws_path_str, &ws_path_str);
    let locked_wc = LockedWorkingCopy::new(&os_vfs, &ws_path_str);

    let shell = ShellTool::new(AgentConfig::default())
        .with_execution_mode(flm_agent::config::SessionExecutionMode::Yolo)
        .with_workspace_root(&ws_path);

    let nested_cmd =
        format!("mkdir -p {NESTED_SUBDIR} && echo -n '{NESTED_FILE_CONTENT}' > {NESTED_FILE_NAME}");
    let nested_args = json!({ ARG_COMMAND: nested_cmd });
    let nested_res = shell.execute(&nested_args).await;
    assert!(
        nested_res.is_ok(),
        "creating nested subdirs and files inside workspace should succeed: {nested_res:?}"
    );

    let snapshot = locked_wc
        .snapshot()
        .expect("snapshot scanning should succeed");
    let has_nested = snapshot.files.keys().any(|k| k.ends_with(NESTED_FILE_NAME));
    assert!(
        has_nested,
        "snapshot must capture nested file inside workspace_root"
    );
}

#[tokio::test]
async fn test_shell_kernel_landlock_can_be_explicitly_disabled() {
    let (_temp_dir, ws_path) = setup_test_workspace().expect("setup test workspace");

    // Explicitly disable containment on workspace-configured shell tool
    let shell = ShellTool::new(AgentConfig::default())
        .with_workspace_root(&ws_path)
        .with_workspace_containment(false);

    assert!(!shell.is_workspace_containment_enabled());

    let outside_escape = create_unique_outside_path("unconfined_escape");
    let outside_cmd = format!("echo unconfined > {outside_escape}");
    let outside_args = json!({ ARG_COMMAND: outside_cmd });
    let outside_res = shell.execute(&outside_args).await;

    // Unconfined execution should succeed in creating file outside workspace
    assert!(
        outside_res.is_ok(),
        "unconfined shell execution should succeed: {outside_res:?}"
    );
    assert!(
        Path::new(&outside_escape).exists(),
        "unconfined shell must be able to create file"
    );

    // Clean up
    if let Err(err) = std::fs::remove_file(&outside_escape) {
        eprintln!("test cleanup remove_file note: {err}");
    }
}

#[tokio::test]
async fn test_shell_kernel_landlock_allows_dev_null_and_turn_tmp_while_blocking_host_tmp() {
    let (_temp_dir, ws_path) = setup_test_workspace().expect("test workspace setup failed");

    let shell = ShellTool::new(AgentConfig::default())
        .with_execution_mode(flm_agent::config::SessionExecutionMode::Yolo)
        .with_workspace_root(&ws_path);

    // 1. Writing and reading `/dev/null` (character device without directory access bits)
    // and creating temporary files in the isolated per-turn `$TMPDIR` (`<ws>/.flm-tmp`) must succeed.
    let cmd = "echo 'discard me' > /dev/null 2>&1 && tmpf=$(mktemp \"${TMPDIR:-/tmp}/tmp.XXXXXX\" 2>/dev/null || mktemp) && echo -n 'scratch_ok' > \"$tmpf\" && cat \"$tmpf\"";
    let res = shell
        .execute(&json!({ ARG_COMMAND: cmd }))
        .await
        .expect("/dev/null redirection and $TMPDIR mktemp should succeed under Landlock");
    assert_eq!(
        res.get("exit_code").and_then(serde_json::Value::as_i64),
        Some(0),
        "expected exit_code 0 for /dev/null + $TMPDIR command, got: {res:?}"
    );
    assert_eq!(
        res.get("stdout")
            .and_then(serde_json::Value::as_str)
            .map(str::trim),
        Some("scratch_ok")
    );

    // 2. Writing directly to host `/tmp` (outside workspace `.flm-tmp`) must still be denied.
    let host_tmp_escape = create_unique_outside_path("host_tmp_escape");
    let escape_cmd = format!("echo 'escape' > {host_tmp_escape}");
    let escape_res = shell.execute(&json!({ ARG_COMMAND: escape_cmd })).await;
    match escape_res {
        Ok(val) => {
            assert_ne!(
                val.get("exit_code").and_then(serde_json::Value::as_i64),
                Some(0),
                "writing to host /tmp must fail under Landlock containment: {val:?}"
            );
        }
        Err(err) => {
            assert_ne!(err.to_string(), "");
        }
    }
    assert!(
        !Path::new(&host_tmp_escape).exists(),
        "file in host /tmp must not be created when Landlock workspace containment is active"
    );
}

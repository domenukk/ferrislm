// verification-level: V2
//! Gate R tests for `L164.A.3`: protected-config rollback surfaces restore failures as typed
//! errors, never writes through a planted symlink, and secret files (`agent.local.toml`,
//! `secrets.toml`) are covered by the single protected-file SSOT for read *and* write denial.

use std::{error::Error, fs, path::Path};

use fast_rands::{Rand, RomuDuoJrRand};
#[cfg(unix)]
use flm_agent::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED;
use flm_agent::{
    permission::Permission,
    tool::{Tool, ToolError},
    tools::fs::{
        ERR_MSG_PROTECTED_CONFIG_RESTORE_FAILED, ERR_MSG_SECRET_FILE_ACCESS_PROHIBITED,
        FileReadTool, FileWriteTool, FsSandbox, PROTECTED_FILES, ProtectedConfigSnapshot,
        ProtectedFileClass, SearchFilesTool, is_ferrislm_path, is_protected_config_shell_mutation,
        is_secret_file_path, protected_file_class,
    },
    types::ToolName,
};
use serde_json::json;

const FIXTURE_SEED: u64 = 0x1640_A003_5EC2_E75D;
const TOOL_NAME: &str = "shell";
const AGENT_TOML: &str = "agent.toml";
const AGENT_LOCAL_TOML: &str = "agent.local.toml";
const SECRETS_TOML: &str = "secrets.toml";
const NESTED_CHILD: &str = "child.txt";
#[cfg(unix)]
const OUTSIDE_FILE: &str = "outside_target.txt";
const PLAIN_FILE: &str = "notes.txt";

fn seeded_token() -> String {
    format!("tok_{:016x}", RomuDuoJrRand::with_seed(FIXTURE_SEED).next())
}

fn tool_name() -> ToolName {
    ToolName::new(TOOL_NAME)
}

#[test]
fn test_restore_failure_is_reported_as_typed_execution_error() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let ws = temp.path().canonicalize()?;
    let config_path = ws.join(AGENT_TOML);
    fs::write(&config_path, seeded_token())?;
    let snapshot = ProtectedConfigSnapshot::capture(Some(&ws), Some(&ws));

    // Replace the config with a non-empty directory: the rollback cannot write the file back.
    fs::remove_file(&config_path)?;
    fs::create_dir(&config_path)?;
    fs::write(config_path.join(NESTED_CHILD), seeded_token())?;

    match snapshot.verify_and_restore(&tool_name()) {
        Err(ToolError::ExecutionFailed { message, .. }) => {
            assert!(
                message.starts_with(ERR_MSG_PROTECTED_CONFIG_RESTORE_FAILED),
                "unexpected message: {message}"
            );
            assert!(
                message.contains(AGENT_TOML),
                "failing path must be named: {message}"
            );
        }
        other => panic!("restore failure must surface as ExecutionFailed, got {other:?}"),
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn test_restore_never_writes_through_planted_symlink() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let outside = tempfile::tempdir()?;
    let ws = temp.path().canonicalize()?;
    let original = seeded_token();
    let outside_original = format!("outside-{original}");
    let config_path = ws.join(AGENT_TOML);
    let outside_path = outside.path().join(OUTSIDE_FILE);
    fs::write(&config_path, &original)?;
    fs::write(&outside_path, &outside_original)?;
    let snapshot = ProtectedConfigSnapshot::capture(Some(&ws), Some(&ws));

    fs::remove_file(&config_path)?;
    std::os::unix::fs::symlink(&outside_path, &config_path)?;

    match snapshot.verify_and_restore(&tool_name()) {
        Err(ToolError::PermissionDenied { reason, .. }) => {
            assert_eq!(reason, ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED);
        }
        other => panic!("tampering must be rolled back and denied, got {other:?}"),
    }
    assert_eq!(
        fs::read_to_string(&outside_path)?,
        outside_original,
        "rollback must not write through the planted symlink"
    );
    let meta = fs::symlink_metadata(&config_path)?;
    assert!(
        meta.file_type().is_file(),
        "config must be restored as a regular file"
    );
    assert_eq!(fs::read_to_string(&config_path)?, original);
    Ok(())
}

#[test]
fn test_snapshot_rolls_back_created_secret_files() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let ws = temp.path().canonicalize()?;
    let snapshot = ProtectedConfigSnapshot::capture(Some(&ws), Some(&ws));
    let secret_path = ws.join(SECRETS_TOML);
    fs::write(&secret_path, seeded_token())?;

    match snapshot.verify_and_restore(&tool_name()) {
        Err(ToolError::PermissionDenied { .. }) => {}
        other => panic!("planting secrets.toml must be detected, got {other:?}"),
    }
    assert!(!secret_path.exists(), "planted secret file must be removed");
    Ok(())
}

#[test]
fn test_secret_files_are_classified_from_the_single_protected_list() {
    for secret in [AGENT_LOCAL_TOML, SECRETS_TOML] {
        assert!(
            PROTECTED_FILES
                .iter()
                .any(|entry| entry.name == secret && entry.class == ProtectedFileClass::Secret),
            "{secret} must be listed as Secret"
        );
        assert_eq!(
            protected_file_class(secret),
            Some(ProtectedFileClass::Secret)
        );
        assert!(is_secret_file_path(Path::new(secret)));
        assert!(is_ferrislm_path(secret), "{secret} must be write-protected");
        assert!(is_protected_config_shell_mutation(&format!(
            "echo x > {secret}"
        )));
    }
    assert_eq!(
        protected_file_class(AGENT_TOML),
        Some(ProtectedFileClass::Config)
    );
    assert!(!is_secret_file_path(Path::new(AGENT_TOML)));
    assert_eq!(protected_file_class(PLAIN_FILE), None);
}

#[test]
fn test_shell_commands_mentioning_secret_files_are_denied() {
    for command in [
        format!("cat {SECRETS_TOML}"),
        format!("grep key ./{AGENT_LOCAL_TOML}"),
        format!("base64 .ferrislm/{SECRETS_TOML}"),
    ] {
        match ProtectedConfigSnapshot::check_direct_shell_command(&tool_name(), &command) {
            Err(ToolError::PermissionDenied {
                permission, reason, ..
            }) => {
                assert_eq!(permission, Permission::ReadLocal);
                assert_eq!(reason, ERR_MSG_SECRET_FILE_ACCESS_PROHIBITED);
            }
            other => panic!("'{command}' must be denied, got {other:?}"),
        }
    }
    let read_config = format!("cat {AGENT_TOML}");
    assert!(
        ProtectedConfigSnapshot::check_direct_shell_command(&tool_name(), &read_config).is_ok(),
        "reading non-secret config stays allowed"
    );
}

#[test]
fn test_file_tools_deny_secret_read_write_and_search() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let ws = temp.path().canonicalize()?;
    let token = seeded_token();
    fs::write(ws.join(SECRETS_TOML), format!("api_key = \"{token}\"\n"))?;
    fs::write(
        ws.join(AGENT_LOCAL_TOML),
        format!("api_key = \"{token}\"\n"),
    )?;
    fs::write(ws.join(PLAIN_FILE), format!("unrelated {}\n", token.len()))?;
    let sandbox = FsSandbox::new(&ws)?;

    let read_tool = FileReadTool::new(sandbox.clone());
    for secret in [SECRETS_TOML, AGENT_LOCAL_TOML] {
        match read_tool.execute_sync(&json!({ "path": secret })) {
            Err(ToolError::PermissionDenied { reason, .. }) => {
                assert_eq!(reason, ERR_MSG_SECRET_FILE_ACCESS_PROHIBITED);
            }
            other => panic!("reading {secret} must be denied, got {other:?}"),
        }
    }

    let write_tool = FileWriteTool::new(sandbox.clone());
    let write_res = write_tool.execute_sync(&json!({
        "path": AGENT_LOCAL_TOML,
        "content": token,
        "overwrite": true,
    }));
    assert!(
        matches!(write_res, Err(ToolError::PermissionDenied { .. })),
        "writing agent.local.toml must be denied, got {write_res:?}"
    );

    let search_tool = SearchFilesTool::new(sandbox);
    let found = search_tool.execute_sync(&json!({ "query": token }))?;
    let rendered = found.to_string();
    assert!(
        !rendered.contains(SECRETS_TOML) && !rendered.contains(AGENT_LOCAL_TOML),
        "search must not surface secret file contents: {rendered}"
    );
    Ok(())
}

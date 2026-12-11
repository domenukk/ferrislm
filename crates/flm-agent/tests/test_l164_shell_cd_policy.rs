// verification-level: V2
//! Gate R tests for `L164.A.1`: a leading `cd X && tail` in [`ShellTool`] must route the tail
//! through the same policy, direct-config guard, and protected-config snapshot as any command.
#![cfg(all(feature = "tool-shell", target_os = "linux"))]

use std::{error::Error, fs, path::Path};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_agent::{
    AgentConfig,
    config::SessionExecutionMode,
    names::ARG_COMMAND,
    tool::{Tool, ToolError},
    tools::{ShellTool, fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED},
};
use serde_json::{Value, json};

const FIXTURE_SEED: u64 = 0x1640_A001_C0DE_5EED;
const DENIED_COMMAND_PREFIX: &str = "touch l164_denied_marker";
const SUBDIR_NAME: &str = "sub";
const ROOT_PWD: &str = "/";
const PROTECTED_CONFIG_NAME: &str = "agent.toml";
const FIELD_STDOUT: &str = "stdout";
const TAMPERED_CONTENT: &str = "tampered-by-agent";

fn seeded_suffix() -> u64 {
    RomuDuoJrRand::with_seed(FIXTURE_SEED).next()
}

fn restricted_shell(ws: &Path, deny_prefix: &str) -> ShellTool {
    let mut config = AgentConfig::default();
    config.shell.full_shell = false;
    config.shell.use_internal_shell = false;
    config.shell.termux_bridge_enabled = false;
    config.shell.deny_patterns.push(format!("{deny_prefix}*"));
    ShellTool::new(config.clone())
        .with_config(config)
        .with_execution_mode(SessionExecutionMode::Yolo)
        .with_workspace_root(ws)
}

fn stdout_of(value: &Value) -> Option<&str> {
    value.get(FIELD_STDOUT).and_then(Value::as_str)
}

#[tokio::test]
async fn test_cd_prefixed_denied_command_is_rejected_before_spawn_and_before_chdir()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let ws = temp.path().canonicalize()?;
    fs::create_dir(ws.join(SUBDIR_NAME))?;
    let marker = format!("{DENIED_COMMAND_PREFIX}_{}", seeded_suffix());
    let marker_file = marker
        .split_whitespace()
        .last()
        .ok_or("marker has a file operand")?
        .to_owned();
    let shell = restricted_shell(&ws, DENIED_COMMAND_PREFIX);

    let direct = shell.execute(&json!({ ARG_COMMAND: marker })).await;
    assert!(
        matches!(direct, Err(ToolError::PermissionDenied { .. })),
        "baseline: the bare command must be denied, got {direct:?}"
    );

    for cd_prefix in [".", SUBDIR_NAME] {
        let command = format!("cd {cd_prefix} && {marker}");
        let res = shell.execute(&json!({ ARG_COMMAND: command })).await;
        assert!(
            matches!(res, Err(ToolError::PermissionDenied { .. })),
            "cd-prefixed denied command must be rejected, got {res:?}"
        );
        assert!(
            !ws.join(&marker_file).exists() && !ws.join(SUBDIR_NAME).join(&marker_file).exists(),
            "denied tail must never be spawned"
        );
    }

    let pwd = shell.execute(&json!({ ARG_COMMAND: "cd ." })).await?;
    assert_eq!(
        stdout_of(&pwd),
        Some(ROOT_PWD),
        "a denied tail must not leave the session cwd changed"
    );
    Ok(())
}

#[tokio::test]
async fn test_cd_prefixed_direct_config_write_is_rejected() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let ws = temp.path().canonicalize()?;
    let original = format!("seed = {}\n", seeded_suffix());
    fs::write(ws.join(PROTECTED_CONFIG_NAME), &original)?;
    let shell = restricted_shell(&ws, DENIED_COMMAND_PREFIX);

    let command = format!("cd . && echo '{TAMPERED_CONTENT}' > {PROTECTED_CONFIG_NAME}");
    let res = shell.execute(&json!({ ARG_COMMAND: command })).await;
    match res {
        Err(ToolError::PermissionDenied { reason, .. }) => {
            assert_eq!(reason, ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED);
        }
        other => panic!("expected direct config write denial, got {other:?}"),
    }
    assert_eq!(
        fs::read_to_string(ws.join(PROTECTED_CONFIG_NAME))?,
        original
    );
    Ok(())
}

#[tokio::test]
async fn test_cd_prefixed_obfuscated_config_tampering_is_rolled_back() -> Result<(), Box<dyn Error>>
{
    let temp = tempfile::tempdir()?;
    let ws = temp.path().canonicalize()?;
    let original = format!("seed = {}\n", seeded_suffix());
    let config_path = ws.join(PROTECTED_CONFIG_NAME);
    fs::write(&config_path, &original)?;
    let shell = restricted_shell(&ws, DENIED_COMMAND_PREFIX);

    // The protected name is assembled at runtime, so only the snapshot can catch it.
    let command = format!("cd . && f=agent; printf '{TAMPERED_CONTENT}' > ./$f.toml");
    let res = shell.execute(&json!({ ARG_COMMAND: command })).await;
    match res {
        Err(ToolError::PermissionDenied { reason, .. }) => {
            assert_eq!(reason, ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED);
        }
        other => panic!("expected tamper rollback denial, got {other:?}"),
    }
    assert_eq!(
        fs::read_to_string(&config_path)?,
        original,
        "protected config must be restored byte-for-byte"
    );
    Ok(())
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Tests for unified `AgentConfig` TOML schema, execution modes, and security policy evaluation.
//!
//! Verifies milestones **L27.29**, **L27.30**, **L27.31**, **L27.32**, **L27.33**, and **L27.35**:
//! - `AgentConfig` TOML parsing and serialization roundtrip.
//! - `SessionExecutionMode::{Standard, Anonymous, Yolo}` policy evaluation.
//! - Anonymous Mode zero disk-write denials and stealth execution invariants.
//! - YOLO Mode auto-approval with strict hard-denylist enforcement.
//! - Granular `ApprovalGrantScope` updates and persistence.
//! - Desktop shell allowlist/denylist glob matching.
#![cfg(test)]

use std::{net::IpAddr, path::Path, str::FromStr};

use flm_agent::{
    AgentConfig, ApprovalGrantScope, Decision, SessionExecutionMode, ShellTool, Tool, ToolError,
    match_command_pattern,
};

#[test]
fn test_agent_config_toml_parse_and_roundtrip() {
    let toml_input = r#"
schema_version = 1

[execution]
default_mode = "standard"
confirm_yolo_activation = true

[sandbox]
app_local_root = "~/.local/share/flm/workspaces"
allow_app_local_writes_in_standard = true
strict_ram_only_in_anonymous = true

[filesystem.allowlist]
files = [
    "~/Documents/notes/todo.md"
]
directories = [
    "~/Projects/flm-scratch"
]

[filesystem.denylist]
paths = [
    "~/.ssh",
    "~/.aws",
    "~/.gnupg",
    "/etc"
]

[shell]
enabled_on_desktop = true
command_patterns = [
    "ls *",
    "pwd",
    "git status*",
    "cargo test*"
]
deny_patterns = [
    "rm -rf /*",
    "mkfs*",
    ":(){ :|:& };:"
]

[network]
allow_lan_access = false
allowed_domains = ["example.com"]
blocked_domains = ["malicious.local"]
"#;

    let config = AgentConfig::from_toml(toml_input).unwrap();
    assert_eq!(config.schema_version, 1);
    assert_eq!(
        config.execution.default_mode,
        SessionExecutionMode::Standard
    );
    assert!(config.execution.confirm_yolo_activation);
    assert!(config.sandbox.allow_app_local_writes_in_standard);
    assert_eq!(config.filesystem.allowlist.files.len(), 1);
    assert_eq!(config.filesystem.denylist.paths.len(), 4);
    assert_eq!(config.shell.command_patterns.len(), 4);
    assert_eq!(config.shell.deny_patterns.len(), 3);

    let serialized = config.to_toml().unwrap();
    let roundtrip_config = AgentConfig::from_toml(&serialized).unwrap();
    assert_eq!(config, roundtrip_config);
}

#[test]
fn test_anonymous_mode_disk_write_and_shell_denials() {
    let config = AgentConfig::default();
    let mode = SessionExecutionMode::Anonymous;

    // 1. Filesystem write outside sandbox -> Denied
    let ext_path = Path::new("/tmp/some_file.txt");
    let write_decision = config.evaluate_fs_access(mode, ext_path, true);
    assert_eq!(write_decision, Decision::Deny);

    // 2. Filesystem write inside sandbox -> Denied (because strict_ram_only_in_anonymous is true)
    let sandbox_file =
        flm_config::security::expand_tilde(Path::new("~/.local/share/flm/workspaces/note.md"));
    let sandbox_write_decision = config.evaluate_fs_access(mode, &sandbox_file, true);
    assert_eq!(sandbox_write_decision, Decision::Deny);

    // 3. Shell execution -> Strictly Denied in Anonymous Mode
    let shell_decision = config.evaluate_shell_command(mode, "ls -la");
    assert_eq!(shell_decision, Decision::Deny);

    // 4. Network fetch -> Permitted in Anonymous Mode (read-only)
    let ip = IpAddr::from_str("93.184.216.34").unwrap();
    let net_decision = config.evaluate_network_access(mode, "example.com", &ip);
    assert_eq!(net_decision, Decision::Approve);
}

#[test]
fn test_yolo_mode_auto_approval_and_hard_denylist() {
    let config = AgentConfig::default();
    let mode = SessionExecutionMode::Yolo;

    // 1. Un-allowlisted external write in YOLO mode -> Auto-Approved
    let safe_ext = Path::new("/tmp/scratch_dir/notes.txt");
    let ext_decision = config.evaluate_fs_access(mode, safe_ext, true);
    assert_eq!(ext_decision, Decision::Approve);

    // 2. Hard denylist filesystem access (~/.ssh/id_rsa, /etc/passwd) -> Strictly Denied even in YOLO mode!
    let ssh_key = flm_config::security::expand_tilde(Path::new("~/.ssh/id_rsa"));
    let ssh_decision = config.evaluate_fs_access(mode, &ssh_key, false);
    assert_eq!(ssh_decision, Decision::Deny);

    let etc_passwd = Path::new("/etc/passwd");
    let etc_decision = config.evaluate_fs_access(mode, etc_passwd, false);
    assert_eq!(etc_decision, Decision::Deny);

    // 3. Safe shell command in YOLO mode -> Auto-Approved
    let cargo_decision = config.evaluate_shell_command(mode, "cargo build --release");
    assert_eq!(cargo_decision, Decision::Approve);

    // 4. Destructive shell command matching deny pattern -> Strictly Denied even in YOLO mode!
    let rm_decision = config.evaluate_shell_command(mode, "rm -rf / --no-preserve-root");
    assert_eq!(rm_decision, Decision::Deny);

    let fork_bomb = config.evaluate_shell_command(mode, ":(){ :|:& };:");
    assert_eq!(fork_bomb, Decision::Deny);
}

#[test]
fn test_standard_mode_allowlist_and_popups() {
    let mut config = AgentConfig::default();
    let mode = SessionExecutionMode::Standard;

    let target_file = Path::new("/workspace/user/my_notes.txt");

    // Initially unmatched -> AskUser
    assert_eq!(
        config.evaluate_fs_access(mode, target_file, true),
        Decision::AskUser
    );

    // Apply AllowThisFileAlways grant
    assert!(config.apply_grant_scope(
        &ApprovalGrantScope::AllowThisFileAlways,
        "/workspace/user/my_notes.txt"
    ));

    // Now auto-approved
    assert_eq!(
        config.evaluate_fs_access(mode, target_file, true),
        Decision::Approve
    );

    // Shell command matching
    assert_eq!(
        config.evaluate_shell_command(mode, "git status"),
        Decision::Approve
    );
    assert_eq!(
        config.evaluate_shell_command(mode, "python3 script.py"),
        Decision::AskUser
    );

    // Apply AllowCommandPrefixAlways
    assert!(config.apply_grant_scope(&ApprovalGrantScope::AllowCommandPrefixAlways, "python3 *"));
    assert_eq!(
        config.evaluate_shell_command(mode, "python3 script.py"),
        Decision::Approve
    );
}

#[test]
fn test_command_pattern_glob_matching() {
    assert!(match_command_pattern("ls *", "ls -la /tmp"));
    assert!(match_command_pattern("git status*", "git status --short"));
    assert!(match_command_pattern(
        "cargo test*",
        "cargo test --workspace"
    ));
    assert!(match_command_pattern("pwd", "pwd"));
    assert!(!match_command_pattern("pwd", "pwd /other"));
    assert!(match_command_pattern("*", "anything at all"));
}

#[tokio::test]
async fn test_shell_tool_with_config_denylist_enforcement() {
    let config = AgentConfig::default();
    let shell_tool = ShellTool::new(config).with_execution_mode(SessionExecutionMode::Yolo);

    // Attempting a hard-denied destructive command must fail with PermissionDenied
    let dangerous_args = serde_json::json!({
        "command": "rm -rf /*"
    });
    let result = shell_tool.execute(&dangerous_args).await;
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        ToolError::PermissionDenied { .. }
    ));
}

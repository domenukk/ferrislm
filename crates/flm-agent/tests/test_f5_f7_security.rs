// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for security engine wiring (F5), inverted default tool bundle (F6),
//! and mock search provider elimination from default built-ins (F7) (L28.42–L28.44, L28.6).
#![cfg(test)]

use std::path::PathBuf;

use flm_agent::{
    AgentConfig, Decision, Policy, SessionExecutionMode, Tool, ToolError, ToolName, ToolRegistry,
    tools::ShellTool,
};
use serde_json::json;

#[tokio::test]
async fn test_f5_shell_tool_hard_denylist_rejection() {
    let mut config = AgentConfig::default();
    config.shell.enabled_on_desktop = true;

    let shell_tool = ShellTool::new(config);

    // Test SSH directory denylist
    let res_ssh = shell_tool
        .execute(&json!({"command": "cat ~/.ssh/id_rsa"}))
        .await;
    assert!(
        matches!(res_ssh, Err(ToolError::PermissionDenied { .. })),
        "access to ~/.ssh must be refused by hard denylist"
    );

    // Test AWS credentials denylist
    let res_aws = shell_tool
        .execute(&json!({"command": "cat ~/.aws/credentials"}))
        .await;
    assert!(
        matches!(res_aws, Err(ToolError::PermissionDenied { .. })),
        "access to ~/.aws must be refused by hard denylist"
    );

    // Test destructive root deletion
    let res_rm = shell_tool.execute(&json!({"command": "rm -rf /"})).await;
    assert!(
        matches!(res_rm, Err(ToolError::PermissionDenied { .. })),
        "rm -rf / must be refused by hard denylist"
    );

    // Test fork bomb
    let res_bomb = shell_tool
        .execute(&json!({"command": ":(){ :|:& };:"}))
        .await;
    assert!(
        matches!(res_bomb, Err(ToolError::PermissionDenied { .. })),
        "fork bombs must be refused by hard denylist"
    );
}

#[test]
fn test_f6_inverted_tool_bundle_builtins_composition() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let temp_root = temp_dir.path().to_path_buf();
    let mut config = AgentConfig::default();
    config.sandbox.app_local_root = temp_root.to_string_lossy().to_string();

    let registry = ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &config);

    // Assert that sandboxed FS tools are registered (closing F6)
    assert!(
        registry.get(&ToolName::new("file_read")).is_some(),
        "file_read tool must be registered in with_builtins"
    );
    assert!(
        registry.get(&ToolName::new("file_write")).is_some(),
        "file_write tool must be registered in with_builtins"
    );
    assert!(
        registry.get(&ToolName::new("list_dir")).is_some(),
        "list_dir tool must be registered in with_builtins"
    );

    // Assert that pure built-in tools are registered
    assert!(registry.get(&ToolName::new("clock")).is_some());
    assert!(registry.get(&ToolName::new("calculator")).is_some());
    assert!(registry.get(&ToolName::new("random")).is_some());
    assert!(registry.get(&ToolName::new("memory_get")).is_some());
    assert!(registry.get(&ToolName::new("memory_put")).is_some());
    assert!(
        registry
            .get(&ToolName::new("conversation_search"))
            .is_some()
    );

    Ok(())
}

#[test]
fn test_f7_web_search_mock_omitted_from_builtins() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());

    // Assert that web_search backed by MockSearchProvider is NOT registered in with_builtins (closing F7)
    if let Some(tool) = registry.get(&ToolName::new("web_search")) {
        let dbg = format!("{tool:?}");
        assert!(
            !dbg.contains("MockSearchProvider"),
            "web_search backed by mock provider must not be silently installed in with_builtins"
        );
    }
}

#[tokio::test]
async fn test_f5_anonymous_mode_denies_shell_and_writes() {
    let mut config = AgentConfig::default();
    config.shell.enabled_on_desktop = true;
    config.sandbox.strict_ram_only_in_anonymous = true;

    let shell_tool =
        ShellTool::new(config.clone()).with_execution_mode(SessionExecutionMode::Anonymous);

    let res = shell_tool.execute(&json!({"command": "echo hello"})).await;
    assert!(
        matches!(res, Err(ToolError::PermissionDenied { .. })),
        "shell must be completely denied in anonymous mode"
    );

    let path_decision = config.evaluate_fs_access(
        SessionExecutionMode::Anonymous,
        &PathBuf::from("/etc/hosts"),
        true,
    );
    assert_eq!(path_decision, Decision::Deny);
}

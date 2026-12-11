// verification-level: V5
//! `ChatApp::open` derives its policy and tool enablement from the full `FlmConfig` (`L84.A.4`).
//!
//! - `[policy] network = "deny"` makes the app-level registry deny a `Network` tool.
//! - `[tools].enabled_tools` disables a built-in in the app-level registry.
//! - `Anonymous` mode yields the tightened floor (`ReadLocal` ask, `WriteLocal` deny).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{Decision, Permission, types::ToolName};
use flm_chat::{ChatApp, ChatConfig, MockBackend};
use flm_config::{FlmConfig, SessionExecutionMode};

/// Built-in `Permission::Network` tool.
const NETWORK_TOOL: &str = "http_fetch";
/// Built-in `Permission::Pure` tool.
const PURE_TOOL: &str = "calculator";
/// Built-in `Permission::ReadLocal` tool.
const READ_TOOL: &str = "file_read";
/// Built-in `Permission::WriteLocal` tool.
const WRITE_TOOL: &str = "file_write";

async fn open_app_with(
    agent_config: FlmConfig,
) -> Result<(ChatApp, tempfile::TempDir), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let backend = Arc::new(MockBackend::new(vec!["done".to_owned()], 500));
    let mut cfg = ChatConfig::new(temp.path());
    cfg.agent_config = agent_config;
    let app = ChatApp::open(cfg, backend).await?;
    Ok((app, temp))
}

#[tokio::test]
async fn test_chat_app_policy_network_deny_denies_network_tool()
-> Result<(), Box<dyn std::error::Error>> {
    let agent_config = FlmConfig::from_toml(
        r#"
[policy]
network = "deny"
"#,
    )?;
    let (app, _store_dir) = Box::pin(open_app_with(agent_config)).await?;
    let tools = app.inner().tools();
    assert!(tools.contains(&ToolName::new(NETWORK_TOOL)));
    assert_eq!(
        tools.check_permission(&ToolName::new(NETWORK_TOOL), None)?,
        Decision::Deny
    );
    assert_eq!(
        tools.check_permission(&ToolName::new(PURE_TOOL), None)?,
        Decision::Approve
    );
    let policy = app.inner().policy.read().await;
    assert!(policy.deny.contains(&Permission::Network));
    drop(policy);
    assert!(tools.policy().deny.contains(&Permission::Network));
    Ok(())
}

#[tokio::test]
async fn test_chat_app_enabled_tools_override_disables_builtin()
-> Result<(), Box<dyn std::error::Error>> {
    let agent_config = FlmConfig::from_toml(
        r"
[tools.enabled_tools]
calculator = false
",
    )?;
    let (app, _store_dir) = Box::pin(open_app_with(agent_config)).await?;
    let tools = app.inner().tools();
    assert!(!tools.is_tool_enabled(PURE_TOOL));
    assert!(tools.specs().iter().all(|s| s.name.as_str() != PURE_TOOL));
    assert!(tools.is_tool_enabled(NETWORK_TOOL));
    Ok(())
}

#[tokio::test]
async fn test_chat_app_anonymous_mode_uses_tightened_floor()
-> Result<(), Box<dyn std::error::Error>> {
    let mut agent_config = FlmConfig::default();
    agent_config.execution.default_mode = SessionExecutionMode::Anonymous;
    let (app, _store_dir) = Box::pin(open_app_with(agent_config)).await?;
    let tools = app.inner().tools();
    assert_eq!(
        tools.check_permission(&ToolName::new(READ_TOOL), None)?,
        Decision::AskUser
    );
    assert_eq!(
        tools.check_permission(&ToolName::new(WRITE_TOOL), None)?,
        Decision::Deny
    );
    assert_eq!(
        app.inner().policy.read().await.execution_mode,
        SessionExecutionMode::Anonymous
    );
    Ok(())
}

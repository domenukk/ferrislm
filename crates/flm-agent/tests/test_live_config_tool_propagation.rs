// verification-level: V1
//! Integration test for `L108.A.2`: Live Runtime Config Propagation into `ShellTool`,
//! `PythonTool`, and `ToolRegistry`.
//!
//! Peak RSS budget: < 40 MB (lightweight `HotReloadConfigEngine` + single `ToolRegistry`).
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_agent::{
    Policy, Tool, ToolRegistry,
    tools::{PythonTool, PythonToolArgs, ShellArgs, ShellTool},
    types::ToolName,
};
use flm_config::{ConfigLoader, ConfigPatch, FlmConfig, HotReloadConfigEngine, LayerPaths};

const TIMEOUT_INITIAL_SECS: u64 = 20;
const TIMEOUT_UPDATED_SECS: u64 = 45;
const SCHEMA_VERSION_HEADER: &str = "schema_version = 1\n";
const CONFIG_FILE_NAME: &str = "agent.toml";
const ECHO_COMMAND: &str = "echo hello";
const PYTHON_REQUESTS_SCRIPT: &str = "requests.get('https://example.com')";

#[tokio::test]
async fn test_live_config_tool_propagation() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let config_path = temp_dir.path().join(CONFIG_FILE_NAME);
    std::fs::write(&config_path, SCHEMA_VERSION_HEADER)?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(config_path));
    let engine = HotReloadConfigEngine::new(loader)?;

    let mut initial_cfg = FlmConfig::default();
    initial_cfg.shell.use_internal_shell = false;
    initial_cfg.agent.tool_timeout_secs = TIMEOUT_INITIAL_SECS;
    initial_cfg.tools.python_enable_requests = true;
    initial_cfg.tools.python_enable_vfs = true;

    let shell_tool = ShellTool::new(initial_cfg.clone());
    let py_tool = PythonTool::new().with_policy(Policy::default());

    let mut registry = ToolRegistry::new(Policy::default());
    registry.register(shell_tool)?;
    registry.register(py_tool)?;
    registry.attach_hot_reload_engine(&engine);

    let get_shell = |reg: &ToolRegistry| -> Result<Arc<dyn Tool>, String> {
        reg.get(&ToolName::new("shell"))
            .ok_or_else(|| "shell tool missing".to_owned())
    };
    let get_py = |reg: &ToolRegistry| -> Result<Arc<dyn Tool>, String> {
        reg.get(&ToolName::new("python"))
            .ok_or_else(|| "python tool missing".to_owned())
    };

    // Verify initial state: use_internal_shell is false, timeout is 20s, requests enabled.
    let shell_ref = get_shell(&registry)?;
    let shell_downcast = shell_ref
        .as_any()
        .and_then(|a| a.downcast_ref::<ShellTool>())
        .ok_or("downcast ShellTool failed")?;
    assert!(!shell_downcast.current_config().shell.use_internal_shell);
    assert_eq!(
        shell_downcast.timeout(),
        Duration::from_secs(TIMEOUT_INITIAL_SECS)
    );

    let echo_args = serde_json::to_value(ShellArgs {
        command: ECHO_COMMAND.to_owned(),
        cwd: None,
        timeout_secs: None,
        daemon: false,
    })?;
    let initial_shell_res = shell_downcast.call(&echo_args).await?;
    let stdout1 = initial_shell_res["stdout"]
        .as_str()
        .ok_or("stdout is not a string")?;
    assert!(stdout1.contains("hello"));

    let py_ref = get_py(&registry)?;
    let py_downcast = py_ref
        .as_any()
        .and_then(|a| a.downcast_ref::<PythonTool>())
        .ok_or("downcast PythonTool failed")?;
    assert!(py_downcast.is_requests_enabled());

    // 1. Mutate FlmConfig and call ToolRegistry::apply_live_config in-place.
    let mut updated_cfg = initial_cfg.clone();
    updated_cfg.shell.use_internal_shell = true;
    updated_cfg.agent.tool_timeout_secs = TIMEOUT_UPDATED_SECS;
    registry.apply_live_config(&updated_cfg);

    assert!(
        shell_downcast.current_config().shell.use_internal_shell,
        "ShellTool must immediately reflect live internal shell activation"
    );
    assert_eq!(
        shell_downcast.timeout(),
        Duration::from_secs(TIMEOUT_UPDATED_SECS),
        "ShellTool must immediately reflect live tool_timeout_secs update"
    );

    // Verify subsequent ShellTool::call execution succeeds with internal shell active without recreating tool.
    let post_update_shell_res = shell_downcast.call(&echo_args).await?;
    let stdout2 = post_update_shell_res["stdout"]
        .as_str()
        .ok_or("stdout is not a string")?;
    assert!(
        stdout2.contains("hello"),
        "Subsequent ShellTool::call execution must succeed"
    );

    // 2. Apply ConfigPatch::PythonEnableRequests(false) via hot reload engine.
    engine.apply_patch(&ConfigPatch::PythonEnableRequests(false))?;
    assert!(
        !py_downcast.is_requests_enabled(),
        "PythonTool must immediately reflect PythonEnableRequests(false)"
    );

    let req_args = serde_json::to_value(PythonToolArgs::new(PYTHON_REQUESTS_SCRIPT.to_owned()))?;
    match py_downcast.execute(&req_args).await {
        Ok(unexpected) => {
            return Err(format!(
                "requests.get must fail when PythonEnableRequests(false) is applied live, got: {unexpected:?}"
            )
            .into());
        }
        Err(err) => {
            assert!(
                err.to_string().contains("requests") || err.to_string().contains("disabled"),
                "expected requests disabled error, got: {err}"
            );
        }
    }

    // 3. Apply ConfigPatch::ToolEnabled { tool: "shell".to_owned(), enabled: false } via hot reload engine.
    assert!(registry.is_tool_enabled("shell"));
    assert!(
        registry
            .specs_arc()
            .iter()
            .any(|s| s.name.as_str() == "shell")
    );
    engine.apply_patch(&ConfigPatch::ToolEnabled {
        tool: "shell".to_owned(),
        enabled: false,
    })?;
    assert!(
        !registry.is_tool_enabled("shell"),
        "registry must reflect ToolEnabled(false) dynamically"
    );
    assert!(
        !registry
            .specs_arc()
            .iter()
            .any(|s| s.name.as_str() == "shell"),
        "registry.specs_arc() must omit disabled tool"
    );
    let call_req = flm_agent::registry::ToolCallRequest::new(ToolName::new("shell"), echo_args);
    let exec_res = registry.execute(&call_req).await;
    assert!(
        matches!(exec_res, Err(flm_agent::ToolError::NotFound { .. })),
        "executing disabled tool must return ToolError::NotFound"
    );

    // Re-enable shell tool
    engine.apply_patch(&ConfigPatch::ToolEnabled {
        tool: "shell".to_owned(),
        enabled: true,
    })?;
    assert!(
        registry.is_tool_enabled("shell"),
        "registry must reflect ToolEnabled(true) dynamically"
    );
    assert!(
        registry
            .specs_arc()
            .iter()
            .any(|s| s.name.as_str() == "shell"),
        "registry.specs_arc() must re-include enabled tool"
    );

    Ok(())
}

// verification-level: V1
#![forbid(unsafe_code)]
//! Integration tests for Track `L108`:
//! - `L108.A.1`: `HotReloadConfigEngine` listener broadcast on `ConfigSetTool` / `apply_agent_toml_edit` + canonical `ConfigPatch::from_key_value` & `FlmConfig::get_key_value`.
//! - `L108.A.2`: Live `ToolRegistry` / `ShellTool` propagation (`use_internal_shell`, `tool_timeout_secs`, command policy) mid-session without recreating `ToolRegistry`.
//! - `L108.B.1`: Atomic `ConfigPatch::Batch` for multi-field section updates (`trajectory_maintenance`, `python.sandbox`).
#![cfg(test)]

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    AgentConfig, ConfigGetTool, ConfigHandle, ConfigSetTool, ShellTool, Tool, ToolRegistry,
};
use flm_config::{ConfigLoader, ConfigOverviewSnapshot, ConfigPatch, HotReloadConfigEngine};
use serde_json::json;

fn make_temp_engine()
-> Result<(tempfile::TempDir, Arc<HotReloadConfigEngine>), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let config_path = tmp.path().join("agent.toml");
    std::fs::write(
        &config_path,
        "schema_version = 1\n\n[shell]\nuse_internal_shell = false\n",
    )?;
    let loader = ConfigLoader::from_layer_paths(flm_config::LayerPaths {
        user: Some(config_path),
        ..Default::default()
    });
    let engine = Arc::new(HotReloadConfigEngine::new(loader)?);
    Ok((tmp, engine))
}

#[tokio::test]
async fn test_hot_reload_listener_broadcasts_agent_config_set_and_toml_edit()
-> Result<(), Box<dyn std::error::Error>> {
    let (_tmp, engine) = make_temp_engine()?;
    let observed: Arc<Mutex<Vec<ConfigOverviewSnapshot>>> = Arc::new(Mutex::new(Vec::new()));
    let observed_clone = Arc::clone(&observed);
    engine.on_update(move |snap: &ConfigOverviewSnapshot| {
        observed_clone
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(snap.clone());
    });

    let handle = ConfigHandle::from_engine(Arc::clone(&engine));
    let set_tool = ConfigSetTool::new(handle.clone());
    let get_tool = ConfigGetTool::new(handle);

    // 1. Agent mutates `shell.use_internal_shell` via `config_set`
    let res1 = set_tool
        .execute(&json!({
            "key": "shell.use_internal_shell",
            "value": true,
            "reason": "enable internal shell for sandboxed test"
        }))
        .await
        .expect("config_set shell.use_internal_shell");
    assert_eq!(res1["status"], "applied");

    // 2. Agent mutates `agent.tool_timeout_secs` via `config_set`
    let res2 = set_tool
        .execute(&json!({
            "key": "agent.tool_timeout_secs",
            "value": 42,
            "reason": "update tool timeout for long command"
        }))
        .await
        .expect("config_set agent.tool_timeout_secs");
    assert_eq!(res2["status"], "applied");

    // 3. Agent edits `agent.toml` via `apply_agent_toml_edit` (simulating FsSandbox write)
    let mut edited_cfg = engine.current_snapshot().config;
    ConfigPatch::SamplingTemperature(0.25)
        .apply_to(&mut edited_cfg)
        .expect("apply_to");
    let edited_toml = edited_cfg.to_toml().expect("to_toml");
    let outcome = engine.apply_agent_toml_edit(&edited_toml);
    assert!(
        matches!(outcome, flm_config::HotReloadOutcome::Applied { .. }),
        "Expected Applied outcome, got: {outcome:?}"
    );

    // Verify all 3 mutations triggered synchronous broadcast notifications
    let snapshots = observed
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        snapshots.len(),
        3,
        "Expected 3 broadcast notifications (2 config_set + 1 apply_agent_toml_edit)"
    );
    let latest = snapshots.last().expect("latest snapshot");
    assert!(latest.config.shell.use_internal_shell);
    assert_eq!(latest.config.agent.tool_timeout_secs, 42);
    assert!((latest.config.sampling.temperature.get() - 0.25).abs() < 1e-6);

    // Verify `ConfigGetTool` reads via `FlmConfig::get_key_value`
    let get_res = get_tool
        .execute(&json!({ "key": "shell.use_internal_shell" }))
        .await
        .expect("config_get shell.use_internal_shell");
    assert_eq!(get_res["value"], true);
    Ok(())
}

#[tokio::test]
async fn test_live_shell_tool_propagation_via_hot_reload_engine()
-> Result<(), Box<dyn std::error::Error>> {
    let (tmp, engine) = make_temp_engine()?;
    let ws_root = tmp.path().join("workspace");
    std::fs::create_dir_all(&ws_root)?;
    std::fs::write(ws_root.join("hello.txt"), "live_hot_reload_ok\n")?;

    let initial_cfg: AgentConfig = engine.current_snapshot().config;
    assert!(!initial_cfg.shell.use_internal_shell);

    let mut registry = ToolRegistry::with_default_policy();
    let shell_tool = ShellTool::new(initial_cfg).with_default_cwd(&ws_root);
    registry
        .register_or_replace(Arc::new(shell_tool))
        .expect("register shell tool");
    registry.attach_hot_reload_engine(&engine);

    let handle = ConfigHandle::from_engine(Arc::clone(&engine));
    registry
        .register_or_replace(Arc::new(ConfigSetTool::new(handle)))
        .expect("register config_set tool");

    // Clone the registry (simulating an in-flight turn or spawned subagent)
    let turn_registry = registry.clone();
    let cloned_shell = turn_registry
        .get(&flm_agent::ToolName::new("shell"))
        .expect("shell tool present");
    assert_eq!(cloned_shell.timeout(), Duration::from_secs(30));

    // Mutate `agent.tool_timeout_secs` and `shell.use_internal_shell` live via `ConfigSetTool`
    let set_tool = turn_registry
        .get(&flm_agent::ToolName::new("config_set"))
        .expect("config_set tool present");
    set_tool
        .execute(&json!({
            "key": "agent.tool_timeout_secs",
            "value": 95,
            "reason": "increase timeout live"
        }))
        .await
        .expect("update timeout live");
    set_tool
        .execute(&json!({
            "key": "shell.use_internal_shell",
            "value": true,
            "reason": "switch to internal shell live"
        }))
        .await
        .expect("enable internal shell live");

    // Without recreating `turn_registry` or `cloned_shell`, `cloned_shell.timeout()` is now 95s!
    assert_eq!(
        cloned_shell.timeout(),
        Duration::from_secs(95),
        "ShellTool timeout must update live in-place when HotReloadConfigEngine commits"
    );

    // Execute `shell` on `cloned_shell`: when compiled with `--features internal-shell`, it runs in `flm-box`
    let exec_out = cloned_shell
        .execute(&json!({
            "command": "cat hello.txt"
        }))
        .await
        .expect("execute shell command after live config update");
    assert_eq!(exec_out["exit_code"], 0);
    assert!(
        exec_out["stdout"]
            .as_str()
            .unwrap_or("")
            .contains("live_hot_reload_ok")
    );
    Ok(())
}

#[test]
fn test_config_patch_batch_and_key_value_canonical_parity() -> Result<(), Box<dyn std::error::Error>>
{
    let (_tmp, engine) = make_temp_engine()?;

    let batch = ConfigPatch::Batch(vec![
        ConfigPatch::from_key_value("shell.use_internal_shell", json!(true))
            .expect("shell.use_internal_shell patch"),
        ConfigPatch::from_key_value("agent.tool_timeout_secs", json!(120))
            .expect("agent.tool_timeout_secs patch"),
        ConfigPatch::from_key_value("session.compress_after_days", json!(14))
            .expect("session.compress_after_days patch"),
        ConfigPatch::from_key_value("execution.background_python_heap_limit_mb", json!(128))
            .expect("execution.background_python_heap_limit_mb patch"),
        ConfigPatch::from_key_value("routing.allowed_models", json!(["model-a", "model-b"]))
            .expect("allowed_models patch"),
    ]);

    let snap = engine
        .apply_patch(&batch)
        .expect("apply ConfigPatch::Batch");
    assert_eq!(
        snap.config
            .get_key_value("shell.use_internal_shell")
            .expect("get_key_value"),
        Some(json!(true))
    );
    assert_eq!(
        snap.config
            .get_key_value("agent.tool_timeout_secs")
            .expect("get_key_value"),
        Some(json!(120))
    );
    assert_eq!(
        snap.config
            .get_key_value("session.compress_after_days")
            .expect("get_key_value"),
        Some(json!(14))
    );
    assert_eq!(
        snap.config
            .get_key_value("execution.background_python_heap_limit_mb")
            .expect("get_key_value"),
        Some(json!(128))
    );
    assert_eq!(
        snap.config
            .get_key_value("routing.allowed_models")
            .expect("get_key_value"),
        Some(json!(["model-a", "model-b"]))
    );
    Ok(())
}

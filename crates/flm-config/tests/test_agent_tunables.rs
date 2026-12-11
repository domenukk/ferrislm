// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L75.J.5`: tunable constants exposed on `[agent]` / `[session]` config,
//! shown in `flm config show --effective` (`FlmConfig::to_toml`), and zero direct uses of
//! `DEFAULT_TOOL_TIMEOUT` in `crates/flm-agent/src/tools`.
#![cfg(test)]

use std::path::Path;

use flm_config::{
    CHECKPOINT_STRIDE, ConfigLayer, ConfigLoader, DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS,
    DEFAULT_MAX_TURN_STEPS, DEFAULT_TOOL_TIMEOUT, DEFAULT_TOOL_TIMEOUT_SECS, FlmConfig, LayerPaths,
    MAX_POST_CANCEL_STEPS, SESSION_STATE_DEBOUNCE_MS,
};

#[test]
fn test_agent_and_session_tunables_defaults_and_effective_toml_roundtrip() {
    let default_cfg = FlmConfig::default();

    // Verify documented constants match default fields on [agent] and [session]
    assert_eq!(
        default_cfg.agent.tool_timeout_secs,
        DEFAULT_TOOL_TIMEOUT_SECS
    );
    assert_eq!(default_cfg.agent.tool_timeout(), DEFAULT_TOOL_TIMEOUT);
    assert_eq!(default_cfg.agent.max_turn_steps, DEFAULT_MAX_TURN_STEPS);
    assert_eq!(default_cfg.agent.checkpoint_stride, CHECKPOINT_STRIDE);
    assert_eq!(
        default_cfg.agent.session_state_debounce_ms,
        SESSION_STATE_DEBOUNCE_MS
    );
    assert_eq!(
        default_cfg.agent.async_upgrade_threshold_ms,
        DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS
    );
    assert_eq!(
        default_cfg.agent.max_post_cancel_steps,
        MAX_POST_CANCEL_STEPS
    );
    assert_eq!(default_cfg.session.checkpoint_stride, CHECKPOINT_STRIDE);
    assert_eq!(
        default_cfg.session.session_state_debounce_ms,
        SESSION_STATE_DEBOUNCE_MS
    );

    // Verify `FlmConfig::to_toml` (used by `flm config show --effective`) includes every tunable
    let effective_toml = default_cfg.to_toml().expect("serialize effective toml");
    assert!(effective_toml.contains("[agent]"));
    assert!(effective_toml.contains("tool_timeout_secs = 30"));
    assert!(effective_toml.contains("max_turn_steps = 25"));
    assert!(effective_toml.contains("checkpoint_stride = 16"));
    assert!(effective_toml.contains("session_state_debounce_ms = 250"));
    assert!(effective_toml.contains("async_upgrade_threshold_ms = 2500"));
    assert!(effective_toml.contains("max_post_cancel_steps = 1"));

    // Verify custom values round-trip cleanly through TOML and ConfigLoader
    let custom_toml = r#"
[agent]
tool_timeout_secs = 90
max_turn_steps = 40
checkpoint_stride = 32
session_state_debounce_ms = 500
async_upgrade_threshold_ms = 4000
max_post_cancel_steps = 3

[session]
autoresume = "continue_output"
resume_max_age_secs = 3600
checkpoint_stride = 32
session_state_debounce_ms = 500
"#;

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let user_path = temp_dir.path().join("agent.toml");
    std::fs::write(&user_path, custom_toml).expect("write custom agent.toml");

    let loader =
        ConfigLoader::from_layer_paths(LayerPaths::user_only(user_path)).with_env_prefix(None);
    let resolved = loader.load().expect("load custom tunables");

    assert_eq!(resolved.config.agent.tool_timeout_secs, 90);
    assert_eq!(resolved.config.agent.max_turn_steps, 40);
    assert_eq!(resolved.config.agent.checkpoint_stride, 32);
    assert_eq!(resolved.config.agent.session_state_debounce_ms, 500);
    assert_eq!(resolved.config.agent.async_upgrade_threshold_ms, 4000);
    assert_eq!(resolved.config.agent.max_post_cancel_steps, 3);
    assert_eq!(resolved.config.session.checkpoint_stride, 32);
    assert_eq!(resolved.config.session.session_state_debounce_ms, 500);

    for key in [
        "agent.tool_timeout_secs",
        "agent.max_turn_steps",
        "agent.checkpoint_stride",
        "agent.session_state_debounce_ms",
        "agent.async_upgrade_threshold_ms",
        "agent.max_post_cancel_steps",
        "session.checkpoint_stride",
        "session.session_state_debounce_ms",
    ] {
        assert_eq!(
            resolved.provenance.layer_for(key),
            ConfigLayer::User,
            "expected User provenance for {key}"
        );
    }

    let roundtripped = FlmConfig::from_toml(
        &resolved
            .config
            .to_toml()
            .expect("serialize resolved config"),
    )
    .expect("re-parse serialized config");
    assert_eq!(roundtripped.agent, resolved.config.agent);
    assert_eq!(roundtripped.session, resolved.config.session);
}

#[test]
fn test_no_direct_default_tool_timeout_in_agent_tools_dir() -> Result<(), Box<dyn std::error::Error>>
{
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let tools_dir = manifest_dir
        .parent()
        .ok_or("missing crates dir")?
        .join("flm-agent")
        .join("src")
        .join("tools");
    let mut hits = Vec::new();
    collect_occurrences(&tools_dir, "DEFAULT_TOOL_TIMEOUT", &mut hits)?;
    assert!(
        hits.is_empty(),
        "expected 0 occurrences of DEFAULT_TOOL_TIMEOUT in crates/flm-agent/src/tools, found: {hits:?}"
    );
    Ok(())
}

fn collect_occurrences(
    dir: &Path,
    needle: &str,
    out: &mut Vec<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let entries = std::fs::read_dir(dir)?;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_occurrences(&path, needle, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            let content = std::fs::read_to_string(&path)?;
            for (idx, line) in content.lines().enumerate() {
                if line.contains(needle) {
                    out.push(format!("{}:{}:{}", path.display(), idx + 1, line.trim()));
                }
            }
        }
    }
    Ok(())
}

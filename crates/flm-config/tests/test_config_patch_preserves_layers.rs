// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L75.J.4`: `apply_patches` edits the user TOML document via `toml_edit`
//! (preserving user comments and formatting byte-for-byte) and never flattens env, workspace,
//! system, or unpatched default layers into the user config file.
#![cfg(test)]

use flm_config::{
    ConfigLayer, ConfigLoader, ConfigPatch, FlmConfig, LayerPaths, voice::TtsResponseMode,
};

/// Env prefix injected through `ConfigLoader::with_custom_env` (no process-global mutation).
const ENV_PREFIX: &str = "FLM_TEST_L75J4_";
/// Env-layer key whose value must reach the effective config but never the user file.
const ENV_ALLOW_LAN_KEY: &str = "FLM_TEST_L75J4_NETWORK__ALLOW_LAN_ACCESS";
const ENV_ALLOW_LAN_VALUE: &str = "true";
const ENV_ALLOW_LAN_TOML_KEY: &str = "allow_lan_access";
const ENV_ALLOW_LAN_PROVENANCE_PATH: &str = "network.allow_lan_access";

const USER_TOML_WITH_COMMENTS: &str = "\
# ============================================================================
# User Personal Configuration (do not clobber this comment header!)
# ============================================================================

[routing]
# Keep local backend as primary fallback
default = \"local\"
";

#[test]
fn test_apply_patches_preserves_user_comments_byte_for_byte_and_excludes_other_layers()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let system_path = temp_dir.path().join("system_agent.toml");
    let user_path = temp_dir.path().join("user_agent.toml");
    let workspace_path = temp_dir.path().join("workspace_agent.toml");

    std::fs::write(&system_path, "[sampling]\nmax_output_tokens = 2048\n")?;

    std::fs::write(&user_path, USER_TOML_WITH_COMMENTS)?;

    std::fs::write(
        &workspace_path,
        "[sampling]\ntemperature = 0.25\n[server]\nport = 7777\n",
    )?;

    // Configure loader with System, User, and Workspace layers
    let paths = LayerPaths {
        system: Some(system_path),
        user: Some(user_path.clone()),
        workspace: Some(workspace_path),
    };
    let loader = ConfigLoader::from_layer_paths(paths)
        .with_env_prefix(Some(ENV_PREFIX.to_owned()))
        .with_custom_env(Some(vec![(
            ENV_ALLOW_LAN_KEY.to_owned(),
            ENV_ALLOW_LAN_VALUE.to_owned(),
        )]));

    // Apply a single patch (simulating an agent `config_set` or UI toggle)
    let snapshot =
        loader.apply_patches(&[ConfigPatch::TtsResponseMode(TtsResponseMode::AlwaysEnabled)])?;

    assert_eq!(
        snapshot.config.voice.tts_response_mode,
        TtsResponseMode::AlwaysEnabled
    );
    assert!(
        snapshot.config.network.allow_lan_access,
        "env layer must be visible in the effective config returned by apply_patches"
    );

    // Read the raw user file written to disk
    let persisted_user_raw = std::fs::read_to_string(&user_path)?;

    // 1. User comments and formatting in `[routing]` are preserved byte-for-byte!
    assert!(
        persisted_user_raw.starts_with(USER_TOML_WITH_COMMENTS),
        "expected user header and [routing] comments to be preserved byte-for-byte, got:\n{persisted_user_raw}"
    );
    assert!(
        persisted_user_raw.contains("tts_response_mode = \"always_enabled\""),
        "expected patched key in user file, got:\n{persisted_user_raw}"
    );

    // 2. System, workspace, and unpatched default keys are NEVER flattened into the user file!
    assert!(
        !persisted_user_raw.contains("max_output_tokens"),
        "system layer key `max_output_tokens` must not be flattened into user file:\n{persisted_user_raw}"
    );
    assert!(
        !persisted_user_raw.contains("temperature"),
        "workspace layer key `temperature` must not be flattened into user file:\n{persisted_user_raw}"
    );
    assert!(
        !persisted_user_raw.contains("7777"),
        "workspace layer key `port = 7777` must not be flattened into user file:\n{persisted_user_raw}"
    );
    assert!(
        !persisted_user_raw.contains("[filesystem]"),
        "unpatched default `[filesystem]` table must not be flattened into user file:\n{persisted_user_raw}"
    );
    assert!(
        !persisted_user_raw.contains(ENV_ALLOW_LAN_TOML_KEY),
        "env layer key `{ENV_ALLOW_LAN_TOML_KEY}` must not be flattened into user file:\n{persisted_user_raw}"
    );

    // 3. Reloading confirms layer provenance is intact across System, User, and Workspace
    let reloaded = loader.load()?;
    assert_eq!(
        reloaded.provenance.layer_for("sampling.max_output_tokens"),
        ConfigLayer::System
    );
    assert_eq!(
        reloaded.provenance.layer_for("sampling.temperature"),
        ConfigLayer::Workspace
    );
    assert_eq!(
        reloaded.provenance.layer_for("voice.tts_response_mode"),
        ConfigLayer::User
    );
    assert_eq!(
        reloaded.provenance.layer_for(ENV_ALLOW_LAN_PROVENANCE_PATH),
        ConfigLayer::Environment
    );

    // And the persisted user file parses cleanly as a standalone FlmConfig
    let standalone_user = FlmConfig::from_toml(&persisted_user_raw)?;
    assert_eq!(
        standalone_user.voice.tts_response_mode,
        TtsResponseMode::AlwaysEnabled
    );
    Ok(())
}

#[test]
fn test_legacy_full_dump_pruning_and_leaf_provenance_consistency()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let user_path = temp_dir.path().join("agent.toml");

    // Simulate a legacy full `FlmConfig::default.to_toml` dump on disk
    let legacy_dump = FlmConfig::default().to_toml()?;
    std::fs::write(&user_path, &legacy_dump)?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_path.clone()))
        .with_env_prefix(None);

    // Apply a single patch -> should strip untouched default sections from user agent.toml
    let snapshot = loader.apply_patch(&ConfigPatch::TtsResponseMode(
        TtsResponseMode::AlwaysEnabled,
    ))?;

    let persisted_raw = std::fs::read_to_string(&user_path)?;
    assert!(
        !persisted_raw.contains("[policy]"),
        "expected untouched default [policy] section to be pruned from legacy dump:\n{persisted_raw}"
    );
    assert!(
        persisted_raw.contains("tts_response_mode = \"always_enabled\""),
        "expected patched key to remain in user file:\n{persisted_raw}"
    );

    // Verify no phantom coarse table keys (`backends`, `network`, `scheduling`, `storage`) exist
    for item in &snapshot.provenance {
        assert!(
            !matches!(
                item.key.as_str(),
                "backends" | "network" | "scheduling" | "storage"
            ),
            "unexpected coarse table key `{}` in provenance report",
            item.key
        );
    }
    Ok(())
}

#[test]
fn test_config_patches_persist_in_rust_and_update_overview_snapshot()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let user_toml_path = temp_dir.path().join("agent.toml");
    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path.clone()))
        .with_env_prefix(None);

    let initial = loader.load()?;
    assert_eq!(
        initial.config.voice.tts_response_mode,
        TtsResponseMode::WhenInputWasStt
    );

    let snapshot = loader.apply_patches(&[
        ConfigPatch::TtsResponseMode(TtsResponseMode::AlwaysEnabled),
        ConfigPatch::DefaultBackend("remote".to_owned()),
    ])?;

    assert_eq!(
        snapshot.config.voice.tts_response_mode,
        TtsResponseMode::AlwaysEnabled
    );
    assert!(
        snapshot
            .toml_text
            .contains("tts_response_mode = \"always_enabled\"")
    );
    assert!(user_toml_path.exists());

    let reloaded = loader.load()?;
    assert_eq!(
        reloaded.config.voice.tts_response_mode,
        TtsResponseMode::AlwaysEnabled
    );
    assert_eq!(
        reloaded.provenance.layer_for("voice.tts_response_mode"),
        ConfigLayer::User
    );
    Ok(())
}

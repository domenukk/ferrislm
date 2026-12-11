// verification-level: V5
#![forbid(unsafe_code)]
//! `ConfigLoader::apply_patches` must mutate the user layer only: values that reach the
//! resolved config through the environment or workspace layers must not be frozen into the
//! user's `agent.toml` by an unrelated settings change.
#![cfg(test)]

use std::fs;

use flm_config::{ConfigLoader, ConfigPatch, DEFAULT_ENV_PREFIX, LayerPaths, TtsResponseMode};

const USER_FILE_NAME: &str = "agent.toml";
const WORKSPACE_DIR_NAME: &str = "workspace";
/// Env-only sandbox root; unique so its presence in the user file is unambiguous.
const ENV_SANDBOX_ROOT: &str = "/env-only/sandbox-root-4711";
const ENV_SANDBOX_KEY_SUFFIX: &str = "SANDBOX__APP_LOCAL_ROOT";
/// Workspace-only override (default for `shell.enabled_on_desktop` is `true`).
const WORKSPACE_TOML: &str = "[shell]\nenabled_on_desktop = false\n";
const WORKSPACE_ONLY_LINE: &str = "enabled_on_desktop = false";
const PATCHED_LINE: &str = "tts_response_mode = \"always_enabled\"";

#[test]
fn test_apply_patch_does_not_persist_env_or_workspace_values() {
    let temp = tempfile::tempdir().expect("tempdir");
    let user_path = temp.path().join(USER_FILE_NAME);
    let workspace_dir = temp.path().join(WORKSPACE_DIR_NAME);
    fs::create_dir_all(&workspace_dir).expect("workspace dir");
    let workspace_path = workspace_dir.join(USER_FILE_NAME);
    fs::write(&workspace_path, WORKSPACE_TOML).expect("workspace agent.toml");

    let env_key = format!("{DEFAULT_ENV_PREFIX}{ENV_SANDBOX_KEY_SUFFIX}");
    let loader = ConfigLoader::from_layer_paths(LayerPaths {
        system: None,
        user: Some(user_path.clone()),
        workspace: Some(workspace_path),
    })
    .with_workdir(&workspace_dir)
    .with_workspace_trusted(true)
    .with_env_prefix(Some(DEFAULT_ENV_PREFIX.to_owned()))
    .with_custom_env(Some(vec![(env_key, ENV_SANDBOX_ROOT.to_owned())]));

    // Sanity: both transient layers are visible in the resolved config before patching.
    let before = loader.load().expect("initial load");
    assert_eq!(before.config.sandbox.app_local_root, ENV_SANDBOX_ROOT);
    assert!(!before.config.shell.enabled_on_desktop);

    let snapshot = loader
        .apply_patch(&ConfigPatch::TtsResponseMode(
            TtsResponseMode::AlwaysEnabled,
        ))
        .expect("apply_patch");
    assert_eq!(
        snapshot.config.voice.tts_response_mode,
        TtsResponseMode::AlwaysEnabled
    );

    let user_toml =
        fs::read_to_string(&user_path).expect("user agent.toml written by apply_patches");
    assert!(
        user_toml.contains(PATCHED_LINE),
        "patched value must be persisted in the user file:\n{user_toml}"
    );
    assert!(
        !user_toml.contains(ENV_SANDBOX_ROOT),
        "env-provided value must not be frozen into the user file:\n{user_toml}"
    );
    assert!(
        !user_toml.contains(WORKSPACE_ONLY_LINE),
        "workspace-provided value must not be frozen into the user file:\n{user_toml}"
    );

    // The transient layers still apply on the next full load.
    let after = loader.load().expect("reload");
    assert_eq!(after.config.sandbox.app_local_root, ENV_SANDBOX_ROOT);
    assert!(!after.config.shell.enabled_on_desktop);
    assert_eq!(
        after.config.voice.tts_response_mode,
        TtsResponseMode::AlwaysEnabled
    );
}

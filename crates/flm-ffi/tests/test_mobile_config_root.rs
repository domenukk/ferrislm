// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for mobile `FsConfigStore` root in `init_app` (`L69.B.1`).
#![cfg(test)]

use std::error::Error;

use flm_chat::ConfigPatch;
use flm_config::{CONFIG_FILE_NAME, ConfigLayer};
use flm_ffi::{
    api::{
        app::init_app,
        config::{config_apply, config_snapshot},
        dto::AppConfig,
    },
    reset_app,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const TEST_BACKEND_REMOTE: &str = "remote-custom";

fn create_app_config(store_path: &str) -> AppConfig {
    AppConfig {
        store_dir: store_path.to_owned(),
        models_dir: None,
        max_conversations: Some(50),
        snapshot_interval_turns: Some(5),
        default_preset: Some("assistant".to_owned()),
        max_turn_tokens: Some(2048),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    }
}

#[tokio::test]
async fn test_mobile_fs_config_store_root_and_persistence_roundtrip() -> Result<(), Box<dyn Error>>
{
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let store_dir = temp_dir.path();
    let expected_config_file = store_dir.join(CONFIG_FILE_NAME);
    let expected_config_path_str = expected_config_file.to_string_lossy().to_string();

    // 1. Initialise the application with the custom store directory
    let cfg = create_app_config(&store_dir.to_string_lossy());
    init_app(cfg.clone()).await?;

    // 2. Verify config_snapshot describes the root at store_dir/agent.toml
    let snapshot = config_snapshot()?;
    assert_eq!(snapshot.persisted_path, expected_config_path_str);
    assert_eq!(
        snapshot.store.location_of(ConfigLayer::User),
        Some(expected_config_path_str.as_str())
    );
    assert_eq!(snapshot.store, expected_config_path_str.as_str());

    // 3. Apply a patch to mutate configuration
    let patch = ConfigPatch::DefaultBackend(TEST_BACKEND_REMOTE.to_owned());
    let applied_snapshot = config_apply(patch).await?;
    assert_eq!(
        applied_snapshot.config.routing.default.as_str(),
        TEST_BACKEND_REMOTE
    );
    assert_eq!(applied_snapshot.persisted_path, expected_config_path_str);
    assert_eq!(
        applied_snapshot.store.location_of(ConfigLayer::User),
        Some(expected_config_path_str.as_str())
    );

    // 4. Verify agent.toml exists on disk at store_dir/agent.toml and contains the mutation
    assert!(
        expected_config_file.exists(),
        "agent.toml must be written to disk"
    );
    let on_disk_content = tokio::fs::read_to_string(&expected_config_file).await?;
    assert!(
        on_disk_content.contains(TEST_BACKEND_REMOTE),
        "agent.toml must contain the persisted backend config"
    );

    // 5. Tear down runtime (reset_app) and re-initialize over the SAME store_dir
    reset_app();
    tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

    init_app(cfg).await?;

    // 6. Verify restored configuration reflects the previously saved state
    let restored_snapshot = config_snapshot()?;
    assert_eq!(
        restored_snapshot.config.routing.default.as_str(),
        TEST_BACKEND_REMOTE
    );
    assert_eq!(restored_snapshot.persisted_path, expected_config_path_str);
    assert_eq!(
        restored_snapshot.store.location_of(ConfigLayer::User),
        Some(expected_config_path_str.as_str())
    );

    reset_app();
    Ok(())
}

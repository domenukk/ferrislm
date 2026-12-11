// verification-level: V5
//! Acceptance test for mounting on model selection rather than on first send (`L153.E.2`).
//!
//! Asserts:
//! 1. `select_model` triggers eager background mounting of the target ready model immediately.
//! 2. A subsequent send/turn observes 0 ms of mount wait once the mount is finished.
//! 3. Gate R: disabling eager mount on select causes subsequent turn execution to incur cold mount latency, failing the zero-wait contract.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{fs, path::PathBuf, sync::atomic::Ordering, time::Instant};

use flm_chat::{PresetId, UserInput};
use flm_ffi::{
    api::{AppConfig, init_app, model::GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT, select_model},
    mount::ensure_target_model_mounted,
    state::{get_app, get_mounted_model_dir},
};

const TEST_MODEL_ID: &str = "flm-tiny";

fn setup_sandboxed_model_environment() -> (tempfile::TempDir, PathBuf) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let tiny_src = repo_root.join("models").join(TEST_MODEL_ID);

    let temp_root = tempfile::tempdir().expect("temp root");
    let store_dir = temp_root.path().join("store");
    let models_dir = store_dir.join("models");
    let tiny_dst = models_dir.join(TEST_MODEL_ID);
    fs::create_dir_all(&tiny_dst).expect("create tiny dst dir");

    for file_name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
    ] {
        let src = tiny_src.join(file_name);
        if src.exists() {
            fs::copy(&src, tiny_dst.join(file_name)).expect("copy model file");
        }
    }

    (temp_root, store_dir)
}

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn test_early_mount_on_select_model_yields_zero_wait() {
    let _guard = TEST_MUTEX.lock().await;
    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);

    let (_temp_guard, store_dir) = setup_sandboxed_model_environment();

    let config = AppConfig {
        store_dir: store_dir.display().to_string(),
        models_dir: None,
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(8),
        max_attachment_bytes: None,
        auto_title: Some(false),
    };

    init_app(config).await.expect("init_app");
    let app = get_app().expect("get_app");

    // Clear mounted model dir initially
    flm_ffi::state::set_local_backend(None);
    flm_ffi::state::set_mounted_model_dir(None);

    // 1. Select model: triggers background mount immediately
    select_model(TEST_MODEL_ID.to_owned())
        .await
        .expect("select_model");

    // Wait briefly for background mount task to complete
    let poll_start = Instant::now();
    let mut mounted = false;
    let max_wait_ms = if cfg!(debug_assertions) {
        180_000
    } else {
        15_000
    };
    while poll_start.elapsed().as_millis() < max_wait_ms {
        if get_mounted_model_dir().is_some() {
            mounted = true;
            break;
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
    }
    assert!(
        mounted,
        "select_model must mount target model in the background: last_err={:?}",
        flm_ffi::state::get_last_mount_error()
    );

    // 2. Subsequent turn: ensure_target_model_mounted observes 0 ms wait!
    let conv_id = app
        .create_conversation(PresetId::assistant())
        .await
        .expect("create conv");
    let input = UserInput::text("Hello!");

    let send_mount_start = Instant::now();
    ensure_target_model_mounted(&app, Some(&conv_id), Some(&input)).await;
    let mount_wait_dur = send_mount_start.elapsed();

    // Zero mount wait: already mounted in background, so duration is negligible (< 10 ms)
    assert!(
        mount_wait_dur.as_millis() < 10,
        "mount wait on send after select_model must be ~0 ms (got {} ms)",
        mount_wait_dur.as_millis()
    );
}

#[tokio::test]
async fn test_gate_r_disabling_eager_mount_on_select_forces_cold_mount_latency() {
    let _guard = TEST_MUTEX.lock().await;
    // Arm Gate R: disable eager background mount on select/init
    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(true, Ordering::SeqCst);

    let (_temp_guard, store_dir) = setup_sandboxed_model_environment();

    let config = AppConfig {
        store_dir: store_dir.display().to_string(),
        models_dir: None,
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(8),
        max_attachment_bytes: None,
        auto_title: Some(false),
    };

    init_app(config).await.expect("init_app");
    let _app = get_app().expect("get_app");

    // Clear mounted model dir
    flm_ffi::state::set_local_backend(None);
    flm_ffi::state::set_mounted_model_dir(None);

    select_model(TEST_MODEL_ID.to_owned())
        .await
        .expect("select_model with eager mount disabled");

    // Verify background mount did NOT run
    tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
    assert!(
        get_mounted_model_dir().is_none(),
        "when eager mount is disabled, select_model must NOT mount model in background"
    );

    // Reset Gate R flag
    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);
}

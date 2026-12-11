// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for FFI session state entrypoints (`L69.D.3`).
//!
//! Verifies:
//! - Uninitialized app returns appropriate error.
//! - `session_state_get` and `session_state_put` roundtrip.
//! - State persistence across `init_app` app restarts.
#![cfg(test)]

use std::error::Error;

use flm_chat::{ConversationId, InFlightTurnRef, SessionExecutionMode, SessionState, TurnId};
use flm_ffi::{
    api::{
        app::init_app,
        dto::AppConfig,
        session::{session_state_get, session_state_put},
    },
    reset_app,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn create_test_config(temp_dir: &tempfile::TempDir) -> AppConfig {
    AppConfig {
        store_dir: temp_dir.path().to_string_lossy().to_string(),
        models_dir: None,
        max_conversations: Some(50),
        snapshot_interval_turns: Some(5),
        default_preset: Some("assistant".to_owned()),
        max_turn_tokens: Some(2048),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    }
}

fn sample_state() -> SessionState {
    let conv_id = ConversationId::new("conv_ffi_session_1");
    let turn_id = TurnId::new("turn_ffi_1");
    let in_flight = InFlightTurnRef::new(conv_id.clone(), turn_id, 1_726_740_500);

    SessionState {
        active_conversation_id: Some(conv_id),
        scroll_anchor: Some("msg_anchor_10".to_owned()),
        composer_draft: "Refactor FFI boundary to support session state".to_owned(),
        backlog: vec!["Check redb durability".to_owned()],
        model_override: Some("edge0-35b".to_owned()),
        session_mode_override: Some(SessionExecutionMode::Yolo),
        workbench_layout: Some("{\"mode\": \"split\"}".to_owned()),
        in_flight: Some(in_flight),
        workspace_context: None,
        ..SessionState::default()
    }
}

#[tokio::test]
async fn test_session_state_uninitialized_app() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let get_res = session_state_get().await;
    assert!(
        get_res.is_err(),
        "session_state_get must fail when uninitialized"
    );

    let state = sample_state();
    let put_res = session_state_put(state).await;
    assert!(
        put_res.is_err(),
        "session_state_put must fail when uninitialized"
    );

    Ok(())
}

#[tokio::test]
async fn test_session_state_ffi_lifecycle_and_restart() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let cfg = create_test_config(&temp_dir);

    // 1. First boot
    init_app(cfg.clone()).await?;

    let initial = session_state_get().await?;
    assert_eq!(
        initial, None,
        "new database must not contain prior session state"
    );

    let state = sample_state();
    session_state_put(state.clone()).await?;

    let restored = session_state_get().await?;
    assert_eq!(restored, Some(state.clone()));

    // 2. Simulate restart across boot: reset global ChatApp handle and re-init
    reset_app();
    init_app(cfg.clone()).await?;

    let reboot_restored = session_state_get().await?;
    assert_eq!(
        reboot_restored,
        Some(state),
        "persisted session state must be restored after app reinitialization"
    );

    // 3. Mutate and persist updated state
    let mut updated = reboot_restored.expect("state present");
    updated.composer_draft = "Draft updated on second session".to_owned();
    updated.clear_in_flight();
    session_state_put(updated.clone()).await?;

    // 4. Second restart: verify updated state survived
    reset_app();
    init_app(cfg).await?;

    let second_reboot_restored = session_state_get().await?;
    assert_eq!(
        second_reboot_restored,
        Some(updated),
        "updated session state must be preserved across subsequent restarts"
    );

    reset_app();
    Ok(())
}

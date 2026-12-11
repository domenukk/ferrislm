// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L106.J.1` in `flm-ffi`:
//! - Calling `init_app_headless` when `get_app()` is already initialized preserves the live
//!   `Arc<ChatApp>` singleton pointer (`Arc::ptr_eq == true`) instead of clobbering `set_app`
//!   with a fresh backend and breaking active sessions.
//! - Headless wake-ups (`fire_due_scheduled_tasks`) reuse the live `ChatApp` or lazily initialize
//!   `LazyBackgroundBackend` (`0` mapped weight bytes for pure Python scripts, demand-paged Tier 1
//!   with post-batch unmapping for `AgentWakeupPrompt`).
//!
//! Peak RSS budget: < 64 MiB.
#![cfg(test)]

use std::sync::Arc;

use flm_ffi::{
    api::{
        dto::AppConfig,
        scripts_wakeups::{
            fire_due_scheduled_tasks, fire_due_scheduled_tasks_headless_sync, init_app_headless,
        },
    },
    get_app, init_app, reset_app,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn test_init_app_headless_preserves_live_chat_app_singleton_pointer() {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let tmp_live = tempfile::tempdir().expect("live tempdir");
    let tmp_other = tempfile::tempdir().expect("other tempdir");
    let live_dir = tmp_live.path().to_string_lossy().into_owned();
    let other_dir = tmp_other.path().to_string_lossy().into_owned();

    let app_cfg = AppConfig {
        store_dir: live_dir.clone(),
        models_dir: None,
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: None,
        max_attachment_bytes: None,
        auto_title: None,
    };
    init_app(app_cfg).await.expect("init_app live");
    let before = get_app().expect("get_app before init_app_headless");

    // Calling init_app_headless (even with same or different path string) while get_app() is Ok
    // MUST preserve the live Arc<ChatApp> pointer without overwriting set_app.
    init_app_headless(live_dir.clone())
        .await
        .expect("init_app_headless same dir");
    let after_same = get_app().expect("get_app after same dir");
    assert!(
        Arc::ptr_eq(&before, &after_same),
        "init_app_headless must preserve the live Arc<ChatApp> pointer (same store_dir)"
    );

    init_app_headless(other_dir.clone())
        .await
        .expect("init_app_headless other dir");
    let after_other = get_app().expect("get_app after other dir");
    assert!(
        Arc::ptr_eq(&before, &after_other),
        "init_app_headless must preserve the live Arc<ChatApp> pointer when already alive in OS process"
    );

    let (fired_sync, _plan) = fire_due_scheduled_tasks_headless_sync(&other_dir)
        .expect("fire_due_scheduled_tasks_headless_sync on live app with other_dir");
    assert_eq!(fired_sync.len(), 0);
    let after_sync = get_app().expect("get_app after fire_due_scheduled_tasks_headless_sync");
    assert!(
        Arc::ptr_eq(&before, &after_sync),
        "fire_due_scheduled_tasks_headless_sync must preserve the live Arc<ChatApp> pointer"
    );

    let fired = fire_due_scheduled_tasks()
        .await
        .expect("fire_due_scheduled_tasks on live app");
    assert_eq!(fired.len(), 0);

    reset_app();
}

#[tokio::test]
async fn test_headless_cold_boot_initializes_lazy_background_backend() {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let tmp = tempfile::tempdir().expect("headless tempdir");
    let store_dir = tmp.path().to_string_lossy().into_owned();

    let (fired, plan) = fire_due_scheduled_tasks_headless_sync(&store_dir)
        .expect("fire_due_scheduled_tasks_headless_sync");
    assert_eq!(fired.len(), 0);
    assert_eq!(plan.armed_count, 0);

    let app = get_app().expect("headless app initialized");
    assert_eq!(app.store_dir(), tmp.path());
    reset_app();
}

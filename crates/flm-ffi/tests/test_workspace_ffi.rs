// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for the FFI workspace filesystem entrypoints.
//!
//! Verifies:
//! - Uninitialized app surfaces a typed [`WorkspaceError::Internal`].
//! - Sandbox root is always present and points at `store_dir/flm_workspace`.
//! - Write / list / read / delete round trip through the boundary.
//! - Traversal escapes are typed [`WorkspaceError::PathEscape`].
//! - Registered roots survive an `init_app` restart.
#![cfg(test)]

use std::error::Error;

use flm_ffi::{
    api::{
        app::init_app,
        dto::AppConfig,
        workspace::{
            WorkspaceError, WorkspaceRootAccess, WorkspaceRootKind, workspace_delete,
            workspace_list_dir, workspace_mkdir, workspace_read_file, workspace_register_root,
            workspace_roots, workspace_unregister_root, workspace_write_file,
        },
    },
    reset_app,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const SANDBOX_ROOT_ID: &str = flm_chat::workspace::SANDBOX_WORKSPACE_ROOT_ID;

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

#[tokio::test]
async fn test_workspace_uninitialized_app_is_typed_internal_error() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let err = workspace_roots()
        .await
        .expect_err("workspace_roots must fail when uninitialized");
    assert!(matches!(err, WorkspaceError::Internal { .. }), "{err:?}");
    Ok(())
}

#[tokio::test]
async fn test_workspace_sandbox_round_trip_and_escape() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    init_app(create_test_config(&temp_dir)).await?;

    let roots = workspace_roots().await?;
    let sandbox = roots.first().ok_or("sandbox root missing")?;
    assert_eq!(sandbox.id, SANDBOX_ROOT_ID);
    assert_eq!(sandbox.kind, WorkspaceRootKind::SandboxWorkspace);
    assert_eq!(sandbox.access, WorkspaceRootAccess::NativeFs);
    assert!(sandbox.writable);
    let expected_root = flm_config::security::canonicalize_clean(
        &temp_dir.path().join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME),
    )?;
    assert_eq!(std::path::Path::new(&sandbox.path_or_uri), expected_root);

    let dir_entry = workspace_mkdir(SANDBOX_ROOT_ID.to_owned(), "docs".to_owned()).await?;
    assert!(dir_entry.is_dir);

    let written = workspace_write_file(
        SANDBOX_ROOT_ID.to_owned(),
        "docs/readme.md".to_owned(),
        "# ffi\n".to_owned(),
    )
    .await?;
    assert_eq!(written.rel_path, "docs/readme.md");
    assert_eq!(written.mime, "text/markdown");

    let listing = workspace_list_dir(SANDBOX_ROOT_ID.to_owned(), "docs".to_owned()).await?;
    assert_eq!(listing.len(), 1);

    let content = workspace_read_file(
        SANDBOX_ROOT_ID.to_owned(),
        "docs/readme.md".to_owned(),
        Some(2),
    )
    .await?;
    assert_eq!(content.text.as_deref(), Some("# "));
    assert!(content.truncated);

    let err = workspace_read_file(SANDBOX_ROOT_ID.to_owned(), "../agent.toml".to_owned(), None)
        .await
        .expect_err("traversal must be rejected");
    assert!(matches!(err, WorkspaceError::PathEscape { .. }), "{err:?}");

    workspace_delete(SANDBOX_ROOT_ID.to_owned(), "docs".to_owned()).await?;
    let listing = workspace_list_dir(SANDBOX_ROOT_ID.to_owned(), String::new()).await?;
    assert!(
        listing.is_empty(),
        "expected empty listing, got: {listing:?}"
    );

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_workspace_registered_roots_survive_restart() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    let granted = tempfile::tempdir()?;
    std::fs::write(granted.path().join("note.txt"), "hello")?;
    init_app(create_test_config(&temp_dir)).await?;

    let root = workspace_register_root(
        WorkspaceRootKind::UserGrantedFolder,
        granted.path().to_string_lossy().to_string(),
        "Granted".to_owned(),
        true,
    )
    .await?;
    assert_eq!(root.kind, WorkspaceRootKind::UserGrantedFolder);

    reset_app();
    init_app(create_test_config(&temp_dir)).await?;

    let roots = workspace_roots().await?;
    assert_eq!(roots.len(), 2);
    let restored = roots
        .iter()
        .find(|candidate| candidate.id == root.id)
        .ok_or("registered root missing after restart")?;
    assert_eq!(restored.display_name, "Granted");

    let listing = workspace_list_dir(root.id.clone(), String::new()).await?;
    assert_eq!(listing.first().map(|e| e.name.as_str()), Some("note.txt"));

    workspace_unregister_root(root.id.clone()).await?;
    let err = workspace_list_dir(root.id, String::new())
        .await
        .expect_err("unregistered root must be unknown");
    assert!(
        matches!(err, WorkspaceError::RootNotFound { .. }),
        "{err:?}"
    );

    reset_app();
    Ok(())
}

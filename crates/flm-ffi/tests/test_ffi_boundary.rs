// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for Flm FFI boundary safety, panic catching, sandboxing, and API methods.
#![cfg(test)]

use std::error::Error;

use flm_chat::{ChatError, ExportFormat, Page};
use flm_ffi::{
    api::{
        app::init_app,
        caps::capabilities,
        chat::{respond_to_approval, stop},
        conversation::{
            create_conversation, delete_conversation, get_conversation, list_conversations,
            set_branch,
        },
        dto::AppConfig,
        export::export,
        mirror::ApprovalDecision,
        model::delete_model,
    },
    get_app, reset_app, run_boundary_async, run_boundary_sync,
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

#[tokio::test]
async fn test_path_sanitization_and_traversal_rejection() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let root = temp_dir.path();

    let valid_subpath = root.join("conv_123");
    let valid_str = valid_subpath.to_str().ok_or("invalid utf8 path")?;

    // Test valid init
    let mut cfg = create_test_config(&temp_dir);
    cfg.models_dir = Some(valid_str.to_owned());
    init_app(cfg.clone()).await?;
    let sanitized =
        flm_config::security::sanitize_path(root, valid_str).map_err(|e| e.to_string())?;
    // macOS tempdirs sit behind the `/var` -> `/private/var` symlink; sanitize_path canonicalizes.
    assert!(sanitized.starts_with(root) || sanitized.starts_with(root.canonicalize()?));

    cfg.models_dir = Some("../foo".to_owned());
    assert!(matches!(
        init_app(cfg.clone()).await,
        Err(ChatError::Internal { .. })
    ));

    cfg.models_dir = Some("/etc/passwd".to_owned());
    assert!(matches!(
        init_app(cfg.clone()).await,
        Err(ChatError::Internal { .. })
    ));

    cfg.models_dir = Some("..".to_owned());
    assert!(matches!(
        init_app(cfg.clone()).await,
        Err(ChatError::Internal { .. })
    ));

    cfg.models_dir = Some("foo/../../bar".to_owned());
    assert!(matches!(
        init_app(cfg.clone()).await,
        Err(ChatError::Internal { .. })
    ));

    #[cfg(unix)]
    {
        let outside_dir = tempfile::tempdir()?;
        let rogue_symlink = root.join("rogue_symlink");
        std::os::unix::fs::symlink(outside_dir.path(), &rogue_symlink)?;
        let link_str = rogue_symlink.to_str().ok_or("invalid utf8 path")?;
        cfg.models_dir = Some(link_str.to_owned());
        assert!(matches!(
            init_app(cfg.clone()).await,
            Err(ChatError::Internal { .. })
        ));
    }

    let norm = flm_config::security::normalize_path(root);
    assert!(!norm.as_os_str().is_empty());

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_panic_boundaries_sync_and_async() -> Result<(), Box<dyn Error>> {
    let sync_panic_res: Result<(), ChatError> = run_boundary_sync(|| {
        std::panic::panic_any("deliberate sync panic payload");
    });
    assert!(matches!(
        sync_panic_res,
        Err(ChatError::Internal { details }) if details.contains("deliberate sync panic")
    ));

    let sync_ok_res = run_boundary_sync(|| Ok(42_u32))?;
    assert_eq!(sync_ok_res, 42);

    let async_panic_res: Result<(), ChatError> = run_boundary_async(|| async {
        std::panic::panic_any("deliberate async panic payload");
    })
    .await;
    assert!(matches!(
        async_panic_res,
        Err(ChatError::Internal { details }) if details.contains("deliberate async panic")
    ));

    let async_ok_res = run_boundary_async(|| async { Ok("success".to_owned()) }).await?;
    assert_eq!(async_ok_res, "success");
    Ok(())
}

#[tokio::test]
async fn test_app_lifecycle_and_crud() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    assert!(matches!(get_app(), Err(ChatError::Internal { .. })));

    let temp_dir = tempfile::tempdir()?;
    let cfg = create_test_config(&temp_dir);
    init_app(cfg).await?;
    assert!(get_app().is_ok());

    let caps = capabilities().await?;
    assert!(caps.max_context_length > 0);

    let conv_id = create_conversation("assistant".to_owned()).await?;
    assert_ne!(conv_id, "");

    let summaries = list_conversations(Page {
        offset: 0,
        limit: 10,
    })
    .await?;
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].id.0, conv_id);

    let fetched = get_conversation(conv_id.clone()).await?;
    assert_eq!(fetched.id.0, conv_id);

    delete_conversation(conv_id).await?;
    let summaries_after = list_conversations(Page {
        offset: 0,
        limit: 10,
    })
    .await?;
    assert_eq!(summaries_after.len(), 0);

    reset_app();
    assert!(matches!(get_app(), Err(ChatError::Internal { .. })));
    Ok(())
}

#[tokio::test]
async fn test_branching_and_export() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    let cfg = create_test_config(&temp_dir);
    init_app(cfg).await?;

    let conv_id = create_conversation("assistant".to_owned()).await?;
    let fetched = get_conversation(conv_id.clone()).await?;

    set_branch(conv_id.clone(), fetched.active_branch.0.clone()).await?;

    let jsonl_bytes = export(conv_id.clone(), ExportFormat::Jsonl).await?;
    let imported = flm_chat::import_from_jsonl(&jsonl_bytes)?;
    assert!(imported.report.is_lossless());

    let md_bytes = export(conv_id.clone(), ExportFormat::Markdown).await?;
    assert_ne!(md_bytes.len(), 0);

    delete_conversation(conv_id).await?;
    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_control_error_handling() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();
    let temp_dir = tempfile::tempdir()?;
    let cfg = create_test_config(&temp_dir);
    init_app(cfg).await?;

    assert!(matches!(
        delete_model(String::new()).await,
        Err(ChatError::MalformedId { .. })
    ));
    assert!(delete_model("edge0-8b".to_owned()).await.is_ok());

    assert!(matches!(
        stop(String::new()).await,
        Err(ChatError::MalformedId { .. })
    ));
    assert!(matches!(
        stop("turn_inactive".to_owned()).await,
        Err(ChatError::Cancelled { .. })
    ));

    assert!(matches!(
        respond_to_approval(String::new(), ApprovalDecision::AllowOnce).await,
        Err(ChatError::MalformedId { .. })
    ));
    assert!(matches!(
        respond_to_approval("req_unknown".to_owned(), ApprovalDecision::AllowOnce).await,
        Err(ChatError::MalformedId { .. })
    ));

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_on_android_trim_memory_ffi_bridge() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let json = flm_ffi::api::app::on_android_trim_memory(20)?;
    let report: flm_runtime::MemoryTrimReport = serde_json::from_str(&json)?;
    assert!(report.active_generation_preserved);

    let invalid_res = flm_ffi::api::app::on_android_trim_memory(999);
    assert!(matches!(invalid_res, Err(ChatError::Internal { .. })));

    reset_app();
    Ok(())
}

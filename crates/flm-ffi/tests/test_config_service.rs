// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for FFI configuration service (`api/config.rs`).
//!
//! Verifies:
//! - apply -> snapshot -> stream event ordering (TODO L69.C.1).
//! - Reactive broadcast delivery on patch mutations.
//! - Preservation of previous valid state when invalid patches are rejected.
//! - Failure reporting when app is uninitialized.
#![cfg(test)]

use std::{error::Error, sync::Arc, time::Duration};

use flm_agent::{DirectiveKind, MockScriptBackend, ScriptDirective};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ConfigPatch, ConfigService, DEFAULT_MODEL_NAME,
    MemoryConfigStore, ModelStatus, PresetId, SessionExecutionMode, UserInput, events::ChatEvent,
};
use flm_config::TtsResponseMode;
use flm_ffi::{
    api::{
        chat::respond_to_approval,
        config::{config_apply, config_snapshot},
    },
    reset_app, set_app, set_custom_backend,
    state::get_or_create_backend,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const BACKEND_LOCAL: &str = "local";
const BACKEND_CUSTOM_CLUSTER: &str = "remote-cluster";
const NONEXISTENT_MCP_SERVER: &str = "nonexistent_server_id";
const WAIT_TIMEOUT_MS: u64 = 1000;
const ALLOWED_MODEL_ALPHA: &str = "model-alpha";
const ALLOWED_MODEL_BETA: &str = "model-beta";

async fn setup_test_app(temp_dir: &tempfile::TempDir) -> Result<Arc<ChatApp>, Box<dyn Error>> {
    let mem_store = Arc::new(MemoryConfigStore::new());
    let loader = flm_config::ConfigLoader::with_store(mem_store);
    let config_service = Arc::new(ConfigService::new(loader)?);

    let chat_cfg = ChatConfig::new(temp_dir.path()).with_config_service(config_service);
    let backend = get_or_create_backend();
    let app = Arc::new(ChatApp::open(chat_cfg, backend).await?);
    set_app(Arc::clone(&app));
    Ok(app)
}

#[tokio::test]
async fn test_config_apply_snapshot_and_stream_ordering() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let app = setup_test_app(&temp_dir).await?;
    let mut rx = app.config_service().subscribe();

    // 1. Initial snapshot check
    let initial_snap = config_snapshot()?;
    assert_eq!(initial_snap.config.routing.default, BACKEND_LOCAL);

    // 2. Apply patch 1: DefaultBackend
    let snap_1 = config_apply(ConfigPatch::DefaultBackend(
        BACKEND_CUSTOM_CLUSTER.to_owned(),
    ))
    .await?;
    assert_eq!(snap_1.config.routing.default, BACKEND_CUSTOM_CLUSTER);

    // Verify snapshot matches apply output
    let current_snap_1 = config_snapshot()?;
    assert_eq!(current_snap_1, snap_1);

    // Verify stream received event matching apply output in exact order
    let stream_event_1 =
        tokio::time::timeout(Duration::from_millis(WAIT_TIMEOUT_MS), rx.recv()).await??;
    assert_eq!(stream_event_1, snap_1);
    assert_eq!(
        stream_event_1.config.routing.default,
        BACKEND_CUSTOM_CLUSTER
    );

    // 3. Apply patch 2: TtsResponseMode
    let snap_2 = config_apply(ConfigPatch::TtsResponseMode(TtsResponseMode::AlwaysEnabled)).await?;
    assert_eq!(
        snap_2.config.voice.tts_response_mode,
        TtsResponseMode::AlwaysEnabled
    );

    let current_snap_2 = config_snapshot()?;
    assert_eq!(current_snap_2, snap_2);

    let stream_event_2 =
        tokio::time::timeout(Duration::from_millis(WAIT_TIMEOUT_MS), rx.recv()).await??;
    assert_eq!(stream_event_2, snap_2);

    // 4. Apply patch 3: DefaultSessionMode
    let snap_3 = config_apply(ConfigPatch::DefaultSessionMode(
        SessionExecutionMode::Anonymous,
    ))
    .await?;
    assert_eq!(
        snap_3.config.execution.default_mode,
        SessionExecutionMode::Anonymous
    );

    let current_snap_3 = config_snapshot()?;
    assert_eq!(current_snap_3, snap_3);

    let stream_event_3 =
        tokio::time::timeout(Duration::from_millis(WAIT_TIMEOUT_MS), rx.recv()).await??;
    assert_eq!(stream_event_3, snap_3);

    // 5. Apply patch 4: AllowedModels
    let allowed_models = vec![
        ALLOWED_MODEL_ALPHA.to_owned(),
        ALLOWED_MODEL_BETA.to_owned(),
    ];
    let snap_4 = config_apply(ConfigPatch::AllowedModels(allowed_models.clone())).await?;
    assert_eq!(snap_4.config.routing.allowed_models, allowed_models);

    let current_snap_4 = config_snapshot()?;
    assert_eq!(current_snap_4, snap_4);

    let stream_event_4 =
        tokio::time::timeout(Duration::from_millis(WAIT_TIMEOUT_MS), rx.recv()).await??;
    assert_eq!(stream_event_4, snap_4);

    // 6. Apply patch 5: AllowAgentConfigEdit
    let snap_5 = config_apply(ConfigPatch::AllowAgentConfigEdit(true)).await?;
    assert!(snap_5.config.tools.allow_agent_config_edit);

    let current_snap_5 = config_snapshot()?;
    assert_eq!(current_snap_5, snap_5);

    let stream_event_5 =
        tokio::time::timeout(Duration::from_millis(WAIT_TIMEOUT_MS), rx.recv()).await??;
    assert_eq!(stream_event_5, snap_5);

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_config_apply_validation_failure_preserves_state_and_emits_no_stream()
-> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let app = setup_test_app(&temp_dir).await?;
    let mut rx = app.config_service().subscribe();

    let before_snap = config_snapshot()?;

    // Attempt invalid patch: enable non-existent MCP server
    let err = config_apply(ConfigPatch::McpServerEnabled {
        server_id: NONEXISTENT_MCP_SERVER.to_owned(),
        enabled: true,
    })
    .await;
    assert!(err.is_err());

    // Snapshot remains identical to before_snap
    let after_snap = config_snapshot()?;
    assert_eq!(after_snap, before_snap);

    // No event should be emitted on error
    assert!(rx.try_recv().is_err());

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_config_uninitialized_app_fails_loudly() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    assert!(config_snapshot().is_err());
    assert!(
        config_apply(ConfigPatch::DefaultBackend(
            BACKEND_CUSTOM_CLUSTER.to_owned()
        ))
        .await
        .is_err()
    );

    Ok(())
}

#[tokio::test]
async fn test_config_snapshot_dto_store_description_and_ext_table() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let app = setup_test_app(&temp_dir).await?;
    assert_ne!(app.presets().read().await.list().len(), 0);

    // Apply a declared ext key and an undeclared ext key
    let declared_key = flm_config::ext::ExtKeyName::parse("ui.theme_mode")?;
    let snap_theme = config_apply(ConfigPatch::ExtSet {
        key: declared_key,
        value: toml::Value::String("dark".to_owned()),
    })
    .await?;
    assert!(
        flm_config::ext_registry::UI_THEME_MODE
            .get(&snap_theme.config.ext)?
            .is_some()
    );

    let undeclared_key = flm_config::ext::ExtKeyName::parse("custom.experiment")?;
    let snap = config_apply(ConfigPatch::ExtSet {
        key: undeclared_key,
        value: toml::Value::Boolean(true),
    })
    .await?;

    let dto = flm_ffi::api::config::snapshot_to_dto(&snap)?;
    assert_eq!(dto.store_description, "Memory (memory://user)");

    let ext_theme = dto.ext_entries.iter().find(|e| e.key == "ui.theme_mode");
    assert!(ext_theme.is_some());
    assert!(ext_theme.unwrap().is_declared);
    assert_eq!(ext_theme.unwrap().value_display, "dark");

    let ext_custom = dto
        .ext_entries
        .iter()
        .find(|e| e.key == "custom.experiment");
    assert!(ext_custom.is_some());
    assert!(!ext_custom.unwrap().is_declared);
    assert_eq!(ext_custom.unwrap().value_display, "true");

    reset_app();
    Ok(())
}

const MOCK_TOOL_CALL_ROLLBACK: &str = concat!(
    "<tool_call>{\"name\": \"config_set\", \"arguments\": {",
    "\"key\": \"sampling.temperature\", \"value\": 99.0, ",
    "\"reason\": \"test invalid temperature\"",
    "}}</tool_call>"
);
const MOCK_TOOL_CALL_SUCCESS: &str = concat!(
    "<tool_call>{\"name\": \"config_set\", \"arguments\": {",
    "\"key\": \"sampling.temperature\", \"value\": 0.42, ",
    "\"reason\": \"tune temperature for precision\"",
    "}}</tool_call>"
);
const MOCK_FOLLOWUP_REPLY: &str = "Proceeding after tool result.";

fn script_for_tool_call(tool_call_text: &str, followup_text: &str) -> Vec<ScriptDirective> {
    vec![
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(tool_call_text.to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(followup_text.to_owned()),
            ..Default::default()
        },
        ScriptDirective {
            emit: Some(DirectiveKind::Done),
            ..Default::default()
        },
    ]
}

async fn setup_test_app_with_mock(
    temp_dir: &tempfile::TempDir,
    directives: Vec<ScriptDirective>,
) -> Result<Arc<ChatApp>, Box<dyn Error>> {
    set_custom_backend(Arc::new(MockScriptBackend::new(directives)));
    let mem_store = Arc::new(MemoryConfigStore::new());
    let loader = flm_config::ConfigLoader::with_store(mem_store);
    let config_service = Arc::new(ConfigService::new(loader)?);

    let mut chat_cfg = ChatConfig::new(temp_dir.path()).with_config_service(config_service);
    chat_cfg.auto_title = false;
    let backend = get_or_create_backend();
    let app = Arc::new(ChatApp::open(chat_cfg, backend).await?);
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    set_app(Arc::clone(&app));
    Ok(app)
}

#[tokio::test]
async fn test_config_approval_rollback_diagnostic_reaches_tool_result() -> Result<(), Box<dyn Error>>
{
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let app = setup_test_app_with_mock(
        &temp_dir,
        script_for_tool_call(MOCK_TOOL_CALL_ROLLBACK, MOCK_FOLLOWUP_REPLY),
    )
    .await?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id, UserInput::text("set temperature high"))
        .await?;

    let mut approval_requested = false;
    let mut tool_result_seen = false;
    let mut rollback_diagnostic_verified = false;

    while let Some(event) = stream.next().await {
        match event {
            ChatEvent::ApprovalRequest {
                id,
                ref tool,
                ref config_preview,
                ..
            } => {
                assert_eq!(tool.as_str(), "config_set");
                let preview = config_preview
                    .as_ref()
                    .expect("config preview must be present for config_set");
                assert_eq!(preview.key, "sampling.temperature");
                assert!(preview.after.contains("99"));
                assert_eq!(preview.reason.as_deref(), Some("test invalid temperature"));
                approval_requested = true;

                // User approves via FFI respond_to_approval entrypoint
                respond_to_approval(id.to_string(), ApprovalDecision::AllowOnce).await?;
            }
            ChatEvent::ToolResult {
                ok, ref preview, ..
            } => {
                tool_result_seen = true;
                assert!(!ok, "tool execution must fail for invalid config patch");
                assert!(
                    preview.contains("rollback completed"),
                    "preview must contain rollback text, got: {preview}"
                );
                assert!(
                    preview.contains("Reverted to prior valid state"),
                    "preview must mention reversion, got: {preview}"
                );
                rollback_diagnostic_verified = true;
            }
            ChatEvent::Done { .. } => {
                break;
            }
            _ => {}
        }
    }

    assert!(approval_requested, "ApprovalRequest event must be emitted");
    assert!(tool_result_seen, "ToolResult event must be emitted");
    assert!(
        rollback_diagnostic_verified,
        "Rollback diagnostic must reach ToolResult"
    );

    // Verify config state was not changed
    let snap = config_snapshot()?;
    assert!((snap.config.sampling.temperature.get() - 99.0).abs() > f64::EPSILON);

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_config_approval_success_applied() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let app = setup_test_app_with_mock(
        &temp_dir,
        script_for_tool_call(MOCK_TOOL_CALL_SUCCESS, MOCK_FOLLOWUP_REPLY),
    )
    .await?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id, UserInput::text("set temperature focused"))
        .await?;

    let mut approval_requested = false;
    let mut tool_result_success = false;

    while let Some(event) = stream.next().await {
        match event {
            ChatEvent::ApprovalRequest {
                id,
                ref tool,
                ref config_preview,
                ..
            } => {
                assert_eq!(tool.as_str(), "config_set");
                let preview = config_preview
                    .as_ref()
                    .expect("config preview must be present for config_set");
                assert_eq!(preview.key, "sampling.temperature");
                assert!(preview.after.contains("0.42"));
                approval_requested = true;

                // User approves via FFI respond_to_approval entrypoint
                respond_to_approval(id.to_string(), ApprovalDecision::AllowOnce).await?;
            }
            ChatEvent::ToolResult { ok, .. } => {
                tool_result_success = ok;
            }
            ChatEvent::Done { .. } => {
                break;
            }
            _ => {}
        }
    }

    assert!(approval_requested, "ApprovalRequest event must be emitted");
    assert!(tool_result_success, "ToolResult must succeed");

    let snap = config_snapshot()?;
    assert!(
        (snap.config.sampling.temperature.get() - 0.42).abs() < 1e-6,
        "expected 0.42, got: {}",
        snap.config.sampling.temperature.get()
    );

    reset_app();
    Ok(())
}

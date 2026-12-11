// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end Gate R test for `ChatApp` model-catalogue and tier mutators
//! (`upsert_remote_catalogue_model`, `remove_remote_catalogue_model`, `assign_active_tier_model`,
//! `set_os_system_catalogue_model_enabled`, and `set_model_size_tier_tag`) proving comment
//! preservation, exclusive slot transitions, sibling preservation, corrupted-file safety,
//! and strict isolation of `agent.local.toml` secrets (`api_key = "sk-local-secret-do-not-leak"`).
#![cfg(test)]

use std::{collections::BTreeSet, path::PathBuf, sync::Arc};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount, TokenEvent,
};
use flm_chat::{ChatApp, ChatConfig, ChatError, ConfigService, scripts::ScriptScheduler};
use flm_config::{
    ConfigLoader, ConfigPatch, FlmConfig, HeartbeatConfig, LayerPaths, RemoteModelEntryConfig,
    tiers::{CloudProviderPreset, ModelTierSlot},
};

const LOCAL_SECRET_API_KEY: &str = "sk-local-secret-do-not-leak";
const TOP_COMMENT: &str = "# Top-level user comment in agent.toml";
const SECTION_COMMENT: &str = "# User model_tiers comment in agent.toml";
const SIBLING_COMMENT: &str = "# Sibling cloud model comment in agent.toml";
const SIBLING_ID: &str = "open_ai/gpt-4.1";
const TARGET_ID: &str = "anthropic/claude-sonnet-4-5";
const LOCAL_OVERRIDE_MODEL_ID: &str = "mistral/local-dev-override";
const OS_ANDROID_ID: &str = "os/android-gemini-nano";
const LOCAL_WEIGHTS_ID: &str = "qwen3.5-4b";

const USER_AGENT_TOML: &str = "\
# Top-level user comment in agent.toml
[routing]
default = \"local\"

[model_tiers]
# User model_tiers comment in agent.toml
smart_scheduler_enabled = true

# Sibling cloud model comment in agent.toml
[[model_tiers.remote_models]]
id = \"open_ai/gpt-4.1\"
preset = \"open_ai\"
endpoint_url = \"https://api.openai.com/v1\"
remote_model_id = \"gpt-4.1\"
api_key = \"env:OPENAI_API_KEY\"
";

const LOCAL_OVERRIDE_TOML: &str = "\
[server]
api_key = \"sk-local-secret-do-not-leak\"

[[backends.remote]]
id = \"local-dev\"
endpoint = \"https://api.openai.com/v1\"
default_model = \"gpt-4.1\"
api_key = \"sk-local-secret-do-not-leak\"

[[model_tiers.remote_models]]
id = \"mistral/local-dev-override\"
preset = \"mistral\"
endpoint_url = \"https://api.mistral.ai/v1\"
remote_model_id = \"mistral-large-latest\"
api_key = \"sk-local-secret-do-not-leak\"
";

#[derive(Debug, Clone)]
struct NoopTestBackend {
    caps: BackendCaps,
}

impl NoopTestBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
        }
    }
}

#[derive(Debug)]
struct EmptyStreamHandle;

impl flm_agent::backend::GenerationHandle for EmptyStreamHandle {
    fn next_event(&mut self) -> flm_agent::backend::NextEventFuture<'_> {
        Box::pin(async { None::<TokenEvent> })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for NoopTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async {
            let handle: Box<dyn flm_agent::backend::GenerationHandle> = Box::new(EmptyStreamHandle);
            Ok(handle)
        })
    }
}

fn assert_comments_preserved_and_no_secret_leak(raw_user_toml: &str, step_label: &str) {
    assert!(
        !raw_user_toml.contains(LOCAL_SECRET_API_KEY),
        "{step_label} must NEVER write agent.local.toml secrets into agent.toml:\n{raw_user_toml}"
    );
    assert!(
        !raw_user_toml.contains(LOCAL_OVERRIDE_MODEL_ID),
        "{step_label} must NEVER copy agent.local.toml remote models into agent.toml:\n{raw_user_toml}"
    );
    for comment in [TOP_COMMENT, SECTION_COMMENT, SIBLING_COMMENT] {
        assert!(
            raw_user_toml.contains(comment),
            "expected `{comment}` to survive {step_label}:\n{raw_user_toml}"
        );
    }
}

#[tokio::test]
async fn test_chat_app_remote_catalogue_upsert_and_remove_preserve_comments_and_never_leak_secrets()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let workdir = temp.path().join("workspace");
    let store_dir = temp.path().join("store");
    let user_toml_path = temp.path().join("user").join("agent.toml");
    std::fs::create_dir_all(workdir.join(".flm"))?;
    std::fs::create_dir_all(&store_dir)?;
    std::fs::create_dir_all(
        user_toml_path
            .parent()
            .expect("user_toml_path parent exists"),
    )?;
    std::fs::write(&user_toml_path, USER_AGENT_TOML)?;
    std::fs::write(
        workdir.join(".flm").join("agent.local.toml"),
        LOCAL_OVERRIDE_TOML,
    )?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path.clone()))
        .with_workdir(workdir.clone())
        .with_workspace_trusted(true)
        .with_env_prefix(None);
    let config_service = Arc::new(ConfigService::new(loader)?);

    let chat_cfg = ChatConfig::new(&store_dir)
        .with_workdir(&workdir)
        .with_config_service(Arc::clone(&config_service));
    let app = ChatApp::open(chat_cfg, Arc::new(NoopTestBackend::new())).await?;

    // 1. Upsert new model via ChatApp::upsert_remote_catalogue_model
    let mut entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-sonnet-4-5",
        Some("env:ANTHROPIC_API_KEY".to_owned()),
        Some("Claude Sonnet v1".to_owned()),
    )?;
    entry.context_window = Some(200_000);
    let returned_id = app
        .upsert_remote_catalogue_model(entry.clone(), Some(ModelTierSlot::LargeCloud))
        .await?;
    assert_eq!(returned_id, TARGET_ID);

    assert_comments_preserved_and_no_secret_leak(
        &std::fs::read_to_string(&user_toml_path)?,
        "upsert_remote_catalogue_model",
    );

    // 2. Update fields in-place & move active slot from LargeCloud -> SmallCloud
    entry.display_name = None;
    entry.context_window = Some(400_000);
    let updated_id = app
        .upsert_remote_catalogue_model(entry, Some(ModelTierSlot::SmallCloud))
        .await?;
    assert_eq!(updated_id, TARGET_ID);

    let raw_after_update = std::fs::read_to_string(&user_toml_path)?;
    assert!(
        !raw_after_update.contains("display_name"),
        "clearing display_name = None must remove key from agent.toml:\n{raw_after_update}"
    );
    let parsed_user_after_update = FlmConfig::from_toml(&raw_after_update)?;
    assert_eq!(parsed_user_after_update.model_tiers.remote_models.len(), 2);
    assert_eq!(
        parsed_user_after_update
            .model_tiers
            .active
            .get(ModelTierSlot::SmallCloud),
        Some(TARGET_ID)
    );
    assert_eq!(
        parsed_user_after_update
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        None
    );

    // 3. Exercise adjacent mutators (`assign_active_tier_model`, `set_os_system_catalogue_model_enabled`, `set_model_size_tier_tag`)
    assert_adjacent_mutators_preserve_comments_and_never_leak_secrets(&app, &user_toml_path)
        .await?;

    // 4. Remove target model & verify corrupted-file recovery never leaks secrets
    assert_remove_and_corrupted_file_safety(&app, &user_toml_path).await?;

    Ok(())
}

async fn assert_adjacent_mutators_preserve_comments_and_never_leak_secrets(
    app: &ChatApp,
    user_toml_path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let roster_tiny = app
        .assign_active_tier_model(ModelTierSlot::Tiny, Some(OS_ANDROID_ID.to_owned()))
        .await?;
    assert_eq!(roster_tiny.get(ModelTierSlot::Tiny), Some(OS_ANDROID_ID));
    let roster_moved = app
        .assign_active_tier_model(ModelTierSlot::Small, Some(OS_ANDROID_ID.to_owned()))
        .await?;
    assert_eq!(roster_moved.get(ModelTierSlot::Tiny), None);
    assert_eq!(roster_moved.get(ModelTierSlot::Small), Some(OS_ANDROID_ID));
    assert_comments_preserved_and_no_secret_leak(
        &std::fs::read_to_string(user_toml_path)?,
        "assign_active_tier_model",
    );

    let disabled = app
        .set_os_system_catalogue_model_enabled(OS_ANDROID_ID, false)
        .await?;
    assert!(!disabled);
    assert_comments_preserved_and_no_secret_leak(
        &std::fs::read_to_string(user_toml_path)?,
        "set_os_system_catalogue_model_enabled(false)",
    );
    let parsed_after_os_disable = FlmConfig::from_toml(&std::fs::read_to_string(user_toml_path)?)?;
    assert_eq!(
        parsed_after_os_disable
            .model_tiers
            .active
            .get(ModelTierSlot::Small),
        None
    );

    app.set_model_size_tier_tag(LOCAL_WEIGHTS_ID, ModelTierSlot::Small)
        .await?;
    app.set_model_size_tier_tag(SIBLING_ID, ModelTierSlot::LargeCloud)
        .await?;
    assert_comments_preserved_and_no_secret_leak(
        &std::fs::read_to_string(user_toml_path)?,
        "set_model_size_tier_tag",
    );
    let parsed_after_tags = FlmConfig::from_toml(&std::fs::read_to_string(user_toml_path)?)?;
    assert!(
        parsed_after_tags
            .model_tiers
            .local_tags
            .get(LOCAL_WEIGHTS_ID)
            .is_some_and(|t| t.candidate_tiers == BTreeSet::from([ModelTierSlot::Small]))
    );
    assert!(
        parsed_after_tags
            .model_tiers
            .find_remote_model(SIBLING_ID)
            .is_some_and(|r| r.candidate_tiers == BTreeSet::from([ModelTierSlot::LargeCloud]))
    );
    Ok(())
}

async fn assert_remove_and_corrupted_file_safety(
    app: &ChatApp,
    user_toml_path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let removed = app.remove_remote_catalogue_model(TARGET_ID).await?;
    assert!(removed);
    let removed_again = app.remove_remote_catalogue_model(TARGET_ID).await?;
    assert!(!removed_again);
    let removed_local_only = app
        .remove_remote_catalogue_model(LOCAL_OVERRIDE_MODEL_ID)
        .await?;
    assert!(!removed_local_only);

    let user_raw_after_remove = std::fs::read_to_string(user_toml_path)?;
    assert_comments_preserved_and_no_secret_leak(
        &user_raw_after_remove,
        "remove_remote_catalogue_model",
    );
    assert!(!user_raw_after_remove.contains(TARGET_ID));

    let parsed_user_final = FlmConfig::from_toml(&user_raw_after_remove)?;
    assert_eq!(parsed_user_final.model_tiers.remote_models.len(), 1);
    assert_eq!(
        parsed_user_final.model_tiers.remote_models[0].resolved_id(),
        SIBLING_ID
    );
    assert_eq!(
        parsed_user_final
            .model_tiers
            .active
            .get(ModelTierSlot::SmallCloud),
        None
    );

    // Corrupt `agent.toml` on disk and verify `remove_remote_catalogue_model(LOCAL_OVERRIDE_MODEL_ID)`
    // returns `false` AND `assign_active_tier_model` heals without leaking `sk-local-secret-do-not-leak`!
    std::fs::write(
        user_toml_path,
        "[routing]\ndefault = \"local\"\nbroken = [[[\n",
    )?;
    let removed_on_corrupt = app
        .remove_remote_catalogue_model(LOCAL_OVERRIDE_MODEL_ID)
        .await?;
    assert!(!removed_on_corrupt);
    assert!(
        !std::fs::read_to_string(user_toml_path)?.contains(LOCAL_SECRET_API_KEY),
        "remove_remote_catalogue_model on corrupted agent.toml must never leak secrets"
    );

    app.assign_active_tier_model(ModelTierSlot::Tiny, Some("qwen3.5-0.8b".to_owned()))
        .await?;
    let healed_raw = std::fs::read_to_string(user_toml_path)?;
    assert!(
        !healed_raw.contains(LOCAL_SECRET_API_KEY),
        "assign_active_tier_model on corrupted agent.toml must never leak secrets:\n{healed_raw}"
    );
    assert!(
        !healed_raw.contains(LOCAL_OVERRIDE_MODEL_ID),
        "assign_active_tier_model on corrupted agent.toml must never copy local override models:\n{healed_raw}"
    );
    Ok(())
}

async fn open_test_app_with_local_override(
    temp: &tempfile::TempDir,
    extra_agent_cfg: Option<FlmConfig>,
) -> Result<(ChatApp, PathBuf, PathBuf), Box<dyn std::error::Error>> {
    let workdir = temp.path().join("workspace");
    let store_dir = temp.path().join("store");
    let user_toml_path = temp.path().join("user").join("agent.toml");
    std::fs::create_dir_all(workdir.join(".flm"))?;
    std::fs::create_dir_all(&store_dir)?;
    std::fs::create_dir_all(
        user_toml_path
            .parent()
            .expect("user_toml_path parent exists"),
    )?;
    std::fs::write(&user_toml_path, USER_AGENT_TOML)?;
    std::fs::write(
        workdir.join(".flm").join("agent.local.toml"),
        LOCAL_OVERRIDE_TOML,
    )?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path.clone()))
        .with_workdir(workdir.clone())
        .with_workspace_trusted(true)
        .with_env_prefix(None);
    let config_service = Arc::new(ConfigService::new(loader)?);
    let mut chat_cfg = ChatConfig::new(&store_dir)
        .with_workdir(&workdir)
        .with_config_service(config_service);
    if let Some(agent_cfg) = extra_agent_cfg {
        chat_cfg = chat_cfg.with_agent_config(agent_cfg);
    }
    let app = ChatApp::open(chat_cfg, Arc::new(NoopTestBackend::new())).await?;
    Ok((app, workdir, user_toml_path))
}

#[tokio::test]
async fn test_chat_app_assign_active_tier_model_rejects_local_checkpoint_in_cloud_slot()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let (app, _workdir, user_toml_path) = open_test_app_with_local_override(&temp, None).await?;

    let small_cloud_err = app
        .assign_active_tier_model(ModelTierSlot::SmallCloud, Some(LOCAL_WEIGHTS_ID.to_owned()))
        .await;
    assert!(
        matches!(small_cloud_err, Err(ChatError::InvalidArgument { .. })),
        "local checkpoint in SmallCloud must fail with InvalidArgument, got: {small_cloud_err:?}"
    );

    let large_cloud_err = app
        .assign_active_tier_model(ModelTierSlot::LargeCloud, Some(LOCAL_WEIGHTS_ID.to_owned()))
        .await;
    assert!(
        matches!(large_cloud_err, Err(ChatError::InvalidArgument { .. })),
        "local checkpoint in LargeCloud must fail with InvalidArgument, got: {large_cloud_err:?}"
    );

    let local_slot_cloud_err = app
        .assign_active_tier_model(ModelTierSlot::Tiny, Some(SIBLING_ID.to_owned()))
        .await;
    assert!(
        matches!(local_slot_cloud_err, Err(ChatError::InvalidArgument { .. })),
        "cloud model in Tiny slot must fail with InvalidArgument, got: {local_slot_cloud_err:?}"
    );

    let local_only_tag_err = app
        .set_model_size_tier_tag(LOCAL_OVERRIDE_MODEL_ID, ModelTierSlot::LargeCloud)
        .await;
    assert!(
        local_only_tag_err.is_err(),
        "tagging agent.local.toml-only cloud model must fail rather than polluting local_tags: {local_only_tag_err:?}"
    );

    assert_comments_preserved_and_no_secret_leak(
        &std::fs::read_to_string(&user_toml_path)?,
        "assign_active_tier_model locality rejections",
    );
    Ok(())
}

#[tokio::test]
async fn test_chat_app_salvage_toml_recovery_never_leaks_local_secrets_and_respects_allow_agent_config_edit()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let (app, _workdir, user_toml_path) = open_test_app_with_local_override(&temp, None).await?;

    // 1. Disable `allow_agent_config_edit = false` and verify `recover_all_storage_and_configs`
    //    respects the gate AND never writes `agent.local.toml` secrets to `agent.toml`!
    app.config_service()
        .apply(ConfigPatch::AllowAgentConfigEdit(false))
        .await?;
    let before_denied_raw = std::fs::read_to_string(&user_toml_path)?;
    assert_comments_preserved_and_no_secret_leak(&before_denied_raw, "AllowAgentConfigEdit(false)");

    let broken_toml = temp.path().join("broken_recovery_agent.toml");
    std::fs::write(
        &broken_toml,
        "<<<<<<< HEAD\n[sampling]\ntemperature = 0.17\nbroken_line =\n",
    )?;
    let denied_summary = app
        .recover_all_storage_and_configs(Some(&broken_toml))
        .await?;
    assert!(
        denied_summary.config_keys_salvaged.is_empty(),
        "when allow_agent_config_edit = false, no config keys may be persisted: {denied_summary:?}"
    );
    let after_denied_raw = std::fs::read_to_string(&user_toml_path)?;
    assert_eq!(
        after_denied_raw, before_denied_raw,
        "agent.toml must remain untouched when allow_agent_config_edit = false"
    );

    // 2. Re-enable `allow_agent_config_edit = true` and verify `salvage_toml_recovery_file`
    //    salvages ONLY user-layer keys (`temperature = 0.17`) without ever leaking `sk-local-secret-do-not-leak`!
    app.config_service()
        .apply(ConfigPatch::AllowAgentConfigEdit(true))
        .await?;
    let allowed_summary = app
        .recover_all_storage_and_configs(Some(&broken_toml))
        .await?;
    assert!(
        allowed_summary
            .config_keys_salvaged
            .iter()
            .any(|k| k == "sampling"),
        "expected [sampling] to be salvaged when allow_agent_config_edit = true: {allowed_summary:?}"
    );
    let after_allowed_raw = std::fs::read_to_string(&user_toml_path)?;
    assert!(
        !after_allowed_raw.contains(LOCAL_SECRET_API_KEY),
        "salvage_toml_recovery_file must NEVER write agent.local.toml secrets into agent.toml:\n{after_allowed_raw}"
    );
    assert!(
        !after_allowed_raw.contains(LOCAL_OVERRIDE_MODEL_ID),
        "salvage_toml_recovery_file must NEVER copy agent.local.toml remote models into agent.toml:\n{after_allowed_raw}"
    );
    let persisted_cfg = FlmConfig::from_toml(&after_allowed_raw)?;
    assert!((persisted_cfg.sampling.temperature.get() - 0.17).abs() < 1e-6);
    assert_eq!(persisted_cfg.server.api_key, None);
    assert_eq!(
        app.config_snapshot().server.api_key.as_deref(),
        Some(LOCAL_SECRET_API_KEY),
        "in-memory snapshot must still resolve agent.local.toml secret"
    );
    Ok(())
}

#[tokio::test]
async fn test_chat_app_memory_vault_and_heartbeat_never_leak_local_secrets_or_strip_comments()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let hb_agent_cfg = FlmConfig {
        heartbeat: HeartbeatConfig {
            enabled: true,
            interval_secs: 300,
            checklist_path: Some(PathBuf::from(".flm/HEARTBEAT.md")),
            gatekeeper_script: None,
            quiet_hours_utc: None,
            target_conversation_id: "conv_hb_no_leak".to_owned(),
        },
        ..Default::default()
    };
    let (app, workdir, user_toml_path) =
        open_test_app_with_local_override(&temp, Some(hb_agent_cfg)).await?;

    std::fs::write(
        workdir.join(".flm").join("HEARTBEAT.md"),
        "# Checklist\n- [ ] URGENT: Verify zero secret leaks\n",
    )?;

    let attached = app
        .attach_workspace_memory_vault(&workdir)
        .map_err(std::io::Error::other)?;
    assert_eq!(attached, 0);
    assert_comments_preserved_and_no_secret_leak(
        &std::fs::read_to_string(&user_toml_path)?,
        "attach_workspace_memory_vault",
    );

    let scheduler = ScriptScheduler::open(app.store_dir())?;
    let now_ms = 12 * 3_600 * 1_000;
    let outcome = scheduler
        .evaluate_heartbeat_for_app(&app, &workdir, now_ms)
        .await?;
    assert!(outcome.enabled);
    assert!(outcome.escalated_to_inbox);
    assert_comments_preserved_and_no_secret_leak(
        &std::fs::read_to_string(&user_toml_path)?,
        "evaluate_heartbeat_for_app",
    );

    std::fs::write(
        workdir.join(".flm").join("HEARTBEAT.md"),
        "# Checklist\n- [ ] WAKE: Verify scheduler tick fallback\n",
    )?;
    let fired = app
        .tick_unified_scheduled_tasks(&scheduler, now_ms + 1_000)
        .await?;
    assert!(
        fired.iter().any(|id| id == "heartbeat_wake"),
        "tick_unified_scheduled_tasks must evaluate heartbeat via in-memory agent_config: {fired:?}"
    );
    assert_comments_preserved_and_no_secret_leak(
        &std::fs::read_to_string(&user_toml_path)?,
        "tick_unified_scheduled_tasks",
    );
    Ok(())
}

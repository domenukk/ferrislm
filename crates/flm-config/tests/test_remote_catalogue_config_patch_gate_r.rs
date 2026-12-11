// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R integration suite for surgical `ConfigPatch` remote catalogue and model-tier mutations
//! (`UpsertRemoteCatalogueModel`, `RemoveRemoteCatalogueModel`, `ModelTierSlotActive`,
//! `SetOsSystemCatalogueModelEnabled`, `SetModelSizeTierTag`, and
//! `HotReloadConfigEngine::remove_remote_catalogue_model`).
#![cfg(test)]

use std::collections::BTreeSet;

use flm_config::{
    ConfigLoader, ConfigPatch, FlmConfig, HotReloadConfigEngine, LayerPaths,
    RemoteModelEntryConfig,
    error::ConfigError,
    schema::SessionExecutionMode,
    tiers::{CloudProviderPreset, ModelTierSlot, ModelUseCaseTag},
};

const LOCAL_SECRET_API_KEY: &str = "sk-local-secret-do-not-leak";
const HEADER_COMMENT: &str = "# Personal agent.toml header comment — MUST SURVIVE";
const ROUTING_COMMENT: &str = "# Keep local routing default comment";
const TIERS_COMMENT: &str = "# Keep model_tiers section comment";
const SIBLING_COMMENT: &str = "# Keep sibling OpenAI model comment";
const SIBLING_MODEL_ID: &str = "open_ai/gpt-4.1";
const TARGET_MODEL_ID: &str = "anthropic/claude-sonnet-4-5";
const LOCAL_ONLY_MODEL_ID: &str = "mistral/codestral-local-override";
const LOCAL_TINY_MODEL_ID: &str = "os/apple-foundation-models";

const INITIAL_USER_AGENT_TOML: &str = "\
# Personal agent.toml header comment — MUST SURVIVE

[routing]
# Keep local routing default comment
default = \"local\"

[model_tiers]
# Keep model_tiers section comment
smart_scheduler_enabled = true

# Keep sibling OpenAI model comment
[[model_tiers.remote_models]]
id = \"open_ai/gpt-4.1\"
preset = \"open_ai\"
endpoint_url = \"https://api.openai.com/v1\"
remote_model_id = \"gpt-4.1\"
api_key = \"env:OPENAI_API_KEY\"
";

const WORKSPACE_AGENT_LOCAL_TOML: &str = "\
[server]
api_key = \"sk-local-secret-do-not-leak\"

[[backends.remote]]
id = \"local-secret-backend\"
endpoint = \"https://api.openai.com/v1\"
default_model = \"gpt-4.1\"
api_key = \"sk-local-secret-do-not-leak\"

[[model_tiers.remote_models]]
id = \"mistral/codestral-local-override\"
preset = \"mistral\"
endpoint_url = \"https://api.mistral.ai/v1\"
remote_model_id = \"codestral-latest\"
api_key = \"sk-local-secret-do-not-leak\"
";

#[test]
fn test_gate_r_remote_catalogue_patches_preserve_comments_siblings_and_never_leak_local_secrets()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let user_toml_path = temp.path().join("user_config").join("agent.toml");
    let workspace_dir = temp.path().join("workspace");
    let flm_dir = workspace_dir.join(".flm");
    std::fs::create_dir_all(
        user_toml_path
            .parent()
            .expect("user_toml_path has parent directory"),
    )?;
    std::fs::create_dir_all(&flm_dir)?;
    std::fs::write(&user_toml_path, INITIAL_USER_AGENT_TOML)?;
    std::fs::write(flm_dir.join("agent.local.toml"), WORKSPACE_AGENT_LOCAL_TOML)?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path.clone()))
        .with_workdir(workspace_dir)
        .with_workspace_trusted(true)
        .with_env_prefix(None);
    let engine = HotReloadConfigEngine::new(loader)?;

    let initial_snap = engine.current_snapshot();
    assert_eq!(
        initial_snap.config.server.api_key.as_deref(),
        Some(LOCAL_SECRET_API_KEY)
    );
    assert!(
        initial_snap
            .config
            .model_tiers
            .find_remote_model(SIBLING_MODEL_ID)
            .is_some()
    );
    assert!(
        initial_snap
            .config
            .model_tiers
            .find_remote_model(LOCAL_ONLY_MODEL_ID)
            .is_some()
    );

    // 1. Upsert a new remote catalogue model (`anthropic/claude-sonnet-4-5`) assigned to LargeCloud.
    let mut sonnet = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-sonnet-4-5",
        Some("env:ANTHROPIC_API_KEY".to_owned()),
        Some("Sonnet Initial".to_owned()),
    )?;
    sonnet.context_window = Some(200_000);
    sonnet.supports_vision = Some(true);
    let mut tags = BTreeSet::new();
    tags.insert(ModelUseCaseTag::Coding);
    sonnet.use_case_tags = tags;

    let snap_after_insert = engine.apply_patch(&ConfigPatch::UpsertRemoteCatalogueModel {
        entry: Box::new(sonnet.clone()),
        assign_active_tier: Some(ModelTierSlot::LargeCloud),
    })?;

    assert_eq!(
        snap_after_insert
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        Some(TARGET_MODEL_ID)
    );
    assert_eq!(snap_after_insert.config.model_tiers.remote_models.len(), 3);

    let disk_after_insert = std::fs::read_to_string(&user_toml_path)?;
    assert!(
        !disk_after_insert.contains(LOCAL_SECRET_API_KEY),
        "agent.local.toml secret must NEVER leak into agent.toml on upsert:\n{disk_after_insert}"
    );
    assert!(
        !disk_after_insert.contains(LOCAL_ONLY_MODEL_ID),
        "agent.local.toml remote model must NEVER be copied into agent.toml:\n{disk_after_insert}"
    );
    assert!(
        disk_after_insert.contains("supports_vision = true"),
        "expected optional field supports_vision in agent.toml after initial insert:\n{disk_after_insert}"
    );
    for comment in [
        HEADER_COMMENT,
        ROUTING_COMMENT,
        TIERS_COMMENT,
        SIBLING_COMMENT,
    ] {
        assert!(
            disk_after_insert.contains(comment),
            "expected comment `{comment}` to survive upsert, got:\n{disk_after_insert}"
        );
    }

    // 2. Upsert existing `anthropic/claude-sonnet-4-5` in-place, moving active slot from LargeCloud -> SmallCloud
    //    AND clearing `supports_vision` (`Some(true) -> None`) so the key is deleted from `agent.toml`.
    let mut sonnet_updated = sonnet;
    sonnet_updated.display_name = Some("Sonnet Updated".to_owned());
    sonnet_updated.context_window = Some(500_000);
    sonnet_updated.supports_vision = None;
    sonnet_updated.supports_audio = Some(true);

    let snap_after_update = engine.apply_patch(&ConfigPatch::UpsertRemoteCatalogueModel {
        entry: Box::new(sonnet_updated),
        assign_active_tier: Some(ModelTierSlot::SmallCloud),
    })?;
    let raw_after_update = std::fs::read_to_string(&user_toml_path)?;
    assert!(
        !raw_after_update.contains("supports_vision"),
        "clearing optional field Some(true) -> None must delete `supports_vision` key from agent.toml:\n{raw_after_update}"
    );
    let persisted_user_after_update = FlmConfig::from_toml(&raw_after_update)?;
    assert_eq!(
        persisted_user_after_update.model_tiers.remote_models.len(),
        2,
        "in-place upsert must update existing entry without duplicating"
    );
    let updated_entry = persisted_user_after_update
        .model_tiers
        .find_remote_model(TARGET_MODEL_ID)
        .expect("updated target entry present in user agent.toml");
    assert_eq!(
        updated_entry.display_name.as_deref(),
        Some("Sonnet Updated")
    );
    assert_eq!(updated_entry.context_window, Some(500_000));
    assert_eq!(updated_entry.supports_vision, None);
    assert_eq!(updated_entry.supports_audio, Some(true));
    assert_eq!(
        persisted_user_after_update
            .model_tiers
            .active
            .get(ModelTierSlot::SmallCloud),
        Some(TARGET_MODEL_ID)
    );
    assert_eq!(
        persisted_user_after_update
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        None,
        "moving sonnet from LargeCloud to SmallCloud must clear LargeCloud in persisted agent.toml"
    );
    assert_eq!(
        snap_after_update
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::SmallCloud),
        Some(TARGET_MODEL_ID)
    );
    assert_eq!(
        snap_after_update
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        None,
        "moving sonnet from LargeCloud to SmallCloud must clear LargeCloud in resolved snapshot"
    );

    // 3. Remove `anthropic/claude-sonnet-4-5` and verify comments, sibling entry, and zero secret leak.
    assert_remote_remove_preserves_comments_and_siblings(&engine, &user_toml_path)?;
    Ok(())
}

fn assert_remote_remove_preserves_comments_and_siblings(
    engine: &HotReloadConfigEngine,
    user_toml_path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let (removed_first, snap_after_remove) =
        engine.remove_remote_catalogue_model(TARGET_MODEL_ID)?;
    assert!(
        removed_first,
        "first remove of target model must return true"
    );
    let (removed_second, _) = engine.remove_remote_catalogue_model(TARGET_MODEL_ID)?;
    assert!(
        !removed_second,
        "second remove of already-deleted target model must return false"
    );
    let (removed_local_only, _) = engine.remove_remote_catalogue_model(LOCAL_ONLY_MODEL_ID)?;
    assert!(
        !removed_local_only,
        "local-override-only entry is not in persistent user layer"
    );

    let disk_after_remove = std::fs::read_to_string(user_toml_path)?;
    assert!(
        !disk_after_remove.contains(LOCAL_SECRET_API_KEY),
        "agent.local.toml secret must NEVER leak into agent.toml on remove:\n{disk_after_remove}"
    );
    assert!(
        !disk_after_remove.contains(TARGET_MODEL_ID),
        "removed entry must be deleted from agent.toml:\n{disk_after_remove}"
    );
    for comment in [
        HEADER_COMMENT,
        ROUTING_COMMENT,
        TIERS_COMMENT,
        SIBLING_COMMENT,
    ] {
        assert!(
            disk_after_remove.contains(comment),
            "expected comment `{comment}` to survive remove, got:\n{disk_after_remove}"
        );
    }

    let persisted_user_final = FlmConfig::from_toml(&disk_after_remove)?;
    assert_eq!(persisted_user_final.model_tiers.remote_models.len(), 1);
    assert_eq!(
        persisted_user_final.model_tiers.remote_models[0].resolved_id(),
        SIBLING_MODEL_ID
    );
    assert_eq!(
        persisted_user_final
            .model_tiers
            .active
            .get(ModelTierSlot::SmallCloud),
        None
    );
    assert_eq!(
        persisted_user_final
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        None
    );
    assert!(
        snap_after_remove
            .config
            .model_tiers
            .find_remote_model(SIBLING_MODEL_ID)
            .is_some()
    );
    assert!(
        snap_after_remove
            .config
            .model_tiers
            .find_remote_model(LOCAL_ONLY_MODEL_ID)
            .is_some()
    );
    Ok(())
}

#[test]
fn test_gate_r_corrupted_user_agent_toml_never_leaks_agent_local_secrets_on_patch_or_remove()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let user_toml_path = temp.path().join("user_config").join("agent.toml");
    let workspace_dir = temp.path().join("workspace");
    let flm_dir = workspace_dir.join(".flm");
    std::fs::create_dir_all(
        user_toml_path
            .parent()
            .expect("user_toml_path has parent directory"),
    )?;
    std::fs::create_dir_all(&flm_dir)?;
    std::fs::write(&user_toml_path, INITIAL_USER_AGENT_TOML)?;
    std::fs::write(flm_dir.join("agent.local.toml"), WORKSPACE_AGENT_LOCAL_TOML)?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path.clone()))
        .with_workdir(workspace_dir)
        .with_workspace_trusted(true)
        .with_env_prefix(None);
    let engine = HotReloadConfigEngine::new(loader)?;

    // Corrupt user `agent.toml` on disk after startup (e.g., manual edit / git conflict markers).
    let corrupted_user_toml = concat!(
        "[session]\nretention_days = 21\n<<<",
        "<<<< HEAD\nbroken = [[[\n"
    );
    std::fs::write(&user_toml_path, corrupted_user_toml)?;

    // 1. `remove_remote_catalogue_model(LOCAL_ONLY_MODEL_ID)` MUST return `false` and MUST NOT write `sk-local-secret-do-not-leak` into `agent.toml`.
    let (removed_local, _) = engine.remove_remote_catalogue_model(LOCAL_ONLY_MODEL_ID)?;
    assert!(
        !removed_local,
        "LOCAL_ONLY_MODEL_ID exists only in agent.local.toml and must NEVER be reported as persistent during corrupted-user salvage"
    );
    let disk_after_noop_remove = std::fs::read_to_string(&user_toml_path)?;
    assert!(
        !disk_after_noop_remove.contains(LOCAL_SECRET_API_KEY),
        "corrupted agent.toml must NEVER receive agent.local.toml secret during remove_remote_catalogue_model:\n{disk_after_noop_remove}"
    );
    assert!(
        !disk_after_noop_remove.contains(LOCAL_ONLY_MODEL_ID),
        "corrupted agent.toml must NEVER receive agent.local.toml model during remove_remote_catalogue_model:\n{disk_after_noop_remove}"
    );

    // 2. `apply_patch` over syntax-corrupted `agent.toml` MUST salvage user `retention_days = 21` while NEVER writing `sk-local-secret-do-not-leak` or `LOCAL_ONLY_MODEL_ID` into `agent.toml`!
    let snap_after_patch =
        engine.apply_patch(&ConfigPatch::DefaultSessionMode(SessionExecutionMode::Yolo))?;
    assert_eq!(snap_after_patch.config.session.retention_days, 21);
    assert_eq!(
        snap_after_patch.config.execution.default_mode,
        SessionExecutionMode::Yolo
    );
    // Runtime merged snapshot still resolves `agent.local.toml` in memory:
    assert_eq!(
        snap_after_patch.config.server.api_key.as_deref(),
        Some(LOCAL_SECRET_API_KEY)
    );

    let disk_after_healed_patch = std::fs::read_to_string(&user_toml_path)?;
    assert!(
        !disk_after_healed_patch.contains(LOCAL_SECRET_API_KEY),
        "apply_patch on syntax-corrupted agent.toml leaked agent.local.toml secret onto disk:\n{disk_after_healed_patch}"
    );
    assert!(
        !disk_after_healed_patch.contains(LOCAL_ONLY_MODEL_ID),
        "apply_patch on syntax-corrupted agent.toml leaked agent.local.toml remote model onto disk:\n{disk_after_healed_patch}"
    );
    let reparsed_healed = FlmConfig::from_toml(&disk_after_healed_patch)?;
    assert_eq!(reparsed_healed.session.retention_days, 21);
    assert_eq!(reparsed_healed.server.api_key, None);
    Ok(())
}

#[test]
fn test_gate_r_duplicate_remote_models_deduplicate_on_upsert_and_reload()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let user_toml_path = temp.path().join("agent.toml");
    // Hand-edited `agent.toml` containing duplicate canonical IDs (explicit + omitted `id`).
    let hand_edited_duplicates = "\
[model_tiers]
smart_scheduler_enabled = true

[[model_tiers.remote_models]]
id = \"anthropic/claude-sonnet-4-5\"
preset = \"anthropic\"
endpoint_url = \"https://api.anthropic.com/v1/messages\"
remote_model_id = \"claude-sonnet-4-5\"
display_name = \"Stale First\"
context_window = 100000

[[model_tiers.remote_models]]
id = \"open_ai/gpt-4.1\"
preset = \"open_ai\"
endpoint_url = \"https://api.openai.com/v1\"
remote_model_id = \"gpt-4.1\"

[[model_tiers.remote_models]]
preset = \"anthropic\"
endpoint_url = \"https://api.anthropic.com/v1/messages\"
remote_model_id = \"claude-sonnet-4-5\"
display_name = \"Stale Second\"
context_window = 120000
";
    std::fs::write(&user_toml_path, hand_edited_duplicates)?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path.clone()))
        .with_env_prefix(None);
    let engine = HotReloadConfigEngine::new(loader)?;

    let mut fresh = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-sonnet-4-5",
        Some("env:ANTHROPIC_API_KEY".to_owned()),
        Some("Deduplicated Canonical".to_owned()),
    )?;
    fresh.context_window = Some(400_000);

    let snap = engine.apply_patch(&ConfigPatch::UpsertRemoteCatalogueModel {
        entry: Box::new(fresh),
        assign_active_tier: Some(ModelTierSlot::LargeCloud),
    })?;

    let persisted = FlmConfig::from_toml(&std::fs::read_to_string(&user_toml_path)?)?;
    assert_eq!(
        persisted.model_tiers.remote_models.len(),
        2,
        "duplicate [[model_tiers.remote_models]] entries must collapse to 1 + sibling"
    );
    let reloaded_sonnet = snap
        .config
        .model_tiers
        .find_remote_model(TARGET_MODEL_ID)
        .expect("sonnet present after deduplicating upsert");
    assert_eq!(
        reloaded_sonnet.display_name.as_deref(),
        Some("Deduplicated Canonical"),
        "stale trailing duplicate must not overwrite updated entry on reload"
    );
    assert_eq!(reloaded_sonnet.context_window, Some(400_000));

    // Also verify inline `remote_models = [ { ... }, { ... } ]` duplicate deduplication!
    let inline_duplicates = "\
model_tiers = { remote_models = [{ id = \"Anthropic/Claude-Sonnet-4-5\", preset = \"anthropic\", endpoint_url = \"https://api.anthropic.com/v1/messages\", remote_model_id = \"claude-sonnet-4-5\", context_window = 100000 }, { preset = \"anthropic\", endpoint_url = \"https://api.anthropic.com/v1/messages\", remote_model_id = \"claude-sonnet-4-5\", context_window = 120000 }] }
";
    std::fs::write(&user_toml_path, inline_duplicates)?;
    let loader_inline =
        ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path)).with_env_prefix(None);
    let engine_inline = HotReloadConfigEngine::new(loader_inline)?;
    let mut fresh_inline = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-sonnet-4-5",
        None,
        Some("Inline Deduped".to_owned()),
    )?;
    fresh_inline.context_window = Some(512_000);
    let snap_inline = engine_inline.apply_patch(&ConfigPatch::UpsertRemoteCatalogueModel {
        entry: Box::new(fresh_inline),
        assign_active_tier: None,
    })?;
    assert_eq!(snap_inline.config.model_tiers.remote_models.len(), 1);
    assert_eq!(
        snap_inline.config.model_tiers.remote_models[0].context_window,
        Some(512_000)
    );
    Ok(())
}

#[test]
fn test_gate_r_inline_toml_tables_preserve_sibling_local_tiers_on_upsert_and_clear_cloud_on_remove()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let user_toml_path = temp.path().join("agent.toml");
    let inline_user_toml = "\
# Inline table user config
[model_tiers]
active = { tiny = \"os/apple-foundation-models\", large_cloud = \"open_ai/gpt-4.1\" }

[[model_tiers.remote_models]]
id = \"open_ai/gpt-4.1\"
preset = \"open_ai\"
endpoint_url = \"https://api.openai.com/v1\"
remote_model_id = \"gpt-4.1\"
";
    std::fs::write(&user_toml_path, inline_user_toml)?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path.clone()))
        .with_env_prefix(None);
    let engine = HotReloadConfigEngine::new(loader)?;

    let sonnet = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-sonnet-4-5",
        Some("env:ANTHROPIC_API_KEY".to_owned()),
        None,
    )?;
    let snap_upserted = engine.apply_patch(&ConfigPatch::UpsertRemoteCatalogueModel {
        entry: Box::new(sonnet),
        assign_active_tier: Some(ModelTierSlot::SmallCloud),
    })?;
    assert_eq!(
        snap_upserted
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::Tiny),
        Some(LOCAL_TINY_MODEL_ID),
        "sibling local tier inside inline `active = {{ ... }}` table must survive remote upsert"
    );
    assert_eq!(
        snap_upserted
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        Some(SIBLING_MODEL_ID)
    );
    assert_eq!(
        snap_upserted
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::SmallCloud),
        Some(TARGET_MODEL_ID)
    );

    // Re-write inline `active = { ... }` and test `remove_remote_catalogue_model` directly on an inline table!
    std::fs::write(&user_toml_path, inline_user_toml)?;
    let loader_inline_remove =
        ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml_path.clone()))
            .with_env_prefix(None);
    let engine_inline_remove = HotReloadConfigEngine::new(loader_inline_remove)?;
    let (removed, snap_removed) =
        engine_inline_remove.remove_remote_catalogue_model(SIBLING_MODEL_ID)?;
    assert!(removed);
    assert_eq!(
        snap_removed
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::Tiny),
        Some(LOCAL_TINY_MODEL_ID),
        "sibling local tier inside inline `active = {{ ... }}` must survive remove_remote_catalogue_model"
    );
    assert_eq!(
        snap_removed
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        None,
        "dangling `large_cloud` inside inline `active = {{ ... }}` must be cleared on remove"
    );
    let persisted_after_inline_remove =
        FlmConfig::from_toml(&std::fs::read_to_string(&user_toml_path)?)?;
    assert_eq!(
        persisted_after_inline_remove
            .model_tiers
            .active
            .get(ModelTierSlot::Tiny),
        Some(LOCAL_TINY_MODEL_ID)
    );
    assert_eq!(
        persisted_after_inline_remove
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        None
    );
    Ok(())
}

#[test]
fn test_gate_r_remote_catalogue_patch_rejects_invalid_tier_and_empty_ids() {
    let mut cfg = FlmConfig::default();
    let valid_entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Google,
        "gemini-2.5-pro",
        None,
        None,
    )
    .expect("valid preset entry");

    let bad_tier_res = ConfigPatch::UpsertRemoteCatalogueModel {
        entry: Box::new(valid_entry),
        assign_active_tier: Some(ModelTierSlot::Small),
    }
    .apply_to(&mut cfg);
    assert!(
        matches!(bad_tier_res, Err(ConfigError::InvalidValue { .. })),
        "assigning local tier slot to remote model must fail with InvalidValue: {bad_tier_res:?}"
    );

    let empty_remove_res = ConfigPatch::RemoveRemoteCatalogueModel {
        id: "   ".to_owned(),
    }
    .apply_to(&mut cfg);
    assert!(
        matches!(empty_remove_res, Err(ConfigError::InvalidValue { .. })),
        "blank remove id must fail with InvalidValue: {empty_remove_res:?}"
    );
}

#[test]
fn test_gate_r_os_system_toggle_size_tier_tag_and_active_slot_exclusive_layer_merge()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let system_toml_path = temp.path().join("system").join("agent.toml");
    let user_toml_path = temp.path().join("user").join("agent.toml");
    let workspace_dir = temp.path().join("workspace");
    let flm_dir = workspace_dir.join(".flm");
    std::fs::create_dir_all(
        system_toml_path
            .parent()
            .expect("system_toml_path parent exists"),
    )?;
    std::fs::create_dir_all(
        user_toml_path
            .parent()
            .expect("user_toml_path parent exists"),
    )?;
    std::fs::create_dir_all(&flm_dir)?;

    // System layer assigns `open_ai/gpt-4.1` to `large_cloud` and `qwen3.5-0.8b` to `tiny`.
    std::fs::write(
        &system_toml_path,
        "\
[model_tiers.active]
tiny = \"qwen3.5-0.8b\"
large_cloud = \"open_ai/gpt-4.1\"
",
    )?;
    // User layer moves `open_ai/gpt-4.1` to `small_cloud` and blanks `tiny = ""` -> must clear `large_cloud` & `tiny`!
    let user_initial = "\
# Keep user header comment
[model_tiers]
# Keep user tiers comment
smart_scheduler_enabled = true

[model_tiers.active]
tiny = \"\"
small_cloud = \"open_ai/gpt-4.1\"

# Keep sibling OpenAI comment
[[model_tiers.remote_models]]
id = \"open_ai/gpt-4.1\"
preset = \"open_ai\"
endpoint_url = \"https://api.openai.com/v1\"
remote_model_id = \"gpt-4.1\"
api_key = \"env:OPENAI_API_KEY\"
";
    std::fs::write(&user_toml_path, user_initial)?;
    std::fs::write(flm_dir.join("agent.local.toml"), WORKSPACE_AGENT_LOCAL_TOML)?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths {
        system: Some(system_toml_path),
        user: Some(user_toml_path.clone()),
        workspace: None,
    })
    .with_workdir(workspace_dir)
    .with_workspace_trusted(true)
    .with_env_prefix(None);
    let engine = HotReloadConfigEngine::new(loader)?;

    let initial = engine.current_snapshot();
    assert_eq!(
        initial.config.model_tiers.active.get(ModelTierSlot::Tiny),
        None
    );
    assert_eq!(
        initial
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::SmallCloud),
        Some(SIBLING_MODEL_ID)
    );
    assert_eq!(
        initial
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::LargeCloud),
        None,
        "LayerCursor::model_tiers must clear system LargeCloud when user assigns same model ID to SmallCloud"
    );

    // 1. ModelTierSlotActive moves `os/apple-foundation-models` from Tiny -> Small exclusively in user layer
    //    (clearing `tiny` in user `agent.toml`, which uncovers System's distinct `qwen3.5-0.8b` in Tiny).
    engine.apply_patch(&ConfigPatch::ModelTierSlotActive {
        slot: ModelTierSlot::Tiny,
        model_id: Some(LOCAL_TINY_MODEL_ID.to_owned()),
    })?;
    let snap_moved_local = engine.apply_patch(&ConfigPatch::ModelTierSlotActive {
        slot: ModelTierSlot::Small,
        model_id: Some(LOCAL_TINY_MODEL_ID.to_owned()),
    })?;
    let persisted_moved_local = FlmConfig::from_toml(&std::fs::read_to_string(&user_toml_path)?)?;
    assert_eq!(
        persisted_moved_local
            .model_tiers
            .active
            .get(ModelTierSlot::Tiny),
        None
    );
    assert_eq!(
        snap_moved_local
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::Tiny),
        Some("qwen3.5-0.8b")
    );
    assert_eq!(
        snap_moved_local
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::Small),
        Some(LOCAL_TINY_MODEL_ID)
    );

    // 2. SetOsSystemCatalogueModelEnabled(false) disables OS model AND clears its active Small slot!
    let snap_os_disabled = engine.apply_patch(&ConfigPatch::SetOsSystemCatalogueModelEnabled {
        id: LOCAL_TINY_MODEL_ID.to_owned(),
        enabled: false,
    })?;
    assert!(
        snap_os_disabled
            .config
            .model_tiers
            .find_os_system_model(LOCAL_TINY_MODEL_ID)
            .is_none()
    );
    assert_eq!(
        snap_os_disabled
            .config
            .model_tiers
            .active
            .get(ModelTierSlot::Small),
        None
    );

    // 3. SetModelSizeTierTag updates both a local model (`local_tags`) and a remote model (`remote_models`) without leaking secrets!
    engine.apply_patch(&ConfigPatch::SetModelSizeTierTag {
        model_id: "qwen3.5-4b".to_owned(),
        tier: ModelTierSlot::Medium,
    })?;
    let snap_tagged = engine.apply_patch(&ConfigPatch::SetModelSizeTierTag {
        model_id: SIBLING_MODEL_ID.to_owned(),
        tier: ModelTierSlot::SmallCloud,
    })?;
    assert!(
        snap_tagged
            .config
            .model_tiers
            .local_tags
            .get("qwen3.5-4b")
            .is_some_and(|t| t.candidate_tiers.contains(&ModelTierSlot::Medium))
    );
    assert!(
        snap_tagged
            .config
            .model_tiers
            .find_remote_model(SIBLING_MODEL_ID)
            .is_some_and(|r| r.candidate_tiers == BTreeSet::from([ModelTierSlot::SmallCloud]))
    );

    let disk_after_all = std::fs::read_to_string(&user_toml_path)?;
    assert!(
        !disk_after_all.contains(LOCAL_SECRET_API_KEY),
        "SetOsSystemCatalogueModelEnabled / SetModelSizeTierTag / ModelTierSlotActive must NEVER leak agent.local.toml secrets:\n{disk_after_all}"
    );
    for comment in [
        "# Keep user header comment",
        "# Keep user tiers comment",
        "# Keep sibling OpenAI comment",
    ] {
        assert!(
            disk_after_all.contains(comment),
            "expected `{comment}` to survive all model-tier patches:\n{disk_after_all}"
        );
    }
    Ok(())
}

#[test]
fn test_gate_r_set_model_size_tier_tag_rejects_unregistered_cloud_and_promotes_system_remote()
-> Result<(), Box<dyn std::error::Error>> {
    const SYSTEM_CUSTOM_CLOUD_ID: &str = "corp-gateway-v1";
    const UNREGISTERED_CLOUD_ID: &str = "anthropic/claude-unregistered-4-5";

    let temp = tempfile::tempdir()?;
    let system_toml_path = temp.path().join("system").join("agent.toml");
    let user_toml_path = temp.path().join("user").join("agent.toml");
    let workspace_dir = temp.path().join("workspace");
    let flm_dir = workspace_dir.join(".flm");
    std::fs::create_dir_all(
        system_toml_path
            .parent()
            .expect("system_toml_path parent exists"),
    )?;
    std::fs::create_dir_all(
        user_toml_path
            .parent()
            .expect("user_toml_path parent exists"),
    )?;
    std::fs::create_dir_all(&flm_dir)?;

    std::fs::write(
        &system_toml_path,
        "\
[[model_tiers.remote_models]]
id = \"anthropic/claude-sonnet-4-5\"
preset = \"anthropic\"
endpoint_url = \"https://api.anthropic.com/v1/messages\"
remote_model_id = \"claude-sonnet-4-5\"
api_key = \"env:ANTHROPIC_API_KEY\"
candidate_tiers = [\"large_cloud\"]

[[model_tiers.remote_models]]
id = \"corp-gateway-v1\"
preset = \"custom\"
endpoint_url = \"https://llm.corp.example/v1\"
remote_model_id = \"corp-llm-70b\"
candidate_tiers = [\"small_cloud\"]
",
    )?;
    std::fs::write(&user_toml_path, INITIAL_USER_AGENT_TOML)?;
    std::fs::write(flm_dir.join("agent.local.toml"), WORKSPACE_AGENT_LOCAL_TOML)?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths {
        system: Some(system_toml_path),
        user: Some(user_toml_path.clone()),
        workspace: None,
    })
    .with_workdir(workspace_dir)
    .with_workspace_trusted(true)
    .with_env_prefix(None);
    let engine = HotReloadConfigEngine::new(loader)?;

    // 1. Unregistered cloud model AND `.flm/agent.local.toml`-only cloud model MUST fail loudly
    //    instead of polluting `[model_tiers.local_tags]` or leaking local secrets!
    let unreg_err = engine.apply_patch(&ConfigPatch::SetModelSizeTierTag {
        model_id: UNREGISTERED_CLOUD_ID.to_owned(),
        tier: ModelTierSlot::LargeCloud,
    });
    assert!(
        matches!(unreg_err, Err(ConfigError::InvalidValue { .. })),
        "unregistered cloud model must fail loudly in SetModelSizeTierTag, got: {unreg_err:?}"
    );
    let local_only_err = engine.apply_patch(&ConfigPatch::SetModelSizeTierTag {
        model_id: LOCAL_ONLY_MODEL_ID.to_owned(),
        tier: ModelTierSlot::LargeCloud,
    });
    assert!(
        matches!(local_only_err, Err(ConfigError::InvalidValue { .. })),
        "agent.local.toml-only cloud model must fail loudly rather than polluting local_tags or leaking secrets, got: {local_only_err:?}"
    );
    let raw_doc_err = ConfigPatch::apply_patches_to_user_toml(
        Some(INITIAL_USER_AGENT_TOML),
        &[ConfigPatch::SetModelSizeTierTag {
            model_id: UNREGISTERED_CLOUD_ID.to_owned(),
            tier: ModelTierSlot::SmallCloud,
        }],
        &FlmConfig::default(),
    );
    assert!(
        matches!(raw_doc_err, Err(ConfigError::InvalidValue { .. })),
        "apply_patches_to_user_toml must also reject unregistered cloud model: {raw_doc_err:?}"
    );

    // 2. Tagging `ConfigLayer::System` remote models cleanly promotes updated entries into
    //    `[[model_tiers.remote_models]]` in user `agent.toml` without touching `local_tags`!
    engine.apply_patch(&ConfigPatch::SetModelSizeTierTag {
        model_id: TARGET_MODEL_ID.to_owned(),
        tier: ModelTierSlot::SmallCloud,
    })?;
    let snap_promoted = engine.apply_patch(&ConfigPatch::SetModelSizeTierTag {
        model_id: SYSTEM_CUSTOM_CLOUD_ID.to_owned(),
        tier: ModelTierSlot::LargeCloud,
    })?;
    assert!(
        snap_promoted.config.model_tiers.local_tags.is_empty(),
        "promoting System remote models must NEVER pollute local_tags: {:?}",
        snap_promoted.config.model_tiers.local_tags
    );

    let disk_after = std::fs::read_to_string(&user_toml_path)?;
    assert!(!disk_after.contains(LOCAL_SECRET_API_KEY));
    assert!(disk_after.contains(HEADER_COMMENT));
    let persisted_user = FlmConfig::from_toml(&disk_after)?;
    assert!(persisted_user.model_tiers.local_tags.is_empty());
    assert_eq!(
        persisted_user
            .model_tiers
            .find_remote_model(TARGET_MODEL_ID)
            .map(|r| &r.candidate_tiers),
        Some(&BTreeSet::from([ModelTierSlot::SmallCloud]))
    );
    assert_eq!(
        persisted_user
            .model_tiers
            .find_remote_model(SYSTEM_CUSTOM_CLOUD_ID)
            .map(|r| &r.candidate_tiers),
        Some(&BTreeSet::from([ModelTierSlot::LargeCloud]))
    );

    // 3. Disabling an OS preset clears active local slot even when stored by preset alias slug.
    let mut alias_cfg = FlmConfig::default();
    alias_cfg.model_tiers.active.assign_exclusive_slot(
        ModelTierSlot::Tiny,
        Some("apple-foundation-models".to_owned()),
    );
    alias_cfg
        .model_tiers
        .set_os_system_model_enabled(LOCAL_TINY_MODEL_ID, false)?;
    assert_eq!(alias_cfg.model_tiers.active.get(ModelTierSlot::Tiny), None);
    Ok(())
}

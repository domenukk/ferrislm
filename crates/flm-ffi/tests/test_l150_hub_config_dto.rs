// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L150.F.1` (and Phase F shared Rust config plumbing):
//! typed `[hub]` projection (`ConfigHubSectionDto`) in [`ConfigOverviewDto`] and
//! typed [`ConfigPatch::HubSettings`], [`ConfigPatch::StorageRetention`], and
//! [`ConfigPatch::SamplingDefaults`] mutations.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_chat::{ChatApp, ChatConfig, ConfigService, MemoryConfigStore};
use flm_config::{ConfigError, ConfigLayer, ConfigPatch, ConfigStore, FlmConfig};
use flm_ffi::{
    api::config::{
        ConfigHubSectionDto, ConfigSamplingSectionDto, ConfigStorageSectionDto, config_apply,
        config_snapshot_dto, patch_autoresume, patch_hub_settings, patch_sampling_defaults,
        patch_storage_retention, snapshot_to_dto,
    },
    reset_app, set_app,
    state::get_or_create_backend,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const DEFAULT_MAX_PARALLEL_FILES: usize = 4;
const CUSTOM_MAX_PARALLEL_FILES: usize = 8;
const SECOND_MAX_PARALLEL_FILES: usize = 12;
const ZERO_MAX_PARALLEL_FILES: usize = 0;
const EXCESS_MAX_PARALLEL_FILES: usize = 33;

const HF_MIRROR_URL: &str = "https://hf-mirror.com";
const CUSTOM_MIRROR_URL: &str = "https://mirror.internal.example/hf";
const INVALID_FTP_URL: &str = "ftp://hf-mirror.com";
const TEST_HF_TOKEN: &str = "hf_test_token_value";

const CUSTOM_RETENTION_DAYS: u32 = 45;
const CUSTOM_SNAPSHOT_INTERVAL_TURNS: usize = 15;
const CUSTOM_TEMPERATURE: f32 = 0.4;
const CUSTOM_TOP_P: f32 = 0.85;
const CUSTOM_TOP_K: usize = 64;
const CUSTOM_MAX_TOKENS: usize = 8192;

const INITIAL_USER_TOML: &str = "\
# Preserved user header comment
[routing]
default = \"local\"

# Preserved hub comment
[hub]
max_parallel_files = 4
";

async fn setup_test_app_with_store(
    temp_dir: &tempfile::TempDir,
    initial_user_toml: Option<&str>,
) -> Result<(Arc<ChatApp>, Arc<MemoryConfigStore>), Box<dyn Error>> {
    let mem_store = Arc::new(MemoryConfigStore::new());
    if let Some(raw) = initial_user_toml {
        mem_store.insert(ConfigLayer::User, raw)?;
    }
    let store_trait: Arc<dyn ConfigStore> = mem_store.clone();
    let loader = flm_config::ConfigLoader::with_store(store_trait);
    let config_service = Arc::new(ConfigService::new(loader)?);

    let chat_cfg = ChatConfig::new(temp_dir.path()).with_config_service(config_service);
    let backend = get_or_create_backend();
    let app = Arc::new(ChatApp::open(chat_cfg, backend).await?);
    set_app(Arc::clone(&app));
    Ok((app, mem_store))
}

#[tokio::test]
async fn test_hub_settings_patch_roundtrips_to_agent_toml_and_dto() -> Result<(), Box<dyn Error>> {
    let _guard = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let (_app, mem_store) = setup_test_app_with_store(&temp_dir, Some(INITIAL_USER_TOML)).await?;

    // 1. Verify initial DTO projection from user TOML defaults
    let dto_initial = config_snapshot_dto()?;
    assert_eq!(
        dto_initial.hub(),
        ConfigHubSectionDto {
            endpoint: None,
            max_parallel_files: DEFAULT_MAX_PARALLEL_FILES,
            has_token: false,
        }
    );

    // 2. Apply typed hub settings patch with HF-Mirror URL, parallelism = 8, and token
    let patch_1 = patch_hub_settings(
        Some(HF_MIRROR_URL.to_owned()),
        Some(CUSTOM_MAX_PARALLEL_FILES),
        Some(TEST_HF_TOKEN.to_owned()),
    )?;
    assert_eq!(patch_1.kind(), "hub_settings");

    let snap_1 = config_apply(patch_1).await?;
    assert_eq!(snap_1.config.hub.endpoint.as_deref(), Some(HF_MIRROR_URL));
    assert_eq!(
        snap_1.config.hub.max_parallel_files,
        CUSTOM_MAX_PARALLEL_FILES
    );
    assert!(snap_1.config.hub.token_ref.is_some());

    let dto_1 = snapshot_to_dto(&snap_1)?;
    assert_eq!(
        dto_1.hub(),
        ConfigHubSectionDto {
            endpoint: Some(HF_MIRROR_URL.to_owned()),
            max_parallel_files: CUSTOM_MAX_PARALLEL_FILES,
            has_token: true,
        }
    );

    // 3a. Apply hub settings with `token = None` -> preserves existing `token_ref` (`has_token: true`)
    let preserve_token_patch = patch_hub_settings(
        Some(CUSTOM_MIRROR_URL.to_owned()),
        Some(SECOND_MAX_PARALLEL_FILES),
        None,
    )?;
    let snap_2a = config_apply(preserve_token_patch).await?;
    let dto_2a = snapshot_to_dto(&snap_2a)?;
    assert_eq!(
        dto_2a.hub(),
        ConfigHubSectionDto {
            endpoint: Some(CUSTOM_MIRROR_URL.to_owned()),
            max_parallel_files: SECOND_MAX_PARALLEL_FILES,
            has_token: true,
        }
    );

    // 3b. Apply hub settings with `token = Some(String::new())` -> explicitly clears `token_ref` (`has_token: false`)
    let wire_patch = patch_hub_settings(
        Some(CUSTOM_MIRROR_URL.to_owned()),
        Some(SECOND_MAX_PARALLEL_FILES),
        Some(String::new()),
    )?;
    let snap_2 = config_apply(wire_patch).await?;
    let dto_2 = snapshot_to_dto(&snap_2)?;
    assert_eq!(
        dto_2.hub(),
        ConfigHubSectionDto {
            endpoint: Some(CUSTOM_MIRROR_URL.to_owned()),
            max_parallel_files: SECOND_MAX_PARALLEL_FILES,
            has_token: false,
        }
    );

    // 4. Also verify Phase F storage_retention and sampling_defaults roundtrip
    let storage_patch = patch_storage_retention(
        Some(CUSTOM_RETENTION_DAYS),
        Some(CUSTOM_SNAPSHOT_INTERVAL_TURNS),
    )?;
    let snap_3 = config_apply(storage_patch).await?;
    let dto_3 = snapshot_to_dto(&snap_3)?;
    assert_eq!(
        dto_3.storage_retention(),
        ConfigStorageSectionDto {
            retention_days: Some(CUSTOM_RETENTION_DAYS),
            snapshot_interval_turns: Some(CUSTOM_SNAPSHOT_INTERVAL_TURNS),
            is_encrypted: false,
        }
    );

    let sampling_patch = patch_sampling_defaults(
        Some(CUSTOM_TEMPERATURE),
        Some(CUSTOM_TOP_P),
        Some(CUSTOM_TOP_K),
        Some(CUSTOM_MAX_TOKENS),
    )?;
    let snap_4 = config_apply(sampling_patch).await?;
    let dto_4 = snapshot_to_dto(&snap_4)?;
    let sampling_dto: ConfigSamplingSectionDto = dto_4.sampling_defaults();
    assert!((sampling_dto.temperature - CUSTOM_TEMPERATURE).abs() < 1e-5);
    assert!((sampling_dto.top_p - CUSTOM_TOP_P).abs() < 1e-5);
    assert_eq!(sampling_dto.max_tokens, Some(CUSTOM_MAX_TOKENS));

    // 5. Verify persisted user `agent.toml` preserves comments and reflects updated `[hub]`
    let persisted_user_toml = mem_store
        .read(ConfigLayer::User)?
        .ok_or("expected user toml to be persisted")?
        .text;
    assert!(
        persisted_user_toml.contains("# Preserved user header comment"),
        "user header comment must be preserved"
    );
    assert!(
        persisted_user_toml.contains("# Preserved hub comment"),
        "hub section comment must be preserved"
    );
    assert!(
        persisted_user_toml.contains(CUSTOM_MIRROR_URL),
        "persisted user toml must contain updated hub endpoint"
    );
    assert!(
        persisted_user_toml.contains("max_parallel_files = 12"),
        "persisted user toml must contain updated max_parallel_files"
    );

    reset_app();
    Ok(())
}

#[test]
fn test_gate_r_hub_settings_rejects_non_http_url_scheme_and_out_of_range_parallelism() {
    let mut config = FlmConfig::default();

    // 1. Non-http(s) URL scheme (`ftp://...`) rejected by ConfigPatch::apply_to with ConfigError::InvalidValue
    let bad_url_patch = ConfigPatch::HubSettings {
        endpoint: Some(INVALID_FTP_URL.to_owned()),
        max_parallel_files: Some(DEFAULT_MAX_PARALLEL_FILES),
        token: None,
    };
    let res_url = bad_url_patch.apply_to(&mut config);
    assert!(
        matches!(
            res_url,
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "hub.endpoint"
        ),
        "Expected ConfigError::InvalidValue for hub.endpoint on ftp:// scheme, got: {res_url:?}"
    );

    // 2. Non-http(s) URL scheme (`ftp://...`) rejected by FFI helper patch_hub_settings
    let ffi_bad_url = patch_hub_settings(
        Some(INVALID_FTP_URL.to_owned()),
        Some(DEFAULT_MAX_PARALLEL_FILES),
        None,
    );
    assert!(
        ffi_bad_url.is_err(),
        "Expected FFI patch_hub_settings to reject ftp:// URL scheme"
    );

    // 3. Colon-string smuggling rejected by patch_autoresume
    let wire_bad_url = patch_autoresume(format!(
        "hub_settings:{DEFAULT_MAX_PARALLEL_FILES}:none:{INVALID_FTP_URL}"
    ));
    assert!(
        wire_bad_url.is_err(),
        "Expected patch_autoresume to reject non-AutoresumePolicy wire string"
    );

    // 4. max_parallel_files == 0 or > 32 rejected with ConfigError::InvalidValue
    let zero_parallel_patch = ConfigPatch::HubSettings {
        endpoint: None,
        max_parallel_files: Some(ZERO_MAX_PARALLEL_FILES),
        token: None,
    };
    let res_zero = zero_parallel_patch.apply_to(&mut config);
    assert!(
        matches!(
            res_zero,
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "hub.max_parallel_files"
        ),
        "Expected ConfigError::InvalidValue for hub.max_parallel_files = 0, got: {res_zero:?}"
    );

    let excess_parallel_ffi = patch_hub_settings(None, Some(EXCESS_MAX_PARALLEL_FILES), None);
    assert!(
        excess_parallel_ffi.is_err(),
        "Expected FFI patch_hub_settings to reject max_parallel_files = 33"
    );
}

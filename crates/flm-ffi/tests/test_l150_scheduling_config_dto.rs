// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L150.B.1`: typed `[scheduling]` projection (`ConfigSchedulingSectionDto`)
//! in [`ConfigOverviewDto`] and typed [`ConfigPatch::SchedulingLimits`] mutations.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_chat::{ChatApp, ChatConfig, ConfigService, MemoryConfigStore};
use flm_config::{ConfigError, ConfigLayer, ConfigPatch, ConfigStore, FlmConfig};
use flm_ffi::{
    api::config::{
        ConfigSchedulingSectionDto, config_apply, config_snapshot_dto, patch_autoresume,
        patch_scheduling_limits, snapshot_to_dto,
    },
    reset_app, set_app,
    state::get_or_create_backend,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const DEFAULT_QUANTUM_TOKENS: usize = 64;
const DEFAULT_INTERACTIVE_WEIGHT: u32 = 4;
const DEFAULT_BACKGROUND_WEIGHT: u32 = 2;
const DEFAULT_BULK_WEIGHT: u32 = 1;

const CUSTOM_QUANTUM_TOKENS: usize = 128;
const CUSTOM_INTERACTIVE_WEIGHT: u32 = 6;
const CUSTOM_BACKGROUND_WEIGHT: u32 = 3;
const CUSTOM_BULK_WEIGHT: u32 = 2;
const CUSTOM_MAX_CONCURRENT_RUNS: usize = 4;

const SECOND_QUANTUM_TOKENS: usize = 192;
const SECOND_INTERACTIVE_WEIGHT: u32 = 8;
const SECOND_BACKGROUND_WEIGHT: u32 = 4;
const SECOND_BULK_WEIGHT: u32 = 1;
const ZERO_QUANTUM_TOKENS: usize = 0;
const ZERO_WEIGHT: u32 = 0;
const ZERO_CONCURRENT_RUNS: usize = 0;

const INITIAL_USER_TOML: &str = "\
# Preserved user header comment
[routing]
default = \"local\"

# Preserved scheduling comment
[scheduling]
quantum_tokens = 64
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
async fn test_scheduling_limits_patch_roundtrips_to_agent_toml_and_dto()
-> Result<(), Box<dyn Error>> {
    let _guard = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let (_app, mem_store) = setup_test_app_with_store(&temp_dir, Some(INITIAL_USER_TOML)).await?;

    // 1. Verify initial DTO projection from user TOML defaults
    let dto_initial = config_snapshot_dto()?;
    assert_eq!(
        dto_initial.scheduling,
        ConfigSchedulingSectionDto {
            quantum_tokens: DEFAULT_QUANTUM_TOKENS,
            interactive_weight: DEFAULT_INTERACTIVE_WEIGHT,
            background_weight: DEFAULT_BACKGROUND_WEIGHT,
            bulk_weight: DEFAULT_BULK_WEIGHT,
            max_concurrent_runs: None,
        }
    );

    // 2. Apply typed scheduling limits patch with max_concurrent_runs = Some(4)
    let patch_1 = patch_scheduling_limits(
        CUSTOM_QUANTUM_TOKENS,
        CUSTOM_INTERACTIVE_WEIGHT,
        CUSTOM_BACKGROUND_WEIGHT,
        CUSTOM_BULK_WEIGHT,
        Some(CUSTOM_MAX_CONCURRENT_RUNS),
    )?;
    assert_eq!(patch_1.kind(), "scheduling_limits");

    let snap_1 = config_apply(patch_1).await?;
    assert_eq!(
        snap_1.config.scheduling.quantum_tokens,
        CUSTOM_QUANTUM_TOKENS
    );
    assert_eq!(
        snap_1.config.scheduling.interactive_weight,
        CUSTOM_INTERACTIVE_WEIGHT
    );
    assert_eq!(
        snap_1.config.scheduling.background_weight,
        CUSTOM_BACKGROUND_WEIGHT
    );
    assert_eq!(snap_1.config.scheduling.bulk_weight, CUSTOM_BULK_WEIGHT);
    assert_eq!(
        snap_1.config.scheduling.max_concurrent_runs,
        Some(CUSTOM_MAX_CONCURRENT_RUNS)
    );

    let dto_1 = snapshot_to_dto(&snap_1)?;
    assert_eq!(
        dto_1.scheduling,
        ConfigSchedulingSectionDto {
            quantum_tokens: CUSTOM_QUANTUM_TOKENS,
            interactive_weight: CUSTOM_INTERACTIVE_WEIGHT,
            background_weight: CUSTOM_BACKGROUND_WEIGHT,
            bulk_weight: CUSTOM_BULK_WEIGHT,
            max_concurrent_runs: Some(CUSTOM_MAX_CONCURRENT_RUNS),
        }
    );

    // 3. Apply scheduling limits clearing max_concurrent_runs to None via typed FFI helper
    assert!(patch_autoresume(format!(
        "scheduling_limits:{SECOND_QUANTUM_TOKENS}:{SECOND_INTERACTIVE_WEIGHT}:{SECOND_BACKGROUND_WEIGHT}:{SECOND_BULK_WEIGHT}:none"
    ))
    .is_err());
    let wire_patch = patch_scheduling_limits(
        SECOND_QUANTUM_TOKENS,
        SECOND_INTERACTIVE_WEIGHT,
        SECOND_BACKGROUND_WEIGHT,
        SECOND_BULK_WEIGHT,
        None,
    )?;
    let snap_2 = config_apply(wire_patch).await?;
    let dto_2 = snapshot_to_dto(&snap_2)?;
    assert_eq!(
        dto_2.scheduling,
        ConfigSchedulingSectionDto {
            quantum_tokens: SECOND_QUANTUM_TOKENS,
            interactive_weight: SECOND_INTERACTIVE_WEIGHT,
            background_weight: SECOND_BACKGROUND_WEIGHT,
            bulk_weight: SECOND_BULK_WEIGHT,
            max_concurrent_runs: None,
        }
    );

    // 4. Verify persisted user `agent.toml` preserves comments and reflects updated `[scheduling]`
    let persisted_user_toml = mem_store
        .read(ConfigLayer::User)?
        .ok_or("expected user toml to be persisted")?
        .text;
    assert!(
        persisted_user_toml.contains("# Preserved user header comment"),
        "user header comment must be preserved"
    );
    assert!(
        persisted_user_toml.contains("# Preserved scheduling comment"),
        "scheduling section comment must be preserved"
    );
    assert!(
        persisted_user_toml.contains("quantum_tokens = 192"),
        "persisted user toml must contain updated quantum_tokens"
    );
    assert!(
        persisted_user_toml.contains("interactive_weight = 8"),
        "persisted user toml must contain updated interactive_weight"
    );
    assert!(
        !persisted_user_toml.contains("max_concurrent_runs"),
        "clearing max_concurrent_runs to None must remove key from user toml"
    );

    reset_app();
    Ok(())
}

#[test]
fn test_gate_r_scheduling_limits_rejects_zero_quantum_tokens_and_weights() {
    let mut config = FlmConfig::default();

    // 1. quantum_tokens == 0 rejected by ConfigPatch::apply_to with ConfigError::InvalidValue
    let zero_quantum_patch = ConfigPatch::SchedulingLimits {
        quantum_tokens: ZERO_QUANTUM_TOKENS,
        interactive_weight: DEFAULT_INTERACTIVE_WEIGHT,
        background_weight: DEFAULT_BACKGROUND_WEIGHT,
        bulk_weight: DEFAULT_BULK_WEIGHT,
        max_concurrent_runs: None,
    };
    let res_quantum = zero_quantum_patch.apply_to(&mut config);
    assert!(
        matches!(
            res_quantum,
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "scheduling.quantum_tokens"
        ),
        "Expected ConfigError::InvalidValue for scheduling.quantum_tokens, got: {res_quantum:?}"
    );

    // 2. quantum_tokens == 0 rejected by FFI helper patch_scheduling_limits
    let ffi_res = patch_scheduling_limits(
        ZERO_QUANTUM_TOKENS,
        DEFAULT_INTERACTIVE_WEIGHT,
        DEFAULT_BACKGROUND_WEIGHT,
        DEFAULT_BULK_WEIGHT,
        None,
    );
    assert!(
        ffi_res.is_err(),
        "Expected FFI patch_scheduling_limits to reject quantum_tokens = 0"
    );

    // 3. interactive_weight == 0 rejected with ConfigError::InvalidValue
    let zero_interactive_patch = ConfigPatch::SchedulingLimits {
        quantum_tokens: DEFAULT_QUANTUM_TOKENS,
        interactive_weight: ZERO_WEIGHT,
        background_weight: DEFAULT_BACKGROUND_WEIGHT,
        bulk_weight: DEFAULT_BULK_WEIGHT,
        max_concurrent_runs: None,
    };
    let res_interactive = zero_interactive_patch.apply_to(&mut config);
    assert!(
        matches!(
            res_interactive,
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "scheduling.interactive_weight"
        ),
        "Expected ConfigError::InvalidValue for scheduling.interactive_weight, got: {res_interactive:?}"
    );

    // 4. max_concurrent_runs == Some(0) rejected with ConfigError::InvalidValue
    let zero_runs_patch = ConfigPatch::SchedulingLimits {
        quantum_tokens: DEFAULT_QUANTUM_TOKENS,
        interactive_weight: DEFAULT_INTERACTIVE_WEIGHT,
        background_weight: DEFAULT_BACKGROUND_WEIGHT,
        bulk_weight: DEFAULT_BULK_WEIGHT,
        max_concurrent_runs: Some(ZERO_CONCURRENT_RUNS),
    };
    let res_runs = zero_runs_patch.apply_to(&mut config);
    assert!(
        matches!(
            res_runs,
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "scheduling.max_concurrent_runs"
        ),
        "Expected ConfigError::InvalidValue for scheduling.max_concurrent_runs, got: {res_runs:?}"
    );
}

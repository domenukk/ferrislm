// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L147.A.2`: typed `[policy]` and `[sandbox]` projections in
//! [`ConfigOverviewDto`] and typed [`ConfigPatch`] mutations without raw TOML splicing.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_chat::{ChatApp, ChatConfig, ConfigService, MemoryConfigStore};
use flm_config::{ConfigLayer, ConfigStore, Decision};
use flm_ffi::{
    api::config::{
        ConfigPolicyDecisionEntryDto, config_apply, config_snapshot_dto,
        patch_policy_allowlist_directories, patch_policy_allowlist_files,
        patch_policy_class_decision, patch_policy_tool_override, patch_sandbox_allow_lan,
        patch_sandbox_limits, patch_shell_command_patterns, snapshot_to_dto,
    },
    reset_app, set_app,
    state::get_or_create_backend,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const INITIAL_USER_TOML: &str = "\
# Preserved user header comment
[routing]
default = \"local\"

# Preserved policy section comment
[policy]
read_local = \"approve\"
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
async fn test_policy_and_sandbox_patches_roundtrip_via_dto_and_preserve_comments()
-> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let (_app, mem_store) = setup_test_app_with_store(&temp_dir, Some(INITIAL_USER_TOML)).await?;

    // 1. Verify initial DTO projection from user TOML
    let dto_0 = config_snapshot_dto()?;
    assert!(
        dto_0
            .policy
            .class_decisions
            .contains(&ConfigPolicyDecisionEntryDto {
                key: "read_local".to_owned(),
                decision: "approve".to_owned(),
            }),
        "read_local class decision must hydrate from [policy]"
    );
    assert!(!dto_0.sandbox.allow_lan);
    assert_eq!(dto_0.sandbox.max_tool_memory_mb, 64);
    assert_eq!(dto_0.sandbox.max_python_suspensions, 64);
    assert_eq!(dto_0.sandbox.max_traversal_entries, 5_000);

    // 2. Patch class decision (`write_local = "approve"`)
    let snap_1 = config_apply(patch_policy_class_decision(
        "write_local".to_owned(),
        "approve".to_owned(),
    )?)
    .await?;
    assert_eq!(snap_1.config.policy.write_local, Decision::Approve);

    // 3. Patch tool override using legacy alias (`file_read` -> canonical `read_file`) and `web_fetch`
    let snap_2 = config_apply(patch_policy_tool_override(
        "file_read".to_owned(),
        "deny".to_owned(),
    )?)
    .await?;
    assert_eq!(
        snap_2.config.policy.tool_overrides.get("read_file"),
        Some(&Decision::Deny),
        "legacy file_read key must canonicalize to read_file"
    );
    assert!(
        !snap_2
            .config
            .policy
            .tool_overrides
            .contains_key("file_read"),
        "legacy file_read key must not persist alongside canonical read_file"
    );

    let snap_3 = config_apply(patch_policy_tool_override(
        "web_fetch".to_owned(),
        "approve".to_owned(),
    )?)
    .await?;
    assert_eq!(
        snap_3.config.policy.tool_overrides.get("web_fetch"),
        Some(&Decision::Approve)
    );

    // 4. Patch allowlist files & directories
    let snap_4 = config_apply(patch_policy_allowlist_files(vec![
        "/etc/hosts".to_owned(),
        "/tmp/notes.txt".to_owned(),
    ]))
    .await?;
    assert_eq!(
        snap_4.config.filesystem.allowlist.files,
        vec!["/etc/hosts".to_owned(), "/tmp/notes.txt".to_owned()]
    );

    let snap_5 = config_apply(patch_policy_allowlist_directories(vec![
        "/workspace/project".to_owned(),
    ]))
    .await?;
    assert_eq!(
        snap_5.config.filesystem.allowlist.directories,
        vec!["/workspace/project".to_owned()]
    );

    // 5. Patch sandbox LAN access and resource ceilings
    let snap_6 = config_apply(patch_sandbox_allow_lan(true)).await?;
    assert!(snap_6.config.network.allow_lan_access);

    let snap_7 = config_apply(patch_sandbox_limits(256, 128, 12_000)).await?;
    assert_eq!(snap_7.config.policy.max_tool_memory_mb, 256);
    assert_eq!(snap_7.config.policy.max_python_suspensions, 128);
    assert_eq!(snap_7.config.policy.max_traversal_entries, 12_000);

    // 6. Patch shell command patterns (and verify removal works too)
    let snap_8 = config_apply(patch_shell_command_patterns(vec![
        "git status*".to_owned(),
        "cargo test*".to_owned(),
    ]))
    .await?;
    assert_eq!(
        snap_8.config.shell.command_patterns,
        vec!["git status*".to_owned(), "cargo test*".to_owned()]
    );

    let snap_9 = config_apply(patch_shell_command_patterns(vec!["git status*".to_owned()])).await?;
    assert_eq!(
        snap_9.config.shell.command_patterns,
        vec!["git status*".to_owned()]
    );

    // 7. Project final snapshot into ConfigOverviewDto and verify every field matches
    let final_dto = snapshot_to_dto(&snap_9)?;
    assert!(
        final_dto
            .policy
            .class_decisions
            .contains(&ConfigPolicyDecisionEntryDto {
                key: "write_local".to_owned(),
                decision: "approve".to_owned(),
            })
    );
    assert!(
        final_dto
            .policy
            .tool_overrides
            .contains(&ConfigPolicyDecisionEntryDto {
                key: "read_file".to_owned(),
                decision: "deny".to_owned(),
            })
    );
    assert!(
        final_dto
            .policy
            .tool_overrides
            .contains(&ConfigPolicyDecisionEntryDto {
                key: "web_fetch".to_owned(),
                decision: "approve".to_owned(),
            })
    );
    assert_eq!(
        final_dto.policy.allowlist_files,
        vec!["/etc/hosts".to_owned(), "/tmp/notes.txt".to_owned()]
    );
    assert_eq!(
        final_dto.policy.allowlist_directories,
        vec!["/workspace/project".to_owned()]
    );
    assert!(final_dto.sandbox.allow_lan);
    assert_eq!(final_dto.sandbox.max_tool_memory_mb, 256);
    assert_eq!(final_dto.sandbox.max_python_suspensions, 128);
    assert_eq!(final_dto.sandbox.max_traversal_entries, 12_000);
    assert_eq!(
        final_dto.shell.allowed_commands,
        vec!["git status*".to_owned()]
    );

    // 8. Verify user TOML preserved original user comments and did not flatten non-user defaults
    let persisted_user_toml = mem_store
        .read(ConfigLayer::User)?
        .ok_or("expected user toml to be persisted")?
        .text;
    assert!(
        persisted_user_toml.contains("# Preserved user header comment"),
        "user header comment must be preserved in agent.toml"
    );
    assert!(
        persisted_user_toml.contains("# Preserved policy section comment"),
        "policy section comment must be preserved in agent.toml"
    );

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_non_user_layers_are_not_flattened_into_user_toml_on_policy_patch()
-> Result<(), Box<dyn Error>> {
    let temp_dir = tempfile::tempdir()?;
    let mem_store = Arc::new(MemoryConfigStore::new());
    mem_store.insert(
        ConfigLayer::Workspace,
        "[routing]\ndefault = \"workspace-cluster\"\n",
    )?;
    let user_toml = "# Custom comment\n[policy]\npure = \"approve\"\n";
    mem_store.insert(ConfigLayer::User, user_toml)?;

    let store_trait: Arc<dyn ConfigStore> = mem_store.clone();
    let loader = flm_config::ConfigLoader::with_store(store_trait)
        .with_workdir(temp_dir.path())
        .with_workspace_trusted(true);
    let config_service = ConfigService::new(loader)?;

    let initial_snap = config_service.snapshot()?;
    assert_eq!(initial_snap.config.routing.default, "workspace-cluster");
    assert!(
        initial_snap
            .provenance
            .iter()
            .any(|p| p.key == "routing.default" && p.layer.to_lowercase().contains("workspace"))
    );

    // Apply a policy patch to the user layer only
    let patch = patch_policy_class_decision("network".to_owned(), "deny".to_owned())?;
    let updated_snap = config_service.apply(patch).await?;

    let updated_user_toml = mem_store
        .read(ConfigLayer::User)?
        .ok_or("expected user toml to exist")?
        .text;

    assert!(updated_user_toml.contains("# Custom comment"));
    assert!(updated_user_toml.contains("network = \"deny\""));
    assert!(
        !updated_user_toml.contains("workspace-cluster"),
        "workspace layer setting must never be flattened into user agent.toml"
    );

    let dto = snapshot_to_dto(&updated_snap)?;
    assert_eq!(dto.default_backend, "workspace-cluster");

    Ok(())
}

#[test]
fn test_patch_policy_and_sandbox_batch_and_autoresume_mux() -> Result<(), Box<dyn Error>> {
    use flm_ffi::api::config::{
        ConfigPolicySectionDto, ConfigSandboxSectionDto, patch_autoresume, patch_policy_and_sandbox,
    };

    let policy_dto = ConfigPolicySectionDto {
        class_decisions: vec![
            ConfigPolicyDecisionEntryDto {
                key: "write_local".to_owned(),
                decision: "approve".to_owned(),
            },
            ConfigPolicyDecisionEntryDto {
                key: "dangerous".to_owned(),
                decision: "deny".to_owned(),
            },
        ],
        tool_overrides: vec![
            ConfigPolicyDecisionEntryDto {
                key: "file_write".to_owned(),
                decision: "approve".to_owned(),
            },
            ConfigPolicyDecisionEntryDto {
                key: "http_fetch".to_owned(),
                decision: "deny".to_owned(),
            },
        ],
        allowlist_files: vec!["/tmp/a.txt".to_owned()],
        allowlist_directories: vec!["/workspace".to_owned()],
    };
    let sandbox_dto = ConfigSandboxSectionDto {
        allow_lan: false,
        max_tool_memory_mb: 256,
        max_python_suspensions: 16,
        max_traversal_entries: 10_000,
    };

    let batch_patch = patch_policy_and_sandbox(policy_dto, sandbox_dto)?;
    let mut cfg = flm_config::FlmConfig::default();
    batch_patch.apply_to(&mut cfg)?;
    assert_eq!(cfg.policy.write_local, Decision::Approve);
    assert_eq!(cfg.policy.dangerous, Decision::Deny);
    assert_eq!(
        cfg.policy.tool_overrides.get("write_file"),
        Some(&Decision::Approve)
    );
    assert_eq!(
        cfg.policy.tool_overrides.get("web_fetch"),
        Some(&Decision::Deny)
    );
    assert_eq!(cfg.filesystem.allowlist.files, vec!["/tmp/a.txt"]);
    assert_eq!(cfg.filesystem.allowlist.directories, vec!["/workspace"]);
    assert!(!cfg.network.allow_lan_access);
    assert_eq!(cfg.policy.max_tool_memory_mb, 256);
    assert_eq!(cfg.policy.max_python_suspensions, 16);
    assert_eq!(cfg.policy.max_traversal_entries, 10_000);

    assert!(patch_autoresume("policy_class:pure:approve".to_owned()).is_err());
    let mux_patch = patch_policy_and_sandbox(
        ConfigPolicySectionDto {
            class_decisions: vec![ConfigPolicyDecisionEntryDto {
                key: "pure".to_owned(),
                decision: "approve".to_owned(),
            }],
            tool_overrides: vec![ConfigPolicyDecisionEntryDto {
                key: "file_read".to_owned(),
                decision: "deny".to_owned(),
            }],
            allowlist_files: vec!["/x".to_owned(), "/y".to_owned()],
            allowlist_directories: vec!["/d1".to_owned()],
        },
        ConfigSandboxSectionDto {
            allow_lan: true,
            max_tool_memory_mb: 512,
            max_python_suspensions: 32,
            max_traversal_entries: 8_000,
        },
    )?;
    mux_patch.apply_to(&mut cfg)?;
    assert_eq!(
        cfg.policy.tool_overrides.get("read_file"),
        Some(&Decision::Deny)
    );
    assert_eq!(cfg.filesystem.allowlist.files, vec!["/x", "/y"]);
    assert_eq!(cfg.filesystem.allowlist.directories, vec!["/d1"]);
    assert!(cfg.network.allow_lan_access);
    assert_eq!(cfg.policy.max_tool_memory_mb, 512);
    assert_eq!(cfg.policy.max_python_suspensions, 32);
    assert_eq!(cfg.policy.max_traversal_entries, 8_000);

    Ok(())
}

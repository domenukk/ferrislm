// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for L150 model tiers configuration patch round-tripping and validation.
#![cfg(test)]

use flm_config::{error::ConfigError, patch::ConfigPatch, schema::FlmConfig, tiers::ModelTierSlot};

const TEST_SONNET_MODEL: &str = "openrouter/anthropic/claude-3-5-sonnet";
const TEST_QWEN_MODEL: &str = "local/qwen2.5-coder-7b";
const ROLE_CODER: &str = "coder";
const ROLE_EXPLORE: &str = "explore";
const INVALID_ROLE_NAME: &str = "invalid role with spaces!";
const EMPTY_STRING: &str = "   ";

#[test]
fn test_model_tier_slot_active_round_trip() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = FlmConfig::default();

    let assign_cloud = ConfigPatch::ModelTierSlotActive {
        slot: ModelTierSlot::SmallCloud,
        model_id: Some(TEST_SONNET_MODEL.to_owned()),
    };
    assign_cloud.apply_to(&mut config)?;
    assert_eq!(
        config.model_tiers.active.get(ModelTierSlot::SmallCloud),
        Some(TEST_SONNET_MODEL)
    );

    let assign_local = ConfigPatch::ModelTierSlotActive {
        slot: ModelTierSlot::Small,
        model_id: Some(TEST_QWEN_MODEL.to_owned()),
    };
    assign_local.apply_to(&mut config)?;
    assert_eq!(
        config.model_tiers.active.get(ModelTierSlot::Small),
        Some(TEST_QWEN_MODEL)
    );

    // Clear active slot
    let clear_cloud = ConfigPatch::ModelTierSlotActive {
        slot: ModelTierSlot::SmallCloud,
        model_id: None,
    };
    clear_cloud.apply_to(&mut config)?;
    assert_eq!(
        config.model_tiers.active.get(ModelTierSlot::SmallCloud),
        None
    );

    Ok(())
}

#[test]
fn test_subagent_role_tier_round_trip() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = FlmConfig::default();

    let patch_coder = ConfigPatch::SubagentRoleTier {
        role: ROLE_CODER.to_owned(),
        slot: ModelTierSlot::LargeCloud,
    };
    patch_coder.apply_to(&mut config)?;
    assert_eq!(
        config.model_tiers.subagent_role_tiers.get(ROLE_CODER),
        Some(&ModelTierSlot::LargeCloud)
    );

    let patch_explore = ConfigPatch::SubagentRoleTier {
        role: ROLE_EXPLORE.to_owned(),
        slot: ModelTierSlot::Tiny,
    };
    patch_explore.apply_to(&mut config)?;
    assert_eq!(
        config.model_tiers.subagent_role_tiers.get(ROLE_EXPLORE),
        Some(&ModelTierSlot::Tiny)
    );

    Ok(())
}

#[test]
fn test_model_tiers_patch_toml_doc_mutation() -> Result<(), Box<dyn std::error::Error>> {
    let mut merged_cfg = FlmConfig::default();

    let patches = vec![
        ConfigPatch::ModelTierSlotActive {
            slot: ModelTierSlot::LargeCloud,
            model_id: Some(TEST_SONNET_MODEL.to_owned()),
        },
        ConfigPatch::SubagentRoleTier {
            role: ROLE_CODER.to_owned(),
            slot: ModelTierSlot::LargeCloud,
        },
    ];

    for patch in &patches {
        patch.apply_to(&mut merged_cfg)?;
    }

    let toml_str = ConfigPatch::apply_patches_to_user_toml(None, &patches, &merged_cfg)?;
    assert!(toml_str.contains("[model_tiers.active]"));
    assert!(toml_str.contains(&format!("large_cloud = \"{TEST_SONNET_MODEL}\"")));
    assert!(toml_str.contains("[model_tiers.subagent_role_tiers]"));
    assert!(toml_str.contains("coder = \"large_cloud\""));

    // Clear slot in TOML doc
    let clear_patch = vec![ConfigPatch::ModelTierSlotActive {
        slot: ModelTierSlot::LargeCloud,
        model_id: None,
    }];
    for patch in &clear_patch {
        patch.apply_to(&mut merged_cfg)?;
    }
    let toml_cleared =
        ConfigPatch::apply_patches_to_user_toml(Some(&toml_str), &clear_patch, &merged_cfg)?;
    assert!(!toml_cleared.contains(TEST_SONNET_MODEL));

    Ok(())
}

#[test]
fn test_gate_r_model_tiers_patch_validation_rejects_invalid_inputs() {
    let mut config = FlmConfig::default();

    // 1. Whitespace-only active model ID is rejected with ConfigError::InvalidValue
    let invalid_active_id = ConfigPatch::ModelTierSlotActive {
        slot: ModelTierSlot::SmallCloud,
        model_id: Some(EMPTY_STRING.to_owned()),
    };
    let active_result = invalid_active_id.apply_to(&mut config);
    assert!(
        matches!(active_result, Err(ConfigError::InvalidValue { .. })),
        "Expected InvalidValue for empty active model ID, got: {active_result:?}"
    );

    // 2. Empty role is rejected with ConfigError::InvalidValue
    let empty_role = ConfigPatch::SubagentRoleTier {
        role: String::new(),
        slot: ModelTierSlot::Tiny,
    };
    let empty_role_result = empty_role.apply_to(&mut config);
    assert!(
        matches!(empty_role_result, Err(ConfigError::InvalidValue { .. })),
        "Expected InvalidValue for empty subagent role, got: {empty_role_result:?}"
    );

    // 3. Invalid role characters are rejected with ConfigError::InvalidValue
    let invalid_role = ConfigPatch::SubagentRoleTier {
        role: INVALID_ROLE_NAME.to_owned(),
        slot: ModelTierSlot::Tiny,
    };
    let invalid_role_result = invalid_role.apply_to(&mut config);
    assert!(
        matches!(invalid_role_result, Err(ConfigError::InvalidValue { .. })),
        "Expected InvalidValue for invalid subagent role, got: {invalid_role_result:?}"
    );

    // 4. Non-existent 'critic' role is rejected with ConfigError::InvalidValue
    let critic_role = ConfigPatch::SubagentRoleTier {
        role: "critic".to_owned(),
        slot: ModelTierSlot::XLarge,
    };
    let critic_result = critic_role.apply_to(&mut config);
    assert!(
        matches!(critic_result, Err(ConfigError::InvalidValue { .. })),
        "Expected InvalidValue for 'critic' subagent role, got: {critic_result:?}"
    );
}

#[test]
fn test_subagent_role_aliases_canonicalize_in_memory_and_toml()
-> Result<(), Box<dyn std::error::Error>> {
    let mut config = FlmConfig::default();

    let alias_patches = vec![
        ConfigPatch::SubagentRoleTier {
            role: "Architect".to_owned(),
            slot: ModelTierSlot::Medium,
        },
        ConfigPatch::SubagentRoleTier {
            role: "Explorer".to_owned(),
            slot: ModelTierSlot::Small,
        },
        ConfigPatch::SubagentRoleTier {
            role: "tester".to_owned(),
            slot: ModelTierSlot::Large,
        },
        ConfigPatch::SubagentRoleTier {
            role: "Auditor".to_owned(),
            slot: ModelTierSlot::LargeCloud,
        },
    ];

    for patch in &alias_patches {
        patch.apply_to(&mut config)?;
    }

    assert_eq!(
        config.model_tiers.subagent_role_tiers.get("plan"),
        Some(&ModelTierSlot::Medium)
    );
    assert!(
        !config
            .model_tiers
            .subagent_role_tiers
            .contains_key("architect")
    );
    assert_eq!(
        config.model_tiers.subagent_role_tiers.get("explore"),
        Some(&ModelTierSlot::Small)
    );
    assert!(
        !config
            .model_tiers
            .subagent_role_tiers
            .contains_key("explorer")
    );
    assert_eq!(
        config.model_tiers.subagent_role_tiers.get("verifier"),
        Some(&ModelTierSlot::Large)
    );
    assert_eq!(
        config.model_tiers.subagent_role_tiers.get("reviewer"),
        Some(&ModelTierSlot::LargeCloud)
    );

    let toml_str = ConfigPatch::apply_patches_to_user_toml(None, &alias_patches, &config)?;
    assert!(toml_str.contains("plan = \"medium\""));
    assert!(!toml_str.contains("architect ="));
    assert!(toml_str.contains("explore = \"small\""));
    assert!(!toml_str.contains("explorer ="));

    Ok(())
}

#[test]
fn test_legacy_toml_with_critic_and_aliases_sanitizes_on_load()
-> Result<(), Box<dyn std::error::Error>> {
    let legacy_toml = r#"
[model_tiers.subagent_role_tiers]
critic = "xlarge"
architect = "medium"
coder = "large_cloud"
"#;
    let parsed = FlmConfig::from_toml(legacy_toml)?;
    assert!(
        !parsed
            .model_tiers
            .subagent_role_tiers
            .contains_key("critic"),
        "unknown 'critic' key must be dropped on load"
    );
    assert!(
        !parsed
            .model_tiers
            .subagent_role_tiers
            .contains_key("architect"),
        "alias 'architect' must fold into canonical 'plan'"
    );
    assert_eq!(
        parsed.model_tiers.subagent_role_tiers.get("plan"),
        Some(&ModelTierSlot::Medium)
    );
    assert_eq!(
        parsed.model_tiers.subagent_role_tiers.get("coder"),
        Some(&ModelTierSlot::LargeCloud)
    );
    assert_eq!(
        parsed.model_tiers.subagent_role_tiers.get("verifier"),
        Some(&ModelTierSlot::Small)
    );
    assert_eq!(
        parsed.model_tiers.subagent_role_tiers.get("reviewer"),
        Some(&ModelTierSlot::Large)
    );

    // Explicit canonical key takes precedence over alias in same table
    let conflict_toml = r#"
[model_tiers.subagent_role_tiers]
architect = "medium"
plan = "xlarge"
"#;
    let parsed_conflict = FlmConfig::from_toml(conflict_toml)?;
    assert_eq!(
        parsed_conflict.model_tiers.subagent_role_tiers.get("plan"),
        Some(&ModelTierSlot::XLarge)
    );

    Ok(())
}

#[test]
fn test_md_tmpl_subagent_role_and_dart_ssot_parity() -> Result<(), Box<dyn std::error::Error>> {
    use flm_config::patch::validation::{CANONICAL_SUBAGENT_ROLES, SubagentRole};

    assert_eq!(SubagentRole::ALL.len(), CANONICAL_SUBAGENT_ROLES.len());
    for (&role, &expected_slug) in SubagentRole::ALL.iter().zip(CANONICAL_SUBAGENT_ROLES) {
        let rendered = role.render_via_md_tmpl()?;
        assert_eq!(rendered, expected_slug);
        assert_eq!(role.slug(), expected_slug);
        assert_eq!(role.as_str().to_ascii_lowercase(), expected_slug);
    }

    let dart_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../app/lib/src/features/model/presentation/cloud_tier_models.dart");
    let dart_src = std::fs::read_to_string(&dart_path)?;
    for role in SubagentRole::ALL {
        let slug = role.slug();
        assert!(
            dart_src.contains(&format!("'{slug}'")),
            "Dart SubagentRoleOption must declare canonical slug '{slug}'"
        );
        for alias in role.aliases() {
            assert!(
                dart_src.contains(&format!("'{alias}'")),
                "Dart SubagentRoleOption must declare alias '{alias}' for '{slug}'"
            );
        }
    }

    Ok(())
}

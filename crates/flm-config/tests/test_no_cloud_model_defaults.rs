// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests verifying zero built-in cloud model defaults in `flm-config`
//! and fail-loud validation when remote model identifiers are omitted.

use flm_config::{
    CloudProviderPreset, ConfigError, FlmConfig, ModelTierSlot, RemoteBackendConfig,
    RemoteModelEntryConfig, RemoteProviderKind,
};

#[test]
fn test_remote_backend_config_has_no_cloud_default_and_fails_loudly_without_model() {
    let providers = [
        RemoteProviderKind::Auto,
        RemoteProviderKind::Gemini,
        RemoteProviderKind::GeminiOpenAi,
        RemoteProviderKind::OpenAi,
        RemoteProviderKind::OpenRouter,
        RemoteProviderKind::Groq,
        RemoteProviderKind::DeepSeek,
        RemoteProviderKind::Anthropic,
        RemoteProviderKind::FlmServe,
        RemoteProviderKind::Custom,
    ];
    for kind in providers {
        let cfg = RemoteBackendConfig {
            id: kind.as_str().to_owned(),
            provider: Some(kind.as_str().to_owned()),
            endpoint: String::new(),
            api_key_ref: None,
            api_key: None,
            default_model: None,
            models: Vec::new(),
            max_concurrent_runs: None,
        };
        assert_eq!(
            cfg.resolved_default_model(),
            None,
            "provider {kind:?} must not fabricate a default cloud model"
        );
        let err = cfg
            .require_default_model()
            .expect_err("omitting default_model and models must fail loudly");
        match err {
            ConfigError::InvalidValue { ref expected, .. } => {
                assert!(
                    expected.contains("default_model") && expected.contains("--remote-model"),
                    "error guidance must mention default_model and --remote-model: {expected}"
                );
            }
            other => panic!("expected ConfigError::InvalidValue, got {other:?}"),
        }
    }
}

#[test]
fn test_remote_backend_config_resolves_explicit_default_model_and_models_array_from_toml() {
    let raw_toml = r#"
schema_version = 1

[[backends.remote]]
id = "primary-cloud"
provider = "gemini"
api_key_ref = "env:GEMINI_API_KEY"
default_model = "user-explicit-primary"

[[backends.remote]]
id = "secondary-cloud"
provider = "openai"
api_key_ref = "env:OPENAI_API_KEY"
models = ["user-explicit-listed"]
"#;
    let parsed = FlmConfig::from_toml(raw_toml).expect("valid explicit remote TOML");
    assert!(parsed.validate().is_ok());
    assert_eq!(parsed.backends.remote.len(), 2);
    assert_eq!(
        parsed.backends.remote[0]
            .require_default_model()
            .expect("explicit default_model"),
        "user-explicit-primary"
    );
    assert_eq!(
        parsed.backends.remote[1]
            .require_default_model()
            .expect("explicit models[0]"),
        "user-explicit-listed"
    );
}

#[test]
fn test_model_tiers_remote_models_reject_empty_remote_model_id_in_preset_and_toml_validation() {
    for preset in CloudProviderPreset::ALL {
        let err = RemoteModelEntryConfig::from_preset(preset, "   ", None, None)
            .expect_err("empty remote_model_id must fail loudly for every preset");
        assert!(matches!(err, ConfigError::InvalidValue { .. }), "{err:?}");
    }

    let invalid_toml = r#"
schema_version = 1

[[model_tiers.remote_models]]
preset = "google"
api_key_ref = "env:GEMINI_API_KEY"
"#;
    let err = FlmConfig::from_toml(invalid_toml).expect_err(
        "from_toml() must reject [[model_tiers.remote_models]] missing remote_model_id",
    );
    match err {
        ConfigError::InvalidValue { ref key, .. } => {
            assert!(
                key.contains("remote_model_id"),
                "expected remote_model_id key in error, got {key}"
            );
        }
        other => panic!("expected ConfigError::InvalidValue, got {other:?}"),
    }

    let valid_entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "explicit-cloud-model",
        Some("env:ANTHROPIC_API_KEY".to_owned()),
        None,
    )
    .expect("explicit model slug must succeed");
    let mut cfg = FlmConfig::default();
    let id = cfg
        .model_tiers
        .upsert_remote_model(valid_entry, Some(ModelTierSlot::LargeCloud))
        .expect("upsert explicit remote model");
    assert_eq!(id, "anthropic/explicit-cloud-model");
    assert!(cfg.validate().is_ok());
}

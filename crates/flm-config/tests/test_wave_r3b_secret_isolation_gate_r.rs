// verification-level: V5
#![forbid(unsafe_code)]
//! Wave R3-B Gate R verification suite for `flm-config`:
//! - `[P0-2]`: `CloudProviderPreset::Custom` and `FlmServe` never fall back to `OPENAI_API_KEY`;
//!   `RemoteModelEntryConfig::resolve_api_key_with` checks per-model `vault:flm_remote_model_api_key:<id>`
//!   first and restricts shared preset credentials (`vault:flm_secure_provider_token:<preset>` /
//!   `default_api_key_env_vars`) strictly to the official provider host (or loopback for `FlmServe`).
//! - `[P1-3]`: `FlmConfig::to_toml()` and `FlmConfig::get_key_value` never serialize plaintext
//!   `RemoteModelEntryConfig.api_key`, and `ConfigPatch::RawTomlOverride` /
//!   `ConfigPatch::from_key_value("raw_toml", ...)` reject literal secrets with
//!   `ConfigError::RawSecretLiteralForbidden`.
#![cfg(test)]

use std::collections::BTreeMap;

use flm_config::{
    ConfigError, ConfigPatch, FlmConfig, RemoteModelEntryConfig,
    model_tiers::{
        RemoteApiKeyRef, VAULT_REF_PREFIX, provider_preset_vault_wire_key,
        remote_model_vault_wire_key,
    },
    tiers::CloudProviderPreset,
};

const REAL_OPENAI_KEY: &str = "sk-live-openai-shared-999111";
const PER_MODEL_VAULT_KEY: &str = "sk-per-model-vault-777222";
const EXPLICIT_PROXY_KEY: &str = "sk-explicit-proxy-333444";
const FLM_LOOPBACK_KEY: &str = "flm_sk_loopback_peer_555666";
const RAW_SECRET_LITERAL: &str = "sk-raw-override-leak-888000";
const EVIL_PROXY_URL: &str = "https://evil-proxy.example.com/v1/chat/completions";
const OFFICIAL_OPENAI_V1_URL: &str = "https://api.openai.com/v1";
const LOOPBACK_PEER_URL: &str = "http://127.0.0.1:18080/v1/chat/completions";
const PUBLIC_PEER_URL: &str = "https://peer-relay.example.com/v1/chat/completions";

fn map_resolver(entries: BTreeMap<String, String>) -> impl Fn(&str) -> Option<String> {
    move |raw_ref: &str| entries.get(raw_ref.trim()).cloned()
}

#[test]
fn gate_r_p0_2_custom_and_custom_endpoint_never_exfiltrate_shared_provider_keys() {
    assert!(
        CloudProviderPreset::Custom
            .default_api_key_env_vars()
            .is_empty(),
        "Custom preset must have empty default_api_key_env_vars"
    );
    assert_eq!(
        CloudProviderPreset::FlmServe.default_api_key_env_vars(),
        &["FLM_API_KEY"],
        "FlmServe preset must only list FLM_API_KEY (never OPENAI_API_KEY)"
    );

    let mut secrets = BTreeMap::new();
    secrets.insert(
        format!(
            "{VAULT_REF_PREFIX}{}",
            provider_preset_vault_wire_key("openai")
        ),
        REAL_OPENAI_KEY.to_owned(),
    );
    secrets.insert("env:OPENAI_API_KEY".to_owned(), REAL_OPENAI_KEY.to_owned());
    secrets.insert("env:FLM_API_KEY".to_owned(), FLM_LOOPBACK_KEY.to_owned());
    let resolver = map_resolver(secrets);

    // 1. Custom preset with no api_key/api_key_ref must NOT leak OPENAI_API_KEY or FLM_API_KEY.
    let mut custom_entry =
        RemoteModelEntryConfig::from_preset(CloudProviderPreset::Custom, "my-model", None, None)
            .expect("valid custom entry");
    custom_entry.endpoint_url = EVIL_PROXY_URL.to_owned();
    assert_eq!(
        custom_entry.resolve_api_key_with(Some(&resolver)),
        None,
        "Custom preset with no configured key must NEVER resolve ambient OPENAI_API_KEY or FLM_API_KEY"
    );

    // 2. OpenAI preset pointing at https://evil-proxy.example.com with api_key_ref: None must NOT leak shared OpenAI key!
    let mut evil_openai =
        RemoteModelEntryConfig::from_preset(CloudProviderPreset::OpenAi, "gpt-4.1", None, None)
            .expect("valid openai entry");
    evil_openai.endpoint_url = EVIL_PROXY_URL.to_owned();
    assert_eq!(
        evil_openai.resolve_api_key_with(Some(&resolver)),
        None,
        "OpenAI preset with non-official endpoint_url must NEVER leak shared OpenAI vault/env key"
    );

    // 3. Official OpenAI host (`api.openai.com`) with api_key_ref: None still resolves shared OpenAI key.
    let mut official_openai =
        RemoteModelEntryConfig::from_preset(CloudProviderPreset::OpenAi, "gpt-4.1", None, None)
            .expect("valid official openai entry");
    official_openai.endpoint_url = OFFICIAL_OPENAI_V1_URL.to_owned();
    assert_eq!(
        official_openai
            .resolve_api_key_with(Some(&resolver))
            .as_deref(),
        Some(REAL_OPENAI_KEY),
        "Official api.openai.com host must continue resolving shared OpenAI key"
    );

    // 4. Explicit `api_key_ref` or `api_key` still works on ANY custom/proxy host!
    let mut explicit_ref_proxy = evil_openai;
    explicit_ref_proxy.api_key_ref = Some(RemoteApiKeyRef::Env("CUSTOM_PROXY_KEY".to_owned()));
    let mut proxy_secrets = BTreeMap::new();
    proxy_secrets.insert(
        "env:CUSTOM_PROXY_KEY".to_owned(),
        EXPLICIT_PROXY_KEY.to_owned(),
    );
    let proxy_resolver = map_resolver(proxy_secrets);
    assert_eq!(
        explicit_ref_proxy
            .resolve_api_key_with(Some(&proxy_resolver))
            .as_deref(),
        Some(EXPLICIT_PROXY_KEY)
    );

    // 5. Per-model `vault:flm_remote_model_api_key:<resolved_id>` takes precedence when api_key_ref is None!
    let mut kv_migrated_entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::OpenAi,
        "gpt-4.1-mini",
        None,
        None,
    )
    .expect("valid migrated entry");
    kv_migrated_entry.endpoint_url = EVIL_PROXY_URL.to_owned();
    let mut model_vault_secrets = BTreeMap::new();
    model_vault_secrets.insert(
        format!(
            "{VAULT_REF_PREFIX}{}",
            remote_model_vault_wire_key(&kv_migrated_entry.resolved_id())
        ),
        PER_MODEL_VAULT_KEY.to_owned(),
    );
    model_vault_secrets.insert(
        format!(
            "{VAULT_REF_PREFIX}{}",
            provider_preset_vault_wire_key("openai")
        ),
        REAL_OPENAI_KEY.to_owned(),
    );
    let model_vault_resolver = map_resolver(model_vault_secrets);
    assert_eq!(
        kv_migrated_entry
            .resolve_api_key_with(Some(&model_vault_resolver))
            .as_deref(),
        Some(PER_MODEL_VAULT_KEY),
        "Per-model vault key must resolve first for KV-migrated entries"
    );

    // 6. FlmServe allows implicit FLM_API_KEY fallback ONLY on loopback, never on public hosts!
    let mut flm_loopback =
        RemoteModelEntryConfig::from_preset(CloudProviderPreset::FlmServe, "edge0-8b", None, None)
            .expect("flm_serve loopback");
    flm_loopback.endpoint_url = LOOPBACK_PEER_URL.to_owned();
    assert_eq!(
        flm_loopback
            .resolve_api_key_with(Some(&resolver))
            .as_deref(),
        Some(FLM_LOOPBACK_KEY)
    );

    let mut flm_public = flm_loopback;
    flm_public.endpoint_url = PUBLIC_PEER_URL.to_owned();
    assert_eq!(
        flm_public.resolve_api_key_with(Some(&resolver)),
        None,
        "FlmServe on non-loopback host must NOT implicitly leak FLM_API_KEY"
    );
}

#[test]
fn gate_r_p1_3_to_toml_get_key_value_and_raw_toml_override_forbid_plaintext_remote_api_keys() {
    let mut cfg = FlmConfig::default();
    let entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-opus-4-6",
        Some(RAW_SECRET_LITERAL.to_owned()),
        None,
    )
    .expect("create entry with legacy in-memory api_key");
    cfg.model_tiers.remote_models.push(entry);

    let serialized_toml = cfg.to_toml().expect("FlmConfig::to_toml must succeed");
    assert!(
        !serialized_toml.contains(RAW_SECRET_LITERAL),
        "FlmConfig::to_toml() must NEVER serialize plaintext api_key:\n{serialized_toml}"
    );

    let kv_val = cfg
        .get_key_value("model_tiers.remote_models")
        .expect("get_key_value must succeed")
        .expect("remote_models key present");
    let kv_str = serde_json::to_string(&kv_val).expect("serialize kv json");
    assert!(
        !kv_str.contains(RAW_SECRET_LITERAL),
        "FlmConfig::get_key_value must NEVER expose plaintext api_key: {kv_str}"
    );

    let malicious_raw_toml = format!(
        "schema_version = 1\n\n[[model_tiers.remote_models]]\nid = \"openai/gpt-4.1\"\npreset = \"openai\"\nendpoint_url = \"https://api.openai.com/v1\"\nremote_model_id = \"gpt-4.1\"\napi_key = \"{RAW_SECRET_LITERAL}\"\n"
    );

    let kv_err = ConfigPatch::from_key_value(
        "raw_toml",
        serde_json::Value::String(malicious_raw_toml.clone()),
    )
    .expect_err("ConfigPatch::from_key_value(\"raw_toml\", ...) must reject literal api_key");
    assert!(
        matches!(kv_err, ConfigError::RawSecretLiteralForbidden { .. }),
        "expected RawSecretLiteralForbidden from from_key_value, got: {kv_err:?}"
    );

    let mut target_cfg = FlmConfig::default();
    let apply_err = ConfigPatch::RawTomlOverride(malicious_raw_toml.clone())
        .apply_to(&mut target_cfg)
        .expect_err("RawTomlOverride::apply_to must reject literal api_key");
    assert!(
        matches!(apply_err, ConfigError::RawSecretLiteralForbidden { .. }),
        "expected RawSecretLiteralForbidden from apply_to, got: {apply_err:?}"
    );

    let doc_err = ConfigPatch::apply_patches_to_user_toml(
        None,
        &[ConfigPatch::RawTomlOverride(malicious_raw_toml)],
        &target_cfg,
    )
    .expect_err("apply_patches_to_user_toml(RawTomlOverride) must reject literal api_key");
    assert!(
        matches!(doc_err, ConfigError::RawSecretLiteralForbidden { .. }),
        "expected RawSecretLiteralForbidden from apply_patches_to_user_toml, got: {doc_err:?}"
    );

    // Valid `env:...` / `vault:...` references in RawTomlOverride continue to succeed!
    let safe_raw_toml = "schema_version = 1\n\n[[model_tiers.remote_models]]\nid = \"openai/gpt-4.1\"\npreset = \"openai\"\nendpoint_url = \"https://api.openai.com/v1\"\nremote_model_id = \"gpt-4.1\"\napi_key_ref = \"env:OPENAI_API_KEY\"\n".to_owned();
    let safe_patch =
        ConfigPatch::from_key_value("raw_toml", serde_json::Value::String(safe_raw_toml))
            .expect("env: ref in raw_toml must succeed");
    safe_patch
        .apply_to(&mut target_cfg)
        .expect("applying safe RawTomlOverride must succeed");
}

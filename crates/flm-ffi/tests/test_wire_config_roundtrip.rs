// verification-level: V5
#![forbid(unsafe_code)]
//! Round-trip TOML persistence and `FlmConfig` projection tests for `WireAppConfig` (`L84.I.1`).
#![cfg(test)]

use flm_ffi::api::config::{
    DEFAULT_CLASS_S_CHUNK_SIZE, DEFAULT_MAX_RSS_GIB, DEFAULT_VRAM_HEADROOM_MIB, PrivacyConfig,
    ResourceBudgetConfig, ShellConfig, WireAppConfig, resolve_deep_link,
};

#[test]
fn wire_app_config_roundtrips_direct_config_toml_sections() {
    let custom = WireAppConfig {
        shell: ShellConfig {
            enabled_on_mobile: true,
            full_shell: true,
            default_engine: "zsh".to_owned(),
        },
        privacy: PrivacyConfig {
            anonymous_mode: true,
            redact_secrets_in_logs: false,
            network_quarantine_strict: true,
        },
        resources: ResourceBudgetConfig {
            max_rss_gib: 16,
            vram_headroom_mib: 1024,
            class_s_chunk_size: 8192,
        },
    };

    let toml_text = custom
        .to_toml()
        .expect("WireAppConfig::to_toml must succeed");
    assert!(toml_text.contains("[shell]"));
    assert!(toml_text.contains("[privacy]"));
    assert!(toml_text.contains("[resources]"));
    assert!(toml_text.contains("enabled_on_mobile = true"));
    assert!(toml_text.contains("full_shell = true"));
    assert!(toml_text.contains("default_engine = \"zsh\""));
    assert!(toml_text.contains("anonymous_mode = true"));
    assert!(toml_text.contains("redact_secrets_in_logs = false"));
    assert!(toml_text.contains("network_quarantine_strict = true"));
    assert!(toml_text.contains("max_rss_gib = 16"));
    assert!(toml_text.contains("vram_headroom_mib = 1024"));
    assert!(toml_text.contains("class_s_chunk_size = 8192"));

    let decoded =
        WireAppConfig::from_toml(&toml_text).expect("WireAppConfig::from_toml must succeed");
    assert_eq!(decoded.resources.max_rss_gib, 16);
    assert_eq!(decoded, custom);
}

#[test]
fn wire_app_config_roundtrips_through_canonical_flm_config_toml() {
    let defaults = WireAppConfig::default();
    assert!(!defaults.shell.enabled_on_mobile);
    assert!(!defaults.shell.full_shell);
    assert_eq!(defaults.shell.default_engine, "sh");
    assert!(!defaults.privacy.anonymous_mode);
    assert!(defaults.privacy.redact_secrets_in_logs);
    assert!(!defaults.privacy.network_quarantine_strict);
    assert_eq!(defaults.resources.max_rss_gib, DEFAULT_MAX_RSS_GIB);
    assert_eq!(
        defaults.resources.vram_headroom_mib,
        DEFAULT_VRAM_HEADROOM_MIB
    );
    assert_eq!(
        defaults.resources.class_s_chunk_size,
        DEFAULT_CLASS_S_CHUNK_SIZE
    );

    let mutated = WireAppConfig {
        shell: ShellConfig {
            enabled_on_mobile: true,
            full_shell: true,
            default_engine: "bash".to_owned(),
        },
        privacy: PrivacyConfig {
            anonymous_mode: true,
            redact_secrets_in_logs: false,
            network_quarantine_strict: true,
        },
        resources: ResourceBudgetConfig {
            max_rss_gib: 24,
            vram_headroom_mib: 2048,
            class_s_chunk_size: 16384,
        },
    };

    let updated_agent_toml = mutated
        .apply_to_flm_toml("")
        .expect("apply_to_flm_toml on empty config must succeed");

    let reparsed_from_agent_toml = WireAppConfig::from_toml(&updated_agent_toml)
        .expect("from_toml on canonical FlmConfig TOML must succeed");
    assert_eq!(reparsed_from_agent_toml, mutated);

    let flm_cfg = flm_config::FlmConfig::from_toml(&updated_agent_toml)
        .expect("updated agent.toml must be valid FlmConfig");
    assert!(flm_cfg.shell.enabled_on_mobile);
    assert!(flm_cfg.shell.full_shell);
    assert_eq!(flm_cfg.shell.shell_program.as_deref(), Some("bash"));
    assert!(flm_cfg.execution.default_mode.is_anonymous());
    assert!(!flm_cfg.network.allow_lan_access);
}

#[test]
fn ffi_resolve_deep_link_validates_and_parses() {
    let chat = resolve_deep_link("flm://chat?prompt=Hello%20world".to_owned())
        .expect("valid flm://chat URI must resolve");
    let formatted = chat.to_uri_string();
    assert_eq!(formatted, "flm://chat?prompt=Hello%20world");

    let err = resolve_deep_link("flm://open?file=../../etc/passwd".to_owned())
        .expect_err("path traversal must fail over FFI");
    assert!(err.to_string().contains("traversal"));
}

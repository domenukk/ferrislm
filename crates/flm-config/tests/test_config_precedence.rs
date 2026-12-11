// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive unit and integration test suite for `flm-config` schema, precedence chain,
//! fail-loud validation, secret references, and security evaluations.
#![cfg(test)]

use std::{
    fs,
    net::{IpAddr, Ipv4Addr},
    path::PathBuf,
    str::FromStr,
};

use flm_config::{
    ApprovalGrantScope, CliOverrides, ConfigError, ConfigLayer, ConfigLoader,
    ConversationConfigOverride, Decision, FlmConfig, LayerPaths, SecretRef, SessionExecutionMode,
};
use tempfile::tempdir;

#[test]
fn test_default_config_integrity() {
    let loader = ConfigLoader::from_layer_paths(LayerPaths::default()).with_env_prefix(None);

    let resolved = loader.load().expect("default config should load cleanly");
    assert_eq!(resolved.config.schema_version, 1);
    assert_eq!(
        resolved.config.execution.default_mode,
        SessionExecutionMode::Standard
    );
    assert!(resolved.config.execution.confirm_yolo_activation);
    assert!(resolved.config.shell.enabled_on_desktop);
    assert!(!resolved.config.storage.encrypted);
    assert_eq!(
        resolved.provenance.layer_for("execution.default_mode"),
        ConfigLayer::Default
    );
}

#[test]
fn test_precedence_system_user_workspace_order() {
    let temp = tempdir().expect("tempdir");
    let system_file = temp.path().join("system.toml");
    let user_file = temp.path().join("user.toml");
    let workspace_file = temp.path().join("workspace.toml");

    // System: enable encrypted storage
    fs::write(
        &system_file,
        r"
schema_version = 1
[storage]
encrypted = true
",
    )
    .expect("write system");

    // User: set default routing to "anthropic"
    fs::write(
        &user_file,
        r#"
schema_version = 1
[routing]
default = "anthropic"
"#,
    )
    .expect("write user");

    // Workspace: set execution mode to anonymous and custom app local root
    fs::write(
        &workspace_file,
        r#"
schema_version = 1
[execution]
default_mode = "anonymous"
[sandbox]
app_local_root = "/tmp/workspace_sandbox"
"#,
    )
    .expect("write workspace");

    let loader = ConfigLoader::from_layer_paths(LayerPaths {
        system: Some(system_file),
        user: Some(user_file),
        workspace: Some(workspace_file),
    })
    .with_workspace_trusted(true)
    .with_env_prefix(None);

    let resolved = loader.load().expect("load precedence chain");

    assert!(resolved.config.storage.encrypted);
    assert_eq!(
        resolved.provenance.layer_for("storage.encrypted"),
        ConfigLayer::System
    );

    assert_eq!(resolved.config.routing.default, "anthropic");
    assert_eq!(
        resolved.provenance.layer_for("routing.default"),
        ConfigLayer::User
    );

    assert_eq!(
        resolved.config.execution.default_mode,
        SessionExecutionMode::Anonymous
    );
    assert_eq!(
        resolved.provenance.layer_for("execution.default_mode"),
        ConfigLayer::Workspace
    );
    assert_eq!(
        resolved.config.sandbox.app_local_root,
        "/tmp/workspace_sandbox"
    );
}

#[test]
fn test_env_var_overrides() {
    let custom_env = vec![
        (
            "FLM_TEST_ENV_EXECUTION__DEFAULT_MODE".to_owned(),
            "yolo".to_owned(),
        ),
        (
            "FLM_TEST_ENV_STORAGE__ENCRYPTED".to_owned(),
            "true".to_owned(),
        ),
        (
            "FLM_TEST_ENV_SHELL__ENABLED_ON_DESKTOP".to_owned(),
            "false".to_owned(),
        ),
    ];

    let loader = ConfigLoader::from_layer_paths(LayerPaths::default())
        .with_custom_env(Some(custom_env))
        .with_env_prefix(Some("FLM_TEST_ENV_".to_owned()));

    let resolved = loader.load().expect("load env overrides");

    assert_eq!(
        resolved.config.execution.default_mode,
        SessionExecutionMode::Yolo
    );
    assert_eq!(
        resolved.provenance.layer_for("execution.default_mode"),
        ConfigLayer::Environment
    );
    assert!(resolved.config.storage.encrypted);
    assert_eq!(
        resolved.provenance.layer_for("storage.encrypted"),
        ConfigLayer::Environment
    );
    assert!(!resolved.config.shell.enabled_on_desktop);
    assert_eq!(
        resolved.provenance.layer_for("shell.enabled_on_desktop"),
        ConfigLayer::Environment
    );
}

#[test]
fn test_cli_flag_overrides() {
    let cli = CliOverrides {
        execution_mode: Some(SessionExecutionMode::Anonymous),
        store_dir: Some("/var/flm/data".to_owned()),
        default_backend: Some("openai".to_owned()),
        models_dir: Some("/models/cache".to_owned()),
        encrypted: Some(true),
        shell_enabled: Some(false),
    };

    let loader = ConfigLoader::from_layer_paths(LayerPaths::default())
        .with_env_prefix(None)
        .with_cli_overrides(Some(cli));

    let resolved = loader.load().expect("load cli overrides");

    assert_eq!(
        resolved.config.execution.default_mode,
        SessionExecutionMode::Anonymous
    );
    assert_eq!(
        resolved.provenance.layer_for("execution.default_mode"),
        ConfigLayer::CliFlag
    );
    assert_eq!(
        resolved.config.storage.store_dir.as_deref(),
        Some("/var/flm/data")
    );
    assert_eq!(resolved.config.routing.default, "openai");
    assert_eq!(
        resolved.config.backends.local.models_dir.as_deref(),
        Some("/models/cache")
    );
    assert!(resolved.config.storage.encrypted);
    assert!(!resolved.config.shell.enabled_on_desktop);
}

#[test]
fn test_narrowing_only_conversation_overrides() {
    // 1. Standard -> Anonymous (allowed narrowing)
    let loader_narrow = ConfigLoader::from_layer_paths(LayerPaths::default())
        .with_env_prefix(None)
        .with_conversation_override(Some(ConversationConfigOverride {
            execution_mode: Some(SessionExecutionMode::Anonymous),
            confirm_yolo: false,
            sandbox_root: None,
            disable_network: Some(true),
        }));

    let res = loader_narrow.load().expect("narrowing override succeeds");
    assert_eq!(
        res.config.execution.default_mode,
        SessionExecutionMode::Anonymous
    );
    assert!(!res.config.network.allow_lan_access);

    // 2. Standard -> Yolo without confirm_yolo (rejected widening)
    let loader_widen_unconfirmed = ConfigLoader::from_layer_paths(LayerPaths::default())
        .with_env_prefix(None)
        .with_conversation_override(Some(ConversationConfigOverride {
            execution_mode: Some(SessionExecutionMode::Yolo),
            confirm_yolo: false,
            sandbox_root: None,
            disable_network: None,
        }));

    let err = loader_widen_unconfirmed
        .load()
        .expect_err("unconfirmed widening must fail");
    assert!(matches!(err, ConfigError::WideningOverrideForbidden { .. }));

    // 3. Standard -> Yolo with confirm_yolo: true (allowed with confirmation)
    let loader_widen_confirmed = ConfigLoader::from_layer_paths(LayerPaths::default())
        .with_env_prefix(None)
        .with_conversation_override(Some(ConversationConfigOverride {
            execution_mode: Some(SessionExecutionMode::Yolo),
            confirm_yolo: true,
            sandbox_root: None,
            disable_network: None,
        }));

    let res_yolo = loader_widen_confirmed
        .load()
        .expect("confirmed yolo override succeeds");
    assert_eq!(
        res_yolo.config.execution.default_mode,
        SessionExecutionMode::Yolo
    );
}

#[test]
fn test_deny_unknown_fields_fails_loudly() {
    let toml_with_unknown = r#"
schema_version = 1
unknown_top_level_key = "should_fail"
"#;
    let err = FlmConfig::from_toml(toml_with_unknown).expect_err("unknown key must fail");
    assert!(matches!(err, ConfigError::TomlParse { .. }));
}

#[test]
fn test_secrets_by_reference_only() {
    // 1. Valid keychain reference
    let sec_kc = SecretRef::from_str("keychain:anthropic_key").expect("valid keychain ref");
    assert_eq!(sec_kc.scheme(), "keychain");
    assert_eq!(sec_kc.target_name(), "anthropic_key");

    // 2. Valid env reference
    let sec_env = SecretRef::from_str("env:ANTHROPIC_API_KEY").expect("valid env ref");
    assert_eq!(sec_env.scheme(), "env");
    assert_eq!(sec_env.target_name(), "ANTHROPIC_API_KEY");

    // 3. Literal secret string without prefix MUST fail loud
    let err_literal =
        SecretRef::from_str("sk-ant-api03-abcdef123456").expect_err("literal secret must fail");
    assert!(matches!(
        err_literal,
        ConfigError::RawSecretLiteralForbidden { .. }
    ));

    // 4. Remote backend TOML with valid reference
    let toml_valid = r#"
schema_version = 1
[[backends.remote]]
id = "anthropic"
endpoint = "https://api.anthropic.com/v1"
api_key_ref = "keychain:anthropic"
models = ["claude-3-5-sonnet"]
"#;
    let cfg = FlmConfig::from_toml(toml_valid).expect("valid secret ref parses");
    assert_eq!(cfg.backends.remote.len(), 1);
    assert_eq!(
        cfg.backends.remote[0].api_key_ref,
        Some(SecretRef::Keychain("anthropic".to_owned()))
    );

    // 5. Remote backend TOML with raw literal secret MUST fail
    let toml_invalid_secret = r#"
schema_version = 1
[[backends.remote]]
id = "anthropic"
endpoint = "https://api.anthropic.com/v1"
api_key_ref = "sk-ant-live-token-literal"
models = ["claude-3-5-sonnet"]
"#;
    let err_backend =
        FlmConfig::from_toml(toml_invalid_secret).expect_err("raw secret in TOML must fail");
    assert!(matches!(err_backend, ConfigError::TomlParse { .. }));
}

#[test]
fn test_malformed_toml_and_empty_paths_fail_loudly() {
    // Malformed TOML syntax
    let err_syntax = FlmConfig::from_toml("this is not valid toml = [[[").expect_err("syntax");
    assert!(matches!(err_syntax, ConfigError::TomlParse { .. }));

    // Empty allowlist entry
    let mut cfg = FlmConfig::default();
    cfg.filesystem.allowlist.files.push("   ".to_owned());
    let err_empty = cfg.validate().expect_err("empty allowlist entry fails");
    assert!(matches!(
        err_empty,
        ConfigError::UnresolvableAllowlistEntry { .. }
    ));
}

#[test]
fn test_security_evaluations() {
    let mut cfg = FlmConfig::default();
    cfg.filesystem.denylist.paths = vec!["~/.ssh".to_owned(), "/etc".to_owned()];
    cfg.shell.deny_patterns = vec!["rm -rf /*".to_owned(), ":(){ :|:& };:".to_owned()];

    // 1. Hard denylist filesystem access denied even in YOLO mode
    let ssh_path = PathBuf::from("~/.ssh/id_rsa");
    assert_eq!(
        cfg.evaluate_fs_access(SessionExecutionMode::Yolo, &ssh_path, false),
        Decision::Deny
    );
    assert_eq!(
        cfg.evaluate_fs_access(SessionExecutionMode::Standard, &ssh_path, false),
        Decision::Deny
    );

    // 2. Hard denylist shell command denied even in YOLO mode
    assert_eq!(
        cfg.evaluate_shell_command(SessionExecutionMode::Yolo, "rm -rf /*"),
        Decision::Deny
    );
    assert_eq!(
        cfg.evaluate_shell_command(SessionExecutionMode::Standard, ":(){ :|:& };:"),
        Decision::Deny
    );

    // 3. Network SSRF protection blocks cloud metadata and loopback
    let meta_ip = IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254));
    let loopback_ip = IpAddr::V4(Ipv4Addr::LOCALHOST);
    assert_eq!(
        cfg.evaluate_network_access(
            SessionExecutionMode::Yolo,
            "metadata.google.internal",
            &meta_ip
        ),
        Decision::Deny
    );
    assert_eq!(
        cfg.evaluate_network_access(SessionExecutionMode::Yolo, "localhost", &loopback_ip),
        Decision::Deny
    );

    // 4. Grant scopes application
    let mut config_grant = FlmConfig::default();
    assert!(config_grant.apply_grant_scope(
        &ApprovalGrantScope::AllowThisFileAlways,
        "/workspace/project/README.md"
    ));
    assert!(config_grant.is_file_allowlisted(&PathBuf::from("/workspace/project/README.md")));

    assert!(
        config_grant.apply_grant_scope(&ApprovalGrantScope::AllowCommandPrefixAlways, "pytest")
    );
    assert!(config_grant.is_shell_command_allowlisted("pytest tests/test_foo.py"));
}

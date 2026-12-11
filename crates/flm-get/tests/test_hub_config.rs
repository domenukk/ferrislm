// verification-level: V5
#![forbid(unsafe_code)]
//! Tests for `L84.D.2`: building a [`HubClientConfig`] from the `[hub]` section of `agent.toml`
//! (token secret reference, mirror endpoint, parallelism) and the explicit builder overrides
//! used by the CLI flags. No test touches the network.
#![cfg(test)]

use flm_config::{FlmConfig, SecretRef, hub::HubConfig};
use flm_get::{HubClientConfig, HubError, MAX_PARALLEL_FILE_DOWNLOADS, validate_endpoint_url};

/// Environment variable that `cargo test` always sets for the test process.
const ALWAYS_SET_ENV_VAR: &str = "CARGO_PKG_NAME";
/// Value of [`ALWAYS_SET_ENV_VAR`] inside this crate's tests.
const ALWAYS_SET_ENV_VALUE: &str = "flm-get";
/// Environment variable that is never set anywhere.
const NEVER_SET_ENV_VAR: &str = "FLM_GET_TEST_L84_D2_UNSET_TOKEN_VAR";
/// Mirror endpoint used by the tests (never contacted).
const MIRROR_ENDPOINT: &str = "https://hf-mirror.example/models";

fn config_with_hub(hub: HubConfig) -> FlmConfig {
    FlmConfig {
        hub,
        ..FlmConfig::default()
    }
}

#[test]
fn test_hub_config_defaults_match_environment_derived_client_config() {
    let from_config = HubClientConfig::from_flm_config(&FlmConfig::default())
        .expect("default [hub] section must be valid");
    let from_env = HubClientConfig::default();
    assert_eq!(from_config, from_env);
    assert_eq!(from_config.max_parallel_files, MAX_PARALLEL_FILE_DOWNLOADS);
}

#[test]
fn test_hub_config_token_ref_resolves_from_environment() {
    let config = config_with_hub(HubConfig {
        token_ref: Some(SecretRef::env(ALWAYS_SET_ENV_VAR)),
        ..HubConfig::default()
    });
    let client_config =
        HubClientConfig::from_flm_config(&config).expect("token reference must resolve");
    assert_eq!(
        client_config.auth_token.as_deref(),
        Some(ALWAYS_SET_ENV_VALUE)
    );
}

#[test]
fn test_hub_config_dangling_token_ref_is_a_typed_error() {
    let config = config_with_hub(HubConfig {
        token_ref: Some(SecretRef::env(NEVER_SET_ENV_VAR)),
        ..HubConfig::default()
    });
    let Err(err) = HubClientConfig::from_flm_config(&config) else {
        panic!("an unresolvable token reference must fail, not silently download anonymously");
    };
    assert!(
        matches!(&err, HubError::UnresolvedTokenRef { reference } if reference == &format!("env:{NEVER_SET_ENV_VAR}")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_hub_config_endpoint_and_parallelism_override_environment_defaults() {
    let config = config_with_hub(HubConfig {
        token_ref: None,
        endpoint: Some(MIRROR_ENDPOINT.to_owned()),
        max_parallel_files: 2,
    });
    let client_config = HubClientConfig::from_flm_config(&config).expect("valid [hub] section");
    assert_eq!(
        client_config.endpoint_override.as_deref(),
        Some(MIRROR_ENDPOINT),
        "[hub].endpoint must win over HF_ENDPOINT"
    );
    assert_eq!(client_config.max_parallel_files, 2);
}

#[test]
fn test_hub_config_invalid_section_is_rejected_before_any_lookup() {
    let bad_endpoint = config_with_hub(HubConfig {
        endpoint: Some("ftp://mirror.example".to_owned()),
        ..HubConfig::default()
    });
    assert!(matches!(
        HubClientConfig::from_flm_config(&bad_endpoint),
        Err(HubError::HubConfig { .. })
    ));
    let zero_parallelism = config_with_hub(HubConfig {
        max_parallel_files: 0,
        ..HubConfig::default()
    });
    assert!(matches!(
        HubClientConfig::from_flm_config(&zero_parallelism),
        Err(HubError::HubConfig { .. })
    ));
}

#[test]
fn test_hub_config_builder_overrides_win_over_section_values() {
    let config = config_with_hub(HubConfig {
        token_ref: None,
        endpoint: Some(MIRROR_ENDPOINT.to_owned()),
        max_parallel_files: 3,
    });
    let client_config = HubClientConfig::from_flm_config(&config)
        .expect("valid [hub] section")
        .with_endpoint("http://cli-mirror.example:8080/")
        .expect("valid CLI mirror")
        .with_token_from_env(ALWAYS_SET_ENV_VAR)
        .expect("CLI token env var is set")
        .with_max_parallel_files(1)
        .expect("parallelism of one is valid");
    assert_eq!(
        client_config.endpoint_override.as_deref(),
        Some("http://cli-mirror.example:8080"),
        "CLI --mirror must win over [hub].endpoint and lose its trailing slash"
    );
    assert_eq!(
        client_config.auth_token.as_deref(),
        Some(ALWAYS_SET_ENV_VALUE)
    );
    assert_eq!(client_config.max_parallel_files, 1);
}

#[test]
fn test_hub_config_builder_rejects_invalid_inputs_with_typed_errors() {
    assert!(matches!(
        HubClientConfig::default().with_max_parallel_files(0),
        Err(HubError::InvalidParallelism { requested: 0 })
    ));
    assert!(matches!(
        HubClientConfig::default().with_token_from_env(NEVER_SET_ENV_VAR),
        Err(HubError::UnresolvedTokenRef { .. })
    ));
    for bad in [
        "",
        "   ",
        "ftp://mirror.example",
        "mirror.example",
        "https://",
    ] {
        assert!(
            matches!(
                HubClientConfig::default().with_endpoint(bad),
                Err(HubError::InvalidUrl { .. })
            ),
            "{bad:?} must be rejected as a hub endpoint"
        );
    }
    assert_eq!(
        validate_endpoint_url(" https://mirror.example/ ").expect("valid endpoint"),
        "https://mirror.example"
    );
}

#![forbid(unsafe_code)]
//! `[hub]` section of `agent.toml`: model hub authentication, mirror endpoint and transfer
//! parallelism consumed by `flm-get` (`L84.D.2`).
//!
//! Precedence (highest first): CLI flags / FFI parameters → `[hub]` → `HF_TOKEN` /
//! `HUGGING_FACE_HUB_TOKEN` / `HF_ENDPOINT` process environment. The token is always a
//! [`SecretRef`] pointer (`env:VAR` or `keychain:KEY`); a literal token in `agent.toml` is
//! rejected at parse time by [`SecretRef`]'s deserializer.

use serde::{Deserialize, Serialize};

use crate::{error::ConfigError, secrets::SecretRef};

/// Default upper bound on concurrently transferred repository files.
pub const DEFAULT_HUB_MAX_PARALLEL_FILES: usize = 4;

/// Largest accepted `[hub].max_parallel_files`; bounds the number of simultaneous connections
/// one download opens against a hub or mirror.
pub const MAX_HUB_PARALLEL_FILES: usize = 32;

/// Dotted key of `[hub].endpoint` in diagnostics.
pub const HUB_ENDPOINT_KEY: &str = "hub.endpoint";

/// Dotted key of `[hub].max_parallel_files` in diagnostics.
pub const HUB_MAX_PARALLEL_FILES_KEY: &str = "hub.max_parallel_files";

/// URL scheme prefixes accepted for `[hub].endpoint`.
const ACCEPTED_ENDPOINT_SCHEMES: [&str; 2] = ["http://", "https://"];

/// `[hub]` section: hub credentials, mirror endpoint and download parallelism.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HubConfig {
    /// Secret reference for the hub Bearer token (`env:HF_TOKEN`, `keychain:hf-token`).
    ///
    /// Overrides the `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` environment variables when set. A
    /// reference that resolves to no value is an error at download time, not silent anonymity.
    #[serde(default)]
    pub token_ref: Option<SecretRef>,
    /// Absolute `http(s)` base URL of a Hugging Face compatible mirror (overrides `HF_ENDPOINT`).
    #[serde(default)]
    pub endpoint: Option<String>,
    /// Upper bound on concurrently transferred files, between 1 and
    /// [`MAX_HUB_PARALLEL_FILES`] inclusive (default [`DEFAULT_HUB_MAX_PARALLEL_FILES`]).
    #[serde(default = "default_max_parallel_files")]
    pub max_parallel_files: usize,
}

impl Default for HubConfig {
    fn default() -> Self {
        Self {
            token_ref: None,
            endpoint: None,
            max_parallel_files: DEFAULT_HUB_MAX_PARALLEL_FILES,
        }
    }
}

impl HubConfig {
    /// Validates the section: `endpoint` must be an absolute `http(s)` URL with a host and
    /// `max_parallel_files` must lie between 1 and [`MAX_HUB_PARALLEL_FILES`] inclusive.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] naming the offending key.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if let Some(endpoint) = &self.endpoint {
            validate_hub_endpoint(endpoint)?;
        }
        if self.max_parallel_files == 0 || self.max_parallel_files > MAX_HUB_PARALLEL_FILES {
            return Err(ConfigError::InvalidValue {
                key: HUB_MAX_PARALLEL_FILES_KEY.to_owned(),
                value: self.max_parallel_files.to_string(),
                expected: format!("integer between 1 and {MAX_HUB_PARALLEL_FILES}"),
            });
        }
        Ok(())
    }
}

/// Validates `endpoint` as an absolute `http://` or `https://` URL with a non-empty host and
/// no whitespace.
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] for `hub.endpoint` otherwise.
pub fn validate_hub_endpoint(endpoint: &str) -> Result<(), ConfigError> {
    let invalid = |expected: &str| ConfigError::InvalidValue {
        key: HUB_ENDPOINT_KEY.to_owned(),
        value: endpoint.to_owned(),
        expected: expected.to_owned(),
    };
    let trimmed = endpoint.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(invalid("absolute http(s) URL without whitespace"));
    }
    let Some(rest) = ACCEPTED_ENDPOINT_SCHEMES
        .iter()
        .find_map(|scheme| trimmed.strip_prefix(scheme))
    else {
        return Err(invalid("URL starting with http:// or https://"));
    };
    let host = rest.split_once('/').map_or(rest, |(host, _path)| host);
    if host.is_empty() {
        return Err(invalid("URL with a non-empty host"));
    }
    Ok(())
}

const fn default_max_parallel_files() -> usize {
    DEFAULT_HUB_MAX_PARALLEL_FILES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_hub_config_validates() {
        assert!(HubConfig::default().validate().is_ok());
    }

    #[test]
    fn test_hub_config_parses_token_ref_endpoint_and_parallelism() {
        let parsed: HubConfig = toml::from_str(
            r#"
token_ref = "env:HF_TOKEN"
endpoint = "https://hf-mirror.example"
max_parallel_files = 8
"#,
        )
        .expect("valid [hub] table");
        assert_eq!(parsed.token_ref, Some(SecretRef::env("HF_TOKEN")));
        assert_eq!(
            parsed.endpoint.as_deref(),
            Some("https://hf-mirror.example")
        );
        assert_eq!(parsed.max_parallel_files, 8);
        assert!(parsed.validate().is_ok());
    }

    #[test]
    fn test_hub_config_rejects_literal_token() {
        let parsed: Result<HubConfig, toml::de::Error> =
            toml::from_str(r#"token_ref = "hf_literal_secret_value""#);
        assert!(
            parsed.is_err(),
            "a literal token must be rejected by the SecretRef deserializer"
        );
    }

    #[test]
    fn test_hub_config_rejects_invalid_endpoint_and_parallelism() {
        let bad_endpoint = HubConfig {
            endpoint: Some("ftp://mirror.example".to_owned()),
            ..HubConfig::default()
        };
        assert!(matches!(
            bad_endpoint.validate(),
            Err(ConfigError::InvalidValue { key, .. }) if key == HUB_ENDPOINT_KEY
        ));
        let no_host = HubConfig {
            endpoint: Some("https:///models".to_owned()),
            ..HubConfig::default()
        };
        assert!(no_host.validate().is_err());
        let zero = HubConfig {
            max_parallel_files: 0,
            ..HubConfig::default()
        };
        assert!(matches!(
            zero.validate(),
            Err(ConfigError::InvalidValue { key, .. }) if key == HUB_MAX_PARALLEL_FILES_KEY
        ));
        let too_many = HubConfig {
            max_parallel_files: MAX_HUB_PARALLEL_FILES + 1,
            ..HubConfig::default()
        };
        assert!(too_many.validate().is_err());
    }
}

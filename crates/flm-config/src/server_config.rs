#![forbid(unsafe_code)]
//! `[server]` and `[[server.tokens]]` configuration for HTTP/SSE/WebSocket & MCP serving (`flm-serve`).
//!
//! Supports multi-tenant Bearer / `x-goog-api-key` authentication, `.env` / `agent.local.toml` secret
//! resolution, and fine-grained per-token rate limits and token quotas (`rpm`, `tpm`,
//! `daily_token_budget`, `total_token_budget`, `max_tokens_per_request`, `max_concurrent_requests`,
//! `allowed_models`, and `allow_mcp`).

use serde::{Deserialize, Serialize};

use crate::{error::ConfigError, secrets::SecretRef};

const KEY_SERVER_TOOLS_SEARCH_ENDPOINT: &str = "server.tools.search_endpoint";
const KEY_LEGACY_SERVE_TOOLS: &str = "serve.tools";
const URL_SCHEME_HTTP: &str = "http";
const URL_SCHEME_HTTPS: &str = "https";
const URL_SCHEME_DELIMITER: &str = "://";
const URL_BACKSLASH: char = '\\';
const URL_USERINFO_AT: char = '@';
const URL_IPV6_OPEN: char = '[';
const URL_IPV6_CLOSE: char = ']';
const URL_PORT_COLON: char = ':';

const fn default_true() -> bool {
    true
}

/// Validates a `[server.tools] search_endpoint` HTTP(S) URL (scheme, authority, host, optional port).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `raw` is empty, contains control/whitespace characters,
/// uses a scheme other than `http` or `https`, contains userinfo or backslashes, or has a malformed
/// host/port.
pub fn validate_search_endpoint_url(key: &str, raw: &str) -> Result<String, ConfigError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: raw.to_owned(),
            expected: "non-empty http:// or https:// URL".to_owned(),
        });
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: raw.to_owned(),
            expected: "http:// or https:// URL without whitespace or control characters".to_owned(),
        });
    }
    let Some((scheme_part, rest)) = trimmed.split_once(URL_SCHEME_DELIMITER) else {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: trimmed.to_owned(),
            expected: "URL starting with 'https://' or 'http://'".to_owned(),
        });
    };
    let scheme = scheme_part.to_ascii_lowercase();
    if scheme != URL_SCHEME_HTTP && scheme != URL_SCHEME_HTTPS {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: trimmed.to_owned(),
            expected: "URL with 'http' or 'https' scheme".to_owned(),
        });
    }
    let end_idx = rest
        .find(['/', '?', '#', URL_BACKSLASH])
        .unwrap_or(rest.len());
    if rest.as_bytes().get(end_idx) == Some(&(URL_BACKSLASH as u8)) {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: trimmed.to_owned(),
            expected: "URL authority without backslash characters".to_owned(),
        });
    }
    let authority = rest.get(..end_idx).unwrap_or(rest);
    if authority.is_empty() || authority.contains(URL_USERINFO_AT) {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: trimmed.to_owned(),
            expected: "URL with non-empty host authority and no embedded credentials".to_owned(),
        });
    }
    validate_endpoint_authority(key, trimmed, authority)?;
    Ok(trimmed.to_owned())
}

fn validate_endpoint_authority(
    key: &str,
    full_url: &str,
    authority: &str,
) -> Result<(), ConfigError> {
    if authority.starts_with(URL_IPV6_OPEN) {
        let Some(close_idx) = authority.find(URL_IPV6_CLOSE) else {
            return Err(ConfigError::InvalidValue {
                key: key.to_owned(),
                value: full_url.to_owned(),
                expected: "balanced bracketed IPv6 literal in URL authority".to_owned(),
            });
        };
        let v6_str = authority.get(1..close_idx).unwrap_or("");
        if v6_str.parse::<std::net::Ipv6Addr>().is_err() {
            return Err(ConfigError::InvalidValue {
                key: key.to_owned(),
                value: full_url.to_owned(),
                expected: "valid IPv6 literal inside '[...]'".to_owned(),
            });
        }
        let trailing = authority.get(close_idx + 1..).unwrap_or("");
        if let Some(port_str) = trailing.strip_prefix(URL_PORT_COLON) {
            return validate_nonzero_port(key, full_url, port_str);
        }
        if !trailing.is_empty() {
            return Err(ConfigError::InvalidValue {
                key: key.to_owned(),
                value: full_url.to_owned(),
                expected: "empty suffix or ':<port>' after IPv6 literal".to_owned(),
            });
        }
        return Ok(());
    }
    if authority.contains([URL_IPV6_OPEN, URL_IPV6_CLOSE]) {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: full_url.to_owned(),
            expected: "properly bracketed IPv6 literal or valid hostname".to_owned(),
        });
    }
    if let Some((host_part, port_str)) = authority.rsplit_once(URL_PORT_COLON) {
        if host_part.is_empty() || host_part.contains(URL_PORT_COLON) {
            return Err(ConfigError::InvalidValue {
                key: key.to_owned(),
                value: full_url.to_owned(),
                expected: "non-empty hostname or bracketed IPv6 literal before ':<port>'"
                    .to_owned(),
            });
        }
        return validate_nonzero_port(key, full_url, port_str);
    }
    Ok(())
}

fn validate_nonzero_port(key: &str, full_url: &str, port_str: &str) -> Result<(), ConfigError> {
    match port_str.parse::<u16>() {
        Ok(port) if port > 0 => Ok(()),
        _ => Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: full_url.to_owned(),
            expected: "TCP port integer in 1..=65535".to_owned(),
        }),
    }
}

#[derive(Debug, Default, Deserialize)]
struct ServerToolsTomlEnvelope {
    #[serde(default)]
    server: ServerToolsParentTable,
    #[serde(default)]
    serve: LegacyServeTableGuard,
}

#[derive(Debug, Default, Deserialize)]
struct ServerToolsParentTable {
    #[serde(default)]
    tools: ServerToolsConfig,
}

#[derive(Debug, Default, Deserialize)]
struct LegacyServeTableGuard {
    #[serde(default)]
    tools: Option<toml::Value>,
}

/// Policy-gated experimental server web tools configuration (`[server.tools]` in `agent.toml`, `L179.B`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerToolsConfig {
    /// Enable `POST /api/experimental/web_search` and `POST /api/experimental/web_fetch` (`false` by default).
    #[serde(default)]
    pub expose_web: bool,
    /// Optional upstream JSON search endpoint URL (`http://` or `https://`).
    #[serde(default)]
    pub search_endpoint: Option<String>,
}

impl ServerToolsConfig {
    /// Returns `true` when both `expose_web` (`false`) and `search_endpoint` (`None`) are at defaults.
    #[must_use]
    pub const fn is_default(&self) -> bool {
        !self.expose_web && self.search_endpoint.is_none()
    }

    /// Validates `[server.tools]` fields, ensuring any configured `search_endpoint` is a well-formed
    /// `http://` or `https://` URL.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `search_endpoint` is empty, malformed, or uses a
    /// disallowed URI scheme.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if let Some(ref raw) = self.search_endpoint {
            let _validated = validate_search_endpoint_url(KEY_SERVER_TOOLS_SEARCH_ENDPOINT, raw)?;
        }
        Ok(())
    }

    /// Returns a clone with `search_endpoint` trimmed of leading/trailing whitespace.
    #[must_use]
    pub fn normalized(&self) -> Self {
        Self {
            expose_web: self.expose_web,
            search_endpoint: self.search_endpoint.as_deref().map(|s| s.trim().to_owned()),
        }
    }

    /// Deserializes and validates the canonical `[server.tools]` section from a TOML document using
    /// typed `toml::from_str` deserialization (`L179.B`).
    ///
    /// Preserves `#` fragments and TOML escape sequences inside quoted `search_endpoint` strings,
    /// enforces `deny_unknown_fields` on `[server.tools]`, and rejects non-canonical `[serve.tools]`.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if TOML syntax/types are invalid, `[serve.tools]` is used instead of
    /// canonical `[server.tools]`, or `search_endpoint` fails URL/scheme validation.
    pub fn from_toml_str(toml_src: &str) -> Result<Self, ConfigError> {
        let envelope: ServerToolsTomlEnvelope =
            toml::from_str(toml_src).map_err(|err| ConfigError::TomlParse {
                file: None,
                message: err.to_string(),
            })?;
        if envelope.serve.tools.is_some() {
            return Err(ConfigError::InvalidValue {
                key: KEY_LEGACY_SERVE_TOOLS.to_owned(),
                value: format!("[{KEY_LEGACY_SERVE_TOOLS}]"),
                expected: "canonical [server.tools] section in agent.toml".to_owned(),
            });
        }
        envelope.server.tools.validate()?;
        Ok(envelope.server.tools.normalized())
    }
}

/// Per-token authentication, rate-limit, and token-budget configuration (`[[server.tokens]]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerTokenConfig {
    /// Logical client or agent name (e.g. `"claude-code"`, `"cursor"`, `"zed"`, `"peer-agent"`).
    pub name: String,
    /// Bearer token secret (`"flm_sk_..."`) or `"env:VAR_NAME"` resolved from env / `.env` / `agent.local.toml`.
    #[serde(default, alias = "secret", alias = "key")]
    pub token: Option<String>,
    /// Secret reference pointer (`env:VAR` or `keychain:KEY`).
    #[serde(default, alias = "api_key_ref")]
    pub token_ref: Option<SecretRef>,
    /// Per-token Requests Per Minute (`RPM`) limit.
    #[serde(default)]
    pub rpm: Option<u32>,
    /// Per-token Tokens Per Minute (`TPM`) limit (prompt + completion tokens over a rolling 60s window).
    #[serde(default)]
    pub tpm: Option<u64>,
    /// Per-token rolling 24-hour token budget (`prompt_tokens + completion_tokens`).
    #[serde(default)]
    pub daily_token_budget: Option<u64>,
    /// Per-token cumulative lifetime token budget (`prompt_tokens + completion_tokens`).
    #[serde(default)]
    pub total_token_budget: Option<u64>,
    /// Per-token upper clamp on `max_tokens` per request.
    #[serde(default)]
    pub max_tokens_per_request: Option<usize>,
    /// Maximum concurrent in-flight requests allowed for this token.
    #[serde(default)]
    pub max_concurrent_requests: Option<usize>,
    /// Optional model allowlist for this token (empty = all served models permitted).
    #[serde(default)]
    pub allowed_models: Vec<String>,
    /// Whether this token is permitted to invoke JSON-RPC 2.0 `/mcp` tools (`default: true`).
    #[serde(default = "default_true")]
    pub allow_mcp: bool,
}

impl ServerTokenConfig {
    /// Resolves the secret Bearer token string from `token`, `token_ref`, or `FLM_TOKEN_<NAME>` in env / `.env` / `agent.local.toml`.
    ///
    /// Fails closed (`None`) if an explicitly configured `token = "env:<VAR>"` or `token_ref` cannot be resolved,
    /// rather than silently falling back to ambient `FLM_TOKEN_<NAME>`.
    #[must_use]
    pub fn resolve_secret(&self) -> Option<String> {
        if let Some(raw) = self
            .token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(env_var) = raw.strip_prefix("env:") {
                return crate::secrets::resolve_secret_from_env_or_local_files(env_var.trim());
            }
            return Some(raw.to_owned());
        }
        if let Some(secret_ref) = &self.token_ref {
            return match secret_ref.resolve() {
                Ok(Some(val)) if !val.trim().is_empty() => Some(val),
                Ok(_) => None,
                Err(err) => {
                    tracing::warn!(
                        token_name = %self.name,
                        error = %err,
                        "Failed resolving explicit server token_ref"
                    );
                    None
                }
            };
        }
        let env_suffix: String = self
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_uppercase()
                } else {
                    '_'
                }
            })
            .collect();
        let fallback_var = format!("FLM_TOKEN_{env_suffix}");
        crate::secrets::resolve_secret_from_env_or_local_files(&fallback_var)
    }

    /// Validates this token configuration entry.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `name` is empty/invalid or any configured quota is `0`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let trimmed_name = self.name.trim();
        if trimmed_name.is_empty() {
            return Err(ConfigError::InvalidValue {
                key: "server.tokens.name".to_owned(),
                value: self.name.clone(),
                expected: "non-empty client/token name".to_owned(),
            });
        }
        if trimmed_name
            .chars()
            .any(|c| c.is_control() || c == ':' || c == ',')
        {
            return Err(ConfigError::InvalidValue {
                key: "server.tokens.name".to_owned(),
                value: self.name.clone(),
                expected: "token name without ':', ',', or control characters".to_owned(),
            });
        }
        if self.rpm == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: format!("server.tokens[{trimmed_name}].rpm"),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        if self.tpm == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: format!("server.tokens[{trimmed_name}].tpm"),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        if self.daily_token_budget == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: format!("server.tokens[{trimmed_name}].daily_token_budget"),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        if self.total_token_budget == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: format!("server.tokens[{trimmed_name}].total_token_budget"),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        if self.max_tokens_per_request == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: format!("server.tokens[{trimmed_name}].max_tokens_per_request"),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        if self.max_concurrent_requests == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: format!("server.tokens[{trimmed_name}].max_concurrent_requests"),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        Ok(())
    }
}

/// HTTP/SSE/WebSocket & MCP server configuration section (`[server]`) in `agent.toml` / `agent.local.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// Host address to bind to (e.g. `"127.0.0.1"` or `"0.0.0.0"`).
    #[serde(default)]
    pub host: Option<String>,
    /// Listen port number (e.g. `8080`).
    #[serde(default)]
    pub port: Option<u16>,
    /// Primary API key or `"env:VAR_NAME"` credential reference for HTTP serving.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional typed secret reference (`env:VAR` or `keychain:KEY`) for primary API key.
    #[serde(default)]
    pub api_key_ref: Option<SecretRef>,
    /// Whether to strictly require Bearer / `x-goog-api-key` authentication even on loopback (`127.0.0.1`).
    #[serde(default)]
    pub require_auth: Option<bool>,
    /// Default rate limit in requests per minute (`RPM`) per client/key.
    #[serde(default)]
    pub rate_limit_rpm: Option<u32>,
    /// Default token-bucket burst capacity.
    #[serde(default)]
    pub rate_limit_burst: Option<u32>,
    /// Default `max_tokens` when omitted by a client request.
    #[serde(default)]
    pub default_max_tokens: Option<usize>,
    /// Server-wide upper clamp for `max_tokens`.
    #[serde(default)]
    pub max_tokens_cap: Option<usize>,
    /// Allowed CORS origins for browser clients.
    #[serde(default)]
    pub cors_origins: Vec<String>,
    /// Whether to bind a local `0600` Unix Domain Socket (`flm.sock`) on Unix hosts.
    #[serde(default)]
    pub enable_unix_socket: Option<bool>,
    /// Optional explicit Unix Domain Socket path.
    #[serde(default)]
    pub unix_socket_path: Option<String>,
    /// Named client API tokens with per-token rate limits and token quotas (`[[server.tokens]]`).
    #[serde(default, alias = "api_keys")]
    pub tokens: Vec<ServerTokenConfig>,
    /// Chunk-level cache reuse minimum threshold in tokens (`0` disables, `L145.A.1`).
    #[serde(default)]
    pub cache_reuse_min_tokens: Option<usize>,
    /// Maximum periodic context checkpoints per session for SWA and recurrent state (`0` disables, `L145.A.2`).
    #[serde(default, alias = "swa_checkpoints")]
    pub ctx_checkpoints: Option<usize>,
    /// Policy-gated experimental server web tools (`[server.tools]`, `L179.B`).
    #[serde(default, skip_serializing_if = "ServerToolsConfig::is_default")]
    pub tools: ServerToolsConfig,
}

impl ServerConfig {
    /// Returns the configured listen port or [`crate::DEFAULT_SERVER_PORT`] (`8080`) when unset.
    #[must_use]
    pub const fn effective_port(&self) -> u16 {
        match self.port {
            Some(port) => port,
            None => crate::DEFAULT_SERVER_PORT,
        }
    }

    /// Returns `true` if `api_key` or `api_key_ref` is explicitly configured in `[server]`.
    #[must_use]
    pub fn has_explicit_primary_api_key_configured(&self) -> bool {
        self.api_key
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || self.api_key_ref.is_some()
    }

    /// Resolves the primary `api_key` from `api_key`, `api_key_ref`, or `FLM_API_KEY` in `.env` / `agent.local.toml`.
    ///
    /// When `api_key` (`env:VAR`) or `api_key_ref` is explicitly configured and fails to resolve,
    /// returns `None` directly rather than falling through to ambient `FLM_API_KEY`.
    #[must_use]
    pub fn resolve_primary_api_key(&self) -> Option<String> {
        if let Some(raw) = self
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(env_var) = raw.strip_prefix("env:") {
                return crate::secrets::resolve_secret_from_env_or_local_files(env_var.trim());
            }
            return Some(raw.to_owned());
        }
        if let Some(secret_ref) = &self.api_key_ref {
            return match secret_ref.resolve() {
                Ok(Some(val)) if !val.trim().is_empty() => Some(val),
                Ok(_) => None,
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to resolve server.api_key_ref");
                    None
                }
            };
        }
        crate::secrets::resolve_secret_from_env_or_local_files("FLM_API_KEY")
    }

    /// Validates `[server]` and all `[[server.tokens]]` entries.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any rate limit, token cap, or per-token quota entry is invalid.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.rate_limit_rpm == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: "server.rate_limit_rpm".to_owned(),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        if self.rate_limit_burst == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: "server.rate_limit_burst".to_owned(),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        if self.default_max_tokens == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: "server.default_max_tokens".to_owned(),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        if self.max_tokens_cap == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: "server.max_tokens_cap".to_owned(),
                value: "0".to_owned(),
                expected: "positive integer >= 1".to_owned(),
            });
        }
        for token in &self.tokens {
            token.validate()?;
        }
        self.tools.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::FlmConfig;

    #[test]
    fn test_parse_server_tokens_and_quotas_from_toml() {
        let toml_str = r#"
[server]
host = "127.0.0.1"
port = 8080
require_auth = true
rate_limit_rpm = 120
rate_limit_burst = 20
default_max_tokens = 2048
max_tokens_cap = 8192

[[server.tokens]]
name = "claude-code"
token = "flm_sk_claude_secret_123"
rpm = 60
tpm = 100000
daily_token_budget = 500000
total_token_budget = 2000000
max_tokens_per_request = 4096
max_concurrent_requests = 2
allowed_models = ["edge0-8b"]
allow_mcp = true

[[server.tokens]]
name = "guest-agent"
token = "flm_sk_guest_456"
rpm = 10
total_token_budget = 50000
allow_mcp = false
"#;
        let cfg = FlmConfig::from_toml(toml_str).expect("parse FlmConfig with [[server.tokens]]");
        assert_eq!(cfg.server.host.as_deref(), Some("127.0.0.1"));
        assert_eq!(cfg.server.port, Some(8080));
        assert_eq!(cfg.server.require_auth, Some(true));
        assert_eq!(cfg.server.tokens.len(), 2);

        let t0 = &cfg.server.tokens[0];
        assert_eq!(t0.name, "claude-code");
        assert_eq!(
            t0.resolve_secret().as_deref(),
            Some("flm_sk_claude_secret_123")
        );
        assert_eq!(t0.rpm, Some(60));
        assert_eq!(t0.tpm, Some(100_000));
        assert_eq!(t0.daily_token_budget, Some(500_000));
        assert_eq!(t0.total_token_budget, Some(2_000_000));
        assert_eq!(t0.max_tokens_per_request, Some(4096));
        assert_eq!(t0.max_concurrent_requests, Some(2));
        assert_eq!(t0.allowed_models, vec!["edge0-8b".to_owned()]);
        assert!(t0.allow_mcp);

        let t1 = &cfg.server.tokens[1];
        assert_eq!(t1.name, "guest-agent");
        assert_eq!(t1.total_token_budget, Some(50_000));
        assert!(!t1.allow_mcp);
    }

    #[test]
    fn test_explicit_api_key_ref_fails_closed() {
        let toml_str = r#"
[server]
host = "127.0.0.1"
port = 8080
require_auth = true
api_key_ref = "env:FLM_DEFINITELY_UNSET_SECRET_KEY_999999"
"#;
        let cfg = FlmConfig::from_toml(toml_str).expect("parse FlmConfig with api_key_ref");
        assert!(cfg.server.has_explicit_primary_api_key_configured());
        assert_eq!(cfg.server.resolve_primary_api_key(), None);
    }

    #[test]
    fn test_server_tools_config_toml_validation_escapes_fragments_and_layer_merge() {
        let frag_toml = r#"
[server.tools]
expose_web = true # trailing comment must be stripped
search_endpoint = "https://search.ferrislm.invalid/v1/query?fmt=json#section\u002d1" # comment
"#;
        let parsed_tools =
            crate::ServerToolsConfig::from_toml_str(frag_toml).expect("parse [server.tools]");
        assert!(parsed_tools.expose_web);
        assert_eq!(
            parsed_tools.search_endpoint.as_deref(),
            Some("https://search.ferrislm.invalid/v1/query?fmt=json#section-1")
        );

        let full_cfg = FlmConfig::from_toml(frag_toml).expect("parse FlmConfig [server.tools]");
        assert_eq!(full_cfg.server.tools, parsed_tools);

        // Reject legacy synonym `[serve.tools]`, unknown fields, bad types, and disallowed schemes.
        assert!(
            crate::ServerToolsConfig::from_toml_str("[serve.tools]\nexpose_web = true\n").is_err()
        );
        assert!(FlmConfig::from_toml("[serve.tools]\nexpose_web = true\n").is_err());
        assert!(
            crate::ServerToolsConfig::from_toml_str(
                "[server.tools]\nexpose_web = true\nextra_key = 1\n"
            )
            .is_err()
        );
        assert!(
            crate::ServerToolsConfig::from_toml_str("[server.tools]\nexpose_web = \"yes\"\n")
                .is_err()
        );
        for invalid_url in [
            "",
            "   ",
            "ftp://test.invalid/resource",
            "file://localhost/fixture",
            "https://user:pass@search.ferrislm.invalid/q",
            "https://search.ferrislm.invalid:0/q",
            "https:///missing-host",
            "https://bad\\host/q",
        ] {
            let doc = format!(
                "[server.tools]\nexpose_web = true\nsearch_endpoint = {}\n",
                toml::Value::String(invalid_url.to_owned())
            );
            assert!(
                FlmConfig::from_toml(&doc).is_err(),
                "expected invalid search_endpoint '{invalid_url}' to fail validation"
            );
        }

        // Layer merge preserves search_endpoint when a higher-precedence layer toggles expose_web.
        let mem_store = std::sync::Arc::new(crate::MemoryConfigStore::new());
        mem_store
            .insert(
                crate::ConfigLayer::System,
                "[server.tools]\nexpose_web = true\nsearch_endpoint = \"http://127.0.0.1:8888/search#frag\"\n",
            )
            .expect("insert system layer");
        mem_store
            .insert(
                crate::ConfigLayer::User,
                "[server.tools]\nexpose_web = false\n",
            )
            .expect("insert user layer");
        let resolved = crate::ConfigLoader::with_store(mem_store)
            .with_env_prefix(None)
            .load()
            .expect("resolve layers");
        assert!(!resolved.config.server.tools.expose_web);
        assert_eq!(
            resolved.config.server.tools.search_endpoint.as_deref(),
            Some("http://127.0.0.1:8888/search#frag")
        );
    }
}

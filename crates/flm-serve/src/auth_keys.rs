//! Strongly-typed multi-user named authentication keys and constant-time key ring verification.
//!
//! Shared across [`crate::Server`], [`crate::client::RemoteBackend`], CLI (`flm serve`),
//! and embedded mobile/desktop application servers (`flm-ffi`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::ConfigError;

fn encode_hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from_digit(u32::from(b >> 4), 16).unwrap_or('0'));
        out.push(char::from_digit(u32::from(b & 0x0f), 16).unwrap_or('0'));
    }
    out
}

/// Prefix for secret API keys issued to clients.
/// Prefix applied to generated secret API tokens.
pub const API_KEY_SECRET_PREFIX: &str = "flm_sk_";
/// Prefix for non-secret SHA-256 key fingerprints used in logs and rate-limit buckets.
pub const API_KEY_FINGERPRINT_PREFIX: &str = "flm_fp_";
/// Default name assigned to an unnamed legacy single API key.
pub const DEFAULT_KEY_NAME: &str = "default";
/// Client name assigned to local Unix Domain Socket peer connections authenticated via OS `0600` permissions.
pub const UNIX_SOCKET_PEER_NAME: &str = "unix-local-user";
/// Fingerprint tag for local Unix Domain Socket peer connections.
pub const UNIX_SOCKET_PEER_FINGERPRINT: &str = "flm_fp_unix_peer";

const fn default_true() -> bool {
    true
}

/// Per-token rate limit, token budget, and scope policy attached to a [`NamedApiKey`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenQuotaPolicy {
    /// Requests Per Minute (`RPM`) cap for this token.
    #[serde(default)]
    pub rpm: Option<u32>,
    /// Tokens Per Minute (`TPM`) cap (`prompt_tokens + completion_tokens` over rolling 60s).
    #[serde(default)]
    pub tpm: Option<u64>,
    /// Rolling 24-hour token budget (`prompt_tokens + completion_tokens`).
    #[serde(default)]
    pub daily_token_budget: Option<u64>,
    /// Cumulative lifetime token budget (`prompt_tokens + completion_tokens`).
    #[serde(default)]
    pub total_token_budget: Option<u64>,
    /// Per-request `max_tokens` clamp for this token.
    #[serde(default)]
    pub max_tokens_per_request: Option<usize>,
    /// Maximum concurrent in-flight requests allowed for this token.
    #[serde(default)]
    pub max_concurrent_requests: Option<usize>,
    /// Optional allowlist of models permitted for this token (empty = all models permitted).
    #[serde(default)]
    pub allowed_models: Vec<String>,
    /// Whether this token may invoke `/mcp` JSON-RPC 2.0 endpoints (`default: true`).
    #[serde(default = "default_true")]
    pub allow_mcp: bool,
}

impl Default for TokenQuotaPolicy {
    fn default() -> Self {
        Self {
            rpm: None,
            tpm: None,
            daily_token_budget: None,
            total_token_budget: None,
            max_tokens_per_request: None,
            max_concurrent_requests: None,
            allowed_models: Vec::new(),
            allow_mcp: true,
        }
    }
}

impl TokenQuotaPolicy {
    /// Parse comma- or semicolon-delimited quota attributes (`rpm=60;tpm=100000;daily=500000;budget=1000000;max_tokens=2048;concurrency=2;mcp=false`).
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if an attribute key or value is malformed.
    pub fn parse_attrs(attrs: &str) -> Result<Self, ConfigError> {
        let mut policy = Self::default();
        for item in attrs.split([';', ',']) {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                return Err(ConfigError::Invalid(format!(
                    "Invalid quota attribute '{trimmed}'; expected key=value"
                )));
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "rpm" => {
                    let parsed: u32 = val.parse().map_err(|_unused| {
                        ConfigError::Invalid(format!("Invalid rpm value '{val}'"))
                    })?;
                    if parsed == 0 {
                        return Err(ConfigError::Invalid("rpm must be >= 1".to_owned()));
                    }
                    policy.rpm = Some(parsed);
                }
                "tpm" => {
                    let parsed: u64 = val.parse().map_err(|_unused| {
                        ConfigError::Invalid(format!("Invalid tpm value '{val}'"))
                    })?;
                    if parsed == 0 {
                        return Err(ConfigError::Invalid("tpm must be >= 1".to_owned()));
                    }
                    policy.tpm = Some(parsed);
                }
                "daily" | "daily_token_budget" | "daily_tokens" => {
                    let parsed: u64 = val.parse().map_err(|_unused| {
                        ConfigError::Invalid(format!("Invalid daily_token_budget value '{val}'"))
                    })?;
                    if parsed == 0 {
                        return Err(ConfigError::Invalid(
                            "daily_token_budget must be >= 1".to_owned(),
                        ));
                    }
                    policy.daily_token_budget = Some(parsed);
                }
                "budget" | "total" | "total_token_budget" | "total_tokens" => {
                    let parsed: u64 = val.parse().map_err(|_unused| {
                        ConfigError::Invalid(format!("Invalid total_token_budget value '{val}'"))
                    })?;
                    if parsed == 0 {
                        return Err(ConfigError::Invalid(
                            "total_token_budget must be >= 1".to_owned(),
                        ));
                    }
                    policy.total_token_budget = Some(parsed);
                }
                "max_tokens" | "max_tokens_per_request" => {
                    let parsed: usize = val.parse().map_err(|_unused| {
                        ConfigError::Invalid(format!(
                            "Invalid max_tokens_per_request value '{val}'"
                        ))
                    })?;
                    if parsed == 0 {
                        return Err(ConfigError::Invalid(
                            "max_tokens_per_request must be >= 1".to_owned(),
                        ));
                    }
                    policy.max_tokens_per_request = Some(parsed);
                }
                "concurrency" | "max_concurrent_requests" => {
                    let parsed: usize = val.parse().map_err(|_unused| {
                        ConfigError::Invalid(format!(
                            "Invalid max_concurrent_requests value '{val}'"
                        ))
                    })?;
                    if parsed == 0 {
                        return Err(ConfigError::Invalid(
                            "max_concurrent_requests must be >= 1".to_owned(),
                        ));
                    }
                    policy.max_concurrent_requests = Some(parsed);
                }
                "mcp" | "allow_mcp" => {
                    let parsed: bool = val.parse().map_err(|_unused| {
                        ConfigError::Invalid(format!("Invalid allow_mcp boolean '{val}'"))
                    })?;
                    policy.allow_mcp = parsed;
                }
                other => {
                    return Err(ConfigError::Invalid(format!(
                        "Unknown token quota attribute '{other}'"
                    )));
                }
            }
        }
        Ok(policy)
    }
}

/// A named API key granting a specific user or on-device application access to the inference server.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedApiKey {
    /// Human-readable user or application name (e.g., `"alice"`, `"zed"`, `"termux"`, `"shortcuts"`).
    pub name: String,
    /// Secret Bearer token value (`"flm_sk_..."`).
    pub secret: String,
    /// Optional per-token rate limit and token quota policy.
    #[serde(default)]
    pub quota: TokenQuotaPolicy,
}

impl std::fmt::Debug for NamedApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamedApiKey")
            .field("name", &self.name)
            .field("secret", &"[REDACTED]")
            .field("fingerprint", &self.fingerprint())
            .field("quota", &self.quota)
            .finish()
    }
}

impl NamedApiKey {
    /// Create and validate a [`NamedApiKey`].
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if `name` or `secret` is empty, or if `secret` contains whitespace.
    pub fn new(name: impl Into<String>, secret: impl Into<String>) -> Result<Self, ConfigError> {
        let name = name.into().trim().to_owned();
        let secret = secret.into().trim().to_owned();
        if name.is_empty() {
            return Err(ConfigError::Invalid(
                "NamedApiKey name must not be empty".to_owned(),
            ));
        }
        if name.chars().any(|c| c.is_control() || c == ':' || c == ',') {
            return Err(ConfigError::Invalid(format!(
                "NamedApiKey name '{name}' must not contain ':', ',', or control characters"
            )));
        }
        if secret.is_empty() {
            return Err(ConfigError::Invalid(format!(
                "NamedApiKey secret for '{name}' must not be empty"
            )));
        }
        if secret.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(ConfigError::Invalid(format!(
                "NamedApiKey secret for '{name}' must not contain whitespace or control characters"
            )));
        }
        Ok(Self {
            name,
            secret,
            quota: TokenQuotaPolicy::default(),
        })
    }

    /// Attach a [`TokenQuotaPolicy`] to this [`NamedApiKey`].
    #[must_use]
    pub fn with_quota(mut self, quota: TokenQuotaPolicy) -> Self {
        self.quota = quota;
        self
    }

    /// Construct a [`NamedApiKey`] from a [`flm_config::ServerTokenConfig`] entry in `agent.toml` / `agent.local.toml`.
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if the token secret cannot be resolved or if the name/secret is invalid.
    pub fn from_token_config(cfg: &flm_config::ServerTokenConfig) -> Result<Self, ConfigError> {
        let secret = cfg.resolve_secret().ok_or_else(|| {
            ConfigError::Invalid(format!(
                "Server token '{}' in [[server.tokens]] has no resolvable secret (`token`, `token_ref`, or `FLM_TOKEN_*`)",
                cfg.name
            ))
        })?;
        let key = Self::new(&cfg.name, secret)?;
        Ok(key.with_quota(TokenQuotaPolicy {
            rpm: cfg.rpm,
            tpm: cfg.tpm,
            daily_token_budget: cfg.daily_token_budget,
            total_token_budget: cfg.total_token_budget,
            max_tokens_per_request: cfg.max_tokens_per_request,
            max_concurrent_requests: cfg.max_concurrent_requests,
            allowed_models: cfg.allowed_models.clone(),
            allow_mcp: cfg.allow_mcp,
        }))
    }

    /// Generate a cryptographically random 256-bit [`NamedApiKey`] (`flm_sk_<64-hex>`) from OS CSPRNG (`SEC-02`).
    ///
    /// Portable across all platforms (`linux`, `macos`, `windows`, `android`, `ios`, `wasm32`).
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if `name` is empty, invalid, or OS CSPRNG fails.
    pub fn generate_random(name: impl Into<String>) -> Result<Self, ConfigError> {
        let name_str = name.into();
        let mut random_bytes = [0_u8; 32];
        #[cfg(not(target_arch = "wasm32"))]
        {
            use ring::rand::{SecureRandom as _, SystemRandom};
            SystemRandom::new()
                .fill(&mut random_bytes)
                .map_err(|_err| {
                    ConfigError::Invalid("OS CSPRNG failed while minting NamedApiKey".to_owned())
                })?;
        }
        #[cfg(target_arch = "wasm32")]
        {
            let u1 = uuid::Uuid::new_v4();
            let u2 = uuid::Uuid::new_v4();
            random_bytes[..16].copy_from_slice(u1.as_bytes());
            random_bytes[16..].copy_from_slice(u2.as_bytes());
        }
        let mut hex_secret = String::with_capacity(API_KEY_SECRET_PREFIX.len() + 64);
        hex_secret.push_str(API_KEY_SECRET_PREFIX);
        hex_secret.push_str(&encode_hex_lower(&random_bytes));
        Self::new(name_str, hex_secret)
    }

    /// Generate a cryptographically random 256-bit [`NamedApiKey`] (`flm_sk_<64-hex>`) from OS CSPRNG (`SEC-02`).
    ///
    /// The legacy `_entropy_hint` argument is intentionally ignored so caller-supplied clock values
    /// can never weaken key entropy.
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if `name` is empty, invalid, or OS CSPRNG fails.
    pub fn generate(name: impl Into<String>, _entropy_hint: u64) -> Result<Self, ConfigError> {
        Self::generate_random(name)
    }

    /// Parse a single key specification with default fallback index 0 (`"name:secret"`, `"name:secret:rpm=60;budget=100000"`, `"name=secret"`, or legacy `"secret"`).
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if the specification is malformed.
    pub fn parse(spec: &str) -> Result<Self, ConfigError> {
        Self::parse_spec(spec, 0)
    }

    /// Parse a single key specification (`"name:secret"`, `"name:secret:rpm=60;budget=100000"`, `"name=secret"`, or legacy `"secret"`).
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if the specification is malformed.
    pub fn parse_spec(spec: &str, fallback_index: usize) -> Result<Self, ConfigError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(ConfigError::Invalid(
                "Empty API key specification".to_owned(),
            ));
        }
        if let Some((raw_name, rest)) = trimmed.split_once(':') {
            if let Some((raw_secret, raw_attrs)) = rest.split_once(':') {
                let quota = TokenQuotaPolicy::parse_attrs(raw_attrs)?;
                return Ok(Self::new(raw_name, raw_secret)?.with_quota(quota));
            }
            return Self::new(raw_name, rest);
        }
        if let Some((raw_name, raw_secret)) = trimmed.split_once('=') {
            return Self::new(raw_name, raw_secret);
        }
        let default_name = if fallback_index == 0 {
            DEFAULT_KEY_NAME.to_owned()
        } else {
            format!("key-{}", fallback_index.saturating_add(1))
        };
        Self::new(default_name, trimmed)
    }

    /// Compute a non-secret 12-hex-character SHA-256 fingerprint (`flm_fp_<12-hex>`) for logs and rate-limiting.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        let digest = Sha256::digest(self.secret.as_bytes());
        let mut out = String::with_capacity(API_KEY_FINGERPRINT_PREFIX.len() + 12);
        out.push_str(API_KEY_FINGERPRINT_PREFIX);
        out.push_str(&encode_hex_lower(
            digest.get(..6).unwrap_or(digest.as_slice()),
        ));
        out
    }

    /// Format this key as `"name:secret"`.
    #[must_use]
    pub fn to_spec_string(&self) -> String {
        format!("{}:{}", self.name, self.secret)
    }
}

/// Authenticated client identity inserted into request extensions after validating against the configured API key ring or local socket peer credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedClient(pub String);

impl AuthenticatedClient {
    /// Construct an [`AuthenticatedClient`] from a verified [`NamedApiKey`].
    ///
    /// Encodes `"user:<name>:<fingerprint>"` so downstream rate limiting and logging isolate per-user
    /// buckets without holding the raw secret token in memory extensions.
    #[must_use]
    pub fn from_named_key(key: &NamedApiKey) -> Self {
        Self(format!("user:{}:{}", key.name, key.fingerprint()))
    }

    /// Construct an [`AuthenticatedClient`] for a local `0600` Unix Domain Socket peer connection.
    #[must_use]
    pub fn unix_peer() -> Self {
        Self(format!(
            "user:{UNIX_SOCKET_PEER_NAME}:{UNIX_SOCKET_PEER_FINGERPRINT}"
        ))
    }

    /// Return the logical user or application name of this authenticated client.
    #[must_use]
    pub fn name(&self) -> &str {
        if let Some(rest) = self.0.strip_prefix("user:")
            && let Some((name, _fp)) = rest.split_once(':')
        {
            return name;
        }
        &self.0
    }

    /// Return the non-secret fingerprint of the key that authenticated this client, if available.
    #[must_use]
    pub fn fingerprint(&self) -> Option<&str> {
        if let Some(rest) = self.0.strip_prefix("user:")
            && let Some((_name, fp)) = rest.split_once(':')
        {
            return Some(fp);
        }
        None
    }
}

/// Compare two 32-byte SHA-256 digests in constant time without short-circuiting.
#[inline]
#[must_use]
fn constant_time_eq_digest(hash_a: &[u8], hash_b: &[u8]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in hash_a.iter().zip(hash_b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Verify equality of two byte slices in constant time by comparing their SHA-256 digests.
///
/// Hashes both inputs to fixed 32-byte digests and compares them across all 32 bytes
/// without short-circuiting, preventing secret length and prefix timing leaks.
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let hash_a = Sha256::digest(a);
    let hash_b = Sha256::digest(b);
    constant_time_eq_digest(&hash_a, &hash_b)
}

/// Multi-user constant-time authentication key ring.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiKeyRing {
    keys: Vec<NamedApiKey>,
}

impl ApiKeyRing {
    /// Construct a new [`ApiKeyRing`] from validated [`NamedApiKey`] entries.
    #[must_use]
    pub const fn new(keys: Vec<NamedApiKey>) -> Self {
        Self { keys }
    }

    /// Parse a multi-key specification string (comma- or newline-separated, supporting `#` comments).
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if any non-empty, non-comment entry is malformed.
    pub fn from_specs(raw: &str) -> Result<Self, ConfigError> {
        let mut keys = Vec::new();
        for line in raw.lines() {
            let trimmed_line = line.trim();
            if trimmed_line.is_empty() || trimmed_line.starts_with('#') {
                continue;
            }
            for segment in trimmed_line.split(',') {
                let seg = segment.trim();
                if seg.is_empty() {
                    continue;
                }
                let parsed = NamedApiKey::parse_spec(seg, keys.len())?;
                keys.push(parsed);
            }
        }
        Ok(Self { keys })
    }

    /// Merge explicit [`NamedApiKey`] entries with an optional legacy `api_key` string (`FLM_API_KEY` or `--api-key-file`).
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if the legacy `api_key` string contains malformed entries.
    pub fn from_config_sources(
        explicit_keys: &[NamedApiKey],
        legacy_api_key: Option<&str>,
    ) -> Result<Self, ConfigError> {
        let mut keys = explicit_keys.to_vec();
        if let Some(raw_legacy) = legacy_api_key {
            let parsed_ring = Self::from_specs(raw_legacy)?;
            for k in parsed_ring.keys {
                if !keys
                    .iter()
                    .any(|existing| existing.name == k.name && existing.secret == k.secret)
                {
                    keys.push(k);
                }
            }
        }
        Ok(Self { keys })
    }

    /// Return whether no keys are configured in the ring.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Return the number of keys in the ring.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.keys.len()
    }

    /// Return a slice of all configured [`NamedApiKey`]s.
    #[must_use]
    pub fn keys(&self) -> &[NamedApiKey] {
        &self.keys
    }

    /// Authenticate a candidate Bearer token in constant time across all configured keys.
    ///
    /// Hashes `candidate_token` once and evaluates every key in the ring without early exit so
    /// timing cannot leak which key index matched or how many keys are registered.
    #[must_use]
    pub fn authenticate(&self, candidate_token: &str) -> Option<AuthenticatedClient> {
        let candidate_hash = Sha256::digest(candidate_token.as_bytes());
        let mut matched_index: Option<usize> = None;
        for (idx, entry) in self.keys.iter().enumerate() {
            let entry_hash = Sha256::digest(entry.secret.as_bytes());
            if constant_time_eq_digest(&candidate_hash, &entry_hash) && matched_index.is_none() {
                matched_index = Some(idx);
            }
        }
        matched_index
            .and_then(|idx| self.keys.get(idx))
            .map(AuthenticatedClient::from_named_key)
    }

    /// Look up the [`NamedApiKey`] that authenticated `client`, matching by fingerprint or name.
    #[must_use]
    pub fn find_by_client(&self, client: &AuthenticatedClient) -> Option<&NamedApiKey> {
        if let Some(fp) = client.fingerprint()
            && let Some(found) = self.keys.iter().find(|k| k.fingerprint() == fp)
        {
            return Some(found);
        }
        let name = client.name();
        self.keys.iter().find(|k| k.name == name)
    }
}

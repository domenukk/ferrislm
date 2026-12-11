//! Configuration options and environment loader for `flm-get` client.
//!
//! Precedence of the effective client settings (`L84.D.2`): explicit builder calls / CLI flags
//! win over the `[hub]` section of `agent.toml` ([`HubClientConfig::from_flm_config`]), which
//! wins over the `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HF_ENDPOINT` process environment
//! ([`HubClientConfig::default`]).

use flm_config::{FlmConfig, hub::HubConfig};

use crate::{
    constants::{
        DEFAULT_CHUNK_SIZE_BYTES, DEFAULT_CONNECT_TIMEOUT_SECS, DEFAULT_HF_BASE_URL,
        DEFAULT_MAX_RETRIES, DEFAULT_RETRY_BACKOFF_MS, ENV_FLM_OFFLINE, ENV_HF_ENDPOINT,
        ENV_HF_HUB_OFFLINE, ENV_HF_TOKEN, ENV_HUGGING_FACE_HUB_TOKEN, MAX_MULTIPART_PARTS,
        MAX_PARALLEL_FILE_DOWNLOADS, MIN_MULTIPART_PART_BYTES, MULTIPART_THRESHOLD_BYTES,
        OFFICIAL_HF_WWW_BASE_URL,
    },
    error::{HubError, Result},
    types::HubToken,
};

const SCHEME_HTTPS: &str = "https";

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim_matches(['[', ']']);
    trimmed == "127.0.0.1" || trimmed == "::1" || trimmed.eq_ignore_ascii_case("localhost")
}

fn read_nonempty_env(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(val) => {
            if val.trim().is_empty() {
                None
            } else {
                Some(val)
            }
        }
        Err(err) => {
            tracing::debug!(env = name, error = %err, "Environment variable not set");
            None
        }
    }
}

fn read_bool_env(name: &str) -> bool {
    match std::env::var(name) {
        Ok(val) => {
            let trimmed = val.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        }
        Err(err) => {
            tracing::debug!(env = name, error = %err, "Boolean environment variable not set");
            false
        }
    }
}

/// Default per-chunk sliding-window idle timeout in milliseconds (`10s`, `L104.E.1`).
pub const DEFAULT_CHUNK_IDLE_TIMEOUT_MS: u64 = 10_000;

/// Default cap on `Retry-After` delay honoured for `HTTP 429` / `503` responses (`60s`, `L104.E.1`).
pub const DEFAULT_MAX_RETRY_DURATION_MS: u64 = 60_000;

/// Default minimum transfer speed floor in bytes per second (`16 KiB/s`, `L104.E.1`).
pub const DEFAULT_LOW_SPEED_LIMIT_BYTES_PER_SEC: u64 = 16 * 1024;

/// Default sliding window duration for the low-speed floor (`15s`, `L104.E.1`).
pub const DEFAULT_LOW_SPEED_TIME_MS: u64 = 15_000;

/// Stream-transpose policy for `.safetensors` checkpoints (`L103.A.1`, `L180.F`).
///
/// Controls whether `SEPARATE` MoE checkpoints are transposed into 16 KiB-aligned
/// `EXPERT_BUNDLE_PACKED` layout during download via [`crate::StreamingBundleIngestor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamTransposePolicy {
    /// Preserve upstream `.safetensors` tensor ordering (with standard 4 KiB header alignment).
    #[default]
    PreserveSourceLayout,
    /// Stream-transpose MoE `SEPARATE` `.safetensors` files directly into `EXPERT_BUNDLE_PACKED` layout (`1.00x` disk).
    ExpertBundlePacked,
}

impl StreamTransposePolicy {
    /// Returns `true` when [`Self::ExpertBundlePacked`] stream transposition is active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::ExpertBundlePacked)
    }
}

/// Configuration options for `HubClient`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubClientConfig {
    /// Optional Bearer authentication token (defaults to `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` env var).
    pub auth_token: Option<String>,
    /// Optional endpoint base URL override (defaults to `HF_ENDPOINT` env var if set).
    pub endpoint_override: Option<String>,
    /// Streaming disk write buffer size in bytes.
    pub chunk_size_bytes: usize,
    /// Maximum retry attempts per file on transient network or stream interruption.
    pub max_retries: usize,
    /// HTTP connection timeout in seconds.
    pub connect_timeout_secs: u64,
    /// Whether to verify SHA-256 checksums for Git LFS files.
    pub verify_lfs_sha256: bool,
    /// Whether offline airplane mode is active (blocks all outbound network requests).
    pub offline: bool,
    /// Optional explicit request/header timeout in milliseconds.
    pub request_timeout_ms: Option<u64>,
    /// Per-chunk sliding-window stall watchdog timeout in milliseconds (`L104.E.1`).
    pub chunk_idle_timeout_ms: u64,
    /// Upper bound in milliseconds on `Retry-After` delays (`L104.E.1`).
    pub max_retry_duration_ms: u64,
    /// Minimum transfer rate in bytes/sec before the low-speed watchdog aborts (`L104.E.1`).
    pub low_speed_limit_bytes_per_sec: u64,
    /// Sliding window duration in milliseconds for `low_speed_limit_bytes_per_sec` (`L104.E.1`).
    pub low_speed_time_ms: u64,
    /// Base retry backoff in milliseconds.
    pub retry_backoff_ms: u64,
    /// Upper bound on repository files transferred concurrently; must be at least `1` (`L84.D.1`).
    pub max_parallel_files: usize,
    /// File size threshold in bytes (`>= 200 MiB` default) triggering multi-stream range splitting (`L106.H.1`).
    pub multipart_threshold_bytes: u64,
    /// Minimum part size in bytes (`100 MiB` default) when partitioning a blob into `N` range parts (`L106.H.1`).
    pub min_multipart_part_bytes: u64,
    /// Maximum number of concurrent range parts (`16` default) per large blob (`L106.H.1`).
    pub max_multipart_parts: usize,
    /// Stream-transpose policy for `.safetensors` shards during repository download (`L180.F`).
    pub stream_transpose: StreamTransposePolicy,
    /// Download subset selector for Strata latent-MoE packs (`--mobile` / core text vs full, `L189.A`).
    pub strata_profile: crate::strata_pack::StrataDownloadProfile,
}

impl Default for HubClientConfig {
    fn default() -> Self {
        let auth_token = read_nonempty_env(ENV_HF_TOKEN)
            .or_else(|| read_nonempty_env(ENV_HUGGING_FACE_HUB_TOKEN));

        let endpoint_override = match read_nonempty_env(ENV_HF_ENDPOINT) {
            Some(raw_ep) => match validate_endpoint_url(&raw_ep) {
                Ok(valid_ep) => Some(valid_ep),
                Err(err) => {
                    tracing::warn!(
                        endpoint = %raw_ep,
                        error = %err,
                        "Preserving invalid HF_ENDPOINT in endpoint_override so hub_token_for_url fails closed without leaking HubToken"
                    );
                    Some(raw_ep)
                }
            },
            None => None,
        };
        let offline = read_bool_env(ENV_FLM_OFFLINE) || read_bool_env(ENV_HF_HUB_OFFLINE);

        Self {
            auth_token,
            endpoint_override,
            chunk_size_bytes: DEFAULT_CHUNK_SIZE_BYTES,
            max_retries: DEFAULT_MAX_RETRIES,
            connect_timeout_secs: DEFAULT_CONNECT_TIMEOUT_SECS,
            verify_lfs_sha256: true,
            offline,
            request_timeout_ms: None,
            chunk_idle_timeout_ms: DEFAULT_CHUNK_IDLE_TIMEOUT_MS,
            max_retry_duration_ms: DEFAULT_MAX_RETRY_DURATION_MS,
            low_speed_limit_bytes_per_sec: DEFAULT_LOW_SPEED_LIMIT_BYTES_PER_SEC,
            low_speed_time_ms: DEFAULT_LOW_SPEED_TIME_MS,
            retry_backoff_ms: DEFAULT_RETRY_BACKOFF_MS,
            max_parallel_files: MAX_PARALLEL_FILE_DOWNLOADS,
            multipart_threshold_bytes: MULTIPART_THRESHOLD_BYTES,
            min_multipart_part_bytes: MIN_MULTIPART_PART_BYTES,
            max_multipart_parts: MAX_MULTIPART_PARTS,
            stream_transpose: StreamTransposePolicy::PreserveSourceLayout,
            strata_profile: crate::strata_pack::StrataDownloadProfile::Auto,
        }
    }
}

impl HubClientConfig {
    /// Override the [`crate::strata_pack::StrataDownloadProfile`] (e.g. `MobileLowRam` for `--mobile`, `L189.A`).
    #[must_use]
    pub const fn with_strata_profile(
        mut self,
        profile: crate::strata_pack::StrataDownloadProfile,
    ) -> Self {
        self.strata_profile = profile;
        self
    }

    /// Return a redacted [`HubToken`] if `auth_token` is configured (`L67.4.4`).
    #[must_use]
    pub fn hub_token(&self) -> Option<HubToken> {
        self.auth_token
            .as_deref()
            .filter(|t| !t.trim().is_empty())
            .map(HubToken::new)
    }

    /// Return [`HubToken`] only when `url` is authorized to receive Hugging Face credentials:
    /// either official HTTPS Hugging Face hosts (`huggingface.co`, `www.huggingface.co`, `hf.co`)
    /// or the exact scheme + authority of an explicitly configured [`Self::endpoint_override`].
    #[must_use]
    pub fn hub_token_for_url(&self, url: &str) -> Option<HubToken> {
        let token = self.hub_token()?;
        if url.chars().any(char::is_control) {
            return None;
        }
        let Ok(target_uri) = url.parse::<http::Uri>() else {
            return None;
        };
        let target_scheme = target_uri.scheme_str()?;
        let target_auth = target_uri.authority()?;
        if target_auth.as_str().contains('@') {
            return None;
        }
        let target_host = target_auth.host().trim_matches(['[', ']']);

        if let Some(ov_raw) = self.endpoint_override.as_deref().map(str::trim)
            && !ov_raw.is_empty()
        {
            let Ok(validated_ov) = validate_endpoint_url(ov_raw) else {
                return None;
            };
            let is_official_hf_override = validated_ov.eq_ignore_ascii_case(DEFAULT_HF_BASE_URL)
                || validated_ov.eq_ignore_ascii_case(OFFICIAL_HF_WWW_BASE_URL);
            if !is_official_hf_override {
                let Ok(ov_uri) = validated_ov.parse::<http::Uri>() else {
                    return None;
                };
                let (Some(ov_scheme), Some(ov_auth)) = (ov_uri.scheme_str(), ov_uri.authority())
                else {
                    return None;
                };
                if target_scheme.eq_ignore_ascii_case(ov_scheme)
                    && target_auth.as_str().eq_ignore_ascii_case(ov_auth.as_str())
                    && (target_scheme.eq_ignore_ascii_case(SCHEME_HTTPS)
                        || is_loopback_host(target_host))
                {
                    return Some(token);
                }
                return None;
            }
        }

        if target_scheme.eq_ignore_ascii_case("https")
            && target_auth.port_u16().is_none_or(|p| p == 443)
            && (target_host.eq_ignore_ascii_case("huggingface.co")
                || target_host.eq_ignore_ascii_case("www.huggingface.co")
                || target_host.eq_ignore_ascii_case("hf.co"))
        {
            return Some(token);
        }
        None
    }

    /// Set a [`HubToken`] for authentication (`L67.4.4`).
    #[must_use]
    pub fn with_hub_token(mut self, token: Option<HubToken>) -> Self {
        self.auth_token = token.map(|t| t.as_str().to_owned());
        self
    }

    /// Enables or disables offline airplane mode.
    #[must_use]
    pub const fn with_offline(mut self, offline: bool) -> Self {
        self.offline = offline;
        self
    }

    /// Sets an explicit request and per-chunk idle timeout in milliseconds.
    #[must_use]
    pub const fn with_request_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.request_timeout_ms = Some(timeout_ms);
        self.chunk_idle_timeout_ms = timeout_ms;
        self
    }

    /// Sets the per-chunk sliding-window stall timeout in milliseconds (`L104.E.1`).
    #[must_use]
    pub const fn with_chunk_idle_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.chunk_idle_timeout_ms = timeout_ms;
        self.request_timeout_ms = Some(timeout_ms);
        self
    }

    /// Sets the maximum `Retry-After` duration honoured on `HTTP 429` / `503` (`L104.E.1`).
    #[must_use]
    pub const fn with_max_retry_duration_ms(mut self, max_retry_duration_ms: u64) -> Self {
        self.max_retry_duration_ms = max_retry_duration_ms;
        self
    }

    /// Sets the low-speed floor (`limit_bytes_per_sec` over `window_ms`, `L104.E.1`).
    #[must_use]
    pub const fn with_low_speed_floor(mut self, limit_bytes_per_sec: u64, window_ms: u64) -> Self {
        self.low_speed_limit_bytes_per_sec = limit_bytes_per_sec;
        self.low_speed_time_ms = window_ms;
        self
    }

    /// Sets the base retry backoff in milliseconds.
    #[must_use]
    pub const fn with_retry_backoff_ms(mut self, backoff_ms: u64) -> Self {
        self.retry_backoff_ms = backoff_ms;
        self
    }

    /// Sets the maximum retry attempts per file.
    #[must_use]
    pub const fn with_max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Enables or disables LFS SHA-256 verification.
    #[must_use]
    pub const fn with_verify_lfs_sha256(mut self, verify: bool) -> Self {
        self.verify_lfs_sha256 = verify;
        self
    }

    /// Sets the file size threshold in bytes (`>= 200 MiB` default) triggering multipart range splitting (`L106.H.1`).
    #[must_use]
    pub const fn with_multipart_threshold_bytes(mut self, threshold_bytes: u64) -> Self {
        self.multipart_threshold_bytes = threshold_bytes;
        self
    }

    /// Sets the minimum part size in bytes (`100 MiB` default) for multipart range splitting (`L106.H.1`).
    #[must_use]
    pub const fn with_min_multipart_part_bytes(mut self, min_part_bytes: u64) -> Self {
        self.min_multipart_part_bytes = min_part_bytes;
        self
    }

    /// Sets the maximum number of concurrent range parts (`16` default) per large blob (`L106.H.1`).
    #[must_use]
    pub const fn with_max_multipart_parts(mut self, max_parts: usize) -> Self {
        self.max_multipart_parts = max_parts;
        self
    }

    /// Configures the [`StreamTransposePolicy`] for `.safetensors` files (`L180.F`).
    #[must_use]
    pub const fn with_stream_transpose_policy(mut self, policy: StreamTransposePolicy) -> Self {
        self.stream_transpose = policy;
        self
    }

    /// Enables or disables download-time [`StreamTransposePolicy::ExpertBundlePacked`] transposition (`L180.F`).
    #[must_use]
    pub const fn with_stream_transpose(mut self, enabled: bool) -> Self {
        self.stream_transpose = if enabled {
            StreamTransposePolicy::ExpertBundlePacked
        } else {
            StreamTransposePolicy::PreserveSourceLayout
        };
        self
    }

    /// Returns `true` when download-time `EXPERT_BUNDLE_PACKED` stream transposition is enabled (`L180.F`).
    #[must_use]
    pub const fn stream_transpose_enabled(&self) -> bool {
        self.stream_transpose.is_enabled()
    }

    /// Sets the upper bound on concurrently transferred files (`L84.D.1`).
    ///
    /// # Errors
    /// Returns [`HubError::InvalidParallelism`] if `max_parallel_files` is `0`.
    pub fn with_max_parallel_files(mut self, max_parallel_files: usize) -> Result<Self> {
        if max_parallel_files == 0 {
            return Err(HubError::InvalidParallelism {
                requested: max_parallel_files,
            });
        }
        self.max_parallel_files = max_parallel_files;
        Ok(self)
    }

    /// Sets the hub endpoint (mirror) base URL after validating it as an absolute `http(s)` URL (`L84.D.2`).
    ///
    /// # Errors
    /// Returns [`HubError::InvalidUrl`] if `endpoint` is not an absolute `http://` or `https://` URL.
    pub fn with_endpoint(mut self, endpoint: &str) -> Result<Self> {
        self.endpoint_override = Some(validate_endpoint_url(endpoint)?);
        Ok(self)
    }

    /// Reads the authentication token from the environment variable `var_name` (`L84.D.2`).
    ///
    /// Preferred over passing the token itself on a command line, where it would be visible in
    /// process listings and shell history.
    ///
    /// # Errors
    /// Returns [`HubError::UnresolvedTokenRef`] if the variable is unset or blank.
    pub fn with_token_from_env(mut self, var_name: &str) -> Result<Self> {
        let token = read_nonempty_env(var_name).ok_or_else(|| HubError::UnresolvedTokenRef {
            reference: flm_config::SecretRef::env(var_name).to_string(),
        })?;
        self.auth_token = Some(token);
        Ok(self)
    }

    /// Builds the client configuration from the `[hub]` section of a loaded [`FlmConfig`],
    /// layered over the process environment (`L84.D.2`).
    ///
    /// `[hub].token_ref`, `[hub].endpoint` and `[hub].max_parallel_files` override the
    /// `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HF_ENDPOINT` defaults when they are set.
    ///
    /// # Errors
    /// Returns [`HubError::HubConfig`] if the section fails [`HubConfig::validate`] or the secret
    /// reference cannot be read, [`HubError::UnresolvedTokenRef`] if `token_ref` resolves to no
    /// value, and [`HubError::InvalidUrl`] if `endpoint` is not an absolute `http(s)` URL.
    pub fn from_flm_config(config: &FlmConfig) -> Result<Self> {
        let hub: &HubConfig = &config.hub;
        hub.validate().map_err(|source| HubError::HubConfig {
            source: Box::new(source),
        })?;
        let mut resolved = Self::default();
        if let Some(token_ref) = &hub.token_ref {
            let token = token_ref
                .resolve()
                .map_err(|source| HubError::HubConfig {
                    source: Box::new(source),
                })?
                .ok_or_else(|| HubError::UnresolvedTokenRef {
                    reference: token_ref.to_string(),
                })?;
            resolved.auth_token = Some(token);
        }
        if let Some(endpoint) = &hub.endpoint {
            resolved = resolved.with_endpoint(endpoint)?;
        }
        resolved.with_max_parallel_files(hub.max_parallel_files)
    }
}

/// Validates `endpoint` as an absolute `http(s)` URL and returns it without a trailing slash.
///
/// # Errors
/// Returns [`HubError::InvalidUrl`] if the value is blank, unparsable, uses another scheme or
/// lacks a host.
pub fn validate_endpoint_url(endpoint: &str) -> Result<String> {
    let trimmed = endpoint.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(HubError::InvalidUrl {
            url: endpoint.to_owned(),
            reason: "hub endpoint cannot be empty",
        });
    }
    if trimmed
        .chars()
        .any(|c| matches!(c, '@' | '?' | '#') || c.is_whitespace() || c.is_control())
    {
        return Err(HubError::InvalidUrl {
            url: endpoint.to_owned(),
            reason: "hub endpoint must not contain userinfo ('@'), query ('?'), fragment ('#'), or control characters",
        });
    }
    let uri: http::Uri = match trimmed.parse() {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::debug!(endpoint = %trimmed, error = %err, "Failed parsing hub endpoint");
            return Err(HubError::InvalidUrl {
                url: endpoint.to_owned(),
                reason: "malformed HTTP/HTTPS URI",
            });
        }
    };
    match uri.scheme_str() {
        Some("http" | "https") => {}
        Some(_) | None => {
            return Err(HubError::InvalidUrl {
                url: endpoint.to_owned(),
                reason: "hub endpoint scheme must be http or https",
            });
        }
    }
    let Some(auth) = uri.authority() else {
        return Err(HubError::InvalidUrl {
            url: endpoint.to_owned(),
            reason: "hub endpoint must include a host",
        });
    };
    if auth.host().is_empty() || auth.as_str().contains('@') {
        return Err(HubError::InvalidUrl {
            url: endpoint.to_owned(),
            reason: "hub endpoint authority is invalid",
        });
    }
    Ok(trimmed.to_owned())
}

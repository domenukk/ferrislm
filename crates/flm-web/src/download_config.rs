//! Download configuration and option types for flm-web.

use crate::quota::StorageQuotaManager;

/// Default maximum retry attempts on checksum mismatch or network error.
pub const DEFAULT_MAX_RETRIES: usize = 3;

/// Default chunk buffer size for sequential disk writes (64 KiB).
pub const DEFAULT_CHUNK_SIZE_BYTES: usize = 64 * 1024;

/// Default base URL prefix for the Hugging Face Hub CDN.
pub const DEFAULT_HF_HUB_BASE_URL: &str = "https://huggingface.co";

/// Default per-chunk sliding-window activity/stall timeout in milliseconds (`10s`).
pub const DEFAULT_CHUNK_IDLE_TIMEOUT_MS: u64 = flm_get::DEFAULT_CHUNK_IDLE_TIMEOUT_MS;

/// Default base retry backoff in milliseconds (`1s`).
pub const DEFAULT_RETRY_BACKOFF_MS: u64 = flm_get::constants::DEFAULT_RETRY_BACKOFF_MS;

/// Default maximum `Retry-After` or exponential backoff delay in milliseconds (`60s`).
pub const DEFAULT_MAX_RETRY_DURATION_MS: u64 = flm_get::DEFAULT_MAX_RETRY_DURATION_MS;

/// Configuration options for the download manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadConfig {
    /// Maximum number of retry attempts on checksum mismatch or network error.
    pub max_retries: usize,
    /// Chunk buffer size for sequential disk writes.
    pub chunk_size_bytes: usize,
    /// Optional bearer authentication token for gated or private repositories (`L67.4.4`).
    pub auth_token: Option<flm_get::HubToken>,
    /// Explicit user acknowledgement allowing unpersisted storage when `persist` is refused (`L67.4.7`).
    pub allow_unpersisted: bool,
    /// Optional storage quota manager override for preflight testing.
    pub quota_manager: Option<StorageQuotaManager>,
    /// Per-chunk activity/stall timeout in milliseconds (resets on every received chunk).
    pub chunk_idle_timeout_ms: u64,
    /// Base retry backoff in milliseconds before exponential growth and jitter.
    pub retry_backoff_ms: u64,
    /// Maximum `Retry-After` or exponential backoff wait duration in milliseconds.
    pub max_retry_duration_ms: u64,
    /// Optional bounded HTTP `Range: bytes=<offset>-<end>` slice size per request.
    pub range_slice_bytes: Option<u64>,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            chunk_size_bytes: DEFAULT_CHUNK_SIZE_BYTES,
            auth_token: None,
            allow_unpersisted: false,
            quota_manager: None,
            chunk_idle_timeout_ms: DEFAULT_CHUNK_IDLE_TIMEOUT_MS,
            retry_backoff_ms: DEFAULT_RETRY_BACKOFF_MS,
            max_retry_duration_ms: DEFAULT_MAX_RETRY_DURATION_MS,
            range_slice_bytes: None,
        }
    }
}

impl DownloadConfig {
    /// Configure the per-chunk activity/stall timeout in milliseconds.
    #[must_use]
    pub const fn with_chunk_idle_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.chunk_idle_timeout_ms = timeout_ms;
        self
    }

    /// Configure the base retry backoff in milliseconds.
    #[must_use]
    pub const fn with_retry_backoff_ms(mut self, backoff_ms: u64) -> Self {
        self.retry_backoff_ms = backoff_ms;
        self
    }

    /// Configure the maximum `Retry-After` / backoff duration in milliseconds.
    #[must_use]
    pub const fn with_max_retry_duration_ms(mut self, max_retry_duration_ms: u64) -> Self {
        self.max_retry_duration_ms = max_retry_duration_ms;
        self
    }

    /// Configure bounded HTTP `Range: bytes=<offset>-<end>` slice size in bytes.
    #[must_use]
    pub const fn with_range_slice_bytes(mut self, slice_bytes: u64) -> Self {
        self.range_slice_bytes = if slice_bytes > 0 {
            Some(slice_bytes)
        } else {
            None
        };
        self
    }

    /// Enforces the mobile-safe `8 MiB` (`MAX_STREAM_WINDOW_BYTES`) streaming Range backpressure
    /// window so large shard downloads never spike browser tab memory.
    #[must_use]
    pub const fn with_mobile_stream_window(self) -> Self {
        self.with_range_slice_bytes(crate::memory_budget::MAX_STREAM_WINDOW_BYTES as u64)
    }

    /// Applies the mobile-safe `8 MiB` streaming Range window whenever `policy` is non-desktop
    /// (`IosSafari` or `AndroidBrowser`) and no explicit `range_slice_bytes` override is set.
    #[must_use]
    pub const fn with_browser_policy(
        self,
        policy: crate::memory_budget::BrowserMemoryPolicy,
    ) -> Self {
        if self.range_slice_bytes.is_none()
            && !matches!(policy, crate::memory_budget::BrowserMemoryPolicy::Desktop)
        {
            self.with_mobile_stream_window()
        } else {
            self
        }
    }

    /// Default [`DownloadConfig`] tuned for the active browser runtime (auto-applies the `8 MiB`
    /// mobile streaming Range window on non-desktop browsers).
    #[must_use]
    pub fn for_active_browser_policy() -> Self {
        Self::default().with_browser_policy(crate::memory_budget::active_browser_memory_policy())
    }
}

/// Strongly typed options for configuring a model download session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadOptions {
    /// Base URL prefix for resolving relative artefact paths (e.g. `https://huggingface.co`).
    pub base_url: String,
    /// Maximum number of retry attempts on checksum mismatch or network error.
    pub max_retries: usize,
    /// Chunk buffer size for sequential disk writes (default: 64 KiB).
    pub chunk_size_bytes: usize,
    /// Optional bearer authentication token for gated or private repositories (`L67.4.4`).
    pub auth_token: Option<flm_get::HubToken>,
    /// Explicit user acknowledgement allowing unpersisted storage when `persist` is refused (`L67.4.7`).
    pub allow_unpersisted: bool,
    /// Optional storage quota manager override for preflight testing.
    pub quota_manager: Option<StorageQuotaManager>,
    /// Per-chunk activity/stall timeout in milliseconds.
    pub chunk_idle_timeout_ms: u64,
    /// Base retry backoff in milliseconds.
    pub retry_backoff_ms: u64,
    /// Maximum `Retry-After` / backoff duration in milliseconds.
    pub max_retry_duration_ms: u64,
    /// Optional bounded HTTP `Range: bytes=<offset>-<end>` slice size per request.
    pub range_slice_bytes: Option<u64>,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_HF_HUB_BASE_URL.to_owned(),
            max_retries: DEFAULT_MAX_RETRIES,
            chunk_size_bytes: DEFAULT_CHUNK_SIZE_BYTES,
            auth_token: None,
            allow_unpersisted: false,
            quota_manager: None,
            chunk_idle_timeout_ms: DEFAULT_CHUNK_IDLE_TIMEOUT_MS,
            retry_backoff_ms: DEFAULT_RETRY_BACKOFF_MS,
            max_retry_duration_ms: DEFAULT_MAX_RETRY_DURATION_MS,
            range_slice_bytes: None,
        }
    }
}

impl DownloadOptions {
    /// Create options initialized with the given base URL and default retry/chunk settings.
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            ..Self::default()
        }
    }

    /// Associated constructor configured with a specific base URL.
    #[must_use]
    pub fn with_base_url(base_url: impl Into<String>) -> Self {
        Self::new(base_url)
    }

    /// Builder method to update maximum retry count.
    #[must_use]
    pub const fn with_max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Builder method to update chunk buffer size.
    #[must_use]
    pub const fn with_chunk_size(mut self, chunk_size_bytes: usize) -> Self {
        self.chunk_size_bytes = chunk_size_bytes;
        self
    }

    /// Builder method to configure an authentication token (`L67.4.4`).
    #[must_use]
    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        self.auth_token = Some(flm_get::HubToken::new(token));
        self
    }

    /// Builder method to configure an optional authentication token (`L67.4.4`).
    #[must_use]
    pub fn with_optional_hub_token(mut self, token: Option<flm_get::HubToken>) -> Self {
        self.auth_token = token;
        self
    }

    /// Builder method to configure explicit acknowledgement when `persist` is refused (`L67.4.7`).
    #[must_use]
    pub const fn with_allow_unpersisted(mut self, allow_unpersisted: bool) -> Self {
        self.allow_unpersisted = allow_unpersisted;
        self
    }

    /// Builder method to configure a custom storage quota manager override.
    #[must_use]
    pub const fn with_quota_manager(mut self, quota_manager: StorageQuotaManager) -> Self {
        self.quota_manager = Some(quota_manager);
        self
    }

    /// Builder method to configure per-chunk activity/stall timeout in milliseconds.
    #[must_use]
    pub const fn with_chunk_idle_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.chunk_idle_timeout_ms = timeout_ms;
        self
    }

    /// Builder method to configure base retry backoff in milliseconds.
    #[must_use]
    pub const fn with_retry_backoff_ms(mut self, backoff_ms: u64) -> Self {
        self.retry_backoff_ms = backoff_ms;
        self
    }

    /// Builder method to configure maximum `Retry-After` / backoff duration in milliseconds.
    #[must_use]
    pub const fn with_max_retry_duration_ms(mut self, max_retry_duration_ms: u64) -> Self {
        self.max_retry_duration_ms = max_retry_duration_ms;
        self
    }

    /// Builder method to configure bounded HTTP `Range: bytes=<offset>-<end>` slice size.
    #[must_use]
    pub const fn with_range_slice_bytes(mut self, slice_bytes: u64) -> Self {
        self.range_slice_bytes = if slice_bytes > 0 {
            Some(slice_bytes)
        } else {
            None
        };
        self
    }

    /// Extract the [`DownloadConfig`] component.
    #[must_use]
    pub fn to_config(&self) -> DownloadConfig {
        DownloadConfig {
            max_retries: self.max_retries,
            chunk_size_bytes: self.chunk_size_bytes,
            auth_token: self.auth_token.clone(),
            allow_unpersisted: self.allow_unpersisted,
            quota_manager: self.quota_manager.clone(),
            chunk_idle_timeout_ms: self.chunk_idle_timeout_ms,
            retry_backoff_ms: self.retry_backoff_ms,
            max_retry_duration_ms: self.max_retry_duration_ms,
            range_slice_bytes: self.range_slice_bytes,
        }
    }
}

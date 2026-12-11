//! Configuration options and limits for the Flm serving runtime.
//!
//! Enforces AGENTS.md §4: all limits, timeouts, and defaults are defined as
//! named typed constants and structured into [`ServeConfig`] and [`ServeOptions`].

#![forbid(unsafe_code)]

mod defaults;
mod validate;

use std::{
    fmt,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    path::PathBuf,
    str::FromStr,
    time::Duration,
};

pub use defaults::*;
/// Policy-gated experimental server web tools configuration (`[server.tools]`, `L179.B`).
pub use flm_config::ServerToolsConfig as ServeToolsConfig;
use serde::{Deserialize, Serialize};
pub use validate::{
    extract_host_from_url, is_loopback_host, resolve_api_key, validate_options, validate_tls,
    validate_transport_url,
};

use crate::{
    api::tool_dto::{DevicePowerTelemetryDto, LoadCrashCapDto},
    error::ConfigError,
};

/// Live mobile worker battery, thermal, and transport snapshot exposed by `/v1/flm/capabilities`.
pub type DevicePowerTelemetry = DevicePowerTelemetryDto;

/// Thread-safe handle supplying live [`DevicePowerTelemetry`] to `GET /v1/flm/capabilities`.
pub type SharedDevicePowerTelemetry =
    std::sync::Arc<std::sync::RwLock<Option<DevicePowerTelemetry>>>;

/// Thread-safe handle supplying any detected [`LoadCrashCapDto`] to `GET /v1/flm/capabilities`.
pub type SharedLoadCrashCap = std::sync::Arc<std::sync::RwLock<Option<LoadCrashCapDto>>>;

/// Creates an empty [`SharedDevicePowerTelemetry`] handle initialized to `None`.
#[must_use]
pub fn new_device_power_handle() -> SharedDevicePowerTelemetry {
    std::sync::Arc::new(std::sync::RwLock::new(None))
}

/// Creates an empty [`SharedLoadCrashCap`] handle initialized to `None`.
#[must_use]
pub fn new_load_crash_cap_handle() -> SharedLoadCrashCap {
    std::sync::Arc::new(std::sync::RwLock::new(None))
}

const IPV4_MAX_PREFIX_LEN: u8 = 32;
const IPV6_MAX_PREFIX_LEN: u8 = 128;
const CIDR_PREFIX_SEPARATOR: char = '/';

#[must_use]
const fn ipv4_netmask(prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else if prefix_len >= IPV4_MAX_PREFIX_LEN {
        u32::MAX
    } else {
        u32::MAX << (IPV4_MAX_PREFIX_LEN - prefix_len)
    }
}

#[must_use]
const fn ipv6_netmask(prefix_len: u8) -> u128 {
    if prefix_len == 0 {
        0
    } else if prefix_len >= IPV6_MAX_PREFIX_LEN {
        u128::MAX
    } else {
        u128::MAX << (IPV6_MAX_PREFIX_LEN - prefix_len)
    }
}

/// Validated IPv4 or IPv6 CIDR block whose `X-Forwarded-For` header is trusted (`SEC-F1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TrustedCidr {
    network: IpAddr,
    prefix_len: u8,
}

impl TrustedCidr {
    /// Construct a [`TrustedCidr`] from an [`IpAddr`] and prefix bit length, masking host bits.
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if `prefix_len` exceeds `32` for IPv4 or `128` for IPv6.
    pub fn new(addr: IpAddr, prefix_len: u8) -> Result<Self, ConfigError> {
        match addr {
            IpAddr::V4(v4) => {
                if prefix_len > IPV4_MAX_PREFIX_LEN {
                    return Err(ConfigError::Invalid(format!(
                        "IPv4 CIDR prefix length {prefix_len} exceeds maximum {IPV4_MAX_PREFIX_LEN}"
                    )));
                }
                let masked = u32::from_be_bytes(v4.octets()) & ipv4_netmask(prefix_len);
                Ok(Self {
                    network: IpAddr::V4(Ipv4Addr::from(masked)),
                    prefix_len,
                })
            }
            IpAddr::V6(v6) => {
                if prefix_len > IPV6_MAX_PREFIX_LEN {
                    return Err(ConfigError::Invalid(format!(
                        "IPv6 CIDR prefix length {prefix_len} exceeds maximum {IPV6_MAX_PREFIX_LEN}"
                    )));
                }
                let masked = u128::from_be_bytes(v6.octets()) & ipv6_netmask(prefix_len);
                Ok(Self {
                    network: IpAddr::V6(Ipv6Addr::from(masked)),
                    prefix_len,
                })
            }
        }
    }

    /// Return the canonical masked network address of this CIDR block.
    #[must_use]
    pub const fn network(&self) -> IpAddr {
        self.network
    }

    /// Return the prefix bit length (`0..=32` for IPv4, `0..=128` for IPv6).
    #[must_use]
    pub const fn prefix_len(&self) -> u8 {
        self.prefix_len
    }

    /// Return `true` iff `ip` falls within this CIDR block.
    #[must_use]
    pub const fn contains(&self, ip: IpAddr) -> bool {
        match (self.network, ip) {
            (IpAddr::V4(net), IpAddr::V4(candidate)) => {
                let mask = ipv4_netmask(self.prefix_len);
                (u32::from_be_bytes(net.octets()) & mask)
                    == (u32::from_be_bytes(candidate.octets()) & mask)
            }
            (IpAddr::V4(net), IpAddr::V6(candidate_v6)) => match candidate_v6.to_ipv4_mapped() {
                Some(mapped_v4) => {
                    let mask = ipv4_netmask(self.prefix_len);
                    (u32::from_be_bytes(net.octets()) & mask)
                        == (u32::from_be_bytes(mapped_v4.octets()) & mask)
                }
                None => false,
            },
            (IpAddr::V6(net), IpAddr::V6(candidate)) => {
                let mask = ipv6_netmask(self.prefix_len);
                (u128::from_be_bytes(net.octets()) & mask)
                    == (u128::from_be_bytes(candidate.octets()) & mask)
            }
            (IpAddr::V6(_), IpAddr::V4(_)) => false,
        }
    }
}

impl fmt::Display for TrustedCidr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{}{}",
            self.network, CIDR_PREFIX_SEPARATOR, self.prefix_len
        )
    }
}

impl FromStr for TrustedCidr {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ConfigError::Invalid(
                "Trusted proxy CIDR specification must not be empty".to_owned(),
            ));
        }
        if let Some((addr_part, prefix_part)) = trimmed.split_once(CIDR_PREFIX_SEPARATOR) {
            let ip = addr_part.trim().parse::<IpAddr>().map_err(|err| {
                ConfigError::Invalid(format!("Invalid IP address in CIDR '{trimmed}': {err}"))
            })?;
            let prefix_len = prefix_part.trim().parse::<u8>().map_err(|err| {
                ConfigError::Invalid(format!("Invalid prefix length in CIDR '{trimmed}': {err}"))
            })?;
            Self::new(ip, prefix_len)
        } else {
            let ip = trimmed.parse::<IpAddr>().map_err(|err| {
                ConfigError::Invalid(format!("Invalid trusted proxy IP '{trimmed}': {err}"))
            })?;
            let host_prefix = match ip {
                IpAddr::V4(_) => IPV4_MAX_PREFIX_LEN,
                IpAddr::V6(_) => IPV6_MAX_PREFIX_LEN,
            };
            Self::new(ip, host_prefix)
        }
    }
}

impl Serialize for TrustedCidr {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for TrustedCidr {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        raw.parse::<Self>().map_err(serde::de::Error::custom)
    }
}

/// Raw configurable options supplied via CLI flags or configuration file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ServeOptions {
    /// Host address to bind to.
    pub host: Option<String>,
    /// Port number to listen on.
    pub port: Option<u16>,
    /// Optional path to file containing bearer API key.
    pub api_key_file: Option<PathBuf>,
    /// Multi-user named authentication keys (`name:secret`).
    #[serde(default)]
    pub named_api_keys: Vec<crate::auth_keys::NamedApiKey>,
    /// Optional local Unix Domain Socket path (`unix:///path/to/flm.sock`).
    pub unix_socket_path: Option<PathBuf>,
    /// Trust local OS user connections over the `0600` Unix Domain Socket without requiring a Bearer token (`default: true`).
    pub unix_socket_trust_local_user: Option<bool>,
    /// Explicit flag permitting non-loopback bind without authentication.
    pub insecure_no_auth: bool,
    /// List of allowed CORS origins.
    pub cors_origins: Vec<String>,
    /// Maximum allowed request body size in bytes.
    pub max_body_bytes: Option<usize>,
    /// Maximum allowed header count.
    pub max_header_count: Option<usize>,
    /// Maximum allowed header total size in bytes.
    pub max_header_bytes: Option<usize>,
    /// Maximum allowed messages in chat completion request.
    pub max_chat_messages: Option<usize>,
    /// Maximum allowed prompt tokens.
    pub max_prompt_tokens: Option<usize>,
    /// Server-side upper clamp for `max_tokens`.
    pub max_tokens_cap: Option<usize>,
    /// Default `max_tokens` when omitted by client.
    pub default_max_tokens: Option<usize>,
    /// Connection read timeout in seconds.
    pub read_timeout_secs: Option<u64>,
    /// Connection write timeout in seconds.
    pub write_timeout_secs: Option<u64>,
    /// Request wall-clock execution timeout in seconds.
    pub request_timeout_secs: Option<u64>,
    /// Rate limit in requests per minute per key/IP.
    pub rate_limit_rpm: Option<u32>,
    /// Rate limit burst capacity.
    pub rate_limit_burst: Option<u32>,
    /// Maximum concurrent inference sessions.
    pub max_sessions: Option<usize>,
    /// Maximum request queue depth before 429 rejection.
    pub max_queue_depth: Option<usize>,
    /// Idle session time-to-live in seconds.
    pub session_idle_ttl_secs: Option<u64>,
    /// Stats frame broadcast cadence in Hz.
    pub stats_hz: Option<u32>,
    /// Optional path to TLS certificate file.
    pub tls_cert: Option<PathBuf>,
    /// Optional path to TLS private key file.
    pub tls_key: Option<PathBuf>,
    /// Allow plain HTTP transport to non-loopback host.
    pub allow_insecure_transport: bool,
    /// Chunk-level cache reuse minimum threshold in tokens (`0` disables, `L145.A.1`).
    pub cache_reuse_min_tokens: Option<usize>,
    /// Default Ollama `keep_alive` policy when omitted on `/api/*` requests (`[serve] keep_alive`, `L145.B.2`).
    #[serde(default)]
    pub keep_alive: Option<crate::api::ollama::dto::OllamaDuration>,
    /// Prometheus metrics exposition configuration (`[serve.metrics]`, `L145.B.1`).
    #[serde(default)]
    pub metrics: ServeMetricsConfig,
    /// Policy-gated experimental web tools configuration (`[server.tools]`, `L179.B`).
    #[serde(default)]
    pub tools: ServeToolsConfig,
    /// Cluster request routing mode (`[placement].routing_mode`, `L162.E.1`).
    #[serde(default)]
    pub cluster_routing_mode: flm_config::placement::ClusterRoutingMode,
    /// Configured cluster peers (`[[placement.peers]]`, `L162.E.1`).
    #[serde(default)]
    pub cluster_peers: Vec<flm_config::placement::ClusterPeerConfig>,
    /// Reverse-proxy CIDR blocks whose `X-Forwarded-For` header is trusted (`SEC-F1`).
    #[serde(default)]
    pub trusted_proxies: Vec<TrustedCidr>,
    /// Enable detailed verbose request and state logging.
    pub verbose: bool,
}

/// Prometheus metrics exposition configuration (`[serve.metrics]` / `[server.metrics]`, `L145.B.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServeMetricsConfig {
    /// Emit upstream `llamacpp:*` series names alongside canonical `flm_*` series (`L145.B.1`).
    #[serde(default)]
    pub llamacpp_names: bool,
}

impl ServeMetricsConfig {
    /// Parse `[serve.metrics]` (or `[server.metrics]`) from a TOML snippet (`L145.B.1`).
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if `llamacpp_names` has a non-boolean value.
    pub fn from_toml_str(toml_src: &str) -> Result<Self, ConfigError> {
        let mut cfg = Self::default();
        let mut in_serve_metrics = false;
        for raw_line in toml_src.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let header = line[1..line.len() - 1].trim();
                in_serve_metrics = matches!(header, "serve.metrics" | "server.metrics");
                continue;
            }
            if let Some((raw_key, raw_val)) = line.split_once('=') {
                let key = raw_key.trim();
                let val = raw_val.trim();
                let is_target_key = (in_serve_metrics && key == "llamacpp_names")
                    || matches!(
                        key,
                        "serve.metrics.llamacpp_names" | "server.metrics.llamacpp_names"
                    );
                if is_target_key {
                    cfg.llamacpp_names = match val {
                        "true" => true,
                        "false" => false,
                        other => {
                            return Err(ConfigError::Invalid(format!(
                                "Expected boolean for [serve.metrics] llamacpp_names, got {other}"
                            )));
                        }
                    };
                }
            }
        }
        Ok(cfg)
    }
}

fn parse_keep_alive_from_toml_str(
    toml_src: &str,
) -> Option<crate::api::ollama::dto::OllamaDuration> {
    let mut in_serve = false;
    for raw_line in toml_src.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            in_serve = matches!(header, "serve" | "server");
            continue;
        }
        if let Some((raw_key, raw_val)) = line.split_once('=') {
            let key = raw_key.trim();
            let val = raw_val.trim();
            let is_target = (in_serve && key == "keep_alive")
                || matches!(key, "serve.keep_alive" | "server.keep_alive");
            if is_target {
                let unquoted = val
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .or_else(|| val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')));
                if let Some(s) = unquoted {
                    return Some(crate::api::ollama::dto::OllamaDuration::DurationString(
                        s.to_owned(),
                    ));
                }
                match val.parse::<i64>() {
                    Ok(secs) => {
                        return Some(crate::api::ollama::dto::OllamaDuration::Seconds(secs));
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, "keep_alive TOML value is not an i64; storing as duration string");
                        return Some(crate::api::ollama::dto::OllamaDuration::DurationString(
                            val.to_owned(),
                        ));
                    }
                }
            }
        }
    }
    None
}

/// Fully resolved, validated server configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServeConfig {
    /// Bind host address.
    pub host: String,
    /// Listen port.
    pub port: u16,
    /// Resolved bearer API key, if configured.
    pub api_key: Option<String>,
    /// Multi-user named authentication keys (`name:secret`).
    #[serde(default)]
    pub named_api_keys: Vec<crate::auth_keys::NamedApiKey>,
    /// Optional local Unix Domain Socket path (`unix:///path/to/flm.sock`).
    pub unix_socket_path: Option<PathBuf>,
    /// Whether connections arriving on the `0600` Unix Domain Socket are trusted as the local OS user (`default: true`).
    #[serde(default)]
    pub unix_socket_auth_policy: crate::endpoint::UnixSocketAuthPolicy,
    /// Flag permitting non-loopback bind without authentication.
    pub insecure_no_auth: bool,
    /// Allowed CORS origin list.
    pub cors_origins: Vec<String>,
    /// Maximum allowed request body size in bytes.
    pub max_body_bytes: usize,
    /// Maximum allowed header count.
    pub max_header_count: usize,
    /// Maximum allowed header size in bytes.
    pub max_header_bytes: usize,
    /// Maximum allowed chat messages per request.
    pub max_chat_messages: usize,
    /// Maximum allowed prompt tokens.
    pub max_prompt_tokens: usize,
    /// Server-side upper clamp for `max_tokens`.
    pub max_tokens_cap: usize,
    /// Default `max_tokens` when omitted by client.
    pub default_max_tokens: usize,
    /// Connection read timeout.
    pub read_timeout: Duration,
    /// Connection write timeout.
    pub write_timeout: Duration,
    /// Request wall-clock execution timeout.
    pub request_timeout: Duration,
    /// Rate limit requests per minute.
    pub rate_limit_rpm: Option<u32>,
    /// Rate limit burst capacity.
    pub rate_limit_burst: Option<u32>,
    /// Maximum concurrent inference sessions.
    pub max_sessions: usize,
    /// Maximum request queue depth before 429 rejection.
    pub max_queue_depth: usize,
    /// Idle session time-to-live.
    pub session_idle_ttl: Duration,
    /// Stats frame broadcast cadence in Hz.
    pub stats_hz: u32,
    /// Optional path to TLS certificate.
    pub tls_cert: Option<PathBuf>,
    /// Optional path to TLS private key.
    pub tls_key: Option<PathBuf>,
    /// Allow plain HTTP transport to non-loopback host.
    pub allow_insecure_transport: bool,
    /// Chunk-level cache reuse minimum threshold in tokens (`0` disables, `L145.A.1`).
    pub cache_reuse_min_tokens: usize,
    /// Default Ollama `keep_alive` policy when omitted on `/api/*` requests (`[serve] keep_alive`, `L145.B.2`).
    #[serde(default)]
    pub keep_alive: Option<crate::api::ollama::dto::OllamaDuration>,
    /// Prometheus metrics exposition configuration (`[serve.metrics]`, `L145.B.1`).
    #[serde(default)]
    pub metrics: ServeMetricsConfig,
    /// Policy-gated experimental web tools configuration (`[server.tools]`, `L179.B`).
    #[serde(default)]
    pub tools: ServeToolsConfig,
    /// Cluster request routing mode (`[placement].routing_mode`, `L162.E.1`).
    #[serde(default)]
    pub cluster_routing_mode: flm_config::placement::ClusterRoutingMode,
    /// Configured cluster peers (`[[placement.peers]]`, `L162.E.1`).
    #[serde(default)]
    pub cluster_peers: Vec<flm_config::placement::ClusterPeerConfig>,
    /// Reverse-proxy CIDR blocks whose `X-Forwarded-For` header is trusted (`SEC-F1`).
    #[serde(default)]
    pub trusted_proxies: Vec<TrustedCidr>,
    /// Optional JSONL audit log path (`[ext] serve.logging.inference_requests`, `L137.F.2`).
    #[serde(default)]
    pub inference_requests_log_path: Option<PathBuf>,
    /// Optional explicitly configured workspace root for `/v1/flm/workspace/*` and `/v1/flm/scripts/run`.
    #[serde(default)]
    pub workspace_root: Option<PathBuf>,
    /// Optional explicit models directory confining `LoRA` and LAN P2P shard serving (`B-07`).
    #[serde(default)]
    pub models_dir: Option<PathBuf>,
    /// Resolved `[placement]` policy for worker `GpuWake`, keep-alive, and P2P shard sharing.
    #[serde(default)]
    pub placement: flm_config::placement::PlacementConfig,
    /// Live mobile worker power, thermal, and link telemetry handle served by `GET /v1/flm/capabilities`.
    #[serde(skip, default = "new_device_power_handle")]
    pub device_power: SharedDevicePowerTelemetry,
    /// Optional explicit free-disk byte count exposed by `GET /v1/flm/capabilities` (auto-probed when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_disk_bytes_override: Option<u64>,
    /// Optional granted GPU storage buffer binding ceiling in bytes exposed by `GET /v1/flm/capabilities`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_storage_binding_bytes: Option<u64>,
    /// Live-probed GPU storage buffer binding limit set during engine bring-up when override is unset.
    #[serde(skip, default)]
    pub live_storage_binding_bytes: std::sync::Arc<std::sync::RwLock<Option<u64>>>,
    /// Prior model-load crash (`afterLoadDeath`) cap exposed by `GET /v1/flm/capabilities`.
    #[serde(skip, default = "new_load_crash_cap_handle")]
    pub load_crash_cap: SharedLoadCrashCap,
    /// Enable verbose logging.
    pub verbose: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_owned(),
            port: DEFAULT_PORT,
            api_key: None,
            named_api_keys: Vec::new(),
            unix_socket_path: None,
            unix_socket_auth_policy: crate::endpoint::UnixSocketAuthPolicy::TrustLocalUser,
            insecure_no_auth: false,
            cors_origins: Vec::new(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_header_count: DEFAULT_MAX_HEADER_COUNT,
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_chat_messages: DEFAULT_MAX_CHAT_MESSAGES,
            max_prompt_tokens: DEFAULT_MAX_PROMPT_TOKENS,
            max_tokens_cap: DEFAULT_MAX_TOKENS_CAP,
            default_max_tokens: DEFAULT_MAX_TOKENS,
            read_timeout: Duration::from_secs(DEFAULT_READ_TIMEOUT_SECS),
            write_timeout: Duration::from_secs(DEFAULT_WRITE_TIMEOUT_SECS),
            request_timeout: Duration::from_secs(DEFAULT_REQUEST_TIMEOUT_SECS),
            rate_limit_rpm: None,
            rate_limit_burst: None,
            max_sessions: DEFAULT_MAX_SESSIONS,
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            session_idle_ttl: Duration::from_secs(DEFAULT_SESSION_IDLE_TTL_SECS),
            stats_hz: DEFAULT_STATS_HZ,
            tls_cert: None,
            tls_key: None,
            allow_insecure_transport: false,
            cache_reuse_min_tokens: DEFAULT_CACHE_REUSE_MIN_TOKENS,
            keep_alive: None,
            metrics: ServeMetricsConfig::default(),
            tools: ServeToolsConfig::default(),
            cluster_routing_mode: flm_config::placement::ClusterRoutingMode::Auto,
            cluster_peers: Vec::new(),
            trusted_proxies: Vec::new(),
            inference_requests_log_path: None,
            workspace_root: None,
            models_dir: None,
            placement: flm_config::placement::PlacementConfig::default(),
            device_power: new_device_power_handle(),
            free_disk_bytes_override: None,
            max_storage_binding_bytes: None,
            live_storage_binding_bytes: std::sync::Arc::new(std::sync::RwLock::new(None)),
            load_crash_cap: new_load_crash_cap_handle(),
            verbose: false,
        }
    }
}

fn require_non_empty_ext_str<V>(key_str: &str, ext_val: &V) -> Result<PathBuf, ConfigError>
where
    V: Serialize,
{
    let val = serde_json::to_value(ext_val)
        .map_err(|e| ConfigError::Invalid(format!("ext key '{key_str}' invalid: {e}")))?;
    let s = val
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ConfigError::Invalid(format!("ext key '{key_str}' must be a non-empty string"))
        })?;
    Ok(PathBuf::from(s))
}

fn require_positive_ext_u64(key_str: &str, maybe_int: Option<i64>) -> Result<u64, ConfigError> {
    let n = maybe_int.ok_or_else(|| {
        ConfigError::Invalid(format!("ext key '{key_str}' must be a positive integer"))
    })?;
    let v = u64::try_from(n).map_err(|_err| {
        ConfigError::Invalid(format!("ext key '{key_str}' must be >= 1, got {n}"))
    })?;
    if v == 0 {
        return Err(ConfigError::Invalid(format!(
            "ext key '{key_str}' must be >= 1, got 0"
        )));
    }
    Ok(v)
}

fn require_positive_ext_usize(key_str: &str, maybe_int: Option<i64>) -> Result<usize, ConfigError> {
    let n = maybe_int.ok_or_else(|| {
        ConfigError::Invalid(format!("ext key '{key_str}' must be a positive integer"))
    })?;
    let v = usize::try_from(n).map_err(|_err| {
        ConfigError::Invalid(format!("ext key '{key_str}' must be >= 1, got {n}"))
    })?;
    if v == 0 {
        return Err(ConfigError::Invalid(format!(
            "ext key '{key_str}' must be >= 1, got 0"
        )));
    }
    Ok(v)
}

impl ServeConfig {
    /// Builder helper to configure trusted reverse-proxy CIDR blocks (`SEC-F1`).
    #[must_use]
    pub fn with_trusted_proxies(mut self, trusted_proxies: Vec<TrustedCidr>) -> Self {
        self.trusted_proxies = trusted_proxies;
        self
    }

    /// Attaches a shared [`SharedDevicePowerTelemetry`] handle updated by a mobile host (`Track P3`).
    #[must_use]
    pub fn with_device_power_handle(mut self, handle: SharedDevicePowerTelemetry) -> Self {
        self.device_power = handle;
        self
    }

    /// Updates the live [`DevicePowerTelemetry`] snapshot inside [`Self::device_power`].
    pub fn set_device_power(&self, snapshot: Option<DevicePowerTelemetry>) {
        let mut guard = self
            .device_power
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = snapshot;
    }

    /// Reads the latest [`DevicePowerTelemetry`] snapshot from [`Self::device_power`].
    #[must_use]
    pub fn device_power_snapshot(&self) -> Option<DevicePowerTelemetry> {
        self.device_power
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Configures the granted GPU storage buffer binding limit reported on `/v1/flm/capabilities`.
    #[must_use]
    pub const fn with_max_storage_binding_bytes(mut self, limit_bytes: u64) -> Self {
        self.max_storage_binding_bytes = Some(limit_bytes);
        self
    }

    /// Records a runtime-probed GPU storage buffer binding ceiling for `/v1/flm/capabilities`.
    pub fn set_live_storage_binding_bytes(&self, limit_bytes: Option<u64>) {
        *self
            .live_storage_binding_bytes
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = limit_bytes;
    }

    /// Resolves the effective GPU storage buffer binding ceiling (`override` then live probe).
    #[must_use]
    pub fn max_storage_binding_bytes_snapshot(&self) -> Option<u64> {
        self.max_storage_binding_bytes.or_else(|| {
            *self
                .live_storage_binding_bytes
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        })
    }

    /// Overrides the reported free-disk bytes on `/v1/flm/capabilities` (used in deterministic tests).
    #[must_use]
    pub const fn with_free_disk_bytes_override(mut self, free_bytes: u64) -> Self {
        self.free_disk_bytes_override = Some(free_bytes);
        self
    }

    /// Records a detected [`LoadCrashCapDto`] to be exposed on `/v1/flm/capabilities`.
    pub fn set_load_crash_cap(&self, snapshot: Option<LoadCrashCapDto>) {
        let mut guard = self
            .load_crash_cap
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = snapshot;
    }

    /// Reads the latest [`LoadCrashCapDto`] snapshot from [`Self::load_crash_cap`].
    #[must_use]
    pub fn load_crash_cap_snapshot(&self) -> Option<LoadCrashCapDto> {
        self.load_crash_cap
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Builder helper to enable or disable `llamacpp:*` series in `GET /metrics` (`L145.B.1`).
    #[must_use]
    pub const fn with_llamacpp_metric_names(mut self, enabled: bool) -> Self {
        self.metrics.llamacpp_names = enabled;
        self
    }

    /// Builder helper to set the `[serve] keep_alive` default for `/api/*` requests (`L145.B.2`).
    #[must_use]
    pub fn with_keep_alive(
        mut self,
        keep_alive: impl Into<crate::api::ollama::dto::OllamaDuration>,
    ) -> Self {
        self.keep_alive = Some(keep_alive.into());
        self
    }

    /// Construct a [`ServeConfig`] applying `[serve]` (`keep_alive`), `[serve.metrics]`, and
    /// canonical `[server.tools]` from a TOML string (`L145.B.1`, `L145.B.2`, `L179.B`).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if `[serve.metrics]` or `[server.tools]` cannot be parsed/validated.
    pub fn from_toml_str(toml_src: &str) -> Result<Self, ConfigError> {
        let metrics = ServeMetricsConfig::from_toml_str(toml_src)?;
        let tools = ServeToolsConfig::from_toml_str(toml_src)
            .map_err(|err| ConfigError::Invalid(err.to_string()))?;
        let mut cfg = Self {
            metrics,
            tools,
            ..Self::default()
        };
        if let Some(ka) = parse_keep_alive_from_toml_str(toml_src) {
            cfg = cfg.with_keep_alive(ka);
        }
        Ok(cfg)
    }

    /// Resolve the unified [`crate::auth_keys::ApiKeyRing`] combining explicit [`Self::named_api_keys`]
    /// and any comma- or newline-delimited specifications in [`Self::api_key`].
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any key specification in [`Self::api_key`] is malformed.
    pub fn key_ring(&self) -> Result<crate::auth_keys::ApiKeyRing, ConfigError> {
        crate::auth_keys::ApiKeyRing::from_config_sources(
            &self.named_api_keys,
            self.api_key.as_deref(),
        )
    }

    /// Returns `true` if any bearer credential is configured, i.e. a primary [`Self::api_key`]
    /// or at least one entry in [`Self::named_api_keys`] (`L84.A.7`).
    #[must_use]
    pub fn has_api_key_auth(&self) -> bool {
        self.api_key.as_ref().is_some_and(|k| !k.trim().is_empty())
            || !self.named_api_keys.is_empty()
    }

    /// Create and validate a [`ServeConfig`] from [`ServeOptions`].
    ///
    /// # Errors
    /// Returns [`ConfigError`] if binding a non-loopback host without an API key
    /// and without `--insecure-no-auth`, if an API key file cannot be read,
    /// if wildcard CORS is configured with an API key, or if TLS configuration is invalid.
    pub fn from_options(options: ServeOptions) -> Result<Self, ConfigError> {
        let api_key = resolve_api_key(&options)?;
        let host = options.host.as_deref().unwrap_or(DEFAULT_HOST).to_owned();
        let port = options.port.unwrap_or(DEFAULT_PORT);

        validate_options(&options, api_key.as_deref(), &host)?;

        Ok(Self {
            host,
            port,
            api_key,
            named_api_keys: options.named_api_keys,
            unix_socket_path: options.unix_socket_path,
            unix_socket_auth_policy: if options
                .unix_socket_trust_local_user
                .unwrap_or(DEFAULT_UNIX_SOCKET_TRUST_LOCAL_USER)
            {
                crate::endpoint::UnixSocketAuthPolicy::TrustLocalUser
            } else {
                crate::endpoint::UnixSocketAuthPolicy::RequireBearerToken
            },
            insecure_no_auth: options.insecure_no_auth,
            cors_origins: options.cors_origins,
            max_body_bytes: options.max_body_bytes.unwrap_or(DEFAULT_MAX_BODY_BYTES),
            max_header_count: options.max_header_count.unwrap_or(DEFAULT_MAX_HEADER_COUNT),
            max_header_bytes: options.max_header_bytes.unwrap_or(DEFAULT_MAX_HEADER_BYTES),
            max_chat_messages: options
                .max_chat_messages
                .unwrap_or(DEFAULT_MAX_CHAT_MESSAGES),
            max_prompt_tokens: options
                .max_prompt_tokens
                .unwrap_or(DEFAULT_MAX_PROMPT_TOKENS),
            max_tokens_cap: options.max_tokens_cap.unwrap_or(DEFAULT_MAX_TOKENS_CAP),
            default_max_tokens: options.default_max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            read_timeout: Duration::from_secs(
                options
                    .read_timeout_secs
                    .unwrap_or(DEFAULT_READ_TIMEOUT_SECS),
            ),
            write_timeout: Duration::from_secs(
                options
                    .write_timeout_secs
                    .unwrap_or(DEFAULT_WRITE_TIMEOUT_SECS),
            ),
            request_timeout: Duration::from_secs(
                options
                    .request_timeout_secs
                    .unwrap_or(DEFAULT_REQUEST_TIMEOUT_SECS),
            ),
            rate_limit_rpm: options.rate_limit_rpm,
            rate_limit_burst: options.rate_limit_burst,
            max_sessions: options.max_sessions.unwrap_or(DEFAULT_MAX_SESSIONS),
            max_queue_depth: options.max_queue_depth.unwrap_or(DEFAULT_MAX_QUEUE_DEPTH),
            session_idle_ttl: Duration::from_secs(
                options
                    .session_idle_ttl_secs
                    .unwrap_or(DEFAULT_SESSION_IDLE_TTL_SECS),
            ),
            stats_hz: options.stats_hz.unwrap_or(DEFAULT_STATS_HZ),
            tls_cert: options.tls_cert,
            tls_key: options.tls_key,
            allow_insecure_transport: options.allow_insecure_transport,
            cache_reuse_min_tokens: options
                .cache_reuse_min_tokens
                .unwrap_or(DEFAULT_CACHE_REUSE_MIN_TOKENS),
            keep_alive: options.keep_alive,
            metrics: ServeMetricsConfig::default(),
            tools: options.tools,
            cluster_routing_mode: options.cluster_routing_mode,
            cluster_peers: options.cluster_peers,
            trusted_proxies: options.trusted_proxies,
            inference_requests_log_path: None,
            workspace_root: None,
            models_dir: None,
            placement: flm_config::placement::PlacementConfig::default(),
            device_power: new_device_power_handle(),
            free_disk_bytes_override: None,
            max_storage_binding_bytes: None,
            live_storage_binding_bytes: std::sync::Arc::new(std::sync::RwLock::new(None)),
            load_crash_cap: new_load_crash_cap_handle(),
            verbose: options.verbose,
        }
        .with_llamacpp_metric_names(options.metrics.llamacpp_names))
    }

    /// Validate bind address, authentication posture, CORS policy, Unix Domain Socket limits, and TLS files (`SEC-16`).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if non-loopback lacks auth without `insecure_no_auth`, wildcard CORS is paired with auth,
    /// Unix Domain Socket path is invalid/unsupported, or TLS cert/key files are incomplete/missing.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.max_sessions == 0 {
            return Err(ConfigError::Invalid(
                "serve.max_sessions must be at least 1".to_owned(),
            ));
        }
        if self.max_body_bytes == 0 {
            return Err(ConfigError::Invalid(
                "serve.max_body_bytes must be at least 1".to_owned(),
            ));
        }
        if self.request_timeout.is_zero() {
            return Err(ConfigError::Invalid(
                "serve.request_timeout must be greater than 0".to_owned(),
            ));
        }
        if self.write_timeout.is_zero() {
            return Err(ConfigError::Invalid(
                "serve.write_timeout must be greater than 0".to_owned(),
            ));
        }
        self.tools
            .validate()
            .map_err(|err| ConfigError::Invalid(err.to_string()))?;
        let synth_opts = ServeOptions {
            host: Some(self.host.clone()),
            port: Some(self.port),
            named_api_keys: self.named_api_keys.clone(),
            unix_socket_path: self.unix_socket_path.clone(),
            insecure_no_auth: self.insecure_no_auth,
            cors_origins: self.cors_origins.clone(),
            tls_cert: self.tls_cert.clone(),
            tls_key: self.tls_key.clone(),
            allow_insecure_transport: self.allow_insecure_transport,
            cluster_peers: self.cluster_peers.clone(),
            ..ServeOptions::default()
        };
        validate_options(&synth_opts, self.api_key.as_deref(), &self.host)?;
        validate_tls(self.tls_cert.as_ref(), self.tls_key.as_ref())
    }

    fn apply_flm_ext_overrides(
        &mut self,
        flm_cfg: &flm_config::FlmConfig,
    ) -> Result<(), ConfigError> {
        for (ext_key, ext_val) in flm_cfg.ext.iter() {
            let key_str = ext_key.as_str();
            match key_str {
                "serve.tls_cert" => {
                    self.tls_cert = Some(require_non_empty_ext_str(key_str, ext_val)?);
                }
                "serve.tls_key" => {
                    self.tls_key = Some(require_non_empty_ext_str(key_str, ext_val)?);
                }
                "serve.insecure_no_auth" => {
                    self.insecure_no_auth = ext_val.as_bool().ok_or_else(|| {
                        ConfigError::Invalid(format!("ext key '{key_str}' must be a boolean"))
                    })?;
                }
                "serve.allow_insecure_transport" => {
                    self.allow_insecure_transport = ext_val.as_bool().ok_or_else(|| {
                        ConfigError::Invalid(format!("ext key '{key_str}' must be a boolean"))
                    })?;
                }
                "serve.logging.inference_requests" | "serve.inference_requests_log" => {
                    self.inference_requests_log_path =
                        Some(require_non_empty_ext_str(key_str, ext_val)?);
                }
                "serve.workspace_root" => {
                    self.workspace_root = Some(require_non_empty_ext_str(key_str, ext_val)?);
                }
                "serve.max_sessions" => {
                    self.max_sessions = require_positive_ext_usize(key_str, ext_val.as_integer())?;
                }
                "serve.session_idle_ttl_secs" => {
                    let secs = require_positive_ext_u64(key_str, ext_val.as_integer())?;
                    self.session_idle_ttl = Duration::from_secs(secs);
                }
                "serve.write_timeout_secs" => {
                    let secs = require_positive_ext_u64(key_str, ext_val.as_integer())?;
                    self.write_timeout = Duration::from_secs(secs);
                }
                "serve.max_body_bytes" => {
                    self.max_body_bytes =
                        require_positive_ext_usize(key_str, ext_val.as_integer())?;
                }
                "serve.request_timeout" | "serve.request_timeout_secs" => {
                    let secs = if ext_val.as_integer().is_some() {
                        require_positive_ext_u64(key_str, ext_val.as_integer())?
                    } else if let Some(s) = ext_val.as_str() {
                        let parsed = s
                            .trim()
                            .trim_end_matches('s')
                            .trim()
                            .parse::<u64>()
                            .map_err(|err| {
                                ConfigError::Invalid(format!(
                                    "ext key '{key_str}' invalid duration '{s}': {err}"
                                ))
                            })?;
                        if parsed == 0 {
                            return Err(ConfigError::Invalid(format!(
                                "ext key '{key_str}' must be > 0, got 0"
                            )));
                        }
                        parsed
                    } else {
                        return Err(ConfigError::Invalid(format!(
                            "ext key '{key_str}' must be a positive integer or duration string"
                        )));
                    };
                    self.request_timeout = Duration::from_secs(secs);
                }
                "serve.keep_alive" => {
                    if let Some(s) = ext_val.as_str() {
                        if s.trim().is_empty() {
                            return Err(ConfigError::Invalid(
                                "ext key 'serve.keep_alive' string must not be empty".to_owned(),
                            ));
                        }
                        self.keep_alive = Some(
                            crate::api::ollama::dto::OllamaDuration::DurationString(s.to_owned()),
                        );
                    } else if let Some(secs) = ext_val.as_integer() {
                        if secs < -1 {
                            return Err(ConfigError::Invalid(format!(
                                "ext key 'serve.keep_alive' integer must be >= -1, got {secs}"
                            )));
                        }
                        self.keep_alive =
                            Some(crate::api::ollama::dto::OllamaDuration::Seconds(secs));
                    } else {
                        return Err(ConfigError::Invalid(
                            "ext key 'serve.keep_alive' must be an integer or duration string"
                                .to_owned(),
                        ));
                    }
                }
                "serve.metrics.llamacpp_names" => {
                    self.metrics.llamacpp_names = ext_val.as_bool().ok_or_else(|| {
                        ConfigError::Invalid(format!("ext key '{key_str}' must be a boolean"))
                    })?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Construct a [`ServeConfig`] populated from [`flm_config::FlmConfig`] (`[server]` and `[[server.tokens]]`).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any `[[server.tokens]]` entry is invalid or missing a resolvable secret.
    pub fn from_flm_config(flm_cfg: &flm_config::FlmConfig) -> Result<Self, ConfigError> {
        let mut named_api_keys = Vec::with_capacity(flm_cfg.server.tokens.len());
        for token_cfg in &flm_cfg.server.tokens {
            let key = crate::auth_keys::NamedApiKey::from_token_config(token_cfg)?;
            named_api_keys.push(key);
        }
        let primary_key = flm_cfg.server.resolve_primary_api_key();
        if flm_cfg.server.has_explicit_primary_api_key_configured() && primary_key.is_none() {
            return Err(ConfigError::Invalid(
                "Explicitly configured server.api_key / server.api_key_ref could not be resolved"
                    .to_owned(),
            ));
        }
        if flm_cfg.server.require_auth == Some(true)
            && primary_key.is_none()
            && named_api_keys.is_empty()
        {
            return Err(ConfigError::Invalid(
                "server.require_auth is true, but no primary API key or [[server.tokens]] credentials resolved".to_owned(),
            ));
        }
        let mut cfg = Self::default();
        if let Some(ref host) = flm_cfg.server.host {
            host.clone_into(&mut cfg.host);
        }
        cfg.port = flm_cfg.server.effective_port();
        cfg.api_key = primary_key;
        cfg.named_api_keys = named_api_keys;
        if let Some(rpm) = flm_cfg.server.rate_limit_rpm {
            cfg.rate_limit_rpm = Some(rpm);
        }
        if let Some(burst) = flm_cfg.server.rate_limit_burst {
            cfg.rate_limit_burst = Some(burst);
        }
        if let Some(def_max) = flm_cfg.server.default_max_tokens {
            cfg.default_max_tokens = def_max;
        }
        if let Some(cap) = flm_cfg.server.max_tokens_cap {
            cfg.max_tokens_cap = cap;
        }
        if !flm_cfg.server.cors_origins.is_empty() {
            cfg.cors_origins.clone_from(&flm_cfg.server.cors_origins);
        }
        if let Some(ref sock) = flm_cfg.server.unix_socket_path {
            cfg.unix_socket_path = Some(PathBuf::from(sock));
        }
        if let Some(min_tokens) = flm_cfg.server.cache_reuse_min_tokens {
            cfg.cache_reuse_min_tokens = min_tokens;
        }
        if flm_cfg.server.require_auth == Some(false) {
            cfg.insecure_no_auth = true;
        }
        flm_cfg
            .server
            .tools
            .validate()
            .map_err(|err| ConfigError::Invalid(err.to_string()))?;
        cfg.tools = flm_cfg.server.tools.normalized();
        cfg.apply_flm_ext_overrides(flm_cfg)?;
        cfg.cluster_routing_mode = flm_cfg.placement.routing_mode;
        cfg.cluster_peers.clone_from(&flm_cfg.placement.peers);
        cfg.placement.clone_from(&flm_cfg.placement);
        if let Some(ref models_dir) = flm_cfg.backends.local.models_dir {
            let trimmed = models_dir.trim();
            if !trimmed.is_empty() {
                cfg.models_dir = Some(PathBuf::from(trimmed));
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trusted_cidr_ipv4_ipv6_parsing_and_membership() -> Result<(), ConfigError> {
        let cidr_v4: TrustedCidr = "10.0.0.0/8".parse()?;
        assert_eq!(cidr_v4.to_string(), "10.0.0.0/8");
        assert!(cidr_v4.contains(IpAddr::V4(Ipv4Addr::new(10, 24, 99, 1))));
        assert!(cidr_v4.contains("::ffff:10.1.2.3".parse().expect("mapped v6")));
        assert!(!cidr_v4.contains(IpAddr::V4(Ipv4Addr::new(11, 0, 0, 1))));

        let host_v4: TrustedCidr = "127.0.0.1".parse()?;
        assert_eq!(host_v4.prefix_len(), 32);
        assert_eq!(host_v4.to_string(), "127.0.0.1/32");
        assert!(host_v4.contains(IpAddr::V4(Ipv4Addr::LOCALHOST)));
        assert!(!host_v4.contains(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2))));

        let canonical_v4: TrustedCidr = "192.168.99.42/16".parse()?;
        assert_eq!(canonical_v4.to_string(), "192.168.0.0/16");

        let cidr_v6: TrustedCidr = "2001:db8::/32".parse()?;
        assert_eq!(cidr_v6.to_string(), "2001:db8::/32");
        assert!(cidr_v6.contains("2001:db8:abcd::1".parse().expect("v6 inside")));
        assert!(!cidr_v6.contains("2001:db9::1".parse().expect("v6 outside")));

        let host_v6: TrustedCidr = "::1".parse()?;
        assert_eq!(host_v6.prefix_len(), 128);
        assert!(host_v6.contains(IpAddr::V6(Ipv6Addr::LOCALHOST)));
        assert!(!host_v6.contains(IpAddr::V4(Ipv4Addr::LOCALHOST)));

        let all_v4: TrustedCidr = "0.0.0.0/0".parse()?;
        assert!(all_v4.contains(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 5))));
        assert!(!all_v4.contains(IpAddr::V6(Ipv6Addr::LOCALHOST)));

        let json = serde_json::to_string(&vec![cidr_v4, cidr_v6]).expect("serialize cidrs");
        let roundtrip: Vec<TrustedCidr> = serde_json::from_str(&json).expect("deserialize cidrs");
        assert_eq!(roundtrip, vec![cidr_v4, cidr_v6]);

        assert!("".parse::<TrustedCidr>().is_err());
        assert!("10.0.0.0/33".parse::<TrustedCidr>().is_err());
        assert!("2001:db8::/129".parse::<TrustedCidr>().is_err());
        assert!("not-an-ip/24".parse::<TrustedCidr>().is_err());
        Ok(())
    }
}

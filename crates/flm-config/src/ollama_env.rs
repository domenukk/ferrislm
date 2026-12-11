#![forbid(unsafe_code)]
//! One-time `OLLAMA_*` environment variable import table and TOML diff generator (`L145.B.2`).
//!
//! Per `docs/design/llama_cpp_parity_ecosystem.md` §7.3, `flm serve` never reads `OLLAMA_*`
//! variables directly from the process environment at runtime. Instead, `flm config import-ollama-env`
//! inspects the 27 documented `OLLAMA_*` variables, translates supported settings into canonical
//! `agent.toml` keys, generates a unified diff for review, and writes the updated configuration
//! when confirmed.

use std::collections::BTreeMap;

use crate::{
    error::ConfigError, hot_reload::compute_unified_diff, precedence::ConfigLoader,
    provenance::ConfigLayer,
};

/// Exhaustive enumeration of the 27 `OLLAMA_*` environment variables documented in
/// `docs/design/llama_cpp_parity_ecosystem.md` §7.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OllamaEnvVar {
    /// `OLLAMA_HOST` -> `[serve] host`, `port`.
    OllamaHost,
    /// `OLLAMA_ORIGINS` -> `[serve] cors_origins`.
    OllamaOrigins,
    /// `OLLAMA_MODELS` -> `models_dir`.
    OllamaModels,
    /// `OLLAMA_CONTEXT_LENGTH` -> `max_context`.
    OllamaContextLength,
    /// `OLLAMA_NUM_PARALLEL` -> `[serve] max_sessions`.
    OllamaNumParallel,
    /// `OLLAMA_MAX_QUEUE` -> `[serve] max_queue_depth`.
    OllamaMaxQueue,
    /// `OLLAMA_KEEP_ALIVE` -> `[serve] keep_alive`.
    OllamaKeepAlive,
    /// `OLLAMA_MAX_LOADED_MODELS` -> `[serve] max_loaded_models`.
    OllamaMaxLoadedModels,
    /// `OLLAMA_KV_CACHE_TYPE` -> `[engine] kv_cache_type`.
    OllamaKvCacheType,
    /// `OLLAMA_FLASH_ATTENTION` -> N/A (fused attention is always on).
    OllamaFlashAttention,
    /// `OLLAMA_SCHED_SPREAD` -> `[placement] sched_spread`.
    OllamaSchedSpread,
    /// `OLLAMA_GPU_OVERHEAD` -> `[memory] host_reserve_bytes`.
    OllamaGpuOverhead,
    /// `OLLAMA_LOAD_TIMEOUT` -> `[serve] load_timeout`.
    OllamaLoadTimeout,
    /// `OLLAMA_NOPRUNE` -> `[hub] noprune`.
    OllamaNoprune,
    /// `OLLAMA_MAX_TRANSFER_STREAMS` -> `[hub] max_transfer_streams`.
    OllamaMaxTransferStreams,
    /// `OLLAMA_DEBUG` -> `[serve.logging] level`.
    OllamaDebug,
    /// `OLLAMA_DEBUG_LOG_REQUESTS` -> `[serve.logging] inference_requests`.
    OllamaDebugLogRequests,
    /// `OLLAMA_VULKAN` -> `[backends.local] vulkan`.
    OllamaVulkan,
    /// `OLLAMA_IGPU_ENABLE` -> `[backends.local] igpu_enable`.
    OllamaIgpuEnable,
    /// `OLLAMA_LLM_LIBRARY` -> `[backends.local] device_library`.
    OllamaLlmLibrary,
    /// `OLLAMA_AUTH` -> `[serve] require_auth`.
    OllamaAuth,
    /// `OLLAMA_REMOTES` -> `[routing] remotes`.
    OllamaRemotes,
    /// `OLLAMA_NO_CLOUD` -> `[routing] no_cloud`.
    OllamaNoCloud,
    /// `OLLAMA_CREATE_REMOTE` -> `[serve] create_remote`.
    OllamaCreateRemote,
    /// `OLLAMA_NOHISTORY` -> N/A (CLI conveniences and template-engine choice).
    OllamaNohistory,
    /// `OLLAMA_EDITOR` -> N/A (CLI conveniences and template-engine choice).
    OllamaEditor,
    /// `OLLAMA_GO_TEMPLATE` -> N/A (CLI conveniences and template-engine choice).
    OllamaGoTemplate,
}

/// Value conversion strategy when importing an `OLLAMA_*` variable into `agent.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OllamaEnvTransform {
    /// Parses `host:port`, `[ipv6]:port`, `:port`, or `host` (with optional `http://`/`https://` scheme)
    /// into `[serve] host` and `port`.
    HostPort,
    /// Splits a comma-separated list into a TOML array of trimmed strings.
    CommaSeparatedList,
    /// Preserves the trimmed string value.
    String,
    /// Parses a non-negative integer (or byte size for `OLLAMA_GPU_OVERHEAD`).
    Integer,
    /// Parses a boolean flag (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`).
    Bool,
    /// Maps `OLLAMA_DEBUG` (`1`/`true`/`debug`/`trace`/`0`/`false`) to a log level string.
    DebugLogLevel,
}

/// Mapping descriptor for a single [`OllamaEnvVar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OllamaEnvMapping {
    /// Maps to one (or two, for `OLLAMA_HOST`) canonical key(s) in `agent.toml`.
    CanonicalKey {
        /// Dotted TOML section path (`""` for top-level keys, `"serve"`, `"serve.logging"`, etc.).
        section: &'static str,
        /// Primary key name within `section`.
        key: &'static str,
        /// Secondary key name within `section` (used by `OLLAMA_HOST` for `port`).
        secondary_key: Option<&'static str>,
        /// Value conversion rule.
        transform: OllamaEnvTransform,
    },
    /// Variable has no `agent.toml` counterpart by design.
    NotApplicable {
        /// Architectural reason why this variable is not imported.
        reason: &'static str,
    },
}

impl OllamaEnvVar {
    /// Complete list of all 27 documented `OLLAMA_*` environment variables.
    pub const ALL: [Self; 27] = [
        Self::OllamaHost,
        Self::OllamaOrigins,
        Self::OllamaModels,
        Self::OllamaContextLength,
        Self::OllamaNumParallel,
        Self::OllamaMaxQueue,
        Self::OllamaKeepAlive,
        Self::OllamaMaxLoadedModels,
        Self::OllamaKvCacheType,
        Self::OllamaFlashAttention,
        Self::OllamaSchedSpread,
        Self::OllamaGpuOverhead,
        Self::OllamaLoadTimeout,
        Self::OllamaNoprune,
        Self::OllamaMaxTransferStreams,
        Self::OllamaDebug,
        Self::OllamaDebugLogRequests,
        Self::OllamaVulkan,
        Self::OllamaIgpuEnable,
        Self::OllamaLlmLibrary,
        Self::OllamaAuth,
        Self::OllamaRemotes,
        Self::OllamaNoCloud,
        Self::OllamaCreateRemote,
        Self::OllamaNohistory,
        Self::OllamaEditor,
        Self::OllamaGoTemplate,
    ];

    /// Canonical `OLLAMA_*` environment variable name.
    #[must_use]
    pub const fn env_name(self) -> &'static str {
        match self {
            Self::OllamaHost => "OLLAMA_HOST",
            Self::OllamaOrigins => "OLLAMA_ORIGINS",
            Self::OllamaModels => "OLLAMA_MODELS",
            Self::OllamaContextLength => "OLLAMA_CONTEXT_LENGTH",
            Self::OllamaNumParallel => "OLLAMA_NUM_PARALLEL",
            Self::OllamaMaxQueue => "OLLAMA_MAX_QUEUE",
            Self::OllamaKeepAlive => "OLLAMA_KEEP_ALIVE",
            Self::OllamaMaxLoadedModels => "OLLAMA_MAX_LOADED_MODELS",
            Self::OllamaKvCacheType => "OLLAMA_KV_CACHE_TYPE",
            Self::OllamaFlashAttention => "OLLAMA_FLASH_ATTENTION",
            Self::OllamaSchedSpread => "OLLAMA_SCHED_SPREAD",
            Self::OllamaGpuOverhead => "OLLAMA_GPU_OVERHEAD",
            Self::OllamaLoadTimeout => "OLLAMA_LOAD_TIMEOUT",
            Self::OllamaNoprune => "OLLAMA_NOPRUNE",
            Self::OllamaMaxTransferStreams => "OLLAMA_MAX_TRANSFER_STREAMS",
            Self::OllamaDebug => "OLLAMA_DEBUG",
            Self::OllamaDebugLogRequests => "OLLAMA_DEBUG_LOG_REQUESTS",
            Self::OllamaVulkan => "OLLAMA_VULKAN",
            Self::OllamaIgpuEnable => "OLLAMA_IGPU_ENABLE",
            Self::OllamaLlmLibrary => "OLLAMA_LLM_LIBRARY",
            Self::OllamaAuth => "OLLAMA_AUTH",
            Self::OllamaRemotes => "OLLAMA_REMOTES",
            Self::OllamaNoCloud => "OLLAMA_NO_CLOUD",
            Self::OllamaCreateRemote => "OLLAMA_CREATE_REMOTE",
            Self::OllamaNohistory => "OLLAMA_NOHISTORY",
            Self::OllamaEditor => "OLLAMA_EDITOR",
            Self::OllamaGoTemplate => "OLLAMA_GO_TEMPLATE",
        }
    }

    /// Resolves an environment variable name to its [`OllamaEnvVar`] variant.
    #[must_use]
    pub fn from_env_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        Self::ALL
            .into_iter()
            .find(|variant| variant.env_name() == trimmed)
    }

    const fn canonical_mapping(
        section: &'static str,
        key: &'static str,
        transform: OllamaEnvTransform,
    ) -> OllamaEnvMapping {
        OllamaEnvMapping::CanonicalKey {
            section,
            key,
            secondary_key: None,
            transform,
        }
    }

    /// Exhaustive mapping specification for this `OLLAMA_*` variable (`docs/design/llama_cpp_parity_ecosystem.md` §7.3).
    #[must_use]
    pub const fn mapping(self) -> OllamaEnvMapping {
        match self {
            Self::OllamaHost => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "host",
                secondary_key: Some("port"),
                transform: OllamaEnvTransform::HostPort,
            },
            Self::OllamaOrigins => Self::canonical_mapping(
                "serve",
                "cors_origins",
                OllamaEnvTransform::CommaSeparatedList,
            ),
            Self::OllamaModels => {
                Self::canonical_mapping("", "models_dir", OllamaEnvTransform::String)
            }
            Self::OllamaContextLength => {
                Self::canonical_mapping("", "max_context", OllamaEnvTransform::Integer)
            }
            Self::OllamaNumParallel => {
                Self::canonical_mapping("serve", "max_sessions", OllamaEnvTransform::Integer)
            }
            Self::OllamaMaxQueue => {
                Self::canonical_mapping("serve", "max_queue_depth", OllamaEnvTransform::Integer)
            }
            Self::OllamaKeepAlive => {
                Self::canonical_mapping("serve", "keep_alive", OllamaEnvTransform::String)
            }
            Self::OllamaMaxLoadedModels => {
                Self::canonical_mapping("serve", "max_loaded_models", OllamaEnvTransform::Integer)
            }
            Self::OllamaKvCacheType => {
                Self::canonical_mapping("engine", "kv_cache_type", OllamaEnvTransform::String)
            }
            Self::OllamaFlashAttention => OllamaEnvMapping::NotApplicable {
                reason: "N/A: fused attention is always on",
            },
            Self::OllamaSchedSpread => {
                Self::canonical_mapping("placement", "sched_spread", OllamaEnvTransform::Bool)
            }
            Self::OllamaGpuOverhead => {
                Self::canonical_mapping("memory", "host_reserve_bytes", OllamaEnvTransform::Integer)
            }
            Self::OllamaLoadTimeout => {
                Self::canonical_mapping("serve", "load_timeout", OllamaEnvTransform::String)
            }
            Self::OllamaNoprune => {
                Self::canonical_mapping("hub", "noprune", OllamaEnvTransform::Bool)
            }
            Self::OllamaMaxTransferStreams => {
                Self::canonical_mapping("hub", "max_transfer_streams", OllamaEnvTransform::Integer)
            }
            Self::OllamaDebug => {
                Self::canonical_mapping("serve.logging", "level", OllamaEnvTransform::DebugLogLevel)
            }
            Self::OllamaDebugLogRequests => Self::canonical_mapping(
                "serve.logging",
                "inference_requests",
                OllamaEnvTransform::Bool,
            ),
            Self::OllamaVulkan => {
                Self::canonical_mapping("backends.local", "vulkan", OllamaEnvTransform::Bool)
            }
            Self::OllamaIgpuEnable => {
                Self::canonical_mapping("backends.local", "igpu_enable", OllamaEnvTransform::Bool)
            }
            Self::OllamaLlmLibrary => Self::canonical_mapping(
                "backends.local",
                "device_library",
                OllamaEnvTransform::String,
            ),
            Self::OllamaAuth => {
                Self::canonical_mapping("serve", "require_auth", OllamaEnvTransform::Bool)
            }
            Self::OllamaRemotes => Self::canonical_mapping(
                "routing",
                "remotes",
                OllamaEnvTransform::CommaSeparatedList,
            ),
            Self::OllamaNoCloud => {
                Self::canonical_mapping("routing", "no_cloud", OllamaEnvTransform::Bool)
            }
            Self::OllamaCreateRemote => {
                Self::canonical_mapping("serve", "create_remote", OllamaEnvTransform::Bool)
            }
            Self::OllamaNohistory | Self::OllamaEditor | Self::OllamaGoTemplate => {
                OllamaEnvMapping::NotApplicable {
                    reason: "N/A: CLI conveniences and template-engine choice",
                }
            }
        }
    }
}

/// Record of a single `OLLAMA_*` variable translated into `agent.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaEnvAppliedEntry {
    /// Matched `OLLAMA_*` variable.
    pub var: OllamaEnvVar,
    /// Raw environment variable value.
    pub raw_value: String,
    /// Dotted TOML section (`""` for root).
    pub section: &'static str,
    /// Primary key written under `section`.
    pub key: &'static str,
    /// Secondary key written under `section` (if any, e.g. `port`).
    pub secondary_key: Option<&'static str>,
}

/// Record of an `OLLAMA_*` variable present in the environment that is explicitly N/A.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaEnvSkippedEntry {
    /// Matched `OLLAMA_*` variable.
    pub var: OllamaEnvVar,
    /// Raw environment variable value.
    pub raw_value: String,
    /// Architectural reason why this variable is not imported.
    pub reason: &'static str,
}

/// Result of running an `OLLAMA_*` environment import against an existing `agent.toml` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaEnvImportReport {
    /// Original `agent.toml` text before import.
    pub before_toml: String,
    /// Updated `agent.toml` text after applying all canonical `OLLAMA_*` mappings.
    pub after_toml: String,
    /// Unified diff between `before_toml` and `after_toml`.
    pub unified_diff: String,
    /// Variables that were translated into `after_toml`.
    pub applied: Vec<OllamaEnvAppliedEntry>,
    /// Variables that were skipped because they are `NotApplicable`.
    pub skipped: Vec<OllamaEnvSkippedEntry>,
}

fn parse_bool_env(var_name: &str, raw: &str) -> Result<bool, ConfigError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(ConfigError::InvalidValue {
            key: var_name.to_owned(),
            value: other.to_owned(),
            expected: "boolean ('1'/'0'/'true'/'false')".to_owned(),
        }),
    }
}

fn parse_int_env(var: OllamaEnvVar, raw: &str) -> Result<i64, ConfigError> {
    let trimmed = raw.trim();
    match trimmed.parse::<i64>() {
        Ok(val) => return Ok(val),
        Err(err) => {
            tracing::trace!(error = %err, var = var.env_name(), "value is not a plain i64; checking byte-size syntax");
        }
    }
    if var == OllamaEnvVar::OllamaGpuOverhead {
        match trimmed.parse::<crate::memory::ByteSize>() {
            Ok(bytes) => match i64::try_from(bytes.0) {
                Ok(val) => return Ok(val),
                Err(err) => {
                    tracing::debug!(error = %err, "ByteSize exceeds i64::MAX");
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "failed to parse OLLAMA_GPU_OVERHEAD as ByteSize");
            }
        }
    }
    Err(ConfigError::InvalidValue {
        key: var.env_name().to_owned(),
        value: trimmed.to_owned(),
        expected: "integer value".to_owned(),
    })
}

/// Default Ollama port when `OLLAMA_HOST` omits a `:port` suffix.
pub const DEFAULT_OLLAMA_IMPORT_PORT: i64 = 11434;

fn parse_host_port_env(raw: &str) -> Result<(String, i64), ConfigError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: OllamaEnvVar::OllamaHost.env_name().to_owned(),
            value: String::new(),
            expected: "non-empty host[:port]".to_owned(),
        });
    }
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let without_path = without_scheme
        .split('/')
        .next()
        .unwrap_or(without_scheme)
        .trim();

    if let Some(port_str) = without_path.strip_prefix(':') {
        let port = parse_port(port_str)?;
        return Ok(("127.0.0.1".to_owned(), port));
    }

    if let Some(rest) = without_path.strip_prefix('[')
        && let Some((ipv6_host, after_bracket)) = rest.split_once(']')
    {
        let port = if let Some(port_str) = after_bracket.strip_prefix(':') {
            parse_port(port_str)?
        } else if after_bracket.is_empty() {
            DEFAULT_OLLAMA_IMPORT_PORT
        } else {
            return Err(ConfigError::InvalidValue {
                key: OllamaEnvVar::OllamaHost.env_name().to_owned(),
                value: trimmed.to_owned(),
                expected: "valid IPv6 [host]:port".to_owned(),
            });
        };
        return Ok((ipv6_host.to_owned(), port));
    }

    if let Some((host_part, port_part)) = without_path.rsplit_once(':')
        && !host_part.contains(':')
    {
        let port = parse_port(port_part)?;
        let host = if host_part.trim().is_empty() {
            "127.0.0.1".to_owned()
        } else {
            host_part.trim().to_owned()
        };
        return Ok((host, port));
    }

    Ok((without_path.to_owned(), DEFAULT_OLLAMA_IMPORT_PORT))
}

fn parse_port(port_str: &str) -> Result<i64, ConfigError> {
    let port: u16 = port_str
        .trim()
        .parse()
        .map_err(|err| ConfigError::InvalidValue {
            key: OllamaEnvVar::OllamaHost.env_name().to_owned(),
            value: port_str.to_owned(),
            expected: format!("valid TCP port (1..=65535): {err}"),
        })?;
    if port == 0 {
        return Err(ConfigError::InvalidValue {
            key: OllamaEnvVar::OllamaHost.env_name().to_owned(),
            value: port_str.to_owned(),
            expected: "port between 1 and 65535".to_owned(),
        });
    }
    Ok(i64::from(port))
}

fn parse_debug_level_env(raw: &str) -> Result<String, ConfigError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" | "debug" => Ok("debug".to_owned()),
        "2" | "trace" => Ok("trace".to_owned()),
        "0" | "false" | "no" | "off" | "info" => Ok("info".to_owned()),
        "warn" | "warning" => Ok("warn".to_owned()),
        "error" => Ok("error".to_owned()),
        other => Err(ConfigError::InvalidValue {
            key: OllamaEnvVar::OllamaDebug.env_name().to_owned(),
            value: other.to_owned(),
            expected:
                "supported OLLAMA_DEBUG level ('0'/'1'/'2'/'debug'/'trace'/'info'/'warn'/'error')"
                    .to_owned(),
        }),
    }
}

fn ensure_section_table<'a>(
    root: &'a mut toml::Table,
    section: &'static str,
) -> Result<&'a mut toml::Table, ConfigError> {
    if section.is_empty() {
        return Ok(root);
    }
    let mut current = root;
    for segment in section.split('.') {
        let entry = current
            .entry(segment.to_owned())
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        current = entry
            .as_table_mut()
            .ok_or_else(|| ConfigError::InvalidValue {
                key: section.to_owned(),
                value: segment.to_owned(),
                expected: "TOML table section".to_owned(),
            })?;
    }
    Ok(current)
}

fn apply_ollama_env_transform(
    var: OllamaEnvVar,
    raw_value: &str,
    key: &'static str,
    secondary_key: Option<&'static str>,
    transform: OllamaEnvTransform,
    target_table: &mut toml::Table,
) -> Result<(), ConfigError> {
    match transform {
        OllamaEnvTransform::HostPort => {
            let (host, port) = parse_host_port_env(raw_value)?;
            target_table.insert(key.to_owned(), toml::Value::String(host));
            if let Some(sec_key) = secondary_key {
                target_table.insert(sec_key.to_owned(), toml::Value::Integer(port));
            }
        }
        OllamaEnvTransform::CommaSeparatedList => {
            let items: Vec<toml::Value> = raw_value
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| toml::Value::String(s.to_owned()))
                .collect();
            target_table.insert(key.to_owned(), toml::Value::Array(items));
        }
        OllamaEnvTransform::String => {
            target_table.insert(key.to_owned(), toml::Value::String(raw_value.to_owned()));
        }
        OllamaEnvTransform::Integer => {
            let int_val = parse_int_env(var, raw_value)?;
            target_table.insert(key.to_owned(), toml::Value::Integer(int_val));
        }
        OllamaEnvTransform::Bool => {
            let bool_val = parse_bool_env(var.env_name(), raw_value)?;
            target_table.insert(key.to_owned(), toml::Value::Boolean(bool_val));
        }
        OllamaEnvTransform::DebugLogLevel => {
            let level = parse_debug_level_env(raw_value)?;
            target_table.insert(key.to_owned(), toml::Value::String(level));
        }
    }
    Ok(())
}

/// Translates `OLLAMA_*` environment variables from `env_vars` into canonical `agent.toml` keys
/// on top of `base_toml`, returning the updated TOML text and a unified diff.
///
/// # Errors
/// Returns [`ConfigError`] if `base_toml` is not valid TOML or if any `OLLAMA_*` variable contains
/// an invalid value for its target type.
pub fn import_ollama_env_from_map<I, K, V>(
    base_toml: &str,
    env_vars: I,
) -> Result<OllamaEnvImportReport, ConfigError>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
{
    let mut table: toml::Table = if base_toml.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(base_toml).map_err(|err| ConfigError::TomlParse {
            file: Some("agent.toml".to_owned()),
            message: err.to_string(),
        })?
    };

    let mut ordered_env: BTreeMap<OllamaEnvVar, String> = BTreeMap::new();
    for (k, v) in env_vars {
        if let Some(var) = OllamaEnvVar::from_env_name(k.as_ref()) {
            let val = v.as_ref().trim();
            if !val.is_empty() {
                ordered_env.insert(var, val.to_owned());
            }
        }
    }

    let mut applied = Vec::new();
    let mut skipped = Vec::new();

    for (var, raw_value) in ordered_env {
        match var.mapping() {
            OllamaEnvMapping::NotApplicable { reason } => {
                skipped.push(OllamaEnvSkippedEntry {
                    var,
                    raw_value,
                    reason,
                });
            }
            OllamaEnvMapping::CanonicalKey {
                section,
                key,
                secondary_key,
                transform,
            } => {
                let target_table = ensure_section_table(&mut table, section)?;
                apply_ollama_env_transform(
                    var,
                    &raw_value,
                    key,
                    secondary_key,
                    transform,
                    target_table,
                )?;
                applied.push(OllamaEnvAppliedEntry {
                    var,
                    raw_value,
                    section,
                    key,
                    secondary_key,
                });
            }
        }
    }

    let after_toml = if applied.is_empty() {
        base_toml.to_owned()
    } else {
        toml::to_string_pretty(&table).map_err(|err| ConfigError::TomlSerialize {
            message: err.to_string(),
        })?
    };

    let unified_diff = compute_unified_diff("agent.toml", base_toml, &after_toml);

    Ok(OllamaEnvImportReport {
        before_toml: base_toml.to_owned(),
        after_toml,
        unified_diff,
        applied,
        skipped,
    })
}

/// Imports `OLLAMA_*` variables from `env_vars` into the user layer of `loader`, writing
/// atomically when `apply` is `true` and at least one canonical key changed.
///
/// # Errors
/// Returns [`ConfigError`] if reading the existing user layer, parsing/translating `OLLAMA_*`
/// variables, or writing the updated user layer fails.
pub fn import_ollama_env_into_loader<I, K, V>(
    loader: &ConfigLoader,
    env_vars: I,
    apply: bool,
) -> Result<OllamaEnvImportReport, ConfigError>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
{
    let existing_text = match loader.store().read(ConfigLayer::User)? {
        Some(doc) => doc.text,
        None => String::new(),
    };
    let report = import_ollama_env_from_map(&existing_text, env_vars)?;
    if apply && !report.applied.is_empty() && report.after_toml != report.before_toml {
        loader
            .store()
            .write_atomic(ConfigLayer::User, &report.after_toml)?;
    }
    Ok(report)
}

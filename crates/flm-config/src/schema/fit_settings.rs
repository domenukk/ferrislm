#![forbid(unsafe_code)]
//! Single-canonical `FitPlanner` environment variable keys, CLI flag names, and resolved settings (`L181.A`).

use std::{path::PathBuf, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{
    error::ConfigError,
    memory::{ByteSize, KEY_HOST_RESERVE_BYTES, KEY_MAX_TOTAL_BYTES, MemoryCoexistenceMode},
    schema::FlmConfig,
};

/// Single canonical environment variable overriding `[backends.local].max_context` (`L181.A`).
pub const ENV_FIT_MAX_CONTEXT: &str = "FLM_MAX_CONTEXT";
/// Single canonical environment variable overriding prefill chunk / batch size (`L181.A`).
pub const ENV_FIT_BATCH_SIZE: &str = "FLM_BATCH_SIZE";
/// Single canonical environment variable overriding `[memory].max_total_bytes` (`L181.A`).
pub const ENV_FIT_MAX_RAM: &str = "FLM_MAX_RAM";
/// Single canonical environment variable overriding `[memory].host_reserve_bytes` (`L181.A`).
pub const ENV_FIT_LEAVE_FREE_RAM: &str = "FLM_LEAVE_FREE_RAM";
/// Single canonical environment variable overriding `[memory].mode` (`L181.A`).
pub const ENV_FIT_MEMORY_MODE: &str = "FLM_MEMORY_MODE";
/// Single canonical environment variable overriding `[speculative].draft_model` (`L181.A`).
pub const ENV_FIT_MODEL_DRAFT: &str = "FLM_MODEL_DRAFT";

/// Single canonical CLI flag overriding `[backends.local].max_context` (`L181.A`).
pub const FLAG_FIT_CTX_SIZE: &str = "--ctx-size";
/// `=`-prefixed form of [`FLAG_FIT_CTX_SIZE`].
pub const FLAG_FIT_CTX_SIZE_EQ: &str = "--ctx-size=";
/// Single canonical CLI flag overriding prefill chunk / batch size (`L181.A`).
pub const FLAG_FIT_BATCH_SIZE: &str = "--batch-size";
/// `=`-prefixed form of [`FLAG_FIT_BATCH_SIZE`].
pub const FLAG_FIT_BATCH_SIZE_EQ: &str = "--batch-size=";
/// Single canonical CLI flag overriding `[memory].max_total_bytes` (`L181.A`).
pub const FLAG_FIT_MAX_RAM: &str = "--max-ram";
/// `=`-prefixed form of [`FLAG_FIT_MAX_RAM`].
pub const FLAG_FIT_MAX_RAM_EQ: &str = "--max-ram=";
/// Single canonical CLI flag overriding `[memory].host_reserve_bytes` (`L181.A`).
pub const FLAG_FIT_LEAVE_FREE_RAM: &str = "--leave-free-ram";
/// `=`-prefixed form of [`FLAG_FIT_LEAVE_FREE_RAM`].
pub const FLAG_FIT_LEAVE_FREE_RAM_EQ: &str = "--leave-free-ram=";
/// Single canonical CLI flag overriding `[memory].mode` (`L181.A`).
pub const FLAG_FIT_MEMORY_MODE: &str = "--memory-mode";
/// `=`-prefixed form of [`FLAG_FIT_MEMORY_MODE`].
pub const FLAG_FIT_MEMORY_MODE_EQ: &str = "--memory-mode=";
/// Single canonical CLI flag overriding `[speculative].draft_model` (`L181.A`).
pub const FLAG_FIT_MODEL_DRAFT: &str = "--model-draft";
/// `=`-prefixed form of [`FLAG_FIT_MODEL_DRAFT`].
pub const FLAG_FIT_MODEL_DRAFT_EQ: &str = "--model-draft=";

/// Resolved single-canonical `FitPlanner` settings reconciled with [`FlmConfig`] (`L181.A`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalFitSettings {
    /// Target context length in tokens (`[backends.local].max_context`).
    pub max_context: Option<usize>,
    /// Target prefill chunk / batch size in tokens.
    pub batch_size: Option<usize>,
    /// Maximum total memory budget (`[memory].max_total_bytes`).
    pub max_total_bytes: Option<ByteSize>,
    /// Host RAM safety reserve (`[memory].host_reserve_bytes`).
    pub host_reserve_bytes: Option<ByteSize>,
    /// Memory coexistence policy (`[memory].mode`).
    pub mode: MemoryCoexistenceMode,
    /// Optional speculative companion draft model path (`[speculative].draft_model`).
    pub draft_model: Option<PathBuf>,
}

impl CanonicalFitSettings {
    /// Resolves canonical fit settings by layering explicit CLI/env overrides onto `config`.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `raw_max_ram` or `raw_leave_free_ram` is non-empty
    /// and cannot be parsed as a valid [`ByteSize`].
    pub fn resolve(
        config: &FlmConfig,
        explicit_context: Option<usize>,
        explicit_batch: Option<usize>,
        raw_max_ram: Option<&str>,
        raw_leave_free_ram: Option<&str>,
        explicit_mode: Option<MemoryCoexistenceMode>,
        explicit_draft_model: Option<&std::path::Path>,
    ) -> Result<Self, ConfigError> {
        let max_total_bytes =
            match raw_max_ram.map(str::trim).filter(|s| !s.is_empty()) {
                Some(raw) => Some(ByteSize::from_str(raw).map_err(|_err| {
                    ConfigError::InvalidValue {
                        key: KEY_MAX_TOTAL_BYTES.to_owned(),
                        value: raw.to_owned(),
                        expected: "a valid byte size such as '8GiB', '512MiB', or integer bytes"
                            .to_owned(),
                    }
                })?),
                None => config.memory.max_total_bytes,
            };
        let host_reserve_bytes =
            match raw_leave_free_ram.map(str::trim).filter(|s| !s.is_empty()) {
                Some(raw) => Some(ByteSize::from_str(raw).map_err(|_err| {
                    ConfigError::InvalidValue {
                        key: KEY_HOST_RESERVE_BYTES.to_owned(),
                        value: raw.to_owned(),
                        expected: "a valid byte size such as '2GiB', '512MiB', or integer bytes"
                            .to_owned(),
                    }
                })?),
                None => config.memory.host_reserve_bytes,
            };
        let draft_model = explicit_draft_model.map(PathBuf::from).or_else(|| {
            config
                .speculative
                .draft_model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        });
        Ok(Self {
            max_context: explicit_context.or(config.backends.local.max_context),
            batch_size: explicit_batch,
            max_total_bytes,
            host_reserve_bytes,
            mode: explicit_mode.unwrap_or_else(|| config.memory.effective_mode()),
            draft_model,
        })
    }
}

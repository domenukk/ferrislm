//! Strongly-typed `[engine]` KV cache precision and sparse paging schema (`Track L197.B-2`).

#![forbid(unsafe_code)]

use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// Minimum allowed explicit `page_tokens` override (`16`, must be a power of two).
pub const MIN_CONFIG_SPARSE_KV_PAGE_TOKENS: usize = 16;

/// Default local recent attention window always attended densely (`1,024` tokens).
pub const DEFAULT_CONFIG_SPARSE_KV_RECENT_WINDOW: usize = 1_024;

/// Default pinned prefix anchor token count always attended densely (`128` tokens).
pub const DEFAULT_CONFIG_SPARSE_KV_ANCHOR_TOKENS: usize = 128;

/// Canonical lowercase string for [`KvCacheTypeConfig::F32`].
pub const STR_KV_TYPE_F32: &str = "f32";
/// Canonical lowercase string for [`KvCacheTypeConfig::Bf16`].
pub const STR_KV_TYPE_BF16: &str = "bf16";
/// Canonical lowercase string for [`KvCacheTypeConfig::Fp8E4m3`].
pub const STR_KV_TYPE_FP8_E4M3: &str = "fp8_e4m3";
/// Canonical lowercase string for [`KvCacheTypeConfig::WhtKv4`].
pub const STR_KV_TYPE_WHT_KV4: &str = "wht_kv4";

/// Canonical lowercase string for disabled sparse KV / centroid mode.
pub const STR_CONFIG_SPARSE_DISABLED: &str = "disabled";
/// Canonical lowercase string for automatic sparse KV mode.
pub const STR_CONFIG_SPARSE_AUTO: &str = "auto";
/// Canonical lowercase string for explicit `WHT-2bit` Top-K sparse KV mode.
pub const STR_CONFIG_SPARSE_WHT_SKETCH_TOPK: &str = "wht_sketch_topk";
/// Canonical lowercase string for enabled centroid compensation.
pub const STR_CONFIG_CENTROID_ENABLED: &str = "enabled";

/// Strongly-typed `[engine] kv_cache_type` precision override (`Track L197.B-2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheTypeConfig {
    /// 32-bit single-precision float (`4 B/elem`).
    F32,
    /// 16-bit brain floating point (`2 B/elem`).
    Bf16,
    /// 8-bit E4M3 floating point (`1 B/elem`).
    Fp8E4m3,
    /// Orthogonal Walsh-Hadamard rotated 4-bit Gaussian Lloyd-Max (`36 B / 64 elems`).
    WhtKv4,
}

impl KvCacheTypeConfig {
    /// Returns the canonical lowercase identifier for this KV cache precision.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => STR_KV_TYPE_F32,
            Self::Bf16 => STR_KV_TYPE_BF16,
            Self::Fp8E4m3 => STR_KV_TYPE_FP8_E4M3,
            Self::WhtKv4 => STR_KV_TYPE_WHT_KV4,
        }
    }

    /// Parses a [`KvCacheTypeConfig`] from its canonical string form, failing loudly on unknown values.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidValue`] if `raw` is not one of the four canonical formats.
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case(STR_KV_TYPE_F32) {
            Ok(Self::F32)
        } else if trimmed.eq_ignore_ascii_case(STR_KV_TYPE_BF16) {
            Ok(Self::Bf16)
        } else if trimmed.eq_ignore_ascii_case(STR_KV_TYPE_FP8_E4M3) {
            Ok(Self::Fp8E4m3)
        } else if trimmed.eq_ignore_ascii_case(STR_KV_TYPE_WHT_KV4) {
            Ok(Self::WhtKv4)
        } else {
            Err(ConfigError::InvalidValue {
                key: "engine.kv_cache_type".to_owned(),
                value: raw.to_owned(),
                expected: format!(
                    "one of '{STR_KV_TYPE_F32}', '{STR_KV_TYPE_BF16}', '{STR_KV_TYPE_FP8_E4M3}', '{STR_KV_TYPE_WHT_KV4}'"
                ),
            })
        }
    }
}

impl std::fmt::Display for KvCacheTypeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KvCacheTypeConfig {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Sparse KV page-selection operating mode in `agent.toml` (`[engine.sparse_kv]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseKvModeConfig {
    /// Sparse page selection disabled; attend densely.
    #[default]
    Disabled,
    /// Automatically enable `WHT-2bit` Top-K paging once `far_pages > top_k_pages`.
    Auto,
    /// Explicit training-free `WHT-2bit` page-sketch Top-K sparse paging.
    WhtSketchTopk,
}

impl SparseKvModeConfig {
    /// Returns the canonical lowercase identifier for this sparse KV mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => STR_CONFIG_SPARSE_DISABLED,
            Self::Auto => STR_CONFIG_SPARSE_AUTO,
            Self::WhtSketchTopk => STR_CONFIG_SPARSE_WHT_SKETCH_TOPK,
        }
    }
}

/// Unselected far-page centroid compensation mode in `agent.toml` (`[engine.sparse_kv]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseCentroidModeConfig {
    /// Omit unselected far pages from attention.
    #[default]
    Disabled,
    /// Fold `+ ln(page_len)`-weighted `bf16` rotated centroids for unselected far pages.
    Enabled,
}

impl SparseCentroidModeConfig {
    /// Returns the canonical lowercase identifier for this centroid mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => STR_CONFIG_SPARSE_DISABLED,
            Self::Enabled => STR_CONFIG_CENTROID_ENABLED,
        }
    }
}

const fn default_recent_window() -> usize {
    DEFAULT_CONFIG_SPARSE_KV_RECENT_WINDOW
}

const fn default_anchor_tokens() -> usize {
    DEFAULT_CONFIG_SPARSE_KV_ANCHOR_TOKENS
}

/// `[engine.sparse_kv]` configuration table (`Track L197.B-2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparseKvConfig {
    /// Operating mode controlling whether sparse page selection is enabled.
    #[serde(default)]
    pub mode: SparseKvModeConfig,
    /// Optional explicit page size in tokens (must be a power of two `>= 16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_tokens: Option<usize>,
    /// Optional explicit number of far pages selected per decode step (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k_pages: Option<usize>,
    /// Number of trailing recent tokens always attended densely.
    #[serde(default = "default_recent_window")]
    pub recent_window: usize,
    /// Number of leading prefix anchor tokens always attended densely.
    #[serde(default = "default_anchor_tokens")]
    pub anchor_tokens: usize,
    /// Whether unselected far pages contribute `+ ln(page_len)`-weighted `bf16` centroids.
    #[serde(default)]
    pub centroids: SparseCentroidModeConfig,
    /// Optional byte budget cap for the hot KV working set (`> 0` when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hot_budget_bytes: Option<u64>,
}

impl Default for SparseKvConfig {
    fn default() -> Self {
        Self {
            mode: SparseKvModeConfig::Disabled,
            page_tokens: None,
            top_k_pages: None,
            recent_window: DEFAULT_CONFIG_SPARSE_KV_RECENT_WINDOW,
            anchor_tokens: DEFAULT_CONFIG_SPARSE_KV_ANCHOR_TOKENS,
            centroids: SparseCentroidModeConfig::Disabled,
            hot_budget_bytes: None,
        }
    }
}

impl SparseKvConfig {
    /// Returns `true` when `self` matches [`Self::default`].
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Validates explicit overrides in `[engine.sparse_kv]`, failing loudly on invalid values.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidValue`] if `page_tokens` is not a power of two `>= 16`,
    /// `top_k_pages` is `Some(0)`, or `hot_budget_bytes` is `Some(0)`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if let Some(page) = self.page_tokens
            && (page < MIN_CONFIG_SPARSE_KV_PAGE_TOKENS || !page.is_power_of_two())
        {
            return Err(ConfigError::InvalidValue {
                key: "engine.sparse_kv.page_tokens".to_owned(),
                value: page.to_string(),
                expected: format!("a power of two >= {MIN_CONFIG_SPARSE_KV_PAGE_TOKENS}"),
            });
        }
        if self.top_k_pages == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: "engine.sparse_kv.top_k_pages".to_owned(),
                value: "0".to_owned(),
                expected: "a non-zero integer >= 1".to_owned(),
            });
        }
        if self.hot_budget_bytes == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: "engine.sparse_kv.hot_budget_bytes".to_owned(),
                value: "0".to_owned(),
                expected: "a non-zero byte count > 0".to_owned(),
            });
        }
        Ok(())
    }
}

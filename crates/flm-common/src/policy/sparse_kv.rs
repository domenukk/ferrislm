//! Sparse page-sketch and rotated Gaussian KV cache policy (`docs/design/numerics_and_quant.md` §6.12, `Track L197`).
//!
//! Defines sizing constants, mode enums, validation rules, and exact word/byte calculators
//! shared across `WHT-KV4` (`9` `u32` words per `64` elements) and `WHT-2bit` page sketches
//! (`9` `u32` words per `128` elements, `5` `u32` words for a `64`-element tail sub-block).

#![forbid(unsafe_code)]

use core::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Bytes per `u32` packed word (`4`).
pub const WHT_WORD_BYTES: usize = 4;

/// Bytes per `bf16` element (`2`).
pub const WHT_BF16_ELEM_BYTES: usize = 2;

/// Elements per `WHT-KV4` quantization sub-block (`32`).
pub const WHT_KV4_SUBBLOCK_ELEMS: usize = 32;

/// Elements per `WHT-KV4` superblock (`64` = `2 × 32`-element sub-blocks).
pub const WHT_KV4_SUPERBLOCK_ELEMS: usize = 64;

/// Packed `u32` nibble words per `32`-element `WHT-KV4` sub-block (`4`, `8` nibbles/word).
pub const WHT_KV4_WORDS_PER_SUBBLOCK: usize = 4;

/// Packed `u32` words per `64`-element `WHT-KV4` superblock (`9` = `1` `bf16x2` scale word + `8` nibble words = `36 B`).
pub const WHT_KV4_WORDS_PER_SUPERBLOCK: usize = 9;

/// Packed bytes per `64`-element `WHT-KV4` superblock (`36` = `0.5625 B/elem`).
pub const WHT_KV4_BYTES_PER_SUPERBLOCK: usize = WHT_KV4_WORDS_PER_SUPERBLOCK * WHT_WORD_BYTES;

/// Elements per `WHT-2bit` sketch sub-block (`64`).
pub const WHT_SKETCH_SUBBLOCK_ELEMS: usize = 64;

/// Elements per `WHT-2bit` sketch superblock (`128` = `2 × 64`-element sub-blocks).
pub const WHT_SKETCH_SUPERBLOCK_ELEMS: usize = 128;

/// Bit shift corresponding to [`WHT_SKETCH_SUPERBLOCK_ELEMS`] (`128 == 1 << 7`).
const WHT_SKETCH_SUPERBLOCK_SHIFT: u32 = 7;

/// Packed `u32` 2-bit code words per `64`-element sketch sub-block (`4`, `16` codes/word).
pub const WHT_SKETCH_WORDS_PER_SUBBLOCK: usize = 4;

/// Packed `u32` words for a single trailing `64`-element sketch sub-block (`5` = `1` scale word + `4` code words).
pub const WHT_SKETCH_HALF_SUPERBLOCK_WORDS: usize = 1 + WHT_SKETCH_WORDS_PER_SUBBLOCK;

/// Packed `u32` words per `128`-element `WHT-2bit` sketch superblock (`9` = `1` `bf16x2` scale word + `8` code words = `36 B`).
pub const WHT_SKETCH_WORDS_PER_SUPERBLOCK: usize = 9;

/// Packed bytes per `128`-element `WHT-2bit` sketch superblock (`36` = `0.28125 B/elem`).
pub const WHT_SKETCH_BYTES_PER_SUPERBLOCK: usize = WHT_SKETCH_WORDS_PER_SUPERBLOCK * WHT_WORD_BYTES;

/// Minimum allowed explicit `page_tokens` override (`16`, must be a power of two).
pub const MIN_SPARSE_KV_PAGE_TOKENS: usize = 16;

/// Default sparse page length for sequence lengths `<= 262,144` (`64` tokens/page).
pub const DEFAULT_SPARSE_KV_PAGE_TOKENS_SHORT: usize = 64;

/// Default sparse page length for sequence lengths `> 262,144` (`128` tokens/page).
pub const DEFAULT_SPARSE_KV_PAGE_TOKENS_LONG: usize = 128;

/// Sequence length threshold above which default page length switches from `64` to `128` (`262,144` tokens).
pub const SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS: usize = 262_144;

/// Default selected far-page count at `page_tokens = 64` (`128` pages = `8,192` sharp far tokens).
pub const DEFAULT_SPARSE_KV_TOP_K_PAGES_SHORT: usize = 128;

/// Default selected far-page count at `page_tokens = 128` (`64` pages = `8,192` sharp far tokens).
pub const DEFAULT_SPARSE_KV_TOP_K_PAGES_LONG: usize = 64;

/// Default sharp far-token budget preserved across short and long page regimes (`8,192` tokens).
pub const DEFAULT_SPARSE_KV_SHARP_FAR_TOKENS: usize =
    DEFAULT_SPARSE_KV_PAGE_TOKENS_SHORT * DEFAULT_SPARSE_KV_TOP_K_PAGES_SHORT;

/// Default local recent attention window always attended at full resolution (`1,024` tokens).
pub const DEFAULT_SPARSE_KV_RECENT_WINDOW: usize = 1_024;

/// Default pinned prefix anchor token count always attended at full resolution (`128` tokens).
pub const DEFAULT_SPARSE_KV_ANCHOR_TOKENS: usize = 128;

/// Canonical string token for [`SparseKvMode::Disabled`] and [`SparseCentroidMode::Disabled`].
pub const STR_SPARSE_KV_DISABLED: &str = "disabled";

/// Canonical string token for [`SparseKvMode::Auto`].
pub const STR_SPARSE_KV_AUTO: &str = "auto";

/// Canonical string token for [`SparseKvMode::WhtSketchTopK`].
pub const STR_SPARSE_KV_WHT_SKETCH_TOPK: &str = "wht_sketch_topk";

/// Canonical string token for [`SparseCentroidMode::Enabled`].
pub const STR_SPARSE_CENTROID_ENABLED: &str = "enabled";

/// Canonical string token for [`super::KvPrecision::F32`].
pub const STR_KV_PRECISION_F32: &str = "f32";

/// Canonical string token for [`super::KvPrecision::Bf16`].
pub const STR_KV_PRECISION_BF16: &str = "bf16";

/// Canonical string token for [`super::KvPrecision::Fp8E4m3`].
pub const STR_KV_PRECISION_FP8_E4M3: &str = "fp8_e4m3";

/// Canonical string token for [`super::KvPrecision::WhtKv4`].
pub const STR_KV_PRECISION_WHT_KV4: &str = "wht_kv4";

/// Elements packed per `u32` word in [`super::KvPrecision::Bf16`].
const KV_BF16_ELEMS_PER_WORD: usize = 2;

/// Elements packed per `u32` word in [`super::KvPrecision::Fp8E4m3`].
const KV_FP8_ELEMS_PER_WORD: usize = 4;

impl super::KvPrecision {
    /// Returns the canonical lowercase string identifier for this KV cache precision.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => STR_KV_PRECISION_F32,
            Self::Bf16 => STR_KV_PRECISION_BF16,
            Self::Fp8E4m3 => STR_KV_PRECISION_FP8_E4M3,
            Self::WhtKv4 => STR_KV_PRECISION_WHT_KV4,
        }
    }

    /// Parses a [`super::KvPrecision`] from its canonical string form, failing loudly on unknown values.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `raw` does not match `'f32'`, `'bf16'`, `'fp8_e4m3'`, or `'wht_kv4'`.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case(STR_KV_PRECISION_F32) {
            Ok(Self::F32)
        } else if trimmed.eq_ignore_ascii_case(STR_KV_PRECISION_BF16) {
            Ok(Self::Bf16)
        } else if trimmed.eq_ignore_ascii_case(STR_KV_PRECISION_FP8_E4M3) {
            Ok(Self::Fp8E4m3)
        } else if trimmed.eq_ignore_ascii_case(STR_KV_PRECISION_WHT_KV4) {
            Ok(Self::WhtKv4)
        } else {
            Err(Error::Config(format!(
                "unknown KvPrecision '{raw}': expected one of '{STR_KV_PRECISION_F32}', '{STR_KV_PRECISION_BF16}', '{STR_KV_PRECISION_FP8_E4M3}', '{STR_KV_PRECISION_WHT_KV4}'"
            )))
        }
    }

    /// Computes the exact number of packed `u32` words needed to store `num_elements`.
    #[must_use]
    pub const fn words_for_elements(self, num_elements: usize) -> usize {
        match self {
            Self::F32 => num_elements,
            Self::Bf16 => num_elements.div_ceil(KV_BF16_ELEMS_PER_WORD),
            Self::Fp8E4m3 => num_elements.div_ceil(KV_FP8_ELEMS_PER_WORD),
            Self::WhtKv4 => wht_kv4_words_for_elements(num_elements),
        }
    }

    /// Computes the exact byte footprint required to store `num_elements`.
    #[must_use]
    pub const fn bytes_for_elements(self, num_elements: usize) -> usize {
        match self {
            Self::F32 => num_elements.saturating_mul(WHT_WORD_BYTES),
            Self::Bf16 => num_elements
                .div_ceil(KV_BF16_ELEMS_PER_WORD)
                .saturating_mul(WHT_WORD_BYTES),
            Self::Fp8E4m3 => num_elements
                .div_ceil(KV_FP8_ELEMS_PER_WORD)
                .saturating_mul(WHT_WORD_BYTES),
            Self::WhtKv4 => wht_kv4_bytes_for_elements(num_elements),
        }
    }
}

const _: () = assert!(
    DEFAULT_SPARSE_KV_PAGE_TOKENS_LONG * DEFAULT_SPARSE_KV_TOP_K_PAGES_LONG
        == DEFAULT_SPARSE_KV_SHARP_FAR_TOKENS
);
const _: () = assert!(WHT_KV4_BYTES_PER_SUPERBLOCK == 36);
const _: () = assert!(WHT_SKETCH_BYTES_PER_SUPERBLOCK == 36);

/// Sparse KV page-selection operating mode (`docs/design/numerics_and_quant.md` §6.12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SparseKvMode {
    /// Sparse page selection disabled; every visible token is attended densely.
    #[default]
    #[serde(rename = "disabled")]
    Disabled,
    /// Automatically activates `WHT-2bit` Top-K page selection once `far_pages > top_k_pages`.
    #[serde(rename = "auto")]
    Auto,
    /// Explicit training-free `WHT-2bit` page-sketch Top-K sparse paging.
    #[serde(rename = "wht_sketch_topk")]
    WhtSketchTopK,
}

impl SparseKvMode {
    /// Returns the canonical lowercase identifier for this mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => STR_SPARSE_KV_DISABLED,
            Self::Auto => STR_SPARSE_KV_AUTO,
            Self::WhtSketchTopK => STR_SPARSE_KV_WHT_SKETCH_TOPK,
        }
    }

    /// Parses a [`SparseKvMode`] from its canonical string form, failing loudly on unknown values.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `raw` does not match a known sparse KV mode.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case(STR_SPARSE_KV_DISABLED) {
            Ok(Self::Disabled)
        } else if trimmed.eq_ignore_ascii_case(STR_SPARSE_KV_AUTO) {
            Ok(Self::Auto)
        } else if trimmed.eq_ignore_ascii_case(STR_SPARSE_KV_WHT_SKETCH_TOPK) {
            Ok(Self::WhtSketchTopK)
        } else {
            Err(Error::Config(format!(
                "unknown SparseKvMode '{raw}': expected one of '{STR_SPARSE_KV_DISABLED}', '{STR_SPARSE_KV_AUTO}', '{STR_SPARSE_KV_WHT_SKETCH_TOPK}'"
            )))
        }
    }
}

impl fmt::Display for SparseKvMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SparseKvMode {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Unselected far-page centroid compensation mode (`docs/design/numerics_and_quant.md` §6.12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SparseCentroidMode {
    /// Unselected far pages are omitted from attention.
    #[default]
    #[serde(rename = "disabled")]
    Disabled,
    /// Unselected far pages contribute `bf16` rotated centroids weighted by `+ ln(page_len)`.
    #[serde(rename = "enabled")]
    Enabled,
}

impl SparseCentroidMode {
    /// Returns the canonical lowercase identifier for this centroid mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => STR_SPARSE_KV_DISABLED,
            Self::Enabled => STR_SPARSE_CENTROID_ENABLED,
        }
    }

    /// Parses a [`SparseCentroidMode`] from its canonical string form, failing loudly on unknown values.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `raw` does not match `'disabled'` or `'enabled'`.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case(STR_SPARSE_KV_DISABLED) {
            Ok(Self::Disabled)
        } else if trimmed.eq_ignore_ascii_case(STR_SPARSE_CENTROID_ENABLED) {
            Ok(Self::Enabled)
        } else {
            Err(Error::Config(format!(
                "unknown SparseCentroidMode '{raw}': expected '{STR_SPARSE_KV_DISABLED}' or '{STR_SPARSE_CENTROID_ENABLED}'"
            )))
        }
    }
}

impl fmt::Display for SparseCentroidMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SparseCentroidMode {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Runtime configuration for training-free `WHT-2bit` page-sketch sparse KV paging (`Track L197`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SparseKvPolicy {
    /// Operating mode controlling whether sparse page selection is enabled.
    pub mode: SparseKvMode,
    /// Optional explicit page size in tokens (must be a power of two `>= 16` when set).
    pub page_tokens: Option<usize>,
    /// Optional explicit number of far pages selected per decode step (must be `>= 1` when set).
    pub top_k_pages: Option<usize>,
    /// Number of trailing recent tokens always attended densely.
    pub recent_window: usize,
    /// Number of leading prefix anchor tokens always attended densely.
    pub anchor_tokens: usize,
    /// Whether unselected far pages contribute `+ ln(page_len)`-weighted `bf16` centroids.
    pub centroids: SparseCentroidMode,
    /// Optional byte budget cap for the hot KV working set (must be `> 0` when set).
    pub hot_budget_bytes: Option<u64>,
}

impl Default for SparseKvPolicy {
    fn default() -> Self {
        Self {
            mode: SparseKvMode::Disabled,
            page_tokens: None,
            top_k_pages: None,
            recent_window: DEFAULT_SPARSE_KV_RECENT_WINDOW,
            anchor_tokens: DEFAULT_SPARSE_KV_ANCHOR_TOKENS,
            centroids: SparseCentroidMode::Disabled,
            hot_budget_bytes: None,
        }
    }
}

impl SparseKvPolicy {
    /// Resolves the effective page length in tokens for `seq_len`.
    ///
    /// Returns `64` when `seq_len <= 262,144` and `128` above, unless overridden by an
    /// explicit power-of-two `page_tokens >= 16`.
    #[must_use]
    pub const fn effective_page_tokens(&self, seq_len: usize) -> usize {
        if let Some(explicit) = self.page_tokens
            && explicit >= MIN_SPARSE_KV_PAGE_TOKENS
            && explicit.is_power_of_two()
        {
            return explicit;
        }
        if seq_len <= SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS {
            DEFAULT_SPARSE_KV_PAGE_TOKENS_SHORT
        } else {
            DEFAULT_SPARSE_KV_PAGE_TOKENS_LONG
        }
    }

    /// Resolves the effective number of Top-K far pages for `seq_len`.
    ///
    /// Defaults to `128` at `page_tokens = 64` and `64` at `page_tokens = 128`, preserving
    /// `8,192` sharp far tokens unless explicitly overridden by `top_k_pages`.
    #[must_use]
    pub const fn effective_top_k_pages(&self, seq_len: usize) -> usize {
        if let Some(explicit) = self.top_k_pages {
            return explicit;
        }
        let page = self.effective_page_tokens(seq_len);
        let shift = page.trailing_zeros();
        let derived = DEFAULT_SPARSE_KV_SHARP_FAR_TOKENS.unbounded_shr(shift);
        if derived > 0 { derived } else { 1 }
    }

    /// Returns the number of far-region tokens between `[0..anchor_tokens)` and `[seq_len - recent_window..seq_len)`.
    #[must_use]
    pub const fn far_token_count(&self, seq_len: usize) -> usize {
        seq_len
            .saturating_sub(self.recent_window)
            .saturating_sub(self.anchor_tokens)
    }

    /// Returns the number of far pages covering the far region for `seq_len`.
    #[must_use]
    pub const fn far_pages(&self, seq_len: usize) -> usize {
        let far_tokens = self.far_token_count(seq_len);
        if far_tokens == 0 {
            return 0;
        }
        far_tokens.div_ceil(self.effective_page_tokens(seq_len))
    }

    /// Returns `true` when sparse page selection should run at `seq_len`.
    ///
    /// Returns `false` when [`SparseKvMode::Disabled`] or when `far_pages(seq_len) <= effective_top_k_pages(seq_len)`.
    #[must_use]
    pub const fn should_activate(&self, seq_len: usize) -> bool {
        if matches!(self.mode, SparseKvMode::Disabled) {
            return false;
        }
        let top_k = self.effective_top_k_pages(seq_len);
        top_k > 0 && self.far_pages(seq_len) > top_k
    }

    /// Validates explicit overrides in this policy, failing loudly on invalid parameters.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `page_tokens` is not a power of two `>= 16`, if
    /// `top_k_pages` is `Some(0)`, or if `hot_budget_bytes` is `Some(0)`.
    pub fn validate(&self) -> Result<()> {
        if let Some(page) = self.page_tokens
            && (page < MIN_SPARSE_KV_PAGE_TOKENS || !page.is_power_of_two())
        {
            return Err(Error::Config(format!(
                "SparseKvPolicy.page_tokens must be a power of two >= {MIN_SPARSE_KV_PAGE_TOKENS}, got {page}"
            )));
        }
        if self.top_k_pages == Some(0) {
            return Err(Error::Config(
                "SparseKvPolicy.top_k_pages must be >= 1 when specified".to_owned(),
            ));
        }
        if self.hot_budget_bytes == Some(0) {
            return Err(Error::Config(
                "SparseKvPolicy.hot_budget_bytes must be > 0 when specified".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Computes the exact number of packed `u32` words required to store `n` elements in `WHT-KV4`.
///
/// Each `64`-element superblock encodes `1` packed `bf16x2` scale word plus `8` nibble words (`9` words).
#[must_use]
pub const fn wht_kv4_words_for_elements(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    n.div_ceil(WHT_KV4_SUPERBLOCK_ELEMS) * WHT_KV4_WORDS_PER_SUPERBLOCK
}

/// Computes the exact byte footprint required to store `n` elements in `WHT-KV4` (`0.5625 B/elem` at multiples of `64`).
#[must_use]
pub const fn wht_kv4_bytes_for_elements(n: usize) -> usize {
    wht_kv4_words_for_elements(n) * WHT_WORD_BYTES
}

/// Computes the exact number of packed `u32` words required to store `n` elements in a `WHT-2bit` sketch.
///
/// Full `128`-element superblocks occupy `9` words (`1` `bf16x2` scale word + `8` code words = `36 B`).
/// A trailing sub-block of `1..=64` elements occupies `5` words (`1` scale word + `4` code words = `20 B`).
#[must_use]
pub const fn wht_sketch_2bit_words_for_elements(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let full_superblocks = n >> WHT_SKETCH_SUPERBLOCK_SHIFT;
    let rem = n & (WHT_SKETCH_SUPERBLOCK_ELEMS - 1);
    let tail_words = if rem == 0 {
        0
    } else if rem <= WHT_SKETCH_SUBBLOCK_ELEMS {
        WHT_SKETCH_HALF_SUPERBLOCK_WORDS
    } else {
        WHT_SKETCH_WORDS_PER_SUPERBLOCK
    };
    full_superblocks * WHT_SKETCH_WORDS_PER_SUPERBLOCK + tail_words
}

/// Computes the exact byte footprint required to store `n` elements in a `WHT-2bit` sketch (`0.28125 B/elem` at multiples of `128`).
#[must_use]
pub const fn wht_sketch_2bit_bytes_for_elements(n: usize) -> usize {
    wht_sketch_2bit_words_for_elements(n) * WHT_WORD_BYTES
}

/// Computes the exact split-precision `MLA` cache bytes per token per layer for `WHT-KV4` latent + `Bf16` RoPE.
///
/// Equals `wht_kv4_bytes_for_elements(kv_lora_rank) + qk_rope_head_dim * 2` (`416 B` for `512/64`).
#[must_use]
pub const fn mla_wht_kv4_bytes_per_token(kv_lora_rank: usize, qk_rope_head_dim: usize) -> usize {
    wht_kv4_bytes_for_elements(kv_lora_rank) + qk_rope_head_dim * WHT_BF16_ELEM_BYTES
}

impl From<flm_config::schema::KvCacheTypeConfig> for super::KvPrecision {
    fn from(value: flm_config::schema::KvCacheTypeConfig) -> Self {
        match value {
            flm_config::schema::KvCacheTypeConfig::F32 => Self::F32,
            flm_config::schema::KvCacheTypeConfig::Bf16 => Self::Bf16,
            flm_config::schema::KvCacheTypeConfig::Fp8E4m3 => Self::Fp8E4m3,
            flm_config::schema::KvCacheTypeConfig::WhtKv4 => Self::WhtKv4,
        }
    }
}

impl From<flm_config::schema::SparseKvModeConfig> for SparseKvMode {
    fn from(value: flm_config::schema::SparseKvModeConfig) -> Self {
        match value {
            flm_config::schema::SparseKvModeConfig::Disabled => Self::Disabled,
            flm_config::schema::SparseKvModeConfig::Auto => Self::Auto,
            flm_config::schema::SparseKvModeConfig::WhtSketchTopk => Self::WhtSketchTopK,
        }
    }
}

impl From<flm_config::schema::SparseCentroidModeConfig> for SparseCentroidMode {
    fn from(value: flm_config::schema::SparseCentroidModeConfig) -> Self {
        match value {
            flm_config::schema::SparseCentroidModeConfig::Disabled => Self::Disabled,
            flm_config::schema::SparseCentroidModeConfig::Enabled => Self::Enabled,
        }
    }
}

impl From<flm_config::schema::SparseKvConfig> for SparseKvPolicy {
    fn from(cfg: flm_config::schema::SparseKvConfig) -> Self {
        Self {
            mode: cfg.mode.into(),
            page_tokens: cfg.page_tokens,
            top_k_pages: cfg.top_k_pages,
            recent_window: cfg.recent_window,
            anchor_tokens: cfg.anchor_tokens,
            centroids: cfg.centroids.into(),
            hot_budget_bytes: cfg.hot_budget_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sparse_kv_policy_sizing_and_activation() -> Result<()> {
        assert_eq!(wht_kv4_words_for_elements(0), 0);
        assert_eq!(wht_kv4_words_for_elements(64), 9);
        assert_eq!(wht_kv4_bytes_for_elements(64), 36);
        assert_eq!(wht_kv4_words_for_elements(128), 18);
        assert_eq!(wht_kv4_bytes_for_elements(512), 288);
        assert_eq!(mla_wht_kv4_bytes_per_token(512, 64), 416);

        assert_eq!(wht_sketch_2bit_words_for_elements(0), 0);
        assert_eq!(wht_sketch_2bit_words_for_elements(64), 5);
        assert_eq!(wht_sketch_2bit_bytes_for_elements(64), 20);
        assert_eq!(wht_sketch_2bit_words_for_elements(128), 9);
        assert_eq!(wht_sketch_2bit_bytes_for_elements(128), 36);
        assert_eq!(wht_sketch_2bit_words_for_elements(192), 14);
        assert_eq!(wht_sketch_2bit_words_for_elements(256), 18);
        assert_eq!(wht_sketch_2bit_words_for_elements(512), 36);

        let default_policy = SparseKvPolicy::default();
        default_policy.validate()?;
        assert!(!default_policy.should_activate(524_288));

        let auto_policy = SparseKvPolicy {
            mode: SparseKvMode::Auto,
            ..SparseKvPolicy::default()
        };
        auto_policy.validate()?;
        assert_eq!(auto_policy.effective_page_tokens(32_768), 64);
        assert_eq!(auto_policy.effective_top_k_pages(32_768), 128);
        assert_eq!(auto_policy.effective_page_tokens(262_144), 64);
        assert_eq!(auto_policy.effective_page_tokens(262_145), 128);
        assert_eq!(auto_policy.effective_top_k_pages(262_145), 64);

        // Exact boundary: anchor(128) + 128*64(8192) + recent(1024) = 9344 -> 128 far pages -> inactive.
        assert!(!auto_policy.should_activate(9_344));
        assert!(auto_policy.should_activate(9_345));

        assert_eq!(SparseKvMode::parse("auto")?, SparseKvMode::Auto);
        assert_eq!(
            SparseKvMode::parse("wht_sketch_topk")?,
            SparseKvMode::WhtSketchTopK
        );
        assert!(SparseKvMode::parse("invalid").is_err());
        assert_eq!(
            SparseCentroidMode::parse("enabled")?,
            SparseCentroidMode::Enabled
        );
        assert!(SparseCentroidMode::parse("maybe").is_err());

        let bad_page = SparseKvPolicy {
            page_tokens: Some(48),
            ..SparseKvPolicy::default()
        };
        assert!(bad_page.validate().is_err());
        let small_page = SparseKvPolicy {
            page_tokens: Some(8),
            ..SparseKvPolicy::default()
        };
        assert!(small_page.validate().is_err());
        let zero_topk = SparseKvPolicy {
            top_k_pages: Some(0),
            ..SparseKvPolicy::default()
        };
        assert!(zero_topk.validate().is_err());

        assert_eq!(crate::KvPrecision::F32.as_str(), "f32");
        assert_eq!(crate::KvPrecision::Bf16.as_str(), "bf16");
        assert_eq!(crate::KvPrecision::Fp8E4m3.as_str(), "fp8_e4m3");
        assert_eq!(crate::KvPrecision::WhtKv4.as_str(), "wht_kv4");
        assert_eq!(
            crate::KvPrecision::parse("wht_kv4")?,
            crate::KvPrecision::WhtKv4
        );
        assert_eq!(
            crate::KvPrecision::parse("FP8_E4M3")?,
            crate::KvPrecision::Fp8E4m3
        );
        assert!(crate::KvPrecision::parse("q4_0").is_err());
        assert_eq!(crate::KvPrecision::F32.bytes_for_elements(64), 256);
        assert_eq!(crate::KvPrecision::Bf16.bytes_for_elements(64), 128);
        assert_eq!(crate::KvPrecision::Fp8E4m3.bytes_for_elements(64), 64);
        assert_eq!(crate::KvPrecision::WhtKv4.words_for_elements(64), 9);
        assert_eq!(crate::KvPrecision::WhtKv4.bytes_for_elements(64), 36);
        assert_eq!(crate::KvPrecision::WhtKv4.bytes_for_elements(512), 288);
        Ok(())
    }
}

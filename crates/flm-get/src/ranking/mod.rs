//! Pure-Rust composite `Optimal` model discovery ranking engine (`L198.F`).
//!
//! Combines structural, empirical Hub signals — trending velocity, exponential
//! release/update freshness decay, community quality, parameter/MoE & context
//! efficiency, hardware/cluster RAM budget fit, and compatibility gating — into
//! a deterministic score strictly bounded to `[0.0, 100.0]`.
#![forbid(unsafe_code)]

use std::str::FromStr;

use flm_config::ByteSize;
use serde::{Deserialize, Serialize};

use crate::{
    error::{HubError, Result},
    search::{
        BUCKET_SUB1B_MAX_PARAMS, FlmCompatibilityVerdict, HubModelSummary, QUANT_4BIT_BYTES_NUM,
        QUANT_BYTES_DENOM,
    },
    search_wire::civil_days_since_unix_epoch,
    sizing::{
        DeviceFitSummary, HardwareFitProfile, STRATA_PACK_ACTIVE_BANDWIDTH_MB,
        UNTAGGED_MOE_ACTIVE_DIVISOR, dense_resident_ram_bytes, u64_to_f64,
    },
};

/// Canonical CLI / wire sort key for composite `Optimal` ranking.
pub const SORT_KEY_OPTIMAL: &str = "optimal";
/// Canonical human-readable UI/CLI display label for composite `Optimal` ranking.
pub const SORT_LABEL_OPTIMAL: &str = "Optimal";
/// Default node count representing a single local device.
pub const DEFAULT_CLUSTER_NODE_COUNT: u16 = 1;

/// Minimum possible composite score (`0.0`).
pub const SCORE_SCALE_MIN: f64 = 0.0;
/// Maximum possible composite score (`100.0`).
pub const SCORE_SCALE_MAX: f64 = 100.0;

/// Composite weight assigned to normalized Hub trending velocity.
pub const WEIGHT_TRENDING: f64 = 0.24;
/// Composite weight assigned to exponential release/update freshness.
pub const WEIGHT_FRESHNESS: f64 = 0.24;
/// Composite weight assigned to community quality (`likes` + `downloads`).
pub const WEIGHT_COMMUNITY: f64 = 0.14;
/// Composite weight assigned to sparse MoE & long-context efficiency.
pub const WEIGHT_EFFICIENCY: f64 = 0.14;
/// Composite weight assigned to single-device or cluster RAM budget fit.
pub const WEIGHT_FIT: f64 = 0.24;

/// Exponential half-life in days applied to `created_at` release timestamps.
pub const FRESHNESS_HALF_LIFE_DAYS: f64 = 90.0;
/// Exponential half-life in days applied to the `last_modified` update boost.
pub const MODIFIED_FRESHNESS_HALF_LIFE_DAYS: f64 = 45.0;
/// Share of `freshness_component` driven by repository creation age when both timestamps exist.
pub const FRESHNESS_CREATED_SHARE: f64 = 0.85;
/// Share of `freshness_component` driven by recent modification boost when both timestamps exist.
pub const FRESHNESS_MODIFIED_BOOST_SHARE: f64 = 0.15;
/// Discount factor applied when only `last_modified` is available without `created_at`.
pub const MODIFIED_ONLY_FRESHNESS_DISCOUNT: f64 = 0.80;
/// Neutral-low freshness score when neither `created_at` nor `last_modified` parses cleanly.
pub const MISSING_TIMESTAMP_FRESHNESS: f64 = 0.35;

/// Reference Hugging Face `trendingScore` at which `log1p` velocity saturates to `1.0`.
pub const TRENDING_NORM_REF_SCORE: f64 = 400.0;

/// Share of `community_component` assigned to `log1p(likes)`.
pub const COMMUNITY_LIKES_SHARE: f64 = 0.70;
/// Share of `community_component` assigned to `log1p(downloads)`.
pub const COMMUNITY_DOWNLOADS_SHARE: f64 = 0.30;
/// Reference like count at which `log1p(likes)` saturates to `1.0`.
pub const COMMUNITY_LIKES_NORM_REF: f64 = 5_000.0;
/// Reference download count at which `log1p(downloads)` saturates to `1.0`.
pub const COMMUNITY_DOWNLOADS_NORM_REF: f64 = 5_000_000.0;

/// Share of `efficiency_component` assigned to sparse MoE parameter efficiency.
pub const EFFICIENCY_MOE_SHARE: f64 = 0.50;
/// Share of `efficiency_component` assigned to quantization memory-bandwidth efficiency.
pub const EFFICIENCY_QUANT_SHARE: f64 = 0.25;
/// Share of `efficiency_component` assigned to context window readiness.
pub const EFFICIENCY_CONTEXT_SHARE: f64 = 0.25;
/// Quantization efficiency score for sweet-spot `3..=6`-bit checkpoints (`4bit`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `NVFP4`, `MXFP4`, `Q3_K`).
pub const QUANT_EFFICIENCY_3_TO_6_BIT: f64 = 1.00;
/// Quantization efficiency score for `8`-bit checkpoints (`8bit`, `Q8_0`, `FP8`, `MXFP8`).
pub const QUANT_EFFICIENCY_8_BIT: f64 = 0.82;
/// Quantization efficiency score for ultra-low-bit `1..=2`-bit checkpoints (`1bit`, `2bit`, `IQ1`, `IQ2`, `Q2_K`, `TQ1`, `TQ2`).
pub const QUANT_EFFICIENCY_1_TO_2_BIT: f64 = 0.72;
/// Quantization efficiency score for quantized container repos (`GGUF`, `MLX`, `StrataPack`) with unknown bit width.
pub const QUANT_EFFICIENCY_UNKNOWN_QUANTIZED_CONTAINER: f64 = 0.85;
/// Quantization efficiency score for unquantized `BF16`/`FP16`/`F16`/`F32` checkpoints.
pub const QUANT_EFFICIENCY_UNQUANTIZED: f64 = 0.30;
/// Baseline MoE sub-score assigned to dense checkpoints.
pub const DENSE_EFFICIENCY_BASELINE: f64 = 0.35;
/// MoE sub-score assigned when a checkpoint is structurally tagged MoE without active params.
pub const UNTAGGED_MOE_EFFICIENCY_SCORE: f64 = 0.65;
/// Floor bonus for sparse MoE checkpoints before sparsity scaling.
pub const MOE_BASE_BONUS: f64 = 0.45;
/// Exponent shaping `(1.0 - active / total)` sparsity reward.
pub const MOE_SPARSITY_EXPONENT: f64 = 1.5;
/// Context sub-score assigned when `config.json` context length is unavailable.
pub const UNKNOWN_CONTEXT_EFFICIENCY_SCORE: f64 = 0.35;
/// Context sub-score floor at or below `4096` tokens (`2^12`).
pub const CONTEXT_BASE_SCORE: f64 = 0.25;
/// `log2(4096)` lower reference point for context length normalization.
pub const CONTEXT_MIN_REF_LOG2: f64 = 12.0;
/// `log2(262144)` upper reference point (`256K` tokens) for context length normalization.
pub const CONTEXT_MAX_REF_LOG2: f64 = 18.0;

/// Lower RAM utilization fraction (`35%`) of the peak resident-fit plateau.
pub const FIT_OPTIMAL_UTIL_MIN: f64 = 0.35;
/// Upper RAM utilization fraction (`92%`) of the peak resident-fit plateau.
pub const FIT_OPTIMAL_UTIL_MAX: f64 = 0.92;
/// Full resident capacity utilization threshold (`100%`).
pub const FIT_TIGHT_MAX_UTIL: f64 = 1.00;
/// Peak hardware-fit sub-score inside `[FIT_OPTIMAL_UTIL_MIN, FIT_OPTIMAL_UTIL_MAX]`.
pub const FIT_PEAK_SCORE: f64 = 1.0;
/// Hardware-fit sub-score right at `100%` budget utilization.
pub const FIT_AT_CAPACITY_SCORE: f64 = 0.82;
/// Neutral hardware-fit sub-score when no `target_ram_bytes` budget is provided.
pub const FIT_NO_BUDGET_NEUTRAL_SCORE: f64 = 0.70;
/// Hardware-fit sub-score when model weight/parameter footprint cannot be estimated.
pub const FIT_UNKNOWN_SIZE_SCORE: f64 = 0.55;
/// Floor hardware-fit sub-score as utilization approaches `0%` before tiny-model taper.
pub const FIT_UNDER_UTIL_FLOOR_SCORE: f64 = 0.50;
/// Exponential decay slope applied to resident fit once utilization exceeds `100%`.
pub const FIT_OVER_BUDGET_DECAY_RATE: f64 = 2.4;
/// Base streamed-MoE fit credit when a sparse MoE exceeds resident RAM budget.
pub const FIT_STREAMED_MOE_BASE: f64 = 0.40;
/// Exponential decay slope for streamed-MoE fit above `100%` utilization.
pub const FIT_STREAMED_MOE_DECAY_RATE: f64 = 0.65;
/// Floor streamed-fit score for `StrataPack` checkpoints when `target_ram_bytes >= STRATA_PACK_RESIDENT_BYTES`.
pub const FIT_STRATA_STREAM_MIN_SCORE: f64 = 0.68;
/// Peak streamed-fit score for `StrataPack` checkpoints with large expert cache headroom before full residency.
pub const FIT_STRATA_STREAM_MAX_SCORE: f64 = 0.90;
/// Bytes per Mebibyte (`1_048_576`).
pub const BYTES_PER_MIB: u64 = 1_024 * 1_024;
/// Bytes per Gibibyte (`1_073_741_824`).
pub const BYTES_PER_GIB: u64 = 1_024 * BYTES_PER_MIB;
/// Resident trunk + latent `D`/`U` footprint in bytes (`7.5 GiB`) for streaming `StrataPack` checkpoints.
pub const STRATA_PACK_RESIDENT_BYTES: u64 =
    crate::modality::STRATA_PACK_RESIDENT_MB * BYTES_PER_MIB;
/// RAM budget threshold (`32 GiB`) at or above which tiny `<1B` models receive a mild taper.
pub const FIT_LARGE_BUDGET_BYTES: u64 = 32 * BYTES_PER_GIB;
/// Parameter threshold (`1.2B`) identifying tiny sub-1B models for large-budget tapering.
pub const FIT_TINY_MODEL_MAX_PARAMS: u64 = BUCKET_SUB1B_MAX_PARAMS;
/// Byte footprint threshold (`1 GiB`) identifying tiny models when parameter count is absent.
pub const FIT_TINY_MODEL_MAX_BYTES: u64 = BYTES_PER_GIB;
/// Multiplicative taper applied to tiny `<1B` models on large (`>= 32 GiB` or multi-node) budgets.
pub const FIT_TINY_ON_LARGE_BUDGET_FACTOR: f64 = 0.65;
/// Ceiling fit score for oversized dense models spilling past small discrete GPU VRAM over `PCIe` GTT.
pub const FIT_DISCRETE_GTT_DENSE_CEILING: f64 = 0.55;
/// Exponential decay slope applied to oversized dense models spilling over `PCIe` GTT (`(req - vram) / vram`).
pub const FIT_DISCRETE_GTT_DENSE_DECAY_RATE: f64 = 0.85;
/// Floor fit score for low-active-byte sparse MoE / `StrataPack` checkpoints on a small-VRAM discrete GPU
/// whose per-token active working set fits inside VRAM while full experts reside in host GTT.
pub const FIT_DISCRETE_MOE_LOW_ACTIVE_FLOOR: f64 = 0.72;
/// Peak fit score for low-active-byte sparse MoE checkpoints whose spine + most routed experts fit in VRAM.
pub const FIT_DISCRETE_MOE_LOW_ACTIVE_CEIL: f64 = 0.96;
/// Active per-token byte footprint (`2.0 GiB`) for latent sparse `StrataPack` checkpoints.
pub const STRATA_PACK_ACTIVE_BYTES: u64 = STRATA_PACK_ACTIVE_BANDWIDTH_MB * BYTES_PER_MIB;
/// Half-weight split combining VRAM active headroom and VRAM residency coverage for discrete-GPU sparse MoE.
const DISCRETE_MOE_HEADROOM_SHARE: f64 = 0.50;
/// Suffix for discrete-GPU `PCIe` GTT spillover compact fit labels.
const FIT_SUFFIX_GTT: &str = "GTT";

/// Compatibility gate multiplier for `Supported` and `SupportedQuantized` verdicts.
pub const COMPAT_MULTIPLIER_SUPPORTED: f64 = 1.0;
/// Compatibility gate multiplier for `InspectRequired` (unknown / needs adapter inspection).
pub const COMPAT_MULTIPLIER_INSPECT_REQUIRED: f64 = 0.65;
/// Compatibility gate multiplier for `Unsupported` repositories.
pub const COMPAT_MULTIPLIER_UNSUPPORTED: f64 = 0.15;

const MS_PER_SECOND: u64 = 1_000;
const SECONDS_PER_MINUTE: i64 = 60;
const SECONDS_PER_HOUR: i64 = 3_600;
const SECONDS_PER_DAY: i64 = 86_400;
const SECONDS_PER_DAY_F64: f64 = 86_400.0;
const DAYS_PER_MONTH: i64 = 30;
const DAYS_PER_YEAR: i64 = 365;
const MIN_VALID_YEAR: i64 = 1970;
const MAX_VALID_YEAR: i64 = 9999;
const FILTER_RAM_BUDGET: &str = "ram budget";
const RAM_BUDGET_ERROR_REASON: &str =
    "expected a positive byte size with unit such as '40.8G', '71.4G', '8GiB', or '4096M'";
const AGE_LABEL_TODAY: &str = "today";
const FIT_LABEL_UNKNOWN: &str = "-";
const FIT_SUFFIX_RESIDENT: &str = "fit";
const FIT_SUFFIX_TIGHT: &str = "tight";
const FIT_SUFFIX_STREAM: &str = "stream";
const FIT_SUFFIX_OOM: &str = "OOM";
const TAG_MOE_EXACT: &str = "moe";
const TAG_MIXTURE_OF_EXPERTS: &str = "mixture-of-experts";
const TAG_ACTIVE_PARAMS_PREFIX: &str = "active_params:";
const TAG_GGUF_CONTAINER: &str = "gguf";
const TAG_MLX_CONTAINER: &str = "mlx";
const PERCENT_SCALE: f64 = 100.0;

/// Hardware, cluster, and clock context passed into the pure-Rust `Optimal` ranker (`L198.F`, `L202`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimalRankContext {
    /// Optional single-device or aggregate multi-device usable RAM budget in bytes.
    pub target_ram_bytes: Option<u64>,
    /// Optional installed physical host RAM in bytes (`>= target_ram_bytes` when measured `MemAvailable`
    /// is already discounted; equal to `target_ram_bytes` when raw physical RAM is passed).
    #[serde(default)]
    pub total_ram_bytes: Option<u64>,
    /// Optional dedicated discrete GPU VRAM in bytes (`None` on unified-memory hosts).
    #[serde(default)]
    pub vram_bytes: Option<u64>,
    /// Number of devices contributing to `target_ram_bytes` (`1` for single device).
    pub cluster_node_count: u16,
    /// Reference Unix epoch timestamp in seconds for deterministic freshness decay.
    pub now_epoch_secs: i64,
}

impl OptimalRankContext {
    /// Constructs a deterministic [`OptimalRankContext`] with explicit budget, node count, and clock.
    #[must_use]
    pub const fn new(
        target_ram_bytes: Option<u64>,
        cluster_node_count: u16,
        now_epoch_secs: i64,
    ) -> Self {
        let normalized_nodes = if cluster_node_count == 0 {
            DEFAULT_CLUSTER_NODE_COUNT
        } else {
            cluster_node_count
        };
        Self {
            target_ram_bytes,
            total_ram_bytes: target_ram_bytes,
            vram_bytes: None,
            cluster_node_count: normalized_nodes,
            now_epoch_secs,
        }
    }

    /// Attaches the installed physical host RAM in bytes (for detecting measured `MemAvailable`
    /// vs raw physical RAM and small-VRAM discrete GPU ratios).
    #[must_use]
    pub const fn with_total_ram_bytes(mut self, total_ram_bytes: Option<u64>) -> Self {
        self.total_ram_bytes = total_ram_bytes;
        self
    }

    /// Attaches dedicated discrete GPU VRAM in bytes (`None` for unified-memory hosts).
    #[must_use]
    pub const fn with_vram_bytes(mut self, vram_bytes: Option<u64>) -> Self {
        self.vram_bytes = vram_bytes;
        self
    }

    /// Attaches both installed physical host RAM and dedicated discrete GPU VRAM in bytes.
    #[must_use]
    pub const fn with_hardware(
        mut self,
        total_ram_bytes: Option<u64>,
        vram_bytes: Option<u64>,
    ) -> Self {
        self.total_ram_bytes = total_ram_bytes;
        self.vram_bytes = vram_bytes;
        self
    }

    /// Constructs an [`OptimalRankContext`] from the probed local host hardware profile and current clock.
    #[must_use]
    pub fn from_probed_device() -> Self {
        let profile = DeviceFitSummary::probed_hardware_profile();
        Self {
            target_ram_bytes: (profile.usable_ram_bytes > 0).then_some(profile.usable_ram_bytes),
            total_ram_bytes: (profile.total_ram_bytes > 0).then_some(profile.total_ram_bytes),
            vram_bytes: profile.vram_bytes.filter(|&v| v > 0),
            cluster_node_count: DEFAULT_CLUSTER_NODE_COUNT,
            now_epoch_secs: current_unix_epoch_secs(),
        }
    }

    /// Constructs an [`OptimalRankContext`] for an explicit RAM budget and node count using the current clock.
    #[must_use]
    pub fn for_ram_budget(target_ram_bytes: Option<u64>, cluster_node_count: u16) -> Self {
        Self::new(
            target_ram_bytes.filter(|&bytes| bytes > 0),
            cluster_node_count,
            current_unix_epoch_secs(),
        )
    }

    /// Derives the shared [`HardwareFitProfile`] when `target_ram_bytes` is positive.
    #[must_use]
    pub const fn hardware_fit_profile(&self) -> Option<HardwareFitProfile> {
        let Some(usable) = self.target_ram_bytes else {
            return None;
        };
        if usable == 0 {
            return None;
        }
        let total = match self.total_ram_bytes {
            Some(t) if t > 0 => t,
            _ => usable,
        };
        Some(HardwareFitProfile::new(
            usable,
            total,
            self.vram_bytes,
            self.cluster_node_count,
        ))
    }
}

/// Deterministic score breakdown produced by [`score_model_optimal`] (`L198.F`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptimalRankBreakdown {
    /// Final composite score bounded strictly to `[0.0, 100.0]`.
    pub total_score: f64,
    /// Normalized trending velocity component in `[0.0, 1.0]`.
    pub trending_component: f64,
    /// Normalized exponential freshness component in `[0.0, 1.0]`.
    pub freshness_component: f64,
    /// Normalized community quality (`likes` + `downloads`) component in `[0.0, 1.0]`.
    pub community_component: f64,
    /// Normalized sparse MoE + long-context efficiency component in `[0.0, 1.0]`.
    pub efficiency_component: f64,
    /// Normalized single-device / cluster RAM fit component in `[0.0, 1.0]`.
    pub fit_component: f64,
    /// Compatibility gate multiplier (`1.0`, `0.65`, or `0.15`).
    pub compatibility_multiplier: f64,
}

/// Returns the current Unix epoch timestamp in seconds from [`flm_common::Clock`].
#[must_use]
pub fn current_unix_epoch_secs() -> i64 {
    let raw_secs = flm_common::Clock::now_epoch_ms().div_euclid(MS_PER_SECOND);
    match i64::try_from(raw_secs) {
        Ok(secs) => secs,
        Err(err) => {
            tracing::warn!(error = %err, raw_secs, "clock epoch seconds exceeded i64::MAX");
            i64::MAX
        }
    }
}

/// Parses a human-readable RAM budget specification (e.g. `"40.8G"`, `"71.4G"`, `"16GiB"`, `"8192M"`).
///
/// Fails loudly on empty, negative, zero, unitless-decimal, or unrecognized strings.
///
/// # Errors
/// Returns [`HubError::InvalidSearchFilter`] when `spec` is malformed or evaluates to `0` bytes.
pub fn parse_ram_budget_bytes(spec: &str) -> Result<u64> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(HubError::InvalidSearchFilter {
            filter: FILTER_RAM_BUDGET,
            input: spec.to_owned(),
            reason: RAM_BUDGET_ERROR_REASON,
        });
    }
    let has_decimal_without_unit = trimmed.contains('.')
        && trimmed
            .bytes()
            .last()
            .is_some_and(|byte| byte.is_ascii_digit());
    if has_decimal_without_unit {
        return Err(HubError::InvalidSearchFilter {
            filter: FILTER_RAM_BUDGET,
            input: spec.to_owned(),
            reason: RAM_BUDGET_ERROR_REASON,
        });
    }
    let parsed = ByteSize::from_str(trimmed).map_err(|err| {
        tracing::debug!(raw_spec = trimmed, error = %err, "failed parsing --ram-budget spec");
        HubError::InvalidSearchFilter {
            filter: FILTER_RAM_BUDGET,
            input: spec.to_owned(),
            reason: RAM_BUDGET_ERROR_REASON,
        }
    })?;
    let bytes = parsed.as_bytes();
    if bytes == 0 {
        return Err(HubError::InvalidSearchFilter {
            filter: FILTER_RAM_BUDGET,
            input: spec.to_owned(),
            reason: RAM_BUDGET_ERROR_REASON,
        });
    }
    Ok(bytes)
}

/// Parses an ISO-8601 UTC date or timestamp (`YYYY-MM-DD` or `YYYY-MM-DDTHH:MM:SS...`) into Unix epoch seconds.
#[must_use]
pub fn parse_iso8601_epoch_secs(ts: &str) -> Option<i64> {
    let trimmed = ts.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (date_part, time_part) = match trimmed.split_once('T').or_else(|| trimmed.split_once('t')) {
        Some((d, t)) => (d, Some(t)),
        None => (trimmed, None),
    };
    let mut date_parts = date_part.split('-');
    let year_str = date_parts.next()?;
    let month_str = date_parts.next()?;
    let day_str = date_parts.next()?;
    if date_parts.next().is_some() {
        tracing::debug!(
            timestamp = trimmed,
            "ignoring ISO-8601 date with extra '-' segments"
        );
        return None;
    }
    let year = match year_str.parse::<i64>() {
        Ok(val) if (MIN_VALID_YEAR..=MAX_VALID_YEAR).contains(&val) => val,
        Ok(_) => {
            tracing::debug!(
                timestamp = trimmed,
                "ignoring ISO-8601 year outside valid bounds"
            );
            return None;
        }
        Err(err) => {
            tracing::debug!(timestamp = trimmed, error = %err, "ignoring malformed ISO-8601 year");
            return None;
        }
    };
    let month = match month_str.parse::<i64>() {
        Ok(val) if (1..=12).contains(&val) => val,
        Ok(_) => {
            tracing::debug!(
                timestamp = trimmed,
                "ignoring ISO-8601 month outside 1..=12"
            );
            return None;
        }
        Err(err) => {
            tracing::debug!(timestamp = trimmed, error = %err, "ignoring malformed ISO-8601 month");
            return None;
        }
    };
    let day = match day_str.parse::<i64>() {
        Ok(val) if (1..=31).contains(&val) => val,
        Ok(_) => {
            tracing::debug!(timestamp = trimmed, "ignoring ISO-8601 day outside 1..=31");
            return None;
        }
        Err(err) => {
            tracing::debug!(timestamp = trimmed, error = %err, "ignoring malformed ISO-8601 day");
            return None;
        }
    };
    let day_secs = civil_days_since_unix_epoch(year, month, day).saturating_mul(SECONDS_PER_DAY);
    let Some(raw_time) = time_part else {
        return Some(day_secs);
    };
    let clean_time = raw_time
        .trim_end_matches(['Z', 'z'])
        .split(['.', '+', '-'])
        .next()
        .unwrap_or("");
    if clean_time.is_empty() {
        return Some(day_secs);
    }
    let mut time_parts = clean_time.split(':');
    let hour = match time_parts.next().map(str::parse::<i64>) {
        Some(Ok(val)) if (0..=23).contains(&val) => val,
        _ => {
            tracing::debug!(timestamp = trimmed, "ignoring malformed ISO-8601 hour");
            return None;
        }
    };
    let minute = match time_parts.next().map(str::parse::<i64>) {
        Some(Ok(val)) if (0..=59).contains(&val) => val,
        _ => {
            tracing::debug!(timestamp = trimmed, "ignoring malformed ISO-8601 minute");
            return None;
        }
    };
    let second = match time_parts.next().map(str::parse::<i64>) {
        Some(Ok(val)) if (0..=60).contains(&val) => val.min(59),
        None => 0,
        _ => {
            tracing::debug!(timestamp = trimmed, "ignoring malformed ISO-8601 second");
            return None;
        }
    };
    Some(
        day_secs
            .saturating_add(hour.saturating_mul(SECONDS_PER_HOUR))
            .saturating_add(minute.saturating_mul(SECONDS_PER_MINUTE))
            .saturating_add(second),
    )
}

/// Formats an ISO-8601 timestamp as a compact human age (`"today"`, `"9d"`, `"3mo"`, `"1y"`).
#[must_use]
pub fn format_short_age_from_epoch(ts: &str, now_epoch_secs: i64) -> Option<String> {
    let target_secs = parse_iso8601_epoch_secs(ts)?;
    let diff_days = now_epoch_secs
        .saturating_sub(target_secs)
        .max(0)
        .div_euclid(SECONDS_PER_DAY);
    if diff_days == 0 {
        Some(AGE_LABEL_TODAY.to_owned())
    } else if diff_days < DAYS_PER_MONTH {
        Some(format!("{diff_days}d"))
    } else if diff_days < DAYS_PER_YEAR {
        let months = diff_days.div_euclid(DAYS_PER_MONTH).max(1);
        Some(format!("{months}mo"))
    } else {
        let years = diff_days.div_euclid(DAYS_PER_YEAR).max(1);
        Some(format!("{years}y"))
    }
}

/// Estimates resident weight bytes for `summary` from `estimated_disk_bytes` or `parameter_count`.
#[must_use]
pub const fn estimated_model_ram_bytes(summary: &HubModelSummary) -> Option<u64> {
    if let Some(bytes) = summary.estimated_disk_bytes
        && bytes > 0
    {
        return Some(bytes);
    }
    if let Some(params) = summary.parameter_count
        && params > 0
    {
        return Some(
            params
                .saturating_mul(QUANT_4BIT_BYTES_NUM)
                .div_ceil(QUANT_BYTES_DENOM),
        );
    }
    None
}

/// Returns `true` when `summary` represents a multi-file streamable `StrataPack` checkpoint.
#[must_use]
pub fn is_strata_pack_summary(summary: &HubModelSummary) -> bool {
    crate::modality::is_strata_pack_metadata(&summary.repo_id, &summary.tags)
}

/// Returns `true` when `summary` carries structural Mixture-of-Experts signals.
#[must_use]
pub fn is_sparse_moe_summary(summary: &HubModelSummary) -> bool {
    if is_strata_pack_summary(summary) || summary.active_parameter_count().is_some() {
        return true;
    }
    if summary
        .architecture_label()
        .is_some_and(|arch| arch.to_ascii_lowercase().contains(TAG_MOE_EXACT))
    {
        return true;
    }
    summary.tags.iter().any(|tag| {
        let lower = tag.trim().to_ascii_lowercase();
        lower == TAG_MOE_EXACT
            || lower == TAG_MIXTURE_OF_EXPERTS
            || lower.starts_with(TAG_ACTIVE_PARAMS_PREFIX)
    })
}

/// Formats a compact tabular RAM-fit label (e.g. `"80% fit"`, `"96% tight"`, `"stream"`, `"2.5x OOM"`).
#[must_use]
pub fn format_compact_fit_label(
    summary: &HubModelSummary,
    target_ram_bytes: Option<u64>,
) -> String {
    let Some(budget_bytes) = target_ram_bytes.filter(|&b| b > 0) else {
        return FIT_LABEL_UNKNOWN.to_owned();
    };
    let Some(model_bytes) = estimated_model_ram_bytes(summary) else {
        return FIT_LABEL_UNKNOWN.to_owned();
    };
    format_compact_fit_label_raw(summary, model_bytes, budget_bytes)
}

/// Formats a hardware-calibrated compact fit label against [`OptimalRankContext`], reflecting
/// mobile unified OS reserves and small-VRAM discrete GPU `PCIe` GTT spillover (`L202`).
#[must_use]
pub fn format_compact_fit_label_for_context(
    summary: &HubModelSummary,
    ctx: &OptimalRankContext,
) -> String {
    let Some(profile) = ctx.hardware_fit_profile() else {
        return FIT_LABEL_UNKNOWN.to_owned();
    };
    let Some(model_bytes) = estimated_model_ram_bytes(summary) else {
        return FIT_LABEL_UNKNOWN.to_owned();
    };
    if let Some(vram_bytes) = profile.small_discrete_vram_bytes()
        && model_bytes <= profile.usable_ram_bytes
    {
        let required_bytes = dense_resident_ram_bytes(model_bytes);
        let vram_util = u64_to_f64(required_bytes) / u64_to_f64(vram_bytes);
        if vram_util <= FIT_OPTIMAL_UTIL_MAX {
            let pct = (vram_util * PERCENT_SCALE).round().clamp(1.0, 99.0);
            return format!("{pct:.0}% {FIT_SUFFIX_RESIDENT}");
        }
        if vram_util <= FIT_TIGHT_MAX_UTIL {
            let pct = (vram_util * PERCENT_SCALE).round().clamp(92.0, 100.0);
            return format!("{pct:.0}% {FIT_SUFFIX_TIGHT}");
        }
        if is_strata_pack_summary(summary) || is_sparse_moe_summary(summary) {
            return FIT_SUFFIX_STREAM.to_owned();
        }
        return format!("{vram_util:.1}x {FIT_SUFFIX_GTT}");
    }
    if profile.is_mobile_unified_host() && !is_strata_pack_summary(summary) {
        let effective_budget = profile.effective_dense_ram_bytes().max(1);
        let required_bytes = dense_resident_ram_bytes(model_bytes);
        return format_compact_fit_label_raw(summary, required_bytes, effective_budget);
    }
    format_compact_fit_label_raw(summary, model_bytes, profile.usable_ram_bytes)
}

fn format_compact_fit_label_raw(
    summary: &HubModelSummary,
    model_bytes: u64,
    budget_bytes: u64,
) -> String {
    let util = u64_to_f64(model_bytes) / u64_to_f64(budget_bytes);
    if util <= FIT_OPTIMAL_UTIL_MAX {
        let pct = (util * PERCENT_SCALE).round().clamp(1.0, 99.0);
        format!("{pct:.0}% {FIT_SUFFIX_RESIDENT}")
    } else if util <= FIT_TIGHT_MAX_UTIL {
        let pct = (util * PERCENT_SCALE).round().clamp(92.0, 100.0);
        format!("{pct:.0}% {FIT_SUFFIX_TIGHT}")
    } else if is_strata_pack_summary(summary) {
        if budget_bytes >= STRATA_PACK_RESIDENT_BYTES {
            FIT_SUFFIX_STREAM.to_owned()
        } else {
            let resident_util = u64_to_f64(STRATA_PACK_RESIDENT_BYTES) / u64_to_f64(budget_bytes);
            format!("{resident_util:.1}x {FIT_SUFFIX_OOM}")
        }
    } else if is_sparse_moe_summary(summary) {
        format!("{util:.1}x {FIT_SUFFIX_STREAM}")
    } else {
        format!("{util:.1}x {FIT_SUFFIX_OOM}")
    }
}

/// Computes the deterministic composite [`OptimalRankBreakdown`] for `summary` under `ctx`.
#[must_use]
pub fn score_model_optimal(
    summary: &HubModelSummary,
    ctx: &OptimalRankContext,
) -> OptimalRankBreakdown {
    let trending_component = compute_trending_component(summary.trending_score);
    let freshness_component = compute_freshness_component(
        summary.created_at.as_deref(),
        summary.last_modified.as_deref(),
        ctx.now_epoch_secs,
    );
    let community_component = compute_community_component(summary.likes, summary.downloads);
    let efficiency_component = compute_efficiency_component(summary);
    let fit_component = compute_fit_component(summary, ctx);
    let compatibility_multiplier = compatibility_gate_multiplier(&summary.compatibility);

    let weighted_sum = WEIGHT_TRENDING * trending_component
        + WEIGHT_FRESHNESS * freshness_component
        + WEIGHT_COMMUNITY * community_component
        + WEIGHT_EFFICIENCY * efficiency_component
        + WEIGHT_FIT * fit_component;
    let total_score = (weighted_sum * compatibility_multiplier * SCORE_SCALE_MAX)
        .clamp(SCORE_SCALE_MIN, SCORE_SCALE_MAX);

    OptimalRankBreakdown {
        total_score,
        trending_component,
        freshness_component,
        community_component,
        efficiency_component,
        fit_component,
        compatibility_multiplier,
    }
}

/// Attaches [`OptimalRankBreakdown`] to every entry in `summaries` without altering their order.
pub fn attach_optimal_rank_scores(summaries: &mut [HubModelSummary], ctx: &OptimalRankContext) {
    for summary in summaries {
        summary.optimal_rank = Some(score_model_optimal(summary, ctx));
    }
}

/// Scores every entry in `summaries` with [`score_model_optimal`] and sorts descending by `total_score`.
pub fn rank_hub_models_optimal(summaries: &mut [HubModelSummary], ctx: &OptimalRankContext) {
    attach_optimal_rank_scores(summaries, ctx);
    summaries.sort_by(|a, b| {
        let score_a = a
            .optimal_rank
            .map_or(SCORE_SCALE_MIN, |breakdown| breakdown.total_score);
        let score_b = b
            .optimal_rank
            .map_or(SCORE_SCALE_MIN, |breakdown| breakdown.total_score);
        score_b
            .total_cmp(&score_a)
            .then_with(|| {
                b.compatibility
                    .rank_priority()
                    .cmp(&a.compatibility.rank_priority())
            })
            .then_with(|| b.trending_score.total_cmp(&a.trending_score))
            .then_with(|| b.likes.cmp(&a.likes))
            .then_with(|| a.repo_id.cmp(&b.repo_id))
    });
}

#[must_use]
const fn compatibility_gate_multiplier(verdict: &FlmCompatibilityVerdict) -> f64 {
    match verdict {
        FlmCompatibilityVerdict::Supported { .. }
        | FlmCompatibilityVerdict::SupportedQuantized { .. } => COMPAT_MULTIPLIER_SUPPORTED,
        FlmCompatibilityVerdict::InspectRequired => COMPAT_MULTIPLIER_INSPECT_REQUIRED,
        FlmCompatibilityVerdict::Unsupported { .. } => COMPAT_MULTIPLIER_UNSUPPORTED,
    }
}

#[must_use]
fn compute_trending_component(trending_score: f64) -> f64 {
    let clamped = if trending_score.is_finite() {
        trending_score.max(0.0)
    } else {
        0.0
    };
    (clamped.ln_1p() / TRENDING_NORM_REF_SCORE.ln_1p()).clamp(0.0, 1.0)
}

#[must_use]
fn exponential_age_decay(age_days: f64, half_life_days: f64) -> f64 {
    let safe_age = age_days.max(0.0);
    (-std::f64::consts::LN_2 * (safe_age / half_life_days))
        .exp()
        .clamp(0.0, 1.0)
}

#[must_use]
fn age_days_from_epoch(ts: &str, now_epoch_secs: i64) -> Option<f64> {
    let target_secs = parse_iso8601_epoch_secs(ts)?;
    let elapsed_secs = now_epoch_secs.saturating_sub(target_secs).max(0);
    Some(u64_to_f64(elapsed_secs.unsigned_abs()) / SECONDS_PER_DAY_F64)
}

#[must_use]
fn compute_freshness_component(
    created_at: Option<&str>,
    last_modified: Option<&str>,
    now_epoch_secs: i64,
) -> f64 {
    let created_age = created_at.and_then(|ts| age_days_from_epoch(ts, now_epoch_secs));
    let modified_age = last_modified.and_then(|ts| age_days_from_epoch(ts, now_epoch_secs));
    match (created_age, modified_age) {
        (Some(c_days), Some(m_days)) => {
            let c_decay = exponential_age_decay(c_days, FRESHNESS_HALF_LIFE_DAYS);
            let m_decay = exponential_age_decay(m_days, MODIFIED_FRESHNESS_HALF_LIFE_DAYS);
            (FRESHNESS_CREATED_SHARE * c_decay + FRESHNESS_MODIFIED_BOOST_SHARE * m_decay)
                .clamp(0.0, 1.0)
        }
        (Some(c_days), None) => exponential_age_decay(c_days, FRESHNESS_HALF_LIFE_DAYS),
        (None, Some(m_days)) => (exponential_age_decay(m_days, FRESHNESS_HALF_LIFE_DAYS)
            * MODIFIED_ONLY_FRESHNESS_DISCOUNT)
            .clamp(0.0, 1.0),
        (None, None) => MISSING_TIMESTAMP_FRESHNESS,
    }
}

#[must_use]
fn compute_community_component(likes: u64, downloads: u64) -> f64 {
    let likes_norm = (u64_to_f64(likes).ln_1p() / COMMUNITY_LIKES_NORM_REF.ln_1p()).clamp(0.0, 1.0);
    let downloads_norm =
        (u64_to_f64(downloads).ln_1p() / COMMUNITY_DOWNLOADS_NORM_REF.ln_1p()).clamp(0.0, 1.0);
    (COMMUNITY_LIKES_SHARE * likes_norm + COMMUNITY_DOWNLOADS_SHARE * downloads_norm)
        .clamp(0.0, 1.0)
}

#[must_use]
fn compute_quantization_efficiency_score(summary: &HubModelSummary) -> f64 {
    let verdict_bits = match &summary.compatibility {
        FlmCompatibilityVerdict::SupportedQuantized { bits, .. } if *bits > 0 => Some(*bits),
        _ => None,
    };
    let quant_bits = crate::search_wire::quant_bits_from_hint(summary.quantization_hint.as_deref())
        .or(verdict_bits);
    if let Some(bits) = quant_bits {
        return match bits {
            3..=6 => QUANT_EFFICIENCY_3_TO_6_BIT,
            7 | 8 => QUANT_EFFICIENCY_8_BIT,
            1 | 2 => QUANT_EFFICIENCY_1_TO_2_BIT,
            _ => QUANT_EFFICIENCY_UNQUANTIZED,
        };
    }
    if crate::search_wire::is_unquantized_hint(summary.quantization_hint.as_deref()) {
        return QUANT_EFFICIENCY_UNQUANTIZED;
    }
    let is_quantized_container = is_strata_pack_summary(summary)
        || summary.tags.iter().any(|tag| {
            let lower = tag.trim().to_ascii_lowercase();
            lower == TAG_GGUF_CONTAINER || lower == TAG_MLX_CONTAINER
        });
    if is_quantized_container {
        QUANT_EFFICIENCY_UNKNOWN_QUANTIZED_CONTAINER
    } else {
        QUANT_EFFICIENCY_UNQUANTIZED
    }
}

#[must_use]
fn compute_efficiency_component(summary: &HubModelSummary) -> f64 {
    let moe_score = match (summary.active_parameter_count(), summary.parameter_count) {
        (Some(active), Some(total)) if active > 0 && active < total => {
            let active_ratio = (u64_to_f64(active) / u64_to_f64(total)).clamp(0.0, 1.0);
            let sparsity = (1.0 - active_ratio).powf(MOE_SPARSITY_EXPONENT);
            (MOE_BASE_BONUS + (1.0 - MOE_BASE_BONUS) * sparsity).clamp(0.0, 1.0)
        }
        _ if is_sparse_moe_summary(summary) => UNTAGGED_MOE_EFFICIENCY_SCORE,
        _ => DENSE_EFFICIENCY_BASELINE,
    };

    let quant_score = compute_quantization_efficiency_score(summary);

    let context_score = match summary.context_length() {
        Some(ctx_tokens) => {
            let log2_ctx = u64_to_f64(ctx_tokens).log2();
            let span = CONTEXT_MAX_REF_LOG2 - CONTEXT_MIN_REF_LOG2;
            let norm = ((log2_ctx - CONTEXT_MIN_REF_LOG2) / span).clamp(0.0, 1.0);
            (CONTEXT_BASE_SCORE + (1.0 - CONTEXT_BASE_SCORE) * norm).clamp(0.0, 1.0)
        }
        None => UNKNOWN_CONTEXT_EFFICIENCY_SCORE,
    };

    (EFFICIENCY_MOE_SHARE * moe_score
        + EFFICIENCY_QUANT_SHARE * quant_score
        + EFFICIENCY_CONTEXT_SHARE * context_score)
        .clamp(0.0, 1.0)
}

#[must_use]
fn estimate_active_moe_bytes(summary: &HubModelSummary, model_bytes: u64) -> u64 {
    if let (Some(active), Some(total)) = (summary.active_parameter_count(), summary.parameter_count)
        && active > 0
        && total > active
    {
        let scaled = u128::from(model_bytes)
            .saturating_mul(u128::from(active))
            .div_euclid(u128::from(total));
        return match u64::try_from(scaled) {
            Ok(bytes) => bytes.min(model_bytes),
            Err(err) => {
                tracing::debug!(error = %err, "clamping active MoE bytes to model_bytes");
                model_bytes
            }
        };
    }
    if is_strata_pack_summary(summary) {
        return STRATA_PACK_ACTIVE_BYTES.min(model_bytes);
    }
    model_bytes.div_euclid(UNTAGGED_MOE_ACTIVE_DIVISOR).max(1)
}

#[must_use]
fn score_resident_utilization(
    summary: &HubModelSummary,
    util: f64,
    model_bytes: u64,
    apply_large_budget_taper: bool,
) -> f64 {
    if util < FIT_OPTIMAL_UTIL_MIN {
        let ramp = FIT_UNDER_UTIL_FLOOR_SCORE
            + (FIT_PEAK_SCORE - FIT_UNDER_UTIL_FLOOR_SCORE) * (util / FIT_OPTIMAL_UTIL_MIN);
        let is_tiny_model = summary
            .parameter_count
            .is_some_and(|params| params > 0 && params <= FIT_TINY_MODEL_MAX_PARAMS)
            || model_bytes <= FIT_TINY_MODEL_MAX_BYTES;
        if apply_large_budget_taper && is_tiny_model {
            (ramp * FIT_TINY_ON_LARGE_BUDGET_FACTOR).clamp(0.0, 1.0)
        } else {
            ramp.clamp(0.0, 1.0)
        }
    } else if util <= FIT_OPTIMAL_UTIL_MAX {
        FIT_PEAK_SCORE
    } else {
        let tight_span = FIT_TIGHT_MAX_UTIL - FIT_OPTIMAL_UTIL_MAX;
        let frac = ((util - FIT_OPTIMAL_UTIL_MAX) / tight_span).clamp(0.0, 1.0);
        (FIT_PEAK_SCORE - (FIT_PEAK_SCORE - FIT_AT_CAPACITY_SCORE) * frac).clamp(0.0, 1.0)
    }
}

#[must_use]
fn score_over_budget_fit(
    summary: &HubModelSummary,
    model_bytes: u64,
    target_bytes: u64,
    dense_util: f64,
) -> f64 {
    if is_strata_pack_summary(summary) {
        if target_bytes >= STRATA_PACK_RESIDENT_BYTES {
            let cache_budget = target_bytes.saturating_sub(STRATA_PACK_RESIDENT_BYTES);
            let streamable_span = model_bytes
                .saturating_sub(STRATA_PACK_RESIDENT_BYTES)
                .max(1);
            let headroom = (u64_to_f64(cache_budget) / u64_to_f64(streamable_span)).clamp(0.0, 1.0);
            return (FIT_STRATA_STREAM_MIN_SCORE
                + (FIT_STRATA_STREAM_MAX_SCORE - FIT_STRATA_STREAM_MIN_SCORE) * headroom)
                .clamp(0.0, 1.0);
        }
        let resident_excess = (u64_to_f64(STRATA_PACK_RESIDENT_BYTES) / u64_to_f64(target_bytes))
            - FIT_TIGHT_MAX_UTIL;
        return (FIT_AT_CAPACITY_SCORE * (-FIT_OVER_BUDGET_DECAY_RATE * resident_excess).exp())
            .clamp(0.0, FIT_AT_CAPACITY_SCORE);
    }
    let excess = (dense_util - FIT_TIGHT_MAX_UTIL).max(0.0);
    let resident_decay = (FIT_AT_CAPACITY_SCORE * (-FIT_OVER_BUDGET_DECAY_RATE * excess).exp())
        .clamp(0.0, FIT_AT_CAPACITY_SCORE);
    if is_sparse_moe_summary(summary) {
        let stream_excess =
            ((u64_to_f64(model_bytes) / u64_to_f64(target_bytes)) - FIT_TIGHT_MAX_UTIL).max(0.0);
        let streamed = (FIT_STREAMED_MOE_BASE
            * (-FIT_STREAMED_MOE_DECAY_RATE * stream_excess).exp())
        .clamp(0.0, FIT_STREAMED_MOE_BASE);
        resident_decay.max(streamed)
    } else {
        resident_decay
    }
}

#[must_use]
fn score_small_vram_discrete_fit(
    summary: &HubModelSummary,
    model_bytes: u64,
    vram_bytes: u64,
) -> f64 {
    let required_bytes = dense_resident_ram_bytes(model_bytes);
    let vram_util = u64_to_f64(required_bytes) / u64_to_f64(vram_bytes);
    if vram_util <= FIT_TIGHT_MAX_UTIL {
        return score_resident_utilization(summary, vram_util, model_bytes, false);
    }
    if is_sparse_moe_summary(summary) {
        let active_bytes = estimate_active_moe_bytes(summary, model_bytes);
        let active_vram_ratio = u64_to_f64(active_bytes) / u64_to_f64(vram_bytes);
        if active_vram_ratio <= FIT_TIGHT_MAX_UTIL {
            let active_headroom = (1.0 - active_vram_ratio).clamp(0.0, 1.0);
            let vram_coverage =
                (u64_to_f64(vram_bytes) / u64_to_f64(required_bytes)).clamp(0.0, 1.0);
            let blend = DISCRETE_MOE_HEADROOM_SHARE * active_headroom
                + (1.0 - DISCRETE_MOE_HEADROOM_SHARE) * vram_coverage;
            return (FIT_DISCRETE_MOE_LOW_ACTIVE_FLOOR
                + (FIT_DISCRETE_MOE_LOW_ACTIVE_CEIL - FIT_DISCRETE_MOE_LOW_ACTIVE_FLOOR) * blend)
                .clamp(0.0, 1.0);
        }
        let active_excess = active_vram_ratio - FIT_TIGHT_MAX_UTIL;
        return (FIT_DISCRETE_MOE_LOW_ACTIVE_FLOOR
            * (-FIT_DISCRETE_GTT_DENSE_DECAY_RATE * active_excess).exp())
        .clamp(0.0, FIT_DISCRETE_MOE_LOW_ACTIVE_FLOOR);
    }
    let spill_ratio = vram_util - FIT_TIGHT_MAX_UTIL;
    (FIT_DISCRETE_GTT_DENSE_CEILING * (-FIT_DISCRETE_GTT_DENSE_DECAY_RATE * spill_ratio).exp())
        .clamp(0.0, FIT_DISCRETE_GTT_DENSE_CEILING)
}

#[must_use]
fn compute_fit_component(summary: &HubModelSummary, ctx: &OptimalRankContext) -> f64 {
    let Some(profile) = ctx.hardware_fit_profile() else {
        return FIT_NO_BUDGET_NEUTRAL_SCORE;
    };
    let Some(model_bytes) = estimated_model_ram_bytes(summary) else {
        return FIT_UNKNOWN_SIZE_SCORE;
    };

    if let Some(vram_bytes) = profile.small_discrete_vram_bytes() {
        if model_bytes <= profile.usable_ram_bytes {
            return score_small_vram_discrete_fit(summary, model_bytes, vram_bytes);
        }
        let host_util = u64_to_f64(model_bytes) / u64_to_f64(profile.usable_ram_bytes);
        return score_over_budget_fit(summary, model_bytes, profile.usable_ram_bytes, host_util);
    }

    if profile.is_mobile_unified_host() && !is_strata_pack_summary(summary) {
        let effective_budget = profile.effective_dense_ram_bytes().max(1);
        let required_bytes = dense_resident_ram_bytes(model_bytes);
        let util = u64_to_f64(required_bytes) / u64_to_f64(effective_budget);
        if util <= FIT_TIGHT_MAX_UTIL {
            return score_resident_utilization(summary, util, model_bytes, false);
        }
        return score_over_budget_fit(summary, model_bytes, profile.usable_ram_bytes, util);
    }

    let target_bytes = profile.usable_ram_bytes;
    let util = u64_to_f64(model_bytes) / u64_to_f64(target_bytes);
    if util <= FIT_TIGHT_MAX_UTIL {
        let is_large_budget = target_bytes >= FIT_LARGE_BUDGET_BYTES
            || ctx.cluster_node_count > DEFAULT_CLUSTER_NODE_COUNT;
        return score_resident_utilization(summary, util, model_bytes, is_large_budget);
    }
    score_over_budget_fit(summary, model_bytes, target_bytes, util)
}

#[cfg(test)]
mod tests;

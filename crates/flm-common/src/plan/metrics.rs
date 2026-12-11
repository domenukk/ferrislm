//! Sampled dispersion, expert-cache hit-rate distribution, and operating-point attribution types.

use serde::{Deserialize, Serialize};

use super::{ExecutionClass, HostTier};

/// Dispersion of a sampled metric (`docs/design/conformance_and_benchmarks.md` §9.11.2, §9.11.5).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Dispersion {
    /// Number of retained samples this summary is computed from.
    pub n: u32,
    /// 50th percentile (median).
    pub median: f64,
    /// 5th percentile.
    pub p05: f64,
    /// 95th percentile.
    pub p95: f64,
    /// Smallest retained sample.
    pub min: f64,
    /// Largest retained sample.
    pub max: f64,
    /// Interquartile range (`p75 - p25`).
    pub iqr: f64,
}

/// Measured expert-cache hit rate (`h`) distribution over decode tokens (`docs/design/conformance_and_benchmarks.md` §9.13.3, `L79.C.2`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MeasuredHitRateDistribution {
    /// Number of per-token samples (`n`).
    pub n: u32,
    /// 10th percentile hit rate (`p10`).
    pub p10: f64,
    /// 50th percentile / median hit rate (`p50`).
    pub p50: f64,
    /// 90th percentile hit rate (`p90`).
    pub p90: f64,
    /// Canonical `[p10, p50, p90]` quantile distribution array (`§9.13.3`).
    pub quantiles: [f64; 3],
    /// 50th percentile (`median == p50`).
    pub median: f64,
    /// 5th percentile (`p05`).
    pub p05: f64,
    /// 95th percentile (`p95`).
    pub p95: f64,
    /// Minimum per-token hit rate observed.
    pub min: f64,
    /// Maximum per-token hit rate observed.
    pub max: f64,
    /// Interquartile range (`p75 - p25`).
    pub iqr: f64,
    /// Whole-run cumulative counter ratio (`total_hits / (total_hits + total_misses)`).
    pub cumulative_h: f64,
    /// 20-bucket histogram of `h_t` over `[0.0, 1.0]`.
    pub histogram_20: [u32; 20],
    /// First token index at which cumulative `h` exceeds 90% of its final value.
    pub warmup_token_index: Option<usize>,
    /// Total cache hits recorded across the measured window.
    pub total_hits: u64,
    /// Total cache misses recorded across the measured window.
    pub total_misses: u64,
    /// Per-token hit rate samples `h_t`.
    #[serde(default)]
    pub per_token_h: Vec<f64>,
}

/// The `DESIGN.md` §1.6 operating point a measurement was taken at (`docs/design/conformance_and_benchmarks.md` §9.12.1, `L79.C.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperatingPoint {
    /// `S` streamed MoE, `R` resident MoE, or `D` dense (`DESIGN.md` §1.6.1).
    pub execution_class: ExecutionClass,
    /// `T0`–`T3`, derived from measured device memory, never from a marketing name (`DESIGN.md` §1.6.3).
    pub host_tier: HostTier,
    /// The measured byte count the tier was derived from, so the derivation can be re-checked.
    pub tier_basis_bytes: u64,
    /// Slot-pool capacity in expert bundles, as resolved (not as requested).
    pub slot_pool_size: u32,
    /// Prerouter prefetch depth in layers; `None` when the prerouter is disabled.
    pub prefetch_depth: Option<u32>,
    /// KV cache budget in tokens.
    pub kv_budget_tokens: u32,
    /// Measured expert-cache hit rate over the run, as a distribution (§9.13).
    pub measured_h: MeasuredHitRateDistribution,
}

impl Default for OperatingPoint {
    fn default() -> Self {
        Self {
            execution_class: ExecutionClass::StreamedMoe,
            host_tier: HostTier::T0,
            tier_basis_bytes: 0,
            slot_pool_size: 0,
            prefetch_depth: None,
            kv_budget_tokens: 0,
            measured_h: MeasuredHitRateDistribution::default(),
        }
    }
}

impl OperatingPoint {
    /// Returns true when all required attribution fields (`tier_basis_bytes`, `kv_budget_tokens`, and MoE `slot_pool_size`) are populated.
    #[must_use]
    pub const fn is_populated(&self) -> bool {
        let slots_valid = match self.execution_class {
            ExecutionClass::Dense => self.slot_pool_size == 0,
            ExecutionClass::StreamedMoe
            | ExecutionClass::ResidentMoe
            | ExecutionClass::TrainLora => self.slot_pool_size > 0,
        };
        self.tier_basis_bytes > 0 && self.kv_budget_tokens > 0 && slots_valid
    }
}

//! Adaptive prefill chunk sizing from measured per-chunk wall latency (`L153.H.5`).

use std::time::Duration;

use crate::prefill::PrefillChunkSize;

/// Default minimum prefill chunk size in tokens (`64`) (`L153.H.5`).
pub const DEFAULT_MIN_PREFILL_CHUNK_TOKENS: usize = 64;
/// Default initial prefill chunk size in tokens (`256`) before device latency calibration (`L153.H.5`).
pub const DEFAULT_INITIAL_PREFILL_CHUNK_TOKENS: usize = 256;
/// Default maximum prefill chunk size in tokens (`2048`) from the memory budget (`L153.H.5`).
pub const DEFAULT_MAX_BUDGET_CHUNK_TOKENS: usize = flm_common::MemoryBudget::DEFAULT_PREFILL_CHUNK;
/// Default target wall-clock latency per prefill chunk in milliseconds (`50.0` ms) (`L153.H.5`).
pub const DEFAULT_TARGET_CHUNK_LATENCY_MS: f64 = 50.0;
/// Default EWMA smoothing factor for per-token prefill throughput (`0.5`) (`L153.H.5`).
pub const DEFAULT_THROUGHPUT_EWMA_ALPHA: f64 = 0.5;

const MILLIS_PER_SEC: f64 = 1_000.0;
const MIN_OBSERVED_LATENCY_MS: f64 = 1e-3;
const SCALE_UP_FACTOR: usize = 2;
const SCALE_DOWN_DIVISOR: usize = 2;
const CONVERGENCE_LOWER_RATIO: f64 = 0.55;
const CONVERGENCE_UPPER_RATIO: f64 = 1.15;
/// A halved chunk whose per-token rate falls below this fraction of the larger chunk's rate is
/// dominated by fixed per-chunk cost (streamed weights or experts, dispatch overhead): shrinking
/// further only multiplies that cost, so the controller reverts and pins the larger size.
const THROUGHPUT_REGRESSION_RATIO: f64 = 0.85;
const ERR_INVALID_MIN_CHUNK: &str = "AdaptiveChunkConfig min_chunk_tokens must be non-zero";
const ERR_INVALID_MAX_CHUNK: &str =
    "AdaptiveChunkConfig max_budget_chunk_tokens must be >= min_chunk_tokens";
const ERR_INVALID_TARGET_LATENCY: &str =
    "AdaptiveChunkConfig target_chunk_latency_ms must be finite and > 0.0";
const ERR_INVALID_EWMA_ALPHA: &str = "AdaptiveChunkConfig ewma_alpha must be in (0.0, 1.0]";
const ERR_ZERO_OBSERVED_TOKENS: &str = "Observed prefill chunk token count must be non-zero";

/// Direction of chunk size adjustment on a single controller step (`L153.H.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveChunkAdjustment {
    /// Chunk size was increased toward the memory budget ceiling.
    ScaledUp,
    /// Chunk size was decreased to stay within the per-chunk latency target.
    ScaledDown,
    /// Chunk size met the target latency band (or hit a bound) and remained unchanged.
    Converged,
}

/// Configuration for [`AdaptivePrefillChunkController`] (`L153.H.5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveChunkConfig {
    /// Minimum chunk size in tokens (`>= 1`, typically `64`).
    pub min_chunk_tokens: usize,
    /// Initial chunk size in tokens before observations (`min_chunk_tokens..=max_budget_chunk_tokens`).
    pub initial_chunk_tokens: usize,
    /// Maximum chunk size in tokens allowed by the memory budget (`<= MemoryBudget.prefill_chunk`).
    pub max_budget_chunk_tokens: usize,
    /// Target per-chunk wall latency in milliseconds.
    pub target_chunk_latency_ms: f64,
    /// EWMA weight `(0.0, 1.0]` applied to newly measured throughput samples.
    pub ewma_alpha: f64,
}

impl Default for AdaptiveChunkConfig {
    fn default() -> Self {
        Self {
            min_chunk_tokens: DEFAULT_MIN_PREFILL_CHUNK_TOKENS,
            initial_chunk_tokens: DEFAULT_INITIAL_PREFILL_CHUNK_TOKENS,
            max_budget_chunk_tokens: DEFAULT_MAX_BUDGET_CHUNK_TOKENS,
            target_chunk_latency_ms: DEFAULT_TARGET_CHUNK_LATENCY_MS,
            ewma_alpha: DEFAULT_THROUGHPUT_EWMA_ALPHA,
        }
    }
}

impl AdaptiveChunkConfig {
    /// Build an [`AdaptiveChunkConfig`] bounded by a [`flm_common::MemoryBudget`] (`L153.H.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `budget.prefill_chunk == 0` or latency is invalid.
    pub fn from_memory_budget(
        budget: &flm_common::MemoryBudget,
        target_chunk_latency_ms: f64,
    ) -> flm_common::Result<Self> {
        let max_budget_chunk_tokens = budget.prefill_chunk;
        let min_chunk_tokens = DEFAULT_MIN_PREFILL_CHUNK_TOKENS.min(max_budget_chunk_tokens);
        let initial_chunk_tokens =
            DEFAULT_INITIAL_PREFILL_CHUNK_TOKENS.clamp(min_chunk_tokens, max_budget_chunk_tokens);
        let cfg = Self {
            min_chunk_tokens,
            initial_chunk_tokens,
            max_budget_chunk_tokens,
            target_chunk_latency_ms,
            ewma_alpha: DEFAULT_THROUGHPUT_EWMA_ALPHA,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Build an [`AdaptiveChunkConfig`] seeded from an active [`PrefillChunkSize`] (`L153.H.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if the resulting bounds fail validation.
    pub fn for_driver_chunk_size(driver_chunk: PrefillChunkSize) -> flm_common::Result<Self> {
        let initial_chunk_tokens = driver_chunk.get();
        let min_chunk_tokens = DEFAULT_MIN_PREFILL_CHUNK_TOKENS.min(initial_chunk_tokens);
        let max_budget_chunk_tokens = if initial_chunk_tokens < DEFAULT_INITIAL_PREFILL_CHUNK_TOKENS
        {
            initial_chunk_tokens
        } else {
            DEFAULT_MAX_BUDGET_CHUNK_TOKENS.max(initial_chunk_tokens)
        };
        let cfg = Self {
            min_chunk_tokens,
            initial_chunk_tokens,
            max_budget_chunk_tokens,
            target_chunk_latency_ms: DEFAULT_TARGET_CHUNK_LATENCY_MS,
            ewma_alpha: DEFAULT_THROUGHPUT_EWMA_ALPHA,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate configuration invariants.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if any bound or parameter is invalid.
    pub fn validate(&self) -> flm_common::Result<()> {
        if self.min_chunk_tokens == 0 {
            return Err(flm_common::Error::Config(ERR_INVALID_MIN_CHUNK.to_owned()));
        }
        if self.max_budget_chunk_tokens < self.min_chunk_tokens {
            return Err(flm_common::Error::Config(ERR_INVALID_MAX_CHUNK.to_owned()));
        }
        if !self.target_chunk_latency_ms.is_finite() || self.target_chunk_latency_ms <= 0.0 {
            return Err(flm_common::Error::Config(
                ERR_INVALID_TARGET_LATENCY.to_owned(),
            ));
        }
        if !self.ewma_alpha.is_finite() || self.ewma_alpha <= 0.0 || self.ewma_alpha > 1.0 {
            return Err(flm_common::Error::Config(ERR_INVALID_EWMA_ALPHA.to_owned()));
        }
        Ok(())
    }
}

/// Outcome of a single [`AdaptivePrefillChunkController::observe_chunk_latency`] step (`L153.H.5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveChunkStepOutcome {
    /// Chunk size before this observation.
    pub previous_chunk_size: PrefillChunkSize,
    /// Updated chunk size selected for the next prefill chunk.
    pub next_chunk_size: PrefillChunkSize,
    /// Direction of adjustment applied on this step.
    pub adjustment: AdaptiveChunkAdjustment,
    /// Smoothed throughput in tokens per millisecond.
    pub smoothed_tokens_per_ms: f64,
    /// Estimated wall latency in milliseconds for `next_chunk_size`.
    pub estimated_next_latency_ms: f64,
}

impl AdaptiveChunkStepOutcome {
    /// Return the updated [`PrefillChunkSize`].
    #[must_use]
    pub const fn chunk_size(&self) -> PrefillChunkSize {
        self.next_chunk_size
    }
}

/// Feedback controller that adapts [`PrefillChunkSize`] to measured per-chunk latency (`L153.H.5`).
#[derive(Debug, Clone)]
pub struct AdaptivePrefillChunkController {
    config: AdaptiveChunkConfig,
    current_chunk_size: PrefillChunkSize,
    smoothed_tokens_per_ms: Option<f64>,
    observations: u64,
    /// `(chunk_tokens, tokens_per_ms)` of the last full-size chunk observation.
    last_full_chunk: Option<(usize, f64)>,
    /// Learned lower bound: halving below this size was measured to lose throughput.
    throughput_floor_tokens: usize,
}

impl AdaptivePrefillChunkController {
    /// Create a new [`AdaptivePrefillChunkController`] from `config`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `config` fails validation.
    pub fn new(config: AdaptiveChunkConfig) -> flm_common::Result<Self> {
        config.validate()?;
        let clamped = config
            .initial_chunk_tokens
            .clamp(config.min_chunk_tokens, config.max_budget_chunk_tokens);
        Ok(Self {
            config,
            current_chunk_size: PrefillChunkSize::new(clamped)?,
            smoothed_tokens_per_ms: None,
            observations: 0,
            last_full_chunk: None,
            throughput_floor_tokens: config.min_chunk_tokens,
        })
    }
    /// Return the currently selected [`PrefillChunkSize`].
    #[must_use]
    pub const fn current_chunk_size(&self) -> PrefillChunkSize {
        self.current_chunk_size
    }
    /// Return the controller configuration.
    #[must_use]
    pub const fn config(&self) -> &AdaptiveChunkConfig {
        &self.config
    }
    /// Return the total number of latency observations recorded.
    #[must_use]
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Synchronize controller bounds with a [`PrefillChunkSize`] or active configuration override (`L153.H.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if the configuration fails validation.
    pub fn sync_driver_chunk_size(
        &mut self,
        driver_chunk: PrefillChunkSize,
    ) -> flm_common::Result<()> {
        let cfg = match active_adaptive_chunk_config_override() {
            Some(override_cfg) => override_cfg,
            None => AdaptiveChunkConfig::for_driver_chunk_size(driver_chunk)?,
        };
        cfg.validate()?;
        let clamped = cfg
            .initial_chunk_tokens
            .clamp(cfg.min_chunk_tokens, cfg.max_budget_chunk_tokens);
        self.config = cfg;
        self.current_chunk_size = PrefillChunkSize::new(clamped)?;
        self.smoothed_tokens_per_ms = None;
        self.last_full_chunk = None;
        self.throughput_floor_tokens = cfg.min_chunk_tokens;
        Ok(())
    }

    /// Observe a completed prefill chunk of `tokens` taking `duration` and update the chunk size.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `tokens == 0`.
    pub fn observe_chunk_latency(
        &mut self,
        tokens: usize,
        duration: Duration,
    ) -> flm_common::Result<AdaptiveChunkStepOutcome> {
        if tokens == 0 {
            return Err(flm_common::Error::Config(
                ERR_ZERO_OBSERVED_TOKENS.to_owned(),
            ));
        }
        let elapsed_ms = (duration.as_secs_f64() * MILLIS_PER_SEC).max(MIN_OBSERVED_LATENCY_MS);
        let tokens_f64 = usize_tokens_to_f64(tokens);
        let instant_rate = tokens_f64 / elapsed_ms;
        if let Some(outcome) = self.revert_throughput_regression(tokens, instant_rate)? {
            return Ok(outcome);
        }
        let smoothed_rate = match self.smoothed_tokens_per_ms {
            Some(prev) => {
                self.config.ewma_alpha * instant_rate + (1.0 - self.config.ewma_alpha) * prev
            }
            None => instant_rate,
        };
        self.smoothed_tokens_per_ms = Some(smoothed_rate);
        self.observations = self.observations.saturating_add(1);
        let previous_chunk_size = self.current_chunk_size;
        let current_tokens = previous_chunk_size.get();
        let current_tokens_f64 = usize_tokens_to_f64(current_tokens);
        let projected_ms = current_tokens_f64 / smoothed_rate;
        let target_ms = self.config.target_chunk_latency_ms;
        let min_tokens = self.throughput_floor_tokens.clamp(
            self.config.min_chunk_tokens,
            self.config.max_budget_chunk_tokens,
        );
        let ideal_tokens = round_f64_clamped_usize(
            smoothed_rate * target_ms,
            min_tokens,
            self.config.max_budget_chunk_tokens,
        );
        let ideal_pow2 = snap_to_power_of_two_in_bounds(
            ideal_tokens,
            min_tokens,
            self.config.max_budget_chunk_tokens,
        );
        let next_tokens = if projected_ms > target_ms * CONVERGENCE_UPPER_RATIO {
            current_tokens
                .checked_div(SCALE_DOWN_DIVISOR)
                .unwrap_or(min_tokens)
                .max(ideal_pow2)
                .clamp(min_tokens.min(current_tokens), current_tokens)
        } else if projected_ms < target_ms * CONVERGENCE_LOWER_RATIO {
            current_tokens
                .saturating_mul(SCALE_UP_FACTOR)
                .min(ideal_pow2)
                .clamp(current_tokens, self.config.max_budget_chunk_tokens)
        } else {
            current_tokens
        };
        let adjustment = match next_tokens.cmp(&current_tokens) {
            std::cmp::Ordering::Greater => AdaptiveChunkAdjustment::ScaledUp,
            std::cmp::Ordering::Less => AdaptiveChunkAdjustment::ScaledDown,
            std::cmp::Ordering::Equal => AdaptiveChunkAdjustment::Converged,
        };
        let next_chunk_size = PrefillChunkSize::new(next_tokens)?;
        self.current_chunk_size = next_chunk_size;
        if tokens >= current_tokens {
            self.last_full_chunk = Some((current_tokens, instant_rate));
        }
        let next_tokens_f64 = usize_tokens_to_f64(next_tokens);
        Ok(AdaptiveChunkStepOutcome {
            previous_chunk_size,
            next_chunk_size,
            adjustment,
            smoothed_tokens_per_ms: smoothed_rate,
            estimated_next_latency_ms: next_tokens_f64 / smoothed_rate,
        })
    }
}

#[must_use]
fn usize_tokens_to_f64(tokens: usize) -> f64 {
    u32::try_from(tokens).map_or_else(|_overflow| f64::from(u32::MAX), f64::from)
}

impl AdaptivePrefillChunkController {
    /// Undo a scale-down that lost throughput (fixed per-chunk cost dominates) and pin the larger
    /// chunk as the floor for the rest of this controller's lifetime. Partial (tail) chunks are
    /// never compared because their fixed cost is amortized over fewer tokens by construction.
    fn revert_throughput_regression(
        &mut self,
        tokens: usize,
        instant_rate: f64,
    ) -> flm_common::Result<Option<AdaptiveChunkStepOutcome>> {
        let current_tokens = self.current_chunk_size.get();
        let Some((prev_tokens, prev_rate)) = self.last_full_chunk else {
            return Ok(None);
        };
        if tokens < current_tokens
            || prev_tokens <= current_tokens
            || instant_rate >= prev_rate * THROUGHPUT_REGRESSION_RATIO
        {
            return Ok(None);
        }
        let previous_chunk_size = self.current_chunk_size;
        let next_chunk_size = PrefillChunkSize::new(prev_tokens)?;
        self.throughput_floor_tokens = prev_tokens;
        self.current_chunk_size = next_chunk_size;
        self.smoothed_tokens_per_ms = Some(prev_rate);
        self.last_full_chunk = Some((prev_tokens, prev_rate));
        self.observations = self.observations.saturating_add(1);
        let prev_tokens_f64 = usize_tokens_to_f64(prev_tokens);
        Ok(Some(AdaptiveChunkStepOutcome {
            previous_chunk_size,
            next_chunk_size,
            adjustment: AdaptiveChunkAdjustment::ScaledUp,
            smoothed_tokens_per_ms: prev_rate,
            estimated_next_latency_ms: prev_tokens_f64 / prev_rate,
        }))
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ADAPTIVE_CHUNK_CONFIG_OVERRIDE: std::cell::Cell<Option<AdaptiveChunkConfig>> = const { std::cell::Cell::new(None) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static LAST_PREFILL_ADAPTIVE_CHUNK_SIZES: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Set or clear a thread-local [`AdaptiveChunkConfig`] override for engine prefill (`L153.H.5`).
pub fn set_prefill_adaptive_chunk_config_override(config: Option<AdaptiveChunkConfig>) {
    ADAPTIVE_CHUNK_CONFIG_OVERRIDE.with(|cell| cell.set(config));
}

/// Return the active thread-local [`AdaptiveChunkConfig`] override, if any (`L153.H.5`).
#[must_use]
pub fn active_adaptive_chunk_config_override() -> Option<AdaptiveChunkConfig> {
    ADAPTIVE_CHUNK_CONFIG_OVERRIDE.with(std::cell::Cell::get)
}

/// Return the maximum allowed chunk tokens under the active adaptive chunk configuration (`L153.H.5`).
#[must_use]
pub fn active_adaptive_chunk_max_tokens() -> usize {
    active_adaptive_chunk_config_override().map_or_else(
        || AdaptiveChunkConfig::default().max_budget_chunk_tokens,
        |cfg| cfg.max_budget_chunk_tokens,
    )
}

/// Record an executed adaptive chunk size into the thread-local log (`L153.H.5`).
pub fn record_observed_adaptive_chunk_size(tokens: usize) {
    LAST_PREFILL_ADAPTIVE_CHUNK_SIZES.with(|slot| slot.borrow_mut().push(tokens));
}

/// Clear the thread-local log of executed adaptive chunk sizes (`L153.H.5`).
pub fn clear_last_prefill_adaptive_chunk_sizes() {
    LAST_PREFILL_ADAPTIVE_CHUNK_SIZES.with(|slot| slot.borrow_mut().clear());
}

/// Return the sequence of chunk token lengths executed during the most recent `run_gpu_batched` call (`L153.H.5`).
#[must_use]
pub fn last_prefill_adaptive_chunk_sizes() -> Vec<usize> {
    LAST_PREFILL_ADAPTIVE_CHUNK_SIZES.with(|slot| slot.borrow().clone())
}

#[must_use]
fn round_f64_clamped_usize(val: f64, min_bound: usize, max_bound: usize) -> usize {
    let lower_f64 = match u32::try_from(min_bound) {
        Ok(v) => f64::from(v),
        Err(_err) => f64::from(u32::MAX),
    };
    if !val.is_finite() || val <= lower_f64 {
        return min_bound;
    }
    let upper_f64 = match u32::try_from(max_bound) {
        Ok(v) => f64::from(v),
        Err(_err) => f64::from(u32::MAX),
    };
    if val >= upper_f64 {
        return max_bound;
    }
    let rounded = val.round();
    let mut lo = min_bound;
    let mut hi = max_bound;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let midpoint_f64 = match u32::try_from(mid) {
            Ok(v) => f64::from(v),
            Err(_err) => f64::from(u32::MAX),
        };
        if midpoint_f64 <= rounded {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[must_use]
const fn snap_to_power_of_two_in_bounds(value: usize, min_bound: usize, max_bound: usize) -> usize {
    let clamped = if value < min_bound {
        min_bound
    } else if value > max_bound {
        max_bound
    } else {
        value
    };
    let next_pow2 = clamped.next_power_of_two();
    let prev_pow2 = if next_pow2 == clamped {
        clamped
    } else {
        next_pow2 >> 1
    };
    let candidate = if prev_pow2 >= min_bound {
        prev_pow2
    } else {
        next_pow2
    };
    if candidate > max_bound {
        max_bound
    } else {
        candidate
    }
}

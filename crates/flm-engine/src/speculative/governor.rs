//! Dynamic Entropy-Adaptive Speculative Draft Length Governor (`Track L152.C.2`).
//!
//! Provides [`AdaptiveDraftGovernor`], which dynamically adjusts the speculative draft
//! length $N \in [1, 8]$ based on an Exponentially Weighted Moving Average (EWMA) of
//! empirical acceptance rate and Shannon token transition entropy.
//!
//! When entropy is low and acceptance rate is high (e.g. deterministic boilerplate,
//! markdown syntax, indentations), draft length scales up toward 8 to maximize token throughput.
//! When entropy is high or draft acceptance collapses (e.g. creative generation, code branch logic),
//! draft length dynamically contracts to 1, eliminating wasted target-model verification cycles.

use serde::{Deserialize, Serialize};

/// Default minimum speculative draft length ($N_{\min} = 1$).
pub const DEFAULT_MIN_DRAFT_LEN: usize = 1;

/// Default maximum speculative draft length ($N_{\max} = 8$).
pub const DEFAULT_MAX_DRAFT_LEN: usize = 8;

/// Default initial speculative draft length (`N_0 = 4`).
pub const DEFAULT_INITIAL_DRAFT_LEN: usize = 4;

/// Default EWMA smoothing factor for acceptance rate ($\alpha = 0.15$).
pub const DEFAULT_ACCEPTANCE_EWMA_ALPHA: f64 = 0.15;

/// Default EWMA smoothing factor for transition entropy ($\alpha = 0.15$).
pub const DEFAULT_ENTROPY_EWMA_ALPHA: f64 = 0.15;

/// Acceptance rate threshold above which draft length scales up ($0.80$).
pub const DEFAULT_HIGH_ACCEPTANCE_THRESHOLD: f64 = 0.80;

/// Acceptance rate threshold below which draft length contracts ($0.30$).
pub const DEFAULT_LOW_ACCEPTANCE_THRESHOLD: f64 = 0.30;

/// Transition entropy in nats above which draft length contracts ($2.20$).
pub const DEFAULT_HIGH_ENTROPY_THRESHOLD_NATS: f64 = 2.20;

/// Transition entropy in nats below which draft length scales up ($0.80$).
pub const DEFAULT_LOW_ENTROPY_THRESHOLD_NATS: f64 = 0.80;

/// Configuration for the [`AdaptiveDraftGovernor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GovernorConfig {
    /// Minimum speculative draft length (inclusive, $\ge 1$).
    pub min_draft_len: usize,
    /// Maximum speculative draft length (inclusive, $\le 16$).
    pub max_draft_len: usize,
    /// Initial speculative draft length before warmup observations.
    pub initial_draft_len: usize,
    /// EWMA decay factor for empirical acceptance rate $\in (0, 1]$.
    pub acceptance_alpha: f64,
    /// EWMA decay factor for Shannon transition entropy $\in (0, 1]$.
    pub entropy_alpha: f64,
    /// High acceptance threshold for scaling up draft length.
    pub high_acceptance_threshold: f64,
    /// Low acceptance threshold for scaling down draft length.
    pub low_acceptance_threshold: f64,
    /// High entropy threshold in nats for contracting draft length.
    pub high_entropy_threshold_nats: f64,
    /// Low entropy threshold in nats for expanding draft length.
    pub low_entropy_threshold_nats: f64,
}

impl Default for GovernorConfig {
    fn default() -> Self {
        Self {
            min_draft_len: DEFAULT_MIN_DRAFT_LEN,
            max_draft_len: DEFAULT_MAX_DRAFT_LEN,
            initial_draft_len: DEFAULT_INITIAL_DRAFT_LEN,
            acceptance_alpha: DEFAULT_ACCEPTANCE_EWMA_ALPHA,
            entropy_alpha: DEFAULT_ENTROPY_EWMA_ALPHA,
            high_acceptance_threshold: DEFAULT_HIGH_ACCEPTANCE_THRESHOLD,
            low_acceptance_threshold: DEFAULT_LOW_ACCEPTANCE_THRESHOLD,
            high_entropy_threshold_nats: DEFAULT_HIGH_ENTROPY_THRESHOLD_NATS,
            low_entropy_threshold_nats: DEFAULT_LOW_ENTROPY_THRESHOLD_NATS,
        }
    }
}

/// Dynamic entropy-adaptive speculative draft length governor (`L152.C.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveDraftGovernor {
    config: GovernorConfig,
    current_draft_length: usize,
    acceptance_rate_ewma: f64,
    transition_entropy_ewma: f64,
    total_proposed_drafts: u64,
    total_accepted_drafts: u64,
    total_speculative_rounds: u64,
    frozen_length: Option<usize>,
}

impl Default for AdaptiveDraftGovernor {
    fn default() -> Self {
        Self::new(GovernorConfig::default())
    }
}

static LAST_GOVERNOR_DRAFT_LEN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(DEFAULT_INITIAL_DRAFT_LEN);

/// Returns the most recently updated speculative governor draft length $N$ (`L152.C.2`).
#[must_use]
pub fn last_governor_draft_len() -> usize {
    LAST_GOVERNOR_DRAFT_LEN.load(std::sync::atomic::Ordering::Relaxed)
}

impl AdaptiveDraftGovernor {
    /// Create a new [`AdaptiveDraftGovernor`] with the specified configuration.
    #[must_use]
    pub fn new(config: GovernorConfig) -> Self {
        let current_draft_length = config
            .initial_draft_len
            .clamp(config.min_draft_len, config.max_draft_len);
        LAST_GOVERNOR_DRAFT_LEN.store(current_draft_length, std::sync::atomic::Ordering::Relaxed);
        Self {
            config,
            current_draft_length,
            acceptance_rate_ewma: 0.70,
            transition_entropy_ewma: 1.00,
            total_proposed_drafts: 0,
            total_accepted_drafts: 0,
            total_speculative_rounds: 0,
            frozen_length: None,
        }
    }

    /// Current adaptive draft length $N \in [\text{min\_draft\_len}, \text{max\_draft\_len}]$.
    #[must_use]
    pub const fn current_draft_length(&self) -> usize {
        if let Some(frozen) = self.frozen_length {
            frozen
        } else {
            self.current_draft_length
        }
    }

    /// Expose metric `flm_spec_decode_governor_draft_len` for telemetry and Prometheus exporters.
    #[must_use]
    pub const fn flm_spec_decode_governor_draft_len(&self) -> usize {
        self.current_draft_length()
    }

    /// Current smoothed acceptance rate EWMA $\in [0.0, 1.0]$.
    #[must_use]
    pub const fn acceptance_rate_ewma(&self) -> f64 {
        self.acceptance_rate_ewma
    }

    /// Current smoothed transition entropy EWMA in nats.
    #[must_use]
    pub const fn transition_entropy_ewma(&self) -> f64 {
        self.transition_entropy_ewma
    }

    /// Total proposed draft tokens recorded across all rounds.
    #[must_use]
    pub const fn total_proposed_drafts(&self) -> u64 {
        self.total_proposed_drafts
    }

    /// Total accepted draft tokens recorded across all rounds.
    #[must_use]
    pub const fn total_accepted_drafts(&self) -> u64 {
        self.total_accepted_drafts
    }

    /// Total speculative rounds recorded.
    #[must_use]
    pub const fn total_speculative_rounds(&self) -> u64 {
        self.total_speculative_rounds
    }

    /// Optional manual freeze for deterministic testing or Gate R verification.
    pub fn set_frozen_draft_length(&mut self, frozen: Option<usize>) {
        self.frozen_length = frozen;
        LAST_GOVERNOR_DRAFT_LEN.store(
            self.current_draft_length(),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Record a speculative draft verification step and dynamically adapt draft length.
    ///
    /// - `proposed`: Number of draft candidate tokens evaluated.
    /// - `accepted`: Number of draft candidate tokens accepted by the target verifier.
    /// - `logits`: Target model output logits for the last accepted position (used to compute Shannon entropy).
    pub fn record_draft_step(&mut self, proposed: usize, accepted: usize, logits: &[f32]) {
        self.total_speculative_rounds = self.total_speculative_rounds.saturating_add(1);
        self.total_proposed_drafts = self.total_proposed_drafts.saturating_add(proposed as u64);
        self.total_accepted_drafts = self.total_accepted_drafts.saturating_add(accepted as u64);

        let step_acceptance = if proposed == 0 {
            1.0
        } else {
            let acc_f64 =
                u32::try_from(accepted).map_or_else(|_err| f64::from(u32::MAX), f64::from);
            let prop_f64 =
                u32::try_from(proposed).map_or_else(|_err| f64::from(u32::MAX), f64::from);
            (acc_f64 / prop_f64).clamp(0.0, 1.0)
        };

        let step_entropy = if logits.is_empty() {
            self.transition_entropy_ewma
        } else {
            compute_shannon_entropy(logits)
        };

        let alpha_acc = self.config.acceptance_alpha.clamp(0.001, 1.0);
        self.acceptance_rate_ewma =
            (1.0 - alpha_acc) * self.acceptance_rate_ewma + alpha_acc * step_acceptance;

        let alpha_ent = self.config.entropy_alpha.clamp(0.001, 1.0);
        self.transition_entropy_ewma =
            (1.0 - alpha_ent) * self.transition_entropy_ewma + alpha_ent * step_entropy;

        if self.frozen_length.is_none() {
            self.adapt_draft_length();
        }
        LAST_GOVERNOR_DRAFT_LEN.store(
            self.current_draft_length(),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Internal adaptation heuristic balancing acceptance rate and transition entropy.
    fn adapt_draft_length(&mut self) {
        let is_high_acceptance = self.acceptance_rate_ewma >= self.config.high_acceptance_threshold;
        let is_low_entropy = self.transition_entropy_ewma <= self.config.low_entropy_threshold_nats;
        let is_low_acceptance = self.acceptance_rate_ewma <= self.config.low_acceptance_threshold;
        let is_high_entropy =
            self.transition_entropy_ewma >= self.config.high_entropy_threshold_nats;

        if is_low_acceptance || is_high_entropy {
            self.current_draft_length = self
                .current_draft_length
                .saturating_sub(1)
                .max(self.config.min_draft_len);
        } else if is_high_acceptance && is_low_entropy {
            self.current_draft_length = self
                .current_draft_length
                .saturating_add(1)
                .min(self.config.max_draft_len);
        }
    }

    /// Reset internal EWMA statistics and draft length to defaults.
    pub fn reset(&mut self) {
        self.current_draft_length = self
            .config
            .initial_draft_len
            .clamp(self.config.min_draft_len, self.config.max_draft_len);
        self.acceptance_rate_ewma = 0.70;
        self.transition_entropy_ewma = 1.00;
        self.total_proposed_drafts = 0;
        self.total_accepted_drafts = 0;
        self.total_speculative_rounds = 0;
        self.frozen_length = None;
        LAST_GOVERNOR_DRAFT_LEN.store(
            self.current_draft_length,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// Compute numerically stable Shannon entropy `H(p) = -sum(p_i * ln(p_i))` in nats from unnormalized logits.
#[must_use]
pub fn compute_shannon_entropy(logits: &[f32]) -> f64 {
    if logits.is_empty() {
        return 0.0;
    }
    let mut max_val = f32::NEG_INFINITY;
    for &val in logits {
        if val > max_val {
            max_val = val;
        }
    }
    if !max_val.is_finite() {
        return 0.0;
    }

    let mut sum_exp = 0.0f64;
    let mut sum_z_exp = 0.0f64;

    for &val in logits {
        let shifted = f64::from(val - max_val);
        let exp_val = shifted.exp();
        sum_exp += exp_val;
        sum_z_exp += shifted * exp_val;
    }

    if sum_exp <= 1e-12 {
        0.0
    } else {
        let log_sum_exp = sum_exp.ln();
        let entropy = log_sum_exp - (sum_z_exp / sum_exp);
        entropy.max(0.0)
    }
}

//! Default-on zero-VRAM Tier-0 speculative decoding (`PromptLookup` + `NgramSessionCache`)
//! coupled with [`SpeculativeDepthController`] (`L190.C`).
//!
//! Allocates `0` bytes of GPU VRAM (only a `64 KiB` L1-resident CPU [`NgramSessionCache`] plus
//! the zero-weight [`PromptLookupDrafter`]), backs off automatically to `depth = 0` on creative /
//! zero-hit prompts, and accelerates repetitive / code / edit / agentic prompts through
//! single-pass `M = K + 1` deferred-frontier GPU/CPU verification.

use std::sync::atomic::{AtomicBool, Ordering};

use super::{
    AcceptanceModel, CostModel, Drafter, NgramSessionCache, PromptLookupDrafter,
    SpeculativeDepthController,
};

/// Environment variable disabling default-on zero-VRAM Tier-0 speculative decoding (`--no-speculative`).
pub const ENV_NO_SPECULATIVE: &str = "FLM_NO_SPECULATIVE";

/// Default maximum lookahead draft tokens ($K = 6$) for zero-VRAM Tier-0 speculative decoding.
pub const DEFAULT_TIER0_SPECULATIVE_MAX_K: usize = 6;

const ENV_SPECULATIVE_ENABLED: &str = "FLM_SPECULATIVE_ENABLED";
const ENV_VAL_ZERO: &str = "0";
const ENV_VAL_ONE: &str = "1";
const ENV_VAL_TRUE: &str = "true";
const ENV_VAL_FALSE: &str = "false";

const TIER0_PROMPT_LOOKUP_MAX_N: usize = 4;
const TIER0_PROMPT_LOOKUP_MIN_N: usize = 2;
const TIER0_ACCEPTANCE_ALPHA: f64 = 0.25;
const TIER0_ACCEPTANCE_MIN_SAMPLES: u64 = 2;
const TIER0_INITIAL_ACCEPTANCE_RATE: f64 = 0.70;
const TIER0_PRIOR_BASE_COST_MS: f64 = 1.0;
const TIER0_PRIOR_PER_TOKEN_SLOPE_MS: f64 = 0.08;
const TIER0_COST_EWMA_ALPHA: f64 = 0.30;
const TIER0_COST_CLAMP_FRACTION: f64 = 0.25;

static TIER0_SPECULATIVE_DEFAULT_ENABLED: AtomicBool = AtomicBool::new(true);

/// Returns `true` when environment variables explicitly disable speculative decoding
/// (`FLM_NO_SPECULATIVE=1|true` or `FLM_SPECULATIVE_ENABLED=0|false`) (`L190.C`).
#[must_use]
pub(super) fn is_speculative_env_disabled() -> bool {
    std::env::var_os(ENV_NO_SPECULATIVE)
        .is_some_and(|v| v == ENV_VAL_ONE || v.eq_ignore_ascii_case(ENV_VAL_TRUE))
        || std::env::var_os(ENV_SPECULATIVE_ENABLED)
            .is_some_and(|v| v == ENV_VAL_ZERO || v.eq_ignore_ascii_case(ENV_VAL_FALSE))
}

/// Returns `true` when `FLM_SPECULATIVE_ENABLED=1|true` explicitly enables dispatch override (`L190.C`).
#[must_use]
pub(super) fn is_speculative_env_explicitly_enabled() -> bool {
    std::env::var_os(ENV_SPECULATIVE_ENABLED)
        .is_some_and(|v| v == ENV_VAL_ONE || v.eq_ignore_ascii_case(ENV_VAL_TRUE))
}

/// Enable or disable default-on zero-VRAM Tier-0 speculative decoding in
/// [`crate::Engine::generate_stream_constrained`] / [`crate::Engine::generate`] (`L190.C`).
pub fn set_tier0_speculative_default_enabled(enabled: bool) {
    TIER0_SPECULATIVE_DEFAULT_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Returns `true` when zero-VRAM Tier-0 speculative decoding (`PromptLookup` + `NgramSessionCache`
/// under [`SpeculativeDepthController`]) is active by default (`L190.C`).
///
/// Defaults to `true` unless disabled via [`set_tier0_speculative_default_enabled`] (`false`),
/// `FLM_NO_SPECULATIVE=1`, or `FLM_SPECULATIVE_ENABLED=0`.
#[must_use]
pub fn is_tier0_speculative_default_enabled() -> bool {
    if is_speculative_env_disabled() {
        return false;
    }
    TIER0_SPECULATIVE_DEFAULT_ENABLED.load(Ordering::Relaxed)
}

/// Zero-VRAM Tier-0 composite speculative drafter (`L190.C`).
///
/// Combines [`PromptLookupDrafter`] (trailing n-gram match over prompt + generated context) and
/// [`NgramSessionCache`] (`64 KiB` L1-resident session 2-gram / 3-gram transition table).
#[derive(Debug, Clone)]
pub struct Tier0PromptNgramDrafter {
    prompt_lookup: PromptLookupDrafter,
    ngram_cache: NgramSessionCache,
    prompt_lookup_hits: u64,
    ngram_cache_hits: u64,
    zero_hit_rounds: u64,
}

impl Default for Tier0PromptNgramDrafter {
    fn default() -> Self {
        Self::new(TIER0_PROMPT_LOOKUP_MAX_N, TIER0_PROMPT_LOOKUP_MIN_N)
    }
}

impl Tier0PromptNgramDrafter {
    /// Construct a new zero-VRAM Tier-0 drafter with explicit prompt-lookup n-gram bounds.
    #[must_use]
    pub fn new(max_n: usize, min_n: usize) -> Self {
        Self {
            prompt_lookup: PromptLookupDrafter::new(max_n, min_n),
            ngram_cache: NgramSessionCache::new(),
            prompt_lookup_hits: 0,
            ngram_cache_hits: 0,
            zero_hit_rounds: 0,
        }
    }

    /// Borrow the `64 KiB` L1-resident [`NgramSessionCache`].
    #[must_use]
    pub const fn ngram_cache(&self) -> &NgramSessionCache {
        &self.ngram_cache
    }

    /// Number of rounds where `PromptLookupDrafter` supplied the candidate continuation.
    #[must_use]
    pub const fn prompt_lookup_hits(&self) -> u64 {
        self.prompt_lookup_hits
    }

    /// Number of rounds where `NgramSessionCache` supplied the candidate continuation.
    #[must_use]
    pub const fn ngram_cache_hits(&self) -> u64 {
        self.ngram_cache_hits
    }

    /// Number of rounds where neither Tier-0 structure matched (emitting `0` drafts).
    #[must_use]
    pub const fn zero_hit_rounds(&self) -> u64 {
        self.zero_hit_rounds
    }
}

impl Drafter for Tier0PromptNgramDrafter {
    fn draft(&mut self, history: &[u32], max_k: usize) -> Vec<u32> {
        if max_k == 0 || history.len() < 2 {
            return Vec::new();
        }
        self.ngram_cache.observe_sequence(history);

        let lookup = self.prompt_lookup.draft(history, max_k);
        if !lookup.is_empty() {
            self.prompt_lookup_hits = self.prompt_lookup_hits.saturating_add(1);
            return lookup;
        }

        let cached = self.ngram_cache.draft_continuation(history, max_k);
        if !cached.is_empty() {
            self.ngram_cache_hits = self.ngram_cache_hits.saturating_add(1);
            return cached;
        }

        self.zero_hit_rounds = self.zero_hit_rounds.saturating_add(1);
        Vec::new()
    }

    fn reset(&mut self) {
        self.prompt_lookup.reset();
        self.ngram_cache.clear();
        self.prompt_lookup_hits = 0;
        self.ngram_cache_hits = 0;
        self.zero_hit_rounds = 0;
    }
}

/// Construct a [`SpeculativeDepthController`] tuned for zero-VRAM Tier-0 drafting (`L190.C`).
///
/// Seeds a fast-converging acceptance model and memory-bandwidth-bound `M = K + 1` cost prior so:
/// - Repetitive / code / edit prompts immediately unlock full `max_k` single-pass verification.
/// - Creative / zero-hit prompts decay rapidly and auto-park at `depth = 0` with exponential
///   backoff probing (`4 -> 8 -> ... -> 512`).
#[must_use]
pub fn tier0_depth_controller(max_k: usize) -> SpeculativeDepthController {
    let mut acceptance = AcceptanceModel::with_params(
        max_k,
        TIER0_ACCEPTANCE_ALPHA,
        TIER0_ACCEPTANCE_MIN_SAMPLES,
        TIER0_INITIAL_ACCEPTANCE_RATE,
    );
    acceptance.seed_all(TIER0_INITIAL_ACCEPTANCE_RATE, TIER0_ACCEPTANCE_MIN_SAMPLES);

    let mut cost = CostModel::with_params(max_k, TIER0_COST_EWMA_ALPHA, TIER0_COST_CLAMP_FRACTION);
    cost.seed_relative_prior(TIER0_PRIOR_BASE_COST_MS, TIER0_PRIOR_PER_TOKEN_SLOPE_MS);

    let mut ctrl = SpeculativeDepthController::with_models(max_k, acceptance, cost);
    let _initial = ctrl.refresh_selection();
    ctrl
}

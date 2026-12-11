//! Canonical sampling configuration, stage chain, options projection, and output DTOs (`L137.E.1`).

use super::{
    DEFAULT_POLICY_REPETITION_PENALTY, DEFAULT_POLICY_TEMPERATURE, DEFAULT_POLICY_TOP_P,
    f64_to_f32_lossy,
};
use crate::TokenId;

/// Token sampling strategy.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum SamplingStrategy {
    /// Pure greedy decoding (argmax).
    #[default]
    Greedy,
    /// Categorical distribution sampling (softmax + inverse transform).
    Categorical,
    /// Gumbel-Max perturbation sampling.
    GumbelMax,
}

/// Composable stage in the ordered `llama.cpp` sampler chain (`L137.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SamplerStage {
    /// Additive per-token logit bias (`logit_bias`).
    LogitBias,
    /// Repetition, frequency, and presence penalties (`penalties`).
    Penalties,
    /// Don't-Repeat-Yourself sequence n-gram repetition penalty (`dry`).
    Dry,
    /// Statistical outlier pruning before Top-K (`top_n_sigma`).
    TopNSigma,
    /// Top-K truncation (`top_k`).
    TopK,
    /// Locally typical sampling (`typical`).
    Typical,
    /// Nucleus Top-P truncation (`top_p`).
    TopP,
    /// Relative Min-P truncation (`min_p`).
    MinP,
    /// Exclude Top Choices (`xtc`).
    Xtc,
    /// Temperature / dynamic temperature scaling (`temp` / `temp_ext`).
    TempExt,
    /// Adaptive probability band filtering (`adaptive_p`).
    AdaptiveP,
    /// Mirostat v2 target-surprise truncation (`mirostat_v2`).
    MirostatV2,
    /// Lazy grammar pattern trigger + token bitmask (`grammar_lazy_patterns`).
    GrammarLazy,
    /// Fill-in-the-middle EOG probability normalization (`infill`).
    Infill,
    /// Terminal distribution / argmax token selection (`dist`).
    Dist,
}

impl SamplerStage {
    /// Default `llama.cpp` 15-stage sampler chain order (`docs/design/llama_cpp_parity.md` §5.4).
    pub const DEFAULT_CHAIN: [Self; 15] = [
        Self::LogitBias,
        Self::Penalties,
        Self::Dry,
        Self::TopNSigma,
        Self::TopK,
        Self::Typical,
        Self::TopP,
        Self::MinP,
        Self::Xtc,
        Self::TempExt,
        Self::AdaptiveP,
        Self::MirostatV2,
        Self::GrammarLazy,
        Self::Infill,
        Self::Dist,
    ];

    pub(super) const fn is_truncation(self) -> bool {
        matches!(
            self,
            Self::TopNSigma | Self::TopK | Self::Typical | Self::TopP | Self::MinP | Self::Xtc
        )
    }
}

/// Configuration for the DRY (Don't-Repeat-Yourself) sequence penalty stage (`L137.E.1`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DryConfig {
    /// Penalty multiplier (`0.0` disables DRY; typical `0.8`).
    pub multiplier: f32,
    /// Exponential growth base (`typical 1.75`).
    pub base: f32,
    /// Minimum matching sequence length before DRY applies (`typical 2`).
    pub allowed_length: usize,
    /// Maximum trailing context window scanned (`0` = full history).
    pub penalty_last_n: usize,
    /// Sequence-breaking token IDs across which matches cannot span.
    pub seq_breakers: Vec<u32>,
}

impl Default for DryConfig {
    fn default() -> Self {
        Self {
            multiplier: 0.0,
            base: 1.75,
            allowed_length: 2,
            penalty_last_n: 0,
            seq_breakers: Vec::new(),
        }
    }
}

/// Configuration for the XTC (Exclude Top Choices) sampler stage (`L137.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct XtcConfig {
    /// Probability `[0.0, 1.0]` of triggering XTC on a given step.
    pub probability: f32,
    /// Probability threshold `(0.0, 0.5]` above which top choices are excluded.
    pub threshold: f32,
}

impl Default for XtcConfig {
    fn default() -> Self {
        Self {
            probability: 0.0,
            threshold: 0.1,
        }
    }
}

/// Configuration for dynamic temperature scaling (`temp_ext`, `L137.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TempExtConfig {
    /// Half-width `delta` around base `temperature` (`[temp - delta, temp + delta]`).
    pub delta: f32,
    /// Entropy curve exponent (`typical 1.0`).
    pub exponent: f32,
}

/// Configuration for Adaptive-P sampling (`adaptive_p`, `L137.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdaptivePConfig {
    /// Target peak probability in `(0.0, 1.0)`.
    pub target: f32,
    /// Exponential moving average decay factor in `[0.0, 1.0)`.
    pub decay: f32,
}

/// Configuration for Mirostat v2 target-entropy sampling (`mirostat_v2`, `L137.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MirostatV2Config {
    /// Target surprise `tau` (`typical 5.0`).
    pub tau: f32,
    /// Learning rate `eta` (`typical 0.1`).
    pub eta: f32,
}

impl Default for MirostatV2Config {
    fn default() -> Self {
        Self { tau: 5.0, eta: 0.1 }
    }
}

/// Canonical sampling parameter SSOT across `flm-common`, `flm-engine`, and `flm-serve` (`L137.E.1`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SamplingParams {
    /// Temperature scaling (values <= 0.0 force greedy decoding).
    pub temperature: f32,
    /// Top-K filtering (keep at most K highest-scoring tokens).
    pub top_k: Option<usize>,
    /// Top-P (nucleus) filtering.
    pub top_p: Option<f32>,
    /// Min-P filtering.
    pub min_p: Option<f32>,
    /// Repetition penalty factor (> 1.0 penalizes repeats).
    pub repetition_penalty: Option<f32>,
    /// Trailing token window for repetition/frequency/presence penalties (`64` default, `usize::MAX` = full history).
    pub penalty_last_n: usize,
    /// Frequency penalty factor.
    pub frequency_penalty: Option<f32>,
    /// Presence penalty factor.
    pub presence_penalty: Option<f32>,
    /// Optional RNG seed for deterministic sampling.
    pub seed: Option<u64>,
    /// Sampling strategy to execute.
    pub strategy: SamplingStrategy,
    /// Additive per-token logit biases applied at [`SamplerStage::LogitBias`].
    pub logit_bias: Vec<(TokenId, f32)>,
    /// Optional DRY sequence repetition penalty configuration.
    pub dry_config: Option<DryConfig>,
    /// Optional XTC (Exclude Top Choices) configuration.
    pub xtc_config: Option<XtcConfig>,
    /// Optional `top_n_sigma` statistical outlier cutoff multiplier.
    pub top_n_sigma: Option<f32>,
    /// Optional locally typical sampling threshold `p in (0.0, 1.0)`.
    pub typical_p: Option<f32>,
    /// Optional dynamic temperature (`temp_ext`) configuration.
    pub temp_ext: Option<TempExtConfig>,
    /// Optional Adaptive-P configuration.
    pub adaptive_p: Option<AdaptivePConfig>,
    /// Optional Mirostat v2 configuration.
    pub mirostat_v2: Option<MirostatV2Config>,
    /// Optional token-sequence trigger patterns for lazy grammar activation.
    pub grammar_lazy_patterns: Vec<Vec<u32>>,
    /// Optional infill EOG token IDs for FIM probability normalization.
    pub infill_eog_tokens: Vec<u32>,
    /// Whether to compute the sampled token's log-probability.
    pub logprobs: bool,
    /// Optional number of top log-probabilities (`<= 20`) to return per step.
    pub top_logprobs: Option<usize>,
    /// Custom ordered sampler stage chain (empty uses [`SamplerStage::DEFAULT_CHAIN`]).
    pub sampler_chain: Vec<SamplerStage>,
}

/// Type alias preserving backwards compatibility with [`SamplerConfig`] callers (`L137.E.1`).
pub type SamplerConfig = SamplingParams;

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_POLICY_TEMPERATURE,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            penalty_last_n: 64,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            strategy: SamplingStrategy::Categorical,
            logit_bias: Vec::new(),
            dry_config: None,
            xtc_config: None,
            top_n_sigma: None,
            typical_p: None,
            temp_ext: None,
            adaptive_p: None,
            mirostat_v2: None,
            grammar_lazy_patterns: Vec::new(),
            infill_eog_tokens: Vec::new(),
            logprobs: false,
            top_logprobs: None,
            sampler_chain: Vec::new(),
        }
    }
}

macro_rules! impl_param_with {
    ($(#[doc = $doc:expr] $fn_name:ident($field:ident: $ty:ty) = $val:expr;)*) => {
        $(#[doc = $doc] #[must_use] pub const fn $fn_name(mut self, $field: $ty) -> Self {
            self.$field = $val; self
        })*
    };
}

impl SamplingParams {
    /// Construct a greedy sampling configuration.
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            strategy: SamplingStrategy::Greedy,
            ..Default::default()
        }
    }
    /// Return the active ordered sampler chain (defaults to [`SamplerStage::DEFAULT_CHAIN`]).
    #[must_use]
    pub fn effective_chain(&self) -> &[SamplerStage] {
        if self.sampler_chain.is_empty() {
            &SamplerStage::DEFAULT_CHAIN
        } else {
            &self.sampler_chain
        }
    }
    /// Whether this configuration selects by argmax: greedy strategy or a non-positive / non-finite temperature.
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.strategy == SamplingStrategy::Greedy
            || self.temperature <= 0.0
            || !self.temperature.is_finite()
    }
    /// Whether the [`SamplerStage::GrammarLazy`] trigger fires for `history` (no patterns = always active).
    #[must_use]
    pub fn grammar_triggered(&self, history: &[u32]) -> bool {
        self.grammar_lazy_patterns.is_empty()
            || self
                .grammar_lazy_patterns
                .iter()
                .any(|pat| !pat.is_empty() && history.ends_with(pat))
    }
    /// Return whether any extended sampler stage or custom sampler chain is active.
    #[must_use]
    pub const fn uses_extended_chain(&self) -> bool {
        !self.sampler_chain.is_empty()
            || !self.logit_bias.is_empty()
            || self.dry_config.is_some()
            || self.xtc_config.is_some()
            || self.top_n_sigma.is_some()
            || self.typical_p.is_some()
            || self.temp_ext.is_some()
            || self.adaptive_p.is_some()
            || self.mirostat_v2.is_some()
            || !self.grammar_lazy_patterns.is_empty()
            || !self.infill_eog_tokens.is_empty()
            || self.min_p.is_some()
    }
    impl_param_with! {
        /// Set sampling temperature.
        with_temperature(temperature: f32) = temperature;
        /// Set top-k filtering.
        with_top_k(top_k: usize) = Some(top_k);
        /// Set top-p nucleus filtering.
        with_top_p(top_p: f32) = Some(top_p);
        /// Set repetition penalty.
        with_repetition_penalty(repetition_penalty: f32) = Some(repetition_penalty);
        /// Set RNG seed.
        with_seed(seed: u64) = Some(seed);
        /// Set sampling strategy.
        with_strategy(strategy: SamplingStrategy) = strategy;
    }
}

/// Lightweight `Copy` view of core scalar sampling options projected from [`SamplingParams`] (`L137.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SamplingOptions {
    /// Sampling temperature (`<= 0.0` forces greedy).
    pub temperature: f32,
    /// Optional top-k cutoff.
    pub top_k: Option<usize>,
    /// Optional top-p nucleus cutoff.
    pub top_p: Option<f32>,
    /// Optional min-p truncation threshold.
    pub min_p: Option<f32>,
    /// Optional locally typical sampling threshold.
    pub typical_p: Option<f32>,
    /// Optional repetition penalty.
    pub repetition_penalty: Option<f32>,
    /// Optional Mirostat v2 config.
    pub mirostat_v2: Option<MirostatV2Config>,
    /// Optional RNG seed.
    pub seed: Option<u64>,
    /// Explicit greedy flag.
    pub greedy: bool,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_POLICY_TEMPERATURE,
            top_k: None,
            top_p: None,
            min_p: None,
            typical_p: None,
            repetition_penalty: None,
            mirostat_v2: None,
            seed: None,
            greedy: false,
        }
    }
}

impl SamplingOptions {
    /// Pure greedy (argmax) decoding configuration.
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            min_p: None,
            typical_p: None,
            repetition_penalty: None,
            mirostat_v2: None,
            seed: None,
            greedy: true,
        }
    }
    /// Options for one decode step of a request (`first_token_greedy`, Trap T2).
    #[must_use]
    pub fn for_step(self, is_first_token: bool, first_token_greedy: bool) -> Self {
        Self {
            greedy: self.greedy
                || (is_first_token && first_token_greedy)
                || self.temperature <= 0.0,
            ..self
        }
    }
    /// Fix the base seed of a request once if not already set.
    #[must_use]
    pub fn with_resolved_seed(mut self) -> Self {
        self.seed = Some(self.seed.unwrap_or_else(fast_rands::random_seed));
        self
    }
    /// Construct [`SamplingOptions`] from a loaded [`crate::config::GenerationConfig`].
    #[must_use]
    pub fn from_generation_config(
        config: &crate::config::GenerationConfig,
        seed: Option<u64>,
        greedy: bool,
    ) -> Self {
        Self {
            temperature: f64_to_f32_lossy(config.temperature, DEFAULT_POLICY_TEMPERATURE),
            top_k: Some(config.top_k),
            top_p: Some(f64_to_f32_lossy(config.top_p, DEFAULT_POLICY_TOP_P)),
            min_p: None,
            typical_p: None,
            repetition_penalty: config
                .repetition_penalty
                .map(|p| f64_to_f32_lossy(p, DEFAULT_POLICY_REPETITION_PENALTY)),
            mirostat_v2: None,
            seed,
            greedy,
        }
    }
    /// Convert this [`SamplingOptions`] view into the canonical [`SamplingParams`].
    #[must_use]
    pub fn to_sampling_params(self) -> SamplingParams {
        let is_greedy = self.greedy || self.temperature <= 0.0;
        SamplingParams {
            temperature: if self.greedy { 0.0 } else { self.temperature },
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            typical_p: self.typical_p,
            mirostat_v2: self.mirostat_v2,
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
            strategy: if is_greedy {
                SamplingStrategy::Greedy
            } else {
                SamplingStrategy::Categorical
            },
            ..Default::default()
        }
    }
    /// Project a [`SamplingOptions`] summary from a canonical [`SamplingParams`].
    #[must_use]
    pub const fn from_sampling_params(params: &SamplingParams) -> Self {
        Self {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            typical_p: params.typical_p,
            repetition_penalty: params.repetition_penalty,
            mirostat_v2: params.mirostat_v2,
            seed: params.seed,
            greedy: matches!(params.strategy, SamplingStrategy::Greedy)
                || params.temperature <= 0.0,
        }
    }
}

impl From<SamplingOptions> for SamplingParams {
    fn from(opts: SamplingOptions) -> Self {
        opts.to_sampling_params()
    }
}

impl From<&SamplingParams> for SamplingOptions {
    fn from(params: &SamplingParams) -> Self {
        Self::from_sampling_params(params)
    }
}

/// Output of a single token sampling step including optional logprobs and executed stage trace (`L137.E.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct SampleOutput {
    /// Sampled token ID.
    pub token_id: TokenId,
    /// Natural log-probability (`ln P(token_id)`) of the sampled token when `logprobs` is enabled.
    pub logprob: Option<f32>,
    /// Top-K (`<= 20`) `(TokenId, logprob)` pairs ordered by descending logprob.
    pub top_logprobs: Vec<(TokenId, f32)>,
    /// Ordered list of active [`SamplerStage`]s that executed during this step.
    pub executed_stages: Vec<SamplerStage>,
}

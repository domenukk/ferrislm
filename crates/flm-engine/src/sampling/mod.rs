#![forbid(unsafe_code)]
//! Token sampling routines: greedy, temperature, top-k, top-p, repetition penalty,
//! ordered `llama.cpp` sampler chain, logprobs, and logits processor pipeline (`L137.E.1`).

use std::{
    cell::Cell,
    sync::{Arc, Mutex},
};

use crate::constrained::SchemaConstraint;

mod categorical;
mod chain;
mod inline_plan;

use categorical::draw_categorical_from_indexed;
pub use categorical::{derive_step_seed, fresh_request_seed, resolve_step_seed};
pub use flm_common::sampling::{
    AdaptivePConfig, COMPACT_TOP_K_MAX, CandidateLogit, ChainExecutionMode, ChainExecutionSummary,
    DryConfig, LogitSamplerPipeline, MAX_TOP_LOGPROBS, MirostatV2Config, SampleOutput,
    SamplerStage, SamplingOptions, SamplingStrategy, TempExtConfig, XtcConfig,
    compute_dry_penalties, compute_logprobs,
};
pub use inline_plan::{DeviceStochasticParams, HostChainReason, InlineSampler, InlineSamplingPlan};

/// Hook interface for modifying logit distributions before temperature scaling and sampling.
pub trait LogitsProcessor: Send + Sync + std::fmt::Debug {
    /// Process logits in-place given the accumulated token history.
    fn process_logits(&mut self, token_history: &[u32], logits: &mut [f32]);
}

/// Closure wrapper implementing `LogitsProcessor`.
pub struct FnLogitsProcessor<F>(pub F);

impl<F> std::fmt::Debug for FnLogitsProcessor<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FnLogitsProcessor")
    }
}

impl<F> LogitsProcessor for FnLogitsProcessor<F>
where
    F: FnMut(&[u32], &mut [f32]) + Send + Sync,
{
    fn process_logits(&mut self, token_history: &[u32], logits: &mut [f32]) {
        (self.0)(token_history, logits);
    }
}

/// Bits addressed by one `u32` word of a token bitset.
const BITS_PER_BITSET_WORD: usize = flm_ops::kernels::sampling::BITS_PER_U32;
/// Right shift turning a token id into its bitset word index.
const BITSET_WORD_SHIFT: usize = BITS_PER_BITSET_WORD.trailing_zeros() as usize;
/// Mask turning a token id into its bit index within a bitset word.
const BITSET_BIT_MASK: usize = BITS_PER_BITSET_WORD - 1;
/// Tokens of deduplicated history preallocated per workspace before any decode step runs.
const HISTORY_PREALLOC_TOKENS: usize = 8192;

static WORKSPACE_POOL: Mutex<Vec<SamplingWorkspace>> = Mutex::new(Vec::new());

const FAST_GPU_ARGMAX_SLOTS: usize = 16;
type FastGpuArgmaxSlot = Option<(usize, usize, u32, u32)>;
type FastGpuArgmaxTable = ([FastGpuArgmaxSlot; FAST_GPU_ARGMAX_SLOTS], usize);

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static FAST_GPU_ARGMAX: Cell<FastGpuArgmaxTable> = const {
        Cell::new(([None; FAST_GPU_ARGMAX_SLOTS], 0))
    };
}

/// Pre-allocate a reusable [`SamplingWorkspace`] in the global zero-allocation pool (`L37.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if the global workspace pool mutex is poisoned.
pub fn try_preallocate_sampling_workspace(vocab_size: usize) -> flm_common::Result<()> {
    let mut pool = WORKSPACE_POOL.lock().map_err(|err| {
        flm_common::Error::Compute(format!("WORKSPACE_POOL mutex poisoned: {err}"))
    })?;
    if pool.capacity() < 16 {
        pool.reserve(16);
    }
    if pool.len() < 16 {
        pool.push(SamplingWorkspace::new(vocab_size));
    }
    drop(pool);
    Ok(())
}

/// Pre-allocate a reusable [`SamplingWorkspace`] in the global zero-allocation pool (`L37.1`).
pub fn preallocate_sampling_workspace(vocab_size: usize) {
    if let Err(err) = try_preallocate_sampling_workspace(vocab_size) {
        tracing::error!(error = %err, "Failed to preallocate sampling workspace");
    }
}

/// Poison the global `WORKSPACE_POOL` mutex for testing error propagation (`L80.D.11`).
#[doc(hidden)]
pub fn poison_workspace_pool_for_testing() {
    let res = std::panic::catch_unwind(|| {
        let guard = match WORKSPACE_POOL.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        std::panic::resume_unwind(Box::new(guard.len()));
    });
    assert!(res.is_err());
}

const MAX_POOLED_WORKSPACES: usize = 16;

/// Execute a closure borrowing a pre-allocated [`SamplingWorkspace`] from the zero-allocation pool (`L37.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if the global workspace pool mutex is poisoned.
pub fn try_with_pooled_workspace<F, R>(vocab_size: usize, f: F) -> flm_common::Result<R>
where
    F: FnOnce(&mut SamplingWorkspace) -> R,
{
    let mut ws = {
        let mut pool = WORKSPACE_POOL.lock().map_err(|err| {
            flm_common::Error::Compute(format!("WORKSPACE_POOL mutex poisoned: {err}"))
        })?;
        pool.pop()
            .unwrap_or_else(|| SamplingWorkspace::new(vocab_size))
    };
    ws.ensure_capacity(vocab_size);
    let res = f(&mut ws);
    {
        let mut pool = WORKSPACE_POOL.lock().map_err(|err| {
            flm_common::Error::Compute(format!("WORKSPACE_POOL mutex poisoned on return: {err}"))
        })?;
        if pool.len() < MAX_POOLED_WORKSPACES {
            pool.push(ws);
        }
    }
    Ok(res)
}

/// Execute a closure borrowing a pre-allocated [`SamplingWorkspace`] from the zero-allocation pool (`L37.1`).
pub fn with_pooled_workspace<F, R>(vocab_size: usize, f: F) -> R
where
    F: FnOnce(&mut SamplingWorkspace) -> R,
{
    let mut ws = match WORKSPACE_POOL.lock() {
        Ok(mut pool) => pool
            .pop()
            .unwrap_or_else(|| SamplingWorkspace::new(vocab_size)),
        Err(err) => {
            tracing::error!(error = %err, "WORKSPACE_POOL poisoned; allocating transient unpooled workspace");
            SamplingWorkspace::new(vocab_size)
        }
    };
    ws.ensure_capacity(vocab_size);
    let res = f(&mut ws);
    match WORKSPACE_POOL.lock() {
        Ok(mut pool) => {
            if pool.len() < MAX_POOLED_WORKSPACES {
                pool.push(ws);
            }
        }
        Err(err) => {
            tracing::error!(error = %err, "WORKSPACE_POOL poisoned on return; dropping transient workspace");
        }
    }
    res
}

/// Record a 4-byte GPU sampled token ID associated with a logits slice pointer and expected float bit-pattern.
pub fn record_fast_gpu_argmax(ptr: usize, len: usize, token_id: u32, tok_bits: u32) {
    FAST_GPU_ARGMAX.with(|cell| {
        let (mut slots, mut cursor) = cell.get();
        let entry = Some((ptr, len, token_id, tok_bits));
        if let Some(existing) = slots
            .iter_mut()
            .find(|s| matches!(s, Some((p, _, _, _)) if *p == ptr))
        {
            *existing = entry;
            cell.set((slots, cursor));
            return;
        }
        if let Some(empty) = slots.iter_mut().find(|s| s.is_none()) {
            *empty = entry;
            cell.set((slots, cursor));
            return;
        }
        if let Some(slot) = slots.get_mut(cursor % FAST_GPU_ARGMAX_SLOTS) {
            *slot = entry;
        }
        cursor = (cursor + 1) % FAST_GPU_ARGMAX_SLOTS;
        cell.set((slots, cursor));
    });
}

/// Invalidate any cached fast GPU argmax token ID associated with `ptr`.
pub fn invalidate_fast_gpu_argmax_for_ptr(ptr: usize) {
    if ptr == 0 {
        return;
    }
    FAST_GPU_ARGMAX.with(|cell| {
        let (mut slots, cursor) = cell.get();
        let mut changed = false;
        for slot in &mut slots {
            if matches!(slot, Some((p, _, _, _)) if *p == ptr) {
                *slot = None;
                changed = true;
            }
        }
        if changed {
            cell.set((slots, cursor));
        }
    });
}

/// Clear any cached fast GPU argmax token ID.
pub fn clear_fast_gpu_argmax() {
    FAST_GPU_ARGMAX.with(|cell| cell.set(([None; FAST_GPU_ARGMAX_SLOTS], 0)));
}

#[inline]
fn check_fast_gpu_argmax(logits: &[f32]) -> Option<u32> {
    let target_ptr = logits.as_ptr() as usize;
    let target_len = logits.len();
    FAST_GPU_ARGMAX.with(|cell| {
        let (slots, _) = cell.get();
        for (ptr, len, tok, tok_bits) in slots.into_iter().flatten() {
            if ptr == target_ptr
                && len == target_len
                && logits.get(tok as usize).map(|v| v.to_bits()) == Some(tok_bits)
            {
                return Some(tok);
            }
        }
        None
    })
}

/// The suffix of [`SamplingWorkspace::unique_history`] appended by one [`SamplingWorkspace::fold_history_delta`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistoryDelta {
    /// Index in `unique_history` of the first entry this fold appended.
    pub start: usize,
    /// Length of `unique_history` after the fold, i.e. the kernel's `num_tokens`.
    pub total_len: usize,
}

impl HistoryDelta {
    /// Whether the fold appended nothing because every token was already present.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start >= self.total_len
    }
}

/// Reusable pre-allocated scratch buffers for zero-allocation token sampling (`L37.1`, `L38.D1-D4`, `L137.E.1`).
#[derive(Debug, Clone, Default)]
pub struct SamplingWorkspace {
    /// Reusable bitset for tracking seen tokens during repetition penalty (`ceil(vocab_size / 32)` words).
    pub seen_bitset: Vec<u32>,
    /// Reusable buffer for `(token_idx, value)` pairs during top-p and categorical sampling.
    pub indexed_vals: Vec<(usize, f32)>,
    /// Pre-chain logits snapshot restored when a grammar rejects the primary draw (`L164.C.3`).
    pub chain_snapshot: Vec<f32>,
    /// Deduplicated history token IDs mirrored on the device for GPU repetition penalty (`L37.2`).
    pub unique_history: Vec<u32>,
    /// Membership bitset of [`Self::unique_history`], persisting across decode steps alongside it.
    pub history_seen: Vec<u32>,
    /// Session history epoch currently synchronized into [`Self::unique_history`].
    pub synced_epoch: u64,
    /// Raw history length already folded into [`Self::unique_history`] under [`Self::synced_epoch`].
    pub synced_len: usize,
    /// Unified 15-stage `llama.cpp` sampler chain pipeline (`L137.E.1`).
    pub pipeline: LogitSamplerPipeline,
    /// Most recent [`SampleOutput`] produced by [`Self::sample_token_with_output`] (`L137.E.1`).
    pub last_output: Option<SampleOutput>,
    /// Device token state mirror carrying chosen token logprob and up to `20` top logprobs (`L137.E.1`).
    pub device_token_state: flm_ops::kernels::sampling::DeviceTokenState,
}

impl SamplingWorkspace {
    /// Construct a new sampling workspace pre-allocated for `vocab_size`.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            seen_bitset: vec![0u32; vocab_size.div_ceil(BITS_PER_BITSET_WORD)],
            indexed_vals: Vec::with_capacity(vocab_size),
            chain_snapshot: Vec::with_capacity(vocab_size),
            unique_history: Vec::with_capacity(vocab_size.min(HISTORY_PREALLOC_TOKENS)),
            history_seen: vec![0u32; vocab_size.div_ceil(BITS_PER_BITSET_WORD)],
            synced_epoch: 0,
            synced_len: 0,
            pipeline: LogitSamplerPipeline::new(vocab_size),
            last_output: None,
            device_token_state: flm_ops::kernels::sampling::DeviceTokenState::new(0, 0),
        }
    }

    /// Ensure all internal scratch buffers have sufficient capacity for `vocab_size` without reallocating if already sized.
    pub fn ensure_capacity(&mut self, vocab_size: usize) {
        let needed_words = vocab_size.div_ceil(BITS_PER_BITSET_WORD);
        if self.seen_bitset.len() < needed_words {
            self.seen_bitset.resize(needed_words, 0);
        }
        if self.history_seen.len() < needed_words {
            self.history_seen.resize(needed_words, 0);
        }
        if self.indexed_vals.capacity() < vocab_size {
            self.indexed_vals
                .reserve(vocab_size - self.indexed_vals.capacity());
        }
        if self.chain_snapshot.capacity() < vocab_size {
            self.chain_snapshot
                .reserve(vocab_size - self.chain_snapshot.capacity());
        }
        let hist_cap = vocab_size.min(HISTORY_PREALLOC_TOKENS);
        if self.unique_history.capacity() < hist_cap {
            self.unique_history
                .reserve(hist_cap - self.unique_history.capacity());
        }
        self.pipeline.ensure_capacity(vocab_size);
    }

    /// Discard the accumulated deduplicated history, returning [`Self::history_seen`] to all-zero.
    pub fn reset_history(&mut self) {
        for &token in &self.unique_history {
            if let Some(word) = self
                .history_seen
                .get_mut(token as usize >> BITSET_WORD_SHIFT)
            {
                *word = 0;
            }
        }
        self.unique_history.clear();
        self.synced_len = 0;
    }

    fn push_unique_history(&mut self, token: u32, max_len: usize) {
        if self.unique_history.len() >= max_len {
            return;
        }
        let idx = token as usize;
        let bit = 1u32 << (idx & BITSET_BIT_MASK);
        if let Some(word) = self.history_seen.get_mut(idx >> BITSET_WORD_SHIFT)
            && (*word & bit) == 0
        {
            *word |= bit;
            self.unique_history.push(token);
        }
    }

    /// Fold `history ++ [next]` into [`Self::unique_history`] in `O(delta)` time using
    /// `history_epoch` to detect session resets, truncations, shifts, and restores (`L37.2`).
    pub fn fold_history_delta(
        &mut self,
        history: &[u32],
        next: u32,
        history_epoch: u64,
        vocab_size: usize,
        max_len: usize,
    ) -> HistoryDelta {
        self.ensure_capacity(vocab_size);
        if self.synced_epoch != history_epoch || self.synced_len > history.len() {
            self.reset_history();
            self.synced_epoch = history_epoch;
        }
        let start = self.unique_history.len();
        let consumed = self.synced_len;
        if let Some(pending) = history.get(consumed..) {
            for &token in pending {
                self.push_unique_history(token, max_len);
            }
        }
        self.push_unique_history(next, max_len);
        self.synced_len = history.len().saturating_add(1);
        HistoryDelta {
            start,
            total_len: self.unique_history.len(),
        }
    }

    /// Apply repetition penalty using the workspace's pre-allocated bitset (`L38.D1`).
    pub fn apply_repetition_penalty(&mut self, logits: &mut [f32], history: &[u32], penalty: f32) {
        self.ensure_capacity(logits.len());
        flm_ops::kernels::sampling::repetition_penalty_with_bitset(
            logits,
            history,
            penalty,
            &mut self.seen_bitset,
        );
    }

    /// Sample one token from a categorical distribution over logits using the workspace's pre-allocated buffer (`L38.D4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN or -infinity.
    pub fn sample_categorical(
        &mut self,
        logits: &[f32],
        seed: Option<u64>,
    ) -> flm_common::Result<u32> {
        if logits.is_empty() {
            return Err(flm_common::Error::InvalidShape(
                "Logits slice is empty".to_owned(),
            ));
        }
        let (mut max_val, mut found_valid) = (f32::NEG_INFINITY, false);
        for &v in logits {
            if !v.is_nan() && v > f32::NEG_INFINITY {
                found_valid = true;
                if v > max_val {
                    max_val = v;
                }
            }
        }
        if !found_valid || max_val == f32::NEG_INFINITY {
            return Err(flm_common::Error::NanPoisoning(
                "All logits are NaN or -infinity during categorical sampling".to_owned(),
            ));
        }
        self.ensure_capacity(logits.len());
        self.indexed_vals.clear();
        let mut sum_prob = 0.0f64;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_nan() && v > f32::NEG_INFINITY {
                let p = (v - max_val).exp();
                if p.is_finite() && p > 0.0 {
                    sum_prob += f64::from(p);
                    self.indexed_vals.push((i, p));
                }
            }
        }
        draw_categorical_from_indexed(&self.indexed_vals, sum_prob, seed)
    }

    /// High-level sampling routine combining logits processor, sampler chain, and categorical draw.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN.
    pub fn sample_token(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        params: &SamplingParams,
    ) -> flm_common::Result<u32> {
        if params.uses_extended_chain() {
            return Ok(self
                .sample_token_with_output(logits, history, params)?
                .token_id
                .get());
        }
        let options = SamplingOptions {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            typical_p: params.typical_p,
            mirostat_v2: params.mirostat_v2,
            repetition_penalty: params.repetition_penalty,
            seed: params.seed,
            greedy: params.greedy,
        };
        self.sample_token_step(
            logits,
            history,
            &options,
            params.schema_constraint.as_ref(),
            params.logits_processor.as_deref(),
        )
    }

    /// Sample a grammar-valid token by evaluating `top_k` -> `top_p` -> `min_p` pre-grammar
    /// filtering before invoking `grammar_accepts` (`Track L120.G.2`).
    #[must_use]
    pub fn sample_token_step_with_pre_grammar<F: Fn(u32) -> bool>(
        &mut self,
        logits: &[f32],
        options: &SamplingOptions,
        grammar_accepts: F,
    ) -> crate::speculative::sampler_grammar_rollback::PreGrammarSampleReport {
        self.ensure_capacity(logits.len());
        let cfg = crate::speculative::sampler_grammar_rollback::PreGrammarSamplingConfig {
            top_k: options
                .top_k
                .unwrap_or(crate::speculative::sampler_grammar_rollback::DEFAULT_PRE_GRAMMAR_TOP_K),
            top_p: options
                .top_p
                .unwrap_or(crate::speculative::sampler_grammar_rollback::DEFAULT_PRE_GRAMMAR_TOP_P),
            min_p: crate::speculative::sampler_grammar_rollback::DEFAULT_PRE_GRAMMAR_MIN_P,
            temperature: if options.greedy {
                crate::speculative::sampler_grammar_rollback::MIN_SAFE_TEMPERATURE
            } else {
                options.temperature
            },
        };
        crate::speculative::sampler_grammar_rollback::sample_with_pre_grammar_filtering(
            logits,
            &cfg,
            grammar_accepts,
        )
    }
}

/// Select the token index with maximum logit value (greedy decoding).
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN or -infinity.
pub fn sample_greedy(logits: &[f32]) -> flm_common::Result<u32> {
    if let Some(fast_tok) = check_fast_gpu_argmax(logits) {
        return Ok(fast_tok);
    }
    flm_ops::kernels::sampling::argmax_cpu(logits).map(flm_common::TokenId::get)
}

/// Apply repetition penalty per `HuggingFace` semantics:
/// if logit > 0: logit / penalty, else logit * penalty.
pub fn apply_repetition_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    with_pooled_workspace(logits.len(), |ws| {
        ws.apply_repetition_penalty(logits, history, penalty);
    });
}

fn apply_greedy_cutoff(logits: &mut [f32]) {
    let mut max_val = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if !v.is_nan() && v > max_val {
            max_val = v;
        }
    }
    for v in logits.iter_mut() {
        if *v < max_val || v.is_nan() {
            *v = f32::NEG_INFINITY;
        }
    }
}

/// Apply temperature scaling, top-k truncation, and top-p (nucleus) filtering to logits in-place.
pub fn mask_logits(logits: &mut [f32], temperature: f32, top_k: Option<usize>, top_p: Option<f32>) {
    with_pooled_workspace(logits.len(), |ws| {
        ws.mask_logits(logits, temperature, top_k, top_p);
    });
}

/// Sample one token from categorical distribution over logits with optional RNG seed.
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN or -infinity, or
/// if the distribution is invalid.
pub fn sample_categorical(logits: &[f32], seed: Option<u64>) -> flm_common::Result<u32> {
    try_with_pooled_workspace(logits.len(), |ws| ws.sample_categorical(logits, seed))?
}

/// Parameters for `sample_token` unified with [`flm_common::sampling::SamplingParams`] (`L137.E.1`).
#[derive(Debug, Clone)]
pub struct SamplingParams {
    /// Temperature scaling. Values <= 0 force greedy sampling.
    pub temperature: f32,
    /// Top-K filtering.
    pub top_k: Option<usize>,
    /// Top-P nucleus filtering.
    pub top_p: Option<f32>,
    /// Min-P relative threshold filtering.
    pub min_p: Option<f32>,
    /// Repetition penalty factor.
    pub repetition_penalty: Option<f32>,
    /// Frequency penalty factor.
    pub frequency_penalty: Option<f32>,
    /// Presence penalty factor.
    pub presence_penalty: Option<f32>,
    /// RNG seed for reproducibility.
    pub seed: Option<u64>,
    /// Whether to force greedy sampling regardless of temperature.
    pub greedy: bool,
    /// Additive per-token logit biases (`L137.E.1`).
    pub logit_bias: Vec<(flm_common::TokenId, f32)>,
    /// Optional DRY sequence repetition penalty configuration (`L137.E.1`).
    pub dry_config: Option<DryConfig>,
    /// Optional XTC (Exclude Top Choices) configuration (`L137.E.1`).
    pub xtc_config: Option<XtcConfig>,
    /// Optional `top_n_sigma` statistical outlier cutoff multiplier (`L137.E.1`).
    pub top_n_sigma: Option<f32>,
    /// Optional locally typical sampling threshold `p in (0.0, 1.0)` (`L137.E.1`).
    pub typical_p: Option<f32>,
    /// Optional dynamic temperature (`temp_ext`) configuration (`L137.E.1`).
    pub temp_ext: Option<TempExtConfig>,
    /// Optional Adaptive-P configuration (`L137.E.1`).
    pub adaptive_p: Option<AdaptivePConfig>,
    /// Optional Mirostat v2 configuration (`L137.E.1`).
    pub mirostat_v2: Option<MirostatV2Config>,
    /// Optional token-sequence trigger patterns for lazy grammar activation (`L137.E.1`).
    pub grammar_lazy_patterns: Vec<Vec<u32>>,
    /// Optional infill EOG token IDs for FIM probability normalization (`L137.E.1`).
    pub infill_eog_tokens: Vec<u32>,
    /// Whether to compute the sampled token's log-probability (`L137.E.1`).
    pub logprobs: bool,
    /// Optional number of top log-probabilities (`<= 20`) to return per step (`L137.E.1`).
    pub top_logprobs: Option<usize>,
    /// Custom ordered sampler stage chain (empty uses [`SamplerStage::DEFAULT_CHAIN`], `L137.E.1`).
    pub sampler_chain: Vec<SamplerStage>,
    /// Optional schema constraint for structured decoding.
    pub schema_constraint: Option<SchemaConstraint>,
    /// Optional general logits processor pipeline hook.
    pub logits_processor: Option<Arc<Mutex<dyn LogitsProcessor>>>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            greedy: false,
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
            schema_constraint: None,
            logits_processor: None,
        }
    }
}

impl SamplingParams {
    /// Construct a greedy sampling configuration.
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            greedy: true,
            ..Default::default()
        }
    }

    /// Whether any extended `L137.E.1` sampler chain stage or logprob tracking is configured.
    #[must_use]
    pub const fn uses_extended_chain(&self) -> bool {
        self.min_p.is_some()
            || self.frequency_penalty.is_some()
            || self.presence_penalty.is_some()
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
            || self.logprobs
            || self.top_logprobs.is_some()
            || !self.sampler_chain.is_empty()
    }

    /// Project this engine [`SamplingParams`] into the canonical [`flm_common::sampling::SamplingParams`] (`L137.E.1`).
    #[must_use]
    pub fn to_core_params(&self) -> flm_common::sampling::SamplingParams {
        let is_greedy = self.greedy || self.temperature <= 0.0 || !self.temperature.is_finite();
        flm_common::sampling::SamplingParams {
            temperature: if self.greedy { 0.0 } else { self.temperature },
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
            strategy: if is_greedy {
                SamplingStrategy::Greedy
            } else {
                SamplingStrategy::Categorical
            },
            logit_bias: self.logit_bias.clone(),
            dry_config: self.dry_config.clone(),
            xtc_config: self.xtc_config,
            top_n_sigma: self.top_n_sigma,
            typical_p: self.typical_p,
            temp_ext: self.temp_ext,
            adaptive_p: self.adaptive_p,
            mirostat_v2: self.mirostat_v2,
            grammar_lazy_patterns: self.grammar_lazy_patterns.clone(),
            infill_eog_tokens: self.infill_eog_tokens.clone(),
            logprobs: self.logprobs,
            top_logprobs: self.top_logprobs,
            sampler_chain: self.sampler_chain.clone(),
            ..Default::default()
        }
    }

    /// Construct from a canonical [`flm_common::sampling::SamplingParams`] (`L137.E.1`).
    #[must_use]
    pub fn from_core_params(core: &flm_common::sampling::SamplingParams) -> Self {
        Self {
            temperature: core.temperature,
            top_k: core.top_k,
            top_p: core.top_p,
            min_p: core.min_p,
            repetition_penalty: core.repetition_penalty,
            frequency_penalty: core.frequency_penalty,
            presence_penalty: core.presence_penalty,
            seed: core.seed,
            greedy: core.strategy == SamplingStrategy::Greedy || core.temperature <= 0.0,
            logit_bias: core.logit_bias.clone(),
            dry_config: core.dry_config.clone(),
            xtc_config: core.xtc_config,
            top_n_sigma: core.top_n_sigma,
            typical_p: core.typical_p,
            temp_ext: core.temp_ext,
            adaptive_p: core.adaptive_p,
            mirostat_v2: core.mirostat_v2,
            grammar_lazy_patterns: core.grammar_lazy_patterns.clone(),
            infill_eog_tokens: core.infill_eog_tokens.clone(),
            logprobs: core.logprobs,
            top_logprobs: core.top_logprobs,
            sampler_chain: core.sampler_chain.clone(),
            schema_constraint: None,
            logits_processor: None,
        }
    }

    /// Set sampling temperature.
    #[must_use]
    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }
    /// Set top-k filtering.
    #[must_use]
    pub const fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = Some(top_k);
        self
    }
    /// Set top-p nucleus filtering.
    #[must_use]
    pub const fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }
    /// Set repetition penalty factor.
    #[must_use]
    pub const fn with_repetition_penalty(mut self, penalty: f32) -> Self {
        self.repetition_penalty = Some(penalty);
        self
    }
    /// Set RNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
    /// Attach a schema constraint for structured JSON decoding.
    #[must_use]
    pub fn with_schema_constraint(mut self, constraint: SchemaConstraint) -> Self {
        self.schema_constraint = Some(constraint);
        self
    }
    /// Attach a custom logits processor.
    #[must_use]
    pub fn with_logits_processor(mut self, processor: Arc<Mutex<dyn LogitsProcessor>>) -> Self {
        self.logits_processor = Some(processor);
        self
    }
}

impl From<flm_common::sampling::SamplingParams> for SamplingParams {
    fn from(core: flm_common::sampling::SamplingParams) -> Self {
        Self::from_core_params(&core)
    }
}

/// Zero-allocation sampling routine operating on an explicit [`SamplingWorkspace`].
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN or -infinity.
pub fn sample_token_step_with_workspace(
    workspace: &mut SamplingWorkspace,
    logits: &mut [f32],
    history: &[u32],
    options: &SamplingOptions,
    schema_constraint: Option<&SchemaConstraint>,
    logits_processor: Option<&Mutex<dyn LogitsProcessor>>,
) -> flm_common::Result<u32> {
    workspace.sample_token_step(
        logits,
        history,
        options,
        schema_constraint,
        logits_processor,
    )
}

/// Zero-allocation sampling routine operating on borrowed references using pooled workspace scratch.
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN or -infinity.
pub fn sample_token_step(
    logits: &mut [f32],
    history: &[u32],
    options: &SamplingOptions,
    schema_constraint: Option<&SchemaConstraint>,
    logits_processor: Option<&Mutex<dyn LogitsProcessor>>,
) -> flm_common::Result<u32> {
    with_pooled_workspace(logits.len(), |ws| {
        ws.sample_token_step(
            logits,
            history,
            options,
            schema_constraint,
            logits_processor,
        )
    })
}

/// High-level sampling routine using an explicit [`SamplingWorkspace`].
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN.
pub fn sample_token_with_workspace(
    workspace: &mut SamplingWorkspace,
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
) -> flm_common::Result<u32> {
    workspace.sample_token(logits, history, params)
}

/// High-level sampling routine returning [`SampleOutput`] (chosen token, logprobs, executed stages, `L137.E.1`).
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN.
pub fn sample_token_with_output(
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
) -> flm_common::Result<SampleOutput> {
    try_with_pooled_workspace(logits.len(), |ws| {
        ws.sample_token_with_output(logits, history, params)
    })?
}

/// High-level sampling routine combining logits processor, repetition penalty, temperature, top-k, top-p, and categorical draw.
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN.
pub fn sample_token(
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
) -> flm_common::Result<u32> {
    if params.uses_extended_chain() {
        return Ok(sample_token_with_output(logits, history, params)?
            .token_id
            .get());
    }
    let options = SamplingOptions {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        min_p: params.min_p,
        typical_p: params.typical_p,
        repetition_penalty: params.repetition_penalty,
        mirostat_v2: params.mirostat_v2,
        seed: params.seed,
        greedy: params.greedy,
    };
    sample_token_step(
        logits,
        history,
        &options,
        params.schema_constraint.as_ref(),
        params.logits_processor.as_deref(),
    )
}

/// Convenience routine applying a mutable `LogitsProcessor` directly during sampling.
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN.
pub fn sample_token_with_processor(
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
    processor: &mut dyn LogitsProcessor,
) -> flm_common::Result<u32> {
    processor.process_logits(history, logits);
    sample_token(logits, history, params)
}

#[cfg(test)]
mod tests;

impl crate::state::SessionState {
    /// Sample the next token using this session's zero-allocation [`SamplingWorkspace`] (`L37.1`, `L38.D1-D4`, `L137.E.1`).
    ///
    /// The logits already live on the host, so every stage (including `logit_bias`, DRY and
    /// `top_n_sigma`) runs in the shared host chain; no device buffer is touched (`L164.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if workspace locking or token sampling fails.
    pub fn sample_token_with_workspace(
        &self,
        logits: &mut [f32],
        token_history: &[u32],
        params: &SamplingParams,
    ) -> flm_common::Result<u32> {
        if let Some(gpu) = &self.gpu_state {
            let mut ws = gpu.sampling_workspace.lock().map_err(|err| {
                flm_common::Error::Compute(format!("sampling_workspace mutex poisoned: {err}"))
            })?;
            sample_token_with_workspace(&mut ws, logits, token_history, params)
        } else {
            try_with_pooled_workspace(logits.len(), |ws| {
                sample_token_with_workspace(ws, logits, token_history, params)
            })?
        }
    }

    /// Sample the next token step using this session's zero-allocation [`SamplingWorkspace`] (`L37.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if workspace locking or token sampling fails.
    pub fn sample_token_step_with_workspace(
        &self,
        logits: &mut [f32],
        token_history: &[u32],
        options: &SamplingOptions,
        schema_constraint: Option<&SchemaConstraint>,
        logits_processor: Option<&Mutex<dyn LogitsProcessor>>,
    ) -> flm_common::Result<u32> {
        if schema_constraint.is_none()
            && logits_processor.is_none()
            && self.step > 0
            && let Some(tok) = self.last_sampled_token
            && check_fast_gpu_argmax(logits).is_none()
            && logits.get(tok as usize).is_some_and(|v| {
                v.to_bits() == crate::state_machine::finalize::FAST_ARGMAX_SELECTED_LOGIT.to_bits()
            })
            && logits
                .iter()
                .enumerate()
                .all(|(idx, &v)| idx == tok as usize || v.is_nan() || v <= f32::NEG_INFINITY)
        {
            record_fast_gpu_argmax(
                logits.as_ptr() as usize,
                logits.len(),
                tok,
                crate::state_machine::finalize::FAST_ARGMAX_SELECTED_LOGIT.to_bits(),
            );
        }
        if let Some(gpu) = &self.gpu_state {
            let mut ws = gpu.sampling_workspace.lock().map_err(|err| {
                flm_common::Error::Compute(format!("sampling_workspace mutex poisoned: {err}"))
            })?;
            ws.sample_token_step(
                logits,
                token_history,
                options,
                schema_constraint,
                logits_processor,
            )
        } else {
            try_with_pooled_workspace(logits.len(), |ws| {
                ws.sample_token_step(
                    logits,
                    token_history,
                    options,
                    schema_constraint,
                    logits_processor,
                )
            })?
        }
    }

    /// Apply the full `llama.cpp` sampler chain (`sampling_options.to_sampling_params()`) in-place
    /// over `logits` using this session's [`SamplingWorkspace`] (`L167.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if workspace locking fails.
    pub fn apply_sampling_chain_with_workspace(
        &self,
        logits: &mut [f32],
        token_history: &[u32],
        options: &SamplingOptions,
    ) -> flm_common::Result<()> {
        let core = options.to_sampling_params();
        if let Some(gpu) = &self.gpu_state {
            let mut ws = gpu.sampling_workspace.lock().map_err(|err| {
                flm_common::Error::Compute(format!("sampling_workspace mutex poisoned: {err}"))
            })?;
            ws.ensure_capacity(logits.len());
            let _stages = ws.pipeline.apply_chain(logits, token_history, None, &core);
            drop(ws);
            Ok(())
        } else {
            try_with_pooled_workspace(logits.len(), |ws| {
                let _stages = ws.pipeline.apply_chain(logits, token_history, None, &core);
            })
        }
    }
}

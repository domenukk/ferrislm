//! Unified zero-allocation logit sampling pipeline and canonical `SamplingParams` SSOT (`L137.E.1`).

use std::cmp::Reverse;

use fast_rands::{Rand, RomuDuoJrRand};

use crate::{Error, Result, TokenId};

/// Floating-point identity comparison tolerance for 1.0 (penalties/scaling).
pub const FLOAT_IDENTITY_EPSILON: f32 = 1e-6;
/// Default initial pre-allocated vocabulary capacity.
pub const DEFAULT_PREALLOC_VOCAB: usize = 32_000;
/// Number of bits per `u32` word in token bitsets.
pub const BITS_PER_BITSET_WORD: usize = 32;
/// Maximum number of top log-probability candidates returned per token step (`L137.E.1`).
pub const MAX_TOP_LOGPROBS: usize = 20;
/// Default fallback sampling temperature (`L114.B.2`).
pub const DEFAULT_POLICY_TEMPERATURE: f32 = 0.7;
/// Default fallback nucleus sampling top-p (`L114.B.2`).
pub const DEFAULT_POLICY_TOP_P: f32 = 0.9;
/// Default fallback top-k filtering cutoff (`L114.B.2`).
pub const DEFAULT_POLICY_TOP_K: usize = 50;
/// Default anti-loop repetition penalty (`L114.B.2`).
pub const DEFAULT_POLICY_REPETITION_PENALTY: f32 = 1.1;

mod compact;
mod dry;
mod numeric;
mod params;

pub use compact::{COMPACT_TOP_K_MAX, CandidateLogit, ChainExecutionMode, ChainExecutionSummary};
use compact::{
    ChainStepContext, CompactLogprobsOutput, DEFAULT_COMPACT_CANDIDATE_CAPACITY, HeapScanOutcome,
    RankedCandidate, TopKStageOutcome, compact_vocab_len_u32, compute_logprobs_compact,
    is_selectable_logit,
};
pub use dry::compute_dry_penalties;
pub use numeric::f64_to_f32_lossy;
pub(crate) use numeric::{uniform_open01_from_u64, usize_to_f32_hi_lo};
pub use params::{
    AdaptivePConfig, DryConfig, MirostatV2Config, SampleOutput, SamplerConfig, SamplerStage,
    SamplingOptions, SamplingParams, SamplingStrategy, TempExtConfig, XtcConfig,
};

const BITSET_WORD_SHIFT: usize = 5;
const BITSET_BIT_MASK: usize = 31;
const EPSILON_PROB: f32 = 1e-7;
const DEFAULT_TOUCHED_INDICES_CAPACITY: usize = 1_024;

#[inline]
fn max_finite(logits: &[f32]) -> f32 {
    logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max)
}

#[inline]
fn mask_below(logits: &mut [f32], threshold: f32) {
    for v in logits.iter_mut().filter(|v| **v < threshold) {
        *v = f32::NEG_INFINITY;
    }
}

pub use crate::sampling_policy::{
    ModelSamplingDefaults, SamplingConfig, SamplingPolicy, SamplingRequestOverrides,
    SamplingRequestSource,
};

/// Compute exact log-softmax (`ln P(token)`) for `chosen_token` and up to `top_n <= 20` candidates (`L137.E.1`).
#[must_use]
pub fn compute_logprobs(
    logits: &[f32],
    chosen_token: TokenId,
    top_n: usize,
) -> (f32, Vec<(TokenId, f32)>) {
    let cap = top_n.min(MAX_TOP_LOGPROBS);
    let max_val = max_finite(logits);
    if !max_val.is_finite() {
        return (f32::NEG_INFINITY, Vec::new());
    }
    let mut sum_exp = 0.0f32;
    let mut top: Vec<(TokenId, f32)> = Vec::with_capacity(cap.saturating_add(1));
    for (idx, &v) in logits.iter().enumerate().filter(|(_, v)| v.is_finite()) {
        sum_exp += (v - max_val).exp();
        if cap > 0
            && let Ok(tok_u32) = u32::try_from(idx)
            && (top.len() < cap || v > top.last().map_or(f32::NEG_INFINITY, |e| e.1))
        {
            let pos = top.partition_point(|&(t, lv)| {
                lv > v || (lv.to_bits() == v.to_bits() && t.get() < tok_u32)
            });
            top.insert(pos, (TokenId::new(tok_u32), v));
            top.truncate(cap);
        }
    }
    let log_denom = max_val + sum_exp.ln();
    let chosen_logit = usize::try_from(chosen_token.get())
        .map_or(None, |idx| logits.get(idx).copied())
        .filter(|v| v.is_finite())
        .unwrap_or(max_val);
    for entry in &mut top {
        entry.1 -= log_denom;
    }
    (chosen_logit - log_denom, top)
}

/// Unified, zero-allocation token sampler holding reusable scratch buffers and stateful sampler state.
#[derive(Debug, Clone)]
pub struct LogitSamplerPipeline {
    token_counts: Vec<u32>,
    touched_indices: Vec<usize>,
    finite_vals: Vec<f32>,
    indexed_vals: Vec<(usize, f32)>,
    compact_candidates: Vec<CandidateLogit>,
    top_k_heap_buf: Vec<Reverse<RankedCandidate>>,
    rng: RomuDuoJrRand,
    /// Current Mirostat v2 running surprise parameter `mu`.
    pub mirostat_mu: f32,
    /// Current Adaptive-P exponential moving average peak probability.
    pub adaptive_p_ema: f32,
}

impl Default for LogitSamplerPipeline {
    fn default() -> Self {
        Self::empty()
    }
}

impl LogitSamplerPipeline {
    /// Construct an empty sampling pipeline with zero heap allocation.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            token_counts: Vec::new(),
            touched_indices: Vec::new(),
            finite_vals: Vec::new(),
            indexed_vals: Vec::new(),
            compact_candidates: Vec::new(),
            top_k_heap_buf: Vec::new(),
            rng: RomuDuoJrRand::new(),
            mirostat_mu: f32::NAN,
            adaptive_p_ema: f32::NAN,
        }
    }

    /// Construct a new sampling pipeline pre-allocated for `vocab_size`.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        let compact_cap = vocab_size.min(DEFAULT_COMPACT_CANDIDATE_CAPACITY);
        Self {
            token_counts: vec![0u32; vocab_size],
            touched_indices: Vec::with_capacity(DEFAULT_TOUCHED_INDICES_CAPACITY),
            finite_vals: Vec::with_capacity(vocab_size),
            indexed_vals: Vec::with_capacity(vocab_size),
            compact_candidates: Vec::with_capacity(compact_cap),
            top_k_heap_buf: Vec::with_capacity(compact_cap),
            rng: RomuDuoJrRand::new(),
            mirostat_mu: f32::NAN,
            adaptive_p_ema: f32::NAN,
        }
    }

    /// Re-seed the internal random number generator.
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = RomuDuoJrRand::with_seed(seed);
    }

    /// Ensure all internal scratch buffers have sufficient capacity for `vocab_size`.
    pub fn ensure_capacity(&mut self, vocab_size: usize) {
        if self.token_counts.len() < vocab_size {
            self.token_counts.resize(vocab_size, 0);
        }
        let target_touched = vocab_size.min(DEFAULT_TOUCHED_INDICES_CAPACITY);
        self.touched_indices
            .reserve(target_touched.saturating_sub(self.touched_indices.capacity()));
        self.finite_vals
            .reserve(vocab_size.saturating_sub(self.finite_vals.capacity()));
        self.indexed_vals
            .reserve(vocab_size.saturating_sub(self.indexed_vals.capacity()));
        let target_compact = vocab_size.min(DEFAULT_COMPACT_CANDIDATE_CAPACITY);
        self.compact_candidates
            .reserve(target_compact.saturating_sub(self.compact_candidates.capacity()));
        self.top_k_heap_buf
            .reserve(target_compact.saturating_sub(self.top_k_heap_buf.capacity()));
    }

    fn count_history(&mut self, vocab_size: usize, history: &[u32]) {
        self.ensure_capacity(vocab_size);
        self.touched_indices.clear();
        for &tok in history {
            if let Some((idx, cnt)) = usize::try_from(tok)
                .map_or(None, |idx| self.token_counts.get_mut(idx).map(|c| (idx, c)))
            {
                if *cnt == 0 {
                    self.touched_indices.push(idx);
                }
                *cnt = cnt.saturating_add(1);
            }
        }
    }

    fn clear_history_counts(&mut self) {
        for &idx in &self.touched_indices {
            if let Some(cnt) = self.token_counts.get_mut(idx) {
                *cnt = 0;
            }
        }
        self.touched_indices.clear();
    }

    fn populate_exp_candidates(&mut self, logits: &[f32], min_len: usize) -> Option<f32> {
        let max_val = max_finite(logits);
        self.ensure_capacity(logits.len());
        self.indexed_vals.clear();
        if !max_val.is_finite() {
            return None;
        }
        let mut sum_exp = 0.0_f64;
        for (i, &v) in logits.iter().enumerate().filter(|(_, v)| v.is_finite()) {
            let e = (v - max_val).exp();
            if e > 0.0 && e.is_finite() {
                sum_exp += f64::from(e);
                self.indexed_vals.push((i, e));
            }
        }
        let sum_f32 = f64_to_f32_lossy(sum_exp, f32::INFINITY);
        (self.indexed_vals.len() >= min_len && sum_f32 > 0.0 && sum_f32.is_finite())
            .then_some(sum_f32)
    }

    fn sort_indexed_desc(&mut self) {
        self.indexed_vals
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }

    fn entropy_of_indexed(&self, sum_exp: f32) -> f32 {
        let inv_sum = 1.0_f64 / f64::from(sum_exp);
        let total: f64 = self
            .indexed_vals
            .iter()
            .map(|&(_, e)| f64::from(e) * inv_sum)
            .filter(|&p| p > 0.0)
            .map(|p| -p * p.ln())
            .sum();
        f64_to_f32_lossy(total, 0.0)
    }

    fn mask_tail_from(&self, logits: &mut [f32], keep_count: usize) {
        if let Some(tail) = self.indexed_vals.get(keep_count.max(1)..) {
            for &(idx, _) in tail {
                if let Some(logit) = logits.get_mut(idx) {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// Number of leading `indexed_vals` whose cumulative weight first reaches `cutoff` (crossing entry included).
    fn cumsum_keep_count(&self, cutoff: f32) -> usize {
        let (mut cumsum, mut count) = (0.0f32, 0usize);
        for &(_, val) in &self.indexed_vals {
            cumsum += val;
            count += 1;
            if cumsum >= cutoff {
                break;
            }
        }
        count
    }

    fn mask_cumsum_cutoff(&self, logits: &mut [f32], cutoff: f32) {
        self.mask_tail_from(logits, self.cumsum_keep_count(cutoff));
    }

    /// Apply an external grammar or schema bitmask (`0` bits masked to `-infinity`).
    pub fn apply_token_bitmask(&mut self, logits: &mut [f32], bitmask: &[u32]) {
        let total_masked_tokens = bitmask.len() * BITS_PER_BITSET_WORD;
        for (i, logit) in logits.iter_mut().enumerate() {
            let word = bitmask.get(i >> BITSET_WORD_SHIFT).copied();
            if i >= total_masked_tokens
                || word.is_none_or(|w| (w & (1u32 << (i & BITSET_BIT_MASK))) == 0)
            {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    fn apply_top_n_sigma(logits: &mut [f32], n_sigma: f32) {
        if !n_sigma.is_finite() || n_sigma <= 0.0 {
            return;
        }
        let (mut max_val, mut sum, mut count) = (f32::NEG_INFINITY, 0.0f32, 0.0f32);
        for &v in logits.iter().filter(|v| v.is_finite()) {
            max_val = max_val.max(v);
            sum += v;
            count += 1.0;
        }
        if count > 1.0 && max_val.is_finite() {
            let mean = sum / count;
            let var_sum: f32 = logits
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| (v - mean) * (v - mean))
                .sum();
            mask_below(logits, max_val - n_sigma * (var_sum / count).sqrt());
        }
    }

    fn apply_typical(&mut self, logits: &mut [f32], p: f32) {
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return;
        }
        let Some(sum_exp) = self.populate_exp_candidates(logits, 2) else {
            return;
        };
        let entropy = self.entropy_of_indexed(sum_exp);
        for entry in &mut self.indexed_vals {
            entry.1 /= sum_exp;
        }
        self.indexed_vals.sort_unstable_by(|a, b| {
            let da = (-a.1.max(EPSILON_PROB).ln() - entropy).abs();
            let db = (-b.1.max(EPSILON_PROB).ln() - entropy).abs();
            da.total_cmp(&db).then_with(|| b.1.total_cmp(&a.1))
        });
        self.mask_cumsum_cutoff(logits, p);
    }

    fn apply_xtc(&mut self, logits: &mut [f32], cfg: XtcConfig) {
        if !cfg.probability.is_finite()
            || cfg.probability <= 0.0
            || !cfg.threshold.is_finite()
            || cfg.threshold <= 0.0
            || cfg.threshold > 0.5
        {
            return;
        }
        if cfg.probability < 1.0 && uniform_open01_from_u64(self.rng.next()) >= cfg.probability {
            return;
        }
        let Some(sum_exp) = self.populate_exp_candidates(logits, 2) else {
            return;
        };
        self.sort_indexed_desc();
        let above = self
            .indexed_vals
            .iter()
            .take_while(|&&(_, e)| (e / sum_exp) >= cfg.threshold)
            .count();
        if above >= 2
            && let Some(to_remove) = self.indexed_vals.get(..above - 1)
        {
            for &(idx, _) in to_remove {
                if let Some(logit) = logits.get_mut(idx) {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
    }

    fn apply_temp_ext(&mut self, logits: &mut [f32], base_temp: f32, ext: Option<TempExtConfig>) {
        let Some(cfg) = ext.filter(|c| c.delta.is_finite() && c.delta > 0.0) else {
            self.apply_temperature(logits, base_temp);
            return;
        };
        if base_temp <= 0.0 || !base_temp.is_finite() {
            return;
        }
        let Some(sum_exp) = self.populate_exp_candidates(logits, 2) else {
            self.apply_temperature(logits, base_temp);
            return;
        };
        let n_valid = usize_to_f32_hi_lo(self.indexed_vals.len());
        let norm_h =
            (self.entropy_of_indexed(sum_exp) / n_valid.ln().max(EPSILON_PROB)).clamp(0.0, 1.0);
        let min_temp = (base_temp - cfg.delta).max(EPSILON_PROB);
        let max_temp = (base_temp + cfg.delta).max(min_temp);
        self.apply_temperature(
            logits,
            min_temp + (max_temp - min_temp) * norm_h.powf(cfg.exponent),
        );
    }

    fn apply_adaptive_p(&mut self, logits: &mut [f32], cfg: AdaptivePConfig) {
        if !cfg.target.is_finite() || cfg.target <= 0.0 || cfg.target >= 1.0 {
            return;
        }
        let Some(sum_exp) = self.populate_exp_candidates(logits, 1) else {
            return;
        };
        let max_prob = (1.0 / sum_exp).clamp(EPSILON_PROB, 1.0);
        let decay = cfg.decay.clamp(0.0, 0.999);
        self.adaptive_p_ema = if self.adaptive_p_ema.is_nan() {
            max_prob
        } else {
            self.adaptive_p_ema * decay + max_prob * (1.0 - decay)
        };
        self.apply_min_p(logits, (cfg.target * self.adaptive_p_ema).clamp(0.01, 0.95));
    }

    fn apply_mirostat_v2(&mut self, logits: &mut [f32], cfg: MirostatV2Config) {
        if !cfg.tau.is_finite() || cfg.tau <= 0.0 || !cfg.eta.is_finite() || cfg.eta <= 0.0 {
            return;
        }
        if self.mirostat_mu.is_nan() {
            self.mirostat_mu = 2.0 * cfg.tau;
        }
        let Some(sum_exp) = self.populate_exp_candidates(logits, 1) else {
            return;
        };
        self.sort_indexed_desc();
        let keep = self
            .indexed_vals
            .iter()
            .enumerate()
            .take_while(|&(idx, &(_, e))| {
                idx == 0 || (-(e / sum_exp).max(EPSILON_PROB).ln()) <= self.mirostat_mu
            })
            .count();
        let top_prob = self
            .indexed_vals
            .first()
            .map_or(1.0, |&(_, e)| (e / sum_exp).max(EPSILON_PROB));
        self.mirostat_mu -= cfg.eta * ((-top_prob.ln()) - cfg.tau);
        self.mask_tail_from(logits, keep);
    }

    #[inline]
    fn apply_repetition_to_logit(logit: &mut f32, penalty: f32) {
        if *logit > FLOAT_IDENTITY_EPSILON {
            *logit /= penalty;
        } else if *logit < -FLOAT_IDENTITY_EPSILON {
            *logit *= penalty;
        } else {
            *logit -= penalty - 1.0;
        }
    }

    #[inline]
    const fn clamp_count_u16(cnt: u32) -> u16 {
        const MAX_PENALTY_COUNT_U32: u32 = 65_535;
        let clamped = if cnt > MAX_PENALTY_COUNT_U32 {
            MAX_PENALTY_COUNT_U32
        } else {
            cnt
        };
        let [lo, hi, ..] = clamped.to_le_bytes();
        u16::from_le_bytes([lo, hi])
    }

    /// Apply repetition penalty per `HuggingFace` semantics.
    pub fn apply_repetition_penalty(&mut self, logits: &mut [f32], history: &[u32], penalty: f32) {
        if !penalty.is_finite()
            || penalty <= 0.0
            || (penalty - 1.0).abs() <= FLOAT_IDENTITY_EPSILON
            || history.is_empty()
        {
            return;
        }
        self.count_history(logits.len(), history);
        for &idx in &self.touched_indices {
            if let Some(logit) = logits.get_mut(idx) {
                Self::apply_repetition_to_logit(logit, penalty);
            }
        }
        self.clear_history_counts();
    }

    /// Apply frequency and presence penalties in `O(history.len)` time.
    pub fn apply_frequency_and_presence_penalties(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
    ) {
        let has_freq = frequency_penalty.is_some_and(|p| p.abs() > FLOAT_IDENTITY_EPSILON);
        let has_pres = presence_penalty.is_some_and(|p| p.abs() > FLOAT_IDENTITY_EPSILON);
        if (!has_freq && !has_pres) || history.is_empty() {
            return;
        }
        let (freq_p, pres_p) = (
            frequency_penalty.unwrap_or(0.0),
            presence_penalty.unwrap_or(0.0),
        );
        self.count_history(logits.len(), history);
        for &idx in &self.touched_indices {
            if let Some(&cnt) = self.token_counts.get(idx)
                && let Some(logit) = logits.get_mut(idx)
            {
                *logit -= f32::from(Self::clamp_count_u16(cnt)) * freq_p + pres_p;
            }
        }
        self.clear_history_counts();
    }

    /// Apply all configured penalties (repetition, frequency, presence) in a single `count_history` pass.
    pub fn apply_penalties(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        repetition: Option<f32>,
        frequency: Option<f32>,
        presence: Option<f32>,
    ) {
        if history.is_empty() {
            return;
        }
        let active_rep = repetition
            .filter(|&p| p.is_finite() && p > 0.0 && (p - 1.0).abs() > FLOAT_IDENTITY_EPSILON);
        let has_freq = frequency.is_some_and(|p| p.abs() > FLOAT_IDENTITY_EPSILON);
        let has_pres = presence.is_some_and(|p| p.abs() > FLOAT_IDENTITY_EPSILON);
        let has_freq_or_pres = has_freq || has_pres;
        if active_rep.is_none() && !has_freq_or_pres {
            return;
        }
        let (freq_p, pres_p) = (frequency.unwrap_or(0.0), presence.unwrap_or(0.0));
        self.count_history(logits.len(), history);
        for &idx in &self.touched_indices {
            if let Some(logit) = logits.get_mut(idx) {
                if let Some(rep) = active_rep {
                    Self::apply_repetition_to_logit(logit, rep);
                }
                if has_freq_or_pres && let Some(&cnt) = self.token_counts.get(idx) {
                    *logit -= f32::from(Self::clamp_count_u16(cnt)) * freq_p + pres_p;
                }
            }
        }
        self.clear_history_counts();
    }

    /// Apply temperature scaling in-place.
    pub fn apply_temperature(&mut self, logits: &mut [f32], temperature: f32) {
        if temperature.is_finite()
            && temperature > FLOAT_IDENTITY_EPSILON
            && (temperature - 1.0).abs() > FLOAT_IDENTITY_EPSILON
        {
            for v in logits.iter_mut().filter(|v| v.is_finite()) {
                *v /= temperature;
            }
        }
    }

    /// Apply top-K filtering, setting any finite logit below the K-th largest to `-infinity`.
    pub fn apply_top_k(&mut self, logits: &mut [f32], k: usize) {
        if k == 0 || k >= logits.len() {
            return;
        }
        if let Some(vocab_len_u32) = compact_vocab_len_u32(logits.len(), k) {
            match self.scan_top_k_heap(logits, vocab_len_u32, k) {
                HeapScanOutcome::AtMostKSelectable => {}
                HeapScanOutcome::UniqueCutoff { threshold }
                | HeapScanOutcome::TiedCutoff { threshold } => {
                    mask_below(logits, threshold);
                }
            }
            self.top_k_heap_buf.clear();
            return;
        }
        self.ensure_capacity(logits.len());
        self.finite_vals.clear();
        self.finite_vals
            .extend(logits.iter().copied().filter(|&v| is_selectable_logit(v)));
        if self.finite_vals.len() <= k {
            return;
        }
        let target_idx = self.finite_vals.len() - k;
        self.finite_vals.select_nth_unstable_by(target_idx, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        if let Some(&threshold) = self.finite_vals.get(target_idx) {
            mask_below(logits, threshold);
        }
    }

    /// Apply Min-P filtering: discard tokens with probability `< min_p * max_prob`.
    pub fn apply_min_p(&mut self, logits: &mut [f32], min_p: f32) {
        if min_p.is_finite() && min_p > 0.0 && min_p < 1.0 {
            let max_val = max_finite(logits);
            if max_val.is_finite() {
                mask_below(logits, max_val + min_p.ln());
            }
        }
    }

    /// Apply Top-P (nucleus) filtering using the pre-allocated indexed scratch buffer.
    ///
    /// Keeps the shortest descending prefix reaching `p` (crossing token included, ties split by
    /// token index) and also masks tokens whose weight underflows to zero, which never enter the
    /// candidate table (`L164.C.1`).
    pub fn apply_top_p(&mut self, logits: &mut [f32], p: f32) {
        if p.is_finite()
            && p > 0.0
            && p < 1.0
            && let Some(sum_exp) = self.populate_exp_candidates(logits, 1)
        {
            self.sort_indexed_desc();
            let keep = self.cumsum_keep_count(p * sum_exp).max(1);
            let floor = self
                .indexed_vals
                .get(keep - 1)
                .and_then(|&(idx, _)| logits.get(idx).copied());
            self.mask_tail_from(logits, keep);
            if let Some(floor) = floor {
                mask_below(logits, floor);
            }
        }
    }

    /// Pure argmax greedy token selection.
    ///
    /// # Errors
    /// Returns [`Error::NanPoisoning`] if all logits are NaN or -infinity.
    pub fn sample_argmax(&self, logits: &[f32]) -> Result<u32> {
        if logits.is_empty() {
            return Err(Error::InvalidShape("Logits slice is empty".to_owned()));
        }
        let (max_idx, _) = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan() && **v > f32::NEG_INFINITY)
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .ok_or_else(|| Error::NanPoisoning("All logits are NaN or -infinity".to_owned()))?;
        u32::try_from(max_idx).map_err(|e| Error::Compute(e.to_string()))
    }

    /// Sample one token from categorical distribution over logits using inverse transform sampling.
    ///
    /// # Errors
    /// Returns [`Error::NanPoisoning`] if all logits are NaN or -infinity.
    pub fn sample_categorical(&mut self, logits: &[f32], seed: Option<u64>) -> Result<u32> {
        if logits.is_empty() {
            return Err(Error::InvalidShape("Logits slice is empty".to_owned()));
        }
        if let Some(s) = seed {
            self.set_seed(s);
        }
        let sum_prob = self.populate_exp_candidates(logits, 1).ok_or_else(|| {
            Error::NanPoisoning(
                "All logits are NaN or -infinity during categorical sampling".to_owned(),
            )
        })?;
        let target = uniform_open01_from_u64(self.rng.next()) * sum_prob;
        let mut cumsum = 0.0f32;
        for &(i, p) in &self.indexed_vals {
            cumsum += p;
            if target <= cumsum {
                return u32::try_from(i).map_err(|e| Error::Compute(e.to_string()));
            }
        }
        let last_idx = self
            .indexed_vals
            .last()
            .map(|&(i, _)| i)
            .ok_or_else(|| Error::NanPoisoning("Categorical table empty".to_owned()))?;
        u32::try_from(last_idx).map_err(|e| Error::Compute(e.to_string()))
    }

    /// Sample one token using Gumbel-Max perturbation sampling.
    ///
    /// # Errors
    /// Returns [`Error::NanPoisoning`] if all logits are NaN or -infinity.
    pub fn sample_gumbel_max(&mut self, logits: &[f32], seed: Option<u64>) -> Result<u32> {
        if logits.is_empty() {
            return Err(Error::InvalidShape("Logits slice is empty".to_owned()));
        }
        if let Some(s) = seed {
            self.set_seed(s);
        }
        let (mut best_perturbed, mut best_idx, mut found_valid) =
            (f32::NEG_INFINITY, 0usize, false);
        for (i, &v) in logits
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan() && **v > f32::NEG_INFINITY)
        {
            found_valid = true;
            let u = uniform_open01_from_u64(self.rng.next());
            let perturbed = v - (-u.ln()).ln();
            if perturbed > best_perturbed {
                best_perturbed = perturbed;
                best_idx = i;
            }
        }
        if !found_valid {
            return Err(Error::NanPoisoning(
                "All logits are NaN or -infinity during Gumbel-Max sampling".to_owned(),
            ));
        }
        u32::try_from(best_idx).map_err(|e| Error::Compute(e.to_string()))
    }

    fn run_stage(
        &mut self,
        stage: SamplerStage,
        logits: &mut [f32],
        ctx: ChainStepContext<'_>,
    ) -> bool {
        let config = ctx.config;
        let history = ctx.history;
        let bitmask = ctx.bitmask;
        let is_greedy = ctx.is_greedy;
        match stage {
            SamplerStage::LogitBias if !config.logit_bias.is_empty() => {
                for &(tok, bias) in &config.logit_bias {
                    if bias.is_finite()
                        && let Some(logit) =
                            usize::try_from(tok.get()).map_or(None, |idx| logits.get_mut(idx))
                        && !logit.is_nan()
                    {
                        *logit += bias;
                    }
                }
                true
            }
            SamplerStage::Penalties
                if config.repetition_penalty.is_some()
                    || config.frequency_penalty.is_some()
                    || config.presence_penalty.is_some() =>
            {
                self.apply_penalties(
                    logits,
                    history,
                    config.repetition_penalty,
                    config.frequency_penalty,
                    config.presence_penalty,
                );
                true
            }
            SamplerStage::Dry => config.dry_config.as_ref().is_some_and(|d| {
                if d.multiplier <= 0.0 {
                    return false;
                }
                self.apply_dry_in_place(logits, history, d);
                true
            }),
            SamplerStage::TopNSigma => config.top_n_sigma.is_some_and(|ns| {
                (ns > 0.0)
                    .then(|| Self::apply_top_n_sigma(logits, ns))
                    .is_some()
            }),
            SamplerStage::TopK if !is_greedy => {
                config.top_k.map(|k| self.apply_top_k(logits, k)).is_some()
            }
            SamplerStage::Typical if !is_greedy => config
                .typical_p
                .map(|tp| self.apply_typical(logits, tp))
                .is_some(),
            SamplerStage::TopP if !is_greedy => {
                config.top_p.map(|p| self.apply_top_p(logits, p)).is_some()
            }
            SamplerStage::MinP if !is_greedy => config
                .min_p
                .map(|mp| self.apply_min_p(logits, mp))
                .is_some(),
            SamplerStage::Xtc if !is_greedy => config
                .xtc_config
                .map(|xtc| self.apply_xtc(logits, xtc))
                .is_some(),
            SamplerStage::TempExt if !is_greedy => {
                self.apply_temp_ext(logits, config.temperature, config.temp_ext);
                true
            }
            SamplerStage::AdaptiveP if !is_greedy => config
                .adaptive_p
                .map(|ap| self.apply_adaptive_p(logits, ap))
                .is_some(),
            SamplerStage::MirostatV2 if !is_greedy => config
                .mirostat_v2
                .map(|m| self.apply_mirostat_v2(logits, m))
                .is_some(),
            SamplerStage::GrammarLazy => bitmask.is_some_and(|mask| {
                config
                    .grammar_triggered(history)
                    .then(|| self.apply_token_bitmask(logits, mask))
                    .is_some()
            }),
            SamplerStage::Infill if !config.infill_eog_tokens.is_empty() => {
                if let Some(sum_all) = self.populate_exp_candidates(logits, 1) {
                    let sum_eog: f32 = self
                        .indexed_vals
                        .iter()
                        .filter(|&&(i, _)| {
                            u32::try_from(i).is_ok_and(|id| config.infill_eog_tokens.contains(&id))
                        })
                        .map(|&(_, e)| e)
                        .sum();
                    if sum_eog * 3.0 >= sum_all {
                        for (i, logit) in logits.iter_mut().enumerate() {
                            if !u32::try_from(i)
                                .is_ok_and(|id| config.infill_eog_tokens.contains(&id))
                            {
                                *logit = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
                true
            }
            SamplerStage::Dist => true,
            _ => false,
        }
    }

    fn run_stage_with_mode(
        &mut self,
        stage: SamplerStage,
        logits: &mut [f32],
        ctx: ChainStepContext<'_>,
        mode: &mut ChainExecutionMode,
    ) -> bool {
        match *mode {
            ChainExecutionMode::CompactCandidates => {
                self.run_stage_compact(stage, logits, ctx, mode)
            }
            ChainExecutionMode::FullVocab => {
                if stage == SamplerStage::TopK && !ctx.is_greedy {
                    let Some(k) = ctx.config.top_k else {
                        return false;
                    };
                    if self.apply_top_k_entering_compact(logits, k)
                        == TopKStageOutcome::EnteredCompact
                    {
                        *mode = ChainExecutionMode::CompactCandidates;
                    }
                    true
                } else {
                    self.run_stage(stage, logits, ctx)
                }
            }
        }
    }

    fn sample_terminal_token(
        &mut self,
        logits: &[f32],
        config: &SamplingParams,
        is_greedy: bool,
        mode: ChainExecutionMode,
    ) -> Result<u32> {
        let strategy = if is_greedy {
            SamplingStrategy::Greedy
        } else {
            config.strategy
        };
        match (mode, strategy) {
            (ChainExecutionMode::CompactCandidates, SamplingStrategy::Greedy) => {
                self.sample_argmax_compact()
            }
            (ChainExecutionMode::CompactCandidates, SamplingStrategy::Categorical) => {
                self.sample_categorical_compact(None)
            }
            (ChainExecutionMode::CompactCandidates, SamplingStrategy::GumbelMax) => {
                self.sample_gumbel_max_compact(None)
            }
            (ChainExecutionMode::FullVocab, SamplingStrategy::Greedy) => self.sample_argmax(logits),
            (ChainExecutionMode::FullVocab, SamplingStrategy::Categorical) => {
                self.sample_categorical(logits, None)
            }
            (ChainExecutionMode::FullVocab, SamplingStrategy::GumbelMax) => {
                self.sample_gumbel_max(logits, None)
            }
        }
    }

    fn compute_step_logprobs(
        &self,
        logits: &[f32],
        pre_filter_logits: Option<&[f32]>,
        token_id: TokenId,
        top_n: usize,
        mode: ChainExecutionMode,
    ) -> CompactLogprobsOutput {
        match mode {
            ChainExecutionMode::CompactCandidates => {
                let finite_count = self
                    .compact_candidates
                    .iter()
                    .filter(|cand| cand.logit.is_finite())
                    .count();
                if finite_count < top_n.max(1)
                    && let Some(saved) = pre_filter_logits
                {
                    let (chosen_logprob, top_logprobs) = compute_logprobs(saved, token_id, top_n);
                    CompactLogprobsOutput {
                        chosen_logprob,
                        top_logprobs,
                    }
                } else {
                    compute_logprobs_compact(&self.compact_candidates, token_id, top_n)
                }
            }
            ChainExecutionMode::FullVocab => {
                let src = if logits.iter().filter(|v| v.is_finite()).count() < top_n.max(1) {
                    pre_filter_logits.unwrap_or(logits)
                } else {
                    logits
                };
                let (chosen_logprob, top_logprobs) = compute_logprobs(src, token_id, top_n);
                CompactLogprobsOutput {
                    chosen_logprob,
                    top_logprobs,
                }
            }
        }
    }

    /// Apply every stage of the effective chain without the terminal draw, retaining post-`TopK`
    /// survivors in [`Self::compact_candidates`] whenever compact top-K activates.
    ///
    /// Callers that own the terminal draw (the `flm-engine` 53-bit categorical sampler) inspect
    /// [`ChainExecutionSummary::mode`] and sample directly from [`Self::compact_candidates`]
    /// without materializing `-inf` across or re-scanning the full `logits` slice.
    #[must_use]
    pub fn apply_chain_compact(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        bitmask: Option<&[u32]>,
        config: &SamplingParams,
    ) -> ChainExecutionSummary {
        self.compact_candidates.clear();
        let ctx = ChainStepContext {
            history,
            bitmask,
            config,
            is_greedy: config.is_greedy(),
        };
        let mut mode = ChainExecutionMode::FullVocab;
        let mut executed_stages = 0_usize;
        for &stage in config.effective_chain() {
            if self.run_stage_with_mode(stage, logits, ctx, &mut mode) {
                executed_stages += 1;
            }
        }
        ChainExecutionSummary {
            executed_stages,
            mode,
        }
    }

    /// Apply every stage of the effective chain to `logits` in-place without the terminal draw,
    /// returning how many stages executed (`L164.C.1`).
    ///
    /// Runs post-`TopK` stages compactly over [`Self::compact_candidates`] when top-K is active
    /// and materializes the surviving scores back into `logits` in a single pass.
    pub fn apply_chain(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        bitmask: Option<&[u32]>,
        config: &SamplingParams,
    ) -> usize {
        let summary = self.apply_chain_compact(logits, history, bitmask, config);
        if summary.mode == ChainExecutionMode::CompactCandidates {
            self.materialize_compact_into(logits);
        }
        summary.executed_stages
    }

    /// Execute the ordered `llama.cpp` sampler chain and return [`SampleOutput`] (`L137.E.1`).
    ///
    /// # Errors
    /// Returns [`Error::NanPoisoning`] or [`Error::InvalidShape`] if logits are invalid.
    pub fn sample_with_output(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        bitmask: Option<&[u32]>,
        config: &SamplingParams,
    ) -> Result<SampleOutput> {
        if logits.is_empty() {
            return Err(Error::InvalidShape("Logits slice is empty".to_owned()));
        }
        if let Some(s) = config.seed {
            let h_len = match u64::try_from(history.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let step_seed = if history.is_empty() {
                s
            } else {
                s.wrapping_add(h_len).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            };
            self.set_seed(step_seed);
        }
        self.compact_candidates.clear();
        let is_greedy = config.is_greedy();
        let want_logprobs = config.logprobs || config.top_logprobs.is_some_and(|n| n > 0);
        let top_n = config.top_logprobs.map_or(0, |n| n.min(MAX_TOP_LOGPROBS));
        let mut pre_filter_logits: Option<Vec<f32>> = None;
        let mut executed_stages = Vec::with_capacity(SamplerStage::DEFAULT_CHAIN.len());
        let mut mode = ChainExecutionMode::FullVocab;
        let ctx = ChainStepContext {
            history,
            bitmask,
            config,
            is_greedy,
        };

        for &stage in config.effective_chain() {
            if want_logprobs && pre_filter_logits.is_none() && stage.is_truncation() {
                pre_filter_logits = Some(logits.to_vec());
            }
            if self.run_stage_with_mode(stage, logits, ctx, &mut mode) {
                if stage == SamplerStage::TempExt
                    && let Some(saved) = &mut pre_filter_logits
                {
                    self.apply_temp_ext(saved, config.temperature, config.temp_ext);
                }
                executed_stages.push(stage);
            }
        }

        let raw_tok = self.sample_terminal_token(logits, config, is_greedy, mode)?;
        let token_id = TokenId::new(raw_tok);
        let lp_out = want_logprobs.then(|| {
            self.compute_step_logprobs(logits, pre_filter_logits.as_deref(), token_id, top_n, mode)
        });
        let logprob = lp_out.as_ref().map(|lp| lp.chosen_logprob);
        let top_logprobs = lp_out.map_or_else(Vec::new, |lp| lp.top_logprobs);
        Ok(SampleOutput {
            token_id,
            logprob,
            top_logprobs,
            executed_stages,
        })
    }

    /// Execute the full sampling pipeline on `logits` in-place given `history`, optional `bitmask`, and `config`.
    ///
    /// # Errors
    /// Returns [`Error::NanPoisoning`] or [`Error::InvalidShape`] if logits are invalid.
    pub fn sample(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        bitmask: Option<&[u32]>,
        config: &SamplerConfig,
    ) -> Result<u32> {
        Ok(self
            .sample_with_output(logits, history, bitmask, config)?
            .token_id
            .get())
    }
}

#[cfg(test)]
mod tests;

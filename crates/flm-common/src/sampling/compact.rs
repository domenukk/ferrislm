//! Compact top-K candidate extraction and L1-cache host sampling stages.
//!
//! When `top_k` narrows a full vocabulary (`152K..262K` logits) down to a bounded set of
//! surviving candidates, extracting indexed [`CandidateLogit`] entries in a single read-only
//! pass via a size-`k` min-heap lets every downstream truncation, scaling, logprob, and
//! terminal draw stage execute over `O(k)` entries in L1 cache instead of re-scanning the
//! entire vocabulary slice.

use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
};

use fast_rands::Rand;

use super::{
    AdaptivePConfig, BITS_PER_BITSET_WORD, BITSET_BIT_MASK, BITSET_WORD_SHIFT, EPSILON_PROB,
    FLOAT_IDENTITY_EPSILON, LogitSamplerPipeline, MAX_TOP_LOGPROBS, MirostatV2Config, SamplerStage,
    SamplingParams, TempExtConfig, XtcConfig, f64_to_f32_lossy, mask_below,
    uniform_open01_from_u64, usize_to_f32_hi_lo,
};
use crate::{Error, Result, TokenId};

/// Upper bound on `top_k` for compact min-heap candidate extraction.
///
/// Covers all practical sampling cutoffs (`1..=128` and beyond) while keeping both the min-heap
/// and compact candidate scratch buffers bounded inside L1/L2 cache (`<= 32 KiB` each).
pub const COMPACT_TOP_K_MAX: usize = 4_096;

/// Default initial capacity reserved for compact top-K scratch buffers.
pub(super) const DEFAULT_COMPACT_CANDIDATE_CAPACITY: usize = 256;

const UNIT_SCALE: f32 = 1.0;
const MIN_SINGLE_CANDIDATE: usize = 1;
const MIN_PAIR_CANDIDATES: usize = 2;
const XTC_MAX_THRESHOLD: f32 = 0.5;
const ADAPTIVE_P_MAX_DECAY: f32 = 0.999;
const ADAPTIVE_P_MIN_FLOOR: f32 = 0.01;
const ADAPTIVE_P_MAX_FLOOR: f32 = 0.95;
const MIROSTAT_INITIAL_MU_FACTOR: f32 = 2.0;
const INFILL_EOG_BOOST_FACTOR: f32 = 3.0;

/// Indexed logit candidate retained during compact top-K host sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateLogit {
    /// Vocabulary token index.
    pub token_id: u32,
    /// Unnormalized logit score for [`Self::token_id`].
    pub logit: f32,
}

/// Execution representation after running the host sampler chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainExecutionMode {
    /// No compact top-K reduction is active; the full `logits` slice holds post-chain scores.
    FullVocab,
    /// Active survivors live in [`LogitSamplerPipeline::compact_candidates`] in strictly ascending
    /// `token_id` order, so downstream draws can skip scanning `-inf` entries in `logits`.
    CompactCandidates,
}

/// Summary returned by [`LogitSamplerPipeline::apply_chain_compact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainExecutionSummary {
    /// Number of sampler chain stages that executed.
    pub executed_stages: usize,
    /// Where post-chain candidates reside.
    pub mode: ChainExecutionMode,
}

/// Borrowed per-step inputs threaded through stage dispatch helpers.
#[derive(Debug, Clone, Copy)]
pub(super) struct ChainStepContext<'a> {
    pub(super) history: &'a [u32],
    pub(super) bitmask: Option<&'a [u32]>,
    pub(super) config: &'a SamplingParams,
    pub(super) is_greedy: bool,
}

/// Log-softmax outputs computed directly from compact candidates.
#[derive(Debug, Clone)]
pub(super) struct CompactLogprobsOutput {
    pub(super) chosen_logprob: f32,
    pub(super) top_logprobs: Vec<(TokenId, f32)>,
}

/// Total-order wrapper ranking [`CandidateLogit`] from worst to best (higher `logit` is greater;
/// ties favor smaller `token_id`, matching descending-logit / ascending-index tie-breaking).
///
/// Wrapped in [`Reverse`] inside [`BinaryHeap`] so `peek()` always exposes the *worst* kept
/// candidate for `O(1)` rejection checks.
#[derive(Debug, Clone, Copy)]
pub(super) struct RankedCandidate {
    pub(super) candidate: CandidateLogit,
}

impl RankedCandidate {
    #[inline]
    pub(super) const fn new(candidate: CandidateLogit) -> Self {
        Self { candidate }
    }
}

impl PartialEq for RankedCandidate {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.candidate.logit.to_bits() == other.candidate.logit.to_bits()
            && self.candidate.token_id == other.candidate.token_id
    }
}

impl Eq for RankedCandidate {}

impl PartialOrd for RankedCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.candidate
            .logit
            .total_cmp(&other.candidate.logit)
            .then_with(|| other.candidate.token_id.cmp(&self.candidate.token_id))
    }
}

/// Result of a single-pass bounded min-heap top-K scan over `logits`.
#[derive(Debug, Clone, Copy)]
pub(super) enum HeapScanOutcome {
    /// At most `k` selectable logits existed; all of them sit in `top_k_heap_buf` in strictly
    /// ascending `token_id` order and no cutoff masking is required.
    AtMostKSelectable,
    /// More than `k` selectable logits existed; `top_k_heap_buf` holds the exact `k` winners and
    /// every rejected logit is strictly below `threshold`.
    UniqueCutoff { threshold: f32 },
    /// More than `k` selectable logits existed and at least one rejected logit tied with
    /// `threshold`; every selectable logit `>= threshold` survives under top-K threshold semantics.
    TiedCutoff { threshold: f32 },
}

/// Outcome of executing [`SamplerStage::TopK`] from [`ChainExecutionMode::FullVocab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TopKStageOutcome {
    /// Active survivors were extracted into `compact_candidates` in ascending `token_id` order.
    EnteredCompact,
    /// Top-K completed in-place on `logits` (no-op, `k > COMPACT_TOP_K_MAX`, or massive tie).
    AppliedFullVocab,
}

/// Whether `value` is a selectable candidate logit (neither `NaN` nor `-inf`).
#[inline]
pub(super) fn is_selectable_logit(value: f32) -> bool {
    !value.is_nan() && value > f32::NEG_INFINITY
}

/// Return `vocab_len` as `u32` when `k` is eligible for bounded min-heap compact top-K extraction.
#[inline]
pub(super) fn compact_vocab_len_u32(vocab_len: usize, k: usize) -> Option<u32> {
    if k == 0 || k >= vocab_len || k > COMPACT_TOP_K_MAX {
        return None;
    }
    match u32::try_from(vocab_len) {
        Ok(len_u32) => Some(len_u32),
        Err(err) => {
            tracing::debug!(
                vocab_len,
                error = %err,
                "Vocabulary length exceeds u32::MAX; staying on full-vocab sampling path"
            );
            None
        }
    }
}

#[inline]
fn token_id_to_usize(token_id: u32) -> Option<usize> {
    match usize::try_from(token_id) {
        Ok(idx) => Some(idx),
        Err(err) => {
            tracing::warn!(token_id, error = %err, "Token ID exceeds platform usize range");
            None
        }
    }
}

#[inline]
fn max_finite_compact(candidates: &[CandidateLogit]) -> f32 {
    candidates
        .iter()
        .map(|cand| cand.logit)
        .filter(|logit| logit.is_finite())
        .fold(f32::NEG_INFINITY, f32::max)
}

#[inline]
fn consider_heap_candidate(
    heap: &mut BinaryHeap<Reverse<RankedCandidate>>,
    cand: CandidateLogit,
    min_logit: &mut f32,
    max_rejected_logit: &mut f32,
) {
    if cand.logit > *min_logit {
        if *min_logit > *max_rejected_logit {
            *max_rejected_logit = *min_logit;
        }
        if let Some(mut slot) = heap.peek_mut() {
            slot.0.candidate = cand;
        }
        if let Some(next_min) = heap.peek() {
            *min_logit = next_min.0.candidate.logit;
        }
    } else if cand.logit > *max_rejected_logit {
        *max_rejected_logit = cand.logit;
    }
}

fn stage_requires_full_vocab_materialization(stage: SamplerStage, config: &SamplingParams) -> bool {
    match stage {
        SamplerStage::LogitBias => !config.logit_bias.is_empty(),
        SamplerStage::Penalties => {
            config.repetition_penalty.is_some()
                || config.frequency_penalty.is_some()
                || config.presence_penalty.is_some()
        }
        SamplerStage::Dry => config
            .dry_config
            .as_ref()
            .is_some_and(|dry| dry.multiplier > 0.0),
        _ => false,
    }
}

/// Compute exact log-softmax (`ln P(token)`) for `chosen_token` and up to `top_n <= 20` entries
/// directly from compact [`CandidateLogit`] survivors.
#[must_use]
pub(super) fn compute_logprobs_compact(
    candidates: &[CandidateLogit],
    chosen_token: TokenId,
    top_n: usize,
) -> CompactLogprobsOutput {
    let cap = top_n.min(MAX_TOP_LOGPROBS);
    let max_val = max_finite_compact(candidates);
    if !max_val.is_finite() {
        return CompactLogprobsOutput {
            chosen_logprob: f32::NEG_INFINITY,
            top_logprobs: Vec::new(),
        };
    }
    let mut sum_exp = 0.0_f32;
    let mut top: Vec<(TokenId, f32)> = Vec::with_capacity(cap.saturating_add(1));
    let mut chosen_logit: Option<f32> = None;
    let chosen_id = chosen_token.get();
    for &cand in candidates {
        if !cand.logit.is_finite() {
            continue;
        }
        let logit = cand.logit;
        if cand.token_id == chosen_id {
            chosen_logit = Some(logit);
        }
        sum_exp += (logit - max_val).exp();
        if cap > 0
            && (top.len() < cap || logit > top.last().map_or(f32::NEG_INFINITY, |entry| entry.1))
        {
            let pos = top.partition_point(|&(tok, lv)| {
                lv > logit || (lv.to_bits() == logit.to_bits() && tok.get() < cand.token_id)
            });
            top.insert(pos, (TokenId::new(cand.token_id), logit));
            top.truncate(cap);
        }
    }
    let log_denom = max_val + sum_exp.ln();
    let effective_chosen = chosen_logit.unwrap_or(max_val);
    for entry in &mut top {
        entry.1 -= log_denom;
    }
    CompactLogprobsOutput {
        chosen_logprob: effective_chosen - log_denom,
        top_logprobs: top,
    }
}

impl LogitSamplerPipeline {
    /// Return the active compact [`CandidateLogit`] slice populated when
    /// [`Self::apply_chain_compact`] returns [`ChainExecutionMode::CompactCandidates`].
    ///
    /// Entries are strictly sorted in ascending `token_id` order.
    #[must_use]
    pub fn compact_candidates(&self) -> &[CandidateLogit] {
        &self.compact_candidates
    }

    pub(super) fn scan_top_k_heap(
        &mut self,
        logits: &[f32],
        vocab_len_u32: u32,
        k: usize,
    ) -> HeapScanOutcome {
        let mut buf = std::mem::take(&mut self.top_k_heap_buf);
        buf.clear();
        let needed = k.saturating_sub(buf.capacity());
        if needed > 0 {
            buf.reserve(needed);
        }

        let mut iter = (0_u32..vocab_len_u32).zip(logits.iter());
        for (token_id, &logit) in &mut iter {
            if !is_selectable_logit(logit) {
                continue;
            }
            buf.push(Reverse(RankedCandidate::new(CandidateLogit {
                token_id,
                logit,
            })));
            if buf.len() == k {
                break;
            }
        }

        if buf.len() < k {
            self.top_k_heap_buf = buf;
            return HeapScanOutcome::AtMostKSelectable;
        }

        // Probe for the first selectable element beyond `k` before paying for Floyd heapify;
        // if none exists, `buf` remains untouched in strictly ascending `token_id` order.
        let mut first_overflow: Option<CandidateLogit> = None;
        for (token_id, &logit) in &mut iter {
            if is_selectable_logit(logit) {
                first_overflow = Some(CandidateLogit { token_id, logit });
                break;
            }
        }
        let Some(first_extra) = first_overflow else {
            self.top_k_heap_buf = buf;
            return HeapScanOutcome::AtMostKSelectable;
        };

        let mut heap = BinaryHeap::from(buf);
        let Some(initial_min) = heap.peek() else {
            self.top_k_heap_buf = heap.into_vec();
            return HeapScanOutcome::AtMostKSelectable;
        };
        let mut min_logit = initial_min.0.candidate.logit;
        let mut max_rejected_logit = f32::NEG_INFINITY;

        consider_heap_candidate(
            &mut heap,
            first_extra,
            &mut min_logit,
            &mut max_rejected_logit,
        );
        for (token_id, &logit) in iter {
            if is_selectable_logit(logit) {
                consider_heap_candidate(
                    &mut heap,
                    CandidateLogit { token_id, logit },
                    &mut min_logit,
                    &mut max_rejected_logit,
                );
            }
        }

        self.top_k_heap_buf = heap.into_vec();
        if max_rejected_logit < min_logit {
            HeapScanOutcome::UniqueCutoff {
                threshold: min_logit,
            }
        } else {
            HeapScanOutcome::TiedCutoff {
                threshold: min_logit,
            }
        }
    }

    pub(super) fn apply_top_k_entering_compact(
        &mut self,
        logits: &mut [f32],
        k: usize,
    ) -> TopKStageOutcome {
        let Some(vocab_len_u32) = compact_vocab_len_u32(logits.len(), k) else {
            self.apply_top_k(logits, k);
            return TopKStageOutcome::AppliedFullVocab;
        };
        self.compact_candidates.clear();
        let needed = k.saturating_sub(self.compact_candidates.capacity());
        if needed > 0 {
            self.compact_candidates.reserve(needed);
        }
        match self.scan_top_k_heap(logits, vocab_len_u32, k) {
            HeapScanOutcome::AtMostKSelectable => {
                self.compact_candidates
                    .extend(self.top_k_heap_buf.drain(..).map(|entry| entry.0.candidate));
                TopKStageOutcome::EnteredCompact
            }
            HeapScanOutcome::UniqueCutoff { .. } => {
                self.compact_candidates
                    .extend(self.top_k_heap_buf.drain(..).map(|entry| entry.0.candidate));
                self.compact_candidates
                    .sort_unstable_by_key(|cand| cand.token_id);
                TopKStageOutcome::EnteredCompact
            }
            HeapScanOutcome::TiedCutoff { threshold } => {
                self.top_k_heap_buf.clear();
                for (token_id, &logit) in (0_u32..vocab_len_u32).zip(logits.iter()) {
                    if is_selectable_logit(logit) && logit >= threshold {
                        if self.compact_candidates.len() >= COMPACT_TOP_K_MAX {
                            self.compact_candidates.clear();
                            mask_below(logits, threshold);
                            return TopKStageOutcome::AppliedFullVocab;
                        }
                        self.compact_candidates
                            .push(CandidateLogit { token_id, logit });
                    }
                }
                TopKStageOutcome::EnteredCompact
            }
        }
    }

    /// Scatter surviving [`Self::compact_candidates`] back into `logits`, masking non-survivors
    /// to `-inf` while preserving existing `NaN` slots identically to full-vocab masking.
    pub(super) fn materialize_compact_into(&self, logits: &mut [f32]) {
        for slot in logits.iter_mut() {
            if !slot.is_nan() {
                *slot = f32::NEG_INFINITY;
            }
        }
        for cand in &self.compact_candidates {
            if let Some(idx) = token_id_to_usize(cand.token_id)
                && let Some(slot) = logits.get_mut(idx)
            {
                *slot = cand.logit;
            }
        }
    }

    fn populate_exp_from_compact(&mut self, min_len: usize) -> Option<f32> {
        let max_val = max_finite_compact(&self.compact_candidates);
        self.indexed_vals.clear();
        let needed = self
            .compact_candidates
            .len()
            .saturating_sub(self.indexed_vals.capacity());
        if needed > 0 {
            self.indexed_vals.reserve(needed);
        }
        if !max_val.is_finite() {
            return None;
        }
        let mut sum_exp = 0.0_f64;
        for (compact_idx, cand) in self.compact_candidates.iter().enumerate() {
            if cand.logit.is_finite() {
                let weight = (cand.logit - max_val).exp();
                if weight > 0.0 && weight.is_finite() {
                    sum_exp += f64::from(weight);
                    self.indexed_vals.push((compact_idx, weight));
                }
            }
        }
        let sum_f32 = f64_to_f32_lossy(sum_exp, f32::INFINITY);
        (self.indexed_vals.len() >= min_len && sum_f32 > 0.0 && sum_f32.is_finite())
            .then_some(sum_f32)
    }

    fn mask_tail_from_compact(&mut self, keep_count: usize) {
        if let Some(tail) = self
            .indexed_vals
            .get(keep_count.max(MIN_SINGLE_CANDIDATE)..)
        {
            for &(compact_idx, _) in tail {
                if let Some(cand) = self.compact_candidates.get_mut(compact_idx) {
                    cand.logit = f32::NEG_INFINITY;
                }
            }
        }
    }

    fn apply_top_k_compact(&mut self, k: usize) {
        if k == 0 || k >= self.compact_candidates.len() {
            return;
        }
        self.finite_vals.clear();
        let needed = self
            .compact_candidates
            .len()
            .saturating_sub(self.finite_vals.capacity());
        if needed > 0 {
            self.finite_vals.reserve(needed);
        }
        self.finite_vals
            .extend(self.compact_candidates.iter().map(|cand| cand.logit));
        let target_idx = self.finite_vals.len() - k;
        self.finite_vals
            .select_nth_unstable_by(target_idx, f32::total_cmp);
        if let Some(&threshold) = self.finite_vals.get(target_idx) {
            self.compact_candidates
                .retain(|cand| cand.logit >= threshold);
        }
    }

    fn apply_top_n_sigma_compact(&mut self, n_sigma: f32) {
        if !n_sigma.is_finite() || n_sigma <= 0.0 {
            return;
        }
        let mut max_val = f32::NEG_INFINITY;
        let mut sum = 0.0_f32;
        let mut count = 0.0_f32;
        for cand in &self.compact_candidates {
            if cand.logit.is_finite() {
                max_val = max_val.max(cand.logit);
                sum += cand.logit;
                count += UNIT_SCALE;
            }
        }
        if count > UNIT_SCALE && max_val.is_finite() {
            let mean = sum / count;
            let var_sum: f32 = self
                .compact_candidates
                .iter()
                .filter(|cand| cand.logit.is_finite())
                .map(|cand| (cand.logit - mean) * (cand.logit - mean))
                .sum();
            let threshold = max_val - n_sigma * (var_sum / count).sqrt();
            self.compact_candidates
                .retain(|cand| cand.logit >= threshold);
        }
    }

    fn apply_typical_compact(&mut self, p: f32) {
        if !p.is_finite() || p <= 0.0 || p >= UNIT_SCALE {
            return;
        }
        let Some(sum_exp) = self.populate_exp_from_compact(MIN_PAIR_CANDIDATES) else {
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
        let keep = self.cumsum_keep_count(p);
        self.mask_tail_from_compact(keep);
        self.compact_candidates
            .retain(|cand| is_selectable_logit(cand.logit));
    }

    fn apply_top_p_compact(&mut self, p: f32) {
        if p.is_finite()
            && p > 0.0
            && p < UNIT_SCALE
            && let Some(sum_exp) = self.populate_exp_from_compact(MIN_SINGLE_CANDIDATE)
        {
            self.sort_indexed_desc();
            let keep = self
                .cumsum_keep_count(p * sum_exp)
                .max(MIN_SINGLE_CANDIDATE);
            let floor = self
                .indexed_vals
                .get(keep - 1)
                .and_then(|&(compact_idx, _)| self.compact_candidates.get(compact_idx))
                .map(|cand| cand.logit);
            self.mask_tail_from_compact(keep);
            if let Some(floor) = floor {
                for cand in &mut self.compact_candidates {
                    if cand.logit < floor {
                        cand.logit = f32::NEG_INFINITY;
                    }
                }
            }
            self.compact_candidates
                .retain(|cand| is_selectable_logit(cand.logit));
        }
    }

    fn apply_min_p_compact(&mut self, min_p: f32) {
        if min_p.is_finite() && min_p > 0.0 && min_p < UNIT_SCALE {
            let max_val = max_finite_compact(&self.compact_candidates);
            if max_val.is_finite() {
                let threshold = max_val + min_p.ln();
                self.compact_candidates
                    .retain(|cand| cand.logit >= threshold);
            }
        }
    }

    fn apply_xtc_compact(&mut self, cfg: XtcConfig) {
        if !cfg.probability.is_finite()
            || cfg.probability <= 0.0
            || !cfg.threshold.is_finite()
            || cfg.threshold <= 0.0
            || cfg.threshold > XTC_MAX_THRESHOLD
        {
            return;
        }
        if cfg.probability < UNIT_SCALE
            && uniform_open01_from_u64(self.rng.next()) >= cfg.probability
        {
            return;
        }
        let Some(sum_exp) = self.populate_exp_from_compact(MIN_PAIR_CANDIDATES) else {
            return;
        };
        self.sort_indexed_desc();
        let above = self
            .indexed_vals
            .iter()
            .take_while(|&&(_, weight)| (weight / sum_exp) >= cfg.threshold)
            .count();
        if above >= MIN_PAIR_CANDIDATES
            && let Some(to_remove) = self.indexed_vals.get(..above - 1)
        {
            for &(compact_idx, _) in to_remove {
                if let Some(cand) = self.compact_candidates.get_mut(compact_idx) {
                    cand.logit = f32::NEG_INFINITY;
                }
            }
            self.compact_candidates
                .retain(|cand| is_selectable_logit(cand.logit));
        }
    }

    fn apply_temperature_compact(&mut self, temperature: f32) {
        if temperature.is_finite()
            && temperature > FLOAT_IDENTITY_EPSILON
            && (temperature - UNIT_SCALE).abs() > FLOAT_IDENTITY_EPSILON
        {
            for cand in &mut self.compact_candidates {
                if cand.logit.is_finite() {
                    cand.logit /= temperature;
                }
            }
        }
    }

    fn apply_temp_ext_compact(&mut self, base_temp: f32, ext: Option<TempExtConfig>) {
        let Some(cfg) = ext.filter(|c| c.delta.is_finite() && c.delta > 0.0) else {
            self.apply_temperature_compact(base_temp);
            return;
        };
        if base_temp <= 0.0 || !base_temp.is_finite() {
            return;
        }
        let Some(sum_exp) = self.populate_exp_from_compact(MIN_PAIR_CANDIDATES) else {
            self.apply_temperature_compact(base_temp);
            return;
        };
        let n_valid = usize_to_f32_hi_lo(self.indexed_vals.len());
        let norm_h = (self.entropy_of_indexed(sum_exp) / n_valid.ln().max(EPSILON_PROB))
            .clamp(0.0, UNIT_SCALE);
        let min_temp = (base_temp - cfg.delta).max(EPSILON_PROB);
        let max_temp = (base_temp + cfg.delta).max(min_temp);
        self.apply_temperature_compact(
            min_temp + (max_temp - min_temp) * norm_h.powf(cfg.exponent),
        );
    }

    fn apply_adaptive_p_compact(&mut self, cfg: AdaptivePConfig) {
        if !cfg.target.is_finite() || cfg.target <= 0.0 || cfg.target >= UNIT_SCALE {
            return;
        }
        let Some(sum_exp) = self.populate_exp_from_compact(MIN_SINGLE_CANDIDATE) else {
            return;
        };
        let max_prob = (UNIT_SCALE / sum_exp).clamp(EPSILON_PROB, UNIT_SCALE);
        let decay = cfg.decay.clamp(0.0, ADAPTIVE_P_MAX_DECAY);
        self.adaptive_p_ema = if self.adaptive_p_ema.is_nan() {
            max_prob
        } else {
            self.adaptive_p_ema * decay + max_prob * (UNIT_SCALE - decay)
        };
        self.apply_min_p_compact(
            (cfg.target * self.adaptive_p_ema).clamp(ADAPTIVE_P_MIN_FLOOR, ADAPTIVE_P_MAX_FLOOR),
        );
    }

    fn apply_mirostat_v2_compact(&mut self, cfg: MirostatV2Config) {
        if !cfg.tau.is_finite() || cfg.tau <= 0.0 || !cfg.eta.is_finite() || cfg.eta <= 0.0 {
            return;
        }
        if self.mirostat_mu.is_nan() {
            self.mirostat_mu = MIROSTAT_INITIAL_MU_FACTOR * cfg.tau;
        }
        let Some(sum_exp) = self.populate_exp_from_compact(MIN_SINGLE_CANDIDATE) else {
            return;
        };
        self.sort_indexed_desc();
        let keep = self
            .indexed_vals
            .iter()
            .enumerate()
            .take_while(|&(rank, &(_, weight))| {
                rank == 0 || (-(weight / sum_exp).max(EPSILON_PROB).ln()) <= self.mirostat_mu
            })
            .count();
        let top_prob = self
            .indexed_vals
            .first()
            .map_or(UNIT_SCALE, |&(_, weight)| {
                (weight / sum_exp).max(EPSILON_PROB)
            });
        self.mirostat_mu -= cfg.eta * ((-top_prob.ln()) - cfg.tau);
        self.mask_tail_from_compact(keep);
        self.compact_candidates
            .retain(|cand| is_selectable_logit(cand.logit));
    }

    fn apply_token_bitmask_compact(&mut self, bitmask: &[u32]) {
        let total_masked_tokens = bitmask.len().saturating_mul(BITS_PER_BITSET_WORD);
        self.compact_candidates.retain(|cand| {
            let Some(idx) = token_id_to_usize(cand.token_id) else {
                return false;
            };
            if idx >= total_masked_tokens {
                return false;
            }
            bitmask
                .get(idx >> BITSET_WORD_SHIFT)
                .copied()
                .is_some_and(|word| (word & (1_u32 << (idx & BITSET_BIT_MASK))) != 0)
        });
    }

    fn apply_infill_compact(&mut self, infill_eog_tokens: &[u32]) {
        if let Some(sum_all) = self.populate_exp_from_compact(MIN_SINGLE_CANDIDATE) {
            let sum_eog: f32 = self
                .indexed_vals
                .iter()
                .filter(|&&(compact_idx, _)| {
                    self.compact_candidates
                        .get(compact_idx)
                        .is_some_and(|cand| infill_eog_tokens.contains(&cand.token_id))
                })
                .map(|&(_, weight)| weight)
                .sum();
            if sum_eog * INFILL_EOG_BOOST_FACTOR >= sum_all {
                self.compact_candidates
                    .retain(|cand| infill_eog_tokens.contains(&cand.token_id));
            }
        }
    }

    pub(super) fn sample_argmax_compact(&self) -> Result<u32> {
        self.compact_candidates
            .iter()
            .copied()
            .filter(|cand| is_selectable_logit(cand.logit))
            .max_by(|a, b| {
                a.logit
                    .total_cmp(&b.logit)
                    .then_with(|| b.token_id.cmp(&a.token_id))
            })
            .map(|cand| cand.token_id)
            .ok_or_else(|| Error::NanPoisoning("All logits are NaN or -infinity".to_owned()))
    }

    pub(super) fn sample_categorical_compact(&mut self, seed: Option<u64>) -> Result<u32> {
        if let Some(s) = seed {
            self.set_seed(s);
        }
        let sum_prob = self
            .populate_exp_from_compact(MIN_SINGLE_CANDIDATE)
            .ok_or_else(|| {
                Error::NanPoisoning(
                    "All logits are NaN or -infinity during categorical sampling".to_owned(),
                )
            })?;
        let target = uniform_open01_from_u64(self.rng.next()) * sum_prob;
        let mut cumsum = 0.0_f32;
        for &(compact_idx, weight) in &self.indexed_vals {
            cumsum += weight;
            if target <= cumsum {
                return self
                    .compact_candidates
                    .get(compact_idx)
                    .map(|cand| cand.token_id)
                    .ok_or_else(|| {
                        Error::Compute("Compact candidate index out of bounds".to_owned())
                    });
            }
        }
        self.indexed_vals
            .last()
            .and_then(|&(compact_idx, _)| self.compact_candidates.get(compact_idx))
            .map(|cand| cand.token_id)
            .ok_or_else(|| Error::NanPoisoning("Categorical table empty".to_owned()))
    }

    pub(super) fn sample_gumbel_max_compact(&mut self, seed: Option<u64>) -> Result<u32> {
        if let Some(s) = seed {
            self.set_seed(s);
        }
        let mut best_perturbed = f32::NEG_INFINITY;
        let mut best_token_id: Option<u32> = None;
        for &cand in &self.compact_candidates {
            if !is_selectable_logit(cand.logit) {
                continue;
            }
            let uniform = uniform_open01_from_u64(self.rng.next());
            let perturbed = cand.logit - (-uniform.ln()).ln();
            if best_token_id.is_none() || perturbed > best_perturbed {
                best_perturbed = perturbed;
                best_token_id = Some(cand.token_id);
            }
        }
        best_token_id.ok_or_else(|| {
            Error::NanPoisoning(
                "All logits are NaN or -infinity during Gumbel-Max sampling".to_owned(),
            )
        })
    }

    pub(super) fn run_stage_compact(
        &mut self,
        stage: SamplerStage,
        logits: &mut [f32],
        ctx: ChainStepContext<'_>,
        mode: &mut ChainExecutionMode,
    ) -> bool {
        if stage_requires_full_vocab_materialization(stage, ctx.config) {
            self.materialize_compact_into(logits);
            *mode = ChainExecutionMode::FullVocab;
            return self.run_stage(stage, logits, ctx);
        }
        match stage {
            SamplerStage::TopNSigma => ctx.config.top_n_sigma.is_some_and(|ns| {
                (ns > 0.0)
                    .then(|| self.apply_top_n_sigma_compact(ns))
                    .is_some()
            }),
            SamplerStage::TopK if !ctx.is_greedy => ctx
                .config
                .top_k
                .map(|k| self.apply_top_k_compact(k))
                .is_some(),
            SamplerStage::Typical if !ctx.is_greedy => ctx
                .config
                .typical_p
                .map(|tp| self.apply_typical_compact(tp))
                .is_some(),
            SamplerStage::TopP if !ctx.is_greedy => ctx
                .config
                .top_p
                .map(|p| self.apply_top_p_compact(p))
                .is_some(),
            SamplerStage::MinP if !ctx.is_greedy => ctx
                .config
                .min_p
                .map(|mp| self.apply_min_p_compact(mp))
                .is_some(),
            SamplerStage::Xtc if !ctx.is_greedy => ctx
                .config
                .xtc_config
                .map(|xtc| self.apply_xtc_compact(xtc))
                .is_some(),
            SamplerStage::TempExt if !ctx.is_greedy => {
                self.apply_temp_ext_compact(ctx.config.temperature, ctx.config.temp_ext);
                true
            }
            SamplerStage::AdaptiveP if !ctx.is_greedy => ctx
                .config
                .adaptive_p
                .map(|ap| self.apply_adaptive_p_compact(ap))
                .is_some(),
            SamplerStage::MirostatV2 if !ctx.is_greedy => ctx
                .config
                .mirostat_v2
                .map(|cfg| self.apply_mirostat_v2_compact(cfg))
                .is_some(),
            SamplerStage::GrammarLazy => ctx.bitmask.is_some_and(|mask| {
                ctx.config
                    .grammar_triggered(ctx.history)
                    .then(|| self.apply_token_bitmask_compact(mask))
                    .is_some()
            }),
            SamplerStage::Infill if !ctx.config.infill_eog_tokens.is_empty() => {
                self.apply_infill_compact(&ctx.config.infill_eog_tokens);
                true
            }
            SamplerStage::Dist => true,
            _ => false,
        }
    }
}

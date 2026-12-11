//! Online Expected-Value (`EV(N)`) speculative depth controller (`Track L106.E.1`).
//!
//! Provides:
//! - [`AcceptanceModel`]: Per-position conditional acceptance EWMA `rate[i]` (`alpha = 0.10`, `min_samples = 10` frontier gate).
//! - [`CostModel`]: Piecewise-linear interpolated EWMA wall-time `cost_ms(N)` (`alpha = 0.30`) with same-depth gate (`round_drafts == prev_drafts`), outlier compute clamp (`cost_clamp_fraction = 0.25`), and unclamped `Class S` `DirectIoReader` cold SSD expert DMA latency.
//! - [`SpeculativeSlotQuarantine`]: `Class S` `SlotPool` transient capacity cap and `SlotPinClass::SpeculativeTransient` quarantine preventing rejected draft tokens from evicting or polluting Hot-expert LRU entries.
//! - [`SpeculativeDepthController`]: Online `argmax_N E[committed(N)] / cost_ms(N)` controller with `N = 0` auto-parking and exponential backoff frontier probing (`4 -> 8 -> ... -> 512`).

use flm_common::policy::SlotPinClass;

/// Default EWMA learning rate for per-position conditional acceptance (`alpha = 0.10`).
pub const DEFAULT_ACCEPTANCE_EWMA_ALPHA: f64 = 0.10;

/// Minimum samples required at position `i` before advancing the acceptance frontier (`min_samples = 10`).
pub const DEFAULT_ACCEPTANCE_MIN_SAMPLES: u64 = 10;

/// Initial prior conditional acceptance rate before observations accumulate.
pub const DEFAULT_INITIAL_ACCEPTANCE_RATE: f64 = 0.70;

/// Default EWMA learning rate for per-depth wall-time cost (`alpha = 0.30`).
pub const DEFAULT_COST_EWMA_ALPHA: f64 = 0.30;

/// Maximum single-round relative compute slope innovation (`cost_clamp_fraction = 0.25`).
pub const DEFAULT_COST_CLAMP_FRACTION: f64 = 0.25;

/// Base frontier probe interval in rounds (`4`).
pub const BASE_PROBE_INTERVAL: u64 = 4;

/// Maximum exponential-backoff frontier probe interval in rounds (`512`).
pub const MAX_PROBE_INTERVAL: u64 = 512;

/// Minimum positive cost floor in milliseconds to avoid division by zero.
const MIN_COST_FLOOR_MS: f64 = 1e-6;

#[inline]
fn usize_to_f64_lossy(val: usize) -> f64 {
    match u32::try_from(val) {
        Ok(v) => f64::from(v),
        Err(_overflow) => f64::from(u32::MAX),
    }
}

/// Per-position conditional acceptance model (`L106.E.1`).
///
/// Tracks `rate[i] = P(accept_{i+1} | accept_{<=i})` using an EWMA (`alpha = 0.10`)
/// and gates frontier advancement on `samples[i] >= min_samples` (`10`).
#[derive(Debug, Clone, PartialEq)]
pub struct AcceptanceModel {
    k_max: usize,
    alpha: f64,
    min_samples: u64,
    rates: Vec<f64>,
    samples: Vec<u64>,
}

impl AcceptanceModel {
    /// Create a new [`AcceptanceModel`] for maximum draft depth `k_max`.
    #[must_use]
    pub fn new(k_max: usize) -> Self {
        Self::with_params(
            k_max,
            DEFAULT_ACCEPTANCE_EWMA_ALPHA,
            DEFAULT_ACCEPTANCE_MIN_SAMPLES,
            DEFAULT_INITIAL_ACCEPTANCE_RATE,
        )
    }

    /// Create a new [`AcceptanceModel`] with custom EWMA parameters.
    #[must_use]
    pub fn with_params(k_max: usize, alpha: f64, min_samples: u64, initial_rate: f64) -> Self {
        let clamped_rate = initial_rate.clamp(0.0, 1.0);
        Self {
            k_max,
            alpha: alpha.clamp(0.001, 1.0),
            min_samples,
            rates: vec![clamped_rate; k_max],
            samples: vec![0; k_max],
        }
    }

    /// Maximum draft depth `K_max`.
    #[must_use]
    pub const fn k_max(&self) -> usize {
        self.k_max
    }

    /// Configured frontier sample gate (`min_samples`).
    #[must_use]
    pub const fn min_samples(&self) -> u64 {
        self.min_samples
    }

    /// Conditional acceptance EWMA `rate[pos]` (`0`-indexed).
    #[must_use]
    pub fn rate(&self, pos: usize) -> f64 {
        match self.rates.get(pos) {
            Some(&val) => val,
            None => 0.0,
        }
    }

    /// Slice of all per-position conditional acceptance EWMA rates.
    #[must_use]
    pub fn rates(&self) -> &[f64] {
        &self.rates
    }

    /// Sample count recorded at position `pos`.
    #[must_use]
    pub fn sample_count(&self, pos: usize) -> u64 {
        match self.samples.get(pos) {
            Some(&val) => val,
            None => 0,
        }
    }

    /// Explicitly set the rate and sample count for position `pos`.
    pub fn set_rate(&mut self, pos: usize, rate: f64, sample_count: u64) {
        if let Some(r_slot) = self.rates.get_mut(pos) {
            *r_slot = rate.clamp(0.0, 1.0);
        }
        if let Some(s_slot) = self.samples.get_mut(pos) {
            *s_slot = sample_count;
        }
    }

    /// Seed all positions `0..k_max` with `rate` and `sample_count`.
    pub fn seed_all(&mut self, rate: f64, sample_count: u64) {
        let clamped = rate.clamp(0.0, 1.0);
        self.rates.fill(clamped);
        self.samples.fill(sample_count);
    }

    /// Contiguous frontier depth `f in 0..=k_max` where every `i < f` has `samples[i] >= min_samples`.
    #[must_use]
    pub fn frontier(&self) -> usize {
        self.samples
            .iter()
            .take_while(|&&cnt| cnt >= self.min_samples)
            .count()
    }

    /// Expected committed tokens for draft depth `n`:
    /// `E[committed(N)] = 1.0 + sum_{k=1}^N prod_{i=1}^k rate[i-1]`.
    #[must_use]
    pub fn expected_committed(&self, n: usize) -> f64 {
        if n == 0 {
            return 1.0;
        }
        let limit = n.min(self.k_max);
        let mut total = 1.0_f64;
        let mut prod = 1.0_f64;
        for i in 0..limit {
            let r = self.rate(i).clamp(0.0, 1.0);
            prod *= r;
            total += prod;
        }
        total
    }

    /// Update conditional acceptance rates from a round that proposed `proposed` drafts and accepted `accepted`.
    pub fn record_round(&mut self, proposed: usize, accepted: usize) {
        let limit = proposed.min(self.k_max);
        let clamped_accepted = accepted.min(limit);
        for i in 0..limit {
            let observed = if i < clamped_accepted { 1.0 } else { 0.0 };
            if let Some(r_slot) = self.rates.get_mut(i) {
                *r_slot = (1.0 - self.alpha).mul_add(*r_slot, self.alpha * observed);
            }
            if i <= clamped_accepted
                && let Some(s_slot) = self.samples.get_mut(i)
            {
                *s_slot = s_slot.saturating_add(1);
            }
        }
    }

    /// Update conditional acceptance rates directly with a slice of per-position probabilities `p_i in [0, 1]`.
    pub fn record_conditional_probabilities(&mut self, probabilities: &[f64]) {
        let limit = probabilities.len().min(self.k_max);
        for (i, &prob) in probabilities.iter().take(limit).enumerate() {
            let p = prob.clamp(0.0, 1.0);
            if let Some(r_slot) = self.rates.get_mut(i) {
                *r_slot = (1.0 - self.alpha).mul_add(*r_slot, self.alpha * p);
            }
            if let Some(s_slot) = self.samples.get_mut(i) {
                *s_slot = s_slot.saturating_add(1);
            }
        }
    }
}

/// Piecewise-linear interpolated EWMA wall-time cost model per draft depth `N in 0..=K_max` (`L106.E.1`).
///
/// Updates **only** when `round_drafts == prev_drafts` (same-depth gate) and clamps the
/// compute wall-time innovation by `cost_clamp_fraction = 0.25` (`v + 0.30 * (ms - v).clamp(-0.25 * v, 0.25 * v)`)
/// while adding `Class S` `DirectIoReader` cold SSD expert DMA latency (`cold_ssd_dma_ms`) **unclamped**.
#[derive(Debug, Clone, PartialEq)]
pub struct CostModel {
    k_max: usize,
    alpha: f64,
    cost_clamp_fraction: f64,
    compute_ewma_ms: Vec<Option<f64>>,
    cold_ssd_dma_ms: Vec<f64>,
    samples: Vec<u64>,
    prev_drafts: Option<usize>,
    relative_prior_slope: Option<f64>,
    synthetic_prior: Vec<bool>,
}

impl CostModel {
    /// Create a new [`CostModel`] for depths `0..=k_max`.
    #[must_use]
    pub fn new(k_max: usize) -> Self {
        Self::with_params(k_max, DEFAULT_COST_EWMA_ALPHA, DEFAULT_COST_CLAMP_FRACTION)
    }

    /// Create a new [`CostModel`] with explicit `alpha` and `cost_clamp_fraction`.
    #[must_use]
    pub fn with_params(k_max: usize, alpha: f64, cost_clamp_fraction: f64) -> Self {
        let len = k_max.saturating_add(1);
        Self {
            k_max,
            alpha: alpha.clamp(0.001, 1.0),
            cost_clamp_fraction: cost_clamp_fraction.max(0.0),
            compute_ewma_ms: vec![None; len],
            cold_ssd_dma_ms: vec![0.0; len],
            samples: vec![0; len],
            prev_drafts: None,
            relative_prior_slope: None,
            synthetic_prior: vec![false; len],
        }
    }

    /// Explicitly seed the baseline compute and cold SSD DMA cost (ms) at draft depth `n`.
    pub fn seed_depth_cost(&mut self, n: usize, compute_ms: f64, cold_ssd_dma_ms: f64) {
        if let Some(c_slot) = self.compute_ewma_ms.get_mut(n) {
            *c_slot = Some(compute_ms.max(MIN_COST_FLOOR_MS));
        }
        if let Some(d_slot) = self.cold_ssd_dma_ms.get_mut(n) {
            *d_slot = cold_ssd_dma_ms.max(0.0);
        }
        if let Some(s_slot) = self.samples.get_mut(n) {
            *s_slot = (*s_slot).max(1);
        }
        if let Some(p_slot) = self.synthetic_prior.get_mut(n) {
            *p_slot = false;
        }
    }

    /// Seed a scale-invariant relative cost prior `base_ms * (1 + slope_per_token * n)` across
    /// `0..=k_max` (`L190.C`).
    ///
    /// As soon as any depth `d` receives a real wall-clock measurement via [`Self::record_round`],
    /// all still-unmeasured prior depths automatically rescale to match the host/GPU hardware time
    /// scale so `cost(n) / cost(0)` never inverts on slow or fast devices.
    pub fn seed_relative_prior(&mut self, base_ms: f64, slope_per_token: f64) {
        let clean_base = base_ms.max(MIN_COST_FLOOR_MS);
        let clean_slope = slope_per_token.max(0.0);
        self.relative_prior_slope = Some(clean_slope);
        for n in 0..=self.k_max {
            let prior_ms = clean_base * (1.0 + clean_slope * usize_to_f64_lossy(n));
            if let Some(c_slot) = self.compute_ewma_ms.get_mut(n) {
                *c_slot = Some(prior_ms.max(MIN_COST_FLOOR_MS));
            }
            if let Some(d_slot) = self.cold_ssd_dma_ms.get_mut(n) {
                *d_slot = 0.0;
            }
            if let Some(s_slot) = self.samples.get_mut(n) {
                *s_slot = (*s_slot).max(1);
            }
            if let Some(p_slot) = self.synthetic_prior.get_mut(n) {
                *p_slot = true;
            }
        }
    }

    fn rescale_synthetic_priors(&mut self, anchor_depth: usize, anchor_compute_ms: f64) {
        let Some(slope) = self.relative_prior_slope else {
            return;
        };
        let denom = (1.0 + slope * usize_to_f64_lossy(anchor_depth)).max(MIN_COST_FLOOR_MS);
        let unit_base = (anchor_compute_ms / denom).max(MIN_COST_FLOOR_MS);
        for n in 0..=self.k_max {
            if self.synthetic_prior.get(n) == Some(&true)
                && let Some(c_slot) = self.compute_ewma_ms.get_mut(n)
            {
                let scaled = unit_base * (1.0 + slope * usize_to_f64_lossy(n));
                *c_slot = Some(scaled.max(MIN_COST_FLOOR_MS));
            }
        }
    }

    /// Set the previous round draft count (`prev_drafts`) for the same-depth gate.
    pub const fn set_prev_drafts(&mut self, prev_drafts: Option<usize>) {
        self.prev_drafts = prev_drafts;
    }

    /// Return the previous round draft depth recorded by the same-depth gate.
    #[must_use]
    pub const fn prev_drafts(&self) -> Option<usize> {
        self.prev_drafts
    }

    /// Return whether depth `n` has at least one direct sample.
    #[must_use]
    pub fn is_sampled(&self, n: usize) -> bool {
        self.compute_ewma_ms.get(n).is_some_and(Option::is_some)
    }

    /// Return the number of same-depth samples recorded for depth `n`.
    #[must_use]
    pub fn sample_count(&self, n: usize) -> u64 {
        match self.samples.get(n) {
            Some(&val) => val,
            None => 0,
        }
    }

    /// Record a verification round's compute wall-time (`compute_ms`) and `Class S` cold SSD DMA latency (`cold_ssd_dma_ms`).
    ///
    /// Enforces the **same-depth gate** (`round_drafts == prev_drafts`): returns `false` without mutating
    /// any cost estimate whenever `self.prev_drafts != Some(round_drafts)`.
    pub fn record_round(
        &mut self,
        round_drafts: usize,
        compute_ms: f64,
        cold_ssd_dma_ms: f64,
    ) -> bool {
        let same_depth = self.prev_drafts == Some(round_drafts);
        self.prev_drafts = Some(round_drafts);
        if !same_depth || round_drafts > self.k_max {
            return false;
        }

        let clean_compute = compute_ms.max(MIN_COST_FLOOR_MS);
        let was_synthetic = self.synthetic_prior.get(round_drafts) == Some(&true);
        let mut updated_compute = clean_compute;
        if let Some(c_slot) = self.compute_ewma_ms.get_mut(round_drafts) {
            let updated = if was_synthetic {
                clean_compute
            } else {
                match *c_slot {
                    Some(v) => {
                        let max_delta = self.cost_clamp_fraction * v.abs();
                        let clamped_delta = (clean_compute - v).clamp(-max_delta, max_delta);
                        v + self.alpha * clamped_delta
                    }
                    None => clean_compute,
                }
            };
            updated_compute = updated.max(MIN_COST_FLOOR_MS);
            *c_slot = Some(updated_compute);
        }
        if let Some(p_slot) = self.synthetic_prior.get_mut(round_drafts) {
            *p_slot = false;
        }
        if let Some(d_slot) = self.cold_ssd_dma_ms.get_mut(round_drafts) {
            // Class S cold SSD expert DMA latency is NEVER clamped so MoE expert-union fan-out U_l(N) prices in directly.
            *d_slot = cold_ssd_dma_ms.max(0.0);
        }
        if let Some(s_slot) = self.samples.get_mut(round_drafts) {
            *s_slot = s_slot.saturating_add(1);
        }
        self.rescale_synthetic_priors(round_drafts, updated_compute);
        true
    }

    fn direct_total_cost(&self, n: usize) -> Option<f64> {
        let compute = self.compute_ewma_ms.get(n).copied().flatten()?;
        let ssd_dma = match self.cold_ssd_dma_ms.get(n) {
            Some(&val) => val,
            None => 0.0,
        };
        Some((compute + ssd_dma).max(MIN_COST_FLOOR_MS))
    }

    /// Return the piecewise-linear interpolated total wall-time `cost_ms(n)` (`compute_ewma + unclamped cold_ssd_dma_ms`).
    #[must_use]
    pub fn cost_ms(&self, n: usize) -> Option<f64> {
        if n > self.k_max {
            return None;
        }
        if let Some(direct) = self.direct_total_cost(n) {
            return Some(direct);
        }

        let left = (0..n)
            .rev()
            .find_map(|idx| self.direct_total_cost(idx).map(|c| (idx, c)));
        let right =
            ((n + 1)..=self.k_max).find_map(|idx| self.direct_total_cost(idx).map(|c| (idx, c)));

        match (left, right) {
            (Some((l_idx, l_cost)), Some((r_idx, r_cost))) => {
                let frac = usize_to_f64_lossy(n - l_idx) / usize_to_f64_lossy(r_idx - l_idx);
                Some((l_cost + frac * (r_cost - l_cost)).max(MIN_COST_FLOOR_MS))
            }
            (Some((l2_idx, l2_cost)), None) => {
                let prev_left = (0..l2_idx)
                    .rev()
                    .find_map(|idx| self.direct_total_cost(idx).map(|c| (idx, c)));
                if let Some((l1_idx, l1_cost)) = prev_left {
                    let slope =
                        ((l2_cost - l1_cost) / usize_to_f64_lossy(l2_idx - l1_idx)).max(0.0);
                    let extra = usize_to_f64_lossy(n - l2_idx);
                    Some((l2_cost + slope * extra).max(MIN_COST_FLOOR_MS))
                } else {
                    None
                }
            }
            (None, _) => None,
        }
    }
}

/// Record of a cold expert streamed for a speculative draft token (`L106.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuarantinedExpertEntry {
    /// Speculative draft position `j >= 1` (`0` is the target active token).
    pub draft_pos: usize,
    /// Layer index.
    pub layer: u16,
    /// Expert index within `layer`.
    pub expert: u16,
    /// Active pin classification (`SlotPinClass::SpeculativeTransient` while quarantined).
    pub pin_class: SlotPinClass,
    /// Assigned LRU generation (`0` while quarantined or reclaimed; `>= 1` once promoted to `HotLru`).
    pub lru_generation: u64,
}

/// `Class S` `SlotPool` transient capacity cap and `SlotPinClass::SpeculativeTransient` quarantine (`L106.E.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeSlotQuarantine {
    free_transient_slots: usize,
    top_k_per_token: usize,
    hot_lru_capacity: usize,
    next_generation: u64,
    hot_lru: Vec<(u16, u16, u64)>,
    quarantined: Vec<QuarantinedExpertEntry>,
    reclaimed_rejected: Vec<QuarantinedExpertEntry>,
}

impl SpeculativeSlotQuarantine {
    /// Create a new [`SpeculativeSlotQuarantine`] with the given `free_transient_slots`, `top_k_per_token`, and `hot_lru_capacity`.
    #[must_use]
    pub const fn new(
        free_transient_slots: usize,
        top_k_per_token: usize,
        hot_lru_capacity: usize,
    ) -> Self {
        Self {
            free_transient_slots,
            top_k_per_token,
            hot_lru_capacity,
            next_generation: 1,
            hot_lru: Vec::new(),
            quarantined: Vec::new(),
            reclaimed_rejected: Vec::new(),
        }
    }

    /// Compute $N_{\max}^{\text{ClassS}} = \min(K_{\max}, \lfloor \text{free\_transient\_slots} / K_{\text{top\_k}} \rfloor - 1)$.
    #[must_use]
    pub const fn max_depth_cap(&self, k_max: usize) -> usize {
        compute_class_s_max_depth(k_max, self.free_transient_slots, self.top_k_per_token)
    }

    /// Update transient slot pool headroom parameters.
    pub const fn set_transient_headroom(
        &mut self,
        free_transient_slots: usize,
        top_k_per_token: usize,
    ) {
        self.free_transient_slots = free_transient_slots;
        self.top_k_per_token = top_k_per_token;
    }

    /// Seed or promote an expert `(layer, expert)` into the Hot-expert LRU.
    pub fn promote_to_hot_lru(&mut self, layer: u16, expert: u16) {
        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        if let Some(entry) = self
            .hot_lru
            .iter_mut()
            .find(|(l, e, _)| *l == layer && *e == expert)
        {
            entry.2 = generation;
            return;
        }
        if self.hot_lru.len() >= self.hot_lru_capacity
            && self.hot_lru_capacity > 0
            && let Some((min_idx, _)) = self
                .hot_lru
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, _, g))| *g)
        {
            self.hot_lru.remove(min_idx);
        }
        if self.hot_lru_capacity > 0 {
            self.hot_lru.push((layer, expert, generation));
        }
    }

    /// Stage a cold expert loaded for draft position `draft_pos`.
    ///
    /// Positions `draft_pos >= 1` are tagged `SlotPinClass::SpeculativeTransient` (`lru_generation = 0`)
    /// in quarantine without touching or evicting any Hot-expert LRU entry.
    pub fn stage_cold_expert(&mut self, draft_pos: usize, layer: u16, expert: u16) -> SlotPinClass {
        if draft_pos == 0 {
            self.promote_to_hot_lru(layer, expert);
            return SlotPinClass::ActiveStep;
        }
        let entry = QuarantinedExpertEntry {
            draft_pos,
            layer,
            expert,
            pin_class: SlotPinClass::SpeculativeTransient,
            lru_generation: 0,
        };
        self.quarantined.push(entry);
        SlotPinClass::SpeculativeTransient
    }

    /// Commit verification outcome for `accepted_drafts` (`a`):
    /// - Promotes `j <= a` from `SlotPinClass::SpeculativeTransient` into `SlotPinClass::HotLru`.
    /// - Immediately reclaims `j > a` (`lru_generation = 0`) without evicting or polluting Hot-expert LRU entries.
    pub fn commit_verification(&mut self, accepted_drafts: usize) -> (usize, usize) {
        let staged = std::mem::take(&mut self.quarantined);
        let mut promoted = 0usize;
        let mut reclaimed = 0usize;
        for mut entry in staged {
            if entry.draft_pos <= accepted_drafts {
                self.promote_to_hot_lru(entry.layer, entry.expert);
                promoted = promoted.saturating_add(1);
            } else {
                entry.lru_generation = 0;
                self.reclaimed_rejected.push(entry);
                reclaimed = reclaimed.saturating_add(1);
            }
        }
        (promoted, reclaimed)
    }

    /// Return whether `(layer, expert)` is currently resident in the Hot-expert LRU.
    #[must_use]
    pub fn is_in_hot_lru(&self, layer: u16, expert: u16) -> bool {
        self.hot_lru
            .iter()
            .any(|(l, e, _)| *l == layer && *e == expert)
    }

    /// Return all active Hot-expert LRU entries `(layer, expert, lru_generation)`.
    #[must_use]
    pub fn hot_lru_entries(&self) -> &[(u16, u16, u64)] {
        &self.hot_lru
    }

    /// Return all reclaimed rejected transient entries.
    #[must_use]
    pub fn reclaimed_rejected_entries(&self) -> &[QuarantinedExpertEntry] {
        &self.reclaimed_rejected
    }
}

/// Compute $N_{\max}^{\text{ClassS}} = \min(K_{\max}, (\text{free\_transient\_slots} / \text{top\_k\_per\_token}).\text{saturating\_sub}(1))$ (`L106.E.1`).
#[must_use]
pub const fn compute_class_s_max_depth(
    k_max: usize,
    free_transient_slots: usize,
    top_k_per_token: usize,
) -> usize {
    if top_k_per_token == 0 {
        return 0;
    }
    let max_tokens_in_batch = free_transient_slots.div_euclid(top_k_per_token);
    let cap = max_tokens_in_batch.saturating_sub(1);
    if cap < k_max { cap } else { k_max }
}

/// Online Expected-Value (`EV(N)`) speculative depth controller (`L106.E.1`).
#[derive(Debug, Clone)]
pub struct SpeculativeDepthController {
    k_max: usize,
    acceptance: AcceptanceModel,
    cost: CostModel,
    quarantine: SpeculativeSlotQuarantine,
    selected_depth: usize,
    probe_interval: u64,
    rounds_since_probe: u64,
    zero_hit_rounds: u64,
    probe_intervals_observed: Vec<u64>,
}

impl SpeculativeDepthController {
    /// Create a new [`SpeculativeDepthController`] with maximum draft depth `k_max`.
    #[must_use]
    pub fn new(k_max: usize) -> Self {
        Self::with_models(k_max, AcceptanceModel::new(k_max), CostModel::new(k_max))
    }

    /// Create a new [`SpeculativeDepthController`] from explicit [`AcceptanceModel`] and [`CostModel`] priors (`L190.C`).
    #[must_use]
    pub const fn with_models(k_max: usize, acceptance: AcceptanceModel, cost: CostModel) -> Self {
        let generous_slots = k_max.saturating_add(2).saturating_mul(8);
        Self {
            k_max,
            acceptance,
            cost,
            quarantine: SpeculativeSlotQuarantine::new(generous_slots, 8, 64),
            selected_depth: 0,
            probe_interval: BASE_PROBE_INTERVAL,
            rounds_since_probe: 0,
            zero_hit_rounds: 0,
            probe_intervals_observed: Vec::new(),
        }
    }

    /// Configure `Class S` `SlotPool` transient capacity bounds and Hot-expert LRU quarantine capacity.
    #[must_use]
    pub fn with_class_s_quarantine(
        mut self,
        free_transient_slots: usize,
        top_k_per_token: usize,
        hot_lru_capacity: usize,
    ) -> Self {
        self.quarantine =
            SpeculativeSlotQuarantine::new(free_transient_slots, top_k_per_token, hot_lru_capacity);
        self
    }

    /// Borrow the [`AcceptanceModel`].
    #[must_use]
    pub const fn acceptance_model(&self) -> &AcceptanceModel {
        &self.acceptance
    }

    /// Mutably borrow the [`AcceptanceModel`].
    pub const fn acceptance_model_mut(&mut self) -> &mut AcceptanceModel {
        &mut self.acceptance
    }

    /// Borrow the [`CostModel`].
    #[must_use]
    pub const fn cost_model(&self) -> &CostModel {
        &self.cost
    }

    /// Mutably borrow the [`CostModel`].
    pub const fn cost_model_mut(&mut self) -> &mut CostModel {
        &mut self.cost
    }

    /// Borrow the [`SpeculativeSlotQuarantine`].
    #[must_use]
    pub const fn quarantine(&self) -> &SpeculativeSlotQuarantine {
        &self.quarantine
    }

    /// Mutably borrow the [`SpeculativeSlotQuarantine`].
    pub const fn quarantine_mut(&mut self) -> &mut SpeculativeSlotQuarantine {
        &mut self.quarantine
    }

    /// Return the current `Class S` `SlotPool` maximum draft depth $N_{\max}^{\text{ClassS}}$.
    #[must_use]
    pub const fn class_s_max_depth(&self) -> usize {
        self.quarantine.max_depth_cap(self.k_max)
    }

    /// Return the effective depth search limit `min(frontier + 1, N_max^{ClassS})`.
    #[must_use]
    pub fn effective_limit(&self) -> usize {
        let class_s_cap = self.class_s_max_depth();
        self.acceptance
            .frontier()
            .saturating_add(1)
            .min(class_s_cap)
    }

    /// Compute $\text{EV}(N) = \mathbb{E}[\text{committed}(N)] / \text{cost\_ms}(N)$ for depth `n`.
    #[must_use]
    pub fn ev(&self, n: usize) -> Option<f64> {
        let cost = self.cost.cost_ms(n)?;
        Some(self.acceptance.expected_committed(n) / cost.max(MIN_COST_FLOOR_MS))
    }

    /// Evaluate `argmax_{N in 0..=limit} EV(N)`, returning `0` whenever `EV(N) <= EV(0)`.
    #[must_use]
    pub fn compute_optimal_depth(&self) -> usize {
        let limit = self.effective_limit();
        let Some(ev_0) = self.ev(0) else {
            return 0;
        };
        let mut best_n = 0usize;
        let mut best_ev = ev_0;
        for n in 1..=limit {
            if let Some(ev_n) = self.ev(n)
                && ev_n > best_ev + 1e-12
            {
                best_ev = ev_n;
                best_n = n;
            }
        }
        best_n
    }

    /// Return the currently selected optimal draft depth $N^*$.
    #[must_use]
    pub const fn selected_depth(&self) -> usize {
        self.selected_depth
    }

    /// Return the current frontier probe interval (`4 -> 8 -> ... -> 512`).
    #[must_use]
    pub const fn probe_interval(&self) -> u64 {
        self.probe_interval
    }

    /// Return the history of probe intervals fired while selection remained unchanged.
    #[must_use]
    pub fn probe_intervals_observed(&self) -> &[u64] {
        &self.probe_intervals_observed
    }

    /// Return the total number of zero-hit rounds where `requested_k > 0` produced `0` drafts (`L190.C`).
    #[must_use]
    pub const fn zero_hit_rounds(&self) -> u64 {
        self.zero_hit_rounds
    }

    /// Update `selected_depth` from the current `AcceptanceModel` and `CostModel`.
    pub fn refresh_selection(&mut self) -> usize {
        let optimal = self.compute_optimal_depth();
        if optimal != self.selected_depth {
            self.selected_depth = optimal;
            self.probe_interval = BASE_PROBE_INTERVAL;
            self.rounds_since_probe = 0;
        }
        self.selected_depth
    }

    /// Select the next draft depth `N`:
    /// 1. Seeds any unsampled depth in `0..=limit` (`limit = min(frontier + 1, N_max^{ClassS})`) first.
    /// 2. Evaluates `argmax_{N in 0..=limit} E[committed(N)] / cost_ms(N)`, returning `0` whenever `EV(N) <= EV(0)`.
    /// 3. Probes `min(selected + 1, limit)` every `probe_interval` rounds (`base = 4`, doubling on unchanged selection up to `512`, resetting to `4` on selection change).
    pub fn next_depth(&mut self) -> usize {
        let limit = self.effective_limit();
        for n in 0..=limit {
            if !self.cost.is_sampled(n) {
                return n;
            }
        }

        let optimal = self.compute_optimal_depth();
        if optimal != self.selected_depth {
            self.selected_depth = optimal;
            self.probe_interval = BASE_PROBE_INTERVAL;
            self.rounds_since_probe = 0;
            return optimal;
        }

        self.rounds_since_probe = self.rounds_since_probe.saturating_add(1);
        if self.rounds_since_probe >= self.probe_interval {
            self.probe_intervals_observed.push(self.probe_interval);
            self.rounds_since_probe = 0;
            self.probe_interval = self
                .probe_interval
                .saturating_mul(2)
                .min(MAX_PROBE_INTERVAL);
            return self.selected_depth.saturating_add(1).min(limit);
        }

        self.selected_depth
    }

    /// Record the outcome of a speculative verification round (`round_drafts`, `accepted_drafts`, `compute_ms`, `cold_ssd_dma_ms`).
    pub fn record_round(
        &mut self,
        round_drafts: usize,
        accepted_drafts: usize,
        compute_ms: f64,
        cold_ssd_dma_ms: f64,
    ) -> bool {
        let cost_updated = self
            .cost
            .record_round(round_drafts, compute_ms, cold_ssd_dma_ms);
        let was_probe_above_selected =
            round_drafts > self.selected_depth && accepted_drafts == round_drafts;
        self.acceptance.record_round(round_drafts, accepted_drafts);

        if was_probe_above_selected {
            self.probe_interval = BASE_PROBE_INTERVAL;
            self.rounds_since_probe = 0;
            let min_req = self.acceptance.min_samples();
            for i in 0..round_drafts.min(self.k_max) {
                let boosted = self.acceptance.rate(i).max(DEFAULT_INITIAL_ACCEPTANCE_RATE);
                let cnt = self.acceptance.sample_count(i).max(min_req);
                self.acceptance.set_rate(i, boosted, cnt);
            }
        }

        let quarantine_counts = self.quarantine.commit_verification(accepted_drafts);
        let new_sel = self.refresh_selection();
        tracing::debug!(
            target: "flm::speculative",
            quarantine_counts = ?quarantine_counts,
            new_selection = new_sel,
            "Committed speculative round verification"
        );
        cost_updated
    }

    /// Record a zero-hit speculative round where `requested_k > 0` draft tokens were requested
    /// from the drafter but it produced `0` candidates (`L190.C`).
    ///
    /// Decays the acceptance EWMA across `0..requested_k` (`accepted = 0`) while recording the
    /// actual `M = 1` (`depth = 0`) wall-time cost, allowing creative / zero-hit prompts to
    /// genuinely auto-park `selected_depth()` to `0` while keeping exponential-backoff frontier
    /// probing (`4 -> 8 -> ... -> 512`) active for later recovery.
    pub fn record_zero_hit_round(&mut self, requested_k: usize, compute_ms: f64) -> bool {
        if requested_k == 0 {
            return self.record_round(0, 0, compute_ms, 0.0);
        }
        self.zero_hit_rounds = self.zero_hit_rounds.saturating_add(1);
        let cost_updated = self.cost.record_round(0, compute_ms, 0.0);
        self.acceptance.record_round(requested_k, 0);
        let quarantine_counts = self.quarantine.commit_verification(0);
        let new_sel = self.refresh_selection();
        tracing::debug!(
            target: "flm::speculative",
            requested_k,
            zero_hit_rounds = self.zero_hit_rounds,
            quarantine_counts = ?quarantine_counts,
            new_selection = new_sel,
            "Committed zero-hit speculative round"
        );
        cost_updated
    }

    /// Recommend speculative draft depth $N^*(t)$ and drafter tier (`PromptLookup` / `MTP` / `DSpark`)
    /// coupled to live `Class S` `StreamingMetrics` health (`Track L120.D.1`).
    ///
    /// Scaling policy:
    /// - **`0` (`SpeculativeDrafterChoice::Disabled`)**: whenever `health.hit_rate < 0.65` (`STREAMING_HEALTH_PARK_HIT_RATE`)
    ///   or `health.io_queue_depth > 8` (`STREAMING_HEALTH_MAX_IO_QUEUE_DEPTH`) or `class_s_max_depth() == 0`.
    /// - **`4..=8` (`SpeculativeDrafterChoice::DSpark`)**: whenever `health.hit_rate >= 0.85` (`STREAMING_HEALTH_DSPARK_HIT_RATE`)
    ///   and `has_dspark` is `true` (scales smoothly from `4` at `0.85` up to `8` at `1.0` with low `io_queue_depth` and `soft_miss_rate`).
    /// - **`2` (`SpeculativeDrafterChoice::Mtp`)**: in the warm intermediate regime (`0.65 <= hit_rate < 0.85` and `io_queue_depth <= 8`),
    ///   or when `hit_rate >= 0.85` and `!has_dspark && has_mtp`.
    pub fn recommend_depth_with_streaming_health(
        &mut self,
        health: &StreamingHealthSnapshot,
        has_mtp: bool,
        has_dspark: bool,
    ) -> (usize, SpeculativeDrafterChoice) {
        let max_cap = self.class_s_max_depth().min(self.k_max);
        let clamped_hit = health.hit_rate.clamp(0.0, 1.0);
        let clamped_soft_miss = health.soft_miss_rate.clamp(0.0, 1.0);

        if clamped_hit < STREAMING_HEALTH_PARK_HIT_RATE
            || health.io_queue_depth > STREAMING_HEALTH_MAX_IO_QUEUE_DEPTH
            || max_cap == 0
        {
            self.selected_depth = 0;
            return (0, SpeculativeDrafterChoice::Disabled);
        }

        if clamped_hit >= STREAMING_HEALTH_DSPARK_HIT_RATE && has_dspark {
            let headroom_span = (1.0 - STREAMING_HEALTH_DSPARK_HIT_RATE).max(MIN_COST_FLOOR_MS);
            let hit_progress =
                ((clamped_hit - STREAMING_HEALTH_DSPARK_HIT_RATE) / headroom_span).clamp(0.0, 1.0);
            let queue_penalty = if health.io_queue_depth >= 4 {
                2usize
            } else {
                usize::from(health.io_queue_depth >= 2)
            };
            let soft_miss_penalty =
                usize::from(clamped_soft_miss > STREAMING_HEALTH_HIGH_SOFT_MISS_RATE);
            let bonus_steps = if hit_progress >= 0.85 {
                4usize
            } else if hit_progress >= 0.60 {
                3usize
            } else if hit_progress >= 0.35 {
                2usize
            } else {
                usize::from(hit_progress >= 0.15)
            };
            let raw_dspark_depth = STREAMING_HEALTH_DSPARK_MIN_DEPTH
                .saturating_add(bonus_steps)
                .saturating_sub(queue_penalty.saturating_add(soft_miss_penalty))
                .clamp(
                    STREAMING_HEALTH_DSPARK_MIN_DEPTH,
                    STREAMING_HEALTH_DSPARK_MAX_DEPTH,
                );
            let final_depth = raw_dspark_depth
                .min(max_cap)
                .max(STREAMING_HEALTH_DSPARK_MIN_DEPTH.min(max_cap));
            self.selected_depth = final_depth;
            return (final_depth, SpeculativeDrafterChoice::DSpark);
        }

        let mtp_depth = STREAMING_HEALTH_MTP_DEPTH.min(max_cap).max(1);
        self.selected_depth = mtp_depth;
        if has_mtp {
            (mtp_depth, SpeculativeDrafterChoice::Mtp)
        } else {
            (mtp_depth, SpeculativeDrafterChoice::PromptLookup)
        }
    }
}

/// Minimum `SlotPool` expert cache hit rate required before enabling speculative decoding (`0.65`).
pub const STREAMING_HEALTH_PARK_HIT_RATE: f64 = 0.65;

/// Minimum `SlotPool` expert cache hit rate required to unlock block-diffusion `DSpark` (`0.85`).
pub const STREAMING_HEALTH_DSPARK_HIT_RATE: f64 = 0.85;

/// Maximum `IoPool` in-flight NVMe queue depth before auto-parking speculative depth to `N = 0` (`8`).
pub const STREAMING_HEALTH_MAX_IO_QUEUE_DEPTH: usize = 8;

/// Target speculative draft depth when using checkpoint-native `MtpDrafter` (`2`).
pub const STREAMING_HEALTH_MTP_DEPTH: usize = 2;

/// Minimum speculative draft depth when `DSpark` block-diffusion drafting is active (`4`).
pub const STREAMING_HEALTH_DSPARK_MIN_DEPTH: usize = 4;

/// Maximum speculative draft depth when `DSpark` block-diffusion drafting is active (`8`).
pub const STREAMING_HEALTH_DSPARK_MAX_DEPTH: usize = 8;

/// Soft-miss rate threshold above which `DSpark` depth is conservatively stepped down by 1 (`0.35`).
pub const STREAMING_HEALTH_HIGH_SOFT_MISS_RATE: f64 = 0.35;

/// Live `Class S` SSD streaming telemetry snapshot coupling `SlotPool` residency and `IoPool` queue depth
/// into [`SpeculativeDepthController`] (`Track L120.D.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingHealthSnapshot {
    /// Recent `SlotPool` expert cache hit rate in `[0.0, 1.0]`.
    pub hit_rate: f64,
    /// Active in-flight `IoPool` NVMe read queue depth.
    pub io_queue_depth: usize,
    /// Recent `StreamMode::SoftMiss` shared-expert bypass rate in `[0.0, 1.0]`.
    pub soft_miss_rate: f64,
}

impl StreamingHealthSnapshot {
    /// Construct a new [`StreamingHealthSnapshot`].
    #[must_use]
    pub const fn new(hit_rate: f64, io_queue_depth: usize, soft_miss_rate: f64) -> Self {
        Self {
            hit_rate,
            io_queue_depth,
            soft_miss_rate,
        }
    }
}

/// Drafter tier selected by [`SpeculativeDepthController::recommend_depth_with_streaming_health`] (`Track L120.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpeculativeDrafterChoice {
    /// Speculative drafting disabled (`N = 0` plain single-token decode) due to cold cache or I/O saturation.
    Disabled,
    /// Zero-overhead draftless `PromptLookupDrafter` / `NgramSessionCache`.
    PromptLookup,
    /// Checkpoint-native 1-layer Multi-Token Prediction (`MtpDrafter`, depth `2`).
    Mtp,
    /// Block-diffusion `DSpark` / `DFlash` drafter (`depth in 4..=8`).
    DSpark,
}

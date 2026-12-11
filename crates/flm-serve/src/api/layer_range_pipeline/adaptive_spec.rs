//! Network-share-aware adaptive speculative draft depth controller for [`super::LayerRangePipelineBackend`].
//!
//! Adjusts speculative proposal depth `K` across [`CANDIDATE_DRAFT_DEPTHS`] (`[2, 3, 5, 7]`, or
//! `1` when acceptance falls below [`MIN_ALPHA_FOR_MULTI_DRAFT`]) using verified EMA acceptance
//! `alpha`, measured `(ring_lap_ms, worker_compute_ms)` network share, and one-shot throughput
//! probing (`emitted_tokens / step_ms`).

#![forbid(unsafe_code)]

/// Ordered speculative draft depth candidates probed and selected above low-acceptance fallback.
pub const CANDIDATE_DRAFT_DEPTHS: [usize; 4] = [2, 3, 5, 7];
/// Default upper bound on adaptive speculative draft depth `K`.
pub const DEFAULT_ADAPTIVE_MAX_CAP: usize = 7;
/// Acceptance EMA threshold below which drafting steps down to `K = 1`.
pub const MIN_ALPHA_FOR_MULTI_DRAFT: f32 = 0.30;
/// Network-share threshold below which `K` stays capped at [`FAST_LINK_MAX_DRAFT_DEPTH`] (`3`).
pub const FAST_LINK_NETWORK_SHARE_CAP: f32 = 0.30;
/// Maximum speculative draft depth used on fast LAN / low-hop pipelines (`network_share < 0.30`).
pub const FAST_LINK_MAX_DRAFT_DEPTH: usize = 3;
/// Minimum network share required to probe `K = 5`.
pub const PROBE_K5_MIN_NETWORK_SHARE: f32 = 0.30;
/// Minimum acceptance EMA required to probe `K = 5`.
pub const PROBE_K5_MIN_ALPHA: f32 = 0.60;
/// Minimum network share required to probe `K = 7`.
pub const PROBE_K7_MIN_NETWORK_SHARE: f32 = 0.50;
/// Minimum acceptance EMA required to probe `K = 7`.
pub const PROBE_K7_MIN_ALPHA: f32 = 0.72;
/// Minimum acceptance shift after locking onto a candidate depth that triggers a fresh probe cycle.
pub const ALPHA_REPROBE_DELTA: f32 = 0.20;
/// EMA smoothing weight for per-step acceptance rate and hop network share.
pub const ADAPTIVE_EMA_ALPHA: f32 = 0.30;
/// Number of initial verified decode rounds before promoting to `K = 5` or `K = 7` probes.
pub const ADAPTIVE_WARMUP_STEPS: usize = 2;

const MIN_STEP_WALL_MS: f32 = 0.001;
const FAST_LINK_K3_MIN_ALPHA: f32 = 0.55;
/// Depth ceiling compared against the regime ceiling while no draft depth is locked yet.
const UNLOCKED_DEPTH_CEILING: usize = 0;

/// Read-only diagnostic snapshot of [`AdaptiveDraftDepthController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveDraftDepthSnapshot {
    /// Draft depth `K` selected for the next verification step.
    pub current_depth: usize,
    /// Configured upper cap on `K`.
    pub max_cap: usize,
    /// Smoothed draft acceptance rate in `0.0..=1.0`.
    pub alpha: f32,
    /// Smoothed fraction of ring lap time spent outside worker compute in `0.0..=1.0`.
    pub network_share: f32,
    /// Number of verification steps observed in the current stream.
    pub steps_observed: usize,
    /// Largest candidate depth probed so far in the current regime.
    pub max_probed_depth: usize,
    /// Throughput-locked depth, if all eligible candidates have been evaluated.
    pub locked_depth: Option<usize>,
}

/// Pure state machine adapting speculative draft depth `K` to acceptance and network latency share.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftDepthController {
    max_cap: usize,
    initial_depth: usize,
    remote_stages: usize,
    alpha: f32,
    has_alpha_sample: bool,
    network_share: f32,
    has_timing_sample: bool,
    steps_observed: usize,
    measured_tps: [Option<f32>; CANDIDATE_DRAFT_DEPTHS.len()],
    max_probed_depth: usize,
    locked_depth: Option<usize>,
    locked_alpha: f32,
}

impl AdaptiveDraftDepthController {
    /// Creates a controller initialized for `initial_depth`, `max_cap`, and `remote_stages`.
    #[must_use]
    pub fn new(initial_depth: usize, max_cap: usize, remote_stages: usize) -> Self {
        let clamped_cap = max_cap.max(1);
        let start_k = initial_depth
            .clamp(1, FAST_LINK_MAX_DRAFT_DEPTH)
            .min(clamped_cap);
        Self {
            max_cap: clamped_cap,
            initial_depth: start_k,
            remote_stages,
            alpha: 0.5,
            has_alpha_sample: false,
            network_share: stage_count_network_share_heuristic(remote_stages),
            has_timing_sample: false,
            steps_observed: 0,
            measured_tps: [None; CANDIDATE_DRAFT_DEPTHS.len()],
            max_probed_depth: 0,
            locked_depth: None,
            locked_alpha: 0.5,
        }
    }

    /// Resets per-generation measurements while keeping `max_cap`, `initial_depth`, and `remote_stages`.
    pub const fn reset_for_stream(&mut self, remote_stages: usize) {
        self.remote_stages = remote_stages;
        self.alpha = 0.5;
        self.has_alpha_sample = false;
        self.network_share = stage_count_network_share_heuristic(remote_stages);
        self.has_timing_sample = false;
        self.steps_observed = 0;
        self.measured_tps = [None; CANDIDATE_DRAFT_DEPTHS.len()];
        self.max_probed_depth = 0;
        self.locked_depth = None;
        self.locked_alpha = 0.5;
    }

    /// Updates the maximum candidate cap (`>= 1`).
    pub fn set_max_cap(&mut self, max_cap: usize) {
        self.max_cap = max_cap.max(1);
        if let Some(locked) = self.locked_depth
            && locked > self.max_cap
        {
            self.locked_depth = None;
        }
    }

    /// Computes `((ring_lap_ms - worker_compute_ms).max(0.0) / ring_lap_ms)` in `0.0..=1.0`.
    #[must_use]
    pub fn compute_network_share(ring_lap_ms: f32, worker_compute_ms: f32) -> Option<f32> {
        if !ring_lap_ms.is_finite() || ring_lap_ms <= 0.0 || !worker_compute_ms.is_finite() {
            return None;
        }
        let net_ms = (ring_lap_ms - worker_compute_ms.max(0.0)).max(0.0);
        Some((net_ms / ring_lap_ms).clamp(0.0, 1.0))
    }

    /// Current EMA acceptance rate `alpha` (`0.0..=1.0`).
    #[must_use]
    pub const fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Current EMA or stage-heuristic `network_share` (`0.0..=1.0`).
    #[must_use]
    pub const fn network_share(&self) -> f32 {
        self.network_share
    }

    /// Returns a complete diagnostic snapshot of the controller state.
    #[must_use]
    pub fn snapshot(&self) -> AdaptiveDraftDepthSnapshot {
        AdaptiveDraftDepthSnapshot {
            current_depth: self.select_depth(),
            max_cap: self.max_cap,
            alpha: self.alpha,
            network_share: self.network_share,
            steps_observed: self.steps_observed,
            max_probed_depth: self.max_probed_depth,
            locked_depth: self.locked_depth,
        }
    }

    /// Selects the speculative draft depth `K` (`1..=self.max_cap`) for the next verification step.
    #[must_use]
    pub fn select_depth(&self) -> usize {
        if self.has_alpha_sample && self.alpha < MIN_ALPHA_FOR_MULTI_DRAFT {
            return 1;
        }
        let ceiling = self.regime_depth_ceiling();
        if ceiling <= 1 {
            return 1;
        }
        if self.steps_observed < ADAPTIVE_WARMUP_STEPS {
            return self.initial_depth.clamp(2, ceiling).min(self.max_cap);
        }
        if let Some(locked) = self.locked_depth
            && locked <= ceiling
        {
            return locked;
        }
        // Probe unmeasured eligible candidates in ascending order above the base depth.
        for (idx, &cand) in CANDIDATE_DRAFT_DEPTHS.iter().enumerate() {
            if cand > ceiling {
                break;
            }
            if cand == 3
                && self.network_share < FAST_LINK_NETWORK_SHARE_CAP
                && self.alpha < FAST_LINK_K3_MIN_ALPHA
            {
                continue;
            }
            if !matches!(self.measured_tps.get(idx), Some(Some(_))) {
                return cand;
            }
        }
        self.best_measured_depth(ceiling)
    }

    /// Records one completed verification step and updates `alpha`, `network_share`, and `K` lock.
    pub fn observe_step(
        &mut self,
        accepted_drafts: usize,
        proposed_drafts: usize,
        step_wall_ms: f32,
        hop_timing_ms: Option<(f32, f32)>,
    ) {
        self.steps_observed = self.steps_observed.saturating_add(1);
        if proposed_drafts > 0 {
            let clamped_acc = accepted_drafts.min(proposed_drafts);
            let acc_f = usize_to_f32_saturating(clamped_acc);
            let prop_f = usize_to_f32_saturating(proposed_drafts).max(1.0);
            let step_alpha = (acc_f / prop_f).clamp(0.0, 1.0);
            if self.has_alpha_sample {
                self.alpha += ADAPTIVE_EMA_ALPHA * (step_alpha - self.alpha);
            } else {
                self.alpha = step_alpha;
                self.has_alpha_sample = true;
            }
        }
        if let Some((lap_ms, compute_ms)) = hop_timing_ms
            && let Some(share) = Self::compute_network_share(lap_ms, compute_ms)
        {
            if self.has_timing_sample {
                self.network_share += ADAPTIVE_EMA_ALPHA * (share - self.network_share);
            } else {
                self.network_share = share;
                self.has_timing_sample = true;
            }
        }

        if let Some(_locked) = self.locked_depth
            && (self.alpha - self.locked_alpha).abs() > ALPHA_REPROBE_DELTA
        {
            self.measured_tps = [None; CANDIDATE_DRAFT_DEPTHS.len()];
            self.locked_depth = None;
        }

        if proposed_drafts > 0 {
            self.max_probed_depth = self.max_probed_depth.max(proposed_drafts);
            let emitted = usize_to_f32_saturating(accepted_drafts.saturating_add(1));
            let safe_ms = if step_wall_ms.is_finite() {
                step_wall_ms.max(MIN_STEP_WALL_MS)
            } else {
                MIN_STEP_WALL_MS
            };
            let tps = emitted / safe_ms;
            if let Some(idx) = CANDIDATE_DRAFT_DEPTHS
                .iter()
                .position(|&cand| cand == proposed_drafts)
                && let Some(slot) = self.measured_tps.get_mut(idx)
            {
                *slot = Some(match *slot {
                    Some(prev) => prev + ADAPTIVE_EMA_ALPHA * (tps - prev),
                    None => tps,
                });
            }
        }

        // Lock once every eligible candidate up to the active ceiling has at least one sample.
        // Anchor `locked_alpha` only when transitioning into or changing the locked depth so a
        // gradual multi-step EMA drift crosses `ALPHA_REPROBE_DELTA` and triggers a real re-probe.
        if self.steps_observed >= ADAPTIVE_WARMUP_STEPS && self.alpha >= MIN_ALPHA_FOR_MULTI_DRAFT {
            let prev_ceiling = self.locked_depth.unwrap_or(UNLOCKED_DEPTH_CEILING);
            let ceiling = self.regime_depth_ceiling();
            if prev_ceiling < ceiling && !self.all_eligible_probed(ceiling) {
                self.locked_depth = None;
            } else if self.all_eligible_probed(ceiling) {
                let best = self.best_measured_depth(ceiling);
                if self.locked_depth != Some(best) {
                    self.locked_depth = Some(best);
                    self.locked_alpha = self.alpha;
                }
            }
        }
    }

    fn regime_depth_ceiling(&self) -> usize {
        let raw = if self.network_share < FAST_LINK_NETWORK_SHARE_CAP {
            FAST_LINK_MAX_DRAFT_DEPTH
        } else if self.network_share >= PROBE_K7_MIN_NETWORK_SHARE
            && self.alpha >= PROBE_K7_MIN_ALPHA
        {
            7
        } else if self.network_share >= PROBE_K5_MIN_NETWORK_SHARE
            && self.alpha >= PROBE_K5_MIN_ALPHA
        {
            5
        } else {
            FAST_LINK_MAX_DRAFT_DEPTH
        };
        raw.min(self.max_cap)
    }

    fn all_eligible_probed(&self, ceiling: usize) -> bool {
        for (idx, &cand) in CANDIDATE_DRAFT_DEPTHS.iter().enumerate() {
            if cand > ceiling {
                break;
            }
            if cand == 3
                && self.network_share < FAST_LINK_NETWORK_SHARE_CAP
                && self.alpha < FAST_LINK_K3_MIN_ALPHA
            {
                continue;
            }
            if !matches!(self.measured_tps.get(idx), Some(Some(_))) {
                return false;
            }
        }
        true
    }

    fn best_measured_depth(&self, ceiling: usize) -> usize {
        let mut best_k = self.initial_depth.clamp(1, ceiling);
        let mut best_tps = -1.0_f32;
        for (idx, &cand) in CANDIDATE_DRAFT_DEPTHS.iter().enumerate() {
            if cand > ceiling {
                break;
            }
            if let Some(Some(tps)) = self.measured_tps.get(idx).copied()
                && tps > best_tps
            {
                best_tps = tps;
                best_k = cand;
            }
        }
        best_k
    }
}

#[must_use]
const fn stage_count_network_share_heuristic(remote_stages: usize) -> f32 {
    match remote_stages {
        0 => 0.0,
        1 => 0.12,
        2 => 0.22,
        3 => 0.28,
        4..=7 => 0.36,
        _ => 0.54,
    }
}

#[must_use]
fn usize_to_f32_saturating(value: usize) -> f32 {
    let clamped = value.min(usize::from(u16::MAX));
    match u16::try_from(clamped) {
        Ok(v) => f32::from(v),
        Err(_unreachable) => f32::from(u16::MAX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_acceptance_drops_to_one_and_fast_link_never_exceeds_three() {
        let mut ctrl = AdaptiveDraftDepthController::new(2, DEFAULT_ADAPTIVE_MAX_CAP, 2);
        ctrl.observe_step(0, 2, 4.0, Some((4.0, 3.5)));
        assert_eq!(ctrl.select_depth(), 1);

        let mut fast = AdaptiveDraftDepthController::new(2, DEFAULT_ADAPTIVE_MAX_CAP, 2);
        for _ in 0..12 {
            let k = fast.select_depth();
            assert!(k <= FAST_LINK_MAX_DRAFT_DEPTH, "fast link chose K={k} > 3");
            fast.observe_step(k, k, 2.0, Some((2.0, 1.8)));
        }
        assert!(fast.snapshot().max_probed_depth <= FAST_LINK_MAX_DRAFT_DEPTH);
    }

    #[test]
    fn high_network_share_probes_k5_and_k7_locks_best_tps_and_reprobes_on_alpha_shift() {
        // Network share = (10 - 6) / 10 = 0.40 -> probes up to K=5, not K=7.
        let mut med = AdaptiveDraftDepthController::new(2, DEFAULT_ADAPTIVE_MAX_CAP, 3);
        med.observe_step(2, 2, 10.0, Some((10.0, 6.0)));
        med.observe_step(2, 2, 10.0, Some((10.0, 6.0)));
        assert_eq!(med.select_depth(), 3);
        med.observe_step(3, 3, 10.5, Some((10.0, 6.0)));
        assert_eq!(med.select_depth(), 5);
        med.observe_step(5, 5, 11.0, Some((10.0, 6.0)));
        // K=5 yields 6 / 11.0 = 0.545 tok/ms > K=3 (4 / 10.5 = 0.381) > K=2 (3 / 10.0 = 0.300).
        assert_eq!(med.select_depth(), 5);
        assert_eq!(med.snapshot().locked_depth, Some(5));

        // Network share = (20 - 5) / 20 = 0.75 and alpha = 1.0 -> promotes to probe K=7.
        let mut high = AdaptiveDraftDepthController::new(2, DEFAULT_ADAPTIVE_MAX_CAP, 6);
        high.observe_step(2, 2, 20.0, Some((20.0, 5.0)));
        high.observe_step(2, 2, 20.0, Some((20.0, 5.0)));
        assert_eq!(high.select_depth(), 3);
        high.observe_step(3, 3, 21.0, Some((20.0, 5.0)));
        assert_eq!(high.select_depth(), 5);
        high.observe_step(5, 5, 22.0, Some((20.0, 5.0)));
        assert_eq!(high.select_depth(), 7);
        // Suppose K=7 is slower (8 / 45 = 0.177 tok/ms vs K=5 6 / 22 = 0.272 tok/ms) -> locks K=5!
        high.observe_step(7, 7, 45.0, Some((20.0, 5.0)));
        assert_eq!(high.select_depth(), 5);

        // Large acceptance drop (> 0.20) invalidates lock and adapts downward.
        high.observe_step(0, 5, 22.0, Some((20.0, 5.0)));
        assert!(high.snapshot().locked_depth.is_none());
    }

    #[test]
    fn gradual_multi_step_alpha_drift_triggers_reprobe_while_locked() {
        // Fast link keeps ceiling fixed at K=3 so the lock can only clear via drift > 0.20.
        let mut ctrl = AdaptiveDraftDepthController::new(2, DEFAULT_ADAPTIVE_MAX_CAP, 2);
        // Seed alpha near 0.65: K=2 accepts 1/2 (0.5), then 2/2 (0.65), K=3 accepts 2/3 (0.655).
        ctrl.observe_step(1, 2, 10.0, Some((10.0, 8.0)));
        ctrl.observe_step(2, 2, 10.0, Some((10.0, 8.0)));
        assert_eq!(ctrl.select_depth(), 3);
        ctrl.observe_step(2, 3, 5.0, Some((10.0, 8.0)));
        let locked_snap = ctrl.snapshot();
        assert_eq!(locked_snap.locked_depth, Some(3));
        assert!(
            (locked_snap.alpha - 0.655).abs() < 0.02,
            "expected seeded locked alpha near 0.65, got {}",
            locked_snap.alpha
        );

        // Apply small single-step EMA drops (`1/3 = 0.333`, each step < 0.10 < ALPHA_REPROBE_DELTA)
        // while keeping K=3 fastest so `best_measured_depth` stays 3 until cumulative drift > 0.20.
        let mut reprobed = false;
        let mut stayed_locked_initially = false;
        for step in 0..8 {
            ctrl.observe_step(1, 3, 5.0, Some((10.0, 8.0)));
            let snap = ctrl.snapshot();
            if step == 0 {
                assert_eq!(
                    snap.locked_depth,
                    Some(3),
                    "first tiny drift must remain locked (alpha={})",
                    snap.alpha
                );
                stayed_locked_initially = true;
            }
            if snap.locked_depth.is_none() {
                assert!(
                    (locked_snap.alpha - snap.alpha) > ALPHA_REPROBE_DELTA,
                    "re-probe fired before drift > 0.20: {} -> {}",
                    locked_snap.alpha,
                    snap.alpha
                );
                assert!(
                    snap.alpha >= MIN_ALPHA_FOR_MULTI_DRAFT && snap.alpha < 0.46,
                    "unexpected alpha at gradual re-probe: {}",
                    snap.alpha
                );
                // Re-probe resets measured_tps and starts probing unmeasured K=2 again.
                assert_eq!(ctrl.select_depth(), 2);
                reprobed = true;
                break;
            }
        }
        assert!(stayed_locked_initially);
        assert!(
            reprobed,
            "gradual drift from ~0.65 toward ~0.35 failed to trigger re-probe (alpha={})",
            ctrl.alpha()
        );
    }
}

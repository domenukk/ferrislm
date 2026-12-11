//! Zero-extra-matmul softmax confidence gating for mid-round [`super::StrataMtpHead`] drafting.
//!
//! Computes exact top-1 softmax probability `p_top1 = 1.0 / sum_i exp(logit_i - max_logit)` over
//! the already-projected `draft_vocab` logits and stops speculative drafting early once per-step
//! or cumulative confidence drops below thresholds calibrated to the multi-phone ring cost curve.

use flm_common::{Error, Result};
use flm_quant::{
    q8_act::BlockQ8_1,
    strata::{
        STRATA_TYPE_BF16, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, gemv_bf16_f32, gemv_q4_0_q8_1,
        gemv_q8_0_q8_1, strata_type_row_bytes,
    },
};

use super::super::{
    forward::StrataModel,
    num::{f64_to_f32, sub, sub_mut},
    storage::StreamStagingBuffers,
};

/// Minimum top-1 softmax probability required to emit draft token `0` (first speculative step).
pub const STRATA_MTP_MIN_FIRST_STEP_PROB: f32 = 0.25;
/// Minimum per-step top-1 softmax probability required to emit subsequent draft tokens (`step >= 1`).
pub const STRATA_MTP_MIN_STEP_PROB: f32 = 0.35;
/// Minimum cumulative top-1 softmax probability (`prod_{s<=step} p_s`) required for `step >= 1`.
pub const STRATA_MTP_MIN_CUM_PROB: f32 = 0.20;

/// Relative logit cutoff below `max_logit` where `exp(diff) < 4.3e-18` (strictly below `f32` ULP
/// relative to `sum_exp >= 1.0`) while avoiding subnormal `exp` pipeline stalls.
const SOFTMAX_EXP_NEG_CUTOFF: f64 = -40.0;

/// Softmax confidence thresholds governing mid-round MTP early stopping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpConfidenceConfig {
    /// Minimum top-1 softmax probability required to emit draft token `0`.
    pub min_first_step_prob: f32,
    /// Minimum per-step top-1 softmax probability required to emit draft tokens at `step >= 1`.
    pub min_step_prob: f32,
    /// Minimum cumulative top-1 softmax probability (`cum_prob = prod p_s`) required at `step >= 1`.
    pub min_cum_prob: f32,
}

impl MtpConfidenceConfig {
    /// Default thresholds calibrated to the 13-phone ring cost curve (`T_ring(B) ≈ 420 + 280 * B ms`).
    #[must_use]
    pub const fn ring_gated() -> Self {
        Self {
            min_first_step_prob: STRATA_MTP_MIN_FIRST_STEP_PROB,
            min_step_prob: STRATA_MTP_MIN_STEP_PROB,
            min_cum_prob: STRATA_MTP_MIN_CUM_PROB,
        }
    }

    /// Permissive configuration that disables confidence-gated early stopping.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            min_first_step_prob: 0.0,
            min_step_prob: 0.0,
            min_cum_prob: 0.0,
        }
    }

    /// Returns `true` when any confidence threshold is active (`> 0.0`).
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.min_first_step_prob > 0.0 || self.min_step_prob > 0.0 || self.min_cum_prob > 0.0
    }

    /// Returns `true` when any threshold is non-finite (`NaN` or `±inf`).
    #[must_use]
    pub const fn has_non_finite(self) -> bool {
        !self.min_first_step_prob.is_finite()
            || !self.min_step_prob.is_finite()
            || !self.min_cum_prob.is_finite()
    }
}

impl Default for MtpConfidenceConfig {
    fn default() -> Self {
        Self::ring_gated()
    }
}

/// Inputs for one speculative continuation draft round on [`super::StrataMtpHead`].
#[derive(Debug, Clone, Copy)]
pub struct MtpDraftRequest<'a> {
    /// Most recently verified token feeding MTP step `0`.
    pub last_token: u32,
    /// Trunk Hyper-Connection residual `[hc_count * n_embd]` from the step preceding `last_token`.
    pub prev_trunk_residual_hc: &'a [f32],
    /// Maximum speculative tokens to draft in this round (`0` disables drafting).
    pub max_draft_tokens: usize,
    /// Per-step and cumulative softmax confidence thresholds for early stopping.
    pub confidence: MtpConfidenceConfig,
}

/// Result of one confidence-aware MTP speculative draft round.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpDraftOutcome {
    /// Speculative continuation token IDs (`0..=max_draft_tokens`).
    pub tokens: Vec<u32>,
    /// Whether drafting terminated early because top-1 or cumulative softmax probability fell
    /// below [`MtpConfidenceConfig`] thresholds (or non-finite logits were encountered).
    pub early_stopped: bool,
    /// Cumulative top-1 softmax probability at termination (`1.0` if no steps ran).
    pub cumulative_prob: f32,
}

/// Argmax index and exact top-1 softmax probability computed over a logit slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Top1Softmax {
    /// Lowest index achieving the maximum finite logit (`0` when no finite logit exists).
    pub best_index: usize,
    /// Exact top-1 softmax probability in `[0.0, 1.0]`, guaranteed finite (`0.0` on corruption).
    pub top1_prob: f32,
    /// `true` when `logits` was empty, contained `NaN` or `+inf`, or had no finite entry.
    pub had_non_finite: bool,
}

/// Decision returned by [`MtpConfidenceGate::evaluate_step`] for a candidate draft token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpConfidenceDecision {
    /// Accept and emit the candidate draft token, continuing if draft budget remains.
    Accept,
    /// Reject the candidate draft token and stop drafting for the remainder of this round.
    EarlyStop,
}

/// Stateful per-round cumulative softmax confidence evaluator for [`super::StrataMtpHead`].
#[derive(Debug, Clone, Copy)]
pub struct MtpConfidenceGate {
    config: MtpConfidenceConfig,
    cum_prob: f32,
    early_stopped: bool,
}

impl MtpConfidenceGate {
    /// Starts a new draft round with `cum_prob = 1.0`.
    #[must_use]
    pub const fn new(config: MtpConfidenceConfig) -> Self {
        Self {
            config,
            cum_prob: 1.0,
            early_stopped: false,
        }
    }

    /// Evaluates draft `step` (`0`-indexed) given `top1` softmax statistics over `draft_vocab` logits.
    pub fn evaluate_step(&mut self, step: usize, top1: Top1Softmax) -> MtpConfidenceDecision {
        if self.config.has_non_finite() {
            tracing::warn!(
                config = ?self.config,
                step,
                "MTP confidence config contains non-finite threshold; early-stopping draft round"
            );
            self.cum_prob = 0.0;
            self.early_stopped = true;
            return MtpConfidenceDecision::EarlyStop;
        }
        if !self.config.is_enabled() {
            if !top1.had_non_finite && top1.top1_prob.is_finite() {
                self.cum_prob *= top1.top1_prob;
            }
            return MtpConfidenceDecision::Accept;
        }
        if top1.had_non_finite || !top1.top1_prob.is_finite() {
            self.cum_prob = 0.0;
            self.early_stopped = true;
            return MtpConfidenceDecision::EarlyStop;
        }
        let p_top1 = top1.top1_prob;
        let next_cum = self.cum_prob * p_top1;
        if !next_cum.is_finite() {
            self.cum_prob = 0.0;
            self.early_stopped = true;
            return MtpConfidenceDecision::EarlyStop;
        }
        self.cum_prob = next_cum;
        let below_threshold = if step == 0 {
            p_top1 < self.config.min_first_step_prob
        } else {
            p_top1 < self.config.min_step_prob || self.cum_prob < self.config.min_cum_prob
        };
        if below_threshold {
            self.early_stopped = true;
            MtpConfidenceDecision::EarlyStop
        } else {
            MtpConfidenceDecision::Accept
        }
    }

    /// Returns `true` if any step in this round triggered an early stop.
    #[must_use]
    pub const fn early_stopped(&self) -> bool {
        self.early_stopped
    }

    /// Latest cumulative top-1 softmax probability (`[0.0, 1.0]`).
    #[must_use]
    pub const fn cumulative_prob(&self) -> f32 {
        self.cum_prob
    }
}

/// Computes argmax (lowest-index tie break) and exact shift-invariant top-1 softmax probability
/// `p_top1 = 1.0 / sum_i exp(logit_i - max_logit)` over `logits` without NaN propagation.
///
/// Negative infinity (`-inf`) entries are treated as masked logits contributing `0.0` to the
/// partition sum; `NaN`, `+inf`, empty slices, or all-`-inf` slices log a warning and return
/// `top1_prob = 0.0` with `had_non_finite = true`.
#[must_use]
pub fn eval_top1_softmax(logits: &[f32]) -> Top1Softmax {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_index = 0usize;
    let mut has_finite = false;
    let mut non_finite_count = 0usize;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_finite() {
            has_finite = true;
            if val > best_val {
                best_val = val;
                best_index = idx;
            }
        } else if val.is_nan() || val.is_sign_positive() {
            non_finite_count = non_finite_count.saturating_add(1);
        }
    }
    if logits.is_empty() || !has_finite || non_finite_count > 0 {
        tracing::warn!(
            len = logits.len(),
            non_finite_count,
            has_finite,
            "MTP draft logits contained non-finite values; clamping top-1 confidence to 0.0"
        );
        return Top1Softmax {
            best_index,
            top1_prob: 0.0,
            had_non_finite: true,
        };
    }

    let max_f64 = f64::from(best_val);
    let mut sum_exp = 0.0_f64;
    for &val in logits {
        if val.is_finite() {
            let diff = f64::from(val) - max_f64;
            if diff >= SOFTMAX_EXP_NEG_CUTOFF {
                sum_exp += diff.exp();
            }
        }
    }
    if !sum_exp.is_finite() || sum_exp < 1.0 {
        tracing::warn!(
            sum_exp,
            best_val,
            "MTP softmax partition sum was invalid; clamping top-1 confidence to 0.0"
        );
        return Top1Softmax {
            best_index,
            top1_prob: 0.0,
            had_non_finite: true,
        };
    }
    let prob = f64_to_f32((1.0_f64 / sum_exp).clamp(0.0, 1.0));
    Top1Softmax {
        best_index,
        top1_prob: prob,
        had_non_finite: false,
    }
}

/// Projects the leading `logits_prefix.len()` rows of trunk `output.weight` into `logits_prefix`.
pub(super) fn project_trunk_lm_head_prefix(
    model: &StrataModel,
    x_f32: &[f32],
    x_q8_1: &[BlockQ8_1],
    staging: &mut StreamStagingBuffers,
    logits_prefix: &mut [f32],
) -> Result<()> {
    let out_sp = model.layout.output_weight;
    let rows = logits_prefix.len();
    if rows == 0 {
        return Ok(());
    }
    if rows == out_sp.ne1 {
        return model
            .backend
            .lm_head_cpu(&model.layout, x_f32, x_q8_1, staging, logits_prefix);
    }
    let h = out_sp.ne0;
    let row_bytes = strata_type_row_bytes(out_sp.ggml_type, h)?;
    if let Some(mapped) = model.backend.resident_lm_head_bytes(&model.layout)? {
        let w = sub(mapped, 0, rows * row_bytes);
        return eval_lm_rows(out_sp.ggml_type, w, h, rows, x_f32, x_q8_1, logits_prefix);
    }
    let chunk_rows = staging
        .lm_head_chunk
        .len()
        .div_euclid(row_bytes.max(1))
        .max(1)
        .min(rows);
    let mut cursor = 0usize;
    while cursor < rows {
        let take = (rows - cursor).min(chunk_rows);
        let need_b = take * row_bytes;
        if staging.lm_head_chunk.len() < need_b {
            staging.lm_head_chunk.resize(need_b, 0);
        }
        let off = out_sp.file_offset + (cursor as u64) * (row_bytes as u64);
        model
            .backend
            .read_skeleton_range(off, sub_mut(&mut staging.lm_head_chunk, 0, need_b))?;
        eval_lm_rows(
            out_sp.ggml_type,
            sub(&staging.lm_head_chunk, 0, need_b),
            h,
            take,
            x_f32,
            x_q8_1,
            sub_mut(logits_prefix, cursor, take),
        )?;
        cursor += take;
    }
    Ok(())
}

fn eval_lm_rows(
    ggml_type: u32,
    w: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_f32: &[f32],
    x_q8_1: &[BlockQ8_1],
    out: &mut [f32],
) -> Result<()> {
    match ggml_type {
        STRATA_TYPE_Q8_0 => gemv_q8_0_q8_1(w, in_cols, out_rows, x_q8_1, out),
        STRATA_TYPE_Q4_0 => gemv_q4_0_q8_1(w, in_cols, out_rows, x_q8_1, out),
        STRATA_TYPE_BF16 => gemv_bf16_f32(w, in_cols, out_rows, x_f32, out),
        other => {
            return Err(Error::InvalidDType(format!(
                "unsupported Strata output.weight ggml_type {other}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        MtpConfidenceConfig, MtpConfidenceDecision, MtpConfidenceGate, STRATA_MTP_MIN_CUM_PROB,
        STRATA_MTP_MIN_FIRST_STEP_PROB, STRATA_MTP_MIN_STEP_PROB, eval_top1_softmax,
    };

    fn simulate_round(step_logits: &[&[f32]], cfg: MtpConfidenceConfig) -> (Vec<usize>, bool, f32) {
        let mut gate = MtpConfidenceGate::new(cfg);
        let mut drafted = Vec::new();
        for (step, logits) in step_logits.iter().enumerate() {
            let top1 = eval_top1_softmax(logits);
            match gate.evaluate_step(step, top1) {
                MtpConfidenceDecision::Accept => drafted.push(top1.best_index),
                MtpConfidenceDecision::EarlyStop => break,
            }
        }
        (drafted, gate.early_stopped(), gate.cumulative_prob())
    }

    #[test]
    fn peaked_logits_draft_full_k3_without_early_stop() {
        let step0 = [0.0_f32, 8.0, 0.0, 0.0];
        let step1 = [0.0_f32, 0.0, 7.5, 0.0];
        let step2 = [0.0_f32, 0.0, 0.0, 6.5];
        let (drafted, stopped, cum) =
            simulate_round(&[&step0, &step1, &step2], MtpConfidenceConfig::ring_gated());
        assert_eq!(drafted, vec![1, 2, 3]);
        assert!(!stopped);
        assert!(cum > 0.95, "expected peaked cum_prob > 0.95, got {cum}");
    }

    #[test]
    fn uncertain_step2_stops_at_k2() {
        // Step 0 & Step 1 are peaked (~0.999 each, cum ~0.998); Step 2 is flat across 4 tokens
        // (p_top1 = 0.25 < STRATA_MTP_MIN_STEP_PROB = 0.35, while cum ~0.249 >= 0.20).
        let step0 = [8.0_f32, 0.0, 0.0, 0.0];
        let step1 = [0.0_f32, 8.0, 0.0, 0.0];
        let step2 = [1.0_f32, 1.0, 1.0, 1.0];
        let (drafted, stopped, cum) =
            simulate_round(&[&step0, &step1, &step2], MtpConfidenceConfig::ring_gated());
        assert_eq!(drafted, vec![0, 1]);
        assert!(stopped);
        assert!(
            (STRATA_MTP_MIN_CUM_PROB..STRATA_MTP_MIN_STEP_PROB).contains(&cum),
            "expected per-step gate to trigger while cum_prob ({cum}) >= {STRATA_MTP_MIN_CUM_PROB}"
        );
    }

    #[test]
    fn cumulative_prob_gate_stops_step1_when_joint_confidence_low() {
        // Each step individually has p_top1 = 0.40 (>= 0.25 and >= 0.35), but cum_prob = 0.16 < 0.20!
        // With 4 tokens: exp(a) / (exp(a) + 3) = 0.40 => exp(a) = 2.0 => a = ln(2).
        let a = 2.0_f32.ln();
        let logits = [a, 0.0, 0.0, 0.0];
        let top1 = eval_top1_softmax(&logits);
        assert!((top1.top1_prob - 0.40).abs() < 1e-5);
        assert!(top1.top1_prob >= STRATA_MTP_MIN_FIRST_STEP_PROB);
        assert!(top1.top1_prob >= STRATA_MTP_MIN_STEP_PROB);

        let (drafted, stopped, cum) = simulate_round(
            &[&logits, &logits, &logits],
            MtpConfidenceConfig::ring_gated(),
        );
        assert_eq!(drafted, vec![0]);
        assert!(stopped);
        assert!((cum - 0.16).abs() < 1e-4, "expected cum ~0.16, got {cum}");
    }

    #[test]
    fn step0_coin_flip_stops_at_zero_drafts() {
        // Uniform across 8 tokens => p_top1 = 0.125 < STRATA_MTP_MIN_FIRST_STEP_PROB (0.25).
        let flat = [2.0_f32; 8];
        let (drafted, stopped, cum) =
            simulate_round(&[&flat, &flat, &flat], MtpConfidenceConfig::ring_gated());
        assert_eq!(drafted.len(), 0);
        assert!(stopped);
        assert!((cum - 0.125).abs() < 1e-6);
    }

    #[test]
    fn disabled_config_never_early_stops_on_flat_logits() {
        let flat = [0.0_f32; 16];
        let (drafted, stopped, _cum) =
            simulate_round(&[&flat, &flat, &flat], MtpConfidenceConfig::disabled());
        assert_eq!(drafted, vec![0, 0, 0]);
        assert!(!stopped);
    }

    #[test]
    fn nan_and_non_finite_logits_handled_safely_without_nan_propagation() {
        let cases: &[&[f32]] = &[
            &[1.0, f32::NAN, 3.0],
            &[1.0, f32::INFINITY, 2.0],
            &[f32::NEG_INFINITY, f32::NEG_INFINITY],
            &[],
        ];
        for &logits in cases {
            let top1 = eval_top1_softmax(logits);
            assert!(top1.had_non_finite);
            assert!(top1.top1_prob.is_finite());
            assert!(top1.top1_prob <= 0.0);

            let (drafted, stopped, cum) =
                simulate_round(&[logits], MtpConfidenceConfig::ring_gated());
            assert_eq!(drafted.len(), 0);
            assert!(stopped);
            assert!(cum.is_finite());
            assert!(cum <= 0.0);
        }

        // Valid masked `-inf` alongside finite logits is NOT corruption.
        let masked = [f32::NEG_INFINITY, 4.0, f32::NEG_INFINITY, 4.0];
        let top1 = eval_top1_softmax(&masked);
        assert!(!top1.had_non_finite);
        assert_eq!(top1.best_index, 1);
        assert!((top1.top1_prob - 0.5).abs() < 1e-6);
    }

    #[test]
    fn softmax_is_invariant_under_constant_logit_shift() {
        let base = [-3.25_f32, 0.5, 2.75, 1.1, -12.0, 2.25];
        let base_top1 = eval_top1_softmax(&base);
        for shift in [-1_000.0_f32, -50.0, 42.5, 5_000.0] {
            let shifted: Vec<f32> = base.iter().map(|&v| v + shift).collect();
            let shifted_top1 = eval_top1_softmax(&shifted);
            assert_eq!(shifted_top1.best_index, base_top1.best_index);
            assert!(!shifted_top1.had_non_finite);
            assert!(
                (shifted_top1.top1_prob - base_top1.top1_prob).abs() < 1e-5,
                "shift={shift}: got {} vs base {}",
                shifted_top1.top1_prob,
                base_top1.top1_prob
            );
        }
    }
}

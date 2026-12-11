//! Generic multi-pass looped transformer scheduler and executor (`Track L207.C`).
//!
//! Unifies three looped model families behind one strongly-typed, zero-stub schedule and isolated
//! per-logical-layer state bank:
//! 1. **Fixed multi-pass (`SenseNova-Loop-9B`)**: consumes [`SenseNovaLoopConfig`] + [`MhcConfig`]
//!    (`prelude 0..4 -> core 4..28 x 2 -> coda 28..32 = 56` logical layers) with `Sinkhorn-Knopp`
//!    manifold hyper-connection stream mixing via `flm_ops::kernels::norm_lowrank_gated`.
//! 2. **Variable-depth early exit (`varloop` / `Ouro` / `Huginn`)**: learned exit-gate projection
//!    `sigmoid(w_exit · rms_norm(h) + b)` accumulated against halt threshold `1 - eps` within a
//!    configurable `min_passes..=max_passes` budget.
//! 3. **Arbitrary asymmetric / nested multi-segment schedules**: `Vec<LoopSegment>` with nested
//!    sub-loops and strictly isolated [`LogicalLayerSlot`] caches + atomic rollback.

pub mod model_runtime;
pub mod state;
#[cfg(test)]
mod tests;

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_ops::kernels::norm_lowrank_gated::{
    mhc_pre_read_cpu, mhc_res_post_write_cpu, mhc_sinkhorn_project_cpu,
};
pub use model_runtime::ModelLoopedRuntime;
use serde::{Deserialize, Serialize};
pub use state::{
    GenericLoopState, GenericLoopStateSnapshot, LogicalLayerSlot, LogicalLayerSlotSnapshot,
};

use super::gate_recurrence::{InterPassGateBank, stable_sigmoid};
use crate::arch::inkling::{MhcConfig, SenseNovaLoopConfig};

/// Maximum nesting depth permitted in [`LoopSegment::nested`] (`4`).
pub const MAX_LOOP_NESTING_DEPTH: usize = 4;
/// Maximum passes permitted in any single [`LoopSegment`] (`64`).
pub const MAX_SEGMENT_PASSES: usize = 64;
/// Default variable-depth early-exit halt epsilon (`1e-2`, threshold `1 - eps = 0.99`).
pub const DEFAULT_VARLOOP_HALT_EPSILON: f32 = 0.01;
/// Default `RMSNorm` epsilon for learned exit-gate normalization (`1e-6`).
pub const DEFAULT_VARLOOP_RMS_EPS: f64 = 1.0e-6;

const ZERO_USIZE: usize = 0;
const ONE_USIZE: usize = 1;
const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;

/// Configuration for `Ouro` / `Huginn` / `varloop` learned early-exit looping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarloopExitConfig {
    /// Minimum passes executed before early exit is allowed (`1..=max_passes`).
    pub min_passes: usize,
    /// Hard maximum passes budgeted (`min_passes..=MAX_SEGMENT_PASSES`).
    pub max_passes: usize,
    /// Cumulative halt threshold margin (`halt when cum_halt >= 1.0 - halt_epsilon`).
    pub halt_epsilon: f32,
    /// `RMSNorm` epsilon applied before `w_exit · rms_norm(h)`.
    pub rms_norm_eps: f64,
    /// When `true`, outputs halt-probability-weighted mixture of pass exit hidden states
    /// (`ACT` / `Ouro` expected state); when `false`, preserves the final halting pass hidden state.
    pub accumulate_weighted_hidden: bool,
}

impl VarloopExitConfig {
    /// Validates `min_passes`, `max_passes`, `halt_epsilon`, and `rms_norm_eps`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if any parameter is out of range or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.min_passes == ZERO_USIZE || self.max_passes == ZERO_USIZE {
            return Err(Error::InvalidArgument(format!(
                "VarloopExitConfig requires min_passes ({}) >= 1 and max_passes ({}) >= 1",
                self.min_passes, self.max_passes
            )));
        }
        if self.min_passes > self.max_passes || self.max_passes > MAX_SEGMENT_PASSES {
            return Err(Error::InvalidArgument(format!(
                "VarloopExitConfig invalid pass budget {}..={} (cap {MAX_SEGMENT_PASSES})",
                self.min_passes, self.max_passes
            )));
        }
        if !self.halt_epsilon.is_finite()
            || self.halt_epsilon < ZERO_F32
            || self.halt_epsilon >= ONE_F32
        {
            return Err(Error::InvalidArgument(format!(
                "VarloopExitConfig halt_epsilon ({}) must be finite in [0.0, 1.0)",
                self.halt_epsilon
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0_f64 {
            return Err(Error::InvalidArgument(format!(
                "VarloopExitConfig rms_norm_eps ({}) must be positive and finite",
                self.rms_norm_eps
            )));
        }
        Ok(())
    }

    /// Cumulative halt threshold `1.0 - halt_epsilon`.
    #[must_use]
    pub fn halt_threshold(&self) -> f32 {
        ONE_F32 - self.halt_epsilon
    }
}

/// Inter-pass gating / mixing mechanism attached to a [`LoopSegment`].
#[derive(Debug, Clone, PartialEq)]
pub enum LoopGateKind {
    /// Direct residual pass-through without inter-pass gating.
    None,
    /// Low-rank gated inter-pass recurrence (`Inkling`-style `InterPassGateBank`).
    InterPassLowRank {
        /// Low-rank bottleneck dimension.
        gate_rank: usize,
    },
    /// Per-pass scalar logit gate (`SenseNova-Loop-9B` `model.language_model.loop_gate.logits`).
    ScalarLogitGate,
    /// Manifold hyper-connection (`mHC`) `Sinkhorn-Knopp` stream mixing (`SenseNova-Loop-9B`).
    MhcSinkhorn {
        /// Validated `SenseNova-Loop-9B` [`MhcConfig`].
        config: MhcConfig,
    },
    /// Variable-depth early-exit gate (`is_varloop: true`, `Ouro` / `Huginn`).
    VarloopExit(VarloopExitConfig),
}

/// One physical layer range `[start, end)` repeated `passes` times with an optional nested loop
/// hierarchy and typed [`LoopGateKind`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoopSegment {
    /// Inclusive starting physical layer index.
    pub start: usize,
    /// Exclusive ending physical layer index.
    pub end: usize,
    /// Maximum (or fixed) execution pass count (`1..=MAX_SEGMENT_PASSES`).
    pub passes: usize,
    /// Inter-pass gating or early-exit strategy for this segment.
    pub gate_kind: LoopGateKind,
    /// Optional non-overlapping nested child loop segments strictly contained inside `start..end`.
    pub nested: Vec<Self>,
}

impl LoopSegment {
    /// Creates a flat (non-nested) [`LoopSegment`].
    #[must_use]
    pub const fn flat(start: usize, end: usize, passes: usize, gate_kind: LoopGateKind) -> Self {
        Self {
            start,
            end,
            passes,
            gate_kind,
            nested: Vec::new(),
        }
    }

    /// Creates a [`LoopSegment`] containing nested child segments.
    #[must_use]
    pub const fn with_nested(
        start: usize,
        end: usize,
        passes: usize,
        gate_kind: LoopGateKind,
        nested: Vec<Self>,
    ) -> Self {
        Self {
            start,
            end,
            passes,
            gate_kind,
            nested,
        }
    }

    fn validate_bounds(&self, parent_start: usize, parent_end: usize, depth: usize) -> Result<()> {
        if depth > MAX_LOOP_NESTING_DEPTH {
            return Err(Error::InvalidArgument(format!(
                "LoopSegment nesting depth exceeds maximum {MAX_LOOP_NESTING_DEPTH}"
            )));
        }
        if self.start >= self.end || self.start < parent_start || self.end > parent_end {
            return Err(Error::InvalidShape(format!(
                "LoopSegment range {}..{} out of parent bounds {parent_start}..{parent_end}",
                self.start, self.end
            )));
        }
        if self.passes == ZERO_USIZE || self.passes > MAX_SEGMENT_PASSES {
            return Err(Error::InvalidArgument(format!(
                "LoopSegment passes ({}) must be in 1..={MAX_SEGMENT_PASSES}",
                self.passes
            )));
        }
        match &self.gate_kind {
            LoopGateKind::None | LoopGateKind::ScalarLogitGate => {}
            LoopGateKind::InterPassLowRank { gate_rank } => {
                if *gate_rank == ZERO_USIZE {
                    return Err(Error::InvalidArgument(
                        "InterPassLowRank requires gate_rank >= 1".to_owned(),
                    ));
                }
            }
            LoopGateKind::MhcSinkhorn { config } => {
                if config.streams == ZERO_USIZE || config.iterations == ZERO_USIZE {
                    return Err(Error::InvalidArgument(format!(
                        "MhcSinkhorn requires positive streams ({}) and iterations ({})",
                        config.streams, config.iterations
                    )));
                }
            }
            LoopGateKind::VarloopExit(cfg) => {
                cfg.validate()?;
                if cfg.max_passes != self.passes {
                    return Err(Error::InvalidArgument(format!(
                        "LoopSegment passes ({}) must equal VarloopExitConfig::max_passes ({})",
                        self.passes, cfg.max_passes
                    )));
                }
            }
        }
        let mut prev_end = self.start;
        for child in &self.nested {
            if child.start < prev_end {
                return Err(Error::InvalidShape(format!(
                    "overlapping or unsorted nested LoopSegment {}..{} after {prev_end}",
                    child.start, child.end
                )));
            }
            child.validate_bounds(self.start, self.end, depth + ONE_USIZE)?;
            prev_end = child.end;
        }
        Ok(())
    }
}

/// One unrolled logical step inside a [`GenericLoopedSchedule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenericLogicalStep {
    /// Zero-based isolated slot index (`0..max_logical_layer_count`).
    pub logical_slot: usize,
    /// Physical weight layer index (`0..num_physical_layers`).
    pub physical_layer: usize,
    /// Path of segment indices from outermost to innermost owning this step.
    pub segment_path: Vec<usize>,
    /// Path of zero-based loop pass indices from outermost to innermost.
    pub pass_path: Vec<usize>,
}

/// Validated generic multi-pass, variable-depth, and nested loop schedule.
#[derive(Debug, Clone, PartialEq)]
pub struct GenericLoopedSchedule {
    num_physical_layers: usize,
    segments: Vec<LoopSegment>,
    unrolled: Vec<GenericLogicalStep>,
    mhc_config: Option<MhcConfig>,
}

impl GenericLoopedSchedule {
    /// Constructs a validated [`GenericLoopedSchedule`] for `SenseNova-Loop-9B` directly from
    /// [`SenseNovaLoopConfig`] (`prelude 0..4 -> core 4..28 x 2 -> coda 28..32 = 56` logical layers),
    /// preserving its [`MhcConfig`] Sinkhorn parameters.
    ///
    /// # Errors
    /// Returns [`Error`] if layer bounds or pass counts are invalid.
    pub fn from_sensenova_config(cfg: &SenseNovaLoopConfig) -> Result<Self> {
        let sched = cfg.schedule;
        let core_gate = match cfg.mhc {
            Some(mhc) => LoopGateKind::MhcSinkhorn { config: mhc },
            None => LoopGateKind::ScalarLogitGate,
        };
        let core = LoopSegment::flat(
            sched.core_start,
            sched.core_end,
            sched.num_passes,
            core_gate,
        );
        let mut built = Self::from_asymmetric_segments(sched.num_physical_layers, vec![core])?;
        built.mhc_config = cfg.mhc;
        Ok(built)
    }

    /// Constructs a variable-depth early-exit (`varloop` / `Ouro` / `Huginn`) schedule over
    /// `prelude (0..core_start) -> core (core_start..core_end, min..=max passes) -> coda (core_end..num_physical_layers)`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid layer bounds or [`VarloopExitConfig`].
    pub fn from_varloop(
        num_physical_layers: usize,
        core_start: usize,
        core_end: usize,
        exit_cfg: VarloopExitConfig,
    ) -> Result<Self> {
        exit_cfg.validate()?;
        let core = LoopSegment::flat(
            core_start,
            core_end,
            exit_cfg.max_passes,
            LoopGateKind::VarloopExit(exit_cfg),
        );
        Self::from_asymmetric_segments(num_physical_layers, vec![core])
    }

    /// Constructs an arbitrary asymmetric / nested multi-segment loop schedule over
    /// `0..num_physical_layers`.
    ///
    /// Any physical layer gaps before, between, or after `segments` are automatically filled with
    /// single-pass (`passes = 1`, [`LoopGateKind::None`]) segments so every physical layer
    /// `0..num_physical_layers` is covered cleanly in ascending order.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] if `num_physical_layers == 0`,
    /// any segment overlaps or exceeds bounds, or nesting exceeds [`MAX_LOOP_NESTING_DEPTH`].
    pub fn from_asymmetric_segments(
        num_physical_layers: usize,
        segments: Vec<LoopSegment>,
    ) -> Result<Self> {
        if num_physical_layers == ZERO_USIZE {
            return Err(Error::InvalidShape(
                "GenericLoopedSchedule requires num_physical_layers >= 1".to_owned(),
            ));
        }
        let mut prev_end = ZERO_USIZE;
        for seg in &segments {
            if seg.start < prev_end {
                return Err(Error::InvalidShape(format!(
                    "LoopSegment {}..{} overlaps or precedes prior end {prev_end}",
                    seg.start, seg.end
                )));
            }
            seg.validate_bounds(ZERO_USIZE, num_physical_layers, ONE_USIZE)?;
            prev_end = seg.end;
        }

        // Normalize into a contiguous partition of 0..num_physical_layers.
        let mut normalized = Vec::with_capacity(segments.len() * 2 + 1);
        let mut cursor = ZERO_USIZE;
        for seg in segments {
            if seg.start > cursor {
                normalized.push(LoopSegment::flat(
                    cursor,
                    seg.start,
                    ONE_USIZE,
                    LoopGateKind::None,
                ));
            }
            cursor = seg.end;
            normalized.push(seg);
        }
        if cursor < num_physical_layers {
            normalized.push(LoopSegment::flat(
                cursor,
                num_physical_layers,
                ONE_USIZE,
                LoopGateKind::None,
            ));
        }

        let mut unrolled = Vec::new();
        let mut seg_path = Vec::new();
        let mut pass_path = Vec::new();
        for (seg_idx, seg) in normalized.iter().enumerate() {
            seg_path.push(seg_idx);
            unroll_segment(seg, &mut seg_path, &mut pass_path, &mut unrolled)?;
            seg_path.pop();
        }

        Ok(Self {
            num_physical_layers,
            segments: normalized,
            unrolled,
            mhc_config: None,
        })
    }

    /// Number of physical transformer layers in the underlying checkpoint.
    #[must_use]
    pub const fn num_physical_layers(&self) -> usize {
        self.num_physical_layers
    }

    /// Normalized top-level contiguous segments covering `0..num_physical_layers`.
    #[must_use]
    pub fn segments(&self) -> &[LoopSegment] {
        &self.segments
    }

    /// Optional [`MhcConfig`] attached from [`SenseNovaLoopConfig`].
    #[must_use]
    pub const fn mhc_config(&self) -> Option<MhcConfig> {
        self.mhc_config
    }

    /// Maximum unrolled logical layer count (exact [`LogicalLayerSlot`] allocation size).
    #[must_use]
    pub const fn max_logical_layer_count(&self) -> usize {
        self.unrolled.len()
    }

    /// All unrolled [`GenericLogicalStep`]s in deterministic execution order.
    #[must_use]
    pub fn unrolled_steps(&self) -> &[GenericLogicalStep] {
        &self.unrolled
    }

    /// Allocates a matching per-logical-layer isolated [`GenericLoopState`].
    #[must_use]
    pub fn new_state(
        &self,
        kv_dim: usize,
        recurrent_dim: usize,
        conv_dim: usize,
    ) -> GenericLoopState {
        GenericLoopState::allocate(self, kv_dim, recurrent_dim, conv_dim)
    }

    /// Executes a full single-token pass across all segments (including fixed loops, variable-depth
    /// early-exit `varloop` segments, and nested loops), routing every physical layer execution to
    /// its own isolated [`LogicalLayerSlot`].
    ///
    /// # Errors
    /// Returns [`Error`] on state slot mismatch, missing required exit/inter-pass weights, or
    /// any callback error.
    pub fn execute_token<F>(
        &self,
        hidden: &mut [f32],
        state: &mut GenericLoopState,
        gates: &GenericLoopRuntimeGates<'_>,
        mut run_layer: F,
    ) -> Result<GenericLoopExecutionReport>
    where
        F: FnMut(&GenericLogicalStep, &mut [f32], &mut LogicalLayerSlot) -> Result<()>,
    {
        if state.slot_count() != self.unrolled.len() {
            return Err(Error::InvalidShape(format!(
                "GenericLoopState slot count {} != schedule logical count {}",
                state.slot_count(),
                self.unrolled.len()
            )));
        }
        if hidden.is_empty() {
            return Err(Error::InvalidShape(
                "GenericLoopedSchedule::execute_token requires non-empty hidden vector".to_owned(),
            ));
        }

        let mut report = GenericLoopExecutionReport {
            executed_logical_slots: Vec::new(),
            varloop_traces: Vec::new(),
        };
        let mut ctx = SegmentExecCtx {
            unrolled: &self.unrolled,
            cursor: ZERO_USIZE,
            state,
            gates,
            run_layer: &mut run_layer,
            report: &mut report,
        };
        for (seg_idx, seg) in self.segments.iter().enumerate() {
            execute_segment(seg, seg_idx, hidden, &mut ctx)?;
        }
        ctx.state.advance_position(ONE_USIZE);
        Ok(report)
    }
}

fn segment_logical_span(seg: &LoopSegment) -> Result<usize> {
    let mut single_pass_slots = ZERO_USIZE;
    let mut phys = seg.start;
    for child in &seg.nested {
        single_pass_slots = single_pass_slots
            .checked_add(child.start - phys)
            .ok_or_else(|| Error::InvalidShape("logical slot count overflow".to_owned()))?;
        let child_slots = segment_logical_span(child)?;
        single_pass_slots = single_pass_slots
            .checked_add(child_slots)
            .ok_or_else(|| Error::InvalidShape("logical slot count overflow".to_owned()))?;
        phys = child.end;
    }
    single_pass_slots = single_pass_slots
        .checked_add(seg.end - phys)
        .ok_or_else(|| Error::InvalidShape("logical slot count overflow".to_owned()))?;
    single_pass_slots
        .checked_mul(seg.passes)
        .ok_or_else(|| Error::InvalidShape("logical slot count overflow".to_owned()))
}

fn unroll_segment(
    seg: &LoopSegment,
    seg_path: &mut Vec<usize>,
    pass_path: &mut Vec<usize>,
    out: &mut Vec<GenericLogicalStep>,
) -> Result<()> {
    for pass in ZERO_USIZE..seg.passes {
        pass_path.push(pass);
        let mut phys = seg.start;
        for (child_idx, child) in seg.nested.iter().enumerate() {
            while phys < child.start {
                out.push(GenericLogicalStep {
                    logical_slot: out.len(),
                    physical_layer: phys,
                    segment_path: seg_path.clone(),
                    pass_path: pass_path.clone(),
                });
                phys += ONE_USIZE;
            }
            seg_path.push(child_idx);
            unroll_segment(child, seg_path, pass_path, out)?;
            seg_path.pop();
            phys = child.end;
        }
        while phys < seg.end {
            out.push(GenericLogicalStep {
                logical_slot: out.len(),
                physical_layer: phys,
                segment_path: seg_path.clone(),
                pass_path: pass_path.clone(),
            });
            phys += ONE_USIZE;
        }
        pass_path.pop();
    }
    Ok(())
}

/// Learned variable-depth early-exit gate projection (`Ouro` / `Huginn` / `is_varloop: true`).
///
/// Computes `p_exit = sigmoid(w_exit · rms_norm(h, rms_weight, eps) + bias)`.
#[derive(Debug, Clone, PartialEq)]
pub struct VarloopExitGateWeights {
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Projection vector `w_exit` (`len == hidden_size`).
    pub w_exit: Vec<f32>,
    /// Optional scalar exit bias (`0.0` when omitted).
    pub bias: f32,
    /// Optional `RMSNorm` gamma weights (`len == hidden_size`; unit `1.0` when `None`).
    pub rms_weight: Option<Vec<f32>>,
}

impl VarloopExitGateWeights {
    /// Constructs and validates [`VarloopExitGateWeights`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] on shape mismatch or non-finite values.
    pub fn new(w_exit: Vec<f32>, bias: f32, rms_weight: Option<Vec<f32>>) -> Result<Self> {
        let hidden_size = w_exit.len();
        if hidden_size == ZERO_USIZE {
            return Err(Error::InvalidShape(
                "VarloopExitGateWeights requires non-empty w_exit".to_owned(),
            ));
        }
        if !bias.is_finite() || w_exit.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument(
                "VarloopExitGateWeights must be finite".to_owned(),
            ));
        }
        if let Some(ref rw) = rms_weight {
            if rw.len() != hidden_size {
                return Err(Error::InvalidShape(format!(
                    "VarloopExitGateWeights rms_weight len {} != hidden_size {hidden_size}",
                    rw.len()
                )));
            }
            if rw.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidArgument(
                    "VarloopExitGateWeights rms_weight must be finite".to_owned(),
                ));
            }
        }
        Ok(Self {
            hidden_size,
            w_exit,
            bias,
            rms_weight,
        })
    }

    /// Evaluates `sigmoid(w_exit · rms_norm(hidden, rms_weight, eps) + bias)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `hidden.len() != hidden_size`.
    pub fn exit_probability(&self, hidden: &[f32], rms_norm_eps: f64) -> Result<f32> {
        if hidden.len() != self.hidden_size {
            return Err(Error::InvalidShape(format!(
                "VarloopExitGateWeights hidden len {} != expected {}",
                hidden.len(),
                self.hidden_size
            )));
        }
        let mut sum_sq = 0.0_f64;
        for &v in hidden {
            let fv = f64::from(v);
            sum_sq += fv * fv;
        }
        let n_u32 = u32::try_from(self.hidden_size)
            .map_err(|e| Error::InvalidShape(format!("hidden_size overflow: {e}")))?;
        let inv_rms = 1.0_f64 / (sum_sq / f64::from(n_u32) + rms_norm_eps).sqrt();
        let mut dot = f64::from(self.bias);
        match &self.rms_weight {
            Some(rw) => {
                for ((&h, &w), &g) in hidden.iter().zip(self.w_exit.iter()).zip(rw.iter()) {
                    dot += f64::from(w) * (f64::from(h) * inv_rms * f64::from(g));
                }
            }
            None => {
                for (&h, &w) in hidden.iter().zip(self.w_exit.iter()) {
                    dot += f64::from(w) * (f64::from(h) * inv_rms);
                }
            }
        }
        Ok(stable_sigmoid(f64_to_f32_lossy(dot, ZERO_F32)))
    }
}

/// Decision emitted after evaluating one pass of a [`LoopGateKind::VarloopExit`] segment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarloopStepDecision {
    /// Zero-based pass index just executed.
    pub pass_index: usize,
    /// Instantaneous exit probability `sigmoid(w_exit · rms_norm(h) + bias)`.
    pub step_exit_prob: f32,
    /// Cumulative halt probability after this pass (clamped to `[0.0, 1.0]`).
    pub cumulative_halt: f32,
    /// Probability weight assigned to this pass's hidden state (sums to `1.0` upon halt).
    pub step_weight: f32,
    /// Whether execution halted after this pass.
    pub halted: bool,
}

/// Complete trace of a variable-depth early-exit segment execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VarloopSegmentTrace {
    /// Top-level segment index.
    pub segment_index: usize,
    /// Total passes actually executed (`min_passes..=max_passes`).
    pub executed_passes: usize,
    /// Whether execution halted strictly before `max_passes`.
    pub exited_early: bool,
    /// Per-pass decisions.
    pub decisions: Vec<VarloopStepDecision>,
}

/// Cumulative halt tracker for `ACT` / `Ouro` / `Huginn` variable-depth early exit.
#[derive(Debug, Clone)]
pub struct VarloopHaltTracker {
    cfg: VarloopExitConfig,
    cumulative_halt: f32,
    passes_run: usize,
    halted: bool,
}

impl VarloopHaltTracker {
    /// Initializes a tracker for `cfg`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `cfg` is invalid.
    pub fn new(cfg: VarloopExitConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            cumulative_halt: ZERO_F32,
            passes_run: ZERO_USIZE,
            halted: false,
        })
    }

    /// Observes one completed pass's `step_exit_prob` and returns the [`VarloopStepDecision`].
    #[must_use]
    pub fn observe_pass(&mut self, step_exit_prob: f32) -> VarloopStepDecision {
        let pass_index = self.passes_run;
        self.passes_run += ONE_USIZE;
        let prob = step_exit_prob.clamp(ZERO_F32, ONE_F32);
        let remainder = (ONE_F32 - self.cumulative_halt).max(ZERO_F32);
        let next_cum = (self.cumulative_halt + prob).min(ONE_F32);
        let should_halt = self.passes_run >= self.cfg.min_passes
            && (next_cum >= self.cfg.halt_threshold() || self.passes_run >= self.cfg.max_passes);
        let step_weight = if should_halt {
            remainder
        } else {
            prob.min(remainder)
        };
        self.cumulative_halt = if should_halt { ONE_F32 } else { next_cum };
        self.halted = should_halt;
        VarloopStepDecision {
            pass_index,
            step_exit_prob: prob,
            cumulative_halt: self.cumulative_halt,
            step_weight,
            halted: should_halt,
        }
    }

    /// Returns `true` once the halt condition has fired.
    #[must_use]
    pub const fn is_halted(&self) -> bool {
        self.halted
    }
}

/// Optional runtime gate weights supplied to [`GenericLoopedSchedule::execute_token`].
#[derive(Debug, Default, Clone, Copy)]
pub struct GenericLoopRuntimeGates<'a> {
    /// Per-pass scalar gate logits (`SenseNova-Loop-9B` `loop_gate.logits`, len `>= passes - 1`).
    pub scalar_logits: Option<&'a [f32]>,
    /// Low-rank inter-pass gate bank (`Inkling`-style `InterPassGateBank`).
    pub low_rank_gates: Option<&'a InterPassGateBank>,
    /// Learned variable-depth exit-gate projection (`Ouro` / `Huginn` / `varloop`).
    pub varloop_exit: Option<&'a VarloopExitGateWeights>,
    /// Manifold hyper-connection (`mHC`) Sinkhorn stream mixer (`SenseNova-Loop-9B`).
    pub mhc_mixer: Option<&'a SenseNovaMhcMixer>,
}

/// Execution telemetry returned by [`GenericLoopedSchedule::execute_token`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenericLoopExecutionReport {
    /// Exact ordered list of isolated [`LogicalLayerSlot`] indices executed for this token.
    pub executed_logical_slots: Vec<usize>,
    /// Per-segment variable-depth early-exit traces (empty when all segments are fixed-pass).
    pub varloop_traces: Vec<VarloopSegmentTrace>,
}

/// Manifold hyper-connection (`mHC`) `Sinkhorn-Knopp` stream mixer for `SenseNova-Loop-9B`
/// consuming [`MhcConfig`] and delegating directly to `flm_ops::kernels::norm_lowrank_gated`.
#[derive(Debug, Clone, PartialEq)]
pub struct SenseNovaMhcMixer {
    config: MhcConfig,
    h_pre: Vec<f32>,
    h_post: Vec<f32>,
    h_res: Vec<f32>,
}

impl SenseNovaMhcMixer {
    /// Builds a validated [`SenseNovaMhcMixer`] by projecting `res_logits` (`[streams * streams]`)
    /// onto the doubly-stochastic Birkhoff polytope with `config.iterations` Sinkhorn steps (or
    /// using an exact identity matrix when `config.fixed_identity == true`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] on dimension/finiteness errors.
    pub fn from_logits(
        config: MhcConfig,
        h_pre: Vec<f32>,
        h_post: Vec<f32>,
        res_logits: &[f32],
    ) -> Result<Self> {
        let n = config.streams;
        if h_pre.len() != n || h_post.len() != n {
            return Err(Error::InvalidShape(format!(
                "SenseNovaMhcMixer h_pre ({}) / h_post ({}) must equal streams ({n})",
                h_pre.len(),
                h_post.len()
            )));
        }
        let h_res = if config.fixed_identity {
            let mut id = vec![ZERO_F32; n * n];
            for i in ZERO_USIZE..n {
                if let Some(slot) = id.get_mut(i * n + i) {
                    *slot = ONE_F32;
                }
            }
            id
        } else {
            mhc_sinkhorn_project_cpu(res_logits, n, config.iterations)?
        };
        let scaled_pre: Vec<f32> = h_pre.into_iter().map(|v| v * config.pre_scale).collect();
        Ok(Self {
            config,
            h_pre: scaled_pre,
            h_post,
            h_res,
        })
    }

    /// Returns the validated [`MhcConfig`] backing this mixer.
    #[must_use]
    pub const fn config(&self) -> MhcConfig {
        self.config
    }

    /// Validated doubly-stochastic `H_res` matrix (`[streams, streams]`).
    #[must_use]
    pub fn h_res(&self) -> &[f32] {
        &self.h_res
    }

    /// Reads the branch input `[dim]` from multi-stream residual `[streams * dim]`.
    ///
    /// # Errors
    /// Propagates shape validation errors from [`mhc_pre_read_cpu`].
    pub fn pre_read(&self, streams_buf: &[f32], dim: usize, branch_out: &mut [f32]) -> Result<()> {
        mhc_pre_read_cpu(
            streams_buf,
            &self.h_pre,
            self.config.streams,
            dim,
            branch_out,
        )
    }

    /// Applies doubly-stochastic residual stream mixing + `h_post * branch_out` into `out_streams`.
    ///
    /// # Errors
    /// Propagates shape validation errors from [`mhc_res_post_write_cpu`].
    pub fn res_post_write(
        &self,
        in_streams: &[f32],
        branch_out: &[f32],
        dim: usize,
        out_streams: &mut [f32],
    ) -> Result<()> {
        mhc_res_post_write_cpu(
            in_streams,
            branch_out,
            &self.h_post,
            &self.h_res,
            self.config.streams,
            dim,
            out_streams,
        )
    }
}

fn validate_segment_gates(
    gate_kind: &LoopGateKind,
    passes: usize,
    gates: &GenericLoopRuntimeGates<'_>,
) -> Result<()> {
    match gate_kind {
        LoopGateKind::MhcSinkhorn { config } => {
            let mixer = gates.mhc_mixer.ok_or_else(|| {
                Error::Config(
                    "LoopGateKind::MhcSinkhorn segment requires GenericLoopRuntimeGates::mhc_mixer"
                        .to_owned(),
                )
            })?;
            if mixer.config().streams != config.streams {
                return Err(Error::Config(format!(
                    "LoopGateKind::MhcSinkhorn expects {} streams, got mixer with {} streams",
                    config.streams,
                    mixer.config().streams
                )));
            }
            Ok(())
        }
        LoopGateKind::ScalarLogitGate if passes > ONE_USIZE => {
            let logits = gates.scalar_logits.ok_or_else(|| {
                Error::Config(
                    "LoopGateKind::ScalarLogitGate segment requires GenericLoopRuntimeGates::scalar_logits"
                        .to_owned(),
                )
            })?;
            let needed = passes - ONE_USIZE;
            if logits.len() < needed {
                return Err(Error::Config(format!(
                    "LoopGateKind::ScalarLogitGate requires at least {needed} logits, got {}",
                    logits.len()
                )));
            }
            Ok(())
        }
        LoopGateKind::InterPassLowRank { .. } if passes > ONE_USIZE => {
            if gates.low_rank_gates.is_none() {
                return Err(Error::Config(
                    "LoopGateKind::InterPassLowRank segment requires GenericLoopRuntimeGates::low_rank_gates"
                        .to_owned(),
                ));
            }
            Ok(())
        }
        LoopGateKind::None
        | LoopGateKind::VarloopExit(_)
        | LoopGateKind::ScalarLogitGate
        | LoopGateKind::InterPassLowRank { .. } => Ok(()),
    }
}

fn apply_inter_pass_gate(
    gate_kind: &LoopGateKind,
    pass: usize,
    h_init: &[f32],
    hidden: &mut [f32],
    gates: &GenericLoopRuntimeGates<'_>,
) -> Result<()> {
    match gate_kind {
        LoopGateKind::None | LoopGateKind::VarloopExit(_) => Ok(()),
        LoopGateKind::MhcSinkhorn { config } => {
            let mixer = gates.mhc_mixer.ok_or_else(|| {
                Error::Config(
                    "LoopGateKind::MhcSinkhorn segment requires GenericLoopRuntimeGates::mhc_mixer"
                        .to_owned(),
                )
            })?;
            if mixer.config().streams != config.streams {
                return Err(Error::Config(format!(
                    "LoopGateKind::MhcSinkhorn expects {} streams, got mixer with {} streams",
                    config.streams,
                    mixer.config().streams
                )));
            }
            if hidden.is_empty() || !hidden.len().is_multiple_of(config.streams) {
                return Err(Error::InvalidShape(format!(
                    "LoopGateKind::MhcSinkhorn hidden len {} must be a positive multiple of streams {}",
                    hidden.len(),
                    config.streams
                )));
            }
            let dim = hidden.len().div_euclid(config.streams);
            let mut branch = vec![ZERO_F32; dim];
            mixer.pre_read(hidden, dim, &mut branch)?;
            let mut out_streams = vec![ZERO_F32; hidden.len()];
            mixer.res_post_write(hidden, &branch, dim, &mut out_streams)?;
            hidden.copy_from_slice(&out_streams);
            Ok(())
        }
        LoopGateKind::ScalarLogitGate => {
            let logits = gates.scalar_logits.ok_or_else(|| {
                Error::Config(
                    "LoopGateKind::ScalarLogitGate segment requires GenericLoopRuntimeGates::scalar_logits"
                        .to_owned(),
                )
            })?;
            let &logit = logits.get(pass.saturating_sub(ONE_USIZE)).ok_or_else(|| {
                Error::Config(format!(
                    "LoopGateKind::ScalarLogitGate missing logit for pass {pass} (provided={})",
                    logits.len()
                ))
            })?;
            let g = stable_sigmoid(logit);
            let one_minus_g = ONE_F32 - g;
            for (h_dst, &h0) in hidden.iter_mut().zip(h_init.iter()) {
                *h_dst = g.mul_add(*h_dst, one_minus_g * h0);
            }
            Ok(())
        }
        LoopGateKind::InterPassLowRank { gate_rank } => {
            let bank = gates.low_rank_gates.ok_or_else(|| {
                Error::Config(
                    "LoopGateKind::InterPassLowRank segment requires GenericLoopRuntimeGates::low_rank_gates"
                        .to_owned(),
                )
            })?;
            let gate = bank.gate(pass)?;
            if gate.gate_rank != *gate_rank {
                return Err(Error::Config(format!(
                    "LoopGateKind::InterPassLowRank expected gate_rank {gate_rank}, got {}",
                    gate.gate_rank
                )));
            }
            let mut rank_scratch = vec![ZERO_F32; *gate_rank];
            let mut gate_scratch = vec![ZERO_F32; hidden.len()];
            let mut out_buf = vec![ZERO_F32; hidden.len()];
            gate.apply_token_into(
                hidden,
                h_init,
                &mut rank_scratch,
                &mut gate_scratch,
                &mut out_buf,
            )?;
            hidden.copy_from_slice(&out_buf);
            Ok(())
        }
    }
}

struct SegmentExecCtx<'a, F> {
    unrolled: &'a [GenericLogicalStep],
    cursor: usize,
    state: &'a mut GenericLoopState,
    gates: &'a GenericLoopRuntimeGates<'a>,
    run_layer: &'a mut F,
    report: &'a mut GenericLoopExecutionReport,
}

fn execute_segment<F>(
    seg: &LoopSegment,
    seg_idx: usize,
    hidden: &mut [f32],
    ctx: &mut SegmentExecCtx<'_, F>,
) -> Result<()>
where
    F: FnMut(&GenericLogicalStep, &mut [f32], &mut LogicalLayerSlot) -> Result<()>,
{
    validate_segment_gates(&seg.gate_kind, seg.passes, ctx.gates)?;
    let total_seg_slots = segment_logical_span(seg)?;
    let seg_end_cursor = ctx
        .cursor
        .checked_add(total_seg_slots)
        .ok_or_else(|| Error::InvalidShape("segment cursor overflow".to_owned()))?;
    let h_init = hidden.to_vec();

    let mut varloop_state = match seg.gate_kind {
        LoopGateKind::VarloopExit(cfg) => {
            let weights = ctx.gates.varloop_exit.ok_or_else(|| {
                Error::Config(
                    "LoopGateKind::VarloopExit segment requires GenericLoopRuntimeGates::varloop_exit"
                        .to_owned(),
                )
            })?;
            Some((
                cfg,
                weights,
                VarloopHaltTracker::new(cfg)?,
                vec![ZERO_F32; hidden.len()],
                Vec::with_capacity(cfg.max_passes),
            ))
        }
        _ => None,
    };

    for pass in ZERO_USIZE..seg.passes {
        if pass > ZERO_USIZE {
            apply_inter_pass_gate(&seg.gate_kind, pass, &h_init, hidden, ctx.gates)?;
        }
        let mut phys = seg.start;
        for (child_idx, child) in seg.nested.iter().enumerate() {
            while phys < child.start {
                run_one_logical_step(hidden, ctx)?;
                phys += ONE_USIZE;
            }
            execute_segment(child, child_idx, hidden, ctx)?;
            phys = child.end;
        }
        while phys < seg.end {
            run_one_logical_step(hidden, ctx)?;
            phys += ONE_USIZE;
        }

        if let Some((cfg, weights, tracker, weighted_acc, decisions)) = varloop_state.as_mut() {
            let p_exit = weights.exit_probability(hidden, cfg.rms_norm_eps)?;
            let decision = tracker.observe_pass(p_exit);
            if cfg.accumulate_weighted_hidden {
                for (acc, &hv) in weighted_acc.iter_mut().zip(hidden.iter()) {
                    *acc = decision.step_weight.mul_add(hv, *acc);
                }
            }
            let halted = decision.halted;
            decisions.push(decision);
            if halted {
                if cfg.accumulate_weighted_hidden {
                    hidden.copy_from_slice(weighted_acc);
                }
                let executed_passes = pass + ONE_USIZE;
                ctx.report.varloop_traces.push(VarloopSegmentTrace {
                    segment_index: seg_idx,
                    executed_passes,
                    exited_early: executed_passes < cfg.max_passes,
                    decisions: std::mem::take(decisions),
                });
                ctx.cursor = seg_end_cursor;
                return Ok(());
            }
        }
    }
    ctx.cursor = seg_end_cursor;
    Ok(())
}

fn run_one_logical_step<F>(hidden: &mut [f32], ctx: &mut SegmentExecCtx<'_, F>) -> Result<()>
where
    F: FnMut(&GenericLogicalStep, &mut [f32], &mut LogicalLayerSlot) -> Result<()>,
{
    let step = ctx.unrolled.get(ctx.cursor).ok_or_else(|| {
        Error::InvalidShape(format!(
            "GenericLoopedSchedule cursor {} out of bounds (len={})",
            ctx.cursor,
            ctx.unrolled.len()
        ))
    })?;
    let slot = ctx.state.slot_mut(step.logical_slot)?;
    (ctx.run_layer)(step, hidden, slot)?;
    ctx.report.executed_logical_slots.push(step.logical_slot);
    ctx.cursor += ONE_USIZE;
    Ok(())
}

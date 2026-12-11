//! Pure-Rust SIMD operators for `Looped-Qwen4-35B-A3B` Open-Channel Loop Adapters (`Track L207.C`).
//!
//! Implements [`apply_hc_workspace_entry`], [`apply_hc_cross_pass_mixer`],
//! [`apply_loop_cd_hidden`], and zero-overhead [`OptionalLoraPair`] skipping.

use std::collections::BTreeMap;

use flm_common::{Error, Result};
use wide::f32x8;

use super::config::{LoopAdapterActivation, LoopAdapterManifest, LoopCdRmsMode, SHatMode};
use crate::strata::{
    num::{f64_to_f32, sub, sub_mut, usize_to_f64},
    ops_hc_ple::silu_f32,
};

/// Fixed variance stabilizer used in `v4` `delta_rms_match` RMS rescaling (`1e-6`).
pub const DELTA_RMS_MATCH_EPS: f32 = 1.0e-6;

const SIMD_LANES: usize = 8;
const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;
const MAX_STACK_STREAMS: usize = 16;

/// Contiguous row-major `[out_rows, in_cols]` `f32` matrix optimized for 8-lane SIMD matvec.
#[derive(Debug, Clone, PartialEq)]
pub struct LowRankMatrix {
    /// Output row count.
    pub out_rows: usize,
    /// Input column count.
    pub in_cols: usize,
    /// Row-major `f32` weights (`len == out_rows * in_cols`).
    pub weights: Vec<f32>,
}

impl LowRankMatrix {
    /// Creates and validates a row-major `[out_rows, in_cols]` [`LowRankMatrix`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on zero dimensions or length mismatch.
    pub fn from_row_major(out_rows: usize, in_cols: usize, weights: Vec<f32>) -> Result<Self> {
        let expected = out_rows
            .checked_mul(in_cols)
            .ok_or_else(|| Error::InvalidShape("LowRankMatrix size overflow".to_owned()))?;
        if out_rows == 0 || in_cols == 0 || weights.len() != expected {
            return Err(Error::InvalidShape(format!(
                "LowRankMatrix [{out_rows}, {in_cols}] expected {expected} weights, got {}",
                weights.len()
            )));
        }
        Ok(Self {
            out_rows,
            in_cols,
            weights,
        })
    }

    /// Transposes a column-stored `[in_cols, out_rows]` matrix (e.g. MLX `*_a_t` / `*_b_t`)
    /// into contiguous row-major `[out_rows, in_cols]` layout at load time.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on zero dimensions or length mismatch.
    pub fn from_transposed(in_cols: usize, out_rows: usize, transposed: &[f32]) -> Result<Self> {
        let expected = in_cols
            .checked_mul(out_rows)
            .ok_or_else(|| Error::InvalidShape("LowRankMatrix transpose overflow".to_owned()))?;
        if in_cols == 0 || out_rows == 0 || transposed.len() != expected {
            return Err(Error::InvalidShape(format!(
                "LowRankMatrix transposed [{in_cols}, {out_rows}] expected {expected}, got {}",
                transposed.len()
            )));
        }
        let mut weights = vec![ZERO_F32; expected];
        for r in 0..in_cols {
            let src_row = sub(transposed, r * out_rows, out_rows);
            for (c, &val) in src_row.iter().enumerate() {
                if let Some(dst) = weights.get_mut(c * in_cols + r) {
                    *dst = val;
                }
            }
        }
        Ok(Self {
            out_rows,
            in_cols,
            weights,
        })
    }

    /// Computes `out = self @ x` using 8-lane SIMD row dot products (zero heap allocation).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `x.len() != in_cols` or `out.len() != out_rows`.
    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if x.len() != self.in_cols || out.len() != self.out_rows {
            return Err(Error::InvalidShape(format!(
                "LowRankMatrix::matvec_into mismatch: mat=[{}, {}], x={}, out={}",
                self.out_rows,
                self.in_cols,
                x.len(),
                out.len()
            )));
        }
        let (x_vecs, x_rem) = x.as_chunks::<SIMD_LANES>();
        for (row, dst) in self.weights.chunks_exact(self.in_cols).zip(out.iter_mut()) {
            let (w_vecs, w_rem) = row.as_chunks::<SIMD_LANES>();
            let mut acc_v = f32x8::splat(ZERO_F32);
            for (&wv, &xv) in w_vecs.iter().zip(x_vecs.iter()) {
                acc_v += f32x8::new(wv) * f32x8::new(xv);
            }
            let mut acc = acc_v.reduce_add();
            for (&w, &xv) in w_rem.iter().zip(x_rem.iter()) {
                acc = w.mul_add(xv, acc);
            }
            *dst = acc;
        }
        Ok(())
    }

    /// Returns `true` when every entry in this matrix is exact `0.0`.
    #[must_use]
    pub fn is_all_zero(&self) -> bool {
        self.weights.iter().all(|&v| v == ZERO_F32)
    }
}

/// Optional low-rank `LoRA` pair (`out += scale * up @ (down @ x)`).
///
/// Zero-rank or all-zero pairs are automatically detected and skipped at load time so inactive
/// `LoRAs` incur zero runtime compute or memory overhead.
#[derive(Debug, Clone, PartialEq)]
pub struct OptionalLoraPair {
    /// `LoRA` bottleneck rank (`0` means inactive / stripped).
    pub rank: usize,
    /// Down projection `[rank, in_cols]`.
    pub down: LowRankMatrix,
    /// Up projection `[out_rows, rank]`.
    pub up: LowRankMatrix,
    /// Scalar `LoRA` scaling (`alpha / rank`).
    pub scale: f32,
}

impl OptionalLoraPair {
    /// Constructs an [`OptionalLoraPair`], returning `Ok(None)` when `rank == 0`, `scale == 0.0`,
    /// or either factor is identically zero (auto-skip zero-rank / zero-weight `LoRAs`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if non-zero shapes disagree.
    pub fn build_or_skip(
        down: LowRankMatrix,
        up: LowRankMatrix,
        scale: f32,
    ) -> Result<Option<Self>> {
        if down.out_rows != up.in_cols {
            return Err(Error::InvalidShape(format!(
                "OptionalLoraPair rank mismatch: down.out_rows={} != up.in_cols={}",
                down.out_rows, up.in_cols
            )));
        }
        let rank = down.out_rows;
        if rank == 0 || scale == ZERO_F32 || down.is_all_zero() || up.is_all_zero() {
            return Ok(None);
        }
        Ok(Some(Self {
            rank,
            down,
            up,
            scale,
        }))
    }

    /// Adds `scale * up @ (down @ x)` into `inout` using caller scratch `rank_buf` (`len >= rank`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if buffer dimensions disagree.
    pub fn apply_add_into(&self, x: &[f32], rank_buf: &mut [f32], inout: &mut [f32]) -> Result<()> {
        if rank_buf.len() < self.rank {
            return Err(Error::InvalidShape(format!(
                "OptionalLoraPair rank_buf len {} < rank {}",
                rank_buf.len(),
                self.rank
            )));
        }
        let r_slice = sub_mut(rank_buf, 0, self.rank);
        self.down.matvec_into(x, r_slice)?;
        if inout.len() != self.up.out_rows {
            return Err(Error::InvalidShape(format!(
                "OptionalLoraPair inout len {} != out_rows {}",
                inout.len(),
                self.up.out_rows
            )));
        }
        for (row, dst) in self
            .up
            .weights
            .chunks_exact(self.rank)
            .zip(inout.iter_mut())
        {
            let mut acc = ZERO_F32;
            for (&w, &z) in row.iter().zip(r_slice.iter()) {
                acc = w.mul_add(z, acc);
            }
            *dst = self.scale.mul_add(acc, *dst);
        }
        Ok(())
    }
}

/// Per-pass gate vectors for `HCWorkspaceEntry` on pass `p >= 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkspaceEntryPassGates {
    /// Pre-baked `tanh(g_s)` gate vector `[hc_count * hidden_size]`.
    pub gs_tanh: Vec<f32>,
    /// Effective workspace delta gate `[hc_count * hidden_size]` (`tanh(g_m)` when
    /// `delta_rms_match == true`, raw `g_m` when `delta_rms_match == false`).
    pub effective_gm: Vec<f32>,
}

/// Loaded weights for `HCWorkspaceEntry` (applied before `core_start` on passes `p >= 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct HcWorkspaceEntryWeights {
    /// Per-stream anchor norm weight `[hc_count * hidden_size]`.
    pub norm_a: Vec<f32>,
    /// Per-stream exit-state norm weight `[hc_count * hidden_size]`.
    pub norm_s: Vec<f32>,
    /// Low-rank down-projection `[rank, 2 * hc_dim]`.
    pub w_down: LowRankMatrix,
    /// Low-rank up-projection `[hc_dim, rank]`.
    pub w_up: LowRankMatrix,
    /// Per-pass gates indexed by `pass - 1` (`pass >= 1`).
    pub pass_gates: Vec<WorkspaceEntryPassGates>,
}

impl HcWorkspaceEntryWeights {
    /// Bottleneck rank (`128` in `Looped-Qwen4-35B-A3B`).
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.w_down.out_rows
    }

    /// Resolves gate vectors for `pass` (`pass >= 1`), clamping to the final trained pass when
    /// extrapolating `T > pass_gates.len()` (e.g. `alesha_v3` `T=1..8`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `pass == 0` or `pass_gates` is empty.
    pub fn gates_for_pass(&self, pass: usize) -> Result<&WorkspaceEntryPassGates> {
        if pass == 0 || self.pass_gates.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "HCWorkspaceEntry gates requested for pass {pass} (available={})",
                self.pass_gates.len()
            )));
        }
        let idx = (pass - 1).min(self.pass_gates.len() - 1);
        self.pass_gates
            .get(idx)
            .ok_or_else(|| Error::InvalidArgument("workspace entry pass gate OOB".to_owned()))
    }
}

/// Per-pass gate vectors for one `HCCrossPassMixer` layer on pass `p >= 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossPassMixerPassGates {
    /// Effective residual multiplier `[hc_dim]` (`1 + tanh(dkappa)` when `delta_rms_match == true`,
    /// `1 + dkappa` when `delta_rms_match == false`).
    pub effective_one_plus_dkappa: Vec<f32>,
    /// Effective mixer delta multiplier `[hc_dim]` (`tanh(gamma)` when `delta_rms_match == true`,
    /// raw `gamma` when `delta_rms_match == false`).
    pub effective_gamma: Vec<f32>,
}

/// Loaded weights for one `HCCrossPassMixer` at physical layer `layer_index`.
#[derive(Debug, Clone, PartialEq)]
pub struct HcCrossPassMixerLayerWeights {
    /// Physical layer index inside `core_start..core_end` (e.g. `15`, `19`, `23`, `27`).
    pub layer_index: usize,
    /// Per-stream norm weight applied to `core_exit` state `[hc_dim]`.
    pub norm_weight: Vec<f32>,
    /// Low-rank down-projection `[rank, hc_dim]`.
    pub w_down: LowRankMatrix,
    /// Low-rank up-projection `[hc_dim, rank]`.
    pub w_up: LowRankMatrix,
    /// Per-pass gates indexed by `pass - 1` (`pass >= 1`).
    pub pass_gates: Vec<CrossPassMixerPassGates>,
}

impl HcCrossPassMixerLayerWeights {
    /// Bottleneck rank (`128` in `Looped-Qwen4-35B-A3B`).
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.w_down.out_rows
    }

    /// Resolves mixer gate vectors for `pass` (`pass >= 1`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `pass == 0` or `pass_gates` is empty.
    pub fn gates_for_pass(&self, pass: usize) -> Result<&CrossPassMixerPassGates> {
        if pass == 0 || self.pass_gates.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "HCCrossPassMixer layer {} gates requested for pass {pass}",
                self.layer_index
            )));
        }
        let idx = (pass - 1).min(self.pass_gates.len() - 1);
        self.pass_gates
            .get(idx)
            .ok_or_else(|| Error::InvalidArgument("cross-pass mixer gate OOB".to_owned()))
    }
}

/// Pre-allocated zero-alloc scratch workspace for loop adapter forward execution.
#[derive(Debug, Clone)]
pub struct LoopAdapterScratch {
    /// `[2 * hc_dim]` concatenated `[norm(anchor); norm(core_exit)]`.
    pub norm_concat: Vec<f32>,
    /// `[max_rank]` low-rank bottleneck buffer.
    pub rank_buf: Vec<f32>,
    /// `[hc_dim]` workspace / mixer projection output `acc`.
    pub acc_buf: Vec<f32>,
    /// `[hc_dim]` saved pass-0 core-entry anchor state (single-token path).
    pub anchor: Vec<f32>,
    /// `[hc_dim]` saved pass `p - 1` core-exit state (single-token path).
    pub core_exit: Vec<f32>,
    /// `[hc_dim]` saved `LoopCD-Hidden` reference hidden state (single-token path).
    pub cd_ref: Vec<f32>,
    /// `[hc_dim]` workspace-entry output staging buffer (single-token path).
    pub entry_out: Vec<f32>,
    /// Batched prefill anchor `[nt * hc_dim]` (grown on demand).
    pub batch_anchor: Vec<f32>,
    /// Batched prefill `core_exit` `[nt * hc_dim]` (grown on demand).
    pub batch_core_exit: Vec<f32>,
    /// Batched prefill `LoopCD-Hidden` reference `[nt * hc_dim]` (grown on demand).
    pub batch_cd_ref: Vec<f32>,
}

impl LoopAdapterScratch {
    /// Allocates zero-initialized single-token scratch buffers for `hc_dim` and `max_rank`.
    #[must_use]
    pub fn new(hc_dim: usize, max_rank: usize) -> Self {
        Self {
            norm_concat: vec![ZERO_F32; hc_dim * 2],
            rank_buf: vec![ZERO_F32; max_rank.max(1)],
            acc_buf: vec![ZERO_F32; hc_dim],
            anchor: vec![ZERO_F32; hc_dim],
            core_exit: vec![ZERO_F32; hc_dim],
            cd_ref: vec![ZERO_F32; hc_dim],
            entry_out: vec![ZERO_F32; hc_dim],
            batch_anchor: Vec::new(),
            batch_core_exit: Vec::new(),
            batch_cd_ref: Vec::new(),
        }
    }

    /// Ensures batched prefill anchor/exit/ref scratch accommodates `nt` tokens.
    pub fn ensure_batch_capacity(&mut self, nt: usize, hc_dim: usize) {
        let need = nt * hc_dim;
        if self.batch_anchor.len() < need {
            self.batch_anchor.resize(need, ZERO_F32);
        }
        if self.batch_core_exit.len() < need {
            self.batch_core_exit.resize(need, ZERO_F32);
        }
        if self.batch_cd_ref.len() < need {
            self.batch_cd_ref.resize(need, ZERO_F32);
        }
    }

    /// Zeroes all transient scratch buffers on session reset.
    pub fn reset(&mut self) {
        self.norm_concat.fill(ZERO_F32);
        self.rank_buf.fill(ZERO_F32);
        self.acc_buf.fill(ZERO_F32);
        self.anchor.fill(ZERO_F32);
        self.core_exit.fill(ZERO_F32);
        self.cd_ref.fill(ZERO_F32);
        self.entry_out.fill(ZERO_F32);
        self.batch_anchor.fill(ZERO_F32);
        self.batch_core_exit.fill(ZERO_F32);
        self.batch_cd_ref.fill(ZERO_F32);
    }
}

#[inline]
fn stream_rms(slice: &[f32], eps: f32) -> f32 {
    let mut sum_sq = 0.0_f64;
    for &v in slice {
        sum_sq += f64::from(v * v);
    }
    let mean = f64_to_f32(sum_sq / usize_to_f64(slice.len().max(1)));
    (mean + eps).sqrt()
}

#[inline]
fn apply_activation_inplace(buf: &mut [f32], act: LoopAdapterActivation) {
    match act {
        LoopAdapterActivation::Silu => {
            for v in buf.iter_mut() {
                *v = silu_f32(*v);
            }
        }
        LoopAdapterActivation::Linear => {}
    }
}

/// Step inputs for [`apply_hc_workspace_entry`].
#[derive(Debug, Clone, Copy)]
pub struct WorkspaceEntryStep<'a> {
    /// Pass-0 core-entry anchor residual `[hc_count * hidden_size]`.
    pub anchor: &'a [f32],
    /// Preceding pass (`pass_idx - 1`) core-exit residual `[hc_count * hidden_size]`.
    pub prev_exit: &'a [f32],
    /// Current loop pass index (`>= 1`).
    pub pass_idx: usize,
    /// `RMSNorm` epsilon (`geom.rms_eps`).
    pub rms_eps: f32,
}

/// Step inputs for [`apply_hc_cross_pass_mixer`].
#[derive(Debug, Clone, Copy)]
pub struct CrossPassMixerStep<'a> {
    /// Saved `core_exit` residual from pass `pass_idx - 1` `[hc_count * hidden_size]`.
    pub core_exit: &'a [f32],
    /// Current loop pass index (`>= 1`).
    pub pass_idx: usize,
    /// `RMSNorm` epsilon (`geom.rms_eps`).
    pub rms_eps: f32,
}

/// Executes `HCWorkspaceEntry` before `core_start` on pass `step.pass_idx >= 1`, combining pass-0
/// `anchor` (`a`) with pass `pass_idx - 1` core-exit state `prev_exit` (`s`) into `out`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] if slice lengths mismatch or
/// `step.pass_idx == 0`.
pub fn apply_hc_workspace_entry(
    step: WorkspaceEntryStep<'_>,
    weights: &HcWorkspaceEntryWeights,
    manifest: &LoopAdapterManifest,
    scratch: &mut LoopAdapterScratch,
    out: &mut [f32],
) -> Result<()> {
    let WorkspaceEntryStep {
        anchor,
        prev_exit,
        pass_idx,
        rms_eps,
    } = step;
    let hc = manifest.hc_count;
    let width = manifest.hidden_size;
    let hcd = manifest.hc_dim();
    if anchor.len() != hcd || prev_exit.len() != hcd || out.len() != hcd {
        return Err(Error::InvalidShape(format!(
            "apply_hc_workspace_entry expected len {hcd}, got anchor={}, prev={}, out={}",
            anchor.len(),
            prev_exit.len(),
            out.len()
        )));
    }
    if hc > MAX_STACK_STREAMS {
        return Err(Error::InvalidShape(format!(
            "apply_hc_workspace_entry hc_count {hc} exceeds stack cap {MAX_STACK_STREAMS}"
        )));
    }
    let gates = weights.gates_for_pass(pass_idx)?;

    let mut rms_a_arr = [ONE_F32; MAX_STACK_STREAMS];
    let (norm_anchor_all, norm_exit_all) = scratch.norm_concat.split_at_mut(hcd);

    for c in 0..hc {
        let off = c * width;
        let a_h = sub(anchor, off, width);
        let s_h = sub(prev_exit, off, width);
        let nw_a = sub(&weights.norm_a, off, width);
        let nw_s = sub(&weights.norm_s, off, width);
        let gs_h = sub(&gates.gs_tanh, off, width);
        let anchor_norm_dst = sub_mut(norm_anchor_all, off, width);
        let exit_norm_dst = sub_mut(norm_exit_all, off, width);
        let out_h = sub_mut(out, off, width);

        let rms_a = stream_rms(a_h, rms_eps);
        let rms_s = stream_rms(s_h, rms_eps);
        let inv_rms_a = ONE_F32 / rms_a;
        let inv_rms_s = ONE_F32 / rms_s;
        if let Some(slot) = rms_a_arr.get_mut(c) {
            *slot = rms_a;
        }

        let s_hat_scale = match manifest.s_hat_mode {
            SHatMode::RmsMatch => rms_a,
            SHatMode::Direct => ONE_F32,
        };
        for ((((((&av, &sv), &wa), &ws), &gs), (dst_anchor, dst_exit)), dst) in a_h
            .iter()
            .zip(s_h.iter())
            .zip(nw_a.iter())
            .zip(nw_s.iter())
            .zip(gs_h.iter())
            .zip(anchor_norm_dst.iter_mut().zip(exit_norm_dst.iter_mut()))
            .zip(out_h.iter_mut())
        {
            let norm_anchor_val = (av * inv_rms_a) * wa;
            let norm_exit_val = (sv * inv_rms_s) * ws;
            *dst_anchor = norm_anchor_val;
            *dst_exit = norm_exit_val;
            let s_hat = norm_exit_val * s_hat_scale;
            *dst = av + gs * (s_hat - av);
        }
    }

    let rank = weights.rank();
    let rank_slice = sub_mut(&mut scratch.rank_buf, 0, rank);
    weights
        .w_down
        .matvec_into(sub(&scratch.norm_concat, 0, hcd * 2), rank_slice)?;
    apply_activation_inplace(rank_slice, manifest.activation);
    let acc_slice = sub_mut(&mut scratch.acc_buf, 0, hcd);
    weights.w_up.matvec_into(rank_slice, acc_slice)?;

    for c in 0..hc {
        let off = c * width;
        let acc_h = sub(acc_slice, off, width);
        let gm_h = sub(&gates.effective_gm, off, width);
        let out_h = sub_mut(out, off, width);
        let delta_scale = if manifest.delta_rms_match {
            let rms_a = *rms_a_arr.get(c).ok_or_else(|| {
                Error::InvalidShape("workspace_entry stream index OOB".to_owned())
            })?;
            let rms_acc = stream_rms(acc_h, DELTA_RMS_MATCH_EPS);
            rms_a / rms_acc
        } else {
            ONE_F32
        };
        for ((dst, &gm), &acc_v) in out_h.iter_mut().zip(gm_h.iter()).zip(acc_h.iter()) {
            *dst = gm.mul_add(acc_v * delta_scale, *dst);
        }
    }
    Ok(())
}

/// Executes `HCCrossPassMixer` at a configured mixer layer (`[15, 19, 23, 27]`) on pass
/// `step.pass_idx >= 1`, mixing the saved `core_exit` state from pass `pass_idx - 1` into `x_inout`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] on dimension or pass mismatch.
pub fn apply_hc_cross_pass_mixer(
    x_inout: &mut [f32],
    step: CrossPassMixerStep<'_>,
    mixer: &HcCrossPassMixerLayerWeights,
    manifest: &LoopAdapterManifest,
    scratch: &mut LoopAdapterScratch,
) -> Result<()> {
    let CrossPassMixerStep {
        core_exit,
        pass_idx,
        rms_eps,
    } = step;
    let hc = manifest.hc_count;
    let width = manifest.hidden_size;
    let hcd = manifest.hc_dim();
    if x_inout.len() != hcd || core_exit.len() != hcd {
        return Err(Error::InvalidShape(format!(
            "apply_hc_cross_pass_mixer expected len {hcd}, got x={}, core_exit={}",
            x_inout.len(),
            core_exit.len()
        )));
    }
    let gates = mixer.gates_for_pass(pass_idx)?;

    let ns_buf = sub_mut(&mut scratch.norm_concat, 0, hcd);
    for c in 0..hc {
        let off = c * width;
        let s_h = sub(core_exit, off, width);
        let nw_h = sub(&mixer.norm_weight, off, width);
        let dst_h = sub_mut(ns_buf, off, width);
        let inv_rms_s = ONE_F32 / stream_rms(s_h, rms_eps);
        for ((&sv, &w), dst) in s_h.iter().zip(nw_h.iter()).zip(dst_h.iter_mut()) {
            *dst = (sv * inv_rms_s) * w;
        }
    }

    let rank = mixer.rank();
    let rank_slice = sub_mut(&mut scratch.rank_buf, 0, rank);
    mixer.w_down.matvec_into(ns_buf, rank_slice)?;
    apply_activation_inplace(rank_slice, manifest.activation);
    let acc_slice = sub_mut(&mut scratch.acc_buf, 0, hcd);
    mixer.w_up.matvec_into(rank_slice, acc_slice)?;

    for c in 0..hc {
        let off = c * width;
        let x_h = sub_mut(x_inout, off, width);
        let acc_h = sub(acc_slice, off, width);
        let kap_h = sub(&gates.effective_one_plus_dkappa, off, width);
        let gam_h = sub(&gates.effective_gamma, off, width);
        let delta_scale = if manifest.delta_rms_match {
            let rms_x = stream_rms(x_h, DELTA_RMS_MATCH_EPS);
            let rms_acc = stream_rms(acc_h, DELTA_RMS_MATCH_EPS);
            rms_x / rms_acc
        } else {
            ONE_F32
        };
        for (((xv, &kap), &gam), &acc_v) in x_h
            .iter_mut()
            .zip(kap_h.iter())
            .zip(gam_h.iter())
            .zip(acc_h.iter())
        {
            *xv = kap.mul_add(*xv, gam * (acc_v * delta_scale));
        }
    }
    Ok(())
}

/// Applies optional `LoopCD-Hidden` contrastive decoding between final pass `T - 1` (`h_final`)
/// and reference pass `h_ref` (`LoopCdRef::First` or `LoopCdRef::Prev`) when `loop_cd_omega > 0.0`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if slice lengths mismatch `manifest.hc_dim()`.
pub fn apply_loop_cd_hidden(
    h_final_inout: &mut [f32],
    h_ref: &[f32],
    manifest: &LoopAdapterManifest,
) -> Result<()> {
    let omega = manifest.loop_cd_omega;
    if omega == ZERO_F32 {
        return Ok(());
    }
    let hcd = manifest.hc_dim();
    if h_final_inout.len() != hcd || h_ref.len() != hcd {
        return Err(Error::InvalidShape(format!(
            "apply_loop_cd_hidden expected len {hcd}, got final={}, ref={}",
            h_final_inout.len(),
            h_ref.len()
        )));
    }
    let one_plus_omega = ONE_F32 + omega;
    if !manifest.loop_cd_rms_match {
        for (hf, &hr) in h_final_inout.iter_mut().zip(h_ref.iter()) {
            *hf = one_plus_omega.mul_add(*hf, -(omega * hr));
        }
        return Ok(());
    }

    match manifest.loop_cd_rms_mode {
        LoopCdRmsMode::Global => {
            let scale = stream_rms(h_final_inout, DELTA_RMS_MATCH_EPS)
                / stream_rms(h_ref, DELTA_RMS_MATCH_EPS);
            for (hf, &hr) in h_final_inout.iter_mut().zip(h_ref.iter()) {
                *hf = one_plus_omega.mul_add(*hf, -(omega * hr * scale));
            }
        }
        LoopCdRmsMode::PerStream => {
            let width = manifest.hidden_size;
            for c in 0..manifest.hc_count {
                let off = c * width;
                let f_h = sub_mut(h_final_inout, off, width);
                let r_h = sub(h_ref, off, width);
                let scale =
                    stream_rms(f_h, DELTA_RMS_MATCH_EPS) / stream_rms(r_h, DELTA_RMS_MATCH_EPS);
                for (hf, &hr) in f_h.iter_mut().zip(r_h.iter()) {
                    *hf = one_plus_omega.mul_add(*hf, -(omega * hr * scale));
                }
            }
        }
    }
    Ok(())
}

const SEG_PASS: &str = "pass";
const SEG_WORKSPACE_ENTRY: &str = "workspace_entry";

/// Execution hook point where active [`OptionalLoraPair`] deltas are applied during a looped
/// Strata forward pass (`Track L207.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopLoraHook {
    /// Applied immediately after `HCWorkspaceEntry` on pass `pass_idx >= 1`.
    WorkspaceEntry {
        /// One-based loop pass index (`1..num_passes`).
        pass_idx: usize,
    },
    /// Applied immediately after physical layer `layer_idx` finishes (with `pass_idx = Some(p)`
    /// inside `core_start..core_end`, or `None` in prelude/coda).
    AfterLayer {
        /// Physical layer index (`0..n_layers`).
        layer_idx: usize,
        /// Pass index inside the looped core (`None` outside the core).
        pass_idx: Option<usize>,
    },
    /// Applied once after the final coda layer completes (global / unscoped `LoRA` pairs).
    PostCoda,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopLoraTarget {
    WorkspaceEntry { pass: Option<usize> },
    Layer { layer: usize, pass: Option<usize> },
    PostCoda,
}

fn parse_ascii_usize(tok: &str) -> Option<usize> {
    if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match tok.parse::<usize>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(token = tok, error = %err, "loop LoRA numeric segment overflow");
            None
        }
    }
}

fn parse_lora_target(prefix: &str) -> LoopLoraTarget {
    let parts: Vec<&str> = prefix.split('.').filter(|s| !s.is_empty()).collect();
    let (pass, rest) = match parts.as_slice() {
        [first, p_str, tail @ ..] if *first == SEG_PASS => match parse_ascii_usize(p_str) {
            Some(p) => (Some(p), tail),
            None => (None, parts.as_slice()),
        },
        _ => (None, parts.as_slice()),
    };
    if rest.first().copied() == Some(SEG_WORKSPACE_ENTRY) {
        return LoopLoraTarget::WorkspaceEntry { pass };
    }
    for tok in rest {
        if let Some(layer) = parse_ascii_usize(tok) {
            return LoopLoraTarget::Layer { layer, pass };
        }
    }
    LoopLoraTarget::PostCoda
}

fn target_matches_hook(target: LoopLoraTarget, hook: LoopLoraHook) -> bool {
    match (target, hook) {
        (LoopLoraTarget::WorkspaceEntry { pass }, LoopLoraHook::WorkspaceEntry { pass_idx }) => {
            pass.is_none_or(|p| p == pass_idx)
        }
        (
            LoopLoraTarget::Layer { layer, pass },
            LoopLoraHook::AfterLayer {
                layer_idx,
                pass_idx,
            },
        ) => layer == layer_idx && pass.is_none_or(|p| pass_idx == Some(p)),
        (LoopLoraTarget::PostCoda, LoopLoraHook::PostCoda) => true,
        _ => false,
    }
}

/// Validates that every active [`OptionalLoraPair`] in `active_loras` has compatible hidden
/// dimensions (`hc_dim` or per-stream `hidden_size`) and valid target layer bounds (`< n_layers`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension mismatch or out-of-range layer index.
pub fn validate_active_loras(
    active_loras: &BTreeMap<String, OptionalLoraPair>,
    manifest: &LoopAdapterManifest,
    n_layers: usize,
) -> Result<()> {
    if active_loras.is_empty() {
        return Ok(());
    }
    let width = manifest.hidden_size;
    let hcd = manifest.hc_dim();
    for (name, pair) in active_loras {
        let valid_dims = (pair.down.in_cols == hcd && pair.up.out_rows == hcd)
            || (pair.down.in_cols == width && pair.up.out_rows == width);
        if !valid_dims {
            return Err(Error::InvalidShape(format!(
                "active LoRA '{name}' shape [out={}, in={}] must match hc_dim ({hcd}) or hidden_size ({width})",
                pair.up.out_rows, pair.down.in_cols
            )));
        }
        if let LoopLoraTarget::Layer { layer, .. } = parse_lora_target(name)
            && layer >= n_layers
        {
            return Err(Error::InvalidShape(format!(
                "active LoRA '{name}' targets layer {layer} >= Strata n_layers {n_layers}"
            )));
        }
    }
    Ok(())
}

/// Applies all [`OptionalLoraPair`] entries matching `hook` onto `residual_batch` (`[num_tokens, hc_dim]`).
///
/// Incurs zero overhead (single branch, zero allocations) when `active_loras.is_empty()`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if residual or `LoRA` dimensions mismatch.
pub fn apply_active_loras_at_hook(
    active_loras: &BTreeMap<String, OptionalLoraPair>,
    hook: LoopLoraHook,
    residual_batch: &mut [f32],
    num_tokens: usize,
    manifest: &LoopAdapterManifest,
    scratch: &mut LoopAdapterScratch,
) -> Result<()> {
    if active_loras.is_empty() || num_tokens == 0 {
        return Ok(());
    }
    let hc = manifest.hc_count;
    let width = manifest.hidden_size;
    let hcd = manifest.hc_dim();
    let expected = num_tokens
        .checked_mul(hcd)
        .ok_or_else(|| Error::InvalidShape("active LoRA batch size overflow".to_owned()))?;
    if residual_batch.len() != expected {
        return Err(Error::InvalidShape(format!(
            "apply_active_loras_at_hook expected len {expected}, got {}",
            residual_batch.len()
        )));
    }
    for (name, pair) in active_loras {
        if !target_matches_hook(parse_lora_target(name), hook) {
            continue;
        }
        if scratch.rank_buf.len() < pair.rank {
            scratch.rank_buf.resize(pair.rank, ZERO_F32);
        }
        for tok in 0..num_tokens {
            let tok_res = sub_mut(residual_batch, tok * hcd, hcd);
            let x_copy = sub_mut(&mut scratch.acc_buf, 0, hcd);
            x_copy.copy_from_slice(tok_res);
            if pair.down.in_cols == hcd && pair.up.out_rows == hcd {
                pair.apply_add_into(x_copy, &mut scratch.rank_buf, tok_res)?;
            } else if pair.down.in_cols == width && pair.up.out_rows == width {
                for c in 0..hc {
                    let off = c * width;
                    pair.apply_add_into(
                        sub(x_copy, off, width),
                        &mut scratch.rank_buf,
                        sub_mut(tok_res, off, width),
                    )?;
                }
            } else {
                return Err(Error::InvalidShape(format!(
                    "active LoRA '{name}' dims [out={}, in={}] incompatible with hc_dim={hcd} / hidden_size={width}",
                    pair.up.out_rows, pair.down.in_cols
                )));
            }
        }
    }
    Ok(())
}

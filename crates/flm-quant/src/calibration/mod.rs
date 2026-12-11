//! Activation `TapPoint`s and calibration-based 4-bit quantizers (`GPTQ` and `AWQ`, `L74.B.3`).
//!
//! Implements `docs/design/training_and_quant.md` §3.5:
//! - [`TapPoint`], [`TapKind`], and [`CalibrationTapTable`] for capturing named projections' input
//!   activations during calibration prefill while remaining completely inert (`0` extra dispatches)
//!   when no calibration taps are installed.
//! - [`GptqHessianAccumulator`] (`X^T X` accumulation + CPU reference damped Cholesky inverse) and
//!   [`quantize_gptq4`] producing [`flm_common::QuantScheme::Gptq4`] layout (`.weight`, `.scales`,
//!   `.biases`, and `.g_idx`).
//! - [`AwqScaleAccumulator`] (per-channel `mean(|X|)` accumulation) and [`quantize_awq4`] producing
//!   [`flm_common::QuantScheme::Awq4`] layout.

pub mod checkpoint;
pub mod quantizers;

use std::collections::BTreeMap;

pub use checkpoint::{
    CalibrationJobReceipt, calibrate_and_quantize_tiny_checkpoint,
    collect_imatrix_from_tiny_checkpoint, evaluate_checkpoint_kl_divergence,
    evaluate_kquant_and_iquant_imatrix_suite, quantize_tiny_checkpoint_with_imatrix,
};
pub use flm_safetensors::gguf::{ImportanceMatrix, ImportanceRow};
pub(crate) use quantizers::row_calibration_output_sq_err;
pub use quantizers::{
    i32_to_f32, quantize_awq4, quantize_gptq4, refine_discrete_affine_codes, round_clamp_i8,
    round_clamp_u8, solve_subblock_affine, solve_subblock_symmetric,
    weighted_reconstruction_sq_err,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{error::QuantError, pipeline::element_count_f64};

/// Metadata key recording the SHA-256 hex digest of the calibration token corpus (`docs/design/training_and_quant.md` §3.5).
pub const META_CALIBRATION_DIGEST: &str = "flm.calibration_digest";

/// Metadata key recording the calibration quantization method (`"gptq4"`, `"awq4"`, or `"imatrix"`).
pub const META_CALIBRATION_METHOD: &str = "flm.calibration_method";

/// Default relative diagonal damping factor `lambda / (trace(H) / d_in)` for GPTQ Cholesky factorization.
pub const DEFAULT_GPTQ_DAMPING: f32 = 0.01;

/// Number of salience exponent grid steps `alpha in [0, 1]` searched by [`quantize_awq4`].
pub const AWQ_ALPHA_GRID_STEPS: usize = 20;

/// Number of clipping ratio grid steps `gamma in [0.70, 1.00]` searched by [`quantize_awq4`].
pub const AWQ_CLIP_GRID_STEPS: usize = 10;

/// Floor applied to the mean Hessian diagonal before damping (guards all-zero calibration data).
const MIN_MEAN_HESSIAN_DIAG: f64 = 1e-6;

/// Floor applied to the caller-supplied relative damping factor.
const MIN_RELATIVE_DAMPING: f32 = 1e-4;

/// Floor applied to Cholesky pivots before taking the square root.
const MIN_CHOLESKY_PIVOT: f64 = 1e-12;

/// Floor applied to per-channel mean absolute activations (`channel_abs_means`).
pub const MIN_CHANNEL_ABS_MEAN: f32 = 1e-6;

/// Statistic accumulated by an activation [`TapPoint`] (`docs/design/training_and_quant.md` §3.5, `L137.B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TapKind {
    /// Accumulate the second-moment matrix `H = sum_t x_t x_t^T` (`[d_in, d_in]`) for GPTQ.
    GptqHessian,
    /// Accumulate the per-channel mean absolute activation `mean_t |x_{t,j}|` (`[d_in]`) for AWQ.
    AwqChannelAbsMean,
    /// Accumulate the per-input-column second moment `I_i = sum_t x_{t,i}^2` (`[d_in]`) for `.imatrix.gguf` (`L137.B.2`).
    ImatrixSecondMoment,
}

/// Named projection activation tap descriptor installed during calibration prefill (`L74.B.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TapPoint {
    /// Canonical checkpoint tensor name of the projection (e.g. `"model.layers.0.self_attn.q_proj.weight"`).
    pub projection_name: String,
    /// Graph stage name supplying the input activation vector (e.g. `"input_norm"`, `"post_attn_norm"`).
    pub stage: String,
    /// Input feature dimension `d_in` of the projection.
    pub in_features: usize,
    /// Statistic kind to accumulate (`GptqHessian` or `AwqChannelAbsMean`).
    pub kind: TapKind,
}

impl TapPoint {
    /// Construct a new [`TapPoint`] for `projection_name` at `stage`.
    #[must_use]
    pub fn new(
        projection_name: impl Into<String>,
        stage: impl Into<String>,
        in_features: usize,
        kind: TapKind,
    ) -> Self {
        Self {
            projection_name: projection_name.into(),
            stage: stage.into(),
            in_features,
            kind,
        }
    }
}

/// Typed error for an out-of-range row-major matrix access `[i][j]` in the Cholesky path.
fn matrix_bounds_error(i: usize, j: usize, d: usize) -> QuantError {
    QuantError::SliceBounds(format!(
        "matrix index [{i}][{j}] out of bounds for dimension {d}x{d}"
    ))
}

/// Row `i` of a row-major `d x d` matrix stored in `data`.
fn matrix_row(data: &[f64], d: usize, i: usize) -> Result<&[f64], QuantError> {
    let start = i.checked_mul(d);
    start
        .and_then(|start| data.get(start..start.checked_add(d)?))
        .ok_or_else(|| matrix_bounds_error(i, 0, d))
}

/// Narrow an `f64` CPU-reference value to the `f32` interface of the quantization kernels.
///
/// The rounding is the intended precision step between the `f64` accumulation path and the
/// `f32` outputs; no lossless conversion exists.
// NOLINT: f64 -> f32 narrowing is the defined precision step of the CPU reference path; there is no lossless conversion
#[expect(
    clippy::cast_possible_truncation,
    reason = "f64 -> f32 narrowing is the defined precision step of the CPU reference path; there is no lossless conversion"
)]
const fn narrow_f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// Sample count as `f64` with the `>= 1` floor used to normalize accumulated statistics.
fn sample_count_denominator(sample_count: usize) -> Result<f64, QuantError> {
    element_count_f64(sample_count.max(1))
}

/// Row-major square `f64` matrix used by the CPU reference Cholesky path.
struct SquareMatrix {
    d: usize,
    data: Vec<f64>,
}

impl SquareMatrix {
    fn zeros(d: usize) -> Self {
        Self {
            d,
            data: vec![0.0_f64; d.saturating_mul(d)],
        }
    }

    fn row(&self, i: usize) -> Result<&[f64], QuantError> {
        matrix_row(&self.data, self.d, i)
    }

    fn row_mut(&mut self, i: usize) -> Result<&mut [f64], QuantError> {
        let d = self.d;
        let start = i.checked_mul(d);
        start
            .and_then(|start| self.data.get_mut(start..start.checked_add(d)?))
            .ok_or_else(|| matrix_bounds_error(i, 0, d))
    }

    /// Element `[i][j]`.
    fn get(&self, i: usize, j: usize) -> Result<f64, QuantError> {
        self.row(i)?
            .get(j)
            .copied()
            .ok_or_else(|| matrix_bounds_error(i, j, self.d))
    }

    /// Elements `[k][col]` for `k >= first_row`, walking down column `col`.
    fn column_from(&self, col: usize, first_row: usize) -> impl Iterator<Item = &f64> {
        self.data
            .iter()
            .skip(first_row.saturating_mul(self.d).saturating_add(col))
            .step_by(self.d.max(1))
    }
}

/// Lower Cholesky factor `L` with `L * L^T = h`; pivots are floored at [`MIN_CHOLESKY_PIVOT`].
fn cholesky_lower(h: &SquareMatrix) -> Result<SquareMatrix, QuantError> {
    let d = h.d;
    let mut l_mat = SquareMatrix::zeros(d);
    let mut diag: Vec<f64> = Vec::with_capacity(d);
    for (i, h_row) in h.data.chunks_exact(d).enumerate() {
        let mut row_vals: Vec<f64> = Vec::with_capacity(i + 1);
        for (&h_ij, (row_j, &l_jj)) in h_row
            .iter()
            .zip(l_mat.data.chunks_exact(d).zip(diag.iter()))
        {
            let sum = row_vals
                .iter()
                .zip(row_j)
                .fold(h_ij, |acc, (&a, &b)| acc - a * b);
            row_vals.push(sum / l_jj);
        }
        let h_ii = *h_row.get(i).ok_or_else(|| matrix_bounds_error(i, i, d))?;
        let sum = row_vals.iter().fold(h_ii, |acc, &a| acc - a * a);
        let l_ii = sum.max(MIN_CHOLESKY_PIVOT).sqrt();
        row_vals.push(l_ii);
        diag.push(l_ii);
        for (dst, &v) in l_mat.row_mut(i)?.iter_mut().zip(&row_vals) {
            *dst = v;
        }
    }
    Ok(l_mat)
}

/// Inverse of a lower-triangular matrix by forward substitution, one column at a time.
fn invert_lower_triangular(l_mat: &SquareMatrix) -> Result<SquareMatrix, QuantError> {
    let d = l_mat.d;
    let mut l_inv = SquareMatrix::zeros(d);
    for i in 0..d {
        let l_ii = l_mat.get(i, i)?;
        let mut col_vals: Vec<f64> = Vec::with_capacity(d - i);
        col_vals.push(1.0 / l_ii);
        for (j, l_row_j) in l_mat.data.chunks_exact(d).enumerate().skip(i + 1) {
            let sum = l_row_j
                .iter()
                .skip(i)
                .zip(&col_vals)
                .fold(0.0_f64, |acc, (&a, &b)| acc - a * b);
            let l_jj = *l_row_j.get(j).ok_or_else(|| matrix_bounds_error(j, j, d))?;
            col_vals.push(sum / l_jj);
        }
        for (dst, &v) in l_inv
            .data
            .iter_mut()
            .skip(i * d + i)
            .step_by(d)
            .zip(&col_vals)
        {
            *dst = v;
        }
    }
    Ok(l_inv)
}

/// `L^{-T} L^{-1}` (the inverse Hessian) from the inverse lower factor, exploiting that column `i`
/// of `l_inv` is zero above row `i`.
fn inverse_from_lower_inverse(l_inv: &SquareMatrix) -> Result<SquareMatrix, QuantError> {
    let d = l_inv.d;
    let mut h_inv = SquareMatrix::zeros(d);
    for i in 0..d {
        let sums: Vec<f64> = (i..d)
            .map(|j| {
                l_inv
                    .column_from(i, j)
                    .zip(l_inv.column_from(j, j))
                    .fold(0.0_f64, |acc, (&a, &b)| acc + a * b)
            })
            .collect();
        for (dst, &v) in h_inv.row_mut(i)?.iter_mut().skip(i).zip(&sums) {
            *dst = v;
        }
        for (dst, &v) in h_inv.data.iter_mut().skip(i * d + i).step_by(d).zip(&sums) {
            *dst = v;
        }
    }
    Ok(h_inv)
}

/// Upper Cholesky factor `U` with `U^T * U = h`; pivots are floored at [`MIN_CHOLESKY_PIVOT`].
fn cholesky_upper(h: &SquareMatrix) -> Result<SquareMatrix, QuantError> {
    let d = h.d;
    let mut u_upper = SquareMatrix::zeros(d);
    for (i, h_row) in h.data.chunks_exact(d).enumerate() {
        let mut row_vals: Vec<f64> = Vec::with_capacity(d - i);
        let mut u_ii = 0.0_f64;
        for (j, &h_ij) in h_row.iter().enumerate().skip(i) {
            let sum = u_upper
                .column_from(i, 0)
                .zip(u_upper.column_from(j, 0))
                .take(i)
                .fold(h_ij, |acc, (&a, &b)| acc - a * b);
            if j == i {
                u_ii = sum.max(MIN_CHOLESKY_PIVOT).sqrt();
                row_vals.push(u_ii);
            } else {
                row_vals.push(sum / u_ii);
            }
        }
        for (dst, &v) in u_upper.row_mut(i)?.iter_mut().skip(i).zip(&row_vals) {
            *dst = v;
        }
    }
    Ok(u_upper)
}

/// Second-moment accumulator `H = X^T X` and CPU Cholesky solver for GPTQ (`docs/design/training_and_quant.md` §3.5).
#[derive(Debug, Clone)]
pub struct GptqHessianAccumulator {
    /// Feature dimension `d_in`.
    pub in_features: usize,
    /// Number of token activation vectors accumulated.
    pub sample_count: usize,
    /// Row-major accumulated matrix `sum_t x_t x_t^T` (`[in_features * in_features]`).
    pub xtx: Vec<f64>,
    /// Flat row-major calibration activation samples `[sample_count, in_features]`.
    pub samples: Vec<f32>,
}

impl GptqHessianAccumulator {
    /// Create a zero-initialized Hessian accumulator of dimension `in_features`.
    #[must_use]
    pub fn new(in_features: usize) -> Self {
        Self {
            in_features,
            sample_count: 0,
            xtx: vec![0.0_f64; in_features.saturating_mul(in_features)],
            samples: Vec::new(),
        }
    }

    /// Accumulate a single token activation row `x` (`[d_in]`) into `X^T X`.
    ///
    /// # Errors
    /// Returns [`QuantError::DimensionMismatch`] if `x.len != self.in_features`.
    pub fn accumulate_row(&mut self, x: &[f32]) -> Result<(), QuantError> {
        if x.len() != self.in_features {
            return Err(QuantError::DimensionMismatch(format!(
                "GPTQ tap expected activation len {}, got {}",
                self.in_features,
                x.len()
            )));
        }
        let d = self.in_features;
        for (xtx_row, &xi) in self.xtx.chunks_exact_mut(d).zip(x) {
            let xi = f64::from(xi);
            for (acc, &xj) in xtx_row.iter_mut().zip(x) {
                *acc += xi * f64::from(xj);
            }
        }
        self.samples.extend_from_slice(x);
        self.sample_count += 1;
        Ok(())
    }

    /// Accumulate a batch of token activations `[num_tokens, in_features]`.
    ///
    /// # Errors
    /// Returns [`QuantError::DimensionMismatch`] if `x_batch.len` is not a multiple of `in_features`.
    pub fn accumulate_batch(&mut self, x_batch: &[f32]) -> Result<(), QuantError> {
        if self.in_features == 0 || !x_batch.len().is_multiple_of(self.in_features) {
            return Err(QuantError::DimensionMismatch(format!(
                "GPTQ batch len {} is not divisible by in_features {}",
                x_batch.len(),
                self.in_features
            )));
        }
        for row in x_batch.chunks_exact(self.in_features) {
            self.accumulate_row(row)?;
        }
        Ok(())
    }

    /// Compute the upper-triangular Cholesky factor `U` of `H^-1 = (X^T X / N + lambda I)^-1`
    /// such that `H^-1 = U^T U` on the CPU reference path (`docs/design/training_and_quant.md` §3.5).
    ///
    /// # Errors
    /// Returns [`QuantError`] if `d_in == 0`, `perm` has the wrong length, or `perm` holds an
    /// index outside `0..d_in`.
    pub fn cholesky_upper_inverse_permuted(
        &self,
        relative_damping: f32,
        perm: &[usize],
    ) -> Result<Vec<f32>, QuantError> {
        let d = self.in_features;
        if d == 0 || perm.len() != d {
            return Err(QuantError::DimensionMismatch(format!(
                "invalid dimension {d} or permutation length {}",
                perm.len()
            )));
        }
        let h = self.damped_permuted_hessian(relative_damping, perm)?;
        let l_lower = cholesky_lower(&h)?;
        let l_inv = invert_lower_triangular(&l_lower)?;
        let h_inv = inverse_from_lower_inverse(&l_inv)?;
        let u_upper = cholesky_upper(&h_inv)?;
        Ok(u_upper.data.into_iter().map(narrow_f64_to_f32).collect())
    }

    /// `H = P (X^T X / N) P^T + lambda I` for the column permutation `perm`, with the damping
    /// `lambda = max(relative_damping, MIN_RELATIVE_DAMPING) * max(mean diag, MIN_MEAN_HESSIAN_DIAG)`.
    fn damped_permuted_hessian(
        &self,
        relative_damping: f32,
        perm: &[usize],
    ) -> Result<SquareMatrix, QuantError> {
        let d = self.in_features;
        let n = sample_count_denominator(self.sample_count)?;
        let mut h = SquareMatrix::zeros(d);
        let mut trace = 0.0_f64;
        for (h_row, &pi) in h.data.chunks_exact_mut(d).zip(perm) {
            let xtx_row = matrix_row(&self.xtx, d, pi)?;
            trace += *xtx_row
                .get(pi)
                .ok_or_else(|| matrix_bounds_error(pi, pi, d))?
                / n;
            for (h_val, &pj) in h_row.iter_mut().zip(perm) {
                *h_val = *xtx_row
                    .get(pj)
                    .ok_or_else(|| matrix_bounds_error(pi, pj, d))?
                    / n;
            }
        }
        let mean_diag = (trace / element_count_f64(d)?).max(MIN_MEAN_HESSIAN_DIAG);
        let damp = f64::from(relative_damping.max(MIN_RELATIVE_DAMPING)) * mean_diag;
        for diag in h.data.iter_mut().step_by(d + 1) {
            *diag += damp;
        }
        Ok(h)
    }
}

/// Per-channel activation magnitude accumulator `mean_t |x_{t,j}|` for AWQ (`docs/design/training_and_quant.md` §3.5).
#[derive(Debug, Clone)]
pub struct AwqScaleAccumulator {
    /// Feature dimension `d_in`.
    pub in_features: usize,
    /// Number of token activation vectors accumulated.
    pub sample_count: usize,
    /// Per-channel sum of absolute values `sum_t |x_{t,j}|`.
    pub abs_sum: Vec<f64>,
    /// Flat row-major calibration activation samples `[sample_count, in_features]`.
    pub samples: Vec<f32>,
}

impl AwqScaleAccumulator {
    /// Create a zero-initialized AWQ scale accumulator of dimension `in_features`.
    #[must_use]
    pub fn new(in_features: usize) -> Self {
        Self {
            in_features,
            sample_count: 0,
            abs_sum: vec![0.0_f64; in_features],
            samples: Vec::new(),
        }
    }

    /// Accumulate a single token activation vector `x` (`[d_in]`).
    ///
    /// # Errors
    /// Returns [`QuantError::DimensionMismatch`] if `x.len != self.in_features`.
    pub fn accumulate_row(&mut self, x: &[f32]) -> Result<(), QuantError> {
        if x.len() != self.in_features {
            return Err(QuantError::DimensionMismatch(format!(
                "AWQ tap expected activation len {}, got {}",
                self.in_features,
                x.len()
            )));
        }
        for (acc, &v) in self.abs_sum.iter_mut().zip(x) {
            *acc += f64::from(v.abs());
        }
        self.samples.extend_from_slice(x);
        self.sample_count += 1;
        Ok(())
    }

    /// Accumulate a batch of token activations `[num_tokens, in_features]`.
    ///
    /// # Errors
    /// Returns [`QuantError::DimensionMismatch`] if `x_batch.len` is not divisible by `in_features`.
    pub fn accumulate_batch(&mut self, x_batch: &[f32]) -> Result<(), QuantError> {
        if self.in_features == 0 || !x_batch.len().is_multiple_of(self.in_features) {
            return Err(QuantError::DimensionMismatch(format!(
                "AWQ batch len {} is not divisible by in_features {}",
                x_batch.len(),
                self.in_features
            )));
        }
        for row in x_batch.chunks_exact(self.in_features) {
            self.accumulate_row(row)?;
        }
        Ok(())
    }

    /// Return the per-channel mean absolute activation `mean_t |x_{t,j}|`, floored at
    /// [`MIN_CHANNEL_ABS_MEAN`].
    ///
    /// # Errors
    /// Returns [`QuantError::CastError`] if `sample_count` cannot be represented exactly as `f64`.
    pub fn channel_abs_means(&self) -> Result<Vec<f32>, QuantError> {
        let denom = sample_count_denominator(self.sample_count)?;
        Ok(self
            .abs_sum
            .iter()
            .map(|&s| narrow_f64_to_f32(s / denom).max(MIN_CHANNEL_ABS_MEAN))
            .collect())
    }
}

/// Per-input-column second-moment accumulator (`I_i = sum_t x_{t,i}^2`) for `.imatrix.gguf` calibration (`L137.B.2`).
#[derive(Debug, Clone)]
pub struct ImportanceAccumulator {
    /// Input feature dimension `d_in`.
    pub in_features: usize,
    /// Number of token rows accumulated.
    pub sample_count: usize,
    /// Accumulated second moments `sum_t x_{t,i}^2` (`[in_features]`).
    pub second_moments: Vec<f64>,
}

impl ImportanceAccumulator {
    /// Construct a zeroed [`Self`] for `in_features` columns (`L137.B.2`).
    #[must_use]
    pub fn new(in_features: usize) -> Self {
        Self {
            in_features,
            sample_count: 0,
            second_moments: vec![0.0_f64; in_features],
        }
    }

    /// Accumulate a single token activation vector `x` (`[in_features]`, `L137.B.2`).
    ///
    /// # Errors
    /// Returns [`QuantError::DimensionMismatch`] if `x.len() != self.in_features`.
    pub fn accumulate_row(&mut self, x: &[f32]) -> Result<(), QuantError> {
        if x.len() != self.in_features {
            return Err(QuantError::DimensionMismatch(format!(
                "Imatrix activation row len {} != in_features {}",
                x.len(),
                self.in_features
            )));
        }
        for (slot, &val) in self.second_moments.iter_mut().zip(x.iter()) {
            let v = f64::from(val);
            *slot += v * v;
        }
        self.sample_count += 1;
        Ok(())
    }

    /// Export this accumulator as an [`ImportanceRow`] (`L137.B.2`).
    ///
    /// # Errors
    /// Returns [`QuantError`] if the row is empty or count conversion fails.
    pub fn to_importance_row(&self, chunk_size: u32) -> Result<ImportanceRow, QuantError> {
        let values: Vec<f32> = self
            .second_moments
            .iter()
            .map(|&s| narrow_f64_to_f32(s).max(MIN_CHANNEL_ABS_MEAN))
            .collect();
        let samples_u32 = u32::try_from(self.sample_count.max(1))
            .map_err(|e| QuantError::CastError(format!("imatrix sample_count overflow: {e}")))?;
        let chunk_count = samples_u32.div_ceil(chunk_size.max(1)).max(1);
        ImportanceRow::new(values, chunk_count).map_err(|e| QuantError::Io(e.to_string()))
    }
}

/// Table of installed activation [`TapPoint`]s and their accumulators for a calibration run (`L74.B.3`, `L137.B.2`).
#[derive(Debug, Clone)]
pub struct CalibrationTapTable {
    /// Installed tap point descriptors keyed by `projection_name`.
    pub taps: BTreeMap<String, TapPoint>,
    /// GPTQ second-moment accumulators keyed by `projection_name`.
    pub gptq_accumulators: BTreeMap<String, GptqHessianAccumulator>,
    /// AWQ channel-scale accumulators keyed by `projection_name`.
    pub awq_accumulators: BTreeMap<String, AwqScaleAccumulator>,
    /// `.imatrix.gguf` diagonal second-moment accumulators keyed by `projection_name`.
    pub imatrix_accumulators: BTreeMap<String, ImportanceAccumulator>,
    /// Token IDs in the calibration corpus.
    pub calibration_tokens: Vec<u32>,
    /// SHA-256 hex digest of `calibration_tokens` (`META_CALIBRATION_DIGEST`).
    pub calibration_digest: String,
    /// Total number of tap accumulation dispatches executed.
    pub tap_dispatch_count: usize,
}

impl CalibrationTapTable {
    /// Construct a [`CalibrationTapTable`] for `calibration_tokens` and compute its SHA-256 digest.
    #[must_use]
    pub fn new_for_corpus(calibration_tokens: &[u32]) -> Self {
        let mut hasher = Sha256::new();
        for &tok in calibration_tokens {
            hasher.update(tok.to_le_bytes());
        }
        let digest = hex::encode(hasher.finalize());
        Self {
            taps: BTreeMap::new(),
            gptq_accumulators: BTreeMap::new(),
            awq_accumulators: BTreeMap::new(),
            imatrix_accumulators: BTreeMap::new(),
            calibration_tokens: calibration_tokens.to_vec(),
            calibration_digest: digest,
            tap_dispatch_count: 0,
        }
    }

    /// Install a [`TapPoint`] for a named projection.
    pub fn install_tap(&mut self, point: TapPoint) {
        let name = point.projection_name.clone();
        let in_f = point.in_features;
        match point.kind {
            TapKind::GptqHessian => {
                self.gptq_accumulators
                    .insert(name.clone(), GptqHessianAccumulator::new(in_f));
            }
            TapKind::AwqChannelAbsMean => {
                self.awq_accumulators
                    .insert(name.clone(), AwqScaleAccumulator::new(in_f));
            }
            TapKind::ImatrixSecondMoment => {
                self.imatrix_accumulators
                    .insert(name.clone(), ImportanceAccumulator::new(in_f));
            }
        }
        self.taps.insert(name, point);
    }

    /// Record an input activation vector `x` for `projection_name` if a [`TapPoint`] is installed.
    ///
    /// Returns `Ok(true)` if a tap was active and updated, or `Ok(false)` (`0` extra dispatches) if inert.
    ///
    /// # Errors
    /// Returns [`QuantError`] if `x.len` mismatches the installed [`TapPoint::in_features`].
    pub fn record_activation(
        &mut self,
        projection_name: &str,
        x: &[f32],
    ) -> Result<bool, QuantError> {
        let Some(point) = self.taps.get(projection_name) else {
            return Ok(false);
        };
        match point.kind {
            TapKind::GptqHessian => {
                if let Some(acc) = self.gptq_accumulators.get_mut(projection_name) {
                    acc.accumulate_row(x)?;
                    self.tap_dispatch_count += 1;
                    return Ok(true);
                }
            }
            TapKind::AwqChannelAbsMean => {
                if let Some(acc) = self.awq_accumulators.get_mut(projection_name) {
                    acc.accumulate_row(x)?;
                    self.tap_dispatch_count += 1;
                    return Ok(true);
                }
            }
            TapKind::ImatrixSecondMoment => {
                if let Some(acc) = self.imatrix_accumulators.get_mut(projection_name) {
                    acc.accumulate_row(x)?;
                    self.tap_dispatch_count += 1;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Record a stage activation `x` for all installed [`TapPoint`]s listening to `stage`.
    ///
    /// Returns the number of tap dispatches executed (`0` if no taps listen to `stage`).
    ///
    /// # Errors
    /// Returns [`QuantError`] if any active tap encounters a dimension mismatch.
    pub fn record_stage_activation(&mut self, stage: &str, x: &[f32]) -> Result<usize, QuantError> {
        let matching_names: Vec<String> = self
            .taps
            .values()
            .filter(|tp| tp.stage == stage)
            .map(|tp| tp.projection_name.clone())
            .collect();
        let mut count = 0_usize;
        for name in matching_names {
            if self.record_activation(&name, x)? {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Borrow the [`GptqHessianAccumulator`] for `projection_name`, if installed.
    #[must_use]
    pub fn gptq_accumulator(&self, projection_name: &str) -> Option<&GptqHessianAccumulator> {
        self.gptq_accumulators.get(projection_name)
    }

    /// Borrow the [`AwqScaleAccumulator`] for `projection_name`, if installed.
    #[must_use]
    pub fn awq_accumulator(&self, projection_name: &str) -> Option<&AwqScaleAccumulator> {
        self.awq_accumulators.get(projection_name)
    }

    /// Borrow the [`ImportanceAccumulator`] for `projection_name`, if installed (`L137.B.2`).
    #[must_use]
    pub fn imatrix_accumulator(&self, projection_name: &str) -> Option<&ImportanceAccumulator> {
        self.imatrix_accumulators.get(projection_name)
    }

    /// Export all accumulated [`ImportanceAccumulator`] entries into an [`ImportanceMatrix`] (`L137.B.2`).
    ///
    /// # Errors
    /// Returns [`QuantError`] if no imatrix taps were accumulated or conversion fails.
    pub fn to_importance_matrix(
        &self,
        datasets: Vec<String>,
        chunk_size: u32,
    ) -> Result<ImportanceMatrix, QuantError> {
        let mut entries = BTreeMap::new();
        let mut max_chunks = 1u32;
        for (name, acc) in &self.imatrix_accumulators {
            let row = acc.to_importance_row(chunk_size)?;
            max_chunks = max_chunks.max(row.chunk_count);
            entries.insert(name.clone(), row);
        }
        Ok(ImportanceMatrix::new(
            entries,
            datasets,
            max_chunks,
            chunk_size.max(1),
        ))
    }
}

/// Output of [`quantize_gptq4`], matching [`flm_common::QuantScheme::Gptq4`] (`L74.B.3`).
#[derive(Debug, Clone)]
pub struct GptqQuantized4 {
    /// Packed 4-bit nibbles (`[out_features, in_features / 8]`, `DType::U32`).
    pub w_q: Vec<u32>,
    /// Group scales in `f32` (`[out_features, in_features / group_size]`).
    pub scales: Vec<f32>,
    /// Group biases in `f32` (`[out_features, in_features / group_size]`).
    pub biases: Vec<f32>,
    /// Group scales encoded as `BF16` (`u16` bits).
    pub scales_bf16: Vec<u16>,
    /// Group biases encoded as `BF16` (`u16` bits).
    pub biases_bf16: Vec<u16>,
    /// Group scales encoded as `F16` (`u16` bits, used by `BundleView` `Gptq4` dequant).
    pub scales_f16: Vec<u16>,
    /// Group biases encoded as `F16` (`u16` bits, used by `BundleView` `Gptq4` dequant).
    pub biases_f16: Vec<u16>,
    /// Group assignment per input column (`[in_features]`, `DType::I32`).
    pub g_idx: Vec<i32>,
    /// Number of output rows.
    pub out_features: usize,
    /// Number of input columns.
    pub in_features: usize,
    /// Quantization group size.
    pub group_size: usize,
    /// Whether activation-order (`act_order`) group assignment is active.
    pub act_order: bool,
}

impl GptqQuantized4 {
    /// Serialize into `(weight_bytes, scales_f16_bytes, biases_f16_bytes, g_idx_bytes)` for [`flm_common::BundleView`] + [`crate::dequant_row`].
    #[must_use]
    pub fn to_bundle_parts_f16(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let w_bytes = self.w_q.iter().flat_map(|w| w.to_le_bytes()).collect();
        let s_bytes = self
            .scales_f16
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let b_bytes = self
            .biases_f16
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();
        let g_bytes = self.g_idx.iter().flat_map(|g| g.to_le_bytes()).collect();
        (w_bytes, s_bytes, b_bytes, g_bytes)
    }
}

/// Output of [`quantize_awq4`], matching [`flm_common::QuantScheme::Awq4`] (`L74.B.3`).
#[derive(Debug, Clone)]
pub struct AwqQuantized4 {
    /// Packed 4-bit nibbles (`[out_features, in_features / 8]`, `DType::U32`).
    pub w_q: Vec<u32>,
    /// Group scales in `f32` (`[out_features, in_features / group_size]`).
    pub scales: Vec<f32>,
    /// Group biases in `f32` (`[out_features, in_features / group_size]`).
    pub biases: Vec<f32>,
    /// Group scales encoded as `BF16` (`u16` bits).
    pub scales_bf16: Vec<u16>,
    /// Group biases encoded as `BF16` (`u16` bits).
    pub biases_bf16: Vec<u16>,
    /// Per-channel salience scales searched from activation statistics (`[in_features]`).
    pub channel_scales: Vec<f32>,
    /// Number of output rows.
    pub out_features: usize,
    /// Number of input columns.
    pub in_features: usize,
    /// Quantization group size.
    pub group_size: usize,
}

impl AwqQuantized4 {
    /// Serialize into `(weight_bytes, scales_bf16_bytes, biases_bf16_bytes)` for [`flm_common::BundleView`] + [`crate::dequant_row`].
    #[must_use]
    pub fn to_bundle_parts_bf16(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let w_bytes = self.w_q.iter().flat_map(|w| w.to_le_bytes()).collect();
        let s_bytes = self
            .scales_bf16
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let b_bytes = self
            .biases_bf16
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();
        (w_bytes, s_bytes, b_bytes)
    }
}

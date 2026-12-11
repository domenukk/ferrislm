//! Calibration-based 4-bit quantizers: GPTQ row search with OBQ error feedback and AWQ
//! salience / clipping grid search (`docs/design/training_and_quant.md` §3.5, `L74.B.3`).

use super::{
    AWQ_ALPHA_GRID_STEPS, AWQ_CLIP_GRID_STEPS, AwqQuantized4, AwqScaleAccumulator,
    GptqHessianAccumulator, GptqQuantized4,
};
use crate::{
    convert::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits},
    dequant::dequant_affine_row,
    error::QuantError,
    format::{NIBBLES_PER_U32, num_groups, pack_nibbles, packed_row_words},
    quantize::{
        Estimator, INV_MAX_NIBBLE_F32, MAX_NIBBLE_F32, estimate_group_scale_bias, quantize_affine4,
        quantize_element_nibble,
    },
};

/// Clipping ratio decrement per AWQ grid step (`gamma = 1 - step * 0.03`).
const AWQ_CLIP_GRID_STEP_SIZE: f32 = 0.03;

/// Floor applied to the `f32` diagonal of the inverse-Hessian factor during GPTQ error feedback.
const MIN_GPTQ_FEEDBACK_PIVOT: f32 = 1e-12;

/// Floor applied to AWQ per-channel salience scales (`sqrt(mean |x|)`).
const MIN_AWQ_CHANNEL_SCALE: f32 = 1e-4;

/// Floor applied to AWQ salience importances and their normalizing sum.
const MIN_AWQ_IMPORTANCE: f32 = 1e-6;

/// Error-feedback gains tried by the GPTQ row search (`1.0` = full OBQ feedback, `0.0` = none).
const GPTQ_FEEDBACK_GAINS: [f32; 5] = [1.0, 0.75, 0.5, 0.25, 0.0];

/// Number of range-shrink steps tried by the GPTQ row search (`shrink = 1 - step * 0.025`).
const GPTQ_SHRINK_STEPS: u8 = 8;

/// Range shrink per GPTQ grid step.
const GPTQ_SHRINK_STEP_SIZE: f32 = 0.025;

/// Midpoint of the 4-bit code range (`MAX_NIBBLE_F32 / 2`).
const NIBBLE_MIDPOINT_F32: f32 = MAX_NIBBLE_F32 / 2.0;

/// Squared calibration output error of a candidate row against `orig_row` under `samples`
/// (`[sample_count, in_features]`), or the plain squared weight error when no samples exist.
pub(crate) fn row_calibration_output_sq_err(
    orig_row: &[f32],
    cand_row: &[f32],
    samples: &[f32],
    in_features: usize,
) -> f64 {
    if samples.is_empty() {
        return orig_row
            .iter()
            .zip(cand_row.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum();
    }
    let mut total = 0.0_f64;
    for x in samples.chunks_exact(in_features) {
        let dot_diff = orig_row
            .iter()
            .zip(cand_row)
            .zip(x)
            .fold(0.0_f64, |acc, ((&a, &b), &xj)| {
                acc + (f64::from(a) - f64::from(b)) * f64::from(xj)
            });
        total += dot_diff * dot_diff;
    }
    total
}

/// Validate the common `[out_features, in_features]` / `group_size` contract of both calibrated
/// quantizers and return the number of groups per row.
fn validate_grouped_matrix(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> Result<usize, QuantError> {
    let groups_per_row = num_groups(in_features, group_size)?;
    if !in_features.is_multiple_of(NIBBLES_PER_U32) {
        return Err(QuantError::DimensionMismatch(format!(
            "in_features ({in_features}) must be a multiple of {NIBBLES_PER_U32}"
        )));
    }
    if !in_features.is_multiple_of(group_size) {
        return Err(QuantError::DimensionMismatch(format!(
            "in_features ({in_features}) must be a multiple of group_size ({group_size})"
        )));
    }
    if weights.len() != out_features.saturating_mul(in_features) {
        return Err(QuantError::DimensionMismatch(format!(
            "weights.len() ({}) != out_features * in_features ({})",
            weights.len(),
            out_features.saturating_mul(in_features)
        )));
    }
    Ok(groups_per_row)
}

/// Round `value` through `F16` (the on-disk precision of GPTQ group parameters).
fn round_through_f16(value: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(value))
}

/// Round `value` through `BF16` (the on-disk precision of AWQ group parameters).
fn round_through_bf16(value: f32) -> f32 {
    bf16_bits_to_f32(f32_to_bf16_bits(value))
}

/// Pack a row of 4-bit codes into `u32` words (`NIBBLES_PER_U32` codes per word).
fn pack_nibble_row(nibbles: &[u8]) -> Vec<u32> {
    nibbles
        .as_chunks::<NIBBLES_PER_U32>()
        .0
        .iter()
        .map(|&arr| pack_nibbles(arr))
        .collect()
}

/// `step / steps` as an exact `f32` grid fraction (both operands are small grid counts).
fn grid_fraction(step: usize, steps: usize) -> Result<f32, QuantError> {
    let to_f32 = |v: usize| {
        u16::try_from(v)
            .map(f32::from)
            .map_err(|err| QuantError::CastError(format!("grid step {v} does not fit u16: {err}")))
    };
    Ok(to_f32(step)? / to_f32(steps)?)
}

/// Packed codes and `f32` group parameters of one quantized row.
struct QuantizedRow {
    w_q: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

/// Row-major packed words and `f32` group parameters of a whole quantized matrix.
struct QuantizedRows {
    w_q: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

impl QuantizedRows {
    fn with_capacity(out_features: usize, words_per_row: usize, groups_per_row: usize) -> Self {
        Self {
            w_q: Vec::with_capacity(out_features.saturating_mul(words_per_row)),
            scales: Vec::with_capacity(out_features.saturating_mul(groups_per_row)),
            biases: Vec::with_capacity(out_features.saturating_mul(groups_per_row)),
        }
    }

    fn push_row(&mut self, row: &QuantizedRow) {
        self.w_q.extend_from_slice(&row.w_q);
        self.scales.extend_from_slice(&row.scales);
        self.biases.extend_from_slice(&row.biases);
    }

    fn scales_bf16(&self) -> Vec<u16> {
        self.scales.iter().map(|&s| f32_to_bf16_bits(s)).collect()
    }

    fn biases_bf16(&self) -> Vec<u16> {
        self.biases.iter().map(|&b| f32_to_bf16_bits(b)).collect()
    }

    fn scales_f16(&self) -> Vec<u16> {
        self.scales.iter().map(|&s| f32_to_f16_bits(s)).collect()
    }

    fn biases_f16(&self) -> Vec<u16> {
        self.biases.iter().map(|&b| f32_to_f16_bits(b)).collect()
    }
}

/// Per-matrix GPTQ search context shared by every output row.
struct GptqRowContext<'a> {
    in_features: usize,
    group_size: usize,
    groups_per_row: usize,
    /// Upper Cholesky factor `U` of the damped inverse Hessian (`[in_features * in_features]`).
    u_upper: &'a [f32],
    /// Calibration activation samples `[sample_count, in_features]`.
    samples: &'a [f32],
}

/// One GPTQ candidate row before packing: codes, group parameters, and the dequantized row.
struct GptqRowCandidate {
    nibbles: Vec<u8>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    deq: Vec<f32>,
}

/// RTN baseline of one row with `F16`-rounded group parameters and its calibration error.
fn gptq_rtn_baseline(
    orig_row: &[f32],
    ctx: &GptqRowContext<'_>,
) -> Result<(QuantizedRow, f64), QuantError> {
    let rtn_q = quantize_affine4(
        orig_row,
        1,
        ctx.in_features,
        ctx.group_size,
        Estimator::RoundToNearest,
    )?;
    let scales: Vec<f32> = rtn_q.scales.iter().map(|&s| round_through_f16(s)).collect();
    let biases: Vec<f32> = rtn_q.biases.iter().map(|&b| round_through_f16(b)).collect();
    let mut deq = vec![0.0_f32; ctx.in_features];
    dequant_affine_row(
        &rtn_q.w_q,
        &scales,
        &biases,
        ctx.in_features,
        ctx.group_size,
        &mut deq,
    );
    let err = row_calibration_output_sq_err(orig_row, &deq, ctx.samples, ctx.in_features);
    Ok((
        QuantizedRow {
            w_q: rtn_q.w_q,
            scales,
            biases,
        },
        err,
    ))
}

/// One GPTQ candidate: group-wise range shrink `shrink` with OBQ error feedback scaled by
/// `feedback_gain` through the inverse-Hessian factor `U`.
fn gptq_row_candidate(
    orig_row: &[f32],
    ctx: &GptqRowContext<'_>,
    shrink: f32,
    feedback_gain: f32,
) -> Result<GptqRowCandidate, QuantError> {
    let in_f = ctx.in_features;
    let mut work_row = orig_row.to_vec();
    let mut nibbles = vec![0_u8; in_f];
    let mut scales = Vec::with_capacity(ctx.groups_per_row);
    let mut biases = Vec::with_capacity(ctx.groups_per_row);
    let mut deq = vec![0.0_f32; in_f];

    for g in 0..ctx.groups_per_row {
        let col_start = g * ctx.group_size;
        let col_end = col_start + ctx.group_size;
        let group_bounds = || {
            QuantError::SliceBounds(format!(
                "GPTQ group {g} columns {col_start}..{col_end} exceed in_features {in_f}"
            ))
        };
        let grp_slice = work_row.get(col_start..col_end).ok_or_else(group_bounds)?;
        let (raw_s, raw_b) = estimate_group_scale_bias(grp_slice, Estimator::RoundToNearest);
        let mid = raw_b + NIBBLE_MIDPOINT_F32 * raw_s;
        let half = NIBBLE_MIDPOINT_F32 * raw_s * shrink;
        let adj_b = mid - half;
        let adj_s = (2.0 * half) * INV_MAX_NIBBLE_F32;
        let s_f16 = round_through_f16(adj_s);
        let b_f16 = round_through_f16(adj_b);
        scales.push(s_f16);
        biases.push(b_f16);

        for j in col_start..col_end {
            let (w_j, later_cols) = work_row
                .get_mut(j..)
                .and_then(<[f32]>::split_first_mut)
                .ok_or_else(group_bounds)?;
            let q = quantize_element_nibble(*w_j, s_f16, b_f16);
            let w_hat = s_f16 * f32::from(q) + b_f16;
            *nibbles.get_mut(j).ok_or_else(group_bounds)? = q;
            *deq.get_mut(j).ok_or_else(group_bounds)? = w_hat;
            let (u_jj, u_later) = ctx
                .u_upper
                .get(j * in_f + j..(j + 1) * in_f)
                .and_then(<[f32]>::split_first)
                .ok_or_else(|| {
                    QuantError::SliceBounds(format!(
                        "GPTQ inverse-Hessian factor row {j} exceeds {in_f}x{in_f}"
                    ))
                })?;
            let err_j = ((*w_j - w_hat) / u_jj.max(MIN_GPTQ_FEEDBACK_PIVOT)) * feedback_gain;
            for (w_k, &u_jk) in later_cols.iter_mut().zip(u_later) {
                *w_k -= err_j * u_jk;
            }
        }
    }
    Ok(GptqRowCandidate {
        nibbles,
        scales,
        biases,
        deq,
    })
}

/// Quantize one row: RTN baseline plus a grid over feedback gains and range shrinks, keeping the
/// candidate with the lowest calibration output error.
fn gptq_quantize_row(
    orig_row: &[f32],
    ctx: &GptqRowContext<'_>,
) -> Result<QuantizedRow, QuantError> {
    let (mut best, mut best_err) = gptq_rtn_baseline(orig_row, ctx)?;
    for &feedback_gain in &GPTQ_FEEDBACK_GAINS {
        for shrink_step in 0..=GPTQ_SHRINK_STEPS {
            let shrink = 1.0_f32 - f32::from(shrink_step) * GPTQ_SHRINK_STEP_SIZE;
            let cand = gptq_row_candidate(orig_row, ctx, shrink, feedback_gain)?;
            let cand_err =
                row_calibration_output_sq_err(orig_row, &cand.deq, ctx.samples, ctx.in_features);
            if cand_err < best_err {
                best_err = cand_err;
                best = QuantizedRow {
                    w_q: pack_nibble_row(&cand.nibbles),
                    scales: cand.scales,
                    biases: cand.biases,
                };
            }
        }
    }
    Ok(best)
}

/// `g_idx[col] = col / group_size`, the `I32` group table of the `Gptq4` layout.
fn group_index_table(in_features: usize, group_size: usize) -> Result<Vec<i32>, QuantError> {
    (0..in_features)
        .map(|col| {
            i32::try_from(col.div_euclid(group_size)).map_err(|err| {
                QuantError::CastError(format!("g_idx for column {col} does not fit i32: {err}"))
            })
        })
        .collect()
}

/// Quantize a 2-D weight matrix `[out_features, in_features]` using GPTQ (`docs/design/training_and_quant.md` §3.5).
///
/// # Errors
/// Returns [`QuantError`] if dimensions or `group_size` are invalid.
pub fn quantize_gptq4(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    act_order: bool,
    hessian: &GptqHessianAccumulator,
    damping: f32,
) -> Result<GptqQuantized4, QuantError> {
    let groups_per_row = validate_grouped_matrix(weights, out_features, in_features, group_size)?;
    if hessian.in_features != in_features {
        return Err(QuantError::DimensionMismatch(format!(
            "hessian.in_features ({}) != in_features ({in_features})",
            hessian.in_features
        )));
    }

    let perm: Vec<usize> = (0..in_features).collect();
    let u_upper = hessian.cholesky_upper_inverse_permuted(damping, &perm)?;
    let g_idx = group_index_table(in_features, group_size)?;
    let ctx = GptqRowContext {
        in_features,
        group_size,
        groups_per_row,
        u_upper: &u_upper,
        samples: &hessian.samples,
    };

    let mut rows =
        QuantizedRows::with_capacity(out_features, packed_row_words(in_features), groups_per_row);
    for orig_row in weights.chunks_exact(in_features) {
        rows.push_row(&gptq_quantize_row(orig_row, &ctx)?);
    }

    Ok(GptqQuantized4 {
        scales_bf16: rows.scales_bf16(),
        biases_bf16: rows.biases_bf16(),
        scales_f16: rows.scales_f16(),
        biases_f16: rows.biases_f16(),
        w_q: rows.w_q,
        scales: rows.scales,
        biases: rows.biases,
        g_idx,
        out_features,
        in_features,
        group_size,
        act_order,
    })
}

/// Per-matrix AWQ search context shared by every output row.
struct AwqRowContext<'a> {
    in_features: usize,
    group_size: usize,
    groups_per_row: usize,
    /// Per-channel mean absolute activations `[in_features]`.
    channel_means: &'a [f32],
    /// Calibration activation samples `[sample_count, in_features]`.
    samples: &'a [f32],
    /// Salience exponents `alpha` searched per group.
    alpha_grid: Vec<f32>,
    /// Clipping ratios `gamma` searched per group.
    gamma_grid: Vec<f32>,
}

/// One AWQ group: its weights, activation importances, and the column window in the samples.
struct AwqGroup<'a> {
    grp_w: &'a [f32],
    grp_act: &'a [f32],
    samples: &'a [f32],
    in_features: usize,
    col_start: usize,
}

/// Best `(scale, bias, codes)` found for one AWQ group.
struct AwqGroupBest {
    scale: f32,
    bias: f32,
    nibbles: Vec<u8>,
}

/// Reconstruction loss of one candidate for an AWQ group: the squared calibration output error
/// over the samples when available, otherwise the importance-weighted squared weight error.
fn awq_group_loss(group: &AwqGroup<'_>, scale: f32, bias: f32, nibs: &[u8]) -> f64 {
    if group.samples.is_empty() {
        let mut loss = 0.0_f64;
        for ((&w, &nib), &act) in group.grp_w.iter().zip(nibs).zip(group.grp_act) {
            let w_hat = scale * f32::from(nib) + bias;
            let diff = f64::from(w) - f64::from(w_hat);
            let importance = f64::from(act);
            loss += (importance * importance) * diff * diff;
        }
        return loss;
    }
    let mut loss = 0.0_f64;
    for sample in group.samples.chunks_exact(group.in_features) {
        let mut dot_err = 0.0_f64;
        for ((&w, &nib), &x) in group
            .grp_w
            .iter()
            .zip(nibs)
            .zip(sample.iter().skip(group.col_start))
        {
            let w_hat = scale * f32::from(nib) + bias;
            dot_err += (f64::from(w) - f64::from(w_hat)) * f64::from(x);
        }
        loss += dot_err * dot_err;
    }
    loss
}

/// Grid-search the salience exponent and clipping ratio of one AWQ group, starting from the
/// `BF16`-rounded RTN parameters.
fn awq_search_group(group: &AwqGroup<'_>, ctx: &AwqRowContext<'_>) -> AwqGroupBest {
    let (rtn_scale, rtn_bias) = estimate_group_scale_bias(group.grp_w, Estimator::RoundToNearest);
    let mut best = AwqGroupBest {
        scale: round_through_bf16(rtn_scale),
        bias: round_through_bf16(rtn_bias),
        nibbles: Vec::new(),
    };
    best.nibbles.extend(
        group
            .grp_w
            .iter()
            .map(|&w| quantize_element_nibble(w, best.scale, best.bias)),
    );
    let mut best_loss = awq_group_loss(group, best.scale, best.bias, &best.nibbles);
    let mut cand_nibbles: Vec<u8> = Vec::with_capacity(group.grp_w.len());

    for &alpha in &ctx.alpha_grid {
        let (weighted_num, weighted_den) = group.grp_w.iter().zip(group.grp_act).fold(
            (0.0_f32, 0.0_f32),
            |(num, den), (&w, &act)| {
                let imp = act.powf(alpha).max(MIN_AWQ_IMPORTANCE);
                (num + imp * w, den + imp)
            },
        );
        let center = weighted_num / weighted_den.max(MIN_AWQ_IMPORTANCE);
        let max_dev = group
            .grp_w
            .iter()
            .map(|&v| (v - center).abs())
            .fold(0.0_f32, f32::max);

        for &gamma in &ctx.gamma_grid {
            let low = (center - max_dev * gamma).min(rtn_bias * gamma);
            let high =
                (center + max_dev * gamma).max((rtn_bias + MAX_NIBBLE_F32 * rtn_scale) * gamma);
            let cand_scale = round_through_bf16((high - low) * INV_MAX_NIBBLE_F32);
            let cand_bias = round_through_bf16(low);
            cand_nibbles.clear();
            cand_nibbles.extend(
                group
                    .grp_w
                    .iter()
                    .map(|&w| quantize_element_nibble(w, cand_scale, cand_bias)),
            );
            let loss = awq_group_loss(group, cand_scale, cand_bias, &cand_nibbles);
            if loss < best_loss {
                best_loss = loss;
                best.scale = cand_scale;
                best.bias = cand_bias;
                best.nibbles.clone_from(&cand_nibbles);
            }
        }
    }
    best
}

/// Quantize one row group by group with the AWQ salience / clipping search.
fn awq_quantize_row(orig_row: &[f32], ctx: &AwqRowContext<'_>) -> QuantizedRow {
    let mut row_nibbles: Vec<u8> = Vec::with_capacity(ctx.in_features);
    let mut scales = Vec::with_capacity(ctx.groups_per_row);
    let mut biases = Vec::with_capacity(ctx.groups_per_row);
    let groups = orig_row
        .chunks_exact(ctx.group_size)
        .zip(ctx.channel_means.chunks_exact(ctx.group_size));
    for (g, (grp_w, grp_act)) in groups.enumerate() {
        let group = AwqGroup {
            grp_w,
            grp_act,
            samples: ctx.samples,
            in_features: ctx.in_features,
            col_start: g * ctx.group_size,
        };
        let best = awq_search_group(&group, ctx);
        row_nibbles.extend_from_slice(&best.nibbles);
        scales.push(best.scale);
        biases.push(best.bias);
    }
    QuantizedRow {
        w_q: pack_nibble_row(&row_nibbles),
        scales,
        biases,
    }
}

/// Quantize a 2-D weight matrix `[out_features, in_features]` using AWQ (`docs/design/training_and_quant.md` §3.5).
///
/// # Errors
/// Returns [`QuantError`] if dimensions or `group_size` are invalid.
pub fn quantize_awq4(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    awq_stats: &AwqScaleAccumulator,
) -> Result<AwqQuantized4, QuantError> {
    let groups_per_row = validate_grouped_matrix(weights, out_features, in_features, group_size)?;
    if awq_stats.in_features != in_features {
        return Err(QuantError::DimensionMismatch(format!(
            "awq_stats.in_features ({}) != in_features ({in_features})",
            awq_stats.in_features
        )));
    }

    let channel_means = awq_stats.channel_abs_means()?;
    let channel_scales: Vec<f32> = channel_means
        .iter()
        .map(|m| m.sqrt().max(MIN_AWQ_CHANNEL_SCALE))
        .collect();
    let mut rows =
        QuantizedRows::with_capacity(out_features, packed_row_words(in_features), groups_per_row);
    if in_features > 0 {
        let alpha_grid = (0..=AWQ_ALPHA_GRID_STEPS)
            .map(|step| grid_fraction(step, AWQ_ALPHA_GRID_STEPS))
            .collect::<Result<Vec<f32>, QuantError>>()?;
        let gamma_grid = (0..=AWQ_CLIP_GRID_STEPS)
            .map(|step| Ok(1.0_f32 - grid_fraction(step, 1)? * AWQ_CLIP_GRID_STEP_SIZE))
            .collect::<Result<Vec<f32>, QuantError>>()?;
        let ctx = AwqRowContext {
            in_features,
            group_size,
            groups_per_row,
            channel_means: &channel_means,
            samples: &awq_stats.samples,
            alpha_grid,
            gamma_grid,
        };
        for orig_row in weights.chunks_exact(in_features) {
            rows.push_row(&awq_quantize_row(orig_row, &ctx));
        }
    }

    Ok(AwqQuantized4 {
        scales_bf16: rows.scales_bf16(),
        biases_bf16: rows.biases_bf16(),
        w_q: rows.w_q,
        scales: rows.scales,
        biases: rows.biases,
        channel_scales,
        out_features,
        in_features,
        group_size,
    })
}

/// Round and clamp a finite `f32` value into `0..=max_val` without lossy `as` casts (`L137.B.2`).
#[inline]
#[must_use]
pub fn round_clamp_u8(val: f32, max_val: u8) -> u8 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let r = val.round();
    if r >= f32::from(max_val) {
        return max_val;
    }
    let mut out = 0u8;
    for k in 1..=max_val {
        if f32::from(k) <= r {
            out = k;
        } else {
            break;
        }
    }
    out
}

/// Round and clamp a finite `f32` value into `min_val..=max_val` without lossy `as` casts (`L137.B.2`).
#[inline]
#[must_use]
pub fn round_clamp_i8(val: f32, min_val: i8, max_val: i8) -> i8 {
    if !val.is_finite() {
        return 0;
    }
    let r = val.round();
    if r <= f32::from(min_val) {
        return min_val;
    }
    if r >= f32::from(max_val) {
        return max_val;
    }
    let mut out = min_val;
    for k in min_val..=max_val {
        if f32::from(k) <= r {
            out = k;
        } else {
            break;
        }
    }
    out
}

/// Convert a 32-bit signed integer accumulator into `f32` via byte decomposition (`L137.B.2`).
#[inline]
#[must_use]
pub fn i32_to_f32(v: i32) -> f32 {
    let [b0, b1, b2, b3] = v.to_le_bytes();
    let hi = i8::from_le_bytes([b3]);
    f32::from(b0) + f32::from(b1) * 256.0 + f32::from(b2) * 65_536.0 + f32::from(hi) * 16_777_216.0
}

/// Solve sub-block `(scale, min_pos)` minimizing importance-weighted squared error
/// `sum_i I_i (sc * q_i - m - w_i)^2` for `q_i in [0, max_q]` (`L137.B.2`).
#[must_use]
pub fn solve_subblock_affine(sub: &[f32], weights: Option<&[f32]>, max_q: u8) -> (f32, f32) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in sub {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let max_q_f = f32::from(max_q);
    let m_base = (-min_v).max(0.0);
    let sc_base = (max_v + m_base).max(0.0) / max_q_f;
    let Some(w_imp) = weights else {
        return (sc_base, m_base);
    };
    if sc_base <= 0.0 {
        return (0.0, m_base);
    }

    let eval_err = |sc: f32, m: f32| -> f32 {
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        let mut err = 0.0f32;
        for (&v, &wi) in sub.iter().zip(w_imp.iter()) {
            let q = round_clamp_u8((v + m) * inv, max_q);
            let diff = sc * f32::from(q) - m - v;
            err += wi.max(1e-8) * diff * diff;
        }
        err
    };

    let mut best_sc = sc_base;
    let mut best_m = m_base;
    let mut best_err = eval_err(sc_base, m_base);

    for alpha in [0.72f32, 0.80, 0.86, 0.92, 0.96, 1.0, 1.04, 1.08] {
        let mut sc = sc_base * alpha;
        let mut m = m_base * alpha;
        for _ in 0..2 {
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            let mut q_sq_sum = 0.0f32;
            let mut q_sum = 0.0f32;
            let mut weight_sum = 0.0f32;
            let mut cross_qv_sum = 0.0f32;
            let mut val_sum = 0.0f32;
            for (&v, &wi) in sub.iter().zip(w_imp.iter()) {
                let w = wi.max(1e-8);
                let q = f32::from(round_clamp_u8((v + m) * inv, max_q));
                q_sq_sum += w * q * q;
                q_sum += w * q;
                weight_sum += w;
                cross_qv_sum += w * q * v;
                val_sum += w * v;
            }
            let det = q_sq_sum.mul_add(weight_sum, -(q_sum * q_sum));
            if det > 1e-12 {
                sc = (cross_qv_sum.mul_add(weight_sum, -(val_sum * q_sum)) / det).max(0.0);
                m = (q_sq_sum.mul_add(val_sum, -(q_sum * cross_qv_sum)) / det).max(0.0);
            }
        }
        let err = eval_err(sc, m);
        if err < best_err {
            best_err = err;
            best_sc = sc;
            best_m = m;
        }
    }
    (best_sc, best_m)
}

/// Refine discrete `(sc_u8, m_u8)` codes for a sub-block after super-block `(d, dmin)` are fixed (`L137.B.2`).
#[must_use]
pub fn refine_discrete_affine_codes(
    sub: &[f32],
    weights: Option<&[f32]>,
    super_scales: (f32, f32),
    init_codes: (u8, u8),
    bounds: (u8, u8),
) -> (u8, u8) {
    let (d, dmin) = super_scales;
    let (sc_init, m_init) = init_codes;
    let (max_code, max_q) = bounds;
    let Some(w_imp) = weights else {
        return (sc_init, m_init);
    };
    let eval = |sc_c: u8, m_c: u8| -> f32 {
        let sc = d * f32::from(sc_c);
        let m = dmin * f32::from(m_c);
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        let mut err = 0.0f32;
        for (&v, &wi) in sub.iter().zip(w_imp.iter()) {
            let q = round_clamp_u8((v + m) * inv, max_q);
            let diff = sc * f32::from(q) - m - v;
            err += wi.max(1e-8) * diff * diff;
        }
        err
    };
    let mut best_sc = sc_init;
    let mut best_m = m_init;
    let mut best_err = eval(sc_init, m_init);
    let sc_lo = sc_init.saturating_sub(3);
    let sc_hi = sc_init.saturating_add(3).min(max_code);
    let m_lo = m_init.saturating_sub(3);
    let m_hi = m_init.saturating_add(3).min(max_code);
    for sc_c in sc_lo..=sc_hi {
        for m_c in m_lo..=m_hi {
            let err = eval(sc_c, m_c);
            if err < best_err {
                best_err = err;
                best_sc = sc_c;
                best_m = m_c;
            }
        }
    }
    (best_sc, best_m)
}

/// Solve symmetric sub-block scale minimizing `sum_i I_i (s * q_i - w_i)^2` for `q_i in [min_q, max_q]` (`L137.B.2`).
#[must_use]
pub fn solve_subblock_symmetric(sub: &[f32], weights: Option<&[f32]>, min_q: i8, max_q: i8) -> f32 {
    let mut max_abs = 0.0f32;
    let mut max_v = 0.0f32;
    for &v in sub {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
            max_v = v;
        }
    }
    let denom = if max_v >= 0.0 {
        f32::from(max_q).abs()
    } else {
        f32::from(min_q).abs()
    };
    let s_base = if denom > 0.0 { max_abs / denom } else { 0.0 };
    let Some(w_imp) = weights else {
        return s_base;
    };
    if s_base <= 0.0 {
        return 0.0;
    }

    let eval_err = |s: f32| -> f32 {
        let inv = if s.abs() > 0.0 { 1.0 / s } else { 0.0 };
        let mut err = 0.0f32;
        for (&v, &wi) in sub.iter().zip(w_imp.iter()) {
            let q = round_clamp_i8(v * inv, min_q, max_q);
            let diff = s * f32::from(q) - v;
            err += wi.max(1e-8) * diff * diff;
        }
        err
    };

    let mut best_s = s_base;
    let mut best_err = eval_err(s_base);
    for alpha in [-1.05f32, -0.95, -0.85, 0.72, 0.80, 0.88, 0.94, 1.0, 1.05] {
        let mut s = s_base * alpha;
        for _ in 0..2 {
            let inv = if s.abs() > 0.0 { 1.0 / s } else { 0.0 };
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for (&v, &wi) in sub.iter().zip(w_imp.iter()) {
                let w = wi.max(1e-8);
                let q = f32::from(round_clamp_i8(v * inv, min_q, max_q));
                num += w * q * v;
                den += w * q * q;
            }
            if den > 1e-12 {
                s = num / den;
            }
        }
        let err = eval_err(s);
        if err < best_err {
            best_err = err;
            best_s = s;
        }
    }
    best_s
}

/// Evaluate importance-weighted reconstruction squared error `sum_i I_i (w_hat_i - w_i)^2` (`L137.B.2`).
#[must_use]
pub fn weighted_reconstruction_sq_err(
    reference: &[f32],
    reconstructed: &[f32],
    importance: &[f32],
) -> f64 {
    let mut total = 0.0f64;
    for (idx, (&w, &w_hat)) in reference.iter().zip(reconstructed.iter()).enumerate() {
        let imp = importance
            .get(idx % importance.len().max(1))
            .copied()
            .map_or(1.0, |v| v.max(1e-8));
        let diff = f64::from(w_hat) - f64::from(w);
        total += f64::from(imp) * diff * diff;
    }
    total
}

/// Pack eight 6-bit unsigned sub-block scales (`sc[0..8]`) and mins (`m[0..8]`) into 12 bytes (`L110.F.1`).
#[inline]
#[must_use]
pub fn pack_scale_min_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        let sc_low = (match sc.get(j) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        let m_low = (match m.get(j) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        let sc_hi = (match sc.get(j + 4) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        let m_hi = (match m.get(j + 4) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        if let Some(slot0) = out.get_mut(j) {
            *slot0 = sc_low | ((sc_hi >> 4) << 6);
        }
        if let Some(slot4) = out.get_mut(j + 4) {
            *slot4 = m_low | ((m_hi >> 4) << 6);
        }
        if let Some(slot8) = out.get_mut(j + 8) {
            *slot8 = (sc_hi & 0x0F) | ((m_hi & 0x0F) << 4);
        }
    }
    out
}

/// Unpack 6-bit unsigned `(sc_j, m_j)` (`0..=63`) for sub-block `j in 0..8` from 12 bytes (`L110.F.1`).
#[inline]
#[must_use]
pub fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        let d = (match scales.get(j) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        let m = (match scales.get(j + 4) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        (d, m)
    } else {
        let j_sub = j.saturating_sub(4);
        let s_hi = match scales.get(j + 4) {
            Some(&val) => val,
            None => 0,
        };
        let d = (s_hi & 0x0F)
            | (((match scales.get(j_sub) {
                Some(&val) => val,
                None => 0,
            }) >> 6)
                << 4);
        let m = (s_hi >> 4)
            | (((match scales.get(j) {
                Some(&val) => val,
                None => 0,
            }) >> 6)
                << 4);
        (d, m)
    }
}

/// Pack 16 6-bit unsigned scale codes (`0..=63`, representing signed `-32..=31`) into 12 bytes for [`crate::k_quants::BlockQ3_K`].
#[inline]
#[must_use]
pub fn pack_scales_q3_k(sc_u6: &[u8; 16]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        let s0 = (match sc_u6.get(j) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        let s1 = (match sc_u6.get(j + 4) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        let s2 = (match sc_u6.get(j + 8) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        let s3 = (match sc_u6.get(j + 12) {
            Some(&val) => val,
            None => 0,
        }) & 0x3F;
        if let Some(b0) = out.get_mut(j) {
            *b0 = (s0 & 0x0F) | ((s2 & 0x0F) << 4);
        }
        if let Some(b4) = out.get_mut(j + 4) {
            *b4 = (s1 & 0x0F) | ((s3 & 0x0F) << 4);
        }
        if let Some(b8) = out.get_mut(j + 8) {
            *b8 = (s0 >> 4) | ((s1 >> 4) << 2) | ((s2 >> 4) << 4) | ((s3 >> 4) << 6);
        }
    }
    out
}

/// Unpack 16 signed sub-block scales (`-32..=31`) from the 12-byte [`crate::k_quants::BlockQ3_K::scales`] array.
#[inline]
#[must_use]
pub fn unpack_scales_q3_k(scales: &[u8; 12]) -> [i8; 16] {
    let mut out = [0i8; 16];
    for j in 0..4 {
        let b0 = match scales.get(j) {
            Some(&val) => val,
            None => 0,
        };
        let b4 = match scales.get(j + 4) {
            Some(&val) => val,
            None => 0,
        };
        let b8 = match scales.get(j + 8) {
            Some(&val) => val,
            None => 0,
        };
        let u = [
            (b0 & 0x0F) | ((b8 & 0x03) << 4),
            (b4 & 0x0F) | (((b8 >> 2) & 0x03) << 4),
            (b0 >> 4) | (((b8 >> 4) & 0x03) << 4),
            (b4 >> 4) | (((b8 >> 6) & 0x03) << 4),
        ];
        for (q_idx, &u_val) in u.iter().enumerate() {
            if let Some(s) = out.get_mut(j + q_idx * 4) {
                *s = round_clamp_i8(f32::from(u_val) - 32.0, -32, 31);
            }
        }
    }
    out
}

pub(crate) struct K45ScalePack {
    pub(crate) d_bits: u16,
    pub(crate) dmin_bits: u16,
    pub(crate) d_f32: f32,
    pub(crate) dmin_f32: f32,
    pub(crate) sc_u8: [u8; 8],
    pub(crate) m_u8: [u8; 8],
    pub(crate) packed: [u8; 12],
}

pub(crate) fn compute_k45_scales(
    src: &[f32; 256],
    weights: Option<&[f32; 256]>,
    max_q: u8,
) -> K45ScalePack {
    let mut raw_scales = [0.0f32; 8];
    let mut raw_mins = [0.0f32; 8];
    let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);

    for (j, sub) in src.as_chunks::<32>().0.iter().enumerate() {
        let w_sub = weights.and_then(|w| w.get(j * 32..(j + 1) * 32));
        let (sc, m_pos) = solve_subblock_affine(sub, w_sub, max_q);
        if let Some(s_slot) = raw_scales.get_mut(j) {
            *s_slot = sc;
        }
        if let Some(m_slot) = raw_mins.get_mut(j) {
            *m_slot = m_pos;
        }
        max_scale = max_scale.max(sc);
        max_min = max_min.max(m_pos);
    }

    let d_bits = if max_scale > 0.0 {
        f32_to_f16_bits(max_scale / 63.0)
    } else {
        0
    };
    let dmin_bits = if max_min > 0.0 {
        f32_to_f16_bits(max_min / 63.0)
    } else {
        0
    };
    let d_f32 = f16_bits_to_f32(d_bits);
    let dmin_f32 = f16_bits_to_f32(dmin_bits);
    let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
    let inv_dmin = if dmin_f32 > 0.0 { 1.0 / dmin_f32 } else { 0.0 };

    let mut sc_u8 = [0u8; 8];
    let mut m_u8 = [0u8; 8];
    for j in 0..8 {
        let sc_init = round_clamp_u8(
            (match raw_scales.get(j) {
                Some(&val) => val,
                None => 0.0,
            }) * inv_d,
            63,
        );
        let m_init = round_clamp_u8(
            (match raw_mins.get(j) {
                Some(&val) => val,
                None => 0.0,
            }) * inv_dmin,
            63,
        );
        let sub = src.get(j * 32..(j + 1) * 32).map_or(&[][..], |s| s);
        let w_sub = weights.and_then(|w| w.get(j * 32..(j + 1) * 32));
        let (sc_ref, m_ref) = refine_discrete_affine_codes(
            sub,
            w_sub,
            (d_f32, dmin_f32),
            (sc_init, m_init),
            (63, max_q),
        );
        if let Some(slot) = sc_u8.get_mut(j) {
            *slot = sc_ref;
        }
        if let Some(slot) = m_u8.get_mut(j) {
            *slot = m_ref;
        }
    }
    let packed = pack_scale_min_k4(&sc_u8, &m_u8);
    K45ScalePack {
        d_bits,
        dmin_bits,
        d_f32,
        dmin_f32,
        sc_u8,
        m_u8,
        packed,
    }
}

pub(crate) fn compute_k36_scales(
    src: &[f32; 256],
    weights: Option<&[f32; 256]>,
    quant_bounds: (i8, i8),
    scale_bounds: (i8, i8),
) -> (u16, f32, [i8; 16]) {
    let (min_q, max_q) = quant_bounds;
    let (min_sc, max_sc) = scale_bounds;
    let mut raw_scales = [0.0f32; 16];
    let mut max_abs_scale = 0.0f32;

    for (j, sub) in src.as_chunks::<16>().0.iter().enumerate() {
        let w_sub = weights.and_then(|w| w.get(j * 16..(j + 1) * 16));
        let s = solve_subblock_symmetric(sub, w_sub, min_q, max_q);
        if let Some(slot) = raw_scales.get_mut(j) {
            *slot = s;
        }
        max_abs_scale = max_abs_scale.max(s.abs());
    }

    let d_bits = if max_abs_scale > 0.0 {
        f32_to_f16_bits(max_abs_scale / f32::from(max_sc))
    } else {
        0
    };
    let d_f32 = f16_bits_to_f32(d_bits);
    let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
    let mut scales = [0i8; 16];

    for j in 0..16 {
        let sub = src.get(j * 16..(j + 1) * 16).map_or(&[][..], |s| s);
        let w_sub = weights.and_then(|w| w.get(j * 16..(j + 1) * 16));
        let sc_init = round_clamp_i8(
            (match raw_scales.get(j) {
                Some(&val) => val,
                None => 0.0,
            }) * inv_d,
            min_sc,
            max_sc,
        );
        let mut best_sc = sc_init;
        if let Some(w_imp) = w_sub {
            let eval = |sc_c: i8| -> f32 {
                let dl = d_f32 * f32::from(sc_c);
                let inv = if dl.abs() > 0.0 { 1.0 / dl } else { 0.0 };
                sub.iter()
                    .zip(w_imp.iter())
                    .map(|(&v, &wi)| {
                        let q = round_clamp_i8(v * inv, min_q, max_q);
                        let diff = dl * f32::from(q) - v;
                        wi.max(1e-8) * diff * diff
                    })
                    .sum()
            };
            let mut best_err = eval(sc_init);
            for sc_c in
                sc_init.saturating_sub(3).max(min_sc)..=sc_init.saturating_add(3).min(max_sc)
            {
                if sc_c != 0 {
                    let err = eval(sc_c);
                    if err < best_err {
                        best_err = err;
                        best_sc = sc_c;
                    }
                }
            }
        }
        if let Some(slot) = scales.get_mut(j) {
            *slot = best_sc;
        }
    }
    (d_bits, d_f32, scales)
}

pub(crate) fn extract_imatrix_chunk(
    imatrix: Option<&flm_safetensors::gguf::ImportanceRow>,
    blk_idx: usize,
) -> Option<[f32; 256]> {
    let row = imatrix?;
    let col_idx = blk_idx % (row.values.len().div_ceil(256).max(1));
    let base = col_idx * 256;
    if let Some(slice) = row.slice_range(base, 256) {
        let mut arr = [1.0f32; 256];
        arr.copy_from_slice(slice);
        return Some(arr);
    }
    let mut arr = [1.0f32; 256];
    for (k, dst) in arr.iter_mut().enumerate() {
        *dst = row.weight_at(base + k);
    }
    Some(arr)
}

//! Exact CPU reference implementations and weight-packing helpers for `GigaChat4` (`GatedNorm`,
//! clamped `SwiGLU`, `clamp_gate_up`, `mul_sigmoid`) and `N`-stream `mHC` (`Sinkhorn-Knopp` +
//! stream mixing) (`Track L201`).

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_quant::{bf16_bits_to_f32, f32_to_bf16_bits, pack_u16_sb_words};

use super::{
    LOWRANK_GATED_NORM_MAX_RANK, LowRankGatedNormParams, SIGMOID_CLAMP_LIMIT, checked_mul,
    validate_lowrank_params,
};

const HIGH16_SCALE_F32: f32 = 65_536.0;
const HIGH_HALF_SHIFT: u32 = 16;
const LOW_HALF_MASK: u32 = 0xFFFF;
const BF16_PAIR_ELEMS: usize = 2;

#[inline]
pub(crate) const fn nan_preserving_min_f32(val: f32, hi: f32) -> f32 {
    if val.is_nan() { val } else { val.min(hi) }
}

#[inline]
pub(crate) const fn nan_preserving_clamp_f32(val: f32, lo: f32, hi: f32) -> f32 {
    if val.is_nan() { val } else { val.clamp(lo, hi) }
}

#[inline]
pub(crate) fn stable_sigmoid_f32(x: f32) -> f32 {
    let clamped = nan_preserving_clamp_f32(x, -SIGMOID_CLAMP_LIMIT, SIGMOID_CLAMP_LIMIT);
    1.0_f32 / (1.0_f32 + (-clamped).exp())
}

/// Evaluates NaN-preserving scalar clamped `SwiGLU` (`silu(gate) * up`).
///
/// When `limit > 0.0`, clamps `gate = min(raw_gate, limit)` and `up = clamp(raw_up, -limit, limit)`
/// while preserving any `NaN` operand so downstream Trap T1 NaN guards fire reliably.
#[inline]
#[must_use]
pub fn clamped_swiglu_scalar(raw_gate: f32, raw_up: f32, limit: f32) -> f32 {
    let (gate_val, up_val) = if limit > 0.0_f32 {
        (
            nan_preserving_min_f32(raw_gate, limit),
            nan_preserving_clamp_f32(raw_up, -limit, limit),
        )
    } else {
        (raw_gate, raw_up)
    };
    (gate_val * stable_sigmoid_f32(gate_val)) * up_val
}

/// Evaluates NaN-preserving scalar `OpenAI` `gpt-oss` `SwiGLU`.
///
/// Applies `g = min(raw_gate, limit)`, `u = clamp(raw_up, -limit, limit)`,
/// `glu = g * sigmoid(alpha * g)` (guarded at `-80.0` so large negative `g` approaches `0.0`),
/// and `glu * (u + 1.0)`.
#[inline]
#[must_use]
pub fn oai_swiglu_scalar(raw_gate: f32, raw_up: f32, alpha: f32, limit: f32) -> f32 {
    let (gate_val, up_val) = if limit > 0.0_f32 {
        (
            nan_preserving_min_f32(raw_gate, limit),
            nan_preserving_clamp_f32(raw_up, -limit, limit),
        )
    } else {
        (raw_gate, raw_up)
    };
    let ag = alpha * gate_val;
    let glu = if ag < -SIGMOID_CLAMP_LIMIT {
        0.0_f32
    } else {
        gate_val * stable_sigmoid_f32(ag)
    };
    glu * (up_val + 1.0_f32)
}

/// Evaluates any [`flm_common::spec::SwigluVariant`] on a scalar `(gate, up)` pair.
#[inline]
#[must_use]
pub fn swiglu_variant_scalar(
    variant: flm_common::spec::SwigluVariant,
    raw_gate: f32,
    raw_up: f32,
) -> f32 {
    match variant {
        flm_common::spec::SwigluVariant::Standard => {
            (raw_gate / (1.0_f32 + (-raw_gate).exp())) * raw_up
        }
        flm_common::spec::SwigluVariant::Clamped { limit } => {
            clamped_swiglu_scalar(raw_gate, raw_up, limit)
        }
        flm_common::spec::SwigluVariant::OaiSwiglu { alpha, limit } => {
            oai_swiglu_scalar(raw_gate, raw_up, alpha, limit)
        }
    }
}

/// Exact CPU reference for `OpenAI` `gpt-oss` `SwiGLU` (`oai_swiglu_kernel`, `LAYOUT = 4`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if slice lengths mismatch or `alpha`/`limit` are non-finite.
pub fn oai_swiglu_cpu(
    in_gate: &[f32],
    in_up: &[f32],
    alpha: f32,
    limit: f32,
    out_y: &mut [f32],
) -> Result<()> {
    if in_gate.len() != in_up.len() || in_gate.len() != out_y.len() {
        return Err(Error::InvalidShape(format!(
            "oai_swiglu_cpu length mismatch: gate={}, up={}, out={}",
            in_gate.len(),
            in_up.len(),
            out_y.len()
        )));
    }
    if !alpha.is_finite() || !limit.is_finite() {
        return Err(Error::InvalidShape(format!(
            "oai_swiglu_cpu requires finite alpha ({alpha}) and limit ({limit})"
        )));
    }
    for (dst, (&g, &u)) in out_y.iter_mut().zip(in_gate.iter().zip(in_up.iter())) {
        *dst = oai_swiglu_scalar(g, u, alpha, limit);
    }
    Ok(())
}

/// Exact CPU reference for `add_routed_expert_bias_kernel` (`gigachat_ops`, `LAYOUT = 5`).
///
/// Adds `bias_rows[expert_indices[k], feat]` into `inout_y[k, feat]` in place, skipping
/// duplicate-padded slots (`k > 0 && exp_idx == expert_indices[0]`) and out-of-range IDs.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `out_features == 0` or buffer sizes overflow.
pub fn add_routed_expert_bias_cpu(
    bias_rows: &[f32],
    expert_indices: &[u32],
    out_features: usize,
    top_k: usize,
    num_experts: usize,
    inout_y: &mut [f32],
) -> Result<()> {
    if out_features == 0 {
        return Err(Error::InvalidShape(
            "add_routed_expert_bias_cpu requires out_features > 0".to_owned(),
        ));
    }
    let first_exp = expert_indices.first().copied().unwrap_or(0);
    for k_idx in 0..top_k {
        let Some(&exp_u32) = expert_indices.get(k_idx) else {
            break;
        };
        let is_dup = k_idx > 0 && exp_u32 == first_exp;
        let exp_idx = exp_u32 as usize;
        if is_dup || exp_idx >= num_experts {
            continue;
        }
        let b_start = exp_idx * out_features;
        let y_start = k_idx * out_features;
        if let (Some(b_row), Some(y_row)) = (
            bias_rows.get(b_start..b_start + out_features),
            inout_y.get_mut(y_start..y_start + out_features),
        ) {
            for (y, &b) in y_row.iter_mut().zip(b_row.iter()) {
                *y += b;
            }
        }
    }
    Ok(())
}

/// Exact NaN-preserving CPU reference for `clamp_gate_up_kernel` (`gigachat_ops` `LAYOUT = 3`).
///
/// When `limit > 0.0`, clamps `gate` into `[-80.0, limit]` and `up` into `[-limit, limit]` while
/// preserving any `NaN` input. When `limit <= 0.0`, copies inputs verbatim.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if slice lengths disagree or `limit` is non-finite.
pub fn clamp_gate_up_cpu(
    in_gate: &[f32],
    in_up: &[f32],
    limit: f32,
    out_gate: &mut [f32],
    out_up: &mut [f32],
) -> Result<()> {
    let n = in_gate.len();
    if in_up.len() != n || out_gate.len() != n || out_up.len() != n {
        return Err(Error::InvalidShape(format!(
            "clamp_gate_up_cpu length mismatch: in_gate={n}, in_up={}, out_gate={}, out_up={}",
            in_up.len(),
            out_gate.len(),
            out_up.len()
        )));
    }
    if !limit.is_finite() {
        return Err(Error::InvalidShape(format!(
            "clamp_gate_up_cpu limit ({limit}) must be finite"
        )));
    }
    let clamp_enabled = limit > 0.0_f32;
    let safe_lim = limit.max(0.0_f32);
    for ((dg, du), (&g, &u)) in out_gate
        .iter_mut()
        .zip(out_up.iter_mut())
        .zip(in_gate.iter().zip(in_up.iter()))
    {
        if clamp_enabled {
            *dg = nan_preserving_clamp_f32(g, -SIGMOID_CLAMP_LIMIT, safe_lim);
            *du = nan_preserving_clamp_f32(u, -safe_lim, safe_lim);
        } else {
            *dg = g;
            *du = u;
        }
    }
    Ok(())
}

/// Transposes `gate_down` from row-major `[dim, rank]` into unit-stride `[rank, dim]` for
/// coalesced GPU reads in `norm_lowrank_gated_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `dim == 0`, `rank == 0`, or `gate_down.len() != dim * rank`.
pub fn transpose_lowrank_gate_down(gate_down: &[f32], dim: usize, rank: usize) -> Result<Vec<f32>> {
    let expected = checked_mul(dim, rank, "transpose_lowrank_gate_down")?;
    if dim == 0 || rank == 0 || gate_down.len() != expected {
        return Err(Error::InvalidShape(format!(
            "transpose_lowrank_gate_down invalid shape dim={dim}, rank={rank}, len={}",
            gate_down.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for j in 0..dim {
        let src_row = gate_down
            .get(j * rank..(j + 1) * rank)
            .ok_or_else(|| Error::InvalidShape("gate_down row OOB".to_owned()))?;
        for (r, &val) in src_row.iter().enumerate() {
            if let Some(dst) = out.get_mut(r * dim + j) {
                *dst = val;
            }
        }
    }
    Ok(out)
}

/// Packs an even-length `[rank, dim]` `f32` low-rank gate matrix into `[rank, dim / 2]` `bf16x2`
/// `u32` words (lossless for `BF16` checkpoints, halving VRAM and memory bandwidth).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `weights.len()` is odd.
pub fn pack_lowrank_gate_bf16x2(weights: &[f32]) -> Result<Vec<u32>> {
    if !weights.len().is_multiple_of(BF16_PAIR_ELEMS) {
        return Err(Error::InvalidShape(format!(
            "pack_lowrank_gate_bf16x2 requires even element count, got {}",
            weights.len()
        )));
    }
    let bits: Vec<u16> = weights.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    Ok(pack_u16_sb_words(&bits))
}

/// Unpacks `[rank, dim / 2]` `bf16x2` `u32` words back into `[rank, dim]` `f32` values.
#[must_use]
pub fn unpack_lowrank_gate_bf16x2(words: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(words.len().saturating_mul(BF16_PAIR_ELEMS));
    for &w in words {
        let [lo0, lo1, ..] = (w & LOW_HALF_MASK).to_le_bytes();
        let [hi0, hi1, ..] = (w >> HIGH_HALF_SHIFT).to_le_bytes();
        out.push(bf16_bits_to_f32(u16::from_le_bytes([lo0, lo1])));
        out.push(bf16_bits_to_f32(u16::from_le_bytes([hi0, hi1])));
    }
    out
}

#[inline]
fn u32_to_f32_exact_split(value: u32) -> f32 {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    let lo = u16::from_le_bytes([b0, b1]);
    let hi = u16::from_le_bytes([b2, b3]);
    f32::from(hi) * HIGH16_SCALE_F32 + f32::from(lo)
}

pub(crate) fn rmsnorm_lowrank_gated_cpu_with_layout(
    in_x: &[f32],
    weight: &[f32],
    gate_up: &[f32],
    gate_down: &[f32],
    params: LowRankGatedNormParams,
    transposed_down: bool,
    out_y: &mut [f32],
) -> Result<()> {
    let (dim, rank) = validate_lowrank_params(params)?;
    let gate_elems = checked_mul(rank, dim, "norm_lowrank_gated gate projections")?;
    if in_x.len() != dim
        || weight.len() != dim
        || gate_up.len() != gate_elems
        || gate_down.len() != gate_elems
        || out_y.len() != dim
    {
        return Err(Error::InvalidShape(format!(
            "rmsnorm_lowrank_gated_cpu length mismatch for dim={dim}, rank={rank}"
        )));
    }

    let mut sum_sq = 0.0_f32;
    for &xv in in_x {
        sum_sq = xv.mul_add(xv, sum_sq);
    }
    let mean_sq = sum_sq / u32_to_f32_exact_split(params.hidden_dim);
    let inv_rms = (mean_sq + params.eps).sqrt().recip();

    let mut normed = Vec::with_capacity(dim);
    for (&xv, &wv) in in_x.iter().zip(weight.iter()) {
        normed.push(xv * inv_rms * wv);
    }

    let mut bottleneck = [0.0_f32; LOWRANK_GATED_NORM_MAX_RANK];
    for r in 0..rank {
        let up_row = gate_up
            .get(r * dim..(r + 1) * dim)
            .ok_or_else(|| Error::InvalidShape("gate_up row OOB".to_owned()))?;
        let mut dot = 0.0_f32;
        for (&gu, &h_val) in up_row.iter().zip(normed.iter()) {
            dot = gu.mul_add(h_val, dot);
        }
        if let Some(slot) = bottleneck.get_mut(r) {
            *slot = dot * stable_sigmoid_f32(dot);
        }
    }

    let u_slice = bottleneck
        .get(..rank)
        .ok_or_else(|| Error::InvalidShape("bottleneck rank OOB".to_owned()))?;
    for (j, (dst, &h_j)) in out_y.iter_mut().zip(normed.iter()).enumerate() {
        let mut gate_sum = 0.0_f32;
        if transposed_down {
            for (r, &u_r) in u_slice.iter().enumerate() {
                let gd = *gate_down
                    .get(r * dim + j)
                    .ok_or_else(|| Error::InvalidShape("gate_down_t elem OOB".to_owned()))?;
                gate_sum = gd.mul_add(u_r, gate_sum);
            }
        } else {
            let down_row = gate_down
                .get(j * rank..(j + 1) * rank)
                .ok_or_else(|| Error::InvalidShape("gate_down row OOB".to_owned()))?;
            for (&gd, &u_r) in down_row.iter().zip(u_slice.iter()) {
                gate_sum = gd.mul_add(u_r, gate_sum);
            }
        }
        let g_j = stable_sigmoid_f32(gate_sum);
        *dst = h_j * params.gating_weight * g_j;
    }
    Ok(())
}

/// Exact single-token CPU reference for `GigaChat4` low-rank gated `RMSNorm`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if parameter values or slice lengths mismatch.
pub fn rmsnorm_lowrank_gated_cpu(
    in_x: &[f32],
    weight: &[f32],
    gate_up: &[f32],
    gate_down: &[f32],
    params: LowRankGatedNormParams,
    out_y: &mut [f32],
) -> Result<()> {
    rmsnorm_lowrank_gated_cpu_with_layout(in_x, weight, gate_up, gate_down, params, false, out_y)
}

/// Exact batched CPU reference for `GigaChat4` low-rank gated `RMSNorm` across `[num_tokens, dim]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if parameter values or slice lengths mismatch.
pub fn rmsnorm_lowrank_gated_batch_cpu(
    in_x: &[f32],
    weight: &[f32],
    gate_up: &[f32],
    gate_down: &[f32],
    params: LowRankGatedNormParams,
    out_y: &mut [f32],
) -> Result<()> {
    let (dim, _rank) = validate_lowrank_params(params)?;
    if in_x.len() != out_y.len() || !in_x.len().is_multiple_of(dim) {
        return Err(Error::InvalidShape(format!(
            "rmsnorm_lowrank_gated_batch_cpu mismatch: in_x={}, out_y={}, dim={dim}",
            in_x.len(),
            out_y.len()
        )));
    }
    for (x_tok, y_tok) in in_x.chunks_exact(dim).zip(out_y.chunks_exact_mut(dim)) {
        rmsnorm_lowrank_gated_cpu(x_tok, weight, gate_up, gate_down, params, y_tok)?;
    }
    Ok(())
}

/// Exact CPU reference for clamped `SwiGLU` (`limit > 0.0` enables clamping; `<= 0.0` disables).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if slice lengths mismatch or `limit` is non-finite.
pub fn clamped_swiglu_cpu(
    in_gate: &[f32],
    in_up: &[f32],
    limit: f32,
    out_y: &mut [f32],
) -> Result<()> {
    if in_gate.len() != in_up.len() || in_gate.len() != out_y.len() {
        return Err(Error::InvalidShape(format!(
            "clamped_swiglu_cpu length mismatch: gate={}, up={}, out={}",
            in_gate.len(),
            in_up.len(),
            out_y.len()
        )));
    }
    if !limit.is_finite() {
        return Err(Error::InvalidShape(format!(
            "clamped_swiglu_cpu limit ({limit}) must be finite"
        )));
    }
    for (dst, (&g, &u)) in out_y.iter_mut().zip(in_gate.iter().zip(in_up.iter())) {
        *dst = clamped_swiglu_scalar(g, u, limit);
    }
    Ok(())
}

/// Exact CPU reference for scaled elementwise sigmoid multiply (`in_x * sigmoid(in_gate) * scale`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if slice lengths mismatch or `scale` is non-finite.
pub fn mul_sigmoid_cpu(in_x: &[f32], in_gate: &[f32], scale: f32, out_y: &mut [f32]) -> Result<()> {
    if in_x.len() != in_gate.len() || in_x.len() != out_y.len() {
        return Err(Error::InvalidShape(format!(
            "mul_sigmoid_cpu length mismatch: in_x={}, in_gate={}, out_y={}",
            in_x.len(),
            in_gate.len(),
            out_y.len()
        )));
    }
    if !scale.is_finite() {
        return Err(Error::InvalidShape(format!(
            "mul_sigmoid_cpu scale ({scale}) must be finite"
        )));
    }
    for (dst, (&x, &g)) in out_y.iter_mut().zip(in_x.iter().zip(in_gate.iter())) {
        *dst = x * stable_sigmoid_f32(g) * scale;
    }
    Ok(())
}

fn log_sum_exp_f64(iter: impl Iterator<Item = f64>, max_v: f64) -> Option<f64> {
    if !max_v.is_finite() {
        return None;
    }
    let mut sum_exp = 0.0_f64;
    for val in iter {
        sum_exp += (val - max_v).exp();
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0_f64 {
        return None;
    }
    let lse = max_v + sum_exp.ln();
    lse.is_finite().then_some(lse)
}

/// Log-stabilized `f64` `Sinkhorn-Knopp` projection of an `num_streams x num_streams` logit matrix
/// onto the doubly-stochastic Birkhoff polytope (immune to extreme finite `f32` logit overflow).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `num_streams == 0`, `num_iters == 0`, `logits.len()` differs
/// from `num_streams * num_streams`, or any input logit is non-finite.
pub fn mhc_sinkhorn_project_cpu(
    logits: &[f32],
    num_streams: usize,
    num_iters: usize,
) -> Result<Vec<f32>> {
    if num_streams == 0 || num_iters == 0 {
        return Err(Error::InvalidShape(format!(
            "mhc_sinkhorn_project_cpu requires positive num_streams ({num_streams}) and num_iters ({num_iters})"
        )));
    }
    let n_sq = checked_mul(num_streams, num_streams, "sinkhorn matrix")?;
    if logits.len() != n_sq {
        return Err(Error::InvalidShape(format!(
            "mhc_sinkhorn_project_cpu logits length {} != {n_sq}",
            logits.len()
        )));
    }
    if logits.iter().any(|val| !val.is_finite()) {
        return Err(Error::InvalidShape(
            "mhc_sinkhorn_project_cpu logits must be finite".to_owned(),
        ));
    }

    let mut log_p: Vec<f64> = logits.iter().map(|&v| f64::from(v)).collect();
    for _iter in 0..num_iters {
        for row in log_p.chunks_exact_mut(num_streams) {
            let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if let Some(lse) = log_sum_exp_f64(row.iter().copied(), max_v) {
                for val in row.iter_mut() {
                    *val -= lse;
                }
            }
        }
        for col in 0..num_streams {
            let mut max_v = f64::NEG_INFINITY;
            for r in 0..num_streams {
                if let Some(&val) = log_p.get(r * num_streams + col) {
                    max_v = max_v.max(val);
                }
            }
            let col_iter =
                (0..num_streams).filter_map(|r| log_p.get(r * num_streams + col).copied());
            if let Some(lse) = log_sum_exp_f64(col_iter, max_v) {
                for r in 0..num_streams {
                    if let Some(slot) = log_p.get_mut(r * num_streams + col) {
                        *slot -= lse;
                    }
                }
            }
        }
    }

    Ok(log_p
        .into_iter()
        .map(|val| f64_to_f32_lossy(val.exp().clamp(0.0_f64, 1.0_f64), 0.0_f32))
        .collect())
}

/// Exact CPU reference for `mHC` mode `0` (`PreRead`):
/// `out_branch[j] = sum_{s=0..num_streams-1} h_pre[s] * streams[s * dim + j]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions or slice lengths mismatch.
pub fn mhc_pre_read_cpu(
    streams: &[f32],
    h_pre: &[f32],
    num_streams: usize,
    dim: usize,
    out_branch: &mut [f32],
) -> Result<()> {
    let stream_elems = checked_mul(num_streams, dim, "mhc_pre_read streams")?;
    if num_streams == 0
        || dim == 0
        || streams.len() != stream_elems
        || h_pre.len() != num_streams
        || out_branch.len() != dim
    {
        return Err(Error::InvalidShape(format!(
            "mhc_pre_read_cpu mismatch for N={num_streams}, dim={dim}"
        )));
    }
    for (col, dst) in out_branch.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for (s, &coeff) in h_pre.iter().enumerate() {
            let val = *streams
                .get(s * dim + col)
                .ok_or_else(|| Error::InvalidShape("mhc_pre_read stream OOB".to_owned()))?;
            acc = coeff.mul_add(val, acc);
        }
        *dst = acc;
    }
    Ok(())
}

/// Exact CPU reference for `mHC` mode `1` (`ResPostWrite`):
/// `out_streams[t * dim + j] = sum_s h_res[t * N + s] * in_streams[s * dim + j] + h_post[t] * branch_out[j]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions or slice lengths mismatch.
pub fn mhc_res_post_write_cpu(
    in_streams: &[f32],
    branch_out: &[f32],
    h_post: &[f32],
    h_res: &[f32],
    num_streams: usize,
    dim: usize,
    out_streams: &mut [f32],
) -> Result<()> {
    let stream_elems = checked_mul(num_streams, dim, "mhc_res_post_write streams")?;
    let n_sq = checked_mul(num_streams, num_streams, "mhc_res_post_write h_res")?;
    if num_streams == 0
        || dim == 0
        || in_streams.len() != stream_elems
        || branch_out.len() != dim
        || h_post.len() != num_streams
        || h_res.len() != n_sq
        || out_streams.len() != stream_elems
    {
        return Err(Error::InvalidShape(format!(
            "mhc_res_post_write_cpu mismatch for N={num_streams}, dim={dim}"
        )));
    }
    for dst_s in 0..num_streams {
        let post_c = *h_post
            .get(dst_s)
            .ok_or_else(|| Error::InvalidShape("mhc h_post OOB".to_owned()))?;
        let res_row = h_res
            .get(dst_s * num_streams..(dst_s + 1) * num_streams)
            .ok_or_else(|| Error::InvalidShape("mhc h_res row OOB".to_owned()))?;
        let out_row = out_streams
            .get_mut(dst_s * dim..(dst_s + 1) * dim)
            .ok_or_else(|| Error::InvalidShape("mhc out_streams row OOB".to_owned()))?;
        for (col, (dst, &b_val)) in out_row.iter_mut().zip(branch_out.iter()).enumerate() {
            let mut acc = post_c * b_val;
            for (src_s, &r_coeff) in res_row.iter().enumerate() {
                let s_val = *in_streams
                    .get(src_s * dim + col)
                    .ok_or_else(|| Error::InvalidShape("mhc in_streams OOB".to_owned()))?;
                acc = r_coeff.mul_add(s_val, acc);
            }
            *dst = acc;
        }
    }
    Ok(())
}

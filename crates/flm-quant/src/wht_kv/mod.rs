//! Orthogonal Walsh-Hadamard rotated Gaussian KV compression (`WHT-KV4`) & `WHT-2bit` sketches (`Track L197`).
//!
//! Implements `docs/design/numerics_and_quant.md` §6.12:
//! - Deterministic `SplitMix64` Rademacher sign diagonal `D_s` + normalized Sylvester FWHT `R = B^{-1/2} H_B D_s`
//!   for `B in {128, 64, 32, 16}` with SIMD-friendly 8-lane butterfly stages and zero heap allocations.
//! - Symmetric 16-level `N(0, 1)` Lloyd-Max quantization per `32`-element sub-block with 1-step
//!   least-squares `bf16` scale refinement (`9` `u32` words = `36 B` per `64` elements = `0.5625 B/elem`).
//! - Per-channel key DC-mean removal (`k - mu`) with exact query bias and attention-sink logit folding.
//! - Zero-per-token-WHT rotated-space inner products ([`dot_wht_kv4_prerotated`]) and weighted value
//!   accumulation ([`axpy_wht_kv4_rotated`]).
//! - Joint single-WHT packing of `WHT-KV4` and `WHT-2bit` page sketches ([`pack_wht_kv4_row_with_sketch`]).

pub mod sketch;
pub mod tables;

pub use flm_common::policy::{
    WHT_KV4_BYTES_PER_SUPERBLOCK, WHT_KV4_SUBBLOCK_ELEMS, WHT_KV4_SUPERBLOCK_ELEMS,
    WHT_KV4_WORDS_PER_SUBBLOCK, WHT_KV4_WORDS_PER_SUPERBLOCK, wht_kv4_bytes_for_elements,
    wht_kv4_words_for_elements,
};
use flm_common::sampling::f64_to_f32_lossy;
use serde::{Deserialize, Serialize};
pub use sketch::{
    GAUSS_LLOYD_MAX_2BIT_CODEBOOK, GAUSS_LLOYD_MAX_2BIT_POS, GAUSS_LLOYD_MAX_2BIT_THRESH,
    PageCentroid, WHT_SKETCH_BYTES_PER_SUPERBLOCK, WHT_SKETCH_CODES_PER_WORD,
    WHT_SKETCH_HALF_SUPERBLOCK_WORDS, WHT_SKETCH_SUBBLOCK_ELEMS, WHT_SKETCH_SUPERBLOCK_ELEMS,
    WHT_SKETCH_WORDS_PER_SUBBLOCK, WHT_SKETCH_WORDS_PER_SUPERBLOCK, axpy_centroid_v,
    centroid_bf16_words, centroid_logit, dot_f32_bf16_words, dot_wht_2bit_prerotated,
    pack_f32_to_bf16_words, pack_wht_2bit_sketch_from_rotated, pack_wht_2bit_sketch_row,
    score_far_page_max, select_topk_pages_ascending, wht_sketch_2bit_bytes_for_elements,
    wht_sketch_2bit_words_for_elements,
};
pub use tables::{
    GAUSS_LLOYD_MAX_4BIT_CODEBOOK, GAUSS_LLOYD_MAX_4BIT_POS, GAUSS_LLOYD_MAX_4BIT_SQ,
    GAUSS_LLOYD_MAX_4BIT_THRESH, GAUSS2_CODE_MASK, GAUSS2_CODEBOOK_LEN, GAUSS2_POS_LEVELS,
    GAUSS2_SIGN_SHIFT, GAUSS4_CODE_MASK, GAUSS4_CODEBOOK_LEN, GAUSS4_MAG_MASK, GAUSS4_POS_LEVELS,
    GAUSS4_SIGN_SHIFT, GAUSS4_THRESH_COUNT, WHT_BLOCK_SIZES_DESC, WHT_MAX_BLOCK_SIZE,
    WHT_MIN_BLOCK_SIZE, WHT_RADEMACHER_SEED, WHT_RADEMACHER_SIGN_WORD_0,
    WHT_RADEMACHER_SIGN_WORD_1, WHT_RADEMACHER_SIGN_WORD_2, WHT_RADEMACHER_SIGN_WORD_3,
    WHT_RADEMACHER_SIGN_WORDS, WHT_RADEMACHER_SIGNS_F32, WHT_RADEMACHER_WORD_COUNT, decode_gauss2,
    decode_gauss4, decode_gauss4_sq, ensure_wht_block_size, quantize_gauss2_unit,
    quantize_gauss4_unit, rademacher_sign, rademacher_sign_bit, select_wht_block_size,
    validate_wht_block_size, wht_inv_sqrt_block,
};
use wide::f32x8;

use crate::{
    convert::{BF16_SIGN_SHIFT, bf16_bits_to_f32, f32_to_bf16_bits},
    error::QuantError,
};

/// Number of `f32` lanes per SIMD register and per `u32` nibble word (`8`).
pub const WHT_SIMD_LANES: usize = 8;

/// Stack scratch capacity in `f32` elements covering all standard head and MLA latent dims up to `512`.
pub(crate) const WHT_STACK_SCRATCH_ELEMS: usize = 512;

/// Low 16-bit mask for extracting `bf16` scale words.
const LOW_U16_MASK: u32 = 0xFFFF;

/// Bit width of one `WHT-KV4` nibble (`4`).
const NIBBLE_SHIFT: u32 = 4;

/// Nibble bitmask (`0x0F`).
const NIBBLE_MASK_U32: u32 = 0x0F;

/// In-register 8-point Sylvester Walsh-Hadamard transform (`h = 1, 2, 4` fused).
#[inline]
fn fwht8_array(v: [f32; WHT_SIMD_LANES]) -> [f32; WHT_SIMD_LANES] {
    // Stage h = 1
    let a0 = v[0] + v[1];
    let a1 = v[0] - v[1];
    let a2 = v[2] + v[3];
    let a3 = v[2] - v[3];
    let a4 = v[4] + v[5];
    let a5 = v[4] - v[5];
    let a6 = v[6] + v[7];
    let a7 = v[6] - v[7];
    // Stage h = 2
    let b0 = a0 + a2;
    let b1 = a1 + a3;
    let b2 = a0 - a2;
    let b3 = a1 - a3;
    let b4 = a4 + a6;
    let b5 = a5 + a7;
    let b6 = a4 - a6;
    let b7 = a5 - a7;
    // Stage h = 4
    [
        b0 + b4,
        b1 + b5,
        b2 + b6,
        b3 + b7,
        b0 - b4,
        b1 - b5,
        b2 - b6,
        b3 - b7,
    ]
}

/// Core SIMD `f32x8` Sylvester FWHT over `block` of length `B in {16, 32, 64, 128}`.
///
/// Executes stages `h = 1, 2, 4` in registers and stages `h >= 8` on contiguous `f32x8` chunks
/// with zero heap allocation.
#[inline]
fn fwht_core_simd(block: &mut [f32]) {
    let (chunks, _) = block.as_chunks_mut::<WHT_SIMD_LANES>();
    for chunk in chunks.iter_mut() {
        *chunk = fwht8_array(*chunk);
    }

    let num_chunks = chunks.len();
    let mut h_chunks = 1usize;
    while h_chunks < num_chunks {
        let step = h_chunks * 2;
        for group in chunks.chunks_exact_mut(step) {
            let (lo_half, hi_half) = group.split_at_mut(h_chunks);
            for (lo_slot, hi_slot) in lo_half.iter_mut().zip(hi_half.iter_mut()) {
                let lo = f32x8::new(*lo_slot);
                let hi = f32x8::new(*hi_slot);
                *lo_slot = (lo + hi).to_array();
                *hi_slot = (lo - hi).to_array();
            }
        }
        h_chunks = step;
    }
}

#[inline]
fn rotate_block_with_scale(block: &mut [f32], inv_sqrt: f32) {
    let (val_chunks, _) = block.as_chunks_mut::<WHT_SIMD_LANES>();
    let (sign_chunks, _) = WHT_RADEMACHER_SIGNS_F32.as_chunks::<WHT_SIMD_LANES>();
    for (vc, sc) in val_chunks.iter_mut().zip(sign_chunks.iter()) {
        *vc = (f32x8::new(*vc) * f32x8::new(*sc)).to_array();
    }

    fwht_core_simd(block);

    let scale_v = f32x8::splat(inv_sqrt);
    let (out_chunks, _) = block.as_chunks_mut::<WHT_SIMD_LANES>();
    for vc in out_chunks.iter_mut() {
        *vc = (f32x8::new(*vc) * scale_v).to_array();
    }
}

#[inline]
fn unrotate_block_with_scale(block: &mut [f32], inv_sqrt: f32) {
    fwht_core_simd(block);

    let scale_v = f32x8::splat(inv_sqrt);
    let (val_chunks, _) = block.as_chunks_mut::<WHT_SIMD_LANES>();
    let (sign_chunks, _) = WHT_RADEMACHER_SIGNS_F32.as_chunks::<WHT_SIMD_LANES>();
    for (vc, sc) in val_chunks.iter_mut().zip(sign_chunks.iter()) {
        *vc = (f32x8::new(*vc) * scale_v * f32x8::new(*sc)).to_array();
    }
}

/// Applies the forward orthogonal Walsh-Hadamard rotation `R x = B^{-1/2} H_B D_s x` in place.
///
/// Requires `block.len() in {16, 32, 64, 128}`.
///
/// # Errors
///
/// Returns [`QuantError::InvalidGroupSize`] if `block.len()` is not in `{16, 32, 64, 128}`.
#[inline]
pub fn wht_rotate_block_inplace(block: &mut [f32]) -> Result<(), QuantError> {
    let Some(inv_sqrt) = wht_inv_sqrt_block(block.len()) else {
        return Err(QuantError::InvalidGroupSize(block.len()));
    };
    rotate_block_with_scale(block, inv_sqrt);
    Ok(())
}

/// Applies the inverse orthogonal Walsh-Hadamard rotation `R^T y = D_s B^{-1/2} H_B y` in place.
///
/// Since `H_B` is symmetric with `H_B^2 = B I` and `D_s^2 = I`, satisfies `R^T (R x) = x`.
/// Requires `block.len() in {16, 32, 64, 128}`.
///
/// # Errors
///
/// Returns [`QuantError::InvalidGroupSize`] if `block.len()` is not in `{16, 32, 64, 128}`.
#[inline]
pub fn wht_unrotate_block_inplace(block: &mut [f32]) -> Result<(), QuantError> {
    let Some(inv_sqrt) = wht_inv_sqrt_block(block.len()) else {
        return Err(QuantError::InvalidGroupSize(block.len()));
    };
    unrotate_block_with_scale(block, inv_sqrt);
    Ok(())
}

/// Applies [`wht_rotate_block_inplace`] to every contiguous `block_size`-element chunk of `row`.
///
/// # Errors
///
/// Returns [`QuantError::InvalidGroupSize`] if `block_size` is not in `{16, 32, 64, 128}`, or
/// [`QuantError::DimensionMismatch`] if `row.is_empty()` or `!row.len().is_multiple_of(block_size)`.
#[inline]
pub fn wht_rotate_row_inplace(row: &mut [f32], block_size: usize) -> Result<(), QuantError> {
    let inv_sqrt = validate_wht_block_size(row.len(), block_size)?;
    for block in row.chunks_exact_mut(block_size) {
        rotate_block_with_scale(block, inv_sqrt);
    }
    Ok(())
}

/// Applies [`wht_unrotate_block_inplace`] to every contiguous `block_size`-element chunk of `row`.
///
/// # Errors
///
/// Returns [`QuantError::InvalidGroupSize`] if `block_size` is not in `{16, 32, 64, 128}`, or
/// [`QuantError::DimensionMismatch`] if `row.is_empty()` or `!row.len().is_multiple_of(block_size)`.
#[inline]
pub fn wht_unrotate_row_inplace(row: &mut [f32], block_size: usize) -> Result<(), QuantError> {
    let inv_sqrt = validate_wht_block_size(row.len(), block_size)?;
    for block in row.chunks_exact_mut(block_size) {
        unrotate_block_with_scale(block, inv_sqrt);
    }
    Ok(())
}

/// Frozen per-channel key / latent DC-mean vector `mu` for a layer (`docs/design/numerics_and_quant.md` §6.12).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhtKeyDcMean {
    /// Flattened row dimension (`num_kv_heads * head_dim` for GQA, `kv_lora_rank` for MLA).
    pub row_dim: usize,
    /// Per-channel mean values in `f32` of length `row_dim`.
    pub mean: Vec<f32>,
}

impl WhtKeyDcMean {
    /// Estimates the per-channel DC mean across `[num_tokens, row_dim]` key rows.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError`] if `row_dim == 0`, `keys` is empty, or `keys.len()` is not a multiple of `row_dim`.
    pub fn from_keys(keys: &[f32], row_dim: usize) -> Result<Self, QuantError> {
        let mean = compute_key_dc_mean(keys, row_dim)?;
        Ok(Self { row_dim, mean })
    }

    /// Returns a borrow of the full row DC-mean slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.mean
    }

    /// Returns the `head_dim`-element slice for `kv_head`.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError::SliceBounds`] if `(kv_head + 1) * head_dim > self.mean.len()`.
    pub fn head_slice(&self, kv_head: usize, head_dim: usize) -> Result<&[f32], QuantError> {
        let start = kv_head.saturating_mul(head_dim);
        let end = start.saturating_add(head_dim);
        self.mean.get(start..end).ok_or_else(|| {
            QuantError::SliceBounds(format!(
                "WhtKeyDcMean head slice {start}..{end} out of bounds for row_dim {}",
                self.row_dim
            ))
        })
    }
}

/// Computes the exact per-channel DC mean `mu[d] = (1/T) sum_{t=0..T-1} keys[t * row_dim + d]`.
///
/// Accumulates in `f64` for numerical stability over long calibration prefixes.
///
/// # Errors
///
/// Returns [`QuantError::InvalidInput`] if `row_dim == 0` or `keys` is empty, or
/// [`QuantError::DimensionMismatch`] if `!keys.len().is_multiple_of(row_dim)`.
pub fn compute_key_dc_mean(keys: &[f32], row_dim: usize) -> Result<Vec<f32>, QuantError> {
    if row_dim == 0 || keys.is_empty() {
        return Err(QuantError::InvalidInput(format!(
            "compute_key_dc_mean requires non-empty keys (len={}) and non-zero row_dim ({row_dim})",
            keys.len()
        )));
    }
    if !keys.len().is_multiple_of(row_dim) {
        return Err(QuantError::DimensionMismatch(format!(
            "keys length {} is not a multiple of row_dim {row_dim}",
            keys.len()
        )));
    }
    let rows = keys.chunks_exact(row_dim);
    let num_rows = u32::try_from(rows.len())
        .map_err(|err| QuantError::CastError(format!("key row count overflow: {err}")))?;
    let mut acc = vec![0.0f64; row_dim];
    for row in rows {
        for (slot, &val) in acc.iter_mut().zip(row.iter()) {
            *slot += f64::from(val);
        }
    }
    let inv = 1.0f64 / f64::from(num_rows);
    Ok(acc
        .iter()
        .map(|&s| f64_to_f32_lossy(s * inv, 0.0))
        .collect())
}

/// Computes the per-head DC-mean query bias `q_head · dc_mean_head`.
#[inline]
#[must_use]
pub fn fold_dc_mean_query_bias(q_head: &[f32], dc_mean_head: &[f32]) -> f32 {
    let len = q_head.len().min(dc_mean_head.len());
    let (Some(q_s), Some(m_s)) = (q_head.get(..len), dc_mean_head.get(..len)) else {
        return 0.0;
    };
    let (q_chunks, q_tail) = q_s.as_chunks::<WHT_SIMD_LANES>();
    let (m_chunks, m_tail) = m_s.as_chunks::<WHT_SIMD_LANES>();
    let mut acc = f32x8::ZERO;
    for (qc, mc) in q_chunks.iter().zip(m_chunks.iter()) {
        acc += f32x8::new(*qc) * f32x8::new(*mc);
    }
    let mut sum = acc.reduce_add();
    for (&qv, &mv) in q_tail.iter().zip(m_tail.iter()) {
        sum += qv * mv;
    }
    sum
}

/// Folds the key DC-mean query bias into an explicit attention-sink logit: `sink_logit - q_dot_mu * attn_scale`.
///
/// By softmax shift-invariance, subtracting `q_dot_mu * attn_scale` from the unshifted sink logit
/// is identical to adding `q_dot_mu * attn_scale` to every key logit.
#[inline]
#[must_use]
pub fn fold_dc_mean_into_sink_logit(sink_logit: f32, q_dot_mu: f32, attn_scale: f32) -> f32 {
    sink_logit - q_dot_mu * attn_scale
}

/// Copies `values` (optionally subtracting `dc_mean`) into `rot_scratch` and applies the forward WHT.
pub(crate) fn apply_dc_sub_and_rotate(
    values: &[f32],
    dc_mean: Option<&[f32]>,
    block_size: usize,
    rot_scratch: &mut [f32],
) -> Result<(), QuantError> {
    let dim = values.len();
    ensure_wht_block_size(dim, block_size)?;
    let actual_len = rot_scratch.len();
    let dst = rot_scratch.get_mut(..dim).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "rot_scratch too small: got {actual_len}, need {dim}"
        ))
    })?;
    if let Some(mu) = dc_mean {
        if mu.len() != dim {
            return Err(QuantError::DimensionMismatch(format!(
                "dc_mean length {} != values length {dim}",
                mu.len()
            )));
        }
        let (v_chunks, v_tail) = values.as_chunks::<WHT_SIMD_LANES>();
        let (m_chunks, m_tail) = mu.as_chunks::<WHT_SIMD_LANES>();
        let (d_chunks, d_tail) = dst.as_chunks_mut::<WHT_SIMD_LANES>();
        for ((vc, mc), dc) in v_chunks
            .iter()
            .zip(m_chunks.iter())
            .zip(d_chunks.iter_mut())
        {
            *dc = (f32x8::new(*vc) - f32x8::new(*mc)).to_array();
        }
        for ((&v, &m), d) in v_tail.iter().zip(m_tail.iter()).zip(d_tail.iter_mut()) {
            *d = v - m;
        }
    } else {
        dst.copy_from_slice(values);
    }
    wht_rotate_row_inplace(dst, block_size)
}

/// Quantizes one `<= 32`-element rotated sub-block into `(bf16_scale_bits, [u32; 4])`.
///
/// When `lsq_refine == true`, performs the exact 1-step least-squares scale refinement
/// `sigma_1 = (sum x_i g(c_i)) / (sum g(c_i)^2)` before rounding to `bf16` and re-assigning codes.
#[inline]
fn quantize_kv4_subblock(
    sub: &[f32],
    lsq_refine: bool,
) -> Result<(u16, [u32; WHT_KV4_WORDS_PER_SUBBLOCK]), QuantError> {
    if sub.is_empty() {
        return Ok((0, [0; WHT_KV4_WORDS_PER_SUBBLOCK]));
    }
    let mut sum_sq = 0.0f32;
    for &x in sub {
        sum_sq += x * x;
    }
    let sub_len = u16::try_from(sub.len())
        .map_err(|err| QuantError::CastError(format!("subblock length overflow: {err}")))?;
    let inv_len = 1.0f32 / f32::from(sub_len);
    let sigma_0 = (sum_sq * inv_len).sqrt();
    if sigma_0 == 0.0 || !sigma_0.is_finite() {
        return Ok((0, [0; WHT_KV4_WORDS_PER_SUBBLOCK]));
    }

    let raw_scale = if lsq_refine {
        let inv_sigma_0 = 1.0f32 / sigma_0;
        let mut numer = 0.0f32;
        let mut denom = 0.0f32;
        for &x in sub {
            let code = quantize_gauss4_unit(x * inv_sigma_0);
            numer += x * decode_gauss4(code);
            denom += decode_gauss4_sq(code);
        }
        if denom > 0.0 {
            (numer / denom).max(0.0)
        } else {
            0.0
        }
    } else {
        sigma_0
    };

    let scale_bits = f32_to_bf16_bits(raw_scale);
    let scale = bf16_bits_to_f32(scale_bits);
    if scale == 0.0 {
        return Ok((0, [0; WHT_KV4_WORDS_PER_SUBBLOCK]));
    }
    let inv_scale = 1.0f32 / scale;
    let mut words = [0u32; WHT_KV4_WORDS_PER_SUBBLOCK];
    for (w_idx, slot) in words.iter_mut().enumerate() {
        let base = w_idx * WHT_SIMD_LANES;
        let mut packed = 0u32;
        let mut shift = 0u32;
        for lane in 0..WHT_SIMD_LANES {
            let x = match sub.get(base + lane) {
                Some(&val) => val,
                None => 0.0,
            };
            let code = u32::from(quantize_gauss4_unit(x * inv_scale));
            packed |= code << shift;
            shift += NIBBLE_SHIFT;
        }
        *slot = packed;
    }
    Ok((scale_bits, words))
}

/// Packs a pre-rotated vector `rot` into `WHT-KV4` superblock words (`9` `u32` words / `64` elems).
fn pack_kv4_from_rotated_impl(
    rot: &[f32],
    out_kv4_words: &mut [u32],
    lsq_refine: bool,
) -> Result<(), QuantError> {
    let required = wht_kv4_words_for_elements(rot.len());
    let actual_words = out_kv4_words.len();
    let dst = out_kv4_words.get_mut(..required).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "WHT-KV4 output too small: got {actual_words} words, need {required} for {} elements",
            rot.len()
        ))
    })?;
    if rot.is_empty() {
        return Ok(());
    }
    let (dst_sbs, _) = dst.as_chunks_mut::<WHT_KV4_WORDS_PER_SUPERBLOCK>();
    for (sb_elems, sb_dst) in rot.chunks(WHT_KV4_SUPERBLOCK_ELEMS).zip(dst_sbs.iter_mut()) {
        let split = sb_elems.len().min(WHT_KV4_SUBBLOCK_ELEMS);
        let (sub0, sub1) = sb_elems.split_at(split);
        let (s0, [w0_0, w0_1, w0_2, w0_3]) = quantize_kv4_subblock(sub0, lsq_refine)?;
        let (s1, [w1_0, w1_1, w1_2, w1_3]) = quantize_kv4_subblock(sub1, lsq_refine)?;
        *sb_dst = [
            u32::from(s0) | (u32::from(s1) << BF16_SIGN_SHIFT),
            w0_0,
            w0_1,
            w0_2,
            w0_3,
            w1_0,
            w1_1,
            w1_2,
            w1_3,
        ];
    }
    Ok(())
}

/// Packs a pre-rotated vector `rot` into `WHT-KV4` superblocks with 1-step least-squares scale refinement.
///
/// # Errors
///
/// Returns [`QuantError::SliceBounds`] if `out_kv4_words` is smaller than `wht_kv4_words_for_elements(rot.len())`.
pub fn pack_wht_kv4_from_rotated(rot: &[f32], out_kv4_words: &mut [u32]) -> Result<(), QuantError> {
    pack_kv4_from_rotated_impl(rot, out_kv4_words, true)
}

/// Packs `values` into `WHT-KV4` using initial RMS sub-block scales without least-squares refinement.
///
/// Exposed for ablation and diagnostic comparisons against [`pack_wht_kv4_row`].
///
/// # Errors
///
/// Returns [`QuantError`] on invalid `block_size`, `dc_mean` mismatch, or undersized `out_words`.
pub fn pack_wht_kv4_row_rms_only(
    values: &[f32],
    dc_mean: Option<&[f32]>,
    block_size: usize,
    out_words: &mut [u32],
) -> Result<(), QuantError> {
    ensure_wht_block_size(values.len(), block_size)?;
    if values.len() <= WHT_STACK_SCRATCH_ELEMS {
        let mut stack_buf = [0.0f32; WHT_STACK_SCRATCH_ELEMS];
        let scratch = stack_buf.get_mut(..values.len()).ok_or_else(|| {
            QuantError::SliceBounds(format!("stack scratch smaller than {}", values.len()))
        })?;
        apply_dc_sub_and_rotate(values, dc_mean, block_size, scratch)?;
        pack_kv4_from_rotated_impl(scratch, out_words, false)
    } else {
        let mut heap_buf = vec![0.0f32; values.len()];
        apply_dc_sub_and_rotate(values, dc_mean, block_size, &mut heap_buf)?;
        pack_kv4_from_rotated_impl(&heap_buf, out_words, false)
    }
}

/// Zero-allocation hot path: rotates `values` into caller-supplied `rot_scratch` and emits `WHT-KV4`
/// plus an optional `WHT-2bit` sketch from the same single WHT pass.
///
/// On return, `rot_scratch[..values.len()]` holds the exact rotated vector `R(values - dc_mean)`,
/// ready for optional page centroid accumulation with zero extra work.
///
/// # Errors
///
/// Returns [`QuantError`] if `block_size` is invalid, `dc_mean` length mismatches `values`,
/// or any output buffer is undersized.
pub fn pack_wht_kv4_and_sketch_into_rotated(
    values: &[f32],
    dc_mean: Option<&[f32]>,
    block_size: usize,
    rot_scratch: &mut [f32],
    out_kv4_words: &mut [u32],
    out_sketch_words: Option<&mut [u32]>,
) -> Result<(), QuantError> {
    let dim = values.len();
    apply_dc_sub_and_rotate(values, dc_mean, block_size, rot_scratch)?;
    let rot = rot_scratch.get(..dim).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "rot_scratch too small: got {}, need {dim}",
            rot_scratch.len()
        ))
    })?;
    pack_wht_kv4_from_rotated(rot, out_kv4_words)?;
    if let Some(sketch_dst) = out_sketch_words {
        pack_wht_2bit_sketch_from_rotated(rot, sketch_dst)?;
    }
    Ok(())
}

/// Packs a single row of `values` into `WHT-KV4` words (subtracting optional `dc_mean`).
///
/// # Errors
///
/// Returns [`QuantError`] if `block_size` is invalid, `dc_mean` length mismatches `values`,
/// or `out_words` is smaller than `wht_kv4_words_for_elements(values.len())`.
pub fn pack_wht_kv4_row(
    values: &[f32],
    dc_mean: Option<&[f32]>,
    block_size: usize,
    out_words: &mut [u32],
) -> Result<(), QuantError> {
    ensure_wht_block_size(values.len(), block_size)?;
    if values.len() <= WHT_STACK_SCRATCH_ELEMS {
        let mut stack_buf = [0.0f32; WHT_STACK_SCRATCH_ELEMS];
        let scratch = stack_buf.get_mut(..values.len()).ok_or_else(|| {
            QuantError::SliceBounds(format!("stack scratch smaller than {}", values.len()))
        })?;
        pack_wht_kv4_and_sketch_into_rotated(values, dc_mean, block_size, scratch, out_words, None)
    } else {
        let mut heap_buf = vec![0.0f32; values.len()];
        pack_wht_kv4_and_sketch_into_rotated(
            values,
            dc_mean,
            block_size,
            &mut heap_buf,
            out_words,
            None,
        )
    }
}

/// Jointly packs both `WHT-KV4` and `WHT-2bit` sketch words from a single WHT rotation of `values`.
///
/// # Errors
///
/// Returns [`QuantError`] if `block_size` is invalid, `dc_mean` length mismatches `values`,
/// or either output slice is undersized.
pub fn pack_wht_kv4_row_with_sketch(
    values: &[f32],
    dc_mean: Option<&[f32]>,
    block_size: usize,
    out_kv4_words: &mut [u32],
    out_sketch_words: &mut [u32],
) -> Result<(), QuantError> {
    ensure_wht_block_size(values.len(), block_size)?;
    if values.len() <= WHT_STACK_SCRATCH_ELEMS {
        let mut stack_buf = [0.0f32; WHT_STACK_SCRATCH_ELEMS];
        let scratch = stack_buf.get_mut(..values.len()).ok_or_else(|| {
            QuantError::SliceBounds(format!("stack scratch smaller than {}", values.len()))
        })?;
        pack_wht_kv4_and_sketch_into_rotated(
            values,
            dc_mean,
            block_size,
            scratch,
            out_kv4_words,
            Some(out_sketch_words),
        )
    } else {
        let mut heap_buf = vec![0.0f32; values.len()];
        pack_wht_kv4_and_sketch_into_rotated(
            values,
            dc_mean,
            block_size,
            &mut heap_buf,
            out_kv4_words,
            Some(out_sketch_words),
        )
    }
}

/// Dequantizes packed `WHT-KV4` words directly into rotated space (without inverse WHT or DC mean).
///
/// # Errors
///
/// Returns [`QuantError::SliceBounds`] if `words` is smaller than `wht_kv4_words_for_elements(out_rot.len())`.
pub fn dequant_wht_kv4_rotated(words: &[u32], out_rot: &mut [f32]) -> Result<(), QuantError> {
    let num_elements = out_rot.len();
    let required = wht_kv4_words_for_elements(num_elements);
    let src = words.get(..required).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "WHT-KV4 input too small: got {} words, need {required} for {num_elements} elements",
            words.len()
        ))
    })?;
    let (src_sbs, _) = src.as_chunks::<WHT_KV4_WORDS_PER_SUPERBLOCK>();
    for (&[scale_word, w0, w1, w2, w3, w4, w5, w6, w7], sb_out) in src_sbs
        .iter()
        .zip(out_rot.chunks_mut(WHT_KV4_SUPERBLOCK_ELEMS))
    {
        let s0 = bf16_bits_to_f32((scale_word & LOW_U16_MASK) as u16);
        let s1 = bf16_bits_to_f32((scale_word >> BF16_SIGN_SHIFT) as u16);
        let scaled_words = [
            (s0, w0),
            (s0, w1),
            (s0, w2),
            (s0, w3),
            (s1, w4),
            (s1, w5),
            (s1, w6),
            (s1, w7),
        ];
        let (dst_chunks, dst_rem) = sb_out.as_chunks_mut::<WHT_SIMD_LANES>();
        for (&(scale, packed), dst8) in scaled_words.iter().zip(dst_chunks.iter_mut()) {
            *dst8 = [
                scale * decode_gauss4((packed & NIBBLE_MASK_U32) as u8),
                scale * decode_gauss4(((packed >> 4) & NIBBLE_MASK_U32) as u8),
                scale * decode_gauss4(((packed >> 8) & NIBBLE_MASK_U32) as u8),
                scale * decode_gauss4(((packed >> 12) & NIBBLE_MASK_U32) as u8),
                scale * decode_gauss4(((packed >> 16) & NIBBLE_MASK_U32) as u8),
                scale * decode_gauss4(((packed >> 20) & NIBBLE_MASK_U32) as u8),
                scale * decode_gauss4(((packed >> 24) & NIBBLE_MASK_U32) as u8),
                scale * decode_gauss4(((packed >> 28) & NIBBLE_MASK_U32) as u8),
            ];
        }
        if !dst_rem.is_empty()
            && let Some(&(scale, packed)) = scaled_words.get(dst_chunks.len())
        {
            let mut shift = 0u32;
            for slot in dst_rem {
                *slot = scale * decode_gauss4(((packed >> shift) & NIBBLE_MASK_U32) as u8);
                shift += NIBBLE_SHIFT;
            }
        }
    }
    Ok(())
}

/// Unpacks a `WHT-KV4` row back into the original activation domain (`R^T x_hat + dc_mean`).
///
/// # Errors
///
/// Returns [`QuantError`] if `block_size` is invalid, `words` or `out` is undersized,
/// or `dc_mean` length mismatches `num_elements`.
pub fn unpack_wht_kv4_row(
    words: &[u32],
    dc_mean: Option<&[f32]>,
    num_elements: usize,
    block_size: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    ensure_wht_block_size(num_elements, block_size)?;
    let actual_len = out.len();
    let dst = out.get_mut(..num_elements).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "WHT-KV4 unpack output too small: got {actual_len}, need {num_elements}"
        ))
    })?;
    if let Some(mu) = dc_mean
        && mu.len() != num_elements
    {
        return Err(QuantError::DimensionMismatch(format!(
            "dc_mean length {} != num_elements {num_elements}",
            mu.len()
        )));
    }
    dequant_wht_kv4_rotated(words, dst)?;
    wht_unrotate_row_inplace(dst, block_size)?;
    if let Some(mu) = dc_mean {
        let (d_chunks, d_tail) = dst.as_chunks_mut::<WHT_SIMD_LANES>();
        let (m_chunks, m_tail) = mu.as_chunks::<WHT_SIMD_LANES>();
        for (dc, mc) in d_chunks.iter_mut().zip(m_chunks.iter()) {
            *dc = (f32x8::new(*dc) + f32x8::new(*mc)).to_array();
        }
        for (d, &m) in d_tail.iter_mut().zip(m_tail.iter()) {
            *d += m;
        }
    }
    Ok(())
}

#[inline]
fn dot_kv4_word(q8: &[f32; WHT_SIMD_LANES], packed: u32) -> f32 {
    q8[0] * decode_gauss4((packed & NIBBLE_MASK_U32) as u8)
        + q8[1] * decode_gauss4(((packed >> 4) & NIBBLE_MASK_U32) as u8)
        + q8[2] * decode_gauss4(((packed >> 8) & NIBBLE_MASK_U32) as u8)
        + q8[3] * decode_gauss4(((packed >> 12) & NIBBLE_MASK_U32) as u8)
        + q8[4] * decode_gauss4(((packed >> 16) & NIBBLE_MASK_U32) as u8)
        + q8[5] * decode_gauss4(((packed >> 20) & NIBBLE_MASK_U32) as u8)
        + q8[6] * decode_gauss4(((packed >> 24) & NIBBLE_MASK_U32) as u8)
        + q8[7] * decode_gauss4(((packed >> 28) & NIBBLE_MASK_U32) as u8)
}

/// Computes the fast zero-WHT inner product `q_rot · k_hat_rot` in rotated space.
///
/// Unrolls 8-lane nibble decodes per `u32` word and multiplies by each `bf16` sub-block scale
/// only once per `32` elements.
#[inline]
#[must_use]
pub fn dot_wht_kv4_prerotated(q_rot: &[f32], kv4_words: &[u32]) -> f32 {
    let mut total = 0.0f32;
    let (q_sbs, q_tail) = q_rot.as_chunks::<WHT_KV4_SUPERBLOCK_ELEMS>();
    let (w_sbs, _) = kv4_words.as_chunks::<WHT_KV4_WORDS_PER_SUPERBLOCK>();

    for (q64, &[scale_word, w0, w1, w2, w3, w4, w5, w6, w7]) in q_sbs.iter().zip(w_sbs.iter()) {
        let s0 = bf16_bits_to_f32((scale_word & LOW_U16_MASK) as u16);
        let s1 = bf16_bits_to_f32((scale_word >> BF16_SIGN_SHIFT) as u16);
        let (q8s, _) = q64.as_chunks::<WHT_SIMD_LANES>();
        if let [q0, q1, q2, q3, q4, q5, q6, q7] = q8s {
            let sub0_dot = dot_kv4_word(q0, w0)
                + dot_kv4_word(q1, w1)
                + dot_kv4_word(q2, w2)
                + dot_kv4_word(q3, w3);
            let sub1_dot = dot_kv4_word(q4, w4)
                + dot_kv4_word(q5, w5)
                + dot_kv4_word(q6, w6)
                + dot_kv4_word(q7, w7);
            total += s0 * sub0_dot + s1 * sub1_dot;
        }
    }

    if !q_tail.is_empty()
        && let Some(&[scale_word, w0, w1, w2, w3, w4, w5, w6, w7]) = kv4_words
            .get(q_sbs.len() * WHT_KV4_WORDS_PER_SUPERBLOCK..)
            .and_then(<[u32]>::first_chunk::<WHT_KV4_WORDS_PER_SUPERBLOCK>)
    {
        let s0 = bf16_bits_to_f32((scale_word & LOW_U16_MASK) as u16);
        let s1 = bf16_bits_to_f32((scale_word >> BF16_SIGN_SHIFT) as u16);
        let scaled_words = [
            (s0, w0),
            (s0, w1),
            (s0, w2),
            (s0, w3),
            (s1, w4),
            (s1, w5),
            (s1, w6),
            (s1, w7),
        ];
        let (q8s, q_rem) = q_tail.as_chunks::<WHT_SIMD_LANES>();
        for (q8, &(scale, packed)) in q8s.iter().zip(scaled_words.iter()) {
            total += scale * dot_kv4_word(q8, packed);
        }
        if !q_rem.is_empty()
            && let Some(&(scale, packed)) = scaled_words.get(q8s.len())
        {
            let mut shift = 0u32;
            for &qv in q_rem {
                total += scale * qv * decode_gauss4(((packed >> shift) & NIBBLE_MASK_U32) as u8);
                shift += NIBBLE_SHIFT;
            }
        }
    }
    total
}

#[inline]
fn axpy_kv4_word(ws: f32, packed: u32, dst8: &mut [f32; WHT_SIMD_LANES]) {
    dst8[0] += ws * decode_gauss4((packed & NIBBLE_MASK_U32) as u8);
    dst8[1] += ws * decode_gauss4(((packed >> 4) & NIBBLE_MASK_U32) as u8);
    dst8[2] += ws * decode_gauss4(((packed >> 8) & NIBBLE_MASK_U32) as u8);
    dst8[3] += ws * decode_gauss4(((packed >> 12) & NIBBLE_MASK_U32) as u8);
    dst8[4] += ws * decode_gauss4(((packed >> 16) & NIBBLE_MASK_U32) as u8);
    dst8[5] += ws * decode_gauss4(((packed >> 20) & NIBBLE_MASK_U32) as u8);
    dst8[6] += ws * decode_gauss4(((packed >> 24) & NIBBLE_MASK_U32) as u8);
    dst8[7] += ws * decode_gauss4(((packed >> 28) & NIBBLE_MASK_U32) as u8);
}

/// Accumulates `acc_rot += weight * v_hat_rot` directly in rotated space with zero per-token WHT.
#[inline]
pub fn axpy_wht_kv4_rotated(weight: f32, kv4_words: &[u32], acc_rot: &mut [f32]) {
    let (acc_sbs, acc_tail) = acc_rot.as_chunks_mut::<WHT_KV4_SUPERBLOCK_ELEMS>();
    let (w_sbs, _) = kv4_words.as_chunks::<WHT_KV4_WORDS_PER_SUPERBLOCK>();

    for (acc64, &[scale_word, w0, w1, w2, w3, w4, w5, w6, w7]) in
        acc_sbs.iter_mut().zip(w_sbs.iter())
    {
        let ws0 = weight * bf16_bits_to_f32((scale_word & LOW_U16_MASK) as u16);
        let ws1 = weight * bf16_bits_to_f32((scale_word >> BF16_SIGN_SHIFT) as u16);
        let (a8s, _) = acc64.as_chunks_mut::<WHT_SIMD_LANES>();
        if let [a0, a1, a2, a3, a4, a5, a6, a7] = a8s {
            axpy_kv4_word(ws0, w0, a0);
            axpy_kv4_word(ws0, w1, a1);
            axpy_kv4_word(ws0, w2, a2);
            axpy_kv4_word(ws0, w3, a3);
            axpy_kv4_word(ws1, w4, a4);
            axpy_kv4_word(ws1, w5, a5);
            axpy_kv4_word(ws1, w6, a6);
            axpy_kv4_word(ws1, w7, a7);
        }
    }

    if !acc_tail.is_empty()
        && let Some(&[scale_word, w0, w1, w2, w3, w4, w5, w6, w7]) = kv4_words
            .get(acc_sbs.len() * WHT_KV4_WORDS_PER_SUPERBLOCK..)
            .and_then(<[u32]>::first_chunk::<WHT_KV4_WORDS_PER_SUPERBLOCK>)
    {
        let ws0 = weight * bf16_bits_to_f32((scale_word & LOW_U16_MASK) as u16);
        let ws1 = weight * bf16_bits_to_f32((scale_word >> BF16_SIGN_SHIFT) as u16);
        let scaled_words = [
            (ws0, w0),
            (ws0, w1),
            (ws0, w2),
            (ws0, w3),
            (ws1, w4),
            (ws1, w5),
            (ws1, w6),
            (ws1, w7),
        ];
        let (a8s, a_rem) = acc_tail.as_chunks_mut::<WHT_SIMD_LANES>();
        for (a8, &(ws, packed)) in a8s.iter_mut().zip(scaled_words.iter()) {
            axpy_kv4_word(ws, packed, a8);
        }
        if !a_rem.is_empty()
            && let Some(&(ws, packed)) = scaled_words.get(a8s.len())
        {
            let mut shift = 0u32;
            for slot in a_rem {
                *slot += ws * decode_gauss4(((packed >> shift) & NIBBLE_MASK_U32) as u8);
                shift += NIBBLE_SHIFT;
            }
        }
    }
}

//! Training-free `WHT-2bit` page sketches, Top-K page selection, and `bf16` page centroids (`Track L197`).
//!
//! Encodes pre-rotated key vectors at `0.28125 B/elem` (`9` `u32` words per `128` elements,
//! `5` `u32` words for a trailing `64`-element sub-block) using the exact 4-level `N(0, 1)`
//! Lloyd-Max codebook, and provides deterministic page scoring and `+ ln(page_len)` centroid math.

use core::cmp::Ordering;

pub use flm_common::policy::{
    WHT_SKETCH_BYTES_PER_SUPERBLOCK, WHT_SKETCH_HALF_SUPERBLOCK_WORDS, WHT_SKETCH_SUBBLOCK_ELEMS,
    WHT_SKETCH_SUPERBLOCK_ELEMS, WHT_SKETCH_WORDS_PER_SUBBLOCK, WHT_SKETCH_WORDS_PER_SUPERBLOCK,
    wht_sketch_2bit_bytes_for_elements, wht_sketch_2bit_words_for_elements,
};
use flm_common::sampling::f64_to_f32_lossy;
use serde::{Deserialize, Serialize};

pub use super::tables::{
    GAUSS_LLOYD_MAX_2BIT_CODEBOOK, GAUSS_LLOYD_MAX_2BIT_POS, GAUSS_LLOYD_MAX_2BIT_THRESH,
    decode_gauss2, quantize_gauss2_unit,
};
use super::{
    WHT_STACK_SCRATCH_ELEMS, apply_dc_sub_and_rotate, dequant_wht_kv4_rotated,
    tables::ensure_wht_block_size,
};
use crate::{
    convert::{BF16_SIGN_SHIFT, bf16_bits_to_f32, f32_to_bf16_bits},
    error::QuantError,
};

/// Number of 2-bit codes packed into each `u32` word (`16`).
pub const WHT_SKETCH_CODES_PER_WORD: usize = 16;

/// Bit width of each sketch code (`2`).
const SKETCH_CODE_BITS: u32 = 2;

/// Low 16-bit mask for extracting packed `bf16` scale words.
const LOW_U16_MASK: u32 = 0xFFFF;

/// Packs a single `<= 64`-element pre-rotated sub-block into `(bf16_scale_bits, [u32; 4])`.
#[inline]
fn quantize_sketch_subblock(
    sub: &[f32],
) -> Result<(u16, [u32; WHT_SKETCH_WORDS_PER_SUBBLOCK]), QuantError> {
    if sub.is_empty() {
        return Ok((0, [0; WHT_SKETCH_WORDS_PER_SUBBLOCK]));
    }
    let mut sum_sq = 0.0f32;
    for &x in sub {
        sum_sq += x * x;
    }
    let sub_len = u16::try_from(sub.len())
        .map_err(|err| QuantError::CastError(format!("sketch subblock length overflow: {err}")))?;
    let inv_len = 1.0f32 / f32::from(sub_len);
    let sigma = (sum_sq * inv_len).sqrt();
    if sigma == 0.0 || !sigma.is_finite() {
        return Ok((0, [0; WHT_SKETCH_WORDS_PER_SUBBLOCK]));
    }
    let scale_bits = f32_to_bf16_bits(sigma);
    let scale = bf16_bits_to_f32(scale_bits);
    if scale == 0.0 {
        return Ok((0, [0; WHT_SKETCH_WORDS_PER_SUBBLOCK]));
    }
    let inv_scale = 1.0f32 / scale;
    let mut words = [0u32; WHT_SKETCH_WORDS_PER_SUBBLOCK];
    for (w_idx, slot) in words.iter_mut().enumerate() {
        let base = w_idx * WHT_SKETCH_CODES_PER_WORD;
        let mut packed = 0u32;
        let mut shift = 0u32;
        for lane in 0..WHT_SKETCH_CODES_PER_WORD {
            let x = match sub.get(base + lane) {
                Some(&val) => val,
                None => 0.0,
            };
            let code = u32::from(quantize_gauss2_unit(x * inv_scale));
            packed |= code << shift;
            shift += SKETCH_CODE_BITS;
        }
        *slot = packed;
    }
    Ok((scale_bits, words))
}

/// Packs a pre-rotated vector `rot` into `WHT-2bit` sketch words (`9` words / `128` elems, `5` words / `64` tail).
///
/// # Errors
///
/// Returns [`QuantError::SliceBounds`] if `out_sketch_words.len() < wht_sketch_2bit_words_for_elements(rot.len())`.
pub fn pack_wht_2bit_sketch_from_rotated(
    rot: &[f32],
    out_sketch_words: &mut [u32],
) -> Result<(), QuantError> {
    let required = wht_sketch_2bit_words_for_elements(rot.len());
    let actual_words = out_sketch_words.len();
    let dst = out_sketch_words.get_mut(..required).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "WHT-2bit sketch output too small: got {actual_words} words, need {required} for {} elements",
            rot.len()
        ))
    })?;
    if rot.is_empty() {
        return Ok(());
    }

    let (rot_sbs, rot_tail) = rot.as_chunks::<WHT_SKETCH_SUPERBLOCK_ELEMS>();
    let full_words = rot_sbs.len() * WHT_SKETCH_WORDS_PER_SUPERBLOCK;
    let (dst_full, dst_tail) = dst.split_at_mut(full_words);
    let (dst_sbs, _) = dst_full.as_chunks_mut::<WHT_SKETCH_WORDS_PER_SUPERBLOCK>();
    for (sb_rot, sb_dst) in rot_sbs.iter().zip(dst_sbs.iter_mut()) {
        let (sub0, sub1) = sb_rot.split_at(WHT_SKETCH_SUBBLOCK_ELEMS);
        let (s0, [w0_0, w0_1, w0_2, w0_3]) = quantize_sketch_subblock(sub0)?;
        let (s1, [w1_0, w1_1, w1_2, w1_3]) = quantize_sketch_subblock(sub1)?;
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

    if !rot_tail.is_empty() {
        if rot_tail.len() <= WHT_SKETCH_SUBBLOCK_ELEMS {
            let (s0, [w0_0, w0_1, w0_2, w0_3]) = quantize_sketch_subblock(rot_tail)?;
            let [d_scale, d0, d1, d2, d3] = dst_tail else {
                return Err(QuantError::SliceBounds(format!(
                    "WHT-2bit half-superblock tail length mismatch: got {}, expected {WHT_SKETCH_HALF_SUPERBLOCK_WORDS}",
                    dst_tail.len()
                )));
            };
            *d_scale = u32::from(s0);
            *d0 = w0_0;
            *d1 = w0_1;
            *d2 = w0_2;
            *d3 = w0_3;
        } else {
            let (sub0, sub1) = rot_tail.split_at(WHT_SKETCH_SUBBLOCK_ELEMS);
            let (s0, [w0_0, w0_1, w0_2, w0_3]) = quantize_sketch_subblock(sub0)?;
            let (s1, [w1_0, w1_1, w1_2, w1_3]) = quantize_sketch_subblock(sub1)?;
            let [d_scale, d0, d1, d2, d3, d4, d5, d6, d7] = dst_tail else {
                return Err(QuantError::SliceBounds(format!(
                    "WHT-2bit superblock tail length mismatch: got {}, expected {WHT_SKETCH_WORDS_PER_SUPERBLOCK}",
                    dst_tail.len()
                )));
            };
            *d_scale = u32::from(s0) | (u32::from(s1) << BF16_SIGN_SHIFT);
            *d0 = w0_0;
            *d1 = w0_1;
            *d2 = w0_2;
            *d3 = w0_3;
            *d4 = w1_0;
            *d5 = w1_1;
            *d6 = w1_2;
            *d7 = w1_3;
        }
    }
    Ok(())
}

/// Rotates `values` (optionally subtracting `dc_mean`) and packs a `WHT-2bit` sketch row.
///
/// # Errors
///
/// Returns [`QuantError`] if `block_size` is invalid, `dc_mean` length mismatches `values`,
/// or `out_sketch_words` is smaller than `wht_sketch_2bit_words_for_elements(values.len())`.
pub fn pack_wht_2bit_sketch_row(
    values: &[f32],
    dc_mean: Option<&[f32]>,
    block_size: usize,
    out_sketch_words: &mut [u32],
) -> Result<(), QuantError> {
    ensure_wht_block_size(values.len(), block_size)?;
    if values.len() <= WHT_STACK_SCRATCH_ELEMS {
        let mut stack_buf = [0.0f32; WHT_STACK_SCRATCH_ELEMS];
        let scratch = stack_buf.get_mut(..values.len()).ok_or_else(|| {
            QuantError::SliceBounds(format!("stack scratch smaller than {}", values.len()))
        })?;
        apply_dc_sub_and_rotate(values, dc_mean, block_size, scratch)?;
        pack_wht_2bit_sketch_from_rotated(scratch, out_sketch_words)
    } else {
        let mut heap_buf = vec![0.0f32; values.len()];
        apply_dc_sub_and_rotate(values, dc_mean, block_size, &mut heap_buf)?;
        pack_wht_2bit_sketch_from_rotated(&heap_buf, out_sketch_words)
    }
}

#[inline]
fn dot_sketch_subblock_full(
    q_sub: &[f32],
    code_words: &[u32; WHT_SKETCH_WORDS_PER_SUBBLOCK],
) -> f32 {
    let mut sum = 0.0f32;
    let (q16s, _) = q_sub.as_chunks::<WHT_SKETCH_CODES_PER_WORD>();
    for (
        &word,
        &[
            q0,
            q1,
            q2,
            q3,
            q4,
            q5,
            q6,
            q7,
            q8,
            q9,
            q10,
            q11,
            q12,
            q13,
            q14,
            q15,
        ],
    ) in code_words.iter().zip(q16s.iter())
    {
        sum += q0 * decode_gauss2((word & 0x3) as u8)
            + q1 * decode_gauss2(((word >> 2) & 0x3) as u8)
            + q2 * decode_gauss2(((word >> 4) & 0x3) as u8)
            + q3 * decode_gauss2(((word >> 6) & 0x3) as u8)
            + q4 * decode_gauss2(((word >> 8) & 0x3) as u8)
            + q5 * decode_gauss2(((word >> 10) & 0x3) as u8)
            + q6 * decode_gauss2(((word >> 12) & 0x3) as u8)
            + q7 * decode_gauss2(((word >> 14) & 0x3) as u8)
            + q8 * decode_gauss2(((word >> 16) & 0x3) as u8)
            + q9 * decode_gauss2(((word >> 18) & 0x3) as u8)
            + q10 * decode_gauss2(((word >> 20) & 0x3) as u8)
            + q11 * decode_gauss2(((word >> 22) & 0x3) as u8)
            + q12 * decode_gauss2(((word >> 24) & 0x3) as u8)
            + q13 * decode_gauss2(((word >> 26) & 0x3) as u8)
            + q14 * decode_gauss2(((word >> 28) & 0x3) as u8)
            + q15 * decode_gauss2(((word >> 30) & 0x3) as u8);
    }
    sum
}

#[inline]
fn dot_sketch_subblock_partial(
    q_sub: &[f32],
    code_words: &[u32; WHT_SKETCH_WORDS_PER_SUBBLOCK],
) -> f32 {
    if q_sub.len() == WHT_SKETCH_SUBBLOCK_ELEMS {
        return dot_sketch_subblock_full(q_sub, code_words);
    }
    let mut sum = 0.0f32;
    for (q_chunk, &word) in q_sub
        .chunks(WHT_SKETCH_CODES_PER_WORD)
        .zip(code_words.iter())
    {
        let mut shift = 0u32;
        for &qv in q_chunk {
            sum += qv * decode_gauss2(((word >> shift) & 0x3) as u8);
            shift += SKETCH_CODE_BITS;
        }
    }
    sum
}

/// Computes the zero-WHT inner product `q_rot · s_hat` between a pre-rotated query and a `WHT-2bit` sketch.
#[must_use]
pub fn dot_wht_2bit_prerotated(q_rot: &[f32], sketch_words: &[u32]) -> f32 {
    let mut total = 0.0f32;
    let (q_sbs, q_tail) = q_rot.as_chunks::<WHT_SKETCH_SUPERBLOCK_ELEMS>();
    let (w_sbs, _) = sketch_words.as_chunks::<WHT_SKETCH_WORDS_PER_SUPERBLOCK>();

    for (q128, &[scale_word, w0, w1, w2, w3, w4, w5, w6, w7]) in q_sbs.iter().zip(w_sbs.iter()) {
        let s0 = bf16_bits_to_f32((scale_word & LOW_U16_MASK) as u16);
        let s1 = bf16_bits_to_f32((scale_word >> BF16_SIGN_SHIFT) as u16);
        let (q0, q1) = q128.split_at(WHT_SKETCH_SUBBLOCK_ELEMS);
        total += s0 * dot_sketch_subblock_full(q0, &[w0, w1, w2, w3]);
        total += s1 * dot_sketch_subblock_full(q1, &[w4, w5, w6, w7]);
    }

    if !q_tail.is_empty()
        && let Some(rem_w) = sketch_words.get(q_sbs.len() * WHT_SKETCH_WORDS_PER_SUPERBLOCK..)
    {
        if q_tail.len() <= WHT_SKETCH_SUBBLOCK_ELEMS {
            if let Some(&[scale_word, w0, w1, w2, w3]) =
                rem_w.first_chunk::<WHT_SKETCH_HALF_SUPERBLOCK_WORDS>()
            {
                let s0 = bf16_bits_to_f32((scale_word & LOW_U16_MASK) as u16);
                total += s0 * dot_sketch_subblock_partial(q_tail, &[w0, w1, w2, w3]);
            }
        } else if let Some(&[scale_word, w0, w1, w2, w3, w4, w5, w6, w7]) =
            rem_w.first_chunk::<WHT_SKETCH_WORDS_PER_SUPERBLOCK>()
        {
            let (q0, q1) = q_tail.split_at(WHT_SKETCH_SUBBLOCK_ELEMS);
            let s0 = bf16_bits_to_f32((scale_word & LOW_U16_MASK) as u16);
            let s1 = bf16_bits_to_f32((scale_word >> BF16_SIGN_SHIFT) as u16);
            total += s0 * dot_sketch_subblock_full(q0, &[w0, w1, w2, w3]);
            total += s1 * dot_sketch_subblock_partial(q1, &[w4, w5, w6, w7]);
        }
    }
    total
}

/// Scores a single far page across a GQA/MLA query-head group: `sum_{h in group} max_{t in 0..page_len} (q_rot_h · s_t)`.
///
/// Returns `f32::NEG_INFINITY` when `page_len == 0` and `0.0` when `q_rot_group` is empty.
#[must_use]
pub fn score_far_page_max(
    q_rot_group: &[&[f32]],
    page_sketches: &[u32],
    sketch_stride_words: usize,
    page_len: usize,
) -> f32 {
    if page_len == 0 {
        return f32::NEG_INFINITY;
    }
    if q_rot_group.is_empty() {
        return 0.0;
    }
    let mut group_score = 0.0f32;
    for &q_rot in q_rot_group {
        let mut head_max = f32::NEG_INFINITY;
        for t in 0..page_len {
            let base = t.saturating_mul(sketch_stride_words);
            let Some(sk) = page_sketches.get(base..base + sketch_stride_words) else {
                break;
            };
            let score = dot_wht_2bit_prerotated(q_rot, sk);
            if score > head_max {
                head_max = score;
            }
        }
        group_score += head_max;
    }
    group_score
}

/// Deterministic comparator ordering higher finite scores first, finite before `NaN`, and lower index on tie.
#[inline]
fn compare_page_candidates(a: (usize, f32), b: (usize, f32)) -> Ordering {
    match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a.1 > b.1 {
                Ordering::Less
            } else if a.1 < b.1 {
                Ordering::Greater
            } else {
                a.0.cmp(&b.0)
            }
        }
    }
}

/// Selects the `top_k` highest-scoring far-page indices, sorted in strictly ascending order.
///
/// Tie-breaking is deterministic: strictly higher score wins; equal scores prefer the lower page index.
///
/// # Errors
///
/// Returns [`QuantError::CastError`] if any selected page index overflows `u32`.
pub fn select_topk_pages_ascending(scores: &[f32], top_k: usize) -> Result<Vec<u32>, QuantError> {
    if top_k == 0 || scores.is_empty() {
        return Ok(Vec::new());
    }
    let limit = top_k.min(scores.len());
    if limit == scores.len() {
        let mut all = Vec::with_capacity(scores.len());
        for idx in 0..scores.len() {
            all.push(u32::try_from(idx).map_err(|err| {
                QuantError::CastError(format!("page index {idx} overflows u32: {err}"))
            })?);
        }
        return Ok(all);
    }
    let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    indexed.select_nth_unstable_by(limit - 1, |a, b| compare_page_candidates(*a, *b));
    let mut selected = Vec::with_capacity(limit);
    for &(idx, _) in indexed.iter().take(limit) {
        selected.push(u32::try_from(idx).map_err(|err| {
            QuantError::CastError(format!("page index {idx} overflows u32: {err}"))
        })?);
    }
    selected.sort_unstable();
    Ok(selected)
}

/// Returns the number of packed `bf16x2` `u32` words needed for a `dim`-element centroid vector.
#[inline]
#[must_use]
pub const fn centroid_bf16_words(dim: usize) -> usize {
    dim.div_ceil(2)
}

/// Packs `src` `f32` values into `bf16x2` little-endian `u32` words (`lo16 = src[2i]`, `hi16 = src[2i+1]`).
///
/// # Errors
///
/// Returns [`QuantError::SliceBounds`] if `out_words.len() < centroid_bf16_words(src.len())`.
pub fn pack_f32_to_bf16_words(src: &[f32], out_words: &mut [u32]) -> Result<(), QuantError> {
    let required = centroid_bf16_words(src.len());
    let actual_words = out_words.len();
    let dst = out_words.get_mut(..required).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "bf16 word buffer too small: got {actual_words}, need {required}"
        ))
    })?;
    for (pair, slot) in src.chunks(2).zip(dst.iter_mut()) {
        let (v0, v1) = match pair {
            [a, b] => (*a, *b),
            [a] => (*a, 0.0),
            _ => (0.0, 0.0),
        };
        *slot =
            u32::from(f32_to_bf16_bits(v0)) | (u32::from(f32_to_bf16_bits(v1)) << BF16_SIGN_SHIFT);
    }
    Ok(())
}

/// Computes `dot(q_rot, k_centroid_bf16)` directly from packed `bf16x2` words.
#[inline]
#[must_use]
pub fn dot_f32_bf16_words(lhs: &[f32], rhs_bf16_words: &[u32]) -> f32 {
    let mut sum = 0.0f32;
    let (lhs_pairs, lhs_rem) = lhs.as_chunks::<2>();
    for (&[l0, l1], &word) in lhs_pairs.iter().zip(rhs_bf16_words.iter()) {
        let b0 = bf16_bits_to_f32((word & LOW_U16_MASK) as u16);
        let b1 = bf16_bits_to_f32((word >> BF16_SIGN_SHIFT) as u16);
        sum += l0 * b0 + l1 * b1;
    }
    if let (&[last_q], Some(&word)) = (lhs_rem, rhs_bf16_words.get(lhs_pairs.len())) {
        sum += last_q * bf16_bits_to_f32((word & LOW_U16_MASK) as u16);
    }
    sum
}

/// Evaluates the exact mass-preserving centroid attention logit for an unselected page of `page_len` tokens.
///
/// Returns `(q_dot_mu + dot(q_rot, k_mean_rot)) * scale + (page_len as f32).ln()`, or
/// `f32::NEG_INFINITY` when `page_len == 0`.
#[inline]
#[must_use]
pub fn centroid_logit(
    q_rot: &[f32],
    q_dot_mu: f32,
    k_centroid_bf16: &[u32],
    scale: f32,
    page_len: u32,
) -> f32 {
    if page_len == 0 {
        return f32::NEG_INFINITY;
    }
    let dot_rot = dot_f32_bf16_words(q_rot, k_centroid_bf16);
    let log_page_len = f64_to_f32_lossy(f64::from(page_len).ln(), 0.0);
    (q_dot_mu + dot_rot) * scale + log_page_len
}

/// Accumulates `acc_rot += weight * v_mean_rot` from packed `bf16x2` centroid value words.
#[inline]
pub fn axpy_centroid_v(weight: f32, v_centroid_bf16: &[u32], acc_rot: &mut [f32]) {
    let (acc_pairs, acc_rem) = acc_rot.as_chunks_mut::<2>();
    for ([a0, a1], &word) in acc_pairs.iter_mut().zip(v_centroid_bf16.iter()) {
        let v0 = bf16_bits_to_f32((word & LOW_U16_MASK) as u16);
        let v1 = bf16_bits_to_f32((word >> BF16_SIGN_SHIFT) as u16);
        *a0 += weight * v0;
        *a1 += weight * v1;
    }
    if let ([last_acc], Some(&word)) = (acc_rem, v_centroid_bf16.get(acc_pairs.len())) {
        *last_acc += weight * bf16_bits_to_f32((word & LOW_U16_MASK) as u16);
    }
}

/// Compact `bf16`-packed rotated key and value mean centroid summarizing a sealed sparse KV page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageCentroid {
    /// Packed `bf16x2` words encoding the mean rotated DC-centered key `k_mean_rot`.
    pub k_mean_rot_bf16: Vec<u32>,
    /// Packed `bf16x2` words encoding the mean rotated value `v_mean_rot`.
    pub v_mean_rot_bf16: Vec<u32>,
    /// Element dimension of `k_mean_rot` and `v_mean_rot`.
    pub dim: usize,
    /// Number of valid tokens `L_p` summarized in this page centroid.
    pub page_len: u32,
}

impl PageCentroid {
    /// Packs pre-computed `f32` mean rotated key and value vectors into `bf16` centroid words.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError::DimensionMismatch`] if `k_mean_rot.len() != v_mean_rot.len()` or `dim == 0`.
    pub fn from_rotated_means(
        k_mean_rot: &[f32],
        v_mean_rot: &[f32],
        page_len: u32,
    ) -> Result<Self, QuantError> {
        let dim = k_mean_rot.len();
        if dim == 0 || dim != v_mean_rot.len() {
            return Err(QuantError::DimensionMismatch(format!(
                "PageCentroid mean length mismatch: k={}, v={}",
                k_mean_rot.len(),
                v_mean_rot.len()
            )));
        }
        let words = centroid_bf16_words(dim);
        let mut k_words = vec![0u32; words];
        let mut v_words = vec![0u32; words];
        pack_f32_to_bf16_words(k_mean_rot, &mut k_words)?;
        pack_f32_to_bf16_words(v_mean_rot, &mut v_words)?;
        Ok(Self {
            k_mean_rot_bf16: k_words,
            v_mean_rot_bf16: v_words,
            dim,
            page_len,
        })
    }

    /// Computes a [`PageCentroid`] by averaging `L_p` contiguous pre-rotated `[L_p, dim]` K and V rows.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError`] if `dim == 0`, lengths mismatch, or row count overflows `u32`.
    pub fn from_rotated_page(
        k_rot_rows: &[f32],
        v_rot_rows: &[f32],
        dim: usize,
    ) -> Result<Self, QuantError> {
        if dim == 0
            || k_rot_rows.is_empty()
            || k_rot_rows.len() != v_rot_rows.len()
            || !k_rot_rows.len().is_multiple_of(dim)
        {
            return Err(QuantError::DimensionMismatch(format!(
                "invalid PageCentroid page shape: k_len={}, v_len={}, dim={dim}",
                k_rot_rows.len(),
                v_rot_rows.len()
            )));
        }
        let k_chunks = k_rot_rows.chunks_exact(dim);
        let num_rows = k_chunks.len();
        let page_len = u32::try_from(num_rows)
            .map_err(|err| QuantError::CastError(format!("page_len overflow: {err}")))?;
        let mut k_acc = vec![0.0f64; dim];
        let mut v_acc = vec![0.0f64; dim];
        for (k_row, v_row) in k_chunks.zip(v_rot_rows.chunks_exact(dim)) {
            for (acc, &val) in k_acc.iter_mut().zip(k_row.iter()) {
                *acc += f64::from(val);
            }
            for (acc, &val) in v_acc.iter_mut().zip(v_row.iter()) {
                *acc += f64::from(val);
            }
        }
        let inv = 1.0f64 / f64::from(page_len);
        let k_mean: Vec<f32> = k_acc
            .iter()
            .map(|&s| f64_to_f32_lossy(s * inv, 0.0))
            .collect();
        let v_mean: Vec<f32> = v_acc
            .iter()
            .map(|&s| f64_to_f32_lossy(s * inv, 0.0))
            .collect();
        Self::from_rotated_means(&k_mean, &v_mean, page_len)
    }

    /// Computes a [`PageCentroid`] directly from `page_len` packed `WHT-KV4` key and value rows.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError`] if `dim == 0`, `page_len == 0`, or packed slices are undersized.
    pub fn from_packed_wht_kv4_page(
        k_page_words: &[u32],
        v_page_words: &[u32],
        dim: usize,
        page_len: usize,
    ) -> Result<Self, QuantError> {
        if dim == 0 || page_len == 0 {
            return Err(QuantError::InvalidInput(format!(
                "PageCentroid requires non-zero dim ({dim}) and page_len ({page_len})"
            )));
        }
        let row_words = flm_common::policy::wht_kv4_words_for_elements(dim);
        let needed = page_len.saturating_mul(row_words);
        if k_page_words.len() < needed || v_page_words.len() < needed {
            return Err(QuantError::SliceBounds(format!(
                "packed WHT-KV4 page too small: k={}, v={}, need {needed}",
                k_page_words.len(),
                v_page_words.len()
            )));
        }
        let page_len_u32 = u32::try_from(page_len)
            .map_err(|err| QuantError::CastError(format!("page_len overflow: {err}")))?;
        let mut k_acc = vec![0.0f64; dim];
        let mut v_acc = vec![0.0f64; dim];
        let mut scratch = vec![0.0f32; dim];
        for (k_row, v_row) in k_page_words
            .chunks_exact(row_words)
            .zip(v_page_words.chunks_exact(row_words))
            .take(page_len)
        {
            dequant_wht_kv4_rotated(k_row, &mut scratch)?;
            for (acc, &val) in k_acc.iter_mut().zip(scratch.iter()) {
                *acc += f64::from(val);
            }
            dequant_wht_kv4_rotated(v_row, &mut scratch)?;
            for (acc, &val) in v_acc.iter_mut().zip(scratch.iter()) {
                *acc += f64::from(val);
            }
        }
        let inv = 1.0f64 / f64::from(page_len_u32);
        let k_mean: Vec<f32> = k_acc
            .iter()
            .map(|&s| f64_to_f32_lossy(s * inv, 0.0))
            .collect();
        let v_mean: Vec<f32> = v_acc
            .iter()
            .map(|&s| f64_to_f32_lossy(s * inv, 0.0))
            .collect();
        Self::from_rotated_means(&k_mean, &v_mean, page_len_u32)
    }

    /// Evaluates [`centroid_logit`] for this centroid.
    #[inline]
    #[must_use]
    pub fn logit(&self, q_rot: &[f32], q_dot_mu: f32, scale: f32) -> f32 {
        centroid_logit(q_rot, q_dot_mu, &self.k_mean_rot_bf16, scale, self.page_len)
    }

    /// Accumulates [`axpy_centroid_v`] for this centroid into `acc_rot`.
    #[inline]
    pub fn axpy_v(&self, weight: f32, acc_rot: &mut [f32]) {
        axpy_centroid_v(weight, &self.v_mean_rot_bf16, acc_rot);
    }
}

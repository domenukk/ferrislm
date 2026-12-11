//! Vectorized kernels for batched attention over transposed keys and row-major values.
//!
//! Both kernels are the same strided multiply-accumulate `out[i] = Σ_p c[p] · src[p · stride +
//! offset + i]`: attention scores (`c = q`, `src = keys_t`) and the value-weighted sum
//! (`c = weights`, `src = values`). Up to `BLOCK_VECTORS` 8-lane `wide::f32x8` accumulators stay
//! in registers while the source rows stream past, so each 8 outputs cost one load and one FMA
//! per row on every target (NEON on `AArch64`, SSE2/AVX/FMA on x86, SIMD128 on wasm).
#![forbid(unsafe_code)]

use wide::f32x8;

/// `f32` lanes per vector chunk.
const LANES: usize = 8;
/// Accumulator registers per register block.
const BLOCK_VECTORS: usize = 8;
/// Elements covered by one register block.
const BLOCK: usize = LANES * BLOCK_VECTORS;

/// Whether `src` holds every row `p < coeffs` at `[p · stride + offset, … + width)`, computed
/// without overflow.
#[inline]
fn rows_cover(width: usize, coeffs: usize, src_len: usize, stride: usize, offset: usize) -> bool {
    let Some(last) = coeffs.checked_sub(1) else {
        return true;
    };
    last.checked_mul(stride)
        .and_then(|off| off.checked_add(offset))
        .and_then(|off| off.checked_add(width))
        .is_some_and(|end| end <= src_len)
}

/// `out[i] = Σ_p coeffs[p] · src[p · stride + offset + i]` for one block (`out.len() <= BLOCK`).
#[inline]
fn accumulate_block(out: &mut [f32], coeffs: &[f32], src: &[f32], stride: usize, offset: usize) {
    let width = out.len();
    let mut acc = [f32x8::ZERO; BLOCK_VECTORS];
    let mut tail_acc = f32x8::ZERO;
    let mut start = offset;
    for &c in coeffs {
        if let Some(row) = src.get(start..start + width) {
            let cv = f32x8::splat(c);
            let (vecs, tail) = row.as_chunks::<LANES>();
            for (a, &v) in acc.iter_mut().zip(vecs) {
                *a = f32x8::new(v).mul_add(cv, *a);
            }
            if !tail.is_empty() {
                let mut lanes = [0.0_f32; LANES];
                for (lane, &v) in lanes.iter_mut().zip(tail) {
                    *lane = v;
                }
                tail_acc = f32x8::new(lanes).mul_add(cv, tail_acc);
            }
        }
        start = start.saturating_add(stride);
    }
    let (out_vecs, out_tail) = out.as_chunks_mut::<LANES>();
    for (dst, a) in out_vecs.iter_mut().zip(acc) {
        *dst = a.to_array();
    }
    for (dst, v) in out_tail.iter_mut().zip(tail_acc.to_array()) {
        *dst = v;
    }
}

/// Strided multiply-accumulate over all of `out`, block by block.
#[inline]
fn strided_mac(out: &mut [f32], coeffs: &[f32], src: &[f32], stride: usize, offset: usize) {
    for (b_idx, block) in out.chunks_mut(BLOCK).enumerate() {
        accumulate_block(block, coeffs, src, stride, offset + b_idx * BLOCK);
    }
}

/// Vectorized [`crate::kernels::scalar::score_span`].
pub(crate) fn score_span_portable(
    scores: &mut [f32],
    q: &[f32],
    keys_t: &[f32],
    plane_len: usize,
    first: usize,
) {
    if !rows_cover(scores.len(), q.len(), keys_t.len(), plane_len, first) {
        crate::kernels::scalar::score_span(scores, q, keys_t, plane_len, first);
        return;
    }
    strided_mac(scores, q, keys_t, plane_len, first);
}

/// Vectorized [`crate::kernels::scalar::weighted_row_sum`].
pub(crate) fn weighted_row_sum_portable(
    out: &mut [f32],
    weights: &[f32],
    rows: &[f32],
    row_stride: usize,
) {
    if !rows_cover(out.len(), weights.len(), rows.len(), row_stride, 0) {
        crate::kernels::scalar::weighted_row_sum(out, weights, rows, row_stride);
        return;
    }
    strided_mac(out, weights, rows, row_stride, 0);
}

macro_rules! define_attention_public_wrappers {
    (score_span = $score_span:ident,weighted_row_sum = $weighted_row_sum:ident $(,)?) => {
        /// Specialized [`crate::kernels::scalar::score_span`].
        pub fn $score_span(
            scores: &mut [f32],
            q: &[f32],
            keys_t: &[f32],
            plane_len: usize,
            first: usize,
        ) {
            score_span_portable(scores, q, keys_t, plane_len, first);
        }

        /// Specialized [`crate::kernels::scalar::weighted_row_sum`].
        pub fn $weighted_row_sum(
            out: &mut [f32],
            weights: &[f32],
            rows: &[f32],
            row_stride: usize,
        ) {
            weighted_row_sum_portable(out, weights, rows, row_stride);
        }
    };
}

define_attention_public_wrappers!(
    score_span = avx2_score_span,
    weighted_row_sum = avx2_weighted_row_sum,
);

define_attention_public_wrappers!(
    score_span = avx512_score_span,
    weighted_row_sum = avx512_weighted_row_sum,
);

define_attention_public_wrappers!(
    score_span = neon_score_span,
    weighted_row_sum = neon_weighted_row_sum,
);

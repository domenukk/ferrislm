//! Portable scalar reference kernel implementations (`L141.B.1`).
//!
//! These implementations serve as the ground truth mathematical reference for all
//! SIMD-specialized kernels across all tiers.
#![forbid(unsafe_code)]

const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEFF: f32 = 0.044_715;

/// Portable 32-bit floating point dot product using 8-lane `wide::f32x8` accumulation.
#[inline]
#[must_use]
pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let (Some(a), Some(b)) = (a.get(..len), b.get(..len)) else {
        return 0.0;
    };
    let (a_lanes, a_tail) = a.as_chunks::<8>();
    let (b_lanes, b_tail) = b.as_chunks::<8>();
    let mut acc = wide::f32x8::ZERO;
    for (&av, &bv) in a_lanes.iter().zip(b_lanes) {
        acc += wide::f32x8::new(av) * wide::f32x8::new(bv);
    }
    let mut sum: f32 = acc.reduce_add();
    for (&ai, &bi) in a_tail.iter().zip(b_tail) {
        sum += ai * bi;
    }
    sum
}

/// Portable 8-bit signed integer dot product using 8-lane `wide::i32x8` accumulation.
#[inline]
#[must_use]
pub fn vec_dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let len = a.len().min(b.len());
    let (Some(a), Some(b)) = (a.get(..len), b.get(..len)) else {
        return 0;
    };
    let (a_lanes, a_tail) = a.as_chunks::<8>();
    let (b_lanes, b_tail) = b.as_chunks::<8>();
    let mut acc = wide::i32x8::ZERO;
    for (&av, &bv) in a_lanes.iter().zip(b_lanes) {
        acc += wide::i32x8::new(av.map(i32::from)) * wide::i32x8::new(bv.map(i32::from));
    }
    let mut sum = acc.reduce_add();
    for (&ai, &bi) in a_tail.iter().zip(b_tail) {
        sum = sum.wrapping_add(i32::from(ai).wrapping_mul(i32::from(bi)));
    }
    sum
}

/// Converts a slice length (`usize`) to `f32` via an infallible 16-bit limb split (`u64` hi/lo)
/// without fallible `u32::try_from` truncation.
#[inline]
pub(crate) fn usize_to_f32_exact_hi_lo(len: usize) -> f32 {
    const TWO_POW_16: f32 = 65_536.0;
    const TWO_POW_32: f32 = f32::from_bits(0x4f80_0000);
    const TWO_POW_48: f32 = f32::from_bits(0x5780_0000);
    let [b0, b1, b2, b3, b4, b5, b6, b7] = (len as u64).to_le_bytes();
    let w0 = f32::from(u16::from_le_bytes([b0, b1]));
    let w1 = f32::from(u16::from_le_bytes([b2, b3])) * TWO_POW_16;
    let w2 = f32::from(u16::from_le_bytes([b4, b5])) * TWO_POW_32;
    let w3 = f32::from(u16::from_le_bytes([b6, b7])) * TWO_POW_48;
    ((w3 + w2) + w1) + w0
}

/// Portable Root Mean Square Normalization using 8-lane `wide::f32x8` accumulation.
#[inline]
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    if x.is_empty() {
        return;
    }
    let denom = usize_to_f32_exact_hi_lo(x.len());
    let (x_lanes, x_tail) = x.as_chunks::<8>();
    let mut sq_acc = wide::f32x8::ZERO;
    for &xv in x_lanes {
        let v = wide::f32x8::new(xv);
        sq_acc += v * v;
    }
    let mut sum_sq: f32 = sq_acc.reduce_add();
    for &xi in x_tail {
        sum_sq += xi * xi;
    }
    let mean_sq = sum_sq / denom;
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    for ((o, &val), &w) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = val * inv_rms * w;
    }
}

/// Portable scalar in-place numerically stable softmax.
#[inline]
pub fn softmax(x: &mut [f32]) {
    let Some(&first) = x.first() else {
        return;
    };
    let max_val = x.iter().fold(
        first,
        |m, &item| if item > m || item.is_nan() { item } else { m },
    );
    if max_val.is_nan() {
        x.fill(f32::NAN);
        return;
    }
    let mut sum = 0.0_f32;
    for val in x.iter_mut() {
        *val = (*val - max_val).exp();
        sum += *val;
    }
    if sum.is_nan() {
        x.fill(f32::NAN);
        return;
    }
    let inv_sum = if sum > 0.0_f32 {
        1.0_f32 / sum
    } else {
        0.0_f32
    };
    for val in x.iter_mut() {
        *val *= inv_sum;
    }
}

/// Portable scalar `SiLU` activation (`x * sigmoid(x)`).
#[inline]
pub fn silu(out: &mut [f32], x: &[f32]) {
    for (o, &val) in out.iter_mut().zip(x.iter()) {
        let sigmoid = 1.0_f32 / (1.0_f32 + (-val).exp());
        *o = val * sigmoid;
    }
}

/// Portable scalar `SiLU`-mul gated activation (`silu(x) * y`).
#[inline]
pub fn silu_mul(out: &mut [f32], x: &[f32], y: &[f32]) {
    for ((o, &x_val), &y_val) in out.iter_mut().zip(x.iter()).zip(y.iter()) {
        let sigmoid = 1.0_f32 / (1.0_f32 + (-x_val).exp());
        *o = (x_val * sigmoid) * y_val;
    }
}

/// Portable scalar in-place `SiLU`-mul gated activation (`x = silu(x) * y`).
#[inline]
pub fn silu_mul_inplace(x: &mut [f32], y: &[f32]) {
    for (x_val, &y_val) in x.iter_mut().zip(y) {
        *x_val = *x_val / (1.0_f32 + (-*x_val).exp()) * y_val;
    }
}

/// Portable scalar softmax numerator: `x[i] = exp(x[i] - shift)`, returning their sum.
#[inline]
pub fn exp_shifted(x: &mut [f32], shift: f32) -> f32 {
    let mut sum = 0.0_f32;
    for val in x.iter_mut() {
        *val = (*val - shift).exp();
        sum += *val;
    }
    sum
}

/// Portable scalar attention scores over transposed keys: `scores[i] = sum_d q[d] *
/// keys_t[d * plane_len + first + i]` (one `plane_len`-long plane per head dimension; missing
/// planes contribute nothing).
#[inline]
pub fn score_span(scores: &mut [f32], q: &[f32], keys_t: &[f32], plane_len: usize, first: usize) {
    scores.fill(0.0);
    for (dim, &q_dim) in q.iter().enumerate() {
        let start = dim * plane_len + first;
        let Some(plane) = keys_t.get(start..start + scores.len()) else {
            continue;
        };
        for (score, &key) in scores.iter_mut().zip(plane) {
            *score += q_dim * key;
        }
    }
}

/// Portable scalar weighted sum of strided rows: `out[j] = sum_p weights[p] * rows[p *
/// row_stride + j]` (attention values; missing rows contribute nothing).
#[inline]
pub fn weighted_row_sum(out: &mut [f32], weights: &[f32], rows: &[f32], row_stride: usize) {
    out.fill(0.0);
    for (row, &weight) in weights.iter().enumerate() {
        let start = row * row_stride;
        let Some(vals) = rows.get(start..start + out.len()) else {
            continue;
        };
        for (o, &val) in out.iter_mut().zip(vals) {
            *o += weight * val;
        }
    }
}

/// Portable scalar GELU activation (tanh approximation).
#[inline]
pub fn gelu(out: &mut [f32], x: &[f32]) {
    for (o, &val) in out.iter_mut().zip(x.iter()) {
        let cube = val * val * val;
        let inner = SQRT_2_OVER_PI * (val + GELU_COEFF * cube);
        let tanh_val = inner.tanh();
        *o = 0.5_f32 * val * (1.0_f32 + tanh_val);
    }
}

/// Portable scalar in-place `GeGLU`: `x[i] = gelu(x[i]) * y[i]` over the common length.
#[inline]
pub fn geglu_mul_inplace(x: &mut [f32], y: &[f32]) {
    for (x_val, &y_val) in x.iter_mut().zip(y.iter()) {
        let val = *x_val;
        let cube = val * val * val;
        let inner = SQRT_2_OVER_PI * (val + GELU_COEFF * cube);
        *x_val = 0.5_f32 * val * (1.0_f32 + inner.tanh()) * y_val;
    }
}

/// Portable scalar Rotary Position Embedding (RoPE).
#[inline]
pub fn rope(out: &mut [f32], x: &[f32], cos: &[f32], sin: &[f32], n_heads: usize, head_dim: usize) {
    if head_dim == 0 || n_heads == 0 {
        return;
    }
    let active_len = n_heads.saturating_mul(head_dim).min(out.len()).min(x.len());
    let (Some(out_active), Some(x_active)) = (out.get_mut(..active_len), x.get(..active_len))
    else {
        return;
    };
    let rot_pairs = cos.len().min(sin.len());
    let rotated_elems = rot_pairs.saturating_mul(2).min(head_dim & !1);
    let mut out_heads = out_active.chunks_exact_mut(head_dim);
    let mut x_heads = x_active.chunks_exact(head_dim);
    for (out_head, x_head) in out_heads.by_ref().zip(x_heads.by_ref()) {
        let (out_pairs, _) = out_head.as_chunks_mut::<2>();
        let (x_pairs, _) = x_head.as_chunks::<2>();
        for ((([o0, o1], &[x0, x1]), &c), &s) in out_pairs
            .iter_mut()
            .zip(x_pairs)
            .zip(cos.iter().take(rot_pairs))
            .zip(sin.iter().take(rot_pairs))
        {
            *o0 = x0 * c - x1 * s;
            *o1 = x0 * s + x1 * c;
        }
        if let (Some(out_pass), Some(x_pass)) = (
            out_head.get_mut(rotated_elems..),
            x_head.get(rotated_elems..),
        ) {
            out_pass.copy_from_slice(x_pass);
        }
    }
    let out_rem = out_heads.into_remainder();
    let x_rem = x_heads.remainder();
    if !out_rem.is_empty() && out_rem.len() == x_rem.len() {
        out_rem.copy_from_slice(x_rem);
    }
}

/// Portable dot product of 4-bit unsigned nibbles with signed 8-bit activations using `wide::i32x8`.
#[must_use]
#[inline]
pub fn dot_affine4_q8_1(qs: &[i8], packed_u4: &[u32]) -> i32 {
    let (q_chunks, q_rem) = qs.as_chunks::<8>();
    let mut w_iter = packed_u4.iter();
    let mut acc = wide::i32x8::ZERO;

    for (&q_chunk, &word) in q_chunks.iter().zip(w_iter.by_ref()) {
        let q_v = wide::i32x8::new(q_chunk.map(i32::from));
        let w_v =
            wide::i32x8::new(crate::kernels::neon::unpack_word_nibbles_8(word).map(i32::from));
        acc += q_v * w_v;
    }
    let mut sum = acc.reduce_add();
    if !q_rem.is_empty()
        && let Some(&word) = w_iter.next()
    {
        let nibbles = crate::kernels::neon::unpack_word_nibbles_8(word);
        for (&q, &nibble) in q_rem.iter().zip(&nibbles) {
            sum = sum.wrapping_add(i32::from(q).wrapping_mul(i32::from(nibble)));
        }
    }
    sum
}

/// Portable 4-row simultaneous dot product of 4-bit nibbles with signed 8-bit activations using `wide::i32x8`.
#[must_use]
pub fn dot_affine4_q8_1_x4(qs: &[i8], w0: &[u32], w1: &[u32], w2: &[u32], w3: &[u32]) -> [i32; 4] {
    let (q_chunks, _) = qs.as_chunks::<8>();
    let common_words = q_chunks
        .len()
        .min(w0.len())
        .min(w1.len())
        .min(w2.len())
        .min(w3.len());
    let mut acc0 = wide::i32x8::ZERO;
    let mut acc1 = wide::i32x8::ZERO;
    let mut acc2 = wide::i32x8::ZERO;
    let mut acc3 = wide::i32x8::ZERO;

    for ((((&q_chunk, &u0), &u1), &u2), &u3) in q_chunks
        .iter()
        .take(common_words)
        .zip(w0)
        .zip(w1)
        .zip(w2)
        .zip(w3)
    {
        let q_v = wide::i32x8::new(q_chunk.map(i32::from));
        acc0 +=
            q_v * wide::i32x8::new(crate::kernels::neon::unpack_word_nibbles_8(u0).map(i32::from));
        acc1 +=
            q_v * wide::i32x8::new(crate::kernels::neon::unpack_word_nibbles_8(u1).map(i32::from));
        acc2 +=
            q_v * wide::i32x8::new(crate::kernels::neon::unpack_word_nibbles_8(u2).map(i32::from));
        acc3 +=
            q_v * wide::i32x8::new(crate::kernels::neon::unpack_word_nibbles_8(u3).map(i32::from));
    }

    let q_rem = qs.get(common_words * 8..).unwrap_or(&[]);
    [
        acc0.reduce_add().wrapping_add(dot_affine4_q8_1(
            q_rem,
            w0.get(common_words..).unwrap_or(&[]),
        )),
        acc1.reduce_add().wrapping_add(dot_affine4_q8_1(
            q_rem,
            w1.get(common_words..).unwrap_or(&[]),
        )),
        acc2.reduce_add().wrapping_add(dot_affine4_q8_1(
            q_rem,
            w2.get(common_words..).unwrap_or(&[]),
        )),
        acc3.reduce_add().wrapping_add(dot_affine4_q8_1(
            q_rem,
            w3.get(common_words..).unwrap_or(&[]),
        )),
    ]
}

/// Portable scalar `Q4_K` subblock integer dot product.
#[must_use]
pub fn dot_q4_k_q8_k_subblock(qs: &[i8], packed_u4: &[u32]) -> i32 {
    dot_affine4_q8_1(qs, packed_u4)
}

#[inline]
const fn swar_pack_8_nibbles(raw_u64: u64, shift: u32) -> u32 {
    let v = (raw_u64 >> shift) & 0x0F0F_0F0F_0F0F_0F0F;
    let p1 = (v | (v >> 4)) & 0x00FF_00FF_00FF_00FF;
    let p2 = (p1 | (p1 >> 8)) & 0x0000_FFFF_0000_FFFF;
    ((p2 | (p2 >> 16)) & 0xFFFF_FFFF) as u32
}

/// Pack 32 `Q4_K` nibbles for subblock `j` (`0..8`) into 4 `u32` words using 64-bit SWAR.
#[inline]
#[must_use]
pub fn pack_q4_k_subblock_u32_x4(w_qs: &[u8], j: usize) -> [u32; 4] {
    let (chunk, is_high) = (j >> 1, (j & 1) != 0);
    let shift = if is_high { 4 } else { 0 };
    let base_byte = chunk * crate::blocks::Q8_BLOCK_ELEMS;
    if let Some(
        &[
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
            b16,
            b17,
            b18,
            b19,
            b20,
            b21,
            b22,
            b23,
            b24,
            b25,
            b26,
            b27,
            b28,
            b29,
            b30,
            b31,
        ],
    ) = w_qs.get(base_byte..base_byte + 32)
    {
        return [
            swar_pack_8_nibbles(u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]), shift),
            swar_pack_8_nibbles(
                u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]),
                shift,
            ),
            swar_pack_8_nibbles(
                u64::from_le_bytes([b16, b17, b18, b19, b20, b21, b22, b23]),
                shift,
            ),
            swar_pack_8_nibbles(
                u64::from_le_bytes([b24, b25, b26, b27, b28, b29, b30, b31]),
                shift,
            ),
        ];
    }
    let mut packed_u4 = [0u32; 4];
    for (w_idx, word_slot) in packed_u4.iter_mut().enumerate() {
        let mut bytes8 = [0u8; 8];
        for (nib_idx, slot) in bytes8.iter_mut().enumerate() {
            if let Some(&b) = w_qs.get(base_byte + w_idx * 8 + nib_idx) {
                *slot = b;
            }
        }
        *word_slot = swar_pack_8_nibbles(u64::from_le_bytes(bytes8), shift);
    }
    packed_u4
}

#[inline]
fn bsum_pair(bsums: &[i16], j: usize) -> i32 {
    let b0 = match bsums.get(j * 2) {
        Some(&v) => i32::from(v),
        None => 0,
    };
    let b1 = match bsums.get(j * 2 + 1) {
        Some(&v) => i32::from(v),
        None => 0,
    };
    b0.wrapping_add(b1)
}

/// Portable `wide::i32x8` `Q4_K` superblock dot product against `Q8_K` superblock.
#[must_use]
pub fn vec_dot_q4_k_q8_k(
    w_d: f32,
    w_dmin: f32,
    w_scales: &[u8],
    w_qs: &[u8],
    x_d: f32,
    x_qs: &[i8],
    x_bsums: &[i16],
) -> f32 {
    let (d_all, dmin_all) = (w_d * x_d, w_dmin * x_d);
    let (mut sum_scaled_i32, mut sum_min_i32) = (0i32, 0i32);

    let (w_chunks32, _) = w_qs.as_chunks::<32>();
    let (x_chunks32, _) = x_qs.as_chunks::<32>();
    if w_chunks32.len() >= 4 && x_chunks32.len() >= 8 {
        for (chunk, w_raw32) in w_chunks32.iter().take(4).enumerate() {
            let j0 = chunk * 2;
            let j1 = j0 + 1;
            let (sc0, m0) = crate::blocks::get_scale_min_k4(j0, w_scales);
            let (sc1, m1) = crate::blocks::get_scale_min_k4(j1, w_scales);
            let (Some(x0_32), Some(x1_32)) = (x_chunks32.get(j0), x_chunks32.get(j1)) else {
                break;
            };
            let mut acc0 = wide::i32x8::ZERO;
            let mut acc1 = wide::i32x8::ZERO;
            for ((&w8, &x0_8), &x1_8) in w_raw32
                .as_chunks::<8>()
                .0
                .iter()
                .zip(x0_32.as_chunks::<8>().0)
                .zip(x1_32.as_chunks::<8>().0)
            {
                let w_lo = wide::i32x8::new(w8.map(|b| i32::from(b & 0x0F)));
                let w_hi = wide::i32x8::new(w8.map(|b| i32::from(b >> 4)));
                acc0 += w_lo * wide::i32x8::new(x0_8.map(i32::from));
                acc1 += w_hi * wide::i32x8::new(x1_8.map(i32::from));
            }
            sum_scaled_i32 = sum_scaled_i32
                .wrapping_add(i32::from(sc0).wrapping_mul(acc0.reduce_add()))
                .wrapping_add(i32::from(sc1).wrapping_mul(acc1.reduce_add()));
            sum_min_i32 = sum_min_i32
                .wrapping_add(i32::from(m0).wrapping_mul(bsum_pair(x_bsums, j0)))
                .wrapping_add(i32::from(m1).wrapping_mul(bsum_pair(x_bsums, j1)));
        }
        return d_all * crate::blocks::i32_to_f32(sum_scaled_i32)
            - dmin_all * crate::blocks::i32_to_f32(sum_min_i32);
    }

    for j in 0..crate::blocks::K_SUBBLOCKS {
        let (sc_j, m_j) = crate::blocks::get_scale_min_k4(j, w_scales);
        let packed_u4 = pack_q4_k_subblock_u32_x4(w_qs, j);
        let q8_sub = match x_qs
            .get(j * crate::blocks::Q8_BLOCK_ELEMS..(j + 1) * crate::blocks::Q8_BLOCK_ELEMS)
        {
            Some(s) => s,
            None => &[],
        };
        let int_dot = dot_q4_k_q8_k_subblock(q8_sub, &packed_u4);
        sum_scaled_i32 = sum_scaled_i32.wrapping_add(i32::from(sc_j).wrapping_mul(int_dot));
        sum_min_i32 = sum_min_i32.wrapping_add(i32::from(m_j).wrapping_mul(bsum_pair(x_bsums, j)));
    }

    d_all * crate::blocks::i32_to_f32(sum_scaled_i32)
        - dmin_all * crate::blocks::i32_to_f32(sum_min_i32)
}

/// Portable scalar `IQ4_NL` integer dot product.
#[must_use]
#[inline]
pub fn dot_iq4_nl_q8_1(codes: &[i8], qs: &[i8], _q_sum: i32) -> i32 {
    vec_dot_i8(codes, qs)
}

/// Portable scalar `IQ4_NL` block dot product returning f32.
#[must_use]
#[inline]
pub fn vec_dot_iq4_nl_q8_1(w_d: f32, codes: &[i8], x_d: f32, _x_sum: f32, x_qs: &[i8]) -> f32 {
    let int_dot = dot_iq4_nl_q8_1(codes, x_qs, 0);
    (w_d * x_d) * crate::blocks::i32_to_f32(int_dot)
}

/// Portable scalar `Q8_0` integer dot product.
#[must_use]
#[inline]
pub fn dot_q8_0_q8_1(w_qs: &[i8], x_qs: &[i8], _q_sum: i32) -> i32 {
    vec_dot_i8(w_qs, x_qs)
}

/// Portable scalar `Q8_0` block dot product returning f32.
#[must_use]
#[inline]
pub fn vec_dot_q8_0_q8_1(w_d: f32, w_qs: &[i8], x_d: f32, _x_sum: f32, x_qs: &[i8]) -> f32 {
    let int_dot = dot_q8_0_q8_1(w_qs, x_qs, 0);
    (w_d * x_d) * crate::blocks::i32_to_f32(int_dot)
}

#[cfg(test)]
mod tests {
    use super::rmsnorm;

    #[test]
    fn rmsnorm_handles_length_above_u16_max() {
        let len = 70_000_usize;
        let x = vec![2.0_f32; len];
        let weight = vec![1.5_f32; len];
        let mut out_scalar = vec![0.0_f32; len];
        rmsnorm(&mut out_scalar, &x, &weight, 0.0_f32);
        assert!(
            (out_scalar[0] - 1.5_f32).abs() < 1.0e-5,
            "scalar rmsnorm should normalize 70_000 elements, got {}",
            out_scalar[0]
        );
        assert!(
            (out_scalar[len - 1] - 1.5_f32).abs() < 1.0e-5,
            "scalar rmsnorm tail should be normalized, got {}",
            out_scalar[len - 1]
        );

        let mut out_tier = vec![0.0_f32; len];
        (crate::active_table().rmsnorm)(&mut out_tier, &x, &weight, 0.0_f32);
        assert!(
            (out_tier[0] - 1.5_f32).abs() < 1.0e-5,
            "tier rmsnorm should normalize 70_000 elements, got {}",
            out_tier[0]
        );
        assert!(
            (out_tier[len - 1] - 1.5_f32).abs() < 1.0e-5,
            "tier rmsnorm tail should be normalized, got {}",
            out_tier[len - 1]
        );
    }

    #[test]
    fn softmax_propagates_nan_across_scalar_and_active_tier() {
        let mut s_vec = [1.0_f32, f32::NAN, 2.0_f32];
        super::softmax(&mut s_vec);
        assert!(
            s_vec.iter().copied().all(f32::is_nan),
            "scalar::softmax must propagate NaN to all lanes, got {s_vec:?}"
        );

        let mut t_vec = [1.0_f32, f32::NAN, 2.0_f32];
        (crate::active_table().softmax)(&mut t_vec);
        assert!(
            t_vec.iter().copied().all(f32::is_nan),
            "tier softmax must propagate NaN to all lanes, got {t_vec:?}"
        );
    }

    #[test]
    fn rope_honors_n_heads_bound_and_preserves_trailing_elements() {
        const SENTINEL: f32 = -777.0_f32;
        let x: Vec<f32> = (1..=16_u8).map(f32::from).collect();
        let cos = [0.5_f32, 0.8_f32];
        let sin = [0.866_025_4_f32, 0.6_f32];

        let mut out_scalar = vec![SENTINEL; 16];
        super::rope(&mut out_scalar, &x, &cos, &sin, 2, 4);
        assert!(
            out_scalar[8..]
                .iter()
                .all(|&v| v.to_bits() == SENTINEL.to_bits()),
            "scalar::rope must leave out[n_heads * head_dim..] untouched, got {:?}",
            &out_scalar[8..]
        );

        let mut out_tier = vec![SENTINEL; 16];
        (crate::active_table().rope)(&mut out_tier, &x, &cos, &sin, 2, 4);
        assert!(
            out_tier[8..]
                .iter()
                .all(|&v| v.to_bits() == SENTINEL.to_bits()),
            "tier rope must leave out[n_heads * head_dim..] untouched, got {:?}",
            &out_tier[8..]
        );
    }
}

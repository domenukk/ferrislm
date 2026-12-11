//! `AArch64` baseline `NEON` (`FMLA`, zero `FEAT_BF16` requirement) 1-row, 4-row, fused 8-row,
//! and 4×4 register-blocked `BF16` GEMV/GEMM kernels (`L195.C`, `L196.C`).

use core::arch::aarch64::{
    float32x4_t, uint16x8_t, vdupq_n_f32, vfmaq_f32, vget_low_u16, vreinterpretq_f32_u32,
    vshll_high_n_u16, vshll_n_u16,
};

use bytemuck::cast;

use super::{
    BF16_CHUNK_16B, BF16_ELEM_BYTES, BF16_PREFETCH_CHUNKS, BF16_TILE8_LANES, LANES_8, TILE_LANES,
    common_cols, dot_bf16_tail_scalar, dot_bf16_u16_tail_scalar, load_w_u16x8, min_rows_cols,
    prefetch_bf16_l1, reduce_v4,
};

#[target_feature(enable = "neon")]
#[inline]
fn widen_u16x8_neon(u16v: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(u16v)));
    let hi = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(u16v));
    (lo, hi)
}

#[target_feature(enable = "neon")]
#[inline]
fn widen_bf16x8_neon(bytes16: &[u8; BF16_CHUNK_16B]) -> (float32x4_t, float32x4_t) {
    widen_u16x8_neon(load_w_u16x8(bytes16))
}

#[target_feature(enable = "neon")]
pub(super) fn dot_bf16_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = common_cols(row_bytes.len(), x.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x.get(..cols)) else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let mut acc = vdupq_n_f32(0.0);
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        let (w_lo, w_hi) = widen_bf16x8_neon(wb);
        let [x_lo, x_hi]: [float32x4_t; 2] = cast(*xb);
        acc = vfmaq_f32(vfmaq_f32(acc, w_lo, x_lo), w_hi, x_hi);
    }
    dot_bf16_tail_scalar(wr, xr, reduce_v4(acc))
}

#[target_feature(enable = "neon")]
pub(super) fn qmv_tile4_neon(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &[x]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(x_s)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x.get(..cols),
    ) else {
        return [0.0; TILE_LANES];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let z = vdupq_n_f32(0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for ((((b0, b1), b2), b3), xb) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc) {
        let [x_lo, x_hi]: [float32x4_t; 2] = cast(*xb);
        let (w0_lo, w0_hi) = widen_bf16x8_neon(b0);
        let (w1_lo, w1_hi) = widen_bf16x8_neon(b1);
        let (w2_lo, w2_hi) = widen_bf16x8_neon(b2);
        let (w3_lo, w3_hi) = widen_bf16x8_neon(b3);
        a0 = vfmaq_f32(vfmaq_f32(a0, w0_lo, x_lo), w0_hi, x_hi);
        a1 = vfmaq_f32(vfmaq_f32(a1, w1_lo, x_lo), w1_hi, x_hi);
        a2 = vfmaq_f32(vfmaq_f32(a2, w2_lo, x_lo), w2_hi, x_hi);
        a3 = vfmaq_f32(vfmaq_f32(a3, w3_lo, x_lo), w3_hi, x_hi);
    }
    [
        dot_bf16_tail_scalar(rem0, xr, reduce_v4(a0)),
        dot_bf16_tail_scalar(rem1, xr, reduce_v4(a1)),
        dot_bf16_tail_scalar(rem2, xr, reduce_v4(a2)),
        dot_bf16_tail_scalar(rem3, xr, reduce_v4(a3)),
    ]
}

#[target_feature(enable = "neon")]
pub(super) fn qmv_tile8_neon(
    rows: [&[u8]; BF16_TILE8_LANES],
    x: &[f32],
) -> [f32; BF16_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let cols = min_rows_cols(&rows, &[x]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(w4), Some(w5), Some(w6), Some(w7), Some(x_s)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        r4.get(..wb),
        r5.get(..wb),
        r6.get(..wb),
        r7.get(..wb),
        x.get(..cols),
    ) else {
        return [0.0; BF16_TILE8_LANES];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (c4, rem4) = w4.as_chunks::<BF16_CHUNK_16B>();
    let (c5, rem5) = w5.as_chunks::<BF16_CHUNK_16B>();
    let (c6, rem6) = w6.as_chunks::<BF16_CHUNK_16B>();
    let (c7, rem7) = w7.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let z = vdupq_n_f32(0.0);
    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = (z, z, z, z, z, z, z, z);
    for (idx, xb) in xc.iter().enumerate() {
        let (Some(b0), Some(b1), Some(b2), Some(b3), Some(b4), Some(b5), Some(b6), Some(b7)) = (
            c0.get(idx),
            c1.get(idx),
            c2.get(idx),
            c3.get(idx),
            c4.get(idx),
            c5.get(idx),
            c6.get(idx),
            c7.get(idx),
        ) else {
            break;
        };
        let pf = idx + BF16_PREFETCH_CHUNKS;
        prefetch_bf16_l1(c0, pf);
        prefetch_bf16_l1(c1, pf);
        prefetch_bf16_l1(c2, pf);
        prefetch_bf16_l1(c3, pf);
        prefetch_bf16_l1(c4, pf);
        prefetch_bf16_l1(c5, pf);
        prefetch_bf16_l1(c6, pf);
        prefetch_bf16_l1(c7, pf);
        let [x_lo, x_hi]: [float32x4_t; 2] = cast(*xb);
        let (w0_lo, w0_hi) = widen_bf16x8_neon(b0);
        let (w1_lo, w1_hi) = widen_bf16x8_neon(b1);
        let (w2_lo, w2_hi) = widen_bf16x8_neon(b2);
        let (w3_lo, w3_hi) = widen_bf16x8_neon(b3);
        let (w4_lo, w4_hi) = widen_bf16x8_neon(b4);
        let (w5_lo, w5_hi) = widen_bf16x8_neon(b5);
        let (w6_lo, w6_hi) = widen_bf16x8_neon(b6);
        let (w7_lo, w7_hi) = widen_bf16x8_neon(b7);
        a0 = vfmaq_f32(vfmaq_f32(a0, w0_lo, x_lo), w0_hi, x_hi);
        a1 = vfmaq_f32(vfmaq_f32(a1, w1_lo, x_lo), w1_hi, x_hi);
        a2 = vfmaq_f32(vfmaq_f32(a2, w2_lo, x_lo), w2_hi, x_hi);
        a3 = vfmaq_f32(vfmaq_f32(a3, w3_lo, x_lo), w3_hi, x_hi);
        a4 = vfmaq_f32(vfmaq_f32(a4, w4_lo, x_lo), w4_hi, x_hi);
        a5 = vfmaq_f32(vfmaq_f32(a5, w5_lo, x_lo), w5_hi, x_hi);
        a6 = vfmaq_f32(vfmaq_f32(a6, w6_lo, x_lo), w6_hi, x_hi);
        a7 = vfmaq_f32(vfmaq_f32(a7, w7_lo, x_lo), w7_hi, x_hi);
    }
    [
        dot_bf16_tail_scalar(rem0, xr, reduce_v4(a0)),
        dot_bf16_tail_scalar(rem1, xr, reduce_v4(a1)),
        dot_bf16_tail_scalar(rem2, xr, reduce_v4(a2)),
        dot_bf16_tail_scalar(rem3, xr, reduce_v4(a3)),
        dot_bf16_tail_scalar(rem4, xr, reduce_v4(a4)),
        dot_bf16_tail_scalar(rem5, xr, reduce_v4(a5)),
        dot_bf16_tail_scalar(rem6, xr, reduce_v4(a6)),
        dot_bf16_tail_scalar(rem7, xr, reduce_v4(a7)),
    ]
}

#[target_feature(enable = "neon")]
fn qmm_quad_neon(rows: [&[u8]; TILE_LANES], xs: [&[f32]; 4]) -> [[f32; TILE_LANES]; 4] {
    let [r0, r1, r2, r3] = rows;
    let [x0, x1, x2, x3] = xs;
    let cols = min_rows_cols(&rows, &xs);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(s0), Some(s1), Some(s2), Some(s3)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x0.get(..cols),
        x1.get(..cols),
        x2.get(..cols),
        x3.get(..cols),
    ) else {
        return [[0.0; TILE_LANES]; 4];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (xc0, xr0) = s0.as_chunks::<LANES_8>();
    let (xc1, xr1) = s1.as_chunks::<LANES_8>();
    let (xc2, xr2) = s2.as_chunks::<LANES_8>();
    let (xc3, xr3) = s3.as_chunks::<LANES_8>();
    let z = vdupq_n_f32(0.0);
    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
    let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
    let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
    for (((((((b0, b1), b2), b3), xb0), xb1), xb2), xb3) in c0
        .iter()
        .zip(c1)
        .zip(c2)
        .zip(c3)
        .zip(xc0)
        .zip(xc1)
        .zip(xc2)
        .zip(xc3)
    {
        let (w0_lo, w0_hi) = widen_bf16x8_neon(b0);
        let (w1_lo, w1_hi) = widen_bf16x8_neon(b1);
        let (w2_lo, w2_hi) = widen_bf16x8_neon(b2);
        let (w3_lo, w3_hi) = widen_bf16x8_neon(b3);
        let [x0_lo, x0_hi]: [float32x4_t; 2] = cast(*xb0);
        let [x1_lo, x1_hi]: [float32x4_t; 2] = cast(*xb1);
        let [x2_lo, x2_hi]: [float32x4_t; 2] = cast(*xb2);
        let [x3_lo, x3_hi]: [float32x4_t; 2] = cast(*xb3);
        a00 = vfmaq_f32(vfmaq_f32(a00, w0_lo, x0_lo), w0_hi, x0_hi);
        a01 = vfmaq_f32(vfmaq_f32(a01, w1_lo, x0_lo), w1_hi, x0_hi);
        a02 = vfmaq_f32(vfmaq_f32(a02, w2_lo, x0_lo), w2_hi, x0_hi);
        a03 = vfmaq_f32(vfmaq_f32(a03, w3_lo, x0_lo), w3_hi, x0_hi);
        a10 = vfmaq_f32(vfmaq_f32(a10, w0_lo, x1_lo), w0_hi, x1_hi);
        a11 = vfmaq_f32(vfmaq_f32(a11, w1_lo, x1_lo), w1_hi, x1_hi);
        a12 = vfmaq_f32(vfmaq_f32(a12, w2_lo, x1_lo), w2_hi, x1_hi);
        a13 = vfmaq_f32(vfmaq_f32(a13, w3_lo, x1_lo), w3_hi, x1_hi);
        a20 = vfmaq_f32(vfmaq_f32(a20, w0_lo, x2_lo), w0_hi, x2_hi);
        a21 = vfmaq_f32(vfmaq_f32(a21, w1_lo, x2_lo), w1_hi, x2_hi);
        a22 = vfmaq_f32(vfmaq_f32(a22, w2_lo, x2_lo), w2_hi, x2_hi);
        a23 = vfmaq_f32(vfmaq_f32(a23, w3_lo, x2_lo), w3_hi, x2_hi);
        a30 = vfmaq_f32(vfmaq_f32(a30, w0_lo, x3_lo), w0_hi, x3_hi);
        a31 = vfmaq_f32(vfmaq_f32(a31, w1_lo, x3_lo), w1_hi, x3_hi);
        a32 = vfmaq_f32(vfmaq_f32(a32, w2_lo, x3_lo), w2_hi, x3_hi);
        a33 = vfmaq_f32(vfmaq_f32(a33, w3_lo, x3_lo), w3_hi, x3_hi);
    }
    [
        [
            dot_bf16_tail_scalar(rem0, xr0, reduce_v4(a00)),
            dot_bf16_tail_scalar(rem1, xr0, reduce_v4(a01)),
            dot_bf16_tail_scalar(rem2, xr0, reduce_v4(a02)),
            dot_bf16_tail_scalar(rem3, xr0, reduce_v4(a03)),
        ],
        [
            dot_bf16_tail_scalar(rem0, xr1, reduce_v4(a10)),
            dot_bf16_tail_scalar(rem1, xr1, reduce_v4(a11)),
            dot_bf16_tail_scalar(rem2, xr1, reduce_v4(a12)),
            dot_bf16_tail_scalar(rem3, xr1, reduce_v4(a13)),
        ],
        [
            dot_bf16_tail_scalar(rem0, xr2, reduce_v4(a20)),
            dot_bf16_tail_scalar(rem1, xr2, reduce_v4(a21)),
            dot_bf16_tail_scalar(rem2, xr2, reduce_v4(a22)),
            dot_bf16_tail_scalar(rem3, xr2, reduce_v4(a23)),
        ],
        [
            dot_bf16_tail_scalar(rem0, xr3, reduce_v4(a30)),
            dot_bf16_tail_scalar(rem1, xr3, reduce_v4(a31)),
            dot_bf16_tail_scalar(rem2, xr3, reduce_v4(a32)),
            dot_bf16_tail_scalar(rem3, xr3, reduce_v4(a33)),
        ],
    ]
}

#[target_feature(enable = "neon")]
pub(super) fn qmm_tile4_neon<const NT: usize>(
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> [[f32; TILE_LANES]; NT] {
    let mut out = [[0.0f32; TILE_LANES]; NT];
    let mut t = 0usize;
    while t + 4 <= NT {
        if let (Some(&x0), Some(&x1), Some(&x2), Some(&x3), Some(dst4)) = (
            x_rows.get(t),
            x_rows.get(t + 1),
            x_rows.get(t + 2),
            x_rows.get(t + 3),
            out.get_mut(t..t + 4),
        ) {
            dst4.copy_from_slice(&qmm_quad_neon(rows, [x0, x1, x2, x3]));
        }
        t += 4;
    }
    while t < NT {
        if let (Some(&xt), Some(dst1)) = (x_rows.get(t), out.get_mut(t)) {
            *dst1 = qmv_tile4_neon(rows, xt);
        }
        t += 1;
    }
    out
}

#[target_feature(enable = "neon")]
pub(super) fn qmv_tile4_u16_neon(rows: [&[u8]; TILE_LANES], x_bf16: &[u16]) -> [f32; TILE_LANES] {
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &[x_bf16]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(x_s)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x_bf16.get(..cols),
    ) else {
        return [0.0; TILE_LANES];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let z = vdupq_n_f32(0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for ((((b0, b1), b2), b3), xb) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc) {
        let (x_lo, x_hi) = widen_u16x8_neon(cast(*xb));
        let (w0_lo, w0_hi) = widen_bf16x8_neon(b0);
        let (w1_lo, w1_hi) = widen_bf16x8_neon(b1);
        let (w2_lo, w2_hi) = widen_bf16x8_neon(b2);
        let (w3_lo, w3_hi) = widen_bf16x8_neon(b3);
        a0 = vfmaq_f32(vfmaq_f32(a0, w0_lo, x_lo), w0_hi, x_hi);
        a1 = vfmaq_f32(vfmaq_f32(a1, w1_lo, x_lo), w1_hi, x_hi);
        a2 = vfmaq_f32(vfmaq_f32(a2, w2_lo, x_lo), w2_hi, x_hi);
        a3 = vfmaq_f32(vfmaq_f32(a3, w3_lo, x_lo), w3_hi, x_hi);
    }
    [
        dot_bf16_u16_tail_scalar(rem0, xr, reduce_v4(a0)),
        dot_bf16_u16_tail_scalar(rem1, xr, reduce_v4(a1)),
        dot_bf16_u16_tail_scalar(rem2, xr, reduce_v4(a2)),
        dot_bf16_u16_tail_scalar(rem3, xr, reduce_v4(a3)),
    ]
}

#[target_feature(enable = "neon")]
pub(super) fn qmv_tile8_u16_neon(
    rows: [&[u8]; BF16_TILE8_LANES],
    x_bf16: &[u16],
) -> [f32; BF16_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let cols = min_rows_cols(&rows, &[x_bf16]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(w4), Some(w5), Some(w6), Some(w7), Some(x_s)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        r4.get(..wb),
        r5.get(..wb),
        r6.get(..wb),
        r7.get(..wb),
        x_bf16.get(..cols),
    ) else {
        return [0.0; BF16_TILE8_LANES];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (c4, rem4) = w4.as_chunks::<BF16_CHUNK_16B>();
    let (c5, rem5) = w5.as_chunks::<BF16_CHUNK_16B>();
    let (c6, rem6) = w6.as_chunks::<BF16_CHUNK_16B>();
    let (c7, rem7) = w7.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let z = vdupq_n_f32(0.0);
    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = (z, z, z, z, z, z, z, z);
    for (idx, xb) in xc.iter().enumerate() {
        let (Some(b0), Some(b1), Some(b2), Some(b3), Some(b4), Some(b5), Some(b6), Some(b7)) = (
            c0.get(idx),
            c1.get(idx),
            c2.get(idx),
            c3.get(idx),
            c4.get(idx),
            c5.get(idx),
            c6.get(idx),
            c7.get(idx),
        ) else {
            break;
        };
        let pf = idx + BF16_PREFETCH_CHUNKS;
        prefetch_bf16_l1(c0, pf);
        prefetch_bf16_l1(c1, pf);
        prefetch_bf16_l1(c2, pf);
        prefetch_bf16_l1(c3, pf);
        prefetch_bf16_l1(c4, pf);
        prefetch_bf16_l1(c5, pf);
        prefetch_bf16_l1(c6, pf);
        prefetch_bf16_l1(c7, pf);
        let (x_lo, x_hi) = widen_u16x8_neon(cast(*xb));
        let (w0_lo, w0_hi) = widen_bf16x8_neon(b0);
        let (w1_lo, w1_hi) = widen_bf16x8_neon(b1);
        let (w2_lo, w2_hi) = widen_bf16x8_neon(b2);
        let (w3_lo, w3_hi) = widen_bf16x8_neon(b3);
        let (w4_lo, w4_hi) = widen_bf16x8_neon(b4);
        let (w5_lo, w5_hi) = widen_bf16x8_neon(b5);
        let (w6_lo, w6_hi) = widen_bf16x8_neon(b6);
        let (w7_lo, w7_hi) = widen_bf16x8_neon(b7);
        a0 = vfmaq_f32(vfmaq_f32(a0, w0_lo, x_lo), w0_hi, x_hi);
        a1 = vfmaq_f32(vfmaq_f32(a1, w1_lo, x_lo), w1_hi, x_hi);
        a2 = vfmaq_f32(vfmaq_f32(a2, w2_lo, x_lo), w2_hi, x_hi);
        a3 = vfmaq_f32(vfmaq_f32(a3, w3_lo, x_lo), w3_hi, x_hi);
        a4 = vfmaq_f32(vfmaq_f32(a4, w4_lo, x_lo), w4_hi, x_hi);
        a5 = vfmaq_f32(vfmaq_f32(a5, w5_lo, x_lo), w5_hi, x_hi);
        a6 = vfmaq_f32(vfmaq_f32(a6, w6_lo, x_lo), w6_hi, x_hi);
        a7 = vfmaq_f32(vfmaq_f32(a7, w7_lo, x_lo), w7_hi, x_hi);
    }
    [
        dot_bf16_u16_tail_scalar(rem0, xr, reduce_v4(a0)),
        dot_bf16_u16_tail_scalar(rem1, xr, reduce_v4(a1)),
        dot_bf16_u16_tail_scalar(rem2, xr, reduce_v4(a2)),
        dot_bf16_u16_tail_scalar(rem3, xr, reduce_v4(a3)),
        dot_bf16_u16_tail_scalar(rem4, xr, reduce_v4(a4)),
        dot_bf16_u16_tail_scalar(rem5, xr, reduce_v4(a5)),
        dot_bf16_u16_tail_scalar(rem6, xr, reduce_v4(a6)),
        dot_bf16_u16_tail_scalar(rem7, xr, reduce_v4(a7)),
    ]
}

#[target_feature(enable = "neon")]
fn qmm_quad_u16_neon(rows: [&[u8]; TILE_LANES], xs: [&[u16]; 4]) -> [[f32; TILE_LANES]; 4] {
    let [r0, r1, r2, r3] = rows;
    let [x0, x1, x2, x3] = xs;
    let cols = min_rows_cols(&rows, &xs);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(s0), Some(s1), Some(s2), Some(s3)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x0.get(..cols),
        x1.get(..cols),
        x2.get(..cols),
        x3.get(..cols),
    ) else {
        return [[0.0; TILE_LANES]; 4];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (xc0, xr0) = s0.as_chunks::<LANES_8>();
    let (xc1, xr1) = s1.as_chunks::<LANES_8>();
    let (xc2, xr2) = s2.as_chunks::<LANES_8>();
    let (xc3, xr3) = s3.as_chunks::<LANES_8>();
    let z = vdupq_n_f32(0.0);
    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
    let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
    let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
    for (((((((b0, b1), b2), b3), xb0), xb1), xb2), xb3) in c0
        .iter()
        .zip(c1)
        .zip(c2)
        .zip(c3)
        .zip(xc0)
        .zip(xc1)
        .zip(xc2)
        .zip(xc3)
    {
        let (w0_lo, w0_hi) = widen_bf16x8_neon(b0);
        let (w1_lo, w1_hi) = widen_bf16x8_neon(b1);
        let (w2_lo, w2_hi) = widen_bf16x8_neon(b2);
        let (w3_lo, w3_hi) = widen_bf16x8_neon(b3);
        let (x0_lo, x0_hi) = widen_u16x8_neon(cast(*xb0));
        let (x1_lo, x1_hi) = widen_u16x8_neon(cast(*xb1));
        let (x2_lo, x2_hi) = widen_u16x8_neon(cast(*xb2));
        let (x3_lo, x3_hi) = widen_u16x8_neon(cast(*xb3));
        a00 = vfmaq_f32(vfmaq_f32(a00, w0_lo, x0_lo), w0_hi, x0_hi);
        a01 = vfmaq_f32(vfmaq_f32(a01, w1_lo, x0_lo), w1_hi, x0_hi);
        a02 = vfmaq_f32(vfmaq_f32(a02, w2_lo, x0_lo), w2_hi, x0_hi);
        a03 = vfmaq_f32(vfmaq_f32(a03, w3_lo, x0_lo), w3_hi, x0_hi);
        a10 = vfmaq_f32(vfmaq_f32(a10, w0_lo, x1_lo), w0_hi, x1_hi);
        a11 = vfmaq_f32(vfmaq_f32(a11, w1_lo, x1_lo), w1_hi, x1_hi);
        a12 = vfmaq_f32(vfmaq_f32(a12, w2_lo, x1_lo), w2_hi, x1_hi);
        a13 = vfmaq_f32(vfmaq_f32(a13, w3_lo, x1_lo), w3_hi, x1_hi);
        a20 = vfmaq_f32(vfmaq_f32(a20, w0_lo, x2_lo), w0_hi, x2_hi);
        a21 = vfmaq_f32(vfmaq_f32(a21, w1_lo, x2_lo), w1_hi, x2_hi);
        a22 = vfmaq_f32(vfmaq_f32(a22, w2_lo, x2_lo), w2_hi, x2_hi);
        a23 = vfmaq_f32(vfmaq_f32(a23, w3_lo, x2_lo), w3_hi, x2_hi);
        a30 = vfmaq_f32(vfmaq_f32(a30, w0_lo, x3_lo), w0_hi, x3_hi);
        a31 = vfmaq_f32(vfmaq_f32(a31, w1_lo, x3_lo), w1_hi, x3_hi);
        a32 = vfmaq_f32(vfmaq_f32(a32, w2_lo, x3_lo), w2_hi, x3_hi);
        a33 = vfmaq_f32(vfmaq_f32(a33, w3_lo, x3_lo), w3_hi, x3_hi);
    }
    [
        [
            dot_bf16_u16_tail_scalar(rem0, xr0, reduce_v4(a00)),
            dot_bf16_u16_tail_scalar(rem1, xr0, reduce_v4(a01)),
            dot_bf16_u16_tail_scalar(rem2, xr0, reduce_v4(a02)),
            dot_bf16_u16_tail_scalar(rem3, xr0, reduce_v4(a03)),
        ],
        [
            dot_bf16_u16_tail_scalar(rem0, xr1, reduce_v4(a10)),
            dot_bf16_u16_tail_scalar(rem1, xr1, reduce_v4(a11)),
            dot_bf16_u16_tail_scalar(rem2, xr1, reduce_v4(a12)),
            dot_bf16_u16_tail_scalar(rem3, xr1, reduce_v4(a13)),
        ],
        [
            dot_bf16_u16_tail_scalar(rem0, xr2, reduce_v4(a20)),
            dot_bf16_u16_tail_scalar(rem1, xr2, reduce_v4(a21)),
            dot_bf16_u16_tail_scalar(rem2, xr2, reduce_v4(a22)),
            dot_bf16_u16_tail_scalar(rem3, xr2, reduce_v4(a23)),
        ],
        [
            dot_bf16_u16_tail_scalar(rem0, xr3, reduce_v4(a30)),
            dot_bf16_u16_tail_scalar(rem1, xr3, reduce_v4(a31)),
            dot_bf16_u16_tail_scalar(rem2, xr3, reduce_v4(a32)),
            dot_bf16_u16_tail_scalar(rem3, xr3, reduce_v4(a33)),
        ],
    ]
}

#[target_feature(enable = "neon")]
pub(super) fn qmm_tile4_u16_neon<const NT: usize>(
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[u16]; NT],
) -> [[f32; TILE_LANES]; NT] {
    let mut out = [[0.0f32; TILE_LANES]; NT];
    let mut t = 0usize;
    while t + 4 <= NT {
        if let (Some(&x0), Some(&x1), Some(&x2), Some(&x3), Some(dst4)) = (
            x_rows.get(t),
            x_rows.get(t + 1),
            x_rows.get(t + 2),
            x_rows.get(t + 3),
            out.get_mut(t..t + 4),
        ) {
            dst4.copy_from_slice(&qmm_quad_u16_neon(rows, [x0, x1, x2, x3]));
        }
        t += 4;
    }
    while t < NT {
        if let (Some(&xt), Some(dst1)) = (x_rows.get(t), out.get_mut(t)) {
            *dst1 = qmv_tile4_u16_neon(rows, xt);
        }
        t += 1;
    }
    out
}

#[target_feature(enable = "neon")]
pub(super) fn dot_u16_neon(row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_bf16.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x_bf16.get(..cols))
    else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let mut acc = vdupq_n_f32(0.0);
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        let (w_lo, w_hi) = widen_bf16x8_neon(wb);
        let (x_lo, x_hi) = widen_u16x8_neon(cast(*xb));
        acc = vfmaq_f32(vfmaq_f32(acc, w_lo, x_lo), w_hi, x_hi);
    }
    dot_bf16_u16_tail_scalar(wr, xr, reduce_v4(acc))
}

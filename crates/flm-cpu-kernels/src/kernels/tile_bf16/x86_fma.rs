//! `x86_64` `AVX-512` (8-row / 4-row / 4×4) and `AVX2+FMA` (4-row / 4×2) register-widened `BF16`
//! FMA fallback kernels for hosts without `avx512bf16` (`L195.C`, `L196.C`).

use core::arch::x86_64::{
    __m128i, __m256, __m256i, __m512, _MM_HINT_T0, _mm_add_ps, _mm_prefetch, _mm256_add_ps,
    _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_cvtepu16_epi32, _mm256_extractf128_ps,
    _mm256_fmadd_ps, _mm256_setzero_ps, _mm256_slli_epi32, _mm512_castps_si512,
    _mm512_castps512_ps256, _mm512_castsi256_si512, _mm512_castsi512_ps, _mm512_cvtepu16_epi32,
    _mm512_extracti64x4_epi64, _mm512_fmadd_ps, _mm512_inserti64x4, _mm512_setzero_ps,
    _mm512_slli_epi32,
};

use bytemuck::cast;

use super::{
    BF16_CHUNK_16B, BF16_ELEM_BYTES, BF16_TILE8_LANES, LANES_8, TILE_LANES, common_cols,
    dot_bf16_bf16_portable, dot_bf16_f32_portable, dot_bf16_tail_scalar, dot_bf16_u16_tail_scalar,
    min_rows_cols, qmm_tile_bf16_bf16_portable, qmm_tile_bf16_f32_portable,
    qmv_tile_bf16_bf16_portable, qmv_tile_bf16_f32_portable, qmv_tile8_bf16_bf16_portable,
    qmv_tile8_bf16_f32_portable, x86_bf16,
};
use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

const LANES_16: usize = 16;
const BF16_CHUNK_32B: usize = LANES_16 * BF16_ELEM_BYTES;
const PREFETCH_CHUNKS_32B: usize = 8;

#[target_feature(enable = "avx2,fma")]
#[inline]
fn widen_bf16x8_avx2(bytes16: &[u8; BF16_CHUNK_16B]) -> __m256 {
    let v128: __m128i = cast(*bytes16);
    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v128)))
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn widen_u16x8_avx2(vals8: &[u16; LANES_8]) -> __m256 {
    let v128: __m128i = cast(*vals8);
    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v128)))
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn reduce_ymm_ps(acc: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let sum4: [f32; 4] = cast(_mm_add_ps(lo, hi));
    (sum4[0] + sum4[2]) + (sum4[1] + sum4[3])
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
fn load_f32x16_avx512(arr: &[f32; LANES_16]) -> __m512 {
    let [lo, hi]: [__m256i; 2] = cast(*arr);
    _mm512_castsi512_ps(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
fn widen_bf16x16_avx512(bytes32: &[u8; BF16_CHUNK_32B]) -> __m512 {
    let v256: __m256i = cast(*bytes32);
    _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(v256)))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
fn widen_u16x16_avx512(vals16: &[u16; LANES_16]) -> __m512 {
    let v256: __m256i = cast(*vals16);
    _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(v256)))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
pub(super) fn reduce_zmm_ps(acc: __m512) -> f32 {
    let lo256 = _mm512_castps512_ps256(acc);
    let hi256 = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(acc)));
    reduce_ymm_ps(_mm256_add_ps(lo256, hi256))
}

#[target_feature(enable = "avx512f")]
#[inline]
fn prefetch_32b(chunks: &[[u8; BF16_CHUNK_32B]], idx: usize) {
    if let Some(c) = chunks.get(idx) {
        _mm_prefetch::<_MM_HINT_T0>(c.as_ptr().cast::<i8>());
    }
}

#[target_feature(enable = "avx2,fma")]
fn dot_bf16_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = common_cols(row_bytes.len(), x.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x.get(..cols)) else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let mut acc = _mm256_setzero_ps();
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        acc = _mm256_fmadd_ps(widen_bf16x8_avx2(wb), cast(*xb), acc);
    }
    dot_bf16_tail_scalar(wr, xr, reduce_ymm_ps(acc))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn dot_bf16_avx512(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = common_cols(row_bytes.len(), x.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x.get(..cols)) else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_32B>();
    let (xc, xr) = x_s.as_chunks::<LANES_16>();
    let mut acc = _mm512_setzero_ps();
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        acc = _mm512_fmadd_ps(widen_bf16x16_avx512(wb), load_f32x16_avx512(xb), acc);
    }
    dot_bf16_tail_scalar(wr, xr, reduce_zmm_ps(acc))
}

#[target_feature(enable = "avx2,fma")]
fn qmv_tile4_avx2(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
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
    let z = _mm256_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for ((((b0, b1), b2), b3), xb) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc) {
        let xv: __m256 = cast(*xb);
        a0 = _mm256_fmadd_ps(widen_bf16x8_avx2(b0), xv, a0);
        a1 = _mm256_fmadd_ps(widen_bf16x8_avx2(b1), xv, a1);
        a2 = _mm256_fmadd_ps(widen_bf16x8_avx2(b2), xv, a2);
        a3 = _mm256_fmadd_ps(widen_bf16x8_avx2(b3), xv, a3);
    }
    [
        dot_bf16_tail_scalar(rem0, xr, reduce_ymm_ps(a0)),
        dot_bf16_tail_scalar(rem1, xr, reduce_ymm_ps(a1)),
        dot_bf16_tail_scalar(rem2, xr, reduce_ymm_ps(a2)),
        dot_bf16_tail_scalar(rem3, xr, reduce_ymm_ps(a3)),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn qmv_tile4_avx512(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_32B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_32B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_32B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_32B>();
    let (xc, xr) = x_s.as_chunks::<LANES_16>();
    let z = _mm512_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for (idx, ((((b0, b1), b2), b3), xb)) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc).enumerate() {
        let pf = idx + PREFETCH_CHUNKS_32B;
        prefetch_32b(c0, pf);
        prefetch_32b(c1, pf);
        prefetch_32b(c2, pf);
        prefetch_32b(c3, pf);
        let xv = load_f32x16_avx512(xb);
        a0 = _mm512_fmadd_ps(widen_bf16x16_avx512(b0), xv, a0);
        a1 = _mm512_fmadd_ps(widen_bf16x16_avx512(b1), xv, a1);
        a2 = _mm512_fmadd_ps(widen_bf16x16_avx512(b2), xv, a2);
        a3 = _mm512_fmadd_ps(widen_bf16x16_avx512(b3), xv, a3);
    }
    [
        dot_bf16_tail_scalar(rem0, xr, reduce_zmm_ps(a0)),
        dot_bf16_tail_scalar(rem1, xr, reduce_zmm_ps(a1)),
        dot_bf16_tail_scalar(rem2, xr, reduce_zmm_ps(a2)),
        dot_bf16_tail_scalar(rem3, xr, reduce_zmm_ps(a3)),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn qmv_tile8_avx512(rows: [&[u8]; BF16_TILE8_LANES], x: &[f32]) -> [f32; BF16_TILE8_LANES] {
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_32B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_32B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_32B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_32B>();
    let (c4, rem4) = w4.as_chunks::<BF16_CHUNK_32B>();
    let (c5, rem5) = w5.as_chunks::<BF16_CHUNK_32B>();
    let (c6, rem6) = w6.as_chunks::<BF16_CHUNK_32B>();
    let (c7, rem7) = w7.as_chunks::<BF16_CHUNK_32B>();
    let (xc, xr) = x_s.as_chunks::<LANES_16>();
    let z = _mm512_setzero_ps();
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
        let pf = idx + PREFETCH_CHUNKS_32B;
        prefetch_32b(c0, pf);
        prefetch_32b(c1, pf);
        prefetch_32b(c2, pf);
        prefetch_32b(c3, pf);
        prefetch_32b(c4, pf);
        prefetch_32b(c5, pf);
        prefetch_32b(c6, pf);
        prefetch_32b(c7, pf);
        let xv = load_f32x16_avx512(xb);
        a0 = _mm512_fmadd_ps(widen_bf16x16_avx512(b0), xv, a0);
        a1 = _mm512_fmadd_ps(widen_bf16x16_avx512(b1), xv, a1);
        a2 = _mm512_fmadd_ps(widen_bf16x16_avx512(b2), xv, a2);
        a3 = _mm512_fmadd_ps(widen_bf16x16_avx512(b3), xv, a3);
        a4 = _mm512_fmadd_ps(widen_bf16x16_avx512(b4), xv, a4);
        a5 = _mm512_fmadd_ps(widen_bf16x16_avx512(b5), xv, a5);
        a6 = _mm512_fmadd_ps(widen_bf16x16_avx512(b6), xv, a6);
        a7 = _mm512_fmadd_ps(widen_bf16x16_avx512(b7), xv, a7);
    }
    [
        dot_bf16_tail_scalar(rem0, xr, reduce_zmm_ps(a0)),
        dot_bf16_tail_scalar(rem1, xr, reduce_zmm_ps(a1)),
        dot_bf16_tail_scalar(rem2, xr, reduce_zmm_ps(a2)),
        dot_bf16_tail_scalar(rem3, xr, reduce_zmm_ps(a3)),
        dot_bf16_tail_scalar(rem4, xr, reduce_zmm_ps(a4)),
        dot_bf16_tail_scalar(rem5, xr, reduce_zmm_ps(a5)),
        dot_bf16_tail_scalar(rem6, xr, reduce_zmm_ps(a6)),
        dot_bf16_tail_scalar(rem7, xr, reduce_zmm_ps(a7)),
    ]
}

#[target_feature(enable = "avx2,fma")]
fn qmm_pair_avx2(rows: [&[u8]; TILE_LANES], x0: &[f32], x1: &[f32]) -> [[f32; TILE_LANES]; 2] {
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &[x0, x1]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(xs0), Some(xs1)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x0.get(..cols),
        x1.get(..cols),
    ) else {
        return [[0.0; TILE_LANES]; 2];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (xc0, xr0) = xs0.as_chunks::<LANES_8>();
    let (xc1, xr1) = xs1.as_chunks::<LANES_8>();
    let z = _mm256_setzero_ps();
    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
    for (((((b0, b1), b2), b3), xb0), xb1) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc0).zip(xc1) {
        let (v0, v1, v2, v3) = (
            widen_bf16x8_avx2(b0),
            widen_bf16x8_avx2(b1),
            widen_bf16x8_avx2(b2),
            widen_bf16x8_avx2(b3),
        );
        let (xv0, xv1): (__m256, __m256) = (cast(*xb0), cast(*xb1));
        a00 = _mm256_fmadd_ps(v0, xv0, a00);
        a01 = _mm256_fmadd_ps(v1, xv0, a01);
        a02 = _mm256_fmadd_ps(v2, xv0, a02);
        a03 = _mm256_fmadd_ps(v3, xv0, a03);
        a10 = _mm256_fmadd_ps(v0, xv1, a10);
        a11 = _mm256_fmadd_ps(v1, xv1, a11);
        a12 = _mm256_fmadd_ps(v2, xv1, a12);
        a13 = _mm256_fmadd_ps(v3, xv1, a13);
    }
    [
        [
            dot_bf16_tail_scalar(rem0, xr0, reduce_ymm_ps(a00)),
            dot_bf16_tail_scalar(rem1, xr0, reduce_ymm_ps(a01)),
            dot_bf16_tail_scalar(rem2, xr0, reduce_ymm_ps(a02)),
            dot_bf16_tail_scalar(rem3, xr0, reduce_ymm_ps(a03)),
        ],
        [
            dot_bf16_tail_scalar(rem0, xr1, reduce_ymm_ps(a10)),
            dot_bf16_tail_scalar(rem1, xr1, reduce_ymm_ps(a11)),
            dot_bf16_tail_scalar(rem2, xr1, reduce_ymm_ps(a12)),
            dot_bf16_tail_scalar(rem3, xr1, reduce_ymm_ps(a13)),
        ],
    ]
}

#[target_feature(enable = "avx2,fma")]
fn qmm_tile4_avx2<const NT: usize>(
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> [[f32; TILE_LANES]; NT] {
    let mut out = [[0.0f32; TILE_LANES]; NT];
    let mut t = 0usize;
    while t + 2 <= NT {
        if let (Some(&x0), Some(&x1), Some(dst2)) =
            (x_rows.get(t), x_rows.get(t + 1), out.get_mut(t..t + 2))
        {
            dst2.copy_from_slice(&qmm_pair_avx2(rows, x0, x1));
        }
        t += 2;
    }
    if t < NT
        && let (Some(&xt), Some(dst1)) = (x_rows.get(t), out.get_mut(t))
    {
        *dst1 = qmv_tile4_avx2(rows, xt);
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn qmm_quad_avx512(rows: [&[u8]; TILE_LANES], xs: [&[f32]; 4]) -> [[f32; TILE_LANES]; 4] {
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_32B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_32B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_32B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_32B>();
    let (xc0, xr0) = s0.as_chunks::<LANES_16>();
    let (xc1, xr1) = s1.as_chunks::<LANES_16>();
    let (xc2, xr2) = s2.as_chunks::<LANES_16>();
    let (xc3, xr3) = s3.as_chunks::<LANES_16>();
    let z = _mm512_setzero_ps();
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
        let (v0, v1, v2, v3) = (
            widen_bf16x16_avx512(b0),
            widen_bf16x16_avx512(b1),
            widen_bf16x16_avx512(b2),
            widen_bf16x16_avx512(b3),
        );
        let (xv0, xv1, xv2, xv3) = (
            load_f32x16_avx512(xb0),
            load_f32x16_avx512(xb1),
            load_f32x16_avx512(xb2),
            load_f32x16_avx512(xb3),
        );
        a00 = _mm512_fmadd_ps(v0, xv0, a00);
        a01 = _mm512_fmadd_ps(v1, xv0, a01);
        a02 = _mm512_fmadd_ps(v2, xv0, a02);
        a03 = _mm512_fmadd_ps(v3, xv0, a03);
        a10 = _mm512_fmadd_ps(v0, xv1, a10);
        a11 = _mm512_fmadd_ps(v1, xv1, a11);
        a12 = _mm512_fmadd_ps(v2, xv1, a12);
        a13 = _mm512_fmadd_ps(v3, xv1, a13);
        a20 = _mm512_fmadd_ps(v0, xv2, a20);
        a21 = _mm512_fmadd_ps(v1, xv2, a21);
        a22 = _mm512_fmadd_ps(v2, xv2, a22);
        a23 = _mm512_fmadd_ps(v3, xv2, a23);
        a30 = _mm512_fmadd_ps(v0, xv3, a30);
        a31 = _mm512_fmadd_ps(v1, xv3, a31);
        a32 = _mm512_fmadd_ps(v2, xv3, a32);
        a33 = _mm512_fmadd_ps(v3, xv3, a33);
    }
    [
        [
            dot_bf16_tail_scalar(rem0, xr0, reduce_zmm_ps(a00)),
            dot_bf16_tail_scalar(rem1, xr0, reduce_zmm_ps(a01)),
            dot_bf16_tail_scalar(rem2, xr0, reduce_zmm_ps(a02)),
            dot_bf16_tail_scalar(rem3, xr0, reduce_zmm_ps(a03)),
        ],
        [
            dot_bf16_tail_scalar(rem0, xr1, reduce_zmm_ps(a10)),
            dot_bf16_tail_scalar(rem1, xr1, reduce_zmm_ps(a11)),
            dot_bf16_tail_scalar(rem2, xr1, reduce_zmm_ps(a12)),
            dot_bf16_tail_scalar(rem3, xr1, reduce_zmm_ps(a13)),
        ],
        [
            dot_bf16_tail_scalar(rem0, xr2, reduce_zmm_ps(a20)),
            dot_bf16_tail_scalar(rem1, xr2, reduce_zmm_ps(a21)),
            dot_bf16_tail_scalar(rem2, xr2, reduce_zmm_ps(a22)),
            dot_bf16_tail_scalar(rem3, xr2, reduce_zmm_ps(a23)),
        ],
        [
            dot_bf16_tail_scalar(rem0, xr3, reduce_zmm_ps(a30)),
            dot_bf16_tail_scalar(rem1, xr3, reduce_zmm_ps(a31)),
            dot_bf16_tail_scalar(rem2, xr3, reduce_zmm_ps(a32)),
            dot_bf16_tail_scalar(rem3, xr3, reduce_zmm_ps(a33)),
        ],
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn qmm_tile4_avx512<const NT: usize>(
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
            dst4.copy_from_slice(&qmm_quad_avx512(rows, [x0, x1, x2, x3]));
        }
        t += 4;
    }
    while t < NT {
        if let (Some(&xt), Some(dst1)) = (x_rows.get(t), out.get_mut(t)) {
            *dst1 = qmv_tile4_avx512(rows, xt);
        }
        t += 1;
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn dot_bf16_u16_avx512(row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_bf16.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x_bf16.get(..cols))
    else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_32B>();
    let (xc, xr) = x_s.as_chunks::<LANES_16>();
    let mut acc = _mm512_setzero_ps();
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        acc = _mm512_fmadd_ps(widen_bf16x16_avx512(wb), widen_u16x16_avx512(xb), acc);
    }
    dot_bf16_u16_tail_scalar(wr, xr, reduce_zmm_ps(acc))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn qmv_tile8_u16_avx512(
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_32B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_32B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_32B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_32B>();
    let (c4, rem4) = w4.as_chunks::<BF16_CHUNK_32B>();
    let (c5, rem5) = w5.as_chunks::<BF16_CHUNK_32B>();
    let (c6, rem6) = w6.as_chunks::<BF16_CHUNK_32B>();
    let (c7, rem7) = w7.as_chunks::<BF16_CHUNK_32B>();
    let (xc, xr) = x_s.as_chunks::<LANES_16>();
    let z = _mm512_setzero_ps();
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
        let xv = widen_u16x16_avx512(xb);
        a0 = _mm512_fmadd_ps(widen_bf16x16_avx512(b0), xv, a0);
        a1 = _mm512_fmadd_ps(widen_bf16x16_avx512(b1), xv, a1);
        a2 = _mm512_fmadd_ps(widen_bf16x16_avx512(b2), xv, a2);
        a3 = _mm512_fmadd_ps(widen_bf16x16_avx512(b3), xv, a3);
        a4 = _mm512_fmadd_ps(widen_bf16x16_avx512(b4), xv, a4);
        a5 = _mm512_fmadd_ps(widen_bf16x16_avx512(b5), xv, a5);
        a6 = _mm512_fmadd_ps(widen_bf16x16_avx512(b6), xv, a6);
        a7 = _mm512_fmadd_ps(widen_bf16x16_avx512(b7), xv, a7);
    }
    [
        dot_bf16_u16_tail_scalar(rem0, xr, reduce_zmm_ps(a0)),
        dot_bf16_u16_tail_scalar(rem1, xr, reduce_zmm_ps(a1)),
        dot_bf16_u16_tail_scalar(rem2, xr, reduce_zmm_ps(a2)),
        dot_bf16_u16_tail_scalar(rem3, xr, reduce_zmm_ps(a3)),
        dot_bf16_u16_tail_scalar(rem4, xr, reduce_zmm_ps(a4)),
        dot_bf16_u16_tail_scalar(rem5, xr, reduce_zmm_ps(a5)),
        dot_bf16_u16_tail_scalar(rem6, xr, reduce_zmm_ps(a6)),
        dot_bf16_u16_tail_scalar(rem7, xr, reduce_zmm_ps(a7)),
    ]
}

#[target_feature(enable = "avx2,fma")]
fn dot_bf16_u16_avx2(row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_bf16.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x_bf16.get(..cols))
    else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let mut acc = _mm256_setzero_ps();
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        acc = _mm256_fmadd_ps(widen_bf16x8_avx2(wb), widen_u16x8_avx2(xb), acc);
    }
    dot_bf16_u16_tail_scalar(wr, xr, reduce_ymm_ps(acc))
}

#[target_feature(enable = "avx2,fma")]
fn qmv_tile4_u16_avx2(rows: [&[u8]; TILE_LANES], x_bf16: &[u16]) -> [f32; TILE_LANES] {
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
    let z = _mm256_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for ((((b0, b1), b2), b3), xb) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc) {
        let xv = widen_u16x8_avx2(xb);
        a0 = _mm256_fmadd_ps(widen_bf16x8_avx2(b0), xv, a0);
        a1 = _mm256_fmadd_ps(widen_bf16x8_avx2(b1), xv, a1);
        a2 = _mm256_fmadd_ps(widen_bf16x8_avx2(b2), xv, a2);
        a3 = _mm256_fmadd_ps(widen_bf16x8_avx2(b3), xv, a3);
    }
    [
        dot_bf16_u16_tail_scalar(rem0, xr, reduce_ymm_ps(a0)),
        dot_bf16_u16_tail_scalar(rem1, xr, reduce_ymm_ps(a1)),
        dot_bf16_u16_tail_scalar(rem2, xr, reduce_ymm_ps(a2)),
        dot_bf16_u16_tail_scalar(rem3, xr, reduce_ymm_ps(a3)),
    ]
}

#[inline]
pub(super) fn dot_bf16_f32_x86(tier: CpuKernelTier, row_bytes: &[u8], x: &[f32]) -> f32 {
    if let Some(v) = x86_bf16::try_dot_bf16_f32_dpbf16(tier, row_bytes, x) {
        return v;
    }
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { dot_bf16_avx512(row_bytes, x) }
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { dot_bf16_avx2(row_bytes, x) }
        }
        _ => dot_bf16_f32_portable(row_bytes, x),
    }
}

#[inline]
pub(super) fn qmv_tile4_bf16_f32_x86(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[f32],
) -> [f32; TILE_LANES] {
    if let Some(v) = x86_bf16::try_qmv_tile4_bf16_f32_dpbf16(tier, rows, x) {
        return v;
    }
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { qmv_tile4_avx512(rows, x) }
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { qmv_tile4_avx2(rows, x) }
        }
        _ => qmv_tile_bf16_f32_portable(rows, x),
    }
}

#[inline]
pub(super) fn qmv_tile8_bf16_f32_x86(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x: &[f32],
) -> [f32; BF16_TILE8_LANES] {
    if let Some(v) = x86_bf16::try_qmv_tile8_bf16_f32_dpbf16(tier, rows, x) {
        return v;
    }
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { qmv_tile8_avx512(rows, x) }
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
            // SAFETY: Verified runtime support for `avx2,fma`.
            let lo = unsafe { qmv_tile4_avx2([r0, r1, r2, r3], x) };
            // SAFETY: Verified runtime support for `avx2,fma`.
            let hi = unsafe { qmv_tile4_avx2([r4, r5, r6, r7], x) };
            [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
        }
        _ => qmv_tile8_bf16_f32_portable(rows, x),
    }
}

#[inline]
pub(super) fn qmm_tile4_bf16_f32_x86<const NT: usize>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> [[f32; TILE_LANES]; NT] {
    if let Some(v) = x86_bf16::try_qmm_tile4_bf16_f32_dpbf16(tier, rows, x_rows) {
        return v;
    }
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { qmm_tile4_avx512(rows, x_rows) }
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { qmm_tile4_avx2(rows, x_rows) }
        }
        _ => qmm_tile_bf16_f32_portable(rows, x_rows),
    }
}

#[inline]
pub(super) fn dot_bf16_bf16_fma(tier: CpuKernelTier, row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { dot_bf16_u16_avx512(row_bytes, x_bf16) }
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { dot_bf16_u16_avx2(row_bytes, x_bf16) }
        }
        _ => dot_bf16_bf16_portable(row_bytes, x_bf16),
    }
}

#[inline]
pub(super) fn qmv_tile4_bf16_bf16_fma(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_bf16: &[u16],
) -> [f32; TILE_LANES] {
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            rows.map(|r| unsafe { dot_bf16_u16_avx512(r, x_bf16) })
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { qmv_tile4_u16_avx2(rows, x_bf16) }
        }
        _ => qmv_tile_bf16_bf16_portable(rows, x_bf16),
    }
}

#[inline]
pub(super) fn qmv_tile8_bf16_bf16_fma(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x_bf16: &[u16],
) -> [f32; BF16_TILE8_LANES] {
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { qmv_tile8_u16_avx512(rows, x_bf16) }
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
            // SAFETY: Verified runtime support for `avx2,fma`.
            let lo = unsafe { qmv_tile4_u16_avx2([r0, r1, r2, r3], x_bf16) };
            // SAFETY: Verified runtime support for `avx2,fma`.
            let hi = unsafe { qmv_tile4_u16_avx2([r4, r5, r6, r7], x_bf16) };
            [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
        }
        _ => qmv_tile8_bf16_bf16_portable(rows, x_bf16),
    }
}

#[inline]
pub(super) fn qmm_tile4_bf16_bf16_fma<const NT: usize>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[u16]; NT],
) -> [[f32; TILE_LANES]; NT] {
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            x_rows.map(|xt| rows.map(|r| unsafe { dot_bf16_u16_avx512(r, xt) }))
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            x_rows.map(|xt| unsafe { qmv_tile4_u16_avx2(rows, xt) })
        }
        _ => qmm_tile_bf16_bf16_portable(rows, x_rows),
    }
}

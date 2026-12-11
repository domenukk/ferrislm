//! Runtime-dispatched `AVX-512 BF16` (`_mm512_cvtne2ps_pbh` + `_mm512_dpbf16_ps`) 1-row, 4-row,
//! 8-row GEMV, and 4×4 GEMM kernels with software L1 prefetching (`L196.C`).

use core::arch::x86_64::{
    __m512, __m512bh, __m512i, _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_and_si512,
    _mm512_castsi512_ps, _mm512_cmpeq_epi32_mask, _mm512_cvtepu16_epi32, _mm512_cvtne2ps_pbh,
    _mm512_dpbf16_ps, _mm512_extracti64x4_epi64, _mm512_loadu_epi8, _mm512_loadu_epi16,
    _mm512_loadu_ps, _mm512_maskz_sub_ps, _mm512_set1_epi32, _mm512_setzero_ps, _mm512_slli_epi32,
    _mm512_storeu_epi16,
};
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::cast;

use super::{
    BF16_ELEM_BYTES, BF16_TILE8_LANES, TILE_LANES, common_cols, min_rows_cols,
    quantize_f32_to_bf16_scalar, split_f32_to_bf16_pair_scalar, x86_fma,
};
use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

const LANES_16: usize = 16;
const LANES_32: usize = 32;
const BF16_CHUNK_64B: usize = LANES_32 * BF16_ELEM_BYTES;
/// Software L1 prefetch distance (`4` 64-byte cache lines = `256 B` ahead per weight row).
const PREFETCH_CHUNKS: usize = 4;
const F32_EXP_MASK_I32: i32 = 0x7F80_0000_u32.cast_signed();

const PROBE_UNINIT: u8 = 0;
const PROBE_ABSENT: u8 = 1;
const PROBE_PRESENT: u8 = 2;
static HAS_AVX512_BF16: AtomicU8 = AtomicU8::new(PROBE_UNINIT);

#[inline]
pub(super) fn detect_avx512_bf16() -> bool {
    match HAS_AVX512_BF16.load(Ordering::Relaxed) {
        PROBE_PRESENT => true,
        PROBE_ABSENT => false,
        _ => {
            let feats = CpuFeatureSet::detect();
            let supported = feats.supports_tier(CpuKernelTier::Avx512)
                && feats.fma()
                && std::arch::is_x86_feature_detected!("avx512bf16");
            HAS_AVX512_BF16.store(
                if supported {
                    PROBE_PRESENT
                } else {
                    PROBE_ABSENT
                },
                Ordering::Relaxed,
            );
            supported
        }
    }
}

#[inline]
pub(super) fn tier_uses_avx512_bf16(tier: CpuKernelTier) -> bool {
    matches!(tier, CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni) && detect_avx512_bf16()
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
#[inline]
fn load_bh_u8x64(bytes64: &[u8; BF16_CHUNK_64B]) -> __m512bh {
    let ptr = bytes64.as_ptr().cast::<i8>();
    // SAFETY: `bytes64` is a valid 64-byte slice; `_mm512_loadu_epi8` supports unaligned reads.
    let vi = unsafe { _mm512_loadu_epi8(ptr) };
    // SAFETY: `__m512i` and `__m512bh` are both 512-bit ZMM vector types with identical layout.
    unsafe { core::mem::transmute::<__m512i, __m512bh>(vi) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
#[inline]
fn load_bh_u16x32(vals32: &[u16; LANES_32]) -> __m512bh {
    let ptr = vals32.as_ptr().cast::<i16>();
    // SAFETY: `vals32` is a valid 64-byte `[u16; 32]`; `_mm512_loadu_epi16` supports 2B alignment.
    let vi = unsafe { _mm512_loadu_epi16(ptr) };
    // SAFETY: `__m512i` and `__m512bh` are both 512-bit ZMM vector types with identical layout.
    unsafe { core::mem::transmute::<__m512i, __m512bh>(vi) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
#[inline]
fn store_bh_u16x32(v: __m512bh) -> [u16; LANES_32] {
    // SAFETY: `__m512bh` and `__m512i` are both 512-bit ZMM vector types with identical layout.
    let vi: __m512i = unsafe { core::mem::transmute::<__m512bh, __m512i>(v) };
    let mut out = [0u16; LANES_32];
    let ptr = out.as_mut_ptr().cast::<i16>();
    // SAFETY: `out` is a valid writable 64-byte `[u16; 32]` buffer.
    unsafe { _mm512_storeu_epi16(ptr, vi) };
    out
}

#[target_feature(enable = "avx512f")]
#[inline]
fn load_f32x16(arr: &[f32; LANES_16]) -> __m512 {
    let ptr = arr.as_ptr();
    // SAFETY: `arr` is a valid 64-byte `[f32; 16]` reference.
    unsafe { _mm512_loadu_ps(ptr) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
fn cvt_f32x32_to_bh(arr: &[f32; LANES_32]) -> __m512bh {
    let [lo, hi]: [[f32; LANES_16]; 2] = cast(*arr);
    // `_mm512_cvtne2ps_pbh(a, b)` places `b` in lanes `0..16` and `a` in lanes `16..32`.
    _mm512_cvtne2ps_pbh(load_f32x16(&hi), load_f32x16(&lo))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
fn split_f32x32_to_bh_pair(arr: &[f32; LANES_32]) -> (__m512bh, __m512bh) {
    let [lo_a, hi_a]: [[f32; LANES_16]; 2] = cast(*arr);
    let x_lo = load_f32x16(&lo_a);
    let x_hi = load_f32x16(&hi_a);
    let bh_hi = _mm512_cvtne2ps_pbh(x_hi, x_lo);
    // SAFETY: `__m512bh` and `__m512i` share identical 512-bit ZMM representation.
    let hi_i: __m512i = unsafe { core::mem::transmute::<__m512bh, __m512i>(bh_hi) };
    let w_lo_i =
        _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<0>(hi_i)));
    let w_hi_i =
        _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(hi_i)));
    let exp_mask = _mm512_set1_epi32(F32_EXP_MASK_I32);
    let fin_lo = !_mm512_cmpeq_epi32_mask(_mm512_and_si512(w_lo_i, exp_mask), exp_mask);
    let fin_hi = !_mm512_cmpeq_epi32_mask(_mm512_and_si512(w_hi_i, exp_mask), exp_mask);
    let rem_lo = _mm512_maskz_sub_ps(fin_lo, x_lo, _mm512_castsi512_ps(w_lo_i));
    let rem_hi = _mm512_maskz_sub_ps(fin_hi, x_hi, _mm512_castsi512_ps(w_hi_i));
    let bh_lo = _mm512_cvtne2ps_pbh(rem_hi, rem_lo);
    (bh_hi, bh_lo)
}

#[target_feature(enable = "avx512f")]
#[inline]
fn prefetch_chunk(chunks: &[[u8; BF16_CHUNK_64B]], next_idx: usize) {
    if let Some(future) = chunks.get(next_idx) {
        _mm_prefetch::<_MM_HINT_T0>(future.as_ptr().cast::<i8>());
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
fn quantize_bf16_avx512(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let (Some(s), Some(d)) = (src.get(..n), dst.get_mut(..n)) else {
        return;
    };
    let (sc, sr) = s.as_chunks::<LANES_32>();
    let (dc, dr) = d.as_chunks_mut::<LANES_32>();
    for (xb, ob) in sc.iter().zip(dc.iter_mut()) {
        *ob = store_bh_u16x32(cvt_f32x32_to_bh(xb));
    }
    quantize_f32_to_bf16_scalar(sr, dr);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
fn split_bf16_pair_avx512(src: &[f32], dst_hi: &mut [u16], dst_lo: &mut [u16]) {
    let n = src.len().min(dst_hi.len()).min(dst_lo.len());
    let (Some(s), Some(dh), Some(dl)) = (src.get(..n), dst_hi.get_mut(..n), dst_lo.get_mut(..n))
    else {
        return;
    };
    let (sc, sr) = s.as_chunks::<LANES_32>();
    let (dhc, dhr) = dh.as_chunks_mut::<LANES_32>();
    let (dlc, dlr) = dl.as_chunks_mut::<LANES_32>();
    for ((xb, oh), ol) in sc.iter().zip(dhc.iter_mut()).zip(dlc.iter_mut()) {
        let (bh_h, bh_l) = split_f32x32_to_bh_pair(xb);
        *oh = store_bh_u16x32(bh_h);
        *ol = store_bh_u16x32(bh_l);
    }
    split_f32_to_bf16_pair_scalar(sr, dhr, dlr);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
#[inline]
fn finish_tail_bf16(acc: __m512, w_rem: &[u8], x_rem: &[u16]) -> f32 {
    let mut cur = acc;
    if !x_rem.is_empty() {
        let mut wp = [0u8; BF16_CHUNK_64B];
        let mut xp = [0u16; LANES_32];
        let wb = x_rem.len() * BF16_ELEM_BYTES;
        if let (Some(wd), Some(ws), Some(xd)) =
            (wp.get_mut(..wb), w_rem.get(..wb), xp.get_mut(..x_rem.len()))
        {
            wd.copy_from_slice(ws);
            xd.copy_from_slice(x_rem);
            cur = _mm512_dpbf16_ps(cur, load_bh_u8x64(&wp), load_bh_u16x32(&xp));
        }
    }
    x86_fma::reduce_zmm_ps(cur)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
#[inline]
fn finish_tail_pair(
    acc_hi: __m512,
    acc_lo: __m512,
    w_rem: &[u8],
    hi_tail: &[u16],
    lo_tail: &[u16],
) -> f32 {
    let (mut ch, mut cl) = (acc_hi, acc_lo);
    let n = hi_tail.len().min(lo_tail.len());
    if n > 0 {
        let mut wp = [0u8; BF16_CHUNK_64B];
        let mut top_pad = [0u16; LANES_32];
        let mut bot_pad = [0u16; LANES_32];
        let wb = n * BF16_ELEM_BYTES;
        if let (Some(wd), Some(ws), Some(hd), Some(hs), Some(ld), Some(ls)) = (
            wp.get_mut(..wb),
            w_rem.get(..wb),
            top_pad.get_mut(..n),
            hi_tail.get(..n),
            bot_pad.get_mut(..n),
            lo_tail.get(..n),
        ) {
            wd.copy_from_slice(ws);
            hd.copy_from_slice(hs);
            ld.copy_from_slice(ls);
            let wv = load_bh_u8x64(&wp);
            ch = _mm512_dpbf16_ps(ch, wv, load_bh_u16x32(&top_pad));
            cl = _mm512_dpbf16_ps(cl, wv, load_bh_u16x32(&bot_pad));
        }
    }
    x86_fma::reduce_zmm_ps(_mm512_add_ps(ch, cl))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
#[inline]
fn finish_tail_f32_pair(acc_hi: __m512, acc_lo: __m512, w_rem: &[u8], x_rem: &[f32]) -> f32 {
    let (mut ch, mut cl) = (acc_hi, acc_lo);
    let n = x_rem.len();
    if n > 0 {
        let mut wp = [0u8; BF16_CHUNK_64B];
        let mut xp = [0.0f32; LANES_32];
        let wb = n * BF16_ELEM_BYTES;
        if let (Some(wd), Some(ws), Some(xd)) = (wp.get_mut(..wb), w_rem.get(..wb), xp.get_mut(..n))
        {
            wd.copy_from_slice(ws);
            xd.copy_from_slice(x_rem);
            let wv = load_bh_u8x64(&wp);
            let (vh, vl) = split_f32x32_to_bh_pair(&xp);
            ch = _mm512_dpbf16_ps(ch, wv, vh);
            cl = _mm512_dpbf16_ps(cl, wv, vl);
        }
    }
    x86_fma::reduce_zmm_ps(_mm512_add_ps(ch, cl))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn dot_bf16_bf16_inner(row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_bf16.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x_bf16.get(..cols))
    else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_64B>();
    let (xc, xr) = x_s.as_chunks::<LANES_32>();
    let mut acc = _mm512_setzero_ps();
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        acc = _mm512_dpbf16_ps(acc, load_bh_u8x64(wb), load_bh_u16x32(xb));
    }
    finish_tail_bf16(acc, wr, xr)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmv_tile4_bf16_bf16_inner(rows: [&[u8]; TILE_LANES], x_bf16: &[u16]) -> [f32; TILE_LANES] {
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_64B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_64B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_64B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_64B>();
    let (xc, xr) = x_s.as_chunks::<LANES_32>();
    let z = _mm512_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for (idx, ((((b0, b1), b2), b3), xb)) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc).enumerate() {
        let pf = idx + PREFETCH_CHUNKS;
        prefetch_chunk(c0, pf);
        prefetch_chunk(c1, pf);
        prefetch_chunk(c2, pf);
        prefetch_chunk(c3, pf);
        let xv = load_bh_u16x32(xb);
        a0 = _mm512_dpbf16_ps(a0, load_bh_u8x64(b0), xv);
        a1 = _mm512_dpbf16_ps(a1, load_bh_u8x64(b1), xv);
        a2 = _mm512_dpbf16_ps(a2, load_bh_u8x64(b2), xv);
        a3 = _mm512_dpbf16_ps(a3, load_bh_u8x64(b3), xv);
    }
    [
        finish_tail_bf16(a0, rem0, xr),
        finish_tail_bf16(a1, rem1, xr),
        finish_tail_bf16(a2, rem2, xr),
        finish_tail_bf16(a3, rem3, xr),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmv_tile8_bf16_bf16_inner(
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_64B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_64B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_64B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_64B>();
    let (c4, rem4) = w4.as_chunks::<BF16_CHUNK_64B>();
    let (c5, rem5) = w5.as_chunks::<BF16_CHUNK_64B>();
    let (c6, rem6) = w6.as_chunks::<BF16_CHUNK_64B>();
    let (c7, rem7) = w7.as_chunks::<BF16_CHUNK_64B>();
    let (xc, xr) = x_s.as_chunks::<LANES_32>();
    // 8 ZMM accumulators + 1 activation ZMM + 1 weight ZMM = 10 ZMMs <= 32 (zero spills!).
    let z = _mm512_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (mut a4, mut a5, mut a6, mut a7) = (z, z, z, z);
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
        let pf = idx + PREFETCH_CHUNKS;
        prefetch_chunk(c0, pf);
        prefetch_chunk(c1, pf);
        prefetch_chunk(c2, pf);
        prefetch_chunk(c3, pf);
        prefetch_chunk(c4, pf);
        prefetch_chunk(c5, pf);
        prefetch_chunk(c6, pf);
        prefetch_chunk(c7, pf);
        let xv = load_bh_u16x32(xb);
        a0 = _mm512_dpbf16_ps(a0, load_bh_u8x64(b0), xv);
        a1 = _mm512_dpbf16_ps(a1, load_bh_u8x64(b1), xv);
        a2 = _mm512_dpbf16_ps(a2, load_bh_u8x64(b2), xv);
        a3 = _mm512_dpbf16_ps(a3, load_bh_u8x64(b3), xv);
        a4 = _mm512_dpbf16_ps(a4, load_bh_u8x64(b4), xv);
        a5 = _mm512_dpbf16_ps(a5, load_bh_u8x64(b5), xv);
        a6 = _mm512_dpbf16_ps(a6, load_bh_u8x64(b6), xv);
        a7 = _mm512_dpbf16_ps(a7, load_bh_u8x64(b7), xv);
    }
    [
        finish_tail_bf16(a0, rem0, xr),
        finish_tail_bf16(a1, rem1, xr),
        finish_tail_bf16(a2, rem2, xr),
        finish_tail_bf16(a3, rem3, xr),
        finish_tail_bf16(a4, rem4, xr),
        finish_tail_bf16(a5, rem5, xr),
        finish_tail_bf16(a6, rem6, xr),
        finish_tail_bf16(a7, rem7, xr),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmm_tile4_quad_bf16_inner(rows: [&[u8]; TILE_LANES], xs: [&[u16]; 4]) -> [[f32; TILE_LANES]; 4] {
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_64B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_64B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_64B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_64B>();
    let (xc0, xr0) = s0.as_chunks::<LANES_32>();
    let (xc1, xr1) = s1.as_chunks::<LANES_32>();
    let (xc2, xr2) = s2.as_chunks::<LANES_32>();
    let (xc3, xr3) = s3.as_chunks::<LANES_32>();
    // 16 ZMM accumulators + 4 weight ZMMs + 4 activation ZMMs = 24 ZMMs <= 32 (zero spills, 2x FLOP/clk!).
    let z = _mm512_setzero_ps();
    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
    let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
    let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
    for (idx, ((((((b0, b1), b2), b3), xb0), xb1), (xb2, xb3))) in c0
        .iter()
        .zip(c1)
        .zip(c2)
        .zip(c3)
        .zip(xc0)
        .zip(xc1)
        .zip(xc2.iter().zip(xc3))
        .enumerate()
    {
        let pf = idx + PREFETCH_CHUNKS;
        prefetch_chunk(c0, pf);
        prefetch_chunk(c1, pf);
        prefetch_chunk(c2, pf);
        prefetch_chunk(c3, pf);
        let (v0, v1, v2, v3) = (
            load_bh_u8x64(b0),
            load_bh_u8x64(b1),
            load_bh_u8x64(b2),
            load_bh_u8x64(b3),
        );
        let (xv0, xv1, xv2, xv3) = (
            load_bh_u16x32(xb0),
            load_bh_u16x32(xb1),
            load_bh_u16x32(xb2),
            load_bh_u16x32(xb3),
        );
        a00 = _mm512_dpbf16_ps(a00, v0, xv0);
        a01 = _mm512_dpbf16_ps(a01, v1, xv0);
        a02 = _mm512_dpbf16_ps(a02, v2, xv0);
        a03 = _mm512_dpbf16_ps(a03, v3, xv0);
        a10 = _mm512_dpbf16_ps(a10, v0, xv1);
        a11 = _mm512_dpbf16_ps(a11, v1, xv1);
        a12 = _mm512_dpbf16_ps(a12, v2, xv1);
        a13 = _mm512_dpbf16_ps(a13, v3, xv1);
        a20 = _mm512_dpbf16_ps(a20, v0, xv2);
        a21 = _mm512_dpbf16_ps(a21, v1, xv2);
        a22 = _mm512_dpbf16_ps(a22, v2, xv2);
        a23 = _mm512_dpbf16_ps(a23, v3, xv2);
        a30 = _mm512_dpbf16_ps(a30, v0, xv3);
        a31 = _mm512_dpbf16_ps(a31, v1, xv3);
        a32 = _mm512_dpbf16_ps(a32, v2, xv3);
        a33 = _mm512_dpbf16_ps(a33, v3, xv3);
    }
    [
        [
            finish_tail_bf16(a00, rem0, xr0),
            finish_tail_bf16(a01, rem1, xr0),
            finish_tail_bf16(a02, rem2, xr0),
            finish_tail_bf16(a03, rem3, xr0),
        ],
        [
            finish_tail_bf16(a10, rem0, xr1),
            finish_tail_bf16(a11, rem1, xr1),
            finish_tail_bf16(a12, rem2, xr1),
            finish_tail_bf16(a13, rem3, xr1),
        ],
        [
            finish_tail_bf16(a20, rem0, xr2),
            finish_tail_bf16(a21, rem1, xr2),
            finish_tail_bf16(a22, rem2, xr2),
            finish_tail_bf16(a23, rem3, xr2),
        ],
        [
            finish_tail_bf16(a30, rem0, xr3),
            finish_tail_bf16(a31, rem1, xr3),
            finish_tail_bf16(a32, rem2, xr3),
            finish_tail_bf16(a33, rem3, xr3),
        ],
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmm_tile4_bf16_bf16_inner<const NT: usize>(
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
            dst4.copy_from_slice(&qmm_tile4_quad_bf16_inner(rows, [x0, x1, x2, x3]));
        }
        t += 4;
    }
    while t < NT {
        if let (Some(&xt), Some(dst1)) = (x_rows.get(t), out.get_mut(t)) {
            *dst1 = qmv_tile4_bf16_bf16_inner(rows, xt);
        }
        t += 1;
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn dot_pair_inner(row_bytes: &[u8], x_hi: &[u16], x_lo: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_hi.len().min(x_lo.len()));
    let (Some(w_s), Some(top_slice), Some(bot_slice)) = (
        row_bytes.get(..cols * BF16_ELEM_BYTES),
        x_hi.get(..cols),
        x_lo.get(..cols),
    ) else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_64B>();
    let (top_c, top_r) = top_slice.as_chunks::<LANES_32>();
    let (bot_c, bot_r) = bot_slice.as_chunks::<LANES_32>();
    let (mut ah, mut al) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    for ((wb, tb), bb) in wc.iter().zip(top_c.iter()).zip(bot_c.iter()) {
        let wv = load_bh_u8x64(wb);
        ah = _mm512_dpbf16_ps(ah, wv, load_bh_u16x32(tb));
        al = _mm512_dpbf16_ps(al, wv, load_bh_u16x32(bb));
    }
    finish_tail_pair(ah, al, wr, top_r, bot_r)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn dot_f32_dpbf16_inner(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = common_cols(row_bytes.len(), x.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x.get(..cols)) else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_64B>();
    let (xc, xr) = x_s.as_chunks::<LANES_32>();
    let (mut ah, mut al) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        let wv = load_bh_u8x64(wb);
        let (vh, vl) = split_f32x32_to_bh_pair(xb);
        ah = _mm512_dpbf16_ps(ah, wv, vh);
        al = _mm512_dpbf16_ps(al, wv, vl);
    }
    finish_tail_f32_pair(ah, al, wr, xr)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmv_tile4_f32_dpbf16_inner(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_64B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_64B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_64B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_64B>();
    let (xc, xr) = x_s.as_chunks::<LANES_32>();
    let z = _mm512_setzero_ps();
    let (mut h0, mut h1, mut h2, mut h3) = (z, z, z, z);
    let (mut l0, mut l1, mut l2, mut l3) = (z, z, z, z);
    for (idx, ((((b0, b1), b2), b3), xb)) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc).enumerate() {
        let pf = idx + PREFETCH_CHUNKS;
        prefetch_chunk(c0, pf);
        prefetch_chunk(c1, pf);
        prefetch_chunk(c2, pf);
        prefetch_chunk(c3, pf);
        let (vh, vl) = split_f32x32_to_bh_pair(xb);
        let (v0, v1, v2, v3) = (
            load_bh_u8x64(b0),
            load_bh_u8x64(b1),
            load_bh_u8x64(b2),
            load_bh_u8x64(b3),
        );
        h0 = _mm512_dpbf16_ps(h0, v0, vh);
        l0 = _mm512_dpbf16_ps(l0, v0, vl);
        h1 = _mm512_dpbf16_ps(h1, v1, vh);
        l1 = _mm512_dpbf16_ps(l1, v1, vl);
        h2 = _mm512_dpbf16_ps(h2, v2, vh);
        l2 = _mm512_dpbf16_ps(l2, v2, vl);
        h3 = _mm512_dpbf16_ps(h3, v3, vh);
        l3 = _mm512_dpbf16_ps(l3, v3, vl);
    }
    [
        finish_tail_f32_pair(h0, l0, rem0, xr),
        finish_tail_f32_pair(h1, l1, rem1, xr),
        finish_tail_f32_pair(h2, l2, rem2, xr),
        finish_tail_f32_pair(h3, l3, rem3, xr),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmv_tile8_f32_dpbf16_inner(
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_64B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_64B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_64B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_64B>();
    let (c4, rem4) = w4.as_chunks::<BF16_CHUNK_64B>();
    let (c5, rem5) = w5.as_chunks::<BF16_CHUNK_64B>();
    let (c6, rem6) = w6.as_chunks::<BF16_CHUNK_64B>();
    let (c7, rem7) = w7.as_chunks::<BF16_CHUNK_64B>();
    let (xc, xr) = x_s.as_chunks::<LANES_32>();
    let z = _mm512_setzero_ps();
    let (mut h0, mut h1, mut h2, mut h3, mut h4, mut h5, mut h6, mut h7) = (z, z, z, z, z, z, z, z);
    let (mut l0, mut l1, mut l2, mut l3, mut l4, mut l5, mut l6, mut l7) = (z, z, z, z, z, z, z, z);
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
        let pf = idx + PREFETCH_CHUNKS;
        prefetch_chunk(c0, pf);
        prefetch_chunk(c1, pf);
        prefetch_chunk(c2, pf);
        prefetch_chunk(c3, pf);
        prefetch_chunk(c4, pf);
        prefetch_chunk(c5, pf);
        prefetch_chunk(c6, pf);
        prefetch_chunk(c7, pf);
        let (vh, vl) = split_f32x32_to_bh_pair(xb);
        let v0 = load_bh_u8x64(b0);
        h0 = _mm512_dpbf16_ps(h0, v0, vh);
        l0 = _mm512_dpbf16_ps(l0, v0, vl);
        let v1 = load_bh_u8x64(b1);
        h1 = _mm512_dpbf16_ps(h1, v1, vh);
        l1 = _mm512_dpbf16_ps(l1, v1, vl);
        let v2 = load_bh_u8x64(b2);
        h2 = _mm512_dpbf16_ps(h2, v2, vh);
        l2 = _mm512_dpbf16_ps(l2, v2, vl);
        let v3 = load_bh_u8x64(b3);
        h3 = _mm512_dpbf16_ps(h3, v3, vh);
        l3 = _mm512_dpbf16_ps(l3, v3, vl);
        let v4 = load_bh_u8x64(b4);
        h4 = _mm512_dpbf16_ps(h4, v4, vh);
        l4 = _mm512_dpbf16_ps(l4, v4, vl);
        let v5 = load_bh_u8x64(b5);
        h5 = _mm512_dpbf16_ps(h5, v5, vh);
        l5 = _mm512_dpbf16_ps(l5, v5, vl);
        let v6 = load_bh_u8x64(b6);
        h6 = _mm512_dpbf16_ps(h6, v6, vh);
        l6 = _mm512_dpbf16_ps(l6, v6, vl);
        let v7 = load_bh_u8x64(b7);
        h7 = _mm512_dpbf16_ps(h7, v7, vh);
        l7 = _mm512_dpbf16_ps(l7, v7, vl);
    }
    [
        finish_tail_f32_pair(h0, l0, rem0, xr),
        finish_tail_f32_pair(h1, l1, rem1, xr),
        finish_tail_f32_pair(h2, l2, rem2, xr),
        finish_tail_f32_pair(h3, l3, rem3, xr),
        finish_tail_f32_pair(h4, l4, rem4, xr),
        finish_tail_f32_pair(h5, l5, rem5, xr),
        finish_tail_f32_pair(h6, l6, rem6, xr),
        finish_tail_f32_pair(h7, l7, rem7, xr),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmv_tile4_pair_inner(
    rows: [&[u8]; TILE_LANES],
    x_hi: &[u16],
    x_lo: &[u16],
) -> [f32; TILE_LANES] {
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &[x_hi, x_lo]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(xh), Some(xl)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x_hi.get(..cols),
        x_lo.get(..cols),
    ) else {
        return [0.0; TILE_LANES];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_64B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_64B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_64B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_64B>();
    let (top_c, top_r) = xh.as_chunks::<LANES_32>();
    let (bot_c, bot_r) = xl.as_chunks::<LANES_32>();
    let z = _mm512_setzero_ps();
    let (mut h0, mut h1, mut h2, mut h3) = (z, z, z, z);
    let (mut l0, mut l1, mut l2, mut l3) = (z, z, z, z);
    for (idx, ((top_b, bot_b), (((b0, b1), b2), b3))) in top_c
        .iter()
        .zip(bot_c)
        .zip(c0.iter().zip(c1).zip(c2).zip(c3))
        .enumerate()
    {
        let pf = idx + PREFETCH_CHUNKS;
        prefetch_chunk(c0, pf);
        prefetch_chunk(c1, pf);
        prefetch_chunk(c2, pf);
        prefetch_chunk(c3, pf);
        let top_v = load_bh_u16x32(top_b);
        let bot_v = load_bh_u16x32(bot_b);
        let (v0, v1, v2, v3) = (
            load_bh_u8x64(b0),
            load_bh_u8x64(b1),
            load_bh_u8x64(b2),
            load_bh_u8x64(b3),
        );
        h0 = _mm512_dpbf16_ps(h0, v0, top_v);
        l0 = _mm512_dpbf16_ps(l0, v0, bot_v);
        h1 = _mm512_dpbf16_ps(h1, v1, top_v);
        l1 = _mm512_dpbf16_ps(l1, v1, bot_v);
        h2 = _mm512_dpbf16_ps(h2, v2, top_v);
        l2 = _mm512_dpbf16_ps(l2, v2, bot_v);
        h3 = _mm512_dpbf16_ps(h3, v3, top_v);
        l3 = _mm512_dpbf16_ps(l3, v3, bot_v);
    }
    [
        finish_tail_pair(h0, l0, rem0, top_r, bot_r),
        finish_tail_pair(h1, l1, rem1, top_r, bot_r),
        finish_tail_pair(h2, l2, rem2, top_r, bot_r),
        finish_tail_pair(h3, l3, rem3, top_r, bot_r),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmv_tile8_pair_inner(
    rows: [&[u8]; BF16_TILE8_LANES],
    x_hi: &[u16],
    x_lo: &[u16],
) -> [f32; BF16_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let cols = min_rows_cols(&rows, &[x_hi, x_lo]);
    let wb = cols * BF16_ELEM_BYTES;
    let (
        Some(w0),
        Some(w1),
        Some(w2),
        Some(w3),
        Some(w4),
        Some(w5),
        Some(w6),
        Some(w7),
        Some(xh),
        Some(xl),
    ) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        r4.get(..wb),
        r5.get(..wb),
        r6.get(..wb),
        r7.get(..wb),
        x_hi.get(..cols),
        x_lo.get(..cols),
    )
    else {
        return [0.0; BF16_TILE8_LANES];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_64B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_64B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_64B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_64B>();
    let (c4, rem4) = w4.as_chunks::<BF16_CHUNK_64B>();
    let (c5, rem5) = w5.as_chunks::<BF16_CHUNK_64B>();
    let (c6, rem6) = w6.as_chunks::<BF16_CHUNK_64B>();
    let (c7, rem7) = w7.as_chunks::<BF16_CHUNK_64B>();
    let (top_c, top_r) = xh.as_chunks::<LANES_32>();
    let (bot_c, bot_r) = xl.as_chunks::<LANES_32>();
    // 16 ZMM accumulators + 2 activation ZMMs + 1 weight ZMM = 19 ZMMs <= 32 (zero spills!).
    let z = _mm512_setzero_ps();
    let (mut h0, mut h1, mut h2, mut h3, mut h4, mut h5, mut h6, mut h7) = (z, z, z, z, z, z, z, z);
    let (mut l0, mut l1, mut l2, mut l3, mut l4, mut l5, mut l6, mut l7) = (z, z, z, z, z, z, z, z);
    for (idx, (top_b, bot_b)) in top_c.iter().zip(bot_c).enumerate() {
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
        let pf = idx + PREFETCH_CHUNKS;
        prefetch_chunk(c0, pf);
        prefetch_chunk(c1, pf);
        prefetch_chunk(c2, pf);
        prefetch_chunk(c3, pf);
        prefetch_chunk(c4, pf);
        prefetch_chunk(c5, pf);
        prefetch_chunk(c6, pf);
        prefetch_chunk(c7, pf);
        let top_v = load_bh_u16x32(top_b);
        let bot_v = load_bh_u16x32(bot_b);
        let v0 = load_bh_u8x64(b0);
        h0 = _mm512_dpbf16_ps(h0, v0, top_v);
        l0 = _mm512_dpbf16_ps(l0, v0, bot_v);
        let v1 = load_bh_u8x64(b1);
        h1 = _mm512_dpbf16_ps(h1, v1, top_v);
        l1 = _mm512_dpbf16_ps(l1, v1, bot_v);
        let v2 = load_bh_u8x64(b2);
        h2 = _mm512_dpbf16_ps(h2, v2, top_v);
        l2 = _mm512_dpbf16_ps(l2, v2, bot_v);
        let v3 = load_bh_u8x64(b3);
        h3 = _mm512_dpbf16_ps(h3, v3, top_v);
        l3 = _mm512_dpbf16_ps(l3, v3, bot_v);
        let v4 = load_bh_u8x64(b4);
        h4 = _mm512_dpbf16_ps(h4, v4, top_v);
        l4 = _mm512_dpbf16_ps(l4, v4, bot_v);
        let v5 = load_bh_u8x64(b5);
        h5 = _mm512_dpbf16_ps(h5, v5, top_v);
        l5 = _mm512_dpbf16_ps(l5, v5, bot_v);
        let v6 = load_bh_u8x64(b6);
        h6 = _mm512_dpbf16_ps(h6, v6, top_v);
        l6 = _mm512_dpbf16_ps(l6, v6, bot_v);
        let v7 = load_bh_u8x64(b7);
        h7 = _mm512_dpbf16_ps(h7, v7, top_v);
        l7 = _mm512_dpbf16_ps(l7, v7, bot_v);
    }
    [
        finish_tail_pair(h0, l0, rem0, top_r, bot_r),
        finish_tail_pair(h1, l1, rem1, top_r, bot_r),
        finish_tail_pair(h2, l2, rem2, top_r, bot_r),
        finish_tail_pair(h3, l3, rem3, top_r, bot_r),
        finish_tail_pair(h4, l4, rem4, top_r, bot_r),
        finish_tail_pair(h5, l5, rem5, top_r, bot_r),
        finish_tail_pair(h6, l6, rem6, top_r, bot_r),
        finish_tail_pair(h7, l7, rem7, top_r, bot_r),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmm_tile4_duo_f32_inner(
    rows: [&[u8]; TILE_LANES],
    x0: &[f32],
    x1: &[f32],
) -> [[f32; TILE_LANES]; 2] {
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &[x0, x1]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(s0), Some(s1)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x0.get(..cols),
        x1.get(..cols),
    ) else {
        return [[0.0; TILE_LANES]; 2];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_64B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_64B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_64B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_64B>();
    let (xc0, xr0) = s0.as_chunks::<LANES_32>();
    let (xc1, xr1) = s1.as_chunks::<LANES_32>();
    let z = _mm512_setzero_ps();
    let (mut h00, mut h01, mut h02, mut h03) = (z, z, z, z);
    let (mut l00, mut l01, mut l02, mut l03) = (z, z, z, z);
    let (mut h10, mut h11, mut h12, mut h13) = (z, z, z, z);
    let (mut l10, mut l11, mut l12, mut l13) = (z, z, z, z);
    for (idx, ((((b0, b1), b2), b3), (xb0, xb1))) in c0
        .iter()
        .zip(c1)
        .zip(c2)
        .zip(c3)
        .zip(xc0.iter().zip(xc1))
        .enumerate()
    {
        let pf = idx + PREFETCH_CHUNKS;
        prefetch_chunk(c0, pf);
        prefetch_chunk(c1, pf);
        prefetch_chunk(c2, pf);
        prefetch_chunk(c3, pf);
        let (vh0, vl0) = split_f32x32_to_bh_pair(xb0);
        let (vh1, vl1) = split_f32x32_to_bh_pair(xb1);
        let (v0, v1, v2, v3) = (
            load_bh_u8x64(b0),
            load_bh_u8x64(b1),
            load_bh_u8x64(b2),
            load_bh_u8x64(b3),
        );
        h00 = _mm512_dpbf16_ps(h00, v0, vh0);
        l00 = _mm512_dpbf16_ps(l00, v0, vl0);
        h01 = _mm512_dpbf16_ps(h01, v1, vh0);
        l01 = _mm512_dpbf16_ps(l01, v1, vl0);
        h02 = _mm512_dpbf16_ps(h02, v2, vh0);
        l02 = _mm512_dpbf16_ps(l02, v2, vl0);
        h03 = _mm512_dpbf16_ps(h03, v3, vh0);
        l03 = _mm512_dpbf16_ps(l03, v3, vl0);
        h10 = _mm512_dpbf16_ps(h10, v0, vh1);
        l10 = _mm512_dpbf16_ps(l10, v0, vl1);
        h11 = _mm512_dpbf16_ps(h11, v1, vh1);
        l11 = _mm512_dpbf16_ps(l11, v1, vl1);
        h12 = _mm512_dpbf16_ps(h12, v2, vh1);
        l12 = _mm512_dpbf16_ps(l12, v2, vl1);
        h13 = _mm512_dpbf16_ps(h13, v3, vh1);
        l13 = _mm512_dpbf16_ps(l13, v3, vl1);
    }
    [
        [
            finish_tail_f32_pair(h00, l00, rem0, xr0),
            finish_tail_f32_pair(h01, l01, rem1, xr0),
            finish_tail_f32_pair(h02, l02, rem2, xr0),
            finish_tail_f32_pair(h03, l03, rem3, xr0),
        ],
        [
            finish_tail_f32_pair(h10, l10, rem0, xr1),
            finish_tail_f32_pair(h11, l11, rem1, xr1),
            finish_tail_f32_pair(h12, l12, rem2, xr1),
            finish_tail_f32_pair(h13, l13, rem3, xr1),
        ],
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
fn qmm_tile4_f32_dpbf16<const NT: usize>(
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> [[f32; TILE_LANES]; NT] {
    let mut out = [[0.0f32; TILE_LANES]; NT];
    let mut t = 0usize;
    while t + 2 <= NT {
        if let (Some(&x0), Some(&x1), Some(dst2)) =
            (x_rows.get(t), x_rows.get(t + 1), out.get_mut(t..t + 2))
        {
            dst2.copy_from_slice(&qmm_tile4_duo_f32_inner(rows, x0, x1));
        }
        t += 2;
    }
    if t < NT
        && let (Some(&xt), Some(dst1)) = (x_rows.get(t), out.get_mut(t))
    {
        *dst1 = qmv_tile4_f32_dpbf16_inner(rows, xt);
    }
    out
}

#[inline]
pub(super) fn quantize_f32_to_bf16_x86(tier: CpuKernelTier, src: &[f32], dst: &mut [u16]) {
    if tier_uses_avx512_bf16(tier) {
        // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16`.
        unsafe { quantize_bf16_avx512(src, dst) };
    } else {
        quantize_f32_to_bf16_scalar(src, dst);
    }
}

#[inline]
pub(super) fn split_f32_to_bf16_pair_x86(
    tier: CpuKernelTier,
    src: &[f32],
    dst_hi: &mut [u16],
    dst_lo: &mut [u16],
) {
    if tier_uses_avx512_bf16(tier) {
        // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16`.
        unsafe { split_bf16_pair_avx512(src, dst_hi, dst_lo) };
    } else {
        split_f32_to_bf16_pair_scalar(src, dst_hi, dst_lo);
    }
}

#[inline]
pub(super) fn try_dot_bf16_f32_dpbf16(
    tier: CpuKernelTier,
    row_bytes: &[u8],
    x: &[f32],
) -> Option<f32> {
    if !tier_uses_avx512_bf16(tier) {
        return None;
    }
    // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
    Some(unsafe { dot_f32_dpbf16_inner(row_bytes, x) })
}

#[inline]
pub(super) fn try_qmv_tile4_bf16_f32_dpbf16(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[f32],
) -> Option<[f32; TILE_LANES]> {
    if !tier_uses_avx512_bf16(tier) {
        return None;
    }
    // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
    Some(unsafe { qmv_tile4_f32_dpbf16_inner(rows, x) })
}

#[inline]
pub(super) fn try_qmv_tile8_bf16_f32_dpbf16(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x: &[f32],
) -> Option<[f32; BF16_TILE8_LANES]> {
    if !tier_uses_avx512_bf16(tier) {
        return None;
    }
    // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
    Some(unsafe { qmv_tile8_f32_dpbf16_inner(rows, x) })
}

#[inline]
pub(super) fn try_qmm_tile4_bf16_f32_dpbf16<const NT: usize>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> Option<[[f32; TILE_LANES]; NT]> {
    if !tier_uses_avx512_bf16(tier) {
        return None;
    }
    // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
    Some(unsafe { qmm_tile4_f32_dpbf16(rows, x_rows) })
}

#[inline]
pub(super) fn try_dot_bf16_pair(
    tier: CpuKernelTier,
    row_bytes: &[u8],
    x_hi: &[u16],
    x_lo: &[u16],
) -> Option<f32> {
    if !tier_uses_avx512_bf16(tier) {
        return None;
    }
    // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
    Some(unsafe { dot_pair_inner(row_bytes, x_hi, x_lo) })
}

#[inline]
pub(super) fn try_qmv_tile4_bf16_pair(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_hi: &[u16],
    x_lo: &[u16],
) -> Option<[f32; TILE_LANES]> {
    if !tier_uses_avx512_bf16(tier) {
        return None;
    }
    // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
    Some(unsafe { qmv_tile4_pair_inner(rows, x_hi, x_lo) })
}

#[inline]
pub(super) fn try_qmv_tile8_bf16_pair(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x_hi: &[u16],
    x_lo: &[u16],
) -> Option<[f32; BF16_TILE8_LANES]> {
    if !tier_uses_avx512_bf16(tier) {
        return None;
    }
    // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
    Some(unsafe { qmv_tile8_pair_inner(rows, x_hi, x_lo) })
}

#[inline]
pub(super) fn dot_bf16_bf16_x86(tier: CpuKernelTier, row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    if tier_uses_avx512_bf16(tier) {
        // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
        unsafe { dot_bf16_bf16_inner(row_bytes, x_bf16) }
    } else {
        x86_fma::dot_bf16_bf16_fma(tier, row_bytes, x_bf16)
    }
}

#[inline]
pub(super) fn qmv_tile4_bf16_bf16_x86(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_bf16: &[u16],
) -> [f32; TILE_LANES] {
    if tier_uses_avx512_bf16(tier) {
        // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
        unsafe { qmv_tile4_bf16_bf16_inner(rows, x_bf16) }
    } else {
        x86_fma::qmv_tile4_bf16_bf16_fma(tier, rows, x_bf16)
    }
}

#[inline]
pub(super) fn qmv_tile8_bf16_bf16_x86(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x_bf16: &[u16],
) -> [f32; BF16_TILE8_LANES] {
    if tier_uses_avx512_bf16(tier) {
        // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
        unsafe { qmv_tile8_bf16_bf16_inner(rows, x_bf16) }
    } else {
        x86_fma::qmv_tile8_bf16_bf16_fma(tier, rows, x_bf16)
    }
}

#[inline]
pub(super) fn qmm_tile4_bf16_bf16_x86<const NT: usize>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[u16]; NT],
) -> [[f32; TILE_LANES]; NT] {
    if tier_uses_avx512_bf16(tier) {
        // SAFETY: `tier_uses_avx512_bf16` verified runtime `avx512f,avx512bw,avx512vl,avx512bf16,fma`.
        unsafe { qmm_tile4_bf16_bf16_inner(rows, x_rows) }
    } else {
        x86_fma::qmm_tile4_bf16_bf16_fma(tier, rows, x_rows)
    }
}

//! Hardware-dispatched contiguous multi-row `Q8_0 × F32 -> F32` and `Q4_0 × F32 -> F32` SIMD
//! kernels for unquantized `SwiGLU` `shared_down` projections (`L196.C`).

use half::f16;
use wide::f32x8;

use super::q8_0_rows::{RAW_Q4_0_BLOCK_BYTES, RAW_Q8_0_BLOCK_BYTES};
use crate::{blocks::Q8_BLOCK_ELEMS, kernels::tile_qmv::TILE_LANES, tier::CpuKernelTier};

const LANES_8: usize = 8;
const Q4_BIAS_I8: i8 = 8;
const LOW_NIBBLE_U8: u8 = 0x0F;

#[inline]
fn dot_q8_0_f32_portable(row: &[u8], x: &[f32]) -> f32 {
    let (wc, _) = row.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
    let mut total = 0.0f32;
    for (blk, x32) in wc.iter().zip(xc.iter()) {
        let [d0, d1, qs @ ..] = blk;
        let d = f16::from_bits(u16::from_le_bytes([*d0, *d1])).to_f32();
        let (qc8, _) = qs.as_chunks::<LANES_8>();
        let (xc8, _) = x32.as_chunks::<LANES_8>();
        let mut bacc = f32x8::ZERO;
        for (q8, x8) in qc8.iter().zip(xc8.iter()) {
            let wf = q8.map(|b| f32::from(b.cast_signed()));
            bacc = f32x8::new(wf).mul_add(f32x8::new(*x8), bacc);
        }
        let s = bacc.to_array();
        let block_dot = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
        total = d.mul_add(block_dot, total);
    }
    total
}

#[inline]
fn dot_q4_0_f32_portable(row: &[u8], x: &[f32]) -> f32 {
    let (wc, _) = row.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
    let mut total = 0.0f32;
    for (blk, x32) in wc.iter().zip(xc.iter()) {
        let [d0, d1, qs @ ..] = blk;
        let d = f16::from_bits(u16::from_le_bytes([*d0, *d1])).to_f32();
        let ([q_lo0, q_lo1], _) = qs.as_chunks::<LANES_8>() else {
            continue;
        };
        let ([x0, x1, x2, x3], _) = x32.as_chunks::<LANES_8>() else {
            continue;
        };
        let w0 =
            f32x8::new(q_lo0.map(|b| f32::from((b & LOW_NIBBLE_U8).cast_signed() - Q4_BIAS_I8)));
        let w1 =
            f32x8::new(q_lo1.map(|b| f32::from((b & LOW_NIBBLE_U8).cast_signed() - Q4_BIAS_I8)));
        let w2 = f32x8::new(q_lo0.map(|b| f32::from((b >> 4).cast_signed() - Q4_BIAS_I8)));
        let w3 = f32x8::new(q_lo1.map(|b| f32::from((b >> 4).cast_signed() - Q4_BIAS_I8)));
        let mut bacc = w0 * f32x8::new(*x0);
        bacc = w1.mul_add(f32x8::new(*x1), bacc);
        bacc = w2.mul_add(f32x8::new(*x2), bacc);
        bacc = w3.mul_add(f32x8::new(*x3), bacc);
        let s = bacc.to_array();
        let block_dot = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
        total = d.mul_add(block_dot, total);
    }
    total
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::{
        __m128i, __m256, __m256i, __m512, _MM_HINT_T0, _mm_add_ps, _mm_and_si128, _mm_cvtph_ps,
        _mm_prefetch, _mm_set1_epi8, _mm_srli_epi16, _mm_sub_epi8, _mm256_add_ps,
        _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
        _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_mul_ps, _mm512_castps_si512,
        _mm512_castps512_ps256, _mm512_castsi256_si512, _mm512_castsi512_ps, _mm512_cvtepi8_epi32,
        _mm512_cvtepi32_ps, _mm512_extracti64x4_epi64, _mm512_fmadd_ps, _mm512_inserti64x4,
        _mm512_mul_ps,
    };

    use bytemuck::cast;

    use super::{
        LANES_8, Q4_BIAS_I8, Q8_BLOCK_ELEMS, RAW_Q4_0_BLOCK_BYTES, RAW_Q8_0_BLOCK_BYTES,
        TILE_LANES, dot_q4_0_f32_portable, dot_q8_0_f32_portable,
    };
    use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

    const LANES_16: usize = 16;
    const PREFETCH_BLOCKS: usize = 4;

    #[target_feature(enable = "avx2")]
    #[inline]
    fn reduce_ymm(v: __m256) -> f32 {
        let s: [f32; 4] = cast(_mm_add_ps(
            _mm256_castps256_ps128(v),
            _mm256_extractf128_ps::<1>(v),
        ));
        (s[0] + s[2]) + (s[1] + s[3])
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    fn load_zmm(arr: &[f32; LANES_16]) -> __m512 {
        let [lo, hi]: [__m256i; 2] = cast(*arr);
        _mm512_castsi512_ps(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    fn reduce_zmm(v: __m512) -> f32 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(v)));
        reduce_ymm(_mm256_add_ps(lo, hi))
    }

    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    fn f16_to_f32_hw(bits: u16) -> f32 {
        let v: [f32; 4] = cast(_mm_cvtph_ps(cast([bits, 0, 0, 0, 0, 0, 0, 0])));
        v[0]
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
    #[inline]
    fn q8_block_dot_zmm(blk: &[u8; RAW_Q8_0_BLOCK_BYTES], x0: __m512, x1: __m512) -> (u16, f32) {
        let [d0, d1, qs @ ..] = blk;
        let [q0, q1]: [__m128i; 2] = cast(*qs);
        let w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        let w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        let sum = _mm512_fmadd_ps(w1, x1, _mm512_mul_ps(w0, x0));
        (u16::from_le_bytes([*d0, *d1]), reduce_zmm(sum))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
    #[inline]
    fn q4_block_dot_zmm(blk: &[u8; RAW_Q4_0_BLOCK_BYTES], x0: __m512, x1: __m512) -> (u16, f32) {
        let [d0, d1, qs @ ..] = blk;
        let raw: __m128i = cast(*qs);
        let mask = _mm_set1_epi8(0x0F);
        let bias = _mm_set1_epi8(Q4_BIAS_I8);
        let q0 = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
        let q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask), bias);
        let w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        let w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        let sum = _mm512_fmadd_ps(w1, x1, _mm512_mul_ps(w0, x0));
        (u16::from_le_bytes([*d0, *d1]), reduce_zmm(sum))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
    fn rows4_q8_0_f32_avx512(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
        let [r0, r1, r2, r3] = rows;
        let (c0, _) = r0.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c1, _) = r1.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c2, _) = r2.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c3, _) = r3.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
        let mut acc = [0.0f32; TILE_LANES];
        for (idx, x32) in xc.iter().enumerate() {
            let (Some(b0), Some(b1), Some(b2), Some(b3)) =
                (c0.get(idx), c1.get(idx), c2.get(idx), c3.get(idx))
            else {
                break;
            };
            let pf = idx + PREFETCH_BLOCKS;
            for ch in [c0, c1, c2, c3] {
                if let Some(fut) = ch.get(pf) {
                    _mm_prefetch::<_MM_HINT_T0>(fut.as_ptr().cast::<i8>());
                }
            }
            let [xa, xb]: [[f32; LANES_16]; 2] = cast(*x32);
            let (x0, x1) = (load_zmm(&xa), load_zmm(&xb));
            let ((d0, p0), (d1, p1), (d2, p2), (d3, p3)) = (
                q8_block_dot_zmm(b0, x0, x1),
                q8_block_dot_zmm(b1, x0, x1),
                q8_block_dot_zmm(b2, x0, x1),
                q8_block_dot_zmm(b3, x0, x1),
            );
            let wd: [f32; 4] = cast(_mm_cvtph_ps(cast([d0, d1, d2, d3, 0, 0, 0, 0])));
            acc[0] = wd[0].mul_add(p0, acc[0]);
            acc[1] = wd[1].mul_add(p1, acc[1]);
            acc[2] = wd[2].mul_add(p2, acc[2]);
            acc[3] = wd[3].mul_add(p3, acc[3]);
        }
        acc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
    fn dot1_q8_0_f32_avx512(row: &[u8], x: &[f32]) -> f32 {
        let (wc, _) = row.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
        let mut acc = 0.0f32;
        for (wb, x32) in wc.iter().zip(xc.iter()) {
            let [xa, xb]: [[f32; LANES_16]; 2] = cast(*x32);
            let (db, p) = q8_block_dot_zmm(wb, load_zmm(&xa), load_zmm(&xb));
            acc = f16_to_f32_hw(db).mul_add(p, acc);
        }
        acc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
    fn rows4_q4_0_f32_avx512(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
        let [r0, r1, r2, r3] = rows;
        let (c0, _) = r0.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
        let (c1, _) = r1.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
        let (c2, _) = r2.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
        let (c3, _) = r3.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
        let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
        let mut acc = [0.0f32; TILE_LANES];
        for (idx, x32) in xc.iter().enumerate() {
            let (Some(b0), Some(b1), Some(b2), Some(b3)) =
                (c0.get(idx), c1.get(idx), c2.get(idx), c3.get(idx))
            else {
                break;
            };
            let [xa, xb]: [[f32; LANES_16]; 2] = cast(*x32);
            let (x0, x1) = (load_zmm(&xa), load_zmm(&xb));
            let ((d0, p0), (d1, p1), (d2, p2), (d3, p3)) = (
                q4_block_dot_zmm(b0, x0, x1),
                q4_block_dot_zmm(b1, x0, x1),
                q4_block_dot_zmm(b2, x0, x1),
                q4_block_dot_zmm(b3, x0, x1),
            );
            let wd: [f32; 4] = cast(_mm_cvtph_ps(cast([d0, d1, d2, d3, 0, 0, 0, 0])));
            acc[0] = wd[0].mul_add(p0, acc[0]);
            acc[1] = wd[1].mul_add(p1, acc[1]);
            acc[2] = wd[2].mul_add(p2, acc[2]);
            acc[3] = wd[3].mul_add(p3, acc[3]);
        }
        acc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
    fn dot1_q4_0_f32_avx512(row: &[u8], x: &[f32]) -> f32 {
        let (wc, _) = row.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
        let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
        let mut acc = 0.0f32;
        for (wb, x32) in wc.iter().zip(xc.iter()) {
            let [xa, xb]: [[f32; LANES_16]; 2] = cast(*x32);
            let (db, p) = q4_block_dot_zmm(wb, load_zmm(&xa), load_zmm(&xb));
            acc = f16_to_f32_hw(db).mul_add(p, acc);
        }
        acc
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    fn q8_block_dot_ymm(blk: &[u8; RAW_Q8_0_BLOCK_BYTES], xs: &[__m256; 4]) -> (u16, f32) {
        let [d0, d1, qs @ ..] = blk;
        let [q0, q1, q2, q3]: [[u8; LANES_8]; 4] = cast(*qs);
        let widen = |q: [u8; LANES_8]| -> __m256 {
            let v128: __m128i = cast([q, [0u8; LANES_8]]);
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v128))
        };
        let s0 = _mm256_fmadd_ps(widen(q1), xs[1], _mm256_mul_ps(widen(q0), xs[0]));
        let s1 = _mm256_fmadd_ps(widen(q3), xs[3], _mm256_fmadd_ps(widen(q2), xs[2], s0));
        (u16::from_le_bytes([*d0, *d1]), reduce_ymm(s1))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn rows4_q8_0_f32_avx2(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
        let [r0, r1, r2, r3] = rows;
        let (c0, _) = r0.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c1, _) = r1.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c2, _) = r2.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c3, _) = r3.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
        let mut acc = [0.0f32; TILE_LANES];
        for (idx, x32) in xc.iter().enumerate() {
            let (Some(b0), Some(b1), Some(b2), Some(b3)) =
                (c0.get(idx), c1.get(idx), c2.get(idx), c3.get(idx))
            else {
                break;
            };
            let xs: [__m256; 4] = cast(*x32);
            let ((d0, p0), (d1, p1), (d2, p2), (d3, p3)) = (
                q8_block_dot_ymm(b0, &xs),
                q8_block_dot_ymm(b1, &xs),
                q8_block_dot_ymm(b2, &xs),
                q8_block_dot_ymm(b3, &xs),
            );
            let wd: [f32; 4] = cast(_mm_cvtph_ps(cast([d0, d1, d2, d3, 0, 0, 0, 0])));
            acc[0] = wd[0].mul_add(p0, acc[0]);
            acc[1] = wd[1].mul_add(p1, acc[1]);
            acc[2] = wd[2].mul_add(p2, acc[2]);
            acc[3] = wd[3].mul_add(p3, acc[3]);
        }
        acc
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn dot1_q8_0_f32_avx2(row: &[u8], x: &[f32]) -> f32 {
        let (wc, _) = row.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
        let mut acc = 0.0f32;
        for (wb, x32) in wc.iter().zip(xc.iter()) {
            let xs: [__m256; 4] = cast(*x32);
            let (db, p) = q8_block_dot_ymm(wb, &xs);
            acc = f16_to_f32_hw(db).mul_add(p, acc);
        }
        acc
    }

    #[inline]
    const fn has_avx512_f16c(feats: CpuFeatureSet) -> bool {
        feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() && feats.f16c()
    }

    #[inline]
    pub(super) fn dot_q8_0_f32(tier: CpuKernelTier, row: &[u8], x: &[f32]) -> f32 {
        let feats = CpuFeatureSet::detect();
        if matches!(tier, CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni)
            && has_avx512_f16c(feats)
        {
            // SAFETY: Verified runtime `avx512f,avx512bw,avx512vl,fma,f16c`.
            unsafe { dot1_q8_0_f32_avx512(row, x) }
        } else if tier != CpuKernelTier::Scalar
            && feats.supports_tier(CpuKernelTier::Avx2Fma)
            && feats.f16c()
        {
            // SAFETY: Verified runtime `avx2,fma,f16c`.
            unsafe { dot1_q8_0_f32_avx2(row, x) }
        } else {
            dot_q8_0_f32_portable(row, x)
        }
    }

    #[inline]
    pub(super) fn rows4_q8_0_f32(
        tier: CpuKernelTier,
        rows: [&[u8]; TILE_LANES],
        x: &[f32],
    ) -> [f32; TILE_LANES] {
        let feats = CpuFeatureSet::detect();
        if matches!(tier, CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni)
            && has_avx512_f16c(feats)
        {
            // SAFETY: Verified runtime `avx512f,avx512bw,avx512vl,fma,f16c`.
            unsafe { rows4_q8_0_f32_avx512(rows, x) }
        } else if tier != CpuKernelTier::Scalar
            && feats.supports_tier(CpuKernelTier::Avx2Fma)
            && feats.f16c()
        {
            // SAFETY: Verified runtime `avx2,fma,f16c`.
            unsafe { rows4_q8_0_f32_avx2(rows, x) }
        } else {
            rows.map(|r| dot_q8_0_f32_portable(r, x))
        }
    }

    #[inline]
    pub(super) fn dot_q4_0_f32(tier: CpuKernelTier, row: &[u8], x: &[f32]) -> f32 {
        let feats = CpuFeatureSet::detect();
        if matches!(tier, CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni)
            && has_avx512_f16c(feats)
        {
            // SAFETY: Verified runtime `avx512f,avx512bw,avx512vl,fma,f16c`.
            unsafe { dot1_q4_0_f32_avx512(row, x) }
        } else {
            dot_q4_0_f32_portable(row, x)
        }
    }

    #[inline]
    pub(super) fn rows4_q4_0_f32(
        tier: CpuKernelTier,
        rows: [&[u8]; TILE_LANES],
        x: &[f32],
    ) -> [f32; TILE_LANES] {
        let feats = CpuFeatureSet::detect();
        if matches!(tier, CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni)
            && has_avx512_f16c(feats)
        {
            // SAFETY: Verified runtime `avx512f,avx512bw,avx512vl,fma,f16c`.
            unsafe { rows4_q4_0_f32_avx512(rows, x) }
        } else {
            rows.map(|r| dot_q4_0_f32_portable(r, x))
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use core::arch::aarch64::{
        float32x4_t, int8x16_t, int16x8_t, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vget_low_s8,
        vget_low_s16, vmovl_high_s8, vmovl_high_s16, vmovl_s8, vmovl_s16, vmulq_f32,
    };

    use bytemuck::cast;
    use half::f16;

    use super::{
        Q8_BLOCK_ELEMS, RAW_Q8_0_BLOCK_BYTES, TILE_LANES, dot_q4_0_f32_portable,
        dot_q8_0_f32_portable,
    };
    use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

    #[target_feature(enable = "neon")]
    #[inline]
    fn dot16_i8_f32(acc: float32x4_t, q16: int8x16_t, xs: &[float32x4_t; 4]) -> float32x4_t {
        let lo16: int16x8_t = vmovl_s8(vget_low_s8(q16));
        let hi16: int16x8_t = vmovl_high_s8(q16);
        let a0 = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), xs[0]);
        let a1 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_high_s16(lo16)), xs[1]);
        let a2 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), xs[2]);
        vfmaq_f32(a2, vcvtq_f32_s32(vmovl_high_s16(hi16)), xs[3])
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn q8_block_dot_neon(
        blk: &[u8; RAW_Q8_0_BLOCK_BYTES],
        xa: &[float32x4_t; 4],
        xb: &[float32x4_t; 4],
    ) -> f32 {
        let [d0, d1, qs @ ..] = blk;
        let d = f16::from_bits(u16::from_le_bytes([*d0, *d1])).to_f32();
        let [q0, q1]: [int8x16_t; 2] = cast(*qs);
        let v = dot16_i8_f32(dot16_i8_f32(vdupq_n_f32(0.0), q0, xa), q1, xb);
        let s: [f32; 4] = cast(vmulq_f32(v, vdupq_n_f32(d)));
        (s[0] + s[2]) + (s[1] + s[3])
    }

    #[target_feature(enable = "neon")]
    fn rows4_q8_0_f32_neon(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
        let [r0, r1, r2, r3] = rows;
        let (c0, _) = r0.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c1, _) = r1.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c2, _) = r2.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (c3, _) = r3.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
        let mut acc = [0.0f32; TILE_LANES];
        for ((((b0, b1), b2), b3), x32) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc) {
            let [xa, xb]: [[float32x4_t; 4]; 2] = cast(*x32);
            acc[0] += q8_block_dot_neon(b0, &xa, &xb);
            acc[1] += q8_block_dot_neon(b1, &xa, &xb);
            acc[2] += q8_block_dot_neon(b2, &xa, &xb);
            acc[3] += q8_block_dot_neon(b3, &xa, &xb);
        }
        acc
    }

    #[target_feature(enable = "neon")]
    fn dot1_q8_0_f32_neon(row: &[u8], x: &[f32]) -> f32 {
        let (wc, _) = row.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
        let (xc, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
        let mut acc = 0.0f32;
        for (wb, x32) in wc.iter().zip(xc) {
            let [xa, xb]: [[float32x4_t; 4]; 2] = cast(*x32);
            acc += q8_block_dot_neon(wb, &xa, &xb);
        }
        acc
    }

    #[target_feature(enable = "neon")]
    fn dot_q4_neon(row: &[u8], x: &[f32]) -> f32 {
        dot_q4_0_f32_portable(row, x)
    }

    #[inline]
    pub(super) fn dot_q8_0_f32(tier: CpuKernelTier, row: &[u8], x: &[f32]) -> f32 {
        if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
            // SAFETY: Verified runtime `neon` support on `aarch64`.
            unsafe { dot1_q8_0_f32_neon(row, x) }
        } else {
            dot_q8_0_f32_portable(row, x)
        }
    }

    #[inline]
    pub(super) fn rows4_q8_0_f32(
        tier: CpuKernelTier,
        rows: [&[u8]; TILE_LANES],
        x: &[f32],
    ) -> [f32; TILE_LANES] {
        if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
            // SAFETY: Verified runtime `neon` support on `aarch64`.
            unsafe { rows4_q8_0_f32_neon(rows, x) }
        } else {
            rows.map(|r| dot_q8_0_f32_portable(r, x))
        }
    }

    #[inline]
    pub(super) fn dot_q4_0_f32(tier: CpuKernelTier, row: &[u8], x: &[f32]) -> f32 {
        if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
            // SAFETY: Verified runtime `neon` support on `aarch64`.
            unsafe { dot_q4_neon(row, x) }
        } else {
            dot_q4_0_f32_portable(row, x)
        }
    }

    #[inline]
    pub(super) fn rows4_q4_0_f32(
        tier: CpuKernelTier,
        rows: [&[u8]; TILE_LANES],
        x: &[f32],
    ) -> [f32; TILE_LANES] {
        rows.map(|r| dot_q4_0_f32(tier, r, x))
    }
}

/// Hardware-dispatched single-row `Q8_0 × F32 -> F32` dot product (`L196.C`).
#[inline]
#[must_use]
pub fn dot_row_q8_0_f32_for_tier(tier: CpuKernelTier, row: &[u8], x: &[f32]) -> f32 {
    if tier == CpuKernelTier::Scalar {
        return dot_q8_0_f32_portable(row, x);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::dot_q8_0_f32(tier, row, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::dot_q8_0_f32(tier, row, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_q8_0_f32_portable(row, x)
    }
}

/// Hardware-dispatched 4-row `Q8_0 × F32 -> [f32; 4]` GEMV tile (bit-identical to [`dot_row_q8_0_f32_for_tier`], `L196.C`).
#[inline]
#[must_use]
pub fn qmv_rows4_q8_0_f32_for_tier(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[f32],
) -> [f32; TILE_LANES] {
    if tier == CpuKernelTier::Scalar {
        return rows.map(|r| dot_q8_0_f32_portable(r, x));
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::rows4_q8_0_f32(tier, rows, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::rows4_q8_0_f32(tier, rows, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        rows.map(|r| dot_q8_0_f32_portable(r, x))
    }
}

/// Hardware-dispatched single-row `Q4_0 × F32 -> F32` dot product (`L196.C`).
#[inline]
#[must_use]
pub fn dot_row_q4_0_f32_for_tier(tier: CpuKernelTier, row: &[u8], x: &[f32]) -> f32 {
    if tier == CpuKernelTier::Scalar {
        return dot_q4_0_f32_portable(row, x);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::dot_q4_0_f32(tier, row, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::dot_q4_0_f32(tier, row, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_q4_0_f32_portable(row, x)
    }
}

/// Hardware-dispatched 4-row `Q4_0 × F32 -> [f32; 4]` GEMV tile (bit-identical to [`dot_row_q4_0_f32_for_tier`], `L196.C`).
#[inline]
#[must_use]
pub fn qmv_rows4_q4_0_f32_for_tier(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[f32],
) -> [f32; TILE_LANES] {
    if tier == CpuKernelTier::Scalar {
        return rows.map(|r| dot_q4_0_f32_portable(r, x));
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::rows4_q4_0_f32(tier, rows, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::rows4_q4_0_f32(tier, rows, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        rows.map(|r| dot_q4_0_f32_portable(r, x))
    }
}

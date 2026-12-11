//! Direct hardware-dispatched (`Avx512Vnni`, `Avx2Fma`, `NeonDotprod`) `Q3_K × Q8_K` SIMD kernels (`L195.C`).
//!
//! Unpacks 256-weight `Q3_K` super-blocks directly in `%zmm` / `%ymm` / NEON `v` registers and
//! dots them against `Q8_K` activation super-blocks with zero intermediate `UnpackedQ8Block` TLS
//! buffers and zero `sc == -32` `i8` overflow fixups. Because every tier computes the exact 32-bit
//! integer dot product `Σ_j sc_j · Σ_l (u_{16j+l} − 4) · x_{16j+l}` before the single super-block
//! float scale `(w_d * x_d) * i32_to_f32(sum_i32)`, `Scalar`, `Avx2Fma`, `Avx512Vnni`, and
//! `NeonDotprod` are 100% bit-for-bit identical across single-token decode and multi-token prefill.

use half::f16;
use wide::{bytemuck::cast, f32x4, i8x16, i32x4, u8x16};

use crate::{
    blocks::{K_SCALE_BYTES, i32_to_f32},
    kernels::{
        tile_gguf::{Q3kBlock, Q8kBlock},
        tile_qmv::{TILE_LANES, TileLanes},
    },
    tier::CpuKernelTier,
};

const KMASK1: u32 = 0x0303_0303;
const KMASK2: u32 = 0x0F0F_0F0F;
const Q3_SCALE_BIAS_I8: i8 = 32;
const K_SUBS_16: usize = 16;

/// Branchless SWAR + SIMD unpack of 12-byte packed 6-bit signed `Q3_K` scales (`-32..=31`).
#[inline]
#[must_use]
pub fn unpack_q3_k_scales_fast(scales: &[u8; K_SCALE_BYTES]) -> [i8; K_SUBS_16] {
    let &[s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11] = scales;
    let a0 = u32::from_le_bytes([s0, s1, s2, s3]);
    let a1 = u32::from_le_bytes([s4, s5, s6, s7]);
    let utmp = u32::from_le_bytes([s8, s9, s10, s11]);
    let w0 = ((a0 & KMASK2) | ((utmp & KMASK1) << 4)).to_le_bytes();
    let w1 = ((a1 & KMASK2) | (((utmp >> 2) & KMASK1) << 4)).to_le_bytes();
    let w2 = (((a0 >> 4) & KMASK2) | (((utmp >> 4) & KMASK1) << 4)).to_le_bytes();
    let w3 = (((a1 >> 4) & KMASK2) | (((utmp >> 6) & KMASK1) << 4)).to_le_bytes();
    let raw: u8x16 = cast([w0, w1, w2, w3]);
    (cast::<u8x16, i8x16>(raw) - i8x16::splat(Q3_SCALE_BIAS_I8)).to_array()
}

#[inline]
fn f16x4(bits: [u16; TILE_LANES]) -> f32x4 {
    f32x4::new(bits.map(|b| f16::from_bits(b).to_f32()))
}

#[inline]
fn scale_accumulate(acc: f32x4, w_d: f32x4, x_d: f32, sums: i32x4) -> f32x4 {
    acc + (w_d * f32x4::splat(x_d)) * sums.round_float()
}

#[inline]
fn shl2_u8x16(v: u8x16) -> u8x16 {
    let v1 = v + v;
    v1 + v1
}

#[inline]
fn q3_k_super_dot_portable<W: Q3kBlock>(
    w_blk: &W,
    x16: &[i8x16; K_SUBS_16],
    bsums: &[i16; K_SUBS_16],
) -> i32 {
    let sc = unpack_q3_k_scales_fast(w_blk.scales());
    let [hm0, hm1]: [u8x16; 2] = cast(*w_blk.hmask());
    let [q00, q01, q10, q11]: [u8x16; 4] = cast(*w_blk.qs());
    let [sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7]: [[i8; 2]; 8] = cast(sc);
    let [xp0, xp1, xp2, xp3, xp4, xp5, xp6, xp7]: [[i8x16; 2]; 8] = cast(*x16);
    let m3 = u8x16::splat(0x03);
    let m1 = u8x16::splat(0x01);
    let m2 = u8x16::splat(0x02);
    let m4 = u8x16::splat(0x04);
    let ones = wide::i16x16::splat(1);

    let dot_pair = |u0: u8x16, u1: u8x16, xp: [i8x16; 2], sp: [i8; 2]| -> i32 {
        let [xe, xo] = xp;
        let [se, so] = sp;
        let pe = cast::<u8x16, i8x16>(u0).widening_mul(xe).dot(ones);
        let po = cast::<u8x16, i8x16>(u1).widening_mul(xo).dot(ones);
        let [le, he]: [i32x4; 2] = cast(pe);
        let [lo, ho]: [i32x4; 2] = cast(po);
        i32::from(se) * (le + he).reduce_add() + i32::from(so) * (lo + ho).reduce_add()
    };

    let hm0_hi = hm0.unbounded_shr_scalar(4);
    let hm1_hi = hm1.unbounded_shr_scalar(4);

    let mut total = dot_pair(
        (q00 & m3) | shl2_u8x16(hm0 & m1),
        (q01 & m3) | shl2_u8x16(hm1 & m1),
        xp0,
        sp0,
    );
    total += dot_pair(
        (q00.unbounded_shr_scalar(2) & m3) | ((hm0 & m2) + (hm0 & m2)),
        (q01.unbounded_shr_scalar(2) & m3) | ((hm1 & m2) + (hm1 & m2)),
        xp1,
        sp1,
    );
    total += dot_pair(
        (q00.unbounded_shr_scalar(4) & m3) | (hm0 & m4),
        (q01.unbounded_shr_scalar(4) & m3) | (hm1 & m4),
        xp2,
        sp2,
    );
    total += dot_pair(
        (q00.unbounded_shr_scalar(6) & m3) | (hm0.unbounded_shr_scalar(1) & m4),
        (q01.unbounded_shr_scalar(6) & m3) | (hm1.unbounded_shr_scalar(1) & m4),
        xp3,
        sp3,
    );
    total += dot_pair(
        (q10 & m3) | shl2_u8x16(hm0_hi & m1),
        (q11 & m3) | shl2_u8x16(hm1_hi & m1),
        xp4,
        sp4,
    );
    total += dot_pair(
        (q10.unbounded_shr_scalar(2) & m3) | ((hm0_hi & m2) + (hm0_hi & m2)),
        (q11.unbounded_shr_scalar(2) & m3) | ((hm1_hi & m2) + (hm1_hi & m2)),
        xp5,
        sp5,
    );
    total += dot_pair(
        (q10.unbounded_shr_scalar(4) & m3) | (hm0_hi & m4),
        (q11.unbounded_shr_scalar(4) & m3) | (hm1_hi & m4),
        xp6,
        sp6,
    );
    total += dot_pair(
        (q10.unbounded_shr_scalar(6) & m3) | (hm0_hi.unbounded_shr_scalar(1) & m4),
        (q11.unbounded_shr_scalar(6) & m3) | (hm1_hi.unbounded_shr_scalar(1) & m4),
        xp7,
        sp7,
    );

    let mut bias = 0i32;
    for (&s, &bs) in sc.iter().zip(bsums.iter()) {
        bias += i32::from(s) * i32::from(bs);
    }
    total - 4 * bias
}

fn qmv_tile_q3_k_portable<W: Q3kBlock, X: Q8kBlock>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let mut acc = f32x4::ZERO;
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let x16: [i8x16; K_SUBS_16] = cast(*x_blk.qs());
        let bsums = x_blk.bsums();
        let [w0, w1, w2, w3] = pack;
        let sums = i32x4::new([
            q3_k_super_dot_portable(w0, &x16, bsums),
            q3_k_super_dot_portable(w1, &x16, bsums),
            q3_k_super_dot_portable(w2, &x16, bsums),
            q3_k_super_dot_portable(w3, &x16, bsums),
        ]);
        let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
        acc = scale_accumulate(acc, w_d, x_d, sums);
    }
    acc.to_array()
}

fn qmv_tile_pair_q3_k_portable<W: Q3kBlock, X: Q8kBlock>(
    tile_a: &[[W; TILE_LANES]],
    tile_b: &[[W; TILE_LANES]],
    x: &[X],
) -> (TileLanes, TileLanes) {
    let mut acc_a = f32x4::ZERO;
    let mut acc_b = f32x4::ZERO;
    for ((pack_a, pack_b), x_blk) in tile_a.iter().zip(tile_b).zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let x16: [i8x16; K_SUBS_16] = cast(*x_blk.qs());
        let bsums = x_blk.bsums();
        let [a0, a1, a2, a3] = pack_a;
        let [b0, b1, b2, b3] = pack_b;
        let sums_a = i32x4::new([
            q3_k_super_dot_portable(a0, &x16, bsums),
            q3_k_super_dot_portable(a1, &x16, bsums),
            q3_k_super_dot_portable(a2, &x16, bsums),
            q3_k_super_dot_portable(a3, &x16, bsums),
        ]);
        let sums_b = i32x4::new([
            q3_k_super_dot_portable(b0, &x16, bsums),
            q3_k_super_dot_portable(b1, &x16, bsums),
            q3_k_super_dot_portable(b2, &x16, bsums),
            q3_k_super_dot_portable(b3, &x16, bsums),
        ]);
        let wd_a = f16x4([a0.d_bits(), a1.d_bits(), a2.d_bits(), a3.d_bits()]);
        let wd_b = f16x4([b0.d_bits(), b1.d_bits(), b2.d_bits(), b3.d_bits()]);
        acc_a = scale_accumulate(acc_a, wd_a, x_d, sums_a);
        acc_b = scale_accumulate(acc_b, wd_b, x_d, sums_b);
    }
    (acc_a.to_array(), acc_b.to_array())
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm_add_epi32, _mm_set1_epi16, _mm256_add_epi32, _mm256_and_si256,
        _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_or_si256, _mm256_set_m128i, _mm256_set1_epi8,
        _mm256_setzero_si256, _mm256_slli_epi16, _mm256_slli_epi32, _mm256_srli_epi16,
        _mm256_sub_epi32, _mm512_add_epi32, _mm512_and_si512, _mm512_castsi256_si512,
        _mm512_castsi512_si256, _mm512_cvtepi8_epi32, _mm512_dpbusd_epi32,
        _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_mullo_epi32, _mm512_or_si512,
        _mm512_permutexvar_epi32, _mm512_set1_epi8, _mm512_setzero_si512, _mm512_slli_epi16,
        _mm512_srli_epi16,
    };

    use bytemuck::cast;
    use wide::{f32x4, i32x4};

    use super::{
        Q3kBlock, Q8kBlock, TILE_LANES, TileLanes, f16x4, q3_k_super_dot_portable,
        qmv_tile_pair_q3_k_portable, qmv_tile_q3_k_portable, scale_accumulate,
        unpack_q3_k_scales_fast,
    };
    use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

    const PERM_STEP0: [i32; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 8, 8, 8, 8, 9, 9, 9, 9];
    const PERM_STEP1: [i32; 16] = [2, 2, 2, 2, 3, 3, 3, 3, 10, 10, 10, 10, 11, 11, 11, 11];
    const PERM_STEP2: [i32; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 12, 12, 12, 12, 13, 13, 13, 13];
    const PERM_STEP3: [i32; 16] = [6, 6, 6, 6, 7, 7, 7, 7, 14, 14, 14, 14, 15, 15, 15, 15];

    #[target_feature(enable = "avx2")]
    #[inline]
    fn reduce_m256i_epi32(vec256: __m256i) -> i32 {
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(vec256),
            _mm256_extracti128_si256::<1>(vec256),
        );
        let [l0, l1, l2, l3]: [i32; 4] = cast(sum128);
        l0.wrapping_add(l1).wrapping_add(l2).wrapping_add(l3)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    fn load_m512i_u8(bytes64: &[u8; 64]) -> __m512i {
        let [lo, hi]: [__m256i; 2] = cast(*bytes64);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    fn load_m512i_i32(words16: &[i32; 16]) -> __m512i {
        let [lo, hi]: [__m256i; 2] = cast(*words16);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn sc_pair_ymm(pair: [i8; 2]) -> __m256i {
        let [sc_even, sc_odd] = pair;
        _mm256_set_m128i(
            _mm_set1_epi16(i16::from(sc_odd)),
            _mm_set1_epi16(i16::from(sc_even)),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn q3_k_row_avx2<W: Q3kBlock>(
        w_blk: &W,
        x_halves: &[[__m256i; 4]; 2],
        bsums_256: __m256i,
    ) -> i32 {
        let sc = unpack_q3_k_scales_fast(w_blk.scales());
        let [sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7]: [[i8; 2]; 8] = cast(sc);
        let [qs_lo, qs_hi]: [__m256i; 2] = cast(*w_blk.qs());
        let hm_lo: __m256i = cast(*w_blk.hmask());
        let hm_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(hm_lo), _mm256_set1_epi8(0x0F));
        let m3 = _mm256_set1_epi8(0x03);
        let m1 = _mm256_set1_epi8(0x01);
        let m2 = _mm256_set1_epi8(0x02);
        let m4 = _mm256_set1_epi8(0x04);

        let mut acc = _mm256_setzero_si256();
        let [xh0, xh1] = *x_halves;
        let [xa0, xa1, xa2, xa3] = xh0;
        let [xb0, xb1, xb2, xb3] = xh1;

        let u00 = _mm256_or_si256(
            _mm256_and_si256(qs_lo, m3),
            _mm256_slli_epi16::<2>(_mm256_and_si256(hm_lo, m1)),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(u00, xa0), sc_pair_ymm(sp0)),
        );
        let u01 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<2>(qs_lo), m3),
            _mm256_slli_epi16::<1>(_mm256_and_si256(hm_lo, m2)),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(u01, xa1), sc_pair_ymm(sp1)),
        );
        let u02 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(qs_lo), m3),
            _mm256_and_si256(hm_lo, m4),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(u02, xa2), sc_pair_ymm(sp2)),
        );
        let u03 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(qs_lo), m3),
            _mm256_and_si256(_mm256_srli_epi16::<1>(hm_lo), m4),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(u03, xa3), sc_pair_ymm(sp3)),
        );

        let u10 = _mm256_or_si256(
            _mm256_and_si256(qs_hi, m3),
            _mm256_slli_epi16::<2>(_mm256_and_si256(hm_hi, m1)),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(u10, xb0), sc_pair_ymm(sp4)),
        );
        let u11 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<2>(qs_hi), m3),
            _mm256_slli_epi16::<1>(_mm256_and_si256(hm_hi, m2)),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(u11, xb1), sc_pair_ymm(sp5)),
        );
        let u12 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(qs_hi), m3),
            _mm256_and_si256(hm_hi, m4),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(u12, xb2), sc_pair_ymm(sp6)),
        );
        let u13 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(qs_hi), m3),
            _mm256_and_si256(_mm256_srli_epi16::<1>(hm_hi), m4),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(u13, xb3), sc_pair_ymm(sp7)),
        );

        let bs_dot = _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(sc)), bsums_256);
        let corrected = _mm256_sub_epi32(acc, _mm256_slli_epi32::<2>(bs_dot));
        reduce_m256i_epi32(corrected)
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn q3_k_row_avx512_vnni<W: Q3kBlock>(
        w_blk: &W,
        x_steps: &[__m512i; 4],
        bsums_256: __m256i,
    ) -> i32 {
        let sc = unpack_q3_k_scales_fast(w_blk.scales());
        let sc32 = _mm512_cvtepi8_epi32(cast(sc));
        let qs_512 = load_m512i_u8(w_blk.qs());
        let hm_lo: __m256i = cast(*w_blk.hmask());
        let hm_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(hm_lo), _mm256_set1_epi8(0x0F));
        let hm_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(hm_lo), hm_hi);

        let m3 = _mm512_set1_epi8(0x03);
        let m1 = _mm512_set1_epi8(0x01);
        let m2 = _mm512_set1_epi8(0x02);
        let m4 = _mm512_set1_epi8(0x04);
        let z = _mm512_setzero_si512();
        let [xs0, xs1, xs2, xs3] = *x_steps;

        let u0 = _mm512_or_si512(
            _mm512_and_si512(qs_512, m3),
            _mm512_slli_epi16::<2>(_mm512_and_si512(hm_512, m1)),
        );
        let dp0 = _mm512_dpbusd_epi32(z, u0, xs0);
        let mut acc = _mm512_mullo_epi32(
            dp0,
            _mm512_permutexvar_epi32(load_m512i_i32(&PERM_STEP0), sc32),
        );

        let u1 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16::<2>(qs_512), m3),
            _mm512_slli_epi16::<1>(_mm512_and_si512(hm_512, m2)),
        );
        let dp1 = _mm512_dpbusd_epi32(z, u1, xs1);
        acc = _mm512_add_epi32(
            acc,
            _mm512_mullo_epi32(
                dp1,
                _mm512_permutexvar_epi32(load_m512i_i32(&PERM_STEP1), sc32),
            ),
        );

        let u2 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16::<4>(qs_512), m3),
            _mm512_and_si512(hm_512, m4),
        );
        let dp2 = _mm512_dpbusd_epi32(z, u2, xs2);
        acc = _mm512_add_epi32(
            acc,
            _mm512_mullo_epi32(
                dp2,
                _mm512_permutexvar_epi32(load_m512i_i32(&PERM_STEP2), sc32),
            ),
        );

        let u3 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16::<6>(qs_512), m3),
            _mm512_and_si512(_mm512_srli_epi16::<1>(hm_512), m4),
        );
        let dp3 = _mm512_dpbusd_epi32(z, u3, xs3);
        acc = _mm512_add_epi32(
            acc,
            _mm512_mullo_epi32(
                dp3,
                _mm512_permutexvar_epi32(load_m512i_i32(&PERM_STEP3), sc32),
            ),
        );

        let sum256 = _mm256_add_epi32(
            _mm512_castsi512_si256(acc),
            _mm512_extracti64x4_epi64::<1>(acc),
        );
        let bs_dot = _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(sc)), bsums_256);
        let corrected = _mm256_sub_epi32(sum256, _mm256_slli_epi32::<2>(bs_dot));
        reduce_m256i_epi32(corrected)
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn pack_x_steps_avx512<X: Q8kBlock>(x_blk: &X) -> ([__m512i; 4], __m256i) {
        let [x0, x1, x2, x3, x4, x5, x6, x7]: [__m256i; 8] = cast(*x_blk.qs());
        let steps = [
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x0), x4),
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x1), x5),
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x2), x6),
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x3), x7),
        ];
        (steps, cast(*x_blk.bsums()))
    }

    #[target_feature(enable = "avx2,fma")]
    fn qmv_tile_avx2<W: Q3kBlock, X: Q8kBlock>(
        tile_blocks: &[[W; TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        let mut acc = f32x4::ZERO;
        for (pack, x_blk) in tile_blocks.iter().zip(x) {
            let x_d = x_blk.d();
            if x_d == 0.0 {
                continue;
            }
            let x_halves: [[__m256i; 4]; 2] = cast(*x_blk.qs());
            let bsums_256: __m256i = cast(*x_blk.bsums());
            let [w0, w1, w2, w3] = pack;
            let sums = i32x4::new([
                q3_k_row_avx2(w0, &x_halves, bsums_256),
                q3_k_row_avx2(w1, &x_halves, bsums_256),
                q3_k_row_avx2(w2, &x_halves, bsums_256),
                q3_k_row_avx2(w3, &x_halves, bsums_256),
            ]);
            let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
            acc = scale_accumulate(acc, w_d, x_d, sums);
        }
        acc.to_array()
    }

    #[target_feature(enable = "avx2,fma")]
    fn qmv_tile_pair_avx2<W: Q3kBlock, X: Q8kBlock>(
        tile_a: &[[W; TILE_LANES]],
        tile_b: &[[W; TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        let mut acc_a = f32x4::ZERO;
        let mut acc_b = f32x4::ZERO;
        for ((pack_a, pack_b), x_blk) in tile_a.iter().zip(tile_b).zip(x) {
            let x_d = x_blk.d();
            if x_d == 0.0 {
                continue;
            }
            let x_halves: [[__m256i; 4]; 2] = cast(*x_blk.qs());
            let bsums_256: __m256i = cast(*x_blk.bsums());
            let [a0, a1, a2, a3] = pack_a;
            let [b0, b1, b2, b3] = pack_b;
            let sums_a = i32x4::new([
                q3_k_row_avx2(a0, &x_halves, bsums_256),
                q3_k_row_avx2(a1, &x_halves, bsums_256),
                q3_k_row_avx2(a2, &x_halves, bsums_256),
                q3_k_row_avx2(a3, &x_halves, bsums_256),
            ]);
            let sums_b = i32x4::new([
                q3_k_row_avx2(b0, &x_halves, bsums_256),
                q3_k_row_avx2(b1, &x_halves, bsums_256),
                q3_k_row_avx2(b2, &x_halves, bsums_256),
                q3_k_row_avx2(b3, &x_halves, bsums_256),
            ]);
            let wd_a = f16x4([a0.d_bits(), a1.d_bits(), a2.d_bits(), a3.d_bits()]);
            let wd_b = f16x4([b0.d_bits(), b1.d_bits(), b2.d_bits(), b3.d_bits()]);
            acc_a = scale_accumulate(acc_a, wd_a, x_d, sums_a);
            acc_b = scale_accumulate(acc_b, wd_b, x_d, sums_b);
        }
        (acc_a.to_array(), acc_b.to_array())
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    fn qmv_tile_avx512_vnni<W: Q3kBlock, X: Q8kBlock>(
        tile_blocks: &[[W; TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        let mut acc = f32x4::ZERO;
        for (pack, x_blk) in tile_blocks.iter().zip(x) {
            let x_d = x_blk.d();
            if x_d == 0.0 {
                continue;
            }
            let (x_steps, bsums_256) = pack_x_steps_avx512(x_blk);
            let [w0, w1, w2, w3] = pack;
            let sums = i32x4::new([
                q3_k_row_avx512_vnni(w0, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(w1, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(w2, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(w3, &x_steps, bsums_256),
            ]);
            let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
            acc = scale_accumulate(acc, w_d, x_d, sums);
        }
        acc.to_array()
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    fn qmv_tile_pair_avx512_vnni<W: Q3kBlock, X: Q8kBlock>(
        tile_a: &[[W; TILE_LANES]],
        tile_b: &[[W; TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        let mut acc_a = f32x4::ZERO;
        let mut acc_b = f32x4::ZERO;
        for ((pack_a, pack_b), x_blk) in tile_a.iter().zip(tile_b).zip(x) {
            let x_d = x_blk.d();
            if x_d == 0.0 {
                continue;
            }
            let (x_steps, bsums_256) = pack_x_steps_avx512(x_blk);
            let [a0, a1, a2, a3] = pack_a;
            let [b0, b1, b2, b3] = pack_b;
            let sums_a = i32x4::new([
                q3_k_row_avx512_vnni(a0, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(a1, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(a2, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(a3, &x_steps, bsums_256),
            ]);
            let sums_b = i32x4::new([
                q3_k_row_avx512_vnni(b0, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(b1, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(b2, &x_steps, bsums_256),
                q3_k_row_avx512_vnni(b3, &x_steps, bsums_256),
            ]);
            let wd_a = f16x4([a0.d_bits(), a1.d_bits(), a2.d_bits(), a3.d_bits()]);
            let wd_b = f16x4([b0.d_bits(), b1.d_bits(), b2.d_bits(), b3.d_bits()]);
            acc_a = scale_accumulate(acc_a, wd_a, x_d, sums_a);
            acc_b = scale_accumulate(acc_b, wd_b, x_d, sums_b);
        }
        (acc_a.to_array(), acc_b.to_array())
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    fn vec_dot_one_avx512_vnni<W: Q3kBlock, X: Q8kBlock>(w_blk: &W, x_blk: &X) -> i32 {
        let (x_steps, bsums_256) = pack_x_steps_avx512(x_blk);
        q3_k_row_avx512_vnni(w_blk, &x_steps, bsums_256)
    }

    #[target_feature(enable = "avx2,fma")]
    fn vec_dot_one_avx2<W: Q3kBlock, X: Q8kBlock>(w_blk: &W, x_blk: &X) -> i32 {
        let x_halves: [[__m256i; 4]; 2] = cast(*x_blk.qs());
        let bsums_256: __m256i = cast(*x_blk.bsums());
        q3_k_row_avx2(w_blk, &x_halves, bsums_256)
    }

    #[inline]
    pub(super) fn super_dot_for_tier<W: Q3kBlock, X: Q8kBlock>(
        tier: CpuKernelTier,
        w_blk: &W,
        x_blk: &X,
    ) -> i32 {
        let feats = CpuFeatureSet::detect();
        match tier {
            CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx512Vnni)
                    && feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`.
                unsafe { vec_dot_one_avx512_vnni(w_blk, x_blk) }
            }
            CpuKernelTier::Avx2Fma
            | CpuKernelTier::AvxVnni
            | CpuKernelTier::Avx512
            | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma`.
                unsafe { vec_dot_one_avx2(w_blk, x_blk) }
            }
            _ => {
                let x16: [wide::i8x16; 16] = cast(*x_blk.qs());
                q3_k_super_dot_portable(w_blk, &x16, x_blk.bsums())
            }
        }
    }

    #[inline]
    pub(super) fn qmv_tile_for_tier<W: Q3kBlock, X: Q8kBlock>(
        tier: CpuKernelTier,
        tile_blocks: &[[W; TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        let feats = CpuFeatureSet::detect();
        match tier {
            CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx512Vnni)
                    && feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`.
                unsafe { qmv_tile_avx512_vnni(tile_blocks, x) }
            }
            CpuKernelTier::Avx2Fma
            | CpuKernelTier::AvxVnni
            | CpuKernelTier::Avx512
            | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma`.
                unsafe { qmv_tile_avx2(tile_blocks, x) }
            }
            _ => qmv_tile_q3_k_portable(tile_blocks, x),
        }
    }

    #[inline]
    pub(super) fn qmv_tile_pair_for_tier<W: Q3kBlock, X: Q8kBlock>(
        tier: CpuKernelTier,
        tile_a: &[[W; TILE_LANES]],
        tile_b: &[[W; TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        let feats = CpuFeatureSet::detect();
        match tier {
            CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx512Vnni)
                    && feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`.
                unsafe { qmv_tile_pair_avx512_vnni(tile_a, tile_b, x) }
            }
            CpuKernelTier::Avx2Fma
            | CpuKernelTier::AvxVnni
            | CpuKernelTier::Avx512
            | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma`.
                unsafe { qmv_tile_pair_avx2(tile_a, tile_b, x) }
            }
            _ => qmv_tile_pair_q3_k_portable(tile_a, tile_b, x),
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use core::arch::aarch64::{
        int8x16_t, uint8x16_t, vaddq_s32, vaddvq_s32, vandq_u8, vdupq_n_s8, vdupq_n_s32,
        vdupq_n_u8, vmulq_n_s32, vorrq_u8, vreinterpretq_s8_u8, vshlq_n_u8, vshrq_n_u8, vsubq_s8,
    };

    use bytemuck::cast;
    use wide::{f32x4, i32x4};

    use super::{
        K_SUBS_16, Q3kBlock, Q8kBlock, TILE_LANES, TileLanes, f16x4, q3_k_super_dot_portable,
        qmv_tile_pair_q3_k_portable, qmv_tile_q3_k_portable, scale_accumulate,
        unpack_q3_k_scales_fast,
    };
    use crate::{features::CpuFeatureSet, kernels::arm_dotprod::sdot_s32, tier::CpuKernelTier};

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    fn q3_k_row_neon_dotprod<W: Q3kBlock>(w_blk: &W, x16: &[int8x16_t; K_SUBS_16]) -> i32 {
        let sc = unpack_q3_k_scales_fast(w_blk.scales());
        let [sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7]: [[i8; 2]; 8] = cast(sc);
        let (xp_lo, xp_hi) = x16.split_at(8);
        let &[xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7] = xp_lo else {
            return 0;
        };
        let &[xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7] = xp_hi else {
            return 0;
        };
        let [hm0, hm1]: [uint8x16_t; 2] = cast(*w_blk.hmask());
        let [q00, q01, q10, q11]: [uint8x16_t; 4] = cast(*w_blk.qs());
        let m3 = vdupq_n_u8(0x03);
        let m1 = vdupq_n_u8(0x01);
        let m2 = vdupq_n_u8(0x02);
        let m4 = vdupq_n_u8(0x04);
        let four = vdupq_n_s8(4);
        let zero = vdupq_n_s32(0);

        let sub_pair =
            |u0: uint8x16_t, u1: uint8x16_t, xe: int8x16_t, xo: int8x16_t, sp: [i8; 2]| {
                let [se, so] = sp;
                let de = vmulq_n_s32(
                    sdot_s32(zero, vsubq_s8(vreinterpretq_s8_u8(u0), four), xe),
                    i32::from(se),
                );
                let do_v = vmulq_n_s32(
                    sdot_s32(zero, vsubq_s8(vreinterpretq_s8_u8(u1), four), xo),
                    i32::from(so),
                );
                vaddq_s32(de, do_v)
            };

        let hm0_hi = vshrq_n_u8::<4>(hm0);
        let hm1_hi = vshrq_n_u8::<4>(hm1);

        let mut acc = sub_pair(
            vorrq_u8(vandq_u8(q00, m3), vshlq_n_u8::<2>(vandq_u8(hm0, m1))),
            vorrq_u8(vandq_u8(q01, m3), vshlq_n_u8::<2>(vandq_u8(hm1, m1))),
            xa0,
            xa1,
            sp0,
        );
        acc = vaddq_s32(
            acc,
            sub_pair(
                vorrq_u8(
                    vandq_u8(vshrq_n_u8::<2>(q00), m3),
                    vshlq_n_u8::<1>(vandq_u8(hm0, m2)),
                ),
                vorrq_u8(
                    vandq_u8(vshrq_n_u8::<2>(q01), m3),
                    vshlq_n_u8::<1>(vandq_u8(hm1, m2)),
                ),
                xa2,
                xa3,
                sp1,
            ),
        );
        acc = vaddq_s32(
            acc,
            sub_pair(
                vorrq_u8(vandq_u8(vshrq_n_u8::<4>(q00), m3), vandq_u8(hm0, m4)),
                vorrq_u8(vandq_u8(vshrq_n_u8::<4>(q01), m3), vandq_u8(hm1, m4)),
                xa4,
                xa5,
                sp2,
            ),
        );
        acc = vaddq_s32(
            acc,
            sub_pair(
                vorrq_u8(
                    vandq_u8(vshrq_n_u8::<6>(q00), m3),
                    vandq_u8(vshrq_n_u8::<1>(hm0), m4),
                ),
                vorrq_u8(
                    vandq_u8(vshrq_n_u8::<6>(q01), m3),
                    vandq_u8(vshrq_n_u8::<1>(hm1), m4),
                ),
                xa6,
                xa7,
                sp3,
            ),
        );
        acc = vaddq_s32(
            acc,
            sub_pair(
                vorrq_u8(vandq_u8(q10, m3), vshlq_n_u8::<2>(vandq_u8(hm0_hi, m1))),
                vorrq_u8(vandq_u8(q11, m3), vshlq_n_u8::<2>(vandq_u8(hm1_hi, m1))),
                xb0,
                xb1,
                sp4,
            ),
        );
        acc = vaddq_s32(
            acc,
            sub_pair(
                vorrq_u8(
                    vandq_u8(vshrq_n_u8::<2>(q10), m3),
                    vshlq_n_u8::<1>(vandq_u8(hm0_hi, m2)),
                ),
                vorrq_u8(
                    vandq_u8(vshrq_n_u8::<2>(q11), m3),
                    vshlq_n_u8::<1>(vandq_u8(hm1_hi, m2)),
                ),
                xb2,
                xb3,
                sp5,
            ),
        );
        acc = vaddq_s32(
            acc,
            sub_pair(
                vorrq_u8(vandq_u8(vshrq_n_u8::<4>(q10), m3), vandq_u8(hm0_hi, m4)),
                vorrq_u8(vandq_u8(vshrq_n_u8::<4>(q11), m3), vandq_u8(hm1_hi, m4)),
                xb4,
                xb5,
                sp6,
            ),
        );
        acc = vaddq_s32(
            acc,
            sub_pair(
                vorrq_u8(
                    vandq_u8(vshrq_n_u8::<6>(q10), m3),
                    vandq_u8(vshrq_n_u8::<1>(hm0_hi), m4),
                ),
                vorrq_u8(
                    vandq_u8(vshrq_n_u8::<6>(q11), m3),
                    vandq_u8(vshrq_n_u8::<1>(hm1_hi), m4),
                ),
                xb6,
                xb7,
                sp7,
            ),
        );
        vaddvq_s32(acc)
    }

    #[target_feature(enable = "neon,dotprod")]
    fn vec_dot_one_neon<W: Q3kBlock, X: Q8kBlock>(w_blk: &W, x_blk: &X) -> i32 {
        let x16: [int8x16_t; K_SUBS_16] = cast(*x_blk.qs());
        q3_k_row_neon_dotprod(w_blk, &x16)
    }

    #[target_feature(enable = "neon,dotprod")]
    fn qmv_tile_neon<W: Q3kBlock, X: Q8kBlock>(
        tile_blocks: &[[W; TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        let mut acc = f32x4::ZERO;
        for (pack, x_blk) in tile_blocks.iter().zip(x) {
            let x_d = x_blk.d();
            if x_d == 0.0 {
                continue;
            }
            let x16: [int8x16_t; K_SUBS_16] = cast(*x_blk.qs());
            let [w0, w1, w2, w3] = pack;
            let sums = i32x4::new([
                q3_k_row_neon_dotprod(w0, &x16),
                q3_k_row_neon_dotprod(w1, &x16),
                q3_k_row_neon_dotprod(w2, &x16),
                q3_k_row_neon_dotprod(w3, &x16),
            ]);
            let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
            acc = scale_accumulate(acc, w_d, x_d, sums);
        }
        acc.to_array()
    }

    #[target_feature(enable = "neon,dotprod")]
    fn qmv_tile_pair_neon<W: Q3kBlock, X: Q8kBlock>(
        tile_a: &[[W; TILE_LANES]],
        tile_b: &[[W; TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        let mut acc_a = f32x4::ZERO;
        let mut acc_b = f32x4::ZERO;
        for ((pack_a, pack_b), x_blk) in tile_a.iter().zip(tile_b).zip(x) {
            let x_d = x_blk.d();
            if x_d == 0.0 {
                continue;
            }
            let x16: [int8x16_t; K_SUBS_16] = cast(*x_blk.qs());
            let [a0, a1, a2, a3] = pack_a;
            let [b0, b1, b2, b3] = pack_b;
            let sums_a = i32x4::new([
                q3_k_row_neon_dotprod(a0, &x16),
                q3_k_row_neon_dotprod(a1, &x16),
                q3_k_row_neon_dotprod(a2, &x16),
                q3_k_row_neon_dotprod(a3, &x16),
            ]);
            let sums_b = i32x4::new([
                q3_k_row_neon_dotprod(b0, &x16),
                q3_k_row_neon_dotprod(b1, &x16),
                q3_k_row_neon_dotprod(b2, &x16),
                q3_k_row_neon_dotprod(b3, &x16),
            ]);
            let wd_a = f16x4([a0.d_bits(), a1.d_bits(), a2.d_bits(), a3.d_bits()]);
            let wd_b = f16x4([b0.d_bits(), b1.d_bits(), b2.d_bits(), b3.d_bits()]);
            acc_a = scale_accumulate(acc_a, wd_a, x_d, sums_a);
            acc_b = scale_accumulate(acc_b, wd_b, x_d, sums_b);
        }
        (acc_a.to_array(), acc_b.to_array())
    }

    #[inline]
    pub(super) fn super_dot_for_tier<W: Q3kBlock, X: Q8kBlock>(
        tier: CpuKernelTier,
        w_blk: &W,
        x_blk: &X,
    ) -> i32 {
        if matches!(tier, CpuKernelTier::NeonDotprod | CpuKernelTier::NeonI8mm)
            && CpuFeatureSet::detect().supports_tier(CpuKernelTier::NeonDotprod)
        {
            // SAFETY: Verified runtime `neon,dotprod` support on `aarch64`.
            unsafe { vec_dot_one_neon(w_blk, x_blk) }
        } else {
            let x16: [wide::i8x16; K_SUBS_16] = cast(*x_blk.qs());
            q3_k_super_dot_portable(w_blk, &x16, x_blk.bsums())
        }
    }

    #[inline]
    pub(super) fn qmv_tile_for_tier<W: Q3kBlock, X: Q8kBlock>(
        tier: CpuKernelTier,
        tile_blocks: &[[W; TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        if matches!(tier, CpuKernelTier::NeonDotprod | CpuKernelTier::NeonI8mm)
            && CpuFeatureSet::detect().supports_tier(CpuKernelTier::NeonDotprod)
        {
            // SAFETY: Verified runtime `neon,dotprod` support on `aarch64`.
            unsafe { qmv_tile_neon(tile_blocks, x) }
        } else {
            qmv_tile_q3_k_portable(tile_blocks, x)
        }
    }

    #[inline]
    pub(super) fn qmv_tile_pair_for_tier<W: Q3kBlock, X: Q8kBlock>(
        tier: CpuKernelTier,
        tile_a: &[[W; TILE_LANES]],
        tile_b: &[[W; TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        if matches!(tier, CpuKernelTier::NeonDotprod | CpuKernelTier::NeonI8mm)
            && CpuFeatureSet::detect().supports_tier(CpuKernelTier::NeonDotprod)
        {
            // SAFETY: Verified runtime `neon,dotprod` support on `aarch64`.
            unsafe { qmv_tile_pair_neon(tile_a, tile_b, x) }
        } else {
            qmv_tile_pair_q3_k_portable(tile_a, tile_b, x)
        }
    }
}

/// Hardware-dispatched single-row `Q3_K × Q8_K` dot product for `tier`.
#[inline]
#[must_use]
pub fn vec_dot_q3_k_q8_k_for_tier<W: Q3kBlock, X: Q8kBlock>(
    tier: CpuKernelTier,
    w_blocks: &[W],
    x_blocks: &[X],
) -> f32 {
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let sum_i32 = if tier == CpuKernelTier::Scalar {
            let x16: [i8x16; K_SUBS_16] = cast(*x_blk.qs());
            q3_k_super_dot_portable(w_blk, &x16, x_blk.bsums())
        } else {
            #[cfg(target_arch = "x86_64")]
            {
                x86::super_dot_for_tier(tier, w_blk, x_blk)
            }
            #[cfg(target_arch = "aarch64")]
            {
                arm::super_dot_for_tier(tier, w_blk, x_blk)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                let x16: [i8x16; K_SUBS_16] = cast(*x_blk.qs());
                q3_k_super_dot_portable(w_blk, &x16, x_blk.bsums())
            }
        };
        let d_w = f16::from_bits(w_blk.d_bits()).to_f32();
        total += (d_w * x_d) * i32_to_f32(sum_i32);
    }
    total
}

/// Hardware-dispatched 4-row `Q3_K × Q8_K` tile kernel for `tier`.
#[inline]
#[must_use]
pub fn qmv_tile_q3_k_q8_k_direct<W: Q3kBlock, X: Q8kBlock>(
    tier: CpuKernelTier,
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    if tier == CpuKernelTier::Scalar {
        return crate::kernels::tile_gguf::qmv_tile_q3_k_q8_k_scalar(tile_blocks, x);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::qmv_tile_for_tier(tier, tile_blocks, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::qmv_tile_for_tier(tier, tile_blocks, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        qmv_tile_q3_k_portable(tile_blocks, x)
    }
}

/// Hardware-dispatched 8-row (`tile_a` + `tile_b`, e.g. fused `gate` + `up`) `Q3_K × Q8_K` tile kernel.
#[inline]
#[must_use]
pub fn qmv_tile_pair_q3_k_q8_k_direct<W: Q3kBlock, X: Q8kBlock>(
    tier: CpuKernelTier,
    tile_a: &[[W; TILE_LANES]],
    tile_b: &[[W; TILE_LANES]],
    x: &[X],
) -> (TileLanes, TileLanes) {
    if tier == CpuKernelTier::Scalar {
        return (
            crate::kernels::tile_gguf::qmv_tile_q3_k_q8_k_scalar(tile_a, x),
            crate::kernels::tile_gguf::qmv_tile_q3_k_q8_k_scalar(tile_b, x),
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::qmv_tile_pair_for_tier(tier, tile_a, tile_b, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::qmv_tile_pair_for_tier(tier, tile_a, tile_b, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        qmv_tile_pair_q3_k_portable(tile_a, tile_b, x)
    }
}

//! `x86_64` `AVX-512 VNNI` and `AVX2+FMA+F16C` contiguous raw `Q8_0`/`Q4_0 × Q8_1` GEMV and
//! 4×4 register-blocked `Q8_0 × Q8_1` GEMM micro-kernels (`L196.C`).

use core::arch::x86_64::{
    __m128, __m128i, __m256, __m256i, __m512i, _MM_HINT_T0, _mm_add_epi32, _mm_add_ps,
    _mm_and_si128, _mm_cvtepi32_ps, _mm_cvtph_ps, _mm_mul_ps, _mm_prefetch, _mm_set1_epi8,
    _mm_set1_ps, _mm_setzero_ps, _mm_srli_epi16, _mm256_add_epi32, _mm256_add_ps,
    _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_cvtepi32_ps,
    _mm256_cvtph_ps, _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_hadd_epi32,
    _mm256_inserti128_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_mul_ps,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps, _mm256_setzero_si256,
    _mm256_sub_epi32, _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_dpbusd_epi32,
    _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_set1_epi8, _mm512_setzero_si512,
    _mm512_sub_epi32, _mm512_xor_si512,
};

use bytemuck::cast;

use super::{
    Q4_QS_BYTES, Q8_1Block, Q8_BLOCK_ELEMS, Q8_GEMM_TOK_LANES, Q8_TILE8_LANES,
    RAW_Q4_0_BLOCK_BYTES, RAW_Q8_0_BLOCK_BYTES, TILE_LANES, ZERO_CODE_Q4_0,
};
use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

const SIGN_FLIP_I8: i8 = -128;
const SIGN_BIAS_I16: i16 = 128;
const LOW_NIBBLE_I8: i8 = 0x0F;
/// Software L1 prefetch lead (`4` blocks = `136 B` for `Q8_0`, `72 B` for `Q4_0`).
const PREFETCH_BLOCKS: usize = 4;

#[target_feature(enable = "avx2")]
#[inline]
fn prefetch_blk<const B: usize>(chunks: &[[u8; B]], idx: usize) {
    if let Some(future) = chunks.get(idx) {
        _mm_prefetch::<_MM_HINT_T0>(future.as_ptr().cast::<i8>());
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn hadd4_m256i(p0: __m256i, p1: __m256i, p2: __m256i, p3: __m256i) -> __m128i {
    let h01 = _mm256_hadd_epi32(p0, p1);
    let h23 = _mm256_hadd_epi32(p2, p3);
    let h0123 = _mm256_hadd_epi32(h01, h23);
    _mm_add_epi32(
        _mm256_castsi256_si128(h0123),
        _mm256_extracti128_si256::<1>(h0123),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
fn parse_q8(blk: &[u8; RAW_Q8_0_BLOCK_BYTES]) -> (u16, __m256i) {
    let [d0, d1, qs @ ..] = blk;
    (u16::from_le_bytes([*d0, *d1]), cast(*qs))
}

#[target_feature(enable = "avx2")]
#[inline]
fn parse_q4_u8x32(blk: &[u8; RAW_Q4_0_BLOCK_BYTES]) -> (u16, __m256i) {
    let [d0, d1, qs @ ..] = blk;
    let raw: __m128i = cast::<[u8; Q4_QS_BYTES], __m128i>(*qs);
    let mask = _mm_set1_epi8(LOW_NIBBLE_I8);
    let lo = _mm_and_si128(raw, mask);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
    let full = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    (u16::from_le_bytes([*d0, *d1]), full)
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn rows8_q8_0_avx512_vnni<X: Q8_1Block>(
    rows: [&[u8]; Q8_TILE8_LANES],
    x: &[X],
) -> [f32; Q8_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let (c0, _) = r0.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c4, _) = r4.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c5, _) = r5.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c6, _) = r6.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c7, _) = r7.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let ones8 = _mm256_set1_epi8(1);
    let bias16 = _mm256_set1_epi16(SIGN_BIAS_I16);
    let flip512 = _mm512_set1_epi8(SIGN_FLIP_I8);
    let z512 = _mm512_setzero_si512();
    let mut acc: __m256 = _mm256_setzero_ps();

    for (idx, xb) in x.iter().enumerate() {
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
        let pf = idx + PREFETCH_BLOCKS;
        prefetch_blk(c0, pf);
        prefetch_blk(c1, pf);
        prefetch_blk(c2, pf);
        prefetch_blk(c3, pf);
        prefetch_blk(c4, pf);
        prefetch_blk(c5, pf);
        prefetch_blk(c6, pf);
        prefetch_blk(c7, pf);

        let act256: __m256i = cast::<[i8; Q8_BLOCK_ELEMS], __m256i>(*xb.qs());
        let act512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(act256), act256);
        let q_bias256 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act256), bias16);
        let neg_bias = _mm512_sub_epi32(
            z512,
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_bias256), q_bias256),
        );

        let ((d0, w0), (d1, w1)) = (parse_q8(b0), parse_q8(b1));
        let ((d2, w2), (d3, w3)) = (parse_q8(b2), parse_q8(b3));
        let ((d4, w4), (d5, w5)) = (parse_q8(b4), parse_q8(b5));
        let ((d6, w6), (d7, w7)) = (parse_q8(b6), parse_q8(b7));

        let dp01 = _mm512_dpbusd_epi32(
            neg_bias,
            _mm512_xor_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1),
                flip512,
            ),
            act512,
        );
        let dp23 = _mm512_dpbusd_epi32(
            neg_bias,
            _mm512_xor_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w2), w3),
                flip512,
            ),
            act512,
        );
        let dp45 = _mm512_dpbusd_epi32(
            neg_bias,
            _mm512_xor_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w4), w5),
                flip512,
            ),
            act512,
        );
        let dp67 = _mm512_dpbusd_epi32(
            neg_bias,
            _mm512_xor_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w6), w7),
                flip512,
            ),
            act512,
        );

        let s0123 = hadd4_m256i(
            _mm512_castsi512_si256(dp01),
            _mm512_extracti64x4_epi64::<1>(dp01),
            _mm512_castsi512_si256(dp23),
            _mm512_extracti64x4_epi64::<1>(dp23),
        );
        let s4567 = hadd4_m256i(
            _mm512_castsi512_si256(dp45),
            _mm512_extracti64x4_epi64::<1>(dp45),
            _mm512_castsi512_si256(dp67),
            _mm512_extracti64x4_epi64::<1>(dp67),
        );
        let dots8 = _mm256_cvtepi32_ps(_mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(s0123),
            s4567,
        ));
        let d_vec: __m128i = cast([d0, d1, d2, d3, d4, d5, d6, d7]);
        let wd8 = _mm256_cvtph_ps(d_vec);
        let scaled = _mm256_mul_ps(_mm256_mul_ps(wd8, _mm256_set1_ps(xb.d())), dots8);
        acc = _mm256_add_ps(acc, scaled);
    }
    cast(acc)
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn rows4_q8_0_avx512_vnni<X: Q8_1Block>(rows: [&[u8]; TILE_LANES], x: &[X]) -> [f32; TILE_LANES] {
    let [r0, r1, r2, r3] = rows;
    let (c0, _) = r0.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let ones8 = _mm256_set1_epi8(1);
    let bias16 = _mm256_set1_epi16(SIGN_BIAS_I16);
    let flip512 = _mm512_set1_epi8(SIGN_FLIP_I8);
    let z512 = _mm512_setzero_si512();
    let mut acc: __m128 = _mm_setzero_ps();

    for (idx, xb) in x.iter().enumerate() {
        let (Some(b0), Some(b1), Some(b2), Some(b3)) =
            (c0.get(idx), c1.get(idx), c2.get(idx), c3.get(idx))
        else {
            break;
        };
        let pf = idx + PREFETCH_BLOCKS;
        prefetch_blk(c0, pf);
        prefetch_blk(c1, pf);
        prefetch_blk(c2, pf);
        prefetch_blk(c3, pf);

        let act256: __m256i = cast::<[i8; Q8_BLOCK_ELEMS], __m256i>(*xb.qs());
        let act512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(act256), act256);
        let q_bias256 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act256), bias16);
        let neg_bias = _mm512_sub_epi32(
            z512,
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_bias256), q_bias256),
        );
        let ((d0, w0), (d1, w1)) = (parse_q8(b0), parse_q8(b1));
        let ((d2, w2), (d3, w3)) = (parse_q8(b2), parse_q8(b3));
        let dp01 = _mm512_dpbusd_epi32(
            neg_bias,
            _mm512_xor_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1),
                flip512,
            ),
            act512,
        );
        let dp23 = _mm512_dpbusd_epi32(
            neg_bias,
            _mm512_xor_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w2), w3),
                flip512,
            ),
            act512,
        );
        let s0123 = hadd4_m256i(
            _mm512_castsi512_si256(dp01),
            _mm512_extracti64x4_epi64::<1>(dp01),
            _mm512_castsi512_si256(dp23),
            _mm512_extracti64x4_epi64::<1>(dp23),
        );
        let dots4 = _mm_cvtepi32_ps(s0123);
        let d_vec: __m128i = cast([d0, d1, d2, d3, 0, 0, 0, 0]);
        let wd4 = _mm_cvtph_ps(d_vec);
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(wd4, _mm_set1_ps(xb.d())), dots4));
    }
    cast(acc)
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
fn step_qmm_tok_avx512_vnni<X: Q8_1Block>(
    acc: __m128,
    w01_u: __m512i,
    w23_u: __m512i,
    wd4: __m128,
    xb: &X,
) -> __m128 {
    let ones8 = _mm256_set1_epi8(1);
    let bias16 = _mm256_set1_epi16(SIGN_BIAS_I16);
    let z512 = _mm512_setzero_si512();
    let act256: __m256i = cast::<[i8; Q8_BLOCK_ELEMS], __m256i>(*xb.qs());
    let act512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(act256), act256);
    let q_bias256 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act256), bias16);
    let neg_bias = _mm512_sub_epi32(
        z512,
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_bias256), q_bias256),
    );
    let dp01 = _mm512_dpbusd_epi32(neg_bias, w01_u, act512);
    let dp23 = _mm512_dpbusd_epi32(neg_bias, w23_u, act512);
    let s0123 = hadd4_m256i(
        _mm512_castsi512_si256(dp01),
        _mm512_extracti64x4_epi64::<1>(dp01),
        _mm512_castsi512_si256(dp23),
        _mm512_extracti64x4_epi64::<1>(dp23),
    );
    let dots4 = _mm_cvtepi32_ps(s0123);
    _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(wd4, _mm_set1_ps(xb.d())), dots4))
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn qmm_rows4_tok4_q8_0_avx512_vnni<X: Q8_1Block>(
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; Q8_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; Q8_GEMM_TOK_LANES],
) {
    let [r0, r1, r2, r3] = rows;
    let [x0_s, x1_s, x2_s, x3_s] = xs;
    let (c0, _) = r0.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let n_blocks = c0
        .len()
        .min(c1.len())
        .min(c2.len())
        .min(c3.len())
        .min(x0_s.len())
        .min(x1_s.len())
        .min(x2_s.len())
        .min(x3_s.len());
    let flip512 = _mm512_set1_epi8(SIGN_FLIP_I8);
    let [init0, init1, init2, init3] = *acc;
    let mut a0: __m128 = cast(init0);
    let mut a1: __m128 = cast(init1);
    let mut a2: __m128 = cast(init2);
    let mut a3: __m128 = cast(init3);

    for idx in 0..n_blocks {
        let (Some(b0), Some(b1), Some(b2), Some(b3)) =
            (c0.get(idx), c1.get(idx), c2.get(idx), c3.get(idx))
        else {
            break;
        };
        let (Some(xt0), Some(xt1), Some(xt2), Some(xt3)) =
            (x0_s.get(idx), x1_s.get(idx), x2_s.get(idx), x3_s.get(idx))
        else {
            break;
        };
        let pf = idx + PREFETCH_BLOCKS;
        prefetch_blk(c0, pf);
        prefetch_blk(c1, pf);
        prefetch_blk(c2, pf);
        prefetch_blk(c3, pf);

        let ((d0, w0), (d1, w1)) = (parse_q8(b0), parse_q8(b1));
        let ((d2, w2), (d3, w3)) = (parse_q8(b2), parse_q8(b3));
        let w01_u = _mm512_xor_si512(
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1),
            flip512,
        );
        let w23_u = _mm512_xor_si512(
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w2), w3),
            flip512,
        );
        let wd4 = _mm_cvtph_ps(cast([d0, d1, d2, d3, 0, 0, 0, 0]));

        a0 = step_qmm_tok_avx512_vnni(a0, w01_u, w23_u, wd4, xt0);
        a1 = step_qmm_tok_avx512_vnni(a1, w01_u, w23_u, wd4, xt1);
        a2 = step_qmm_tok_avx512_vnni(a2, w01_u, w23_u, wd4, xt2);
        a3 = step_qmm_tok_avx512_vnni(a3, w01_u, w23_u, wd4, xt3);
    }
    *acc = [cast(a0), cast(a1), cast(a2), cast(a3)];
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn rows8_q4_0_avx512_vnni<X: Q8_1Block>(
    rows: [&[u8]; Q8_TILE8_LANES],
    x: &[X],
) -> [f32; Q8_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let (c0, _) = r0.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let (c4, _) = r4.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let (c5, _) = r5.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let (c6, _) = r6.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let (c7, _) = r7.as_chunks::<RAW_Q4_0_BLOCK_BYTES>();
    let z512 = _mm512_setzero_si512();
    let mut acc: __m256 = _mm256_setzero_ps();

    for (idx, xb) in x.iter().enumerate() {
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
        let pf = idx + PREFETCH_BLOCKS;
        prefetch_blk(c0, pf);
        prefetch_blk(c1, pf);
        prefetch_blk(c2, pf);
        prefetch_blk(c3, pf);
        prefetch_blk(c4, pf);
        prefetch_blk(c5, pf);
        prefetch_blk(c6, pf);
        prefetch_blk(c7, pf);

        let act256: __m256i = cast::<[i8; Q8_BLOCK_ELEMS], __m256i>(*xb.qs());
        let act512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(act256), act256);
        let ((d0, w0), (d1, w1)) = (parse_q4_u8x32(b0), parse_q4_u8x32(b1));
        let ((d2, w2), (d3, w3)) = (parse_q4_u8x32(b2), parse_q4_u8x32(b3));
        let ((d4, w4), (d5, w5)) = (parse_q4_u8x32(b4), parse_q4_u8x32(b5));
        let ((d6, w6), (d7, w7)) = (parse_q4_u8x32(b6), parse_q4_u8x32(b7));

        let dp01 = _mm512_dpbusd_epi32(
            z512,
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1),
            act512,
        );
        let dp23 = _mm512_dpbusd_epi32(
            z512,
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w2), w3),
            act512,
        );
        let dp45 = _mm512_dpbusd_epi32(
            z512,
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w4), w5),
            act512,
        );
        let dp67 = _mm512_dpbusd_epi32(
            z512,
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w6), w7),
            act512,
        );

        let s0123 = hadd4_m256i(
            _mm512_castsi512_si256(dp01),
            _mm512_extracti64x4_epi64::<1>(dp01),
            _mm512_castsi512_si256(dp23),
            _mm512_extracti64x4_epi64::<1>(dp23),
        );
        let s4567 = hadd4_m256i(
            _mm512_castsi512_si256(dp45),
            _mm512_extracti64x4_epi64::<1>(dp45),
            _mm512_castsi512_si256(dp67),
            _mm512_extracti64x4_epi64::<1>(dp67),
        );
        let dots8 = _mm256_cvtepi32_ps(_mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(s0123),
            s4567,
        ));
        let corr = _mm256_fmadd_ps(
            dots8,
            _mm256_set1_ps(xb.d()),
            _mm256_set1_ps(-(ZERO_CODE_Q4_0 * xb.sum())),
        );
        let wd8 = _mm256_cvtph_ps(cast([d0, d1, d2, d3, d4, d5, d6, d7]));
        acc = _mm256_fmadd_ps(corr, wd8, acc);
    }
    cast(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn dot32_i8_avx2(w: __m256i, q0_16: __m256i, q1_16: __m256i) -> __m256i {
    let w0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
    let w1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w));
    _mm256_add_epi32(_mm256_madd_epi16(w0, q0_16), _mm256_madd_epi16(w1, q1_16))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn rows8_q8_0_avx2<X: Q8_1Block>(rows: [&[u8]; Q8_TILE8_LANES], x: &[X]) -> [f32; Q8_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let (c0, _) = r0.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c4, _) = r4.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c5, _) = r5.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c6, _) = r6.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c7, _) = r7.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let mut acc = _mm256_setzero_ps();
    for (idx, xb) in x.iter().enumerate() {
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
        let pf = idx + PREFETCH_BLOCKS;
        prefetch_blk(c0, pf);
        prefetch_blk(c1, pf);
        prefetch_blk(c2, pf);
        prefetch_blk(c3, pf);
        prefetch_blk(c4, pf);
        prefetch_blk(c5, pf);
        prefetch_blk(c6, pf);
        prefetch_blk(c7, pf);
        let q256: __m256i = cast::<[i8; Q8_BLOCK_ELEMS], __m256i>(*xb.qs());
        let q0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q256));
        let q1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q256));
        let ((d0, w0), (d1, w1)) = (parse_q8(b0), parse_q8(b1));
        let ((d2, w2), (d3, w3)) = (parse_q8(b2), parse_q8(b3));
        let ((d4, w4), (d5, w5)) = (parse_q8(b4), parse_q8(b5));
        let ((d6, w6), (d7, w7)) = (parse_q8(b6), parse_q8(b7));
        let s0123 = hadd4_m256i(
            dot32_i8_avx2(w0, q0, q1),
            dot32_i8_avx2(w1, q0, q1),
            dot32_i8_avx2(w2, q0, q1),
            dot32_i8_avx2(w3, q0, q1),
        );
        let s4567 = hadd4_m256i(
            dot32_i8_avx2(w4, q0, q1),
            dot32_i8_avx2(w5, q0, q1),
            dot32_i8_avx2(w6, q0, q1),
            dot32_i8_avx2(w7, q0, q1),
        );
        let dots8 = _mm256_cvtepi32_ps(_mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(s0123),
            s4567,
        ));
        let wd8 = _mm256_cvtph_ps(cast([d0, d1, d2, d3, d4, d5, d6, d7]));
        acc = _mm256_add_ps(
            acc,
            _mm256_mul_ps(_mm256_mul_ps(wd8, _mm256_set1_ps(xb.d())), dots8),
        );
    }
    cast(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn step_qmm_tok_avx2<X: Q8_1Block>(
    acc: __m128,
    ws: &[__m256i; TILE_LANES],
    wd4: __m128,
    xb: &X,
) -> __m128 {
    let [w0, w1, w2, w3] = *ws;
    let q256: __m256i = cast::<[i8; Q8_BLOCK_ELEMS], __m256i>(*xb.qs());
    let q0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q256));
    let q1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q256));
    let s0123 = hadd4_m256i(
        dot32_i8_avx2(w0, q0, q1),
        dot32_i8_avx2(w1, q0, q1),
        dot32_i8_avx2(w2, q0, q1),
        dot32_i8_avx2(w3, q0, q1),
    );
    let dots4 = _mm_cvtepi32_ps(s0123);
    _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(wd4, _mm_set1_ps(xb.d())), dots4))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn qmm_rows4_tok4_q8_0_avx2<X: Q8_1Block>(
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; Q8_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; Q8_GEMM_TOK_LANES],
) {
    let [r0, r1, r2, r3] = rows;
    let [x0_s, x1_s, x2_s, x3_s] = xs;
    let (c0, _) = r0.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let n_blocks = c0
        .len()
        .min(c1.len())
        .min(c2.len())
        .min(c3.len())
        .min(x0_s.len())
        .min(x1_s.len())
        .min(x2_s.len())
        .min(x3_s.len());
    let [init0, init1, init2, init3] = *acc;
    let mut a0: __m128 = cast(init0);
    let mut a1: __m128 = cast(init1);
    let mut a2: __m128 = cast(init2);
    let mut a3: __m128 = cast(init3);

    for idx in 0..n_blocks {
        let (Some(b0), Some(b1), Some(b2), Some(b3)) =
            (c0.get(idx), c1.get(idx), c2.get(idx), c3.get(idx))
        else {
            break;
        };
        let (Some(xt0), Some(xt1), Some(xt2), Some(xt3)) =
            (x0_s.get(idx), x1_s.get(idx), x2_s.get(idx), x3_s.get(idx))
        else {
            break;
        };
        let pf = idx + PREFETCH_BLOCKS;
        prefetch_blk(c0, pf);
        prefetch_blk(c1, pf);
        prefetch_blk(c2, pf);
        prefetch_blk(c3, pf);

        let ((d0, w0), (d1, w1)) = (parse_q8(b0), parse_q8(b1));
        let ((d2, w2), (d3, w3)) = (parse_q8(b2), parse_q8(b3));
        let ws = [w0, w1, w2, w3];
        let wd4 = _mm_cvtph_ps(cast([d0, d1, d2, d3, 0, 0, 0, 0]));

        a0 = step_qmm_tok_avx2(a0, &ws, wd4, xt0);
        a1 = step_qmm_tok_avx2(a1, &ws, wd4, xt1);
        a2 = step_qmm_tok_avx2(a2, &ws, wd4, xt2);
        a3 = step_qmm_tok_avx2(a3, &ws, wd4, xt3);
    }
    *acc = [cast(a0), cast(a1), cast(a2), cast(a3)];
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn dot1_q8_0_avx512_vnni<X: Q8_1Block>(row: &[u8], x: &[X]) -> f32 {
    let (wc, _) = row.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let ones8 = _mm256_set1_epi8(1);
    let bias16 = _mm256_set1_epi16(SIGN_BIAS_I16);
    let flip256 = _mm256_set1_epi8(SIGN_FLIP_I8);
    let z256 = _mm256_setzero_si256();
    let mut acc = 0.0f32;
    for (idx, (wb, xb)) in wc.iter().zip(x.iter()).enumerate() {
        prefetch_blk(wc, idx + PREFETCH_BLOCKS);
        let (d_bits, w256) = parse_q8(wb);
        let act256: __m256i = cast::<[i8; Q8_BLOCK_ELEMS], __m256i>(*xb.qs());
        let w_u = core::arch::x86_64::_mm256_xor_si256(w256, flip256);
        let mut dp = _mm256_sub_epi32(
            z256,
            _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act256), bias16),
        );
        // SAFETY: Runtime verified `avx512vl,avx512vnni`; EVEX `vpdpbusd` is register-only.
        unsafe {
            core::arch::asm!(
                "vpdpbusd {dp:y}, {wu:y}, {a:y}",
                dp = inout(ymm_reg) dp,
                wu = in(ymm_reg) w_u,
                a = in(ymm_reg) act256,
                options(pure, nomem, nostack),
            );
        }
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(dp),
            _mm256_extracti128_si256::<1>(dp),
        );
        let lanes: [i32; 4] = cast(sum128);
        let prod = lanes[0]
            .wrapping_add(lanes[1])
            .wrapping_add(lanes[2])
            .wrapping_add(lanes[3]);
        let wd_v: [f32; 4] = cast(_mm_cvtph_ps(cast([d_bits, 0, 0, 0, 0, 0, 0, 0])));
        acc += (wd_v[0] * xb.d()) * crate::blocks::i32_to_f32(prod);
    }
    acc
}

#[inline]
const fn has_avx512_vnni_f16c(feats: CpuFeatureSet) -> bool {
    feats.supports_tier(CpuKernelTier::Avx512Vnni)
        && feats.supports_tier(CpuKernelTier::Avx2Fma)
        && feats.f16c()
}

#[inline]
pub(super) fn try_rows8_q8_0<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; Q8_TILE8_LANES],
    x: &[X],
) -> Option<[f32; Q8_TILE8_LANES]> {
    let feats = CpuFeatureSet::detect();
    if tier == CpuKernelTier::Avx512Vnni && has_avx512_vnni_f16c(feats) {
        // SAFETY: Verified runtime `avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni`.
        return Some(unsafe { rows8_q8_0_avx512_vnni(rows, x) });
    }
    if matches!(tier, CpuKernelTier::Avx2Fma | CpuKernelTier::Avx512)
        && feats.supports_tier(CpuKernelTier::Avx2Fma)
        && feats.f16c()
    {
        // SAFETY: Verified runtime `avx2,fma,f16c`.
        return Some(unsafe { rows8_q8_0_avx2(rows, x) });
    }
    None
}

#[inline]
pub(super) fn try_rows4_q8_0<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[X],
) -> Option<[f32; TILE_LANES]> {
    let feats = CpuFeatureSet::detect();
    if tier == CpuKernelTier::Avx512Vnni && has_avx512_vnni_f16c(feats) {
        // SAFETY: Verified runtime `avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni`.
        return Some(unsafe { rows4_q8_0_avx512_vnni(rows, x) });
    }
    None
}

#[inline]
pub(super) fn try_qmm_rows4_tok4_q8_0_acc<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; Q8_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; Q8_GEMM_TOK_LANES],
) -> bool {
    let feats = CpuFeatureSet::detect();
    if tier == CpuKernelTier::Avx512Vnni && has_avx512_vnni_f16c(feats) {
        // SAFETY: Verified runtime `avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni`.
        unsafe { qmm_rows4_tok4_q8_0_avx512_vnni(rows, xs, acc) };
        return true;
    }
    if matches!(tier, CpuKernelTier::Avx2Fma | CpuKernelTier::Avx512)
        && feats.supports_tier(CpuKernelTier::Avx2Fma)
        && feats.f16c()
    {
        // SAFETY: Verified runtime `avx2,fma,f16c`.
        unsafe { qmm_rows4_tok4_q8_0_avx2(rows, xs, acc) };
        return true;
    }
    false
}

#[inline]
pub(super) fn try_dot1_q8_0<X: Q8_1Block>(tier: CpuKernelTier, row: &[u8], x: &[X]) -> Option<f32> {
    let feats = CpuFeatureSet::detect();
    if tier == CpuKernelTier::Avx512Vnni && has_avx512_vnni_f16c(feats) {
        // SAFETY: Verified runtime `avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni`.
        return Some(unsafe { dot1_q8_0_avx512_vnni(row, x) });
    }
    None
}

#[inline]
pub(super) fn try_rows8_q4_0<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; Q8_TILE8_LANES],
    x: &[X],
) -> Option<[f32; Q8_TILE8_LANES]> {
    let feats = CpuFeatureSet::detect();
    if tier == CpuKernelTier::Avx512Vnni && has_avx512_vnni_f16c(feats) {
        // SAFETY: Verified runtime `avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni`.
        return Some(unsafe { rows8_q4_0_avx512_vnni(rows, x) });
    }
    None
}

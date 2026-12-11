//! `x86_64` `AVX-512` (`W = 32` = `16 KiB` L1D strip) and `AVX2+FMA` (`W = 16` = `8 KiB` L1D strip)
//! single-pass-out Gated `DeltaNet` `S = 128`, L2-norm, and HC stream-mixing kernels (`L196.C`).

use core::arch::x86_64::{
    __m128, __m256, __m256d, __m512, __m512d, _mm_add_pd, _mm_add_ps, _mm256_add_pd, _mm256_add_ps,
    _mm256_castpd256_pd128, _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_cvtps_pd,
    _mm256_extractf128_pd, _mm256_extractf128_ps, _mm256_fmadd_pd, _mm256_fmadd_ps,
    _mm256_fnmadd_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_pd, _mm256_setzero_ps,
    _mm512_add_pd, _mm512_add_ps, _mm512_castpd512_pd256, _mm512_castps_si512,
    _mm512_castps512_ps256, _mm512_cvtps_pd, _mm512_extractf64x4_pd, _mm512_extracti64x4_epi64,
    _mm512_fmadd_pd, _mm512_fmadd_ps, _mm512_fnmadd_ps, _mm512_loadu_ps, _mm512_mul_ps,
    _mm512_set1_ps, _mm512_setzero_pd, _mm512_setzero_ps, _mm512_storeu_ps,
};

use bytemuck::cast;

use super::{
    GDN_FAST_STATE_DIM, GdnHeadStepParams, LANES_8, STRIP_16, apply_gdn_norm_gate_with_sum_sq,
    f64_to_f32_round, gdn_l2_norm_heads_portable, gdn_update_s128_portable,
    hc_mix_accum_stream_portable, hc_mix_streams_portable,
};
use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

const LANES_4: usize = 4;
const LANES_16: usize = 16;
const STRIP_32: usize = 32;

#[target_feature(enable = "avx2")]
#[inline]
fn reduce_ymm_pd(v: __m256d) -> f64 {
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd::<1>(v);
    let s2: [f64; 2] = cast(_mm_add_pd(lo, hi));
    s2[0] + s2[1]
}

#[target_feature(enable = "avx2")]
#[inline]
fn reduce_ymm_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s4: [f32; 4] = cast(_mm_add_ps(lo, hi));
    (s4[0] + s4[2]) + (s4[1] + s4[3])
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn accum_sq_ymm_pd(acc: __m256d, v: __m256) -> __m256d {
    let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
    let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
    _mm256_fmadd_pd(hi, hi, _mm256_fmadd_pd(lo, lo, acc))
}

#[target_feature(enable = "avx512f")]
#[inline]
fn load_m512(arr: &[f32; LANES_16]) -> __m512 {
    let ptr = arr.as_ptr();
    // SAFETY: `arr` is a valid fixed-size `[f32; 16]` reference (`64 B` readable).
    unsafe { _mm512_loadu_ps(ptr) }
}

#[target_feature(enable = "avx512f")]
#[inline]
fn store_m512(v: __m512) -> [f32; LANES_16] {
    let mut out = [0.0f32; LANES_16];
    let ptr = out.as_mut_ptr();
    // SAFETY: `out` is a valid writable `[f32; 16]` stack buffer (`64 B`).
    unsafe { _mm512_storeu_ps(ptr, v) };
    out
}

#[inline]
fn pick_strip<const S: usize>(row: &[[f32; STRIP_32]; 4]) -> &[[f32; LANES_16]; 2] {
    let [c0, c1, c2, c3] = row;
    bytemuck::cast_ref(match S {
        0 => c0,
        1 => c1,
        2 => c2,
        _ => c3,
    })
}

#[inline]
fn pick_strip_mut<const S: usize>(row: &mut [[f32; STRIP_32]; 4]) -> &mut [[f32; LANES_16]; 2] {
    let [c0, c1, c2, c3] = row;
    bytemuck::cast_mut(match S {
        0 => c0,
        1 => c1,
        2 => c2,
        _ => c3,
    })
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
fn update_strip32_avx512<const S: usize>(
    rows: &mut [[[f32; STRIP_32]; 4]],
    kh: &[f32; GDN_FAST_STATE_DIM],
    qh: &[f32; GDN_FAST_STATE_DIM],
    vs: &[f32; STRIP_32],
    consts: (__m512, __m512, __m512),
    ys: &mut [f32; STRIP_32],
) -> __m512d {
    let (dec_v, beta_v, qk_v) = consts;
    let z = _mm512_setzero_ps();
    let (mut k_even0, mut k_even1, mut k_odd0, mut k_odd1) = (z, z, z, z);
    let (mut q_even0, mut q_even1, mut q_odd0, mut q_odd1) = (z, z, z, z);
    let (row_pairs, _) = rows.as_chunks_mut::<2>();
    let (k_pairs, _) = kh.as_chunks::<2>();
    let (q_pairs, _) = qh.as_chunks::<2>();
    for (([r0, r1], &[k0, k1]), &[q0, q1]) in row_pairs.iter().zip(k_pairs).zip(q_pairs) {
        let [a0, a1] = pick_strip::<S>(r0);
        let [b0, b1] = pick_strip::<S>(r1);
        let (sa0, sa1, sb0, sb1) = (load_m512(a0), load_m512(a1), load_m512(b0), load_m512(b1));
        let (kv0, qv0) = (_mm512_set1_ps(k0), _mm512_set1_ps(q0));
        let (kv1, qv1) = (_mm512_set1_ps(k1), _mm512_set1_ps(q1));
        k_even0 = _mm512_fmadd_ps(sa0, kv0, k_even0);
        k_even1 = _mm512_fmadd_ps(sa1, kv0, k_even1);
        q_even0 = _mm512_fmadd_ps(sa0, qv0, q_even0);
        q_even1 = _mm512_fmadd_ps(sa1, qv0, q_even1);
        k_odd0 = _mm512_fmadd_ps(sb0, kv1, k_odd0);
        k_odd1 = _mm512_fmadd_ps(sb1, kv1, k_odd1);
        q_odd0 = _mm512_fmadd_ps(sb0, qv1, q_odd0);
        q_odd1 = _mm512_fmadd_ps(sb1, qv1, q_odd1);
    }
    let [v0, v1]: [[f32; LANES_16]; 2] = cast(*vs);
    let dl0 = _mm512_mul_ps(
        _mm512_fnmadd_ps(dec_v, _mm512_add_ps(k_even0, k_odd0), load_m512(&v0)),
        beta_v,
    );
    let dl1 = _mm512_mul_ps(
        _mm512_fnmadd_ps(dec_v, _mm512_add_ps(k_even1, k_odd1), load_m512(&v1)),
        beta_v,
    );
    let out0 = _mm512_fmadd_ps(
        qk_v,
        dl0,
        _mm512_mul_ps(dec_v, _mm512_add_ps(q_even0, q_odd0)),
    );
    let out1 = _mm512_fmadd_ps(
        qk_v,
        dl1,
        _mm512_mul_ps(dec_v, _mm512_add_ps(q_even1, q_odd1)),
    );
    *ys = cast([store_m512(out0), store_m512(out1)]);
    for ([r0, r1], &[k0, k1]) in row_pairs.iter_mut().zip(k_pairs) {
        let [a0, a1] = pick_strip_mut::<S>(r0);
        let [b0, b1] = pick_strip_mut::<S>(r1);
        let (kv0, kv1) = (_mm512_set1_ps(k0), _mm512_set1_ps(k1));
        *a0 = store_m512(_mm512_fmadd_ps(
            kv0,
            dl0,
            _mm512_mul_ps(load_m512(a0), dec_v),
        ));
        *a1 = store_m512(_mm512_fmadd_ps(
            kv0,
            dl1,
            _mm512_mul_ps(load_m512(a1), dec_v),
        ));
        *b0 = store_m512(_mm512_fmadd_ps(
            kv1,
            dl0,
            _mm512_mul_ps(load_m512(b0), dec_v),
        ));
        *b1 = store_m512(_mm512_fmadd_ps(
            kv1,
            dl1,
            _mm512_mul_ps(load_m512(b1), dec_v),
        ));
    }
    accum_sq_zmm_pd(accum_sq_zmm_pd(_mm512_setzero_pd(), out0), out1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn reduce_zmm_ps(v: __m512) -> f32 {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(v)));
    reduce_ymm_ps(_mm256_add_ps(lo, hi))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn reduce_zmm_pd(v: __m512d) -> f64 {
    let lo = _mm512_castpd512_pd256(v);
    let hi = _mm512_extractf64x4_pd::<1>(v);
    reduce_ymm_pd(_mm256_add_pd(lo, hi))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
fn accum_sq_zmm_pd(acc: __m512d, v: __m512) -> __m512d {
    let lower_pd = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
    let upper_f32 = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(v)));
    let upper_pd = _mm512_cvtps_pd(upper_f32);
    _mm512_fmadd_pd(upper_pd, upper_pd, _mm512_fmadd_pd(lower_pd, lower_pd, acc))
}

#[target_feature(enable = "avx2,fma")]
fn update_s128_avx2(state_h: &mut [f32], p: GdnHeadStepParams<'_>, y_h: &mut [f32]) {
    let (Some(st_mat), Some(qh), Some(kh), Some(vh), Some(zh), Some(yh)) = (
        state_h.first_chunk_mut::<{ GDN_FAST_STATE_DIM * GDN_FAST_STATE_DIM }>(),
        p.q_h.first_chunk::<GDN_FAST_STATE_DIM>(),
        p.k_h.first_chunk::<GDN_FAST_STATE_DIM>(),
        p.v_h.first_chunk::<GDN_FAST_STATE_DIM>(),
        p.z_h.first_chunk::<GDN_FAST_STATE_DIM>(),
        y_h.first_chunk_mut::<GDN_FAST_STATE_DIM>(),
    ) else {
        return;
    };

    // 1. Scalar `qk_dot = q · k` once per head (16 YMM FMAs).
    let (qc, _) = qh.as_chunks::<LANES_8>();
    let (kc, _) = kh.as_chunks::<LANES_8>();
    let mut qk_acc = _mm256_setzero_ps();
    for (q8, k8) in qc.iter().zip(kc.iter()) {
        qk_acc = _mm256_fmadd_ps(cast(*q8), cast(*k8), qk_acc);
    }
    let qk_v = _mm256_set1_ps(reduce_ymm_ps(qk_acc));
    let dec_v = _mm256_set1_ps(p.dec);
    let beta_v = _mm256_set1_ps(p.beta);
    let z = _mm256_setzero_ps();

    // 2. 8 L1D-resident strips of `W = 16` columns (`128 × 16 × 4 B = 8 KiB` << `32 KiB` L1D).
    //    Pass 1 uses 8 YMMs (`sk0, sk1, sq0, sq1, kv, qv, s0, s1`) <= 16 (zero spills!).
    let (rows, _) = st_mat.as_chunks_mut::<GDN_FAST_STATE_DIM>();
    let (v_strips, _) = vh.as_chunks::<STRIP_16>();
    let (y_strips, _) = yh.as_chunks_mut::<STRIP_16>();
    let mut ss_acc = _mm256_setzero_pd();

    for (strip_idx, (vs, ys)) in v_strips.iter().zip(y_strips.iter_mut()).enumerate() {
        let col_off = strip_idx * STRIP_16;
        let (mut sk0, mut sk1, mut sq0, mut sq1) = (z, z, z, z);
        for ((&ki, &qi), row) in kh.iter().zip(qh.iter()).zip(rows.iter()) {
            if let Some(([c0, c1], _)) = row
                .get(col_off..col_off + STRIP_16)
                .map(|s| s.as_chunks::<LANES_8>())
            {
                let (s0, s1): (__m256, __m256) = (cast(*c0), cast(*c1));
                let kv = _mm256_set1_ps(ki);
                let qv = _mm256_set1_ps(qi);
                sk0 = _mm256_fmadd_ps(s0, kv, sk0);
                sk1 = _mm256_fmadd_ps(s1, kv, sk1);
                sq0 = _mm256_fmadd_ps(s0, qv, sq0);
                sq1 = _mm256_fmadd_ps(s1, qv, sq1);
            }
        }
        let [v0, v1]: [[f32; LANES_8]; 2] = cast(*vs);
        let dl0 = _mm256_mul_ps(_mm256_fnmadd_ps(dec_v, sk0, cast(v0)), beta_v);
        let dl1 = _mm256_mul_ps(_mm256_fnmadd_ps(dec_v, sk1, cast(v1)), beta_v);
        let out0 = _mm256_fmadd_ps(qk_v, dl0, _mm256_mul_ps(dec_v, sq0));
        let out1 = _mm256_fmadd_ps(qk_v, dl1, _mm256_mul_ps(dec_v, sq1));
        ss_acc = accum_sq_ymm_pd(accum_sq_ymm_pd(ss_acc, out0), out1);
        *ys = cast([
            cast::<__m256, [f32; LANES_8]>(out0),
            cast::<__m256, [f32; LANES_8]>(out1),
        ]);

        // Pass 2 updates `S` in-place directly inside hot L1D cache (`8 KiB` working set).
        for (&ki, row) in kh.iter().zip(rows.iter_mut()) {
            if let Some(([c0, c1], _)) = row
                .get_mut(col_off..col_off + STRIP_16)
                .map(|s| s.as_chunks_mut::<LANES_8>())
            {
                let kv = _mm256_set1_ps(ki);
                *c0 = cast(_mm256_fmadd_ps(kv, dl0, _mm256_mul_ps(cast(*c0), dec_v)));
                *c1 = cast(_mm256_fmadd_ps(kv, dl1, _mm256_mul_ps(cast(*c1), dec_v)));
            }
        }
    }
    apply_gdn_norm_gate_with_sum_sq(yh, zh, p.ssm_norm_bytes, p.eps, reduce_ymm_pd(ss_acc));
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn update_s128_avx512(state_h: &mut [f32], p: GdnHeadStepParams<'_>, y_h: &mut [f32]) {
    let (Some(st_mat), Some(qh), Some(kh), Some(vh), Some(zh), Some(yh)) = (
        state_h.first_chunk_mut::<{ GDN_FAST_STATE_DIM * GDN_FAST_STATE_DIM }>(),
        p.q_h.first_chunk::<GDN_FAST_STATE_DIM>(),
        p.k_h.first_chunk::<GDN_FAST_STATE_DIM>(),
        p.v_h.first_chunk::<GDN_FAST_STATE_DIM>(),
        p.z_h.first_chunk::<GDN_FAST_STATE_DIM>(),
        y_h.first_chunk_mut::<GDN_FAST_STATE_DIM>(),
    ) else {
        return;
    };

    // 1. Scalar `qk_dot = q · k` once per head (8 ZMM FMAs = 4 cycles!).
    let (qc, _) = qh.as_chunks::<LANES_16>();
    let (kc, _) = kh.as_chunks::<LANES_16>();
    let mut qk_acc = _mm512_setzero_ps();
    for (q16, k16) in qc.iter().zip(kc.iter()) {
        qk_acc = _mm512_fmadd_ps(load_m512(q16), load_m512(k16), qk_acc);
    }
    let consts = (
        _mm512_set1_ps(p.dec),
        _mm512_set1_ps(p.beta),
        _mm512_set1_ps(reduce_zmm_ps(qk_acc)),
    );
    let (strips, _) = st_mat.as_chunks_mut::<STRIP_32>();
    let (rows, _) = strips.as_chunks_mut::<4>();
    let ([v0, v1, v2, v3], _) = vh.as_chunks::<STRIP_32>() else {
        return;
    };
    let ([y0, y1, y2, y3], _) = yh.as_chunks_mut::<STRIP_32>() else {
        return;
    };
    let s0 = update_strip32_avx512::<0>(rows, kh, qh, v0, consts, y0);
    let s1 = update_strip32_avx512::<1>(rows, kh, qh, v1, consts, y1);
    let s2 = update_strip32_avx512::<2>(rows, kh, qh, v2, consts, y2);
    let s3 = update_strip32_avx512::<3>(rows, kh, qh, v3, consts, y3);
    let ss_tot = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
    apply_gdn_norm_gate_with_sum_sq(yh, zh, p.ssm_norm_bytes, p.eps, reduce_zmm_pd(ss_tot));
}

#[target_feature(enable = "avx2,fma")]
fn l2_norm_avx2(data: &mut [f32], rows: usize, cols: usize, eps: f32, post_scale: f32) {
    let eps_d = f64::from(eps);
    for row in data.chunks_exact_mut(cols).take(rows) {
        let (c4, rem4) = row.as_chunks::<LANES_4>();
        let mut acc = _mm256_setzero_pd();
        for chunk in c4 {
            let v4: __m128 = cast(*chunk);
            let vd = _mm256_cvtps_pd(v4);
            acc = _mm256_fmadd_pd(vd, vd, acc);
        }
        let mut ss = reduce_ymm_pd(acc);
        for &rv in rem4 {
            let vd = f64::from(rv);
            ss += vd * vd;
        }
        let scale = f64_to_f32_round(1.0 / (ss + eps_d).sqrt()) * post_scale;
        let sv = _mm256_set1_ps(scale);
        let (c8, rem8) = row.as_chunks_mut::<LANES_8>();
        for chunk in c8 {
            *chunk = cast(_mm256_mul_ps(cast(*chunk), sv));
        }
        for rv in rem8 {
            *rv *= scale;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn l2_norm_avx512(data: &mut [f32], rows: usize, cols: usize, eps: f32, post_scale: f32) {
    let eps_d = f64::from(eps);
    for row in data.chunks_exact_mut(cols).take(rows) {
        let (c8, rem8) = row.as_chunks::<LANES_8>();
        let mut acc = _mm512_setzero_pd();
        for chunk in c8 {
            let v8: __m256 = cast(*chunk);
            let vd = _mm512_cvtps_pd(v8);
            acc = _mm512_fmadd_pd(vd, vd, acc);
        }
        let mut ss = reduce_zmm_pd(acc);
        for &rv in rem8 {
            let vd = f64::from(rv);
            ss += vd * vd;
        }
        let scale = f64_to_f32_round(1.0 / (ss + eps_d).sqrt()) * post_scale;
        let sv = _mm512_set1_ps(scale);
        let (c16, rem16) = row.as_chunks_mut::<LANES_16>();
        for chunk in c16 {
            *chunk = store_m512(_mm512_mul_ps(load_m512(chunk), sv));
        }
        for rv in rem16 {
            *rv *= scale;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn hc_mix_accum_avx2(xn_s: &[f32], up_s: &[f32], inv_hc: f32, acc: &mut [f32]) {
    hc_mix_accum_stream_portable(xn_s, up_s, inv_hc, acc);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn hc_mix_accum_avx512(xn_s: &[f32], up_s: &[f32], inv_hc: f32, acc: &mut [f32]) {
    hc_mix_accum_stream_portable(xn_s, up_s, inv_hc, acc);
}

#[target_feature(enable = "avx2,fma")]
fn hc_mix_avx2(
    xn: &[f32],
    up: &[f32],
    streams: usize,
    width: usize,
    inv_hc: f32,
    mixed_out: &mut [f32],
) {
    hc_mix_streams_portable(xn, up, streams, width, inv_hc, mixed_out);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
fn hc_mix_avx512(
    xn: &[f32],
    up: &[f32],
    streams: usize,
    width: usize,
    inv_hc: f32,
    mixed_out: &mut [f32],
) {
    hc_mix_streams_portable(xn, up, streams, width, inv_hc, mixed_out);
}

#[inline]
pub(super) fn update_for_tier(
    tier: CpuKernelTier,
    state_h: &mut [f32],
    p: GdnHeadStepParams<'_>,
    y_h: &mut [f32],
) {
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { update_s128_avx512(state_h, p, y_h) };
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { update_s128_avx2(state_h, p, y_h) };
        }
        _ => gdn_update_s128_portable(state_h, p, y_h),
    }
}

#[inline]
pub(super) fn l2_norm_for_tier(
    tier: CpuKernelTier,
    data: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
    post_scale: f32,
) {
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { l2_norm_avx512(data, rows, cols, eps, post_scale) };
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { l2_norm_avx2(data, rows, cols, eps, post_scale) };
        }
        _ => gdn_l2_norm_heads_portable(data, rows, cols, eps, post_scale),
    }
}

#[inline]
pub(super) fn hc_mix_accum_for_tier(
    tier: CpuKernelTier,
    xn_s: &[f32],
    up_s: &[f32],
    inv_hc: f32,
    acc: &mut [f32],
) {
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { hc_mix_accum_avx512(xn_s, up_s, inv_hc, acc) };
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { hc_mix_accum_avx2(xn_s, up_s, inv_hc, acc) };
        }
        _ => hc_mix_accum_stream_portable(xn_s, up_s, inv_hc, acc),
    }
}

#[inline]
pub(super) fn hc_mix_for_tier(
    tier: CpuKernelTier,
    xn: &[f32],
    up: &[f32],
    streams: usize,
    width: usize,
    inv_hc: f32,
    mixed_out: &mut [f32],
) {
    let feats = CpuFeatureSet::detect();
    match tier {
        CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
        {
            // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
            unsafe { hc_mix_avx512(xn, up, streams, width, inv_hc, mixed_out) };
        }
        CpuKernelTier::Avx2Fma
        | CpuKernelTier::AvxVnni
        | CpuKernelTier::Avx512
        | CpuKernelTier::Avx512Vnni
            if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
        {
            // SAFETY: Verified runtime support for `avx2,fma`.
            unsafe { hc_mix_avx2(xn, up, streams, width, inv_hc, mixed_out) };
        }
        _ => hc_mix_streams_portable(xn, up, streams, width, inv_hc, mixed_out),
    }
}

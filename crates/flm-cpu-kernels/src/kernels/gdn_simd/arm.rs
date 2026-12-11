//! `AArch64` ARM `NEON` (`W = 16` = `8 KiB` L1D strip) single-pass-out Gated `DeltaNet` `S = 128`,
//! `f64` L2-norm, and HC stream-mixing kernels (`L196.C`).

use core::arch::aarch64::{
    float32x4_t, float64x2_t, vcvt_f64_f32, vcvt_high_f64_f32, vdupq_n_f32, vdupq_n_f64, vfmaq_f32,
    vfmaq_f64, vfmsq_f32, vget_low_f32, vmulq_f32,
};

use bytemuck::cast;

use super::{
    GDN_FAST_STATE_DIM, GdnHeadStepParams, STRIP_16, apply_gdn_norm_gate_with_sum_sq,
    f64_to_f32_round, gdn_l2_norm_heads_portable, gdn_update_s128_portable,
    hc_mix_accum_stream_portable, hc_mix_streams_portable,
};
use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

const LANES_4: usize = 4;

#[target_feature(enable = "neon")]
#[inline]
fn accum_sq_v4(acc: float64x2_t, v: float32x4_t) -> float64x2_t {
    let lo = vcvt_f64_f32(vget_low_f32(v));
    let hi = vcvt_high_f64_f32(v);
    vfmaq_f64(vfmaq_f64(acc, lo, lo), hi, hi)
}

#[target_feature(enable = "neon")]
#[inline]
fn reduce_v2_f64(v: float64x2_t) -> f64 {
    let a: [f64; 2] = cast(v);
    a[0] + a[1]
}

#[target_feature(enable = "neon")]
#[inline]
fn reduce_v4_f32(v: float32x4_t) -> f32 {
    let a: [f32; LANES_4] = cast(v);
    (a[0] + a[2]) + (a[1] + a[3])
}

#[target_feature(enable = "neon")]
fn update_s128_neon(state_h: &mut [f32], p: GdnHeadStepParams<'_>, y_h: &mut [f32]) {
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

    let (qc, _) = qh.as_chunks::<LANES_4>();
    let (kc, _) = kh.as_chunks::<LANES_4>();
    let z = vdupq_n_f32(0.0);
    let mut qk_acc = z;
    for (q4, k4) in qc.iter().zip(kc.iter()) {
        qk_acc = vfmaq_f32(qk_acc, cast(*q4), cast(*k4));
    }
    let qk_v = vdupq_n_f32(reduce_v4_f32(qk_acc));
    let dec_v = vdupq_n_f32(p.dec);
    let beta_v = vdupq_n_f32(p.beta);

    // 8 L1D-resident strips of `W = 16` floats (`8 KiB` << L1D; 14 NEON `v` regs <= 32, zero spills).
    let (rows, _) = st_mat.as_chunks_mut::<GDN_FAST_STATE_DIM>();
    let (v_strips, _) = vh.as_chunks::<STRIP_16>();
    let (y_strips, _) = yh.as_chunks_mut::<STRIP_16>();
    let mut ss_acc = vdupq_n_f64(0.0);

    for (strip_idx, (vs, ys)) in v_strips.iter().zip(y_strips.iter_mut()).enumerate() {
        let col_off = strip_idx * STRIP_16;
        let (mut sk0, mut sk1, mut sk2, mut sk3) = (z, z, z, z);
        let (mut sq0, mut sq1, mut sq2, mut sq3) = (z, z, z, z);
        for ((&ki, &qi), row) in kh.iter().zip(qh.iter()).zip(rows.iter()) {
            if let Some(([c0, c1, c2, c3], _)) = row
                .get(col_off..col_off + STRIP_16)
                .map(|s| s.as_chunks::<LANES_4>())
            {
                let (s0, s1, s2, s3): (float32x4_t, float32x4_t, float32x4_t, float32x4_t) =
                    (cast(*c0), cast(*c1), cast(*c2), cast(*c3));
                let kv = vdupq_n_f32(ki);
                let qv = vdupq_n_f32(qi);
                sk0 = vfmaq_f32(sk0, s0, kv);
                sk1 = vfmaq_f32(sk1, s1, kv);
                sk2 = vfmaq_f32(sk2, s2, kv);
                sk3 = vfmaq_f32(sk3, s3, kv);
                sq0 = vfmaq_f32(sq0, s0, qv);
                sq1 = vfmaq_f32(sq1, s1, qv);
                sq2 = vfmaq_f32(sq2, s2, qv);
                sq3 = vfmaq_f32(sq3, s3, qv);
            }
        }
        let [v0, v1, v2, v3]: [[f32; LANES_4]; 4] = cast(*vs);
        let dl0 = vmulq_f32(vfmsq_f32(cast(v0), dec_v, sk0), beta_v);
        let dl1 = vmulq_f32(vfmsq_f32(cast(v1), dec_v, sk1), beta_v);
        let dl2 = vmulq_f32(vfmsq_f32(cast(v2), dec_v, sk2), beta_v);
        let dl3 = vmulq_f32(vfmsq_f32(cast(v3), dec_v, sk3), beta_v);
        let o0 = vfmaq_f32(vmulq_f32(dec_v, sq0), qk_v, dl0);
        let o1 = vfmaq_f32(vmulq_f32(dec_v, sq1), qk_v, dl1);
        let o2 = vfmaq_f32(vmulq_f32(dec_v, sq2), qk_v, dl2);
        let o3 = vfmaq_f32(vmulq_f32(dec_v, sq3), qk_v, dl3);
        ss_acc = accum_sq_v4(
            accum_sq_v4(accum_sq_v4(accum_sq_v4(ss_acc, o0), o1), o2),
            o3,
        );
        *ys = cast([
            cast::<float32x4_t, [f32; LANES_4]>(o0),
            cast::<float32x4_t, [f32; LANES_4]>(o1),
            cast::<float32x4_t, [f32; LANES_4]>(o2),
            cast::<float32x4_t, [f32; LANES_4]>(o3),
        ]);

        for (&ki, row) in kh.iter().zip(rows.iter_mut()) {
            if let Some(([c0, c1, c2, c3], _)) = row
                .get_mut(col_off..col_off + STRIP_16)
                .map(|s| s.as_chunks_mut::<LANES_4>())
            {
                let kv = vdupq_n_f32(ki);
                *c0 = cast(vfmaq_f32(vmulq_f32(cast(*c0), dec_v), kv, dl0));
                *c1 = cast(vfmaq_f32(vmulq_f32(cast(*c1), dec_v), kv, dl1));
                *c2 = cast(vfmaq_f32(vmulq_f32(cast(*c2), dec_v), kv, dl2));
                *c3 = cast(vfmaq_f32(vmulq_f32(cast(*c3), dec_v), kv, dl3));
            }
        }
    }
    apply_gdn_norm_gate_with_sum_sq(yh, zh, p.ssm_norm_bytes, p.eps, reduce_v2_f64(ss_acc));
}

#[target_feature(enable = "neon")]
fn l2_norm_neon(data: &mut [f32], rows: usize, cols: usize, eps: f32, post_scale: f32) {
    let eps_d = f64::from(eps);
    for row in data.chunks_exact_mut(cols).take(rows) {
        let (c4, rem4) = row.as_chunks::<LANES_4>();
        let mut acc = vdupq_n_f64(0.0);
        for chunk in c4 {
            acc = accum_sq_v4(acc, cast(*chunk));
        }
        let mut ss = reduce_v2_f64(acc);
        for &rv in rem4 {
            let vd = f64::from(rv);
            ss += vd * vd;
        }
        let scale = f64_to_f32_round(1.0 / (ss + eps_d).sqrt()) * post_scale;
        let sv = vdupq_n_f32(scale);
        let (cm4, rem_m4) = row.as_chunks_mut::<LANES_4>();
        for chunk in cm4 {
            *chunk = cast(vmulq_f32(cast(*chunk), sv));
        }
        for rv in rem_m4 {
            *rv *= scale;
        }
    }
}

#[target_feature(enable = "neon")]
fn hc_mix_accum_neon(xn_s: &[f32], up_s: &[f32], inv_hc: f32, acc: &mut [f32]) {
    hc_mix_accum_stream_portable(xn_s, up_s, inv_hc, acc);
}

#[target_feature(enable = "neon")]
fn hc_mix_neon(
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
    if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { update_s128_neon(state_h, p, y_h) };
    } else {
        gdn_update_s128_portable(state_h, p, y_h);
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
    if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { l2_norm_neon(data, rows, cols, eps, post_scale) };
    } else {
        gdn_l2_norm_heads_portable(data, rows, cols, eps, post_scale);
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
    if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { hc_mix_accum_neon(xn_s, up_s, inv_hc, acc) };
    } else {
        hc_mix_accum_stream_portable(xn_s, up_s, inv_hc, acc);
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
    if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { hc_mix_neon(xn, up, streams, width, inv_hc, mixed_out) };
    } else {
        hc_mix_streams_portable(xn, up, streams, width, inv_hc, mixed_out);
    }
}

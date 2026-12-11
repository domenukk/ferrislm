//! Hardware-dispatched L1D-tiled Gated `DeltaNet` (`GDN`) `S = 128` head recurrence, SIMD head
//! L2-normalization, and Hyper-Connection stream-mixing kernels (`L195.C`, `L196.C`).
//!
//! Uses the exact algebraic identity `out = dec * (S^T q) + (q · k) * delta` with L1D-sized column
//! strips (`W = 32` = `16 KiB` on `Avx512`, `W = 16` = `8 KiB` on `Avx2Fma` / `Neon` / `Portable`):
//! 1. Precompute scalar `qk_dot = q · k` once per head (`128` FMAs).
//! 2. Pass 1 reads each `128 × W` strip into L1D (zero writes) while accumulating `sk = S^T k` and
//!    `sq = S^T q` simultaneously, then forms `delta = beta * (v - dec * sk)` and
//!    `out = dec * sq + qk_dot * delta` in one FMA while accumulating `out^2` in registers.
//! 3. Pass 2 updates `S = dec * S + k ⊗ delta` directly inside hot L1D cache (zero L2/L3 re-fetch),
//!    followed by fused `RMSNorm` + `sigmoid(z)` gating.

#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "x86_64")]
mod x86;

use wide::{f32x8, f64x4};

use crate::{kernels::avx2_math::exp_lanes, tier::CpuKernelTier};

/// Fast-path state dimension `S = 128` of 48-layer `qwen4exp` (`Edge0-120B` / `Edge0-145B`).
pub const GDN_FAST_STATE_DIM: usize = 128;
pub(super) const STRIP_16: usize = 16;
pub(super) const LANES_8: usize = 8;
const LANES_4: usize = 4;
pub(super) const F32_BYTES: usize = 4;
pub(super) const INV_128_F64: f64 = 1.0 / 128.0;

/// Per-head inputs for [`gdn_update_head_s128_for_tier`] and [`gdn_update_head_s128_scalar`].
#[derive(Clone, Copy, Debug)]
pub struct GdnHeadStepParams<'a> {
    /// L2-normalized query slice (`[128]`).
    pub q_h: &'a [f32],
    /// L2-normalized key slice (`[128]`).
    pub k_h: &'a [f32],
    /// Post-conv `SiLU` value slice (`[128]`).
    pub v_h: &'a [f32],
    /// Output gate slice (`[128]`).
    pub z_h: &'a [f32],
    /// Exponential state decay factor `exp(softplus(alpha + dt_bias) * a)`.
    pub dec: f32,
    /// Sigmoid update rate `sigmoid(beta)`.
    pub beta: f32,
    /// Little-endian `f32` `ssm_norm` weight bytes (`128 * 4` B).
    pub ssm_norm_bytes: &'a [u8],
    /// `RMSNorm` epsilon.
    pub eps: f32,
}

#[inline]
pub(super) fn f64_to_f32_round(v: f64) -> f32 {
    let bits = v.to_bits();
    let sign = ((bits >> 63) & 1) != 0;
    let exp_raw = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp_raw == 0x7FF {
        return if frac != 0 {
            f32::NAN
        } else if sign {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if exp_raw == 0 && frac == 0 {
        return if sign { -0.0 } else { 0.0 };
    }
    let sign_bit = u32::from(sign) << 31;
    let exp32 = exp_raw - 1023 + 127;
    if exp32 >= 255 {
        return f32::from_bits(sign_bit | 0x7F80_0000);
    }
    if exp32 <= 0 {
        if exp32 < -23 {
            return f32::from_bits(sign_bit);
        }
        let full_mant = (1u64 << 52) | frac;
        let shift = (1 - exp32).cast_unsigned() + 29;
        let shifted = full_mant >> shift;
        let rem_mask = (1u64 << shift) - 1;
        let half = 1u64 << (shift - 1);
        let rem = full_mant & rem_mask;
        let round_up = rem > half || (rem == half && (shifted & 1) == 1);
        let m32 = u32::try_from(shifted).unwrap_or(0) + u32::from(round_up);
        return f32::from_bits(sign_bit + m32);
    }
    let m_top = u32::try_from(frac >> 29).unwrap_or(0);
    let rem = frac & ((1u64 << 29) - 1);
    let half = 1u64 << 28;
    let round_up = rem > half || (rem == half && (m_top & 1) == 1);
    let base = sign_bit | (exp32.cast_unsigned() << 23) | m_top;
    f32::from_bits(base + u32::from(round_up))
}

#[inline]
pub(super) fn sigmoid_lanes(u: f32x8) -> f32x8 {
    f32x8::ONE / (f32x8::ONE + exp_lanes(-u))
}

#[inline]
pub(super) fn apply_gdn_norm_gate_with_sum_sq(
    y_h: &mut [f32; GDN_FAST_STATE_DIM],
    z_h: &[f32; GDN_FAST_STATE_DIM],
    ssm_norm_bytes: &[u8],
    eps: f32,
    sum_sq: f64,
) {
    let inv_rms = f64_to_f32_round(1.0 / (sum_sq * INV_128_F64 + f64::from(eps)).sqrt());
    let inv_v = f32x8::splat(inv_rms);
    let (y_chunks, _) = y_h.as_chunks_mut::<LANES_8>();
    let (z_chunks, _) = z_h.as_chunks::<LANES_8>();
    let (w_quads, _) = ssm_norm_bytes.as_chunks::<F32_BYTES>();
    let (w_chunks8, _) = w_quads.as_chunks::<LANES_8>();
    for ((yc, zc), wc) in y_chunks
        .iter_mut()
        .zip(z_chunks.iter())
        .zip(w_chunks8.iter())
    {
        let wv = f32x8::new(wc.map(f32::from_le_bytes));
        let sig = sigmoid_lanes(f32x8::new(*zc));
        *yc = ((f32x8::new(*yc) * inv_v) * wv * sig).to_array();
    }
}

#[inline]
pub(super) fn sum_sq_f32x8_as_f64(v: f32x8) -> f64 {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = v.to_array();
    let d0 = f64x4::new([f64::from(a0), f64::from(a1), f64::from(a2), f64::from(a3)]);
    let d1 = f64x4::new([f64::from(a4), f64::from(a5), f64::from(a6), f64::from(a7)]);
    let s = d0.mul_add(d0, d1 * d1).to_array();
    (s[0] + s[2]) + (s[1] + s[3])
}

#[inline]
pub(super) fn qk_dot_s128_portable(
    qh: &[f32; GDN_FAST_STATE_DIM],
    kh: &[f32; GDN_FAST_STATE_DIM],
) -> f32 {
    let (qc, _) = qh.as_chunks::<LANES_8>();
    let (kc, _) = kh.as_chunks::<LANES_8>();
    let mut acc = f32x8::ZERO;
    for (q8, k8) in qc.iter().zip(kc.iter()) {
        acc = f32x8::new(*q8).mul_add(f32x8::new(*k8), acc);
    }
    let a = acc.to_array();
    ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]))
}

/// Pure scalar `S = 128` GDN head update reference.
pub fn gdn_update_head_s128_scalar(state_h: &mut [f32], p: GdnHeadStepParams<'_>, y_h: &mut [f32]) {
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
    let mut sk = [0.0f32; GDN_FAST_STATE_DIM];
    let (rows, _) = st_mat.as_chunks_mut::<GDN_FAST_STATE_DIM>();
    for (&ki, row) in kh.iter().zip(rows.iter_mut()) {
        for (sk_j, st_j) in sk.iter_mut().zip(row.iter_mut()) {
            let decayed = *st_j * p.dec;
            *st_j = decayed;
            *sk_j = decayed.mul_add(ki, *sk_j);
        }
    }
    let mut delta = [0.0f32; GDN_FAST_STATE_DIM];
    for ((dj, &vj), &sk_j) in delta.iter_mut().zip(vh.iter()).zip(sk.iter()) {
        *dj = (vj - sk_j) * p.beta;
    }
    yh.fill(0.0);
    for ((&ki, &qi), row) in kh.iter().zip(qh.iter()).zip(rows.iter_mut()) {
        for ((st_j, &dj), yj) in row.iter_mut().zip(delta.iter()).zip(yh.iter_mut()) {
            let updated = ki.mul_add(dj, *st_j);
            *st_j = updated;
            *yj = updated.mul_add(qi, *yj);
        }
    }
    let mut sum_sq = 0.0f64;
    for &val in yh.iter() {
        let vd = f64::from(val);
        sum_sq += vd * vd;
    }
    let inv_rms = f64_to_f32_round(1.0 / (sum_sq * INV_128_F64 + f64::from(p.eps)).sqrt());
    let (w_quads, _) = p.ssm_norm_bytes.as_chunks::<F32_BYTES>();
    for ((yv, &zv), wq) in yh.iter_mut().zip(zh.iter()).zip(w_quads.iter()) {
        let sig = 1.0 / (1.0 + (-zv).exp());
        *yv = *yv * inv_rms * f32::from_le_bytes(*wq) * sig;
    }
}

/// L1D-tiled (`128 × 16 = 8 KiB` strip) single-pass-out portable SIMD `S = 128` GDN head update.
pub(super) fn gdn_update_s128_portable(
    state_h: &mut [f32],
    p: GdnHeadStepParams<'_>,
    y_h: &mut [f32],
) {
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
    let qk_v = f32x8::splat(qk_dot_s128_portable(qh, kh));
    let dec_v = f32x8::splat(p.dec);
    let beta_v = f32x8::splat(p.beta);
    let (rows, _) = st_mat.as_chunks_mut::<GDN_FAST_STATE_DIM>();
    let (v_strips, _) = vh.as_chunks::<STRIP_16>();
    let (y_strips, _) = yh.as_chunks_mut::<STRIP_16>();
    let mut sum_sq = 0.0f64;

    for (strip_idx, (vs, ys)) in v_strips.iter().zip(y_strips.iter_mut()).enumerate() {
        let col_off = strip_idx * STRIP_16;
        let (mut sk0, mut sk1) = (f32x8::ZERO, f32x8::ZERO);
        let (mut sq0, mut sq1) = (f32x8::ZERO, f32x8::ZERO);
        for ((&ki, &qi), row) in kh.iter().zip(qh.iter()).zip(rows.iter()) {
            if let Some(([c0, c1], _)) = row
                .get(col_off..col_off + STRIP_16)
                .map(|s| s.as_chunks::<LANES_8>())
            {
                let (s0, s1) = (f32x8::new(*c0), f32x8::new(*c1));
                let (kv, qv) = (f32x8::splat(ki), f32x8::splat(qi));
                sk0 = s0.mul_add(kv, sk0);
                sk1 = s1.mul_add(kv, sk1);
                sq0 = s0.mul_add(qv, sq0);
                sq1 = s1.mul_add(qv, sq1);
            }
        }
        let ([v0, v1], _) = vs.as_chunks::<LANES_8>() else {
            continue;
        };
        let dl0 = ((-dec_v).mul_add(sk0, f32x8::new(*v0))) * beta_v;
        let dl1 = ((-dec_v).mul_add(sk1, f32x8::new(*v1))) * beta_v;
        let out0 = qk_v.mul_add(dl0, dec_v * sq0);
        let out1 = qk_v.mul_add(dl1, dec_v * sq1);
        sum_sq += sum_sq_f32x8_as_f64(out0) + sum_sq_f32x8_as_f64(out1);
        if let ([y0, y1], _) = ys.as_chunks_mut::<LANES_8>() {
            *y0 = out0.to_array();
            *y1 = out1.to_array();
        }
        for (&ki, row) in kh.iter().zip(rows.iter_mut()) {
            if let Some(([c0, c1], _)) = row
                .get_mut(col_off..col_off + STRIP_16)
                .map(|s| s.as_chunks_mut::<LANES_8>())
            {
                let kv = f32x8::splat(ki);
                *c0 = kv.mul_add(dl0, f32x8::new(*c0) * dec_v).to_array();
                *c1 = kv.mul_add(dl1, f32x8::new(*c1) * dec_v).to_array();
            }
        }
    }
    apply_gdn_norm_gate_with_sum_sq(yh, zh, p.ssm_norm_bytes, p.eps, sum_sq);
}

/// Portable SIMD L2-normalization of `rows` heads of width `cols` (`f64` sum-of-squares).
#[inline]
pub fn gdn_l2_norm_heads_portable(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
    post_scale: f32,
) {
    let eps_f64 = f64::from(eps);
    for row in data.chunks_exact_mut(cols).take(rows) {
        let (c4, rem) = row.as_chunks::<LANES_4>();
        let mut acc = f64x4::ZERO;
        for &[v0, v1, v2, v3] in c4 {
            let dv = f64x4::new([f64::from(v0), f64::from(v1), f64::from(v2), f64::from(v3)]);
            acc = dv.mul_add(dv, acc);
        }
        let a = acc.to_array();
        let mut ss = (a[0] + a[2]) + (a[1] + a[3]);
        for &rv in rem {
            let vd = f64::from(rv);
            ss += vd * vd;
        }
        let scale = f64_to_f32_round(1.0 / (ss + eps_f64).sqrt()) * post_scale;
        let sv = f32x8::splat(scale);
        let (r8, r_rem) = row.as_chunks_mut::<LANES_8>();
        for chunk in r8 {
            *chunk = (f32x8::new(*chunk) * sv).to_array();
        }
        for rv in r_rem {
            *rv *= scale;
        }
    }
}

/// Accumulate one Hyper-Connection stream into `acc`: `acc[d] += (xn_s[d] * sigmoid(up_s[d])) * inv_hc`.
#[inline]
pub(super) fn hc_mix_accum_stream_portable(
    xn_s: &[f32],
    up_s: &[f32],
    inv_hc: f32,
    acc: &mut [f32],
) {
    let width = acc.len().min(xn_s.len()).min(up_s.len());
    let (Some(dst), Some(xs), Some(us)) =
        (acc.get_mut(..width), xn_s.get(..width), up_s.get(..width))
    else {
        return;
    };
    let inv_v = f32x8::splat(inv_hc);
    let (d_lanes, d_rem) = dst.as_chunks_mut::<LANES_8>();
    let (x_lanes, x_rem) = xs.as_chunks::<LANES_8>();
    let (u_lanes, u_rem) = us.as_chunks::<LANES_8>();
    for ((dv, xv), uv) in d_lanes.iter_mut().zip(x_lanes).zip(u_lanes) {
        let gated = f32x8::new(*xv) * sigmoid_lanes(f32x8::new(*uv));
        *dv = gated.mul_add(inv_v, f32x8::new(*dv)).to_array();
    }
    if !d_rem.is_empty() {
        let mut x_pad = [0.0f32; LANES_8];
        let mut u_pad = [0.0f32; LANES_8];
        for ((xp, up_p), (&xv, &uv)) in x_pad
            .iter_mut()
            .zip(u_pad.iter_mut())
            .zip(x_rem.iter().zip(u_rem.iter()))
        {
            *xp = xv;
            *up_p = uv;
        }
        let gated = (f32x8::new(x_pad) * sigmoid_lanes(f32x8::new(u_pad))).to_array();
        for (d_s, &gv) in d_rem.iter_mut().zip(gated.iter()) {
            *d_s = gv.mul_add(inv_hc, *d_s);
        }
    }
}

#[inline]
pub(super) fn hc_mix_streams_portable(
    xn: &[f32],
    up: &[f32],
    streams: usize,
    width: usize,
    inv_hc: f32,
    mixed_out: &mut [f32],
) {
    let Some(dst) = mixed_out.get_mut(..width) else {
        return;
    };
    dst.fill(0.0);
    for (xn_c, up_c) in xn
        .chunks_exact(width)
        .zip(up.chunks_exact(width))
        .take(streams)
    {
        hc_mix_accum_stream_portable(xn_c, up_c, inv_hc, dst);
    }
}

/// Hardware-dispatched L1D-tiled `S = 128` Gated `DeltaNet` head recurrence step (`L195.C`, `L196.C`).
#[inline]
pub fn gdn_update_head_s128_for_tier(
    tier: CpuKernelTier,
    state_h: &mut [f32],
    p: GdnHeadStepParams<'_>,
    y_h: &mut [f32],
) {
    if tier == CpuKernelTier::Scalar {
        gdn_update_head_s128_scalar(state_h, p, y_h);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::update_for_tier(tier, state_h, p, y_h);
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::update_for_tier(tier, state_h, p, y_h);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        gdn_update_s128_portable(state_h, p, y_h);
    }
}

/// Hardware-dispatched SIMD head L2-normalization (`data[rows, cols] *= post_scale / sqrt(sum(x^2) + eps)`).
#[inline]
pub fn gdn_l2_norm_heads_for_tier(
    tier: CpuKernelTier,
    data: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
    post_scale: f32,
) {
    if tier == CpuKernelTier::Scalar {
        gdn_l2_norm_heads_portable(data, rows, cols, eps, post_scale);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::l2_norm_for_tier(tier, data, rows, cols, eps, post_scale);
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::l2_norm_for_tier(tier, data, rows, cols, eps, post_scale);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        gdn_l2_norm_heads_portable(data, rows, cols, eps, post_scale);
    }
}

/// Hardware-dispatched single-stream Hyper-Connection gated accumulation (`L196.C`).
///
/// Bit-identical per stream to [`hc_mix_streams_for_tier`] so register-fused single-token
/// `hc.up + hc_mix` matches batched prefill bit-for-bit.
#[inline]
pub fn hc_mix_accum_stream_for_tier(
    tier: CpuKernelTier,
    xn_s: &[f32],
    up_s: &[f32],
    inv_hc: f32,
    acc: &mut [f32],
) {
    if tier == CpuKernelTier::Scalar {
        hc_mix_accum_stream_portable(xn_s, up_s, inv_hc, acc);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::hc_mix_accum_for_tier(tier, xn_s, up_s, inv_hc, acc);
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::hc_mix_accum_for_tier(tier, xn_s, up_s, inv_hc, acc);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        hc_mix_accum_stream_portable(xn_s, up_s, inv_hc, acc);
    }
}

/// Hardware-dispatched vectorized Hyper-Connection stream mixing (`mixed[d] = Σ_c xn[c, d] * sigmoid(up[c, d]) / hc`).
#[inline]
pub fn hc_mix_streams_for_tier(
    tier: CpuKernelTier,
    xn: &[f32],
    up: &[f32],
    streams: usize,
    width: usize,
    inv_hc: f32,
    mixed_out: &mut [f32],
) {
    if tier == CpuKernelTier::Scalar {
        hc_mix_streams_portable(xn, up, streams, width, inv_hc, mixed_out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::hc_mix_for_tier(tier, xn, up, streams, width, inv_hc, mixed_out);
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::hc_mix_for_tier(tier, xn, up, streams, width, inv_hc, mixed_out);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        hc_mix_streams_portable(xn, up, streams, width, inv_hc, mixed_out);
    }
}

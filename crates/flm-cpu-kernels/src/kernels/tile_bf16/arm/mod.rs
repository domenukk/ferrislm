//! `AArch64` runtime-dispatched `FEAT_BF16` (`BFDOT` 8-row / 4-row / 4×4) and ARM `NEON`
//! (8-row / 4-row / 4×4 `FMLA`) `BF16` GEMV/GEMM tile kernels (`L195.C`, `L196.C`).

mod neon;

use core::arch::aarch64::{float32x4_t, uint16x8_t, vaddq_f32, vdupq_n_f32};
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::cast;

use super::{
    BF16_CHUNK_16B, BF16_ELEM_BYTES, BF16_TILE8_LANES, LANES_8, MAX_BF16_STACK_COLS, TILE_LANES,
    common_cols, dot_bf16_bf16_portable, dot_bf16_f32_portable, dot_bf16_tail_scalar,
    dot_bf16_u16_tail_scalar, min_rows_cols, qmm_tile_bf16_bf16_portable,
    qmm_tile_bf16_f32_portable, qmv_tile_bf16_bf16_portable, qmv_tile_bf16_f32_portable,
    qmv_tile8_bf16_bf16_portable, qmv_tile8_bf16_f32_portable, split_f32_to_bf16_pair_scalar,
};
use crate::{features::CpuFeatureSet, tier::CpuKernelTier};

const PROBE_UNINIT: u8 = 0;
const PROBE_ABSENT: u8 = 1;
const PROBE_PRESENT: u8 = 2;
/// Software L1 prefetch lead (`4` chunks = `64 B` = 1 cache line ahead per active weight row).
const BF16_PREFETCH_CHUNKS: usize = 4;
static HAS_NEON_BF16: AtomicU8 = AtomicU8::new(PROBE_UNINIT);

#[inline]
fn prefetch_bf16_l1(chunks: &[[u8; BF16_CHUNK_16B]], idx: usize) {
    if let Some(future) = chunks.get(idx) {
        let ptr = future.as_ptr();
        // SAFETY: `prfm pldl1keep` is an architectural cache-prefetch hint that never traps
        // or modifies memory.
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{ptr}]",
                ptr = in(reg) ptr,
                options(nostack, preserves_flags, readonly),
            );
        }
    }
}

#[inline]
fn detect_neon_bf16() -> bool {
    match HAS_NEON_BF16.load(Ordering::Relaxed) {
        PROBE_PRESENT => true,
        PROBE_ABSENT => false,
        _ => {
            let ok =
                CpuFeatureSet::detect().neon() && std::arch::is_aarch64_feature_detected!("bf16");
            HAS_NEON_BF16.store(
                if ok { PROBE_PRESENT } else { PROBE_ABSENT },
                Ordering::Relaxed,
            );
            ok
        }
    }
}

#[inline]
pub(super) fn tier_uses_neon_bf16(tier: CpuKernelTier) -> bool {
    tier != CpuKernelTier::Scalar && detect_neon_bf16()
}

#[target_feature(enable = "neon,bf16")]
#[inline]
fn bfdot_v4(mut acc: float32x4_t, w: uint16x8_t, x: uint16x8_t) -> float32x4_t {
    // SAFETY: Caller verified `neon` + `bf16` at runtime; `bfdot` operates purely on vector registers.
    unsafe {
        core::arch::asm!(
            ".arch_extension bf16",
            "bfdot {acc:v}.4s, {w:v}.8h, {x:v}.8h",
            acc = inout(vreg) acc,
            w = in(vreg) w,
            x = in(vreg) x,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[target_feature(enable = "neon")]
#[inline]
fn load_w_u16x8(bytes16: &[u8; BF16_CHUNK_16B]) -> uint16x8_t {
    let raw: [u16; LANES_8] = cast(*bytes16);
    cast(raw.map(u16::from_le))
}

#[target_feature(enable = "neon")]
#[inline]
fn reduce_v4(acc: float32x4_t) -> f32 {
    let s: [f32; 4] = cast(acc);
    (s[0] + s[2]) + (s[1] + s[3])
}

#[target_feature(enable = "neon,bf16")]
#[inline]
fn finish_tail_bfdot(mut acc: float32x4_t, w_rem: &[u8], x_rem: &[u16]) -> f32 {
    if !x_rem.is_empty() {
        let mut wp = [0u8; BF16_CHUNK_16B];
        let mut xp = [0u16; LANES_8];
        let wb = x_rem.len() * BF16_ELEM_BYTES;
        if let (Some(wd), Some(ws), Some(xd)) =
            (wp.get_mut(..wb), w_rem.get(..wb), xp.get_mut(..x_rem.len()))
        {
            wd.copy_from_slice(ws);
            xd.copy_from_slice(x_rem);
            acc = bfdot_v4(acc, load_w_u16x8(&wp), cast(xp));
        }
    }
    reduce_v4(acc)
}

#[target_feature(enable = "neon,bf16")]
#[inline]
fn finish_tail_bfdot_pair(
    mut ah: float32x4_t,
    mut al: float32x4_t,
    w_rem: &[u8],
    hi_tail: &[u16],
    lo_tail: &[u16],
) -> f32 {
    let n = hi_tail.len().min(lo_tail.len());
    if n > 0 {
        let mut wp = [0u8; BF16_CHUNK_16B];
        let mut top_pad = [0u16; LANES_8];
        let mut bot_pad = [0u16; LANES_8];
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
            let wv = load_w_u16x8(&wp);
            ah = bfdot_v4(ah, wv, cast(top_pad));
            al = bfdot_v4(al, wv, cast(bot_pad));
        }
    }
    reduce_v4(vaddq_f32(ah, al))
}

#[target_feature(enable = "neon,bf16")]
fn dot_bfdot(row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_bf16.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x_bf16.get(..cols))
    else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_16B>();
    let (xc, xr) = x_s.as_chunks::<LANES_8>();
    let mut acc = vdupq_n_f32(0.0);
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        acc = bfdot_v4(acc, load_w_u16x8(wb), cast(*xb));
    }
    finish_tail_bfdot(acc, wr, xr)
}

#[target_feature(enable = "neon,bf16")]
fn qmv_tile4_bfdot(rows: [&[u8]; TILE_LANES], x_bf16: &[u16]) -> [f32; TILE_LANES] {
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
    for (idx, ((((b0, b1), b2), b3), xb)) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc).enumerate() {
        let pf = idx + BF16_PREFETCH_CHUNKS;
        prefetch_bf16_l1(c0, pf);
        prefetch_bf16_l1(c1, pf);
        prefetch_bf16_l1(c2, pf);
        prefetch_bf16_l1(c3, pf);
        let xv: uint16x8_t = cast(*xb);
        a0 = bfdot_v4(a0, load_w_u16x8(b0), xv);
        a1 = bfdot_v4(a1, load_w_u16x8(b1), xv);
        a2 = bfdot_v4(a2, load_w_u16x8(b2), xv);
        a3 = bfdot_v4(a3, load_w_u16x8(b3), xv);
    }
    [
        finish_tail_bfdot(a0, rem0, xr),
        finish_tail_bfdot(a1, rem1, xr),
        finish_tail_bfdot(a2, rem2, xr),
        finish_tail_bfdot(a3, rem3, xr),
    ]
}

#[target_feature(enable = "neon,bf16")]
fn qmv_tile8_bfdot(rows: [&[u8]; BF16_TILE8_LANES], x_bf16: &[u16]) -> [f32; BF16_TILE8_LANES] {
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
        let xv: uint16x8_t = cast(*xb);
        a0 = bfdot_v4(a0, load_w_u16x8(b0), xv);
        a1 = bfdot_v4(a1, load_w_u16x8(b1), xv);
        a2 = bfdot_v4(a2, load_w_u16x8(b2), xv);
        a3 = bfdot_v4(a3, load_w_u16x8(b3), xv);
        a4 = bfdot_v4(a4, load_w_u16x8(b4), xv);
        a5 = bfdot_v4(a5, load_w_u16x8(b5), xv);
        a6 = bfdot_v4(a6, load_w_u16x8(b6), xv);
        a7 = bfdot_v4(a7, load_w_u16x8(b7), xv);
    }
    [
        finish_tail_bfdot(a0, rem0, xr),
        finish_tail_bfdot(a1, rem1, xr),
        finish_tail_bfdot(a2, rem2, xr),
        finish_tail_bfdot(a3, rem3, xr),
        finish_tail_bfdot(a4, rem4, xr),
        finish_tail_bfdot(a5, rem5, xr),
        finish_tail_bfdot(a6, rem6, xr),
        finish_tail_bfdot(a7, rem7, xr),
    ]
}

#[target_feature(enable = "neon,bf16")]
fn qmm_quad_bfdot(rows: [&[u8]; TILE_LANES], xs: [&[u16]; 4]) -> [[f32; TILE_LANES]; 4] {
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
        let (v0, v1, v2, v3) = (
            load_w_u16x8(b0),
            load_w_u16x8(b1),
            load_w_u16x8(b2),
            load_w_u16x8(b3),
        );
        let (xv0, xv1, xv2, xv3): (uint16x8_t, uint16x8_t, uint16x8_t, uint16x8_t) =
            (cast(*xb0), cast(*xb1), cast(*xb2), cast(*xb3));
        a00 = bfdot_v4(a00, v0, xv0);
        a01 = bfdot_v4(a01, v1, xv0);
        a02 = bfdot_v4(a02, v2, xv0);
        a03 = bfdot_v4(a03, v3, xv0);
        a10 = bfdot_v4(a10, v0, xv1);
        a11 = bfdot_v4(a11, v1, xv1);
        a12 = bfdot_v4(a12, v2, xv1);
        a13 = bfdot_v4(a13, v3, xv1);
        a20 = bfdot_v4(a20, v0, xv2);
        a21 = bfdot_v4(a21, v1, xv2);
        a22 = bfdot_v4(a22, v2, xv2);
        a23 = bfdot_v4(a23, v3, xv2);
        a30 = bfdot_v4(a30, v0, xv3);
        a31 = bfdot_v4(a31, v1, xv3);
        a32 = bfdot_v4(a32, v2, xv3);
        a33 = bfdot_v4(a33, v3, xv3);
    }
    [
        [
            finish_tail_bfdot(a00, rem0, xr0),
            finish_tail_bfdot(a01, rem1, xr0),
            finish_tail_bfdot(a02, rem2, xr0),
            finish_tail_bfdot(a03, rem3, xr0),
        ],
        [
            finish_tail_bfdot(a10, rem0, xr1),
            finish_tail_bfdot(a11, rem1, xr1),
            finish_tail_bfdot(a12, rem2, xr1),
            finish_tail_bfdot(a13, rem3, xr1),
        ],
        [
            finish_tail_bfdot(a20, rem0, xr2),
            finish_tail_bfdot(a21, rem1, xr2),
            finish_tail_bfdot(a22, rem2, xr2),
            finish_tail_bfdot(a23, rem3, xr2),
        ],
        [
            finish_tail_bfdot(a30, rem0, xr3),
            finish_tail_bfdot(a31, rem1, xr3),
            finish_tail_bfdot(a32, rem2, xr3),
            finish_tail_bfdot(a33, rem3, xr3),
        ],
    ]
}

#[target_feature(enable = "neon,bf16")]
fn qmm_tile4_bfdot<const NT: usize>(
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
            dst4.copy_from_slice(&qmm_quad_bfdot(rows, [x0, x1, x2, x3]));
        }
        t += 4;
    }
    while t < NT {
        if let (Some(&xt), Some(dst1)) = (x_rows.get(t), out.get_mut(t)) {
            *dst1 = qmv_tile4_bfdot(rows, xt);
        }
        t += 1;
    }
    out
}

#[target_feature(enable = "neon,bf16")]
fn dot_bfdot_pair(row_bytes: &[u8], x_hi: &[u16], x_lo: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_hi.len().min(x_lo.len()));
    let (Some(w_s), Some(xh), Some(xl)) = (
        row_bytes.get(..cols * BF16_ELEM_BYTES),
        x_hi.get(..cols),
        x_lo.get(..cols),
    ) else {
        return 0.0;
    };
    let (wc, wr) = w_s.as_chunks::<BF16_CHUNK_16B>();
    let (hc, hr) = xh.as_chunks::<LANES_8>();
    let (lc, lr) = xl.as_chunks::<LANES_8>();
    let z = vdupq_n_f32(0.0);
    let (mut ah, mut al) = (z, z);
    for ((wb, hb), lb) in wc.iter().zip(hc).zip(lc) {
        let wv = load_w_u16x8(wb);
        ah = bfdot_v4(ah, wv, cast(*hb));
        al = bfdot_v4(al, wv, cast(*lb));
    }
    finish_tail_bfdot_pair(ah, al, wr, hr, lr)
}

#[target_feature(enable = "neon,bf16")]
fn qmv_tile4_bfdot_pair(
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
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (hc, hr) = xh.as_chunks::<LANES_8>();
    let (lc, lr) = xl.as_chunks::<LANES_8>();
    let z = vdupq_n_f32(0.0);
    let (mut h0, mut h1, mut h2, mut h3) = (z, z, z, z);
    let (mut l0, mut l1, mut l2, mut l3) = (z, z, z, z);
    for ((hb, lb), (((b0, b1), b2), b3)) in hc.iter().zip(lc).zip(c0.iter().zip(c1).zip(c2).zip(c3))
    {
        let (hv, lv): (uint16x8_t, uint16x8_t) = (cast(*hb), cast(*lb));
        let (v0, v1, v2, v3) = (
            load_w_u16x8(b0),
            load_w_u16x8(b1),
            load_w_u16x8(b2),
            load_w_u16x8(b3),
        );
        h0 = bfdot_v4(h0, v0, hv);
        l0 = bfdot_v4(l0, v0, lv);
        h1 = bfdot_v4(h1, v1, hv);
        l1 = bfdot_v4(l1, v1, lv);
        h2 = bfdot_v4(h2, v2, hv);
        l2 = bfdot_v4(l2, v2, lv);
        h3 = bfdot_v4(h3, v3, hv);
        l3 = bfdot_v4(l3, v3, lv);
    }
    [
        finish_tail_bfdot_pair(h0, l0, rem0, hr, lr),
        finish_tail_bfdot_pair(h1, l1, rem1, hr, lr),
        finish_tail_bfdot_pair(h2, l2, rem2, hr, lr),
        finish_tail_bfdot_pair(h3, l3, rem3, hr, lr),
    ]
}

#[inline]
pub(super) fn try_dot_bf16_pair(
    tier: CpuKernelTier,
    row_bytes: &[u8],
    x_hi: &[u16],
    x_lo: &[u16],
) -> Option<f32> {
    if !tier_uses_neon_bf16(tier) {
        return None;
    }
    // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`; `x_hi`/`x_lo` are caller slices.
    Some(unsafe { dot_bfdot_pair(row_bytes, x_hi, x_lo) })
}

#[inline]
pub(super) fn try_qmv_tile4_bf16_pair(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_hi: &[u16],
    x_lo: &[u16],
) -> Option<[f32; TILE_LANES]> {
    if !tier_uses_neon_bf16(tier) {
        return None;
    }
    // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`; `x_hi`/`x_lo` are caller slices.
    Some(unsafe { qmv_tile4_bfdot_pair(rows, x_hi, x_lo) })
}

#[inline]
pub(super) fn try_qmv_tile8_bf16_pair(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x_hi: &[u16],
    x_lo: &[u16],
) -> Option<[f32; BF16_TILE8_LANES]> {
    if !tier_uses_neon_bf16(tier) {
        return None;
    }
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`; `x_hi`/`x_lo` are caller slices.
    let lo = unsafe { qmv_tile4_bfdot_pair([r0, r1, r2, r3], x_hi, x_lo) };
    // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`; `x_hi`/`x_lo` are caller slices.
    let hi = unsafe { qmv_tile4_bfdot_pair([r4, r5, r6, r7], x_hi, x_lo) };
    Some([lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]])
}

#[inline]
pub(super) fn dot_bf16_f32_arm(tier: CpuKernelTier, row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = common_cols(row_bytes.len(), x.len());
    if tier_uses_neon_bf16(tier) && cols <= MAX_BF16_STACK_COLS {
        let mut xh = [0u16; MAX_BF16_STACK_COLS];
        let mut xl = [0u16; MAX_BF16_STACK_COLS];
        if let (Some(h), Some(l)) = (xh.get_mut(..cols), xl.get_mut(..cols)) {
            split_f32_to_bf16_pair_scalar(x, h, l);
            // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
            return unsafe { dot_bfdot_pair(row_bytes, h, l) };
        }
    }
    if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { neon::dot_bf16_neon(row_bytes, x) }
    } else {
        dot_bf16_f32_portable(row_bytes, x)
    }
}

#[inline]
pub(super) fn qmv_tile4_bf16_f32_arm(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[f32],
) -> [f32; TILE_LANES] {
    let cols = min_rows_cols(&rows, &[x]);
    if tier_uses_neon_bf16(tier) && cols <= MAX_BF16_STACK_COLS {
        let mut xh = [0u16; MAX_BF16_STACK_COLS];
        let mut xl = [0u16; MAX_BF16_STACK_COLS];
        if let (Some(h), Some(l)) = (xh.get_mut(..cols), xl.get_mut(..cols)) {
            split_f32_to_bf16_pair_scalar(x, h, l);
            // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
            return unsafe { qmv_tile4_bfdot_pair(rows, h, l) };
        }
    }
    if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { neon::qmv_tile4_neon(rows, x) }
    } else {
        qmv_tile_bf16_f32_portable(rows, x)
    }
}

#[inline]
pub(super) fn qmv_tile8_bf16_f32_arm(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x: &[f32],
) -> [f32; BF16_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let cols = min_rows_cols(&rows, &[x]);
    if tier_uses_neon_bf16(tier) && cols <= MAX_BF16_STACK_COLS {
        let mut xh = [0u16; MAX_BF16_STACK_COLS];
        let mut xl = [0u16; MAX_BF16_STACK_COLS];
        if let (Some(h), Some(l)) = (xh.get_mut(..cols), xl.get_mut(..cols)) {
            split_f32_to_bf16_pair_scalar(x, h, l);
            // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
            let lo = unsafe { qmv_tile4_bfdot_pair([r0, r1, r2, r3], h, l) };
            // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
            let hi = unsafe { qmv_tile4_bfdot_pair([r4, r5, r6, r7], h, l) };
            return [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        }
    }
    if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { neon::qmv_tile8_neon(rows, x) }
    } else {
        qmv_tile8_bf16_f32_portable(rows, x)
    }
}

#[inline]
pub(super) fn qmm_tile4_bf16_f32_arm<const NT: usize>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> [[f32; TILE_LANES]; NT] {
    let cols = min_rows_cols(&rows, &x_rows);
    if tier_uses_neon_bf16(tier) && cols <= MAX_BF16_STACK_COLS {
        let mut xh = [0u16; MAX_BF16_STACK_COLS];
        let mut xl = [0u16; MAX_BF16_STACK_COLS];
        return x_rows.map(|xt| {
            let (Some(h), Some(l)) = (xh.get_mut(..cols), xl.get_mut(..cols)) else {
                return [0.0; TILE_LANES];
            };
            split_f32_to_bf16_pair_scalar(xt, h, l);
            // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
            unsafe { qmv_tile4_bfdot_pair(rows, h, l) }
        });
    }
    if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { neon::qmm_tile4_neon(rows, x_rows) }
    } else {
        qmm_tile_bf16_f32_portable(rows, x_rows)
    }
}

#[inline]
pub(super) fn dot_bf16_bf16_arm(tier: CpuKernelTier, row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    if tier_uses_neon_bf16(tier) {
        // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
        unsafe { dot_bfdot(row_bytes, x_bf16) }
    } else if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { neon::dot_u16_neon(row_bytes, x_bf16) }
    } else {
        dot_bf16_bf16_portable(row_bytes, x_bf16)
    }
}

#[inline]
pub(super) fn qmv_tile4_bf16_bf16_arm(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_bf16: &[u16],
) -> [f32; TILE_LANES] {
    if tier_uses_neon_bf16(tier) {
        // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
        unsafe { qmv_tile4_bfdot(rows, x_bf16) }
    } else if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { neon::qmv_tile4_u16_neon(rows, x_bf16) }
    } else {
        qmv_tile_bf16_bf16_portable(rows, x_bf16)
    }
}

#[inline]
pub(super) fn qmv_tile8_bf16_bf16_arm(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x_bf16: &[u16],
) -> [f32; BF16_TILE8_LANES] {
    if tier_uses_neon_bf16(tier) {
        // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
        unsafe { qmv_tile8_bfdot(rows, x_bf16) }
    } else if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { neon::qmv_tile8_u16_neon(rows, x_bf16) }
    } else {
        qmv_tile8_bf16_bf16_portable(rows, x_bf16)
    }
}

#[inline]
pub(super) fn qmm_tile4_bf16_bf16_arm<const NT: usize>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[u16]; NT],
) -> [[f32; TILE_LANES]; NT] {
    if tier_uses_neon_bf16(tier) {
        // SAFETY: Verified runtime `neon` + `bf16` support on `aarch64`.
        unsafe { qmm_tile4_bfdot(rows, x_rows) }
    } else if tier != CpuKernelTier::Scalar && CpuFeatureSet::detect().neon() {
        // SAFETY: Verified runtime `neon` support on `aarch64`.
        unsafe { neon::qmm_tile4_u16_neon(rows, x_rows) }
    } else {
        qmm_tile_bf16_bf16_portable(rows, x_rows)
    }
}

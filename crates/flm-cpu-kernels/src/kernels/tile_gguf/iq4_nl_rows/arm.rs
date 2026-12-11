//! `AArch64` `NEON + DotProd (+ FP16)` contiguous zero-copy `IQ4_NL × Q8_1` 8-row, 4-row, 1-row,
//! and 4×4 register-blocked GEMV/GEMM kernels using 1-cycle `vqtbl1q_s8` codebook lookups,
//! `sdot_s32`, pairwise `vpaddq_s32`, `fcvtl`/`fcvtl2`, and `prfm pldl1keep`.

use core::arch::aarch64::{
    float32x4_t, int8x16_t, int32x4_t, uint8x16_t, uint16x8_t, vaddvq_s32, vandq_u8, vcvtq_f32_s32,
    vdupq_n_f32, vdupq_n_s32, vdupq_n_u8, vfmaq_f32, vgetq_lane_f32, vmulq_f32, vpaddq_s32,
    vqtbl1q_s8, vshrq_n_u8,
};
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::cast;
use half::f16;

use super::{IQ4_GEMM_TOK_LANES, IQ4_TILE8_LANES, Q8_1Block, RAW_IQ4_NL_BLOCK_BYTES, TILE_LANES};
use crate::{
    blocks::{KVALUES_IQ4NL, i32_to_f32},
    features::CpuFeatureSet,
    kernels::arm_dotprod::sdot_s32,
    tier::CpuKernelTier,
};

const PROBE_UNINIT: u8 = 0;
const PROBE_ABSENT: u8 = 1;
const PROBE_PRESENT: u8 = 2;
static HAS_ARM_FP16: AtomicU8 = AtomicU8::new(PROBE_UNINIT);

const LOW_NIBBLE_U8: u8 = 0x0F;
/// Software L1 prefetch lead (`4` blocks = `72 B` ahead per active row).
const PREFETCH_BLOCKS: usize = 4;

#[inline]
fn detect_arm_fp16() -> bool {
    match HAS_ARM_FP16.load(Ordering::Relaxed) {
        PROBE_PRESENT => true,
        PROBE_ABSENT => false,
        _ => {
            let ok = std::arch::is_aarch64_feature_detected!("fp16");
            HAS_ARM_FP16.store(
                if ok { PROBE_PRESENT } else { PROBE_ABSENT },
                Ordering::Relaxed,
            );
            ok
        }
    }
}

#[inline]
fn tier_uses_sdot(tier: CpuKernelTier) -> bool {
    matches!(tier, CpuKernelTier::NeonDotprod | CpuKernelTier::NeonI8mm)
        && CpuFeatureSet::detect().supports_tier(CpuKernelTier::NeonDotprod)
}

#[inline]
fn prefetch_l1(chunks: &[[u8; RAW_IQ4_NL_BLOCK_BYTES]], idx: usize) {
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

#[target_feature(enable = "neon,fp16")]
#[inline]
fn f16x4_hw(bits: [u16; TILE_LANES]) -> float32x4_t {
    let [d0, d1, d2, d3] = bits;
    let inp: uint16x8_t = cast([d0, d1, d2, d3, 0, 0, 0, 0]);
    let out: float32x4_t;
    // SAFETY: Caller verified runtime `neon,fp16`; `fcvtl` widens 4 `f16` lanes in registers.
    unsafe {
        core::arch::asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) inp,
            out = out(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    out
}

#[target_feature(enable = "neon,fp16")]
#[inline]
fn f16x8_hw(bits: [u16; IQ4_TILE8_LANES]) -> (float32x4_t, float32x4_t) {
    let inp: uint16x8_t = cast(bits);
    let lo: float32x4_t;
    let hi: float32x4_t;
    // SAFETY: Caller verified runtime `neon,fp16`; `out(vreg)` prevents `lo` from aliasing `inp`
    // before `fcvtl2` reads `inp.8h`.
    unsafe {
        core::arch::asm!(
            "fcvtl {lo:v}.4s, {inp:v}.4h",
            "fcvtl2 {hi:v}.4s, {inp:v}.8h",
            inp = in(vreg) inp,
            lo = out(vreg) lo,
            hi = out(vreg) hi,
            options(pure, nomem, nostack),
        );
    }
    (lo, hi)
}

#[target_feature(enable = "neon,fp16")]
#[inline]
fn f16x1_hw(bits: u16) -> f32 {
    vgetq_lane_f32::<0>(f16x4_hw([bits, 0, 0, 0]))
}

#[derive(Clone, Copy)]
struct HwFp16;

#[derive(Clone, Copy)]
struct SwFp16;

trait ScaleWiden: Copy {
    fn widen1(self, bits: u16) -> f32;
    fn widen4(self, bits: [u16; TILE_LANES]) -> float32x4_t;
    fn widen8(self, bits: [u16; IQ4_TILE8_LANES]) -> (float32x4_t, float32x4_t);
}

impl ScaleWiden for HwFp16 {
    #[inline]
    fn widen1(self, bits: u16) -> f32 {
        // SAFETY: `HwFp16` is constructed only after `detect_arm_fp16()` + `neon` verification.
        unsafe { f16x1_hw(bits) }
    }

    #[inline]
    fn widen4(self, bits: [u16; TILE_LANES]) -> float32x4_t {
        // SAFETY: `HwFp16` is constructed only after `detect_arm_fp16()` + `neon` verification.
        unsafe { f16x4_hw(bits) }
    }

    #[inline]
    fn widen8(self, bits: [u16; IQ4_TILE8_LANES]) -> (float32x4_t, float32x4_t) {
        // SAFETY: `HwFp16` is constructed only after `detect_arm_fp16()` + `neon` verification.
        unsafe { f16x8_hw(bits) }
    }
}

impl ScaleWiden for SwFp16 {
    #[inline]
    fn widen1(self, bits: u16) -> f32 {
        f16::from_bits(bits).to_f32()
    }

    #[inline]
    fn widen4(self, bits: [u16; TILE_LANES]) -> float32x4_t {
        cast(bits.map(|b| f16::from_bits(b).to_f32()))
    }

    #[inline]
    fn widen8(self, bits: [u16; IQ4_TILE8_LANES]) -> (float32x4_t, float32x4_t) {
        let [d0, d1, d2, d3, d4, d5, d6, d7] = bits;
        (self.widen4([d0, d1, d2, d3]), self.widen4([d4, d5, d6, d7]))
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn reduce4_s32(d0: int32x4_t, d1: int32x4_t, d2: int32x4_t, d3: int32x4_t) -> int32x4_t {
    vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3))
}

#[target_feature(enable = "neon")]
#[inline]
fn decode_iq4_nl_neon(
    blk: &[u8; RAW_IQ4_NL_BLOCK_BYTES],
    lut: int8x16_t,
    mask_0f: uint8x16_t,
) -> (u16, int8x16_t, int8x16_t) {
    let [d0, d1, qs @ ..] = blk;
    let raw: uint8x16_t = cast(*qs);
    let w_lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_0f));
    let w_hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
    (u16::from_le_bytes([*d0, *d1]), w_lo, w_hi)
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn dot_iq4_nl_blk(
    blk: &[u8; RAW_IQ4_NL_BLOCK_BYTES],
    x0: int8x16_t,
    x1: int8x16_t,
    lut: int8x16_t,
    mask_0f: uint8x16_t,
    zero: int32x4_t,
) -> (u16, int32x4_t) {
    let (d_bits, w_lo, w_hi) = decode_iq4_nl_neon(blk, lut, mask_0f);
    (d_bits, sdot_s32(sdot_s32(zero, w_lo, x0), w_hi, x1))
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn dot1_iq4_nl_impl<X: Q8_1Block, S: ScaleWiden>(row: &[u8], x: &[X], scales: S) -> f32 {
    let (wc, _) = row.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let lut: int8x16_t = cast(KVALUES_IQ4NL);
    let mask_0f = vdupq_n_u8(LOW_NIBBLE_U8);
    let zero = vdupq_n_s32(0);
    let mut acc = 0.0f32;
    for (idx, (wb, xb)) in wc.iter().zip(x.iter()).enumerate() {
        prefetch_l1(wc, idx + PREFETCH_BLOCKS);
        let [x0, x1]: [int8x16_t; 2] = cast(*xb.qs());
        let (d_bits, dp) = dot_iq4_nl_blk(wb, x0, x1, lut, mask_0f, zero);
        let prod = vaddvq_s32(dp);
        let wd = scales.widen1(d_bits);
        acc = (wd * xb.d()).mul_add(i32_to_f32(prod), acc);
    }
    acc
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn rows4_iq4_nl_impl<X: Q8_1Block, S: ScaleWiden>(
    rows: [&[u8]; TILE_LANES],
    x: &[X],
    scales: S,
) -> [f32; TILE_LANES] {
    let [r0, r1, r2, r3] = rows;
    let (c0, _) = r0.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let lut: int8x16_t = cast(KVALUES_IQ4NL);
    let mask_0f = vdupq_n_u8(LOW_NIBBLE_U8);
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);
    for (idx, xb) in x.iter().enumerate() {
        let (Some(b0), Some(b1), Some(b2), Some(b3)) =
            (c0.get(idx), c1.get(idx), c2.get(idx), c3.get(idx))
        else {
            break;
        };
        let pf = idx + PREFETCH_BLOCKS;
        prefetch_l1(c0, pf);
        prefetch_l1(c1, pf);
        prefetch_l1(c2, pf);
        prefetch_l1(c3, pf);

        let [x0, x1]: [int8x16_t; 2] = cast(*xb.qs());
        let (d0, s0) = dot_iq4_nl_blk(b0, x0, x1, lut, mask_0f, zero);
        let (d1, s1) = dot_iq4_nl_blk(b1, x0, x1, lut, mask_0f, zero);
        let (d2, s2) = dot_iq4_nl_blk(b2, x0, x1, lut, mask_0f, zero);
        let (d3, s3) = dot_iq4_nl_blk(b3, x0, x1, lut, mask_0f, zero);
        let dots = vcvtq_f32_s32(reduce4_s32(s0, s1, s2, s3));
        let wd = scales.widen4([d0, d1, d2, d3]);
        acc = vfmaq_f32(acc, vmulq_f32(wd, vdupq_n_f32(xb.d())), dots);
    }
    cast(acc)
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn rows8_iq4_nl_impl<X: Q8_1Block, S: ScaleWiden>(
    rows: [&[u8]; IQ4_TILE8_LANES],
    x: &[X],
    scales: S,
) -> [f32; IQ4_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let (c0, _) = r0.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c4, _) = r4.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c5, _) = r5.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c6, _) = r6.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c7, _) = r7.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let lut: int8x16_t = cast(KVALUES_IQ4NL);
    let mask_0f = vdupq_n_u8(LOW_NIBBLE_U8);
    let zero = vdupq_n_s32(0);
    let mut acc_a = vdupq_n_f32(0.0);
    let mut acc_b = vdupq_n_f32(0.0);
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
        prefetch_l1(c0, pf);
        prefetch_l1(c1, pf);
        prefetch_l1(c2, pf);
        prefetch_l1(c3, pf);
        prefetch_l1(c4, pf);
        prefetch_l1(c5, pf);
        prefetch_l1(c6, pf);
        prefetch_l1(c7, pf);

        let [x0, x1]: [int8x16_t; 2] = cast(*xb.qs());
        let xd = vdupq_n_f32(xb.d());
        let (d0, s0) = dot_iq4_nl_blk(b0, x0, x1, lut, mask_0f, zero);
        let (d1, s1) = dot_iq4_nl_blk(b1, x0, x1, lut, mask_0f, zero);
        let (d2, s2) = dot_iq4_nl_blk(b2, x0, x1, lut, mask_0f, zero);
        let (d3, s3) = dot_iq4_nl_blk(b3, x0, x1, lut, mask_0f, zero);
        let (d4, s4) = dot_iq4_nl_blk(b4, x0, x1, lut, mask_0f, zero);
        let (d5, s5) = dot_iq4_nl_blk(b5, x0, x1, lut, mask_0f, zero);
        let (d6, s6) = dot_iq4_nl_blk(b6, x0, x1, lut, mask_0f, zero);
        let (d7, s7) = dot_iq4_nl_blk(b7, x0, x1, lut, mask_0f, zero);
        let dots_a = vcvtq_f32_s32(reduce4_s32(s0, s1, s2, s3));
        let dots_b = vcvtq_f32_s32(reduce4_s32(s4, s5, s6, s7));
        let (wd_a, wd_b) = scales.widen8([d0, d1, d2, d3, d4, d5, d6, d7]);
        acc_a = vfmaq_f32(acc_a, vmulq_f32(wd_a, xd), dots_a);
        acc_b = vfmaq_f32(acc_b, vmulq_f32(wd_b, xd), dots_b);
    }
    let la: [f32; TILE_LANES] = cast(acc_a);
    let lb: [f32; TILE_LANES] = cast(acc_b);
    [la[0], la[1], la[2], la[3], lb[0], lb[1], lb[2], lb[3]]
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn step_qmm_tok_iq4<X: Q8_1Block>(
    acc: float32x4_t,
    ws: &[(int8x16_t, int8x16_t); TILE_LANES],
    wd: float32x4_t,
    xb: &X,
    zero: int32x4_t,
) -> float32x4_t {
    let [(w0a, w0b), (w1a, w1b), (w2a, w2b), (w3a, w3b)] = *ws;
    let [xa, xb_hi]: [int8x16_t; 2] = cast(*xb.qs());
    let s0 = sdot_s32(sdot_s32(zero, w0a, xa), w0b, xb_hi);
    let s1 = sdot_s32(sdot_s32(zero, w1a, xa), w1b, xb_hi);
    let s2 = sdot_s32(sdot_s32(zero, w2a, xa), w2b, xb_hi);
    let s3 = sdot_s32(sdot_s32(zero, w3a, xa), w3b, xb_hi);
    let dots = vcvtq_f32_s32(reduce4_s32(s0, s1, s2, s3));
    vfmaq_f32(acc, vmulq_f32(wd, vdupq_n_f32(xb.d())), dots)
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn qmm_rows4_tok4_iq4_nl_impl<X: Q8_1Block, S: ScaleWiden>(
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; IQ4_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES],
    scales: S,
) {
    let [r0, r1, r2, r3] = rows;
    let [x0_s, x1_s, x2_s, x3_s] = xs;
    let (c0, _) = r0.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let n_blocks = c0
        .len()
        .min(c1.len())
        .min(c2.len())
        .min(c3.len())
        .min(x0_s.len())
        .min(x1_s.len())
        .min(x2_s.len())
        .min(x3_s.len());
    let lut: int8x16_t = cast(KVALUES_IQ4NL);
    let mask_0f = vdupq_n_u8(LOW_NIBBLE_U8);
    let zero = vdupq_n_s32(0);
    let [init0, init1, init2, init3] = *acc;
    let mut a0: float32x4_t = cast(init0);
    let mut a1: float32x4_t = cast(init1);
    let mut a2: float32x4_t = cast(init2);
    let mut a3: float32x4_t = cast(init3);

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
        prefetch_l1(c0, pf);
        prefetch_l1(c1, pf);
        prefetch_l1(c2, pf);
        prefetch_l1(c3, pf);

        let (d0, w0a, w0b) = decode_iq4_nl_neon(b0, lut, mask_0f);
        let (d1, w1a, w1b) = decode_iq4_nl_neon(b1, lut, mask_0f);
        let (d2, w2a, w2b) = decode_iq4_nl_neon(b2, lut, mask_0f);
        let (d3, w3a, w3b) = decode_iq4_nl_neon(b3, lut, mask_0f);
        let ws = [(w0a, w0b), (w1a, w1b), (w2a, w2b), (w3a, w3b)];
        let wd = scales.widen4([d0, d1, d2, d3]);

        a0 = step_qmm_tok_iq4(a0, &ws, wd, xt0, zero);
        a1 = step_qmm_tok_iq4(a1, &ws, wd, xt1, zero);
        a2 = step_qmm_tok_iq4(a2, &ws, wd, xt2, zero);
        a3 = step_qmm_tok_iq4(a3, &ws, wd, xt3, zero);
    }
    *acc = [cast(a0), cast(a1), cast(a2), cast(a3)];
}

#[target_feature(enable = "neon,dotprod,fp16")]
fn dot1_iq4_nl_fp16<X: Q8_1Block>(row: &[u8], x: &[X]) -> f32 {
    dot1_iq4_nl_impl(row, x, HwFp16)
}

#[target_feature(enable = "neon,dotprod")]
fn dot1_iq4_nl_sw<X: Q8_1Block>(row: &[u8], x: &[X]) -> f32 {
    dot1_iq4_nl_impl(row, x, SwFp16)
}

#[target_feature(enable = "neon,dotprod,fp16")]
fn rows4_iq4_nl_fp16<X: Q8_1Block>(rows: [&[u8]; TILE_LANES], x: &[X]) -> [f32; TILE_LANES] {
    rows4_iq4_nl_impl(rows, x, HwFp16)
}

#[target_feature(enable = "neon,dotprod")]
fn rows4_iq4_nl_sw<X: Q8_1Block>(rows: [&[u8]; TILE_LANES], x: &[X]) -> [f32; TILE_LANES] {
    rows4_iq4_nl_impl(rows, x, SwFp16)
}

#[target_feature(enable = "neon,dotprod,fp16")]
fn rows8_iq4_nl_fp16<X: Q8_1Block>(
    rows: [&[u8]; IQ4_TILE8_LANES],
    x: &[X],
) -> [f32; IQ4_TILE8_LANES] {
    rows8_iq4_nl_impl(rows, x, HwFp16)
}

#[target_feature(enable = "neon,dotprod")]
fn rows8_iq4_nl_sw<X: Q8_1Block>(
    rows: [&[u8]; IQ4_TILE8_LANES],
    x: &[X],
) -> [f32; IQ4_TILE8_LANES] {
    rows8_iq4_nl_impl(rows, x, SwFp16)
}

#[target_feature(enable = "neon,dotprod,fp16")]
fn qmm_rows4_tok4_iq4_nl_fp16<X: Q8_1Block>(
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; IQ4_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES],
) {
    qmm_rows4_tok4_iq4_nl_impl(rows, xs, acc, HwFp16);
}

#[target_feature(enable = "neon,dotprod")]
fn qmm_rows4_tok4_iq4_nl_sw<X: Q8_1Block>(
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; IQ4_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES],
) {
    qmm_rows4_tok4_iq4_nl_impl(rows, xs, acc, SwFp16);
}

#[inline]
pub(super) fn try_dot1_iq4_nl<X: Q8_1Block>(
    tier: CpuKernelTier,
    row: &[u8],
    x: &[X],
) -> Option<f32> {
    if !tier_uses_sdot(tier) {
        return None;
    }
    if detect_arm_fp16() {
        // SAFETY: Verified runtime `neon,dotprod,fp16`.
        Some(unsafe { dot1_iq4_nl_fp16(row, x) })
    } else {
        // SAFETY: Verified runtime `neon,dotprod`.
        Some(unsafe { dot1_iq4_nl_sw(row, x) })
    }
}

#[inline]
pub(super) fn try_rows4_iq4_nl<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[X],
) -> Option<[f32; TILE_LANES]> {
    if !tier_uses_sdot(tier) {
        return None;
    }
    if detect_arm_fp16() {
        // SAFETY: Verified runtime `neon,dotprod,fp16`.
        Some(unsafe { rows4_iq4_nl_fp16(rows, x) })
    } else {
        // SAFETY: Verified runtime `neon,dotprod`.
        Some(unsafe { rows4_iq4_nl_sw(rows, x) })
    }
}

#[inline]
pub(super) fn try_rows8_iq4_nl<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; IQ4_TILE8_LANES],
    x: &[X],
) -> Option<[f32; IQ4_TILE8_LANES]> {
    if !tier_uses_sdot(tier) {
        return None;
    }
    if detect_arm_fp16() {
        // SAFETY: Verified runtime `neon,dotprod,fp16`.
        Some(unsafe { rows8_iq4_nl_fp16(rows, x) })
    } else {
        // SAFETY: Verified runtime `neon,dotprod`.
        Some(unsafe { rows8_iq4_nl_sw(rows, x) })
    }
}

#[inline]
pub(super) fn try_qmm_rows4_tok4_iq4_nl_acc<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; IQ4_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES],
) -> bool {
    if !tier_uses_sdot(tier) {
        return false;
    }
    if detect_arm_fp16() {
        // SAFETY: Verified runtime `neon,dotprod,fp16`.
        unsafe { qmm_rows4_tok4_iq4_nl_fp16(rows, xs, acc) };
    } else {
        // SAFETY: Verified runtime `neon,dotprod`.
        unsafe { qmm_rows4_tok4_iq4_nl_sw(rows, xs, acc) };
    }
    true
}

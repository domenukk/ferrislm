//! Non-linear 4-bit Gaussian quantile codebook (`BlockIQ4_NL`, `BlockIQ4_XS`) and ternary
//! (`BlockTQ1_0`, `BlockTQ2_0`) quantization codecs (`L110.F.1`, `L137.B.2`).

use flm_common::{Error, Result};
use flm_safetensors::gguf::ImportanceRow;
use flm_simd::{Int8DotIsa, Q8_BLOCK_ELEMS};

use crate::{
    calibration::quantizers::{i32_to_f32, round_clamp_i8, round_clamp_u8},
    convert::{f16_bits_to_f32, f32_to_f16_bits},
    k_quants::{BlockQ8_K, K_SUBBLOCKS, QK_K, extract_imatrix_chunk, quantize_row_q8_k},
    q8_act::{BlockQ8_1, quantize_row_q8_1},
};

/// Exact byte size of a single [`BlockIQ4_NL`] block (`2 B` `f16` `d` + `16 B` `qs` = `18 B` = `4.50 bpw`).
pub const BLOCK_IQ4_NL_BYTES: usize = 18;
/// Exact byte size of a single [`BlockIQ4_XS`] super-block (`2 + 2 + 4 + 128 = 136 B` = `4.25 bpw`).
pub const BLOCK_IQ4_XS_BYTES: usize = 136;
/// Exact byte size of a single [`BlockTQ1_0`] super-block (`48 + 4 + 2 = 54 B` = `1.6875 bpw`).
pub const BLOCK_TQ1_0_BYTES: usize = 54;
/// Exact byte size of a single [`BlockTQ2_0`] super-block (`64 + 2 = 66 B` = `2.0625 bpw`).
pub const BLOCK_TQ2_0_BYTES: usize = 66;

/// Number of packed nibble bytes per 32-weight [`BlockIQ4_NL`] (`16`).
pub const IQ4_NL_QS_BYTES: usize = 16;

/// Canonical 16-entry non-linear signed `i8` quantile lookup table for `IQ4_NL` (`llama.cpp` `kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Floating-point equivalents of [`KVALUES_IQ4NL`].
pub const KVALUES_IQ4NL_F32: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// Maximum absolute codebook entry (`127.0` from `|-127|`).
const MAX_IQ4NL_CODEBOOK_ABS: f32 = 127.0;
/// Number of alternation steps for Lloyd-Max block scale refinement.
const SCALE_REFINEMENT_ITERS: usize = 3;
/// Powers of 3 (`3^0 .. 3^4`) for `TQ1_0` base-3 trit packing.
const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Non-linear 4-bit quantized block (`IQ4_NL`, `18` bytes per `32` weights = `4.50` bits/weight).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ4_NL {
    /// IEEE 754 `f16` block scale (`d`) such that `w_k = d * KVALUES_IQ4NL[nib_k]`.
    pub d: u16,
    /// 32 4-bit codebook indices (`0..16`): low nibble of `qs[k]` holds index `k` (`0..16`),
    /// high nibble of `qs[k]` holds index `k + 16` (`16..32`).
    pub qs: [u8; IQ4_NL_QS_BYTES],
}

const _: () = assert!(
    size_of::<BlockIQ4_NL>() == BLOCK_IQ4_NL_BYTES,
    "BlockIQ4_NL must be exactly 18 bytes"
);

impl Default for BlockIQ4_NL {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Return the nearest 4-bit codebook index (`0..16`) in [`KVALUES_IQ4NL`] for `scaled_val`.
#[inline]
#[must_use]
pub fn nearest_iq4_nl_index(scaled_val: f32) -> u8 {
    let mut best_idx = 0u8;
    let mut best_dist = f32::INFINITY;
    for (idx, &code) in KVALUES_IQ4NL.iter().enumerate() {
        let dist = (scaled_val - f32::from(code)).abs();
        if dist < best_dist {
            best_dist = dist;
            best_idx = match u8::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
        }
    }
    best_idx
}

fn solve_iq4_subblock_scale(sub: &[f32], weights: Option<&[f32]>) -> f32 {
    let mut amax = 0.0f32;
    for &v in sub {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        return 0.0;
    }
    let d_base = amax / MAX_IQ4NL_CODEBOOK_ABS;
    let eval_err = |d_cand: f32| -> f32 {
        let inv = if d_cand.abs() > 0.0 {
            1.0 / d_cand
        } else {
            0.0
        };
        let mut err = 0.0f32;
        for (i, &w) in sub.iter().enumerate() {
            let imp = weights
                .and_then(|ws| ws.get(i).copied())
                .map_or(1.0, |v| v.max(1e-8));
            let q_idx = nearest_iq4_nl_index(w * inv);
            let k_val = f32::from(match KVALUES_IQ4NL.get(usize::from(q_idx)) {
                Some(&val) => val,
                None => 0,
            });
            let diff = d_cand * k_val - w;
            err += imp * diff * diff;
        }
        err
    };

    let mut best_d = d_base;
    let mut best_err = eval_err(d_base);
    for alpha in [0.76f32, 0.84, 0.92, 1.0, 1.06] {
        let mut d = d_base * alpha;
        for _ in 0..SCALE_REFINEMENT_ITERS {
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut weighted_code_sum = 0.0f32;
            let mut code_sq_sum = 0.0f32;
            for (i, &w) in sub.iter().enumerate() {
                let imp = weights
                    .and_then(|ws| ws.get(i).copied())
                    .map_or(1.0, |v| v.max(1e-8));
                let q_idx = nearest_iq4_nl_index(w * inv_d);
                let k_val = f32::from(match KVALUES_IQ4NL.get(usize::from(q_idx)) {
                    Some(&val) => val,
                    None => 0,
                });
                weighted_code_sum += imp * w * k_val;
                code_sq_sum += imp * k_val * k_val;
            }
            if code_sq_sum > 0.0 {
                d = (weighted_code_sum / code_sq_sum).max(0.0);
            }
        }
        let err = eval_err(d);
        if err < best_err {
            best_err = err;
            best_d = d;
        }
    }
    best_d
}

fn pack_iq4_subblock_nibbles(sub: &[f32], inv_d: f32) -> [u8; IQ4_NL_QS_BYTES] {
    let mut indices = [0u8; Q8_BLOCK_ELEMS];
    for (idx_slot, &w) in indices.iter_mut().zip(sub.iter()) {
        *idx_slot = nearest_iq4_nl_index(w * inv_d);
    }
    let mut qs = [0u8; IQ4_NL_QS_BYTES];
    for k in 0..IQ4_NL_QS_BYTES {
        let lo = (match indices.get(k) {
            Some(&val) => val,
            None => 0,
        }) & 0x0F;
        let hi = (match indices.get(k + IQ4_NL_QS_BYTES) {
            Some(&val) => val,
            None => 0,
        }) & 0x0F;
        if let Some(slot) = qs.get_mut(k) {
            *slot = lo | (hi << 4);
        }
    }
    qs
}

impl BlockIQ4_NL {
    /// Construct an all-zero [`BlockIQ4_NL`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0,
            qs: [0u8; IQ4_NL_QS_BYTES],
        }
    }

    /// Number of [`BlockIQ4_NL`] blocks required to cover `num_elems` elements.
    #[inline]
    #[must_use]
    pub const fn blocks_for_len(num_elems: usize) -> usize {
        num_elems.div_ceil(Q8_BLOCK_ELEMS)
    }

    /// Decode the `f16` scale factor `d` to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        f16_bits_to_f32(self.d)
    }

    /// Quantize a 32-element `f32` weight slice into a [`BlockIQ4_NL`].
    #[must_use]
    pub fn quantize_block(src: &[f32; Q8_BLOCK_ELEMS]) -> Self {
        Self::quantize_block_with_imatrix(src, None)
    }

    /// Quantize a 32-element `f32` weight slice into [`BlockIQ4_NL`] with optional importance weights (`L137.B.2`).
    #[must_use]
    pub fn quantize_block_with_imatrix(
        src: &[f32; Q8_BLOCK_ELEMS],
        weights: Option<&[f32; Q8_BLOCK_ELEMS]>,
    ) -> Self {
        let d = solve_iq4_subblock_scale(src, weights.map(<[f32; Q8_BLOCK_ELEMS]>::as_slice));
        if d <= 0.0 {
            return Self::zeroed();
        }
        let d_bits = f32_to_f16_bits(d);
        let d_f32 = f16_bits_to_f32(d_bits);
        let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
        Self {
            d: d_bits,
            qs: pack_iq4_subblock_nibbles(src, inv_d),
        }
    }

    /// Unpack the 32 codebook indices of this block into signed `i8` codebook values via [`KVALUES_IQ4NL`].
    #[inline]
    #[must_use]
    pub fn unpack_codebook_i8(&self) -> [i8; Q8_BLOCK_ELEMS] {
        let mut out = [0i8; Q8_BLOCK_ELEMS];
        for k in 0..IQ4_NL_QS_BYTES {
            let byte = match self.qs.get(k) {
                Some(&val) => val,
                None => 0,
            };
            let lo_idx = usize::from(byte & 0x0F);
            let hi_idx = usize::from((byte >> 4) & 0x0F);
            if let Some(slot_lo) = out.get_mut(k) {
                *slot_lo = match KVALUES_IQ4NL.get(lo_idx) {
                    Some(&val) => val,
                    None => 0,
                };
            }
            if let Some(slot_hi) = out.get_mut(k + IQ4_NL_QS_BYTES) {
                *slot_hi = match KVALUES_IQ4NL.get(hi_idx) {
                    Some(&val) => val,
                    None => 0,
                };
            }
        }
        out
    }

    /// Dequantize all 32 weights of this [`BlockIQ4_NL`] into `out`.
    #[inline]
    pub fn dequantize_into(&self, out: &mut [f32; Q8_BLOCK_ELEMS]) {
        let d = self.d_f32();
        let codes = self.unpack_codebook_i8();
        for (dst, &c) in out.iter_mut().zip(codes.iter()) {
            *dst = d * f32::from(c);
        }
    }
}

/// Pack 8 6-bit signed sub-block scales (`-32..=31`, stored as unsigned `0..=63` with bias `32`)
/// into `(scales_h: u16, scales_l: [u8; 4])` for [`BlockIQ4_XS`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn pack_scales_iq4_xs(sc_i8: &[i8; K_SUBBLOCKS]) -> (u16, [u8; 4]) {
    let mut scales_h = 0u16;
    let mut scales_l = [0u8; 4];
    for j in 0..K_SUBBLOCKS {
        let u = round_clamp_u8(
            f32::from(match sc_i8.get(j) {
                Some(&val) => val,
                None => 0,
            }) + 32.0,
            63,
        );
        let low4 = u & 0x0F;
        let high2 = u16::from((u >> 4) & 0x03);
        if let Some(sl_byte) = scales_l.get_mut(j >> 1) {
            *sl_byte |= low4 << ((j & 1) * 4);
        }
        scales_h |= high2 << (j * 2);
    }
    (scales_h, scales_l)
}

/// Unpack 8 signed sub-block scales (`-32..=31`) from `(scales_h, scales_l)` of [`BlockIQ4_XS`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn unpack_scales_iq4_xs(scales_h: u16, scales_l: &[u8; 4]) -> [i8; K_SUBBLOCKS] {
    let mut out = [0i8; K_SUBBLOCKS];
    for j in 0..K_SUBBLOCKS {
        let sl_byte = match scales_l.get(j >> 1) {
            Some(&val) => val,
            None => 0,
        };
        let low4 = (sl_byte >> ((j & 1) * 4)) & 0x0F;
        let high2 = match u8::try_from((scales_h >> (j * 2)) & 0x03).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let u = low4 | (high2 << 4);
        if let Some(slot) = out.get_mut(j) {
            *slot = round_clamp_i8(f32::from(u) - 32.0, -32, 31);
        }
    }
    out
}

/// Non-linear 4-bit 256-weight super-block (`IQ4_XS`, `136` bytes = `4.25` bits/weight, `L137.B.2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ4_XS {
    /// IEEE 754 `f16` super-block scale (`d`).
    pub d: u16,
    /// High 2 bits of each of the 8 6-bit sub-block scales.
    pub scales_h: u16,
    /// Low 4 bits of each of the 8 6-bit sub-block scales (`4` bytes).
    pub scales_l: [u8; 4],
    /// 8 sub-blocks × 16 bytes of 4-bit [`KVALUES_IQ4NL`] indices (`128` bytes).
    pub qs: [u8; 128],
}

const _: () = assert!(
    size_of::<BlockIQ4_XS>() == BLOCK_IQ4_XS_BYTES,
    "BlockIQ4_XS must be exactly 136 bytes"
);

impl Default for BlockIQ4_XS {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockIQ4_XS {
    /// Construct an all-zero [`Self`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0,
            scales_h: 0,
            scales_l: [0u8; 4],
            qs: [0u8; 128],
        }
    }

    /// Decode `d` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        f16_bits_to_f32(self.d)
    }

    /// Quantize a 256-element `f32` slice into [`Self`].
    #[must_use]
    pub fn quantize_superblock(src: &[f32; QK_K]) -> Self {
        Self::quantize_superblock_with_imatrix(src, None)
    }

    /// Quantize a 256-element `f32` slice into [`Self`] with optional importance weights (`L137.B.2`).
    #[must_use]
    pub fn quantize_superblock_with_imatrix(
        src: &[f32; QK_K],
        weights: Option<&[f32; QK_K]>,
    ) -> Self {
        let mut raw_sc = [0.0f32; K_SUBBLOCKS];
        let mut max_sc = 0.0f32;
        for (j, sub) in src.as_chunks::<Q8_BLOCK_ELEMS>().0.iter().enumerate() {
            let w_sub = weights.and_then(|w| w.get(j * Q8_BLOCK_ELEMS..(j + 1) * Q8_BLOCK_ELEMS));
            let s = solve_iq4_subblock_scale(sub, w_sub);
            if let Some(slot) = raw_sc.get_mut(j) {
                *slot = s;
            }
            if s > max_sc {
                max_sc = s;
            }
        }
        if max_sc <= 0.0 {
            return Self::zeroed();
        }
        let d_bits = f32_to_f16_bits(max_sc / 31.0);
        let d_f32 = f16_bits_to_f32(d_bits);
        let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };

        let mut sc_i8 = [0i8; K_SUBBLOCKS];
        let mut qs = [0u8; 128];
        for j in 0..K_SUBBLOCKS {
            let sub = src
                .get(j * Q8_BLOCK_ELEMS..(j + 1) * Q8_BLOCK_ELEMS)
                .map_or(&[][..], |s| s);
            let w_sub = weights.and_then(|w| w.get(j * Q8_BLOCK_ELEMS..(j + 1) * Q8_BLOCK_ELEMS));
            let sc_init = round_clamp_i8(
                (match raw_sc.get(j) {
                    Some(&val) => val,
                    None => 0.0,
                }) * inv_d,
                -32,
                31,
            );
            let mut best_sc = sc_init;
            if let Some(w_imp) = w_sub {
                let eval = |sc_c: i8| -> f32 {
                    let dl = d_f32 * f32::from(sc_c);
                    let inv = if dl.abs() > 0.0 { 1.0 / dl } else { 0.0 };
                    let mut err = 0.0f32;
                    for (&v, &wi) in sub.iter().zip(w_imp.iter()) {
                        let q_idx = nearest_iq4_nl_index(v * inv);
                        let k_val = f32::from(match KVALUES_IQ4NL.get(usize::from(q_idx)) {
                            Some(&val) => val,
                            None => 0,
                        });
                        let diff = dl * k_val - v;
                        err += wi.max(1e-8) * diff * diff;
                    }
                    err
                };
                let mut best_err = eval(sc_init);
                for sc_c in sc_init.saturating_sub(3).max(-32)..=sc_init.saturating_add(3).min(31) {
                    if sc_c == 0 {
                        continue;
                    }
                    let err = eval(sc_c);
                    if err < best_err {
                        best_err = err;
                        best_sc = sc_c;
                    }
                }
            }
            if let Some(slot) = sc_i8.get_mut(j) {
                *slot = best_sc;
            }
            let dl = d_f32 * f32::from(best_sc);
            let inv_dl = if dl.abs() > 0.0 { 1.0 / dl } else { 0.0 };
            let sub_qs = pack_iq4_subblock_nibbles(sub, inv_dl);
            if let Some(dst_slice) = qs.get_mut(j * 16..(j + 1) * 16) {
                dst_slice.copy_from_slice(&sub_qs);
            }
        }
        let (scales_h, scales_l) = pack_scales_iq4_xs(&sc_i8);
        Self {
            d: d_bits,
            scales_h,
            scales_l,
            qs,
        }
    }

    /// Dequantize all 256 weights of this [`Self`] into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; QK_K]) {
        let d = self.d_f32();
        let sc_i8 = unpack_scales_iq4_xs(self.scales_h, &self.scales_l);
        for j in 0..K_SUBBLOCKS {
            let dl = d * f32::from(match sc_i8.get(j) {
                Some(&val) => val,
                None => 0,
            });
            for k in 0..IQ4_NL_QS_BYTES {
                let byte = match self.qs.get(j * 16 + k) {
                    Some(&val) => val,
                    None => 0,
                };
                let lo = match KVALUES_IQ4NL.get(usize::from(byte & 0x0F)) {
                    Some(&val) => val,
                    None => 0,
                };
                let hi = match KVALUES_IQ4NL.get(usize::from((byte >> 4) & 0x0F)) {
                    Some(&val) => val,
                    None => 0,
                };
                if let Some(dst_lo) = out.get_mut(j * Q8_BLOCK_ELEMS + k) {
                    *dst_lo = dl * f32::from(lo);
                }
                if let Some(dst_hi) = out.get_mut(j * Q8_BLOCK_ELEMS + IQ4_NL_QS_BYTES + k) {
                    *dst_hi = dl * f32::from(hi);
                }
            }
        }
    }
}

fn solve_ternary_superblock(src: &[f32; QK_K], weights: Option<&[f32; QK_K]>) -> (u16, [i8; QK_K]) {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        return (0, [0i8; QK_K]);
    }
    let eval_err = |d_cand: f32| -> f32 {
        let inv = if d_cand > 0.0 { 1.0 / d_cand } else { 0.0 };
        let mut err = 0.0f32;
        for (i, &v) in src.iter().enumerate() {
            let imp = weights
                .and_then(|w| w.get(i).copied())
                .map_or(1.0, |x| x.max(1e-8));
            let t = round_clamp_i8(v * inv, -1, 1);
            let diff = d_cand * f32::from(t) - v;
            err += imp * diff * diff;
        }
        err
    };
    let mut best_d = amax * 0.7;
    let mut best_err = eval_err(best_d);
    for alpha in [0.40f32, 0.52, 0.64, 0.74, 0.84, 0.94, 1.0] {
        let mut d = amax * alpha;
        for _ in 0..2 {
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for (i, &v) in src.iter().enumerate() {
                let imp = weights
                    .and_then(|w| w.get(i).copied())
                    .map_or(1.0, |x| x.max(1e-8));
                let t = f32::from(round_clamp_i8(v * inv, -1, 1));
                num += imp * t * v;
                den += imp * t * t;
            }
            if den > 1e-12 {
                d = (num / den).max(0.0);
            }
        }
        let err = eval_err(d);
        if err < best_err {
            best_err = err;
            best_d = d;
        }
    }
    let d_bits = f32_to_f16_bits(best_d);
    let d_f32 = f16_bits_to_f32(d_bits);
    let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
    let mut trits = [0i8; QK_K];
    for (dst, &v) in trits.iter_mut().zip(src.iter()) {
        *dst = round_clamp_i8(v * inv_d, -1, 1);
    }
    (d_bits, trits)
}

/// Base-3 ternary 256-weight super-block (`TQ1_0`, `54` bytes = `1.6875` bits/weight, `L137.B.2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockTQ1_0 {
    /// First 240 trits packed 5 per byte in base-3 (`3^5 = 243 <= 255`, `48` bytes).
    pub qs: [u8; 48],
    /// Remaining 16 trits packed 4 per byte in base-3 (`3^4 = 81 <= 255`, `4` bytes).
    pub qh: [u8; 4],
    /// IEEE 754 `f16` super-block scale (`d`).
    pub d: u16,
}

const _: () = assert!(
    size_of::<BlockTQ1_0>() == BLOCK_TQ1_0_BYTES,
    "BlockTQ1_0 must be exactly 54 bytes"
);

impl Default for BlockTQ1_0 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockTQ1_0 {
    /// Construct an all-zero [`Self`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            qs: [0u8; 48],
            qh: [0u8; 4],
            d: 0,
        }
    }

    /// Decode `d` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        f16_bits_to_f32(self.d)
    }

    /// Quantize a 256-element `f32` slice into [`Self`].
    #[must_use]
    pub fn quantize_superblock(src: &[f32; QK_K]) -> Self {
        Self::quantize_superblock_with_imatrix(src, None)
    }

    /// Quantize a 256-element `f32` slice into [`Self`] with optional importance weights (`L137.B.2`).
    #[must_use]
    pub fn quantize_superblock_with_imatrix(
        src: &[f32; QK_K],
        weights: Option<&[f32; QK_K]>,
    ) -> Self {
        let (d_bits, trits) = solve_ternary_superblock(src, weights);
        let mut qs = [0u8; 48];
        for (b_idx, q_slot) in qs.iter_mut().enumerate() {
            let mut acc = 0u8;
            for (p, &pow) in POW3.iter().enumerate() {
                let t = match trits.get(b_idx * 5 + p) {
                    Some(&val) => val,
                    None => 0,
                };
                let u = round_clamp_u8(f32::from(t) + 1.0, 2);
                acc = acc.saturating_add(u.saturating_mul(pow));
            }
            *q_slot = acc;
        }
        let mut qh = [0u8; 4];
        for (b_idx, qh_slot) in qh.iter_mut().enumerate() {
            let mut acc = 0u8;
            for (p, &pow) in POW3.iter().take(4).enumerate() {
                let t = match trits.get(240 + b_idx * 4 + p) {
                    Some(&val) => val,
                    None => 0,
                };
                let u = round_clamp_u8(f32::from(t) + 1.0, 2);
                acc = acc.saturating_add(u.saturating_mul(pow));
            }
            *qh_slot = acc;
        }
        Self { qs, qh, d: d_bits }
    }

    /// Unpack all 256 signed trits (`-1, 0, +1`) of this [`Self`].
    #[inline]
    #[must_use]
    pub fn unpack_trits(&self) -> [i8; QK_K] {
        let mut out = [0i8; QK_K];
        for (b_idx, &byte) in self.qs.iter().enumerate() {
            for (p, &pow) in POW3.iter().enumerate() {
                let u = byte.div_euclid(pow) % 3;
                if let Some(dst) = out.get_mut(b_idx * 5 + p) {
                    *dst = round_clamp_i8(f32::from(u) - 1.0, -1, 1);
                }
            }
        }
        for (b_idx, &byte) in self.qh.iter().enumerate() {
            for (p, &pow) in POW3.iter().take(4).enumerate() {
                let u = byte.div_euclid(pow) % 3;
                if let Some(dst) = out.get_mut(240 + b_idx * 4 + p) {
                    *dst = round_clamp_i8(f32::from(u) - 1.0, -1, 1);
                }
            }
        }
        out
    }

    /// Dequantize all 256 weights of this [`Self`] into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; QK_K]) {
        let d = self.d_f32();
        let trits = self.unpack_trits();
        for (dst, &t) in out.iter_mut().zip(trits.iter()) {
            *dst = d * f32::from(t);
        }
    }
}

/// 2-bit ternary 256-weight super-block (`TQ2_0`, `66` bytes = `2.0625` bits/weight, `L137.B.2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockTQ2_0 {
    /// 256 2-bit unsigned trit codes (`0 -> -1`, `1 -> 0`, `2 -> +1`) packed 4 per byte (`64` bytes).
    pub qs: [u8; 64],
    /// IEEE 754 `f16` super-block scale (`d`).
    pub d: u16,
}

const _: () = assert!(
    size_of::<BlockTQ2_0>() == BLOCK_TQ2_0_BYTES,
    "BlockTQ2_0 must be exactly 66 bytes"
);

impl Default for BlockTQ2_0 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockTQ2_0 {
    /// Construct an all-zero [`Self`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            qs: [0u8; 64],
            d: 0,
        }
    }

    /// Decode `d` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        f16_bits_to_f32(self.d)
    }

    /// Quantize a 256-element `f32` slice into [`Self`].
    #[must_use]
    pub fn quantize_superblock(src: &[f32; QK_K]) -> Self {
        Self::quantize_superblock_with_imatrix(src, None)
    }

    /// Quantize a 256-element `f32` slice into [`Self`] with optional importance weights (`L137.B.2`).
    #[must_use]
    pub fn quantize_superblock_with_imatrix(
        src: &[f32; QK_K],
        weights: Option<&[f32; QK_K]>,
    ) -> Self {
        let (d_bits, trits) = solve_ternary_superblock(src, weights);
        let mut qs = [0u8; 64];
        for (b_idx, q_slot) in qs.iter_mut().enumerate() {
            let mut byte = 0u8;
            for p in 0..4 {
                let t = match trits.get(b_idx * 4 + p) {
                    Some(&val) => val,
                    None => 0,
                };
                let u = round_clamp_u8(f32::from(t) + 1.0, 2);
                byte |= (u & 0x03) << (p * 2);
            }
            *q_slot = byte;
        }
        Self { qs, d: d_bits }
    }

    /// Unpack all 256 signed trits (`-1, 0, +1`) of this [`Self`].
    #[inline]
    #[must_use]
    pub fn unpack_trits(&self) -> [i8; QK_K] {
        let mut out = [0i8; QK_K];
        for (b_idx, &byte) in self.qs.iter().enumerate() {
            for p in 0..4 {
                let u = (byte >> (p * 2)) & 0x03;
                if let Some(dst) = out.get_mut(b_idx * 4 + p) {
                    *dst = round_clamp_i8(f32::from(u) - 1.0, -1, 1);
                }
            }
        }
        out
    }

    /// Dequantize all 256 weights of this [`Self`] into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; QK_K]) {
        let d = self.d_f32();
        let trits = self.unpack_trits();
        for (dst, &t) in out.iter_mut().zip(trits.iter()) {
            *dst = d * f32::from(t);
        }
    }
}

/// Quantize a contiguous slice of `f32` weights into [`BlockIQ4_NL`] blocks.
pub fn quantize_row_iq4_nl(x: &[f32], out: &mut [BlockIQ4_NL]) {
    quantize_row_iq4_nl_with_imatrix(x, None, out);
}

/// Quantize a contiguous slice of `f32` weights into [`BlockIQ4_NL`] blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_iq4_nl_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockIQ4_NL],
) {
    let (chunks, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
    for (idx, (dst, chunk)) in out.iter_mut().zip(chunks.iter()).enumerate() {
        let w_chunk = imatrix.and_then(|row| {
            let col_idx = idx % (row.values.len().div_ceil(Q8_BLOCK_ELEMS).max(1));
            let slice = row.slice_range(col_idx * Q8_BLOCK_ELEMS, Q8_BLOCK_ELEMS)?;
            let mut arr = [1.0f32; Q8_BLOCK_ELEMS];
            arr.copy_from_slice(slice);
            Some(arr)
        });
        *dst = BlockIQ4_NL::quantize_block_with_imatrix(chunk, w_chunk.as_ref());
    }
}

/// Dequantize a slice of [`BlockIQ4_NL`] blocks into `out`.
pub fn dequantize_row_iq4_nl(blocks: &[BlockIQ4_NL], out: &mut [f32]) {
    let (out_chunks, _) = out.as_chunks_mut::<Q8_BLOCK_ELEMS>();
    for (blk, dst) in blocks.iter().zip(out_chunks.iter_mut()) {
        blk.dequantize_into(dst);
    }
}

/// Quantize a slice of `f32` weights into [`BlockIQ4_XS`] super-blocks (`L137.B.2`).
pub fn quantize_row_iq4_xs(x: &[f32], out: &mut [BlockIQ4_XS]) {
    quantize_row_iq4_xs_with_imatrix(x, None, out);
}

/// Quantize a slice of `f32` weights into [`BlockIQ4_XS`] super-blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_iq4_xs_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockIQ4_XS],
) {
    let (chunks, _) = x.as_chunks::<QK_K>();
    for (idx, (dst, chunk)) in out.iter_mut().zip(chunks.iter()).enumerate() {
        *dst = match extract_imatrix_chunk(imatrix, idx) {
            Some(w_chunk) => BlockIQ4_XS::quantize_superblock_with_imatrix(chunk, Some(&w_chunk)),
            None => BlockIQ4_XS::quantize_superblock(chunk),
        };
    }
}

/// Dequantize a slice of [`BlockIQ4_XS`] super-blocks into `out` (`L137.B.2`).
pub fn dequantize_row_iq4_xs(blocks: &[BlockIQ4_XS], out: &mut [f32]) {
    let (out_chunks, _) = out.as_chunks_mut::<QK_K>();
    for (blk, dst) in blocks.iter().zip(out_chunks.iter_mut()) {
        blk.dequantize_into(dst);
    }
}

/// Quantize a slice of `f32` weights into [`BlockTQ1_0`] super-blocks (`L137.B.2`).
pub fn quantize_row_tq1_0(x: &[f32], out: &mut [BlockTQ1_0]) {
    quantize_row_tq1_0_with_imatrix(x, None, out);
}

/// Quantize a slice of `f32` weights into [`BlockTQ1_0`] super-blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_tq1_0_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockTQ1_0],
) {
    let (chunks, _) = x.as_chunks::<QK_K>();
    for (idx, (dst, chunk)) in out.iter_mut().zip(chunks.iter()).enumerate() {
        *dst = match extract_imatrix_chunk(imatrix, idx) {
            Some(w_chunk) => BlockTQ1_0::quantize_superblock_with_imatrix(chunk, Some(&w_chunk)),
            None => BlockTQ1_0::quantize_superblock(chunk),
        };
    }
}

/// Dequantize a slice of [`BlockTQ1_0`] super-blocks into `out` (`L137.B.2`).
pub fn dequantize_row_tq1_0(blocks: &[BlockTQ1_0], out: &mut [f32]) {
    let (out_chunks, _) = out.as_chunks_mut::<QK_K>();
    for (blk, dst) in blocks.iter().zip(out_chunks.iter_mut()) {
        blk.dequantize_into(dst);
    }
}

/// Quantize a slice of `f32` weights into [`BlockTQ2_0`] super-blocks (`L137.B.2`).
pub fn quantize_row_tq2_0(x: &[f32], out: &mut [BlockTQ2_0]) {
    quantize_row_tq2_0_with_imatrix(x, None, out);
}

/// Quantize a slice of `f32` weights into [`BlockTQ2_0`] super-blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_tq2_0_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockTQ2_0],
) {
    let (chunks, _) = x.as_chunks::<QK_K>();
    for (idx, (dst, chunk)) in out.iter_mut().zip(chunks.iter()).enumerate() {
        *dst = match extract_imatrix_chunk(imatrix, idx) {
            Some(w_chunk) => BlockTQ2_0::quantize_superblock_with_imatrix(chunk, Some(&w_chunk)),
            None => BlockTQ2_0::quantize_superblock(chunk),
        };
    }
}

/// Dequantize a slice of [`BlockTQ2_0`] super-blocks into `out` (`L137.B.2`).
pub fn dequantize_row_tq2_0(blocks: &[BlockTQ2_0], out: &mut [f32]) {
    let (out_chunks, _) = out.as_chunks_mut::<QK_K>();
    for (blk, dst) in blocks.iter().zip(out_chunks.iter_mut()) {
        blk.dequantize_into(dst);
    }
}

/// Symmetric linear `Q4_0` (`-8..=7`, `18` bytes / `32` weights) reference quantize-dequantize
/// roundtrip for MSE comparison against [`BlockIQ4_NL`].
#[must_use]
pub fn quantize_dequantize_q4_0_reference(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (src_blk, dst_blk) in x.chunks(Q8_BLOCK_ELEMS).zip(out.chunks_mut(Q8_BLOCK_ELEMS)) {
        let mut amax = 0.0f32;
        for &v in src_blk {
            amax = amax.max(v.abs());
        }
        let d_bits = f32_to_f16_bits(amax / 8.0);
        let d = f16_bits_to_f32(d_bits);
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0u8; 16];
        for (j, qs_byte) in qs.iter_mut().enumerate() {
            let q0 = round_clamp_i8(src_blk.get(j).copied().unwrap_or(0.0) * inv_d, -8, 7);
            let q1 = round_clamp_i8(src_blk.get(j + 16).copied().unwrap_or(0.0) * inv_d, -8, 7);
            *qs_byte = ((q0 + 8).cast_unsigned() & 0x0F) | (((q1 + 8).cast_unsigned() & 0x0F) << 4);
        }
        let blk = crate::gguf_blocks::BlockQ4_0 { d: d_bits, qs };
        let mut blk_out = [0.0f32; 32];
        blk.dequantize_into(&mut blk_out);
        if let Some(src_slice) = blk_out.get(..dst_blk.len()) {
            dst_blk.copy_from_slice(src_slice);
        }
    }
    out
}

/// Evaluate the integer SIMD dot product of a [`BlockIQ4_NL`] row against pre-quantized [`BlockQ8_1`]
/// activation blocks on a specific [`Int8DotIsa`] (`L110.F.1`).
#[inline]
#[must_use]
pub fn group_dot_iq4_nl_q8_1_isa(
    w_blocks: &[BlockIQ4_NL],
    x_blocks: &[BlockQ8_1],
    isa: Int8DotIsa,
) -> f32 {
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        let codes = w_blk.unpack_codebook_i8();
        let dot_i32 = isa.dot_i8(&codes, &x_blk.qs);
        total += (w_blk.d_f32() * x_blk.d) * i32_to_f32(dot_i32);
    }
    total
}

/// Alias for [`group_dot_iq4_nl_q8_1_isa`].
#[inline]
#[must_use]
pub fn dot_row_iq4_nl_q8_1(
    w_blocks: &[BlockIQ4_NL],
    x_blocks: &[BlockQ8_1],
    isa: Int8DotIsa,
) -> f32 {
    group_dot_iq4_nl_q8_1_isa(w_blocks, x_blocks, isa)
}

/// Evaluate the integer SIMD dot product of a [`BlockIQ4_NL`] row against [`BlockQ8_1`] blocks
/// using [`Int8DotIsa::detect`] (`L110.F.1`).
#[inline]
#[must_use]
pub fn group_dot_iq4_nl_q8_1(w_blocks: &[BlockIQ4_NL], x_blocks: &[BlockQ8_1]) -> f32 {
    group_dot_iq4_nl_q8_1_isa(w_blocks, x_blocks, Int8DotIsa::detect())
}

/// Evaluate the integer dot product of a [`BlockIQ4_XS`] row against [`BlockQ8_K`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn group_dot_iq4_xs_q8_k(w_blocks: &[BlockIQ4_XS], x_blocks: &[BlockQ8_K]) -> f32 {
    let isa = Int8DotIsa::detect();
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        if x_blk.d == 0.0 {
            continue;
        }
        let d_all = w_blk.d_f32() * x_blk.d;
        let sc_i8 = unpack_scales_iq4_xs(w_blk.scales_h, &w_blk.scales_l);
        let mut sum_i32 = 0i32;
        for j in 0..K_SUBBLOCKS {
            let mut codes = [0i8; Q8_BLOCK_ELEMS];
            for k in 0..IQ4_NL_QS_BYTES {
                let byte = match w_blk.qs.get(j * 16 + k) {
                    Some(&val) => val,
                    None => 0,
                };
                if let Some(c_lo) = codes.get_mut(k) {
                    *c_lo = match KVALUES_IQ4NL.get(usize::from(byte & 0x0F)) {
                        Some(&val) => val,
                        None => 0,
                    };
                }
                if let Some(c_hi) = codes.get_mut(k + IQ4_NL_QS_BYTES) {
                    *c_hi = match KVALUES_IQ4NL.get(usize::from((byte >> 4) & 0x0F)) {
                        Some(&val) => val,
                        None => 0,
                    };
                }
            }
            let x_sub = x_blk
                .qs
                .get(j * Q8_BLOCK_ELEMS..(j + 1) * Q8_BLOCK_ELEMS)
                .map_or(&[][..], |s| s);
            let dot_j = isa.dot_i8(&codes, x_sub);
            sum_i32 += i32::from(match sc_i8.get(j) {
                Some(&val) => val,
                None => 0,
            }) * dot_j;
        }
        total += d_all * i32_to_f32(sum_i32);
    }
    total
}

/// Evaluate the integer dot product of a [`BlockTQ1_0`] row against [`BlockQ8_K`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn group_dot_tq1_0_q8_k(w_blocks: &[BlockTQ1_0], x_blocks: &[BlockQ8_K]) -> f32 {
    let isa = Int8DotIsa::detect();
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        if x_blk.d == 0.0 {
            continue;
        }
        let trits = w_blk.unpack_trits();
        let dot_i32 = isa.dot_i8(&trits, &x_blk.qs);
        total += (w_blk.d_f32() * x_blk.d) * i32_to_f32(dot_i32);
    }
    total
}

/// Evaluate the integer dot product of a [`BlockTQ2_0`] row against [`BlockQ8_K`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn group_dot_tq2_0_q8_k(w_blocks: &[BlockTQ2_0], x_blocks: &[BlockQ8_K]) -> f32 {
    let isa = Int8DotIsa::detect();
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        if x_blk.d == 0.0 {
            continue;
        }
        let trits = w_blk.unpack_trits();
        let dot_i32 = isa.dot_i8(&trits, &x_blk.qs);
        total += (w_blk.d_f32() * x_blk.d) * i32_to_f32(dot_i32);
    }
    total
}

/// Evaluate `out = W * x` where `W` (`[out_features, in_features / 32]`) is quantized in [`BlockIQ4_NL`]
/// and `x` (`[in_features]`) is quantized once into [`BlockQ8_1`] (`L110.F.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_iq4_nl(
    w_iq4: &[BlockIQ4_NL],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if in_features == 0 || !in_features.is_multiple_of(Q8_BLOCK_ELEMS) {
        return Err(Error::InvalidShape(format!(
            "qmv_iq4_nl: in_features ({in_features}) must be a non-zero multiple of {Q8_BLOCK_ELEMS}"
        )));
    }
    let blocks_per_row = in_features.div_euclid(Q8_BLOCK_ELEMS);
    if w_iq4.len() != out_features * blocks_per_row {
        return Err(Error::InvalidShape(format!(
            "qmv_iq4_nl: w_iq4.len() ({}) != out_features ({out_features}) * blocks_per_row ({blocks_per_row})",
            w_iq4.len()
        )));
    }
    if x.len() != in_features || out.len() != out_features {
        return Err(Error::InvalidShape(
            "qmv_iq4_nl: x or out slice length mismatch".to_owned(),
        ));
    }

    let mut x_q8 = vec![BlockQ8_1::default(); blocks_per_row];
    quantize_row_q8_1(x, &mut x_q8);
    let isa = Int8DotIsa::detect();
    for (row_w, dst) in w_iq4.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
        *dst = group_dot_iq4_nl_q8_1_isa(row_w, &x_q8, isa);
    }
    Ok(())
}

/// Evaluate `out = W * x` for a [`BlockIQ4_XS`] weight matrix `W` (`L137.B.2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_iq4_xs(
    w_iq4_xs: &[BlockIQ4_XS],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if in_features == 0 || !in_features.is_multiple_of(QK_K) {
        return Err(Error::InvalidShape(format!(
            "qmv_iq4_xs: in_features ({in_features}) must be a non-zero multiple of {QK_K}"
        )));
    }
    let blocks_per_row = in_features.div_euclid(QK_K);
    if w_iq4_xs.len() != out_features * blocks_per_row
        || x.len() != in_features
        || out.len() != out_features
    {
        return Err(Error::InvalidShape(
            "qmv_iq4_xs: slice length mismatch".to_owned(),
        ));
    }
    let mut x_q8_k = vec![BlockQ8_K::zeroed(); blocks_per_row];
    quantize_row_q8_k(x, &mut x_q8_k);
    for (row_w, dst) in w_iq4_xs.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
        *dst = group_dot_iq4_xs_q8_k(row_w, &x_q8_k);
    }
    Ok(())
}

/// Evaluate `out = W * x` for a [`BlockTQ1_0`] weight matrix `W` (`L137.B.2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_tq1_0(
    w_tq1: &[BlockTQ1_0],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if in_features == 0 || !in_features.is_multiple_of(QK_K) {
        return Err(Error::InvalidShape(format!(
            "qmv_tq1_0: in_features ({in_features}) must be a non-zero multiple of {QK_K}"
        )));
    }
    let blocks_per_row = in_features.div_euclid(QK_K);
    if w_tq1.len() != out_features * blocks_per_row
        || x.len() != in_features
        || out.len() != out_features
    {
        return Err(Error::InvalidShape(
            "qmv_tq1_0: slice length mismatch".to_owned(),
        ));
    }
    let mut x_q8_k = vec![BlockQ8_K::zeroed(); blocks_per_row];
    quantize_row_q8_k(x, &mut x_q8_k);
    for (row_w, dst) in w_tq1.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
        *dst = group_dot_tq1_0_q8_k(row_w, &x_q8_k);
    }
    Ok(())
}

/// Evaluate `out = W * x` for a [`BlockTQ2_0`] weight matrix `W` (`L137.B.2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_tq2_0(
    w_tq2: &[BlockTQ2_0],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if in_features == 0 || !in_features.is_multiple_of(QK_K) {
        return Err(Error::InvalidShape(format!(
            "qmv_tq2_0: in_features ({in_features}) must be a non-zero multiple of {QK_K}"
        )));
    }
    let blocks_per_row = in_features.div_euclid(QK_K);
    if w_tq2.len() != out_features * blocks_per_row
        || x.len() != in_features
        || out.len() != out_features
    {
        return Err(Error::InvalidShape(
            "qmv_tq2_0: slice length mismatch".to_owned(),
        ));
    }
    let mut x_q8_k = vec![BlockQ8_K::zeroed(); blocks_per_row];
    quantize_row_q8_k(x, &mut x_q8_k);
    for (row_w, dst) in w_tq2.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
        *dst = group_dot_tq2_0_q8_k(row_w, &x_q8_k);
    }
    Ok(())
}

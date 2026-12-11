//! Hierarchical 256-weight K-quant super-blocks (`BlockQ2_K`, `BlockQ3_K`, `BlockQ4_K`, `BlockQ5_K`, `BlockQ6_K`, `BlockQ8_K`, `L110.F.1`, `L137.B.2`).
//!
//! Groups `256` weights (`8` sub-blocks of `32` weights or `16` sub-blocks of `16` weights)
//! under `f16` super-scales (`d`, `dmin`) and packed sub-block scales/mins matching `llama.cpp`
//! binary layouts, with importance-matrix (`imatrix`) weighted MSE quantization and `Q8_K`
//! integer dot-product kernels.

use flm_simd::{Q4_WORDS_PER_BLOCK32, Q8_BLOCK_ELEMS};

pub(crate) use crate::calibration::quantizers::extract_imatrix_chunk;
pub use crate::calibration::quantizers::{
    get_scale_min_k4, pack_scale_min_k4, pack_scales_q3_k, unpack_scales_q3_k,
};
use crate::{
    calibration::quantizers::{
        compute_k36_scales, compute_k45_scales, refine_discrete_affine_codes, round_clamp_i8,
        round_clamp_u8, solve_subblock_affine,
    },
    convert::{f16_bits_to_f32, f32_to_f16_bits},
};

/// Number of weights per K-quant super-block (`256`).
pub const QK_K: usize = 256;
/// Number of 32-weight sub-blocks per 256-weight super-block (`8`).
pub const K_SUBBLOCKS: usize = 8;
/// Number of 16-weight sub-blocks per 256-weight super-block (`16`).
pub const K_SUBBLOCKS_16: usize = 16;
/// Alias for [`K_SUBBLOCKS`] (`8`).
pub const Q4_K_NUM_SUBBLOCKS: usize = K_SUBBLOCKS;
/// Number of packed 6-bit scale/min bytes per [`BlockQ4_K`] (`12`).
pub const K_SCALE_BYTES: usize = 12;
/// Alias for [`K_SCALE_BYTES`] (`12`).
pub const Q4_K_SCALE_BYTES: usize = K_SCALE_BYTES;
/// Number of packed 4-bit nibble bytes per [`BlockQ4_K`] (`128`).
pub const Q4_K_QS_BYTES: usize = 128;

/// Exact byte size of a single [`BlockQ2_K`] super-block (`84 B` = `2.625 bpw`).
pub const BLOCK_Q2_K_BYTES: usize = 84;
/// Exact byte size of a single [`BlockQ3_K`] super-block (`110 B` = `3.4375 bpw`).
pub const BLOCK_Q3_K_BYTES: usize = 110;
/// Exact byte size of a single [`BlockQ4_K`] super-block (`144 B` = `4.50 bpw`).
pub const BLOCK_Q4_K_BYTES: usize = 144;
/// Exact byte size of a single [`BlockQ5_K`] super-block (`176 B` = `5.50 bpw`).
pub const BLOCK_Q5_K_BYTES: usize = 176;
/// Exact byte size of a single [`BlockQ6_K`] super-block (`210 B` = `6.5625 bpw`).
pub const BLOCK_Q6_K_BYTES: usize = 210;

/// Maximum unsigned 6-bit integer value (`63`) for sub-block scales and mins.
pub const MAX_6BIT_VAL: u8 = 63;
/// Alias for [`MAX_6BIT_VAL`] (`63`).
pub const MAX_SUBBLOCK_SCALE_U8: u8 = MAX_6BIT_VAL;
/// Maximum unsigned 4-bit nibble value (`15.0`).
pub const MAX_Q4_K_NIBBLE_F32: f32 = 15.0;
/// Maximum signed 8-bit integer magnitude (`127.0`) for [`BlockQ8_K`].
const MAX_Q8_K_F32: f32 = 127.0;

/// Hierarchical 256-weight 4-bit super-block (`Q4_K`, `144` bytes = `4.50` bits/weight).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_K {
    /// Super-block `f16` scale factor (`d`) multiplying the 6-bit sub-block scales `sc[0..8]`.
    pub d: u16,
    /// Super-block `f16` minimum factor (`dmin`) multiplying the 6-bit sub-block mins `m[0..8]`.
    pub dmin: u16,
    /// Packed 6-bit unsigned sub-block scales (`sc[0..8]`) and mins (`m[0..8]`).
    pub scales: [u8; K_SCALE_BYTES],
    /// Packed 4-bit unsigned weights (`256` nibbles in `128` bytes, grouped in `64`-weight chunks).
    pub qs: [u8; Q4_K_QS_BYTES],
}

const _: () = assert!(
    size_of::<BlockQ4_K>() == BLOCK_Q4_K_BYTES,
    "BlockQ4_K must be exactly 144 bytes"
);

impl Default for BlockQ4_K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ4_K {
    /// Construct an all-zero [`BlockQ4_K`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0,
            dmin: 0,
            scales: [0u8; K_SCALE_BYTES],
            qs: [0u8; Q4_K_QS_BYTES],
        }
    }

    /// Number of [`BlockQ4_K`] super-blocks required to cover `num_elems` elements.
    #[inline]
    #[must_use]
    pub const fn blocks_for_len(num_elems: usize) -> usize {
        num_elems.div_ceil(QK_K)
    }

    /// Decode the super-block scale `d` from IEEE 754 `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        f16_bits_to_f32(self.d)
    }

    /// Decode the super-block minimum factor `dmin` from IEEE 754 `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn dmin_f32(&self) -> f32 {
        f16_bits_to_f32(self.dmin)
    }

    /// Quantize a 256-element `f32` weight slice into a single [`BlockQ4_K`] super-block.
    #[must_use]
    pub fn quantize_superblock(src: &[f32; QK_K]) -> Self {
        Self::quantize_superblock_with_imatrix(src, None)
    }

    /// Quantize a 256-element `f32` weight slice into [`BlockQ4_K`] with optional importance weights (`L137.B.2`).
    #[must_use]
    pub fn quantize_superblock_with_imatrix(
        src: &[f32; QK_K],
        weights: Option<&[f32; QK_K]>,
    ) -> Self {
        let sp = compute_k45_scales(src, weights, 15);
        let mut qs = [0u8; Q4_K_QS_BYTES];

        for chunk in 0..4 {
            let (j_lo, j_hi) = (chunk * 2, chunk * 2 + 1);
            let sc_lo = sp.d_f32
                * f32::from(match sp.sc_u8.get(j_lo) {
                    Some(&val) => val,
                    None => 0,
                });
            let min_lo = sp.dmin_f32
                * f32::from(match sp.m_u8.get(j_lo) {
                    Some(&val) => val,
                    None => 0,
                });
            let inv_sc_lo = if sc_lo > 0.0 { 1.0 / sc_lo } else { 0.0 };
            let sc_hi = sp.d_f32
                * f32::from(match sp.sc_u8.get(j_hi) {
                    Some(&val) => val,
                    None => 0,
                });
            let min_hi = sp.dmin_f32
                * f32::from(match sp.m_u8.get(j_hi) {
                    Some(&val) => val,
                    None => 0,
                });
            let inv_sc_hi = if sc_hi > 0.0 { 1.0 / sc_hi } else { 0.0 };

            let sub_lo = src
                .get(j_lo * Q8_BLOCK_ELEMS..(j_lo + 1) * Q8_BLOCK_ELEMS)
                .map_or(&[][..], |s| s);
            let sub_hi = src
                .get(j_hi * Q8_BLOCK_ELEMS..(j_hi + 1) * Q8_BLOCK_ELEMS)
                .map_or(&[][..], |s| s);

            for k in 0..Q8_BLOCK_ELEMS {
                let q_lo = round_clamp_u8(
                    ((match sub_lo.get(k) {
                        Some(&val) => val,
                        None => 0.0,
                    }) + min_lo)
                        * inv_sc_lo,
                    15,
                );
                let q_hi = round_clamp_u8(
                    ((match sub_hi.get(k) {
                        Some(&val) => val,
                        None => 0.0,
                    }) + min_hi)
                        * inv_sc_hi,
                    15,
                );
                if let Some(q_byte) = qs.get_mut(chunk * Q8_BLOCK_ELEMS + k) {
                    *q_byte = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
                }
            }
        }

        Self {
            d: sp.d_bits,
            dmin: sp.dmin_bits,
            scales: sp.packed,
            qs,
        }
    }

    /// Dequantize all 256 weights of this [`BlockQ4_K`] super-block into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; QK_K]) {
        let (d, dmin) = (self.d_f32(), self.dmin_f32());
        for chunk in 0..4 {
            let (j_lo, j_hi) = (chunk * 2, chunk * 2 + 1);
            let (sc_lo_u8, m_lo_u8) = get_scale_min_k4(j_lo, &self.scales);
            let (sc_hi_u8, m_hi_u8) = get_scale_min_k4(j_hi, &self.scales);
            let (d_lo, min_lo) = (d * f32::from(sc_lo_u8), dmin * f32::from(m_lo_u8));
            let (d_hi, min_hi) = (d * f32::from(sc_hi_u8), dmin * f32::from(m_hi_u8));

            for k in 0..Q8_BLOCK_ELEMS {
                let byte = match self.qs.get(chunk * Q8_BLOCK_ELEMS + k) {
                    Some(&val) => val,
                    None => 0,
                };
                if let Some(dst_lo) = out.get_mut(j_lo * Q8_BLOCK_ELEMS + k) {
                    *dst_lo = d_lo * f32::from(byte & 0x0F) - min_lo;
                }
                if let Some(dst_hi) = out.get_mut(j_hi * Q8_BLOCK_ELEMS + k) {
                    *dst_hi = d_hi * f32::from((byte >> 4) & 0x0F) - min_hi;
                }
            }
        }
    }

    /// Extract the 32 4-bit nibbles of sub-block `j in 0..8` as four packed `u32` words (8 nibbles/word).
    #[inline]
    #[must_use]
    pub fn subblock_packed_u32(&self, j: usize) -> [u32; Q4_WORDS_PER_BLOCK32] {
        let (chunk, is_high) = (j >> 1, (j & 1) != 0);
        let base_byte = chunk * Q8_BLOCK_ELEMS;
        let mut words = [0u32; Q4_WORDS_PER_BLOCK32];
        for (w_idx, word_slot) in words.iter_mut().enumerate() {
            let mut acc = 0u32;
            for nib_idx in 0..8 {
                let byte = match self.qs.get(base_byte + w_idx * 8 + nib_idx) {
                    Some(&val) => val,
                    None => 0,
                };
                let nib = if is_high {
                    (byte >> 4) & 0x0F
                } else {
                    byte & 0x0F
                };
                acc |= u32::from(nib) << (nib_idx * 4);
            }
            *word_slot = acc;
        }
        words
    }
}

/// Hierarchical 256-weight 2-bit super-block (`Q2_K`, `84` bytes = `2.625` bits/weight, `L137.B.2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ2_K {
    /// 16 sub-block scales (low 4 bits) and mins (high 4 bits), 16 weights per sub-block.
    pub scales: [u8; K_SUBBLOCKS_16],
    /// 256 2-bit unsigned weights (`0..=3`) packed 4 per byte (`64` bytes).
    pub qs: [u8; 64],
    /// Super-block `f16` scale factor (`d`).
    pub d: u16,
    /// Super-block `f16` minimum factor (`dmin`).
    pub dmin: u16,
}

const _: () = assert!(
    size_of::<BlockQ2_K>() == BLOCK_Q2_K_BYTES,
    "BlockQ2_K must be exactly 84 bytes"
);

impl Default for BlockQ2_K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ2_K {
    /// Construct an all-zero [`Self`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            scales: [0u8; K_SUBBLOCKS_16],
            qs: [0u8; 64],
            d: 0,
            dmin: 0,
        }
    }

    /// Decode `d` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        f16_bits_to_f32(self.d)
    }

    /// Decode `dmin` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn dmin_f32(&self) -> f32 {
        f16_bits_to_f32(self.dmin)
    }

    /// Quantize a 256-element `f32` slice into a [`Self`] super-block.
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
        let mut raw_sc = [0.0f32; K_SUBBLOCKS_16];
        let mut raw_m = [0.0f32; K_SUBBLOCKS_16];
        let (mut max_sc, mut max_m) = (0.0f32, 0.0f32);

        for (j, sub) in src.as_chunks::<16>().0.iter().enumerate() {
            let w_sub = weights.and_then(|w| w.get(j * 16..(j + 1) * 16));
            let (sc, m) = solve_subblock_affine(sub, w_sub, 3);
            if let Some(s) = raw_sc.get_mut(j) {
                *s = sc;
            }
            if let Some(ms) = raw_m.get_mut(j) {
                *ms = m;
            }
            max_sc = max_sc.max(sc);
            max_m = max_m.max(m);
        }

        let d_bits = if max_sc > 0.0 {
            f32_to_f16_bits(max_sc / 15.0)
        } else {
            0
        };
        let dmin_bits = if max_m > 0.0 {
            f32_to_f16_bits(max_m / 15.0)
        } else {
            0
        };
        let (d_f32, dmin_f32) = (f16_bits_to_f32(d_bits), f16_bits_to_f32(dmin_bits));
        let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
        let inv_dmin = if dmin_f32 > 0.0 { 1.0 / dmin_f32 } else { 0.0 };

        let mut scales = [0u8; K_SUBBLOCKS_16];
        let mut qs = [0u8; 64];

        for j in 0..K_SUBBLOCKS_16 {
            let sc_init = round_clamp_u8(
                (match raw_sc.get(j) {
                    Some(&val) => val,
                    None => 0.0,
                }) * inv_d,
                15,
            );
            let m_init = round_clamp_u8(
                (match raw_m.get(j) {
                    Some(&val) => val,
                    None => 0.0,
                }) * inv_dmin,
                15,
            );
            let sub = src.get(j * 16..(j + 1) * 16).map_or(&[][..], |s| s);
            let w_sub = weights.and_then(|w| w.get(j * 16..(j + 1) * 16));
            let (sc_u4, m_u4) = refine_discrete_affine_codes(
                sub,
                w_sub,
                (d_f32, dmin_f32),
                (sc_init, m_init),
                (15, 3),
            );
            if let Some(slot) = scales.get_mut(j) {
                *slot = (sc_u4 & 0x0F) | ((m_u4 & 0x0F) << 4);
            }

            let (sc_eff, m_eff) = (d_f32 * f32::from(sc_u4), dmin_f32 * f32::from(m_u4));
            let inv_sc = if sc_eff > 0.0 { 1.0 / sc_eff } else { 0.0 };
            let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
            let shift = (s_idx * 2) & 7;
            for l in 0..16 {
                let v = match sub.get(l) {
                    Some(&val) => val,
                    None => 0.0,
                };
                let q = round_clamp_u8((v + m_eff) * inv_sc, 3);
                if let Some(q_byte) = qs.get_mut(half * 32 + sub_half * 16 + l) {
                    *q_byte |= (q & 0x03) << shift;
                }
            }
        }

        Self {
            scales,
            qs,
            d: d_bits,
            dmin: dmin_bits,
        }
    }

    /// Dequantize all 256 weights of this [`Self`] into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; QK_K]) {
        let (d, dmin) = (self.d_f32(), self.dmin_f32());
        for j in 0..K_SUBBLOCKS_16 {
            let sc_byte = match self.scales.get(j) {
                Some(&val) => val,
                None => 0,
            };
            let (dl, ml) = (
                d * f32::from(sc_byte & 0x0F),
                dmin * f32::from(sc_byte >> 4),
            );
            let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
            let shift = (s_idx * 2) & 7;
            for l in 0..16 {
                let q_byte = match self.qs.get(half * 32 + sub_half * 16 + l) {
                    Some(&val) => val,
                    None => 0,
                };
                if let Some(dst) = out.get_mut(j * 16 + l) {
                    *dst = dl * f32::from((q_byte >> shift) & 0x03) - ml;
                }
            }
        }
    }
}

/// Hierarchical 256-weight 3-bit super-block (`Q3_K`, `110` bytes = `3.4375` bits/weight, `L137.B.2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ3_K {
    /// High bit (bit 2) of each of the 256 3-bit signed weights (`32` bytes).
    pub hmask: [u8; 32],
    /// Low 2 bits (bits 0..1) of each of the 256 3-bit signed weights (`64` bytes).
    pub qs: [u8; 64],
    /// Packed 6-bit signed scales (`-32..=31`) for 16 sub-blocks of 16 weights (`12` bytes).
    pub scales: [u8; K_SCALE_BYTES],
    /// Super-block `f16` scale factor (`d`).
    pub d: u16,
}

const _: () = assert!(
    size_of::<BlockQ3_K>() == BLOCK_Q3_K_BYTES,
    "BlockQ3_K must be exactly 110 bytes"
);

impl Default for BlockQ3_K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ3_K {
    /// Construct an all-zero [`Self`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            hmask: [0u8; 32],
            qs: [0u8; 64],
            scales: [0u8; K_SCALE_BYTES],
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
        let (d_bits, d_f32, sc_i8) = compute_k36_scales(src, weights, (-4, 3), (-32, 31));
        let mut unsigned_scales = [32u8; K_SUBBLOCKS_16];
        let mut hmask = [0u8; 32];
        let mut qs = [0u8; 64];

        for j in 0..K_SUBBLOCKS_16 {
            let best_sc = match sc_i8.get(j) {
                Some(&val) => val,
                None => 0,
            };
            if let Some(slot) = unsigned_scales.get_mut(j) {
                *slot = round_clamp_u8(f32::from(best_sc) + 32.0, 63);
            }
            let sub = src.get(j * 16..(j + 1) * 16).map_or(&[][..], |s| s);
            let dl = d_f32 * f32::from(best_sc);
            let inv_dl = if dl.abs() > 0.0 { 1.0 / dl } else { 0.0 };
            let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
            let shift = (s_idx * 2) & 7;
            let h_bit = (half * 4 + s_idx) & 7;

            for l in 0..16 {
                let q_signed = round_clamp_i8(
                    (match sub.get(l) {
                        Some(&val) => val,
                        None => 0.0,
                    }) * inv_dl,
                    -4,
                    3,
                );
                let u = round_clamp_u8(f32::from(q_signed) + 4.0, 7);
                let byte_idx = sub_half * 16 + l;
                if let Some(q_byte) = qs.get_mut(half * 32 + byte_idx) {
                    *q_byte |= (u & 0x03) << shift;
                }
                if (u & 0x04) != 0
                    && let Some(hm_byte) = hmask.get_mut(byte_idx)
                {
                    *hm_byte |= 1u8 << h_bit;
                }
            }
        }

        Self {
            hmask,
            qs,
            scales: pack_scales_q3_k(&unsigned_scales),
            d: d_bits,
        }
    }

    /// Dequantize all 256 weights of this [`Self`] into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; QK_K]) {
        let d = self.d_f32();
        let sc_i8 = unpack_scales_q3_k(&self.scales);
        for j in 0..K_SUBBLOCKS_16 {
            let dl = d * f32::from(match sc_i8.get(j) {
                Some(&val) => val,
                None => 0,
            });
            let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
            let shift = (s_idx * 2) & 7;
            let h_bit = (half * 4 + s_idx) & 7;

            for l in 0..16 {
                let byte_idx = sub_half * 16 + l;
                let q_low = ((match self.qs.get(half * 32 + byte_idx) {
                    Some(&val) => val,
                    None => 0,
                }) >> shift)
                    & 0x03;
                let q_hi = (((match self.hmask.get(byte_idx) {
                    Some(&val) => val,
                    None => 0,
                }) >> h_bit)
                    & 0x01)
                    << 2;
                if let Some(dst) = out.get_mut(j * 16 + l) {
                    *dst = dl * (f32::from(q_low | q_hi) - 4.0);
                }
            }
        }
    }
}

/// Hierarchical 256-weight 5-bit super-block (`Q5_K`, `176` bytes = `5.50` bits/weight, `L137.B.2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ5_K {
    /// Super-block `f16` scale factor (`d`).
    pub d: u16,
    /// Super-block `f16` minimum factor (`dmin`).
    pub dmin: u16,
    /// Packed 6-bit unsigned sub-block scales (`sc[0..8]`) and mins (`m[0..8]`).
    pub scales: [u8; K_SCALE_BYTES],
    /// High (5th) bit of each of the 256 weights (`32` bytes).
    pub qh: [u8; 32],
    /// Low 4 bits of each of the 256 weights (`128` bytes).
    pub qs: [u8; Q4_K_QS_BYTES],
}

const _: () = assert!(
    size_of::<BlockQ5_K>() == BLOCK_Q5_K_BYTES,
    "BlockQ5_K must be exactly 176 bytes"
);

impl Default for BlockQ5_K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ5_K {
    /// Construct an all-zero [`Self`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0,
            dmin: 0,
            scales: [0u8; K_SCALE_BYTES],
            qh: [0u8; 32],
            qs: [0u8; Q4_K_QS_BYTES],
        }
    }

    /// Decode `d` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        f16_bits_to_f32(self.d)
    }

    /// Decode `dmin` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn dmin_f32(&self) -> f32 {
        f16_bits_to_f32(self.dmin)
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
        let sp = compute_k45_scales(src, weights, 31);
        let mut qh = [0u8; 32];
        let mut qs = [0u8; Q4_K_QS_BYTES];

        for chunk in 0..4 {
            let (j_lo, j_hi) = (chunk * 2, chunk * 2 + 1);
            let sc_lo = sp.d_f32
                * f32::from(match sp.sc_u8.get(j_lo) {
                    Some(&val) => val,
                    None => 0,
                });
            let min_lo = sp.dmin_f32
                * f32::from(match sp.m_u8.get(j_lo) {
                    Some(&val) => val,
                    None => 0,
                });
            let inv_sc_lo = if sc_lo > 0.0 { 1.0 / sc_lo } else { 0.0 };
            let sc_hi = sp.d_f32
                * f32::from(match sp.sc_u8.get(j_hi) {
                    Some(&val) => val,
                    None => 0,
                });
            let min_hi = sp.dmin_f32
                * f32::from(match sp.m_u8.get(j_hi) {
                    Some(&val) => val,
                    None => 0,
                });
            let inv_sc_hi = if sc_hi > 0.0 { 1.0 / sc_hi } else { 0.0 };

            let sub_lo = src
                .get(j_lo * Q8_BLOCK_ELEMS..(j_lo + 1) * Q8_BLOCK_ELEMS)
                .map_or(&[][..], |s| s);
            let sub_hi = src
                .get(j_hi * Q8_BLOCK_ELEMS..(j_hi + 1) * Q8_BLOCK_ELEMS)
                .map_or(&[][..], |s| s);

            for k in 0..Q8_BLOCK_ELEMS {
                let q_lo = round_clamp_u8(
                    ((match sub_lo.get(k) {
                        Some(&val) => val,
                        None => 0.0,
                    }) + min_lo)
                        * inv_sc_lo,
                    31,
                );
                let q_hi = round_clamp_u8(
                    ((match sub_hi.get(k) {
                        Some(&val) => val,
                        None => 0.0,
                    }) + min_hi)
                        * inv_sc_hi,
                    31,
                );
                if let Some(q_byte) = qs.get_mut(chunk * Q8_BLOCK_ELEMS + k) {
                    *q_byte = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
                }
                if let Some(qh_byte) = qh.get_mut(k) {
                    if (q_lo & 0x10) != 0 {
                        *qh_byte |= 1u8 << (j_lo & 7);
                    }
                    if (q_hi & 0x10) != 0 {
                        *qh_byte |= 1u8 << (j_hi & 7);
                    }
                }
            }
        }

        Self {
            d: sp.d_bits,
            dmin: sp.dmin_bits,
            scales: sp.packed,
            qh,
            qs,
        }
    }

    /// Dequantize all 256 weights of this [`Self`] into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; QK_K]) {
        let (d, dmin) = (self.d_f32(), self.dmin_f32());
        for chunk in 0..4 {
            let (j_lo, j_hi) = (chunk * 2, chunk * 2 + 1);
            let (sc_lo_u8, m_lo_u8) = get_scale_min_k4(j_lo, &self.scales);
            let (sc_hi_u8, m_hi_u8) = get_scale_min_k4(j_hi, &self.scales);
            let (d_lo, min_lo) = (d * f32::from(sc_lo_u8), dmin * f32::from(m_lo_u8));
            let (d_hi, min_hi) = (d * f32::from(sc_hi_u8), dmin * f32::from(m_hi_u8));

            for k in 0..Q8_BLOCK_ELEMS {
                let low_nibble_byte = match self.qs.get(chunk * Q8_BLOCK_ELEMS + k) {
                    Some(&val) => val,
                    None => 0,
                };
                let high_bit_byte = match self.qh.get(k) {
                    Some(&val) => val,
                    None => 0,
                };
                let hi_lo = ((high_bit_byte >> (j_lo & 7)) & 1) << 4;
                let hi_hi = ((high_bit_byte >> (j_hi & 7)) & 1) << 4;
                if let Some(dst_lo) = out.get_mut(j_lo * Q8_BLOCK_ELEMS + k) {
                    *dst_lo = d_lo * f32::from((low_nibble_byte & 0x0F) | hi_lo) - min_lo;
                }
                if let Some(dst_hi) = out.get_mut(j_hi * Q8_BLOCK_ELEMS + k) {
                    *dst_hi = d_hi * f32::from(((low_nibble_byte >> 4) & 0x0F) | hi_hi) - min_hi;
                }
            }
        }
    }
}

/// Hierarchical 256-weight 6-bit super-block (`Q6_K`, `210` bytes = `6.5625` bits/weight, `L137.B.2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ6_K {
    /// Low 4 bits of each of the 256 6-bit weights (`128` bytes).
    pub ql: [u8; 128],
    /// High 2 bits of each of the 256 6-bit weights (`64` bytes).
    pub qh: [u8; 64],
    /// Signed `i8` scales for each of the 16 sub-blocks of 16 weights (`16` bytes).
    pub scales: [i8; K_SUBBLOCKS_16],
    /// Super-block `f16` scale factor (`d`).
    pub d: u16,
}

const _: () = assert!(
    size_of::<BlockQ6_K>() == BLOCK_Q6_K_BYTES,
    "BlockQ6_K must be exactly 210 bytes"
);

impl Default for BlockQ6_K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ6_K {
    /// Construct an all-zero [`Self`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            ql: [0u8; 128],
            qh: [0u8; 64],
            scales: [0i8; K_SUBBLOCKS_16],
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
        let (d_bits, d_f32, scales) = compute_k36_scales(src, weights, (-32, 31), (-127, 127));
        let mut q_unsigned = [32u8; QK_K];

        for j in 0..K_SUBBLOCKS_16 {
            let sub = src.get(j * 16..(j + 1) * 16).map_or(&[][..], |s| s);
            let dl = d_f32
                * f32::from(match scales.get(j) {
                    Some(&val) => val,
                    None => 0,
                });
            let inv_dl = if dl.abs() > 0.0 { 1.0 / dl } else { 0.0 };
            for l in 0..16 {
                let q_signed = round_clamp_i8(
                    (match sub.get(l) {
                        Some(&val) => val,
                        None => 0.0,
                    }) * inv_dl,
                    -32,
                    31,
                );
                if let Some(q_slot) = q_unsigned.get_mut(j * 16 + l) {
                    *q_slot = round_clamp_u8(f32::from(q_signed) + 32.0, 63);
                }
            }
        }

        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for half in 0..2 {
            let (w_off, low_offset, high_offset) = (half * 128, half * 64, half * 32);
            for l in 0..32 {
                let u1 = match q_unsigned.get(w_off + l) {
                    Some(&val) => val,
                    None => 32,
                };
                let u2 = match q_unsigned.get(w_off + l + 32) {
                    Some(&val) => val,
                    None => 32,
                };
                let u3 = match q_unsigned.get(w_off + l + 64) {
                    Some(&val) => val,
                    None => 32,
                };
                let u4 = match q_unsigned.get(w_off + l + 96) {
                    Some(&val) => val,
                    None => 32,
                };
                if let Some(ql0) = ql.get_mut(low_offset + l) {
                    *ql0 = (u1 & 0x0F) | ((u3 & 0x0F) << 4);
                }
                if let Some(ql32) = ql.get_mut(low_offset + l + 32) {
                    *ql32 = (u2 & 0x0F) | ((u4 & 0x0F) << 4);
                }
                if let Some(qh_slot) = qh.get_mut(high_offset + l) {
                    *qh_slot = ((u1 >> 4) & 0x03)
                        | (((u2 >> 4) & 0x03) << 2)
                        | (((u3 >> 4) & 0x03) << 4)
                        | (((u4 >> 4) & 0x03) << 6);
                }
            }
        }

        Self {
            ql,
            qh,
            scales,
            d: d_bits,
        }
    }

    /// Dequantize all 256 weights of this [`Self`] into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; QK_K]) {
        let d = self.d_f32();
        for half in 0..2 {
            let (w_off, low_offset, high_offset, sc_off) =
                (half * 128, half * 64, half * 32, half * 8);
            for l in 0..32 {
                let is = l >> 4;
                let ql0 = match self.ql.get(low_offset + l) {
                    Some(&val) => val,
                    None => 0,
                };
                let ql32 = match self.ql.get(low_offset + l + 32) {
                    Some(&val) => val,
                    None => 0,
                };
                let qh_b = match self.qh.get(high_offset + l) {
                    Some(&val) => val,
                    None => 0,
                };

                let u1 = (ql0 & 0x0F) | ((qh_b & 0x03) << 4);
                let u2 = (ql32 & 0x0F) | (((qh_b >> 2) & 0x03) << 4);
                let u3 = (ql0 >> 4) | (((qh_b >> 4) & 0x03) << 4);
                let u4 = (ql32 >> 4) | (((qh_b >> 6) & 0x03) << 4);

                let s1 = f32::from(match self.scales.get(sc_off + is) {
                    Some(&val) => val,
                    None => 0,
                });
                let s2 = f32::from(match self.scales.get(sc_off + is + 2) {
                    Some(&val) => val,
                    None => 0,
                });
                let s3 = f32::from(match self.scales.get(sc_off + is + 4) {
                    Some(&val) => val,
                    None => 0,
                });
                let s4 = f32::from(match self.scales.get(sc_off + is + 6) {
                    Some(&val) => val,
                    None => 0,
                });

                if let Some(dst1) = out.get_mut(w_off + l) {
                    *dst1 = d * s1 * (f32::from(u1) - 32.0);
                }
                if let Some(dst2) = out.get_mut(w_off + l + 32) {
                    *dst2 = d * s2 * (f32::from(u2) - 32.0);
                }
                if let Some(dst3) = out.get_mut(w_off + l + 64) {
                    *dst3 = d * s3 * (f32::from(u3) - 32.0);
                }
                if let Some(dst4) = out.get_mut(w_off + l + 96) {
                    *dst4 = d * s4 * (f32::from(u4) - 32.0);
                }
            }
        }
    }
}

mod k_quants_tail;
pub use k_quants_tail::*;

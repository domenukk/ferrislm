//! Canonical quantized block definitions and layouts for CPU kernel dispatch (`L141.B.2`).
#![forbid(unsafe_code)]

/// Number of elements in a standard 32-element Q8/Q4 block (`32`).
pub const Q8_BLOCK_ELEMS: usize = 32;

/// Number of weights per K-quant super-block (`256`).
pub const QK_K: usize = 256;

/// Number of 32-weight sub-blocks per 256-weight super-block (`8`).
pub const K_SUBBLOCKS: usize = 8;

/// Number of packed 6-bit scale/min bytes per [`BlockQ4_K`] (`12`).
pub const K_SCALE_BYTES: usize = 12;

/// Canonical 16-entry non-linear signed `i8` quantile lookup table for `IQ4_NL` (`llama.cpp` `kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact byte size of [`BlockQ8_1F16`] (`2 B` `d` + `2 B` `s` + `32 B` `qs` = `36 B`).
pub const BLOCK_Q8_1_BYTES: usize = 36;

/// Compact 36-byte `f16`-header `Q8_1` block (`d: u16`, `s: u16`, `qs: [i8; 32]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_1F16 {
    /// IEEE 754 `f16` bits of `d = amax / 127.0`.
    pub d: u16,
    /// IEEE 754 `f16` bits of `s = d * sum_{i=0}^{31} qs[i]`.
    pub s: u16,
    /// Quantized signed 8-bit values in `[-127, 127]`.
    pub qs: [i8; Q8_BLOCK_ELEMS],
}

const _: () = assert!(
    size_of::<BlockQ8_1F16>() == BLOCK_Q8_1_BYTES,
    "BlockQ8_1F16 must be exactly 36 bytes"
);

impl BlockQ8_1F16 {
    /// Dequantize all 32 elements into `out`.
    #[inline]
    pub fn dequantize_into(&self, out: &mut [f32; Q8_BLOCK_ELEMS]) {
        let d = half::f16::from_bits(self.d).to_f32();
        for (dst, &q) in out.iter_mut().zip(self.qs.iter()) {
            *dst = f32::from(q) * d;
        }
    }
}

/// A 32-element quantized activation block (`Q8_1`) with precomputed scaled sum.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8_1 {
    /// Quantization step scale (`d = amax / 127.0`).
    pub d: f32,
    /// Pre-scaled sum of quantized activation elements (`d * sum(qs[0..32])`).
    pub sum: f32,
    /// Quantized signed 8-bit activation values in `[-127, 127]`.
    pub qs: [i8; Q8_BLOCK_ELEMS],
}

impl Default for BlockQ8_1 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ8_1 {
    /// Construct an all-zero [`BlockQ8_1`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0.0,
            sum: 0.0,
            qs: [0i8; Q8_BLOCK_ELEMS],
        }
    }

    /// Construct a [`BlockQ8_1`] directly from scale, scaled sum, and signed values.
    #[inline]
    #[must_use]
    pub const fn from_raw(d: f32, sum: f32, qs: [i8; Q8_BLOCK_ELEMS]) -> Self {
        Self { d, sum, qs }
    }

    /// Construct a [`BlockQ8_1`] directly from precomputed `d`, `sum`, and signed 8-bit values `qs`.
    #[inline]
    #[must_use]
    pub const fn from_f32_scale_sum(d: f32, sum: f32, qs: [i8; Q8_BLOCK_ELEMS]) -> Self {
        Self { d, sum, qs }
    }

    /// Compute the exact 32-bit signed integer sum of all 32 quantized elements.
    #[inline]
    #[must_use]
    pub fn q_sum_i32(&self) -> i32 {
        let mut s: i32 = 0;
        for &q in &self.qs {
            s = s.wrapping_add(i32::from(q));
        }
        s
    }

    /// Convert this block into the 36-byte `f16` representation [`BlockQ8_1F16`].
    #[inline]
    #[must_use]
    pub fn to_f16_36b(&self) -> BlockQ8_1F16 {
        let d_f16 = half::f16::from_f32(self.d);
        let d_f32 = d_f16.to_f32();
        let mut q_sum: i16 = 0;
        for &q in &self.qs {
            q_sum = q_sum.saturating_add(i16::from(q));
        }
        let s_f16 = half::f16::from_f32(d_f32 * f32::from(q_sum));
        BlockQ8_1F16 {
            d: d_f16.to_bits(),
            s: s_f16.to_bits(),
            qs: self.qs,
        }
    }

    /// Return the block scale `d`.
    #[inline]
    #[must_use]
    pub const fn d_f32(&self) -> f32 {
        self.d
    }

    /// Return the precomputed block scaled sum `sum`.
    #[inline]
    #[must_use]
    pub const fn s_f32(&self) -> f32 {
        self.sum
    }

    /// Return the precomputed scaled sum `sum`.
    #[inline]
    #[must_use]
    pub const fn sum_f32(&self) -> f32 {
        self.sum
    }

    /// Number of [`BlockQ8_1`] blocks required to cover `num_elems` elements.
    #[inline]
    #[must_use]
    pub const fn blocks_for_len(num_elems: usize) -> usize {
        num_elems.div_ceil(Q8_BLOCK_ELEMS)
    }

    /// Quantize a slice of up to 32 `f32` elements into a [`BlockQ8_1`].
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[f32]) -> Self {
        let len = slice.len().min(Q8_BLOCK_ELEMS);
        let mut buf = [0.0f32; Q8_BLOCK_ELEMS];
        if let (Some(dst), Some(src)) = (buf.get_mut(..len), slice.get(..len)) {
            dst.copy_from_slice(src);
        }
        let parts = crate::kernels::quant_q8_1::quantize_block_scalar(&buf);
        Self {
            d: parts.d,
            sum: parts.sum,
            qs: parts.qs,
        }
    }

    /// Dequantize this 32-element block back to `f32`.
    #[inline]
    #[must_use]
    pub fn dequantize(&self) -> [f32; Q8_BLOCK_ELEMS] {
        self.qs.map(|q| self.d * f32::from(q))
    }
}

/// Convert a 32-bit signed integer to `f32` without lossy `as` cast lint warnings.
#[inline]
#[must_use]
pub fn i32_to_f32(v: i32) -> f32 {
    let [b0, b1, b2, b3] = v.to_le_bytes();
    let lo = u16::from_le_bytes([b0, b1]);
    let hi = i16::from_le_bytes([b2, b3]);
    f32::from(hi) * 65_536.0_f32 + f32::from(lo)
}

/// 8-bit symmetric quantization block (`Q8_0`, 32 elements / 34 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    /// IEEE 754 half-precision scale factor bits.
    pub d: u16,
    /// 32 signed 8-bit quantized values.
    pub qs: [i8; Q8_BLOCK_ELEMS],
}

impl Default for BlockQ8_0 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ8_0 {
    /// Construct an all-zero [`BlockQ8_0`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0,
            qs: [0i8; Q8_BLOCK_ELEMS],
        }
    }

    /// Decode `d` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        half::f16::from_bits(self.d).to_f32()
    }

    /// Dequantize all 32 elements into an `f32` array.
    #[inline]
    #[must_use]
    pub fn dequantize(&self) -> [f32; Q8_BLOCK_ELEMS] {
        let d = self.d_f32();
        let mut out = [0.0f32; Q8_BLOCK_ELEMS];
        for (dst, &q) in out.iter_mut().zip(self.qs.iter()) {
            *dst = d * f32::from(q);
        }
        out
    }
}

/// Non-linear 4-bit quantized block (`IQ4_NL`, 18 bytes per 32 weights).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ4_NL {
    /// IEEE 754 `f16` block scale factor bits.
    pub d: u16,
    /// 32 4-bit codebook indices packed in 16 bytes.
    pub qs: [u8; 16],
}

impl Default for BlockIQ4_NL {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockIQ4_NL {
    /// Construct an all-zero [`BlockIQ4_NL`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0,
            qs: [0u8; 16],
        }
    }

    /// Decode `d` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        half::f16::from_bits(self.d).to_f32()
    }

    /// Unpack codebook indices into 32 signed `i8` quantile values via [`KVALUES_IQ4NL`].
    #[inline]
    #[must_use]
    pub fn unpack_codebook_i8(&self) -> [i8; Q8_BLOCK_ELEMS] {
        let mut out = [0i8; Q8_BLOCK_ELEMS];
        for k in 0..16 {
            let byte = match self.qs.get(k) {
                Some(&b) => b,
                None => 0,
            };
            let lo_idx = usize::from(byte & 0x0F);
            let hi_idx = usize::from((byte >> 4) & 0x0F);
            if let Some(slot_lo) = out.get_mut(k) {
                *slot_lo = match KVALUES_IQ4NL.get(lo_idx) {
                    Some(&c) => c,
                    None => 0,
                };
            }
            if let Some(slot_hi) = out.get_mut(k + 16) {
                *slot_hi = match KVALUES_IQ4NL.get(hi_idx) {
                    Some(&c) => c,
                    None => 0,
                };
            }
        }
        out
    }
}

/// Hierarchical 256-weight 4-bit super-block (`Q4_K`, `144` bytes = `4.50` bits/weight).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_K {
    /// Super-block scale factor bits.
    pub d: u16,
    /// Super-block minimum factor bits.
    pub dmin: u16,
    /// Packed 6-bit unsigned sub-block scales (`sc[0..8]`) and mins (`m[0..8]`).
    pub scales: [u8; K_SCALE_BYTES],
    /// Packed 4-bit unsigned weights (256 nibbles in 128 bytes).
    pub qs: [u8; 128],
}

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
            qs: [0u8; 128],
        }
    }

    /// Decode `d` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn d_f32(&self) -> f32 {
        half::f16::from_bits(self.d).to_f32()
    }

    /// Decode `dmin` from `f16` bits to `f32`.
    #[inline]
    #[must_use]
    pub fn dmin_f32(&self) -> f32 {
        half::f16::from_bits(self.dmin).to_f32()
    }

    /// Extract the 32 4-bit nibbles of sub-block `j in 0..8` as four packed `u32` words (8 nibbles/word).
    #[inline]
    #[must_use]
    pub fn subblock_packed_u32(&self, j: usize) -> [u32; 4] {
        let (chunk, is_high) = (j >> 1, (j & 1) != 0);
        let base_byte = chunk * Q8_BLOCK_ELEMS;
        let mut words = [0u32; 4];
        for (w_idx, word_slot) in words.iter_mut().enumerate() {
            let mut acc = 0u32;
            for nib_idx in 0..8 {
                let byte = match self.qs.get(base_byte + w_idx * 8 + nib_idx) {
                    Some(&b) => b,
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

/// Unpack 6-bit scale and minimum factors for sub-block `j in 0..8` from `scales`.
#[inline]
#[must_use]
pub fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        let d = match scales.get(j) {
            Some(&v) => v & 0x3F,
            None => 0,
        };
        let m = match scales.get(j + 4) {
            Some(&v) => v & 0x3F,
            None => 0,
        };
        (d, m)
    } else {
        let j_sub = j.saturating_sub(4);
        let s_hi = match scales.get(j + 4) {
            Some(&v) => v,
            None => 0,
        };
        let s_sub = match scales.get(j_sub) {
            Some(&v) => v >> 6,
            None => 0,
        };
        let s_j = match scales.get(j) {
            Some(&v) => v >> 6,
            None => 0,
        };
        let d = (s_hi & 0x0F) | (s_sub << 4);
        let m = (s_hi >> 4) | (s_j << 4);
        (d, m)
    }
}

/// 256-element `i8` quantized activation super-block paired with `BlockQ4_K`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8_K {
    /// Super-block `f32` scale.
    pub d: f32,
    /// 256 signed `i8` quantized activation values.
    pub qs: [i8; QK_K],
    /// Pre-computed 16-bit signed sums of each 16-element sub-segment.
    pub bsums: [i16; 16],
}

impl Default for BlockQ8_K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ8_K {
    /// Construct an all-zero [`BlockQ8_K`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0.0,
            qs: [0i8; QK_K],
            bsums: [0i16; 16],
        }
    }
}

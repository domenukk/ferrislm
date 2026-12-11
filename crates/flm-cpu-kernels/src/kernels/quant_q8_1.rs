//! Vectorized `f32` → `Q8_1` activation block quantization.
//!
//! Specification (the scalar [`quantize_block_scalar`]): `amax` is the largest finite `|x|`;
//! an all-zero (or all non-finite) block quantizes to zeros. Otherwise `d = amax · (1/127)`,
//! `q = clamp(round_half_away(x · (127/amax)), ±127)` for finite `x` and `0` otherwise (also `0`
//! when `x · (127/amax)` is NaN, i.e. `0 · inf` for a tiny `amax`), and `sum = d · Σq`.
//! [`quantize_block_portable`] is a branchless 8-lane `wide::f32x8` implementation that the
//! compiler lowers to NEON, SSE2/AVX, or SIMD128 depending on the target, with no per-ISA code.
#![forbid(unsafe_code)]

use wide::{bytemuck::cast, f32x8};

use crate::blocks::{Q8_BLOCK_ELEMS, i32_to_f32};

/// Largest quantized magnitude.
const MAX_MAG: f32 = 127.0;
/// `1 / MAX_MAG`.
const INV_MAX_MAG: f32 = 1.0 / MAX_MAG;
/// `f32` lanes per vector chunk.
const LANES: usize = 8;
/// Vector chunks per block.
const CHUNKS: usize = Q8_BLOCK_ELEMS.div_euclid(LANES);
/// `1.5 · 2^23`: adding it to an integral `|v| < 2^22` puts `v` in the low mantissa bits.
const INT_MAGIC: f32 = 12_582_912.0;

/// Quantized parts of one 32-element block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q8_1Parts {
    /// Step `d = amax / 127`.
    pub d: f32,
    /// `d · Σ qs`.
    pub sum: f32,
    /// Quantized values in `[-127, 127]`.
    pub qs: [i8; Q8_BLOCK_ELEMS],
}

impl Q8_1Parts {
    /// The all-zero block.
    pub const ZERO: Self = Self {
        d: 0.0,
        sum: 0.0,
        qs: [0; Q8_BLOCK_ELEMS],
    };
}

/// Block quantizer signature returned by [`block_quantizer`].
pub type QuantizeBlockFn = fn(&[f32; Q8_BLOCK_ELEMS]) -> Q8_1Parts;

/// The fastest block quantizer for the host CPU; resolve once per row, not per block.
#[must_use]
pub fn block_quantizer() -> QuantizeBlockFn {
    quantize_block_portable
}

/// Exact branchless `i8` of an integral `v` in `[-127, 127]`.
#[inline]
fn integral_to_i8(v: f32) -> i8 {
    let int = (v + INT_MAGIC)
        .to_bits()
        .wrapping_sub(INT_MAGIC.to_bits())
        .cast_signed();
    let [b0, ..] = int.to_le_bytes();
    b0.cast_signed()
}

/// Portable reference quantizer.
#[must_use]
pub fn quantize_block_scalar(x: &[f32; Q8_BLOCK_ELEMS]) -> Q8_1Parts {
    let amax = x
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |acc, v| acc.max(v.abs()));
    if amax == 0.0 {
        return Q8_1Parts::ZERO;
    }
    let (d, inv_d) = (amax * INV_MAX_MAG, MAX_MAG / amax);
    let mut qs = [0i8; Q8_BLOCK_ELEMS];
    let mut q_sum = 0i16;
    for (slot, &v) in qs.iter_mut().zip(x) {
        let scaled = v * inv_d;
        if v.is_finite() && !scaled.is_nan() {
            let q_i8 = integral_to_i8(scaled.round().clamp(-MAX_MAG, MAX_MAG));
            *slot = q_i8;
            q_sum += i16::from(q_i8);
        }
    }
    Q8_1Parts {
        d,
        sum: d * f32::from(q_sum),
        qs,
    }
}

/// Hardware-independent branchless 8-lane quantizer, bit-identical to [`quantize_block_scalar`].
#[inline]
#[must_use]
pub fn quantize_block_portable(x: &[f32; Q8_BLOCK_ELEMS]) -> Q8_1Parts {
    let chunks: [f32x8; CHUNKS] = cast(*x);
    let mut max_lanes = f32x8::ZERO;
    for v in chunks {
        let abs = v.abs();
        max_lanes = max_lanes.max(abs & abs.is_finite());
    }
    let amax = max_lanes
        .to_array()
        .into_iter()
        .fold(0.0f32, |acc, v| if v > acc { v } else { acc });
    if amax == 0.0 {
        return Q8_1Parts::ZERO;
    }
    let (d, inv_d) = (amax * INV_MAX_MAG, MAX_MAG / amax);
    let (inv_d_v, max_v) = (f32x8::splat(inv_d), f32x8::splat(MAX_MAG));
    let mut qs = [0i8; Q8_BLOCK_ELEMS];
    let (qs_chunks, _) = qs.as_chunks_mut::<LANES>();
    for (out_chunk, v) in qs_chunks.iter_mut().zip(chunks) {
        let scaled = v * inv_d_v;
        let valid = v.is_finite() & !scaled.is_nan();
        let clean = scaled.round().max(-max_v).min(max_v) & valid;
        *out_chunk = clean.to_array().map(integral_to_i8);
    }
    let q_sum = qs.iter().fold(0i32, |acc, &q| acc + i32::from(q));
    Q8_1Parts {
        d,
        sum: d * i32_to_f32(q_sum),
        qs,
    }
}

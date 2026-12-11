//! Deterministic sampling helpers on top of the workspace RNG ([`fast_rands`]).
//!
//! [`fast_rands::Rand`] already covers integers (`next`, `below`, `below_or_zero`, `between`,
//! `choose`); this module adds the two samplers the parity and fuzz tests need and the trait
//! does not provide. Tests construct the generator themselves (`RomuDuoJrRand::with_seed`) so
//! the seed stays visible at the call site.

use fast_rands::Rand;

/// Quantisation steps of [`bf16_exact_signed`]: 9 bits (sign + 8 significand bits) keep every
/// sample exactly representable in `bf16`, so CPU and GPU reference paths see identical inputs.
const SIGNED_STEPS: u16 = 512;
/// Half of [`SIGNED_STEPS`]; the offset that centres the samples on zero.
const SIGNED_HALF: f32 = 256.0;

/// A signed sample uniform over `SIGNED_STEPS` evenly spaced values in `[-amplitude, amplitude)`.
pub fn bf16_exact_signed<R: Rand>(rng: &mut R, amplitude: f32) -> f32 {
    let [_, _, _, _, lo, hi, _, _] = rng.next().to_le_bytes();
    let step = u16::from_le_bytes([lo, hi]) % SIGNED_STEPS;
    (f32::from(step) - SIGNED_HALF) * amplitude / SIGNED_HALF
}

/// The high 32 bits of the next word: a full-entropy `u32` for packed-nibble weight words.
pub fn next_u32<R: Rand>(rng: &mut R) -> u32 {
    let [_, _, _, _, b4, b5, b6, b7] = rng.next().to_le_bytes();
    u32::from_le_bytes([b4, b5, b6, b7])
}

/// Fills `buf` with pseudo-random bytes, one `next` word per eight bytes.
pub fn fill_bytes<R: Rand>(rng: &mut R, buf: &mut [u8]) {
    for chunk in buf.chunks_mut(size_of::<u64>()) {
        for (dst, src) in chunk.iter_mut().zip(rng.next().to_le_bytes()) {
            *dst = src;
        }
    }
}

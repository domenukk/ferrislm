//! Bitwise and SIMD-ready floating-point conversions between bf16, f16, and f32.

use flm_common::{Error, Result};
use half::{bf16, f16};
use wide::u32x8;

/// Bit shift required to convert a 16-bit bfloat16 into the upper 16 bits of an IEEE-754 f32.
pub const BF16_SIGN_SHIFT: u32 = 16;

/// Number of `f32` / `bf16` lanes processed per vectorized SIMD iteration.
pub const BF16_SIMD_LANES: usize = 8;

const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_INF_EXP_BITS: u32 = 0x7F80_0000;
const F32_SIGN_BIT_SHIFT: u32 = 31;
const BF16_ROUND_BIAS_BASE: u32 = 0x0000_7FFF;
const BF16_QUIET_NAN_BIT: u32 = 0x0040;
const LOW_16_BIT_MASK: u32 = 0xFFFF;

/// Convert a 16-bit raw bfloat16 bit-pattern into an IEEE-754 32-bit float.
///
/// Because bfloat16 shares the exact 8-bit exponent and 1-bit sign of an IEEE-754 float32,
/// conversion is a bitwise shift into the high 16 bits.
#[inline]
#[must_use]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << BF16_SIGN_SHIFT)
}

/// Convert an IEEE-754 32-bit float into a 16-bit bfloat16 bit-pattern with round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    bf16::from_f32(val).to_bits()
}

/// Vectorized 8-lane IEEE-754 round-to-nearest-even conversion from `f32` slice into raw `bf16` (`u16`) bits (`L176.C.1`).
///
/// Processes `min(src.len(), dst.len())` elements in 8-wide [`wide::u32x8`] chunks with scalar tail
/// handling, preserving exact NaN quiet-bit (`0x0040`), sign, infinity, subnormal, and RNE tie-breaking
/// parity with [`half::bf16::from_f32`].
pub fn f32_slice_to_bf16(src: &[f32], dst: &mut [u16]) {
    let len = src.len().min(dst.len());
    if let (Some(src), Some(dst)) = (src.get(..len), dst.get_mut(..len)) {
        let (src_chunks, src_tail) = src.as_chunks::<BF16_SIMD_LANES>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<BF16_SIMD_LANES>();

        let abs_mask = u32x8::splat(F32_ABS_MASK);
        let inf_bits = u32x8::splat(F32_INF_EXP_BITS);
        let round_base = u32x8::splat(BF16_ROUND_BIAS_BASE);
        let one = u32x8::ONE;
        let qnan_bit = u32x8::splat(BF16_QUIET_NAN_BIT);

        for (in_block, out_block) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let bits: u32x8 = bytemuck::cast(*in_block);
            let abs_bits = bits & abs_mask;
            // For abs_bits in 0..=0x7FFF_FFFF, (0x7F80_0000 - abs_bits) has bit 31 == 1 iff abs_bits > 0x7F80_0000 (NaN).
            let is_nan_bit = (inf_bits - abs_bits) >> F32_SIGN_BIT_SHIFT;
            let nan_mask = u32x8::ZERO - is_nan_bit;

            let upper = bits >> BF16_SIGN_SHIFT;
            let lsb = upper & one;
            let rounded = (bits + round_base + lsb) >> BF16_SIGN_SHIFT;
            let quiet_nan = upper | qnan_bit;
            let words = ((nan_mask & quiet_nan) | (!nan_mask & rounded)).to_array();
            *out_block = words.map(|w| (w & LOW_16_BIT_MASK) as u16);
        }

        for (&val, out_slot) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *out_slot = f32_to_bf16_bits(val);
        }
    }
}

/// Vectorized 8-lane conversion from raw `bf16` (`u16`) bits into `f32` (`L176.C.1`).
///
/// Processes `min(src.len(), dst.len())` elements in 8-wide [`wide::u32x8`] chunks with scalar tail
/// handling, matching [`bf16_bits_to_f32`] bit-for-bit across all inputs.
pub fn bf16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    let len = src.len().min(dst.len());
    if let (Some(src), Some(dst)) = (src.get(..len), dst.get_mut(..len)) {
        let (src_chunks, src_tail) = src.as_chunks::<BF16_SIMD_LANES>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<BF16_SIMD_LANES>();

        for (in_block, out_block) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let shifted = u32x8::new(in_block.map(u32::from)) << BF16_SIGN_SHIFT;
            *out_block = bytemuck::cast(shifted);
        }

        for (&bits, out_slot) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *out_slot = bf16_bits_to_f32(bits);
        }
    }
}

/// Convert a 16-bit raw IEEE-754 half-precision float bit-pattern into an IEEE-754 32-bit float.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

/// Convert an IEEE-754 32-bit float into a 16-bit half-precision float bit-pattern.
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    f16::from_f32(val).to_bits()
}

/// Convert a slice of little-endian bfloat16 bytes directly into a mutable slice of f32 floats.
///
/// # Errors
/// Returns `Error::Quant` if `bytes.len` is not even or if `bytes.len / 2 != out.len`.
pub fn bf16_bytes_to_f32_slice(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::Quant(format!(
            "bfloat16 byte slice length {} is not a multiple of 2",
            bytes.len()
        )));
    }
    let count = bytes.len().div_euclid(2);
    if count != out.len() {
        return Err(Error::Quant(format!(
            "Destination slice length {} does not match element count {count}",
            out.len()
        )));
    }

    for (&arr, dst) in bytes.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        *dst = bf16_bits_to_f32(u16::from_le_bytes(arr));
    }
    Ok(())
}

/// Convert a slice of little-endian bfloat16 bytes into a newly allocated `Vec<f32>`.
///
/// # Errors
/// Returns `Error::Quant` if `bytes.len` is not even.
pub fn bf16_bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::Quant(format!(
            "bfloat16 byte slice length {} is not a multiple of 2",
            bytes.len()
        )));
    }
    let count = bytes.len().div_euclid(2);
    let mut out = vec![0.0f32; count];
    bf16_bytes_to_f32_slice(bytes, &mut out)?;
    Ok(out)
}

/// Convert a slice of little-endian f16 bytes directly into a mutable slice of f32 floats.
///
/// # Errors
/// Returns `Error::Quant` if `bytes.len` is not even or if `bytes.len / 2 != out.len`.
pub fn f16_bytes_to_f32_slice(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::Quant(format!(
            "f16 byte slice length {} is not a multiple of 2",
            bytes.len()
        )));
    }
    let count = bytes.len().div_euclid(2);
    if count != out.len() {
        return Err(Error::Quant(format!(
            "Destination slice length {} does not match element count {count}",
            out.len()
        )));
    }

    for (&arr, dst) in bytes.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        *dst = f16_bits_to_f32(u16::from_le_bytes(arr));
    }
    Ok(())
}

/// Convert a slice of little-endian f16 bytes into a newly allocated `Vec<f32>`.
///
/// # Errors
/// Returns `Error::Quant` if `bytes.len` is not even.
pub fn f16_bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::Quant(format!(
            "f16 byte slice length {} is not a multiple of 2",
            bytes.len()
        )));
    }
    let count = bytes.len().div_euclid(2);
    let mut out = vec![0.0f32; count];
    f16_bytes_to_f32_slice(bytes, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_conversions() {
        let test_vals = [0.0f32, 1.0f32, -1.0f32, 0.5f32, 128.0f32, -0.125f32];
        for &val in &test_vals {
            let bits = f32_to_bf16_bits(val);
            let roundtrip = bf16_bits_to_f32(bits);
            assert_eq!(val.to_bits(), roundtrip.to_bits());
        }
    }

    #[test]
    fn test_f16_conversions() {
        let test_vals = [0.0f32, 1.0f32, -1.0f32, 0.5f32, 128.0f32, -0.125f32];
        for &val in &test_vals {
            let bits = f32_to_f16_bits(val);
            let roundtrip = f16_bits_to_f32(bits);
            assert_eq!(val.to_bits(), roundtrip.to_bits());
        }
    }

    #[test]
    fn test_bytes_slice_conversions() {
        let floats = [1.0f32, 2.0f32, -0.5f32, 4.0f32];
        let bf16_words = floats.map(|f| f32_to_bf16_bits(f).to_le());
        let mut bf16_bytes = Vec::with_capacity(size_of_val(&bf16_words));
        bf16_bytes.extend_from_slice(bytemuck::cast_slice::<u16, u8>(&bf16_words));

        let out = bf16_bytes_to_f32_vec(&bf16_bytes).unwrap();
        assert_eq!(out, floats);
    }

    #[test]
    fn test_simd_bf16_slice_parity_across_special_values_and_tails() {
        let special_bits: [u32; 25] = [
            0.0_f32.to_bits(),
            (-0.0_f32).to_bits(),
            1.0_f32.to_bits(),
            (-1.0_f32).to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            f32::MAX.to_bits(),
            f32::MIN.to_bits(),
            f32::MIN_POSITIVE.to_bits(),
            0x0000_0001, // smallest positive f32 subnormal
            0x8000_0001, // smallest negative f32 subnormal
            0x0000_8000, // exact half-way subnormal tie to even (0)
            0x0001_8000, // exact half-way subnormal tie to even (2)
            0x3F80_8000, // 1.0 + half ULP -> rounds to even (0x3F80)
            0x3F81_8000, // odd LSB + half ULP -> rounds up to even (0x3F82)
            0x3F80_8001, // 1.0 + half ULP + 1 -> rounds up (0x3F81)
            0x7F7F_FFFF, // max finite f32 with all lower bits set -> rounds to +inf (0x7F80)
            0xFF7F_FFFF, // min finite f32 with all lower bits set -> rounds to -inf (0xFF80)
            0x7FC0_0000, // canonical positive quiet NaN
            0xFFC0_0000, // canonical negative quiet NaN
            0x7F80_0001, // signaling NaN with payload only in bit 0 (must stay NaN, never +inf)
            0xFF80_0001, // negative signaling NaN with payload only in bit 0
            0x7FFF_FFFF, // all-ones NaN payload (must not overflow into -0.0)
            0xFFFF_FFFF, // negative all-ones NaN payload
            0x42FE_BEEF, // arbitrary normal float
        ];
        let specials: Vec<f32> = special_bits.into_iter().map(f32::from_bits).collect();

        for len in 0..=specials.len() {
            let src = &specials[..len];
            let mut dst_bf16 = vec![0_u16; len];
            f32_slice_to_bf16(src, &mut dst_bf16);

            let expected_bf16: Vec<u16> =
                src.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            assert_eq!(
                dst_bf16, expected_bf16,
                "f32_slice_to_bf16 bit mismatch at slice length {len}"
            );

            let mut dst_f32 = vec![0.0_f32; len];
            bf16_slice_to_f32(&dst_bf16, &mut dst_f32);
            let actual_f32_bits: Vec<u32> = dst_f32.iter().map(|v| v.to_bits()).collect();
            let expected_f32_bits: Vec<u32> = dst_bf16
                .iter()
                .map(|&b| bf16::from_bits(b).to_f32().to_bits())
                .collect();
            assert_eq!(
                actual_f32_bits, expected_f32_bits,
                "bf16_slice_to_f32 bit mismatch at slice length {len}"
            );
        }
    }
}

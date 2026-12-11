//! Safe, lint-clean numeric conversions and slice window helpers for `flm_model::strata` (`L189.A`, `L191.C`).

use flm_common::Instant;

/// Nanoseconds per second (`1_000_000_000`).
const NANOS_PER_SEC: u64 = 1_000_000_000;
/// Two raised to the 32nd power as `f64` (`4_294_967_296.0`), used for exact two-limb `u64 -> f64`.
const TWO_POW_32_F64: f64 = 4_294_967_296.0;
/// Two raised to the 16th power as `f32` (`65_536.0`), used for two-limb `u32 -> f32`.
const TWO_POW_16_F32: f32 = 65_536.0;
/// `f64` sign-bit shift (`63`).
const F64_SIGN_SHIFT: u32 = 63;
/// `f64` exponent shift (`52`).
const F64_EXP_SHIFT: u32 = 52;
/// `f64` 11-bit exponent mask (`0x7FF`).
const F64_EXP_MASK: u64 = 0x7FF;
/// `f64` 52-bit significand mask.
const F64_FRAC_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
/// `f64` exponent bias (`1023`).
const F64_EXP_BIAS: i32 = 1023;
/// `f32` sign-bit shift (`31`).
const F32_SIGN_SHIFT: u32 = 31;
/// `f32` exponent shift (`23`).
const F32_EXP_SHIFT: u32 = 23;
/// `f32` exponent bias (`127`).
const F32_EXP_BIAS: i32 = 127;
/// `f32` positive infinity bit pattern (`0x7F80_0000`).
const F32_INF_BITS: u32 = 0x7F80_0000;
/// Mantissa width difference between `f64` (52) and `f32` (23) (`29`).
const F64_TO_F32_FRAC_SHIFT: u32 = 29;
/// Halfway rounding bit when shifting a 52-bit `f64` fraction to 23 bits (`1 << 28`).
const F64_TO_F32_HALF_BIT: u64 = 1 << 28;
/// Minimum unbiased+127 exponent that can round to a non-zero `f32` subnormal (`-24`).
const F32_MIN_SUBNORM_EXP: i32 = -24;

/// Low 32 bits of a `u64` via exact byte decomposition (infallible, zero truncation lints).
#[inline]
#[must_use]
pub(crate) const fn low_u32(val: u64) -> u32 {
    let [b0, b1, b2, b3, _, _, _, _] = val.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

/// Low 16 bits of a `u32` via exact byte decomposition.
#[inline]
#[must_use]
const fn low_u16(val: u32) -> u16 {
    let [b0, b1, _, _] = val.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

/// Elapsed nanoseconds since `start` using saturating arithmetic (infallible).
#[inline]
#[must_use]
pub(crate) fn elapsed_ns(start: Instant) -> u64 {
    let d = start.elapsed();
    d.as_secs()
        .saturating_mul(NANOS_PER_SEC)
        .saturating_add(u64::from(d.subsec_nanos()))
}

/// Borrow `&slice[start..start + len]` without panicking slice syntax (`&[]` if out of bounds).
#[inline]
#[must_use]
pub(crate) fn sub<T>(slice: &[T], start: usize, len: usize) -> &[T] {
    slice.get(start..start.saturating_add(len)).unwrap_or(&[])
}

/// Borrow `&mut slice[start..start + len]` without panicking slice syntax (`&mut []` if out of bounds).
#[inline]
#[must_use]
pub(crate) fn sub_mut<T>(slice: &mut [T], start: usize, len: usize) -> &mut [T] {
    slice
        .get_mut(start..start.saturating_add(len))
        .unwrap_or(&mut [])
}

/// Fetch `slice[idx]` as a `Copy` element or return `fallback`.
#[inline]
#[must_use]
pub(crate) fn copy_at<T: Copy>(slice: &[T], idx: usize, fallback: T) -> T {
    match slice.get(idx) {
        Some(&v) => v,
        None => fallback,
    }
}

/// Convert `u64` to `f64` via exact two-32-bit-limb decomposition.
#[inline]
#[must_use]
pub(crate) fn u64_to_f64(val: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi).mul_add(TWO_POW_32_F64, f64::from(lo))
}

/// Convert `i64` to `f64` preserving sign via `unsigned_abs`.
#[inline]
#[must_use]
pub(crate) fn i64_to_f64(val: i64) -> f64 {
    let mag = u64_to_f64(val.unsigned_abs());
    if val < 0 { -mag } else { mag }
}

/// Convert `usize` to `f64` on all pointer widths (`32` and `64`).
#[inline]
#[must_use]
pub(crate) fn usize_to_f64(val: usize) -> f64 {
    u64_to_f64(val as u64)
}

/// Convert `u32` to `f32` via two 16-bit limbs.
#[inline]
#[must_use]
pub(crate) fn u32_to_f32(val: u32) -> f32 {
    let hi = low_u16(val >> 16);
    let lo = low_u16(val);
    f32::from(hi).mul_add(TWO_POW_16_F32, f32::from(lo))
}

/// Convert `usize` to `f32` (for model dimensions, token positions, and normalization denominators).
#[inline]
#[must_use]
pub(crate) fn usize_to_f32(val: usize) -> f32 {
    u32_to_f32(low_u32(val as u64))
}

/// Convert a validated file offset / dimension `u64` into `usize` via exact byte decomposition.
#[cfg(target_pointer_width = "64")]
#[inline]
#[must_use]
pub(crate) const fn u64_to_usize(val: u64) -> usize {
    usize::from_le_bytes(val.to_le_bytes())
}

/// Convert a validated 32-bit file offset / dimension `u64` into `usize`.
#[cfg(target_pointer_width = "32")]
#[inline]
#[must_use]
pub(crate) const fn u64_to_usize(val: u64) -> usize {
    usize::from_le_bytes(low_u32(val).to_le_bytes())
}

/// Exact IEEE-754 round-to-nearest-even `f64 -> f32` conversion (bit-identical to `val as f32`).
#[inline]
#[must_use]
pub(crate) fn f64_to_f32(val: f64) -> f32 {
    let bits = val.to_bits();
    let sign = low_u32(bits >> F64_SIGN_SHIFT) << F32_SIGN_SHIFT;
    let exp_u16 = low_u16(low_u32((bits >> F64_EXP_SHIFT) & F64_EXP_MASK));
    let exp64 = i32::from(exp_u16);
    let frac64 = bits & F64_FRAC_MASK;
    if exp_u16 == 0x7FF {
        return if frac64 == 0 {
            f32::from_bits(sign | F32_INF_BITS)
        } else {
            f32::NAN
        };
    }
    if exp64 == 0 && frac64 == 0 {
        return f32::from_bits(sign);
    }
    let exp32 = (exp64 - F64_EXP_BIAS) + F32_EXP_BIAS;
    if exp32 >= 255 {
        return f32::from_bits(sign | F32_INF_BITS);
    }
    if exp32 <= 0 {
        if exp32 < F32_MIN_SUBNORM_EXP {
            return f32::from_bits(sign);
        }
        let full = (1u64 << F64_EXP_SHIFT) | frac64;
        let shift = (30 - exp32).cast_unsigned();
        let half = 1u64 << (shift - 1);
        let base = full >> shift;
        let rem = full & ((half << 1) - 1);
        let rounded = base + u64::from(rem > half || (rem == half && (base & 1) != 0));
        return f32::from_bits(sign | low_u32(rounded));
    }
    let base = frac64 >> F64_TO_F32_FRAC_SHIFT;
    let rem = frac64 & ((F64_TO_F32_HALF_BIT << 1) - 1);
    let rounded = base
        + u64::from(rem > F64_TO_F32_HALF_BIT || (rem == F64_TO_F32_HALF_BIT && (base & 1) != 0));
    let exp_bits = exp32.cast_unsigned() << F32_EXP_SHIFT;
    f32::from_bits(sign | exp_bits.wrapping_add(low_u32(rounded)))
}

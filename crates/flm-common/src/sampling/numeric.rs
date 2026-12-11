//! Exact IEEE-754 floating-point conversions and 24-bit open-interval PRNG scaling (`L174.A.1`).

/// IEEE-754 binary32 representation of `2^-24` (`1.0 / 16_777_216.0`).
const INV_2_POW_24: f32 = f32::from_bits(0x3380_0000);
/// Largest IEEE-754 binary32 strictly less than `1.0` (`1.0 - 2^-24`).
const MAX_OPEN01_F32: f32 = f32::from_bits(0x3F7F_FFFF);
/// IEEE-754 binary32 representation of `2^23` (`8_388_608.0`) for exact `const fn` integer widening.
const F32_TWO_POW_23_BITS: u32 = 0x4B00_0000;
const F32_TWO_POW_23: f32 = f32::from_bits(F32_TWO_POW_23_BITS);
/// Exact `2^16` multiplier for reconstructing upper `u16`/`u8` lanes in `f32`.
const TWO_POW_16_F32: f32 = 65_536.0;
/// Shift extracting the upper 24 bits of a 64-bit PRNG output.
const PRNG_U24_SHIFT: u32 = 40;
/// Half-LSB offset centering 24-bit integer draws onto the open interval `(0, 1)`.
const OPEN01_HALF_OFFSET: f32 = 0.5;

/// Convert 24 bits of `bits` into an unbiased open-interval float in `(0.0, 1.0)` via `(u24 + 0.5) * 2^-24`.
#[inline]
pub(crate) const fn uniform_open01_from_u64(bits: u64) -> f32 {
    let [b0, b1, b2, ..] = (bits >> PRNG_U24_SHIFT).to_le_bytes();
    let [l0, l1] = u16::from_le_bytes([b0, b1]).to_le_bytes();
    let lo16 =
        f32::from_bits(F32_TWO_POW_23_BITS | u32::from_le_bytes([l0, l1, 0, 0])) - F32_TWO_POW_23;
    let hi8 =
        f32::from_bits(F32_TWO_POW_23_BITS | u32::from_le_bytes([b2, 0, 0, 0])) - F32_TWO_POW_23;
    let u24 = hi8 * TWO_POW_16_F32 + lo16;
    let scaled = (u24 + OPEN01_HALF_OFFSET) * INV_2_POW_24;
    if scaled >= 1.0 {
        MAX_OPEN01_F32
    } else {
        scaled
    }
}

#[inline]
pub(crate) fn u32_to_f32_hi_lo(val: u32) -> f32 {
    let [b0, b1, b2, b3] = val.to_le_bytes();
    f32::from(u16::from_le_bytes([b2, b3])) * TWO_POW_16_F32
        + f32::from(u16::from_le_bytes([b0, b1]))
}

#[inline]
pub(crate) fn usize_to_f32_hi_lo(len: usize) -> f32 {
    match u32::try_from(len) {
        Ok(val) => u32_to_f32_hi_lo(val),
        Err(_overflow) => u32_to_f32_hi_lo(u32::MAX),
    }
}

/// Convert an IEEE-754 `f64` to `f32` using bitwise round-ties-to-even with zero heap allocations,
/// returning `fallback` when `val` is non-finite or overflows `f32::MAX`.
#[must_use]
#[inline]
pub fn f64_to_f32_lossy(val: f64, fallback: f32) -> f32 {
    const SIGN_SHIFT_64: u32 = 63;
    const EXP_SHIFT_64: u32 = 52;
    const EXP_MASK_64: u64 = 0x7FF;
    const MANT_MASK_64: u64 = 0x000F_FFFF_FFFF_FFFF;
    const IMPLICIT_ONE_64: u64 = 1_u64 << 52;
    const SIGN_BIT_32: u32 = 0x8000_0000;
    const EXP_BIAS_DIFF: i32 = 1023 - 127;
    const EXP_MAX_FINITE_32: i32 = 254;
    const EXP_SUBNORMAL_FLOOR_32: i32 = -24;
    const SUBNORMAL_SHIFT_BASE: i32 = 30;
    const NORMAL_MANT_SHIFT: u32 = 52 - 23;
    const NORMAL_REM_MASK: u64 = (1_u64 << NORMAL_MANT_SHIFT) - 1;
    const NORMAL_HALF_WAY: u64 = 1_u64 << (NORMAL_MANT_SHIFT - 1);
    const F32_MANTISSA_BITS: u32 = 23;
    const EXP_INF_BITS_32: u32 = 0x7F80_0000;

    if !val.is_finite() {
        return fallback;
    }
    let bits = val.to_bits();
    let sign = if (bits >> SIGN_SHIFT_64) != 0 {
        SIGN_BIT_32
    } else {
        0
    };
    let Ok(exp64) = i32::try_from((bits >> EXP_SHIFT_64) & EXP_MASK_64) else {
        return fallback;
    };
    if exp64 == 0 {
        return f32::from_bits(sign);
    }
    let exp32 = exp64 - EXP_BIAS_DIFF;
    if exp32 > EXP_MAX_FINITE_32 {
        return fallback;
    }
    if exp32 < EXP_SUBNORMAL_FLOOR_32 {
        return f32::from_bits(sign);
    }
    let sig53 = IMPLICIT_ONE_64 | (bits & MANT_MASK_64);
    if exp32 <= 0 {
        let Ok(shift) = u32::try_from(SUBNORMAL_SHIFT_BASE - exp32) else {
            return f32::from_bits(sign);
        };
        let shifted = sig53 >> shift;
        let rem = sig53 & ((1_u64 << shift) - 1);
        let half = 1_u64 << (shift - 1);
        let round_up = u64::from(rem > half || (rem == half && (shifted & 1) != 0));
        let Ok(mant32) = u32::try_from(shifted + round_up) else {
            return fallback;
        };
        return f32::from_bits(sign | mant32);
    }
    let shifted = sig53 >> NORMAL_MANT_SHIFT;
    let rem = sig53 & NORMAL_REM_MASK;
    let round_up =
        u64::from(rem > NORMAL_HALF_WAY || (rem == NORMAL_HALF_WAY && (shifted & 1) != 0));
    let Ok(exp_minus_one) = u64::try_from(exp32 - 1) else {
        return fallback;
    };
    let Ok(body32) = u32::try_from((exp_minus_one << F32_MANTISSA_BITS) + shifted + round_up)
    else {
        return fallback;
    };
    if body32 >= EXP_INF_BITS_32 {
        return fallback;
    }
    f32::from_bits(sign | body32)
}

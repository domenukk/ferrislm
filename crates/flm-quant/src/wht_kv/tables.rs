//! Compile-time Rademacher sign tables and standard-normal `N(0, 1)` Lloyd-Max codebooks (`Track L197`).
//!
//! All constants in this module are shared verbatim with `crates/flm-ops/shaders/include/wht_core.tmpl.wgsl`
//! so host SIMD and GPU WGSL shaders produce identical rotations and quantization codewords.

use crate::error::QuantError;

/// Supported power-of-two Walsh-Hadamard block sizes in descending preference order.
pub const WHT_BLOCK_SIZES_DESC: [usize; 4] = [128, 64, 32, 16];

/// Maximum Walsh-Hadamard rotation block size (`128` elements).
pub const WHT_MAX_BLOCK_SIZE: usize = 128;

/// Minimum Walsh-Hadamard rotation block size (`16` elements).
pub const WHT_MIN_BLOCK_SIZE: usize = 16;

/// Number of `u32` words holding `128` deterministic Rademacher sign bits (`4`).
pub const WHT_RADEMACHER_WORD_COUNT: usize = 4;

/// Fixed `SplitMix64` seed (`"WHTKV4_0"`) generating [`WHT_RADEMACHER_SIGN_WORDS`].
pub const WHT_RADEMACHER_SEED: u64 = 0x5748_544B_5634_5F30;

/// Word `0` (lanes `0..32`) of the deterministic Rademacher sign table (bit `1` = `-1.0`, bit `0` = `+1.0`).
pub const WHT_RADEMACHER_SIGN_WORD_0: u32 = 0x79C1_46A0;

/// Word `1` (lanes `32..64`) of the deterministic Rademacher sign table (bit `1` = `-1.0`, bit `0` = `+1.0`).
pub const WHT_RADEMACHER_SIGN_WORD_1: u32 = 0xED28_9B1D;

/// Word `2` (lanes `64..96`) of the deterministic Rademacher sign table (bit `1` = `-1.0`, bit `0` = `+1.0`).
pub const WHT_RADEMACHER_SIGN_WORD_2: u32 = 0xB467_1B94;

/// Word `3` (lanes `96..128`) of the deterministic Rademacher sign table (bit `1` = `-1.0`, bit `0` = `+1.0`).
pub const WHT_RADEMACHER_SIGN_WORD_3: u32 = 0x1BDB_724C;

/// Full `128`-bit deterministic `SplitMix64` Rademacher sign table (`63` negative, `65` positive).
pub const WHT_RADEMACHER_SIGN_WORDS: [u32; WHT_RADEMACHER_WORD_COUNT] = [
    WHT_RADEMACHER_SIGN_WORD_0,
    WHT_RADEMACHER_SIGN_WORD_1,
    WHT_RADEMACHER_SIGN_WORD_2,
    WHT_RADEMACHER_SIGN_WORD_3,
];

const SPLITMIX64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX64_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX64_MUL2: u64 = 0x94D0_49BB_1331_11EB;
const SPLITMIX64_SHIFT1: u32 = 30;
const SPLITMIX64_SHIFT2: u32 = 27;
const SPLITMIX64_SHIFT3: u32 = 31;
const LANE_WORD_SHIFT: usize = 5;
const LANE_BIT_MASK: usize = 31;
const SIGN_TABLE_MASK: usize = WHT_MAX_BLOCK_SIZE - 1;
const EXPECTED_RADEMACHER_NEG_COUNT: u32 = 63;

const fn splitmix64_next(state: u64) -> (u64, u64) {
    let next = state.wrapping_add(SPLITMIX64_GAMMA);
    let mut z = next;
    z = (z ^ (z >> SPLITMIX64_SHIFT1)).wrapping_mul(SPLITMIX64_MUL1);
    z = (z ^ (z >> SPLITMIX64_SHIFT2)).wrapping_mul(SPLITMIX64_MUL2);
    z = z ^ (z >> SPLITMIX64_SHIFT3);
    (next, z)
}

const fn verify_rademacher_table() -> bool {
    let (s1, w01) = splitmix64_next(WHT_RADEMACHER_SEED);
    let (_, w23) = splitmix64_next(s1);
    let [b0, b1, b2, b3, b4, b5, b6, b7] = w01.to_le_bytes();
    let w0 = u32::from_le_bytes([b0, b1, b2, b3]);
    let w1 = u32::from_le_bytes([b4, b5, b6, b7]);
    let [c0, c1, c2, c3, c4, c5, c6, c7] = w23.to_le_bytes();
    let w2 = u32::from_le_bytes([c0, c1, c2, c3]);
    let w3 = u32::from_le_bytes([c4, c5, c6, c7]);
    let pop = w0.count_ones() + w1.count_ones() + w2.count_ones() + w3.count_ones();
    w0 == WHT_RADEMACHER_SIGN_WORD_0
        && w1 == WHT_RADEMACHER_SIGN_WORD_1
        && w2 == WHT_RADEMACHER_SIGN_WORD_2
        && w3 == WHT_RADEMACHER_SIGN_WORD_3
        && pop == EXPECTED_RADEMACHER_NEG_COUNT
}

const _: () = assert!(verify_rademacher_table());

/// Returns `1` when lane `lane` has negative Rademacher sign (`-1.0`) and `0` when positive (`+1.0`).
#[inline]
#[must_use]
pub const fn rademacher_sign_bit(lane: usize) -> u32 {
    let idx = lane & SIGN_TABLE_MASK;
    let word = match idx >> LANE_WORD_SHIFT {
        0 => WHT_RADEMACHER_SIGN_WORD_0,
        1 => WHT_RADEMACHER_SIGN_WORD_1,
        2 => WHT_RADEMACHER_SIGN_WORD_2,
        _ => WHT_RADEMACHER_SIGN_WORD_3,
    };
    (word >> (idx & LANE_BIT_MASK)) & 1
}

/// Returns the deterministic Rademacher sign (`+1.0` or `-1.0`) for `lane` (`0..128`, periodic modulo `128`).
#[inline]
#[must_use]
pub const fn rademacher_sign(lane: usize) -> f32 {
    if rademacher_sign_bit(lane) != 0 {
        -1.0
    } else {
        1.0
    }
}

const fn build_rademacher_signs_f32() -> [f32; WHT_MAX_BLOCK_SIZE] {
    let mut table = [1.0f32; WHT_MAX_BLOCK_SIZE];
    let mut rest = table.as_mut_slice();
    let mut i = 0;
    while let Some((slot, tail)) = rest.split_first_mut() {
        *slot = rademacher_sign(i);
        rest = tail;
        i += 1;
    }
    table
}

/// Pre-expanded `f32` Rademacher sign vector (`+1.0` / `-1.0`) for branchless SIMD loads.
pub const WHT_RADEMACHER_SIGNS_F32: [f32; WHT_MAX_BLOCK_SIZE] = build_rademacher_signs_f32();

/// Number of positive magnitude levels in the symmetric 4-bit `N(0, 1)` Lloyd-Max codebook (`8`).
pub const GAUSS4_POS_LEVELS: usize = 8;

/// Number of positive decision thresholds in the symmetric 4-bit `N(0, 1)` Lloyd-Max codebook (`7`).
pub const GAUSS4_THRESH_COUNT: usize = 7;

/// Total number of reconstruction levels in the 4-bit `N(0, 1)` Lloyd-Max codebook (`16`).
pub const GAUSS4_CODEBOOK_LEN: usize = 16;

/// Bit shift of the sign bit in a 4-bit sign-magnitude Gaussian code (`3`; `1` = `x >= 0`, `0` = `x < 0`).
pub const GAUSS4_SIGN_SHIFT: u8 = 3;

/// Magnitude mask of a 4-bit sign-magnitude Gaussian code (`0x07`).
pub const GAUSS4_MAG_MASK: u8 = 0x07;

/// Full 4-bit code mask (`0x0F`).
pub const GAUSS4_CODE_MASK: u8 = 0x0F;

/// Exact positive centroids `m_0 .. m_7` of the symmetric 16-level `N(0, 1)` Lloyd-Max quantizer.
///
/// Satisfies `m_k = (phi(t_{k-1}) - phi(t_k)) / (Phi(t_k) - Phi(t_{k-1}))` with `t_0 = 0`, `t_8 = +inf`,
/// and `t_k = (m_{k-1} + m_k) / 2` to full `f32` precision (unit-Gaussian MSE `0.009501008`).
pub const GAUSS_LLOYD_MAX_4BIT_POS: [f32; GAUSS4_POS_LEVELS] = [
    0.128_395_04,
    0.388_048_3,
    0.656_759_14,
    0.942_340_43,
    1.256_231_2,
    1.618_046_4,
    2.069_017_2,
    2.732_589_5,
];

/// Exact positive decision thresholds `t_1 .. t_7` of the symmetric 16-level `N(0, 1)` Lloyd-Max quantizer.
pub const GAUSS_LLOYD_MAX_4BIT_THRESH: [f32; GAUSS4_THRESH_COUNT] = [
    0.258_221_66,
    0.522_403_7,
    0.799_549_76,
    1.099_285_8,
    1.437_138_8,
    1.843_531_9,
    2.400_803_3,
];

const fn build_gauss4_codebook() -> [f32; GAUSS4_CODEBOOK_LEN] {
    let [m0, m1, m2, m3, m4, m5, m6, m7] = GAUSS_LLOYD_MAX_4BIT_POS;
    [
        -m0, -m1, -m2, -m3, -m4, -m5, -m6, -m7, m0, m1, m2, m3, m4, m5, m6, m7,
    ]
}

const fn build_gauss4_sq() -> [f32; GAUSS4_CODEBOOK_LEN] {
    let [
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
    ] = build_gauss4_codebook();
    [
        c0 * c0,
        c1 * c1,
        c2 * c2,
        c3 * c3,
        c4 * c4,
        c5 * c5,
        c6 * c6,
        c7 * c7,
        c8 * c8,
        c9 * c9,
        c10 * c10,
        c11 * c11,
        c12 * c12,
        c13 * c13,
        c14 * c14,
        c15 * c15,
    ]
}

/// Full 16-entry signed `N(0, 1)` Lloyd-Max lookup table indexed by `c = (sign_bit << 3) | mag`.
///
/// Entries `0..8` hold `-m_0 .. -m_7` (`x < 0`); entries `8..16` hold `+m_0 .. +m_7` (`x >= 0`).
pub const GAUSS_LLOYD_MAX_4BIT_CODEBOOK: [f32; GAUSS4_CODEBOOK_LEN] = build_gauss4_codebook();

/// Precomputed squared centroids `g(c)^2` for 1-step least-squares scale refinement.
pub const GAUSS_LLOYD_MAX_4BIT_SQ: [f32; GAUSS4_CODEBOOK_LEN] = build_gauss4_sq();

/// Number of positive magnitude levels in the symmetric 2-bit `N(0, 1)` Lloyd-Max codebook (`2`).
pub const GAUSS2_POS_LEVELS: usize = 2;

/// Total number of reconstruction levels in the 2-bit `N(0, 1)` Lloyd-Max codebook (`4`).
pub const GAUSS2_CODEBOOK_LEN: usize = 4;

/// Bit shift of the sign bit in a 2-bit sign-magnitude Gaussian code (`1`; `1` = `x >= 0`, `0` = `x < 0`).
pub const GAUSS2_SIGN_SHIFT: u8 = 1;

/// Full 2-bit code mask (`0x03`).
pub const GAUSS2_CODE_MASK: u8 = 0x03;

/// Exact positive centroids `[m_0, m_1]` of the symmetric 4-level `N(0, 1)` Lloyd-Max quantizer.
pub const GAUSS_LLOYD_MAX_2BIT_POS: [f32; GAUSS2_POS_LEVELS] = [0.452_780_04, 1.510_417_6];

/// Exact positive decision threshold `(m_0 + m_1) / 2` of the symmetric 4-level `N(0, 1)` Lloyd-Max quantizer.
pub const GAUSS_LLOYD_MAX_2BIT_THRESH: f32 = 0.981_598_8;

/// Full 4-entry signed 2-bit `N(0, 1)` Lloyd-Max lookup table indexed by `c = (sign_bit << 1) | mag_bit`.
pub const GAUSS_LLOYD_MAX_2BIT_CODEBOOK: [f32; GAUSS2_CODEBOOK_LEN] = [
    -GAUSS_LLOYD_MAX_2BIT_POS[0],
    -GAUSS_LLOYD_MAX_2BIT_POS[1],
    GAUSS_LLOYD_MAX_2BIT_POS[0],
    GAUSS_LLOYD_MAX_2BIT_POS[1],
];

/// Quantizes a unit-variance normal scalar into a 4-bit sign-magnitude Lloyd-Max code (`0..16`).
///
/// Uses a branchless 3-step binary threshold tree identical to `quantize_gauss4_unit` in WGSL:
/// `c = (sign_bit << 3) | mag`, where `sign_bit = 1` for `x >= 0.0` and `0` for `x < 0.0`.
#[inline]
#[must_use]
pub fn quantize_gauss4_unit(x: f32) -> u8 {
    let sign_bit = u8::from(x >= 0.0);
    let ax = x.abs();
    let b2 = ax >= GAUSS_LLOYD_MAX_4BIT_THRESH[3];
    let t_mid = if b2 {
        GAUSS_LLOYD_MAX_4BIT_THRESH[5]
    } else {
        GAUSS_LLOYD_MAX_4BIT_THRESH[1]
    };
    let b1 = ax >= t_mid;
    let t_lo = match (b2, b1) {
        (false, false) => GAUSS_LLOYD_MAX_4BIT_THRESH[0],
        (false, true) => GAUSS_LLOYD_MAX_4BIT_THRESH[2],
        (true, false) => GAUSS_LLOYD_MAX_4BIT_THRESH[4],
        (true, true) => GAUSS_LLOYD_MAX_4BIT_THRESH[6],
    };
    let b0 = ax >= t_lo;
    (sign_bit << GAUSS4_SIGN_SHIFT) | (u8::from(b2) << 2) | (u8::from(b1) << 1) | u8::from(b0)
}

/// Decodes a 4-bit sign-magnitude Gaussian code (`0..16`) into its unit-variance centroid.
#[inline]
#[must_use]
pub const fn decode_gauss4(nibble: u8) -> f32 {
    let [
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
    ] = GAUSS_LLOYD_MAX_4BIT_CODEBOOK;
    match nibble & GAUSS4_CODE_MASK {
        0 => c0,
        1 => c1,
        2 => c2,
        3 => c3,
        4 => c4,
        5 => c5,
        6 => c6,
        7 => c7,
        8 => c8,
        9 => c9,
        10 => c10,
        11 => c11,
        12 => c12,
        13 => c13,
        14 => c14,
        _ => c15,
    }
}

/// Returns the squared unit-variance centroid `g(c)^2` for a 4-bit code.
#[inline]
#[must_use]
pub const fn decode_gauss4_sq(nibble: u8) -> f32 {
    let [
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
    ] = GAUSS_LLOYD_MAX_4BIT_SQ;
    match nibble & GAUSS4_CODE_MASK {
        0 => c0,
        1 => c1,
        2 => c2,
        3 => c3,
        4 => c4,
        5 => c5,
        6 => c6,
        7 => c7,
        8 => c8,
        9 => c9,
        10 => c10,
        11 => c11,
        12 => c12,
        13 => c13,
        14 => c14,
        _ => c15,
    }
}

/// Quantizes a unit-variance normal scalar into a 2-bit sign-magnitude Lloyd-Max code (`0..4`).
#[inline]
#[must_use]
pub fn quantize_gauss2_unit(x: f32) -> u8 {
    let sign_bit = u8::from(x >= 0.0);
    let mag_bit = u8::from(x.abs() >= GAUSS_LLOYD_MAX_2BIT_THRESH);
    (sign_bit << GAUSS2_SIGN_SHIFT) | mag_bit
}

/// Decodes a 2-bit sign-magnitude Gaussian code (`0..4`) into its unit-variance centroid.
#[inline]
#[must_use]
pub const fn decode_gauss2(code2: u8) -> f32 {
    let [c0, c1, c2, c3] = GAUSS_LLOYD_MAX_2BIT_CODEBOOK;
    match code2 & GAUSS2_CODE_MASK {
        0 => c0,
        1 => c1,
        2 => c2,
        _ => c3,
    }
}

/// Selects the largest supported Walsh-Hadamard block size in `[128, 64, 32, 16]` dividing `dim`.
///
/// Returns `None` when `dim == 0` or `dim` is not a multiple of `16`.
#[inline]
#[must_use]
pub const fn select_wht_block_size(dim: usize) -> Option<usize> {
    if dim == 0 {
        return None;
    }
    let mut rest = WHT_BLOCK_SIZES_DESC.as_slice();
    while let Some((&candidate, tail)) = rest.split_first() {
        if dim.is_multiple_of(candidate) {
            return Some(candidate);
        }
        rest = tail;
    }
    None
}

/// Returns the exact normalization factor `1 / sqrt(block_size)` for supported WHT block sizes.
#[inline]
#[must_use]
pub const fn wht_inv_sqrt_block(block_size: usize) -> Option<f32> {
    match block_size {
        16 => Some(0.25),
        32 => Some(core::f32::consts::FRAC_1_SQRT_2 * 0.25),
        64 => Some(0.125),
        128 => Some(core::f32::consts::FRAC_1_SQRT_2 * 0.125),
        _ => None,
    }
}

/// Validates that `block_size` is in `{16, 32, 64, 128}` and divides a non-zero `dim`.
///
/// # Errors
///
/// Returns [`QuantError::InvalidGroupSize`] if `block_size` is unsupported, or
/// [`QuantError::DimensionMismatch`] if `dim == 0` or `!dim.is_multiple_of(block_size)`.
#[inline]
pub fn validate_wht_block_size(dim: usize, block_size: usize) -> Result<f32, QuantError> {
    let Some(inv_sqrt) = wht_inv_sqrt_block(block_size) else {
        return Err(QuantError::InvalidGroupSize(block_size));
    };
    if dim == 0 || !dim.is_multiple_of(block_size) {
        return Err(QuantError::DimensionMismatch(format!(
            "WHT dimension {dim} must be non-zero and divisible by block_size {block_size}"
        )));
    }
    Ok(inv_sqrt)
}

/// Ensures that `block_size` is in `{16, 32, 64, 128}` and divides a non-zero `dim`.
///
/// # Errors
///
/// Returns [`QuantError::InvalidGroupSize`] if `block_size` is unsupported, or
/// [`QuantError::DimensionMismatch`] if `dim == 0` or `!dim.is_multiple_of(block_size)`.
#[inline]
pub fn ensure_wht_block_size(dim: usize, block_size: usize) -> Result<(), QuantError> {
    if wht_inv_sqrt_block(block_size).is_none() {
        return Err(QuantError::InvalidGroupSize(block_size));
    }
    if dim == 0 || !dim.is_multiple_of(block_size) {
        return Err(QuantError::DimensionMismatch(format!(
            "WHT dimension {dim} must be non-zero and divisible by block_size {block_size}"
        )));
    }
    Ok(())
}

//! NVIDIA micro-scaling 4-bit floating-point (`GGML_TYPE_NVFP4`, discriminant `40`) codec.
//!
//! Matches upstream `ggml` / `llama.cpp` `block_nvfp4` wire layout verified empirically against
//! `Inkling-2-Mini-UD-Q4_K_M.gguf` (`36` bytes per `64` elements):
//! - `d[4]`: four unsigned `FP8 UE4M3` micro-scales (exponent bias `7`, max finite `448.0`),
//!   one per `16`-element sub-block.
//! - `qs[32]`: packed `FP4 E2M1` nibbles in **split-half** order inside each `16`-element
//!   sub-block (`j in 0..8`: low nibble maps to element `j`, high nibble maps to element `j + 8`).

use flm_common::{Error, Result};

/// Raw `ggml_type` discriminant for `GGML_TYPE_NVFP4`.
pub const NVFP4_GGML_TYPE_ID: u32 = 40;
/// Total elements encoded in one [`BlockNvfp4`] (`QK_NVFP4`).
pub const NVFP4_BLOCK_ELEMS: usize = 64;
/// Base-2 logarithm of [`NVFP4_BLOCK_ELEMS`] (`1 << 6 == 64`).
pub const NVFP4_BLOCK_SHIFT: u32 = 6;
/// Elements per micro-scaled sub-block (`QK_NVFP4_SUB`).
pub const NVFP4_SUBBLOCK_ELEMS: usize = 16;
/// Number of `16`-element sub-blocks inside one [`BlockNvfp4`] (`64 >> 4 == 4`).
pub const NVFP4_SUBBLOCKS_PER_BLOCK: usize = NVFP4_BLOCK_ELEMS >> 4;
/// Packed nibble bytes per `16`-element sub-block (`16 >> 1 == 8`).
pub const NVFP4_SUBBLOCK_PACKED_BYTES: usize = NVFP4_SUBBLOCK_ELEMS >> 1;
/// Total packed nibble bytes per [`BlockNvfp4`] (`64 >> 1 == 32`).
pub const NVFP4_PACKED_BYTES: usize = NVFP4_BLOCK_ELEMS >> 1;
/// Total wire byte size of one [`BlockNvfp4`] (`4 + 32 == 36`).
pub const NVFP4_BLOCK_BYTES: usize = NVFP4_SUBBLOCKS_PER_BLOCK + NVFP4_PACKED_BYTES;

/// Maximum finite `FP8 UE4M3` scale value (`(1 + 6/8) * 2^(15 - 7) = 448.0`).
pub const NVFP4_UE4M3_MAX_FINITE: f32 = 448.0;
/// Maximum valid finite `FP8 UE4M3` byte code (`0x7E`, representing `448.0`).
pub const NVFP4_UE4M3_MAX_CODE: u8 = 0x7E;
/// Canonical `FP8 UE4M3` NaN/invalid sentinel code (`0x7F`).
pub const NVFP4_UE4M3_NAN_CODE: u8 = 0x7F;
/// Exponent bias for `FP8 UE4M3` (`7`).
pub const NVFP4_UE4M3_EXP_BIAS: i32 = 7;
/// Subnormal quantum for `FP8 UE4M3` (`2^-9 = 1 / 512`).
pub const NVFP4_UE4M3_SUBNORMAL_STEP: f32 = 1.0 / 512.0;
/// Maximum finite magnitude representable by a 4-bit `FP4 E2M1` value (`6.0`).
pub const NVFP4_E2M1_MAX_MAG: f32 = 6.0;

/// Exact 16-entry `FP4 E2M1` lookup table matching `llama.cpp` `kvalues_fp4 * 0.5`.
///
/// Low 3 bits store unsigned magnitude (`{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`); bit 3 stores
/// sign (code `8` decodes to `+0.0`, matching `int8_t kvalues_fp4[8] == 0`).
pub const NVFP4_FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const ZERO_U8: u8 = 0;
const ONE_U8: u8 = 1;
const ZERO_U32: u32 = 0;
const ONE_U32: u32 = 1;
const ZERO_I32: i32 = 0;
const ONE_I32: i32 = 1;
const ZERO_F32: f32 = 0.0;
const HALF_F32: f32 = 0.5;
const NIBBLE_MASK_U8: u8 = 0x0F;
const NIBBLE_SHIFT_U8: u8 = 4;
const UE4M3_MAG_MASK_U8: u8 = 0x7F;
const UE4M3_EXP_SHIFT_U8: u8 = 3;
const UE4M3_EXP_MASK_U8: u8 = 0x0F;
const UE4M3_MANT_MASK_U8: u8 = 0x07;
const UE4M3_MAX_MANT_U8: u8 = 7;
const UE4M3_MAX_EXP_I32: i32 = 15;
const UE4M3_MAX_EXP_FINITE_MANT_U32: u32 = 6;
const UE4M3_MANT_MASK_U32: u32 = 0x07;
const UE4M3_EXP_SHIFT_U32: u32 = 3;
const UE4M3_F32_BIAS_DELTA: u32 = 120;
const UE4M3_F32_MANT_SHIFT: u32 = 20;
const UE4M3_ROUND_BIT_SHIFT: u32 = 19;
const UE4M3_SUBNORMAL_INV_STEP: f32 = 512.0;
const F32_EXP_SHIFT: u32 = 23;
const F32_EXP_MASK: u32 = 0xFF;
const F32_EXP_BIAS: i32 = 127;

const ERR_NVFP4_BLOCK_LEN: &str = "NVFP4 block byte length mismatch";
const ERR_NVFP4_ELEM_ALIGN: &str = "NVFP4 element count is not a multiple of block size";
const ERR_NVFP4_ROW_BYTES: &str = "NVFP4 raw byte length mismatch";
const ERR_NVFP4_OVERFLOW: &str = "NVFP4 byte length calculation overflow";
const ERR_NVFP4_NON_FINITE_INPUT: &str = "NVFP4 input contains non-finite f32 value";
const ERR_NVFP4_NON_FINITE_SCALE: &str = "NVFP4 tensor scale must be finite";
const ERR_NVFP4_INVALID_UE4M3: &str = "invalid unsigned FP8 UE4M3 scale byte";
const ERR_NVFP4_SLICE_BOUNDS: &str = "NVFP4 internal slice out of bounds";

/// Packed `GGML_TYPE_NVFP4` (`40`) wire block encoding `64` `FP4 E2M1` values across `4`
/// micro-scaled `16`-element sub-blocks (`36` bytes total).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlockNvfp4 {
    /// Four `FP8 UE4M3` micro-scales, one per `16`-element sub-block.
    pub d: [u8; NVFP4_SUBBLOCKS_PER_BLOCK],
    /// Packed `FP4 E2M1` nibbles (`8` bytes per sub-block, split-half layout).
    pub qs: [u8; NVFP4_PACKED_BYTES],
}

const _: () = assert!(size_of::<BlockNvfp4>() == NVFP4_BLOCK_BYTES);

#[inline]
const fn decode_e2m1_nibble(nibble: u8) -> f32 {
    match nibble & NIBBLE_MASK_U8 {
        0 | 8 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        7 => 6.0,
        9 => -0.5,
        10 => -1.0,
        11 => -1.5,
        12 => -2.0,
        13 => -3.0,
        14 => -4.0,
        _ => -6.0,
    }
}

#[inline]
const fn decode_ue4m3_subnormal(man: u8) -> f32 {
    match man & UE4M3_MANT_MASK_U8 {
        1 => 1.0 * NVFP4_UE4M3_SUBNORMAL_STEP,
        2 => 2.0 * NVFP4_UE4M3_SUBNORMAL_STEP,
        3 => 3.0 * NVFP4_UE4M3_SUBNORMAL_STEP,
        4 => 4.0 * NVFP4_UE4M3_SUBNORMAL_STEP,
        5 => 5.0 * NVFP4_UE4M3_SUBNORMAL_STEP,
        6 => 6.0 * NVFP4_UE4M3_SUBNORMAL_STEP,
        7 => 7.0 * NVFP4_UE4M3_SUBNORMAL_STEP,
        _ => ZERO_F32,
    }
}

/// Decode an `FP8 UE4M3` scale byte into its exact `f32` value (`0.0` for `0x00` and `NaN` codes
/// `0x7F`/`0xFF`, matching `llama.cpp` `ggml_ue4m3_to_fp32 * 2.0`).
#[inline]
#[must_use]
pub const fn ue4m3_to_f32(code: u8) -> f32 {
    let mag = code & UE4M3_MAG_MASK_U8;
    if mag == ZERO_U8 || mag == NVFP4_UE4M3_NAN_CODE {
        return ZERO_F32;
    }
    let exp = (mag >> UE4M3_EXP_SHIFT_U8) & UE4M3_EXP_MASK_U8;
    let man = mag & UE4M3_MANT_MASK_U8;
    if exp == ZERO_U8 {
        return decode_ue4m3_subnormal(man);
    }
    let exp_u32 = exp as u32;
    let man_u32 = man as u32;
    let f32_bits =
        ((exp_u32 + UE4M3_F32_BIAS_DELTA) << F32_EXP_SHIFT) | (man_u32 << UE4M3_F32_MANT_SHIFT);
    f32::from_bits(f32_bits)
}

/// Strictly decode an unsigned `FP8 UE4M3` scale byte, rejecting codes `>= 0x7F` (`NaN` or set
/// sign bit).
///
/// # Errors
/// Returns [`Error::Quant`] if `code > NVFP4_UE4M3_MAX_CODE`.
#[inline]
pub fn ue4m3_to_f32_strict(code: u8) -> Result<f32> {
    if code > NVFP4_UE4M3_MAX_CODE {
        return Err(Error::Quant(format!(
            "{ERR_NVFP4_INVALID_UE4M3}: 0x{code:02x}"
        )));
    }
    Ok(ue4m3_to_f32(code))
}

/// Encode a non-negative `f32` scale into the nearest unsigned `FP8 UE4M3` byte (`0x00..=0x7E`).
///
/// Non-positive or non-finite inputs map to `0x00`; finite values above `448.0` saturate to `0x7E`.
/// Preserves finite exponent-15 codes (`0x78..=0x7E` = `256.0..=448.0`).
#[inline]
#[must_use]
pub fn f32_to_ue4m3(val: f32) -> u8 {
    if !val.is_finite() || val <= ZERO_F32 {
        return ZERO_U8;
    }
    let clamped = val.min(NVFP4_UE4M3_MAX_FINITE);
    let bits = clamped.to_bits();
    let fp32_exp = ((bits >> F32_EXP_SHIFT) & F32_EXP_MASK).cast_signed() - F32_EXP_BIAS;
    let fp32_man = (bits >> UE4M3_F32_MANT_SHIFT) & UE4M3_MANT_MASK_U32;
    let mut ue4m3_exp = fp32_exp + NVFP4_UE4M3_EXP_BIAS;
    if ue4m3_exp <= ZERO_I32 {
        let scaled = clamped * UE4M3_SUBNORMAL_INV_STEP + HALF_F32;
        let mut man = ZERO_U8;
        let mut cand = ONE_U8;
        while cand <= UE4M3_MAX_MANT_U8 {
            if scaled >= f32::from(cand) {
                man = cand;
            }
            cand += ONE_U8;
        }
        return man;
    }
    if ue4m3_exp > UE4M3_MAX_EXP_I32 {
        return NVFP4_UE4M3_MAX_CODE;
    }
    let round_bit = (bits >> UE4M3_ROUND_BIT_SHIFT) & ONE_U32;
    let mut ue4m3_man = fp32_man + round_bit;
    if ue4m3_man > UE4M3_MANT_MASK_U32 {
        ue4m3_man = ZERO_U32;
        ue4m3_exp += ONE_I32;
        if ue4m3_exp > UE4M3_MAX_EXP_I32 {
            return NVFP4_UE4M3_MAX_CODE;
        }
    }
    if ue4m3_exp == UE4M3_MAX_EXP_I32 && ue4m3_man > UE4M3_MAX_EXP_FINITE_MANT_U32 {
        ue4m3_man = UE4M3_MAX_EXP_FINITE_MANT_U32;
    }
    let packed =
        (ue4m3_exp.cast_unsigned() << UE4M3_EXP_SHIFT_U32) | (ue4m3_man & UE4M3_MANT_MASK_U32);
    let [code, ..] = packed.to_le_bytes();
    code
}

#[inline]
fn best_e2m1_nibble(value: f32, scale: f32) -> u8 {
    let mut best_idx: usize = 0;
    let mut best_err = (NVFP4_FP4_E2M1_LUT[0] * scale - value).abs();
    for (idx, &level) in NVFP4_FP4_E2M1_LUT.iter().enumerate().skip(1) {
        let err = (level * scale - value).abs();
        if err < best_err {
            best_idx = idx;
            best_err = err;
        }
    }
    let [nibble, ..] = best_idx.to_le_bytes();
    nibble & NIBBLE_MASK_U8
}

impl BlockNvfp4 {
    /// Parse one [`BlockNvfp4`] from an exact `36`-byte slice.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if `src.len() != NVFP4_BLOCK_BYTES`.
    #[inline]
    pub fn from_bytes(src: &[u8]) -> Result<Self> {
        if src.len() != NVFP4_BLOCK_BYTES {
            return Err(Error::Quant(format!(
                "{ERR_NVFP4_BLOCK_LEN}: got {}, expected {NVFP4_BLOCK_BYTES}",
                src.len()
            )));
        }
        let d_slice = src
            .get(..NVFP4_SUBBLOCKS_PER_BLOCK)
            .ok_or_else(|| Error::Quant(ERR_NVFP4_SLICE_BOUNDS.to_owned()))?;
        let qs_slice = src
            .get(NVFP4_SUBBLOCKS_PER_BLOCK..NVFP4_BLOCK_BYTES)
            .ok_or_else(|| Error::Quant(ERR_NVFP4_SLICE_BOUNDS.to_owned()))?;
        let d: [u8; NVFP4_SUBBLOCKS_PER_BLOCK] = d_slice
            .try_into()
            .map_err(|err| Error::Quant(format!("{ERR_NVFP4_BLOCK_LEN}: {err}")))?;
        let qs: [u8; NVFP4_PACKED_BYTES] = qs_slice
            .try_into()
            .map_err(|err| Error::Quant(format!("{ERR_NVFP4_BLOCK_LEN}: {err}")))?;
        Ok(Self { d, qs })
    }

    /// Serialize this block to its canonical `36`-byte wire representation.
    #[inline]
    #[must_use]
    pub const fn to_bytes(self) -> [u8; NVFP4_BLOCK_BYTES] {
        let mut out = [ZERO_U8; NVFP4_BLOCK_BYTES];
        let (d_dst, qs_dst) = out.split_at_mut(NVFP4_SUBBLOCKS_PER_BLOCK);
        d_dst.copy_from_slice(&self.d);
        qs_dst.copy_from_slice(&self.qs);
        out
    }

    /// Dequantize all `64` elements of this block into `out`.
    #[inline]
    pub fn dequantize_into(&self, out: &mut [f32; NVFP4_BLOCK_ELEMS]) {
        let (qs_subs, _) = self.qs.as_chunks::<NVFP4_SUBBLOCK_PACKED_BYTES>();
        let (out_subs, _) = out.as_chunks_mut::<NVFP4_SUBBLOCK_ELEMS>();
        for ((&scale_byte, qs_sub), out_sub) in self.d.iter().zip(qs_subs).zip(out_subs) {
            let scale = ue4m3_to_f32(scale_byte);
            let (out_lo, out_hi) = out_sub.split_at_mut(NVFP4_SUBBLOCK_PACKED_BYTES);
            for ((&packed, dst_lo), dst_hi) in
                qs_sub.iter().zip(out_lo.iter_mut()).zip(out_hi.iter_mut())
            {
                *dst_lo = decode_e2m1_nibble(packed) * scale;
                *dst_hi = decode_e2m1_nibble(packed >> NIBBLE_SHIFT_U8) * scale;
            }
        }
    }

    /// Compute the inner product of this `64`-element block against `activations`.
    #[inline]
    #[must_use]
    pub fn dot_f32(&self, activations: &[f32; NVFP4_BLOCK_ELEMS]) -> f32 {
        let mut acc = ZERO_F32;
        let (qs_subs, _) = self.qs.as_chunks::<NVFP4_SUBBLOCK_PACKED_BYTES>();
        let (act_subs, _) = activations.as_chunks::<NVFP4_SUBBLOCK_ELEMS>();
        for ((&scale_byte, qs_sub), act_sub) in self.d.iter().zip(qs_subs).zip(act_subs) {
            let scale = ue4m3_to_f32(scale_byte);
            let (act_lo, act_hi) = act_sub.split_at(NVFP4_SUBBLOCK_PACKED_BYTES);
            let mut sub_acc = ZERO_F32;
            for ((&packed, &x_lo), &x_hi) in qs_sub.iter().zip(act_lo.iter()).zip(act_hi.iter()) {
                sub_acc += decode_e2m1_nibble(packed) * x_lo;
                sub_acc += decode_e2m1_nibble(packed >> NIBBLE_SHIFT_U8) * x_hi;
            }
            acc += sub_acc * scale;
        }
        acc
    }

    /// Quantize `64` finite `f32` values into one [`BlockNvfp4`] using nearest-level `E2M1` search
    /// matching `llama.cpp` `quantize_row_nvfp4_ref`.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if any element in `src` is `NaN` or infinite.
    pub fn quantize_block(src: &[f32; NVFP4_BLOCK_ELEMS]) -> Result<Self> {
        for (idx, &val) in src.iter().enumerate() {
            if !val.is_finite() {
                return Err(Error::Quant(format!(
                    "{ERR_NVFP4_NON_FINITE_INPUT} at index {idx}: {val}"
                )));
            }
        }
        let mut d = [ZERO_U8; NVFP4_SUBBLOCKS_PER_BLOCK];
        let mut qs = [ZERO_U8; NVFP4_PACKED_BYTES];
        let (qs_subs, _) = qs.as_chunks_mut::<NVFP4_SUBBLOCK_PACKED_BYTES>();
        let (src_subs, _) = src.as_chunks::<NVFP4_SUBBLOCK_ELEMS>();
        for ((d_slot, qs_sub), src_sub) in d.iter_mut().zip(qs_subs).zip(src_subs) {
            let mut amax = ZERO_F32;
            for &val in src_sub {
                let mag = val.abs();
                if mag > amax {
                    amax = mag;
                }
            }
            let ue = f32_to_ue4m3(amax / NVFP4_E2M1_MAX_MAG);
            *d_slot = ue;
            let scale = ue4m3_to_f32(ue);
            let (src_lo, src_hi) = src_sub.split_at(NVFP4_SUBBLOCK_PACKED_BYTES);
            for ((dst_byte, &v_lo), &v_hi) in
                qs_sub.iter_mut().zip(src_lo.iter()).zip(src_hi.iter())
            {
                let x0 = best_e2m1_nibble(v_lo, scale);
                let x1 = best_e2m1_nibble(v_hi, scale);
                *dst_byte = x0 | (x1 << NIBBLE_SHIFT_U8);
            }
        }
        Ok(Self { d, qs })
    }
}

/// Compute the exact wire byte length required for `num_elems` `NVFP4` elements.
///
/// # Errors
/// Returns [`Error::Quant`] if `num_elems` is not a multiple of [`NVFP4_BLOCK_ELEMS`] (`64`) or
/// multiplication overflows `usize`.
pub fn nvfp4_row_bytes(num_elems: usize) -> Result<usize> {
    if !num_elems.is_multiple_of(NVFP4_BLOCK_ELEMS) {
        return Err(Error::Quant(format!(
            "{ERR_NVFP4_ELEM_ALIGN} ({NVFP4_BLOCK_ELEMS}): got {num_elems}"
        )));
    }
    let blocks = num_elems >> NVFP4_BLOCK_SHIFT;
    blocks
        .checked_mul(NVFP4_BLOCK_BYTES)
        .ok_or_else(|| Error::Quant(ERR_NVFP4_OVERFLOW.to_owned()))
}

fn validate_nvfp4_row_lengths(raw_len: usize, num_elems: usize) -> Result<()> {
    let expected = nvfp4_row_bytes(num_elems)?;
    if raw_len != expected {
        return Err(Error::Quant(format!(
            "{ERR_NVFP4_ROW_BYTES}: got {raw_len} bytes for {num_elems} elements, expected {expected}"
        )));
    }
    Ok(())
}

/// Dequantize a contiguous slice of `GGML_TYPE_NVFP4` blocks into `out`.
///
/// # Errors
/// Returns [`Error::Quant`] if `out.len()` is not a multiple of `64` or `raw_bytes.len()` does not
/// match `(out.len() / 64) * 36`.
pub fn dequant_nvfp4_row(raw_bytes: &[u8], out: &mut [f32]) -> Result<()> {
    validate_nvfp4_row_lengths(raw_bytes.len(), out.len())?;
    let (raw_chunks, raw_rem) = raw_bytes.as_chunks::<NVFP4_BLOCK_BYTES>();
    let (out_chunks, out_rem) = out.as_chunks_mut::<NVFP4_BLOCK_ELEMS>();
    if !raw_rem.is_empty() || !out_rem.is_empty() || raw_chunks.len() != out_chunks.len() {
        return Err(Error::Quant(ERR_NVFP4_SLICE_BOUNDS.to_owned()));
    }
    for (src_chunk, dst_chunk) in raw_chunks.iter().zip(out_chunks.iter_mut()) {
        let block = BlockNvfp4::from_bytes(src_chunk)?;
        block.dequantize_into(dst_chunk);
    }
    Ok(())
}

/// Dequantize a contiguous `GGML_TYPE_NVFP4` slice into `out` and apply a per-tensor/per-expert
/// outer `f32` scale factor (such as `blk.N.ffn_down_exps.scale[expert]`).
///
/// # Errors
/// Returns [`Error::Quant`] if `tensor_scale` is non-finite or slice lengths mismatch.
pub fn dequant_nvfp4_row_scaled(
    raw_bytes: &[u8],
    tensor_scale: f32,
    out: &mut [f32],
) -> Result<()> {
    if !tensor_scale.is_finite() {
        return Err(Error::Quant(format!(
            "{ERR_NVFP4_NON_FINITE_SCALE}: got {tensor_scale}"
        )));
    }
    dequant_nvfp4_row(raw_bytes, out)?;
    for slot in out.iter_mut() {
        *slot *= tensor_scale;
    }
    Ok(())
}

/// Compute the inner product of a `GGML_TYPE_NVFP4` row against `activations`.
///
/// # Errors
/// Returns [`Error::Quant`] if `activations.len()` is not a multiple of `64` or `raw_bytes.len()`
/// does not match `(activations.len() / 64) * 36`.
pub fn dot_nvfp4_f32(raw_bytes: &[u8], activations: &[f32]) -> Result<f32> {
    validate_nvfp4_row_lengths(raw_bytes.len(), activations.len())?;
    let (raw_chunks, raw_rem) = raw_bytes.as_chunks::<NVFP4_BLOCK_BYTES>();
    let (act_chunks, act_rem) = activations.as_chunks::<NVFP4_BLOCK_ELEMS>();
    if !raw_rem.is_empty() || !act_rem.is_empty() || raw_chunks.len() != act_chunks.len() {
        return Err(Error::Quant(ERR_NVFP4_SLICE_BOUNDS.to_owned()));
    }
    let mut sum = ZERO_F32;
    for (src_chunk, act_chunk) in raw_chunks.iter().zip(act_chunks.iter()) {
        let block = BlockNvfp4::from_bytes(src_chunk)?;
        sum += block.dot_f32(act_chunk);
    }
    Ok(sum)
}

/// Quantize a contiguous `f32` row into `GGML_TYPE_NVFP4` blocks inside `out_bytes`.
///
/// # Errors
/// Returns [`Error::Quant`] if `src.len()` is not a multiple of `64`, `out_bytes.len()` does not
/// match `(src.len() / 64) * 36`, or `src` contains non-finite values.
pub fn quantize_nvfp4_row(src: &[f32], out_bytes: &mut [u8]) -> Result<()> {
    validate_nvfp4_row_lengths(out_bytes.len(), src.len())?;
    let (src_chunks, src_rem) = src.as_chunks::<NVFP4_BLOCK_ELEMS>();
    let (dst_chunks, dst_rem) = out_bytes.as_chunks_mut::<NVFP4_BLOCK_BYTES>();
    if !src_rem.is_empty() || !dst_rem.is_empty() || src_chunks.len() != dst_chunks.len() {
        return Err(Error::Quant(ERR_NVFP4_SLICE_BOUNDS.to_owned()));
    }
    for (src_chunk, dst_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let block = BlockNvfp4::quantize_block(src_chunk)?;
        *dst_chunk = block.to_bytes();
    }
    Ok(())
}

/// Allocate and return a packed `GGML_TYPE_NVFP4` byte buffer quantized from `src`.
///
/// # Errors
/// Returns [`Error::Quant`] if `src.len()` is not a multiple of `64` or contains non-finite values.
pub fn quantize_nvfp4_row_to_vec(src: &[f32]) -> Result<Vec<u8>> {
    let byte_len = nvfp4_row_bytes(src.len())?;
    let mut out = vec![ZERO_U8; byte_len];
    quantize_nvfp4_row(src, &mut out)?;
    Ok(out)
}

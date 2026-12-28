//! GGUF sub-block scale/bias decoding for lossless `Affine8` conversion.

use flm_common::{Error, Result};
use flm_safetensors::GgufTensorType as GT;

use super::{ERR_BAD_HDR, ERR_UNSUPPORTED_BLOCK, Shape2, terr};

const BOUNDS_Q1_0: (f32, f32) = (-1.0, 1.0);
const BOUNDS_Q2_0: (f32, f32) = (-1.0, 2.0);
const OFF_PTQ1_0_SCALE: usize = 26;
const BOUNDS_Q4_0: (f32, f32) = (-8.0, 7.0);
const BOUNDS_Q5_0: (f32, f32) = (-16.0, 15.0);
const BOUNDS_Q8_0: (f32, f32) = (-128.0, 127.0);
const BOUNDS_IQ4NL: (f32, f32) = (-127.0, 113.0);
const BOUNDS_Q6: (f32, f32) = (-32.0, 31.0);
const BOUNDS_Q3: (f32, f32) = (-4.0, 3.0);
/// `IQ2` codebook magnitudes are 8, 25 and 43 steps.
const BOUNDS_IQ2: (f32, f32) = (-43.0, 43.0);
/// `IQ3_XXS` codebook magnitudes are 4 to 62 steps.
const BOUNDS_IQ3_XXS: (f32, f32) = (-62.0, 62.0);
/// `IQ3_S` codebook magnitudes are the odd numbers from 1 to 15 steps.
const BOUNDS_IQ3_S: (f32, f32) = (-15.0, 15.0);
/// `IQ1` weights are `g ± 1/8` for `g` in -1, 0, 1, which is at most nine eighths.
const BOUNDS_IQ1: (f32, f32) = (-9.0, 9.0);
/// Step of the grid that holds every `g ± 1/8`.
const IQ1_STEP: f32 = 0.125;
const MAX_Q4_U_F32: f32 = 15.0;
const MAX_Q5_U_F32: f32 = 31.0;
const MAX_Q2_U_F32: f32 = 3.0;
const OFF_Q6K: Shape2 = (192, 208);
const OFF_Q3K: Shape2 = (96, 108);
const OFF_Q2K: Shape2 = (80, 82);
/// Offset of the sign and scale words of an `IQ3_XXS` block.
const OFF_IQ3_XXS_SCALES: usize = 66;
/// Offset of the per-group words of an `IQ1_S` block.
const OFF_IQ1_S_WORDS: usize = 34;
/// Offset of the 4-bit scales of `IQ2_XS` and `IQ2_S` blocks.
const OFF_IQ2_XS_SCALES: usize = 66;
const OFF_IQ2_S_SCALES: usize = 74;
/// Offset of the 4-bit scales of an `IQ3_S` block.
const OFF_IQ3_S_SCALES: usize = 106;
/// Offset of the packed 3-bit scales of an `IQ1_M` block.
const OFF_IQ1_M_SCALES: usize = 48;
/// Bytes of the word carrying one group's scale in `IQ2_XXS` blocks, after the 2-byte block scale.
const IQ2_XXS_GROUP_BYTES: usize = 8;
const F16_BYTES: usize = 2;
const NIBBLE_BITS: usize = 4;
const NIBBLE_MASK: u8 = 0x0F;
/// Shift that leaves the 4-bit scale stored at the top of a 32-bit word.
const TOP_NIBBLE_SHIFT_U32: u32 = 28;
/// Position and mask of the 3-bit scale of an `IQ1_S` group word.
const IQ1_S_SCALE_SHIFT: u16 = 12;
const IQ1_SCALE_MASK: u16 = 0b111;
/// `IQ1_M` packs four 3-bit scales and four bits of the block scale into each 16-bit word.
const IQ1_M_SCALES_PER_WORD: usize = 4;
const IQ1_SCALE_BITS: usize = 3;
const IQ1_M_D_SHIFT: usize = 12;
const IQ1_M_WORDS: usize = 4;

fn gguf_arr<const N: usize>(raw: &[u8], off: usize) -> Result<[u8; N]> {
    raw.get(off..off + N)
        .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))?
        .try_into()
        .map_err(terr)
}

fn gguf_f16(raw: &[u8], off: usize) -> Result<f32> {
    Ok(flm_quant::f16_bits_to_f32(u16::from_le_bytes(
        gguf_arr::<2>(raw, off)?,
    )))
}

fn signed_sb(s: f32, (c_min, c_max): (f32, f32), off: f32) -> (f32, f32) {
    if s >= 0.0_f32 {
        (s, s * c_min + off)
    } else {
        (-s, s * c_max + off)
    }
}

/// 4-bit scale `idx` of a nibble-packed scale array starting at `off`.
fn nibble_scale(blk: &[u8], off: usize, idx: usize) -> Result<f32> {
    let [byte] = gguf_arr::<1>(blk, off + idx.div_euclid(2))?;
    Ok(f32::from(
        (byte >> (idx.rem_euclid(2) * NIBBLE_BITS)) & NIBBLE_MASK,
    ))
}

/// Top 4 bits of the 32-bit word at `off`.
fn top_nibble_scale(blk: &[u8], off: usize) -> Result<f32> {
    let [.., high] =
        (u32::from_le_bytes(gguf_arr::<4>(blk, off)?) >> TOP_NIBBLE_SHIFT_U32).to_be_bytes();
    Ok(f32::from(high))
}

fn gguf_u16(blk: &[u8], off: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(gguf_arr::<F16_BYTES>(blk, off)?))
}

/// `2 * code + 1`, the odd-integer scale used by `IQ1` and `IQ3_S`.
const fn odd_scale(code: f32) -> f32 {
    2.0 * code + 1.0
}

/// Step of group `sb` of an `IQ1_M` block, whose `f16` block scale is spread over the scale words.
fn iq1_m_step(blk: &[u8], sb: usize) -> Result<f32> {
    let mut d_bits = 0_u16;
    for word in 0..IQ1_M_WORDS {
        let bits = gguf_u16(blk, OFF_IQ1_M_SCALES + word * F16_BYTES)? >> IQ1_M_D_SHIFT;
        d_bits |= bits << (word * NIBBLE_BITS);
    }
    let word = gguf_u16(
        blk,
        OFF_IQ1_M_SCALES + sb.div_euclid(IQ1_M_SCALES_PER_WORD) * F16_BYTES,
    )?;
    let code = (word >> (sb.rem_euclid(IQ1_M_SCALES_PER_WORD) * IQ1_SCALE_BITS)) & IQ1_SCALE_MASK;
    Ok(flm_quant::f16_bits_to_f32(d_bits) * odd_scale(f32::from(code)) * IQ1_STEP)
}

/// Step and bounds of the integer grid holding every weight of group `sb`, for the codebook types.
fn codebook_grid(gt: GT, blk: &[u8], sb: usize) -> Result<Option<(f32, (f32, f32))>> {
    Ok(Some(match gt {
        GT::Iq2Xxs => {
            let word = F16_BYTES + sb * IQ2_XXS_GROUP_BYTES + size_of::<u32>();
            let scale = 0.5 + top_nibble_scale(blk, word)?;
            (gguf_f16(blk, 0)? * scale * 0.25, BOUNDS_IQ2)
        }
        GT::Iq2Xs | GT::Iq2S => {
            let off = if gt == GT::Iq2Xs {
                OFF_IQ2_XS_SCALES
            } else {
                OFF_IQ2_S_SCALES
            };
            let scale = 0.5 + nibble_scale(blk, off, sb)?;
            (gguf_f16(blk, 0)? * scale * 0.25, BOUNDS_IQ2)
        }
        GT::Iq3Xxs => {
            let word = OFF_IQ3_XXS_SCALES + sb * size_of::<u32>();
            let scale = 0.5 + top_nibble_scale(blk, word)?;
            (gguf_f16(blk, 0)? * scale * 0.5, BOUNDS_IQ3_XXS)
        }
        GT::Iq3S => {
            let scale = odd_scale(nibble_scale(blk, OFF_IQ3_S_SCALES, sb)?);
            (gguf_f16(blk, 0)? * scale, BOUNDS_IQ3_S)
        }
        GT::Iq1S => {
            let word = gguf_u16(blk, OFF_IQ1_S_WORDS + sb * F16_BYTES)?;
            let code = (word >> IQ1_S_SCALE_SHIFT) & IQ1_SCALE_MASK;
            let scale = odd_scale(f32::from(code));
            (gguf_f16(blk, 0)? * scale * IQ1_STEP, BOUNDS_IQ1)
        }
        GT::Iq1M => (iq1_m_step(blk, sb)?, BOUNDS_IQ1),
        _ => return Ok(None),
    }))
}

pub(crate) fn gguf_subblock_affine8_sb(gt: GT, blk: &[u8], sb: usize) -> Result<(f32, f32)> {
    use flm_quant::K_SCALE_BYTES;
    let at = |s: &[i8]| {
        s.get(sb)
            .copied()
            .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))
    };
    match gt {
        GT::Q4_0 => Ok(signed_sb(gguf_f16(blk, 0)?, BOUNDS_Q4_0, 0.0)),
        GT::Q5_0 => Ok(signed_sb(gguf_f16(blk, 0)?, BOUNDS_Q5_0, 0.0)),
        GT::Q8_0 => Ok(signed_sb(gguf_f16(blk, 0)?, BOUNDS_Q8_0, 0.0)),
        GT::Iq4Nl => Ok(signed_sb(gguf_f16(blk, 0)?, BOUNDS_IQ4NL, 0.0)),
        GT::Q4_1 => Ok(signed_sb(
            gguf_f16(blk, 0)?,
            (0.0, MAX_Q4_U_F32),
            gguf_f16(blk, 2)?,
        )),
        GT::Q5_1 => Ok(signed_sb(
            gguf_f16(blk, 0)?,
            (0.0, MAX_Q5_U_F32),
            gguf_f16(blk, 2)?,
        )),
        GT::Iq4Xs => {
            let sh = u16::from_le_bytes(gguf_arr::<2>(blk, 2)?);
            let sc = f32::from(at(&flm_quant::unpack_scales_iq4_xs(
                sh,
                &gguf_arr::<4>(blk, 4)?,
            ))?);
            Ok(signed_sb(gguf_f16(blk, 0)? * sc, BOUNDS_IQ4NL, 0.0))
        }
        GT::Q4K | GT::Q5K => {
            let (sc, m) = flm_quant::get_scale_min_k4(sb, &gguf_arr::<K_SCALE_BYTES>(blk, 4)?);
            let hi = if gt == GT::Q4K {
                MAX_Q4_U_F32
            } else {
                MAX_Q5_U_F32
            };
            let (ds, dm) = (
                gguf_f16(blk, 0)? * f32::from(sc),
                -gguf_f16(blk, 2)? * f32::from(m),
            );
            Ok(signed_sb(ds, (0.0, hi), dm))
        }
        GT::Q6K => {
            let sc = f32::from(gguf_arr::<1>(blk, OFF_Q6K.0 + sb)?[0].cast_signed());
            Ok(signed_sb(gguf_f16(blk, OFF_Q6K.1)? * sc, BOUNDS_Q6, 0.0))
        }
        GT::Q3K => {
            let raw_s = flm_quant::unpack_scales_q3_k(&gguf_arr::<K_SCALE_BYTES>(blk, OFF_Q3K.0)?);
            Ok(signed_sb(
                gguf_f16(blk, OFF_Q3K.1)? * f32::from(at(&raw_s)?),
                BOUNDS_Q3,
                0.0,
            ))
        }
        GT::Q2K => {
            let b = gguf_arr::<1>(blk, sb)?[0];
            let (d0, d1) = (gguf_f16(blk, OFF_Q2K.0)?, gguf_f16(blk, OFF_Q2K.1)?);
            Ok(signed_sb(
                d0 * f32::from(b & 0x0F),
                (0.0, MAX_Q2_U_F32),
                -d1 * f32::from(b >> 4),
            ))
        }
        GT::Mxfp4 => {
            let half_scale = flm_quant::ggml_e8m0_to_fp32_half(gguf_arr::<1>(blk, 0)?[0]);
            Ok((
                half_scale,
                half_scale * flm_quant::GGUF_MXFP4_AFFINE8_BIAS_UNITS,
            ))
        }
        GT::Q1_0 => Ok(signed_sb(gguf_f16(blk, 0)?, BOUNDS_Q1_0, 0.0)),
        GT::Tq1_0 => Ok(signed_sb(
            gguf_f16(blk, flm_quant::TQ1_0_SCALE_OFFSET)?,
            BOUNDS_Q1_0,
            0.0,
        )),
        GT::Tq2_0 => Ok(signed_sb(
            gguf_f16(blk, flm_quant::TQ2_0_SCALE_OFFSET)?,
            BOUNDS_Q2_0,
            0.0,
        )),
        GT::Q2_0 | GT::Pq2_0 => Ok(signed_sb(gguf_f16(blk, 0)?, BOUNDS_Q2_0, 0.0)),
        GT::Ptq1_0 => Ok(signed_sb(
            gguf_f16(blk, OFF_PTQ1_0_SCALE)?,
            BOUNDS_Q1_0,
            0.0,
        )),
        GT::Nvfp4 => {
            let d = flm_quant::ue4m3_to_f32(gguf_arr::<1>(blk, sb)?[0]);
            Ok(signed_sb(
                d,
                (
                    -flm_quant::NVFP4_E2M1_MAX_MAG,
                    flm_quant::NVFP4_E2M1_MAX_MAG,
                ),
                0.0,
            ))
        }
        other => match codebook_grid(other, blk, sb)? {
            Some((step, bounds)) => Ok(signed_sb(step, bounds, 0.0)),
            None => Err(Error::Tensor(format!("{other:?}: {ERR_UNSUPPORTED_BLOCK}"))),
        },
    }
}

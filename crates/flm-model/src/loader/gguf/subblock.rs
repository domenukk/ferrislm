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
const MAX_Q4_U_F32: f32 = 15.0;
const MAX_Q5_U_F32: f32 = 31.0;
const MAX_Q2_U_F32: f32 = 3.0;
const OFF_Q6K: Shape2 = (192, 208);
const OFF_Q3K: Shape2 = (96, 108);
const OFF_Q2K: Shape2 = (80, 82);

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
        other => Err(Error::Tensor(format!("{other:?}: {ERR_UNSUPPORTED_BLOCK}"))),
    }
}

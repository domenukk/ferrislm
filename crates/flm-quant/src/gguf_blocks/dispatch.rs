//! Per-dtype GGUF block dequantization, row expansion, and dot-product dispatch (`L144.A.2`).

use flm_common::{Error, Result};
use flm_safetensors::GgufTensorType;

use super::{
    BlockIQ1_M, BlockIQ1_S, BlockIQ2_S, BlockIQ2_XS, BlockIQ2_XXS, BlockIQ3_S, BlockIQ3_XXS,
    BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_0, BlockQ4_1, BlockQ5_0, BlockQ5_1, BlockQ5_K,
    BlockQ8_1, b_at, f64_bits_to_f32, i64_to_f32, set_f32,
};
use crate::convert::{bf16_bits_to_f32, f16_bits_to_f32};

#[inline]
pub(super) fn le_u16_at(src: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([b_at(src, offset), b_at(src, offset + 1)])
}

#[inline]
fn copy_bytes(dst: &mut [u8], src: &[u8], start: usize, end: usize) {
    if let Some(sub) = src.get(start..end) {
        dst.copy_from_slice(sub);
    }
}

#[inline]
fn out_array_mut<const N: usize>(out: &mut [f32]) -> Result<&mut [f32; N]> {
    let sub = out
        .get_mut(..N)
        .ok_or_else(|| Error::Tensor(format!("output slice shorter than {N}")))?;
    sub.try_into()
        .map_err(|e| Error::Tensor(format!("slice shape mismatch: {e}")))
}

fn dequantize_scalar_block(dtype: GgufTensorType, src: &[u8], out: &mut [f32]) -> bool {
    match dtype {
        GgufTensorType::F32 => {
            let val = f32::from_le_bytes([b_at(src, 0), b_at(src, 1), b_at(src, 2), b_at(src, 3)]);
            set_f32(out, 0, val);
        }
        GgufTensorType::F16 => {
            set_f32(out, 0, f16_bits_to_f32(le_u16_at(src, 0)));
        }
        GgufTensorType::BF16 => {
            set_f32(out, 0, bf16_bits_to_f32(le_u16_at(src, 0)));
        }
        GgufTensorType::F64 => {
            let bits = u64::from_le_bytes([
                b_at(src, 0),
                b_at(src, 1),
                b_at(src, 2),
                b_at(src, 3),
                b_at(src, 4),
                b_at(src, 5),
                b_at(src, 6),
                b_at(src, 7),
            ]);
            set_f32(out, 0, f64_bits_to_f32(bits));
        }
        GgufTensorType::I8 => {
            set_f32(out, 0, f32::from(b_at(src, 0).cast_signed()));
        }
        GgufTensorType::I16 => {
            let val = i16::from_le_bytes([b_at(src, 0), b_at(src, 1)]);
            set_f32(out, 0, f32::from(val));
        }
        GgufTensorType::I32 => {
            let val = i32::from_le_bytes([b_at(src, 0), b_at(src, 1), b_at(src, 2), b_at(src, 3)]);
            set_f32(out, 0, i64_to_f32(i64::from(val)));
        }
        GgufTensorType::I64 => {
            let val = i64::from_le_bytes([
                b_at(src, 0),
                b_at(src, 1),
                b_at(src, 2),
                b_at(src, 3),
                b_at(src, 4),
                b_at(src, 5),
                b_at(src, 6),
                b_at(src, 7),
            ]);
            set_f32(out, 0, i64_to_f32(val));
        }
        _ => return false,
    }
    true
}

/// Dequantize a single GGUF block from `src` into `out`.
///
/// # Errors
/// Returns [`Error::Tensor`] if slice lengths are smaller than required by `dtype`.
pub fn dequantize_block(dtype: GgufTensorType, src: &[u8], out: &mut [f32]) -> Result<()> {
    let (block_elems, _, block_bytes) = dtype.block_traits();
    if src.len() < block_bytes {
        return Err(Error::Tensor(format!(
            "Insufficient bytes for block {dtype:?}: got {}, expected {block_bytes}",
            src.len()
        )));
    }
    if out.len() < block_elems {
        return Err(Error::Tensor(format!(
            "Insufficient output buffer for block {dtype:?}: got {}, expected {block_elems}",
            out.len()
        )));
    }
    if dequantize_scalar_block(dtype, src, out) {
        return Ok(());
    }
    match dtype {
        GgufTensorType::F32
        | GgufTensorType::F16
        | GgufTensorType::BF16
        | GgufTensorType::F64
        | GgufTensorType::I8
        | GgufTensorType::I16
        | GgufTensorType::I32
        | GgufTensorType::I64 => {}
        GgufTensorType::Q4_0
        | GgufTensorType::Q4_1
        | GgufTensorType::Q5_0
        | GgufTensorType::Q5_1
        | GgufTensorType::Q8_0
        | GgufTensorType::Q8_1 => dequantize_legacy_q_block(dtype, src, out)?,
        GgufTensorType::Q2K
        | GgufTensorType::Q3K
        | GgufTensorType::Q4K
        | GgufTensorType::Q5K
        | GgufTensorType::Q6K
        | GgufTensorType::Q8K => dequantize_kquant_block(dtype, src, out)?,
        GgufTensorType::Iq2Xxs
        | GgufTensorType::Iq2Xs
        | GgufTensorType::Iq2S
        | GgufTensorType::Iq3Xxs
        | GgufTensorType::Iq3S
        | GgufTensorType::Iq1S
        | GgufTensorType::Iq1M
        | GgufTensorType::Iq4Nl
        | GgufTensorType::Iq4Xs
        | GgufTensorType::Tq1_0
        | GgufTensorType::Tq2_0 => dequantize_iq_tq_block(dtype, src, out)?,
        GgufTensorType::Mxfp4 => {
            let block_bytes = src
                .first_chunk::<{ crate::mxfp4_fp8::GGUF_MXFP4_BLOCK_BYTES }>()
                .ok_or_else(|| Error::Tensor("MXFP4 block slice out of bounds".to_owned()))?;
            crate::mxfp4_fp8::dequant_gguf_mxfp4_block(
                block_bytes,
                out_array_mut::<{ crate::mxfp4_fp8::MXFP4_GROUP_SIZE }>(out)?,
            );
        }
        GgufTensorType::Nvfp4 => {
            let block_bytes = src
                .get(..crate::nvfp4::NVFP4_BLOCK_BYTES)
                .ok_or_else(|| Error::Tensor("NVFP4 block slice out of bounds".to_owned()))?;
            let block = crate::nvfp4::BlockNvfp4::from_bytes(block_bytes)?;
            block.dequantize_into(out_array_mut::<{ crate::nvfp4::NVFP4_BLOCK_ELEMS }>(out)?);
        }
        GgufTensorType::Q1_0 => {
            let block_bytes = src
                .first_chunk::<{ crate::bonsai_ternary::Q1_0_BLOCK_BYTES }>()
                .ok_or_else(|| Error::Tensor("Q1_0 block slice out of bounds".to_owned()))?;
            crate::bonsai_ternary::dequant_q1_0_block(
                block_bytes,
                out_array_mut::<{ crate::bonsai_ternary::Q1_0_BLOCK_ELEMS }>(out)?,
            );
        }
        GgufTensorType::Q2_0 => {
            let block_bytes = src
                .first_chunk::<{ crate::bonsai_ternary::Q2_0_BLOCK_BYTES }>()
                .ok_or_else(|| Error::Tensor("Q2_0 block slice out of bounds".to_owned()))?;
            crate::bonsai_ternary::dequant_q2_0_block(
                block_bytes,
                out_array_mut::<{ crate::bonsai_ternary::Q2_0_BLOCK_ELEMS }>(out)?,
            );
        }
        GgufTensorType::Pq2_0 => {
            let block_bytes = src
                .first_chunk::<{ crate::bonsai_ternary::PQ2_0_BLOCK_BYTES }>()
                .ok_or_else(|| Error::Tensor("PQ2_0 block slice out of bounds".to_owned()))?;
            crate::bonsai_ternary::dequant_pq2_0_block(
                block_bytes,
                out_array_mut::<{ crate::bonsai_ternary::PQ2_0_BLOCK_ELEMS }>(out)?,
            );
        }
        GgufTensorType::Ptq1_0 => {
            let block_bytes = src
                .first_chunk::<{ crate::bonsai_ternary::PTQ1_0_BLOCK_BYTES }>()
                .ok_or_else(|| Error::Tensor("PTQ1_0 block slice out of bounds".to_owned()))?;
            crate::bonsai_ternary::dequant_ptq1_0_block(
                block_bytes,
                out_array_mut::<{ crate::bonsai_ternary::PTQ1_0_BLOCK_ELEMS }>(out)?,
            );
        }
    }
    Ok(())
}

fn dequantize_legacy_q_block(dtype: GgufTensorType, src: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        GgufTensorType::Q4_0 => {
            let mut qs = [0u8; 16];
            copy_bytes(&mut qs, src, 2, 18);
            let blk = BlockQ4_0 {
                d: le_u16_at(src, 0),
                qs,
            };
            blk.dequantize_into(out_array_mut::<32>(out)?);
        }
        GgufTensorType::Q4_1 => {
            let mut qs = [0u8; 16];
            copy_bytes(&mut qs, src, 4, 20);
            let blk = BlockQ4_1 {
                d: le_u16_at(src, 0),
                m: le_u16_at(src, 2),
                qs,
            };
            blk.dequantize_into(out_array_mut::<32>(out)?);
        }
        GgufTensorType::Q5_0 => {
            let mut qh = [0u8; 4];
            let mut qs = [0u8; 16];
            copy_bytes(&mut qh, src, 2, 6);
            copy_bytes(&mut qs, src, 6, 22);
            let blk = BlockQ5_0 {
                d: le_u16_at(src, 0),
                qh,
                qs,
            };
            blk.dequantize_into(out_array_mut::<32>(out)?);
        }
        GgufTensorType::Q5_1 => {
            let mut qh = [0u8; 4];
            let mut qs = [0u8; 16];
            copy_bytes(&mut qh, src, 4, 8);
            copy_bytes(&mut qs, src, 8, 24);
            let blk = BlockQ5_1 {
                d: le_u16_at(src, 0),
                m: le_u16_at(src, 2),
                qh,
                qs,
            };
            blk.dequantize_into(out_array_mut::<32>(out)?);
        }
        GgufTensorType::Q8_0 => {
            if let Some(chunk) = src.first_chunk::<{ crate::repack_gguf::BLOCK_Q8_0_BYTES }>() {
                crate::repack_gguf::decode_q8_0_block(chunk)
                    .dequantize_into(out_array_mut::<32>(out)?);
            }
        }
        GgufTensorType::Q8_1 => {
            let mut qs = [0i8; 32];
            if let Some(sub) = src.get(4..36) {
                for (dst, &s) in qs.iter_mut().zip(sub.iter()) {
                    *dst = s.cast_signed();
                }
            }
            let blk = BlockQ8_1 {
                d: le_u16_at(src, 0),
                s: le_u16_at(src, 2),
                qs,
            };
            blk.dequantize_into(out_array_mut::<32>(out)?);
        }
        _ => {}
    }
    Ok(())
}

fn dequantize_kquant_block(dtype: GgufTensorType, src: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        GgufTensorType::Q2K => {
            let mut blk = BlockQ2_K::zeroed();
            copy_bytes(&mut blk.scales, src, 0, 16);
            copy_bytes(&mut blk.qs, src, 16, 80);
            blk.d = le_u16_at(src, 80);
            blk.dmin = le_u16_at(src, 82);
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Q3K => {
            let mut blk = BlockQ3_K::zeroed();
            copy_bytes(&mut blk.hmask, src, 0, 32);
            copy_bytes(&mut blk.qs, src, 32, 96);
            copy_bytes(&mut blk.scales, src, 96, 108);
            blk.d = le_u16_at(src, 108);
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Q4K => {
            if let Some(chunk) = src.first_chunk::<{ crate::k_quants::BLOCK_Q4_K_BYTES }>() {
                crate::q8_act::decode_q4_k_block(chunk).dequantize_into(out_array_mut::<256>(out)?);
            }
        }
        GgufTensorType::Q5K => {
            let mut blk = BlockQ5_K::zeroed();
            blk.d = le_u16_at(src, 0);
            blk.dmin = le_u16_at(src, 2);
            copy_bytes(&mut blk.scales, src, 4, 16);
            copy_bytes(&mut blk.qh, src, 16, 48);
            copy_bytes(&mut blk.qs, src, 48, 176);
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Q6K => {
            if let Some(chunk) = src.first_chunk::<{ crate::k_quants::BLOCK_Q6_K_BYTES }>() {
                crate::repack_gguf::decode_q6_k_block(chunk)
                    .dequantize_into(out_array_mut::<256>(out)?);
            }
        }
        GgufTensorType::Q8K => {
            let d = f32::from_le_bytes([b_at(src, 0), b_at(src, 1), b_at(src, 2), b_at(src, 3)]);
            for j in 0..256 {
                set_f32(out, j, d * f32::from(b_at(src, 4 + j).cast_signed()));
            }
        }
        _ => {}
    }
    Ok(())
}

fn dequantize_iq_tq_block(dtype: GgufTensorType, src: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        GgufTensorType::Iq2Xxs => {
            let d = le_u16_at(src, 0);
            let mut qs = [0u16; 32];
            for (idx, slot) in qs.iter_mut().enumerate() {
                *slot = le_u16_at(src, 2 + idx * 2);
            }
            let blk = BlockIQ2_XXS { d, qs };
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Iq2Xs => {
            let d = le_u16_at(src, 0);
            let mut qs = [0u16; 32];
            for (idx, slot) in qs.iter_mut().enumerate() {
                *slot = le_u16_at(src, 2 + idx * 2);
            }
            let mut scales = [0u8; 8];
            copy_bytes(&mut scales, src, 66, 74);
            let blk = BlockIQ2_XS { d, qs, scales };
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Iq2S => {
            let d = le_u16_at(src, 0);
            let mut qs = [0u8; 64];
            let mut qh = [0u8; 8];
            let mut scales = [0u8; 8];
            copy_bytes(&mut qs, src, 2, 66);
            copy_bytes(&mut qh, src, 66, 74);
            copy_bytes(&mut scales, src, 74, 82);
            let blk = BlockIQ2_S { d, qs, qh, scales };
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Iq3Xxs => {
            let d = le_u16_at(src, 0);
            let mut qs = [0u8; 96];
            copy_bytes(&mut qs, src, 2, 98);
            let blk = BlockIQ3_XXS { d, qs };
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Iq3S => {
            let d = le_u16_at(src, 0);
            let mut qs = [0u8; 64];
            let mut qh = [0u8; 8];
            let mut signs = [0u8; 32];
            let mut scales = [0u8; 4];
            copy_bytes(&mut qs, src, 2, 66);
            copy_bytes(&mut qh, src, 66, 74);
            copy_bytes(&mut signs, src, 74, 106);
            copy_bytes(&mut scales, src, 106, 110);
            let blk = BlockIQ3_S {
                d,
                qs,
                qh,
                signs,
                scales,
            };
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Iq1S => {
            let d = le_u16_at(src, 0);
            let mut qs = [0u8; 32];
            let mut qh = [0u16; 8];
            copy_bytes(&mut qs, src, 2, 34);
            for (idx, slot) in qh.iter_mut().enumerate() {
                *slot = le_u16_at(src, 34 + idx * 2);
            }
            let blk = BlockIQ1_S { d, qs, qh };
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Iq1M => {
            let mut qs = [0u8; 32];
            let mut qh = [0u8; 16];
            let mut scales = [0u8; 8];
            copy_bytes(&mut qs, src, 0, 32);
            copy_bytes(&mut qh, src, 32, 48);
            copy_bytes(&mut scales, src, 48, 56);
            let blk = BlockIQ1_M { qs, qh, scales };
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Iq4Nl
        | GgufTensorType::Iq4Xs
        | GgufTensorType::Tq1_0
        | GgufTensorType::Tq2_0 => dequantize_iq4_tq_block(dtype, src, out)?,
        _ => {}
    }
    Ok(())
}

fn dequantize_iq4_tq_block(dtype: GgufTensorType, src: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        GgufTensorType::Iq4Nl => {
            if let Some(chunk) = src.first_chunk::<{ crate::iq4_nl::BLOCK_IQ4_NL_BYTES }>() {
                crate::q8_act::decode_iq4_nl_block(chunk)
                    .dequantize_into(out_array_mut::<32>(out)?);
            }
        }
        GgufTensorType::Iq4Xs => {
            let d = le_u16_at(src, 0);
            let scales_h = le_u16_at(src, 2);
            let mut scales_l = [0u8; 4];
            let mut qs = [0u8; 128];
            copy_bytes(&mut scales_l, src, 4, 8);
            copy_bytes(&mut qs, src, 8, 136);
            let blk = BlockIQ4_XS {
                d,
                scales_h,
                scales_l,
                qs,
            };
            blk.dequantize_into(out_array_mut::<256>(out)?);
        }
        GgufTensorType::Tq1_0 => {
            let d = f16_bits_to_f32(le_u16_at(src, 52));
            let pow3: [u8; 6] = [1, 3, 9, 27, 81, 243];
            let mut out_idx = 0;
            for n in 0..5 {
                let p3 = b_at(&pow3, n);
                for m in 0..32 {
                    let q = b_at(src, m).wrapping_mul(p3);
                    let xi = ((u16::from(q) * 3) >> 8).cast_signed();
                    set_f32(out, out_idx, f32::from(xi - 1) * d);
                    out_idx += 1;
                }
            }
            for n in 0..5 {
                let p3 = b_at(&pow3, n);
                for m in 0..16 {
                    let q = b_at(src, 32 + m).wrapping_mul(p3);
                    let xi = ((u16::from(q) * 3) >> 8).cast_signed();
                    set_f32(out, out_idx, f32::from(xi - 1) * d);
                    out_idx += 1;
                }
            }
            for n in 0..4 {
                let p3 = b_at(&pow3, n);
                for j in 0..4 {
                    let q = b_at(src, 48 + j).wrapping_mul(p3);
                    let xi = ((u16::from(q) * 3) >> 8).cast_signed();
                    set_f32(out, out_idx, f32::from(xi - 1) * d);
                    out_idx += 1;
                }
            }
        }
        GgufTensorType::Tq2_0 => {
            let d = f16_bits_to_f32(le_u16_at(src, 64));
            let mut out_idx = 0;
            for j in (0..64).step_by(32) {
                for l in 0..4 {
                    for m in 0..32 {
                        let q = ((b_at(src, j + m) >> (l * 2)) & 3).cast_signed();
                        set_f32(out, out_idx, f32::from(q - 1) * d);
                        out_idx += 1;
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Dequantize a row of GGUF blocks into contiguous floats.
///
/// # Errors
/// Returns [`Error::Tensor`] if lengths are not aligned or smaller than expected.
pub fn dequantize_gguf_row(dtype: GgufTensorType, src: &[u8], out: &mut [f32]) -> Result<()> {
    let (block_elems, _, block_bytes) = dtype.block_traits();
    if !out.len().is_multiple_of(block_elems) {
        return Err(Error::Tensor(format!(
            "Output length {} not multiple of block size {block_elems} for {dtype:?}",
            out.len()
        )));
    }
    let n_blocks = out
        .len()
        .checked_div(block_elems)
        .ok_or_else(|| Error::Tensor("division overflow".to_owned()))?;
    let expected_bytes = n_blocks
        .checked_mul(block_bytes)
        .ok_or_else(|| Error::Tensor("overflow".to_owned()))?;
    if src.len() < expected_bytes {
        return Err(Error::Tensor(format!(
            "Source bytes {} < expected {expected_bytes} for {dtype:?}",
            src.len()
        )));
    }
    for b in 0..n_blocks {
        let b_src = src
            .get(b * block_bytes..(b + 1) * block_bytes)
            .ok_or_else(|| Error::Tensor("block source slice out of bounds".to_owned()))?;
        let b_out = out
            .get_mut(b * block_elems..(b + 1) * block_elems)
            .ok_or_else(|| Error::Tensor("block output slice out of bounds".to_owned()))?;
        dequantize_block(dtype, b_src, b_out)?;
    }
    Ok(())
}

/// Compute the inner product of a row of GGUF quantized weights with activation vector `x_f32`.
///
/// # Errors
/// Returns [`Error::Tensor`] if lengths are not aligned or smaller than expected.
pub fn vec_dot_gguf(dtype: GgufTensorType, weight_bytes: &[u8], x_f32: &[f32]) -> Result<f32> {
    let (block_elems, _, block_bytes) = dtype.block_traits();
    if !x_f32.len().is_multiple_of(block_elems) {
        return Err(Error::Tensor(format!(
            "Activation length {} not multiple of block size {block_elems} for {dtype:?}",
            x_f32.len()
        )));
    }
    let n_blocks = x_f32
        .len()
        .checked_div(block_elems)
        .ok_or_else(|| Error::Tensor("division overflow".to_owned()))?;
    let expected_bytes = n_blocks
        .checked_mul(block_bytes)
        .ok_or_else(|| Error::Tensor("overflow".to_owned()))?;
    if weight_bytes.len() < expected_bytes {
        return Err(Error::Tensor(format!(
            "Weight bytes {} < expected {expected_bytes} for {dtype:?}",
            weight_bytes.len()
        )));
    }
    let mut dot = 0.0f32;
    let mut buf = [0.0f32; 256];
    for b in 0..n_blocks {
        let b_weights = weight_bytes
            .get(b * block_bytes..(b + 1) * block_bytes)
            .ok_or_else(|| Error::Tensor("weight block slice out of bounds".to_owned()))?;
        let b_x = x_f32
            .get(b * block_elems..(b + 1) * block_elems)
            .ok_or_else(|| Error::Tensor("activation block slice out of bounds".to_owned()))?;
        let out_slice = buf
            .get_mut(..block_elems)
            .ok_or_else(|| Error::Tensor("buffer slice out of bounds".to_owned()))?;
        dequantize_block(dtype, b_weights, out_slice)?;
        for (&w, &x) in out_slice.iter().zip(b_x.iter()) {
            dot += w * x;
        }
    }
    Ok(dot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l174_a2_gguf_f64_and_i64_ieee754_dequantization() -> Result<()> {
        let mut out = [0.0_f32; 1];

        dequantize_block(GgufTensorType::F64, &(1.0e-12_f64).to_le_bytes(), &mut out)?;
        assert_eq!(out[0].to_bits(), (1.0e-12_f32).to_bits());

        dequantize_block(GgufTensorType::F64, &(1.0e25_f64).to_le_bytes(), &mut out)?;
        assert_eq!(out[0].to_bits(), (1.0e25_f32).to_bits());

        dequantize_block(GgufTensorType::F64, &f64::INFINITY.to_le_bytes(), &mut out)?;
        assert!(out[0].is_infinite() && out[0].is_sign_positive());

        dequantize_block(
            GgufTensorType::F64,
            &f64::NEG_INFINITY.to_le_bytes(),
            &mut out,
        )?;
        assert!(out[0].is_infinite() && out[0].is_sign_negative());

        dequantize_block(GgufTensorType::F64, &f64::NAN.to_le_bytes(), &mut out)?;
        assert!(out[0].is_nan());

        dequantize_block(
            GgufTensorType::F64,
            &f64::from(f32::from_bits(1)).to_le_bytes(),
            &mut out,
        )?;
        assert_eq!(out[0].to_bits(), 1_u32);

        dequantize_block(GgufTensorType::I64, &i64::MIN.to_le_bytes(), &mut out)?;
        assert_eq!(out[0].to_bits(), (-2.0_f32.powi(63)).to_bits());

        Ok(())
    }
}

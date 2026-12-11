//! Dequantization kernels and utilities for converting quantized bundle and GGUF rows to `f32` (`L180.B`).

mod affine;
mod row;
#[cfg(test)]
mod tests;

use core::mem::size_of;
use std::borrow::Cow;

use affine::{dequant_affine_arm, dequant_affine8_arm, dequant_awq_arm, dequant_gptq_arm};
use flm_common::{BundleView, DType, Error, QuantScheme, Result};
use flm_safetensors::GgufTensorType;
pub use row::{dequant, dequant_affine_row, dequant_into, dequant_row_bf16, dequant_row_f16};

use crate::format::BYTES_PER_U32;

pub(super) const F32_SCALE_BYTES: usize = size_of::<f32>();
pub(super) const BF16_SCALE_BYTES: usize = size_of::<u16>();
const MXFP4_WEIGHTS_PER_U32_SHIFT: u32 = 3;
const MXFP4_WEIGHTS_PER_GROUP_SHIFT: u32 = 5;
const FP8_WEIGHTS_PER_U32_SHIFT: u32 = 2;

pub(super) fn cast_slice_cow<T: bytemuck::Pod>(bytes: &[u8]) -> Result<Cow<'_, [T]>> {
    let elem_size = size_of::<T>();
    if elem_size > 0 && !bytes.len().is_multiple_of(elem_size) {
        return Err(Error::Quant(format!(
            "Byte slice length {} is not a multiple of element size {elem_size}",
            bytes.len()
        )));
    }
    match bytemuck::try_cast_slice::<u8, T>(bytes) {
        Ok(borrowed) => Ok(Cow::Borrowed(borrowed)),
        Err(bytemuck::PodCastError::TargetAlignmentGreaterAndInputNotAligned) => {
            let Some(num_elements) = bytes.len().checked_div(elem_size) else {
                return Err(Error::Quant(
                    "Cannot cast to zero-sized type in cast_slice_cow".to_owned(),
                ));
            };
            let mut vec = vec![T::zeroed(); num_elements];
            let dst_bytes = bytemuck::cast_slice_mut::<T, u8>(&mut vec);
            dst_bytes.copy_from_slice(bytes);
            Ok(Cow::Owned(vec))
        }
        Err(err) => Err(Error::Quant(format!("Failed to cast slice: {err}"))),
    }
}

pub(super) fn slice_row<'a, T>(
    slice: &'a [T],
    row: usize,
    row_len: usize,
    name: &str,
) -> Result<&'a [T]> {
    if row_len == 0 {
        return Err(Error::Quant(format!("Row length cannot be zero in {name}")));
    }
    let start = row.checked_mul(row_len).ok_or_else(|| {
        Error::Quant(format!("Row {row} offset calculation overflowed in {name}"))
    })?;
    let end = start
        .checked_add(row_len)
        .ok_or_else(|| Error::Quant(format!("Row {row} end calculation overflowed in {name}")))?;
    slice.get(start..end).ok_or_else(|| {
        Error::Quant(format!(
            "Row {row} out of bounds in {name} (len {}, requested range {start}..{end})",
            slice.len()
        ))
    })
}

fn dequant_plain_row(
    bundle: &BundleView<'_>,
    dtype: DType,
    row: usize,
    in_features: usize,
    out_row: &mut [f32],
) -> Result<()> {
    let w_bytes = bundle
        .parts
        .first()
        .ok_or_else(|| Error::Quant("Missing weight part in Plain bundle".to_owned()))?;
    let elem_size = dtype.size_bytes();
    let row_bytes = in_features
        .checked_mul(elem_size)
        .ok_or_else(|| Error::Quant("Row bytes overflow in Plain dequant".to_owned()))?;
    let row_slice = slice_row(w_bytes, row, row_bytes, "Plain weight bytes")?;

    match dtype {
        DType::BF16 => crate::convert::bf16_bytes_to_f32_slice(row_slice, out_row),
        DType::F16 => crate::convert::f16_bytes_to_f32_slice(row_slice, out_row),
        DType::F32 => {
            let f32_slice = cast_slice_cow::<f32>(row_slice)?;
            out_row.copy_from_slice(&f32_slice);
            Ok(())
        }
        other => Err(Error::Quant(format!(
            "Unsupported plain float dtype {other:?}"
        ))),
    }
}

fn dequant_mxfp4_arm(
    bundle: &BundleView<'_>,
    row: usize,
    in_features: usize,
    out_row: &mut [f32],
) -> Result<()> {
    if !in_features.is_multiple_of(crate::mxfp4_fp8::MXFP4_GROUP_SIZE) {
        return Err(Error::Quant(format!(
            "dequant_mxfp4_arm: in_features ({in_features}) must be a multiple of {}",
            crate::mxfp4_fp8::MXFP4_GROUP_SIZE
        )));
    }
    let words_per_row = in_features >> MXFP4_WEIGHTS_PER_U32_SHIFT;
    let groups_per_row = in_features >> MXFP4_WEIGHTS_PER_GROUP_SHIFT;
    let all_w = bundle
        .parts
        .first()
        .copied()
        .ok_or_else(|| Error::Quant("dequant_mxfp4_arm: missing weight part".to_owned()))?;
    let all_s = bundle
        .parts
        .get(1)
        .copied()
        .ok_or_else(|| Error::Quant("dequant_mxfp4_arm: missing scales part".to_owned()))?;
    let w_row_bytes = words_per_row.saturating_mul(BYTES_PER_U32);
    let w_bytes = slice_row(all_w, row, w_row_bytes, "mxfp4 w_q")?;
    let s_bytes = slice_row(all_s, row, groups_per_row, "mxfp4 scales")?;
    let row_wq = cast_slice_cow::<u32>(w_bytes)?;
    crate::mxfp4_fp8::dequant_mxfp4(&row_wq, s_bytes, 1, in_features, out_row)
}

fn dequant_fp8_arm(
    bundle: &BundleView<'_>,
    block_size: usize,
    row: usize,
    in_features: usize,
    out_row: &mut [f32],
) -> Result<()> {
    if block_size == 0
        || !block_size.is_multiple_of(BYTES_PER_U32)
        || !in_features.is_multiple_of(BYTES_PER_U32)
    {
        return Err(Error::Quant(format!(
            "dequant_fp8_arm: invalid block_size ({block_size}) or in_features ({in_features})"
        )));
    }
    let words_per_row = in_features >> FP8_WEIGHTS_PER_U32_SHIFT;
    let blocks_per_row = in_features.div_ceil(block_size);
    let all_w = bundle
        .parts
        .first()
        .copied()
        .ok_or_else(|| Error::Quant("dequant_fp8_arm: missing weight part".to_owned()))?;
    let all_s = bundle
        .parts
        .get(1)
        .copied()
        .ok_or_else(|| Error::Quant("dequant_fp8_arm: missing scales part".to_owned()))?;
    let w_row_bytes = words_per_row.saturating_mul(BYTES_PER_U32);
    let s_row_bytes = blocks_per_row.saturating_mul(F32_SCALE_BYTES);
    let w_bytes = slice_row(all_w, row, w_row_bytes, "fp8 w_q")?;
    let s_bytes = slice_row(all_s, row, s_row_bytes, "fp8 scales")?;
    let row_wq = cast_slice_cow::<u32>(w_bytes)?;
    let row_scales = cast_slice_cow::<f32>(s_bytes)?;
    crate::mxfp4_fp8::dequant_fp8_e4m3(&row_wq, &row_scales, 1, in_features, block_size, out_row)
}

fn dequant_gguf_bundle_arm(
    bundle: &BundleView<'_>,
    dtype: GgufTensorType,
    row: usize,
    in_features: usize,
    out_row: &mut [f32],
) -> Result<()> {
    let raw_all = bundle
        .parts
        .first()
        .copied()
        .ok_or_else(|| Error::Quant(format!("Missing raw block part in {dtype:?} bundle")))?;
    let row_bytes = dtype
        .byte_len_for_numel(in_features)
        .map_err(|e| Error::Quant(format!("{dtype:?} row byte sizing failed: {e}")))?;
    let row_slice = slice_row(raw_all, row, row_bytes, "GGUF block row")?;
    dequant_gguf_tensor(dtype, row_slice, out_row)
}

/// Dequantize a single row from a [`BundleView`] with an explicit scale/bias [`DType`] (`F16`, `BF16`, or `F32`).
///
/// # Errors
/// Returns [`Error::Quant`] if bundle parts are missing, undersized, or invalid for the scheme/scale dtype.
pub fn dequant_row_with_scale_dtype(
    bundle: &BundleView<'_>,
    scale_dtype: DType,
    row: usize,
    out_row: &mut [f32],
) -> Result<()> {
    dequant_row_inner(bundle, Some(scale_dtype), row, out_row)
}

/// Dequantize a single row from a [`BundleView`] into an output float slice according to its [`QuantScheme`].
///
/// For 16-bit (`F16` vs `BF16`) scales on `Affine4Bit`, `Affine8Bit`, or `Awq4`, prefer
/// [`dequant_row_with_scale_dtype`] so the 2-byte scale format is never guessed.
///
/// # Errors
/// Returns [`Error::Quant`] if bundle parts are missing, undersized, ambiguous, or invalid for the scheme.
pub fn dequant_row(bundle: &BundleView<'_>, row: usize, out_row: &mut [f32]) -> Result<()> {
    dequant_row_inner(bundle, None, row, out_row)
}

fn dequant_row_inner(
    bundle: &BundleView<'_>,
    scale_dtype_hint: Option<DType>,
    row: usize,
    out_row: &mut [f32],
) -> Result<()> {
    let in_features = out_row.len();
    if in_features == 0 {
        return Ok(());
    }

    match &bundle.scheme {
        QuantScheme::Plain { dtype } => {
            dequant_plain_row(bundle, *dtype, row, in_features, out_row)
        }
        QuantScheme::Affine4Bit { group_size } => dequant_affine_arm(
            bundle,
            scale_dtype_hint,
            *group_size,
            row,
            in_features,
            out_row,
        ),
        QuantScheme::Affine8Bit { group_size } => dequant_affine8_arm(
            bundle,
            scale_dtype_hint,
            *group_size,
            row,
            in_features,
            out_row,
        ),
        QuantScheme::Mxfp4 => dequant_mxfp4_arm(bundle, row, in_features, out_row),
        QuantScheme::Fp8E4m3 { block_size } => {
            dequant_fp8_arm(bundle, *block_size, row, in_features, out_row)
        }
        QuantScheme::Awq4 { group_size } => dequant_awq_arm(
            bundle,
            scale_dtype_hint,
            *group_size,
            row,
            in_features,
            out_row,
        ),
        QuantScheme::Gptq4 {
            group_size,
            act_order,
        } => dequant_gptq_arm(
            bundle,
            scale_dtype_hint,
            *group_size,
            *act_order,
            row,
            in_features,
            out_row,
        ),
        QuantScheme::Q4K => {
            dequant_gguf_bundle_arm(bundle, GgufTensorType::Q4K, row, in_features, out_row)
        }
        QuantScheme::Iq4Nl => {
            dequant_gguf_bundle_arm(bundle, GgufTensorType::Iq4Nl, row, in_features, out_row)
        }
        QuantScheme::Q6K => {
            dequant_gguf_bundle_arm(bundle, GgufTensorType::Q6K, row, in_features, out_row)
        }
        QuantScheme::Q5K => {
            dequant_gguf_bundle_arm(bundle, GgufTensorType::Q5K, row, in_features, out_row)
        }
        QuantScheme::Q3K => {
            dequant_gguf_bundle_arm(bundle, GgufTensorType::Q3K, row, in_features, out_row)
        }
        QuantScheme::Q2K => {
            dequant_gguf_bundle_arm(bundle, GgufTensorType::Q2K, row, in_features, out_row)
        }
        QuantScheme::Iq4Xs => {
            dequant_gguf_bundle_arm(bundle, GgufTensorType::Iq4Xs, row, in_features, out_row)
        }
    }
}

/// Dequantize a contiguous raw GGUF tensor slice into `out_f32` (`L144.A.2`).
///
/// # Errors
/// Returns [`Error`] if `raw_bytes` or `out_f32` dimensions do not match `dtype` block sizing.
pub fn dequant_gguf_tensor(
    dtype: GgufTensorType,
    raw_bytes: &[u8],
    out_f32: &mut [f32],
) -> Result<()> {
    crate::gguf_blocks::dequantize_gguf_row(dtype, raw_bytes, out_f32)
}

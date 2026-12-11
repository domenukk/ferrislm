//! Bundle-level `Affine4`, `GPTQ4`, `AWQ4`, and `Affine8` dequantization arms (`L180.B`).

use flm_common::{BundleView, DType, Error, Result};

use super::{
    BF16_SCALE_BYTES, F32_SCALE_BYTES, cast_slice_cow,
    row::{dequant_affine_row, dequant_row_generic},
    slice_row,
};
use crate::{
    convert::{bf16_bits_to_f32, f16_bits_to_f32},
    format::{NIBBLES_PER_U32, num_groups, packed_row_words},
};

struct AffineRowCtx<'a> {
    w_row: &'a [u32],
    s_bytes: &'a [u8],
    b_bytes: &'a [u8],
    row: usize,
    in_features: usize,
    gs: usize,
    groups_per_row: usize,
}

fn dequant_affine_with_u16(
    ctx: &AffineRowCtx<'_>,
    out_row: &mut [f32],
    to_f32: fn(u16) -> f32,
    label: &str,
) -> Result<()> {
    let scales_u16 = cast_slice_cow::<u16>(ctx.s_bytes)?;
    let biases_u16 = cast_slice_cow::<u16>(ctx.b_bytes)?;
    let s_row = slice_row(&scales_u16, ctx.row, ctx.groups_per_row, label)?;
    let b_row = slice_row(&biases_u16, ctx.row, ctx.groups_per_row, label)?;
    dequant_row_generic(
        ctx.w_row,
        s_row,
        b_row,
        ctx.in_features,
        ctx.gs,
        out_row,
        to_f32,
    );
    Ok(())
}

fn dequant_affine_f32(ctx: &AffineRowCtx<'_>, out_row: &mut [f32]) -> Result<()> {
    let scales_f32 = cast_slice_cow::<f32>(ctx.s_bytes)?;
    let biases_f32 = cast_slice_cow::<f32>(ctx.b_bytes)?;
    let s_row = slice_row(&scales_f32, ctx.row, ctx.groups_per_row, "f32 scales")?;
    let b_row = slice_row(&biases_f32, ctx.row, ctx.groups_per_row, "f32 biases")?;
    dequant_affine_row(ctx.w_row, s_row, b_row, ctx.in_features, ctx.gs, out_row);
    Ok(())
}

pub(super) fn resolve_4bit_scale_dtype(
    scale_dtype_hint: Option<DType>,
    s_len: usize,
    b_len: usize,
    (num_rows, groups_per_row): (usize, usize),
    scheme_label: &str,
) -> Result<DType> {
    let total_groups = num_rows.saturating_mul(groups_per_row);
    let expected_f32_bytes = total_groups.saturating_mul(F32_SCALE_BYTES);
    let expected_half_bytes = total_groups.saturating_mul(BF16_SCALE_BYTES);
    match scale_dtype_hint {
        Some(DType::F32) => {
            if s_len != expected_f32_bytes || b_len != expected_f32_bytes {
                return Err(Error::Quant(format!(
                    "{scheme_label} F32 scale/bias byte length mismatch: got ({s_len}, {b_len}), expected {expected_f32_bytes}"
                )));
            }
            Ok(DType::F32)
        }
        Some(dtype @ (DType::BF16 | DType::F16)) => {
            if s_len != expected_half_bytes || b_len != expected_half_bytes {
                return Err(Error::Quant(format!(
                    "{scheme_label} {dtype:?} scale/bias byte length mismatch: got ({s_len}, {b_len}), expected {expected_half_bytes}"
                )));
            }
            Ok(dtype)
        }
        Some(other) => Err(Error::Quant(format!(
            "Unsupported scale dtype {other:?} for {scheme_label} bundle"
        ))),
        None => {
            if s_len == expected_f32_bytes && b_len == expected_f32_bytes {
                Ok(DType::F32)
            } else if s_len == expected_half_bytes && b_len == expected_half_bytes {
                Err(Error::Quant(format!(
                    "Ambiguous 16-bit scale/bias dtype (F16 vs BF16) in {scheme_label} BundleView; call dequant_row_with_scale_dtype with explicit DType::F16 or DType::BF16"
                )))
            } else {
                Err(Error::Quant(format!(
                    "Invalid {scheme_label} scales/biases byte lengths ({s_len}, {b_len}) for {num_rows}x{groups_per_row} groups (expected {expected_f32_bytes} for f32 or {expected_half_bytes} for f16/bf16)"
                )))
            }
        }
    }
}

pub(super) fn dequant_affine_arm(
    bundle: &BundleView<'_>,
    scale_dtype_hint: Option<DType>,
    group_size: usize,
    row: usize,
    in_features: usize,
    out_row: &mut [f32],
) -> Result<()> {
    let w_bytes = bundle
        .parts
        .first()
        .copied()
        .ok_or_else(|| Error::Quant("Expected weight part in affine bundle".to_owned()))?;
    let s_bytes = bundle
        .parts
        .get(1)
        .copied()
        .ok_or_else(|| Error::Quant("Expected scales part in affine bundle".to_owned()))?;
    let b_bytes = bundle
        .parts
        .get(2)
        .copied()
        .ok_or_else(|| Error::Quant("Expected biases part in affine bundle".to_owned()))?;

    let words_per_row = packed_row_words(in_features);
    if words_per_row == 0 {
        return Err(Error::Quant("words_per_row cannot be zero".to_owned()));
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|err| Error::Quant(err.to_string()))?;

    let w_words = cast_slice_cow::<u32>(w_bytes)?;
    if !w_words.len().is_multiple_of(words_per_row) {
        return Err(Error::Quant(format!(
            "Invalid affine4 weight word count {} for words_per_row {words_per_row}",
            w_words.len()
        )));
    }
    let num_rows = w_words.len().div_euclid(words_per_row);
    let w_row = slice_row(&w_words, row, words_per_row, "packed weights")?;
    let resolved = resolve_4bit_scale_dtype(
        scale_dtype_hint,
        s_bytes.len(),
        b_bytes.len(),
        (num_rows, groups_per_row),
        "affine4",
    )?;

    let ctx = AffineRowCtx {
        w_row,
        s_bytes,
        b_bytes,
        row,
        in_features,
        gs: group_size,
        groups_per_row,
    };

    match resolved {
        DType::F32 => dequant_affine_f32(&ctx, out_row),
        DType::BF16 => dequant_affine_with_u16(&ctx, out_row, bf16_bits_to_f32, "bf16 sb"),
        DType::F16 => dequant_affine_with_u16(&ctx, out_row, f16_bits_to_f32, "f16 sb"),
        other => Err(Error::Quant(format!(
            "Unsupported scale dtype {other:?} for affine4 bundle"
        ))),
    }
}

fn dequant_gptq_act_order_loop(
    w_row: &[u32],
    g_idx: &[u32],
    in_features: usize,
    groups_per_row: usize,
    scale_at: impl Fn(usize) -> Result<f32>,
    bias_at: impl Fn(usize) -> Result<f32>,
    out_row: &mut [f32],
) -> Result<()> {
    for (i, out_val) in out_row.iter_mut().enumerate().take(in_features) {
        let raw_g = *g_idx
            .get(i)
            .ok_or_else(|| Error::Quant("GPTQ g_idx index out of bounds".to_owned()))?;
        let g = usize::try_from(raw_g)
            .map_err(|err| Error::Quant(format!("Invalid GPTQ g_idx value {raw_g}: {err}")))?;
        if g >= groups_per_row {
            return Err(Error::Quant(format!(
                "GPTQ g_idx[{i}] = {g} exceeds groups_per_row {groups_per_row}"
            )));
        }
        let scale = scale_at(g)?;
        let bias = bias_at(g)?;
        let word_idx = i.div_euclid(NIBBLES_PER_U32);
        let nibble_idx = i.rem_euclid(NIBBLES_PER_U32);
        let word = *w_row
            .get(word_idx)
            .ok_or_else(|| Error::Quant("GPTQ packed word index out of bounds".to_owned()))?;
        let nibble = crate::format::unpack_nibble(word, nibble_idx);
        *out_val = scale * f32::from(nibble) + bias;
    }
    Ok(())
}

pub(super) fn dequant_gptq_arm(
    bundle: &BundleView<'_>,
    scale_dtype_hint: Option<DType>,
    group_size: usize,
    act_order: bool,
    row: usize,
    in_features: usize,
    out_row: &mut [f32],
) -> Result<()> {
    if !act_order {
        return dequant_affine_arm(
            bundle,
            scale_dtype_hint,
            group_size,
            row,
            in_features,
            out_row,
        );
    }
    let w_bytes = bundle
        .parts
        .first()
        .copied()
        .ok_or_else(|| Error::Quant("Expected weight part for GPTQ".to_owned()))?;
    let s_bytes = bundle
        .parts
        .get(1)
        .copied()
        .ok_or_else(|| Error::Quant("Expected scales part for GPTQ".to_owned()))?;
    let b_bytes = bundle
        .parts
        .get(2)
        .copied()
        .ok_or_else(|| Error::Quant("Expected biases part for GPTQ".to_owned()))?;
    let g_idx_bytes = bundle
        .parts
        .get(3)
        .copied()
        .ok_or_else(|| Error::Quant("Expected g_idx part for GPTQ act_order".to_owned()))?;

    let words_per_row = packed_row_words(in_features);
    if words_per_row == 0 {
        return Err(Error::Quant("words_per_row cannot be zero".to_owned()));
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|err| Error::Quant(err.to_string()))?;

    let w_words = cast_slice_cow::<u32>(w_bytes)?;
    if !w_words.len().is_multiple_of(words_per_row) {
        return Err(Error::Quant(format!(
            "Invalid GPTQ4 weight word count {} for words_per_row {words_per_row}",
            w_words.len()
        )));
    }
    let num_rows = w_words.len().div_euclid(words_per_row);
    let w_row = slice_row(&w_words, row, words_per_row, "GPTQ packed weights")?;
    let resolved = resolve_4bit_scale_dtype(
        scale_dtype_hint,
        s_bytes.len(),
        b_bytes.len(),
        (num_rows, groups_per_row),
        "gptq4",
    )?;

    let g_idx = cast_slice_cow::<u32>(g_idx_bytes)?;
    if g_idx.len() < in_features {
        return Err(Error::Quant(format!(
            "GPTQ g_idx length {} is shorter than in_features {in_features}",
            g_idx.len()
        )));
    }

    if resolved == DType::F32 {
        let scales_f32 = cast_slice_cow::<f32>(s_bytes)?;
        let biases_f32 = cast_slice_cow::<f32>(b_bytes)?;
        let s_row = slice_row(&scales_f32, row, groups_per_row, "GPTQ f32 scales")?;
        let b_row = slice_row(&biases_f32, row, groups_per_row, "GPTQ f32 biases")?;
        return dequant_gptq_act_order_loop(
            w_row,
            &g_idx,
            in_features,
            groups_per_row,
            |g| {
                s_row
                    .get(g)
                    .copied()
                    .ok_or_else(|| Error::Quant("GPTQ scale index out of bounds".to_owned()))
            },
            |g| {
                b_row
                    .get(g)
                    .copied()
                    .ok_or_else(|| Error::Quant("GPTQ bias index out of bounds".to_owned()))
            },
            out_row,
        );
    }

    let to_f32: fn(u16) -> f32 = if resolved == DType::BF16 {
        bf16_bits_to_f32
    } else {
        f16_bits_to_f32
    };
    let scales_u16 = cast_slice_cow::<u16>(s_bytes)?;
    let biases_u16 = cast_slice_cow::<u16>(b_bytes)?;
    let s_row = slice_row(&scales_u16, row, groups_per_row, "GPTQ scales")?;
    let b_row = slice_row(&biases_u16, row, groups_per_row, "GPTQ biases")?;
    dequant_gptq_act_order_loop(
        w_row,
        &g_idx,
        in_features,
        groups_per_row,
        |g| {
            s_row
                .get(g)
                .copied()
                .map(to_f32)
                .ok_or_else(|| Error::Quant("GPTQ scale index out of bounds".to_owned()))
        },
        |g| {
            b_row
                .get(g)
                .copied()
                .map(to_f32)
                .ok_or_else(|| Error::Quant("GPTQ bias index out of bounds".to_owned()))
        },
        out_row,
    )
}

pub(super) fn dequant_awq_arm(
    bundle: &BundleView<'_>,
    scale_dtype_hint: Option<DType>,
    group_size: usize,
    row: usize,
    in_features: usize,
    out_row: &mut [f32],
) -> Result<()> {
    dequant_affine_arm(
        bundle,
        scale_dtype_hint,
        group_size,
        row,
        in_features,
        out_row,
    )
}

pub(super) fn dequant_affine8_arm(
    bundle: &BundleView<'_>,
    scale_dtype_hint: Option<DType>,
    group_size: usize,
    row: usize,
    in_features: usize,
    out_row: &mut [f32],
) -> Result<()> {
    let w_bytes = bundle
        .parts
        .first()
        .copied()
        .ok_or_else(|| Error::Quant("Expected weight part in affine8 bundle".to_owned()))?;
    let s_bytes = bundle
        .parts
        .get(1)
        .copied()
        .ok_or_else(|| Error::Quant("Expected scales part in affine8 bundle".to_owned()))?;
    let b_bytes = bundle
        .parts
        .get(2)
        .copied()
        .ok_or_else(|| Error::Quant("Expected biases part in affine8 bundle".to_owned()))?;

    if in_features == 0 || !w_bytes.len().is_multiple_of(in_features) {
        return Err(Error::Quant(format!(
            "Invalid affine8 weight byte length {} for in_features {in_features}",
            w_bytes.len()
        )));
    }
    let num_rows = w_bytes.len().checked_div(in_features).ok_or_else(|| {
        Error::Quant("in_features cannot be zero in dequant_affine8_arm".to_owned())
    })?;

    let groups_per_row =
        num_groups(in_features, group_size).map_err(|err| Error::Quant(err.to_string()))?;
    let w_row = slice_row(w_bytes, row, in_features, "8-bit weights")?;
    let gs = if group_size == 0 { 1 } else { group_size };
    let resolved = resolve_4bit_scale_dtype(
        scale_dtype_hint,
        s_bytes.len(),
        b_bytes.len(),
        (num_rows, groups_per_row),
        "affine8",
    )?;

    match resolved {
        DType::F32 => {
            let s_f32 = cast_slice_cow::<f32>(s_bytes)?;
            let b_f32 = cast_slice_cow::<f32>(b_bytes)?;
            let s_row = slice_row(&s_f32, row, groups_per_row, "scales")?;
            let b_row = slice_row(&b_f32, row, groups_per_row, "biases")?;
            dequant_affine8_groups(w_row, s_row, b_row, gs, out_row, |raw| raw);
        }
        DType::BF16 | DType::F16 => {
            let to_f32: fn(u16) -> f32 = if resolved == DType::BF16 {
                bf16_bits_to_f32
            } else {
                f16_bits_to_f32
            };
            let s_u16 = cast_slice_cow::<u16>(s_bytes)?;
            let b_u16 = cast_slice_cow::<u16>(b_bytes)?;
            let s_row = slice_row(&s_u16, row, groups_per_row, "scales")?;
            let b_row = slice_row(&b_u16, row, groups_per_row, "biases")?;
            dequant_affine8_groups(w_row, s_row, b_row, gs, out_row, to_f32);
        }
        other => {
            return Err(Error::Quant(format!(
                "Unsupported scale dtype {other:?} for affine8 bundle"
            )));
        }
    }
    Ok(())
}

fn dequant_affine8_groups<P: Copy>(
    w_row: &[u8],
    s_row: &[P],
    b_row: &[P],
    gs: usize,
    out_row: &mut [f32],
    to_f32: impl Fn(P) -> f32,
) {
    let groups = out_row
        .chunks_mut(gs)
        .zip(w_row.chunks(gs))
        .zip(s_row.iter().zip(b_row.iter()));
    for ((out_group, w_group), (&s_raw, &b_raw)) in groups {
        let s = to_f32(s_raw);
        let b = to_f32(b_raw);
        for (out_val, &q) in out_group.iter_mut().zip(w_group) {
            *out_val = s * f32::from(q) + b;
        }
    }
}

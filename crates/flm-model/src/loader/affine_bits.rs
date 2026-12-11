//! Native MLX `2`/`3`/`5`/`6`-bit (`AffineSubByteBits`) safetensors loader, MoE expert reader,
//! row-slicing/head-replication helpers, and `WeightMap` shape validation (`Track L201`).

use std::{mem::size_of, ops::Range};

use flm_common::{DType, Error, ExpertId, QuantScheme, Result, TensorDesc};
use flm_quant::{
    Affine8QuantizedMat, AffineBitsQuantizedMat, AffineSubByteBits, affine_bits_words_per_group,
    f32_to_bf16_bits, num_groups, packed_affine_bits_row_words,
};
use flm_safetensors::SafeTensors;

use super::{
    constants::{SUFFIX_BIASES, SUFFIX_SCALES, SUFFIX_WEIGHT},
    tensors::{bytes_to_u32_vec, load_tensor_as_f32},
};
use crate::{
    constants::NIBBLES_PER_U32,
    modules::linear::{QuantLinear, RepackedTiles},
};

const BYTES_PER_U16: usize = 2;
const BYTES_PER_F32: usize = 4;
const AFFINE8_WORDS_DIVISOR: usize = flm_quant::BYTES_PER_U32;
const ERR_AFFINE_BITS_RANGE_OVERFLOW: &str = "AffineBits safetensors byte range length overflow";
const ERR_AFFINE_BITS_SB_DTYPE: &str =
    "AffineBits scales/biases require BF16, F16, or F32 dtype, got";
const ERR_AFFINE_BITS_GROUP_INVALID: &str = "AffineBits invalid group_size";
const ERR_AFFINE_BITS_ROW_OOB: &str = "AffineBits head-block row slice out of bounds";

/// Detects whether `(in_features, out_features, w_words)` matches one of the four arbitrary
/// sub-byte MLX affine bit widths (`2`, `3`, `5`, or `6` bits per weight).
#[must_use]
pub(crate) fn detect_affine_sub_byte_bits(
    in_features: usize,
    out_features: usize,
    w_words: usize,
) -> Option<AffineSubByteBits> {
    if in_features == 0 || out_features == 0 {
        return None;
    }
    AffineSubByteBits::ALL.into_iter().find(|&bits| {
        packed_affine_bits_row_words(in_features, bits)
            .and_then(|row_words| out_features.checked_mul(row_words))
            == Some(w_words)
    })
}

fn read_range_bytes(st: &SafeTensors, range: Range<u64>, name: &str) -> Result<Vec<u8>> {
    let raw_len = usize::try_from(range.end.saturating_sub(range.start)).map_err(|err| {
        Error::Tensor(format!("{ERR_AFFINE_BITS_RANGE_OVERFLOW} ({name}): {err}"))
    })?;
    match st.source().slice_u64(range.clone()) {
        Ok(slice) => Ok(slice.to_vec()),
        Err(slice_err) => {
            tracing::trace!(
                tensor = name,
                error = %slice_err,
                "reading AffineBits tensor range via positional read"
            );
            let mut buf = vec![0u8; raw_len];
            st.source().read_exact_at_u64(range.start, &mut buf)?;
            Ok(buf)
        }
    }
}

fn raw_bytes_to_u16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<BYTES_PER_U16>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect()
}

fn decode_float_bytes_to_bf16_u16(bytes: &[u8], dtype: DType, name: &str) -> Result<Vec<u16>> {
    match dtype {
        DType::BF16 => Ok(raw_bytes_to_u16_vec(bytes)),
        DType::F16 => Ok(bytes
            .as_chunks::<BYTES_PER_U16>()
            .0
            .iter()
            .map(|&pair| f32_to_bf16_bits(half::f16::from_le_bytes(pair).to_f32()))
            .collect()),
        DType::F32 => Ok(bytes
            .as_chunks::<BYTES_PER_F32>()
            .0
            .iter()
            .map(|&quad| f32_to_bf16_bits(f32::from_le_bytes(quad)))
            .collect()),
        other => Err(Error::Tensor(format!(
            "{ERR_AFFINE_BITS_SB_DTYPE} {other:?} for '{name}'"
        ))),
    }
}

/// Decodes raw `(scales, biases)` byte payloads preserving exact `BF16` (`scales_are_bf16 = true`)
/// or `F16` (`scales_are_bf16 = false`) `u16` bit patterns without `BF16 -> F16` rounding.
fn decode_sb_pair_u16(
    (s_bytes, s_dtype, s_name): (&[u8], DType, &str),
    (b_bytes, b_dtype, b_name): (&[u8], DType, &str),
) -> Result<(Vec<u16>, Vec<u16>, bool)> {
    match (s_dtype, b_dtype) {
        (DType::BF16, DType::BF16) => Ok((
            raw_bytes_to_u16_vec(s_bytes),
            raw_bytes_to_u16_vec(b_bytes),
            true,
        )),
        (DType::F16, DType::F16) => Ok((
            raw_bytes_to_u16_vec(s_bytes),
            raw_bytes_to_u16_vec(b_bytes),
            false,
        )),
        (DType::F32 | DType::BF16 | DType::F16, DType::F32 | DType::BF16 | DType::F16) => Ok((
            decode_float_bytes_to_bf16_u16(s_bytes, s_dtype, s_name)?,
            decode_float_bytes_to_bf16_u16(b_bytes, b_dtype, b_name)?,
            true,
        )),
        (other_s, other_b) => Err(Error::Tensor(format!(
            "{ERR_AFFINE_BITS_SB_DTYPE} ({other_s:?}, {other_b:?}) for '{s_name}' / '{b_name}'"
        ))),
    }
}

fn build_affine_bits_mat(
    w_name: &str,
    bits: AffineSubByteBits,
    w_q: Vec<u32>,
    (scales_f16, biases_f16, scales_are_bf16): (Vec<u16>, Vec<u16>, bool),
    (in_features, out_features, fallback_group_size): (usize, usize, usize),
) -> Result<AffineBitsQuantizedMat> {
    let groups_per_row = scales_f16.len().div_euclid(out_features);
    let src_group_size = if groups_per_row > 0 && in_features.is_multiple_of(groups_per_row) {
        in_features.div_euclid(groups_per_row)
    } else {
        fallback_group_size
    };
    if affine_bits_words_per_group(src_group_size, bits).is_none() {
        return Err(Error::Tensor(format!(
            "{ERR_AFFINE_BITS_GROUP_INVALID} {src_group_size} for {}-bit tensor '{w_name}'",
            bits.bits()
        )));
    }
    let row_groups = num_groups(in_features, src_group_size)?;
    let expected_groups = out_features.saturating_mul(row_groups);
    if scales_f16.len() != expected_groups || biases_f16.len() != expected_groups {
        return Err(Error::Tensor(format!(
            "AffineBits ({}-bit) scales/biases length mismatch for '{w_name}': expected {expected_groups}, got {} / {}",
            bits.bits(),
            scales_f16.len(),
            biases_f16.len()
        )));
    }
    Ok(AffineBitsQuantizedMat {
        bits,
        out_features,
        in_features,
        group_size: src_group_size,
        w_q,
        scales_f16,
        biases_f16,
        scales_are_bf16,
    })
}

/// Attempts to load a 2D native MLX `2`/`3`/`5`/`6`-bit affine projection from `st`.
///
/// Returns `Ok(None)` when the tensor is not `DType::U32`, lacks `.scales`/`.biases`, or its word
/// length does not match any [`AffineSubByteBits`] encoding.
///
/// # Errors
/// Returns [`Error::Tensor`] if the tensor matches an `AffineSubByteBits` word layout but has
/// invalid scale/bias dtypes, group size, or element counts.
pub(crate) fn try_load_affine_bits_mat(
    st: &SafeTensors,
    (w_name, s_name, b_name): (&str, &str, &str),
    (in_features, out_features, group_size): (usize, usize, usize),
) -> Result<Option<AffineBitsQuantizedMat>> {
    let (Some(w_desc), Some(s_desc), Some(b_desc)) =
        (st.desc(w_name), st.desc(s_name), st.desc(b_name))
    else {
        return Ok(None);
    };
    if w_desc.dtype != DType::U32 || out_features == 0 || in_features == 0 {
        return Ok(None);
    }
    let w_words = w_desc.byte_size().div_euclid(size_of::<u32>());
    let Some(bits) = detect_affine_sub_byte_bits(in_features, out_features, w_words) else {
        return Ok(None);
    };
    let w_bytes = st.tensor_bytes(w_name)?;
    let s_bytes = st.tensor_bytes(s_name)?;
    let b_bytes = st.tensor_bytes(b_name)?;
    let w_q = bytes_to_u32_vec(&w_bytes);
    let sb = decode_sb_pair_u16(
        (&s_bytes, s_desc.dtype, s_name),
        (&b_bytes, b_desc.dtype, b_name),
    )?;
    build_affine_bits_mat(
        w_name,
        bits,
        w_q,
        sb,
        (in_features, out_features, group_size),
    )
    .map(Some)
}

/// Attempts to load a 2D native MLX `2`/`3`/`5`/`6`-bit [`QuantLinear`] without re-quantization.
pub(crate) fn try_load_affine_bits_quant_linear(
    st: &SafeTensors,
    (w_name, s_name, b_name): (&str, &str, &str),
    (in_features, out_features, group_size): (usize, usize, usize),
) -> Result<Option<QuantLinear>> {
    Ok(try_load_affine_bits_mat(
        st,
        (w_name, s_name, b_name),
        (in_features, out_features, group_size),
    )?
    .map(|mat| QuantLinear::from_repacked_tiles(RepackedTiles::AffineBits(mat))))
}

/// Attempts to load one expert slice (`expert_id`) of a 3D stacked `switch_mlp` tensor stored in
/// native MLX `2`/`3`/`5`/`6`-bit `AffineBits` layout without re-quantizing to 4-bit.
pub(crate) fn try_load_affine_bits_stacked_expert(
    st: &SafeTensors,
    (w_name, s_name, b_name): (&str, &str, &str),
    expert_id: ExpertId,
    (in_features, out_features, group_size): (usize, usize, usize),
) -> Result<Option<QuantLinear>> {
    let (Some(w_desc), Some(s_desc), Some(b_desc)) =
        (st.desc(w_name), st.desc(s_name), st.desc(b_name))
    else {
        return Ok(None);
    };
    if w_desc.dtype != DType::U32 || out_features == 0 || in_features == 0 {
        return Ok(None);
    }
    let w_range = st.row_range_u64(w_name, expert_id)?;
    let w_byte_len = usize::try_from(w_range.end.saturating_sub(w_range.start)).map_err(|err| {
        Error::Tensor(format!(
            "{ERR_AFFINE_BITS_RANGE_OVERFLOW} ({w_name}): {err}"
        ))
    })?;
    let w_words = w_byte_len.div_euclid(size_of::<u32>());
    let Some(bits) = detect_affine_sub_byte_bits(in_features, out_features, w_words) else {
        return Ok(None);
    };
    let s_range = st.row_range_u64(s_name, expert_id)?;
    let b_range = st.row_range_u64(b_name, expert_id)?;
    let w_bytes = read_range_bytes(st, w_range, w_name)?;
    let s_bytes = read_range_bytes(st, s_range, s_name)?;
    let b_bytes = read_range_bytes(st, b_range, b_name)?;
    let w_q = bytes_to_u32_vec(&w_bytes);
    let sb = decode_sb_pair_u16(
        (&s_bytes, s_desc.dtype, s_name),
        (&b_bytes, b_desc.dtype, b_name),
    )?;
    let mat = build_affine_bits_mat(
        w_name,
        bits,
        w_q,
        sb,
        (in_features, out_features, group_size),
    )?;
    Ok(Some(QuantLinear::from_repacked_tiles(
        RepackedTiles::AffineBits(mat),
    )))
}

/// Attempts to dequantize a quantized `MoE` router (`mlp.gate` or `mlp.shared_expert_gate`) stored
/// in MLX `2`/`3`/`5`/`6`-bit `AffineBits` layout into `f32`.
pub(crate) fn try_dequant_affine_bits_router(
    st: &SafeTensors,
    base_name: &str,
    (rows, hidden, fallback_group_size): (usize, usize, usize),
) -> Result<Option<Vec<f32>>> {
    let w_name = format!("{base_name}{SUFFIX_WEIGHT}");
    let s_name = format!("{base_name}{SUFFIX_SCALES}");
    let b_name = format!("{base_name}{SUFFIX_BIASES}");
    let Some(mat) = try_load_affine_bits_mat(
        st,
        (&w_name, &s_name, &b_name),
        (hidden, rows, fallback_group_size),
    )?
    else {
        return Ok(None);
    };
    mat.dequant().map(Some)
}

fn try_load_affine8_mat(
    st: &SafeTensors,
    (w_name, s_name, b_name): (&str, &str, &str),
    (in_features, out_features, group_size): (usize, usize, usize),
) -> Result<Option<Affine8QuantizedMat>> {
    let Some(w_desc) = st.desc(w_name) else {
        return Ok(None);
    };
    if w_desc.dtype != DType::U32
        || st.desc(s_name).is_none()
        || st.desc(b_name).is_none()
        || out_features == 0
        || in_features == 0
    {
        return Ok(None);
    }
    let w_words = w_desc.byte_size().div_euclid(size_of::<u32>());
    let expected_8bit = out_features.saturating_mul(in_features.div_ceil(AFFINE8_WORDS_DIVISOR));
    let expected_4bit = out_features.saturating_mul(in_features.div_ceil(NIBBLES_PER_U32));
    if w_words != expected_8bit || w_words == expected_4bit {
        return Ok(None);
    }
    let w_bytes = st.tensor_bytes(w_name)?;
    let w_q = bytes_to_u32_vec(&w_bytes);
    let scales = load_tensor_as_f32(st, s_name)?;
    let biases = load_tensor_as_f32(st, b_name)?;
    let groups_per_row = scales.len().div_euclid(out_features);
    let src_group_size = if groups_per_row > 0 {
        in_features.div_ceil(groups_per_row)
    } else {
        group_size
    };
    let expected_groups = out_features.saturating_mul(in_features.div_ceil(src_group_size.max(1)));
    if scales.len() != expected_groups || biases.len() != expected_groups {
        return Err(Error::Tensor(format!(
            "Affine8 scales/biases length mismatch for '{w_name}': expected {expected_groups}, got {} / {}",
            scales.len(),
            biases.len()
        )));
    }
    let scales_f16 = scales
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    let biases_f16 = biases
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    Ok(Some(Affine8QuantizedMat {
        w_q,
        scales,
        biases,
        scales_f16,
        biases_f16,
        out_features,
        in_features,
        group_size: src_group_size,
    }))
}

/// Contiguous head-block selection `(start_row, heads, rows_per_head, repeats)` for row slicing.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowBlockSel {
    /// First row index in the source matrix.
    pub(crate) start_row: usize,
    /// Number of consecutive head blocks to copy.
    pub(crate) heads: usize,
    /// Rows occupied by each head block.
    pub(crate) rows_per_head: usize,
    /// Replication factor per head block (`>= 1`).
    pub(crate) repeats: usize,
}

impl RowBlockSel {
    #[must_use]
    const fn output_rows(self) -> usize {
        self.heads
            .saturating_mul(self.rows_per_head)
            .saturating_mul(self.repeats)
    }
}

fn copy_replicated_rows<T: Copy>(
    flat: &[T],
    row_stride: usize,
    sel: RowBlockSel,
    out: &mut Vec<T>,
) -> Result<()> {
    if row_stride == 0 || sel.rows_per_head == 0 {
        return Ok(());
    }
    let block_elems = sel.rows_per_head.saturating_mul(row_stride);
    for head in 0..sel.heads {
        let head_start = sel
            .start_row
            .saturating_add(head.saturating_mul(sel.rows_per_head));
        let elem_start = head_start.saturating_mul(row_stride);
        let elem_end = elem_start.saturating_add(block_elems);
        let src = flat.get(elem_start..elem_end).ok_or_else(|| {
            Error::Tensor(format!(
                "{ERR_AFFINE_BITS_ROW_OOB}: [{elem_start}..{elem_end}] exceeds len {}",
                flat.len()
            ))
        })?;
        for _copy in 0..sel.repeats {
            out.extend_from_slice(src);
        }
    }
    Ok(())
}

fn slice_affine_bits_blocks(mat: &AffineBitsQuantizedMat, sel: RowBlockSel) -> Result<QuantLinear> {
    let out_rows = sel.output_rows();
    let wpr = packed_affine_bits_row_words(mat.in_features, mat.bits).ok_or_else(|| {
        Error::Tensor(format!(
            "AffineBits ({}-bit) invalid in_features {}",
            mat.bits.bits(),
            mat.in_features
        ))
    })?;
    let gpr = num_groups(mat.in_features, mat.group_size)?;
    let mut w_q = Vec::with_capacity(out_rows.saturating_mul(wpr));
    let mut scales_f16 = Vec::with_capacity(out_rows.saturating_mul(gpr));
    let mut biases_f16 = Vec::with_capacity(out_rows.saturating_mul(gpr));
    copy_replicated_rows(&mat.w_q, wpr, sel, &mut w_q)?;
    copy_replicated_rows(&mat.scales_f16, gpr, sel, &mut scales_f16)?;
    copy_replicated_rows(&mat.biases_f16, gpr, sel, &mut biases_f16)?;
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::AffineBits(
        AffineBitsQuantizedMat {
            bits: mat.bits,
            out_features: out_rows,
            in_features: mat.in_features,
            group_size: mat.group_size,
            w_q,
            scales_f16,
            biases_f16,
            scales_are_bf16: mat.scales_are_bf16,
        },
    )))
}

fn slice_affine8_blocks(mat: &Affine8QuantizedMat, sel: RowBlockSel) -> Result<QuantLinear> {
    let out_rows = sel.output_rows();
    let wpr = mat.in_features.div_ceil(AFFINE8_WORDS_DIVISOR);
    let gpr = mat.in_features.div_ceil(mat.group_size.max(1));
    let mut w_q = Vec::with_capacity(out_rows.saturating_mul(wpr));
    let mut scales = Vec::with_capacity(out_rows.saturating_mul(gpr));
    let mut biases = Vec::with_capacity(out_rows.saturating_mul(gpr));
    let mut scales_f16 = Vec::with_capacity(out_rows.saturating_mul(gpr));
    let mut biases_f16 = Vec::with_capacity(out_rows.saturating_mul(gpr));
    copy_replicated_rows(&mat.w_q, wpr, sel, &mut w_q)?;
    copy_replicated_rows(&mat.scales, gpr, sel, &mut scales)?;
    copy_replicated_rows(&mat.biases, gpr, sel, &mut biases)?;
    copy_replicated_rows(&mat.scales_f16, gpr, sel, &mut scales_f16)?;
    copy_replicated_rows(&mat.biases_f16, gpr, sel, &mut biases_f16)?;
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(
        Affine8QuantizedMat {
            w_q,
            scales,
            biases,
            scales_f16,
            biases_f16,
            out_features: out_rows,
            in_features: mat.in_features,
            group_size: mat.group_size,
        },
    )))
}

/// Attempts to load a fused KDA tensor (`in_proj_qkv` or `in_proj_a`) stored in native `AffineBits`
/// (`2`/`3`/`5`/`6`-bit) or `Affine8` and slice/replicate each requested [`RowBlockSel`] without
/// dequantization.
pub(crate) fn try_load_native_row_sliced_projs<const N: usize>(
    st: &SafeTensors,
    prefix: &str,
    (in_features, total_rows, quant_gs): (usize, usize, usize),
    selections: [RowBlockSel; N],
) -> Result<Option<[QuantLinear; N]>> {
    let w_name = format!("{prefix}{SUFFIX_WEIGHT}");
    let s_name = format!("{prefix}{SUFFIX_SCALES}");
    let b_name = format!("{prefix}{SUFFIX_BIASES}");
    if let Some(mat) = try_load_affine_bits_mat(
        st,
        (&w_name, &s_name, &b_name),
        (in_features, total_rows, quant_gs),
    )? {
        let mut out = Vec::with_capacity(N);
        for sel in selections {
            out.push(slice_affine_bits_blocks(&mat, sel)?);
        }
        let arr: [QuantLinear; N] = out.try_into().map_err(|vec: Vec<QuantLinear>| {
            Error::Tensor(format!(
                "AffineBits row slice count mismatch: expected {N}, got {}",
                vec.len()
            ))
        })?;
        return Ok(Some(arr));
    }
    if let Some(mat) = try_load_affine8_mat(
        st,
        (&w_name, &s_name, &b_name),
        (in_features, total_rows, quant_gs),
    )? {
        let mut out = Vec::with_capacity(N);
        for sel in selections {
            out.push(slice_affine8_blocks(&mat, sel)?);
        }
        let arr: [QuantLinear; N] = out.try_into().map_err(|vec: Vec<QuantLinear>| {
            Error::Tensor(format!(
                "Affine8 row slice count mismatch: expected {N}, got {}",
                vec.len()
            ))
        })?;
        return Ok(Some(arr));
    }
    Ok(None)
}

/// Attempts to load and deinterleave a gated `q_proj` (`[q_0, gate_0, q_1, gate_1, ...]`) stored
/// in native `AffineBits` (`2`/`3`/`5`/`6`-bit) or `Affine8` without dequantizing.
pub(crate) fn try_load_native_deinterleaved_gate(
    st: &SafeTensors,
    prefix: &str,
    (in_features, num_heads, head_dim, quant_gs): (usize, usize, usize, usize),
) -> Result<Option<QuantLinear>> {
    const GATE_INTERLEAVE: usize = 2;
    let total_rows = num_heads
        .saturating_mul(head_dim)
        .saturating_mul(GATE_INTERLEAVE);
    let w_name = format!("{prefix}{SUFFIX_WEIGHT}");
    let s_name = format!("{prefix}{SUFFIX_SCALES}");
    let b_name = format!("{prefix}{SUFFIX_BIASES}");
    if let Some(mat) = try_load_affine_bits_mat(
        st,
        (&w_name, &s_name, &b_name),
        (in_features, total_rows, quant_gs),
    )? {
        let linear = QuantLinear::from_repacked_tiles(RepackedTiles::AffineBits(mat));
        return linear.deinterleave_heads_2(num_heads, head_dim).map(Some);
    }
    if let Some(mat) = try_load_affine8_mat(
        st,
        (&w_name, &s_name, &b_name),
        (in_features, total_rows, quant_gs),
    )? {
        let linear = QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(mat));
        return linear.deinterleave_heads_2(num_heads, head_dim).map(Some);
    }
    Ok(None)
}

/// Validates whether a `DType::U32` checkpoint tensor shape (`2D` `[out, w_cols]` or `3D` stacked
/// `[experts, out, w_cols]`) matches an MLX `2`/`3`/`5`/`6`-bit `AffineBits` weight tensor with
/// companion `.scales` and `.biases`.
#[must_use]
pub(crate) fn is_mlx_affine_bits_weight_shape(
    exp_dtype: DType,
    exp_shape: &[usize],
    desc: &TensorDesc,
    quant: &QuantScheme,
    has_scales_and_biases: bool,
) -> bool {
    if exp_dtype != DType::U32 || desc.dtype != DType::U32 || !has_scales_and_biases {
        return false;
    }
    let actual_shape = desc.shape.as_slice();
    let (Some((&d_last, d_prefix)), Some((&e_last, e_prefix))) =
        (actual_shape.split_last(), exp_shape.split_last())
    else {
        return false;
    };
    if d_prefix != e_prefix || d_prefix.is_empty() || e_last == 0 {
        return false;
    }
    let elems_per_expected_word = if matches!(*quant, QuantScheme::Affine8Bit { .. }) {
        AFFINE8_WORDS_DIVISOR
    } else {
        NIBBLES_PER_U32
    };
    let Some(in_features) = e_last.checked_mul(elems_per_expected_word) else {
        return false;
    };
    AffineSubByteBits::ALL
        .into_iter()
        .any(|bits| packed_affine_bits_row_words(in_features, bits) == Some(d_last))
}

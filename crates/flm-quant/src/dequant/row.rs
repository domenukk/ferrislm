//! Row and 2D matrix 4-bit affine dequantization (`f32`, `bf16`, and `f16` scales/biases, `L180.B`).

use flm_common::{Error, Result};

use crate::{
    convert::{bf16_bits_to_f32, f16_bits_to_f32},
    format::{NIBBLES_PER_U32, num_groups, packed_row_words, unpack_u32_nibbles_f32},
};

#[inline]
fn dequant_group_core(w_group: &[u32], scale: f32, bias: f32, out_group: &mut [f32]) {
    let group_len = out_group.len();
    let scale_v = wide::f32x8::splat(scale);
    let bias_v = wide::f32x8::splat(bias);
    let (chunks8, rem8) = out_group.as_chunks_mut::<8>();
    for (dst8, &w) in chunks8.iter_mut().zip(w_group) {
        let nibbles = flm_simd::unpack_word_f32x8(w);
        *dst8 = (scale_v * nibbles + bias_v).to_array();
    }

    if !rem8.is_empty() {
        let word_idx = group_len
            .saturating_sub(rem8.len())
            .div_euclid(NIBBLES_PER_U32);
        if let Some(&w) = w_group.get(word_idx) {
            let nibbles = unpack_u32_nibbles_f32(w);
            for (dst, &src) in rem8.iter_mut().zip(&nibbles) {
                *dst = scale * src + bias;
            }
        }
    }
}

#[inline]
pub(super) fn dequant_row_generic<P: Copy>(
    w_q_row: &[u32],
    scales_row: &[P],
    biases_row: &[P],
    in_features: usize,
    group_size: usize,
    out_row: &mut [f32],
    to_f32: impl Fn(P) -> f32,
) {
    if in_features == 0 || group_size == 0 {
        return;
    }
    let expected_groups = match num_groups(in_features, group_size) {
        Ok(g) => g,
        Err(err) => {
            tracing::error!("Invalid group size in dequant_row_generic: {err}");
            return;
        }
    };
    let expected_words = packed_row_words(in_features);
    debug_assert!(out_row.len() >= in_features);
    debug_assert!(w_q_row.len() >= expected_words);
    debug_assert!(scales_row.len() >= expected_groups);
    debug_assert!(biases_row.len() >= expected_groups);

    if !group_size.is_multiple_of(NIBBLES_PER_U32) {
        for (i, dst) in out_row.iter_mut().enumerate().take(in_features) {
            let g = i.div_euclid(group_size);
            let word_idx = i.div_euclid(NIBBLES_PER_U32);
            let nib_idx = i.rem_euclid(NIBBLES_PER_U32);
            if let (Some(&w), Some(&s), Some(&b)) =
                (w_q_row.get(word_idx), scales_row.get(g), biases_row.get(g))
            {
                let nib = crate::format::unpack_nibble(w, nib_idx);
                *dst = to_f32(s) * f32::from(nib) + to_f32(b);
            }
        }
        return;
    }

    let words_per_group = group_size.div_ceil(NIBBLES_PER_U32);
    let full_groups = in_features.div_euclid(group_size);
    let full_elems = full_groups * group_size;
    let full_words = full_groups * words_per_group;

    if let (Some(out_full), Some(w_full), Some(s_full), Some(b_full)) = (
        out_row.get_mut(..full_elems),
        w_q_row.get(..full_words),
        scales_row.get(..full_groups),
        biases_row.get(..full_groups),
    ) {
        let mut out_chunks4 = out_full.chunks_exact_mut(group_size * 4);
        let mut w_chunks4 = w_full.chunks_exact(words_per_group * 4);
        let (s_chunks4, s_rem4) = s_full.as_chunks::<4>();
        let (b_chunks4, b_rem4) = b_full.as_chunks::<4>();

        for (((og4, wg4), sc4), bc4) in out_chunks4
            .by_ref()
            .zip(w_chunks4.by_ref())
            .zip(s_chunks4)
            .zip(b_chunks4)
        {
            for (((og, wg), &s), &b) in og4
                .chunks_exact_mut(group_size)
                .zip(wg4.chunks_exact(words_per_group))
                .zip(sc4)
                .zip(bc4)
            {
                dequant_group_core(wg, to_f32(s), to_f32(b), og);
            }
        }

        for (((out_g, w_g), &s), &b) in out_chunks4
            .into_remainder()
            .chunks_exact_mut(group_size)
            .zip(w_chunks4.remainder().chunks_exact(words_per_group))
            .zip(s_rem4)
            .zip(b_rem4)
        {
            dequant_group_core(w_g, to_f32(s), to_f32(b), out_g);
        }
    }

    for g in full_groups..expected_groups {
        let group_elem_start = g * group_size;
        let group_elem_end = (group_elem_start + group_size).min(in_features);
        if group_elem_start >= in_features {
            break;
        }
        let group_word_start = g * words_per_group;
        let group_words_count = (group_elem_end - group_elem_start).div_ceil(NIBBLES_PER_U32);
        let group_word_end = (group_word_start + group_words_count).min(w_q_row.len());

        if let (Some(out_group), Some(w_group), Some(&s), Some(&b)) = (
            out_row.get_mut(group_elem_start..group_elem_end),
            w_q_row.get(group_word_start..group_word_end),
            scales_row.get(g),
            biases_row.get(g),
        ) {
            dequant_group_core(w_group, to_f32(s), to_f32(b), out_group);
        }
    }
}

/// Dequantize a single row of packed 4-bit weights with standard affine scaling:
/// `weight[i] = scale[g] * nibble[i] + bias[g]`, where `g = i / group_size`.
pub fn dequant_affine_row(
    w_q_row: &[u32],
    scales_row: &[f32],
    biases_row: &[f32],
    in_features: usize,
    group_size: usize,
    out_row: &mut [f32],
) {
    dequant_row_generic(
        w_q_row,
        scales_row,
        biases_row,
        in_features,
        group_size,
        out_row,
        |x| x,
    );
}

/// Dequantize a single row directly from raw bfloat16 scales and biases bytes.
pub fn dequant_row_bf16(
    w_q_row: &[u32],
    scales_bf16_row: &[u16],
    biases_bf16_row: &[u16],
    in_features: usize,
    group_size: usize,
    out_row: &mut [f32],
) {
    dequant_row_generic(
        w_q_row,
        scales_bf16_row,
        biases_bf16_row,
        in_features,
        group_size,
        out_row,
        bf16_bits_to_f32,
    );
}

/// Dequantize a single row directly from raw IEEE-754 float16 scales and biases bytes.
pub fn dequant_row_f16(
    w_q_row: &[u32],
    scales_f16_row: &[u16],
    biases_f16_row: &[u16],
    in_features: usize,
    group_size: usize,
    out_row: &mut [f32],
) {
    dequant_row_generic(
        w_q_row,
        scales_f16_row,
        biases_f16_row,
        in_features,
        group_size,
        out_row,
        f16_bits_to_f32,
    );
}

/// Dequantize a 2D matrix of packed 4-bit weights into a preallocated `out` slice.
///
/// # Errors
/// Returns `Error::Quant` if any buffer is undersized.
pub fn dequant_into(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    out: &mut [f32],
) -> Result<()> {
    let total_elements = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::Quant("Matrix element count overflows usize".to_owned()))?;
    if out.len() < total_elements {
        return Err(Error::Quant(format!(
            "Output buffer length {} is smaller than required {total_elements}",
            out.len()
        )));
    }

    let words_per_row = packed_row_words(in_features);
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let required_words = out_features * words_per_row;
    let required_scales = out_features * groups_per_row;

    let Some(w_active) = w_q.get(..required_words) else {
        return Err(Error::Quant(format!(
            "Packed weights length {} is smaller than required {required_words}",
            w_q.len()
        )));
    };
    let (Some(s_active), Some(b_active)) =
        (scales.get(..required_scales), biases.get(..required_scales))
    else {
        return Err(Error::Quant(format!(
            "Scales length {} or biases length {} is smaller than required {required_scales}",
            scales.len(),
            biases.len()
        )));
    };
    let Some(out_active) = out.get_mut(..total_elements) else {
        return Err(Error::Quant("Output buffer slice out of bounds".to_owned()));
    };

    let mut w_chunks4 = w_active.chunks_exact(words_per_row * 4);
    let mut s_chunks4 = s_active.chunks_exact(groups_per_row * 4);
    let mut b_chunks4 = b_active.chunks_exact(groups_per_row * 4);
    let mut out_chunks4 = out_active.chunks_exact_mut(in_features * 4);

    for (((w4, s4), b4), out4) in w_chunks4
        .by_ref()
        .zip(s_chunks4.by_ref())
        .zip(b_chunks4.by_ref())
        .zip(out_chunks4.by_ref())
    {
        for (((w_row, s_row), b_row), out_row) in w4
            .chunks_exact(words_per_row)
            .zip(s4.chunks_exact(groups_per_row))
            .zip(b4.chunks_exact(groups_per_row))
            .zip(out4.chunks_exact_mut(in_features))
        {
            dequant_affine_row(w_row, s_row, b_row, in_features, group_size, out_row);
        }
    }

    for (((w_row, s_row), b_row), out_row) in w_chunks4
        .remainder()
        .chunks_exact(words_per_row)
        .zip(s_chunks4.remainder().chunks_exact(groups_per_row))
        .zip(b_chunks4.remainder().chunks_exact(groups_per_row))
        .zip(out_chunks4.into_remainder().chunks_exact_mut(in_features))
    {
        dequant_affine_row(w_row, s_row, b_row, in_features, group_size, out_row);
    }

    Ok(())
}

/// Dequantize a 2D matrix of packed 4-bit weights into a new `Vec<f32>`.
///
/// # Errors
/// Returns `Error::Quant` if dimension or buffer lengths are invalid.
pub fn dequant(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> Result<Vec<f32>> {
    let total_elements = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::Quant("Matrix dimensions overflow usize".to_owned()))?;
    let mut out = vec![0.0f32; total_elements];
    dequant_into(
        w_q,
        scales,
        biases,
        out_features,
        in_features,
        group_size,
        &mut out,
    )?;
    Ok(out)
}

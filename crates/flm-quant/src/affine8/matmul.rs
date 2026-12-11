//! Parallel SIMD `Affine8` matrix-vector (`qmv_affine8`, `qmv_affine8_f16`) and batched
//! matrix-matrix (`qmm_affine8`) multiplication kernels.

use flm_common::{Error, Result};

use super::Affine8Param;
use crate::{
    format::{BYTES_PER_U32, num_groups, packed_affine8_row_words, unpack_u32_bytes_f32},
    shape::{MAX_STACK_GROUPS, QuantizedShape, compute_x_group_sums},
};

const AFFINE8_UNROLL8_WORDS: usize = 8;
const AFFINE8_UNROLL8_ELEMS: usize = AFFINE8_UNROLL8_WORDS * BYTES_PER_U32;
const AFFINE8_PAIR_WORDS: usize = 2;
const AFFINE8_PAIR_ELEMS: usize = AFFINE8_PAIR_WORDS * BYTES_PER_U32;
const AFFINE8_QMM_TOK_TILE: usize = 4;
const AFFINE8_QMM_ROW_TILE: usize = 16;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_AFFINE8_ROWS: usize = 64;
#[cfg(not(target_arch = "wasm32"))]
const AFFINE8_PARALLEL_CHUNKS_PER_THREAD: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const AFFINE8_PARALLEL_ROW_ALIGN: usize = 16;

#[derive(Clone, Copy)]
struct Affine8MatView<'a, P> {
    w_q: &'a [u32],
    scales: &'a [P],
    biases: &'a [P],
    shape: QuantizedShape,
    words_per_row: usize,
    groups_per_row: usize,
}

#[derive(Clone, Copy)]
struct Affine8BatchInput<'a> {
    x: &'a [f32],
    all_group_sums: &'a [f32],
    num_tokens: usize,
}

#[inline]
fn unpack_u32_bytes_f32x4(word: u32) -> wide::f32x4 {
    let [b0, b1, b2, b3] = word.to_le_bytes();
    wide::f32x4::new([f32::from(b0), f32::from(b1), f32::from(b2), f32::from(b3)])
}

#[inline]
fn unpack_u32_pair_f32x8(w0: u32, w1: u32) -> wide::f32x8 {
    let [a0, a1, a2, a3] = w0.to_le_bytes();
    let [b0, b1, b2, b3] = w1.to_le_bytes();
    wide::f32x8::new([
        f32::from(a0),
        f32::from(a1),
        f32::from(a2),
        f32::from(a3),
        f32::from(b0),
        f32::from(b1),
        f32::from(b2),
        f32::from(b3),
    ])
}

#[inline]
fn dot_affine8_group_words(group_words: &[u32], x_group: &[f32]) -> f32 {
    if x_group.len() == group_words.len().saturating_mul(BYTES_PER_U32) {
        let mut acc0 = wide::f32x8::ZERO;
        let mut acc1 = wide::f32x8::ZERO;
        let mut acc2 = wide::f32x8::ZERO;
        let mut acc3 = wide::f32x8::ZERO;
        let (w_chunks8, w_rem8) = group_words.as_chunks::<AFFINE8_UNROLL8_WORDS>();
        let (x_chunks32, x_rem32) = x_group.as_chunks::<AFFINE8_UNROLL8_ELEMS>();
        for (&[w0, w1, w2, w3, w4, w5, w6, w7], x32) in w_chunks8.iter().zip(x_chunks32.iter()) {
            let [x0, x1, x2, x3]: [[f32; AFFINE8_PAIR_ELEMS]; 4] = bytemuck::cast(*x32);
            acc0 = unpack_u32_pair_f32x8(w0, w1).mul_add(wide::f32x8::new(x0), acc0);
            acc1 = unpack_u32_pair_f32x8(w2, w3).mul_add(wide::f32x8::new(x1), acc1);
            acc2 = unpack_u32_pair_f32x8(w4, w5).mul_add(wide::f32x8::new(x2), acc2);
            acc3 = unpack_u32_pair_f32x8(w6, w7).mul_add(wide::f32x8::new(x3), acc3);
        }
        let (w_chunks2, w_rem2) = w_rem8.as_chunks::<AFFINE8_PAIR_WORDS>();
        let (x_chunks8, x_rem8) = x_rem32.as_chunks::<AFFINE8_PAIR_ELEMS>();
        for (&[w0, w1], &x8) in w_chunks2.iter().zip(x_chunks8.iter()) {
            acc0 = unpack_u32_pair_f32x8(w0, w1).mul_add(wide::f32x8::new(x8), acc0);
        }
        let mut sum = ((acc0 + acc1) + (acc2 + acc3)).reduce_add();
        let (x_rem4, _) = x_rem8.as_chunks::<BYTES_PER_U32>();
        for (&word, &x4) in w_rem2.iter().zip(x_rem4.iter()) {
            sum += (unpack_u32_bytes_f32x4(word) * wide::f32x4::new(x4)).reduce_add();
        }
        return sum;
    }

    let mut acc = wide::f32x4::ZERO;
    let (x_full4, x_tail) = x_group.as_chunks::<BYTES_PER_U32>();
    for (&word, &x4) in group_words.iter().zip(x_full4.iter()) {
        acc = unpack_u32_bytes_f32x4(word).mul_add(wide::f32x4::new(x4), acc);
    }
    let mut sum = acc.reduce_add();
    if !x_tail.is_empty()
        && let Some(&tail_word) = group_words.get(x_full4.len())
    {
        let codes = unpack_u32_bytes_f32(tail_word);
        for (&q_val, &x_val) in codes.iter().zip(x_tail.iter()) {
            sum += q_val * x_val;
        }
    }
    sum
}

#[inline]
fn dot_affine8_group_words_x4(
    group_words: &[u32],
    x_groups: [&[f32]; AFFINE8_QMM_TOK_TILE],
) -> [f32; AFFINE8_QMM_TOK_TILE] {
    let [xg0, xg1, xg2, xg3] = x_groups;
    let exact_len = group_words.len().saturating_mul(BYTES_PER_U32);
    if xg0.len() == exact_len
        && xg1.len() == exact_len
        && xg2.len() == exact_len
        && xg3.len() == exact_len
    {
        let mut acc0 = wide::f32x8::ZERO;
        let mut acc1 = wide::f32x8::ZERO;
        let mut acc2 = wide::f32x8::ZERO;
        let mut acc3 = wide::f32x8::ZERO;
        let (w_pairs, w_rem) = group_words.as_chunks::<AFFINE8_PAIR_WORDS>();
        let (x0_8, x0_rem) = xg0.as_chunks::<AFFINE8_PAIR_ELEMS>();
        let (x1_8, x1_rem) = xg1.as_chunks::<AFFINE8_PAIR_ELEMS>();
        let (x2_8, x2_rem) = xg2.as_chunks::<AFFINE8_PAIR_ELEMS>();
        let (x3_8, x3_rem) = xg3.as_chunks::<AFFINE8_PAIR_ELEMS>();
        for ((((&[w0, w1], &v0), &v1), &v2), &v3) in w_pairs
            .iter()
            .zip(x0_8.iter())
            .zip(x1_8.iter())
            .zip(x2_8.iter())
            .zip(x3_8.iter())
        {
            let qv = unpack_u32_pair_f32x8(w0, w1);
            acc0 = qv.mul_add(wide::f32x8::new(v0), acc0);
            acc1 = qv.mul_add(wide::f32x8::new(v1), acc1);
            acc2 = qv.mul_add(wide::f32x8::new(v2), acc2);
            acc3 = qv.mul_add(wide::f32x8::new(v3), acc3);
        }
        let mut out = [
            acc0.reduce_add(),
            acc1.reduce_add(),
            acc2.reduce_add(),
            acc3.reduce_add(),
        ];
        let (x0_4, _) = x0_rem.as_chunks::<BYTES_PER_U32>();
        let (x1_4, _) = x1_rem.as_chunks::<BYTES_PER_U32>();
        let (x2_4, _) = x2_rem.as_chunks::<BYTES_PER_U32>();
        let (x3_4, _) = x3_rem.as_chunks::<BYTES_PER_U32>();
        for ((((&word, &v0), &v1), &v2), &v3) in w_rem
            .iter()
            .zip(x0_4.iter())
            .zip(x1_4.iter())
            .zip(x2_4.iter())
            .zip(x3_4.iter())
        {
            let q4 = unpack_u32_bytes_f32x4(word);
            out[0] += (q4 * wide::f32x4::new(v0)).reduce_add();
            out[1] += (q4 * wide::f32x4::new(v1)).reduce_add();
            out[2] += (q4 * wide::f32x4::new(v2)).reduce_add();
            out[3] += (q4 * wide::f32x4::new(v3)).reduce_add();
        }
        return out;
    }
    [
        dot_affine8_group_words(group_words, xg0),
        dot_affine8_group_words(group_words, xg1),
        dot_affine8_group_words(group_words, xg2),
        dot_affine8_group_words(group_words, xg3),
    ]
}

fn validate_affine8_mat<'a, P: Affine8Param>(
    w_q: &'a [u32],
    scales: &'a [P],
    biases: &'a [P],
    shape: QuantizedShape,
    fn_name: &str,
) -> Result<Affine8MatView<'a, P>> {
    if shape.group_size == 0 || !shape.group_size.is_multiple_of(BYTES_PER_U32) {
        return Err(Error::Quant(format!(
            "Invalid Affine8 group_size {}: must be a positive multiple of {BYTES_PER_U32}",
            shape.group_size
        )));
    }
    let groups_per_row =
        num_groups(shape.in_features, shape.group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(shape.in_features);
    let req_words = shape
        .out_features
        .checked_mul(words_per_row)
        .ok_or_else(|| Error::Quant(format!("{fn_name}: packed word count overflow")))?;
    let req_groups = shape
        .out_features
        .checked_mul(groups_per_row)
        .ok_or_else(|| Error::Quant(format!("{fn_name}: group count overflow")))?;
    if w_q.len() < req_words || scales.len() < req_groups || biases.len() < req_groups {
        return Err(Error::Quant(format!(
            "{fn_name} weight/scale/bias buffers undersized"
        )));
    }
    Ok(Affine8MatView {
        w_q,
        scales,
        biases,
        shape,
        words_per_row,
        groups_per_row,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn should_parallelize_affine8(
    out_features: usize,
    words_per_row: usize,
    num_tokens: usize,
) -> bool {
    out_features >= MIN_PARALLEL_AFFINE8_ROWS
        && out_features
            .saturating_mul(words_per_row)
            .saturating_mul(num_tokens.max(1))
            >= crate::matmul::MIN_PARALLEL_WORDS
        && flm_common::parallelism::active_parallel_scopes() == 0
        && flm_common::parallelism::CpuThreadPool::global_num_threads() > 1
}

#[cfg(not(target_arch = "wasm32"))]
fn parallel_chunk_rows(out_features: usize) -> usize {
    let threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
    let target_chunks = threads
        .saturating_mul(AFFINE8_PARALLEL_CHUNKS_PER_THREAD)
        .max(1);
    out_features
        .div_ceil(target_chunks)
        .next_multiple_of(AFFINE8_PARALLEL_ROW_ALIGN)
        .max(AFFINE8_PARALLEL_ROW_ALIGN)
}

#[inline]
fn eval_affine8_row<P: Affine8Param>(
    w_row: &[u32],
    s_row: &[P],
    b_row: &[P],
    x: &[f32],
    group_sums_x: &[f32],
    shape: QuantizedShape,
) -> f32 {
    let words_per_group = shape.group_size.div_euclid(BYTES_PER_U32);
    let full_groups = shape.in_features.div_euclid(shape.group_size);
    let mut row_acc = 0.0_f32;
    for ((((w_grp, x_grp), &s_raw), &b_raw), &sum_x) in w_row
        .chunks_exact(words_per_group)
        .zip(x.chunks_exact(shape.group_size))
        .zip(s_row.iter())
        .zip(b_row.iter())
        .zip(group_sums_x.iter())
        .take(full_groups)
    {
        row_acc += s_raw.to_f32() * dot_affine8_group_words(w_grp, x_grp) + b_raw.to_f32() * sum_x;
    }
    let tail_elem_start = full_groups * shape.group_size;
    if tail_elem_start < shape.in_features {
        let tail_word_start = full_groups * words_per_group;
        let tail_words = (shape.in_features - tail_elem_start).div_ceil(BYTES_PER_U32);
        if let (Some(w_grp), Some(x_grp), Some(&s_raw), Some(&b_raw), Some(&sum_x)) = (
            w_row.get(tail_word_start..tail_word_start + tail_words),
            x.get(tail_elem_start..shape.in_features),
            s_row.get(full_groups),
            b_row.get(full_groups),
            group_sums_x.get(full_groups),
        ) {
            row_acc +=
                s_raw.to_f32() * dot_affine8_group_words(w_grp, x_grp) + b_raw.to_f32() * sum_x;
        }
    }
    row_acc
}

#[inline]
fn accumulate_affine8_group_x4<P: Affine8Param>(
    acc: &mut [f32; AFFINE8_QMM_TOK_TILE],
    w_grp: &[u32],
    (scale_raw, bias_raw): (P, P),
    x_groups: [&[f32]; AFFINE8_QMM_TOK_TILE],
    sums: [f32; AFFINE8_QMM_TOK_TILE],
) {
    let scale = scale_raw.to_f32();
    let bias = bias_raw.to_f32();
    let dots = dot_affine8_group_words_x4(w_grp, x_groups);
    for ((dst, &d), &sx) in acc.iter_mut().zip(dots.iter()).zip(sums.iter()) {
        *dst += scale * d + bias * sx;
    }
}

#[inline]
fn eval_affine8_row_x4<P: Affine8Param>(
    w_row: &[u32],
    s_row: &[P],
    b_row: &[P],
    x_rows: [&[f32]; AFFINE8_QMM_TOK_TILE],
    sums_rows: [&[f32]; AFFINE8_QMM_TOK_TILE],
    shape: QuantizedShape,
) -> [f32; AFFINE8_QMM_TOK_TILE] {
    let words_per_group = shape.group_size.div_euclid(BYTES_PER_U32);
    let full_groups = shape.in_features.div_euclid(shape.group_size);
    let mut acc = [0.0_f32; AFFINE8_QMM_TOK_TILE];
    let [x0, x1, x2, x3] = x_rows;
    let [su0, su1, su2, su3] = sums_rows;
    for g in 0..full_groups {
        let elem_start = g * shape.group_size;
        let elem_end = elem_start + shape.group_size;
        let word_start = g * words_per_group;
        if let (Some(w_grp), Some(&s_raw), Some(&b_raw)) = (
            w_row.get(word_start..word_start + words_per_group),
            s_row.get(g),
            b_row.get(g),
        ) && let (Some(xg0), Some(xg1), Some(xg2), Some(xg3)) = (
            x0.get(elem_start..elem_end),
            x1.get(elem_start..elem_end),
            x2.get(elem_start..elem_end),
            x3.get(elem_start..elem_end),
        ) && let (Some(&sx0), Some(&sx1), Some(&sx2), Some(&sx3)) =
            (su0.get(g), su1.get(g), su2.get(g), su3.get(g))
        {
            accumulate_affine8_group_x4(
                &mut acc,
                w_grp,
                (s_raw, b_raw),
                [xg0, xg1, xg2, xg3],
                [sx0, sx1, sx2, sx3],
            );
        }
    }
    let tail_elem_start = full_groups * shape.group_size;
    if tail_elem_start < shape.in_features {
        let tail_word_start = full_groups * words_per_group;
        let tail_words = (shape.in_features - tail_elem_start).div_ceil(BYTES_PER_U32);
        if let (Some(w_grp), Some(&s_raw), Some(&b_raw)) = (
            w_row.get(tail_word_start..tail_word_start + tail_words),
            s_row.get(full_groups),
            b_row.get(full_groups),
        ) && let (Some(xg0), Some(xg1), Some(xg2), Some(xg3)) = (
            x0.get(tail_elem_start..shape.in_features),
            x1.get(tail_elem_start..shape.in_features),
            x2.get(tail_elem_start..shape.in_features),
            x3.get(tail_elem_start..shape.in_features),
        ) && let (Some(&sx0), Some(&sx1), Some(&sx2), Some(&sx3)) = (
            su0.get(full_groups),
            su1.get(full_groups),
            su2.get(full_groups),
            su3.get(full_groups),
        ) {
            accumulate_affine8_group_x4(
                &mut acc,
                w_grp,
                (s_raw, b_raw),
                [xg0, xg1, xg2, xg3],
                [sx0, sx1, sx2, sx3],
            );
        }
    }
    acc
}

fn eval_affine8_rows_slice<P: Affine8Param>(
    mat: &Affine8MatView<'_, P>,
    x: &[f32],
    group_sums_x: &[f32],
    row_offset: usize,
    y_chunk: &mut [f32],
) {
    let wpr = mat.words_per_row;
    let gpr = mat.groups_per_row;
    for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
        let r = row_offset + local_r;
        if let (Some(w_row), Some(s_row), Some(b_row)) = (
            mat.w_q.get(r * wpr..(r + 1) * wpr),
            mat.scales.get(r * gpr..(r + 1) * gpr),
            mat.biases.get(r * gpr..(r + 1) * gpr),
        ) {
            *y_out = eval_affine8_row(w_row, s_row, b_row, x, group_sums_x, mat.shape);
        }
    }
}

fn with_affine8_group_sums<R>(
    x: &[f32],
    in_features: usize,
    group_size: usize,
    groups_per_row: usize,
    f: impl FnOnce(&[f32]) -> R,
) -> R {
    if groups_per_row <= MAX_STACK_GROUPS {
        let mut stack_sums = [0.0_f32; MAX_STACK_GROUPS];
        if let Some(sums) = stack_sums.get_mut(..groups_per_row) {
            compute_x_group_sums(x, in_features, group_size, sums);
            return f(sums);
        }
    }
    crate::matmul::with_qmm_tls_scratch(groups_per_row, 0, |sums, _staged| {
        compute_x_group_sums(x, in_features, group_size, sums);
        f(sums)
    })
}

fn qmv_affine8_generic<P: Affine8Param>(
    w_q: &[u32],
    scales: &[P],
    biases: &[P],
    x: &[f32],
    shape: QuantizedShape,
    y: &mut [f32],
    fn_name: &str,
) -> Result<()> {
    if x.len() != shape.in_features || y.len() != shape.out_features {
        return Err(Error::Quant(format!(
            "{fn_name} dimension mismatch: x.len()={} (expected {}), y.len()={} (expected {})",
            x.len(),
            shape.in_features,
            y.len(),
            shape.out_features
        )));
    }
    let mat = validate_affine8_mat(w_q, scales, biases, shape, fn_name)?;
    if shape.out_features == 0 {
        return Ok(());
    }
    with_affine8_group_sums(
        x,
        shape.in_features,
        shape.group_size,
        mat.groups_per_row,
        |group_sums_x| {
            #[cfg(not(target_arch = "wasm32"))]
            if should_parallelize_affine8(shape.out_features, mat.words_per_row, 1) {
                let chunk_rows = parallel_chunk_rows(shape.out_features);
                if shape.out_features > chunk_rows {
                    flm_common::parallel_scoped::scoped_chunks_mut(
                        y,
                        chunk_rows,
                        |chunk_idx, y_chunk| {
                            let _worker_guard = crate::matmul::enter_matmul_worker();
                            eval_affine8_rows_slice(
                                &mat,
                                x,
                                group_sums_x,
                                chunk_idx * chunk_rows,
                                y_chunk,
                            );
                        },
                    );
                    return;
                }
            }
            eval_affine8_rows_slice(&mat, x, group_sums_x, 0, y);
        },
    );
    Ok(())
}

fn eval_affine8_qmm_tok4<P: Affine8Param>(
    mat: &Affine8MatView<'_, P>,
    x_rows: [&[f32]; AFFINE8_QMM_TOK_TILE],
    s_rows: [&[f32]; AFFINE8_QMM_TOK_TILE],
    tok_base: usize,
    block: &mut flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
) {
    let col_start = block.col_start();
    let cols = block.cols();
    let wpr = mat.words_per_row;
    let gpr = mat.groups_per_row;
    let mut local_base = 0usize;
    while local_base < cols {
        let tile_cols = (cols - local_base).min(AFFINE8_QMM_ROW_TILE);
        let mut tile_buf = [[0.0_f32; AFFINE8_QMM_ROW_TILE]; AFFINE8_QMM_TOK_TILE];
        for offset in 0..tile_cols {
            let r = col_start + local_base + offset;
            if let (Some(w_row), Some(sc_row), Some(bi_row)) = (
                mat.w_q.get(r * wpr..(r + 1) * wpr),
                mat.scales.get(r * gpr..(r + 1) * gpr),
                mat.biases.get(r * gpr..(r + 1) * gpr),
            ) {
                let vals = eval_affine8_row_x4(w_row, sc_row, bi_row, x_rows, s_rows, mat.shape);
                for (t_slot, &v) in tile_buf.iter_mut().zip(vals.iter()) {
                    if let Some(cell) = t_slot.get_mut(offset) {
                        *cell = v;
                    }
                }
            }
        }
        for (t_off, t_row) in tile_buf.iter().enumerate() {
            if let (Some(dst_row), Some(src_slice)) =
                (block.row_mut(tok_base + t_off), t_row.get(..tile_cols))
                && let Some(dst_slice) = dst_row.get_mut(local_base..local_base + tile_cols)
            {
                dst_slice.copy_from_slice(src_slice);
            }
        }
        local_base += tile_cols;
    }
}

fn eval_affine8_qmm_block<P: Affine8Param>(
    mat: &Affine8MatView<'_, P>,
    batch: &Affine8BatchInput<'_>,
    mut block: flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
) {
    let col_start = block.col_start();
    let in_f = mat.shape.in_features;
    let gpr = mat.groups_per_row;
    let mut tok = 0usize;
    while tok + AFFINE8_QMM_TOK_TILE <= batch.num_tokens {
        if let (Some(x0), Some(x1), Some(x2), Some(x3)) = (
            batch.x.get(tok * in_f..(tok + 1) * in_f),
            batch.x.get((tok + 1) * in_f..(tok + 2) * in_f),
            batch.x.get((tok + 2) * in_f..(tok + 3) * in_f),
            batch.x.get((tok + 3) * in_f..(tok + 4) * in_f),
        ) && let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
            batch.all_group_sums.get(tok * gpr..(tok + 1) * gpr),
            batch.all_group_sums.get((tok + 1) * gpr..(tok + 2) * gpr),
            batch.all_group_sums.get((tok + 2) * gpr..(tok + 3) * gpr),
            batch.all_group_sums.get((tok + 3) * gpr..(tok + 4) * gpr),
        ) {
            eval_affine8_qmm_tok4(mat, [x0, x1, x2, x3], [s0, s1, s2, s3], tok, &mut block);
        }
        tok += AFFINE8_QMM_TOK_TILE;
    }
    while tok < batch.num_tokens {
        if let (Some(x_tok), Some(sums_tok), Some(y_chunk)) = (
            batch.x.get(tok * in_f..(tok + 1) * in_f),
            batch.all_group_sums.get(tok * gpr..(tok + 1) * gpr),
            block.row_mut(tok),
        ) {
            eval_affine8_rows_slice(mat, x_tok, sums_tok, col_start, y_chunk);
        }
        tok += 1;
    }
}

/// Compute `y = dequant_affine8(w_q, scales, biases) * x` for `[out_features, in_features]`.
///
/// Precomputes `sum_j x_j` once per input group, evaluates 4-way SIMD-unrolled dot products, and
/// parallelizes across output row chunks on multi-core hosts.
///
/// `shape` carries `out_features`, `in_features`, and the `Affine8` `group_size`.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or buffer lengths do not match.
pub fn qmv_affine8(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    x: &[f32],
    shape: QuantizedShape,
    y: &mut [f32],
) -> Result<()> {
    qmv_affine8_generic(w_q, scales, biases, x, shape, y, "qmv_affine8")
}

/// Compute `y = dequant_affine8(w_q, scales_f16, biases_f16) * x` using IEEE-754 `f16` scales and
/// biases with zero heap allocation and multi-core row parallelism.
///
/// `shape` carries `out_features`, `in_features`, and the `Affine8` `group_size`.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or buffer lengths do not match.
pub fn qmv_affine8_f16(
    w_q: &[u32],
    scales_f16: &[u16],
    biases_f16: &[u16],
    x: &[f32],
    shape: QuantizedShape,
    y: &mut [f32],
) -> Result<()> {
    qmv_affine8_generic(w_q, scales_f16, biases_f16, x, shape, y, "qmv_affine8_f16")
}

/// Compute batched `Y = X @ dequant_affine8(w_q, scales, biases)^T` for `num_tokens` rows.
///
/// Precomputes input group sums once per token, reuses each unpacked weight block across 4 tokens
/// in L1 cache, and parallelizes across output row blocks on multi-core hosts.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or buffer lengths are invalid or undersized.
pub fn qmm_affine8(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    x: &[f32],
    shape: QuantizedShape,
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    let mat = validate_affine8_mat(w_q, scales, biases, shape, "qmm_affine8")?;
    let expected_x = num_tokens
        .checked_mul(shape.in_features)
        .ok_or_else(|| Error::Quant("qmm_affine8: input element count overflow".to_owned()))?;
    let expected_y = num_tokens
        .checked_mul(shape.out_features)
        .ok_or_else(|| Error::Quant("qmm_affine8: output element count overflow".to_owned()))?;
    if x.len() < expected_x || y.len() < expected_y {
        return Err(Error::Quant(format!(
            "qmm_affine8 buffer mismatch: x.len()={} (need {expected_x}), y.len()={} (need {expected_y})",
            x.len(),
            y.len()
        )));
    }
    if num_tokens == 0 || shape.out_features == 0 {
        return Ok(());
    }
    if shape.in_features == 0 {
        if let Some(y_active) = y.get_mut(..expected_y) {
            y_active.fill(0.0);
        }
        return Ok(());
    }
    if num_tokens == 1 {
        let (Some(x_one), Some(y_one)) =
            (x.get(..shape.in_features), y.get_mut(..shape.out_features))
        else {
            return Err(Error::Quant(
                "qmm_affine8 single-token slice mismatch".to_owned(),
            ));
        };
        return qmv_affine8(w_q, scales, biases, x_one, shape, y_one);
    }

    let sums_len = num_tokens
        .checked_mul(mat.groups_per_row)
        .ok_or_else(|| Error::Quant("qmm_affine8: group sum scratch overflow".to_owned()))?;
    let (Some(x_active), Some(y_active)) = (x.get(..expected_x), y.get_mut(..expected_y)) else {
        return Err(Error::Quant("qmm_affine8 slice bounds error".to_owned()));
    };
    crate::matmul::with_qmm_tls_scratch(sums_len, 0, |all_group_sums, _staged| {
        for (x_tok, sums_tok) in x_active
            .chunks_exact(shape.in_features)
            .zip(all_group_sums.chunks_exact_mut(mat.groups_per_row))
        {
            compute_x_group_sums(x_tok, shape.in_features, shape.group_size, sums_tok);
        }
        let batch = Affine8BatchInput {
            x: x_active,
            all_group_sums,
            num_tokens,
        };
        #[cfg(not(target_arch = "wasm32"))]
        if should_parallelize_affine8(shape.out_features, mat.words_per_row, num_tokens) {
            let block_cols = parallel_chunk_rows(shape.out_features);
            if shape.out_features > block_cols {
                flm_common::parallel_scoped::scoped_column_blocks_mut(
                    flm_common::parallel_scoped::ColumnSplit {
                        data: y_active,
                        row_len: shape.out_features,
                        block_cols,
                        block_rows: flm_common::parallel_scoped::ColumnSplit::<f32>::ALL_ROWS,
                    },
                    |_block_idx, block| {
                        let _worker_guard = crate::matmul::enter_matmul_worker();
                        eval_affine8_qmm_block(&mat, &batch, block);
                    },
                );
                return;
            }
        }
        let whole =
            flm_common::parallel_scoped::ColumnBlockMut::whole(y_active, shape.out_features);
        eval_affine8_qmm_block(&mat, &batch, whole);
    });
    Ok(())
}

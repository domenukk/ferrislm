//! Single-row and 4-row integer SIMD dot products (`Affine4 × Q8_1`, `Q4_K × Q8_K`, `IQ4_NL × Q8_1`, `Q8_0 × Q8_1`).

use std::sync::atomic::Ordering;

use flm_common::{Error, Result};
use flm_cpu_kernels::blocks::BlockQ8_1;
use flm_simd::{Int8DotIsa, Q4_WORDS_PER_BLOCK32, Q8_BLOCK_ELEMS};

use super::{
    Q8_ACT_DOT_INVOCATIONS, ROW_TILE_X4, kernel_table_for_isa, with_packed_4row_tile,
    with_packed_q4k_4row_tile,
};
use crate::{
    convert::f16_bits_to_f32,
    matmul::{QuantizedMatrix, QuantizedRow, ScaleBiasParam},
};

#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_QMV_OUT_FEATURES: usize = 64;

#[inline]
fn accumulate_block_f32(scale: f32, bias: f32, blk: &BlockQ8_1, int_dot: i32) -> f32 {
    let [b0, b1, b2, b3] = int_dot.to_le_bytes();
    let lo = f32::from(u16::from_le_bytes([b0, b1]));
    let hi = f32::from(i16::from_le_bytes([b2, b3])) * 65536.0_f32;
    (scale * blk.d) * (hi + lo) + bias * blk.sum
}

/// Compute a single quantized weight row dot product against [`BlockQ8_1`] activations (`L110.A.1`).
#[inline]
#[must_use]
pub fn quant_row_dot_q8_1_isa<S: ScaleBiasParam, B: ScaleBiasParam>(
    w_row: &[u32],
    s_row: &[S],
    b_row: &[B],
    x_q8: &[BlockQ8_1],
    group_size: usize,
    isa: Int8DotIsa,
) -> f32 {
    let table = kernel_table_for_isa(isa);
    let blocks_per_group = group_size.div_euclid(Q8_BLOCK_ELEMS).max(1);
    let mut total = 0.0f32;
    let mut w_off = 0usize;

    for (group_idx, x_group) in x_q8.chunks(blocks_per_group).enumerate() {
        let scale = s_row
            .get(group_idx)
            .copied()
            .map_or(0.0, ScaleBiasParam::to_f32);
        let bias = b_row
            .get(group_idx)
            .copied()
            .map_or(0.0, ScaleBiasParam::to_f32);
        for blk in x_group {
            let w_end = w_off + Q4_WORDS_PER_BLOCK32;
            let w_slice = w_row.get(w_off..w_end).unwrap_or(&[]);
            w_off = w_end;
            let int_dot = (table.dot_affine4_q8_1)(&blk.qs, w_slice);
            total += accumulate_block_f32(scale, bias, blk, int_dot);
        }
    }

    total
}

/// Compute 4 simultaneous quantized weight row dot products against [`BlockQ8_1`] activations (`L110.A.1`, `L190.C`).
///
/// Dispatches through a single whole-tile hoisted `Avx512Vnni` / `AvxVnni` / `Avx2Fma` /
/// `NeonDotprod` / `NeonI8mm` frame.
#[inline]
#[must_use]
pub fn quant_row_dot_q8_1_x4_isa<S: ScaleBiasParam, B: ScaleBiasParam>(
    rows: &[QuantizedRow<'_, S, B>; ROW_TILE_X4],
    x_q8: &[BlockQ8_1],
    group_size: usize,
    isa: Int8DotIsa,
) -> [f32; ROW_TILE_X4] {
    if x_q8.is_empty() {
        return [0.0f32; ROW_TILE_X4];
    }
    let table = kernel_table_for_isa(isa);
    let blocks_per_group = group_size.div_euclid(Q8_BLOCK_ELEMS).max(1);
    with_packed_4row_tile(
        rows,
        x_q8.len(),
        blocks_per_group,
        |words, scales, biases| {
            table.qmv_tile_affine4_q8_1(words, scales, biases, blocks_per_group, x_q8)
        },
    )
}

/// Evaluate `y = x @ W^T` using pre-quantized [`BlockQ8_1`] activations and a specific [`Int8DotIsa`].
///
/// # Errors
/// Returns [`Error::Quant`] if matrix dimensions, `x_q8` length, or `y` length are invalid.
pub fn compute_qmv_with_q8_1_isa<S: ScaleBiasParam, B: ScaleBiasParam>(
    matrix: &QuantizedMatrix<'_, S, B>,
    x_q8: &[BlockQ8_1],
    y: &mut [f32],
    isa: Int8DotIsa,
) -> Result<()> {
    matrix.validate()?;
    let in_features = matrix.in_features();
    let out_features = matrix.out_features();
    let group_size = matrix.group_size();
    let expected_blocks = BlockQ8_1::blocks_for_len(in_features);

    if x_q8.len() < expected_blocks {
        return Err(Error::Quant(format!(
            "compute_qmv_with_q8_1_isa: x_q8.len() ({}) < expected_blocks ({expected_blocks})",
            x_q8.len()
        )));
    }
    if y.len() < out_features {
        return Err(Error::Quant(format!(
            "compute_qmv_with_q8_1_isa: y.len() ({}) < out_features ({out_features})",
            y.len()
        )));
    }

    let x_q8_active = x_q8.get(..expected_blocks).unwrap_or(&[]);
    let words_per_row = matrix.shape.words_per_row();
    let groups_per_row = matrix.shape.groups_per_row();
    let y_active = y.get_mut(..out_features).unwrap_or(&mut []);

    #[cfg(not(target_arch = "wasm32"))]
    if matrix.shape.total_words() >= crate::matmul::MIN_PARALLEL_WORDS
        && out_features >= MIN_PARALLEL_QMV_OUT_FEATURES
        && flm_common::parallelism::active_parallel_scopes() == 0
    {
        let pool_threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
        let num_row_tiles = out_features.div_ceil(ROW_TILE_X4);
        let tiles_per_chunk = num_row_tiles.div_ceil(pool_threads.max(1)).max(1);
        let chunk_rows = tiles_per_chunk * ROW_TILE_X4;
        if pool_threads > 1 && y_active.len() > chunk_rows {
            flm_common::parallel_scoped::scoped_chunks_mut(
                y_active,
                chunk_rows,
                |chunk_idx, out_chunk| {
                    let worker_guard = crate::matmul::enter_matmul_worker();
                    compute_qmv_with_q8_1_rows_slice(
                        matrix,
                        x_q8_active,
                        chunk_idx * chunk_rows,
                        out_chunk,
                        (words_per_row, groups_per_row, group_size),
                        isa,
                    );
                    drop(worker_guard);
                },
            );
            Q8_ACT_DOT_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
    }

    compute_qmv_with_q8_1_rows_slice(
        matrix,
        x_q8_active,
        0,
        y_active,
        (words_per_row, groups_per_row, group_size),
        isa,
    );
    Q8_ACT_DOT_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn compute_qmv_with_q8_1_rows_slice<S: ScaleBiasParam, B: ScaleBiasParam>(
    matrix: &QuantizedMatrix<'_, S, B>,
    x_q8_active: &[BlockQ8_1],
    start_row: usize,
    out_slice: &mut [f32],
    (words_per_row, groups_per_row, group_size): (usize, usize, usize),
    isa: Int8DotIsa,
) {
    let chunk_rows = out_slice.len();
    let full_tiles = chunk_rows.div_euclid(ROW_TILE_X4);

    for tile_idx in 0..full_tiles {
        let local_r0 = tile_idx * ROW_TILE_X4;
        let abs_r0 = start_row + local_r0;
        let rows = std::array::from_fn(|lane| {
            quantized_row_at(matrix, abs_r0 + lane, words_per_row, groups_per_row)
        });
        let dots = quant_row_dot_q8_1_x4_isa(&rows, x_q8_active, group_size, isa);
        if let Some(dst) = out_slice.get_mut(local_r0..local_r0 + ROW_TILE_X4) {
            dst.copy_from_slice(&dots);
        }
    }

    for local_row in (full_tiles * ROW_TILE_X4)..chunk_rows {
        let abs_row = start_row + local_row;
        let qrow = quantized_row_at(matrix, abs_row, words_per_row, groups_per_row);
        if let Some(dst) = out_slice.get_mut(local_row) {
            *dst = quant_row_dot_q8_1_isa(
                qrow.w_row,
                qrow.s_row,
                qrow.b_row,
                x_q8_active,
                group_size,
                isa,
            );
        }
    }
}

#[inline]
pub(crate) fn quantized_row_at<'a, S: ScaleBiasParam, B: ScaleBiasParam>(
    matrix: &QuantizedMatrix<'a, S, B>,
    row: usize,
    words_per_row: usize,
    groups_per_row: usize,
) -> QuantizedRow<'a, S, B> {
    QuantizedRow {
        w_row: matrix
            .w_q
            .get(row * words_per_row..(row + 1) * words_per_row)
            .unwrap_or(&[]),
        s_row: matrix
            .scales
            .get(row * groups_per_row..(row + 1) * groups_per_row)
            .unwrap_or(&[]),
        b_row: matrix
            .biases
            .get(row * groups_per_row..(row + 1) * groups_per_row)
            .unwrap_or(&[]),
    }
}

/// Compute a single `Q4_K × Q8_K` vector dot product (`docs/design/llama_cpp_parity.md` §3.2, `L141.B.2`).
#[inline]
#[must_use]
pub fn vec_dot_q4_k_q8_k(
    w_row: &[crate::k_quants::BlockQ4_K],
    x_q8: &[crate::k_quants::BlockQ8_K],
) -> f32 {
    Q8_ACT_DOT_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    let table = flm_cpu_kernels::active_table();
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_row.iter().zip(x_q8.iter()) {
        total += (table.vec_dot_q4_k_q8_k)(
            w_blk.d_f32(),
            w_blk.dmin_f32(),
            &w_blk.scales,
            &w_blk.qs,
            x_blk.d,
            &x_blk.qs,
            &x_blk.bsums,
        );
    }
    total
}

/// Compute 4 simultaneous `Q4_K × Q8_K` vector dot products against a shared activation `x_q8`
/// through the whole-tile hoisted SIMD kernel (`L152.A.1`, `L190.C`).
#[inline]
#[must_use]
pub fn vec_dot_q4_k_q8_k_4row(
    w0: &[crate::k_quants::BlockQ4_K],
    w1: &[crate::k_quants::BlockQ4_K],
    w2: &[crate::k_quants::BlockQ4_K],
    w3: &[crate::k_quants::BlockQ4_K],
    x_q8: &[crate::k_quants::BlockQ8_K],
) -> [f32; ROW_TILE_X4] {
    Q8_ACT_DOT_INVOCATIONS.fetch_add(4, Ordering::Relaxed);
    let num_blocks = w0
        .len()
        .min(w1.len())
        .min(w2.len())
        .min(w3.len())
        .min(x_q8.len());
    if num_blocks == 0 {
        return [0.0f32; ROW_TILE_X4];
    }
    let table = flm_cpu_kernels::active_table();
    let x_active = x_q8.get(..num_blocks).unwrap_or(&[]);
    with_packed_q4k_4row_tile([w0, w1, w2, w3], num_blocks, |tile| {
        table.qmv_tile_q4_k_q8_k(tile, x_active)
    })
}

/// Compute a single `IQ4_NL × Q8_1` vector dot product (`docs/design/llama_cpp_parity.md` §3.2, `L141.B.2`).
#[inline]
#[must_use]
pub fn vec_dot_iq4_nl_q8_1(w_row: &[crate::iq4_nl::BlockIQ4_NL], x_q8: &[BlockQ8_1]) -> f32 {
    Q8_ACT_DOT_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    let table = flm_cpu_kernels::active_table();
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_row.iter().zip(x_q8.iter()) {
        let codes = w_blk.unpack_codebook_i8();
        total += (table.vec_dot_iq4_nl_q8_1)(w_blk.d_f32(), &codes, x_blk.d, x_blk.sum, &x_blk.qs);
    }
    total
}

/// Compute a single `Q8_0 × Q8_1` vector dot product (`docs/design/llama_cpp_parity.md` §3.2, `L141.B.2`).
#[inline]
#[must_use]
pub fn vec_dot_q8_0_q8_1(w_row: &[crate::gguf_blocks::BlockQ8_0], x_q8: &[BlockQ8_1]) -> f32 {
    Q8_ACT_DOT_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    let table = flm_cpu_kernels::active_table();
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_row.iter().zip(x_q8.iter()) {
        total += (table.vec_dot_q8_0_q8_1)(
            f16_bits_to_f32(w_blk.d),
            &w_blk.qs,
            x_blk.d,
            x_blk.sum,
            &x_blk.qs,
        );
    }
    total
}

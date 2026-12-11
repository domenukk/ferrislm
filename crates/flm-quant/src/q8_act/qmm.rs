//! Staged 4-row × 8-token `Q8_1` GEMV / GEMM dispatch (`Avx512Vnni` / `AvxVnni` / `Avx2Fma` / `NeonDotprod` / `NeonI8mm`, `L110.A.1`, `L190.C`).

use std::sync::atomic::Ordering;

use flm_common::{Error, Result};
use flm_cpu_kernels::{
    CpuKernelTable,
    blocks::BlockQ8_1,
    kernels::tile_qmv::{TileBlockWords, TileLanes},
};
use flm_simd::{Int8DotIsa, Q8_BLOCK_ELEMS};

use super::{
    Q8_ACT_DOT_INVOCATIONS, ROW_TILE_X4,
    dot::{compute_qmv_with_q8_1_isa, quant_row_dot_q8_1_isa, quantized_row_at},
    kernel_table_for_isa, quantize_row_q8_1, with_packed_4row_tile, with_q8_1_tls_scratch,
};
use crate::matmul::{QuantizedMatrix, ScaleBiasParam};

const TILE_BATCH_8: usize = 8;
const TILE_BATCH_4: usize = 4;
const TILE_BATCH_2: usize = 2;
const TILE_BATCH_1: usize = 1;

/// Quantize `x` once into thread-local [`BlockQ8_1`] blocks and evaluate `y = x @ W^T` with `0` heap allocations (`L137.B.1`).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid.
pub fn qmv_q8_1_tls<S: ScaleBiasParam, B: ScaleBiasParam>(
    matrix: &QuantizedMatrix<'_, S, B>,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    let in_features = matrix.in_features();
    let n_blocks = BlockQ8_1::blocks_for_len(in_features);
    let x_slice = x.get(..in_features).unwrap_or(&[]);
    with_q8_1_tls_scratch(n_blocks, |x_q8| {
        quantize_row_q8_1(x_slice, x_q8);
        compute_qmv_with_q8_1_isa(matrix, x_q8, y, Int8DotIsa::detect())
    })
}

#[inline]
fn eval_tile_batch_nt<const NT: usize>(
    table: &CpuKernelTable,
    tile: (&[TileBlockWords], &[TileLanes], &[TileLanes]),
    blocks_per_group: usize,
    x_q8_all: &[BlockQ8_1],
    (blocks_per_row, tok_base): (usize, usize),
    (k, rows_in_chunk): (usize, usize),
    staged_out: &mut [f32],
) {
    let (tile_words, tile_scales, tile_biases) = tile;
    let tok_slices: [&[BlockQ8_1]; NT] = std::array::from_fn(|t| {
        let row_idx = tok_base + t;
        x_q8_all
            .get(row_idx * blocks_per_row..(row_idx + 1) * blocks_per_row)
            .unwrap_or(&[])
    });
    let acc = table.qmm_tile_affine4_q8_1(
        tile_words,
        tile_scales,
        tile_biases,
        blocks_per_group,
        tok_slices,
    );
    for (t, acc_t) in acc.iter().enumerate() {
        let out_off = (tok_base + t) * rows_in_chunk + k;
        if let Some(dst) = staged_out.get_mut(out_off..out_off + ROW_TILE_X4) {
            dst.copy_from_slice(acc_t);
        }
    }
}

/// Evaluate staged 4-row tiles for `num_tokens` pre-quantized [`BlockQ8_1`] rows (`L137.B.1`, `L190.C`).
///
/// Dispatches through the active hardware SIMD ISA (`Avx512Vnni` / `AvxVnni` / `Avx2Fma` /
/// `NeonDotprod` / `NeonI8mm`).
pub fn compute_qmm_rows_staged_q8_1<S: ScaleBiasParam, B: ScaleBiasParam>(
    weights: &QuantizedMatrix<'_, S, B>,
    x_q8_all: &[BlockQ8_1],
    num_tokens: usize,
    row_offset: usize,
    rows_in_chunk: usize,
    staged_out: &mut [f32],
) {
    compute_qmm_rows_staged_q8_1_isa(
        weights,
        x_q8_all,
        num_tokens,
        row_offset,
        rows_in_chunk,
        staged_out,
        Int8DotIsa::detect(),
    );
}

/// Evaluate staged 4-row × 8-token tiles for `num_tokens` pre-quantized [`BlockQ8_1`] rows using
/// an explicit [`Int8DotIsa`] (`L190.C`).
pub fn compute_qmm_rows_staged_q8_1_isa<S: ScaleBiasParam, B: ScaleBiasParam>(
    weights: &QuantizedMatrix<'_, S, B>,
    x_q8_all: &[BlockQ8_1],
    num_tokens: usize,
    row_offset: usize,
    rows_in_chunk: usize,
    staged_out: &mut [f32],
    isa: Int8DotIsa,
) {
    let blocks_per_row = BlockQ8_1::blocks_for_len(weights.shape.in_features);
    let words_per_row = weights.shape.words_per_row();
    let groups_per_row = weights.shape.groups_per_row();
    let group_size = weights.shape.group_size;
    let blocks_per_group = group_size.div_euclid(Q8_BLOCK_ELEMS).max(1);
    let table = kernel_table_for_isa(isa);

    let mut k = 0;
    while k + ROW_TILE_X4 <= rows_in_chunk {
        let r0 = row_offset + k;
        let rows = std::array::from_fn(|lane| {
            quantized_row_at(weights, r0 + lane, words_per_row, groups_per_row)
        });
        with_packed_4row_tile(
            &rows,
            blocks_per_row,
            blocks_per_group,
            |tile_words, tile_scales, tile_biases| {
                let tile = (tile_words, tile_scales, tile_biases);
                let mut tok_base = 0;
                while tok_base + TILE_BATCH_8 <= num_tokens {
                    eval_tile_batch_nt::<TILE_BATCH_8>(
                        table,
                        tile,
                        blocks_per_group,
                        x_q8_all,
                        (blocks_per_row, tok_base),
                        (k, rows_in_chunk),
                        staged_out,
                    );
                    tok_base += TILE_BATCH_8;
                }
                while tok_base + TILE_BATCH_4 <= num_tokens {
                    eval_tile_batch_nt::<TILE_BATCH_4>(
                        table,
                        tile,
                        blocks_per_group,
                        x_q8_all,
                        (blocks_per_row, tok_base),
                        (k, rows_in_chunk),
                        staged_out,
                    );
                    tok_base += TILE_BATCH_4;
                }
                while tok_base + TILE_BATCH_2 <= num_tokens {
                    eval_tile_batch_nt::<TILE_BATCH_2>(
                        table,
                        tile,
                        blocks_per_group,
                        x_q8_all,
                        (blocks_per_row, tok_base),
                        (k, rows_in_chunk),
                        staged_out,
                    );
                    tok_base += TILE_BATCH_2;
                }
                while tok_base < num_tokens {
                    eval_tile_batch_nt::<TILE_BATCH_1>(
                        table,
                        tile,
                        blocks_per_group,
                        x_q8_all,
                        (blocks_per_row, tok_base),
                        (k, rows_in_chunk),
                        staged_out,
                    );
                    tok_base += TILE_BATCH_1;
                }
            },
        );
        k += ROW_TILE_X4;
    }

    while k < rows_in_chunk {
        let qrow = quantized_row_at(weights, row_offset + k, words_per_row, groups_per_row);
        for tok_idx in 0..num_tokens {
            if let (Some(x_q8), Some(dst)) = (
                x_q8_all.get(tok_idx * blocks_per_row..(tok_idx + 1) * blocks_per_row),
                staged_out.get_mut(tok_idx * rows_in_chunk + k),
            ) {
                *dst = quant_row_dot_q8_1_isa(
                    qrow.w_row, qrow.s_row, qrow.b_row, x_q8, group_size, isa,
                );
            }
        }
        k += 1;
    }
    Q8_ACT_DOT_INVOCATIONS.fetch_add(num_tokens as u64, Ordering::Relaxed);
}

/// Quantize `x` once into [`BlockQ8_1`] blocks and evaluate `y = x @ W^T` (`L110.A.1`).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid.
pub fn qmv_q8_1<S: ScaleBiasParam, B: ScaleBiasParam>(
    matrix: &QuantizedMatrix<'_, S, B>,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    matrix.validate()?;
    let in_features = matrix.in_features();
    if x.len() < in_features {
        return Err(Error::Quant(format!(
            "Input x len {} < in_features ({in_features})",
            x.len()
        )));
    }
    qmv_q8_1_tls(matrix, x, y)
}

/// Quantize `num_tokens` rows of `x` once into [`BlockQ8_1`] and evaluate `Y = X @ W^T` (`L110.A.1`).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid.
pub fn qmm_q8_1<S: ScaleBiasParam, B: ScaleBiasParam>(
    matrix: &QuantizedMatrix<'_, S, B>,
    x: &[f32],
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    matrix.validate()?;
    let in_features = matrix.in_features();
    let out_features = matrix.out_features();
    let expected_x = num_tokens.checked_mul(in_features).ok_or_else(|| {
        Error::Quant(format!(
            "qmm_q8_1: num_tokens ({num_tokens}) * in_features ({in_features}) overflows usize"
        ))
    })?;
    let expected_y = num_tokens.checked_mul(out_features).ok_or_else(|| {
        Error::Quant(format!(
            "qmm_q8_1: num_tokens ({num_tokens}) * out_features ({out_features}) overflows usize"
        ))
    })?;
    if x.len() < expected_x {
        return Err(Error::Quant(format!(
            "Input x len {} < num_tokens ({num_tokens}) * in_features ({in_features})",
            x.len()
        )));
    }
    if y.len() < expected_y {
        return Err(Error::Quant(format!(
            "Output y len {} < num_tokens ({num_tokens}) * out_features ({out_features})",
            y.len()
        )));
    }
    if num_tokens == 0 || out_features == 0 {
        return Ok(());
    }
    if in_features == 0 {
        if let Some(y_active) = y.get_mut(..expected_y) {
            y_active.fill(0.0);
        }
        return Ok(());
    }

    let blocks_per_row = BlockQ8_1::blocks_for_len(in_features);
    let total_blocks = num_tokens.saturating_mul(blocks_per_row);
    with_q8_1_tls_scratch(total_blocks, |x_q8_all| -> Result<()> {
        for (x_row, x_q8_row) in x
            .chunks_exact(in_features)
            .zip(x_q8_all.chunks_exact_mut(blocks_per_row))
            .take(num_tokens)
        {
            quantize_row_q8_1(x_row, x_q8_row);
        }
        compute_qmm_rows_staged_q8_1(matrix, x_q8_all, num_tokens, 0, out_features, y);
        Ok(())
    })
}

/// Alias for [`qmm_q8_1`] (`Y = X @ W^T` using [`BlockQ8_1`] activation quantization, `L137.B.1`).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid.
#[inline]
pub fn qgemm_q8_1<S: ScaleBiasParam, B: ScaleBiasParam>(
    matrix: &QuantizedMatrix<'_, S, B>,
    x: &[f32],
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    qmm_q8_1(matrix, x, num_tokens, y)
}

/// Multi-threaded 4-row-tile-aligned [`BlockQ8_1`] GEMM (`Y = X @ W^T`, `L137.B.1`, `L190.C`).
///
/// Aligns `chunk_rows` to `ROW_TILE_X4` (`4`) so parallel output matches single-threaded
/// [`qmv_q8_1`] and [`qgemm_q8_1`] bit-for-bit (`0` ULP divergence).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid.
#[cfg(not(target_arch = "wasm32"))]
pub fn qgemm_q8_1_parallel<S: ScaleBiasParam, B: ScaleBiasParam>(
    weights: &QuantizedMatrix<'_, S, B>,
    x: &[f32],
    num_tokens: usize,
    num_threads: usize,
    staged: &mut [f32],
    y: &mut [f32],
) -> Result<()> {
    weights.validate()?;
    let in_features = weights.shape.in_features;
    let out_features = weights.shape.out_features;
    let expected_x = num_tokens.checked_mul(in_features).ok_or_else(|| {
        Error::Quant(format!(
            "qgemm_q8_1_parallel: num_tokens ({num_tokens}) * in_features ({in_features}) overflows usize"
        ))
    })?;
    let expected_y = num_tokens.checked_mul(out_features).ok_or_else(|| {
        Error::Quant(format!(
            "qgemm_q8_1_parallel: num_tokens ({num_tokens}) * out_features ({out_features}) overflows usize"
        ))
    })?;
    if x.len() != expected_x {
        return Err(Error::Quant(format!(
            "Input x len {} != num_tokens ({num_tokens}) * in_features ({in_features})",
            x.len()
        )));
    }
    if y.len() != expected_y {
        return Err(Error::Quant(format!(
            "Output y len {} != num_tokens ({num_tokens}) * out_features ({out_features})",
            y.len()
        )));
    }
    if num_tokens == 0 || out_features == 0 {
        return Ok(());
    }
    if in_features == 0 {
        y.fill(0.0);
        return Ok(());
    }

    let blocks_per_row = BlockQ8_1::blocks_for_len(in_features);
    let total_blocks = num_tokens.saturating_mul(blocks_per_row);
    let chunk_rows = out_features
        .div_ceil(num_threads.max(1))
        .next_multiple_of(ROW_TILE_X4);

    with_q8_1_tls_scratch(total_blocks, |x_q8_all| -> Result<()> {
        for (x_tok, q8_tok) in x
            .chunks_exact(in_features)
            .zip(x_q8_all.chunks_exact_mut(blocks_per_row))
            .take(num_tokens)
        {
            quantize_row_q8_1(x_tok, q8_tok);
        }
        let active_chunks = out_features.div_ceil(chunk_rows.max(1));
        let chunk_elems = chunk_rows.checked_mul(num_tokens).ok_or_else(|| {
            Error::Quant("Staged chunk size overflow in qgemm_q8_1_parallel".to_owned())
        })?;
        let active_staged_len = active_chunks.checked_mul(chunk_elems).ok_or_else(|| {
            Error::Quant("Staged buffer size overflow in qgemm_q8_1_parallel".to_owned())
        })?;
        let Some(staged_active) = staged.get_mut(..active_staged_len) else {
            return Err(Error::Quant(
                "Staged buffer too small for qgemm_q8_1_parallel".to_owned(),
            ));
        };
        let x_q8_ref: &[BlockQ8_1] = x_q8_all;
        let isa = Int8DotIsa::detect();
        flm_common::parallel_scoped::scoped_chunks_mut(
            staged_active,
            chunk_elems,
            |chunk_idx, staged_chunk| {
                let row_offset = chunk_idx * chunk_rows;
                if row_offset >= out_features {
                    return;
                }
                let rows_in_chunk = (out_features - row_offset).min(chunk_rows);
                let _worker_guard = crate::matmul::enter_matmul_worker();
                compute_qmm_rows_staged_q8_1_isa(
                    weights,
                    x_q8_ref,
                    num_tokens,
                    row_offset,
                    rows_in_chunk,
                    staged_chunk,
                    isa,
                );
            },
        );
        for (chunk_idx, staged_chunk) in staged_active.chunks(chunk_elems).enumerate() {
            let row_offset = chunk_idx * chunk_rows;
            if row_offset >= out_features {
                break;
            }
            let rows_in_chunk = (out_features - row_offset).min(chunk_rows);
            for tok_idx in 0..num_tokens {
                if let (Some(src), Some(dst)) = (
                    staged_chunk.get(tok_idx * rows_in_chunk..(tok_idx + 1) * rows_in_chunk),
                    y.get_mut(
                        tok_idx * out_features + row_offset
                            ..tok_idx * out_features + row_offset + rows_in_chunk,
                    ),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
        Ok(())
    })
}

impl<S: ScaleBiasParam, B: ScaleBiasParam> QuantizedMatrix<'_, S, B> {
    /// Quantize `x` once into [`BlockQ8_1`] and compute `y = x @ W^T` using 4-row integer SIMD (`L110.A.1`).
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if matrix or vector dimensions are invalid.
    #[inline]
    pub fn qmv_q8_1(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        qmv_q8_1(self, x, y)
    }

    /// Quantize `num_tokens` rows of `x` once into [`BlockQ8_1`] and compute `Y = X @ W^T` (`L110.A.1`).
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if matrix or batch dimensions are invalid.
    #[inline]
    pub fn qmm_q8_1(&self, x: &[f32], num_tokens: usize, y: &mut [f32]) -> Result<()> {
        qmm_q8_1(self, x, num_tokens, y)
    }
}

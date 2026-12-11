//! Hardware-dispatched 8-row `BF16` (`VDPBF16PS` / `BFDOT` / `FMA`) and `Q8_0`/`Q4_0 × F32`
//! GEMV/GEMM wrappers (`L195.C`, `L196.C`).

use flm_common::parallel_scoped::{ColumnSplit, scoped_chunks_mut, scoped_column_blocks_mut};
use flm_cpu_kernels::{BF16_ELEM_BYTES, CpuKernelTable, MAX_BF16_STACK_COLS};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    TILE_ROWS_4, TILE_ROWS_8, gemm_column_split_dims, parallel_chunk_rows_aligned, slice_4_rows,
    slice_8_rows, write_or_add_slice,
};
use crate::strata::kernels::{BLOCK_Q4_0_RAW_BYTES, BLOCK_Q8_0_RAW_BYTES};

const BF16_DEQUANT_GEMM_MIN_M: usize = 2;
const BF16_GEMM_TILE_M: usize = 16;
const BF16_GEMM_REG_NT: usize = 4;

fn bf16_pair_rows_serial(
    table: &CpuKernelTable,
    weights: &[u8],
    in_cols: usize,
    x_in: &[f32],
    x_hi: &[u16],
    x_lo: &[u16],
    out: &mut [f32],
) {
    let row_bytes = in_cols * BF16_ELEM_BYTES;
    let n_rows = out.len();
    let mut r = 0usize;
    while r + TILE_ROWS_8 <= n_rows {
        if let (Some(rows8), Some(dst8)) = (
            slice_8_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_8),
        ) {
            dst8.copy_from_slice(&table.qmv_tile8_bf16_pair(rows8, x_in, x_hi, x_lo));
        }
        r += TILE_ROWS_8;
    }
    if r + TILE_ROWS_4 <= n_rows {
        if let (Some(rows4), Some(dst4)) = (
            slice_4_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_4),
        ) {
            dst4.copy_from_slice(&table.qmv_tile_bf16_pair(rows4, x_in, x_hi, x_lo));
        }
        r += TILE_ROWS_4;
    }
    while r < n_rows {
        if let (Some(w_row), Some(slot)) = (
            weights.get(r * row_bytes..(r + 1) * row_bytes),
            out.get_mut(r),
        ) {
            *slot = table.dot_bf16_pair(w_row, x_in, x_hi, x_lo);
        }
        r += 1;
    }
}

pub(in crate::strata) fn bf16_rows_serial(
    weights: &[u8],
    in_cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let row_bytes = in_cols * BF16_ELEM_BYTES;
    if row_bytes == 0 || out.is_empty() {
        out.fill(0.0);
        return;
    }
    let Some(x_in) = x.get(..in_cols) else {
        out.fill(0.0);
        return;
    };
    let table = flm_cpu_kernels::active_table();
    let n_rows = out.len();
    let mut r = 0usize;
    while r + TILE_ROWS_8 <= n_rows {
        if let (Some(rows8), Some(dst8)) = (
            slice_8_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_8),
        ) {
            dst8.copy_from_slice(&table.qmv_tile8_bf16_f32(rows8, x_in));
        }
        r += TILE_ROWS_8;
    }
    if r + TILE_ROWS_4 <= n_rows {
        if let (Some(rows4), Some(dst4)) = (
            slice_4_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_4),
        ) {
            dst4.copy_from_slice(&table.qmv_tile_bf16_f32(rows4, x_in));
        }
        r += TILE_ROWS_4;
    }
    while r < n_rows {
        if let (Some(w_row), Some(slot)) = (
            weights.get(r * row_bytes..(r + 1) * row_bytes),
            out.get_mut(r),
        ) {
            *slot = table.dot_bf16_f32(w_row, x_in);
        }
        r += 1;
    }
}

/// 8-row hardware `BF16 × BF16 -> F32` (`VDPBF16PS` / `BFDOT` / `FMA`) serial sweep (`L196.C`).
pub(in crate::strata) fn bf16_act_rows_serial(
    weights: &[u8],
    in_cols: usize,
    x_bf16: &[u16],
    out: &mut [f32],
) {
    let row_bytes = in_cols * BF16_ELEM_BYTES;
    if row_bytes == 0 || out.is_empty() {
        out.fill(0.0);
        return;
    }
    let Some(x_in) = x_bf16.get(..in_cols) else {
        out.fill(0.0);
        return;
    };
    let table = flm_cpu_kernels::active_table();
    let n_rows = out.len();
    let mut r = 0usize;
    while r + TILE_ROWS_8 <= n_rows {
        if let (Some(rows8), Some(dst8)) = (
            slice_8_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_8),
        ) {
            dst8.copy_from_slice(&table.qmv_tile8_bf16_bf16(rows8, x_in));
        }
        r += TILE_ROWS_8;
    }
    if r + TILE_ROWS_4 <= n_rows {
        if let (Some(rows4), Some(dst4)) = (
            slice_4_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_4),
        ) {
            dst4.copy_from_slice(&table.qmv_tile_bf16_bf16(rows4, x_in));
        }
        r += TILE_ROWS_4;
    }
    while r < n_rows {
        if let (Some(w_row), Some(slot)) = (
            weights.get(r * row_bytes..(r + 1) * row_bytes),
            out.get_mut(r),
        ) {
            *slot = table.dot_bf16_bf16(w_row, x_in);
        }
        r += 1;
    }
}

/// Parallel 8-row `BF16 × F32 -> F32` GEMV (`0` heap allocations, bit-identical to [`gemm_bf16_f32_tiled`]).
pub(in crate::strata) fn gemv_bf16_f32_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x: &[f32],
    y: &mut [f32],
) {
    let row_bytes = in_cols * BF16_ELEM_BYTES;
    let Some(target) = y.get_mut(..out_rows.min(y.len())) else {
        return;
    };
    if row_bytes == 0 || target.is_empty() {
        target.fill(0.0);
        return;
    }
    let Some(x_in) = x.get(..in_cols) else {
        target.fill(0.0);
        return;
    };
    let table = flm_cpu_kernels::active_table();
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes, TILE_ROWS_4);
    if table.has_hw_bf16_dot() && in_cols <= MAX_BF16_STACK_COLS && target.len() > TILE_ROWS_4 {
        let mut top_buf = [0u16; MAX_BF16_STACK_COLS];
        let mut bot_buf = [0u16; MAX_BF16_STACK_COLS];
        if let (Some(xh), Some(xl)) = (top_buf.get_mut(..in_cols), bot_buf.get_mut(..in_cols)) {
            table.split_f32_to_bf16_pair(x_in, xh, xl);
            let (top_ref, bot_ref): (&[u16], &[u16]) = (xh, xl);
            if chunk >= target.len() {
                bf16_pair_rows_serial(table, weights, in_cols, x_in, top_ref, bot_ref, target);
            } else {
                scoped_chunks_mut(target, chunk, |ci, y_chunk| {
                    let start = ci * chunk * row_bytes;
                    let len = y_chunk.len() * row_bytes;
                    if let Some(w_sub) = weights.get(start..start + len) {
                        bf16_pair_rows_serial(
                            table, w_sub, in_cols, x_in, top_ref, bot_ref, y_chunk,
                        );
                    }
                });
            }
            return;
        }
    }
    if chunk >= target.len() {
        bf16_rows_serial(weights, in_cols, x_in, target);
        return;
    }
    scoped_chunks_mut(target, chunk, |ci, y_chunk| {
        let start = ci * chunk * row_bytes;
        let len = y_chunk.len() * row_bytes;
        if let Some(w_sub) = weights.get(start..start + len) {
            bf16_rows_serial(w_sub, in_cols, x_in, y_chunk);
        }
    });
}

/// Parallel 8-row `BF16 × BF16 -> F32` GEMV over once-converted `x_bf16` (`VDPBF16PS` / `BFDOT`, `L196.C`).
pub(in crate::strata) fn gemv_bf16_act_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_bf16: &[u16],
    y: &mut [f32],
) {
    let row_bytes = in_cols * BF16_ELEM_BYTES;
    let Some(target) = y.get_mut(..out_rows.min(y.len())) else {
        return;
    };
    if row_bytes == 0 || target.is_empty() {
        target.fill(0.0);
        return;
    }
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes, TILE_ROWS_4);
    if chunk >= target.len() {
        bf16_act_rows_serial(weights, in_cols, x_bf16, target);
        return;
    }
    scoped_chunks_mut(target, chunk, |ci, y_chunk| {
        let start = ci * chunk * row_bytes;
        let len = y_chunk.len() * row_bytes;
        if let Some(w_sub) = weights.get(start..start + len) {
            bf16_act_rows_serial(w_sub, in_cols, x_bf16, y_chunk);
        }
    });
}

/// Parallel L2-blocked (`TILE_M = 16`, `4 × 4` register-fused) `BF16 × F32 -> F32` GEMM (`L195.C`, `L196.C`).
pub(in crate::strata) fn gemm_bf16_f32_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x: &[f32],
    y: &mut [f32],
) {
    if m < BF16_DEQUANT_GEMM_MIN_M || out_rows == 0 || in_cols == 0 {
        return;
    }
    let row_bytes = in_cols * BF16_ELEM_BYTES;
    let total_y = m.saturating_mul(out_rows);
    let Some(y_active) = y.get_mut(..total_y.min(y.len())) else {
        return;
    };
    let (block_cols, block_rows) = gemm_column_split_dims(out_rows, m, TILE_ROWS_4);
    let table = flm_cpu_kernels::active_table();

    scoped_column_blocks_mut(
        ColumnSplit {
            data: y_active,
            row_len: out_rows,
            block_cols,
            block_rows,
        },
        |_cb, mut view| {
            let (c0, cols, t0, n_tok) =
                (view.col_start(), view.cols(), view.row_start(), view.rows());
            let Some(w_sub) = weights.get(c0 * row_bytes..(c0 + cols) * row_bytes) else {
                return;
            };
            let mut t_tile = 0usize;
            while t_tile < n_tok {
                let t_end = (t_tile + BF16_GEMM_TILE_M).min(n_tok);
                let mut r = 0usize;
                while r + TILE_ROWS_4 <= cols {
                    if let Some(w4) = slice_4_rows(w_sub, r, row_bytes, 0, row_bytes) {
                        let mut lt = t_tile;
                        while lt + BF16_GEMM_REG_NT <= t_end {
                            let o0 = (t0 + lt) * in_cols;
                            if let (Some(x0), Some(x1), Some(x2), Some(x3)) = (
                                x.get(o0..o0 + in_cols),
                                x.get(o0 + in_cols..o0 + 2 * in_cols),
                                x.get(o0 + 2 * in_cols..o0 + 3 * in_cols),
                                x.get(o0 + 3 * in_cols..o0 + 4 * in_cols),
                            ) {
                                let res4 = table.qmm_tile_bf16_f32(w4, [x0, x1, x2, x3]);
                                for (dt, lanes) in res4.iter().enumerate() {
                                    write_or_add_slice(&mut view, lt + dt, r, lanes, true);
                                }
                            }
                            lt += BF16_GEMM_REG_NT;
                        }
                        while lt < t_end {
                            let ot = (t0 + lt) * in_cols;
                            if let Some(xt) = x.get(ot..ot + in_cols) {
                                let lanes = table.qmv_tile_bf16_f32(w4, xt);
                                write_or_add_slice(&mut view, lt, r, &lanes, true);
                            }
                            lt += 1;
                        }
                    }
                    r += TILE_ROWS_4;
                }
                while r < cols {
                    if let Some(w_row) = w_sub.get(r * row_bytes..(r + 1) * row_bytes) {
                        for lt in t_tile..t_end {
                            let ot = (t0 + lt) * in_cols;
                            if let (Some(xt), Some(slot)) = (
                                x.get(ot..ot + in_cols),
                                view.row_mut(lt).and_then(|row| row.get_mut(r)),
                            ) {
                                *slot = table.dot_bf16_f32(w_row, xt);
                            }
                        }
                    }
                    r += 1;
                }
                t_tile = t_end;
            }
        },
    );
}

/// Parallel L2-blocked (`TILE_M = 16`, `4 × 4` `VDPBF16PS` / `BFDOT`) `BF16 × BF16 -> F32` GEMM,
/// 0-ULP bit-identical to per-token [`gemv_bf16_act_tiled`] (`L196.C`).
pub(in crate::strata) fn gemm_bf16_act_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x_bf16: &[u16],
    y: &mut [f32],
) {
    if m < BF16_DEQUANT_GEMM_MIN_M || out_rows == 0 || in_cols == 0 {
        return;
    }
    let row_bytes = in_cols * BF16_ELEM_BYTES;
    let total_y = m.saturating_mul(out_rows);
    let Some(y_active) = y.get_mut(..total_y.min(y.len())) else {
        return;
    };
    let (block_cols, block_rows) = gemm_column_split_dims(out_rows, m, TILE_ROWS_4);
    let table = flm_cpu_kernels::active_table();

    scoped_column_blocks_mut(
        ColumnSplit {
            data: y_active,
            row_len: out_rows,
            block_cols,
            block_rows,
        },
        |_cb, mut view| {
            let (c0, cols, t0, n_tok) =
                (view.col_start(), view.cols(), view.row_start(), view.rows());
            let Some(w_sub) = weights.get(c0 * row_bytes..(c0 + cols) * row_bytes) else {
                return;
            };
            let mut t_tile = 0usize;
            while t_tile < n_tok {
                let t_end = (t_tile + BF16_GEMM_TILE_M).min(n_tok);
                let mut r = 0usize;
                while r + TILE_ROWS_4 <= cols {
                    if let Some(w4) = slice_4_rows(w_sub, r, row_bytes, 0, row_bytes) {
                        let mut lt = t_tile;
                        while lt + BF16_GEMM_REG_NT <= t_end {
                            let o0 = (t0 + lt) * in_cols;
                            if let (Some(x0), Some(x1), Some(x2), Some(x3)) = (
                                x_bf16.get(o0..o0 + in_cols),
                                x_bf16.get(o0 + in_cols..o0 + 2 * in_cols),
                                x_bf16.get(o0 + 2 * in_cols..o0 + 3 * in_cols),
                                x_bf16.get(o0 + 3 * in_cols..o0 + 4 * in_cols),
                            ) {
                                let res4 = table.qmm_tile_bf16_bf16(w4, [x0, x1, x2, x3]);
                                for (dt, lanes) in res4.iter().enumerate() {
                                    write_or_add_slice(&mut view, lt + dt, r, lanes, true);
                                }
                            }
                            lt += BF16_GEMM_REG_NT;
                        }
                        while lt < t_end {
                            let ot = (t0 + lt) * in_cols;
                            if let Some(xt) = x_bf16.get(ot..ot + in_cols) {
                                let lanes = table.qmv_tile_bf16_bf16(w4, xt);
                                write_or_add_slice(&mut view, lt, r, &lanes, true);
                            }
                            lt += 1;
                        }
                    }
                    r += TILE_ROWS_4;
                }
                while r < cols {
                    if let Some(w_row) = w_sub.get(r * row_bytes..(r + 1) * row_bytes) {
                        for lt in t_tile..t_end {
                            let ot = (t0 + lt) * in_cols;
                            if let (Some(xt), Some(slot)) = (
                                x_bf16.get(ot..ot + in_cols),
                                view.row_mut(lt).and_then(|row| row.get_mut(r)),
                            ) {
                                *slot = table.dot_bf16_bf16(w_row, xt);
                            }
                        }
                    }
                    r += 1;
                }
                t_tile = t_end;
            }
        },
    );
}

fn block_f32_rows_serial(
    weights: &[u8],
    row_bytes: usize,
    in_cols: usize,
    is_q4: bool,
    x: &[f32],
    out: &mut [f32],
) {
    if row_bytes == 0 || out.is_empty() {
        out.fill(0.0);
        return;
    }
    let Some(x_in) = x.get(..in_cols) else {
        out.fill(0.0);
        return;
    };
    let table = flm_cpu_kernels::active_table();
    let n_rows = out.len();
    let mut r = 0usize;
    while r + TILE_ROWS_4 <= n_rows {
        if let (Some(w4), Some(dst4)) = (
            slice_4_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_4),
        ) {
            let vals = if is_q4 {
                table.qmv_rows4_q4_0_f32(w4, x_in)
            } else {
                table.qmv_rows4_q8_0_f32(w4, x_in)
            };
            dst4.copy_from_slice(&vals);
        }
        r += TILE_ROWS_4;
    }
    while r < n_rows {
        if let (Some(w_row), Some(slot)) = (
            weights.get(r * row_bytes..(r + 1) * row_bytes),
            out.get_mut(r),
        ) {
            *slot = if is_q4 {
                table.dot_row_q4_0_f32(w_row, x_in)
            } else {
                table.dot_row_q8_0_f32(w_row, x_in)
            };
        }
        r += 1;
    }
}

pub(in crate::strata) fn gemv_block_f32_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    is_q4: bool,
    x: &[f32],
    y: &mut [f32],
) {
    let bpr = in_cols.div_euclid(Q8_BLOCK_ELEMS);
    let row_bytes = bpr
        * if is_q4 {
            BLOCK_Q4_0_RAW_BYTES
        } else {
            BLOCK_Q8_0_RAW_BYTES
        };
    let Some(target) = y.get_mut(..out_rows.min(y.len())) else {
        return;
    };
    if row_bytes == 0 || target.is_empty() {
        target.fill(0.0);
        return;
    }
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes, TILE_ROWS_4);
    if chunk >= target.len() {
        block_f32_rows_serial(weights, row_bytes, in_cols, is_q4, x, target);
        return;
    }
    scoped_chunks_mut(target, chunk, |ci, y_chunk| {
        let start = ci * chunk * row_bytes;
        let len = y_chunk.len() * row_bytes;
        if let Some(w_sub) = weights.get(start..start + len) {
            block_f32_rows_serial(w_sub, row_bytes, in_cols, is_q4, x, y_chunk);
        }
    });
}

pub(in crate::strata) fn gemm_block_f32_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    is_q4: bool,
    x: &[f32],
    y: &mut [f32],
) {
    if m == 0 || out_rows == 0 || in_cols == 0 {
        return;
    }
    if m == 1 {
        gemv_block_f32_tiled(weights, in_cols, out_rows, is_q4, x, y);
        return;
    }
    let bpr = in_cols.div_euclid(Q8_BLOCK_ELEMS);
    let row_bytes = bpr
        * if is_q4 {
            BLOCK_Q4_0_RAW_BYTES
        } else {
            BLOCK_Q8_0_RAW_BYTES
        };
    let total_y = m.saturating_mul(out_rows);
    let Some(y_active) = y.get_mut(..total_y.min(y.len())) else {
        return;
    };
    let (block_cols, block_rows) = gemm_column_split_dims(out_rows, m, TILE_ROWS_4);
    let table = flm_cpu_kernels::active_table();
    scoped_column_blocks_mut(
        ColumnSplit {
            data: y_active,
            row_len: out_rows,
            block_cols,
            block_rows,
        },
        |_cb, mut view| {
            let (c0, cols, t0, n_tok) =
                (view.col_start(), view.cols(), view.row_start(), view.rows());
            let Some(w_sub) = weights.get(c0 * row_bytes..(c0 + cols) * row_bytes) else {
                return;
            };
            let mut t_tile = 0usize;
            while t_tile < n_tok {
                let t_end = (t_tile + BF16_GEMM_TILE_M).min(n_tok);
                let mut r = 0usize;
                while r + TILE_ROWS_4 <= cols {
                    if let Some(w4) = slice_4_rows(w_sub, r, row_bytes, 0, row_bytes) {
                        for lt in t_tile..t_end {
                            let ot = (t0 + lt) * in_cols;
                            if let Some(xt) = x.get(ot..ot + in_cols) {
                                let vals = if is_q4 {
                                    table.qmv_rows4_q4_0_f32(w4, xt)
                                } else {
                                    table.qmv_rows4_q8_0_f32(w4, xt)
                                };
                                write_or_add_slice(&mut view, lt, r, &vals, true);
                            }
                        }
                    }
                    r += TILE_ROWS_4;
                }
                while r < cols {
                    if let Some(w_row) = w_sub.get(r * row_bytes..(r + 1) * row_bytes) {
                        for lt in t_tile..t_end {
                            let ot = (t0 + lt) * in_cols;
                            if let (Some(xt), Some(slot)) = (
                                x.get(ot..ot + in_cols),
                                view.row_mut(lt).and_then(|row| row.get_mut(r)),
                            ) {
                                *slot = if is_q4 {
                                    table.dot_row_q4_0_f32(w_row, xt)
                                } else {
                                    table.dot_row_q8_0_f32(w_row, xt)
                                };
                            }
                        }
                    }
                    r += 1;
                }
                t_tile = t_end;
            }
        },
    );
}

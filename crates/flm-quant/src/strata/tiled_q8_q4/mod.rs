//! Hardware-dispatched tiled `Q8_0`, `Q4_0`, active-group `D`/`U`, `BF16`, and single-barrier
//! fused multi-matrix GEMV/GEMM kernels (`L189.B`, `L195.C`, `L196.C`).

mod bf16_and_f32;
mod multi_gemv;

pub(super) use bf16_and_f32::{
    bf16_act_rows_serial, bf16_rows_serial, gemm_bf16_act_tiled, gemm_bf16_f32_tiled,
    gemm_block_f32_tiled, gemv_bf16_act_tiled, gemv_bf16_f32_tiled, gemv_block_f32_tiled,
};
use bytemuck::{Pod, Zeroable};
use flm_common::parallel_scoped::{
    ColumnBlockMut, ColumnSplit, scoped_chunks_mut, scoped_column_blocks_mut,
};
use flm_cpu_kernels::{BlockQ4_0x8, Q4_0x8Kernel, blocks::BlockQ8_1};
use flm_simd::Q8_BLOCK_ELEMS;
use half::f16;
pub use multi_gemv::{
    HcUpMixSpec, StrataMatvecJob, StrataSharedInput, SwigluPairSpec, gemv_bf16_hc_up_mix,
    gemv_swiglu_pair, matvec_multi_parallel, matvec_multi_parallel_with_epilogue,
    matvec_rows_serial,
};

use super::kernels::{
    BLOCK_Q4_0_RAW_BYTES, BLOCK_Q8_0_RAW_BYTES, MIN_BYTES_PER_GEMV_WORKER,
    strata_gemm_worker_count, strata_worker_count_for_bytes,
};

const BYTES_PER_F16: usize = 2;
const Q4_QS_BYTES: usize = 16;

pub(super) const TILE_ROWS_4: usize = 4;
pub(super) const TILE_ROWS_8: usize = 8;
pub(super) const TILE_K_STRIP_32: usize = 256;
/// L1D-resident K-strip (`64` blocks = `2,048` elems: `8 × 2.1 KiB = 17 KiB` weights +
/// `4 × 2.3 KiB = 9 KiB` activations = `26 KiB < 64 KiB` L1D) for `M >= 4` `Q8_0` batched GEMM.
const Q8_GEMM_K_STRIP: usize = 64;
const Q8_GEMM_TOK_TILE: usize = 4;
const Q4_TILE_K_STRIP: usize = 64;
const MIN_ROWS_PER_GEMM_BLOCK: usize = 8;
const Q4_GEMM_TOK_TILE: usize = 4;
const MIN_TOKEN_ROWS_PER_SPLIT: usize = 4;
const U_ACC_STRIP_ROWS: usize = 64;
/// Target dynamic work-stealing chunks per worker (`2`) so load skew on many-CCD CPUs never
/// leaves a straggler tail while keeping atomic claim cost negligible (`<= 2` `fetch_add`/thread).
const DYNAMIC_CHUNKS_PER_WORKER: usize = 2;

/// Zero-copy 18-byte `Q4_0` wire-format block (`align = 1`) used by 8×4 `Q4_0x8` batched GEMM.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RawQ4_0Wire {
    d: [u8; BYTES_PER_F16],
    qs: [u8; Q4_QS_BYTES],
}

/// Compute alignment-rounded dynamic work-stealing row chunk size for an `M == 1` GEMV (`L196.C`).
///
/// Scales across all physical cores in the global `CpuThreadPool` (e.g. all 64 cores / 8 CCDs on
/// Zen 4) while ensuring each chunk spans at least [`MIN_BYTES_PER_GEMV_WORKER`] where possible so
/// tiny matrices (`inject [4, 10240]`, `alpha [48, 2560]`) never oversubscribe the barrier.
#[inline]
pub(super) fn parallel_chunk_rows_aligned(
    out_rows: usize,
    row_bytes: usize,
    align: usize,
) -> usize {
    let step = align.max(1);
    let total_bytes = out_rows.saturating_mul(row_bytes);
    let workers = strata_worker_count_for_bytes(total_bytes);
    if out_rows <= step || workers <= 1 || row_bytes == 0 {
        return out_rows.max(1);
    }
    let target_chunks = workers.saturating_mul(DYNAMIC_CHUNKS_PER_WORKER);
    let step_eff = if step == TILE_ROWS_8 && out_rows.div_ceil(TILE_ROWS_8) < target_chunks {
        TILE_ROWS_4
    } else {
        step
    };
    let min_rows_for_bw = MIN_BYTES_PER_GEMV_WORKER
        .div_ceil(row_bytes)
        .div_ceil(step_eff)
        .saturating_mul(step_eff)
        .max(step_eff);
    let ideal = out_rows
        .div_ceil(target_chunks)
        .div_ceil(step_eff)
        .saturating_mul(step_eff)
        .max(step_eff);
    let single_wave = out_rows
        .div_ceil(workers)
        .div_ceil(step_eff)
        .saturating_mul(step_eff)
        .max(step_eff);
    ideal.max(min_rows_for_bw.min(single_wave))
}

#[inline]
pub(super) fn gemm_column_split_dims(out_rows: usize, m: usize, align: usize) -> (usize, usize) {
    let workers = strata_gemm_worker_count(m);
    let step = align.max(1);
    if workers <= 1 {
        return (out_rows.max(1), ColumnSplit::<f32>::ALL_ROWS);
    }
    let min_col_block = step.max(MIN_ROWS_PER_GEMM_BLOCK);
    let col_blocks_possible = out_rows.div_ceil(min_col_block);
    if col_blocks_possible >= workers {
        let cols_per_worker = out_rows.div_ceil(workers);
        let block_cols = cols_per_worker
            .div_ceil(step)
            .saturating_mul(step)
            .max(min_col_block);
        (block_cols, ColumnSplit::<f32>::ALL_ROWS)
    } else {
        let block_cols = min_col_block.min(out_rows.max(1));
        let col_strips = out_rows.div_ceil(block_cols).max(1);
        let row_splits = workers.div_ceil(col_strips).max(1);
        let block_rows = m.div_ceil(row_splits).max(MIN_TOKEN_ROWS_PER_SPLIT);
        (block_cols, block_rows)
    }
}

#[inline]
pub(super) fn cast_wire_rows<T: Pod>(raw: &[u8], expected_blocks: usize) -> &[T] {
    let byte_len = expected_blocks.saturating_mul(size_of::<T>());
    match raw.get(..byte_len) {
        Some(sub) => bytemuck::cast_slice(sub),
        None => &[],
    }
}

#[inline]
pub(super) fn slice_8_rows(
    weights: &[u8],
    row_base: usize,
    row_bytes: usize,
    sub_lo: usize,
    sub_len: usize,
) -> Option<[&[u8]; TILE_ROWS_8]> {
    let base = row_base * row_bytes + sub_lo;
    Some([
        weights.get(base..base + sub_len)?,
        weights.get(base + row_bytes..base + row_bytes + sub_len)?,
        weights.get(base + 2 * row_bytes..base + 2 * row_bytes + sub_len)?,
        weights.get(base + 3 * row_bytes..base + 3 * row_bytes + sub_len)?,
        weights.get(base + 4 * row_bytes..base + 4 * row_bytes + sub_len)?,
        weights.get(base + 5 * row_bytes..base + 5 * row_bytes + sub_len)?,
        weights.get(base + 6 * row_bytes..base + 6 * row_bytes + sub_len)?,
        weights.get(base + 7 * row_bytes..base + 7 * row_bytes + sub_len)?,
    ])
}

#[inline]
pub(super) fn slice_4_rows(
    weights: &[u8],
    row_base: usize,
    row_bytes: usize,
    sub_lo: usize,
    sub_len: usize,
) -> Option<[&[u8]; TILE_ROWS_4]> {
    let base = row_base * row_bytes + sub_lo;
    Some([
        weights.get(base..base + sub_len)?,
        weights.get(base + row_bytes..base + row_bytes + sub_len)?,
        weights.get(base + 2 * row_bytes..base + 2 * row_bytes + sub_len)?,
        weights.get(base + 3 * row_bytes..base + 3 * row_bytes + sub_len)?,
    ])
}

/// Zero-copy 8-row prefetched `Q8_0 × Q8_1 -> F32` serial slice sweep (`L196.C`).
pub(super) fn q8_0_rows_serial(weights: &[u8], bpr: usize, x_q8_1: &[BlockQ8_1], out: &mut [f32]) {
    let n_rows = out.len();
    let row_bytes = bpr * BLOCK_Q8_0_RAW_BYTES;
    if n_rows == 0 || row_bytes == 0 {
        out.fill(0.0);
        return;
    }
    let Some(xs) = x_q8_1.get(..bpr) else {
        out.fill(0.0);
        return;
    };
    let table = flm_cpu_kernels::active_table();
    let mut r = 0usize;
    while r + TILE_ROWS_8 <= n_rows {
        if let (Some(rows8), Some(dst8)) = (
            slice_8_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_8),
        ) {
            dst8.copy_from_slice(&table.qmv_rows8_q8_0_q8_1(rows8, xs));
        }
        r += TILE_ROWS_8;
    }
    if r + TILE_ROWS_4 <= n_rows {
        if let (Some(rows4), Some(dst4)) = (
            slice_4_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_4),
        ) {
            dst4.copy_from_slice(&table.qmv_rows4_q8_0_q8_1(rows4, xs));
        }
        r += TILE_ROWS_4;
    }
    while r < n_rows {
        if let (Some(w_row), Some(slot)) = (
            weights.get(r * row_bytes..(r + 1) * row_bytes),
            out.get_mut(r),
        ) {
            *slot = table.dot_row_q8_0_q8_1(w_row, xs);
        }
        r += 1;
    }
}

/// Parallel hardware-dispatched 8-row prefetched `Q8_0 × Q8_1 -> F32` GEMV (`L189.B`, `L196.C`).
pub(super) fn gemv_q8_0_q8_1_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    let bpr = in_cols.div_euclid(Q8_BLOCK_ELEMS);
    let row_bytes = bpr * BLOCK_Q8_0_RAW_BYTES;
    let Some(target) = y.get_mut(..out_rows.min(y.len())) else {
        return;
    };
    if row_bytes == 0 || target.is_empty() {
        target.fill(0.0);
        return;
    }
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes, TILE_ROWS_8);
    if chunk >= target.len() {
        q8_0_rows_serial(weights, bpr, x_q8_1, target);
        return;
    }
    scoped_chunks_mut(target, chunk, |ci, y_chunk| {
        let start = ci * chunk * row_bytes;
        let len = y_chunk.len() * row_bytes;
        if let Some(w_sub) = weights.get(start..start + len) {
            q8_0_rows_serial(w_sub, bpr, x_q8_1, y_chunk);
        }
    });
}

#[inline]
pub(super) fn write_or_add_slice(
    view: &mut ColumnBlockMut<'_, f32>,
    local_t: usize,
    col_off: usize,
    src: &[f32],
    first_strip: bool,
) {
    if let Some(dst) = view
        .row_mut(local_t)
        .and_then(|row| row.get_mut(col_off..col_off + src.len()))
    {
        if first_strip {
            dst.copy_from_slice(src);
        } else {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d += v;
            }
        }
    }
}

#[inline]
fn load_tile4x4_from_view(
    view: &mut ColumnBlockMut<'_, f32>,
    lt_base: usize,
    col_off: usize,
) -> [[f32; TILE_ROWS_4]; Q8_GEMM_TOK_TILE] {
    let mut acc = [[0.0f32; TILE_ROWS_4]; Q8_GEMM_TOK_TILE];
    for (dt, slot) in acc.iter_mut().enumerate() {
        if let Some(src) = view
            .row_mut(lt_base + dt)
            .and_then(|row| row.get(col_off..col_off + TILE_ROWS_4))
        {
            slot.copy_from_slice(src);
        }
    }
    acc
}

#[inline]
fn store_tile4x4_to_view(
    view: &mut ColumnBlockMut<'_, f32>,
    lt_base: usize,
    col_off: usize,
    acc: &[[f32; TILE_ROWS_4]; Q8_GEMM_TOK_TILE],
) {
    for (dt, vals) in acc.iter().enumerate() {
        if let Some(dst) = view
            .row_mut(lt_base + dt)
            .and_then(|row| row.get_mut(col_off..col_off + TILE_ROWS_4))
        {
            dst.copy_from_slice(vals);
        }
    }
}

#[derive(Clone, Copy)]
struct Q8StripCtx<'a> {
    x_q8_1: &'a [BlockQ8_1],
    t0: usize,
    n_quads: usize,
    bpr: usize,
    kb: usize,
    take: usize,
    first_strip: bool,
}

#[inline]
fn gemm_q8_0_rows4_quads(
    table: &flm_cpu_kernels::CpuKernelTable,
    rows4: [&[u8]; TILE_ROWS_4],
    ctx: Q8StripCtx<'_>,
    col_off: usize,
    view: &mut ColumnBlockMut<'_, f32>,
) {
    for q in 0..ctx.n_quads {
        let lt = q * Q8_GEMM_TOK_TILE;
        let b0 = (ctx.t0 + lt) * ctx.bpr + ctx.kb;
        if let (Some(x0), Some(x1), Some(x2), Some(x3)) = (
            ctx.x_q8_1.get(b0..b0 + ctx.take),
            ctx.x_q8_1.get(b0 + ctx.bpr..b0 + ctx.bpr + ctx.take),
            ctx.x_q8_1
                .get(b0 + 2 * ctx.bpr..b0 + 2 * ctx.bpr + ctx.take),
            ctx.x_q8_1
                .get(b0 + 3 * ctx.bpr..b0 + 3 * ctx.bpr + ctx.take),
        ) {
            let mut acc = if ctx.first_strip {
                [[0.0f32; TILE_ROWS_4]; Q8_GEMM_TOK_TILE]
            } else {
                load_tile4x4_from_view(view, lt, col_off)
            };
            table.qmm_rows4_tok4_q8_0_q8_1_acc(rows4, [x0, x1, x2, x3], &mut acc);
            store_tile4x4_to_view(view, lt, col_off, &acc);
        }
    }
}

/// Parallel zero-transpose register-blocked 4×4 L1D-tiled `Q8_0 × Q8_1 -> F32` GEMM (`L189.B`, `L196.C`).
pub(super) fn gemm_q8_0_q8_1_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    if m == 0 || out_rows == 0 || in_cols == 0 {
        return;
    }
    if m == 1 {
        gemv_q8_0_q8_1_tiled(weights, in_cols, out_rows, x_q8_1, y);
        return;
    }
    let bpr = in_cols.div_euclid(Q8_BLOCK_ELEMS);
    let row_bytes = bpr * BLOCK_Q8_0_RAW_BYTES;
    let total_y = m.saturating_mul(out_rows);
    let Some(y_active) = y.get_mut(..total_y.min(y.len())) else {
        return;
    };
    let (block_cols, block_rows) = gemm_column_split_dims(out_rows, m, TILE_ROWS_8);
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
            let n_quads = n_tok.div_euclid(Q8_GEMM_TOK_TILE);
            let tail_tok_start = n_quads * Q8_GEMM_TOK_TILE;
            let mut r = 0usize;
            while r + TILE_ROWS_8 <= cols {
                if n_quads > 0 {
                    let mut kb = 0usize;
                    let mut first_strip = true;
                    while kb < bpr {
                        let take = (bpr - kb).min(Q8_GEMM_K_STRIP);
                        let sub_lo = kb * BLOCK_Q8_0_RAW_BYTES;
                        let sub_len = take * BLOCK_Q8_0_RAW_BYTES;
                        let strip_ctx = Q8StripCtx {
                            x_q8_1,
                            t0,
                            n_quads,
                            bpr,
                            kb,
                            take,
                            first_strip,
                        };
                        if let Some(lo4) = slice_4_rows(w_sub, r, row_bytes, sub_lo, sub_len) {
                            gemm_q8_0_rows4_quads(table, lo4, strip_ctx, r, &mut view);
                        }
                        if let Some(hi4) =
                            slice_4_rows(w_sub, r + TILE_ROWS_4, row_bytes, sub_lo, sub_len)
                        {
                            gemm_q8_0_rows4_quads(
                                table,
                                hi4,
                                strip_ctx,
                                r + TILE_ROWS_4,
                                &mut view,
                            );
                        }
                        first_strip = false;
                        kb += take;
                    }
                }
                if tail_tok_start < n_tok {
                    let mut kb = 0usize;
                    let mut first_strip = true;
                    while kb < bpr {
                        let take = (bpr - kb).min(TILE_K_STRIP_32);
                        let sub_lo = kb * BLOCK_Q8_0_RAW_BYTES;
                        let sub_len = take * BLOCK_Q8_0_RAW_BYTES;
                        if let Some(rows8) = slice_8_rows(w_sub, r, row_bytes, sub_lo, sub_len) {
                            for local_t in tail_tok_start..n_tok {
                                let tok_off = (t0 + local_t) * bpr + kb;
                                if let Some(xs) = x_q8_1.get(tok_off..tok_off + take) {
                                    let vals = table.qmv_rows8_q8_0_q8_1(rows8, xs);
                                    write_or_add_slice(&mut view, local_t, r, &vals, first_strip);
                                }
                            }
                        }
                        first_strip = false;
                        kb += take;
                    }
                }
                r += TILE_ROWS_8;
            }
            if r + TILE_ROWS_4 <= cols {
                if n_quads > 0 {
                    let mut kb = 0usize;
                    let mut first_strip = true;
                    while kb < bpr {
                        let take = (bpr - kb).min(Q8_GEMM_K_STRIP);
                        let sub_lo = kb * BLOCK_Q8_0_RAW_BYTES;
                        let sub_len = take * BLOCK_Q8_0_RAW_BYTES;
                        let strip_ctx = Q8StripCtx {
                            x_q8_1,
                            t0,
                            n_quads,
                            bpr,
                            kb,
                            take,
                            first_strip,
                        };
                        if let Some(rows4) = slice_4_rows(w_sub, r, row_bytes, sub_lo, sub_len) {
                            gemm_q8_0_rows4_quads(table, rows4, strip_ctx, r, &mut view);
                        }
                        first_strip = false;
                        kb += take;
                    }
                }
                if tail_tok_start < n_tok {
                    let mut kb = 0usize;
                    let mut first_strip = true;
                    while kb < bpr {
                        let take = (bpr - kb).min(TILE_K_STRIP_32);
                        let sub_lo = kb * BLOCK_Q8_0_RAW_BYTES;
                        let sub_len = take * BLOCK_Q8_0_RAW_BYTES;
                        if let Some(rows4) = slice_4_rows(w_sub, r, row_bytes, sub_lo, sub_len) {
                            for local_t in tail_tok_start..n_tok {
                                let tok_off = (t0 + local_t) * bpr + kb;
                                if let Some(xs) = x_q8_1.get(tok_off..tok_off + take) {
                                    let vals = table.qmv_rows4_q8_0_q8_1(rows4, xs);
                                    write_or_add_slice(&mut view, local_t, r, &vals, first_strip);
                                }
                            }
                        }
                        first_strip = false;
                        kb += take;
                    }
                }
                r += TILE_ROWS_4;
            }
            while r < cols {
                if let Some(w_row) = w_sub.get(r * row_bytes..(r + 1) * row_bytes) {
                    for local_t in 0..n_tok {
                        let tok_off = (t0 + local_t) * bpr;
                        if let (Some(xs), Some(slot)) = (
                            x_q8_1.get(tok_off..tok_off + bpr),
                            view.row_mut(local_t).and_then(|row| row.get_mut(r)),
                        ) {
                            *slot = table.dot_row_q8_0_q8_1(w_row, xs);
                        }
                    }
                }
                r += 1;
            }
        },
    );
}

#[inline]
fn pack_q4_0x8_strip(
    wires: &[RawQ4_0Wire],
    bpr: usize,
    row_base: usize,
    row_count: usize,
    kb: usize,
    dst: &mut [BlockQ4_0x8],
) {
    let take = dst.len();
    dst.fill(BlockQ4_0x8::ZERO);
    for lane in 0..row_count.min(TILE_ROWS_8) {
        let start = (row_base + lane) * bpr + kb;
        if let Some(row_slice) = wires.get(start..start + take) {
            for (blk_out, wire) in dst.iter_mut().zip(row_slice.iter()) {
                blk_out.set_row(lane, f16::from_bits(u16::from_le_bytes(wire.d)), &wire.qs);
            }
        }
    }
}

/// Zero-copy 8-row prefetched `Q4_0 × Q8_1 -> F32` serial slice sweep (`L196.C`).
pub(super) fn q4_0_rows_serial(weights: &[u8], bpr: usize, x_q8_1: &[BlockQ8_1], out: &mut [f32]) {
    let n_rows = out.len();
    let row_bytes = bpr * BLOCK_Q4_0_RAW_BYTES;
    if n_rows == 0 || row_bytes == 0 {
        out.fill(0.0);
        return;
    }
    let Some(xs) = x_q8_1.get(..bpr) else {
        out.fill(0.0);
        return;
    };
    let table = flm_cpu_kernels::active_table();
    let mut r = 0usize;
    while r + TILE_ROWS_8 <= n_rows {
        if let (Some(rows8), Some(dst8)) = (
            slice_8_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_8),
        ) {
            dst8.copy_from_slice(&table.qmv_rows8_q4_0_q8_1(rows8, xs));
        }
        r += TILE_ROWS_8;
    }
    if r + TILE_ROWS_4 <= n_rows {
        if let (Some(rows4), Some(dst4)) = (
            slice_4_rows(weights, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_4),
        ) {
            dst4.copy_from_slice(&table.qmv_rows4_q4_0_q8_1(rows4, xs));
        }
        r += TILE_ROWS_4;
    }
    while r < n_rows {
        if let (Some(w_row), Some(slot)) = (
            weights.get(r * row_bytes..(r + 1) * row_bytes),
            out.get_mut(r),
        ) {
            *slot = table.dot_row_q4_0_q8_1(w_row, xs);
        }
        r += 1;
    }
}

/// Parallel hardware-dispatched 8-row prefetched `Q4_0 × Q8_1 -> F32` GEMV (`L189.B`, `L196.C`).
pub(super) fn gemv_q4_0_q8_1_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    let bpr = in_cols.div_euclid(Q8_BLOCK_ELEMS);
    let row_bytes = bpr * BLOCK_Q4_0_RAW_BYTES;
    let Some(target) = y.get_mut(..out_rows.min(y.len())) else {
        return;
    };
    if row_bytes == 0 || target.is_empty() {
        target.fill(0.0);
        return;
    }
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes, TILE_ROWS_8);
    if chunk >= target.len() {
        q4_0_rows_serial(weights, bpr, x_q8_1, target);
        return;
    }
    scoped_chunks_mut(target, chunk, |ci, y_chunk| {
        let start = ci * chunk * row_bytes;
        let len = y_chunk.len() * row_bytes;
        if let Some(w_sub) = weights.get(start..start + len) {
            q4_0_rows_serial(w_sub, bpr, x_q8_1, y_chunk);
        }
    });
}

/// Parallel zero-transpose 8×4 `Q4_0x8` GEMM (`AVX-512 VNNI` / `ARM64 NEON DotProd/I8MM`, `L189.B`).
pub(super) fn gemm_q4_0_q8_1_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    if m == 0 || out_rows == 0 || in_cols == 0 {
        return;
    }
    if m == 1 {
        gemv_q4_0_q8_1_tiled(weights, in_cols, out_rows, x_q8_1, y);
        return;
    }
    let bpr = in_cols.div_euclid(Q8_BLOCK_ELEMS);
    let row_bytes = bpr * BLOCK_Q4_0_RAW_BYTES;
    let total_y = m.saturating_mul(out_rows);
    let Some(y_active) = y.get_mut(..total_y.min(y.len())) else {
        return;
    };
    let (block_cols, block_rows) = gemm_column_split_dims(out_rows, m, TILE_ROWS_8);
    let kernel = Q4_0x8Kernel::active();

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
            let wires = cast_wire_rows::<RawQ4_0Wire>(w_sub, cols * bpr);
            let mut packed = [BlockQ4_0x8::ZERO; Q4_TILE_K_STRIP];
            let mut r = 0usize;
            while r < cols {
                let rows_here = (cols - r).min(TILE_ROWS_8);
                let mut kb = 0usize;
                let mut first_strip = true;
                while kb < bpr {
                    let take = (bpr - kb).min(Q4_TILE_K_STRIP);
                    let Some(strip) = packed.get_mut(..take) else {
                        break;
                    };
                    pack_q4_0x8_strip(wires, bpr, r, rows_here, kb, strip);
                    let mut lt = 0usize;
                    while lt + Q4_GEMM_TOK_TILE <= n_tok {
                        let b0 = (t0 + lt) * bpr + kb;
                        if let (Some(x0), Some(x1), Some(x2), Some(x3)) = (
                            x_q8_1.get(b0..b0 + take),
                            x_q8_1.get(b0 + bpr..b0 + bpr + take),
                            x_q8_1.get(b0 + 2 * bpr..b0 + 2 * bpr + take),
                            x_q8_1.get(b0 + 3 * bpr..b0 + 3 * bpr + take),
                        ) {
                            let res4 = kernel.gemm(strip, [x0, x1, x2, x3]);
                            for (dt, lanes) in res4.iter().enumerate() {
                                if let Some(src) = lanes.get(..rows_here) {
                                    write_or_add_slice(&mut view, lt + dt, r, src, first_strip);
                                }
                            }
                        }
                        lt += Q4_GEMM_TOK_TILE;
                    }
                    while lt < n_tok {
                        let bt = (t0 + lt) * bpr + kb;
                        if let Some(xt) = x_q8_1.get(bt..bt + take) {
                            let [lanes] = kernel.gemm(strip, [xt]);
                            if let Some(src) = lanes.get(..rows_here) {
                                write_or_add_slice(&mut view, lt, r, src, first_strip);
                            }
                        }
                        lt += 1;
                    }
                    first_strip = false;
                    kb += take;
                }
                r += rows_here;
            }
        },
    );
}

/// Fused single-barrier active-group down-projection `xl[a] = (D[g_a] @ x) * inv_scale` (`L189.B`, `L196.C`).
pub(super) fn gemv_active_groups_d_tiled(
    d_slices: &[&[u8]],
    in_cols: usize,
    ell: usize,
    is_q4: bool,
    x_q8_1: &[BlockQ8_1],
    inv_scale: Option<&[f32]>,
    out_packed: &mut [f32],
) {
    let n_act = d_slices.len();
    if n_act == 0 || in_cols == 0 || ell == 0 {
        return;
    }
    let bpr = in_cols.div_euclid(Q8_BLOCK_ELEMS);
    let blk_bytes = if is_q4 {
        BLOCK_Q4_0_RAW_BYTES
    } else {
        BLOCK_Q8_0_RAW_BYTES
    };
    let row_bytes = bpr * blk_bytes;
    let total_rows = n_act * ell;
    let Some(target) = out_packed.get_mut(..total_rows.min(out_packed.len())) else {
        return;
    };
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes, TILE_ROWS_8);
    scoped_chunks_mut(target, chunk, |ci, dst_chunk| {
        let mut global_r = ci * chunk;
        let mut cursor = 0usize;
        while cursor < dst_chunk.len() {
            let a = global_r.div_euclid(ell);
            let r_in_g = global_r % ell;
            let take = (ell - r_in_g).min(dst_chunk.len() - cursor);
            if let (Some(d_mat), Some(dst_sub)) =
                (d_slices.get(a), dst_chunk.get_mut(cursor..cursor + take))
                && let Some(w_sub) = d_mat.get(r_in_g * row_bytes..(r_in_g + take) * row_bytes)
            {
                if is_q4 {
                    q4_0_rows_serial(w_sub, bpr, x_q8_1, dst_sub);
                } else {
                    q8_0_rows_serial(w_sub, bpr, x_q8_1, dst_sub);
                }
                if let Some(inv_slice) = inv_scale.and_then(|s| s.get(r_in_g..r_in_g + take)) {
                    for (val, &inv) in dst_sub.iter_mut().zip(inv_slice.iter()) {
                        *val *= inv;
                    }
                }
            }
            global_r += take;
            cursor += take;
        }
    });
}

/// Fused single-barrier active-group up-projection `out[r] = sum_a dot(U[g_a, r], yl_q8_1[a])` (`L189.B`, `L196.C`).
pub(super) fn gemv_active_groups_u_tiled(
    u_slices: &[&[u8]],
    ell: usize,
    out_rows: usize,
    is_q4: bool,
    yl_packed_q8_1: &[BlockQ8_1],
    out: &mut [f32],
) {
    let n_act = u_slices.len();
    let Some(target) = out.get_mut(..out_rows.min(out.len())) else {
        return;
    };
    if n_act == 0 || ell == 0 || target.is_empty() {
        target.fill(0.0);
        return;
    }
    let bpr = ell.div_euclid(Q8_BLOCK_ELEMS);
    let blk_bytes = if is_q4 {
        BLOCK_Q4_0_RAW_BYTES
    } else {
        BLOCK_Q8_0_RAW_BYTES
    };
    let row_bytes = bpr * blk_bytes;
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes * n_act, TILE_ROWS_8);
    scoped_chunks_mut(target, chunk, |ci, dst_chunk| {
        let r_start = ci * chunk;
        let mut tmp_strip = [0.0f32; U_ACC_STRIP_ROWS];
        let mut local_r = 0usize;
        while local_r < dst_chunk.len() {
            let take = (dst_chunk.len() - local_r).min(U_ACC_STRIP_ROWS);
            let abs_r = r_start + local_r;
            let byte_lo = abs_r * row_bytes;
            let byte_hi = (abs_r + take) * row_bytes;
            let (Some(dst_sub), Some(tmp_sub)) = (
                dst_chunk.get_mut(local_r..local_r + take),
                tmp_strip.get_mut(..take),
            ) else {
                break;
            };
            let mut first = true;
            for (u_mat, yl_a) in u_slices.iter().zip(yl_packed_q8_1.chunks_exact(bpr)) {
                let Some(w_sub) = u_mat.get(byte_lo..byte_hi) else {
                    continue;
                };
                if first {
                    if is_q4 {
                        q4_0_rows_serial(w_sub, bpr, yl_a, dst_sub);
                    } else {
                        q8_0_rows_serial(w_sub, bpr, yl_a, dst_sub);
                    }
                    first = false;
                } else {
                    if is_q4 {
                        q4_0_rows_serial(w_sub, bpr, yl_a, tmp_sub);
                    } else {
                        q8_0_rows_serial(w_sub, bpr, yl_a, tmp_sub);
                    }
                    for (dst, &val) in dst_sub.iter_mut().zip(tmp_sub.iter()) {
                        *dst += val;
                    }
                }
            }
            if first {
                dst_sub.fill(0.0);
            }
            local_r += take;
        }
    });
}

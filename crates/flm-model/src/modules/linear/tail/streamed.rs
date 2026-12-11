//! Row-chunked CPU forward for weights read through a positional-read (non-`mmap`) source.
//!
//! On iOS without the `extended-virtual-addressing` entitlement, dense checkpoints such as
//! `Meta-Llama-3.1-8B-Instruct-4bit` and `Qwen3.5-9B-MLX-4bit` cannot be mapped, so every
//! projection streams its rows through bounded per-thread scratch buffers. Activations `x_batch`
//! are quantized into [`flm_quant::BlockQ8_1`] **once** per projection (or once across an entire
//! [`QuantLinear::forward_group`] group), and both decode (`num_tokens == 1`) and prefill
//! (`num_tokens > 1`) dynamically claim fine-grained row blocks across the CPU pool so fast P-cores
//! never stall behind slower E-cores on heterogeneous mobile `SoCs`.

use flm_common::parallel_scoped::{
    ColumnBlockMut, ColumnSplit, scoped_chunks_mut, scoped_column_block_groups_mut,
    scoped_column_blocks_mut,
};
use flm_quant::{BlockQ8_1, QuantizedMatrix, QuantizedShape};
use flm_simd::Int8DotIsa;

use super::{
    ERR_INPUT_DIM_MISMATCH, ERR_OUTPUT_DIM_MISMATCH, ERR_QMV_FAILED, ERR_ROW_BOUNDS, QuantLinear,
};
use crate::constants::NIBBLES_PER_U32;

/// Byte budget for one streamed chunk of quantized weights + `bf16` scales + biases read from a
/// positional-read (non-`mmap`) source. Sizing chunks by bytes rather than rows keeps the
/// working set cache-resident for any `in_features` and bounds per-thread scratch memory, so
/// CPU forward never materializes the full matrix on the heap (`QuantBuffer::fallback`).
pub(super) const STREAMED_CHUNK_BUDGET_BYTES: usize = 2 << 20;
/// Smallest row count worth splitting across the CPU pool.
const PARALLEL_MIN_ROWS: usize = 64;
/// Smallest `in_features` worth splitting across the CPU pool.
const PARALLEL_MIN_IN_FEATURES: usize = 256;
/// Minimum rows per dynamically claimed parallel block so each `pread` spans multiple pages.
const MIN_PARALLEL_BLOCK_ROWS: usize = 64;
/// Output rows per kernel tile; parallel row blocks are multiples of it.
const ROW_TILE: usize = 4;
/// Dynamic row blocks per pool thread for both decode and prefill so heterogeneous P+E cores
/// (e.g. 2P + 4E on Apple A-series) self-balance via atomic block claiming without tail stalls.
const BLOCKS_PER_THREAD: usize = 4;
/// Token chunk size for parallel `BlockQ8_1` activation quantization during prefill.
const QUANT_TOKENS_PER_CHUNK: usize = 8;

/// Reusable per-thread weight/output staging buffers for [`QuantLinear::forward_rows_streamed`].
#[derive(Default)]
struct StreamedScratch {
    w: Vec<u32>,
    s: Vec<half::bf16>,
    b: Vec<half::bf16>,
    out: Vec<f32>,
}

impl StreamedScratch {
    const EMPTY: Self = Self {
        w: Vec::new(),
        s: Vec::new(),
        b: Vec::new(),
        out: Vec::new(),
    };

    /// Grow (never shrink) every buffer to at least the requested lengths.
    fn reserve(&mut self, w_len: usize, g_len: usize, out_len: usize) {
        if self.w.len() < w_len {
            self.w.resize(w_len, 0);
        }
        if self.s.len() < g_len {
            self.s.resize(g_len, half::bf16::ZERO);
        }
        if self.b.len() < g_len {
            self.b.resize(g_len, half::bf16::ZERO);
        }
        if self.out.len() < out_len {
            self.out.resize(out_len, 0.0);
        }
    }
}

/// Reusable per-call activation quantization / group-sum scratch shared across worker threads.
#[derive(Default)]
struct StreamedActScratch {
    q8: Vec<BlockQ8_1>,
    sums: Vec<f32>,
}

impl StreamedActScratch {
    const EMPTY: Self = Self {
        q8: Vec::new(),
        sums: Vec::new(),
    };
}

thread_local! {
    /// `Cell` take/set (not `RefCell`) so a re-entrant call — e.g. a work-stealing pool running
    /// another projection on this thread mid-`qmv` — gets fresh buffers instead of panicking.
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static STREAMED_SCRATCH: std::cell::Cell<StreamedScratch> =
        const { std::cell::Cell::new(StreamedScratch::EMPTY) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static STREAMED_ACT_SCRATCH: std::cell::Cell<StreamedActScratch> =
        const { std::cell::Cell::new(StreamedActScratch::EMPTY) };
}

/// Precomputed activation representation shared across all row chunks and worker threads.
#[derive(Clone, Copy)]
enum PreparedStreamedAct<'a> {
    Q8(&'a [BlockQ8_1], Int8DotIsa),
    FloatSums(&'a [f32]),
}

fn with_prepared_streamed_act<R>(
    x_batch: &[f32],
    in_features: usize,
    group_size: usize,
    num_tokens: usize,
    body: impl FnOnce(PreparedStreamedAct<'_>) -> R,
) -> R {
    let probe_shape = QuantizedShape {
        out_features: ROW_TILE,
        in_features,
        group_size,
    };
    let use_q8 = flm_quant::q8_act::should_dispatch_q8_act(probe_shape);
    STREAMED_ACT_SCRATCH.with(|cell| {
        let mut act = cell.take();
        let res = if use_q8 {
            let blocks_per_row = BlockQ8_1::blocks_for_len(in_features);
            let total_blocks = num_tokens.saturating_mul(blocks_per_row);
            if act.q8.len() < total_blocks {
                act.q8.resize(total_blocks, BlockQ8_1::zeroed());
            }
            let q8_slice = match act.q8.get_mut(..total_blocks) {
                Some(slice) => slice,
                None => &mut [],
            };
            if num_tokens <= QUANT_TOKENS_PER_CHUNK
                || flm_common::parallelism::active_parallel_scopes() != 0
            {
                for (x_tok, q8_tok) in x_batch
                    .chunks_exact(in_features)
                    .zip(q8_slice.chunks_exact_mut(blocks_per_row))
                    .take(num_tokens)
                {
                    flm_quant::q8_act::quantize_row_q8_1(x_tok, q8_tok);
                }
            } else {
                let chunk_blocks = QUANT_TOKENS_PER_CHUNK * blocks_per_row;
                scoped_chunks_mut(q8_slice, chunk_blocks, |chunk_idx, q8_chunk| {
                    let first_elem = chunk_idx * QUANT_TOKENS_PER_CHUNK * in_features;
                    let x_chunk = match x_batch.get(first_elem..) {
                        Some(slice) => slice,
                        None => &[],
                    };
                    for (x_tok, q8_tok) in x_chunk
                        .chunks_exact(in_features)
                        .zip(q8_chunk.chunks_exact_mut(blocks_per_row))
                    {
                        flm_quant::q8_act::quantize_row_q8_1(x_tok, q8_tok);
                    }
                });
            }
            body(PreparedStreamedAct::Q8(q8_slice, Int8DotIsa::detect()))
        } else {
            let groups_per_row = probe_shape.groups_per_row();
            let total_sums = num_tokens.saturating_mul(groups_per_row);
            if act.sums.len() < total_sums {
                act.sums.resize(total_sums, 0.0);
            }
            let sums_slice = match act.sums.get_mut(..total_sums) {
                Some(slice) => slice,
                None => &mut [],
            };
            for (x_tok, sums_tok) in x_batch
                .chunks_exact(in_features)
                .zip(sums_slice.chunks_exact_mut(groups_per_row))
                .take(num_tokens)
            {
                flm_quant::matmul::compute_x_group_sums(x_tok, in_features, group_size, sums_tok);
            }
            body(PreparedStreamedAct::FloatSums(sums_slice))
        };
        cell.set(act);
        res
    })
}

/// Destination of one streamed row range.
enum StreamedOut<'a> {
    /// `out[tok * stride + row]` for rows relative to the streamed range.
    Strided { out: &'a mut [f32], stride: usize },
    /// One column block of the `[num_tokens, out_features]` output matrix.
    Block(ColumnBlockMut<'a, f32>),
}

impl StreamedOut<'_> {
    /// Rows `row..row + len` (relative to the streamed range) of token `tok`.
    fn token_rows(&mut self, tok: usize, row: usize, len: usize) -> Option<&mut [f32]> {
        match self {
            Self::Strided { out, stride } => {
                let base = tok * *stride + row;
                out.get_mut(base..base + len)
            }
            Self::Block(view) => view.row_mut(tok)?.get_mut(row..row + len),
        }
    }
}

fn parallel_rows_for_total(
    total_rows: usize,
    in_features: usize,
    blocks_per_thread: usize,
) -> Option<usize> {
    if cfg!(target_arch = "wasm32")
        || total_rows < PARALLEL_MIN_ROWS
        || in_features < PARALLEL_MIN_IN_FEATURES
        || flm_common::parallelism::active_parallel_scopes() != 0
    {
        return None;
    }
    let pool_threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
    if pool_threads <= 1 {
        return None;
    }
    let blocks = pool_threads.saturating_mul(blocks_per_thread).max(1);
    let raw_block = total_rows.div_ceil(ROW_TILE).div_ceil(blocks).max(1) * ROW_TILE;
    let block_rows = raw_block.max(MIN_PARALLEL_BLOCK_ROWS.min(total_rows));
    (total_rows > block_rows).then_some(block_rows)
}

impl QuantLinear {
    /// `true` when any host-side weight buffer is backed by a non-mapped source (`FilePreadSource`)
    /// and must be streamed through bounded row chunks instead of a whole-matrix heap copy.
    pub(super) fn can_stream_unmapped_host_rows(&self) -> bool {
        !matches!(self.w_q, super::super::QuantBuffer::DeviceUploaded { .. })
            && (!self.w_q.is_mapped() || !self.scales.is_mapped() || !self.biases.is_mapped())
    }

    /// Rows per streamed chunk so one chunk of weights, scales, biases, and (for multi-token
    /// calls) staged `f32` outputs fits [`STREAMED_CHUNK_BUDGET_BYTES`] (at least one row).
    pub(super) fn streamed_chunk_rows(&self, num_rows: usize, num_tokens: usize) -> usize {
        let words_per_row = self.in_features.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        let staged_per_row = if num_tokens > 1 { num_tokens } else { 0 };
        let row_bytes = words_per_row * size_of::<u32>()
            + 2 * groups_per_row * size_of::<half::bf16>()
            + staged_per_row * size_of::<f32>();
        let max_rows = match STREAMED_CHUNK_BUDGET_BYTES.checked_div(row_bytes) {
            Some(rows) => rows,
            None => num_rows,
        };
        max_rows.clamp(1, num_rows.max(1))
    }

    /// Run [`Self::try_forward_rows_streamed`] with this thread's scratch buffers.
    fn run_streamed(
        &self,
        rows: (usize, usize),
        x_batch: &[f32],
        act: PreparedStreamedAct<'_>,
        num_tokens: usize,
        out: StreamedOut<'_>,
    ) {
        let worker_guard = flm_quant::matmul::enter_matmul_worker();
        STREAMED_SCRATCH.with(|cell| {
            let mut scratch = cell.take();
            if let Err(err) =
                self.try_forward_rows_streamed(&mut scratch, rows, x_batch, act, num_tokens, out)
            {
                tracing::error!("{ERR_QMV_FAILED}: {err}");
            }
            cell.set(scratch);
        });
        drop(worker_guard);
    }

    /// Grouped streamed execution for projections sharing `x_batch` (`q`/`k`/`v`, `gate`/`up`, `b`/`g`).
    ///
    /// Quantizes `x_batch` once and dispatches all `N` projections in a single dynamic pool scope.
    /// Returns `false` (doing nothing) when any projection is not an unmapped streamed layer with
    /// matching `(in_features, group_size)`.
    pub(super) fn try_forward_group_streamed<const N: usize>(
        projs: [&Self; N],
        x_batch: &[f32],
        num_tokens: usize,
        outs: [&mut [f32]; N],
    ) -> bool {
        let Some(first) = projs.first() else {
            return true;
        };
        let (in_features, group_size) = (first.in_features, first.group_size);
        if !projs.iter().all(|p| {
            p.repacked_tile_4x8().is_none()
                && p.can_stream_unmapped_host_rows()
                && p.in_features == in_features
                && p.group_size == group_size
                && p.out_features > 0
        }) {
            return false;
        }
        for (proj, out) in projs.iter().zip(&outs) {
            assert_eq!(
                x_batch.len(),
                num_tokens.saturating_mul(proj.in_features),
                "{ERR_INPUT_DIM_MISMATCH}"
            );
            assert_eq!(
                out.len(),
                num_tokens.saturating_mul(proj.out_features),
                "{ERR_OUTPUT_DIM_MISMATCH}"
            );
        }
        if num_tokens == 0 || in_features == 0 {
            return true;
        }
        let logical_calls = match u64::try_from(N) {
            Ok(val) => val,
            Err(err) => {
                tracing::debug!(error = %err, "streamed group size exceeds u64::MAX");
                u64::MAX
            }
        };
        if num_tokens == 1 {
            flm_quant::matmul::record_qmv_invocations(logical_calls);
        } else {
            flm_quant::matmul::record_qmm_invocations(logical_calls);
        }

        let total_rows: usize = projs.iter().map(|p| p.out_features).sum();
        with_prepared_streamed_act(x_batch, in_features, group_size, num_tokens, |act| {
            if let Some(block_rows) =
                parallel_rows_for_total(total_rows, in_features, BLOCKS_PER_THREAD)
            {
                let mut split_vec = Vec::with_capacity(N);
                for (proj, out) in projs.iter().zip(outs) {
                    split_vec.push(ColumnSplit {
                        data: out,
                        row_len: proj.out_features,
                        block_cols: block_rows.min(proj.out_features),
                        block_rows: ColumnSplit::<f32>::ALL_ROWS,
                    });
                }
                match <[ColumnSplit<'_, f32>; N]>::try_from(split_vec) {
                    Ok(splits) => {
                        scoped_column_block_groups_mut(splits, |split_idx, _col_block, view| {
                            if let Some(proj) = projs.get(split_idx) {
                                let rows = (view.col_start(), view.cols());
                                proj.run_streamed(
                                    rows,
                                    x_batch,
                                    act,
                                    num_tokens,
                                    StreamedOut::Block(view),
                                );
                            }
                        });
                    }
                    Err(unsplit) => {
                        tracing::debug!(
                            len = unsplit.len(),
                            expected = N,
                            "ColumnSplit count mismatch"
                        );
                    }
                }
                return;
            }
            for (proj, out) in projs.iter().zip(outs) {
                proj.run_streamed(
                    (0, proj.out_features),
                    x_batch,
                    act,
                    num_tokens,
                    StreamedOut::Strided {
                        out,
                        stride: proj.out_features,
                    },
                );
            }
        });
        true
    }

    /// Stream rows `start_row..start_row + num_rows` through bounded scratch chunks.
    ///
    /// Writes `out_batch[tok * out_row_stride + (row - start_row)]` for every token in
    /// `x_batch` (`num_tokens * in_features`). Quantizes `x_batch` once per call and splits rows
    /// dynamically across the CPU pool for both decode and prefill.
    pub(super) fn forward_rows_streamed(
        &self,
        start_row: usize,
        num_rows: usize,
        x_batch: &[f32],
        num_tokens: usize,
        out_batch: &mut [f32],
        out_row_stride: usize,
    ) {
        if num_rows == 0 || num_tokens == 0 || self.in_features == 0 {
            return;
        }
        if num_tokens == 1 {
            flm_quant::matmul::record_qmv_invocations(1);
        } else {
            flm_quant::matmul::record_qmm_invocations(1);
        }

        with_prepared_streamed_act(
            x_batch,
            self.in_features,
            self.group_size,
            num_tokens,
            |act| {
                if num_tokens == 1
                    && let Some(block_rows) =
                        parallel_rows_for_total(num_rows, self.in_features, BLOCKS_PER_THREAD)
                    && let Some(out_slice) = out_batch.get_mut(..num_rows)
                {
                    scoped_chunks_mut(out_slice, block_rows, |chunk_idx, out_chunk| {
                        let rows = (start_row + chunk_idx * block_rows, out_chunk.len());
                        let stride = out_chunk.len();
                        self.run_streamed(
                            rows,
                            x_batch,
                            act,
                            1,
                            StreamedOut::Strided {
                                out: out_chunk,
                                stride,
                            },
                        );
                    });
                    return;
                }
                if num_tokens > 1
                    && out_row_stride == num_rows
                    && out_batch.len() == num_tokens * num_rows
                    && let Some(block_rows) =
                        parallel_rows_for_total(num_rows, self.in_features, BLOCKS_PER_THREAD)
                {
                    let split = ColumnSplit {
                        data: out_batch,
                        row_len: num_rows,
                        block_cols: block_rows,
                        block_rows: ColumnSplit::<f32>::ALL_ROWS,
                    };
                    scoped_column_blocks_mut(split, |_block_idx, view| {
                        let rows = (start_row + view.col_start(), view.cols());
                        self.run_streamed(rows, x_batch, act, num_tokens, StreamedOut::Block(view));
                    });
                    return;
                }
                let out = StreamedOut::Strided {
                    out: out_batch,
                    stride: out_row_stride,
                };
                self.run_streamed((start_row, num_rows), x_batch, act, num_tokens, out);
            },
        );
    }

    fn try_forward_rows_streamed(
        &self,
        scratch: &mut StreamedScratch,
        (start_row, num_rows): (usize, usize),
        x_batch: &[f32],
        act: PreparedStreamedAct<'_>,
        num_tokens: usize,
        mut out: StreamedOut<'_>,
    ) -> flm_common::Result<()> {
        let words_per_row = self.in_features.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        let raw_cap = self.streamed_chunk_rows(num_rows, num_tokens);
        let chunk_rows_cap = if raw_cap >= ROW_TILE {
            raw_cap & !(ROW_TILE - 1)
        } else {
            raw_cap
        };
        let staged_len = if num_tokens > 1 {
            num_tokens * chunk_rows_cap
        } else {
            0
        };
        scratch.reserve(
            chunk_rows_cap * words_per_row,
            chunk_rows_cap * groups_per_row,
            staged_len,
        );
        let StreamedScratch {
            w: w_chunk,
            s: s_chunk,
            b: b_chunk,
            out: staged_out,
        } = scratch;
        let out_of_bounds = || flm_common::Error::Tensor(ERR_ROW_BOUNDS.to_owned());

        let mut row_offset = 0usize;
        while row_offset < num_rows {
            let chunk_rows = (num_rows - row_offset).min(chunk_rows_cap);
            let abs_row = start_row + row_offset;
            let w_words = chunk_rows * words_per_row;
            let g_elems = chunk_rows * groups_per_row;
            let w_start = abs_row * words_per_row;
            let g_start = abs_row * groups_per_row;
            let w_dst = w_chunk.get_mut(..w_words).ok_or_else(out_of_bounds)?;
            let s_dst = s_chunk.get_mut(..g_elems).ok_or_else(out_of_bounds)?;
            let b_dst = b_chunk.get_mut(..g_elems).ok_or_else(out_of_bounds)?;
            self.w_q
                .copy_elem_range(w_start..w_start + w_words, w_dst)?;
            self.scales
                .copy_elem_range(g_start..g_start + g_elems, s_dst)?;
            self.biases
                .copy_elem_range(g_start..g_start + g_elems, b_dst)?;
            let matrix = QuantizedMatrix::from_dims(
                w_dst,
                s_dst,
                b_dst,
                chunk_rows,
                self.in_features,
                self.group_size,
            );
            matrix.validate()?;
            if num_tokens == 1 {
                let out_dst = out
                    .token_rows(0, row_offset, chunk_rows)
                    .ok_or_else(out_of_bounds)?;
                match act {
                    PreparedStreamedAct::Q8(x_q8, isa) => {
                        flm_quant::q8_act::compute_qmv_with_q8_1_isa(&matrix, x_q8, out_dst, isa)?;
                    }
                    PreparedStreamedAct::FloatSums(sums) => {
                        matrix.validate_vector_lengths(x_batch, out_dst)?;
                        flm_quant::matmul::compute_qmv_rows_slice(
                            x_batch, &matrix, sums, 0, out_dst,
                        );
                    }
                }
            } else {
                let staged = staged_out
                    .get_mut(..num_tokens * chunk_rows)
                    .ok_or_else(out_of_bounds)?;
                match act {
                    PreparedStreamedAct::Q8(x_q8, _isa) => {
                        flm_quant::q8_act::compute_qmm_rows_staged_q8_1(
                            &matrix, x_q8, num_tokens, 0, chunk_rows, staged,
                        );
                    }
                    PreparedStreamedAct::FloatSums(all_sums) => {
                        flm_quant::matmul::compute_qmm_rows_staged(
                            x_batch, &matrix, num_tokens, all_sums, 0, chunk_rows, staged,
                        );
                    }
                }
                for (tok_idx, src) in staged.chunks_exact(chunk_rows).enumerate() {
                    out.token_rows(tok_idx, row_offset, chunk_rows)
                        .ok_or_else(out_of_bounds)?
                        .copy_from_slice(src);
                }
            }
            row_offset += chunk_rows;
        }
        Ok(())
    }
}

//! Zero-allocation single-barrier fused multi-matrix GEMV (`matvec_multi_parallel`),
//! register-fused Hyper-Connection `hc.up + hc_mix_streams`, and register-fused `SwiGLU`
//! `gate + up` kernels (`L196.C`).

use flm_common::{
    Error, Result,
    parallel_scoped::{
        ColumnBlockMut, ColumnSplit, scoped_chunks_mut, scoped_column_block_groups_mut,
    },
};
use flm_cpu_kernels::{BF16_ELEM_BYTES, blocks::BlockQ8_1};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    TILE_ROWS_4, TILE_ROWS_8, bf16_act_rows_serial, bf16_rows_serial, parallel_chunk_rows_aligned,
    q4_0_rows_serial, q8_0_rows_serial,
};
use crate::{
    convert::f16_bits_to_f32,
    strata::kernels::{
        MIN_BYTES_PER_GEMV_WORKER, STRATA_TYPE_BF16, STRATA_TYPE_F16, STRATA_TYPE_F32,
        STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, strata_type_row_bytes, strata_worker_count_for_bytes,
    },
};

const F16_ELEM_BYTES: usize = 2;
const F32_ELEM_BYTES: usize = 4;
const MAX_GROUP_JOBS: usize = 8;
/// Register-resident feature strip for fused `hc.up + hc_mix_streams` (`32` floats = `128 B`,
/// evaluating `4 × 32 = 128` `hc.up` rows = `81.9 KiB` per dynamic chunk while keeping `lo_bf16`
/// pinned in L1D / ZMM registers and writing zero bytes to `up_buf`).
const HC_FUSED_D_STRIP: usize = 32;
/// Register-resident row strip for fused `gate + up + SwiGLU` (`32` floats = `128 B` on stack).
const SWIGLU_FUSED_STRIP: usize = 32;
const MULTI_DYNAMIC_FACTOR: usize = 2;

/// Once-converted activation views sharing one input vector `x[0..in_cols]` across heterogeneous
/// matrices in a fused [`matvec_multi_parallel`] dispatch (`L196.C`).
#[derive(Clone, Copy, Debug)]
pub struct StrataSharedInput<'a> {
    /// Input feature width `K`.
    pub in_cols: usize,
    /// Unquantized `f32` activation slice (`len >= in_cols`).
    pub x_f32: &'a [f32],
    /// Optional once-converted RNE `BF16` bits (`len >= in_cols`); when `Some`, `BF16` jobs execute
    /// single-pass hardware `VDPBF16PS` / `BFDOT` directly on `x_bf16`.
    pub x_bf16: Option<&'a [u16]>,
    /// Optional once-quantized `Q8_1` blocks (`len >= in_cols / 32`) for `Q8_0` and `Q4_0` jobs.
    pub x_q8_1: Option<&'a [BlockQ8_1]>,
}

/// One row-major matrix-vector projection `out[0..out_rows] = weights[out_rows, in_cols] @ x`
/// participating in a single-barrier [`matvec_multi_parallel`] call (`L196.C`).
#[derive(Debug)]
pub struct StrataMatvecJob<'a> {
    /// GGML/Strata weight dtype (`Q8_0`, `Q4_0`, `BF16`, `F16`, or `F32`).
    pub ggml_type: u32,
    /// Raw contiguous row-major weight bytes (`len >= out_rows * row_bytes`).
    pub weights: &'a [u8],
    /// Output row count `N`.
    pub out_rows: usize,
    /// Disjoint mutable destination slice (`len >= out_rows`).
    pub out: &'a mut [f32],
}

#[derive(Clone, Copy)]
struct ValidatedJobMeta<'a> {
    ggml_type: u32,
    weights: &'a [u8],
    row_bytes: usize,
    chunk_rows: usize,
}

impl Default for ValidatedJobMeta<'_> {
    fn default() -> Self {
        Self {
            ggml_type: STRATA_TYPE_F32,
            weights: &[],
            row_bytes: 0,
            chunk_rows: 1,
        }
    }
}

#[inline]
fn dot_f32_le_rows(weights: &[u8], in_cols: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = in_cols * F32_ELEM_BYTES;
    let table = flm_cpu_kernels::active_table();
    let mut row_tmp = [0.0f32; SWIGLU_FUSED_STRIP];
    for (w_row, dst) in weights.chunks_exact(row_bytes).zip(out.iter_mut()) {
        let mut acc = 0.0f32;
        let (quads, _) = w_row.as_chunks::<F32_ELEM_BYTES>();
        let (q_strips, q_rem) = quads.as_chunks::<SWIGLU_FUSED_STRIP>();
        let (x_strips, x_rem) = x.as_chunks::<SWIGLU_FUSED_STRIP>();
        for (qs, xs) in q_strips.iter().zip(x_strips.iter()) {
            for (slot, q) in row_tmp.iter_mut().zip(qs.iter()) {
                *slot = f32::from_le_bytes(*q);
            }
            acc += (table.vec_dot_f32)(&row_tmp, xs);
        }
        for (q, &xv) in q_rem.iter().zip(x_rem.iter()) {
            acc = f32::from_le_bytes(*q).mul_add(xv, acc);
        }
        *dst = acc;
    }
}

#[inline]
fn dot_f16_le_rows(weights: &[u8], in_cols: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = in_cols * F16_ELEM_BYTES;
    for (w_row, dst) in weights.chunks_exact(row_bytes).zip(out.iter_mut()) {
        let (pairs, _) = w_row.as_chunks::<F16_ELEM_BYTES>();
        let mut acc = 0.0f32;
        for (p, &xv) in pairs.iter().zip(x.iter()) {
            acc = f16_bits_to_f32(u16::from_le_bytes(*p)).mul_add(xv, acc);
        }
        *dst = acc;
    }
}

/// Evaluate a contiguous row slice `out[0..n]` of `weights` (`ggml_type`) on the calling thread (`L196.C`).
#[inline]
pub fn matvec_rows_serial(
    ggml_type: u32,
    weights: &[u8],
    input: StrataSharedInput<'_>,
    out: &mut [f32],
) {
    if out.is_empty() || input.in_cols == 0 {
        out.fill(0.0);
        return;
    }
    let bpr = input.in_cols.div_euclid(Q8_BLOCK_ELEMS);
    match ggml_type {
        STRATA_TYPE_Q8_0 => {
            if let Some(xq) = input.x_q8_1 {
                q8_0_rows_serial(weights, bpr, xq, out);
            } else {
                out.fill(0.0);
            }
        }
        STRATA_TYPE_Q4_0 => {
            if let Some(xq) = input.x_q8_1 {
                q4_0_rows_serial(weights, bpr, xq, out);
            } else {
                out.fill(0.0);
            }
        }
        STRATA_TYPE_BF16 => {
            if let Some(xb) = input.x_bf16 {
                bf16_act_rows_serial(weights, input.in_cols, xb, out);
            } else {
                bf16_rows_serial(weights, input.in_cols, input.x_f32, out);
            }
        }
        STRATA_TYPE_F16 => {
            if let Some(xf) = input.x_f32.get(..input.in_cols) {
                dot_f16_le_rows(weights, input.in_cols, xf, out);
            }
        }
        STRATA_TYPE_F32 => {
            if let Some(xf) = input.x_f32.get(..input.in_cols) {
                dot_f32_le_rows(weights, input.in_cols, xf, out);
            }
        }
        _ => out.fill(0.0),
    }
}

fn validate_job_type(job: &StrataMatvecJob<'_>, input: StrataSharedInput<'_>) -> Result<usize> {
    match job.ggml_type {
        STRATA_TYPE_Q8_0 | STRATA_TYPE_Q4_0 => {
            let bpr = input.in_cols.div_euclid(Q8_BLOCK_ELEMS);
            if !input.in_cols.is_multiple_of(Q8_BLOCK_ELEMS) {
                return Err(Error::InvalidShape(format!(
                    "quantized matvec in_cols {} is not a multiple of {Q8_BLOCK_ELEMS}",
                    input.in_cols
                )));
            }
            if input.x_q8_1.is_none_or(|xq| xq.len() < bpr) {
                return Err(Error::InvalidShape(format!(
                    "matvec_multi_parallel requires x_q8_1 of len >= {bpr} for type {}",
                    job.ggml_type
                )));
            }
            strata_type_row_bytes(job.ggml_type, input.in_cols)
        }
        STRATA_TYPE_BF16 | STRATA_TYPE_F16 | STRATA_TYPE_F32 => {
            strata_type_row_bytes(job.ggml_type, input.in_cols)
        }
        other => Err(Error::InvalidDType(format!(
            "unsupported strata linear weight type {other}"
        ))),
    }
}

#[inline]
const fn type_row_align(ggml_type: u32) -> usize {
    match ggml_type {
        STRATA_TYPE_Q8_0 | STRATA_TYPE_Q4_0 => TILE_ROWS_8,
        _ => TILE_ROWS_4,
    }
}

fn dispatch_group_batch<F, const N: usize>(
    input: StrataSharedInput<'_>,
    metas: &[ValidatedJobMeta<'_>; MAX_GROUP_JOBS],
    splits: [ColumnSplit<'_, f32>; N],
    epilogue: &F,
    job_offset: usize,
) where
    F: Fn(usize, usize, &mut [f32]) + Sync,
{
    scoped_column_block_groups_mut(
        splits,
        |split_idx, _col_blk, mut block: ColumnBlockMut<'_, f32>| {
            let Some(meta) = metas.get(split_idx) else {
                return;
            };
            if meta.row_bytes == 0 {
                return;
            }
            let r0 = block.col_start();
            let rows = block.cols();
            let Some(dst) = block.row_mut(0) else {
                return;
            };
            if rows == 0 || dst.is_empty() {
                return;
            }
            let byte_lo = r0 * meta.row_bytes;
            let byte_hi = (r0 + rows) * meta.row_bytes;
            if let Some(w_sub) = meta.weights.get(byte_lo..byte_hi) {
                matvec_rows_serial(meta.ggml_type, w_sub, input, dst);
                epilogue(job_offset + split_idx, r0, dst);
            }
        },
    );
}

fn make_split<'a>(job: &'a mut StrataMatvecJob<'_>, chunk_rows: usize) -> ColumnSplit<'a, f32> {
    let n = job.out_rows.min(job.out.len());
    let data = job.out.get_mut(..n).unwrap_or(&mut []);
    ColumnSplit {
        data,
        row_len: n.max(1),
        block_cols: chunk_rows.max(1),
        block_rows: 1,
    }
}

fn run_up_to_8_jobs<F>(
    input: StrataSharedInput<'_>,
    jobs: &mut [StrataMatvecJob<'_>],
    epilogue: &F,
    job_offset: usize,
) -> Result<()>
where
    F: Fn(usize, usize, &mut [f32]) + Sync,
{
    if jobs.is_empty() {
        return Ok(());
    }
    let mut metas = [ValidatedJobMeta::default(); MAX_GROUP_JOBS];
    let mut total_bytes = 0usize;
    for (idx, job) in jobs.iter().enumerate() {
        let rb = validate_job_type(job, input)?;
        let n = job.out_rows.min(job.out.len());
        total_bytes = total_bytes.saturating_add(n.saturating_mul(rb));
        if let Some(slot) = metas.get_mut(idx) {
            *slot = ValidatedJobMeta {
                ggml_type: job.ggml_type,
                weights: job.weights,
                row_bytes: rb,
                chunk_rows: n.max(1),
            };
        }
    }

    let workers = strata_worker_count_for_bytes(total_bytes);
    if workers <= 1 || input.in_cols == 0 {
        for (idx, job) in jobs.iter_mut().enumerate() {
            let n = job.out_rows.min(job.out.len());
            if let Some(dst) = job.out.get_mut(..n) {
                matvec_rows_serial(job.ggml_type, job.weights, input, dst);
                epilogue(job_offset + idx, 0, dst);
            }
        }
        return Ok(());
    }

    let target_chunks = workers.saturating_mul(MULTI_DYNAMIC_FACTOR);
    let target_bytes_per_tile = total_bytes
        .div_ceil(target_chunks)
        .max(MIN_BYTES_PER_GEMV_WORKER);
    for (job, meta) in jobs.iter().zip(metas.iter_mut()) {
        let n = job.out_rows.min(job.out.len());
        let base_align = type_row_align(meta.ggml_type);
        let align = if base_align == TILE_ROWS_8 && n.div_ceil(TILE_ROWS_8) < target_chunks {
            TILE_ROWS_4
        } else {
            base_align
        };
        if n <= align || meta.row_bytes == 0 {
            meta.chunk_rows = n.max(1);
        } else {
            let raw = target_bytes_per_tile.div_ceil(meta.row_bytes).max(align);
            let single_wave = parallel_chunk_rows_aligned(n, meta.row_bytes, align);
            meta.chunk_rows = raw
                .div_ceil(align)
                .saturating_mul(align)
                .min(single_wave)
                .clamp(align, n);
        }
    }

    let c = metas.map(|m| m.chunk_rows);
    match jobs {
        [j0] => dispatch_group_batch(input, &metas, [make_split(j0, c[0])], epilogue, job_offset),
        [j0, j1] => dispatch_group_batch(
            input,
            &metas,
            [make_split(j0, c[0]), make_split(j1, c[1])],
            epilogue,
            job_offset,
        ),
        [j0, j1, j2] => dispatch_group_batch(
            input,
            &metas,
            [
                make_split(j0, c[0]),
                make_split(j1, c[1]),
                make_split(j2, c[2]),
            ],
            epilogue,
            job_offset,
        ),
        [j0, j1, j2, j3] => dispatch_group_batch(
            input,
            &metas,
            [
                make_split(j0, c[0]),
                make_split(j1, c[1]),
                make_split(j2, c[2]),
                make_split(j3, c[3]),
            ],
            epilogue,
            job_offset,
        ),
        [j0, j1, j2, j3, j4] => dispatch_group_batch(
            input,
            &metas,
            [
                make_split(j0, c[0]),
                make_split(j1, c[1]),
                make_split(j2, c[2]),
                make_split(j3, c[3]),
                make_split(j4, c[4]),
            ],
            epilogue,
            job_offset,
        ),
        [j0, j1, j2, j3, j4, j5] => dispatch_group_batch(
            input,
            &metas,
            [
                make_split(j0, c[0]),
                make_split(j1, c[1]),
                make_split(j2, c[2]),
                make_split(j3, c[3]),
                make_split(j4, c[4]),
                make_split(j5, c[5]),
            ],
            epilogue,
            job_offset,
        ),
        [j0, j1, j2, j3, j4, j5, j6] => dispatch_group_batch(
            input,
            &metas,
            [
                make_split(j0, c[0]),
                make_split(j1, c[1]),
                make_split(j2, c[2]),
                make_split(j3, c[3]),
                make_split(j4, c[4]),
                make_split(j5, c[5]),
                make_split(j6, c[6]),
            ],
            epilogue,
            job_offset,
        ),
        [j0, j1, j2, j3, j4, j5, j6, j7] => dispatch_group_batch(
            input,
            &metas,
            [
                make_split(j0, c[0]),
                make_split(j1, c[1]),
                make_split(j2, c[2]),
                make_split(j3, c[3]),
                make_split(j4, c[4]),
                make_split(j5, c[5]),
                make_split(j6, c[6]),
                make_split(j7, c[7]),
            ],
            epilogue,
            job_offset,
        ),
        _ => {}
    }
    Ok(())
}

/// Dispatch heterogeneous projections sharing `input` in one barrier with inline `epilogue` (`L196.C`).
///
/// Runs `epilogue(job_idx, row_start, out_tile)` on each tile while hot in L1D cache.
///
/// # Errors
/// Returns [`Error::InvalidDType`] or [`Error::InvalidShape`] if any job has an unsupported dtype
/// or is missing `x_q8_1` for a block-quantized matrix.
pub fn matvec_multi_parallel_with_epilogue<F>(
    input: StrataSharedInput<'_>,
    jobs: &mut [StrataMatvecJob<'_>],
    epilogue: F,
) -> Result<()>
where
    F: Fn(usize, usize, &mut [f32]) + Sync,
{
    let mut offset = 0usize;
    for batch in jobs.chunks_mut(MAX_GROUP_JOBS) {
        let len = batch.len();
        run_up_to_8_jobs(input, batch, &epilogue, offset)?;
        offset += len;
    }
    Ok(())
}

/// Dispatch multiple independent heterogeneous matrix-vector projections sharing `input` in a
/// single `CpuThreadPool` barrier (`L196.C`).
///
/// # Errors
/// Propagates dtype or activation shape errors from [`matvec_multi_parallel_with_epilogue`].
#[inline]
pub fn matvec_multi_parallel(
    input: StrataSharedInput<'_>,
    jobs: &mut [StrataMatvecJob<'_>],
) -> Result<()> {
    matvec_multi_parallel_with_epilogue(input, jobs, |_ji, _r0, _tile| {})
}

/// Inputs for single-barrier register-fused Hyper-Connection `hc.up` + stream mixing (`L196.C`).
#[derive(Clone, Copy, Debug)]
pub struct HcUpMixSpec<'a> {
    /// Raw little-endian `BF16` `hc.up` weights (`[streams * width, low_rank]`).
    pub up_weights: &'a [u8],
    /// Per-stream normalized residual `xn` (`[streams, width]`, stream-major).
    pub xn: &'a [f32],
    /// Once-converted `BF16` low-rank bottleneck vector (`[low_rank]`).
    pub lo_bf16: &'a [u16],
    /// Number of residual streams (`hc = 4`).
    pub streams: usize,
    /// Trunk embedding width (`n_embd = 2560`).
    pub width: usize,
    /// Bottleneck rank (`hc_low_rank = 320`).
    pub low_rank: usize,
    /// Reciprocal stream count (`1.0 / streams`).
    pub inv_hc: f32,
}

#[inline]
fn hc_up_mix_d_range(spec: HcUpMixSpec<'_>, d_start: usize, mixed_chunk: &mut [f32]) {
    let table = flm_cpu_kernels::active_table();
    let row_bytes = spec.low_rank * BF16_ELEM_BYTES;
    let mut up_strip = [0.0f32; HC_FUSED_D_STRIP];
    let mut acc_strip = [0.0f32; HC_FUSED_D_STRIP];
    let mut off = 0usize;
    while off < mixed_chunk.len() {
        let take = (mixed_chunk.len() - off).min(HC_FUSED_D_STRIP);
        let d0 = d_start + off;
        let (Some(dst_sub), Some(acc_sub), Some(up_sub)) = (
            mixed_chunk.get_mut(off..off + take),
            acc_strip.get_mut(..take),
            up_strip.get_mut(..take),
        ) else {
            break;
        };
        acc_sub.fill(0.0);
        for s in 0..spec.streams {
            let row0 = s * spec.width + d0;
            let w_lo = row0 * row_bytes;
            let w_hi = (row0 + take) * row_bytes;
            if let (Some(w_s), Some(xn_s)) = (
                spec.up_weights.get(w_lo..w_hi),
                spec.xn.get(row0..row0 + take),
            ) {
                bf16_act_rows_serial(w_s, spec.low_rank, spec.lo_bf16, up_sub);
                table.hc_mix_accum_stream(xn_s, up_sub, spec.inv_hc, acc_sub);
            }
        }
        dst_sub.copy_from_slice(acc_sub);
        off += take;
    }
}

/// Fuse `hc.up @ lo` and stream sigmoid mixing into a single zero-`up_buf` barrier (`L196.C`).
///
/// Preserves 0-ULP parity with batched [`super::super::gemm_bf16_act`] followed by `hc_mix_streams`.
pub fn gemv_bf16_hc_up_mix(spec: HcUpMixSpec<'_>, mixed_out: &mut [f32]) {
    let Some(target) = mixed_out.get_mut(..spec.width.min(mixed_out.len())) else {
        return;
    };
    if target.is_empty() || spec.streams == 0 || spec.low_rank == 0 {
        target.fill(0.0);
        return;
    }
    let d_bytes = spec
        .streams
        .saturating_mul(spec.low_rank)
        .saturating_mul(BF16_ELEM_BYTES);
    let chunk = parallel_chunk_rows_aligned(target.len(), d_bytes, TILE_ROWS_8);
    if chunk >= target.len() {
        hc_up_mix_d_range(spec, 0, target);
        return;
    }
    scoped_chunks_mut(target, chunk, |ci, m_chunk| {
        hc_up_mix_d_range(spec, ci * chunk, m_chunk);
    });
}

/// Paired `gate` and `up` linear matrices sharing an input for fused `SwiGLU` (`L196.C`).
#[derive(Clone, Copy, Debug)]
pub struct SwigluPairSpec<'a> {
    /// GGML/Strata dtype of `gate_weights`.
    pub gate_type: u32,
    /// Raw contiguous row-major `gate` weight bytes (`[out_rows, in_cols]`).
    pub gate_weights: &'a [u8],
    /// GGML/Strata dtype of `up_weights`.
    pub up_type: u32,
    /// Raw contiguous row-major `up` weight bytes (`[out_rows, in_cols]`).
    pub up_weights: &'a [u8],
    /// Output intermediate width (`out_rows`).
    pub out_rows: usize,
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn swiglu_pair_range(
    input: StrataSharedInput<'_>,
    spec: SwigluPairSpec<'_>,
    gate_rb: usize,
    up_rb: usize,
    r_start: usize,
    dst_chunk: &mut [f32],
) {
    let mut up_strip = [0.0f32; SWIGLU_FUSED_STRIP];
    let mut off = 0usize;
    while off < dst_chunk.len() {
        let take = (dst_chunk.len() - off).min(SWIGLU_FUSED_STRIP);
        let r0 = r_start + off;
        let (Some(g_dst), Some(u_dst), Some(gw), Some(uw)) = (
            dst_chunk.get_mut(off..off + take),
            up_strip.get_mut(..take),
            spec.gate_weights.get(r0 * gate_rb..(r0 + take) * gate_rb),
            spec.up_weights.get(r0 * up_rb..(r0 + take) * up_rb),
        ) else {
            break;
        };
        matvec_rows_serial(spec.gate_type, gw, input, g_dst);
        matvec_rows_serial(spec.up_type, uw, input, u_dst);
        for (gv, &uv) in g_dst.iter_mut().zip(u_dst.iter()) {
            *gv = silu_scalar(*gv) * uv;
        }
        off += take;
    }
}

/// Evaluate `out[r] = silu((W_gate @ x)[r]) * (W_up @ x)[r]` in a **single** parallel dispatch with
/// zero `up_buf` DRAM/L2 traffic and 0-ULP parity with unfused `gate` + `up` + `SwiGLU` (`L196.C`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] or [`Error::InvalidShape`] on unsupported dtypes or missing `x_q8_1`.
pub fn gemv_swiglu_pair(
    input: StrataSharedInput<'_>,
    spec: SwigluPairSpec<'_>,
    out: &mut [f32],
) -> Result<()> {
    let mut dummy = [];
    let gate_rb = validate_job_type(
        &StrataMatvecJob {
            ggml_type: spec.gate_type,
            weights: spec.gate_weights,
            out_rows: spec.out_rows,
            out: &mut dummy,
        },
        input,
    )?;
    let up_rb = validate_job_type(
        &StrataMatvecJob {
            ggml_type: spec.up_type,
            weights: spec.up_weights,
            out_rows: spec.out_rows,
            out: &mut dummy,
        },
        input,
    )?;
    let Some(target) = out.get_mut(..spec.out_rows.min(out.len())) else {
        return Ok(());
    };
    if target.is_empty() || input.in_cols == 0 {
        target.fill(0.0);
        return Ok(());
    }
    let pair_rb = gate_rb.saturating_add(up_rb);
    let chunk = parallel_chunk_rows_aligned(target.len(), pair_rb, TILE_ROWS_8);
    if chunk >= target.len() {
        swiglu_pair_range(input, spec, gate_rb, up_rb, 0, target);
        return Ok(());
    }
    scoped_chunks_mut(target, chunk, |ci, out_chunk| {
        swiglu_pair_range(input, spec, gate_rb, up_rb, ci * chunk, out_chunk);
    });
    Ok(())
}

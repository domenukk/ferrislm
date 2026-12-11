//! Quantization-scheme-safe batched linear projection dispatch for GPU speculative verification
//! and lockstep decode (`L172.C.1`, `L172.C.2`).

use flm_common::Result;
use flm_model::{
    constants::NIBBLES_PER_U32,
    model::{
        Model,
        graph_weights::{
            DeviceQuantWeights, lookup_affine8_buffer_group_size, lookup_kquant_buffer_scheme,
        },
    },
    modules::{DenseMlp, QuantLinear, RepackedTiles, linear::QmvRecordBindings},
};
use flm_ops::{
    kernels::sampling::{ID_QMM_SMALL_M, QmmSmallMParams},
    registry::{KernelRegistry, SMALL_M_GROUP_SIZE_ALIGNMENT},
};
use gpu_compute::{BindingSlice, CommandStream, Dispatch, Stage, TypedBuffer};

use super::{BYTES_PER_F32, ERR_U32_OVERFLOW, MIN_SMALL_M_ROWS};
use crate::{
    decode::helpers::map_compute_error,
    gpu_decode_state::GpuDecodeState,
    prefill::{
        SMALL_M_MAX_BATCH,
        batched_gemm::{
            GemmWeights, affine8_group_shape_compatible, gemm_compatible, record_gemm_4bit,
        },
    },
};

const MIN_STORAGE_OFFSET_ALIGN_BYTES: u64 = 16;
const GRID_2D_MAX_X: u32 = 65_535;
const QMM_PARAMS_PAD_ZERO: u32 = 0;
const ERR_UNSUPPORTED_BATCHED_LINEAR: &str =
    "batched linear projection scheme or group_size is incompatible with 4-bit qmm_small_m";
const ERR_UNSUPPORTED_AFFINE8_GROUP: &str =
    "Affine8 projection shape/group_size is incompatible with GPU dispatch";

/// Execution context for batched `M`-row quantized linear projections (`L172.C.2`).
#[derive(Clone, Copy)]
pub(crate) struct BatchedLinearCtx<'a> {
    pub(crate) model: &'a Model,
    pub(crate) gpu: &'a GpuDecodeState,
}

/// Input, output, and unaligned tile scratch buffers for [`dispatch_batched_linear_rows`].
#[derive(Clone, Copy)]
pub(crate) struct BatchedLinearBuffers<'a> {
    pub(crate) in_batch: &'a TypedBuffer<f32>,
    pub(crate) out_batch: &'a TypedBuffer<f32>,
    pub(crate) tile_in: &'a TypedBuffer<f32>,
    pub(crate) tile_out: &'a TypedBuffer<f32>,
}

pub(super) fn usize_to_u32(val: usize) -> Result<u32> {
    u32::try_from(val)
        .map_err(|err| flm_common::Error::InvalidShape(format!("{ERR_U32_OVERFLOW}: {err}")))
}

fn resolved_affine8_group_size(
    linear: &QuantLinear,
    weights: &DeviceQuantWeights,
) -> Option<usize> {
    if let Some(gs) = weights.affine8_group_size() {
        return Some(gs);
    }
    if let Some(gs) = lookup_affine8_buffer_group_size(weights.w_q.as_ref()) {
        return Some(gs);
    }
    match linear.repacked_tile_4x8() {
        Some(RepackedTiles::Affine8(mat)) => Some(mat.group_size),
        _ => None,
    }
}

fn is_kquant_projection(linear: &QuantLinear, weights: &DeviceQuantWeights) -> bool {
    weights.kquant_scheme().is_some()
        || lookup_kquant_buffer_scheme(weights.w_q.as_ref()).is_some()
        || matches!(linear.repacked_tile_4x8(), Some(RepackedTiles::Kquant(_)))
}

/// Returns the validated `u32` quantization group size when `(linear, weights)` is a 4-bit `Affine4` projection.
///
/// Preserves exact `qmm_small_m`-compatible group sizes (`32`, `64`, `96`, or `128`) without clamping.
#[must_use]
pub fn affine4_qmm_small_m_group_size(
    linear: &QuantLinear,
    weights: &DeviceQuantWeights,
) -> Option<u32> {
    if linear.is_non_affine4()
        || weights.is_non_affine4()
        || is_kquant_projection(linear, weights)
        || resolved_affine8_group_size(linear, weights).is_some()
    {
        return None;
    }
    let group_size = linear.group_size;
    if linear.in_features == 0
        || linear.out_features == 0
        || group_size == 0
        || !linear.in_features.is_multiple_of(NIBBLES_PER_U32)
        || !linear.in_features.is_multiple_of(group_size)
    {
        return None;
    }
    let gs_u32 = match u32::try_from(group_size) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, group_size, "Affine4 group_size exceeds u32");
            return None;
        }
    };
    gs_u32
        .is_multiple_of(SMALL_M_GROUP_SIZE_ALIGNMENT)
        .then_some(gs_u32)
}

/// Returns `true` when `(linear, weights)` can execute safely in single-submission GPU
/// speculative verification for `m_len` rows without routing non-`Affine4` weights through
/// 4-bit `qmm_small_m`.
#[must_use]
pub fn can_single_submit_linear(
    linear: &QuantLinear,
    weights: &DeviceQuantWeights,
    kernels: &KernelRegistry,
    m_len: usize,
) -> bool {
    if m_len == 0 || linear.in_features == 0 || linear.out_features == 0 {
        return false;
    }
    if is_kquant_projection(linear, weights) {
        return false;
    }
    if let Some(group_size) = resolved_affine8_group_size(linear, weights) {
        return affine8_group_shape_compatible(linear.in_features, group_size);
    }
    if linear.is_non_affine4() || weights.is_non_affine4() {
        return false;
    }
    if m_len >= MIN_SMALL_M_ROWS && gemm_compatible(linear) {
        return true;
    }
    kernels.has_kernel(ID_QMM_SMALL_M.as_str())
        && affine4_qmm_small_m_group_size(linear, weights).is_some()
}

pub(super) fn can_batch_dense_mlp_rows(
    dense: &DenseMlp,
    dw: &flm_model::model::graph_weights::DenseWeights,
    kernels: &KernelRegistry,
    m_len: usize,
) -> bool {
    [
        (&dense.gate_proj, &dw.gate),
        (&dense.up_proj, &dw.up),
        (&dense.down_proj, &dw.down),
    ]
    .into_iter()
    .all(|(meta, w)| can_single_submit_linear(meta, w, kernels, m_len))
}

fn record_per_row_qmv(
    cmd: &mut CommandStream,
    ctx: &BatchedLinearCtx<'_>,
    linear_meta: &QuantLinear,
    weights: &DeviceQuantWeights,
    io: &BatchedLinearBuffers<'_>,
    m_len: usize,
) -> Result<()> {
    let model = ctx.model;
    let (in_feat, out_feat) = (linear_meta.in_features, linear_meta.out_features);
    let in_row_bytes = (in_feat as u64).saturating_mul(BYTES_PER_F32);
    let out_row_bytes = (out_feat as u64).saturating_mul(BYTES_PER_F32);
    let min_align = model
        .context
        .caps()
        .min_storage_buffer_offset_alignment
        .max(MIN_STORAGE_OFFSET_ALIGN_BYTES);

    for row in 0..m_len {
        let in_off_bytes = (row as u64).saturating_mul(in_row_bytes);
        let out_off_bytes = (row as u64).saturating_mul(out_row_bytes);
        let can_slice_in = in_off_bytes.is_multiple_of(min_align);
        let can_slice_out = out_off_bytes.is_multiple_of(min_align);
        if !can_slice_in {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| {
                    cmd.copy_buffer_offsets(io.in_batch, in_off_bytes, io.tile_in, 0, in_row_bytes)
                })
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| map_compute_error(model, &e))?;
        }
        let in_slice = if can_slice_in {
            BindingSlice::elements(io.in_batch, row.saturating_mul(in_feat), in_feat)
        } else {
            BindingSlice::elements(io.tile_in, 0, in_feat)
        }
        .map_err(|e| map_compute_error(model, &e))?;
        let out_slice = if can_slice_out {
            BindingSlice::elements(io.out_batch, row.saturating_mul(out_feat), out_feat)
        } else {
            BindingSlice::elements(io.tile_out, 0, out_feat)
        }
        .map_err(|e| map_compute_error(model, &e))?;
        let bindings = QmvRecordBindings {
            in_x: &in_slice,
            proj: weights.into(),
            out_y: &out_slice,
        };
        linear_meta.record(cmd, ctx.gpu.kernels.qmv_4bit.as_ref(), &bindings)?;
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        if !can_slice_out {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| {
                    cmd.copy_buffer_offsets(
                        io.tile_out,
                        0,
                        io.out_batch,
                        out_off_bytes,
                        out_row_bytes,
                    )
                })
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| map_compute_error(model, &e))?;
        }
    }
    Ok(())
}

pub(crate) fn dispatch_batched_linear_rows(
    cmd: &mut CommandStream,
    ctx: &BatchedLinearCtx<'_>,
    linear_meta: &QuantLinear,
    weights: &DeviceQuantWeights,
    io: &BatchedLinearBuffers<'_>,
    m_len: usize,
) -> Result<()> {
    if m_len == 0 {
        return Ok(());
    }
    let model = ctx.model;
    let (in_feat, out_feat) = (linear_meta.in_features, linear_meta.out_features);

    if let Some(gs) = resolved_affine8_group_size(linear_meta, weights) {
        if !affine8_group_shape_compatible(in_feat, gs) {
            return Err(flm_common::Error::Config(format!(
                "{ERR_UNSUPPORTED_AFFINE8_GROUP}: {out_feat}x{in_feat}, group_size={gs}"
            )));
        }
        if m_len >= MIN_SMALL_M_ROWS
            && lookup_affine8_buffer_group_size(weights.w_q.as_ref()).is_some()
        {
            record_gemm_4bit(
                cmd,
                model,
                ctx.gpu.kernels.as_ref(),
                (io.in_batch, GemmWeights::from(weights), io.out_batch),
                (m_len, out_feat, in_feat),
            )?;
            return cmd
                .barrier_compute()
                .map_err(|e| map_compute_error(model, &e));
        }
        return record_per_row_qmv(cmd, ctx, linear_meta, weights, io, m_len);
    }

    if is_kquant_projection(linear_meta, weights) {
        if lookup_kquant_buffer_scheme(weights.w_q.as_ref()).is_none() {
            return Err(flm_common::Error::Config(format!(
                "{ERR_UNSUPPORTED_BATCHED_LINEAR}: unregistered Kquant buffer ({out_feat}x{in_feat})"
            )));
        }
        return record_per_row_qmv(cmd, ctx, linear_meta, weights, io, m_len);
    }

    if m_len >= MIN_SMALL_M_ROWS && gemm_compatible(linear_meta) {
        record_gemm_4bit(
            cmd,
            model,
            ctx.gpu.kernels.as_ref(),
            (io.in_batch, GemmWeights::from(weights), io.out_batch),
            (m_len, out_feat, in_feat),
        )?;
        return cmd
            .barrier_compute()
            .map_err(|e| map_compute_error(model, &e));
    }

    let Some(proj_gs_u32) = affine4_qmm_small_m_group_size(linear_meta, weights) else {
        return Err(flm_common::Error::Config(format!(
            "{ERR_UNSUPPORTED_BATCHED_LINEAR}: {out_feat}x{in_feat}, group_size={}",
            linear_meta.group_size
        )));
    };
    let tile_max_u32 = usize_to_u32(SMALL_M_MAX_BATCH)?;
    let use_packed_sb = matches!(
        weights.scale_bias,
        flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(_)
    );
    let qmm_kernel = if use_packed_sb {
        ctx.gpu
            .kernels
            .qmm_small_m_packed_variant(tile_max_u32, proj_gs_u32)?
    } else {
        ctx.gpu
            .kernels
            .qmm_small_m_variant(tile_max_u32, proj_gs_u32)?
    };
    debug_assert_eq!(qmm_kernel.id(), ID_QMM_SMALL_M);

    let (in_feat_u32, out_feat_u32) = (usize_to_u32(in_feat)?, usize_to_u32(out_feat)?);
    let in_row_bytes = (in_feat as u64).saturating_mul(BYTES_PER_F32);
    let out_row_bytes = (out_feat as u64).saturating_mul(BYTES_PER_F32);
    let min_align = model
        .context
        .caps()
        .min_storage_buffer_offset_alignment
        .max(MIN_STORAGE_OFFSET_ALIGN_BYTES);

    let mut start = 0usize;
    while start < m_len {
        let tile_m = (m_len - start).min(SMALL_M_MAX_BATCH);
        let in_off_bytes = (start as u64).saturating_mul(in_row_bytes);
        let out_off_bytes = (start as u64).saturating_mul(out_row_bytes);
        let can_slice_in = in_off_bytes.is_multiple_of(min_align);
        let can_slice_out = out_off_bytes.is_multiple_of(min_align);
        if !can_slice_in {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| {
                    cmd.copy_buffer_offsets(
                        io.in_batch,
                        in_off_bytes,
                        io.tile_in,
                        0,
                        (tile_m as u64).saturating_mul(in_row_bytes),
                    )
                })
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| map_compute_error(model, &e))?;
        }
        let (in_slice_opt, out_slice_opt);
        let in_bind: &dyn gpu_compute::Binding = if can_slice_in {
            in_slice_opt = BindingSlice::elements(io.in_batch, start * in_feat, tile_m * in_feat)
                .map_err(|e| map_compute_error(model, &e))?;
            &in_slice_opt
        } else {
            io.tile_in
        };
        let out_bind: &dyn gpu_compute::Binding = if can_slice_out {
            out_slice_opt =
                BindingSlice::elements(io.out_batch, start * out_feat, tile_m * out_feat)
                    .map_err(|e| map_compute_error(model, &e))?;
            &out_slice_opt
        } else {
            io.tile_out
        };
        let params = QmmSmallMParams {
            m_tokens: usize_to_u32(tile_m)?,
            out_features: out_feat_u32,
            in_features: in_feat_u32,
            pad: QMM_PARAMS_PAD_ZERO,
        };
        let grid = Dispatch::xy(
            out_feat_u32.min(GRID_2D_MAX_X),
            out_feat_u32.div_ceil(GRID_2D_MAX_X),
        );
        let recorded = match &weights.scale_bias {
            flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => cmd
                .dispatch_with(
                    qmm_kernel.as_ref(),
                    grid,
                    &[in_bind, weights.w_q.as_ref(), packed_sb.as_ref(), out_bind],
                    bytemuck::bytes_of(&params),
                ),
            flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 {
                scales,
                biases,
            } => cmd.dispatch_with(
                qmm_kernel.as_ref(),
                grid,
                &[in_bind, weights.w_q.as_ref(), scales, biases, out_bind],
                bytemuck::bytes_of(&params),
            ),
            flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    "speculative GPU verify qmm_small_m does not support MXFP4 scale buffers"
                        .to_owned(),
                ));
            }
        };
        recorded
            .and_then(|()| cmd.barrier_compute())
            .map_err(|e| map_compute_error(model, &e))?;
        if !can_slice_out {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| {
                    cmd.copy_buffer_offsets(
                        io.tile_out,
                        0,
                        io.out_batch,
                        out_off_bytes,
                        (tile_m as u64).saturating_mul(out_row_bytes),
                    )
                })
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| map_compute_error(model, &e))?;
        }
        start += tile_m;
    }
    Ok(())
}

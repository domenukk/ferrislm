//! Batched dense `SwiGLU`/`GeGLU` MLP for GPU chunked prefill (`L170.B.2`).
//!
//! The tile path computes gate/up eight tokens at a time and then records the activation, down
//! projection, residual add and clip guard once per token. This records every stage once per block
//! of up to [`DENSE_BATCH_TOKENS`] tokens: gate and up as tiled GEMMs over the block's normalised
//! rows, the activation over all rows, the down projection as a GEMM, and the residual add and
//! Trap T1 clip guard over the block's slice of the residual stream.

use flm_model::{
    MlpModule,
    model::{
        Model,
        graph_weights::{DenseWeights, MoeWeights},
    },
    modules::{DenseMlp, MoeBlock},
};
use flm_ops::kernels::elementwise::{
    ElementwiseParams, SWIGLU_MODE_GEGLU_MUL, SWIGLU_MODE_SILU_MUL, SwigluParams,
};
use gpu_compute::{BindingSlice, CommandStream, ComputeKernel, Dispatch, TypedBuffer};

use super::{GpuChunkExecEnv, GpuPrefillScratch};
use crate::{
    decode::helpers::map_compute_error,
    prefill::batched_gemm::{
        aligned_lora_slot_stride, gemm_compatible, is_kquant_linear, max_lora_rank,
        record_batched_lora_delta, record_batched_lora_group, record_gemm_4bit,
    },
};

/// Tokens recorded per batched dense MLP block; bounds the block scratch to this many rows.
pub const DENSE_BATCH_TOKENS: usize = 128;
const DENSE_GATE_UP_LORA_SLOTS: usize = 2;

static BATCHED_DENSE_BLOCKS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of dense MLP token blocks recorded through the batched prefill path since start-up or
/// the last [`reset_batched_dense_blocks_total`].
#[must_use]
pub fn batched_dense_blocks_total() -> u64 {
    BATCHED_DENSE_BLOCKS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`batched_dense_blocks_total`] to zero.
pub fn reset_batched_dense_blocks_total() {
    BATCHED_DENSE_BLOCKS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Device scratch for one batched dense MLP block of up to `rows` tokens, sized for the widest
/// dense layer of a model.
#[derive(Debug)]
pub(crate) struct DenseBatchScratch {
    rows: usize,
    lora_slot_stride: usize,
    gate_up: Option<TypedBuffer<f32>>,
    gate: TypedBuffer<f32>,
    up: TypedBuffer<f32>,
    act: TypedBuffer<f32>,
    out: TypedBuffer<f32>,
    lora_mid: Option<TypedBuffer<f32>>,
}

impl DenseBatchScratch {
    /// Allocate the scratch for blocks of up to `rows` tokens (capped at [`DENSE_BATCH_TOKENS`]),
    /// or `None` when `model` has no dense MLP layer or `rows` is below two tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a device allocation fails.
    pub(crate) fn for_model(model: &Model, rows: usize) -> flm_common::Result<Option<Self>> {
        let rows = rows.min(DENSE_BATCH_TOKENS);
        if rows < 2 {
            return Ok(None);
        }
        let dims = model
            .layers
            .iter()
            .filter_map(|layer| match &layer.mlp {
                MlpModule::Dense(dense) => {
                    let lora = max_lora_rank([&dense.gate_lora, &dense.up_lora, &dense.down_lora]);
                    Some((dense.intermediate_size, lora))
                }
                MlpModule::Moe(moe) => (moe.shared_gate_proj.out_features > 0)
                    .then_some((moe.shared_gate_proj.out_features, 0)),
            })
            .reduce(|(i1, l1), (i2, l2)| (i1.max(i2), l1.max(l2)));
        let Some((inter, lora_rank)) = dims else {
            return Ok(None);
        };
        let ctx = model.context.as_ref();
        let alloc = |row_len: usize| {
            TypedBuffer::<f32>::storage(ctx, rows * row_len.max(1))
                .map_err(|e| map_compute_error(model, &e))
        };
        let lora_slot_stride = if lora_rank > 0 {
            aligned_lora_slot_stride(ctx, rows, lora_rank)
        } else {
            0
        };
        let lora_mid = (lora_rank > 0)
            .then(|| {
                TypedBuffer::<f32>::storage(
                    ctx,
                    lora_slot_stride
                        .saturating_mul(DENSE_GATE_UP_LORA_SLOTS)
                        .max(1),
                )
                .map_err(|e| map_compute_error(model, &e))
            })
            .transpose()?;
        let align_bytes = ctx.caps().min_storage_buffer_offset_alignment.max(16);
        let half_elems = rows * inter.max(1);
        let half_bytes = (half_elems as u64) * 4;
        let (gate_up, gate, up) = if ctx.caps().supports_aliased_storage_bindings
            && half_bytes.is_multiple_of(align_bytes)
        {
            let combined = alloc(inter.saturating_mul(2))?;
            let gate = combined
                .sub_view(0..half_elems)
                .map_err(|e| map_compute_error(model, &e))?;
            let up = combined
                .sub_view(half_elems..half_elems * 2)
                .map_err(|e| map_compute_error(model, &e))?;
            (Some(combined), gate, up)
        } else {
            (None, alloc(inter)?, alloc(inter)?)
        };
        Ok(Some(Self {
            rows,
            lora_slot_stride,
            gate_up,
            gate,
            up,
            act: alloc(inter)?,
            out: alloc(model.config.hidden_size)?,
            lora_mid,
        }))
    }
}

/// Record a linear elementwise dispatch over `elements` items.
fn record_elementwise(
    cmd: &mut CommandStream,
    model: &Model,
    kernel: &dyn ComputeKernel,
    elements: usize,
    bindings: &[&dyn gpu_compute::Binding],
    push: &[u8],
) -> flm_common::Result<()> {
    let [group, _, _] = kernel.workgroup_size();
    let elements = u32::try_from(elements)
        .map_err(|e| flm_common::Error::InvalidShape(format!("elementwise count: {e}")))?;
    cmd.dispatch_with(
        kernel,
        Dispatch::linear(elements.div_ceil(group.max(1))),
        bindings,
        push,
    )
    .map_err(|e| map_compute_error(model, &e))
}

/// Record one block of `rows` tokens starting at chunk row `start`.
fn record_dense_block(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    (block, dense, weights): (&DenseBatchScratch, &DenseMlp, &DenseWeights),
    (start, rows): (usize, usize),
) -> flm_common::Result<()> {
    const MAX_PACKED_INTER_BITS: u32 = 1u32 << 29;
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let (hidden, inter) = (dense.hidden_size, dense.intermediate_size);
    let m_in_rows = BindingSlice::elements(&scratch.m_in_batch_buf, start * hidden, rows * hidden)
        .map_err(map)?;
    let h_rows =
        BindingSlice::elements(&scratch.h_batch_buf, start * hidden, rows * hidden).map_err(map)?;
    let gate = BindingSlice::elements(&block.gate, 0, rows * inter).map_err(map)?;
    let up = BindingSlice::elements(&block.up, 0, rows * inter).map_err(map)?;
    let act = BindingSlice::elements(&block.act, 0, rows * inter).map_err(map)?;
    let out = BindingSlice::elements(&block.out, 0, rows * hidden).map_err(map)?;
    let barrier = |cmd: &mut CommandStream| cmd.barrier_compute().map_err(map);

    let is_cpu = kernels
        .swiglu
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    let inter_u32 = match u32::try_from(inter) {
        Ok(v) if v > 0 && v < MAX_PACKED_INTER_BITS => Some(v),
        Ok(_) => None,
        Err(err) => {
            tracing::debug!(
                inter,
                error = %err,
                "intermediate_size exceeds u32; falling back to unfused dense block"
            );
            None
        }
    };
    if !is_cpu
        && weights.gate_lora.is_none()
        && weights.up_lora.is_none()
        && dense.gate_lora.is_none()
        && dense.up_lora.is_none()
        && let (Some(gate_up_weights), Some(gate_up_buf), Some(inter_bits)) =
            (weights.gate_up.as_ref(), block.gate_up.as_ref(), inter_u32)
    {
        let gate_up_rows = BindingSlice::elements(gate_up_buf, 0, rows * inter * 2).map_err(map)?;
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (&m_in_rows, gate_up_weights.into(), &gate_up_rows),
            (rows, inter * 2, hidden),
        )?;
        barrier(cmd)?;
        let act_params = SwigluParams {
            num_elements: u32::try_from(rows * inter)
                .map_err(|e| flm_common::Error::InvalidShape(format!("activation count: {e}")))?,
            mode: (inter_bits << 3) | if dense.use_geglu { 7u32 } else { 3u32 },
        };
        record_elementwise(
            cmd,
            model,
            kernels.swiglu.as_ref(),
            rows * inter,
            &[&gate_up_rows, &gate_up_rows, &act],
            bytemuck::bytes_of(&act_params),
        )?;
    } else {
        for (proj, dst) in [(&weights.gate, &gate), (&weights.up, &up)] {
            record_gemm_4bit(
                cmd,
                model,
                kernels,
                (&m_in_rows, proj.into(), dst),
                (rows, inter, hidden),
            )?;
        }
        barrier(cmd)?;
        if let Some(ref lora_mid) = block.lora_mid {
            let gate_up_loras: [(
                &Option<flm_model::model::graph_weights::DeviceLoraWeights>,
                &dyn gpu_compute::Binding,
            ); DENSE_GATE_UP_LORA_SLOTS] = [(&weights.gate_lora, &gate), (&weights.up_lora, &up)];
            record_batched_lora_group(
                cmd,
                model,
                kernels,
                &m_in_rows,
                (lora_mid, block.lora_slot_stride),
                &gate_up_loras,
                rows,
            )?;
        }
        let act_params = SwigluParams {
            num_elements: u32::try_from(rows * inter)
                .map_err(|e| flm_common::Error::InvalidShape(format!("activation count: {e}")))?,
            mode: if dense.use_geglu {
                SWIGLU_MODE_GEGLU_MUL
            } else {
                SWIGLU_MODE_SILU_MUL
            },
        };
        record_elementwise(
            cmd,
            model,
            kernels.swiglu.as_ref(),
            rows * inter,
            &[&gate, &up, &act],
            bytemuck::bytes_of(&act_params),
        )?;
    }
    barrier(cmd)?;
    let elements = rows * hidden;
    let elements_u32 = u32::try_from(elements)
        .map_err(|e| flm_common::Error::InvalidShape(format!("residual count: {e}")))?;
    let is_cpu = kernels
        .gemm_4bit
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    if weights.down_lora.is_none() && !is_cpu && model.residual_multiplier().is_none() {
        crate::prefill::batched_gemm::record_gemm_4bit_accum(
            cmd,
            model,
            kernels,
            (&act, (&weights.down).into(), &h_rows),
            (rows, hidden, inter),
            true,
        )?;
        barrier(cmd)?;
    } else {
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (&act, (&weights.down).into(), &out),
            (rows, hidden, inter),
        )?;
        barrier(cmd)?;
        if let (Some(down_lora), Some(lora_mid)) = (&weights.down_lora, &block.lora_mid) {
            record_batched_lora_delta(
                cmd,
                model,
                kernels,
                down_lora,
                (&act, lora_mid, &out),
                rows,
            )?;
        }
        if let Some(res_mult) = model.residual_multiplier() {
            flm_ops::kernels::elementwise::record_scale_inplace_f32(cmd, &out, elements, res_mult)?;
            barrier(cmd)?;
        }
        let add_params = ElementwiseParams {
            num_elements: elements_u32,
            alpha: 0.0,
        };
        record_elementwise(
            cmd,
            model,
            kernels.add.as_ref(),
            elements,
            &[&out, &h_rows],
            bytemuck::bytes_of(&add_params),
        )?;
        barrier(cmd)?;
    }
    if let Some(alpha) = model.hidden_clip {
        let clip_params = ElementwiseParams {
            num_elements: elements_u32,
            alpha,
        };
        record_elementwise(
            cmd,
            model,
            kernels.clip_nan_guard_inplace.as_ref(),
            elements,
            &[&h_rows, &env.gpu.clip_counter_buf],
            bytemuck::bytes_of(&clip_params),
        )?;
        barrier(cmd)?;
    }
    Ok(())
}

/// Record the dense MLP of layer `idx` for all `env.m_len` chunk tokens in blocks of
/// [`DENSE_BATCH_TOKENS`], reading `m_in_batch_buf` and accumulating into `h_batch_buf`.
///
/// Returns `false` without recording anything when the caller must use the tile path: an active
/// `LoRA`, per-token scratch buffers, a forced small-M Gate R run, or projections the tiled GEMM
/// does not cover.
///
/// # Errors
/// Returns [`flm_common::Error`] if recording fails.
pub(super) fn try_record_batched_dense_mlp(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    (dense, weights): (&DenseMlp, &DenseWeights),
) -> flm_common::Result<bool> {
    let Some(block) = scratch.dense_batch.as_ref() else {
        return Ok(false);
    };
    let projections = [&dense.gate_proj, &dense.up_proj, &dense.down_proj];
    let lora_dtype_ok = !dense.has_active_lora() || env.gpu.kernels.dtype == flm_common::DType::F32;
    let lora_pairs_match = dense.gate_lora.is_some() == weights.gate_lora.is_some()
        && dense.up_lora.is_some() == weights.up_lora.is_some()
        && dense.down_lora.is_some() == weights.down_lora.is_some();
    let lora_fits = [&weights.gate_lora, &weights.up_lora, &weights.down_lora]
        .into_iter()
        .flatten()
        .all(|l| {
            block.lora_mid.as_ref().is_some_and(|buf| {
                let need_slot = block.rows.saturating_mul(l.rank as usize);
                block.lora_slot_stride >= need_slot
                    && buf.len()
                        >= block
                            .lora_slot_stride
                            .saturating_mul(DENSE_GATE_UP_LORA_SLOTS)
            })
        });
    let is_cpu = env
        .gpu
        .kernels
        .gemm_4bit
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    if crate::prefill::get_prefill_attention_mode()
        == crate::prefill::PrefillAttentionMode::PerTokenReference
        || !lora_dtype_ok
        || !lora_pairs_match
        || !lora_fits
        || scratch.h_tokens.len() > 1
        || env.m_len < 2
        || !projections.into_iter().all(gemm_compatible)
        || (is_cpu && projections.into_iter().any(is_kquant_linear))
    {
        return Ok(false);
    }
    let mlp_plan = env.gpu.kernels.matmul_plan(
        env.m_len,
        flm_common::WeightScheme::Affine4 {
            group: flm_model::constants::QUANT_GROUP_SIZE,
        },
    );
    flm_ops::registry::with_matmul_projection_scope(
        flm_ops::registry::MatmulProjectionKind::Mlp,
        mlp_plan,
        || {
            let mut start = 0;
            while start < env.m_len {
                let rows = (env.m_len - start).min(block.rows);
                record_dense_block(cmd, env, scratch, (block, dense, weights), (start, rows))?;
                BATCHED_DENSE_BLOCKS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                start += rows;
            }
            Ok(true)
        },
    )
}

/// Record one block of `rows` tokens of the resident `MoE` shared expert starting at chunk row `start`,
/// writing directly into `scratch.mlp_out_tokens[0]` without intermediate tile blits.
fn record_shared_expert_block(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    mlp_out_buf: &TypedBuffer<f32>,
    (block, moe, weights): (&DenseBatchScratch, &MoeBlock, &MoeWeights),
    (start, rows): (usize, usize),
) -> flm_common::Result<()> {
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let (hidden, inter) = (moe.hidden_size, moe.shared_gate_proj.out_features);
    let m_in_rows = BindingSlice::elements(&scratch.m_in_batch_buf, start * hidden, rows * hidden)
        .map_err(map)?;
    let out_rows =
        BindingSlice::elements(mlp_out_buf, start * hidden, rows * hidden).map_err(map)?;
    let gate = BindingSlice::elements(&block.gate, 0, rows * inter).map_err(map)?;
    let up = BindingSlice::elements(&block.up, 0, rows * inter).map_err(map)?;
    let act = BindingSlice::elements(&block.act, 0, rows * inter).map_err(map)?;
    let barrier = |cmd: &mut CommandStream| cmd.barrier_compute().map_err(map);

    for (proj, dst) in [(&weights.shared_gate, &gate), (&weights.shared_up, &up)] {
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (&m_in_rows, proj.into(), dst),
            (rows, inter, hidden),
        )?;
    }
    barrier(cmd)?;
    let act_params = SwigluParams {
        num_elements: u32::try_from(rows * inter).map_err(|e| {
            flm_common::Error::InvalidShape(format!("shared activation count: {e}"))
        })?,
        mode: SWIGLU_MODE_SILU_MUL,
    };
    record_elementwise(
        cmd,
        model,
        kernels.swiglu.as_ref(),
        rows * inter,
        &[&gate, &up, &act],
        bytemuck::bytes_of(&act_params),
    )?;
    barrier(cmd)?;
    record_gemm_4bit(
        cmd,
        model,
        kernels,
        (&act, (&weights.shared_down).into(), &out_rows),
        (rows, hidden, inter),
    )?;
    barrier(cmd)?;
    Ok(())
}

/// Record the resident `MoE` shared expert for all `env.m_len` chunk tokens in blocks of
/// [`DENSE_BATCH_TOKENS`], reading `m_in_batch_buf` and writing `mlp_out_tokens[0]`.
///
/// Returns `false` without recording anything when the caller must fall back to the small-M /
/// per-token path.
///
/// # Errors
/// Returns [`flm_common::Error`] if recording fails.
pub(super) fn try_record_batched_shared_experts(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    (moe, weights): (&MoeBlock, &MoeWeights),
) -> flm_common::Result<bool> {
    let Some(block) = scratch.dense_batch.as_ref() else {
        return Ok(false);
    };
    let Some(mlp_out_buf) = scratch.mlp_out_tokens.first() else {
        return Ok(false);
    };
    let has_shared_lora = moe.shared_gate_lora.is_some()
        || moe.shared_up_lora.is_some()
        || moe.shared_down_lora.is_some();
    let projections = [
        &moe.shared_gate_proj,
        &moe.shared_up_proj,
        &moe.shared_down_proj,
    ];
    let is_cpu = env
        .gpu
        .kernels
        .gemm_4bit
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    if has_shared_lora
        || scratch.m_in_tokens.len() > 1
        || scratch.mlp_out_tokens.len() > 1
        || env.m_len < 2
        || !projections.into_iter().all(gemm_compatible)
        || (is_cpu && projections.into_iter().any(is_kquant_linear))
    {
        return Ok(false);
    }
    if block.rows < env.m_len {
        let min_align = env.model.context.caps().min_storage_buffer_offset_alignment;
        let step_bytes = (block.rows * moe.hidden_size * size_of::<f32>()) as u64;
        if min_align > 0 && !step_bytes.is_multiple_of(min_align) {
            return Ok(false);
        }
    }
    let mlp_plan = env.gpu.kernels.matmul_plan(
        env.m_len,
        flm_common::WeightScheme::Affine4 {
            group: flm_model::constants::QUANT_GROUP_SIZE,
        },
    );
    flm_ops::registry::with_matmul_projection_scope(
        flm_ops::registry::MatmulProjectionKind::Mlp,
        mlp_plan,
        || {
            let mut start = 0;
            while start < env.m_len {
                let rows = (env.m_len - start).min(block.rows);
                record_shared_expert_block(
                    cmd,
                    env,
                    scratch,
                    mlp_out_buf,
                    (block, moe, weights),
                    (start, rows),
                )?;
                start += rows;
            }
            Ok(true)
        },
    )
}

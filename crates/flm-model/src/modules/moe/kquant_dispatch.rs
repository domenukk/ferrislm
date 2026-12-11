//! Native GGUF K-quant stacked MoE stride layout and live `CommandStream` recording (`L190.C`),
//! including mobile `max_storage_buffer_range`-safe expert-banked dispatch.
//!
//! Keeps GGUF MoE experts (`Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_XS`, `Q4_0`, `IQ4_NL`,
//! `Q8_0`) in native packed block layout inside [`DeviceQuantWeights`] without widening `2.2×–3.5×`
//! to `Affine8`, and records expert-indexed multi-row `gather_qmv_kquant` / fused
//! `swiglu_down_proj_kquant` directly onto the active GPU [`CommandStream`] with zero per-call
//! buffer allocations, zero `submit_and_wait`, and zero CPU readback.

use flm_common::{DType, Error, Result, WeightScheme};
use flm_ops::kernels::{
    moe_kquant::{
        MoeKquantDispatchDims, MoeKquantParams, moe_kquant_dispatch_grid,
        record_gather_qmv_kquant_bindings, record_swiglu_down_kquant_bindings,
    },
    qmv_kquant::kquant_weight_words,
};
use gpu_compute::{Binding, BindingSlice, CommandStream, ComputeDevice, ComputeKernel};

use super::banked::{MoeExpertWindow, device_ssbo_range_and_alignment};
use crate::model::graph_weights::{
    DeviceQuantWeights, get_or_compile_gather_qmv_kquant_kernel,
    get_or_compile_swiglu_down_kquant_kernel,
};

const U32_BYTES: usize = 4;
const MIN_STORAGE_ALIGN_BYTES: u64 = 16;
const FALLBACK_STORAGE_ALIGN_BYTES: usize = 256;
const ERR_NOT_KQUANT: &str = "stacked MoE dispatch requires native QuantSchemeTag::Kquant weights";
const ERR_KQUANT_EXPERT_EXCEEDS_SSBO: &str =
    "single native K-quant MoE expert exceeds device max_storage_buffer_range";

/// Compute the aligned `u32` word stride per expert in a stacked native K-quant buffer (`L190.C`).
///
/// Aligns every expert slice to the device storage-buffer offset alignment so each expert starts
/// on an aligned `u32` boundary across Vulkan, `WebGPU` (`wgpu`), Metal, and Lavapipe.
#[must_use]
pub fn kquant_stacked_expert_stride_words(ctx: &dyn ComputeDevice, expert_words: usize) -> usize {
    let align_bytes = crate::model::record::arena::device_storage_offset_alignment(ctx)
        .max(MIN_STORAGE_ALIGN_BYTES);
    let align_bytes_usize = match usize::try_from(align_bytes) {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(align_bytes, error = %err, "storage offset alignment exceeded usize");
            FALLBACK_STORAGE_ALIGN_BYTES
        }
    };
    let align_words = align_bytes_usize.div_ceil(U32_BYTES).max(1);
    expert_words.next_multiple_of(align_words)
}

fn require_kquant_scheme(weights: &DeviceQuantWeights) -> Result<WeightScheme> {
    weights
        .kquant_scheme()
        .ok_or_else(|| Error::InvalidShape(ERR_NOT_KQUANT.to_owned()))
}

fn checked_bytes_u64(count: usize, elem_bytes: usize, label: &str) -> Result<u64> {
    let bytes = count.checked_mul(elem_bytes).ok_or_else(|| {
        Error::InvalidShape(format!("MoE K-quant {label} byte count overflows usize"))
    })?;
    u64::try_from(bytes).map_err(|e| {
        Error::InvalidShape(format!("MoE K-quant {label} byte count overflows u64: {e}"))
    })
}

fn to_dim_u32(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val).map_err(|e| Error::InvalidShape(format!("{label} overflows u32: {e}")))
}

fn stacked_kquant_dispatch_dims(
    dev: &dyn ComputeDevice,
    scheme: WeightScheme,
    out_features: usize,
    in_features: usize,
    slots: usize,
    num_experts: usize,
) -> Result<MoeKquantDispatchDims> {
    let expert_words = kquant_weight_words(scheme, out_features, in_features)?;
    let expert_stride_words = if num_experts <= 1 {
        0
    } else {
        kquant_stacked_expert_stride_words(dev, expert_words)
    };
    Ok(MoeKquantDispatchDims {
        out_features,
        in_features,
        slots,
        num_experts,
        expert_stride_words,
    })
}

fn build_banked_kquant_params(
    scheme: WeightScheme,
    (out_features, in_features, slots, total_experts): (usize, usize, usize, usize),
    (expert_words, stride_words): (usize, usize),
    window: MoeExpertWindow,
    (expert_indices, bank_w_q, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
    elem_bytes: usize,
) -> Result<(MoeKquantParams, gpu_compute::Dispatch)> {
    if window.expert_count == 0 {
        return Err(Error::InvalidShape(
            "banked moe_kquant requires window.expert_count >= 1".to_owned(),
        ));
    }
    let bank_count = usize::try_from(window.expert_count)
        .map_err(|e| Error::InvalidShape(format!("bank expert_count overflows usize: {e}")))?;
    let bank_stride = if bank_count <= 1 { 0 } else { stride_words };
    let need_words = if bank_count <= 1 {
        expert_words
    } else {
        bank_count
            .saturating_sub(1)
            .checked_mul(bank_stride)
            .and_then(|b| b.checked_add(expert_words))
            .ok_or_else(|| {
                Error::InvalidShape("banked moe_kquant w_q word count overflows usize".to_owned())
            })?
    };
    let need_w_bytes = checked_bytes_u64(need_words, U32_BYTES, "bank_w_q")?;
    if bank_w_q.size_bytes() < need_w_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} bank w_q binding holds {} bytes, need {need_w_bytes} for {bank_count} experts of ({out_features}, {in_features})",
            bank_w_q.size_bytes()
        )));
    }
    let need_idx_bytes = checked_bytes_u64(slots, U32_BYTES, "expert_indices")?;
    if expert_indices.size_bytes() < need_idx_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} expert_indices binding holds {} bytes, need {need_idx_bytes} for slots={slots}",
            expert_indices.size_bytes()
        )));
    }
    let out_elems = slots.checked_mul(out_features).ok_or_else(|| {
        Error::InvalidShape("banked moe_kquant out_y element count overflows usize".to_owned())
    })?;
    let need_out_bytes = checked_bytes_u64(out_elems, elem_bytes, "out_y")?;
    if out_y.size_bytes() < need_out_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} out_y binding holds {} bytes, need {need_out_bytes} for slots={slots} out_features={out_features}",
            out_y.size_bytes()
        )));
    }
    let out_u32 = to_dim_u32(out_features, "out_features")?;
    let in_u32 = to_dim_u32(in_features, "in_features")?;
    let slots_u32 = to_dim_u32(slots, "slots")?;
    let total_experts_u32 = to_dim_u32(total_experts, "num_experts")?;
    let stride_u32 = to_dim_u32(bank_stride, "expert_stride_words")?;
    let grid = moe_kquant_dispatch_grid(out_u32, slots_u32)?;
    Ok((
        MoeKquantParams {
            out_features: out_u32,
            in_features: in_u32,
            top_k: slots_u32,
            num_experts: total_experts_u32,
            expert_stride_words: stride_u32,
            pad0: window.start_expert,
            pad1: window.expert_count,
            pad2: 0,
        },
        grid,
    ))
}

fn for_each_kquant_ssbo_bank<F>(
    weights: &DeviceQuantWeights,
    total_experts: usize,
    stride_words: usize,
    max_range_bytes: u64,
    mut dispatch_bank: F,
) -> Result<()>
where
    F: FnMut(&dyn Binding, MoeExpertWindow) -> Result<()>,
{
    let total_u32 = to_dim_u32(total_experts, "num_experts")?;
    let stride_bytes = checked_bytes_u64(stride_words.max(1), U32_BYTES, "expert_stride")?;
    for bank in weights.expert_banks(total_u32) {
        if bank.w_q.size_bytes() <= max_range_bytes {
            dispatch_bank(
                bank.w_q,
                MoeExpertWindow {
                    start_expert: bank.start_expert,
                    expert_count: bank.expert_count,
                },
            )?;
            continue;
        }
        let fit_u64 = max_range_bytes.div_euclid(stride_bytes);
        if fit_u64 == 0 {
            return Err(Error::Compute(format!(
                "{ERR_KQUANT_EXPERT_EXCEEDS_SSBO}: expert_stride={stride_bytes} B, max_storage_buffer_range={max_range_bytes} B"
            )));
        }
        let sub_step = u32::try_from(fit_u64.min(u64::from(bank.expert_count)))
            .map_err(|e| Error::InvalidShape(format!("kquant sub-bank count overflow: {e}")))?;
        let bank_rows = usize::try_from(bank.expert_count)
            .map_err(|e| Error::InvalidShape(format!("kquant bank_rows overflow: {e}")))?;
        let mut local_off = 0u32;
        while local_off < bank.expert_count {
            let sub_count = sub_step.min(bank.expert_count - local_off);
            let row_off = usize::try_from(local_off)
                .map_err(|e| Error::InvalidShape(format!("kquant row_off overflow: {e}")))?;
            let row_cnt = usize::try_from(sub_count)
                .map_err(|e| Error::InvalidShape(format!("kquant row_cnt overflow: {e}")))?;
            // Every expert starts at `local_off * stride_words * 4`, already aligned to
            // `min_storage_buffer_offset_alignment` by `kquant_stacked_expert_stride_words`.
            let w_sub = BindingSlice::rows(bank.w_q, bank_rows, row_off, row_cnt)
                .map_err(|e| Error::Compute(format!("kquant bank slice failed: {e}")))?;
            dispatch_bank(
                &w_sub,
                MoeExpertWindow {
                    start_expert: bank.start_expert.saturating_add(local_off),
                    expert_count: sub_count,
                },
            )?;
            local_off = local_off.saturating_add(sub_count);
        }
    }
    Ok(())
}

/// Record a native K-quant stacked MoE `gather_qmv` (`gate` or `up`) onto `cmd` (`L190.C`).
///
/// Automatically dispatches across zero-offset expert banks when the stacked expert table exceeds
/// `caps.max_storage_buffer_range`, while executing a single zero-overhead dispatch otherwise.
///
/// # Errors
/// Returns [`Error`] if `weights` is not native `QuantSchemeTag::Kquant`, dimensions/bindings are
/// invalid, or GPU kernel compilation/recording fails.
pub fn record_gather_qmv_kquant(
    cmd: &mut CommandStream,
    dtype: DType,
    weights: &DeviceQuantWeights,
    (in_x, expert_indices, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
    (out_features, in_features, slots, num_experts): (usize, usize, usize, usize),
) -> Result<()> {
    let scheme = require_kquant_scheme(weights)?;
    crate::model::graph_weights::quant::affine8::register_affine8_compute_device(cmd.device());
    let dev_arc = cmd.device().clone();
    let dev = dev_arc.as_ref();
    let kernel = get_or_compile_gather_qmv_kquant_kernel(dev, dtype, scheme)?;
    let (max_range_bytes, _align) = device_ssbo_range_and_alignment(dev);
    if !weights.is_expert_banked() && weights.w_q.size_bytes() <= max_range_bytes {
        let dims = stacked_kquant_dispatch_dims(
            dev,
            scheme,
            out_features,
            in_features,
            slots,
            num_experts,
        )?;
        return record_gather_qmv_kquant_bindings(
            cmd,
            kernel.as_ref(),
            (in_x, expert_indices, weights.w_q.as_ref(), out_y),
            scheme,
            dims,
        );
    }
    let elem_bytes = dtype.size_bytes();
    let need_act_bytes = checked_bytes_u64(in_features, elem_bytes, "in_x")?;
    if in_x.size_bytes() < need_act_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} in_x binding holds {} bytes, need {need_act_bytes} for in_features={in_features}",
            in_x.size_bytes()
        )));
    }
    if out_features == 0 || slots == 0 {
        return Ok(());
    }
    let expert_words = kquant_weight_words(scheme, out_features, in_features)?;
    let stride_words = kquant_stacked_expert_stride_words(dev, expert_words);
    for_each_kquant_ssbo_bank(
        weights,
        num_experts,
        stride_words,
        max_range_bytes,
        |bank_w_q, window| {
            let (params, grid) = build_banked_kquant_params(
                scheme,
                (out_features, in_features, slots, num_experts),
                (expert_words, stride_words),
                window,
                (expert_indices, bank_w_q, out_y),
                elem_bytes,
            )?;
            cmd.dispatch_pushed(
                kernel.as_ref(),
                grid,
                &[in_x, expert_indices, bank_w_q, out_y],
                &params,
            )
            .map_err(|e| Error::Compute(format!("banked gather_qmv_kquant dispatch failed: {e}")))
        },
    )
}

/// Record a native K-quant fused `SwiGLU` + stacked/shared `down_proj` onto `cmd` (`L190.C`).
///
/// Automatically dispatches across zero-offset expert banks when the stacked expert table exceeds
/// `caps.max_storage_buffer_range`, while executing a single zero-overhead dispatch otherwise.
///
/// # Errors
/// Returns [`Error`] if `weights` is not native `QuantSchemeTag::Kquant`, dimensions/bindings are
/// invalid, or GPU kernel compilation/recording fails.
pub fn record_swiglu_down_kquant(
    cmd: &mut CommandStream,
    dtype: DType,
    weights: &DeviceQuantWeights,
    (gate, up, expert_indices, out_y): (&dyn Binding, &dyn Binding, &dyn Binding, &dyn Binding),
    (out_features, in_features, slots, num_experts): (usize, usize, usize, usize),
) -> Result<()> {
    let scheme = require_kquant_scheme(weights)?;
    crate::model::graph_weights::quant::affine8::register_affine8_compute_device(cmd.device());
    let dev_arc = cmd.device().clone();
    let dev = dev_arc.as_ref();
    let kernel: std::sync::Arc<dyn ComputeKernel> =
        get_or_compile_swiglu_down_kquant_kernel(dev, dtype, scheme)?;
    let (max_range_bytes, _align) = device_ssbo_range_and_alignment(dev);
    if !weights.is_expert_banked() && weights.w_q.size_bytes() <= max_range_bytes {
        let dims = stacked_kquant_dispatch_dims(
            dev,
            scheme,
            out_features,
            in_features,
            slots,
            num_experts,
        )?;
        return record_swiglu_down_kquant_bindings(
            cmd,
            kernel.as_ref(),
            (gate, up, expert_indices, weights.w_q.as_ref(), out_y),
            scheme,
            dims,
        );
    }
    let elem_bytes = dtype.size_bytes();
    let act_elems = slots.checked_mul(in_features).ok_or_else(|| {
        Error::InvalidShape("banked moe_kquant gate/up element count overflows usize".to_owned())
    })?;
    let need_act_bytes = checked_bytes_u64(act_elems, elem_bytes, "gate/up")?;
    if gate.size_bytes() < need_act_bytes || up.size_bytes() < need_act_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} gate/up binding holds ({}, {}) bytes, need {need_act_bytes} for slots={slots} in_features={in_features}",
            gate.size_bytes(),
            up.size_bytes()
        )));
    }
    if out_features == 0 || slots == 0 {
        return Ok(());
    }
    let expert_words = kquant_weight_words(scheme, out_features, in_features)?;
    let stride_words = kquant_stacked_expert_stride_words(dev, expert_words);
    for_each_kquant_ssbo_bank(
        weights,
        num_experts,
        stride_words,
        max_range_bytes,
        |bank_w_q, window| {
            let (params, grid) = build_banked_kquant_params(
                scheme,
                (out_features, in_features, slots, num_experts),
                (expert_words, stride_words),
                window,
                (expert_indices, bank_w_q, out_y),
                elem_bytes,
            )?;
            cmd.dispatch_pushed(
                kernel.as_ref(),
                grid,
                &[gate, up, expert_indices, bank_w_q, out_y],
                &params,
            )
            .map_err(|e| Error::Compute(format!("banked swiglu_down_kquant dispatch failed: {e}")))
        },
    )
}

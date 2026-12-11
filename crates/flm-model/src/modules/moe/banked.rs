//! Mobile `max_storage_buffer_range`-safe expert-banked GPU dispatch helpers for stacked `MoE`
//! projections (`Affine4`, lossless `Affine8`, and native GGUF `K-quant`).
//!
//! When a stacked routed-expert projection fits within `caps.max_storage_buffer_range`, callers
//! execute the exact single-dispatch fast path with zero extra push-constant setup or slicing.
//! When stacked weights exceed `max_storage_buffer_range` (e.g. `256 MiB` on ARM Mali, `128 MiB`
//! on `WebGPU`, or `512 MiB` on Adreno), dispatches iterate across zero-offset
//! [`crate::model::graph_weights::quant::ExpertBankView`]s
//! (and offset-aligned [`BindingSlice`] sub-windows if a single buffer exceeds the binding range),
//! leaving outputs written by other banks untouched on GPU with zero host readback.

use flm_common::{Error, Result};
use flm_ops::kernels::{SwigluDownProjParams, qgemm::GatherQmvParams};
use gpu_compute::{BindingSlice, ComputeDevice};

use crate::{
    model::graph_weights::DeviceQuantWeights,
    modules::{ComputeResultExt, QuantProjBindings, QuantScaleBiasBindings},
};

const ERR_ZERO_BANK_EXPERTS: &str = "banked MoE dispatch requires expert_count >= 1";
const ERR_EXPERT_EXCEEDS_SSBO_LIMIT: &str = "single MoE expert (aligned to min_storage_buffer_offset_alignment) exceeds max_storage_buffer_range";
const ERR_EXPERT_COUNT_OVERFLOW: &str = "banked MoE expert count overflows usize/u32";

/// Contiguous global expert range `[start_expert..start_expert + expert_count)` bound by one
/// banked `MoE` GPU dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeExpertWindow {
    /// Inclusive first global expert index in this bank.
    pub start_expert: u32,
    /// Number of contiguous experts in this bank (`>= 1`).
    pub expert_count: u32,
}

/// Returns `(effective_max_storage_buffer_range, min_storage_buffer_offset_alignment)` in bytes.
#[must_use]
pub fn device_ssbo_range_and_alignment(dev: &dyn ComputeDevice) -> (u64, u64) {
    let caps = dev.caps();
    let max_range = if caps.max_storage_buffer_range > 0 {
        caps.max_storage_buffer_range
    } else {
        u64::MAX
    };
    let align = crate::model::record::arena::device_storage_offset_alignment(dev).max(1);
    (max_range, align)
}

/// Largest single SSBO binding byte range referenced by `proj`.
#[must_use]
pub fn quant_proj_max_binding_bytes(proj: QuantProjBindings<'_>) -> u64 {
    let sb_max = match proj.sb {
        QuantScaleBiasBindings::PackedBf16x2(psb)
        | QuantScaleBiasBindings::Mxfp4ScalesE8m0(psb) => psb.size_bytes(),
        QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
            scales.size_bytes().max(biases.size_bytes())
        }
        QuantScaleBiasBindings::SlotPool { arena, indirection } => {
            arena.size_bytes().max(indirection.size_bytes())
        }
    };
    proj.w_q.size_bytes().max(sb_max)
}

/// Specializes flat [`GatherQmvParams`] for one expert bank `window` while retaining global
/// `num_experts` as `overflow_slot_idx` so slots in other banks preserve `out_y` untouched.
#[must_use]
pub const fn gather_qmv_flat_bank_params(
    base: GatherQmvParams,
    window: MoeExpertWindow,
) -> GatherQmvParams {
    GatherQmvParams {
        slot_stride_words: 0,
        window_base_slot: window.start_expert,
        window_slot_count: window.expert_count,
        overflow_slot_idx: base.num_experts,
        ..base
    }
}

/// Specializes flat [`SwigluDownProjParams`] for one expert bank `window` while retaining global
/// `num_experts` as `overflow_slot_idx` so slots in other banks preserve `out_y` untouched.
#[must_use]
pub const fn swiglu_down_flat_bank_params(
    base: SwigluDownProjParams,
    window: MoeExpertWindow,
) -> SwigluDownProjParams {
    SwigluDownProjParams {
        slot_stride_words: 0,
        window_base_slot: window.start_expert,
        window_slot_count: window.expert_count,
        overflow_slot_idx: base.num_experts,
        ..base
    }
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn alignment_step_for_stride(stride_bytes: u64, align_bytes: u64) -> u64 {
    if stride_bytes == 0 || align_bytes <= 1 {
        return 1;
    }
    let g = gcd_u64(stride_bytes, align_bytes);
    let q = align_bytes.div_euclid(g);
    if q == 0 { 1 } else { q }
}

const fn lcm_u64_saturating(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 1;
    }
    let g = gcd_u64(a, b);
    a.div_euclid(g).saturating_mul(b)
}

/// Computes the maximum aligned expert sub-window size when a contiguous `bank_experts` buffer
/// exceeds `max_range_bytes`, or `Ok(None)` when all bindings already fit in one dispatch.
///
/// # Errors
/// Returns [`Error::Config`] if `bank_experts == 0` or one aligned block exceeds `max_range_bytes`.
pub fn compute_aligned_expert_sub_window(
    proj: QuantProjBindings<'_>,
    bank_experts: u32,
    max_range_bytes: u64,
    align_bytes: u64,
) -> Result<Option<u32>> {
    if quant_proj_max_binding_bytes(proj) <= max_range_bytes {
        return Ok(None);
    }
    if bank_experts == 0 {
        return Err(Error::Config(ERR_ZERO_BANK_EXPERTS.to_owned()));
    }
    let exp_u64 = u64::from(bank_experts);
    let w_per_exp = proj.w_q.size_bytes().div_euclid(exp_u64);
    let (sb0_per_exp, sb1_per_exp) = match proj.sb {
        QuantScaleBiasBindings::PackedBf16x2(psb)
        | QuantScaleBiasBindings::Mxfp4ScalesE8m0(psb) => (psb.size_bytes().div_euclid(exp_u64), 0),
        QuantScaleBiasBindings::SeparateF32 { scales, biases } => (
            scales.size_bytes().div_euclid(exp_u64),
            biases.size_bytes().div_euclid(exp_u64),
        ),
        QuantScaleBiasBindings::SlotPool { .. } => {
            return Err(Error::Config(
                "SlotPool bindings use chunk windows instead of flat expert slicing".to_owned(),
            ));
        }
    };
    let step_w = alignment_step_for_stride(w_per_exp, align_bytes);
    let step_s0 = alignment_step_for_stride(sb0_per_exp, align_bytes);
    let step_s1 = alignment_step_for_stride(sb1_per_exp, align_bytes);
    let align_step = lcm_u64_saturating(lcm_u64_saturating(step_w, step_s0), step_s1);
    let max_per_exp = w_per_exp.max(sb0_per_exp).max(sb1_per_exp).max(1);
    let raw_fit = max_range_bytes.div_euclid(max_per_exp);
    let aligned_fit = raw_fit.div_euclid(align_step).saturating_mul(align_step);
    if aligned_fit == 0 {
        return Err(Error::Config(format!(
            "{ERR_EXPERT_EXCEEDS_SSBO_LIMIT}: per_expert_max={max_per_exp} B, align_step={align_step} experts, max_storage_buffer_range={max_range_bytes} B"
        )));
    }
    let clamped = aligned_fit.min(exp_u64);
    u32::try_from(clamped)
        .map(Some)
        .map_err(|e| Error::Config(format!("{ERR_EXPERT_COUNT_OVERFLOW}: {e}")))
}

/// Invokes `dispatch_fn` across SSBO-safe expert slices of a flat [`QuantProjBindings`].
///
/// Passes `window = None` when `force_window == false` and the full `proj` fits within
/// `max_range_bytes` (preserving the single-dispatch fast path with zero overhead).
///
/// # Errors
/// Returns [`Error`] if alignment/range validation, sub-slicing, or `dispatch_fn` fails.
pub fn for_each_ssbo_safe_proj_window<F>(
    proj: QuantProjBindings<'_>,
    base_window: MoeExpertWindow,
    force_window: bool,
    (max_range_bytes, align_bytes): (u64, u64),
    mut dispatch_fn: F,
) -> Result<()>
where
    F: FnMut(QuantProjBindings<'_>, Option<MoeExpertWindow>) -> Result<()>,
{
    let Some(sub_step) = compute_aligned_expert_sub_window(
        proj,
        base_window.expert_count,
        max_range_bytes,
        align_bytes,
    )?
    else {
        let win = force_window.then_some(base_window);
        return dispatch_fn(proj, win);
    };

    let total_rows = usize::try_from(base_window.expert_count)
        .map_err(|e| Error::Config(format!("{ERR_EXPERT_COUNT_OVERFLOW}: {e}")))?;
    let mut local_start_u32 = 0u32;
    while local_start_u32 < base_window.expert_count {
        let local_count_u32 = sub_step.min(base_window.expert_count - local_start_u32);
        let start_row = usize::try_from(local_start_u32)
            .map_err(|e| Error::Config(format!("{ERR_EXPERT_COUNT_OVERFLOW}: {e}")))?;
        let row_count = usize::try_from(local_count_u32)
            .map_err(|e| Error::Config(format!("{ERR_EXPERT_COUNT_OVERFLOW}: {e}")))?;
        let sub_window = Some(MoeExpertWindow {
            start_expert: base_window.start_expert.saturating_add(local_start_u32),
            expert_count: local_count_u32,
        });
        let w_sub = BindingSlice::rows(proj.w_q, total_rows, start_row, row_count).compute()?;
        match proj.sb {
            QuantScaleBiasBindings::PackedBf16x2(psb) => {
                let psb_sub =
                    BindingSlice::rows(psb, total_rows, start_row, row_count).compute()?;
                dispatch_fn(
                    QuantProjBindings::packed_bf16x2(&w_sub, &psb_sub),
                    sub_window,
                )?;
            }
            QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales) => {
                let s_sub =
                    BindingSlice::rows(scales, total_rows, start_row, row_count).compute()?;
                dispatch_fn(QuantProjBindings::mxfp4(&w_sub, &s_sub), sub_window)?;
            }
            QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
                let s_sub =
                    BindingSlice::rows(scales, total_rows, start_row, row_count).compute()?;
                let b_sub =
                    BindingSlice::rows(biases, total_rows, start_row, row_count).compute()?;
                dispatch_fn(
                    QuantProjBindings::separate_f32(&w_sub, &s_sub, &b_sub),
                    sub_window,
                )?;
            }
            QuantScaleBiasBindings::SlotPool { .. } => {
                return Err(Error::Config(
                    "SlotPool bindings cannot be expert-row sliced".to_owned(),
                ));
            }
        }
        local_start_u32 = local_start_u32.saturating_add(local_count_u32);
    }
    Ok(())
}

/// Invokes `dispatch_fn` across every expert bank of `weights` (taking the zero-overhead
/// single-dispatch fast path with `window = None` whenever `weights` is unbanked and fits inside
/// `max_range_bytes`).
///
/// # Errors
/// Returns [`Error`] if sub-window alignment validation or `dispatch_fn` fails.
pub fn for_each_device_weight_expert_window<F>(
    weights: &DeviceQuantWeights,
    total_experts: u32,
    (max_range_bytes, align_bytes): (u64, u64),
    mut dispatch_fn: F,
) -> Result<()>
where
    F: FnMut(QuantProjBindings<'_>, Option<MoeExpertWindow>) -> Result<()>,
{
    if !weights.is_expert_banked() && weights.max_binding_bytes() <= max_range_bytes {
        return dispatch_fn(QuantProjBindings::from(weights), None);
    }
    for bank in weights.expert_banks(total_experts) {
        let base_window = MoeExpertWindow {
            start_expert: bank.start_expert,
            expert_count: bank.expert_count,
        };
        for_each_ssbo_safe_proj_window(
            bank.proj_bindings(),
            base_window,
            true,
            (max_range_bytes, align_bytes),
            &mut dispatch_fn,
        )?;
    }
    Ok(())
}

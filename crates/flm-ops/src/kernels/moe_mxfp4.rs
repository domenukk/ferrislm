//! Native compact `4.25 bpw` OCP `MXFP4` (`E2M1 + E8M0`) `MoE` gather GEMV and fused `SwiGLU`
//! down-projection kernels (`moe_mxfp4.tmpl.wgsl`) with exact CPU reference implementations.
//!
//! Supports both static stacked expert banks (`slot_stride_words == 0`) and `SlotPool` streaming
//! (`slot_stride_words > 0`), optional per-expert biases (`HAS_BIAS`), and all [`SwigluVariant`]
//! modes (`Standard`, `Clamped`, and `OpenAI` `gpt-oss` `OaiSwiglu`).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex, OnceLock, Weak};

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result, spec::SwigluVariant};
use flm_quant::{MXFP4_GROUP_SIZE, MXFP4_WORDS_PER_GROUP, e2m1_to_f32, e8m0_to_f32};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, layout::ShaderType,
};

use super::norm_lowrank_gated::swiglu_variant_scalar;
use crate::{embedded_spirv::resolve_kernel_spec, shader};

/// Kernel identifier for `gather_qmv_mxfp4_kernel` (`HAS_BIAS = false`).
pub const ID_GATHER_QMV_MXFP4: KernelId = KernelId::new("gather_qmv_mxfp4");
/// Kernel identifier for `gather_qmv_mxfp4_kernel` (`HAS_BIAS = true`).
pub const ID_GATHER_QMV_MXFP4_BIAS: KernelId = KernelId::new("gather_qmv_mxfp4_bias");
/// Kernel identifier for `swiglu_down_proj_mxfp4_kernel` (`HAS_BIAS = false`).
pub const ID_SWIGLU_DOWN_MXFP4: KernelId = KernelId::new("swiglu_down_proj_mxfp4");
/// Kernel identifier for `swiglu_down_proj_mxfp4_kernel` (`HAS_BIAS = true`).
pub const ID_SWIGLU_DOWN_MXFP4_BIAS: KernelId = KernelId::new("swiglu_down_proj_mxfp4_bias");

/// WGSL entry point for `gather_qmv_mxfp4_kernel`.
pub const GATHER_QMV_MXFP4_ENTRY: &str = "gather_qmv_mxfp4_kernel";
/// WGSL entry point for `swiglu_down_proj_mxfp4_kernel`.
pub const SWIGLU_DOWN_MXFP4_ENTRY: &str = "swiglu_down_proj_mxfp4_kernel";

/// Output rows computed per workgroup by `moe_mxfp4.tmpl.wgsl`.
pub const MOE_MXFP4_ROWS_PER_WG: u32 = 8;
/// Default workgroup size (`128` threads) for SG32/SG64 and shared-memory fallback.
pub const MOE_MXFP4_WORKGROUP_SIZE: u32 = 128;
/// Subgroup-16 workgroup size (`64` threads) for Adreno/Apple/SG16 hardware.
pub const MOE_MXFP4_SG16_WORKGROUP_SIZE: u32 = 64;

/// Discriminant for [`SwigluVariant::Standard`] in [`MoeMxfp4Params::swiglu_mode`].
pub const MOE_MXFP4_SWIGLU_STANDARD: u32 = 0;
/// Discriminant for [`SwigluVariant::Clamped`] in [`MoeMxfp4Params::swiglu_mode`].
pub const MOE_MXFP4_SWIGLU_CLAMPED: u32 = 1;
/// Discriminant for [`SwigluVariant::OaiSwiglu`] in [`MoeMxfp4Params::swiglu_mode`].
pub const MOE_MXFP4_SWIGLU_OAI: u32 = 2;

/// High bit of [`MoeMxfp4Params::out_features`] requesting additive accumulation into `out_y`.
pub const MOE_MXFP4_ACCUMULATE_BIT: u32 = 0x8000_0000;
/// Bitmask extracting raw `out_features` from [`MoeMxfp4Params::out_features`].
pub const MOE_MXFP4_OUT_FEATURES_MASK: u32 = 0x7FFF_FFFF;

const MAX_GRID_DIM_X: u32 = 65_535;
const BYTES_PER_U32: usize = 4;
const NIBBLES_PER_U32: usize = 8;
const NIBBLE_MASK: u32 = 0x0F;
const BYTE_BITS: u32 = 8;
const BYTE_MASK: u32 = 0xFF;
const PUSH_PARAMS_64B: usize = 64;
const SG16_WIDTH: u32 = 16;
const SG32_WIDTH: u32 = 32;

/// 64-byte WebGPU-aligned push constants matching `MoeMxfp4Params` in `moe_mxfp4.tmpl.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct MoeMxfp4Params {
    /// Output rows per expert (`bit 31` selects additive accumulation into `out_y`).
    pub out_features: u32,
    /// Reduction width (`in_features`, positive multiple of `32`).
    pub in_features: u32,
    /// Active routed slots (`top_k`; or packed `(total << 8) | active` for gather).
    pub top_k: u32,
    /// Total canonical experts (bounds static `expert_indices[k]`).
    pub num_experts: u32,
    /// `SwiGLU` variant discriminant (`0 = Standard`, `1 = Clamped`, `2 = OaiSwiglu`).
    pub swiglu_mode: u32,
    /// `SwiGLU` clamp limit (`0.0` disables clamping).
    pub swiglu_limit: f32,
    /// `OaiSwiglu` sigmoid alpha (`1.702` for `gpt-oss`).
    pub swiglu_alpha: f32,
    /// `u32` word stride per expert inside static stacked `scales_e8m0`.
    pub expert_s_stride_words: u32,
    /// Per-slot stride in `u32` words for `SlotPool` mode (`0` for static stacked buffers).
    pub slot_stride_words: u32,
    /// Word offset of projection `w_q` inside a `SlotPool` slot (`0` in static mode).
    pub proj_w_offset_words: u32,
    /// 4-byte-aligned byte offset of projection `scales_e8m0` inside a `SlotPool` slot (`0` in static mode).
    pub proj_s_offset_bytes: u32,
    /// First resident expert/slot index handled by this bank or window.
    pub window_base_slot: u32,
    /// Count of experts/slots handled by this bank or window (`0` for unwindowed static stack).
    pub window_slot_count: u32,
    /// First invalid/overflow slot index (`u32::MAX` when unbounded).
    pub overflow_slot_idx: u32,
    /// 16-byte uniform alignment padding word 0.
    pub pad0: u32,
    /// 16-byte uniform alignment padding word 1.
    pub pad1: u32,
}

const _: () = assert!(size_of::<MoeMxfp4Params>() == PUSH_PARAMS_64B);

/// Maps a strongly-typed [`SwigluVariant`] to `(swiglu_mode, swiglu_limit, swiglu_alpha)` push
/// constants for [`MoeMxfp4Params`].
#[inline]
#[must_use]
pub const fn swiglu_variant_to_mxfp4_params(variant: SwigluVariant) -> (u32, f32, f32) {
    match variant {
        SwigluVariant::Standard => (MOE_MXFP4_SWIGLU_STANDARD, 0.0, 1.0),
        SwigluVariant::Clamped { limit } => (MOE_MXFP4_SWIGLU_CLAMPED, limit, 1.0),
        SwigluVariant::OaiSwiglu { alpha, limit } => (MOE_MXFP4_SWIGLU_OAI, limit, alpha),
    }
}

/// Converts raw [`MoeMxfp4Params`] fields back into [`SwigluVariant`].
#[inline]
#[must_use]
pub const fn mxfp4_params_to_swiglu_variant(params: &MoeMxfp4Params) -> SwigluVariant {
    match params.swiglu_mode {
        MOE_MXFP4_SWIGLU_CLAMPED => SwigluVariant::Clamped {
            limit: params.swiglu_limit,
        },
        MOE_MXFP4_SWIGLU_OAI => SwigluVariant::OaiSwiglu {
            alpha: params.swiglu_alpha,
            limit: params.swiglu_limit,
        },
        _ => SwigluVariant::Standard,
    }
}

/// Computes the 4-byte-aligned `u32` scale stride per expert for `(out_features, in_features)`.
#[inline]
#[must_use]
pub const fn mxfp4_expert_scale_stride_words(out_features: usize, in_features: usize) -> usize {
    let groups_per_row = in_features.div_euclid(MXFP4_GROUP_SIZE);
    let total_groups = out_features * groups_per_row;
    total_groups.div_ceil(BYTES_PER_U32)
}

/// Computes the 2D dispatch grid `(ceil(out_features / 8), slots, 1)` for `moe_mxfp4`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `out_features == 0`, `slots == 0`, or grid X exceeds `65_535`.
pub fn moe_mxfp4_dispatch_grid(out_features: u32, slots: u32) -> Result<Dispatch> {
    let raw_out = out_features & MOE_MXFP4_OUT_FEATURES_MASK;
    if raw_out == 0 || slots == 0 {
        return Err(Error::InvalidShape(format!(
            "moe_mxfp4 requires non-zero out_features ({raw_out}) and slots ({slots})"
        )));
    }
    let wgs_x = raw_out.div_ceil(MOE_MXFP4_ROWS_PER_WG);
    if wgs_x > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "moe_mxfp4 row workgroups ({wgs_x}) exceed MAX_GRID_DIM_X ({MAX_GRID_DIM_X})"
        )));
    }
    Ok(Dispatch::new(wgs_x, slots, 1))
}

/// Storage buffer bindings for `gather_qmv_mxfp4_kernel`.
#[derive(Debug)]
pub struct MoeMxfp4GatherBindings<'a> {
    /// Input activation `[in_features]` (`f32`, `read`).
    pub in_x: &'a dyn Binding,
    /// Active expert or `SlotPool` indices `[slots]` (`u32`, `read`).
    pub expert_indices: &'a dyn Binding,
    /// Packed `MXFP4` `E2M1` nibble words (`u32`, `read`).
    pub w_q: &'a dyn Binding,
    /// Packed `E8M0` scale words (`u32`, `read`; may alias `w_q` in `SlotPool` mode).
    pub scales_e8m0: &'a dyn Binding,
    /// Optional `(proj_bias: [num_experts * out_features], canonical_expert_indices: [slots])`.
    pub bias: Option<(&'a dyn Binding, &'a dyn Binding)>,
    /// Output activations `[slots, out_features]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

/// Storage buffer bindings for `swiglu_down_proj_mxfp4_kernel`.
#[derive(Debug)]
pub struct MoeMxfp4DownBindings<'a> {
    /// Routed gate activations `[slots, in_features]` (`f32`, `read`).
    pub gate: &'a dyn Binding,
    /// Routed up activations `[slots, in_features]` (`f32`, `read`).
    pub up: &'a dyn Binding,
    /// Active expert or `SlotPool` indices `[slots]` (`u32`, `read`).
    pub expert_indices: &'a dyn Binding,
    /// Packed `MXFP4` `E2M1` nibble words (`u32`, `read`).
    pub w_q: &'a dyn Binding,
    /// Packed `E8M0` scale words (`u32`, `read`; may alias `w_q` in `SlotPool` mode).
    pub scales_e8m0: &'a dyn Binding,
    /// Optional `(proj_bias: [num_experts * out_features], canonical_expert_indices: [slots])`.
    pub bias: Option<(&'a dyn Binding, &'a dyn Binding)>,
    /// Output activations `[slots, out_features]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CachedMxfp4Key {
    is_swiglu_down: bool,
    has_bias: bool,
}

struct CachedMxfp4Kernel {
    device: Weak<dyn ComputeDevice>,
    key: CachedMxfp4Key,
    kernel: Weak<dyn ComputeKernel>,
}

fn select_mxfp4_subgroup_config(device: &dyn ComputeDevice) -> (u32, bool, bool) {
    let caps = device.caps();
    let sg_ok = caps.subgroup.supports_basic && caps.subgroup.supports_arithmetic;
    let sg_size = caps.effective_subgroup_size();
    if sg_ok && sg_size >= SG32_WIDTH {
        (MOE_MXFP4_WORKGROUP_SIZE, true, false)
    } else if sg_ok && sg_size >= SG16_WIDTH {
        (MOE_MXFP4_SG16_WORKGROUP_SIZE, true, true)
    } else {
        (MOE_MXFP4_WORKGROUP_SIZE, false, false)
    }
}

fn compile_moe_mxfp4_uncached(
    device: &dyn ComputeDevice,
    is_swiglu_down: bool,
    has_bias: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let (wg_size, subgroup, sg16) = select_mxfp4_subgroup_config(device);
    let tpl = shader::moe_mxfp4::Params::builder()
        .workgroup_size(wg_size)
        .is_swiglu_down(is_swiglu_down)
        .subgroup(subgroup)
        .sg16(sg16)
        .has_bias(has_bias)
        .build()
        .template();
    let (id, entry) = match (is_swiglu_down, has_bias) {
        (false, false) => (ID_GATHER_QMV_MXFP4, GATHER_QMV_MXFP4_ENTRY),
        (false, true) => (ID_GATHER_QMV_MXFP4_BIAS, GATHER_QMV_MXFP4_ENTRY),
        (true, false) => (ID_SWIGLU_DOWN_MXFP4, SWIGLU_DOWN_MXFP4_ENTRY),
        (true, true) => (ID_SWIGLU_DOWN_MXFP4_BIAS, SWIGLU_DOWN_MXFP4_ENTRY),
    };
    let spec = resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|err| match super::device_error(&err) {
            Error::Compute(reason) => Error::Compute(format!("compile {id} failed: {reason}")),
            other => other,
        })
}

/// Compiles (or retrieves from per-device cache) `gather_qmv_mxfp4_kernel` or
/// `swiglu_down_proj_mxfp4_kernel`.
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if compilation or cache locking fails.
pub fn get_or_compile_moe_mxfp4_kernel(
    device: &Arc<dyn ComputeDevice>,
    is_swiglu_down: bool,
    has_bias: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedMxfp4Kernel>>> = OnceLock::new();
    let key = CachedMxfp4Key {
        is_swiglu_down,
        has_bias,
    };
    let mut entries = CACHE
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("moe_mxfp4 cache lock poisoned: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0 && entry.kernel.strong_count() > 0);
    let dev_key = Arc::downgrade(device);
    if let Some(existing) = entries
        .iter()
        .find(|entry| Weak::ptr_eq(&entry.device, &dev_key) && entry.key == key)
        .and_then(|entry| entry.kernel.upgrade())
    {
        return Ok(existing);
    }
    let kernel = compile_moe_mxfp4_uncached(device.as_ref(), is_swiglu_down, has_bias)?;
    entries.push(CachedMxfp4Kernel {
        device: dev_key,
        key,
        kernel: Arc::downgrade(&kernel),
    });
    drop(entries);
    Ok(kernel)
}

fn validate_mxfp4_params(params: &MoeMxfp4Params) -> Result<()> {
    let raw_out = params.out_features & MOE_MXFP4_OUT_FEATURES_MASK;
    if raw_out == 0
        || params.in_features == 0
        || !usize::try_from(params.in_features).is_ok_and(|k| k.is_multiple_of(MXFP4_GROUP_SIZE))
    {
        return Err(Error::InvalidShape(format!(
            "moe_mxfp4 invalid dims out_features={raw_out}, in_features={} (must be non-zero multiple of {MXFP4_GROUP_SIZE})",
            params.in_features
        )));
    }
    if params.slot_stride_words > 0 && !params.proj_s_offset_bytes.is_multiple_of(4) {
        return Err(Error::InvalidShape(format!(
            "moe_mxfp4 proj_s_offset_bytes ({}) must be 4-byte aligned in SlotPool mode",
            params.proj_s_offset_bytes
        )));
    }
    Ok(())
}

/// Records `gather_qmv_mxfp4_kernel` onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry or [`Error::Compute`]/[`Error::DeviceLost`]
/// on command recording failure.
pub fn record_gather_qmv_mxfp4(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &MoeMxfp4GatherBindings<'_>,
    slots: u32,
    params: MoeMxfp4Params,
) -> Result<()> {
    validate_mxfp4_params(&params)?;
    let grid = moe_mxfp4_dispatch_grid(params.out_features, slots)?;
    if let Some((proj_bias, canon_indices)) = bindings.bias {
        stream
            .dispatch_pushed(
                kernel,
                grid,
                &[
                    bindings.in_x,
                    bindings.expert_indices,
                    bindings.w_q,
                    bindings.scales_e8m0,
                    proj_bias,
                    canon_indices,
                    bindings.out_y,
                ],
                &params,
            )
            .map_err(|err| super::device_error(&err))
    } else {
        stream
            .dispatch_pushed(
                kernel,
                grid,
                &[
                    bindings.in_x,
                    bindings.expert_indices,
                    bindings.w_q,
                    bindings.scales_e8m0,
                    bindings.out_y,
                ],
                &params,
            )
            .map_err(|err| super::device_error(&err))
    }
}

/// Records `swiglu_down_proj_mxfp4_kernel` onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry or [`Error::Compute`]/[`Error::DeviceLost`]
/// on command recording failure.
pub fn record_swiglu_down_mxfp4(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &MoeMxfp4DownBindings<'_>,
    slots: u32,
    params: MoeMxfp4Params,
) -> Result<()> {
    validate_mxfp4_params(&params)?;
    let grid = moe_mxfp4_dispatch_grid(params.out_features, slots)?;
    if let Some((proj_bias, canon_indices)) = bindings.bias {
        stream
            .dispatch_pushed(
                kernel,
                grid,
                &[
                    bindings.gate,
                    bindings.up,
                    bindings.expert_indices,
                    bindings.w_q,
                    bindings.scales_e8m0,
                    proj_bias,
                    canon_indices,
                    bindings.out_y,
                ],
                &params,
            )
            .map_err(|err| super::device_error(&err))
    } else {
        stream
            .dispatch_pushed(
                kernel,
                grid,
                &[
                    bindings.gate,
                    bindings.up,
                    bindings.expert_indices,
                    bindings.w_q,
                    bindings.scales_e8m0,
                    bindings.out_y,
                ],
                &params,
            )
            .map_err(|err| super::device_error(&err))
    }
}

const NIBBLE_LANE_SHIFTS: [(usize, u32); NIBBLES_PER_U32] = [
    (0, 0),
    (1, 4),
    (2, 8),
    (3, 12),
    (4, 16),
    (5, 20),
    (6, 24),
    (7, 28),
];

#[inline]
fn f32_or_zero(slice: &[f32], idx: usize) -> f32 {
    match slice.get(idx) {
        Some(&val) => val,
        None => 0.0,
    }
}

#[inline]
fn u32_or_zero(slice: &[u32], idx: usize) -> u32 {
    match slice.get(idx) {
        Some(&val) => val,
        None => 0,
    }
}

fn resolve_slot_cpu(
    params: &MoeMxfp4Params,
    expert_indices: &[u32],
    k_idx: usize,
) -> (bool, bool, usize) {
    let exp_idx = u32_or_zero(expert_indices, k_idx);
    let first_exp = u32_or_zero(expert_indices, 0);
    let is_dup = k_idx > 0 && exp_idx == first_exp;
    let is_slot_pool = params.slot_stride_words > 0;
    let is_windowed = is_slot_pool || params.window_slot_count > 0;
    let window_end = params
        .window_base_slot
        .saturating_add(params.window_slot_count);
    let within_window = exp_idx >= params.window_base_slot
        && exp_idx < window_end
        && exp_idx < params.overflow_slot_idx;
    let within_stack = exp_idx < params.num_experts;
    let in_range = !is_dup
        && if is_windowed {
            within_window
        } else {
            within_stack
        };
    let should_zero = is_dup || exp_idx >= params.overflow_slot_idx;
    let local_exp = if is_windowed {
        exp_idx.saturating_sub(params.window_base_slot) as usize
    } else {
        exp_idx as usize
    };
    (in_range, should_zero, local_exp)
}

fn dot_mxfp4_row_cpu(
    w_q: &[u32],
    scales_e8m0: &[u32],
    row_w_base: usize,
    expert_s_base_words: usize,
    row_group_base: usize,
    groups_per_row: usize,
    act: &[f32],
) -> f32 {
    let mut acc = 0.0_f32;
    for g in 0..groups_per_row {
        let flat_g = row_group_base + g;
        let sw = u32_or_zero(scales_e8m0, expert_s_base_words + (flat_g >> 2));
        let shift = match flat_g & 3 {
            0 => 0_u32,
            1 => BYTE_BITS,
            2 => BYTE_BITS * 2,
            _ => BYTE_BITS * 3,
        };
        let [e8m0, ..] = ((sw >> shift) & BYTE_MASK).to_le_bytes();
        let scale = e8m0_to_f32(e8m0);
        let w_off = g * MXFP4_WORDS_PER_GROUP;
        let mut group_dot = 0.0_f32;
        for sub in 0..MXFP4_WORDS_PER_GROUP {
            let word = u32_or_zero(w_q, row_w_base + w_off + sub);
            let x_base = (w_off + sub) * NIBBLES_PER_U32;
            for (nib, nib_shift) in NIBBLE_LANE_SHIFTS {
                let [code, ..] = ((word >> nib_shift) & NIBBLE_MASK).to_le_bytes();
                let xv = f32_or_zero(act, x_base + nib);
                group_dot += e2m1_to_f32(code) * xv;
            }
        }
        acc = scale.mul_add(group_dot, acc);
    }
    acc
}

/// Exact CPU reference for `gather_qmv_mxfp4_kernel` (static + `SlotPool`, optional per-expert bias).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid dimensions.
pub fn gather_qmv_mxfp4_cpu(
    in_x: &[f32],
    expert_indices: &[u32],
    w_q: &[u32],
    scales_e8m0: &[u32],
    bias: Option<(&[f32], &[u32])>,
    params: &MoeMxfp4Params,
    out_y: &mut [f32],
) -> Result<()> {
    validate_mxfp4_params(params)?;
    let out_feat = (params.out_features & MOE_MXFP4_OUT_FEATURES_MASK) as usize;
    let accumulate = (params.out_features & MOE_MXFP4_ACCUMULATE_BIT) != 0;
    let in_feat = params.in_features as usize;
    let words_per_row = in_feat.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = in_feat.div_euclid(MXFP4_GROUP_SIZE);
    let packed_total = (params.top_k >> 8) & 0xFF;
    let active_k = if packed_total != 0 {
        (params.top_k & 0xFF) as usize
    } else {
        params.top_k as usize
    };
    let is_slot_pool = params.slot_stride_words > 0;
    for k_idx in 0..active_k {
        let (in_range, should_zero, local_exp) = resolve_slot_cpu(params, expert_indices, k_idx);
        let (expert_w_base, expert_s_base_words) = if is_slot_pool {
            (
                local_exp * (params.slot_stride_words as usize)
                    + (params.proj_w_offset_words as usize),
                local_exp * (params.slot_stride_words as usize)
                    + ((params.proj_s_offset_bytes as usize) >> 2),
            )
        } else {
            (
                local_exp * out_feat * words_per_row,
                local_exp * (params.expert_s_stride_words as usize),
            )
        };
        let canon_exp = bias.and_then(|(_, ids)| ids.get(k_idx).copied().map(|v| v as usize));
        for row in 0..out_feat {
            let out_idx = k_idx * out_feat + row;
            let Some(dst) = out_y.get_mut(out_idx) else {
                continue;
            };
            if in_range {
                let val = dot_mxfp4_row_cpu(
                    w_q,
                    scales_e8m0,
                    expert_w_base + row * words_per_row,
                    expert_s_base_words,
                    row * groups_per_row,
                    groups_per_row,
                    in_x,
                );
                let b_val = match (bias, canon_exp) {
                    (Some((b_rows, _)), Some(ce)) => f32_or_zero(b_rows, ce * out_feat + row),
                    _ => 0.0,
                };
                if accumulate {
                    *dst += val + b_val;
                } else {
                    *dst = val + b_val;
                }
            } else if !accumulate && should_zero {
                *dst = 0.0;
            }
        }
    }
    Ok(())
}

/// Exact CPU reference for `swiglu_down_proj_mxfp4_kernel` (static + `SlotPool`, optional bias,
/// and all [`SwigluVariant`] activation modes).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid dimensions.
pub fn swiglu_down_proj_mxfp4_cpu(
    (gate, up): (&[f32], &[f32]),
    expert_indices: &[u32],
    (w_q, scales_e8m0): (&[u32], &[u32]),
    bias: Option<(&[f32], &[u32])>,
    params: &MoeMxfp4Params,
    slots: usize,
    out_y: &mut [f32],
) -> Result<()> {
    validate_mxfp4_params(params)?;
    let out_feat = (params.out_features & MOE_MXFP4_OUT_FEATURES_MASK) as usize;
    let accumulate = (params.out_features & MOE_MXFP4_ACCUMULATE_BIT) != 0;
    let in_feat = params.in_features as usize;
    let words_per_row = in_feat.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = in_feat.div_euclid(MXFP4_GROUP_SIZE);
    let variant = mxfp4_params_to_swiglu_variant(params);
    let is_slot_pool = params.slot_stride_words > 0;
    let mut act = vec![0.0_f32; in_feat];
    for k_idx in 0..slots {
        let (in_range, should_zero, local_exp) = resolve_slot_cpu(params, expert_indices, k_idx);
        if in_range {
            let act_base = k_idx * in_feat;
            for (d, slot) in act.iter_mut().enumerate() {
                let g_v = f32_or_zero(gate, act_base + d);
                let u_v = f32_or_zero(up, act_base + d);
                *slot = swiglu_variant_scalar(variant, g_v, u_v);
            }
        }
        let (expert_w_base, expert_s_base_words) = if is_slot_pool {
            (
                local_exp * (params.slot_stride_words as usize)
                    + (params.proj_w_offset_words as usize),
                local_exp * (params.slot_stride_words as usize)
                    + ((params.proj_s_offset_bytes as usize) >> 2),
            )
        } else {
            (
                local_exp * out_feat * words_per_row,
                local_exp * (params.expert_s_stride_words as usize),
            )
        };
        let canon_exp = bias.and_then(|(_, ids)| ids.get(k_idx).copied().map(|v| v as usize));
        for row in 0..out_feat {
            let out_idx = k_idx * out_feat + row;
            let Some(dst) = out_y.get_mut(out_idx) else {
                continue;
            };
            if in_range {
                let val = dot_mxfp4_row_cpu(
                    w_q,
                    scales_e8m0,
                    expert_w_base + row * words_per_row,
                    expert_s_base_words,
                    row * groups_per_row,
                    groups_per_row,
                    &act,
                );
                let b_val = match (bias, canon_exp) {
                    (Some((b_rows, _)), Some(ce)) => f32_or_zero(b_rows, ce * out_feat + row),
                    _ => 0.0,
                };
                if accumulate {
                    *dst += val + b_val;
                } else {
                    *dst = val + b_val;
                }
            } else if !accumulate && should_zero {
                *dst = 0.0;
            }
        }
    }
    Ok(())
}

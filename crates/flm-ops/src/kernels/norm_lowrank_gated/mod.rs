//! Portable GPU kernels and exact CPU references for `GigaChat4` (`GatedNorm`, clamped `SwiGLU`,
//! scaled sigmoid gate multiply) and `N`-stream `mHC` (`Sinkhorn-Knopp` projection + stream
//! mixing) (`Track L201`).
//!
//! Pairs `crates/flm-ops/shaders/norm_lowrank_gated.tmpl.wgsl` and
//! `crates/flm-ops/shaders/gigachat_ops.tmpl.wgsl` with deterministic CPU references.

#![forbid(unsafe_code)]

mod cpu;

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
pub(crate) use cpu::rmsnorm_lowrank_gated_cpu_with_layout;
pub use cpu::{
    add_routed_expert_bias_cpu, clamp_gate_up_cpu, clamped_swiglu_cpu, clamped_swiglu_scalar,
    mhc_pre_read_cpu, mhc_res_post_write_cpu, mhc_sinkhorn_project_cpu, mul_sigmoid_cpu,
    oai_swiglu_cpu, oai_swiglu_scalar, pack_lowrank_gate_bf16x2, rmsnorm_lowrank_gated_batch_cpu,
    rmsnorm_lowrank_gated_cpu, swiglu_variant_scalar, transpose_lowrank_gate_down,
    unpack_lowrank_gate_bf16x2,
};
use flm_common::{Error, Result};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch,
    kernel::{KernelId, KernelSpec},
    layout::ShaderType,
};

use crate::{embedded_spirv::resolve_kernel_spec, kernels::device_error, shader};

/// Workgroup size for `norm_lowrank_gated_kernel` (`256`).
pub const NORM_LOWRANK_GATED_WORKGROUP_SIZE: u32 = 256;
/// Workgroup size for `gigachat_ops.tmpl.wgsl` kernels (`256`).
pub const GIGACHAT_OPS_WORKGROUP_SIZE: u32 = 256;
/// Maximum bottleneck rank supported by `norm_lowrank_gated_kernel` (`64`).
pub const LOWRANK_GATED_NORM_MAX_RANK: usize = 64;
/// Maximum `hidden_dim` cached in `norm_lowrank_gated_kernel`'s 12 KiB shared-memory buffer (`3072`).
pub const LOWRANK_GATED_NORM_MAX_CACHED_DIM: usize = 3072;
/// Maximum parallel stream count `N` supported by `mhc_stream_mix_kernel` (`8`).
pub const MHC_MAX_STREAMS: usize = 8;
/// Default `Sinkhorn-Knopp` alternating normalization iteration count (`20`).
pub const MHC_DEFAULT_SINKHORN_ITERS: usize = 20;
/// Minimum hardware subgroup width required to enable subgroup reductions (`16`).
pub const LOWRANK_NORM_MIN_SUBGROUP_SIZE: u32 = 16;

const LAYOUT_CLAMPED_SWIGLU: u32 = 0;
const LAYOUT_MUL_SIGMOID: u32 = 1;
const LAYOUT_MHC_STREAM_MIX: u32 = 2;
const LAYOUT_CLAMP_GATE_UP: u32 = 3;
const LAYOUT_OAI_SWIGLU: u32 = 4;
const LAYOUT_ADD_ROUTED_EXPERT_BIAS: u32 = 5;

const BYTES_PER_WORD: usize = 4;
const BF16_PAIR_ELEMS: usize = 2;
const MAX_GRID_DIM_X: u32 = 65_535;
pub(super) const SIGMOID_CLAMP_LIMIT: f32 = 80.0;
const MIN_DUMMY_ELEMS: usize = 1;
const PUSH_PARAMS_16B: usize = 16;

/// Kernel identifier for `norm_lowrank_gated_kernel`.
pub const ID_NORM_LOWRANK_GATED: KernelId = KernelId::new("norm_lowrank_gated");
/// Kernel identifier for `clamped_swiglu_kernel`.
pub const ID_CLAMPED_SWIGLU: KernelId = KernelId::new("clamped_swiglu");
/// Kernel identifier for `clamp_gate_up_kernel`.
pub const ID_CLAMP_GATE_UP: KernelId = KernelId::new("clamp_gate_up");
/// Kernel identifier for `mul_sigmoid_kernel`.
pub const ID_MUL_SIGMOID: KernelId = KernelId::new("mul_sigmoid");
/// Kernel identifier for `mhc_stream_mix_kernel`.
pub const ID_MHC_STREAM_MIX: KernelId = KernelId::new("mhc_stream_mix");
/// Kernel identifier for `oai_swiglu_kernel`.
pub const ID_OAI_SWIGLU: KernelId = KernelId::new("oai_swiglu");
/// Kernel identifier for `add_routed_expert_bias_kernel`.
pub const ID_ADD_ROUTED_EXPERT_BIAS: KernelId = KernelId::new("add_routed_expert_bias");

/// WGSL entry point for fused low-rank gated `RMSNorm`.
pub const NORM_LOWRANK_GATED_ENTRY: &str = "norm_lowrank_gated_kernel";
/// WGSL entry point for clamped `SwiGLU`.
pub const CLAMPED_SWIGLU_ENTRY: &str = "clamped_swiglu_kernel";
/// WGSL entry point for non-aliasing `(gate, up)` pre-clamping ahead of fused `swiglu_down_proj`.
pub const CLAMP_GATE_UP_ENTRY: &str = "clamp_gate_up_kernel";
/// WGSL entry point for scaled sigmoid elementwise multiply.
pub const MUL_SIGMOID_ENTRY: &str = "mul_sigmoid_kernel";
/// WGSL entry point for `N`-stream `mHC` stream mixing.
pub const MHC_STREAM_MIX_ENTRY: &str = "mhc_stream_mix_kernel";
/// WGSL entry point for `OpenAI` `gpt-oss` `SwiGLU`.
pub const OAI_SWIGLU_ENTRY: &str = "oai_swiglu_kernel";
/// WGSL entry point for routed per-expert bias add.
pub const ADD_ROUTED_EXPERT_BIAS_ENTRY: &str = "add_routed_expert_bias_kernel";

/// Weight storage layout for `in_gate_up` and `in_gate_down` in `norm_lowrank_gated_kernel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LowRankGateWeightLayout {
    /// Row-major `f32` `gate_up: [rank, dim]` and `gate_down: [dim, rank]`.
    #[default]
    RowMajorF32,
    /// Coalesced unit-stride `f32` `gate_up: [rank, dim]` and `gate_down_t: [rank, dim]`.
    TransposedF32,
    /// Coalesced packed `bf16x2` (`u32`) `gate_up: [rank, dim / 2]` and `gate_down_t: [rank, dim / 2]`
    /// (`dim` must be even; halves VRAM & DRAM bandwidth, exact for `BF16` checkpoints).
    TransposedBf16x2,
}

impl LowRankGateWeightLayout {
    /// Returns `(TRANSPOSED_DOWN, PACKED_BF16)` template flags for `norm_lowrank_gated.tmpl.wgsl`.
    #[inline]
    #[must_use]
    pub const fn shader_flags(self) -> (bool, bool) {
        match self {
            Self::RowMajorF32 => (false, false),
            Self::TransposedF32 => (true, false),
            Self::TransposedBf16x2 => (true, true),
        }
    }
}

/// Operating mode for `mhc_stream_mix_kernel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MhcMixMode {
    /// Mode `0`: `out_branch[j] = sum_{s=0..N-1} h_pre[s] * in_streams[s * dim + j]`.
    PreRead = 0,
    /// Mode `1`: `out_streams[t * dim + j] = sum_s h_res[t * N + s] * in_streams[s * dim + j] + h_post[t] * in_branch[j]`.
    ResPostWrite = 1,
}

impl MhcMixMode {
    /// Returns the raw push-constant `u32` discriminant (`0` or `1`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// 16-byte WebGPU-aligned push constants for `norm_lowrank_gated_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct LowRankGatedNormParams {
    /// Hidden width per token (`dim > 0`).
    pub hidden_dim: u32,
    /// Bottleneck projection rank (`1..=64`).
    pub rank: u32,
    /// Positive finite `RMSNorm` epsilon (`> 0.0`).
    pub eps: f32,
    /// Scalar gate output multiplier (`gating_weight`).
    pub gating_weight: f32,
}

const _: () = assert!(size_of::<LowRankGatedNormParams>() == PUSH_PARAMS_16B);

/// 16-byte WebGPU-aligned push constants for `clamped_swiglu_kernel` and `clamp_gate_up_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct ClampedSwigluParams {
    /// Total element count.
    pub num_elements: u32,
    /// Clamp bound (`> 0.0` clamps `gate <= limit` and `up in [-limit, limit]`; `<= 0.0` disables).
    pub limit: f32,
    /// Workgroup `X` stride for 2D grid wrap (`> 0`).
    pub grid_stride_x: u32,
    /// 16-byte WebGPU alignment field (`0`).
    pub reserved: u32,
}

const _: () = assert!(size_of::<ClampedSwigluParams>() == PUSH_PARAMS_16B);

/// 16-byte WebGPU-aligned push constants for `mul_sigmoid_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct MulSigmoidParams {
    /// Total element count.
    pub num_elements: u32,
    /// Output scalar multiplier (default `1.0`).
    pub scale: f32,
    /// Workgroup `X` stride for 2D grid wrap (`> 0`).
    pub grid_stride_x: u32,
    /// 16-byte WebGPU alignment field (`0`).
    pub reserved: u32,
}

const _: () = assert!(size_of::<MulSigmoidParams>() == PUSH_PARAMS_16B);

/// 16-byte WebGPU-aligned push constants for `mhc_stream_mix_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct MhcStreamMixParams {
    /// Per-stream hidden width (`dim`).
    pub dim: u32,
    /// Active stream count `N` (`1..=8`).
    pub num_streams: u32,
    /// Mode discriminant (`0 = PreRead`, `1 = ResPostWrite`).
    pub mode: u32,
    /// 16-byte WebGPU alignment field (`0`).
    pub reserved: u32,
}

const _: () = assert!(size_of::<MhcStreamMixParams>() == PUSH_PARAMS_16B);

/// 16-byte WebGPU-aligned push constants for `oai_swiglu_kernel` (`LAYOUT = 4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct OaiSwigluParams {
    /// Total element count.
    pub num_elements: u32,
    /// Upper clamp bound for `gate` and symmetric bound `[-limit, limit]` for `up`.
    pub limit: f32,
    /// Sigmoid scaling coefficient (`1.702` for `gpt-oss`).
    pub alpha: f32,
    /// Workgroup `X` stride for 2D grid wrap (`> 0`).
    pub grid_stride_x: u32,
}

const _: () = assert!(size_of::<OaiSwigluParams>() == PUSH_PARAMS_16B);

/// 16-byte WebGPU-aligned push constants for `add_routed_expert_bias_kernel` (`LAYOUT = 5`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct AddRoutedExpertBiasParams {
    /// Feature width per expert row.
    pub out_features: u32,
    /// Number of routed expert slots.
    pub top_k: u32,
    /// Total canonical experts in `bias_rows`.
    pub num_experts: u32,
    /// 16-byte WebGPU alignment field (`0`).
    pub reserved: u32,
}

const _: () = assert!(size_of::<AddRoutedExpertBiasParams>() == PUSH_PARAMS_16B);

/// Storage buffer bindings (`0..=2`) for [`record_add_routed_expert_bias`].
#[derive(Debug)]
pub struct AddRoutedExpertBiasBindings<'a> {
    /// Stacked per-expert bias rows `[num_experts, out_features]` (`f32`, `read`).
    pub bias_rows: &'a dyn Binding,
    /// Canonical routed expert indices `[top_k]` (`u32`, `read`).
    pub expert_indices: &'a dyn Binding,
    /// Expert output activations `[top_k, out_features]` (`f32`, `read_write`).
    pub inout_y: &'a dyn Binding,
}

/// Storage buffer bindings (`0..=4`) for [`record_norm_lowrank_gated`].
#[derive(Debug)]
pub struct LowRankGatedNormBindings<'a> {
    /// Input activations `[num_tokens, hidden_dim]` (`f32`, `read`).
    pub in_x: &'a dyn Binding,
    /// `RMSNorm` gamma weights `[hidden_dim]` (`f32`, `read`).
    pub in_weight: &'a dyn Binding,
    /// Low-rank up projection (`[rank, dim]` `f32` or `[rank, dim/2]` `bf16x2` `u32`, `read`).
    pub in_gate_up: &'a dyn Binding,
    /// Low-rank down projection (`[dim, rank]`/`[rank, dim]` `f32` or `[rank, dim/2]` `bf16x2`, `read`).
    pub in_gate_down: &'a dyn Binding,
    /// Output activations `[num_tokens, hidden_dim]` (`f32`, `read_write`, non-aliasing).
    pub out_y: &'a dyn Binding,
}

/// Storage buffer bindings (`0..=2`) for [`record_clamped_swiglu`].
#[derive(Debug)]
pub struct ClampedSwigluBindings<'a> {
    /// Gate projection activations `[num_elements]` (`f32`, `read`).
    pub in_gate: &'a dyn Binding,
    /// Up projection activations `[num_elements]` (`f32`, `read`).
    pub in_up: &'a dyn Binding,
    /// Output activations `[num_elements]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

/// Storage buffer bindings (`0..=3`) for [`record_clamp_gate_up`].
#[derive(Debug)]
pub struct ClampGateUpBindings<'a> {
    /// Unclamped gate projection activations `[num_elements]` (`f32`, `read`).
    pub in_gate: &'a dyn Binding,
    /// Unclamped up projection activations `[num_elements]` (`f32`, `read`).
    pub in_up: &'a dyn Binding,
    /// Clamped gate activations `[num_elements]` (`f32`, `read_write`, non-aliasing).
    pub out_gate: &'a dyn Binding,
    /// Clamped up activations `[num_elements]` (`f32`, `read_write`, non-aliasing).
    pub out_up: &'a dyn Binding,
}

/// Storage buffer bindings (`0..=2`) for [`record_mul_sigmoid`].
#[derive(Debug)]
pub struct MulSigmoidBindings<'a> {
    /// Primary input tensor `[num_elements]` (`f32`, `read`).
    pub in_x: &'a dyn Binding,
    /// Pre-sigmoid gate logits `[num_elements]` (`f32`, `read`).
    pub in_gate: &'a dyn Binding,
    /// Output tensor `[num_elements]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

/// Storage buffer bindings (`0..=3`) for [`record_mhc_stream_mix`].
#[derive(Debug)]
pub struct MhcStreamMixBindings<'a> {
    /// Input residual streams `[num_streams, dim]` (`f32`, `read`).
    pub in_streams: &'a dyn Binding,
    /// Branch output `[dim]` (`f32`, `read`; may alias a `>= 4`-byte dummy binding in `PreRead`).
    pub in_branch: &'a dyn Binding,
    /// Packed coefficient slice `[h_pre(N), h_post(N), h_res(N * N)]` (`f32`, `read`).
    pub coeffs: &'a dyn Binding,
    /// Output buffer (`[dim]` for `PreRead`, `[num_streams, dim]` for `ResPostWrite`, `read_write`).
    pub out_buf: &'a dyn Binding,
}

fn to_u32(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).map_err(|err| Error::InvalidShape(format!("{label} overflows u32: {err}")))
}

pub(super) fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::InvalidShape(format!("{label} overflows usize")))
}

fn bindings_alias(a: &dyn Binding, b: &dyn Binding) -> bool {
    if !core::ptr::addr_eq(a.buffer(), b.buffer()) {
        return false;
    }
    let a_start = a.offset_bytes();
    let a_end = a_start.saturating_add(a.size_bytes());
    let b_start = b.offset_bytes();
    let b_end = b_start.saturating_add(b.size_bytes());
    a_start < b_end && b_start < a_end
}

fn check_min_word_bytes(binding: &dyn Binding, elems: usize, label: &str) -> Result<()> {
    let _elems_u32 = to_u32(elems, label)?;
    let bytes = checked_mul(elems, BYTES_PER_WORD, label)?;
    let need = u64::try_from(bytes)
        .map_err(|err| Error::InvalidShape(format!("{label} byte length overflows u64: {err}")))?;
    if binding.size_bytes() < need {
        return Err(Error::InvalidShape(format!(
            "{label} binding holds {} bytes, need at least {need}",
            binding.size_bytes()
        )));
    }
    Ok(())
}

fn wrapped_linear_dispatch(num_elements: usize, wg_size: u32) -> Result<(Dispatch, u32)> {
    let total_u32 = to_u32(num_elements, "num_elements")?;
    let total_wgs = total_u32.div_ceil(wg_size);
    if total_wgs <= MAX_GRID_DIM_X {
        return Ok((Dispatch::linear(total_wgs), total_wgs));
    }
    let grid_y = total_wgs.div_ceil(MAX_GRID_DIM_X);
    if grid_y > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "wrapped 2D dispatch grid_y ({grid_y}) exceeds {MAX_GRID_DIM_X}"
        )));
    }
    Ok((Dispatch::new(MAX_GRID_DIM_X, grid_y, 1), MAX_GRID_DIM_X))
}

fn compile_spec(
    device: &dyn ComputeDevice,
    id: KernelId,
    entry: &'static str,
    tpl: &wgsl_tmpl::Template,
) -> Result<Arc<dyn ComputeKernel>> {
    let spec: KernelSpec<'_> = resolve_kernel_spec(device, id, entry, Some(tpl), None);
    device
        .compile(&spec)
        .map_err(|err| match device_error(&err) {
            Error::Compute(reason) => {
                Error::Compute(format!("failed to compile {id} ({entry}): {reason}"))
            }
            other => other,
        })
}

/// Returns `true` when `device` supports subgroup arithmetic suitable for `norm_lowrank_gated`.
#[must_use]
pub fn device_supports_lowrank_norm_subgroups(device: &dyn ComputeDevice) -> bool {
    let caps = device.caps();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() >= LOWRANK_NORM_MIN_SUBGROUP_SIZE
}

/// Compiles `norm_lowrank_gated_kernel` for the requested [`LowRankGateWeightLayout`] and optional
/// `SUBGROUP` override.
///
/// # Errors
/// Returns [`Error::DeviceLost`] if the device was lost or [`Error::Compute`] if
/// `force_subgroup == Some(true)` on a device lacking subgroup support or compilation fails.
pub fn compile_norm_lowrank_gated_with_layout(
    device: &dyn ComputeDevice,
    layout: LowRankGateWeightLayout,
    force_subgroup: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    let supported = device_supports_lowrank_norm_subgroups(device);
    let subgroup = match force_subgroup {
        Some(true) if !supported => {
            return Err(Error::Compute(
                "requested subgroup norm_lowrank_gated kernel on device without subgroup arithmetic support"
                    .to_owned(),
            ));
        }
        Some(flag) => flag,
        None => supported,
    };
    let (transposed_down, packed_bf16) = layout.shader_flags();
    let tpl = shader::norm_lowrank_gated::Params::builder()
        .workgroup_size(NORM_LOWRANK_GATED_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .transposed_down(transposed_down)
        .packed_bf16(packed_bf16)
        .build()
        .template();
    compile_spec(
        device,
        ID_NORM_LOWRANK_GATED,
        NORM_LOWRANK_GATED_ENTRY,
        &tpl,
    )
}

/// Compiles `norm_lowrank_gated_kernel` (`RowMajorF32` layout) with optional `SUBGROUP` override.
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if compilation fails.
pub fn compile_norm_lowrank_gated_kernel(
    device: &dyn ComputeDevice,
    force_subgroup: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_norm_lowrank_gated_with_layout(
        device,
        LowRankGateWeightLayout::RowMajorF32,
        force_subgroup,
    )
}

/// Compiles `clamped_swiglu_kernel` (`gigachat_ops` `LAYOUT = 0`).
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if shader compilation fails.
pub fn compile_clamped_swiglu_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::gigachat_ops::Params::builder()
        .workgroup_size(GIGACHAT_OPS_WORKGROUP_SIZE)
        .layout(LAYOUT_CLAMPED_SWIGLU)
        .build()
        .template();
    compile_spec(device, ID_CLAMPED_SWIGLU, CLAMPED_SWIGLU_ENTRY, &tpl)
}

/// Compiles `clamp_gate_up_kernel` (`gigachat_ops` `LAYOUT = 3`).
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if shader compilation fails.
pub fn compile_clamp_gate_up_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::gigachat_ops::Params::builder()
        .workgroup_size(GIGACHAT_OPS_WORKGROUP_SIZE)
        .layout(LAYOUT_CLAMP_GATE_UP)
        .build()
        .template();
    compile_spec(device, ID_CLAMP_GATE_UP, CLAMP_GATE_UP_ENTRY, &tpl)
}

/// Compiles `oai_swiglu_kernel` (`gigachat_ops` `LAYOUT = 4`).
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if shader compilation fails.
pub fn compile_oai_swiglu_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::gigachat_ops::Params::builder()
        .workgroup_size(GIGACHAT_OPS_WORKGROUP_SIZE)
        .layout(LAYOUT_OAI_SWIGLU)
        .build()
        .template();
    compile_spec(device, ID_OAI_SWIGLU, OAI_SWIGLU_ENTRY, &tpl)
}

/// Compiles `add_routed_expert_bias_kernel` (`gigachat_ops` `LAYOUT = 5`).
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if shader compilation fails.
pub fn compile_add_routed_expert_bias_kernel(
    device: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::gigachat_ops::Params::builder()
        .workgroup_size(GIGACHAT_OPS_WORKGROUP_SIZE)
        .layout(LAYOUT_ADD_ROUTED_EXPERT_BIAS)
        .build()
        .template();
    compile_spec(
        device,
        ID_ADD_ROUTED_EXPERT_BIAS,
        ADD_ROUTED_EXPERT_BIAS_ENTRY,
        &tpl,
    )
}

/// Compiles `mul_sigmoid_kernel` (`gigachat_ops` `LAYOUT = 1`).
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if shader compilation fails.
pub fn compile_mul_sigmoid_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::gigachat_ops::Params::builder()
        .workgroup_size(GIGACHAT_OPS_WORKGROUP_SIZE)
        .layout(LAYOUT_MUL_SIGMOID)
        .build()
        .template();
    compile_spec(device, ID_MUL_SIGMOID, MUL_SIGMOID_ENTRY, &tpl)
}

/// Compiles `mhc_stream_mix_kernel` (`gigachat_ops` `LAYOUT = 2`).
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if shader compilation fails.
pub fn compile_mhc_stream_mix_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::gigachat_ops::Params::builder()
        .workgroup_size(GIGACHAT_OPS_WORKGROUP_SIZE)
        .layout(LAYOUT_MHC_STREAM_MIX)
        .build()
        .template();
    compile_spec(device, ID_MHC_STREAM_MIX, MHC_STREAM_MIX_ENTRY, &tpl)
}

pub(super) fn validate_lowrank_params(params: LowRankGatedNormParams) -> Result<(usize, usize)> {
    let dim = usize::try_from(params.hidden_dim)
        .map_err(|err| Error::InvalidShape(format!("hidden_dim conversion failed: {err}")))?;
    let rank = usize::try_from(params.rank)
        .map_err(|err| Error::InvalidShape(format!("rank conversion failed: {err}")))?;
    if dim == 0 {
        return Err(Error::InvalidShape(
            "norm_lowrank_gated requires hidden_dim > 0".to_owned(),
        ));
    }
    if rank == 0 || rank > LOWRANK_GATED_NORM_MAX_RANK {
        return Err(Error::InvalidShape(format!(
            "norm_lowrank_gated rank ({rank}) must be in 1..={LOWRANK_GATED_NORM_MAX_RANK}"
        )));
    }
    if !params.eps.is_finite() || params.eps <= 0.0_f32 {
        return Err(Error::InvalidShape(format!(
            "norm_lowrank_gated eps ({}) must be finite and strictly positive",
            params.eps
        )));
    }
    if !params.gating_weight.is_finite() {
        return Err(Error::InvalidShape(format!(
            "norm_lowrank_gated gating_weight ({}) must be finite",
            params.gating_weight
        )));
    }
    Ok((dim, rank))
}

/// Records `norm_lowrank_gated_kernel` with an explicit [`LowRankGateWeightLayout`] onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry, aliasing, or undersized bindings, or
/// [`Error::DeviceLost`]/[`Error::Compute`] on recording failure.
pub fn record_norm_lowrank_gated_with_layout(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &LowRankGatedNormBindings<'_>,
    num_tokens: usize,
    params: LowRankGatedNormParams,
    layout: LowRankGateWeightLayout,
) -> Result<()> {
    if num_tokens == 0 {
        return Err(Error::InvalidShape(
            "norm_lowrank_gated requires num_tokens > 0".to_owned(),
        ));
    }
    let (dim, rank) = validate_lowrank_params(params)?;
    if layout == LowRankGateWeightLayout::TransposedBf16x2 && !dim.is_multiple_of(BF16_PAIR_ELEMS) {
        return Err(Error::InvalidShape(format!(
            "norm_lowrank_gated TransposedBf16x2 requires even hidden_dim, got {dim}"
        )));
    }
    for (src, name) in [
        (bindings.in_x, "in_x"),
        (bindings.in_weight, "in_weight"),
        (bindings.in_gate_up, "in_gate_up"),
        (bindings.in_gate_down, "in_gate_down"),
    ] {
        if bindings_alias(src, bindings.out_y) {
            return Err(Error::InvalidShape(format!(
                "norm_lowrank_gated out_y must not alias {name}"
            )));
        }
    }
    let num_tokens_u32 = to_u32(num_tokens, "num_tokens")?;
    if num_tokens_u32 > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "norm_lowrank_gated num_tokens ({num_tokens_u32}) exceeds {MAX_GRID_DIM_X}"
        )));
    }
    let total_act = checked_mul(num_tokens, dim, "norm_lowrank_gated activations")?;
    let gate_elems = checked_mul(rank, dim, "norm_lowrank_gated gate projections")?;
    let _total_act_u32 = to_u32(total_act, "norm_lowrank_gated total_act")?;
    let _gate_elems_u32 = to_u32(gate_elems, "norm_lowrank_gated gate_elems")?;
    let gate_words = if layout == LowRankGateWeightLayout::TransposedBf16x2 {
        gate_elems.div_euclid(BF16_PAIR_ELEMS)
    } else {
        gate_elems
    };
    check_min_word_bytes(bindings.in_x, total_act, "norm_lowrank_gated in_x")?;
    check_min_word_bytes(bindings.in_weight, dim, "norm_lowrank_gated in_weight")?;
    check_min_word_bytes(
        bindings.in_gate_up,
        gate_words,
        "norm_lowrank_gated in_gate_up",
    )?;
    check_min_word_bytes(
        bindings.in_gate_down,
        gate_words,
        "norm_lowrank_gated in_gate_down",
    )?;
    check_min_word_bytes(bindings.out_y, total_act, "norm_lowrank_gated out_y")?;

    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(num_tokens_u32),
            &[
                bindings.in_x,
                bindings.in_weight,
                bindings.in_gate_up,
                bindings.in_gate_down,
                bindings.out_y,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `norm_lowrank_gated_kernel` (`RowMajorF32` layout, `num_tokens` workgroups along `X`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry, aliasing, or undersized bindings, or
/// [`Error::DeviceLost`]/[`Error::Compute`] on recording failure.
pub fn record_norm_lowrank_gated(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &LowRankGatedNormBindings<'_>,
    num_tokens: usize,
    params: LowRankGatedNormParams,
) -> Result<()> {
    record_norm_lowrank_gated_with_layout(
        stream,
        kernel,
        bindings,
        num_tokens,
        params,
        LowRankGateWeightLayout::RowMajorF32,
    )
}

/// Records `clamped_swiglu_kernel` onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry or undersized bindings, or
/// [`Error::DeviceLost`]/[`Error::Compute`] on recording failure.
pub fn record_clamped_swiglu(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &ClampedSwigluBindings<'_>,
    num_elements: usize,
    limit: f32,
) -> Result<()> {
    if num_elements == 0 {
        return Err(Error::InvalidShape(
            "clamped_swiglu requires num_elements > 0".to_owned(),
        ));
    }
    if !limit.is_finite() {
        return Err(Error::InvalidShape(format!(
            "clamped_swiglu limit ({limit}) must be finite"
        )));
    }
    check_min_word_bytes(bindings.in_gate, num_elements, "clamped_swiglu in_gate")?;
    check_min_word_bytes(bindings.in_up, num_elements, "clamped_swiglu in_up")?;
    check_min_word_bytes(bindings.out_y, num_elements, "clamped_swiglu out_y")?;
    let (grid, grid_stride_x) = wrapped_linear_dispatch(num_elements, GIGACHAT_OPS_WORKGROUP_SIZE)?;
    let params = ClampedSwigluParams {
        num_elements: to_u32(num_elements, "num_elements")?,
        limit,
        grid_stride_x,
        reserved: 0,
    };
    stream
        .dispatch_pushed(
            kernel,
            grid,
            &[bindings.in_gate, bindings.in_up, bindings.out_y],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `oai_swiglu_kernel` (`gigachat_ops` `LAYOUT = 4`) onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry or undersized bindings, or
/// [`Error::DeviceLost`]/[`Error::Compute`] on recording failure.
pub fn record_oai_swiglu(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &ClampedSwigluBindings<'_>,
    num_elements: usize,
    alpha: f32,
    limit: f32,
) -> Result<()> {
    if num_elements == 0 {
        return Err(Error::InvalidShape(
            "oai_swiglu requires num_elements > 0".to_owned(),
        ));
    }
    if !alpha.is_finite() || !limit.is_finite() {
        return Err(Error::InvalidShape(format!(
            "oai_swiglu requires finite alpha ({alpha}) and limit ({limit})"
        )));
    }
    check_min_word_bytes(bindings.in_gate, num_elements, "oai_swiglu in_gate")?;
    check_min_word_bytes(bindings.in_up, num_elements, "oai_swiglu in_up")?;
    check_min_word_bytes(bindings.out_y, num_elements, "oai_swiglu out_y")?;
    let (grid, grid_stride_x) = wrapped_linear_dispatch(num_elements, GIGACHAT_OPS_WORKGROUP_SIZE)?;
    let params = OaiSwigluParams {
        num_elements: to_u32(num_elements, "num_elements")?,
        limit,
        alpha,
        grid_stride_x,
    };
    stream
        .dispatch_pushed(
            kernel,
            grid,
            &[bindings.in_gate, bindings.in_up, bindings.out_y],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `add_routed_expert_bias_kernel` (`gigachat_ops` `LAYOUT = 5`) onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry or undersized bindings, or
/// [`Error::DeviceLost`]/[`Error::Compute`] on recording failure.
pub fn record_add_routed_expert_bias(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &AddRoutedExpertBiasBindings<'_>,
    out_features: usize,
    top_k: usize,
    num_experts: usize,
) -> Result<()> {
    if out_features == 0 || top_k == 0 || num_experts == 0 {
        return Err(Error::InvalidShape(format!(
            "add_routed_expert_bias requires positive dims out_features={out_features}, top_k={top_k}, num_experts={num_experts}"
        )));
    }
    let out_u32 = to_u32(out_features, "out_features")?;
    let topk_u32 = to_u32(top_k, "top_k")?;
    let nexp_u32 = to_u32(num_experts, "num_experts")?;
    let wgs_x = out_u32.div_ceil(GIGACHAT_OPS_WORKGROUP_SIZE);
    if wgs_x > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "add_routed_expert_bias wgs_x ({wgs_x}) exceeds {MAX_GRID_DIM_X}"
        )));
    }
    let bias_elems = checked_mul(num_experts, out_features, "add_routed_expert_bias rows")?;
    let out_elems = checked_mul(top_k, out_features, "add_routed_expert_bias inout_y")?;
    check_min_word_bytes(
        bindings.bias_rows,
        bias_elems,
        "add_routed_expert_bias rows",
    )?;
    check_min_word_bytes(
        bindings.expert_indices,
        top_k,
        "add_routed_expert_bias expert_indices",
    )?;
    check_min_word_bytes(
        bindings.inout_y,
        out_elems,
        "add_routed_expert_bias inout_y",
    )?;
    let params = AddRoutedExpertBiasParams {
        out_features: out_u32,
        top_k: topk_u32,
        num_experts: nexp_u32,
        reserved: 0,
    };
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::new(wgs_x, topk_u32, 1),
            &[
                bindings.bias_rows,
                bindings.expert_indices,
                bindings.inout_y,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `clamp_gate_up_kernel` (`gigachat_ops` `LAYOUT = 3`) onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry, aliasing, or undersized bindings, or
/// [`Error::DeviceLost`]/[`Error::Compute`] on recording failure.
pub fn record_clamp_gate_up(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &ClampGateUpBindings<'_>,
    num_elements: usize,
    limit: f32,
) -> Result<()> {
    if num_elements == 0 {
        return Err(Error::InvalidShape(
            "clamp_gate_up requires num_elements > 0".to_owned(),
        ));
    }
    if !limit.is_finite() {
        return Err(Error::InvalidShape(format!(
            "clamp_gate_up limit ({limit}) must be finite"
        )));
    }
    for (lhs, rhs, desc) in [
        (
            bindings.in_gate,
            bindings.out_gate,
            "out_gate aliases in_gate",
        ),
        (bindings.in_up, bindings.out_gate, "out_gate aliases in_up"),
        (bindings.in_gate, bindings.out_up, "out_up aliases in_gate"),
        (bindings.in_up, bindings.out_up, "out_up aliases in_up"),
        (
            bindings.out_gate,
            bindings.out_up,
            "out_gate aliases out_up",
        ),
    ] {
        if bindings_alias(lhs, rhs) {
            return Err(Error::InvalidShape(format!(
                "clamp_gate_up forbidden binding alias: {desc}"
            )));
        }
    }
    check_min_word_bytes(bindings.in_gate, num_elements, "clamp_gate_up in_gate")?;
    check_min_word_bytes(bindings.in_up, num_elements, "clamp_gate_up in_up")?;
    check_min_word_bytes(bindings.out_gate, num_elements, "clamp_gate_up out_gate")?;
    check_min_word_bytes(bindings.out_up, num_elements, "clamp_gate_up out_up")?;
    let (grid, grid_stride_x) = wrapped_linear_dispatch(num_elements, GIGACHAT_OPS_WORKGROUP_SIZE)?;
    let params = ClampedSwigluParams {
        num_elements: to_u32(num_elements, "num_elements")?,
        limit,
        grid_stride_x,
        reserved: 0,
    };
    stream
        .dispatch_pushed(
            kernel,
            grid,
            &[
                bindings.in_gate,
                bindings.in_up,
                bindings.out_gate,
                bindings.out_up,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `mul_sigmoid_kernel` onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid geometry or undersized bindings, or
/// [`Error::DeviceLost`]/[`Error::Compute`] on recording failure.
pub fn record_mul_sigmoid(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &MulSigmoidBindings<'_>,
    num_elements: usize,
    scale: f32,
) -> Result<()> {
    if num_elements == 0 {
        return Err(Error::InvalidShape(
            "mul_sigmoid requires num_elements > 0".to_owned(),
        ));
    }
    if !scale.is_finite() {
        return Err(Error::InvalidShape(format!(
            "mul_sigmoid scale ({scale}) must be finite"
        )));
    }
    check_min_word_bytes(bindings.in_x, num_elements, "mul_sigmoid in_x")?;
    check_min_word_bytes(bindings.in_gate, num_elements, "mul_sigmoid in_gate")?;
    check_min_word_bytes(bindings.out_y, num_elements, "mul_sigmoid out_y")?;
    let (grid, grid_stride_x) = wrapped_linear_dispatch(num_elements, GIGACHAT_OPS_WORKGROUP_SIZE)?;
    let params = MulSigmoidParams {
        num_elements: to_u32(num_elements, "num_elements")?,
        scale,
        grid_stride_x,
        reserved: 0,
    };
    stream
        .dispatch_pushed(
            kernel,
            grid,
            &[bindings.in_x, bindings.in_gate, bindings.out_y],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Exact number of `f32` elements in the packed `mHC` coefficient vector `[h_pre(N), h_post(N), h_res(N*N)]`.
#[inline]
#[must_use]
pub const fn mhc_coeff_len(num_streams: usize) -> Option<usize> {
    let Some(two_n) = num_streams.checked_mul(2) else {
        return None;
    };
    let Some(n_sq) = num_streams.checked_mul(num_streams) else {
        return None;
    };
    two_n.checked_add(n_sq)
}

/// Packs `h_pre`, `h_post`, and `h_res` into the contiguous `[h_pre(N), h_post(N), h_res(N * N)]`
/// layout expected by `mhc_stream_mix_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `num_streams == 0` or any slice length mismatches.
pub fn mhc_pack_coeffs(
    h_pre: &[f32],
    h_post: &[f32],
    h_res: &[f32],
    num_streams: usize,
) -> Result<Vec<f32>> {
    if num_streams == 0 {
        return Err(Error::InvalidShape(
            "mhc_pack_coeffs requires num_streams > 0".to_owned(),
        ));
    }
    let n_sq = checked_mul(num_streams, num_streams, "mhc h_res size")?;
    if h_pre.len() != num_streams || h_post.len() != num_streams || h_res.len() != n_sq {
        return Err(Error::InvalidShape(format!(
            "mhc_pack_coeffs length mismatch for N={num_streams}: h_pre={}, h_post={}, h_res={}",
            h_pre.len(),
            h_post.len(),
            h_res.len()
        )));
    }
    let total = mhc_coeff_len(num_streams)
        .ok_or_else(|| Error::InvalidShape("mhc coeff len overflows usize".to_owned()))?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(h_pre);
    out.extend_from_slice(h_post);
    out.extend_from_slice(h_res);
    Ok(out)
}

/// Records `mhc_stream_mix_kernel` onto `stream` (`mode = PreRead` or `ResPostWrite`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid `dim`/`num_streams`, aliasing, or undersized
/// bindings, or [`Error::DeviceLost`]/[`Error::Compute`] on recording failure.
pub fn record_mhc_stream_mix(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &MhcStreamMixBindings<'_>,
    dim: usize,
    num_streams: usize,
    mode: MhcMixMode,
) -> Result<()> {
    if dim == 0 || num_streams == 0 || num_streams > MHC_MAX_STREAMS {
        return Err(Error::InvalidShape(format!(
            "mhc_stream_mix invalid shape dim={dim}, num_streams={num_streams} (expected 1..={MHC_MAX_STREAMS})"
        )));
    }
    for (src, name) in [
        (bindings.in_streams, "in_streams"),
        (bindings.in_branch, "in_branch"),
        (bindings.coeffs, "coeffs"),
    ] {
        if bindings_alias(src, bindings.out_buf) {
            return Err(Error::InvalidShape(format!(
                "mhc_stream_mix out_buf must not alias {name}"
            )));
        }
    }
    let stream_elems = checked_mul(num_streams, dim, "mhc streams")?;
    let _stream_elems_u32 = to_u32(stream_elems, "mhc stream_elems")?;
    let coeff_elems = mhc_coeff_len(num_streams)
        .ok_or_else(|| Error::InvalidShape("mhc coeff len overflows usize".to_owned()))?;
    check_min_word_bytes(bindings.in_streams, stream_elems, "mhc in_streams")?;
    check_min_word_bytes(bindings.coeffs, coeff_elems, "mhc coeffs")?;
    match mode {
        MhcMixMode::PreRead => {
            check_min_word_bytes(bindings.in_branch, MIN_DUMMY_ELEMS, "mhc in_branch dummy")?;
            check_min_word_bytes(bindings.out_buf, dim, "mhc pre_read out_buf")?;
        }
        MhcMixMode::ResPostWrite => {
            check_min_word_bytes(bindings.in_branch, dim, "mhc in_branch")?;
            check_min_word_bytes(bindings.out_buf, stream_elems, "mhc res_post out_buf")?;
        }
    }
    let dim_u32 = to_u32(dim, "dim")?;
    let wgs_x = dim_u32.div_ceil(GIGACHAT_OPS_WORKGROUP_SIZE);
    if wgs_x > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "mhc_stream_mix workgroups ({wgs_x}) exceeds {MAX_GRID_DIM_X}"
        )));
    }
    let params = MhcStreamMixParams {
        dim: dim_u32,
        num_streams: to_u32(num_streams, "num_streams")?,
        mode: mode.as_u32(),
        reserved: 0,
    };
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(wgs_x),
            &[
                bindings.in_streams,
                bindings.in_branch,
                bindings.coeffs,
                bindings.out_buf,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

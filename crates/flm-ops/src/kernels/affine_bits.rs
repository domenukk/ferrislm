//! Portable GPU kernels and CPU reference helpers for arbitrary sub-byte MLX affine quantization
//! (`2`, `3`, `5`, and `6` bits per weight) (`Track L201`).
//!
//! Pairs `crates/flm-ops/shaders/qmv_affine_bits.tmpl.wgsl` (`LAYOUT = 0` dense `QMV`, `LAYOUT = 1`
//! routed `MoE` gather `QMV`, `LAYOUT = 2` fused clamped-`SwiGLU` + `MoE` down-projection) with
//! [`flm_quant::affine_bits`].

#![forbid(unsafe_code)]

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use flm_quant::{
    AffineBitsQuantizedMat, AffineSubByteBits, affine_bits_words_per_group, num_groups,
    packed_affine_bits_row_words, packed_affine_bits_sb_words, qmv_affine_bits_packed_sb,
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch,
    kernel::{KernelId, KernelSpec},
    layout::ShaderType,
};

use crate::{
    embedded_spirv::resolve_kernel_spec,
    kernels::{device_error, norm_lowrank_gated::clamped_swiglu_scalar},
    shader,
};

/// Workgroup size for scalar (`SUBGROUP = false`) `qmv_affine_bits.tmpl.wgsl` entry points (`64`).
pub const QMV_AFFINE_BITS_WORKGROUP_SIZE: u32 = 64;
/// Workgroup size for multi-row subgroup (`SUBGROUP = true`) `qmv_affine_bits.tmpl.wgsl` (`128`).
pub const QMV_AFFINE_BITS_SUBGROUP_WORKGROUP_SIZE: u32 = 128;
/// Number of output rows computed per workgroup by the `SUBGROUP = true` fast path (`16`).
pub const QMV_AFFINE_BITS_SUBGROUP_ROWS_PER_WG: usize = 16;
/// Minimum hardware subgroup width required to enable subgroup reductions (`16`).
pub const AFFINE_BITS_MIN_SUBGROUP_SIZE: u32 = 16;

const BYTES_PER_U32: usize = 4;
const BYTES_PER_F32: usize = 4;
const MAX_GRID_DIM_X: u32 = 65_535;
const LAYOUT_QMV: u32 = 0;
const LAYOUT_GATHER_QMV: u32 = 1;
const LAYOUT_SWIGLU_DOWN: u32 = 2;
const PUSH_CONSTANT_BYTES: usize = 48;

/// Kernel identifier for dense sub-byte affine `QMV` (`LAYOUT = 0`).
pub const ID_QMV_AFFINE_BITS: KernelId = KernelId::new("qmv_affine_bits");
/// Kernel identifier for routed `MoE` gather sub-byte affine `QMV` (`LAYOUT = 1`).
pub const ID_GATHER_QMV_AFFINE_BITS: KernelId = KernelId::new("gather_qmv_affine_bits");
/// Kernel identifier for fused clamped-`SwiGLU` + `MoE` down-projection (`LAYOUT = 2`).
pub const ID_SWIGLU_DOWN_AFFINE_BITS: KernelId = KernelId::new("swiglu_down_affine_bits");

/// WGSL entry point for `LAYOUT = 0` (`qmv_affine_bits`).
pub const QMV_AFFINE_BITS_ENTRY: &str = "qmv_affine_bits_kernel";
/// WGSL entry point for `LAYOUT = 1` (`gather_qmv_affine_bits`).
pub const GATHER_QMV_AFFINE_BITS_ENTRY: &str = "gather_qmv_affine_bits_kernel";
/// WGSL entry point for `LAYOUT = 2` (`swiglu_down_affine_bits`).
pub const SWIGLU_DOWN_AFFINE_BITS_ENTRY: &str = "swiglu_down_affine_bits_kernel";

/// Selects which dense binding layout and entry point of `qmv_affine_bits.tmpl.wgsl` to compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum AffineBitsLayout {
    /// `LAYOUT = 0`: dense `QMV` (`5` dense bindings `0..=4`), single or batched via `wid.y`.
    Qmv = LAYOUT_QMV,
    /// `LAYOUT = 1`: routed `MoE` gather `QMV` (`6` dense bindings `0..=5`) via `wid.y = slot`.
    GatherQmv = LAYOUT_GATHER_QMV,
    /// `LAYOUT = 2`: fused clamped-`SwiGLU` down-projection (`7` dense bindings `0..=6`).
    SwigluDown = LAYOUT_SWIGLU_DOWN,
}

impl AffineBitsLayout {
    /// Returns the WGSL template `LAYOUT` parameter value (`0`, `1`, or `2`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Returns the canonical [`KernelId`] for this layout.
    #[inline]
    #[must_use]
    pub const fn kernel_id(self) -> KernelId {
        match self {
            Self::Qmv => ID_QMV_AFFINE_BITS,
            Self::GatherQmv => ID_GATHER_QMV_AFFINE_BITS,
            Self::SwigluDown => ID_SWIGLU_DOWN_AFFINE_BITS,
        }
    }

    /// Returns the WGSL entry point name for this layout.
    #[inline]
    #[must_use]
    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::Qmv => QMV_AFFINE_BITS_ENTRY,
            Self::GatherQmv => GATHER_QMV_AFFINE_BITS_ENTRY,
            Self::SwigluDown => SWIGLU_DOWN_AFFINE_BITS_ENTRY,
        }
    }
}

/// Specialization key for compiling `qmv_affine_bits.tmpl.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AffineBitsKernelSpec {
    /// Sub-byte quantization bit width (`2`, `3`, `5`, or `6`).
    pub bits: AffineSubByteBits,
    /// Group size (`32`, `64`, or `128`, with `(group_size * bits) % 32 == 0`).
    pub group_size: usize,
    /// `true` when `scales_u32`/`biases_u32` pack `BF16` pairs; `false` for IEEE-754 `F16` pairs.
    pub scales_bf16: bool,
    /// Entry-point / descriptor layout (`Qmv`, `GatherQmv`, or `SwigluDown`).
    pub layout: AffineBitsLayout,
}

/// 48-byte (`3 x 16 B`) WebGPU-aligned push constants matching `qmv_affine_bits.tmpl.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct QmvAffineBitsParams {
    /// Output row count (`out_features`).
    pub out_features: u32,
    /// Input column count (`in_features`, requiring `(in_features * bits) % 32 == 0`).
    pub in_features: u32,
    /// Word (`u32`) stride: per-row for `LAYOUT = 0`, per-expert for `LAYOUT = 1 | 2`.
    pub stride_words: u32,
    /// Scale/bias `u16` element stride: per-row for `LAYOUT = 0`, per-expert for `LAYOUT = 1 | 2`.
    pub stride_groups: u32,
    /// Clamped-`SwiGLU` limit for `LAYOUT = 2` (`<= 0.0` disables clamping; `0.0` otherwise).
    pub swiglu_limit: f32,
    /// Base global expert index stored in this buffer for `LAYOUT = 1 | 2` (`0` for `LAYOUT = 0`).
    pub expert_offset: u32,
    /// Grid `X` dimension (`<= 65535`) so `tile = wid.z * grid_stride_x + wid.x`.
    pub grid_stride_x: u32,
    /// `batch_tokens` for `LAYOUT = 0`; stored bank expert count for `LAYOUT = 1 | 2` (`0` = unbanked).
    pub batch_or_bank_count: u32,
    /// Trap T8 global expert upper bound (`exp_idx >= overflow_slot_idx` zeros `out_y` on `LAYOUT = 1 | 2`).
    pub overflow_slot_idx: u32,
    /// 16-byte WebGPU uniform alignment word (`0`).
    pub reserved_0: u32,
    /// 16-byte WebGPU uniform alignment word (`0`).
    pub reserved_1: u32,
    /// 16-byte WebGPU uniform alignment word (`0`).
    pub reserved_2: u32,
}

const _: () = assert!(size_of::<QmvAffineBitsParams>() == PUSH_CONSTANT_BYTES);

/// Dense storage bindings (`0..=4`) for [`record_qmv_affine_bits`].
#[derive(Debug)]
pub struct QmvAffineBitsBindings<'a> {
    /// Input activations `[batch_tokens, in_features]` (`f32`, `read`).
    pub in_x: &'a dyn Binding,
    /// Packed sub-byte bitstream weights (`u32`, `read`).
    pub w_q: &'a dyn Binding,
    /// Packed `BF16` or `F16` per-group scales (`2` `u16` per `u32`, `read`).
    pub scales_u32: &'a dyn Binding,
    /// Packed `BF16` or `F16` per-group biases (`2` `u16` per `u32`, `read`).
    pub biases_u32: &'a dyn Binding,
    /// Output activations `[batch_tokens, out_features]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

/// Dense storage bindings (`0..=5`) for [`record_gather_qmv_affine_bits`].
#[derive(Debug)]
pub struct GatherQmvAffineBitsBindings<'a> {
    /// Shared input activation vector `[in_features]` (`f32`, `read`).
    pub in_x: &'a dyn Binding,
    /// Routed global expert indices `[num_slots]` (`u32`, `read`).
    pub expert_indices: &'a dyn Binding,
    /// Stacked/banked expert sub-byte weights (`u32`, `read`).
    pub w_q: &'a dyn Binding,
    /// Packed `BF16` or `F16` per-group scales (`2` `u16` per `u32`, `read`).
    pub scales_u32: &'a dyn Binding,
    /// Packed `BF16` or `F16` per-group biases (`2` `u16` per `u32`, `read`).
    pub biases_u32: &'a dyn Binding,
    /// Output tensor `[num_slots, out_features]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

/// Dense storage bindings (`0..=6`) for [`record_swiglu_down_affine_bits`].
#[derive(Debug)]
pub struct SwigluDownAffineBitsBindings<'a> {
    /// Per-slot gate projections `[num_slots, in_features]` (`f32`, `read`).
    pub in_gate: &'a dyn Binding,
    /// Per-slot up projections `[num_slots, in_features]` (`f32`, `read`).
    pub in_up: &'a dyn Binding,
    /// Routed global expert indices `[num_slots]` (`u32`, `read`).
    pub expert_indices: &'a dyn Binding,
    /// Stacked/banked expert sub-byte weights (`u32`, `read`).
    pub w_q: &'a dyn Binding,
    /// Packed `BF16` or `F16` per-group scales (`2` `u16` per `u32`, `read`).
    pub scales_u32: &'a dyn Binding,
    /// Packed `BF16` or `F16` per-group biases (`2` `u16` per `u32`, `read`).
    pub biases_u32: &'a dyn Binding,
    /// Output tensor `[num_slots, out_features]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

/// Geometry descriptor for [`record_qmv_affine_bits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QmvAffineBitsDims {
    /// Sub-byte quantization bit width (`2`, `3`, `5`, or `6`).
    pub bits: AffineSubByteBits,
    /// Output feature count (`out_features`).
    pub out_features: usize,
    /// Input feature count (`in_features`).
    pub in_features: usize,
    /// Group size (`32`, `64`, `128`, etc.).
    pub group_size: usize,
    /// Number of token rows processed in one dispatch (`wid.y`, `1` for decode).
    pub batch_tokens: usize,
    /// Row stride in `u32` words (`>= packed_affine_bits_row_words(in_features, bits)`).
    pub stride_words: usize,
    /// Row stride in `u16` group entries (`>= num_groups(in_features, group_size)`).
    pub stride_groups: usize,
}

impl QmvAffineBitsDims {
    /// Builds contiguous row-major strides for `(out_features, in_features)` and `batch_tokens`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `group_size` or `in_features` fails bitstream alignment.
    pub fn contiguous(
        bits: AffineSubByteBits,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        batch_tokens: usize,
    ) -> Result<Self> {
        let (row_words, row_groups) = validate_matrix_geometry(bits, in_features, group_size)?;
        Ok(Self {
            bits,
            out_features,
            in_features,
            group_size,
            batch_tokens,
            stride_words: row_words,
            stride_groups: row_groups,
        })
    }
}

/// Geometry descriptor for [`record_gather_qmv_affine_bits`] and
/// [`record_swiglu_down_affine_bits`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeAffineBitsDims {
    /// Sub-byte quantization bit width (`2`, `3`, `5`, or `6`).
    pub bits: AffineSubByteBits,
    /// Output feature count per expert (`out_features`).
    pub out_features: usize,
    /// Input feature count per expert (`in_features`).
    pub in_features: usize,
    /// Group size (`32`, `64`, `128`, etc.).
    pub group_size: usize,
    /// Active routed slots (`wid.y`, typically `top_k`).
    pub num_slots: usize,
    /// Number of experts stored in the bound weight/scale/bias bank (`>= 1`).
    pub stored_experts: usize,
    /// Global index of the first expert in this bank (`0` when unbanked).
    pub expert_offset: usize,
    /// Trap T8 global expert upper bound (`exp_idx >= overflow_slot_idx` zeros `out_y`).
    pub overflow_slot_idx: u32,
    /// Per-expert stride in `u32` words (`>= out_features * row_words`).
    pub stride_words: usize,
    /// Per-expert stride in `u16` scale/bias entries (`>= out_features * row_groups`).
    pub stride_groups: usize,
    /// Clamped-`SwiGLU` limit (`<= 0.0` disables clamping; ignored for `GatherQmv`).
    pub swiglu_limit: f32,
}

impl MoeAffineBitsDims {
    /// Builds contiguous stacked expert strides for `stored_experts` starting at `expert_offset`.
    ///
    /// For unbanked calls (`expert_offset == 0`), defaults `overflow_slot_idx` to `stored_experts`;
    /// multi-bank callers pass the global expert count via [`Self::with_overflow_slot_idx`] so bank
    /// passes never zero outputs written by sibling banks while still zeroing Trap T8 OOB indices.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if geometry is misaligned or overflows.
    pub fn contiguous(
        bits: AffineSubByteBits,
        (out_features, in_features, group_size): (usize, usize, usize),
        (num_slots, stored_experts, expert_offset): (usize, usize, usize),
        swiglu_limit: f32,
    ) -> Result<Self> {
        let (row_words, row_groups) = validate_matrix_geometry(bits, in_features, group_size)?;
        let exp_words = checked_mul(out_features, row_words, "moe expert words")?;
        let exp_groups = checked_mul(out_features, row_groups, "moe expert groups")?;
        let default_overflow = if expert_offset == 0 {
            to_u32(stored_experts, "stored_experts")?
        } else {
            u32::MAX
        };
        Ok(Self {
            bits,
            out_features,
            in_features,
            group_size,
            num_slots,
            stored_experts,
            expert_offset,
            overflow_slot_idx: default_overflow,
            stride_words: exp_words,
            stride_groups: exp_groups,
            swiglu_limit,
        })
    }

    /// Overrides the Trap T8 global expert upper bound (`overflow_slot_idx`).
    #[inline]
    #[must_use]
    pub const fn with_overflow_slot_idx(mut self, overflow_slot_idx: u32) -> Self {
        self.overflow_slot_idx = overflow_slot_idx;
        self
    }
}

fn to_u32(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).map_err(|err| Error::InvalidShape(format!("{label} overflows u32: {err}")))
}

fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize> {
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

fn check_min_bytes(
    binding: &dyn Binding,
    elems: usize,
    elem_bytes: usize,
    label: &str,
) -> Result<()> {
    let _elems_u32 = to_u32(elems, label)?;
    let bytes = checked_mul(elems, elem_bytes, label)?;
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

fn validate_matrix_geometry(
    bits: AffineSubByteBits,
    in_features: usize,
    group_size: usize,
) -> Result<(usize, usize)> {
    if affine_bits_words_per_group(group_size, bits).is_none() {
        return Err(Error::InvalidShape(format!(
            "invalid {}-bit group_size {group_size}: must be > 0 with (group_size * bits) % 32 == 0",
            bits.bits()
        )));
    }
    let _bit_span_u32 = to_u32(
        checked_mul(in_features, bits.bits(), "affine_bits row bits")?,
        "affine_bits row bits",
    )?;
    let row_words = packed_affine_bits_row_words(in_features, bits).ok_or_else(|| {
        Error::InvalidShape(format!(
            "invalid {}-bit in_features {in_features}: (in_features * bits) must be divisible by 32",
            bits.bits()
        ))
    })?;
    let row_groups =
        num_groups(in_features, group_size).map_err(|err| Error::InvalidShape(err.to_string()))?;
    Ok((row_words, row_groups))
}

#[inline]
fn kernel_rows_per_wg(kernel: &dyn ComputeKernel) -> usize {
    if kernel.workgroup_size()[0] == QMV_AFFINE_BITS_SUBGROUP_WORKGROUP_SIZE {
        QMV_AFFINE_BITS_SUBGROUP_ROWS_PER_WG
    } else {
        1
    }
}

/// Computes `(Dispatch, grid_stride_x)` wrapping `row_workgroups > 65535` onto `wid.z` while
/// reserving `wid.y` for `slots_or_tokens` (`batch_tokens` or `MoE` `num_slots`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `row_workgroups == 0`, `slots_or_tokens == 0`, or either
/// wrapped dimension exceeds `65535`.
pub fn affine_bits_dispatch_grid(
    row_workgroups: usize,
    slots_or_tokens: usize,
) -> Result<(Dispatch, u32)> {
    if row_workgroups == 0 || slots_or_tokens == 0 {
        return Err(Error::InvalidShape(format!(
            "affine_bits dispatch requires positive row_workgroups ({row_workgroups}) and slots_or_tokens ({slots_or_tokens})"
        )));
    }
    let out_u32 = to_u32(row_workgroups, "row_workgroups")?;
    let y_u32 = to_u32(slots_or_tokens, "slots_or_tokens")?;
    if y_u32 > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "affine_bits slots_or_tokens ({y_u32}) exceeds {MAX_GRID_DIM_X}"
        )));
    }
    if out_u32 <= MAX_GRID_DIM_X {
        return Ok((Dispatch::new(out_u32, y_u32, 1), out_u32));
    }
    let grid_z = out_u32.div_ceil(MAX_GRID_DIM_X);
    if grid_z > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "affine_bits wrapped grid_z ({grid_z}) exceeds {MAX_GRID_DIM_X}"
        )));
    }
    Ok((Dispatch::new(MAX_GRID_DIM_X, y_u32, grid_z), MAX_GRID_DIM_X))
}

/// Returns `true` when `device` supports intra-subgroup shuffles suitable for the multi-row
/// `SUBGROUP = true` `qmv_affine_bits` fast path (`SG16`, `SG32`, or `SG64`).
#[must_use]
pub fn device_supports_affine_bits_subgroups(device: &dyn ComputeDevice) -> bool {
    let caps = device.caps();
    let eff_sg = caps.effective_subgroup_size();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && eff_sg >= AFFINE_BITS_MIN_SUBGROUP_SIZE
        && eff_sg.is_power_of_two()
}

/// Compiles a specialized `qmv_affine_bits.tmpl.wgsl` pipeline for `spec` with optional
/// `SUBGROUP` override.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `spec.group_size` is invalid, [`Error::DeviceLost`] if the
/// device was lost, or [`Error::Compute`] if `force_subgroup == Some(true)` on a device lacking
/// subgroup support or compilation fails.
pub fn compile_affine_bits_kernel(
    device: &dyn ComputeDevice,
    spec: AffineBitsKernelSpec,
    force_subgroup: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    if affine_bits_words_per_group(spec.group_size, spec.bits).is_none() {
        return Err(Error::InvalidShape(format!(
            "invalid {}-bit group_size {}: must be > 0 with (group_size * bits) % 32 == 0",
            spec.bits.bits(),
            spec.group_size
        )));
    }
    let supported = device_supports_affine_bits_subgroups(device);
    let subgroup = match force_subgroup {
        Some(true) if !supported => {
            return Err(Error::Compute(
                "requested subgroup qmv_affine_bits kernel on device without subgroup shuffle support"
                    .to_owned(),
            ));
        }
        Some(flag) => flag,
        None => supported,
    };
    let group_u32 = to_u32(spec.group_size, "group_size")?;
    let tpl = shader::qmv_affine_bits::Params::builder()
        .bits(spec.bits.bits_u32())
        .group_size(group_u32)
        .scales_bf16(spec.scales_bf16)
        .layout(spec.layout.as_u32())
        .subgroup(subgroup)
        .build()
        .template();
    let id = spec.layout.kernel_id();
    let entry = spec.layout.entry_point();
    let kernel_spec: KernelSpec<'_> = resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device
        .compile(&kernel_spec)
        .map_err(|err| match device_error(&err) {
            Error::Compute(reason) => {
                Error::Compute(format!("failed to compile {id} ({entry}): {reason}"))
            }
            other => other,
        })
}

/// Compiles dense `qmv_affine_bits_kernel` (`LAYOUT = 0`).
///
/// # Errors
/// Returns [`Error::InvalidShape`], [`Error::DeviceLost`], or [`Error::Compute`] on failure.
pub fn compile_qmv_affine_bits_kernel(
    device: &dyn ComputeDevice,
    bits: AffineSubByteBits,
    group_size: usize,
    scales_bf16: bool,
    force_subgroup: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_affine_bits_kernel(
        device,
        AffineBitsKernelSpec {
            bits,
            group_size,
            scales_bf16,
            layout: AffineBitsLayout::Qmv,
        },
        force_subgroup,
    )
}

/// Compiles routed `MoE` `gather_qmv_affine_bits_kernel` (`LAYOUT = 1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`], [`Error::DeviceLost`], or [`Error::Compute`] on failure.
pub fn compile_gather_qmv_affine_bits_kernel(
    device: &dyn ComputeDevice,
    bits: AffineSubByteBits,
    group_size: usize,
    scales_bf16: bool,
    force_subgroup: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_affine_bits_kernel(
        device,
        AffineBitsKernelSpec {
            bits,
            group_size,
            scales_bf16,
            layout: AffineBitsLayout::GatherQmv,
        },
        force_subgroup,
    )
}

/// Compiles fused clamped-`SwiGLU` `swiglu_down_affine_bits_kernel` (`LAYOUT = 2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`], [`Error::DeviceLost`], or [`Error::Compute`] on failure.
pub fn compile_swiglu_down_affine_bits_kernel(
    device: &dyn ComputeDevice,
    bits: AffineSubByteBits,
    group_size: usize,
    scales_bf16: bool,
    force_subgroup: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_affine_bits_kernel(
        device,
        AffineBitsKernelSpec {
            bits,
            group_size,
            scales_bf16,
            layout: AffineBitsLayout::SwigluDown,
        },
        force_subgroup,
    )
}

fn required_strided_span(count: usize, stride: usize, tail: usize, label: &str) -> Result<usize> {
    if count == 0 {
        return Ok(0);
    }
    if count > 1 && stride < tail {
        return Err(Error::InvalidShape(format!(
            "{label} stride ({stride}) < tail ({tail})"
        )));
    }
    let span = checked_mul(count - 1, stride, label)?
        .checked_add(tail)
        .ok_or_else(|| Error::InvalidShape(format!("{label} span overflows usize")))?;
    let _span_u32 = to_u32(span, label)?;
    Ok(span)
}

/// Records `qmv_affine_bits_kernel` (`LAYOUT = 0`) onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid dimensions/bindings or [`Error::Compute`] on failure.
pub fn record_qmv_affine_bits(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &QmvAffineBitsBindings<'_>,
    dims: &QmvAffineBitsDims,
) -> Result<()> {
    if dims.out_features == 0 || dims.in_features == 0 || dims.batch_tokens == 0 {
        return Err(Error::InvalidShape(
            "qmv_affine_bits requires positive out_features, in_features, and batch_tokens"
                .to_owned(),
        ));
    }
    if bindings_alias(bindings.in_x, bindings.out_y) {
        return Err(Error::InvalidShape(
            "qmv_affine_bits out_y must not alias in_x".to_owned(),
        ));
    }
    let (row_words, row_groups) =
        validate_matrix_geometry(dims.bits, dims.in_features, dims.group_size)?;
    let need_words = required_strided_span(
        dims.out_features,
        dims.stride_words,
        row_words,
        "qmv_affine_bits w_q",
    )?;
    let need_groups = required_strided_span(
        dims.out_features,
        dims.stride_groups,
        row_groups,
        "qmv_affine_bits scales/biases",
    )?;
    let _need_groups_u32 = to_u32(need_groups, "qmv_affine_bits need_groups")?;
    let need_sb_words = packed_affine_bits_sb_words(need_groups);
    let need_x = checked_mul(dims.batch_tokens, dims.in_features, "qmv_affine_bits in_x")?;
    let need_y = checked_mul(
        dims.batch_tokens,
        dims.out_features,
        "qmv_affine_bits out_y",
    )?;

    check_min_bytes(bindings.in_x, need_x, BYTES_PER_F32, "qmv_affine_bits in_x")?;
    check_min_bytes(
        bindings.w_q,
        need_words,
        BYTES_PER_U32,
        "qmv_affine_bits w_q",
    )?;
    check_min_bytes(
        bindings.scales_u32,
        need_sb_words,
        BYTES_PER_U32,
        "qmv_affine_bits scales_u32",
    )?;
    check_min_bytes(
        bindings.biases_u32,
        need_sb_words,
        BYTES_PER_U32,
        "qmv_affine_bits biases_u32",
    )?;
    check_min_bytes(
        bindings.out_y,
        need_y,
        BYTES_PER_F32,
        "qmv_affine_bits out_y",
    )?;

    let row_tiles = dims.out_features.div_ceil(kernel_rows_per_wg(kernel));
    let (grid, grid_stride_x) = affine_bits_dispatch_grid(row_tiles, dims.batch_tokens)?;
    let params = QmvAffineBitsParams {
        out_features: to_u32(dims.out_features, "out_features")?,
        in_features: to_u32(dims.in_features, "in_features")?,
        stride_words: to_u32(dims.stride_words, "stride_words")?,
        stride_groups: to_u32(dims.stride_groups, "stride_groups")?,
        swiglu_limit: 0.0_f32,
        expert_offset: 0,
        grid_stride_x,
        batch_or_bank_count: to_u32(dims.batch_tokens, "batch_tokens")?,
        overflow_slot_idx: 0,
        reserved_0: 0,
        reserved_1: 0,
        reserved_2: 0,
    };
    stream
        .dispatch_pushed(
            kernel,
            grid,
            &[
                bindings.in_x,
                bindings.w_q,
                bindings.scales_u32,
                bindings.biases_u32,
                bindings.out_y,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

fn validate_moe_common(
    kernel: &dyn ComputeKernel,
    dims: &MoeAffineBitsDims,
    (expert_indices, w_q, scales_u32, biases_u32, out_y): (
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
    ),
    label: &str,
) -> Result<(Dispatch, QmvAffineBitsParams)> {
    if dims.out_features == 0
        || dims.in_features == 0
        || dims.num_slots == 0
        || dims.stored_experts == 0
    {
        return Err(Error::InvalidShape(format!(
            "{label} requires positive out_features, in_features, num_slots, and stored_experts"
        )));
    }
    if !dims.swiglu_limit.is_finite() {
        return Err(Error::InvalidShape(format!(
            "{label} swiglu_limit ({}) must be finite",
            dims.swiglu_limit
        )));
    }
    let (row_words, row_groups) =
        validate_matrix_geometry(dims.bits, dims.in_features, dims.group_size)?;
    let exp_words = checked_mul(dims.out_features, row_words, "moe expert words")?;
    let exp_groups = checked_mul(dims.out_features, row_groups, "moe expert groups")?;
    let need_words =
        required_strided_span(dims.stored_experts, dims.stride_words, exp_words, label)?;
    let need_groups =
        required_strided_span(dims.stored_experts, dims.stride_groups, exp_groups, label)?;
    let _need_groups_u32 = to_u32(need_groups, "moe need_groups")?;
    let need_sb_words = packed_affine_bits_sb_words(need_groups);
    let need_y = checked_mul(dims.num_slots, dims.out_features, "moe out_y")?;

    check_min_bytes(expert_indices, dims.num_slots, BYTES_PER_U32, label)?;
    check_min_bytes(w_q, need_words, BYTES_PER_U32, label)?;
    check_min_bytes(scales_u32, need_sb_words, BYTES_PER_U32, label)?;
    check_min_bytes(biases_u32, need_sb_words, BYTES_PER_U32, label)?;
    check_min_bytes(out_y, need_y, BYTES_PER_F32, label)?;

    let row_tiles = dims.out_features.div_ceil(kernel_rows_per_wg(kernel));
    let (grid, grid_stride_x) = affine_bits_dispatch_grid(row_tiles, dims.num_slots)?;
    let params = QmvAffineBitsParams {
        out_features: to_u32(dims.out_features, "out_features")?,
        in_features: to_u32(dims.in_features, "in_features")?,
        stride_words: to_u32(dims.stride_words, "stride_words")?,
        stride_groups: to_u32(dims.stride_groups, "stride_groups")?,
        swiglu_limit: dims.swiglu_limit,
        expert_offset: to_u32(dims.expert_offset, "expert_offset")?,
        grid_stride_x,
        batch_or_bank_count: to_u32(dims.stored_experts, "stored_experts")?,
        overflow_slot_idx: dims.overflow_slot_idx,
        reserved_0: 0,
        reserved_1: 0,
        reserved_2: 0,
    };
    Ok((grid, params))
}

/// Records `gather_qmv_affine_bits_kernel` (`LAYOUT = 1`) onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid dimensions/bindings or [`Error::Compute`] on failure.
pub fn record_gather_qmv_affine_bits(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &GatherQmvAffineBitsBindings<'_>,
    dims: &MoeAffineBitsDims,
) -> Result<()> {
    if bindings_alias(bindings.in_x, bindings.out_y) {
        return Err(Error::InvalidShape(
            "gather_qmv_affine_bits out_y must not alias in_x".to_owned(),
        ));
    }
    check_min_bytes(
        bindings.in_x,
        dims.in_features,
        BYTES_PER_F32,
        "gather_qmv_affine_bits in_x",
    )?;
    let (grid, mut params) = validate_moe_common(
        kernel,
        dims,
        (
            bindings.expert_indices,
            bindings.w_q,
            bindings.scales_u32,
            bindings.biases_u32,
            bindings.out_y,
        ),
        "gather_qmv_affine_bits",
    )?;
    params.swiglu_limit = 0.0_f32;
    stream
        .dispatch_pushed(
            kernel,
            grid,
            &[
                bindings.in_x,
                bindings.expert_indices,
                bindings.w_q,
                bindings.scales_u32,
                bindings.biases_u32,
                bindings.out_y,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `swiglu_down_affine_bits_kernel` (`LAYOUT = 2`) onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid dimensions/bindings or [`Error::Compute`] on failure.
pub fn record_swiglu_down_affine_bits(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &SwigluDownAffineBitsBindings<'_>,
    dims: &MoeAffineBitsDims,
) -> Result<()> {
    if bindings_alias(bindings.in_gate, bindings.out_y)
        || bindings_alias(bindings.in_up, bindings.out_y)
    {
        return Err(Error::InvalidShape(
            "swiglu_down_affine_bits out_y must not alias in_gate or in_up".to_owned(),
        ));
    }
    let need_act = checked_mul(dims.num_slots, dims.in_features, "swiglu_down_affine_bits")?;
    check_min_bytes(
        bindings.in_gate,
        need_act,
        BYTES_PER_F32,
        "swiglu_down_affine_bits in_gate",
    )?;
    check_min_bytes(
        bindings.in_up,
        need_act,
        BYTES_PER_F32,
        "swiglu_down_affine_bits in_up",
    )?;
    let (grid, params) = validate_moe_common(
        kernel,
        dims,
        (
            bindings.expert_indices,
            bindings.w_q,
            bindings.scales_u32,
            bindings.biases_u32,
            bindings.out_y,
        ),
        "swiglu_down_affine_bits",
    )?;
    stream
        .dispatch_pushed(
            kernel,
            grid,
            &[
                bindings.in_gate,
                bindings.in_up,
                bindings.expert_indices,
                bindings.w_q,
                bindings.scales_u32,
                bindings.biases_u32,
                bindings.out_y,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Exact batched CPU reference for dense `qmv_affine_bits` (`[batch_tokens, in_features] -> [batch_tokens, out_features]`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Quant`] on mismatch.
pub fn qmv_affine_bits_batch_cpu(
    mat: &AffineBitsQuantizedMat,
    in_x: &[f32],
    batch_tokens: usize,
    out_y: &mut [f32],
) -> Result<()> {
    let need_x = checked_mul(batch_tokens, mat.in_features, "qmv_affine_bits_batch in_x")?;
    let need_y = checked_mul(
        batch_tokens,
        mat.out_features,
        "qmv_affine_bits_batch out_y",
    )?;
    if in_x.len() != need_x || out_y.len() != need_y {
        return Err(Error::InvalidShape(format!(
            "qmv_affine_bits_batch_cpu mismatch: in_x={} (need {need_x}), out_y={} (need {need_y})",
            in_x.len(),
            out_y.len()
        )));
    }
    if batch_tokens == 0 {
        return Ok(());
    }
    for (x_tok, y_tok) in in_x
        .chunks_exact(mat.in_features)
        .zip(out_y.chunks_exact_mut(mat.out_features))
    {
        qmv_affine_bits_packed_sb(mat, x_tok, y_tok)?;
    }
    Ok(())
}

/// Exact CPU reference for routed `MoE` `gather_qmv_affine_bits` across `expert_indices`, matching
/// GPU duplicate-slot padding (`slot > 0 && idx == expert_indices[0] -> 0.0`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Quant`] if experts or slices mismatch or a
/// non-duplicate expert index is out of bounds.
pub fn gather_qmv_affine_bits_cpu(
    experts: &[AffineBitsQuantizedMat],
    expert_indices: &[u32],
    in_x: &[f32],
    out_y: &mut [f32],
) -> Result<()> {
    let Some(first) = experts.first() else {
        return Err(Error::InvalidShape(
            "gather_qmv_affine_bits_cpu requires at least one expert".to_owned(),
        ));
    };
    let need_y = checked_mul(
        expert_indices.len(),
        first.out_features,
        "gather_qmv_affine_bits_cpu out_y",
    )?;
    if out_y.len() != need_y {
        return Err(Error::InvalidShape(format!(
            "gather_qmv_affine_bits_cpu out_y len {} != {need_y}",
            out_y.len()
        )));
    }
    let first_exp = expert_indices.first().copied();
    for (slot, &exp_u32) in expert_indices.iter().enumerate() {
        let y_slot = out_y
            .get_mut(slot * first.out_features..(slot + 1) * first.out_features)
            .ok_or_else(|| Error::InvalidShape("gather_qmv_affine_bits_cpu slot OOB".to_owned()))?;
        if slot > 0 && Some(exp_u32) == first_exp {
            y_slot.fill(0.0_f32);
            continue;
        }
        let exp_idx = usize::try_from(exp_u32)
            .map_err(|err| Error::InvalidShape(format!("expert index overflow: {err}")))?;
        let mat = experts.get(exp_idx).ok_or_else(|| {
            Error::InvalidShape(format!(
                "gather_qmv_affine_bits_cpu expert index {exp_idx} >= {}",
                experts.len()
            ))
        })?;
        qmv_affine_bits_packed_sb(mat, in_x, y_slot)?;
    }
    Ok(())
}

/// Exact CPU reference for fused clamped-`SwiGLU` + `MoE` down-projection `swiglu_down_affine_bits`,
/// matching GPU duplicate-slot padding (`slot > 0 && idx == expert_indices[0] -> 0.0`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Quant`] if experts or slices mismatch, `swiglu_limit`
/// is non-finite, or a non-duplicate expert index is out of bounds.
pub fn swiglu_down_affine_bits_cpu(
    experts: &[AffineBitsQuantizedMat],
    expert_indices: &[u32],
    in_gate: &[f32],
    in_up: &[f32],
    swiglu_limit: f32,
    out_y: &mut [f32],
) -> Result<()> {
    if !swiglu_limit.is_finite() {
        return Err(Error::InvalidShape(format!(
            "swiglu_down_affine_bits_cpu swiglu_limit ({swiglu_limit}) must be finite"
        )));
    }
    let Some(first) = experts.first() else {
        return Err(Error::InvalidShape(
            "swiglu_down_affine_bits_cpu requires at least one expert".to_owned(),
        ));
    };
    let in_f = first.in_features;
    let out_f = first.out_features;
    let need_act = checked_mul(expert_indices.len(), in_f, "swiglu_down act")?;
    let need_y = checked_mul(expert_indices.len(), out_f, "swiglu_down out_y")?;
    if in_gate.len() != need_act || in_up.len() != need_act || out_y.len() != need_y {
        return Err(Error::InvalidShape(format!(
            "swiglu_down_affine_bits_cpu mismatch: gate={}, up={} (need {need_act}), out_y={} (need {need_y})",
            in_gate.len(),
            in_up.len(),
            out_y.len()
        )));
    }
    let mut act_buf = vec![0.0_f32; in_f];
    let first_exp = expert_indices.first().copied();
    for (slot, &exp_u32) in expert_indices.iter().enumerate() {
        let y_slot = out_y
            .get_mut(slot * out_f..(slot + 1) * out_f)
            .ok_or_else(|| Error::InvalidShape("swiglu_down out slot OOB".to_owned()))?;
        if slot > 0 && Some(exp_u32) == first_exp {
            y_slot.fill(0.0_f32);
            continue;
        }
        let exp_idx = usize::try_from(exp_u32)
            .map_err(|err| Error::InvalidShape(format!("expert index overflow: {err}")))?;
        let mat = experts.get(exp_idx).ok_or_else(|| {
            Error::InvalidShape(format!(
                "swiglu_down_affine_bits_cpu expert index {exp_idx} >= {}",
                experts.len()
            ))
        })?;
        let gate_slot = in_gate
            .get(slot * in_f..(slot + 1) * in_f)
            .ok_or_else(|| Error::InvalidShape("swiglu_down gate slot OOB".to_owned()))?;
        let up_slot = in_up
            .get(slot * in_f..(slot + 1) * in_f)
            .ok_or_else(|| Error::InvalidShape("swiglu_down up slot OOB".to_owned()))?;
        for (dst, (&g, &u)) in act_buf.iter_mut().zip(gate_slot.iter().zip(up_slot.iter())) {
            *dst = clamped_swiglu_scalar(g, u, swiglu_limit);
        }
        qmv_affine_bits_packed_sb(mat, &act_buf, y_slot)?;
    }
    Ok(())
}

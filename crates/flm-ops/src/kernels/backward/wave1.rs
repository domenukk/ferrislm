//! Wave 1 (`L74.C.3`) backward kernels (`docs/design/training_and_quant.md` §4.3).
//!
//! Covers `lora_backward`, `qmv_transposed_4bit`, `qmm_transposed_4bit`, `rmsnorm_backward`,
//! `rmsnorm_gated_backward`, and `l2norm_backward`, and re-exports the `RoPE` backward kernels
//! from [`super::wave1_rope`] plus the activation / optimizer kernels from
//! [`super::wave1_gate_optim`].

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result, Shape};
use flm_quant::{GROUP_SIZE, dequant_affine_row, num_groups, packed_row_words};
use gpu_compute::{
    Binding,
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
};

pub use super::{
    wave1_gate_optim::{
        AdamWStepHyperParams, ChunkedCrossEntropySpec, FusedKdaGateBackwardGrads,
        FusedKdaGateBackwardInputs, GqaQGateBackwardGrads, GqaQGateBackwardInputs, adamw_step_cpu,
        adamw_step_gpu, chunked_cross_entropy_backward_cpu, chunked_cross_entropy_backward_gpu,
        fused_kda_gate_backward_cpu, fused_kda_gate_backward_gpu, fused_kda_gate_forward_cpu,
        gelu_backward_cpu, gelu_backward_gpu, gelu_tanh_forward_cpu, global_norm_cpu,
        global_norm_gpu, gqa_q_gate_backward_cpu, gqa_q_gate_backward_gpu, gqa_q_gate_forward_cpu,
        silu_backward_cpu, silu_backward_gpu, swiglu_backward_cpu, swiglu_backward_gpu,
    },
    wave1_rope::{
        RopeBackwardSpec, mrope_backward_cpu, mrope_backward_gpu, rope_backward_cpu,
        rope_backward_gpu,
    },
};
use crate::{
    kernels::{
        dispatch_kernel_sync,
        gemm_f32::{GemmF32Spec, GemmLayout, compile_gemm_f32_kernel, gemm_f32_cpu, gemm_f32_gpu},
    },
    shader,
    tensor::GpuTensor,
};

/// Workgroup size used by 1D entry points in `backward_wave1.tmpl.wgsl`.
pub const BACKWARD_WAVE1_WORKGROUP_SIZE: u32 = 64;

/// Workgroup tile size (`16 x 16`) for `qmm_transposed_4bit_kernel` shared-memory transpose.
pub const TRANSPOSED_QMV_TILE_SIZE: u32 = 16;

/// Kernel identifier for transposed 4-bit matrix multiplication (`qmm_transposed_4bit_kernel`).
pub const ID_QMM_TRANSPOSED_4BIT: KernelId = KernelId::new("qmm_transposed_4bit");
/// Kernel identifier for normalization backward (`norm_backward_kernel`).
pub const ID_NORM_BACKWARD: KernelId = KernelId::new("norm_backward");
/// Kernel identifier for normalization weight gradient reduction (`norm_weight_grad_kernel`).
pub const ID_NORM_WEIGHT_GRAD: KernelId = KernelId::new("norm_weight_grad");
/// Kernel identifier for `RoPE` / `M-RoPE` backward (`rope_backward_kernel`).
pub const ID_ROPE_BACKWARD: KernelId = KernelId::new("rope_backward");
/// Kernel identifier for activations and `GqaQGate` backward (`activation_backward_kernel`).
pub const ID_ACTIVATION_BACKWARD: KernelId = KernelId::new("activation_backward");
/// Kernel identifier for fused `KDA` gate backward (`fused_kda_gate_backward_kernel`).
pub const ID_FUSED_KDA_GATE_BACKWARD: KernelId = KernelId::new("fused_kda_gate_backward");
/// Kernel identifier for `AdamW` and squared-norm step (`adamw_and_norm_kernel`).
pub const ID_ADAMW_AND_NORM: KernelId = KernelId::new("adamw_and_norm");

pub(super) const ENTRY_QMM_TRANSPOSED_4BIT: &str = "qmm_transposed_4bit_kernel";
pub(super) const ENTRY_NORM_BACKWARD: &str = "norm_backward_kernel";
pub(super) const ENTRY_NORM_WEIGHT_GRAD: &str = "norm_weight_grad_kernel";
pub(super) const ENTRY_ROPE_BACKWARD: &str = "rope_backward_kernel";
pub(super) const ENTRY_ACTIVATION_BACKWARD: &str = "activation_backward_kernel";
pub(super) const ENTRY_FUSED_KDA_GATE_BACKWARD: &str = "fused_kda_gate_backward_kernel";
pub(super) const ENTRY_ADAMW_AND_NORM: &str = "adamw_and_norm_kernel";

/// `norm_backward_kernel` mode: plain `RMSNorm`.
const NORM_MODE_RMSNORM: u32 = 0;
/// `norm_backward_kernel` mode: `RMSNorm` with a sigmoid gate.
const NORM_MODE_GATED_SIGMOID: u32 = 1;
/// `norm_backward_kernel` mode: `RMSNorm` with a `SiLU` gate.
const NORM_MODE_GATED_SILU: u32 = 2;
/// `norm_backward_kernel` mode: smooth `L2Norm`.
const NORM_MODE_L2NORM: u32 = 3;

/// Largest integer magnitude that `f32` represents exactly (`2^24`).
const F32_EXACT_INTEGER_LIMIT: usize = 1 << f32::MANTISSA_DIGITS;

/// Push-constant parameters shared by entry points in `backward_wave1.tmpl.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct Wave1BackwardParams {
    /// Primary dimension (`batch`, `num_tokens`, or element count).
    pub dim0: u32,
    /// Secondary dimension (`out_features`, `hidden_dim`, `num_heads`, or `q_dim`).
    pub dim1: u32,
    /// Tertiary dimension (`in_features`, `head_dim`).
    pub dim2: u32,
    /// Bitflags / mode selector.
    pub flags: u32,
    /// Scalar parameter 0 (`eps`, `theta`, `lower_bound`, `lr`).
    pub scalar0: f32,
    /// Scalar parameter 1 (`pos_offset`, `beta1`).
    pub scalar1: f32,
    /// Scalar parameter 2 (`beta2`).
    pub scalar2: f32,
    /// Scalar parameter 3 (`adamw_eps`).
    pub scalar3: f32,
}

/// Convert a tensor dimension, index, or position to `f32` without rounding.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `value` exceeds `2^24` and would no longer convert exactly.
pub(super) fn exact_f32(value: usize) -> Result<f32> {
    if value > F32_EXACT_INTEGER_LIMIT {
        return Err(Error::InvalidShape(format!(
            "value {value} exceeds the exact f32 integer range ({F32_EXACT_INTEGER_LIMIT})"
        )));
    }
    let hi = match u16::try_from(value.div_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(value.rem_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    Ok(f32::from(hi) * 65_536.0 + f32::from(lo))
}

/// Borrow the first `len` elements of `buf`, naming the kernel in the error.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `buf` holds fewer than `len` elements.
pub(super) fn checked_prefix<'a, T>(buf: &'a [T], len: usize, kernel: &str) -> Result<&'a [T]> {
    buf.get(..len).ok_or_else(|| {
        Error::InvalidShape(format!(
            "{kernel}: buffer holds {} elements, expected at least {len}",
            buf.len()
        ))
    })
}

/// Mutably borrow the first `len` elements of `buf`, naming the kernel in the error.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `buf` holds fewer than `len` elements.
pub(super) fn checked_prefix_mut<'a, T>(
    buf: &'a mut [T],
    len: usize,
    kernel: &str,
) -> Result<&'a mut [T]> {
    let available = buf.len();
    buf.get_mut(..len).ok_or_else(|| {
        Error::InvalidShape(format!(
            "{kernel}: buffer holds {available} elements, expected at least {len}"
        ))
    })
}

pub(super) fn gpu_from_f32(device: &Arc<dyn ComputeDevice>, data: &[f32]) -> Result<GpuTensor> {
    let n = data.len().max(1);
    if data.is_empty() {
        GpuTensor::from_f32(Arc::clone(device), Shape::from([1]), &[0.0_f32])
    } else {
        GpuTensor::from_f32(Arc::clone(device), Shape::from([n]), data)
    }
}

pub(super) fn gpu_from_u32(device: &Arc<dyn ComputeDevice>, data: &[u32]) -> Result<GpuTensor> {
    let n = data.len().max(1);
    if data.is_empty() {
        GpuTensor::from_u32(Arc::clone(device), Shape::from([1]), &[0_u32])
    } else {
        GpuTensor::from_u32(Arc::clone(device), Shape::from([n]), data)
    }
}

pub(super) fn gpu_zeros_f32(device: &Arc<dyn ComputeDevice>, len: usize) -> Result<GpuTensor> {
    let n = len.max(1);
    let zeros = vec![0.0_f32; n];
    GpuTensor::from_f32(Arc::clone(device), Shape::from([n]), &zeros)
}

pub(super) fn gpu_zeros_u32(device: &Arc<dyn ComputeDevice>, len: usize) -> Result<GpuTensor> {
    let n = len.max(1);
    let zeros = vec![0_u32; n];
    GpuTensor::from_u32(Arc::clone(device), Shape::from([n]), &zeros)
}

pub(super) fn gemm_f32_host_on_gpu(
    device: &Arc<dyn ComputeDevice>,
    mat_a: &[f32],
    mat_b: &[f32],
    mat_c: &mut [f32],
    spec: GemmF32Spec,
) -> Result<()> {
    const KERNEL: &str = "gemm_f32_host_on_gpu";
    let kernel = compile_gemm_f32_kernel(device.as_ref(), DType::F32)?;
    let (a_rows, a_cols) = match spec.layout {
        GemmLayout::NN | GemmLayout::NT => (spec.m, spec.k),
        GemmLayout::TN => (spec.k, spec.m),
    };
    let (b_rows, b_cols) = match spec.layout {
        GemmLayout::NN | GemmLayout::TN => (spec.k, spec.n),
        GemmLayout::NT => (spec.n, spec.k),
    };
    let gpu_a = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([a_rows, a_cols]),
        checked_prefix(mat_a, a_rows * a_cols, KERNEL)?,
    )?;
    let gpu_b = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([b_rows, b_cols]),
        checked_prefix(mat_b, b_rows * b_cols, KERNEL)?,
    )?;
    let gpu_c = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([spec.m, spec.n]),
        checked_prefix(mat_c, spec.m * spec.n, KERNEL)?,
    )?;
    gemm_f32_gpu(kernel.as_ref(), &gpu_a, &gpu_b, &gpu_c, spec)?;
    let out = gpu_c.read_f32()?;
    checked_prefix_mut(mat_c, spec.m * spec.n, KERNEL)?.copy_from_slice(&out);
    Ok(())
}

/// Compile an entry point from `backward_wave1.tmpl.wgsl` on `device`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if shader rendering or pipeline compilation fails.
pub fn compile_wave1_kernel(
    device: &dyn ComputeDevice,
    id: KernelId,
    entry_point: &'static str,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::backward_wave1::Params::builder()
        .workgroup_size(BACKWARD_WAVE1_WORKGROUP_SIZE)
        .tile_size(TRANSPOSED_QMV_TILE_SIZE)
        .build()
        .template();
    let spec = KernelSpec::new(id, "")
        .with_entry_point(entry_point)
        .with_template(&tpl);
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("backward_wave1 compile failed: {e}")))
}

#[inline]
pub(super) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
pub(super) fn dsilu_f32(x: f32) -> f32 {
    let s = sigmoid_f32(x);
    s * (1.0 + x * (1.0 - s))
}

// ============================================================================
// 1. LoRA Forward & Backward (`lora_backward`)
// ============================================================================

/// Shape and scale specification for `lora_backward`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraBackwardSpec {
    /// Number of tokens (`batch`).
    pub batch: usize,
    /// Input feature dimension (`in_features`).
    pub in_features: usize,
    /// Output feature dimension (`out_features`).
    pub out_features: usize,
    /// Bottleneck rank (`rank`).
    pub rank: usize,
    /// Adapter scaling factor ($\alpha / r$).
    pub scale: f32,
}

/// Output gradients `(dx, dA, dB)` produced by `lora_backward`.
#[derive(Debug, Clone)]
pub struct LoraBackwardGrads {
    /// Gradient w.r.t. input `x` (`[batch, in_features]`).
    pub dx: Vec<f32>,
    /// Gradient w.r.t. down-projection `lora_a` (`[rank, in_features]`).
    pub d_lora_a: Vec<f32>,
    /// Gradient w.r.t. up-projection `lora_b` (`[out_features, rank]`).
    pub d_lora_b: Vec<f32>,
}

/// CPU forward reference for batched `LoRA`: $y = \text{scale} \cdot (x A^T) B^T$.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any slice length mismatches `spec`.
pub fn lora_forward_cpu(
    x: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    spec: LoraBackwardSpec,
) -> Result<Vec<f32>> {
    let mut u = vec![0.0_f32; spec.batch * spec.rank];
    gemm_f32_cpu(
        x,
        lora_a,
        &mut u,
        GemmF32Spec::new(spec.batch, spec.rank, spec.in_features, GemmLayout::NT),
    )?;
    let mut y = vec![0.0_f32; spec.batch * spec.out_features];
    gemm_f32_cpu(
        &u,
        lora_b,
        &mut y,
        GemmF32Spec::new(spec.batch, spec.out_features, spec.rank, GemmLayout::NT)
            .with_alpha_beta(spec.scale, 0.0),
    )?;
    Ok(y)
}

/// CPU reference for `lora_backward`: computes `(dx, dA, dB)` via `gemm_f32_cpu`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any slice length mismatches `spec`.
pub fn lora_backward_cpu(
    x: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    dy: &[f32],
    spec: LoraBackwardSpec,
) -> Result<LoraBackwardGrads> {
    let mut u = vec![0.0_f32; spec.batch * spec.rank];
    gemm_f32_cpu(
        x,
        lora_a,
        &mut u,
        GemmF32Spec::new(spec.batch, spec.rank, spec.in_features, GemmLayout::NT),
    )?;
    let mut d_lora_b = vec![0.0_f32; spec.out_features * spec.rank];
    gemm_f32_cpu(
        dy,
        &u,
        &mut d_lora_b,
        GemmF32Spec::new(spec.out_features, spec.rank, spec.batch, GemmLayout::TN)
            .with_alpha_beta(spec.scale, 0.0),
    )?;
    let mut du = vec![0.0_f32; spec.batch * spec.rank];
    gemm_f32_cpu(
        dy,
        lora_b,
        &mut du,
        GemmF32Spec::new(spec.batch, spec.rank, spec.out_features, GemmLayout::NN)
            .with_alpha_beta(spec.scale, 0.0),
    )?;
    let mut d_lora_a = vec![0.0_f32; spec.rank * spec.in_features];
    gemm_f32_cpu(
        &du,
        x,
        &mut d_lora_a,
        GemmF32Spec::new(spec.rank, spec.in_features, spec.batch, GemmLayout::TN),
    )?;
    let mut dx = vec![0.0_f32; spec.batch * spec.in_features];
    gemm_f32_cpu(
        &du,
        lora_a,
        &mut dx,
        GemmF32Spec::new(spec.batch, spec.in_features, spec.rank, GemmLayout::NN),
    )?;
    Ok(LoraBackwardGrads {
        dx,
        d_lora_a,
        d_lora_b,
    })
}

/// GPU implementation of `lora_backward` using `gemm_f32` (`NN` / `NT` / `TN`).
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU allocation or kernel execution fails.
pub fn lora_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    x: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    dy: &[f32],
    spec: LoraBackwardSpec,
) -> Result<LoraBackwardGrads> {
    let mut u = vec![0.0_f32; spec.batch * spec.rank];
    gemm_f32_host_on_gpu(
        device,
        x,
        lora_a,
        &mut u,
        GemmF32Spec::new(spec.batch, spec.rank, spec.in_features, GemmLayout::NT),
    )?;
    let mut d_lora_b = vec![0.0_f32; spec.out_features * spec.rank];
    gemm_f32_host_on_gpu(
        device,
        dy,
        &u,
        &mut d_lora_b,
        GemmF32Spec::new(spec.out_features, spec.rank, spec.batch, GemmLayout::TN)
            .with_alpha_beta(spec.scale, 0.0),
    )?;
    let mut du = vec![0.0_f32; spec.batch * spec.rank];
    gemm_f32_host_on_gpu(
        device,
        dy,
        lora_b,
        &mut du,
        GemmF32Spec::new(spec.batch, spec.rank, spec.out_features, GemmLayout::NN)
            .with_alpha_beta(spec.scale, 0.0),
    )?;
    let mut d_lora_a = vec![0.0_f32; spec.rank * spec.in_features];
    gemm_f32_host_on_gpu(
        device,
        &du,
        x,
        &mut d_lora_a,
        GemmF32Spec::new(spec.rank, spec.in_features, spec.batch, GemmLayout::TN),
    )?;
    let mut dx = vec![0.0_f32; spec.batch * spec.in_features];
    gemm_f32_host_on_gpu(
        device,
        &du,
        lora_a,
        &mut dx,
        GemmF32Spec::new(spec.batch, spec.in_features, spec.rank, GemmLayout::NN),
    )?;
    Ok(LoraBackwardGrads {
        dx,
        d_lora_a,
        d_lora_b,
    })
}

// ============================================================================
// 2. Transposed 4-bit Affine Matmul (`qmv_transposed_4bit`, `qmm_transposed_4bit`)
// ============================================================================

/// Shape specification for `qmv_transposed_4bit` / `qmm_transposed_4bit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransposedQmm4BitSpec {
    /// Batch size (`1` for `qmv_transposed_4bit`, `> 1` for `qmm_transposed_4bit`).
    pub batch: usize,
    /// Number of rows in `W_q` (`out_features`; may be ragged / non-multiple of tile size).
    pub out_features: usize,
    /// Number of columns in `W_q` (`in_features`; multiple of `group_size`).
    pub in_features: usize,
    /// Quantization group size (`GROUP_SIZE = 64`).
    pub group_size: usize,
}

impl TransposedQmm4BitSpec {
    /// Create a specification with default `GROUP_SIZE = 64`.
    #[must_use]
    pub const fn new(batch: usize, out_features: usize, in_features: usize) -> Self {
        Self {
            batch,
            out_features,
            in_features,
            group_size: GROUP_SIZE,
        }
    }
}

/// CPU reference for `qmm_transposed_4bit`: computes `dx = dy @ W_deq` (`[batch, in_features]`).
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `in_features` is not a multiple of `group_size` or buffer sizes mismatch.
pub fn qmm_transposed_4bit_cpu(
    dy: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    spec: TransposedQmm4BitSpec,
) -> Result<Vec<f32>> {
    if spec.group_size == 0 || !spec.in_features.is_multiple_of(spec.group_size) {
        return Err(Error::InvalidShape(format!(
            "qmm_transposed_4bit: in_features ({}) must be a multiple of group_size ({})",
            spec.in_features, spec.group_size
        )));
    }
    let words_per_row = packed_row_words(spec.in_features);
    let groups_per_row = num_groups(spec.in_features, spec.group_size)
        .map_err(|err| Error::InvalidShape(format!("qmm_transposed_4bit: {err}")))?;
    if dy.len() < spec.batch * spec.out_features
        || w_q.len() < spec.out_features * words_per_row
        || scales.len() < spec.out_features * groups_per_row
        || biases.len() < spec.out_features * groups_per_row
    {
        return Err(Error::InvalidShape(
            "qmm_transposed_4bit: buffer smaller than spec".to_owned(),
        ));
    }

    let mut dx = vec![0.0_f32; spec.batch * spec.in_features];
    if spec.batch == 0 || spec.out_features == 0 || spec.in_features == 0 {
        return Ok(dx);
    }
    let mut row_buf = vec![0.0_f32; spec.in_features];
    let weight_rows = w_q
        .chunks_exact(words_per_row)
        .zip(scales.chunks_exact(groups_per_row))
        .zip(biases.chunks_exact(groups_per_row))
        .take(spec.out_features);
    for (row, ((w_row, scale_row), bias_row)) in weight_rows.enumerate() {
        dequant_affine_row(
            w_row,
            scale_row,
            bias_row,
            spec.in_features,
            spec.group_size,
            &mut row_buf,
        );
        // Column `row` of `dy` (`[batch, out_features]`) scales the dequantized weight row.
        let dy_column = dy.iter().skip(row).step_by(spec.out_features);
        for (&dy_val, dx_row) in dy_column.zip(dx.chunks_exact_mut(spec.in_features)) {
            for (dst, &w_val) in dx_row.iter_mut().zip(row_buf.iter()) {
                *dst += dy_val * w_val;
            }
        }
    }
    Ok(dx)
}

/// Single-token (`batch = 1`) CPU reference for `qmv_transposed_4bit`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if buffer dimensions mismatch.
pub fn qmv_transposed_4bit_cpu(
    dy: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>> {
    qmm_transposed_4bit_cpu(
        dy,
        w_q,
        scales,
        biases,
        TransposedQmm4BitSpec::new(1, out_features, in_features),
    )
}

/// GPU implementation of `qmm_transposed_4bit` using workgroup shared-memory tile dequantization and transposition.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU buffer creation or kernel dispatch fails.
pub fn qmm_transposed_4bit_gpu(
    device: &Arc<dyn ComputeDevice>,
    dy: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    spec: TransposedQmm4BitSpec,
) -> Result<Vec<f32>> {
    let kernel = compile_wave1_kernel(
        device.as_ref(),
        ID_QMM_TRANSPOSED_4BIT,
        ENTRY_QMM_TRANSPOSED_4BIT,
    )?;
    let upstream_gpu = gpu_from_f32(
        device,
        checked_prefix(
            dy,
            spec.batch * spec.out_features,
            "qmm_transposed_4bit_gpu",
        )?,
    )?;
    let scales_gpu = gpu_from_f32(device, scales)?;
    let biases_gpu = gpu_from_f32(device, biases)?;
    let weights_gpu = gpu_from_u32(device, w_q)?;
    let input_grad_gpu = gpu_zeros_f32(device, spec.batch * spec.in_features)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;

    let batch_u32 =
        u32::try_from(spec.batch).map_err(|e| Error::Compute(format!("batch overflow: {e}")))?;
    let out_u32 = u32::try_from(spec.out_features)
        .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?;
    let in_u32 = u32::try_from(spec.in_features)
        .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?;
    let group_u32 = u32::try_from(spec.group_size)
        .map_err(|e| Error::Compute(format!("group_size overflow: {e}")))?;

    let params = Wave1BackwardParams {
        dim0: batch_u32,
        dim1: out_u32,
        dim2: in_u32,
        flags: group_u32,
        scalar0: 0.0,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };

    let grid = Dispatch::new(
        in_u32.div_ceil(TRANSPOSED_QMV_TILE_SIZE),
        batch_u32.div_ceil(TRANSPOSED_QMV_TILE_SIZE),
        1,
    );
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        grid,
        &[
            &upstream_gpu,
            &scales_gpu,
            &biases_gpu,
            &weights_gpu,
            &input_grad_gpu,
            &dummy_floats,
            &dummy_floats,
        ],
        &params,
    )?;

    input_grad_gpu.read_f32()
}

/// Single-token (`batch = 1`) GPU execution for `qmv_transposed_4bit`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn qmv_transposed_4bit_gpu(
    device: &Arc<dyn ComputeDevice>,
    dy: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>> {
    qmm_transposed_4bit_gpu(
        device,
        dy,
        w_q,
        scales,
        biases,
        TransposedQmm4BitSpec::new(1, out_features, in_features),
    )
}

// ============================================================================
// 3. Normalization Backwards (`rmsnorm_backward`, `rmsnorm_gated_backward`, `l2norm_backward`)
// ============================================================================

/// Gradients `(dx, dw, dgate)` returned by `rmsnorm_gated_backward`.
#[derive(Debug, Clone)]
pub struct RmsNormGatedBackwardGrads {
    /// Input gradient `dx` (`[num_tokens, hidden_dim]`).
    pub dx: Vec<f32>,
    /// Weight gradient `dw` (`[hidden_dim]`).
    pub dw: Vec<f32>,
    /// Pre-activation gate gradient `dgate` (`[num_tokens, hidden_dim]`).
    pub dgate: Vec<f32>,
}

/// Inputs for `rmsnorm_gated_backward`: $y = \text{rmsnorm}(x) \odot w \odot g(\text{gate\_raw})$.
#[derive(Debug, Clone, Copy)]
pub struct RmsNormGatedBackwardInputs<'a> {
    /// Pre-normalization activations `x` (`[num_tokens, hidden_dim]`).
    pub x: &'a [f32],
    /// Pre-activation gate values (`[num_tokens, hidden_dim]`).
    pub gate_raw: &'a [f32],
    /// Normalization weight (`[hidden_dim]`).
    pub weight: &'a [f32],
    /// Upstream gradient w.r.t. the gated output (`[num_tokens, hidden_dim]`).
    pub dy: &'a [f32],
    /// Number of tokens.
    pub num_tokens: usize,
    /// Hidden dimension.
    pub hidden_dim: usize,
    /// RMS epsilon.
    pub eps: f32,
    /// `true` selects the `SiLU` gate $g(z) = z \sigma(z)$, `false` the sigmoid gate $g(z) = \sigma(z)$.
    pub use_silu: bool,
}

/// Validate that `(num_tokens, hidden_dim)` row-major operands are large enough.
fn check_norm_lengths(
    kernel: &str,
    lengths: &[usize],
    required: usize,
    hidden_dim: usize,
) -> Result<()> {
    if hidden_dim == 0 || lengths.iter().any(|&len| len < required) {
        return Err(Error::InvalidShape(format!(
            "{kernel}: invalid slice lengths"
        )));
    }
    Ok(())
}

/// CPU reference for `rmsnorm_backward`: returns `(dx, dw)`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if input slice dimensions do not match `num_tokens * hidden_dim`.
pub fn rmsnorm_backward_cpu(
    x: &[f32],
    weight: &[f32],
    dy: &[f32],
    num_tokens: usize,
    hidden_dim: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let total = num_tokens * hidden_dim;
    check_norm_lengths(
        "rmsnorm_backward_cpu",
        &[x.len(), dy.len()],
        total,
        hidden_dim,
    )?;
    check_norm_lengths(
        "rmsnorm_backward_cpu",
        &[weight.len()],
        hidden_dim,
        hidden_dim,
    )?;
    let mut dx = vec![0.0_f32; total];
    let mut dw = vec![0.0_f32; hidden_dim];
    let dim_f32 = exact_f32(hidden_dim)?;

    let rows = x
        .chunks_exact(hidden_dim)
        .zip(dy.chunks_exact(hidden_dim))
        .zip(dx.chunks_exact_mut(hidden_dim))
        .take(num_tokens);
    for ((x_row, dy_row), dx_out) in rows {
        let sum_sq: f32 = x_row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / dim_f32 + eps).sqrt();
        let dot: f32 = x_row
            .iter()
            .zip(dy_row)
            .zip(weight)
            .map(|((&xv, &dyv), &wv)| dyv * wv * xv)
            .sum();
        let c_factor = (inv_rms * inv_rms * inv_rms) / dim_f32 * dot;
        let operands = x_row.iter().zip(dy_row).zip(weight);
        for ((dst, dw_i), ((&xv, &dyv), &wv)) in dx_out.iter_mut().zip(dw.iter_mut()).zip(operands)
        {
            *dst = inv_rms * dyv * wv - xv * c_factor;
            *dw_i += dyv * xv * inv_rms;
        }
    }
    Ok((dx, dw))
}

/// Dispatch `norm_backward_kernel` (`dx`) followed by `norm_weight_grad_kernel` (`dw`).
fn dispatch_norm_backward_pair(
    device: &Arc<dyn ComputeDevice>,
    params: Wave1BackwardParams,
    input_grad_bindings: &[&dyn Binding],
    weight_grad_bindings: &[&dyn Binding],
) -> Result<()> {
    let norm_backward_kernel =
        compile_wave1_kernel(device.as_ref(), ID_NORM_BACKWARD, ENTRY_NORM_BACKWARD)?;
    let weight_grad_kernel =
        compile_wave1_kernel(device.as_ref(), ID_NORM_WEIGHT_GRAD, ENTRY_NORM_WEIGHT_GRAD)?;
    dispatch_kernel_sync(
        device.as_ref(),
        norm_backward_kernel.as_ref(),
        Dispatch::linear(params.dim0.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        input_grad_bindings,
        &params,
    )?;
    dispatch_kernel_sync(
        device.as_ref(),
        weight_grad_kernel.as_ref(),
        Dispatch::linear(params.dim1.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        weight_grad_bindings,
        &params,
    )
}

/// GPU implementation of `rmsnorm_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn rmsnorm_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    x: &[f32],
    weight: &[f32],
    dy: &[f32],
    num_tokens: usize,
    hidden_dim: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    const KERNEL: &str = "rmsnorm_backward_gpu";
    let total = num_tokens * hidden_dim;
    let x_gpu = gpu_from_f32(device, checked_prefix(x, total, KERNEL)?)?;
    let weight_gpu = gpu_from_f32(device, checked_prefix(weight, hidden_dim, KERNEL)?)?;
    let upstream_gpu = gpu_from_f32(device, checked_prefix(dy, total, KERNEL)?)?;
    let input_grad_gpu = gpu_zeros_f32(device, total)?;
    let weight_grad_gpu = gpu_zeros_f32(device, hidden_dim)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;
    let dummy_floats = gpu_zeros_f32(device, total)?;

    let tok_u32 = u32::try_from(num_tokens).map_err(|e| Error::Compute(format!("{e}")))?;
    let dim_u32 = u32::try_from(hidden_dim).map_err(|e| Error::Compute(format!("{e}")))?;
    let params = Wave1BackwardParams {
        dim0: tok_u32,
        dim1: dim_u32,
        dim2: 0,
        flags: NORM_MODE_RMSNORM,
        scalar0: eps,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };

    dispatch_norm_backward_pair(
        device,
        params,
        &[
            &x_gpu,
            &weight_gpu,
            &upstream_gpu,
            &dummy_words,
            &input_grad_gpu,
            &weight_grad_gpu,
            &dummy_floats,
        ],
        &[
            &x_gpu,
            &dummy_floats,
            &upstream_gpu,
            &dummy_words,
            &input_grad_gpu,
            &weight_grad_gpu,
            &dummy_floats,
        ],
    )?;

    Ok((input_grad_gpu.read_f32()?, weight_grad_gpu.read_f32()?))
}

/// Gate activation value and derivative for `rmsnorm_gated_backward`.
#[inline]
fn gate_activation(z: f32, use_silu: bool) -> (f32, f32) {
    if use_silu {
        (silu_f32(z), dsilu_f32(z))
    } else {
        let s = sigmoid_f32(z);
        (s, s * (1.0 - s))
    }
}

/// CPU reference for `rmsnorm_gated_backward`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if input slice dimensions do not match `num_tokens * hidden_dim`.
pub fn rmsnorm_gated_backward_cpu(
    inputs: RmsNormGatedBackwardInputs<'_>,
) -> Result<RmsNormGatedBackwardGrads> {
    const KERNEL: &str = "rmsnorm_gated_backward_cpu";
    let RmsNormGatedBackwardInputs {
        x,
        gate_raw,
        weight,
        dy,
        num_tokens,
        hidden_dim,
        eps,
        use_silu,
    } = inputs;
    let total = num_tokens * hidden_dim;
    check_norm_lengths(
        KERNEL,
        &[x.len(), gate_raw.len(), dy.len()],
        total,
        hidden_dim,
    )?;
    check_norm_lengths(KERNEL, &[weight.len()], hidden_dim, hidden_dim)?;
    let mut dx = vec![0.0_f32; total];
    let mut dw = vec![0.0_f32; hidden_dim];
    let mut dgate = vec![0.0_f32; total];
    let dim_f32 = exact_f32(hidden_dim)?;

    let rows = x
        .chunks_exact(hidden_dim)
        .zip(gate_raw.chunks_exact(hidden_dim))
        .zip(dy.chunks_exact(hidden_dim))
        .zip(
            dx.chunks_exact_mut(hidden_dim)
                .zip(dgate.chunks_exact_mut(hidden_dim)),
        )
        .take(num_tokens);
    for (((x_row, gate_row), dy_row), (dx_out, dgate_out)) in rows {
        let sum_sq: f32 = x_row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / dim_f32 + eps).sqrt();
        let dot_du_w_x: f32 = gate_row
            .iter()
            .zip(dy_row)
            .zip(x_row.iter().zip(weight))
            .map(|((&z, &dyv), (&xv, &wv))| dyv * gate_activation(z, use_silu).0 * wv * xv)
            .sum();
        let c_factor = (inv_rms * inv_rms * inv_rms) / dim_f32 * dot_du_w_x;
        let outputs = dx_out
            .iter_mut()
            .zip(dgate_out.iter_mut())
            .zip(dw.iter_mut());
        let operands = gate_row.iter().zip(dy_row).zip(x_row.iter().zip(weight));
        for (((dst_dx, dst_dgate), dw_i), ((&z, &dyv), (&xv, &wv))) in outputs.zip(operands) {
            let (gate_val, gate_grad) = gate_activation(z, use_silu);
            let u_val = xv * inv_rms * wv;
            let du = dyv * gate_val;
            *dst_dx = inv_rms * du * wv - xv * c_factor;
            *dw_i += du * xv * inv_rms;
            *dst_dgate = dyv * u_val * gate_grad;
        }
    }
    Ok(RmsNormGatedBackwardGrads { dx, dw, dgate })
}

/// GPU implementation of `rmsnorm_gated_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn rmsnorm_gated_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    inputs: RmsNormGatedBackwardInputs<'_>,
) -> Result<RmsNormGatedBackwardGrads> {
    const KERNEL: &str = "rmsnorm_gated_backward_gpu";
    let RmsNormGatedBackwardInputs {
        x,
        gate_raw,
        weight,
        dy,
        num_tokens,
        hidden_dim,
        eps,
        use_silu,
    } = inputs;
    let total = num_tokens * hidden_dim;
    let x_gpu = gpu_from_f32(device, checked_prefix(x, total, KERNEL)?)?;
    let weight_gpu = gpu_from_f32(device, checked_prefix(weight, hidden_dim, KERNEL)?)?;
    let upstream_gpu = gpu_from_f32(device, checked_prefix(dy, total, KERNEL)?)?;
    let gate_in_gpu = gpu_from_f32(device, checked_prefix(gate_raw, total, KERNEL)?)?;
    let gate_grad_gpu = gpu_from_f32(device, checked_prefix(gate_raw, total, KERNEL)?)?;
    let input_grad_gpu = gpu_zeros_f32(device, total)?;
    let weight_grad_gpu = gpu_zeros_f32(device, hidden_dim)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let tok_u32 = u32::try_from(num_tokens).map_err(|e| Error::Compute(format!("{e}")))?;
    let dim_u32 = u32::try_from(hidden_dim).map_err(|e| Error::Compute(format!("{e}")))?;
    let mode = if use_silu {
        NORM_MODE_GATED_SILU
    } else {
        NORM_MODE_GATED_SIGMOID
    };
    let params = Wave1BackwardParams {
        dim0: tok_u32,
        dim1: dim_u32,
        dim2: 0,
        flags: mode,
        scalar0: eps,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };

    dispatch_norm_backward_pair(
        device,
        params,
        &[
            &x_gpu,
            &weight_gpu,
            &upstream_gpu,
            &dummy_words,
            &input_grad_gpu,
            &weight_grad_gpu,
            &gate_grad_gpu,
        ],
        &[
            &x_gpu,
            &gate_in_gpu,
            &upstream_gpu,
            &dummy_words,
            &input_grad_gpu,
            &weight_grad_gpu,
            &gate_grad_gpu,
        ],
    )?;

    Ok(RmsNormGatedBackwardGrads {
        dx: input_grad_gpu.read_f32()?,
        dw: weight_grad_gpu.read_f32()?,
        dgate: gate_grad_gpu.read_f32()?,
    })
}

/// CPU forward reference for smooth `L2Norm`: `y = x / sqrt(sum_j x_j^2 + eps)`.
#[must_use]
pub fn l2norm_forward_cpu(x: &[f32], num_tokens: usize, hidden_dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_tokens * hidden_dim];
    if hidden_dim == 0 {
        return out;
    }
    for (row, out_row) in x
        .chunks_exact(hidden_dim)
        .zip(out.chunks_exact_mut(hidden_dim))
    {
        let sum_sq: f32 = row.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sum_sq + eps).sqrt();
        for (dst, &v) in out_row.iter_mut().zip(row.iter()) {
            *dst = v * inv;
        }
    }
    out
}

/// CPU reference for `l2norm_backward`: `dx_i = r * (dy_i - x_i * r^2 * sum_j dy_j * x_j)`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if slice lengths mismatch.
pub fn l2norm_backward_cpu(
    x: &[f32],
    dy: &[f32],
    num_tokens: usize,
    hidden_dim: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    let total = num_tokens * hidden_dim;
    check_norm_lengths(
        "l2norm_backward_cpu",
        &[x.len(), dy.len()],
        total,
        hidden_dim,
    )?;
    let mut dx = vec![0.0_f32; total];
    let rows = x
        .chunks_exact(hidden_dim)
        .zip(dy.chunks_exact(hidden_dim))
        .zip(dx.chunks_exact_mut(hidden_dim))
        .take(num_tokens);
    for ((x_row, dy_row), dx_out) in rows {
        let sum_sq: f32 = x_row.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sum_sq + eps).sqrt();
        let inv3 = inv * inv * inv;
        let dot: f32 = x_row.iter().zip(dy_row).map(|(&xv, &dyv)| xv * dyv).sum();
        for (dst, (&xv, &dyv)) in dx_out.iter_mut().zip(x_row.iter().zip(dy_row)) {
            *dst = inv * dyv - xv * inv3 * dot;
        }
    }
    Ok(dx)
}

/// GPU implementation of `l2norm_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn l2norm_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    x: &[f32],
    dy: &[f32],
    num_tokens: usize,
    hidden_dim: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    const KERNEL: &str = "l2norm_backward_gpu";
    let norm_backward_kernel =
        compile_wave1_kernel(device.as_ref(), ID_NORM_BACKWARD, ENTRY_NORM_BACKWARD)?;
    let total = num_tokens * hidden_dim;
    let x_gpu = gpu_from_f32(device, checked_prefix(x, total, KERNEL)?)?;
    let upstream_gpu = gpu_from_f32(device, checked_prefix(dy, total, KERNEL)?)?;
    let input_grad_gpu = gpu_zeros_f32(device, total)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let tok_u32 = u32::try_from(num_tokens).map_err(|e| Error::Compute(format!("{e}")))?;
    let dim_u32 = u32::try_from(hidden_dim).map_err(|e| Error::Compute(format!("{e}")))?;
    let params = Wave1BackwardParams {
        dim0: tok_u32,
        dim1: dim_u32,
        dim2: 0,
        flags: NORM_MODE_L2NORM,
        scalar0: eps,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };

    dispatch_kernel_sync(
        device.as_ref(),
        norm_backward_kernel.as_ref(),
        Dispatch::linear(tok_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &x_gpu,
            &dummy_floats,
            &upstream_gpu,
            &dummy_words,
            &input_grad_gpu,
            &dummy_floats,
            &dummy_floats,
        ],
        &params,
    )?;

    input_grad_gpu.read_f32()
}

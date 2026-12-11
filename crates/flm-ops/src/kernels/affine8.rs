//! 8-bit affine quantization (`quantize_affine8`), dequantization (`dequant_affine8`),
//! and matrix-vector multiplication (`qmv_affine8`) kernels and CPU reference wrappers.
//!
//! Pairs `crates/flm-ops/shaders/qmv_affine8.tmpl.wgsl` with the canonical CPU references in
//! [`flm_quant::affine8`] (`docs/design/training_and_quant.md` §3.1, Track L74.A.3).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result};
use flm_quant::{
    AFFINE8_WORDS_PER_GROUP, Affine8QuantizedMat, BYTES_PER_U32, Estimator, GROUP_SIZE,
    dequant_affine8, num_groups, packed_affine8_row_words, qmv_affine8, quantize_affine8,
    quantize_affine8_into,
};
use gpu_compute::{
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
};

use crate::{shader, tensor::GpuTensor};

/// Kernel identifier for 8-bit affine quantization (`quantize_affine8`).
pub const ID_QUANTIZE_AFFINE8: KernelId = KernelId::new("quantize_affine8");

/// Kernel identifier for 8-bit affine dequantization (`dequant_affine8`).
pub const ID_DEQUANT_AFFINE8: KernelId = KernelId::new("dequant_affine8");

/// Kernel identifier for 8-bit affine matrix-vector multiplication (`qmv_affine8`).
pub const ID_QMV_AFFINE8: KernelId = KernelId::new("qmv_affine8");

/// Kernel identifier for 8-bit affine matrix-vector multiplication with bias (`qmv_affine8_bias`).
pub const ID_QMV_AFFINE8_BIAS: KernelId = KernelId::new("qmv_affine8_bias");

/// Kernel identifier for multi-row subgroup-tiled 8-bit affine QMV (`qmv_affine8_fast`).
pub const ID_QMV_AFFINE8_FAST: KernelId = KernelId::new("qmv_affine8_fast");

/// Kernel identifier for register-blocked `32 x 64` 8-bit affine GEMM (`gemm_affine8_tiled`).
pub const ID_GEMM_AFFINE8_TILED: KernelId = KernelId::new("gemm_affine8_tiled");

/// Kernel identifier for compact `16 x 64` 8-bit affine GEMM (`gemm_affine8_tiled_m16`).
pub const ID_GEMM_AFFINE8_TILED_M16: KernelId = KernelId::new("gemm_affine8_tiled_m16");

/// Shader entry point for 8-bit affine quantization.
pub const QUANTIZE_AFFINE8_ENTRY: &str = "quantize_affine8_kernel";

/// Shader entry point for 8-bit affine dequantization.
pub const DEQUANT_AFFINE8_ENTRY: &str = "dequant_affine8_kernel";

/// Shader entry point for 8-bit affine matrix-vector multiplication.
pub const QMV_AFFINE8_ENTRY: &str = "qmv_affine8_kernel";

/// Shader entry point for multi-row subgroup-tiled 8-bit affine QMV.
pub const QMV_AFFINE8_FAST_ENTRY: &str = "qmv_affine8_fast_kernel";

/// Shader entry point for register-blocked `32 x 64` 8-bit affine GEMM.
pub const GEMM_AFFINE8_TILED_ENTRY: &str = "gemm_4bit_tiled_kernel";

/// Shader entry point for compact `16 x 64` 8-bit affine GEMM.
pub const GEMM_AFFINE8_TILED_M16_ENTRY: &str = "gemm_4bit_tiled_m16_kernel";

/// Reduction-slice alignment (`RB_K = 32`) required by register-blocked `gemm_affine8_tiled*`.
pub const GEMM_AFFINE8_TILED_K_ALIGN: usize = 32;

/// Output rows computed per workgroup by `qmv_affine8_fast` on `SG16` (`WORKGROUP_SIZE = 64`).
pub const QMV_AFFINE8_FAST_SG16_ROWS_PER_WG: u32 = 8;

/// Output rows computed per workgroup by `qmv_affine8_fast` on `SG32`/`SG64` (`WORKGROUP_SIZE = 128`).
pub const QMV_AFFINE8_FAST_SG32_ROWS_PER_WG: u32 = 16;

/// Workgroup size for `quantize_affine8_kernel` (one thread per 64-element group).
pub const AFFINE8_QUANTIZE_WORKGROUP_SIZE: u32 = 64;

/// Workgroup size for `dequant_affine8_kernel` (one thread per element).
pub const AFFINE8_DEQUANT_WORKGROUP_SIZE: u32 = 64;

pub(crate) const MAX_GRID_DIM_X: u32 = 65_535;
const ERR_INPUT_LEN_MISMATCH: &str =
    "input weight buffer length smaller than out_features * in_features";
const ERR_WQ_LEN_MISMATCH: &str =
    "affine8 w_q buffer length smaller than required packed 32-bit words";
const ERR_SCALE_BIAS_LEN_MISMATCH: &str =
    "affine8 scale or bias buffer length smaller than total quantization groups";
const ERR_VEC_LEN_MISMATCH: &str = "affine8 input or output vector buffer length mismatch";
const ERR_DTYPE_UNSUPPORTED: &str = "affine8 kernels support only F32 and F16 scalar dtypes";

/// Push-constant parameters for `quantize_affine8_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct QuantizeAffine8Params {
    /// Number of rows (`out_features`).
    pub out_features: u32,
    /// Number of columns (`in_features`).
    pub in_features: u32,
    /// Estimator discriminant (`0 = RoundToNearest`, `1 = MseSearch`).
    pub estimator: u32,
    /// Total quantization groups (`out_features * groups_per_row`).
    pub total_groups: u32,
}

/// Push-constant parameters for `dequant_affine8_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct DequantAffine8Params {
    /// Total dequantized elements (`out_features * in_features`).
    pub total_elements: u32,
    /// Number of input features per row (`in_features`).
    pub in_features: u32,
}

/// Push-constant parameters for `qmv_affine8_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct QmvAffine8Params {
    /// Number of output features (`out_features`).
    pub out_features: u32,
    /// Number of input features (`in_features`).
    pub in_features: u32,
}

fn scalar_for_dtype(dtype: DType) -> Result<shader::Scalar> {
    match dtype {
        DType::F32 => Ok(shader::Scalar::F32),
        DType::F16 => Ok(shader::Scalar::F16),
        other => Err(Error::InvalidDType(format!(
            "{ERR_DTYPE_UNSUPPORTED}: {other}"
        ))),
    }
}

/// Canonical CPU reference for `quantize_affine8`, delegating to [`flm_quant::quantize_affine8`].
///
/// # Errors
/// Returns [`Error::Quant`] if `input` is undersized or dimensions are invalid.
pub fn quantize_affine8_cpu(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    estimator: Estimator,
) -> Result<Affine8QuantizedMat> {
    quantize_affine8(input, out_features, in_features, GROUP_SIZE, estimator)
}

/// Canonical in-place CPU reference for `quantize_affine8`.
///
/// # Errors
/// Returns [`Error::Quant`] if any slice is undersized.
pub fn quantize_affine8_into_cpu(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    estimator: Estimator,
    out_w_q: &mut [u32],
    out_scales: &mut [f32],
    out_biases: &mut [f32],
) -> Result<()> {
    quantize_affine8_into(
        input,
        flm_quant::QuantizedShape::new(out_features, in_features, GROUP_SIZE),
        estimator,
        out_w_q,
        out_scales,
        out_biases,
    )
}

/// Canonical CPU reference for `dequant_affine8`.
///
/// # Errors
/// Returns [`Error::Quant`] if any slice is undersized.
pub fn dequant_affine8_cpu(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_f32: &mut [f32],
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    dequant_affine8(
        w_q,
        scales,
        biases,
        out_features,
        in_features,
        GROUP_SIZE,
        out_f32,
    )
}

/// Canonical CPU reference for `qmv_affine8`.
///
/// # Errors
/// Returns [`Error::Quant`] if any slice is undersized.
pub fn qmv_affine8_cpu(
    in_x: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_y: &mut [f32],
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    qmv_affine8(
        w_q,
        scales,
        biases,
        in_x,
        flm_quant::QuantizedShape::new(out_features, in_features, GROUP_SIZE),
        out_y,
    )
}

/// Compiles the `quantize_affine8` pipeline for `device` and `scale_dtype` (`F32` or `F16`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported dtypes or [`Error::Compute`] if shader compilation fails.
pub fn compile_quantize_affine8_kernel(
    device: &dyn ComputeDevice,
    scale_dtype: DType,
) -> Result<Arc<dyn ComputeKernel>> {
    let scalar = scalar_for_dtype(scale_dtype)?;
    let quant_group_u32 =
        u32::try_from(GROUP_SIZE).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let words_per_group_u32 =
        u32::try_from(AFFINE8_WORDS_PER_GROUP).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let bytes_per_word_u32 =
        u32::try_from(BYTES_PER_U32).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let tpl = shader::qmv_affine8::Params::builder()
        .scalar(scalar)
        .workgroup_size(AFFINE8_QUANTIZE_WORKGROUP_SIZE)
        .bytes_per_word(bytes_per_word_u32)
        .quant_group_size(quant_group_u32)
        .words_per_group(words_per_group_u32)
        .subgroup(false)
        .with_bias(false)
        .quantize(true)
        .dequant(false)
        .build()
        .template();

    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_QUANTIZE_AFFINE8,
        QUANTIZE_AFFINE8_ENTRY,
        Some(&tpl),
        None,
    );
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Compiles the `dequant_affine8` pipeline for `device` and `dtype` (`F32` or `F16`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported dtypes or [`Error::Compute`] if shader compilation fails.
pub fn compile_dequant_affine8_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_dequant_affine8_kernel_with_group(device, dtype, GROUP_SIZE)
}

/// Compiles the `dequant_affine8` pipeline for an explicit `group_size` (`32`, `64`, `128`, etc.).
///
/// # Errors
/// Returns [`Error::InvalidShape`], [`Error::InvalidDType`], or [`Error::Compute`] on invalid group size or compile failure.
pub fn compile_dequant_affine8_kernel_with_group(
    device: &dyn ComputeDevice,
    dtype: DType,
    group_size: usize,
) -> Result<Arc<dyn ComputeKernel>> {
    if group_size == 0 || !group_size.is_multiple_of(BYTES_PER_U32) {
        return Err(Error::InvalidShape(format!(
            "affine8 group_size ({group_size}) must be a non-zero multiple of {BYTES_PER_U32}"
        )));
    }
    let scalar = scalar_for_dtype(dtype)?;
    let quant_group_u32 =
        u32::try_from(group_size).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let words_per_group_u32 =
        u32::try_from(group_size >> 2).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let bytes_per_word_u32 =
        u32::try_from(BYTES_PER_U32).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let tpl = shader::qmv_affine8::Params::builder()
        .scalar(scalar)
        .workgroup_size(AFFINE8_DEQUANT_WORKGROUP_SIZE)
        .bytes_per_word(bytes_per_word_u32)
        .quant_group_size(quant_group_u32)
        .words_per_group(words_per_group_u32)
        .subgroup(false)
        .with_bias(false)
        .quantize(false)
        .dequant(true)
        .build()
        .template();

    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_DEQUANT_AFFINE8,
        DEQUANT_AFFINE8_ENTRY,
        Some(&tpl),
        None,
    );
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Compiles the `qmv_affine8` pipeline for `device`, `dtype`, and `with_bias`.
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported dtypes or [`Error::Compute`] if shader compilation fails.
pub fn compile_qmv_affine8_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
    with_bias: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_qmv_affine8_kernel_with_group(device, dtype, GROUP_SIZE, with_bias)
}

/// Compiles the `qmv_affine8` pipeline for an explicit `group_size` (`32`, `64`, `128`, etc.).
///
/// # Errors
/// Returns [`Error::InvalidShape`], [`Error::InvalidDType`], or [`Error::Compute`] on invalid group size or compile failure.
pub fn compile_qmv_affine8_kernel_with_group(
    device: &dyn ComputeDevice,
    dtype: DType,
    group_size: usize,
    with_bias: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    const MIN_QMV_WORKGROUP_SIZE: u32 = 16;
    const MAX_QMV_WORKGROUP_SIZE: u32 = 64;

    if group_size == 0 || !group_size.is_multiple_of(BYTES_PER_U32) {
        return Err(Error::InvalidShape(format!(
            "affine8 group_size ({group_size}) must be a non-zero multiple of {BYTES_PER_U32}"
        )));
    }
    let scalar = scalar_for_dtype(dtype)?;
    let eff_sg = device.caps().effective_subgroup_size();
    let sg_size = if eff_sg >= MIN_QMV_WORKGROUP_SIZE {
        eff_sg.clamp(MIN_QMV_WORKGROUP_SIZE, MAX_QMV_WORKGROUP_SIZE)
    } else {
        MAX_QMV_WORKGROUP_SIZE
    };
    let subgroup =
        device.caps().subgroup.supports_basic && device.caps().subgroup.supports_arithmetic;

    let quant_group_u32 =
        u32::try_from(group_size).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let words_per_group_u32 =
        u32::try_from(group_size >> 2).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let bytes_per_word_u32 =
        u32::try_from(BYTES_PER_U32).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let tpl = shader::qmv_affine8::Params::builder()
        .scalar(scalar)
        .workgroup_size(sg_size)
        .bytes_per_word(bytes_per_word_u32)
        .quant_group_size(quant_group_u32)
        .words_per_group(words_per_group_u32)
        .subgroup(subgroup)
        .with_bias(with_bias)
        .quantize(false)
        .dequant(false)
        .build()
        .template();

    let id = if with_bias {
        ID_QMV_AFFINE8_BIAS
    } else {
        ID_QMV_AFFINE8
    };
    let spec =
        crate::embedded_spirv::resolve_kernel_spec(device, id, QMV_AFFINE8_ENTRY, Some(&tpl), None);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Dispatches `quantize_affine8_kernel` synchronously on `in_weights.device`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any tensor binding is undersized or [`Error::Compute`] on dispatch failure.
pub fn quantize_affine8_gpu(
    kernel: &dyn ComputeKernel,
    in_weights: &GpuTensor,
    out_w_q: &GpuTensor,
    out_scales: &GpuTensor,
    out_biases: &GpuTensor,
    (out_features, in_features): (usize, usize),
    estimator: Estimator,
) -> Result<()> {
    let total_elems = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::InvalidShape("matrix element count overflows usize".to_owned()))?;
    if total_elems == 0 {
        return Ok(());
    }
    if in_weights.numel() < total_elems {
        return Err(Error::InvalidShape(format!(
            "{ERR_INPUT_LEN_MISMATCH}: got {}, expected {total_elems}",
            in_weights.numel()
        )));
    }

    let groups_per_row =
        num_groups(in_features, GROUP_SIZE).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(in_features);
    let total_words = out_features
        .checked_mul(words_per_row)
        .ok_or_else(|| Error::InvalidShape("packed word count overflows usize".to_owned()))?;
    let total_groups = out_features
        .checked_mul(groups_per_row)
        .ok_or_else(|| Error::InvalidShape("group count overflows usize".to_owned()))?;

    if out_w_q.numel() < total_words {
        return Err(Error::InvalidShape(format!(
            "{ERR_WQ_LEN_MISMATCH}: got {}, expected {total_words}",
            out_w_q.numel()
        )));
    }
    if out_scales.numel() < total_groups || out_biases.numel() < total_groups {
        return Err(Error::InvalidShape(format!(
            "{ERR_SCALE_BIAS_LEN_MISMATCH}: scales={}, biases={}, expected {total_groups}",
            out_scales.numel(),
            out_biases.numel()
        )));
    }

    let out_features_u32 =
        u32::try_from(out_features).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let in_features_u32 =
        u32::try_from(in_features).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let total_groups_u32 =
        u32::try_from(total_groups).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let params = QuantizeAffine8Params {
        out_features: out_features_u32,
        in_features: in_features_u32,
        estimator: estimator.as_u32(),
        total_groups: total_groups_u32,
    };
    let grid = Dispatch::linear(total_groups_u32.div_ceil(AFFINE8_QUANTIZE_WORKGROUP_SIZE));

    super::dispatch_kernel_sync(
        in_weights.device().as_ref(),
        kernel,
        grid,
        &[in_weights, out_w_q, out_scales, out_biases],
        &params,
    )
}

/// Dispatches `dequant_affine8_kernel` synchronously on `w_q.device` with default `GROUP_SIZE` (`64`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any tensor binding is undersized or [`Error::Compute`] on dispatch failure.
pub fn dequant_affine8_gpu(
    kernel: &dyn ComputeKernel,
    w_q: &GpuTensor,
    scales: &GpuTensor,
    biases: &GpuTensor,
    out_tensor: &GpuTensor,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    dequant_affine8_gpu_with_group(
        kernel,
        (w_q, scales, biases),
        out_tensor,
        (out_features, in_features),
        GROUP_SIZE,
    )
}

/// Dispatches `dequant_affine8_kernel` synchronously on `w_q.device` with an explicit `group_size`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any tensor binding is undersized or [`Error::Compute`] on dispatch failure.
pub fn dequant_affine8_gpu_with_group(
    kernel: &dyn ComputeKernel,
    (w_q, scales, biases): (&GpuTensor, &GpuTensor, &GpuTensor),
    out_tensor: &GpuTensor,
    (out_features, in_features): (usize, usize),
    group_size: usize,
) -> Result<()> {
    let total_elems = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::InvalidShape("matrix element count overflows usize".to_owned()))?;
    if total_elems == 0 {
        return Ok(());
    }
    if out_tensor.numel() < total_elems {
        return Err(Error::InvalidShape(format!(
            "{ERR_INPUT_LEN_MISMATCH}: got {}, expected {total_elems}",
            out_tensor.numel()
        )));
    }

    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(in_features);
    let total_words = out_features
        .checked_mul(words_per_row)
        .ok_or_else(|| Error::InvalidShape("packed word count overflows usize".to_owned()))?;
    let total_groups = out_features
        .checked_mul(groups_per_row)
        .ok_or_else(|| Error::InvalidShape("group count overflows usize".to_owned()))?;

    if w_q.numel() < total_words {
        return Err(Error::InvalidShape(format!(
            "{ERR_WQ_LEN_MISMATCH}: got {}, expected {total_words}",
            w_q.numel()
        )));
    }
    if scales.numel() < total_groups || biases.numel() < total_groups {
        return Err(Error::InvalidShape(format!(
            "{ERR_SCALE_BIAS_LEN_MISMATCH}: scales={}, biases={}, expected {total_groups}",
            scales.numel(),
            biases.numel()
        )));
    }

    let total_elems_u32 =
        u32::try_from(total_elems).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let in_features_u32 =
        u32::try_from(in_features).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let params = DequantAffine8Params {
        total_elements: total_elems_u32,
        in_features: in_features_u32,
    };
    let grid = dequant_affine8_dispatch(total_elems_u32);

    super::dispatch_kernel_sync(
        w_q.device().as_ref(),
        kernel,
        grid,
        &[w_q, scales, biases, out_tensor],
        &params,
    )
}

/// Computes the 1D or 2D-wrapped [`Dispatch`] grid for `dequant_affine8_kernel`, keeping
/// `x <= 65_535` so matrices larger than `65_535 * 64` elements respect Vulkan/WebGPU
/// `maxComputeWorkgroupsPerDimension`.
#[must_use]
pub const fn dequant_affine8_dispatch(total_elements: u32) -> Dispatch {
    let total_wgs = total_elements.div_ceil(AFFINE8_DEQUANT_WORKGROUP_SIZE);
    if total_wgs <= MAX_GRID_DIM_X {
        Dispatch::x(total_wgs)
    } else {
        Dispatch::xy(MAX_GRID_DIM_X, total_wgs.div_ceil(MAX_GRID_DIM_X))
    }
}

/// Computes the workgroup count for `qmv_affine8_kernel` (`L115.A.1`).
///
/// When `workgroup_size_x == 128` and `active_u32_per_row = in_features / 4 <= 64`,
/// each 128-lane workgroup evaluates `ROWS_PER_WORKGROUP = 2` output rows (`64` threads × `2` rows),
/// halving the workgroup count to `out_features.div_ceil(2)`.
#[must_use]
pub const fn qmv_affine8_workgroups_x(
    workgroup_size_x: u32,
    out_features: u32,
    in_features: u32,
) -> u32 {
    const BYTES_PER_WORD_U32: u32 = 4;
    const _: () = assert!(BYTES_PER_WORD_U32 as usize == BYTES_PER_U32);
    let active_u32_per_row = in_features.div_ceil(BYTES_PER_WORD_U32);
    if workgroup_size_x == crate::kernels::qgemm::MULTI_ROW_PACK_WORKGROUP_SIZE
        && active_u32_per_row <= crate::kernels::qgemm::MULTI_ROW_MAX_ACTIVE_WORDS
    {
        out_features.div_ceil(crate::kernels::qgemm::MULTI_ROW_ROWS_PER_WORKGROUP)
    } else {
        out_features
    }
}

/// Computes the 2D-wrapped [`Dispatch`] grid for `qmv_affine8_fast_kernel` (`8` rows/WG on `SG16`
/// `WORKGROUP_SIZE = 64`, `16` rows/WG on `SG32`/`SG64` `WORKGROUP_SIZE = 128`).
#[must_use]
pub const fn qmv_affine8_fast_dispatch(workgroup_size_x: u32, out_features: u32) -> Dispatch {
    let clean_out = out_features & 0x7FFF_FFFF;
    let rows_per_wg = if workgroup_size_x == 64 {
        QMV_AFFINE8_FAST_SG16_ROWS_PER_WG
    } else if workgroup_size_x == 128 {
        QMV_AFFINE8_FAST_SG32_ROWS_PER_WG
    } else {
        1
    };
    let wgs = clean_out.div_ceil(rows_per_wg);
    if wgs <= MAX_GRID_DIM_X {
        Dispatch::new(wgs, 1, 1)
    } else {
        Dispatch::new(MAX_GRID_DIM_X, wgs.div_ceil(MAX_GRID_DIM_X), 1)
    }
}

/// Compiles `qmv_affine8_kernel` with an explicit `workgroup_size` (`L115.A.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader compilation fails.
pub fn compile_qmv_affine8_kernel_with_wg(
    device: &dyn ComputeDevice,
    workgroup_size: u32,
    subgroup: bool,
    with_bias: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::qmv_affine8::Params::builder()
        .scalar(shader::qmv_affine8::Scalar::F32)
        .workgroup_size(workgroup_size)
        .bytes_per_word(4)
        .quant_group_size(64)
        .words_per_group(u32::try_from(AFFINE8_WORDS_PER_GROUP).unwrap_or(16))
        .subgroup(subgroup)
        .with_bias(with_bias)
        .quantize(false)
        .dequant(false)
        .build()
        .template();
    let id = if with_bias {
        ID_QMV_AFFINE8_BIAS
    } else {
        ID_QMV_AFFINE8
    };
    device
        .compile(&KernelSpec {
            id,
            entry_point: QMV_AFFINE8_ENTRY,
            source: gpu_compute::KernelSource::Wgsl {
                source: shader::qmv_affine8::SOURCE,
                template: Some(&tpl),
            },
        })
        .map_err(|e| super::device_error(&e))
}

/// Dispatches `qmv_affine8_kernel` synchronously on `in_x.device` with default `GROUP_SIZE` (`64`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any tensor binding is undersized or [`Error::Compute`] on dispatch failure.
pub fn qmv_affine8_gpu(
    kernel: &dyn ComputeKernel,
    in_x: &GpuTensor,
    (w_q, scales, biases): (&GpuTensor, &GpuTensor, &GpuTensor),
    out_y: &GpuTensor,
    proj_bias: Option<&GpuTensor>,
    (out_features, in_features): (usize, usize),
) -> Result<()> {
    qmv_affine8_gpu_with_group(
        kernel,
        in_x,
        (w_q, scales, biases),
        out_y,
        proj_bias,
        (out_features, in_features),
        GROUP_SIZE,
    )
}

/// Dispatches `qmv_affine8_kernel` synchronously on `in_x.device` with an explicit `group_size`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any tensor binding is undersized or [`Error::Compute`] on dispatch failure.
pub fn qmv_affine8_gpu_with_group(
    kernel: &dyn ComputeKernel,
    in_x: &GpuTensor,
    (w_q, scales, biases): (&GpuTensor, &GpuTensor, &GpuTensor),
    out_y: &GpuTensor,
    proj_bias: Option<&GpuTensor>,
    (out_features, in_features): (usize, usize),
    group_size: usize,
) -> Result<()> {
    if out_features == 0 || in_features == 0 {
        return Ok(());
    }
    if in_x.numel() < in_features || out_y.numel() < out_features {
        return Err(Error::InvalidShape(format!(
            "{ERR_VEC_LEN_MISMATCH}: in_x={} (expected >= {in_features}), out_y={} (expected >= {out_features})",
            in_x.numel(),
            out_y.numel()
        )));
    }

    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(in_features);
    let total_words = out_features
        .checked_mul(words_per_row)
        .ok_or_else(|| Error::InvalidShape("packed word count overflows usize".to_owned()))?;
    let total_groups = out_features
        .checked_mul(groups_per_row)
        .ok_or_else(|| Error::InvalidShape("group count overflows usize".to_owned()))?;

    if w_q.numel() < total_words {
        return Err(Error::InvalidShape(format!(
            "{ERR_WQ_LEN_MISMATCH}: got {}, expected {total_words}",
            w_q.numel()
        )));
    }
    if scales.numel() < total_groups || biases.numel() < total_groups {
        return Err(Error::InvalidShape(format!(
            "{ERR_SCALE_BIAS_LEN_MISMATCH}: scales={}, biases={}, expected {total_groups}",
            scales.numel(),
            biases.numel()
        )));
    }

    let out_features_u32 =
        u32::try_from(out_features).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let in_features_u32 =
        u32::try_from(in_features).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let params = QmvAffine8Params {
        out_features: out_features_u32,
        in_features: in_features_u32,
    };
    let wgs_total = qmv_affine8_workgroups_x(
        kernel.workgroup_size()[0],
        out_features_u32,
        in_features_u32,
    );
    let grid = Dispatch::xy(
        wgs_total.min(MAX_GRID_DIM_X),
        wgs_total.div_ceil(MAX_GRID_DIM_X),
    );

    if let Some(bias) = proj_bias {
        if bias.numel() < out_features {
            return Err(Error::InvalidShape(format!(
                "{ERR_VEC_LEN_MISMATCH}: proj_bias={} (expected >= {out_features})",
                bias.numel()
            )));
        }
        super::dispatch_kernel_sync(
            in_x.device().as_ref(),
            kernel,
            grid,
            &[in_x, w_q, scales, biases, out_y, bias],
            &params,
        )
    } else {
        super::dispatch_kernel_sync(
            in_x.device().as_ref(),
            kernel,
            grid,
            &[in_x, w_q, scales, biases, out_y],
            &params,
        )
    }
}

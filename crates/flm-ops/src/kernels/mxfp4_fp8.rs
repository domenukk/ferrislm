//! `MXFP4` (`WeightScheme::Mxfp4`) and `Fp8E4m3` (`WeightScheme::Fp8E4m3`) GPU compute kernels.
//!
//! Provides host dispatch wrappers and CPU reference bindings for `dequant_mxfp4`, `qmv_mxfp4`,
//! `dequant_fp8_e4m3`, and `qmv_fp8_e4m3` (`docs/design/training_and_quant.md` §3.2).

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result, WeightScheme};
pub use flm_quant::{
    DEFAULT_FP8_BLOCK_SIZE, FP8_E4M3_MAX_FINITE, Fp8E4m3QuantizedMat, MXFP4_GROUP_SIZE,
    Mxfp4QuantizedMat, dequant_fp8_e4m3, dequant_mxfp4, e2m1_to_f32, e8m0_to_f32, f32_to_e2m1,
    f32_to_e8m0_scale, f32_to_fp8_e4m3, fp8_e4m3_to_f32, qmv_fp8_e4m3, qmv_mxfp4,
    quantize_fp8_e4m3, quantize_mxfp4,
};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::tensor::GpuTensor;

/// String kernel identifier for `MXFP4` dequantization.
pub const KERNEL_DEQUANT_MXFP4: &str = "dequant_mxfp4";
/// String kernel identifier for `MXFP4` matrix-vector multiplication (`qmv_mxfp4`).
pub const KERNEL_QMV_MXFP4: &str = "qmv_mxfp4";
/// String kernel identifier for `Fp8E4m3` dequantization.
pub const KERNEL_DEQUANT_FP8_E4M3: &str = "dequant_fp8_e4m3";
/// String kernel identifier for `Fp8E4m3` matrix-vector multiplication (`qmv_fp8_e4m3`).
pub const KERNEL_QMV_FP8_E4M3: &str = "qmv_fp8_e4m3";

/// Kernel identifier for `MXFP4` dequantization.
pub const ID_DEQUANT_MXFP4: KernelId = KernelId::new(KERNEL_DEQUANT_MXFP4);
/// Kernel identifier for `MXFP4` matrix-vector multiplication (`qmv_mxfp4`).
pub const ID_QMV_MXFP4: KernelId = KernelId::new(KERNEL_QMV_MXFP4);
/// Kernel identifier for `Fp8E4m3` dequantization.
pub const ID_DEQUANT_FP8_E4M3: KernelId = KernelId::new(KERNEL_DEQUANT_FP8_E4M3);
/// Kernel identifier for `Fp8E4m3` matrix-vector multiplication (`qmv_fp8_e4m3`).
pub const ID_QMV_FP8_E4M3: KernelId = KernelId::new(KERNEL_QMV_FP8_E4M3);

/// `@workgroup_size` for `qmv_mxfp4_fp8.tmpl.wgsl`.
pub const MXFP4_FP8_WORKGROUP_SIZE: u32 = 64;

/// Push constant parameters for `MXFP4` and `Fp8E4m3` dequantization and QMV kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct Mxfp4Fp8Params {
    /// Input feature dimension (`in_features`).
    pub in_dim: u32,
    /// Output feature dimension (`out_features`).
    pub out_dim: u32,
    /// Quantization group/block size (`32` for `Mxfp4`, `block_size` for `Fp8E4m3`).
    pub group_size: u32,
    /// Padding word for 16-byte alignment.
    pub pad: u32,
}

/// Compiles `qmv_mxfp4_kernel` (`qmv_mxfp4_fp8.tmpl.wgsl`, `IS_FP8 = false, DEQUANT = false`).
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if shader compilation fails.
pub fn compile_qmv_mxfp4_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let tpl = crate::shader::qmv_mxfp4_fp8::Params::builder()
        .workgroup_size(MXFP4_FP8_WORKGROUP_SIZE)
        .is_fp8(false)
        .dequant(false)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_QMV_MXFP4,
        "qmv_mxfp4_kernel",
        Some(&tpl),
        None,
    );
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Dispatch `dequant_mxfp4_kernel` on GPU.
///
/// # Errors
/// Returns [`Error::Compute`] if dimensions overflow `u32` or kernel dispatch fails.
pub fn dequant_mxfp4_gpu(
    kernel: &dyn ComputeKernel,
    w_q: &GpuTensor,
    scales_e8m0_words: &GpuTensor,
    out: &GpuTensor,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    let in_u32 = u32::try_from(in_features)
        .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?;
    let out_u32 = u32::try_from(out_features)
        .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?;
    let total_elems = out_u32.saturating_mul(in_u32);
    let params = Mxfp4Fp8Params {
        in_dim: in_u32,
        out_dim: out_u32,
        group_size: 32,
        pad: 0,
    };
    let grid = Dispatch::linear(total_elems.div_ceil(MXFP4_FP8_WORKGROUP_SIZE));
    crate::kernels::dispatch_kernel_sync(
        w_q.device().as_ref(),
        kernel,
        grid,
        &[w_q, scales_e8m0_words, out],
        &params,
    )
}

/// Dispatch `qmv_mxfp4_kernel` on GPU (`y = W * x` for `WeightScheme::Mxfp4`).
///
/// # Errors
/// Returns [`Error::Compute`] if dimensions overflow `u32` or kernel dispatch fails.
pub fn qmv_mxfp4_gpu(
    kernel: &dyn ComputeKernel,
    w_q: &GpuTensor,
    scales_e8m0_words: &GpuTensor,
    x: &GpuTensor,
    out_y: &GpuTensor,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    let in_u32 = u32::try_from(in_features)
        .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?;
    let out_u32 = u32::try_from(out_features)
        .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?;
    let params = Mxfp4Fp8Params {
        in_dim: in_u32,
        out_dim: out_u32,
        group_size: 32,
        pad: 0,
    };
    let grid = Dispatch::linear(out_u32);
    crate::kernels::dispatch_kernel_sync(
        w_q.device().as_ref(),
        kernel,
        grid,
        &[w_q, scales_e8m0_words, x, out_y],
        &params,
    )
}

/// Dispatch `dequant_fp8_e4m3_kernel` on GPU.
///
/// # Errors
/// Returns [`Error::Compute`] if dimensions overflow `u32` or kernel dispatch fails.
pub fn dequant_fp8_e4m3_gpu(
    kernel: &dyn ComputeKernel,
    w_q: &GpuTensor,
    scales: &GpuTensor,
    out: &GpuTensor,
    out_features: usize,
    in_features: usize,
    block_size: usize,
) -> Result<()> {
    let in_u32 = u32::try_from(in_features)
        .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?;
    let out_u32 = u32::try_from(out_features)
        .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?;
    let group_u32 = u32::try_from(block_size)
        .map_err(|e| Error::Compute(format!("block_size overflow: {e}")))?;
    let total_elems = out_u32.saturating_mul(in_u32);
    let params = Mxfp4Fp8Params {
        in_dim: in_u32,
        out_dim: out_u32,
        group_size: group_u32,
        pad: 0,
    };
    let grid = Dispatch::linear(total_elems.div_ceil(MXFP4_FP8_WORKGROUP_SIZE));
    crate::kernels::dispatch_kernel_sync(
        w_q.device().as_ref(),
        kernel,
        grid,
        &[w_q, scales, out],
        &params,
    )
}

/// Dispatch `qmv_fp8_e4m3_kernel` on GPU (`y = W * x` for `WeightScheme::Fp8E4m3`).
///
/// # Errors
/// Returns [`Error::Compute`] if dimensions overflow `u32` or kernel dispatch fails.
pub fn qmv_fp8_e4m3_gpu(
    kernel: &dyn ComputeKernel,
    w_q: &GpuTensor,
    scales: &GpuTensor,
    x: &GpuTensor,
    out_y: &GpuTensor,
    (out_features, in_features, block_size): (usize, usize, usize),
) -> Result<()> {
    let in_u32 = u32::try_from(in_features)
        .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?;
    let out_u32 = u32::try_from(out_features)
        .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?;
    let group_u32 = u32::try_from(block_size)
        .map_err(|e| Error::Compute(format!("block_size overflow: {e}")))?;
    let params = Mxfp4Fp8Params {
        in_dim: in_u32,
        out_dim: out_u32,
        group_size: group_u32,
        pad: 0,
    };
    let grid = Dispatch::linear(out_u32);
    crate::kernels::dispatch_kernel_sync(
        w_q.device().as_ref(),
        kernel,
        grid,
        &[w_q, scales, x, out_y],
        &params,
    )
}

/// Resolve the required GPU compute kernel IDs (`[qmv, dequant]`) for a [`WeightScheme`].
#[must_use]
pub const fn required_kernels_for_scheme(scheme: WeightScheme) -> &'static [&'static str] {
    match scheme {
        WeightScheme::Plain => &[],
        WeightScheme::Affine4 { .. } | WeightScheme::Gptq4 { .. } | WeightScheme::Awq4 { .. } => {
            &["qmv_4bit"]
        }
        WeightScheme::Affine8 { .. } => &["qmv_affine8", "dequant_affine8"],
        WeightScheme::Mxfp4 => &["qmv_mxfp4", "dequant_mxfp4"],
        WeightScheme::Fp8E4m3 { .. } => &["qmv_fp8_e4m3", "dequant_fp8_e4m3"],
        WeightScheme::Q4K => &["qmv_q4_k", "dequant_q4_k"],
        WeightScheme::Iq4Nl => &["qmv_iq4_nl", "dequant_iq4_nl"],
        WeightScheme::Q6K => &["qmv_q6_k", "dequant_q6_k"],
        WeightScheme::Q5K => &["qmv_q5_k", "dequant_q5_k"],
        WeightScheme::Q3K => &["qmv_q3_k", "dequant_q3_k"],
        WeightScheme::Q2K => &["qmv_q2_k", "dequant_q2_k"],
        WeightScheme::Iq4Xs => &["qmv_iq4_xs", "dequant_iq4_xs"],
    }
}

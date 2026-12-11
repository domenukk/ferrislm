//! 4-bit affine weight quantization kernel (`quantize_affine4`) and CPU reference wrapper.
//!
//! Pairs `crates/flm-ops/shaders/quantize.tmpl.wgsl` with the canonical CPU reference in
//! [`flm_quant::quantize`] (`docs/design/training_and_quant.md` §3.1, Track L74.A.2).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result};
use flm_quant::{
    Estimator, GROUP_SIZE, NIBBLES_PER_U32, QuantizedAffine4, WORDS_PER_GROUP, num_groups,
    packed_row_words, quantize_affine4, quantize_affine4_into,
};
use gpu_compute::{
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
};

use crate::{shader, tensor::GpuTensor};

/// Kernel identifier for 4-bit affine quantization (`quantize_affine4`).
pub const ID_QUANTIZE_AFFINE4: KernelId = KernelId::new("quantize_affine4");

/// Shader entry point for `quantize.tmpl.wgsl`.
pub const QUANTIZE_AFFINE4_ENTRY: &str = "quantize_affine4_kernel";

/// `@workgroup_size` of `quantize.tmpl.wgsl`: 64 threads per workgroup, one thread per quantization group.
pub const QUANTIZE_WORKGROUP_SIZE: u32 = 64;

const ERR_INPUT_LEN_MISMATCH: &str =
    "input weight buffer length smaller than out_features * in_features";
const ERR_WQ_LEN_MISMATCH: &str = "output w_q buffer length smaller than required packed words";
const ERR_SCALE_BIAS_LEN_MISMATCH: &str =
    "output scale or bias buffer length smaller than total quantization groups";
const ERR_DTYPE_UNSUPPORTED: &str = "quantize_affine4 supports only F32 and F16 scale/bias dtypes";

/// Push-constant parameters for `quantize_affine4_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct QuantizeParams {
    /// Number of rows (`out_features`).
    pub out_features: u32,
    /// Number of columns (`in_features`).
    pub in_features: u32,
    /// Estimator discriminant (`0 = RoundToNearest`, `1 = MseSearch`).
    pub estimator: u32,
    /// Total quantization groups (`out_features * groups_per_row`).
    pub total_groups: u32,
}

/// Canonical CPU reference for `quantize_affine4`, delegating to [`flm_quant::quantize_affine4`].
///
/// # Errors
/// Returns [`Error::Quant`] if `input` is undersized or dimensions are invalid.
pub fn quantize_affine4_cpu(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    estimator: Estimator,
) -> Result<QuantizedAffine4> {
    quantize_affine4(input, out_features, in_features, GROUP_SIZE, estimator)
}

/// Canonical in-place CPU reference for `quantize_affine4`.
///
/// # Errors
/// Returns [`Error::Quant`] if any slice is undersized.
pub fn quantize_affine4_into_cpu(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    estimator: Estimator,
    out_w_q: &mut [u32],
    out_scales: &mut [f32],
    out_biases: &mut [f32],
) -> Result<()> {
    quantize_affine4_into(
        input,
        flm_quant::QuantizedShape::new(out_features, in_features, GROUP_SIZE),
        estimator,
        out_w_q,
        out_scales,
        out_biases,
    )
}

/// Compiles the `quantize_affine4` pipeline for `device` and `scale_dtype` (`F32` or `F16`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported dtypes or [`Error::Compute`] if shader compilation fails.
pub fn compile_quantize_affine4_kernel(
    device: &dyn ComputeDevice,
    scale_dtype: DType,
) -> Result<Arc<dyn ComputeKernel>> {
    let scalar = match scale_dtype {
        DType::F32 => shader::Scalar::F32,
        DType::F16 => shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "{ERR_DTYPE_UNSUPPORTED}: {other}"
            )));
        }
    };
    let quant_group_u32 =
        u32::try_from(GROUP_SIZE).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let words_per_group_u32 =
        u32::try_from(WORDS_PER_GROUP).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let nibbles_per_word_u32 =
        u32::try_from(NIBBLES_PER_U32).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let tpl = shader::quantize::Params::builder()
        .scalar(scalar)
        .workgroup_size(QUANTIZE_WORKGROUP_SIZE)
        .quant_group_size(quant_group_u32)
        .words_per_group(words_per_group_u32)
        .nibbles_per_word(nibbles_per_word_u32)
        .build()
        .template();

    let spec = KernelSpec::new(ID_QUANTIZE_AFFINE4, "")
        .with_entry_point(QUANTIZE_AFFINE4_ENTRY)
        .with_template(&tpl);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Dispatches `quantize_affine4_kernel` synchronously on `in_weights.device`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any tensor binding is undersized or [`Error::Compute`] on dispatch failure.
pub fn quantize_affine4_gpu(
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
    let words_per_row = packed_row_words(in_features);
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

    let params = QuantizeParams {
        out_features: out_features_u32,
        in_features: in_features_u32,
        estimator: estimator.as_u32(),
        total_groups: total_groups_u32,
    };

    let grid = Dispatch::linear(total_groups_u32.div_ceil(QUANTIZE_WORKGROUP_SIZE));
    super::dispatch_kernel_sync(
        in_weights.device().as_ref(),
        kernel,
        grid,
        &[in_weights, out_w_q, out_scales, out_biases],
        &params,
    )
}

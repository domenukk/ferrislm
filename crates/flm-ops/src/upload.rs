//! Data upload utilities from host memory to GPU tensors with on-the-fly dtype conversion.

use std::sync::Arc;

use flm_common::{Result, Shape};
use gpu_compute::ComputeDevice;

use crate::tensor::GpuTensor;

/// Upload a slice of `f32` elements into a new [`GpuTensor`].
///
/// # Errors
///
/// Returns an error if buffer allocation or memory upload fails.
pub fn upload_f32(
    context: Arc<dyn ComputeDevice>,
    shape: Shape,
    data: &[f32],
) -> Result<GpuTensor> {
    GpuTensor::from_f32(context, shape, data)
}

/// Upload a slice of `u32` elements into a new [`GpuTensor`].
///
/// # Errors
///
/// Returns an error if buffer allocation or memory upload fails.
pub fn upload_u32(
    context: Arc<dyn ComputeDevice>,
    shape: Shape,
    data: &[u32],
) -> Result<GpuTensor> {
    GpuTensor::from_u32(context, shape, data)
}

/// Upload a slice of `bf16` elements into a new `f32` [`GpuTensor`] by converting on the host.
///
/// # Errors
///
/// Returns an error if buffer allocation or memory upload fails.
pub fn upload_bf16_as_f32(
    context: Arc<dyn ComputeDevice>,
    shape: Shape,
    bf16_data: &[half::bf16],
) -> Result<GpuTensor> {
    let f32_data: Vec<f32> = bf16_data.iter().map(|x| x.to_f32()).collect();
    GpuTensor::from_f32(context, shape, &f32_data)
}

/// Upload a slice of `f16` elements into a new `f32` [`GpuTensor`] by converting on the host.
///
/// # Errors
///
/// Returns an error if buffer allocation or memory upload fails.
pub fn upload_f16_as_f32(
    context: Arc<dyn ComputeDevice>,
    shape: Shape,
    f16_data: &[half::f16],
) -> Result<GpuTensor> {
    let f32_data: Vec<f32> = f16_data.iter().map(|x| x.to_f32()).collect();
    GpuTensor::from_f32(context, shape, &f32_data)
}

/// Upload a slice of `f16` elements directly into a new `F16` [`GpuTensor`].
///
/// # Errors
///
/// Returns an error if buffer allocation or memory upload fails.
#[cfg(feature = "f16")]
pub fn upload_f16(
    context: Arc<dyn ComputeDevice>,
    shape: Shape,
    f16_data: &[half::f16],
) -> Result<GpuTensor> {
    GpuTensor::from_f16(context, shape, f16_data)
}

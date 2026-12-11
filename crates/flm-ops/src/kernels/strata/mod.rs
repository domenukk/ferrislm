//! Vulkan / WebGPU (`gpu-compute`) compute kernels for `strata` Latent Sparse MoE packs
//! (`strata_bf16_gemv` and `strata_nvfp4_gemv`, complementing `qmv_kquant` for `Q8_0`, `Q4_0`,
//! `Q3_K`, and `IQ4_NL`, `L189.A`).
//!
//! Workgroup size (`64`) and binding count (`3` storage buffers + 16 B push constants) stay within
//! portable limits across `SG16` Mali-G710 (Android), `SG32` RADV Radeon PRO W6400 (Linux),
//! Lavapipe, Apple Metal, and `wasm32` WebGPU.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use flm_quant::strata::{BLOCK_NVFP4_BYTES, BLOCK_NVFP4_ELEMS};
use gpu_compute::{
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
};

use crate::{shader, tensor::GpuTensor};

/// Entry point of `strata_bf16_gemv.tmpl.wgsl`.
pub const STRATA_BF16_GEMV_ENTRY: &str = "strata_bf16_gemv_kernel";
/// Entry point of `strata_nvfp4_gemv.tmpl.wgsl`.
pub const STRATA_NVFP4_GEMV_ENTRY: &str = "strata_nvfp4_gemv_kernel";
/// Portable workgroup size for Strata GEMV shaders (`64`).
pub const STRATA_GEMV_WORKGROUP_SIZE: u32 = 64;
/// Kernel identifier for `strata_bf16_gemv_kernel`.
pub const ID_STRATA_BF16_GEMV: KernelId = KernelId::new("strata_bf16_gemv");
/// Kernel identifier for `strata_nvfp4_gemv_kernel`.
pub const ID_STRATA_NVFP4_GEMV: KernelId = KernelId::new("strata_nvfp4_gemv");

/// Maximum workgroup count along grid `x` before wrapping into grid `y` (`65535`).
const MAX_GRID_DIM_X: u32 = 65_535;
/// Bytes per `u32` word (`4`).
const BYTES_PER_U32: usize = 4;
/// `BF16` elements packed per `u32` word (`2`).
const BF16_PER_U32: usize = 2;

/// Push constants for `strata_bf16_gemv_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct StrataBf16GemvParams {
    /// Number of output features (`N`).
    pub out_features: u32,
    /// Number of input features (`K`, must be even).
    pub in_features: u32,
    /// Number of token rows in the batch (`M >= 1`).
    pub batch_size: u32,
    /// Scalar multiplier applied to every output element (e.g. `1.0` or `1.0 / hc`).
    pub scale: f32,
}

/// Push constants for `strata_nvfp4_gemv_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct StrataNvfp4GemvParams {
    /// Number of output features (`N`).
    pub out_features: u32,
    /// Number of input features (`K`, multiple of `64`).
    pub in_features: u32,
    /// Number of token rows in the batch (`M >= 1`).
    pub batch_size: u32,
    /// Per-expert / per-matrix global scale multiplier (e.g. `tail.s_gate`, `tail.s_up`, `tail.s_down`).
    pub global_scale: f32,
}

/// Pack little-endian raw bytes (`BF16` or `NVFP4`, length multiple of 4) into `u32` words.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `bytes.len()` is not a multiple of `4`.
pub fn strata_pack_le_u32_words(bytes: &[u8]) -> Result<Vec<u32>> {
    let (chunks, rem) = bytes.as_chunks::<BYTES_PER_U32>();
    if !rem.is_empty() {
        return Err(Error::InvalidShape(format!(
            "strata weight buffer length {} is not 4-byte aligned",
            bytes.len()
        )));
    }
    Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

fn grid_for_rows_and_batch(out_features: u32, batch_size: u32) -> [u32; 3] {
    let gx = out_features.min(MAX_GRID_DIM_X);
    let gy = out_features.div_ceil(MAX_GRID_DIM_X);
    [gx, gy, batch_size]
}

/// Compile `strata_bf16_gemv_kernel` on `device`.
///
/// # Errors
/// Returns [`Error::Compute`] if shader compilation fails.
pub fn compile_strata_bf16_gemv_kernel(
    device: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    let subgroup =
        device.caps().subgroup.supports_basic && device.caps().subgroup.supports_arithmetic;
    let tpl = shader::strata_bf16_gemv::Params::builder()
        .scalar(shader::Scalar::F32)
        .workgroup_size(STRATA_GEMV_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .template();
    let spec = KernelSpec::new(ID_STRATA_BF16_GEMV, "")
        .with_entry_point(STRATA_BF16_GEMV_ENTRY)
        .with_template(&tpl);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Compile `strata_nvfp4_gemv_kernel` on `device`.
///
/// # Errors
/// Returns [`Error::Compute`] if shader compilation fails.
pub fn compile_strata_nvfp4_gemv_kernel(
    device: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    let subgroup =
        device.caps().subgroup.supports_basic && device.caps().subgroup.supports_arithmetic;
    let tpl = shader::strata_nvfp4_gemv::Params::builder()
        .scalar(shader::Scalar::F32)
        .workgroup_size(STRATA_GEMV_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .template();
    let spec = KernelSpec::new(ID_STRATA_NVFP4_GEMV, "")
        .with_entry_point(STRATA_NVFP4_GEMV_ENTRY)
        .with_template(&tpl);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

fn checked_strata_bytes(count: usize, label: &str) -> Result<u64> {
    let bytes = count
        .checked_mul(BYTES_PER_U32)
        .ok_or_else(|| Error::InvalidShape(format!("strata_bf16 {label} byte count overflow")))?;
    u64::try_from(bytes)
        .map_err(|err| Error::InvalidShape(format!("strata_bf16 {label} overflows u64: {err}")))
}

/// Record batched `BF16 × F32 -> F32` GEMV onto `stream` (`out = scale * (x @ W^T)`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension/buffer mismatch or [`Error::Compute`] on record error.
pub fn record_strata_bf16_gemv_bindings(
    stream: &mut gpu_compute::CommandStream,
    kernel: &dyn ComputeKernel,
    (x, w_bf16, out): (
        &dyn gpu_compute::Binding,
        &dyn gpu_compute::Binding,
        &dyn gpu_compute::Binding,
    ),
    (batch_size, out_features, in_features): (usize, usize, usize),
    scale: f32,
) -> Result<()> {
    if batch_size == 0
        || out_features == 0
        || in_features == 0
        || !in_features.is_multiple_of(BF16_PER_U32)
    {
        return Err(Error::InvalidShape(format!(
            "record_strata_bf16_gemv_bindings invalid shape ({batch_size}, {out_features}, {in_features})"
        )));
    }
    let w_words = out_features
        .checked_mul(in_features.div_euclid(BF16_PER_U32))
        .ok_or_else(|| Error::InvalidShape("strata_bf16 w_bf16 word count overflow".to_owned()))?;
    let x_elems = batch_size
        .checked_mul(in_features)
        .ok_or_else(|| Error::InvalidShape("strata_bf16 x element count overflow".to_owned()))?;
    let y_elems = batch_size
        .checked_mul(out_features)
        .ok_or_else(|| Error::InvalidShape("strata_bf16 out element count overflow".to_owned()))?;
    let weight_bytes = checked_strata_bytes(w_words, "w_bf16")?;
    let input_bytes = checked_strata_bytes(x_elems, "x")?;
    let output_bytes = checked_strata_bytes(y_elems, "out")?;
    if w_bf16.size_bytes() < weight_bytes
        || x.size_bytes() < input_bytes
        || out.size_bytes() < output_bytes
    {
        return Err(Error::InvalidShape(format!(
            "record_strata_bf16_gemv_bindings undersized: w={}/{weight_bytes}, x={}/{input_bytes}, y={}/{output_bytes}",
            w_bf16.size_bytes(),
            x.size_bytes(),
            out.size_bytes()
        )));
    }
    let m_u32 = u32::try_from(batch_size)
        .map_err(|err| Error::InvalidShape(format!("batch_size overflows u32: {err}")))?;
    let n_u32 = u32::try_from(out_features)
        .map_err(|err| Error::InvalidShape(format!("out_features overflows u32: {err}")))?;
    let k_u32 = u32::try_from(in_features)
        .map_err(|err| Error::InvalidShape(format!("in_features overflows u32: {err}")))?;
    let params = StrataBf16GemvParams {
        out_features: n_u32,
        in_features: k_u32,
        batch_size: m_u32,
        scale,
    };
    let [gx, gy, gz] = grid_for_rows_and_batch(n_u32, m_u32);
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::new(gx, gy, gz),
            &[x, w_bf16, out],
            &params,
        )
        .map_err(|err| super::device_error(&err))
}

/// Execute batched `BF16 × F32 -> F32` GEMV on GPU (`out = scale * (x @ W^T)`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension/buffer mismatch or [`Error::Compute`] on GPU error.
pub fn strata_bf16_gemv_gpu(
    device: &dyn ComputeDevice,
    kernel: &Arc<dyn ComputeKernel>,
    x: &GpuTensor,
    w_bf16: &GpuTensor,
    out: &GpuTensor,
    (batch_size, out_features, in_features): (usize, usize, usize),
    scale: f32,
) -> Result<()> {
    if batch_size == 0
        || out_features == 0
        || in_features == 0
        || !in_features.is_multiple_of(BF16_PER_U32)
    {
        return Err(Error::InvalidShape(format!(
            "strata_bf16_gemv_gpu invalid shape ({batch_size}, {out_features}, {in_features})"
        )));
    }
    let need_w = out_features.saturating_mul(in_features.div_euclid(BF16_PER_U32));
    let need_x = batch_size.saturating_mul(in_features);
    let need_y = batch_size.saturating_mul(out_features);
    if w_bf16.numel() < need_w || x.numel() < need_x || out.numel() < need_y {
        return Err(Error::InvalidShape(format!(
            "strata_bf16_gemv_gpu buffer undersized: w={}/{need_w}, x={}/{need_x}, y={}/{need_y}",
            w_bf16.numel(),
            x.numel(),
            out.numel()
        )));
    }
    let m_u32 = u32::try_from(batch_size)
        .map_err(|_e| Error::InvalidShape("batch_size overflows u32".to_owned()))?;
    let n_u32 = u32::try_from(out_features)
        .map_err(|_e| Error::InvalidShape("out_features overflows u32".to_owned()))?;
    let k_u32 = u32::try_from(in_features)
        .map_err(|_e| Error::InvalidShape("in_features overflows u32".to_owned()))?;
    let params = StrataBf16GemvParams {
        out_features: n_u32,
        in_features: k_u32,
        batch_size: m_u32,
        scale,
    };
    let [gx, gy, gz] = grid_for_rows_and_batch(n_u32, m_u32);
    let bindings: [&dyn gpu_compute::Binding; 3] = [x, w_bf16, out];
    super::dispatch_kernel_sync(
        device,
        kernel.as_ref(),
        Dispatch::new(gx, gy, gz),
        &bindings,
        &params,
    )
}

/// Execute batched `NVFP4 × F32 -> F32` GEMV on GPU (`out = global_scale * (x @ W^T)`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension/buffer mismatch or [`Error::Compute`] on GPU error.
pub fn strata_nvfp4_gemv_gpu(
    device: &dyn ComputeDevice,
    kernel: &Arc<dyn ComputeKernel>,
    x: &GpuTensor,
    w_nvfp4: &GpuTensor,
    out: &GpuTensor,
    (batch_size, out_features, in_features): (usize, usize, usize),
    global_scale: f32,
) -> Result<()> {
    if batch_size == 0
        || out_features == 0
        || in_features == 0
        || !in_features.is_multiple_of(BLOCK_NVFP4_ELEMS)
    {
        return Err(Error::InvalidShape(format!(
            "strata_nvfp4_gemv_gpu invalid shape ({batch_size}, {out_features}, {in_features})"
        )));
    }
    let words_per_block = BLOCK_NVFP4_BYTES.div_euclid(BYTES_PER_U32);
    let need_w = out_features
        .saturating_mul(in_features.div_euclid(BLOCK_NVFP4_ELEMS))
        .saturating_mul(words_per_block);
    let need_x = batch_size.saturating_mul(in_features);
    let need_y = batch_size.saturating_mul(out_features);
    if w_nvfp4.numel() < need_w || x.numel() < need_x || out.numel() < need_y {
        return Err(Error::InvalidShape(format!(
            "strata_nvfp4_gemv_gpu buffer undersized: w={}/{need_w}, x={}/{need_x}, y={}/{need_y}",
            w_nvfp4.numel(),
            x.numel(),
            out.numel()
        )));
    }
    let m_u32 = u32::try_from(batch_size)
        .map_err(|_e| Error::InvalidShape("batch_size overflows u32".to_owned()))?;
    let n_u32 = u32::try_from(out_features)
        .map_err(|_e| Error::InvalidShape("out_features overflows u32".to_owned()))?;
    let k_u32 = u32::try_from(in_features)
        .map_err(|_e| Error::InvalidShape("in_features overflows u32".to_owned()))?;
    let params = StrataNvfp4GemvParams {
        out_features: n_u32,
        in_features: k_u32,
        batch_size: m_u32,
        global_scale,
    };
    let [gx, gy, gz] = grid_for_rows_and_batch(n_u32, m_u32);
    let bindings: [&dyn gpu_compute::Binding; 3] = [x, w_nvfp4, out];
    super::dispatch_kernel_sync(
        device,
        kernel.as_ref(),
        Dispatch::new(gx, gy, gz),
        &bindings,
        &params,
    )
}

//! GPU kernels and CPU references for `PrismML` `Ternary-Bonsai` and Sylvester FWHT (`Track L207.C`).
//!
//! Covers `Q2_0`, `PQ2_0`, `PTQ1_0`, `Q1_0`, and normalized Hadamard rotation (`block_size = 64..=1024`).
//!
//! Pairs `crates/flm-ops/shaders/hadamard_rotate.tmpl.wgsl` (reusing `include/wht_core.tmpl.wgsl`)
//! and `crates/flm-ops/shaders/bonsai_q2_0.tmpl.wgsl` (reusing `include/wg_reduce.tmpl.wgsl`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use flm_quant::{
    GgufTensorType,
    bonsai_ternary::{
        dequant_pq2_0_row, dequant_ptq1_0_row, dequant_q1_0_row, dequant_q2_0_row, qmv_bonsai_f32,
    },
    hadamard_prism::{
        PrismRotationDirection, prism_inv_sqrt_block, prism_rotate_matrix_rows,
        validate_prism_block_size,
    },
};
use gpu_compute::{
    Binding, ComputeDevice, ComputeKernel, Dispatch, kernel::KernelId, layout::ShaderType,
};

use crate::{
    embedded_spirv::resolve_kernel_spec,
    kernels::{device_error, dispatch_kernel_sync},
    shader,
};

/// Kernel identifier for `hadamard_rotate.tmpl.wgsl`.
pub const ID_HADAMARD_ROTATE: KernelId = KernelId::new("hadamard_rotate");
/// WGSL entry point for [`ID_HADAMARD_ROTATE`].
pub const HADAMARD_ROTATE_ENTRY: &str = "hadamard_rotate_kernel";

/// Kernel identifier for `bonsai_q2_0.tmpl.wgsl` QMV (`Q2_0`, `PQ2_0`, `PTQ1_0`, `Q1_0`).
pub const ID_BONSAI_QMV: KernelId = KernelId::new("bonsai_qmv");
/// WGSL entry point for [`ID_BONSAI_QMV`].
pub const BONSAI_QMV_ENTRY: &str = "bonsai_qmv_kernel";

/// Kernel identifier for `bonsai_q2_0.tmpl.wgsl` dequantization.
pub const ID_BONSAI_DEQUANT: KernelId = KernelId::new("bonsai_dequant");
/// WGSL entry point for [`ID_BONSAI_DEQUANT`].
pub const BONSAI_DEQUANT_ENTRY: &str = "bonsai_dequant_kernel";

/// Default workgroup size for [`ID_BONSAI_QMV`] and [`ID_BONSAI_DEQUANT`] (`64`).
pub const BONSAI_WORKGROUP_SIZE: u32 = 64;
/// Minimum hardware subgroup width required for subgroup paths (`16`).
pub const BONSAI_MIN_SUBGROUP_SIZE: u32 = 16;

const WHT_INNER_64: u32 = 64;
const WHT_INNER_128: u32 = 128;
const PUSH_PARAMS_16B: usize = 16;
const BYTES_PER_U32: usize = 4;

/// Format selector for `bonsai_q2_0.tmpl.wgsl` (`FORMAT` template parameter).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BonsaiKernelFormat {
    /// Mainline `llama.cpp` group-64 `Q2_0` (`42`, `18 B / 64 elems`).
    Q2_0 = 0,
    /// `PrismML` group-128 `PQ2_0` (`142`, `34 B / 128 elems`).
    Pq2_0 = 1,
    /// `PrismML` 1.75 bpw base-3 `PTQ1_0` (`143`, `28 B / 128 elems`).
    Ptq1_0 = 2,
    /// `PrismML` 1-bit sign `Q1_0` (`41`, `18 B / 128 elems`).
    Q1_0 = 3,
}

impl BonsaiKernelFormat {
    /// Converts a [`GgufTensorType`] into a [`BonsaiKernelFormat`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] for unsupported tensor types.
    pub fn from_gguf_type(dtype: GgufTensorType) -> Result<Self> {
        match dtype {
            GgufTensorType::Q2_0 => Ok(Self::Q2_0),
            GgufTensorType::Pq2_0 => Ok(Self::Pq2_0),
            GgufTensorType::Ptq1_0 => Ok(Self::Ptq1_0),
            GgufTensorType::Q1_0 => Ok(Self::Q1_0),
            other => Err(Error::InvalidArgument(format!(
                "BonsaiKernelFormat does not support GgufTensorType::{other:?}"
            ))),
        }
    }

    /// Maps back to the canonical [`GgufTensorType`].
    #[must_use]
    pub const fn to_gguf_type(self) -> GgufTensorType {
        match self {
            Self::Q2_0 => GgufTensorType::Q2_0,
            Self::Pq2_0 => GgufTensorType::Pq2_0,
            Self::Ptq1_0 => GgufTensorType::Ptq1_0,
            Self::Q1_0 => GgufTensorType::Q1_0,
        }
    }

    /// Raw template `FORMAT` discriminant (`0..=3`).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// 16-byte WebGPU-aligned push constants for [`ID_HADAMARD_ROTATE`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct HadamardRotateParams {
    /// Number of rows in `in_x` / `out_y`.
    pub num_rows: u32,
    /// Elements per row (must be a multiple of `block_size`).
    pub row_dim: u32,
    /// Number of `block_size`-element tiles per row (`row_dim / block_size`).
    pub blocks_per_row: u32,
    /// Normalization factor `1.0 / sqrt(block_size)`.
    pub inv_sqrt_block: f32,
}

const _: () = assert!(size_of::<HadamardRotateParams>() == PUSH_PARAMS_16B);

/// 16-byte WebGPU-aligned push constants for [`ID_BONSAI_QMV`] and [`ID_BONSAI_DEQUANT`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct BonsaiQmvParams {
    /// Input feature width (`in_features`, divisible by block elems).
    pub in_dim: u32,
    /// Output feature rows (`out_features`).
    pub out_dim: u32,
    /// Exact byte stride of one weight row (`blocks_per_row * block_bytes`).
    pub row_bytes: u32,
    /// 16-byte alignment padding (`0`).
    pub reserved: u32,
}

const _: () = assert!(size_of::<BonsaiQmvParams>() == PUSH_PARAMS_16B);

/// Specialization descriptor for [`compile_hadamard_rotate_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HadamardRotateSpec {
    /// Sylvester Walsh-Hadamard block size (`64`, `128`, `256`, `512`, or `1024`).
    pub block_size: usize,
    /// Whether an explicit `±1.0` sign vector buffer is bound at binding `1`.
    pub has_signs: bool,
    /// Forward (`(H/sqrt(B)) * (signs * x)`) vs inverse (`signs * ((H/sqrt(B)) * x)`).
    pub direction: PrismRotationDirection,
}

fn decompose_gpu_hadamard_block(block_size: usize) -> Result<(u32, u32)> {
    validate_prism_block_size(block_size)?;
    match block_size {
        64 => Ok((WHT_INNER_64, 1)),
        128 => Ok((WHT_INNER_128, 1)),
        256 => Ok((WHT_INNER_128, 2)),
        512 => Ok((WHT_INNER_128, 4)),
        1024 => Ok((WHT_INNER_128, 8)),
        other => Err(Error::InvalidArgument(format!(
            "GPU hadamard_rotate supports block_size in {{64, 128, 256, 512, 1024}}, got {other}"
        ))),
    }
}

fn device_supports_bonsai_subgroups(device: &dyn ComputeDevice) -> bool {
    let caps = device.caps();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() >= BONSAI_MIN_SUBGROUP_SIZE
}

/// Packs raw GGUF weight bytes into little-endian `u32` words (zero-padded to a 4-byte boundary)
/// for upload into `array<u32>` storage buffers consumed by `bonsai_q2_0.tmpl.wgsl`.
#[must_use]
pub fn pack_bonsai_weight_bytes_to_u32(raw: &[u8]) -> Vec<u32> {
    let word_count = raw.len().div_ceil(BYTES_PER_U32).max(1);
    let mut words = vec![0u32; word_count];
    for (idx, chunk) in raw.chunks(BYTES_PER_U32).enumerate() {
        let mut buf = [0u8; BYTES_PER_U32];
        if let Some(dst) = buf.get_mut(..chunk.len()) {
            dst.copy_from_slice(chunk);
        }
        if let Some(slot) = words.get_mut(idx) {
            *slot = u32::from_le_bytes(buf);
        }
    }
    words
}

/// Compiles [`ID_HADAMARD_ROTATE`] specialized for `spec` and device subgroup capabilities.
///
/// # Errors
/// Returns [`Error::InvalidArgument`], [`Error::Compute`], or [`Error::DeviceLost`] on failure.
pub fn compile_hadamard_rotate_kernel(
    device: &dyn ComputeDevice,
    spec: HadamardRotateSpec,
) -> Result<Arc<dyn ComputeKernel>> {
    let (wht_block, chunks) = decompose_gpu_hadamard_block(spec.block_size)?;
    let subgroup = device_supports_bonsai_subgroups(device);
    let inverse = spec.direction == PrismRotationDirection::InverseOutput;
    let tpl = shader::hadamard_rotate::Params::builder()
        .wht_block(wht_block)
        .chunks(chunks)
        .subgroup(subgroup)
        .has_signs(spec.has_signs)
        .inverse(inverse)
        .build()
        .template();
    let kernel_spec = resolve_kernel_spec(
        device,
        ID_HADAMARD_ROTATE,
        HADAMARD_ROTATE_ENTRY,
        Some(&tpl),
        None,
    );
    device
        .compile(&kernel_spec)
        .map_err(|err| device_error(&err))
}

/// Compiles [`ID_BONSAI_QMV`] specialized for `format` and device subgroup capabilities.
///
/// # Errors
/// Returns [`Error::Compute`] or [`Error::DeviceLost`] on compilation failure.
pub fn compile_bonsai_qmv_kernel(
    device: &dyn ComputeDevice,
    format: BonsaiKernelFormat,
) -> Result<Arc<dyn ComputeKernel>> {
    let subgroup = device_supports_bonsai_subgroups(device);
    let tpl = shader::bonsai_q2_0::Params::builder()
        .workgroup_size(BONSAI_WORKGROUP_SIZE)
        .format(format.as_u32())
        .subgroup(subgroup)
        .dequant(false)
        .build()
        .template();
    let kernel_spec =
        resolve_kernel_spec(device, ID_BONSAI_QMV, BONSAI_QMV_ENTRY, Some(&tpl), None);
    device
        .compile(&kernel_spec)
        .map_err(|err| device_error(&err))
}

/// Compiles [`ID_BONSAI_DEQUANT`] specialized for `format`.
///
/// # Errors
/// Returns [`Error::Compute`] or [`Error::DeviceLost`] on compilation failure.
pub fn compile_bonsai_dequant_kernel(
    device: &dyn ComputeDevice,
    format: BonsaiKernelFormat,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::bonsai_q2_0::Params::builder()
        .workgroup_size(BONSAI_WORKGROUP_SIZE)
        .format(format.as_u32())
        .subgroup(false)
        .dequant(true)
        .build()
        .template();
    let kernel_spec = resolve_kernel_spec(
        device,
        ID_BONSAI_DEQUANT,
        BONSAI_DEQUANT_ENTRY,
        Some(&tpl),
        None,
    );
    device
        .compile(&kernel_spec)
        .map_err(|err| device_error(&err))
}

/// Exact CPU reference matching [`hadamard_rotate_gpu`].
///
/// # Errors
/// Propagates shape, block-size, or sign-vector validation errors.
pub fn hadamard_rotate_cpu(
    input: &[f32],
    num_rows: usize,
    row_dim: usize,
    block_size: usize,
    signs: Option<&[f32]>,
    direction: PrismRotationDirection,
    out: &mut [f32],
) -> Result<()> {
    let expected = num_rows
        .checked_mul(row_dim)
        .ok_or_else(|| Error::InvalidShape("hadamard_rotate_cpu size overflow".to_owned()))?;
    if input.len() != expected || out.len() != expected {
        return Err(Error::InvalidShape(format!(
            "hadamard_rotate_cpu len mismatch: in={}, out={}, expected={expected}",
            input.len(),
            out.len()
        )));
    }
    out.copy_from_slice(input);
    prism_rotate_matrix_rows(out, row_dim, block_size, signs, direction)
}

/// Storage buffer bindings for [`hadamard_rotate_gpu`].
#[derive(Debug, Clone, Copy)]
pub struct HadamardRotateBindings<'a> {
    /// Input activation rows `[num_rows, row_dim]` (`f32`, `read`).
    pub in_x: &'a dyn Binding,
    /// Optional explicit `±1.0` sign diagonal `[row_dim]` (`f32`, `read`).
    pub in_signs: Option<&'a dyn Binding>,
    /// Output rotated rows `[num_rows, row_dim]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

/// Storage buffer bindings for [`bonsai_qmv_gpu`].
#[derive(Debug, Clone, Copy)]
pub struct BonsaiQmvBindings<'a> {
    /// Packed `u32` weight words for `Q2_0` / `PQ2_0` / `PTQ1_0` / `Q1_0` (`read`).
    pub in_weights_words: &'a dyn Binding,
    /// Input activation vector `[in_features]` (`f32`, `read`).
    pub in_x: &'a dyn Binding,
    /// Output projection vector `[out_features]` (`f32`, `read_write`).
    pub out_y: &'a dyn Binding,
}

/// Executes [`ID_HADAMARD_ROTATE`] synchronously on `device`.
///
/// # Errors
/// Returns [`Error::InvalidShape`], [`Error::InvalidArgument`], [`Error::Compute`], or
/// [`Error::DeviceLost`].
pub fn hadamard_rotate_gpu(
    device: &dyn ComputeDevice,
    kernel: &dyn ComputeKernel,
    bindings: HadamardRotateBindings<'_>,
    num_rows: usize,
    row_dim: usize,
    block_size: usize,
) -> Result<()> {
    let inv_sqrt_block = prism_inv_sqrt_block(block_size)?;
    if num_rows == 0 || row_dim == 0 || !row_dim.is_multiple_of(block_size) {
        return Err(Error::InvalidShape(format!(
            "hadamard_rotate_gpu requires non-zero num_rows ({num_rows}) and row_dim ({row_dim}) divisible by block_size ({block_size})"
        )));
    }
    let blocks_per_row = row_dim.div_euclid(block_size);
    let params = HadamardRotateParams {
        num_rows: u32::try_from(num_rows)
            .map_err(|err| Error::InvalidShape(format!("num_rows overflow: {err}")))?,
        row_dim: u32::try_from(row_dim)
            .map_err(|err| Error::InvalidShape(format!("row_dim overflow: {err}")))?,
        blocks_per_row: u32::try_from(blocks_per_row)
            .map_err(|err| Error::InvalidShape(format!("blocks_per_row overflow: {err}")))?,
        inv_sqrt_block,
    };
    let grid = Dispatch::new(params.blocks_per_row, params.num_rows, 1);
    if let Some(signs_binding) = bindings.in_signs {
        dispatch_kernel_sync(
            device,
            kernel,
            grid,
            &[bindings.in_x, signs_binding, bindings.out_y],
            &params,
        )
    } else {
        dispatch_kernel_sync(
            device,
            kernel,
            grid,
            &[bindings.in_x, bindings.out_y],
            &params,
        )
    }
}

/// Exact CPU reference for [`bonsai_qmv_gpu`].
///
/// # Errors
/// Propagates shape or format validation errors.
pub fn bonsai_qmv_cpu(
    format: BonsaiKernelFormat,
    weights: &[u8],
    x: &[f32],
    out_y: &mut [f32],
) -> Result<()> {
    qmv_bonsai_f32(format.to_gguf_type(), weights, x, out_y)
}

/// Exact CPU reference for [`bonsai_dequant_gpu`].
///
/// # Errors
/// Propagates shape or format validation errors.
pub fn bonsai_dequant_cpu(
    format: BonsaiKernelFormat,
    weights: &[u8],
    out_rows: usize,
    in_cols: usize,
    out: &mut [f32],
) -> Result<()> {
    let dtype = format.to_gguf_type();
    let row_bytes = dtype.byte_len_for_numel(in_cols)?;
    let expected_bytes = row_bytes
        .checked_mul(out_rows)
        .ok_or_else(|| Error::InvalidShape("bonsai_dequant_cpu bytes overflow".to_owned()))?;
    let expected_elems = out_rows
        .checked_mul(in_cols)
        .ok_or_else(|| Error::InvalidShape("bonsai_dequant_cpu elems overflow".to_owned()))?;
    if weights.len() != expected_bytes || out.len() != expected_elems {
        return Err(Error::InvalidShape(format!(
            "bonsai_dequant_cpu mismatch: weights={} (exp {expected_bytes}), out={} (exp {expected_elems})",
            weights.len(),
            out.len()
        )));
    }
    for row in 0..out_rows {
        let w_row = weights
            .get(row * row_bytes..(row + 1) * row_bytes)
            .ok_or_else(|| Error::InvalidShape("bonsai_dequant_cpu weight OOB".to_owned()))?;
        let o_row = out
            .get_mut(row * in_cols..(row + 1) * in_cols)
            .ok_or_else(|| Error::InvalidShape("bonsai_dequant_cpu output OOB".to_owned()))?;
        match format {
            BonsaiKernelFormat::Q2_0 => dequant_q2_0_row(w_row, o_row)?,
            BonsaiKernelFormat::Pq2_0 => dequant_pq2_0_row(w_row, o_row)?,
            BonsaiKernelFormat::Ptq1_0 => dequant_ptq1_0_row(w_row, o_row)?,
            BonsaiKernelFormat::Q1_0 => dequant_q1_0_row(w_row, o_row)?,
        }
    }
    Ok(())
}

/// Executes [`ID_BONSAI_QMV`] synchronously on `device`.
///
/// # Errors
/// Returns [`Error::InvalidShape`], [`Error::Compute`], or [`Error::DeviceLost`].
pub fn bonsai_qmv_gpu(
    device: &dyn ComputeDevice,
    kernel: &dyn ComputeKernel,
    format: BonsaiKernelFormat,
    bindings: BonsaiQmvBindings<'_>,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    let row_bytes = format.to_gguf_type().byte_len_for_numel(in_features)?;
    let params = BonsaiQmvParams {
        in_dim: u32::try_from(in_features)
            .map_err(|err| Error::InvalidShape(format!("in_features overflow: {err}")))?,
        out_dim: u32::try_from(out_features)
            .map_err(|err| Error::InvalidShape(format!("out_features overflow: {err}")))?,
        row_bytes: u32::try_from(row_bytes)
            .map_err(|err| Error::InvalidShape(format!("row_bytes overflow: {err}")))?,
        reserved: 0,
    };
    let grid = Dispatch::linear(params.out_dim);
    dispatch_kernel_sync(
        device,
        kernel,
        grid,
        &[bindings.in_weights_words, bindings.in_x, bindings.out_y],
        &params,
    )
}

/// Executes [`ID_BONSAI_DEQUANT`] synchronously on `device`.
///
/// # Errors
/// Returns [`Error::InvalidShape`], [`Error::Compute`], or [`Error::DeviceLost`].
pub fn bonsai_dequant_gpu(
    device: &dyn ComputeDevice,
    kernel: &dyn ComputeKernel,
    format: BonsaiKernelFormat,
    in_weights_words: &dyn Binding,
    out_dequant: &dyn Binding,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    let row_bytes = format.to_gguf_type().byte_len_for_numel(in_features)?;
    let in_dim = u32::try_from(in_features)
        .map_err(|err| Error::InvalidShape(format!("in_features overflow: {err}")))?;
    let out_dim = u32::try_from(out_features)
        .map_err(|err| Error::InvalidShape(format!("out_features overflow: {err}")))?;
    let total = in_dim.checked_mul(out_dim).ok_or_else(|| {
        Error::InvalidShape("bonsai_dequant_gpu total elements overflow".to_owned())
    })?;
    let params = BonsaiQmvParams {
        in_dim,
        out_dim,
        row_bytes: u32::try_from(row_bytes)
            .map_err(|err| Error::InvalidShape(format!("row_bytes overflow: {err}")))?,
        reserved: 0,
    };
    let grid = Dispatch::linear(total.div_ceil(BONSAI_WORKGROUP_SIZE));
    dispatch_kernel_sync(
        device,
        kernel,
        grid,
        &[in_weights_words, out_dequant],
        &params,
    )
}

#[cfg(test)]
mod tests {
    use flm_common::Shape;
    use flm_quant::bonsai_ternary::{
        quantize_matrix_pq2_0_ternary, quantize_matrix_ptq1_0, quantize_matrix_q2_0_ternary,
    };

    use super::*;
    use crate::GpuTensor;

    fn idx_f32(idx: usize) -> f32 {
        match u16::try_from(idx) {
            Ok(v) => f32::from(v),
            Err(_overflow) => 0.0,
        }
    }

    #[test]
    fn bonsai_hadamard_and_q2_0_pq2_0_ptq1_0_gpu_cpu_parity() -> Result<()> {
        let _guard = flm_testkit::gpu::serial_guard();
        let cpu_only_check =
            |block_size: usize, row_dim: usize, dir: PrismRotationDirection| -> Result<Vec<f32>> {
                let input: Vec<f32> = (0..2 * row_dim)
                    .map(|i| (idx_f32(i) * 0.19).sin() * 1.5)
                    .collect();
                let signs: Vec<f32> = (0..row_dim)
                    .map(|i| if (i * 11 + 5) % 3 == 0 { -1.0 } else { 1.0 })
                    .collect();
                let mut cpu_out = vec![0.0_f32; input.len()];
                hadamard_rotate_cpu(
                    &input,
                    2,
                    row_dim,
                    block_size,
                    Some(&signs),
                    dir,
                    &mut cpu_out,
                )?;
                Ok(cpu_out)
            };
        let cpu_512 = cpu_only_check(512, 1024, PrismRotationDirection::ForwardInput)?;
        assert_eq!(cpu_512.len(), 2048);

        #[cfg(feature = "vulkan")]
        {
            let Ok(vk_ctx) = gpu_compute::vulkan::Context::new() else {
                flm_testkit::warn_no_gpu();
                return Ok(());
            };
            let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            for &(block_size, row_dim, direction) in &[
                (512usize, 1024usize, PrismRotationDirection::ForwardInput),
                (1024usize, 2048usize, PrismRotationDirection::ForwardInput),
                (1024usize, 2048usize, PrismRotationDirection::InverseOutput),
            ] {
                let num_rows = 2usize;
                let input: Vec<f32> = (0..num_rows * row_dim)
                    .map(|i| (idx_f32(i) * 0.19).sin() * 1.5)
                    .collect();
                let signs: Vec<f32> = (0..row_dim)
                    .map(|i| if (i * 11 + 5) % 3 == 0 { -1.0 } else { 1.0 })
                    .collect();
                let mut cpu_out = vec![0.0_f32; input.len()];
                hadamard_rotate_cpu(
                    &input,
                    num_rows,
                    row_dim,
                    block_size,
                    Some(&signs),
                    direction,
                    &mut cpu_out,
                )?;

                let kernel = compile_hadamard_rotate_kernel(
                    dev.as_ref(),
                    HadamardRotateSpec {
                        block_size,
                        has_signs: true,
                        direction,
                    },
                )?;
                let in_buf =
                    GpuTensor::from_f32(Arc::clone(&dev), Shape::from([input.len()]), &input)?;
                let sign_buf =
                    GpuTensor::from_f32(Arc::clone(&dev), Shape::from([signs.len()]), &signs)?;
                let out_buf = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([input.len()]))?;
                hadamard_rotate_gpu(
                    dev.as_ref(),
                    kernel.as_ref(),
                    HadamardRotateBindings {
                        in_x: &in_buf,
                        in_signs: Some(&sign_buf),
                        out_y: &out_buf,
                    },
                    num_rows,
                    row_dim,
                    block_size,
                )?;
                let gpu_out = out_buf.read_f32()?;
                let max_err = cpu_out
                    .iter()
                    .zip(gpu_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "hadamard_rotate GPU/CPU drift block={block_size} dir={direction:?}: max_err={max_err}"
                );
            }

            let out_rows = 8usize;
            let in_cols = 256usize;
            let dense_w: Vec<f32> = (0..out_rows * in_cols)
                .map(|i| match i % 3 {
                    0 => -0.5,
                    1 => 0.0,
                    _ => 0.5,
                })
                .collect();
            let x: Vec<f32> = (0..in_cols).map(|i| (idx_f32(i) * 0.11).cos()).collect();
            let x_buf = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([x.len()]), &x)?;
            let cases = [
                (
                    BonsaiKernelFormat::Q2_0,
                    quantize_matrix_q2_0_ternary(&dense_w, out_rows, in_cols)?,
                ),
                (
                    BonsaiKernelFormat::Pq2_0,
                    quantize_matrix_pq2_0_ternary(&dense_w, out_rows, in_cols)?,
                ),
                (
                    BonsaiKernelFormat::Ptq1_0,
                    quantize_matrix_ptq1_0(&dense_w, out_rows, in_cols)?,
                ),
            ];
            for (fmt, raw_w) in cases {
                let mut cpu_y = vec![0.0_f32; out_rows];
                bonsai_qmv_cpu(fmt, &raw_w, &x, &mut cpu_y)?;
                let words = pack_bonsai_weight_bytes_to_u32(&raw_w);
                let w_buf =
                    GpuTensor::from_u32(Arc::clone(&dev), Shape::from([words.len()]), &words)?;
                let y_buf = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_rows]))?;
                let qmv_kernel = compile_bonsai_qmv_kernel(dev.as_ref(), fmt)?;
                bonsai_qmv_gpu(
                    dev.as_ref(),
                    qmv_kernel.as_ref(),
                    fmt,
                    BonsaiQmvBindings {
                        in_weights_words: &w_buf,
                        in_x: &x_buf,
                        out_y: &y_buf,
                    },
                    out_rows,
                    in_cols,
                )?;
                let gpu_y = y_buf.read_f32()?;
                let max_err = cpu_y
                    .iter()
                    .zip(gpu_y.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(max_err < 1e-4, "bonsai_qmv {fmt:?} max_err={max_err}");
            }
        }
        Ok(())
    }
}

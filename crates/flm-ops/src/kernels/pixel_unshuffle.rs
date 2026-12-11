//! Pixel unshuffle and spatial token merger kernels (`pixel_unshuffle`).

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::tensor::GpuTensor;

/// Kernel identifier for pixel unshuffle concatenation merger (`REDUCE = NONE`).
pub const ID_PIXEL_UNSHUFFLE: KernelId = KernelId::new("pixel_unshuffle");

/// Kernel identifier for pixel unshuffle average pooling merger (`REDUCE = MEAN`).
pub const ID_PIXEL_UNSHUFFLE_MEAN: KernelId = KernelId::new("pixel_unshuffle_mean");

/// Default workgroup size for `pixel_unshuffle.wgsl` (256 threads along column dimension).
pub const PIXEL_UNSHUFFLE_WORKGROUP_SIZE: u32 = 256;

const ERR_ZERO_MERGE: &str = "merge factor must be greater than zero";
const ERR_ROW_ALIGNMENT: &str = "input rows must be a multiple of merge * merge";
const ERR_INPUT_LEN_MISMATCH: &str = "input token buffer length mismatch";
const ERR_OUTPUT_LEN_MISMATCH: &str = "output token buffer length mismatch";

/// Reduction mode for the pixel unshuffle spatial merger.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PixelUnshuffleReduce {
    /// Concatenate `merge * merge` neighbour rows into one row (`out_dim = merge^2 * in_dim`).
    #[default]
    None = 0,
    /// Average-pool `merge * merge` neighbour rows into one row (`out_dim = in_dim`).
    Mean = 1,
}

impl PixelUnshuffleReduce {
    /// Compute the output feature dimension given the input feature dimension and spatial merge factor.
    #[must_use]
    pub const fn output_dim(self, in_dim: usize, merge: usize) -> usize {
        match self {
            Self::None => merge.saturating_mul(merge).saturating_mul(in_dim),
            Self::Mean => in_dim,
        }
    }
}

/// Push constant parameters for `pixel_unshuffle_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct PixelUnshuffleParams {
    /// Number of output merged rows.
    pub num_output_rows: u32,
    /// Input feature dimension per token.
    pub in_dim: u32,
    /// Output feature dimension per merged token.
    pub out_dim: u32,
    /// Spatial merge factor ($M$, where $M \times M$ neighbours are merged).
    pub merge: u32,
}

/// Exact CPU reference for pixel unshuffle spatial token merging.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `merge == 0`, `in_rows` is not a multiple of `merge * merge`,
/// or if slice lengths do not match required dimensions.
pub fn pixel_unshuffle_cpu(
    in_tokens: &[f32],
    out_tokens: &mut [f32],
    in_rows: usize,
    in_dim: usize,
    merge: usize,
    reduce: PixelUnshuffleReduce,
) -> Result<()> {
    if merge == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_MERGE.to_owned()));
    }
    let merge_sq = merge.saturating_mul(merge);
    if !in_rows.is_multiple_of(merge_sq) {
        return Err(Error::InvalidShape(format!(
            "{ERR_ROW_ALIGNMENT}: got {in_rows} rows, merge^2 = {merge_sq}"
        )));
    }
    let num_out_rows = in_rows.div_euclid(merge_sq);
    let out_dim = reduce.output_dim(in_dim, merge);

    let expected_in_len = in_rows.saturating_mul(in_dim);
    if in_tokens.len() != expected_in_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_INPUT_LEN_MISMATCH}: got {}, expected {expected_in_len}",
            in_tokens.len()
        )));
    }
    let expected_out_len = num_out_rows.saturating_mul(out_dim);
    if out_tokens.len() != expected_out_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_OUTPUT_LEN_MISMATCH}: got {}, expected {expected_out_len}",
            out_tokens.len()
        )));
    }

    match reduce {
        PixelUnshuffleReduce::None => {
            for out_r in 0..num_out_rows {
                let out_base = out_r.saturating_mul(out_dim);
                for m in 0..merge_sq {
                    let in_r = out_r.saturating_mul(merge_sq).saturating_add(m);
                    let in_base = in_r.saturating_mul(in_dim);
                    let dst_offset = out_base.saturating_add(m.saturating_mul(in_dim));
                    if let (Some(src), Some(dst)) = (
                        in_tokens.get(in_base..in_base.saturating_add(in_dim)),
                        out_tokens.get_mut(dst_offset..dst_offset.saturating_add(in_dim)),
                    ) {
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
        PixelUnshuffleReduce::Mean => {
            let merge_sq_u16 =
                u16::try_from(merge_sq).map_err(|e| Error::InvalidShape(e.to_string()))?;
            let inv_m = 1.0f32 / f32::from(merge_sq_u16);
            for out_r in 0..num_out_rows {
                let out_base = out_r.saturating_mul(out_dim);
                let in_base_r = out_r.saturating_mul(merge_sq);
                for c in 0..in_dim {
                    let mut sum = 0.0f32;
                    for m in 0..merge_sq {
                        let in_r = in_base_r.saturating_add(m);
                        let idx = in_r.saturating_mul(in_dim).saturating_add(c);
                        if let Some(&val) = in_tokens.get(idx) {
                            sum += val;
                        }
                    }
                    if let Some(target) = out_tokens.get_mut(out_base.saturating_add(c)) {
                        *target = sum * inv_m;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Dispatches the GPU `pixel_unshuffle` compute kernel.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if dimensions or dispatch fails.
pub fn pixel_unshuffle_gpu(
    kernel: &dyn ComputeKernel,
    in_tokens: &GpuTensor,
    out_tokens: &GpuTensor,
    in_rows: usize,
    in_dim: usize,
    merge: usize,
    reduce: PixelUnshuffleReduce,
) -> Result<()> {
    if merge == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_MERGE.to_owned()));
    }
    let merge_sq = merge.saturating_mul(merge);
    if !in_rows.is_multiple_of(merge_sq) {
        return Err(Error::InvalidShape(format!(
            "{ERR_ROW_ALIGNMENT}: got {in_rows} rows, merge^2 = {merge_sq}"
        )));
    }
    let num_out_rows = in_rows.div_euclid(merge_sq);
    let out_dim = reduce.output_dim(in_dim, merge);

    let num_out_rows_u32 =
        u32::try_from(num_out_rows).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let in_dim_u32 = u32::try_from(in_dim).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let out_dim_u32 = u32::try_from(out_dim).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let merge_u32 = u32::try_from(merge).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let params = PixelUnshuffleParams {
        num_output_rows: num_out_rows_u32,
        in_dim: in_dim_u32,
        out_dim: out_dim_u32,
        merge: merge_u32,
    };

    let grid = Dispatch::xy(
        out_dim_u32.div_ceil(PIXEL_UNSHUFFLE_WORKGROUP_SIZE),
        num_out_rows_u32,
    );

    crate::kernels::dispatch_kernel_sync(
        in_tokens.device().as_ref(),
        kernel,
        grid,
        &[in_tokens, out_tokens],
        &params,
    )
}

/// Uploads `in_tokens` to `device`, dispatches `pixel_unshuffle_gpu`, and reads back `out_tokens`.
///
/// # Errors
/// Returns [`Error`] if dimensions are invalid or GPU dispatch/readback fails.
pub fn pixel_unshuffle_gpu_slice(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    kernel: &dyn ComputeKernel,
    in_tokens: &[f32],
    out_tokens: &mut [f32],
    (in_rows, in_dim, merge): (usize, usize, usize),
    reduce: PixelUnshuffleReduce,
) -> Result<()> {
    if merge == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_MERGE.to_owned()));
    }
    let merge_sq = merge.saturating_mul(merge);
    if !in_rows.is_multiple_of(merge_sq) {
        return Err(Error::InvalidShape(format!(
            "{ERR_ROW_ALIGNMENT}: got {in_rows} rows, merge^2 = {merge_sq}"
        )));
    }
    let num_out_rows = in_rows.div_euclid(merge_sq);
    let out_dim = reduce.output_dim(in_dim, merge);
    let expected_in_len = in_rows.saturating_mul(in_dim);
    if in_tokens.len() != expected_in_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_INPUT_LEN_MISMATCH}: got {}, expected {expected_in_len}",
            in_tokens.len()
        )));
    }
    let expected_out_len = num_out_rows.saturating_mul(out_dim);
    if out_tokens.len() != expected_out_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_OUTPUT_LEN_MISMATCH}: got {}, expected {expected_out_len}",
            out_tokens.len()
        )));
    }
    let in_tensor = GpuTensor::from_f32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[in_rows, in_dim])?,
        in_tokens,
    )?;
    let out_tensor = GpuTensor::alloc_f32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[num_out_rows, out_dim])?,
    )?;
    pixel_unshuffle_gpu(
        kernel,
        &in_tensor,
        &out_tensor,
        in_rows,
        in_dim,
        merge,
        reduce,
    )?;
    let readback = out_tensor.read_f32()?;
    out_tokens.copy_from_slice(&readback);
    Ok(())
}

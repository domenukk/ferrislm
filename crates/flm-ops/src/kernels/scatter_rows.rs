//! Direct on-device row scattering for media embedding splice into residual buffer `h`.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::tensor::GpuTensor;

/// Kernel identifier for device-only row scattering (`scatter_rows`).
pub const ID_SCATTER_ROWS: KernelId = KernelId::new("scatter_rows");

/// Default workgroup size for `scatter_rows.wgsl` (256 threads along feature dimension).
pub const SCATTER_ROWS_WORKGROUP_SIZE: u32 = 256;

const SCATTER_ROWS_ENTRY: &str = "scatter_rows_kernel";
const ERR_SRC_LEN_MISMATCH: &str = "source embeddings buffer length mismatch";
const ERR_POS_LEN_MISMATCH: &str = "destination positions buffer length mismatch";
const ERR_POS_OUT_OF_BOUNDS: &str = "destination row index out of bounds for residual buffer";

/// Push constant parameters for `scatter_rows_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct ScatterRowsParams {
    /// Number of source rows to scatter.
    pub num_rows: u32,
    /// Hidden dimension per row.
    pub hidden_dim: u32,
}

/// Push constant parameters for ring-wrapped `scatter_rows_kernel` (`RING_WRAP = true`, `L180.C`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct ScatterRowsRingParams {
    /// Number of source rows to scatter (`1` for single-token decode KV write).
    pub num_rows: u32,
    /// Feature width per row (`kv_dim` for GQA, `latent_dim` for MLA).
    pub hidden_dim: u32,
    /// Physical ring/linear row capacity (`0` disables modulo wrap).
    pub cap_rows: u32,
    /// Base destination row offset for slot `0` (`0` for K, `cap_rows` for V).
    pub base_row: u32,
}

/// Compile the ring-wrapped `scatter_rows` kernel (`RING_WRAP = true`) for decode replay (`L180.C`).
///
/// # Errors
/// Returns [`Error::Compute`] if `dtype` is unsupported or pipeline compilation fails.
pub fn compile_scatter_rows_ring_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::Compute(format!(
                "scatter_rows ring kernel supports F32/F16, got {other}"
            )));
        }
    };
    let tpl = crate::shader::scatter_rows::Params::builder()
        .scalar(scalar)
        .workgroup_size(SCATTER_ROWS_WORKGROUP_SIZE)
        .ring_wrap(true)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_SCATTER_ROWS,
        SCATTER_ROWS_ENTRY,
        Some(&tpl),
        None,
    );
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile scatter_rows ring: {err}")))
}

/// Exact CPU reference for device-only row scattering.
///
/// Splices `src_embeddings` into `dst_h` at the row indices given in `dst_positions`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions do not match slice lengths or if a target position exceeds `dst_h`.
pub fn scatter_rows_cpu(
    src_embeddings: &[f32],
    dst_positions: &[u32],
    dst_h: &mut [f32],
    num_rows: usize,
    hidden_dim: usize,
) -> Result<()> {
    let expected_src_len = num_rows.saturating_mul(hidden_dim);
    if src_embeddings.len() < expected_src_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_SRC_LEN_MISMATCH}: got {}, expected {expected_src_len}",
            src_embeddings.len()
        )));
    }
    if dst_positions.len() < num_rows {
        return Err(Error::InvalidShape(format!(
            "{ERR_POS_LEN_MISMATCH}: got {}, expected {num_rows}",
            dst_positions.len()
        )));
    }

    let total_dst_rows = match dst_h.len().checked_div_euclid(hidden_dim).as_ref() {
        Some(&val) => val,
        None => 0,
    };

    for r in 0..num_rows {
        let &target_row_u32 = dst_positions.get(r).ok_or_else(|| {
            Error::InvalidShape(format!(
                "{ERR_POS_LEN_MISMATCH}: index {r} >= {}",
                dst_positions.len()
            ))
        })?;
        let target_row = target_row_u32 as usize;
        if target_row >= total_dst_rows {
            return Err(Error::InvalidShape(format!(
                "{ERR_POS_OUT_OF_BOUNDS}: row {target_row} >= total rows {total_dst_rows}"
            )));
        }
        let src_start = r.saturating_mul(hidden_dim);
        let src_end = src_start.saturating_add(hidden_dim);
        let dst_start = target_row.saturating_mul(hidden_dim);
        let dst_end = dst_start.saturating_add(hidden_dim);

        if let (Some(src_slice), Some(dst_slice)) = (
            src_embeddings.get(src_start..src_end),
            dst_h.get_mut(dst_start..dst_end),
        ) {
            dst_slice.copy_from_slice(src_slice);
        }
    }

    Ok(())
}

/// Dispatches the GPU `scatter_rows` compute kernel.
///
/// Splices encoded media embeddings directly into residual buffer `dst_h` at `dst_positions`
/// entirely on device without copying to host memory.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if bounds check or dispatch fails.
pub fn scatter_rows_gpu(
    kernel: &dyn ComputeKernel,
    src_embeddings: &GpuTensor,
    dst_positions: &GpuTensor,
    dst_h: &GpuTensor,
    num_rows: usize,
    hidden_dim: usize,
) -> Result<()> {
    let num_rows_u32 = u32::try_from(num_rows).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let hidden_dim_u32 =
        u32::try_from(hidden_dim).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let params = ScatterRowsParams {
        num_rows: num_rows_u32,
        hidden_dim: hidden_dim_u32,
    };

    let grid = Dispatch::xy(
        hidden_dim_u32.div_ceil(SCATTER_ROWS_WORKGROUP_SIZE),
        num_rows_u32,
    );

    crate::kernels::dispatch_kernel_sync(
        src_embeddings.device().as_ref(),
        kernel,
        grid,
        &[src_embeddings, dst_positions, dst_h],
        &params,
    )
}

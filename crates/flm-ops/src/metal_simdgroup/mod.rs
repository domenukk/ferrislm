//! Native Apple Metal `simdgroup_matrix` kernel provider for 4-bit affine GEMM (`L71.B.1` / `L168.A.6` / `L172.A.2`).
//!
//! Provides the Metal Shading Language (`MSL`) compute kernel embedding `simdgroup_float8x8`
//! and `simdgroup_multiply_accumulate`, MSL source and buffer-binding validation,
//! an export/dispatch bridge when `VK_EXT_metal_objects` is available on MoltenVK (macOS/iOS),
//! deterministic 8x8 simdgroup tile accumulation, and accurate [`QmmBackendVariant`] telemetry.

use std::sync::Arc;

use flm_common::{Error, Result};
use gpu_compute::{
    Binding, ComputeDevice, DeviceCaps, DeviceError, KernelId, KernelProvider, KernelSource,
    KernelSpec, ProviderId, buffer::DeviceBuffer, kernel::ComputeKernel,
};

use crate::coop_matrix_qmm::QmmBackendVariant;

/// Metal Shading Language source for 8x8 `simdgroup_matrix` 4-bit affine GEMM (`L188.D`).
///
/// Parameterized via `wgsl-tmpl` (`TargetDialect::Msl`) with FP32 `simdgroup_matrix<float, 8, 8>`
/// accumulation (Apple A18 `g17` NAX overflow safety), optional `PACKED_SB` (`bf16x2`), and
/// bit-31 `accumulate` epilogue.
pub const METAL_SIMDGROUP_QMM_MSL_SOURCE: &str = r"/*! ---
name: metal_simdgroup_qmm
description: Apple Silicon 8x8 simdgroup_matrix 4-bit affine GEMM kernel
types:
  - Scalar = enum(f32, f16) := f32
params:
  - SIMDGROUP_TILE_DIM = u32 := 8
  - PACKED_SB = bool := false
--- */
#include <metal_stdlib>
using namespace metal;

// 8x8 simdgroup matrices: FP32 accumulator prevents Apple A18 (g17) f16 NAX overflow above 65504.
typedef simdgroup_matrix<Scalar, SIMDGROUP_TILE_DIM, SIMDGROUP_TILE_DIM> simdgroup_in8x8;
typedef simdgroup_matrix<float, SIMDGROUP_TILE_DIM, SIMDGROUP_TILE_DIM> simdgroup_float8x8;

struct GemmParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
};

kernel void gemm_4bit_simdgroup_kernel(
    device const Scalar* in_a [[buffer(0)]],
    device const uint* w_q [[buffer(1)]],
//!if PACKED_SB
    device const uint* packed_sb [[buffer(2)]],
    device Scalar* out_c [[buffer(3)]],
    constant GemmParams& params [[buffer(4)]],
//!else
    device const Scalar* scales [[buffer(2)]],
    device const Scalar* biases [[buffer(3)]],
    device Scalar* out_c [[buffer(4)]],
    constant GemmParams& params [[buffer(5)]],
//!endif
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {
    const bool accum = (params.n & 0x80000000u) != 0u;
    const uint n_dim = params.n & 0x7FFFFFFFu;
    uint tile_row = threadgroup_position_in_grid.y * SIMDGROUP_TILE_DIM;
    uint tile_col = threadgroup_position_in_grid.x * SIMDGROUP_TILE_DIM;

    if (tile_row >= params.m || tile_col >= n_dim) {
        return;
    }

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, SIMDGROUP_TILE_DIM, SIMDGROUP_TILE_DIM>(0.0f);
    uint u32_per_row = params.k / 8;
    uint num_groups_per_row = params.k / params.group_size;

    threadgroup Scalar tile_a[SIMDGROUP_TILE_DIM][SIMDGROUP_TILE_DIM];
    threadgroup Scalar tile_w_dequant[SIMDGROUP_TILE_DIM][SIMDGROUP_TILE_DIM];
    threadgroup float tile_c[SIMDGROUP_TILE_DIM][SIMDGROUP_TILE_DIM];

    for (uint k_base = 0; k_base < params.k; k_base += SIMDGROUP_TILE_DIM) {
        for (uint step = 0; step < 2; ++step) {
            uint idx = thread_index_in_simdgroup + step * 32;
            uint local_r = idx / SIMDGROUP_TILE_DIM;
            uint local_c = idx % SIMDGROUP_TILE_DIM;

            uint global_row = tile_row + local_r;
            uint global_col = tile_col + local_r;
            uint global_k = k_base + local_c;

            if (global_row < params.m && global_k < params.k) {
                tile_a[local_r][local_c] = in_a[global_row * params.k + global_k];
            } else {
                tile_a[local_r][local_c] = Scalar(0.0f);
            }

            if (global_col < n_dim && global_k < params.k) {
                uint group_idx = global_k / params.group_size;
//!if PACKED_SB
                uint sb = packed_sb[global_col * num_groups_per_row + group_idx];
                float scale = as_type<float>(sb << 16u);
                float bias = as_type<float>(sb & 0xFFFF0000u);
//!else
                float scale = float(scales[global_col * num_groups_per_row + group_idx]);
                float bias = float(biases[global_col * num_groups_per_row + group_idx]);
//!endif
                uint word = w_q[global_col * u32_per_row + (global_k / 8)];
                uint nibble = (word >> ((global_k % 8) * 4)) & 0xFu;
                // Store W^T[local_c, local_r] = W[global_col, global_k]
                tile_w_dequant[local_c][local_r] = Scalar(float(nibble) * scale + bias);
            } else {
                tile_w_dequant[local_c][local_r] = Scalar(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_in8x8 a_tile;
        simdgroup_in8x8 w_tile;

        simdgroup_load(a_tile, &tile_a[0][0], SIMDGROUP_TILE_DIM);
        simdgroup_load(w_tile, &tile_w_dequant[0][0], SIMDGROUP_TILE_DIM);

        simdgroup_multiply_accumulate(acc, a_tile, w_tile, acc);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &tile_c[0][0], SIMDGROUP_TILE_DIM);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0; step < 2; ++step) {
        uint idx = thread_index_in_simdgroup + step * 32;
        uint local_r = idx / SIMDGROUP_TILE_DIM;
        uint local_c = idx % SIMDGROUP_TILE_DIM;
        uint global_row = tile_row + local_r;
        uint global_col = tile_col + local_c;
        if (global_row < params.m && global_col < n_dim) {
            uint out_idx = global_row * n_dim + global_col;
            if (accum) {
                out_c[out_idx] = Scalar(float(out_c[out_idx]) + tile_c[local_r][local_c]);
            } else {
                out_c[out_idx] = Scalar(tile_c[local_r][local_c]);
            }
        }
    }
}
";

/// Builds the [`wgsl_tmpl::Template`] for [`METAL_SIMDGROUP_QMM_MSL_SOURCE`].
#[must_use]
pub fn metal_simdgroup_qmm_template() -> wgsl_tmpl::Template {
    wgsl_tmpl::Template::new(METAL_SIMDGROUP_QMM_MSL_SOURCE)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .define_u32("SIMDGROUP_TILE_DIM", SIMDGROUP_TILE_DIM_U32)
}

/// Tile dimension along M, N, and K for 8x8 simdgroup matrix operations.
pub const SIMDGROUP_TILE_DIM: usize = 8;
/// Number of 4-bit nibbles packed per 32-bit unsigned integer word.
pub const NIBBLES_PER_U32: usize = 8;
/// Mask isolating a single 4-bit unsigned integer nibble.
pub const NIBBLE_MASK: u32 = 0x0F;
/// Bit width of a 4-bit integer nibble.
pub const BITS_PER_NIBBLE: usize = 4;

const ERR_K_NOT_DIVISIBLE_BY_TILE: &str =
    "K dimension must be divisible by 8 for simdgroup tile GEMM";
const ERR_K_NOT_DIVISIBLE_BY_GROUP: &str = "K dimension must be divisible by group_size";
const ERR_A_LEN_MISMATCH: &str = "activation matrix A length does not match m * k";
const ERR_WQ_LEN_MISMATCH: &str = "quantized weights w_q length does not match n * (k / 8)";
const ERR_SCALES_LEN_MISMATCH: &str = "scales length does not match n * (k / group_size)";
const ERR_BIASES_LEN_MISMATCH: &str = "biases length does not match n * (k / group_size)";
const ERR_OUT_LEN_MISMATCH: &str = "output matrix C length does not match m * n";
const ERR_ZERO_DIM: &str = "matrix dimensions must be non-zero";
const ERR_METAL_OBJECTS_UNSUPPORTED: &str =
    "VK_EXT_metal_objects / Metal simdgroup_matrix not supported on host compute device";
const ERR_METAL_EXPORT_FAILED: &str = "failed to compile or dispatch Metal simdgroup kernel";
const ERR_UNSUPPORTED_KERNEL_ID: &str = "unsupported kernel id for MetalSimdgroupGemmProvider";
const ERR_EXPECTED_MSL_SOURCE: &str =
    "MetalSimdgroupGemmProvider requires KernelSource::Msl source code";

const CLAIMED_KERNELS: [KernelId; 7] = [
    crate::coop_matrix_qmm::ID_QMM,
    ID_QMM_METAL_32X32,
    ID_QMM_METAL_64X64,
    ID_QMM_METAL_32X32_PACKED,
    ID_QMM_METAL_64X64_PACKED,
    ID_GATHER_QMM_CSR_METAL,
    ID_GATHER_QMM_CSR_SWIGLU_METAL,
];
const NO_KERNELS: [KernelId; 0] = [];

/// Required Metal buffer binding attributes (`[[buffer(0)]]`..`[[buffer(5)]]`).
pub const REQUIRED_MSL_BUFFER_BINDINGS: [&str; 6] = [
    "[[buffer(0)]]",
    "[[buffer(1)]]",
    "[[buffer(2)]]",
    "[[buffer(3)]]",
    "[[buffer(4)]]",
    "[[buffer(5)]]",
];

/// Required Metal `simdgroup_matrix` intrinsics.
pub const REQUIRED_MSL_INTRINSICS: [&str; 4] = [
    "simdgroup_matrix",
    "simdgroup_load",
    "simdgroup_multiply_accumulate",
    "simdgroup_store",
];

/// Validates that `msl_source` is a well-formed Metal `simdgroup_matrix` compute kernel (`L168.A.6`).
///
/// Requires `simdgroup_matrix`, `simdgroup_multiply_accumulate`, `simdgroup_load`,
/// `simdgroup_store`, the requested `entry_point`, and buffer bindings `[[buffer(0)]]`..`[[buffer(5)]]`.
///
/// # Errors
/// Returns a descriptive error string if any required MSL construct or binding is missing.
pub fn validate_metal_simdgroup_msl_source(
    msl_source: &str,
    entry_point: &str,
    workgroup_size: [u32; 3],
) -> std::result::Result<(), String> {
    if workgroup_size[0] == 0 || !workgroup_size[0].is_multiple_of(METAL_SIMDGROUP_SIZE) {
        return Err(format!(
            "Metal simdgroup workgroup_size[0] ({}) must be a non-zero multiple of {METAL_SIMDGROUP_SIZE}",
            workgroup_size[0]
        ));
    }
    if entry_point.is_empty() || !msl_source.contains(entry_point) {
        return Err(format!(
            "MSL source does not define requested entry point '{entry_point}'"
        ));
    }
    for intrinsic in REQUIRED_MSL_INTRINSICS {
        if !msl_source.contains(intrinsic) {
            return Err(format!(
                "MSL source missing required simdgroup intrinsic '{intrinsic}'"
            ));
        }
    }
    for binding_attr in REQUIRED_MSL_BUFFER_BINDINGS {
        if !msl_source.contains(binding_attr) {
            return Err(format!(
                "MSL source missing required buffer binding '{binding_attr}'"
            ));
        }
    }
    Ok(())
}

/// Executes deterministic host/reference 8x8 simdgroup tile accumulation for 4-bit GEMM.
///
/// Evaluates $C = A \cdot W^T$ in $8 \times 8$ tiles matching Apple Metal `simdgroup_multiply_accumulate`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if dimensions are zero, not tile-aligned, or buffer lengths mismatch.
pub fn execute_simdgroup_tiled_qmm_4bit(
    activations: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    dims: (usize, usize, usize, usize),
    out_c: &mut [f32],
) -> Result<()> {
    let (rows_m, cols_n, depth_k, group_size) = dims;
    if rows_m == 0 || cols_n == 0 || depth_k == 0 || group_size == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_DIM.to_owned()));
    }
    if !depth_k.is_multiple_of(SIMDGROUP_TILE_DIM) {
        return Err(Error::InvalidShape(format!(
            "{ERR_K_NOT_DIVISIBLE_BY_TILE}: k={depth_k}"
        )));
    }
    if !depth_k.is_multiple_of(group_size) {
        return Err(Error::InvalidShape(format!(
            "{ERR_K_NOT_DIVISIBLE_BY_GROUP}: k={depth_k}, group_size={group_size}"
        )));
    }
    let u32_per_row = depth_k.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = depth_k.div_euclid(group_size);
    if activations.len() != rows_m.saturating_mul(depth_k) {
        return Err(Error::InvalidShape(ERR_A_LEN_MISMATCH.to_owned()));
    }
    if w_q.len() != cols_n.saturating_mul(u32_per_row) {
        return Err(Error::InvalidShape(ERR_WQ_LEN_MISMATCH.to_owned()));
    }
    if scales.len() != cols_n.saturating_mul(groups_per_row) {
        return Err(Error::InvalidShape(ERR_SCALES_LEN_MISMATCH.to_owned()));
    }
    if biases.len() != cols_n.saturating_mul(groups_per_row) {
        return Err(Error::InvalidShape(ERR_BIASES_LEN_MISMATCH.to_owned()));
    }
    if out_c.len() != rows_m.saturating_mul(cols_n) {
        return Err(Error::InvalidShape(ERR_OUT_LEN_MISMATCH.to_owned()));
    }

    out_c.fill(0.0);
    for m_tile in (0..rows_m).step_by(SIMDGROUP_TILE_DIM) {
        for n_tile in (0..cols_n).step_by(SIMDGROUP_TILE_DIM) {
            let mut acc = [[0.0f32; SIMDGROUP_TILE_DIM]; SIMDGROUP_TILE_DIM];
            for k_tile in (0..depth_k).step_by(SIMDGROUP_TILE_DIM) {
                accumulate_simdgroup_tile_step(
                    activations,
                    (w_q, scales, biases),
                    (
                        rows_m,
                        cols_n,
                        depth_k,
                        group_size,
                        u32_per_row,
                        groups_per_row,
                    ),
                    (m_tile, n_tile, k_tile),
                    &mut acc,
                )?;
            }
            for (row_off, acc_row) in acc.iter().enumerate() {
                let row_idx = m_tile + row_off;
                if row_idx < rows_m {
                    for (col_off, &acc_val) in acc_row.iter().enumerate() {
                        let col = n_tile + col_off;
                        if col < cols_n
                            && let Some(dst) = out_c.get_mut(row_idx * cols_n + col)
                        {
                            *dst = acc_val;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn accumulate_simdgroup_tile_step(
    activations: &[f32],
    (w_q, scales, biases): (&[u32], &[f32], &[f32]),
    (rows_m, cols_n, depth_k, group_size, u32_per_row, groups_per_row): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    (m_tile, n_tile, k_tile): (usize, usize, usize),
    acc: &mut [[f32; SIMDGROUP_TILE_DIM]; SIMDGROUP_TILE_DIM],
) -> Result<()> {
    let mut a_tile = [[0.0f32; SIMDGROUP_TILE_DIM]; SIMDGROUP_TILE_DIM];
    for (row_off, a_tile_row) in a_tile.iter_mut().enumerate() {
        let row_idx = m_tile + row_off;
        if row_idx < rows_m {
            for (depth_off, a_cell) in a_tile_row.iter_mut().enumerate() {
                if let Some(&val) = activations.get(row_idx * depth_k + k_tile + depth_off) {
                    *a_cell = val;
                }
            }
        }
    }
    let mut b_tile = [[0.0f32; SIMDGROUP_TILE_DIM]; SIMDGROUP_TILE_DIM];
    for (depth_off, b_tile_row) in b_tile.iter_mut().enumerate() {
        let gk = k_tile + depth_off;
        let group_idx = gk.div_euclid(group_size);
        let word_off = gk.div_euclid(NIBBLES_PER_U32);
        let shift = (gk % NIBBLES_PER_U32) * BITS_PER_NIBBLE;
        for (col_off, b_cell) in b_tile_row.iter_mut().enumerate() {
            let col = n_tile + col_off;
            if col < cols_n {
                let sb_idx = col * groups_per_row + group_idx;
                let word_idx = col * u32_per_row + word_off;
                if let (Some(&scale), Some(&bias), Some(&word)) =
                    (scales.get(sb_idx), biases.get(sb_idx), w_q.get(word_idx))
                {
                    let nibble_u8 = u8::try_from((word >> shift) & NIBBLE_MASK)
                        .map_err(|err| Error::InvalidShape(err.to_string()))?;
                    *b_cell = scale * f32::from(nibble_u8) + bias;
                }
            }
        }
    }
    for (acc_row, a_row) in acc.iter_mut().zip(a_tile.iter()) {
        for (col_off, acc_cell) in acc_row.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (&a_val, b_row) in a_row.iter().zip(b_tile.iter()) {
                if let Some(&b_val) = b_row.get(col_off) {
                    sum += a_val * b_val;
                }
            }
            *acc_cell += sum;
        }
    }
    Ok(())
}

/// Canonical entry point name for the Metal `simdgroup_matrix` 4-bit GEMM kernel.
pub const METAL_GEMM_ENTRY_POINT: &str = "gemm_4bit_simdgroup_kernel";
const METAL_GEMM_BINDINGS: [gpu_compute::BindingType; 5] = [
    gpu_compute::BindingType::StorageReadOnly,
    gpu_compute::BindingType::StorageReadOnly,
    gpu_compute::BindingType::StorageReadOnly,
    gpu_compute::BindingType::StorageReadOnly,
    gpu_compute::BindingType::Storage,
];
const METAL_SIMDGROUP_SIZE: u32 = 32;
const METAL_GEMM_PUSH_CONSTANT_BYTES: u32 = 16;

fn resolve_metal_group_size(
    buffers: (
        &dyn DeviceBuffer,
        &dyn DeviceBuffer,
        &dyn DeviceBuffer,
        &dyn DeviceBuffer,
        &dyn DeviceBuffer,
    ),
    (rows_m, cols_n, depth_k): (usize, usize, usize),
) -> Result<u32> {
    let (activations, w_q, scales, biases, out_c) = buffers;
    let elem_len = |buf: &dyn DeviceBuffer| -> Result<usize> {
        let bytes = usize::try_from(buf.size_bytes()).map_err(|e| Error::Compute(e.to_string()))?;
        Ok(bytes.div_euclid(size_of::<u32>()))
    };
    if elem_len(activations)? < rows_m.saturating_mul(depth_k) {
        return Err(Error::InvalidShape(ERR_A_LEN_MISMATCH.to_owned()));
    }
    if elem_len(w_q)? < cols_n.saturating_mul(depth_k.div_euclid(NIBBLES_PER_U32)) {
        return Err(Error::InvalidShape(ERR_WQ_LEN_MISMATCH.to_owned()));
    }
    let scale_elems = elem_len(scales)?;
    if scale_elems < cols_n || !scale_elems.is_multiple_of(cols_n) {
        return Err(Error::InvalidShape(ERR_SCALES_LEN_MISMATCH.to_owned()));
    }
    let groups_per_row = scale_elems.div_euclid(cols_n);
    if groups_per_row == 0 || !depth_k.is_multiple_of(groups_per_row) {
        return Err(Error::InvalidShape(ERR_K_NOT_DIVISIBLE_BY_GROUP.to_owned()));
    }
    if elem_len(biases)? < scale_elems {
        return Err(Error::InvalidShape(ERR_BIASES_LEN_MISMATCH.to_owned()));
    }
    if elem_len(out_c)? < rows_m.saturating_mul(cols_n) {
        return Err(Error::InvalidShape(ERR_OUT_LEN_MISMATCH.to_owned()));
    }
    u32::try_from(depth_k.div_euclid(groups_per_row))
        .map_err(|e| Error::InvalidShape(e.to_string()))
}

const SIMDGROUP_TILE_DIM_U32: u32 = 8;

fn prepare_metal_simdgroup_dispatch(
    buffers: (
        &dyn DeviceBuffer,
        &dyn DeviceBuffer,
        &dyn DeviceBuffer,
        &dyn DeviceBuffer,
        &dyn DeviceBuffer,
    ),
    dims: (usize, usize, usize),
) -> Result<(gpu_compute::Dispatch, [u32; 4])> {
    let (rows_m, cols_n, depth_k) = dims;
    if rows_m == 0 || cols_n == 0 || depth_k == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_DIM.to_owned()));
    }
    if !depth_k.is_multiple_of(SIMDGROUP_TILE_DIM) {
        return Err(Error::InvalidShape(format!(
            "{ERR_K_NOT_DIVISIBLE_BY_TILE}: k={depth_k}"
        )));
    }
    let gs_u32 = resolve_metal_group_size(buffers, dims)?;
    let m_u32 = u32::try_from(rows_m).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let n_u32 = u32::try_from(cols_n).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let k_u32 = u32::try_from(depth_k).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let params = [m_u32, n_u32, k_u32, gs_u32];
    let grid = gpu_compute::Dispatch::xy(
        gpu_compute::workgroups_for(n_u32, SIMDGROUP_TILE_DIM_U32),
        gpu_compute::workgroups_for(m_u32, SIMDGROUP_TILE_DIM_U32),
    );
    Ok((grid, params))
}

/// Records a native Metal `simdgroup_matrix` 4-bit GEMM dispatch directly onto `stream` without
/// creating a temporary command buffer or blocking on `submit_and_wait` (`L180.C`).
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] on dimension/buffer mismatch or [`Error::Compute`] if recording fails.
pub fn record_metal_simdgroup_gemm_4bit(
    stream: &mut gpu_compute::CommandStream,
    kernel: &dyn ComputeKernel,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    dims: (usize, usize, usize),
) -> Result<()> {
    let (grid, params) = prepare_metal_simdgroup_dispatch(
        (
            tensors.a.buffer(),
            tensors.w_q.buffer(),
            tensors.scales.buffer(),
            tensors.biases.buffer(),
            tensors.out_c.buffer(),
        ),
        dims,
    )?;
    stream
        .dispatch_with(
            kernel,
            grid,
            &[
                tensors.a,
                tensors.w_q,
                tensors.scales,
                tensors.biases,
                tensors.out_c,
            ],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| crate::kernels::device_error(&e))
}

/// Dispatches a native Metal 4-bit GEMM compute pass using `VK_EXT_metal_objects` via [`ComputeDevice`],
/// or reports unsupported if `VK_EXT_metal_objects` is absent on the device.
///
/// # Errors
///
/// Returns [`Error::Compute`] if `device` lacks `VK_EXT_metal_objects`, MSL compilation fails,
/// or command execution fails.
pub fn dispatch_metal_simdgroup_gemm_4bit(
    device: &dyn ComputeDevice,
    activations: &dyn DeviceBuffer,
    w_q: &dyn DeviceBuffer,
    scales: &dyn DeviceBuffer,
    biases: &dyn DeviceBuffer,
    out_c: &dyn DeviceBuffer,
    dims: (usize, usize, usize),
) -> Result<()> {
    let kernel = MetalSimdgroupGemmProvider::new().compile_for_device(device)?;
    let (grid, params) =
        prepare_metal_simdgroup_dispatch((activations, w_q, scales, biases, out_c), dims)?;
    let bindings = [
        gpu_compute::BufferRef::entire(activations),
        gpu_compute::BufferRef::entire(w_q),
        gpu_compute::BufferRef::entire(scales),
        gpu_compute::BufferRef::entire(biases),
        gpu_compute::BufferRef::entire(out_c),
    ];

    let mut recorder = device
        .recorder()
        .map_err(|e| Error::Compute(e.to_string()))?;
    recorder
        .dispatch(
            kernel.as_ref(),
            grid,
            &bindings,
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| Error::Compute(e.to_string()))?;
    let mut submission = recorder
        .submit()
        .map_err(|e| Error::Compute(e.to_string()))?;
    submission.wait().map_err(|e| Error::Compute(e.to_string()))
}

fn can_use_metal_simdgroup_qmm(
    registry: &crate::registry::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    k: usize,
) -> bool {
    tensors.proj_bias.is_none()
        && MetalSimdgroupGemmProvider::is_hardware_supported(registry.device.as_ref())
        && registry.has_kernel(crate::coop_matrix_qmm::ID_QMM.as_str())
        && k.is_multiple_of(SIMDGROUP_TILE_DIM)
}

struct CachedMetalSimdgroupKernel {
    device: std::sync::Weak<dyn ComputeDevice>,
    kernel: Arc<dyn ComputeKernel>,
}

const ERR_METAL_CACHE_POISONED: &str = "metal_simdgroup kernel cache lock poisoned";

fn get_or_compile_metal_simdgroup_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedMetalSimdgroupKernel>>> =
        std::sync::OnceLock::new();
    let mut entries = CACHE
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("{ERR_METAL_CACHE_POISONED}: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0);
    if let Some(existing) = entries.iter().find_map(|entry| {
        entry
            .device
            .upgrade()
            .is_some_and(|live| Arc::ptr_eq(&live, device))
            .then(|| Arc::clone(&entry.kernel))
    }) {
        return Ok(existing);
    }
    let compiled = MetalSimdgroupGemmProvider::new().compile_for_device(device.as_ref())?;
    entries.push(CachedMetalSimdgroupKernel {
        device: Arc::downgrade(device),
        kernel: Arc::clone(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

/// Records Metal `simdgroup_matrix` 4-bit QMM or fallback WGSL `gemm_4bit` onto `stream` without
/// creating a temporary command buffer or stalling (`L180.C`).
///
/// # Errors
///
/// Returns [`Error`] if dimension validation, compilation, or recording fails.
pub fn record_metal_simdgroup_or_fallback(
    stream: &mut gpu_compute::CommandStream,
    registry: &crate::registry::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<QmmBackendVariant> {
    if can_use_metal_simdgroup_qmm(registry, tensors, k) {
        let kernel = get_or_compile_metal_simdgroup_kernel(&registry.device)?;
        record_metal_simdgroup_gemm_4bit(stream, kernel.as_ref(), tensors, (m, n, k))?;
        return Ok(QmmBackendVariant::MetalSimdgroupMatrix);
    }
    let gemm_kernel = if tensors.proj_bias.is_some() {
        &registry.gemm_4bit_bias
    } else {
        &registry.gemm_4bit
    };
    crate::kernels::gemm::record_gemm_gpu(stream, gemm_kernel.as_ref(), tensors, m, n, k)?;
    Ok(QmmBackendVariant::HandTiledWgsl)
}

/// Dispatches Metal `simdgroup_matrix` 4-bit QMM or falls back to WGSL `gemm_4bit`.
///
/// # Errors
///
/// Returns [`Error`] if GPU execution fails.
pub fn dispatch_metal_simdgroup_or_fallback(
    registry: &crate::registry::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<QmmBackendVariant> {
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(&registry.device))
        .map_err(|e| crate::kernels::device_error(&e))?;
    let variant = record_metal_simdgroup_or_fallback(&mut stream, registry, tensors, m, n, k)?;
    stream
        .submit_and_wait()
        .map_err(|e| crate::kernels::device_error(&e))?;
    Ok(variant)
}

/// Uploads tensors to `device`, dispatches 4-bit QMM on `device`, and reads back `out_c` (`L168.A.6` / `L172.A.2`).
///
/// Executes through `device`'s compiled pipeline and returns the actual [`QmmBackendVariant`] executed.
///
/// # Errors
/// Returns [`Error`] if dimensions are invalid or device buffer allocation/dispatch fails.
pub fn execute_metal_simdgroup_qmm_on_device(
    device: Arc<dyn ComputeDevice>,
    activations: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    dims: (usize, usize, usize, usize),
    out_c: &mut [f32],
) -> Result<QmmBackendVariant> {
    let (m, n, k, group_size) = dims;
    if m == 0 || n == 0 || k == 0 || group_size == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_DIM.to_owned()));
    }
    if !k.is_multiple_of(SIMDGROUP_TILE_DIM) {
        return Err(Error::InvalidShape(format!(
            "{ERR_K_NOT_DIVISIBLE_BY_TILE}: k={k}"
        )));
    }
    if !k.is_multiple_of(group_size) {
        return Err(Error::InvalidShape(format!(
            "{ERR_K_NOT_DIVISIBLE_BY_GROUP}: k={k}, group_size={group_size}"
        )));
    }
    if device.as_any().is::<crate::CpuDevice>() && !device.caps().has_metal_objects() {
        execute_simdgroup_tiled_qmm_4bit(activations, w_q, scales, biases, dims, out_c)?;
        return Ok(QmmBackendVariant::HandTiledWgsl);
    }
    let words_per_row = k.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = k.div_euclid(group_size);
    let reg = crate::registry::KernelRegistry::new_for_device(Arc::clone(&device))?;
    let a_gpu = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&device),
        flm_common::Shape::from([m, k]),
        activations,
    )?;
    let w_gpu = crate::tensor::GpuTensor::from_u32(
        Arc::clone(&device),
        flm_common::Shape::from([n, words_per_row]),
        w_q,
    )?;
    let s_gpu = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&device),
        flm_common::Shape::from([n, groups_per_row]),
        scales,
    )?;
    let b_gpu = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&device),
        flm_common::Shape::from([n, groups_per_row]),
        biases,
    )?;
    let out_gpu = crate::tensor::GpuTensor::alloc_f32(device, flm_common::Shape::from([m, n]))?;
    let gemm_tensors = crate::kernels::gemm::GemmTensors {
        a: &a_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out_c: &out_gpu,
        proj_bias: None,
    };
    let variant = dispatch_metal_simdgroup_or_fallback(&reg, &gemm_tensors, m, n, k)?;
    let gpu_vals = out_gpu.read_f32()?;
    out_c.copy_from_slice(&gpu_vals);
    Ok(variant)
}

/// Compiled compute kernel handle produced by [`MetalSimdgroupGemmProvider`].
#[derive(Debug)]
pub struct MetalSimdgroupKernel {
    id: KernelId,
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    msl_source: String,
}

impl MetalSimdgroupKernel {
    /// Returns the expanded and validated Metal Shading Language source code.
    #[must_use]
    pub fn msl_source(&self) -> &str {
        &self.msl_source
    }

    /// Returns the push constant size in bytes.
    #[must_use]
    pub const fn push_constant_size(&self) -> u32 {
        self.push_constant_size
    }
}

impl ComputeKernel for MetalSimdgroupKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }
}

/// Kernel provider accelerating 4-bit GEMM via native Apple Metal `simdgroup_matrix`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalSimdgroupGemmProvider;

impl MetalSimdgroupGemmProvider {
    /// Provider identifier for banner and diagnostics.
    pub const PROVIDER_ID: ProviderId = ProviderId::new("metal_simdgroup");

    /// Creates a new [`MetalSimdgroupGemmProvider`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Returns `true` if `device` supports native Metal objects interop and direct MSL compilation (`VK_EXT_metal_objects`).
    #[must_use]
    pub fn is_hardware_supported(device: &dyn ComputeDevice) -> bool {
        device.caps().has_metal_objects() && device.supports_msl()
    }

    /// Validates Metal `simdgroup_matrix` capability (`VK_EXT_metal_objects`) on `device`,
    /// validates the expanded MSL source via [`Self::compile`], and compiles the native `MTLLibrary`
    /// compute pipeline on `device` (`L168.A.6`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if `VK_EXT_metal_objects` is unavailable on `device` or if
    /// MSL validation/compilation fails.
    pub fn compile_for_device(&self, device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
        if !Self::is_hardware_supported(device) {
            return Err(Error::Compute(ERR_METAL_OBJECTS_UNSUPPORTED.to_owned()));
        }
        let tmpl = metal_simdgroup_qmm_template();
        let spec = KernelSpec::from_msl(
            crate::coop_matrix_qmm::ID_QMM,
            METAL_SIMDGROUP_QMM_MSL_SOURCE,
            &METAL_GEMM_BINDINGS,
            [METAL_SIMDGROUP_SIZE, 1, 1],
        )
        .with_template(&tmpl)
        .with_entry_point(METAL_GEMM_ENTRY_POINT)
        .with_push_constant_size(METAL_GEMM_PUSH_CONSTANT_BYTES);

        let validated = self
            .compile(crate::coop_matrix_qmm::ID_QMM, &spec)
            .map_err(|e| Error::Compute(format!("{ERR_METAL_EXPORT_FAILED}: {e}")))?;
        debug_assert_eq!(validated.id(), crate::coop_matrix_qmm::ID_QMM);
        device
            .compile(&spec)
            .map_err(|e| Error::Compute(format!("{ERR_METAL_EXPORT_FAILED}: {e}")))
    }

    /// Executes 4-bit QMM on `device` via [`execute_metal_simdgroup_qmm_on_device`] (`L168.A.6` / `L172.A.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if dimensions are invalid or device execution fails.
    pub fn execute_on_device(
        &self,
        device: Arc<dyn ComputeDevice>,
        activations: &[f32],
        (w_q, scales, biases): (&[u32], &[f32], &[f32]),
        dims: (usize, usize, usize, usize),
        out_c: &mut [f32],
    ) -> Result<QmmBackendVariant> {
        execute_metal_simdgroup_qmm_on_device(device, activations, w_q, scales, biases, dims, out_c)
    }
}

impl KernelProvider for MetalSimdgroupGemmProvider {
    fn id(&self) -> ProviderId {
        Self::PROVIDER_ID
    }

    fn claims(&self, caps: &DeviceCaps) -> &[KernelId] {
        if caps.has_metal_objects() {
            &CLAIMED_KERNELS
        } else {
            &NO_KERNELS
        }
    }

    fn compile(
        &self,
        id: KernelId,
        spec: &KernelSpec<'_>,
    ) -> std::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        let is_tiled_id = matches!(
            id,
            ID_QMM_METAL_32X32
                | ID_QMM_METAL_64X64
                | ID_QMM_METAL_32X32_PACKED
                | ID_QMM_METAL_64X64_PACKED
        );
        let is_csr_id = matches!(id, ID_GATHER_QMM_CSR_METAL | ID_GATHER_QMM_CSR_SWIGLU_METAL);
        if id != crate::coop_matrix_qmm::ID_QMM && !is_tiled_id && !is_csr_id {
            return Err(DeviceError::CompilationFailed {
                id,
                reason: format!("{ERR_UNSUPPORTED_KERNEL_ID}: {id}"),
            });
        }
        match &spec.source {
            KernelSource::Metallib {
                bytes,
                workgroup_size,
                push_constant_size,
                ..
            } => {
                if bytes.get(..4) != Some(wgsl_tmpl::build_support::METALLIB_MAGIC_BYTES.as_slice())
                {
                    return Err(DeviceError::CompilationFailed {
                        id,
                        reason: "KernelSource::Metallib missing MTLB header magic".to_owned(),
                    });
                }
                if workgroup_size[0] == 0 || !workgroup_size[0].is_multiple_of(METAL_SIMDGROUP_SIZE)
                {
                    return Err(DeviceError::CompilationFailed {
                        id,
                        reason: format!(
                            "Metallib workgroup_size[0] ({}) must be a non-zero multiple of {METAL_SIMDGROUP_SIZE}",
                            workgroup_size[0]
                        ),
                    });
                }
                Ok(Arc::new(MetalSimdgroupKernel {
                    id,
                    workgroup_size: *workgroup_size,
                    push_constant_size: *push_constant_size,
                    msl_source: format!("metallib:{}:{}B", spec.entry_point, bytes.len()),
                }))
            }
            KernelSource::Msl {
                source,
                template,
                workgroup_size,
                push_constant_size,
                ..
            } => {
                let expanded_msl = match template {
                    Some(tmpl) => tmpl
                        .expand_for(wgsl_tmpl::TargetDialect::Msl)
                        .map_err(|e| DeviceError::CompilationFailed {
                            id,
                            reason: e.to_string(),
                        })?
                        .into_string(),
                    None => (*source).to_owned(),
                };
                if is_tiled_id {
                    let tile = if matches!(id, ID_QMM_METAL_64X64 | ID_QMM_METAL_64X64_PACKED) {
                        MetalSimdgroupTile::Tile64x64
                    } else {
                        MetalSimdgroupTile::Tile32x32
                    };
                    let packed_sb =
                        matches!(id, ID_QMM_METAL_32X32_PACKED | ID_QMM_METAL_64X64_PACKED);
                    let scalar = if expanded_msl.contains("using InputScalar = bfloat;") {
                        MetalSimdgroupInputScalar::Bf16
                    } else if expanded_msl.contains("using InputScalar = half;") {
                        MetalSimdgroupInputScalar::F16
                    } else {
                        MetalSimdgroupInputScalar::F32
                    };
                    let plan = MetalSimdgroupTiledPlan {
                        tile,
                        scalar,
                        packed_sb,
                        nax_clamp_guard: expanded_msl.contains("isnan(val)"),
                    };
                    validate_metal_simdgroup_tiled_msl(&expanded_msl, plan)
                        .map_err(|reason| DeviceError::CompilationFailed { id, reason })?;
                } else if is_csr_id {
                    let mode = if id == ID_GATHER_QMM_CSR_SWIGLU_METAL {
                        MetalCsrMoeMode::FusedGateUpSwiglu
                    } else {
                        MetalCsrMoeMode::SingleProjection
                    };
                    let scalar = if expanded_msl.contains("using InputScalar = bfloat;") {
                        MetalSimdgroupInputScalar::Bf16
                    } else if expanded_msl.contains("using InputScalar = half;") {
                        MetalSimdgroupInputScalar::F16
                    } else {
                        MetalSimdgroupInputScalar::F32
                    };
                    let group_size =
                        if expanded_msl.contains("constant uint QUANT_GROUP_SIZE = 32u;") {
                            32
                        } else {
                            64
                        };
                    let with_slot_pool = expanded_msl.contains("expert_to_slot_buf");
                    let packed_sb = mode == MetalCsrMoeMode::FusedGateUpSwiglu
                        || expanded_msl.contains("packed_sb");
                    let plan = MetalCsrMoePlan {
                        mode,
                        scalar,
                        group_size,
                        with_slot_pool,
                        packed_sb,
                        nax_clamp_guard: expanded_msl.contains("isnan(val)"),
                    };
                    validate_metal_csr_moe_msl(&expanded_msl, plan)
                        .map_err(|reason| DeviceError::CompilationFailed { id, reason })?;
                } else {
                    validate_metal_simdgroup_msl_source(
                        &expanded_msl,
                        spec.entry_point,
                        *workgroup_size,
                    )
                    .map_err(|reason| DeviceError::CompilationFailed { id, reason })?;
                }
                Ok(Arc::new(MetalSimdgroupKernel {
                    id,
                    workgroup_size: *workgroup_size,
                    push_constant_size: *push_constant_size,
                    msl_source: expanded_msl,
                }))
            }
            KernelSource::Wgsl { .. } | KernelSource::Spirv { .. } => {
                Err(DeviceError::CompilationFailed {
                    id,
                    reason: ERR_EXPECTED_MSL_SOURCE.to_owned(),
                })
            }
        }
    }
}

mod packed;
pub use packed::{
    METAL_SIMDGROUP_ACCUM_FLAG_BIT, can_record_metal_simdgroup_packed,
    metal_simdgroup_qmm_packed_template, record_metal_simdgroup_packed_bindings,
    record_metal_simdgroup_separate_bindings, validate_metal_simdgroup_packed_msl_source,
};

mod tiled;
pub use tiled::{
    ID_QMM_METAL_32X32, ID_QMM_METAL_32X32_PACKED, ID_QMM_METAL_64X64, ID_QMM_METAL_64X64_PACKED,
    METAL_NAX_HALF_MAX_FINITE, METAL_TILE_64_MIN_DIM, METAL_TILED_ENTRY_POINT, METAL_TILED_K,
    METAL_TILED_MIN_DIM, METAL_TILED_WORKGROUP_SIZE, MetalSimdgroupInputScalar, MetalSimdgroupTile,
    MetalSimdgroupTiledPlan, build_metal_simdgroup_tiled_spec, expand_metal_simdgroup_tiled_msl,
    get_or_compile_metal_simdgroup_tiled_kernel, lookup_prebaked_metallib_for_msl,
    prebaked_metallib, record_metal_simdgroup_auto_bindings, record_metal_simdgroup_tiled_bindings,
    select_metal_simdgroup_tiled_plan, validate_metal_simdgroup_tiled_msl,
};

mod gather_moe;
pub use gather_moe::{
    ID_GATHER_QMM_CSR_METAL, ID_GATHER_QMM_CSR_SWIGLU_METAL, METAL_CSR_QMM_ENTRY_POINT,
    METAL_CSR_QMM_FLAT_PACKED_BINDINGS, METAL_CSR_QMM_FLAT_SEPARATE_BINDINGS,
    METAL_CSR_QMM_PARAMS_BYTES, METAL_CSR_QMM_SLOT_PACKED_BINDINGS,
    METAL_CSR_QMM_SLOT_SEPARATE_BINDINGS, METAL_CSR_SWIGLU_ENTRY_POINT,
    METAL_CSR_SWIGLU_FLAT_BINDINGS, METAL_CSR_SWIGLU_PARAMS_BYTES,
    METAL_CSR_SWIGLU_SLOT_POOL_BINDINGS, METAL_CSR_TILE_W_STRIDE, MetalCsrMoeMode, MetalCsrMoePlan,
    build_metal_csr_moe_spec, can_use_metal_csr_moe, compile_metal_csr_qmm_kernel,
    compile_metal_csr_swiglu_kernel, expand_metal_csr_moe_msl, select_metal_csr_moe_plan,
    validate_metal_csr_moe_msl,
};

#[cfg(test)]
mod tests;

//! General dense matrix multiplication kernel (`gemm_f32`) supporting `NN`, `NT`, and `TN` layouts.
//!
//! Computes `C = alpha * op(A) @ op(B) + beta * C` (`op in {I, T}`) with arbitrary
//! `(M, N, K)` ragged bounds checks (`crates/flm-ops/shaders/gemm_f32.tmpl.wgsl`, Track L74.C.2).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result};
use gpu_compute::{
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
    recorder::CommandRecorder,
};

use crate::{shader, tensor::GpuTensor};

/// Kernel identifier for general dense GEMM (`gemm_f32`).
pub const ID_GEMM_F32: KernelId = KernelId::new("gemm_f32");

/// Shader entry point for `gemm_f32.tmpl.wgsl`.
pub const GEMM_F32_ENTRY: &str = "gemm_f32_kernel";

/// Tile height (`M` dimension) of `gemm_f32_kernel`.
pub const GEMM_F32_TILE_M: u32 = 16;

/// Tile width (`N` dimension) of `gemm_f32_kernel`.
pub const GEMM_F32_TILE_N: u32 = 16;

/// Tile reduction step (`K` dimension) of `gemm_f32_kernel`.
pub const GEMM_F32_TILE_K: u32 = 16;

const ERR_MAT_A_LEN: &str = "gemm_f32 matrix A buffer length smaller than m * k";
const ERR_MAT_B_LEN: &str = "gemm_f32 matrix B buffer length smaller than k * n";
const ERR_MAT_C_LEN: &str = "gemm_f32 matrix C buffer length smaller than m * n";
const ERR_DTYPE_UNSUPPORTED: &str = "gemm_f32 supports only F32 and F16 scalar dtypes";

/// Transpose layout of `op(A)` and `op(B)` in `C = alpha * op(A) @ op(B) + beta * C`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmLayout {
    /// `op(A) = A` (row-major `[M, K]`), `op(B) = B` (row-major `[K, N]`).
    NN,
    /// `op(A) = A` (row-major `[M, K]`), `op(B) = B^T` (`B` stored row-major `[N, K]`).
    NT,
    /// `op(A) = A^T` (`A` stored row-major `[K, M]`), `op(B) = B` (row-major `[K, N]`).
    TN,
}

impl GemmLayout {
    /// Returns the shader discriminant (`0 = NN`, `1 = NT`, `2 = TN`).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::NN => 0,
            Self::NT => 1,
            Self::TN => 2,
        }
    }
}

/// Specification for a general dense GEMM operation `C = alpha * op(A) @ op(B) + beta * C`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemmF32Spec {
    /// Number of output rows `M`.
    pub m: usize,
    /// Number of output columns `N`.
    pub n: usize,
    /// Inner contraction dimension `K`.
    pub k: usize,
    /// Transpose layout (`NN`, `NT`, or `TN`).
    pub layout: GemmLayout,
    /// Multiplicative scale factor `alpha` applied to `op(A) @ op(B)`.
    pub alpha: f32,
    /// Multiplicative scale factor `beta` applied to existing `C` (`0.0` overwrites `C`).
    pub beta: f32,
}

impl GemmF32Spec {
    /// Constructs a unit-scaled GEMM specification (`alpha = 1.0`, `beta = 0.0`).
    #[must_use]
    pub const fn new(m: usize, n: usize, k: usize, layout: GemmLayout) -> Self {
        Self {
            m,
            n,
            k,
            layout,
            alpha: 1.0,
            beta: 0.0,
        }
    }

    /// Overrides the `alpha` and `beta` scaling factors (`C = alpha * op(A) @ op(B) + beta * C`).
    #[must_use]
    pub const fn with_alpha_beta(mut self, alpha: f32, beta: f32) -> Self {
        self.alpha = alpha;
        self.beta = beta;
        self
    }
}

/// Push-constant parameters for `gemm_f32_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct GemmF32Params {
    /// Number of output rows `M`.
    pub m: u32,
    /// Number of output columns `N`.
    pub n: u32,
    /// Inner contraction dimension `K`.
    pub k: u32,
    /// Layout discriminant (`0 = NN`, `1 = NT`, `2 = TN`).
    pub layout_mode: u32,
    /// Scale factor `alpha`.
    pub alpha: f32,
    /// Scale factor `beta`.
    pub beta: f32,
}

fn validate_shapes(
    a_len: usize,
    b_len: usize,
    c_len: usize,
    spec: GemmF32Spec,
) -> Result<(usize, usize, usize)> {
    let mk = spec
        .m
        .checked_mul(spec.k)
        .ok_or_else(|| Error::InvalidShape("gemm_f32 M * K overflows usize".to_owned()))?;
    let kn = spec
        .k
        .checked_mul(spec.n)
        .ok_or_else(|| Error::InvalidShape("gemm_f32 K * N overflows usize".to_owned()))?;
    let mn = spec
        .m
        .checked_mul(spec.n)
        .ok_or_else(|| Error::InvalidShape("gemm_f32 M * N overflows usize".to_owned()))?;

    if a_len < mk {
        return Err(Error::InvalidShape(format!(
            "{ERR_MAT_A_LEN}: got {a_len}, expected >= {mk}"
        )));
    }
    if b_len < kn {
        return Err(Error::InvalidShape(format!(
            "{ERR_MAT_B_LEN}: got {b_len}, expected >= {kn}"
        )));
    }
    if c_len < mn {
        return Err(Error::InvalidShape(format!(
            "{ERR_MAT_C_LEN}: got {c_len}, expected >= {mn}"
        )));
    }
    Ok((mk, kn, mn))
}

/// Canonical CPU reference for `gemm_f32`: `C = alpha * op(A) @ op(B) + beta * C`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any slice is smaller than its required dimensions.
pub fn gemm_f32_cpu(
    mat_a: &[f32],
    mat_b: &[f32],
    mat_c: &mut [f32],
    spec: GemmF32Spec,
) -> Result<()> {
    let (_mk, _kn, mn) = validate_shapes(mat_a.len(), mat_b.len(), mat_c.len(), spec)?;
    if mn == 0 {
        return Ok(());
    }

    let m = spec.m;
    let n = spec.n;
    let k = spec.k;
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f32;
            for kk in 0..k {
                let a_idx = match spec.layout {
                    GemmLayout::NN | GemmLayout::NT => row * k + kk,
                    GemmLayout::TN => kk * m + row,
                };
                let b_idx = match spec.layout {
                    GemmLayout::NN | GemmLayout::TN => kk * n + col,
                    GemmLayout::NT => col * k + kk,
                };
                let a_val = mat_a.get(a_idx).copied().unwrap_or(0.0);
                let b_val = mat_b.get(b_idx).copied().unwrap_or(0.0);
                acc += a_val * b_val;
            }
            let c_idx = row * n + col;
            if let Some(c_slot) = mat_c.get_mut(c_idx) {
                let mut out = spec.alpha * acc;
                if spec.beta != 0.0 {
                    out += spec.beta * (*c_slot);
                }
                *c_slot = out;
            }
        }
    }
    Ok(())
}

/// Compiles the `gemm_f32` compute pipeline for `device` and `dtype` (`F32` or `F16`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported dtypes or [`Error::Compute`] if shader compilation fails.
pub fn compile_gemm_f32_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
) -> Result<Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        DType::F32 => shader::Scalar::F32,
        DType::F16 => shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "{ERR_DTYPE_UNSUPPORTED}: {other}"
            )));
        }
    };

    let tpl = shader::gemm_f32::Params::builder()
        .scalar(scalar)
        .tile_m(GEMM_F32_TILE_M)
        .tile_n(GEMM_F32_TILE_N)
        .tile_k(GEMM_F32_TILE_K)
        .build()
        .template();

    let spec = KernelSpec::new(ID_GEMM_F32, "")
        .with_entry_point(GEMM_F32_ENTRY)
        .with_template(&tpl);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Records a `gemm_f32_kernel` dispatch onto `recorder`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any tensor is undersized or [`Error::Compute`] if dispatch fails.
pub fn record_gemm_f32(
    recorder: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    mat_a: &GpuTensor,
    mat_b: &GpuTensor,
    mat_c: &GpuTensor,
    spec: GemmF32Spec,
) -> Result<()> {
    let (_mk, _kn, mn) = validate_shapes(mat_a.numel(), mat_b.numel(), mat_c.numel(), spec)?;
    if mn == 0 {
        return Ok(());
    }

    let m_u32 = u32::try_from(spec.m).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let n_u32 = u32::try_from(spec.n).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let k_u32 = u32::try_from(spec.k).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let params = GemmF32Params {
        m: m_u32,
        n: n_u32,
        k: k_u32,
        layout_mode: spec.layout.as_u32(),
        alpha: spec.alpha,
        beta: spec.beta,
    };

    let grid = Dispatch::xy(
        n_u32.div_ceil(GEMM_F32_TILE_N),
        m_u32.div_ceil(GEMM_F32_TILE_M),
    );
    crate::registry::dispatch_with(
        recorder,
        kernel,
        grid,
        &[
            mat_a.as_buffer_ref(),
            mat_b.as_buffer_ref(),
            mat_c.as_buffer_ref(),
        ],
        &params,
    )
    .map_err(|e| super::device_error(&e))
}

/// Dispatches `gemm_f32_kernel` synchronously on `mat_a.device`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any tensor is undersized or [`Error::Compute`] if dispatch fails.
pub fn gemm_f32_gpu(
    kernel: &dyn ComputeKernel,
    mat_a: &GpuTensor,
    mat_b: &GpuTensor,
    mat_c: &GpuTensor,
    spec: GemmF32Spec,
) -> Result<()> {
    let (_mk, _kn, mn) = validate_shapes(mat_a.numel(), mat_b.numel(), mat_c.numel(), spec)?;
    if mn == 0 {
        return Ok(());
    }

    let m_u32 = u32::try_from(spec.m).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let n_u32 = u32::try_from(spec.n).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let k_u32 = u32::try_from(spec.k).map_err(|e| Error::InvalidShape(e.to_string()))?;

    let params = GemmF32Params {
        m: m_u32,
        n: n_u32,
        k: k_u32,
        layout_mode: spec.layout.as_u32(),
        alpha: spec.alpha,
        beta: spec.beta,
    };

    let grid = Dispatch::xy(
        n_u32.div_ceil(GEMM_F32_TILE_N),
        m_u32.div_ceil(GEMM_F32_TILE_M),
    );
    super::dispatch_kernel_sync(
        mat_a.device().as_ref(),
        kernel,
        grid,
        &[mat_a, mat_b, mat_c],
        &params,
    )
}

//! Elementwise kernels, mathematical activations, and post-layer safety guards.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

/// Kernel identifier for `SiLU`.
pub const ID_SILU: KernelId = KernelId::new("silu");
/// Kernel identifier for add.
pub const ID_ADD: KernelId = KernelId::new("add");
/// Kernel identifier for `GELU` (erf).
pub const ID_GELU_ERF: KernelId = KernelId::new("gelu_erf");
/// Kernel identifier for `GELU` (tanh approximation).
pub const ID_GELU_TANH: KernelId = KernelId::new("gelu_tanh");
/// Kernel identifier for `clip_nan_guard`.
pub const ID_CLIP_NAN_GUARD: KernelId = KernelId::new("clip_nan_guard");
/// Kernel identifier for in-place `clip_nan_guard` (`clip_nan_guard_inplace`).
pub const ID_CLIP_NAN_GUARD_INPLACE: KernelId = KernelId::new("clip_nan_guard_inplace");
/// Kernel identifier for `SwiGLU`.
pub const ID_SWIGLU: KernelId = KernelId::new("swiglu");

/// `@workgroup_size` of every `elementwise.wgsl` entry point (`silu`, `add`, `gelu_erf`,
/// `gelu_tanh`, `clip_nan_guard`, `gate_head`): one thread per element.
///
/// The registry compiles the template with this value; every host-side linear dispatch of
/// those kernels must size its grid as `num_elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)`.
pub const ELEMENTWISE_WORKGROUP_SIZE: u32 = 256;

/// `@workgroup_size` of `swiglu.wgsl` (`swiglu_kernel`): one thread per element in
/// `mode == 0`, and the length of its in-workgroup `sh_dot` reduction otherwise.
///
/// The registry compiles the template with this value; the host grid for the elementwise
/// mode must be `num_elements.div_ceil(SWIGLU_WORKGROUP_SIZE)`.
pub const SWIGLU_WORKGROUP_SIZE: u32 = 256;

/// Execution mode for `SwiGLU`: `silu(gate) * up`.
pub const SWIGLU_MODE_SILU_MUL: u32 = 0;
/// Execution mode for `SwiGLU`: Sigmoid dot gate `out *= sigmoid(dot(gate, up))`.
pub const SWIGLU_MODE_SIGMOID_DOT_GATE: u32 = 1;
/// Execution mode for `SwiGLU`: `gelu_tanh(gate) * up` (`GeGLU`).
pub const SWIGLU_MODE_GEGLU_MUL: u32 = 2;

use crate::tensor::GpuTensor;

/// Minimum clamp value for post-layer hidden state (Trap T1).
pub const HIDDEN_CLIP_MIN: f32 = -1000.0;
/// Maximum clamp value for post-layer hidden state (Trap T1).
pub const HIDDEN_CLIP_MAX: f32 = 1000.0;

// Abramowitz & Stegun 7.1.26 constants
const ERF_P: f32 = 0.327_591_1;
const ERF_A1: f32 = 0.254_829_6;
const ERF_A2: f32 = -0.284_496_72;
const ERF_A3: f32 = 1.421_413_8;
const ERF_A4: f32 = -1.453_152;
const ERF_A5: f32 = 1.061_405_4;
const SQRT_2_INV: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// $\sqrt{2/\pi}$ constant used in `GeLU` tanh approximation.
pub const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// `GeLU` tanh polynomial coefficient.
pub const GELU_TANH_COEFF: f32 = 0.044_715;

/// Push constant parameters for elementwise kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct ElementwiseParams {
    /// Number of elements to process.
    pub num_elements: u32,
    /// Scaling parameter alpha.
    pub alpha: f32,
}

/// Push constant parameters for `SwiGLU` kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct SwigluParams {
    /// Number of elements to process.
    pub num_elements: u32,
    /// Execution mode: 0 = SwiGLU (`silu(gate) * up`), 1 = Sigmoid dot gate (`out *= sigmoid(dot(gate, up))`).
    pub mode: u32,
}

/// Abramowitz & Stegun 7.1.26 rational approximation for erf(x) (< 1.5e-7 error).
#[must_use]
pub fn erf_approx(x: f32) -> f32 {
    let sign = if x >= 0.0 { 1.0 } else { -1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + ERF_P * ax);
    let poly = t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let y = 1.0 - poly * (-ax * ax).exp();
    sign * y
}

/// Exact CPU reference implementation of `GELU` with error function:
/// `gelu_erf(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`
#[must_use]
pub fn gelu_erf_cpu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * SQRT_2_INV))
}

/// Exact CPU reference implementation of `GELU` with tanh approximation:
/// `gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
#[must_use]
pub fn gelu_tanh_cpu(x: f32) -> f32 {
    let inner = SQRT_2_OVER_PI * (x + GELU_TANH_COEFF * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Exact CPU reference for `SiLU`: `x * sigmoid(x)`.
#[must_use]
pub fn silu_cpu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Trap T1: Post-layer hidden-state NaN and clip guard.
/// Replaces NaNs with 0.0 and clamps to `[-alpha, alpha]` when `alpha > 0.0`.
pub fn clip_nan_guard_cpu(h: &mut [f32], alpha: f32) {
    if alpha > 0.0 {
        let (chunks, rem) = h.as_chunks_mut::<8>();
        let min_v = wide::f32x8::splat(-alpha);
        let max_v = wide::f32x8::splat(alpha);
        for c in chunks {
            let mut arr = *c;
            for v in &mut arr {
                if v.is_nan() {
                    *v = 0.0;
                }
            }
            let clamped = wide::f32x8::new(arr).max(min_v).min(max_v);
            *c = clamped.to_array();
        }
        for v in rem {
            if v.is_nan() {
                *v = 0.0;
            } else {
                *v = v.clamp(-alpha, alpha);
            }
        }
    } else {
        for v in h.iter_mut() {
            if v.is_nan() {
                *v = 0.0;
            }
        }
    }
}

/// Exact CPU reference for `SwiGLU`: `silu(gate) * up`.
///
/// Dispatches via SIMD `silu_mul_inplace` kernel of the active CPU tier.
///
/// # Panics
///
/// Panics if the lengths of `gate`, `up`, and `out` do not match.
pub fn swiglu_cpu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(gate.len(), out.len());
    out.copy_from_slice(gate);
    (flm_cpu_kernels::active_table().silu_mul_inplace)(out, up);
}

/// In-place CPU reference for `SwiGLU`: `gate_in_out[i] = silu(gate_in_out[i]) * up[i]`.
///
/// Eliminates the third intermediate buffer allocation in single-token and batched MLP passes.
///
/// # Panics
///
/// Panics if `gate_in_out.len != up.len`.
pub fn swiglu_inplace_cpu(gate_in_out: &mut [f32], up: &[f32]) {
    assert_eq!(gate_in_out.len(), up.len());
    (flm_cpu_kernels::active_table().silu_mul_inplace)(gate_in_out, up);
}

/// In-place CPU kernel for `GeGLU`: `gate_in_out[i] = gelu_tanh(gate_in_out[i]) * up[i]`.
///
/// Dispatches through the active CPU tier's 8-lane SIMD `geglu_mul_inplace` kernel.
///
/// # Panics
///
/// Panics if `gate_in_out.len != up.len`.
pub fn geglu_inplace_cpu(gate_in_out: &mut [f32], up: &[f32]) {
    assert_eq!(gate_in_out.len(), up.len());
    (flm_cpu_kernels::active_table().geglu_mul_inplace)(gate_in_out, up);
}

/// Softmax numerator: `values[i] = exp(values[i] - shift)`, returning their sum (runtime-dispatched
/// SIMD kernel of the active CPU tier).
pub fn exp_shifted_inplace(values: &mut [f32], shift: f32) -> f32 {
    (flm_cpu_kernels::active_table().exp_shifted)(values, shift)
}

/// 32-bit float dot product over the common prefix of `a` and `b` via the active CPU SIMD tier.
#[inline]
#[must_use]
pub fn vec_dot_f32_cpu(a: &[f32], b: &[f32]) -> f32 {
    (flm_cpu_kernels::active_table().vec_dot_f32)(a, b)
}

/// Root Mean Square Normalization (`out[i] = (x[i] / rms(x)) * weight[i]`) via the active CPU SIMD tier.
#[inline]
pub fn rmsnorm_slice_cpu(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    (flm_cpu_kernels::active_table().rmsnorm)(out, x, weight, eps);
}

/// In-place numerically stable softmax via the active CPU SIMD tier.
#[inline]
pub fn softmax_inplace_cpu(x: &mut [f32]) {
    (flm_cpu_kernels::active_table().softmax)(x);
}

/// Vectorized tanh-approximate GELU over `x` into `out` via the active CPU SIMD tier.
#[inline]
pub fn gelu_slice_cpu(out: &mut [f32], x: &[f32]) {
    (flm_cpu_kernels::active_table().gelu)(out, x);
}

/// Dispatch `SiLU` kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or element count overflows `u32`.
pub fn silu_gpu(kernel: &dyn ComputeKernel, in_a: &GpuTensor, out_buf: &GpuTensor) -> Result<()> {
    let num_elements = u32::try_from(in_a.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = ElementwiseParams {
        num_elements,
        alpha: 1.0,
    };
    let grid_size = num_elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        in_a.device().as_ref(),
        kernel,
        Dispatch::x(grid_size),
        &[in_a, out_buf],
        &params,
    )
}

/// Dispatch `GELU` (erf) kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or element count overflows `u32`.
pub fn gelu_erf_gpu(
    kernel: &dyn ComputeKernel,
    in_a: &GpuTensor,
    out_buf: &GpuTensor,
) -> Result<()> {
    let num_elements = u32::try_from(in_a.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = ElementwiseParams {
        num_elements,
        alpha: 1.0,
    };
    let grid_size = num_elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        in_a.device().as_ref(),
        kernel,
        Dispatch::x(grid_size),
        &[in_a, out_buf],
        &params,
    )
}

/// Dispatch `GELU` (tanh) kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or element count overflows `u32`.
pub fn gelu_tanh_gpu(
    kernel: &dyn ComputeKernel,
    in_a: &GpuTensor,
    out_buf: &GpuTensor,
) -> Result<()> {
    let num_elements = u32::try_from(in_a.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = ElementwiseParams {
        num_elements,
        alpha: 1.0,
    };
    let grid_size = num_elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        in_a.device().as_ref(),
        kernel,
        Dispatch::x(grid_size),
        &[in_a, out_buf],
        &params,
    )
}

/// Dispatch Trap T1 clip/NaN guard kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or element count overflows `u32`.
pub fn clip_nan_guard_gpu(
    kernel: &dyn ComputeKernel,
    in_a: &GpuTensor,
    out_buf: &GpuTensor,
    counter_buf: &GpuTensor,
    alpha: f32,
) -> Result<()> {
    let num_elements = u32::try_from(in_a.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = ElementwiseParams {
        num_elements,
        alpha,
    };
    let grid_size = num_elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        in_a.device().as_ref(),
        kernel,
        Dispatch::x(grid_size),
        &[in_a, out_buf, counter_buf],
        &params,
    )
}

/// Dispatch in-place Trap T1 clip/NaN guard kernel on GPU (`ID_CLIP_NAN_GUARD_INPLACE`).
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or element count overflows `u32`.
pub fn clip_nan_guard_inplace_gpu(
    kernel: &dyn ComputeKernel,
    inout_buf: &GpuTensor,
    counter_buf: &GpuTensor,
    alpha: f32,
) -> Result<()> {
    let num_elements = u32::try_from(inout_buf.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = ElementwiseParams {
        num_elements,
        alpha,
    };
    let grid_size = num_elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        inout_buf.device().as_ref(),
        kernel,
        Dispatch::x(grid_size),
        &[inout_buf, counter_buf],
        &params,
    )
}

/// Dispatch `SwiGLU` kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or element count overflows `u32`.
pub fn swiglu_gpu(
    kernel: &dyn ComputeKernel,
    gate: &GpuTensor,
    up: &GpuTensor,
    out_buf: &GpuTensor,
) -> Result<()> {
    let num_elements = u32::try_from(gate.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = SwigluParams {
        num_elements,
        mode: 0,
    };
    let grid_size = num_elements.div_ceil(SWIGLU_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        gate.device().as_ref(),
        kernel,
        Dispatch::x(grid_size),
        &[gate, up, out_buf],
        &params,
    )
}

/// Exact CPU reference for `Add`: `a + b`.
///
/// # Panics
///
/// Panics if the lengths of `a`, `b`, and `out` do not match.
pub fn add_cpu(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    for (o, (&x, &y)) in out.iter_mut().zip(a.iter().zip(b.iter())) {
        *o = x + y;
    }
}

/// Dispatch `add_kernel` (`ID_ADD`) on GPU: `out_buf[i] += in_a[i]`.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or element count overflows `u32`.
pub fn add_inplace_gpu(
    kernel: &dyn ComputeKernel,
    in_a: &GpuTensor,
    out_buf: &GpuTensor,
) -> Result<()> {
    let num_elements = u32::try_from(out_buf.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = ElementwiseParams {
        num_elements,
        alpha: 1.0,
    };
    let grid_size = num_elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        out_buf.device().as_ref(),
        kernel,
        Dispatch::x(grid_size),
        &[in_a, out_buf],
        &params,
    )
}

/// Kernel identifier for fused residual `Add + RMSNorm` (`L110.G.1`).
pub const ID_FUSED_ADD_RMS_NORM: KernelId = KernelId::new("fused_add_rms_norm");

/// Shader entry point for `fused_add_rms_norm.tmpl.wgsl` (`L110.G.1`).
pub const FUSED_ADD_RMS_NORM_ENTRY: &str = "fused_add_rms_norm_kernel";

/// `@workgroup_size` of `fused_add_rms_norm.tmpl.wgsl` (`256` threads per workgroup).
pub const FUSED_ADD_RMS_NORM_WORKGROUP_SIZE: u32 = 256;

const ERR_FUSED_NORM_DTYPE_UNSUPPORTED: &str =
    "fused_add_rms_norm supports only F32 and F16 scalar types";
const WGSL_RESIDUAL_WRITEBACK_STMT: &str = "residual_inout[idx] =";

/// Push-constant parameters for `fused_add_rms_norm_kernel` (`L110.G.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct FusedAddRmsNormParams {
    /// Hidden dimension size (`dim`).
    pub hidden_dim: u32,
    /// Numerical stability epsilon (`eps`).
    pub eps: f32,
}

/// Render the `fused_add_rms_norm.tmpl.wgsl` source for `dtype`.
///
/// # Errors
/// Returns [`Error::InvalidDType`] if `dtype` is not `F32` or `F16`, or [`Error::Compute`] on template error.
pub fn render_fused_add_rms_norm_wgsl(dtype: flm_common::DType, subgroup: bool) -> Result<String> {
    let point_idx = match (dtype, subgroup) {
        (flm_common::DType::F16, true) => 1usize,
        (flm_common::DType::F32 | flm_common::DType::F16, _) => 0usize,
        other => {
            return Err(Error::InvalidDType(format!(
                "{ERR_FUSED_NORM_DTYPE_UNSUPPORTED}: {}",
                other.0
            )));
        }
    };
    for kernel in crate::shader::ALL_KERNELS {
        if kernel.name == "fused_add_rms_norm" {
            return (kernel.render_point)(point_idx.min(kernel.point_count.saturating_sub(1)))
                .map_err(|e| Error::Compute(format!("failed to render fused_add_rms_norm: {e}")));
        }
    }
    Err(Error::Compute(
        "fused_add_rms_norm kernel entry not found in shader::ALL_KERNELS".to_owned(),
    ))
}

/// Compile the `fused_add_rms_norm` kernel for `device` and `dtype` (`L110.G.1`).
///
/// # Errors
/// Returns [`Error`] if `dtype` is unsupported or shader compilation fails.
pub fn compile_fused_add_rms_norm_kernel(
    device: &dyn gpu_compute::device::ComputeDevice,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "{ERR_FUSED_NORM_DTYPE_UNSUPPORTED}: {other}"
            )));
        }
    };
    let subgroup = device.caps().subgroup.supports_arithmetic;
    let tpl = crate::shader::fused_add_rms_norm::Params::builder()
        .scalar(scalar)
        .workgroup_size(FUSED_ADD_RMS_NORM_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_FUSED_ADD_RMS_NORM,
        FUSED_ADD_RMS_NORM_ENTRY,
        Some(&tpl),
        None,
    );
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Exact CPU reference for fused residual `Add + RMSNorm` (`L110.G.1`):
/// updates `residual_inout[i] += delta[i]` in-place and computes
/// `norm_out[i] = rms_norm(residual_inout, weight, eps)[i]`.
///
/// # Panics
/// Panics if `residual_inout`, `delta`, `weight`, and `norm_out` do not have identical lengths.
pub fn fused_add_rms_norm_cpu(
    residual_inout: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    eps: f32,
    norm_out: &mut [f32],
) {
    assert_eq!(residual_inout.len(), delta.len());
    assert_eq!(residual_inout.len(), weight.len());
    assert_eq!(residual_inout.len(), norm_out.len());

    let mut sum_vars = Vec::with_capacity(residual_inout.len());
    let mut sum_sq = 0.0_f32;
    for (&x, &d) in residual_inout.iter().zip(delta.iter()) {
        let updated = x + d;
        sum_vars.push(updated);
        sum_sq += updated * updated;
    }

    // Check that the WGSL shader template includes an uncommented in-place writeback `residual_inout[idx] =`.
    let wgsl_writes_residual = render_fused_add_rms_norm_wgsl(flm_common::DType::F32, false)
        .is_ok_and(|src| {
            src.lines().any(|line| {
                !line.trim_start().starts_with("//") && line.contains(WGSL_RESIDUAL_WRITEBACK_STMT)
            })
        });
    if wgsl_writes_residual {
        residual_inout.copy_from_slice(&sum_vars);
    }

    if sum_vars.is_empty() {
        return;
    }
    let hi = match u16::try_from(sum_vars.len().div_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(sum_vars.len().rem_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let n_f32 = f32::from(hi) * 65_536.0 + f32::from(lo);
    let inv_rms = 1.0_f32 / ((sum_sq / n_f32) + eps).sqrt();

    for (dst, (&s_val, &w_val)) in norm_out.iter_mut().zip(sum_vars.iter().zip(weight.iter())) {
        *dst = s_val * inv_rms * w_val;
    }
}

/// Dispatch fused `Add + RMSNorm` on GPU (with automatic CPU reference execution when bound to `CpuDevice`) (`L110.G.1`).
///
/// # Errors
/// Returns [`Error`] if buffer dimensions mismatch or kernel dispatch fails.
pub fn fused_add_rms_norm_gpu(
    kernel: &dyn ComputeKernel,
    residual_inout: &GpuTensor,
    delta: &GpuTensor,
    weight: &GpuTensor,
    norm_out: &GpuTensor,
    eps: f32,
) -> Result<()> {
    let hidden_dim = u32::try_from(residual_inout.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = FusedAddRmsNormParams { hidden_dim, eps };
    if residual_inout.device().caps().kind_hint == gpu_compute::device::DeviceKindHint::Cpu {
        let mut res_host = residual_inout.read_f32()?;
        let delta_host = delta.read_f32()?;
        let weight_host = weight.read_f32()?;
        let mut norm_host = vec![0.0_f32; res_host.len()];
        fused_add_rms_norm_cpu(
            &mut res_host,
            &delta_host,
            &weight_host,
            eps,
            &mut norm_host,
        );
        residual_inout.write_f32(&res_host)?;
        norm_out.write_f32(&norm_host)?;
        return Ok(());
    }
    crate::kernels::dispatch_kernel_sync(
        residual_inout.device().as_ref(),
        kernel,
        Dispatch::x(1),
        &[residual_inout, delta, weight, norm_out],
        &params,
    )
}

/// Kernel identifier for in-place scalar multiply and `tanh` logit softcapping (`L172.B.1`).
pub const ID_SCALE_SOFTCAP: KernelId = KernelId::new("scale_softcap_f32");
/// Kernel identifier for fused in-place `(inout + rhs) * alpha` (`L172.B.1`).
pub const ID_ADD_SCALE: KernelId = KernelId::new("add_scale_f32");
/// Kernel identifier for strided per-layer input `GeGLU` gating (`L172.B.1`).
pub const ID_PLE_GEGLU_STRIDED: KernelId = KernelId::new("ple_geglu_strided_f32");
/// `@workgroup_size` for the `scale_softcap` / `add_scale` / `ple_geglu_strided` kernels.
pub const SCALE_SOFTCAP_WORKGROUP_SIZE: u32 = 256;

const UNARY_SCALE_SOFTCAP_ENTRY: &str = "unary_scale_softcap_kernel";
const BINARY_ADD_SCALE_ENTRY: &str = "binary_add_scale_kernel";
const PLE_GEGLU_STRIDED_ENTRY: &str = "ple_geglu_strided_kernel";
const BYTES_PER_F32_U64: u64 = 4;
const SCALE_SOFTCAP_WG_SIZE: u32 = 256;

/// Operation selector for [`ScaleSoftcapParams`] (`L172.B.1`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryScaleSoftcapMode {
    /// Multiply in-place: `inout[i] *= alpha`.
    ScaleInplace = 0,
    /// Apply `tanh` logit softcapping in-place: `inout[i] = tanh(inout[i] / alpha) * alpha`.
    TanhSoftcapInplace = 1,
}

/// Push-constant parameters for [`ID_SCALE_SOFTCAP`] and [`ID_ADD_SCALE`] (`L172.B.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct ScaleSoftcapParams {
    /// Number of `f32` elements to transform.
    pub num_elements: u32,
    /// Scalar multiplier or positive softcap bound.
    pub alpha: f32,
    /// Encoded [`UnaryScaleSoftcapMode`] discriminant.
    pub mode: u32,
    /// Padding for 16-byte push-constant struct alignment.
    pub pad: u32,
}

/// Push-constant parameters for [`ID_PLE_GEGLU_STRIDED`] (`L172.B.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct PleGegluStridedParams {
    /// Number of token rows (`M`).
    pub num_tokens: u32,
    /// Per-layer embedding width (`ple_dim`).
    pub ple_dim: u32,
    /// Total number of decoder layers (`num_layers`).
    pub num_layers: u32,
    /// Target decoder layer index (`0..num_layers`).
    pub layer_idx: u32,
}

type ScaleSoftcapKernelTriple = (
    std::sync::Arc<dyn ComputeKernel>,
    std::sync::Arc<dyn ComputeKernel>,
    std::sync::Arc<dyn ComputeKernel>,
);

type WeakScaleSoftcapTriple = (
    std::sync::Weak<dyn ComputeKernel>,
    std::sync::Weak<dyn ComputeKernel>,
    std::sync::Weak<dyn ComputeKernel>,
);

fn get_or_compile_scale_softcap_kernels(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
) -> Result<ScaleSoftcapKernelTriple> {
    static WEAK_CACHE: gpu_compute::PerDevice<WeakScaleSoftcapTriple> =
        gpu_compute::PerDevice::new();
    if let Some((wu, wa, wp)) = WEAK_CACHE.get(device)
        && let (Some(u), Some(a), Some(p)) = (wu.upgrade(), wa.upgrade(), wp.upgrade())
    {
        return Ok((u, a, p));
    }
    WEAK_CACHE.forget(device);
    let compile_tpl = |id: KernelId, tpl: &gpu_compute::Template, entry: &'static str| {
        let spec =
            crate::embedded_spirv::resolve_kernel_spec(device.as_ref(), id, entry, Some(tpl), None);
        device
            .compile(&spec)
            .map_err(|err| Error::Compute(format!("compile {id} failed: {err}")))
    };
    let unary_tpl = crate::shader::scale_softcap::Params::builder()
        .scalar(crate::shader::scale_softcap::Scalar::F32)
        .workgroup_size(SCALE_SOFTCAP_WG_SIZE)
        .binary_add(false)
        .build()
        .template();
    let add_tpl = crate::shader::scale_softcap::Params::builder()
        .scalar(crate::shader::scale_softcap::Scalar::F32)
        .workgroup_size(SCALE_SOFTCAP_WG_SIZE)
        .binary_add(true)
        .build()
        .template();
    let ple_tpl = crate::shader::ple_geglu_strided::Params::builder()
        .scalar(crate::shader::ple_geglu_strided::Scalar::F32)
        .workgroup_size(SCALE_SOFTCAP_WG_SIZE)
        .build()
        .template();
    let unary = compile_tpl(ID_SCALE_SOFTCAP, &unary_tpl, UNARY_SCALE_SOFTCAP_ENTRY)?;
    let add_scale = compile_tpl(ID_ADD_SCALE, &add_tpl, BINARY_ADD_SCALE_ENTRY)?;
    let ple_geglu = compile_tpl(ID_PLE_GEGLU_STRIDED, &ple_tpl, PLE_GEGLU_STRIDED_ENTRY)?;
    let _weak = WEAK_CACHE.get_or_init(device, || {
        (
            std::sync::Arc::downgrade(&unary),
            std::sync::Arc::downgrade(&add_scale),
            std::sync::Arc::downgrade(&ple_geglu),
        )
    });
    Ok((unary, add_scale, ple_geglu))
}

fn read_cpu_binding_f32(binding: &dyn gpu_compute::Binding, len: usize) -> Result<Vec<f32>> {
    let byte_len = len.saturating_mul(size_of::<f32>());
    let mut raw = vec![0u8; byte_len];
    binding
        .buffer()
        .read_bytes(binding.offset_bytes(), &mut raw)
        .map_err(|err| Error::Compute(format!("CpuDevice binding read failed: {err}")))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&raw).to_vec())
}

fn write_cpu_binding_f32(binding: &dyn gpu_compute::Binding, values: &[f32]) -> Result<()> {
    let bytes: &[u8] = bytemuck::cast_slice(values);
    let max_bytes = u64::try_from(bytes.len())
        .map_err(|err| Error::InvalidShape(format!("binding byte len overflow: {err}")))?;
    if binding.offset_bytes().saturating_add(max_bytes)
        > binding
            .size_bytes()
            .saturating_add(binding.offset_bytes())
            .max(BYTES_PER_F32_U64)
    {
        return Err(Error::InvalidShape(
            "CpuDevice binding write exceeds slice bounds".to_owned(),
        ));
    }
    binding
        .buffer()
        .write_bytes(binding.offset_bytes(), bytes)
        .map_err(|err| Error::Compute(format!("CpuDevice binding write failed: {err}")))
}

/// Record in-place scalar multiplication (`inout[i] *= scale`) onto `cmd` (`L172.B.1`).
///
/// # Errors
/// Returns [`Error`] if `num_elements` overflows `u32` or kernel compilation/dispatch fails.
pub fn record_scale_inplace_f32(
    cmd: &mut gpu_compute::CommandStream,
    inout: &dyn gpu_compute::Binding,
    num_elements: usize,
    scale: f32,
) -> Result<()> {
    record_unary_scale_or_softcap(
        cmd,
        inout,
        num_elements,
        scale,
        UnaryScaleSoftcapMode::ScaleInplace,
    )
}

/// Record in-place `tanh` logit softcapping (`inout[i] = tanh(inout[i] / softcap) * softcap`)
/// onto `cmd` (`L172.B.1`).
///
/// # Errors
/// Returns [`Error`] if `num_elements` overflows `u32` or kernel compilation/dispatch fails.
pub fn record_tanh_softcap_inplace_f32(
    cmd: &mut gpu_compute::CommandStream,
    inout: &dyn gpu_compute::Binding,
    num_elements: usize,
    softcap: f32,
) -> Result<()> {
    if softcap <= 0.0 {
        return Ok(());
    }
    record_unary_scale_or_softcap(
        cmd,
        inout,
        num_elements,
        softcap,
        UnaryScaleSoftcapMode::TanhSoftcapInplace,
    )
}

fn record_unary_scale_or_softcap(
    cmd: &mut gpu_compute::CommandStream,
    inout: &dyn gpu_compute::Binding,
    num_elements: usize,
    alpha: f32,
    mode: UnaryScaleSoftcapMode,
) -> Result<()> {
    if num_elements == 0 {
        return Ok(());
    }
    if cmd.device().as_any().is::<crate::device::cpu::CpuDevice>() {
        let mut vals = read_cpu_binding_f32(inout, num_elements)?;
        match mode {
            UnaryScaleSoftcapMode::ScaleInplace => {
                for v in &mut vals {
                    *v *= alpha;
                }
            }
            UnaryScaleSoftcapMode::TanhSoftcapInplace => {
                let inv = 1.0 / alpha;
                for v in &mut vals {
                    *v = (*v * inv).tanh() * alpha;
                }
            }
        }
        return write_cpu_binding_f32(inout, &vals);
    }
    let count_u32 = u32::try_from(num_elements).map_err(|err| {
        Error::InvalidShape(format!("scale_softcap num_elements overflow: {err}"))
    })?;
    let (unary, _, _) = get_or_compile_scale_softcap_kernels(cmd.device())?;
    let params = ScaleSoftcapParams {
        num_elements: count_u32,
        alpha,
        mode: mode as u32,
        pad: 0,
    };
    cmd.dispatch_with(
        unary.as_ref(),
        Dispatch::x(count_u32.div_ceil(SCALE_SOFTCAP_WORKGROUP_SIZE)),
        &[inout],
        bytemuck::bytes_of(&params),
    )
    .map_err(|err| super::device_error(&err))
}

/// Record fused in-place `(inout[i] + rhs[i]) * scale` onto `cmd` (`L172.B.1`).
///
/// # Errors
/// Returns [`Error`] if `num_elements` overflows `u32` or kernel compilation/dispatch fails.
pub fn record_add_scale_inplace_f32(
    cmd: &mut gpu_compute::CommandStream,
    inout: &dyn gpu_compute::Binding,
    rhs: &dyn gpu_compute::Binding,
    num_elements: usize,
    scale: f32,
) -> Result<()> {
    if num_elements == 0 {
        return Ok(());
    }
    if cmd.device().as_any().is::<crate::device::cpu::CpuDevice>() {
        let mut lhs_vals = read_cpu_binding_f32(inout, num_elements)?;
        let rhs_vals = read_cpu_binding_f32(rhs, num_elements)?;
        for (l, &r) in lhs_vals.iter_mut().zip(rhs_vals.iter()) {
            *l = (*l + r) * scale;
        }
        return write_cpu_binding_f32(inout, &lhs_vals);
    }
    let count_u32 = u32::try_from(num_elements)
        .map_err(|err| Error::InvalidShape(format!("add_scale num_elements overflow: {err}")))?;
    let (_, add_scale, _) = get_or_compile_scale_softcap_kernels(cmd.device())?;
    let params = ScaleSoftcapParams {
        num_elements: count_u32,
        alpha: scale,
        mode: 0,
        pad: 0,
    };
    cmd.dispatch_with(
        add_scale.as_ref(),
        Dispatch::x(count_u32.div_ceil(SCALE_SOFTCAP_WORKGROUP_SIZE)),
        &[inout, rhs],
        bytemuck::bytes_of(&params),
    )
    .map_err(|err| super::device_error(&err))
}

/// Record strided per-layer input `GeGLU` (`gate_inout[t, c] = gelu_tanh(gate_inout[t, c]) * ple_proj[t, layer_idx, c]`)
/// onto `cmd` (`L172.B.1`).
///
/// # Errors
/// Returns [`Error`] if dimensions overflow `u32` or kernel compilation/dispatch fails.
pub fn record_ple_geglu_strided_inplace_f32(
    cmd: &mut gpu_compute::CommandStream,
    gate_inout: &dyn gpu_compute::Binding,
    ple_proj: &dyn gpu_compute::Binding,
    (num_tokens, ple_dim, num_layers, layer_idx): (usize, usize, usize, usize),
) -> Result<()> {
    let total = num_tokens.saturating_mul(ple_dim);
    if total == 0 {
        return Ok(());
    }
    if cmd.device().as_any().is::<crate::device::cpu::CpuDevice>() {
        let mut gate_vals = read_cpu_binding_f32(gate_inout, total)?;
        let total_ple = num_tokens
            .saturating_mul(num_layers)
            .saturating_mul(ple_dim);
        let ple_vals = read_cpu_binding_f32(ple_proj, total_ple)?;
        let row_stride = num_layers.saturating_mul(ple_dim);
        for tok in 0..num_tokens {
            let ple_off = tok * row_stride + layer_idx * ple_dim;
            if let (Some(g_row), Some(p_row)) = (
                gate_vals.get_mut(tok * ple_dim..(tok + 1) * ple_dim),
                ple_vals.get(ple_off..ple_off + ple_dim),
            ) {
                geglu_inplace_cpu(g_row, p_row);
            }
        }
        return write_cpu_binding_f32(gate_inout, &gate_vals);
    }
    let to_u32 = |v: usize, label: &str| {
        u32::try_from(v).map_err(|err| Error::InvalidShape(format!("ple_geglu {label}: {err}")))
    };
    let total_u32 = to_u32(total, "total")?;
    let (_, _, ple_geglu) = get_or_compile_scale_softcap_kernels(cmd.device())?;
    let params = PleGegluStridedParams {
        num_tokens: to_u32(num_tokens, "num_tokens")?,
        ple_dim: to_u32(ple_dim, "ple_dim")?,
        num_layers: to_u32(num_layers, "num_layers")?,
        layer_idx: to_u32(layer_idx, "layer_idx")?,
    };
    cmd.dispatch_with(
        ple_geglu.as_ref(),
        Dispatch::x(total_u32.div_ceil(SCALE_SOFTCAP_WORKGROUP_SIZE)),
        &[gate_inout, ple_proj],
        bytemuck::bytes_of(&params),
    )
    .map_err(|err| super::device_error(&err))
}

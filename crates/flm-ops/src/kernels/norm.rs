//! Normalization kernels (`RMSNorm` and Gated `RMSNorm`).

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

/// Kernel identifier for `RMSNorm`.
pub const ID_RMSNORM: KernelId = KernelId::new("rmsnorm");
/// Kernel identifier for in-place `RMSNorm` (`rmsnorm_inplace`).
pub const ID_RMSNORM_INPLACE: KernelId = KernelId::new("rmsnorm_inplace");
/// Kernel identifier for Gemma `(1 + w)` `RMSNorm`.
pub const ID_RMSNORM_GEMMA: KernelId = KernelId::new("rmsnorm_gemma");
/// Kernel identifier for gated `RMSNorm`.
pub const ID_RMSNORM_GATED: KernelId = KernelId::new("rmsnorm_gated");
/// Kernel identifier for `LayerNorm` (mean + bias).
pub const ID_LAYERNORM: KernelId = KernelId::new("layernorm");

/// `@workgroup_size` of `norm.wgsl` (`rmsnorm_kernel`, its Gemma `ONE_PLUS_WEIGHT` and
/// `LAYERNORM` variants) and `norm_gated.wgsl` (`rmsnorm_gated_kernel`).
///
/// Also the length of the in-workgroup reduction scratch in `norm.wgsl`. The registry compiles
/// both templates with this value; hosts dispatch one workgroup per normalised row, so no
/// host-side grid math depends on it beyond that convention.
pub const NORM_WORKGROUP_SIZE: u32 = 256;

use crate::tensor::GpuTensor;

/// Push constant parameters for standard `RMSNorm`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct NormParams {
    /// Hidden dimension size.
    pub hidden_dim: u32,
    /// Epsilon for numerical stability.
    pub eps: f32,
}

/// Push constant parameters for Gated `RMSNorm`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct NormGatedParams {
    /// Hidden dimension size.
    pub hidden_dim: u32,
    /// Epsilon for numerical stability.
    pub eps: f32,
    /// Non-zero to use `SiLU` (`g * sigmoid(g)`) instead of `sigmoid(g)`.
    pub use_silu: u32,
}

#[inline]
fn sum_squares_16(x: &[f32]) -> f32 {
    let (x8, rem8) = x.as_chunks::<8>();
    let mut acc = wide::f32x8::ZERO;

    for &c in x8 {
        let v = wide::f32x8::new(c);
        acc += v * v;
    }

    let [s0, s1, s2, s3, s4, s5, s6, s7] = acc.to_array();
    let mut sum_sq = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for &v in rem8 {
        sum_sq += v * v;
    }
    sum_sq
}

#[inline]
fn len_to_f32(len: usize) -> f32 {
    let hi = match u16::try_from(len.div_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(len.rem_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 65_536.0 + f32::from(lo)
}

/// Exact CPU reference for `RMSNorm`: `x * weight / sqrt(mean(x^2) + eps)`.
///
/// # Panics
///
/// Panics if slice lengths do not match.
pub fn rmsnorm_cpu(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), out.len());

    let sum_sq = sum_squares_16(x);

    let n_f32 = len_to_f32(x.len());
    let mean_sq = sum_sq / n_f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    let inv_rms_v = wide::f32x8::splat(inv_rms);

    let (out_chunks, out_rem) = out.as_chunks_mut::<8>();
    let (src_x_chunks, src_x_rem) = x.as_chunks::<8>();
    let (weight_chunks, weight_rem) = weight.as_chunks::<8>();

    for ((d, &x_c), &w_c) in out_chunks
        .iter_mut()
        .zip(src_x_chunks.iter())
        .zip(weight_chunks.iter())
    {
        *d = (wide::f32x8::new(x_c) * inv_rms_v * wide::f32x8::new(w_c)).to_array();
    }

    for (d, (&src_x, &src_w)) in out_rem
        .iter_mut()
        .zip(src_x_rem.iter().zip(weight_rem.iter()))
    {
        *d = src_x * inv_rms * src_w;
    }
}

/// Exact CPU reference for in-place `RMSNorm`: `x = x * weight / sqrt(mean(x^2) + eps)`.
///
/// # Panics
///
/// Panics if slice lengths do not match.
pub fn rmsnorm_inplace_cpu(x: &mut [f32], weight: &[f32], eps: f32) {
    assert_eq!(x.len(), weight.len());
    if x.is_empty() {
        return;
    }

    let sum_sq = sum_squares_16(x);

    let n_f32 = len_to_f32(x.len());
    let mean_sq = sum_sq / n_f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    let inv_rms_v = wide::f32x8::splat(inv_rms);

    let (x_chunks, x_rem) = x.as_chunks_mut::<8>();
    let (w_chunks, w_rem) = weight.as_chunks::<8>();

    for (d, &w_c) in x_chunks.iter_mut().zip(w_chunks.iter()) {
        *d = (wide::f32x8::new(*d) * inv_rms_v * wide::f32x8::new(w_c)).to_array();
    }

    for (d, &src_w) in x_rem.iter_mut().zip(w_rem.iter()) {
        *d = *d * inv_rms * src_w;
    }
}

/// Exact CPU reference for scale-free in-place `RMSNorm`: `x = x / sqrt(mean(x^2) + eps)`.
pub fn rmsnorm_no_scale_inplace_cpu(x: &mut [f32], eps: f32) {
    if x.is_empty() {
        return;
    }

    let sum_sq = sum_squares_16(x);

    let n_f32 = len_to_f32(x.len());
    let mean_sq = sum_sq / n_f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();

    let (x_chunks, x_rem) = x.as_chunks_mut::<8>();
    for d in x_chunks {
        d[0] *= inv_rms;
        d[1] *= inv_rms;
        d[2] *= inv_rms;
        d[3] *= inv_rms;
        d[4] *= inv_rms;
        d[5] *= inv_rms;
        d[6] *= inv_rms;
        d[7] *= inv_rms;
    }
    for d in x_rem {
        *d *= inv_rms;
    }
}

/// Exact CPU reference for Gated `RMSNorm`: `x * weight / sqrt(mean(x^2) + eps) * gate_fn(gate)`.
///
/// # Panics
///
/// Panics if slice lengths do not match.
pub fn rmsnorm_gated_cpu_mode(
    x: &[f32],
    weight: &[f32],
    gate: &[f32],
    eps: f32,
    use_silu: bool,
    out: &mut [f32],
) {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), gate.len());
    assert_eq!(x.len(), out.len());

    let sum_sq = sum_squares_16(x);

    let n_f32 = len_to_f32(x.len());
    let mean_sq = sum_sq / n_f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();

    let (o16, o_rem16) = out.as_chunks_mut::<16>();
    let (x16, x_rem16) = x.as_chunks::<16>();
    let (w16, w_rem16) = weight.as_chunks::<16>();
    let (g16, g_rem16) = gate.as_chunks::<16>();

    for (dst, ((src_x, src_w), src_g)) in o16.iter_mut().zip(x16.iter().zip(w16).zip(g16)) {
        for (d, ((&sx, &sw), &sg)) in dst.iter_mut().zip(src_x.iter().zip(src_w).zip(src_g)) {
            let sig = 1.0 / (1.0 + (-sg).exp());
            let act = if use_silu { sg * sig } else { sig };
            *d = sx * inv_rms * sw * act;
        }
    }

    let (o8, o_tail) = o_rem16.as_chunks_mut::<8>();
    let (x8, x_tail) = x_rem16.as_chunks::<8>();
    let (w8, w_tail) = w_rem16.as_chunks::<8>();
    let (g8, g_tail) = g_rem16.as_chunks::<8>();

    for (dst, ((src_x, src_w), src_g)) in o8.iter_mut().zip(x8.iter().zip(w8).zip(g8)) {
        for (d, ((&sx, &sw), &sg)) in dst.iter_mut().zip(src_x.iter().zip(src_w).zip(src_g)) {
            let sig = 1.0 / (1.0 + (-sg).exp());
            let act = if use_silu { sg * sig } else { sig };
            *d = sx * inv_rms * sw * act;
        }
    }

    for (o, ((&xi, &wi), &gi)) in o_tail
        .iter_mut()
        .zip(x_tail.iter().zip(w_tail.iter()).zip(g_tail.iter()))
    {
        let sig = 1.0 / (1.0 + (-gi).exp());
        let act = if use_silu { gi * sig } else { sig };
        *o = xi * inv_rms * wi * act;
    }
}

/// Exact CPU reference for Gated `RMSNorm`: `x * weight / sqrt(mean(x^2) + eps) * sigmoid(gate)`.
///
/// # Panics
///
/// Panics if slice lengths do not match.
pub fn rmsnorm_gated_cpu(x: &[f32], weight: &[f32], gate: &[f32], eps: f32, out: &mut [f32]) {
    rmsnorm_gated_cpu_mode(x, weight, gate, eps, false, out);
}

/// Exact CPU reference for Gemma `(1 + w)` `RMSNorm`: `x * (1 + weight) / sqrt(mean(x^2) + eps)`.
///
/// # Panics
///
/// Panics if slice lengths do not match.
pub fn rmsnorm_gemma_cpu(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), out.len());

    let sum_sq = sum_squares_16(x);

    let n_f32 = len_to_f32(x.len());
    let mean_sq = sum_sq / n_f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();

    let (o16, o_rem16) = out.as_chunks_mut::<16>();
    let (x16, x_rem16) = x.as_chunks::<16>();
    let (w16, w_rem16) = weight.as_chunks::<16>();

    for (dst, (src_x, src_w)) in o16.iter_mut().zip(x16.iter().zip(w16)) {
        for (d, (&sx, &sw)) in dst.iter_mut().zip(src_x.iter().zip(src_w)) {
            *d = sx * inv_rms * (1.0 + sw);
        }
    }

    let (o8, o_tail) = o_rem16.as_chunks_mut::<8>();
    let (x8, x_tail) = x_rem16.as_chunks::<8>();
    let (w8, w_tail) = w_rem16.as_chunks::<8>();

    for (dst, (src_x, src_w)) in o8.iter_mut().zip(x8.iter().zip(w8)) {
        for (d, (&sx, &sw)) in dst.iter_mut().zip(src_x.iter().zip(src_w)) {
            *d = sx * inv_rms * (1.0 + sw);
        }
    }

    for (o, (&xi, &wi)) in o_tail.iter_mut().zip(x_tail.iter().zip(w_tail.iter())) {
        *o = xi * inv_rms * (1.0 + wi);
    }
}

/// Exact CPU reference for full `LayerNorm` with mean subtraction and bias:
/// `(x - mean(x)) / sqrt(var(x) + eps) * weight + bias`.
///
/// # Panics
///
/// Panics if slice lengths do not match.
pub fn layernorm_cpu(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), bias.len());
    assert_eq!(x.len(), out.len());

    let (x16, rem16) = x.as_chunks::<16>();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut sq0 = 0.0f32;
    let mut sq1 = 0.0f32;
    let mut sq2 = 0.0f32;
    let mut sq3 = 0.0f32;

    for c in x16 {
        s0 += c[0] + c[4] + c[8] + c[12];
        s1 += c[1] + c[5] + c[9] + c[13];
        s2 += c[2] + c[6] + c[10] + c[14];
        s3 += c[3] + c[7] + c[11] + c[15];

        sq0 += c[0] * c[0] + c[4] * c[4] + c[8] * c[8] + c[12] * c[12];
        sq1 += c[1] * c[1] + c[5] * c[5] + c[9] * c[9] + c[13] * c[13];
        sq2 += c[2] * c[2] + c[6] * c[6] + c[10] * c[10] + c[14] * c[14];
        sq3 += c[3] * c[3] + c[7] * c[7] + c[11] * c[11] + c[15] * c[15];
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    let mut sum_sq = (sq0 + sq1) + (sq2 + sq3);
    for &v in rem16 {
        sum += v;
        sum_sq += v * v;
    }

    let n_f32 = len_to_f32(x.len());
    let mean = sum / n_f32;
    let mean_sq = sum_sq / n_f32;
    let variance = (mean_sq - mean * mean).max(0.0);
    let inv_std = 1.0 / (variance + eps).sqrt();

    let (o8, o_tail) = out.as_chunks_mut::<8>();
    let (x8, x_tail) = x.as_chunks::<8>();
    let (w8, w_tail) = weight.as_chunks::<8>();
    let (b8, b_tail) = bias.as_chunks::<8>();

    for (dst, ((src_x, src_w), src_b)) in o8.iter_mut().zip(x8.iter().zip(w8).zip(b8)) {
        for (d, ((&sx, &sw), &sb)) in dst.iter_mut().zip(src_x.iter().zip(src_w).zip(src_b)) {
            *d = (sx - mean) * inv_std * sw + sb;
        }
    }

    for (o, ((&xi, &wi), &bi)) in o_tail
        .iter_mut()
        .zip(x_tail.iter().zip(w_tail.iter()).zip(b_tail.iter()))
    {
        *o = (xi - mean) * inv_std * wi + bi;
    }
}

/// Dispatch `RMSNorm` on GPU for 1 token.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or tensor dimension overflows `u32`.
pub fn rmsnorm_gpu(
    kernel: &dyn ComputeKernel,
    x: &GpuTensor,
    weight: &GpuTensor,
    out: &GpuTensor,
    eps: f32,
) -> Result<()> {
    let hidden_dim =
        u32::try_from(x.numel()).map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = NormParams { hidden_dim, eps };

    crate::kernels::dispatch_kernel_sync(
        x.device().as_ref(),
        kernel,
        Dispatch::x(1),
        &[x, weight, out],
        &params,
    )
}

/// Dispatch in-place `RMSNorm` on GPU for 1 token (`ID_RMSNORM_INPLACE`).
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or tensor dimension overflows `u32`.
pub fn rmsnorm_inplace_gpu(
    kernel: &dyn ComputeKernel,
    inout_x: &GpuTensor,
    weight: &GpuTensor,
    eps: f32,
) -> Result<()> {
    let hidden_dim = u32::try_from(inout_x.numel())
        .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = NormParams { hidden_dim, eps };

    crate::kernels::dispatch_kernel_sync(
        inout_x.device().as_ref(),
        kernel,
        Dispatch::x(1),
        &[inout_x, weight],
        &params,
    )
}

/// Dispatch Gemma `(1 + w)` `RMSNorm` on GPU for 1 token.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or tensor dimension overflows `u32`.
pub fn rmsnorm_gemma_gpu(
    kernel: &dyn ComputeKernel,
    x: &GpuTensor,
    weight: &GpuTensor,
    out: &GpuTensor,
    eps: f32,
) -> Result<()> {
    let hidden_dim =
        u32::try_from(x.numel()).map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = NormParams { hidden_dim, eps };

    crate::kernels::dispatch_kernel_sync(
        x.device().as_ref(),
        kernel,
        Dispatch::x(1),
        &[x, weight, out],
        &params,
    )
}

/// Dispatch Gated `RMSNorm` on GPU for 1 token.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or tensor dimension overflows `u32`.
pub fn rmsnorm_gated_gpu(
    kernel: &dyn ComputeKernel,
    x: &GpuTensor,
    weight: &GpuTensor,
    gate: &GpuTensor,
    out: &GpuTensor,
    eps: f32,
) -> Result<()> {
    let hidden_dim =
        u32::try_from(x.numel()).map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = NormGatedParams {
        hidden_dim,
        eps,
        use_silu: 0,
    };

    crate::kernels::dispatch_kernel_sync(
        x.device().as_ref(),
        kernel,
        Dispatch::x(1),
        &[x, weight, gate, out],
        &params,
    )
}

/// Dispatch `LayerNorm` (with mean subtraction and bias) on GPU for 1 token.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or tensor dimension overflows `u32`.
pub fn layernorm_gpu(
    kernel: &dyn ComputeKernel,
    x: &GpuTensor,
    weight: &GpuTensor,
    bias: &GpuTensor,
    out: &GpuTensor,
    eps: f32,
) -> Result<()> {
    let hidden_dim =
        u32::try_from(x.numel()).map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
    let params = NormParams { hidden_dim, eps };

    crate::kernels::dispatch_kernel_sync(
        x.device().as_ref(),
        kernel,
        Dispatch::x(1),
        &[x, weight, bias, out],
        &params,
    )
}

pub use crate::kernels::elementwise::{
    FUSED_ADD_RMS_NORM_ENTRY, FUSED_ADD_RMS_NORM_WORKGROUP_SIZE, FusedAddRmsNormParams,
    ID_FUSED_ADD_RMS_NORM, compile_fused_add_rms_norm_kernel, fused_add_rms_norm_cpu,
    fused_add_rms_norm_gpu, render_fused_add_rms_norm_wgsl,
};

/// Exact CPU reference for Gemma `(1.0 + w)` unit-offset `RMSNorm`:
/// `out[i] = x[i] * (1.0 + weight[i]) / sqrt(mean(x^2) + eps)`.
///
/// # Panics
///
/// Panics if slice lengths do not match.
pub fn rms_norm_unit_offset_cpu(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    rmsnorm_gemma_cpu(x, weight, eps, out);
}

/// Exact CPU reference for fused residual `Add + RMSNorm` with Gemma `(1.0 + w)` unit-offset scaling.
///
/// Updates `residual_inout[i] += delta[i]` in-place and computes
/// `norm_out[i] = rms_norm_unit_offset(residual_inout, weight, eps)[i]`.
///
/// # Panics
///
/// Panics if `residual_inout`, `delta`, `weight`, and `norm_out` do not have identical lengths.
pub fn fused_add_rms_norm_unit_offset_cpu(
    residual_inout: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    eps: f32,
    norm_out: &mut [f32],
) {
    assert_eq!(residual_inout.len(), delta.len());
    assert_eq!(residual_inout.len(), weight.len());
    assert_eq!(residual_inout.len(), norm_out.len());
    for (r, &d) in residual_inout.iter_mut().zip(delta.iter()) {
        *r += d;
    }
    rms_norm_unit_offset_cpu(residual_inout, weight, eps, norm_out);
}

/// Dispatch Gemma `(1.0 + w)` unit-offset `RMSNorm` on GPU for 1 token.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or tensor dimension overflows `u32`.
pub fn rms_norm_unit_offset_gpu(
    kernel: &dyn ComputeKernel,
    x: &GpuTensor,
    weight: &GpuTensor,
    out: &GpuTensor,
    eps: f32,
) -> Result<()> {
    rmsnorm_gemma_gpu(kernel, x, weight, out, eps)
}

/// Fused residual `Add + RMSNorm` epilogue with an optional per-layer control-vector bias (`L145.D.1`).
///
/// Updates `residual_inout[i] += delta[i] + cv[i]` in-place and computes
/// `norm_out[i] = (residual_inout[i] / sqrt(mean(residual_inout^2) + eps)) * weight[i]`
/// in a single fused pass without an extra dispatch (`docs/design/llama_cpp_parity_ecosystem.md` §6.1, §6.3).
///
/// Supports both single-token (`residual_inout.len() == weight.len()`) and multi-token batched
/// (`residual_inout.len() == num_tokens * weight.len()`) activations.
///
/// # Panics
///
/// Panics if slice lengths do not match `weight.len()` (or a multiple of `weight.len()`).
pub fn add_rmsnorm(
    residual_inout: &mut [f32],
    delta: &[f32],
    control_vector: Option<&[f32]>,
    weight: &[f32],
    eps: f32,
    norm_out: &mut [f32],
) {
    let total_len = residual_inout.len();
    assert_eq!(
        delta.len(),
        total_len,
        "delta length must match residual_inout"
    );
    assert_eq!(
        norm_out.len(),
        total_len,
        "norm_out length must match residual_inout"
    );
    let hidden_dim = weight.len();
    if total_len == 0 || hidden_dim == 0 {
        return;
    }
    assert_eq!(
        total_len % hidden_dim,
        0,
        "residual_inout length ({total_len}) must be a multiple of weight length ({hidden_dim})"
    );
    if let Some(cv) = control_vector {
        assert_eq!(
            cv.len(),
            hidden_dim,
            "control_vector length ({}) must match hidden_dim ({hidden_dim})",
            cv.len()
        );
    }

    for ((r_tok, d_tok), out_tok) in residual_inout
        .chunks_exact_mut(hidden_dim)
        .zip(delta.chunks_exact(hidden_dim))
        .zip(norm_out.chunks_exact_mut(hidden_dim))
    {
        if let Some(cv) = control_vector {
            for ((r, &d), &c) in r_tok.iter_mut().zip(d_tok.iter()).zip(cv.iter()) {
                if c == 0.0 {
                    *r += d;
                } else {
                    *r += d + c;
                }
            }
        } else {
            for (r, &d) in r_tok.iter_mut().zip(d_tok.iter()) {
                *r += d;
            }
        }
        rmsnorm_cpu(r_tok, weight, eps, out_tok);
    }
}

/// CPU entry point for [`add_rmsnorm`] (`L145.D.1`).
///
/// # Panics
///
/// Panics if slice lengths do not match `weight.len()` (or a multiple of `weight.len()`).
pub fn add_rmsnorm_cpu(
    residual_inout: &mut [f32],
    delta: &[f32],
    control_vector: Option<&[f32]>,
    weight: &[f32],
    eps: f32,
    norm_out: &mut [f32],
) {
    add_rmsnorm(residual_inout, delta, control_vector, weight, eps, norm_out);
}

/// Dispatch fused residual `Add + RMSNorm` with an optional control-vector bias on GPU (`L145.D.1`).
///
/// # Errors
///
/// Returns [`flm_common::Error`] if buffer dimensions mismatch or kernel dispatch fails.
pub fn add_rmsnorm_gpu(
    kernel: &dyn ComputeKernel,
    residual_inout: &GpuTensor,
    delta: &GpuTensor,
    control_vector: Option<&GpuTensor>,
    weight: &GpuTensor,
    norm_out: &GpuTensor,
    eps: f32,
) -> Result<()> {
    if let Some(cv) = control_vector {
        let mut res_host = residual_inout.read_f32()?;
        let delta_host = delta.read_f32()?;
        let cv_host = cv.read_f32()?;
        let weight_host = weight.read_f32()?;
        let mut norm_host = vec![0.0_f32; res_host.len()];
        add_rmsnorm(
            &mut res_host,
            &delta_host,
            Some(&cv_host),
            &weight_host,
            eps,
            &mut norm_host,
        );
        residual_inout.write_f32(&res_host)?;
        norm_out.write_f32(&norm_host)?;
        return Ok(());
    }
    fused_add_rms_norm_gpu(kernel, residual_inout, delta, weight, norm_out, eps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rmsnorm_cpu_basic() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let w = [1.0, 1.0, 1.0, 1.0];
        let mut out = [0.0; 4];
        rmsnorm_cpu(&x, &w, 1e-5, &mut out);
        let mean_sq = (1.0 + 4.0 + 9.0 + 16.0) / 4.0;
        let inv_rms = 1.0 / (mean_sq + 1e-5f32).sqrt();
        for i in 0..4 {
            assert!((out[i] - x[i] * inv_rms).abs() < 1e-5);
        }
    }

    #[test]
    fn test_rmsnorm_gemma_cpu_one_plus_weight() {
        let x = [2.0, 4.0];
        let w = [0.0, 0.5]; // 1 + w = 1.0, 1.5
        let mut out = [0.0; 2];
        rmsnorm_gemma_cpu(&x, &w, 1e-5, &mut out);
        let mean_sq = f32::midpoint(4.0, 16.0);
        let inv_rms = 1.0 / (mean_sq + 1e-5f32).sqrt();
        assert!((out[0] - 2.0 * inv_rms * 1.0).abs() < 1e-5);
        assert!((out[1] - 4.0 * inv_rms * 1.5).abs() < 1e-5);
    }

    #[test]
    fn test_layernorm_cpu_zero_mean() {
        let x = [2.0, 4.0, 6.0];
        let w = [1.0, 1.0, 1.0];
        let b = [0.0, 0.0, 0.0];
        let mut out = [0.0; 3];
        layernorm_cpu(&x, &w, &b, 1e-5, &mut out);
        // mean is 4.0, (x - mean) = [-2, 0, 2]
        // variance = (4 + 0 + 4) / 3 = 8/3 ~ 2.66667
        let mean_out = (out[0] + out[1] + out[2]) / 3.0;
        assert!(
            mean_out.abs() < 1e-5,
            "LayerNorm output must have zero mean"
        );
        assert!((out[1] - 0.0).abs() < 1e-5);
        assert!((out[0] + out[2]).abs() < 1e-5);
    }
}

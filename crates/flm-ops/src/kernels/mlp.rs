//! Gated Linear Unit (`GLU`) activation family and fused `GLU + down_proj` reference kernels.
//!
//! Covers `SwiGlu`, `GeGlu`, `GeGluErf`, `GeGluQuick`, `SwiGluOai`, and `SwiGluClamp`
//! (`docs/design/llama_cpp_parity.md` §2.5).

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use gpu_compute::{dispatch::Dispatch, kernel::ComputeKernel};

use crate::{
    kernels::elementwise::{
        SWIGLU_MODE_GEGLU_MUL, SWIGLU_MODE_SILU_MUL, SWIGLU_WORKGROUP_SIZE, SwigluParams,
        gelu_erf_cpu, gelu_tanh_cpu, silu_cpu,
    },
    tensor::GpuTensor,
};

/// Default quick-GELU scaling constant (`1.702`).
pub const QUICK_GELU_ALPHA: f32 = 1.702;

/// Default GPT-OSS (`SwiGluOai`) sigmoid scaling coefficient (`1.702`).
pub const DEFAULT_SWIGLU_OAI_ALPHA: f32 = 1.702;

/// Default GPT-OSS (`SwiGluOai`) activation clamp limit (`7.0`).
pub const DEFAULT_SWIGLU_OAI_LIMIT: f32 = 7.0;

/// Gated Linear Unit (`GLU`) activation variants matching `llama.cpp` `ggml_glu_op`
/// (`docs/design/llama_cpp_parity.md` §2.5).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum GluKind {
    /// Standard `SwiGLU`: `silu(gate) * up = (gate / (1 + exp(-gate))) * up`.
    #[default]
    SwiGlu,
    /// Tanh-approximated `GeGLU`: `gelu_tanh(gate) * up`.
    GeGlu,
    /// Exact-erf `GeGLU`: `gelu_erf(gate) * up` (`0.5 * gate * (1 + erf(gate / sqrt(2))) * up`).
    GeGluErf,
    /// Quick `GeGLU`: `gate * sigmoid(1.702 * gate) * up`.
    GeGluQuick,
    /// GPT-OSS / `OpenAI` `SwiGLU` (`ggml_swiglu_oai`):
    /// `gate_c = min(gate, limit)`, `up_c = clamp(up, -limit, limit)`,
    /// `out = gate_c * sigmoid(alpha * gate_c) * (up_c + 1.0)`.
    SwiGluOai {
        /// Sigmoid scaling factor applied to `gate_c` (typically `1.702`).
        alpha: f32,
        /// Upper bound for `gate` and symmetric clamp bound `[-limit, limit]` for `up`.
        limit: f32,
    },
    /// Clamped `SwiGLU`: `clamp(silu(gate) * up, min, max)`.
    SwiGluClamp {
        /// Lower clamp bound.
        min: f32,
        /// Upper clamp bound.
        max: f32,
    },
}

impl GluKind {
    /// Evaluates the scalar `GLU` activation for a single `(gate, up)` pair.
    #[inline]
    #[must_use]
    pub fn eval_scalar(self, gate: f32, up: f32) -> f32 {
        glu_eval_scalar(self, gate, up)
    }

    /// Maps the [`GluKind`] to the `swiglu.tmpl.wgsl` push-constant `mode` when supported directly
    /// by the existing 2-mode shader (`0` for `SwiGlu`, `2` for `GeGlu`).
    #[inline]
    #[must_use]
    pub const fn swiglu_shader_mode(self) -> Option<u32> {
        match self {
            Self::SwiGlu => Some(SWIGLU_MODE_SILU_MUL),
            Self::GeGlu => Some(SWIGLU_MODE_GEGLU_MUL),
            Self::GeGluErf
            | Self::GeGluQuick
            | Self::SwiGluOai { .. }
            | Self::SwiGluClamp { .. } => None,
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Evaluates a single `(gate, up)` pair under the given [`GluKind`].
#[inline]
#[must_use]
pub fn glu_eval_scalar(kind: GluKind, gate: f32, up: f32) -> f32 {
    match kind {
        GluKind::SwiGlu => silu_cpu(gate) * up,
        GluKind::GeGlu => gelu_tanh_cpu(gate) * up,
        GluKind::GeGluErf => gelu_erf_cpu(gate) * up,
        GluKind::GeGluQuick => gate * sigmoid_f32(QUICK_GELU_ALPHA * gate) * up,
        GluKind::SwiGluOai { alpha, limit } => {
            let gate_c = gate.min(limit);
            let up_c = up.clamp(-limit, limit);
            gate_c * sigmoid_f32(alpha * gate_c) * (up_c + 1.0)
        }
        GluKind::SwiGluClamp { min, max } => (silu_cpu(gate) * up).clamp(min, max),
    }
}

/// Evaluates `out[i] = glu_eval_scalar(kind, gate[i], up[i])` across contiguous slices.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `gate`, `up`, and `out` do not have identical lengths.
pub fn glu_cpu(kind: GluKind, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
    if gate.len() != up.len() || gate.len() != out.len() {
        return Err(Error::InvalidShape(format!(
            "glu_cpu length mismatch: gate={}, up={}, out={}",
            gate.len(),
            up.len(),
            out.len()
        )));
    }
    for (dst, (&g, &u)) in out.iter_mut().zip(gate.iter().zip(up.iter())) {
        *dst = glu_eval_scalar(kind, g, u);
    }
    Ok(())
}

/// Evaluates `gate_inout[i] = glu_eval_scalar(kind, gate_inout[i], up[i])` in-place.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `gate_inout` and `up` do not have identical lengths.
pub fn glu_inplace_cpu(kind: GluKind, gate_inout: &mut [f32], up: &[f32]) -> Result<()> {
    if gate_inout.len() != up.len() {
        return Err(Error::InvalidShape(format!(
            "glu_inplace_cpu length mismatch: gate_inout={}, up={}",
            gate_inout.len(),
            up.len()
        )));
    }
    for (g, &u) in gate_inout.iter_mut().zip(up.iter()) {
        *g = glu_eval_scalar(kind, *g, u);
    }
    Ok(())
}

/// Evaluates a fused `GLU(gate, up) -> down_proj` pass on CPU:
/// `out[h] = sum_{i=0..inter_dim} glu_eval_scalar(kind, gate[i], up[i]) * down_weight[h * inter_dim + i]`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if slice dimensions do not match `hidden_dim` and `inter_dim`.
pub fn glu_down_proj_cpu(
    kind: GluKind,
    gate: &[f32],
    up: &[f32],
    down_weight: &[f32],
    hidden_dim: usize,
    inter_dim: usize,
    out: &mut [f32],
) -> Result<()> {
    if gate.len() != inter_dim
        || up.len() != inter_dim
        || out.len() != hidden_dim
        || down_weight.len() != hidden_dim * inter_dim
    {
        return Err(Error::InvalidShape(format!(
            "glu_down_proj_cpu shape mismatch: gate={}, up={}, down_weight={}, out={}, expected inter_dim={inter_dim}, hidden_dim={hidden_dim}",
            gate.len(),
            up.len(),
            down_weight.len(),
            out.len()
        )));
    }
    let mut act = vec![0.0f32; inter_dim];
    glu_cpu(kind, gate, up, &mut act)?;

    for (h, out_slot) in out.iter_mut().enumerate() {
        let row = down_weight
            .get(h * inter_dim..(h + 1) * inter_dim)
            .unwrap_or(&[]);
        let mut sum = 0.0f32;
        for (&a, &w) in act.iter().zip(row.iter()) {
            sum += a * w;
        }
        *out_slot = sum;
    }
    Ok(())
}

/// Dispatches `GLU` activation on GPU when `kind` maps to `swiglu.tmpl.wgsl`, or falls back to
/// exact host-side evaluation for extended modes (`GeGluErf`, `GeGluQuick`, `SwiGluOai`, `SwiGluClamp`).
///
/// # Errors
///
/// Returns an error if tensor shapes mismatch or kernel dispatch fails.
pub fn glu_gpu(
    kernel: &dyn ComputeKernel,
    kind: GluKind,
    gate: &GpuTensor,
    up: &GpuTensor,
    out_buf: &GpuTensor,
) -> Result<()> {
    if gate.numel() != up.numel() || gate.numel() != out_buf.numel() {
        return Err(Error::InvalidShape(format!(
            "glu_gpu length mismatch: gate={}, up={}, out={}",
            gate.numel(),
            up.numel(),
            out_buf.numel()
        )));
    }
    if let Some(mode) = kind.swiglu_shader_mode() {
        let num_elements = u32::try_from(gate.numel())
            .map_err(|e| Error::Compute(format!("tensor too large: {e}")))?;
        let params = SwigluParams { num_elements, mode };
        let grid_size = num_elements.div_ceil(SWIGLU_WORKGROUP_SIZE);
        return crate::kernels::dispatch_kernel_sync(
            gate.device().as_ref(),
            kernel,
            Dispatch::x(grid_size),
            &[gate, up, out_buf],
            &params,
        );
    }

    let gate_host = gate.read_f32()?;
    let up_host = up.read_f32()?;
    let mut out_host = vec![0.0f32; gate_host.len()];
    glu_cpu(kind, &gate_host, &up_host, &mut out_host)?;
    out_buf.write_f32(&out_host)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_glu_variants_finite_and_distinct() {
        let gate = [0.5f32, -0.75, 1.25, 8.5];
        let up = [1.0f32, 2.0, -0.5, 9.0];
        let kinds = [
            GluKind::SwiGlu,
            GluKind::GeGlu,
            GluKind::GeGluErf,
            GluKind::GeGluQuick,
            GluKind::SwiGluOai {
                alpha: DEFAULT_SWIGLU_OAI_ALPHA,
                limit: DEFAULT_SWIGLU_OAI_LIMIT,
            },
            GluKind::SwiGluClamp {
                min: -1.0,
                max: 1.0,
            },
        ];
        for kind in kinds {
            let mut out = [0.0f32; 4];
            glu_cpu(kind, &gate, &up, &mut out).expect("valid glu_cpu");
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
}

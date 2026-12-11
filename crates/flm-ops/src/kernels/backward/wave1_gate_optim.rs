//! Wave 1 (`L74.C.3`) activation, `GqaQGate`, fused `KDA` gate, chunked cross-entropy, `AdamW`,
//! and global-norm backward kernels (`docs/design/training_and_quant.md` §4.3).

use std::sync::Arc;

use flm_common::{Error, Result};
use gpu_compute::{device::ComputeDevice, dispatch::Dispatch};

use super::wave1::{
    BACKWARD_WAVE1_WORKGROUP_SIZE, ENTRY_ACTIVATION_BACKWARD, ENTRY_ADAMW_AND_NORM,
    ENTRY_FUSED_KDA_GATE_BACKWARD, ID_ACTIVATION_BACKWARD, ID_ADAMW_AND_NORM,
    ID_FUSED_KDA_GATE_BACKWARD, Wave1BackwardParams, checked_prefix, compile_wave1_kernel,
    dsilu_f32, exact_f32, gemm_f32_host_on_gpu, gpu_from_f32, gpu_zeros_f32, gpu_zeros_u32,
    sigmoid_f32, silu_f32,
};
use crate::kernels::{
    dispatch_kernel_sync,
    gemm_f32::{GemmF32Spec, GemmLayout, gemm_f32_cpu},
};

const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_CUBIC_COEFF: f32 = 0.044_715;
const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;
/// Floor applied to the target probability before `ln` in the cross-entropy loss.
const CROSS_ENTROPY_PROB_FLOOR: f32 = 1e-20;

/// `activation_backward_kernel` mode: `SwiGLU`.
const ACTIVATION_MODE_SWIGLU: u32 = 0;
/// `activation_backward_kernel` mode: `SiLU`.
const ACTIVATION_MODE_SILU: u32 = 1;
/// `activation_backward_kernel` mode: tanh-approximation `GELU`.
const ACTIVATION_MODE_GELU: u32 = 2;
/// `activation_backward_kernel` mode: `GqaQGate` sigmoid gate.
const ACTIVATION_MODE_GQA_Q_GATE: u32 = 3;
/// `adamw_and_norm_kernel` mode: fused `AdamW` step.
const ADAMW_MODE_STEP: u32 = 0;
/// `adamw_and_norm_kernel` mode: elementwise square for the global-norm reduction.
const ADAMW_MODE_SQUARE: u32 = 1;

// ============================================================================
// 5. Activations (`swiglu_backward`, `silu_backward`, `gelu_backward`) & `gqa_q_gate_backward`
// ============================================================================

/// CPU reference for `swiglu_backward`: returns `(dgate, dup)` for $y = \text{silu}(\text{gate}) \odot \text{up}$.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if slices differ in length.
pub fn swiglu_backward_cpu(gate: &[f32], up: &[f32], dy: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
    if gate.len() != up.len() || gate.len() != dy.len() {
        return Err(Error::InvalidShape(
            "swiglu_backward_cpu: length mismatch".to_owned(),
        ));
    }
    let mut dgate = vec![0.0_f32; gate.len()];
    let mut dup = vec![0.0_f32; gate.len()];
    for (((dg, du), (&g, &u)), &dyv) in dgate
        .iter_mut()
        .zip(dup.iter_mut())
        .zip(gate.iter().zip(up.iter()))
        .zip(dy.iter())
    {
        *dg = dyv * u * dsilu_f32(g);
        *du = dyv * silu_f32(g);
    }
    Ok((dgate, dup))
}

/// GPU implementation of `swiglu_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn swiglu_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    gate: &[f32],
    up: &[f32],
    dy: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let kernel = compile_wave1_kernel(
        device.as_ref(),
        ID_ACTIVATION_BACKWARD,
        ENTRY_ACTIVATION_BACKWARD,
    )?;
    let n = gate.len();
    let gate_gpu = gpu_from_f32(device, gate)?;
    let up_gpu = gpu_from_f32(device, up)?;
    let upstream_gpu = gpu_from_f32(device, dy)?;
    let gate_grad_gpu = gpu_zeros_f32(device, n)?;
    let up_grad_gpu = gpu_zeros_f32(device, n)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;

    let n_u32 = u32::try_from(n).map_err(|e| Error::Compute(format!("{e}")))?;
    let params = Wave1BackwardParams {
        dim0: n_u32,
        dim1: 0,
        dim2: 0,
        flags: ACTIVATION_MODE_SWIGLU,
        scalar0: 0.0,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(n_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &gate_gpu,
            &up_gpu,
            &upstream_gpu,
            &dummy_words,
            &gate_grad_gpu,
            &up_grad_gpu,
            &dummy_floats,
        ],
        &params,
    )?;

    Ok((gate_grad_gpu.read_f32()?, up_grad_gpu.read_f32()?))
}

/// Shared GPU driver for the unary activation backwards (`silu`, `gelu`): `dx = dy * f'(x)`.
fn unary_activation_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    x: &[f32],
    dy: &[f32],
    mode: u32,
) -> Result<Vec<f32>> {
    let kernel = compile_wave1_kernel(
        device.as_ref(),
        ID_ACTIVATION_BACKWARD,
        ENTRY_ACTIVATION_BACKWARD,
    )?;
    let n = x.len();
    let x_gpu = gpu_from_f32(device, x)?;
    let upstream_gpu = gpu_from_f32(device, dy)?;
    let input_grad_gpu = gpu_zeros_f32(device, n)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let n_u32 = u32::try_from(n).map_err(|e| Error::Compute(format!("{e}")))?;
    let params = Wave1BackwardParams {
        dim0: n_u32,
        dim1: 0,
        dim2: 0,
        flags: mode,
        scalar0: 0.0,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(n_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &x_gpu,
            &dummy_floats,
            &upstream_gpu,
            &dummy_words,
            &input_grad_gpu,
            &dummy_floats,
            &dummy_floats,
        ],
        &params,
    )?;

    input_grad_gpu.read_f32()
}

/// CPU reference for `silu_backward`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `x.len != dy.len`.
pub fn silu_backward_cpu(x: &[f32], dy: &[f32]) -> Result<Vec<f32>> {
    if x.len() != dy.len() {
        return Err(Error::InvalidShape(
            "silu_backward_cpu: length mismatch".to_owned(),
        ));
    }
    Ok(x.iter()
        .zip(dy.iter())
        .map(|(&xv, &dyv)| dyv * dsilu_f32(xv))
        .collect())
}

/// GPU implementation of `silu_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn silu_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    x: &[f32],
    dy: &[f32],
) -> Result<Vec<f32>> {
    unary_activation_backward_gpu(device, x, dy, ACTIVATION_MODE_SILU)
}

/// CPU forward helper for tanh-approximation `GELU`: $0.5 x (1 + \tanh(\sqrt{2/\pi}(x + 0.044715 x^3)))$.
#[must_use]
pub fn gelu_tanh_forward_cpu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&xv| {
            let u = GELU_SQRT_2_OVER_PI * (xv + GELU_CUBIC_COEFF * xv * xv * xv);
            0.5 * xv * (1.0 + u.tanh())
        })
        .collect()
}

/// CPU reference for `gelu_backward` (tanh approximation).
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `x.len != dy.len`.
pub fn gelu_backward_cpu(x: &[f32], dy: &[f32]) -> Result<Vec<f32>> {
    if x.len() != dy.len() {
        return Err(Error::InvalidShape(
            "gelu_backward_cpu: length mismatch".to_owned(),
        ));
    }
    Ok(x.iter()
        .zip(dy.iter())
        .map(|(&xv, &dyv)| {
            let x2 = xv * xv;
            let u = GELU_SQRT_2_OVER_PI * (xv + GELU_CUBIC_COEFF * xv * x2);
            let t = u.tanh();
            let du_dx = GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_CUBIC_COEFF * x2);
            let dgelu = f32::midpoint(1.0, t) + 0.5 * xv * (1.0 - t * t) * du_dx;
            dyv * dgelu
        })
        .collect())
}

/// GPU implementation of `gelu_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn gelu_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    x: &[f32],
    dy: &[f32],
) -> Result<Vec<f32>> {
    unary_activation_backward_gpu(device, x, dy, ACTIVATION_MODE_GELU)
}

/// Inputs for `gqa_q_gate_backward` (`q_proj_and_gate` `[num_tokens, 2 * q_dim]` sigmoid gate).
#[derive(Debug, Clone, Copy)]
pub struct GqaQGateBackwardInputs<'a> {
    /// Output of `q_proj_and_gate` (`[num_tokens, 2 * q_dim]`: first half `q`, second half `gate_raw`).
    pub qg: &'a [f32],
    /// Ungated GQA attention output (`[num_tokens, q_dim]`).
    pub attn_out: &'a [f32],
    /// Upstream gradient w.r.t. gated output $y = \text{attn\_out} \odot \sigma(\text{gate\_raw})$ (`[num_tokens, q_dim]`).
    pub dy: &'a [f32],
    /// Upstream gradient w.r.t. query slice `q` from GQA attention (`[num_tokens, q_dim]`).
    pub dq_post: &'a [f32],
    /// Number of tokens.
    pub num_tokens: usize,
    /// Query projection dimension (`q_dim`).
    pub q_dim: usize,
}

/// Gradients produced by `gqa_q_gate_backward`.
#[derive(Debug, Clone)]
pub struct GqaQGateBackwardGrads {
    /// Gradient w.r.t. `attn_out` (`[num_tokens, q_dim]`).
    pub d_attn_out: Vec<f32>,
    /// Combined gradient w.r.t. `q_proj_and_gate` output (`[num_tokens, 2 * q_dim]`).
    pub d_qg: Vec<f32>,
}

/// CPU forward helper for `gqa_q_gate`: splits `qg` (`[num_tokens, 2 * q_dim]`) into `q` (`[num_tokens, q_dim]`)
/// and applies `y = attn_out * sigmoid(gate_raw)`.
#[must_use]
pub fn gqa_q_gate_forward_cpu(
    qg: &[f32],
    attn_out: &[f32],
    num_tokens: usize,
    q_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut q = vec![0.0_f32; num_tokens * q_dim];
    let mut y = vec![0.0_f32; num_tokens * q_dim];
    if num_tokens == 0 || q_dim == 0 {
        return (q, y);
    }
    let rows = qg
        .chunks_exact(2 * q_dim)
        .zip(attn_out.chunks_exact(q_dim))
        .zip(q.chunks_exact_mut(q_dim).zip(y.chunks_exact_mut(q_dim)));
    for ((qg_row, attn_row), (q_row, y_row)) in rows {
        let (q_part, gate_part) = qg_row.split_at(q_dim);
        q_row.copy_from_slice(q_part);
        for ((dst, &attn), &g_raw) in y_row.iter_mut().zip(attn_row).zip(gate_part) {
            *dst = attn * sigmoid_f32(g_raw);
        }
    }
    (q, y)
}

/// CPU reference for `gqa_q_gate_backward`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if input buffer lengths do not match `(num_tokens, q_dim)`.
pub fn gqa_q_gate_backward_cpu(
    inputs: GqaQGateBackwardInputs<'_>,
) -> Result<GqaQGateBackwardGrads> {
    let total = inputs.num_tokens * inputs.q_dim;
    if inputs.qg.len() < 2 * total
        || inputs.attn_out.len() < total
        || inputs.dy.len() < total
        || inputs.dq_post.len() < total
    {
        return Err(Error::InvalidShape(
            "gqa_q_gate_backward_cpu: invalid buffer lengths".to_owned(),
        ));
    }
    let mut d_attn_out = vec![0.0_f32; total];
    let mut d_qg = vec![0.0_f32; 2 * total];
    if total == 0 {
        return Ok(GqaQGateBackwardGrads { d_attn_out, d_qg });
    }
    let q_dim = inputs.q_dim;
    let rows = inputs
        .qg
        .chunks_exact(2 * q_dim)
        .zip(inputs.attn_out.chunks_exact(q_dim))
        .zip(inputs.dy.chunks_exact(q_dim))
        .zip(inputs.dq_post.chunks_exact(q_dim))
        .zip(
            d_attn_out
                .chunks_exact_mut(q_dim)
                .zip(d_qg.chunks_exact_mut(2 * q_dim)),
        )
        .take(inputs.num_tokens);
    for ((((qg_row, attn_row), dy_row), dq_post_row), (d_attn_row, d_qg_row)) in rows {
        let (_, gate_part) = qg_row.split_at(q_dim);
        let (d_q_part, d_gate_part) = d_qg_row.split_at_mut(q_dim);
        d_q_part.copy_from_slice(dq_post_row);
        let operands = gate_part.iter().zip(dy_row).zip(attn_row);
        for ((d_attn, d_gate), ((&g_raw, &dyv), &attn)) in d_attn_row
            .iter_mut()
            .zip(d_gate_part.iter_mut())
            .zip(operands)
        {
            let sig = sigmoid_f32(g_raw);
            *d_attn = dyv * sig;
            *d_gate = dyv * attn * sig * (1.0 - sig);
        }
    }
    Ok(GqaQGateBackwardGrads { d_attn_out, d_qg })
}

/// GPU implementation of `gqa_q_gate_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn gqa_q_gate_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    inputs: GqaQGateBackwardInputs<'_>,
) -> Result<GqaQGateBackwardGrads> {
    const KERNEL: &str = "gqa_q_gate_backward_gpu";
    let kernel = compile_wave1_kernel(
        device.as_ref(),
        ID_ACTIVATION_BACKWARD,
        ENTRY_ACTIVATION_BACKWARD,
    )?;
    let total = inputs.num_tokens * inputs.q_dim;
    let qg_gpu = gpu_from_f32(device, checked_prefix(inputs.qg, 2 * total, KERNEL)?)?;
    let attn_gpu = gpu_from_f32(device, checked_prefix(inputs.attn_out, total, KERNEL)?)?;
    let upstream_gpu = gpu_from_f32(device, checked_prefix(inputs.dy, total, KERNEL)?)?;
    let dq_post_gpu = gpu_from_f32(device, checked_prefix(inputs.dq_post, total, KERNEL)?)?;
    let d_attn_gpu = gpu_zeros_f32(device, total)?;
    let d_qg_gpu = gpu_zeros_f32(device, 2 * total)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let tok_u32 = u32::try_from(inputs.num_tokens).map_err(|e| Error::Compute(format!("{e}")))?;
    let qdim_u32 = u32::try_from(inputs.q_dim).map_err(|e| Error::Compute(format!("{e}")))?;
    let total_u32 = tok_u32 * qdim_u32;
    let params = Wave1BackwardParams {
        dim0: tok_u32,
        dim1: qdim_u32,
        dim2: 0,
        flags: ACTIVATION_MODE_GQA_Q_GATE,
        scalar0: 0.0,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(total_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &qg_gpu,
            &attn_gpu,
            &upstream_gpu,
            &dummy_words,
            &d_attn_gpu,
            &d_qg_gpu,
            &dq_post_gpu,
        ],
        &params,
    )?;

    Ok(GqaQGateBackwardGrads {
        d_attn_out: d_attn_gpu.read_f32()?,
        d_qg: d_qg_gpu.read_f32()?,
    })
}

// ============================================================================
// 6. Fused KDA Gate Backward (`fused_kda_gate_backward`)
// ============================================================================

/// Inputs for `fused_kda_gate_backward` (`docs/design/training_and_quant.md` §4.3).
#[derive(Debug, Clone, Copy)]
pub struct FusedKdaGateBackwardInputs<'a> {
    /// Low-rank bottleneck activation `f_a` (`[seq_len, rank]`).
    pub f_a: &'a [f32],
    /// Low-rank bottleneck up-projection `f_b` (`[num_heads * head_dim, rank]`).
    pub f_b: &'a [f32],
    /// Per-head log-decay scale `a_log` (`[num_heads]`).
    pub a_log: &'a [f32],
    /// Per-(head, dim) bias `dt_bias` (`[num_heads * head_dim]`).
    pub dt_bias: &'a [f32],
    /// Raw beta projection `b_proj` (`[seq_len, num_heads]`).
    pub b_proj: &'a [f32],
    /// Upstream gradient w.r.t. `alpha_t` (`[seq_len, num_heads * head_dim]`).
    pub d_alpha: &'a [f32],
    /// Upstream gradient w.r.t. `beta_t` (`[seq_len, num_heads]`).
    pub d_beta: &'a [f32],
    /// Sequence length ($L$).
    pub seq_len: usize,
    /// Number of recurrent heads ($H$).
    pub num_heads: usize,
    /// Dimension per head ($D$).
    pub head_dim: usize,
    /// Bottleneck rank ($R$).
    pub rank: usize,
    /// Lower bound for sigmoid log-decay mode (e.g. `-64.0`).
    pub lower_bound: f32,
    /// Whether to use softplus decay (`true` for Qwen3.5/KDA, `false` for bounded sigmoid).
    pub use_softplus: bool,
}

impl FusedKdaGateBackwardInputs<'_> {
    /// `num_heads * head_dim`.
    const fn head_cols(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Validate the per-head operands that `gemm_f32_cpu` does not cover.
    fn check_gate_lengths(&self, kernel: &str, check_grads: bool) -> Result<()> {
        let hd = self.head_cols();
        let beta_len = self.seq_len * self.num_heads;
        let mut valid = self.a_log.len() >= self.num_heads
            && self.dt_bias.len() >= hd
            && self.b_proj.len() >= beta_len
            && hd > 0;
        if check_grads {
            valid &= self.d_alpha.len() >= self.seq_len * hd && self.d_beta.len() >= beta_len;
        }
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidShape(format!(
                "{kernel}: invalid gate operand lengths"
            )))
        }
    }

    /// Pre-activation `f_raw = f_a @ f_b^T` (`[seq_len, num_heads * head_dim]`) on the CPU.
    fn f_raw_cpu(&self) -> Result<Vec<f32>> {
        let hd = self.head_cols();
        let mut f_raw = vec![0.0_f32; self.seq_len * hd];
        gemm_f32_cpu(
            self.f_a,
            self.f_b,
            &mut f_raw,
            GemmF32Spec::new(self.seq_len, hd, self.rank, GemmLayout::NT),
        )?;
        Ok(f_raw)
    }

    /// Log-decay `g_log` and its partials `(d g_log / d g_pre, d g_log / d a_log)` for one element.
    fn log_decay(&self, a: f32, g_pre: f32) -> (f32, f32, f32) {
        if self.use_softplus {
            let sp = if g_pre > SOFTPLUS_LINEAR_THRESHOLD {
                g_pre
            } else {
                g_pre.exp().ln_1p()
            };
            let sig_g = sigmoid_f32(g_pre);
            (-a * sp, -a * sig_g, -a * sp)
        } else {
            let z = a * g_pre;
            let sig_z = sigmoid_f32(z);
            let dsig_z = sig_z * (1.0 - sig_z);
            (
                self.lower_bound * sig_z,
                self.lower_bound * dsig_z * a,
                self.lower_bound * dsig_z * z,
            )
        }
    }
}

/// Gradients w.r.t. `(a_log, dt_bias, f_a, f_b, b_proj)` produced by `fused_kda_gate_backward`.
#[derive(Debug, Clone)]
pub struct FusedKdaGateBackwardGrads {
    /// Gradient w.r.t. `a_log` (`[num_heads]`).
    pub d_a_log: Vec<f32>,
    /// Gradient w.r.t. `dt_bias` (`[num_heads * head_dim]`).
    pub d_dt_bias: Vec<f32>,
    /// Gradient w.r.t. `f_a` (`[seq_len, rank]`).
    pub d_f_a: Vec<f32>,
    /// Gradient w.r.t. `f_b` (`[num_heads * head_dim, rank]`).
    pub d_f_b: Vec<f32>,
    /// Gradient w.r.t. `b_proj` (`[seq_len, num_heads]`).
    pub d_b_proj: Vec<f32>,
}

/// CPU forward helper for `fused_kda_gate`: computes `(alpha, beta)` from `(f_a, f_b, a_log, dt_bias, b_proj)`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any slice length mismatches.
pub fn fused_kda_gate_forward_cpu(
    inputs: &FusedKdaGateBackwardInputs<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    inputs.check_gate_lengths("fused_kda_gate_forward_cpu", false)?;
    let hd = inputs.head_cols();
    let f_raw = inputs.f_raw_cpu()?;
    let mut alpha = vec![0.0_f32; inputs.seq_len * hd];
    let mut beta = vec![0.0_f32; inputs.seq_len * inputs.num_heads];
    let tokens = f_raw
        .chunks_exact(hd)
        .zip(alpha.chunks_exact_mut(hd))
        .zip(beta.chunks_exact_mut(inputs.num_heads))
        .zip(inputs.b_proj.chunks_exact(inputs.num_heads));
    for (((f_row, alpha_row), beta_row), b_proj_row) in tokens {
        let heads = f_row
            .chunks_exact(inputs.head_dim)
            .zip(alpha_row.chunks_exact_mut(inputs.head_dim))
            .zip(inputs.dt_bias.chunks_exact(inputs.head_dim))
            .zip(inputs.a_log)
            .zip(beta_row.iter_mut().zip(b_proj_row));
        for ((((f_head, alpha_head), bias_head), &a_log), (beta_slot, &b_raw)) in heads {
            let a = a_log.exp();
            *beta_slot = sigmoid_f32(b_raw);
            for ((dst, &f_val), &bias) in alpha_head.iter_mut().zip(f_head).zip(bias_head) {
                let (g_log, _, _) = inputs.log_decay(a, f_val + bias);
                *dst = g_log.exp();
            }
        }
    }
    Ok((alpha, beta))
}

/// Per-element gate gradients accumulated on the CPU, keyed by the parameter they belong to.
struct GateElementGrads {
    /// Gradient w.r.t. the pre-activation gate input `g_pre` (`[seq_len, num_heads * head_dim]`).
    g_pre: Vec<f32>,
    /// Gradient w.r.t. `a_log` (`[num_heads]`).
    a_log: Vec<f32>,
    /// Gradient w.r.t. `dt_bias` (`[num_heads * head_dim]`).
    dt_bias: Vec<f32>,
    /// Gradient w.r.t. the raw beta projection `b_proj` (`[seq_len, num_heads]`).
    b_proj: Vec<f32>,
}

/// Elementwise part of `fused_kda_gate_backward` shared by the CPU reference.
fn fused_kda_gate_element_grads_cpu(
    inputs: &FusedKdaGateBackwardInputs<'_>,
    f_raw: &[f32],
) -> GateElementGrads {
    let hd = inputs.head_cols();
    let mut grads = GateElementGrads {
        g_pre: vec![0.0_f32; inputs.seq_len * hd],
        a_log: vec![0.0_f32; inputs.num_heads],
        dt_bias: vec![0.0_f32; hd],
        b_proj: vec![0.0_f32; inputs.seq_len * inputs.num_heads],
    };
    let tokens = f_raw
        .chunks_exact(hd)
        .zip(inputs.d_alpha.chunks_exact(hd))
        .zip(grads.g_pre.chunks_exact_mut(hd))
        .zip(inputs.b_proj.chunks_exact(inputs.num_heads))
        .zip(inputs.d_beta.chunks_exact(inputs.num_heads))
        .zip(grads.b_proj.chunks_exact_mut(inputs.num_heads));
    for (((((f_row, d_alpha_row), d_g_pre_row), b_proj_row), d_beta_row), d_b_proj_row) in tokens {
        for ((d_b_slot, &b_raw), &d_beta_val) in
            d_b_proj_row.iter_mut().zip(b_proj_row).zip(d_beta_row)
        {
            let sig_b = sigmoid_f32(b_raw);
            *d_b_slot = d_beta_val * sig_b * (1.0 - sig_b);
        }
        let heads = f_row
            .chunks_exact(inputs.head_dim)
            .zip(d_alpha_row.chunks_exact(inputs.head_dim))
            .zip(d_g_pre_row.chunks_exact_mut(inputs.head_dim))
            .zip(inputs.dt_bias.chunks_exact(inputs.head_dim))
            .zip(grads.dt_bias.chunks_exact_mut(inputs.head_dim))
            .zip(inputs.a_log.iter().zip(grads.a_log.iter_mut()));
        for (
            ((((f_head, d_alpha_head), d_g_pre_head), bias_head), d_bias_head),
            (&a_log, d_a_slot),
        ) in heads
        {
            let a = a_log.exp();
            let elems = f_head
                .iter()
                .zip(d_alpha_head)
                .zip(d_g_pre_head.iter_mut())
                .zip(bias_head.iter().zip(d_bias_head.iter_mut()));
            for (((&f_val, &d_alpha_val), d_g_pre_slot), (&bias, d_bias_slot)) in elems {
                let (g_log, dg_log_dg_pre, dg_log_da_log) = inputs.log_decay(a, f_val + bias);
                let alpha_val = g_log.exp();
                let d_g_log = d_alpha_val * alpha_val;
                let dg = d_g_log * dg_log_dg_pre;
                *d_g_pre_slot = dg;
                *d_bias_slot += dg;
                *d_a_slot += d_g_log * dg_log_da_log;
            }
        }
    }
    grads
}

/// CPU reference for `fused_kda_gate_backward`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any input slice length is invalid.
pub fn fused_kda_gate_backward_cpu(
    inputs: &FusedKdaGateBackwardInputs<'_>,
) -> Result<FusedKdaGateBackwardGrads> {
    inputs.check_gate_lengths("fused_kda_gate_backward_cpu", true)?;
    let hd = inputs.head_cols();
    let f_raw = inputs.f_raw_cpu()?;
    let grads = fused_kda_gate_element_grads_cpu(inputs, &f_raw);

    let mut d_f_a = vec![0.0_f32; inputs.seq_len * inputs.rank];
    gemm_f32_cpu(
        &grads.g_pre,
        inputs.f_b,
        &mut d_f_a,
        GemmF32Spec::new(inputs.seq_len, inputs.rank, hd, GemmLayout::NN),
    )?;
    let mut d_f_b = vec![0.0_f32; hd * inputs.rank];
    gemm_f32_cpu(
        &grads.g_pre,
        inputs.f_a,
        &mut d_f_b,
        GemmF32Spec::new(hd, inputs.rank, inputs.seq_len, GemmLayout::TN),
    )?;

    Ok(FusedKdaGateBackwardGrads {
        d_a_log: grads.a_log,
        d_dt_bias: grads.dt_bias,
        d_f_a,
        d_f_b,
        d_b_proj: grads.b_proj,
    })
}

/// GPU implementation of `fused_kda_gate_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn fused_kda_gate_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    inputs: &FusedKdaGateBackwardInputs<'_>,
) -> Result<FusedKdaGateBackwardGrads> {
    const KERNEL: &str = "fused_kda_gate_backward_gpu";
    inputs.check_gate_lengths(KERNEL, true)?;
    let hd = inputs.head_cols();
    let total = inputs.seq_len * hd;
    let beta_len = inputs.seq_len * inputs.num_heads;
    let mut f_raw = vec![0.0_f32; total];
    gemm_f32_host_on_gpu(
        device,
        inputs.f_a,
        inputs.f_b,
        &mut f_raw,
        GemmF32Spec::new(inputs.seq_len, hd, inputs.rank, GemmLayout::NT),
    )?;

    let kernel = compile_wave1_kernel(
        device.as_ref(),
        ID_FUSED_KDA_GATE_BACKWARD,
        ENTRY_FUSED_KDA_GATE_BACKWARD,
    )?;

    // `aux` packs `[a_log | b_proj | d_beta]`; the kernel overwrites the `b_proj` span with `d_b_proj`.
    let mut packed_aux = Vec::with_capacity(inputs.num_heads + 2 * beta_len);
    packed_aux.extend_from_slice(inputs.a_log);
    packed_aux.extend_from_slice(inputs.b_proj);
    packed_aux.extend_from_slice(inputs.d_beta);

    let f_raw_gpu = gpu_from_f32(device, &f_raw)?;
    let dt_bias_gpu = gpu_from_f32(device, inputs.dt_bias)?;
    let d_alpha_gpu = gpu_from_f32(device, inputs.d_alpha)?;
    let d_g_pre_gpu = gpu_zeros_f32(device, total)?;
    let d_a_elem_gpu = gpu_zeros_f32(device, total)?;
    let aux_gpu = gpu_from_f32(device, &packed_aux)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let seq_u32 = u32::try_from(inputs.seq_len).map_err(|e| Error::Compute(format!("{e}")))?;
    let heads_u32 = u32::try_from(inputs.num_heads).map_err(|e| Error::Compute(format!("{e}")))?;
    let dim_u32 = u32::try_from(inputs.head_dim).map_err(|e| Error::Compute(format!("{e}")))?;
    let total_u32 = seq_u32 * heads_u32 * dim_u32;

    let params = Wave1BackwardParams {
        dim0: seq_u32,
        dim1: heads_u32,
        dim2: dim_u32,
        flags: u32::from(inputs.use_softplus),
        scalar0: inputs.lower_bound,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };

    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(total_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &f_raw_gpu,
            &dt_bias_gpu,
            &d_alpha_gpu,
            &dummy_words,
            &d_g_pre_gpu,
            &d_a_elem_gpu,
            &aux_gpu,
        ],
        &params,
    )?;

    let d_g_pre = d_g_pre_gpu.read_f32()?;
    let d_a_elem = d_a_elem_gpu.read_f32()?;
    let aux_out = aux_gpu.read_f32()?;

    let d_b_proj = aux_out
        .get(inputs.num_heads..inputs.num_heads + beta_len)
        .ok_or_else(|| Error::Compute(format!("{KERNEL}: aux readback shorter than expected")))?
        .to_vec();
    let mut d_dt_bias = vec![0.0_f32; hd];
    let mut d_a_log = vec![0.0_f32; inputs.num_heads];
    for (d_g_pre_row, d_a_row) in d_g_pre.chunks_exact(hd).zip(d_a_elem.chunks_exact(hd)) {
        for (dst, &dg) in d_dt_bias.iter_mut().zip(d_g_pre_row) {
            *dst += dg;
        }
        for (d_a_slot, head) in d_a_log
            .iter_mut()
            .zip(d_a_row.chunks_exact(inputs.head_dim))
        {
            for &v in head {
                *d_a_slot += v;
            }
        }
    }

    let mut d_f_a = vec![0.0_f32; inputs.seq_len * inputs.rank];
    gemm_f32_host_on_gpu(
        device,
        &d_g_pre,
        inputs.f_b,
        &mut d_f_a,
        GemmF32Spec::new(inputs.seq_len, inputs.rank, hd, GemmLayout::NN),
    )?;
    let mut d_f_b = vec![0.0_f32; hd * inputs.rank];
    gemm_f32_host_on_gpu(
        device,
        &d_g_pre,
        inputs.f_a,
        &mut d_f_b,
        GemmF32Spec::new(hd, inputs.rank, inputs.seq_len, GemmLayout::TN),
    )?;

    Ok(FusedKdaGateBackwardGrads {
        d_a_log,
        d_dt_bias,
        d_f_a,
        d_f_b,
        d_b_proj,
    })
}

// ============================================================================
// 7. Chunked Cross-Entropy Backward, AdamW Step, and Global Norm
// ============================================================================

/// Shape specification for `chunked_cross_entropy_backward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkedCrossEntropySpec {
    /// Number of tokens (`seq_len`).
    pub seq_len: usize,
    /// Hidden dimension of `hidden` and `lm_head` rows.
    pub hidden_dim: usize,
    /// Vocabulary size (`lm_head` rows).
    pub vocab_size: usize,
    /// Tokens per logits chunk (`> 0`).
    pub chunk_tokens: usize,
}

impl ChunkedCrossEntropySpec {
    fn validate(self, hidden_len: usize, lm_head_len: usize, targets_len: usize) -> Result<()> {
        if hidden_len < self.seq_len * self.hidden_dim
            || lm_head_len < self.vocab_size * self.hidden_dim
            || targets_len < self.seq_len
            || self.seq_len == 0
            || self.chunk_tokens == 0
            || self.hidden_dim == 0
            || self.vocab_size == 0
        {
            return Err(Error::InvalidShape(
                "chunked_cross_entropy_backward: invalid dimensions".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Turn one chunk of raw logits into `d_logits = (softmax - onehot) / N` and return its loss.
fn cross_entropy_rows_in_place(
    d_logits: &mut [f32],
    targets: &[u32],
    vocab_size: usize,
    inv_n: f32,
) -> Result<f32> {
    let mut total_loss = 0.0_f32;
    for (row, &target_id) in d_logits.chunks_exact_mut(vocab_size).zip(targets) {
        let target = usize::try_from(target_id).map_err(|err| {
            Error::InvalidShape(format!(
                "chunked_cross_entropy_backward: target {target_id}: {err}"
            ))
        })?;
        let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f32;
        for v in row.iter_mut() {
            *v = (*v - max_l).exp();
            sum_exp += *v;
        }
        for (v_idx, v) in row.iter_mut().enumerate() {
            let p = *v / sum_exp;
            if v_idx == target {
                total_loss -= p.max(CROSS_ENTROPY_PROB_FLOOR).ln() * inv_n;
                *v = (p - 1.0) * inv_n;
            } else {
                *v = p * inv_n;
            }
        }
    }
    Ok(total_loss)
}

/// Shared chunked cross-entropy driver; `gemm` runs `gemm_f32` on the CPU or the GPU.
fn chunked_cross_entropy_backward_with<G>(
    hidden: &[f32],
    lm_head: &[f32],
    targets: &[u32],
    spec: ChunkedCrossEntropySpec,
    mut gemm: G,
) -> Result<(f32, Vec<f32>, Vec<f32>)>
where
    G: FnMut(&[f32], &[f32], &mut [f32], GemmF32Spec) -> Result<()>,
{
    const KERNEL: &str = "chunked_cross_entropy_backward";
    spec.validate(hidden.len(), lm_head.len(), targets.len())?;
    let ChunkedCrossEntropySpec {
        seq_len,
        hidden_dim,
        vocab_size,
        chunk_tokens,
    } = spec;
    let hidden = checked_prefix(hidden, seq_len * hidden_dim, KERNEL)?;
    let targets = checked_prefix(targets, seq_len, KERNEL)?;
    let inv_n = 1.0 / exact_f32(seq_len)?;
    let mut total_loss = 0.0_f32;
    let mut d_hidden = vec![0.0_f32; seq_len * hidden_dim];
    let mut d_lm_head = vec![0.0_f32; vocab_size * hidden_dim];

    let chunk_elems = chunk_tokens * hidden_dim;
    let chunks = hidden
        .chunks(chunk_elems)
        .zip(targets.chunks(chunk_tokens))
        .zip(d_hidden.chunks_mut(chunk_elems));
    for ((h_chunk, target_chunk), d_hidden_chunk) in chunks {
        let c_len = target_chunk.len();
        let mut d_logits = vec![0.0_f32; c_len * vocab_size];
        gemm(
            h_chunk,
            lm_head,
            &mut d_logits,
            GemmF32Spec::new(c_len, vocab_size, hidden_dim, GemmLayout::NT),
        )?;
        total_loss += cross_entropy_rows_in_place(&mut d_logits, target_chunk, vocab_size, inv_n)?;
        gemm(
            &d_logits,
            lm_head,
            d_hidden_chunk,
            GemmF32Spec::new(c_len, hidden_dim, vocab_size, GemmLayout::NN),
        )?;
        gemm(
            &d_logits,
            h_chunk,
            &mut d_lm_head,
            GemmF32Spec::new(vocab_size, hidden_dim, c_len, GemmLayout::TN)
                .with_alpha_beta(1.0, 1.0),
        )?;
    }
    Ok((total_loss, d_hidden, d_lm_head))
}

/// CPU reference for `chunked_cross_entropy` forward loss and gradients `(d_hidden, d_lm_head)`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn chunked_cross_entropy_backward_cpu(
    hidden: &[f32],
    lm_head: &[f32],
    targets: &[u32],
    spec: ChunkedCrossEntropySpec,
) -> Result<(f32, Vec<f32>, Vec<f32>)> {
    chunked_cross_entropy_backward_with(hidden, lm_head, targets, spec, gemm_f32_cpu)
}

/// GPU implementation of `chunked_cross_entropy_backward` using `gemm_f32` on each token chunk.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn chunked_cross_entropy_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    hidden: &[f32],
    lm_head: &[f32],
    targets: &[u32],
    spec: ChunkedCrossEntropySpec,
) -> Result<(f32, Vec<f32>, Vec<f32>)> {
    chunked_cross_entropy_backward_with(hidden, lm_head, targets, spec, |a, b, c, gemm_spec| {
        gemm_f32_host_on_gpu(device, a, b, c, gemm_spec)
    })
}

/// Hyperparameters of one `adamw_step` update (decoupled weight decay, bias-corrected moments).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWStepHyperParams {
    /// Learning rate.
    pub lr: f32,
    /// First-moment exponential decay (`beta_1`).
    pub beta1: f32,
    /// Second-moment exponential decay (`beta_2`).
    pub beta2: f32,
    /// Numerical stability epsilon.
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// 1-based optimizer step used for bias correction (`> 0`).
    pub step: u32,
    /// Scale applied to every gradient before the update (loss-scaling inverse).
    pub grad_scale: f32,
}

impl AdamWStepHyperParams {
    /// Bias corrections `(1 - beta1^step, 1 - beta2^step)`.
    fn bias_corrections(self) -> Result<(f32, f32)> {
        let step_i32 = i32::try_from(self.step).map_err(|err| {
            Error::InvalidShape(format!(
                "adamw_step: step {} exceeds i32::MAX for powi: {err}",
                self.step
            ))
        })?;
        Ok((
            1.0 - self.beta1.powi(step_i32),
            1.0 - self.beta2.powi(step_i32),
        ))
    }
}

/// CPU reference for `adamw_step` (decoupled weight decay with bias-corrected 1st and 2nd moments).
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if slice lengths mismatch, `step == 0`, or `step` exceeds `i32::MAX`.
pub fn adamw_step_cpu(
    params: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grads: &[f32],
    hyper: AdamWStepHyperParams,
) -> Result<()> {
    if params.len() != grads.len()
        || params.len() != m.len()
        || params.len() != v.len()
        || hyper.step == 0
    {
        return Err(Error::InvalidShape(
            "adamw_step_cpu: invalid slice lengths or step == 0".to_owned(),
        ));
    }
    let (bc1, bc2) = hyper.bias_corrections()?;
    for (((p, m_val), v_val), &g_raw) in params
        .iter_mut()
        .zip(m.iter_mut())
        .zip(v.iter_mut())
        .zip(grads.iter())
    {
        let g = g_raw * hyper.grad_scale;
        *m_val = hyper.beta1 * (*m_val) + (1.0 - hyper.beta1) * g;
        *v_val = hyper.beta2 * (*v_val) + (1.0 - hyper.beta2) * g * g;
        let m_hat = *m_val / bc1;
        let v_hat = *v_val / bc2;
        *p = (*p) * (1.0 - hyper.lr * hyper.weight_decay)
            - hyper.lr * (m_hat / (v_hat.sqrt() + hyper.eps));
    }
    Ok(())
}

/// GPU implementation of `adamw_step`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn adamw_step_gpu(
    device: &Arc<dyn ComputeDevice>,
    params: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grads: &[f32],
    hyper: AdamWStepHyperParams,
) -> Result<()> {
    const KERNEL: &str = "adamw_step_gpu";
    let kernel = compile_wave1_kernel(device.as_ref(), ID_ADAMW_AND_NORM, ENTRY_ADAMW_AND_NORM)?;
    let n = params.len();
    let (bc1, bc2) = hyper.bias_corrections()?;
    let aux = [hyper.weight_decay, bc1, bc2, hyper.grad_scale];
    let g_gpu = gpu_from_f32(device, grads)?;
    let aux_gpu = gpu_from_f32(device, &aux)?;
    let p_gpu = gpu_from_f32(device, params)?;
    let m_gpu = gpu_from_f32(device, m)?;
    let v_gpu = gpu_from_f32(device, v)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let n_u32 = u32::try_from(n).map_err(|e| Error::Compute(format!("{e}")))?;
    let push = Wave1BackwardParams {
        dim0: n_u32,
        dim1: 0,
        dim2: 0,
        flags: ADAMW_MODE_STEP,
        scalar0: hyper.lr,
        scalar1: hyper.beta1,
        scalar2: hyper.beta2,
        scalar3: hyper.eps,
    };
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(n_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &g_gpu,
            &aux_gpu,
            &dummy_floats,
            &dummy_words,
            &p_gpu,
            &m_gpu,
            &v_gpu,
        ],
        &push,
    )?;

    let p_out = p_gpu.read_f32()?;
    let m_out = m_gpu.read_f32()?;
    let v_out = v_gpu.read_f32()?;
    params.copy_from_slice(checked_prefix(&p_out, n, KERNEL)?);
    m.copy_from_slice(checked_prefix(&m_out, n, KERNEL)?);
    v.copy_from_slice(checked_prefix(&v_out, n, KERNEL)?);
    Ok(())
}

/// CPU reference for `global_norm`: computes `sqrt(sum_i g_i^2)`.
#[must_use]
pub fn global_norm_cpu(grads: &[f32]) -> f32 {
    grads.iter().map(|&g| g * g).sum::<f32>().sqrt()
}

/// GPU implementation of `global_norm`: computes squared elements on GPU and reduces to `sqrt(sum_i g_i^2)`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn global_norm_gpu(device: &Arc<dyn ComputeDevice>, grads: &[f32]) -> Result<f32> {
    let kernel = compile_wave1_kernel(device.as_ref(), ID_ADAMW_AND_NORM, ENTRY_ADAMW_AND_NORM)?;
    let n = grads.len();
    let g_gpu = gpu_from_f32(device, grads)?;
    let sq_gpu = gpu_zeros_f32(device, n)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let n_u32 = u32::try_from(n).map_err(|e| Error::Compute(format!("{e}")))?;
    let push = Wave1BackwardParams {
        dim0: n_u32,
        dim1: 0,
        dim2: 0,
        flags: ADAMW_MODE_SQUARE,
        scalar0: 0.0,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(n_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &g_gpu,
            &dummy_floats,
            &dummy_floats,
            &dummy_words,
            &sq_gpu,
            &dummy_floats,
            &dummy_floats,
        ],
        &push,
    )?;

    let sq = sq_gpu.read_f32()?;
    Ok(checked_prefix(&sq, n, "global_norm_gpu")?
        .iter()
        .sum::<f32>()
        .sqrt())
}

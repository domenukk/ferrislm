//! Fused KDA prologue (`short_conv1d_decode` + `kda_norm_qk` + `kda_gating`) and
//! fused KDA recurrent + gated `RMSNorm` (`L115.A.3`) kernels.

use bytemuck::{Pod, Zeroable};
use flm_common::Result;
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use super::kda::{KdaGatingCpuInputs, kda_gating_cpu, kda_norm_qk_cpu_mode, kda_recurrent_cpu};
use crate::tensor::GpuTensor;

/// Kernel identifier for fused KDA prologue (`short_conv1d_decode` + `kda_norm_qk` + `kda_gating`, `L115.A.3`).
pub const ID_KDA_PROLOGUE_FUSED: KernelId = KernelId::new("kda_prologue_fused");
/// Entry point name for `kda_prologue_fused.tmpl.wgsl` (`L115.A.3`).
pub const KDA_PROLOGUE_FUSED_ENTRY: &str = "kda_prologue_fused_kernel";
/// Kernel identifier for fused KDA recurrent + gated `RMSNorm` (`L115.A.3`).
pub const ID_KDA_RECURRENT_RMSNORM_GATED: KernelId = KernelId::new("kda_recurrent_rmsnorm_gated");
/// Entry point name for `kda_recurrent_rmsnorm_gated.tmpl.wgsl` (`L115.A.3`).
pub const KDA_RECURRENT_RMSNORM_GATED_ENTRY: &str = "kda_recurrent_rmsnorm_gated_kernel";
/// Flag bit in [`KdaPrologueFusedParams::use_softplus`] enabling Qwen softplus decay gating.
pub const KDA_PROLOGUE_SOFTPLUS_FLAG: u32 = 1;
/// Flag bit in [`KdaPrologueFusedParams::use_softplus`] indicating per-head (`[num_heads]`) `f_raw`.
pub const KDA_PROLOGUE_COMPACT_F_FLAG: u32 = 2;

/// Push-constant parameters for `kda_prologue_fused_kernel` (`L115.A.3`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct KdaPrologueFusedParams {
    /// Number of attention heads.
    pub num_heads: u32,
    /// Head dimension.
    pub head_dim: u32,
    /// Query L2/RMS scale factor.
    pub scale: f32,
    /// Normalization epsilon.
    pub eps: f32,
    /// Decay lower bound.
    pub lower_bound: f32,
    /// Non-zero when Qwen RMS-style Q/K norm is active.
    pub use_rms_norm: u32,
    /// Non-zero when Qwen softplus decay gating is active.
    pub use_softplus: u32,
}

/// Push-constant parameters for `kda_recurrent_rmsnorm_gated_kernel` (`L115.A.3`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct KdaRecurrentRmsnormGatedParams {
    /// Number of attention heads.
    pub num_heads: u32,
    /// Head dimension.
    pub head_dim: u32,
    /// Gated `RMSNorm` epsilon.
    pub eps: f32,
    /// Non-zero when `SiLU` gate activation is active instead of sigmoid.
    pub use_silu: u32,
}

/// Inputs for CPU reference [`kda_prologue_fused_cpu`] (`L115.A.3`).
#[derive(Debug)]
pub struct KdaPrologueFusedCpuInputs<'a> {
    /// Query activation buffer (`[num_heads * head_dim]`), convolved and normalized in-place.
    pub q_inout: &'a mut [f32],
    /// Query depthwise conv weights (`[num_heads * head_dim * 4]`).
    pub q_weight: &'a [f32],
    /// Query rolling conv state (`[num_heads * head_dim * 3]`), updated in-place.
    pub q_state: &'a mut [f32],
    /// Key activation buffer (`[num_heads * head_dim]`), convolved and normalized in-place.
    pub k_inout: &'a mut [f32],
    /// Key depthwise conv weights (`[num_heads * head_dim * 4]`).
    pub k_weight: &'a [f32],
    /// Key rolling conv state (`[num_heads * head_dim * 3]`), updated in-place.
    pub k_state: &'a mut [f32],
    /// Value activation buffer (`[num_heads * head_dim]`), convolved in-place.
    pub v_inout: &'a mut [f32],
    /// Value depthwise conv weights (`[num_heads * head_dim * 4]`).
    pub v_weight: &'a [f32],
    /// Value rolling conv state (`[num_heads * head_dim * 3]`), updated in-place.
    pub v_state: &'a mut [f32],
    /// Forget gate raw projection (`[num_heads * head_dim]`).
    pub f_raw: &'a [f32],
    /// Beta raw projection (`[num_heads]`).
    pub b_raw: &'a [f32],
    /// Per-head log decay multiplier (`[num_heads]`).
    pub a_log: &'a [f32],
    /// Per-channel delta-t bias (`[num_heads * head_dim]`).
    pub dt_bias: &'a [f32],
    /// Output per-channel decay (`[num_heads * head_dim]`).
    pub decay: &'a mut [f32],
    /// Output per-head beta (`[num_heads]`).
    pub beta: &'a mut [f32],
    /// Push-constant parameters.
    pub params: KdaPrologueFusedParams,
}

/// Canonical CPU reference for `kda_prologue_fused_kernel` (`L115.A.3`).
pub fn kda_prologue_fused_cpu(inputs: &mut KdaPrologueFusedCpuInputs<'_>) {
    let proj_dim = (inputs.params.num_heads as usize) * (inputs.params.head_dim as usize);
    let mut tmp = vec![0.0f32; proj_dim];
    for (inout, weight, state) in [
        (&mut inputs.q_inout, inputs.q_weight, &mut inputs.q_state),
        (&mut inputs.k_inout, inputs.k_weight, &mut inputs.k_state),
        (&mut inputs.v_inout, inputs.v_weight, &mut inputs.v_state),
    ] {
        crate::kernels::conv::short_conv1d_decode_cpu(inout, weight, state, &mut tmp);
        inout.copy_from_slice(&tmp);
    }
    kda_norm_qk_cpu_mode(
        inputs.q_inout,
        inputs.k_inout,
        inputs.params.num_heads as usize,
        inputs.params.head_dim as usize,
        inputs.params.scale,
        inputs.params.eps,
        inputs.params.use_rms_norm != 0,
    );
    let num_heads = inputs.params.num_heads as usize;
    let head_dim = inputs.params.head_dim as usize;
    let compact_f = ((inputs.params.use_softplus & KDA_PROLOGUE_COMPACT_F_FLAG) != 0)
        || (head_dim > 1 && inputs.f_raw.len() < proj_dim);
    let expanded_f_raw: Option<Vec<f32>> = if compact_f {
        let mut buf = vec![0.0_f32; proj_dim];
        for h in 0..num_heads {
            let hv = match inputs.f_raw.get(h) {
                Some(&v) => v,
                None => 0.0,
            };
            if let Some(dst) = buf.get_mut(h * head_dim..(h + 1) * head_dim) {
                dst.fill(hv);
            }
        }
        Some(buf)
    } else {
        None
    };
    let f_raw_slice: &[f32] = match expanded_f_raw.as_deref() {
        Some(s) => s,
        None => inputs.f_raw,
    };
    kda_gating_cpu(&mut KdaGatingCpuInputs {
        f_raw: f_raw_slice,
        b_raw: inputs.b_raw,
        a_log: inputs.a_log,
        dt_bias: inputs.dt_bias,
        decay: inputs.decay,
        beta: inputs.beta,
        num_heads,
        head_dim,
        lower_bound: inputs.params.lower_bound,
        use_softplus: (inputs.params.use_softplus & KDA_PROLOGUE_SOFTPLUS_FLAG) != 0,
    });
}

/// Inputs for CPU reference [`kda_recurrent_rmsnorm_gated_cpu`] (`L115.A.3`).
#[derive(Debug)]
pub struct KdaRecurrentRmsnormGatedCpuInputs<'a> {
    /// Normalized query (`[num_heads * head_dim]`).
    pub q: &'a [f32],
    /// Normalized key (`[num_heads * head_dim]`).
    pub k: &'a [f32],
    /// Convolved value (`[num_heads * head_dim]`).
    pub v: &'a [f32],
    /// Per-channel decay (`[num_heads * head_dim]`).
    pub decay: &'a [f32],
    /// Per-head beta (`[num_heads]`).
    pub beta: &'a [f32],
    /// Recurrent state (`[num_heads * head_dim * head_dim]`), updated in-place.
    pub state: &'a mut [f32],
    /// Gated `RMSNorm` weight (`[head_dim]`).
    pub norm_weight: &'a [f32],
    /// Output gate projection (`[num_heads * head_dim]`).
    pub gate: &'a [f32],
    /// Output activation (`[num_heads * head_dim]`).
    pub out: &'a mut [f32],
    /// Push-constant parameters.
    pub params: KdaRecurrentRmsnormGatedParams,
}

/// Canonical CPU reference for `kda_recurrent_rmsnorm_gated_kernel` (`L115.A.3`).
pub fn kda_recurrent_rmsnorm_gated_cpu(inputs: &mut KdaRecurrentRmsnormGatedCpuInputs<'_>) {
    let (num_heads, head_dim) = (
        inputs.params.num_heads as usize,
        inputs.params.head_dim as usize,
    );
    let mut ssm_out = vec![0.0f32; num_heads * head_dim];
    kda_recurrent_cpu(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.decay,
        inputs.beta,
        inputs.state,
        &mut ssm_out,
    );
    for h in 0..num_heads {
        let range = (h * head_dim)..((h + 1) * head_dim);
        if let (Some(x_h), Some(g_h), Some(out_h)) = (
            ssm_out.get(range.clone()),
            inputs.gate.get(range.clone()),
            inputs.out.get_mut(range),
        ) {
            crate::kernels::norm::rmsnorm_gated_cpu_mode(
                x_h,
                inputs.norm_weight,
                g_h,
                inputs.params.eps,
                inputs.params.use_silu != 0,
                out_h,
            );
        }
    }
}

/// GPU tensor bundle for [`kda_prologue_fused_gpu`] (`L115.A.3`).
#[derive(Debug)]
pub struct KdaPrologueFusedTensors<'a> {
    /// Query tensor (`read_write`).
    pub q_inout: &'a GpuTensor,
    /// Query conv weight (`read`).
    pub q_weight: &'a GpuTensor,
    /// Query conv state (`read_write`).
    pub q_state: &'a GpuTensor,
    /// Key tensor (`read_write`).
    pub k_inout: &'a GpuTensor,
    /// Key conv weight (`read`).
    pub k_weight: &'a GpuTensor,
    /// Key conv state (`read_write`).
    pub k_state: &'a GpuTensor,
    /// Value tensor (`read_write`).
    pub v_inout: &'a GpuTensor,
    /// Value conv weight (`read`).
    pub v_weight: &'a GpuTensor,
    /// Value conv state (`read_write`).
    pub v_state: &'a GpuTensor,
    /// Forget gate raw tensor (`read`).
    pub f_raw: &'a GpuTensor,
    /// Beta raw tensor (`read`).
    pub b_raw: &'a GpuTensor,
    /// Log decay rate tensor (`read`).
    pub a_log: &'a GpuTensor,
    /// Delta-t bias tensor (`read`).
    pub dt_bias: &'a GpuTensor,
    /// Decay output tensor (`read_write`).
    pub decay: &'a GpuTensor,
    /// Beta output tensor (`read_write`).
    pub beta: &'a GpuTensor,
}

/// Dispatch `kda_prologue_fused_kernel` synchronously on GPU (`L115.A.3`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if dispatch fails.
pub fn kda_prologue_fused_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &KdaPrologueFusedTensors<'_>,
    params: &KdaPrologueFusedParams,
) -> Result<()> {
    super::dispatch_kernel_sync(
        tensors.q_inout.device().as_ref(),
        kernel,
        Dispatch::x(params.num_heads),
        &[
            tensors.q_inout,
            tensors.q_weight,
            tensors.q_state,
            tensors.k_inout,
            tensors.k_weight,
            tensors.k_state,
            tensors.v_inout,
            tensors.v_weight,
            tensors.v_state,
            tensors.f_raw,
            tensors.b_raw,
            tensors.a_log,
            tensors.dt_bias,
            tensors.decay,
            tensors.beta,
        ],
        params,
    )
}

/// GPU tensor bundle for [`kda_recurrent_rmsnorm_gated_gpu`] (`L115.A.3`).
#[derive(Debug)]
pub struct KdaRecurrentRmsnormGatedTensors<'a> {
    /// Normalized query (`read`).
    pub q: &'a GpuTensor,
    /// Normalized key (`read`).
    pub k: &'a GpuTensor,
    /// Convolved value (`read`).
    pub v: &'a GpuTensor,
    /// Per-channel decay (`read`).
    pub decay: &'a GpuTensor,
    /// Per-head beta (`read`).
    pub beta: &'a GpuTensor,
    /// Recurrent state (`read_write`).
    pub state: &'a GpuTensor,
    /// Gated `RMSNorm` weight (`read`).
    pub norm_weight: &'a GpuTensor,
    /// Output gate (`read`).
    pub gate: &'a GpuTensor,
    /// Output tensor (`read_write`).
    pub out: &'a GpuTensor,
}

/// Dispatch `kda_recurrent_rmsnorm_gated_kernel` synchronously on GPU (`L115.A.3`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if dispatch fails.
pub fn kda_recurrent_rmsnorm_gated_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &KdaRecurrentRmsnormGatedTensors<'_>,
    params: &KdaRecurrentRmsnormGatedParams,
) -> Result<()> {
    super::dispatch_kernel_sync(
        tensors.q.device().as_ref(),
        kernel,
        Dispatch::x(params.num_heads),
        &[
            tensors.q,
            tensors.k,
            tensors.v,
            tensors.decay,
            tensors.beta,
            tensors.state,
            tensors.norm_weight,
            tensors.gate,
            tensors.out,
        ],
        params,
    )
}

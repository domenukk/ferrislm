//! Single-dispatch fused `MoE` router kernel: projection + sigmoid + group top-k selection.
//!
//! Evaluates `logits = gate_weight @ x`, then performs DeepSeek-V3 / Bailing `sigmoid_group`
//! expert routing with traps T5, T6, and T7 in a single GPU dispatch, completely eliminating
//! host round-trips and intermediate logits VRAM round-trips.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

/// Kernel identifier for fused single-dispatch `MoE` router.
pub const ID_FUSED_MOE_ROUTER: KernelId = KernelId::new("fused_moe_router");
/// Kernel identifier for Pass 1 multi-workgroup coalesced `MoE` router GEMV (`L169.C.1`).
pub const ID_ROUTER_GEMV_LOGITS: KernelId = KernelId::new("router_gemv_logits");
/// Kernel identifier for Pass 2 `MoE` router group top-k selection (`L169.C.1`).
pub const ID_ROUTER_TOPK_GROUP_SELECT: KernelId = KernelId::new("router_topk_group_select");
/// Entry point name for Pass 1 `router_gemv_logits_kernel` (`L169.C.1`).
pub const ROUTER_GEMV_LOGITS_ENTRY: &str = "router_gemv_logits_kernel";
/// Entry point name for Pass 2 `router_topk_group_select_kernel` (`L169.C.1`).
pub const ROUTER_TOPK_GROUP_SELECT_ENTRY: &str = "router_topk_group_select_kernel";
/// Expert count threshold (`num_experts >= 32`) for the 2-pass split `MoE` router (`L169.C.1`).
pub const SPLIT_ROUTER_MIN_EXPERTS: usize = 32;
/// Hidden dimension threshold (`hidden_size >= 256`) for the 2-pass `vec4<f32>` split `MoE` router (`L169.C.1`).
pub const SPLIT_ROUTER_MIN_HIDDEN_SIZE: usize = 256;
/// Maximum expert count supported by single-workgroup `moe.tmpl.wgsl` shared-memory arrays (`512`).
pub const MAX_ROUTER_WORKGROUP_EXPERTS: usize = 512;
/// Kernel identifier for `softmax_topk` router.
pub const ID_SOFTMAX_TOPK: KernelId = KernelId::new("softmax_topk");
/// Kernel identifier for GPU radix-select MoE top-k router (`L148.A.2`).
pub const ID_MOE_TOPK_RADIX_SELECT: KernelId = KernelId::new("moe_topk_radix_select");
/// Entry point name for `moe_topk_radix_select.tmpl.wgsl`.
pub const MOE_TOPK_RADIX_SELECT_ENTRY: &str = "moe_topk_radix_select_main";

pub use crate::kernels::moe::{
    EXPERTS_PER_GROUP, MAX_MOE_EXPERTS, NUM_EXPERTS, NUM_GROUPS, ROUTED_SCALING, ROUTER_DENOM_EPS,
    RouterParams, TOPK, TOPK_GROUP, router_sigmoid_group_cpu, router_sigmoid_group_gpu,
};
use crate::tensor::GpuTensor;

/// Push constant parameters for `softmax_topk` router.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct SoftmaxTopkParams {
    /// Total number of experts (e.g. 8 for Mixtral, 64 for Qwen3).
    pub num_experts: u32,
    /// Number of top experts to select ($K$).
    pub top_k: u32,
    /// Whether to re-normalize selected top-k weights (1) or not (0).
    pub norm_topk: u32,
    /// Numerical stability epsilon for softmax operations.
    pub router_denom_eps: f32,
}

/// Push constant parameters for `moe_topk_radix_select` router (`L148.A.2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MoeTopkRadixParams {
    /// Total number of experts (e.g. 256 for DeepSeek-V3, 384 for Kimi-K2).
    pub num_experts: u32,
    /// Number of top experts to select ($K$, e.g. 6 or 8).
    pub top_k: u32,
    /// Whether to re-normalize selected top-k weights (1) or not (0).
    pub norm_topk: u32,
    /// Numerical stability epsilon for softmax operations.
    pub router_denom_eps: f32,
}

/// Bit 0 of [`FusedRouterParams::is_softmax`]: softmax global top-k routing.
pub const ROUTER_FLAG_SOFTMAX: u32 = 1;
/// Bit 1 of [`FusedRouterParams::is_softmax`]: additive raw router logit bias.
///
/// Adds `expert_bias[e]` directly to raw router logits before top-k selection and
/// softmax/sigmoid (`gpt-oss` `ffn_gate_inp.bias`, distinct from `DeepSeek`'s post-sigmoid
/// selection-only `exp_probs_b.bias`).
pub const ROUTER_FLAG_LOGIT_BIAS: u32 = 2;

/// Push constant parameters for fused single-dispatch `MoE` router.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct FusedRouterParams {
    /// Hidden dimension of input vector $x$.
    pub hidden_dim: u32,
    /// Scaling factor for routing weights (typically 2.5).
    pub routed_scaling: f32,
    /// Number of top groups to keep (typically 4).
    pub topk_group: u32,
    /// Numerical stability epsilon for softmax operations.
    pub router_denom_eps: f32,
    /// Slot offset added to selected expert indices for direct resident slot addressing.
    pub slot_base: u32,
    /// Number of experts (0 defaults to `NUM_EXPERTS` = 128).
    pub num_experts: u32,
    /// Non-zero to use softmax global top-k routing instead of sigmoid group routing.
    pub is_softmax: u32,
    /// Number of top experts to select (0 defaults to `TOPK` = 8).
    pub top_k: u32,
}

/// Inputs for single-dispatch fused `MoE` router CPU reference.
#[derive(Debug)]
pub struct RouterSingleDispatchCpuInputs<'a> {
    /// Activation vector $x$.
    pub x: &'a [f32],
    /// Unquantized BF16 / F32 gate projection weights $W_{\text{gate}}$.
    pub gate_weight: &'a [f32],
    /// Expert bias vector applied to selection scores only (Trap T6).
    pub expert_bias: &'a [f32],
    /// Hidden dimension size.
    pub hidden_dim: usize,
    /// Routing scaling factor (typically 2.5).
    pub routed_scaling: f32,
    /// Number of top groups to keep (typically 4).
    pub topk_group: usize,
    /// Selected expert indices.
    pub out_indices: &'a mut [u32; TOPK],
    /// Normalized routing weights.
    pub out_weights: &'a mut [f32; TOPK],
}

/// Exact CPU reference for fused single-dispatch `MoE` router:
/// 1. Computes `logits = gate_weight @ x`
/// 2. Performs DeepSeek-V3 / Bailing `sigmoid_group` routing with traps T5, T6, T7.
///
/// # Panics
///
/// Panics if input slice dimensions do not match `hidden_dim` or `expert_bias.len()`.
pub fn router_single_dispatch_cpu(inputs: &mut RouterSingleDispatchCpuInputs<'_>) {
    let num_experts = inputs.expert_bias.len();
    assert!(num_experts > 0 && num_experts <= MAX_MOE_EXPERTS);
    assert_eq!(inputs.x.len(), inputs.hidden_dim);
    assert_eq!(inputs.gate_weight.len(), num_experts * inputs.hidden_dim);

    let mut logits_buf = [0.0f32; MAX_MOE_EXPERTS];
    let logits = logits_buf.get_mut(..num_experts).unwrap_or(&mut []);
    router_gemv_logits_cpu(inputs.x, inputs.gate_weight, inputs.hidden_dim, logits);

    router_sigmoid_group_cpu(
        logits,
        inputs.expert_bias,
        inputs.routed_scaling,
        inputs.topk_group,
        inputs.out_indices,
        inputs.out_weights,
    );
}

/// Tensors for single-dispatch fused `MoE` router GPU execution.
#[derive(Debug)]
pub struct RouterSingleDispatchTensors<'a> {
    /// Input activation vector $x$.
    pub x: &'a GpuTensor,
    /// Gate projection weights $W_{\text{gate}}$.
    pub gate_weight: &'a GpuTensor,
    /// Expert bias vector.
    pub expert_bias: &'a GpuTensor,
    /// Output buffer for selected top-k expert indices.
    pub out_indices: &'a GpuTensor,
    /// Output buffer for normalized routing weights.
    pub out_weights: &'a GpuTensor,
}

/// Dispatch fused single-dispatch `MoE` router on GPU: projection + sigmoid + group top-k selection.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn router_single_dispatch_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &RouterSingleDispatchTensors<'_>,
    hidden_dim: usize,
    routed_scaling: f32,
    topk_group: usize,
) -> Result<()> {
    let num_experts_usize = tensors.expert_bias.numel();
    if num_experts_usize > MAX_ROUTER_WORKGROUP_EXPERTS {
        return Err(Error::InvalidShape(format!(
            "router_single_dispatch_gpu num_experts ({num_experts_usize}) exceeds maximum {MAX_ROUTER_WORKGROUP_EXPERTS}"
        )));
    }
    let num_experts = u32::try_from(num_experts_usize)
        .map_err(|e| Error::Compute(format!("num_experts overflow: {e}")))?;
    let params = FusedRouterParams {
        hidden_dim: u32::try_from(hidden_dim)
            .map_err(|e| Error::Compute(format!("hidden_dim overflow: {e}")))?,
        routed_scaling,
        topk_group: u32::try_from(topk_group)
            .map_err(|e| Error::Compute(format!("topk_group overflow: {e}")))?,
        router_denom_eps: ROUTER_DENOM_EPS,
        slot_base: 0,
        num_experts,
        is_softmax: 0,
        top_k: 0,
    };

    crate::kernels::dispatch_kernel_sync(
        tensors.x.device().as_ref(),
        kernel,
        Dispatch::linear(1),
        &[
            tensors.x,
            tensors.gate_weight,
            tensors.expert_bias,
            tensors.out_indices,
            tensors.out_weights,
        ],
        &params,
    )
}

/// CPU reference for Pass 1 (`router_gemv_logits_kernel`, `L169.C.1`): `out_logits[e] = dot(gate_weight[e], x)`.
///
/// # Panics
///
/// Panics if `x.len() != hidden_dim` or `gate_weight.len() != out_logits.len() * hidden_dim`.
pub fn router_gemv_logits_cpu(
    x: &[f32],
    gate_weight: &[f32],
    hidden_dim: usize,
    out_logits: &mut [f32],
) {
    assert_eq!(x.len(), hidden_dim);
    assert_eq!(gate_weight.len(), out_logits.len() * hidden_dim);
    for (logit, row) in out_logits
        .iter_mut()
        .zip(gate_weight.chunks_exact(hidden_dim))
    {
        let mut sum = 0.0f32;
        for (&xi, &wi) in x.iter().zip(row) {
            sum += xi * wi;
        }
        *logit = sum;
    }
}

/// Dispatch Pass 1 (`router_gemv_logits_kernel`) + Pass 2 (`router_topk_group_select_kernel`) split MoE router on GPU (`L169.C.1`).
///
/// # Errors
///
/// Returns an error if dispatching either GPU kernel fails or dimensions overflow `u32`.
pub fn router_split_dispatch_gpu(
    gemv_kernel: &dyn ComputeKernel,
    select_kernel: &dyn ComputeKernel,
    tensors: &RouterSingleDispatchTensors<'_>,
    router_logits: &GpuTensor,
    params: &FusedRouterParams,
) -> Result<()> {
    let split = RouterSplitDispatchTensors {
        x: tensors.x,
        gate_weight: tensors.gate_weight,
        router_logits,
        expert_bias: tensors.expert_bias,
        out_indices: tensors.out_indices,
        out_weights: tensors.out_weights,
    };
    router_split_gemv_dispatch_gpu(gemv_kernel, select_kernel, &split, params)
}

/// Expert count threshold at or above which 4-pass 8-bit radix select is used (`E >= 256`).
pub const RADIX_SELECT_MIN_EXPERTS: usize = 256;

/// Maximum expert count handled by the power-of-two bitonic network (`E <= 128`).
pub const BITONIC_SELECT_MAX_EXPERTS: usize = 128;

/// Maps an IEEE-754 `f32` to a monotonically ordered `u32` key (preserving total order across
/// negative numbers, `-0.0`/`+0.0`, subnormals, and positive numbers).
#[inline]
#[must_use]
pub fn float_to_sortable_u32(val: f32) -> u32 {
    let canonical = if val == 0.0 { 0.0f32 } else { val };
    let bits = canonical.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Inverse of [`float_to_sortable_u32`].
#[inline]
#[must_use]
pub const fn sortable_u32_to_float(key: u32) -> f32 {
    let bits = if (key & 0x8000_0000) != 0 {
        key ^ 0x8000_0000
    } else {
        !key
    };
    f32::from_bits(bits)
}

#[inline]
const fn candidate_better(a: (u32, u32, f32), b: (u32, u32, f32)) -> bool {
    if a.0 == b.0 { a.1 < b.1 } else { a.0 > b.0 }
}

/// Selects the top-`k` experts for `E <= 128` using an in-place power-of-two bitonic sorting
/// network (`topk_moe.comp` parity; ties broken by ascending expert index).
///
/// # Panics
///
/// Panics if `scores.len() < top_k`, `out_indices.len() != top_k`, or `out_weights.len() != top_k`.
pub fn moe_topk_bitonic_select_cpu(
    scores: &[f32],
    top_k: usize,
    out_indices: &mut [u32],
    out_weights: &mut [f32],
) {
    assert_eq!(out_indices.len(), top_k);
    assert_eq!(out_weights.len(), top_k);
    assert!(scores.len() >= top_k);
    if top_k == 0 {
        return;
    }

    let n = scores.len().next_power_of_two();
    let mut buf = Vec::with_capacity(n);
    for (i, &s) in scores.iter().enumerate() {
        let idx = match u32::try_from(i).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        buf.push((float_to_sortable_u32(s), idx, s));
    }
    while buf.len() < n {
        buf.push((0u32, u32::MAX, f32::NEG_INFINITY));
    }

    let mut size = 2usize;
    while size <= n {
        let mut stride = size.div_euclid(2);
        while stride > 0 {
            for i in 0..n {
                let partner = i ^ stride;
                if partner > i
                    && let (Some(&cand_i), Some(&cand_p)) = (buf.get(i), buf.get(partner))
                {
                    let ascending_block = (i & size) == 0;
                    let a_better = candidate_better(cand_i, cand_p);
                    if ascending_block != a_better {
                        buf.swap(i, partner);
                    }
                }
            }
            stride = stride.div_euclid(2);
        }
        size *= 2;
    }

    for ((_, idx, val), (dst_i, dst_w)) in buf
        .iter()
        .take(top_k)
        .zip(out_indices.iter_mut().zip(out_weights.iter_mut()))
    {
        *dst_i = *idx;
        *dst_w = *val;
    }
}

/// Selects the top-`k` experts for large expert counts (`E = 256 / 512`) using 4-pass 8-bit
/// MSB-to-LSB radix selection over IEEE-754 sortable `u32` keys (`docs/design/llama_cpp_parity.md` §2.5).
///
/// Ties are broken deterministically by ascending expert index.
///
/// # Panics
///
/// Panics if `scores.len() < top_k`, `out_indices.len() != top_k`, or `out_weights.len() != top_k`.
pub fn moe_topk_radix_select_cpu(
    scores: &[f32],
    top_k: usize,
    out_indices: &mut [u32],
    out_weights: &mut [f32],
) {
    assert_eq!(out_indices.len(), top_k);
    assert_eq!(out_weights.len(), top_k);
    assert!(scores.len() >= top_k);
    if top_k == 0 {
        return;
    }

    let mut active: Vec<(u32, u32, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            (
                float_to_sortable_u32(s),
                match u32::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u32::MAX,
                },
                s,
            )
        })
        .collect();
    let mut selected: Vec<(u32, u32, f32)> = Vec::with_capacity(top_k);
    let mut k_rem = top_k;

    for pass in 0..4u32 {
        if k_rem == 0 || active.len() <= k_rem {
            break;
        }
        let shift = (3 - pass) * 8;
        let mut hist = [0usize; 256];
        for &(key, _, _) in &active {
            let bucket = ((key >> shift) & 0xFF) as usize;
            if let Some(slot) = hist.get_mut(bucket) {
                *slot += 1;
            }
        }

        let mut threshold_bucket = 0usize;
        for bucket in (0..256).rev() {
            let count = match hist.get(bucket) {
                Some(&c) => c,
                None => 0,
            };
            if count == 0 {
                continue;
            }
            if count < k_rem {
                for &cand in &active {
                    if (((cand.0 >> shift) & 0xFF) as usize) == bucket {
                        selected.push(cand);
                    }
                }
                k_rem -= count;
            } else {
                threshold_bucket = bucket;
                break;
            }
        }

        active.retain(|&(key, _, _)| (((key >> shift) & 0xFF) as usize) == threshold_bucket);
    }

    if k_rem > 0 {
        for &cand in active.iter().take(k_rem) {
            selected.push(cand);
        }
    }

    // Order the top-k selected items in descending score order (ascending expert index on ties).
    for i in 1..selected.len() {
        let mut j = i;
        while j > 0 {
            let better = if let (Some(&cj), Some(&cprev)) = (selected.get(j), selected.get(j - 1)) {
                candidate_better(cj, cprev)
            } else {
                false
            };
            if !better {
                break;
            }
            selected.swap(j - 1, j);
            j -= 1;
        }
    }

    for ((_, idx, val), (dst_i, dst_w)) in selected
        .iter()
        .take(top_k)
        .zip(out_indices.iter_mut().zip(out_weights.iter_mut()))
    {
        *dst_i = *idx;
        *dst_w = *val;
    }
}

/// Dispatches MoE top-`k` selection to 4-pass radix select for `E >= 256` and bitonic network
/// selection for `E <= 128`.
pub fn moe_topk_select_probs_cpu(
    probs: &[f32],
    top_k: usize,
    out_indices: &mut [u32],
    out_weights: &mut [f32],
) {
    if probs.len() >= RADIX_SELECT_MIN_EXPERTS || probs.len() > BITONIC_SELECT_MAX_EXPERTS {
        moe_topk_radix_select_cpu(probs, top_k, out_indices, out_weights);
    } else {
        moe_topk_bitonic_select_cpu(probs, top_k, out_indices, out_weights);
    }
}

/// Exact CPU reference for softmax top-k router (Mixtral, Qwen3-MoE, Qwen3-Coder-Next, DeepSeek-V3).
///
/// 1. Computes numerically stable softmax probabilities over all experts.
/// 2. Selects top-$K$ experts with largest probabilities via bitonic sort (`E <= 128`) or
///    radix select (`E >= 256`).
/// 3. If `norm_topk` is true, re-normalizes top-$K$ weights to sum to 1.0.
///
/// # Panics
///
/// Panics if `logits.len < top_k` or `out_indices.len != top_k` or `out_weights.len != top_k`.
pub fn router_softmax_topk_cpu(
    logits: &[f32],
    top_k: usize,
    norm_topk: bool,
    out_indices: &mut [u32],
    out_weights: &mut [f32],
) {
    assert_eq!(out_indices.len(), top_k);
    assert_eq!(out_weights.len(), top_k);
    assert!(logits.len() >= top_k);

    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum_exp = 0.0f32;
    for &l in logits {
        let e = (l - max_logit).exp();
        probs.push(e);
        sum_exp += e;
    }
    let inv_sum = 1.0 / (sum_exp + ROUTER_DENOM_EPS);
    for p in &mut probs {
        *p *= inv_sum;
    }

    moe_topk_select_probs_cpu(&probs, top_k, out_indices, out_weights);

    if norm_topk {
        let topk_sum: f32 = out_weights.iter().copied().sum();
        let inv_topk = 1.0 / (topk_sum + ROUTER_DENOM_EPS);
        for w in out_weights.iter_mut() {
            *w *= inv_topk;
        }
    }
}

/// Dispatch `softmax_topk` router kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or parameters overflow `u32`.
pub fn router_softmax_topk_gpu(
    kernel: &dyn ComputeKernel,
    logits: &GpuTensor,
    out_indices: &GpuTensor,
    out_weights: &GpuTensor,
    top_k: usize,
    norm_topk: bool,
) -> Result<()> {
    let num_experts_usize = logits.numel();
    if num_experts_usize > MAX_ROUTER_WORKGROUP_EXPERTS {
        return Err(Error::InvalidShape(format!(
            "router_softmax_topk_gpu num_experts ({num_experts_usize}) exceeds maximum {MAX_ROUTER_WORKGROUP_EXPERTS}"
        )));
    }
    let num_experts = u32::try_from(num_experts_usize)
        .map_err(|e| Error::Compute(format!("num_experts overflow: {e}")))?;
    let params = SoftmaxTopkParams {
        num_experts,
        top_k: u32::try_from(top_k).map_err(|e| Error::Compute(format!("top_k overflow: {e}")))?,
        norm_topk: u32::from(norm_topk),
        router_denom_eps: ROUTER_DENOM_EPS,
    };

    crate::kernels::dispatch_kernel_sync(
        logits.device().as_ref(),
        kernel,
        Dispatch::linear(1),
        &[logits, out_indices, out_weights],
        &params,
    )
}

/// Compiles the `moe_topk_radix_select` compute kernel (`L148.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if template parsing, rendering, or shader compilation fails.
pub fn compile_moe_topk_radix_select_kernel(
    device: &dyn ComputeDevice,
    workgroup_size: u32,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let params = crate::shader::moe_topk_radix_select::Params::builder()
        .score_dtype(crate::shader::moe_topk_radix_select::ScoreDtype::F32)
        .workgroup_size(workgroup_size)
        .build();
    crate::kernels::compile_single_variant_kernel(
        device,
        ID_MOE_TOPK_RADIX_SELECT,
        MOE_TOPK_RADIX_SELECT_ENTRY,
        Some(params.expand()),
    )
}

/// Dispatches the GPU radix-select MoE top-k router (`L148.A.2`).
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or parameters overflow `u32`.
pub fn router_moe_topk_radix_select_gpu(
    kernel: &dyn ComputeKernel,
    logits: &GpuTensor,
    out_indices: &GpuTensor,
    out_weights: &GpuTensor,
    top_k: usize,
    norm_topk: bool,
) -> Result<()> {
    let num_experts = u32::try_from(logits.numel())
        .map_err(|e| Error::Compute(format!("num_experts overflow: {e}")))?;
    let params = MoeTopkRadixParams {
        num_experts,
        top_k: u32::try_from(top_k).map_err(|e| Error::Compute(format!("top_k overflow: {e}")))?,
        norm_topk: u32::from(norm_topk),
        router_denom_eps: ROUTER_DENOM_EPS,
    };

    crate::kernels::dispatch_kernel_sync(
        logits.device().as_ref(),
        kernel,
        Dispatch::linear(1),
        &[logits, out_indices, out_weights],
        &params,
    )
}

/// Compiled 2-pass MoE router kernels (`router_gemv_logits_kernel` + `router_topk_group_select_kernel`, `L169.C.1`).
#[derive(Debug, Clone)]
pub struct RouterSplitKernels {
    /// Pass 1: Multi-workgroup coalesced GEMV logits kernel (`ID_ROUTER_GEMV_LOGITS`).
    pub router_gemv_logits: std::sync::Arc<dyn ComputeKernel>,
    /// Pass 2: Single-workgroup sigmoid/softmax group top-k selection kernel (`ID_ROUTER_TOPK_GROUP_SELECT`).
    pub router_topk_group_select: std::sync::Arc<dyn ComputeKernel>,
}

/// Compiles the 2-pass MoE router kernels (`router_gemv_logits_kernel` and `router_topk_group_select_kernel`, `L169.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if template expansion or pipeline compilation fails.
pub fn compile_router_split_kernels(
    device: &dyn ComputeDevice,
    workgroup_size: u32,
    subgroup: bool,
) -> Result<RouterSplitKernels> {
    let gemv_tpl = crate::shader::moe::Params::builder()
        .scalar(crate::shader::moe::Scalar::F32)
        .workgroup_size(workgroup_size)
        .num_experts(match u32::try_from(NUM_EXPERTS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .num_groups(match u32::try_from(NUM_GROUPS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 8,
        })
        .experts_per_group(match u32::try_from(EXPERTS_PER_GROUP).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        })
        .top_k(0)
        .fused_router(true)
        .softmax_router(true)
        .subgroup(subgroup)
        .build()
        .template();
    let gemv_wgsl;
    let gemv_spec = if device.supports_spirv()
        && let Some(spv) = crate::embedded_spirv::lookup_embedded_for_template(
            "moe",
            ROUTER_GEMV_LOGITS_ENTRY,
            &gemv_tpl,
        ) {
        gpu_compute::KernelSpec::from_spirv(
            ID_ROUTER_GEMV_LOGITS,
            spv.words,
            spv.bindings,
            spv.workgroup_size,
        )
        .with_entry_point(spv.entry_point)
        .with_push_constant_size(spv.push_constant_size)
    } else {
        gemv_wgsl = gemv_tpl
            .expand()
            .map_err(|e| Error::Compute(format!("expand router_gemv_logits failed: {e}")))?;
        crate::embedded_spirv::resolve_kernel_spec(
            device,
            ID_ROUTER_GEMV_LOGITS,
            ROUTER_GEMV_LOGITS_ENTRY,
            Some(&gemv_tpl),
            Some(&gemv_wgsl),
        )
    };
    let router_gemv_logits = device
        .compile(&gemv_spec)
        .map_err(|e| Error::Compute(format!("compile router_gemv_logits failed: {e}")))?;

    let select_tpl = crate::shader::moe::Params::builder()
        .scalar(crate::shader::moe::Scalar::F32)
        .workgroup_size(workgroup_size)
        .num_experts(match u32::try_from(NUM_EXPERTS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .num_groups(match u32::try_from(NUM_GROUPS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 8,
        })
        .experts_per_group(match u32::try_from(EXPERTS_PER_GROUP).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        })
        .top_k(match u32::try_from(TOPK).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 8,
        })
        .fused_router(true)
        .softmax_router(true)
        .subgroup(subgroup)
        .build()
        .template();
    let select_wgsl;
    let select_spec = if device.supports_spirv()
        && let Some(spv) = crate::embedded_spirv::lookup_embedded_for_template(
            "moe",
            ROUTER_TOPK_GROUP_SELECT_ENTRY,
            &select_tpl,
        ) {
        gpu_compute::KernelSpec::from_spirv(
            ID_ROUTER_TOPK_GROUP_SELECT,
            spv.words,
            spv.bindings,
            spv.workgroup_size,
        )
        .with_entry_point(spv.entry_point)
        .with_push_constant_size(spv.push_constant_size)
    } else {
        select_wgsl = select_tpl
            .expand()
            .map_err(|e| Error::Compute(format!("expand router_topk_group_select failed: {e}")))?;
        crate::embedded_spirv::resolve_kernel_spec(
            device,
            ID_ROUTER_TOPK_GROUP_SELECT,
            ROUTER_TOPK_GROUP_SELECT_ENTRY,
            Some(&select_tpl),
            Some(&select_wgsl),
        )
    };
    let router_topk_group_select = device
        .compile(&select_spec)
        .map_err(|e| Error::Compute(format!("compile router_topk_group_select failed: {e}")))?;

    Ok(RouterSplitKernels {
        router_gemv_logits,
        router_topk_group_select,
    })
}

/// Tensors for 2-pass split `MoE` router GPU execution (`L169.C.1`).
#[derive(Debug)]
pub struct RouterSplitDispatchTensors<'a> {
    /// Input activation vector $x$ (`[hidden_dim]`).
    pub x: &'a GpuTensor,
    /// Gate projection weights $W_{\text{gate}}$ (`[num_experts * hidden_dim]`).
    pub gate_weight: &'a GpuTensor,
    /// Scratch buffer for intermediate router logits (`[num_experts]`).
    pub router_logits: &'a GpuTensor,
    /// Expert bias vector (`[num_experts]`).
    pub expert_bias: &'a GpuTensor,
    /// Output buffer for selected top-k expert indices (`[top_k]`).
    pub out_indices: &'a GpuTensor,
    /// Output buffer for normalized routing weights (`[top_k]`).
    pub out_weights: &'a GpuTensor,
}

/// Dispatches the 2-pass split `MoE` router (`router_gemv_logits_kernel` + `router_topk_group_select_kernel`) on GPU (`L169.C.1`).
///
/// # Errors
/// Returns an error if dispatching either pass fails.
pub fn router_split_gemv_dispatch_gpu(
    gemv_kernel: &dyn ComputeKernel,
    select_kernel: &dyn ComputeKernel,
    tensors: &RouterSplitDispatchTensors<'_>,
    params: &FusedRouterParams,
) -> Result<()> {
    let n_exp = if params.num_experts > 0 {
        params.num_experts
    } else {
        u32::try_from(tensors.expert_bias.numel())
            .map_err(|e| Error::Compute(format!("num_experts overflow: {e}")))?
    };
    if (n_exp as usize) > MAX_ROUTER_WORKGROUP_EXPERTS {
        return Err(Error::InvalidShape(format!(
            "router_split_gemv_dispatch_gpu num_experts ({n_exp}) exceeds maximum {MAX_ROUTER_WORKGROUP_EXPERTS}"
        )));
    }
    let dev = tensors.x.device();
    crate::kernels::dispatch_kernel_sync(
        dev.as_ref(),
        gemv_kernel,
        Dispatch::linear(n_exp),
        &[tensors.x, tensors.gate_weight, tensors.router_logits],
        params,
    )?;
    crate::kernels::dispatch_kernel_sync(
        dev.as_ref(),
        select_kernel,
        Dispatch::linear(1),
        &[
            tensors.router_logits,
            tensors.expert_bias,
            tensors.out_indices,
            tensors.out_weights,
        ],
        params,
    )
}

/// Exact CPU reference for 2-pass split `MoE` router (`L169.C.1`).
///
/// Supports both `sigmoid_group` (`is_softmax == false`, with `topk_group == 0` or `topk_group > 0`)
/// and `softmax` (`is_softmax == true`).
///
/// # Panics
/// Panics if slice dimensions do not match `params`.
pub fn router_split_gemv_cpu(
    x: &[f32],
    gate_weight: &[f32],
    expert_bias: &[f32],
    params: &FusedRouterParams,
    out_logits: &mut [f32],
    out_indices: &mut [u32; TOPK],
    out_weights: &mut [f32; TOPK],
) {
    let h_dim = params.hidden_dim as usize;
    let num_experts = if params.num_experts > 0 {
        params.num_experts as usize
    } else {
        expert_bias.len()
    };
    assert_eq!(x.len(), h_dim);
    assert_eq!(gate_weight.len(), num_experts * h_dim);
    assert_eq!(expert_bias.len(), num_experts);
    assert_eq!(out_logits.len(), num_experts);

    for (logit, row) in out_logits.iter_mut().zip(gate_weight.chunks_exact(h_dim)) {
        let mut sum = 0.0f32;
        for (&xi, &wi) in x.iter().zip(row) {
            sum += xi * wi;
        }
        *logit = sum;
    }

    if params.is_softmax != 0 {
        let max_logit = out_logits.iter().copied().fold(-1e30f32, f32::max);
        let mut probs = vec![0.0f32; num_experts];
        let mut sum_exp = 0.0f32;
        for (dst, &l) in probs.iter_mut().zip(out_logits.iter()) {
            let e = (l - max_logit).exp();
            *dst = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp.max(params.router_denom_eps);
        for p in &mut probs {
            *p *= inv_sum;
        }
        let mut topk_sum = 0.0f32;
        for (dst_idx, dst_w) in out_indices.iter_mut().zip(out_weights.iter_mut()) {
            let mut best_val = -1e30f32;
            let mut best_idx = 0usize;
            for (i, &p) in probs.iter().enumerate() {
                if p > best_val {
                    best_val = p;
                    best_idx = i;
                }
            }
            *dst_idx = params
                .slot_base
                .saturating_add(match u32::try_from(best_idx).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
            *dst_w = best_val;
            topk_sum += best_val;
            if let Some(slot) = probs.get_mut(best_idx) {
                *slot = -1e30f32;
            }
        }
        let inv_topk = params.routed_scaling / topk_sum.max(params.router_denom_eps);
        for w in out_weights.iter_mut() {
            *w *= inv_topk;
        }
    } else {
        router_sigmoid_group_cpu(
            out_logits,
            expert_bias,
            params.routed_scaling,
            params.topk_group as usize,
            out_indices,
            out_weights,
        );
        if params.slot_base != 0 {
            for idx in out_indices.iter_mut() {
                *idx = idx.saturating_add(params.slot_base);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_router_softmax_topk_cpu_basic() {
        let logits = [1.0, 5.0, 2.0, 4.0];
        let mut indices = [0u32; 2];
        let mut weights = [0.0f32; 2];
        router_softmax_topk_cpu(&logits, 2, true, &mut indices, &mut weights);
        assert_eq!(indices[0], 1); // 5.0 is largest
        assert_eq!(indices[1], 3); // 4.0 is second largest
        assert!((weights[0] + weights[1] - 1.0).abs() < 1e-5);
        assert!(weights[0] > weights[1]);
    }
}

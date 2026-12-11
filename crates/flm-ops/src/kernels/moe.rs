//! `MoE` router kernels, expert selection, grouping, sorting, and combining.
//!
//! Implements:
//! - DeepSeek-V3 / Bailing `sigmoid_group` routing with traps T5, T6, and T7.
//! - Dispatch grouping sort and unsort (`sort_by_expert`, `unsort`).
//! - Weighted `MoE` combine (`moe_combine`).

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

pub use crate::kernels::router::{
    ID_FUSED_MOE_ROUTER, ID_ROUTER_GEMV_LOGITS, ID_ROUTER_TOPK_GROUP_SELECT,
    ROUTER_GEMV_LOGITS_ENTRY, ROUTER_TOPK_GROUP_SELECT_ENTRY, SPLIT_ROUTER_MIN_EXPERTS,
    SPLIT_ROUTER_MIN_HIDDEN_SIZE,
};

/// Kernel identifier for `MoE` router.
pub const ID_MOE_ROUTER: KernelId = KernelId::new("moe_router");
/// Kernel identifier for `sort_by_expert`.
pub const ID_SORT_BY_EXPERT: KernelId = KernelId::new("sort_by_expert");
/// Kernel identifier for `unsort`.
pub const ID_UNSORT: KernelId = KernelId::new("unsort");
/// Kernel identifier for `MoE` combine.
pub const ID_MOE_COMBINE: KernelId = KernelId::new("moe_combine");
/// Kernel identifier for zero-ULP fused `MoE` combine + residual add + Trap T1 clip/NaN guard.
pub const ID_MOE_COMBINE_RESIDUAL: KernelId = KernelId::new("moe_combine_residual");
/// Entry point of `moe_combine_residual.tmpl.wgsl`.
pub const MOE_COMBINE_RESIDUAL_ENTRY: &str = "moe_combine_residual_kernel";

use crate::tensor::GpuTensor;

/// Default number of routed experts per `MoE` layer (8B tier).
pub const NUM_EXPERTS: usize = 128;
/// Maximum number of routed experts supported by workgroup scratch (35B tier).
pub const MAX_MOE_EXPERTS: usize = 256;
/// Number of expert groups.
pub const NUM_GROUPS: usize = 8;
/// Default experts per group (8B tier).
pub const EXPERTS_PER_GROUP: usize = 16;
/// Default number of groups to keep.
pub const TOPK_GROUP: usize = 4;
/// Number of routed experts selected per token.
pub const TOPK: usize = 8;
/// Default scaling factor applied to routed weights.
pub const ROUTED_SCALING: f32 = 2.5;
/// Numerical stability epsilon for softmax and `MoE`.
pub const ROUTER_DENOM_EPS: f32 = flm_common::constants::ROUTER_DENOM_EPS;
/// Threshold count for enabling sorted gather dispatch in `MoE` prefill.
pub const SORT_BY_EXPERT_THRESHOLD: usize = 64;

/// `@workgroup_size` of `moe.wgsl` (`router_sigmoid_group_kernel`, its `FUSED_ROUTER` variant
/// and `router_softmax_topk_kernel`): one workgroup per token, lanes striding over experts.
///
/// Also the length of the per-subgroup top-k scratch in the shader. The registry compiles the
/// template with this value; hosts dispatch one workgroup per token.
pub const MOE_ROUTER_WORKGROUP_SIZE: u32 = 128;

/// `@workgroup_size` of `sort_by_expert.wgsl` (`gather_sort_kernel`, `scatter_unsort_kernel`):
/// one thread per `(token, hidden)` element.
///
/// The registry compiles the template with this value; every host-side dispatch must size its
/// grid as `(total_tokens * hidden_dim).div_ceil(SORT_BY_EXPERT_WORKGROUP_SIZE)`.
pub const SORT_BY_EXPERT_WORKGROUP_SIZE: u32 = 256;

/// `@workgroup_size` of `moe_combine.wgsl` (`moe_combine_kernel`): one thread per
/// `(token, hidden)` element.
///
/// The shared-expert gate path reduces a dot product across the workgroup through a scratch
/// array the shader declares with 256 lanes, so this must not exceed 256. The registry compiles
/// the template with this value; every host-side dispatch must size its grid as
/// `(total_tokens * hidden_dim).div_ceil(MOE_COMBINE_WORKGROUP_SIZE)`.
pub const MOE_COMBINE_WORKGROUP_SIZE: u32 = 256;

/// Push constant parameters for the sigmoid group router.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct RouterParams {
    /// Scaling factor for routing weights (typically 2.5).
    pub routed_scaling: f32,
    /// Number of top groups to keep (typically 4).
    pub topk_group: u32,
    /// Numerical stability epsilon.
    pub router_denom_eps: f32,
    /// Padding to 16 bytes for push constants.
    pub pad: u32,
}

/// Push constant parameters for `sort_by_expert` / `unsort` kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct SortParams {
    /// Total number of tokens.
    pub total_tokens: u32,
    /// Hidden dimension per token.
    pub hidden_dim: u32,
}

/// Push constant parameters for weighted `MoE` combine kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MoeCombineParams {
    /// Total number of tokens.
    pub total_tokens: u32,
    /// Number of experts per token (top-k).
    pub top_k: u32,
    /// Hidden dimension per token.
    pub hidden_dim: u32,
    /// Whether to accumulate to existing output buffer (1) or overwrite (0).
    pub add_to_output: u32,
    /// Whether to multiply existing `out_y` by `sigmoid(dot(in_x, shared_gate_w))` (1) or not (0).
    pub use_shared_gate: u32,
    /// Padding to 32 bytes for WebGPU uniform alignment.
    pub pad0: u32,
    /// Padding to 32 bytes for WebGPU uniform alignment.
    pub pad1: u32,
    /// Padding to 32 bytes for WebGPU uniform alignment.
    pub pad2: u32,
}

/// [`MoeCombineResidualParams::flags`] bit: add the un-gated shared-expert output before the
/// routed sum (`h += shared_out + sum_k w_k * expert_out_k`).
pub const MOE_COMBINE_RESIDUAL_FLAG_SHARED: u32 = 1 << 0;
/// [`MoeCombineResidualParams::flags`] bit: apply the Trap T1 NaN / `±clip_alpha` guard to the
/// updated residual stream, counting every fire in the bound `fire_counter`.
pub const MOE_COMBINE_RESIDUAL_FLAG_GUARD: u32 = 1 << 1;

/// Push constant parameters for fused `MoE` combine + residual add + Trap T1 clip/NaN guard.
///
/// Bit-exact with the unfused `moe_combine` -> `add` -> `clip_nan_guard_inplace` sequence: the
/// routed sum, the shared-expert add and the residual add round in the same order.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct MoeCombineResidualParams {
    /// Total number of tokens.
    pub total_tokens: u32,
    /// Number of routed experts per token (`top_k`).
    pub top_k: u32,
    /// Hidden dimension per token.
    pub hidden_dim: u32,
    /// Bitset of `MOE_COMBINE_RESIDUAL_FLAG_*`.
    pub flags: u32,
    /// Trap T1 hidden-state clip threshold when [`MOE_COMBINE_RESIDUAL_FLAG_GUARD`] is set
    /// (`<= 0.0` keeps only the NaN guard).
    pub clip_alpha: f32,
    /// Packed nibble permutation word 0 (`k = 0..7`) when `has_perm != 0`.
    pub perm_lo: u32,
    /// Packed nibble permutation word 1 (`k = 8..15`) when `has_perm != 0`.
    pub perm_hi: u32,
    /// Non-zero when applying the packed slot permutation `perm_lo` / `perm_hi`.
    pub has_perm: u32,
}

impl MoeCombineResidualParams {
    /// Single-token decode parameters without a slot permutation.
    ///
    /// `guard` mirrors the decode graph's `hidden_clip`: `None` disables the Trap T1 guard
    /// entirely (exactly like skipping `clip_nan_guard_inplace`), `Some(alpha)` enables it.
    #[must_use]
    pub const fn decode(top_k: u32, hidden_dim: u32, has_shared: bool, guard: Option<f32>) -> Self {
        let shared_bit = if has_shared {
            MOE_COMBINE_RESIDUAL_FLAG_SHARED
        } else {
            0
        };
        let (guard_bit, clip_alpha) = match guard {
            Some(alpha) => (MOE_COMBINE_RESIDUAL_FLAG_GUARD, alpha),
            None => (0, 0.0),
        };
        Self {
            total_tokens: 1,
            top_k,
            hidden_dim,
            flags: shared_bit | guard_bit,
            clip_alpha,
            perm_lo: 0,
            perm_hi: 0,
            has_perm: 0,
        }
    }

    /// Applies a packed nibble slot permutation (`src_k = perm[k]`, `k < 16`).
    #[must_use]
    pub const fn with_permutation(mut self, perm_lo: u32, perm_hi: u32) -> Self {
        self.perm_lo = perm_lo;
        self.perm_hi = perm_hi;
        self.has_perm = 1;
        self
    }
}

/// Exact CPU reference for DeepSeek-V3 / Bailing `sigmoid_group` `MoE` routing.
///
/// Implements:
/// - **Trap T5**: Group masking broadcasts to all 16 experts in the group; skipped when `topk_group`
///   `>= NUM_GROUPS`.
/// - **Trap T6**: Raw scores use plain sigmoid without bias; selection uses sigmoid + bias.
/// - **Trap T7**: Normalization epsilon `1e-20` is placed in the denominator.
///
/// # Panics
///
/// Panics if input slice dimensions do not match or are not a multiple of `NUM_GROUPS` within `MAX_MOE_EXPERTS`.
pub fn router_sigmoid_group_cpu(
    logits: &[f32],
    expert_bias: &[f32],
    routed_scaling: f32,
    topk_group: usize,
    out_indices: &mut [u32; TOPK],
    out_weights: &mut [f32; TOPK],
) {
    let num_experts = logits.len();
    assert_eq!(expert_bias.len(), num_experts);
    assert!(num_experts > 0 && num_experts <= MAX_MOE_EXPERTS);
    assert_eq!(num_experts % NUM_GROUPS, 0);
    let experts_per_group = num_experts.div_euclid(NUM_GROUPS);

    // 1. Trap T6: Raw scores use plain sigmoid; selection uses sigmoid + bias
    let mut raw_scores_buf = [0.0f32; MAX_MOE_EXPERTS];
    let mut select_scores_buf = [0.0f32; MAX_MOE_EXPERTS];
    let raw_scores = raw_scores_buf.get_mut(..num_experts).unwrap_or(&mut []);
    let select_scores = select_scores_buf.get_mut(..num_experts).unwrap_or(&mut []);
    for ((raw, sel), (&l, &b)) in raw_scores
        .iter_mut()
        .zip(select_scores.iter_mut())
        .zip(logits.iter().zip(expert_bias.iter()))
    {
        let s = 1.0 / (1.0 + (-l).exp());
        *raw = s;
        *sel = s + b;
    }

    // 2. Group scores: sum of top-2 inside each expert group
    let mut group_scores = [0.0f32; NUM_GROUPS];
    for (g_slot, chunk) in group_scores
        .iter_mut()
        .zip(select_scores.chunks_exact(experts_per_group))
    {
        let mut top1 = -1e30f32;
        let mut top2 = -1e30f32;
        for &v in chunk {
            if v > top1 {
                top2 = top1;
                top1 = v;
            } else if v > top2 {
                top2 = v;
            }
        }
        *g_slot = top1 + top2;
    }

    // 3. Trap T5: If 0 < topk_group < NUM_GROUPS, mask unkept groups with -inf
    if topk_group > 0 && topk_group < NUM_GROUPS {
        let mut kept = [false; NUM_GROUPS];
        for _ in 0..topk_group {
            let mut best_score = -1e30f32;
            let mut best_g = 0;
            for (g, &score) in group_scores.iter().enumerate() {
                if kept.get(g) != Some(&true) && score > best_score {
                    best_score = score;
                    best_g = g;
                }
            }
            if let Some(k) = kept.get_mut(best_g) {
                *k = true;
            }
        }

        for (i, sel) in select_scores.iter_mut().enumerate() {
            let g = i.div_euclid(experts_per_group);
            if kept.get(g) != Some(&true) {
                *sel = -1e30;
            }
        }
    }

    // 4. Global top-8 selection
    let mut sum_weights = 0.0f32;
    for (out_idx, out_w) in out_indices.iter_mut().zip(out_weights.iter_mut()) {
        let mut best_val = -1e30f32;
        let mut best_idx = 0;
        for (i, &score) in select_scores.iter().enumerate() {
            if score > best_val {
                best_val = score;
                best_idx = i;
            }
        }

        *out_idx = match u32::try_from(best_idx) {
            Ok(idx) => idx,
            Err(err) => {
                tracing::error!("best_idx overflow: {err}");
                0
            }
        };
        if let Some(sel) = select_scores.get_mut(best_idx) {
            *sel = -1e30;
        }

        // Trap T6: Weights use raw sigmoid scores, NO bias!
        let w = raw_scores.get(best_idx).copied().unwrap_or(0.0);
        *out_w = w;
        sum_weights += w;
    }

    // 5. Trap T7: 1e-20 epsilon in denominator
    let scale = routed_scaling / (sum_weights + ROUTER_DENOM_EPS);
    for w in out_weights.iter_mut() {
        *w *= scale;
    }
}

/// Computes sorting permutation and inverse permutation given an expert index per token.
///
/// Returns `(sorted_indices, order, inv_order)` where:
/// - `order` maps sorted position -> original position
/// - `inv_order` maps original position -> sorted position
///
/// In MLX: `order = argsort(indices)`, `inv_order = argsort(order)`
#[must_use]
pub fn compute_expert_sort_order(indices: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = indices.len();
    let mut order: Vec<u32> = (0..n)
        .map(|i| match u32::try_from(i) {
            Ok(val) => val,
            Err(err) => {
                tracing::error!("Index overflow: {err}");
                0
            }
        })
        .collect();
    order.sort_by_key(|&idx| match indices.get(idx as usize) {
        Some(&v) => v,
        None => 0,
    });

    let mut inv_order = vec![0u32; n];
    for (sorted_pos, &orig_pos) in order.iter().enumerate() {
        if let Some(target) = inv_order.get_mut(orig_pos as usize) {
            *target = match u32::try_from(sorted_pos) {
                Ok(v) => v,
                Err(err) => {
                    tracing::error!("sorted_pos overflow: {err}");
                    0
                }
            };
        }
    }

    let mut sorted_indices = vec![0u32; n];
    for (i, &o) in order.iter().enumerate() {
        if let Some(target) = sorted_indices.get_mut(i) {
            *target = match indices.get(o as usize) {
                Some(&v) => v,
                None => 0,
            };
        }
    }

    (sorted_indices, order, inv_order)
}

/// Exact CPU reference for gather-sort: `out_x[i] = in_x[order[i]]`.
///
/// # Panics
///
/// Panics if slice dimensions do not match `order.len * hidden_dim`.
pub fn sort_by_expert_cpu(in_x: &[f32], order: &[u32], hidden_dim: usize, out_x: &mut [f32]) {
    let total_tokens = order.len();
    assert_eq!(in_x.len(), total_tokens * hidden_dim);
    assert_eq!(out_x.len(), total_tokens * hidden_dim);

    for (out_tok, &in_tok) in order.iter().enumerate() {
        let in_start = (in_tok as usize) * hidden_dim;
        let out_start = out_tok * hidden_dim;
        if let (Some(dst), Some(src)) = (
            out_x.get_mut(out_start..out_start + hidden_dim),
            in_x.get(in_start..in_start + hidden_dim),
        ) {
            dst.copy_from_slice(src);
        }
    }
}

/// Exact CPU reference for scatter-unsort: `out_x[i] = in_x[inv_order[i]]`.
///
/// # Panics
///
/// Panics if slice dimensions do not match `inv_order.len * hidden_dim`.
pub fn unsort_cpu(in_x: &[f32], inv_order: &[u32], hidden_dim: usize, out_x: &mut [f32]) {
    let total_tokens = inv_order.len();
    assert_eq!(in_x.len(), total_tokens * hidden_dim);
    assert_eq!(out_x.len(), total_tokens * hidden_dim);

    for (out_tok, &in_tok) in inv_order.iter().enumerate() {
        let in_start = (in_tok as usize) * hidden_dim;
        let out_start = out_tok * hidden_dim;
        if let (Some(dst), Some(src)) = (
            out_x.get_mut(out_start..out_start + hidden_dim),
            in_x.get(in_start..in_start + hidden_dim),
        ) {
            dst.copy_from_slice(src);
        }
    }
}

/// Exact CPU reference for weighted `MoE` combine:
/// `out[tok, dim] = sum_k weights[tok, k] * expert_outputs[tok, k, dim]`.
///
/// # Panics
///
/// Panics if input/output slice lengths do not match expected shapes.
pub fn moe_combine_cpu(
    expert_outputs: &[f32],
    weights: &[f32],
    total_tokens: usize,
    top_k: usize,
    hidden_dim: usize,
    out: &mut [f32],
) {
    assert_eq!(expert_outputs.len(), total_tokens * top_k * hidden_dim);
    assert_eq!(weights.len(), total_tokens * top_k);
    assert_eq!(out.len(), total_tokens * hidden_dim);

    for t in 0..total_tokens {
        let out_base = t * hidden_dim;
        if let Some(out_slice) = out.get_mut(out_base..out_base + hidden_dim) {
            out_slice.fill(0.0);

            for k in 0..top_k {
                let w = weights.get(t * top_k + k).copied().unwrap_or(0.0);
                let exp_base = (t * top_k + k) * hidden_dim;
                if let Some(exp_slice) = expert_outputs.get(exp_base..exp_base + hidden_dim) {
                    let (dst16, dst_rem16) = out_slice.as_chunks_mut::<16>();
                    let (src16, src_rem16) = exp_slice.as_chunks::<16>();

                    for (d, s) in dst16.iter_mut().zip(src16) {
                        d[0] += w * s[0];
                        d[1] += w * s[1];
                        d[2] += w * s[2];
                        d[3] += w * s[3];
                        d[4] += w * s[4];
                        d[5] += w * s[5];
                        d[6] += w * s[6];
                        d[7] += w * s[7];
                        d[8] += w * s[8];
                        d[9] += w * s[9];
                        d[10] += w * s[10];
                        d[11] += w * s[11];
                        d[12] += w * s[12];
                        d[13] += w * s[13];
                        d[14] += w * s[14];
                        d[15] += w * s[15];
                    }

                    let (dst8, dst_tail) = dst_rem16.as_chunks_mut::<8>();
                    let (src8, src_tail) = src_rem16.as_chunks::<8>();

                    for (d, s) in dst8.iter_mut().zip(src8) {
                        d[0] += w * s[0];
                        d[1] += w * s[1];
                        d[2] += w * s[2];
                        d[3] += w * s[3];
                        d[4] += w * s[4];
                        d[5] += w * s[5];
                        d[6] += w * s[6];
                        d[7] += w * s[7];
                    }

                    for (dst, &src) in dst_tail.iter_mut().zip(src_tail.iter()) {
                        *dst += w * src;
                    }
                }
            }
        }
    }
}

/// Exact CPU reference for weighted `MoE` combine in f16 precision:
/// `out[tok, dim] = sum_k weights[tok, k] * expert_outputs[tok, k, dim]`.
///
/// # Panics
///
/// Panics if input/output slice lengths do not match expected shapes.
#[cfg(feature = "f16")]
pub fn moe_combine_cpu_f16(
    expert_outputs: &[half::f16],
    weights: &[half::f16],
    total_tokens: usize,
    top_k: usize,
    hidden_dim: usize,
    out: &mut [half::f16],
) {
    assert_eq!(expert_outputs.len(), total_tokens * top_k * hidden_dim);
    assert_eq!(weights.len(), total_tokens * top_k);
    assert_eq!(out.len(), total_tokens * hidden_dim);

    for t in 0..total_tokens {
        let out_base = t * hidden_dim;
        if let Some(out_slice) = out.get_mut(out_base..out_base + hidden_dim) {
            out_slice.fill(half::f16::ZERO);

            for k in 0..top_k {
                let w = weights
                    .get(t * top_k + k)
                    .copied()
                    .unwrap_or(half::f16::ZERO);
                let exp_base = (t * top_k + k) * hidden_dim;
                if let Some(exp_slice) = expert_outputs.get(exp_base..exp_base + hidden_dim) {
                    for (dst, &src) in out_slice.iter_mut().zip(exp_slice.iter()) {
                        *dst += w * src;
                    }
                }
            }
        }
    }
}

/// Dispatch fused sigmoid group router kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or group count overflows `u32`.
pub fn router_sigmoid_group_gpu(
    kernel: &dyn ComputeKernel,
    logits: &GpuTensor,
    expert_bias: &GpuTensor,
    out_indices: &GpuTensor,
    out_weights: &GpuTensor,
    routed_scaling: f32,
    topk_group: usize,
) -> Result<()> {
    let params = RouterParams {
        routed_scaling,
        topk_group: u32::try_from(topk_group)
            .map_err(|e| Error::Compute(format!("topk_group overflow: {e}")))?,
        router_denom_eps: ROUTER_DENOM_EPS,
        pad: 0,
    };

    crate::kernels::dispatch_kernel_sync(
        logits.device().as_ref(),
        kernel,
        Dispatch::linear(1),
        &[logits, expert_bias, out_indices, out_weights],
        &params,
    )
}

/// Dispatch `gather_sort` kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn sort_by_expert_gpu(
    kernel: &dyn ComputeKernel,
    in_x: &GpuTensor,
    order: &GpuTensor,
    out_x: &GpuTensor,
    total_tokens: usize,
    hidden_dim: usize,
) -> Result<()> {
    let params = SortParams {
        total_tokens: u32::try_from(total_tokens)
            .map_err(|e| Error::Compute(format!("total_tokens overflow: {e}")))?,
        hidden_dim: u32::try_from(hidden_dim)
            .map_err(|e| Error::Compute(format!("hidden_dim overflow: {e}")))?,
    };

    let total_elements = u32::try_from(total_tokens * hidden_dim)
        .map_err(|e| Error::Compute(format!("total_elements overflow: {e}")))?;
    let grid_size = total_elements.div_ceil(SORT_BY_EXPERT_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        in_x.device().as_ref(),
        kernel,
        Dispatch::linear(grid_size),
        &[in_x, order, out_x],
        &params,
    )
}

/// Dispatch `scatter_unsort` kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn unsort_gpu(
    kernel: &dyn ComputeKernel,
    in_x: &GpuTensor,
    inv_order: &GpuTensor,
    out_x: &GpuTensor,
    total_tokens: usize,
    hidden_dim: usize,
) -> Result<()> {
    let params = SortParams {
        total_tokens: u32::try_from(total_tokens)
            .map_err(|e| Error::Compute(format!("total_tokens overflow: {e}")))?,
        hidden_dim: u32::try_from(hidden_dim)
            .map_err(|e| Error::Compute(format!("hidden_dim overflow: {e}")))?,
    };

    let total_elements = u32::try_from(total_tokens * hidden_dim)
        .map_err(|e| Error::Compute(format!("total_elements overflow: {e}")))?;
    let grid_size = total_elements.div_ceil(SORT_BY_EXPERT_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        in_x.device().as_ref(),
        kernel,
        Dispatch::linear(grid_size),
        &[in_x, inv_order, out_x],
        &params,
    )
}

/// Dispatch weighted `MoE` combine kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn moe_combine_gpu(
    kernel: &dyn ComputeKernel,
    expert_outputs: &GpuTensor,
    weights: &GpuTensor,
    out: &GpuTensor,
    total_tokens: usize,
    top_k: usize,
    hidden_dim: usize,
) -> Result<()> {
    let params = MoeCombineParams {
        total_tokens: u32::try_from(total_tokens)
            .map_err(|e| Error::Compute(format!("total_tokens overflow: {e}")))?,
        top_k: u32::try_from(top_k).map_err(|e| Error::Compute(format!("top_k overflow: {e}")))?,
        hidden_dim: u32::try_from(hidden_dim)
            .map_err(|e| Error::Compute(format!("hidden_dim overflow: {e}")))?,
        add_to_output: 0,
        use_shared_gate: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    let total_elements = u32::try_from(total_tokens * hidden_dim)
        .map_err(|e| Error::Compute(format!("total_elements overflow: {e}")))?;
    let grid_size = total_elements.div_ceil(MOE_COMBINE_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        expert_outputs.device().as_ref(),
        kernel,
        Dispatch::linear(grid_size),
        &[expert_outputs, weights, out, expert_outputs, expert_outputs],
        &params,
    )
}

pub use crate::kernels::router::{
    FusedRouterParams, ID_SOFTMAX_TOPK, RouterSingleDispatchCpuInputs, RouterSingleDispatchTensors,
    RouterSplitDispatchTensors, RouterSplitKernels, SoftmaxTopkParams,
    compile_router_split_kernels, router_gemv_logits_cpu, router_single_dispatch_cpu,
    router_single_dispatch_gpu, router_softmax_topk_cpu, router_softmax_topk_gpu,
    router_split_dispatch_gpu, router_split_gemv_cpu, router_split_gemv_dispatch_gpu,
};

/// Kernel identifier for token-bucket compaction (`moe_build_expert_buckets_kernel`, `L110.B.2`).
pub const ID_MOE_BUILD_EXPERT_BUCKETS: KernelId = KernelId::new("moe_build_expert_buckets");
/// Kernel identifier for deduplicated fused `Gate+Up+SwiGLU` (`gather_qmm_swiglu_kernel`, `L110.B.2`).
pub const ID_GATHER_QMM_SWIGLU: KernelId = KernelId::new("gather_qmm_swiglu");

const MOE_BUILD_EXPERT_BUCKETS_ENTRY: &str = "moe_build_expert_buckets_kernel";
const GATHER_QMM_SWIGLU_ENTRY: &str = "gather_qmm_swiglu_kernel";
const GATHER_QMM_SWIGLU_WORKGROUP_SIZE: u32 = 64;
const GATHER_QMM_SWIGLU_QUANT_GROUP_SIZE: u32 = 64;
const GATHER_QMM_SWIGLU_MAX_M: u32 = 8;

/// Push constants for `gather_qmm_swiglu.tmpl.wgsl` (`L110.B.2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct GatherQmmSwigluParams {
    /// Number of tokens in the batch (`T`).
    pub num_tokens: u32,
    /// Number of selected experts per token (`top_k`).
    pub top_k: u32,
    /// Total number of experts in the layer (`E`).
    pub num_experts: u32,
    /// Number of unique active experts (`U`) in this batch.
    pub num_unique_experts: u32,
    /// Intermediate dimension (`d_ff`).
    pub out_features: u32,
    /// Hidden dimension (`d_model`).
    pub in_features: u32,
    /// Alignment padding.
    pub pad0: u32,
    /// Alignment padding.
    pub pad1: u32,
}

/// Compiled GPU kernel bundle for MoE token-bucket deduplication & fused `Gate+Up+SwiGLU` (`L110.B.2`).
#[derive(Debug, Clone)]
pub struct MoeDedupSwigluKernels {
    /// Token-bucket compaction kernel (`ID_MOE_BUILD_EXPERT_BUCKETS`).
    pub build_buckets: std::sync::Arc<dyn ComputeKernel>,
    /// Fused `Gate+Up+SwiGLU` expert-bucket kernel (`ID_GATHER_QMM_SWIGLU`).
    pub gather_qmm_swiglu: std::sync::Arc<dyn ComputeKernel>,
}

/// Compile `moe_build_expert_buckets_kernel` and `gather_qmm_swiglu_kernel` from
/// `gather_qmm_swiglu.tmpl.wgsl` (`L110.B.2`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_gather_qmm_swiglu_kernels(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<MoeDedupSwigluKernels> {
    let build_wgsl = crate::shader::moe_build_expert_buckets::Params::builder()
        .workgroup_size(GATHER_QMM_SWIGLU_WORKGROUP_SIZE)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand moe_build_expert_buckets failed: {e}")))?;

    let build_buckets = device
        .compile(&gpu_compute::KernelSpec {
            id: ID_MOE_BUILD_EXPERT_BUCKETS,
            entry_point: MOE_BUILD_EXPERT_BUCKETS_ENTRY,
            source: gpu_compute::KernelSource::Wgsl {
                source: &build_wgsl,
                template: None,
            },
        })
        .map_err(|e| Error::Compute(format!("compile moe_build_expert_buckets failed: {e}")))?;

    let swiglu_wgsl = crate::shader::gather_qmm_swiglu::Params::builder()
        .scalar(crate::shader::gather_qmm_swiglu::Scalar::F32)
        .workgroup_size(GATHER_QMM_SWIGLU_WORKGROUP_SIZE)
        .quant_group_size(GATHER_QMM_SWIGLU_QUANT_GROUP_SIZE)
        .max_m(GATHER_QMM_SWIGLU_MAX_M)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand gather_qmm_swiglu failed: {e}")))?;

    let gather_qmm_swiglu = device
        .compile(&gpu_compute::KernelSpec {
            id: ID_GATHER_QMM_SWIGLU,
            entry_point: GATHER_QMM_SWIGLU_ENTRY,
            source: gpu_compute::KernelSource::Wgsl {
                source: &swiglu_wgsl,
                template: None,
            },
        })
        .map_err(|e| Error::Compute(format!("compile gather_qmm_swiglu failed: {e}")))?;

    Ok(MoeDedupSwigluKernels {
        build_buckets,
        gather_qmm_swiglu,
    })
}

/// Kernel identifier for `gather_qmm_swiglu` reading `bf16x2` `packed_sb` (`L180.A`).
pub const ID_GATHER_QMM_SWIGLU_PACKED: KernelId = KernelId::new("gather_qmm_swiglu_packed");

/// Compile `moe_build_expert_buckets_kernel` and `gather_qmm_swiglu_kernel` (`PACKED_SB = true`)
/// reading `bf16x2` `packed_sb` (`L180.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_gather_qmm_swiglu_packed_kernels(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<MoeDedupSwigluKernels> {
    let build_tpl = crate::shader::moe_build_expert_buckets::Params::builder()
        .workgroup_size(GATHER_QMM_SWIGLU_WORKGROUP_SIZE)
        .build()
        .template();
    let build_spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_MOE_BUILD_EXPERT_BUCKETS,
        MOE_BUILD_EXPERT_BUCKETS_ENTRY,
        Some(&build_tpl),
        None,
    );
    let build_buckets = device
        .compile(&build_spec)
        .map_err(|e| Error::Compute(format!("compile moe_build_expert_buckets failed: {e}")))?;

    let swiglu_tpl = crate::shader::gather_qmm_swiglu::Params::builder()
        .scalar(crate::shader::gather_qmm_swiglu::Scalar::F32)
        .workgroup_size(GATHER_QMM_SWIGLU_WORKGROUP_SIZE)
        .quant_group_size(GATHER_QMM_SWIGLU_QUANT_GROUP_SIZE)
        .max_m(GATHER_QMM_SWIGLU_MAX_M)
        .packed_sb(true)
        .build()
        .template();
    let swiglu_spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_GATHER_QMM_SWIGLU,
        GATHER_QMM_SWIGLU_ENTRY,
        Some(&swiglu_tpl),
        None,
    );
    let gather_qmm_swiglu = device
        .compile(&swiglu_spec)
        .map_err(|e| Error::Compute(format!("compile gather_qmm_swiglu_packed failed: {e}")))?;

    Ok(MoeDedupSwigluKernels {
        build_buckets,
        gather_qmm_swiglu,
    })
}

/// CPU helper returning `(unique_experts, bucket_offsets, token_slot_indices)` for a batch of
/// `selected_indices` (`[T * top_k]`) across `num_experts` (`L110.B.2`).
#[must_use]
pub fn moe_build_expert_buckets_cpu(
    selected_indices: &[u32],
    num_experts: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut unique_experts = Vec::new();
    let mut bucket_offsets = Vec::new();
    let mut token_slot_indices = Vec::with_capacity(selected_indices.len());
    bucket_offsets.push(0);

    for e in 0..num_experts {
        let Ok(e_u32) = u32::try_from(e) else {
            continue;
        };
        let mut count = 0u32;
        for (slot, &sel) in selected_indices.iter().enumerate() {
            if sel == e_u32
                && let Ok(slot_u32) = u32::try_from(slot)
            {
                token_slot_indices.push(slot_u32);
                count += 1;
            }
        }
        if count > 0
            && let Ok(end_u32) = u32::try_from(token_slot_indices.len())
        {
            unique_experts.push(e_u32);
            bucket_offsets.push(end_u32);
        }
    }
    (unique_experts, bucket_offsets, token_slot_indices)
}

//! Token sampling kernels and logit transformations.

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result, TokenId};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

/// Kernel identifier for argmax sampling.
pub const ID_ARGMAX: KernelId = KernelId::new("argmax");
/// Kernel identifier for masked argmax sampling.
pub const ID_ARGMAX_MASKED: KernelId = KernelId::new("argmax_masked");
/// Kernel identifier for repetition penalty.
pub const ID_REPETITION_PENALTY: KernelId = KernelId::new("repetition_penalty");
/// Kernel identifier for GPU stochastic sampling (Gumbel-max with top-k / top-p).
pub const ID_STOCHASTIC_SAMPLE: KernelId = KernelId::new("stochastic_sample");

use crate::tensor::GpuTensor;

/// Default workgroup size for sampling and logit scaling kernels.
pub const SAMPLING_WORKGROUP_SIZE: u32 = 256;

/// Floating-point comparison tolerance for identifying no-op scaling or penalties (1.0).
pub const FLOAT_IDENTITY_EPSILON: f32 = 1e-6;

/// Number of bits per `u32` word in token masks.
pub const BITS_PER_U32: usize = 32;

/// Push constant parameters for argmax kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct ArgmaxParams {
    /// Number of logit elements.
    pub size: u32,
}

/// Whether the caller guarantees the `context_tokens` binding holds no repeated token id.
///
/// The repetition penalty is not idempotent (`logit /= penalty` applied twice divides twice), so
/// the kernel must apply it exactly once per distinct token. It can establish that either by
/// scanning every earlier slot for the same id — `O(n^2)` across the dispatch — or by trusting a
/// caller that has already deduplicated the history on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HistoryDedup {
    /// The buffer may repeat token ids; the kernel performs its own first-occurrence scan.
    MayContainDuplicates,
    /// The buffer holds distinct token ids only; the kernel skips the first-occurrence scan.
    Deduplicated,
}

impl HistoryDedup {
    /// Push-constant encoding read by `repetition_penalty.tmpl.wgsl` as `deduplicated`.
    #[must_use]
    pub const fn as_shader_flag(self) -> u32 {
        match self {
            Self::MayContainDuplicates => 0,
            Self::Deduplicated => 1,
        }
    }
}

/// Push constant parameters for repetition penalty kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct RepetitionParams {
    /// Number of context tokens.
    pub num_tokens: u32,
    /// Penalty multiplier (typically > 1.0).
    pub penalty: f32,
    /// Reciprocal penalty multiplier (1.0 / penalty).
    pub inv_penalty: f32,
    /// [`HistoryDedup::as_shader_flag`] of the guarantee the caller makes about `context_tokens`.
    pub deduplicated: u32,
}

impl RepetitionParams {
    /// Build push constants for `num_tokens` context tokens under `dedup`.
    #[must_use]
    pub fn new(num_tokens: u32, penalty: f32, dedup: HistoryDedup) -> Self {
        Self {
            num_tokens,
            penalty,
            inv_penalty: 1.0 / penalty,
            deduplicated: dedup.as_shader_flag(),
        }
    }
}

/// Push constant parameters for GPU stochastic sampling kernel (`L37.2`, `L38.C3`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct StochasticSampleParams {
    /// Vocabulary size (`out_logits` element count).
    pub size: u32,
    /// Sampling temperature (> 0.0).
    pub temperature: f32,
    /// Top-K cutoff count (0 = disabled).
    pub top_k: u32,
    /// Top-P nucleus probability threshold (1.0 = disabled).
    pub top_p: f32,
    /// Low 32 bits of RNG step seed.
    pub seed_lo: u32,
    /// High 32 bits of RNG step seed.
    pub seed_hi: u32,
}

const STOCHASTIC_SAMPLE_ENTRY: &str = "stochastic_sample_kernel";

/// Kernel identifier for on-device router slot resolution (`L75.H.1`).
pub const ID_ROUTER_RESOLVE_SLOTS: KernelId = KernelId::new("router_resolve_slots");

/// Default workgroup size for [`compile_router_resolve_slots_kernel`].
pub const ROUTER_RESOLVE_WORKGROUP_SIZE: u32 = 32;

const ROUTER_RESOLVE_SLOTS_ENTRY: &str = "router_resolve_slots_kernel";

/// Bit flag set on [`RouterResolveParams::top_k`] when `StreamMode::SoftMiss` is active.
///
/// Instructs `router_resolve_slots_kernel` to renormalize `router_weights` in shared memory on cache misses
/// while preserving raw `router_weights` for host repair under `StreamMode::Verify`.
pub const ROUTER_RESOLVE_SOFT_MISS_BIT: u32 = 0x8000_0000;

/// Push constant parameters for `router_resolve_slots.tmpl.wgsl` (`L75.H.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct RouterResolveParams {
    /// Layer index (`0..num_layers`).
    pub layer_idx: u32,
    /// Number of routed experts per token (`top_k`).
    pub top_k: u32,
    /// Stride (experts per layer) in `residency_lut`.
    pub lut_stride: u32,
    /// Number of slots per `SlotPool` chunk (0 when unchunked).
    pub slots_per_chunk: u32,
}

/// Parameters for `StreamMode::SoftMiss` router slot resolution (`L103.B.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouterResolveSlotsParams {
    /// Number of routed experts per token (`top_k = 8`).
    pub top_k: u32,
    /// Execution stream mode (`0` for `StreamMode::SoftMiss`, `1` for `StreamMode::Verify`).
    pub stream_mode: u32,
    /// Shared-expert residual compensation multiplier (`alpha_shared_comp`).
    pub alpha_shared_comp: f32,
    /// MoE layer index (`1..=23`).
    pub layer_idx: u32,
}

/// Output of [`resolve_router_slots_soft_miss`] (`L103.B.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct SoftMissResolvedSlots {
    /// Resolved `SlotPool` slot indices (`0` on soft miss).
    pub resolved_slots: [u32; 8],
    /// Energy-preserving normalized routing weights across surviving hits.
    pub resolved_weights: [f32; 8],
    /// Shared-expert scale multiplier (`1.0 + alpha_shared_comp * miss_count`).
    pub shared_expert_scale: f32,
    /// Per-layer routing summary (`36 B`) written to `TokenRoutingSummary`.
    pub summary: flm_common::policy::LayerRoutingSummary,
}

const DEVICE_LUT_MISS_BIT_MASK: u32 = 0x8000_0000;
const DEVICE_LUT_SLOT_VALUE_MASK: u32 = 0x7FFF_FFFF;

/// Resolve top-k router slots under `StreamMode::SoftMiss` (`stream_mode == 0`) or `StreamMode::Verify` (`stream_mode == 1`, `L103.B.1`).
#[must_use]
pub fn resolve_router_slots_soft_miss(
    top_k_ids: &[u32; 8],
    raw_weights: &[f32; 8],
    lut_row: &[u32],
    params: RouterResolveSlotsParams,
) -> SoftMissResolvedSlots {
    let mut resolved_slots = [0u32; 8];
    let mut resolved_weights = [0.0f32; 8];
    let mut miss_mask = 0u32;
    let mut hit_weight_sum = 0.0f32;
    let total_weight_sum: f32 = raw_weights.iter().copied().sum();

    for (k, (&exp_id, &raw_w)) in top_k_ids.iter().zip(raw_weights.iter()).enumerate() {
        let entry = match lut_row.get(exp_id as usize).copied() {
            Some(val) => val,
            None => DEVICE_LUT_MISS_BIT_MASK,
        };
        if let Some(slot_ref) = resolved_slots.get_mut(k) {
            if params.stream_mode == 0 && (entry & DEVICE_LUT_MISS_BIT_MASK) != 0 {
                *slot_ref = 0;
                miss_mask |= 1u32 << k;
            } else {
                *slot_ref = entry & DEVICE_LUT_SLOT_VALUE_MASK;
                hit_weight_sum += raw_w;
            }
        }
    }

    if params.stream_mode == 0 {
        let scale = if hit_weight_sum > 1e-6 {
            total_weight_sum / hit_weight_sum
        } else {
            0.0
        };
        for (k, (rw_ref, &raw_w)) in resolved_weights
            .iter_mut()
            .zip(raw_weights.iter())
            .enumerate()
        {
            if (miss_mask & (1u32 << k)) == 0 {
                *rw_ref = raw_w * scale;
            }
        }
    } else {
        resolved_weights = *raw_weights;
    }

    let miss_count = miss_mask.count_ones();
    let shared_expert_scale = if params.stream_mode == 0 {
        let mc_f32 = f32::from(match u16::try_from(miss_count).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 32,
        });
        1.0 + params.alpha_shared_comp * mc_f32
    } else {
        1.0
    };

    SoftMissResolvedSlots {
        resolved_slots,
        resolved_weights,
        shared_expert_scale,
        summary: flm_common::policy::LayerRoutingSummary {
            top_k_ids: *top_k_ids,
            miss_mask,
        },
    }
}

/// Compile the GPU router slot resolution kernel (`ID_ROUTER_RESOLVE_SLOTS`) on the given device.
///
/// # Errors
/// Returns [`flm_common::Error`] if WGSL compilation fails.
pub fn compile_router_resolve_slots_kernel(
    ctx: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let expanded = crate::shader::router_resolve_slots::Params::builder()
        .workgroup_size(ROUTER_RESOLVE_WORKGROUP_SIZE)
        .build()
        .expand()
        .map_err(|e| {
            Error::Compute(format!("failed to expand router_resolve_slots_kernel: {e}"))
        })?;
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        ctx,
        ID_ROUTER_RESOLVE_SLOTS,
        ROUTER_RESOLVE_SLOTS_ENTRY,
        None,
        Some(&expanded),
    );
    ctx.compile(&spec).map_err(|e| {
        Error::Compute(format!(
            "failed to compile router_resolve_slots_kernel: {e}"
        ))
    })
}

/// Kernel identifier for `qmm_small_m.tmpl.wgsl` (`L75.I.1`).
pub const ID_QMM_SMALL_M: KernelId = KernelId::new("qmm_small_m");

/// Kernel identifier for `gather_qmm_small_m.tmpl.wgsl` (`L75.I.1`).
pub const ID_GATHER_QMM_SMALL_M: KernelId = KernelId::new("gather_qmm_small_m");

const QMM_SMALL_M_ENTRY: &str = "qmm_small_m_4bit_kernel";
const GATHER_QMM_SMALL_M_ENTRY: &str = "gather_qmm_small_m_4bit_kernel";
const SMALL_M_DEFAULT_WG: u32 = 64;
const SMALL_M_DEFAULT_GS: u32 = 32;
const SMALL_M_DEFAULT_TILE_M: u32 = 8;

/// Push constants for `qmm_small_m.tmpl.wgsl` (`L75.I.1`, `L80.E.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct QmmSmallMParams {
    /// Batch token count (`M in 2..=8`).
    pub m_tokens: u32,
    /// Output feature dimension (`N`).
    pub out_features: u32,
    /// Input feature dimension (`K`).
    pub in_features: u32,
    /// Alignment padding.
    pub pad: u32,
}

/// Push constants for `gather_qmm_small_m.tmpl.wgsl` (`L75.I.1`, `L80.E.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct GatherQmmSmallMParams {
    /// Batch token count (`M in 2..=8`).
    pub m_tokens: u32,
    /// Output feature dimension (`N`).
    pub out_features: u32,
    /// Input feature dimension (`K`).
    pub in_features: u32,
    /// Number of unique deduplicated experts in the batch (`U`).
    pub num_unique_experts: u32,
    /// Trap T8 zeroed overflow slot index (`num_slots` in `SlotPool`, or `0` when unclamped).
    pub overflow_slot_idx: u32,
}

/// Compile the GPU `qmm_small_m` kernel (`ID_QMM_SMALL_M`) for small-batch (`M = 2..=8`) quantized GEMM (`L75.I.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if WGSL expansion or compilation fails.
pub fn compile_qmm_small_m_kernel(
    ctx: &dyn gpu_compute::ComputeDevice,
    tile_m: u32,
    group_size: u32,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let expanded = crate::shader::qmm_small_m::Params::builder()
        .scalar(crate::shader::qmm_small_m::Scalar::F32)
        .workgroup_size(SMALL_M_DEFAULT_WG)
        .quant_group_size(if group_size == 0 {
            SMALL_M_DEFAULT_GS
        } else {
            group_size
        })
        .max_m(if tile_m == 0 {
            SMALL_M_DEFAULT_TILE_M
        } else {
            tile_m
        })
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("failed to expand qmm_small_m_kernel: {e}")))?;
    let spec = gpu_compute::KernelSpec {
        id: ID_QMM_SMALL_M,
        entry_point: QMM_SMALL_M_ENTRY,
        source: gpu_compute::KernelSource::Wgsl {
            source: &expanded,
            template: None,
        },
    };
    ctx.compile(&spec)
        .map_err(|e| Error::Compute(format!("failed to compile qmm_small_m_kernel: {e}")))
}

/// Compile the GPU `gather_qmm_small_m` kernel (`ID_GATHER_QMM_SMALL_M`) for small-batch routed MoE GEMM (`L75.I.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if WGSL expansion or compilation fails.
pub fn compile_gather_qmm_small_m_kernel(
    ctx: &dyn gpu_compute::ComputeDevice,
    tile_m: u32,
    group_size: u32,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let expanded = crate::shader::gather_qmm_small_m::Params::builder()
        .scalar(crate::shader::gather_qmm_small_m::Scalar::F32)
        .workgroup_size(SMALL_M_DEFAULT_WG)
        .quant_group_size(if group_size == 0 {
            SMALL_M_DEFAULT_GS
        } else {
            group_size
        })
        .max_m(if tile_m == 0 {
            SMALL_M_DEFAULT_TILE_M
        } else {
            tile_m
        })
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(false)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("failed to expand gather_qmm_small_m_kernel: {e}")))?;
    let spec = gpu_compute::KernelSpec {
        id: ID_GATHER_QMM_SMALL_M,
        entry_point: GATHER_QMM_SMALL_M_ENTRY,
        source: gpu_compute::KernelSource::Wgsl {
            source: &expanded,
            template: None,
        },
    };
    ctx.compile(&spec)
        .map_err(|e| Error::Compute(format!("failed to compile gather_qmm_small_m_kernel: {e}")))
}

/// Canonical kernel identifier for `qmm_small_m` reading `bf16x2` `packed_sb` (`L180.A`).
pub const ID_QMM_SMALL_M_PACKED: KernelId = ID_QMM_SMALL_M;
/// Canonical kernel identifier for `gather_qmm_small_m` reading `bf16x2` `packed_sb` (`L180.A`).
pub const ID_GATHER_QMM_SMALL_M_PACKED: KernelId = ID_GATHER_QMM_SMALL_M;

/// Compile the GPU `qmm_small_m` kernel reading `bf16x2` `packed_sb` (`ID_QMM_SMALL_M_PACKED`, `L180.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if WGSL expansion or compilation fails.
pub fn compile_qmm_small_m_packed_kernel(
    ctx: &dyn gpu_compute::ComputeDevice,
    tile_m: u32,
    group_size: u32,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let tmpl = crate::shader::qmm_small_m::Params::builder()
        .scalar(crate::shader::qmm_small_m::Scalar::F32)
        .workgroup_size(SMALL_M_DEFAULT_WG)
        .quant_group_size(if group_size == 0 {
            SMALL_M_DEFAULT_GS
        } else {
            group_size
        })
        .max_m(if tile_m == 0 {
            SMALL_M_DEFAULT_TILE_M
        } else {
            tile_m
        })
        .packed_sb(true)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        ctx,
        ID_QMM_SMALL_M_PACKED,
        QMM_SMALL_M_ENTRY,
        Some(&tmpl),
        None,
    );
    ctx.compile(&spec)
        .map_err(|e| Error::Compute(format!("failed to compile qmm_small_m_packed_kernel: {e}")))
}

/// Compile the GPU `gather_qmm_small_m` kernel reading `bf16x2` `packed_sb` (`ID_GATHER_QMM_SMALL_M_PACKED`, `L180.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if WGSL expansion or compilation fails.
pub fn compile_gather_qmm_small_m_packed_kernel(
    ctx: &dyn gpu_compute::ComputeDevice,
    tile_m: u32,
    group_size: u32,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let tmpl = crate::shader::gather_qmm_small_m::Params::builder()
        .scalar(crate::shader::gather_qmm_small_m::Scalar::F32)
        .workgroup_size(SMALL_M_DEFAULT_WG)
        .quant_group_size(if group_size == 0 {
            SMALL_M_DEFAULT_GS
        } else {
            group_size
        })
        .max_m(if tile_m == 0 {
            SMALL_M_DEFAULT_TILE_M
        } else {
            tile_m
        })
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(false)
        .packed_sb(true)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        ctx,
        ID_GATHER_QMM_SMALL_M_PACKED,
        GATHER_QMM_SMALL_M_ENTRY,
        Some(&tmpl),
        None,
    );
    ctx.compile(&spec).map_err(|e| {
        Error::Compute(format!(
            "failed to compile gather_qmm_small_m_packed_kernel: {e}"
        ))
    })
}

/// Dispatch `qmm_small_m` synchronously on GPU for `M in 2..=8`.
///
/// # Errors
/// Returns [`Error::Compute`] if dispatch or submission fails.
pub fn qmm_small_m_gpu(
    kernel: &dyn ComputeKernel,
    in_x: &GpuTensor,
    (w_q, scales, biases): (&GpuTensor, &GpuTensor, &GpuTensor),
    out_y: &GpuTensor,
    (m_tokens, out_features, in_features): (u32, u32, u32),
) -> Result<()> {
    let params = QmmSmallMParams {
        m_tokens,
        out_features,
        in_features,
        pad: 0,
    };
    crate::kernels::dispatch_kernel_sync(
        in_x.device().as_ref(),
        kernel,
        Dispatch::linear(out_features),
        &[in_x, w_q, scales, biases, out_y],
        &params,
    )
}

/// Dispatch `gather_qmm_small_m` synchronously on GPU for deduplicated expert-union MoE GEMM (`M in 2..=8`).
///
/// # Errors
/// Returns [`Error::Compute`] if dispatch or submission fails.
pub fn gather_qmm_small_m_gpu(
    kernel: &dyn ComputeKernel,
    in_x: &GpuTensor,
    (unique_expert_slots, token_expert_mask): (&GpuTensor, &GpuTensor),
    (w_q, scales, biases): (&GpuTensor, &GpuTensor, &GpuTensor),
    out_y: &GpuTensor,
    (m_tokens, out_features, in_features, num_unique_experts): (u32, u32, u32, u32),
) -> Result<()> {
    let params = GatherQmmSmallMParams {
        m_tokens,
        out_features,
        in_features,
        num_unique_experts,
        overflow_slot_idx: num_unique_experts,
    };
    crate::kernels::dispatch_kernel_sync(
        in_x.device().as_ref(),
        kernel,
        Dispatch::new(out_features, num_unique_experts, 1),
        &[
            in_x,
            unique_expert_slots,
            token_expert_mask,
            w_q,
            scales,
            biases,
            out_y,
        ],
        &params,
    )
}

/// Compile the GPU stochastic sampling kernel (`ID_STOCHASTIC_SAMPLE`) on the given device.
///
/// # Errors
/// Returns [`flm_common::Error`] if WGSL compilation fails.
pub fn compile_stochastic_sample_kernel(
    ctx: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let expanded = crate::shader::stochastic_sample::Params::builder()
        .workgroup_size(SAMPLING_WORKGROUP_SIZE)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("failed to expand stochastic_sample_kernel: {e}")))?;
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        ctx,
        ID_STOCHASTIC_SAMPLE,
        STOCHASTIC_SAMPLE_ENTRY,
        None,
        Some(&expanded),
    );
    ctx.compile(&spec)
        .map_err(|e| Error::Compute(format!("failed to compile stochastic_sample_kernel: {e}")))
}

/// Compile the indirect-seed GPU stochastic sampling kernel (`ID_STOCHASTIC_SAMPLE`,
/// `INDIRECT_SEED = true`) reading `(seed_lo, seed_hi)` from `step_words[3..5]` (`L180.C`).
///
/// # Errors
/// Returns [`flm_common::Error`] if WGSL expansion or pipeline compilation fails.
pub fn compile_stochastic_sample_indirect_kernel(
    ctx: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let tpl = crate::shader::stochastic_sample::Params::builder()
        .workgroup_size(SAMPLING_WORKGROUP_SIZE)
        .indirect_seed(true)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        ctx,
        ID_STOCHASTIC_SAMPLE,
        STOCHASTIC_SAMPLE_ENTRY,
        Some(&tpl),
        None,
    );
    ctx.compile(&spec).map_err(|e| {
        Error::Compute(format!(
            "failed to compile indirect stochastic_sample_kernel: {e}"
        ))
    })
}

/// Exact CPU reference for argmax (greedy token selection).
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN or -infinity.
/// Returns [`flm_common::Error::InvalidShape`] if logits slice is empty.
pub fn argmax_cpu(logits: &[f32]) -> Result<TokenId> {
    if logits.is_empty() {
        return Err(Error::InvalidShape("Logits slice is empty".to_owned()));
    }
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    let mut found_finite = false;

    let (chunks, remainder) = logits.as_chunks::<8>();
    let mut max_v = wide::f32x8::splat(f32::NEG_INFINITY);

    for (chunk_idx, &c) in chunks.iter().enumerate() {
        let v = wide::f32x8::new(c);
        let cand = v.max(max_v);
        if cand != max_v || !found_finite {
            let base_idx = chunk_idx.saturating_mul(8);
            for (lane, &val) in c.iter().enumerate() {
                if !val.is_nan() && val > best_val {
                    best_val = val;
                    best_idx = base_idx.saturating_add(lane);
                    found_finite = true;
                }
            }
            if found_finite {
                max_v = wide::f32x8::splat(best_val);
            }
        }
    }

    let rem_base = chunks.len().saturating_mul(8);
    for (lane, &val) in remainder.iter().enumerate() {
        if !val.is_nan() && val > best_val {
            best_val = val;
            best_idx = rem_base.saturating_add(lane);
            found_finite = true;
        }
    }

    if !found_finite || best_val == f32::NEG_INFINITY {
        return Err(Error::NanPoisoning(
            "All logits are NaN or -infinity during greedy sampling".to_owned(),
        ));
    }
    let idx = u32::try_from(best_idx)
        .map_err(|e| Error::Compute(format!("Vocab index overflow in argmax_cpu: {e}")))?;
    Ok(TokenId::new(idx))
}

/// Exact CPU reference for masked argmax (greedy token selection respecting bitmask).
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if all allowed logits are NaN or no allowed token exists.
/// Returns [`flm_common::Error::InvalidShape`] if logits slice is empty.
pub fn argmax_masked_cpu(logits: &[f32], mask_words: &[u32]) -> Result<TokenId> {
    if logits.is_empty() {
        return Err(Error::InvalidShape("Logits slice is empty".to_owned()));
    }
    let mut best_val = -f32::INFINITY;
    let mut best_idx = u32::MAX;
    let mut found_non_nan = false;

    let (chunks, remainder) = logits.as_chunks::<32>();
    for (word_idx, chunk) in chunks.iter().enumerate() {
        let mask = match mask_words.get(word_idx) {
            Some(&w) => w,
            None => 0,
        };
        if mask == 0 {
            continue;
        }
        let base_idx = word_idx.saturating_mul(BITS_PER_U32);
        let mut bits = mask;
        while bits != 0 {
            let bit_idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if let Some(&v) = chunk.get(bit_idx)
                && !v.is_nan()
            {
                found_non_nan = true;
                if v > best_val {
                    best_val = v;
                    match u32::try_from(base_idx.saturating_add(bit_idx)) {
                        Ok(idx) => best_idx = idx,
                        Err(err) => {
                            tracing::error!("Vocab index overflow in argmax_masked_cpu: {err}");
                        }
                    }
                }
            }
        }
    }

    let rem_base = chunks.len().saturating_mul(BITS_PER_U32);
    let rem_word_idx = chunks.len();
    if let Some(&mask) = mask_words.get(rem_word_idx)
        && mask != 0
    {
        for (bit_idx, &v) in remainder.iter().enumerate() {
            if (mask & (1u32 << bit_idx)) != 0 && !v.is_nan() {
                found_non_nan = true;
                if v > best_val {
                    best_val = v;
                    match u32::try_from(rem_base.saturating_add(bit_idx)) {
                        Ok(idx) => best_idx = idx,
                        Err(err) => {
                            tracing::error!("Vocab index overflow in argmax_masked_cpu: {err}");
                        }
                    }
                }
            }
        }
    }

    if !found_non_nan || best_idx == u32::MAX {
        return Err(Error::NanPoisoning(
            "All allowed logits are NaN or masked out in argmax_masked_cpu".to_owned(),
        ));
    }
    Ok(TokenId::new(best_idx))
}

#[inline]
fn apply_single_token_penalty(logits: &mut [f32], idx: usize, penalty: f32) {
    if let Some(val) = logits.get_mut(idx) {
        if *val <= f32::NEG_INFINITY || val.is_nan() {
            return;
        }
        if *val > 0.0 {
            *val /= penalty;
        } else {
            *val *= penalty;
        }
    }
}

#[inline]
fn u32_to_usize(v: u32) -> Option<usize> {
    match usize::try_from(v) {
        Ok(idx) => Some(idx),
        Err(err) => {
            tracing::trace!(%err, "u32 to usize overflow");
            None
        }
    }
}

/// Zero-allocation CPU reference for repetition penalty using a caller-provided seen-token bitset.
///
/// `seen_bitset` must have length at least `logits.len.div_ceil(32)`. All words touched during
/// this call are reset back to `0` before returning so the bitset remains clean for subsequent calls.
pub fn repetition_penalty_with_bitset(
    logits: &mut [f32],
    history: &[u32],
    penalty: f32,
    seen_bitset: &mut [u32],
) {
    if !penalty.is_finite()
        || penalty <= 0.0
        || (penalty - 1.0).abs() < FLOAT_IDENTITY_EPSILON
        || history.is_empty()
    {
        return;
    }
    for &token in history {
        if let Some(idx) = u32_to_usize(token) {
            let word_idx = idx >> 5;
            let bit = 1u32 << (idx & 31);
            if let Some(word) = seen_bitset.get_mut(word_idx)
                && (*word & bit) == 0
            {
                *word |= bit;
                apply_single_token_penalty(logits, idx, penalty);
            }
        }
    }
    for &token in history {
        if let Some(idx) = u32_to_usize(token)
            && let Some(word) = seen_bitset.get_mut(idx >> 5)
        {
            *word = 0;
        }
    }
}

/// Exact CPU reference for repetition penalty (`HuggingFace` semantics).
/// If logit > 0, logit = logit / penalty; else logit = logit * penalty.
pub fn repetition_penalty_cpu(logits: &mut [f32], context_tokens: &[TokenId], penalty: f32) {
    if !penalty.is_finite()
        || penalty <= 0.0
        || (penalty - 1.0).abs() < FLOAT_IDENTITY_EPSILON
        || context_tokens.is_empty()
    {
        return;
    }
    let needed_words = logits.len().div_ceil(BITS_PER_U32);
    let mut seen = vec![0u32; needed_words];
    for &tok in context_tokens {
        if let Some(idx) = u32_to_usize(tok.get()) {
            let word_idx = idx >> 5;
            let bit = 1u32 << (idx & 31);
            if let Some(word) = seen.get_mut(word_idx)
                && (*word & bit) == 0
            {
                *word |= bit;
                apply_single_token_penalty(logits, idx, penalty);
            }
        }
    }
}

/// Dispatch argmax on GPU with optional token bitmask buffer.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or tensor dtypes are invalid.
pub fn argmax_gpu(
    kernel: &dyn ComputeKernel,
    in_logits: &GpuTensor,
    out_idx: &GpuTensor,
    mask_buffer: Option<&GpuTensor>,
) -> Result<()> {
    if out_idx.dtype != DType::U32 {
        return Err(Error::InvalidDType(format!(
            "out_idx must have DType::U32, got {:?}",
            out_idx.dtype
        )));
    }
    let size = u32::try_from(in_logits.numel())
        .map_err(|e| Error::Compute(format!("logits size overflow: {e}")))?;
    let params = ArgmaxParams { size };
    if let Some(mask) = mask_buffer {
        if mask.dtype != DType::U32 {
            return Err(Error::InvalidDType(format!(
                "mask_buffer must have DType::U32, got {:?}",
                mask.dtype
            )));
        }
        crate::kernels::dispatch_kernel_sync(
            in_logits.device().as_ref(),
            kernel,
            Dispatch::linear(1),
            &[in_logits, out_idx, mask],
            &params,
        )
    } else {
        crate::kernels::dispatch_kernel_sync(
            in_logits.device().as_ref(),
            kernel,
            Dispatch::linear(1),
            &[in_logits, out_idx],
            &params,
        )
    }
}

/// Dispatch repetition penalty on GPU.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or `context_tokens` is not `U32`.
pub fn repetition_penalty_gpu(
    kernel: &dyn ComputeKernel,
    logits: &GpuTensor,
    context_tokens: &GpuTensor,
    penalty: f32,
) -> Result<()> {
    if context_tokens.dtype != DType::U32 {
        return Err(Error::InvalidDType(format!(
            "context_tokens must have DType::U32, got {:?}",
            context_tokens.dtype
        )));
    }
    let num_tokens = u32::try_from(context_tokens.numel())
        .map_err(|e| Error::Compute(format!("num_tokens overflow: {e}")))?;
    if (penalty - 1.0).abs() < FLOAT_IDENTITY_EPSILON || num_tokens == 0 {
        return Ok(());
    }
    let params = RepetitionParams::new(num_tokens, penalty, HistoryDedup::MayContainDuplicates);
    let grid_size = num_tokens.div_ceil(SAMPLING_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        logits.device().as_ref(),
        kernel,
        Dispatch::linear(grid_size),
        &[logits, context_tokens],
        &params,
    )
}

/// Softmax
///
/// # Panics
/// Panics on len mismatch.
pub fn softmax_cpu(logits: &[f32], out: &mut [f32]) {
    assert_eq!(logits.len(), out.len());
    let mut max_val = -f32::INFINITY;
    for &v in logits {
        if !v.is_nan() && v > max_val {
            max_val = v;
        }
    }
    if max_val == -f32::INFINITY {
        out.fill(0.0);
        return;
    }
    let mut sum = 0.0f32;
    for (o, &v) in out.iter_mut().zip(logits.iter()) {
        let e = (v - max_val).exp();
        *o = e;
        sum += e;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for o in out.iter_mut() {
        *o *= inv_sum;
    }
}

mod sampling_tail;
pub use sampling_tail::*;

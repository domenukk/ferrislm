//! GPU CSR-bucketed MoE prefill with zero-host-sync non-empty M-tile compaction, indirect
//! dispatch (`0` empty workgroups across Vulkan and WebGPU), fused `Gate+Up+SwiGLU`, and
//! minimized `var<workgroup>` footprint (`L188.D`, `L192.A`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{DType, Error, LayerIdx, Result};
use flm_model::{
    MlpModule,
    model::{
        Model, SlotPoolBinding,
        graph_weights::{DeviceQuantWeights, MoeWeights, QuantScaleBiasBuffers},
    },
    modules::{
        MoeBlock,
        moe::csr::{
            MOE_CSR_INDIRECT_WORDS, MOE_CSR_MAX_EXPERTS, MOE_CSR_WORDS_PER_ACTIVE_TILE,
            MoeCsrBlockDims, MoeCsrBuildBindings, MoeCsrExpertCap, MoeCsrFlatPackedWeights,
            MoeCsrIndirectKernels, MoeCsrProjection, build_gather_qmm_csr_params,
            record_moe_csr_flat_packed_indirect, record_moe_csr_slot_pool_indirect,
        },
    },
};
use flm_ops::{
    kernels::{
        elementwise::{SWIGLU_MODE_SILU_MUL, SwigluParams},
        gemm_f32::{GEMM_F32_TILE_M, GEMM_F32_TILE_N, GemmF32Params, GemmLayout},
        moe_csr::{
            compile_gather_qmm_csr_kernel, compile_gather_qmm_csr_swiglu_kernel,
            compile_moe_csr_build_buckets_kernel, compile_moe_csr_filter_chunk_tiles_kernel,
            max_csr_active_tiles, record_moe_csr_build_buckets,
        },
        sampling::RouterResolveParams,
    },
    metal_simdgroup::{
        can_use_metal_csr_moe, compile_metal_csr_qmm_kernel, compile_metal_csr_swiglu_kernel,
    },
    registry::{MatmulPlan, MatmulProjectionKind},
};
use gpu_compute::{
    Binding, BindingSlice, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId,
    TypedBuffer,
};

use super::{
    GpuChunkExecEnv, GpuPrefillScratch, ScopedSlotWindowSlices, map_compute_error,
    try_record_batched_shared_experts, u32_or_zero_router_param,
};
use crate::state::SessionState;

/// Maximum tokens grouped into one GPU CSR MoE macro-block (`512` saturates `MOE_CSR_TILE_M = 16`
/// tiles across `128..=256` experts in a single compacted indirect pass).
pub(crate) const MOE_CSR_MAX_BLOCK_TOKENS: usize = 512;

/// Upper bound on persistent CSR `routed_act` scratch (`16 MiB`; fused `Gate+Up+SwiGLU` eliminates
/// separate `routed_gate` and `routed_up` allocations on all `PackedBf16x2` and `SlotPool` models).
const MOE_CSR_MAX_ACT_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
const MOE_CSR_BYTES_PER_F32: usize = size_of::<f32>();
const MOE_CSR_ROUTER_MODE: u32 = 3;
const MOE_CSR_COMBINE_MODE: u32 = 4;
const MOE_CSR_DEFAULT_WG: u32 = 64;
const MOE_CSR_DEFAULT_MAX_M: u32 = 8;
const MOE_CSR_DEFAULT_GROUP_SIZE: u32 = 64;
const MOE_CSR_COMBINE_WG: u32 = 256;

const COMBINE_FLAG_SHARED: u32 = 1 << 0;
const COMBINE_FLAG_GUARD: u32 = 1 << 1;
const COMBINE_FLAG_SHARED_GATE: u32 = 1 << 2;

/// Mode flag bit for softmax routing in [`MoeBatchedRouterTopkParams`].
pub(super) const MOE_ROUTER_MODE_SOFTMAX: u32 = 1 << 0;
/// Mode flag bit for normalized top-k weights in [`MoeBatchedRouterTopkParams`].
pub(super) const MOE_ROUTER_MODE_NORM_TOPK: u32 = 1 << 1;
/// Maximum routing group count (`n_group`) supported by `moe_batched_router_topk_kernel` (`CSR_MODE = 3`).
pub(super) const MOE_ROUTER_MAX_GROUPS: usize = 32;

const ENTRY_BATCHED_ROUTER_TOPK: &str = "moe_batched_router_topk_kernel";
const ENTRY_CSR_COMBINE_RESIDUAL: &str = "moe_csr_combine_residual_kernel";

const ID_MOE_BATCHED_ROUTER_TOPK: KernelId = KernelId::new("moe_batched_router_topk");
const ID_MOE_CSR_COMBINE_RESIDUAL: KernelId = KernelId::new("moe_csr_combine_residual");

const ERR_CSR_CACHE_POISONED: &str = "MoE CSR aux kernel cache poisoned";
const ERR_CSR_UNPACKED_POISONED: &str = "MoE CSR unpacked scratch mutex poisoned";
const ERR_CSR_DIM_OVERFLOW: &str = "MoE CSR dimension overflow";

static MOE_CSR_BLOCKS_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of MoE macro-blocks executed through the GPU CSR-bucketed prefill path (`L188.D`, `L192.A`).
#[must_use]
pub fn moe_csr_blocks_total() -> u64 {
    MOE_CSR_BLOCKS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Resets [`moe_csr_blocks_total`] to zero (`L188.D`, `L192.A`).
pub fn reset_moe_csr_blocks_total() {
    MOE_CSR_BLOCKS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Push constants for `moe_batched_router_topk_kernel` (`CSR_MODE = 3`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct MoeBatchedRouterTopkParams {
    pub(super) m_tokens: u32,
    pub(super) num_experts: u32,
    pub(super) top_k: u32,
    pub(super) n_group: u32,
    pub(super) topk_group: u32,
    pub(super) router_tok_stride: u32,
    pub(super) mode_flags: u32,
    pub(super) routed_scaling: f32,
    pub(super) router_denom_eps: f32,
}

/// Push constants for `moe_csr_combine_residual_kernel` (`CSR_MODE = 4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeCsrCombineResidualParams {
    total_tokens: u32,
    top_k: u32,
    hidden_dim: u32,
    router_tok_stride: u32,
    flags: u32,
    clip_alpha: f32,
    pad0: u32,
    pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CsrAuxKernelKey {
    csr_mode: u32,
    router_max_experts: u32,
}

struct CachedCsrAuxKernelEntry {
    device: Weak<dyn ComputeDevice>,
    key: CsrAuxKernelKey,
    kernel: Arc<dyn ComputeKernel>,
}

fn compile_csr_aux_kernel(
    device: &Arc<dyn ComputeDevice>,
    key: CsrAuxKernelKey,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedCsrAuxKernelEntry>>> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut guard = mutex
            .lock()
            .map_err(|e| Error::Compute(format!("{ERR_CSR_CACHE_POISONED}: {e}")))?;
        guard.retain(|e| e.device.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|e| e.key == key && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
        {
            return Ok(Arc::clone(&hit.kernel));
        }
    }

    let (id, entry) = match key.csr_mode {
        MOE_CSR_ROUTER_MODE => (ID_MOE_BATCHED_ROUTER_TOPK, ENTRY_BATCHED_ROUTER_TOPK),
        _ => (ID_MOE_CSR_COMBINE_RESIDUAL, ENTRY_CSR_COMBINE_RESIDUAL),
    };
    let tpl = flm_ops::shader::gather_qmm_small_m::Params::builder()
        .scalar(flm_ops::shader::gather_qmm_small_m::Scalar::F32)
        .workgroup_size(MOE_CSR_DEFAULT_WG)
        .quant_group_size(MOE_CSR_DEFAULT_GROUP_SIZE)
        .max_m(MOE_CSR_DEFAULT_MAX_M)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(false)
        .packed_sb(false)
        .csr_mode(key.csr_mode)
        .router_max_experts(key.router_max_experts)
        .build()
        .template();
    let spec =
        flm_ops::embedded_spirv::resolve_kernel_spec(device.as_ref(), id, entry, Some(&tpl), None);
    let compiled = device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile {entry}: {e}")))?;

    let mut guard = mutex
        .lock()
        .map_err(|e| Error::Compute(format!("{ERR_CSR_CACHE_POISONED}: {e}")))?;
    guard.retain(|e| e.device.strong_count() > 0);
    if let Some(hit) = guard
        .iter()
        .find(|e| e.key == key && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
    {
        return Ok(Arc::clone(&hit.kernel));
    }
    guard.push(CachedCsrAuxKernelEntry {
        device: Arc::downgrade(device),
        key,
        kernel: Arc::clone(&compiled),
    });
    drop(guard);
    Ok(compiled)
}

pub(super) fn get_or_compile_batched_router_topk_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_csr_aux_kernel(
        device,
        CsrAuxKernelKey {
            csr_mode: MOE_CSR_ROUTER_MODE,
            router_max_experts: MoeCsrExpertCap::E512.max_experts_u32(),
        },
    )
}

pub(super) fn get_or_compile_csr_combine_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_csr_aux_kernel(
        device,
        CsrAuxKernelKey {
            csr_mode: MOE_CSR_COMBINE_MODE,
            router_max_experts: MoeCsrExpertCap::E512.max_experts_u32(),
        },
    )
}

/// Pre-compiles the compacted GPU CSR MoE prefill and batched router pipelines on `device` (`L192.A`).
pub(in crate::prefill) fn prewarm_moe_csr_kernels(
    device: &Arc<dyn ComputeDevice>,
    group_size: u32,
) {
    let gs = if group_size == 32 || group_size == 64 {
        group_size
    } else {
        MOE_CSR_DEFAULT_GROUP_SIZE
    };
    for cap in [MoeCsrExpertCap::E128, MoeCsrExpertCap::E256] {
        if let Err(err) = compile_moe_csr_build_buckets_kernel(device, cap) {
            tracing::debug!(error = %err, ?cap, "MoE CSR bucket-build prewarm skipped");
        }
    }
    let use_metal_csr = can_use_metal_csr_moe(device.as_ref(), gs);
    for with_slot_pool in [false, true] {
        let swiglu_res = if use_metal_csr {
            compile_metal_csr_swiglu_kernel(device, gs, with_slot_pool)
        } else {
            compile_gather_qmm_csr_swiglu_kernel(device, gs, with_slot_pool)
        };
        if let Err(err) = swiglu_res {
            tracing::debug!(error = %err, with_slot_pool, use_metal_csr, "MoE CSR fused SwiGLU prewarm skipped");
        }
        let qmm_res = if use_metal_csr {
            compile_metal_csr_qmm_kernel(device, gs, with_slot_pool, true)
        } else {
            compile_gather_qmm_csr_kernel(device, gs, with_slot_pool, true)
        };
        if let Err(err) = qmm_res {
            tracing::debug!(error = %err, with_slot_pool, use_metal_csr, "MoE CSR down QMM prewarm skipped");
        }
    }
    if let Err(err) = compile_moe_csr_filter_chunk_tiles_kernel(device) {
        tracing::debug!(error = %err, "MoE CSR chunk-filter prewarm skipped");
    }
    if let Err(err) = get_or_compile_batched_router_topk_kernel(device) {
        tracing::debug!(error = %err, "MoE batched router prewarm skipped");
    }
    if let Err(err) = get_or_compile_csr_combine_kernel(device) {
        tracing::debug!(error = %err, "MoE CSR combine prewarm skipped");
    }
}

/// Device scratch for compacted indirect GPU CSR-bucketed MoE prefill (`L188.D`, `L192.A`).
#[derive(Debug)]
pub(crate) struct MoeCsrBatchScratch {
    pub(super) rows: usize,
    pub(super) max_top_k: usize,
    pub(super) max_inter: usize,
    pub(super) max_active_tiles: usize,
    pub(super) bucket_offsets: TypedBuffer<u32>,
    pub(super) token_slots: TypedBuffer<u32>,
    pub(super) active_tiles: TypedBuffer<u32>,
    pub(super) indirect_args: TypedBuffer<u32>,
    pub(super) routed_act: TypedBuffer<f32>,
    pub(super) unpacked_gate_up: Mutex<Option<(TypedBuffer<f32>, TypedBuffer<f32>)>>,
    pub(super) shared_gate_logits: TypedBuffer<f32>,
}

impl MoeCsrBatchScratch {
    /// Allocates compacted GPU CSR MoE scratch for models containing at least one MoE layer with
    /// `num_experts <= 512` and `max_chunk_m >= 2`.
    ///
    /// # Errors
    /// Returns [`Error`] if device buffer allocation fails.
    pub(crate) fn for_model(model: &Model, max_chunk_m: usize) -> Result<Option<Self>> {
        if max_chunk_m < 2 || model.context.as_any().is::<flm_ops::CpuDevice>() {
            return Ok(None);
        }
        let mut max_experts = 0usize;
        let mut max_top_k = 0usize;
        let mut max_inter = 0usize;
        for layer in &model.layers {
            if let MlpModule::Moe(moe) = &layer.mlp
                && moe.num_experts > 0
                && moe.num_experts <= MOE_CSR_MAX_EXPERTS
            {
                max_experts = max_experts.max(moe.num_experts);
                max_top_k = max_top_k.max(moe.top_k);
                max_inter = max_inter.max(moe.moe_intermediate_size);
            }
        }
        if max_experts == 0 || max_top_k == 0 || max_inter == 0 {
            return Ok(None);
        }
        let bytes_per_tok = max_top_k
            .saturating_mul(max_inter)
            .saturating_mul(MOE_CSR_BYTES_PER_F32)
            .max(1);
        let budget_rows = MOE_CSR_MAX_ACT_SCRATCH_BYTES
            .div_euclid(bytes_per_tok)
            .max(2);
        let rows = max_chunk_m.min(MOE_CSR_MAX_BLOCK_TOKENS).min(budget_rows);
        if rows < 2 {
            return Ok(None);
        }

        let ctx = model.context.as_ref();
        let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
        let inter_elems = rows.saturating_mul(max_top_k).saturating_mul(max_inter);
        let max_tiles = max_csr_active_tiles(rows, max_top_k, max_experts).max(1);
        let tile_words = max_tiles.saturating_mul(MOE_CSR_WORDS_PER_ACTIVE_TILE);
        Ok(Some(Self {
            rows,
            max_top_k,
            max_inter,
            max_active_tiles: max_tiles,
            bucket_offsets: TypedBuffer::<u32>::storage(ctx, max_experts + 1).map_err(map)?,
            token_slots: TypedBuffer::<u32>::storage(ctx, rows.saturating_mul(max_top_k))
                .map_err(map)?,
            active_tiles: TypedBuffer::<u32>::storage(ctx, tile_words).map_err(map)?,
            indirect_args: TypedBuffer::<u32>::storage(ctx, MOE_CSR_INDIRECT_WORDS).map_err(map)?,
            routed_act: TypedBuffer::<f32>::storage(ctx, inter_elems).map_err(map)?,
            unpacked_gate_up: Mutex::new(None),
            shared_gate_logits: TypedBuffer::<f32>::storage(ctx, rows).map_err(map)?,
        }))
    }

    fn ensure_unpacked_gate_up(&self, model: &Model) -> Result<()> {
        let mut guard = self
            .unpacked_gate_up
            .lock()
            .map_err(|e| Error::Compute(format!("{ERR_CSR_UNPACKED_POISONED}: {e}")))?;
        if guard.is_none() {
            let inter_elems = self
                .rows
                .saturating_mul(self.max_top_k)
                .saturating_mul(self.max_inter);
            let ctx = model.context.as_ref();
            let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
            let gate = TypedBuffer::<f32>::storage(ctx, inter_elems).map_err(map)?;
            let up = TypedBuffer::<f32>::storage(ctx, inter_elems).map_err(map)?;
            *guard = Some((gate, up));
        }
        drop(guard);
        Ok(())
    }
}

fn dim_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|e| Error::InvalidShape(format!("{ERR_CSR_DIM_OVERFLOW}: {e}")))
}

pub(super) fn resolve_moe_group_size(
    moe: &MoeBlock,
    slot_pool: Option<SlotPoolBinding<'_>>,
    model: &Model,
) -> u32 {
    const BF16_BYTES_U32: u32 = 2;
    if let Some(sp) = slot_pool {
        let out_u32 = u32_or_zero_router_param(moe.moe_intermediate_size);
        let in_u32 = u32_or_zero_router_param(moe.hidden_size);
        let scales_span = sp
            .bundle
            .gate_b_offset_bytes
            .saturating_sub(sp.bundle.gate_s_offset_bytes);
        let denom = out_u32.saturating_mul(BF16_BYTES_U32);
        if denom > 0 && scales_span >= denom {
            let groups_per_row = scales_span.div_euclid(denom);
            if groups_per_row > 0 && in_u32.is_multiple_of(groups_per_row) {
                let inferred = in_u32.div_euclid(groups_per_row);
                if inferred == 32 || inferred == 64 {
                    return inferred;
                }
            }
        }
    }
    if let Some(first_exp) = moe.experts.first()
        && (first_exp.gate_proj.group_size == 32 || first_exp.gate_proj.group_size == 64)
    {
        return u32_or_zero_router_param(first_exp.gate_proj.group_size);
    }
    if moe.shared_gate_proj.group_size == 32 || moe.shared_gate_proj.group_size == 64 {
        return u32_or_zero_router_param(moe.shared_gate_proj.group_size);
    }
    u32_or_zero_router_param(model.lm_head.group_size)
}

fn check_csr_moe_eligibility(
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    moe: &MoeBlock,
    moe_weights: Option<&MoeWeights>,
    slot_pool: Option<SlotPoolBinding<'_>>,
) -> Option<(u32, bool, MoeCsrExpertCap)> {
    let csr = scratch.moe_csr_batch.as_ref()?;
    let expert_cap = MoeCsrExpertCap::for_num_experts(moe.num_experts)?;
    let is_cpu = env.model.context.as_any().is::<flm_ops::CpuDevice>();
    let has_lora = moe.shared_gate_lora.is_some()
        || moe.shared_up_lora.is_some()
        || moe.shared_down_lora.is_some()
        || moe.paged_lora_bank.is_some();
    if is_cpu
        || env.gpu.kernels.dtype != DType::F32
        || env.m_len < 2
        || has_lora
        || env.model.residual_multiplier().is_some()
        || scratch.h_tokens.len() > 1
        || scratch.m_in_tokens.len() > 1
        || scratch.indices_tokens.len() != 1
        || scratch.weights_tokens.len() != 1
        || scratch.expert_out_tokens.len() != 1
        || scratch.mlp_out_tokens.len() != 1
        || moe.top_k == 0
        || moe.top_k > csr.max_top_k
        || moe.moe_intermediate_size == 0
        || moe.moe_intermediate_size > csr.max_inter
        || (slot_pool.is_none() && moe_weights.is_none())
    {
        return None;
    }
    if let Some(mw) = moe_weights
        && (mw.experts_gate.is_non_affine4()
            || mw.experts_up.is_non_affine4()
            || mw.experts_down.is_non_affine4()
            || (moe.shared_gate_proj.out_features > 0
                && (mw.shared_gate.is_non_affine4()
                    || mw.shared_up.is_non_affine4()
                    || mw.shared_down.is_non_affine4())))
    {
        return None;
    }
    let gs = resolve_moe_group_size(moe, slot_pool, env.model);
    let gs_usize = gs as usize;
    if (gs != 32 && gs != 64)
        || !moe.hidden_size.is_multiple_of(gs_usize)
        || !moe.moe_intermediate_size.is_multiple_of(gs_usize)
    {
        return None;
    }
    let packed_sb = if slot_pool.is_some() {
        true
    } else {
        let mw = moe_weights?;
        matches!(
            mw.experts_gate.scale_bias,
            QuantScaleBiasBuffers::PackedBf16x2(_)
        ) && matches!(
            mw.experts_up.scale_bias,
            QuantScaleBiasBuffers::PackedBf16x2(_)
        ) && matches!(
            mw.experts_down.scale_bias,
            QuantScaleBiasBuffers::PackedBf16x2(_)
        )
    };
    Some((gs, packed_sb, expert_cap))
}

struct CsrProjDispatchArgs<'a> {
    proj: MoeCsrProjection,
    in_x: &'a dyn Binding,
    out_y: &'a dyn Binding,
    flat_weights: Option<&'a DeviceQuantWeights>,
    slot_pool: Option<SlotPoolBinding<'a>>,
    out_features: u32,
    in_features: u32,
    top_k: u32,
    num_experts: u32,
    resolve_params: &'a RouterResolveParams,
    zero_unmapped: bool,
}

fn active_layer_chunk_mask(
    state: &SessionState,
    idx: LayerIdx,
    num_experts: usize,
    slot_pool: Option<SlotPoolBinding<'_>>,
) -> u64 {
    let Some(sp) = slot_pool.filter(|p| !p.chunks.is_empty()) else {
        return 0;
    };
    let Some(residency) = state.residency() else {
        return 0;
    };
    let mut mask = 0u64;
    for exp_id in 0..num_experts {
        let Some(slot_id) = residency.get_resident_slot(idx, flm_common::ExpertId::new(exp_id))
        else {
            continue;
        };
        let slot_u32 = match u32::try_from(slot_id.get()) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(
                    layer = idx.get(),
                    expert = exp_id,
                    slot = slot_id.get(),
                    error = %err,
                    "Resident slot index overflows u32; disabling chunk mask optimization"
                );
                return 0;
            }
        };
        for (chunk_idx, chunk) in sp.chunks.iter().enumerate() {
            if slot_u32 >= chunk.window_base_slot
                && slot_u32
                    < chunk
                        .window_base_slot
                        .saturating_add(chunk.window_slot_count)
            {
                if chunk_idx >= u64::BITS as usize {
                    return 0;
                }
                mask |= 1u64 << chunk_idx;
                break;
            }
        }
    }
    mask
}

fn dispatch_csr_single_projection_indirect(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    csr: &MoeCsrBatchScratch,
    qmm_kernel: &dyn ComputeKernel,
    args: &CsrProjDispatchArgs<'_>,
) -> Result<()> {
    let map = |e: gpu_compute::DeviceError| map_compute_error(env.model, &e);
    let indirect_offset = args.proj.indirect_offset_bytes();
    let params = build_gather_qmm_csr_params(
        args.proj,
        args.slot_pool,
        (
            args.out_features,
            args.in_features,
            args.top_k,
            args.num_experts,
        ),
        (
            args.resolve_params.layer_idx,
            args.resolve_params.lut_stride,
            args.resolve_params.slots_per_chunk,
            args.zero_unmapped,
        ),
    );
    if let Some(sp) = args.slot_pool {
        cmd.dispatch_indirect_with(
            qmm_kernel,
            &[
                args.in_x,
                &csr.active_tiles,
                &csr.token_slots,
                sp.arena,
                sp.arena,
                args.out_y,
                &env.gpu.expert_to_slot_buf,
            ],
            bytemuck::bytes_of(&params),
            &csr.indirect_args,
            indirect_offset,
        )
        .map_err(map)
    } else if let Some(dw) = args.flat_weights {
        match &dw.scale_bias {
            QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => cmd
                .dispatch_indirect_with(
                    qmm_kernel,
                    &[
                        args.in_x,
                        &csr.active_tiles,
                        &csr.token_slots,
                        dw.w_q.as_ref(),
                        packed_sb.as_ref(),
                        args.out_y,
                    ],
                    bytemuck::bytes_of(&params),
                    &csr.indirect_args,
                    indirect_offset,
                )
                .map_err(map),
            QuantScaleBiasBuffers::SeparateF32 { scales, biases } => cmd
                .dispatch_indirect_with(
                    qmm_kernel,
                    &[
                        args.in_x,
                        &csr.active_tiles,
                        &csr.token_slots,
                        dw.w_q.as_ref(),
                        scales,
                        biases,
                        args.out_y,
                    ],
                    bytemuck::bytes_of(&params),
                    &csr.indirect_args,
                    indirect_offset,
                )
                .map_err(map),
            QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => Err(Error::Config(
                "CSR indirect MoE dispatch does not support MXFP4 scale buffers".to_owned(),
            )),
        }
    } else {
        Err(Error::Compute(
            "missing both slot_pool and flat MoE weights in CSR indirect dispatch".to_owned(),
        ))
    }
}

struct CsrBlockContext<'a> {
    moe: &'a MoeBlock,
    moe_weights: Option<&'a MoeWeights>,
    slot_pool: Option<SlotPoolBinding<'a>>,
    resolve_params: &'a RouterResolveParams,
    build_kernel: &'a dyn ComputeKernel,
    fused_swiglu_kernel: Option<&'a dyn ComputeKernel>,
    qmm_kernel: &'a dyn ComputeKernel,
    filter_chunk_kernel: Option<&'a dyn ComputeKernel>,
    combine_kernel: &'a dyn ComputeKernel,
    has_shared: bool,
    chunk_mask: u64,
}

fn dispatch_csr_combine_residual(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    csr: &MoeCsrBatchScratch,
    combine_kernel: &dyn ComputeKernel,
    (exp_slice, w_slice, shared_slice, h_slice): (
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
    ),
    (rows, hidden, top_k, stride): (usize, usize, usize, usize),
    (has_shared, has_shared_gate): (bool, bool),
) -> Result<()> {
    let map = |e: gpu_compute::DeviceError| map_compute_error(env.model, &e);
    let mut flags = 0u32;
    if has_shared {
        flags |= COMBINE_FLAG_SHARED;
    }
    if has_shared_gate {
        flags |= COMBINE_FLAG_SHARED_GATE;
    }
    let clip_alpha = if let Some(alpha) = env.model.hidden_clip {
        flags |= COMBINE_FLAG_GUARD;
        alpha
    } else {
        0.0
    };
    let combine_params = MoeCsrCombineResidualParams {
        total_tokens: dim_u32(rows)?,
        top_k: dim_u32(top_k)?,
        hidden_dim: dim_u32(hidden)?,
        router_tok_stride: dim_u32(stride)?,
        flags,
        clip_alpha,
        pad0: 0,
        pad1: 0,
    };
    let total_elems = dim_u32(rows.saturating_mul(hidden))?;
    let sg_bind: &dyn Binding = &csr.shared_gate_logits;
    cmd.dispatch_with(
        combine_kernel,
        Dispatch::linear(total_elems.div_ceil(MOE_CSR_COMBINE_WG)),
        &[
            exp_slice,
            w_slice,
            shared_slice,
            sg_bind,
            h_slice,
            &env.gpu.clip_counter_buf,
        ],
        bytemuck::bytes_of(&combine_params),
    )
    .map_err(map)?;
    cmd.barrier_compute().map_err(map)
}

fn record_csr_unpacked_routed_indirect(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    csr: &MoeCsrBatchScratch,
    ctx: &CsrBlockContext<'_>,
    dims: &MoeCsrBlockDims,
    build: &MoeCsrBuildBindings<'_>,
    (m_in_slice, act_slice, exp_out_slice, inter_elems): (
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        usize,
    ),
) -> Result<()> {
    let map = |e: gpu_compute::DeviceError| map_compute_error(env.model, &e);
    record_moe_csr_build_buckets(cmd, ctx.build_kernel, build, &dims.build_params())?;
    csr.ensure_unpacked_gate_up(env.model)?;
    let guard = csr
        .unpacked_gate_up
        .lock()
        .map_err(|e| Error::Compute(format!("{ERR_CSR_UNPACKED_POISONED}: {e}")))?;
    let (gate_buf, up_buf) = guard
        .as_ref()
        .ok_or_else(|| Error::Compute("unpacked CSR scratch missing".to_owned()))?;
    let gate_slice = BindingSlice::elements(gate_buf, 0, inter_elems).map_err(map)?;
    let up_slice = BindingSlice::elements(up_buf, 0, inter_elems).map_err(map)?;
    let (gate_w, up_w, down_w) = match ctx.moe_weights {
        Some(mw) => (
            Some(&mw.experts_gate),
            Some(&mw.experts_up),
            Some(&mw.experts_down),
        ),
        None => (None, None, None),
    };
    let proj_pairs: [(MoeCsrProjection, &dyn Binding, Option<&DeviceQuantWeights>); 2] = [
        (MoeCsrProjection::Gate, &gate_slice, gate_w),
        (MoeCsrProjection::Up, &up_slice, up_w),
    ];
    for (proj, out_y, fw) in proj_pairs {
        dispatch_csr_single_projection_indirect(
            cmd,
            env,
            csr,
            ctx.qmm_kernel,
            &CsrProjDispatchArgs {
                proj,
                in_x: m_in_slice,
                out_y,
                flat_weights: fw,
                slot_pool: ctx.slot_pool,
                out_features: dims.inter_dim,
                in_features: dims.hidden_dim,
                top_k: dims.top_k,
                num_experts: dims.num_experts,
                resolve_params: ctx.resolve_params,
                zero_unmapped: true,
            },
        )?;
    }
    cmd.barrier_compute().map_err(map)?;

    let swiglu_u32 = dim_u32(inter_elems)?;
    let swiglu_wg = env.gpu.kernels.swiglu.workgroup_size()[0].max(1);
    let swiglu_params = SwigluParams {
        num_elements: swiglu_u32,
        mode: SWIGLU_MODE_SILU_MUL,
    };
    cmd.dispatch_with(
        env.gpu.kernels.swiglu.as_ref(),
        Dispatch::linear(swiglu_u32.div_ceil(swiglu_wg)),
        &[&gate_slice, &up_slice, act_slice],
        bytemuck::bytes_of(&swiglu_params),
    )
    .map_err(map)?;
    drop(guard);
    cmd.barrier_compute().map_err(map)?;

    dispatch_csr_single_projection_indirect(
        cmd,
        env,
        csr,
        ctx.qmm_kernel,
        &CsrProjDispatchArgs {
            proj: MoeCsrProjection::Down,
            in_x: act_slice,
            out_y: exp_out_slice,
            flat_weights: down_w,
            slot_pool: ctx.slot_pool,
            out_features: dims.hidden_dim,
            in_features: dims.inter_dim,
            top_k: dims.top_k,
            num_experts: dims.num_experts,
            resolve_params: ctx.resolve_params,
            zero_unmapped: true,
        },
    )
}

fn record_csr_moe_block(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    csr: &MoeCsrBatchScratch,
    ctx: &CsrBlockContext<'_>,
    (start, rows): (usize, usize),
) -> Result<()> {
    let model = env.model;
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let hidden = ctx.moe.hidden_size;
    let inter = ctx.moe.moe_intermediate_size;
    let top_k = ctx.moe.top_k;
    let stride = scratch.router_tok_stride_elements.max(top_k);
    let idx_buf = scratch
        .indices_tokens
        .first()
        .ok_or_else(|| Error::Compute("missing indices buffer for CSR MoE".to_owned()))?;
    let w_buf = scratch
        .weights_tokens
        .first()
        .ok_or_else(|| Error::Compute("missing router weights buffer for CSR MoE".to_owned()))?;
    let exp_out_buf = scratch
        .expert_out_tokens
        .first()
        .ok_or_else(|| Error::Compute("missing expert_out buffer for CSR MoE".to_owned()))?;
    let mlp_out_buf = scratch
        .mlp_out_tokens
        .first()
        .ok_or_else(|| Error::Compute("missing mlp_out buffer for CSR MoE".to_owned()))?;

    let m_in_slice = BindingSlice::elements(&scratch.m_in_batch_buf, start * hidden, rows * hidden)
        .map_err(map)?;
    let h_slice =
        BindingSlice::elements(&scratch.h_batch_buf, start * hidden, rows * hidden).map_err(map)?;
    let idx_slice = BindingSlice::elements(idx_buf, start * stride, rows * stride).map_err(map)?;
    let w_slice = BindingSlice::elements(w_buf, start * stride, rows * stride).map_err(map)?;
    let shared_slice =
        BindingSlice::elements(mlp_out_buf, start * hidden, rows * hidden).map_err(map)?;
    let inter_elems = rows.saturating_mul(top_k).saturating_mul(inter);
    let act_slice = BindingSlice::elements(&csr.routed_act, 0, inter_elems).map_err(map)?;
    let exp_out_slice = BindingSlice::elements(
        exp_out_buf,
        0,
        rows.saturating_mul(top_k).saturating_mul(hidden),
    )
    .map_err(map)?;

    let block_max_tiles = max_csr_active_tiles(rows, top_k, ctx.moe.num_experts)
        .min(csr.max_active_tiles)
        .max(1);
    let dims = MoeCsrBlockDims {
        num_tokens: dim_u32(rows)?,
        hidden_dim: dim_u32(hidden)?,
        inter_dim: dim_u32(inter)?,
        top_k: dim_u32(top_k)?,
        num_experts: dim_u32(ctx.moe.num_experts)?,
        router_tok_stride: dim_u32(stride)?,
        max_active_tiles: dim_u32(block_max_tiles)?,
    };
    let build = MoeCsrBuildBindings {
        selected_indices: &idx_slice,
        bucket_offsets: &csr.bucket_offsets,
        token_slot_indices: &csr.token_slots,
        active_tiles: &csr.active_tiles,
        indirect_args: &csr.indirect_args,
    };

    // 1. Compacted non-empty M-tile bucket build + indirect fused Gate+Up+SwiGLU + indirect Down
    //    (0 empty workgroups, 0 host readback stalls).
    if let (Some(sp), Some(fused_k)) = (
        ctx.slot_pool.filter(|p| p.slot_stride_words > 0),
        ctx.fused_swiglu_kernel,
    ) {
        record_moe_csr_build_buckets(cmd, ctx.build_kernel, &build, &dims.build_params())?;
        record_moe_csr_slot_pool_indirect(
            cmd,
            (fused_k, ctx.qmm_kernel, ctx.filter_chunk_kernel),
            &dims,
            sp,
            (
                ctx.resolve_params.layer_idx,
                ctx.resolve_params.lut_stride,
                ctx.resolve_params.slots_per_chunk,
                ctx.chunk_mask,
            ),
            &build,
            (
                &m_in_slice,
                &act_slice,
                &exp_out_slice,
                &env.gpu.expert_to_slot_buf,
            ),
        )?;
    } else if let (None, Some(fused_k), Some(mw)) =
        (ctx.slot_pool, ctx.fused_swiglu_kernel, ctx.moe_weights)
        && let (
            QuantScaleBiasBuffers::PackedBf16x2(g_sb),
            QuantScaleBiasBuffers::PackedBf16x2(u_sb),
            QuantScaleBiasBuffers::PackedBf16x2(d_sb),
        ) = (
            &mw.experts_gate.scale_bias,
            &mw.experts_up.scale_bias,
            &mw.experts_down.scale_bias,
        )
    {
        record_moe_csr_flat_packed_indirect(
            cmd,
            &MoeCsrIndirectKernels {
                build_buckets: ctx.build_kernel,
                fused_swiglu: fused_k,
                down_qmm: ctx.qmm_kernel,
            },
            &dims,
            &build,
            &MoeCsrFlatPackedWeights {
                gate_w_q: mw.experts_gate.w_q.as_ref(),
                gate_packed_sb: g_sb.as_ref(),
                up_w_q: mw.experts_up.w_q.as_ref(),
                up_packed_sb: u_sb.as_ref(),
                down_w_q: mw.experts_down.w_q.as_ref(),
                down_packed_sb: d_sb.as_ref(),
            },
            (&m_in_slice, &act_slice, &exp_out_slice),
        )?;
    } else {
        record_csr_unpacked_routed_indirect(
            cmd,
            env,
            csr,
            ctx,
            &dims,
            &build,
            (&m_in_slice, &act_slice, &exp_out_slice, inter_elems),
        )?;
    }

    // Optional sigmoid shared-expert gate logits `[rows, 1] = m_in[rows, hidden] @ shared_gate^T`.
    let has_shared_gate = ctx.has_shared
        && ctx
            .moe_weights
            .is_some_and(|mw| mw.shared_expert_gate.is_some());
    if has_shared_gate
        && let Some(shared_gate_w) = ctx
            .moe_weights
            .and_then(|mw| mw.shared_expert_gate.as_ref())
    {
        let sg_slice = BindingSlice::elements(&csr.shared_gate_logits, 0, rows).map_err(map)?;
        let sg_params = GemmF32Params {
            m: dims.num_tokens,
            n: 1,
            k: dims.hidden_dim,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: 1.0,
            beta: 0.0,
        };
        cmd.dispatch_with(
            env.gpu.kernels.gemm_f32.as_ref(),
            Dispatch::xy(
                1u32.div_ceil(GEMM_F32_TILE_N),
                dims.num_tokens.div_ceil(GEMM_F32_TILE_M),
            ),
            &[&m_in_slice, shared_gate_w, &sg_slice],
            bytemuck::bytes_of(&sg_params),
        )
        .map_err(map)?;
    }
    cmd.barrier_compute().map_err(map)?;

    // 2. Single batched strided combine + shared expert + residual add + Trap T1 clip guard.
    dispatch_csr_combine_residual(
        cmd,
        env,
        csr,
        ctx.combine_kernel,
        (&exp_out_slice, &w_slice, &shared_slice, &h_slice),
        (rows, hidden, top_k, stride),
        (ctx.has_shared, has_shared_gate),
    )?;

    MOE_CSR_BLOCKS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Attempts full compacted indirect GPU CSR-bucketed MoE prefill for all `env.m_len` tokens
/// across flat stacked `MoeWeights` and single-/multi-chunk `SlotPool` layouts (`0` empty
/// workgroups, `0` host sync stalls; `L188.D`, `L192.A`).
pub(super) fn try_execute_csr_moe_chunk(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    (idx, moe, moe_weights_opt): (LayerIdx, &MoeBlock, Option<&MoeWeights>),
    resolve_params: &RouterResolveParams,
) -> Result<bool> {
    let scoped_slices = ScopedSlotWindowSlices::new(state, idx);
    let mut chunk_bindings = ScopedSlotWindowSlices::empty_bindings(env.gpu);
    let slot_pool = scoped_slices.resolve_binding(state, env.gpu, idx, &mut chunk_bindings);
    let resolved_mw = match moe_weights_opt {
        Some(mw) => Some(mw),
        None => match env.gpu.weights.layer(idx) {
            Ok(lw) => match &lw.mlp {
                flm_model::model::graph_weights::MlpWeights::Moe(mw) => Some(&**mw),
                flm_model::model::graph_weights::MlpWeights::Dense(_) => None,
            },
            Err(err) => {
                tracing::debug!(error = %err, "CSR MoE layer weights lookup skipped");
                None
            }
        },
    };
    let Some((group_size, packed_sb, expert_cap)) =
        check_csr_moe_eligibility(env, scratch, moe, resolved_mw, slot_pool)
    else {
        return Ok(false);
    };
    let Some(csr) = scratch.moe_csr_batch.as_ref() else {
        return Ok(false);
    };
    let has_shared = moe.shared_gate_proj.out_features > 0;
    if has_shared && resolved_mw.is_none() {
        return Ok(false);
    }

    let min_align = env.model.context.caps().min_storage_buffer_offset_alignment;
    if csr.rows < env.m_len && min_align > 0 {
        let h_step = (csr.rows * moe.hidden_size * MOE_CSR_BYTES_PER_F32) as u64;
        let r_step = (csr.rows * scratch.router_tok_stride_elements * size_of::<u32>()) as u64;
        if !h_step.is_multiple_of(min_align) || !r_step.is_multiple_of(min_align) {
            return Ok(false);
        }
    }

    let can_fuse_swiglu = packed_sb && slot_pool.is_none_or(|sp| sp.slot_stride_words > 0);
    let is_multi_chunk = slot_pool.is_some_and(|sp| !sp.chunks.is_empty());
    let use_metal_csr = can_use_metal_csr_moe(env.model.context.as_ref(), group_size);
    let build_kernel = compile_moe_csr_build_buckets_kernel(&env.model.context, expert_cap)?;
    let fused_swiglu_kernel = if can_fuse_swiglu {
        let compiled = if use_metal_csr {
            compile_metal_csr_swiglu_kernel(&env.model.context, group_size, slot_pool.is_some())?
        } else {
            compile_gather_qmm_csr_swiglu_kernel(
                &env.model.context,
                group_size,
                slot_pool.is_some(),
            )?
        };
        Some(compiled)
    } else {
        None
    };
    let qmm_kernel = if use_metal_csr {
        compile_metal_csr_qmm_kernel(
            &env.model.context,
            group_size,
            slot_pool.is_some(),
            packed_sb,
        )?
    } else {
        compile_gather_qmm_csr_kernel(
            &env.model.context,
            group_size,
            slot_pool.is_some(),
            packed_sb,
        )?
    };
    let filter_chunk_kernel = if is_multi_chunk {
        Some(compile_moe_csr_filter_chunk_tiles_kernel(
            &env.model.context,
        )?)
    } else {
        None
    };
    let combine_kernel = get_or_compile_csr_combine_kernel(&env.model.context)?;

    if has_shared
        && let Some(mw) = resolved_mw
        && !try_record_batched_shared_experts(cmd, env, scratch, (moe, mw))?
    {
        super::routed_window::record_token_shared_experts(cmd, env, state, idx, scratch, moe, mw)?;
    }

    flm_ops::registry::record_gpu_matmul_plan_selected(
        MatmulProjectionKind::Expert,
        env.m_len,
        if use_metal_csr {
            MatmulPlan::SimdgroupMatrix8
        } else {
            MatmulPlan::HandTiledWgsl
        },
    );

    let chunk_mask = active_layer_chunk_mask(state, idx, moe.num_experts, slot_pool);
    let ctx = CsrBlockContext {
        moe,
        moe_weights: resolved_mw,
        slot_pool,
        resolve_params,
        build_kernel: build_kernel.as_ref(),
        fused_swiglu_kernel: fused_swiglu_kernel.as_deref(),
        qmm_kernel: qmm_kernel.as_ref(),
        filter_chunk_kernel: filter_chunk_kernel.as_deref(),
        combine_kernel: combine_kernel.as_ref(),
        has_shared,
        chunk_mask,
    };

    let mut start = 0usize;
    while start < env.m_len {
        let rows = (env.m_len - start).min(csr.rows);
        record_csr_moe_block(cmd, env, scratch, csr, &ctx, (start, rows))?;
        start = start.saturating_add(rows);
    }
    Ok(true)
}

/// Fuses final weighted MoE combine + shared expert + optional sigmoid shared gate + residual add +
/// Trap T1 clip/NaN guard across all `env.m_len` streaming-wave tokens into 1 dispatch (`L188.D`).
pub(super) fn try_record_batched_combine_residual(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    moe: &MoeBlock,
    moe_weights: &MoeWeights,
) -> Result<bool> {
    let Some(csr) = scratch.moe_csr_batch.as_ref() else {
        return Ok(false);
    };
    let is_cpu = env.model.context.as_any().is::<flm_ops::CpuDevice>();
    if is_cpu
        || env.gpu.kernels.dtype != DType::F32
        || env.m_len < 2
        || env.model.residual_multiplier().is_some()
        || scratch.h_tokens.len() > 1
        || scratch.mlp_out_tokens.len() != 1
        || scratch.expert_out_tokens.len() != 1
        || scratch.weights_tokens.len() != 1
    {
        return Ok(false);
    }
    let has_shared = moe.shared_gate_proj.out_features > 0;
    let has_shared_gate = has_shared && moe_weights.shared_expert_gate.is_some();
    if has_shared_gate && env.m_len > csr.rows {
        return Ok(false);
    }
    let (Some(exp_out_buf), Some(w_buf), Some(mlp_out_buf)) = (
        scratch.expert_out_tokens.first(),
        scratch.weights_tokens.first(),
        scratch.mlp_out_tokens.first(),
    ) else {
        return Ok(false);
    };
    let map = |e: gpu_compute::DeviceError| map_compute_error(env.model, &e);
    let hidden = moe.hidden_size;
    let top_k = moe.top_k;
    let stride = scratch.router_tok_stride_elements.max(top_k);
    let m_u32 = dim_u32(env.m_len)?;
    let hidden_u32 = dim_u32(hidden)?;

    let combine_kernel = get_or_compile_csr_combine_kernel(&env.model.context)?;
    let h_slice =
        BindingSlice::elements(&scratch.h_batch_buf, 0, env.m_len * hidden).map_err(map)?;
    let exp_slice =
        BindingSlice::elements(exp_out_buf, 0, env.m_len * top_k * hidden).map_err(map)?;
    let w_slice = BindingSlice::elements(w_buf, 0, env.m_len * stride).map_err(map)?;
    let shared_slice = BindingSlice::elements(mlp_out_buf, 0, env.m_len * hidden).map_err(map)?;

    if has_shared_gate && let Some(shared_gate_w) = moe_weights.shared_expert_gate.as_ref() {
        let m_in_slice =
            BindingSlice::elements(&scratch.m_in_batch_buf, 0, env.m_len * hidden).map_err(map)?;
        let sg_slice =
            BindingSlice::elements(&csr.shared_gate_logits, 0, env.m_len).map_err(map)?;
        let sg_params = GemmF32Params {
            m: m_u32,
            n: 1,
            k: hidden_u32,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: 1.0,
            beta: 0.0,
        };
        cmd.dispatch_with(
            env.gpu.kernels.gemm_f32.as_ref(),
            Dispatch::xy(
                1u32.div_ceil(GEMM_F32_TILE_N),
                m_u32.div_ceil(GEMM_F32_TILE_M),
            ),
            &[&m_in_slice, shared_gate_w, &sg_slice],
            bytemuck::bytes_of(&sg_params),
        )
        .map_err(map)?;
        cmd.barrier_compute().map_err(map)?;
    }

    dispatch_csr_combine_residual(
        cmd,
        env,
        csr,
        combine_kernel.as_ref(),
        (&exp_slice, &w_slice, &shared_slice, &h_slice),
        (env.m_len, hidden, top_k, stride),
        (has_shared, has_shared_gate),
    )?;
    Ok(true)
}

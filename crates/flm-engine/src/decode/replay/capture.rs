//! Decode replay capture and zero-graph-walk execution across Vulkan and native `wgpu`
//! (`L172.A.1`, `L196.A`).

use std::{
    any::Any,
    collections::{HashMap, HashSet},
    sync::{Arc, Weak, atomic::Ordering},
};

use flm_common::{Error, LayerIdx, MlpKind, Result};
use flm_model::model::{
    Model, graph_weights::Gemma4DecodePleSessionScratch, record::RoutingHistorySink,
};
use flm_ops::kernels::{kv_precision::ID_KV_CACHE_WRITE_F32, sampling::RouterResolveParams};
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
use gpu_compute::Submission;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use gpu_compute::vulkan::{
    Context, Stage as VkStage, command::SecondaryCommandList, trace::TraceEvent,
};
use gpu_compute::{
    BackendKind, Binding as _, CommandStream, ComputeDevice, Dispatch, KernelId,
    Stage as PortableStage, TypedBuffer,
};

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use super::kernels::{convert_vk_dispatch, downcast_cmd};
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
use super::wgpu_replay::{
    WgpuBufferTableInputs, WgpuCaptureDevice, WgpuCapturedStep, WgpuReplayBuilder,
    populate_wgpu_buffer_table,
};
use super::{
    DecodeReplayCache, DecodeTokenParams, InvalidationReason, LAST_STEP_RECORDED_DISPATCHES,
    ModelReplayDigest, SlotLayout, effective_adapter_digest_fast,
    indirect::{DsaCopyCandidate, IndirectCaptureCtx, ReplayAuxScratch, resolve_replay_step_seed},
    kernels::{
        FastKernelKind, KArc, OwnedTraceEvent, RecordDispatchState, ReplaySink, TokenIdRebind,
        TracedBinding, TracedDispatch, U32_BYTES, emit_scatter, err_invalid,
        record_traced_dispatch,
    },
    key::{
        FastDecodeKey, FastReplayGraphKey, collect_layer_keepalive, graph_key,
        hash_execution_policy, kv_decode_position,
    },
    record_submissions_for_step,
};
pub(super) use super::{
    kernels::vk_err,
    key::{ReplayKvCaps, eligible},
};
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
use crate::decode::helpers::mark_cmd_stream_idle;
use crate::{
    decode::helpers::{forward_params, map_compute_error},
    gpu_decode_state::GpuDecodeState,
    state::SessionState,
    state_machine::{
        DecodeStateMachine, DecodeStep, machine::record_gpu_embed_gather,
        record::ScopedSlotWindowSlices, routing_history::record_routed_topk_history_copy,
    },
};

const DEFAULT_STEP_SEED_BASE: u64 = 0x5EED_0089;
const STEP_STATE_WORDS: usize = 72;
const STEP_STATE_BYTES: u64 = 288;
const POS_SLICE_BYTE_OFFSET_USIZE: usize = 256;
const POS_SLICE_BYTE_OFFSET: u64 = 256;
const POS_SLICE_BYTE_LEN: u64 = 16;
const MOE_LORA_WG_SIZE: u32 = 64;
const NAME_MOE_LORA_DOWN: &str = "moe_lora_gather_down";
const NAME_MOE_LORA_UP_ADD: &str = "moe_lora_gather_up_add";
const ENTRY_MOE_LORA_DOWN: &str = "moe_lora_gather_down_kernel";
const ENTRY_MOE_LORA_UP_ADD: &str = "moe_lora_gather_up_add_kernel";
const MAX_REPLAY_CACHE_ENTRIES: usize = 16;
const MAX_NEGATIVE_REPLAY_KEYS: usize = 64;

fn compile_moe_lora_replay_kernel(dev: &dyn ComputeDevice, is_up_add: bool) -> Result<KArc> {
    let tpl = flm_ops::shader::moe_expert_lora::Params::builder()
        .scalar(flm_ops::shader::moe_expert_lora::Scalar::F32)
        .workgroup_size(MOE_LORA_WG_SIZE)
        .is_up_add(is_up_add)
        .build()
        .template();
    let (id, ep) = if is_up_add {
        (KernelId::new(NAME_MOE_LORA_UP_ADD), ENTRY_MOE_LORA_UP_ADD)
    } else {
        (KernelId::new(NAME_MOE_LORA_DOWN), ENTRY_MOE_LORA_DOWN)
    };
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(dev, id, ep, Some(&tpl), None);
    dev.compile(&spec).map_err(vk_err)
}

#[derive(Debug, Default)]
pub(super) struct CacheState {
    pub(super) entries: HashMap<FastReplayGraphKey, Arc<ReplayEntry>>,
    pub(super) negative_keys: HashSet<FastReplayGraphKey>,
    pub(super) active: Option<FastReplayGraphKey>,
    pub(super) per_gpu_state: HashMap<usize, (FastDecodeKey, ReplayKvCaps)>,
    pub(super) stats: [usize; 4],
}

/// Optional standalone GPU completion handle awaited before `DecodeStateMachine::wait_token_sync`.
pub(super) enum PendingReplayWait {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    None,
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    Submission(Box<dyn Submission>),
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    Stream(Box<CommandStream>),
}

impl PendingReplayWait {
    #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
    pub(super) fn wait(self, _model: &Model) -> Result<()> {
        match self {
            Self::None => Ok(()),
        }
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    pub(super) fn wait(self, model: &Model) -> Result<()> {
        match self {
            #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
            Self::None => Ok(()),
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            Self::Submission(mut sub) => crate::decode::stage_profile::timed(
                crate::decode::stage_profile::DecodeStage::AwaitTokenReadback,
                || sub.wait().map_err(|err| map_compute_error(model, &err)),
            ),
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            Self::Stream(mut stream) => crate::decode::stage_profile::timed(
                crate::decode::stage_profile::DecodeStage::AwaitTokenReadback,
                || stream.wait().map_err(|err| map_compute_error(model, &err)),
            ),
        }
    }
}

pub(super) enum ReplayStepOutcome {
    Fallback,
    Submitted {
        entry: Option<Arc<ReplayEntry>>,
        pending_wait: PendingReplayWait,
    },
}

fn evict_entries_for_gpu_ptr(state: &mut CacheState, gpu_ptr: usize) {
    state.entries.retain(|_key, entry| entry.gpu_ptr != gpu_ptr);
    if let Some(active_key) = state.active
        && !state.entries.contains_key(&active_key)
    {
        state.active = None;
    }
}

pub(super) fn evict_for_gpu_ptr(state: &mut CacheState, gpu_ptr: usize) {
    evict_entries_for_gpu_ptr(state, gpu_ptr);
    state.per_gpu_state.remove(&gpu_ptr);
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StepWords {
    params: DecodeTokenParams,
    align_pad: [[u32; 4]; 14],
    pos_vec: [u32; 4],
    grid_vec: [u32; 4],
}

const _: () = assert!(std::mem::offset_of!(StepWords, pos_vec) == POS_SLICE_BYTE_OFFSET_USIZE);
const _: () = assert!(size_of::<StepWords>() == STEP_STATE_WORDS * U32_BYTES);

#[derive(Debug)]
enum CapturedPlan {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    Vulkan(SecondaryCommandList),
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    Wgpu(WgpuCapturedStep),
}

impl CapturedPlan {
    const fn recorded_dispatches(&self) -> usize {
        match self {
            #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
            Self::Vulkan(sec) => sec.recorded_dispatches(),
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            Self::Wgpu(plan) => plan.recorded_dispatches(),
        }
    }
}

#[derive(Debug)]
pub(super) struct ReplayEntry {
    sbuf: TypedBuffer<u32>,
    _aux: ReplayAuxScratch,
    plan: CapturedPlan,
    _fast_kernels: Vec<KArc>,
    gpu_ptr: usize,
    gpu_weak: Weak<GpuDecodeState>,
    slot_pool_weak: Option<Weak<dyn flm_stream::SlotPool>>,
    layer_weaks: Vec<Weak<dyn Any + Send + Sync>>,
    _ctx: Arc<dyn ComputeDevice>,
}

impl ReplayEntry {
    fn is_live(&self) -> bool {
        self.gpu_weak.strong_count() > 0
            && self
                .slot_pool_weak
                .as_ref()
                .is_none_or(|w| w.strong_count() > 0)
            && self.layer_weaks.iter().all(|w| w.strong_count() > 0)
    }
}

fn record_resident_streaming_forward(
    model: &Model,
    state: &SessionState,
    gpu: &GpuDecodeState,
    cmd: &mut CommandStream,
) -> Result<()> {
    let mut fp = forward_params(gpu, &state.model_state, model.hidden_clip, None, None);
    fp.out_token_id = None;
    for l in 0..model.layers.len() {
        let layer_idx = LayerIdx::new(l);
        let plan = model
            .plans
            .get(l)
            .ok_or_else(|| Error::InvalidShape(format!("Missing plan for layer {l}")))?;
        match plan.mlp {
            MlpKind::Dense => model.record_layer_dense(cmd, &fp, layer_idx)?,
            MlpKind::Moe => {
                model.record_layer_router(
                    cmd,
                    &fp,
                    layer_idx,
                    &gpu.router.indices,
                    &gpu.router.weights,
                )?;
                record_routed_topk_history_copy(model, cmd, gpu, layer_idx)?;
                if let Some(residency) = state.residency() {
                    cmd.barrier_compute().map_err(vk_err)?;
                    let top_k = u32::try_from(model.config.num_experts_per_tok).map_err(vk_err)?;
                    let lut_stride =
                        u32::try_from(residency.device_lut().stride()).map_err(vk_err)?;
                    let spc = match state.slot_pool() {
                        Some(p) => u32::try_from(p.slots_per_chunk()).map_err(vk_err)?,
                        None => 0,
                    };
                    let layer_u32 = u32::try_from(l).map_err(vk_err)?;
                    let rp = RouterResolveParams {
                        layer_idx: layer_u32,
                        top_k,
                        lut_stride,
                        slots_per_chunk: spc,
                    };
                    let r_binds: [&dyn gpu_compute::Binding; 5] = [
                        &gpu.router.indices,
                        &gpu.expert_to_slot_buf,
                        &gpu.router_slots_buf,
                        &gpu.router_masks_buf,
                        &gpu.router.weights,
                    ];
                    cmd.dispatch_with(
                        gpu.router_resolve_kernel.as_ref(),
                        Dispatch::linear(1),
                        &r_binds,
                        bytemuck::bytes_of(&rp),
                    )
                    .map_err(vk_err)?;
                    cmd.barrier_compute().map_err(vk_err)?;
                }
                let scoped = ScopedSlotWindowSlices::new(state, layer_idx);
                let mut chunks = ScopedSlotWindowSlices::empty_bindings(gpu);
                let sp_bind = scoped.resolve_binding(state, gpu, layer_idx, &mut chunks);
                let idx_bind: &dyn gpu_compute::Binding = if sp_bind.is_some() {
                    &gpu.router_slots_buf
                } else {
                    &gpu.router.indices
                };
                let fp_fin =
                    forward_params(gpu, &state.model_state, model.hidden_clip, sp_bind, None);
                model.record_layer_moe_finish_with_expert_indices(
                    cmd,
                    &fp_fin,
                    layer_idx,
                    (idx_bind, &gpu.router.indices),
                    &gpu.router.weights,
                )?;
            }
        }
    }
    model.record_head(cmd, &fp)
}

fn record_decode_graph_into_active_stream(
    sm: &mut DecodeStateMachine<'_>,
    gpu: &GpuDecodeState,
) -> Result<()> {
    {
        let cmd = sm.cmd_stream.as_mut().ok_or_else(err_invalid)?;
        record_gpu_embed_gather(sm.model, gpu, cmd)?;
        if sm.state.is_streaming_active() {
            record_resident_streaming_forward(sm.model, sm.state, gpu, cmd)?;
        } else {
            let mut fp =
                forward_params(gpu, &sm.state.model_state, sm.model.hidden_clip, None, None);
            fp.out_token_id = None;
            let sink = RoutingHistorySink {
                buffer: &gpu.moe_topk_idx,
                row_stride: sm.model.config.num_experts_per_tok,
            };
            sm.model
                .record_forward_with_routing_history(cmd, &fp, sink)?;
        }
    }
    sm.record_inline_gpu_sampling(gpu)?;
    let cmd = sm.cmd_stream.as_mut().ok_or_else(err_invalid)?;
    if gpu.prerouter.is_some() {
        let words = gpu.moe_topk_idx.len().min(gpu.prev_token_topk_idx.len());
        if words > 0 {
            let bytes = u64::try_from(words * U32_BYTES).map_err(vk_err)?;
            cmd.barrier(PortableStage::Compute, PortableStage::Transfer)
                .map_err(vk_err)?;
            cmd.copy_buffer(&gpu.moe_topk_idx, &gpu.prev_token_topk_idx, bytes)
                .map_err(vk_err)?;
        }
    }
    Ok(())
}

fn resolve_ple_scratch_for_device(
    model: &Model,
    gpu: &GpuDecodeState,
    dev_arc: &Arc<dyn ComputeDevice>,
) -> Result<Option<Arc<Gemma4DecodePleSessionScratch>>> {
    if let (Some(ext), Some(gw)) = (&model.gemma4_ext, gpu.weights.gemma4())
        && ext.per_layer_embed.is_some()
        && let Some(ref ple_w) = gw.ple
    {
        Ok(Some(ple_w.decode_scratch_for_arena(
            dev_arc,
            gpu.arena.device_buffer(),
            model.config.hidden_size,
        )?))
    } else {
        Ok(None)
    }
}

fn tok_rebind_for_scratch(
    gpu: &GpuDecodeState,
    ps: &Gemma4DecodePleSessionScratch,
) -> TokenIdRebind {
    let src = (
        ps.token_id_buf.buffer().handle().0,
        ps.token_id_buf.offset_bytes(),
    );
    let dst = TracedBinding::storage(
        gpu.in_token_id_buf.buffer().handle().0,
        gpu.in_token_id_buf.offset_bytes(),
        gpu.in_token_id_buf.size_bytes(),
    );
    (src, dst)
}

struct RewriteContext<'a> {
    gpu: &'a GpuDecodeState,
    ind_ctx: &'a mut IndirectCaptureCtx,
    sbuf: &'a TypedBuffer<u32>,
    tok_rebind: Option<TokenIdRebind>,
}

/// Rewrites `events` into `sink`, turning position/kv_len/seed/token-dependent ops into indirect
/// dispatches backed by `sbuf`, or returning `Ok(None)` on graceful bailout.
fn encode_traced_events(
    sink: &mut dyn ReplaySink,
    rctx: &mut RewriteContext<'_>,
    events: &[OwnedTraceEvent],
) -> Result<Option<Vec<KArc>>> {
    let dev = rctx.gpu.kernels.device.as_ref();
    let s_handle = rctx.sbuf.buffer().handle().0;
    let s_off = rctx.sbuf.offset_bytes();
    let step_b = TracedBinding::storage(s_handle, s_off, STEP_STATE_BYTES);
    let pos_b = TracedBinding::storage(s_handle, s_off + POS_SLICE_BYTE_OFFSET, POS_SLICE_BYTE_LEN);
    let arena_handle = rctx.gpu.arena.buffer().handle().0;
    let mut fast_cache: HashMap<FastKernelKind, KArc> = HashMap::new();
    let mut lora_kernels: [Option<KArc>; 2] = [None, None];

    for ev in events {
        match ev {
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            OwnedTraceEvent::Unsupported => return Ok(None),
            OwnedTraceEvent::ComputeBarrier => sink.barrier_compute()?,
            &OwnedTraceEvent::BufferCopy {
                src_handle,
                src_offset_bytes,
                dst_handle,
                dst_offset_bytes,
                size_bytes,
            } if size_bytes > 0 => {
                let cand = DsaCopyCandidate {
                    arena_handle,
                    src_handle,
                    src_offset_bytes,
                    dst_handle,
                    size_bytes,
                };
                if rctx.ind_ctx.try_emit_dsa_key_scatter(
                    sink,
                    &rctx.gpu.kernels.scatter_rows,
                    pos_b,
                    cand,
                )? {
                    sink.barrier_compute()?;
                } else {
                    let s = TracedBinding::storage(src_handle, src_offset_bytes, size_bytes);
                    let d = TracedBinding::storage(dst_handle, dst_offset_bytes, size_bytes);
                    sink.copy_buffer_with_barriers(s, d, size_bytes)?;
                }
            }
            OwnedTraceEvent::BufferCopy { .. } => {}
            OwnedTraceEvent::Dispatch {
                kernel_name,
                bindings,
                push_constants,
                ..
            } if kernel_name == ID_KV_CACHE_WRITE_F32.as_str()
                && bindings.get(2).is_some_and(|dst| {
                    rctx.ind_ctx.kv_cache_handles.contains(&dst.buffer_handle)
                }) =>
            {
                let ring_k = rctx.ind_ctx.scatter_rows_ring_kernel(rctx.gpu)?;
                emit_scatter(sink, &ring_k, pos_b, bindings, push_constants)?;
            }
            OwnedTraceEvent::Dispatch {
                kernel_name,
                grid,
                bindings,
                push_constants,
                ..
            } if kernel_name == NAME_MOE_LORA_DOWN || kernel_name == NAME_MOE_LORA_UP_ADD => {
                let is_up_add = kernel_name == NAME_MOE_LORA_UP_ADD;
                let [ref mut down_slot, ref mut up_slot] = lora_kernels;
                let slot = if is_up_add { up_slot } else { down_slot };
                let k_arc = if let Some(existing) = slot {
                    Arc::clone(existing)
                } else {
                    let compiled = compile_moe_lora_replay_kernel(dev, is_up_add)?;
                    *slot = Some(Arc::clone(&compiled));
                    compiled
                };
                let [gx, gy, gz] = *grid;
                sink.dispatch(&k_arc, Dispatch::new(gx, gy, gz), bindings, push_constants)?;
            }
            OwnedTraceEvent::Dispatch {
                kernel_name,
                pipeline_id,
                grid,
                bindings,
                push_constants,
            } => {
                let td = TracedDispatch {
                    kernel_name: kernel_name.as_str(),
                    pipeline_id: *pipeline_id,
                    grid: *grid,
                    bindings,
                    push_constants,
                };
                let mut st = RecordDispatchState {
                    sink,
                    fast_cache: &mut fast_cache,
                    ind_ctx: rctx.ind_ctx,
                    step_b,
                    tok_rebind: rctx.tok_rebind,
                };
                if !record_traced_dispatch(&mut st, rctx.gpu, &td)? {
                    return Ok(None);
                }
            }
        }
    }
    if sink.recorded_dispatches() == 0 {
        return Ok(None);
    }
    let mut kept: Vec<KArc> = fast_cache.into_values().collect();
    kept.extend(lora_kernels.into_iter().flatten());
    Ok(Some(kept))
}

fn assemble_entry(
    sm: &DecodeStateMachine<'_>,
    gpu: &Arc<GpuDecodeState>,
    sbuf: TypedBuffer<u32>,
    plan: CapturedPlan,
    tail: (
        IndirectCaptureCtx,
        Vec<KArc>,
        Option<Arc<Gemma4DecodePleSessionScratch>>,
    ),
) -> ReplayEntry {
    let (ind_ctx, mut kept_kernels, ple_scratch_opt) = tail;
    let (aux, ind_kernels, dsa_weaks) = ind_ctx.into_parts();
    kept_kernels.extend(ind_kernels);
    let mut layer_weaks = collect_layer_keepalive(sm.state);
    layer_weaks.extend(dsa_weaks);
    if let Some(ps) = ple_scratch_opt {
        let keep_any: Arc<dyn Any + Send + Sync> = ps;
        layer_weaks.push(Arc::downgrade(&keep_any));
    }
    ReplayEntry {
        sbuf,
        _aux: aux,
        plan,
        _fast_kernels: kept_kernels,
        gpu_ptr: Arc::as_ptr(gpu) as usize,
        gpu_weak: Arc::downgrade(gpu),
        slot_pool_weak: sm.state.slot_pool.as_ref().map(Arc::downgrade),
        layer_weaks,
        _ctx: Arc::clone(&sm.model.context),
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn reset_vk_stream_for_fallback(
    sm: &mut DecodeStateMachine<'_>,
    gpu: &GpuDecodeState,
) -> Result<()> {
    let cmd = sm.cmd_stream.as_mut().ok_or_else(err_invalid)?;
    downcast_cmd(cmd)?.enable_tracing(false);
    cmd.reset().map_err(vk_err)?;
    record_gpu_embed_gather(sm.model, gpu, cmd)
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn trace_vk_step(
    sm: &mut DecodeStateMachine<'_>,
    gpu: &GpuDecodeState,
) -> Result<Vec<OwnedTraceEvent>> {
    {
        let cmd = sm.cmd_stream.as_mut().ok_or_else(err_invalid)?;
        cmd.reset().map_err(vk_err)?;
        downcast_cmd(cmd)?.enable_tracing(true);
    }
    record_decode_graph_into_active_stream(sm, gpu)?;
    let cmd = sm.cmd_stream.as_mut().ok_or_else(err_invalid)?;
    let vc = downcast_cmd(cmd)?;
    let out = vc.take_trace().ok_or_else(err_invalid)?;
    vc.enable_tracing(false);
    Ok(out
        .events
        .into_iter()
        .map(|ev| match ev {
            TraceEvent::ComputeBarrier => OwnedTraceEvent::ComputeBarrier,
            TraceEvent::BufferCopy {
                src_handle,
                src_offset_bytes,
                dst_handle,
                dst_offset_bytes,
                size_bytes,
            } => OwnedTraceEvent::BufferCopy {
                src_handle,
                src_offset_bytes,
                dst_handle,
                dst_offset_bytes,
                size_bytes,
            },
            TraceEvent::Dispatch(d) => convert_vk_dispatch(d),
        })
        .collect())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn capture_vulkan(
    sm: &mut DecodeStateMachine<'_>,
    gpu: &Arc<GpuDecodeState>,
    splitk_active: bool,
) -> Result<(Option<ReplayEntry>, PendingReplayWait, usize)> {
    let dev = sm.model.context.as_ref();
    let cap_pos = kv_decode_position(sm.state);
    let mut ind_ctx = IndirectCaptureCtx::build(sm.model, sm.state, cap_pos, splitk_active)?;
    let ple_scratch_opt = resolve_ple_scratch_for_device(sm.model, gpu, &sm.model.context)?;
    let tok_rebind = ple_scratch_opt
        .as_deref()
        .map(|ps| tok_rebind_for_scratch(gpu, ps));
    let sbuf = TypedBuffer::<u32>::storage_host_visible(dev, STEP_STATE_WORDS).map_err(vk_err)?;
    let events = match trace_vk_step(sm, gpu) {
        Ok(ev) => ev,
        Err(err) => {
            if let Err(reset_err) = reset_vk_stream_for_fallback(sm, gpu) {
                tracing::warn!(error = %reset_err, "failed resetting stream after trace error");
            }
            return Err(err);
        }
    };
    let vk_ctx = dev
        .as_any()
        .downcast_ref::<Context>()
        .ok_or_else(err_invalid)?;
    let mut sec = SecondaryCommandList::new(vk_ctx).map_err(vk_err)?;
    let mut rctx = RewriteContext {
        gpu,
        ind_ctx: &mut ind_ctx,
        sbuf: &sbuf,
        tok_rebind,
    };
    let encoded = encode_traced_events(&mut sec, &mut rctx, &events)?;
    let traced_dispatches = submit_traced_vk_primary(sm)?;
    let Some(kept) = encoded else {
        return Ok((None, PendingReplayWait::None, traced_dispatches));
    };
    sec.end().map_err(vk_err)?;
    let entry = assemble_entry(
        sm,
        gpu,
        sbuf,
        CapturedPlan::Vulkan(sec),
        (ind_ctx, kept, ple_scratch_opt),
    );
    Ok((Some(entry), PendingReplayWait::None, traced_dispatches))
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn submit_traced_vk_primary(sm: &mut DecodeStateMachine<'_>) -> Result<usize> {
    let model = sm.model;
    let cmd = sm.cmd_stream.as_mut().ok_or_else(err_invalid)?;
    let vc = downcast_cmd(cmd)?;
    let dispatches = vc.recorded_dispatches();
    for stage in [VkStage::Compute, VkStage::Transfer] {
        vc.barrier(stage, VkStage::Host).map_err(vk_err)?;
    }
    cmd.submit_async()
        .map_err(|err| map_compute_error(model, &err))?;
    sm.submissions = 1;
    sm.current_layer = model.layers.len();
    sm.step = DecodeStep::AwaitToken;
    record_submissions_for_step(1);
    Ok(dispatches)
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn capture_wgpu(
    sm: &mut DecodeStateMachine<'_>,
    gpu: &Arc<GpuDecodeState>,
    splitk_active: bool,
) -> Result<(Option<ReplayEntry>, PendingReplayWait, usize)> {
    let dev = sm.model.context.as_ref();
    let cap_pos = kv_decode_position(sm.state);
    let mut ind_ctx = IndirectCaptureCtx::build(sm.model, sm.state, cap_pos, splitk_active)?;
    let sbuf = TypedBuffer::<u32>::storage_host_visible(dev, STEP_STATE_WORDS).map_err(vk_err)?;

    let proxy = Arc::new(WgpuCaptureDevice::new(Arc::clone(&sm.model.context)));
    let proxy_clone = Arc::clone(&proxy);
    let proxy_dyn: Arc<dyn ComputeDevice> = proxy_clone;
    let capture_cmd = CommandStream::recording(Arc::clone(&proxy_dyn)).map_err(vk_err)?;

    let mut orig_cmd = sm.cmd_stream.replace(capture_cmd).ok_or_else(err_invalid)?;
    mark_cmd_stream_idle(&mut orig_cmd);

    let record_res = record_decode_graph_into_active_stream(sm, gpu);
    let mut traced_cmd = sm.cmd_stream.replace(orig_cmd).ok_or_else(err_invalid)?;
    if let Err(err) = record_res {
        mark_cmd_stream_idle(&mut traced_cmd);
        if let Some(real_cmd) = sm.cmd_stream.as_mut()
            && let Err(reset_err) = real_cmd
                .reset()
                .map_err(vk_err)
                .and_then(|()| record_gpu_embed_gather(sm.model, gpu, real_cmd))
        {
            tracing::warn!(error = %reset_err, "failed resetting wgpu stream after trace error");
        }
        return Err(err);
    }

    let ple_scratch_opt = resolve_ple_scratch_for_device(sm.model, gpu, &proxy_dyn)?;
    let tok_rebind = ple_scratch_opt
        .as_deref()
        .map(|ps| tok_rebind_for_scratch(gpu, ps));
    let mut trace = proxy.take_trace();
    let traced_dispatches = trace.dispatch_count;

    for stage in [PortableStage::Compute, PortableStage::Transfer] {
        traced_cmd
            .barrier(stage, PortableStage::Host)
            .map_err(vk_err)?;
    }
    traced_cmd
        .submit_async()
        .map_err(|err| map_compute_error(sm.model, &err))?;
    sm.submissions = 1;
    sm.current_layer = sm.model.layers.len();
    sm.step = DecodeStep::AwaitToken;
    record_submissions_for_step(1);
    let pending = PendingReplayWait::Stream(Box::new(traced_cmd));

    populate_wgpu_buffer_table(
        &mut trace.buffers,
        &WgpuBufferTableInputs {
            context: &sm.model.context,
            state: sm.state,
            gpu,
            sbuf: &sbuf,
            aux: &ind_ctx.aux,
            ple_scratch: ple_scratch_opt.as_deref(),
            events: &trace.events,
        },
    );

    let mut builder = WgpuReplayBuilder::new(&trace.buffers, &trace.kernels);
    let mut rctx = RewriteContext {
        gpu,
        ind_ctx: &mut ind_ctx,
        sbuf: &sbuf,
        tok_rebind,
    };
    let Some(kept) = encode_traced_events(&mut builder, &mut rctx, &trace.events)? else {
        return Ok((None, pending, traced_dispatches));
    };
    let Some(wgpu_step) = builder.finish(sm.model.context.as_ref())? else {
        return Ok((None, pending, traced_dispatches));
    };
    let entry = assemble_entry(
        sm,
        gpu,
        sbuf,
        CapturedPlan::Wgpu(wgpu_step),
        (ind_ctx, kept, None),
    );
    Ok((Some(entry), pending, traced_dispatches))
}

fn capture_dispatch(
    sm: &mut DecodeStateMachine<'_>,
    gpu: &Arc<GpuDecodeState>,
    splitk_active: bool,
) -> Result<(Option<ReplayEntry>, PendingReplayWait, usize)> {
    match sm.model.context.backend_kind() {
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        BackendKind::Vulkan => capture_vulkan(sm, gpu, splitk_active),
        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        BackendKind::Wgpu => capture_wgpu(sm, gpu, splitk_active),
        #[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
        BackendKind::Vulkan => Err(err_invalid()),
        #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
        BackendKind::Wgpu => Err(err_invalid()),
    }
}

fn submit(
    e: &ReplayEntry,
    sm: &mut DecodeStateMachine<'_>,
    tp: &DecodeTokenParams,
) -> Result<([usize; 2], PendingReplayWait)> {
    let sec_d = e.plan.recorded_dispatches();
    if sec_d == 0 {
        return Err(err_invalid());
    }
    let [gx, gy, gz] = [tp.indirect_grid_x, tp.indirect_grid_y, tp.indirect_grid_z];
    let sw = StepWords {
        params: *tp,
        align_pad: [[0; 4]; 14],
        pos_vec: [tp.position; 4],
        grid_vec: [gx, gy, gz, 0],
    };
    e.sbuf.write(bytemuck::cast_slice(&[sw])).map_err(vk_err)?;

    let model = sm.model;
    let pending = match &e.plan {
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        CapturedPlan::Vulkan(sec) => {
            let cmd = sm.cmd_stream.as_mut().ok_or_else(err_invalid)?;
            cmd.reset().map_err(|err| map_compute_error(model, &err))?;
            let vc = downcast_cmd(cmd)?;
            vc.barrier(VkStage::Host, VkStage::Compute)
                .map_err(vk_err)?;
            vc.execute_secondary(sec).map_err(vk_err)?;
            for stage in [VkStage::Compute, VkStage::Transfer] {
                vc.barrier(stage, VkStage::Host).map_err(vk_err)?;
            }
            cmd.submit_async()
                .map_err(|err| map_compute_error(model, &err))?;
            PendingReplayWait::None
        }
        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        CapturedPlan::Wgpu(wgpu_step) => {
            if let Some(cmd) = sm.cmd_stream.as_mut() {
                mark_cmd_stream_idle(cmd);
            }
            let sub = wgpu_step.execute_captured_ops(model.context.as_ref())?;
            PendingReplayWait::Submission(sub)
        }
    };
    sm.submissions = 1;
    sm.current_layer = model.layers.len();
    sm.step = DecodeStep::AwaitToken;
    record_submissions_for_step(1);
    Ok(([1, sec_d], pending))
}

pub(super) fn step_locked(
    cache: &mut DecodeReplayCache,
    sm: &mut DecodeStateMachine<'_>,
    gpu: &Arc<GpuDecodeState>,
) -> Result<ReplayStepOutcome> {
    let new_caps = ReplayKvCaps::from_session(sm.state);
    let dk = FastDecodeKey {
        model_digest: ModelReplayDigest::for_model(sm.model),
        slot_layout: SlotLayout::from_slot_pool(sm.state.slot_pool.as_ref()),
        adapter_digest: effective_adapter_digest_fast(sm.model),
        policy_digest: hash_execution_policy(sm.state.execution_policy()),
    };
    let gpu_ptr = Arc::as_ptr(gpu) as usize;
    let mut invalidated_slot_layout = false;
    if let Some((prev_dk, prev_caps)) = cache.vk.per_gpu_state.get(&gpu_ptr).copied() {
        let mut reason = None;
        if new_caps.grew_from(prev_caps) {
            evict_entries_for_gpu_ptr(&mut cache.vk, gpu_ptr);
            cache.last_invalidation = Some(InvalidationReason::CapacityGrowth);
            super::record_decode_replay_invalidation();
        }
        if prev_dk.model_digest == dk.model_digest {
            if prev_dk.adapter_digest != dk.adapter_digest {
                reason = Some(InvalidationReason::AdapterSwitch);
            } else if prev_dk.policy_digest != dk.policy_digest {
                reason = Some(InvalidationReason::PolicyChange);
            } else if prev_dk.slot_layout != dk.slot_layout {
                reason = Some(InvalidationReason::SlotLayoutChange);
                invalidated_slot_layout = true;
            }
        }
        if let Some(inv_reason) = reason {
            tracing::info!(
                ?inv_reason,
                gpu_ptr,
                "Evicting DecodeReplayCache entries for gpu_ptr"
            );
            evict_entries_for_gpu_ptr(&mut cache.vk, gpu_ptr);
            cache.last_invalidation = Some(inv_reason);
            super::record_decode_replay_invalidation();
        }
    }

    let gk = graph_key(sm, gpu, dk, new_caps)?;
    cache.vk.entries.retain(|_, entry| entry.is_live());
    if !invalidated_slot_layout {
        let before_len = cache.vk.entries.len();
        cache.vk.entries.retain(|key, _| {
            key.decode_key.model_digest != dk.model_digest
                || key.decode_key.slot_layout == dk.slot_layout
        });
        if cache.vk.entries.len() < before_len {
            cache.vk.per_gpu_state.retain(|_, (prev_dk, _)| {
                prev_dk.model_digest != dk.model_digest || prev_dk.slot_layout == dk.slot_layout
            });
            if let Some(active_key) = cache.vk.active
                && !cache.vk.entries.contains_key(&active_key)
            {
                cache.vk.active = None;
            }
            cache.vk.negative_keys.retain(|key| {
                key.decode_key.model_digest != dk.model_digest
                    || key.decode_key.slot_layout == dk.slot_layout
            });
            tracing::info!(
                model_digest = dk.model_digest.0,
                "Evicting DecodeReplayCache entries after SlotLayoutChange"
            );
            cache.last_invalidation = Some(InvalidationReason::SlotLayoutChange);
            super::record_decode_replay_invalidation();
        }
    }
    let st = &mut cache.vk;
    if st.negative_keys.contains(&gk) {
        return Ok(ReplayStepOutcome::Fallback);
    }

    let kv_pos_u32 = u32::try_from(kv_decode_position(sm.state)).map_err(vk_err)?;
    let step_u32 = u32::try_from(sm.state.step).map_err(vk_err)?;
    let seed = resolve_replay_step_seed(gpu, sm.state, step_u32, DEFAULT_STEP_SEED_BASE)?;
    let kv_len_u32 = kv_pos_u32.saturating_add(1);
    let mut tp = DecodeTokenParams::new(kv_pos_u32, kv_len_u32, sm.token.get(), seed);
    if gk.splitk_bucket > 0 {
        let active_splits = flm_ops::kernels::mla::mla_splitk_num_splits(kv_len_u32 as usize);
        tp.indirect_grid_x = u32::try_from(active_splits).map_err(vk_err)?;
    }

    if let Some(entry) = st.entries.get(&gk).cloned() {
        st.active = Some(gk);
        st.per_gpu_state
            .insert(gpu_ptr, (gk.decode_key, gk.kv_caps));
        let ([lists, sec_d], pending_wait) = submit(&entry, sm, &tp)?;
        let [m0, h0, _l, _s] = st.stats;
        st.stats = [m0, h0 + 1, lists, sec_d];
        LAST_STEP_RECORDED_DISPATCHES.store(0, Ordering::Relaxed);
        return Ok(ReplayStepOutcome::Submitted {
            entry: Some(entry),
            pending_wait,
        });
    }

    let (captured_opt, pending_wait, traced) = capture_dispatch(sm, gpu, gk.splitk_bucket > 0)?;
    let Some(entry) = captured_opt else {
        if st.negative_keys.len() >= MAX_NEGATIVE_REPLAY_KEYS {
            st.negative_keys.clear();
        }
        st.negative_keys.insert(gk);
        st.per_gpu_state
            .insert(gpu_ptr, (gk.decode_key, gk.kv_caps));
        LAST_STEP_RECORDED_DISPATCHES.store(traced, Ordering::Relaxed);
        return Ok(ReplayStepOutcome::Submitted {
            entry: None,
            pending_wait,
        });
    };
    let sec_d = entry.plan.recorded_dispatches();
    if !st.entries.contains_key(&gk)
        && st.entries.len() >= MAX_REPLAY_CACHE_ENTRIES
        && let Some(&evict_key) = st.entries.keys().next()
        && let Some(evicted) = st.entries.remove(&evict_key)
    {
        let still_present = st.entries.values().any(|e| e.gpu_ptr == evicted.gpu_ptr);
        if !still_present {
            st.per_gpu_state.remove(&evicted.gpu_ptr);
        }
    }
    let entry_arc = Arc::new(entry);
    st.active = Some(gk);
    st.per_gpu_state
        .insert(gpu_ptr, (gk.decode_key, gk.kv_caps));
    st.entries.insert(gk, Arc::clone(&entry_arc));
    let [m0, h0, _l, _s] = st.stats;
    st.stats = [m0 + 1, h0, 1, sec_d];
    LAST_STEP_RECORDED_DISPATCHES.store(sec_d, Ordering::Relaxed);
    Ok(ReplayStepOutcome::Submitted {
        entry: Some(entry_arc),
        pending_wait,
    })
}

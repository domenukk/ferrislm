//! Batched asynchronous MoE GPU dispatchers collapsing per-layer WebGPU sync barriers (`L191.C`).
//!
//! Instead of issuing 4–5 sequential `CommandStream` submissions and async readbacks per layer
//! (`router` -> `latent_D` -> `latent_U` -> `shared_expert`), this module splits each layer into:
//! - **Phase 1 (`x`-only batch)**: records all resident `x`-dependent passes (`router`, `latent_D`,
//!   and `shared_expert` `gate + up` / fused `SwiGLU + down`) into a single `CommandStream` and
//!   packs multi-output readbacks via on-device `copy_buffer_offsets` into one contiguous readback.
//! - **Phase 2 (post-routing batch)**: records `latent_U` (all active groups) together with any
//!   unfused `shared_down` pass into a second `CommandStream` and single contiguous readback.
//!
//! Single-output batches bypass the pack buffer and read directly from the producer tensor.

use std::sync::Arc;

use flm_common::{Error, Result, Shape};
use flm_ops::tensor::GpuTensor;
use gpu_compute::CommandStream;

use super::{
    StrataGpuAccel,
    dispatch::{
        SHARED_EXPERT_FUSED_DISPATCHES, SHARED_EXPERT_GATE_UP_DISPATCHES,
        accumulate_latent_u_groups, acquire_recording_stream, record_latent_d_into,
        record_latent_u_active_groups_into, record_resident_linear_into, record_shared_down_into,
        record_shared_gate_up_into, record_shared_swiglu_down_into, submit_async_and_read_f32,
    },
    upload::{
        ResidentGpuLinear, ResidentLayerLatentDuGpu, ResidentLayerSharedExpertGpu,
        usize_to_u64_saturating,
    },
};
use crate::strata::ops_hc_ple::silu_f32;

/// Maximum number of independent output tensors packed into one batched async MoE readback
/// (`router`, `latent_D`, `shared_expert`).
const MAX_BATCH_READBACKS: usize = 3;
/// Kernel dispatch count for a single linear or `latent_D` GEMV.
const SINGLE_DISPATCH_COUNT: u64 = 1;

/// Outcome of the optional `shared_expert` pass within Phase 1 (`x`-only batch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SharedExpertPhase1Outcome {
    /// Shared expert was handled on CPU or is not resident on GPU for this layer.
    NotDispatched,
    /// Fused `gate + up -> SwiGLU -> down` completed on GPU; output written to `shared_down`.
    DownReady,
    /// Unfused `gate + up` completed on GPU and `silu(gate) * up` was written to `shared_mid`;
    /// `shared_down` must be dispatched in Phase 2.
    MidReadyNeedsDown,
}

/// Which independent `x`-only GPU passes should be included in Phase 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AsyncMoePhase1Request {
    /// Include the resident router GEMV when uploaded for this layer.
    pub(crate) include_router: bool,
    /// Include the resident `shared_expert` pass when uploaded for this layer.
    pub(crate) include_shared_expert: bool,
}

/// Mutable output slices populated by [`StrataGpuAccel::try_moe_phase1_gpu_async`].
#[derive(Debug)]
pub(crate) struct AsyncMoePhase1Outputs<'a> {
    /// Router logits destination (`[n_expert]`).
    pub(crate) router_logits: &'a mut [f32],
    /// Contiguous `latent_D` destination (`[num_groups * ell]`).
    pub(crate) xl_groups: &'a mut [f32],
    /// Unfused `shared_expert` post-`SwiGLU` intermediate (`[n_ff_shared]`).
    pub(crate) shared_mid: &'a mut [f32],
    /// Fused `shared_expert` `down` projection output (`[n_embd]`).
    pub(crate) shared_down: &'a mut [f32],
}

/// Completion summary returned by [`StrataGpuAccel::try_moe_phase1_gpu_async`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AsyncMoePhase1Result {
    /// `true` if `router_logits` was evaluated on GPU.
    pub(crate) router_done: bool,
    /// `true` if `xl_groups` (`latent_D`) was evaluated on GPU.
    pub(crate) latent_d_done: bool,
    /// Status of the GPU `shared_expert` pass.
    pub(crate) shared_outcome: SharedExpertPhase1Outcome,
}

/// Inputs for [`StrataGpuAccel::try_moe_phase2_gpu_async`] (`latent_U` + optional unfused `shared_down`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct AsyncMoePhase2Inputs<'a> {
    /// Active group IDs to project through `latent_U`.
    pub(crate) active_groups: &'a [usize],
    /// Packed pooled latent vectors for each active group (`[active_groups.len() * ell]`).
    pub(crate) pooled_yl_per_active: &'a [f32],
    /// Optional post-`SwiGLU` shared intermediate when Phase 1 returned
    /// [`SharedExpertPhase1Outcome::MidReadyNeedsDown`].
    pub(crate) unfused_shared_mid: Option<&'a [f32]>,
}

/// Mutable output slices populated by [`StrataGpuAccel::try_moe_phase2_gpu_async`].
#[derive(Debug)]
pub(crate) struct AsyncMoePhase2Outputs<'a> {
    /// Accumulated routed `latent_U` output (`[n_embd]`).
    pub(crate) block_out: &'a mut [f32],
    /// Unfused `shared_expert` `down` projection output (`[n_embd]`).
    pub(crate) shared_down: &'a mut [f32],
}

/// Completion summary returned by [`StrataGpuAccel::try_moe_phase2_gpu_async`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AsyncMoePhase2Result {
    /// `true` if `block_out` was populated by GPU `latent_U` (including empty-group zero fill).
    pub(crate) latent_u_done: bool,
    /// `true` if unfused `shared_down` was evaluated on GPU into `shared_down`.
    pub(crate) shared_down_done: bool,
}

/// Element slice range inside the contiguous packed readback buffer.
#[derive(Debug, Clone, Copy)]
struct SliceSpan {
    start: usize,
    len: usize,
}

impl SliceSpan {
    fn slice<'a>(self, buf: &'a [f32], label: &'static str) -> Result<&'a [f32]> {
        let end = self.start.checked_add(self.len).ok_or_else(|| {
            Error::InvalidShape(format!("{label} packed readback range overflow"))
        })?;
        buf.get(self.start..end).ok_or_else(|| {
            Error::InvalidShape(format!("{label} packed readback slice out of bounds"))
        })
    }
}

/// Single producer tensor range scheduled for on-device packing before one async readback.
#[derive(Clone, Copy)]
struct PackedCopySlot<'a> {
    src: &'a GpuTensor,
    elem_len: usize,
    dst_offset_elems: usize,
}

/// Fixed-capacity stack plan of up to [`MAX_BATCH_READBACKS`] device-to-device pack copies.
struct PackedReadbackPlan<'a> {
    slots: [Option<PackedCopySlot<'a>>; MAX_BATCH_READBACKS],
    count: usize,
    total_elems: usize,
}

impl<'a> PackedReadbackPlan<'a> {
    const fn new() -> Self {
        Self {
            slots: [None; MAX_BATCH_READBACKS],
            count: 0,
            total_elems: 0,
        }
    }

    fn push(&mut self, src: &'a GpuTensor, elem_len: usize) -> Result<SliceSpan> {
        let slot_entry = self.slots.get_mut(self.count).ok_or_else(|| {
            Error::InvalidShape("GPU batch readback exceeded MAX_BATCH_READBACKS".to_owned())
        })?;
        let start = self.total_elems;
        let next_total = start.checked_add(elem_len).ok_or_else(|| {
            Error::InvalidShape("GPU batch readback element count overflow".to_owned())
        })?;
        *slot_entry = Some(PackedCopySlot {
            src,
            elem_len,
            dst_offset_elems: start,
        });
        self.count += 1;
        self.total_elems = next_total;
        Ok(SliceSpan {
            start,
            len: elem_len,
        })
    }

    fn record_copies(&self, stream: &mut CommandStream, packed_buf: &GpuTensor) -> Result<()> {
        for slot in self.slots.iter().take(self.count).flatten() {
            let dst_off_bytes = checked_f32_bytes_u64(slot.dst_offset_elems)?;
            let copy_bytes = checked_f32_bytes_u64(slot.elem_len)?;
            stream
                .copy_buffer_offsets(slot.src, 0, packed_buf, dst_off_bytes, copy_bytes)
                .map_err(|err| {
                    Error::Compute(format!("GPU batch readback pack copy failed: {err}"))
                })?;
        }
        Ok(())
    }
}

struct Phase1Targets<'a> {
    router: Option<&'a ResidentGpuLinear>,
    du: Option<&'a ResidentLayerLatentDuGpu>,
    shared: Option<&'a ResidentLayerSharedExpertGpu>,
}

impl Phase1Targets<'_> {
    fn active_count(&self) -> usize {
        usize::from(self.router.is_some())
            + usize::from(self.du.is_some())
            + usize::from(self.shared.is_some())
    }
}

#[derive(Debug, Clone, Copy)]
struct Phase1ValidatedDims {
    d_total: usize,
    shared_gu_total: usize,
}

struct Phase1RecordedBatch {
    stream: CommandStream,
    dispatches: u64,
    shared_outcome: SharedExpertPhase1Outcome,
}

struct UnfusedSharedDownTask<'a> {
    sh: &'a ResidentLayerSharedExpertGpu,
    mid: &'a [f32],
}

fn checked_f32_bytes_u64(elems: usize) -> Result<u64> {
    let bytes = elems.checked_mul(size_of::<f32>()).ok_or_else(|| {
        Error::InvalidShape("GPU batch readback byte size overflows usize".to_owned())
    })?;
    u64::try_from(bytes).map_err(|err| {
        Error::InvalidShape(format!("GPU batch readback byte size overflows u64: {err}"))
    })
}

fn acquire_packed_readback_buf(accel: &StrataGpuAccel, min_elems: usize) -> Result<GpuTensor> {
    let existing = {
        let guard = match accel.packed_readback.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let found = guard.as_ref().filter(|b| b.numel() >= min_elems).cloned();
        drop(guard);
        found
    };
    if let Some(buf) = existing {
        return Ok(buf);
    }
    let fresh = GpuTensor::alloc_f32(Arc::clone(&accel.device), Shape::from([min_elems]))?;
    let mut guard = match accel.packed_readback.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let needs_replace = guard
        .as_ref()
        .is_none_or(|existing_buf| existing_buf.numel() < min_elems);
    if needs_replace {
        *guard = Some(fresh.clone());
    }
    let chosen = match guard.as_ref() {
        Some(buf) => buf.clone(),
        None => fresh,
    };
    drop(guard);
    Ok(chosen)
}

fn take_host_readback_vec(accel: &StrataGpuAccel, min_len: usize) -> Vec<f32> {
    let mut vec = {
        let mut guard = match accel.host_scratch.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let taken = core::mem::take(&mut guard.readback_f32);
        drop(guard);
        taken
    };
    if vec.len() < min_len {
        vec.resize(min_len, 0.0);
    }
    vec
}

fn return_host_readback_vec(accel: &StrataGpuAccel, vec: Vec<f32>) {
    let mut guard = match accel.host_scratch.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if vec.capacity() > guard.readback_f32.capacity() {
        guard.readback_f32 = vec;
    }
    drop(guard);
}

fn apply_unfused_shared_swiglu(
    gate_up_rb: &[f32],
    sh_ff: usize,
    stride_elems: usize,
    mid_dst: &mut [f32],
) -> Result<()> {
    let dst = mid_dst.get_mut(..sh_ff).ok_or_else(|| {
        Error::InvalidShape("shared_mid undersized for unfused shared_expert".to_owned())
    })?;
    let gate_s = gate_up_rb
        .get(..sh_ff)
        .ok_or_else(|| Error::InvalidShape("shared_expert gate slice out of bounds".to_owned()))?;
    let up_end = stride_elems
        .checked_add(sh_ff)
        .ok_or_else(|| Error::InvalidShape("shared_expert up slice offset overflow".to_owned()))?;
    let up_s = gate_up_rb
        .get(stride_elems..up_end)
        .ok_or_else(|| Error::InvalidShape("shared_expert up slice out of bounds".to_owned()))?;
    for ((out_val, &gv), &uv) in dst.iter_mut().zip(gate_s.iter()).zip(up_s.iter()) {
        *out_val = silu_f32(gv) * uv;
    }
    Ok(())
}

async fn execute_packed_readback_async(
    accel: &StrataGpuAccel,
    mut stream: CommandStream,
    plan: &PackedReadbackPlan<'_>,
) -> Result<Vec<f32>> {
    let packed_buf = acquire_packed_readback_buf(accel, plan.total_elems)?;
    plan.record_copies(&mut stream, &packed_buf)?;
    let mut rb_vec = take_host_readback_vec(accel, plan.total_elems);
    let rb_dst = rb_vec.get_mut(..plan.total_elems).ok_or_else(|| {
        Error::InvalidShape("host readback scratch undersized for GPU batch".to_owned())
    })?;
    submit_async_and_read_f32(accel, stream, &packed_buf, rb_dst).await?;
    Ok(rb_vec)
}

fn validate_phase1_shapes(
    targets: &Phase1Targets<'_>,
    x: &[f32],
    outputs: &AsyncMoePhase1Outputs<'_>,
) -> Result<Phase1ValidatedDims> {
    if let Some(router) = targets.router
        && (x.len() != router.in_features || outputs.router_logits.len() != router.out_features)
    {
        return Err(Error::InvalidShape(format!(
            "GPU router shape mismatch: x={}/{}, out={}/{}",
            x.len(),
            router.in_features,
            outputs.router_logits.len(),
            router.out_features
        )));
    }
    let d_total = if let Some(du) = targets.du {
        let total = du.num_groups.checked_mul(du.ell).ok_or_else(|| {
            Error::InvalidShape("GPU latent_D output size overflows usize".to_owned())
        })?;
        if x.len() != du.width || outputs.xl_groups.len() < total {
            return Err(Error::InvalidShape(format!(
                "GPU latent_D shape mismatch: x={}/{}, out={}/{total}",
                x.len(),
                du.width,
                outputs.xl_groups.len()
            )));
        }
        total
    } else {
        0
    };
    let shared_gu_total = if let Some(sh) = targets.shared {
        if x.len() != sh.width {
            return Err(Error::InvalidShape(format!(
                "GPU shared_expert input mismatch: x={}, expected {}",
                x.len(),
                sh.width
            )));
        }
        if sh.down_fused.is_some() {
            if outputs.shared_down.len() < sh.width {
                return Err(Error::InvalidShape(
                    "shared_down undersized for fused shared_expert".to_owned(),
                ));
            }
            0
        } else {
            if outputs.shared_mid.len() < sh.sh_ff {
                return Err(Error::InvalidShape(
                    "shared_mid undersized for unfused shared_expert".to_owned(),
                ));
            }
            sh.sh_ff_stride_elems.checked_add(sh.sh_ff).ok_or_else(|| {
                Error::InvalidShape("shared_expert gate/up readback size overflow".to_owned())
            })?
        }
    } else {
        0
    };
    Ok(Phase1ValidatedDims {
        d_total,
        shared_gu_total,
    })
}

fn record_phase1_stream(
    accel: &StrataGpuAccel,
    targets: &Phase1Targets<'_>,
    dims: Phase1ValidatedDims,
    x: &[f32],
    router_out_len: usize,
) -> Result<Phase1RecordedBatch> {
    let mut stream = acquire_recording_stream(&accel.device, &accel.cached_stream)?;
    let mut dispatches = 0u64;
    if let Some(router) = targets.router {
        record_resident_linear_into(accel, &mut stream, router, x, router_out_len)?;
        dispatches = dispatches.saturating_add(SINGLE_DISPATCH_COUNT);
    }
    if let Some(du) = targets.du {
        record_latent_d_into(accel, &mut stream, du, x, dims.d_total)?;
        dispatches = dispatches.saturating_add(SINGLE_DISPATCH_COUNT);
    }
    let shared_outcome = if let Some(sh) = targets.shared {
        record_shared_gate_up_into(accel, &mut stream, sh, x)?;
        if let Some((fused_scheme, ref fused_kernel)) = sh.down_fused {
            record_shared_swiglu_down_into(
                accel,
                &mut stream,
                sh,
                fused_scheme,
                fused_kernel.as_ref(),
            )?;
            dispatches = dispatches.saturating_add(SHARED_EXPERT_FUSED_DISPATCHES);
            SharedExpertPhase1Outcome::DownReady
        } else {
            dispatches = dispatches.saturating_add(SHARED_EXPERT_GATE_UP_DISPATCHES);
            SharedExpertPhase1Outcome::MidReadyNeedsDown
        }
    } else {
        SharedExpertPhase1Outcome::NotDispatched
    };
    Ok(Phase1RecordedBatch {
        stream,
        dispatches,
        shared_outcome,
    })
}

async fn finish_phase1_single_async(
    accel: &StrataGpuAccel,
    targets: &Phase1Targets<'_>,
    dims: Phase1ValidatedDims,
    recorded: Phase1RecordedBatch,
    outputs: &mut AsyncMoePhase1Outputs<'_>,
) -> Result<()> {
    if let Some(router) = targets.router {
        submit_async_and_read_f32(accel, recorded.stream, &router.y_buf, outputs.router_logits)
            .await?;
        return Ok(());
    }
    if let Some(du) = targets.du {
        let dst = outputs.xl_groups.get_mut(..dims.d_total).ok_or_else(|| {
            Error::InvalidShape("xl_groups undersized for GPU latent_D".to_owned())
        })?;
        submit_async_and_read_f32(accel, recorded.stream, &du.d_out_buf, dst).await?;
        return Ok(());
    }
    let Some(sh) = targets.shared else {
        return Err(Error::Compute(
            "Phase 1 single-target submit invoked with no active GPU target".to_owned(),
        ));
    };
    match recorded.shared_outcome {
        SharedExpertPhase1Outcome::DownReady => {
            let down_dst = outputs.shared_down.get_mut(..sh.width).ok_or_else(|| {
                Error::InvalidShape("shared_down undersized for shared_expert".to_owned())
            })?;
            submit_async_and_read_f32(accel, recorded.stream, &sh.down_y_buf, down_dst).await
        }
        SharedExpertPhase1Outcome::MidReadyNeedsDown => {
            let mut gu_rb = take_host_readback_vec(accel, dims.shared_gu_total);
            let gu_dst = gu_rb.get_mut(..dims.shared_gu_total).ok_or_else(|| {
                Error::InvalidShape("host scratch undersized for shared gate/up".to_owned())
            })?;
            submit_async_and_read_f32(accel, recorded.stream, &sh.gate_up_y_buf, gu_dst).await?;
            let swiglu_res = apply_unfused_shared_swiglu(
                gu_dst,
                sh.sh_ff,
                sh.sh_ff_stride_elems,
                outputs.shared_mid,
            );
            return_host_readback_vec(accel, gu_rb);
            swiglu_res
        }
        SharedExpertPhase1Outcome::NotDispatched => Err(Error::Compute(
            "shared_expert Phase 1 target missing recorded dispatch outcome".to_owned(),
        )),
    }
}

async fn finish_phase1_packed_async(
    accel: &StrataGpuAccel,
    targets: &Phase1Targets<'_>,
    dims: Phase1ValidatedDims,
    recorded: Phase1RecordedBatch,
    outputs: &mut AsyncMoePhase1Outputs<'_>,
) -> Result<()> {
    let mut plan = PackedReadbackPlan::new();
    let router_span = match targets.router {
        Some(router) => Some(plan.push(&router.y_buf, router.out_features)?),
        None => None,
    };
    let d_span = match targets.du {
        Some(du) => Some(plan.push(&du.d_out_buf, dims.d_total)?),
        None => None,
    };
    let shared_span = match (targets.shared, recorded.shared_outcome) {
        (Some(sh), SharedExpertPhase1Outcome::DownReady) => {
            Some(plan.push(&sh.down_y_buf, sh.width)?)
        }
        (Some(sh), SharedExpertPhase1Outcome::MidReadyNeedsDown) => {
            Some(plan.push(&sh.gate_up_y_buf, dims.shared_gu_total)?)
        }
        (Some(_), SharedExpertPhase1Outcome::NotDispatched) => {
            return Err(Error::Compute(
                "shared_expert Phase 1 target missing recorded dispatch outcome".to_owned(),
            ));
        }
        (None, _) => None,
    };

    let rb_vec = execute_packed_readback_async(accel, recorded.stream, &plan).await?;
    let scatter_res = scatter_phase1_outputs(
        targets,
        dims,
        recorded.shared_outcome,
        Phase1ReadbackSpans {
            router: router_span,
            latent_d: d_span,
            shared: shared_span,
        },
        &rb_vec,
        outputs,
    );
    return_host_readback_vec(accel, rb_vec);
    scatter_res
}

#[derive(Clone, Copy)]
struct Phase1ReadbackSpans {
    router: Option<SliceSpan>,
    latent_d: Option<SliceSpan>,
    shared: Option<SliceSpan>,
}

fn scatter_phase1_outputs(
    targets: &Phase1Targets<'_>,
    dims: Phase1ValidatedDims,
    shared_outcome: SharedExpertPhase1Outcome,
    spans: Phase1ReadbackSpans,
    rb_vec: &[f32],
    outputs: &mut AsyncMoePhase1Outputs<'_>,
) -> Result<()> {
    if let Some(span) = spans.router {
        let src = span.slice(rb_vec, "router")?;
        let dst = outputs.router_logits.get_mut(..src.len()).ok_or_else(|| {
            Error::InvalidShape("router_logits undersized for scatter".to_owned())
        })?;
        dst.copy_from_slice(src);
    }
    if let Some(span) = spans.latent_d {
        let src = span.slice(rb_vec, "latent_D")?;
        let dst = outputs
            .xl_groups
            .get_mut(..dims.d_total)
            .ok_or_else(|| Error::InvalidShape("xl_groups undersized for scatter".to_owned()))?;
        dst.copy_from_slice(src);
    }
    if let (Some(sh), Some(span)) = (targets.shared, spans.shared) {
        match shared_outcome {
            SharedExpertPhase1Outcome::DownReady => {
                let src = span.slice(rb_vec, "shared_down")?;
                let dst = outputs.shared_down.get_mut(..sh.width).ok_or_else(|| {
                    Error::InvalidShape("shared_down undersized for scatter".to_owned())
                })?;
                dst.copy_from_slice(src);
            }
            SharedExpertPhase1Outcome::MidReadyNeedsDown => {
                let src = span.slice(rb_vec, "shared_gate_up")?;
                apply_unfused_shared_swiglu(
                    src,
                    sh.sh_ff,
                    sh.sh_ff_stride_elems,
                    outputs.shared_mid,
                )?;
            }
            SharedExpertPhase1Outcome::NotDispatched => {
                return Err(Error::Compute(
                    "unexpected NotDispatched outcome during shared_expert scatter".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

async fn finish_phase2_latent_u_only_async(
    accel: &StrataGpuAccel,
    du: &ResidentLayerLatentDuGpu,
    inputs: AsyncMoePhase2Inputs<'_>,
    block_out: &mut [f32],
) -> Result<AsyncMoePhase2Result> {
    let mut stream = acquire_recording_stream(&accel.device, &accel.cached_stream)?;
    let max_end = record_latent_u_active_groups_into(
        accel,
        &mut stream,
        du,
        inputs.active_groups,
        inputs.pooled_yl_per_active,
    )?;
    let mut rb_vec = take_host_readback_vec(accel, max_end);
    let rb_dst = rb_vec.get_mut(..max_end).ok_or_else(|| {
        Error::InvalidShape("host scratch undersized for GPU latent_U".to_owned())
    })?;
    submit_async_and_read_f32(accel, stream, &du.u_y_buf, rb_dst).await?;
    let acc_res = accumulate_latent_u_groups(
        inputs.active_groups,
        du.u_y_stride_elems,
        du.width,
        rb_dst,
        block_out,
    );
    return_host_readback_vec(accel, rb_vec);
    acc_res?;
    accel.record_dispatch(usize_to_u64_saturating(inputs.active_groups.len()));
    Ok(AsyncMoePhase2Result {
        latent_u_done: true,
        shared_down_done: false,
    })
}

#[derive(Clone, Copy)]
struct Phase2ReadbackSpans {
    latent_u: SliceSpan,
    shared_down: SliceSpan,
}

async fn finish_phase2_packed_async(
    accel: &StrataGpuAccel,
    du: &ResidentLayerLatentDuGpu,
    task: UnfusedSharedDownTask<'_>,
    inputs: AsyncMoePhase2Inputs<'_>,
    outputs: AsyncMoePhase2Outputs<'_>,
) -> Result<AsyncMoePhase2Result> {
    let mut stream = acquire_recording_stream(&accel.device, &accel.cached_stream)?;
    let max_end = record_latent_u_active_groups_into(
        accel,
        &mut stream,
        du,
        inputs.active_groups,
        inputs.pooled_yl_per_active,
    )?;
    record_shared_down_into(accel, &mut stream, task.sh, task.mid)?;
    let mut plan = PackedReadbackPlan::new();
    let spans = Phase2ReadbackSpans {
        latent_u: plan.push(&du.u_y_buf, max_end)?,
        shared_down: plan.push(&task.sh.down_y_buf, task.sh.width)?,
    };
    let rb_vec = execute_packed_readback_async(accel, stream, &plan).await?;
    let mut outputs = outputs;
    let scatter_res = scatter_phase2_outputs(
        du,
        task.sh,
        inputs.active_groups,
        spans,
        &rb_vec,
        &mut outputs,
    );
    return_host_readback_vec(accel, rb_vec);
    scatter_res?;
    accel.record_dispatch(
        usize_to_u64_saturating(inputs.active_groups.len()).saturating_add(SINGLE_DISPATCH_COUNT),
    );
    Ok(AsyncMoePhase2Result {
        latent_u_done: true,
        shared_down_done: true,
    })
}

fn scatter_phase2_outputs(
    du: &ResidentLayerLatentDuGpu,
    sh: &ResidentLayerSharedExpertGpu,
    active_groups: &[usize],
    spans: Phase2ReadbackSpans,
    rb_vec: &[f32],
    outputs: &mut AsyncMoePhase2Outputs<'_>,
) -> Result<()> {
    let u_rb = spans.latent_u.slice(rb_vec, "latent_U")?;
    accumulate_latent_u_groups(
        active_groups,
        du.u_y_stride_elems,
        du.width,
        u_rb,
        outputs.block_out,
    )?;
    let sh_rb = spans.shared_down.slice(rb_vec, "shared_down")?;
    let down_dst = outputs.shared_down.get_mut(..sh.width).ok_or_else(|| {
        Error::InvalidShape("shared_down undersized for batched Phase 2 scatter".to_owned())
    })?;
    down_dst.copy_from_slice(sh_rb);
    Ok(())
}

impl StrataGpuAccel {
    /// Batch independent `x`-only MoE passes (`router`, `latent_D`, and `shared_expert`) into a
    /// single `CommandStream` submission and single async readback (`L191.C`).
    pub(crate) async fn try_moe_phase1_gpu_async(
        &self,
        layer: usize,
        x: &[f32],
        request: AsyncMoePhase1Request,
        mut outputs: AsyncMoePhase1Outputs<'_>,
    ) -> Result<AsyncMoePhase1Result> {
        if !self.should_dispatch_layer(layer) {
            return Ok(AsyncMoePhase1Result {
                router_done: false,
                latent_d_done: false,
                shared_outcome: SharedExpertPhase1Outcome::NotDispatched,
            });
        }
        let targets = Phase1Targets {
            router: if request.include_router {
                self.routers.get(layer).and_then(Option::as_ref)
            } else {
                None
            },
            du: self.latent_du.get(layer).and_then(Option::as_ref),
            shared: if request.include_shared_expert {
                self.shared_experts.get(layer).and_then(Option::as_ref)
            } else {
                None
            },
        };
        let active_count = targets.active_count();
        if active_count == 0 {
            return Ok(AsyncMoePhase1Result {
                router_done: false,
                latent_d_done: false,
                shared_outcome: SharedExpertPhase1Outcome::NotDispatched,
            });
        }
        let dims = validate_phase1_shapes(&targets, x, &outputs)?;
        let recorded = record_phase1_stream(self, &targets, dims, x, outputs.router_logits.len())?;
        let dispatches = recorded.dispatches;
        let shared_outcome = recorded.shared_outcome;
        if active_count == 1 {
            finish_phase1_single_async(self, &targets, dims, recorded, &mut outputs).await?;
        } else {
            finish_phase1_packed_async(self, &targets, dims, recorded, &mut outputs).await?;
        }
        self.record_dispatch(dispatches);
        Ok(AsyncMoePhase1Result {
            router_done: targets.router.is_some(),
            latent_d_done: targets.du.is_some(),
            shared_outcome,
        })
    }

    /// Batch post-routing MoE passes (`latent_U` across `active_groups` plus optional unfused
    /// `shared_down`) into a single `CommandStream` submission and single async readback (`L191.C`).
    pub(crate) async fn try_moe_phase2_gpu_async(
        &self,
        layer: usize,
        inputs: AsyncMoePhase2Inputs<'_>,
        outputs: AsyncMoePhase2Outputs<'_>,
    ) -> Result<AsyncMoePhase2Result> {
        if !self.should_dispatch_layer(layer) {
            return Ok(AsyncMoePhase2Result {
                latent_u_done: false,
                shared_down_done: false,
            });
        }
        let du = self.latent_du.get(layer).and_then(Option::as_ref);
        let unfused_shared = match inputs.unfused_shared_mid {
            Some(mid) => {
                let sh = self
                    .shared_experts
                    .get(layer)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        Error::Compute(format!(
                            "layer {layer} requested unfused GPU shared_down without uploaded shared_expert"
                        ))
                    })?;
                if mid.len() != sh.sh_ff || outputs.shared_down.len() < sh.width {
                    return Err(Error::InvalidShape(format!(
                        "GPU shared_down shape mismatch: mid={}/{}, out={}/{}",
                        mid.len(),
                        sh.sh_ff,
                        outputs.shared_down.len(),
                        sh.width
                    )));
                }
                Some(UnfusedSharedDownTask { sh, mid })
            }
            None => None,
        };

        let mut u_done_empty = false;
        let du_dispatch = match du {
            Some(d) if inputs.active_groups.is_empty() => {
                let dst = outputs.block_out.get_mut(..d.width).ok_or_else(|| {
                    Error::InvalidShape("block_out undersized for empty-group latent_U".to_owned())
                })?;
                dst.fill(0.0);
                u_done_empty = true;
                None
            }
            Some(d) => {
                if outputs.block_out.len() < d.width {
                    return Err(Error::InvalidShape(
                        "block_out undersized for GPU latent_U".to_owned(),
                    ));
                }
                Some(d)
            }
            None => None,
        };

        match (du_dispatch, unfused_shared) {
            (None, None) => Ok(AsyncMoePhase2Result {
                latent_u_done: u_done_empty,
                shared_down_done: false,
            }),
            (Some(d), None) => {
                finish_phase2_latent_u_only_async(self, d, inputs, outputs.block_out).await
            }
            (None, Some(task)) => {
                let mut stream = acquire_recording_stream(&self.device, &self.cached_stream)?;
                record_shared_down_into(self, &mut stream, task.sh, task.mid)?;
                let down_dst = outputs
                    .shared_down
                    .get_mut(..task.sh.width)
                    .ok_or_else(|| {
                        Error::InvalidShape(
                            "shared_down undersized for unfused shared_down".to_owned(),
                        )
                    })?;
                submit_async_and_read_f32(self, stream, &task.sh.down_y_buf, down_dst).await?;
                self.record_dispatch(SINGLE_DISPATCH_COUNT);
                Ok(AsyncMoePhase2Result {
                    latent_u_done: u_done_empty,
                    shared_down_done: true,
                })
            }
            (Some(d), Some(task)) => {
                finish_phase2_packed_async(self, d, task, inputs, outputs).await
            }
        }
    }
}

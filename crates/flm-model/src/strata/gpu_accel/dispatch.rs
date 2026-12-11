//! Synchronous (native Vulkan/Metal) and asynchronous (`wasm32` WebGPU) hot-matrix dispatchers
//! for [`StrataGpuAccel`] (`L191.C`).

#[cfg(target_arch = "wasm32")]
use core::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};
use std::sync::Arc;

use flm_common::{Error, Result, WeightScheme};
use flm_ops::{
    kernels::{
        moe_kquant::{MoeKquantDispatchDims, record_swiglu_down_kquant_bindings},
        qmv_kquant::{KquantMatmulTensors, record_qmv_kquant},
        strata::StrataBf16GemvParams,
    },
    tensor::GpuTensor,
};
use flm_quant::q8_act::quantize_row_q8_1;
use flm_simd::Q8_BLOCK_ELEMS;
#[cfg(target_arch = "wasm32")]
use gpu_compute::device::ReadbackTicket;
use gpu_compute::{
    CommandStream, device::ComputeDevice, dispatch::Dispatch, kernel::ComputeKernel,
};

use super::{
    GemvShape, StrataGpuAccel,
    upload::{
        GpuHostScratch, GpuLinearKind, ResidentGpuLinear, ResidentLayerLatentDuGpu,
        ResidentLayerSharedExpertGpu, sub_f32_tensor, usize_to_u64_saturating,
    },
};

/// Maximum `x` grid dimension before wrapping into `y` (`65535`).
const MAX_GRID_DIM_X: u32 = 65_535;
/// Packed `BF16` scalars per `u32` word (`2`).
const BF16_PER_U32: usize = 2;
/// Single synchronized `CommandStream` readback barrier increment.
const ONE_SYNC_BARRIER: u64 = 1;
/// Kernel dispatch count for unfused `shared_expert` `gate + up`.
pub(super) const SHARED_EXPERT_GATE_UP_DISPATCHES: u64 = 2;
/// Kernel dispatch count for fused `shared_expert` `gate + up -> SwiGLU -> down`.
pub(super) const SHARED_EXPERT_FUSED_DISPATCHES: u64 = 3;

fn write_linear_input(
    scratch_mtx: &std::sync::Mutex<GpuHostScratch>,
    kind: &GpuLinearKind,
    x: &[f32],
    x_buf: &GpuTensor,
) -> Result<()> {
    match kind {
        GpuLinearKind::KQuant { .. } if x.len().is_multiple_of(Q8_BLOCK_ELEMS) => {
            let n_blocks = x.len().div_euclid(Q8_BLOCK_ELEMS);
            let mut guard = match scratch_mtx.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.q8_blocks.len() < n_blocks {
                guard
                    .q8_blocks
                    .resize(n_blocks, flm_quant::q8_act::BlockQ8_1::default());
            }
            if guard.act_f32.len() < x.len() {
                guard.act_f32.resize(x.len(), 0.0);
            }
            let GpuHostScratch {
                q8_blocks, act_f32, ..
            } = &mut *guard;
            let q8_sub = q8_blocks.get_mut(..n_blocks).ok_or_else(|| {
                Error::InvalidShape("q8_blocks scratch slice out of bounds".to_owned())
            })?;
            let act_sub = act_f32.get_mut(..x.len()).ok_or_else(|| {
                Error::InvalidShape("act_f32 scratch slice out of bounds".to_owned())
            })?;
            quantize_row_q8_1(x, q8_sub);
            let (act_chunks, rem) = act_sub.as_chunks_mut::<Q8_BLOCK_ELEMS>();
            debug_assert_eq!(rem.len(), 0);
            for (blk, dst_chunk) in q8_sub.iter().zip(act_chunks.iter_mut()) {
                let d = blk.d;
                for (dst, &q) in dst_chunk.iter_mut().zip(blk.qs.iter()) {
                    *dst = f32::from(q) * d;
                }
            }
            x_buf
                .storage
                .write_bytes(x_buf.offset, bytemuck::cast_slice(act_sub))
                .map_err(|e| Error::Compute(format!("GPU activation upload failed: {e}")))?;
            drop(guard);
            Ok(())
        }
        GpuLinearKind::KQuant { .. } | GpuLinearKind::Bf16 { .. } => x_buf
            .storage
            .write_bytes(x_buf.offset, bytemuck::cast_slice(x))
            .map_err(|e| Error::Compute(format!("GPU activation upload failed: {e}"))),
    }
}

fn record_linear_gemv(
    stream: &mut CommandStream,
    kind: &GpuLinearKind,
    x_buf: &GpuTensor,
    w_q: &GpuTensor,
    out_buf: &GpuTensor,
    shape: GemvShape,
) -> Result<()> {
    let GemvShape {
        out_features,
        in_features,
    } = shape;
    match kind {
        GpuLinearKind::KQuant { scheme, kernel } => record_qmv_kquant(
            stream,
            kernel.as_ref(),
            &KquantMatmulTensors {
                x: x_buf,
                w_q,
                out: out_buf,
                proj_bias: None,
            },
            *scheme,
            (out_features, in_features),
        ),
        GpuLinearKind::Bf16 { kernel } => {
            if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(BF16_PER_U32) {
                return Err(Error::InvalidShape(format!(
                    "BF16 GPU GEMV invalid shape ({out_features}, {in_features})"
                )));
            }
            let n_u32 = u32::try_from(out_features)
                .map_err(|_e| Error::InvalidShape("out_features overflows u32".to_owned()))?;
            let k_u32 = u32::try_from(in_features)
                .map_err(|_e| Error::InvalidShape("in_features overflows u32".to_owned()))?;
            let params = StrataBf16GemvParams {
                out_features: n_u32,
                in_features: k_u32,
                batch_size: 1,
                scale: 1.0,
            };
            let gx = n_u32.min(MAX_GRID_DIM_X);
            let gy = n_u32.div_ceil(MAX_GRID_DIM_X);
            let bindings: [&dyn gpu_compute::Binding; 3] = [x_buf, w_q, out_buf];
            stream
                .dispatch_pushed(
                    kernel.as_ref(),
                    Dispatch::new(gx, gy, 1),
                    &bindings,
                    &params,
                )
                .map_err(|e| Error::Compute(format!("BF16 GPU GEMV dispatch failed: {e}")))
        }
    }
}

pub(super) fn acquire_recording_stream(
    device: &Arc<dyn ComputeDevice>,
    cached_stream: &std::sync::Mutex<Option<CommandStream>>,
) -> Result<CommandStream> {
    let cached = match cached_stream.lock() {
        Ok(mut g) => g.take(),
        Err(poisoned) => poisoned.into_inner().take(),
    };
    if let Some(mut stream) = cached {
        #[cfg(target_arch = "wasm32")]
        match stream.reset() {
            Ok(()) => return Ok(stream),
            Err(gpu_compute::DeviceError::Unsupported(reason)) => {
                tracing::debug!(
                    reason,
                    "wasm32 recycled CommandStream completion callback still pending; allocating fresh recording stream"
                );
            }
            Err(e) => {
                return Err(Error::Compute(format!("CommandStream::reset failed: {e}")));
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            stream
                .reset()
                .map_err(|e| Error::Compute(format!("CommandStream::reset failed: {e}")))?;
            return Ok(stream);
        }
    }
    CommandStream::recording(Arc::clone(device))
        .map_err(|e| Error::Compute(format!("CommandStream::recording failed: {e}")))
}

fn recycle_waited_stream(
    cached_stream: &std::sync::Mutex<Option<CommandStream>>,
    stream: CommandStream,
) {
    match cached_stream.lock() {
        Ok(mut g) => {
            if g.is_none() {
                *g = Some(stream);
            }
        }
        Err(mut poisoned) => {
            if poisoned.get_mut().is_none() {
                *poisoned.into_inner() = Some(stream);
            }
        }
    }
}

fn submit_sync_and_read_f32(
    accel: &StrataGpuAccel,
    mut stream: CommandStream,
    out_buf: &GpuTensor,
    dst: &mut [f32],
) -> Result<()> {
    stream
        .submit_and_wait()
        .map_err(|e| Error::Compute(format!("GPU CommandStream submit_and_wait failed: {e}")))?;
    recycle_waited_stream(&accel.cached_stream, stream);
    out_buf
        .storage
        .read_bytes(out_buf.offset, bytemuck::cast_slice_mut(dst))
        .map_err(|e| Error::Compute(format!("GPU synchronous readback failed: {e}")))?;
    accel.record_sync(ONE_SYNC_BARRIER);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn submit_async_and_read_f32(
    accel: &StrataGpuAccel,
    stream: CommandStream,
    out_buf: &GpuTensor,
    dst: &mut [f32],
) -> core::future::Ready<Result<()>> {
    core::future::ready(submit_sync_and_read_f32(accel, stream, out_buf, dst))
}

#[cfg(target_arch = "wasm32")]
struct TicketReadbackFuture<'a> {
    device: &'a dyn ComputeDevice,
    ticket: ReadbackTicket,
}

#[cfg(target_arch = "wasm32")]
impl Future for TicketReadbackFuture<'_> {
    type Output = Result<Vec<u8>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.device.poll_read_with_waker(self.ticket, cx.waker()) {
            Ok(Some(bytes)) => Poll::Ready(Ok(bytes)),
            Ok(None) => Poll::Pending,
            Err(err) => Poll::Ready(Err(Error::Compute(format!(
                "GPU ticket readback failed: {err}"
            )))),
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) async fn submit_async_and_read_f32(
    accel: &StrataGpuAccel,
    mut stream: CommandStream,
    out_buf: &GpuTensor,
    dst: &mut [f32],
) -> Result<()> {
    stream
        .submit_async()
        .map_err(|e| Error::Compute(format!("GPU CommandStream submit_async failed: {e}")))?;
    let offset_usize = usize::try_from(out_buf.offset)
        .map_err(|_e| Error::InvalidShape("GPU readback offset overflows usize".to_owned()))?;
    let byte_len = size_of_val(dst);
    let device = accel.device.as_ref();
    let ticket = device
        .enqueue_read(out_buf.storage.as_ref(), offset_usize, byte_len)
        .map_err(|e| Error::Compute(format!("GPU enqueue_read failed: {e}")))?;
    let raw = TicketReadbackFuture { device, ticket }.await?;
    recycle_waited_stream(&accel.cached_stream, stream);
    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(dst);
    let src_bytes = raw.get(..dst_bytes.len()).ok_or_else(|| {
        Error::InvalidShape("GPU async readback shorter than expected output".to_owned())
    })?;
    dst_bytes.copy_from_slice(src_bytes);
    accel.record_sync(ONE_SYNC_BARRIER);
    Ok(())
}

pub(super) fn record_resident_linear_into(
    accel: &StrataGpuAccel,
    stream: &mut CommandStream,
    lin: &ResidentGpuLinear,
    x: &[f32],
    out_len: usize,
) -> Result<()> {
    if x.len() != lin.in_features || out_len != lin.out_features {
        return Err(Error::InvalidShape(format!(
            "resident GPU linear shape mismatch: x={}/{}, out={}/{}",
            x.len(),
            lin.in_features,
            out_len,
            lin.out_features
        )));
    }
    write_linear_input(&accel.host_scratch, &lin.kind, x, &lin.x_buf)?;
    record_linear_gemv(
        stream,
        &lin.kind,
        &lin.x_buf,
        &lin.w_q,
        &lin.y_buf,
        GemvShape {
            out_features: lin.out_features,
            in_features: lin.in_features,
        },
    )
}

fn record_resident_linear(
    accel: &StrataGpuAccel,
    lin: &ResidentGpuLinear,
    x: &[f32],
    out_len: usize,
) -> Result<CommandStream> {
    let mut stream = acquire_recording_stream(&accel.device, &accel.cached_stream)?;
    record_resident_linear_into(accel, &mut stream, lin, x, out_len)?;
    Ok(stream)
}

pub(super) fn record_latent_d_into(
    accel: &StrataGpuAccel,
    stream: &mut CommandStream,
    du: &ResidentLayerLatentDuGpu,
    x: &[f32],
    out_len: usize,
) -> Result<()> {
    let total_out = du.num_groups.checked_mul(du.ell).ok_or_else(|| {
        Error::InvalidShape("GPU latent_D output size overflows usize".to_owned())
    })?;
    if x.len() != du.width || out_len < total_out {
        return Err(Error::InvalidShape(format!(
            "GPU latent_D shape mismatch: x={}/{}, out={}/{total_out}",
            x.len(),
            du.width,
            out_len
        )));
    }
    let kind = GpuLinearKind::KQuant {
        scheme: du.scheme,
        kernel: Arc::clone(&du.kernel),
    };
    write_linear_input(&accel.host_scratch, &kind, x, &du.d_in_buf)?;
    record_qmv_kquant(
        stream,
        du.kernel.as_ref(),
        &KquantMatmulTensors {
            x: &du.d_in_buf,
            w_q: &du.d_w_q,
            out: &du.d_out_buf,
            proj_bias: None,
        },
        du.scheme,
        (total_out, du.width),
    )
}

fn record_latent_d(
    accel: &StrataGpuAccel,
    du: &ResidentLayerLatentDuGpu,
    x: &[f32],
    out_len: usize,
) -> Result<CommandStream> {
    let mut stream = acquire_recording_stream(&accel.device, &accel.cached_stream)?;
    record_latent_d_into(accel, &mut stream, du, x, out_len)?;
    Ok(stream)
}

pub(super) fn record_latent_u_active_groups_into(
    accel: &StrataGpuAccel,
    stream: &mut CommandStream,
    du: &ResidentLayerLatentDuGpu,
    active_groups: &[usize],
    pooled_yl_per_active: &[f32],
) -> Result<usize> {
    let required_yl = active_groups.len().checked_mul(du.ell).ok_or_else(|| {
        Error::InvalidShape("GPU latent_U pooled input length overflows usize".to_owned())
    })?;
    if pooled_yl_per_active.len() < required_yl {
        return Err(Error::InvalidShape(format!(
            "GPU latent_U pooled input undersized: {} < {required_yl}",
            pooled_yl_per_active.len()
        )));
    }
    let kind = GpuLinearKind::KQuant {
        scheme: du.scheme,
        kernel: Arc::clone(&du.kernel),
    };
    let mut max_end_elems = 0usize;
    for (&grp, yl_g) in active_groups
        .iter()
        .zip(pooled_yl_per_active.chunks_exact(du.ell))
    {
        let (Some(w_g), Some(x_g)) = (du.u_group_w_q.get(grp), du.u_x_groups.get(grp)) else {
            return Err(Error::InvalidShape(format!(
                "active group {grp} >= num_groups {}",
                du.num_groups
            )));
        };
        write_linear_input(&accel.host_scratch, &kind, yl_g, x_g)?;
        let y_off = grp * du.u_y_stride_elems;
        let y_g = sub_f32_tensor(&du.u_y_buf, y_off, du.width);
        record_qmv_kquant(
            stream,
            du.kernel.as_ref(),
            &KquantMatmulTensors {
                x: x_g,
                w_q: w_g,
                out: &y_g,
                proj_bias: None,
            },
            du.scheme,
            (du.width, du.ell),
        )?;
        max_end_elems = max_end_elems.max(y_off + du.width);
    }
    Ok(max_end_elems)
}

fn record_latent_u_active_groups(
    accel: &StrataGpuAccel,
    du: &ResidentLayerLatentDuGpu,
    active_groups: &[usize],
    pooled_yl_per_active: &[f32],
) -> Result<(CommandStream, usize)> {
    let mut stream = acquire_recording_stream(&accel.device, &accel.cached_stream)?;
    let max_end_elems = record_latent_u_active_groups_into(
        accel,
        &mut stream,
        du,
        active_groups,
        pooled_yl_per_active,
    )?;
    Ok((stream, max_end_elems))
}

pub(super) fn accumulate_latent_u_groups(
    active_groups: &[usize],
    stride_elems: usize,
    width: usize,
    readback: &[f32],
    block_out: &mut [f32],
) -> Result<()> {
    let dst = block_out
        .get_mut(..width)
        .ok_or_else(|| Error::InvalidShape("block_out undersized for latent_U".to_owned()))?;
    dst.fill(0.0);
    for &grp in active_groups {
        let base = grp.checked_mul(stride_elems).ok_or_else(|| {
            Error::InvalidShape("latent_U group stride offset overflow".to_owned())
        })?;
        let end = base
            .checked_add(width)
            .ok_or_else(|| Error::InvalidShape("latent_U group end offset overflow".to_owned()))?;
        let src = readback.get(base..end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "latent_U readback slice {base}..{end} out of bounds for len {}",
                readback.len()
            ))
        })?;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    }
    Ok(())
}

pub(super) fn record_shared_gate_up_into(
    accel: &StrataGpuAccel,
    stream: &mut CommandStream,
    sh: &ResidentLayerSharedExpertGpu,
    x: &[f32],
) -> Result<()> {
    if x.len() != sh.width {
        return Err(Error::InvalidShape(format!(
            "GPU shared_expert input mismatch: x={}, expected {}",
            x.len(),
            sh.width
        )));
    }
    write_linear_input(&accel.host_scratch, &sh.gate_kind, x, &sh.x_buf)?;
    let gate_y = sub_f32_tensor(&sh.gate_up_y_buf, 0, sh.sh_ff);
    let up_y = sub_f32_tensor(&sh.gate_up_y_buf, sh.sh_ff_stride_elems, sh.sh_ff);
    record_linear_gemv(
        stream,
        &sh.gate_kind,
        &sh.x_buf,
        &sh.gate_w_q,
        &gate_y,
        GemvShape {
            out_features: sh.sh_ff,
            in_features: sh.width,
        },
    )?;
    record_linear_gemv(
        stream,
        &sh.up_kind,
        &sh.x_buf,
        &sh.up_w_q,
        &up_y,
        GemvShape {
            out_features: sh.sh_ff,
            in_features: sh.width,
        },
    )
}

pub(super) fn record_shared_swiglu_down_into(
    accel: &StrataGpuAccel,
    stream: &mut CommandStream,
    sh: &ResidentLayerSharedExpertGpu,
    fused_scheme: WeightScheme,
    fused_kernel: &dyn ComputeKernel,
) -> Result<()> {
    stream
        .barrier_compute()
        .map_err(|e| Error::Compute(format!("shared_expert barrier_compute failed: {e}")))?;
    let gate_y = sub_f32_tensor(&sh.gate_up_y_buf, 0, sh.sh_ff);
    let up_y = sub_f32_tensor(&sh.gate_up_y_buf, sh.sh_ff_stride_elems, sh.sh_ff);
    record_swiglu_down_kquant_bindings(
        stream,
        fused_kernel,
        (
            &gate_y,
            &up_y,
            &accel.kernels.zero_expert_idx_buf,
            &sh.down_w_q,
            &sh.down_y_buf,
        ),
        fused_scheme,
        MoeKquantDispatchDims {
            out_features: sh.width,
            in_features: sh.sh_ff,
            slots: 1,
            num_experts: 1,
            expert_stride_words: 0,
        },
    )
}

pub(super) fn record_shared_down_into(
    accel: &StrataGpuAccel,
    stream: &mut CommandStream,
    sh: &ResidentLayerSharedExpertGpu,
    mid: &[f32],
) -> Result<()> {
    if mid.len() != sh.sh_ff {
        return Err(Error::InvalidShape(format!(
            "GPU shared_down mid mismatch: len={}, expected {}",
            mid.len(),
            sh.sh_ff
        )));
    }
    let mid_buf = sh.mid_buf.as_ref().ok_or_else(|| {
        Error::InvalidShape("missing mid_buf on unfused shared_expert".to_owned())
    })?;
    write_linear_input(&accel.host_scratch, &sh.down_kind, mid, mid_buf)?;
    record_linear_gemv(
        stream,
        &sh.down_kind,
        mid_buf,
        &sh.down_w_q,
        &sh.down_y_buf,
        GemvShape {
            out_features: sh.width,
            in_features: sh.sh_ff,
        },
    )
}

fn record_fused_shared_expert(
    accel: &StrataGpuAccel,
    sh: &ResidentLayerSharedExpertGpu,
    x: &[f32],
) -> Result<Option<CommandStream>> {
    let Some((ref fused_scheme, ref fused_kernel)) = sh.down_fused else {
        return Ok(None);
    };
    let mut stream = acquire_recording_stream(&accel.device, &accel.cached_stream)?;
    record_shared_gate_up_into(accel, &mut stream, sh, x)?;
    record_shared_swiglu_down_into(accel, &mut stream, sh, *fused_scheme, fused_kernel.as_ref())?;
    Ok(Some(stream))
}

/// Asynchronous in-flight fused `shared_expert` GPU submission overlapping CPU routed MoE (`L195.C`).
pub(crate) struct InFlightSharedExpertGpu<'a> {
    accel: &'a StrataGpuAccel,
    sh: &'a ResidentLayerSharedExpertGpu,
    stream: Option<CommandStream>,
}

impl InFlightSharedExpertGpu<'_> {
    /// Wait for the overlapped GPU `gate+up -> SwiGLU -> down` submission and read `out_down`.
    pub(crate) fn finish(mut self, out_down: &mut [f32]) -> Result<()> {
        let down_dst = out_down.get_mut(..self.sh.width).ok_or_else(|| {
            Error::InvalidShape("out_down undersized for shared_expert".to_owned())
        })?;
        if let Some(mut stream) = self.stream.take() {
            stream
                .wait()
                .map_err(|e| Error::Compute(format!("async shared_expert GPU wait failed: {e}")))?;
            recycle_waited_stream(&self.accel.cached_stream, stream);
        }
        self.sh
            .down_y_buf
            .storage
            .read_bytes(
                self.sh.down_y_buf.offset,
                bytemuck::cast_slice_mut(down_dst),
            )
            .map_err(|e| Error::Compute(format!("GPU shared_expert readback failed: {e}")))?;
        self.accel.record_dispatch(SHARED_EXPERT_FUSED_DISPATCHES);
        self.accel.record_sync(ONE_SYNC_BARRIER);
        Ok(())
    }
}

impl Drop for InFlightSharedExpertGpu<'_> {
    fn drop(&mut self) {
        if let Some(mut stream) = self.stream.take() {
            match stream.wait() {
                Ok(()) => recycle_waited_stream(&self.accel.cached_stream, stream),
                Err(err) => {
                    tracing::debug!(error = %err, "draining aborted async shared_expert GPU stream");
                }
            }
        }
    }
}

impl StrataGpuAccel {
    /// Evaluate `logits = output.weight @ x` synchronously on GPU using VRAM-resident `output.weight`.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] or [`Error::InvalidShape`] if GPU execution fails.
    pub fn try_lm_head_gpu(&self, x: &[f32], logits: &mut [f32]) -> Result<bool> {
        if cfg!(target_arch = "wasm32") {
            return Ok(false);
        }
        let Some(head) = &self.lm_head else {
            return Ok(false);
        };
        let stream = record_resident_linear(self, head, x, logits.len())?;
        submit_sync_and_read_f32(self, stream, &head.y_buf, logits)?;
        self.record_dispatch(1);
        Ok(true)
    }

    /// Evaluate `logits = output.weight @ x` asynchronously (`wasm32` WebGPU & native async).
    pub(crate) async fn try_lm_head_gpu_async(
        &self,
        x: &[f32],
        logits: &mut [f32],
    ) -> Result<bool> {
        let Some(head) = &self.lm_head else {
            return Ok(false);
        };
        let stream = record_resident_linear(self, head, x, logits.len())?;
        submit_async_and_read_f32(self, stream, &head.y_buf, logits).await?;
        self.record_dispatch(1);
        Ok(true)
    }

    #[inline]
    pub(super) const fn should_dispatch_layer(&self, layer: usize) -> bool {
        self.dispatch_all_uploaded_layers || layer == 0
    }

    #[inline]
    pub(crate) fn will_dispatch_router(&self, layer: usize) -> bool {
        self.should_dispatch_layer(layer) && self.routers.get(layer).is_some_and(Option::is_some)
    }

    #[inline]
    pub(crate) fn will_dispatch_latent_du(&self, layer: usize) -> bool {
        self.should_dispatch_layer(layer) && self.latent_du.get(layer).is_some_and(Option::is_some)
    }

    #[inline]
    pub(crate) fn will_dispatch_shared_expert(&self, layer: usize) -> bool {
        self.should_dispatch_layer(layer)
            && self.shared_experts.get(layer).is_some_and(Option::is_some)
    }

    /// Evaluate layer `layer`'s `BF16` router GEMV synchronously on GPU when uploaded.
    pub(crate) fn try_router_gpu(
        &self,
        layer: usize,
        x: &[f32],
        router_logits: &mut [f32],
    ) -> Result<bool> {
        if cfg!(target_arch = "wasm32") || !self.should_dispatch_layer(layer) {
            return Ok(false);
        }
        let Some(Some(router)) = self.routers.get(layer) else {
            return Ok(false);
        };
        let stream = record_resident_linear(self, router, x, router_logits.len())?;
        submit_sync_and_read_f32(self, stream, &router.y_buf, router_logits)?;
        self.record_dispatch(1);
        Ok(true)
    }

    /// Evaluate layer `layer`'s contiguous `[num_groups * ell, width]` `latent_D` in ONE GPU submission.
    pub(crate) fn try_latent_d_gpu(
        &self,
        layer: usize,
        x: &[f32],
        xl_groups: &mut [f32],
    ) -> Result<bool> {
        if cfg!(target_arch = "wasm32") || !self.should_dispatch_layer(layer) {
            return Ok(false);
        }
        let Some(Some(du)) = self.latent_du.get(layer) else {
            return Ok(false);
        };
        let total_out = du.num_groups * du.ell;
        let dst = xl_groups.get_mut(..total_out).ok_or_else(|| {
            Error::InvalidShape("xl_groups undersized for GPU latent_D".to_owned())
        })?;
        let stream = record_latent_d(self, du, x, total_out)?;
        submit_sync_and_read_f32(self, stream, &du.d_out_buf, dst)?;
        self.record_dispatch(1);
        Ok(true)
    }

    /// Evaluate all `active_groups` of layer `layer`'s `latent_U` in ONE command-buffer submission.
    pub(crate) fn try_latent_u_gpu(
        &self,
        layer: usize,
        active_groups: &[usize],
        pooled_yl_per_active: &[f32],
        block_out: &mut [f32],
    ) -> Result<bool> {
        if cfg!(target_arch = "wasm32") || !self.should_dispatch_layer(layer) {
            return Ok(false);
        }
        let Some(Some(du)) = self.latent_du.get(layer) else {
            return Ok(false);
        };
        if active_groups.is_empty() {
            let dst = block_out.get_mut(..du.width).ok_or_else(|| {
                Error::InvalidShape("block_out undersized for latent_U".to_owned())
            })?;
            dst.fill(0.0);
            return Ok(true);
        }
        let (stream, max_end_elems) =
            record_latent_u_active_groups(self, du, active_groups, pooled_yl_per_active)?;
        let mut guard = match self.host_scratch.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.readback_f32.len() < max_end_elems {
            guard.readback_f32.resize(max_end_elems, 0.0);
        }
        let rb_dst = guard.readback_f32.get_mut(..max_end_elems).ok_or_else(|| {
            Error::InvalidShape("readback_f32 undersized for latent_U".to_owned())
        })?;
        submit_sync_and_read_f32(self, stream, &du.u_y_buf, rb_dst)?;
        accumulate_latent_u_groups(
            active_groups,
            du.u_y_stride_elems,
            du.width,
            rb_dst,
            block_out,
        )?;
        drop(guard);
        self.record_dispatch(usize_to_u64_saturating(active_groups.len()));
        Ok(true)
    }

    /// Launch layer `layer`'s fused `shared_expert` (`gate + up -> SwiGLU -> down`) asynchronously
    /// on GPU (`submit_async`) so it overlaps 100% with CPU `router + D + 10 experts + U` (`L195.C`).
    pub(crate) fn begin_shared_expert_gpu(
        &self,
        layer: usize,
        x: &[f32],
    ) -> Result<Option<InFlightSharedExpertGpu<'_>>> {
        if cfg!(target_arch = "wasm32") || !self.should_dispatch_layer(layer) {
            return Ok(None);
        }
        let Some(Some(sh)) = self.shared_experts.get(layer) else {
            return Ok(None);
        };
        let Some(mut stream) = record_fused_shared_expert(self, sh, x)? else {
            return Ok(None);
        };
        stream
            .submit_async()
            .map_err(|e| Error::Compute(format!("shared_expert submit_async failed: {e}")))?;
        Ok(Some(InFlightSharedExpertGpu {
            accel: self,
            sh,
            stream: Some(stream),
        }))
    }
}

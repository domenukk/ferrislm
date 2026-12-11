//! Native cross-platform `wgpu` decode step capture and flat replay plan (`L196.A`).

use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::{Arc, Mutex},
};

use flm_common::{LayerIdx, Result};
use flm_model::model::{
    LayerState,
    graph_weights::{
        AttentionWeights, DenseWeights, DeviceLoraWeights, DeviceQuantWeights,
        Gemma4DecodePleSessionScratch, Gemma4Weights, GraphWeights, MlpWeights, MoeWeights,
        QuantScaleBiasBuffers,
    },
    record::ScratchRegion,
};
use gpu_compute::{
    BackendKind, BufferDesc, BufferRef, CommandRecorder, ComputeDevice, ComputeKernel,
    DeviceBuffer, DeviceCaps, DeviceError, Dispatch, KernelSpec, MemoryUsage, ReadbackTicket,
    Stage, Submission, TypedBuffer, device::MemoryPriority, stream::MAX_BINDINGS_PER_DISPATCH,
};

use super::{
    indirect::ReplayAuxScratch,
    kernels::{
        KArc, OwnedTraceEvent, ReplaySink, TracedBinding, err_invalid, vk_err, wgpu_pipeline_uid,
    },
    lock_unpoisoned,
};
use crate::{gpu_decode_state::GpuDecodeState, state::SessionState};

/// Maximum `ScratchRegionPool` ordinals probed to resolve pre-allocated non-aliased region handles.
const MAX_SCRATCH_REGION_ORDINALS: usize = 32;

/// Retained device buffer slice bound inside a [`WgpuCapturedStep`].
#[derive(Debug, Clone)]
pub(super) struct WgpuCapturedSlice {
    buffer: Arc<dyn DeviceBuffer>,
    offset_bytes: u64,
    len_bytes: u64,
}

impl WgpuCapturedSlice {
    #[must_use]
    fn as_buffer_ref(&self) -> BufferRef<'_> {
        BufferRef::slice(self.buffer.as_ref(), self.offset_bytes, self.len_bytes)
    }
}

/// Pre-rewritten portable GPU operation stored in a [`WgpuCapturedStep`].
#[derive(Debug)]
pub(super) enum WgpuCapturedOp {
    Dispatch {
        kernel: KArc,
        grid: Dispatch,
        bindings: Vec<WgpuCapturedSlice>,
        push_start: usize,
        push_len: usize,
    },
    Copy {
        src: WgpuCapturedSlice,
        dst: WgpuCapturedSlice,
    },
    Barrier {
        src: Stage,
        dst: Stage,
    },
}

/// Execution backend inside a [`WgpuCapturedStep`] (`L196.A`, `L196.B`).
#[derive(Debug)]
enum WgpuCapturedExec {
    /// Pre-frozen [`gpu_compute::wgpu::WgpuReplayPlan`] with immutable on-device uniform slabs,
    /// pre-split passes, and pre-elided pipeline/bind-group transitions (`0` locks/uploads per token).
    FrozenPlan {
        plan: Box<gpu_compute::wgpu::WgpuReplayPlan>,
        _retained_buffers: Vec<Arc<dyn DeviceBuffer>>,
    },
    /// Portable fallback replaying pre-rewritten ops when `ComputeDevice` is not a direct [`gpu_compute::wgpu::WgpuDevice`].
    PortableOps {
        ops: Vec<WgpuCapturedOp>,
        push_bytes: Vec<u8>,
    },
}

/// Captured single-token `wgpu` decode plan eliminating per-token `Model` graph walks,
/// `BindGroupCache` locks, uniform re-uploads, and hazard scans (`L196.A`, `L196.B`).
#[derive(Debug)]
pub(super) struct WgpuCapturedStep {
    exec: WgpuCapturedExec,
    dispatch_count: usize,
}

fn record_captured_ops(
    rec: &mut dyn CommandRecorder,
    ops: &[WgpuCapturedOp],
    push_bytes: &[u8],
) -> Result<()> {
    rec.barrier(Stage::Host, Stage::Compute).map_err(vk_err)?;
    for op in ops {
        match op {
            WgpuCapturedOp::Dispatch {
                kernel,
                grid,
                bindings,
                push_start,
                push_len,
            } => {
                let push_end = push_start.saturating_add(*push_len);
                let push = push_bytes
                    .get(*push_start..push_end)
                    .ok_or_else(err_invalid)?;
                dispatch_captured_slices(rec, kernel.as_ref(), *grid, bindings, push)?;
            }
            WgpuCapturedOp::Copy { src, dst } => {
                rec.copy(src.as_buffer_ref(), dst.as_buffer_ref())
                    .map_err(vk_err)?;
            }
            WgpuCapturedOp::Barrier { src, dst } => {
                rec.barrier(*src, *dst).map_err(vk_err)?;
            }
        }
    }
    for stage in [Stage::Compute, Stage::Transfer] {
        rec.barrier(stage, Stage::Host).map_err(vk_err)?;
    }
    Ok(())
}

fn collect_retained_buffers(ops: &[WgpuCapturedOp]) -> Vec<Arc<dyn DeviceBuffer>> {
    let mut seen = HashSet::new();
    let mut retained = Vec::new();
    for op in ops {
        match op {
            WgpuCapturedOp::Dispatch { bindings, .. } => {
                for slice in bindings {
                    if seen.insert(slice.buffer.handle().0) {
                        retained.push(Arc::clone(&slice.buffer));
                    }
                }
            }
            WgpuCapturedOp::Copy { src, dst } => {
                for slice in [src, dst] {
                    if seen.insert(slice.buffer.handle().0) {
                        retained.push(Arc::clone(&slice.buffer));
                    }
                }
            }
            WgpuCapturedOp::Barrier { .. } => {}
        }
    }
    retained
}

impl WgpuCapturedStep {
    /// Number of compute dispatches contained in this captured step.
    #[must_use]
    pub(super) const fn recorded_dispatches(&self) -> usize {
        self.dispatch_count
    }

    /// Submits the frozen [`gpu_compute::wgpu::WgpuReplayPlan`] (or portable fallback) onto `dev`.
    pub(super) fn execute_captured_ops(
        &self,
        dev: &dyn ComputeDevice,
    ) -> Result<Box<dyn Submission>> {
        match &self.exec {
            WgpuCapturedExec::FrozenPlan { plan, .. } => plan
                .submit()
                .map(|sub| -> Box<dyn Submission> { Box::new(sub) })
                .map_err(vk_err),
            WgpuCapturedExec::PortableOps { ops, push_bytes } => {
                let mut rec = dev.recorder().map_err(vk_err)?;
                record_captured_ops(rec.as_mut(), ops, push_bytes)?;
                rec.submit().map_err(vk_err)
            }
        }
    }
}

fn dispatch_captured_slices(
    rec: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    grid: Dispatch,
    bindings: &[WgpuCapturedSlice],
    push: &[u8],
) -> Result<()> {
    let Some(first) = bindings.first() else {
        return rec.dispatch(kernel, grid, &[], push).map_err(vk_err);
    };
    let count = bindings.len();
    if count <= MAX_BINDINGS_PER_DISPATCH {
        let refs: [BufferRef<'_>; MAX_BINDINGS_PER_DISPATCH] =
            std::array::from_fn(|i| match bindings.get(i) {
                Some(slot) => slot.as_buffer_ref(),
                None => first.as_buffer_ref(),
            });
        let active = refs.get(..count).ok_or_else(err_invalid)?;
        rec.dispatch(kernel, grid, active, push).map_err(vk_err)
    } else {
        let refs: Vec<BufferRef<'_>> = bindings
            .iter()
            .map(WgpuCapturedSlice::as_buffer_ref)
            .collect();
        rec.dispatch(kernel, grid, &refs, push).map_err(vk_err)
    }
}

/// Shared trace accumulator populated by [`WgpuCaptureDevice`] and [`WgpuTracingRecorder`].
#[derive(Debug, Default)]
pub(super) struct WgpuTraceState {
    pub(super) events: Vec<OwnedTraceEvent>,
    pub(super) buffers: HashMap<u64, Arc<dyn DeviceBuffer>>,
    pub(super) kernels: HashMap<u64, KArc>,
    pub(super) dispatch_count: usize,
}

/// Transparent [`ComputeDevice`] proxy recording dispatches, copies, barriers, and transient
/// device allocations during a single `wgpu` capture step while forwarding execution to `inner`.
pub(super) struct WgpuCaptureDevice {
    inner: Arc<dyn ComputeDevice>,
    trace: Arc<Mutex<WgpuTraceState>>,
}

impl fmt::Debug for WgpuCaptureDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuCaptureDevice")
            .field("inner", &self.inner.name())
            .finish_non_exhaustive()
    }
}

impl WgpuCaptureDevice {
    #[must_use]
    pub(super) fn new(inner: Arc<dyn ComputeDevice>) -> Self {
        Self {
            inner,
            trace: Arc::new(Mutex::new(WgpuTraceState::default())),
        }
    }

    pub(super) fn take_trace(&self) -> WgpuTraceState {
        std::mem::take(&mut *lock_unpoisoned(&self.trace))
    }

    fn record_buffer(&self, buf: &Arc<dyn DeviceBuffer>) {
        lock_unpoisoned(&self.trace)
            .buffers
            .insert(buf.handle().0, Arc::clone(buf));
    }

    fn record_kernel(&self, kernel: &KArc) {
        if let Some(uid) = wgpu_pipeline_uid(kernel.as_ref()) {
            lock_unpoisoned(&self.trace)
                .kernels
                .insert(uid, Arc::clone(kernel));
        }
    }
}

impl ComputeDevice for WgpuCaptureDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self.inner.as_any()
    }
    fn backend_kind(&self) -> BackendKind {
        self.inner.backend_kind()
    }
    fn supports_spirv(&self) -> bool {
        self.inner.supports_spirv()
    }
    fn supports_msl(&self) -> bool {
        self.inner.supports_msl()
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        self.inner.memory_usage()
    }
    fn gtt_available_bytes(&self) -> Option<u64> {
        self.inner.gtt_available_bytes()
    }
    fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }
    fn alloc(&self, desc: &BufferDesc) -> core::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buf = self.inner.alloc(desc)?;
        self.record_buffer(&buf);
        Ok(buf)
    }
    fn alloc_with_priority(
        &self,
        desc: &BufferDesc,
        priority: MemoryPriority,
    ) -> core::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buf = self.inner.alloc_with_priority(desc, priority)?;
        self.record_buffer(&buf);
        Ok(buf)
    }
    fn alloc_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> core::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buf = self.inner.alloc_init(desc, data)?;
        self.record_buffer(&buf);
        Ok(buf)
    }
    fn alloc_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> core::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buf = self.inner.alloc_init_with(desc, init)?;
        self.record_buffer(&buf);
        Ok(buf)
    }
    fn alloc_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> core::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buf = self
            .inner
            .alloc_init_chunks(desc, chunk_bytes, init_chunk)?;
        self.record_buffer(&buf);
        Ok(buf)
    }
    fn compile(
        &self,
        spec: &KernelSpec<'_>,
    ) -> core::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        let kernel = self.inner.compile(spec)?;
        self.record_kernel(&kernel);
        Ok(kernel)
    }
    fn recorder(&self) -> core::result::Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(WgpuTracingRecorder {
            inner: self.inner.recorder()?,
            trace: Arc::clone(&self.trace),
        }))
    }
    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> core::result::Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }
    fn poll_read(
        &self,
        ticket: ReadbackTicket,
    ) -> core::result::Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
    fn poll_read_with_waker(
        &self,
        ticket: ReadbackTicket,
        waker: &core::task::Waker,
    ) -> core::result::Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read_with_waker(ticket, waker)
    }
    fn wait_read(&self, ticket: ReadbackTicket) -> core::result::Result<Vec<u8>, DeviceError> {
        self.inner.wait_read(ticket)
    }
}

#[derive(Debug)]
struct WgpuTracingRecorder {
    inner: Box<dyn CommandRecorder>,
    trace: Arc<Mutex<WgpuTraceState>>,
}

impl CommandRecorder for WgpuTracingRecorder {
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> core::result::Result<(), DeviceError> {
        self.inner.dispatch(kernel, grid, bindings, params)?;
        let mut guard = lock_unpoisoned(&self.trace);
        guard.dispatch_count = guard.dispatch_count.saturating_add(1);
        match wgpu_pipeline_uid(kernel) {
            Some(pipeline_id) => {
                let traced_bindings = bindings
                    .iter()
                    .map(TracedBinding::from_buffer_ref)
                    .collect();
                guard.events.push(OwnedTraceEvent::Dispatch {
                    kernel_name: kernel.id().as_str().to_owned(),
                    pipeline_id,
                    grid: [grid.x, grid.y, grid.z],
                    bindings: traced_bindings,
                    push_constants: params.to_vec(),
                });
            }
            None => guard.events.push(OwnedTraceEvent::Unsupported),
        }
        drop(guard);
        Ok(())
    }

    fn dispatch_indirect(
        &mut self,
        kernel: &dyn ComputeKernel,
        bindings: &[BufferRef<'_>],
        params: &[u8],
        indirect: BufferRef<'_>,
    ) -> core::result::Result<(), DeviceError> {
        self.inner
            .dispatch_indirect(kernel, bindings, params, indirect)?;
        let mut guard = lock_unpoisoned(&self.trace);
        guard.dispatch_count = guard.dispatch_count.saturating_add(1);
        guard.events.push(OwnedTraceEvent::Unsupported);
        drop(guard);
        Ok(())
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> core::result::Result<(), DeviceError> {
        self.inner.barrier(src, dst)?;
        if src == Stage::Compute && dst == Stage::Compute {
            lock_unpoisoned(&self.trace)
                .events
                .push(OwnedTraceEvent::ComputeBarrier);
        }
        Ok(())
    }

    fn copy(
        &mut self,
        src: BufferRef<'_>,
        dst: BufferRef<'_>,
    ) -> core::result::Result<(), DeviceError> {
        self.inner.copy(src, dst)?;
        let size_bytes = src.len_bytes.min(dst.len_bytes);
        lock_unpoisoned(&self.trace)
            .events
            .push(OwnedTraceEvent::BufferCopy {
                src_handle: src.buffer.handle().0,
                src_offset_bytes: src.offset_bytes,
                dst_handle: dst.buffer.handle().0,
                dst_offset_bytes: dst.offset_bytes,
                size_bytes,
            });
        Ok(())
    }

    fn reset_in_place(&mut self) -> core::result::Result<bool, DeviceError> {
        let ok = self.inner.reset_in_place()?;
        if ok {
            let mut guard = lock_unpoisoned(&self.trace);
            guard.events.clear();
            guard.dispatch_count = 0;
        }
        Ok(ok)
    }

    fn submit(self: Box<Self>) -> core::result::Result<Box<dyn Submission>, DeviceError> {
        self.inner.submit()
    }

    fn submit_with_timeline_wait(
        self: Box<Self>,
        timeline_semaphore_handle: u64,
        wait_value: u64,
    ) -> core::result::Result<Box<dyn Submission>, DeviceError> {
        self.inner
            .submit_with_timeline_wait(timeline_semaphore_handle, wait_value)
    }
}

/// [`ReplaySink`] assembling a [`WgpuCapturedStep`] from rewritten trace events.
pub(super) struct WgpuReplayBuilder<'a> {
    buffers: &'a HashMap<u64, Arc<dyn DeviceBuffer>>,
    traced_kernels: &'a HashMap<u64, KArc>,
    ops: Vec<WgpuCapturedOp>,
    push_bytes: Vec<u8>,
    dispatch_count: usize,
    missing_buffer: bool,
}

impl<'a> WgpuReplayBuilder<'a> {
    #[must_use]
    pub(super) const fn new(
        buffers: &'a HashMap<u64, Arc<dyn DeviceBuffer>>,
        traced_kernels: &'a HashMap<u64, KArc>,
    ) -> Self {
        Self {
            buffers,
            traced_kernels,
            ops: Vec::new(),
            push_bytes: Vec::new(),
            dispatch_count: 0,
            missing_buffer: false,
        }
    }

    fn resolve_slice(&mut self, b: TracedBinding) -> Option<WgpuCapturedSlice> {
        let Some(buf) = self.buffers.get(&b.buffer_handle) else {
            tracing::debug!(
                handle = b.buffer_handle,
                "wgpu decode replay bailout on unregistered buffer handle"
            );
            self.missing_buffer = true;
            return None;
        };
        Some(WgpuCapturedSlice {
            buffer: Arc::clone(buf),
            offset_bytes: b.offset_bytes,
            len_bytes: b.size_bytes,
        })
    }

    pub(super) fn finish(self, dev: &dyn ComputeDevice) -> Result<Option<WgpuCapturedStep>> {
        if self.missing_buffer || self.dispatch_count == 0 {
            return Ok(None);
        }
        let exec =
            if let Some(wgpu_dev) = dev.as_any().downcast_ref::<gpu_compute::wgpu::WgpuDevice>() {
                let mut rec = wgpu_dev.new_recorder().map_err(vk_err)?;
                record_captured_ops(&mut rec, &self.ops, &self.push_bytes)?;
                let retained = collect_retained_buffers(&self.ops);
                let plan = rec.finish_into_replay_plan().map_err(vk_err)?;
                WgpuCapturedExec::FrozenPlan {
                    plan: Box::new(plan),
                    _retained_buffers: retained,
                }
            } else {
                WgpuCapturedExec::PortableOps {
                    ops: self.ops,
                    push_bytes: self.push_bytes,
                }
            };
        Ok(Some(WgpuCapturedStep {
            exec,
            dispatch_count: self.dispatch_count,
        }))
    }
}

impl ReplaySink for WgpuReplayBuilder<'_> {
    fn barrier_compute(&mut self) -> Result<()> {
        self.ops.push(WgpuCapturedOp::Barrier {
            src: Stage::Compute,
            dst: Stage::Compute,
        });
        Ok(())
    }

    fn copy_buffer_with_barriers(
        &mut self,
        src: TracedBinding,
        dst: TracedBinding,
        size_bytes: u64,
    ) -> Result<()> {
        let s_traced = TracedBinding { size_bytes, ..src };
        let d_traced = TracedBinding { size_bytes, ..dst };
        let (Some(s), Some(d)) = (self.resolve_slice(s_traced), self.resolve_slice(d_traced))
        else {
            return Ok(());
        };
        self.ops.push(WgpuCapturedOp::Barrier {
            src: Stage::Compute,
            dst: Stage::Transfer,
        });
        self.ops.push(WgpuCapturedOp::Copy { src: s, dst: d });
        self.ops.push(WgpuCapturedOp::Barrier {
            src: Stage::Transfer,
            dst: Stage::Compute,
        });
        Ok(())
    }

    fn dispatch(
        &mut self,
        kernel: &KArc,
        grid: Dispatch,
        bindings: &[TracedBinding],
        push_constants: &[u8],
    ) -> Result<()> {
        let mut resolved = Vec::with_capacity(bindings.len());
        for &b in bindings {
            let Some(slice) = self.resolve_slice(b) else {
                return Ok(());
            };
            resolved.push(slice);
        }
        let push_start = self.push_bytes.len();
        self.push_bytes.extend_from_slice(push_constants);
        self.ops.push(WgpuCapturedOp::Dispatch {
            kernel: Arc::clone(kernel),
            grid,
            bindings: resolved,
            push_start,
            push_len: push_constants.len(),
        });
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(())
    }

    fn recorded_dispatches(&self) -> usize {
        if self.missing_buffer {
            0
        } else {
            self.dispatch_count
        }
    }

    fn lookup_traced_kernel(&self, pipeline_id: u64) -> Option<KArc> {
        self.traced_kernels.get(&pipeline_id).cloned()
    }
}

fn reg_raw(map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>, buf: &Arc<dyn DeviceBuffer>) {
    map.entry(buf.handle().0).or_insert_with(|| Arc::clone(buf));
}

fn reg_tb<T: gpu_compute::layout::ShaderType + Send + Sync + 'static>(
    map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>,
    tb: &TypedBuffer<T>,
) {
    reg_raw(map, tb.device_buffer());
}

fn reg_sb(map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>, sb: &QuantScaleBiasBuffers) {
    match sb {
        QuantScaleBiasBuffers::PackedBf16x2(p) => reg_tb(map, p.as_ref()),
        QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
            reg_tb(map, scales);
            reg_tb(map, biases);
        }
        QuantScaleBiasBuffers::Mxfp4ScalesE8m0(scales) => reg_tb(map, scales.as_ref()),
    }
}

fn reg_quant(map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>, q: &DeviceQuantWeights) {
    reg_tb(map, q.w_q.as_ref());
    reg_sb(map, &q.scale_bias);
    for bank in &q.extra_expert_banks {
        reg_tb(map, bank.w_q.as_ref());
        reg_sb(map, &bank.scale_bias);
    }
}

fn reg_lora(map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>, opt: Option<&DeviceLoraWeights>) {
    if let Some(l) = opt {
        reg_tb(map, l.lora_a.as_ref());
        reg_tb(map, &l.lora_b);
    }
}

fn reg_dense_mlp(map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>, d: &DenseWeights) {
    for q in [&d.gate, &d.up, &d.down] {
        reg_quant(map, q);
    }
    if let Some(ref gu) = d.gate_up {
        reg_quant(map, gu);
    }
    for l in [
        d.gate_lora.as_ref(),
        d.up_lora.as_ref(),
        d.down_lora.as_ref(),
    ] {
        reg_lora(map, l);
    }
}

fn reg_moe_mlp(map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>, m: &MoeWeights) {
    reg_tb(map, &m.router_gate);
    reg_tb(map, &m.expert_bias);
    for b in [
        &m.router_bias,
        &m.shared_expert_gate,
        &m.experts_gate_bias,
        &m.experts_up_bias,
        &m.experts_down_bias,
    ]
    .into_iter()
    .flatten()
    {
        reg_tb(map, b);
    }
    for q in [
        &m.shared_gate,
        &m.shared_up,
        &m.shared_down,
        &m.experts_gate,
        &m.experts_up,
        &m.experts_down,
    ] {
        reg_quant(map, q);
    }
    if let Some(ref sgu) = m.shared_gate_up {
        reg_quant(map, sgu);
    }
}

fn reg_gemma4(map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>, gw: &Gemma4Weights) {
    reg_tb(map, &gw.ones_head_norm);
    if let Some(ref ple) = gw.ple {
        if let Some(ref et) = ple.embed_tokens_per_layer {
            reg_quant(map, et);
        }
        reg_quant(map, &ple.per_layer_model_projection);
        reg_tb(map, &ple.per_layer_projection_norm);
    }
    for lw in gw.layers.iter().flatten() {
        reg_tb(map, &lw.pre_feedforward_norm);
        reg_tb(map, &lw.post_feedforward_norm);
        reg_tb(map, &lw.rope_inv_freqs);
        for q in [&lw.per_layer_input_gate, &lw.per_layer_projection]
            .into_iter()
            .flatten()
        {
            reg_quant(map, q);
        }
        for b in [
            &lw.post_per_layer_input_norm,
            &lw.q_bias,
            &lw.k_bias,
            &lw.v_bias,
        ]
        .into_iter()
        .flatten()
        {
            reg_tb(map, b);
        }
    }
}

fn reg_norm_gate(
    map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>,
    gate: Option<&flm_model::modules::norm::GpuLowRankNormGate>,
) {
    if let Some(g) = gate {
        reg_tb(map, &g.gate_up);
        reg_tb(map, &g.gate_down);
    }
}

fn reg_layer_weights(
    map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>,
    lw: &flm_model::model::graph_weights::LayerWeights,
) {
    reg_tb(map, &lw.input_norm);
    reg_norm_gate(map, lw.input_norm_gate.as_ref());
    if let Some(ref post_sa) = lw.post_self_attn_norm {
        reg_tb(map, post_sa);
    }
    reg_norm_gate(map, lw.post_self_attn_norm_gate.as_ref());
    reg_tb(map, &lw.post_attention_norm);
    reg_norm_gate(map, lw.post_attention_norm_gate.as_ref());
    if let Some(ref post_ffn) = lw.post_feedforward_norm {
        reg_tb(map, post_ffn);
    }
    reg_norm_gate(map, lw.post_feedforward_norm_gate.as_ref());
    match &lw.attention {
        AttentionWeights::Mla(mla) => {
            for q in [&mla.q_a, &mla.q_b, &mla.kv_a, &mla.dense] {
                reg_quant(map, q);
            }
            for q in [&mla.q_kv_a, &mla.g].into_iter().flatten() {
                reg_quant(map, q);
            }
            reg_tb(map, &mla.q_a_norm);
            reg_norm_gate(map, mla.q_a_norm_gate.as_ref());
            reg_tb(map, &mla.kv_a_norm);
            reg_norm_gate(map, mla.kv_a_norm_gate.as_ref());
            if let Some(dense) = mla.kv_b_dense.get() {
                reg_tb(map, dense);
            }
            if let Some(ref kv_b) = mla.kv_b {
                reg_tb(map, kv_b.w_q.as_ref());
                reg_tb(map, kv_b.packed_sb.as_ref());
            }
            for l in [
                mla.q_b_lora.as_ref(),
                mla.g_lora.as_ref(),
                mla.dense_lora.as_ref(),
            ] {
                reg_lora(map, l);
            }
        }
        AttentionWeights::Kda(kda) => {
            for q in [&kda.q, &kda.k, &kda.v, &kda.f, &kda.b, &kda.g, &kda.o] {
                reg_quant(map, q);
            }
            if let Some(ref ip) = kda.in_proj {
                reg_quant(map, ip);
            }
            for b in [
                &kda.q_conv,
                &kda.k_conv,
                &kda.v_conv,
                &kda.a_log,
                &kda.dt_bias,
                &kda.o_norm,
            ] {
                reg_tb(map, b);
            }
            for l in [
                kda.q_lora.as_ref(),
                kda.k_lora.as_ref(),
                kda.v_lora.as_ref(),
                kda.f_lora.as_ref(),
                kda.b_lora.as_ref(),
                kda.g_lora.as_ref(),
                kda.o_lora.as_ref(),
            ] {
                reg_lora(map, l);
            }
        }
        AttentionWeights::Gqa(gqa) => {
            for q in [&gqa.q, &gqa.k, &gqa.v, &gqa.o] {
                reg_quant(map, q);
            }
            if let Some(ref qkv) = gqa.qkv {
                reg_quant(map, qkv);
            }
            for b in [&gqa.q_norm, &gqa.k_norm, &gqa.o_bias, &gqa.attn_sinks]
                .into_iter()
                .flatten()
            {
                reg_tb(map, b);
            }
            for l in [
                gqa.q_lora.as_ref(),
                gqa.k_lora.as_ref(),
                gqa.v_lora.as_ref(),
                gqa.o_lora.as_ref(),
            ] {
                reg_lora(map, l);
            }
        }
    }
    match &lw.mlp {
        MlpWeights::Dense(d) => reg_dense_mlp(map, d),
        MlpWeights::Moe(m) => reg_moe_mlp(map, m),
    }
}

fn reg_graph_weights(map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>, weights: &GraphWeights) {
    reg_tb(map, weights.final_norm());
    reg_norm_gate(map, weights.final_norm_gate());
    reg_quant(map, weights.lm_head());
    reg_lora(map, weights.lm_head_lora());
    if let Some(we) = weights.word_embeddings() {
        reg_quant(map, we);
    }
    reg_tb(map, weights.zero_index());
    reg_tb(map, weights.dummy_clip_counter());
    if let Some(gw) = weights.gemma4() {
        reg_gemma4(map, gw);
    }
    for idx in 0..weights.layer_count() {
        match weights.layer(LayerIdx::new(idx)) {
            Ok(lw) => reg_layer_weights(map, lw),
            Err(err) => {
                tracing::trace!(layer = idx, error = %err, "skipping inactive layer in wgpu replay buffer table");
            }
        }
    }
}

fn reg_ple_scratch(
    map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>,
    ps: &Gemma4DecodePleSessionScratch,
) {
    reg_tb(map, &ps.token_id_buf);
    reg_tb(map, &ps.embed_h_buf);
    reg_tb(map, &ps.ple_tok_buf);
    reg_tb(map, &ps.ple_proj_buf);
    reg_tb(map, &ps.ple_gate_buf);
}

/// Inputs indexed into the handle -> `Arc<dyn DeviceBuffer>` table after a `wgpu` capture pass.
pub(super) struct WgpuBufferTableInputs<'a> {
    pub(super) context: &'a Arc<dyn ComputeDevice>,
    pub(super) state: &'a SessionState,
    pub(super) gpu: &'a GpuDecodeState,
    pub(super) sbuf: &'a TypedBuffer<u32>,
    pub(super) aux: &'a ReplayAuxScratch,
    pub(super) ple_scratch: Option<&'a Gemma4DecodePleSessionScratch>,
    pub(super) events: &'a [OwnedTraceEvent],
}

/// Builds the complete buffer lookup table covering static weights, session state, scratch regions,
/// replay step/aux buffers, and any transient buffers allocated during `wgpu` trace capture.
pub(super) fn populate_wgpu_buffer_table(
    map: &mut HashMap<u64, Arc<dyn DeviceBuffer>>,
    inp: &WgpuBufferTableInputs<'_>,
) {
    reg_tb(map, inp.sbuf);
    inp.aux.register_device_buffers(&mut |b| reg_raw(map, b));
    if let Some(ps) = inp.ple_scratch {
        reg_ple_scratch(map, ps);
    }
    if let Some(sp) = inp.state.slot_pool.as_ref()
        && let Some(buf) = sp.device_buffer()
    {
        reg_raw(map, buf);
    }
    let g = inp.gpu;
    for b in [
        &g.h_buf,
        &g.out_logits_buf,
        &g.router.weights,
        &g.router_resident_weights,
        &g.router_missing_weights,
        &g.h_a_checkpoint_buf,
    ] {
        reg_tb(map, b);
    }
    for b in [
        &g.arena,
        &g.router.indices,
        &g.router_resident_indices,
        &g.router_missing_indices,
        &g.clip_counter_buf,
        &g.in_token_id_buf,
        &g.out_token_id_buf,
        &g.expert_to_slot_buf,
        &g.history_tokens_buf,
        &g.router_slots_buf,
        &g.router_masks_buf,
        &g.device_token_state_buf,
        &g.token_routing_summary_buf,
        &g.window_miss_mask_buf,
        &g.moe_topk_idx,
        &g.prev_token_topk_idx,
    ] {
        reg_tb(map, b);
    }
    if let Some(ref pre) = g.prerouter {
        for b in [
            &pre.next_predicted_indices_buf,
            &pre.cur_predicted_indices_buf,
            &pre.teacher_topk_buf,
        ] {
            reg_tb(map, b);
        }
        for b in [
            &pre.next_predicted_weights_buf,
            &pre.cur_predicted_weights_buf,
        ] {
            reg_tb(map, b);
        }
    }
    if let Some(ref cas) = g.residual_gate_cascade {
        reg_tb(map, &cas.out_top_m_early_buf);
    }
    reg_graph_weights(map, &g.weights);
    for ls in &inp.state.model_state.layers {
        match ls {
            LayerState::Mla(mc) => {
                if let Some(ref b) = mc.device_buffer {
                    reg_tb(map, b.as_ref());
                }
                if let Some(ref kb) = mc.device_indexer_k_buf {
                    reg_tb(map, kb.as_ref());
                }
            }
            LayerState::Gqa(gc) => {
                if let Some(ref b) = gc.device_buffer {
                    reg_tb(map, b.as_ref());
                }
            }
            LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                for b in [
                    &conv_q.device_buffer,
                    &conv_k.device_buffer,
                    &conv_v.device_buffer,
                ]
                .into_iter()
                .flatten()
                {
                    reg_tb(map, b.as_ref());
                }
                if let Some(ref b) = ssm.device_state {
                    reg_tb(map, b.as_ref());
                }
            }
            LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
        }
    }
    let mut missing: HashSet<u64> = HashSet::new();
    for ev in inp.events {
        match ev {
            OwnedTraceEvent::Dispatch { bindings, .. } => {
                for b in bindings {
                    if !map.contains_key(&b.buffer_handle) {
                        missing.insert(b.buffer_handle);
                    }
                }
            }
            OwnedTraceEvent::BufferCopy {
                src_handle,
                dst_handle,
                size_bytes,
                ..
            } if *size_bytes > 0 => {
                for &h in [src_handle, dst_handle] {
                    if !map.contains_key(&h) {
                        missing.insert(h);
                    }
                }
            }
            OwnedTraceEvent::ComputeBarrier
            | OwnedTraceEvent::BufferCopy { .. }
            | OwnedTraceEvent::Unsupported => {}
        }
    }
    missing.retain(|&handle| {
        if let Some(buf) = gpu_compute::wgpu::lookup_live_wgpu_buffer(handle) {
            reg_raw(map, &buf);
            false
        } else {
            true
        }
    });
    for ordinal in 0..MAX_SCRATCH_REGION_ORDINALS {
        if missing.is_empty() {
            break;
        }
        match g.scratch_regions.region_view(
            inp.context,
            ordinal,
            ScratchRegion::SampleStage1Vals,
            1,
        ) {
            Ok(view) => {
                let raw = view.device_buffer();
                missing.remove(&raw.handle().0);
                reg_raw(map, raw);
            }
            Err(err) => {
                tracing::debug!(ordinal, error = %err, "scratch region lookup stopped during wgpu replay capture");
                break;
            }
        }
    }
}

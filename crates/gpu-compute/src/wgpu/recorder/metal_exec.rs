//! Shared-queue native Apple Metal dispatch batching, `O(1)` RAW/WAW/WAR barrier synthesis,
//! and tail `MTLCommandBuffer` completion synchronization for [`super::WgpuCommandRecorder`] (`L196.B`).

use std::sync::Arc;

use super::{WrittenHandles, check_buffer_ref_bounds, replay::PassHandleSet};
use crate::{
    buffer::BufferRef,
    dispatch::Dispatch,
    error::DeviceError,
    metal::{
        MetalComputeKernel, MetalIndirectCommandBatch, MetalIndirectDispatchEntry,
        MtlCommandBufferHandle, MtlCommandQueueHandle, WgpuMetalBufferHandle,
        export_wgpu_metal_buffer,
    },
    recorder::{CommandRecorder, Submission},
    wgpu::{buffer::WgpuBuffer, submission::WgpuSubmission},
};

const ERR_NON_WGPU_METAL_BUFFER: &str =
    "buffer bound to native Metal dispatch on WgpuCommandRecorder is not a WgpuBuffer";
const ERR_METAL_BUFFER_EXPORT: &str =
    "failed to export WgpuBuffer slice as zero-copy MTLBuffer for native Metal dispatch";
const ERR_METAL_QUEUE_MISMATCH: &str =
    "MetalComputeKernel queue does not match WgpuDevice's exported MTLCommandQueue";

/// `O(1)` buffer hazard tracker for consecutive native Apple Metal dispatches (`L196.B`).
///
/// Emits `MTLBarrierScopeBuffers` strictly when a true `RAW`, `WAW`, or `WAR` dependency exists
/// inside a coalesced `MTLComputeCommandEncoder`.
#[derive(Debug, Default, Clone)]
pub struct MetalHazardTracker {
    pending_reads: PassHandleSet,
    pending_writes: PassHandleSet,
    forced_barrier: bool,
    has_prior_dispatch: bool,
}

impl MetalHazardTracker {
    /// Creates an empty hazard tracker with zero heap allocation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending_reads: PassHandleSet::new(),
            pending_writes: PassHandleSet::new(),
            forced_barrier: false,
            has_prior_dispatch: false,
        }
    }

    /// Resets accumulated read/write sets at a command-buffer boundary.
    pub fn clear(&mut self) {
        self.pending_reads.clear();
        self.pending_writes.clear();
        self.forced_barrier = false;
        self.has_prior_dispatch = false;
    }

    /// Forces the next dispatch in the current encoder to emit `MTLBarrierScopeBuffers` (for
    /// example after an explicit `CommandRecorder::barrier`).
    pub const fn force_next_barrier(&mut self) {
        if self.has_prior_dispatch {
            self.forced_barrier = true;
        }
    }

    /// Evaluates whether a dispatch accessing `(reads, writes)` requires `MTLBarrierScopeBuffers`
    /// against previously unbarriered dispatches, updating tracker state in `O(|reads| + |writes|)`.
    ///
    /// Detects **RAW** (`reads ∩ pending_writes`), **WAW** (`writes ∩ pending_writes`), and
    /// **WAR** (`writes ∩ pending_reads`) hazards. When a barrier fires, all earlier accesses are
    /// ordered before this dispatch, so the pending sets reset to `(reads, writes)`.
    #[must_use]
    pub fn record_dispatch(&mut self, reads: &[u64], writes: &[u64]) -> bool {
        if !self.has_prior_dispatch {
            self.has_prior_dispatch = true;
            self.forced_barrier = false;
            self.pending_reads.insert_slice(reads);
            self.pending_writes.insert_slice(writes);
            return false;
        }
        let read_after_write = self.pending_writes.contains_any(reads);
        let write_after_write = self.pending_writes.contains_any(writes);
        let write_after_read = self.pending_reads.contains_any(writes);
        let needs_barrier =
            self.forced_barrier || read_after_write || write_after_write || write_after_read;
        if needs_barrier {
            self.pending_reads.clear();
            self.pending_writes.clear();
            self.forced_barrier = false;
        }
        self.pending_reads.insert_slice(reads);
        self.pending_writes.insert_slice(writes);
        needs_barrier
    }
}

/// Single validated native Apple Metal dispatch recorded in [`super::WgpuCommandRecorder`] (`L196.B`).
#[derive(Debug)]
pub(super) struct RecordedMetalOp {
    pub(super) queue: MtlCommandQueueHandle,
    pub(super) entry: MetalIndirectDispatchEntry,
    /// Retains any zero-copy `newBufferWithBytesNoCopy` wrappers for the lifetime of the batch.
    pub(super) owned_exports: Arc<[WgpuMetalBufferHandle]>,
    pub(super) read_handles: WrittenHandles,
    pub(super) write_handles: WrittenHandles,
}

impl RecordedMetalOp {
    pub(super) fn from_kernel_and_wgpu_bindings(
        device: &::wgpu::Device,
        expected_queue: Option<MtlCommandQueueHandle>,
        kernel: &MetalComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        writable_mask: u32,
        params: &[u8],
    ) -> Result<Option<Self>, DeviceError> {
        if let Some(dev_queue) = expected_queue
            && kernel.mtl_command_queue() != dev_queue
        {
            return Err(DeviceError::ExecutionFailed {
                reason: ERR_METAL_QUEUE_MISMATCH.to_owned(),
            });
        }
        let kernel_push =
            usize::try_from(kernel.push_constant_size()).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
        if kernel_push > 0 && params.len() > kernel_push {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: kernel_push,
            });
        }
        for b in bindings {
            check_buffer_ref_bounds(b)?;
        }
        if grid.is_empty() {
            return Ok(None);
        }

        let mut mtl_bindings = Vec::with_capacity(bindings.len());
        let mut owned_exports = Vec::with_capacity(bindings.len());
        let mut read_handles = WrittenHandles::empty();
        let mut write_handles = WrittenHandles::empty();

        for (idx, b) in bindings.iter().enumerate() {
            let wgpu_buf = b
                .buffer
                .as_any()
                .downcast_ref::<WgpuBuffer>()
                .ok_or_else(|| DeviceError::Backend {
                    message: ERR_NON_WGPU_METAL_BUFFER.to_owned(),
                })?;
            wgpu_buf.ensure_wgpu_init_tracker_initialized()?;
            let exported = export_wgpu_metal_buffer(
                device,
                wgpu_buf.raw_buffer(),
                b.offset_bytes,
                b.len_bytes,
            )
            .ok_or_else(|| DeviceError::ExecutionFailed {
                reason: format!(
                    "{ERR_METAL_BUFFER_EXPORT} at index {idx} (offset={}, len={})",
                    b.offset_bytes, b.len_bytes
                ),
            })?;
            mtl_bindings.push(exported.as_binding());
            owned_exports.push(exported);
            let handle = b.buffer.handle().0;
            let is_write = idx < u32::BITS as usize && ((writable_mask >> idx) & 1) != 0;
            if is_write {
                write_handles.push(handle);
            } else {
                read_handles.push(handle);
            }
        }

        let mut single = MetalIndirectCommandBatch::with_capacity(1);
        single.push_dispatch_with_barrier(kernel, grid, &mtl_bindings, params, false)?;
        let Some(entry) = single.entries().first().cloned() else {
            return Ok(None);
        };
        Ok(Some(Self {
            queue: kernel.mtl_command_queue(),
            entry,
            owned_exports: Arc::from(owned_exports),
            read_handles,
            write_handles,
        }))
    }

    pub(super) fn from_prebuilt_entry(
        queue: MtlCommandQueueHandle,
        entry: MetalIndirectDispatchEntry,
        force_conservative_hazard: bool,
    ) -> Self {
        let mut read_handles = WrittenHandles::empty();
        let mut write_handles = WrittenHandles::empty();
        if force_conservative_hazard {
            // Sentinel handle `0` ensures back-to-back prebuilt entries honor their barrier flag.
            read_handles.push(0);
            write_handles.push(0);
        }
        Self {
            queue,
            entry,
            owned_exports: Arc::from([]),
            read_handles,
            write_handles,
        }
    }
}

/// Coalesced sequence of consecutive [`RecordedMetalOp`] entries targeting one `MTLCommandQueue`
/// and submitted as a single `MTLCommandBuffer` + `MTLComputeCommandEncoder` (`L196.B`).
#[derive(Debug)]
pub(super) struct RecordedMetalBatch {
    queue: MtlCommandQueueHandle,
    batch: MetalIndirectCommandBatch,
    owned_exports: Vec<Arc<[WgpuMetalBufferHandle]>>,
}

impl RecordedMetalBatch {
    pub(super) const fn empty() -> Self {
        Self {
            queue: MtlCommandQueueHandle::from_raw(core::ptr::null_mut()),
            batch: MetalIndirectCommandBatch::new(),
            owned_exports: Vec::new(),
        }
    }

    pub(super) const fn is_empty(&self) -> bool {
        self.batch.is_empty()
    }

    pub(super) fn can_coalesce_queue(&self, queue: MtlCommandQueueHandle) -> bool {
        self.batch.is_empty() || self.queue == queue
    }

    pub(super) const fn take(&mut self) -> Self {
        core::mem::replace(self, Self::empty())
    }

    pub(super) fn push_op(
        &mut self,
        op: RecordedMetalOp,
        hazards: &mut MetalHazardTracker,
    ) -> Result<(), DeviceError> {
        if self.batch.is_empty() {
            self.queue = op.queue;
        }
        let hazard_barrier =
            hazards.record_dispatch(op.read_handles.as_slice(), op.write_handles.as_slice());
        let barrier_before = hazard_barrier || op.entry.requires_barrier_before();
        self.batch
            .push_raw_entry(crate::metal::indirect_batch::RawMetalDispatchSpec {
                kernel_id: crate::kernel::KernelId::new("wgpu_metal_native"),
                pipeline_state: op.entry.pipeline_state,
                workgroup_size: op.entry.workgroup_size,
                push_constant_size: op.entry.push_constant_size,
                grid: op.entry.grid,
                buffers: &op.entry.buffers,
                push_constants: &op.entry.push_constants,
                barrier_before,
            })?;
        if !op.owned_exports.is_empty() {
            self.owned_exports.push(op.owned_exports);
        }
        Ok(())
    }

    pub(super) fn drain_owned_exports(&mut self) -> Vec<Arc<[WgpuMetalBufferHandle]>> {
        core::mem::take(&mut self.owned_exports)
    }

    pub(super) fn submit_async(&self) -> Result<Option<MtlCommandBufferHandle>, DeviceError> {
        let handle = self.batch.submit_async(self.queue)?;
        tracing::trace!(
            dispatches = self.batch.len(),
            barriers = self.batch.barrier_count(),
            exported_sets = self.owned_exports.len(),
            "submitted coalesced native Metal batch on shared wgpu queue"
        );
        Ok(handle)
    }
}

/// [`Submission`] wrapper awaiting both the `wgpu` queue timeline and the final committed
/// `MTLCommandBuffer` when a `MetalNative` segment ended a recorded command stream (`L196.B`).
#[derive(Debug)]
pub(super) struct MetalOrderedSubmission {
    inner: WgpuSubmission,
    tail_metal_cmd_buf: MtlCommandBufferHandle,
    /// Retains zero-copy exported `MTLBuffer` views until GPU execution finishes.
    _retained_exports: Vec<Arc<[WgpuMetalBufferHandle]>>,
}

impl MetalOrderedSubmission {
    pub(super) const fn new(
        inner: WgpuSubmission,
        tail_metal_cmd_buf: MtlCommandBufferHandle,
        retained_exports: Vec<Arc<[WgpuMetalBufferHandle]>>,
    ) -> Self {
        Self {
            inner,
            tail_metal_cmd_buf,
            _retained_exports: retained_exports,
        }
    }
}

impl Submission for MetalOrderedSubmission {
    fn wait(&mut self) -> Result<(), DeviceError> {
        self.inner.wait()?;
        self.tail_metal_cmd_buf.wait_until_completed()
    }

    fn is_complete(&self) -> Result<bool, DeviceError> {
        Ok(self.inner.is_complete()? && self.tail_metal_cmd_buf.is_completed())
    }

    fn recycle(self: Box<Self>) -> Result<Option<Box<dyn CommandRecorder>>, DeviceError> {
        Box::new(self.inner).recycle()
    }

    fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        self.inner.timestamp_results_ms()
    }
}

pub(super) struct EncodedRecorderStream {
    pub(super) final_cmd_buffer: ::wgpu::CommandBuffer,
    pub(super) intermediate_submissions: Vec<::wgpu::SubmissionIndex>,
    pub(super) tail_metal_cmd_buf: Option<MtlCommandBufferHandle>,
    pub(super) retained_metal_exports: Vec<Arc<[WgpuMetalBufferHandle]>>,
    pub(super) timestamp_readback: Option<super::timestamps::WgpuTimestampReadback>,
}

struct LiveStreamEncoder<'a> {
    device: &'a ::wgpu::Device,
    queue: &'a ::wgpu::Queue,
    uniform_bindings: &'a [(::wgpu::BindGroup, u32)],
    encoder: ::wgpu::CommandEncoder,
    pass: Option<::wgpu::ComputePass<'static>>,
    active_pipeline_uid: Option<u64>,
    active_uniform_slot: Option<(usize, u32)>,
    written_handles: PassHandleSet,
    indirect_handles: PassHandleSet,
    pass_count: usize,
    uniform_idx: usize,
    encoder_has_ops: bool,
    intermediate_submissions: Vec<::wgpu::SubmissionIndex>,
    pending_metal: RecordedMetalBatch,
    metal_hazards: MetalHazardTracker,
    retained_metal_exports: Vec<Arc<[WgpuMetalBufferHandle]>>,
    tail_metal_cmd_buf: Option<MtlCommandBufferHandle>,
    timestamps: Option<super::timestamps::WgpuTimestampPassTracker>,
}

impl<'a> LiveStreamEncoder<'a> {
    fn new(
        device: &'a ::wgpu::Device,
        queue: &'a ::wgpu::Queue,
        uniform_bindings: &'a [(::wgpu::BindGroup, u32)],
        timestamps: Option<super::timestamps::WgpuTimestampPassTracker>,
    ) -> Self {
        let encoder = device.create_command_encoder(&::wgpu::CommandEncoderDescriptor {
            label: Some("wgpu_recorded_commands"),
        });
        Self {
            device,
            queue,
            uniform_bindings,
            encoder,
            pass: None,
            active_pipeline_uid: None,
            active_uniform_slot: None,
            written_handles: PassHandleSet::new(),
            indirect_handles: PassHandleSet::new(),
            pass_count: 0,
            uniform_idx: 0,
            encoder_has_ops: false,
            intermediate_submissions: Vec::new(),
            pending_metal: RecordedMetalBatch::empty(),
            metal_hazards: MetalHazardTracker::new(),
            retained_metal_exports: Vec::new(),
            tail_metal_cmd_buf: None,
            timestamps,
        }
    }

    #[inline]
    fn close_pass(&mut self) {
        if self.pass.take().is_some()
            && let Some(ref mut ts) = self.timestamps
        {
            ts.on_pass_closed();
        }
        self.active_pipeline_uid = None;
        self.active_uniform_slot = None;
        self.written_handles.clear();
        self.indirect_handles.clear();
    }

    fn flush_encoder(&mut self, submit_empty_fence: bool) {
        if self.encoder_has_ops {
            let next = self
                .device
                .create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                    label: Some("wgpu_recorded_commands"),
                });
            let finished = core::mem::replace(&mut self.encoder, next).finish();
            self.intermediate_submissions
                .push(self.queue.submit(Some(finished)));
            self.pass_count = 0;
            self.encoder_has_ops = false;
        } else if submit_empty_fence {
            self.intermediate_submissions.push(self.queue.submit(None));
        }
    }

    fn flush_encoder_if_full(&mut self) {
        if self.pass_count >= super::MAX_COMPUTE_PASSES_PER_ENCODER {
            self.flush_encoder(false);
        }
    }

    fn flush_metal_if_pending(&mut self) -> Result<(), DeviceError> {
        if !self.pending_metal.is_empty() {
            let cb = self.pending_metal.submit_async()?;
            self.retained_metal_exports
                .extend(self.pending_metal.drain_owned_exports());
            let _cleared = self.pending_metal.take();
            self.metal_hazards.clear();
            self.tail_metal_cmd_buf = cb;
        }
        Ok(())
    }

    #[inline]
    fn begin_dispatch(
        &mut self,
        pipeline_uid: u64,
        pipeline: &::wgpu::ComputePipeline,
        bind_group_0: &::wgpu::BindGroup,
        has_uniform: bool,
        written: &[u64],
    ) {
        self.encoder_has_ops = true;
        let pass_count = &mut self.pass_count;
        let active_pipe = &mut self.active_pipeline_uid;
        let active_uni = &mut self.active_uniform_slot;
        let enc = &mut self.encoder;
        let timestamps = &mut self.timestamps;
        let p = self.pass.get_or_insert_with(|| {
            *pass_count += 1;
            *active_pipe = None;
            *active_uni = None;
            let timestamp_writes = timestamps
                .as_mut()
                .and_then(super::timestamps::WgpuTimestampPassTracker::begin_pass_writes);
            enc.begin_compute_pass(&::wgpu::ComputePassDescriptor {
                label: Some("wgpu_compute_pass"),
                timestamp_writes,
            })
            .forget_lifetime()
        });
        self.written_handles.insert_slice(written);
        if *active_pipe != Some(pipeline_uid) {
            p.set_pipeline(pipeline);
            *active_pipe = Some(pipeline_uid);
        }
        p.set_bind_group(0, bind_group_0, &[]);
        if has_uniform {
            if let Some((bg1, offset)) = self.uniform_bindings.get(self.uniform_idx) {
                let unchanged = active_uni
                    .and_then(|(prev_idx, prev_off)| {
                        (prev_off == *offset)
                            .then(|| self.uniform_bindings.get(prev_idx))
                            .flatten()
                            .map(|(prev_bg, _)| prev_bg == bg1)
                    })
                    .unwrap_or(false);
                if !unchanged {
                    p.set_bind_group(1, bg1, &[*offset]);
                    *active_uni = Some((self.uniform_idx, *offset));
                }
            }
            self.uniform_idx += 1;
        }
    }
}

pub(super) fn encode_recorded_ops_stream(
    device: &Arc<::wgpu::Device>,
    queue: &::wgpu::Queue,
    ops: &mut Vec<super::RecordedOp>,
    uniform_bindings: &[(::wgpu::BindGroup, u32)],
    timestamp_labels: Vec<String>,
) -> Result<EncodedRecorderStream, DeviceError> {
    let ts_tracker = if timestamp_labels.is_empty() {
        None
    } else {
        let splits = ops
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    super::RecordedOp::Timestamp { .. }
                        | super::RecordedOp::Copy { .. }
                        | super::RecordedOp::DispatchIndirect { .. }
                )
            })
            .count();
        Some(super::timestamps::WgpuTimestampPassTracker::new(
            device.as_ref(),
            timestamp_labels,
            splits.saturating_add(1),
        ))
    };
    let mut st = LiveStreamEncoder::new(device.as_ref(), queue, uniform_bindings, ts_tracker);
    for op in ops.drain(..) {
        match op {
            super::RecordedOp::Dispatch {
                pipeline_uid,
                pipeline,
                bind_group_0,
                uniform_span,
                written_handles,
                workgroups,
            } => {
                st.flush_metal_if_pending()?;
                st.tail_metal_cmd_buf = None;
                if st.pass.is_some() && st.indirect_handles.contains_any(written_handles.as_slice())
                {
                    st.close_pass();
                    st.flush_encoder_if_full();
                }
                st.begin_dispatch(
                    pipeline_uid,
                    &pipeline,
                    &bind_group_0,
                    uniform_span.is_some(),
                    written_handles.as_slice(),
                );
                if let Some(ref mut p) = st.pass {
                    p.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
                }
            }
            super::RecordedOp::DispatchIndirect {
                pipeline_uid,
                pipeline,
                bind_group_0,
                uniform_span,
                written_handles,
                indirect_buffer,
                indirect_handle,
                indirect_offset,
            } => {
                st.flush_metal_if_pending()?;
                st.tail_metal_cmd_buf = None;
                if st.pass.is_some()
                    && (st.written_handles.contains(indirect_handle)
                        || st.indirect_handles.contains_any(written_handles.as_slice()))
                {
                    st.close_pass();
                    st.flush_encoder_if_full();
                }
                let _ins = st.indirect_handles.insert(indirect_handle);
                st.begin_dispatch(
                    pipeline_uid,
                    &pipeline,
                    &bind_group_0,
                    uniform_span.is_some(),
                    written_handles.as_slice(),
                );
                if let Some(ref mut p) = st.pass {
                    p.dispatch_workgroups_indirect(&indirect_buffer, indirect_offset);
                }
            }
            super::RecordedOp::Copy {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                st.flush_metal_if_pending()?;
                st.tail_metal_cmd_buf = None;
                st.close_pass();
                st.encoder
                    .copy_buffer_to_buffer(&src, src_offset, &dst, dst_offset, size);
                st.encoder_has_ops = true;
                st.flush_encoder_if_full();
            }
            super::RecordedOp::Barrier { src, dst } => {
                tracing::trace!("execution barrier: stage {src:?} -> {dst:?}");
                if !st.pending_metal.is_empty() {
                    st.metal_hazards.force_next_barrier();
                } else if src != crate::recorder::Stage::Compute
                    || dst != crate::recorder::Stage::Compute
                {
                    st.close_pass();
                    st.flush_encoder_if_full();
                }
            }
            super::RecordedOp::MetalNative(metal_op) => {
                if st.pending_metal.is_empty() {
                    st.close_pass();
                    st.flush_encoder(true);
                } else if !st.pending_metal.can_coalesce_queue(metal_op.queue) {
                    st.flush_metal_if_pending()?;
                }
                st.pending_metal.push_op(metal_op, &mut st.metal_hazards)?;
            }
            super::RecordedOp::Timestamp { logical_idx } => {
                let pass_was_open = st.pass.is_some();
                if pass_was_open {
                    st.close_pass();
                    st.flush_encoder_if_full();
                }
                if let Some(ref mut ts) = st.timestamps {
                    ts.on_timestamp(logical_idx, pass_was_open);
                }
            }
        }
    }
    st.close_pass();
    st.flush_metal_if_pending()?;
    let timestamp_readback = st.timestamps.take().map(|ts| {
        st.encoder_has_ops = true;
        ts.finish(device, &mut st.encoder, queue.get_timestamp_period())
    });
    Ok(EncodedRecorderStream {
        final_cmd_buffer: st.encoder.finish(),
        intermediate_submissions: st.intermediate_submissions,
        tail_metal_cmd_buf: st.tail_metal_cmd_buf,
        retained_metal_exports: st.retained_metal_exports,
        timestamp_readback,
    })
}

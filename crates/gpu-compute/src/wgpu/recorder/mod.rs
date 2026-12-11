//! Command recorder implementation for batching compute dispatches, memory copies, shared-queue
//! native Apple Metal batches, and zero-churn replay plans (`L196.B`).

mod metal_exec;
mod replay;
pub(crate) mod timestamps;

use core::fmt;
use std::sync::Arc;

pub use metal_exec::MetalHazardTracker;
use metal_exec::{MetalOrderedSubmission, RecordedMetalOp};
pub use replay::{PassHandleSet, WgpuReplayPlan};

use super::{
    bind_group::BindGroupCache,
    buffer::WgpuBuffer,
    kernel::WgpuKernel,
    submission::{WgpuQueueTracker, WgpuSubmission},
    uniform_ring::UniformBufferRing,
};
use crate::{
    buffer::{BufferDesc, BufferRef, DeviceBuffer},
    caps::DeviceCaps,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::ComputeKernel,
    recorder::{
        CommandRecorder, INDIRECT_DISPATCH_ALIGNMENT, INDIRECT_DISPATCH_ARGS_BYTES, Stage,
        Submission,
    },
};

/// Error message when a non-WGPU kernel is passed to dispatch.
const ERR_NON_WGPU_KERNEL: &str = "provided kernel is not a WgpuKernel";

/// Error message when source buffer is invalid.
const ERR_INVALID_SRC_BUFFER: &str = "source buffer is not a valid WgpuBuffer";

/// Error message when destination buffer is invalid.
const ERR_INVALID_DST_BUFFER: &str = "destination buffer is not a valid WgpuBuffer";

/// Error message when indirect dispatch buffer is invalid.
const ERR_INVALID_INDIRECT_BUFFER: &str = "indirect dispatch buffer is not a valid WgpuBuffer";

/// Label applied to stand-in allocations for aliased writes.
const SHADOW_BUFFER_LABEL: &str = "gpu_compute_aliased_write_shadow";

/// Minimum byte size for any allocated shadow buffer.
const MIN_SHADOW_BUFFER_SIZE_BYTES: u64 = 4;

/// Minimum allocation granularity for shadow buffer allocations.
const MIN_SHADOW_ALLOCATION_GRANULARITY_BYTES: u64 = 65536;

/// Error message when a planned write redirect names a binding the dispatch does not have.
const ERR_REDIRECT_INDEX: &str = "aliased write redirect names an out-of-range binding index";

/// Error message when the kernel's reflected binding access list is shorter than the bindings.
const ERR_BINDING_ACCESS_UNKNOWN: &str =
    "kernel reports fewer binding access modes than bound buffers";

/// Maximum compute passes encoded per intermediate `CommandEncoder` submission (`L85.A.1`).
const MAX_COMPUTE_PASSES_PER_ENCODER: usize = 128;

/// Maximum inline writable buffer handles tracked per dispatch without heap allocation.
const MAX_INLINE_WRITTEN_HANDLES: usize = crate::stream::MAX_BINDINGS_PER_DISPATCH;

/// Inline stack set of buffer handles written (`STORAGE_READ_WRITE`) by one dispatch (`L192.A`).
#[derive(Debug, Clone, Copy)]
struct WrittenHandles {
    handles: [u64; MAX_INLINE_WRITTEN_HANDLES],
    len: usize,
}

impl WrittenHandles {
    const fn empty() -> Self {
        Self {
            handles: [0; MAX_INLINE_WRITTEN_HANDLES],
            len: 0,
        }
    }

    fn push(&mut self, handle: u64) {
        if let Some(slot) = self.handles.get_mut(self.len) {
            *slot = handle;
            self.len += 1;
        }
    }

    fn as_slice(&self) -> &[u64] {
        self.handles.get(..self.len).unwrap_or(&[])
    }
}

/// An operation recorded during command recording.
#[derive(Debug)]
enum RecordedOp {
    Dispatch {
        pipeline_uid: u64,
        pipeline: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::ComputePipeline>,
        bind_group_0: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::BindGroup>,
        uniform_span: Option<(usize, usize)>,
        written_handles: WrittenHandles,
        workgroups: [u32; 3],
    },
    DispatchIndirect {
        pipeline_uid: u64,
        pipeline: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::ComputePipeline>,
        bind_group_0: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::BindGroup>,
        uniform_span: Option<(usize, usize)>,
        written_handles: WrittenHandles,
        indirect_buffer: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
        indirect_handle: u64,
        indirect_offset: u64,
    },
    Copy {
        src: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
        src_offset: u64,
        dst: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
        dst_offset: u64,
        size: u64,
    },
    Barrier {
        src: Stage,
        dst: Stage,
    },
    MetalNative(RecordedMetalOp),
    Timestamp {
        logical_idx: u32,
    },
}

/// Thread-safe cache of reusable stand-in storage buffers for aliased writes, keyed by byte size.
#[derive(Debug, Default)]
pub struct ShadowBufferCache {
    entries: std::sync::Mutex<Vec<ShadowBufferEntry>>,
}

#[derive(Debug, Clone)]
struct ShadowBufferEntry {
    size_bytes: u64,
    buffer: Arc<WgpuBuffer>,
}

impl ShadowBufferCache {
    /// Creates a new empty shadow buffer cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Returns an existing shadow allocation of at least `size_bytes` that is not already in `used_buffers`,
    /// or allocates and caches a new one.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if the cache mutex is poisoned or buffer allocation fails.
    pub fn get_or_allocate(
        &self,
        device: &Arc<::wgpu::Device>,
        queue: &Arc<::wgpu::Queue>,
        size_bytes: u64,
        used_buffers: &mut Vec<Arc<WgpuBuffer>>,
    ) -> Result<Arc<WgpuBuffer>, DeviceError> {
        let size_bytes = size_bytes.max(MIN_SHADOW_BUFFER_SIZE_BYTES);
        let buffer = {
            let mut guard = self.entries.lock().map_err(|err| {
                tracing::error!("shadow buffer cache mutex poisoned: {err}");
                DeviceError::Backend {
                    message: format!("shadow buffer cache mutex poisoned: {err}"),
                }
            })?;
            if let Some(entry) = guard.iter().find(|e| {
                e.size_bytes >= size_bytes
                    && !used_buffers.iter().any(|u| Arc::ptr_eq(u, &e.buffer))
            }) {
                let buffer = Arc::clone(&entry.buffer);
                used_buffers.push(Arc::clone(&buffer));
                return Ok(buffer);
            }
            let alloc_size = size_bytes
                .checked_next_power_of_two()
                .ok_or_else(|| DeviceError::AllocationFailed {
                    size_bytes,
                    reason: "shadow buffer allocation size exceeds u64::MAX / 2".to_owned(),
                })?
                .max(MIN_SHADOW_ALLOCATION_GRANULARITY_BYTES);
            let desc = BufferDesc::storage(alloc_size).with_label(SHADOW_BUFFER_LABEL);
            let buffer = Arc::new(
                WgpuBuffer::allocate(Arc::clone(device), Arc::clone(queue), &desc)
                    .map_err(DeviceError::from)?,
            );
            guard.push(ShadowBufferEntry {
                size_bytes: alloc_size,
                buffer: Arc::clone(&buffer),
            });
            buffer
        };
        used_buffers.push(Arc::clone(&buffer));
        Ok(buffer)
    }

    /// Returns the number of cached shadow buffers (`L165.E.1`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns `true` if no shadow buffers are currently cached (`L165.E.1`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all cached shadow buffers (`L165.E.1`).
    pub fn clear(&self) {
        if !self.is_empty() {
            let mut guard = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.clear();
            drop(guard);
        }
    }

    /// Clears all cached shadow buffers and returns their buffer handles so callers can evict
    /// any stale bind-group entries referencing those buffers while keeping all other cached
    /// bind groups intact.
    #[must_use]
    pub fn clear_returning_handles(&self) -> Vec<u64> {
        if self.is_empty() {
            return Vec::new();
        }
        let drained = {
            let mut guard = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            core::mem::take(&mut *guard)
        };
        drained.into_iter().map(|e| e.buffer.handle().0).collect()
    }
}

/// A command recorder for the WGPU backend.
pub struct WgpuCommandRecorder {
    device: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Device>,
    queue: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Queue>,
    caps: DeviceCaps,
    bind_group_cache: Arc<BindGroupCache>,
    uniform_ring: Arc<UniformBufferRing>,
    ops: Vec<RecordedOp>,
    staged_uniforms: Vec<u8>,
    timestamp_labels: Vec<String>,
    /// Shared cache of scratch allocations standing in for aliased writes; see
    /// [`WgpuCommandRecorder::shadow_aliased_writes`].
    shadow_cache: Arc<ShadowBufferCache>,
    /// Shadow buffers referenced by recorded dispatches/copies, kept alive across
    /// [`ShadowBufferCache::clear`] when frozen into a [`WgpuReplayPlan`] (`L196.B`).
    retained_shadows: Vec<Arc<WgpuBuffer>>,
    #[cfg(target_vendor = "apple")]
    metal_interop: Option<Arc<crate::metal::MetalInteropContext>>,
    queue_tracker: Option<Arc<WgpuQueueTracker>>,
    lost: Option<Arc<core::sync::atomic::AtomicBool>>,
    last_error: Option<Arc<std::sync::Mutex<Option<String>>>>,
}

impl fmt::Debug for WgpuCommandRecorder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuCommandRecorder")
            .field("ops_count", &self.ops.len())
            .field("staged_uniform_bytes", &self.staged_uniforms.len())
            .finish_non_exhaustive()
    }
}

impl WgpuCommandRecorder {
    /// Creates a new recorder.
    #[must_use]
    pub fn new(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        caps: DeviceCaps,
        bind_group_cache: Arc<BindGroupCache>,
        uniform_ring: Arc<UniformBufferRing>,
        shadow_cache: Arc<ShadowBufferCache>,
    ) -> Self {
        Self {
            device: crate::wgpu_send_sync::SendSyncWgpu::from_arc(device),
            queue: crate::wgpu_send_sync::SendSyncWgpu::from_arc(queue),
            caps,
            bind_group_cache,
            uniform_ring,
            ops: Vec::new(),
            staged_uniforms: Vec::new(),
            timestamp_labels: Vec::new(),
            shadow_cache,
            retained_shadows: Vec::new(),
            #[cfg(target_vendor = "apple")]
            metal_interop: None,
            queue_tracker: None,
            lost: None,
            last_error: None,
        }
    }

    /// Attaches the owning device's queue completion tracker for safe zero-copy Apple UMA I/O.
    #[must_use]
    pub(crate) fn with_queue_tracker(mut self, tracker: Arc<WgpuQueueTracker>) -> Self {
        self.queue_tracker = Some(tracker);
        self
    }

    /// Attaches the owning device's Apple [`crate::metal::MetalInteropContext`] so native Metal
    /// dispatches and indirect batches serialize on the shared `MTLCommandQueue` (`L196.B`).
    #[cfg(target_vendor = "apple")]
    #[must_use]
    pub fn with_metal_interop(
        mut self,
        metal_interop: Option<Arc<crate::metal::MetalInteropContext>>,
    ) -> Self {
        self.metal_interop = metal_interop;
        self
    }

    /// Freezes all commands recorded so far into a reusable, zero-churn [`WgpuReplayPlan`] backed
    /// by an immutable on-device `UNIFORM` parameter buffer (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if immutable uniform buffer allocation or Metal batch encoding fails.
    pub fn finish_into_replay_plan(self) -> Result<WgpuReplayPlan, DeviceError> {
        WgpuReplayPlan::freeze(self)
    }

    /// Records a pre-validated [`crate::metal::MetalIndirectCommandBatch`] into this command
    /// stream, serializing ordering with surrounding `wgpu` passes on the shared `MTLCommandQueue`
    /// (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ExecutionFailed`] if `queue` is null or mismatches the device queue.
    pub fn record_metal_indirect_batch(
        &mut self,
        queue: crate::metal::MtlCommandQueueHandle,
        batch: &crate::metal::MetalIndirectCommandBatch,
    ) -> Result<(), DeviceError> {
        if batch.is_empty() {
            return Ok(());
        }
        if queue.is_null() {
            return Err(DeviceError::ExecutionFailed {
                reason: "record_metal_indirect_batch called with null MTLCommandQueue".to_owned(),
            });
        }
        if let Some(expected) = self.expected_metal_queue()
            && queue != expected
        {
            return Err(DeviceError::ExecutionFailed {
                reason: "MetalIndirectCommandBatch queue mismatches WgpuDevice MTLCommandQueue"
                    .to_owned(),
            });
        }
        let conservative = batch.has_inter_dispatch_barriers();
        for entry in batch.entries() {
            self.ops.push(RecordedOp::MetalNative(
                RecordedMetalOp::from_prebuilt_entry(queue, entry.clone(), conservative),
            ));
        }
        Ok(())
    }

    /// Records a native [`crate::metal::MetalComputeKernel`] dispatch binding `wgpu` buffers via
    /// [`crate::metal::export_wgpu_metal_buffer`] with an explicit `writable_binding_mask` for
    /// hazard-selective `MTLBarrierScopeBuffers` synthesis (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if parameter limits are exceeded or zero-copy buffer export fails.
    pub fn dispatch_metal_native(
        &mut self,
        kernel: &crate::metal::MetalComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        writable_binding_mask: u32,
        params: &[u8],
    ) -> Result<(), DeviceError> {
        if let Some(op) = RecordedMetalOp::from_kernel_and_wgpu_bindings(
            &self.device,
            self.expected_metal_queue(),
            kernel,
            grid,
            bindings,
            writable_binding_mask,
            params,
        )? {
            self.ops.push(RecordedOp::MetalNative(op));
        }
        Ok(())
    }

    fn expected_metal_queue(&self) -> Option<crate::metal::MtlCommandQueueHandle> {
        #[cfg(target_vendor = "apple")]
        {
            self.metal_interop
                .as_ref()
                .map(|ctx| ctx.export().mtl_command_queue())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            tracing::trace!(
                recorded_ops = self.ops.len(),
                "no Apple Metal queue on host"
            );
            None
        }
    }

    /// Attaches device-level uncaptured error tracking so validation failures during
    /// `encoder.finish()` or `queue.submit()` report the verbatim WGPU error instead of a
    /// downstream `SubmissionIndex` mismatch.
    #[must_use]
    pub fn with_error_tracking(
        mut self,
        lost: Arc<core::sync::atomic::AtomicBool>,
        last_error: Arc<std::sync::Mutex<Option<String>>>,
    ) -> Self {
        self.lost = Some(lost);
        self.last_error = Some(last_error);
        self
    }

    fn shadow_buffer(
        &mut self,
        size_bytes: u64,
        used_buffers: &mut Vec<Arc<WgpuBuffer>>,
    ) -> Result<Arc<WgpuBuffer>, DeviceError> {
        let device = self.device.to_arc();
        let queue = self.queue.to_arc();
        let buf = self
            .shadow_cache
            .get_or_allocate(&device, &queue, size_bytes, used_buffers)?;
        let handle = buf.handle();
        if !self.retained_shadows.iter().any(|s| s.handle() == handle) {
            self.retained_shadows.push(Arc::clone(&buf));
        }
        Ok(buf)
    }

    fn shadow_aliased_writes(
        &mut self,
        kernel: &WgpuKernel,
        bindings: &[BufferRef<'_>],
    ) -> Result<Vec<AliasedWrite>, DeviceError> {
        self.shadow_aliased_writes_inner(kernel, bindings, None)
    }

    /// Plans shadow allocations for writes that would alias another binding or the indirect
    /// dispatch argument buffer of the same dispatch (`L192.A`).
    fn shadow_aliased_writes_inner(
        &mut self,
        kernel: &WgpuKernel,
        bindings: &[BufferRef<'_>],
        indirect_handle: Option<u64>,
    ) -> Result<Vec<AliasedWrite>, DeviceError> {
        let read_only = kernel.binding_read_only();
        if read_only.len() != bindings.len() {
            return Err(DeviceError::Backend {
                message: format!(
                    "{ERR_BINDING_ACCESS_UNKNOWN}: kernel {:?} reports {} access modes for {} bindings",
                    kernel.id(),
                    read_only.len(),
                    bindings.len()
                ),
            });
        }

        let mut writable_mask = kernel.writable_binding_mask();
        if writable_mask == 0 || (bindings.len() <= 1 && indirect_handle.is_none()) {
            return Ok(Vec::new());
        }

        let mut redirects = Vec::new();
        let mut used_buffers = Vec::new();
        while writable_mask != 0 {
            let index = writable_mask.trailing_zeros() as usize;
            writable_mask &= writable_mask - 1;
            let Some(binding) = bindings.get(index) else {
                break;
            };
            if binding.len_bytes == 0 {
                continue;
            }
            let handle = binding.buffer.handle();
            let aliases_indirect = indirect_handle == Some(handle.0);
            let aliased = aliases_indirect
                || bindings.iter().enumerate().any(|(other, candidate)| {
                    if other == index || candidate.buffer.handle() != handle {
                        return false;
                    }
                    let other_read_only = match read_only.get(other) {
                        Some(&is_ro) => is_ro,
                        None => true,
                    };
                    other_read_only || !buffer_ranges_disjoint(binding, candidate)
                });
            if !aliased {
                continue;
            }
            let shadow = self.shadow_buffer(binding.len_bytes, &mut used_buffers)?;
            redirects.push(AliasedWrite {
                binding_index: index,
                len_bytes: binding.len_bytes,
                shadow,
            });
        }

        if !redirects.is_empty() {
            tracing::debug!(
                kernel = ?kernel.id(),
                redirected = redirects.len(),
                "aliased storage writes routed through shadow buffers"
            );
        }
        Ok(redirects)
    }

    fn collect_written_handles(
        kernel: &WgpuKernel,
        bindings: &[BufferRef<'_>],
        redirects: &[AliasedWrite],
    ) -> WrittenHandles {
        let mut out = WrittenHandles::empty();
        let mut mask = kernel.writable_binding_mask();
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(binding) = bindings.get(index) else {
                break;
            };
            let handle = match redirects.iter().find(|r| r.binding_index == index) {
                Some(red) => DeviceBuffer::handle(red.shadow.as_ref()).0,
                None => binding.buffer.handle().0,
            };
            out.push(handle);
        }
        out
    }

    fn validate_dispatch_common<'a>(
        &self,
        kernel: &'a dyn ComputeKernel,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<&'a WgpuKernel, DeviceError> {
        let max_push = self.caps.max_push_constant_size;
        if params.len() > max_push {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: max_push,
            });
        }
        UniformBufferRing::validate_param_block_size(params.len())?;

        let max_bindings = usize::try_from(self.caps.max_bindings_per_dispatch).map_err(|e| {
            DeviceError::Backend {
                message: e.to_string(),
            }
        })?;
        if bindings.len() > max_bindings {
            return Err(DeviceError::BindingCountExceeded {
                actual: bindings.len(),
                max: max_bindings,
            });
        }

        let wgpu_kernel = kernel
            .as_any()
            .downcast_ref::<WgpuKernel>()
            .or_else(|| {
                kernel
                    .as_any()
                    .downcast_ref::<Arc<WgpuKernel>>()
                    .map(Arc::as_ref)
            })
            .ok_or_else(|| DeviceError::Backend {
                message: ERR_NON_WGPU_KERNEL.to_owned(),
            })?;

        let expected_bindings = wgpu_kernel.binding_count();
        if bindings.len() != expected_bindings {
            return Err(DeviceError::BindingCountExceeded {
                actual: bindings.len(),
                max: expected_bindings,
            });
        }

        if !wgpu_kernel.has_push_constants() && !params.is_empty() {
            return Err(DeviceError::ParamsSizeMismatch {
                kernel: wgpu_kernel.id().as_str().to_owned(),
                expected: 0,
                actual: params.len(),
            });
        }
        let declared_push = wgpu_kernel.declared_push_constant_size() as usize;
        if declared_push > 0 {
            if params.len() > declared_push {
                return Err(DeviceError::ParamsSizeExceeded {
                    actual: params.len(),
                    max: declared_push,
                });
            }
            if params.is_empty() {
                return Err(DeviceError::ParamsSizeMismatch {
                    kernel: wgpu_kernel.id().as_str().to_owned(),
                    expected: declared_push,
                    actual: 0,
                });
            }
        }

        for b in bindings {
            check_buffer_ref_bounds(b)?;
        }
        Ok(wgpu_kernel)
    }

    fn resolve_dispatch_bind_group_0(
        &mut self,
        wgpu_kernel: &WgpuKernel,
        bindings: &[BufferRef<'_>],
        redirects: &[AliasedWrite],
    ) -> Result<::wgpu::BindGroup, DeviceError> {
        let layout_sig = wgpu_kernel.layout_signature();
        if redirects.is_empty() {
            return self.bind_group_cache.get_or_create_with_signature(
                &self.device,
                wgpu_kernel.id(),
                layout_sig,
                wgpu_kernel.bind_group_layout_0(),
                bindings,
            );
        }
        let mut resolved: Vec<BufferRef<'_>> = bindings
            .iter()
            .map(|b| BufferRef::slice(b.buffer, b.offset_bytes, b.len_bytes))
            .collect();
        for redirect in redirects {
            let original =
                bindings
                    .get(redirect.binding_index)
                    .ok_or_else(|| DeviceError::Backend {
                        message: ERR_REDIRECT_INDEX.to_owned(),
                    })?;
            let shadow_ref = BufferRef::slice(redirect.shadow.as_ref(), 0, redirect.len_bytes);
            self.copy(
                BufferRef::slice(original.buffer, original.offset_bytes, original.len_bytes),
                shadow_ref,
            )?;
            let slot =
                resolved
                    .get_mut(redirect.binding_index)
                    .ok_or_else(|| DeviceError::Backend {
                        message: ERR_REDIRECT_INDEX.to_owned(),
                    })?;
            *slot = shadow_ref;
        }
        self.bind_group_cache.get_or_create_with_signature(
            &self.device,
            wgpu_kernel.id(),
            layout_sig,
            wgpu_kernel.bind_group_layout_0(),
            &resolved,
        )
    }

    fn copy_back_redirects(
        &mut self,
        bindings: &[BufferRef<'_>],
        redirects: &[AliasedWrite],
    ) -> Result<(), DeviceError> {
        for redirect in redirects {
            let original =
                bindings
                    .get(redirect.binding_index)
                    .ok_or_else(|| DeviceError::Backend {
                        message: ERR_REDIRECT_INDEX.to_owned(),
                    })?;
            self.copy(
                BufferRef::slice(redirect.shadow.as_ref(), 0, redirect.len_bytes),
                BufferRef::slice(original.buffer, original.offset_bytes, original.len_bytes),
            )?;
        }
        Ok(())
    }

    fn encode_recorded_ops(
        &mut self,
        uniform_bindings: &[(::wgpu::BindGroup, u32)],
    ) -> Result<metal_exec::EncodedRecorderStream, DeviceError> {
        let labels = core::mem::take(&mut self.timestamp_labels);
        metal_exec::encode_recorded_ops_stream(
            &self.device.to_arc(),
            &self.queue,
            &mut self.ops,
            uniform_bindings,
            labels,
        )
    }
}

pub(super) fn check_recorder_error_state(
    lost: Option<&Arc<core::sync::atomic::AtomicBool>>,
    last_error: Option<&Arc<std::sync::Mutex<Option<String>>>>,
    pre_submit: bool,
) -> Result<(), DeviceError> {
    if !lost.is_some_and(|flag| flag.load(core::sync::atomic::Ordering::Acquire)) {
        return Ok(());
    }
    let detail = last_error.and_then(|err_mutex| {
        err_mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    });
    if pre_submit {
        let reason = match detail {
            Some(msg) if !msg.is_empty() => format!("WGPU device was marked lost: {msg}"),
            _ => "WGPU device was marked lost".to_owned(),
        };
        return Err(DeviceError::DeviceLost { reason });
    }
    let reason = match detail {
        Some(msg) if !msg.is_empty() => {
            format!("WGPU command submission failed validation: {msg}")
        }
        _ => "WGPU command submission failed validation (device marked lost)".to_owned(),
    };
    Err(DeviceError::ExecutionFailed { reason })
}

/// Releases an unsubmitted uniform-ring epoch on early unwind before `queue.submit`.
struct UnsubmittedEpochGuard {
    ring: Arc<UniformBufferRing>,
    epoch: u64,
}

impl Drop for UnsubmittedEpochGuard {
    fn drop(&mut self) {
        if self.epoch != 0 {
            self.ring.abandon_unsubmitted_epoch(self.epoch);
        }
    }
}

/// A dispatch write that must land in a shadow allocation instead of its declared destination.
struct AliasedWrite {
    binding_index: usize,
    len_bytes: u64,
    shadow: Arc<WgpuBuffer>,
}

const fn buffer_ranges_disjoint(a: &BufferRef<'_>, b: &BufferRef<'_>) -> bool {
    let a_end = a.offset_bytes.saturating_add(a.len_bytes);
    let b_end = b.offset_bytes.saturating_add(b.len_bytes);
    a_end <= b.offset_bytes || b_end <= a.offset_bytes
}

fn check_buffer_ref_bounds(b: &BufferRef<'_>) -> Result<(), DeviceError> {
    let buf_len = b.buffer.size_bytes();
    let end = b
        .offset_bytes
        .checked_add(b.len_bytes)
        .ok_or(DeviceError::OutOfBounds {
            offset: b.offset_bytes,
            size: b.len_bytes,
            buffer_size: buf_len,
        })?;
    if end > buf_len {
        return Err(DeviceError::OutOfBounds {
            offset: b.offset_bytes,
            size: b.len_bytes,
            buffer_size: buf_len,
        });
    }
    Ok(())
}

impl CommandRecorder for WgpuCommandRecorder {
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError> {
        let max_wg_per_dim = self.device.limits().max_compute_workgroups_per_dimension;
        if grid.x > max_wg_per_dim || grid.y > max_wg_per_dim || grid.z > max_wg_per_dim {
            return Err(DeviceError::ExecutionFailed {
                reason: format!(
                    "dispatch workgroups [{}, {}, {}] exceed max_compute_workgroups_per_dimension ({max_wg_per_dim})",
                    grid.x, grid.y, grid.z
                ),
            });
        }
        if let Some(metal_kernel) = kernel
            .as_any()
            .downcast_ref::<crate::metal::MetalComputeKernel>()
        {
            // Conservative all-writable mask for standalone `MetalComputeKernel` dispatches.
            return self.dispatch_metal_native(metal_kernel, grid, bindings, u32::MAX, params);
        }
        let wgpu_kernel = self.validate_dispatch_common(kernel, bindings, params)?;
        let redirects = self.shadow_aliased_writes(wgpu_kernel, bindings)?;
        let written_handles = Self::collect_written_handles(wgpu_kernel, bindings, &redirects);
        let bind_group_0 = self.resolve_dispatch_bind_group_0(wgpu_kernel, bindings, &redirects)?;
        let uniform_span = if wgpu_kernel.has_push_constants() {
            let start = self.staged_uniforms.len();
            self.staged_uniforms.extend_from_slice(params);
            Some((start, params.len()))
        } else {
            None
        };

        self.ops.push(RecordedOp::Dispatch {
            pipeline_uid: wgpu_kernel.pipeline_uid(),
            pipeline: wgpu_kernel.pipeline_handle(),
            bind_group_0: crate::wgpu_send_sync::SendSyncWgpu::new(bind_group_0),
            uniform_span,
            written_handles,
            workgroups: [grid.x, grid.y, grid.z],
        });
        self.copy_back_redirects(bindings, &redirects)
    }

    fn dispatch_indirect(
        &mut self,
        kernel: &dyn ComputeKernel,
        bindings: &[BufferRef<'_>],
        params: &[u8],
        indirect: BufferRef<'_>,
    ) -> Result<(), DeviceError> {
        check_buffer_ref_bounds(&indirect)?;
        if indirect.len_bytes < INDIRECT_DISPATCH_ARGS_BYTES {
            return Err(DeviceError::OutOfBounds {
                offset: indirect.offset_bytes,
                size: INDIRECT_DISPATCH_ARGS_BYTES,
                buffer_size: indirect.len_bytes,
            });
        }
        if !indirect
            .offset_bytes
            .is_multiple_of(INDIRECT_DISPATCH_ALIGNMENT)
        {
            return Err(DeviceError::UnalignedOffset {
                offset: indirect.offset_bytes,
                required_alignment: INDIRECT_DISPATCH_ALIGNMENT,
            });
        }
        let indirect_wgpu = indirect
            .buffer
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .ok_or_else(|| DeviceError::Backend {
                message: ERR_INVALID_INDIRECT_BUFFER.to_owned(),
            })?;
        let indirect_handle = indirect.buffer.handle().0;
        let indirect_raw = indirect_wgpu.raw_buffer_handle();

        let wgpu_kernel = self.validate_dispatch_common(kernel, bindings, params)?;
        let redirects =
            self.shadow_aliased_writes_inner(wgpu_kernel, bindings, Some(indirect_handle))?;
        let written_handles = Self::collect_written_handles(wgpu_kernel, bindings, &redirects);
        let bind_group_0 = self.resolve_dispatch_bind_group_0(wgpu_kernel, bindings, &redirects)?;
        let uniform_span = if wgpu_kernel.has_push_constants() {
            let start = self.staged_uniforms.len();
            self.staged_uniforms.extend_from_slice(params);
            Some((start, params.len()))
        } else {
            None
        };

        self.ops.push(RecordedOp::DispatchIndirect {
            pipeline_uid: wgpu_kernel.pipeline_uid(),
            pipeline: wgpu_kernel.pipeline_handle(),
            bind_group_0: crate::wgpu_send_sync::SendSyncWgpu::new(bind_group_0),
            uniform_span,
            written_handles,
            indirect_buffer: indirect_raw,
            indirect_handle,
            indirect_offset: indirect.offset_bytes,
        });
        self.copy_back_redirects(bindings, &redirects)
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
        self.ops.push(RecordedOp::Barrier { src, dst });
        Ok(())
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        check_buffer_ref_bounds(&src)?;
        check_buffer_ref_bounds(&dst)?;

        let copy_size = src.len_bytes.min(dst.len_bytes);

        if !src
            .offset_bytes
            .is_multiple_of(::wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(DeviceError::UnalignedOffset {
                offset: src.offset_bytes,
                required_alignment: ::wgpu::COPY_BUFFER_ALIGNMENT,
            });
        }
        if !dst
            .offset_bytes
            .is_multiple_of(::wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(DeviceError::UnalignedOffset {
                offset: dst.offset_bytes,
                required_alignment: ::wgpu::COPY_BUFFER_ALIGNMENT,
            });
        }
        if !copy_size.is_multiple_of(::wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(DeviceError::UnalignedOffset {
                offset: copy_size,
                required_alignment: ::wgpu::COPY_BUFFER_ALIGNMENT,
            });
        }

        let src_wgpu = src
            .buffer
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .ok_or_else(|| DeviceError::Backend {
                message: ERR_INVALID_SRC_BUFFER.to_owned(),
            })?;

        let dst_wgpu = dst
            .buffer
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .ok_or_else(|| DeviceError::Backend {
                message: ERR_INVALID_DST_BUFFER.to_owned(),
            })?;

        if copy_size > 0 {
            if src.buffer.handle() == dst.buffer.handle() {
                if src.offset_bytes == dst.offset_bytes {
                    return Ok(());
                }
                let mut used_buffers = Vec::new();
                let shadow = self.shadow_buffer(copy_size, &mut used_buffers)?;
                let shadow_raw = shadow.raw_buffer_handle();
                self.ops.push(RecordedOp::Copy {
                    src: src_wgpu.raw_buffer_handle(),
                    src_offset: src.offset_bytes,
                    dst: shadow_raw.clone(),
                    dst_offset: 0,
                    size: copy_size,
                });
                self.ops.push(RecordedOp::Copy {
                    src: shadow_raw,
                    src_offset: 0,
                    dst: dst_wgpu.raw_buffer_handle(),
                    dst_offset: dst.offset_bytes,
                    size: copy_size,
                });
            } else {
                self.ops.push(RecordedOp::Copy {
                    src: src_wgpu.raw_buffer_handle(),
                    src_offset: src.offset_bytes,
                    dst: dst_wgpu.raw_buffer_handle(),
                    dst_offset: dst.offset_bytes,
                    size: copy_size,
                });
            }
        }

        Ok(())
    }

    fn timestamp(&mut self, label: &str) -> Result<u32, DeviceError> {
        if !self.caps.supports_timestamps {
            return Err(DeviceError::UnsupportedFeature {
                feature: "timestamp queries",
            });
        }
        let idx =
            u32::try_from(self.timestamp_labels.len()).map_err(|err| DeviceError::Backend {
                message: format!("timestamp query index overflow: {err}"),
            })?;
        self.timestamp_labels.push(label.to_owned());
        self.ops.push(RecordedOp::Timestamp { logical_idx: idx });
        Ok(idx)
    }

    fn reset_in_place(&mut self) -> Result<bool, DeviceError> {
        self.ops.clear();
        self.staged_uniforms.clear();
        self.timestamp_labels.clear();
        self.retained_shadows.clear();
        Ok(true)
    }

    fn submit(mut self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        let mut spans = Vec::new();
        for op in &self.ops {
            match op {
                RecordedOp::Dispatch {
                    uniform_span: Some(span),
                    ..
                }
                | RecordedOp::DispatchIndirect {
                    uniform_span: Some(span),
                    ..
                } => spans.push(*span),
                RecordedOp::Dispatch {
                    uniform_span: None, ..
                }
                | RecordedOp::DispatchIndirect {
                    uniform_span: None, ..
                }
                | RecordedOp::Copy { .. }
                | RecordedOp::Barrier { .. }
                | RecordedOp::MetalNative(_)
                | RecordedOp::Timestamp { .. } => {}
            }
        }
        let mut uniform_bindings = Vec::with_capacity(spans.len());
        let batch_epoch = self.uniform_ring.stage_and_flush_batch(
            &self.staged_uniforms,
            &spans,
            &mut uniform_bindings,
        )?;
        self.staged_uniforms.clear();

        let mut epoch_guard = UnsubmittedEpochGuard {
            ring: Arc::clone(&self.uniform_ring),
            epoch: batch_epoch,
        };
        let encoded = self.encode_recorded_ops(&uniform_bindings)?;
        // Once queued, GPU execution owns `batch_epoch` so only `on_submitted_work_done` may complete it.
        epoch_guard.epoch = 0;
        drop(epoch_guard);
        let submit_tracker = self
            .queue_tracker
            .as_ref()
            .map(|t| (Arc::clone(t), t.note_submit()));
        let sub_idx = self.queue.submit(Some(encoded.final_cmd_buffer));
        super::buffer::reset_pending_write_bytes();
        self.uniform_ring.register_submission_epoch(batch_epoch)?;

        check_recorder_error_state(self.lost.as_ref(), self.last_error.as_ref(), false)?;

        let device = self.device.to_arc();
        let queue = self.queue.to_arc();
        let callback_queue = Arc::clone(&queue);
        let last_error = self.last_error.clone();
        let submission = WgpuSubmission::new_with_queue(device, queue, sub_idx)
            .with_additional_submissions(encoded.intermediate_submissions)
            .with_queue_tracker(submit_tracker)
            .with_timestamp_readback(encoded.timestamp_readback)
            .with_last_error(last_error)
            .with_recycled_recorder(self);
        submission.register_queue_callback(&callback_queue);
        if let Some(tail_metal) = encoded.tail_metal_cmd_buf {
            return Ok(Box::new(MetalOrderedSubmission::new(
                submission,
                tail_metal,
                encoded.retained_metal_exports,
            )));
        }
        if !encoded.retained_metal_exports.is_empty() {
            // Retain any mid-stream exported buffers inside a pre-completed sentinel wrapper until
            // `submission` finishes on the shared `MTLCommandQueue`.
            let sentinel = crate::metal::MtlCommandBufferHandle::default_completed();
            return Ok(Box::new(MetalOrderedSubmission::new(
                submission,
                sentinel,
                encoded.retained_metal_exports,
            )));
        }
        Ok(Box::new(submission))
    }
}

#[cfg(test)]
#[cfg(not(target_arch = "wasm32"))]
mod tests;

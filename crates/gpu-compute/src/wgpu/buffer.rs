//! WGPU device buffer implementation and host transfer handling.

mod buffer_readback;

use core::fmt;
use std::{
    collections::HashMap,
    sync::{
        Arc, LazyLock, Mutex, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use super::{bind_group::BindGroupCache, error::WgpuError, submission::WgpuQueueTracker};
use crate::{
    buffer::{BufferDesc, BufferHandle, DeviceBuffer},
    error::DeviceError,
    layout::BindingType,
};

static NEXT_BUFFER_HANDLE: AtomicU64 = AtomicU64::new(1);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);
static PEAK_ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_WGPU_BUFFERS: LazyLock<Mutex<HashMap<u64, Weak<WgpuBuffer>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(super) use buffer_readback::reset_pending_write_bytes;

/// Resolves a live [`WgpuBuffer`] by its numeric handle (`L196.A`/`L196.B`).
#[must_use]
pub fn lookup_live_wgpu_buffer(handle: u64) -> Option<Arc<dyn DeviceBuffer>> {
    let weak = LIVE_WGPU_BUFFERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned()?;
    let arc = weak.upgrade()?;
    Some(arc)
}

/// Default non-empty label assigned to a [`WgpuBuffer`] when [`BufferDesc::label`] is `None` or empty (`L165.E.1`).
pub const DEFAULT_WGPU_BUFFER_LABEL: &str = "wgpu_buffer";

/// Usage mask for storage-class [`WgpuBuffer`] allocations across native `wgpu` and W3C WebGPU.
///
/// Includes [`::wgpu::BufferUsages::INDIRECT`] so device-produced 3-word `[x, y, z]` dispatch grids
/// can feed `ComputePass::dispatch_workgroups_indirect` with zero host readback or copy (`L192.A`).
const STORAGE_BUFFER_USAGE: ::wgpu::BufferUsages = ::wgpu::BufferUsages::STORAGE
    .union(::wgpu::BufferUsages::INDIRECT)
    .union(::wgpu::BufferUsages::COPY_SRC)
    .union(::wgpu::BufferUsages::COPY_DST);

/// Usage mask for uniform-class [`WgpuBuffer`] allocations.
const UNIFORM_BUFFER_USAGE: ::wgpu::BufferUsages = ::wgpu::BufferUsages::UNIFORM
    .union(::wgpu::BufferUsages::COPY_SRC)
    .union(::wgpu::BufferUsages::COPY_DST);

const fn wgpu_usage_for_binding_type(binding_type: BindingType) -> ::wgpu::BufferUsages {
    match binding_type {
        BindingType::Storage
        | BindingType::StorageReadOnly
        | BindingType::StorageImage2D
        | BindingType::SampledImage2D
        | BindingType::SampledImage3D
        | BindingType::Sampler => STORAGE_BUFFER_USAGE,
        BindingType::Uniform => UNIFORM_BUFFER_USAGE,
    }
}

enum BufferAllocationPlan {
    DevicePrivate(::wgpu::BufferUsages),
    #[cfg(target_vendor = "apple")]
    AppleMetalShared {
        base_usage: ::wgpu::BufferUsages,
        cache_mode: crate::metal::shared_buffer::MetalSharedCacheMode,
    },
}

#[cfg(target_vendor = "apple")]
fn plan_buffer_allocation(device: &::wgpu::Device, desc: &BufferDesc) -> BufferAllocationPlan {
    let base_usage = wgpu_usage_for_binding_type(desc.binding_type);
    let wants_shared = desc.host_visible
        && matches!(
            desc.binding_type,
            BindingType::Storage | BindingType::StorageReadOnly
        )
        && device
            .features()
            .contains(::wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
    if wants_shared {
        return BufferAllocationPlan::AppleMetalShared {
            base_usage,
            cache_mode: crate::metal::shared_buffer::MetalSharedCacheMode::DefaultCached,
        };
    }
    BufferAllocationPlan::DevicePrivate(base_usage)
}

#[cfg(not(target_vendor = "apple"))]
const fn plan_buffer_allocation(
    _device: &::wgpu::Device,
    desc: &BufferDesc,
) -> BufferAllocationPlan {
    BufferAllocationPlan::DevicePrivate(wgpu_usage_for_binding_type(desc.binding_type))
}

enum WgpuBufferBacking {
    DevicePrivate {
        buffer: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
        tracker_initialized: core::sync::atomic::AtomicBool,
    },
    #[cfg(target_vendor = "apple")]
    MetalSharedCached {
        buffer: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
        ptr: crate::metal::shared_buffer::MetalSharedPtr,
    },
}

impl WgpuBufferBacking {
    const fn raw_buffer(&self) -> &::wgpu::Buffer {
        match self {
            Self::DevicePrivate { buffer, .. } => buffer.inner(),
            #[cfg(target_vendor = "apple")]
            Self::MetalSharedCached { buffer, .. } => buffer.inner(),
        }
    }

    fn clone_handle(&self) -> crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer> {
        match self {
            Self::DevicePrivate { buffer, .. } => buffer.clone(),
            #[cfg(target_vendor = "apple")]
            Self::MetalSharedCached { buffer, .. } => buffer.clone(),
        }
    }

    #[cfg(target_vendor = "apple")]
    fn host_ptr(&self, offset: u64) -> Option<*mut u8> {
        match self {
            Self::DevicePrivate { .. } => None,
            Self::MetalSharedCached { ptr, .. } => ptr.ptr_at(offset),
        }
    }

    fn mark_tracker_initialized(&self) {
        match self {
            Self::DevicePrivate {
                tracker_initialized,
                ..
            } => tracker_initialized.store(true, Ordering::Release),
            #[cfg(target_vendor = "apple")]
            Self::MetalSharedCached { .. } => {}
        }
    }
}

/// Non-empty descriptive label applied to staging readback buffers (`L165.E.1`).
pub const STAGING_READBACK_BUFFER_LABEL: &str = "wgpu_staging_readback";

/// Normalizes an optional buffer label so every WGPU buffer carries a non-empty descriptive label (`L165.E.1`).
#[must_use]
pub fn normalize_wgpu_buffer_label(label: Option<&'static str>) -> &'static str {
    match label {
        Some(l) if !l.trim().is_empty() => l,
        _ => DEFAULT_WGPU_BUFFER_LABEL,
    }
}

/// Rounds `size_bytes` up to a non-zero multiple of [`::wgpu::COPY_BUFFER_ALIGNMENT`] (`L165.E.1`).
///
/// Saturates at the largest valid multiple of [`::wgpu::COPY_BUFFER_ALIGNMENT`] (`<= u64::MAX`)
/// rather than overflowing when `size_bytes` is close to `u64::MAX`.
#[must_use]
pub const fn aligned_wgpu_buffer_size(size_bytes: u64) -> u64 {
    let align = ::wgpu::COPY_BUFFER_ALIGNMENT;
    let base = if size_bytes > align {
        size_bytes
    } else {
        align
    };
    match base.checked_next_multiple_of(align) {
        Some(aligned) => aligned,
        None => u64::MAX - (u64::MAX % align),
    }
}

fn checked_aligned_wgpu_buffer_size(size_bytes: u64) -> Result<u64, WgpuError> {
    let align = ::wgpu::COPY_BUFFER_ALIGNMENT;
    let base = size_bytes.max(align);
    base.checked_next_multiple_of(align)
        .ok_or_else(|| WgpuError::BufferAllocationFailed {
            size_bytes,
            reason: "requested buffer size overflows COPY_BUFFER_ALIGNMENT".to_owned(),
        })
}

/// Returns the current and peak device buffer memory usage tracked by [`WgpuBuffer`].
#[must_use]
pub fn current_memory_usage() -> crate::caps::MemoryUsage {
    let allocated_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let peak_allocated_bytes = PEAK_ALLOCATED_BYTES.load(Ordering::Relaxed);
    let available_bytes = crate::metal::query_system_default_metal_working_set_bytes()
        .map(|working_set| working_set.saturating_sub(allocated_bytes));
    crate::caps::MemoryUsage {
        allocated_bytes,
        peak_allocated_bytes,
        available_bytes,
    }
}

/// Reusable `MAP_READ` staging buffer slot (`buffer`, `capacity_bytes`) shared between a
/// [`WgpuBuffer`] and its in-flight pipelined readbacks.
pub(super) type ReadStagingSlot =
    Arc<Mutex<Option<(crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>, u64)>>>;

/// A memory buffer allocated on the WGPU compute device.
pub struct WgpuBuffer {
    handle: BufferHandle,
    size_bytes: u64,
    binding_type: BindingType,
    label: &'static str,
    device: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Device>,
    queue: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Queue>,
    backing: WgpuBufferBacking,
    read_staging: ReadStagingSlot,
    bind_group_cache: Option<Arc<BindGroupCache>>,
    lost: Option<Arc<core::sync::atomic::AtomicBool>>,
    queue_tracker: Option<Arc<WgpuQueueTracker>>,
}

impl fmt::Debug for WgpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuBuffer")
            .field("handle", &self.handle)
            .field("size_bytes", &self.size_bytes)
            .field("aligned_size_bytes", &self.aligned_size_bytes())
            .field("binding_type", &self.binding_type)
            .field("label", &self.label())
            .finish_non_exhaustive()
    }
}

impl Drop for WgpuBuffer {
    fn drop(&mut self) {
        LIVE_WGPU_BUFFERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.handle.0);
        let actual_size = self.aligned_size_bytes();
        ALLOCATED_BYTES.fetch_sub(actual_size, Ordering::Relaxed);
        if let Some(ref cache) = self.bind_group_cache {
            cache.evict_buffer(self.handle.0);
        }
        let prev = self
            .read_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some((staging, _)) = prev {
            staging.destroy();
        }
        self.backing.raw_buffer().destroy();
    }
}

impl WgpuBuffer {
    /// Wraps this buffer in an [`Arc`] and registers a weak lookup entry by handle (`L196.A`/`L196.B`).
    #[must_use]
    pub(super) fn into_tracked_arc(self) -> Arc<dyn DeviceBuffer> {
        let handle = self.handle.0;
        let arc = Arc::new(self);
        LIVE_WGPU_BUFFERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, Arc::downgrade(&arc));
        arc
    }

    /// Returns the non-empty descriptive label assigned to this buffer (`L165.E.1`).
    #[must_use]
    pub const fn label(&self) -> &'static str {
        self.label
    }

    /// Returns the physical byte size of the underlying [`::wgpu::Buffer`], aligned to [`::wgpu::COPY_BUFFER_ALIGNMENT`] (`L165.E.1`).
    #[must_use]
    pub const fn aligned_size_bytes(&self) -> u64 {
        aligned_wgpu_buffer_size(self.size_bytes)
    }

    /// Allocates a new buffer according to the given descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::BufferAllocationFailed`] if allocation fails.
    pub fn allocate(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        desc: &BufferDesc,
    ) -> Result<Self, WgpuError> {
        Self::allocate_with_cache(device, queue, desc, None, None)
    }

    /// Allocates a new buffer wired to `bind_group_cache` so dropping the buffer evicts any
    /// cached [`::wgpu::BindGroup`] entries referencing its handle (`L85.A.1`).
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::BufferAllocationFailed`] if allocation fails.
    pub fn allocate_with_cache(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        desc: &BufferDesc,
        bind_group_cache: Option<Arc<BindGroupCache>>,
        lost: Option<Arc<core::sync::atomic::AtomicBool>>,
    ) -> Result<Self, WgpuError> {
        Self::allocate_init_with_cache(device, queue, desc, None, bind_group_cache, lost)
    }

    /// Allocates a new buffer optionally initialized in-place via `mapped_at_creation` (`initial_data`).
    ///
    /// On unified-memory backends (such as Apple Metal), `mapped_at_creation: true` maps the
    /// `StorageModeShared` buffer directly without allocating a `PendingWrites` staging buffer.
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::BufferAllocationFailed`] if allocation fails or `initial_data` exceeds `desc.size_bytes`.
    pub fn allocate_init_with_cache(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        desc: &BufferDesc,
        initial_data: Option<&[u8]>,
        bind_group_cache: Option<Arc<BindGroupCache>>,
        lost: Option<Arc<core::sync::atomic::AtomicBool>>,
    ) -> Result<Self, WgpuError> {
        if let Some(data) = initial_data {
            let data_len =
                u64::try_from(data.len()).map_err(|e| WgpuError::BufferAllocationFailed {
                    size_bytes: desc.size_bytes,
                    reason: e.to_string(),
                })?;
            if data_len > desc.size_bytes {
                return Err(WgpuError::BufferAllocationFailed {
                    size_bytes: desc.size_bytes,
                    reason: format!(
                        "initial_data length {data_len} exceeds buffer size {}",
                        desc.size_bytes
                    ),
                });
            }
        }
        let init = match initial_data {
            Some(data) if !data.is_empty() => {
                crate::metal::shared_buffer::MetalSharedInit::CopySlice(data)
            }
            _ => crate::metal::shared_buffer::MetalSharedInit::GpuZeroClear,
        };
        Self::allocate_with_init(device, queue, desc, init, bind_group_cache, lost)
    }

    /// Allocates a new buffer and initializes its contents in-place via `init` using `mapped_at_creation`.
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::BufferAllocationFailed`] if allocation or mapping fails.
    pub fn allocate_init_fn_with_cache(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
        bind_group_cache: Option<Arc<BindGroupCache>>,
        lost: Option<Arc<core::sync::atomic::AtomicBool>>,
    ) -> Result<Self, WgpuError> {
        let len_usize =
            usize::try_from(desc.size_bytes).map_err(|_err| WgpuError::BufferAllocationFailed {
                size_bytes: desc.size_bytes,
                reason: "buffer size exceeds platform usize::MAX".to_owned(),
            })?;
        Self::allocate_init_chunks_with_cache(
            device,
            queue,
            desc,
            len_usize.max(1),
            &mut |_offset, slice| init(slice),
            bind_group_cache,
            lost,
        )
    }

    /// Allocates a new buffer and initializes its contents in bounded `chunk_bytes` slices using
    /// `mapped_at_creation` (`L170.B.1`).
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::BufferAllocationFailed`] if allocation or mapping fails.
    pub fn allocate_init_chunks_with_cache(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
        bind_group_cache: Option<Arc<BindGroupCache>>,
        lost: Option<Arc<core::sync::atomic::AtomicBool>>,
    ) -> Result<Self, WgpuError> {
        let len_usize =
            usize::try_from(desc.size_bytes).map_err(|e| WgpuError::BufferAllocationFailed {
                size_bytes: desc.size_bytes,
                reason: e.to_string(),
            })?;
        Self::allocate_with_init(
            device,
            queue,
            desc,
            crate::metal::shared_buffer::MetalSharedInit::FillChunks {
                len: len_usize,
                chunk_bytes,
                init: init_chunk,
            },
            bind_group_cache,
            lost,
        )
    }

    fn allocate_with_init(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        desc: &BufferDesc,
        init: crate::metal::shared_buffer::MetalSharedInit<'_>,
        bind_group_cache: Option<Arc<BindGroupCache>>,
        lost: Option<Arc<core::sync::atomic::AtomicBool>>,
    ) -> Result<Self, WgpuError> {
        let actual_size = checked_aligned_wgpu_buffer_size(desc.size_bytes)?;
        let limits = device.limits();
        if actual_size > limits.max_buffer_size {
            return Err(WgpuError::BufferAllocationFailed {
                size_bytes: actual_size,
                reason: format!(
                    "requested buffer size {actual_size} exceeds max_buffer_size {}",
                    limits.max_buffer_size
                ),
            });
        }
        if matches!(
            desc.binding_type,
            BindingType::Storage | BindingType::StorageReadOnly
        ) && actual_size > limits.max_storage_buffer_binding_size
        {
            return Err(WgpuError::BufferAllocationFailed {
                size_bytes: actual_size,
                reason: format!(
                    "requested storage buffer size {actual_size} exceeds max_storage_buffer_binding_size {}",
                    limits.max_storage_buffer_binding_size
                ),
            });
        }

        let label = normalize_wgpu_buffer_label(desc.label);
        let (backing, mapped_at_creation) = match plan_buffer_allocation(&device, desc) {
            #[cfg(target_vendor = "apple")]
            BufferAllocationPlan::AppleMetalShared {
                base_usage,
                cache_mode,
            } => {
                let alloc = crate::metal::shared_buffer::allocate_metal_shared_buffer(
                    &device,
                    &queue,
                    crate::metal::shared_buffer::MetalSharedBufferDesc {
                        label,
                        aligned_size_bytes: actual_size,
                        base_usage,
                        cache_mode,
                        init,
                        lost: lost.as_deref(),
                    },
                )
                .map_err(|reason| WgpuError::BufferAllocationFailed {
                    size_bytes: actual_size,
                    reason,
                })?;
                match alloc {
                    crate::metal::shared_buffer::MetalSharedAllocation::Mapped {
                        buffer,
                        ptr,
                        cache_mode: verified_mode,
                        mapped_at_creation,
                    } => {
                        tracing::debug!(
                            label,
                            size_bytes = desc.size_bytes,
                            ?verified_mode,
                            "Allocated zero-copy Apple Metal UMA cached storage buffer (StorageModeShared/DefaultCache)"
                        );
                        (
                            WgpuBufferBacking::MetalSharedCached {
                                buffer: crate::wgpu_send_sync::SendSyncWgpu::new(buffer),
                                ptr,
                            },
                            mapped_at_creation,
                        )
                    }
                    crate::metal::shared_buffer::MetalSharedAllocation::StagedFallback {
                        buffer,
                        mapped_at_creation,
                        tracker_initialized,
                    } => (
                        WgpuBufferBacking::DevicePrivate {
                            buffer: crate::wgpu_send_sync::SendSyncWgpu::new(buffer),
                            tracker_initialized: core::sync::atomic::AtomicBool::new(
                                tracker_initialized,
                            ),
                        },
                        mapped_at_creation,
                    ),
                }
            }
            BufferAllocationPlan::DevicePrivate(usage) => {
                if lost
                    .as_deref()
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    return Err(WgpuError::BufferAllocationFailed {
                        size_bytes: actual_size,
                        reason: "wgpu device is already lost".to_owned(),
                    });
                }
                let mapped = match &init {
                    crate::metal::shared_buffer::MetalSharedInit::CopySlice(d) => !d.is_empty(),
                    crate::metal::shared_buffer::MetalSharedInit::FillChunks { len, .. } => {
                        *len > 0
                    }
                    crate::metal::shared_buffer::MetalSharedInit::GpuZeroClear => false,
                };
                let raw = device.create_buffer(&::wgpu::BufferDescriptor {
                    label: Some(label),
                    size: actual_size,
                    usage,
                    mapped_at_creation: mapped,
                });
                if lost
                    .as_deref()
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    return Err(WgpuError::BufferAllocationFailed {
                        size_bytes: actual_size,
                        reason:
                            "wgpu create_buffer failed (out of memory, lost device, or validation error)"
                                .to_owned(),
                    });
                }
                crate::metal::shared_buffer::populate_mapped_at_creation(&raw, init).map_err(
                    |reason| WgpuError::BufferAllocationFailed {
                        size_bytes: actual_size,
                        reason,
                    },
                )?;
                (
                    WgpuBufferBacking::DevicePrivate {
                        buffer: crate::wgpu_send_sync::SendSyncWgpu::new(raw),
                        tracker_initialized: core::sync::atomic::AtomicBool::new(mapped),
                    },
                    mapped,
                )
            }
        };

        let prev = ALLOCATED_BYTES.fetch_add(actual_size, Ordering::Relaxed);
        PEAK_ALLOCATED_BYTES.fetch_max(prev.saturating_add(actual_size), Ordering::Relaxed);
        let out = Self {
            handle: BufferHandle(NEXT_BUFFER_HANDLE.fetch_add(1, Ordering::Relaxed)),
            size_bytes: desc.size_bytes,
            binding_type: desc.binding_type,
            label,
            device: crate::wgpu_send_sync::SendSyncWgpu::from_arc(device),
            queue: crate::wgpu_send_sync::SendSyncWgpu::from_arc(queue),
            backing,
            read_staging: Arc::new(Mutex::new(None)),
            bind_group_cache,
            lost,
            queue_tracker: None,
        };
        #[cfg(not(target_arch = "wasm32"))]
        if mapped_at_creation {
            out.record_and_maybe_flush_pending_writes(actual_size)
                .map_err(|e| WgpuError::BufferAllocationFailed {
                    size_bytes: actual_size,
                    reason: e.to_string(),
                })?;
        }
        #[cfg(target_arch = "wasm32")]
        tracing::trace!(mapped_at_creation, "wasm32 wgpu buffer allocated");
        Ok(out)
    }

    pub(super) const fn read_staging_slot(&self) -> &ReadStagingSlot {
        &self.read_staging
    }

    pub(super) fn take_or_create_read_staging(
        &self,
        min_size: u64,
    ) -> (crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>, u64) {
        let mut guard = self.read_staging.lock().unwrap_or_else(|err| {
            tracing::warn!("wgpu buffer mutex poisoned: {err}");
            err.into_inner()
        });
        let cached = guard.take();
        drop(guard);
        if let Some((buf, cap)) = cached {
            if cap >= min_size {
                return (buf, cap);
            }
            buf.destroy();
        }
        let alloc_size = min_size.next_multiple_of(256).max(256);
        let buf = self.device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some(STAGING_READBACK_BUFFER_LABEL),
            size: alloc_size,
            usage: ::wgpu::BufferUsages::MAP_READ | ::wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        (crate::wgpu_send_sync::SendSyncWgpu::new(buf), alloc_size)
    }

    pub(super) fn return_read_staging(
        &self,
        buf: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
        cap: u64,
    ) {
        Self::return_read_staging_to_slot(&self.read_staging, buf, cap);
    }

    pub(super) fn return_read_staging_to_slot(
        slot: &Mutex<Option<(crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>, u64)>>,
        buf: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
        cap: u64,
    ) {
        let mut guard = slot.lock().unwrap_or_else(|err| {
            tracing::warn!("wgpu buffer mutex poisoned: {err}");
            err.into_inner()
        });
        let discarded = if guard.as_ref().is_none_or(|(_, existing)| *existing < cap) {
            guard.replace((buf, cap)).map(|(old_buf, _)| old_buf)
        } else {
            Some(buf)
        };
        drop(guard);
        if let Some(to_destroy) = discarded {
            to_destroy.destroy();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn copy_and_map_read_staging(
        &self,
        staging: &::wgpu::Buffer,
        aligned_offset: u64,
        copy_size: u64,
        prefix_usize: usize,
        out: &mut [u8],
    ) -> Result<(), DeviceError> {
        let mut encoder = self
            .device
            .create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                label: Some("wgpu_readback_command_encoder"),
            });
        encoder.copy_buffer_to_buffer(
            self.backing.raw_buffer(),
            aligned_offset,
            staging,
            0,
            copy_size,
        );
        let sub_idx = self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..copy_size);
        buffer_readback::map_slice_read_blocking(
            &self.device,
            slice,
            sub_idx,
            STAGING_READBACK_BUFFER_LABEL,
        )?;

        let view = slice.get_mapped_range().map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let slice_end =
            prefix_usize
                .checked_add(out.len())
                .ok_or_else(|| DeviceError::Backend {
                    message: "mapped readback slice range overflow".to_owned(),
                })?;
        let Some(sub) = view.get(prefix_usize..slice_end) else {
            return Err(DeviceError::Backend {
                message: format!(
                    "mapped readback range {prefix_usize}..{slice_end} out of bounds for {} mapped bytes",
                    view.len()
                ),
            });
        };
        out.copy_from_slice(sub);
        Ok(())
    }

    /// Attaches the owning device's queue completion tracker for safe zero-copy Apple UMA I/O.
    #[must_use]
    pub(super) fn with_queue_tracker(mut self, tracker: Arc<WgpuQueueTracker>) -> Self {
        self.queue_tracker = Some(tracker);
        self
    }

    /// Reads `out` directly from coherent Apple Metal UMA memory when this buffer is
    /// `StorageModeShared` (`MetalSharedCached`) and the device queue is provably idle.
    #[cfg(target_vendor = "apple")]
    #[must_use]
    pub(super) fn try_read_shared_direct(&self, offset: u64, out: &mut [u8]) -> bool {
        if let WgpuBufferBacking::MetalSharedCached { ptr, .. } = self.backing
            && self.queue_tracker.as_ref().is_some_and(|t| t.is_idle())
        {
            return ptr.read_slice(offset, out);
        }
        false
    }

    /// Allocates and reads `len` bytes directly from coherent Apple Metal UMA memory when this
    /// buffer is `StorageModeShared` (`MetalSharedCached`) and the device queue is provably idle.
    /// Returns `None` without allocating on non-shared buffers or when GPU work is in flight.
    #[cfg(target_vendor = "apple")]
    #[must_use]
    pub(super) fn try_read_shared_direct_vec(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
        if let WgpuBufferBacking::MetalSharedCached { ptr, .. } = self.backing
            && self.queue_tracker.as_ref().is_some_and(|t| t.is_idle())
        {
            let mut out = vec![0u8; len];
            if ptr.read_slice(offset, &mut out) {
                return Some(out);
            }
        }
        None
    }

    /// Writes `data` directly into coherent Apple Metal UMA memory when this buffer is
    /// `StorageModeShared` (`MetalSharedCached`) and the device queue is provably idle.
    #[cfg(target_vendor = "apple")]
    #[must_use]
    fn try_write_shared_direct(&self, offset: u64, data: &[u8]) -> bool {
        if let WgpuBufferBacking::MetalSharedCached { ptr, .. } = self.backing
            && self.queue_tracker.as_ref().is_some_and(|t| t.is_idle())
        {
            return ptr.write_slice(offset, data);
        }
        false
    }

    /// Returns a reference to the raw [`::wgpu::Buffer`].
    #[must_use]
    pub const fn raw_buffer(&self) -> &::wgpu::Buffer {
        self.backing.raw_buffer()
    }

    pub(super) fn raw_buffer_handle(&self) -> crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer> {
        self.backing.clone_handle()
    }

    /// Ensures `wgpu-core`'s `BufferInitTracker` treats this buffer as initialized before raw
    /// Metal HAL export, preventing a later `wgpu` dispatch from lazily zero-filling HAL writes.
    pub(super) fn ensure_wgpu_init_tracker_initialized(&self) -> Result<(), DeviceError> {
        if let WgpuBufferBacking::DevicePrivate {
            buffer,
            tracker_initialized,
        } = &self.backing
            && !tracker_initialized.load(Ordering::Acquire)
        {
            crate::metal::shared_buffer::clear_wgpu_buffer_init_tracker(
                &self.device,
                &self.queue,
                buffer.inner(),
                self.aligned_size_bytes(),
            )
            .map_err(|message| DeviceError::Backend { message })?;
            tracker_initialized.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Returns a reference to the underlying [`::wgpu::Device`].
    #[must_use]
    pub fn raw_device(&self) -> &::wgpu::Device {
        &self.device
    }

    /// Returns a reference to the underlying [`::wgpu::Queue`].
    #[must_use]
    pub fn raw_queue(&self) -> &::wgpu::Queue {
        &self.queue
    }
}

impl DeviceBuffer for WgpuBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    #[cfg(target_vendor = "apple")]
    fn host_ptr(&self, offset: u64) -> Option<*mut u8> {
        if offset >= self.size_bytes {
            return None;
        }
        self.backing.host_ptr(offset)
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let len_u64 = u64::try_from(data.len()).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;

        let end = offset
            .checked_add(len_u64)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: len_u64,
                buffer_size: self.size_bytes,
            })?;

        if end > self.size_bytes {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: len_u64,
                buffer_size: self.size_bytes,
            });
        }

        if let Some(ref lost) = self.lost
            && lost.load(Ordering::Acquire)
        {
            return Err(DeviceError::DeviceLost {
                reason: "WGPU device was marked lost before write_buffer dispatch".to_owned(),
            });
        }

        if !data.is_empty() {
            let align = ::wgpu::COPY_BUFFER_ALIGNMENT;
            if !offset.is_multiple_of(align) {
                return Err(DeviceError::UnalignedOffset {
                    offset,
                    required_alignment: align,
                });
            }
            if len_u64.is_multiple_of(align) {
                #[cfg(target_vendor = "apple")]
                if self.try_write_shared_direct(offset, data) {
                    return Ok(());
                }
                self.queue
                    .write_buffer(self.backing.raw_buffer(), offset, data);
            } else if end == self.size_bytes {
                #[cfg(target_vendor = "apple")]
                if self.try_write_shared_direct(offset, data) {
                    return Ok(());
                }
                // Writing up to the exact logical end of the buffer: any trailing padding bytes
                // up to the physical 4-byte aligned size lie strictly past `self.size_bytes` and
                // cannot overwrite valid caller data.
                let aligned_len_u64 =
                    len_u64
                        .checked_next_multiple_of(align)
                        .ok_or(DeviceError::OutOfBounds {
                            offset,
                            size: len_u64,
                            buffer_size: self.size_bytes,
                        })?;
                let padded_len =
                    usize::try_from(aligned_len_u64).map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
                let mut padded = vec![0u8; padded_len];
                if let Some(dst) = padded.get_mut(..data.len()) {
                    dst.copy_from_slice(data);
                }
                self.queue
                    .write_buffer(self.backing.raw_buffer(), offset, &padded);
            } else {
                // Interior non-4-byte-aligned write would clobber adjacent bytes
                // `[offset + data.len() .. offset + aligned_len)` with zeros because WebGPU
                // `queue.write_buffer` requires 4-byte multiple length. Reject explicitly.
                return Err(DeviceError::UnalignedOffset {
                    offset: end,
                    required_alignment: align,
                });
            }
            if let Some(ref tracker) = self.queue_tracker {
                tracker.note_pending_queue_write();
            }
            if offset == 0 && end == self.size_bytes {
                self.backing.mark_tracker_initialized();
            }
            #[cfg(not(target_arch = "wasm32"))]
            self.record_and_maybe_flush_pending_writes(len_u64)?;
        }

        Ok(())
    }

    fn write_bytes_vectored(&self, offset: u64, slices: &[&[u8]]) -> Result<usize, DeviceError> {
        let total_len: usize = slices
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: u64::MAX,
                buffer_size: self.size_bytes,
            })?;
        if total_len == 0 {
            return Ok(0);
        }
        if let Some(ref lost) = self.lost
            && lost.load(Ordering::Acquire)
        {
            return Err(DeviceError::DeviceLost {
                reason: "WGPU device was marked lost before write_buffer dispatch".to_owned(),
            });
        }
        let len_u64 = u64::try_from(total_len).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let end = offset
            .checked_add(len_u64)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: len_u64,
                buffer_size: self.size_bytes,
            })?;
        if end > self.size_bytes {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: len_u64,
                buffer_size: self.size_bytes,
            });
        }
        let align = ::wgpu::COPY_BUFFER_ALIGNMENT;
        if !offset.is_multiple_of(align) {
            return Err(DeviceError::UnalignedOffset {
                offset,
                required_alignment: align,
            });
        }
        if len_u64.is_multiple_of(align)
            && let Some(non_zero) = core::num::NonZeroU64::new(len_u64)
            && let Some(mut view) =
                self.queue
                    .write_buffer_with(self.backing.raw_buffer(), offset, non_zero)
        {
            {
                let mut cur = 0usize;
                for &slice in slices {
                    if !slice.is_empty() {
                        let next_cur = cur.saturating_add(slice.len());
                        if next_cur > total_len {
                            return Err(DeviceError::OutOfBounds {
                                offset: offset.saturating_add(cur as u64),
                                size: slice.len() as u64,
                                buffer_size: self.size_bytes,
                            });
                        }
                        view.slice(cur..next_cur).copy_from_slice(slice);
                        cur = next_cur;
                    }
                }
            }
            if offset == 0 && end == self.size_bytes {
                self.backing.mark_tracker_initialized();
            }
            if let Some(ref tracker) = self.queue_tracker {
                tracker.note_pending_queue_write();
            }
            #[cfg(not(target_arch = "wasm32"))]
            self.record_and_maybe_flush_pending_writes(len_u64)?;
            return Ok(total_len);
        }
        if !len_u64.is_multiple_of(align) && end != self.size_bytes {
            return Err(DeviceError::UnalignedOffset {
                offset: end,
                required_alignment: align,
            });
        }
        let aligned_len_u64 =
            len_u64
                .checked_next_multiple_of(align)
                .ok_or(DeviceError::OutOfBounds {
                    offset,
                    size: len_u64,
                    buffer_size: self.size_bytes,
                })?;
        let padded_len = usize::try_from(aligned_len_u64).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let mut coalesced = Vec::with_capacity(padded_len);
        for &slice in slices {
            if !slice.is_empty() {
                coalesced.extend_from_slice(slice);
            }
        }
        if coalesced.len() < padded_len {
            coalesced.resize(padded_len, 0);
        }
        self.queue
            .write_buffer(self.backing.raw_buffer(), offset, &coalesced);
        if offset == 0 && end == self.size_bytes {
            self.backing.mark_tracker_initialized();
        }
        if let Some(ref tracker) = self.queue_tracker {
            tracker.note_pending_queue_write();
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.record_and_maybe_flush_pending_writes(len_u64)?;
        Ok(total_len)
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        #[cfg(target_arch = "wasm32")]
        {
            tracing::debug!(
                offset,
                out_len = out.len(),
                "synchronous read_bytes rejected on wasm32"
            );
            Err(DeviceError::Backend {
                message:
                    "synchronous read_bytes is unsupported on wasm32; use read_bytes_async instead"
                        .to_owned(),
            })
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let len_u64 = u64::try_from(out.len()).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;

            let end = offset
                .checked_add(len_u64)
                .ok_or(DeviceError::OutOfBounds {
                    offset,
                    size: len_u64,
                    buffer_size: self.size_bytes,
                })?;

            if end > self.size_bytes {
                return Err(DeviceError::OutOfBounds {
                    offset,
                    size: len_u64,
                    buffer_size: self.size_bytes,
                });
            }

            if out.is_empty() {
                return Ok(());
            }

            #[cfg(target_vendor = "apple")]
            if self.try_read_shared_direct(offset, out) {
                return Ok(());
            }

            let aligned_offset = offset & !(::wgpu::COPY_BUFFER_ALIGNMENT - 1);
            let prefix_u64 = offset - aligned_offset;
            let prefix_usize = usize::try_from(prefix_u64).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let copy_size = aligned_wgpu_buffer_size(prefix_u64.saturating_add(len_u64));

            let (staging, staging_cap) = self.take_or_create_read_staging(copy_size);
            let gen_opt = self.queue_tracker.as_ref().map(|t| t.note_submit());
            match self.copy_and_map_read_staging(
                &staging,
                aligned_offset,
                copy_size,
                prefix_usize,
                out,
            ) {
                Ok(()) => {
                    if let (Some(tracker), Some(epoch)) = (&self.queue_tracker, gen_opt) {
                        tracker.note_completed(epoch);
                    }
                    staging.unmap();
                    self.return_read_staging(staging, staging_cap);
                    Ok(())
                }
                Err(err) => {
                    staging.destroy();
                    Err(err)
                }
            }
        }
    }
}

#[cfg(test)]
#[cfg(not(target_arch = "wasm32"))]
mod tests;

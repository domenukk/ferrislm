//! Internal shared state backing [`crate::vulkan::Context`], buffers, and kernels.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use ash::{Device, Entry, Instance, vk};

use super::{features::Feature, info::DeviceInfo};
use crate::vulkan::{Error, Result};

/// Queue plus the command resources reused by every dispatch.
///
/// Vulkan queues, command pools and descriptor pools all require external
/// synchronisation, so they live behind a single mutex.
pub(crate) struct Submit {
    pub(crate) queue: vk::Queue,
    pub(crate) pool: vk::CommandPool,
    pub(crate) command_buffer: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    pub(crate) serial_semaphore: Option<vk::Semaphore>,
    pub(crate) last_serial_value: u64,
    pub(crate) last_waited_transfer_serial: u64,
}

/// External-synchronization guard and timeline state for the secondary transfer queue (`L180.D`).
#[derive(Default)]
pub(crate) struct TransferSubmit {
    pub(crate) last_serial_value: u64,
}

/// Shared state kept alive by every [`super::Context`], [`crate::vulkan::Buffer`] and [`crate::vulkan::Kernel`].
pub(crate) struct Inner {
    pub(crate) entry: Entry,
    pub(crate) instance: Instance,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: Device,
    pub(crate) owns_device: bool,
    pub(crate) queue_family: u32,
    pub(crate) compute_queue: vk::Queue,
    pub(crate) transfer_queue: Option<vk::Queue>,
    pub(crate) transfer_queue_family: Option<u32>,
    pub(crate) has_dedicated_transfer_queue: bool,
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) info: DeviceInfo,
    pub(crate) timeout: Duration,
    pub(crate) submit: Mutex<Submit>,
    pub(crate) compute_serial_semaphore: Option<vk::Semaphore>,
    pub(crate) last_compute_serial: AtomicU64,
    pub(crate) transfer_submit: Mutex<TransferSubmit>,
    pub(crate) transfer_serial_semaphore: Option<vk::Semaphore>,
    pub(crate) last_transfer_serial: AtomicU64,
    pub(crate) lost: AtomicBool,
    /// Shared `VkPipelineCache` guarded by a mutex so concurrent `vkCreateComputePipelines`
    /// and `vkGetPipelineCacheData` calls never race inside driver cache tables.
    pub(crate) pipeline_cache: Mutex<vk::PipelineCache>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) pipeline_cache_path: Option<PathBuf>,
    pub(crate) spirv_cache_dir: Option<PathBuf>,
    #[cfg(feature = "wgsl")]
    pub(crate) prebaked_spirv_tables:
        Vec<&'static [crate::vulkan::spirv_cache::PrebakedSpirvEntry]>,
    pub(crate) pipeline_cache_warm: bool,
    pub(crate) pipeline_cache_seeded_from:
        Option<crate::vulkan::pipeline_cache::PipelineCacheFreshness>,
    pub(crate) pipeline_cache_key: crate::vulkan::pipeline_cache::PipelineCacheKey,
    pub(crate) compile_counter: AtomicUsize,
    pub(crate) kernel_cache_misses: AtomicUsize,
    pub(crate) kernel_cache_hits: AtomicUsize,
    pub(crate) has_memory_budget: bool,
    pub(crate) has_memory_priority: bool,
    pub(crate) has_host_query_reset: bool,
    pub(crate) default_memory_priority: AtomicU8,
    pub(crate) memory_priority_counts: [AtomicU64; crate::device::MEMORY_PRIORITY_TIER_COUNT],
    pub(crate) memory_priority_bytes: [AtomicU64; crate::device::MEMORY_PRIORITY_TIER_COUNT],
    pub(crate) memory_priority_hw_chained: AtomicU64,
    /// Live device memory currently held by standalone buffers and heaps, in bytes.
    pub(crate) device_memory_bytes: AtomicU64,
    /// High-water mark of [`Inner::device_memory_bytes`], in bytes.
    pub(crate) peak_device_memory_bytes: AtomicU64,
    /// Reserved pure `DEVICE_LOCAL` VRAM headroom kept free during bulk weight spillover.
    pub(crate) pure_vram_reserve_bytes: AtomicU64,
    /// Timeline semaphore exported as `MTLSharedEvent` for Metal objects interop.
    pub(crate) metal_timeline_semaphore: Mutex<Option<vk::Semaphore>>,
    /// Lazily initialized double-buffered host-visible staging pool for pure `DEVICE_LOCAL` VRAM transfers.
    pub(crate) staging_pool: Mutex<Option<Arc<crate::vulkan::buffer::staging::StagingPool>>>,
}

impl Inner {
    pub(crate) fn is_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    pub(crate) fn mark_lost(&self) {
        self.lost.store(true, Ordering::SeqCst);
    }

    /// Optional context-local SPIR-V cache directory (`<cache_dir>/spirv`).
    pub(crate) fn spirv_cache_dir(&self) -> Option<&Path> {
        self.spirv_cache_dir.as_deref()
    }

    /// Returns context-local prebaked SPIR-V tables configured via `ContextBuilder::prebaked_spirv`.
    #[cfg(feature = "wgsl")]
    pub(crate) fn prebaked_spirv_tables(
        &self,
    ) -> &[&'static [crate::vulkan::spirv_cache::PrebakedSpirvEntry]] {
        &self.prebaked_spirv_tables
    }

    /// Queue families that every buffer must be shared between, or `None` when all work runs
    /// on a single queue family.
    ///
    /// When the secondary queue lives in a different family than the primary compute queue
    /// (`has_dedicated_transfer_queue`), the same buffers are read and written from both
    /// families without explicit queue-family ownership transfers, so buffers must be created
    /// with `VK_SHARING_MODE_CONCURRENT` over both families for their contents to stay defined.
    pub(crate) const fn concurrent_queue_families(&self) -> Option<[u32; 2]> {
        match self.transfer_queue_family {
            Some(transfer_family)
                if self.transfer_queue.is_some() && transfer_family != self.queue_family =>
            {
                Some([self.queue_family, transfer_family])
            }
            _ => None,
        }
    }

    /// Record `bytes` of device memory becoming live and update the high-water mark.
    pub(crate) fn record_device_alloc(&self, bytes: u64) {
        let live = self
            .device_memory_bytes
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        self.peak_device_memory_bytes
            .fetch_max(live, Ordering::Relaxed);
    }

    /// Record `bytes` of device memory being released.
    pub(crate) fn record_device_free(&self, bytes: u64) {
        self.device_memory_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub(crate) fn default_memory_priority(&self) -> crate::device::MemoryPriority {
        crate::device::MemoryPriority::from_tag(
            self.default_memory_priority.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn set_default_memory_priority(&self, priority: crate::device::MemoryPriority) {
        self.default_memory_priority
            .store(priority.to_tag(), Ordering::Relaxed);
    }

    pub(crate) fn record_priority_alloc(
        &self,
        priority: crate::device::MemoryPriority,
        bytes: u64,
        hw_chained: bool,
    ) {
        let idx = priority.as_index();
        if let Some(cnt) = self.memory_priority_counts.get(idx) {
            cnt.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(sum) = self.memory_priority_bytes.get(idx) {
            sum.fetch_add(bytes, Ordering::Relaxed);
        }
        if hw_chained {
            self.memory_priority_hw_chained
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn memory_priority_alloc_count(
        &self,
        priority: crate::device::MemoryPriority,
    ) -> u64 {
        self.memory_priority_counts
            .get(priority.as_index())
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    pub(crate) fn memory_priority_alloc_bytes(
        &self,
        priority: crate::device::MemoryPriority,
    ) -> u64 {
        self.memory_priority_bytes
            .get(priority.as_index())
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    pub(crate) fn check_not_lost(&self) -> Result<()> {
        if self.is_lost() {
            Err(Error::DeviceLost)
        } else {
            Ok(())
        }
    }

    pub(crate) fn set_object_name<T: vk::Handle>(&self, handle: T, name: &str) -> Result<()> {
        self.check_not_lost()?;
        let c_name = std::ffi::CString::new(name).map_err(|_err| Error::InvalidObjectName)?;
        let name_info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(handle)
            .object_name(&c_name);
        // SAFETY: `self.instance` and `self.device` are live Vulkan handles owned by `Inner`,
        // and we check `get_device_proc_addr` before invoking `VK_EXT_debug_utils`.
        let has_ext = unsafe {
            (self.instance.fp_v1_0().get_device_proc_addr)(
                self.device.handle(),
                c"vkSetDebugUtilsObjectNameEXT".as_ptr(),
            )
        }
        .is_some();
        if has_ext {
            let debug_utils = ash::ext::debug_utils::Device::new(&self.instance, &self.device);
            // SAFETY: `name_info` references a live `c_name` and valid `handle` on `self.device`.
            unsafe {
                debug_utils.set_debug_utils_object_name(&name_info)?;
            }
        }
        Ok(())
    }

    /// Returns `true` only when `VK_EXT_metal_objects` is enabled on the **logical** device.
    ///
    /// Checking `enabled_features` (not raw physical `features`) prevents invoking a null
    /// device extension pointer on contexts wrapped via `Context::from_raw_device`.
    pub(crate) const fn supports_metal_objects(&self) -> bool {
        self.info.enabled_features.contains(Feature::METAL_OBJECTS)
    }
}

impl std::fmt::Debug for Inner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("device", &self.info.name)
            .field("queue_family", &self.queue_family)
            .finish_non_exhaustive()
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        let pipeline_cache = *self.pipeline_cache.get_mut().unwrap_or_else(|err| {
            tracing::warn!("vulkan context pipeline_cache mutex poisoned on drop: {err}");
            err.into_inner()
        });
        // Persist pipeline cache only while the device is healthy (`VK_ERROR_DEVICE_LOST` makes
        // cache data queries unreliable or fatal on some drivers).
        if !self.is_lost()
            && let Some(path) = &self.pipeline_cache_path
            && let Err(e) = crate::vulkan::pipeline_cache::save_pipeline_cache(
                &self.device,
                pipeline_cache,
                path,
                &self.pipeline_cache_key,
            )
        {
            tracing::warn!("Failed to persist pipeline cache in drop: {e}");
        }

        // SAFETY: `Inner` is only dropped once the last `Arc` handle goes away, which
        // means no `Buffer` or `Kernel` referencing this device is alive any more.
        unsafe {
            if let Err(e) = self.device.device_wait_idle() {
                tracing::warn!("device_wait_idle failed during Context drop: {e}");
            }
        }

        let submit = self.submit.get_mut().unwrap_or_else(|err| {
            tracing::warn!("vulkan context submit mutex poisoned on drop: {err}");
            err.into_inner()
        });
        if let Some(sem) = submit.serial_semaphore.take() {
            // SAFETY: Semaphore belongs to this device and `device_wait_idle` completed above.
            unsafe {
                self.device.destroy_semaphore(sem, None);
            }
        }
        if let Some(sem) = self.transfer_serial_semaphore.take() {
            // SAFETY: Semaphore belongs to this device and `device_wait_idle` completed above.
            unsafe {
                self.device.destroy_semaphore(sem, None);
            }
        }
        // SAFETY: Fence belongs to this device.
        unsafe {
            self.device.destroy_fence(submit.fence, None);
        }
        // SAFETY: Command pool belongs to this device.
        unsafe {
            self.device.destroy_command_pool(submit.pool, None);
        }
        if let Some(path) = &self.pipeline_cache_path {
            crate::vulkan::pipeline_cache::forget_pipeline_cache(path, pipeline_cache);
        }
        // SAFETY: Pipeline cache belongs to this device.
        unsafe {
            self.device.destroy_pipeline_cache(pipeline_cache, None);
        }
        let staging = self
            .staging_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(pool) = staging {
            pool.destroy(&self.device);
        }
        let metal_sem = self
            .metal_timeline_semaphore
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(sem) = metal_sem {
            // SAFETY: Timeline semaphore was allocated on this device.
            unsafe {
                self.device.destroy_semaphore(sem, None);
            }
        }
        if self.owns_device {
            // SAFETY: Device is destroyed after all child resources are destroyed.
            unsafe {
                self.device.destroy_device(None);
            }
            // SAFETY: Instance is destroyed after all device resources are destroyed.
            unsafe {
                self.instance.destroy_instance(None);
            }
        }
    }
}

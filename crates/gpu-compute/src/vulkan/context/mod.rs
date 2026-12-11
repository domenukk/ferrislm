//! Vulkan instance, device and queue ownership.

mod accessors;
pub mod builder;
pub mod compute_device;
pub mod device;
pub mod features;
pub mod info;
mod inner;
mod interop;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use ash::{Device, Entry, Instance, vk};
pub use builder::ContextBuilder;
pub use compute_device::KernelCacheKey;
pub use device::{is_loader_available, load_entry};
pub use features::{
    EXT_COOPERATIVE_MATRIX, EXT_EXTERNAL_MEMORY_HOST, EXT_METAL_OBJECTS, EXT_SUBGROUP_SIZE_CONTROL,
    FEATURE_NAME_ATOMICS, FEATURE_NAME_BUFFER_DEVICE_ADDRESS, FEATURE_NAME_COOPERATIVE_MATRIX,
    FEATURE_NAME_EXTERNAL_MEMORY_HOST, FEATURE_NAME_F16, FEATURE_NAME_INT64,
    FEATURE_NAME_MEMORY_BUDGET, FEATURE_NAME_METAL_OBJECTS, FEATURE_NAME_SUBGROUP_SIZE_CONTROL,
    FEATURE_NAME_SUBGROUPS, FEATURE_NAME_TIMELINE_SEMAPHORES, FEATURE_NAME_TIMESTAMPS, Feature,
};
pub use info::{DeviceInfo, DeviceKind};
pub(crate) use inner::{Inner, Submit, TransferSubmit};

use self::{
    device::{compute_queue_family, create_device, create_instance, create_submit},
    info::{device_info, properties},
};
use crate::vulkan::{Error, Result, readback::PendingReadbacks};

/// Default wall-clock budget for a single [`crate::vulkan::Kernel::dispatch`].
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5 * 60);

/// Deterministic non-zero fallback BLAKE3 digest for Vulkan pipeline cache keys when no explicit bundle hash is supplied.
pub const DEFAULT_SHADER_BUNDLE_BLAKE3: [u8; 32] = *b"gpu-compute-shader-bundle-v00001";

const SPIRV_SUBDIR_NAME: &str = "spirv";

/// An initialised GPU compute device.
///
/// A `Context` owns the Vulkan instance, logical device and command queue. Cloning is
/// cheap — all clones share the same underlying device — and the GPU resources are
/// released once the last `Context`, [`crate::vulkan::Buffer`] and [`crate::vulkan::Kernel`] derived
/// from it are dropped, in any order.
#[derive(Debug, Clone)]
pub struct Context {
    pub(crate) inner: Arc<Inner>,
    /// Readbacks staged by [`crate::ComputeDevice::enqueue_read`], shared by every clone of this context.
    pub(crate) readbacks: Arc<PendingReadbacks>,
    /// Memoized compute kernels compiled via [`crate::device::ComputeDevice::compile`], shared by every clone of this context (`L153.D.1`).
    pub(crate) kernel_cache: Arc<Mutex<compute_device::KernelCacheMap>>,
}

impl Context {
    /// Creates a context on the best available device using default settings.
    ///
    /// # Errors
    ///
    /// See [`ContextBuilder::build`].
    pub fn new() -> Result<Self> {
        ContextBuilder::default().build()
    }

    /// Starts configuring a context.
    #[must_use]
    pub fn builder() -> ContextBuilder {
        ContextBuilder::default()
    }

    /// Lists every Vulkan device on this machine, best candidate first.
    ///
    /// The index of an entry can be passed to [`ContextBuilder::device_index`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::LoaderUnavailable`] if no Vulkan loader is installed, or
    /// [`Error::Vulkan`] if device enumeration fails.
    pub fn available_devices() -> Result<Vec<DeviceInfo>> {
        let entry = load_entry()?;
        let instance = create_instance(&entry, "gpu-compute", &[])?;
        let result = (|| -> Result<Vec<DeviceInfo>> {
            // SAFETY: The instance was just created successfully.
            let devices = unsafe { instance.enumerate_physical_devices()? };
            let mut infos: Vec<DeviceInfo> = devices
                .into_iter()
                .map(|pd| device_info(&instance, pd, Feature::NONE))
                .collect::<Result<_>>()?;
            infos.sort_by_key(|info| info.kind);
            Ok(infos)
        })();
        // SAFETY: Nothing was created from this throwaway instance.
        unsafe { instance.destroy_instance(None) };
        result
    }

    fn select_physical_device(
        instance: &Instance,
        device_index: Option<usize>,
    ) -> Result<vk::PhysicalDevice> {
        // SAFETY: The instance is valid.
        let mut candidates = unsafe { instance.enumerate_physical_devices()? };
        if candidates.is_empty() {
            return Err(Error::NoDevice);
        }
        candidates.sort_by_key(|&pd| DeviceKind::from_vk(properties(instance, pd).device_type));

        match device_index {
            Some(index) => candidates
                .get(index)
                .copied()
                .ok_or(Error::DeviceIndexOutOfRange {
                    requested: index,
                    available: candidates.len(),
                }),
            None => candidates.first().copied().ok_or(Error::NoDevice),
        }
    }

    fn select_device_and_queue(
        instance: &Instance,
        device_index: Option<usize>,
    ) -> Result<(vk::PhysicalDevice, u32)> {
        let pd = Self::select_physical_device(instance, device_index)?;
        let qf = compute_queue_family(instance, pd)?;
        Ok((pd, qf))
    }

    pub(crate) fn finish(
        entry: Entry,
        instance: Instance,
        builder: ContextBuilder,
    ) -> Result<Self> {
        let ContextBuilder {
            device_index,
            timeout,
            pipeline_cache_enabled,
            cache_dir,
            pipeline_cache_path,
            #[cfg(feature = "wgsl")]
            prebaked_spirv_tables,
            shader_bundle_blake3,
            required_features,
            device_extensions,
            ..
        } = builder;
        let resolved_pipeline_cache_path = pipeline_cache_path.or_else(|| {
            cache_dir
                .as_deref()
                .map(crate::vulkan::pipeline_cache::pipeline_cache_path_in_dir)
        });
        let (physical_device, queue_family) =
            match Self::select_device_and_queue(&instance, device_index) {
                Ok(pair) => pair,
                Err(e) => {
                    // SAFETY: Destroy instance on device selection error.
                    unsafe { instance.destroy_instance(None) };
                    return Err(e);
                }
            };

        // SAFETY: `physical_device` came from `enumerate_physical_devices`.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let created = match create_device(
            &instance,
            physical_device,
            queue_family,
            required_features,
            &device_extensions,
        ) {
            Ok(res) => res,
            Err(e) => {
                // SAFETY: Destroy instance on device creation failure.
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };
        let device = created.device;

        let submit = match create_submit(&device, queue_family) {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Destroy device on submit creation failure.
                unsafe {
                    device.destroy_device(None);
                }
                // SAFETY: Destroy instance on submit creation failure.
                unsafe {
                    instance.destroy_instance(None);
                }
                return Err(e);
            }
        };

        let info = match device_info(&instance, physical_device, created.enabled_features) {
            Ok(info) => info,
            Err(e) => {
                // SAFETY: Destroy fence on device_info failure.
                unsafe {
                    device.destroy_fence(submit.fence, None);
                }
                // SAFETY: Destroy command pool on device_info failure.
                unsafe {
                    device.destroy_command_pool(submit.pool, None);
                }
                // SAFETY: Destroy device on device_info failure.
                unsafe {
                    device.destroy_device(None);
                }
                // SAFETY: Destroy instance on device_info failure.
                unsafe {
                    instance.destroy_instance(None);
                }
                return Err(e);
            }
        };

        let cache_key = crate::vulkan::pipeline_cache::PipelineCacheKey::new(
            info.vendor_id,
            info.device_id,
            info.driver_version,
            info.pipeline_cache_uuid,
            shader_bundle_blake3.unwrap_or(DEFAULT_SHADER_BUNDLE_BLAKE3),
        );

        let spirv_cache_dir = cache_dir.as_deref().map(|dir| dir.join(SPIRV_SUBDIR_NAME));

        let cache_init = match crate::vulkan::pipeline_cache::init_pipeline_cache(
            &device,
            &cache_key,
            pipeline_cache_enabled,
            resolved_pipeline_cache_path,
        ) {
            Ok(init) => init,
            Err(e) => {
                // SAFETY: Destroy fence on pipeline cache failure.
                unsafe {
                    device.destroy_fence(submit.fence, None);
                }
                // SAFETY: Destroy command pool on pipeline cache failure.
                unsafe {
                    device.destroy_command_pool(submit.pool, None);
                }
                // SAFETY: Destroy device on pipeline cache failure.
                unsafe {
                    device.destroy_device(None);
                }
                // SAFETY: Destroy instance on pipeline cache failure.
                unsafe {
                    instance.destroy_instance(None);
                }
                return Err(e);
            }
        };

        let mut submit = submit;
        let compute_serial_semaphore =
            device::maybe_create_serial_timeline_semaphore(&device, &info);
        submit.serial_semaphore = compute_serial_semaphore;
        let transfer_serial_semaphore = if created.transfer_queue.is_some() {
            device::maybe_create_serial_timeline_semaphore(&device, &info)
        } else {
            None
        };

        Ok(Self {
            inner: Arc::new(Inner {
                info,
                memory_properties,
                entry,
                instance,
                physical_device,
                device,
                owns_device: true,
                queue_family,
                compute_queue: submit.queue,
                transfer_queue: created.transfer_queue,
                transfer_queue_family: created.transfer_queue_family,
                has_dedicated_transfer_queue: created.has_dedicated_transfer_queue,
                timeout,
                submit: Mutex::new(submit),
                compute_serial_semaphore,
                last_compute_serial: AtomicU64::new(0),
                transfer_submit: Mutex::new(TransferSubmit::default()),
                transfer_serial_semaphore,
                last_transfer_serial: AtomicU64::new(0),
                lost: AtomicBool::new(false),
                pipeline_cache: Mutex::new(cache_init.cache),
                cache_dir,
                pipeline_cache_path: cache_init.path,
                spirv_cache_dir,
                #[cfg(feature = "wgsl")]
                prebaked_spirv_tables,
                pipeline_cache_warm: cache_init.is_warm,
                pipeline_cache_seeded_from: cache_init.seeded_from,
                pipeline_cache_key: cache_key,
                compile_counter: AtomicUsize::new(0),
                kernel_cache_misses: AtomicUsize::new(0),
                kernel_cache_hits: AtomicUsize::new(0),
                has_memory_budget: created.has_memory_budget,
                has_memory_priority: created.has_memory_priority,
                has_host_query_reset: created.has_host_query_reset,
                default_memory_priority: AtomicU8::new(
                    crate::device::MemoryPriority::Normal.to_tag(),
                ),
                memory_priority_counts: [const { AtomicU64::new(0) };
                    crate::device::MEMORY_PRIORITY_TIER_COUNT],
                memory_priority_bytes: [const { AtomicU64::new(0) };
                    crate::device::MEMORY_PRIORITY_TIER_COUNT],
                memory_priority_hw_chained: AtomicU64::new(0),
                device_memory_bytes: AtomicU64::new(0),
                peak_device_memory_bytes: AtomicU64::new(0),
                pure_vram_reserve_bytes: AtomicU64::new(0),
                metal_timeline_semaphore: Mutex::new(None),
                staging_pool: Mutex::new(None),
            }),
            readbacks: Arc::new(PendingReadbacks::new()),
            kernel_cache: Arc::new(Mutex::new(compute_device::KernelCacheMap::new())),
        })
    }

    /// Wraps an externally owned Vulkan `Instance`, `PhysicalDevice`, and `Device` without
    /// destroying the device or instance when the returned [`Context`] is dropped.
    ///
    /// Because enabled extensions and features of the external logical device are unknown,
    /// `info.enabled_features` defaults to [`Feature::NONE`] so optional extension pointers
    /// (such as `VK_EXT_metal_objects`, `VK_EXT_external_memory_host`, or `hostQueryReset`) are
    /// never assumed active.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LoaderUnavailable`], [`Error::NoComputeQueue`], or [`Error::Vulkan`]
    /// if command pool, fence, or pipeline cache creation fails.
    pub fn from_raw_device(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        device: &Device,
    ) -> Result<Self> {
        let entry = load_entry()?;
        let queue_family = compute_queue_family(instance, physical_device)?;
        // SAFETY: `physical_device` belongs to `instance`.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let submit = create_submit(device, queue_family)?;
        let mut info = match device_info(instance, physical_device, Feature::NONE) {
            Ok(info) => info,
            Err(e) => {
                // SAFETY: Clean up submit fence on failure.
                unsafe { device.destroy_fence(submit.fence, None) };
                // SAFETY: Clean up submit command pool on failure.
                unsafe { device.destroy_command_pool(submit.pool, None) };
                return Err(e);
            }
        };
        // An externally owned logical device may not have created our secondary transfer queue,
        // so report no transfer queue in `DeviceInfo` to stay consistent with `transfer_queue_family_index()`.
        info.transfer_queue_family = None;
        info.has_async_transfer = false;
        let cache_key = crate::vulkan::pipeline_cache::PipelineCacheKey::new(
            info.vendor_id,
            info.device_id,
            info.driver_version,
            info.pipeline_cache_uuid,
            DEFAULT_SHADER_BUNDLE_BLAKE3,
        );
        let cache_init = match crate::vulkan::pipeline_cache::init_pipeline_cache(
            device, &cache_key, true, None,
        ) {
            Ok(init) => init,
            Err(e) => {
                // SAFETY: Clean up submit fence on failure.
                unsafe { device.destroy_fence(submit.fence, None) };
                // SAFETY: Clean up submit command pool on failure.
                unsafe { device.destroy_command_pool(submit.pool, None) };
                return Err(e);
            }
        };

        let mut submit = submit;
        let compute_serial_semaphore =
            device::maybe_create_serial_timeline_semaphore(device, &info);
        submit.serial_semaphore = compute_serial_semaphore;

        Ok(Self {
            inner: Arc::new(Inner {
                info,
                memory_properties,
                entry,
                instance: instance.clone(),
                physical_device,
                device: device.clone(),
                owns_device: false,
                queue_family,
                compute_queue: submit.queue,
                transfer_queue: None,
                transfer_queue_family: None,
                has_dedicated_transfer_queue: false,
                timeout: DEFAULT_TIMEOUT,
                submit: Mutex::new(submit),
                compute_serial_semaphore,
                last_compute_serial: AtomicU64::new(0),
                transfer_submit: Mutex::new(TransferSubmit::default()),
                transfer_serial_semaphore: None,
                last_transfer_serial: AtomicU64::new(0),
                lost: AtomicBool::new(false),
                pipeline_cache: Mutex::new(cache_init.cache),
                cache_dir: None,
                pipeline_cache_path: cache_init.path,
                spirv_cache_dir: None,
                #[cfg(feature = "wgsl")]
                prebaked_spirv_tables: Vec::new(),
                pipeline_cache_warm: cache_init.is_warm,
                pipeline_cache_seeded_from: cache_init.seeded_from,
                pipeline_cache_key: cache_key,
                compile_counter: AtomicUsize::new(0),
                kernel_cache_misses: AtomicUsize::new(0),
                kernel_cache_hits: AtomicUsize::new(0),
                has_memory_budget: false,
                has_memory_priority: false,
                has_host_query_reset: false,
                default_memory_priority: AtomicU8::new(
                    crate::device::MemoryPriority::Normal.to_tag(),
                ),
                memory_priority_counts: [const { AtomicU64::new(0) };
                    crate::device::MEMORY_PRIORITY_TIER_COUNT],
                memory_priority_bytes: [const { AtomicU64::new(0) };
                    crate::device::MEMORY_PRIORITY_TIER_COUNT],
                memory_priority_hw_chained: AtomicU64::new(0),
                device_memory_bytes: AtomicU64::new(0),
                peak_device_memory_bytes: AtomicU64::new(0),
                pure_vram_reserve_bytes: AtomicU64::new(0),
                metal_timeline_semaphore: Mutex::new(None),
                staging_pool: Mutex::new(None),
            }),
            readbacks: Arc::new(PendingReadbacks::new()),
            kernel_cache: Arc::new(Mutex::new(compute_device::KernelCacheMap::new())),
        })
    }

    /// Device memory currently held by buffers and heaps created from this context, in bytes.
    ///
    /// This is measured accounting of real `vkAllocateMemory` sizes, not an estimate.
    #[must_use]
    pub fn device_memory_bytes(&self) -> u64 {
        self.inner.device_memory_bytes.load(Ordering::Relaxed)
    }

    /// High-water mark of [`Context::device_memory_bytes`] since the context was created.
    #[must_use]
    pub fn peak_device_memory_bytes(&self) -> u64 {
        self.inner.peak_device_memory_bytes.load(Ordering::Relaxed)
    }

    /// Check if the context was marked as lost.
    ///
    /// # Errors
    /// Returns [`Error::DeviceLost`] if the device was previously marked as lost.
    pub fn check_not_lost(&self) -> Result<()> {
        self.inner.check_not_lost()
    }

    /// Returns whether the device is lost.
    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    /// Marks the device as lost.
    pub fn mark_lost(&self) {
        self.inner.mark_lost();
    }

    /// Creates a new [`crate::vulkan::command::CommandList`] for recording multiple dispatches and explicit
    /// barriers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if allocation fails.
    pub fn command_list(&self) -> Result<crate::vulkan::command::CommandList> {
        self.check_not_lost()?;
        crate::vulkan::command::CommandList::new(
            &self.inner,
            crate::vulkan::command::QueueType::Compute,
        )
    }

    /// Creates a new primary command list strictly for transfer operations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if allocation fails.
    pub fn transfer_command_list(&self) -> Result<crate::vulkan::command::CommandList> {
        self.check_not_lost()?;
        crate::vulkan::command::CommandList::new(
            &self.inner,
            crate::vulkan::command::QueueType::Transfer,
        )
    }

    /// Creates a new secondary command list for recording reusable sub-sequences.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if allocation fails.
    pub fn secondary_command_list(&self) -> Result<crate::vulkan::command::SecondaryCommandList> {
        self.check_not_lost()?;
        crate::vulkan::command::SecondaryCommandList::new_inner(&self.inner)
    }

    /// Creates a timeline semaphore initialized to `initial_value`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedFeature`] if timeline semaphores are not supported or enabled on the device.
    pub fn timeline_semaphore(
        &self,
        initial_value: u64,
    ) -> Result<crate::vulkan::command::TimelineSemaphore> {
        self.check_not_lost()?;
        if !self
            .inner
            .info
            .enabled_features
            .contains(Feature::TIMELINE_SEMAPHORES)
        {
            return Err(Error::UnsupportedFeature(Feature::TIMELINE_SEMAPHORES));
        }
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: create_info is valid and TIMELINE_SEMAPHORES is enabled.
        let handle = unsafe { self.inner.device.create_semaphore(&create_info, None)? };
        Ok(crate::vulkan::command::TimelineSemaphore {
            ctx: Arc::clone(&self.inner),
            handle,
            host_signals: Mutex::new(0),
        })
    }

    /// Flushes the current contents of the pipeline cache to disk.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or an error if the Vulkan pipeline
    /// cache data cannot be retrieved or written to disk.
    pub fn sync_pipeline_cache(&self) -> Result<()> {
        self.check_not_lost()?;
        if let Some(path) = &self.inner.pipeline_cache_path {
            let cache_guard = self
                .inner
                .pipeline_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            crate::vulkan::pipeline_cache::save_pipeline_cache(
                &self.inner.device,
                *cache_guard,
                path,
                &self.inner.pipeline_cache_key,
            )?;
        }
        Ok(())
    }

    /// Returns the per-context SPIR-V disk cache directory when configured via
    /// [`ContextBuilder::cache_dir`].
    #[must_use]
    pub fn spirv_cache_dir(&self) -> Option<&std::path::Path> {
        self.inner.spirv_cache_dir()
    }

    /// Returns the per-context cache directory configured via [`ContextBuilder::cache_dir`], if any (`L184.E`).
    #[must_use]
    pub fn cache_dir(&self) -> Option<&std::path::Path> {
        self.inner.cache_dir.as_deref()
    }

    /// Returns the resolved on-disk Vulkan pipeline cache file path for this context, if enabled (`L184.E`).
    #[must_use]
    pub fn pipeline_cache_path(&self) -> Option<&std::path::Path> {
        self.inner.pipeline_cache_path.as_deref()
    }

    /// Returns the raw Vulkan `VkPipelineCache` handle managed by this context (`L169.D.1`).
    #[must_use]
    pub fn vk_pipeline_cache(&self) -> vk::PipelineCache {
        *self
            .inner
            .pipeline_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns whether the pipeline cache was successfully loaded from disk on startup (`L83.G.1`).
    #[must_use]
    pub fn is_pipeline_cache_warm(&self) -> bool {
        self.inner.pipeline_cache_warm
    }

    /// What the pipeline cache was seeded with from disk on startup (`None` when it started
    /// empty); a stale-bundle seed lets unchanged kernels skip driver compilation.
    #[must_use]
    pub fn pipeline_cache_seeded_from(
        &self,
    ) -> Option<crate::vulkan::pipeline_cache::PipelineCacheFreshness> {
        self.inner.pipeline_cache_seeded_from
    }

    /// Returns the pipeline cache compatibility key (`L83.G.1`).
    #[must_use]
    pub fn pipeline_cache_key(&self) -> &crate::vulkan::pipeline_cache::PipelineCacheKey {
        &self.inner.pipeline_cache_key
    }

    /// Returns the properties and limits of the device this context runs on.
    #[must_use]
    pub fn device_info(&self) -> &DeviceInfo {
        &self.inner.info
    }

    /// Returns the human readable name of the selected device.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.inner.info.name
    }

    /// Returns the per-dispatch timeout configured on this context.
    #[must_use]
    pub fn timeout(&self) -> Duration {
        self.inner.timeout
    }

    /// Returns `true` if `VK_EXT_external_memory_host` is supported on the physical device.
    #[must_use]
    pub fn supports_external_memory_host(&self) -> bool {
        self.inner
            .info
            .features
            .contains(Feature::EXTERNAL_MEMORY_HOST)
    }

    /// Returns `true` if `VK_KHR_cooperative_matrix` is supported on the physical device.
    #[must_use]
    pub fn supports_cooperative_matrix(&self) -> bool {
        self.inner
            .info
            .features
            .contains(Feature::COOPERATIVE_MATRIX)
    }

    /// Returns `true` if `VK_EXT_metal_objects` is enabled on the logical device.
    #[must_use]
    pub fn supports_metal_objects(&self) -> bool {
        self.inner.supports_metal_objects()
    }

    /// Returns the minimum host pointer alignment for `VK_EXT_external_memory_host`, if supported.
    #[must_use]
    pub fn min_imported_host_pointer_alignment(&self) -> Option<vk::DeviceSize> {
        self.inner.info.min_imported_host_pointer_alignment
    }

    /// Creates a new timestamp query pool for profiling GPU execution.
    ///
    /// # Errors
    ///
    /// Returns a Vulkan error if query pool creation fails.
    pub fn create_timestamp_query_pool(
        &self,
        count: u32,
    ) -> Result<crate::vulkan::command::QueryPool> {
        crate::vulkan::command::QueryPool::new(&self.inner, count)
    }

    /// Blocks until every dispatch submitted through this context has finished.
    ///
    /// Dispatches already block until completion, so this is only needed after using
    /// the raw escape hatches below to submit work manually.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Vulkan`] if the device reports a lost or out-of-memory state.
    pub fn wait_idle(&self) -> Result<()> {
        // SAFETY: The device handle is valid for the lifetime of the context.
        unsafe { self.inner.device.device_wait_idle()? };
        Ok(())
    }
}

//! WGPU compute device implementation satisfying [`ComputeDevice`].

mod options;
mod readback;

use core::fmt;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

pub use options::WgpuDeviceOptions;
use readback::{PendingWgpuReadback, ReadbackCallbackState, ReadbackMapStatus};

#[cfg(target_arch = "wasm32")]
use super::error::WgpuError;
use super::{
    bind_group::BindGroupCache,
    buffer::{WgpuBuffer, aligned_wgpu_buffer_size},
    kernel::WgpuKernel,
    limits::build_device_caps,
    recorder::{ShadowBufferCache, WgpuCommandRecorder},
    submission::WgpuQueueTracker,
    uniform_ring::UniformBufferRing,
};
use crate::{
    buffer::{BufferDesc, BufferRef, DeviceBuffer},
    caps::DeviceCaps,
    device::{ComputeDevice, ReadBytesFuture, ReadbackTicket},
    error::DeviceError,
    kernel::{ComputeKernel, KernelSpec},
    readback::ERR_UNKNOWN_TICKET,
    recorder::CommandRecorder,
};

const ERR_NON_WGPU_BUFFER: &str = "buffer is not a WgpuBuffer";
const ERR_PENDING_READBACKS_POISONED: &str = "pending_readbacks mutex poisoned";
const ERR_READBACK_STATUS_POISONED: &str = "readback status mutex poisoned";
/// Reported when a completed submission wait leaves the readback's map callback unfired, which
/// would mean `wgpu` completed the copy without running the mapping it was issued for.
#[cfg(not(target_arch = "wasm32"))]
const ERR_READBACK_UNMAPPED_AFTER_WAIT: &str =
    "wgpu readback is still unmapped although its submission completed";
/// Reported when the blocking readback wait does not finish within [`READBACK_WAIT_TIMEOUT`].
#[cfg(not(target_arch = "wasm32"))]
const ERR_READBACK_WAIT_FAILED: &str = "wgpu readback wait failed";
const READBACK_ENCODER_LABEL: &str = "wgpu_enqueue_read_encoder";
/// Longest [`ComputeDevice::wait_read`] blocks for one readback before presuming the device hung;
/// the same bound the Vulkan backend places on a fence wait.
#[cfg(not(target_arch = "wasm32"))]
const READBACK_WAIT_TIMEOUT: core::time::Duration = core::time::Duration::from_secs(60);

use crate::{
    kernel::{KernelId, KernelSpecKey},
    trusted_shader::{WgpuShaderBoundsPolicy, resolve_wgpu_shader_bounds_policy},
};

type PipelineCacheKey = (KernelId, KernelSpecKey, WgpuShaderBoundsPolicy);
type PipelineCacheMap = BTreeMap<PipelineCacheKey, Arc<dyn ComputeKernel>>;

fn downcast_wgpu_buffer(buffer: &dyn DeviceBuffer) -> Result<&WgpuBuffer, DeviceError> {
    buffer
        .as_any()
        .downcast_ref::<WgpuBuffer>()
        .ok_or_else(|| DeviceError::Backend {
            message: ERR_NON_WGPU_BUFFER.to_owned(),
        })
}

/// The error every readback path reports for a ticket that is unknown or already consumed.
fn unknown_ticket(ticket: ReadbackTicket) -> DeviceError {
    DeviceError::Backend {
        message: format!("{ERR_UNKNOWN_TICKET}({})", ticket.0),
    }
}

/// An active compute device backed by WGPU.
pub struct WgpuDevice {
    name: String,
    caps: DeviceCaps,
    shader_bounds_policy: WgpuShaderBoundsPolicy,
    pipeline_cache: Option<crate::wgpu_send_sync::SendSyncWgpu<::wgpu::PipelineCache>>,
    #[cfg(not(target_arch = "wasm32"))]
    pipeline_cache_path: Option<std::path::PathBuf>,
    #[cfg(not(target_arch = "wasm32"))]
    pipeline_cache_warm: bool,
    #[cfg(target_vendor = "apple")]
    metal_interop: Option<Arc<crate::metal::MetalInteropContext>>,
    kernel_cache: Mutex<PipelineCacheMap>,
    compile_counter: core::sync::atomic::AtomicUsize,
    trusted_compile_counter: core::sync::atomic::AtomicUsize,
    metal_compile_counter: core::sync::atomic::AtomicUsize,
    lost: Arc<core::sync::atomic::AtomicBool>,
    explicit_lost: Arc<core::sync::atomic::AtomicBool>,
    last_error: Arc<Mutex<Option<String>>>,
    pending_readbacks: Mutex<BTreeMap<ReadbackTicket, PendingWgpuReadback>>,
    shadow_cache: Arc<ShadowBufferCache>,
    bind_group_cache: Arc<BindGroupCache>,
    uniform_ring: Arc<UniformBufferRing>,
    queue_tracker: Arc<WgpuQueueTracker>,
    queue: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Queue>,
    device: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Device>,
}

impl fmt::Debug for WgpuDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuDevice")
            .field("caps", &self.caps)
            .field("shader_bounds_policy", &self.shader_bounds_policy)
            .finish_non_exhaustive()
    }
}

impl WgpuDevice {
    /// Initializes a new WGPU compute device with default options.
    ///
    /// # Errors
    /// Returns [`DeviceError`] if adapter negotiation, limits checks, or creation fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, DeviceError> {
        Self::new_with_options(WgpuDeviceOptions::default())
    }

    /// Initializes a new WGPU compute device with explicit options.
    ///
    /// # Errors
    /// Returns [`DeviceError`] if adapter negotiation, limits checks, or creation fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_with_options(options: WgpuDeviceOptions) -> Result<Self, DeviceError> {
        futures::executor::block_on(Self::new_async(options))
    }

    /// Fails synchronously on `wasm32` (use [`Self::new_async`]).
    ///
    /// # Errors
    /// Always returns [`WgpuError::SyncInitUnsupportedOnWasm`].
    #[cfg(target_arch = "wasm32")]
    pub fn new() -> Result<Self, DeviceError> {
        Err(WgpuError::SyncInitUnsupportedOnWasm.into())
    }

    /// Fails synchronously on `wasm32` (use [`Self::new_async`]).
    ///
    /// # Errors
    /// Always returns [`WgpuError::SyncInitUnsupportedOnWasm`].
    #[cfg(target_arch = "wasm32")]
    pub fn new_with_options(_options: WgpuDeviceOptions) -> Result<Self, DeviceError> {
        Err(WgpuError::SyncInitUnsupportedOnWasm.into())
    }

    /// Asynchronously requests an adapter and initializes the compute device.
    ///
    /// # Errors
    /// Returns [`DeviceError`] if adapter selection or initialization fails.
    pub async fn new_async(options: WgpuDeviceOptions) -> Result<Self, DeviceError> {
        let power_preference = options
            .power_preference
            .unwrap_or(::wgpu::PowerPreference::HighPerformance);
        let crate::wgpu_send_sync::RequestedWgpuDevice {
            device,
            queue,
            info,
            required_limits,
            disable_subgroups,
        } = crate::wgpu_send_sync::request_wgpu_device(
            power_preference,
            options.force_downlevel_limits,
            options.force_disable_subgroups,
        )
        .await?;

        #[cfg(not(target_arch = "wasm32"))]
        let requested_policy = if options.trusted_shaders {
            WgpuShaderBoundsPolicy::Trusted
        } else {
            options.shader_bounds_policy
        };
        #[cfg(target_arch = "wasm32")]
        let requested_policy = options.shader_bounds_policy;
        let shader_bounds_policy = resolve_wgpu_shader_bounds_policy(requested_policy);
        tracing::info!(
            adapter_name = %info.name,
            adapter_backend = ?info.backend,
            device_type = ?info.device_type,
            driver = %info.driver,
            disable_subgroups,
            %shader_bounds_policy,
            "Selected WGPU compute adapter"
        );
        let mut caps = build_device_caps(
            &device.limits(),
            &device.features(),
            &info,
            disable_subgroups,
        );
        #[cfg(target_vendor = "apple")]
        let metal_interop = (info.backend == ::wgpu::Backend::Metal)
            .then(|| {
                crate::metal::MetalInteropContext::try_new(
                    &device,
                    &queue,
                    &caps,
                    options.cache_dir.as_deref(),
                )
            })
            .flatten()
            .map(Arc::new);
        #[cfg(target_vendor = "apple")]
        {
            caps.supports_metal_objects = metal_interop.as_ref().is_some_and(|c| c.is_msl_active());
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            caps.supports_metal_objects = info.backend == ::wgpu::Backend::Metal
                && crate::metal::wgpu_supports_metal_interop(&device)
                && !crate::metal::is_wgpu_metal_msl_disabled();
        }
        #[cfg(not(target_arch = "wasm32"))]
        let (pipeline_cache, pipeline_cache_path, pipeline_cache_warm) =
            crate::wgpu_pipeline_cache::init(
                &device,
                &caps,
                shader_bounds_policy,
                options.cache_dir.as_deref(),
                options.pipeline_cache_path,
            );
        #[cfg(target_arch = "wasm32")]
        let pipeline_cache = None;

        let lost = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let explicit_lost = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let last_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let lost_for_handler = Arc::clone(&lost);
        let last_error_for_handler = Arc::clone(&last_error);
        device.on_uncaptured_error(Arc::new(move |err| {
            let err_text = err.to_string();
            let is_fatal = matches!(
                err,
                ::wgpu::Error::OutOfMemory { .. } | ::wgpu::Error::Internal { .. }
            );
            if is_fatal {
                tracing::error!(error = %err_text, ?err, "WGPU fatal error on device (OutOfMemory/Internal)");
            } else {
                tracing::warn!(error = %err_text, ?err, "WGPU validation error on device (scoped, device not marked lost)");
            }
            record_uncaptured_error_state(
                &lost_for_handler,
                &last_error_for_handler,
                err_text,
                is_fatal,
            );
        }));

        let granted_uniform_alignment = u64::from(
            device
                .limits()
                .min_uniform_buffer_offset_alignment
                .max(required_limits.min_uniform_buffer_offset_alignment),
        );
        let uniform_ring = Arc::new(
            UniformBufferRing::new(device.to_arc(), queue.to_arc(), granted_uniform_alignment)
                .map_err(DeviceError::from)?,
        );
        let adapter_name = if info.name.trim().is_empty() {
            "wgpu".to_owned()
        } else {
            info.name
        };

        Ok(Self {
            name: adapter_name,
            device,
            queue,
            caps,
            shader_bounds_policy,
            uniform_ring,
            bind_group_cache: Arc::new(BindGroupCache::new()),
            pipeline_cache: pipeline_cache.map(crate::wgpu_send_sync::SendSyncWgpu::new),
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache_path,
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache_warm,
            #[cfg(target_vendor = "apple")]
            metal_interop,
            kernel_cache: Mutex::new(BTreeMap::new()),
            compile_counter: core::sync::atomic::AtomicUsize::new(0),
            trusted_compile_counter: core::sync::atomic::AtomicUsize::new(0),
            metal_compile_counter: core::sync::atomic::AtomicUsize::new(0),
            lost,
            explicit_lost,
            last_error,
            shadow_cache: Arc::new(ShadowBufferCache::new()),
            pending_readbacks: Mutex::new(BTreeMap::new()),
            queue_tracker: Arc::new(WgpuQueueTracker::new()),
        })
    }

    /// Returns the effective [`WgpuShaderBoundsPolicy`] active on this device (`L192.B`).
    #[must_use]
    pub const fn shader_bounds_policy(&self) -> WgpuShaderBoundsPolicy {
        self.shader_bounds_policy
    }

    /// Number of kernels compiled on this device via `create_shader_module_trusted` (`L192.B`).
    #[must_use]
    pub fn trusted_compile_count(&self) -> usize {
        self.trusted_compile_counter
            .load(core::sync::atomic::Ordering::Relaxed)
    }

    /// Number of native Apple Metal (`MSL` / `.metallib`) kernels compiled on this device (`L196.B`).
    #[must_use]
    pub fn metal_compile_count(&self) -> usize {
        self.metal_compile_counter
            .load(core::sync::atomic::Ordering::Relaxed)
    }

    /// Creates a concrete [`WgpuCommandRecorder`] bound to this device (supporting
    /// [`WgpuCommandRecorder::finish_into_replay_plan`] in addition to [`CommandRecorder`]; `L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::DeviceLost`] if this device has entered the lost state.
    pub fn new_recorder(&self) -> Result<WgpuCommandRecorder, DeviceError> {
        self.check_not_lost()?;
        let recorder = WgpuCommandRecorder::new(
            self.device.to_arc(),
            self.queue.to_arc(),
            self.caps.clone(),
            Arc::clone(&self.bind_group_cache),
            Arc::clone(&self.uniform_ring),
            Arc::clone(&self.shadow_cache),
        )
        .with_queue_tracker(Arc::clone(&self.queue_tracker))
        .with_error_tracking(Arc::clone(&self.lost), Arc::clone(&self.last_error));
        #[cfg(target_vendor = "apple")]
        let recorder = recorder.with_metal_interop(self.metal_interop.clone());
        Ok(recorder)
    }

    /// Number of kernels compiled on this device via checked `create_shader_module` (`L192.B`).
    #[must_use]
    pub fn checked_compile_count(&self) -> usize {
        self.compile_count()
            .saturating_sub(self.trusted_compile_count())
    }

    /// Returns the default on-disk path `<cache_dir>/wgpu_pipeline_cache_<vendor>_<device>_<driver>.bin` (`L169.B.3`).
    ///
    /// When `GPU_COMPUTE_CACHE_DIR` (or `set_cache_dir` / deprecated `FLM_PIPELINE_CACHE_DIR`)
    /// is configured, `<cache_dir>` is used directly without appending a `/gpu-compute` suffix.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn default_pipeline_cache_path(
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
    ) -> std::path::PathBuf {
        crate::wgpu_pipeline_cache::default_path(vendor_id, device_id, driver_version)
    }

    /// Returns the default on-disk pipeline cache path isolated by [`WgpuShaderBoundsPolicy`] (`L192.B`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn default_pipeline_cache_path_for_policy(
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
        bounds_policy: WgpuShaderBoundsPolicy,
    ) -> std::path::PathBuf {
        crate::wgpu_pipeline_cache::default_path_for_policy(
            vendor_id,
            device_id,
            driver_version,
            bounds_policy,
        )
    }

    /// Returns the active on-disk path for this device's persistent `wgpu::PipelineCache`, if configured (`L169.B.3`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn pipeline_cache_path(&self) -> Option<&std::path::Path> {
        self.pipeline_cache_path.as_deref()
    }

    /// Returns `true` if a valid warm `wgpu::PipelineCache` was loaded from disk on startup (`L169.B.3`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub const fn is_pipeline_cache_warm(&self) -> bool {
        self.pipeline_cache_warm
    }

    /// Returns `true` if this device is configured to compile first-party shaders without Naga's
    /// runtime bounds checks (`L188.M`, `L192.B`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub const fn trusted_shaders(&self) -> bool {
        self.shader_bounds_policy.is_trusted()
    }

    /// Returns `true` if the underlying adapter supports `wgpu::Features::PIPELINE_CACHE` (`L169.B.3`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub const fn has_hardware_pipeline_cache(&self) -> bool {
        self.pipeline_cache.is_some()
    }

    /// Creates a [`::wgpu::PipelineCache`] from `data` with `fallback: true`, returning `(cache, is_warm)` (`L169.B.3`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn create_pipeline_cache_with_fallback(
        &self,
        data: Option<&[u8]>,
    ) -> Option<(::wgpu::PipelineCache, bool)> {
        crate::wgpu_pipeline_cache::create_with_fallback(&self.device, data)
    }

    /// Atomically persists the current `wgpu::PipelineCache` data to disk (`L169.B.3`).
    ///
    /// Returns `Ok(true)` if cache bytes were written to disk, or `Ok(false)` if the adapter
    /// does not support `wgpu::Features::PIPELINE_CACHE` or has no cache path configured.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if creating the cache directory or writing the cache file fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_pipeline_cache(&self) -> Result<bool, DeviceError> {
        let saved_wgpu = crate::wgpu_pipeline_cache::save(
            self.pipeline_cache.as_deref(),
            self.pipeline_cache_path.as_deref(),
            &self.caps,
            self.shader_bounds_policy,
        )?;
        #[cfg(target_vendor = "apple")]
        let saved_metal = match self.metal_interop.as_ref() {
            Some(ctx) => ctx.persist_binary_archive()?,
            None => false,
        };
        #[cfg(not(target_vendor = "apple"))]
        let saved_metal = false;
        Ok(saved_wgpu || saved_metal)
    }

    /// Stable opaque identity token for the underlying `wgpu::Device` handle.
    #[must_use]
    pub(crate) fn device_identity_token(&self) -> usize {
        self.device.identity_token()
    }

    /// Returns a reference to the raw [`::wgpu::Device`].
    #[must_use]
    pub const fn raw_device(&self) -> &::wgpu::Device {
        self.device.inner()
    }

    /// Returns a cloned [`Arc`] handle to the underlying [`::wgpu::Device`].
    #[must_use]
    pub fn device_arc(&self) -> Arc<::wgpu::Device> {
        self.device.to_arc()
    }

    /// Returns a reference to the raw [`::wgpu::Queue`].
    #[must_use]
    pub const fn raw_queue(&self) -> &::wgpu::Queue {
        self.queue.inner()
    }

    /// Returns a cloned [`Arc`] handle to the underlying [`::wgpu::Queue`].
    #[must_use]
    pub fn queue_arc(&self) -> Arc<::wgpu::Queue> {
        self.queue.to_arc()
    }

    /// Returns a reference to the device's [`BindGroupCache`] (`L85.A.1`).
    #[must_use]
    pub const fn bind_group_cache(&self) -> &Arc<BindGroupCache> {
        &self.bind_group_cache
    }

    /// Returns a reference to the device's [`UniformBufferRing`] (`L85.A.1`).
    #[must_use]
    pub const fn uniform_ring(&self) -> &Arc<UniformBufferRing> {
        &self.uniform_ring
    }

    /// Returns a reference to the device's [`ShadowBufferCache`] (`L165.E.1`).
    #[must_use]
    pub const fn shadow_cache(&self) -> &Arc<ShadowBufferCache> {
        &self.shadow_cache
    }

    /// Returns the verbatim text of the most recent uncaptured [`::wgpu::Error`], if any (`L165.E.1`).
    #[must_use]
    pub fn last_error_message(&self) -> Option<String> {
        match self.last_error.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Records a diagnostic device error message and marks the device lost only when `fatal` is `true`
    /// (`OutOfMemory` / `Internal`, `L165.E.1`).
    pub fn record_uncaptured_error(&self, message: impl Into<String>, fatal: bool) {
        record_uncaptured_error_state(&self.lost, &self.last_error, message.into(), fatal);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn drain_queue_for_cache_reclaim(&self) {
        let epoch = self.queue_tracker.note_submit();
        let sub_idx = self.queue.submit(None);
        if let Err(err) = self.device.poll(::wgpu::PollType::Wait {
            submission_index: Some(sub_idx),
            timeout: None,
        }) {
            tracing::warn!(
                error = ?err,
                "wgpu poll during cache reclaim returned warning"
            );
        } else {
            self.queue_tracker.note_completed(epoch);
        }
    }

    /// Reclaims ephemeral scratch allocations (`ShadowBufferCache` and overflow uniform slabs in
    /// `UniformBufferRing`) without clearing `BindGroupCache`, draining in-flight native queue
    /// submissions first so buffers are never destroyed while referenced by GPU work.
    pub fn reclaim_ephemeral_buffers(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        self.drain_queue_for_cache_reclaim();
        let evicted_shadow_handles = self.shadow_cache().clear_returning_handles();
        for handle in evicted_shadow_handles {
            self.bind_group_cache().evict_buffer(handle);
        }
        self.uniform_ring().reset_and_shrink();
        super::buffer::reset_pending_write_bytes();
    }

    /// Resets transient device caches (`BindGroupCache`, `ShadowBufferCache`, `UniformBufferRing`),
    /// draining in-flight queue submissions first so overflow uniform slabs and shadow buffers are
    /// never destroyed while still referenced by GPU work, then clears non-explicit transient error
    /// state (`L165.E.1`).
    pub fn reset_transient_caches(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        self.drain_queue_for_cache_reclaim();
        self.bind_group_cache().clear();
        self.shadow_cache().clear();
        self.uniform_ring().reset_and_shrink();
        super::buffer::reset_pending_write_bytes();
        if !self
            .explicit_lost
            .load(core::sync::atomic::Ordering::Acquire)
        {
            self.lost
                .store(false, core::sync::atomic::Ordering::Release);
            match self.last_error.lock() {
                Ok(mut guard) => *guard = None,
                Err(poisoned) => *poisoned.into_inner() = None,
            }
        }
    }

    /// Locks the table of staged readbacks, reporting a poisoned lock as a backend error.
    fn lock_pending_readbacks(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, BTreeMap<ReadbackTicket, PendingWgpuReadback>>, DeviceError>
    {
        self.pending_readbacks.lock().map_err(|err| {
            tracing::error!("{ERR_PENDING_READBACKS_POISONED}: {err}");
            DeviceError::Backend {
                message: format!("{ERR_PENDING_READBACKS_POISONED}: {err}"),
            }
        })
    }

    /// Hands back the bytes of `ticket` once its map callback has reported the staging buffer
    /// mapped, or `None` while that callback is still outstanding.
    ///
    /// This only reads the callback's verdict; the caller has already polled or waited on the
    /// device, which is what makes `wgpu` run the callback. A failed mapping consumes the ticket.
    fn take_mapped_readback(
        &self,
        ticket: ReadbackTicket,
        waker: Option<&core::task::Waker>,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        let mut guard = self.lock_pending_readbacks()?;
        let current_status = {
            let entry = guard.get(&ticket).ok_or_else(|| unknown_ticket(ticket))?;
            let mut state_guard = entry.state.lock().map_err(|err| {
                tracing::error!("{ERR_READBACK_STATUS_POISONED}: {err}");
                DeviceError::Backend {
                    message: format!("{ERR_READBACK_STATUS_POISONED}: {err}"),
                }
            })?;
            if matches!(state_guard.status, ReadbackMapStatus::Pending)
                && let Some(w) = waker
            {
                state_guard.waker = Some(w.clone());
            }
            state_guard.status.clone()
        };

        match current_status {
            ReadbackMapStatus::Pending => return Ok(None),
            ReadbackMapStatus::Failed(message) => {
                guard.remove(&ticket);
                drop(guard);
                let detail = match self.last_error_message() {
                    Some(last) if !last.is_empty() => {
                        format!("{message} (wgpu device error: {last})")
                    }
                    _ => message,
                };
                return Err(DeviceError::Backend { message: detail });
            }
            ReadbackMapStatus::Ready => {}
        }

        let entry = guard
            .remove(&ticket)
            .ok_or_else(|| unknown_ticket(ticket))?;
        drop(guard);

        #[cfg(not(target_arch = "wasm32"))]
        if let Some((ref tracker, epoch)) = entry.queue_tracker {
            tracker.note_completed(epoch);
        }
        if let Some(bytes) = entry.ready_bytes {
            return Ok(Some(bytes));
        }

        let Some(staging) = entry.staging_buffer else {
            return Ok(Some(Vec::new()));
        };

        let mut out = Vec::with_capacity(entry.len);
        {
            let view = staging
                .slice(..entry.copy_size)
                .get_mapped_range()
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
            let start = entry.offset_in_staging;
            let end = start.saturating_add(entry.len);
            let slice = view.get(start..end).ok_or_else(|| DeviceError::Backend {
                message: format!(
                    "mapped staging range {}..{} exceeds {}",
                    start,
                    end,
                    view.len()
                ),
            })?;
            out.extend_from_slice(slice);
        }
        staging.unmap();
        if let Some((slot, cap)) = entry.staging_return {
            WgpuBuffer::return_read_staging_to_slot(&slot, staging, cap);
        }
        Ok(Some(out))
    }
    fn poll_device_read(
        &self,
        ticket: ReadbackTicket,
        waker: Option<&core::task::Waker>,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        let _status =
            self.device
                .poll(::wgpu::PollType::Poll)
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
        self.take_mapped_readback(ticket, waker)
    }
}

fn record_uncaptured_error_state(
    lost: &core::sync::atomic::AtomicBool,
    last_error: &Mutex<Option<String>>,
    err_text: String,
    fatal: bool,
) {
    match last_error.lock() {
        Ok(mut guard) => *guard = Some(err_text),
        Err(poisoned) => *poisoned.into_inner() = Some(err_text),
    }
    if fatal {
        lost.store(true, core::sync::atomic::Ordering::Release);
    }
}

impl WgpuDevice {
    fn check_not_lost(&self) -> Result<(), DeviceError> {
        if self.lost.load(core::sync::atomic::Ordering::Acquire) {
            let reason = match self.last_error_message() {
                Some(msg) if !msg.is_empty() => {
                    format!("WGPU device was marked lost: {msg}")
                }
                _ => "WGPU device was marked lost".to_owned(),
            };
            return Err(DeviceError::DeviceLost { reason });
        }
        Ok(())
    }
    fn alloc_init_opt(
        &self,
        desc: &BufferDesc,
        data: Option<&[u8]>,
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.check_not_lost()?;
        let buf = WgpuBuffer::allocate_init_with_cache(
            self.device.to_arc(),
            self.queue.to_arc(),
            desc,
            data,
            Some(Arc::clone(&self.bind_group_cache)),
            Some(Arc::clone(&self.lost)),
        )
        .map_err(DeviceError::from)?
        .with_queue_tracker(Arc::clone(&self.queue_tracker));
        Ok(buf.into_tracked_arc())
    }
}

impl crate::typed::BufferAllocator for WgpuDevice {
    fn alloc_buffer(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        ComputeDevice::alloc(self, desc)
    }

    fn alloc_buffer_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        ComputeDevice::alloc_init(self, desc, data)
    }

    fn alloc_buffer_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        ComputeDevice::alloc_init_with(self, desc, init)
    }

    fn alloc_buffer_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        ComputeDevice::alloc_init_chunks(self, desc, chunk_bytes, init_chunk)
    }
}

impl ComputeDevice for WgpuDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn backend_kind(&self) -> crate::device::BackendKind {
        crate::device::BackendKind::Wgpu
    }

    fn supports_msl(&self) -> bool {
        #[cfg(target_vendor = "apple")]
        {
            !self.is_lost()
                && self
                    .metal_interop
                    .as_ref()
                    .is_some_and(|ctx| ctx.is_msl_active())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            false
        }
    }

    fn export_metal_objects(&self) -> Option<crate::metal::MetalObjectsExport> {
        #[cfg(target_vendor = "apple")]
        {
            (!self.is_lost())
                .then_some(self.metal_interop.as_ref())
                .flatten()
                .map(|ctx| ctx.export())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            None
        }
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    #[cfg(feature = "wgsl")]
    fn target_dialect(&self) -> wgsl_tmpl::TargetDialect {
        wgsl_tmpl::TargetDialect::WebGpu
    }

    fn is_lost(&self) -> bool {
        self.lost.load(core::sync::atomic::Ordering::Acquire)
    }

    fn mark_lost(&self) -> Result<(), DeviceError> {
        self.explicit_lost
            .store(true, core::sync::atomic::Ordering::Release);
        self.lost.store(true, core::sync::atomic::Ordering::Release);
        Ok(())
    }

    fn memory_usage(&self) -> Option<crate::caps::MemoryUsage> {
        Some(super::buffer::current_memory_usage())
    }

    fn reclaim_ephemeral_buffers(&self) {
        Self::reclaim_ephemeral_buffers(self);
    }

    fn reclaim_transient_caches(&self) {
        Self::reset_transient_caches(self);
    }

    fn reset_transient_caches(&self) {
        Self::reset_transient_caches(self);
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc_init_opt(desc, None)
    }

    fn alloc_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc_init_opt(desc, Some(data))
    }

    fn alloc_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.check_not_lost()?;
        let buf = WgpuBuffer::allocate_init_fn_with_cache(
            self.device.to_arc(),
            self.queue.to_arc(),
            desc,
            init,
            Some(Arc::clone(&self.bind_group_cache)),
            Some(Arc::clone(&self.lost)),
        )
        .map_err(DeviceError::from)?
        .with_queue_tracker(Arc::clone(&self.queue_tracker));
        Ok(buf.into_tracked_arc())
    }

    fn alloc_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.check_not_lost()?;
        let buf = WgpuBuffer::allocate_init_chunks_with_cache(
            self.device.to_arc(),
            self.queue.to_arc(),
            desc,
            chunk_bytes,
            init_chunk,
            Some(Arc::clone(&self.bind_group_cache)),
            Some(Arc::clone(&self.lost)),
        )
        .map_err(DeviceError::from)?
        .with_queue_tracker(Arc::clone(&self.queue_tracker));
        Ok(buf.into_tracked_arc())
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.check_not_lost()?;
        let cache_key = (spec.id, spec.key(), self.shader_bounds_policy);
        let lock_cache = || {
            self.kernel_cache.lock().unwrap_or_else(|err| {
                tracing::warn!("kernel_cache mutex poisoned: {err}");
                err.into_inner()
            })
        };
        if let Some(cached) = lock_cache().get(&cache_key) {
            return Ok(Arc::clone(cached));
        }
        let compiled = match &spec.source {
            #[cfg(target_vendor = "apple")]
            crate::kernel::KernelSource::Msl { .. }
            | crate::kernel::KernelSource::Metallib { .. } => {
                let interop = self.metal_interop.as_deref().ok_or_else(|| {
                    DeviceError::CompilationFailed {
                        id: spec.id,
                        reason:
                            "native Metal MSL/Metallib interop is unavailable or disabled on this WgpuDevice"
                                .to_owned(),
                    }
                })?;
                WgpuKernel::compile_metal_with_interop(
                    &self.device,
                    self.uniform_ring.bind_group_layout(),
                    interop,
                    spec,
                )?
            }
            _ => WgpuKernel::compile_with_cache_and_policy(
                &self.device,
                self.uniform_ring.bind_group_layout(),
                self.pipeline_cache.as_deref(),
                self.shader_bounds_policy,
                spec,
            )
            .map_err(DeviceError::from)?,
        };
        let is_metal = compiled.is_metal_native();
        let used_trusted = !is_metal && compiled.shader_bounds_policy().is_trusted();
        let kernel: Arc<dyn ComputeKernel> = Arc::new(compiled);
        self.compile_counter
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        if is_metal {
            self.metal_compile_counter
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        if used_trusted {
            self.trusted_compile_counter
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        lock_cache().insert(cache_key, Arc::clone(&kernel));
        Ok(kernel)
    }

    fn sync_pipeline_cache(&self) -> Result<(), DeviceError> {
        self.check_not_lost()?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _saved = self.save_pipeline_cache()?;
        }
        Ok(())
    }

    fn compile_count(&self) -> usize {
        self.compile_counter
            .load(core::sync::atomic::Ordering::Relaxed)
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(self.new_recorder()?))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        let map_u64 = |v: usize| {
            u64::try_from(v).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })
        };
        let (offset_u64, len_u64) = (map_u64(offset)?, map_u64(len)?);
        let buf_size = buffer.size_bytes();
        if offset_u64
            .checked_add(len_u64)
            .is_none_or(|end| end > buf_size)
        {
            return Err(DeviceError::OutOfBounds {
                offset: offset_u64,
                size: len_u64,
                buffer_size: buf_size,
            });
        }

        let ticket = ReadbackTicket::next();
        if len == 0 {
            self.lock_pending_readbacks()?
                .insert(ticket, PendingWgpuReadback::empty_ready());
            return Ok(ticket);
        }

        let wgpu_buf = downcast_wgpu_buffer(buffer)?;

        #[cfg(target_vendor = "apple")]
        if let Some(direct_bytes) = wgpu_buf.try_read_shared_direct_vec(offset_u64, len) {
            self.lock_pending_readbacks()?
                .insert(ticket, PendingWgpuReadback::with_ready_bytes(direct_bytes));
            return Ok(ticket);
        }

        let aligned_offset = offset_u64 & !(::wgpu::COPY_BUFFER_ALIGNMENT - 1);
        let prefix_u64 = offset_u64 - aligned_offset;
        let offset_in_staging = usize::try_from(prefix_u64).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let copy_size = aligned_wgpu_buffer_size(prefix_u64.saturating_add(len_u64));
        let (staging_buffer, staging_cap) = wgpu_buf.take_or_create_read_staging(copy_size);

        let mut encoder = self
            .device
            .create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                label: Some(READBACK_ENCODER_LABEL),
            });
        encoder.copy_buffer_to_buffer(
            wgpu_buf.raw_buffer(),
            aligned_offset,
            &staging_buffer,
            0,
            copy_size,
        );
        #[cfg(not(target_arch = "wasm32"))]
        let submit_gen = self.queue_tracker.note_submit();
        let sub_idx = self.queue.submit(Some(encoder.finish()));
        tracing::trace!("enqueue_read staging submission: {:?}", sub_idx);

        let state = Arc::new(Mutex::new(ReadbackCallbackState {
            status: ReadbackMapStatus::Pending,
            waker: None,
        }));
        let state_cb = Arc::clone(&state);
        staging_buffer
            .slice(..copy_size)
            .map_async(::wgpu::MapMode::Read, move |res| {
                let next_status = res.map_or_else(
                    |err| {
                        tracing::error!("wgpu readback map_async failed: {err}");
                        ReadbackMapStatus::Failed(err.to_string())
                    },
                    |()| ReadbackMapStatus::Ready,
                );
                let mut guard = state_cb.lock().unwrap_or_else(|poisoned| {
                    tracing::error!("{ERR_READBACK_STATUS_POISONED} in callback: {poisoned}");
                    poisoned.into_inner()
                });
                guard.status = next_status;
                let waker = guard.waker.take();
                drop(guard);
                if let Some(w) = waker {
                    w.wake();
                }
            });

        self.lock_pending_readbacks()?.insert(
            ticket,
            PendingWgpuReadback {
                staging_buffer: Some(staging_buffer),
                staging_return: Some((Arc::clone(wgpu_buf.read_staging_slot()), staging_cap)),
                offset_in_staging,
                copy_size,
                len,
                ready_bytes: None,
                state,
                #[cfg(not(target_arch = "wasm32"))]
                submission: Some(crate::wgpu_send_sync::SendSyncWgpu::new(sub_idx)),
                #[cfg(not(target_arch = "wasm32"))]
                queue_tracker: Some((Arc::clone(&self.queue_tracker), submit_gen)),
            },
        );
        Ok(ticket)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.poll_device_read(ticket, None)
    }

    fn poll_read_with_waker(
        &self,
        ticket: ReadbackTicket,
        waker: &core::task::Waker,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        self.poll_device_read(ticket, Some(waker))
    }

    /// Parks in `wgpu`'s native submission wait until `ticket` finishes mapping (`L89.A.1`).
    #[cfg(not(target_arch = "wasm32"))]
    fn wait_read(&self, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
        if let Some(ready) = self.take_mapped_readback(ticket, None)? {
            return Ok(ready);
        }
        let submission = self
            .lock_pending_readbacks()?
            .get(&ticket)
            .ok_or_else(|| unknown_ticket(ticket))?
            .submission
            .clone();
        if let Some(submission_index) = submission {
            let poll_status = self
                .device
                .poll(::wgpu::PollType::Wait {
                    submission_index: Some(submission_index.inner().clone()),
                    timeout: Some(READBACK_WAIT_TIMEOUT),
                })
                .map_err(|e| DeviceError::ExecutionFailed {
                    reason: format!("{ERR_READBACK_WAIT_FAILED}: {e}"),
                })?;
            tracing::trace!(?poll_status, "wait_read device poll");
        }
        self.take_mapped_readback(ticket, None)?
            .ok_or_else(|| DeviceError::Backend {
                message: format!(
                    "{ERR_READBACK_UNMAPPED_AFTER_WAIT}: ReadbackTicket({})",
                    ticket.0
                ),
            })
    }

    fn read_bytes_async<'a>(&'a self, src: BufferRef<'a>) -> ReadBytesFuture<'a> {
        Box::pin(async move {
            downcast_wgpu_buffer(src.buffer)?
                .read_bytes_async(src.offset_bytes, src.len_bytes)
                .await
        })
    }
}

impl Drop for WgpuDevice {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if !self.is_lost()
            && let Err(err) = self.save_pipeline_cache()
        {
            tracing::warn!(error = %err, "Failed to persist WGPU pipeline cache in Drop");
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

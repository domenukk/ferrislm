//! Metal interoperability types for MoltenVK, `wgpu::hal::api::Metal`, precompiled `.metallib` /
//! `MTLBinaryArchive` disk caching, batched indirect command replay, and working-set residency limits.

pub mod binary_archive;
pub mod indirect_batch;
#[cfg(feature = "wgpu")]
pub mod shared_buffer;
pub mod wgpu_interop;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub use binary_archive::{
    METAL_ARCHIVE_ENVELOPE_HEADER_SIZE, METAL_ARCHIVE_ENVELOPE_MAGIC,
    METAL_ARCHIVE_ENVELOPE_VERSION, METALLIB_MAGIC, MetalBinaryArchiveKey, archive_path_in,
    current_os_version_hash, decode_archive_envelope, encode_archive_envelope,
    os_version_hash_from_str, validate_metallib_magic,
};
#[cfg(not(target_arch = "wasm32"))]
pub use binary_archive::{default_archive_path, load_archive_payload, save_archive_payload};
pub use indirect_batch::{MetalIndirectCommandBatch, MetalIndirectDispatchEntry};
pub use wgpu_interop::{
    ENV_DISABLE_WGPU_METAL_MSL, WgpuMetalBufferHandle, WgpuMetalInteropCaps,
    is_wgpu_metal_msl_disabled, is_wgpu_metal_msl_disabled_with_env,
};
#[cfg(feature = "wgpu")]
pub use wgpu_interop::{
    MetalInteropContext, MetalPassthroughSource, MetalValidatedPipeline,
    create_wgpu_metal_passthrough_module, dispatch_synchronized_metal_on_wgpu,
    export_wgpu_metal_buffer, export_wgpu_metal_objects, replay_synchronized_metal_batch_on_wgpu,
    wgpu_supports_metal_interop, with_wgpu_metal_shared_host_ptr,
};

static SIMULATED_METAL_WORKING_SET_ACTIVE: AtomicBool = AtomicBool::new(false);
static SIMULATED_METAL_WORKING_SET_BYTES: AtomicU64 = AtomicU64::new(0);
static LAST_METAL_WIRED_RESIDENCY_LIMIT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Sets a simulated `MTLDevice.recommendedMaxWorkingSetSize` override in bytes for testing (`L106.F.1`).
pub fn set_simulated_metal_recommended_max_working_set_size(override_bytes: Option<u64>) {
    match override_bytes {
        Some(bytes) => {
            SIMULATED_METAL_WORKING_SET_BYTES.store(bytes, Ordering::SeqCst);
            SIMULATED_METAL_WORKING_SET_ACTIVE.store(true, Ordering::SeqCst);
        }
        None => {
            SIMULATED_METAL_WORKING_SET_ACTIVE.store(false, Ordering::SeqCst);
        }
    }
}

/// Returns the simulated `MTLDevice.recommendedMaxWorkingSetSize` override if active (`L106.F.1`).
#[must_use]
pub fn simulated_metal_recommended_max_working_set_size() -> Option<u64> {
    if SIMULATED_METAL_WORKING_SET_ACTIVE.load(Ordering::SeqCst) {
        Some(SIMULATED_METAL_WORKING_SET_BYTES.load(Ordering::SeqCst))
    } else {
        None
    }
}

/// Queries `MTLDevice.recommendedMaxWorkingSetSize` on the system default Metal device (`L106.F.1`, `L170.B.1`).
///
/// Honors [`simulated_metal_recommended_max_working_set_size`] when active, and caches the native
/// `MTLCreateSystemDefaultDevice()` query in a process-wide `OnceLock` on Apple targets.
#[must_use]
pub fn query_system_default_metal_working_set_bytes() -> Option<u64> {
    if let Some(sim) = simulated_metal_recommended_max_working_set_size() {
        return Some(sim);
    }
    #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
    {
        apple::query_system_default_working_set_bytes()
    }
    #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
    {
        None
    }
}

/// Returns the most recently configured Metal wired residency limit in bytes (`L106.F.1`).
#[must_use]
pub fn last_configured_metal_wired_limit_bytes() -> u64 {
    LAST_METAL_WIRED_RESIDENCY_LIMIT_BYTES.load(Ordering::SeqCst)
}

/// Caps `device_local_budget_bytes` to `MTLDevice.recommendedMaxWorkingSetSize` on Apple Silicon (`L106.F.1`).
#[must_use]
pub const fn cap_device_local_budget_with_working_set(
    raw_device_local_budget_bytes: u64,
    recommended_max_working_set_size: u64,
) -> u64 {
    if recommended_max_working_set_size == 0 {
        return raw_device_local_budget_bytes;
    }
    if raw_device_local_budget_bytes > 0
        && raw_device_local_budget_bytes < recommended_max_working_set_size
    {
        raw_device_local_budget_bytes
    } else {
        recommended_max_working_set_size
    }
}

/// Clamps a requested wired residency budget to `MTLDevice.recommendedMaxWorkingSetSize` (`L106.F.1`).
#[must_use]
pub const fn clamp_wired_residency_to_working_set(
    requested_wired_bytes: u64,
    recommended_max_working_set_size: u64,
) -> u64 {
    if recommended_max_working_set_size > 0
        && recommended_max_working_set_size < requested_wired_bytes
    {
        recommended_max_working_set_size
    } else {
        requested_wired_bytes
    }
}

/// Strongly-typed opaque handle to a native `id<MTLDevice>` exported via `VK_EXT_metal_objects`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct MtlDeviceHandle(*mut core::ffi::c_void);

// SAFETY: `id<MTLDevice>` is a thread-safe Objective-C Metal protocol reference.
unsafe impl Send for MtlDeviceHandle {}
// SAFETY: `id<MTLDevice>` is a thread-safe Objective-C Metal protocol reference.
unsafe impl Sync for MtlDeviceHandle {}

impl MtlDeviceHandle {
    /// Wraps a raw `id<MTLDevice>` pointer.
    #[must_use]
    pub const fn from_raw(ptr: *mut core::ffi::c_void) -> Self {
        Self(ptr)
    }

    /// Returns the raw `id<MTLDevice>` pointer.
    #[must_use]
    pub const fn as_raw(self) -> *mut core::ffi::c_void {
        self.0
    }

    /// Returns `true` if the underlying pointer is null.
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0.is_null()
    }
}

/// Strongly-typed opaque handle to a native `id<MTLCommandQueue>` exported via `VK_EXT_metal_objects`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct MtlCommandQueueHandle(*mut core::ffi::c_void);

// SAFETY: `id<MTLCommandQueue>` is a thread-safe Objective-C Metal protocol reference.
unsafe impl Send for MtlCommandQueueHandle {}
// SAFETY: `id<MTLCommandQueue>` is a thread-safe Objective-C Metal protocol reference.
unsafe impl Sync for MtlCommandQueueHandle {}

impl MtlCommandQueueHandle {
    /// Wraps a raw `id<MTLCommandQueue>` pointer.
    #[must_use]
    pub const fn from_raw(ptr: *mut core::ffi::c_void) -> Self {
        Self(ptr)
    }

    /// Returns the raw `id<MTLCommandQueue>` pointer.
    #[must_use]
    pub const fn as_raw(self) -> *mut core::ffi::c_void {
        self.0
    }

    /// Returns `true` if the underlying pointer is null.
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0.is_null()
    }
}

impl core::fmt::Pointer for MtlCommandQueueHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Pointer::fmt(&self.0, f)
    }
}

/// Strongly-typed opaque handle to a native `id<MTLSharedEvent>` exported via `VK_EXT_metal_objects`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct MtlSharedEventHandle(*mut core::ffi::c_void);

// SAFETY: `id<MTLSharedEvent>` is a thread-safe Objective-C Metal protocol reference.
unsafe impl Send for MtlSharedEventHandle {}
// SAFETY: `id<MTLSharedEvent>` is a thread-safe Objective-C Metal protocol reference.
unsafe impl Sync for MtlSharedEventHandle {}

impl MtlSharedEventHandle {
    /// Wraps a raw `id<MTLSharedEvent>` pointer.
    #[must_use]
    pub const fn from_raw(ptr: *mut core::ffi::c_void) -> Self {
        Self(ptr)
    }

    /// Returns the raw `id<MTLSharedEvent>` pointer.
    #[must_use]
    pub const fn as_raw(self) -> *mut core::ffi::c_void {
        self.0
    }

    /// Returns `true` if the underlying pointer is null.
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0.is_null()
    }
}

/// Strongly-typed opaque handle to a native `id<MTLBuffer>` exported via `VK_EXT_metal_objects`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct MtlBufferHandle(*mut core::ffi::c_void);

// SAFETY: `id<MTLBuffer>` is a thread-safe Objective-C Metal protocol reference.
unsafe impl Send for MtlBufferHandle {}
// SAFETY: `id<MTLBuffer>` is a thread-safe Objective-C Metal protocol reference.
unsafe impl Sync for MtlBufferHandle {}

impl MtlBufferHandle {
    /// Wraps a raw `id<MTLBuffer>` pointer.
    #[must_use]
    pub const fn from_raw(ptr: *mut core::ffi::c_void) -> Self {
        Self(ptr)
    }

    /// Returns the raw `id<MTLBuffer>` pointer.
    #[must_use]
    pub const fn as_raw(self) -> *mut core::ffi::c_void {
        self.0
    }

    /// Returns `true` if the underlying pointer is null.
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0.is_null()
    }
}

/// Retained handle to an in-flight or completed native `id<MTLCommandBuffer>` (`L196.B`).
///
/// Allows consecutive native Metal compute dispatches on a shared `MTLCommandQueue` to commit
/// asynchronously without mid-stream stalls while still letting [`crate::recorder::Submission::wait`]
/// block on exact completion (and inspect `MTLCommandBufferStatusError`) when native Metal was the
/// final segment submitted.
#[derive(Debug)]
pub struct MtlCommandBufferHandle(*mut core::ffi::c_void);

// SAFETY: `id<MTLCommandBuffer>` completion query/wait and retain/release are thread-safe in Metal.
unsafe impl Send for MtlCommandBufferHandle {}
// SAFETY: Shared references only invoke thread-safe `status`, `error`, and `waitUntilCompleted`.
unsafe impl Sync for MtlCommandBufferHandle {}

impl MtlCommandBufferHandle {
    /// Creates an empty, already-completed handle sentinel.
    #[must_use]
    pub const fn default_completed() -> Self {
        Self(core::ptr::null_mut())
    }

    #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
    pub(crate) const fn from_retained(ptr: *mut core::ffi::c_void) -> Self {
        Self(ptr)
    }

    /// Returns `true` if the underlying `id<MTLCommandBuffer>` pointer is null.
    #[must_use]
    pub const fn is_null(&self) -> bool {
        self.0.is_null()
    }

    /// Non-blocking check returning `true` once the command buffer reaches `Completed` or `Error`.
    #[must_use]
    pub fn is_completed(&self) -> bool {
        if self.0.is_null() {
            return true;
        }
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            apple::command_buffer_is_completed(self.0)
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            tracing::trace!("MtlCommandBufferHandle::is_completed on non-Apple host");
            true
        }
    }

    /// Blocks until this `MTLCommandBuffer` finishes on the GPU, surfacing any execution error.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::DeviceError::ExecutionFailed`] if Metal reports `MTLCommandBufferStatusError`.
    pub fn wait_until_completed(&self) -> Result<(), crate::error::DeviceError> {
        if self.0.is_null() {
            return Ok(());
        }
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            apple::wait_command_buffer_apple(self.0)
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            tracing::trace!("MtlCommandBufferHandle::wait_until_completed on non-Apple host");
            Ok(())
        }
    }
}

impl Drop for MtlCommandBufferHandle {
    fn drop(&mut self) {
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        if !self.0.is_null() {
            // SAFETY: `self.0` holds a +1 retained `id<MTLCommandBuffer>` owned exclusively by `self`.
            unsafe {
                apple::objc_release(self.0);
            }
        }
    }
}

/// Retained handle to a native Apple `id<MTLBinaryArchive>` for hardware pipeline caching (`L196.B`).
#[derive(Debug)]
pub struct MetalBinaryArchive {
    raw: *mut core::ffi::c_void,
    dirty: AtomicBool,
}

// SAFETY: Access to `MetalBinaryArchive` mutation is serialized by callers and `MTLBinaryArchive` is thread-safe.
unsafe impl Send for MetalBinaryArchive {}
// SAFETY: `MTLBinaryArchive` reads during pipeline creation are thread-safe in Metal.
unsafe impl Sync for MetalBinaryArchive {}

impl MetalBinaryArchive {
    /// Opens an `id<MTLBinaryArchive>` on `device`, optionally hydrating from verified `initial_metallib_bytes`.
    #[must_use]
    pub fn open(device: MtlDeviceHandle, initial_metallib_bytes: Option<&[u8]>) -> Option<Self> {
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            let raw = apple::create_binary_archive_apple(device, initial_metallib_bytes)?;
            Some(Self {
                raw,
                dirty: AtomicBool::new(false),
            })
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            tracing::trace!(
                device_null = device.is_null(),
                initial_len = initial_metallib_bytes.map_or(0, <[u8]>::len),
                "MetalBinaryArchive unavailable on non-Apple target"
            );
            None
        }
    }

    /// Returns the raw `id<MTLBinaryArchive>` pointer.
    #[must_use]
    pub const fn as_raw(&self) -> *mut core::ffi::c_void {
        self.raw
    }

    /// Returns `true` when new compute pipelines were added since creation or last serialization.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
    pub(crate) fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    /// Serializes this `MTLBinaryArchive` into raw `.metallib` payload bytes when dirty.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::DeviceError::Backend`] if Metal archive serialization fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn serialize_if_dirty(&self) -> Result<Option<Vec<u8>>, crate::error::DeviceError> {
        if !self.is_dirty() || self.raw.is_null() {
            return Ok(None);
        }
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            let bytes = apple::serialize_binary_archive_apple(self.raw)?;
            self.dirty.store(false, Ordering::Release);
            Ok(Some(bytes))
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            Ok(None)
        }
    }
}

impl Drop for MetalBinaryArchive {
    fn drop(&mut self) {
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        if !self.raw.is_null() {
            // SAFETY: `self.raw` holds a +1 retained `id<MTLBinaryArchive>` owned by `self`.
            unsafe {
                apple::objc_release(self.raw);
            }
        }
    }
}

/// Typed binding of an exported [`MtlBufferHandle`] with a byte offset for [`MetalComputeKernel::dispatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MtlBufferBinding {
    /// Exported `id<MTLBuffer>` handle.
    pub buffer: MtlBufferHandle,
    /// Byte offset into the buffer (`setBuffer:offset:atIndex:`).
    pub offset_bytes: u64,
}

impl MtlBufferBinding {
    /// Creates a new [`MtlBufferBinding`] at `offset_bytes`.
    #[must_use]
    pub const fn new(buffer: MtlBufferHandle, offset_bytes: u64) -> Self {
        Self {
            buffer,
            offset_bytes,
        }
    }
}

/// Native Metal objects exported from a Vulkan context via `VK_EXT_metal_objects`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalObjectsExport {
    /// Typed handle to the underlying `id<MTLDevice>`.
    pub mtl_device: MtlDeviceHandle,
    /// Typed handle to the underlying `id<MTLCommandQueue>`.
    pub mtl_command_queue: MtlCommandQueueHandle,
    /// Typed handle to the underlying `id<MTLSharedEvent>` synchronization event.
    pub mtl_shared_event: MtlSharedEventHandle,
}

impl MetalObjectsExport {
    /// Creates a new [`MetalObjectsExport`] from typed Metal handles.
    #[must_use]
    pub const fn from_handles(
        mtl_device: MtlDeviceHandle,
        mtl_command_queue: MtlCommandQueueHandle,
        mtl_shared_event: MtlSharedEventHandle,
    ) -> Self {
        Self {
            mtl_device,
            mtl_command_queue,
            mtl_shared_event,
        }
    }

    /// Creates a new [`MetalObjectsExport`] from raw Metal pointers.
    #[must_use]
    pub const fn new(
        mtl_device: *mut core::ffi::c_void,
        mtl_command_queue: *mut core::ffi::c_void,
        mtl_shared_event: *mut core::ffi::c_void,
    ) -> Self {
        Self {
            mtl_device: MtlDeviceHandle::from_raw(mtl_device),
            mtl_command_queue: MtlCommandQueueHandle::from_raw(mtl_command_queue),
            mtl_shared_event: MtlSharedEventHandle::from_raw(mtl_shared_event),
        }
    }

    /// Returns the underlying `id<MTLDevice>` handle.
    #[must_use]
    pub const fn mtl_device(&self) -> MtlDeviceHandle {
        self.mtl_device
    }

    /// Returns the underlying `id<MTLCommandQueue>` handle.
    #[must_use]
    pub const fn mtl_command_queue(&self) -> MtlCommandQueueHandle {
        self.mtl_command_queue
    }

    /// Returns the underlying `id<MTLSharedEvent>` handle.
    #[must_use]
    pub const fn mtl_shared_event(&self) -> MtlSharedEventHandle {
        self.mtl_shared_event
    }

    /// Returns `true` if the export contains valid non-null Metal device and queue handles.
    #[must_use]
    pub const fn is_supported(&self) -> bool {
        !self.mtl_device.is_null() && !self.mtl_command_queue.is_null()
    }

    /// Returns `true` if the exported `MTLDevice` supports hardware `simdgroup_matrix` (`Apple7+` / `Mac2`).
    #[must_use]
    pub fn supports_simdgroup_matrix(&self) -> bool {
        if !self.is_supported() {
            return false;
        }
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            apple::query_device_supports_simdgroup_matrix(self.mtl_device)
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            tracing::trace!("MetalObjectsExport::supports_simdgroup_matrix on non-Apple host");
            false
        }
    }

    /// Queries `MTLDevice.recommendedMaxWorkingSetSize` in bytes (`L106.F.1`).
    #[must_use]
    pub fn query_recommended_max_working_set_size(&self) -> Option<u64> {
        if let Some(sim) = simulated_metal_recommended_max_working_set_size() {
            return Some(sim);
        }
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            if let Some(bytes) = apple::query_device_working_set_bytes(self.mtl_device) {
                return Some(bytes);
            }
        }
        None
    }

    /// Configures the Metal wired residency limit to
    /// `min(requested_wired_bytes, recommendedMaxWorkingSetSize)` (`L106.F.1`).
    #[must_use]
    pub fn configure_wired_residency_limit(
        &self,
        requested_wired_bytes: u64,
        fallback_recommended_max: u64,
    ) -> u64 {
        let rec_max = match self.query_recommended_max_working_set_size() {
            Some(queried) if queried > 0 => queried,
            _ => fallback_recommended_max,
        };
        let limit = clamp_wired_residency_to_working_set(requested_wired_bytes, rec_max);
        LAST_METAL_WIRED_RESIDENCY_LIMIT_BYTES.store(limit, Ordering::SeqCst);
        limit
    }

    /// Compiles a Metal Shading Language (`MSL`) compute kernel on this exported `MTLDevice`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::DeviceError::CompilationFailed`] if the Metal compiler rejects the
    /// shader source, the entry point function is missing, or pipeline state creation fails.
    pub fn compile_msl_kernel(
        &self,
        id: crate::kernel::KernelId,
        entry_point: &str,
        msl_source: &str,
        workgroup_size: [u32; 3],
        push_constant_size: u32,
    ) -> Result<MetalComputeKernel, crate::error::DeviceError> {
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            apple::compile_msl_kernel_with_archive_apple(
                *self,
                id,
                entry_point,
                msl_source,
                workgroup_size,
                push_constant_size,
                None,
            )
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            Err(crate::error::DeviceError::CompilationFailed {
                id,
                reason: format!(
                    "Metal MSL kernel compilation for entry '{}' ({} bytes, wg={:?}, push={}B, supported={}) requires an Apple target (macOS/iOS)",
                    entry_point,
                    msl_source.len(),
                    workgroup_size,
                    push_constant_size,
                    self.is_supported()
                ),
            })
        }
    }

    /// Compiles a precompiled Apple `.metallib` (`MTLB`) binary payload on this exported `MTLDevice` (`L188.I`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::DeviceError::CompilationFailed`] if the `.metallib` magic header is
    /// invalid, the entry point function is missing, pipeline creation fails, or the host is not Apple.
    pub fn compile_metallib_kernel(
        &self,
        id: crate::kernel::KernelId,
        entry_point: &str,
        metallib_bytes: &[u8],
        workgroup_size: [u32; 3],
        push_constant_size: u32,
    ) -> Result<MetalComputeKernel, crate::error::DeviceError> {
        if !validate_metallib_magic(metallib_bytes) {
            return Err(crate::error::DeviceError::CompilationFailed {
                id,
                reason: format!(
                    "precompiled metallib for entry '{entry_point}' ({} bytes) is missing MTLB magic header",
                    metallib_bytes.len()
                ),
            });
        }
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            apple::compile_metallib_kernel_with_archive_apple(
                *self,
                id,
                entry_point,
                metallib_bytes,
                workgroup_size,
                push_constant_size,
                None,
            )
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            Err(crate::error::DeviceError::CompilationFailed {
                id,
                reason: format!(
                    "Metal .metallib compilation for entry '{}' ({} bytes, wg={:?}, push={}B, supported={}) requires an Apple target (macOS/iOS)",
                    entry_point,
                    metallib_bytes.len(),
                    workgroup_size,
                    push_constant_size,
                    self.is_supported()
                ),
            })
        }
    }
    /// Compiles a Metal Shading Language (`MSL`) compute kernel using an optional
    /// [`MetalBinaryArchive`] for persistent hardware binary caching (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::DeviceError::CompilationFailed`] if compilation fails or if
    /// `workgroup_size` exceeds the pipeline's `maxTotalThreadsPerThreadgroup`.
    pub fn compile_msl_kernel_with_archive(
        &self,
        id: crate::kernel::KernelId,
        entry_point: &str,
        msl_source: &str,
        workgroup_size: [u32; 3],
        push_constant_size: u32,
        archive: Option<&MetalBinaryArchive>,
    ) -> Result<MetalComputeKernel, crate::error::DeviceError> {
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            apple::compile_msl_kernel_with_archive_apple(
                *self,
                id,
                entry_point,
                msl_source,
                workgroup_size,
                push_constant_size,
                archive,
            )
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            let archive_present = archive.is_some();
            Err(crate::error::DeviceError::CompilationFailed {
                id,
                reason: format!(
                    "Metal MSL kernel compilation for entry '{entry_point}' ({} bytes, wg={workgroup_size:?}, push={push_constant_size}B, archive={archive_present}, supported={}) requires an Apple target (macOS/iOS)",
                    msl_source.len(),
                    self.is_supported()
                ),
            })
        }
    }

    /// Compiles a precompiled Apple `.metallib` (`MTLB`) binary payload using an optional
    /// [`MetalBinaryArchive`] (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::DeviceError::CompilationFailed`] if the header is invalid,
    /// compilation fails, or `workgroup_size` exceeds `maxTotalThreadsPerThreadgroup`.
    pub fn compile_metallib_kernel_with_archive(
        &self,
        id: crate::kernel::KernelId,
        entry_point: &str,
        metallib_bytes: &[u8],
        workgroup_size: [u32; 3],
        push_constant_size: u32,
        archive: Option<&MetalBinaryArchive>,
    ) -> Result<MetalComputeKernel, crate::error::DeviceError> {
        if !validate_metallib_magic(metallib_bytes) {
            return Err(crate::error::DeviceError::CompilationFailed {
                id,
                reason: format!(
                    "precompiled metallib for entry '{entry_point}' ({} bytes) is missing MTLB magic header",
                    metallib_bytes.len()
                ),
            });
        }
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            apple::compile_metallib_kernel_with_archive_apple(
                *self,
                id,
                entry_point,
                metallib_bytes,
                workgroup_size,
                push_constant_size,
                archive,
            )
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            let archive_present = archive.is_some();
            Err(crate::error::DeviceError::CompilationFailed {
                id,
                reason: format!(
                    "Metal .metallib compilation for entry '{entry_point}' ({} bytes, wg={workgroup_size:?}, push={push_constant_size}B, archive={archive_present}, supported={}) requires an Apple target (macOS/iOS)",
                    metallib_bytes.len(),
                    self.is_supported()
                ),
            })
        }
    }
}

/// Default hardware threadgroup ceiling reported on synthetic test handles.
#[cfg(any(
    test,
    all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))
))]
pub(crate) const DEFAULT_METAL_MAX_THREADS_PER_THREADGROUP: u32 = 1024;
/// Standard Apple GPU SIMD-group width in lanes.
#[cfg(any(
    test,
    all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))
))]
pub(crate) const DEFAULT_METAL_THREAD_EXECUTION_WIDTH: u32 = 32;

/// A compiled native Apple Metal compute pipeline (`id<MTLComputePipelineState>`) created via
/// `VK_EXT_metal_objects` or `wgpu::hal::api::Metal` interoperability.
#[derive(Debug)]
pub struct MetalComputeKernel {
    id: crate::kernel::KernelId,
    mtl_command_queue: MtlCommandQueueHandle,
    pipeline_state: *mut core::ffi::c_void,
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
}

// SAFETY: `id<MTLComputePipelineState>` and `id<MTLCommandQueue>` are thread-safe Metal objects.
unsafe impl Send for MetalComputeKernel {}
// SAFETY: `id<MTLComputePipelineState>` and `id<MTLCommandQueue>` are thread-safe Metal objects.
unsafe impl Sync for MetalComputeKernel {}

impl crate::kernel::ComputeKernel for MetalComputeKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> crate::kernel::KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }

    fn push_constant_size(&self) -> u32 {
        self.push_constant_size
    }
}

impl Drop for MetalComputeKernel {
    fn drop(&mut self) {
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        if !self.pipeline_state.is_null() {
            // SAFETY: `self.pipeline_state` is a retained Objective-C object owned by `self`.
            unsafe {
                apple::objc_release(self.pipeline_state);
            }
        }
    }
}

impl MetalComputeKernel {
    /// Returns the underlying `id<MTLCommandQueue>` handle.
    #[must_use]
    pub const fn mtl_command_queue(&self) -> MtlCommandQueueHandle {
        self.mtl_command_queue
    }

    /// Returns the underlying `id<MTLComputePipelineState>` handle.
    #[must_use]
    pub const fn pipeline_state(&self) -> *mut core::ffi::c_void {
        self.pipeline_state
    }

    /// Returns the declared inline constant (`setBytes`) size in bytes.
    #[must_use]
    pub const fn push_constant_size(&self) -> u32 {
        self.push_constant_size
    }

    /// Returns the hardware `MTLComputePipelineState.maxTotalThreadsPerThreadgroup` limit (`L196.B`).
    #[must_use]
    pub const fn max_total_threads_per_threadgroup(&self) -> u32 {
        self.max_total_threads_per_threadgroup
    }

    /// Returns the hardware `MTLComputePipelineState.threadExecutionWidth` SIMD-group width (`L196.B`).
    #[must_use]
    pub const fn thread_execution_width(&self) -> u32 {
        self.thread_execution_width
    }

    /// Encodes and executes a compute pass on the underlying `MTLCommandQueue` using the
    /// exported [`MtlBufferBinding`] handles and inline constant bytes (`setBytes`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::DeviceError`] if command buffer creation or encoding fails.
    pub fn dispatch(
        &self,
        grid: crate::dispatch::Dispatch,
        mtl_buffers: &[MtlBufferBinding],
        push_constants: &[u8],
    ) -> Result<(), crate::error::DeviceError> {
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            apple::dispatch_raw_metal_apple(
                self.mtl_command_queue,
                self.pipeline_state,
                self.workgroup_size,
                self.push_constant_size,
                grid,
                mtl_buffers,
                push_constants,
            )
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            Err(crate::error::DeviceError::Unsupported(format!(
                "Metal compute dispatch requires macOS or iOS (grid={grid:?}, buffers={}, push_bytes={}/{}, queue={:p}, pipeline={:p})",
                mtl_buffers.len(),
                push_constants.len(),
                self.push_constant_size(),
                self.mtl_command_queue(),
                self.pipeline_state(),
            )))
        }
    }
}

#[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
pub(crate) mod apple;

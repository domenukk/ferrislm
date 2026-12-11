//! Zero-dependency `wgpu::hal::api::Metal` interop bridge for macOS and iOS (`L188.I`, `L196.B`).
//!
//! Bridges an active `wgpu` device/queue/buffer on Apple Silicon into `gpu-compute`'s
//! zero-dependency `Metal.framework` layer without adding any new Cargo crates:
//! 1. Exports `id<MTLDevice>` and `id<MTLCommandQueue>` via `wgpu::hal::api::Metal`
//!    (`supports_metal_objects = true` on Apple Silicon `wgpu`).
//! 2. Exports zero-copy `WgpuMetalBufferHandle` bindings and coherent UMA host pointers
//!    (`MTLBuffer.contents()` + `newBufferWithBytesNoCopy`) with strict bounds validation.
//! 3. Caches native `MTLComputePipelineState` + persistent BLAKE3-verified `MTLBinaryArchive`
//!    artifacts in [`MetalInteropContext`] and lowers `KernelSource::{Msl, Metallib}` into
//!    zero-copy native Metal `wgpu::ComputePipeline`s (`wgpu::Features::PASSTHROUGH_SHADERS`),
//!    honoring [`ENV_DISABLE_WGPU_METAL_MSL`].
//! 4. Synchronizes native [`MetalComputeKernel`] and [`MetalIndirectCommandBatch`] submissions
//!    on the shared `MTLCommandQueue`.

#[cfg(feature = "wgpu")]
use core::ptr::NonNull;
use std::ffi::OsStr;
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
use std::path::PathBuf;
#[cfg(feature = "wgpu")]
use std::{
    borrow::Cow,
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex},
};

#[cfg(feature = "wgpu")]
use super::{
    MetalBinaryArchive, MetalBinaryArchiveKey, MetalComputeKernel, MetalIndirectCommandBatch,
    MetalObjectsExport,
};
use super::{MtlBufferBinding, MtlBufferHandle};
#[cfg(feature = "wgpu")]
use crate::{caps::DeviceCaps, dispatch::Dispatch, error::DeviceError, kernel::KernelId};

/// Environment variable disabling native Metal MSL / `.metallib` compilation and dispatch on Apple
/// `wgpu` contexts (`"1"` or `"true"` case-insensitive forces fallback to portable WGSL; `L196.B`).
pub const ENV_DISABLE_WGPU_METAL_MSL: &str = "GPU_COMPUTE_DISABLE_WGPU_METAL_MSL";

const ENV_TRUTHY_ONE: &str = "1";
const ENV_TRUTHY_TRUE: &str = "true";
const ENV_FALSY_ZERO: &str = "0";
const ENV_FALSY_FALSE: &str = "false";

#[cfg(feature = "wgpu")]
const DEFAULT_INTEROP_ARCHIVE_TAG: &[u8] = b"gpu-compute-wgpu-metal-interop-archive-v1";
#[cfg(feature = "wgpu")]
const ERR_METAL_PSO_CACHE_POISONED: &str = "MetalInteropContext pipeline cache mutex poisoned";

/// Pure resolver evaluating a caller-supplied [`ENV_DISABLE_WGPU_METAL_MSL`] value (`L196.B`).
///
/// Returns `true` iff `env_value` trims to `"1"` or ASCII case-insensitive `"true"`.
#[must_use]
pub fn is_wgpu_metal_msl_disabled_with_env(env_value: Option<&OsStr>) -> bool {
    let Some(raw) = env_value else {
        return false;
    };
    let Some(text) = raw.to_str() else {
        tracing::warn!(
            env = ENV_DISABLE_WGPU_METAL_MSL,
            "ignoring non-UTF-8 GPU_COMPUTE_DISABLE_WGPU_METAL_MSL value; keeping Metal MSL enabled"
        );
        return false;
    };
    let trimmed = text.trim();
    if trimmed.is_empty()
        || trimmed == ENV_FALSY_ZERO
        || trimmed.eq_ignore_ascii_case(ENV_FALSY_FALSE)
    {
        return false;
    }
    if trimmed == ENV_TRUTHY_ONE || trimmed.eq_ignore_ascii_case(ENV_TRUTHY_TRUE) {
        return true;
    }
    tracing::warn!(
        env = ENV_DISABLE_WGPU_METAL_MSL,
        value = %trimmed,
        "unrecognized GPU_COMPUTE_DISABLE_WGPU_METAL_MSL value (expected 0/false or 1/true); keeping Metal MSL enabled"
    );
    false
}

/// Returns `true` when [`ENV_DISABLE_WGPU_METAL_MSL`] disables native Metal MSL on `wgpu` (`L196.B`).
#[must_use]
pub fn is_wgpu_metal_msl_disabled() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        tracing::trace!("Metal MSL bridge unconditionally disabled on wasm32");
        true
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let val = std::env::var_os(ENV_DISABLE_WGPU_METAL_MSL);
        is_wgpu_metal_msl_disabled_with_env(val.as_deref())
    }
}

/// Zero-copy exported Apple `id<MTLBuffer>` view + combined byte offset derived from a
/// `wgpu::Buffer` slice (`L196.B`).
#[derive(Debug)]
pub struct WgpuMetalBufferHandle {
    buffer: MtlBufferHandle,
    offset_bytes: u64,
    size_bytes: u64,
    #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
    owns_retain: bool,
}

impl WgpuMetalBufferHandle {
    /// Wraps a borrowed `id<MTLBuffer>` handle, combined byte offset, and validated byte length.
    #[must_use]
    pub const fn from_borrowed(
        buffer: MtlBufferHandle,
        offset_bytes: u64,
        size_bytes: u64,
    ) -> Self {
        Self {
            buffer,
            offset_bytes,
            size_bytes,
            #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
            owns_retain: false,
        }
    }

    #[cfg(all(feature = "wgpu", target_vendor = "apple"))]
    const fn from_retained(buffer: MtlBufferHandle, offset_bytes: u64, size_bytes: u64) -> Self {
        Self {
            buffer,
            offset_bytes,
            size_bytes,
            owns_retain: true,
        }
    }

    /// Returns the underlying `id<MTLBuffer>` handle.
    #[must_use]
    pub const fn buffer(&self) -> MtlBufferHandle {
        self.buffer
    }

    /// Returns the combined byte offset for `setBuffer:offset:atIndex:`.
    #[must_use]
    pub const fn offset_bytes(&self) -> u64 {
        self.offset_bytes
    }

    /// Returns the validated slice length in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// Converts this handle into an [`MtlBufferBinding`] for `setBuffer:offset:atIndex:`.
    #[must_use]
    pub const fn as_binding(&self) -> MtlBufferBinding {
        MtlBufferBinding::new(self.buffer, self.offset_bytes)
    }
}

impl Drop for WgpuMetalBufferHandle {
    fn drop(&mut self) {
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        if self.owns_retain && !self.buffer.is_null() {
            // SAFETY: `self.buffer` holds a +1 retained no-copy `id<MTLBuffer>` wrapper.
            unsafe {
                super::apple::objc_release(self.buffer.as_raw());
            }
        }
    }
}

/// Validates that `[offset_bytes .. offset_bytes + size_bytes)` is non-empty and fits within
/// `buffer_size`.
#[cfg(any(feature = "wgpu", test))]
#[must_use]
pub(crate) const fn validate_buffer_export_range(
    buffer_size: u64,
    offset_bytes: u64,
    size_bytes: u64,
) -> bool {
    if size_bytes == 0 {
        return false;
    }
    match offset_bytes.checked_add(size_bytes) {
        Some(end) => end <= buffer_size,
        None => false,
    }
}

/// Returns `true` if `device` is backed by Apple's native `wgpu::hal::api::Metal` backend
/// and supports zero-dependency native Metal object interop.
#[cfg(feature = "wgpu")]
#[must_use]
pub fn wgpu_supports_metal_interop(device: &::wgpu::Device) -> bool {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: Querying `as_hal::<Metal>` inspects the active HAL backend type read-only.
        unsafe { device.as_hal::<::wgpu::hal::api::Metal>().is_some() }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        tracing::trace!(
            max_bind_groups = device.limits().max_bind_groups,
            "wgpu Metal interop unavailable on non-Apple host"
        );
        false
    }
}

/// Exports native `id<MTLDevice>` and `id<MTLCommandQueue>` handles from a `wgpu` Metal
/// device/queue pair with zero extra Cargo dependencies.
///
/// Returns `None` on non-Apple targets or when `wgpu` is running on a non-Metal backend.
#[cfg(feature = "wgpu")]
#[must_use]
pub fn export_wgpu_metal_objects(
    device: &::wgpu::Device,
    queue: &::wgpu::Queue,
) -> Option<MetalObjectsExport> {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: `device` is a live `wgpu::Device`; we extract its read-only `id<MTLDevice>`
        // pointer valid for the lifetime of the device.
        let mtl_dev = unsafe {
            device.as_hal::<::wgpu::hal::api::Metal>().map(|hal_dev| {
                let raw_ref = &**hal_dev.raw_device();
                core::ptr::from_ref(raw_ref)
                    .cast::<core::ffi::c_void>()
                    .cast_mut()
            })
        }?;
        // SAFETY: `queue` is a live `wgpu::Queue` backed by the same Metal device; we extract its
        // read-only `id<MTLCommandQueue>` pointer valid for the lifetime of the queue.
        let mtl_queue = unsafe {
            queue.as_hal::<::wgpu::hal::api::Metal>().map(|hal_queue| {
                let raw_ref = hal_queue.as_raw();
                core::ptr::from_ref(raw_ref)
                    .cast::<core::ffi::c_void>()
                    .cast_mut()
            })
        }?;
        if mtl_dev.is_null() || mtl_queue.is_null() {
            return None;
        }
        Some(MetalObjectsExport::new(
            mtl_dev,
            mtl_queue,
            core::ptr::null_mut(),
        ))
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        tracing::trace!(
            max_bind_groups = device.limits().max_bind_groups,
            queue_ptr = ?core::ptr::from_ref(queue),
            "export_wgpu_metal_objects unavailable on non-Apple host"
        );
        None
    }
}

/// Exports a zero-copy [`WgpuMetalBufferHandle`] (`id<MTLBuffer>` + combined byte offset) for
/// `buffer[offset_bytes .. offset_bytes + size_bytes)` via `wgpu::hal::api::Metal` (`L196.B`).
///
/// Strictly enforces `size_bytes > 0` and `offset_bytes + size_bytes <= buffer.size()`. On Apple
/// Silicon unified memory (`MAP_READ | MAP_WRITE`), wraps the underlying page-aligned UMA range via
/// `newBufferWithBytesNoCopy` with zero copies and zero private-field layout assumptions; returns
/// `None` for out-of-bounds slices, non-mappable private buffers, or non-Apple backends.
#[cfg(feature = "wgpu")]
#[must_use]
pub fn export_wgpu_metal_buffer(
    device: &::wgpu::Device,
    buffer: &::wgpu::Buffer,
    offset_bytes: u64,
    size_bytes: u64,
) -> Option<WgpuMetalBufferHandle> {
    let total_size = buffer.size();
    if !validate_buffer_export_range(total_size, offset_bytes, size_bytes) {
        return None;
    }
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: Extracts the read-only `id<MTLDevice>` handle for the live `wgpu::Device`.
        let mtl_dev = unsafe {
            device.as_hal::<::wgpu::hal::api::Metal>().map(|hal_dev| {
                let raw_ref = &**hal_dev.raw_device();
                super::MtlDeviceHandle::from_raw(
                    core::ptr::from_ref(raw_ref)
                        .cast::<core::ffi::c_void>()
                        .cast_mut(),
                )
            })
        }?;
        let end_bytes = offset_bytes.checked_add(size_bytes)?;
        let (mtl_buf, combined_offset) =
            with_wgpu_metal_shared_host_ptr(device, buffer, end_bytes, |base_ptr| {
                super::apple::create_no_copy_shared_buffer_apple(
                    mtl_dev,
                    base_ptr,
                    offset_bytes,
                    size_bytes,
                )
            })??;
        Some(WgpuMetalBufferHandle::from_retained(
            mtl_buf,
            combined_offset,
            size_bytes,
        ))
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        tracing::trace!(
            max_bind_groups = device.limits().max_bind_groups,
            total_size,
            offset_bytes,
            size_bytes,
            "export_wgpu_metal_buffer unavailable on non-Apple target"
        );
        None
    }
}

/// RAII guard balancing `wgpu::hal::Device::map_buffer` with `unmap_buffer` on macOS/iOS (`L188.I`).
#[cfg(all(feature = "wgpu", target_vendor = "apple"))]
struct MetalHalUnmapGuard<'a> {
    dev: &'a <::wgpu::hal::api::Metal as ::wgpu::hal::Api>::Device,
    buf: &'a <::wgpu::hal::api::Metal as ::wgpu::hal::Api>::Buffer,
}

#[cfg(all(feature = "wgpu", target_vendor = "apple"))]
impl Drop for MetalHalUnmapGuard<'_> {
    fn drop(&mut self) {
        use ::wgpu::hal::Device as _;
        // SAFETY: Paired 1-to-1 with a successful `map_buffer` after the caller closure returns.
        unsafe {
            self.dev.unmap_buffer(self.buf);
        }
    }
}

/// Maps a shared Apple Metal `wgpu::Buffer` directly for host access via the Metal HAL.
#[cfg(feature = "wgpu")]
pub fn with_wgpu_metal_shared_host_ptr<R>(
    device: &::wgpu::Device,
    buffer: &::wgpu::Buffer,
    size_bytes: u64,
    f: impl FnOnce(NonNull<u8>) -> R,
) -> Option<R> {
    #[cfg(target_vendor = "apple")]
    use ::wgpu::hal::Device as _;

    if size_bytes == 0 || size_bytes > buffer.size() {
        return None;
    }
    let usage = buffer.usage();
    if !usage.contains(::wgpu::BufferUsages::MAP_READ)
        && !usage.contains(::wgpu::BufferUsages::MAP_WRITE)
    {
        return None;
    }
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: Borrows the underlying Metal HAL device for the duration of this scope.
        let hal_dev = unsafe { device.as_hal::<::wgpu::hal::api::Metal>() }?;
        // SAFETY: Borrows the underlying Metal HAL buffer for the duration of this scope.
        let hal_buf = unsafe { buffer.as_hal::<::wgpu::hal::api::Metal>() }?;
        // SAFETY: `size_bytes <= buffer.size()` is verified above and `MetalHalUnmapGuard`
        // guarantees `mapping.ptr` is never accessed after `unmap_buffer`.
        match unsafe { hal_dev.map_buffer(&hal_buf, 0..size_bytes) } {
            Ok(mapping) => {
                let _unmap_after_use = MetalHalUnmapGuard {
                    dev: &hal_dev,
                    buf: &hal_buf,
                };
                if !mapping.is_coherent {
                    return None;
                }
                Some(f(mapping.ptr))
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    size_bytes,
                    "wgpu Metal HAL map_buffer failed; falling back to staged transfer"
                );
                None
            }
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        tracing::trace!(
            features = ?device.features(),
            buffer_size = buffer.size(),
            callback = core::any::type_name_of_val(&f),
            "wgpu Metal shared host pointer unavailable on non-Apple target"
        );
        None
    }
}

#[cfg(feature = "wgpu")]
pub use super::shared_buffer::{
    MetalSharedAllocation, MetalSharedBufferDesc, MetalSharedCacheMode, MetalSharedInit,
    MetalSharedPtr, allocate_metal_shared_buffer,
};

/// Validated native Apple Metal pipeline state + hardware threadgroup limits cached inside
/// [`MetalInteropContext`] (`L196.B`).
#[cfg(feature = "wgpu")]
#[derive(Debug, Clone)]
pub struct MetalValidatedPipeline {
    /// Compiled native `MTLComputePipelineState` handle bound to the shared `MTLCommandQueue`.
    pub kernel: Arc<MetalComputeKernel>,
    /// Hardware `maxTotalThreadsPerThreadgroup` queried from the compiled pipeline state.
    pub max_total_threads_per_threadgroup: u32,
    /// Hardware SIMD-group lane width (`threadExecutionWidth`, `32` on Apple GPUs).
    pub thread_execution_width: u32,
}

/// Native Metal shader input passed to [`create_wgpu_metal_passthrough_module`] (`L196.B`).
#[cfg(feature = "wgpu")]
#[derive(Debug, Clone, Copy)]
pub enum MetalPassthroughSource<'a> {
    /// Metal Shading Language (`.metal`) source code.
    Msl(&'a str),
    /// Precompiled Apple Metal library (`.metallib` starting with `MTLB`).
    Metallib(&'a [u8]),
}

/// Creates a native Metal [`::wgpu::ShaderModule`] bypassing Naga via `PASSTHROUGH_SHADERS` (`L196.B`).
///
/// Allows `WgpuKernel` to bind both `StorageModePrivate` and `StorageModeShared` buffers zero-copy
/// inside the shared `MTLComputeCommandEncoder`.
///
/// # Errors
///
/// Returns [`DeviceError::Unsupported`] when `device` does not have `PASSTHROUGH_SHADERS` enabled.
#[cfg(feature = "wgpu")]
pub fn create_wgpu_metal_passthrough_module(
    device: &::wgpu::Device,
    label: &str,
    entry_point: &str,
    workgroup_size: [u32; 3],
    source: MetalPassthroughSource<'_>,
) -> Result<::wgpu::ShaderModule, DeviceError> {
    if !device
        .features()
        .contains(::wgpu::Features::PASSTHROUGH_SHADERS)
    {
        return Err(DeviceError::Unsupported(
            "wgpu::Features::PASSTHROUGH_SHADERS is not enabled on this Metal device".to_owned(),
        ));
    }
    let entry_points = [::wgpu::PassthroughShaderEntryPoint {
        name: Cow::Borrowed(entry_point),
        workgroup_size: (
            workgroup_size[0].max(1),
            workgroup_size[1].max(1),
            workgroup_size[2].max(1),
        ),
    }];
    let (msl, metallib) = match source {
        MetalPassthroughSource::Msl(src) => (Some(Cow::Borrowed(src)), None),
        MetalPassthroughSource::Metallib(bytes) => (None, Some(Cow::Borrowed(bytes))),
    };
    let descriptor = ::wgpu::ShaderModuleDescriptorPassthrough {
        label: Some(label),
        entry_points: Cow::Borrowed(&entry_points),
        msl,
        metallib,
        ..Default::default()
    };
    // SAFETY: Caller has pre-validated `source`, `entry_point`, `workgroup_size <=
    // maxTotalThreadsPerThreadgroup`, and exact contiguous `[[buffer(0..bindings.len())]]` +
    // optional uniform `[[buffer(bindings.len())]]` bindings via `MetalInteropContext` on the exact
    // same `MTLDevice`.
    Ok(unsafe { device.create_shader_module_passthrough(descriptor) })
}

/// Cached native `MTLDevice` + `MTLCommandQueue` + optional `MTLBinaryArchive` + compiled
/// `MTLComputePipelineState` table attached to `WgpuDevice` on Apple Silicon (`L196.B`).
#[cfg(feature = "wgpu")]
#[derive(Debug)]
pub struct MetalInteropContext {
    export: MetalObjectsExport,
    supports_simdgroup_matrix: bool,
    passthrough_enabled: bool,
    archive: Option<MetalBinaryArchive>,
    #[cfg(not(target_arch = "wasm32"))]
    archive_key: MetalBinaryArchiveKey,
    #[cfg(not(target_arch = "wasm32"))]
    archive_path: Option<PathBuf>,
    pipelines: Mutex<BTreeMap<u64, MetalValidatedPipeline>>,
}

#[cfg(feature = "wgpu")]
impl MetalInteropContext {
    /// Probes `device` and `queue` for live Apple Metal interop, returning `None` on non-Apple
    /// hosts, non-Metal adapters, or when [`ENV_DISABLE_WGPU_METAL_MSL`] is `"1"`/`"true"`.
    #[must_use]
    pub fn try_new(
        device: &::wgpu::Device,
        queue: &::wgpu::Queue,
        caps: &DeviceCaps,
        cache_dir: Option<&Path>,
    ) -> Option<Self> {
        if is_wgpu_metal_msl_disabled() {
            tracing::info!(
                env = ENV_DISABLE_WGPU_METAL_MSL,
                "native wgpu-to-Metal MSL bridge disabled by environment override"
            );
            return None;
        }
        let export = export_wgpu_metal_objects(device, queue)?;
        if !export.is_supported() {
            return None;
        }
        let supports_simdgroup_matrix = export.supports_simdgroup_matrix();
        let passthrough_enabled = device
            .features()
            .contains(::wgpu::Features::PASSTHROUGH_SHADERS);
        let archive_key = MetalBinaryArchiveKey::new(
            caps.vendor_id,
            caps.device_id,
            super::current_os_version_hash(),
            *blake3::hash(DEFAULT_INTEROP_ARCHIVE_TAG).as_bytes(),
        );
        #[cfg(not(target_arch = "wasm32"))]
        let (archive_path, initial_bytes) = {
            let path = match cache_dir {
                Some(dir) => super::archive_path_in(dir, &archive_key),
                None => super::default_archive_path(&archive_key),
            };
            let loaded = super::load_archive_payload(&path, &archive_key);
            (Some(path), loaded)
        };
        #[cfg(target_arch = "wasm32")]
        let initial_bytes: Option<Vec<u8>> = {
            tracing::trace!(
                has_cache_dir = cache_dir.is_some(),
                vendor = archive_key.vendor_id,
                "skipping Metal archive on wasm32"
            );
            None
        };
        let archive = MetalBinaryArchive::open(export.mtl_device(), initial_bytes.as_deref());
        Some(Self {
            export,
            supports_simdgroup_matrix,
            passthrough_enabled,
            archive,
            #[cfg(not(target_arch = "wasm32"))]
            archive_key,
            #[cfg(not(target_arch = "wasm32"))]
            archive_path,
            pipelines: Mutex::new(BTreeMap::new()),
        })
    }

    /// Returns the exported native `MTLDevice` and `MTLCommandQueue` handles.
    #[must_use]
    pub const fn export(&self) -> MetalObjectsExport {
        self.export
    }

    /// Returns `true` when this context can compile and execute `KernelSource::{Msl, Metallib}`
    /// compute shaders zero-copy on the owning `WgpuDevice` (re-checking the env kill-switch).
    #[must_use]
    pub fn is_msl_active(&self) -> bool {
        self.export.is_supported()
            && self.supports_simdgroup_matrix
            && self.passthrough_enabled
            && !is_wgpu_metal_msl_disabled()
    }

    /// Returns the number of cached native `MTLComputePipelineState` objects.
    #[must_use]
    pub fn cached_pipeline_count(&self) -> usize {
        match self.pipelines.lock() {
            Ok(guard) => guard.len(),
            Err(poisoned) => poisoned.into_inner().len(),
        }
    }

    /// Compiles (or retrieves from cache) a validated native `MTLComputePipelineState` for `source`,
    /// populating the attached `MTLBinaryArchive` when available.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::CompilationFailed`] on MSL/metallib compile failure, missing entry
    /// point, or threadgroup limit overflow.
    pub fn get_or_compile_pipeline(
        &self,
        id: KernelId,
        entry_point: &str,
        workgroup_size: [u32; 3],
        push_constant_size: u32,
        source: MetalPassthroughSource<'_>,
    ) -> Result<MetalValidatedPipeline, DeviceError> {
        let mut hasher = blake3::Hasher::new();
        hasher.update(entry_point.as_bytes());
        hasher.update(&[0u8]);
        for dim in workgroup_size {
            hasher.update(&dim.to_le_bytes());
        }
        hasher.update(&push_constant_size.to_le_bytes());
        match source {
            MetalPassthroughSource::Msl(msl) => {
                hasher.update(&[1u8]);
                hasher.update(msl.as_bytes());
            }
            MetalPassthroughSource::Metallib(bytes) => {
                hasher.update(&[2u8]);
                hasher.update(bytes);
            }
        }
        let digest = hasher.finalize();
        let cache_key = digest
            .as_bytes()
            .first_chunk::<8>()
            .map_or(0, |chunk| u64::from_le_bytes(*chunk));

        {
            let guard = self.pipelines.lock().map_err(|err| DeviceError::Backend {
                message: format!("{ERR_METAL_PSO_CACHE_POISONED}: {err}"),
            })?;
            if let Some(hit) = guard.get(&cache_key) {
                return Ok(hit.clone());
            }
        }

        let compiled = match source {
            MetalPassthroughSource::Msl(msl) => self.export.compile_msl_kernel_with_archive(
                id,
                entry_point,
                msl,
                workgroup_size,
                push_constant_size,
                self.archive.as_ref(),
            )?,
            MetalPassthroughSource::Metallib(bytes) => {
                self.export.compile_metallib_kernel_with_archive(
                    id,
                    entry_point,
                    bytes,
                    workgroup_size,
                    push_constant_size,
                    self.archive.as_ref(),
                )?
            }
        };
        let validated = MetalValidatedPipeline {
            max_total_threads_per_threadgroup: compiled.max_total_threads_per_threadgroup(),
            thread_execution_width: compiled.thread_execution_width(),
            kernel: Arc::new(compiled),
        };
        let mut guard = self.pipelines.lock().map_err(|err| DeviceError::Backend {
            message: format!("{ERR_METAL_PSO_CACHE_POISONED}: {err}"),
        })?;
        guard.insert(cache_key, validated.clone());
        drop(guard);
        Ok(validated)
    }

    /// Persists any newly compiled pipelines in the attached [`MetalBinaryArchive`] to disk inside
    /// a BLAKE3-verified envelope (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if Metal serialization or atomic disk write fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn persist_binary_archive(&self) -> Result<bool, DeviceError> {
        let (Some(archive), Some(path)) = (self.archive.as_ref(), self.archive_path.as_deref())
        else {
            return Ok(false);
        };
        let Some(payload) = archive.serialize_if_dirty()? else {
            return Ok(false);
        };
        super::save_archive_payload(path, &self.archive_key, &payload)?;
        Ok(true)
    }
}

/// Synchronizes pending `wgpu` queue commands and dispatches a native [`MetalComputeKernel`]
/// on the shared `MTLCommandQueue`.
///
/// # Errors
///
/// Returns [`DeviceError::Unsupported`] if `device` is not backed by Apple Metal, or
/// [`DeviceError::ExecutionFailed`] if `kernel` targets a different `MTLCommandQueue` or fails.
#[cfg(feature = "wgpu")]
pub fn dispatch_synchronized_metal_on_wgpu(
    device: &::wgpu::Device,
    queue: &::wgpu::Queue,
    kernel: &MetalComputeKernel,
    grid: Dispatch,
    mtl_buffers: &[MtlBufferBinding],
    push_constants: &[u8],
) -> Result<(), DeviceError> {
    let Some(export) = export_wgpu_metal_objects(device, queue) else {
        return Err(DeviceError::Unsupported(
            "synchronized Metal dispatch requires a wgpu device backed by Apple Metal".to_owned(),
        ));
    };
    if kernel.mtl_command_queue() != export.mtl_command_queue() {
        return Err(DeviceError::ExecutionFailed {
            reason: "MetalComputeKernel command queue does not match wgpu::Queue's MTLCommandQueue"
                .to_owned(),
        });
    }
    let _flushed = queue.submit(None);
    kernel.dispatch(grid, mtl_buffers, push_constants)
}

/// Synchronizes pending `wgpu` queue commands and replays a [`MetalIndirectCommandBatch`]
/// on the shared `MTLCommandQueue`.
///
/// # Errors
///
/// Returns [`DeviceError::Unsupported`] on non-Metal backends or [`DeviceError::ExecutionFailed`]
/// if batch replay fails.
#[cfg(feature = "wgpu")]
pub fn replay_synchronized_metal_batch_on_wgpu(
    device: &::wgpu::Device,
    queue: &::wgpu::Queue,
    batch: &MetalIndirectCommandBatch,
) -> Result<(), DeviceError> {
    let Some(export) = export_wgpu_metal_objects(device, queue) else {
        return Err(DeviceError::Unsupported(
            "synchronized Metal batch replay requires a wgpu device backed by Apple Metal"
                .to_owned(),
        ));
    };
    let _flushed = queue.submit(None);
    batch.replay(export.mtl_command_queue())
}

/// Pure-Rust capability summary describing whether a `wgpu` adapter exposes Apple Metal interop
/// and native `bfloat` support (`L188.I`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgpuMetalInteropCaps {
    /// True when `wgpu` is backed by native Apple Metal (`supports_metal_objects`).
    pub supports_metal_objects: bool,
    /// True when zero-copy UMA `MTLBuffer.contents()` pointers are available for shared buffers.
    pub supports_zero_copy_uma: bool,
    /// True when Apple Silicon Metal 3.1+ native `bfloat` math is available.
    pub supports_metal_bfloat16: bool,
}

impl WgpuMetalInteropCaps {
    /// Derives [`WgpuMetalInteropCaps`] from a target OS and `wgpu::Backend` + Apple architecture hint.
    #[must_use]
    pub const fn for_backend(
        is_apple_os: bool,
        is_metal_backend: bool,
        is_apple_silicon: bool,
    ) -> Self {
        let metal_active = is_apple_os && is_metal_backend;
        Self {
            supports_metal_objects: metal_active,
            supports_zero_copy_uma: metal_active && is_apple_silicon,
            supports_metal_bfloat16: metal_active && is_apple_silicon,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::{
        WgpuMetalInteropCaps, is_wgpu_metal_msl_disabled_with_env, validate_buffer_export_range,
    };

    #[test]
    fn metal_interop_caps_and_env_disable_contract() {
        let apple_m = WgpuMetalInteropCaps::for_backend(true, true, true);
        assert!(apple_m.supports_metal_objects);
        assert!(apple_m.supports_zero_copy_uma);
        assert!(apple_m.supports_metal_bfloat16);

        let intel_mac = WgpuMetalInteropCaps::for_backend(true, true, false);
        assert!(intel_mac.supports_metal_objects);
        assert!(!intel_mac.supports_zero_copy_uma);
        assert!(!intel_mac.supports_metal_bfloat16);

        let linux_vk = WgpuMetalInteropCaps::for_backend(false, false, false);
        assert!(!linux_vk.supports_metal_objects);
        assert!(!linux_vk.supports_zero_copy_uma);
        assert!(!linux_vk.supports_metal_bfloat16);

        assert!(!is_wgpu_metal_msl_disabled_with_env(None));
        assert!(!is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new(""))));
        assert!(!is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new("0"))));
        assert!(!is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new(
            "FALSE"
        ))));
        assert!(is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new("1"))));
        assert!(is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new(
            "true"
        ))));
        assert!(is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new(
            " True "
        ))));

        assert!(validate_buffer_export_range(1024, 0, 1024));
        assert!(validate_buffer_export_range(1024, 256, 768));
        assert!(!validate_buffer_export_range(1024, 0, 0));
        assert!(!validate_buffer_export_range(1024, 256, 769));
        assert!(!validate_buffer_export_range(1024, u64::MAX, 1));
    }
}

#![doc = include_str!("../README.md")]

include!(concat!(env!("OUT_DIR"), "/shader.rs"));

pub mod buffer;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod cache_fs;
pub mod caps;
pub mod device;
pub mod dispatch;
pub mod error;
pub mod kernel;
pub mod layout;
pub mod metal;
pub mod per_device;
pub mod provider;
pub mod readback;
pub mod recorder;
pub mod reflect;
pub mod spirv_sanitize;
pub mod stream;
pub mod trusted_shader;
pub mod typed;

pub use per_device::PerDevice;

#[cfg(any(test, feature = "conformance", feature = "vulkan", feature = "wgpu"))]
pub mod conformance;

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub mod vulkan;

#[cfg(feature = "wgpu")]
pub mod wgpu;
#[cfg(all(
    feature = "wgsl",
    feature = "spirv-compile",
    not(target_arch = "wasm32")
))]
#[forbid(unsafe_code)]
pub mod wgsl_conformance;

pub use wgsl_tmpl::{Template, WgslType};

#[cfg(any(test, feature = "conformance", feature = "vulkan", feature = "wgpu"))]
pub use crate::conformance::run_conformance;
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
pub use crate::reflect::{PRODUCTION_CAPABILITIES, validate_wgsl_host};
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub use crate::vulkan::external_host_mem::{
    FALLBACK_REASON_ALIGNMENT_MISMATCH, FALLBACK_REASON_ANDROID_VM_PIN_BUDGET_EXCEEDED,
    FALLBACK_REASON_EXTENSION_UNAVAILABLE, FALLBACK_REASON_NOT_UNIFIED_MEMORY,
    FallbackLogGateRMode, HostImportExtensionPolicy, HostPointerFallbackDiagnostic,
    HostPointerFallbackReason, HostPointerWeightImportOutcome, HostWeightOwner, HostWeightStorage,
    check_host_pointer_import_eligibility, clear_host_pointer_fallback_log,
    host_pointer_fallback_log_count, import_host_weight_owner,
    import_or_copy_weight_pages_with_diagnostic, last_host_pointer_fallback_log,
    min_host_pointer_alignment, set_suppress_host_pointer_fallback_log_for_gate_r,
};
pub use crate::{
    buffer::{Binding, BindingSlice, BufferDesc, BufferHandle, BufferRef, DeviceBuffer},
    caps::{
        Capabilities, DeviceCaps, MailboxSupport, MemoryUsage, StorageBindingPolicy,
        SubgroupSupport, UploadStrategy,
    },
    device::{
        BackendKind, ComputeDevice, DeviceKindHint, MAX_PARALLEL_COMPILE_THREADS, ReadbackTicket,
        WAIT_READ_BACKOFF_INITIAL, WAIT_READ_BACKOFF_MAX,
    },
    dispatch::{Dispatch, workgroups_for},
    error::{DeviceError, GpuError, Result},
    kernel::{
        ComputeKernel, DEFAULT_ENTRY_POINT, KernelId, KernelSource, KernelSpec, KernelSpecKey,
        LazyComputeKernel,
    },
    layout::{BindingType, Member, Scalar, ScalarKind, ShaderType, TypeLayout},
    metal::{
        ENV_DISABLE_WGPU_METAL_MSL, MetalBinaryArchive, MetalBinaryArchiveKey, MetalComputeKernel,
        MetalIndirectCommandBatch, MetalIndirectDispatchEntry, MetalObjectsExport,
        MtlBufferBinding, MtlBufferHandle, MtlCommandBufferHandle, MtlCommandQueueHandle,
        MtlDeviceHandle, MtlSharedEventHandle, WgpuMetalBufferHandle, WgpuMetalInteropCaps,
        is_wgpu_metal_msl_disabled, is_wgpu_metal_msl_disabled_with_env,
    },
    provider::{
        KernelProvider, KernelProviderRegistry, ProviderId, WgpuBackendPreference,
        preferred_wgpu_backends_for_os, select_preferred_wgpu_backend,
    },
    readback::{DEFAULT_READBACK_RING_SLOT_BYTES, HostReadbackQueue, ReadbackRange, ReadbackRing},
    recorder::{CommandRecorder, Stage, Submission},
    reflect::{
        BindingInfo, HostShaderReflection, MAX_PUSH_CONSTANT_BYTES, ReflectedMember, ReflectedType,
        ReflectionError,
    },
    spirv_sanitize::{
        SpirvSanitizeError, audit_no_non_explicit_layout_decorations,
        audit_no_workgroup_layout_decorations, strip_workgroup_array_strides,
    },
    stream::{CommandStream, MAX_BINDINGS_PER_DISPATCH},
    trusted_shader::{
        ENV_WGPU_TRUSTED_SHADERS, WGPU_BOUNDS_POLICY_CHECKED_STR, WGPU_BOUNDS_POLICY_TRUSTED_STR,
        WgpuShaderBoundsPolicy, checked_shader_module_count, resolve_wgpu_shader_bounds_policy,
        resolve_wgpu_shader_bounds_policy_for_target, resolve_wgpu_shader_bounds_policy_with_env,
        trusted_shader_module_count,
    },
    typed::{BufferAllocator, DeviceAlloc, TypedBuffer, TypedSlice},
};

/// Overrides the process-wide default persistent cache root directory for Vulkan and native
/// `wgpu` pipeline/SPIR-V/layout caches.
///
/// Primarily intended for sandboxed environments (such as Android or iOS) where `HOME` or
/// `XDG_CACHE_HOME` are not writable. Pass `None` to restore environment-based resolution
/// (`GPU_COMPUTE_CACHE_DIR` -> legacy `FLM_PIPELINE_CACHE_DIR` -> `XDG_CACHE_HOME` ->
/// `HOME/.cache` -> `LOCALAPPDATA` -> `USERPROFILE/.cache` -> temp dir).
#[cfg(not(target_arch = "wasm32"))]
pub fn set_cache_dir(dir: Option<std::path::PathBuf>) {
    cache_fs::set_cache_dir_override(dir);
}

/// Returns the active in-process cache directory override, if one has been set via
/// [`set_cache_dir`] (or `vulkan::pipeline_cache::set_pipeline_cache_dir`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn cache_dir_override() -> Option<std::path::PathBuf> {
    cache_fs::cache_dir_override()
}

/// Resolves the canonical persistent cache root directory used by default.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn default_cache_dir() -> std::path::PathBuf {
    cache_fs::resolve_cache_dir()
}

/// Type alias for [`ReflectionError`] returned by WGSL reflection and SPIR-V compilation.
pub type ReflectError = ReflectionError;

/// Primary environment variable overriding the persistent shader/pipeline cache directory (`L184.E`).
pub const ENV_GPU_COMPUTE_CACHE_DIR: &str = "GPU_COMPUTE_CACHE_DIR";
/// Fallback ferrisLM environment variable overriding the persistent pipeline cache directory (`L184.E`).
pub const ENV_FLM_PIPELINE_CACHE_DIR: &str = "FLM_PIPELINE_CACHE_DIR";
/// Standard XDG base cache directory environment variable.
pub const ENV_XDG_CACHE_HOME: &str = "XDG_CACHE_HOME";
/// User home directory environment variable (POSIX).
pub const ENV_HOME: &str = "HOME";
/// Windows local application data directory environment variable.
pub const ENV_LOCALAPPDATA: &str = "LOCALAPPDATA";
/// Windows user profile directory environment variable.
pub const ENV_USERPROFILE: &str = "USERPROFILE";

/// Reads multiple `(buffer, offset_bytes, dst_bytes)` slices in bounded GPU batches when supported
/// by the active backend (coalescing per-buffer `device.poll(Wait)` round-trips on native WGPU).
///
/// # Errors
///
/// Returns [`DeviceError`] if any slice is out of bounds or device readback fails.
pub fn read_many_bytes(requests: &mut [(&dyn DeviceBuffer, u64, &mut [u8])]) -> Result<()> {
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    {
        wgpu::buffer::WgpuBuffer::read_many_bytes(requests)
    }
    #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
    {
        for (buf, offset, out) in requests {
            if !out.is_empty() {
                buf.read_bytes(*offset, out)?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "wgpu")]
pub(crate) mod wgpu_send_sync {
    use core::{fmt, future::Future, ops::Deref, pin::Pin, ptr::NonNull};
    use std::sync::Arc;

    pub(crate) mod sealed {
        pub(crate) trait WgpuThreadSafeHandle {}
        impl WgpuThreadSafeHandle for ::wgpu::Device {}
        impl WgpuThreadSafeHandle for ::wgpu::Queue {}
        impl WgpuThreadSafeHandle for ::wgpu::Buffer {}
        impl WgpuThreadSafeHandle for ::wgpu::BindGroup {}
        impl WgpuThreadSafeHandle for ::wgpu::BindGroupLayout {}
        impl WgpuThreadSafeHandle for ::wgpu::ComputePipeline {}
        impl WgpuThreadSafeHandle for ::wgpu::PipelineCache {}
        impl WgpuThreadSafeHandle for ::wgpu::SubmissionIndex {}
        impl WgpuThreadSafeHandle for ::wgpu::CommandBuffer {}
    }

    /// Reference-counted wrapper over sealed `wgpu` handles using `Arc::into_raw` so `rustc`'s
    /// auto-trait solver never traverses `wgpu_core::global::Global`'s >128-step internal graph
    /// (`rust-lang/rust#159228`).
    pub(crate) struct SendSyncWgpu<T: sealed::WgpuThreadSafeHandle> {
        ptr: NonNull<T>,
    }

    impl<T: sealed::WgpuThreadSafeHandle> SendSyncWgpu<T> {
        #[inline]
        pub(crate) fn new(value: T) -> Self {
            Self::from_arc(Arc::new(value))
        }

        #[inline]
        pub(crate) fn from_arc(arc: Arc<T>) -> Self {
            let raw = Arc::into_raw(arc).cast_mut();
            // SAFETY: `Arc::into_raw` always returns a non-null aligned pointer to `T`.
            let ptr = unsafe { NonNull::new_unchecked(raw) };
            Self { ptr }
        }

        #[inline]
        pub(crate) fn to_arc(&self) -> Arc<T> {
            let raw = self.ptr.as_ptr().cast_const();
            // SAFETY: `raw` was produced by `Arc::into_raw` and `self` owns a live strong count.
            unsafe { Arc::increment_strong_count(raw) };
            // SAFETY: Incrementing the strong count above balances this `Arc::from_raw`.
            unsafe { Arc::from_raw(raw) }
        }

        #[inline]
        pub(crate) const fn inner(&self) -> &T {
            // SAFETY: `self.ptr` points to a live `Arc<T>` payload valid for the lifetime of `self`.
            unsafe { self.ptr.as_ref() }
        }

        #[inline]
        pub(crate) fn identity_token(&self) -> usize {
            self.ptr.addr().get()
        }

        #[cfg(not(target_arch = "wasm32"))]
        #[inline]
        pub(crate) fn ptr_eq(this: &Self, other: &Self) -> bool {
            core::ptr::eq(this.ptr.as_ptr(), other.ptr.as_ptr())
        }
    }

    impl<T: sealed::WgpuThreadSafeHandle> Clone for SendSyncWgpu<T> {
        #[inline]
        fn clone(&self) -> Self {
            let raw = self.ptr.as_ptr().cast_const();
            // SAFETY: `raw` was produced by `Arc::into_raw` and `self` holds a live strong reference.
            unsafe { Arc::increment_strong_count(raw) };
            Self { ptr: self.ptr }
        }
    }

    impl<T: sealed::WgpuThreadSafeHandle> Drop for SendSyncWgpu<T> {
        #[inline]
        fn drop(&mut self) {
            let raw = self.ptr.as_ptr().cast_const();
            // SAFETY: `raw` was produced by `Arc::into_raw` and this releases `self`'s strong reference.
            let arc = unsafe { Arc::from_raw(raw) };
            drop(arc);
        }
    }

    impl<T: sealed::WgpuThreadSafeHandle> Deref for SendSyncWgpu<T> {
        type Target = T;

        #[inline]
        fn deref(&self) -> &Self::Target {
            self.inner()
        }
    }

    impl<T: sealed::WgpuThreadSafeHandle + fmt::Debug> fmt::Debug for SendSyncWgpu<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Debug::fmt(self.inner(), f)
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    compile_error!(
        "SendSyncWgpu relies on wgpu's single-threaded wasm32 handles (`fragile-send-sync-non-atomic-wasm`) and is unsound when targeting wasm32 with atomics/threads enabled"
    );

    // SAFETY: Every type implementing `sealed::WgpuThreadSafeHandle` is guaranteed `Send + Sync`
    // by `wgpu 30.0.2` (on native and on single-threaded `wasm32` with
    // `fragile-send-sync-non-atomic-wasm`), and reference counting uses atomic `Arc` operations.
    unsafe impl<T: sealed::WgpuThreadSafeHandle> Send for SendSyncWgpu<T> {}

    // SAFETY: Sharing `&SendSyncWgpu<T>` across threads only exposes `&T`, and every sealed
    // `wgpu` handle type is guaranteed `Send + Sync` by `wgpu 30.0.2`.
    unsafe impl<T: sealed::WgpuThreadSafeHandle> Sync for SendSyncWgpu<T> {}

    /// Uniquely-owned wrapper over sealed `wgpu` handles (e.g. `wgpu::CommandBuffer`) using
    /// `Box::into_raw` so `rustc`'s auto-trait solver never traverses `wgpu_core::global::Global`'s
    /// internal graph (`rust-lang/rust#159228`) while allowing zero-clone move-out via [`Self::into_inner`].
    pub(crate) struct OwnedSendSyncWgpu<T: sealed::WgpuThreadSafeHandle> {
        ptr: Option<NonNull<T>>,
    }

    impl<T: sealed::WgpuThreadSafeHandle> OwnedSendSyncWgpu<T> {
        #[inline]
        pub(crate) fn new(value: T) -> Self {
            let raw = Box::into_raw(Box::new(value));
            // SAFETY: `Box::into_raw` always returns a non-null, properly aligned pointer to `T`.
            let ptr = unsafe { NonNull::new_unchecked(raw) };
            Self { ptr: Some(ptr) }
        }

        #[inline]
        pub(crate) fn into_inner(mut self) -> Option<T> {
            let ptr = self.ptr.take()?;
            // SAFETY: `ptr` was created by `Box::into_raw` in `Self::new` and `self.ptr` is now `None`,
            // ensuring unique ownership and preventing double-free in `Drop`.
            let boxed = unsafe { Box::from_raw(ptr.as_ptr()) };
            Some(*boxed)
        }
    }

    impl<T: sealed::WgpuThreadSafeHandle> Drop for OwnedSendSyncWgpu<T> {
        #[inline]
        fn drop(&mut self) {
            if let Some(ptr) = self.ptr.take() {
                // SAFETY: `ptr` was created by `Box::into_raw` in `Self::new` and has not been moved out.
                let boxed = unsafe { Box::from_raw(ptr.as_ptr()) };
                drop(boxed);
            }
        }
    }

    // SAFETY: Every type implementing `sealed::WgpuThreadSafeHandle` is guaranteed `Send + Sync`
    // by `wgpu 30.0.2`, and `OwnedSendSyncWgpu` uniquely owns its boxed `T`.
    unsafe impl<T: sealed::WgpuThreadSafeHandle> Send for OwnedSendSyncWgpu<T> {}

    // SAFETY: `OwnedSendSyncWgpu` provides no shared `&T` access without external synchronization,
    // and every sealed `wgpu` handle type is guaranteed `Send + Sync` by `wgpu 30.0.2`.
    unsafe impl<T: sealed::WgpuThreadSafeHandle> Sync for OwnedSendSyncWgpu<T> {}

    /// Type-erased `Future` wrapper over `wgpu` adapter/device initialization futures whose
    /// internal `wgpu_core::Global` witness exceeds the 128-step auto-trait recursion limit.
    pub(crate) struct SendInitFuture<O> {
        ptr: NonNull<Pin<Box<dyn Future<Output = O>>>>,
    }

    impl<O> SendInitFuture<O> {
        /// Wraps a `wgpu` adapter/device request future whose captured state consists solely of
        /// thread-safe `wgpu` initialization types (`Instance`, `Adapter`, `Device`, `Queue`).
        ///
        /// # Safety
        ///
        /// All values captured across `.await` points inside `fut` must be safe to send across
        /// threads (`wgpu` guarantees `Instance`, `Adapter`, `Device`, `Queue`, and their
        /// request futures are `Send` on native and with `fragile-send-sync-non-atomic-wasm`
        /// on `wasm32`).
        pub(crate) unsafe fn new<F>(fut: F) -> Self
        where
            F: Future<Output = O> + 'static,
        {
            let boxed: Box<Pin<Box<dyn Future<Output = O>>>> = Box::new(Box::pin(fut));
            let raw = Box::into_raw(boxed);
            // SAFETY: `Box::into_raw` always returns a non-null aligned pointer.
            let ptr = unsafe { NonNull::new_unchecked(raw) };
            Self { ptr }
        }
    }

    impl<O> Future for SendInitFuture<O> {
        type Output = O;

        fn poll(
            self: Pin<&mut Self>,
            cx: &mut core::task::Context<'_>,
        ) -> core::task::Poll<Self::Output> {
            let raw = self.ptr.as_ptr();
            // SAFETY: `self` has exclusive `&mut Self` access to the heap-allocated pinned future.
            let pinned = unsafe { &mut *raw };
            pinned.as_mut().poll(cx)
        }
    }

    impl<O> Drop for SendInitFuture<O> {
        fn drop(&mut self) {
            let raw = self.ptr.as_ptr();
            // SAFETY: `raw` was allocated by `Box::into_raw` in `SendInitFuture::new`.
            let boxed = unsafe { Box::from_raw(raw) };
            drop(boxed);
        }
    }

    // SAFETY: Guaranteed by the caller of `SendInitFuture::new` and `O: Send`.
    unsafe impl<O: Send> Send for SendInitFuture<O> {}

    pub(crate) struct RequestedWgpuDevice {
        pub(crate) device: SendSyncWgpu<::wgpu::Device>,
        pub(crate) queue: SendSyncWgpu<::wgpu::Queue>,
        pub(crate) info: ::wgpu::AdapterInfo,
        pub(crate) required_limits: ::wgpu::Limits,
        pub(crate) disable_subgroups: bool,
    }

    pub(crate) fn request_wgpu_device(
        power_preference: ::wgpu::PowerPreference,
        force_downlevel_limits: bool,
        force_disable_subgroups: bool,
    ) -> SendInitFuture<Result<RequestedWgpuDevice, crate::error::DeviceError>> {
        let fut = async move {
            let adapter_opts = ::wgpu::RequestAdapterOptions {
                power_preference,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            };

            let mut instance_desc =
                ::wgpu::InstanceDescriptor::new_without_display_handle_from_env();
            instance_desc.flags = ::wgpu::InstanceFlags::empty().with_env();
            let env_requested_all = instance_desc.backends == ::wgpu::Backends::all();

            // Prefer native Vulkan ICD ahead of DX12 on Windows, cleanly falling back to
            // hardware DX12 before software emulation (`L188.I`).
            #[cfg(target_os = "windows")]
            let primary_adapter = if env_requested_all {
                let mut found_adapter = None;
                for &pref in crate::provider::preferred_wgpu_backends_for_os("windows") {
                    let backends = match pref {
                        crate::provider::WgpuBackendPreference::Vulkan => ::wgpu::Backends::VULKAN,
                        crate::provider::WgpuBackendPreference::Dx12 => ::wgpu::Backends::DX12,
                        crate::provider::WgpuBackendPreference::Metal => ::wgpu::Backends::METAL,
                        crate::provider::WgpuBackendPreference::BrowserWebGpu => {
                            ::wgpu::Backends::BROWSER_WEBGPU
                        }
                    };
                    let mut desc =
                        ::wgpu::InstanceDescriptor::new_without_display_handle_from_env();
                    desc.flags = instance_desc.flags;
                    desc.backends = backends;
                    let probe_instance = ::wgpu::Instance::new(desc);
                    match probe_instance.request_adapter(&adapter_opts).await {
                        Ok(found) => {
                            tracing::info!(
                                backend = ?pref,
                                "selected preferred Windows WGPU hardware adapter"
                            );
                            found_adapter = Some(found);
                            break;
                        }
                        Err(err) => {
                            tracing::debug!(
                                backend = ?pref,
                                error = ?err,
                                "Windows WGPU backend unavailable; trying next preference"
                            );
                        }
                    }
                }
                found_adapter
            } else {
                None
            };
            #[cfg(not(target_os = "windows"))]
            let primary_adapter: Option<::wgpu::Adapter> = {
                tracing::trace!(env_requested_all, "non-Windows wgpu adapter selection");
                None
            };

            let adapter = if let Some(found) = primary_adapter {
                found
            } else {
                let instance = ::wgpu::Instance::new(instance_desc);
                match instance.request_adapter(&adapter_opts).await {
                    Ok(adapter) => adapter,
                    Err(primary_err) => {
                        tracing::debug!(
                            "primary WGPU adapter request failed ({primary_err:?}); trying fallback adapter"
                        );
                        let fallback_opts = ::wgpu::RequestAdapterOptions {
                            power_preference: ::wgpu::PowerPreference::None,
                            force_fallback_adapter: true,
                            compatible_surface: None,
                            apply_limit_buckets: false,
                        };
                        match instance.request_adapter(&fallback_opts).await {
                            Ok(fallback_adapter) => fallback_adapter,
                            Err(fallback_err) => {
                                tracing::debug!(
                                    "software fallback adapter request failed ({fallback_err:?}), trying headless instance"
                                );
                                let mut fallback_desc =
                                    ::wgpu::InstanceDescriptor::new_without_display_handle_from_env(
                                    );
                                fallback_desc.flags = ::wgpu::InstanceFlags::empty().with_env();
                                let fallback_instance = ::wgpu::Instance::new(fallback_desc);
                                match fallback_instance.request_adapter(&adapter_opts).await {
                                    Ok(adapter) => adapter,
                                    Err(hw_err) => {
                                        tracing::debug!(
                                            "headless all-backend hardware adapter request failed ({hw_err:?}); trying software fallback adapter"
                                        );
                                        fallback_instance
                                            .request_adapter(&fallback_opts)
                                            .await
                                            .map_err(|e| crate::error::DeviceError::Backend {
                                                message: format!("adapter request failed: {e:?}"),
                                            })?
                                    }
                                }
                            }
                        }
                    }
                }
            };

            let adapter_limits = adapter.limits();
            crate::wgpu::limits::check_adapter_limit_floor(&adapter_limits)
                .map_err(crate::error::DeviceError::from)?;

            let required_limits =
                crate::wgpu::limits::build_required_limits(&adapter_limits, force_downlevel_limits);

            let info = adapter.get_info();
            let is_cpu_adapter = info.device_type == ::wgpu::DeviceType::Cpu;
            let has_fixed_subgroup_size =
                crate::wgpu::limits::wgpu_fixed_subgroup_size(&info).is_some();
            let disable_subgroups =
                force_disable_subgroups || is_cpu_adapter || !has_fixed_subgroup_size;

            let adapter_features = adapter.features();
            let mut required_features = ::wgpu::Features::empty();
            if !disable_subgroups && adapter_features.contains(::wgpu::Features::SUBGROUP) {
                required_features |= ::wgpu::Features::SUBGROUP;
            }
            if adapter_features.contains(::wgpu::Features::SHADER_F16) {
                required_features |= ::wgpu::Features::SHADER_F16;
            }
            if adapter_features.contains(::wgpu::Features::TIMESTAMP_QUERY) {
                required_features |= ::wgpu::Features::TIMESTAMP_QUERY;
            }
            if adapter_features.contains(::wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) {
                required_features |= ::wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if adapter_features.contains(::wgpu::Features::PIPELINE_CACHE) {
                required_features |= ::wgpu::Features::PIPELINE_CACHE;
            }
            #[cfg(all(target_vendor = "apple", not(target_arch = "wasm32")))]
            if info.backend == ::wgpu::Backend::Metal
                && !crate::metal::is_wgpu_metal_msl_disabled()
                && adapter_features.contains(::wgpu::Features::PASSTHROUGH_SHADERS)
            {
                required_features |= ::wgpu::Features::PASSTHROUGH_SHADERS;
            }

            let (raw_device, raw_queue) = adapter
                .request_device(&::wgpu::DeviceDescriptor {
                    label: Some("gpu_compute_wgpu_device"),
                    required_features,
                    required_limits: required_limits.clone(),
                    memory_hints: ::wgpu::MemoryHints::MemoryUsage,
                    experimental_features: ::wgpu::ExperimentalFeatures::disabled(),
                    trace: ::wgpu::Trace::Off,
                })
                .await
                .map_err(|e| crate::wgpu::WgpuError::DeviceCreationFailed(e.to_string()))?;

            Ok(RequestedWgpuDevice {
                device: SendSyncWgpu::new(raw_device),
                queue: SendSyncWgpu::new(raw_queue),
                info,
                required_limits,
                disable_subgroups,
            })
        };
        // SAFETY: `fut` only captures `wgpu::Instance`, `wgpu::Adapter`, `RequestAdapterFuture`,
        // `RequestDeviceFuture`, and `Pod`/plain option flags across `.await` points, all of which
        // are `Send` in `wgpu 30.0.2` (native and `fragile-send-sync-non-atomic-wasm`).
        unsafe { SendInitFuture::new(fut) }
    }
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub(crate) mod wgpu_pipeline_cache {
    use std::path::{Path, PathBuf};

    use crate::{
        cache_fs, caps::DeviceCaps, error::DeviceError, trusted_shader::WgpuShaderBoundsPolicy,
    };

    const WGPU_PIPELINE_CACHE_LABEL: &str = "gpu-compute-wgpu-pipeline-cache";
    const WGPU_CACHE_HEADER_PREFIX_LEN: usize = 16;
    const WGPU_CACHE_ENVELOPE_MAGIC: [u8; 8] = *b"GPU_WGPC";
    const WGPU_CACHE_ENVELOPE_VERSION: u32 = 2;
    const WGPU_CACHE_ENVELOPE_SIZE: usize = 8 + 4 + 4 + 4 + 4 + 4 + 8 + 32;

    pub(crate) fn resolve_cache_dir() -> PathBuf {
        cache_fs::resolve_cache_dir()
    }

    pub(crate) fn default_path_for_policy_in(
        base_dir: &Path,
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
        bounds_policy: WgpuShaderBoundsPolicy,
    ) -> PathBuf {
        match bounds_policy {
            WgpuShaderBoundsPolicy::Checked => base_dir.join(format!(
                "wgpu_pipeline_cache_{vendor_id:04x}_{device_id:04x}_{driver_version:08x}.bin"
            )),
            WgpuShaderBoundsPolicy::Trusted => base_dir.join(format!(
                "wgpu_pipeline_cache_{vendor_id:04x}_{device_id:04x}_{driver_version:08x}_trusted.bin"
            )),
        }
    }

    pub(crate) fn default_path_for_policy(
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
        bounds_policy: WgpuShaderBoundsPolicy,
    ) -> PathBuf {
        default_path_for_policy_in(
            &resolve_cache_dir(),
            vendor_id,
            device_id,
            driver_version,
            bounds_policy,
        )
    }

    pub(crate) fn default_path(vendor_id: u32, device_id: u32, driver_version: u32) -> PathBuf {
        default_path_for_policy(
            vendor_id,
            device_id,
            driver_version,
            WgpuShaderBoundsPolicy::Checked,
        )
    }

    pub(crate) fn encode_envelope(
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
        bounds_policy: WgpuShaderBoundsPolicy,
        payload: &[u8],
    ) -> Vec<u8> {
        let digest = blake3::hash(payload);
        let payload_len = payload.len() as u64;
        let policy_word = u32::from(bounds_policy.cache_tag());
        let mut out = Vec::with_capacity(WGPU_CACHE_ENVELOPE_SIZE.saturating_add(payload.len()));
        out.extend_from_slice(&WGPU_CACHE_ENVELOPE_MAGIC);
        out.extend_from_slice(&WGPU_CACHE_ENVELOPE_VERSION.to_le_bytes());
        out.extend_from_slice(&vendor_id.to_le_bytes());
        out.extend_from_slice(&device_id.to_le_bytes());
        out.extend_from_slice(&driver_version.to_le_bytes());
        out.extend_from_slice(&policy_word.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(digest.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    pub(crate) fn decode_envelope(
        blob: &[u8],
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
        bounds_policy: WgpuShaderBoundsPolicy,
    ) -> Option<&[u8]> {
        if blob.len() < WGPU_CACHE_ENVELOPE_SIZE {
            return None;
        }
        let mut rest = blob;
        let (magic, tail) = rest.split_first_chunk::<8>()?;
        if *magic != WGPU_CACHE_ENVELOPE_MAGIC {
            return None;
        }
        rest = tail;
        let (ver_bytes, tail) = rest.split_first_chunk::<4>()?;
        if u32::from_le_bytes(*ver_bytes) != WGPU_CACHE_ENVELOPE_VERSION {
            return None;
        }
        rest = tail;
        let (vendor_bytes, tail) = rest.split_first_chunk::<4>()?;
        let (device_bytes, tail) = tail.split_first_chunk::<4>()?;
        let (driver_bytes, tail) = tail.split_first_chunk::<4>()?;
        let (policy_bytes, tail) = tail.split_first_chunk::<4>()?;
        let expected_policy = u32::from(bounds_policy.cache_tag());
        if u32::from_le_bytes(*vendor_bytes) != vendor_id
            || u32::from_le_bytes(*device_bytes) != device_id
            || u32::from_le_bytes(*driver_bytes) != driver_version
            || u32::from_le_bytes(*policy_bytes) != expected_policy
        {
            return None;
        }
        let (len_bytes, tail) = tail.split_first_chunk::<8>()?;
        let expected_len = u64::from_le_bytes(*len_bytes);
        let (expected_digest, payload) = tail.split_first_chunk::<32>()?;
        if payload.len() as u64 != expected_len || payload.is_empty() {
            return None;
        }
        if blake3::hash(payload).as_bytes() != expected_digest {
            return None;
        }
        Some(payload)
    }

    pub(crate) fn create_with_fallback(
        raw_device: &::wgpu::Device,
        data: Option<&[u8]>,
    ) -> Option<(::wgpu::PipelineCache, bool)> {
        if !raw_device
            .features()
            .contains(::wgpu::Features::PIPELINE_CACHE)
        {
            return None;
        }
        // SAFETY: `fallback: true` instructs wgpu to validate the pipeline cache header and
        // adapter/driver compatibility key and safely fall back to creating an empty cache when
        // `data` is corrupt, truncated, or was produced by an incompatible device or driver.
        // Disk loads always verify the BLAKE3 header envelope via `decode_envelope` before
        // supplying payload bytes here.
        let hw_cache = unsafe {
            raw_device.create_pipeline_cache(&::wgpu::PipelineCacheDescriptor {
                label: Some(WGPU_PIPELINE_CACHE_LABEL),
                data,
                fallback: true,
            })
        };
        let is_warm = match (data, hw_cache.get_data()) {
            (Some(loaded), Some(current)) => {
                loaded.len() >= WGPU_CACHE_HEADER_PREFIX_LEN
                    && current.len() >= loaded.len()
                    && loaded.get(..WGPU_CACHE_HEADER_PREFIX_LEN)
                        == current.get(..WGPU_CACHE_HEADER_PREFIX_LEN)
            }
            _ => false,
        };
        Some((hw_cache, is_warm))
    }

    pub(crate) fn init(
        raw_device: &::wgpu::Device,
        caps: &DeviceCaps,
        bounds_policy: WgpuShaderBoundsPolicy,
        cache_dir: Option<&Path>,
        custom_path: Option<PathBuf>,
    ) -> (Option<::wgpu::PipelineCache>, Option<PathBuf>, bool) {
        let cache_path = custom_path.unwrap_or_else(|| match cache_dir {
            Some(dir) => default_path_for_policy_in(
                dir,
                caps.vendor_id,
                caps.device_id,
                caps.driver_version,
                bounds_policy,
            ),
            None => default_path_for_policy(
                caps.vendor_id,
                caps.device_id,
                caps.driver_version,
                bounds_policy,
            ),
        });
        if !raw_device
            .features()
            .contains(::wgpu::Features::PIPELINE_CACHE)
        {
            return (None, Some(cache_path), false);
        }
        let loaded_bytes = match std::fs::read(&cache_path) {
            Ok(bytes) if !bytes.is_empty() => Some(bytes),
            Ok(_) => None,
            Err(err) => {
                tracing::trace!(
                    ?err,
                    path = %cache_path.display(),
                    "wgpu pipeline cache miss on startup"
                );
                None
            }
        };
        let verified_payload = loaded_bytes.as_deref().and_then(|blob| {
            let decoded = decode_envelope(
                blob,
                caps.vendor_id,
                caps.device_id,
                caps.driver_version,
                bounds_policy,
            );
            if decoded.is_none() {
                tracing::warn!(
                    path = %cache_path.display(),
                    bytes = blob.len(),
                    %bounds_policy,
                    "rejecting invalid or mismatched wgpu pipeline cache envelope; starting cold"
                );
            }
            decoded
        });
        match create_with_fallback(raw_device, verified_payload) {
            Some((cache, is_warm)) => (Some(cache), Some(cache_path), is_warm),
            None => (None, Some(cache_path), false),
        }
    }

    pub(crate) fn save(
        pipeline_cache: Option<&::wgpu::PipelineCache>,
        pipeline_cache_path: Option<&Path>,
        caps: &DeviceCaps,
        bounds_policy: WgpuShaderBoundsPolicy,
    ) -> Result<bool, DeviceError> {
        let (Some(cache), Some(path)) = (pipeline_cache, pipeline_cache_path) else {
            return Ok(false);
        };
        let Some(bytes) = cache.get_data() else {
            return Ok(false);
        };
        if bytes.is_empty() {
            return Ok(false);
        }
        let envelope = encode_envelope(
            caps.vendor_id,
            caps.device_id,
            caps.driver_version,
            bounds_policy,
            &bytes,
        );
        cache_fs::atomic_write_file(path, &envelope, false).map_err(|err| {
            DeviceError::Backend {
                message: format!(
                    "failed to persist wgpu pipeline cache to {}: {err}",
                    path.display()
                ),
            }
        })?;
        Ok(true)
    }

    #[cfg(test)]
    mod tests {
        use super::{decode_envelope, default_path_for_policy_in, encode_envelope};
        use crate::WgpuShaderBoundsPolicy;

        #[test]
        fn wgpu_envelope_roundtrip_policy_isolation_and_tamper_rejection() {
            let payload = b"opaque-wgpu-driver-blob-bytes-0123456789";
            let mut encoded =
                encode_envelope(0x1002, 0x743f, 42, WgpuShaderBoundsPolicy::Checked, payload);
            assert_eq!(
                decode_envelope(
                    &encoded,
                    0x1002,
                    0x743f,
                    42,
                    WgpuShaderBoundsPolicy::Checked
                ),
                Some(payload.as_slice())
            );
            // Checked and Trusted pipeline cache envelopes and default paths must never collide.
            assert!(
                decode_envelope(
                    &encoded,
                    0x1002,
                    0x743f,
                    42,
                    WgpuShaderBoundsPolicy::Trusted
                )
                .is_none()
            );
            let dir = std::path::Path::new("/tmp");
            assert_ne!(
                default_path_for_policy_in(
                    dir,
                    0x1002,
                    0x743f,
                    42,
                    WgpuShaderBoundsPolicy::Checked
                ),
                default_path_for_policy_in(
                    dir,
                    0x1002,
                    0x743f,
                    42,
                    WgpuShaderBoundsPolicy::Trusted
                ),
            );
            // Device / driver mismatch must reject.
            assert!(
                decode_envelope(
                    &encoded,
                    0x1002,
                    0x9999,
                    42,
                    WgpuShaderBoundsPolicy::Checked
                )
                .is_none()
            );
            assert!(
                decode_envelope(
                    &encoded,
                    0x1002,
                    0x743f,
                    43,
                    WgpuShaderBoundsPolicy::Checked
                )
                .is_none()
            );
            // Flipped payload byte must reject before reaching create_pipeline_cache.
            if let Some(last) = encoded.last_mut() {
                *last ^= 0xff;
            }
            assert!(
                decode_envelope(
                    &encoded,
                    0x1002,
                    0x743f,
                    42,
                    WgpuShaderBoundsPolicy::Checked
                )
                .is_none()
            );
            // Raw un-enveloped corrupt payload must reject.
            assert!(
                decode_envelope(
                    b"corrupt_wgpu_pipeline_cache_payload",
                    0x1002,
                    0x743f,
                    42,
                    WgpuShaderBoundsPolicy::Checked
                )
                .is_none()
            );
        }
    }
}

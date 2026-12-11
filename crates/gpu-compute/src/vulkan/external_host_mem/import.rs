//! Vulkan `VK_EXT_external_memory_host` import paths, eligibility checks, and owner-coupled API.

use std::{
    ffi::c_void,
    sync::{Arc, atomic::Ordering},
};

use ash::vk;

use super::{
    ERR_NO_HOST_IMPORT_MEMORY_TYPE, ERR_UNALIGNED_HOST_POINTER, ExternalHostMemoryImporter,
    FallbackLogGateRMode, GpuError, HOST_POINTER_FALLBACK_LOG_COUNT, HostImportExtensionPolicy,
    HostImportPolicy, HostPointerFallbackDiagnostic, HostPointerFallbackReason,
    HostPointerWeightImportOutcome, HostWeightStorage, ImportedHostVkBuffer,
    LAST_HOST_POINTER_FALLBACK_LOG, SUPPRESS_FALLBACK_LOG_FOR_GATE_R, U32_BYTE_WIDTH,
    min_host_pointer_alignment, read_proc_self_vm_pin_bytes, validate_host_pointer_import,
};
use crate::{
    caps::UploadStrategy,
    vulkan::{Buffer, Context, context::Feature, layout::BindingType},
};

/// Import a page-aligned host pointer range into a zero-copy `VkBuffer` via `VK_EXT_external_memory_host`.
///
/// Verifies `policy` (`MAX_ANDROID_VM_PIN_BYTES`) and `minImportedHostPointerAlignment` (`L110.D.2`).
///
/// # Safety
/// `host_ptr` must point to a valid host allocation or `mmap` of at least `size_bytes` bytes that outlives
/// the returned [`ImportedHostVkBuffer`].
///
/// # Errors
/// Returns [`GpuError::AndroidVmPinCapExceeded`] if the Android `VmPin` cap would be exceeded, or
/// [`GpuError::Backend`] if the Vulkan driver rejects the host pointer import.
pub unsafe fn import_host_pointer_vk(
    ctx: &Context,
    policy: HostImportPolicy,
    host_ptr: *mut c_void,
    size_bytes: u64,
) -> Result<ImportedHostVkBuffer, GpuError> {
    if host_ptr.is_null() {
        return Err(GpuError::Backend {
            message: "cannot import null host pointer via VK_EXT_external_memory_host".to_owned(),
        });
    }
    if size_bytes == 0 {
        return Err(GpuError::Backend {
            message: "cannot import zero-byte host allocation via VK_EXT_external_memory_host"
                .to_owned(),
        });
    }
    if !ctx
        .device_info()
        .enabled_features
        .contains(Feature::EXTERNAL_MEMORY_HOST)
    {
        return Err(GpuError::Backend {
            message: "VK_EXT_external_memory_host is not enabled on this logical Vulkan device"
                .to_owned(),
        });
    }
    let current_vm_pin_bytes = read_proc_self_vm_pin_bytes();
    validate_host_pointer_import(policy, size_bytes, current_vm_pin_bytes)?;

    let align = min_host_pointer_alignment(ctx);
    let addr = host_ptr as usize as u64;
    if !addr.is_multiple_of(align) || !size_bytes.is_multiple_of(align) {
        return Err(GpuError::Backend {
            message: format!(
                "{ERR_UNALIGNED_HOST_POINTER}: addr={addr:#x}, size={size_bytes}, required_alignment={align}"
            ),
        });
    }

    let ext_host =
        ash::ext::external_memory_host::Device::new(&ctx.inner.instance, &ctx.inner.device);
    let mut host_ptr_props = vk::MemoryHostPointerPropertiesEXT::default();
    let get_props_fn = ext_host.fp().get_memory_host_pointer_properties_ext;
    let dev_handle = ctx.inner.device.handle();
    // SAFETY: `host_ptr` is non-null, aligned to `minImportedHostPointerAlignment`, valid for
    // `size_bytes`, and `VK_EXT_external_memory_host` is enabled on the logical device.
    let raw_res = unsafe {
        get_props_fn(
            dev_handle,
            vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
            host_ptr,
            &raw mut host_ptr_props,
        )
    };
    if let Err(err) = raw_res.result() {
        return Err(GpuError::Backend {
            message: format!("vkGetMemoryHostPointerPropertiesEXT failed: {err}"),
        });
    }

    let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
    let buf_info = vk::BufferCreateInfo::default()
        .size(size_bytes)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_buf_info);

    // SAFETY: `buf_info` and `ext_buf_info` are valid for the duration of `create_buffer`.
    let buffer = unsafe { ctx.inner.device.create_buffer(&buf_info, None) }.map_err(|err| {
        GpuError::Backend {
            message: format!("vkCreateBuffer for external host memory failed: {err}"),
        }
    })?;

    // SAFETY: `buffer` was just created on `ctx.inner.device`.
    let mem_reqs = unsafe { ctx.inner.device.get_buffer_memory_requirements(buffer) };
    if mem_reqs.size > size_bytes {
        // SAFETY: `buffer` is valid and destroyed because driver requirements exceed the
        // caller's backing host slice length.
        unsafe { ctx.inner.device.destroy_buffer(buffer, None) };
        return Err(GpuError::Backend {
            message: format!(
                "buffer memory requirement ({} bytes) exceeds backing host slice ({size_bytes} bytes)",
                mem_reqs.size
            ),
        });
    }
    let allowed_bits = mem_reqs.memory_type_bits & host_ptr_props.memory_type_bits;
    let mem_props = &ctx.inner.memory_properties;
    let mut selected_type_index = None;
    for idx in 0..mem_props.memory_type_count {
        if 1u32
            .checked_shl(idx)
            .is_some_and(|bit| (allowed_bits & bit) != 0)
            && let Some(mem_type) = mem_props.memory_types.get(idx as usize)
            && mem_type
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            selected_type_index = Some(idx);
            break;
        }
    }

    let Some(memory_type_index) = selected_type_index else {
        // SAFETY: `buffer` is valid and destroyed on error path.
        unsafe { ctx.inner.device.destroy_buffer(buffer, None) };
        return Err(GpuError::Backend {
            message: ERR_NO_HOST_IMPORT_MEMORY_TYPE.to_owned(),
        });
    };

    let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
        .host_pointer(host_ptr);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(size_bytes)
        .memory_type_index(memory_type_index)
        .push_next(&mut import_info);

    // SAFETY: `alloc_info` chains `import_info` referencing valid aligned `host_ptr`.
    let memory = match unsafe { ctx.inner.device.allocate_memory(&alloc_info, None) } {
        Ok(mem) => mem,
        Err(err) => {
            // SAFETY: `buffer` is valid and destroyed on error path.
            unsafe { ctx.inner.device.destroy_buffer(buffer, None) };
            return Err(GpuError::Backend {
                message: format!("vkAllocateMemory (ImportMemoryHostPointerEXT) failed: {err}"),
            });
        }
    };

    // SAFETY: `buffer` and `memory` are valid handles on `ctx.inner.device`.
    if let Err(err) = unsafe { ctx.inner.device.bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: `buffer` is valid and destroyed on error path.
        unsafe {
            ctx.inner.device.destroy_buffer(buffer, None);
        }
        // SAFETY: `memory` is valid and freed on error path.
        unsafe {
            ctx.inner.device.free_memory(memory, None);
        }
        return Err(GpuError::Backend {
            message: format!("vkBindBufferMemory failed: {err}"),
        });
    }

    Ok(ImportedHostVkBuffer {
        ctx: ctx.clone(),
        buffer,
        memory,
        host_ptr: host_ptr.cast::<u8>(),
        size_bytes,
        keepalive: None,
    })
}

impl Context {
    /// Return the default [`HostImportPolicy`] for this Vulkan [`Context`] (`L110.D.2`).
    #[must_use]
    pub const fn default_host_import_policy(&self) -> HostImportPolicy {
        HostImportPolicy::for_current_target()
    }

    /// Construct a guarded [`ExternalHostMemoryImporter`] configured with this device's
    /// `minImportedHostPointerAlignment` and the specified [`HostImportPolicy`].
    #[must_use]
    pub fn external_host_memory_importer(
        &self,
        policy: HostImportPolicy,
    ) -> ExternalHostMemoryImporter {
        let align = min_host_pointer_alignment(self);
        ExternalHostMemoryImporter::new(policy, align)
    }

    /// Import a page-aligned host pointer into a zero-copy `VkBuffer` using `VK_EXT_external_memory_host`,
    /// enforcing `policy` (`MAX_ANDROID_VM_PIN_BYTES` on Android) before any Vulkan import call (`L110.D.2`).
    ///
    /// # Safety
    /// `host_ptr` must point to a valid host allocation or `mmap` of at least `size_bytes` bytes that
    /// outlives the returned [`ImportedHostVkBuffer`].
    ///
    /// # Errors
    /// Returns [`GpuError::AndroidVmPinCapExceeded`] if the Android `VmPin` cap would be exceeded.
    pub unsafe fn import_host_pointer_with_policy(
        &self,
        policy: HostImportPolicy,
        host_ptr: *mut c_void,
        size_bytes: u64,
    ) -> Result<ImportedHostVkBuffer, GpuError> {
        // SAFETY: Caller upholds `host_ptr` validity and lifetime.
        unsafe { import_host_pointer_vk(self, policy, host_ptr, size_bytes) }
    }

    /// Import an aligned host-allocated byte slice into a zero-copy `VkBuffer`, retaining `keepalive` (`L153.H.1`).
    ///
    /// # Errors
    /// Returns [`GpuError`] if alignment check fails, Android `VmPin` cap is exceeded, or driver rejects import.
    pub fn import_host_pointer_arc(
        &self,
        policy: HostImportPolicy,
        bytes: &[u8],
        keepalive: Arc<dyn Send + Sync>,
    ) -> Result<ImportedHostVkBuffer, GpuError> {
        let align = min_host_pointer_alignment(self);
        let addr = bytes.as_ptr() as usize as u64;
        let size_bytes = bytes.len() as u64;
        if size_bytes == 0 || !addr.is_multiple_of(align) || !size_bytes.is_multiple_of(align) {
            return Err(GpuError::Backend {
                message: format!(
                    "{ERR_UNALIGNED_HOST_POINTER}: addr={addr:#x}, size={size_bytes}, required_alignment={align}"
                ),
            });
        }
        // SAFETY: `bytes` is kept alive by `keepalive` attached to the returned buffer.
        let mut imported = unsafe {
            self.import_host_pointer_with_policy(
                policy,
                bytes.as_ptr().cast_mut().cast::<c_void>(),
                size_bytes,
            )?
        };
        imported = imported.with_keepalive(keepalive);
        Ok(imported)
    }

    /// Import mmap'd weight pages on unified memory or fall back to host copy (`L153.H.1`).
    ///
    /// # Errors
    /// Returns [`GpuError`] if buffer allocation or copy fails.
    pub fn import_or_copy_weight_pages_with_diagnostic(
        &self,
        policy: HostImportPolicy,
        weight_pages: &[u8],
        extension_policy: HostImportExtensionPolicy,
    ) -> Result<(HostWeightStorage, HostPointerWeightImportOutcome), GpuError> {
        import_or_copy_weight_pages_with_diagnostic(self, policy, weight_pages, extension_policy)
    }
}

fn lock_fallback_log() -> std::sync::MutexGuard<'static, Option<HostPointerFallbackDiagnostic>> {
    match LAST_HOST_POINTER_FALLBACK_LOG.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!(
                error = %poisoned,
                "LAST_HOST_POINTER_FALLBACK_LOG mutex poisoned; recovering inner diagnostic state"
            );
            poisoned.into_inner()
        }
    }
}

/// Return the most recent [`HostPointerFallbackDiagnostic`] emitted on fallback (`L153.H.1`).
#[must_use]
pub fn last_host_pointer_fallback_log() -> Option<HostPointerFallbackDiagnostic> {
    lock_fallback_log().clone()
}

/// Clear the recorded [`HostPointerFallbackDiagnostic`] and reset the fallback log counter (`L153.H.1`).
pub fn clear_host_pointer_fallback_log() {
    let mut guard = lock_fallback_log();
    *guard = None;
    drop(guard);
    HOST_POINTER_FALLBACK_LOG_COUNT.store(0, Ordering::SeqCst);
}

/// Return the total number of host-pointer fallback diagnostic log events recorded (`L153.H.1`).
#[must_use]
pub fn host_pointer_fallback_log_count() -> u64 {
    HOST_POINTER_FALLBACK_LOG_COUNT.load(Ordering::SeqCst)
}

/// Configure suppression of the host-pointer fallback diagnostic log for Gate R verification (`L153.H.1`).
pub fn set_suppress_host_pointer_fallback_log_for_gate_r(mode: FallbackLogGateRMode) {
    let suppress = matches!(mode, FallbackLogGateRMode::SuppressLog);
    SUPPRESS_FALLBACK_LOG_FOR_GATE_R.store(suppress, Ordering::SeqCst);
}

fn record_host_pointer_fallback_log(reason: HostPointerFallbackReason, size_bytes: u64) {
    if SUPPRESS_FALLBACK_LOG_FOR_GATE_R.load(Ordering::SeqCst) {
        return;
    }
    let code = reason.as_str();
    tracing::debug!(
        reason = code,
        size_bytes = size_bytes,
        "VK_EXT_external_memory_host weight import unavailable; falling back to host copy"
    );
    let mut guard = lock_fallback_log();
    *guard = Some(HostPointerFallbackDiagnostic {
        reason_kind: reason,
        reason: code.to_owned(),
        size_bytes,
    });
    drop(guard);
    HOST_POINTER_FALLBACK_LOG_COUNT.fetch_add(1, Ordering::SeqCst);
}

/// Decide whether `weight_pages` can be imported zero-copy via `VK_EXT_external_memory_host`
/// without performing the import (`L153.H.1`).
///
/// This is the single source of truth for every import precondition — extension support,
/// unified memory, the target's pinned-memory budget ([`HostImportPolicy`], e.g. the Android
/// `VmPin` cap) and `minImportedHostPointerAlignment` — so callers can pick a faster staging
/// path up front instead of hard-coding platform checks.
///
/// # Errors
/// Returns the [`HostPointerFallbackReason`] that would force a host-copy fallback.
pub fn check_host_pointer_import_eligibility(
    ctx: &Context,
    policy: HostImportPolicy,
    weight_pages: &[u8],
    extension_policy: HostImportExtensionPolicy,
) -> Result<(), HostPointerFallbackReason> {
    let size_bytes = weight_pages.len() as u64;
    if matches!(
        extension_policy,
        HostImportExtensionPolicy::SimulateExtensionUnavailable
    ) || !ctx.supports_external_memory_host()
    {
        return Err(HostPointerFallbackReason::ExtensionUnavailable);
    }
    if ctx.device_info().caps.upload_strategy != UploadStrategy::DirectUnified {
        return Err(HostPointerFallbackReason::NotUnifiedMemory);
    }
    if let Err(err) =
        validate_host_pointer_import(policy, size_bytes, read_proc_self_vm_pin_bytes())
    {
        tracing::debug!(
            error = %err,
            size_bytes = size_bytes,
            "Host pointer weight import exceeded Android VmPin cap"
        );
        return Err(HostPointerFallbackReason::AndroidVmPinBudgetExceeded);
    }
    let align = min_host_pointer_alignment(ctx);
    let addr = weight_pages.as_ptr() as usize as u64;
    if size_bytes == 0 || !addr.is_multiple_of(align) || !size_bytes.is_multiple_of(align) {
        return Err(HostPointerFallbackReason::AlignmentMismatch);
    }
    if !ctx
        .device_info()
        .enabled_features
        .contains(Feature::EXTERNAL_MEMORY_HOST)
    {
        return Err(HostPointerFallbackReason::ExtensionUnavailable);
    }
    Ok(())
}

/// Owner trait coupling an immutable pinned/mmap'd byte slice to a reference-counted keepalive
/// so safe zero-copy `VK_EXT_external_memory_host` imports can never outlive their backing memory.
///
/// # Safety
///
/// Implementors must guarantee that [`Self::as_weight_bytes`] returns a slice whose backing
/// address remains valid and immutable for as long as the `Arc<Self>` stays alive (e.g. a
/// `memmap2::Mmap` or page-aligned boxed slice), even after the owner is moved or cloned across
/// threads.
pub unsafe trait HostWeightOwner: Send + Sync + 'static {
    /// Returns the stable, immutable backing slice to import or copy into device memory.
    fn as_weight_bytes(&self) -> &[u8];
}

/// Safely imports host weight pages via `VK_EXT_external_memory_host`.
///
/// Keeps a strong `Arc<O>` alive inside the returned [`HostWeightStorage`] when imported zero-copy,
/// or falls back to a staged host-copy buffer otherwise. Prefer this API over
/// [`import_or_copy_weight_pages_with_diagnostic`] for new callers because the lifetime of the
/// imported host pages is structurally coupled to `owner` by the type system.
///
/// # Errors
///
/// Returns [`GpuError`] if the fallback buffer allocation or upload fails.
pub fn import_host_weight_owner<O: HostWeightOwner>(
    ctx: &Context,
    policy: HostImportPolicy,
    owner: Arc<O>,
    extension_policy: HostImportExtensionPolicy,
) -> Result<(HostWeightStorage, HostPointerWeightImportOutcome), GpuError> {
    let (storage, outcome) = import_or_copy_weight_pages_with_diagnostic(
        ctx,
        policy,
        owner.as_weight_bytes(),
        extension_policy,
    )?;
    let storage = match storage {
        HostWeightStorage::ImportedZeroCopy(imported) => {
            let keepalive: Arc<dyn Send + Sync> = owner;
            HostWeightStorage::ImportedZeroCopy(imported.with_keepalive(keepalive))
        }
        copied @ HostWeightStorage::CopiedDeviceBuffer(_) => copied,
    };
    Ok((storage, outcome))
}

/// Import mmap'd `weight_pages` via `VK_EXT_external_memory_host` or fall back to host copy (`L153.H.1`).
///
/// Logs the explicit diagnostic reason via `tracing::warn!` and records it into
/// [`last_host_pointer_fallback_log`] when falling back.
///
/// # Lifetime & Soundness Warning
///
/// When this function returns [`HostPointerWeightImportOutcome::ImportedZeroCopy`], the caller
/// **must** immediately attach an owning keepalive covering `weight_pages` via
/// [`HostWeightStorage::with_keepalive`] so the backing allocation outlives the imported
/// `VkBuffer`. Prefer [`import_host_weight_owner`], which couples the `Arc` owner automatically.
///
/// # Errors
/// Returns [`GpuError`] if fallback buffer allocation or write fails.
pub fn import_or_copy_weight_pages_with_diagnostic(
    ctx: &Context,
    policy: HostImportPolicy,
    weight_pages: &[u8],
    extension_policy: HostImportExtensionPolicy,
) -> Result<(HostWeightStorage, HostPointerWeightImportOutcome), GpuError> {
    let size_bytes = weight_pages.len() as u64;

    let fallback_reason = match check_host_pointer_import_eligibility(
        ctx,
        policy,
        weight_pages,
        extension_policy,
    ) {
        Err(reason) => reason,
        // SAFETY: eligibility verified `weight_pages` is non-empty and aligned to
        // `minImportedHostPointerAlignment`; it is valid for `size_bytes`.
        Ok(()) => match unsafe {
            ctx.import_host_pointer_with_policy(
                policy,
                weight_pages.as_ptr().cast_mut().cast::<c_void>(),
                size_bytes,
            )
        } {
            Ok(imported) => {
                return Ok((
                    HostWeightStorage::ImportedZeroCopy(imported),
                    HostPointerWeightImportOutcome::ImportedZeroCopy {
                        imported_bytes: size_bytes,
                    },
                ));
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    size_bytes = size_bytes,
                    "vkImportMemoryHostPointerEXT failed during weight import; falling back to host copy"
                );
                HostPointerFallbackReason::ExtensionUnavailable
            }
        },
    };

    record_host_pointer_fallback_log(fallback_reason, size_bytes);
    let word_len = weight_pages.len().div_ceil(U32_BYTE_WIDTH).max(1);
    let copy_buf =
        Buffer::<u32>::allocate(&ctx.inner, word_len, BindingType::Storage).map_err(|err| {
            GpuError::Backend {
                message: format!("failed to allocate weight buffer: {err}"),
            }
        })?;
    if !weight_pages.is_empty() {
        copy_buf
            .write_bytes(weight_pages)
            .map_err(|err| GpuError::Backend {
                message: format!("failed to copy weight pages into buffer: {err}"),
            })?;
    }
    Ok((
        HostWeightStorage::CopiedDeviceBuffer(copy_buf),
        HostPointerWeightImportOutcome::FallbackToHostCopy {
            copied_bytes: size_bytes,
            reason: fallback_reason,
        },
    ))
}

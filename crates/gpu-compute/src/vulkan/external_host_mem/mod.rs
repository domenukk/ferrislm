//! Desktop/Linux `VK_EXT_external_memory_host` zero-copy host-pointer import with strict Android `VmPin` cap (`L110.D.2`).
//!
//! On Desktop Linux/Windows/macOS (`!cfg!(target_os = "android")`), page-aligned `mmap` ranges
//! can be imported directly as zero-copy host-visible `VkBuffer`s via `vkImportMemoryHostPointerEXT`
//! (aligned to `minImportedHostPointerAlignment`).
//!
//! On Android (`cfg!(target_os = "android")`), `vkImportMemoryHostPointerEXT` invokes `pin_user_pages()`
//! (`FOLL_LONGTERM`) inside the kernel, inflating `/proc/self/status` `VmPin` and making pages non-reclaimable
//! by `kswapd0` (triggering immediate `lmkd` `SIGKILL`). We therefore strictly forbid large whole-file
//! `mmap` imports on Android and enforce a hard [`MAX_ANDROID_VM_PIN_BYTES`] (`16 MiB`) ceiling
//! verified against `/proc/self/status` `VmPin:` before any `vkImportMemoryHostPointerEXT` call.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use ash::vk;

pub use crate::error::GpuError;
use crate::vulkan::{Buffer, Context};

/// Hard maximum `VmPin` budget permitted on Android (`16 MiB = 16 * 1024 * 1024 B`, `L110.D.2`).
pub const MAX_ANDROID_VM_PIN_BYTES: u64 = 16 * 1024 * 1024;

/// Default host pointer import alignment (`4096 B` page alignment).
pub const DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT: u64 = 4096;

/// Path to the Linux process status pseudo-file reporting `VmPin:`.
pub const PROC_SELF_STATUS_PATH: &str = "/proc/self/status";

/// Prefix for the pinned virtual memory entry in `/proc/self/status`.
pub const VM_PIN_FIELD_PREFIX: &str = "VmPin:";

/// Multiplier converting kilobytes (`kB` in `/proc/self/status`) to bytes (`1024`).
pub const KIB_TO_BYTES: u64 = 1024;

/// Diagnostic code string for [`HostPointerFallbackReason::ExtensionUnavailable`] (`L153.H.1`).
pub const FALLBACK_REASON_EXTENSION_UNAVAILABLE: &str = "extension_unavailable";

/// Diagnostic code string for [`HostPointerFallbackReason::NotUnifiedMemory`] (`L153.H.1`).
pub const FALLBACK_REASON_NOT_UNIFIED_MEMORY: &str = "not_unified_memory";

/// Diagnostic code string for [`HostPointerFallbackReason::AlignmentMismatch`] (`L153.H.1`).
pub const FALLBACK_REASON_ALIGNMENT_MISMATCH: &str = "alignment_mismatch";

/// Diagnostic code string for [`HostPointerFallbackReason::AndroidVmPinBudgetExceeded`] (`L153.H.1`).
pub const FALLBACK_REASON_ANDROID_VM_PIN_BUDGET_EXCEEDED: &str = "android_vm_pin_budget_exceeded";

pub(super) const ERR_UNALIGNED_HOST_POINTER: &str =
    "host pointer or size is not aligned to minImportedHostPointerAlignment";
pub(super) const ERR_NO_HOST_IMPORT_MEMORY_TYPE: &str =
    "no host-visible Vulkan memory type supports vkImportMemoryHostPointerEXT";
pub(super) const U32_BYTE_WIDTH: usize = 4;

/// Explicit diagnostic reason why a zero-copy `VK_EXT_external_memory_host` weight import fell back to a host copy (`L153.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPointerFallbackReason {
    /// `VK_EXT_external_memory_host` is not supported or enabled on the Vulkan device.
    ExtensionUnavailable,
    /// The device is not unified memory (`UploadStrategy::DirectUnified`).
    NotUnifiedMemory,
    /// The host pointer address or byte size is not aligned to `minImportedHostPointerAlignment`.
    AlignmentMismatch,
    /// Importing would exceed the Android `VmPin` cap (`MAX_ANDROID_VM_PIN_BYTES`).
    AndroidVmPinBudgetExceeded,
}

impl HostPointerFallbackReason {
    /// Return the stable `snake_case` diagnostic reason code (`L153.H.1`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExtensionUnavailable => FALLBACK_REASON_EXTENSION_UNAVAILABLE,
            Self::NotUnifiedMemory => FALLBACK_REASON_NOT_UNIFIED_MEMORY,
            Self::AlignmentMismatch => FALLBACK_REASON_ALIGNMENT_MISMATCH,
            Self::AndroidVmPinBudgetExceeded => FALLBACK_REASON_ANDROID_VM_PIN_BUDGET_EXCEEDED,
        }
    }
}

impl std::fmt::Display for HostPointerFallbackReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Outcome of attempting to import mmap'd weight pages via `VK_EXT_external_memory_host` (`L153.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPointerWeightImportOutcome {
    /// Successfully imported `imported_bytes` directly as zero-copy GPU memory.
    ImportedZeroCopy {
        /// Number of bytes imported without copying.
        imported_bytes: u64,
    },
    /// Fell back to copying `copied_bytes` into a host-visible buffer with an explicit logged `reason`.
    FallbackToHostCopy {
        /// Number of bytes copied to the GPU buffer.
        copied_bytes: u64,
        /// Explicit diagnostic reason why zero-copy import was bypassed.
        reason: HostPointerFallbackReason,
    },
}

/// Diagnostic event recorded on fallback from host-pointer import to copy path (`L153.H.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostPointerFallbackDiagnostic {
    /// Structured fallback reason enum (`L153.H.1`).
    pub reason_kind: HostPointerFallbackReason,
    /// Failure reason code string.
    pub reason: String,
    /// Byte length of requested host memory import.
    pub size_bytes: u64,
}

static SIMULATED_VM_PIN_ACTIVE: AtomicBool = AtomicBool::new(false);
static SIMULATED_VM_PIN_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_HOST_POINTER_FALLBACK_LOG: Mutex<Option<HostPointerFallbackDiagnostic>> =
    Mutex::new(None);
pub(super) static HOST_POINTER_FALLBACK_LOG_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static SUPPRESS_FALLBACK_LOG_FOR_GATE_R: AtomicBool = AtomicBool::new(false);

/// Policy governing `VK_EXT_external_memory_host` zero-copy host-pointer imports (`L110.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostImportPolicy {
    /// Desktop Linux/Windows/macOS (`!cfg!(target_os = "android")`): allows importing page-aligned
    /// `mmap` ranges directly as zero-copy host-visible `VkBuffer`s.
    DesktopUnbounded,
    /// Android (`cfg!(target_os = "android")`): strictly forbids large whole-file `mmap` imports
    /// and enforces a hard `VmPin` ceiling (`MAX_ANDROID_VM_PIN_BYTES = 16 MiB`).
    AndroidBounded {
        /// Maximum allowed `/proc/self/status` `VmPin` bytes after importing (`<= 16 MiB`).
        max_vm_pin_bytes: u64,
    },
}

impl Default for HostImportPolicy {
    fn default() -> Self {
        Self::for_current_target()
    }
}

impl HostImportPolicy {
    /// Return the default [`HostImportPolicy`] for the current compilation target (`L110.D.2`).
    #[must_use]
    pub const fn for_current_target() -> Self {
        if cfg!(target_os = "android") {
            Self::AndroidBounded {
                max_vm_pin_bytes: MAX_ANDROID_VM_PIN_BYTES,
            }
        } else {
            Self::DesktopUnbounded
        }
    }

    /// Construct an explicit Android bounded policy with `MAX_ANDROID_VM_PIN_BYTES` (`16 MiB`).
    #[must_use]
    pub const fn android_default() -> Self {
        Self::AndroidBounded {
            max_vm_pin_bytes: MAX_ANDROID_VM_PIN_BYTES,
        }
    }
}

/// Parse `VmPin:` from `/proc/self/status` text and return the value in bytes (`L110.D.2`).
#[must_use]
pub fn parse_proc_status_vm_pin_bytes(status_text: &str) -> u64 {
    for line in status_text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(VM_PIN_FIELD_PREFIX) {
            for token in rest.split_whitespace() {
                match token.parse::<u64>() {
                    Ok(kb) => return kb.saturating_mul(KIB_TO_BYTES),
                    Err(err) => {
                        tracing::debug!(error = %err, token = %token, "Skipping non-numeric token in VmPin status line");
                    }
                }
            }
        }
    }
    0
}

/// Override `/proc/self/status` `VmPin` in bytes for deterministic testing.
pub fn set_simulated_vm_pin_bytes(override_bytes: Option<u64>) {
    if let Some(bytes) = override_bytes {
        SIMULATED_VM_PIN_BYTES.store(bytes, Ordering::SeqCst);
        SIMULATED_VM_PIN_ACTIVE.store(true, Ordering::SeqCst);
    } else {
        SIMULATED_VM_PIN_ACTIVE.store(false, Ordering::SeqCst);
        SIMULATED_VM_PIN_BYTES.store(0, Ordering::SeqCst);
    }
}

/// Override `/proc/self/status` `VmPin` from a simulated `/proc/self/status` snippet.
pub fn set_simulated_proc_status_vm_pin(status_text: &str) {
    let bytes = parse_proc_status_vm_pin_bytes(status_text);
    set_simulated_vm_pin_bytes(Some(bytes));
}

/// Read the active `VmPin` in bytes (consulting the test simulation override first, then `/proc/self/status`).
#[must_use]
pub fn read_proc_self_vm_pin_bytes() -> u64 {
    if SIMULATED_VM_PIN_ACTIVE.load(Ordering::SeqCst) {
        return SIMULATED_VM_PIN_BYTES.load(Ordering::SeqCst);
    }
    match std::fs::read_to_string(PROC_SELF_STATUS_PATH) {
        Ok(content) => parse_proc_status_vm_pin_bytes(&content),
        Err(err) => {
            tracing::debug!(error = %err, path = PROC_SELF_STATUS_PATH, "Failed to read /proc/self/status for VmPin");
            0
        }
    }
}

/// Validate whether a host-pointer import of `size` bytes is permitted under `policy`.
///
/// # Errors
/// Returns [`GpuError::AndroidVmPinCapExceeded`] when `policy` is [`HostImportPolicy::AndroidBounded`]
/// and `current_vm_pin_bytes + size > cap_bytes` (`MAX_ANDROID_VM_PIN_BYTES`).
pub fn validate_host_pointer_import(
    policy: HostImportPolicy,
    size: u64,
    current_vm_pin_bytes: u64,
) -> Result<(), GpuError> {
    if let HostImportPolicy::AndroidBounded { max_vm_pin_bytes } = policy {
        let cap_bytes = max_vm_pin_bytes.min(MAX_ANDROID_VM_PIN_BYTES);
        if current_vm_pin_bytes.saturating_add(size) > cap_bytes {
            return Err(GpuError::AndroidVmPinCapExceeded {
                requested_bytes: size,
                current_vm_pin_bytes,
                cap_bytes,
            });
        }
    }
    Ok(())
}

/// Receipt returned when a host-pointer mapping passes [`ExternalHostMemoryImporter`] validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostImportedMappingReceipt {
    /// Base host address aligned to `minImportedHostPointerAlignment`.
    pub host_addr: usize,
    /// Size of the imported mapping in bytes.
    pub size_bytes: u64,
    /// `VmPin` bytes observed prior to the import.
    pub prior_vm_pin_bytes: u64,
}

/// Guarded `VK_EXT_external_memory_host` importer enforcing alignment and the Android `VmPin` cap (`L110.D.2`).
#[derive(Debug)]
pub struct ExternalHostMemoryImporter {
    policy: HostImportPolicy,
    min_alignment: u64,
    vk_import_call_count: AtomicUsize,
}

#[must_use]
const fn resolve_host_pointer_alignment(device_alignment: Option<u64>) -> u64 {
    let raw = match device_alignment {
        Some(align) => align,
        None => DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT,
    };
    if raw == 0 {
        DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT
    } else {
        raw
    }
}

/// Return the effective `minImportedHostPointerAlignment` in bytes for `ctx` (`L153.H.1`).
#[must_use]
pub fn min_host_pointer_alignment(ctx: &Context) -> u64 {
    resolve_host_pointer_alignment(ctx.inner.info.min_imported_host_pointer_alignment)
}

/// Extension availability policy when attempting `VK_EXT_external_memory_host` weight imports (`L153.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HostImportExtensionPolicy {
    /// Query actual Vulkan device capabilities (`VK_EXT_external_memory_host`).
    #[default]
    UseDeviceCapabilities,
    /// Simulate `VK_EXT_external_memory_host` being unavailable to exercise the fallback path.
    SimulateExtensionUnavailable,
}

/// Control mode for [`set_suppress_host_pointer_fallback_log_for_gate_r`] (`L153.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FallbackLogGateRMode {
    /// Emit and record fallback diagnostic logs normally.
    #[default]
    Normal,
    /// Suppress fallback diagnostic logs to verify Gate R test sensitivity.
    SuppressLog,
}

impl Default for ExternalHostMemoryImporter {
    fn default() -> Self {
        Self::new(
            HostImportPolicy::for_current_target(),
            DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT,
        )
    }
}

impl ExternalHostMemoryImporter {
    /// Create a new [`ExternalHostMemoryImporter`] with an explicit [`HostImportPolicy`] and alignment requirement.
    #[must_use]
    pub const fn new(policy: HostImportPolicy, min_alignment: u64) -> Self {
        Self {
            policy,
            min_alignment: resolve_host_pointer_alignment(Some(min_alignment)),
            vk_import_call_count: AtomicUsize::new(0),
        }
    }

    /// Return the configured [`HostImportPolicy`].
    #[must_use]
    pub const fn policy(&self) -> HostImportPolicy {
        self.policy
    }

    /// Return the required `minImportedHostPointerAlignment` in bytes.
    #[must_use]
    pub const fn min_imported_host_pointer_alignment(&self) -> u64 {
        self.min_alignment
    }

    /// Return the number of times `vkImportMemoryHostPointerEXT` was invoked after passing all guards.
    #[must_use]
    pub fn vk_import_call_count(&self) -> usize {
        self.vk_import_call_count.load(Ordering::SeqCst)
    }

    /// Validate and record a host-pointer import using the current `/proc/self/status` `VmPin` value.
    ///
    /// # Errors
    /// Returns [`GpuError::AndroidVmPinCapExceeded`] without calling `vkImportMemoryHostPointerEXT`
    /// if the Android `VmPin` cap would be exceeded, or [`GpuError::UnalignedOffset`] if unaligned.
    pub fn try_import_host_mapping(
        &self,
        host_ptr: *const u8,
        size_bytes: u64,
    ) -> Result<HostImportedMappingReceipt, GpuError> {
        let current_vm_pin = read_proc_self_vm_pin_bytes();
        self.try_import_host_mapping_with_vm_pin(host_ptr, size_bytes, current_vm_pin)
    }

    /// Validate and record a host-pointer import against an explicit `current_vm_pin_bytes` reading.
    ///
    /// # Errors
    /// Returns [`GpuError::AndroidVmPinCapExceeded`] without calling `vkImportMemoryHostPointerEXT`
    /// if `current_vm_pin_bytes + size_bytes > cap_bytes`.
    pub fn try_import_host_mapping_with_vm_pin(
        &self,
        host_ptr: *const u8,
        size_bytes: u64,
        current_vm_pin_bytes: u64,
    ) -> Result<HostImportedMappingReceipt, GpuError> {
        validate_host_pointer_import(self.policy, size_bytes, current_vm_pin_bytes)?;

        let addr = host_ptr as usize;
        let align = self.min_alignment.max(1);
        if !(addr as u64).is_multiple_of(align) || !size_bytes.is_multiple_of(align) {
            return Err(GpuError::UnalignedOffset {
                offset: addr as u64,
                required_alignment: align,
            });
        }

        self.vk_import_call_count.fetch_add(1, Ordering::SeqCst);
        Ok(HostImportedMappingReceipt {
            host_addr: addr,
            size_bytes,
            prior_vm_pin_bytes: current_vm_pin_bytes,
        })
    }
}

/// Zero-copy Vulkan buffer backed by a `VK_EXT_external_memory_host` imported host pointer (`L110.D.2`).
pub struct ImportedHostVkBuffer {
    pub(super) ctx: Context,
    pub(super) buffer: vk::Buffer,
    pub(super) memory: vk::DeviceMemory,
    pub(super) host_ptr: *mut u8,
    pub(super) size_bytes: u64,
    pub(super) keepalive: Option<Arc<dyn Send + Sync>>,
}

// SAFETY: `ImportedHostVkBuffer` owns its `VkBuffer` and `VkDeviceMemory` handles on `ctx`,
// and `host_ptr` references host memory valid for `size_bytes` for the lifetime of `ImportedHostVkBuffer`.
unsafe impl Send for ImportedHostVkBuffer {}
// SAFETY: Shared references to `ImportedHostVkBuffer` only perform bounds-checked reads or pass Vulkan handles.
unsafe impl Sync for ImportedHostVkBuffer {}

impl std::fmt::Debug for ImportedHostVkBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImportedHostVkBuffer")
            .field("buffer", &self.buffer)
            .field("memory", &self.memory)
            .field("size_bytes", &self.size_bytes)
            .field("has_keepalive", &self.keepalive.is_some())
            .finish_non_exhaustive()
    }
}

impl ImportedHostVkBuffer {
    /// Return the raw `VkBuffer` handle.
    #[must_use]
    pub const fn raw_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Return the raw `VkDeviceMemory` handle.
    #[must_use]
    pub const fn raw_memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Return the imported size in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// Attach a keepalive owner so the underlying host allocation outlives this [`ImportedHostVkBuffer`].
    #[must_use]
    pub fn with_keepalive(mut self, keepalive: Arc<dyn Send + Sync>) -> Self {
        self.keepalive = Some(keepalive);
        self
    }

    /// Read the `u32` words stored in this zero-copy imported buffer (`L153.H.1`).
    ///
    /// # Errors
    /// Returns [`GpuError::Backend`] if `size_bytes` overflows `usize`.
    pub fn read_u32_words(&self) -> Result<Vec<u32>, GpuError> {
        let byte_len = usize::try_from(self.size_bytes).map_err(|err| GpuError::Backend {
            message: format!("imported buffer size_bytes overflowed usize: {err}"),
        })?;
        if byte_len == 0 || self.host_ptr.is_null() {
            return Ok(Vec::new());
        }
        // SAFETY: `self.host_ptr` is non-null and valid for `byte_len` bytes for the lifetime of `self`.
        let raw_bytes = unsafe { std::slice::from_raw_parts(self.host_ptr.cast_const(), byte_len) };
        let word_count = byte_len.div_ceil(U32_BYTE_WIDTH);
        let mut words = Vec::with_capacity(word_count);
        let (full_chunks, remainder) = raw_bytes.as_chunks::<U32_BYTE_WIDTH>();
        for &chunk in full_chunks {
            words.push(u32::from_le_bytes(chunk));
        }
        if !remainder.is_empty() {
            let mut tail = [0u8; U32_BYTE_WIDTH];
            if let Some(dst) = tail.get_mut(..remainder.len()) {
                dst.copy_from_slice(remainder);
            }
            words.push(u32::from_le_bytes(tail));
        }
        Ok(words)
    }
}

impl Drop for ImportedHostVkBuffer {
    fn drop(&mut self) {
        crate::vulkan::command::descriptor_cache::notify_vk_buffer_destroyed(
            self.ctx.inner.device.handle(),
            self.buffer,
        );
        // SAFETY: `self.buffer` is owned by `ImportedHostVkBuffer` and destroyed once on drop.
        unsafe {
            self.ctx.inner.device.destroy_buffer(self.buffer, None);
        }
        // SAFETY: `self.memory` is owned by `ImportedHostVkBuffer` and freed once on drop.
        unsafe {
            self.ctx.inner.device.free_memory(self.memory, None);
        }
    }
}

/// Storage backing for weight pages imported via `VK_EXT_external_memory_host` or copied into a device buffer (`L153.H.1`).
#[derive(Debug)]
pub enum HostWeightStorage {
    /// Zero-copy `VkBuffer` backed directly by `vkImportMemoryHostPointerEXT` without allocating or copying into a second `Buffer<u32>`.
    ImportedZeroCopy(ImportedHostVkBuffer),
    /// Host-visible `Buffer<u32>` allocated and populated via the fallback host-copy path.
    CopiedDeviceBuffer(Buffer<u32>),
}

impl HostWeightStorage {
    /// Return the underlying raw `VkBuffer` handle (`L153.H.1`).
    #[must_use]
    pub const fn as_vk_buffer(&self) -> vk::Buffer {
        match self {
            Self::ImportedZeroCopy(imported) => imported.raw_buffer(),
            Self::CopiedDeviceBuffer(buf) => buf.raw(),
        }
    }

    /// Return the underlying raw `VkDeviceMemory` handle (`L153.H.1`).
    #[must_use]
    pub fn raw_memory(&self) -> vk::DeviceMemory {
        match self {
            Self::ImportedZeroCopy(imported) => imported.raw_memory(),
            Self::CopiedDeviceBuffer(buf) => buf.raw_memory(),
        }
    }

    /// Return the byte size of the storage (`L153.H.1`).
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        match self {
            Self::ImportedZeroCopy(imported) => imported.size_bytes(),
            Self::CopiedDeviceBuffer(buf) => buf.size_bytes(),
        }
    }

    /// Return `true` if this storage is backed by a zero-copy [`ImportedHostVkBuffer`] (`L153.H.1`).
    #[must_use]
    pub const fn is_zero_copy(&self) -> bool {
        matches!(self, Self::ImportedZeroCopy(_))
    }

    /// Return a reference to the [`ImportedHostVkBuffer`] if zero-copy imported.
    #[must_use]
    pub const fn imported_buffer(&self) -> Option<&ImportedHostVkBuffer> {
        match self {
            Self::ImportedZeroCopy(imported) => Some(imported),
            Self::CopiedDeviceBuffer(_) => None,
        }
    }

    /// Return a reference to the [`Buffer<u32>`] if populated via the fallback host-copy path.
    #[must_use]
    pub const fn copied_buffer(&self) -> Option<&Buffer<u32>> {
        match self {
            Self::ImportedZeroCopy(_) => None,
            Self::CopiedDeviceBuffer(buf) => Some(buf),
        }
    }

    /// Attach a keepalive owner when backed by [`Self::ImportedZeroCopy`] so the host allocation outlives the `VkBuffer`.
    #[must_use]
    pub fn with_keepalive(self, keepalive: Arc<dyn Send + Sync>) -> Self {
        match self {
            Self::ImportedZeroCopy(imported) => {
                Self::ImportedZeroCopy(imported.with_keepalive(keepalive))
            }
            Self::CopiedDeviceBuffer(buf) => Self::CopiedDeviceBuffer(buf),
        }
    }

    /// Read the `u32` words stored in this weight buffer (`L153.H.1`).
    ///
    /// # Errors
    /// Returns [`GpuError`] if reading from the underlying buffer fails.
    pub fn read(&self) -> Result<Vec<u32>, GpuError> {
        match self {
            Self::ImportedZeroCopy(imported) => imported.read_u32_words(),
            Self::CopiedDeviceBuffer(buf) => buf.read().map_err(|err| GpuError::Backend {
                message: format!("failed to read copied weight buffer: {err}"),
            }),
        }
    }
}

impl crate::buffer::DeviceBuffer for HostWeightStorage {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> crate::buffer::BufferHandle {
        crate::buffer::BufferHandle(vk::Handle::as_raw(self.as_vk_buffer()))
    }

    fn raw_device_memory(&self) -> Option<u64> {
        Some(vk::Handle::as_raw(self.raw_memory()))
    }

    fn size_bytes(&self) -> u64 {
        Self::size_bytes(self)
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), crate::error::DeviceError> {
        match self {
            Self::CopiedDeviceBuffer(buf) => {
                crate::buffer::DeviceBuffer::write_bytes(buf, offset, data)
            }
            Self::ImportedZeroCopy(_imported) => Err(crate::error::DeviceError::Unsupported(
                "cannot write to read-only imported external host weight memory".to_owned(),
            )),
        }
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), crate::error::DeviceError> {
        match self {
            Self::CopiedDeviceBuffer(buf) => {
                crate::buffer::DeviceBuffer::read_bytes(buf, offset, out)
            }
            Self::ImportedZeroCopy(imported) => {
                if out.is_empty() {
                    return Ok(());
                }
                let out_len = match u64::try_from(out.len()) {
                    Ok(len) => len,
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            "HostWeightStorage read_bytes length overflowed u64"
                        );
                        return Err(crate::error::DeviceError::OutOfBounds {
                            offset,
                            size: u64::MAX,
                            buffer_size: imported.size_bytes,
                        });
                    }
                };
                if offset
                    .checked_add(out_len)
                    .is_none_or(|end| end > imported.size_bytes)
                {
                    return Err(crate::error::DeviceError::OutOfBounds {
                        offset,
                        size: out_len,
                        buffer_size: imported.size_bytes,
                    });
                }
                let off_usize = match usize::try_from(offset) {
                    Ok(off) => off,
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            "HostWeightStorage read_bytes offset overflowed usize"
                        );
                        return Err(crate::error::DeviceError::OutOfBounds {
                            offset,
                            size: out_len,
                            buffer_size: imported.size_bytes,
                        });
                    }
                };
                // SAFETY: `off_usize..off_usize + out.len()` is within `[0, imported.size_bytes)`.
                let src = unsafe { imported.host_ptr.add(off_usize) }.cast_const();
                // SAFETY: `src` and `out` are valid for `out.len()` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len());
                }
                Ok(())
            }
        }
    }

    fn host_ptr(&self, offset: u64) -> Option<*mut u8> {
        match self {
            Self::CopiedDeviceBuffer(buf) => crate::buffer::DeviceBuffer::host_ptr(buf, offset),
            // Imported host weight pages may live in a read-only (`PROT_READ`) mapping; never
            // hand out a mutable `*mut u8` pointer directly. Callers read via `read_bytes`.
            Self::ImportedZeroCopy(_imported) => None,
        }
    }
}

mod import;
#[cfg(test)]
mod tests;

pub use import::{
    HostWeightOwner, check_host_pointer_import_eligibility, clear_host_pointer_fallback_log,
    host_pointer_fallback_log_count, import_host_pointer_vk, import_host_weight_owner,
    import_or_copy_weight_pages_with_diagnostic, last_host_pointer_fallback_log,
    set_suppress_host_pointer_fallback_log_for_gate_r,
};

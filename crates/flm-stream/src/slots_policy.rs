//! Slot placement policy descriptors, `MemoryPriority::Low` streaming arena allocation, and
//! independent Vulkan staging upload helpers for [`crate::slots::VulkanSlotPool`] (`L180.D`).

use std::sync::Mutex;

#[cfg(feature = "wgpu")]
use gpu_compute::DeviceKindHint;
use gpu_compute::{
    BindingType, BufferDesc, ComputeDevice, DeviceBuffer, TypedBuffer, UploadStrategy,
    device::MemoryPriority,
};

use crate::error::{Result, StreamError};

/// Maximum pooled reusable staging buffers retained for concurrent unmapped slot writes.
const MAX_POOLED_UNMAPPED_STAGING_BUFFERS: usize = 4;

/// Shared lock-free-across-I/O pool of reusable staging buffers for unmapped non-Vulkan
/// [`DeviceBuffer`] slot writes so steady-state expert streaming avoids allocating a fresh
/// multi-megabyte `Vec<u8>` per miss without serializing concurrent `IoPool` workers.
static UNMAPPED_STAGING_POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// Diagnostic label attached to evictable streaming `SlotPool` device arenas (`L180.D`).
pub(crate) const SLOT_POOL_ARENA_LABEL: &str = "flm_stream_slot_pool_arena";

const POLICY_DEVICE_STR: &str = "Device";
const POLICY_UPLOAD_STR: &str = "Upload";
const POLICY_READBACK_STR: &str = "Readback";
const POLICY_UNIFIED_STR: &str = "UnifiedDeviceLocal";

const STRATEGY_DIRECT_UNIFIED_STR: &str = "DirectUnified";
const STRATEGY_STAGING_COPY_STR: &str = "StagingBufferCopy";
const STRATEGY_UNSUPPORTED_STR: &str = "UnsupportedUploadStrategy";

#[cfg(feature = "wgpu")]
const KIND_DISCRETE_STR: &str = "DiscreteGpu";
#[cfg(feature = "wgpu")]
const KIND_INTEGRATED_STR: &str = "IntegratedGpu";
#[cfg(feature = "wgpu")]
const KIND_VIRTUAL_STR: &str = "VirtualGpu";
#[cfg(feature = "wgpu")]
const KIND_CPU_STR: &str = "Cpu";
#[cfg(feature = "wgpu")]
const KIND_OTHER_STR: &str = "Other";

const ERR_ARENA_SIZE_OVERFLOW: &str = "SlotPool arena size overflows u64";

/// Backend-neutral memory placement hint for [`crate::slots::VulkanSlotPool::new_with_slot_size`] (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotPlacementPolicy {
    /// Pure device-local VRAM placement (not persistently host-mapped).
    Device,
    /// Host-visible upload memory intended for CPU-to-GPU writes.
    Upload,
    /// Host-visible cached memory intended for GPU-to-CPU readback.
    Readback,
    /// Unified or `ReBAR` device-local memory preferring persistent host mapping when available.
    UnifiedDeviceLocal,
}

impl SlotPlacementPolicy {
    /// Returns the static identifier string for this policy with zero heap allocation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Device => POLICY_DEVICE_STR,
            Self::Upload => POLICY_UPLOAD_STR,
            Self::Readback => POLICY_READBACK_STR,
            Self::UnifiedDeviceLocal => POLICY_UNIFIED_STR,
        }
    }

    /// Returns `true` when this placement policy prefers persistent host mapping.
    #[must_use]
    pub const fn prefers_host_mapping(self) -> bool {
        !matches!(self, Self::Device)
    }
}

/// Zero-allocation placement policy contract accepted by [`crate::slots::VulkanSlotPool::new_with_slot_size`] (`L180.D`).
pub trait SlotMemoryPolicy: Copy {
    /// Static identifier string for diagnostics with zero heap allocation.
    fn as_str(self) -> &'static str;

    /// Returns `true` when the caller wants persistent host mapping if the device memory type supports it.
    fn prefers_host_mapping(self) -> bool;
}

impl SlotMemoryPolicy for SlotPlacementPolicy {
    #[inline]
    fn as_str(self) -> &'static str {
        Self::as_str(self)
    }

    #[inline]
    fn prefers_host_mapping(self) -> bool {
        Self::prefers_host_mapping(self)
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
impl SlotMemoryPolicy for gpu_compute::vulkan::MemoryPolicy {
    #[inline]
    fn as_str(self) -> &'static str {
        Self::as_str(self)
    }

    #[inline]
    fn prefers_host_mapping(self) -> bool {
        Self::prefers_host_mapping(self)
    }
}

/// Returns the static string identifier for `strategy` with zero formatting overhead.
#[must_use]
pub(crate) const fn upload_strategy_as_str(strategy: UploadStrategy) -> &'static str {
    match strategy {
        UploadStrategy::DirectUnified => STRATEGY_DIRECT_UNIFIED_STR,
        UploadStrategy::StagingBufferCopy => STRATEGY_STAGING_COPY_STR,
        _ => STRATEGY_UNSUPPORTED_STR,
    }
}

/// Returns the static string identifier for `kind` with zero formatting overhead.
#[cfg(feature = "wgpu")]
#[must_use]
pub(crate) const fn device_kind_hint_as_str(kind: DeviceKindHint) -> &'static str {
    match kind {
        DeviceKindHint::DiscreteGpu => KIND_DISCRETE_STR,
        DeviceKindHint::IntegratedGpu => KIND_INTEGRATED_STR,
        DeviceKindHint::VirtualGpu => KIND_VIRTUAL_STR,
        DeviceKindHint::Cpu => KIND_CPU_STR,
        _ => KIND_OTHER_STR,
    }
}

/// Allocates a streaming expert slot arena buffer with [`MemoryPriority::Low`] (`0.1`) so
/// `VK_EXT_memory_priority` evicts streaming expert slots ahead of [`MemoryPriority::High`]
/// resident trunk weights and KV/recurrent caches under discrete VRAM pressure (`L180.D`).
pub(crate) fn alloc_streaming_arena_buffer(
    device: &dyn ComputeDevice,
    total_capacity: usize,
) -> Result<TypedBuffer<u8>> {
    let size_bytes = u64::try_from(total_capacity).map_err(|err| {
        StreamError::from(flm_common::Error::InvalidShape(format!(
            "{ERR_ARENA_SIZE_OVERFLOW}: {err}"
        )))
    })?;
    let desc = BufferDesc::storage(size_bytes)
        .with_label(SLOT_POOL_ARENA_LABEL)
        .with_host_visible();
    let raw = device.alloc_with_priority(&desc, MemoryPriority::Low)?;
    Ok(TypedBuffer::<u8>::from_raw(raw, BindingType::Storage)?)
}

/// Returns the [`MemoryPriority`] recorded on `buf` (defaults to [`MemoryPriority::Low`]).
#[must_use]
pub(crate) fn device_arena_memory_priority(buf: &dyn DeviceBuffer) -> MemoryPriority {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk_buf) = buf
        .as_any()
        .downcast_ref::<gpu_compute::vulkan::Buffer<u8>>()
    {
        return vk_buf.memory_priority();
    }
    if buf.size_bytes() == 0 {
        return MemoryPriority::Low;
    }
    MemoryPriority::Low
}

/// Returns `true` when an unmapped device arena can execute staged uploads independently of an
/// already-submitted primary compute command list gated on [`crate::UploadTimelineGate`] (`L180.D`).
#[must_use]
pub(crate) fn device_arena_supports_upload_timeline_gate(
    buf: &dyn DeviceBuffer,
    mapped: bool,
) -> bool {
    if mapped {
        return true;
    }
    if buf.size_bytes() == 0 {
        return false;
    }
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk_buf) = buf
        .as_any()
        .downcast_ref::<gpu_compute::vulkan::Buffer<u8>>()
    {
        return vk_buf.is_host_mapped() || vk_buf.supports_independent_transfer();
    }
    false
}

/// Uploads `data` into an unmapped device arena at `offset`, using the independent Vulkan transfer
/// path when available so background `IoPool` workers complete staged DMA and then signal
/// [`crate::UploadTimelineGate`] without waiting on the gated primary compute queue (`L180.D`).
pub(crate) fn write_unmapped_device_bytes(
    buf: &dyn DeviceBuffer,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk_buf) = buf
        .as_any()
        .downcast_ref::<gpu_compute::vulkan::Buffer<u8>>()
    {
        vk_buf.write_bytes_independent(offset, data)?;
        return Ok(());
    }
    buf.write_bytes(offset, data)?;
    Ok(())
}

/// Uploads contiguous `slices` into an unmapped device arena at `offset` via the independent
/// Vulkan staging path when available (`L180.D`).
pub(crate) fn write_unmapped_device_vectored(
    buf: &dyn DeviceBuffer,
    offset: u64,
    slices: &[&[u8]],
) -> Result<usize> {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk_buf) = buf
        .as_any()
        .downcast_ref::<gpu_compute::vulkan::Buffer<u8>>()
    {
        return Ok(vk_buf.write_bytes_vectored_independent(offset, slices)?);
    }
    Ok(buf.write_bytes_vectored(offset, slices)?)
}

/// Invokes `writer` directly against a 4096-byte page-aligned staging slot on unmapped Vulkan
/// buffers (or a shared reusable staging buffer on non-Vulkan device buffers, zero steady-state
/// host heap allocation) and transfers the result to `offset` (`L180.D`).
pub(crate) fn write_unmapped_device_with(
    buf: &dyn DeviceBuffer,
    offset: u64,
    expected_bytes: usize,
    writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
) -> Result<()> {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk_buf) = buf
        .as_any()
        .downcast_ref::<gpu_compute::vulkan::Buffer<u8>>()
    {
        return vk_buf.write_bytes_with_independent(
            offset,
            expected_bytes,
            writer,
            StreamError::from,
        );
    }
    let mut scratch = {
        let mut pool = match UNMAPPED_STAGING_POOL.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!("UNMAPPED_STAGING_POOL mutex poisoned; recovering staging pool");
                poisoned.into_inner()
            }
        };
        match pool.pop() {
            Some(buf) => buf,
            None => Vec::with_capacity(expected_bytes),
        }
    };
    if scratch.len() < expected_bytes {
        scratch.resize(expected_bytes, 0_u8);
    }
    let write_result = if let Some(staging_slice) = scratch.get_mut(..expected_bytes) {
        writer(staging_slice).and_then(|()| {
            buf.write_bytes(offset, staging_slice)
                .map_err(StreamError::from)
        })
    } else {
        Err(StreamError::IoTask(format!(
            "unmapped staging scratch slice out of bounds for {expected_bytes} bytes"
        )))
    };
    let mut pool = match UNMAPPED_STAGING_POOL.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!("UNMAPPED_STAGING_POOL mutex poisoned on return; recovering pool");
            poisoned.into_inner()
        }
    };
    if pool.len() < MAX_POOLED_UNMAPPED_STAGING_BUFFERS {
        pool.push(scratch);
    }
    drop(pool);
    write_result
}

#[cfg(test)]
mod tests {
    use std::sync::RwLock;

    use super::*;

    const TEST_BUF_BYTES: usize = 16_384;
    const FIRST_WRITE_LEN: usize = 4_096;
    const SECOND_WRITE_LEN: usize = 2_048;
    const SECOND_WRITE_OFFSET: u64 = 4_096;
    const FIRST_FILL_BYTE: u8 = 0x5A;
    const SECOND_FILL_BYTE: u8 = 0xA5;

    #[derive(Debug)]
    struct RecordingUnmappedBuffer {
        handle: gpu_compute::BufferHandle,
        bytes: RwLock<Vec<u8>>,
    }

    impl RecordingUnmappedBuffer {
        fn new(size: usize) -> Self {
            Self {
                handle: gpu_compute::BufferHandle(1),
                bytes: RwLock::new(vec![0_u8; size]),
            }
        }
    }

    impl DeviceBuffer for RecordingUnmappedBuffer {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn handle(&self) -> gpu_compute::BufferHandle {
            self.handle
        }

        fn size_bytes(&self) -> u64 {
            TEST_BUF_BYTES as u64
        }

        fn write_bytes(
            &self,
            offset: u64,
            data: &[u8],
        ) -> std::result::Result<(), gpu_compute::DeviceError> {
            let start =
                usize::try_from(offset).map_err(|err| gpu_compute::DeviceError::Backend {
                    message: err.to_string(),
                })?;
            let end = start.saturating_add(data.len());
            self.bytes
                .write()
                .map_err(|err| gpu_compute::DeviceError::Backend {
                    message: err.to_string(),
                })?
                .get_mut(start..end)
                .ok_or(gpu_compute::DeviceError::OutOfBounds {
                    offset,
                    size: data.len() as u64,
                    buffer_size: TEST_BUF_BYTES as u64,
                })?
                .copy_from_slice(data);
            Ok(())
        }

        fn read_bytes(
            &self,
            offset: u64,
            out: &mut [u8],
        ) -> std::result::Result<(), gpu_compute::DeviceError> {
            let start =
                usize::try_from(offset).map_err(|err| gpu_compute::DeviceError::Backend {
                    message: err.to_string(),
                })?;
            let end = start.saturating_add(out.len());
            out.copy_from_slice(
                self.bytes
                    .read()
                    .map_err(|err| gpu_compute::DeviceError::Backend {
                        message: err.to_string(),
                    })?
                    .get(start..end)
                    .ok_or(gpu_compute::DeviceError::OutOfBounds {
                        offset,
                        size: out.len() as u64,
                        buffer_size: TEST_BUF_BYTES as u64,
                    })?,
            );
            Ok(())
        }
    }

    #[test]
    fn write_unmapped_device_with_reuses_staging_scratch_without_reallocating() {
        let buf = RecordingUnmappedBuffer::new(TEST_BUF_BYTES);
        let mut first_ptr = 0usize;
        let mut second_ptr = 0usize;
        write_unmapped_device_with(&buf, 0, FIRST_WRITE_LEN, &mut |dst| {
            first_ptr = dst.as_ptr() as usize;
            dst.fill(FIRST_FILL_BYTE);
            Ok(())
        })
        .expect("first unmapped write succeeds");
        write_unmapped_device_with(&buf, SECOND_WRITE_OFFSET, SECOND_WRITE_LEN, &mut |dst| {
            second_ptr = dst.as_ptr() as usize;
            dst.fill(SECOND_FILL_BYTE);
            Ok(())
        })
        .expect("second unmapped write succeeds");

        assert_ne!(first_ptr, 0);
        assert_eq!(
            first_ptr, second_ptr,
            "write_unmapped_device_with must reuse the staging Vec instead of allocating per call"
        );
        let mut readback_first = vec![0_u8; FIRST_WRITE_LEN];
        buf.read_bytes(0, &mut readback_first)
            .expect("readback first range");
        assert!(readback_first.iter().all(|&b| b == FIRST_FILL_BYTE));
        let mut readback_second = vec![0_u8; SECOND_WRITE_LEN];
        buf.read_bytes(SECOND_WRITE_OFFSET, &mut readback_second)
            .expect("readback second range");
        assert!(readback_second.iter().all(|&b| b == SECOND_FILL_BYTE));
    }
}

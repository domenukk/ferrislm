// verification-level: V5
//! Persistently mapped slot pools on non-coherent memory (`L172.A.5`).
//!
//! The Mali-G715 (Pixel 9 Pro) exposes no memory type that is both `HOST_CACHED` and
//! `HOST_COHERENT`, so the Vulkan allocator maps slot arenas as cached non-coherent memory there.
//! CPU stores into such a mapping stay in CPU caches until `vkFlushMappedMemoryRanges`, and CPU
//! loads can hit stale lines until `vkInvalidateMappedMemoryRanges`. Unflushed expert uploads made
//! streamed `MoE` decode read stale expert weights on the Pixel: greedy output changed from run to
//! run, and in-app `edge0-8b` turns were garbage.
//!
//! [`NonCoherentBuffer`] models that mapping: `host_ptr` exposes the CPU-cache view, the device
//! only observes bytes published by `flush_mapped_range`, and the CPU only observes device writes
//! after `invalidate_mapped_range`.
#![cfg(test)]

use std::{
    ops::Range,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
};

use flm_common::SlotId;
use flm_stream::{MultiChunkSlotPool, VulkanSlotPool};
use gpu_compute::{BufferDesc, BufferHandle, ComputeDevice, DeviceBuffer, DeviceCaps, DeviceError};

/// Bytes per test slot (one page, already a multiple of the 256-byte slot alignment).
const SLOT_BYTES: usize = 4096;
/// Assignable slots per test pool.
const NUM_SLOTS: usize = 4;
/// Byte device memory holds before the pool initialises it (stale DRAM contents).
const STALE_DEVICE_BYTE: u8 = 0xA5;
/// Payload byte a streamed expert upload writes.
const UPLOAD_BYTE: u8 = 0x3C;
/// Byte a GPU-side write leaves in device memory.
const DEVICE_WRITE_BYTE: u8 = 0x5A;
/// Offset of the partial range `write_slot_range` fills (one `pread` span of a split bundle).
const RANGE_OFFSET: usize = 1024;
/// Length of the partial range `write_slot_range` fills.
const RANGE_LEN: usize = 512;
/// Storage-binding and buffer-size cap of the test device.
const DEVICE_MAX_BUFFER_BYTES: u64 = 1 << 20;
/// Storage-buffer offset alignment of the test device.
const DEVICE_OFFSET_ALIGNMENT: u64 = 256;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Mapped buffer with separate CPU-cache and device-memory views (non-coherent memory model).
#[derive(Debug)]
struct NonCoherentBuffer {
    handle: BufferHandle,
    cpu_cache: Box<[AtomicU8]>,
    device_memory: Mutex<Vec<u8>>,
}

impl NonCoherentBuffer {
    fn new(handle: u64, size: usize) -> Self {
        Self {
            handle: BufferHandle(handle),
            cpu_cache: std::iter::repeat_with(|| AtomicU8::new(STALE_DEVICE_BYTE))
                .take(size)
                .collect(),
            device_memory: Mutex::new(vec![STALE_DEVICE_BYTE; size]),
        }
    }

    fn checked_range(&self, offset: u64, len: u64) -> Result<Range<usize>, DeviceError> {
        let oob = || DeviceError::OutOfBounds {
            offset,
            size: len,
            buffer_size: self.size_bytes(),
        };
        let start = usize::try_from(offset).map_err(|_overflow| oob())?;
        let len = usize::try_from(len).map_err(|_overflow| oob())?;
        let end = start
            .checked_add(len)
            .filter(|&end| end <= self.cpu_cache.len())
            .ok_or_else(oob)?;
        Ok(start..end)
    }

    /// Bytes the GPU observes in `[offset, offset + len)`.
    fn device_view(&self, offset: u64, len: usize) -> Result<Vec<u8>, DeviceError> {
        let range = self.checked_range(offset, len as u64)?;
        let bytes = self
            .device_memory
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(range)
            .ok_or_else(|| DeviceError::OutOfBounds {
                offset,
                size: len as u64,
                buffer_size: self.size_bytes(),
            })?
            .to_vec();
        Ok(bytes)
    }

    /// A GPU write: lands in device memory and leaves CPU caches untouched.
    fn device_write(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let range = self.checked_range(offset, data.len() as u64)?;
        if let Some(dst) = self
            .device_memory
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_mut(range)
        {
            dst.copy_from_slice(data);
        }
        Ok(())
    }
}

impl DeviceBuffer for NonCoherentBuffer {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        self.cpu_cache.len() as u64
    }

    /// Driver upload path (stage + flush): both views end up holding `data`.
    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let range = self.checked_range(offset, data.len() as u64)?;
        for (cell, &byte) in self.cpu_cache[range].iter().zip(data) {
            cell.store(byte, Ordering::Relaxed);
        }
        self.device_write(offset, data)
    }

    /// Driver readback path (invalidate + read): returns device memory.
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        out.copy_from_slice(&self.device_view(offset, out.len())?);
        Ok(())
    }

    fn host_ptr(&self, offset: u64) -> Option<*mut u8> {
        let Ok(offset) = usize::try_from(offset) else {
            return None;
        };
        (offset <= self.cpu_cache.len()).then(|| {
            self.cpu_cache
                .as_ptr()
                .cast::<u8>()
                .cast_mut()
                .wrapping_add(offset)
        })
    }

    /// Cache clean: publishes the CPU view of the range to device memory.
    fn flush_mapped_range(&self, offset: u64, len: u64) -> Result<(), DeviceError> {
        let range = self.checked_range(offset, len)?;
        let mut device = self
            .device_memory
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for idx in range {
            if let (Some(dst), Some(cell)) = (device.get_mut(idx), self.cpu_cache.get(idx)) {
                *dst = cell.load(Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Cache invalidate: refreshes the CPU view of the range from device memory.
    fn invalidate_mapped_range(&self, offset: u64, len: u64) -> Result<(), DeviceError> {
        let range = self.checked_range(offset, len)?;
        let device = self
            .device_memory
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for idx in range {
            if let (Some(&byte), Some(cell)) = (device.get(idx), self.cpu_cache.get(idx)) {
                cell.store(byte, Ordering::Relaxed);
            }
        }
        Ok(())
    }
}

/// Unified-memory device whose every allocation is a [`NonCoherentBuffer`].
#[derive(Debug)]
struct NonCoherentUmaDevice {
    caps: DeviceCaps,
    next_handle: AtomicU64,
    buffers: Mutex<Vec<Arc<NonCoherentBuffer>>>,
}

impl NonCoherentUmaDevice {
    fn new() -> Self {
        let architecture = gpu_compute::caps::GpuArchitecture::Mali;
        Self {
            caps: DeviceCaps {
                subgroup: gpu_compute::SubgroupSupport::CPU_REFERENCE,
                max_storage_buffer_range: DEVICE_MAX_BUFFER_BYTES,
                max_buffer_size: DEVICE_MAX_BUFFER_BYTES,
                min_storage_buffer_offset_alignment: DEVICE_OFFSET_ALIGNMENT,
                max_bindings_per_dispatch: 8,
                max_push_constant_size: 256,
                supports_f16: true,
                supports_timestamps: false,
                supports_cooperative_matrix: false,
                supports_cooperative_matrix2: false,
                supports_shader_bfloat16: false,
                supports_metal_objects: false,
                has_integer_dot_product: false,
                max_workgroup_invocations: 256,
                supports_aliased_storage_bindings: false,
                upload_strategy: gpu_compute::UploadStrategy::DirectUnified,
                kind_hint: gpu_compute::DeviceKindHint::IntegratedGpu,
                mailbox_support: gpu_compute::MailboxSupport::PersistentlyMapped,
                vendor_id: gpu_compute::caps::VENDOR_ID_ARM,
                device_id: 0,
                driver_version: 0,
                architecture,
                kernel_tuning: architecture.kernel_tuning(),
            },
            next_handle: AtomicU64::new(1),
            buffers: Mutex::new(Vec::new()),
        }
    }

    fn buffers(&self) -> Vec<Arc<NonCoherentBuffer>> {
        self.buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ComputeDevice for NonCoherentUmaDevice {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    /// Models the native Vulkan backend (the trait default reports `Wgpu`).
    fn backend_kind(&self) -> gpu_compute::BackendKind {
        gpu_compute::BackendKind::Vulkan
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let size =
            usize::try_from(desc.size_bytes).map_err(|err| DeviceError::AllocationFailed {
                size_bytes: desc.size_bytes,
                reason: err.to_string(),
            })?;
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let buffer = Arc::new(NonCoherentBuffer::new(handle, size));
        self.buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::clone(&buffer));
        Ok(buffer)
    }

    fn compile(
        &self,
        _spec: &gpu_compute::KernelSpec<'_>,
    ) -> Result<Arc<dyn gpu_compute::ComputeKernel>, DeviceError> {
        Err(unsupported())
    }

    fn recorder(&self) -> Result<Box<dyn gpu_compute::CommandRecorder>, DeviceError> {
        Err(unsupported())
    }

    fn enqueue_read(
        &self,
        _buffer: &dyn DeviceBuffer,
        _offset: usize,
        _len: usize,
    ) -> Result<gpu_compute::ReadbackTicket, DeviceError> {
        Err(unsupported())
    }

    fn poll_read(
        &self,
        _ticket: gpu_compute::ReadbackTicket,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        Err(unsupported())
    }
}

fn unsupported() -> DeviceError {
    DeviceError::Backend {
        message: "non-coherent memory model device has no kernels or queues".to_owned(),
    }
}

/// Maps a persistently mapped slot pool onto the test device.
fn mapped_pool(
    device: &NonCoherentUmaDevice,
) -> Result<VulkanSlotPool, Box<dyn std::error::Error>> {
    Ok(VulkanSlotPool::new_with_slot_size_and_upload_strategy(
        device,
        NUM_SLOTS,
        SLOT_BYTES,
        gpu_compute::UploadStrategy::DirectUnified,
    )?)
}

/// The arena backing `pool` on the test device.
fn arena(pool: &VulkanSlotPool) -> Result<&NonCoherentBuffer, Box<dyn std::error::Error>> {
    pool.device_buffer()
        .and_then(|buf| buf.as_any().downcast_ref::<NonCoherentBuffer>())
        .ok_or_else(|| "slot pool is not backed by the non-coherent test buffer".into())
}

#[test]
fn split_span_upload_reaches_device_memory() -> TestResult {
    let device = NonCoherentUmaDevice::new();
    let pool = mapped_pool(&device)?;
    let slot = SlotId::new(1);
    pool.write_slot_range(slot, RANGE_OFFSET, &[UPLOAD_BYTE; RANGE_LEN])?;

    let span_offset = pool.slot_offset(slot)? + RANGE_OFFSET as u64;
    let seen = arena(&pool)?.device_view(span_offset, RANGE_LEN)?;
    assert!(
        seen.iter().all(|&b| b == UPLOAD_BYTE),
        "GPU must observe the uploaded span, not stale bytes left in CPU caches"
    );
    Ok(())
}

#[test]
fn direct_dma_upload_reaches_device_memory() -> TestResult {
    let device = NonCoherentUmaDevice::new();
    let pool = mapped_pool(&device)?;
    let slot = SlotId::new(2);
    let written = pool.write_slot_with(slot, SLOT_BYTES, &mut |dest| {
        dest.fill(UPLOAD_BYTE);
        Ok(())
    })?;
    assert_eq!(written, SLOT_BYTES);

    let seen = arena(&pool)?.device_view(pool.slot_offset(slot)?, SLOT_BYTES)?;
    assert!(
        seen.iter().all(|&b| b == UPLOAD_BYTE),
        "GPU must observe a bundle read straight into the mapped slot"
    );
    Ok(())
}

#[test]
fn whole_slot_write_then_zero_reach_device_memory() -> TestResult {
    let device = NonCoherentUmaDevice::new();
    let pool = mapped_pool(&device)?;
    let slot = SlotId::new(0);
    pool.write_slot(slot, &[UPLOAD_BYTE; SLOT_BYTES])?;
    let offset = pool.slot_offset(slot)?;
    assert!(
        arena(&pool)?
            .device_view(offset, SLOT_BYTES)?
            .iter()
            .all(|&b| b == UPLOAD_BYTE)
    );

    pool.zero_slot(slot)?;
    assert!(
        arena(&pool)?
            .device_view(offset, SLOT_BYTES)?
            .iter()
            .all(|&b| b == 0),
        "zeroed slot must read as zeros on the GPU"
    );
    Ok(())
}

#[test]
fn overflow_slot_is_zero_in_device_memory() -> TestResult {
    let device = NonCoherentUmaDevice::new();
    let pool = mapped_pool(&device)?;
    let overflow = pool.overflow_slot();
    let seen = arena(&pool)?.device_view(pool.slot_offset(overflow)?, SLOT_BYTES)?;
    assert!(
        seen.iter().all(|&b| b == 0),
        "Trap T8 overflow slot must be zero where the GPU reads it"
    );
    Ok(())
}

#[test]
fn host_slot_readback_observes_device_writes() -> TestResult {
    let device = NonCoherentUmaDevice::new();
    let pool = mapped_pool(&device)?;
    let slot = SlotId::new(3);
    arena(&pool)?.device_write(pool.slot_offset(slot)?, &[DEVICE_WRITE_BYTE; SLOT_BYTES])?;

    let mut out = vec![0u8; SLOT_BYTES];
    pool.read_slot(slot, &mut out)?;
    assert!(
        out.iter().all(|&b| b == DEVICE_WRITE_BYTE),
        "host readback must not return stale CPU cache lines"
    );
    Ok(())
}

#[test]
fn multi_chunk_pool_zeroes_every_chunk_in_device_memory() -> TestResult {
    let device = NonCoherentUmaDevice::new();
    let chunk_bytes = 2 * SLOT_BYTES;
    let _pool = MultiChunkSlotPool::new_device_with_mapping(
        &device,
        NUM_SLOTS,
        SLOT_BYTES,
        chunk_bytes,
        true,
        1,
    )?;

    let buffers = device.buffers();
    assert!(
        buffers.len() > 1,
        "expected several chunks plus the overflow pool"
    );
    for buffer in buffers {
        let len = usize::try_from(buffer.size_bytes())?;
        let seen = buffer.device_view(0, len)?;
        let first_stale = seen.iter().position(|&b| b != 0);
        assert_eq!(
            first_stale, None,
            "every chunk (and the overflow pool) must be zero on the GPU ({len}-byte buffer)"
        );
    }
    Ok(())
}

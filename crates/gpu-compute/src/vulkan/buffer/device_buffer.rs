//! [`Context`] buffer allocation helpers, Vulkan memory-type selection, and [`DeviceBuffer`] implementation.

use ash::vk;

use super::{BindingType, Buffer, BufferStorage};
use crate::{
    buffer::{BufferHandle, DeviceBuffer},
    error::DeviceError,
    vulkan::{Context, Result, layout::ShaderType},
};

impl Context {
    /// Allocates an uninitialised storage buffer of `len` elements without zero-filling.
    ///
    /// Prefer this over [`Self::storage`] when the buffer will be immediately written by the host
    /// or by a compute shader/transfer command.
    ///
    /// # Errors
    ///
    /// Returns [`crate::vulkan::Error::AllocationTooLarge`] if `len` overflows or an error if GPU memory
    /// allocation fails.
    pub fn storage_uninit<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
    ) -> Result<Buffer<T>> {
        Buffer::<T>::allocate(&self.inner, len, BindingType::Storage)
    }

    /// Allocates an uninitialised storage buffer of `len` elements and populates it in-place
    /// directly inside the mapped host-visible GPU memory via `init`, avoiding any intermediate
    /// host `Vec<T>` allocation or zero-fill pass.
    ///
    /// # Errors
    ///
    /// Returns [`crate::vulkan::Error::AllocationTooLarge`] if `len` overflows or an error if GPU memory
    /// allocation fails.
    pub fn storage_with<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
        init: impl FnOnce(&mut [T]),
    ) -> Result<Buffer<T>> {
        let buffer = Buffer::<T>::allocate(&self.inner, len, BindingType::Storage)?;
        buffer.with_mut_slice(init)?;
        Ok(buffer)
    }

    /// Allocates a zero-filled storage buffer of `len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`crate::vulkan::Error::AllocationTooLarge`] if `len` overflows or an error if GPU memory
    /// allocation fails.
    pub fn storage<T: ShaderType + Send + Sync + 'static>(&self, len: usize) -> Result<Buffer<T>> {
        let buffer = Buffer::<T>::allocate(&self.inner, len, BindingType::Storage)?;
        buffer.zero()?;
        Ok(buffer)
    }

    /// Allocates a storage buffer initialised from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::vulkan::Error::AllocationTooLarge`] if data size overflows or an error if allocation
    /// fails.
    pub fn storage_from<T: ShaderType + Send + Sync + 'static>(
        &self,
        data: &[T],
    ) -> Result<Buffer<T>> {
        let buffer = Buffer::allocate(&self.inner, data.len(), BindingType::Storage)?;
        buffer.write(data)?;
        Ok(buffer)
    }

    /// Allocates a storage buffer of `len` elements and initialises it from raw `bytes`.
    ///
    /// Does not require `bytes` to be aligned to `align_of::<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::vulkan::Error::AllocationTooLarge`] if size overflows, [`crate::vulkan::Error::OutOfBounds`] if `bytes`
    /// length exceeds `len * size_of::<T>`, or an error if allocation fails.
    pub fn storage_from_bytes<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
        bytes: &[u8],
    ) -> Result<Buffer<T>> {
        let buffer = Buffer::allocate(&self.inner, len, BindingType::Storage)?;
        buffer.write_bytes(bytes)?;
        Ok(buffer)
    }

    /// Allocates a uniform buffer initialised from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::vulkan::Error::AllocationTooLarge`] if data size overflows or an error if allocation
    /// fails.
    pub fn uniform_from<T: ShaderType + Send + Sync + 'static>(
        &self,
        data: &[T],
    ) -> Result<Buffer<T>> {
        let buffer = Buffer::allocate(&self.inner, data.len(), BindingType::Uniform)?;
        buffer.write(data)?;
        Ok(buffer)
    }

    /// Allocates an uninitialised storage buffer with an explicit [`crate::device::MemoryPriority`] hint (`L180.D`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::vulkan::Error::AllocationTooLarge`] on size overflow or an error if allocation fails.
    pub fn storage_uninit_with_priority<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
        priority: crate::device::MemoryPriority,
    ) -> Result<Buffer<T>> {
        Buffer::<T>::allocate_with_priority(&self.inner, len, BindingType::Storage, priority)
    }
}

impl<T: ShaderType + Send + Sync + 'static> Buffer<T> {
    /// Returns `true` when staged uploads to this buffer execute on a secondary transfer queue
    /// independent of the primary compute queue, allowing `UploadTimelineGate` overlap on unmapped
    /// discrete `DEVICE_LOCAL` arenas without single-queue wait-before-signal deadlocks (`L180.D`).
    #[must_use]
    pub fn supports_independent_transfer(&self) -> bool {
        self.ctx.transfer_queue.is_some()
    }
}

impl Buffer<u8> {
    /// Uploads `data` at byte `offset` using the independent transfer path (no wait on a
    /// potentially timeline-gated primary compute submission) while still signaling the transfer
    /// timeline semaphore and per-slot staging fence (`L180.D`).
    ///
    /// Intended for background streaming `SlotPool` uploads into disjoint evicted slots.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] on range overflow or [`DeviceError::Backend`] on transfer error.
    pub fn write_bytes_independent(
        &self,
        offset: u64,
        data: &[u8],
    ) -> core::result::Result<(), DeviceError> {
        let written = self.write_bytes_vectored_independent(offset, &[data])?;
        if written != data.len() {
            return Err(DeviceError::Backend {
                message: format!("short independent write: {written} != {}", data.len()),
            });
        }
        Ok(())
    }

    /// Uploads contiguous `slices` at byte `offset` using the independent transfer path (`L180.D`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] on range overflow or [`DeviceError::Backend`] on transfer error.
    pub fn write_bytes_vectored_independent(
        &self,
        offset: u64,
        slices: &[&[u8]],
    ) -> core::result::Result<usize, DeviceError> {
        let total_len: usize = slices.iter().map(|s| s.len()).sum();
        if total_len == 0 {
            return Ok(0);
        }
        let oob = |size| DeviceError::OutOfBounds {
            offset,
            size,
            buffer_size: self.size_bytes,
        };
        let data_len = u64::try_from(total_len).map_err(|_unused| oob(u64::MAX))?;
        if offset
            .checked_add(data_len)
            .is_none_or(|end| end > self.size_bytes)
        {
            return Err(oob(data_len));
        }
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } if mapped_ptr.is_null() => {
                super::staging::staged_write_vectored_independent(
                    &self.ctx,
                    self.handle,
                    self.offset + offset,
                    slices,
                )
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })
            }
            _ => DeviceBuffer::write_bytes_vectored(self, offset, slices),
        }
    }

    /// Invokes `writer` directly on a 4096-byte page-aligned mapped staging slot (or directly on
    /// mapped memory when host-visible) and transfers `byte_len` bytes to `offset` via the
    /// independent transfer path with zero steady-state host heap allocations (`L180.D`).
    ///
    /// # Errors
    ///
    /// Returns `Err(from_device(DeviceError))` on bounds/Vulkan failure or forwards `writer`'s `Err(E)`.
    pub fn write_bytes_with_independent<E>(
        &self,
        offset: u64,
        byte_len: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> core::result::Result<(), E>,
        from_device: impl FnOnce(DeviceError) -> E,
    ) -> core::result::Result<(), E> {
        let oob = |size| DeviceError::OutOfBounds {
            offset,
            size,
            buffer_size: self.size_bytes,
        };
        let Ok(len_u64) = u64::try_from(byte_len) else {
            return Err(from_device(oob(u64::MAX)));
        };
        if offset
            .checked_add(len_u64)
            .is_none_or(|end| end > self.size_bytes)
        {
            return Err(from_device(oob(len_u64)));
        }
        if byte_len == 0 {
            return writer(&mut []);
        }
        if let Some(ptr) = DeviceBuffer::host_ptr(self, offset) {
            // SAFETY: `[offset, offset + len_u64)` is within bounds and `ptr` is non-null mapped memory.
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr, byte_len) };
            writer(slice)?;
            return DeviceBuffer::flush_mapped_range(self, offset, len_u64).map_err(from_device);
        }
        super::staging::staged_write_with_independent(
            &self.ctx,
            self.handle,
            self.offset + offset,
            byte_len,
            writer,
        )
        .map_err(|err| match err {
            super::staging::WriteWithError::Callback(cb_err) => cb_err,
            super::staging::WriteWithError::Vulkan(vk_err) => from_device(DeviceError::Backend {
                message: vk_err.to_string(),
            }),
        })
    }
}

/// Threshold (`64 KiB`) above which discrete GPUs without full `ReBAR` place `Storage` buffers in
/// pure `DEVICE_LOCAL` VRAM (`Heap 0`) and transfer host writes/reads via [`super::staging`],
/// keeping small control, mailbox, router, and uniform buffers persistently mapped in the `PCIe` BAR.
pub(crate) const STAGED_DEVICE_LOCAL_MIN_BYTES: u64 = 65_536;

pub(crate) fn prefers_staged_device_local_storage(
    ctx: &crate::vulkan::context::Inner,
    alloc_bytes: u64,
    binding_type: BindingType,
) -> bool {
    if ctx.info.kind != crate::vulkan::DeviceKind::Discrete
        || !matches!(
            binding_type,
            BindingType::Storage | BindingType::StorageReadOnly
        )
        || alloc_bytes <= STAGED_DEVICE_LOCAL_MIN_BYTES
    {
        return false;
    }
    let Ok(type_count) = usize::try_from(ctx.memory_properties.memory_type_count) else {
        return false;
    };
    let Ok(heap_count) = usize::try_from(ctx.memory_properties.memory_heap_count) else {
        return false;
    };
    let Some(heaps) = ctx.memory_properties.memory_heaps.get(..heap_count) else {
        return false;
    };
    let mut max_pure_device_heap = 0u64;
    let mut max_bar_device_heap = 0u64;
    for ty in ctx.memory_properties.memory_types.iter().take(type_count) {
        if !ty
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            continue;
        }
        let Some(heap) = heaps.get(ty.heap_index as usize) else {
            continue;
        };
        if ty
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            max_bar_device_heap = max_bar_device_heap.max(heap.size);
        } else {
            max_pure_device_heap = max_pure_device_heap.max(heap.size);
        }
    }
    max_pure_device_heap > max_bar_device_heap
}

pub(crate) fn can_fit_pure_device_local_with_reserve(
    ctx: &crate::vulkan::context::Inner,
    alloc_bytes: u64,
) -> bool {
    let reserve = ctx
        .pure_vram_reserve_bytes
        .load(std::sync::atomic::Ordering::Relaxed);
    if reserve == 0 || !ctx.has_memory_budget {
        return true;
    }
    let Ok(type_count) = usize::try_from(ctx.memory_properties.memory_type_count) else {
        return true;
    };
    let Ok(heap_count) = usize::try_from(ctx.memory_properties.memory_heap_count) else {
        return true;
    };
    let mut pure_heap_mask = 0u32;
    for ty in ctx.memory_properties.memory_types.iter().take(type_count) {
        if ty
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            && let Some(bit) = 1u32.checked_shl(ty.heap_index)
        {
            pure_heap_mask |= bit;
        }
    }
    if pure_heap_mask == 0 {
        return true;
    }
    let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
    // SAFETY: `ctx.physical_device` belongs to `ctx.instance`.
    unsafe {
        ctx.instance
            .get_physical_device_memory_properties2(ctx.physical_device, &mut props2);
    }
    let mut pure_avail = 0u64;
    for heap_idx in 0..heap_count {
        let Ok(shift) = u32::try_from(heap_idx) else {
            break;
        };
        if 1u32
            .checked_shl(shift)
            .is_some_and(|b| pure_heap_mask & b != 0)
            && let (Some(&budget), Some(&usage)) = (
                budget_props.heap_budget.get(heap_idx),
                budget_props.heap_usage.get(heap_idx),
            )
        {
            pure_avail = pure_avail.saturating_add(budget.saturating_sub(usage));
        }
    }
    pure_avail >= alloc_bytes.saturating_add(reserve)
}

pub(crate) fn find_non_device_local_host_memory_type(
    properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let Ok(count) = usize::try_from(properties.memory_type_count) else {
        tracing::warn!(
            memory_type_count = properties.memory_type_count,
            "memory_type_count exceeds usize"
        );
        return None;
    };
    properties
        .memory_types
        .iter()
        .take(count)
        .zip(0u32..)
        .filter(|&(ty, index)| {
            let selected = 1u32
                .checked_shl(index)
                .is_some_and(|bit| type_bits & bit != 0);
            selected && ty.property_flags.contains(required)
        })
        .max_by_key(|&(ty, index)| {
            let not_device_local = !ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let host_coherent = ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let host_cached = ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_CACHED);
            (
                not_device_local,
                host_coherent,
                host_cached,
                std::cmp::Reverse(index),
            )
        })
        .map(|(_, index)| index)
}

pub(crate) fn find_pure_device_local_memory_type(
    properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    let Ok(count) = usize::try_from(properties.memory_type_count) else {
        tracing::warn!(
            memory_type_count = properties.memory_type_count,
            "memory_type_count exceeds usize"
        );
        return None;
    };
    properties
        .memory_types
        .iter()
        .take(count)
        .zip(0u32..)
        .filter(|&(ty, index)| {
            let selected = 1u32
                .checked_shl(index)
                .is_some_and(|bit| type_bits & bit != 0);
            selected
                && ty
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .max_by_key(|&(ty, index)| {
            let not_host_visible = !ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
            (not_host_visible, std::cmp::Reverse(index))
        })
        .map(|(_, index)| index)
}

pub(crate) fn find_memory_type_for_device(
    properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
    is_discrete: bool,
) -> Option<u32> {
    if !is_discrete {
        return find_memory_type(properties, type_bits, required);
    }
    let Ok(count) = usize::try_from(properties.memory_type_count) else {
        tracing::warn!(
            memory_type_count = properties.memory_type_count,
            "memory_type_count exceeds usize"
        );
        return None;
    };
    properties
        .memory_types
        .iter()
        .take(count)
        .zip(0u32..)
        .filter(|&(ty, index)| {
            let selected = 1u32
                .checked_shl(index)
                .is_some_and(|bit| type_bits & bit != 0);
            selected && ty.property_flags.contains(required)
        })
        .max_by_key(|&(ty, index)| {
            let device_local = ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let host_coherent = ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let host_cached = ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_CACHED);
            (
                device_local,
                host_coherent,
                host_cached,
                std::cmp::Reverse(index),
            )
        })
        .map(|(_, index)| index)
}

pub(crate) fn find_memory_type(
    properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let count = match usize::try_from(properties.memory_type_count) {
        Ok(count) => count,
        Err(err) => {
            tracing::debug!("memory_type_count overflowed usize: {err}");
            return None;
        }
    };
    properties
        .memory_types
        .iter()
        .take(count)
        .zip(0u32..)
        .filter(|&(ty, index)| {
            let selected = 1u32
                .checked_shl(index)
                .is_some_and(|bit| type_bits & bit != 0);
            selected && ty.property_flags.contains(required)
        })
        .max_by_key(|&(ty, index)| {
            let host_cached = ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_CACHED);
            let host_coherent = ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let device_local = ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
            (
                host_cached,
                host_coherent,
                device_local,
                std::cmp::Reverse(index),
            )
        })
        .map(|(_, index)| index)
}

impl<T: ShaderType + Send + Sync + 'static> DeviceBuffer for Buffer<T> {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        BufferHandle(vk::Handle::as_raw(self.handle))
    }

    fn raw_device_memory(&self) -> Option<u64> {
        Some(vk::Handle::as_raw(self.raw_memory()))
    }

    fn suballocation_offset_bytes(&self) -> u64 {
        self.offset
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> core::result::Result<(), DeviceError> {
        let written = self.write_bytes_vectored(offset, &[data])?;
        if written != data.len() {
            return Err(DeviceError::Backend {
                message: format!("short write: {written} != {}", data.len()),
            });
        }
        Ok(())
    }

    fn write_bytes_vectored(
        &self,
        offset: u64,
        slices: &[&[u8]],
    ) -> core::result::Result<usize, DeviceError> {
        let total_len: usize = slices.iter().map(|s| s.len()).sum();
        if total_len == 0 {
            return Ok(0);
        }
        let oob = |size| DeviceError::OutOfBounds {
            offset,
            size,
            buffer_size: self.size_bytes,
        };
        let data_len = u64::try_from(total_len).map_err(|_unused| oob(u64::MAX))?;
        if offset
            .checked_add(data_len)
            .is_none_or(|end| end > self.size_bytes)
        {
            return Err(oob(data_len));
        }
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if mapped_ptr.is_null() {
                    return super::staging::staged_write_vectored(
                        &self.ctx,
                        self.handle,
                        self.offset + offset,
                        slices,
                    )
                    .map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    });
                }
                let mut cur_offset =
                    usize::try_from(self.offset + offset).map_err(|_unused| oob(data_len))?;
                for &slice in slices {
                    if !slice.is_empty() {
                        // SAFETY: `[cur_offset, cur_offset + slice.len)` is within mapped allocation bounds checked above.
                        let dst = unsafe { mapped_ptr.add(cur_offset) };
                        // SAFETY: `dst` is valid for `slice.len` bytes and does not overlap with `slice`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(slice.as_ptr(), dst, slice.len());
                        }
                        cur_offset = cur_offset.saturating_add(slice.len());
                    }
                }
                self.flush_standalone_range(self.offset + offset, data_len)
                    .map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
                Ok(total_len)
            }
            BufferStorage::Suballocated { heap } => heap
                .write_bytes_vectored(self.offset + offset, slices)
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                }),
        }
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> core::result::Result<(), DeviceError> {
        if out.is_empty() {
            return Ok(());
        }
        let oob = |size| DeviceError::OutOfBounds {
            offset,
            size,
            buffer_size: self.size_bytes,
        };
        let out_len = u64::try_from(out.len()).map_err(|_unused| oob(u64::MAX))?;
        if offset
            .checked_add(out_len)
            .is_none_or(|end| end > self.size_bytes)
        {
            return Err(oob(out_len));
        }
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if mapped_ptr.is_null() {
                    return super::staging::staged_read_into(
                        &self.ctx,
                        self.handle,
                        self.offset + offset,
                        out,
                    )
                    .map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    });
                }
                let off_usize =
                    usize::try_from(self.offset + offset).map_err(|_unused| oob(out_len))?;
                self.invalidate_standalone_range(self.offset + offset, out_len)
                    .map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
                // SAFETY: `off_usize` is within the mapped allocation bounds checked above.
                let src = unsafe { mapped_ptr.add(off_usize) };
                // SAFETY: ptr is valid for out.len bytes and bounds were checked above.
                unsafe {
                    std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len());
                }
            }
            BufferStorage::Suballocated { heap } => {
                heap.read_bytes(self.offset + offset, out)
                    .map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
            }
        }
        Ok(())
    }

    fn host_ptr(&self, offset: u64) -> Option<*mut u8> {
        if offset >= self.size_bytes {
            return None;
        }
        let total_offset = self.offset.checked_add(offset)?;
        let base_ptr = match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => *mapped_ptr,
            BufferStorage::Suballocated { heap } => heap.mapped_ptr,
        };
        if base_ptr.is_null() {
            return None;
        }
        let off_usize = match usize::try_from(total_offset) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!("host_ptr total_offset overflowed usize: {err}");
                return None;
            }
        };
        // SAFETY: `base_ptr` is non-null and `total_offset` is within bounds.
        Some(unsafe { base_ptr.add(off_usize) })
    }

    fn flush_mapped_range(&self, offset: u64, size: u64) -> core::result::Result<(), DeviceError> {
        if size == 0 {
            return Ok(());
        }
        match &self.storage {
            BufferStorage::Standalone { .. } => self
                .flush_standalone_range(self.offset + offset, size)
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                }),
            BufferStorage::Suballocated { heap } => heap
                .flush_range(self.offset + offset, size)
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                }),
        }
    }

    fn invalidate_mapped_range(
        &self,
        offset: u64,
        size: u64,
    ) -> core::result::Result<(), DeviceError> {
        if size == 0 {
            return Ok(());
        }
        match &self.storage {
            BufferStorage::Standalone { .. } => self
                .invalidate_standalone_range(self.offset + offset, size)
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                }),
            BufferStorage::Suballocated { heap } => heap
                .invalidate_range(self.offset + offset, size)
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                }),
        }
    }
}

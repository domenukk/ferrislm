//! Internal shared backing state, memory mapping, and non-coherent flushing for [`super::Heap`].

use std::sync::{Arc, Mutex};

use ash::vk;

use super::MemoryPolicy;
use crate::vulkan::{Error, Result, context::Inner};

/// Internal shared state of a [`Heap`].
pub(crate) struct HeapInner {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) capacity: u64,
    /// Real device memory backing this heap, in bytes (may exceed `capacity` due to alignment).
    pub(crate) device_allocation_bytes: u64,
    pub(crate) policy: MemoryPolicy,
    pub(crate) is_host_coherent: bool,
    pub(crate) non_coherent_atom_size: u64,
    pub(crate) mapped_ptr: *mut u8,
    pub(crate) offset: Mutex<u64>,
    pub(crate) priority: Option<f32>,
    pub(crate) memory_priority: Option<crate::device::MemoryPriority>,
}

// SAFETY: `mapped_ptr` points to mapped GPU memory valid for the lifetime of `HeapInner`.
// Host reads and writes to mapped regions are coordinated by Rust lifetimes or Mutex.
unsafe impl Send for HeapInner {}
// SAFETY: Concurrent reads/writes across disjoint suballocations or guarded by Mutex are safe.
unsafe impl Sync for HeapInner {}

impl std::fmt::Debug for HeapInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeapInner")
            .field("capacity", &self.capacity)
            .field("policy", &self.policy)
            .field("is_host_coherent", &self.is_host_coherent)
            .finish_non_exhaustive()
    }
}

impl Drop for HeapInner {
    fn drop(&mut self) {
        crate::vulkan::command::descriptor_cache::notify_vk_buffer_destroyed(
            self.ctx.device.handle(),
            self.buffer,
        );
        if !self.mapped_ptr.is_null() {
            // SAFETY: Memory was mapped and mapped_ptr is non-null.
            unsafe {
                self.ctx.device.unmap_memory(self.memory);
            }
        }
        // SAFETY: Buffer handle is valid and destroyed before its backing memory.
        unsafe {
            self.ctx.device.destroy_buffer(self.buffer, None);
        }
        // SAFETY: Memory is freed after buffer destruction.
        unsafe {
            self.ctx.device.free_memory(self.memory, None);
        }
        self.ctx.record_device_free(self.device_allocation_bytes);
    }
}

impl HeapInner {
    pub(crate) fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<()> {
        if self.mapped_ptr.is_null() {
            return Err(Error::NotHostVisible);
        }
        let cap_usize = usize::try_from(self.capacity).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: data.len(),
            len: usize::MAX,
        })?;
        let offset_usize = usize::try_from(offset).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: data.len(),
            len: cap_usize,
        })?;
        let data_len_u64 = u64::try_from(data.len()).map_err(|_err| Error::OutOfBounds {
            offset: offset_usize,
            requested: data.len(),
            len: cap_usize,
        })?;
        let end = offset.checked_add(data_len_u64).ok_or(Error::OutOfBounds {
            offset: offset_usize,
            requested: data.len(),
            len: cap_usize,
        })?;
        if end > self.capacity {
            return Err(Error::OutOfBounds {
                offset: offset_usize,
                requested: data.len(),
                len: cap_usize,
            });
        }
        // SAFETY: Pointer offset is within [0, capacity).
        let dst = unsafe { self.mapped_ptr.add(offset_usize) };
        // SAFETY: dst is valid for data.len bytes and data has valid length.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
        if !self.is_host_coherent {
            self.flush_range(offset, data.len() as u64)?;
        }
        Ok(())
    }

    /// Write multiple contiguous byte slices starting at `offset` and issue a single
    /// `flush_range` (`vkFlushMappedMemoryRanges`) across the combined span on non-coherent heaps.
    ///
    /// # Errors
    /// Returns [`Error::NotHostVisible`] if the heap is not mapped, [`Error::OutOfBounds`] if the
    /// combined write exceeds capacity, or [`Error::Vulkan`] if the cache flush fails.
    pub(crate) fn write_bytes_vectored(&self, offset: u64, slices: &[&[u8]]) -> Result<usize> {
        if self.mapped_ptr.is_null() {
            return Err(Error::NotHostVisible);
        }
        let total_len: usize = slices
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
            .ok_or(Error::AllocationTooLarge {
                elements: usize::MAX,
                element_size: 1,
            })?;
        if total_len == 0 {
            return Ok(0);
        }
        let cap_usize = usize::try_from(self.capacity).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: total_len,
            len: usize::MAX,
        })?;
        let offset_usize = usize::try_from(offset).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: total_len,
            len: cap_usize,
        })?;
        let total_len_u64 = u64::try_from(total_len).map_err(|_err| Error::OutOfBounds {
            offset: offset_usize,
            requested: total_len,
            len: cap_usize,
        })?;
        let end = offset
            .checked_add(total_len_u64)
            .ok_or(Error::OutOfBounds {
                offset: offset_usize,
                requested: total_len,
                len: cap_usize,
            })?;
        if end > self.capacity {
            return Err(Error::OutOfBounds {
                offset: offset_usize,
                requested: total_len,
                len: cap_usize,
            });
        }

        let mut cur_offset = offset_usize;
        for slice in slices {
            if !slice.is_empty() {
                // SAFETY: [offset_usize, offset_usize + total_len) was bounds-checked against self.capacity.
                let dst = unsafe { self.mapped_ptr.add(cur_offset) };
                // SAFETY: dst is valid for slice.len bytes and does not overlap with slice.
                unsafe {
                    std::ptr::copy_nonoverlapping(slice.as_ptr(), dst, slice.len());
                }
                cur_offset += slice.len();
            }
        }

        if !self.is_host_coherent {
            self.flush_range(offset, total_len_u64)?;
        }
        Ok(total_len)
    }

    pub(crate) fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        if self.mapped_ptr.is_null() {
            return Err(Error::NotHostVisible);
        }
        let cap_usize = usize::try_from(self.capacity).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: out.len(),
            len: usize::MAX,
        })?;
        let offset_usize = usize::try_from(offset).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: out.len(),
            len: cap_usize,
        })?;
        let out_len_u64 = u64::try_from(out.len()).map_err(|_err| Error::OutOfBounds {
            offset: offset_usize,
            requested: out.len(),
            len: cap_usize,
        })?;
        let end = offset.checked_add(out_len_u64).ok_or(Error::OutOfBounds {
            offset: offset_usize,
            requested: out.len(),
            len: cap_usize,
        })?;
        if end > self.capacity {
            return Err(Error::OutOfBounds {
                offset: offset_usize,
                requested: out.len(),
                len: cap_usize,
            });
        }
        if !self.is_host_coherent {
            self.invalidate_range(offset, out.len() as u64)?;
        }
        // SAFETY: Pointer offset is within [0, capacity).
        let src = unsafe { self.mapped_ptr.add(offset_usize) };
        // SAFETY: src is valid for out.len bytes and out has valid length.
        unsafe {
            std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    pub(crate) fn zero_bytes(&self, offset: u64, size: u64) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        if self.mapped_ptr.is_null() {
            let end = offset.checked_add(size).ok_or(Error::OutOfBounds {
                offset: usize::MAX,
                requested: usize::MAX,
                len: usize::MAX,
            })?;
            if end > self.capacity {
                return Err(Error::OutOfBounds {
                    offset: saturating_u64_to_usize(offset),
                    requested: saturating_u64_to_usize(size),
                    len: saturating_u64_to_usize(self.capacity),
                });
            }
            return crate::vulkan::buffer::staging::staged_zero_range(
                &self.ctx,
                self.buffer,
                offset,
                size,
            );
        }
        let cap_usize = usize::try_from(self.capacity).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: usize::MAX,
            len: usize::MAX,
        })?;
        let size_usize = usize::try_from(size).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: usize::MAX,
            len: cap_usize,
        })?;
        let offset_usize = usize::try_from(offset).map_err(|_err| Error::OutOfBounds {
            offset: usize::MAX,
            requested: size_usize,
            len: cap_usize,
        })?;
        let end = offset.checked_add(size).ok_or(Error::OutOfBounds {
            offset: offset_usize,
            requested: size_usize,
            len: cap_usize,
        })?;
        if end > self.capacity {
            return Err(Error::OutOfBounds {
                offset: offset_usize,
                requested: size_usize,
                len: cap_usize,
            });
        }
        // SAFETY: Pointer offset is within [0, capacity).
        let dst = unsafe { self.mapped_ptr.add(offset_usize) };
        // SAFETY: dst is valid for size_usize bytes.
        unsafe {
            std::ptr::write_bytes(dst, 0, size_usize);
        }
        if !self.is_host_coherent {
            self.flush_range(offset, size)?;
        }
        Ok(())
    }

    pub(crate) fn flush_range(&self, offset: u64, size: u64) -> Result<()> {
        if self.mapped_ptr.is_null() {
            return Err(Error::NotHostVisible);
        }
        if self.is_host_coherent || size == 0 {
            return Ok(());
        }
        let Some((aligned_offset, aligned_size)) = crate::vulkan::buffer::non_coherent_mapped_range(
            offset,
            size,
            self.non_coherent_atom_size,
            self.device_allocation_bytes,
        ) else {
            return Ok(());
        };

        let range = vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(aligned_offset)
            .size(aligned_size);

        // SAFETY: Range is valid and belongs to this device memory.
        unsafe { self.ctx.device.flush_mapped_memory_ranges(&[range])? };
        Ok(())
    }

    pub(crate) fn invalidate_range(&self, offset: u64, size: u64) -> Result<()> {
        if self.mapped_ptr.is_null() {
            return Err(Error::NotHostVisible);
        }
        if self.is_host_coherent || size == 0 {
            return Ok(());
        }
        let Some((aligned_offset, aligned_size)) = crate::vulkan::buffer::non_coherent_mapped_range(
            offset,
            size,
            self.non_coherent_atom_size,
            self.device_allocation_bytes,
        ) else {
            return Ok(());
        };

        let range = vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(aligned_offset)
            .size(aligned_size);

        // SAFETY: Range is valid and belongs to this device memory.
        unsafe { self.ctx.device.invalidate_mapped_memory_ranges(&[range])? };
        Ok(())
    }
}

fn saturating_u64_to_usize(value: u64) -> usize {
    match usize::try_from(value).as_ref() {
        Ok(&converted) => converted,
        Err(_overflow) => usize::MAX,
    }
}

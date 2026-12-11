//! Non-coherent mapped memory range alignment and cache synchronization helpers.

use ash::vk;

use super::{Buffer, BufferStorage};
use crate::vulkan::{Result, layout::ShaderType};

/// Computes the spec-compliant `(offset, size)` for a `VkMappedMemoryRange` flush/invalidate.
///
/// Per Vulkan 1.3 §10.2.1 (`VUID-VkMappedMemoryRange-offset-00687`, `size-01389`, `size-01390`):
/// - `offset` is rounded **down** to a multiple of `nonCoherentAtomSize`.
/// - `size` is rounded **up** to a multiple of `nonCoherentAtomSize`, **or** set to
///   [`vk::WHOLE_SIZE`] whenever the rounded end reaches or exceeds `allocation_bytes` (so a
///   non-multiple-sized `VkDeviceMemory` tail is always legal and integer overflow is impossible).
///
/// Returns `None` when `size == 0`, `allocation_bytes == 0`, or `offset >= allocation_bytes`.
#[must_use]
pub(crate) fn non_coherent_mapped_range(
    offset: u64,
    size: u64,
    atom_raw: u64,
    allocation_bytes: u64,
) -> Option<(u64, u64)> {
    if size == 0 || allocation_bytes == 0 || offset >= allocation_bytes {
        return None;
    }
    let atom = atom_raw.max(1);
    let aligned_offset = offset.div_euclid(atom).saturating_mul(atom);
    if aligned_offset >= allocation_bytes {
        return None;
    }
    let clamped_end = offset.saturating_add(size).min(allocation_bytes);
    let aligned_end = clamped_end.div_ceil(atom).checked_mul(atom);
    let aligned_size = match aligned_end {
        Some(end) if end < allocation_bytes => end.saturating_sub(aligned_offset),
        _ => vk::WHOLE_SIZE,
    };
    Some((aligned_offset, aligned_size))
}

impl<T: ShaderType + Send + Sync + 'static> Buffer<T> {
    pub(crate) fn flush_standalone_range(&self, offset: u64, size: u64) -> Result<()> {
        if let BufferStorage::Standalone {
            memory,
            mapped_ptr,
            is_host_coherent,
            non_coherent_atom_size,
        } = self.storage
        {
            if mapped_ptr.is_null() || is_host_coherent {
                return Ok(());
            }
            let Some((aligned_offset, aligned_size)) = non_coherent_mapped_range(
                offset,
                size,
                non_coherent_atom_size,
                self.device_allocation_bytes,
            ) else {
                return Ok(());
            };
            let range = vk::MappedMemoryRange::default()
                .memory(memory)
                .offset(aligned_offset)
                .size(aligned_size);

            // SAFETY: Range is valid and belongs to this device memory.
            unsafe { self.ctx.device.flush_mapped_memory_ranges(&[range])? };
        }
        Ok(())
    }

    pub(crate) fn invalidate_standalone_range(&self, offset: u64, size: u64) -> Result<()> {
        if let BufferStorage::Standalone {
            memory,
            mapped_ptr,
            is_host_coherent,
            non_coherent_atom_size,
        } = self.storage
        {
            if mapped_ptr.is_null() || is_host_coherent {
                return Ok(());
            }
            let Some((aligned_offset, aligned_size)) = non_coherent_mapped_range(
                offset,
                size,
                non_coherent_atom_size,
                self.device_allocation_bytes,
            ) else {
                return Ok(());
            };
            let range = vk::MappedMemoryRange::default()
                .memory(memory)
                .offset(aligned_offset)
                .size(aligned_size);

            // SAFETY: Range is valid and belongs to this device memory.
            unsafe { self.ctx.device.invalidate_mapped_memory_ranges(&[range])? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::non_coherent_mapped_range;

    #[test]
    fn non_coherent_mapped_range_aligns_and_clamps_to_whole_size() {
        // Interior aligned slice smaller than allocation.
        assert_eq!(non_coherent_mapped_range(10, 20, 64, 1024), Some((0, 64)));
        assert_eq!(non_coherent_mapped_range(70, 80, 64, 1024), Some((64, 128)));
        // Reaching or crossing a non-multiple allocation tail uses vk::WHOLE_SIZE.
        assert_eq!(
            non_coherent_mapped_range(980, 20, 64, 1000),
            Some((960, vk::WHOLE_SIZE))
        );
        // Exact full allocation tail uses vk::WHOLE_SIZE.
        assert_eq!(
            non_coherent_mapped_range(0, 1024, 64, 1024),
            Some((0, vk::WHOLE_SIZE))
        );
        // Zero size / atom == 0 / out-of-range / overflow safety.
        assert_eq!(non_coherent_mapped_range(0, 0, 64, 1024), None);
        assert_eq!(non_coherent_mapped_range(1024, 16, 64, 1024), None);
        assert_eq!(non_coherent_mapped_range(0, 16, 0, 1024), Some((0, 16)));
        assert_eq!(
            non_coherent_mapped_range(u64::MAX - 4, 100, 64, u64::MAX),
            Some(((u64::MAX - 4).div_euclid(64) * 64, vk::WHOLE_SIZE))
        );
    }
}

//! Suballocated memory heaps and arenas.

use std::{
    marker::PhantomData,
    sync::{Arc, Mutex},
};

use ash::vk;

use crate::{
    buffer::{BufferDesc, BufferHandle, DeviceBuffer},
    error::DeviceError,
    typed::BufferAllocator,
    vulkan::{
        BindingType, Buffer, BufferSlice, Context, Error, Result,
        buffer::{BufferStorage, resolve_range},
        context::Inner,
        layout::ShaderType,
    },
};

/// Message prefix reported when a host write into a heap's backing allocation fails.
const ERR_HEAP_WRITE: &str = "Vulkan heap write failed";
/// Message prefix reported when a host read from a heap's backing allocation fails.
const ERR_HEAP_READ: &str = "Vulkan heap read failed";

const MEMORY_POLICY_DEVICE_STR: &str = "Device";
const MEMORY_POLICY_UPLOAD_STR: &str = "Upload";
const MEMORY_POLICY_READBACK_STR: &str = "Readback";
const MEMORY_POLICY_UNIFIED_STR: &str = "UnifiedDeviceLocal";

/// Placement and host-accessibility policy for memory allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryPolicy {
    /// Device-local memory (e.g. VRAM on discrete GPUs), fastest for GPU compute.
    /// Typically not host-visible on discrete GPUs.
    Device,
    /// Host-visible staging memory intended for streaming data from CPU to GPU.
    /// Persistently mapped.
    Upload,
    /// Host-visible, host-cached memory intended for reading data back from GPU to CPU.
    /// Persistently mapped.
    Readback,
    /// Unified device-local and host-visible memory.
    /// This is the fast path on Apple Silicon, Android, and discrete GPUs with ReBAR/SAM.
    UnifiedDeviceLocal,
}

impl MemoryPolicy {
    /// Returns the static identifier string for this policy with zero heap allocation (`L180.D`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Device => MEMORY_POLICY_DEVICE_STR,
            Self::Upload => MEMORY_POLICY_UPLOAD_STR,
            Self::Readback => MEMORY_POLICY_READBACK_STR,
            Self::UnifiedDeviceLocal => MEMORY_POLICY_UNIFIED_STR,
        }
    }

    /// Returns `true` when this policy prefers host-visible persistent mapping (`L180.D`).
    #[must_use]
    pub const fn prefers_host_mapping(self) -> bool {
        !matches!(self, Self::Device)
    }

    /// Selects the best Vulkan memory type index for this policy.
    pub(crate) fn select_memory_type(
        self,
        properties: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
    ) -> Option<(u32, bool)> {
        let Ok(count) = usize::try_from(properties.memory_type_count) else {
            return None;
        };
        let types = properties.memory_types.iter().take(count).zip(0u32..);

        let candidate_types: Vec<(vk::MemoryPropertyFlags, u32)> = types
            .filter(|&(_ty, idx)| {
                let Some(mask) = 1u32.checked_shl(idx) else {
                    return false;
                };
                type_bits & mask != 0
            })
            .map(|(ty, idx)| (ty.property_flags, idx))
            .collect();

        match self {
            Self::Device => {
                // Prefer DEVICE_LOCAL, and HOST_CACHED on unified-memory SoCs so SLC caching is enabled.
                candidate_types
                    .iter()
                    .max_by_key(|&(flags, idx)| {
                        let dev = flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
                        let cached = flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
                        (dev, cached, std::cmp::Reverse(*idx))
                    })
                    .map(|&(flags, idx)| {
                        (idx, flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT))
                    })
            }
            Self::Upload => {
                // Must be HOST_VISIBLE. Prefer HOST_COHERENT, DEVICE_LOCAL (ReBAR), and HOST_CACHED if
                // available.
                candidate_types
                    .iter()
                    .filter(|(flags, _)| flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
                    .max_by_key(|&(flags, idx)| {
                        let coherent = flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
                        let dev = flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
                        let cached = flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
                        (coherent, dev, cached, std::cmp::Reverse(*idx))
                    })
                    .map(|&(flags, idx)| {
                        (idx, flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT))
                    })
            }
            Self::Readback => {
                // Must be HOST_VISIBLE. Prefer HOST_CACHED, then HOST_COHERENT.
                candidate_types
                    .iter()
                    .filter(|(flags, _)| flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
                    .max_by_key(|&(flags, idx)| {
                        let cached = flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
                        let coherent = flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
                        (cached, coherent, std::cmp::Reverse(*idx))
                    })
                    .map(|&(flags, idx)| {
                        (idx, flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT))
                    })
            }
            Self::UnifiedDeviceLocal => {
                // Prefer DEVICE_LOCAL | HOST_VISIBLE, favoring HOST_COHERENT and HOST_CACHED on UMA.
                let unified = candidate_types
                    .iter()
                    .filter(|(flags, _)| {
                        flags.contains(
                            vk::MemoryPropertyFlags::DEVICE_LOCAL
                                | vk::MemoryPropertyFlags::HOST_VISIBLE,
                        )
                    })
                    .max_by_key(|&(flags, idx)| {
                        let coherent = flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
                        let cached = flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
                        (coherent, cached, std::cmp::Reverse(*idx))
                    });

                if let Some(&(flags, idx)) = unified {
                    Some((idx, flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)))
                } else {
                    // Fallback to Upload (host-visible).
                    Self::Upload.select_memory_type(properties, type_bits)
                }
            }
        }
    }
}

mod inner;
pub(crate) use inner::HeapInner;

/// Minimum legal `VkMemoryPriorityAllocateInfoEXT::priority` value per Vulkan specification.
pub const MEMORY_PRIORITY_MIN: f32 = 0.0;
/// Maximum legal `VkMemoryPriorityAllocateInfoEXT::priority` value per Vulkan specification.
pub const MEMORY_PRIORITY_MAX: f32 = 1.0;

/// Resolves the clamped `[0.0, 1.0]` `VK_EXT_memory_priority` hint (`L89.E.1`, `L180.D`).
///
/// Returns `None` when `VK_EXT_memory_priority` is inactive or no priority hint was supplied.
#[must_use]
pub fn resolve_memory_priority(has_memory_priority: bool, priority: Option<f32>) -> Option<f32> {
    if !has_memory_priority {
        return None;
    }
    priority.map(|raw| {
        if raw.is_finite() {
            raw.clamp(MEMORY_PRIORITY_MIN, MEMORY_PRIORITY_MAX)
        } else {
            Heap::PRIORITY_DEFAULT
        }
    })
}

/// A suballocated memory heap or arena backed by a large `VkDeviceMemory`.
///
/// Suballocation avoids the overhead of individual `vkAllocateMemory` calls, eliminates
/// driver allocation limits, and enables instant, zero-cost buffer creation.
#[derive(Debug, Clone)]
pub struct Heap {
    pub(crate) inner: Arc<HeapInner>,
}

impl Heap {
    /// High-priority allocation hint (`1.0`), recommended for latency-critical Zone 0 KV pages,
    /// trunk/spine weights, and persistent scratch (`L89.E.1`, `L180.D`).
    pub const PRIORITY_HIGH: f32 = crate::device::MEMORY_PRIORITY_HIGH;

    /// Normal-priority allocation hint (`0.5`), default for general-purpose allocations.
    pub const PRIORITY_DEFAULT: f32 = crate::device::MEMORY_PRIORITY_NORMAL;

    /// Low-priority allocation hint (`0.25`) retained for explicit float priority callers (`L89.E.1`).
    pub const PRIORITY_LOW: f32 = 0.25;

    /// Streaming `SlotPool` eviction-first priority hint (`0.1`, [`crate::device::MemoryPriority::Low`], `L180.D`).
    pub const PRIORITY_STREAMING_LOW: f32 = crate::device::MEMORY_PRIORITY_LOW;

    /// Allocates a new heap with the specified policy and capacity.
    pub(crate) fn new(ctx: &Arc<Inner>, policy: MemoryPolicy, capacity: u64) -> Result<Self> {
        Self::new_with_priority_impl(ctx, policy, capacity, None, None)
    }

    /// Allocates a new heap with the specified policy, capacity, and optional priority hint (`L89.E.1`).
    pub(crate) fn new_with_priority(
        ctx: &Arc<Inner>,
        policy: MemoryPolicy,
        capacity: u64,
        priority: Option<f32>,
    ) -> Result<Self> {
        let tier = priority.map(|p| {
            if p >= crate::device::MEMORY_PRIORITY_HIGH {
                crate::device::MemoryPriority::High
            } else if p < crate::device::MEMORY_PRIORITY_NORMAL {
                crate::device::MemoryPriority::Low
            } else {
                crate::device::MemoryPriority::Normal
            }
        });
        Self::new_with_priority_impl(ctx, policy, capacity, priority, tier)
    }

    fn new_with_priority_impl(
        ctx: &Arc<Inner>,
        policy: MemoryPolicy,
        capacity: u64,
        priority: Option<f32>,
        memory_priority: Option<crate::device::MemoryPriority>,
    ) -> Result<Self> {
        let capacity = capacity.max(1);

        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER;

        let shared_families = ctx.concurrent_queue_families();
        let mut buffer_info = vk::BufferCreateInfo::default()
            .size(capacity)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Some(families) = shared_families.as_ref() {
            buffer_info = buffer_info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }

        // SAFETY: `buffer_info` is fully initialised and valid.
        let buffer = unsafe { ctx.device.create_buffer(&buffer_info, None)? };

        let cleanup_buffer = |e: Error| {
            // SAFETY: No memory bound yet.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            e
        };

        // SAFETY: Buffer was just created.
        let requirements = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let (memory_type, is_host_coherent) = policy
            .select_memory_type(&ctx.memory_properties, requirements.memory_type_bits)
            .ok_or_else(|| cleanup_buffer(Error::NoSuitableMemoryType { size: capacity }))?;

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);

        let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default();
        let clamped_priority = resolve_memory_priority(ctx.has_memory_priority, priority);
        let hw_priority_chained = clamped_priority.is_some();
        let alloc_info = if let Some(clamped) = clamped_priority {
            priority_info = priority_info.priority(clamped);
            alloc_info.push_next(&mut priority_info)
        } else {
            alloc_info
        };

        // SAFETY: `memory_type` is valid for this device.
        let memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
            .map_err(|e| cleanup_buffer(e.into()))?;

        // SAFETY: Buffer and memory belong to this device and neither is bound yet.
        if let Err(e) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Clean up memory on bind failure.
            unsafe {
                ctx.device.free_memory(memory, None);
            }
            // SAFETY: Clean up buffer on bind failure.
            unsafe {
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(e.into());
        }

        // Persistently map host-visible memory if applicable.
        let is_host_visible = ctx
            .memory_properties
            .memory_types
            .get(memory_type as usize)
            .is_some_and(|ty| {
                ty.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            });

        let mapped_ptr = if is_host_visible {
            // SAFETY: Memory is valid and host-visible.
            let ptr = unsafe {
                ctx.device
                    .map_memory(memory, 0, requirements.size, vk::MemoryMapFlags::empty())
            };
            match ptr {
                Ok(p) => p.cast::<u8>(),
                Err(e) => {
                    // SAFETY: Clean up buffer on map failure.
                    unsafe {
                        ctx.device.destroy_buffer(buffer, None);
                    }
                    // SAFETY: Clean up memory on map failure.
                    unsafe {
                        ctx.device.free_memory(memory, None);
                    }
                    return Err(e.into());
                }
            }
        } else {
            std::ptr::null_mut()
        };

        let non_coherent_atom_size = ctx.info.non_coherent_atom_size;

        ctx.record_device_alloc(requirements.size);
        if let Some(tier) = memory_priority {
            ctx.record_priority_alloc(tier, requirements.size, hw_priority_chained);
        }

        Ok(Self {
            inner: Arc::new(HeapInner {
                ctx: Arc::clone(ctx),
                buffer,
                memory,
                capacity,
                device_allocation_bytes: requirements.size,
                policy,
                is_host_coherent,
                non_coherent_atom_size,
                mapped_ptr,
                offset: Mutex::new(0),
                priority,
                memory_priority,
            }),
        })
    }

    /// Returns the allocation priority hint applied to this heap, if any (`L89.E.1`).
    #[must_use]
    pub fn priority(&self) -> Option<f32> {
        self.inner.priority
    }

    /// The total capacity of this heap in bytes.
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.inner.capacity
    }

    /// The current allocated offset in bytes.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        *self.inner.offset.lock().unwrap_or_else(|err| {
            tracing::warn!("vulkan heap offset mutex poisoned: {err}");
            err.into_inner()
        })
    }

    /// The remaining available space in this heap in bytes.
    #[must_use]
    pub fn available_bytes(&self) -> u64 {
        self.inner.capacity.saturating_sub(self.allocated_bytes())
    }

    /// The memory policy of this heap.
    #[must_use]
    pub fn policy(&self) -> MemoryPolicy {
        self.inner.policy
    }

    /// Suballocates a storage buffer of `len` elements of type `T`.
    ///
    /// Respects the device's `minStorageBufferOffsetAlignment`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationTooLarge`] if the element count overflows or
    /// [`Error::HeapExhausted`] if this heap does not have enough remaining capacity.
    pub fn alloc<T: ShaderType + Send + Sync + 'static>(&self, len: usize) -> Result<Buffer<T>> {
        self.alloc_typed(len, BindingType::Storage)
    }

    /// Suballocates a uniform buffer of `len` elements of type `T`.
    ///
    /// Respects the device's `minUniformBufferOffsetAlignment`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationTooLarge`] if the element count overflows or
    /// [`Error::HeapExhausted`] if this heap does not have enough remaining capacity.
    pub fn alloc_uniform<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
    ) -> Result<Buffer<T>> {
        self.alloc_typed(len, BindingType::Uniform)
    }

    /// Suballocates a buffer of `len` elements of type `T` with a specific binding type.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationTooLarge`] if the element count overflows,
    /// [`Error::HeapExhausted`] if remaining capacity is exceeded, or
    /// [`Error::Poisoned`] if the internal suballocation lock was poisoned.
    pub fn alloc_typed<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
        binding_type: BindingType,
    ) -> Result<Buffer<T>> {
        let bytes_usize = len
            .checked_mul(size_of::<T>())
            .ok_or(Error::AllocationTooLarge {
                elements: len,
                element_size: size_of::<T>(),
            })?;
        let size_bytes = u64::try_from(bytes_usize).map_err(|_err| Error::AllocationTooLarge {
            elements: len,
            element_size: size_of::<T>(),
        })?;
        let alloc_bytes = size_bytes.max(1);

        let min_align = match binding_type {
            BindingType::Storage | BindingType::StorageReadOnly => {
                self.inner.ctx.info.min_storage_buffer_offset_alignment
            }
            BindingType::Uniform => self.inner.ctx.info.min_uniform_buffer_offset_alignment,
            BindingType::StorageImage2D
            | BindingType::SampledImage2D
            | BindingType::SampledImage3D
            | BindingType::Sampler => 1,
        };
        let type_align = align_of::<T>() as u64;
        let alignment = min_align.max(type_align).max(1);

        let mut offset_guard = self.inner.offset.lock().map_err(|_err| Error::Poisoned)?;
        let cur_offset = *offset_guard;
        let aligned_offset =
            cur_offset
                .checked_next_multiple_of(alignment)
                .ok_or(Error::AllocationTooLarge {
                    elements: len,
                    element_size: size_of::<T>(),
                })?;
        let new_offset =
            aligned_offset
                .checked_add(alloc_bytes)
                .ok_or(Error::AllocationTooLarge {
                    elements: len,
                    element_size: size_of::<T>(),
                })?;

        if new_offset > self.inner.capacity {
            return Err(Error::HeapExhausted {
                requested: alloc_bytes,
                available: self.inner.capacity.saturating_sub(aligned_offset),
                capacity: self.inner.capacity,
            });
        }

        *offset_guard = new_offset;
        drop(offset_guard);

        let heap_priority = self
            .inner
            .memory_priority
            .unwrap_or_else(|| self.inner.ctx.default_memory_priority());
        let buffer = Buffer {
            ctx: Arc::clone(&self.inner.ctx),
            handle: self.inner.buffer,
            storage: BufferStorage::Suballocated {
                heap: Arc::clone(&self.inner),
            },
            offset: aligned_offset,
            len,
            size_bytes,
            device_allocation_bytes: 0,
            binding_type,
            memory_priority: heap_priority,
            _marker: PhantomData,
        };
        buffer.zero()?;
        Ok(buffer)
    }

    /// Suballocates a typed storage buffer from this heap.
    ///
    /// # Errors
    /// Returns [`Error::HeapExhausted`] if remaining capacity is exceeded.
    pub fn storage<T: ShaderType + Send + Sync + 'static>(&self, len: usize) -> Result<Buffer<T>> {
        self.alloc_typed(len, BindingType::Storage)
    }

    /// Suballocates a typed uniform buffer from this heap.
    ///
    /// # Errors
    /// Returns [`Error::HeapExhausted`] if remaining capacity is exceeded.
    pub fn uniform<T: ShaderType + Send + Sync + 'static>(&self, len: usize) -> Result<Buffer<T>> {
        self.alloc_typed(len, BindingType::Uniform)
    }

    /// Resets the bump allocator back to offset 0.
    ///
    /// # Safety note
    ///
    /// The caller must ensure that previously allocated buffers from this heap are no
    /// longer in use on the GPU or will be properly synchronized.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Poisoned`] if the lock was poisoned.
    pub fn reset(&self) -> Result<()> {
        let mut offset_guard = self.inner.offset.lock().map_err(|_err| Error::Poisoned)?;
        *offset_guard = 0;
        drop(offset_guard);
        Ok(())
    }

    /// Returns `true` if this heap is host-visible and persistently mapped.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        !self.inner.mapped_ptr.is_null()
    }

    /// Returns a host slice of the persistently mapped memory, or `None` if not host-visible.
    #[must_use]
    pub fn mapped_slice(&self) -> Option<&[u8]> {
        if self.inner.mapped_ptr.is_null() {
            None
        } else {
            let Ok(len) = usize::try_from(self.inner.capacity) else {
                return None;
            };
            // SAFETY: Memory is valid, persistently mapped, and covers `self.capacity` bytes.
            Some(unsafe { std::slice::from_raw_parts(self.inner.mapped_ptr, len) })
        }
    }

    /// Returns a mutable host slice of the persistently mapped memory, or `None` if not
    /// host-visible.
    #[must_use]
    pub fn mapped_slice_mut(&mut self) -> Option<&mut [u8]> {
        if self.inner.mapped_ptr.is_null() {
            None
        } else {
            let Ok(len) = usize::try_from(self.inner.capacity) else {
                return None;
            };
            // SAFETY: Memory is valid, persistently mapped, and covers `self.capacity` bytes.
            // Exclusive access is guaranteed by `&mut self`.
            Some(unsafe { std::slice::from_raw_parts_mut(self.inner.mapped_ptr, len) })
        }
    }

    /// Returns a mutable host slice of the persistently mapped memory, or an error if not host-visible.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotHostVisible`] if the heap memory is not host-visible or mapped.
    pub fn try_mapped_mut(&mut self) -> Result<&mut [u8]> {
        self.mapped_slice_mut().ok_or(Error::NotHostVisible)
    }

    /// Flushes a range of non-coherent memory from the CPU cache to the GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotHostVisible`] if memory is not host-visible, or
    /// [`Error::Vulkan`] if the flush operation fails.
    pub fn flush_range(&self, offset: u64, size: u64) -> Result<()> {
        self.inner.flush_range(offset, size)
    }

    /// Invalidates a range of non-coherent memory so CPU reads observe fresh GPU writes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotHostVisible`] if memory is not host-visible, or
    /// [`Error::Vulkan`] if the invalidate operation fails.
    pub fn invalidate_range(&self, offset: u64, size: u64) -> Result<()> {
        self.inner.invalidate_range(offset, size)
    }

    /// Writes raw byte slice into the persistently mapped memory starting at byte offset.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotHostVisible`] if not host-visible, or [`Error::OutOfBounds`] on overflow.
    pub fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.inner.write_bytes(offset, data)
    }

    /// Writes multiple contiguous byte slices into the persistently mapped memory starting at
    /// `offset` and issues a single `flush_range` (`vkFlushMappedMemoryRanges`) across the combined span.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotHostVisible`] if not host-visible, [`Error::OutOfBounds`] on overflow,
    /// or [`Error::Vulkan`] if cache flushing fails.
    pub fn write_bytes_vectored(&self, offset: u64, slices: &[&[u8]]) -> Result<usize> {
        self.inner.write_bytes_vectored(offset, slices)
    }

    /// Reads raw bytes from the persistently mapped memory starting at byte offset.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotHostVisible`] if not host-visible, or [`Error::OutOfBounds`] on overflow.
    pub fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.inner.read_bytes(offset, out)
    }

    /// Zeroes a range of persistently mapped memory starting at byte offset.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] on overflow.
    pub fn zero_bytes(&self, offset: u64, size: u64) -> Result<()> {
        self.inner.zero_bytes(offset, size)
    }

    /// Creates a [`BufferSlice`] view over a range of bytes in this heap, returning an error on out
    /// of bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if `range` is out of bounds for the heap capacity.
    pub fn try_slice(
        &self,
        range: impl std::ops::RangeBounds<usize>,
    ) -> Result<BufferSlice<'_, u8>> {
        let cap_usize =
            usize::try_from(self.inner.capacity).map_err(|_err| Error::OutOfBounds {
                offset: 0,
                requested: 0,
                len: usize::MAX,
            })?;
        let (start, end) = resolve_range(range, cap_usize)?;
        let count = end - start;
        let start_u64 = u64::try_from(start).map_err(|_err| Error::OutOfBounds {
            offset: start,
            requested: count,
            len: cap_usize,
        })?;
        let count_u64 = u64::try_from(count).map_err(|_err| Error::OutOfBounds {
            offset: start,
            requested: count,
            len: cap_usize,
        })?;
        Ok(BufferSlice {
            buffer: self,
            offset_bytes: start_u64,
            size_bytes: count_u64,
            len: count,
            binding_type: BindingType::Storage,
            _marker: PhantomData,
        })
    }

    /// Escape hatch: returns the underlying `VkBuffer` handle.
    #[must_use]
    pub fn raw_buffer(&self) -> vk::Buffer {
        self.inner.buffer
    }

    /// Escape hatch: returns the underlying `VkDeviceMemory` handle.
    #[must_use]
    pub fn raw_memory(&self) -> vk::DeviceMemory {
        self.inner.memory
    }
}

impl Context {
    /// Allocates a new [`Heap`] with the specified memory policy and capacity in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoSuitableMemoryType`] or [`Error::Vulkan`] if the allocation fails.
    pub fn heap(&self, policy: MemoryPolicy, capacity: u64) -> Result<Heap> {
        Heap::new(&self.inner, policy, capacity)
    }

    /// Allocates a new [`Heap`] with the specified memory policy, capacity in bytes, and VRAM priority hint (`L89.E.1`).
    ///
    /// When the driver advertises `VK_EXT_memory_priority`, `priority` is clamped to `[0.0, 1.0]` and chained into
    /// `VkMemoryAllocateInfo`. On drivers without the extension (including Lavapipe), this executes cleanly as a no-op.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoSuitableMemoryType`] or [`Error::Vulkan`] if the allocation fails.
    pub fn heap_with_priority(
        &self,
        policy: MemoryPolicy,
        capacity: u64,
        priority: f32,
    ) -> Result<Heap> {
        Heap::new_with_priority(&self.inner, policy, capacity, Some(priority))
    }
}

/// Exposes the heap's single backing allocation as a device buffer so that the slices it hands
/// out can carry a backend-neutral [`DeviceBuffer`] reference.
impl DeviceBuffer for Heap {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        BufferHandle(vk::Handle::as_raw(self.inner.buffer))
    }

    fn size_bytes(&self) -> u64 {
        self.inner.capacity
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> core::result::Result<(), DeviceError> {
        self.inner
            .write_bytes(offset, data)
            .map_err(|e| DeviceError::Backend {
                message: format!("{ERR_HEAP_WRITE}: {e}"),
            })
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> core::result::Result<(), DeviceError> {
        self.inner
            .read_bytes(offset, out)
            .map_err(|e| DeviceError::Backend {
                message: format!("{ERR_HEAP_READ}: {e}"),
            })
    }

    fn host_ptr(&self, offset: u64) -> Option<*mut u8> {
        if self.inner.mapped_ptr.is_null() || offset >= self.inner.capacity {
            None
        } else {
            let Ok(off_usize) = usize::try_from(offset) else {
                return None;
            };
            // SAFETY: Memory is valid, persistently mapped, and `offset < self.inner.capacity`.
            Some(unsafe { self.inner.mapped_ptr.add(off_usize) })
        }
    }
}

impl BufferAllocator for Heap {
    fn alloc_buffer(
        &self,
        desc: &BufferDesc,
    ) -> core::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let count =
            usize::try_from(desc.size_bytes).map_err(|err| DeviceError::AllocationFailed {
                size_bytes: desc.size_bytes,
                reason: err.to_string(),
            })?;
        let buf = self
            .alloc_typed::<u8>(count, desc.binding_type)
            .map_err(|err| DeviceError::AllocationFailed {
                size_bytes: desc.size_bytes,
                reason: err.to_string(),
            })?;
        Ok(Arc::new(buf))
    }
}

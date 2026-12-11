//! Typed, self-freeing GPU buffers and views.

use std::{marker::PhantomData, sync::Arc};

use ash::vk;

/// The kind of descriptor a resource is bound as.
pub use crate::layout::BindingType;
use crate::{
    buffer::{BufferRef, DeviceBuffer},
    vulkan::{
        Error, Result,
        context::Inner,
        layout::{ShaderType, TypeLayout},
    },
};

pub(crate) trait BindingTypeExt {
    fn descriptor_type(self) -> vk::DescriptorType;
    fn usage(self) -> vk::BufferUsageFlags;
}

impl BindingTypeExt for BindingType {
    fn descriptor_type(self) -> vk::DescriptorType {
        match self {
            Self::Storage | Self::StorageReadOnly => vk::DescriptorType::STORAGE_BUFFER,
            Self::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
            Self::StorageImage2D => vk::DescriptorType::STORAGE_IMAGE,
            Self::SampledImage2D | Self::SampledImage3D => vk::DescriptorType::SAMPLED_IMAGE,
            Self::Sampler => vk::DescriptorType::SAMPLER,
        }
    }

    fn usage(self) -> vk::BufferUsageFlags {
        let base = match self {
            Self::Storage
            | Self::StorageReadOnly
            | Self::StorageImage2D
            | Self::SampledImage2D
            | Self::SampledImage3D
            | Self::Sampler => vk::BufferUsageFlags::STORAGE_BUFFER,
            Self::Uniform => vk::BufferUsageFlags::UNIFORM_BUFFER,
        };
        base | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER
    }
}

/// A resource that can be passed to [`crate::vulkan::Kernel::dispatch`] or recorded in a
/// [`crate::vulkan::CommandList`].
///
/// Implemented by [`Buffer`], [`BufferSlice`], [`crate::vulkan::Image2D`],
/// [`crate::vulkan::Image3D`], and [`crate::vulkan::Sampler`].
pub trait Binding {
    /// The descriptor type this resource binds as.
    fn binding_type(&self) -> BindingType;
    /// The underlying `VkBuffer` handle (or `vk::Buffer::null()` for image/sampler bindings).
    fn raw_buffer(&self) -> vk::Buffer;
    /// The underlying `VkImageView` handle (or `vk::ImageView::null()` for buffer/sampler bindings).
    fn raw_image_view(&self) -> vk::ImageView {
        vk::ImageView::null()
    }
    /// The underlying `VkSampler` handle (or `vk::Sampler::null()` for buffer/image bindings).
    fn raw_sampler(&self) -> vk::Sampler {
        vk::Sampler::null()
    }
    /// The `VkImageLayout` used when binding an image descriptor.
    fn image_layout(&self) -> vk::ImageLayout {
        vk::ImageLayout::UNDEFINED
    }
    /// The offset in bytes within the buffer where this binding begins.
    fn offset_bytes(&self) -> u64 {
        0
    }
    /// The size of the bound range, in bytes.
    fn size_bytes(&self) -> u64;
    /// The memory layout of one element, checked against the shader's declaration,
    /// or `None` for non-buffer descriptors (images, samplers) and untyped byte slices.
    fn element_layout(&self) -> Option<&'static TypeLayout> {
        None
    }
    /// The number of elements the resource holds.
    fn element_count(&self) -> usize;
    /// The Rust type name of one element, for diagnostics.
    fn element_type_name(&self) -> &'static str;
}

/// Memory backing representation for a [`Buffer`].
pub(crate) enum BufferStorage {
    /// The buffer owns a dedicated `VkDeviceMemory` allocation.
    Standalone {
        memory: vk::DeviceMemory,
        mapped_ptr: *mut u8,
        is_host_coherent: bool,
        non_coherent_atom_size: u64,
    },
    /// The buffer is suballocated from a larger [`crate::vulkan::Heap`].
    Suballocated {
        heap: Arc<crate::vulkan::heap::HeapInner>,
    },
}

// SAFETY: Standalone buffer owns mapped_ptr which points to valid host-visible GPU memory for its lifetime.
unsafe impl Send for BufferStorage {}
// SAFETY: Concurrent reads/writes across disjoint ranges are coordinated by callers or are thread-safe.
unsafe impl Sync for BufferStorage {}

/// A GPU buffer holding a slice of `T`, freed automatically when dropped.
///
/// Buffers live in host-visible, host-coherent memory (or suballocated heap memory), so
/// [`Buffer::write`] and [`Buffer::read`] are direct memory operations.
///
/// The buffer keeps its [`crate::vulkan::Context`] or [`crate::vulkan::Heap`] alive, so it stays valid even if
/// the originating context/heap is dropped first.
pub struct Buffer<T: ShaderType + Send + Sync + 'static> {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) handle: vk::Buffer,
    pub(crate) storage: BufferStorage,
    pub(crate) offset: u64,
    pub(crate) len: usize,
    pub(crate) size_bytes: u64,
    /// Device memory this buffer owns, in bytes; `0` when suballocated from a [`crate::vulkan::Heap`].
    pub(crate) device_allocation_bytes: u64,
    pub(crate) binding_type: BindingType,
    pub(crate) memory_priority: crate::device::MemoryPriority,
    pub(crate) _marker: PhantomData<T>,
}

// SAFETY: Standalone buffer owns mapped_ptr which points to valid host-visible GPU memory for its lifetime.
unsafe impl<T: ShaderType + Send + Sync + 'static> Send for Buffer<T> {}
// SAFETY: Concurrent reads/writes across disjoint ranges are coordinated by Rust safety or are thread-safe.
unsafe impl<T: ShaderType + Send + Sync + 'static> Sync for Buffer<T> {}

impl<T: ShaderType + Send + Sync + 'static> std::fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("element", &std::any::type_name::<T>())
            .field("len", &self.len)
            .field("offset_bytes", &self.offset)
            .field("size_bytes", &self.size_bytes)
            .field("binding_type", &self.binding_type)
            .finish_non_exhaustive()
    }
}

impl<T: ShaderType + Send + Sync + 'static> Binding for Buffer<T> {
    fn binding_type(&self) -> BindingType {
        self.binding_type
    }

    fn raw_buffer(&self) -> vk::Buffer {
        self.handle
    }

    fn offset_bytes(&self) -> u64 {
        self.offset
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn element_layout(&self) -> Option<&'static TypeLayout> {
        Some(&T::LAYOUT)
    }

    fn element_count(&self) -> usize {
        self.len
    }

    fn element_type_name(&self) -> &'static str {
        std::any::type_name::<T>()
    }
}

impl<T: ShaderType + Send + Sync + 'static> crate::buffer::Binding for Buffer<T> {
    fn binding_type(&self) -> BindingType {
        self.binding_type
    }

    fn buffer(&self) -> &dyn DeviceBuffer {
        self
    }

    fn offset_bytes(&self) -> u64 {
        0
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn element_layout(&self) -> &'static TypeLayout {
        &T::LAYOUT
    }

    fn element_count(&self) -> usize {
        self.len
    }

    fn element_type_name(&self) -> &'static str {
        std::any::type_name::<T>()
    }
}

impl<T: ShaderType + Send + Sync + 'static> Buffer<T> {
    pub(crate) fn allocate(
        ctx: &Arc<Inner>,
        len: usize,
        binding_type: BindingType,
    ) -> Result<Self> {
        Self::allocate_with_priority(ctx, len, binding_type, ctx.default_memory_priority())
    }

    pub(crate) fn allocate_with_priority(
        ctx: &Arc<Inner>,
        len: usize,
        binding_type: BindingType,
        priority: crate::device::MemoryPriority,
    ) -> Result<Self> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or(Error::AllocationTooLarge {
                elements: len,
                element_size: size_of::<T>(),
            })?;
        let size_bytes = u64::try_from(bytes).map_err(|_err| Error::AllocationTooLarge {
            elements: len,
            element_size: size_of::<T>(),
        })?;
        let alloc_bytes = size_bytes.max(1);

        let shared_families = ctx.concurrent_queue_families();
        let mut buffer_info = vk::BufferCreateInfo::default()
            .size(alloc_bytes)
            .usage(binding_type.usage())
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Some(families) = shared_families.as_ref() {
            buffer_info = buffer_info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }

        // SAFETY: `buffer_info` is fully initialised and the device is valid.
        let buffer = unsafe { ctx.device.create_buffer(&buffer_info, None)? };

        let cleanup_buffer = |e: Error| {
            // SAFETY: No memory is bound yet, so the buffer can be destroyed directly.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            e
        };

        // SAFETY: The buffer was just created on this device.
        let requirements = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let prefers_staged =
            device_buffer::prefers_staged_device_local_storage(ctx, alloc_bytes, binding_type);
        if prefers_staged
            && device_buffer::can_fit_pure_device_local_with_reserve(ctx, requirements.size)
            && let Some(dev_mem_type) = device_buffer::find_pure_device_local_memory_type(
                &ctx.memory_properties,
                requirements.memory_type_bits,
            )
        {
            let mut priority_info =
                vk::MemoryPriorityAllocateInfoEXT::default().priority(priority.as_f32());
            let base = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(dev_mem_type);
            let dev_alloc_info = if ctx.has_memory_priority {
                base.push_next(&mut priority_info)
            } else {
                base
            };
            // SAFETY: `dev_mem_type` was selected from this device's memory properties.
            match unsafe { ctx.device.allocate_memory(&dev_alloc_info, None) } {
                Ok(memory) => {
                    // SAFETY: Buffer and memory both belong to this device and neither is bound yet.
                    if let Err(e) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
                        // SAFETY: Destroy unbound buffer handle on `ctx.device`.
                        unsafe { ctx.device.destroy_buffer(buffer, None) };
                        // SAFETY: Free unreferenced device memory allocation on `ctx.device`.
                        unsafe { ctx.device.free_memory(memory, None) };
                        return Err(e.into());
                    }
                    ctx.record_device_alloc(requirements.size);
                    ctx.record_priority_alloc(priority, requirements.size, ctx.has_memory_priority);
                    return Ok(Self {
                        ctx: Arc::clone(ctx),
                        handle: buffer,
                        storage: BufferStorage::Standalone {
                            memory,
                            mapped_ptr: std::ptr::null_mut(),
                            is_host_coherent: false,
                            non_coherent_atom_size: ctx.info.non_coherent_atom_size,
                        },
                        offset: 0,
                        len,
                        size_bytes,
                        device_allocation_bytes: requirements.size,
                        binding_type,
                        memory_priority: priority,
                        _marker: PhantomData,
                    });
                }
                Err(err) => {
                    tracing::debug!(
                        size_bytes = requirements.size,
                        error = %err,
                        "pure DEVICE_LOCAL VRAM allocation exhausted; spilling to host-visible GTT memory"
                    );
                }
            }
        }

        let is_discrete = ctx.info.kind == crate::vulkan::DeviceKind::Discrete;
        let required = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let primary_mem_type = if prefers_staged {
            device_buffer::find_non_device_local_host_memory_type(
                &ctx.memory_properties,
                requirements.memory_type_bits,
                required,
            )
        } else {
            device_buffer::find_memory_type_for_device(
                &ctx.memory_properties,
                requirements.memory_type_bits,
                required,
                is_discrete,
            )
        }
        .ok_or_else(|| cleanup_buffer(Error::NoSuitableMemoryType { size: alloc_bytes }))?;

        let try_alloc_mem = |mem_type: u32| -> std::result::Result<vk::DeviceMemory, vk::Result> {
            let mut priority_info =
                vk::MemoryPriorityAllocateInfoEXT::default().priority(priority.as_f32());
            let base = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(mem_type);
            let info = if ctx.has_memory_priority {
                base.push_next(&mut priority_info)
            } else {
                base
            };
            // SAFETY: `mem_type` was selected from this device's memory properties.
            unsafe { ctx.device.allocate_memory(&info, None) }
        };

        let (memory, memory_type) = match try_alloc_mem(primary_mem_type) {
            Ok(mem) => (mem, primary_mem_type),
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) if is_discrete => {
                let fallback_type = find_memory_type(
                    &ctx.memory_properties,
                    requirements.memory_type_bits,
                    required,
                )
                .ok_or_else(|| cleanup_buffer(Error::NoSuitableMemoryType { size: alloc_bytes }))?;
                let mem = try_alloc_mem(fallback_type).map_err(|e| cleanup_buffer(e.into()))?;
                (mem, fallback_type)
            }
            Err(e) => return Err(cleanup_buffer(e.into())),
        };
        let is_host_coherent = ctx
            .memory_properties
            .memory_types
            .get(memory_type as usize)
            .is_some_and(|ty| {
                ty.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            });

        // SAFETY: Buffer and memory both belong to this device and neither is bound yet.
        if let Err(e) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Undo memory allocation; nothing else references it.
            unsafe {
                ctx.device.free_memory(memory, None);
            }
            // SAFETY: Destroy the unbound buffer handle created above.
            unsafe {
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(e.into());
        }

        // SAFETY: Memory is host-visible and newly bound to buffer.
        let mapped_ptr = match unsafe {
            ctx.device
                .map_memory(memory, 0, requirements.size, vk::MemoryMapFlags::empty())
        } {
            Ok(p) => p.cast::<u8>(),
            Err(e) => {
                // SAFETY: Destroy the buffer handle before freeing its backing memory.
                unsafe {
                    ctx.device.destroy_buffer(buffer, None);
                }
                // SAFETY: Free the device memory allocation after destroying the buffer.
                unsafe {
                    ctx.device.free_memory(memory, None);
                }
                return Err(e.into());
            }
        };

        ctx.record_device_alloc(requirements.size);
        ctx.record_priority_alloc(priority, requirements.size, ctx.has_memory_priority);

        Ok(Self {
            ctx: Arc::clone(ctx),
            handle: buffer,
            storage: BufferStorage::Standalone {
                memory,
                mapped_ptr,
                is_host_coherent,
                non_coherent_atom_size: ctx.info.non_coherent_atom_size,
            },
            offset: 0,
            len,
            size_bytes,
            device_allocation_bytes: requirements.size,
            binding_type,
            memory_priority: priority,
            _marker: PhantomData,
        })
    }

    /// The number of `T` elements the buffer holds.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer holds zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The size of the buffer in bytes (`self.len * size_of::<T>`).
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// The offset of this buffer within its underlying `VkBuffer`, in bytes.
    #[must_use]
    pub const fn raw_offset(&self) -> u64 {
        self.offset
    }

    /// Device memory this buffer owns, in bytes.
    #[must_use]
    pub const fn device_allocation_bytes(&self) -> u64 {
        self.device_allocation_bytes
    }

    /// The [`BindingType`] (`Storage` or `Uniform`) this buffer was created with.
    #[must_use]
    pub const fn binding_type(&self) -> BindingType {
        self.binding_type
    }

    /// The [`crate::device::MemoryPriority`] hint assigned to this buffer's backing allocation (`L180.D`).
    #[must_use]
    pub const fn memory_priority(&self) -> crate::device::MemoryPriority {
        self.memory_priority
    }

    /// Returns `true` if this buffer's storage is directly host-mapped (no staging copy required).
    #[must_use]
    pub fn is_host_mapped(&self) -> bool {
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => !mapped_ptr.is_null(),
            BufferStorage::Suballocated { heap } => !heap.mapped_ptr.is_null(),
        }
    }

    /// Creates a [`BufferSlice`] view over a sub-range of this buffer, returning an error on out of
    /// bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if the range exceeds buffer bounds, or
    /// [`Error::AllocationTooLarge`] on arithmetic overflow.
    pub fn try_slice(
        &self,
        range: impl std::ops::RangeBounds<usize>,
    ) -> Result<BufferSlice<'_, T>> {
        let (start, end) = resolve_range(range, self.len)?;
        let count = end - start;
        let elem_size = size_of::<T>();
        let byte_offset =
            (start as u64)
                .checked_mul(elem_size as u64)
                .ok_or(Error::AllocationTooLarge {
                    elements: start,
                    element_size: elem_size,
                })?;
        let byte_len =
            (count as u64)
                .checked_mul(elem_size as u64)
                .ok_or(Error::AllocationTooLarge {
                    elements: count,
                    element_size: elem_size,
                })?;

        Ok(BufferSlice {
            buffer: self,
            offset_bytes: self.offset.checked_add(byte_offset).ok_or(
                Error::AllocationTooLarge {
                    elements: start,
                    element_size: elem_size,
                },
            )?,
            size_bytes: byte_len,
            len: count,
            binding_type: self.binding_type,
            _marker: PhantomData,
        })
    }

    /// Returns a [`BufferSlice`] covering the entire buffer.
    #[must_use]
    pub const fn as_slice(&self) -> BufferSlice<'_, T> {
        BufferSlice {
            buffer: self,
            offset_bytes: self.offset,
            size_bytes: self.size_bytes,
            len: self.len,
            binding_type: self.binding_type,
            _marker: PhantomData,
        }
    }

    /// Returns a [`BufferRef`] spanning the entire buffer.
    #[must_use]
    pub fn as_buffer_ref(&self) -> BufferRef<'_>
    where
        T: Send + Sync + 'static,
    {
        BufferRef::entire(self)
    }

    /// Escape hatch: the raw `VkBuffer` handle.
    #[must_use]
    pub const fn raw(&self) -> vk::Buffer {
        self.handle
    }

    /// Assigns a human-readable debug name to this buffer via `VK_EXT_debug_utils`.
    ///
    /// If `VK_EXT_debug_utils` is not active, this call succeeds as a safe no-op.
    ///
    /// # Errors
    /// Returns [`Error::InvalidObjectName`] if `name` contains interior NUL bytes,
    /// or [`Error::Vulkan`] if setting the debug name fails.
    pub fn set_name(&self, name: &str) -> Result<()> {
        self.ctx.set_object_name(self.handle, name)
    }

    /// Escape hatch: the raw `VkDeviceMemory` backing this buffer.
    #[must_use]
    pub fn raw_memory(&self) -> vk::DeviceMemory {
        match &self.storage {
            BufferStorage::Standalone { memory, .. } => *memory,
            BufferStorage::Suballocated { heap } => heap.memory,
        }
    }

    pub(super) fn byte_range(offset: usize, count: usize) -> Result<(u64, u64)> {
        let to_bytes = |elements: usize| {
            let bytes = elements
                .checked_mul(size_of::<T>())
                .ok_or(Error::AllocationTooLarge {
                    elements,
                    element_size: size_of::<T>(),
                })?;
            u64::try_from(bytes).map_err(|_err| Error::AllocationTooLarge {
                elements,
                element_size: size_of::<T>(),
            })
        };
        Ok((to_bytes(offset)?, to_bytes(count)?))
    }

    pub(super) fn check_range(&self, offset: usize, count: usize) -> Result<()> {
        let end = offset.checked_add(count).ok_or(Error::OutOfBounds {
            offset,
            requested: count,
            len: self.len,
        })?;
        if end > self.len {
            return Err(Error::OutOfBounds {
                offset,
                requested: count,
                len: self.len,
            });
        }
        Ok(())
    }
}

impl<T: ShaderType + Send + Sync + 'static> Drop for Buffer<T> {
    fn drop(&mut self) {
        if let BufferStorage::Standalone {
            memory, mapped_ptr, ..
        } = self.storage
        {
            crate::vulkan::command::descriptor_cache::notify_vk_buffer_destroyed(
                self.ctx.device.handle(),
                self.handle,
            );
            if !mapped_ptr.is_null() {
                // SAFETY: Standalone buffer unmaps memory before destruction.
                unsafe {
                    self.ctx.device.unmap_memory(memory);
                }
            }
            // SAFETY: Standalone buffer owns the buffer handle which is destroyed before its memory.
            unsafe {
                self.ctx.device.destroy_buffer(self.handle, None);
            }
            // SAFETY: Memory is freed after the buffer using it has been destroyed.
            unsafe {
                self.ctx.device.free_memory(memory, None);
            }
            self.ctx.record_device_free(self.device_allocation_bytes);
        }
    }
}

pub(crate) fn resolve_range(
    range: impl std::ops::RangeBounds<usize>,
    len: usize,
) -> Result<(usize, usize)> {
    let start = match range.start_bound() {
        std::ops::Bound::Included(&n) => n,
        std::ops::Bound::Excluded(&n) => n.checked_add(1).ok_or(Error::OutOfBounds {
            offset: n,
            requested: 0,
            len,
        })?,
        std::ops::Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        std::ops::Bound::Included(&n) => n.checked_add(1).ok_or(Error::OutOfBounds {
            offset: n,
            requested: 0,
            len,
        })?,
        std::ops::Bound::Excluded(&n) => n,
        std::ops::Bound::Unbounded => len,
    };
    if start > end || end > len {
        return Err(Error::OutOfBounds {
            offset: start,
            requested: end.saturating_sub(start),
            len,
        });
    }
    Ok((start, end))
}

mod device_buffer;
mod host_io;
mod slice;
pub(crate) mod staging;
mod sync;
pub(crate) use device_buffer::find_memory_type;
pub use slice::BufferSlice;
pub use staging::StagingPoolTelemetry;
pub(crate) use sync::non_coherent_mapped_range;

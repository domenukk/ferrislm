//! Sub-range view ([`BufferSlice`]) of a Vulkan GPU buffer.

use std::marker::PhantomData;

use ash::vk;

use super::{Binding, BindingType, resolve_range};
use crate::{
    buffer::{BufferRef, DeviceBuffer},
    vulkan::{
        Error, Result,
        layout::{ShaderType, TypeLayout},
    },
};

/// A sub-range view of a GPU buffer usable as a [`Binding`].
///
/// Created by [`crate::vulkan::Buffer::try_slice`], [`crate::vulkan::Buffer::as_slice`], or
/// [`crate::vulkan::Heap::try_slice`]. A slice references a contiguous sub-region of an existing
/// buffer with a specific element offset and count, without allocating any GPU memory.
#[derive(Clone, Copy)]
pub struct BufferSlice<'a, T: ShaderType + Send + Sync + 'static> {
    pub(crate) buffer: &'a dyn DeviceBuffer,
    pub(crate) offset_bytes: u64,
    pub(crate) size_bytes: u64,
    pub(crate) len: usize,
    pub(crate) binding_type: BindingType,
    pub(crate) _marker: PhantomData<&'a T>,
}

impl<T: ShaderType + Send + Sync + 'static> std::fmt::Debug for BufferSlice<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferSlice")
            .field("element", &std::any::type_name::<T>())
            .field("len", &self.len)
            .field("offset_bytes", &self.offset_bytes)
            .field("size_bytes", &self.size_bytes)
            .field("binding_type", &self.binding_type)
            .finish_non_exhaustive()
    }
}

impl<T: ShaderType + Send + Sync + 'static> Binding for BufferSlice<'_, T> {
    fn binding_type(&self) -> BindingType {
        self.binding_type
    }

    fn raw_buffer(&self) -> vk::Buffer {
        self.raw_buffer()
    }

    fn offset_bytes(&self) -> u64 {
        self.offset_bytes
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

impl<T: ShaderType + Send + Sync + 'static> crate::buffer::Binding for BufferSlice<'_, T> {
    fn binding_type(&self) -> BindingType {
        self.binding_type
    }

    fn buffer(&self) -> &dyn DeviceBuffer {
        self.buffer
    }

    fn offset_bytes(&self) -> u64 {
        self.offset_bytes
            .saturating_sub(self.buffer.suballocation_offset_bytes())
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

impl<T: ShaderType + Send + Sync + 'static> BufferSlice<'_, T> {
    /// The number of `T` elements this slice covers.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this slice covers zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The offset in bytes within the underlying `VkBuffer`.
    #[must_use]
    pub const fn offset_bytes(&self) -> u64 {
        self.offset_bytes
    }

    /// The size in bytes of the slice.
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// The binding type (`Storage` or `Uniform`).
    #[must_use]
    pub const fn binding_type(&self) -> BindingType {
        self.binding_type
    }

    /// The underlying `VkBuffer` handle.
    #[must_use]
    pub fn raw_buffer(&self) -> vk::Buffer {
        vk::Handle::from_raw(self.buffer.handle().0)
    }

    /// Sub-slices this slice, returning an error on out of bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if the range is out of slice bounds, or
    /// [`Error::AllocationTooLarge`] on overflow.
    pub fn try_slice(&self, range: impl std::ops::RangeBounds<usize>) -> Result<Self> {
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

        Ok(Self {
            buffer: self.buffer,
            offset_bytes: self.offset_bytes + byte_offset,
            size_bytes: byte_len,
            len: count,
            binding_type: self.binding_type,
            _marker: PhantomData,
        })
    }

    /// Creates a [`BufferRef`] covering this slice.
    #[must_use]
    pub const fn as_buffer_ref(&self) -> BufferRef<'_> {
        BufferRef {
            buffer: self.buffer,
            offset_bytes: self.offset_bytes,
            len_bytes: self.size_bytes,
        }
    }
}

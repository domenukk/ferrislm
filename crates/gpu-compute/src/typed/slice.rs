//! Borrowed [`TypedSlice`] views, [`Binding`] adapters, and [`DeviceAlloc`] helpers.

use std::{marker::PhantomData, ops::RangeBounds};

use super::{BufferAllocator, TypedBuffer, byte_len, out_of_bounds, resolve};
use crate::{
    buffer::{Binding, BufferRef, DeviceBuffer},
    error::DeviceError,
    layout::{BindingType, ShaderType, TypeLayout},
};

/// A borrowed, element-typed sub-range of a [`TypedBuffer`].
#[derive(Clone, Copy)]
pub struct TypedSlice<'a, T: ShaderType + Send + Sync + 'static> {
    pub(super) buffer: &'a dyn DeviceBuffer,
    pub(super) offset_bytes: u64,
    pub(super) size_bytes: u64,
    pub(super) len: usize,
    pub(super) binding_type: BindingType,
    pub(super) element: PhantomData<fn() -> T>,
}

impl<T: ShaderType + Send + Sync + 'static> std::fmt::Debug for TypedSlice<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedSlice")
            .field("element", &std::any::type_name::<T>())
            .field("buffer", &self.buffer.handle())
            .field("offset_bytes", &self.offset_bytes)
            .field("size_bytes", &self.size_bytes)
            .field("len", &self.len)
            .field("binding_type", &self.binding_type)
            .finish()
    }
}

impl<'a, T: ShaderType + Send + Sync + 'static> TypedSlice<'a, T> {
    /// Views `len` elements of `buffer`, starting at `offset_bytes`, as a typed slice.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the range leaves `buffer`, and
    /// [`DeviceError::AllocationFailed`] if the element count overflows a byte count.
    pub fn from_buffer(
        buffer: &'a dyn DeviceBuffer,
        offset_bytes: u64,
        len: usize,
        binding_type: BindingType,
    ) -> Result<Self, DeviceError> {
        let size_bytes = byte_len::<T>(len)?;
        let available = buffer.size_bytes();
        let end = offset_bytes
            .checked_add(size_bytes)
            .ok_or(DeviceError::OutOfBounds {
                offset: offset_bytes,
                size: size_bytes,
                buffer_size: available,
            })?;
        if end > available {
            return Err(DeviceError::OutOfBounds {
                offset: offset_bytes,
                size: size_bytes,
                buffer_size: available,
            });
        }
        Ok(Self {
            buffer,
            offset_bytes,
            size_bytes,
            len,
            binding_type,
            element: PhantomData,
        })
    }

    /// The number of elements this slice spans.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this slice spans no elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The size of this slice in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// Narrows this slice to `range`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the resolved range leaves this slice.
    pub fn try_slice(&self, range: impl RangeBounds<usize>) -> Result<Self, DeviceError> {
        let (start, count) = resolve(range, self.len)?;
        let start_bytes = byte_len::<T>(start)?;
        let offset_bytes = self
            .offset_bytes
            .checked_add(start_bytes)
            .ok_or_else(|| out_of_bounds(start, count, self.len))?;
        Ok(Self {
            buffer: self.buffer,
            offset_bytes,
            size_bytes: byte_len::<T>(count)?,
            len: count,
            binding_type: self.binding_type,
            element: PhantomData,
        })
    }

    /// The byte offset of this slice into its backing buffer.
    #[must_use]
    pub const fn offset_bytes(&self) -> u64 {
        self.offset_bytes
    }

    /// A raw byte reference spanning this slice.
    #[must_use]
    pub const fn as_buffer_ref(&self) -> BufferRef<'a> {
        BufferRef {
            buffer: self.buffer,
            offset_bytes: self.offset_bytes,
            len_bytes: self.size_bytes,
        }
    }
}

impl<T: ShaderType + Send + Sync + 'static> Binding for TypedBuffer<T> {
    fn binding_type(&self) -> BindingType {
        self.binding_type
    }
    fn buffer(&self) -> &dyn DeviceBuffer {
        self.buffer.as_ref()
    }
    fn offset_bytes(&self) -> u64 {
        self.offset_bytes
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

impl<T: ShaderType + Send + Sync + 'static> Binding for TypedSlice<'_, T> {
    fn binding_type(&self) -> BindingType {
        self.binding_type
    }
    fn buffer(&self) -> &dyn DeviceBuffer {
        self.buffer
    }
    fn offset_bytes(&self) -> u64 {
        self.offset_bytes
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

/// Typed allocation helpers for anything that can hand out device memory.
///
/// This is the ergonomic face of [`BufferAllocator`]: it exists so call sites can say
/// `device.storage::<f32>(n)` instead of `TypedBuffer::<f32>::storage(device, n)`. It is
/// blanket-implemented, so every allocator gains it for free and no backend implements anything.
pub trait DeviceAlloc: BufferAllocator {
    /// Allocates an uninitialised storage buffer of `len` elements.
    ///
    /// # Errors
    ///
    /// As [`TypedBuffer::storage`].
    fn storage<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
    ) -> Result<TypedBuffer<T>, DeviceError> {
        TypedBuffer::storage(self, len)
    }

    /// Allocates an uninitialised storage buffer of `len` elements with an explicit diagnostic `label`.
    ///
    /// # Errors
    ///
    /// As [`TypedBuffer::storage_with_label`].
    fn storage_with_label<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
        label: &'static str,
    ) -> Result<TypedBuffer<T>, DeviceError> {
        TypedBuffer::storage_with_label(self, len, label)
    }

    /// Allocates a storage buffer initialised from `data`.
    ///
    /// # Errors
    ///
    /// As [`TypedBuffer::storage_from`].
    fn storage_from<T: ShaderType + Send + Sync + 'static>(
        &self,
        data: &[T],
    ) -> Result<TypedBuffer<T>, DeviceError> {
        TypedBuffer::storage_from(self, data)
    }

    /// Allocates a storage buffer of `len` elements and fills its head from `bytes`.
    ///
    /// `bytes` may be shorter than `len` elements; the remainder is left as the device
    /// provides it. It may not be longer.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `bytes` exceeds `len` elements, and otherwise as
    /// [`TypedBuffer::storage`].
    fn storage_from_bytes<T: ShaderType + Send + Sync + 'static>(
        &self,
        len: usize,
        bytes: &[u8],
    ) -> Result<TypedBuffer<T>, DeviceError> {
        TypedBuffer::<T>::alloc_init_with_label(self, len, BindingType::Storage, None, bytes)
    }

    /// Allocates a uniform buffer initialised from `data`.
    ///
    /// # Errors
    ///
    /// As [`TypedBuffer::uniform_from`].
    fn uniform_from<T: ShaderType + Send + Sync + 'static>(
        &self,
        data: &[T],
    ) -> Result<TypedBuffer<T>, DeviceError> {
        TypedBuffer::uniform_from(self, data)
    }
}

impl<A: BufferAllocator + ?Sized> DeviceAlloc for A {}

//! Typed views over device memory.
//!
//! [`DeviceBuffer`] speaks in raw byte ranges, which is the right currency for a backend but the
//! wrong one for model code: every call site would otherwise recompute element strides by hand.
//! [`TypedBuffer`] and [`TypedSlice`] restore an element-typed API on top of it, backed by any
//! [`BufferAllocator`], so the same model code runs on every backend.

mod io;
mod slice;
#[cfg(test)]
mod tests;

use std::{
    marker::PhantomData,
    ops::{Bound, RangeBounds},
    sync::Arc,
};

pub(crate) use io::MappedBorrowGuard;
pub use slice::{DeviceAlloc, TypedSlice};

use crate::{
    buffer::{BufferDesc, BufferRef, DeviceBuffer},
    device::{ComputeDevice, MIN_ALLOC_INIT_CHUNK_BYTES},
    error::DeviceError,
    layout::{BindingType, ShaderType},
};

pub(crate) const ERR_SIZE_OVERFLOW: &str =
    "element count times element size overflows the address space";
const ERR_LEN_MISMATCH: &str = "byte length is not a whole multiple of the element size";
const ERR_ZERO_SIZED: &str = "zero-sized elements cannot back a device buffer";

const SATURATED_U64: u64 = u64::MAX;

#[inline]
pub(crate) fn usize_to_u64_saturated(val: usize) -> u64 {
    u64::try_from(val).unwrap_or(SATURATED_U64)
}

/// Rounds `requested` down to a multiple of `stride` (`>= stride` when `requested >= stride`).
#[inline]
const fn round_up_chunk_to_multiple(min_bytes: usize, elem_bytes: usize) -> usize {
    if elem_bytes <= 1 {
        return min_bytes;
    }
    let rem = min_bytes % elem_bytes;
    if rem == 0 {
        min_bytes
    } else {
        match min_bytes.checked_add(elem_bytes - rem) {
            Some(v) => v,
            None => min_bytes - rem,
        }
    }
}

/// A source of device memory.
///
/// Implemented by [`ComputeDevice`] itself and by any suballocating heap, so typed buffers can be
/// carved out of either without the caller caring which.
pub trait BufferAllocator: Send + Sync {
    /// Allocates a buffer matching `desc`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if the device cannot satisfy the request.
    fn alloc_buffer(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError>;

    /// Allocates a buffer matching `desc` and initializes its contents from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails, or [`DeviceError::OutOfBounds`]
    /// if `data.len()` exceeds `desc.size_bytes`.
    fn alloc_buffer_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buffer = self.alloc_buffer(desc)?;
        if !data.is_empty() {
            buffer.write_bytes(0, data)?;
        }
        Ok(buffer)
    }

    /// Allocates a buffer matching `desc` and initializes its contents in-place via `init`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails, or [`DeviceError::Backend`]
    /// if uploading the initialized contents fails.
    fn alloc_buffer_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buffer = self.alloc_buffer(desc)?;
        let len = usize::try_from(desc.size_bytes).map_err(|e| DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: e.to_string(),
        })?;
        if len == 0 {
            init(&mut []);
            return Ok(buffer);
        }
        if let Some(ptr) = buffer.host_ptr(0) {
            let _guard = MappedBorrowGuard::acquire_mut(ptr, len)?;
            // SAFETY: `ptr` points to `len` valid mapped bytes owned exclusively by `buffer`
            // (guarded against aliasing by `_guard`).
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
            init(bytes);
            buffer.flush_mapped_range(0, desc.size_bytes)?;
            return Ok(buffer);
        }
        let mut tmp = vec![0u8; len];
        init(&mut tmp);
        buffer.write_bytes(0, &tmp)?;
        Ok(buffer)
    }

    /// Allocates a buffer matching `desc` and initializes its contents in chunks of up to
    /// `chunk_bytes` via `init_chunk(byte_offset, chunk_slice)` (`L170.B.1`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails, or [`DeviceError::Backend`]
    /// if uploading the initialized contents fails.
    fn alloc_buffer_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let step = chunk_bytes.max(MIN_ALLOC_INIT_CHUNK_BYTES);
        let mut init_all = |dst: &mut [u8]| {
            if dst.is_empty() {
                init_chunk(0, &mut []);
                return;
            }
            let mut offset = 0usize;
            for chunk_slice in dst.chunks_mut(step) {
                let len = chunk_slice.len();
                init_chunk(offset, chunk_slice);
                offset = offset.saturating_add(len);
            }
        };
        self.alloc_buffer_init_with(desc, &mut init_all)
    }
}

impl BufferAllocator for dyn ComputeDevice {
    fn alloc_buffer(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc(desc)
    }

    fn alloc_buffer_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc_init(desc, data)
    }

    fn alloc_buffer_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc_init_with(desc, init)
    }

    fn alloc_buffer_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc_init_chunks(desc, chunk_bytes, init_chunk)
    }
}

/// Shared device handles allocate too: trait objects never coerce to one another, so callers
/// holding an `Arc<dyn ComputeDevice>` would otherwise have to spell out `.as_ref` everywhere.
impl BufferAllocator for Arc<dyn ComputeDevice> {
    fn alloc_buffer(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.as_ref().alloc(desc)
    }

    fn alloc_buffer_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.as_ref().alloc_init(desc, data)
    }

    fn alloc_buffer_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.as_ref().alloc_init_with(desc, init)
    }

    fn alloc_buffer_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.as_ref()
            .alloc_init_chunks(desc, chunk_bytes, init_chunk)
    }
}

/// The size of one `T` in bytes, rejecting zero-sized types.
pub(crate) fn element_size<T>() -> Result<u64, DeviceError> {
    let size = size_of::<T>();
    if size == 0 {
        return Err(DeviceError::AllocationFailed {
            size_bytes: 0,
            reason: ERR_ZERO_SIZED.to_owned(),
        });
    }
    u64::try_from(size).map_err(|err| DeviceError::AllocationFailed {
        size_bytes: 0,
        reason: format!("{ERR_SIZE_OVERFLOW}: {err}"),
    })
}

/// Converts an element count into a byte count, failing loudly rather than wrapping.
pub(crate) fn byte_len<T>(count: usize) -> Result<u64, DeviceError> {
    let stride = element_size::<T>()?;
    let count_u64 = u64::try_from(count).map_err(|err| DeviceError::AllocationFailed {
        size_bytes: u64::MAX,
        reason: format!("{ERR_SIZE_OVERFLOW}: {err}"),
    })?;
    count_u64
        .checked_mul(stride)
        .ok_or_else(|| DeviceError::AllocationFailed {
            size_bytes: u64::MAX,
            reason: ERR_SIZE_OVERFLOW.to_owned(),
        })
}

/// Resolves any [`RangeBounds`] against `len`, returning `(start, count)`.
pub(crate) fn resolve(
    range: impl RangeBounds<usize>,
    len: usize,
) -> Result<(usize, usize), DeviceError> {
    let start = match range.start_bound() {
        Bound::Included(&n) => n,
        Bound::Excluded(&n) => n.checked_add(1).ok_or_else(|| out_of_bounds(n, 1, len))?,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&n) => n.checked_add(1).ok_or_else(|| out_of_bounds(n, 1, len))?,
        Bound::Excluded(&n) => n,
        Bound::Unbounded => len,
    };
    if start > end || end > len {
        return Err(out_of_bounds(start, end.saturating_sub(start), len));
    }
    Ok((start, end - start))
}

/// Builds an out-of-bounds error in element units, degrading gracefully if the counts overflow.
pub(crate) fn out_of_bounds(offset: usize, size: usize, buffer_len: usize) -> DeviceError {
    DeviceError::OutOfBounds {
        offset: usize_to_u64_saturated(offset),
        size: usize_to_u64_saturated(size),
        buffer_size: usize_to_u64_saturated(buffer_len),
    }
}

/// The number of whole `T` elements spanned by `bytes` bytes.
fn elements_in<T>(bytes: usize) -> Result<usize, DeviceError> {
    let stride =
        usize::try_from(element_size::<T>()?).map_err(|err| DeviceError::AllocationFailed {
            size_bytes: 0,
            reason: format!("{ERR_SIZE_OVERFLOW}: {err}"),
        })?;
    if !bytes.is_multiple_of(stride) {
        return Err(DeviceError::AllocationFailed {
            size_bytes: usize_to_u64_saturated(bytes),
            reason: ERR_LEN_MISMATCH.to_owned(),
        });
    }
    Ok(bytes.div_euclid(stride))
}

/// An element-typed handle to a contiguous region of device memory.
///
/// Cloning is cheap: the underlying allocation is shared through an [`Arc`].
pub struct TypedBuffer<T: ShaderType + Send + Sync + 'static> {
    pub(crate) buffer: Arc<dyn DeviceBuffer>,
    pub(crate) offset_bytes: u64,
    pub(crate) size_bytes: u64,
    pub(crate) len: usize,
    pub(crate) binding_type: BindingType,
    pub(crate) element: PhantomData<fn() -> T>,
}

impl<T: ShaderType + Send + Sync + 'static> Clone for TypedBuffer<T> {
    fn clone(&self) -> Self {
        Self {
            buffer: Arc::clone(&self.buffer),
            offset_bytes: self.offset_bytes,
            size_bytes: self.size_bytes,
            len: self.len,
            binding_type: self.binding_type,
            element: PhantomData,
        }
    }
}

impl<T: ShaderType + Send + Sync + 'static> std::fmt::Debug for TypedBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedBuffer")
            .field("element", &std::any::type_name::<T>())
            .field("buffer", &self.buffer.handle())
            .field("offset_bytes", &self.offset_bytes)
            .field("size_bytes", &self.size_bytes)
            .field("len", &self.len)
            .field("binding_type", &self.binding_type)
            .finish()
    }
}

impl<T: ShaderType + Send + Sync + 'static> TypedBuffer<T> {
    /// Wraps the first `len` elements of an existing storage [`DeviceBuffer`].
    pub(crate) fn from_raw_storage(
        buffer: Arc<dyn DeviceBuffer>,
        len: usize,
    ) -> Result<Self, DeviceError> {
        let size_bytes = byte_len::<T>(len)?;
        let cap_bytes = buffer.size_bytes();
        if size_bytes > cap_bytes {
            return Err(DeviceError::OutOfBounds {
                offset: 0,
                size: size_bytes,
                buffer_size: cap_bytes,
            });
        }
        Ok(Self {
            buffer,
            offset_bytes: 0,
            size_bytes,
            len,
            binding_type: BindingType::Storage,
            element: PhantomData,
        })
    }

    /// Allocates an uninitialised storage buffer of `len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if the size overflows or the device refuses the request.
    pub fn storage<A: BufferAllocator + ?Sized>(
        allocator: &A,
        len: usize,
    ) -> Result<Self, DeviceError> {
        Self::alloc(allocator, len, BindingType::Storage)
    }

    /// Allocates an uninitialised storage buffer of `len` elements with an explicit diagnostic `label`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if the size overflows or the device refuses the request.
    pub fn storage_with_label<A: BufferAllocator + ?Sized>(
        allocator: &A,
        len: usize,
        label: &'static str,
    ) -> Result<Self, DeviceError> {
        Self::alloc_with_label(allocator, len, BindingType::Storage, Some(label))
    }

    /// Allocates a storage buffer of `len` elements and initialises it in-place via `init`.
    ///
    /// On unified-memory backends (e.g. Vulkan with mapped host-visible memory aligned to `T`),
    /// `init` writes directly into the mapped GPU buffer with zero intermediate host allocation.
    /// On staged backends (e.g. WebGPU / `wgpu`) or if the mapped pointer is not aligned to `T`,
    /// `init` populates a temporary aligned slice which is then uploaded via [`Self::write`].
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] on allocation failure, or [`DeviceError::Backend`] if
    /// the upload fails.
    pub fn storage_with<A: BufferAllocator + ?Sized>(
        allocator: &A,
        len: usize,
        init: impl FnOnce(&mut [T]),
    ) -> Result<Self, DeviceError> {
        let size_bytes = byte_len::<T>(len)?;
        let desc = BufferDesc {
            size_bytes,
            binding_type: BindingType::Storage,
            label: Some(core::any::type_name::<T>()),
            host_visible: false,
        };
        let mut init_opt = Some(init);
        let buffer = allocator.alloc_buffer_init_with(&desc, &mut |bytes| {
            let Some(f) = init_opt.take() else {
                return;
            };
            if len == 0 {
                f(&mut []);
                return;
            }
            match bytemuck::try_cast_slice_mut::<u8, T>(bytes) {
                Ok(typed_slice) => {
                    f(typed_slice);
                }
                Err(cast_err) => {
                    tracing::trace!(
                        error = %cast_err,
                        "unaligned mapped buffer slice; initializing via temporary Vec"
                    );
                    let mut tmp = vec![T::zeroed(); len];
                    f(&mut tmp);
                    bytes.copy_from_slice(bytemuck::cast_slice(&tmp));
                }
            }
        })?;
        Ok(Self {
            buffer,
            offset_bytes: 0,
            size_bytes,
            len,
            binding_type: BindingType::Storage,
            element: PhantomData,
        })
    }

    /// Allocates a storage buffer of `len` elements and initialises it in chunks of up to
    /// `chunk_elements` via `init_chunk(element_offset, chunk_slice)` (`L170.B.1`).
    ///
    /// Ensures each backend chunk size is a whole multiple of `size_of::<T>()` even when
    /// `size_of::<T>()` does not divide `4096` (for example `[f32; 3]` = 12 bytes).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] on allocation failure, or [`DeviceError::Backend`] if
    /// the upload fails.
    pub fn storage_with_chunks<A: BufferAllocator + ?Sized>(
        allocator: &A,
        len: usize,
        chunk_elements: usize,
        mut init_chunk: impl FnMut(usize, &mut [T]),
    ) -> Result<Self, DeviceError> {
        let size_bytes = byte_len::<T>(len)?;
        let elem_bytes =
            usize::try_from(element_size::<T>()?).map_err(|err| DeviceError::AllocationFailed {
                size_bytes,
                reason: format!("{ERR_SIZE_OVERFLOW}: {err}"),
            })?;
        let requested_bytes = chunk_elements.max(1).saturating_mul(elem_bytes);
        let chunk_bytes =
            round_up_chunk_to_multiple(requested_bytes.max(MIN_ALLOC_INIT_CHUNK_BYTES), elem_bytes);
        let desc = BufferDesc {
            size_bytes,
            binding_type: BindingType::Storage,
            label: Some(core::any::type_name::<T>()),
            host_visible: false,
        };
        let mut leftover_elem: Vec<u8> = Vec::new();
        let mut next_elem_offset: usize = 0;
        let buffer = allocator.alloc_buffer_init_chunks(
            &desc,
            chunk_bytes,
            &mut |_byte_offset, bytes| {
                if bytes.is_empty() {
                    if len == 0 {
                        init_chunk(0, &mut []);
                    }
                    return;
                }
                if leftover_elem.is_empty() && bytes.len().is_multiple_of(elem_bytes) {
                    let count = bytes.len().div_euclid(elem_bytes);
                    match bytemuck::try_cast_slice_mut::<u8, T>(bytes) {
                        Ok(typed_slice) => {
                            init_chunk(next_elem_offset, typed_slice);
                        }
                        Err(cast_err) => {
                            tracing::trace!(
                                error = %cast_err,
                                "unaligned mapped buffer chunk; initializing via temporary Vec"
                            );
                            let mut tmp = vec![T::zeroed(); count];
                            init_chunk(next_elem_offset, &mut tmp);
                            bytes.copy_from_slice(bytemuck::cast_slice(&tmp));
                        }
                    }
                    next_elem_offset = next_elem_offset.saturating_add(count);
                    return;
                }

                // Fallback for custom `BufferAllocator` backends yielding chunks whose length is
                // not a multiple of `elem_bytes`: carry partial-element bytes across chunk edges.
                let mut cursor = 0usize;
                if !leftover_elem.is_empty() {
                    let take = leftover_elem.len().min(bytes.len());
                    if let (Some(dst), Some(src)) =
                        (bytes.get_mut(..take), leftover_elem.get(..take))
                    {
                        dst.copy_from_slice(src);
                    }
                    leftover_elem.drain(..take);
                    cursor = cursor.saturating_add(take);
                }
                let remaining = bytes.len().saturating_sub(cursor);
                if remaining == 0 {
                    return;
                }
                let whole_elems = remaining.div_euclid(elem_bytes);
                let tail_bytes = remaining % elem_bytes;
                let produce_elems = if tail_bytes > 0 {
                    whole_elems.saturating_add(1)
                } else {
                    whole_elems
                };
                let mut tmp = vec![T::zeroed(); produce_elems];
                init_chunk(next_elem_offset, &mut tmp);
                next_elem_offset = next_elem_offset.saturating_add(produce_elems);
                let tmp_bytes = bytemuck::cast_slice::<T, u8>(&tmp);
                if let (Some(dst), Some(head)) =
                    (bytes.get_mut(cursor..), tmp_bytes.get(..remaining))
                {
                    dst.copy_from_slice(head);
                }
                if let Some(overflow) = tmp_bytes.get(remaining..) {
                    leftover_elem.extend_from_slice(overflow);
                }
            },
        )?;
        Ok(Self {
            buffer,
            offset_bytes: 0,
            size_bytes,
            len,
            binding_type: BindingType::Storage,
            element: PhantomData,
        })
    }

    /// Allocates a storage buffer initialised from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] on allocation failure, or [`DeviceError::Backend`] if
    /// the upload fails.
    pub fn storage_from<A: BufferAllocator + ?Sized>(
        allocator: &A,
        data: &[T],
    ) -> Result<Self, DeviceError> {
        Self::alloc_init_with_label(
            allocator,
            data.len(),
            BindingType::Storage,
            None,
            bytemuck::cast_slice(data),
        )
    }

    /// Allocates a storage buffer initialised from a raw byte image of `[T]`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if `bytes` is not a whole number of elements, and
    /// [`DeviceError::Backend`] if the upload fails.
    pub fn storage_from_bytes<A: BufferAllocator + ?Sized>(
        allocator: &A,
        bytes: &[u8],
    ) -> Result<Self, DeviceError> {
        Self::alloc_init_with_label(
            allocator,
            elements_in::<T>(bytes.len())?,
            BindingType::Storage,
            None,
            bytes,
        )
    }

    /// Allocates a uniform buffer initialised from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] on allocation failure, or [`DeviceError::Backend`] if
    /// the upload fails.
    pub fn uniform_from<A: BufferAllocator + ?Sized>(
        allocator: &A,
        data: &[T],
    ) -> Result<Self, DeviceError> {
        Self::alloc_init_with_label(
            allocator,
            data.len(),
            BindingType::Uniform,
            None,
            bytemuck::cast_slice(data),
        )
    }

    /// Wraps an already-allocated buffer as a typed view of its entire range.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if the buffer size is not a whole number of elements.
    pub fn from_raw(
        buffer: Arc<dyn DeviceBuffer>,
        binding_type: BindingType,
    ) -> Result<Self, DeviceError> {
        let size_bytes = buffer.size_bytes();
        let stride = element_size::<T>()?;
        if !size_bytes.is_multiple_of(stride) {
            return Err(DeviceError::AllocationFailed {
                size_bytes,
                reason: ERR_LEN_MISMATCH.to_owned(),
            });
        }
        let len = usize::try_from(size_bytes.div_euclid(stride)).map_err(|err| {
            DeviceError::AllocationFailed {
                size_bytes,
                reason: format!("{ERR_SIZE_OVERFLOW}: {err}"),
            }
        })?;
        Ok(Self {
            buffer,
            offset_bytes: 0,
            size_bytes,
            len,
            binding_type,
            element: PhantomData,
        })
    }

    fn alloc<A: BufferAllocator + ?Sized>(
        allocator: &A,
        len: usize,
        binding_type: BindingType,
    ) -> Result<Self, DeviceError> {
        Self::alloc_with_label(allocator, len, binding_type, None)
    }

    /// Allocates a host-visible storage buffer of `len` elements when supported by the backend
    /// (zero-copy `StorageModeShared` UMA on Apple Metal; falls back to standard storage otherwise).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] on allocation failure.
    pub fn storage_host_visible<A: BufferAllocator + ?Sized>(
        allocator: &A,
        len: usize,
    ) -> Result<Self, DeviceError> {
        let size_bytes = byte_len::<T>(len)?;
        let desc = BufferDesc {
            size_bytes,
            binding_type: BindingType::Storage,
            label: Some(core::any::type_name::<T>()),
            host_visible: true,
        };
        Ok(Self {
            buffer: allocator.alloc_buffer(&desc)?,
            offset_bytes: 0,
            size_bytes,
            len,
            binding_type: BindingType::Storage,
            element: PhantomData,
        })
    }

    fn alloc_with_label<A: BufferAllocator + ?Sized>(
        allocator: &A,
        len: usize,
        binding_type: BindingType,
        label: Option<&'static str>,
    ) -> Result<Self, DeviceError> {
        let size_bytes = byte_len::<T>(len)?;
        let desc = BufferDesc {
            size_bytes,
            binding_type,
            label: label.or_else(|| Some(core::any::type_name::<T>())),
            host_visible: false,
        };
        Ok(Self {
            buffer: allocator.alloc_buffer(&desc)?,
            offset_bytes: 0,
            size_bytes,
            len,
            binding_type,
            element: PhantomData,
        })
    }

    pub(crate) fn alloc_init_with_label<A: BufferAllocator + ?Sized>(
        allocator: &A,
        len: usize,
        binding_type: BindingType,
        label: Option<&'static str>,
        bytes: &[u8],
    ) -> Result<Self, DeviceError> {
        let size_bytes = byte_len::<T>(len)?;
        let data_len = usize_to_u64_saturated(bytes.len());
        if data_len > size_bytes {
            return Err(DeviceError::OutOfBounds {
                offset: 0,
                size: data_len,
                buffer_size: size_bytes,
            });
        }
        let desc = BufferDesc {
            size_bytes,
            binding_type,
            label: label.or_else(|| Some(core::any::type_name::<T>())),
            host_visible: false,
        };
        Ok(Self {
            buffer: allocator.alloc_buffer_init(&desc, bytes)?,
            offset_bytes: 0,
            size_bytes,
            len,
            binding_type,
            element: PhantomData,
        })
    }

    /// The number of elements this view spans.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this view spans no elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The size of this view in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// The underlying device allocation.
    #[must_use]
    pub fn device_buffer(&self) -> &Arc<dyn DeviceBuffer> {
        &self.buffer
    }

    /// Returns a host pointer to persistently mapped memory at `offset_bytes` if available.
    #[must_use]
    pub fn host_ptr(&self, offset_bytes: u64) -> Option<*mut u8> {
        if offset_bytes >= self.size_bytes {
            return None;
        }
        let total = self.offset_bytes.checked_add(offset_bytes)?;
        self.buffer.host_ptr(total)
    }

    /// Narrows this view to `range`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the resolved range leaves this view.
    pub fn try_slice(
        &self,
        range: impl RangeBounds<usize>,
    ) -> Result<TypedSlice<'_, T>, DeviceError> {
        let (start, count) = resolve(range, self.len)?;
        let start_bytes = byte_len::<T>(start)?;
        let offset_bytes = self
            .offset_bytes
            .checked_add(start_bytes)
            .ok_or_else(|| out_of_bounds(start, count, self.len))?;
        Ok(TypedSlice {
            buffer: self.buffer.as_ref(),
            offset_bytes,
            size_bytes: byte_len::<T>(count)?,
            len: count,
            binding_type: self.binding_type,
            element: PhantomData,
        })
    }

    /// Narrows this view to `range`, returning an **owned** view that shares the allocation.
    ///
    /// The borrowing counterpart is [`Self::try_slice`]. An owned sub-view lets a suballocator
    /// hand out regions without tying them to its own lifetime, which in turn lets it choose
    /// between one shared allocation and one allocation per region at runtime.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the resolved range leaves this view.
    pub fn sub_view(&self, range: impl RangeBounds<usize>) -> Result<Self, DeviceError> {
        let (start, count) = resolve(range, self.len)?;
        let start_bytes = byte_len::<T>(start)?;
        let offset_bytes = self
            .offset_bytes
            .checked_add(start_bytes)
            .ok_or_else(|| out_of_bounds(start, count, self.len))?;
        Ok(Self {
            buffer: Arc::clone(&self.buffer),
            offset_bytes,
            size_bytes: byte_len::<T>(count)?,
            len: count,
            binding_type: self.binding_type,
            element: PhantomData,
        })
    }

    /// A slice spanning the whole view.
    #[must_use]
    pub fn as_slice(&self) -> TypedSlice<'_, T> {
        TypedSlice {
            buffer: self.buffer.as_ref(),
            offset_bytes: self.offset_bytes,
            size_bytes: self.size_bytes,
            len: self.len,
            binding_type: self.binding_type,
            element: PhantomData,
        }
    }

    /// The byte offset of this view into its backing buffer.
    #[must_use]
    pub const fn offset_bytes(&self) -> u64 {
        self.offset_bytes
    }

    /// A raw byte reference spanning the whole view.
    #[must_use]
    pub fn as_buffer_ref(&self) -> BufferRef<'_> {
        BufferRef {
            buffer: self.buffer.as_ref(),
            offset_bytes: self.offset_bytes,
            len_bytes: self.size_bytes,
        }
    }

    pub(crate) fn check_range(&self, offset: usize, count: usize) -> Result<(), DeviceError> {
        let end = offset
            .checked_add(count)
            .ok_or_else(|| out_of_bounds(offset, count, self.len))?;
        if end > self.len {
            return Err(out_of_bounds(offset, count, self.len));
        }
        Ok(())
    }
}

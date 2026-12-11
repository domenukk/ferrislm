//! Device buffer abstraction, handles, descriptions, and sliced references.

#![forbid(unsafe_code)]

use core::fmt;

use crate::{
    error::DeviceError,
    layout::{BindingType, TypeLayout},
};

const SATURATED_U64: u64 = u64::MAX;

#[inline]
fn usize_to_u64_saturated(val: usize) -> u64 {
    u64::try_from(val).unwrap_or(SATURATED_U64)
}

/// A resource that can be passed to kernels or recorded in a command list.
///
/// Implemented by device-backed buffers and slices.
pub trait Binding {
    /// The descriptor type this resource binds as.
    fn binding_type(&self) -> BindingType;
    /// The underlying device buffer.
    fn buffer(&self) -> &dyn DeviceBuffer;
    /// The offset in bytes within the buffer where this binding begins.
    fn offset_bytes(&self) -> u64 {
        0
    }
    /// The size of the bound range, in bytes.
    fn size_bytes(&self) -> u64;
    /// The memory layout of one element, checked against the shader's declaration.
    fn element_layout(&self) -> &'static TypeLayout;
    /// The number of elements the resource holds.
    fn element_count(&self) -> usize;
    /// The Rust type name of one element, for diagnostics.
    fn element_type_name(&self) -> &'static str;
}

impl fmt::Debug for dyn Binding + '_ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Binding")
            .field("size_bytes", &self.size_bytes())
            .finish_non_exhaustive()
    }
}

/// A contiguous sub-range of another [`Binding`], addressed in elements.
///
/// A storage binding may be no larger than [`crate::DeviceCaps::max_storage_buffer_range`], which
/// is a hard 128 MiB on WebGPU adapters. A weight matrix above that ceiling has to be bound one
/// row block per dispatch, and this view is how a recorder expresses such a block without knowing
/// the element type: the element stride is derived from the binding being sliced.
pub struct BindingSlice<'a> {
    inner: &'a dyn Binding,
    offset_bytes: u64,
    size_bytes: u64,
    element_count: usize,
}

impl<'a> BindingSlice<'a> {
    /// Bind `count` elements of `inner`, starting at element `offset`.
    ///
    /// # Errors
    /// Returns [`DeviceError::InvalidBindingSlice`] if `inner` is empty, or
    /// [`DeviceError::OutOfBounds`] if the requested range leaves it.
    pub fn elements(
        inner: &'a dyn Binding,
        offset: usize,
        count: usize,
    ) -> Result<Self, DeviceError> {
        let stride = element_stride_bytes(inner)?;
        let end = offset
            .checked_add(count)
            .ok_or_else(|| DeviceError::InvalidBindingSlice {
                element_count: inner.element_count(),
                size_bytes: inner.size_bytes(),
                rows: count,
            })?;
        if end > inner.element_count() {
            return Err(DeviceError::OutOfBounds {
                offset: usize_to_u64_saturated(offset),
                size: usize_to_u64_saturated(count),
                buffer_size: usize_to_u64_saturated(inner.element_count()),
            });
        }
        let offset_elements = usize_to_u64_saturated(offset);
        let count_elements = usize_to_u64_saturated(count);
        let offset_bytes =
            offset_elements
                .checked_mul(stride)
                .ok_or_else(|| DeviceError::OutOfBounds {
                    offset: offset_elements,
                    size: count_elements,
                    buffer_size: inner.size_bytes(),
                })?;
        let size_bytes =
            count_elements
                .checked_mul(stride)
                .ok_or_else(|| DeviceError::OutOfBounds {
                    offset: offset_bytes,
                    size: count_elements,
                    buffer_size: inner.size_bytes(),
                })?;
        Ok(Self {
            inner,
            offset_bytes,
            size_bytes,
            element_count: count,
        })
    }

    /// Bind `row_count` whole rows of a `total_rows`-row matrix, starting at `start_row`.
    ///
    /// # Errors
    /// Returns [`DeviceError::InvalidBindingSlice`] if `inner` does not hold a whole number of
    /// equally sized rows, or [`DeviceError::OutOfBounds`] if the block leaves the binding.
    pub fn rows(
        inner: &'a dyn Binding,
        total_rows: usize,
        start_row: usize,
        row_count: usize,
    ) -> Result<Self, DeviceError> {
        let elements = inner.element_count();
        let indivisible = DeviceError::InvalidBindingSlice {
            element_count: elements,
            size_bytes: inner.size_bytes(),
            rows: total_rows,
        };
        if total_rows == 0 {
            return Err(indivisible);
        }
        let per_row = elements.div_euclid(total_rows);
        if per_row.saturating_mul(total_rows) != elements {
            return Err(indivisible);
        }
        let start_elem =
            start_row
                .checked_mul(per_row)
                .ok_or_else(|| DeviceError::OutOfBounds {
                    offset: usize_to_u64_saturated(start_row),
                    size: usize_to_u64_saturated(row_count),
                    buffer_size: usize_to_u64_saturated(total_rows),
                })?;
        let elem_count =
            row_count
                .checked_mul(per_row)
                .ok_or_else(|| DeviceError::OutOfBounds {
                    offset: usize_to_u64_saturated(start_row),
                    size: usize_to_u64_saturated(row_count),
                    buffer_size: usize_to_u64_saturated(total_rows),
                })?;
        Self::elements(inner, start_elem, elem_count)
    }
}

/// Byte size of one element of `binding`, derived from its range and element count.
fn element_stride_bytes(binding: &dyn Binding) -> Result<u64, DeviceError> {
    let count = usize_to_u64_saturated(binding.element_count());
    if count == 0 {
        return Err(DeviceError::InvalidBindingSlice {
            element_count: 0,
            size_bytes: binding.size_bytes(),
            rows: 0,
        });
    }
    Ok(binding.size_bytes().div_euclid(count))
}

impl Binding for BindingSlice<'_> {
    fn binding_type(&self) -> BindingType {
        self.inner.binding_type()
    }
    fn buffer(&self) -> &dyn DeviceBuffer {
        self.inner.buffer()
    }
    fn offset_bytes(&self) -> u64 {
        self.inner.offset_bytes().saturating_add(self.offset_bytes)
    }
    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }
    fn element_layout(&self) -> &'static TypeLayout {
        self.inner.element_layout()
    }
    fn element_count(&self) -> usize {
        self.element_count
    }
    fn element_type_name(&self) -> &'static str {
        self.inner.element_type_name()
    }
}

impl fmt::Debug for BindingSlice<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BindingSlice")
            .field("offset_bytes", &self.offset_bytes)
            .field("size_bytes", &self.size_bytes)
            .field("element_count", &self.element_count)
            .field("element_type", &self.inner.element_type_name())
            .finish()
    }
}

/// An opaque handle identifying a device buffer to a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferHandle(pub u64);

impl fmt::Display for BufferHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BufferHandle({})", self.0)
    }
}

/// Description used to allocate a new [`DeviceBuffer`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BufferDesc {
    /// Size of the buffer in bytes.
    pub size_bytes: u64,
    /// Intended binding type (Storage or Uniform).
    pub binding_type: BindingType,
    /// Optional debug label for diagnostics and telemetry.
    pub label: Option<&'static str>,
    /// Prefer persistent coherent host-visible UMA mapping (e.g. Apple Metal `StorageModeShared`
    /// under `MAPPABLE_PRIMARY_BUFFERS`) when supported by the backend.
    pub host_visible: bool,
}

impl BufferDesc {
    /// Creates a description for a storage buffer.
    #[must_use]
    pub const fn storage(size_bytes: u64) -> Self {
        Self {
            size_bytes,
            binding_type: BindingType::Storage,
            label: None,
            host_visible: false,
        }
    }

    /// Creates a description for a uniform buffer.
    #[must_use]
    pub const fn uniform(size_bytes: u64) -> Self {
        Self {
            size_bytes,
            binding_type: BindingType::Uniform,
            label: None,
            host_visible: false,
        }
    }

    /// Attaches a static debug label to this description.
    #[must_use]
    pub const fn with_label(mut self, label: &'static str) -> Self {
        self.label = Some(label);
        self
    }

    /// Requests persistent coherent host-visible UMA backing when supported by the backend.
    #[must_use]
    pub const fn with_host_visible(mut self) -> Self {
        self.host_visible = true;
        self
    }
}

/// A contiguous allocation of memory on a compute device.
pub trait DeviceBuffer: Send + Sync + fmt::Debug + 'static {
    /// Returns `self` as [`core::any::Any`] for downcasting.
    fn as_any(&self) -> &dyn core::any::Any;

    /// Returns the opaque backend-specific handle for this buffer.
    fn handle(&self) -> BufferHandle;

    /// Total size in bytes of the buffer.
    fn size_bytes(&self) -> u64;

    /// Writes data from the host into the device buffer starting at `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `offset + data.len > size_bytes`, or
    /// [`DeviceError::Backend`] if transfer fails.
    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError>;

    /// Writes multiple contiguous slices into the device buffer starting at `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the combined write exceeds `size_bytes`, or
    /// [`DeviceError::Backend`] if transfer fails.
    fn write_bytes_vectored(&self, offset: u64, slices: &[&[u8]]) -> Result<usize, DeviceError> {
        let mut cur_offset = offset;
        let mut written = 0usize;
        for &slice in slices {
            if !slice.is_empty() {
                self.write_bytes(cur_offset, slice)?;
                cur_offset = cur_offset.saturating_add(slice.len() as u64);
                written = written.saturating_add(slice.len());
            }
        }
        Ok(written)
    }

    /// Reads data from the device buffer into the host slice `out` starting at `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `offset + out.len > size_bytes`, or
    /// [`DeviceError::Backend`] if transfer fails.
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError>;

    /// Returns a host pointer to persistently mapped memory at `offset` if available.
    fn host_ptr(&self, offset: u64) -> Option<*mut u8> {
        if offset > self.size_bytes() {
            return None;
        }
        None
    }

    /// Flushes host writes in `[offset, offset + len)` to make them visible to the device on non-coherent mappings.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the underlying cache flush operation fails.
    fn flush_mapped_range(&self, _offset: u64, _len: u64) -> Result<(), DeviceError> {
        Ok(())
    }

    /// Invalidates host caches in `[offset, offset + len)` so device writes are visible to the host on non-coherent mappings.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the underlying cache invalidate operation fails.
    fn invalidate_mapped_range(&self, _offset: u64, _len: u64) -> Result<(), DeviceError> {
        Ok(())
    }

    /// Returns the underlying raw device memory handle if supported by the backend.
    fn raw_device_memory(&self) -> Option<u64> {
        None
    }

    /// Byte offset of this buffer inside a shared sub-allocation heap (`0` for standalone buffers).
    fn suballocation_offset_bytes(&self) -> u64 {
        0
    }
}

/// A borrowed slice reference into a [`DeviceBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct BufferRef<'a> {
    /// The underlying buffer.
    pub buffer: &'a dyn DeviceBuffer,
    /// Starting offset in bytes.
    pub offset_bytes: u64,
    /// Length of the slice in bytes.
    pub len_bytes: u64,
}

impl<'a> BufferRef<'a> {
    /// Creates a slice reference spanning the entire buffer.
    #[must_use]
    pub fn entire(buffer: &'a dyn DeviceBuffer) -> Self {
        Self {
            buffer,
            offset_bytes: 0,
            len_bytes: buffer.size_bytes(),
        }
    }

    /// Creates a slice reference spanning a sub-region of the buffer.
    #[must_use]
    pub const fn slice(buffer: &'a dyn DeviceBuffer, offset_bytes: u64, len_bytes: u64) -> Self {
        Self {
            buffer,
            offset_bytes,
            len_bytes,
        }
    }

    /// Creates a slice reference covering a [`Binding`].
    #[must_use]
    pub fn from_binding(binding: &'a dyn Binding) -> Self {
        Self {
            buffer: binding.buffer(),
            offset_bytes: binding.offset_bytes(),
            len_bytes: binding.size_bytes(),
        }
    }
}

impl<'a, B: Binding + ?Sized> From<&'a B> for BufferRef<'a> {
    fn from(binding: &'a B) -> Self {
        Self {
            buffer: binding.buffer(),
            offset_bytes: binding.offset_bytes(),
            len_bytes: binding.size_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_desc_constructors_set_fields() {
        let desc = BufferDesc::storage(1024).with_label("test_buf");
        assert_eq!(desc.size_bytes, 1024);
        assert_eq!(desc.binding_type, BindingType::Storage);
        assert_eq!(desc.label, Some("test_buf"));

        let uniform = BufferDesc::uniform(256);
        assert_eq!(uniform.binding_type, BindingType::Uniform);
        assert_eq!(uniform.size_bytes, 256);
    }

    #[test]
    fn buffer_handle_display() {
        let h = BufferHandle(42);
        assert_eq!(format!("{h}"), "BufferHandle(42)");
    }
}

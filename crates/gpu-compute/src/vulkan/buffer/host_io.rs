//! Host-side reads, writes, zeroing, fills, and dynamic mapped slice borrowing for Vulkan [`Buffer`].

use super::{Buffer, BufferStorage, staging};
use crate::{
    typed::MappedBorrowGuard,
    vulkan::{Error, Result, layout::ShaderType},
};

const FILL_CHUNK_BYTE_BUDGET: usize = 4_096;
const MAX_FILL_CHUNK_ELEMENTS: usize = 256;

impl<T: ShaderType + Send + Sync + 'static> Buffer<T> {
    /// Overwrites the first `data.len()` elements of the buffer with `data`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if `data.len() > self.len()`, or an error if memory
    /// mapping or staging transfer fails.
    pub fn write(&self, data: &[T]) -> Result<()> {
        self.write_at(0, data)
    }

    /// Overwrites elements starting at element `offset` with `data`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if `offset + data.len > self.len`, or an error if memory
    /// mapping fails.
    pub fn write_at(&self, offset: usize, data: &[T]) -> Result<()> {
        self.check_range(offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        let (byte_offset, byte_len) = Self::byte_range(offset, data.len())?;
        let abs_offset = self
            .offset
            .checked_add(byte_offset)
            .ok_or(Error::OutOfBounds {
                offset,
                requested: data.len(),
                len: self.len,
            })?;
        let src_bytes: &[u8] = bytemuck::cast_slice(data);

        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if mapped_ptr.is_null() {
                    return staging::staged_write_slice(
                        &self.ctx,
                        self.handle,
                        abs_offset,
                        src_bytes,
                    );
                }
                let off_usize = match usize::try_from(abs_offset) {
                    Ok(o) => o,
                    Err(err) => {
                        tracing::debug!("vulkan buffer write offset overflowed usize: {err}");
                        return Err(Error::OutOfBounds {
                            offset,
                            requested: data.len(),
                            len: self.len,
                        });
                    }
                };
                // SAFETY: `off_usize` is within the mapped allocation bounds checked above.
                let dst = unsafe { mapped_ptr.add(off_usize) };
                // Copy raw `u8` bytes so alignment of `dst` never requires `align_of::<T>()`.
                // SAFETY: `dst` points to `src_bytes.len()` valid mapped bytes and does not
                // overlap with `src_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), dst, src_bytes.len());
                }
                self.flush_standalone_range(abs_offset, byte_len)?;
            }
            BufferStorage::Suballocated { heap } => {
                heap.write_bytes(abs_offset, src_bytes)?;
            }
        }
        Ok(())
    }

    /// Overwrites buffer contents starting at byte offset 0 from raw bytes `bytes`.
    ///
    /// Does not require `bytes` to be aligned to `align_of::<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if `bytes.len > self.size_bytes`, or an error if memory
    /// mapping fails.
    pub fn write_bytes(&self, bytes: &[u8]) -> Result<()> {
        let byte_len = u64::try_from(bytes.len()).map_err(|_err| Error::AllocationTooLarge {
            elements: bytes.len(),
            element_size: 1,
        })?;
        if byte_len > self.size_bytes {
            return Err(Error::OutOfBounds {
                offset: 0,
                requested: bytes.len(),
                len: usize::try_from(self.size_bytes).unwrap_or_else(|err| {
                    tracing::debug!("size_bytes overflowed usize in write_bytes: {err}");
                    self.len
                }),
            });
        }
        if bytes.is_empty() {
            return Ok(());
        }
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if mapped_ptr.is_null() {
                    return staging::staged_write_slice(&self.ctx, self.handle, self.offset, bytes);
                }
                let off_usize = match usize::try_from(self.offset) {
                    Ok(o) => o,
                    Err(err) => {
                        tracing::debug!("vulkan buffer write_bytes offset overflowed usize: {err}");
                        return Err(Error::OutOfBounds {
                            offset: 0,
                            requested: bytes.len(),
                            len: usize::try_from(self.size_bytes).unwrap_or_else(|conv_err| {
                                tracing::debug!("size_bytes overflowed usize: {conv_err}");
                                self.len
                            }),
                        });
                    }
                };
                // SAFETY: `off_usize` is within the mapped allocation bounds checked above.
                let dst = unsafe { mapped_ptr.add(off_usize) };
                // SAFETY: ptr was mapped for requirements.size and bounds were checked above.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                }
                self.flush_standalone_range(self.offset, byte_len)?;
            }
            BufferStorage::Suballocated { heap } => {
                heap.write_bytes(self.offset, bytes)?;
            }
        }
        Ok(())
    }

    /// Fills the entire buffer with `val`.
    ///
    /// # Errors
    ///
    /// Returns an error if memory writing fails.
    pub fn fill(&self, val: T) -> Result<()> {
        self.fill_range(0..self.len, val)
    }

    /// Fills elements in `range` with `val`.
    ///
    /// Rejects inverted ranges (`range.start > range.end`) and out-of-bounds endpoints with
    /// [`Error::OutOfBounds`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if `range` is inverted or exceeds buffer bounds, or an
    /// error if memory writing fails.
    pub fn fill_range(&self, range: std::ops::Range<usize>, val: T) -> Result<()> {
        let Some(count) = range.end.checked_sub(range.start) else {
            return Err(Error::OutOfBounds {
                offset: range.start,
                requested: 0,
                len: self.len,
            });
        };
        if range.end > self.len {
            return Err(Error::OutOfBounds {
                offset: range.start,
                requested: count,
                len: self.len,
            });
        }
        if count == 0 {
            return Ok(());
        }
        let (byte_offset, byte_len) = Self::byte_range(range.start, count)?;
        let abs_offset = self
            .offset
            .checked_add(byte_offset)
            .ok_or(Error::OutOfBounds {
                offset: range.start,
                requested: count,
                len: self.len,
            })?;
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if mapped_ptr.is_null() {
                    if bytemuck::bytes_of(&val).iter().all(|&b| b == 0) {
                        return staging::staged_zero_range(
                            &self.ctx,
                            self.handle,
                            abs_offset,
                            byte_len,
                        );
                    }
                    let elem_size = size_of::<T>().max(1);
                    let chunk_cap = FILL_CHUNK_BYTE_BUDGET
                        .div_euclid(elem_size)
                        .clamp(1, MAX_FILL_CHUNK_ELEMENTS)
                        .min(count);
                    let chunk = vec![val; chunk_cap];
                    let chunk_bytes: &[u8] = bytemuck::cast_slice(&chunk);
                    let mut written = 0usize;
                    while written < count {
                        let to_write = (count - written).min(chunk_cap);
                        let (w_bytes, _) = Self::byte_range(written, to_write)?;
                        let cur_offset =
                            abs_offset
                                .checked_add(w_bytes)
                                .ok_or_else(|| Error::OutOfBounds {
                                    offset: range.start.saturating_add(written),
                                    requested: to_write,
                                    len: self.len,
                                })?;
                        let byte_count = to_write.saturating_mul(elem_size);
                        let slice = chunk_bytes.get(..byte_count).unwrap_or(chunk_bytes);
                        staging::staged_write_slice(&self.ctx, self.handle, cur_offset, slice)?;
                        written = written.saturating_add(to_write);
                    }
                    return Ok(());
                }
                let (Ok(off_usize), Ok(len_usize)) =
                    (usize::try_from(abs_offset), usize::try_from(byte_len))
                else {
                    return Err(Error::OutOfBounds {
                        offset: range.start,
                        requested: count,
                        len: self.len,
                    });
                };
                // SAFETY: `off_usize` is within the mapped allocation bounds checked above.
                let dst = unsafe { mapped_ptr.add(off_usize) };
                // SAFETY: `dst` points to `len_usize` valid mapped bytes. Use byte slice first
                // so alignment is verified before casting to `&mut [T]`.
                let dst_bytes = unsafe { std::slice::from_raw_parts_mut(dst, len_usize) };
                match bytemuck::try_cast_slice_mut::<u8, T>(dst_bytes) {
                    Ok(slice) => slice.fill(val),
                    Err(_unaligned) => {
                        let val_bytes = bytemuck::bytes_of(&val);
                        for chunk in dst_bytes.chunks_exact_mut(size_of::<T>()) {
                            chunk.copy_from_slice(val_bytes);
                        }
                    }
                }
                self.flush_standalone_range(abs_offset, byte_len)?;
            }
            BufferStorage::Suballocated { heap } => {
                if !heap.mapped_ptr.is_null()
                    && abs_offset
                        .checked_add(byte_len)
                        .is_some_and(|end| end <= heap.capacity)
                    && let (Ok(off_usize), Ok(len_usize)) =
                        (usize::try_from(abs_offset), usize::try_from(byte_len))
                {
                    // SAFETY: `[off_usize, off_usize + len_usize)` lies inside `heap`'s persistently mapped allocation.
                    let ptr = unsafe { heap.mapped_ptr.add(off_usize) };
                    // SAFETY: `ptr` is valid for `len_usize` bytes; `try_cast_slice_mut` verifies `align_of::<T>()`.
                    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len_usize) };
                    match bytemuck::try_cast_slice_mut::<u8, T>(bytes) {
                        Ok(slice) => {
                            slice.fill(val);
                            heap.flush_range(abs_offset, byte_len)?;
                            return Ok(());
                        }
                        Err(err) => {
                            tracing::trace!(%err, "unaligned suballocated fill; using chunk copy");
                        }
                    }
                }
                let elem_size = size_of::<T>().max(1);
                let chunk_cap = FILL_CHUNK_BYTE_BUDGET
                    .div_euclid(elem_size)
                    .clamp(1, MAX_FILL_CHUNK_ELEMENTS)
                    .min(count);
                let chunk = vec![val; chunk_cap];
                let chunk_bytes: &[u8] = bytemuck::cast_slice(&chunk);
                let mut written = 0usize;
                while written < count {
                    let to_write = (count - written).min(chunk_cap);
                    let byte_count = to_write.saturating_mul(elem_size);
                    let slice = chunk_bytes.get(..byte_count).unwrap_or(chunk_bytes);
                    let (w_bytes, _) = Self::byte_range(written, to_write)?;
                    let cur_offset =
                        abs_offset
                            .checked_add(w_bytes)
                            .ok_or_else(|| Error::OutOfBounds {
                                offset: range.start.saturating_add(written),
                                requested: to_write,
                                len: self.len,
                            })?;
                    heap.write_bytes(cur_offset, slice)?;
                    written = written.saturating_add(to_write);
                }
            }
        }
        Ok(())
    }

    /// Invokes `f` with a direct zero-copy `&[T]` view of the mapped host-visible GPU buffer.
    ///
    /// On both standalone and suballocated [`crate::vulkan::Heap`] host-visible buffers, borrows
    /// `mapped_ptr + self.offset` directly without allocating an intermediate `Vec<T>` (`L180.D`).
    /// Rejects overlapping calls when an active mutable borrow (`with_mut_slice`) is held.
    ///
    /// # Errors
    ///
    /// Returns an error if an overlapping mutable borrow is already active, cache invalidation
    /// fails, or staged readback of an unmapped buffer fails.
    pub fn with_slice<R>(&self, f: impl FnOnce(&[T]) -> R) -> Result<R> {
        if self.len == 0 {
            return Ok(f(&[]));
        }
        let (_byte_offset, byte_len) = Self::byte_range(0, self.len)?;
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if !mapped_ptr.is_null()
                    && let (Ok(off_usize), Ok(len_usize)) =
                        (usize::try_from(self.offset), usize::try_from(byte_len))
                {
                    // SAFETY: `off_usize..off_usize + len_usize` is within the mapped allocation bounds.
                    let ptr = unsafe { mapped_ptr.add(off_usize) }.cast_const();
                    if ptr.align_offset(align_of::<T>()) == 0 {
                        let guard = MappedBorrowGuard::acquire_shared(ptr, len_usize)
                            .map_err(|e| Error::CommandListState(e.to_string()))?;
                        self.invalidate_standalone_range(self.offset, byte_len)?;
                        // SAFETY: `ptr` is valid and aligned for `len_usize` bytes; `guard` ensures
                        // no concurrent exclusive borrow is held on overlapping bytes.
                        let bytes = unsafe { std::slice::from_raw_parts(ptr, len_usize) };
                        match bytemuck::try_cast_slice::<u8, T>(bytes) {
                            Ok(slice) => {
                                let out = f(slice);
                                drop(guard);
                                return Ok(out);
                            }
                            Err(err) => {
                                tracing::trace!(
                                    error = %err,
                                    "mapped standalone slice failed bytemuck cast; falling back to read copy"
                                );
                            }
                        }
                        drop(guard);
                    }
                }
                let vec = self.read()?;
                Ok(f(&vec))
            }
            BufferStorage::Suballocated { heap } => {
                if !heap.mapped_ptr.is_null()
                    && self
                        .offset
                        .checked_add(byte_len)
                        .is_some_and(|end| end <= heap.capacity)
                    && let (Ok(off_usize), Ok(len_usize)) =
                        (usize::try_from(self.offset), usize::try_from(byte_len))
                {
                    // SAFETY: `[off_usize, off_usize + len_usize)` lies within `heap`'s persistently mapped allocation.
                    let ptr = unsafe { heap.mapped_ptr.add(off_usize) }.cast_const();
                    if ptr.align_offset(align_of::<T>()) == 0 {
                        let guard = MappedBorrowGuard::acquire_shared(ptr, len_usize)
                            .map_err(|e| Error::CommandListState(e.to_string()))?;
                        heap.invalidate_range(self.offset, byte_len)?;
                        // SAFETY: `ptr` is valid and aligned for `len_usize` bytes; `guard` ensures
                        // no concurrent exclusive borrow is held on overlapping bytes.
                        let bytes = unsafe { std::slice::from_raw_parts(ptr, len_usize) };
                        match bytemuck::try_cast_slice::<u8, T>(bytes) {
                            Ok(slice) => {
                                let out = f(slice);
                                drop(guard);
                                return Ok(out);
                            }
                            Err(err) => {
                                tracing::trace!(
                                    error = %err,
                                    "mapped standalone slice failed bytemuck cast; falling back to read copy"
                                );
                            }
                        }
                        drop(guard);
                    }
                }
                let vec = self.read()?;
                Ok(f(&vec))
            }
        }
    }

    /// Invokes `f` with a direct zero-copy `&mut [T]` view of the mapped host-visible GPU buffer.
    ///
    /// On both standalone and suballocated [`crate::vulkan::Heap`] host-visible buffers, mutates
    /// `mapped_ptr + self.offset` directly in place with zero heap allocation or staging bounce (`L180.D`).
    /// Rejects overlapping concurrent or re-entrant borrows to prevent aliasing UB.
    ///
    /// # Errors
    ///
    /// Returns an error if an overlapping borrow is already active, cache flushing fails, or
    /// staged upload to an unmapped buffer fails.
    pub fn with_mut_slice<R>(&self, f: impl FnOnce(&mut [T]) -> R) -> Result<R> {
        if self.len == 0 {
            return Ok(f(&mut []));
        }
        let (_byte_offset, byte_len) = Self::byte_range(0, self.len)?;
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if !mapped_ptr.is_null()
                    && let (Ok(off_usize), Ok(len_usize)) =
                        (usize::try_from(self.offset), usize::try_from(byte_len))
                {
                    // SAFETY: `off_usize..off_usize + len_usize` is within the mapped allocation bounds.
                    let ptr = unsafe { mapped_ptr.add(off_usize) };
                    if ptr.align_offset(align_of::<T>()) == 0 {
                        let guard = MappedBorrowGuard::acquire_mut(ptr, len_usize)
                            .map_err(|e| Error::CommandListState(e.to_string()))?;
                        // SAFETY: `ptr` is valid and aligned for `len_usize` bytes; `guard` ensures
                        // exclusive host access over this range for the duration of `f`.
                        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len_usize) };
                        match bytemuck::try_cast_slice_mut::<u8, T>(bytes) {
                            Ok(slice) => {
                                let out = f(slice);
                                drop(guard);
                                self.flush_standalone_range(self.offset, byte_len)?;
                                return Ok(out);
                            }
                            Err(err) => {
                                tracing::trace!(
                                    error = %err,
                                    "mapped standalone slice failed mutable bytemuck cast; falling back to staged copy"
                                );
                            }
                        }
                        drop(guard);
                    }
                }
                let mut vec = vec![T::zeroed(); self.len];
                let out = f(&mut vec);
                self.write(&vec)?;
                Ok(out)
            }
            BufferStorage::Suballocated { heap } => {
                if !heap.mapped_ptr.is_null()
                    && self
                        .offset
                        .checked_add(byte_len)
                        .is_some_and(|end| end <= heap.capacity)
                    && let (Ok(off_usize), Ok(len_usize)) =
                        (usize::try_from(self.offset), usize::try_from(byte_len))
                {
                    // SAFETY: `[off_usize, off_usize + len_usize)` lies within `heap`'s persistently mapped allocation.
                    let ptr = unsafe { heap.mapped_ptr.add(off_usize) };
                    if ptr.align_offset(align_of::<T>()) == 0 {
                        let guard = MappedBorrowGuard::acquire_mut(ptr, len_usize)
                            .map_err(|e| Error::CommandListState(e.to_string()))?;
                        // SAFETY: `ptr` is valid and aligned for `len_usize` bytes; `guard` ensures
                        // exclusive host access over this range for the duration of `f`.
                        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len_usize) };
                        match bytemuck::try_cast_slice_mut::<u8, T>(bytes) {
                            Ok(slice) => {
                                let out = f(slice);
                                drop(guard);
                                heap.flush_range(self.offset, byte_len)?;
                                return Ok(out);
                            }
                            Err(err) => {
                                tracing::trace!(
                                    error = %err,
                                    "mapped heap slice failed mutable bytemuck cast; falling back to staged copy"
                                );
                            }
                        }
                        drop(guard);
                    }
                }
                let mut vec = vec![T::zeroed(); self.len];
                let out = f(&mut vec);
                heap.write_bytes(self.offset, bytemuck::cast_slice(&vec))?;
                Ok(out)
            }
        }
    }

    /// Copies the whole buffer back to the host.
    ///
    /// # Errors
    ///
    /// Returns an error if memory mapping fails or memory is not host visible.
    pub fn read(&self) -> Result<Vec<T>> {
        let mut out = vec![T::zeroed(); self.len];
        self.read_into(&mut out)?;
        Ok(out)
    }

    /// Copies `out.len` elements from the start of the buffer into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if `out.len > self.len`, or an error if memory mapping
    /// fails.
    pub fn read_into(&self, out: &mut [T]) -> Result<()> {
        self.read_into_at(0, out)
    }

    /// Copies `out.len` elements starting at element `offset` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if the range exceeds buffer bounds, or an error if memory
    /// mapping fails.
    pub fn read_into_at(&self, offset: usize, out: &mut [T]) -> Result<()> {
        self.check_range(offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        let (byte_offset, byte_len) = Self::byte_range(offset, out.len())?;
        let abs_offset = self
            .offset
            .checked_add(byte_offset)
            .ok_or(Error::OutOfBounds {
                offset,
                requested: out.len(),
                len: self.len,
            })?;
        let out_bytes: &mut [u8] = bytemuck::cast_slice_mut(out);

        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if mapped_ptr.is_null() {
                    return staging::staged_read_into(
                        &self.ctx,
                        self.handle,
                        abs_offset,
                        out_bytes,
                    );
                }
                let off_usize = match usize::try_from(abs_offset) {
                    Ok(o) => o,
                    Err(err) => {
                        tracing::debug!(
                            "vulkan buffer read_into_at offset overflowed usize: {err}"
                        );
                        return Err(Error::OutOfBounds {
                            offset,
                            requested: out.len(),
                            len: self.len,
                        });
                    }
                };
                self.invalidate_standalone_range(abs_offset, byte_len)?;
                // SAFETY: `off_usize` is within the mapped allocation bounds checked above.
                let src = unsafe { mapped_ptr.add(off_usize) };
                // Copy raw `u8` bytes so alignment of `src` never requires `align_of::<T>()`.
                // SAFETY: `src` points to `out_bytes.len()` valid mapped bytes and does not
                // overlap with `out_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src, out_bytes.as_mut_ptr(), out_bytes.len());
                }
            }
            BufferStorage::Suballocated { heap } => {
                heap.read_bytes(abs_offset, out_bytes)?;
            }
        }
        Ok(())
    }

    /// Fills the whole allocation with zero bytes.
    pub(crate) fn zero(&self) -> Result<()> {
        if self.size_bytes == 0 {
            return Ok(());
        }
        match &self.storage {
            BufferStorage::Standalone { mapped_ptr, .. } => {
                if mapped_ptr.is_null() {
                    return staging::staged_zero_range(
                        &self.ctx,
                        self.handle,
                        self.offset,
                        self.size_bytes,
                    );
                }
                let (Ok(off_usize), Ok(len_usize)) = (
                    usize::try_from(self.offset),
                    usize::try_from(self.size_bytes),
                ) else {
                    return Err(Error::OutOfBounds {
                        offset: 0,
                        requested: self.len,
                        len: self.len,
                    });
                };
                // SAFETY: `off_usize` is within the mapped allocation bounds checked above.
                let dst = unsafe { mapped_ptr.add(off_usize) };
                // Zero via `u8` pointer so `dst` alignment never assumes `align_of::<T>()`.
                // SAFETY: `dst` points to `len_usize` valid mapped bytes.
                unsafe {
                    std::ptr::write_bytes(dst, 0, len_usize);
                }
                self.flush_standalone_range(self.offset, self.size_bytes)?;
            }
            BufferStorage::Suballocated { heap } => {
                heap.zero_bytes(self.offset, self.size_bytes)?;
            }
        }
        Ok(())
    }
}

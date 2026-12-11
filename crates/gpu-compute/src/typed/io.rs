//! Host-visible I/O, checked fill, async readback, and mapped-slice borrow tracking for [`TypedBuffer`].

use std::{
    ops::Range,
    sync::{Mutex, PoisonError},
};

use super::{TypedBuffer, byte_len, out_of_bounds, usize_to_u64_saturated};
use crate::{buffer::BufferRef, device::ComputeDevice, error::DeviceError, layout::ShaderType};

/// Maximum temporary fill buffer size in bytes so `fill_range` never overflows small thread stacks
/// for giant element types.
const FILL_CHUNK_BYTE_BUDGET: usize = 4_096;
const MAX_FILL_CHUNK_ELEMENTS: usize = 1_024;

#[derive(Clone, Copy, Debug)]
struct ActiveMappedBorrow {
    id: u64,
    start: usize,
    end: usize,
    exclusive: bool,
}

struct MappedBorrowState {
    next_id: u64,
    active: Vec<ActiveMappedBorrow>,
}

static MAPPED_BORROWS: Mutex<MappedBorrowState> = Mutex::new(MappedBorrowState {
    next_id: 1,
    active: Vec::new(),
});

/// RAII dynamic borrow guard covering `[start, end)` of a mapped host pointer range so two
/// overlapping `&mut [T]` (or `&[T]` + `&mut [T]`) views can **never** alias in safe Rust
/// across clones, `sub_view`s, `from_raw` wrappers, or threads.
pub(crate) struct MappedBorrowGuard {
    id: u64,
}

impl MappedBorrowGuard {
    pub(crate) fn acquire_shared(ptr: *const u8, len_bytes: usize) -> Result<Self, DeviceError> {
        Self::acquire(ptr.addr(), len_bytes, false)
    }

    pub(crate) fn acquire_mut(ptr: *mut u8, len_bytes: usize) -> Result<Self, DeviceError> {
        Self::acquire(ptr.addr(), len_bytes, true)
    }

    fn acquire(start: usize, len_bytes: usize, exclusive: bool) -> Result<Self, DeviceError> {
        if len_bytes == 0 {
            return Ok(Self { id: 0 });
        }
        let end = start
            .checked_add(len_bytes)
            .ok_or_else(|| DeviceError::Backend {
                message: "mapped host pointer range overflows address space".to_owned(),
            })?;
        let mut state = MAPPED_BORROWS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let conflicts = state.active.iter().any(|entry| {
            let overlaps = start < entry.end && entry.start < end;
            overlaps && (exclusive || entry.exclusive)
        });
        if conflicts {
            return Err(DeviceError::Backend {
                message: if exclusive {
                    "cannot mutably borrow mapped device buffer slice: an overlapping borrow is already active".to_owned()
                } else {
                    "cannot borrow mapped device buffer slice: an overlapping mutable borrow is already active".to_owned()
                },
            });
        }
        let id = state.next_id;
        state.next_id = state.next_id.wrapping_add(1).max(1);
        state.active.push(ActiveMappedBorrow {
            id,
            start,
            end,
            exclusive,
        });
        drop(state);
        Ok(Self { id })
    }
}

impl Drop for MappedBorrowGuard {
    fn drop(&mut self) {
        if self.id == 0 {
            return;
        }
        let mut state = MAPPED_BORROWS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = state.active.iter().position(|e| e.id == self.id) {
            state.active.swap_remove(pos);
        }
    }
}

impl<T: ShaderType + Send + Sync + 'static> TypedBuffer<T> {
    /// Invokes `f` with a write-oriented `&mut [T]` slice spanning this view.
    ///
    /// On persistently mapped host-visible buffers whose backing pointer is aligned to
    /// `align_of::<T>()`, `f` receives a direct zero-copy slice into device memory and flushes
    /// non-coherent caches after `f` returns. Overlapping concurrent or re-entrant borrows are
    /// rejected with [`DeviceError::Backend`] to prevent aliasing undefined behavior.
    ///
    /// On non-mapped backends (such as WebGPU / `wgpu` or unaligned pointers), `f` receives a
    /// **freshly zeroed** staging `Vec<T>` (no prior GPU readback is performed) whose contents are
    /// then uploaded with [`Self::write`]. Callers performing read-modify-write on non-mapped
    /// buffers should call [`Self::read`], mutate the vector, and call [`Self::write`].
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if an overlapping mapped borrow is already active or if
    /// flushing/uploading to the buffer fails.
    pub fn with_mut_slice<R>(&self, f: impl FnOnce(&mut [T]) -> R) -> Result<R, DeviceError> {
        if self.len == 0 {
            return Ok(f(&mut []));
        }
        if let Some(ptr) = self.host_ptr(0)
            && let Ok(byte_len) = usize::try_from(self.size_bytes)
            && ptr.align_offset(align_of::<T>()) == 0
        {
            let guard = MappedBorrowGuard::acquire_mut(ptr, byte_len)?;
            // SAFETY: `ptr` points to `byte_len` valid mapped bytes owned by `self.buffer`,
            // aligned to `align_of::<T>()` (verified above), and `guard` guarantees no overlapping
            // shared or mutable mapped slice reference is active during `f`.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, byte_len) };
            match bytemuck::try_cast_slice_mut::<u8, T>(bytes) {
                Ok(typed_slice) => {
                    let out = f(typed_slice);
                    drop(guard);
                    self.buffer
                        .flush_mapped_range(self.offset_bytes, self.size_bytes)?;
                    return Ok(out);
                }
                Err(_unaligned) => {
                    drop(guard);
                }
            }
        }
        let mut tmp = vec![T::zeroed(); self.len];
        let out = f(&mut tmp);
        self.write(&tmp)?;
        Ok(out)
    }

    /// Explicit write-only alias for [`Self::with_mut_slice`]: initializes or overwrites the
    /// entire view via `f`, writing directly into mapped memory when available and aligned or
    /// staging through a freshly zeroed host buffer otherwise (never performing a GPU readback).
    ///
    /// # Errors
    ///
    /// As [`Self::with_mut_slice`].
    pub fn write_with<R>(&self, f: impl FnOnce(&mut [T]) -> R) -> Result<R, DeviceError> {
        self.with_mut_slice(f)
    }

    /// Invokes `f` with an immutable `&[T]` slice view of the buffer.
    ///
    /// Uses direct zero-copy mapped memory when available and properly aligned for `T`, rejecting
    /// simultaneous exclusive mapped borrows (`with_mut_slice`). Multiple overlapping shared
    /// `with_slice` borrows are permitted concurrently. Falls back to [`Self::read`] when the
    /// buffer is not host-mapped or unaligned for `T`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if an overlapping mutable mapped borrow is active or if
    /// reading from a non-mapped buffer fails.
    pub fn with_slice<R>(&self, f: impl FnOnce(&[T]) -> R) -> Result<R, DeviceError> {
        if self.len == 0 {
            return Ok(f(&[]));
        }
        if let Some(ptr) = self.host_ptr(0)
            && let Ok(byte_len) = usize::try_from(self.size_bytes)
            && ptr.cast_const().align_offset(align_of::<T>()) == 0
        {
            let guard = MappedBorrowGuard::acquire_shared(ptr.cast_const(), byte_len)?;
            self.buffer
                .invalidate_mapped_range(self.offset_bytes, self.size_bytes)?;
            // SAFETY: `ptr` points to `byte_len` valid mapped bytes owned by `self.buffer`,
            // aligned to `align_of::<T>()` (verified above), and `guard` guarantees no overlapping
            // mutable borrow is active during `f`.
            let bytes = unsafe { std::slice::from_raw_parts(ptr.cast_const(), byte_len) };
            match bytemuck::try_cast_slice::<u8, T>(bytes) {
                Ok(typed_slice) => {
                    let out = f(typed_slice);
                    drop(guard);
                    return Ok(out);
                }
                Err(_unaligned) => {
                    drop(guard);
                }
            }
        }
        let tmp = self.read()?;
        Ok(f(&tmp))
    }

    /// Overwrites the first `data.len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `data` is longer than this view, or
    /// [`DeviceError::Backend`] if the transfer fails.
    pub fn write(&self, data: &[T]) -> Result<(), DeviceError> {
        self.write_at(0, data)
    }

    /// Overwrites `data.len` elements starting at element index `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the range leaves this view, or
    /// [`DeviceError::Backend`] if the transfer fails.
    pub fn write_at(&self, offset: usize, data: &[T]) -> Result<(), DeviceError> {
        self.check_range(offset, data.len())?;
        let offset_bytes = byte_len::<T>(offset)?;
        let at = self
            .offset_bytes
            .checked_add(offset_bytes)
            .ok_or_else(|| out_of_bounds(offset, data.len(), self.len))?;
        self.buffer.write_bytes(at, bytemuck::cast_slice(data))
    }

    /// Overwrites the start of this view with a raw byte image of `[T]`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `bytes` overruns this view, or
    /// [`DeviceError::Backend`] if the transfer fails.
    pub fn write_bytes(&self, bytes: &[u8]) -> Result<(), DeviceError> {
        let len = usize_to_u64_saturated(bytes.len());
        if len > self.size_bytes {
            return Err(DeviceError::OutOfBounds {
                offset: 0,
                size: len,
                buffer_size: self.size_bytes,
            });
        }
        self.buffer.write_bytes(self.offset_bytes, bytes)
    }

    /// Reads the whole view back to the host.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the transfer fails, or
    /// [`DeviceError::UnsupportedFeature`] on backends without synchronous readback.
    pub fn read(&self) -> Result<Vec<T>, DeviceError> {
        let mut out = vec![T::zeroed(); self.len];
        self.read_into(&mut out)?;
        Ok(out)
    }

    /// Reads the whole view back to the host asynchronously (compatible with `wasm32-unknown-unknown` WebGPU).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the asynchronous staging buffer transfer fails or
    /// returns an unexpected byte length.
    // NOLINT: ComputeDevice trait reference is not Send on wasm32 WebGPU
    #[expect(
        clippy::future_not_send,
        reason = "ComputeDevice trait reference is not Send on wasm32 WebGPU"
    )]
    pub async fn read_async(&self, device: &dyn ComputeDevice) -> Result<Vec<T>, DeviceError> {
        let bytes = device
            .read_bytes_async(BufferRef {
                buffer: self.buffer.as_ref(),
                offset_bytes: self.offset_bytes,
                len_bytes: self.size_bytes,
            })
            .await?;
        let mut out = vec![T::zeroed(); self.len];
        let out_bytes = bytemuck::cast_slice_mut::<T, u8>(&mut out);
        if bytes.len() != out_bytes.len() {
            return Err(DeviceError::Backend {
                message: format!(
                    "read_bytes_async returned {} bytes, expected {} bytes",
                    bytes.len(),
                    out_bytes.len()
                ),
            });
        }
        out_bytes.copy_from_slice(&bytes);
        Ok(out)
    }

    /// Reads the first `out.len` elements into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `out` is longer than this view, or
    /// [`DeviceError::Backend`] if the transfer fails.
    pub fn read_into(&self, out: &mut [T]) -> Result<(), DeviceError> {
        self.read_into_at(0, out)
    }

    /// Reads `out.len` elements starting at element index `offset` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the range leaves this view, or
    /// [`DeviceError::Backend`] if the transfer fails.
    pub fn read_into_at(&self, offset: usize, out: &mut [T]) -> Result<(), DeviceError> {
        self.check_range(offset, out.len())?;
        let offset_bytes = byte_len::<T>(offset)?;
        let at = self
            .offset_bytes
            .checked_add(offset_bytes)
            .ok_or_else(|| out_of_bounds(offset, out.len(), self.len))?;
        self.buffer.read_bytes(at, bytemuck::cast_slice_mut(out))
    }

    /// Sets every element of the view to `val`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the transfer fails.
    pub fn fill(&self, val: T) -> Result<(), DeviceError> {
        self.fill_range(0..self.len, val)
    }

    /// Sets every element in `range` to `val`.
    ///
    /// Rejects inverted ranges (`range.start > range.end`) and out-of-bounds endpoints with
    /// [`DeviceError::OutOfBounds`].
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `range` is inverted or leaves this view, or
    /// [`DeviceError::Backend`] if the transfer fails.
    pub fn fill_range(&self, range: Range<usize>, val: T) -> Result<(), DeviceError> {
        let Some(count) = range.end.checked_sub(range.start) else {
            return Err(out_of_bounds(range.start, 0, self.len));
        };
        if range.end > self.len {
            return Err(out_of_bounds(range.start, count, self.len));
        }
        if count == 0 {
            return Ok(());
        }
        let val_bytes = bytemuck::bytes_of(&val);
        let elem_bytes = val_bytes.len();
        if elem_bytes == 0 {
            return Ok(());
        }
        if elem_bytes > FILL_CHUNK_BYTE_BUDGET {
            for idx in 0..count {
                let elem_idx = range
                    .start
                    .checked_add(idx)
                    .ok_or_else(|| out_of_bounds(range.start, count, self.len))?;
                let offset_bytes = byte_len::<T>(elem_idx)?;
                let at = self
                    .offset_bytes
                    .checked_add(offset_bytes)
                    .ok_or_else(|| out_of_bounds(elem_idx, 1, self.len))?;
                self.buffer.write_bytes(at, val_bytes)?;
            }
            return Ok(());
        }
        let chunk_cap = FILL_CHUNK_BYTE_BUDGET
            .div_euclid(elem_bytes)
            .clamp(1, MAX_FILL_CHUNK_ELEMENTS)
            .min(count);
        let mut stack_buf = [0_u8; FILL_CHUNK_BYTE_BUDGET];
        let filled_bytes = chunk_cap * elem_bytes;
        if let Some(prefix) = stack_buf.get_mut(..filled_bytes) {
            for dst_elem in prefix.chunks_exact_mut(elem_bytes) {
                dst_elem.copy_from_slice(val_bytes);
            }
        }
        let mut written = 0usize;
        while written < count {
            let batch = (count - written).min(chunk_cap);
            let elem_idx = range
                .start
                .checked_add(written)
                .ok_or_else(|| out_of_bounds(range.start, count, self.len))?;
            let offset_bytes = byte_len::<T>(elem_idx)?;
            let at = self
                .offset_bytes
                .checked_add(offset_bytes)
                .ok_or_else(|| out_of_bounds(elem_idx, batch, self.len))?;
            let batch_bytes = batch * elem_bytes;
            let slice = stack_buf.get(..batch_bytes).unwrap_or(&stack_buf);
            self.buffer.write_bytes(at, slice)?;
            written = written.saturating_add(batch);
        }
        Ok(())
    }
}

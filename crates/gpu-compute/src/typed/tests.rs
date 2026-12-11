//! Unit regression tests for `TypedBuffer` soundness, alignment, chunking, and range checks.

use core::any::Any;
use std::sync::{Arc, Mutex, PoisonError};

use super::*;
use crate::buffer::{BufferHandle, DeviceBuffer};

#[derive(Debug)]
struct MappedMockBuffer {
    handle: BufferHandle,
    data: Box<[u8]>,
    unaligned_offset: usize,
}

impl MappedMockBuffer {
    fn new(size_bytes: usize, _binding_type: BindingType, misalign: usize) -> Self {
        Self {
            handle: BufferHandle(1),
            data: vec![0u8; size_bytes.saturating_add(misalign)].into_boxed_slice(),
            unaligned_offset: misalign,
        }
    }

    fn byte_len(&self) -> usize {
        self.data.len().saturating_sub(self.unaligned_offset)
    }
}

// SAFETY: Test-only single-buffer backing where interior mutation is checked by `MappedBorrowGuard`.
unsafe impl Sync for MappedMockBuffer {}

impl DeviceBuffer for MappedMockBuffer {
    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        self.byte_len() as u64
    }

    fn host_ptr(&self, offset_bytes: u64) -> Option<*mut u8> {
        let Ok(off) = usize::try_from(offset_bytes) else {
            return None;
        };
        let len = self.byte_len();
        if off >= len {
            return None;
        }
        let base = self.data.as_ptr().cast_mut();
        // SAFETY: `unaligned_offset + off < self.data.len()`.
        Some(unsafe { base.add(self.unaligned_offset.saturating_add(off)) })
    }

    fn write_bytes(&self, offset_bytes: u64, data: &[u8]) -> Result<(), DeviceError> {
        let off = usize::try_from(offset_bytes).map_err(|_e| DeviceError::OutOfBounds {
            offset: offset_bytes,
            size: data.len() as u64,
            buffer_size: self.size_bytes(),
        })?;
        let end = off
            .checked_add(data.len())
            .ok_or_else(|| DeviceError::OutOfBounds {
                offset: offset_bytes,
                size: data.len() as u64,
                buffer_size: self.size_bytes(),
            })?;
        if end > self.byte_len() {
            return Err(DeviceError::OutOfBounds {
                offset: offset_bytes,
                size: data.len() as u64,
                buffer_size: self.size_bytes(),
            });
        }
        let base = self.data.as_ptr().cast_mut();
        // SAFETY: `unaligned_offset + off` is strictly within `self.data.len()`.
        let dst_ptr = unsafe { base.add(self.unaligned_offset.saturating_add(off)) };
        // SAFETY: Bounds checked against `self.data.len()`; non-overlapping with `data`.
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, data.len());
        }
        Ok(())
    }

    fn read_bytes(&self, offset_bytes: u64, dst: &mut [u8]) -> Result<(), DeviceError> {
        let off = usize::try_from(offset_bytes).map_err(|_e| DeviceError::OutOfBounds {
            offset: offset_bytes,
            size: dst.len() as u64,
            buffer_size: self.size_bytes(),
        })?;
        let start = self.unaligned_offset.saturating_add(off);
        let end = start
            .checked_add(dst.len())
            .ok_or_else(|| DeviceError::OutOfBounds {
                offset: offset_bytes,
                size: dst.len() as u64,
                buffer_size: self.size_bytes(),
            })?;
        let Some(slice) = self.data.get(start..end) else {
            return Err(DeviceError::OutOfBounds {
                offset: offset_bytes,
                size: dst.len() as u64,
                buffer_size: self.size_bytes(),
            });
        };
        dst.copy_from_slice(slice);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct MockAllocator {
    force_chunk_bytes: Option<usize>,
    last_sizes: Mutex<Vec<usize>>,
}

impl BufferAllocator for MockAllocator {
    fn alloc_buffer(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let len = usize::try_from(desc.size_bytes).map_err(|e| DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: e.to_string(),
        })?;
        Ok(Arc::new(MappedMockBuffer::new(len, desc.binding_type, 0)))
    }

    fn alloc_buffer_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buf = self.alloc_buffer(desc)?;
        let len = usize::try_from(desc.size_bytes).map_err(|e| DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: e.to_string(),
        })?;
        let step = self.force_chunk_bytes.unwrap_or(chunk_bytes).max(1);
        let mut staging = vec![0u8; len];
        let mut off = 0usize;
        let mut sizes = Vec::new();
        for slice in staging.chunks_mut(step) {
            let sl = slice.len();
            sizes.push(sl);
            init_chunk(off, slice);
            off = off.saturating_add(sl);
        }
        *self
            .last_sizes
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = sizes;
        buf.write_bytes(0, &staging)?;
        Ok(buf)
    }
}

#[test]
fn storage_with_chunks_handles_non_divisor_element_size_vec3() {
    // `[f32; 3]` is 12 bytes, which does NOT divide `MIN_ALLOC_INIT_CHUNK_BYTES` (4096)!
    let count = 600usize; // 7200 bytes > 4096
    let alloc = MockAllocator {
        force_chunk_bytes: None,
        last_sizes: Mutex::new(Vec::new()),
    };
    let buf = TypedBuffer::<[f32; 3]>::storage_with_chunks(&alloc, count, 1, |elem_off, slice| {
        for (i, slot) in slice.iter_mut().enumerate() {
            let v = f32::from(u16::try_from(elem_off + i).expect("small index"));
            *slot = [v, v + 0.25, v + 0.5];
        }
    })
    .expect("12-byte element chunk init must succeed without panicking");
    let got = buf.read().expect("read back");
    assert_eq!(got.len(), count);
    for (i, &val) in got.iter().enumerate() {
        let v = f32::from(u16::try_from(i).expect("small index"));
        assert_eq!(
            val.map(f32::to_bits),
            [v, v + 0.25, v + 0.5].map(f32::to_bits)
        );
    }

    // Even when a custom allocator forces a non-multiple chunk length (e.g. 4096 for 12-byte items),
    // carryover handling must still succeed accurately with zero panic.
    let weird_alloc = MockAllocator {
        force_chunk_bytes: Some(4096),
        last_sizes: Mutex::new(Vec::new()),
    };
    let buf2 =
        TypedBuffer::<[f32; 3]>::storage_with_chunks(&weird_alloc, count, 1, |elem_off, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                let v = f32::from(u16::try_from(elem_off + i).expect("small index"));
                *slot = [v, v * 2.0, v * 3.0];
            }
        })
        .expect("arbitrary unaligned byte chunk len must not panic");
    let got2 = buf2.read().expect("read back");
    for (i, &val) in got2.iter().enumerate() {
        let v = f32::from(u16::try_from(i).expect("small index"));
        assert_eq!(
            val.map(f32::to_bits),
            [v, v * 2.0, v * 3.0].map(f32::to_bits)
        );
    }
}

#[test]
fn mapped_borrow_guards_prevent_aliasing_mut_slices_but_allow_disjoint_views() {
    let raw: Arc<dyn DeviceBuffer> = Arc::new(MappedMockBuffer::new(32, BindingType::Storage, 0));
    let buf = TypedBuffer::<u32>::from_raw(raw, BindingType::Storage).expect("from_raw");
    let cloned = buf.clone();

    // Re-entrant nested `with_mut_slice` must be rejected (no double `&mut [u32]`).
    buf.with_mut_slice(|slice| {
        if let Some(first) = slice.first_mut() {
            *first = 42;
        }
        let nested_mut = cloned.with_mut_slice(|_slice| ());
        assert!(nested_mut.is_err(), "overlapping mutable borrow must fail");
        let nested_shared = cloned.with_slice(|_slice| ());
        assert!(
            nested_shared.is_err(),
            "shared borrow while mutable borrow is active must fail"
        );
    })
    .expect("outer mut borrow succeeds");

    // Multiple concurrent shared borrows on the same view are allowed.
    buf.with_slice(|outer| {
        assert_eq!(outer.first().copied(), Some(42));
        cloned
            .with_slice(|inner| {
                assert_eq!(inner.first().copied(), Some(42));
            })
            .expect("concurrent shared borrow succeeds");
        let conflict = cloned.with_mut_slice(|_slice| ());
        assert!(
            conflict.is_err(),
            "mutable borrow while shared borrow is active must fail"
        );
    })
    .expect("shared borrow succeeds");

    // Non-overlapping sub-views of the SAME backing allocation can both be mutably borrowed!
    let left = buf.sub_view(0..4).expect("left");
    let right = buf.sub_view(4..8).expect("right");
    left.with_mut_slice(|l| {
        if let Some(x) = l.first_mut() {
            *x = 111;
        }
        right
            .with_mut_slice(|r| {
                if let Some(x) = r.first_mut() {
                    *x = 222;
                }
            })
            .expect("disjoint sub-view mutable borrow must succeed");
    })
    .expect("left borrow succeeds");
    assert_eq!(buf.read().expect("read").first().copied(), Some(111));
    assert_eq!(buf.read().expect("read").get(4).copied(), Some(222));
}

#[test]
fn unaligned_mapped_pointer_falls_back_safely_without_ub() {
    // 1-byte misalignment breaks `u32` (align 4) direct cast -> must fall back to staged Vec.
    let raw: Arc<dyn DeviceBuffer> = Arc::new(MappedMockBuffer::new(16, BindingType::Storage, 1));
    let buf = TypedBuffer::<u32>::from_raw(raw, BindingType::Storage).expect("from_raw");
    buf.write_with(|dst| {
        dst.copy_from_slice(&[10, 20, 30, 40]);
    })
    .expect("write_with unaligned fallback");
    let sum = buf
        .with_slice(|s| s.iter().copied().sum::<u32>())
        .expect("with_slice unaligned fallback");
    assert_eq!(sum, 100);
}

#[test]
fn fill_range_rejects_inverted_and_oob_ranges_and_bounds_large_elements() {
    let raw: Arc<dyn DeviceBuffer> = Arc::new(MappedMockBuffer::new(32, BindingType::Storage, 0));
    let buf = TypedBuffer::<u32>::from_raw(raw, BindingType::Storage).expect("from_raw");

    // Inverted range MUST return OutOfBounds, NOT silent Ok(()).
    let (lo, hi) = (2usize, 6usize);
    let inv = buf.fill_range(std::ops::Range { start: hi, end: lo }, 7);
    assert!(matches!(inv, Err(DeviceError::OutOfBounds { .. })));

    let (oob_start, oob_end) = (1000usize, 0usize);
    let inv_oob = buf.fill_range(
        std::ops::Range {
            start: oob_start,
            end: oob_end,
        },
        7,
    );
    assert!(matches!(inv_oob, Err(DeviceError::OutOfBounds { .. })));

    // Out-of-bounds empty range past end must also fail.
    let past_end = buf.fill_range(10..10, 7);
    assert!(matches!(past_end, Err(DeviceError::OutOfBounds { .. })));

    buf.fill_range(2..5, 99).expect("valid range fill");
    assert_eq!(buf.read().expect("read"), vec![0, 0, 99, 99, 99, 0, 0, 0]);
}

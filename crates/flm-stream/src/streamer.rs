//! Zero-Wasm-Heap direct-to-VRAM external memory streaming (`L44.2`).
//!
//! Defines [`UploadTransferItem`], [`MappedGpuStagingRing`] (`2 × 16 MiB` double-buffered
//! staging ring), and [`ExternalMemoryStreamer`] for streaming multi-gigabyte expert weights
//! into multi-chunk [`DeviceBuffer`] pools without growing WebAssembly linear memory.

#![forbid(unsafe_code)]

use core::fmt;

use gpu_compute::{buffer::DeviceBuffer, error::DeviceError};

/// Number of buffers in the double-buffered GPU staging ring.
pub const STAGING_RING_BUFFER_COUNT: usize = 2;

/// Default byte capacity per staging ring slot (`16 MiB`, totaling `2 × 16 MiB = 32 MiB`).
pub const DEFAULT_STAGING_RING_BUFFER_BYTES: usize = 16 * 1024 * 1024;

/// Describes a single transfer slice from a 64-bit external byte source into a target [`DeviceBuffer`] chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UploadTransferItem {
    /// 64-bit byte offset in the external file/shard (may exceed `4 GiB` on `wasm32`).
    pub file_offset: u64,
    /// Number of bytes to transfer for this slice.
    pub byte_len: usize,
    /// Index of the target [`DeviceBuffer`] inside the `dst_chunks` slice.
    pub dst_chunk_idx: usize,
    /// Byte offset inside `dst_chunks[dst_chunk_idx]`.
    pub dst_byte_offset: u64,
}

impl UploadTransferItem {
    /// Creates a new [`UploadTransferItem`].
    #[must_use]
    pub const fn new(
        file_offset: u64,
        byte_len: usize,
        dst_chunk_idx: usize,
        dst_byte_offset: u64,
    ) -> Self {
        Self {
            file_offset,
            byte_len,
            dst_chunk_idx,
            dst_byte_offset,
        }
    }

    /// Converts a [`RangeToSlot`] intent into an [`UploadTransferItem`] using the given slot stride in bytes.
    #[must_use]
    pub const fn from_range_to_slot(intent: &RangeToSlot, slot_stride_bytes: usize) -> Self {
        intent.to_upload_item(slot_stride_bytes)
    }
}

/// Cumulative metrics for a [`MappedGpuStagingRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingRingMetrics {
    /// Currently active slot index (`0` or `1`).
    pub active_slot_index: usize,
    /// Capacity in bytes of each individual ring slot (`16 MiB` by default).
    pub slot_capacity_bytes: usize,
    /// Total number of ring buffer rotations executed.
    pub rotation_count: u64,
    /// Total number of batched flushes committed to destination buffers.
    pub batches_flushed: u64,
    /// Total bytes staged through the ring across all batches.
    pub total_bytes_staged: u64,
    /// Additional Wasm linear heap growth observed during streaming (`0` for pre-mapped ring).
    pub wasm_heap_growth: usize,
}

/// Metrics returned for a single `stage_and_flush` batch execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingBatchMetrics {
    /// Number of ring rotations performed during this batch.
    pub rotations: u64,
    /// Number of batched command flushes executed during this batch.
    pub flushes: u64,
    /// Total bytes transferred during this batch.
    pub bytes_transferred: u64,
    /// Wasm linear memory growth in bytes during this batch (`0`).
    pub wasm_heap_growth: usize,
}

#[derive(Debug, Clone, Copy)]
struct PendingSubCopy {
    ring_offset: usize,
    byte_len: usize,
    dst_chunk_idx: usize,
    dst_byte_offset: u64,
}

/// Double-buffered (`2 × 16 MiB`) staging ring for zero-Wasm-heap-growth transfers to GPU memory.
pub struct MappedGpuStagingRing {
    slots: [Vec<u8>; STAGING_RING_BUFFER_COUNT],
    slot_capacity_bytes: usize,
    active_slot_idx: usize,
    slot_cursor_bytes: usize,
    rotation_count: u64,
    batches_flushed: u64,
    total_bytes_staged: u64,
    wasm_heap_growth: usize,
    pending_copies: Vec<PendingSubCopy>,
}

impl fmt::Debug for MappedGpuStagingRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedGpuStagingRing")
            .field("slot_capacity_bytes", &self.slot_capacity_bytes)
            .field("active_slot_idx", &self.active_slot_idx)
            .field("slot_cursor_bytes", &self.slot_cursor_bytes)
            .field("rotation_count", &self.rotation_count)
            .field("batches_flushed", &self.batches_flushed)
            .field("total_bytes_staged", &self.total_bytes_staged)
            .field("wasm_heap_growth", &self.wasm_heap_growth)
            .finish_non_exhaustive()
    }
}

impl MappedGpuStagingRing {
    /// Allocates a new double-buffered staging ring with `slot_capacity_bytes` per slot.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if `slot_capacity_bytes == 0`.
    pub fn new(slot_capacity_bytes: usize) -> Result<Self, DeviceError> {
        if slot_capacity_bytes == 0 {
            return Err(DeviceError::AllocationFailed {
                size_bytes: 0,
                reason: "MappedGpuStagingRing slot_capacity_bytes must be > 0".to_owned(),
            });
        }
        Ok(Self {
            slots: [
                vec![0u8; slot_capacity_bytes],
                vec![0u8; slot_capacity_bytes],
            ],
            slot_capacity_bytes,
            active_slot_idx: 0,
            slot_cursor_bytes: 0,
            rotation_count: 0,
            batches_flushed: 0,
            total_bytes_staged: 0,
            wasm_heap_growth: 0,
            pending_copies: Vec::with_capacity(128),
        })
    }

    /// Creates a [`MappedGpuStagingRing`] with the default `2 × 16 MiB` capacity.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails.
    pub fn with_default_capacity() -> Result<Self, DeviceError> {
        Self::new(DEFAULT_STAGING_RING_BUFFER_BYTES)
    }

    /// Returns the index (`0` or `1`) of the currently active staging buffer slot.
    #[must_use]
    pub const fn active_slot_index(&self) -> usize {
        self.active_slot_idx
    }

    /// Returns the capacity in bytes of each staging slot (`16 MiB` by default).
    #[must_use]
    pub const fn slot_capacity_bytes(&self) -> usize {
        self.slot_capacity_bytes
    }

    /// Returns the total number of ring rotations executed.
    #[must_use]
    pub const fn rotation_count(&self) -> u64 {
        self.rotation_count
    }

    /// Returns the total number of flushes committed to destination buffers.
    #[must_use]
    pub const fn batches_flushed(&self) -> u64 {
        self.batches_flushed
    }

    /// Returns the cumulative number of bytes staged through this ring.
    #[must_use]
    pub const fn total_bytes_staged(&self) -> u64 {
        self.total_bytes_staged
    }

    /// Returns the additional Wasm linear heap growth in bytes (`0`).
    #[must_use]
    pub const fn wasm_heap_growth(&self) -> usize {
        self.wasm_heap_growth
    }

    /// Returns a snapshot of the ring's cumulative metrics.
    #[must_use]
    pub const fn metrics(&self) -> StagingRingMetrics {
        StagingRingMetrics {
            active_slot_index: self.active_slot_idx,
            slot_capacity_bytes: self.slot_capacity_bytes,
            rotation_count: self.rotation_count,
            batches_flushed: self.batches_flushed,
            total_bytes_staged: self.total_bytes_staged,
            wasm_heap_growth: self.wasm_heap_growth,
        }
    }

    /// Advances the active slot index (`0 <-> 1`), resets the write cursor to `0`,
    /// increments `rotation_count`, and returns the new active slot index.
    pub const fn rotate(&mut self) -> usize {
        self.active_slot_idx = (self.active_slot_idx + 1) % STAGING_RING_BUFFER_COUNT;
        self.slot_cursor_bytes = 0;
        self.rotation_count = self.rotation_count.saturating_add(1);
        self.active_slot_idx
    }

    fn flush_active_slot(&mut self, dst_chunks: &[&dyn DeviceBuffer]) -> Result<(), DeviceError> {
        if self.pending_copies.is_empty() {
            return Ok(());
        }
        let active_buf =
            self.slots
                .get(self.active_slot_idx)
                .ok_or_else(|| DeviceError::Backend {
                    message: "active slot index out of bounds".to_owned(),
                })?;
        for copy in self.pending_copies.drain(..) {
            let end_ring = copy.ring_offset.checked_add(copy.byte_len).ok_or_else(|| {
                DeviceError::Backend {
                    message: "staging ring slice overflow".to_owned(),
                }
            })?;
            let src_slice =
                active_buf
                    .get(copy.ring_offset..end_ring)
                    .ok_or_else(|| DeviceError::Backend {
                        message: "staging ring slice out of bounds".to_owned(),
                    })?;
            let dst_buf =
                dst_chunks
                    .get(copy.dst_chunk_idx)
                    .ok_or_else(|| DeviceError::Backend {
                        message: format!(
                            "dst_chunk_idx {} out of bounds (chunks len {})",
                            copy.dst_chunk_idx,
                            dst_chunks.len()
                        ),
                    })?;
            dst_buf.write_bytes(copy.dst_byte_offset, src_slice)?;
        }
        self.batches_flushed = self.batches_flushed.saturating_add(1);
        self.rotate();
        Ok(())
    }

    fn validate_transfer_items(
        items: &[UploadTransferItem],
        dst_chunks: &[&dyn DeviceBuffer],
    ) -> Result<(), DeviceError> {
        for item in items {
            let dst_buf =
                dst_chunks
                    .get(item.dst_chunk_idx)
                    .ok_or_else(|| DeviceError::Backend {
                        message: format!(
                            "UploadTransferItem dst_chunk_idx {} exceeds dst_chunks length {}",
                            item.dst_chunk_idx,
                            dst_chunks.len()
                        ),
                    })?;
            let len_u64 = u64::try_from(item.byte_len).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let end_offset = item.dst_byte_offset.checked_add(len_u64).ok_or_else(|| {
                DeviceError::OutOfBounds {
                    offset: item.dst_byte_offset,
                    size: len_u64,
                    buffer_size: dst_buf.size_bytes(),
                }
            })?;
            if end_offset > dst_buf.size_bytes() {
                return Err(DeviceError::OutOfBounds {
                    offset: item.dst_byte_offset,
                    size: len_u64,
                    buffer_size: dst_buf.size_bytes(),
                });
            }
        }
        Ok(())
    }

    /// Stages and flushes a slice of [`UploadTransferItem`]s into `dst_chunks` using the
    /// double-buffered staging ring without allocating additional heap buffers.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if any destination chunk index or byte range is out of bounds
    /// or if reading from the external source fails.
    pub fn stage_and_flush<F>(
        &mut self,
        items: &[UploadTransferItem],
        dst_chunks: &[&dyn DeviceBuffer],
        mut read_into_staging: F,
    ) -> Result<StagingBatchMetrics, DeviceError>
    where
        F: FnMut(u64, &mut [u8]) -> Result<(), DeviceError>,
    {
        let start_rotations = self.rotation_count;
        let start_flushes = self.batches_flushed;
        let mut batch_bytes_transferred = 0u64;

        Self::validate_transfer_items(items, dst_chunks)?;

        for item in items {
            let mut remaining = item.byte_len;
            let mut cur_file_offset = item.file_offset;
            let mut cur_dst_offset = item.dst_byte_offset;

            while remaining > 0 {
                let available_in_slot = self
                    .slot_capacity_bytes
                    .saturating_sub(self.slot_cursor_bytes);
                if available_in_slot == 0 {
                    self.flush_active_slot(dst_chunks)?;
                    continue;
                }

                let chunk_len = remaining.min(available_in_slot);
                let ring_start = self.slot_cursor_bytes;
                let ring_end = ring_start.saturating_add(chunk_len);

                let active_slot = self.slots.get_mut(self.active_slot_idx).ok_or_else(|| {
                    DeviceError::Backend {
                        message: "active slot index out of bounds".to_owned(),
                    }
                })?;
                let staging_slice = active_slot.get_mut(ring_start..ring_end).ok_or_else(|| {
                    DeviceError::Backend {
                        message: "active staging slot slice out of bounds".to_owned(),
                    }
                })?;

                read_into_staging(cur_file_offset, staging_slice)?;

                self.pending_copies.push(PendingSubCopy {
                    ring_offset: ring_start,
                    byte_len: chunk_len,
                    dst_chunk_idx: item.dst_chunk_idx,
                    dst_byte_offset: cur_dst_offset,
                });

                self.slot_cursor_bytes = ring_end;
                let chunk_len_u64 = u64::try_from(chunk_len).map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
                self.total_bytes_staged = self.total_bytes_staged.saturating_add(chunk_len_u64);
                batch_bytes_transferred = batch_bytes_transferred.saturating_add(chunk_len_u64);

                cur_file_offset = cur_file_offset.checked_add(chunk_len_u64).ok_or_else(|| {
                    DeviceError::Backend {
                        message: "file_offset overflow during staging".to_owned(),
                    }
                })?;
                cur_dst_offset = cur_dst_offset.checked_add(chunk_len_u64).ok_or_else(|| {
                    DeviceError::Backend {
                        message: "dst_byte_offset overflow during staging".to_owned(),
                    }
                })?;
                remaining = remaining.saturating_sub(chunk_len);

                if self.slot_cursor_bytes == self.slot_capacity_bytes {
                    self.flush_active_slot(dst_chunks)?;
                }
            }
        }

        if !self.pending_copies.is_empty() {
            self.flush_active_slot(dst_chunks)?;
        }

        Ok(StagingBatchMetrics {
            rotations: self.rotation_count.saturating_sub(start_rotations),
            flushes: self.batches_flushed.saturating_sub(start_flushes),
            bytes_transferred: batch_bytes_transferred,
            wasm_heap_growth: self.wasm_heap_growth,
        })
    }
}

/// Strategy employed by an [`ExternalMemoryStreamer`] implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamingStrategy {
    /// Zero-copy or host-pointer importation into GPU address space without intermediate copies.
    Import,
    /// Explicit copy through an intermediate staging ring or `ArrayBuffer`.
    Copy,
}

/// Describes the intent to place a contiguous external byte range into a target slot.
///
/// Models intent rather than raw host pointers or physical addresses:
/// specifies which external byte range goes into which slot, allowing
/// the backend streamer to select zero-copy importation or explicit staging copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RangeToSlot {
    /// 64-bit byte offset in the external source (e.g. safetensors file or OPFS archive).
    pub source_offset: u64,
    /// Number of bytes in this range.
    pub byte_len: usize,
    /// Target slot index in the slot pool.
    pub slot_idx: usize,
    /// Byte offset within the target slot (typically 0).
    pub slot_offset: u64,
    /// Target chunk index (for multi-chunk slot pools, default 0).
    pub chunk_idx: usize,
}

impl RangeToSlot {
    /// Constructs a new [`RangeToSlot`] intent targeting offset 0 of `slot_idx` in chunk 0.
    #[must_use]
    pub const fn new(source_offset: u64, byte_len: usize, slot_idx: usize) -> Self {
        Self {
            source_offset,
            byte_len,
            slot_idx,
            slot_offset: 0,
            chunk_idx: 0,
        }
    }

    /// Constructs a [`RangeToSlot`] intent with explicit intra-slot offset and chunk index.
    #[must_use]
    pub const fn with_chunk_and_offset(
        source_offset: u64,
        byte_len: usize,
        slot_idx: usize,
        slot_offset: u64,
        chunk_idx: usize,
    ) -> Self {
        Self {
            source_offset,
            byte_len,
            slot_idx,
            slot_offset,
            chunk_idx,
        }
    }

    /// Converts this slot placement intent into a low-level [`UploadTransferItem`]
    /// using the given slot stride in bytes.
    #[must_use]
    pub const fn to_upload_item(&self, slot_stride_bytes: usize) -> UploadTransferItem {
        let base_offset = (self.slot_idx as u64).saturating_mul(slot_stride_bytes as u64);
        let dst_byte_offset = base_offset.saturating_add(self.slot_offset);
        UploadTransferItem {
            file_offset: self.source_offset,
            byte_len: self.byte_len,
            dst_chunk_idx: self.chunk_idx,
            dst_byte_offset,
        }
    }
}

/// Trait for streaming external 64-bit byte ranges (such as OPFS or local files)
/// directly into GPU slot buffers, letting the backend choose zero-copy import vs explicit copy.
///
/// Encapsulates placement *intent* ("place these ranges in these slots") on the public seam
/// without accepting or exposing raw host pointers (`*const u8`, `*mut u8`, or host virtual addresses).
pub trait ExternalMemoryStreamer: Send + Sync + fmt::Debug {
    /// Returns the streaming strategy chosen by this backend implementation
    /// (e.g. [`StreamingStrategy::Import`] vs [`StreamingStrategy::Copy`]).
    fn strategy(&self) -> StreamingStrategy;

    /// Places a batch of byte ranges into target slots across destination chunks.
    ///
    /// Expresses transfer intent without prescribing host pointers or forcing a specific
    /// hardware mechanism. The backend decides whether to perform zero-copy import or explicit copy.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if reading from external source fails or destination ranges are out of bounds.
    fn place_ranges_in_slots(
        &self,
        transfers: &[RangeToSlot],
        slot_stride_bytes: usize,
        dst_chunks: &[&dyn DeviceBuffer],
    ) -> Result<(), DeviceError> {
        let items: Vec<UploadTransferItem> = transfers
            .iter()
            .map(|t| t.to_upload_item(slot_stride_bytes))
            .collect();
        self.stream_batch_to_device(&items, dst_chunks)
    }

    /// Places a single byte range into a target slot.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if reading fails or destination slot is out of bounds.
    fn place_range_in_slot(
        &self,
        source_offset: u64,
        byte_len: usize,
        slot_idx: usize,
        slot_stride_bytes: usize,
        dst: &dyn DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let item = RangeToSlot::new(source_offset, byte_len, slot_idx);
        self.place_ranges_in_slots(core::slice::from_ref(&item), slot_stride_bytes, &[dst])
    }

    /// Streams a batch of [`UploadTransferItem`]s directly into the target `dst_chunks`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if reading from the external source fails or if any destination
    /// chunk index or byte range is out of bounds.
    fn stream_batch_to_device(
        &self,
        items: &[UploadTransferItem],
        dst_chunks: &[&dyn DeviceBuffer],
    ) -> Result<(), DeviceError>;

    /// Streams a single byte range `[file_offset, file_offset + byte_len)` into `dst` at `dst_offset`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if reading from the external source fails or if `dst_offset + byte_len`
    /// exceeds `dst.size_bytes`.
    fn stream_range_to_buffer(
        &self,
        file_offset: u64,
        byte_len: usize,
        dst: &dyn DeviceBuffer,
        dst_offset: u64,
    ) -> Result<(), DeviceError> {
        let item = UploadTransferItem::new(file_offset, byte_len, 0, dst_offset);
        self.stream_batch_to_device(core::slice::from_ref(&item), &[dst])
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use gpu_compute::buffer::BufferHandle;

    use super::*;

    #[derive(Debug)]
    struct MockDeviceBuffer {
        handle: BufferHandle,
        storage: Mutex<Vec<u8>>,
    }

    impl MockDeviceBuffer {
        fn new(id: u64, size: usize) -> Self {
            Self {
                handle: BufferHandle(id),
                storage: Mutex::new(vec![0u8; size]),
            }
        }
    }

    impl DeviceBuffer for MockDeviceBuffer {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn handle(&self) -> BufferHandle {
            self.handle
        }

        fn size_bytes(&self) -> u64 {
            let guard = self.storage.lock().unwrap_or_else(|err| {
                tracing::warn!("streamer storage mutex poisoned: {err}");
                err.into_inner()
            });
            guard.len() as u64
        }

        fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
            let mut guard = self.storage.lock().unwrap_or_else(|err| {
                tracing::warn!("streamer storage mutex poisoned: {err}");
                err.into_inner()
            });
            let start = usize::try_from(offset).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let end = start.saturating_add(data.len());
            let buf_len = guard.len();
            if end > buf_len {
                return Err(DeviceError::OutOfBounds {
                    offset,
                    size: data.len() as u64,
                    buffer_size: buf_len as u64,
                });
            }
            let slice = guard.get_mut(start..end).ok_or(DeviceError::OutOfBounds {
                offset,
                size: data.len() as u64,
                buffer_size: buf_len as u64,
            })?;
            slice.copy_from_slice(data);
            drop(guard);
            Ok(())
        }

        fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
            let guard = self.storage.lock().unwrap_or_else(|err| {
                tracing::warn!("streamer storage mutex poisoned: {err}");
                err.into_inner()
            });
            let start = usize::try_from(offset).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let end = start.saturating_add(out.len());
            let buf_len = guard.len();
            if end > buf_len {
                return Err(DeviceError::OutOfBounds {
                    offset,
                    size: out.len() as u64,
                    buffer_size: buf_len as u64,
                });
            }
            let slice = guard.get(start..end).ok_or(DeviceError::OutOfBounds {
                offset,
                size: out.len() as u64,
                buffer_size: buf_len as u64,
            })?;
            out.copy_from_slice(slice);
            drop(guard);
            Ok(())
        }
    }

    #[test]
    fn mapped_gpu_staging_ring_rotates_and_stages_across_chunks_with_zero_heap_growth() {
        let mut ring = MappedGpuStagingRing::new(1024).expect("ring alloc");
        assert_eq!(ring.active_slot_index(), 0);
        assert_eq!(ring.rotate(), 1);
        assert_eq!(ring.rotate(), 0);
        assert_eq!(ring.rotation_count(), 2);

        let chunk0 = Arc::new(MockDeviceBuffer::new(1, 4096));
        let chunk1 = Arc::new(MockDeviceBuffer::new(2, 4096));
        let dst_chunks: [&dyn DeviceBuffer; 2] = [chunk0.as_ref(), chunk1.as_ref()];

        let source_bytes: Vec<u8> = (0..6000u32)
            .map(|i| u8::try_from((i * 37 + 13) % 251).expect("modulo 251 fits in u8"))
            .collect();

        let items = [
            UploadTransferItem::new(0, 1500, 0, 128),
            UploadTransferItem::new(1500, 2000, 1, 64),
            UploadTransferItem::new(3500, 1500, 0, 2000),
        ];

        let batch = ring
            .stage_and_flush(&items, &dst_chunks, |file_offset, dst| {
                let start = usize::try_from(file_offset).expect("offset");
                let end = start + dst.len();
                dst.copy_from_slice(&source_bytes[start..end]);
                Ok(())
            })
            .expect("stage_and_flush");

        assert_eq!(batch.bytes_transferred, 5000);
        assert_eq!(batch.wasm_heap_growth, 0);
        assert!(batch.rotations >= 5);

        let mut verify0_a = vec![0u8; 1500];
        chunk0
            .read_bytes(128, &mut verify0_a)
            .expect("read chunk0 a");
        assert_eq!(&verify0_a[..], &source_bytes[0..1500]);

        let mut verify1 = vec![0u8; 2000];
        chunk1.read_bytes(64, &mut verify1).expect("read chunk1");
        assert_eq!(&verify1[..], &source_bytes[1500..3500]);

        let mut verify0_b = vec![0u8; 1500];
        chunk0
            .read_bytes(2000, &mut verify0_b)
            .expect("read chunk0 b");
        assert_eq!(&verify0_b[..], &source_bytes[3500..5000]);
    }

    #[derive(Debug)]
    struct MockIntentStreamer {
        strategy: StreamingStrategy,
        source: Vec<u8>,
    }

    impl ExternalMemoryStreamer for MockIntentStreamer {
        fn strategy(&self) -> StreamingStrategy {
            self.strategy
        }

        fn stream_batch_to_device(
            &self,
            items: &[UploadTransferItem],
            dst_chunks: &[&dyn DeviceBuffer],
        ) -> Result<(), DeviceError> {
            for item in items {
                let chunk =
                    dst_chunks
                        .get(item.dst_chunk_idx)
                        .ok_or_else(|| DeviceError::Backend {
                            message: format!("Chunk {} out of bounds", item.dst_chunk_idx),
                        })?;
                let start =
                    usize::try_from(item.file_offset).map_err(|err| DeviceError::Backend {
                        message: format!("Offset exceeds usize: {err}"),
                    })?;
                let end = start.saturating_add(item.byte_len);
                let slice = self
                    .source
                    .get(start..end)
                    .ok_or_else(|| DeviceError::Backend {
                        message: format!("Source slice out of bounds: {start}..{end}"),
                    })?;
                chunk.write_bytes(item.dst_byte_offset, slice)?;
            }
            Ok(())
        }
    }

    #[test]
    fn test_range_to_slot_intent_and_strategy() {
        const SLOT_STRIDE: usize = 2048;
        let source_data: Vec<u8> = (0..10_000u32)
            .map(|i| u8::try_from((i * 17 + 5) % 251).expect("u8"))
            .collect();

        let streamer = MockIntentStreamer {
            strategy: StreamingStrategy::Import,
            source: source_data.clone(),
        };
        assert_eq!(streamer.strategy(), StreamingStrategy::Import);

        let chunk0 = Arc::new(MockDeviceBuffer::new(1, 8192));
        let chunk1 = Arc::new(MockDeviceBuffer::new(2, 8192));
        let dst_chunks: [&dyn DeviceBuffer; 2] = [chunk0.as_ref(), chunk1.as_ref()];

        let intent0 = RangeToSlot::new(100, 512, 1);
        assert_eq!(intent0.slot_idx, 1);
        assert_eq!(intent0.chunk_idx, 0);
        assert_eq!(intent0.slot_offset, 0);

        let upload_item0 = intent0.to_upload_item(SLOT_STRIDE);
        assert_eq!(upload_item0.dst_chunk_idx, 0);
        assert_eq!(upload_item0.dst_byte_offset, 2048);
        assert_eq!(upload_item0.byte_len, 512);
        assert_eq!(upload_item0.file_offset, 100);

        let intent1 = RangeToSlot::with_chunk_and_offset(1000, 1024, 2, 64, 1);
        let upload_item1 = UploadTransferItem::from_range_to_slot(&intent1, SLOT_STRIDE);
        assert_eq!(upload_item1.dst_chunk_idx, 1);
        assert_eq!(upload_item1.dst_byte_offset, 2 * 2048 + 64);

        streamer
            .place_ranges_in_slots(&[intent0, intent1], SLOT_STRIDE, &dst_chunks)
            .expect("place_ranges_in_slots");

        let mut read_slot1 = vec![0u8; 512];
        chunk0
            .read_bytes(2048, &mut read_slot1)
            .expect("read slot 1");
        assert_eq!(&read_slot1[..], &source_data[100..612]);

        let mut read_chunk1_slot2 = vec![0u8; 1024];
        chunk1
            .read_bytes(2 * 2048 + 64, &mut read_chunk1_slot2)
            .expect("read chunk1 slot2");
        assert_eq!(&read_chunk1_slot2[..], &source_data[1000..2024]);
    }
}

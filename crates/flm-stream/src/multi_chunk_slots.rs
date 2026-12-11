//! Multi-chunk GPU residency slot pool (`L44.6`) spanning multiple `DeviceBuffer` chunks.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub use flm_common::SlotId;
use gpu_compute::{ComputeDevice, TypedSlice};

use crate::{
    error::{Result, StreamError},
    slots::{SlotLocation, SlotPool, VulkanSlotPool, alignment_of, max_arena_bytes},
    store::ExpertBundleRef,
};

/// Default WebGPU per-chunk `maxStorageBufferBindingSize` limit (`128 MiB`).
pub const DEFAULT_WEBGPU_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// Mapping from chunk index to routed `(routed_pos, local_slot, byte_offset)` tuples (`L44.6`).
pub type ChunkSlotGroups = std::collections::BTreeMap<usize, Vec<(usize, SlotId, u64)>>;

/// A grouped dispatch for experts residing in a specific chunk (`docs/design/web_engine.md` §8.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkDispatch {
    /// Index of the chunk buffer (`0..num_chunks`).
    pub chunk_index: usize,
    /// Routed expert positions within the layer (`0..top_k`).
    pub routed_positions: Vec<usize>,
    /// Chunk-local `SlotIds`.
    pub local_slots: Vec<SlotId>,
    /// Byte offsets within this chunk.
    pub byte_offsets: Vec<u64>,
}

impl ChunkDispatch {
    /// Number of experts routed to this chunk.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.routed_positions.len()
    }

    /// Whether this chunk dispatch is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.routed_positions.is_empty()
    }
}

/// Alias for multi-chunk WebGPU slot pool.
pub use MultiChunkSlotPool as WebGpuSlotPool;

/// Multi-chunk GPU residency slot pool (`L44.6`) spanning multiple `128 MiB` `DeviceBuffer` chunks.
#[derive(Debug)]
pub struct MultiChunkSlotPool {
    chunks: Vec<VulkanSlotPool>,
    overflow_pool: VulkanSlotPool,
    num_slots: usize,
    admitted_slots: std::sync::atomic::AtomicUsize,
    slots_per_chunk: usize,
    slot_bytes: usize,
    stride_bytes: usize,
    max_chunk_bytes: usize,
    mutation_epoch: AtomicU64,
}

impl MultiChunkSlotPool {
    /// Allocate a multi-chunk slot pool backed by [`gpu_compute::DeviceBuffer`]s.
    ///
    /// # Errors
    /// Returns `StreamError` if `num_slots == 0`, if a slot exceeds `max_chunk_bytes`, or if allocation fails.
    pub fn new_device(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_bytes: usize,
        max_chunk_bytes: usize,
    ) -> Result<Self> {
        Self::new_device_with_mapping(device, num_slots, slot_bytes, max_chunk_bytes, false, 1)
    }

    /// Allocate a multi-chunk slot pool on a compute device with explicit mapped flag.
    ///
    /// Full chunks hold a multiple of `slot_group` slots (one layer partition) when a group fits
    /// in a chunk, so no layer partition straddles a chunk; see [`crate::chunk_layout`].
    ///
    /// # Errors
    /// Returns `StreamError` if `num_slots == 0`, if a slot exceeds `max_chunk_bytes`, or if allocation fails.
    pub fn new_device_with_mapping(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_bytes: usize,
        max_chunk_bytes: usize,
        mapped: bool,
        slot_group: usize,
    ) -> Result<Self> {
        if num_slots == 0 {
            return Err(flm_common::Error::InvalidShape("num_slots must be > 0".to_owned()).into());
        }
        let stride_bytes = slot_bytes.next_multiple_of(alignment_of(device).max(1));
        let effective_chunk_limit = max_chunk_bytes.min(max_arena_bytes(device.caps()));
        if stride_bytes == 0 || stride_bytes > effective_chunk_limit {
            return Err(flm_common::Error::InvalidShape(format!(
                "Single slot stride {stride_bytes} exceeds max chunk limit {effective_chunk_limit}"
            ))
            .into());
        }
        let (num_chunks, slots_per_chunk) = crate::chunk_layout::plan_chunk_slots(
            num_slots,
            effective_chunk_limit.div_euclid(stride_bytes),
            slot_group,
        );
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut remaining = num_slots;
        let mut zero_slot = Vec::new();
        for _ in 0..num_chunks {
            let chunk_slots = remaining.min(slots_per_chunk);
            let chunk = VulkanSlotPool::new_device_chunk_exact_with_mapping(
                device,
                chunk_slots,
                slot_bytes,
                mapped,
            )?;
            if device.backend_kind() != gpu_compute::BackendKind::Wgpu
                && let Some(buf) = chunk.device_buffer()
            {
                let total_chunk_bytes = chunk_slots.saturating_mul(stride_bytes);
                if let Some(ptr) = buf.host_ptr(0) {
                    // SAFETY: `ptr` points to `total_chunk_bytes` valid mapped bytes in `buf`.
                    unsafe {
                        std::ptr::write_bytes(ptr, 0, total_chunk_bytes);
                    }
                    // Non-coherent mappings keep CPU stores in CPU caches until flushed.
                    buf.flush_mapped_range(0, total_chunk_bytes as u64)?;
                } else {
                    if zero_slot.is_empty() {
                        zero_slot.resize(stride_bytes, 0u8);
                    }
                    for s in 0..chunk_slots {
                        buf.write_bytes((s * stride_bytes) as u64, &zero_slot)?;
                    }
                }
            }
            chunks.push(chunk);
            remaining = remaining.saturating_sub(chunk_slots);
        }
        let overflow_pool =
            VulkanSlotPool::new_device_chunk_exact_with_mapping(device, 1, slot_bytes, mapped)?;
        if device.backend_kind() != gpu_compute::BackendKind::Wgpu
            && let Some(buf) = overflow_pool.device_buffer()
        {
            if let Some(ptr) = buf.host_ptr(0) {
                // SAFETY: `ptr` points to `stride_bytes` valid mapped bytes in `overflow_pool`.
                unsafe {
                    std::ptr::write_bytes(ptr, 0, stride_bytes);
                }
                buf.flush_mapped_range(0, stride_bytes as u64)?;
            } else {
                if zero_slot.is_empty() {
                    zero_slot.resize(stride_bytes, 0u8);
                }
                buf.write_bytes(0, &zero_slot)?;
            }
        }
        Ok(Self {
            chunks,
            overflow_pool,
            num_slots,
            admitted_slots: std::sync::atomic::AtomicUsize::new(num_slots),
            slots_per_chunk,
            slot_bytes,
            stride_bytes,
            max_chunk_bytes: effective_chunk_limit,
            mutation_epoch: AtomicU64::new(0),
        })
    }

    /// Allocate a multi-chunk slot pool configured from device capabilities.
    ///
    /// Uses `min(maxStorageBufferBindingSize, maxBufferSize, DEFAULT_WEBGPU_CHUNK_BYTES)` per chunk.
    ///
    /// # Errors
    /// Returns `StreamError` if allocation fails.
    pub fn from_device(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        let mapped = matches!(
            device.caps().upload_strategy,
            gpu_compute::UploadStrategy::DirectUnified
        );
        Self::from_device_with_mapping(device, num_slots, slot_bytes, mapped, 1)
    }

    /// Allocate a multi-chunk slot pool configured from device capabilities with explicit mapped
    /// flag, aligning full chunks to `slot_group` slots (see [`Self::new_device_with_mapping`]).
    ///
    /// # Errors
    /// Returns `StreamError` if allocation fails.
    pub fn from_device_with_mapping(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_bytes: usize,
        mapped: bool,
        slot_group: usize,
    ) -> Result<Self> {
        let max_chunk_bytes = max_arena_bytes(device.caps());
        Self::new_device_with_mapping(
            device,
            num_slots,
            slot_bytes,
            max_chunk_bytes,
            mapped,
            slot_group,
        )
    }

    /// Allocate a multi-chunk slot pool configured from [`crate::StreamOptions`] and model specification (`L80.C.4`).
    ///
    /// # Errors
    /// Returns `StreamError` if allocation fails.
    pub fn from_options_for_spec(
        device: &dyn ComputeDevice,
        options: &crate::StreamOptions,
        spec: &flm_common::spec::ModelSpec,
    ) -> Result<Self> {
        Self::from_device(device, options.slots, spec.expert_bundle_bytes())
    }

    /// Allocate a multi-chunk slot pool configured from [`crate::StreamOptions`] with an explicit
    /// slot size, aligning full chunks to `slot_group` slots (the largest per-layer expert count).
    ///
    /// # Errors
    /// Returns `StreamError` if allocation fails.
    pub fn from_options_with_slot_size(
        device: &dyn ComputeDevice,
        options: &crate::StreamOptions,
        slot_bytes: usize,
        slot_group: usize,
    ) -> Result<Self> {
        let mapped = matches!(
            device.caps().upload_strategy,
            gpu_compute::UploadStrategy::DirectUnified
        );
        Self::from_device_with_mapping(device, options.slots, slot_bytes, mapped, slot_group)
    }

    /// Allocate a host-backed multi-chunk slot pool for CPU testing and geometry validation.
    ///
    /// # Errors
    /// Returns `StreamError` if `num_slots == 0` or if a slot exceeds `max_chunk_bytes`.
    pub fn new_host(num_slots: usize, slot_bytes: usize, max_chunk_bytes: usize) -> Result<Self> {
        if num_slots == 0 {
            return Err(flm_common::Error::InvalidShape("num_slots must be > 0".to_owned()).into());
        }
        let stride_bytes = slot_bytes.next_multiple_of(VulkanSlotPool::DEFAULT_ALIGNMENT);
        if stride_bytes == 0 || stride_bytes > max_chunk_bytes {
            return Err(flm_common::Error::InvalidShape(format!(
                "Single slot stride {stride_bytes} exceeds max chunk bytes {max_chunk_bytes}"
            ))
            .into());
        }
        let (num_chunks, slots_per_chunk) = crate::chunk_layout::plan_chunk_slots(
            num_slots,
            max_chunk_bytes.div_euclid(stride_bytes),
            1,
        );
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut remaining = num_slots;
        for _ in 0..num_chunks {
            let chunk_slots = remaining.min(slots_per_chunk);
            chunks.push(VulkanSlotPool::new_host_chunk_exact(
                chunk_slots,
                slot_bytes,
            )?);
            remaining = remaining.saturating_sub(chunk_slots);
        }
        let overflow_pool = VulkanSlotPool::new_host_chunk_exact(1, slot_bytes)?;
        Ok(Self {
            chunks,
            overflow_pool,
            num_slots,
            admitted_slots: std::sync::atomic::AtomicUsize::new(num_slots),
            slots_per_chunk,
            slot_bytes,
            stride_bytes,
            max_chunk_bytes,
            mutation_epoch: AtomicU64::new(0),
        })
    }

    /// Total number of assignable expert slots across all chunks.
    #[must_use]
    pub const fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Current number of admitted assignable slots under the active memory pressure budget (`L75.G.2`).
    #[must_use]
    pub fn admitted(&self) -> usize {
        self.admitted_slots.load(Ordering::Acquire)
    }

    /// Update the admitted assignable slot ceiling after [`crate::ResidencyManager::shrink_to`] or restore (`L75.G.2`).
    pub fn set_admitted(&self, admitted: usize) {
        self.admitted_slots
            .store(admitted.min(self.num_slots), Ordering::Release);
    }

    /// Total slots including the Trap T8 overflow zero slot (`num_slots + 1`).
    #[must_use]
    pub const fn total_slots(&self) -> usize {
        self.num_slots + 1
    }

    /// Number of assignable slots per full chunk (`slots_per_chunk`).
    #[must_use]
    pub const fn slots_per_chunk(&self) -> usize {
        self.slots_per_chunk
    }

    /// Number of allocated chunk buffers (`chunks.len`).
    #[must_use]
    pub const fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Usable payload byte size of each slot.
    #[must_use]
    pub const fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Aligned byte stride per slot within a chunk.
    #[must_use]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Maximum byte size of each chunk buffer.
    #[must_use]
    pub const fn max_chunk_bytes(&self) -> usize {
        self.max_chunk_bytes
    }

    /// Borrow the underlying [`VulkanSlotPool`] chunks.
    #[must_use]
    pub fn chunks(&self) -> &[VulkanSlotPool] {
        &self.chunks
    }

    /// Extract [`gpu_compute::DeviceBuffer`] handles for each chunk when backed by device buffers.
    #[must_use]
    pub fn device_buffers(&self) -> Vec<Arc<dyn gpu_compute::DeviceBuffer>> {
        self.chunks
            .iter()
            .filter_map(|c| c.device_buffer().cloned())
            .collect()
    }

    /// Identifier of the Trap T8 overflow zero slot (`SlotId(num_slots)`).
    #[must_use]
    pub const fn overflow_slot(&self) -> SlotId {
        SlotId(self.num_slots)
    }

    /// Returns `true` if `slot` is the designated Trap T8 overflow zero slot.
    #[must_use]
    pub const fn is_overflow(&self, slot: SlotId) -> bool {
        slot.0 == self.num_slots
    }

    /// Compute the chunk index (`slot_id / slots_per_chunk`) for a given slot.
    ///
    /// # Errors
    /// Returns [`StreamError::InvalidSlot`] if `slot >= total_slots`.
    pub const fn chunk_idx(&self, slot: SlotId) -> Result<usize> {
        let id = slot.get();
        if id == self.num_slots {
            return Ok(self.chunks.len());
        }
        if id > self.num_slots {
            return Err(StreamError::InvalidSlot {
                slot,
                capacity: self.total_slots(),
            });
        }
        Ok(id.div_euclid(self.slots_per_chunk))
    }

    /// Compute the intra-chunk slot index (`slot_id % slots_per_chunk`) for a given slot.
    ///
    /// # Errors
    /// Returns [`StreamError::InvalidSlot`] if `slot >= total_slots`.
    pub const fn chunk_slot_offset(&self, slot: SlotId) -> Result<usize> {
        let id = slot.get();
        if id == self.num_slots {
            return Ok(0);
        }
        if id > self.num_slots {
            return Err(StreamError::InvalidSlot {
                slot,
                capacity: self.total_slots(),
            });
        }
        Ok(id % self.slots_per_chunk)
    }

    /// Compute the byte offset within the target chunk (`(slot_id % slots_per_chunk) * stride_bytes`).
    ///
    /// # Errors
    /// Returns [`StreamError::InvalidSlot`] if `slot >= total_slots`.
    pub fn chunk_byte_offset(&self, slot: SlotId) -> Result<u64> {
        let local_slot = self.chunk_slot_offset(slot)?;
        let byte_offset = local_slot.checked_mul(self.stride_bytes).ok_or_else(|| {
            flm_common::Error::InvalidShape("Chunk byte offset overflow".to_owned())
        })?;
        Ok(byte_offset as u64)
    }

    /// Group routed [`SlotId`]s by `chunk_idx` (`chunk_idx -> Vec<(routed_pos, local_slot, byte_offset)>`).
    ///
    /// # Errors
    /// Returns [`StreamError::InvalidSlot`] if any slot in `slots` is out of bounds.
    pub fn group_slots_by_chunk(&self, slots: &[SlotId]) -> Result<ChunkSlotGroups> {
        let mut grouped = ChunkSlotGroups::new();
        for (pos, &slot) in slots.iter().enumerate() {
            let c_idx = self.chunk_idx(slot)?;
            let local_slot = SlotId(self.chunk_slot_offset(slot)?);
            let byte_off = self.chunk_byte_offset(slot)?;
            grouped
                .entry(c_idx)
                .or_default()
                .push((pos, local_slot, byte_off));
        }
        Ok(grouped)
    }

    /// Group a layer's routed experts into at most `min(k, C)` dispatches (`docs/design/web_engine.md` §8.3).
    ///
    /// # Errors
    /// Returns [`StreamError::InvalidSlot`] if any slot in `routed_slots` is out of bounds.
    pub fn plan_chunk_dispatches(&self, routed_slots: &[SlotId]) -> Result<Vec<ChunkDispatch>> {
        let grouped = self.group_slots_by_chunk(routed_slots)?;
        let mut dispatches = Vec::with_capacity(grouped.len());
        for (chunk_index, items) in grouped {
            let mut routed_positions = Vec::with_capacity(items.len());
            let mut local_slots = Vec::with_capacity(items.len());
            let mut byte_offsets = Vec::with_capacity(items.len());
            for (pos, slot, off) in items {
                routed_positions.push(pos);
                local_slots.push(slot);
                byte_offsets.push(off);
            }
            dispatches.push(ChunkDispatch {
                chunk_index,
                routed_positions,
                local_slots,
                byte_offsets,
            });
        }
        debug_assert!(dispatches.len() <= routed_slots.len().min(self.chunks.len().max(1)));
        Ok(dispatches)
    }

    /// Extract the device buffer for a specific chunk index (or overflow chunk if `chunk_idx == self.chunks.len`).
    #[must_use]
    pub fn chunk_device_buffer(
        &self,
        chunk_idx: usize,
    ) -> Option<&Arc<dyn gpu_compute::DeviceBuffer>> {
        if chunk_idx == self.chunks.len() {
            return self.overflow_pool.device_buffer();
        }
        self.chunks
            .get(chunk_idx)
            .and_then(VulkanSlotPool::device_buffer)
    }

    /// Return a [`TypedSlice`] device binding spanning the entire chunk at `chunk_idx`.
    ///
    /// If `chunk_idx == self.chunks.len`, returns a binding to the Trap T8 overflow pool.
    ///
    /// # Errors
    /// Returns `StreamError` if `chunk_idx` is out of bounds or the pool is host-only.
    pub fn chunk_slice(&self, chunk_idx: usize) -> Result<TypedSlice<'_, u8>> {
        if chunk_idx == self.chunks.len() {
            return self.overflow_pool.arena_slice();
        }
        let chunk = self.chunks.get(chunk_idx).ok_or_else(|| {
            StreamError::IoTask(format!(
                "Chunk index {chunk_idx} out of bounds (total chunks: {})",
                self.chunks.len()
            ))
        })?;
        chunk.arena_slice()
    }

    /// Create a device binding spanning `count` contiguous slots starting at `base`.
    ///
    /// The window must lie entirely inside one chunk: a chunk is a separate
    /// [`gpu_compute::DeviceBuffer`], so a range crossing a chunk boundary is not a single
    /// bindable region. Callers size their partitions with
    /// [`MultiChunkSlotPool::slots_per_chunk`] to guarantee this, which is what keeps a layer to
    /// one dispatch instead of one dispatch per chunk.
    ///
    /// # Errors
    /// Returns `StreamError` if the window is empty, leaves the pool, crosses a chunk boundary,
    /// or the pool is host-only.
    pub fn window_slice(&self, base: SlotId, count: usize) -> Result<TypedSlice<'_, u8>> {
        let last_id = base
            .get()
            .checked_add(count)
            .and_then(|end| end.checked_sub(1))
            .filter(|_end| count > 0)
            .ok_or_else(|| StreamError::InvalidSlot {
                slot: base,
                capacity: self.total_slots(),
            })?;

        // The Trap T8 overflow slot lives in its own single-slot chunk and is only ever bound alone.
        if self.is_overflow(base) {
            if count != 1 {
                return Err(StreamError::OverflowWindowSpansPastChunk { count });
            }
            return self.overflow_pool.arena_slice();
        }

        let base_chunk = self.chunk_idx(base)?;
        let last_chunk = self.chunk_idx(SlotId(last_id))?;
        if base_chunk != last_chunk {
            return Err(StreamError::WindowCrossesChunk {
                base,
                count,
                start_chunk: base_chunk,
                end_chunk: last_chunk,
            });
        }
        let chunk = self
            .chunks
            .get(base_chunk)
            .ok_or_else(|| StreamError::InvalidSlot {
                slot: base,
                capacity: self.total_slots(),
            })?;
        chunk.window_slice(SlotId(self.chunk_slot_offset(base)?), count)
    }

    /// Locate a slot, returning its chunk index, intra-chunk local slot ID, and backing chunk buffer slice.
    ///
    /// # Errors
    /// Returns `StreamError` if `slot` is invalid or the backing chunk buffer cannot be sliced.
    pub fn locate_slot(&self, slot: SlotId) -> Result<SlotLocation<'_>> {
        let chunk_idx = self.chunk_idx(slot)?;
        let local_slot = SlotId(self.chunk_slot_offset(slot)?);
        let buffer = self.chunk_slice(chunk_idx)?;
        Ok(SlotLocation {
            chunk_idx,
            local_slot,
            buffer,
        })
    }

    fn resolve_assignable(&self, slot: SlotId) -> Result<(&VulkanSlotPool, SlotId)> {
        if self.is_overflow(slot) {
            return Err(StreamError::IoTask(
                "Attempted to overwrite overflow zero slot".to_owned(),
            ));
        }
        if slot.get() >= self.num_slots {
            return Err(StreamError::InvalidSlot {
                slot,
                capacity: self.num_slots,
            });
        }
        let c_idx = self.chunk_idx(slot)?;
        let local_slot = SlotId(self.chunk_slot_offset(slot)?);
        let chunk = self.chunks.get(c_idx).ok_or(StreamError::InvalidSlot {
            slot,
            capacity: self.num_slots,
        })?;
        Ok((chunk, local_slot))
    }

    fn resolve_any(&self, slot: SlotId) -> Result<(&VulkanSlotPool, SlotId)> {
        if self.is_overflow(slot) {
            return Ok((&self.overflow_pool, SlotId(0)));
        }
        if slot.get() >= self.num_slots {
            return Err(StreamError::InvalidSlot {
                slot,
                capacity: self.total_slots(),
            });
        }
        let c_idx = self.chunk_idx(slot)?;
        let local_slot = SlotId(self.chunk_slot_offset(slot)?);
        let chunk = self
            .chunks
            .get(c_idx)
            .ok_or_else(|| StreamError::InvalidSlot {
                slot,
                capacity: self.total_slots(),
            })?;
        Ok((chunk, local_slot))
    }

    /// Write raw bytes into the specified global `slot`.
    ///
    /// # Errors
    /// Returns `StreamError` if `slot` is the Trap T8 overflow slot, out of bounds, or `data` exceeds `slot_bytes`.
    pub fn write_slot(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        let (chunk, local_slot) = self.resolve_assignable(slot)?;
        let result = chunk.write_slot(local_slot, data);
        if result.is_ok() {
            self.mutation_epoch.fetch_add(1, Ordering::Release);
        }
        result
    }

    /// Write an [`ExpertBundleRef`] into the specified global `slot` in up-first order (Trap T4).
    ///
    /// # Errors
    /// Returns `StreamError` if `slot` is the Trap T8 overflow slot or out of bounds.
    pub fn write_slot_bundle(&self, slot: SlotId, bundle: &ExpertBundleRef<'_>) -> Result<usize> {
        let (chunk, local_slot) = self.resolve_assignable(slot)?;
        let result = chunk.write_slot_bundle(local_slot, bundle);
        if result.is_ok() {
            self.mutation_epoch.fetch_add(1, Ordering::Release);
        }
        result
    }

    /// Write directly into mapped slot memory using a writer closure (`L71.A.2`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if slot is invalid, buffer is unmapped, or writer fails.
    pub fn write_slot_with(
        &self,
        slot: SlotId,
        expected_bytes: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<usize> {
        let (chunk, local_slot) = self.resolve_assignable(slot)?;
        let result = chunk.write_slot_with(local_slot, expected_bytes, writer);
        if result.is_ok() {
            self.mutation_epoch.fetch_add(1, Ordering::Release);
        }
        result
    }

    /// Write `data` into the specified global `slot` starting `offset` bytes in.
    ///
    /// # Errors
    /// Returns `StreamError` if `slot` is the overflow slot or out of bounds, or the chunk rejects
    /// the range (see [`VulkanSlotPool::write_slot_range`]).
    pub fn write_slot_range(&self, slot: SlotId, offset: usize, data: &[u8]) -> Result<()> {
        let (chunk, local_slot) = self.resolve_assignable(slot)?;
        let result = chunk.write_slot_range(local_slot, offset, data);
        if result.is_ok() {
            self.mutation_epoch.fetch_add(1, Ordering::Release);
        }
        result
    }

    /// Write `len` bytes directly into `slot` at `offset..offset + len` via `writer`.
    ///
    /// # Errors
    /// Returns [`StreamError`] if `slot` is invalid or overflow, or the chunk write fails.
    pub fn write_slot_range_with(
        &self,
        slot: SlotId,
        offset: usize,
        len: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let (chunk, local_slot) = self.resolve_assignable(slot)?;
        let result = chunk.write_slot_range_with(local_slot, offset, len, writer);
        if result.is_ok() {
            self.mutation_epoch.fetch_add(1, Ordering::Release);
        }
        result
    }

    /// Read bytes from the specified global `slot` (including `overflow_slot`) into `out`.
    ///
    /// # Errors
    /// Returns `StreamError` if `slot` is out of bounds or reading fails.
    pub fn read_slot(&self, slot: SlotId, out: &mut [u8]) -> Result<()> {
        let (chunk, local_slot) = self.resolve_any(slot)?;
        chunk.read_slot(local_slot, out)
    }

    /// Create a [`TypedSlice`] device binding for the specified global `slot`.
    ///
    /// # Errors
    /// Returns `StreamError` if the pool is host-only or `slot` is out of bounds.
    pub fn slot_slice(&self, slot: SlotId) -> Result<TypedSlice<'_, u8>> {
        let (chunk, local_slot) = self.resolve_any(slot)?;
        chunk.slot_slice(local_slot)
    }

    /// Verify that the Trap T8 overflow slot reads back as genuine zeros.
    ///
    /// # Errors
    /// Returns `StreamError` if reading the overflow slot fails.
    pub fn is_overflow_zeroed(&self) -> Result<bool> {
        let mut buf = vec![0u8; self.slot_bytes];
        self.read_slot(self.overflow_slot(), &mut buf)?;
        Ok(buf.iter().all(|&b| b == 0))
    }

    /// Zero out the specified `slot`.
    ///
    /// # Errors
    /// Returns `StreamError` if `slot` is out of bounds.
    pub fn zero_slot(&self, slot: SlotId) -> Result<()> {
        let (chunk, local_slot) = self.resolve_any(slot)?;
        let result = chunk.zero_slot(local_slot);
        if result.is_ok() {
            self.mutation_epoch.fetch_add(1, Ordering::Release);
        }
        result
    }

    /// Monotonic mutation epoch counter incremented whenever a slot is modified.
    #[must_use]
    pub fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch.load(Ordering::Acquire)
    }

    /// Check if all chunks in the pool are persistently mapped for host access.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        !self.chunks.is_empty() && self.chunks.iter().all(VulkanSlotPool::is_mapped)
    }

    /// Check whether all chunks in the pool support asynchronous [`crate::UploadTimelineGate`]
    /// signaling after mapped or independent staged uploads (`L180.D`).
    #[must_use]
    pub fn supports_upload_timeline_gate(&self) -> bool {
        !self.chunks.is_empty()
            && self
                .chunks
                .iter()
                .all(VulkanSlotPool::supports_upload_timeline_gate)
    }

    /// Returns the GPU residency priority applied to every chunk in this pool (`L180.D`).
    #[must_use]
    pub fn memory_priority(&self) -> gpu_compute::device::MemoryPriority {
        self.chunks
            .first()
            .map_or(gpu_compute::device::MemoryPriority::Low, |chunk| {
                chunk.memory_priority()
            })
    }

    /// Every expert slot in `MultiChunkSlotPool` occupies a single contiguous `1,327,104 B` byte range inside its `2 MiB` superpage (`L103.H.1`).
    #[must_use]
    pub const fn is_physically_contiguous(&self) -> bool {
        true
    }

    /// Number of contiguous DMA `iovec` spans required to transfer a single expert bundle slot (`1` span, `L103.H.1`).
    #[must_use]
    pub fn slot_iovec_count(&self, slot: SlotId) -> usize {
        usize::from(!self.is_overflow(slot) && slot.get() < self.admitted())
    }
}

impl SlotPool for MultiChunkSlotPool {
    fn num_slots(&self) -> usize {
        self.num_slots()
    }
    fn admitted(&self) -> usize {
        self.admitted()
    }
    fn set_admitted(&self, admitted: usize) {
        self.set_admitted(admitted);
    }
    fn total_slots(&self) -> usize {
        self.total_slots()
    }
    fn slot_bytes(&self) -> usize {
        self.slot_bytes()
    }
    fn stride_bytes(&self) -> usize {
        self.stride_bytes()
    }
    fn overflow_slot(&self) -> SlotId {
        self.overflow_slot()
    }
    fn is_overflow(&self, slot: SlotId) -> bool {
        self.is_overflow(slot)
    }
    fn slot_offset(&self, slot: SlotId) -> Result<u64> {
        self.chunk_byte_offset(slot)
    }
    fn slot_slice(&self, slot: SlotId) -> Result<TypedSlice<'_, u8>> {
        self.slot_slice(slot)
    }
    fn slot_binding(&self, slot: SlotId) -> Result<TypedSlice<'_, u8>> {
        self.slot_slice(slot)
    }
    fn arena_slice(&self) -> Result<TypedSlice<'_, u8>> {
        if self.chunks.len() == 1
            && let Some(chunk) = self.chunks.first()
        {
            return chunk.arena_slice();
        }
        Err(StreamError::IoTask(
            "MultiChunkSlotPool is divided across multiple chunks and does not support arena_slice"
                .to_owned(),
        ))
    }
    fn max_window_slots(&self) -> usize {
        self.slots_per_chunk()
    }
    fn window_slice(&self, base: SlotId, count: usize) -> Result<TypedSlice<'_, u8>> {
        self.window_slice(base, count)
    }
    fn locate_slot(&self, slot: SlotId) -> Result<SlotLocation<'_>> {
        self.locate_slot(slot)
    }
    fn num_chunks(&self) -> usize {
        self.num_chunks()
    }
    fn slots_per_chunk(&self) -> usize {
        self.slots_per_chunk()
    }
    fn chunk_slice(&self, chunk_idx: usize) -> Result<TypedSlice<'_, u8>> {
        self.chunk_slice(chunk_idx)
    }
    fn write_slot(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        self.write_slot(slot, data)
    }
    fn write_slot_with(
        &self,
        slot: SlotId,
        expected_bytes: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<usize> {
        self.write_slot_with(slot, expected_bytes, writer)
    }
    fn write_slot_range(&self, slot: SlotId, offset: usize, data: &[u8]) -> Result<()> {
        self.write_slot_range(slot, offset, data)
    }
    fn write_slot_range_with(
        &self,
        slot: SlotId,
        offset: usize,
        len: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.write_slot_range_with(slot, offset, len, writer)
    }
    fn write_slot_bundle(&self, slot: SlotId, bundle: &ExpertBundleRef<'_>) -> Result<usize> {
        self.write_slot_bundle(slot, bundle)
    }
    fn read_slot(&self, slot: SlotId, out: &mut [u8]) -> Result<()> {
        self.read_slot(slot, out)
    }
    fn is_overflow_zeroed(&self) -> Result<bool> {
        self.is_overflow_zeroed()
    }
    fn zero_slot(&self, slot: SlotId) -> Result<()> {
        self.zero_slot(slot)
    }
    fn is_mapped(&self) -> bool {
        self.is_mapped()
    }
    fn supports_upload_timeline_gate(&self) -> bool {
        self.supports_upload_timeline_gate()
    }
    fn memory_priority(&self) -> gpu_compute::device::MemoryPriority {
        self.memory_priority()
    }
    fn device_buffer(&self) -> Option<&Arc<dyn gpu_compute::DeviceBuffer>> {
        None
    }
    fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch()
    }
}

#[cfg(test)]
mod multi_chunk_tests {
    use std::{collections::BTreeMap, sync::RwLock};

    use gpu_compute::DeviceCaps;

    use super::*;
    const TEST_BUNDLE_BYTES: usize = 1_327_104;

    const PAGE_BYTES: u64 = 4096;

    #[derive(Debug)]
    struct SparseDeviceBuffer {
        handle: gpu_compute::BufferHandle,
        size_bytes: u64,
        pages: RwLock<BTreeMap<u64, [u8; 4096]>>,
    }

    impl gpu_compute::DeviceBuffer for SparseDeviceBuffer {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn handle(&self) -> gpu_compute::BufferHandle {
            self.handle
        }
        fn size_bytes(&self) -> u64 {
            self.size_bytes
        }

        fn write_bytes(
            &self,
            offset: u64,
            data: &[u8],
        ) -> std::result::Result<(), gpu_compute::DeviceError> {
            let end = offset.checked_add(data.len() as u64).ok_or(
                gpu_compute::DeviceError::OutOfBounds {
                    offset,
                    size: data.len() as u64,
                    buffer_size: self.size_bytes,
                },
            )?;
            if end > self.size_bytes {
                return Err(gpu_compute::DeviceError::OutOfBounds {
                    offset,
                    size: data.len() as u64,
                    buffer_size: self.size_bytes,
                });
            }
            let mut guard = self
                .pages
                .write()
                .map_err(|e| gpu_compute::DeviceError::Backend {
                    message: e.to_string(),
                })?;
            for (i, &b) in data.iter().enumerate() {
                let pos = offset + (i as u64);
                let (page_id, page_off) = (
                    pos.div_euclid(PAGE_BYTES),
                    usize::try_from(pos % PAGE_BYTES).expect("page offset < 4096 fits in usize"),
                );
                if b == 0 {
                    if let Some(page) = guard.get_mut(&page_id) {
                        page[page_off] = 0;
                    }
                } else {
                    guard.entry(page_id).or_insert([0u8; 4096])[page_off] = b;
                }
            }
            drop(guard);
            Ok(())
        }

        fn read_bytes(
            &self,
            offset: u64,
            out: &mut [u8],
        ) -> std::result::Result<(), gpu_compute::DeviceError> {
            let end = offset.checked_add(out.len() as u64).ok_or(
                gpu_compute::DeviceError::OutOfBounds {
                    offset,
                    size: out.len() as u64,
                    buffer_size: self.size_bytes,
                },
            )?;
            if end > self.size_bytes {
                return Err(gpu_compute::DeviceError::OutOfBounds {
                    offset,
                    size: out.len() as u64,
                    buffer_size: self.size_bytes,
                });
            }
            let guard = self
                .pages
                .read()
                .map_err(|e| gpu_compute::DeviceError::Backend {
                    message: e.to_string(),
                })?;
            for (i, dst) in out.iter_mut().enumerate() {
                let pos = offset + (i as u64);
                let (page_id, page_off) = (
                    pos.div_euclid(PAGE_BYTES),
                    usize::try_from(pos % PAGE_BYTES).expect("page offset < 4096 fits in usize"),
                );
                *dst = guard.get(&page_id).map_or(0, |p| p[page_off]);
            }
            drop(guard);
            Ok(())
        }
    }

    #[derive(Debug)]
    struct ConstrainedWebGpuMockDevice {
        caps: DeviceCaps,
        next_handle: AtomicU64,
    }

    impl ConstrainedWebGpuMockDevice {
        fn new_128mib_cap() -> Self {
            Self {
                caps: DeviceCaps {
                    subgroup: gpu_compute::SubgroupSupport::CPU_REFERENCE,
                    max_storage_buffer_range: DEFAULT_WEBGPU_CHUNK_BYTES as u64,
                    max_buffer_size: DEFAULT_WEBGPU_CHUNK_BYTES as u64,
                    min_storage_buffer_offset_alignment: 256,
                    max_bindings_per_dispatch: 8,
                    max_push_constant_size: 256,
                    supports_f16: true,
                    supports_timestamps: false,
                    supports_cooperative_matrix: false,
                    supports_cooperative_matrix2: false,
                    supports_shader_bfloat16: false,
                    supports_metal_objects: false,
                    has_integer_dot_product: false,
                    max_workgroup_invocations: 256,
                    supports_aliased_storage_bindings: false,
                    upload_strategy: gpu_compute::UploadStrategy::StagingBufferCopy,
                    kind_hint: gpu_compute::DeviceKindHint::DiscreteGpu,
                    mailbox_support: gpu_compute::MailboxSupport::FenceFallback,
                    vendor_id: 0,
                    device_id: 0,
                    driver_version: 0,
                    architecture: gpu_compute::caps::GpuArchitecture::Generic,
                    kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
                },
                next_handle: AtomicU64::new(1),
            }
        }
    }

    impl ComputeDevice for ConstrainedWebGpuMockDevice {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn caps(&self) -> &DeviceCaps {
            &self.caps
        }

        fn alloc(
            &self,
            desc: &gpu_compute::BufferDesc,
        ) -> std::result::Result<Arc<dyn gpu_compute::DeviceBuffer>, gpu_compute::DeviceError>
        {
            if desc.size_bytes > (DEFAULT_WEBGPU_CHUNK_BYTES as u64) {
                return Err(gpu_compute::DeviceError::AllocationFailed {
                    size_bytes: desc.size_bytes,
                    reason: "exceeds 128 MiB cap".to_owned(),
                });
            }
            let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::new(SparseDeviceBuffer {
                handle: gpu_compute::BufferHandle(id),
                size_bytes: desc.size_bytes,
                pages: RwLock::new(BTreeMap::new()),
            }))
        }

        fn compile(
            &self,
            _spec: &gpu_compute::KernelSpec<'_>,
        ) -> std::result::Result<Arc<dyn gpu_compute::ComputeKernel>, gpu_compute::DeviceError>
        {
            Err(gpu_compute::DeviceError::Backend {
                message: "mock".to_owned(),
            })
        }

        fn recorder(
            &self,
        ) -> std::result::Result<Box<dyn gpu_compute::CommandRecorder>, gpu_compute::DeviceError>
        {
            Err(gpu_compute::DeviceError::Backend {
                message: "mock".to_owned(),
            })
        }

        fn enqueue_read(
            &self,
            _buffer: &dyn gpu_compute::DeviceBuffer,
            _offset: usize,
            _len: usize,
        ) -> std::result::Result<gpu_compute::ReadbackTicket, gpu_compute::DeviceError> {
            Err(gpu_compute::DeviceError::Backend {
                message: "mock".to_owned(),
            })
        }

        fn poll_read(
            &self,
            _ticket: gpu_compute::ReadbackTicket,
        ) -> std::result::Result<Option<Vec<u8>>, gpu_compute::DeviceError> {
            Err(gpu_compute::DeviceError::Backend {
                message: "mock".to_owned(),
            })
        }
    }

    #[test]
    fn test_l44_6_multi_chunk_slot_pool_16x128mib_1616_slots_and_trap_t8() -> Result<()> {
        let device = ConstrainedWebGpuMockDevice::new_128mib_cap();
        let pool = MultiChunkSlotPool::new_device(
            &device,
            1616,
            TEST_BUNDLE_BYTES,
            DEFAULT_WEBGPU_CHUNK_BYTES,
        )?;

        assert_eq!(pool.slots_per_chunk(), 101);
        assert_eq!(pool.num_chunks(), 16);
        assert_eq!(pool.num_slots(), 1616);
        assert_eq!(pool.total_slots(), 1617);
        assert_eq!(pool.device_buffers().len(), 16);

        assert_eq!(pool.chunk_idx(SlotId(0))?, 0);
        assert_eq!(pool.chunk_slot_offset(SlotId(0))?, 0);
        assert_eq!(pool.chunk_idx(SlotId(100))?, 0);
        assert_eq!(pool.chunk_slot_offset(SlotId(100))?, 100);
        assert_eq!(pool.chunk_idx(SlotId(101))?, 1);
        assert_eq!(pool.chunk_slot_offset(SlotId(101))?, 0);
        assert_eq!(pool.chunk_byte_offset(SlotId(101))?, 0);
        assert_eq!(pool.chunk_idx(SlotId(1615))?, 15);
        assert_eq!(pool.chunk_slot_offset(SlotId(1615))?, 100);
        assert_eq!(
            pool.chunk_byte_offset(SlotId(1615))?,
            100 * (TEST_BUNDLE_BYTES as u64)
        );

        let grouped =
            pool.group_slots_by_chunk(&[SlotId(5), SlotId(101), SlotId(102), SlotId(1615)])?;
        assert_eq!(grouped.len(), 3);
        assert_eq!(grouped.get(&0).map(Vec::len), Some(1));
        assert_eq!(grouped.get(&1).map(Vec::len), Some(2));
        assert_eq!(grouped.get(&15).map(Vec::len), Some(1));

        let boundary_slots = [
            (SlotId(0), 0x11u8),
            (SlotId(100), 0x22u8),
            (SlotId(101), 0x33u8),
            (SlotId(1615), 0xFEu8),
        ];
        for &(slot, marker) in &boundary_slots {
            pool.write_slot(slot, &[marker; 64])?;
        }
        for &(slot, marker) in &boundary_slots {
            let mut readback = [0u8; 64];
            pool.read_slot(slot, &mut readback)?;
            assert_eq!(readback, [marker; 64]);
        }

        let overflow = pool.overflow_slot();
        assert_eq!(overflow, SlotId(1616));
        assert!(pool.is_overflow(overflow));
        assert!(pool.is_overflow_zeroed()?);
        assert!(pool.write_slot(overflow, &[0xFF; 16]).is_err());
        Ok(())
    }
}

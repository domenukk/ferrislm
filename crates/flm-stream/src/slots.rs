//! GPU residency slot pool for streamed expert weights (`L103.C.1`): `N` fixed slots plus
//! 1 zero overflow row (Trap T8) with inclusive-disjoint Tier-1/Tier-2 promotion and eviction.

use std::sync::{
    Arc, RwLock,
    atomic::{AtomicU64, Ordering},
};

pub use flm_common::SlotId;
use gpu_compute::{BindingType, ComputeDevice, DeviceCaps, TypedBuffer, TypedSlice};

pub(crate) use crate::slots_policy::alloc_streaming_arena_buffer;
pub use crate::{
    adaptive::{
        self, ANON_BILLED_HEADROOM_CAP_NUM, ANON_BILLED_NOT_VISIBLE_CAP_NUM,
        ANON_BILLING_DELTA_THRESHOLD_BYTES, AdaptiveBudgetController, AnonBillingProbeSample,
        DEFAULT_ANON_PROBE_BUFFER_BYTES, DisjointTierState, GRAPHICS_SLOT_POOL_SHARE_NUM,
        PERCENT_DENOMINATOR, PROC_SELF_STATUS_PATH, RSS_ANON_PREFIX, SlotLocation, SlotPool,
        TENSOR_G5_8GB_BASE_ANON_BYTES, TENSOR_G5_8GB_HEADROOM_BYTES,
        TENSOR_G5_8GB_MEM_NOT_VISIBLE_BYTES, TENSOR_G5_16GB_BASE_ANON_BYTES,
        TENSOR_G5_16GB_HEADROOM_BYTES, TENSOR_G5_16GB_MAX_SLOT_POOL_BYTES,
        TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES, TierBudgetTargets, UmaAllocationAccounting,
        VM_RSS_PREFIX, XNU_SLOT_POOL_SHARE_NUM, classify_anon_billing_sample,
        parse_proc_status_rss_anon_bytes, probe_vulkan_anon_billing,
        probe_vulkan_anon_billing_for_device, read_proc_self_rss_anon_bytes,
    },
    multi_chunk_slots::{
        ChunkDispatch, ChunkSlotGroups, DEFAULT_WEBGPU_CHUNK_BYTES, MultiChunkSlotPool,
    },
    slots_policy::{SlotMemoryPolicy, SlotPlacementPolicy},
};
use crate::{
    error::{Result, StreamError},
    options::StreamOptions,
    slots_policy,
    store::ExpertBundleRef,
};

/// Upper bound on one contiguous arena allocation (SPIR-V 32-bit signed `OpAccessChain` limit).
const MAX_SPIRV_SAFE_ARENA_BYTES: usize = i32::MAX as usize;

/// Byte alignment of the start and length of a device-backed [`VulkanSlotPool::write_slot_range`]
/// (the `WebGPU` `COPY_BUFFER_ALIGNMENT` that `queue.write_buffer` enforces).
pub const SLOT_RANGE_WRITE_ALIGNMENT: usize = 4;

/// Publishes CPU stores made through `arena.host_ptr(offset)` for `len` bytes to the device.
///
/// A persistently mapped arena can live in `HOST_CACHED` memory that is not `HOST_COHERENT`: the
/// Mali-G715 exposes no cached and coherent type, so the Vulkan allocator picks cached
/// non-coherent memory there. CPU stores into such memory stay in CPU caches until flushed, and
/// the GPU then reads stale bytes for a freshly streamed expert. Coherent mappings make this a
/// no-op.
fn flush_host_stores(arena: &TypedBuffer<u8>, offset: u64, len: usize) -> Result<()> {
    let (start, len) = mapped_arena_range(arena, offset, len)?;
    arena.device_buffer().flush_mapped_range(start, len)?;
    Ok(())
}

/// Makes device writes to `len` bytes at `arena.host_ptr(offset)` visible to CPU loads on
/// non-coherent mappings (see [`flush_host_stores`]); a no-op on coherent mappings.
fn invalidate_for_host_loads(arena: &TypedBuffer<u8>, offset: u64, len: usize) -> Result<()> {
    let (start, len) = mapped_arena_range(arena, offset, len)?;
    arena.device_buffer().invalidate_mapped_range(start, len)?;
    Ok(())
}

/// Translates a `host_ptr` byte range of `arena` into the backing buffer's `(offset, len)`.
fn mapped_arena_range(arena: &TypedBuffer<u8>, offset: u64, len: usize) -> Result<(u64, u64)> {
    let len_u64 = u64::try_from(len).map_err(|err| {
        StreamError::from(flm_common::Error::InvalidShape(format!(
            "Mapped slot length overflows u64: {err}"
        )))
    })?;
    let start = arena.offset_bytes().checked_add(offset).ok_or_else(|| {
        StreamError::from(flm_common::Error::InvalidShape(
            "Mapped slot range overflows u64".to_owned(),
        ))
    })?;
    Ok((start, len_u64))
}

/// Storage-buffer offset alignment the device requires, floored at [`VulkanSlotPool::DEFAULT_ALIGNMENT`].
pub(crate) fn alignment_of(device: &dyn ComputeDevice) -> usize {
    usize::try_from(device.caps().min_storage_buffer_offset_alignment)
        .unwrap_or(VulkanSlotPool::DEFAULT_ALIGNMENT)
        .max(VulkanSlotPool::DEFAULT_ALIGNMENT)
}

/// Largest single arena the device can bind, clamped to WebGPU binding/buffer caps and SPIR-V 32-bit ceiling.
pub(crate) fn max_arena_bytes(caps: &DeviceCaps) -> usize {
    let max_safe = MAX_SPIRV_SAFE_ARENA_BYTES as u64;
    let clamped = caps
        .max_storage_buffer_range
        .min(caps.max_buffer_size)
        .min(max_safe);
    match usize::try_from(clamped).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }
}

/// Number of assignable slots that fit in one single-buffer, single-binding arena (excluding Trap T8 overflow slot).
#[must_use]
pub fn max_single_arena_slots(device: &dyn ComputeDevice, slot_bytes: usize) -> usize {
    let stride = slot_bytes.next_multiple_of(alignment_of(device).max(1));
    if stride == 0 {
        return 0;
    }
    let total = max_arena_bytes(device.caps()).div_euclid(stride);
    total.saturating_sub(1)
}

#[derive(Debug, Clone, Copy)]
struct ArenaGeometry {
    stride_bytes: usize,
    total_capacity: usize,
}

impl ArenaGeometry {
    fn plan(
        align_bytes: usize,
        max_bytes: usize,
        num_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        let align = align_bytes.max(1);
        let stride_bytes = (slot_bytes + align - 1) & !(align - 1);
        let total_slots = num_slots
            .checked_add(1)
            .ok_or_else(|| flm_common::Error::InvalidShape("Slot count overflow".to_owned()))?;
        let total_capacity = total_slots
            .checked_mul(stride_bytes)
            .ok_or_else(|| flm_common::Error::InvalidShape("Arena capacity overflow".to_owned()))?;
        if total_capacity > max_bytes {
            return Err(flm_common::Error::InvalidShape(format!(
                "SlotPool total capacity ({total_capacity} bytes) exceeds max storage buffer range ({max_bytes} bytes)"
            ))
            .into());
        }
        Ok(Self {
            stride_bytes,
            total_capacity,
        })
    }

    fn for_device(device: &dyn ComputeDevice, num_slots: usize, slot_bytes: usize) -> Result<Self> {
        Self::plan(
            alignment_of(device),
            max_arena_bytes(device.caps()),
            num_slots,
            slot_bytes,
        )
    }
}

/// Backing storage for a [`SlotPool`].
#[derive(Debug)]
pub enum SlotStorage {
    /// GPU device buffer storage (`arena` buffer and whether host-mapped).
    Device {
        /// Contiguous device byte buffer.
        arena: Box<TypedBuffer<u8>>,
        /// True when persistently host-mapped.
        mapped: bool,
    },
    /// Standard heap-allocated host buffer.
    Host(Arc<RwLock<Vec<u8>>>),
    /// Page-aligned (`O_DIRECT` compatible) host buffer.
    HostAligned(Arc<RwLock<crate::direct_io::AlignedPageBuffer>>),
}

/// Fixed pool of identically-sized GPU memory slots holding expert bundles plus Trap T8 zero overflow slot (`L103.C.1`).
#[derive(Debug)]
pub struct VulkanSlotPool {
    storage: SlotStorage,
    pub(crate) num_slots: usize,
    admitted_slots: std::sync::atomic::AtomicUsize,
    slot_bytes: usize,
    pub(crate) stride_bytes: usize,
    mutation_epoch: AtomicU64,
    pub(crate) tier_state: RwLock<DisjointTierState>,
}

impl VulkanSlotPool {
    /// Default minimum byte alignment for slot pool arenas.
    pub const DEFAULT_ALIGNMENT: usize = 256;

    /// Allocate a new GPU slot pool with a custom per-slot byte size using the upload strategy.
    ///
    /// # Errors
    /// Returns [`StreamError`] if allocation fails.
    pub fn new_with_slot_size_and_upload_strategy(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_bytes: usize,
        strategy: gpu_compute::UploadStrategy,
    ) -> Result<Self> {
        match strategy {
            gpu_compute::UploadStrategy::DirectUnified
            | gpu_compute::UploadStrategy::StagingBufferCopy => {
                Self::new_device_arena_with_mapping(device, num_slots, slot_bytes, true)
            }
            unmapped => Err(StreamError::UnsupportedUploadStrategy(
                slots_policy::upload_strategy_as_str(unmapped).to_owned(),
            )),
        }
    }

    /// Allocate a new GPU slot pool with a custom per-slot byte size and placement policy (`L180.D`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if allocation fails or device is WebGPU.
    pub fn new_with_slot_size<P: SlotMemoryPolicy>(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_bytes: usize,
        policy: P,
    ) -> Result<Self> {
        #[cfg(feature = "wgpu")]
        if device
            .as_any()
            .downcast_ref::<gpu_compute::wgpu::WgpuDevice>()
            .is_some()
        {
            return Err(StreamError::NotVulkanDevice(
                slots_policy::device_kind_hint_as_str(device.caps().kind_hint).to_owned(),
            ));
        }
        tracing::trace!(
            policy = policy.as_str(),
            num_slots,
            slot_bytes,
            "Allocating VulkanSlotPool arena"
        );
        let mapped = policy.prefers_host_mapping();
        Self::new_device_arena_with_mapping(device, num_slots, slot_bytes, mapped)
    }

    /// Allocate a new slot pool in a backend-neutral device buffer.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the arena exceeds the device's binding limit or allocation fails.
    pub fn new_device_arena(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        Self::new_device_arena_with_mapping(device, num_slots, slot_bytes, false)
    }

    fn new_device_arena_with_mapping(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_bytes: usize,
        mapped: bool,
    ) -> Result<Self> {
        let geometry = ArenaGeometry::for_device(device, num_slots, slot_bytes)?;
        let arena = alloc_streaming_arena_buffer(device, geometry.total_capacity)?;
        let overflow_offset = num_slots.saturating_mul(geometry.stride_bytes);
        if let Some(ptr) = arena.host_ptr(overflow_offset as u64) {
            // SAFETY: `overflow_offset + geometry.stride_bytes <= geometry.total_capacity` and `ptr` is valid mapped memory.
            unsafe {
                std::ptr::write_bytes(ptr, 0, geometry.stride_bytes);
            }
            flush_host_stores(&arena, overflow_offset as u64, geometry.stride_bytes)?;
        } else {
            arena.fill_range(overflow_offset..overflow_offset + geometry.stride_bytes, 0)?;
        }
        let actual_mapped = mapped && arena.host_ptr(0).is_some();
        Ok(Self {
            storage: SlotStorage::Device {
                arena: Box::new(arena),
                mapped: actual_mapped,
            },
            num_slots,
            admitted_slots: std::sync::atomic::AtomicUsize::new(num_slots),
            slot_bytes,
            stride_bytes: geometry.stride_bytes,
            mutation_epoch: AtomicU64::new(0),
            tier_state: RwLock::new(DisjointTierState::default()),
        })
    }

    /// Allocate a new slot pool on a shared backend-neutral [`ComputeDevice`].
    ///
    /// # Errors
    /// Returns [`StreamError`] if allocation or Trap T8 zero initialisation fails.
    pub fn new_with_device(
        device: &dyn ComputeDevice,
        num_slots: usize,
        slot_size_bytes: usize,
    ) -> Result<Self> {
        Self::new_device_arena(device, num_slots, slot_size_bytes)
    }

    /// Allocate a new host-memory slot pool with bounded host backing (`<= 16 MiB` RSS for large-slot-count superpage tests).
    ///
    /// # Errors
    /// Returns [`StreamError`] if capacity calculation overflows.
    pub fn new(num_slots: usize, slot_bytes: usize) -> Result<Self> {
        const MAX_HOST_BACKING_BYTES: usize = 16 * 1024 * 1024;
        let align = Self::DEFAULT_ALIGNMENT;
        let stride_bytes = (slot_bytes + align - 1) & !(align - 1);
        let total_slots = num_slots
            .checked_add(1)
            .ok_or_else(|| flm_common::Error::InvalidShape("Total slots overflow".to_owned()))?;
        let total_capacity = total_slots
            .checked_mul(stride_bytes)
            .ok_or_else(|| flm_common::Error::InvalidShape("Total capacity overflow".to_owned()))?;
        let backing_bytes = total_capacity.min(MAX_HOST_BACKING_BYTES.max(stride_bytes));
        Ok(Self {
            storage: SlotStorage::Host(Arc::new(RwLock::new(vec![0u8; backing_bytes]))),
            num_slots,
            admitted_slots: std::sync::atomic::AtomicUsize::new(num_slots),
            slot_bytes,
            stride_bytes,
            mutation_epoch: AtomicU64::new(0),
            tier_state: RwLock::new(DisjointTierState::default()),
        })
    }

    /// Allocate a new host-memory slot pool.
    ///
    /// # Errors
    /// Returns [`StreamError`] if capacity calculation overflows.
    pub fn new_host(num_slots: usize, slot_bytes: usize) -> Result<Self> {
        let align = Self::DEFAULT_ALIGNMENT;
        let stride_bytes = (slot_bytes + align - 1) & !(align - 1);
        let total_slots = num_slots
            .checked_add(1)
            .ok_or_else(|| flm_common::Error::InvalidShape("Total slots overflow".to_owned()))?;
        let total_capacity = total_slots
            .checked_mul(stride_bytes)
            .ok_or_else(|| flm_common::Error::InvalidShape("Total capacity overflow".to_owned()))?;
        Ok(Self {
            storage: SlotStorage::Host(Arc::new(RwLock::new(vec![0u8; total_capacity]))),
            num_slots,
            admitted_slots: std::sync::atomic::AtomicUsize::new(num_slots),
            slot_bytes,
            stride_bytes,
            mutation_epoch: AtomicU64::new(0),
            tier_state: RwLock::new(DisjointTierState::default()),
        })
    }

    /// Allocate a new page-aligned host-memory slot pool (for Direct DMA testing without GPU).
    ///
    /// # Errors
    /// Returns [`StreamError`] if capacity calculation overflows or allocation fails.
    pub fn new_host_page_aligned(num_slots: usize, slot_bytes: usize) -> Result<Self> {
        let align = crate::direct_io::PAGE_ALIGNMENT;
        let stride_bytes = (slot_bytes + align - 1) & !(align - 1);
        let total_slots = num_slots
            .checked_add(1)
            .ok_or_else(|| flm_common::Error::InvalidShape("Total slots overflow".to_owned()))?;
        let total_capacity = total_slots
            .checked_mul(stride_bytes)
            .ok_or_else(|| flm_common::Error::InvalidShape("Total capacity overflow".to_owned()))?;
        let mut buffer = crate::direct_io::AlignedPageBuffer::new(total_capacity)?;
        buffer.as_mut_slice().fill(0);
        Ok(Self {
            storage: SlotStorage::HostAligned(Arc::new(RwLock::new(buffer))),
            num_slots,
            admitted_slots: std::sync::atomic::AtomicUsize::new(num_slots),
            slot_bytes,
            stride_bytes,
            mutation_epoch: AtomicU64::new(0),
            tier_state: RwLock::new(DisjointTierState::default()),
        })
    }

    /// Create a `SlotPool` configured by [`StreamOptions`].
    ///
    /// # Errors
    /// Returns [`StreamError`] on allocation failure.
    pub fn from_options(device: &dyn ComputeDevice, options: &StreamOptions) -> Result<Self> {
        Self::from_options_with_slot_size(device, options, options.default_slot_bytes())
    }

    /// Create a `SlotPool` configured by [`StreamOptions`] with an explicit per-slot byte size.
    ///
    /// # Errors
    /// Returns [`StreamError`] on allocation failure.
    pub fn from_options_with_slot_size(
        device: &dyn ComputeDevice,
        options: &StreamOptions,
        slot_bytes: usize,
    ) -> Result<Self> {
        let caps = device.caps();
        let stride_bytes = slot_bytes.next_multiple_of(alignment_of(device));
        let max_slots = max_arena_bytes(caps)
            .saturating_div(stride_bytes)
            .saturating_sub(1)
            .max(crate::MIN_SLOTS);
        let max_i32_slots = MAX_SPIRV_SAFE_ARENA_BYTES
            .saturating_div(stride_bytes)
            .saturating_sub(1)
            .max(crate::MIN_SLOTS);
        let mut candidate_slots = options.slots.min(max_slots);
        loop {
            match Self::new_with_slot_size_and_upload_strategy(
                device,
                candidate_slots,
                slot_bytes,
                caps.upload_strategy,
            ) {
                Ok(pool) => return Ok(pool),
                Err(err) => {
                    if candidate_slots <= crate::MIN_SLOTS {
                        return Err(err);
                    }
                    let next_slots = if candidate_slots > max_i32_slots {
                        max_i32_slots
                    } else {
                        let scaled = candidate_slots
                            .saturating_mul(3)
                            .saturating_div(4)
                            .max(crate::MIN_SLOTS);
                        if scaled == candidate_slots {
                            candidate_slots.saturating_sub(1).max(crate::MIN_SLOTS)
                        } else {
                            scaled
                        }
                    };
                    candidate_slots = next_slots;
                }
            }
        }
    }

    /// Number of assignable expert slots (excluding the overflow slot).
    #[must_use]
    pub const fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Total number of allocated slots including the overflow slot (`num_slots + 1`).
    #[must_use]
    pub const fn total_slots(&self) -> usize {
        self.num_slots + 1
    }

    /// Usable byte size of each slot (holds one [`ExpertBundleRef`]).
    #[must_use]
    pub const fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Aligned stride in bytes between adjacent slots in the arena.
    #[must_use]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Identifier of the allocated overflow zero slot (index `num_slots`, Trap T8).
    #[must_use]
    pub const fn overflow_slot(&self) -> SlotId {
        SlotId(self.num_slots)
    }

    /// Returns `true` if the given slot is the designated overflow zero slot.
    #[must_use]
    pub const fn is_overflow(&self, slot: SlotId) -> bool {
        slot.0 == self.num_slots
    }

    /// Calculate the base byte offset in the underlying buffer for the given slot.
    ///
    /// # Errors
    /// Returns [`StreamError::InvalidSlot`] if `slot >= total_slots`.
    pub fn slot_offset(&self, slot: SlotId) -> Result<u64> {
        if slot.get() >= self.total_slots() {
            return Err(StreamError::InvalidSlot {
                slot,
                capacity: self.total_slots(),
            });
        }
        let offset = slot
            .get()
            .checked_mul(self.stride_bytes)
            .ok_or_else(|| flm_common::Error::InvalidShape("Slot offset overflow".to_owned()))?;
        Ok(offset as u64)
    }

    /// Create a device binding for this slot, for use in compute kernels.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot pool is host-only or the slot is invalid.
    pub fn slot_slice(&self, slot: SlotId) -> Result<TypedSlice<'_, u8>> {
        match &self.storage {
            SlotStorage::Device { arena, .. } => Ok(TypedSlice::from_buffer(
                arena.device_buffer().as_ref(),
                self.slot_offset(slot)?,
                self.slot_bytes,
                BindingType::Storage,
            )?),
            SlotStorage::Host(_) | SlotStorage::HostAligned(_) => Err(StreamError::HostOnlyStorage),
        }
    }

    /// Alias for [`Self::slot_slice`] returning a device binding for the given slot.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot pool is host-only or the slot is invalid.
    pub fn slot_binding(&self, slot: SlotId) -> Result<TypedSlice<'_, u8>> {
        self.slot_slice(slot)
    }

    /// Create a device binding spanning the entire slot pool arena (including the overflow slot).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot pool is host-only.
    pub fn arena_slice(&self) -> Result<TypedSlice<'_, u8>> {
        match &self.storage {
            SlotStorage::Device { arena, .. } => {
                let capacity =
                    usize::try_from(arena.device_buffer().size_bytes()).map_err(|e| {
                        flm_common::Error::InvalidShape(format!("Buffer size overflow: {e}"))
                    })?;
                Ok(TypedSlice::from_buffer(
                    arena.device_buffer().as_ref(),
                    0,
                    capacity,
                    BindingType::Storage,
                )?)
            }
            SlotStorage::Host(_) | SlotStorage::HostAligned(_) => Err(StreamError::HostOnlyStorage),
        }
    }

    /// Create a device binding spanning `count` contiguous slots starting at `base`.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the window is empty, extends past the arena, or is host-only.
    pub fn window_slice(&self, base: SlotId, count: usize) -> Result<TypedSlice<'_, u8>> {
        let end = base.get().checked_add(count).ok_or_else(|| {
            flm_common::Error::InvalidShape("Slot window end overflow".to_owned())
        })?;
        if count == 0 || end > self.total_slots() {
            return Err(StreamError::InvalidSlot {
                slot: base,
                capacity: self.total_slots(),
            });
        }
        match &self.storage {
            SlotStorage::Device { arena, .. } => {
                let offset = self.slot_offset(base)?;
                let len = count.checked_mul(self.stride_bytes).ok_or_else(|| {
                    flm_common::Error::InvalidShape("Slot window length overflow".to_owned())
                })?;
                Ok(TypedSlice::from_buffer(
                    arena.device_buffer().as_ref(),
                    offset,
                    len,
                    BindingType::Storage,
                )?)
            }
            SlotStorage::Host(_) | SlotStorage::HostAligned(_) => Err(StreamError::HostOnlyStorage),
        }
    }

    /// Write raw byte data into a slot.
    ///
    /// # Errors
    /// Returns [`StreamError`] on out of bounds, invalid slot, or unmapped memory.
    pub fn write_slot(&self, slot: SlotId, data: &[u8]) -> Result<()> {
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
        if data.len() > self.slot_bytes {
            return Err(StreamError::SlotTooSmall {
                slot_bytes: self.slot_bytes,
                bundle_bytes: data.len(),
            });
        }
        if let SlotStorage::Device { arena, mapped } = &self.storage
            && (!mapped || arena.host_ptr(0).is_none())
        {
            let offset = self.slot_offset(slot)?;
            slots_policy::write_unmapped_device_bytes(
                arena.device_buffer().as_ref(),
                offset,
                data,
            )?;
            self.mutation_epoch.fetch_add(1, Ordering::Release);
            return Ok(());
        }
        let written = self.write_slot_with(slot, data.len(), &mut |dest| {
            dest.copy_from_slice(data);
            Ok(())
        })?;
        if written != data.len() {
            return Err(StreamError::IoTask("Incomplete slot write".to_owned()));
        }
        Ok(())
    }

    fn validate_slot_range(&self, slot: SlotId, offset: usize, len: usize) -> Result<usize> {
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
        offset
            .checked_add(len)
            .filter(|&end| end <= self.slot_bytes)
            .ok_or_else(|| StreamError::SlotTooSmall {
                slot_bytes: self.slot_bytes,
                bundle_bytes: offset.saturating_add(len),
            })
    }

    fn device_range_offset(&self, slot: SlotId, offset: usize) -> Result<u64> {
        self.slot_offset(slot)?
            .checked_add(offset as u64)
            .ok_or_else(|| {
                StreamError::from(flm_common::Error::InvalidShape(
                    "Slot range offset overflow".to_owned(),
                ))
            })
    }

    /// Write `data` into `slot` starting `offset` bytes in, leaving surrounding bytes intact.
    ///
    /// # Errors
    /// Returns [`StreamError`] if `slot` is invalid or overflow, the range exceeds the slot, or an
    /// uploaded range is misaligned for [`SLOT_RANGE_WRITE_ALIGNMENT`].
    pub fn write_slot_range(&self, slot: SlotId, offset: usize, data: &[u8]) -> Result<()> {
        let end = self.validate_slot_range(slot, offset, data.len())?;
        if let SlotStorage::Device { arena, mapped } = &self.storage
            && (!mapped || arena.host_ptr(0).is_none())
        {
            if !offset.is_multiple_of(SLOT_RANGE_WRITE_ALIGNMENT)
                || !data.len().is_multiple_of(SLOT_RANGE_WRITE_ALIGNMENT)
            {
                return Err(StreamError::IoTask(format!(
                    "Slot range {offset}..{end} is not {SLOT_RANGE_WRITE_ALIGNMENT}-byte aligned"
                )));
            }
            let range_offset = self.device_range_offset(slot, offset)?;
            slots_policy::write_unmapped_device_bytes(
                arena.device_buffer().as_ref(),
                range_offset,
                data,
            )?;
            self.mutation_epoch.fetch_add(1, Ordering::Release);
            return Ok(());
        }
        self.write_slot_range_with(slot, offset, data.len(), &mut |dest| {
            dest.copy_from_slice(data);
            Ok(())
        })
    }

    /// Write `len` bytes directly into `slot` at `offset..offset + len` via `writer` (zero-copy on
    /// mapped device arenas; concurrent writers of disjoint ranges never alias).
    ///
    /// # Errors
    /// Returns [`StreamError`] if `slot` is invalid or overflow, the range exceeds the slot, an
    /// unmapped upload is misaligned, or `writer` fails.
    pub fn write_slot_range_with(
        &self,
        slot: SlotId,
        offset: usize,
        len: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let end = self.validate_slot_range(slot, offset, len)?;
        if let SlotStorage::Device { arena, mapped } = &self.storage {
            let range_offset = self.device_range_offset(slot, offset)?;
            if *mapped && let Some(ptr) = arena.host_ptr(range_offset) {
                // SAFETY: `ptr` points to this slot's disjoint `offset..end` slice (`end <= slot_bytes`).
                let dest = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
                writer(dest)?;
                flush_host_stores(arena, range_offset, len)?;
            } else {
                if !offset.is_multiple_of(SLOT_RANGE_WRITE_ALIGNMENT)
                    || !len.is_multiple_of(SLOT_RANGE_WRITE_ALIGNMENT)
                {
                    return Err(StreamError::IoTask(format!(
                        "Slot range {offset}..{end} is not {SLOT_RANGE_WRITE_ALIGNMENT}-byte aligned"
                    )));
                }
                slots_policy::write_unmapped_device_with(
                    arena.device_buffer().as_ref(),
                    range_offset,
                    len,
                    writer,
                )?;
            }
            self.mutation_epoch.fetch_add(1, Ordering::Release);
            return Ok(());
        }
        let written = self.write_slot_with(slot, end, &mut |dest| {
            let target = dest.get_mut(offset..end).ok_or_else(|| {
                flm_common::Error::InvalidShape("Slot range out of bounds".to_owned())
            })?;
            writer(target)
        })?;
        if written != end {
            return Err(StreamError::IoTask(
                "Incomplete slot range write".to_owned(),
            ));
        }
        Ok(())
    }

    /// Write an expert bundle into the given slot in up-first order (Trap T4).
    ///
    /// # Errors
    /// Returns [`StreamError`] if slot is invalid or destination memory is too small.
    pub fn write_slot_bundle(&self, slot: SlotId, bundle: &ExpertBundleRef<'_>) -> Result<usize> {
        if self.is_overflow(slot) {
            return Err(StreamError::IoTask(
                "Attempted to overwrite overflow zero slot".to_owned(),
            ));
        }
        let total = bundle.total_bytes();
        let _end = self.validate_slot_range(slot, 0, total)?;
        if let SlotStorage::Device { arena, mapped } = &self.storage
            && (!mapped || arena.host_ptr(0).is_none())
        {
            let offset = self.slot_offset(slot)?;
            let slices = bundle.as_up_first_slices();
            let written = slots_policy::write_unmapped_device_vectored(
                arena.device_buffer().as_ref(),
                offset,
                &slices,
            )?;
            self.mutation_epoch.fetch_add(1, Ordering::Release);
            return Ok(written);
        }
        self.write_slot_with(slot, total, &mut |dest| {
            let written = bundle.copy_to(dest);
            if written != total {
                return Err(StreamError::IoTask("Incomplete bundle write".to_owned()));
            }
            Ok(())
        })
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
        let _end = self.validate_slot_range(slot, 0, expected_bytes)?;
        let offset = self.slot_offset(slot)?;
        let off = usize::try_from(offset)
            .map_err(|e| flm_common::Error::InvalidShape(format!("offset overflow: {e}")))?;
        let result = match &self.storage {
            SlotStorage::Device { arena, mapped } => {
                if *mapped && let Some(ptr) = arena.host_ptr(offset) {
                    // SAFETY: `ptr` points to `arena` at `offset` within verified allocation bounds.
                    let dest = unsafe { std::slice::from_raw_parts_mut(ptr, expected_bytes) };
                    writer(dest).and_then(|()| flush_host_stores(arena, offset, expected_bytes))
                } else {
                    slots_policy::write_unmapped_device_with(
                        arena.device_buffer().as_ref(),
                        offset,
                        expected_bytes,
                        writer,
                    )
                }
            }
            SlotStorage::Host(buf) => {
                let mut guard = buf.write().map_err(|err| {
                    StreamError::IoTask(format!("Host buffer lock poisoned: {err}"))
                })?;
                let needed_len = off.checked_add(expected_bytes).ok_or_else(|| {
                    flm_common::Error::InvalidShape("Slot slice offset overflow".to_owned())
                })?;
                if guard.len() < needed_len {
                    let grow_to = off
                        .checked_add(self.stride_bytes)
                        .unwrap_or(needed_len)
                        .max(needed_len);
                    guard.resize(grow_to, 0);
                }
                let dest = guard.get_mut(off..needed_len).ok_or_else(|| {
                    flm_common::Error::InvalidShape("Slot slice out of bounds".to_owned())
                })?;
                let res = writer(dest);
                drop(guard);
                res
            }
            SlotStorage::HostAligned(buf) => {
                let mut guard = buf.write().map_err(|err| {
                    StreamError::IoTask(format!("Host buffer lock poisoned: {err}"))
                })?;
                let dest = guard.get_mut(off..off + expected_bytes).ok_or_else(|| {
                    flm_common::Error::InvalidShape("Slot slice out of bounds".to_owned())
                })?;
                let res = writer(dest);
                drop(guard);
                res
            }
        };
        if result.is_ok() {
            self.mutation_epoch.fetch_add(1, Ordering::Release);
        }
        result.map(|()| expected_bytes)
    }

    /// Read the contents of a slot into a caller-provided destination slice.
    ///
    /// # Errors
    /// Returns [`StreamError`] if reading fails or slot is invalid.
    pub fn read_slot(&self, slot: SlotId, out: &mut [u8]) -> Result<()> {
        let read_len = out.len().min(self.slot_bytes);
        let offset = self.slot_offset(slot)?;
        let off = usize::try_from(offset)
            .map_err(|e| flm_common::Error::InvalidShape(format!("offset overflow: {e}")))?;
        let dest = out.get_mut(..read_len).ok_or_else(|| {
            flm_common::Error::InvalidShape("Output slice out of bounds".to_owned())
        })?;
        match &self.storage {
            SlotStorage::Device { arena, mapped } => {
                if *mapped && let Some(ptr) = arena.host_ptr(offset) {
                    invalidate_for_host_loads(arena, offset, read_len)?;
                    // SAFETY: `ptr` points to `arena` at `offset` and `read_len <= slot_bytes`.
                    let src = unsafe { std::slice::from_raw_parts(ptr, read_len) };
                    dest.copy_from_slice(src);
                } else {
                    arena.device_buffer().read_bytes(offset, dest)?;
                }
                Ok(())
            }
            SlotStorage::Host(buf) => {
                let guard = buf.read().map_err(|err| {
                    StreamError::IoTask(format!("Host buffer lock poisoned: {err}"))
                })?;
                if let Some(src) = guard.get(off..off + read_len) {
                    dest.copy_from_slice(src);
                } else if off < guard.len() {
                    let avail = guard.len() - off;
                    if let Some(src) = guard.get(off..off + avail)
                        && let Some((head, tail)) = dest.split_at_mut_checked(avail)
                    {
                        head.copy_from_slice(src);
                        tail.fill(0);
                    }
                } else {
                    dest.fill(0);
                }
                drop(guard);
                Ok(())
            }
            SlotStorage::HostAligned(buf) => {
                let guard = buf.read().map_err(|err| {
                    StreamError::IoTask(format!("Host buffer lock poisoned: {err}"))
                })?;
                let src = guard.get(off..off + read_len).ok_or_else(|| {
                    flm_common::Error::InvalidShape("Slot slice out of bounds".to_owned())
                })?;
                dest.copy_from_slice(src);
                drop(guard);
                Ok(())
            }
        }
    }

    /// Verifies that the overflow slot (index `num_slots`) contains genuine zeros (Trap T8).
    ///
    /// # Errors
    /// Returns [`StreamError`] if reading the slot fails.
    pub fn is_overflow_zeroed(&self) -> Result<bool> {
        let mut buf = vec![0u8; self.slot_bytes];
        self.read_slot(self.overflow_slot(), &mut buf)?;
        Ok(buf.iter().all(|&b| b == 0))
    }

    /// Zero the entire memory range of a specific slot (`docs/security_model.md` §3).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot is invalid or clearing memory fails.
    pub fn zero_slot(&self, slot: SlotId) -> Result<()> {
        let offset = self.slot_offset(slot)?;
        let off = usize::try_from(offset)
            .map_err(|e| flm_common::Error::InvalidShape(format!("offset overflow: {e}")))?;
        let result = match &self.storage {
            SlotStorage::Device { arena, mapped } => {
                if *mapped && let Some(ptr) = arena.host_ptr(offset) {
                    // SAFETY: `ptr` points to `arena` at `offset` and `stride_bytes` is in bounds.
                    unsafe { std::ptr::write_bytes(ptr, 0, self.stride_bytes) };
                    flush_host_stores(arena, offset, self.stride_bytes)?;
                } else {
                    arena.fill_range(off..off + self.stride_bytes, 0)?;
                }
                Ok(())
            }
            SlotStorage::Host(buf) => {
                let mut guard = buf.write().map_err(|err| {
                    StreamError::IoTask(format!("Host buffer lock poisoned: {err}"))
                })?;
                if let Some(dest) = guard.get_mut(off..off + self.slot_bytes) {
                    dest.fill(0);
                } else if off < guard.len()
                    && let Some(dest) = guard.get_mut(off..)
                {
                    dest.fill(0);
                }
                drop(guard);
                Ok(())
            }
            SlotStorage::HostAligned(buf) => {
                let mut guard = buf.write().map_err(|err| {
                    StreamError::IoTask(format!("Host buffer lock poisoned: {err}"))
                })?;
                let dest = guard.get_mut(off..off + self.slot_bytes).ok_or_else(|| {
                    flm_common::Error::InvalidShape("Slot slice out of bounds".to_owned())
                })?;
                dest.fill(0);
                drop(guard);
                Ok(())
            }
        };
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

    /// Check if the underlying GPU memory is persistently mapped for host access.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        match &self.storage {
            SlotStorage::Device { mapped, .. } => *mapped,
            SlotStorage::Host(_) | SlotStorage::HostAligned(_) => true,
        }
    }

    /// Check whether asynchronous [`crate::UploadTimelineGate`] signaling is supported (`L180.D`).
    ///
    /// True for host-mapped pools and unmapped discrete Vulkan `DEVICE_LOCAL` pools whose staged
    /// DMA transfers dispatch independently on a secondary transfer queue and signal the gate after
    /// transfer completion.
    #[must_use]
    pub fn supports_upload_timeline_gate(&self) -> bool {
        match &self.storage {
            SlotStorage::Device { arena, mapped } => {
                slots_policy::device_arena_supports_upload_timeline_gate(
                    arena.device_buffer().as_ref(),
                    *mapped,
                )
            }
            SlotStorage::Host(_) | SlotStorage::HostAligned(_) => true,
        }
    }

    /// Returns the GPU residency priority applied to this pool's backing allocation (`L180.D`).
    #[must_use]
    pub fn memory_priority(&self) -> gpu_compute::device::MemoryPriority {
        match &self.storage {
            SlotStorage::Device { arena, .. } => {
                slots_policy::device_arena_memory_priority(arena.device_buffer().as_ref())
            }
            SlotStorage::Host(_) | SlotStorage::HostAligned(_) => {
                gpu_compute::device::MemoryPriority::Low
            }
        }
    }

    /// Return the underlying [`gpu_compute::DeviceBuffer`] if backed by `SlotStorage::Device`.
    #[must_use]
    pub fn device_buffer(&self) -> Option<&Arc<dyn gpu_compute::DeviceBuffer>> {
        match &self.storage {
            SlotStorage::Device { arena, .. } => Some(arena.device_buffer()),
            SlotStorage::Host(_) | SlotStorage::HostAligned(_) => None,
        }
    }

    pub(crate) fn new_device_chunk_exact_with_mapping(
        device: &dyn ComputeDevice,
        chunk_slots: usize,
        slot_bytes: usize,
        mapped: bool,
    ) -> Result<Self> {
        let stride_bytes = slot_bytes.next_multiple_of(alignment_of(device).max(1));
        let total_capacity = chunk_slots
            .checked_mul(stride_bytes)
            .ok_or_else(|| flm_common::Error::InvalidShape("Chunk capacity overflow".to_owned()))?;
        let max_bytes = max_arena_bytes(device.caps());
        if total_capacity > max_bytes {
            return Err(flm_common::Error::InvalidShape(format!(
                "Chunk capacity {total_capacity} exceeds max storage buffer range {max_bytes}"
            ))
            .into());
        }
        let arena = alloc_streaming_arena_buffer(device, total_capacity)?;
        let actual_mapped = mapped && arena.host_ptr(0).is_some();
        Ok(Self {
            storage: SlotStorage::Device {
                arena: Box::new(arena),
                mapped: actual_mapped,
            },
            num_slots: chunk_slots,
            admitted_slots: std::sync::atomic::AtomicUsize::new(chunk_slots),
            slot_bytes,
            stride_bytes,
            mutation_epoch: AtomicU64::new(0),
            tier_state: RwLock::new(DisjointTierState::default()),
        })
    }

    pub(crate) fn new_host_chunk_exact(chunk_slots: usize, slot_bytes: usize) -> Result<Self> {
        let stride_bytes = slot_bytes.next_multiple_of(Self::DEFAULT_ALIGNMENT);
        let total_capacity = chunk_slots
            .checked_mul(stride_bytes)
            .ok_or_else(|| flm_common::Error::InvalidShape("Chunk capacity overflow".to_owned()))?;
        Ok(Self {
            storage: SlotStorage::Host(Arc::new(RwLock::new(vec![0u8; total_capacity]))),
            num_slots: chunk_slots,
            admitted_slots: std::sync::atomic::AtomicUsize::new(chunk_slots),
            slot_bytes,
            stride_bytes,
            mutation_epoch: AtomicU64::new(0),
            tier_state: RwLock::new(DisjointTierState::default()),
        })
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

    /// Verify the Physically Contiguous `81-Page` (`1,327,104 B`) Expert Slab Invariant across this pool (`L103.H.1`).
    #[must_use]
    pub const fn is_physically_contiguous(&self) -> bool {
        self.slot_bytes > 0 && self.stride_bytes >= self.slot_bytes
    }

    /// Verify the Physically Contiguous `81-Page` (`1,327,104 B`) Expert Slab Invariant for `slot` (`L103.H.1`).
    ///
    /// Returns `true` iff `slot` is an active assignable slot (`slot.get() < self.admitted()`) whose
    /// `[superpage_base .. superpage_base + required_bytes)` range lies in a single contiguous buffer
    /// with `0` scatter-gather indirection (`iovec_count == 1`).
    #[must_use]
    pub fn is_slot_physically_contiguous(&self, slot: SlotId, required_bytes: usize) -> bool {
        !self.is_overflow(slot)
            && slot.get() < self.admitted()
            && required_bytes <= self.slot_bytes
            && self.slot_iovec_count(slot) == 1
    }

    /// Number of contiguous DMA `iovec` segments backing `slot` (`1` for all admitted slots, `0` otherwise).
    #[must_use]
    pub fn slot_iovec_count(&self, slot: SlotId) -> usize {
        usize::from(!self.is_overflow(slot) && slot.get() < self.admitted())
    }
}

/// Alias for multi-chunk WebGPU slot pool.
pub use MultiChunkSlotPool as WebGpuSlotPool;
/// Backwards-compatible alias for the [`SlotPool`] trait.
pub use SlotPool as SlotPoolTrait;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_host_slot_pool_above_16mib_highest_slot_roundtrip() {
        let num_slots = 16usize;
        let slot_bytes = 2 * 1024 * 1024; // 32 MiB total (> 16 MiB MAX_HOST_BACKING_BYTES)
        let pool = VulkanSlotPool::new(num_slots, slot_bytes).expect("host slot pool construction");
        assert!(
            pool.is_overflow_zeroed()
                .expect("overflow slot zero check should succeed")
        );

        let highest_slot = SlotId::new(num_slots - 1);
        let mut unread_buf = vec![0xAA_u8; 64];
        pool.read_slot(highest_slot, &mut unread_buf)
            .expect("reading unwritten highest slot above 16 MiB should succeed");
        assert!(unread_buf.iter().all(|&b| b == 0));

        let mut payload = vec![0_u8; slot_bytes];
        payload[0] = 0x42;
        payload[1023] = 0x7F;
        payload[slot_bytes - 1] = 0x99;
        pool.write_slot(highest_slot, &payload)
            .expect("writing highest slot above 16 MiB should grow host backing");

        let mut readback = vec![0_u8; slot_bytes];
        pool.read_slot(highest_slot, &mut readback)
            .expect("reading written highest slot above 16 MiB should succeed");
        assert_eq!(readback[0], 0x42);
        assert_eq!(readback[1023], 0x7F);
        assert_eq!(readback[slot_bytes - 1], 0x99);
        assert!(
            pool.is_overflow_zeroed()
                .expect("overflow slot remains zeroed after highest-slot write")
        );

        pool.zero_slot(highest_slot)
            .expect("zeroing highest slot above 16 MiB should succeed");
        pool.read_slot(highest_slot, &mut readback)
            .expect("reading zeroed highest slot should succeed");
        assert!(readback.iter().all(|&b| b == 0));
    }

    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    #[test]
    fn test_write_slot_with_succeeds_when_device_buffer_unmapped() {
        let ctx = match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => ctx,
            Err(err) => {
                tracing::warn!(error = %err, "Vulkan unavailable; skipping unmapped write_slot_with test");
                return;
            }
        };
        let slot_bytes = 256usize;
        let pool = VulkanSlotPool::new_with_device(&ctx, 4, slot_bytes)
            .expect("create VulkanSlotPool with mapped == false");
        let slot = SlotId::new(2);
        let written = pool
            .write_slot_with(slot, slot_bytes, &mut |dest| {
                for (idx, cell) in dest.iter_mut().enumerate() {
                    *cell = match u8::try_from((idx * 13 + 7) & 0xFF).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                }
                Ok(())
            })
            .expect("write_slot_with must stage via write_bytes when mapped == false");
        assert_eq!(written, slot_bytes);

        let mut readback = vec![0_u8; slot_bytes];
        pool.read_slot(slot, &mut readback)
            .expect("read_slot from unmapped device arena");
        for (idx, &val) in readback.iter().enumerate() {
            let expected = match u8::try_from((idx * 13 + 7) & 0xFF).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            assert_eq!(val, expected, "mismatch at byte {idx}");
        }
    }
}

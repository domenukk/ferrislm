//! Persistent descriptor set cache and `VK_KHR_push_descriptor` fast path (`L89.B.1`).
//!
//! Caches `(VkPipelineLayout, [BufferBindingKey; N]) -> VkDescriptorSet` across command buffer
//! recordings so steady-state decode steps (`t >= 2`) perform zero `vkAllocateDescriptorSets`
//! and zero `vkResetDescriptorPool` operations.

#[cfg(test)]
mod tests;

use std::{
    collections::HashMap,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use ash::vk::{self, Handle as _};

use crate::vulkan::{
    Binding, Error, Kernel, Result,
    command::{
        DEFAULT_MAX_DESCRIPTOR_SETS, DEFAULT_MAX_STORAGE_BUFFERS, DEFAULT_MAX_UNIFORM_BUFFERS,
        ERR_DRIVER_ALLOCATED_ZERO_SETS,
    },
};

/// Maximum descriptor bindings tracked per single dispatch.
pub const MAX_DESCRIPTOR_BINDINGS: usize = 16;

/// High-water threshold before cold LRU entries are recycled.
pub const DESCRIPTOR_CACHE_RESET_THRESHOLD: usize = 16384;

/// Maximum free descriptor sets cached per descriptor set layout.
const MAX_FREE_SETS_PER_LAYOUT: usize = 8192;

/// Error message when binding count exceeds capacity.
const ERR_BINDINGS_EXCEEDED: &str = "bindings count exceeds MAX_DESCRIPTOR_BINDINGS";

/// A key identifying a single descriptor binding slot (buffer or image/sampler resource).
///
/// Separate typed fields (`image_view`, `sampler`, `image_layout`) eliminate the hash collision
/// that existed when `sampler` and `image_layout` were XOR-folded together into `range`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BufferBindingKey {
    /// Vulkan buffer handle (`vk::Buffer::null()` for image/sampler slots).
    pub buffer: vk::Buffer,
    /// Byte offset within the buffer (`0` for non-buffer slots).
    pub offset: vk::DeviceSize,
    /// Size range of the buffer binding in bytes (`0` for non-buffer slots).
    pub range: vk::DeviceSize,
    /// Vulkan image view handle (`vk::ImageView::null()` for buffer/sampler-only slots).
    pub image_view: vk::ImageView,
    /// Vulkan sampler handle (`vk::Sampler::null()` for buffer/image-only slots).
    pub sampler: vk::Sampler,
    /// Vulkan image layout paired with `image_view`.
    pub image_layout: vk::ImageLayout,
}

impl BufferBindingKey {
    /// Creates a new buffer binding key.
    #[must_use]
    pub const fn new(buffer: vk::Buffer, offset: vk::DeviceSize, range: vk::DeviceSize) -> Self {
        Self {
            buffer,
            offset,
            range,
            image_view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }
    }

    /// Creates a new image / sampler descriptor binding key.
    #[must_use]
    pub const fn new_image(
        image_view: vk::ImageView,
        sampler: vk::Sampler,
        image_layout: vk::ImageLayout,
    ) -> Self {
        Self {
            buffer: vk::Buffer::null(),
            offset: 0,
            range: 0,
            image_view,
            sampler,
            image_layout,
        }
    }
}

/// Unique key for persistent descriptor caching.
#[derive(Clone, Copy, Debug)]
pub struct DescriptorCacheKey {
    /// Pipeline layout handle.
    pub pipeline_layout: vk::PipelineLayout,
    /// Descriptor set layout handle.
    pub set_layout: vk::DescriptorSetLayout,
    /// Number of active bindings.
    pub binding_count: u8,
    /// Bound resource keys.
    pub bindings: [BufferBindingKey; MAX_DESCRIPTOR_BINDINGS],
}

impl DescriptorCacheKey {
    /// Returns the active slice of resource bindings.
    #[must_use]
    pub fn active_bindings(&self) -> &[BufferBindingKey] {
        match self.bindings.get(..usize::from(self.binding_count)) {
            Some(slice) => slice,
            None => &self.bindings,
        }
    }
}

impl PartialEq for DescriptorCacheKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.pipeline_layout == other.pipeline_layout
            && self.set_layout == other.set_layout
            && self.active_bindings() == other.active_bindings()
    }
}

impl Eq for DescriptorCacheKey {}

impl core::hash::Hash for DescriptorCacheKey {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.pipeline_layout.hash(state);
        self.set_layout.hash(state);
        self.active_bindings().hash(state);
    }
}

#[derive(Clone, Copy, Debug)]
struct CacheEntry {
    set: vk::DescriptorSet,
    pool: vk::DescriptorPool,
    last_used: u64,
}

#[derive(Clone, Copy, Debug)]
struct RetiredDescriptorSet {
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    pool: vk::DescriptorPool,
    /// When `false`, the originating `VkDescriptorSetLayout` was destroyed, so `set` must be
    /// returned via `vkFreeDescriptorSets` rather than recycled under `free_sets`.
    layout_alive: bool,
}

fn create_slab_pool(device: &ash::Device) -> Result<vk::DescriptorPool> {
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(DEFAULT_MAX_STORAGE_BUFFERS),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(DEFAULT_MAX_UNIFORM_BUFFERS),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(512),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1024),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(512),
    ];

    let desc_pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(DEFAULT_MAX_DESCRIPTOR_SETS)
        .pool_sizes(&pool_sizes)
        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);

    // SAFETY: Device is valid and pool sizes are non-zero.
    unsafe { device.create_descriptor_pool(&desc_pool_info, None) }.map_err(Error::from)
}

/// Fast non-cryptographic 64-bit word hasher for Vulkan handle keys.
#[derive(Default, Clone, Copy)]
struct FastVkHasher(u64);

impl core::hash::Hasher for FastVkHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            if let Some(dst) = word.get_mut(..chunk.len()) {
                dst.copy_from_slice(chunk);
            }
            self.write_u64(u64::from_ne_bytes(word));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type FastVkBuildHasher = core::hash::BuildHasherDefault<FastVkHasher>;

/// Kind of destroyed Vulkan resource handle recorded in the global eviction ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DestroyedHandleKind {
    /// Destroyed `VkBuffer` handle.
    Buffer,
    /// Destroyed `VkImageView` handle (`Image2D` / `Image3D`).
    ImageView,
    /// Destroyed `VkSampler` handle.
    Sampler,
    /// Destroyed `VkDescriptorSetLayout` handle (`Kernel`).
    DescriptorSetLayout,
}

#[derive(Clone, Copy, Debug)]
struct DestroyLogEntry {
    epoch: u64,
    device_raw: u64,
    kind: DestroyedHandleKind,
    handle_raw: u64,
}

impl DestroyLogEntry {
    const EMPTY: Self = Self {
        epoch: 0,
        device_raw: 0,
        kind: DestroyedHandleKind::Buffer,
        handle_raw: 0,
    };
}

/// Maximum destroyed-handle log entries before falling back to full cache eviction on epoch mismatch.
const DESTROY_LOG_CAPACITY: usize = 256;

struct DestroyLogState {
    epoch: u64,
    ring: [DestroyLogEntry; DESTROY_LOG_CAPACITY],
}

static GLOBAL_DESTROY_EPOCH: AtomicU64 = AtomicU64::new(0);
static DESTROY_LOG: Mutex<DestroyLogState> = Mutex::new(DestroyLogState {
    epoch: 0,
    ring: [DestroyLogEntry::EMPTY; DESTROY_LOG_CAPACITY],
});

fn record_destroyed_handle(device: vk::Device, kind: DestroyedHandleKind, handle_raw: u64) {
    if handle_raw == 0 {
        return;
    }
    let mut state = DESTROY_LOG.lock().unwrap_or_else(PoisonError::into_inner);
    let next_epoch = state.epoch.wrapping_add(1);
    let slot_idx = usize::try_from(next_epoch % (DESTROY_LOG_CAPACITY as u64)).unwrap_or(0);
    if let Some(slot) = state.ring.get_mut(slot_idx) {
        *slot = DestroyLogEntry {
            epoch: next_epoch,
            device_raw: device.as_raw(),
            kind,
            handle_raw,
        };
    }
    state.epoch = next_epoch;
    GLOBAL_DESTROY_EPOCH.store(state.epoch, Ordering::Release);
}

/// Notifies all [`PersistentDescriptorCache`] instances that `buffer` on `device` is being
/// destroyed, preventing stale `VkDescriptorSet` UAF if the Vulkan driver recycles its raw handle.
pub(crate) fn notify_vk_buffer_destroyed(device: vk::Device, buffer: vk::Buffer) {
    record_destroyed_handle(device, DestroyedHandleKind::Buffer, buffer.as_raw());
}

/// Notifies all [`PersistentDescriptorCache`] instances that `image_view` on `device` is being
/// destroyed (`Image2D` / `Image3D` drop).
pub(crate) fn notify_vk_image_view_destroyed(device: vk::Device, image_view: vk::ImageView) {
    record_destroyed_handle(device, DestroyedHandleKind::ImageView, image_view.as_raw());
}

/// Notifies all [`PersistentDescriptorCache`] instances that `sampler` on `device` is being
/// destroyed (`Sampler` drop).
pub(crate) fn notify_vk_sampler_destroyed(device: vk::Device, sampler: vk::Sampler) {
    record_destroyed_handle(device, DestroyedHandleKind::Sampler, sampler.as_raw());
}

/// Notifies all [`PersistentDescriptorCache`] instances that `layout` on `device` is being
/// destroyed (`Kernel` drop), preventing cached or recycled `VkDescriptorSet` aliasing against a
/// recycled `VkDescriptorSetLayout` raw handle.
pub(crate) fn notify_vk_descriptor_set_layout_destroyed(
    device: vk::Device,
    layout: vk::DescriptorSetLayout,
) {
    record_destroyed_handle(
        device,
        DestroyedHandleKind::DescriptorSetLayout,
        layout.as_raw(),
    );
}

fn collect_destroyed_handles(
    dev_raw: u64,
    from_epoch: u64,
    cur_epoch: u64,
    out: &mut [(DestroyedHandleKind, u64); DESTROY_LOG_CAPACITY],
) -> (usize, bool) {
    let (live_epoch, ring) = {
        let state = DESTROY_LOG.lock().unwrap_or_else(PoisonError::into_inner);
        (state.epoch, state.ring)
    };
    let mut len = 0usize;
    let mut e = from_epoch.wrapping_add(1);
    loop {
        let [low_byte, ..] = e.to_le_bytes();
        let idx = usize::from(low_byte) & (DESTROY_LOG_CAPACITY - 1);
        if let Some(&entry) = ring.get(idx) {
            if entry.epoch != e {
                return (len, true);
            }
            if entry.device_raw == dev_raw
                && let Some(dst) = out.get_mut(len)
            {
                *dst = (entry.kind, entry.handle_raw);
                len += 1;
            }
        }
        if e == cur_epoch || e == live_epoch {
            return (len, false);
        }
        e = e.wrapping_add(1);
    }
}

/// Persistent descriptor set cache maintaining allocated descriptor sets across decode steps.
///
/// Intentionally **not** `Clone`: each instance exclusively owns its `VkDescriptorPool` handles
/// and frees them inside [`Self::destroy`].
pub struct PersistentDescriptorCache {
    pools: Vec<vk::DescriptorPool>,
    current_pool_allocated: u32,
    cache: HashMap<DescriptorCacheKey, CacheEntry, FastVkBuildHasher>,
    free_sets: HashMap<
        vk::DescriptorSetLayout,
        Vec<(vk::DescriptorSet, vk::DescriptorPool)>,
        FastVkBuildHasher,
    >,
    /// Evicted descriptor sets whose recycling / freeing is deferred until the owning command
    /// buffer is reset after GPU completion (`flush_retired_sets`), so a set currently referenced
    /// by a recorded/pending command buffer is never mutated via `vkUpdateDescriptorSets` or freed
    /// via `vkFreeDescriptorSets`.
    retired_sets: Vec<RetiredDescriptorSet>,
    clock: u64,
    last_destroy_epoch: u64,
    allocations: u64,
    pool_resets: u64,
    has_push_descriptors: bool,
    push_descriptor_device: Option<ash::khr::push_descriptor::Device>,
    push_descriptor_dispatches: u64,
}

impl core::fmt::Debug for PersistentDescriptorCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PersistentDescriptorCache")
            .field("pools_len", &self.pools.len())
            .field("cached_count", &self.cache.len())
            .field("retired_count", &self.retired_sets.len())
            .field("allocations", &self.allocations)
            .field("has_push_descriptors", &self.has_push_descriptors)
            .finish_non_exhaustive()
    }
}

impl PersistentDescriptorCache {
    /// Creates a new persistent descriptor cache with the given initial pool.
    #[must_use]
    pub fn new(pool: vk::DescriptorPool) -> Self {
        Self {
            pools: vec![pool],
            current_pool_allocated: 0,
            cache: HashMap::with_capacity_and_hasher(512, FastVkBuildHasher::default()),
            free_sets: HashMap::with_hasher(FastVkBuildHasher::default()),
            retired_sets: Vec::new(),
            clock: 0,
            last_destroy_epoch: GLOBAL_DESTROY_EPOCH.load(Ordering::Acquire),
            allocations: 0,
            pool_resets: 0,
            has_push_descriptors: false,
            push_descriptor_device: None,
            push_descriptor_dispatches: 0,
        }
    }

    /// Returns the number of evicted descriptor sets awaiting safe flush past command-buffer reuse.
    #[must_use]
    pub const fn retired_count(&self) -> usize {
        self.retired_sets.len()
    }

    /// Releases or recycles all descriptor sets that were evicted while a command buffer may have
    /// been recording or in flight.
    ///
    /// Call only once the owning command buffer is idle (for example right after
    /// `vkResetCommandBuffer` inside `CommandList::begin`).
    pub fn flush_retired_sets(&mut self, device: &ash::Device) {
        for retired in self.retired_sets.drain(..) {
            if retired.layout_alive {
                let free_list = self.free_sets.entry(retired.set_layout).or_default();
                if free_list.len() < MAX_FREE_SETS_PER_LAYOUT {
                    free_list.push((retired.set, retired.pool));
                    continue;
                }
            }
            let sets = [retired.set];
            // SAFETY: Owning command buffer is idle; freeing individual descriptor set back to its
            // originating pool (allocated with `FREE_DESCRIPTOR_SET`).
            unsafe {
                if let Err(err) = device.free_descriptor_sets(retired.pool, &sets) {
                    tracing::warn!(?err, "failed to free retired descriptor set to pool");
                }
            }
        }
    }

    fn evict_destroyed_handles(&mut self, device: &ash::Device) {
        let cur_epoch = GLOBAL_DESTROY_EPOCH.load(Ordering::Acquire);
        if cur_epoch == self.last_destroy_epoch {
            return;
        }
        if self.cache.is_empty() && self.free_sets.is_empty() {
            self.last_destroy_epoch = cur_epoch;
            return;
        }

        let dev_raw = device.handle().as_raw();
        let delta = cur_epoch.wrapping_sub(self.last_destroy_epoch);
        let mut destroyed: [(DestroyedHandleKind, u64); DESTROY_LOG_CAPACITY] =
            [(DestroyedHandleKind::Buffer, 0); DESTROY_LOG_CAPACITY];
        let mut destroyed_len = 0usize;
        let mut evict_all = delta > (DESTROY_LOG_CAPACITY as u64);

        if !evict_all {
            let (len, overflowed) = collect_destroyed_handles(
                dev_raw,
                self.last_destroy_epoch,
                cur_epoch,
                &mut destroyed,
            );
            destroyed_len = len;
            evict_all = overflowed;
        }
        self.last_destroy_epoch = cur_epoch;

        if !evict_all && destroyed_len == 0 {
            return;
        }
        let active_destroyed = destroyed.get(..destroyed_len).unwrap_or(&[]);

        // Purge any recycled descriptor sets whose VkDescriptorSetLayout has been destroyed
        // (or all free_sets if the destroy ring overflowed, conservatively avoiding stale layout reuse).
        if evict_all {
            for (layout, sets) in self.free_sets.drain() {
                for (set, pool) in sets {
                    self.retired_sets.push(RetiredDescriptorSet {
                        set_layout: layout,
                        set,
                        pool,
                        layout_alive: false,
                    });
                }
            }
        } else {
            for &(kind, raw) in active_destroyed {
                if kind == DestroyedHandleKind::DescriptorSetLayout {
                    let layout = vk::DescriptorSetLayout::from_raw(raw);
                    if let Some(sets) = self.free_sets.remove(&layout) {
                        for (set, pool) in sets {
                            self.retired_sets.push(RetiredDescriptorSet {
                                set_layout: layout,
                                set,
                                pool,
                                layout_alive: false,
                            });
                        }
                    }
                    // Also mark any previously retired set belonging to this layout as dead-layout.
                    for retired in &mut self.retired_sets {
                        if retired.set_layout == layout {
                            retired.layout_alive = false;
                        }
                    }
                }
            }
        }

        let mut stale_keys: Vec<(DescriptorCacheKey, bool)> = Vec::new();
        for key in self.cache.keys() {
            let layout_destroyed = evict_all
                || active_destroyed.contains(&(
                    DestroyedHandleKind::DescriptorSetLayout,
                    key.set_layout.as_raw(),
                ));
            let binding_destroyed = layout_destroyed
                || key.active_bindings().iter().any(|b| {
                    let buf_stale = !b.buffer.is_null()
                        && active_destroyed
                            .contains(&(DestroyedHandleKind::Buffer, b.buffer.as_raw()));
                    let view_stale = !b.image_view.is_null()
                        && active_destroyed
                            .contains(&(DestroyedHandleKind::ImageView, b.image_view.as_raw()));
                    let sampler_stale = !b.sampler.is_null()
                        && active_destroyed
                            .contains(&(DestroyedHandleKind::Sampler, b.sampler.as_raw()));
                    buf_stale || view_stale || sampler_stale
                });
            if binding_destroyed {
                stale_keys.push((*key, !layout_destroyed));
            }
        }

        for (key, layout_alive) in stale_keys {
            if let Some(entry) = self.cache.remove(&key) {
                self.retired_sets.push(RetiredDescriptorSet {
                    set_layout: key.set_layout,
                    set: entry.set,
                    pool: entry.pool,
                    layout_alive,
                });
            }
        }
    }

    /// Detects whether the logical device exposes `vkCmdPushDescriptorSetKHR` (`VK_KHR_push_descriptor`) (`L110.G.1`).
    #[must_use]
    pub fn detect_push_descriptor_support(instance: &ash::Instance, device: &ash::Device) -> bool {
        // SAFETY: `instance` and `device` are valid Vulkan handles; querying `vkCmdPushDescriptorSetKHR` proc addr is safe.
        unsafe {
            (instance.fp_v1_0().get_device_proc_addr)(
                device.handle(),
                c"vkCmdPushDescriptorSetKHR".as_ptr(),
            )
        }
        .is_some()
    }

    /// Sets whether push descriptors (`VK_KHR_push_descriptor`) are enabled.
    pub const fn set_has_push_descriptors(&mut self, enabled: bool) {
        self.has_push_descriptors = enabled;
    }

    /// Caches the pre-resolved `VK_KHR_push_descriptor` function table so dispatches never invoke `vkGetDeviceProcAddr`.
    pub fn set_push_descriptor_device(&mut self, instance: &ash::Instance, device: &ash::Device) {
        if Self::detect_push_descriptor_support(instance, device) {
            self.has_push_descriptors = true;
            self.push_descriptor_device =
                Some(ash::khr::push_descriptor::Device::new(instance, device));
        } else {
            self.has_push_descriptors = false;
            self.push_descriptor_device = None;
        }
    }

    /// Returns whether push descriptors are enabled.
    #[must_use]
    pub const fn has_push_descriptors(&self) -> bool {
        self.has_push_descriptors
    }

    /// Returns the number of dispatches recorded while push descriptors (`VK_KHR_push_descriptor`) are active (`L110.G.1`).
    #[must_use]
    pub const fn push_descriptor_dispatches(&self) -> u64 {
        self.push_descriptor_dispatches
    }

    /// Returns the total number of descriptor set allocations performed.
    #[must_use]
    pub const fn descriptor_set_allocations(&self) -> u64 {
        self.allocations
    }

    /// Returns the total number of descriptor pool resets performed.
    #[must_use]
    pub const fn descriptor_pool_resets(&self) -> u64 {
        self.pool_resets
    }

    /// Resets the allocation and reset counters to zero.
    pub const fn reset_allocation_counters(&mut self) {
        self.allocations = 0;
        self.pool_resets = 0;
        self.push_descriptor_dispatches = 0;
    }

    /// Returns whether the cache has grown large enough to warrant LRU eviction.
    #[must_use]
    pub fn should_reset(&self) -> bool {
        self.cache.len() >= DESCRIPTOR_CACHE_RESET_THRESHOLD
    }

    /// Returns the number of cached descriptor sets.
    #[must_use]
    pub fn cached_count(&self) -> usize {
        self.cache.len()
    }

    fn acquire_descriptor_set(
        &mut self,
        device: &ash::Device,
        layout: vk::DescriptorSetLayout,
    ) -> Result<(vk::DescriptorSet, vk::DescriptorPool)> {
        if let Some(free_list) = self.free_sets.get_mut(&layout)
            && let Some((reused_set, pool)) = free_list.pop()
        {
            return Ok((reused_set, pool));
        }

        let layouts = [layout];
        if self.current_pool_allocated < DEFAULT_MAX_DESCRIPTOR_SETS
            && let Some(&current_pool) = self.pools.last()
        {
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(current_pool)
                .set_layouts(&layouts);

            // SAFETY: Pool and layout are valid.
            match unsafe { device.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => {
                    if let Some(set) = sets.into_iter().next() {
                        self.current_pool_allocated = self.current_pool_allocated.saturating_add(1);
                        self.allocations = self.allocations.saturating_add(1);
                        return Ok((set, current_pool));
                    }
                }
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                    // Active slab pool is full or fragmented; grow by allocating a new slab pool below.
                }
                Err(e) => return Err(e.into()),
            }
        }

        let new_pool = create_slab_pool(device)?;
        self.pools.push(new_pool);
        self.current_pool_allocated = 1;

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(new_pool)
            .set_layouts(&layouts);

        // SAFETY: Newly allocated pool and layout are valid.
        let sets = unsafe { device.allocate_descriptor_sets(&alloc_info) }?;
        let set = sets
            .into_iter()
            .next()
            .ok_or_else(|| Error::CommandListState(ERR_DRIVER_ALLOCATED_ZERO_SETS.to_owned()))?;
        self.allocations = self.allocations.saturating_add(1);
        Ok((set, new_pool))
    }

    /// Gets a cached descriptor set or allocates and updates a new one.
    ///
    /// # Errors
    /// Returns [`Error`] if descriptor allocation or Vulkan update fails.
    pub fn get_or_create(
        &mut self,
        device: &ash::Device,
        kernel: &Kernel,
        bindings: &[&dyn Binding],
    ) -> Result<vk::DescriptorSet> {
        if bindings.len() > MAX_DESCRIPTOR_BINDINGS {
            return Err(Error::CommandListState(format!(
                "{ERR_BINDINGS_EXCEEDED}: {} > {MAX_DESCRIPTOR_BINDINGS}",
                bindings.len()
            )));
        }

        self.evict_destroyed_handles(device);

        let mut binding_keys = [BufferBindingKey::default(); MAX_DESCRIPTOR_BINDINGS];
        for (i, b) in bindings.iter().enumerate() {
            let slot_key = if b.binding_type().is_buffer() {
                let range = if b.size_bytes() == 0 {
                    vk::WHOLE_SIZE
                } else {
                    b.size_bytes()
                };
                BufferBindingKey::new(b.raw_buffer(), b.offset_bytes(), range)
            } else {
                BufferBindingKey::new_image(b.raw_image_view(), b.raw_sampler(), b.image_layout())
            };
            if let Some(slot) = binding_keys.get_mut(i) {
                *slot = slot_key;
            }
        }
        let Ok(binding_count) = u8::try_from(bindings.len()) else {
            return Err(Error::CommandListState(
                "binding count exceeds u8".to_owned(),
            ));
        };
        let key = DescriptorCacheKey {
            pipeline_layout: kernel.raw_pipeline_layout(),
            set_layout: kernel.raw_descriptor_set_layout(),
            binding_count,
            bindings: binding_keys,
        };

        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;

        if let Some(entry) = self.cache.get_mut(&key) {
            entry.last_used = now;
            return Ok(entry.set);
        }

        let (set, pool) =
            self.acquire_descriptor_set(device, kernel.raw_descriptor_set_layout())?;

        let mut buffer_infos = [vk::DescriptorBufferInfo::default(); MAX_DESCRIPTOR_BINDINGS];
        let mut image_infos = [vk::DescriptorImageInfo::default(); MAX_DESCRIPTOR_BINDINGS];
        for (idx, b) in bindings.iter().enumerate() {
            if b.binding_type().is_buffer() {
                let range = if b.size_bytes() == 0 {
                    vk::WHOLE_SIZE
                } else {
                    b.size_bytes()
                };
                if let Some(info) = buffer_infos.get_mut(idx) {
                    *info = vk::DescriptorBufferInfo::default()
                        .buffer(b.raw_buffer())
                        .offset(b.offset_bytes())
                        .range(range);
                }
            } else if let Some(info) = image_infos.get_mut(idx) {
                *info = vk::DescriptorImageInfo::default()
                    .sampler(b.raw_sampler())
                    .image_view(b.raw_image_view())
                    .image_layout(b.image_layout());
            }
        }

        let mut writes = [vk::WriteDescriptorSet::default(); MAX_DESCRIPTOR_BINDINGS];
        for (idx, binding) in bindings.iter().enumerate() {
            let desc_type = match binding.binding_type() {
                crate::vulkan::BindingType::Storage
                | crate::vulkan::BindingType::StorageReadOnly => vk::DescriptorType::STORAGE_BUFFER,
                crate::vulkan::BindingType::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                crate::vulkan::BindingType::StorageImage2D => vk::DescriptorType::STORAGE_IMAGE,
                crate::vulkan::BindingType::SampledImage2D
                | crate::vulkan::BindingType::SampledImage3D => vk::DescriptorType::SAMPLED_IMAGE,
                crate::vulkan::BindingType::Sampler => vk::DescriptorType::SAMPLER,
            };
            let Ok(dst_binding) = u32::try_from(idx) else {
                continue;
            };
            if let Some(write) = writes.get_mut(idx) {
                let base = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(dst_binding)
                    .descriptor_type(desc_type);
                *write = if binding.binding_type().is_buffer() {
                    let Some(info_slice) = buffer_infos.get(idx..=idx) else {
                        continue;
                    };
                    base.buffer_info(info_slice)
                } else {
                    let Some(info_slice) = image_infos.get(idx..=idx) else {
                        continue;
                    };
                    base.image_info(info_slice)
                };
            }
        }

        let active_writes = writes.get(..bindings.len()).unwrap_or(&writes);
        // SAFETY: `set` is valid, not in flight (either newly allocated or flushed after CB reset),
        // and all buffer/image infos are valid.
        unsafe {
            device.update_descriptor_sets(active_writes, &[]);
        }

        self.cache.insert(
            key,
            CacheEntry {
                set,
                pool,
                last_used: now,
            },
        );
        Ok(set)
    }

    fn push_descriptors_inline(
        &mut self,
        instance: &ash::Instance,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        kernel: &Kernel,
        bindings: &[&dyn Binding],
    ) {
        let mut buffer_infos = [vk::DescriptorBufferInfo::default(); MAX_DESCRIPTOR_BINDINGS];
        let mut image_infos = [vk::DescriptorImageInfo::default(); MAX_DESCRIPTOR_BINDINGS];
        for (idx, b) in bindings.iter().enumerate() {
            if b.binding_type().is_buffer() {
                let range = if b.size_bytes() == 0 {
                    vk::WHOLE_SIZE
                } else {
                    b.size_bytes()
                };
                if let Some(info) = buffer_infos.get_mut(idx) {
                    *info = vk::DescriptorBufferInfo::default()
                        .buffer(b.raw_buffer())
                        .offset(b.offset_bytes())
                        .range(range);
                }
            } else if let Some(info) = image_infos.get_mut(idx) {
                *info = vk::DescriptorImageInfo::default()
                    .sampler(b.raw_sampler())
                    .image_view(b.raw_image_view())
                    .image_layout(b.image_layout());
            }
        }

        let mut writes = [vk::WriteDescriptorSet::default(); MAX_DESCRIPTOR_BINDINGS];
        for (idx, binding) in bindings.iter().enumerate() {
            let desc_type = match binding.binding_type() {
                crate::vulkan::BindingType::Storage
                | crate::vulkan::BindingType::StorageReadOnly => vk::DescriptorType::STORAGE_BUFFER,
                crate::vulkan::BindingType::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                crate::vulkan::BindingType::StorageImage2D => vk::DescriptorType::STORAGE_IMAGE,
                crate::vulkan::BindingType::SampledImage2D
                | crate::vulkan::BindingType::SampledImage3D => vk::DescriptorType::SAMPLED_IMAGE,
                crate::vulkan::BindingType::Sampler => vk::DescriptorType::SAMPLER,
            };
            let Ok(dst_binding) = u32::try_from(idx) else {
                continue;
            };
            if let Some(write) = writes.get_mut(idx) {
                let base = vk::WriteDescriptorSet::default()
                    .dst_binding(dst_binding)
                    .descriptor_type(desc_type);
                *write = if binding.binding_type().is_buffer() {
                    let Some(info_slice) = buffer_infos.get(idx..=idx) else {
                        continue;
                    };
                    base.buffer_info(info_slice)
                } else {
                    let Some(info_slice) = image_infos.get(idx..=idx) else {
                        continue;
                    };
                    base.image_info(info_slice)
                };
            }
        }

        let active_writes = writes.get(..bindings.len()).unwrap_or(&writes);
        let push_desc = self
            .push_descriptor_device
            .get_or_insert_with(|| ash::khr::push_descriptor::Device::new(instance, device));
        self.push_descriptor_dispatches = self.push_descriptor_dispatches.saturating_add(1);
        // SAFETY: `command_buffer` is recording, `pipeline_layout` uses `PUSH_DESCRIPTOR_KHR`, and `active_writes` are valid.
        unsafe {
            push_desc.cmd_push_descriptor_set(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                kernel.raw_pipeline_layout(),
                0,
                active_writes,
            );
        }
    }

    /// Records descriptor bindings for a compute dispatch using `vkCmdPushDescriptorSetKHR` when
    /// `has_push_descriptors` and `push_layout_enabled` are active, or persistent cached sets otherwise (`L110.G.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if binding count exceeds capacity or descriptor acquisition fails.
    pub fn record_push_or_bind_descriptors(
        &mut self,
        instance: &ash::Instance,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        kernel: &Kernel,
        bindings: &[&dyn Binding],
        push_layout_enabled: bool,
    ) -> Result<()> {
        if bindings.len() > MAX_DESCRIPTOR_BINDINGS {
            return Err(Error::CommandListState(format!(
                "{ERR_BINDINGS_EXCEEDED}: {} > {MAX_DESCRIPTOR_BINDINGS}",
                bindings.len()
            )));
        }

        if self.has_push_descriptors && push_layout_enabled {
            self.push_descriptors_inline(instance, device, command_buffer, kernel, bindings);
            return Ok(());
        }

        let descriptor_set = self.get_or_create(device, kernel, bindings)?;
        let sets = [descriptor_set];
        // SAFETY: Pipeline layout and descriptor set are valid and compatible.
        unsafe {
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                kernel.raw_pipeline_layout(),
                0,
                &sets,
                &[],
            );
        }
        Ok(())
    }

    /// Evicts cold descriptor sets into the recycle free-list once any previously retired sets are
    /// flushed. Call only when the owning command buffer is idle (not currently executing on GPU).
    ///
    /// # Errors
    /// Returns [`Error`] on Vulkan failure.
    pub fn reset(&mut self, device: &ash::Device) -> Result<()> {
        self.evict_destroyed_handles(device);
        self.flush_retired_sets(device);

        let target_len = DESCRIPTOR_CACHE_RESET_THRESHOLD >> 1;
        if self.cache.len() <= target_len {
            return Ok(());
        }

        let mut timestamps: Vec<u64> = self.cache.values().map(|entry| entry.last_used).collect();
        timestamps.sort_unstable();
        let evict_count = self.cache.len().saturating_sub(target_len);
        let Some(&cutoff) = timestamps.get(evict_count) else {
            return Ok(());
        };

        let mut cold_keys = Vec::new();
        for (key, entry) in &self.cache {
            if entry.last_used <= cutoff {
                cold_keys.push(*key);
            }
        }

        for key in cold_keys {
            if let Some(entry) = self.cache.remove(&key) {
                let free_list = self.free_sets.entry(key.set_layout).or_default();
                if free_list.len() < MAX_FREE_SETS_PER_LAYOUT {
                    free_list.push((entry.set, entry.pool));
                } else {
                    let sets = [entry.set];
                    // SAFETY: Free individual descriptor set back to its originating pool (caller idle).
                    unsafe {
                        if let Err(err) = device.free_descriptor_sets(entry.pool, &sets) {
                            tracing::warn!(?err, "failed to free descriptor sets to pool");
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Destroys all descriptor pools and cleans up allocated sets.
    pub fn destroy(&mut self, device: &ash::Device) {
        self.cache.clear();
        self.free_sets.clear();
        self.retired_sets.clear();
        for pool in self.pools.drain(..) {
            // SAFETY: Device is valid and pool was allocated by this cache.
            unsafe {
                device.destroy_descriptor_pool(pool, None);
            }
        }
    }
}

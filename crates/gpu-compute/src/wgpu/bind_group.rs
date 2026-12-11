//! Bind group creation, descriptor set mapping, and bounded caching (`L85.A.1`).

use std::{
    collections::{HashMap, VecDeque},
    hash::{BuildHasherDefault, Hash, Hasher},
    num::NonZeroU64,
    sync::Mutex,
};

use super::buffer::WgpuBuffer;
use crate::{
    buffer::{BufferHandle, BufferRef},
    error::DeviceError,
    kernel::KernelId,
};

/// Maximum number of cached [`::wgpu::BindGroup`] entries before oldest entries are evicted (`L85.A.1`).
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_CACHED_BIND_GROUPS: usize = 16_384;
/// Maximum number of cached [`::wgpu::BindGroup`] entries on `wasm32` before oldest entries are evicted (`L85.A.1`).
#[cfg(target_arch = "wasm32")]
pub const MAX_CACHED_BIND_GROUPS: usize = 4096;

/// Error message when a non-WGPU buffer is passed into a WGPU dispatch.
const ERR_NON_WGPU_BUFFER: &str = "buffer in dispatch binding is not a valid WgpuBuffer";

/// Error message when non-zero binding size calculation fails.
const ERR_INVALID_BINDING_SIZE: &str = "buffer binding size cannot be zero";

/// Error message when mutex poisoning occurs.
const ERR_CACHE_MUTEX_POISONED: &str = "bind group cache mutex was poisoned";

/// Bound slice descriptor within a [`BindGroupKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoundSliceKey {
    /// Identifier of the underlying device buffer allocation.
    pub handle: BufferHandle,
    /// Byte offset into the buffer.
    pub offset_bytes: u64,
    /// Byte length of the bound range.
    pub len_bytes: u64,
}

impl BoundSliceKey {
    const ZERO: Self = Self {
        handle: BufferHandle(0),
        offset_bytes: 0,
        len_bytes: 0,
    };
}

const FX_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
const fn fx_mix(state: u64, word: u64) -> u64 {
    (state.rotate_left(5) ^ word).wrapping_mul(FX_HASH_K)
}

#[derive(Default)]
struct PrecomputedHasher(u64);

impl Hasher for PrecomputedHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = fx_mix(self.0, u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastKeyMap<K, V> = HashMap<K, V, BuildHasherDefault<PrecomputedHasher>>;

/// Cache key identifying a unique combination of kernel layout and bound buffer slices.
#[derive(Debug, Clone, Copy)]
pub struct BindGroupKey {
    /// Precomputed 64-bit hash across `kernel_id`, `layout_signature`, and active `bindings`.
    hash: u64,
    /// Structural signature of group-0 binding kinds and read/write flags.
    layout_signature: u64,
    /// Identifier of the kernel providing the bind group layout.
    pub kernel_id: KernelId,
    /// Number of active entries in `bindings`.
    len: u8,
    /// Inline buffer slice descriptors (zero heap allocation per lookup).
    bindings: [BoundSliceKey; crate::stream::MAX_BINDINGS_PER_DISPATCH],
}

impl BindGroupKey {
    /// Returns the active slice of bound buffer descriptors.
    #[inline]
    #[must_use]
    pub fn bindings(&self) -> &[BoundSliceKey] {
        match self.bindings.get(..usize::from(self.len)) {
            Some(slice) => slice,
            None => &self.bindings,
        }
    }
}

impl PartialEq for BindGroupKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && self.layout_signature == other.layout_signature
            && self.len == other.len
            && self.kernel_id == other.kernel_id
            && self.bindings() == other.bindings()
    }
}

impl Eq for BindGroupKey {}

impl Hash for BindGroupKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

#[derive(Debug)]
struct BindGroupCacheInner {
    map: FastKeyMap<BindGroupKey, crate::wgpu_send_sync::SendSyncWgpu<::wgpu::BindGroup>>,
    order: VecDeque<BindGroupKey>,
    capacity: usize,
}

impl BindGroupCacheInner {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            map: FastKeyMap::default(),
            order: VecDeque::new(),
            capacity: cap,
        }
    }

    fn insert(&mut self, key: &BindGroupKey, bg: ::wgpu::BindGroup) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) = self.map.entry(*key) {
            entry.insert(crate::wgpu_send_sync::SendSyncWgpu::new(bg));
            return;
        }
        while self.map.len() >= self.capacity {
            if let Some(oldest_key) = self.order.pop_front() {
                self.map.remove(&oldest_key);
            } else {
                break;
            }
        }
        self.order.push_back(*key);
        self.map
            .insert(*key, crate::wgpu_send_sync::SendSyncWgpu::new(bg));
    }

    fn evict_buffer(&mut self, buffer_id: u64) {
        if self.map.is_empty() {
            return;
        }
        self.map
            .retain(|key, _| !key.bindings().iter().any(|b| b.handle.0 == buffer_id));
        self.order.retain(|key| self.map.contains_key(key));
    }
}

/// Thread-safe bounded cache storing pre-created [`::wgpu::BindGroup`] instances (`L85.A.1`).
#[derive(Debug)]
pub struct BindGroupCache {
    entries: Mutex<BindGroupCacheInner>,
}

impl Default for BindGroupCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BindGroupCache {
    /// Creates a new empty bind group cache bounded by [`MAX_CACHED_BIND_GROUPS`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(MAX_CACHED_BIND_GROUPS)
    }

    /// Creates a new bind group cache with an explicit maximum capacity (`L85.A.1`).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Mutex::new(BindGroupCacheInner::new(capacity)),
        }
    }

    /// Returns the current number of cached bind groups.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.lock().map_or(0, |guard| guard.map.len())
    }

    /// Returns `true` if no bind groups are currently cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the maximum capacity of this bind group cache.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries
            .lock()
            .map_or(MAX_CACHED_BIND_GROUPS, |guard| guard.capacity)
    }

    /// Returns `true` if any cached bind group references `buffer_id`.
    #[must_use]
    pub fn contains_buffer(&self, buffer_id: u64) -> bool {
        self.entries.lock().is_ok_and(|guard| {
            guard
                .map
                .keys()
                .any(|k| k.bindings().iter().any(|b| b.handle.0 == buffer_id))
        })
    }

    /// Evicts all cached bind groups that reference the released buffer `buffer_id` (`L85.A.1`).
    ///
    /// Wired into [`WgpuBuffer`] drop so dropped buffers do not remain pinned in [`BindGroupCache`].
    pub fn evict_buffer(&self, buffer_id: u64) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.evict_buffer(buffer_id);
    }

    /// Clears all cached bind groups (`L165.E.1`).
    pub fn clear(&self) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.map.clear();
        guard.order.clear();
    }

    /// Retrieves an existing cached bind group or creates a new one, evicting the oldest entry
    /// if the cache reaches capacity (`MAX_CACHED_BIND_GROUPS`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if downcasting fails or the cache lock is poisoned.
    pub fn get_or_create(
        &self,
        device: &::wgpu::Device,
        kernel_id: KernelId,
        layout: &::wgpu::BindGroupLayout,
        bindings: &[BufferRef<'_>],
    ) -> Result<::wgpu::BindGroup, DeviceError> {
        self.get_or_create_with_signature(device, kernel_id, 0, layout, bindings)
    }

    /// Retrieves an existing cached bind group matching `(kernel_id, layout_signature, bindings)`
    /// or creates a new one, preventing layout collisions when distinct pipelines share a `KernelId`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if downcasting fails or the cache lock is poisoned.
    pub fn get_or_create_with_signature(
        &self,
        device: &::wgpu::Device,
        kernel_id: KernelId,
        layout_signature: u64,
        layout: &::wgpu::BindGroupLayout,
        bindings: &[BufferRef<'_>],
    ) -> Result<::wgpu::BindGroup, DeviceError> {
        if bindings.len() > crate::stream::MAX_BINDINGS_PER_DISPATCH {
            return Err(DeviceError::Backend {
                message: format!(
                    "kernel `{}` received {} bindings, exceeding MAX_BINDINGS_PER_DISPATCH ({})",
                    kernel_id,
                    bindings.len(),
                    crate::stream::MAX_BINDINGS_PER_DISPATCH
                ),
            });
        }
        let len_u8 = u8::try_from(bindings.len()).map_err(|e| DeviceError::Backend {
            message: format!("binding count overflow: {e}"),
        })?;
        let mut h = fx_mix(fx_mix(0, u64::from(len_u8)), layout_signature);
        for &byte in kernel_id.as_str().as_bytes() {
            h = fx_mix(h, u64::from(byte));
        }
        let mut key_bindings = [BoundSliceKey::ZERO; crate::stream::MAX_BINDINGS_PER_DISPATCH];
        for (slot, b) in key_bindings.iter_mut().zip(bindings.iter()) {
            let handle = b.buffer.handle();
            let offset_bytes = b.offset_bytes;
            let len_bytes = b.len_bytes;
            h = fx_mix(fx_mix(fx_mix(h, handle.0), offset_bytes), len_bytes);
            *slot = BoundSliceKey {
                handle,
                offset_bytes,
                len_bytes,
            };
        }
        let key = BindGroupKey {
            hash: h,
            layout_signature,
            kernel_id,
            len: len_u8,
            bindings: key_bindings,
        };

        let cached = {
            let guard = self.entries.lock().map_err(|e| DeviceError::Backend {
                message: format!("{ERR_CACHE_MUTEX_POISONED}: {e}"),
            })?;
            guard.map.get(&key).map(|slot| slot.inner().clone())
        };

        if let Some(bg) = cached {
            return Ok(bg);
        }

        let mut entries = Vec::with_capacity(bindings.len());
        for (i, b) in bindings.iter().enumerate() {
            let wgpu_buf = b
                .buffer
                .as_any()
                .downcast_ref::<WgpuBuffer>()
                .ok_or_else(|| DeviceError::Backend {
                    message: ERR_NON_WGPU_BUFFER.to_owned(),
                })?;

            let binding_idx = u32::try_from(i).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;

            let non_zero_size =
                NonZeroU64::new(b.len_bytes).ok_or_else(|| DeviceError::Backend {
                    message: ERR_INVALID_BINDING_SIZE.to_owned(),
                })?;

            entries.push(::wgpu::BindGroupEntry {
                binding: binding_idx,
                resource: ::wgpu::BindingResource::Buffer(::wgpu::BufferBinding {
                    buffer: wgpu_buf.raw_buffer(),
                    offset: b.offset_bytes,
                    size: Some(non_zero_size),
                }),
            });
        }

        let bg = device.create_bind_group(&::wgpu::BindGroupDescriptor {
            label: Some(kernel_id.as_str()),
            layout,
            entries: &entries,
        });

        {
            let mut guard = self.entries.lock().map_err(|e| DeviceError::Backend {
                message: format!("{ERR_CACHE_MUTEX_POISONED}: {e}"),
            })?;
            guard.insert(&key, bg.clone());
        }
        Ok(bg)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::BindGroupCache;
    use crate::{
        buffer::{BufferDesc, BufferRef},
        device::ComputeDevice,
        kernel::KernelId,
        wgpu::WgpuDevice,
    };

    #[test]
    fn get_or_create_rejects_binding_count_exceeding_max_bindings_per_dispatch() {
        let Ok(dev) = WgpuDevice::new() else {
            return;
        };
        let buf = dev
            .alloc(&BufferDesc::storage(16))
            .expect("alloc test buffer");
        let empty_layout =
            dev.raw_device()
                .create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
                    label: Some("empty_test_layout"),
                    entries: &[],
                });
        let cache = BindGroupCache::new();
        let over_limit_count = crate::stream::MAX_BINDINGS_PER_DISPATCH + 1;
        let refs: Vec<BufferRef<'_>> = (0..over_limit_count)
            .map(|_idx| BufferRef::entire(buf.as_ref()))
            .collect();
        let err = cache
            .get_or_create(
                dev.raw_device(),
                KernelId::new("over_limit_test"),
                &empty_layout,
                &refs,
            )
            .expect_err(
                "bindings > MAX_BINDINGS_PER_DISPATCH must return Err instead of truncating key",
            );
        assert!(err.to_string().contains("MAX_BINDINGS_PER_DISPATCH"));
    }
}

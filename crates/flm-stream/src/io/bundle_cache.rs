//! Bounded host/Wasm RAM LRU cache for positional-read MoE expert bundles.
//!
//! Non-mapped sources (such as browser OPFS [`flm_safetensors::ByteSource`] handles on `wasm32`)
//! have no OS `mmap` page cache, so evicting an expert from the GPU [`SlotPool`] would otherwise
//! re-read all nine quantized weight/scale/bias slices from OPFS on the next demand miss.
//! [`PreadBundleCache`] provides a lazily populated, fixed-capacity Tier-2 RAM cache that recycles
//! evicted bundle buffers in place with zero steady-state heap churn while keeping `wasm32` linear
//! memory strictly bounded well below the 4 GiB address ceiling.

use std::collections::HashMap;

use flm_common::{ExpertId, LayerIdx};

use super::TaskError;
use crate::{residency::Ticket, slots::SlotPool, store::ExpertStore};

/// Hard ceiling (`1.5 GiB`) on the Tier-2 Wasm linear-memory expert cache.
///
/// Leaves more than `2.1 GiB` of 32-bit address space free for the engine runtime, tokenizer,
/// activations, staging buffers, and allocator metadata.
pub const WASM32_MAX_BUNDLE_CACHE_BYTES: u64 = 1_536 * 1024 * 1024;

/// Fraction denominator (`1/3`) of the reported browser tab budget assigned to the Tier-2 cache.
pub const WASM32_AVAIL_CACHE_DIVISOR: u64 = 3;

/// Strongly-typed snapshot of Tier-2 positional-read RAM expert bundle cache counters (`L185.C`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PreadBundleCacheStats {
    /// Number of expert bundle transfers served from the Tier-2 RAM cache without re-reading the backing source.
    pub hits: u64,
    /// Number of cold expert bundle misses populated from the backing positional-read source.
    pub misses: u64,
    /// Number of expert bundle slots currently allocated and resident in Tier-2 RAM.
    pub resident_entries: usize,
    /// Maximum configured Tier-2 RAM bundle slot capacity.
    pub max_entries: usize,
    /// Byte capacity per cached expert bundle slot.
    pub slot_bytes: usize,
}

/// Compute the bounded Tier-2 bundle cache capacity (in entries) for `avail_bytes` and `slot_bytes`.
#[must_use]
pub fn compute_bundle_cache_entries(avail_bytes: u64, slot_bytes: usize) -> usize {
    if slot_bytes == 0 {
        return 0;
    }
    let budget_bytes = avail_bytes
        .div_euclid(WASM32_AVAIL_CACHE_DIVISOR)
        .min(WASM32_MAX_BUNDLE_CACHE_BYTES);
    let slot_u64 = slot_bytes as u64;
    let entries_u64 = budget_bytes.div_euclid(slot_u64);
    match usize::try_from(entries_u64) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::warn!(error = %err, entries_u64, "bundle cache entry count overflowed usize");
            0
        }
    }
}

#[derive(Debug)]
struct CachedBundleSlot {
    key: (LayerIdx, ExpertId),
    last_used: u64,
    valid_len: usize,
    data: Vec<u8>,
}

/// Fixed-capacity LRU cache of packed MoE expert bundles in host/Wasm RAM.
#[derive(Debug)]
pub(super) struct PreadBundleCache {
    max_entries: usize,
    slot_bytes: usize,
    clock: u64,
    index: HashMap<(LayerIdx, ExpertId), usize>,
    slots: Vec<CachedBundleSlot>,
    hits: u64,
    misses: u64,
}

impl PreadBundleCache {
    /// Construct an empty, lazily allocated cache holding up to `max_entries` bundles.
    #[must_use]
    pub(super) fn new(max_entries: usize, slot_bytes: usize) -> Self {
        Self {
            max_entries,
            slot_bytes,
            clock: 0,
            index: HashMap::new(),
            slots: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Construct the default Tier-2 bundle cache for the active target, or `None` when native OS
    /// page caching already backs positional reads.
    #[must_use]
    pub(super) fn default_for_non_mapped_store(slot_bytes: usize) -> Option<Self> {
        if !cfg!(target_arch = "wasm32") || slot_bytes == 0 {
            return None;
        }
        let avail_bytes = match crate::meminfo::read_mem_available_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::debug!(error = %err, "Tier-2 bundle cache skipped; browser memory unknown");
                return None;
            }
        };
        let max_entries = compute_bundle_cache_entries(avail_bytes, slot_bytes);
        if max_entries == 0 {
            return None;
        }
        tracing::info!(
            max_entries,
            slot_bytes,
            max_mib = (max_entries as u64).saturating_mul(slot_bytes as u64) >> 20,
            "Configured Tier-2 Wasm RAM expert bundle LRU cache"
        );
        Some(Self::new(max_entries, slot_bytes))
    }

    /// Return `(hits, misses, resident_entries)`.
    #[must_use]
    pub(super) const fn stats(&self) -> (u64, u64, usize) {
        (self.hits, self.misses, self.slots.len())
    }

    /// Return the configured maximum entry capacity of this cache.
    #[must_use]
    pub(super) const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Populate `ticket.slot` from the Tier-2 cache on hit, or read from `store`, insert/evict
    /// LRU in place, and write through to `slot_pool` on miss.
    pub(super) fn transfer_or_populate(
        &mut self,
        store: &ExpertStore,
        slot_pool: &dyn SlotPool,
        ticket: &Ticket,
    ) -> Result<(), TaskError> {
        let key = (ticket.layer, ticket.expert);
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;

        if let Some(&entry_idx) = self.index.get(&key)
            && let Some(entry) = self.slots.get_mut(entry_idx)
        {
            entry.last_used = stamp;
            let bytes = entry.data.get(..entry.valid_len).ok_or_else(|| {
                tracing::error!(valid_len = entry.valid_len, "cached bundle length invalid");
                TaskError::LoadFailed
            })?;
            slot_pool.write_slot(ticket.slot, bytes).map_err(|err| {
                tracing::error!(
                    layer = ticket.layer.get(),
                    expert = ticket.expert.get(),
                    error = %err,
                    "Failed writing cached expert bundle into GPU slot"
                );
                TaskError::WriteFailed
            })?;
            self.hits = self.hits.saturating_add(1);
            return Ok(());
        }

        self.populate_with(
            key,
            stamp,
            |buf| {
                store
                    .read_bundle_dynamic(ticket.layer, ticket.expert, buf)
                    .map_err(|err| {
                        tracing::error!(
                            layer = ticket.layer.get(),
                            expert = ticket.expert.get(),
                            error = %err,
                            "pread bundle read failed during cache fill"
                        );
                        TaskError::LoadFailed
                    })
            },
            |bytes| {
                slot_pool.write_slot(ticket.slot, bytes).map_err(|err| {
                    tracing::error!(
                        layer = ticket.layer.get(),
                        expert = ticket.expert.get(),
                        error = %err,
                        "Failed writing freshly cached bundle into GPU slot"
                    );
                    TaskError::WriteFailed
                })
            },
        )
    }

    fn populate_with<R, W>(
        &mut self,
        key: (LayerIdx, ExpertId),
        stamp: u64,
        read_fn: R,
        write_fn: W,
    ) -> Result<(), TaskError>
    where
        R: FnOnce(&mut [u8]) -> Result<usize, TaskError>,
        W: FnOnce(&[u8]) -> Result<(), TaskError>,
    {
        if self.slots.len() < self.max_entries {
            let mut data = vec![0u8; self.slot_bytes];
            let written = read_fn(&mut data)?;
            let slice = data.get(..written).ok_or_else(|| {
                tracing::error!(written, cap = data.len(), "bundle read overflowed slot");
                TaskError::LoadFailed
            })?;
            write_fn(slice)?;
            let idx = self.slots.len();
            self.slots.push(CachedBundleSlot {
                key,
                last_used: stamp,
                valid_len: written,
                data,
            });
            self.index.insert(key, idx);
            self.misses = self.misses.saturating_add(1);
            return Ok(());
        }

        let victim_idx = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|&(_, slot)| slot.last_used)
            .map(|(idx, _)| idx)
            .ok_or(TaskError::LoadFailed)?;

        let slot = self
            .slots
            .get_mut(victim_idx)
            .ok_or(TaskError::LoadFailed)?;
        let old_key = slot.key;
        self.index.remove(&old_key);

        slot.valid_len = 0;
        let written = read_fn(&mut slot.data)?;
        let slice = slot.data.get(..written).ok_or_else(|| {
            tracing::error!(
                written,
                cap = slot.data.len(),
                "bundle read overflowed slot"
            );
            TaskError::LoadFailed
        })?;
        slot.key = key;
        slot.last_used = stamp;
        slot.valid_len = written;
        self.index.insert(key, victim_idx);
        self.misses = self.misses.saturating_add(1);
        write_fn(slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_caps_at_wasm_ceiling_and_scales_on_mobile() {
        let gib = 1024_u64 * 1024 * 1024;
        let slot_35b = 1_769_472_usize;
        // 6 GiB desktop -> min(2 GiB, 1.5 GiB) = 1.5 GiB -> 909 slots (~1,536 MiB)
        let desktop_entries = compute_bundle_cache_entries(6 * gib, slot_35b);
        assert_eq!(
            desktop_entries,
            usize::try_from(WASM32_MAX_BUNDLE_CACHE_BYTES.div_euclid(slot_35b as u64))
                .expect("fits in usize")
        );
        assert!((desktop_entries as u64) * (slot_35b as u64) <= WASM32_MAX_BUNDLE_CACHE_BYTES);

        // 384 MiB constrained mobile tab -> 128 MiB Tier-2 cache (< 1.5 GiB ceiling)
        let mobile_entries = compute_bundle_cache_entries(384 * 1024 * 1024, slot_35b);
        assert!(mobile_entries > 70 && mobile_entries < desktop_entries);
        assert_eq!(compute_bundle_cache_entries(6 * gib, 0), 0);
    }

    #[test]
    fn cache_is_lazy_and_recycles_lru_slot_in_place() {
        let mut cache = PreadBundleCache::new(2, 8);
        assert_eq!(cache.stats(), (0, 0, 0));

        let k0 = (LayerIdx::new(0), ExpertId::new(1));
        let k1 = (LayerIdx::new(0), ExpertId::new(2));
        let k2 = (LayerIdx::new(1), ExpertId::new(3));

        cache
            .populate_with(
                k0,
                1,
                |buf| {
                    buf[..4].copy_from_slice(&[1, 2, 3, 4]);
                    Ok(4)
                },
                |s| {
                    assert_eq!(s, &[1, 2, 3, 4]);
                    Ok(())
                },
            )
            .expect("insert k0");
        cache
            .populate_with(
                k1,
                2,
                |buf| {
                    buf[..4].copy_from_slice(&[5, 6, 7, 8]);
                    Ok(4)
                },
                |s| {
                    assert_eq!(s, &[5, 6, 7, 8]);
                    Ok(())
                },
            )
            .expect("insert k1");
        assert_eq!(cache.stats(), (0, 2, 2));

        // Touch k0 at clock=3 so k1 (clock=2) becomes the LRU victim.
        let k0_idx = *cache.index.get(&k0).expect("k0 resident");
        let k1_idx = *cache.index.get(&k1).expect("k1 resident");
        let k1_buf_ptr = cache.slots[k1_idx].data.as_ptr();
        cache.slots[k0_idx].last_used = 3;

        cache
            .populate_with(
                k2,
                4,
                |buf| {
                    buf[..4].copy_from_slice(&[9, 10, 11, 12]);
                    Ok(4)
                },
                |s| {
                    assert_eq!(s, &[9, 10, 11, 12]);
                    Ok(())
                },
            )
            .expect("evict k1 for k2");

        assert_eq!(cache.slots.len(), 2);
        assert_eq!(cache.max_entries(), 2);
        assert!(cache.index.contains_key(&k0));
        assert!(!cache.index.contains_key(&k1));
        assert!(cache.index.contains_key(&k2));
        let k2_idx = *cache.index.get(&k2).expect("k2 resident");
        assert_eq!(
            k2_idx, k1_idx,
            "LRU victim slot index must be reused in place"
        );
        assert_eq!(
            cache.slots[k2_idx].data.as_ptr(),
            k1_buf_ptr,
            "LRU victim Vec<u8> allocation must be recycled in place without heap reallocation"
        );
    }

    #[derive(Debug)]
    struct CountingPreadByteSource {
        bytes: Vec<u8>,
        reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl flm_safetensors::ByteSource for CountingPreadByteSource {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
            self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let start = usize::try_from(offset)
                .map_err(|err| flm_common::Error::Tensor(format!("offset overflow: {err}")))?;
            let end = start
                .checked_add(buf.len())
                .ok_or_else(|| flm_common::Error::Tensor("length overflow".to_owned()))?;
            let slice = self
                .bytes
                .get(start..end)
                .ok_or_else(|| flm_common::Error::Tensor("pread out of bounds".to_owned()))?;
            buf.copy_from_slice(slice);
            Ok(())
        }

        fn advise(
            &self,
            _range: std::ops::Range<usize>,
            _advice: flm_safetensors::Advice,
        ) -> flm_common::Result<()> {
            Ok(())
        }

        fn warm(&self, _range: std::ops::Range<usize>) {}
    }

    #[test]
    fn io_pool_inline_and_worker_threads_share_pread_bundle_cache_semantics() {
        const TEST_EXPERTS: usize = 8;
        const CACHE_CAP: usize = 2;
        const POOL_SLOTS: usize = 2;

        let spec = flm_testkit::TinyModelSpec {
            num_layers: 2,
            num_experts: TEST_EXPERTS,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 256,
        };
        let raw_st = spec.generate_safetensors_bytes();
        let slot_bytes = crate::store::bundle_bytes_for_dims(
            spec.hidden_size,
            spec.intermediate_size,
            spec.group_size,
        );

        let mapped_st = flm_safetensors::SafeTensors::from_bytes(&raw_st).expect("parse mapped st");
        let mapped_store = ExpertStore::new(std::sync::Arc::new(mapped_st));
        let mut expected_e0 = vec![0u8; slot_bytes];
        let written_e0 = mapped_store
            .read_bundle_dynamic(LayerIdx::new(1), ExpertId::new(0), &mut expected_e0)
            .expect("read reference bundle e0");
        assert_eq!(written_e0, slot_bytes);

        for worker_threads in [0usize, 2usize] {
            let read_counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let st = flm_safetensors::SafeTensors::from_source(Box::new(CountingPreadByteSource {
                bytes: raw_st.clone(),
                reads: std::sync::Arc::clone(&read_counter),
            }))
            .expect("parse non-mapped st");
            assert!(st.source().as_slice().is_none());
            let store = std::sync::Arc::new(ExpertStore::new(std::sync::Arc::new(st)));
            let host_pool = std::sync::Arc::new(
                crate::slots::VulkanSlotPool::new_host(POOL_SLOTS, slot_bytes).expect("host pool"),
            );
            let cloned_pool = std::sync::Arc::clone(&host_pool);
            let slot_pool: std::sync::Arc<dyn SlotPool> = cloned_pool;
            let io_pool = crate::IoPool::new_with_pread_cache_entries(
                store,
                slot_pool,
                worker_threads,
                Some(CACHE_CAP),
            );
            assert_eq!(io_pool.pread_cache_stats(), Some((0, 0, 0)));
            assert_eq!(io_pool.pread_cache_max_entries(), Some(CACHE_CAP));

            let reads_after_open = read_counter.load(std::sync::atomic::Ordering::SeqCst);
            let t0 = Ticket::with_priority(
                1,
                LayerIdx::new(1),
                ExpertId::new(0),
                flm_common::SlotId::new(0),
                crate::residency::Priority::High,
            );
            let t1 = Ticket::with_priority(
                2,
                LayerIdx::new(1),
                ExpertId::new(1),
                flm_common::SlotId::new(1),
                crate::residency::Priority::High,
            );
            io_pool.submit_batch(&[t0, t1]).expect("cold submit_batch");
            io_pool.wait_tickets(&[t0, t1]).expect("cold wait_tickets");
            assert_eq!(io_pool.pread_cache_stats(), Some((0, 2, 2)));
            let reads_after_cold = read_counter.load(std::sync::atomic::Ordering::SeqCst);
            assert!(reads_after_cold > reads_after_open);

            // Overwrite GPU slot 0 with expert 1 first, then reload expert 0 from Tier-2 cache.
            host_pool
                .zero_slot(flm_common::SlotId::new(0))
                .expect("zero slot 0");
            let t_warm = Ticket::with_priority(
                3,
                LayerIdx::new(1),
                ExpertId::new(0),
                flm_common::SlotId::new(0),
                crate::residency::Priority::High,
            );
            io_pool.submit_batch(&[t_warm]).expect("warm submit_batch");
            io_pool.wait_tickets(&[t_warm]).expect("warm wait_tickets");
            assert_eq!(
                read_counter.load(std::sync::atomic::Ordering::SeqCst),
                reads_after_cold,
                "warm Tier-2 cache hit must perform zero backing ByteSource reads (threads={worker_threads})"
            );
            assert_eq!(io_pool.pread_cache_stats(), Some((1, 2, 2)));

            let mut actual_e0 = vec![0u8; slot_bytes];
            host_pool
                .read_slot(flm_common::SlotId::new(0), &mut actual_e0)
                .expect("read slot 0");
            assert_eq!(actual_e0, expected_e0);

            let mut residency = crate::ResidencyManager::new(POOL_SLOTS);
            residency.sync_pread_cache_stats(Some(&io_pool));
            assert_eq!(
                residency.pread_cache_stats(),
                Some(PreadBundleCacheStats {
                    hits: 1,
                    misses: 2,
                    resident_entries: 2,
                    max_entries: CACHE_CAP,
                    slot_bytes,
                })
            );
        }
    }
}

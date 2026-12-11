//! Platform-agnostic 64-bit [`flm_safetensors::ByteSource`] weight store for Strata packs (`L191.C`).
//!
//! Uses zero-copy slice borrows in resident mode and bounded `read_exact_at_u64` streaming for
//! OPFS or `pread` handles so `wasm32` linear heap stays `< 512 MiB`.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_common::{Error, Result, memory_budget::ResolvedStrataResidency};
use flm_quant::{q8_act::BlockQ8_1, strata::strata_type_row_bytes};
use flm_safetensors::{Advice, ByteSource};

use super::{
    super::{
        layout::{LayerBytes, LayerLayout, TrunkLayout},
        num::{sub, sub_mut},
    },
    LowRamPinOptions, StreamStagingBuffers, coalesce_sorted_expert_runs, dispatch_linear_gemv,
};

/// Maximum expert LRU cache budget on `wasm32` (`64 MiB`: keeps total WASM heap `< 512 MiB`).
#[cfg(target_arch = "wasm32")]
const DEFAULT_EXPERT_CACHE_BUDGET_BYTES: usize = 64 * 1_024 * 1_024;
/// Maximum expert LRU cache budget on 64-bit native `ByteSource` backends (`128 MiB`).
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_EXPERT_CACHE_BUDGET_BYTES: usize = 128 * 1_024 * 1_024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ExpertCacheKey {
    layer_offset: u64,
    eid: u32,
}

struct BoundedExpertBlobCache {
    budget_bytes: usize,
    used_bytes: usize,
    entries: HashMap<ExpertCacheKey, Vec<u8>>,
    lru_order: VecDeque<ExpertCacheKey>,
}

impl BoundedExpertBlobCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            lru_order: VecDeque::new(),
        }
    }

    fn get_into(&mut self, key: ExpertCacheKey, dst: &mut [u8]) -> bool {
        let Some(blob) = self.entries.get(&key) else {
            return false;
        };
        if blob.len() != dst.len() {
            return false;
        }
        dst.copy_from_slice(blob);
        if self.lru_order.back().copied() != Some(key) {
            self.lru_order.retain(|&k| k != key);
            self.lru_order.push_back(key);
        }
        true
    }

    fn insert(&mut self, key: ExpertCacheKey, data: &[u8]) {
        let len = data.len();
        if len == 0 || len > self.budget_bytes {
            return;
        }
        if let Some(existing) = self.entries.get_mut(&key) {
            if existing.len() == len {
                existing.copy_from_slice(data);
                if self.lru_order.back().copied() != Some(key) {
                    self.lru_order.retain(|&k| k != key);
                    self.lru_order.push_back(key);
                }
                return;
            }
            self.used_bytes = self.used_bytes.saturating_sub(existing.len());
            self.entries.remove(&key);
            self.lru_order.retain(|&k| k != key);
        }
        while self.used_bytes.saturating_add(len) > self.budget_bytes {
            let Some(oldest) = self.lru_order.pop_front() else {
                self.used_bytes = 0;
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.len());
            }
        }
        self.entries.insert(key, data.to_vec());
        self.lru_order.push_back(key);
        self.used_bytes = self.used_bytes.saturating_add(len);
    }

    fn clear_all(&mut self) -> u64 {
        let freed = self.used_bytes as u64;
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.lru_order.clear();
        self.lru_order.shrink_to_fit();
        self.used_bytes = 0;
        freed
    }
}

/// Platform-agnostic [`flm_safetensors::ByteSource`]-backed Strata weight store (`L191.C`).
pub struct StrataByteSourceStore {
    skeleton: Arc<dyn ByteSource>,
    latent_dense: Arc<dyn ByteSource>,
    experts: Arc<dyn ByteSource>,
    residency: ResolvedStrataResidency,
    pin_du_slice: bool,
    keep_lm_head_slice: bool,
    output_hc_bytes: Vec<u8>,
    layer_scratch: Option<Mutex<Vec<u8>>>,
    expert_cache: Option<Mutex<BoundedExpertBlobCache>>,
    expert_cache_hits: AtomicU64,
    expert_cache_misses: AtomicU64,
    expert_coalesced_reads: AtomicU64,
}

impl std::fmt::Debug for StrataByteSourceStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrataByteSourceStore")
            .field("residency", &self.residency)
            .field("skeleton_len", &self.skeleton.len_u64())
            .field("latent_dense_len", &self.latent_dense.len_u64())
            .field("experts_len", &self.experts.len_u64())
            .field("has_layer_scratch", &self.layer_scratch.is_some())
            .finish_non_exhaustive()
    }
}

impl StrataByteSourceStore {
    /// Validate archive sizes and construct a [`StrataByteSourceStore`] without reading multi-GB payloads.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::Tensor`] on size mismatch or `output_hc` read failure.
    pub fn open(
        residency: ResolvedStrataResidency,
        pins: LowRamPinOptions,
        skeleton: Arc<dyn ByteSource>,
        latent_dense: Arc<dyn ByteSource>,
        experts: Arc<dyn ByteSource>,
        layout: &TrunkLayout,
        experts_total_bytes: u64,
    ) -> Result<Self> {
        if experts.len_u64() != experts_total_bytes {
            return Err(Error::Config(format!(
                "experts ByteSource size {} B != expected {experts_total_bytes} B from native_experts.txt",
                experts.len_u64()
            )));
        }
        let mut output_hc_bytes = vec![0u8; layout.output_hc_bytes];
        if layout.output_hc_bytes > 0 {
            skeleton.read_exact_at_u64(layout.output_hc_start, &mut output_hc_bytes)?;
        }

        let skeleton_resident =
            residency == ResolvedStrataResidency::ResidentFast && skeleton.as_slice().is_some();
        let layer_scratch =
            (!skeleton_resident).then(|| Mutex::new(vec![0u8; layout.max_packed_layer_bytes]));
        let experts_resident =
            residency == ResolvedStrataResidency::ResidentFast && experts.as_slice().is_some();
        let expert_cache = (!experts_resident).then(|| {
            Mutex::new(BoundedExpertBlobCache::new(
                DEFAULT_EXPERT_CACHE_BUDGET_BYTES,
            ))
        });

        Ok(Self {
            skeleton,
            latent_dense,
            experts,
            residency,
            pin_du_slice: pins.pin_du_mmap,
            keep_lm_head_slice: pins.keep_lm_head_resident,
            output_hc_bytes,
            layer_scratch,
            expert_cache,
            expert_cache_hits: AtomicU64::new(0),
            expert_cache_misses: AtomicU64::new(0),
            expert_coalesced_reads: AtomicU64::new(0),
        })
    }

    /// Return `(hits, misses, physical_coalesced_reads)` for the streamed expert blob LRU cache.
    #[must_use]
    pub fn expert_cache_stats(&self) -> (u64, u64, u64) {
        (
            self.expert_cache_hits.load(Ordering::Relaxed),
            self.expert_cache_misses.load(Ordering::Relaxed),
            self.expert_coalesced_reads.load(Ordering::Relaxed),
        )
    }

    /// Residency tier configured for this store.
    #[inline]
    #[must_use]
    pub const fn residency(&self) -> ResolvedStrataResidency {
        self.residency
    }

    /// Returns `true` when `model-skeleton.gguf` exposes a resident zero-copy slice.
    #[inline]
    #[must_use]
    pub fn has_resident_skeleton(&self) -> bool {
        self.residency == ResolvedStrataResidency::ResidentFast
            && self.skeleton.as_slice().is_some()
    }

    /// Borrow the full `latent_dense` slice when resident or pinned in memory.
    #[inline]
    #[must_use]
    pub fn resident_du_bytes(&self) -> Option<&[u8]> {
        if self.residency == ResolvedStrataResidency::ResidentFast || self.pin_du_slice {
            self.latent_dense.as_slice()
        } else {
            None
        }
    }

    /// Borrow the full `experts.bin` slice when resident in memory.
    #[inline]
    #[must_use]
    pub fn resident_experts_bytes(&self) -> Option<&[u8]> {
        if self.residency == ResolvedStrataResidency::ResidentFast {
            self.experts.as_slice()
        } else {
            None
        }
    }

    /// Read a byte range `[offset, offset + dst.len())` from `model-skeleton.gguf` into `dst` (`L191.C`).
    ///
    /// # Errors
    /// Propagates any [`flm_safetensors::ByteSource::read_exact_at_u64`] error.
    #[inline]
    pub fn read_skeleton_range(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.skeleton.read_exact_at_u64(offset, dst)
    }

    /// Read a byte range `[offset, offset + dst.len())` from `latent_dense` into `dst`.
    ///
    /// # Errors
    /// Propagates any [`flm_safetensors::ByteSource::read_exact_at_u64`] error.
    #[inline]
    pub fn read_du_range(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.latent_dense.read_exact_at_u64(offset, dst)
    }

    /// Stream `sorted_eids` expert blobs (`blob_bytes` each) from `layer_offset` into `dst_all`.
    ///
    /// # Errors
    /// Propagates any [`flm_safetensors::ByteSource::read_exact_at_u64`] error.
    pub fn read_experts_sorted(
        &self,
        layer_offset: u64,
        blob_bytes: usize,
        sorted_eids: &[usize],
        dst_all: &mut [u8],
    ) -> Result<()> {
        let count = sorted_eids.len();
        if count == 0 || blob_bytes == 0 {
            return Ok(());
        }
        let staged_mut = sub_mut(dst_all, 0, count * blob_bytes);
        if count >= 2
            && self.experts.as_slice().is_some()
            && flm_quant::strata::strata_worker_count() > 1
        {
            let mut io_errs: Vec<Option<Error>> =
                std::iter::repeat_with(|| None).take(count).collect();
            flm_common::parallel_scoped::scoped_chunks2_mut(
                staged_mut,
                blob_bytes,
                &mut io_errs,
                1,
                |slot, dst, es| {
                    if let Some(&eid) = sorted_eids.get(slot) {
                        let off = layer_offset + (eid as u64) * (blob_bytes as u64);
                        if let Err(err) = self.experts.read_exact_at_u64(off, dst)
                            && let Some(e_slot) = es.first_mut()
                        {
                            *e_slot = Some(err);
                        }
                    }
                },
            );
            if let Some(err) = io_errs.into_iter().flatten().next() {
                return Err(err);
            }
            return Ok(());
        }

        let mut uncached_eids: Vec<usize> = Vec::with_capacity(count);
        let mut uncached_slots: Vec<usize> = Vec::with_capacity(count);
        if let Some(ref cache_mtx) = self.expert_cache {
            let mut cache = match cache_mtx.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (slot, &eid) in sorted_eids.iter().enumerate() {
                let Ok(eid_u32) = u32::try_from(eid) else {
                    uncached_eids.push(eid);
                    uncached_slots.push(slot);
                    continue;
                };
                let key = ExpertCacheKey {
                    layer_offset,
                    eid: eid_u32,
                };
                let dst = sub_mut(staged_mut, slot * blob_bytes, blob_bytes);
                if cache.get_into(key, dst) {
                    self.expert_cache_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.expert_cache_misses.fetch_add(1, Ordering::Relaxed);
                    uncached_eids.push(eid);
                    uncached_slots.push(slot);
                }
            }
        } else {
            for (slot, &eid) in sorted_eids.iter().enumerate() {
                uncached_eids.push(eid);
                uncached_slots.push(slot);
            }
        }

        if uncached_eids.is_empty() {
            return Ok(());
        }

        let runs = coalesce_sorted_expert_runs(&uncached_eids);
        for &(first_eid, run_idx, run_len) in &runs {
            let Some(&first_slot) = uncached_slots.get(run_idx) else {
                continue;
            };
            let slots_contiguous = uncached_slots
                .get(run_idx..run_idx + run_len)
                .is_some_and(|slice| slice.iter().enumerate().all(|(i, &s)| s == first_slot + i));
            if slots_contiguous {
                let off = layer_offset + (first_eid as u64) * (blob_bytes as u64);
                self.experts.read_exact_at_u64(
                    off,
                    sub_mut(staged_mut, first_slot * blob_bytes, run_len * blob_bytes),
                )?;
                self.expert_coalesced_reads.fetch_add(1, Ordering::Relaxed);
            } else {
                for sub_i in 0..run_len {
                    let Some(&slot) = uncached_slots.get(run_idx + sub_i) else {
                        continue;
                    };
                    let eid = first_eid + sub_i;
                    let off = layer_offset + (eid as u64) * (blob_bytes as u64);
                    self.experts.read_exact_at_u64(
                        off,
                        sub_mut(staged_mut, slot * blob_bytes, blob_bytes),
                    )?;
                    self.expert_coalesced_reads.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        if let Some(ref cache_mtx) = self.expert_cache {
            let mut cache = match cache_mtx.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (&eid, &slot) in uncached_eids.iter().zip(uncached_slots.iter()) {
                match u32::try_from(eid) {
                    Ok(eid_u32) => {
                        let key = ExpertCacheKey {
                            layer_offset,
                            eid: eid_u32,
                        };
                        cache.insert(key, sub(staged_mut, slot * blob_bytes, blob_bytes));
                    }
                    Err(err) => {
                        tracing::trace!(?err, eid, "expert ID exceeded u32; skipping cache insert");
                    }
                }
            }
            drop(cache);
        }
        Ok(())
    }

    /// Borrow or read a single `token_embd.weight` row at `file_off` (`row_bytes` long).
    ///
    /// # Errors
    /// Propagates any [`flm_safetensors::ByteSource`] slice or read error.
    pub fn embed_token_raw<'a>(
        &'a self,
        file_off: u64,
        row_bytes: usize,
        staging: &'a mut StreamStagingBuffers,
    ) -> Result<&'a [u8]> {
        if self.has_resident_skeleton() {
            return self
                .skeleton
                .slice_u64(file_off..file_off + (row_bytes as u64));
        }
        let buf = sub_mut(&mut staging.emb_row_buf, 0, row_bytes);
        self.skeleton.read_exact_at_u64(file_off, buf)?;
        Ok(buf)
    }

    /// Borrow the resident `output_hc_{norm,down,up}` slice.
    #[inline]
    #[must_use]
    pub const fn output_hc_slice(&self) -> LayerBytes<'_> {
        LayerBytes::resident(self.output_hc_bytes.as_slice())
    }

    /// Borrow `output.weight` when `skeleton` exposes a zero-copy slice and residency keeps `lm_head`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if slicing the resident source fails.
    pub fn resident_lm_head_bytes(&self, layout: &TrunkLayout) -> Result<Option<&[u8]>> {
        if layout.output_weight.byte_len == 0 {
            return Ok(None);
        }
        if (self.residency == ResolvedStrataResidency::ResidentFast || self.keep_lm_head_slice)
            && self.skeleton.as_slice().is_some()
        {
            let start = layout.output_weight.file_offset;
            let end = start + (layout.output_weight.byte_len as u64);
            Ok(Some(self.skeleton.slice_u64(start..end)?))
        } else {
            Ok(None)
        }
    }

    /// Execute `f` over `layer`'s zero-copy resident slice or streamed packed buffer.
    ///
    /// # Errors
    /// Propagates any [`flm_safetensors::ByteSource`] read error or compute error returned by `f`.
    pub fn with_layer_bytes<R>(
        &self,
        layer: &LayerLayout,
        f: impl FnOnce(LayerBytes<'_>) -> Result<R>,
    ) -> Result<R> {
        if self.has_resident_skeleton() {
            let start = layer.span_start;
            let end = start + (layer.span_bytes as u64);
            let slice = self.skeleton.slice_u64(start..end)?;
            return f(LayerBytes::resident(slice));
        }
        let scratch_mtx = self.layer_scratch.as_ref().ok_or_else(|| {
            Error::InvalidShape("missing layer_scratch on streamed ByteSource store".to_owned())
        })?;
        let mut guard = match scratch_mtx.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for ext in &layer.extents {
            self.skeleton.read_exact_at_u64(
                ext.file_offset,
                sub_mut(&mut guard, ext.dst_offset, ext.len),
            )?;
        }
        let out = f(LayerBytes::packed(sub(&guard, 0, layer.packed_bytes)));
        drop(guard);
        out
    }

    /// Compute `logits = output.weight @ x` on CPU via resident slice or chunked `ByteSource` streaming.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::InvalidDType`] on read or dtype failure.
    pub fn lm_head_cpu(
        &self,
        layout: &TrunkLayout,
        x_f32: &[f32],
        x_q8_1: &[BlockQ8_1],
        staging: &mut StreamStagingBuffers,
        logits: &mut [f32],
    ) -> Result<()> {
        let span = layout.output_weight;
        if let Some(w) = self.resident_lm_head_bytes(layout)? {
            return dispatch_linear_gemv(
                span.ggml_type,
                w,
                span.ne0,
                span.ne1,
                x_f32,
                x_q8_1,
                logits,
            );
        }
        let row_bytes = strata_type_row_bytes(span.ggml_type, span.ne0)?;
        let chunk_rows = staging.lm_head_chunk.len().div_euclid(row_bytes).max(1);
        let mut r0 = 0usize;
        while r0 < span.ne1 {
            let take = (span.ne1 - r0).min(chunk_rows);
            let bytes = take * row_bytes;
            let off = span.file_offset + (r0 as u64) * (row_bytes as u64);
            let buf = sub_mut(&mut staging.lm_head_chunk, 0, bytes);
            self.skeleton.read_exact_at_u64(off, buf)?;
            dispatch_linear_gemv(
                span.ggml_type,
                buf,
                span.ne0,
                take,
                x_f32,
                x_q8_1,
                sub_mut(logits, r0, take),
            )?;
            r0 += take;
        }
        Ok(())
    }

    /// Issue `Advice::DontNeed` across mapped [`flm_safetensors::ByteSource`] handles, returning reclaimed byte span.
    #[must_use]
    pub fn trim_memory(&self) -> u64 {
        let mut reclaimed = 0u64;
        if let Some(ref cache_mtx) = self.expert_cache {
            let mut cache = match cache_mtx.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            reclaimed = reclaimed.saturating_add(cache.clear_all());
        }
        for src in [&self.latent_dense, &self.experts, &self.skeleton] {
            if src.as_slice().is_some()
                && let Ok(len_usize) = usize::try_from(src.len_u64())
                && len_usize > 0
            {
                match src.advise(0..len_usize, Advice::DontNeed) {
                    Ok(()) => reclaimed = reclaimed.saturating_add(src.len_u64()),
                    Err(err) => {
                        tracing::trace!(error = %err, "ByteSource advise(DontNeed) skipped");
                    }
                }
            }
        }
        reclaimed
    }
}

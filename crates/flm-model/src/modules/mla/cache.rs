//! Compressed latent KV cache for Multi-Head Latent Attention (MLA).

use std::sync::Arc;

use flm_common::{KvPrecision, Shape};
use flm_ops::tensor::GpuTensor;
use gpu_compute::{Binding, ComputeDevice, DeviceAlloc, TypedBuffer};

use super::layout::{MlaKvLayout, MlaTokenDims, pack_mla_token_words, unpack_mla_token_words};
use crate::{
    constants::{MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_QK_ROPE_HEAD_DIM},
    modules::ComputeResultExt,
};

/// Compressed latent KV cache entry for a single token.
#[derive(Debug, Clone, Default)]
pub struct MlaKvEntry {
    /// Compressed latent vector ($d_{c,kv}$ floats).
    pub latent: Vec<f32>,
    /// Shared rotary key vector ($d_{h,rope}$ floats).
    pub k_pe: Vec<f32>,
}

/// Number of tokens per sealed immutable `CoW` MLA KV page (`B = 64`, `docs/design/prefix_cache.md` §10.4).
pub const PAGE_TOKENS: usize = 64;

/// Sealed immutable MLA KV page (`B = 64` tokens or pre-sealed `Arc<[f32]>` block, `Rule CoW-1`).
pub type MlaKvPage = [f32];

pub(super) type LazyDeviceIndexerKSlot = std::sync::Mutex<
    Option<(
        std::sync::Weak<TypedBuffer<f32>>,
        usize,
        Arc<TypedBuffer<f32>>,
    )>,
>;

/// Reusable lazily-grown device scratch buffers (`scores` and `out_pos`) for the `DSA` Lightning
/// Indexer so `O(seq_len)` indexer workspaces never overflow the fixed-size `ScratchArena` (`L201`).
#[derive(Debug, Clone)]
pub struct DsaDeviceWorkBuffers {
    /// Per-token indexer score scratch (`[>= seq_len]`, `f32`).
    pub scores: Arc<TypedBuffer<f32>>,
    /// Selected Top-K token position indices (`[>= min(seq_len, index_topk)]`, `u32`).
    pub out_pos: Arc<TypedBuffer<u32>>,
}

pub(super) type LazyDsaWorkSlot =
    std::sync::Mutex<Option<(std::sync::Weak<TypedBuffer<f32>>, DsaDeviceWorkBuffers)>>;

/// Dynamic compressed latent KV cache across tokens for one MLA layer.
///
/// Under `docs/design/numerics_and_quant.md` §6.7.6 & `docs/design/target_model.md` §2.7, this stores the compressed latent representation
/// ([`MlaTokenDims::token_floats`] floats/token; `edge0-8b`: 512 latent + 64 rotary = 576) rather than
/// fully expanded KV states ($5120$ floats/token on `edge0-8b`), giving an 8.9x smaller memory footprint.
#[derive(Debug)]
pub struct MlaKvCache {
    /// Stored history of compressed token entries on host.
    pub entries: Vec<MlaKvEntry>,
    /// Sealed immutable prefix blocks (`B = 64` tokens or pre-sealed `Arc<MlaKvPage>` pages, `Rule CoW-1`).
    pub prefix_pages: Vec<Arc<MlaKvPage>>,
    /// Append-only mutable tail entries (`< PAGE_TOKENS` tokens) wrapped in `Arc` so `Arc::make_mut` allocates a fresh mutable tail page on append.
    pub tail_entries: Arc<Vec<MlaKvEntry>>,
    /// Optional device-allocated KV cache buffer storing unpacked `f32` tokens (`dims.token_floats()` per token).
    pub device_buffer: Option<Arc<TypedBuffer<f32>>>,
    /// Optional device-allocated GPU tensor storing unpacked `f32` tokens (`dims.token_floats()` per token).
    pub device_tensor: Option<Arc<GpuTensor>>,
    /// Optional contiguous `[max_seq_len, index_head_dim]` GPU key buffer for the `DSA` Lightning Indexer (`L172.B.2`).
    pub device_indexer_k_buf: Option<Arc<TypedBuffer<f32>>>,
    /// Maximum sequence length allocated on device.
    pub max_seq_len: usize,
    /// Active precision format for cached latent/RoPE activations (defaults to `KvPrecision::F32`).
    pub precision: KvPrecision,
    /// Optional `DSA` Lightning Indexer key cache (`k^I`, `L137.C.2`).
    pub indexer_cache: Option<super::dsa::IndexerKvCache>,
    /// Token widths of the owning layer; pages, Warm remainders and device buffers use them (`L149.A.1`).
    dims: MlaTokenDims,
    /// On-demand device indexer key buffer bound to the current `device_buffer` identity when `allocate_device` ran before `indexer_cache` existed.
    pub(super) lazy_indexer_k_slot: Arc<LazyDeviceIndexerKSlot>,
    /// Reusable lazily-grown `O(seq_len)` `DSA` scoring/topk scratch bound to `device_buffer`.
    pub(super) lazy_dsa_work_slot: Arc<LazyDsaWorkSlot>,
}

impl Clone for MlaKvCache {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            prefix_pages: self.prefix_pages.clone(),
            tail_entries: Arc::clone(&self.tail_entries),
            device_buffer: self.device_buffer.clone(),
            device_tensor: self.device_tensor.clone(),
            device_indexer_k_buf: self.device_indexer_k_buf.clone(),
            max_seq_len: self.max_seq_len,
            precision: self.precision,
            indexer_cache: self.indexer_cache.clone(),
            dims: self.dims,
            lazy_indexer_k_slot: Arc::new(std::sync::Mutex::new(None)),
            lazy_dsa_work_slot: Arc::new(std::sync::Mutex::new(None)),
        }
    }
}

impl Default for MlaKvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl MlaKvCache {
    /// Create a new empty `F32` KV cache with [`MlaTokenDims::EDGE0_8B`] dims; the first
    /// [`Self::push`] into an empty cache adopts the pushed widths.
    ///
    /// Model-bound state uses [`Self::for_dims`] so non-`edge0-8b` widths survive paging, Warm
    /// tiering and device sync even before any host entry exists.
    #[must_use]
    pub fn new() -> Self {
        Self::for_dims(MlaTokenDims::EDGE0_8B)
    }

    /// Create a new empty `F32` KV cache for tokens of `dims` (`L149.A.1`).
    #[must_use]
    pub fn for_dims(dims: MlaTokenDims) -> Self {
        Self {
            entries: Vec::new(),
            prefix_pages: Vec::new(),
            tail_entries: Arc::new(Vec::new()),
            device_buffer: None,
            device_tensor: None,
            device_indexer_k_buf: None,
            max_seq_len: 0,
            precision: KvPrecision::F32,
            indexer_cache: None,
            dims,
            lazy_indexer_k_slot: Arc::new(std::sync::Mutex::new(None)),
            lazy_dsa_work_slot: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Create a new empty [`MlaTokenDims::EDGE0_8B`] KV cache with the specified [`KvPrecision`].
    #[must_use]
    pub fn with_precision(precision: KvPrecision) -> Self {
        Self {
            precision,
            ..Self::new()
        }
    }

    /// Token widths held by this cache.
    #[must_use]
    pub const fn token_dims(&self) -> MlaTokenDims {
        self.dims
    }

    /// Layout held by this cache (`L149.A.1`).
    #[must_use]
    pub const fn layout(&self) -> MlaKvLayout {
        self.dims
    }

    /// Stored `f32` words per token for the latent and rotary halves at the current precision.
    const fn stored_widths(&self) -> (usize, usize) {
        self.dims.stored_widths(self.precision)
    }

    /// Stored `f32` words per token at the current precision (sealed-page stride, never `0`).
    const fn stored_token_floats(&self) -> usize {
        let floats = self.dims.stored_token_floats(self.precision);
        if floats == 0 { 1 } else { floats }
    }

    /// Attach a [`super::dsa::IndexerKvCache`] to this `MlaKvCache` (`L137.C.2`).
    #[must_use]
    pub fn with_indexer_cache(mut self, indexer_cache: super::dsa::IndexerKvCache) -> Self {
        self.indexer_cache = Some(indexer_cache);
        self
    }

    /// Configure or clear the [`super::dsa::IndexerKvCache`] on this `MlaKvCache` (`L137.C.2`).
    pub fn set_indexer_cache(&mut self, indexer_cache: Option<super::dsa::IndexerKvCache>) {
        self.indexer_cache = indexer_cache;
    }

    /// Set the cache storage precision (`KvPrecision::{F32, Bf16, Fp8E4m3}`).
    pub const fn set_precision(&mut self, precision: KvPrecision) {
        self.precision = precision;
    }

    /// Access sealed immutable `Arc<MlaKvPage>` prefix blocks (`Rule CoW-1`).
    #[must_use]
    pub fn prefix_pages(&self) -> &[Arc<MlaKvPage>] {
        &self.prefix_pages
    }

    /// Access the unsealed `< PAGE_TOKENS` mutable tail entries (`Rule CoW-1`).
    #[must_use]
    pub fn tail_entries(&self) -> &[MlaKvEntry] {
        &self.tail_entries
    }

    /// Access the `Arc`-wrapped mutable tail page handle so callers/tests can verify `Arc::strong_count` and `Arc::make_mut` detachment.
    #[must_use]
    pub const fn tail_entries_arc(&self) -> &Arc<Vec<MlaKvEntry>> {
        &self.tail_entries
    }

    /// Returns `true` if a device-resident MLA KV cache buffer or tensor is currently allocated.
    #[must_use]
    pub const fn has_device_allocation(&self) -> bool {
        self.device_buffer.is_some() || self.device_tensor.is_some()
    }

    /// Returns `true` when `self` holds a device allocation and at least one token in
    /// `0..active_seq_len` is neither covered by sealed `prefix_pages` nor populated in
    /// `self.entries` (meaning GPU-authoritative KV data must be read back before host
    /// export, checkpoint restore, or device buffer reallocation).
    #[must_use]
    pub fn has_unbacked_device_tokens(&self, active_seq_len: usize) -> bool {
        if !self.has_device_allocation() || active_seq_len == 0 {
            return false;
        }
        if active_seq_len > self.entries.len() {
            return true;
        }
        let sealed = self.sealed_token_count(self.stored_token_floats());
        if active_seq_len <= sealed {
            return false;
        }
        self.entries
            .get(sealed..active_seq_len)
            .is_none_or(|slice| {
                slice
                    .iter()
                    .any(|e| e.latent.is_empty() && e.k_pe.is_empty())
            })
    }

    /// Seal any full `PAGE_TOKENS` (`64`-token) blocks from `tail_entries` into `prefix_pages`.
    pub fn seal_full_tail_pages(&mut self) {
        if (self.device_buffer.is_some() || self.device_tensor.is_some())
            && self
                .tail_entries
                .first()
                .is_some_and(|e| e.latent.is_empty() && e.k_pe.is_empty())
        {
            return;
        }
        let token_dim = self.stored_token_floats();
        while self.tail_entries.len() >= PAGE_TOKENS {
            let tail = Arc::make_mut(&mut self.tail_entries);
            let mut flat = Vec::with_capacity(PAGE_TOKENS * token_dim);
            for entry in tail.drain(..PAGE_TOKENS) {
                flat.extend_from_slice(&entry.latent);
                flat.extend_from_slice(&entry.k_pe);
            }
            self.prefix_pages.push(Arc::from(flat.into_boxed_slice()));
        }
    }

    /// Ensure `prefix_pages` and `tail_entries` reflect `entries` if `entries` was mutated directly
    /// (e.g. truncated by speculative rollback).
    ///
    /// `CoW` placeholders (empty entries covered by sealed pages) are resolved against the existing
    /// pages BEFORE the pages are rebuilt, so rolling back a forked or warm-restored cache never
    /// replaces sealed data with empty pages. Placeholders not covered by any page (GPU-resident
    /// tokens) stay placeholders and keep the tail unsealed.
    pub fn ensure_cow_pages_synced(&mut self) {
        let denom = self.stored_token_floats();
        let covered_tokens = self
            .sealed_token_count(denom)
            .saturating_add(self.tail_entries.len());
        if covered_tokens == self.entries.len() {
            return;
        }
        let (latent_dim, _) = self.stored_widths();
        let mut page_tokens = self
            .prefix_pages
            .iter()
            .flat_map(|page| page.chunks_exact(denom));
        let mut resolved = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let paged = page_tokens.next();
            match paged {
                Some(chunk) if entry.latent.is_empty() && entry.k_pe.is_empty() => {
                    let (latent, k_pe) = chunk.split_at(latent_dim.min(chunk.len()));
                    resolved.push(MlaKvEntry {
                        latent: latent.to_vec(),
                        k_pe: k_pe.to_vec(),
                    });
                }
                _ => resolved.push(entry.clone()),
            }
        }
        self.prefix_pages.clear();
        self.tail_entries = Arc::new(resolved);
        self.seal_full_tail_pages();
    }

    /// Total heap-allocated `f32` capacity in `self.entries` for tokens already covered by sealed `prefix_pages` (`0` after `fork_cow` / `from_warm_pages`, `L83.B.7`).
    #[must_use]
    pub fn host_sealed_entry_float_allocations(&self) -> usize {
        let sealed_tokens = self.sealed_token_count(self.stored_token_floats());
        self.entries
            .iter()
            .take(sealed_tokens)
            .map(|e| e.latent.capacity().saturating_add(e.k_pe.capacity()))
            .sum()
    }

    /// Zero-copy `CoW` fork (`Rule CoW-1`, `L83.B.7`): shares every sealed `Arc<MlaKvPage>` in `prefix_pages`
    ///
    /// via `Arc::clone` (`0` host float copies, `Arc::strong_count >= 2`) and shares `tail_entries` via `Arc::clone`
    /// so that subsequent `push`/`advance` calls allocate a fresh mutable tail via `Arc::make_mut`.
    #[must_use]
    pub fn fork_cow(&self) -> Self {
        let (prefix_pages, tail_entries) =
            if !self.prefix_pages.is_empty() || !self.tail_entries.is_empty() {
                (
                    self.prefix_pages.iter().map(Arc::clone).collect(),
                    Arc::clone(&self.tail_entries),
                )
            } else if !self.entries.is_empty() {
                let mut tmp = Self {
                    entries: Vec::new(),
                    prefix_pages: Vec::new(),
                    tail_entries: Arc::new(self.entries.clone()),
                    device_buffer: None,
                    device_tensor: None,
                    device_indexer_k_buf: None,
                    max_seq_len: 0,
                    precision: self.precision,
                    indexer_cache: None,
                    dims: self.dims,
                    lazy_indexer_k_slot: Arc::new(std::sync::Mutex::new(None)),
                    lazy_dsa_work_slot: Arc::new(std::sync::Mutex::new(None)),
                };
                tmp.seal_full_tail_pages();
                (tmp.prefix_pages, tmp.tail_entries)
            } else {
                (Vec::new(), Arc::clone(&self.tail_entries))
            };

        let token_dim = self.stored_token_floats();
        let sealed_tokens: usize = prefix_pages
            .iter()
            .map(|p| p.chunks_exact(token_dim).len())
            .sum();
        let total_len = sealed_tokens.saturating_add(tail_entries.len());
        let mut entries = Vec::with_capacity(total_len);
        entries.resize_with(sealed_tokens, MlaKvEntry::default);
        entries.extend(tail_entries.iter().cloned());

        Self {
            entries,
            prefix_pages,
            tail_entries,
            device_buffer: None,
            device_tensor: None,
            device_indexer_k_buf: None,
            max_seq_len: 0,
            precision: self.precision,
            indexer_cache: self.indexer_cache.clone(),
            dims: self.dims,
            lazy_indexer_k_slot: Arc::new(std::sync::Mutex::new(None)),
            lazy_dsa_work_slot: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Construct an `MlaKvCache` directly from pre-sealed `Arc<MlaKvPage>` blocks and an unsealed float remainder (`Rule CoW-1`, `0` host float copies for `pages`).
    ///
    /// `pages` and `remainder` hold tokens of `dims` stored under `precision`, exactly as
    /// [`Self::to_warm_pages`] exported them.
    #[must_use]
    pub fn from_warm_pages(
        pages: Vec<Arc<MlaKvPage>>,
        remainder: &[f32],
        precision: KvPrecision,
        dims: MlaKvLayout,
    ) -> Self {
        let (r_rank, rope_words) = dims.stored_widths(precision);
        let token_dim = r_rank.saturating_add(rope_words).max(1);
        let sealed_tokens: usize = pages.iter().map(|p| p.chunks_exact(token_dim).len()).sum();
        let tail_tokens = remainder.chunks_exact(token_dim).len();
        let total_entries = sealed_tokens.saturating_add(tail_tokens);
        let mut entries = Vec::with_capacity(total_entries);
        entries.resize_with(sealed_tokens, MlaKvEntry::default);
        let mut tail_vec = Vec::with_capacity(tail_tokens);
        for chunk in remainder.chunks_exact(token_dim) {
            let (lat_slice, rope_slice) = chunk.split_at(r_rank);
            let entry = MlaKvEntry {
                latent: lat_slice.to_vec(),
                k_pe: rope_slice.to_vec(),
            };
            entries.push(entry.clone());
            tail_vec.push(entry);
        }
        let max_seq_len = entries.len();
        Self {
            entries,
            prefix_pages: pages,
            tail_entries: Arc::new(tail_vec),
            device_buffer: None,
            device_tensor: None,
            device_indexer_k_buf: None,
            max_seq_len,
            precision,
            indexer_cache: None,
            dims,
            lazy_indexer_k_slot: Arc::new(std::sync::Mutex::new(None)),
            lazy_dsa_work_slot: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Export sealed `Arc<MlaKvPage>` blocks (preserving `Arc::ptr_eq`) and unsealed tail floats for Warm tiering (`Rule CoW-1`).
    #[must_use]
    pub fn to_warm_pages(&self) -> (Vec<Arc<MlaKvPage>>, Vec<f32>) {
        let token_dim = self.stored_token_floats();
        let covered_tokens = self
            .prefix_pages
            .iter()
            .map(|p| p.chunks_exact(token_dim).len())
            .sum::<usize>()
            .saturating_add(self.tail_entries.len());
        if (!self.prefix_pages.is_empty() || !self.tail_entries.is_empty())
            && covered_tokens == self.entries.len()
        {
            let pages = self.prefix_pages.iter().map(Arc::clone).collect();
            let mut remainder = Vec::with_capacity(self.tail_entries.len() * token_dim);
            for entry in self.tail_entries.iter() {
                remainder.extend_from_slice(&entry.latent);
                remainder.extend_from_slice(&entry.k_pe);
            }
            return (pages, remainder);
        }
        let page_floats = PAGE_TOKENS * token_dim;
        let mut all_floats = Vec::with_capacity(self.entries.len() * token_dim);
        let mut page_tokens = self
            .prefix_pages
            .iter()
            .flat_map(|page| page.chunks_exact(token_dim));
        for e in &self.entries {
            let paged = page_tokens.next();
            match paged {
                Some(chunk) if e.latent.is_empty() && e.k_pe.is_empty() => {
                    all_floats.extend_from_slice(chunk);
                }
                _ => {
                    all_floats.extend_from_slice(&e.latent);
                    all_floats.extend_from_slice(&e.k_pe);
                }
            }
        }
        let mut pages = Vec::new();
        let mut chunks = all_floats.chunks_exact(page_floats);
        for chunk in chunks.by_ref() {
            pages.push(Arc::from(chunk.to_vec().into_boxed_slice()));
        }
        (pages, chunks.remainder().to_vec())
    }

    /// Allocate a device buffer of `max_seq_len * latent_dim` elements for this cache.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn allocate_device_with_dim(
        &mut self,
        context: &dyn ComputeDevice,
        max_seq_len: usize,
        latent_dim: usize,
    ) -> flm_common::Result<()> {
        let indexer_dim = self.active_indexer_key_dim();
        let total_elements = max_seq_len * latent_dim;
        let buf = context.storage::<f32>(total_elements).compute()?;
        self.device_buffer = Some(Arc::new(buf));
        self.max_seq_len = max_seq_len;
        self.reallocate_device_indexer_k_buffer(context, max_seq_len, indexer_dim)?;
        let target_cap = max_seq_len.saturating_add(64);
        if self.entries.capacity() < target_cap {
            self.entries
                .reserve(target_cap.saturating_sub(self.entries.len()));
        }
        let tail = Arc::make_mut(&mut self.tail_entries);
        if tail.capacity() < target_cap {
            tail.reserve(target_cap.saturating_sub(tail.len()));
        }
        if !self.entries.is_empty()
            || self
                .indexer_cache
                .as_ref()
                .is_some_and(|idx| !idx.is_empty())
        {
            self.sync_to_device()?;
        }
        Ok(())
    }

    /// Per-token stride in `f32`-typed storage words inside [`Self::device_buffer`].
    #[must_use]
    pub const fn device_token_floats(&self) -> usize {
        if matches!(self.precision, KvPrecision::WhtKv4) {
            self.dims.stored_token_floats(KvPrecision::WhtKv4)
        } else {
            self.dims.token_floats()
        }
    }

    /// Allocate a device buffer sized to `max_seq_len * self.device_token_floats()` words.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn allocate_device(
        &mut self,
        context: &dyn ComputeDevice,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        self.allocate_device_with_dim(context, max_seq_len, self.device_token_floats())
    }

    /// Ensure the device KV cache buffer can hold at least `required_seq_len` tokens,
    /// growing geometrically (`512 -> 1024 -> 2048 -> ... -> max_context_len`) and preserving
    /// the first `active_seq_len` cached tokens across reallocation.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `required_seq_len > max_context_len` or buffer allocation/sync fails.
    pub fn ensure_device_capacity(
        &mut self,
        context: &dyn ComputeDevice,
        required_seq_len: usize,
        active_seq_len: usize,
        max_context_len: usize,
    ) -> flm_common::Result<()> {
        let limit = max_context_len.max(1);
        if required_seq_len > limit {
            return Err(flm_common::Error::InvalidShape(format!(
                "MlaKvCache required_seq_len ({required_seq_len}) exceeds max_context_len ({limit})"
            )));
        }
        if self.device_buffer.is_some() && self.max_seq_len >= required_seq_len {
            let target_cap = self.max_seq_len.saturating_add(64);
            if self.entries.capacity() < target_cap {
                self.entries
                    .reserve(target_cap.saturating_sub(self.entries.len()));
            }
            let tail = Arc::make_mut(&mut self.tail_entries);
            if tail.capacity() < target_cap {
                tail.reserve(target_cap.saturating_sub(tail.len()));
            }
            return Ok(());
        }
        let new_max_seq_len =
            crate::modules::gqa::GqaKvCache::compute_kv_target_capacity(required_seq_len, limit);

        let had_unbacked = self.has_unbacked_device_tokens(active_seq_len);
        let had_unbacked_idx = self.has_unbacked_device_indexer_keys(active_seq_len);
        let should_sync = self.device_buffer.is_some() && (had_unbacked || had_unbacked_idx);
        #[cfg(not(target_arch = "wasm32"))]
        if should_sync {
            self.sync_from_device(active_seq_len.min(self.max_seq_len))?;
        }
        #[cfg(target_arch = "wasm32")]
        std::hint::black_box(should_sync);
        self.prepare_device_indexer_reallocation();
        // Release the old GPU buffer BEFORE allocating the larger buffer so peak VRAM
        // during growth is `new_buf` rather than `old_buf + new_buf`.
        self.device_buffer = None;
        self.allocate_device(context, new_max_seq_len)?;
        if had_unbacked {
            self.release_host_shadow();
        }
        Ok(())
    }

    /// Reclaims excess GPU KV buffer capacity after context compaction (`Stage 1–3`) reduces
    /// `active_seq_len` significantly below `self.max_seq_len`.
    ///
    /// Returns `Ok(true)` if the device buffer was shrunk, or `Ok(false)` if kept as-is.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device readback or buffer reallocation fails.
    pub fn shrink_device_to_fit(
        &mut self,
        context: &dyn ComputeDevice,
        active_seq_len: usize,
        max_context_len: usize,
    ) -> flm_common::Result<bool> {
        if self.device_buffer.is_none() {
            return Ok(false);
        }
        let target = crate::modules::gqa::GqaKvCache::compute_kv_target_capacity(
            active_seq_len,
            max_context_len.max(1),
        );
        if self.max_seq_len < target.saturating_mul(2)
            && self.max_seq_len.saturating_sub(target)
                < crate::modules::gqa::GqaKvCache::KV_LINEAR_GROWTH_STEP
        {
            return Ok(false);
        }
        let copy_len = active_seq_len.min(self.max_seq_len);
        let had_unbacked = self.has_unbacked_device_tokens(copy_len);
        let had_unbacked_idx = self.has_unbacked_device_indexer_keys(copy_len);
        #[cfg(target_arch = "wasm32")]
        if (had_unbacked || had_unbacked_idx) && copy_len > 0 {
            return Ok(false);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if copy_len > 0 && (had_unbacked || had_unbacked_idx) {
            self.sync_from_device(copy_len)?;
        }
        self.entries.truncate(copy_len);
        if let Some(ref mut idx) = self.indexer_cache {
            idx.truncate_tokens(copy_len);
        }
        self.prepare_device_indexer_reallocation();
        self.device_buffer = None;
        self.allocate_device(context, target)?;
        if had_unbacked {
            self.release_host_shadow();
        }
        Ok(true)
    }

    /// Create a new cache with an allocated device buffer.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn with_device_buffer(
        context: &dyn ComputeDevice,
        max_seq_len: usize,
    ) -> flm_common::Result<Self> {
        let mut cache = Self::new();
        cache.allocate_device(context, max_seq_len)?;
        Ok(cache)
    }

    /// Create a new cache wrapping an already allocated GPU tensor.
    #[must_use]
    pub fn with_device_tensor(tensor: Arc<GpuTensor>) -> Self {
        let max_seq_len = if let Some(dim) = tensor.shape.first().copied() {
            dim
        } else {
            tracing::error!("tensor shape is empty; defaulting max_seq_len to 0");
            0
        };
        Self {
            entries: Vec::with_capacity(max_seq_len),
            prefix_pages: Vec::new(),
            tail_entries: Arc::new(Vec::new()),
            device_buffer: None,
            device_tensor: Some(tensor),
            device_indexer_k_buf: None,
            max_seq_len,
            precision: KvPrecision::F32,
            indexer_cache: None,
            dims: MlaTokenDims::EDGE0_8B,
            lazy_indexer_k_slot: Arc::new(std::sync::Mutex::new(None)),
            lazy_dsa_work_slot: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Access the underlying device buffer if allocated.
    #[must_use]
    pub fn device_buffer(&self) -> Option<&TypedBuffer<f32>> {
        self.device_buffer.as_deref()
    }

    /// Access the underlying device tensor if allocated.
    #[must_use]
    pub fn device_tensor(&self) -> Option<&GpuTensor> {
        self.device_tensor.as_deref()
    }

    /// Access the device-resident cache as a generic [`Binding`].
    #[must_use]
    pub fn as_binding(&self) -> Option<&dyn Binding> {
        if let Some(ref buf) = self.device_buffer {
            Some(buf.as_ref())
        } else {
            self.device_tensor.as_deref().map(|t| {
                let binding: &dyn Binding = t;
                binding
            })
        }
    }

    /// Release host-side CPU shadow vectors (`latent`, `k_pe`) when a GPU device buffer is active.
    pub fn release_host_shadow(&mut self) {
        if self.device_buffer.is_some() || self.device_tensor.is_some() {
            for entry in &mut self.entries {
                entry.latent = Vec::new();
                entry.k_pe = Vec::new();
            }
            self.prefix_pages.clear();
            self.prefix_pages.shrink_to_fit();
            let tail = Arc::make_mut(&mut self.tail_entries);
            tail.clear();
            tail.shrink_to_fit();
        }
    }

    /// Restore host-side entries from `snapshot` while preserving device buffer allocations.
    pub fn restore_host_from(&mut self, snapshot: &Self) {
        self.entries.clone_from(&snapshot.entries);
        self.prefix_pages = snapshot.prefix_pages.iter().map(Arc::clone).collect();
        self.tail_entries = Arc::clone(&snapshot.tail_entries);
        self.precision = snapshot.precision;
        self.indexer_cache.clone_from(&snapshot.indexer_cache);
        self.dims = snapshot.dims;
    }

    /// Allocate a device tensor of shape `[max_seq_len, token_dims().token_floats()]` for this cache.
    ///
    /// Under `docs/design/numerics_and_quant.md` §6.7.6 & `docs/design/target_model.md` §2.7, this stores the compressed latent representation
    /// (`edge0-8b`: 576 floats/token, 512 latent + 64 rotary) rather than fully expanded KV states
    /// ($5120$ floats/token), giving an 8.9x smaller memory footprint.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU tensor allocation fails.
    pub fn allocate_device_tensor(
        &mut self,
        context: Arc<dyn ComputeDevice>,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        let shape = Shape::new(&[max_seq_len, self.dims.token_floats()])?;
        let tensor = GpuTensor::alloc_f32(context, shape)?;
        self.device_tensor = Some(Arc::new(tensor));
        self.max_seq_len = max_seq_len;
        if self.entries.capacity() < max_seq_len {
            self.entries
                .reserve(max_seq_len.saturating_sub(self.entries.len()));
        }
        Ok(())
    }

    /// Synchronize host entries and sealed `prefix_pages` to the device buffer if allocated.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing to the buffer fails.
    pub fn sync_to_device(&self) -> flm_common::Result<()> {
        let Some(ref buf) = self.device_buffer else {
            return Ok(());
        };
        let write_count = self.entries.len().min(self.max_seq_len);
        let stored_dim = self.stored_token_floats();
        let (latent_words, _) = self.stored_widths();
        let mut synced_tokens = 0usize;
        for page in &self.prefix_pages {
            let page_tokens = page.chunks_exact(stored_dim).len();
            if page_tokens == 0 || synced_tokens >= write_count {
                break;
            }
            let tokens_to_write = page_tokens.min(write_count.saturating_sub(synced_tokens));
            if matches!(self.precision, KvPrecision::F32 | KvPrecision::WhtKv4) {
                if let Some(slice) = page.get(..tokens_to_write * stored_dim) {
                    buf.write_at(synced_tokens * self.device_token_floats(), slice)
                        .compute()?;
                }
            } else {
                for (offset, token) in page
                    .chunks_exact(stored_dim)
                    .take(tokens_to_write)
                    .enumerate()
                {
                    let (latent, k_pe) = token.split_at(latent_words.min(token.len()));
                    self.write_device_token(buf, synced_tokens + offset, latent, k_pe)?;
                }
            }
            synced_tokens = synced_tokens.saturating_add(tokens_to_write);
        }
        for (i, entry) in self.entries.iter().take(write_count).enumerate() {
            if entry.latent.is_empty() && entry.k_pe.is_empty() {
                continue;
            }
            self.write_device_token(buf, i, &entry.latent, &entry.k_pe)?;
        }
        if let Some(ref idx_cache) = self.indexer_cache
            && !idx_cache.is_empty()
        {
            self.sync_indexer_keys_range_to_device(0, idx_cache.len())?;
        }
        Ok(())
    }

    /// Write token `pos` (stored words under `self.precision`) into `buf` as unpacked `f32`.
    fn write_device_token(
        &self,
        buf: &TypedBuffer<f32>,
        pos: usize,
        latent: &[f32],
        k_pe: &[f32],
    ) -> flm_common::Result<()> {
        if self.precision == KvPrecision::WhtKv4 {
            let (lat_words, _) = self.stored_widths();
            let base = pos * self.stored_token_floats();
            buf.write_at(base, latent).compute()?;
            return buf.write_at(base + lat_words, k_pe).compute();
        }
        let base = pos * self.dims.token_floats();
        let rope_base = base + self.dims.latent;
        if self.precision == KvPrecision::F32 {
            buf.write_at(base, latent).compute()?;
            return buf.write_at(rope_base, k_pe).compute();
        }
        let (latent_f32, k_pe_f32) =
            unpack_mla_token_words(latent, k_pe, self.dims, self.precision)?;
        buf.write_at(base, &latent_f32).compute()?;
        buf.write_at(rope_base, &k_pe_f32).compute()
    }

    /// Synchronize up to `count` entries from the device buffer back to host entries.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading from the device buffer fails.
    pub fn sync_from_device(&mut self, count: usize) -> flm_common::Result<()> {
        let Some(ref buf) = self.device_buffer else {
            return Ok(());
        };
        let n = count.min(self.max_seq_len);
        if n == 0 {
            self.entries.clear();
            self.prefix_pages.clear();
            Arc::make_mut(&mut self.tail_entries).clear();
            if let Some(ref mut idx) = self.indexer_cache {
                idx.reset();
            }
            return Ok(());
        }
        let is_wht = self.precision == KvPrecision::WhtKv4;
        let latent_dim = if is_wht {
            self.stored_widths().0
        } else {
            self.dims.latent
        };
        let total_dim = self.device_token_floats().max(1);
        let mut flat = vec![0.0f32; n * total_dim];
        buf.read_into_at(0, &mut flat).compute()?;

        let preserved_prefix_tokens = self.sealed_token_count(self.stored_token_floats());

        self.entries.clear();
        self.entries.reserve(n);
        for chunk in flat.chunks_exact(total_dim) {
            let (lat_slice, rope_slice) = chunk.split_at(latent_dim.min(chunk.len()));
            let (latent, k_pe) = if is_wht {
                (lat_slice.to_vec(), rope_slice.to_vec())
            } else {
                pack_mla_token_words(lat_slice, rope_slice, self.precision)?
            };
            self.entries.push(MlaKvEntry { latent, k_pe });
        }
        if preserved_prefix_tokens <= n && !self.prefix_pages.is_empty() {
            let tail = Arc::make_mut(&mut self.tail_entries);
            tail.clear();
            for entry in self.entries.iter().skip(preserved_prefix_tokens) {
                tail.push(entry.clone());
            }
            self.seal_full_tail_pages();
        } else {
            self.prefix_pages.clear();
            let tail = Arc::make_mut(&mut self.tail_entries);
            tail.clear();
            for entry in &self.entries {
                tail.push(entry.clone());
            }
            self.seal_full_tail_pages();
        }
        self.sync_indexer_keys_from_device(n)
    }

    /// Check if any entry in the cache contains NaN values.
    #[must_use]
    pub fn has_nan(&self) -> bool {
        if self.precision != KvPrecision::F32 {
            return false;
        }
        self.entries.iter().any(|entry| {
            entry.latent.iter().any(|&v| v.is_nan()) || entry.k_pe.iter().any(|&v| v.is_nan())
        })
    }

    /// Scrub any existing NaNs in the cache history, replacing them with 0.0.
    /// Returns the number of NaN values replaced.
    pub fn scrub_nans(&mut self) -> usize {
        if self.precision != KvPrecision::F32 {
            return 0;
        }
        let mut scrubbed = 0;
        for entry in &mut self.entries {
            for v in &mut entry.latent {
                if v.is_nan() {
                    *v = 0.0;
                    scrubbed += 1;
                }
            }
            for v in &mut entry.k_pe {
                if v.is_nan() {
                    *v = 0.0;
                    scrubbed += 1;
                }
            }
        }
        scrubbed
    }

    /// Reset and clear the cache history.
    pub fn reset(&mut self) {
        self.entries.clear();
        self.prefix_pages.clear();
        Arc::make_mut(&mut self.tail_entries).clear();
        if let Some(ref mut idx) = self.indexer_cache {
            idx.reset();
        }
    }

    /// Reset cache and zero out device memory if allocated.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing zeros to the device buffer fails.
    pub fn reset_device(&mut self) -> flm_common::Result<()> {
        self.entries.clear();
        self.prefix_pages.clear();
        Arc::make_mut(&mut self.tail_entries).clear();
        if let Some(ref mut idx) = self.indexer_cache {
            idx.reset();
        }
        if let Some(ref buf) = self.device_buffer {
            buf.fill(0.0).compute()?;
        }
        self.reset_device_indexer_k_buffer()?;
        if let Some(ref tensor) = self.device_tensor {
            let zeros = vec![0.0f32; tensor.shape.numel()?];
            if let Err(e) = tensor.write_f32(&zeros) {
                tracing::error!("Failed to zero device tensor: {e}");
            }
        }
        Ok(())
    }

    /// Number of cached token entries.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if cache contains no tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return the physical host byte footprint across all stored `entries` (`2.0 B/elem` for `Bf16`, `1.0 B/elem` for `Fp8E4m3`, `4.0 B/elem` for `F32`, `L137.C.1`).
    #[must_use]
    pub fn host_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|e| (e.latent.len() + e.k_pe.len()) * size_of::<f32>())
            .sum()
    }

    /// Unpack a stored token entry (`token_idx`) back to `(latent_f32, k_pe_f32)` on CPU read (`L137.C.1`).
    #[must_use]
    pub fn unpack_entry_f32(
        &self,
        token_idx: usize,
        latent_dim: usize,
        rope_dim: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let entry = self.entries.get(token_idx)?;
        let dims = MlaTokenDims {
            latent: latent_dim,
            rope: rope_dim,
        };
        match unpack_mla_token_words(&entry.latent, &entry.k_pe, dims, self.precision) {
            Ok(unpacked) => Some(unpacked),
            Err(err) => {
                tracing::error!(token_idx, error = %err, "MlaKvCache entry unpack failed");
                None
            }
        }
    }

    /// Append a new compressed entry to the cache, scrubbing NaNs to 0.0 (Trap T1 / §2.7) and packing into `self.precision` (`L137.C.1`).
    ///
    /// The first entry of an empty cache defines [`Self::token_dims`]; a later entry with other
    /// widths is logged as an error (CPU attention rejects it in [`Self::token_views`]).
    /// A token whose widths cannot be packed under `self.precision` is logged and not appended.
    pub fn push(&mut self, latent: &[f32], k_pe: &[f32]) {
        let clean_latent: Vec<f32> = latent
            .iter()
            .map(|&src| if src.is_nan() { 0.0 } else { src })
            .collect();
        let clean_k_pe: Vec<f32> = k_pe
            .iter()
            .map(|&src| if src.is_nan() { 0.0 } else { src })
            .collect();
        let pushed = MlaTokenDims {
            latent: clean_latent.len(),
            rope: clean_k_pe.len(),
        };
        if self.entries.is_empty() {
            self.dims = pushed;
        } else if pushed != self.dims {
            tracing::error!(
                pushed = ?pushed,
                cached = ?self.dims,
                "MlaKvCache push width differs from the cached token dims"
            );
        }
        let entry = match pack_mla_token_words(&clean_latent, &clean_k_pe, self.precision) {
            Ok((packed_latent, packed_k_pe)) => MlaKvEntry {
                latent: packed_latent,
                k_pe: packed_k_pe,
            },
            Err(err) => {
                tracing::error!(
                    pushed = ?pushed,
                    precision = ?self.precision,
                    error = %err,
                    "MlaKvCache push rejected: token cannot be packed under the cache precision"
                );
                return;
            }
        };

        let pos = self.entries.len();
        if let Some(ref buf) = self.device_buffer
            && pos < self.max_seq_len
            && let Err(e) = self.write_device_token(buf, pos, &entry.latent, &entry.k_pe)
        {
            tracing::error!("Failed to write MLA token {pos} to device buffer: {e}");
        }
        Arc::make_mut(&mut self.tail_entries).push(entry.clone());
        self.entries.push(entry);
        self.seal_full_tail_pages();
    }

    /// Drop tokens `[len..)`, e.g. to roll back appends of a chunk that failed before its results
    /// were committed; sealed pages are rebuilt without losing `CoW` data. No-op when
    /// `len >= entries.len()`.
    pub fn truncate_tokens(&mut self, len: usize) {
        if let Some(ref mut idx) = self.indexer_cache {
            idx.truncate_tokens(len);
        }
        if len >= self.entries.len() {
            return;
        }
        self.entries.truncate(len);
        self.ensure_cow_pages_synced();
    }

    /// Truncate cached MLA latent KV tokens in place to `new_len` (`L162.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidArgument`] if `new_len > self.len()`.
    pub fn truncate_to(&mut self, new_len: usize) -> flm_common::Result<()> {
        let current_len = self.len();
        if new_len > current_len {
            return Err(flm_common::Error::InvalidArgument(format!(
                "cannot truncate MlaKvCache to {new_len} > current_len {current_len}"
            )));
        }
        self.truncate_tokens(new_len);
        Ok(())
    }

    /// Advance cache position by 1 token after a GPU forward step.
    pub fn advance(&mut self) {
        if self.device_buffer.is_some() || self.device_tensor.is_some() {
            self.entries.push(MlaKvEntry {
                latent: Vec::new(),
                k_pe: Vec::new(),
            });
            return;
        }
        let (latent_words, rope_words) = self.stored_widths();
        let entry = MlaKvEntry {
            latent: vec![0.0; latent_words],
            k_pe: vec![0.0; rope_words],
        };
        Arc::make_mut(&mut self.tail_entries).push(entry.clone());
        self.entries.push(entry);
        self.seal_full_tail_pages();
    }

    /// Append a token entry quantized under [`SplitKvPrecision::MlaLatentFp8RopeBf16`] (`L103.G.1`).
    ///
    /// Stores `c_kv[512]` in `fp8_e4m3` + `4 B` scale + `k_rope[64]` in `bf16` (`644 B/layer/tok`).
    pub fn push_split_precision(
        &mut self,
        latent: &[f32],
        k_pe: &[f32],
        split_mode: SplitKvPrecision,
    ) -> MlaSplitKvEntry {
        let split_entry = MlaSplitKvEntry::quantize(latent, k_pe);
        if split_mode == SplitKvPrecision::MlaLatentFp8RopeBf16 {
            let (deq_latent, deq_k_pe) = split_entry.dequantize_to_f32();
            let entry = MlaKvEntry {
                latent: deq_latent,
                k_pe: deq_k_pe,
            };
            Arc::make_mut(&mut self.tail_entries).push(entry.clone());
            self.entries.push(entry);
            self.seal_full_tail_pages();
        } else {
            self.push(latent, k_pe);
        }
        split_entry
    }
}

/// Number of MLA attention layers in `edge0-8b` (`6` layers).
pub const MLA_NUM_LAYERS_EDGE0_8B: usize = 6;
/// Byte count of `c_kv[512]` quantized to `fp8_e4m3` (`512 B`).
pub const MLA_SPLIT_LATENT_FP8_BYTES: usize = MLA_KV_LORA_RANK;
/// Byte count of per-token `c_kv` `f32` scale (`4 B`).
pub const MLA_SPLIT_SCALE_PAD_BYTES: usize = 4;
/// Byte count of `k_rope[64]` stored in `bf16` (`64 * 2 B = 128 B`).
pub const MLA_SPLIT_ROPE_BF16_BYTES: usize = MLA_QK_ROPE_HEAD_DIM * 2;
/// Total bytes per MLA layer per token in `KvPrecision::MlaLatentFp8RopeBf16` (`512 + 4 + 128 = 644 B/layer/tok`).
pub const MLA_SPLIT_KV_BYTES_PER_LAYER_TOKEN: usize =
    MLA_SPLIT_LATENT_FP8_BYTES + MLA_SPLIT_SCALE_PAD_BYTES + MLA_SPLIT_ROPE_BF16_BYTES;
/// Total bytes per token across all 6 MLA layers in `KvPrecision::MlaLatentFp8RopeBf16` (`6 * 644 = 3,864 B/tok`).
pub const MLA_SPLIT_KV_BYTES_PER_TOKEN_6_LAYERS: usize =
    MLA_NUM_LAYERS_EDGE0_8B * MLA_SPLIT_KV_BYTES_PER_LAYER_TOKEN;
/// Baseline `bf16` bytes per token across 6 MLA layers (`6 * 576 * 2 = 6,912 B/tok`).
pub const MLA_BF16_KV_BYTES_PER_TOKEN_6_LAYERS: usize =
    MLA_NUM_LAYERS_EDGE0_8B * MLA_LATENT_CACHE_DIM * 2;

/// Extended MLA KV cache precision policy including [`SplitKvPrecision::MlaLatentFp8RopeBf16`] (`L103.G.1`).
///
/// Re-exported as `KvPrecision` within `cache::split_precision` so callers can reference
/// `KvPrecision::MlaLatentFp8RopeBf16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplitKvPrecision {
    /// Full 32-bit float (`2,304 B/layer/tok`).
    F32,
    /// Uniform 16-bit brain float (`1,152 B/layer/tok`, `6,912 B/tok` across 6 layers).
    Bf16,
    /// Uniform 8-bit float E4M3 (`580 B/layer/tok`).
    Fp8E4m3,
    /// Split-precision MLA latent KV (`c_kv[512]` in `fp8_e4m3` + `4 B` scale + `k_rope[64]` in `bf16`
    /// = `644 B/layer/tok`, `3,864 B/tok` across 6 MLA layers).
    #[default]
    MlaLatentFp8RopeBf16,
    /// Split-precision `WHT-KV4` latent (`288 B` for `512`) + `bf16` RoPE (`128 B` for `64` = `416 B/layer/tok`).
    WhtKv4,
}

impl SplitKvPrecision {
    /// Bytes per token for a single MLA layer (`644 B` for `MlaLatentFp8RopeBf16`, `416 B` for `WhtKv4`).
    #[must_use]
    pub const fn bytes_per_layer_token(self) -> usize {
        match self {
            Self::F32 => MLA_LATENT_CACHE_DIM * 4,
            Self::Bf16 => MLA_LATENT_CACHE_DIM * 2,
            Self::Fp8E4m3 => MLA_LATENT_CACHE_DIM + 4,
            Self::MlaLatentFp8RopeBf16 => MLA_SPLIT_KV_BYTES_PER_LAYER_TOKEN,
            Self::WhtKv4 => {
                flm_common::mla_wht_kv4_bytes_per_token(MLA_KV_LORA_RANK, MLA_QK_ROPE_HEAD_DIM)
            }
        }
    }

    /// Bytes per token across all 6 MLA layers (`3,864 B/tok` for `MlaLatentFp8RopeBf16`).
    #[must_use]
    pub const fn bytes_per_token_6_layers(self) -> usize {
        self.bytes_per_layer_token() * MLA_NUM_LAYERS_EDGE0_8B
    }
}

/// Namespace exporting [`SplitKvPrecision`] under the canonical identifier `KvPrecision`.
pub mod split_kv {
    pub use super::SplitKvPrecision as KvPrecision;
}

pub use super::split_cache::{
    MlaSplitKvEntry, MlaSplitKvMultiLayerCache, extract_split_mla_and_kda_from_model_state,
    model_state_checkpoint_dims, snap_model_state_to_compressed_anchor,
};

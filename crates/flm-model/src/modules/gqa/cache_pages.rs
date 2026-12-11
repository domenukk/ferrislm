//! Reference-counted `CoW` KV page sealing, zero-copy fork, and flat/paged bridging for [`GqaKvCache`] (`L180.F`).

use std::sync::Arc;

use flm_common::KvPrecision as CoreKvPrecision;

use super::cache::{GQA_PAGE_TOKENS, GqaKvCache, GqaKvPage, GqaKvPrecision, KvLayout, KvPolicy};

/// Effective `(k_pages, v_pages, tail_k, tail_v)` handles returned by [`GqaKvCache::effective_cow_pages`].
pub type EffectiveGqaCowPages = (
    Vec<Arc<GqaKvPage>>,
    Vec<Arc<GqaKvPage>>,
    Arc<Vec<f32>>,
    Arc<Vec<f32>>,
);

impl GqaKvCache {
    /// Returns `true` when host KV tokens live exclusively in `prefix_{k,v}_pages` + `tail_{k,v}`.
    #[must_use]
    pub const fn is_paged_only(&self) -> bool {
        self.paged_only && self.k.is_empty()
    }

    /// Returns `true` if any host-side KV storage (flat or paged) is populated.
    #[must_use]
    pub fn has_host_kv_data(&self) -> bool {
        if self.is_paged_only() {
            !self.prefix_k_pages.is_empty() || !self.tail_k.is_empty()
        } else {
            !self.k.is_empty()
        }
    }

    /// Access sealed immutable `Arc<GqaKvPage>` key blocks (`Rule CoW-1`, `L180.F`).
    #[must_use]
    pub fn prefix_k_pages(&self) -> &[Arc<GqaKvPage>] {
        &self.prefix_k_pages
    }

    /// Access sealed immutable `Arc<GqaKvPage>` value blocks (`Rule CoW-1`, `L180.F`).
    #[must_use]
    pub fn prefix_v_pages(&self) -> &[Arc<GqaKvPage>] {
        &self.prefix_v_pages
    }

    /// Borrow the `CoW` reference-counted partial tail key buffer (`< GQA_PAGE_TOKENS`, `L180.F`).
    #[must_use]
    pub const fn tail_k_arc(&self) -> &Arc<Vec<f32>> {
        &self.tail_k
    }

    /// Borrow the `CoW` reference-counted partial tail value buffer (`< GQA_PAGE_TOKENS`, `L180.F`).
    #[must_use]
    pub const fn tail_v_arc(&self) -> &Arc<Vec<f32>> {
        &self.tail_v
    }

    /// Number of tokens covered by sealed `prefix_k_pages`.
    #[must_use]
    pub const fn sealed_token_count(&self) -> usize {
        self.prefix_k_pages.len() * GQA_PAGE_TOKENS
    }

    /// Count of sealed-page equivalents (`GQA_PAGE_TOKENS` blocks) duplicated in flat `self.k`/`self.v`.
    ///
    /// Returns `0` after [`Self::fork_cow`] because sealed tokens are shared via `Arc<GqaKvPage>`.
    #[must_use]
    pub const fn host_sealed_flat_page_copies(&self) -> usize {
        let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
        if page_words == 0 {
            return 0;
        }
        let k_flat_pages = self.k.capacity().div_euclid(page_words);
        let v_flat_pages = self.v.capacity().div_euclid(page_words);
        k_flat_pages.saturating_add(v_flat_pages)
    }

    pub(super) const fn is_linear_pageable(&self) -> bool {
        let is_ring = matches!(
            self.effective_layout(self.max_seq_len),
            KvLayout::Ring { window, .. } if window > 0
        );
        let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
        !is_ring && page_words > 0
    }

    /// Seal any completed `GQA_PAGE_TOKENS` (`16`-token) chunks from `tail_k`/`tail_v` into `prefix_{k,v}_pages`.
    pub fn seal_full_tail_pages(&mut self) {
        let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
        if page_words == 0 {
            return;
        }
        while self.tail_k.len() >= page_words && self.tail_v.len() >= page_words {
            let tk = Arc::make_mut(&mut self.tail_k);
            let tv = Arc::make_mut(&mut self.tail_v);
            let kp: Vec<f32> = tk.drain(..page_words).collect();
            let vp: Vec<f32> = tv.drain(..page_words).collect();
            self.prefix_k_pages.push(Arc::from(kp.into_boxed_slice()));
            self.prefix_v_pages.push(Arc::from(vp.into_boxed_slice()));
        }
    }

    /// Rebuild `CoW` page blocks from scratch after replacing `self.k`/`self.v` from a checkpoint.
    pub fn rebuild_cow_pages_from_flat(&mut self) {
        self.paged_only = false;
        self.prefix_k_pages.clear();
        self.prefix_v_pages.clear();
        self.tail_k = Arc::new(Vec::new());
        self.tail_v = Arc::new(Vec::new());
        match self.lazy_pages_slot.lock() {
            Ok(mut guard) => {
                *guard = None;
            }
            Err(poisoned) => {
                let mut guard = poisoned.into_inner();
                *guard = None;
            }
        }
        self.sync_sealed_pages_from_flat();
    }

    /// Sync sealed `prefix_{k,v}_pages` from append-only flat `self.k`/`self.v` when flat storage grew.
    pub(super) fn sync_sealed_pages_from_flat(&mut self) {
        if !self.is_linear_pageable() || self.k.is_empty() {
            return;
        }
        let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
        let already_sealed_words = self.prefix_k_pages.len().saturating_mul(page_words);
        let full_pages_total = self.k.len().min(self.v.len()).div_euclid(page_words);
        for page_idx in self.prefix_k_pages.len()..full_pages_total {
            let start = page_idx * page_words;
            let end = start + page_words;
            if let (Some(ks), Some(vs)) = (self.k.get(start..end), self.v.get(start..end)) {
                self.prefix_k_pages
                    .push(Arc::from(ks.to_vec().into_boxed_slice()));
                self.prefix_v_pages
                    .push(Arc::from(vs.to_vec().into_boxed_slice()));
            }
        }
        let new_sealed_words = self.prefix_k_pages.len().saturating_mul(page_words);
        if new_sealed_words >= already_sealed_words {
            let kt = self.k.get(new_sealed_words..).unwrap_or(&[]);
            let vt = self.v.get(new_sealed_words..).unwrap_or(&[]);
            self.tail_k = Arc::new(kt.to_vec());
            self.tail_v = Arc::new(vt.to_vec());
        }
    }

    /// Resolve effective `(k_pages, v_pages, tail_k, tail_v)` handles without copying sealed pages.
    #[must_use]
    pub fn effective_cow_pages(&self) -> EffectiveGqaCowPages {
        let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
        if page_words == 0 || !self.is_linear_pageable() {
            return (
                Vec::new(),
                Vec::new(),
                Arc::new(self.k.clone()),
                Arc::new(self.v.clone()),
            );
        }
        let covered_words = self
            .prefix_k_pages
            .len()
            .saturating_mul(page_words)
            .saturating_add(self.tail_k.len());
        if self.is_paged_only() || covered_words == self.k.len() {
            return (
                self.prefix_k_pages.iter().map(Arc::clone).collect(),
                self.prefix_v_pages.iter().map(Arc::clone).collect(),
                Arc::clone(&self.tail_k),
                Arc::clone(&self.tail_v),
            );
        }
        let mut guard = self
            .lazy_pages_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((cached_words, ref kp, ref vp, ref tk, ref tv)) = *guard
            && cached_words == self.k.len()
        {
            return (
                kp.iter().map(Arc::clone).collect(),
                vp.iter().map(Arc::clone).collect(),
                Arc::clone(tk),
                Arc::clone(tv),
            );
        }
        let mut kp = self.prefix_k_pages.clone();
        let mut vp = self.prefix_v_pages.clone();
        let full_pages = self.k.len().min(self.v.len()).div_euclid(page_words);
        if kp.len() > full_pages {
            kp.truncate(full_pages);
            vp.truncate(full_pages);
        }
        for page_idx in kp.len()..full_pages {
            let start = page_idx * page_words;
            let end = start + page_words;
            if let (Some(ks), Some(vs)) = (self.k.get(start..end), self.v.get(start..end)) {
                kp.push(Arc::from(ks.to_vec().into_boxed_slice()));
                vp.push(Arc::from(vs.to_vec().into_boxed_slice()));
            }
        }
        let rem_start = kp.len().saturating_mul(page_words);
        let tk = Arc::new(self.k.get(rem_start..).unwrap_or(&[]).to_vec());
        let tv = Arc::new(self.v.get(rem_start..).unwrap_or(&[]).to_vec());
        let out = (
            kp.iter().map(Arc::clone).collect(),
            vp.iter().map(Arc::clone).collect(),
            Arc::clone(&tk),
            Arc::clone(&tv),
        );
        *guard = Some((self.k.len(), kp, vp, tk, tv));
        out
    }

    /// Create a zero-copy `CoW` fork sharing sealed `Arc<GqaKvPage>` blocks (`Rule CoW-1`, `L180.F`).
    ///
    /// Shares all sealed 16-token pages and the partial `< 16`-token tail via `Arc::clone` (`0` flat
    /// `Vec` deep copies on fork; subsequent appends clone only the partial tail via `Arc::make_mut`).
    #[must_use]
    pub fn fork_cow(&self) -> Self {
        if !self.is_linear_pageable() {
            let mut ring_cloned = self.clone();
            ring_cloned.device_buffer = None;
            ring_cloned.device_tensor = None;
            return ring_cloned;
        }
        let (key_pages, val_pages, key_tail, val_tail) = self.effective_cow_pages();
        Self {
            k: Vec::new(),
            v: Vec::new(),
            prefix_k_pages: key_pages,
            prefix_v_pages: val_pages,
            tail_k: key_tail,
            tail_v: val_tail,
            len: self.len,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            device_buffer: None,
            device_tensor: None,
            max_seq_len: self.max_seq_len,
            precision: self.precision,
            gqa_precision: self.gqa_precision,
            layout: self.layout,
            policy: self.policy,
            paged_only: true,
            lazy_pages_slot: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Construct a `GqaKvCache` from packed words (populating both flat buffers and sealed `CoW` pages).
    #[must_use]
    pub fn from_packed_words(
        k: Vec<f32>,
        v: Vec<f32>,
        len: usize,
        (kv_heads, head_dim, max_seq_len): (usize, usize, usize),
        precision: CoreKvPrecision,
    ) -> Self {
        let gqa_precision = GqaKvPrecision::from(precision);
        let mut cache = Self {
            k,
            v,
            prefix_k_pages: Vec::new(),
            prefix_v_pages: Vec::new(),
            tail_k: Arc::new(Vec::new()),
            tail_v: Arc::new(Vec::new()),
            len,
            kv_heads,
            head_dim,
            device_buffer: None,
            device_tensor: None,
            max_seq_len,
            precision,
            gqa_precision,
            layout: KvLayout::default(),
            policy: KvPolicy::default(),
            paged_only: false,
            lazy_pages_slot: Arc::new(std::sync::Mutex::new(None)),
        };
        cache.sync_sealed_pages_from_flat();
        cache
    }

    /// Materialize flat `self.k` and `self.v` from paged `CoW` blocks for in-place flat mutations.
    pub fn materialize_flat_kv(&mut self) {
        if !self.is_paged_only() {
            return;
        }
        let (k_words, v_words) = self.export_packed_kv_words();
        self.k = k_words;
        self.v = v_words;
        self.paged_only = false;
    }

    /// Export packed `(k_words, v_words)` across either flat or paged `CoW` storage.
    #[must_use]
    pub fn export_packed_kv_words(&self) -> (Vec<f32>, Vec<f32>) {
        if !self.is_paged_only() {
            return (self.k.clone(), self.v.clone());
        }
        let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
        let total_k = self
            .prefix_k_pages
            .len()
            .saturating_mul(page_words)
            .saturating_add(self.tail_k.len());
        let total_v = self
            .prefix_v_pages
            .len()
            .saturating_mul(page_words)
            .saturating_add(self.tail_v.len());
        let mut k_out = Vec::with_capacity(total_k);
        let mut v_out = Vec::with_capacity(total_v);
        for page in &self.prefix_k_pages {
            k_out.extend_from_slice(page);
        }
        k_out.extend_from_slice(&self.tail_k);
        for page in &self.prefix_v_pages {
            v_out.extend_from_slice(page);
        }
        v_out.extend_from_slice(&self.tail_v);
        (k_out, v_out)
    }

    /// Release host shadow buffers while preserving device-resident allocations.
    pub fn release_host_shadow(&mut self) {
        if self.device_buffer.is_some() {
            self.k.clear();
            self.k.shrink_to_fit();
            self.v.clear();
            self.v.shrink_to_fit();
            self.prefix_k_pages.clear();
            self.prefix_v_pages.clear();
            self.tail_k = Arc::new(Vec::new());
            self.tail_v = Arc::new(Vec::new());
            self.paged_only = false;
        }
    }

    /// Copy host-side state from `src` while preserving any device allocations on `self`.
    pub fn restore_host_from(&mut self, src: &Self) {
        self.k.clone_from(&src.k);
        self.v.clone_from(&src.v);
        self.prefix_k_pages.clone_from(&src.prefix_k_pages);
        self.prefix_v_pages.clone_from(&src.prefix_v_pages);
        self.tail_k = Arc::clone(&src.tail_k);
        self.tail_v = Arc::clone(&src.tail_v);
        self.len = src.len;
        self.kv_heads = src.kv_heads;
        self.head_dim = src.head_dim;
        self.paged_only = src.paged_only;
    }
}

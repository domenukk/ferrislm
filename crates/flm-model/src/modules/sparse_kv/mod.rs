//! Sparse KV paging, 4 KiB-aligned cold-page tiering, and position-free `NoPE` cartridges (`Track L197.B-1`).

pub mod cartridge;
pub mod cold_store;
mod decode;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub use cartridge::{
    BOS_SINK_STRIP_TOKENS, CARTRIDGE_FORMAT_VERSION, CARTRIDGE_HEADER_BYTES, CARTRIDGE_MAGIC,
    CartridgeArchLayout, CartridgeEligibilityError, CartridgeGlobalLayer, CartridgeGlobalPage,
    CartridgeMountReceipt, CartridgeSlicePlan, CartridgeSwaLayer, FINGERPRINT_BYTES,
    FlmKvCartridge, check_cartridge_eligibility, plan_cartridge_slice, strip_bos_sink_rows,
};
#[cfg(not(target_arch = "wasm32"))]
pub use cold_store::FileColdPageBackend;
#[cfg(any(target_os = "linux", target_os = "android"))]
pub use cold_store::linux_o_direct_flag;
pub use cold_store::{
    COLD_PAGE_ALIGNMENT_BYTES, COLD_PAGE_FORMAT_VERSION, COLD_PAGE_HEADER_BYTES, COLD_PAGE_MAGIC,
    ColdPageBackend, ColdPageIoStats, ColdPageSlot, KvColdByteSourceReader, KvColdPageStore,
    MemoryColdPageStore, SealedWhtKv4Page,
};
use cold_store::{U32_WORD_BYTES, arg_err, cadd, cmul, get, shape_err, u32_of, u64_of, usize_of};
pub use decode::{SparseActiveSelection, SparseGqaDecodeConfig, SparseMlaDecodeConfig};
use flm_common::{
    Error, Result,
    policy::{
        SparseCentroidMode, SparseKvPolicy, wht_kv4_words_for_elements,
        wht_sketch_2bit_words_for_elements,
    },
    sampling::f64_to_f32_lossy,
};
use flm_ops::kernels::wht_kv::mla_wht_kv4_token_words;
use flm_quant::wht_kv::{
    PageCentroid, WhtKeyDcMean, centroid_bf16_words, pack_f32_to_bf16_words,
    pack_wht_kv4_and_sketch_into_rotated, select_wht_block_size,
};

const MLA_KV_GROUP_COUNT: usize = 1;

/// Attention family layout managed by a [`SparseKvPageIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SparseKvLayerKind {
    /// Grouped-Query Attention with separate `WHT-KV4` `K` and `V` buffers.
    Gqa,
    /// Multi-head Latent Attention storing split `[WHT-KV4 latent, Bf16 k_rope]` in `k_kv4_words`.
    Mla {
        /// Decoupled rotary key dimension (`qk_rope_head_dim`).
        qk_rope_dim: usize,
    },
}

/// Residency state of a sealed sparse KV page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageResidency {
    /// `WHT-KV4` payload resides hot in RAM.
    Hot(Arc<SealedWhtKv4Page>),
    /// `WHT-KV4` payload has been spilled to a 4 KiB-aligned slot in [`KvColdPageStore`].
    Cold(Box<ColdPageSlot>),
}

impl PageResidency {
    /// Returns the [`ColdPageSlot`] if this page is currently spilled to cold storage.
    #[must_use]
    pub const fn cold_slot(&self) -> Option<ColdPageSlot> {
        match self {
            Self::Hot(_) => None,
            Self::Cold(slot) => Some(**slot),
        }
    }
}

/// Always-hot `WHT-2bit` sketches, optional `bf16` centroids, and residency for one sealed page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedSparsePage {
    /// Zero-based sequential page index in this layer.
    pub page_idx: u32,
    /// Inclusive starting token position covered by this page.
    pub start_token: usize,
    /// Number of valid tokens stored in this page.
    pub token_count: usize,
    /// Group-major `WHT-2bit` key sketches `[num_kv_groups, token_count, sketch_words_per_group]`.
    pub sketches: Vec<u32>,
    /// Optional per-KV-group `bf16` rotated centroids when [`SparseCentroidMode::Enabled`].
    pub centroids: Option<Vec<PageCentroid>>,
    /// Hot or cold residency state of the `WHT-KV4` token payload.
    pub residency: PageResidency,
}

impl SealedSparsePage {
    /// Exclusive ending token position covered by this page.
    #[must_use]
    pub const fn end_token(&self) -> usize {
        self.start_token.saturating_add(self.token_count)
    }
    /// Always-hot byte footprint of `WHT-2bit` sketches.
    #[must_use]
    pub const fn sketch_bytes(&self) -> usize {
        self.sketches.len().saturating_mul(U32_WORD_BYTES)
    }
    /// Always-hot byte footprint of `bf16` centroids (`0` when disabled).
    #[must_use]
    pub fn centroid_bytes(&self) -> usize {
        let Some(cs) = &self.centroids else { return 0 };
        cs.iter()
            .map(|c| (c.k_mean_rot_bf16.len() + c.v_mean_rot_bf16.len()) * U32_WORD_BYTES)
            .sum()
    }
    /// Hot `WHT-KV4` payload bytes (`0` when [`PageResidency::Cold`]).
    #[must_use]
    pub fn hot_payload_bytes(&self) -> usize {
        match &self.residency {
            PageResidency::Hot(page) => page.payload_bytes(),
            PageResidency::Cold(_) => 0,
        }
    }
    /// Borrows the contiguous `[token_count, sk_w]` sketch slice for `group_idx`.
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `group_idx` is out of bounds.
    pub fn group_sketches(&self, group_idx: usize, sk_w: usize) -> Result<&[u32]> {
        let stride = cmul(self.token_count, sk_w, "sketch stride")?;
        let start = cmul(group_idx, stride, "sketch start")?;
        let end = cadd(start, stride, "sketch end")?;
        get(&self.sketches, start..end, "group_sketches")
    }
}

/// Exact memory-footprint and tiering telemetry snapshot for a [`SparseKvPageIndex`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseKvTelemetry {
    /// Active `WHT-KV4` payload bytes resident in [`PageResidency::Hot`] sealed pages.
    pub hot_kv4_bytes: u64,
    /// Always-hot `WHT-2bit` sketch bytes across all sealed pages.
    pub sketch_bytes: u64,
    /// Always-hot `bf16` centroid bytes across all sealed pages.
    pub centroid_bytes: u64,
    /// Cumulative 4 KiB-aligned bytes spilled to [`KvColdPageStore`].
    pub cold_spilled_bytes: u64,
    /// Cumulative cold-page fetches serviced via [`KvColdPageStore::read_page`].
    pub cold_fetches: u64,
    /// Cumulative hot sealed pages evicted to [`PageResidency::Cold`].
    pub evictions: u64,
    /// Total sealed pages (hot + cold).
    pub sealed_pages: usize,
    /// Sealed pages currently hot in RAM.
    pub hot_pages: usize,
    /// Sealed pages currently spilled to cold storage.
    pub cold_pages: usize,
    /// Unsealed tokens in the trailing open page.
    pub open_tokens: usize,
    /// Total visible tokens across sealed pages plus the open page.
    pub total_tokens: usize,
}

type CentroidAccPair = (Vec<Vec<f64>>, Vec<Vec<f64>>);

#[derive(Debug, Clone)]
struct OpenSparsePage {
    token_count: usize,
    k_kv4_words: Vec<u32>,
    v_kv4_words: Vec<u32>,
    group_sketches: Vec<Vec<u32>>,
    centroid_acc: Option<CentroidAccPair>,
}

impl OpenSparsePage {
    fn new(groups: usize, head_dim: usize, centroids: bool) -> Self {
        let acc = centroids.then(|| {
            let z = vec![vec![0.0f64; head_dim]; groups];
            (z.clone(), z)
        });
        Self {
            token_count: 0,
            k_kv4_words: Vec::new(),
            v_kv4_words: Vec::new(),
            group_sketches: vec![Vec::new(); groups],
            centroid_acc: acc,
        }
    }

    fn reset(&mut self) {
        self.token_count = 0;
        self.k_kv4_words.clear();
        self.v_kv4_words.clear();
        for g in &mut self.group_sketches {
            g.clear();
        }
        if let Some((ks, vs)) = &mut self.centroid_acc {
            for (k, v) in ks.iter_mut().zip(vs) {
                k.fill(0.0);
                v.fill(0.0);
            }
        }
    }
}

#[derive(Debug, Default)]
struct ByteCounters {
    hot: u64,
    sketch: u64,
    centroid: u64,
    cold_spilled: u64,
    evictions: u64,
}

/// Per-layer sparse KV page table with `WHT-2bit` sketches, optional centroids, and cold-page tiering.
#[derive(Debug)]
pub struct SparseKvPageIndex {
    layer_idx: u32,
    kind: SparseKvLayerKind,
    policy: SparseKvPolicy,
    row_dim: usize,
    num_kv_groups: usize,
    head_dim: usize,
    wht_block: usize,
    dc_mean: Option<WhtKeyDcMean>,
    sealed_pages: Vec<SealedSparsePage>,
    sealed_token_count: usize,
    open_page: OpenSparsePage,
    cold_store: Option<Arc<KvColdPageStore>>,
    counts: ByteCounters,
    cold_fetches: AtomicU64,
}

fn validate_dc_mean(dc_mean: Option<&WhtKeyDcMean>, row_dim: usize) -> Result<()> {
    if let Some(mu) = dc_mean
        && (mu.row_dim != row_dim || mu.mean.len() != row_dim)
    {
        return Err(shape_err("WhtKeyDcMean dimension mismatch"));
    }
    Ok(())
}

impl SparseKvPageIndex {
    /// Creates a new `GQA` [`SparseKvPageIndex`].
    ///
    /// # Errors
    /// Returns [`Error`] on invalid policy, zero dims, unsupported `head_dim`, or `dc_mean` mismatch.
    pub fn new_gqa(
        layer: u32,
        policy: SparseKvPolicy,
        kv_heads: usize,
        head_dim: usize,
        dc: Option<WhtKeyDcMean>,
        store: Option<Arc<KvColdPageStore>>,
    ) -> Result<Self> {
        let kind = SparseKvLayerKind::Gqa;
        Self::build(layer, kind, policy, kv_heads, head_dim, dc, store)
    }

    /// Creates a new split-precision `MLA` [`SparseKvPageIndex`] (`num_kv_groups = 1`).
    ///
    /// # Errors
    /// Returns [`Error`] on invalid policy, unsupported `kv_lora_rank`, or `dc_mean` mismatch.
    pub fn new_mla(
        layer: u32,
        policy: SparseKvPolicy,
        rank: usize,
        qk_rope_dim: usize,
        dc: Option<WhtKeyDcMean>,
        store: Option<Arc<KvColdPageStore>>,
    ) -> Result<Self> {
        let kind = SparseKvLayerKind::Mla { qk_rope_dim };
        Self::build(layer, kind, policy, MLA_KV_GROUP_COUNT, rank, dc, store)
    }

    fn build(
        layer_idx: u32,
        kind: SparseKvLayerKind,
        policy: SparseKvPolicy,
        num_kv_groups: usize,
        head_dim: usize,
        dc_mean: Option<WhtKeyDcMean>,
        cold_store: Option<Arc<KvColdPageStore>>,
    ) -> Result<Self> {
        policy.validate()?;
        if num_kv_groups == 0 || head_dim == 0 {
            return Err(shape_err("num_kv_groups and head_dim must be non-zero"));
        }
        let wht_block = select_wht_block_size(head_dim)
            .ok_or_else(|| shape_err("head_dim has no valid WHT block size"))?;
        let row_dim = cmul(num_kv_groups, head_dim, "row_dim")?;
        validate_dc_mean(dc_mean.as_ref(), row_dim)?;
        let centroids = matches!(policy.centroids, SparseCentroidMode::Enabled);
        Ok(Self {
            layer_idx,
            kind,
            policy,
            row_dim,
            num_kv_groups,
            head_dim,
            wht_block,
            dc_mean,
            sealed_pages: Vec::new(),
            sealed_token_count: 0,
            open_page: OpenSparsePage::new(num_kv_groups, head_dim, centroids),
            cold_store,
            counts: ByteCounters::default(),
            cold_fetches: AtomicU64::new(0),
        })
    }

    /// Zero-based transformer layer index.
    #[must_use]
    pub const fn layer_idx(&self) -> u32 {
        self.layer_idx
    }
    /// Attention family layout (`GQA` or `MLA`).
    #[must_use]
    pub const fn kind(&self) -> SparseKvLayerKind {
        self.kind
    }
    /// Active sparse KV paging policy.
    #[must_use]
    pub const fn policy(&self) -> SparseKvPolicy {
        self.policy
    }
    /// Flattened row dimension (`num_kv_groups * head_dim`).
    #[must_use]
    pub const fn row_dim(&self) -> usize {
        self.row_dim
    }
    /// Number of independent KV groups.
    #[must_use]
    pub const fn num_kv_groups(&self) -> usize {
        self.num_kv_groups
    }
    /// Per-group dimension (`head_dim` or `kv_lora_rank`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }
    /// Optional frozen key/latent DC mean.
    #[must_use]
    pub const fn dc_mean(&self) -> Option<&WhtKeyDcMean> {
        self.dc_mean.as_ref()
    }
    /// Sealed pages in sequential order.
    #[must_use]
    pub fn sealed_pages(&self) -> &[SealedSparsePage] {
        &self.sealed_pages
    }
    /// Total visible tokens across sealed pages plus the trailing open page.
    #[must_use]
    pub const fn total_tokens(&self) -> usize {
        self.sealed_token_count + self.open_page.token_count
    }
    /// Sketch `u32` words per token per KV group.
    #[must_use]
    pub const fn sketch_words_per_group(&self) -> usize {
        wht_sketch_2bit_words_for_elements(self.head_dim)
    }
    /// Decoupled `MLA` rotary dimension (`0` for `GQA`).
    #[must_use]
    pub const fn qk_rope_dim(&self) -> usize {
        match self.kind {
            SparseKvLayerKind::Gqa => 0,
            SparseKvLayerKind::Mla { qk_rope_dim } => qk_rope_dim,
        }
    }
    /// Packed `u32` `k_kv4_words` stored per token.
    #[must_use]
    pub const fn k_words_per_token(&self) -> usize {
        let (g, d) = (self.num_kv_groups, self.head_dim);
        match self.kind {
            SparseKvLayerKind::Gqa => g * wht_kv4_words_for_elements(d),
            SparseKvLayerKind::Mla { qk_rope_dim } => mla_wht_kv4_token_words(d, qk_rope_dim),
        }
    }
    /// Packed `u32` `v_kv4_words` stored per token (`0` for `MLA`).
    #[must_use]
    pub const fn v_words_per_token(&self) -> usize {
        let (g, d) = (self.num_kv_groups, self.head_dim);
        match self.kind {
            SparseKvLayerKind::Gqa => g * wht_kv4_words_for_elements(d),
            SparseKvLayerKind::Mla { .. } => 0,
        }
    }

    /// Replaces `dc_mean` while the index is empty.
    /// # Errors
    /// Returns [`Error`] if tokens exist or `dc_mean` mismatches `row_dim`.
    pub fn set_dc_mean(&mut self, dc_mean: Option<WhtKeyDcMean>) -> Result<()> {
        if self.total_tokens() > 0 {
            return Err(arg_err("cannot set dc_mean on non-empty index"));
        }
        validate_dc_mean(dc_mean.as_ref(), self.row_dim)?;
        self.dc_mean = dc_mean;
        Ok(())
    }
    /// Attaches a [`KvColdPageStore`] and immediately enforces `policy.hot_budget_bytes`.
    /// # Errors
    /// Returns [`Error`] if spilling an over-budget hot page fails.
    pub fn attach_cold_store(&mut self, store: Arc<KvColdPageStore>) -> Result<usize> {
        self.cold_store = Some(store);
        self.enforce_hot_budget()
    }
    /// Point-in-time memory-footprint and tiering telemetry snapshot.
    #[must_use]
    pub fn telemetry(&self) -> SparseKvTelemetry {
        let (mut hot_pages, mut cold_pages) = (0usize, 0usize);
        for p in &self.sealed_pages {
            match p.residency {
                PageResidency::Hot(_) => hot_pages += 1,
                PageResidency::Cold(_) => cold_pages += 1,
            }
        }
        SparseKvTelemetry {
            hot_kv4_bytes: self.counts.hot,
            sketch_bytes: self.counts.sketch,
            centroid_bytes: self.counts.centroid,
            cold_spilled_bytes: self.counts.cold_spilled,
            cold_fetches: self.cold_fetches.load(Ordering::Relaxed),
            evictions: self.counts.evictions,
            sealed_pages: self.sealed_pages.len(),
            hot_pages,
            cold_pages,
            open_tokens: self.open_page.token_count,
            total_tokens: self.total_tokens(),
        }
    }
    fn anchor_recent(&self, seq_len: usize) -> (usize, usize) {
        let anc = self.policy.anchor_tokens.min(seq_len);
        (
            anc,
            seq_len.saturating_sub(self.policy.recent_window).max(anc),
        )
    }
    fn push_sketch(&mut self, g: usize, sk: &[u32]) -> Result<()> {
        let groups = &mut self.open_page.group_sketches;
        groups
            .get_mut(g)
            .ok_or_else(|| shape_err("sk"))?
            .extend_from_slice(sk);
        Ok(())
    }

    /// Appends one `GQA` token `(k_f32, v_f32)` with single-WHT sketch packing and auto-sealing.
    ///
    /// # Errors
    /// Returns [`Error`] on kind/length mismatch, packing error, or cold spill error.
    pub fn append_gqa_token(&mut self, k_f32: &[f32], v_f32: &[f32]) -> Result<Option<u32>> {
        if !matches!(self.kind, SparseKvLayerKind::Gqa) {
            return Err(arg_err("append_gqa_token called on MLA index"));
        }
        if k_f32.len() != self.row_dim || v_f32.len() != self.row_dim {
            return Err(shape_err("GQA token length mismatch"));
        }
        let (d, blk) = (self.head_dim, self.wht_block);
        let kv4_w = wht_kv4_words_for_elements(d);
        let (mut kr, mut vr) = (vec![0.0f32; d], vec![0.0f32; d]);
        let (mut kp, mut vp) = (vec![0u32; kv4_w], vec![0u32; kv4_w]);
        let mut skp = vec![0u32; self.sketch_words_per_group()];
        for g in 0..self.num_kv_groups {
            let r = g * d..(g + 1) * d;
            let mu = match &self.dc_mean {
                Some(m) => Some(m.head_slice(g, d)?),
                None => None,
            };
            let (kh, vh) = (get(k_f32, r.clone(), "k")?, get(v_f32, r, "v")?);
            pack_wht_kv4_and_sketch_into_rotated(kh, mu, blk, &mut kr, &mut kp, Some(&mut skp))?;
            pack_wht_kv4_and_sketch_into_rotated(vh, None, blk, &mut vr, &mut vp, None)?;
            self.open_page.k_kv4_words.extend_from_slice(&kp);
            self.open_page.v_kv4_words.extend_from_slice(&vp);
            self.push_sketch(g, &skp)?;
            self.accumulate_centroid(g, &kr, &vr)?;
        }
        self.finish_open_token()
    }

    /// Appends one split-precision `MLA` token `(latent_f32, k_rope_f32)` with single-WHT packing.
    ///
    /// # Errors
    /// Returns [`Error`] on kind/length mismatch, packing error, or cold spill error.
    pub fn append_mla_token(&mut self, latent: &[f32], k_rope: &[f32]) -> Result<Option<u32>> {
        let SparseKvLayerKind::Mla { qk_rope_dim } = self.kind else {
            return Err(arg_err("append_mla_token called on GQA index"));
        };
        if latent.len() != self.head_dim || k_rope.len() != qk_rope_dim {
            return Err(shape_err("MLA token length mismatch"));
        }
        let (d, blk) = (self.head_dim, self.wht_block);
        let mut rot = vec![0.0f32; d];
        let mut lp = vec![0u32; wht_kv4_words_for_elements(d)];
        let mut rp = vec![0u32; centroid_bf16_words(qk_rope_dim)];
        let mut skp = vec![0u32; self.sketch_words_per_group()];
        let mu = self.dc_mean.as_ref().map(WhtKeyDcMean::as_slice);
        pack_wht_kv4_and_sketch_into_rotated(latent, mu, blk, &mut rot, &mut lp, Some(&mut skp))?;
        if !rp.is_empty() {
            pack_f32_to_bf16_words(k_rope, &mut rp)?;
        }
        self.open_page.k_kv4_words.extend_from_slice(&lp);
        self.open_page.k_kv4_words.extend_from_slice(&rp);
        self.push_sketch(0, &skp)?;
        self.accumulate_centroid(0, &rot, &rot)?;
        self.finish_open_token()
    }

    fn finish_open_token(&mut self) -> Result<Option<u32>> {
        self.open_page.token_count += 1;
        if self.open_page.token_count >= self.policy.effective_page_tokens(self.total_tokens()) {
            self.seal_partial_page()
        } else {
            Ok(None)
        }
    }
    fn accumulate_centroid(&mut self, g: usize, kr: &[f32], vr: &[f32]) -> Result<()> {
        if let Some((ks, vs)) = &mut self.open_page.centroid_acc {
            let kd = ks.get_mut(g).ok_or_else(|| shape_err("k acc"))?;
            let vd = vs.get_mut(g).ok_or_else(|| shape_err("v acc"))?;
            for (d, &x) in kd.iter_mut().zip(kr) {
                *d += f64::from(x);
            }
            for (d, &x) in vd.iter_mut().zip(vr) {
                *d += f64::from(x);
            }
        }
        Ok(())
    }
    /// Seals the non-empty trailing open page, updates telemetry, and enforces `hot_budget_bytes`.
    /// # Errors
    /// Returns [`Error`] on centroid packing or cold-page spill failure.
    pub fn seal_partial_page(&mut self) -> Result<Option<u32>> {
        let tc = self.open_page.token_count;
        if tc == 0 {
            return Ok(None);
        }
        let page_idx = u32_of(self.sealed_pages.len(), "page_idx")?;
        let token_count = u32_of(tc, "token_count")?;
        let centroids = self.build_open_centroids(token_count)?;
        let cap = self.num_kv_groups * tc * self.sketch_words_per_group();
        let mut sketches = Vec::with_capacity(cap);
        for g in &self.open_page.group_sketches {
            sketches.extend_from_slice(g);
        }
        let payload = SealedWhtKv4Page {
            page_idx,
            layer_idx: self.layer_idx,
            token_count,
            k_kv4_words: core::mem::take(&mut self.open_page.k_kv4_words),
            v_kv4_words: core::mem::take(&mut self.open_page.v_kv4_words),
        };
        self.open_page.reset();
        Ok(Some(self.push_sealed_page(payload, sketches, centroids)?))
    }
    fn build_open_centroids(&self, page_len: u32) -> Result<Option<Vec<PageCentroid>>> {
        let Some((ks, vs)) = &self.open_page.centroid_acc else {
            return Ok(None);
        };
        let inv = 1.0f64 / f64::from(page_len);
        let mut out = Vec::with_capacity(self.num_kv_groups);
        for (ka, va) in ks.iter().zip(vs) {
            let km: Vec<f32> = ka.iter().map(|&s| f64_to_f32_lossy(s * inv, 0.0)).collect();
            let vm: Vec<f32> = va.iter().map(|&s| f64_to_f32_lossy(s * inv, 0.0)).collect();
            out.push(PageCentroid::from_rotated_means(&km, &vm, page_len)?);
        }
        Ok(Some(out))
    }
    /// Injects a pre-packed `WHT-KV4` page and group-major `WHT-2bit` sketches verbatim (zero re-quantization).
    /// # Errors
    /// Returns [`Error`] if the open page is non-empty, word counts mismatch, or eviction fails.
    pub fn mount_sealed_page(
        &mut self,
        mut page: SealedWhtKv4Page,
        sketches: Vec<u32>,
        centroids: Option<Vec<PageCentroid>>,
    ) -> Result<u32> {
        if self.open_page.token_count > 0 {
            return Err(arg_err("open page must be empty before mounting"));
        }
        let t = usize_of(page.token_count, "token_count")?;
        if t == 0
            || page.k_kv4_words.len() != t * self.k_words_per_token()
            || page.v_kv4_words.len() != t * self.v_words_per_token()
            || sketches.len() != t * self.num_kv_groups * self.sketch_words_per_group()
        {
            return Err(shape_err("mounted page word count mismatch"));
        }
        if let Some(ref cs) = centroids
            && (cs.len() != self.num_kv_groups
                || cs
                    .iter()
                    .any(|c| c.dim != self.head_dim || c.page_len != page.token_count))
        {
            return Err(shape_err("mounted centroid shape mismatch"));
        }
        page.page_idx = u32_of(self.sealed_pages.len(), "page_idx")?;
        page.layer_idx = self.layer_idx;
        self.push_sealed_page(page, sketches, centroids)
    }
    fn push_sealed_page(
        &mut self,
        payload: SealedWhtKv4Page,
        sketches: Vec<u32>,
        centroids: Option<Vec<PageCentroid>>,
    ) -> Result<u32> {
        let page_idx = payload.page_idx;
        let token_count = usize_of(payload.token_count, "token_count")?;
        let sealed = SealedSparsePage {
            page_idx,
            start_token: self.sealed_token_count,
            token_count,
            sketches,
            centroids,
            residency: PageResidency::Hot(Arc::new(payload)),
        };
        let hb = u64_of(sealed.hot_payload_bytes(), "hot")?;
        let sb = u64_of(sealed.sketch_bytes(), "sk")?;
        let cb = u64_of(sealed.centroid_bytes(), "c")?;
        self.counts.hot = self.counts.hot.saturating_add(hb);
        self.counts.sketch = self.counts.sketch.saturating_add(sb);
        self.counts.centroid = self.counts.centroid.saturating_add(cb);
        self.sealed_token_count = cadd(self.sealed_token_count, token_count, "sealed tokens")?;
        self.sealed_pages.push(sealed);
        let evicted = self.enforce_hot_budget()?;
        if evicted > 0 {
            tracing::trace!(layer = self.layer_idx, evicted, "evicted cold KV pages");
        }
        Ok(page_idx)
    }

    /// Deterministically spills oldest non-anchor far pages to the attached [`KvColdPageStore`].
    ///
    /// # Errors
    /// Returns [`Error`] if writing a cold page to the attached store fails.
    pub fn enforce_hot_budget(&mut self) -> Result<usize> {
        let Some(budget) = self.policy.hot_budget_bytes else {
            return Ok(0);
        };
        if self.counts.hot <= budget {
            return Ok(0);
        }
        let Some(store) = self.cold_store.as_ref().map(Arc::clone) else {
            tracing::warn!(layer = self.layer_idx, budget, "no cold store attached");
            return Ok(0);
        };
        let (anchor_end, recent_start) = self.anchor_recent(self.total_tokens());
        let mut evicted = 0usize;
        for page in &mut self.sealed_pages {
            if self.counts.hot <= budget {
                break;
            }
            if page.start_token < anchor_end || page.end_token() > recent_start {
                continue;
            }
            if let PageResidency::Hot(arc) = &page.residency {
                let hot_b = u64_of(arc.payload_bytes(), "payload")?;
                let slot = store.write_page(arc)?;
                let cold_b = u64_of(slot.aligned_byte_len, "aligned")?;
                page.residency = PageResidency::Cold(Box::new(slot));
                self.counts.hot = self.counts.hot.saturating_sub(hot_b);
                self.counts.cold_spilled = self.counts.cold_spilled.saturating_add(cold_b);
                self.counts.evictions = self.counts.evictions.saturating_add(1);
                evicted += 1;
            }
        }
        if self.counts.hot > budget {
            tracing::warn!(layer = self.layer_idx, budget, "pinned pages exceed budget");
        }
        Ok(evicted)
    }

    pub(crate) fn materialize_sealed_page(
        &self,
        p: &SealedSparsePage,
    ) -> Result<Arc<SealedWhtKv4Page>> {
        match &p.residency {
            PageResidency::Hot(arc) => Ok(Arc::clone(arc)),
            PageResidency::Cold(slot) => {
                let store = self.cold_store.as_ref().ok_or_else(|| {
                    Error::Config(format!("cold page {} missing store", p.page_idx))
                })?;
                let loaded = store.read_page(**slot)?;
                self.cold_fetches.fetch_add(1, Ordering::Relaxed);
                Ok(Arc::new(loaded))
            }
        }
    }
}

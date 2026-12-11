//! Native `FLMIKV1` pre-compiled KV cartridge bridge and `WHT-KV4` logical KV bank
//! (`Track L198.B`).
//!
//! Exports and mounts all `logical_layer_count()` `NoPE` global layers and trailing `SWA` windows
//! across prelude, looped core passes, and coda with BOS-sink stripping and **zero double
//! quantization**.

use std::collections::BTreeSet;

use flm_common::{
    Error, ModelSpec, Result,
    policy::{SparseKvPolicy, wht_kv4_words_for_elements, wht_sketch_2bit_words_for_elements},
};
use flm_quant::wht_kv::{
    WhtKeyDcMean, axpy_wht_kv4_rotated, dot_wht_kv4_prerotated, fold_dc_mean_query_bias,
    pack_wht_kv4_row, select_wht_block_size, wht_rotate_row_inplace, wht_unrotate_row_inplace,
};

pub use super::kv_f32::{LoopedAttentionQuery, LoopedF32KvBank, LoopedF32KvLayer};
use super::kv_f32::{
    ONE_USIZE, ZERO_F32, ZERO_USIZE, arg_err, checked_mul, compute_effective_attn_scale,
    head_slice, head_slice_mut, normalize_softmax_logits, shape_err, sink_for_head,
    validate_query_geometry,
};
use crate::{
    arch::inkling::InklingLoopConfig,
    modules::sparse_kv::{
        CartridgeGlobalLayer, CartridgeGlobalPage, CartridgeMountReceipt, CartridgeSwaLayer,
        FINGERPRINT_BYTES, FlmKvCartridge, SparseKvPageIndex, check_cartridge_eligibility,
        strip_bos_sink_rows,
    },
};

const ZERO_U32: u32 = 0;

#[inline]
fn u32_of(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val).map_err(|err| shape_err(format!("{label} ({val}) exceeds u32: {err}")))
}

#[inline]
fn usize_of(val: u32, label: &str) -> Result<usize> {
    usize::try_from(val).map_err(|err| shape_err(format!("{label} ({val}) exceeds usize: {err}")))
}

/// Trailing packed `WHT-KV4` sliding-window cache for a single local `SWA` logical layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwaWhtKv4Ring {
    logical_layer: u32,
    kv_heads: usize,
    head_dim: usize,
    wht_block: usize,
    window_size: usize,
    words_per_head: usize,
    words_per_token: usize,
    total_seen_tokens: usize,
    stored_tokens: usize,
    k_kv4_words: Vec<u32>,
    v_kv4_words: Vec<u32>,
}

impl SwaWhtKv4Ring {
    /// Creates an empty `WHT-KV4` sliding-window ring buffer.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on zero dims or unsupported `WHT` block size.
    pub fn new(
        logical_layer: u32,
        kv_heads: usize,
        head_dim: usize,
        window_size: usize,
    ) -> Result<Self> {
        if kv_heads == ZERO_USIZE || head_dim == ZERO_USIZE || window_size == ZERO_USIZE {
            return Err(shape_err(
                "SwaWhtKv4Ring requires non-zero kv_heads, head_dim, and window_size".to_owned(),
            ));
        }
        let wht_block = select_wht_block_size(head_dim)
            .ok_or_else(|| shape_err(format!("head_dim {head_dim} has no valid WHT block size")))?;
        let words_per_head = wht_kv4_words_for_elements(head_dim);
        let words_per_token = checked_mul(kv_heads, words_per_head, "swa words_per_token")?;
        Ok(Self {
            logical_layer,
            kv_heads,
            head_dim,
            wht_block,
            window_size,
            words_per_head,
            words_per_token,
            total_seen_tokens: ZERO_USIZE,
            stored_tokens: ZERO_USIZE,
            k_kv4_words: Vec::new(),
            v_kv4_words: Vec::new(),
        })
    }

    /// Logical layer index.
    #[must_use]
    pub const fn logical_layer(&self) -> u32 {
        self.logical_layer
    }

    /// Number of KV heads.
    #[must_use]
    pub const fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Per-head dimension.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Total logical tokens processed through this layer (`>= stored_tokens`).
    #[must_use]
    pub const fn total_seen_tokens(&self) -> usize {
        self.total_seen_tokens
    }

    /// Number of trailing tokens retained in chronological order (`<= window_size`).
    #[must_use]
    pub const fn stored_tokens(&self) -> usize {
        self.stored_tokens
    }

    /// Packed `WHT-KV4` key words currently stored in chronological order.
    #[must_use]
    pub fn k_kv4_words(&self) -> &[u32] {
        &self.k_kv4_words
    }

    /// Packed `WHT-KV4` value words currently stored in chronological order.
    #[must_use]
    pub fn v_kv4_words(&self) -> &[u32] {
        &self.v_kv4_words
    }

    /// Quantizes and appends one `(k_f32, v_f32)` token, evicting the oldest token if full.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch or `WHT-KV4` packing error.
    pub fn append_token(&mut self, k_f32: &[f32], v_f32: &[f32]) -> Result<()> {
        let row_dim = checked_mul(self.kv_heads, self.head_dim, "swa row_dim")?;
        if k_f32.len() != row_dim || v_f32.len() != row_dim {
            return Err(shape_err(format!(
                "SwaWhtKv4Ring layer {} token len mismatch: k={}, v={}, expected {row_dim}",
                self.logical_layer,
                k_f32.len(),
                v_f32.len()
            )));
        }
        let mut kp = vec![ZERO_U32; self.words_per_head];
        let mut vp = vec![ZERO_U32; self.words_per_head];
        if self.stored_tokens == self.window_size {
            self.k_kv4_words.drain(ZERO_USIZE..self.words_per_token);
            self.v_kv4_words.drain(ZERO_USIZE..self.words_per_token);
            self.stored_tokens -= ONE_USIZE;
        }
        for kvh in ZERO_USIZE..self.kv_heads {
            let kh = head_slice(k_f32, kvh, self.head_dim, "swa k")?;
            let vh = head_slice(v_f32, kvh, self.head_dim, "swa v")?;
            pack_wht_kv4_row(kh, None, self.wht_block, &mut kp)
                .map_err(|err| Error::Quant(err.to_string()))?;
            pack_wht_kv4_row(vh, None, self.wht_block, &mut vp)
                .map_err(|err| Error::Quant(err.to_string()))?;
            self.k_kv4_words.extend_from_slice(&kp);
            self.v_kv4_words.extend_from_slice(&vp);
        }
        self.stored_tokens += ONE_USIZE;
        self.total_seen_tokens += ONE_USIZE;
        Ok(())
    }

    /// Exports trailing `min(total_seen - bos_strip_tokens, window_size)` packed `WHT-KV4` rows
    /// verbatim with zero re-quantization.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `bos_strip_tokens > total_seen_tokens`.
    pub fn to_cartridge_swa_layer(&self, bos_strip_tokens: usize) -> Result<CartridgeSwaLayer> {
        let kept_total = self
            .total_seen_tokens
            .checked_sub(bos_strip_tokens)
            .ok_or_else(|| {
                shape_err(format!(
                    "SWA layer {} has {} tokens < bos_strip_tokens ({bos_strip_tokens})",
                    self.logical_layer, self.total_seen_tokens
                ))
            })?;
        let target_tokens = kept_total.min(self.window_size).min(self.stored_tokens);
        let drop_from_stored = self.stored_tokens - target_tokens;
        let k_kept =
            strip_bos_sink_rows(&self.k_kv4_words, self.words_per_token, drop_from_stored)?;
        let v_kept =
            strip_bos_sink_rows(&self.v_kv4_words, self.words_per_token, drop_from_stored)?;
        Ok(CartridgeSwaLayer {
            layer_idx: self.logical_layer,
            num_kv_groups: u32_of(self.kv_heads, "swa kv_heads")?,
            head_dim: u32_of(self.head_dim, "swa head_dim")?,
            token_count: u32_of(target_tokens, "swa token_count")?,
            k_kv4_words: k_kept.to_vec(),
            v_kv4_words: v_kept.to_vec(),
        })
    }

    fn validate_mount(
        &self,
        layer: &CartridgeSwaLayer,
        cartridge_total_tokens: usize,
    ) -> Result<()> {
        if self.total_seen_tokens != ZERO_USIZE || self.stored_tokens != ZERO_USIZE {
            return Err(arg_err(format!(
                "SwaWhtKv4Ring layer {} must be empty before mounting",
                self.logical_layer
            )));
        }
        let groups = usize_of(layer.num_kv_groups, "swa groups")?;
        let dim = usize_of(layer.head_dim, "swa head_dim")?;
        let tokens = usize_of(layer.token_count, "swa token_count")?;
        if groups != self.kv_heads || dim != self.head_dim {
            return Err(shape_err(format!(
                "SWA layer {} geometry mismatch: got ({groups}, {dim}), expected ({}, {})",
                self.logical_layer, self.kv_heads, self.head_dim
            )));
        }
        if tokens > self.window_size || tokens > cartridge_total_tokens {
            return Err(shape_err(format!(
                "SWA layer {} token_count {tokens} exceeds window {} or total {cartridge_total_tokens}",
                self.logical_layer, self.window_size
            )));
        }
        let expected_words = checked_mul(tokens, self.words_per_token, "swa expected_words")?;
        if layer.k_kv4_words.len() != expected_words || layer.v_kv4_words.len() != expected_words {
            return Err(shape_err(format!(
                "SWA layer {} packed word count mismatch (expected {expected_words})",
                self.logical_layer
            )));
        }
        Ok(())
    }

    fn apply_mount(
        &mut self,
        layer: &CartridgeSwaLayer,
        cartridge_total_tokens: usize,
    ) -> Result<()> {
        let tokens = usize_of(layer.token_count, "swa token_count")?;
        self.k_kv4_words.clone_from(&layer.k_kv4_words);
        self.v_kv4_words.clone_from(&layer.v_kv4_words);
        self.stored_tokens = tokens;
        self.total_seen_tokens = cartridge_total_tokens;
        Ok(())
    }

    /// Resets stored window state.
    pub fn reset(&mut self) {
        self.k_kv4_words.clear();
        self.v_kv4_words.clear();
        self.stored_tokens = ZERO_USIZE;
        self.total_seen_tokens = ZERO_USIZE;
    }

    fn token_words(&self, key_pos: usize, kvh: usize) -> Result<(&[u32], &[u32])> {
        let base_pos = self.total_seen_tokens - self.stored_tokens;
        let rel_idx = key_pos.checked_sub(base_pos).ok_or_else(|| {
            arg_err(format!(
                "SWA key_pos {key_pos} evicted below window base {base_pos}"
            ))
        })?;
        let off = rel_idx * self.words_per_token + kvh * self.words_per_head;
        let kw = self
            .k_kv4_words
            .get(off..off + self.words_per_head)
            .ok_or_else(|| shape_err("SWA k_kv4_words OOB".to_owned()))?;
        let vw = self
            .v_kv4_words
            .get(off..off + self.words_per_head)
            .ok_or_else(|| shape_err("SWA v_kv4_words OOB".to_owned()))?;
        Ok((kw, vw))
    }

    fn attend(&self, query: &LoopedAttentionQuery<'_>, out: &mut [f32]) -> Result<()> {
        validate_query_geometry(query, self.kv_heads, self.head_dim, out.len())?;
        if self.total_seen_tokens == ZERO_USIZE
            || query.max_key_pos_inclusive >= self.total_seen_tokens
        {
            return Err(arg_err(format!(
                "SWA layer {} has {} tokens, cannot attend up to {}",
                self.logical_layer, self.total_seen_tokens, query.max_key_pos_inclusive
            )));
        }
        let end_exclusive = query.max_key_pos_inclusive + ONE_USIZE;
        let base_pos = self.total_seen_tokens - self.stored_tokens;
        let start_pos = end_exclusive.saturating_sub(self.window_size).max(base_pos);
        let ctx = WhtKv4AttendContext {
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            wht_block: self.wht_block,
            dc_mean: None,
            key_range: start_pos..end_exclusive,
        };
        attend_wht_kv4_range(
            query,
            ctx,
            |key_pos, kvh| self.token_words(key_pos, kvh),
            out,
        )
    }
}

#[derive(Debug)]
struct GlobalWhtKvLayer {
    index: SparseKvPageIndex,
    wht_block: usize,
    words_per_head: usize,
    words_per_token: usize,
    open_k_kv4_words: Vec<u32>,
    open_v_kv4_words: Vec<u32>,
}

impl GlobalWhtKvLayer {
    fn new(
        logical_layer: u32,
        policy: SparseKvPolicy,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let index =
            SparseKvPageIndex::new_gqa(logical_layer, policy, kv_heads, head_dim, None, None)?;
        let wht_block = select_wht_block_size(head_dim)
            .ok_or_else(|| shape_err(format!("head_dim {head_dim} has no valid WHT block size")))?;
        let words_per_head = wht_kv4_words_for_elements(head_dim);
        let words_per_token = checked_mul(kv_heads, words_per_head, "global words_per_token")?;
        Ok(Self {
            index,
            wht_block,
            words_per_head,
            words_per_token,
            open_k_kv4_words: Vec::new(),
            open_v_kv4_words: Vec::new(),
        })
    }

    fn append_token(&mut self, k_f32: &[f32], v_f32: &[f32]) -> Result<()> {
        if self.index.append_gqa_token(k_f32, v_f32)?.is_some() {
            self.open_k_kv4_words.clear();
            self.open_v_kv4_words.clear();
            return Ok(());
        }
        let kv_heads = self.index.num_kv_groups();
        let head_dim = self.index.head_dim();
        let mut kp = vec![ZERO_U32; self.words_per_head];
        let mut vp = vec![ZERO_U32; self.words_per_head];
        for kvh in ZERO_USIZE..kv_heads {
            let mu = match self.index.dc_mean() {
                Some(dc) => Some(
                    dc.head_slice(kvh, head_dim)
                        .map_err(|err| Error::Quant(err.to_string()))?,
                ),
                None => None,
            };
            pack_wht_kv4_row(
                head_slice(k_f32, kvh, head_dim, "global k")?,
                mu,
                self.wht_block,
                &mut kp,
            )
            .map_err(|err| Error::Quant(err.to_string()))?;
            pack_wht_kv4_row(
                head_slice(v_f32, kvh, head_dim, "global v")?,
                None,
                self.wht_block,
                &mut vp,
            )
            .map_err(|err| Error::Quant(err.to_string()))?;
            self.open_k_kv4_words.extend_from_slice(&kp);
            self.open_v_kv4_words.extend_from_slice(&vp);
        }
        Ok(())
    }

    fn seal_open(&mut self) -> Result<()> {
        if let Some(page_idx) = self.index.seal_partial_page()? {
            tracing::trace!(
                layer = self.index.layer_idx(),
                page_idx,
                "sealed trailing open WHT-KV4 page"
            );
        }
        self.open_k_kv4_words.clear();
        self.open_v_kv4_words.clear();
        Ok(())
    }

    fn attend(&self, query: &LoopedAttentionQuery<'_>, out: &mut [f32]) -> Result<()> {
        let kv_heads = self.index.num_kv_groups();
        let head_dim = self.index.head_dim();
        validate_query_geometry(query, kv_heads, head_dim, out.len())?;
        let total_tokens = self.index.total_tokens();
        if total_tokens == ZERO_USIZE || query.max_key_pos_inclusive >= total_tokens {
            return Err(arg_err(format!(
                "global logical layer {} has {total_tokens} tokens, cannot attend up to {}",
                self.index.layer_idx(),
                query.max_key_pos_inclusive
            )));
        }
        let mut materialized = Vec::with_capacity(self.index.sealed_pages().len());
        let mut sealed_total = ZERO_USIZE;
        for sp in self.index.sealed_pages() {
            let page = self.index.materialize_sealed_page(sp)?;
            sealed_total += sp.token_count;
            materialized.push((sp.start_token, sp.token_count, page));
        }
        let ctx = WhtKv4AttendContext {
            kv_heads,
            head_dim,
            wht_block: self.wht_block,
            dc_mean: self.index.dc_mean().map(WhtKeyDcMean::as_slice),
            key_range: ZERO_USIZE..(query.max_key_pos_inclusive + ONE_USIZE),
        };
        attend_wht_kv4_range(
            query,
            ctx,
            |key_pos, kvh| {
                let (k_src, v_src, local_t) = if key_pos < sealed_total {
                    let pos =
                        materialized.partition_point(|&(start, len, _)| start + len <= key_pos);
                    let (start, _, page) = materialized
                        .get(pos)
                        .ok_or_else(|| shape_err("sealed page lookup OOB".to_owned()))?;
                    (
                        page.k_kv4_words.as_slice(),
                        page.v_kv4_words.as_slice(),
                        key_pos - *start,
                    )
                } else {
                    (
                        self.open_k_kv4_words.as_slice(),
                        self.open_v_kv4_words.as_slice(),
                        key_pos - sealed_total,
                    )
                };
                let off = local_t * self.words_per_token + kvh * self.words_per_head;
                let kw = k_src
                    .get(off..off + self.words_per_head)
                    .ok_or_else(|| shape_err("k_kv4_words OOB".to_owned()))?;
                let vw = v_src
                    .get(off..off + self.words_per_head)
                    .ok_or_else(|| shape_err("v_kv4_words OOB".to_owned()))?;
                Ok((kw, vw))
            },
            out,
        )
    }
}

#[derive(Debug, Clone, Copy)]
enum LogicalSlot {
    Global(usize),
    Swa(usize),
}

/// Native `WHT-KV4` KV bank covering every unrolled logical layer (`global NoPE` + `local SWA`).
#[derive(Debug)]
pub struct LoopedWhtKvBank {
    policy: SparseKvPolicy,
    swa_window: usize,
    logical_map: Vec<LogicalSlot>,
    global_layers: Vec<GlobalWhtKvLayer>,
    swa_layers: Vec<SwaWhtKv4Ring>,
}

impl LoopedWhtKvBank {
    /// Allocates a native `WHT-KV4` KV bank across all `config.logical_layer_count()` logical layers.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid `policy` or incompatible `head_dim`.
    pub fn from_config(config: &InklingLoopConfig, policy: SparseKvPolicy) -> Result<Self> {
        policy.validate()?;
        let count = config.logical_layer_count();
        let mut logical_map = Vec::with_capacity(count);
        let mut global_layers = Vec::new();
        let mut swa_layers = Vec::new();
        for logical_idx in ZERO_USIZE..count {
            let is_local = config
                .is_logical_layer_local(logical_idx)
                .map_err(|err| Error::Config(err.to_string()))?;
            let layer_u32 = u32_of(logical_idx, "logical_layer")?;
            if is_local {
                let win = config.sliding_window_size.ok_or_else(|| {
                    Error::Config("local layer missing sliding_window_size".to_owned())
                })?;
                logical_map.push(LogicalSlot::Swa(swa_layers.len()));
                swa_layers.push(SwaWhtKv4Ring::new(
                    layer_u32,
                    config.swa_num_key_value_heads,
                    config.swa_head_dim,
                    win,
                )?);
            } else {
                logical_map.push(LogicalSlot::Global(global_layers.len()));
                global_layers.push(GlobalWhtKvLayer::new(
                    layer_u32,
                    policy,
                    config.num_key_value_heads,
                    config.head_dim,
                )?);
            }
        }
        let swa_window = match config.sliding_window_size {
            Some(win) if !swa_layers.is_empty() => win,
            _ => ZERO_USIZE,
        };
        Ok(Self {
            policy,
            swa_window,
            logical_map,
            global_layers,
            swa_layers,
        })
    }

    /// Total unrolled logical layers in this bank.
    #[must_use]
    pub const fn logical_layer_count(&self) -> usize {
        self.logical_map.len()
    }

    /// Number of global `NoPE` logical layers.
    #[must_use]
    pub const fn global_layer_count(&self) -> usize {
        self.global_layers.len()
    }

    /// Number of local `SWA` logical layers.
    #[must_use]
    pub const fn swa_layer_count(&self) -> usize {
        self.swa_layers.len()
    }

    /// Active sparse paging policy.
    #[must_use]
    pub const fn policy(&self) -> SparseKvPolicy {
        self.policy
    }

    /// Sliding window span (`0` when pure global `NoPE`).
    #[must_use]
    pub const fn swa_window(&self) -> usize {
        self.swa_window
    }

    /// Total tokens visible in global layer `0` (returns `0` if empty).
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        match self.global_layers.first() {
            Some(g) => g.index.total_tokens(),
            None => match self.swa_layers.first() {
                Some(s) => s.total_seen_tokens(),
                None => ZERO_USIZE,
            },
        }
    }

    /// Borrows the [`SparseKvPageIndex`] for `logical_layer` if it is a global `NoPE` layer.
    #[must_use]
    pub fn global_sparse_index(&self, logical_layer: usize) -> Option<&SparseKvPageIndex> {
        let LogicalSlot::Global(idx) = *self.logical_map.get(logical_layer)? else {
            return None;
        };
        self.global_layers.get(idx).map(|g| &g.index)
    }

    /// Borrows the [`SwaWhtKv4Ring`] for `logical_layer` if it is a local `SWA` layer.
    #[must_use]
    pub fn swa_ring(&self, logical_layer: usize) -> Option<&SwaWhtKv4Ring> {
        let LogicalSlot::Swa(idx) = *self.logical_map.get(logical_layer)? else {
            return None;
        };
        self.swa_layers.get(idx)
    }

    /// Appends one `(k_f32, v_f32)` token into `logical_layer`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid `logical_layer`, shape mismatch, or packing error.
    pub fn append_token(
        &mut self,
        logical_layer: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<()> {
        let slot = *self.logical_map.get(logical_layer).ok_or_else(|| {
            arg_err(format!(
                "logical layer {logical_layer} out of bounds (len={})",
                self.logical_map.len()
            ))
        })?;
        match slot {
            LogicalSlot::Global(idx) => self
                .global_layers
                .get_mut(idx)
                .ok_or_else(|| shape_err("global layer slot OOB".to_owned()))?
                .append_token(k_f32, v_f32),
            LogicalSlot::Swa(idx) => self
                .swa_layers
                .get_mut(idx)
                .ok_or_else(|| shape_err("swa layer slot OOB".to_owned()))?
                .append_token(k_f32, v_f32),
        }
    }

    /// Seals any trailing unsealed open pages across all global `NoPE` logical layers.
    ///
    /// # Errors
    /// Returns [`Error`] if sealing any page fails.
    pub fn seal_all_open_pages(&mut self) -> Result<()> {
        for layer in &mut self.global_layers {
            layer.seal_open()?;
        }
        Ok(())
    }

    /// Clears all global and SWA logical layers back to zero tokens.
    ///
    /// # Errors
    /// Returns [`Error`] if re-creating an empty [`SparseKvPageIndex`] fails.
    pub fn reset(&mut self) -> Result<()> {
        for layer in &mut self.global_layers {
            layer.index = SparseKvPageIndex::new_gqa(
                layer.index.layer_idx(),
                self.policy,
                layer.index.num_kv_groups(),
                layer.index.head_dim(),
                None,
                None,
            )?;
            layer.open_k_kv4_words.clear();
            layer.open_v_kv4_words.clear();
        }
        for swa in &mut self.swa_layers {
            swa.reset();
        }
        Ok(())
    }

    /// Runs zero-`RoPE` `WHT-KV4` attention with dynamic relative bias and `log(pos)` scaling.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid layer, position, or slice mismatch.
    pub fn attend(&self, query: &LoopedAttentionQuery<'_>, out: &mut [f32]) -> Result<()> {
        let slot = *self.logical_map.get(query.logical_layer).ok_or_else(|| {
            arg_err(format!(
                "logical layer {} out of bounds (len={})",
                query.logical_layer,
                self.logical_map.len()
            ))
        })?;
        match slot {
            LogicalSlot::Global(idx) => self
                .global_layers
                .get(idx)
                .ok_or_else(|| shape_err("global slot OOB".to_owned()))?
                .attend(query, out),
            LogicalSlot::Swa(idx) => self
                .swa_layers
                .get(idx)
                .ok_or_else(|| shape_err("swa slot OOB".to_owned()))?
                .attend(query, out),
        }
    }
}

/// Strongly-typed KV cache backend for [`super::LoopedCoreState`].
#[derive(Debug)]
pub enum LoopedKvBank {
    /// Exact `f32` KV storage across all unrolled logical layers.
    F32(LoopedF32KvBank),
    /// Native `WHT-KV4` paged global `NoPE` + trailing `SWA` storage (`FLMIKV1` compatible).
    WhtKv4(LoopedWhtKvBank),
}

impl LoopedKvBank {
    /// Total unrolled logical layers managed by this KV bank.
    #[must_use]
    pub const fn logical_layer_count(&self) -> usize {
        match self {
            Self::F32(bank) => bank.logical_layer_count(),
            Self::WhtKv4(bank) => bank.logical_layer_count(),
        }
    }

    /// Appends one `(k_f32, v_f32)` token into `logical_layer`.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch or packing failure.
    pub fn append_token(
        &mut self,
        logical_layer: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<()> {
        match self {
            Self::F32(bank) => bank.layer_mut(logical_layer)?.append_token(k_f32, v_f32),
            Self::WhtKv4(bank) => bank.append_token(logical_layer, k_f32, v_f32),
        }
    }

    /// Attends over `query.logical_layer`, writing `[q_heads * head_dim]` into `out`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid position or shape mismatch.
    pub fn attend(&self, query: &LoopedAttentionQuery<'_>, out: &mut [f32]) -> Result<()> {
        match self {
            Self::F32(bank) => bank.layer(query.logical_layer)?.attend(query, out),
            Self::WhtKv4(bank) => bank.attend(query, out),
        }
    }

    /// Clears all stored KV tokens across every logical layer.
    ///
    /// # Errors
    /// Returns [`Error`] if resetting `WHT-KV4` page indices fails.
    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::F32(bank) => {
                bank.reset();
                Ok(())
            }
            Self::WhtKv4(bank) => bank.reset(),
        }
    }
}

/// Provenance and BOS-sink stripping parameters for [`export_looped_kv_to_cartridge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CartridgeExportMetadata {
    /// 32-byte model architecture and weight fingerprint.
    pub model_fingerprint: [u8; FINGERPRINT_BYTES],
    /// 32-byte tokenizer fingerprint.
    pub tokenizer_fingerprint: [u8; FINGERPRINT_BYTES],
    /// 32-byte content digest.
    pub content_hash: [u8; FINGERPRINT_BYTES],
    /// Leading throwaway BOS-sink tokens to strip verbatim (`0` or `BOS_SINK_STRIP_TOKENS = 8`).
    pub bos_strip_tokens: usize,
}

/// Receipt returned by [`mount_cartridge_into_looped_kv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopedCartridgeMountReceipt {
    /// Underlying global `NoPE` mount receipt from [`FlmKvCartridge::mount_into_sparse_indices`].
    pub global_receipt: CartridgeMountReceipt,
    /// Trailing `SWA` logical layers mounted verbatim.
    pub mounted_swa_layers: usize,
    /// Total unrolled logical layers in the destination [`LoopedWhtKvBank`].
    pub logical_layer_count: usize,
}

/// Exports all unrolled logical layers of `bank` into a [`FlmKvCartridge`] with BOS-sink stripping
/// and **zero double quantization**.
///
/// # Errors
/// Returns [`Error`] if `spec` fails [`check_cartridge_eligibility`], layers disagree on token
/// count, `total_tokens <= meta.bos_strip_tokens`, or packing bounds fail.
pub fn export_looped_kv_to_cartridge(
    spec: &ModelSpec,
    bank: &mut LoopedWhtKvBank,
    meta: CartridgeExportMetadata,
) -> Result<FlmKvCartridge> {
    let layout = check_cartridge_eligibility(spec).map_err(|err| Error::Config(err.to_string()))?;
    if layout.global_layer_indices.len() != bank.global_layers.len()
        || layout.swa_layer_indices.len() != bank.swa_layers.len()
    {
        return Err(shape_err(
            "ModelSpec layout mismatches LoopedWhtKvBank partition".to_owned(),
        ));
    }
    bank.seal_all_open_pages()?;
    let raw_total = bank.total_tokens();
    if raw_total <= meta.bos_strip_tokens {
        return Err(arg_err(format!(
            "cannot export cartridge: total_tokens ({raw_total}) must exceed bos_strip_tokens ({})",
            meta.bos_strip_tokens
        )));
    }
    for g in &bank.global_layers {
        if g.index.total_tokens() != raw_total {
            return Err(shape_err(format!(
                "global logical layer {} token_count {} != {raw_total}",
                g.index.layer_idx(),
                g.index.total_tokens()
            )));
        }
    }
    for s in &bank.swa_layers {
        if s.total_seen_tokens() != raw_total {
            return Err(shape_err(format!(
                "SWA logical layer {} token_count {} != {raw_total}",
                s.logical_layer(),
                s.total_seen_tokens()
            )));
        }
    }
    let kept_tokens = raw_total - meta.bos_strip_tokens;
    let page_tokens = bank.policy.effective_page_tokens(kept_tokens);
    let mut global_layers = Vec::with_capacity(bank.global_layers.len());
    for g in &bank.global_layers {
        global_layers.push(export_global_layer_verbatim(
            &g.index,
            meta.bos_strip_tokens,
            page_tokens,
        )?);
    }
    let mut swa_layers = Vec::with_capacity(bank.swa_layers.len());
    for s in &bank.swa_layers {
        swa_layers.push(s.to_cartridge_swa_layer(meta.bos_strip_tokens)?);
    }
    Ok(FlmKvCartridge {
        model_fingerprint: meta.model_fingerprint,
        tokenizer_fingerprint: meta.tokenizer_fingerprint,
        content_hash: meta.content_hash,
        total_tokens: u32_of(kept_tokens, "kept_tokens")?,
        page_tokens: u32_of(page_tokens, "page_tokens")?,
        swa_window: u32_of(layout.max_swa_window, "swa_window")?,
        bos_stripped_tokens: u32_of(meta.bos_strip_tokens, "bos_strip_tokens")?,
        global_layers,
        swa_layers,
    })
}

/// Atomically verifies `spec`, fingerprints, and layer geometry, then mounts `cartridge` verbatim
/// into `bank` with **zero double quantization** across all unrolled logical passes.
///
/// # Errors
/// Returns [`Error`] without mutating `bank` if eligibility, fingerprint, or geometry checks fail.
pub fn mount_cartridge_into_looped_kv(
    spec: &ModelSpec,
    cartridge: &FlmKvCartridge,
    expected_model_fingerprint: &[u8; FINGERPRINT_BYTES],
    expected_tokenizer_fingerprint: &[u8; FINGERPRINT_BYTES],
    bank: &mut LoopedWhtKvBank,
) -> Result<LoopedCartridgeMountReceipt> {
    let layout = check_cartridge_eligibility(spec).map_err(|err| Error::Config(err.to_string()))?;
    if layout.global_layer_indices.len() != bank.global_layers.len()
        || layout.swa_layer_indices.len() != bank.swa_layers.len()
        || cartridge.global_layers.len() != bank.global_layers.len()
        || cartridge.swa_layers.len() != bank.swa_layers.len()
    {
        return Err(shape_err(
            "cartridge or ModelSpec layer count mismatches destination LoopedWhtKvBank".to_owned(),
        ));
    }
    let total_tokens = usize_of(cartridge.total_tokens, "cartridge total_tokens")?;
    let swa_positions =
        validate_swa_mount_targets(&cartridge.swa_layers, &bank.swa_layers, total_tokens)?;
    let mut target_indices = Vec::with_capacity(bank.global_layers.len());
    for g in &bank.global_layers {
        if g.index.total_tokens() != ZERO_USIZE {
            return Err(arg_err(format!(
                "destination global logical layer {} must be empty before mounting",
                g.index.layer_idx()
            )));
        }
        target_indices.push(SparseKvPageIndex::new_gqa(
            g.index.layer_idx(),
            bank.policy,
            g.index.num_kv_groups(),
            g.index.head_dim(),
            None,
            None,
        )?);
    }
    let global_receipt = cartridge.mount_into_sparse_indices(
        expected_model_fingerprint,
        expected_tokenizer_fingerprint,
        &mut target_indices,
    )?;
    for (dst_layer, mounted_idx) in bank.global_layers.iter_mut().zip(target_indices) {
        dst_layer.index = mounted_idx;
        dst_layer.open_k_kv4_words.clear();
        dst_layer.open_v_kv4_words.clear();
    }
    for (swa_src, pos) in cartridge.swa_layers.iter().zip(swa_positions) {
        bank.swa_layers
            .get_mut(pos)
            .ok_or_else(|| shape_err("swa pos OOB".to_owned()))?
            .apply_mount(swa_src, total_tokens)?;
    }
    Ok(LoopedCartridgeMountReceipt {
        global_receipt,
        mounted_swa_layers: cartridge.swa_layers.len(),
        logical_layer_count: bank.logical_layer_count(),
    })
}

fn validate_swa_mount_targets(
    src_layers: &[CartridgeSwaLayer],
    dst_layers: &[SwaWhtKv4Ring],
    total_tokens: usize,
) -> Result<Vec<usize>> {
    let mut positions = Vec::with_capacity(src_layers.len());
    let mut seen = BTreeSet::new();
    for swa_src in src_layers {
        if !seen.insert(swa_src.layer_idx) {
            return Err(Error::Header(format!(
                "duplicate SWA layer {} in cartridge",
                swa_src.layer_idx
            )));
        }
        let pos = dst_layers
            .iter()
            .position(|dst| dst.logical_layer() == swa_src.layer_idx)
            .ok_or_else(|| {
                Error::Config(format!(
                    "missing destination SWA ring for logical layer {}",
                    swa_src.layer_idx
                ))
            })?;
        dst_layers
            .get(pos)
            .ok_or_else(|| shape_err("swa pos OOB".to_owned()))?
            .validate_mount(swa_src, total_tokens)?;
        positions.push(pos);
    }
    Ok(positions)
}

fn export_global_layer_verbatim(
    index: &SparseKvPageIndex,
    bos_strip_tokens: usize,
    page_tokens: usize,
) -> Result<CartridgeGlobalLayer> {
    if bos_strip_tokens == ZERO_USIZE {
        return CartridgeGlobalLayer::from_sparse_index(index);
    }
    let full = CartridgeGlobalLayer::from_sparse_index(index)?;
    let mut dropped = ZERO_USIZE;
    for (page_pos, page) in full.pages.iter().enumerate() {
        dropped += usize_of(page.token_count, "page token_count")?;
        if dropped == bos_strip_tokens {
            let kept_slice = full
                .pages
                .get(page_pos + ONE_USIZE..)
                .ok_or_else(|| shape_err("aligned start page OOB".to_owned()))?;
            let mut pages = Vec::with_capacity(kept_slice.len());
            for (new_idx, kept_page) in kept_slice.iter().enumerate() {
                let mut cloned = kept_page.clone();
                cloned.page_idx = u32_of(new_idx, "renumbered page_idx")?;
                pages.push(cloned);
            }
            return Ok(CartridgeGlobalLayer {
                layer_idx: full.layer_idx,
                num_kv_groups: full.num_kv_groups,
                head_dim: full.head_dim,
                qk_rope_dim: full.qk_rope_dim,
                dc_mean: full.dc_mean,
                pages,
            });
        }
        if dropped > bos_strip_tokens {
            break;
        }
    }
    repage_stripped_global_layer(full, bos_strip_tokens, page_tokens)
}

fn repage_stripped_global_layer(
    full: CartridgeGlobalLayer,
    bos_strip_tokens: usize,
    page_tokens: usize,
) -> Result<CartridgeGlobalLayer> {
    let groups = usize_of(full.num_kv_groups, "groups")?;
    let dim = usize_of(full.head_dim, "head_dim")?;
    let kw_tok = checked_mul(groups, wht_kv4_words_for_elements(dim), "kw_tok")?;
    let sk_group = wht_sketch_2bit_words_for_elements(dim);
    let mut flat_k = Vec::new();
    let mut flat_v = Vec::new();
    let mut group_sketches = vec![Vec::new(); groups];
    for page in &full.pages {
        let tc = usize_of(page.token_count, "page tc")?;
        flat_k.extend_from_slice(&page.k_kv4_words);
        flat_v.extend_from_slice(&page.v_kv4_words);
        let group_stride = checked_mul(tc, sk_group, "group_stride")?;
        for (g_idx, dst) in group_sketches.iter_mut().enumerate() {
            let s = checked_mul(g_idx, group_stride, "sk start")?;
            let slice = page
                .sketches_group_major
                .get(s..s + group_stride)
                .ok_or_else(|| shape_err("sketch group slice OOB".to_owned()))?;
            dst.extend_from_slice(slice);
        }
    }
    let stripped_k = strip_bos_sink_rows(&flat_k, kw_tok, bos_strip_tokens)?;
    let stripped_v = strip_bos_sink_rows(&flat_v, kw_tok, bos_strip_tokens)?;
    let mut stripped_groups = Vec::with_capacity(groups);
    for g_buf in &group_sketches {
        stripped_groups.push(strip_bos_sink_rows(g_buf, sk_group, bos_strip_tokens)?);
    }
    let kept_tokens = stripped_k.len().div_euclid(kw_tok);
    let mut pages = Vec::new();
    let mut cursor = ZERO_USIZE;
    while cursor < kept_tokens {
        let chunk = (kept_tokens - cursor).min(page_tokens);
        let k_slice = stripped_k
            .get(cursor * kw_tok..(cursor + chunk) * kw_tok)
            .ok_or_else(|| shape_err("stripped k chunk OOB".to_owned()))?;
        let v_slice = stripped_v
            .get(cursor * kw_tok..(cursor + chunk) * kw_tok)
            .ok_or_else(|| shape_err("stripped v chunk OOB".to_owned()))?;
        let mut sk_page = Vec::with_capacity(groups * chunk * sk_group);
        for g_stripped in &stripped_groups {
            let gs = g_stripped
                .get(cursor * sk_group..(cursor + chunk) * sk_group)
                .ok_or_else(|| shape_err("stripped sk chunk OOB".to_owned()))?;
            sk_page.extend_from_slice(gs);
        }
        pages.push(CartridgeGlobalPage {
            page_idx: u32_of(pages.len(), "page_idx")?,
            token_count: u32_of(chunk, "chunk")?,
            k_kv4_words: k_slice.to_vec(),
            v_kv4_words: v_slice.to_vec(),
            sketches_group_major: sk_page,
            centroids: None,
        });
        cursor += chunk;
    }
    Ok(CartridgeGlobalLayer {
        layer_idx: full.layer_idx,
        num_kv_groups: full.num_kv_groups,
        head_dim: full.head_dim,
        qk_rope_dim: full.qk_rope_dim,
        dc_mean: full.dc_mean,
        pages,
    })
}

struct WhtKv4AttendContext<'a> {
    kv_heads: usize,
    head_dim: usize,
    wht_block: usize,
    dc_mean: Option<&'a [f32]>,
    key_range: core::ops::Range<usize>,
}

fn attend_wht_kv4_range<'a, F>(
    query: &LoopedAttentionQuery<'_>,
    ctx: WhtKv4AttendContext<'_>,
    fetch_words: F,
    out: &mut [f32],
) -> Result<()>
where
    F: Fn(usize, usize) -> Result<(&'a [u32], &'a [u32])>,
{
    let WhtKv4AttendContext {
        kv_heads,
        head_dim,
        wht_block,
        dc_mean,
        key_range,
    } = ctx;
    let attn_scale = compute_effective_attn_scale(
        head_dim,
        query.query_pos,
        query.log_scaling_n_floor,
        query.log_scaling_alpha,
    )?;
    let group_size = query.q_heads.div_euclid(kv_heads);
    let mut logits = Vec::with_capacity(key_range.end.saturating_sub(key_range.start));
    let mut q_rot = vec![ZERO_F32; head_dim];
    let mut acc_rot = vec![ZERO_F32; head_dim];

    for qh in ZERO_USIZE..query.q_heads {
        let kvh = qh.div_euclid(group_size);
        let q_head = head_slice(query.q, qh, head_dim, "q")?;
        q_rot.copy_from_slice(q_head);
        wht_rotate_row_inplace(&mut q_rot, wht_block)
            .map_err(|err| Error::Quant(err.to_string()))?;
        let dc_bias = match dc_mean {
            Some(mu) => fold_dc_mean_query_bias(q_head, head_slice(mu, kvh, head_dim, "dc_mean")?),
            None => ZERO_F32,
        };
        logits.clear();
        let mut max_logit = sink_for_head(query.sink_logits, qh)?;
        for key_pos in key_range.clone() {
            let (k_words, _) = fetch_words(key_pos, kvh)?;
            let dot = dot_wht_kv4_prerotated(&q_rot, k_words) + dc_bias;
            let rel =
                query
                    .rel_bias
                    .bias_for_positions(query.rel_q, qh, query.query_pos, key_pos)?;
            let score = dot * attn_scale + rel;
            if score > max_logit {
                max_logit = score;
            }
            logits.push(score);
        }
        let inv_denom = normalize_softmax_logits(&mut logits, query.sink_logits, qh, max_logit)?;
        acc_rot.fill(ZERO_F32);
        for (offset, &unnorm) in logits.iter().enumerate() {
            let (_, v_words) = fetch_words(key_range.start + offset, kvh)?;
            axpy_wht_kv4_rotated(unnorm * inv_denom, v_words, &mut acc_rot);
        }
        wht_unrotate_row_inplace(&mut acc_rot, wht_block)
            .map_err(|err| Error::Quant(err.to_string()))?;
        head_slice_mut(out, qh, head_dim, "attn_out")?.copy_from_slice(&acc_rot);
    }
    Ok(())
}

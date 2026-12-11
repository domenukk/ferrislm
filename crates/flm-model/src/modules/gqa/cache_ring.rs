//! Ring-window attention, prefix-window snapshots, speculative ring-slack rollback,
//! device buffer management, and context-window shifting for [`GqaKvCache`].

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::tensor::GpuTensor;
use gpu_compute::{Binding, ComputeDevice, DeviceAlloc, TypedBuffer};

use super::cache::{
    GQA_PAGE_TOKENS, GqaKvCache, GqaKvPrecision, KeyRope, KvLayout, PrefixWindowMeta,
    RingSlackSnapshot, pack_kv_slice_words, unpack_kv_slice_words,
};

impl GqaKvCache {
    /// Return the configured number of key/value heads (`0` for shared-KV follower layers).
    #[must_use]
    pub const fn num_kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Returns `true` if a device-resident KV cache buffer or tensor is currently allocated.
    #[must_use]
    pub const fn has_device_allocation(&self) -> bool {
        self.device_buffer.is_some() || self.device_tensor.is_some()
    }

    /// Execute CPU single-token decode attention over this cache's chronological active window (`0 ULP` ring-vs-linear parity).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions overflow or `gqa_decode_cpu` fails.
    pub fn decode_attend_cpu(
        &self,
        q: &[f32],
        num_heads: usize,
        scale: f32,
        softcap: f32,
        sliding_window: usize,
        attn_out: &mut [f32],
    ) -> flm_common::Result<()> {
        let (k_f32, v_f32) = self.active_window_kv_f32();
        let active_seq_len = k_f32
            .len()
            .div_euclid((self.kv_heads * self.raw_head_dim()).max(1));
        let to_u32 = |v: usize, name: &str| {
            u32::try_from(v).map_err(|e| flm_common::Error::Config(format!("{name} overflow: {e}")))
        };
        let params = flm_ops::kernels::attention_gqa::GqaParams {
            seq_len: to_u32(active_seq_len, "seq_len")?,
            num_heads: to_u32(num_heads, "num_heads")?,
            num_kv_heads: to_u32(self.kv_heads, "num_kv_heads")?,
            head_dim: to_u32(self.raw_head_dim(), "head_dim")?,
            scale,
            softcap,
            sliding_window: to_u32(sliding_window, "sliding_window")?,
        };
        flm_ops::kernels::attention_gqa::gqa_decode_cpu(q, &k_f32, &v_f32, &params, attn_out)
    }

    /// Capture [`PrefixWindowMeta`] storing `(window_start, entries[0..min(len, W)])` for prefix caching (`docs/design/llama_cpp_parity.md` §4.1).
    #[must_use]
    pub fn capture_prefix_window_meta(&self) -> PrefixWindowMeta {
        let (active_tokens, k_entries, v_entries) = self.active_window_packed_words();
        let window = match self.effective_layout(self.max_seq_len) {
            KvLayout::Ring { window, .. } => window,
            KvLayout::Linear { .. } => 0,
        };
        PrefixWindowMeta {
            window_start: self.len.saturating_sub(active_tokens),
            logical_len: self.len,
            window,
            k_entries,
            v_entries,
        }
    }

    /// Restore this cache from a [`PrefixWindowMeta`] snapshot (`docs/design/llama_cpp_parity.md` §4.1).
    pub fn restore_from_prefix_window_meta(&mut self, meta: &PrefixWindowMeta) {
        let words_per_tok = self.words_for_tokens(1);
        if words_per_tok == 0 {
            self.len = meta.logical_len;
            return;
        }
        let entry_tokens = meta.k_entries.len().div_euclid(words_per_tok);
        if let KvLayout::Ring { window, .. } = self.effective_layout(self.max_seq_len)
            && window > 0
        {
            let cap = self.physical_capacity(self.max_seq_len).max(1);
            let alloc_tokens = meta.logical_len.min(cap);
            self.k.resize(alloc_tokens * words_per_tok, 0.0);
            self.v.resize(alloc_tokens * words_per_tok, 0.0);
            for i in 0..entry_tokens {
                let slot = (meta.window_start + i) % cap;
                let dst = slot * words_per_tok..(slot + 1) * words_per_tok;
                let src = i * words_per_tok..(i + 1) * words_per_tok;
                if let (Some(ks), Some(vs), Some(kd), Some(vd)) = (
                    meta.k_entries.get(src.clone()),
                    meta.v_entries.get(src),
                    self.k.get_mut(dst.clone()),
                    self.v.get_mut(dst),
                ) {
                    kd.copy_from_slice(ks);
                    vd.copy_from_slice(vs);
                }
            }
            self.len = meta.logical_len;
            return;
        }
        self.k.clone_from(&meta.k_entries);
        self.v.clone_from(&meta.v_entries);
        self.prefix_k_pages.clear();
        self.prefix_v_pages.clear();
        self.tail_k = Arc::new(Vec::new());
        self.tail_v = Arc::new(Vec::new());
        self.len = meta.logical_len;
        self.sync_sealed_pages_from_flat();
    }

    /// Snapshot the ring slots that may be overwritten by up to `draft_budget` speculative draft tokens (`docs/design/llama_cpp_parity.md` §4.1).
    #[must_use]
    pub fn snapshot_ring_slack(&self, draft_budget: usize) -> RingSlackSnapshot {
        let words_per_tok = self.words_for_tokens(1);
        if let KvLayout::Ring { window, .. } = self.effective_layout(self.max_seq_len)
            && window > 0
            && words_per_tok > 0
        {
            let cap = self.physical_capacity(self.max_seq_len).max(1);
            let overwritten_slots = (0..draft_budget)
                .map(|j| {
                    let slot = (self.len + j) % cap;
                    let r = slot * words_per_tok..(slot + 1) * words_per_tok;
                    match (self.k.get(r.clone()), self.v.get(r)) {
                        (Some(ks), Some(vs)) => (slot, ks.to_vec(), vs.to_vec()),
                        _ => (slot, Vec::new(), Vec::new()),
                    }
                })
                .collect();
            return RingSlackSnapshot {
                saved_len: self.len,
                ring_capacity: cap,
                overwritten_slots,
            };
        }
        RingSlackSnapshot {
            saved_len: self.len,
            ring_capacity: 0,
            overwritten_slots: Vec::new(),
        }
    }

    /// Roll back speculative draft tokens using a [`RingSlackSnapshot`], restoring any ring slots overwritten by rejected draft tokens `j >= accepted_draft_tokens`.
    pub fn rollback_ring_slack(
        &mut self,
        snapshot: &RingSlackSnapshot,
        accepted_draft_tokens: usize,
    ) {
        let target_len = snapshot.saved_len.saturating_add(accepted_draft_tokens);
        if snapshot.ring_capacity == 0 {
            self.truncate_tokens(target_len);
            return;
        }
        let words_per_tok = self.words_for_tokens(1);
        for (slot, saved_k, saved_v) in snapshot
            .overwritten_slots
            .iter()
            .skip(accepted_draft_tokens)
            .rev()
        {
            if saved_k.is_empty() {
                let target_words = target_len.min(snapshot.ring_capacity) * words_per_tok;
                self.k.truncate(target_words);
                self.v.truncate(target_words);
            } else {
                let r = slot * words_per_tok..(slot + 1) * words_per_tok;
                if let (Some(kd), Some(vd)) = (self.k.get_mut(r.clone()), self.v.get_mut(r)) {
                    kd.copy_from_slice(saved_k);
                    vd.copy_from_slice(saved_v);
                }
            }
        }
        self.len = target_len;
    }

    /// Advance cache position by 1 token after a GPU forward step.
    pub const fn advance(&mut self) {
        self.len += 1;
    }

    /// Drop tokens `[len..self.len)`. No-op when `len >= self.len`.
    pub fn truncate_tokens(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        if let KvLayout::Ring { window, .. } = self.effective_layout(self.max_seq_len)
            && window > 0
        {
            if len < self.physical_capacity(self.max_seq_len).max(1) {
                let words = self.words_for_tokens(len);
                self.k.truncate(words);
                self.v.truncate(words);
            }
            self.len = len;
            return;
        }
        let words = self.words_for_tokens(len);
        if self.is_paged_only() {
            let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
            if page_words > 0 {
                let keep_pages = words.div_euclid(page_words);
                let rem_words = words % page_words;
                if keep_pages < self.prefix_k_pages.len() {
                    let popped_k = self.prefix_k_pages.get(keep_pages).cloned();
                    let popped_v = self.prefix_v_pages.get(keep_pages).cloned();
                    self.prefix_k_pages.truncate(keep_pages);
                    self.prefix_v_pages.truncate(keep_pages);
                    let tk = Arc::make_mut(&mut self.tail_k);
                    let tv = Arc::make_mut(&mut self.tail_v);
                    tk.clear();
                    tv.clear();
                    if rem_words > 0
                        && let (Some(kp), Some(vp)) = (popped_k, popped_v)
                    {
                        tk.extend_from_slice(kp.get(..rem_words).unwrap_or(&[]));
                        tv.extend_from_slice(vp.get(..rem_words).unwrap_or(&[]));
                    }
                } else {
                    Arc::make_mut(&mut self.tail_k).truncate(rem_words);
                    Arc::make_mut(&mut self.tail_v).truncate(rem_words);
                }
            }
            self.len = len;
            return;
        }
        self.k.truncate(words);
        self.v.truncate(words);
        let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
        if page_words > 0 {
            let keep_pages = words.div_euclid(page_words);
            self.prefix_k_pages.truncate(keep_pages);
            self.prefix_v_pages.truncate(keep_pages);
            let rem_start = keep_pages * page_words;
            self.tail_k = Arc::new(self.k.get(rem_start..words).unwrap_or(&[]).to_vec());
            self.tail_v = Arc::new(self.v.get(rem_start..words).unwrap_or(&[]).to_vec());
        }
        self.len = len;
    }

    /// Reset internal key and value buffers back to empty.
    pub fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
        self.prefix_k_pages.clear();
        self.prefix_v_pages.clear();
        self.tail_k = Arc::new(Vec::new());
        self.tail_v = Arc::new(Vec::new());
        self.paged_only = false;
        self.len = 0;
    }

    /// Check if the cache contains any NaN values (unpacked in `F32` mode or decoded in quantized modes).
    #[must_use]
    pub fn has_nan(&self) -> bool {
        if self.is_paged_only() {
            return self.unpack_k_f32().iter().any(|&x| x.is_nan())
                || self.unpack_v_f32().iter().any(|&x| x.is_nan());
        }
        match self.gqa_precision() {
            GqaKvPrecision::F32 => {
                self.k.iter().any(|&x| x.is_nan()) || self.v.iter().any(|&x| x.is_nan())
            }
            GqaKvPrecision::Bf16 => {
                flm_ops::kernels::bf16_pairs_have_nan(&self.k)
                    || flm_ops::kernels::bf16_pairs_have_nan(&self.v)
            }
            GqaKvPrecision::Fp8E4m3
            | GqaKvPrecision::Q8_0
            | GqaKvPrecision::Q4_0
            | GqaKvPrecision::Iq4Nl
            | GqaKvPrecision::WhtKv4 => {
                self.unpack_k_f32().iter().any(|&x| x.is_nan())
                    || self.unpack_v_f32().iter().any(|&x| x.is_nan())
            }
        }
    }

    /// Whether the rows of the last `tokens` appended tokens hold a NaN.
    ///
    /// Per-step checks use this instead of [`Self::has_nan`]: rows are written once and every
    /// earlier step already checked its own, so rescanning the whole history each token is waste.
    #[must_use]
    pub fn recent_rows_have_nan(&self, tokens: usize) -> bool {
        let stored = self.stored_tokens();
        let tokens = tokens.min(stored).min(self.len);
        if tokens == 0 {
            return false;
        }
        let ring_cap = match self.effective_layout(self.max_seq_len) {
            KvLayout::Ring { window, .. } if window > 0 => self.physical_capacity(self.max_seq_len),
            _ => 0,
        };
        let slot_ranges = if ring_cap > 0 {
            let first = (self.len - tokens) % ring_cap;
            let head = tokens.min(ring_cap - first);
            [first..first + head, 0..tokens - head]
        } else {
            [stored - tokens..stored, 0..0]
        };
        slot_ranges
            .into_iter()
            .filter(|slots| !slots.is_empty())
            .any(|slots| self.slot_rows_have_nan(slots))
    }

    fn slot_rows_have_nan(&self, slots: std::ops::Range<usize>) -> bool {
        if self.is_paged_only() {
            return self.has_nan();
        }
        let words_per_tok = self.words_for_tokens(1);
        let words = slots.start * words_per_tok..slots.end * words_per_tok;
        let (Some(k_rows), Some(v_rows)) = (self.k.get(words.clone()), self.v.get(words)) else {
            tracing::warn!(
                ?slots,
                stored = self.stored_tokens(),
                "KV slots out of range; scanning the whole cache"
            );
            return self.has_nan();
        };
        let elements = slots.len() * self.kv_heads * self.raw_head_dim();
        [k_rows, v_rows]
            .into_iter()
            .any(|rows| match self.gqa_precision() {
                GqaKvPrecision::F32 => rows.iter().any(|x| x.is_nan()),
                GqaKvPrecision::Bf16 => flm_ops::kernels::bf16_pairs_have_nan(rows),
                prec @ (GqaKvPrecision::Fp8E4m3
                | GqaKvPrecision::Q8_0
                | GqaKvPrecision::Q4_0
                | GqaKvPrecision::Iq4Nl
                | GqaKvPrecision::WhtKv4) => self
                    .unpack_channel_words(rows, prec, elements)
                    .iter()
                    .any(|x| x.is_nan()),
            })
    }

    /// Allocate a device buffer for this cache sized to the exact packed precision and [`KvLayout`] footprint (`L110.I.1`, `L137.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn allocate_device(
        &mut self,
        context: &dyn ComputeDevice,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        let phys_cap = self.physical_capacity(max_seq_len);
        let words_per_tensor = self.words_for_tokens(phys_cap);
        if words_per_tensor > 0 {
            let buf = crate::modules::ComputeResultExt::compute(
                context.storage::<f32>(words_per_tensor * 2),
            )?;
            self.device_buffer = Some(Arc::new(buf));
        }
        self.max_seq_len = phys_cap;
        if self.len > 0 && self.has_host_kv_data() {
            self.sync_to_device()?;
        }
        Ok(())
    }

    /// Minimum initial GPU KV cache capacity (`1,024` tokens on native, `4,096` on `wasm32` to avoid mid-session reallocation).
    #[cfg(not(target_arch = "wasm32"))]
    pub const KV_MIN_INIT_CAPACITY: usize = 1024;
    /// Minimum initial GPU KV cache capacity on `wasm32` (`4,096` tokens).
    #[cfg(target_arch = "wasm32")]
    pub const KV_MIN_INIT_CAPACITY: usize = 4096;
    /// Threshold up to which GPU KV cache capacity doubles geometrically (`1024 -> 2048 -> 4096 -> 8192`).
    pub const KV_GEOMETRIC_GROWTH_CAP: usize = 8192;
    /// Fixed linear growth increment above [`Self::KV_GEOMETRIC_GROWTH_CAP`] (`4,096` tokens).
    pub const KV_LINEAR_GROWTH_STEP: usize = 4096;

    /// Computes the target KV buffer capacity (`max_seq_len`) for `required_seq_len` bounded by `max_context_len`.
    #[must_use]
    pub const fn compute_kv_target_capacity(
        required_seq_len: usize,
        max_context_len: usize,
    ) -> usize {
        let limit = if max_context_len > 0 {
            max_context_len
        } else {
            1
        };
        let min_init = if Self::KV_MIN_INIT_CAPACITY < limit {
            Self::KV_MIN_INIT_CAPACITY
        } else {
            limit
        };
        let req = if required_seq_len > min_init {
            required_seq_len
        } else {
            min_init
        };
        let target = if req <= Self::KV_GEOMETRIC_GROWTH_CAP {
            req.next_power_of_two()
        } else {
            Self::KV_GEOMETRIC_GROWTH_CAP
                + (req - Self::KV_GEOMETRIC_GROWTH_CAP).div_ceil(Self::KV_LINEAR_GROWTH_STEP)
                    * Self::KV_LINEAR_GROWTH_STEP
        };
        if target < limit { target } else { limit }
    }

    /// Ensure the device KV cache buffer can hold at least `required_seq_len` tokens.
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
                "GqaKvCache required_seq_len ({required_seq_len}) exceeds max_context_len ({limit})"
            )));
        }
        if self.kv_heads == 0 || self.head_dim == 0 {
            return Ok(());
        }
        let new_max = Self::compute_kv_target_capacity(required_seq_len, limit);
        if self.device_buffer.is_some() && self.max_seq_len >= self.physical_capacity(new_max) {
            return Ok(());
        }
        let was_shadow_empty = !self.has_host_kv_data() && self.device_buffer.is_some();
        let copy_len = active_seq_len.max(self.len).min(self.max_seq_len);
        #[cfg(not(target_arch = "wasm32"))]
        if self.device_buffer.is_some() && copy_len > 0 && self.stored_tokens() < copy_len {
            self.sync_from_device(copy_len)?;
        }
        #[cfg(target_arch = "wasm32")]
        if copy_len > self.max_seq_len {
            return Err(flm_common::Error::InvalidShape(
                "copy_len > max_seq_len".to_owned(),
            ));
        }
        self.device_buffer = None;
        self.allocate_device(context, new_max)?;
        if was_shadow_empty {
            self.release_host_shadow();
        }
        Ok(())
    }

    /// Reclaims excess GPU KV buffer capacity after context compaction (`Stage 1–3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device readback or buffer reallocation fails.
    pub fn shrink_device_to_fit(
        &mut self,
        context: &dyn ComputeDevice,
        active_seq_len: usize,
        max_context_len: usize,
    ) -> flm_common::Result<bool> {
        #[cfg(target_arch = "wasm32")]
        {
            if self.k.is_empty() && active_seq_len > 0 {
                return Ok(false);
            }
        }
        if self.device_buffer.is_none() {
            return Ok(false);
        }
        let target = Self::compute_kv_target_capacity(active_seq_len, max_context_len.max(1));
        if self.max_seq_len < target.saturating_mul(2)
            && self.max_seq_len.saturating_sub(target) < Self::KV_LINEAR_GROWTH_STEP
        {
            return Ok(false);
        }
        let was_shadow_empty = !self.has_host_kv_data();
        let copy_len = active_seq_len.min(self.len).min(self.max_seq_len);
        #[cfg(not(target_arch = "wasm32"))]
        if copy_len > 0 && self.stored_tokens() < copy_len {
            self.sync_from_device(copy_len)?;
        }
        self.truncate_tokens(copy_len);
        self.device_buffer = None;
        self.allocate_device(context, target)?;
        if was_shadow_empty {
            self.release_host_shadow();
        }
        Ok(true)
    }

    /// Allocate a device tensor for this cache.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU tensor allocation fails.
    pub fn allocate_device_tensor(
        &mut self,
        context: Arc<dyn ComputeDevice>,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        let phys_cap = self.physical_capacity(max_seq_len);
        let words_per_tensor = self.words_for_tokens(phys_cap);
        if words_per_tensor > 0 {
            let shape = Shape::new(&[1, words_per_tensor * 2])?;
            self.device_tensor = Some(Arc::new(GpuTensor::alloc_f32(context, shape)?));
        }
        self.max_seq_len = phys_cap;
        Ok(())
    }

    /// Access the underlying device buffer if allocated.
    #[must_use]
    pub fn device_buffer(&self) -> Option<&TypedBuffer<f32>> {
        self.device_buffer.as_deref()
    }

    /// Synchronize host state to device memory buffers.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer writes fail.
    pub fn sync_to_device(&self) -> flm_common::Result<()> {
        if let Some(ref buf) = self.device_buffer {
            if !self.has_host_kv_data() {
                return Ok(());
            }
            let is_ring = matches!(
                self.effective_layout(self.max_seq_len),
                KvLayout::Ring { window, .. } if window > 0
            );
            let sync_tokens = if is_ring {
                self.stored_tokens().min(self.max_seq_len)
            } else if self.len > self.max_seq_len {
                return Err(flm_common::Error::InvalidShape(format!(
                    "GqaKvCache::sync_to_device len ({}) exceeds max_seq_len ({})",
                    self.len, self.max_seq_len
                )));
            } else {
                self.len
            };
            let count = self.words_for_tokens(sync_tokens);
            if count > 0 {
                let v_offset = self.words_for_tokens(self.max_seq_len);
                if self.is_paged_only() {
                    let page_words = self.words_for_tokens(GQA_PAGE_TOKENS).max(1);
                    let mut written = 0usize;
                    for (kp, vp) in self.prefix_k_pages.iter().zip(&self.prefix_v_pages) {
                        let rem = count.saturating_sub(written);
                        if rem == 0 {
                            break;
                        }
                        let take = rem.min(page_words).min(kp.len()).min(vp.len());
                        buf.write_at(written, kp.get(..take).unwrap_or(&[]))
                            .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                        buf.write_at(v_offset + written, vp.get(..take).unwrap_or(&[]))
                            .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                        written += take;
                    }
                    let tail_rem = count.saturating_sub(written);
                    if tail_rem > 0 {
                        let ks = self.tail_k.get(..tail_rem).ok_or_else(|| {
                            flm_common::Error::InvalidShape(format!(
                                "GqaKvCache paged tail_k len ({}) < {tail_rem}",
                                self.tail_k.len()
                            ))
                        })?;
                        let vs = self.tail_v.get(..tail_rem).ok_or_else(|| {
                            flm_common::Error::InvalidShape(format!(
                                "GqaKvCache paged tail_v len ({}) < {tail_rem}",
                                self.tail_v.len()
                            ))
                        })?;
                        buf.write_at(written, ks)
                            .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                        buf.write_at(v_offset + written, vs)
                            .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                    }
                    return Ok(());
                }
                let k_slice = self.k.get(..count).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "GqaKvCache host k len ({}) < {count}",
                        self.k.len()
                    ))
                })?;
                let v_slice = self.v.get(..count).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "GqaKvCache host v len ({}) < {count}",
                        self.v.len()
                    ))
                })?;
                buf.write_at(0, k_slice)
                    .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                buf.write_at(v_offset, v_slice)
                    .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
            }
        }
        Ok(())
    }

    /// Synchronize device memory buffers back to host state.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `seq_len` exceeds `max_seq_len` or buffer reads fail.
    pub fn sync_from_device(&mut self, seq_len: usize) -> flm_common::Result<()> {
        if let Some(ref buf) = self.device_buffer {
            let is_ring = matches!(
                self.effective_layout(self.max_seq_len),
                KvLayout::Ring { window, .. } if window > 0
            );
            let read_tokens = if is_ring {
                seq_len.min(self.max_seq_len)
            } else if seq_len > self.max_seq_len {
                return Err(flm_common::Error::InvalidShape(format!(
                    "GqaKvCache::sync_from_device seq_len ({seq_len}) exceeds max_seq_len ({})",
                    self.max_seq_len
                )));
            } else {
                seq_len
            };
            let count = self.words_for_tokens(read_tokens);
            if count > 0 {
                let v_offset = self.words_for_tokens(self.max_seq_len);
                if self.is_paged_only() {
                    let page_words = self.words_for_tokens(GQA_PAGE_TOKENS).max(1);
                    let keep_pages = count.div_euclid(page_words).min(self.prefix_k_pages.len());
                    self.prefix_k_pages.truncate(keep_pages);
                    self.prefix_v_pages.truncate(keep_pages);
                    let sealed_words = keep_pages * page_words;
                    let delta_words = count.saturating_sub(sealed_words);
                    let tk = Arc::make_mut(&mut self.tail_k);
                    let tv = Arc::make_mut(&mut self.tail_v);
                    tk.resize(delta_words, 0.0);
                    tv.resize(delta_words, 0.0);
                    if delta_words > 0 {
                        buf.read_into_at(sealed_words, tk)
                            .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                        buf.read_into_at(v_offset + sealed_words, tv)
                            .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                    }
                    self.seal_full_tail_pages();
                    self.len = seq_len;
                    return Ok(());
                }
                self.k.resize(count, 0.0);
                self.v.resize(count, 0.0);
                buf.read_into_at(0, &mut self.k)
                    .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                buf.read_into_at(v_offset, &mut self.v)
                    .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
                self.len = seq_len;
                self.sync_sealed_pages_from_flat();
            } else {
                self.reset();
            }
        }
        Ok(())
    }

    /// Access the device-resident cache as a generic [`Binding`].
    #[must_use]
    pub fn as_binding(&self) -> Option<&dyn Binding> {
        if let Some(ref buf) = self.device_buffer {
            Some(buf.as_ref())
        } else {
            self.device_tensor.as_deref().map(|t| -> &dyn Binding { t })
        }
    }

    /// Reset cache and zero out device memory if allocated.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing zeros to device buffer fails.
    pub fn reset_device(&mut self) -> flm_common::Result<()> {
        self.reset();
        if let Some(ref buf) = self.device_buffer {
            buf.fill(0.0)
                .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
        }
        if let Some(ref tensor) = self.device_tensor {
            let zeros = vec![0.0f32; tensor.shape.numel()?];
            if let Err(e) = tensor.write_f32(&zeros) {
                tracing::error!("Failed to zero device tensor: {e}");
            }
        }
        Ok(())
    }

    /// Check that an in-place context shift of this cache can run without touching any state.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if the host shadow is short or rotary lanes exceed `head_dim`.
    pub fn validate_context_shift(&self, rope: KeyRope<'_>) -> flm_common::Result<()> {
        let required_words = self.words_for_tokens(self.len);
        let available_words = if self.is_paged_only() {
            self.words_for_tokens(self.stored_tokens())
        } else {
            self.k.len().min(self.v.len())
        };
        if available_words < required_words {
            return Err(flm_common::Error::InvalidShape(format!(
                "GqaKvCache context shift needs {required_words} host words for {} tokens (available={available_words}); sync from device first",
                self.len
            )));
        }
        let rotary_dim = rope.rotary_dim();
        if rotary_dim > self.raw_head_dim() {
            return Err(flm_common::Error::InvalidShape(format!(
                "GqaKvCache context shift rotary_dim ({rotary_dim}) exceeds head_dim ({})",
                self.raw_head_dim()
            )));
        }
        Ok(())
    }

    /// Retain `[0..n_keep)`, discard `[n_keep..n_keep + n_discard)`, compact `[n_keep + n_discard..len)`
    /// to `[n_keep..len - n_discard)`, and re-rotate the compacted keys by `-n_discard` positions (`L110.L.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if validation, GPU buffer synchronization, or kernel dispatch fails.
    pub fn shift_context_window(
        &mut self,
        device: Option<&dyn ComputeDevice>,
        n_keep: usize,
        n_discard: usize,
        rope: KeyRope<'_>,
    ) -> flm_common::Result<()> {
        self.validate_context_shift(rope)?;
        if n_discard == 0 || self.len <= n_keep {
            return Ok(());
        }
        self.materialize_flat_kv();
        let token_words = self.words_for_tokens(1);
        if n_keep.saturating_add(n_discard) >= self.len {
            self.truncate_tokens(n_keep);
            return self.sync_to_device();
        }
        let num_shifted = self.len - (n_keep + n_discard);
        let discard_range = (n_keep * token_words)..((n_keep + n_discard) * token_words);
        self.k.drain(discard_range.clone());
        self.v.drain(discard_range);
        self.len = n_keep + num_shifted;
        self.prefix_k_pages.clear();
        self.prefix_v_pages.clear();
        self.tail_k = Arc::new(Vec::new());
        self.tail_v = Arc::new(Vec::new());
        let shift_delta = -i64::try_from(n_discard)
            .map_err(|e| flm_common::Error::InvalidShape(format!("n_discard overflow: {e}")))?;
        self.rotate_keys_in_range(device, n_keep, num_shifted, shift_delta, rope)?;
        self.sync_sealed_pages_from_flat();
        Ok(())
    }

    /// Rotate cached keys in `[start_token..start_token + num_tokens)` in place by `shift_delta`
    /// positions using `rope`, synchronizing host and device buffers (`L110.L.1`, `L145.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if parameter validation, GPU synchronization, or kernel dispatch fails.
    pub fn rotate_keys_in_range(
        &mut self,
        device: Option<&dyn ComputeDevice>,
        start_token: usize,
        num_tokens: usize,
        shift_delta: i64,
        rope: KeyRope<'_>,
    ) -> flm_common::Result<()> {
        if num_tokens == 0 || shift_delta == 0 || rope.inv_freqs.is_empty() {
            return self.sync_to_device();
        }
        self.materialize_flat_kv();
        self.prefix_k_pages.clear();
        self.prefix_v_pages.clear();
        self.tail_k = Arc::new(Vec::new());
        self.tail_v = Arc::new(Vec::new());
        let h_dim = self.raw_head_dim();
        let region = flm_ops::kernels::rope::RopeShiftRegion {
            start_token,
            num_tokens,
            num_heads: self.kv_heads,
            head_stride: h_dim,
            rope_offset: rope.layout.rotary_offset(h_dim, rope.rotary_dim()),
        };
        let params = flm_ops::kernels::rope::RopeShiftInplaceParams::new(
            region,
            rope.inv_freqs,
            rope.layout,
            shift_delta,
        )?;
        match (device, self.device_buffer.as_deref(), self.gqa_precision()) {
            (Some(dev), Some(buf), GqaKvPrecision::F32) => {
                self.sync_to_device()?;
                let kernel = flm_ops::kernels::rope::compile_rope_shift_inplace_kernel(dev)?;
                flm_ops::kernels::rope::rope_shift_inplace_gpu(
                    dev,
                    kernel.as_ref(),
                    buf,
                    rope.inv_freqs,
                    &params,
                )?;
                self.sync_from_device(self.len)
            }
            (_, _, GqaKvPrecision::F32) => {
                flm_ops::kernels::rope::rope_shift_inplace_cpu(
                    &mut self.k,
                    &params,
                    rope.inv_freqs,
                )?;
                self.sync_sealed_pages_from_flat();
                self.sync_to_device()
            }
            (_, _, packed) => {
                self.rotate_packed_keys(start_token, num_tokens, &params, rope.inv_freqs, packed)?;
                self.sync_sealed_pages_from_flat();
                self.sync_to_device()
            }
        }
    }

    fn rotate_packed_keys(
        &mut self,
        start_token: usize,
        num_tokens: usize,
        params: &flm_ops::kernels::rope::RopeShiftInplaceParams,
        inv_freqs: &[f32],
        precision: GqaKvPrecision,
    ) -> flm_common::Result<()> {
        let (token_words, token_elems) = (
            self.words_for_tokens(1),
            self.kv_heads * self.raw_head_dim(),
        );
        let token_params = flm_ops::kernels::rope::RopeShiftInplaceParams {
            start_token: 0,
            num_tokens: 1,
            ..*params
        };
        for token in start_token..start_token.saturating_add(num_tokens) {
            let span = token * token_words..(token + 1) * token_words;
            let host_words = self.k.len();
            let words = self.k.get_mut(span.clone()).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "GqaKvCache key words {span:?} out of bounds ({host_words})"
                ))
            })?;
            let mut keys = unpack_kv_slice_words(words, precision, token_elems);
            flm_ops::kernels::rope::rope_shift_inplace_cpu(&mut keys, &token_params, inv_freqs)?;
            let repacked = pack_kv_slice_words(&keys, precision);
            if repacked.len() != words.len() {
                return Err(flm_common::Error::InvalidShape(format!(
                    "GqaKvCache repacked key token has {} words, expected {}",
                    repacked.len(),
                    words.len()
                )));
            }
            words.copy_from_slice(&repacked);
        }
        Ok(())
    }
}

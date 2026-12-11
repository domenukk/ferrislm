//! Query-time `WHT-2bit` sketch scoring, Top-K selection, cold-page promotion, and CPU `GQA`/`MLA`
//! decode bridges for [`SparseKvPageIndex`] (`Track L197.B-1`).

use core::cmp::Ordering as CmpOrdering;
use std::{collections::BTreeSet, sync::Arc};

use flm_common::{Result, policy::SparseCentroidMode};
use flm_ops::kernels::wht_kv::{
    GqaWhtKv4CpuInputs, GqaWhtKv4Params, MlaKvBWeightsRef, MlaWhtKv4CpuInputs, MlaWhtKv4Params,
    WHT_ATTN_FLAG_HAS_SINK, WHT_ATTN_FLAG_USE_DC_MEAN, WHT_ATTN_FLAG_USE_Q4_KVB,
    WHT_INVALID_PAGE_INDEX, centroid_record_words, gqa_decode_wht_kv4_cpu, mla_decode_wht_kv4_cpu,
    pack_page_centroid_record,
};
use flm_quant::{
    BF16_SIGN_SHIFT, bf16_bits_to_f32,
    wht_kv::{score_far_page_max, select_topk_pages_ascending, wht_rotate_row_inplace},
};

use super::{
    PageResidency, SealedWhtKv4Page, SparseKvLayerKind, SparseKvPageIndex,
    cold_store::{arg_err, cadd, cdiv, cmul, get, get_mut, shape_err, u32_of, usize_of},
};

const Q4_WORDS_PER_GROUP: usize = 8;
const Q4_LANES_PER_WORD: usize = 8;
const Q4_NIBBLE_BITS: u32 = 4;
const Q4_NIBBLE_MASK: u32 = 0x0F;
const LOW_U16_MASK: u32 = 0xFFFF;
const MLA_Q4_SHIFT: u32 = 3;

/// Output of [`SparseKvPageIndex::select_pages_for_query`], including transiently promoted cold pages.
#[derive(Debug, Clone)]
pub struct SparseActiveSelection {
    /// Whether sparse Top-K page selection ran (`false` = dense bypass).
    pub is_sparse_active: bool,
    /// Sequence length evaluated by this query.
    pub seq_len: usize,
    /// Effective far-page token length used for scoring.
    pub page_tokens: usize,
    /// Total far pages spanning `[anchor_end..recent_start)`.
    pub total_far_pages: usize,
    /// Selected far-page entries per KV group (`0` on dense bypass).
    pub num_selected_pages: usize,
    /// Flattened `[num_kv_groups, num_selected_pages]` ascending far-page indices.
    pub selected_far_pages: Vec<u32>,
    /// Bounded working set of cold pages fetched via `KvColdPageStore::read_page`, sorted by `page_idx`.
    pub promoted_pages: Vec<Arc<SealedWhtKv4Page>>,
}

impl SparseActiveSelection {
    /// Returns the ascending selected far-page slice for `group_idx`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `group_idx` is out of bounds.
    pub fn group_selected_pages(&self, group_idx: usize) -> Result<&[u32]> {
        let s = cmul(group_idx, self.num_selected_pages, "sel start")?;
        let e = cadd(s, self.num_selected_pages, "sel end")?;
        get(&self.selected_far_pages, s..e, "sel")
    }

    /// Looks up a transiently promoted cold page by global `page_idx`.
    #[must_use]
    pub fn promoted_page(&self, page_idx: u32) -> Option<&Arc<SealedWhtKv4Page>> {
        let (mut lo, mut hi) = (0usize, self.promoted_pages.len());
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let cand = self.promoted_pages.get(mid)?;
            match cand.page_idx.cmp(&page_idx) {
                CmpOrdering::Equal => return Some(cand),
                CmpOrdering::Less => lo = mid + 1,
                CmpOrdering::Greater => hi = mid,
            }
        }
        None
    }
}

/// Decode parameters for [`SparseKvPageIndex::decode_gqa_cpu`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseGqaDecodeConfig {
    /// Total query heads (non-zero multiple of `num_kv_groups`).
    pub num_heads: usize,
    /// Softmax attention scale.
    pub scale: f32,
    /// Optional logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Optional sliding window length (`0` disables windowing).
    pub sliding_window: u32,
    /// Optional unshifted explicit attention-sink logit.
    pub sink_logit: Option<f32>,
}

/// Decode parameters for [`SparseKvPageIndex::decode_mla_cpu`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseMlaDecodeConfig {
    /// Total query attention heads.
    pub num_heads: usize,
    /// Per-head non-rotary query projection dimension (`qk_nope_head_dim`).
    pub qk_nope_dim: usize,
    /// Per-head output value dimension (`v_head_dim`).
    pub v_head_dim: usize,
    /// Softmax attention scale.
    pub scale: f32,
    /// Optional logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Optional sliding window length (`0` disables windowing).
    pub sliding_window: u32,
    /// Optional unshifted explicit attention-sink logit.
    pub sink_logit: Option<f32>,
}

struct PreparedDecode {
    seq_len: usize,
    sel: SparseActiveSelection,
    k_buf: Vec<u32>,
    v_buf: Vec<u32>,
    flags: u32,
    sink_logit: f32,
}

fn copy_words(
    src: &[u32],
    dst: &mut [u32],
    start: usize,
    count: usize,
    stride: usize,
) -> Result<()> {
    if stride > 0 {
        let (n, off) = (count * stride, start * stride);
        get_mut(dst, off..off + n, "kv.dst")?.copy_from_slice(get(src, 0..n, "kv.src")?);
    }
    Ok(())
}

impl SparseKvPageIndex {
    fn page_pos(&self, tok: usize) -> usize {
        self.sealed_pages.partition_point(|p| p.end_token() <= tok)
    }

    fn dc_slice(&self) -> &[f32] {
        match &self.dc_mean {
            Some(m) => m.as_slice(),
            None => &[],
        }
    }

    fn common_u32_params(&self, prep: &PreparedDecode) -> Result<[u32; 5]> {
        Ok([
            u32_of(prep.seq_len, "seq_len")?,
            u32_of(self.policy.anchor_tokens, "anchor")?,
            u32_of(self.policy.recent_window, "recent")?,
            u32_of(prep.sel.page_tokens, "page_tokens")?,
            u32_of(prep.sel.num_selected_pages, "num_selected")?,
        ])
    }

    fn score_far_window(
        &self,
        qg: &[&[f32]],
        g: usize,
        ps: usize,
        pe: usize,
        tmp: &mut Vec<u32>,
    ) -> Result<f32> {
        let len = pe.saturating_sub(ps);
        if len == 0 {
            return Ok(f32::NEG_INFINITY);
        }
        let sw = self.sketch_words_per_group();
        if let Some(p) = self.sealed_pages.get(self.page_pos(ps))
            && p.start_token == ps
            && p.end_token() == pe
        {
            return Ok(score_far_page_max(qg, p.group_sketches(g, sw)?, sw, len));
        }
        tmp.clear();
        let open = &self.open_page.group_sketches;
        let pages = &self.sealed_pages;
        for tok in ps..pe {
            let (slice, rel) = if tok >= self.sealed_token_count {
                let s = open.get(g).ok_or_else(|| shape_err("open sk"))?;
                (s.as_slice(), tok - self.sealed_token_count)
            } else {
                let p = pages
                    .get(self.page_pos(tok))
                    .ok_or_else(|| shape_err("tok"))?;
                (p.group_sketches(g, sw)?, tok.saturating_sub(p.start_token))
            };
            tmp.extend_from_slice(get(slice, rel * sw..(rel + 1) * sw, "tok sk")?);
        }
        Ok(score_far_page_max(qg, tmp, sw, len))
    }

    fn mark_cold(&self, start: usize, end: usize, out: &mut BTreeSet<u32>) {
        if start < end
            && let Some(tail) = self.sealed_pages.get(self.page_pos(start)..)
        {
            for p in tail.iter().take_while(|p| p.start_token < end) {
                if matches!(p.residency, PageResidency::Cold(_)) {
                    out.insert(p.page_idx);
                }
            }
        }
    }

    fn promote_cold(&self, ids: &BTreeSet<u32>) -> Result<Vec<Arc<SealedWhtKv4Page>>> {
        let mut out = Vec::with_capacity(ids.len());
        let pages = &self.sealed_pages;
        for &pid in ids {
            let p = pages
                .get(usize_of(pid, "pid")?)
                .ok_or_else(|| shape_err("pid"))?;
            out.push(self.materialize_sealed_page(p)?);
        }
        Ok(out)
    }

    /// Scores far pages via `WHT-2bit` sketches, picks ascending Top-K pages per KV group, and
    /// promotes any selected [`PageResidency::Cold`] pages into a bounded working set.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on invalid `seq_len`/`q_prerotated`, missing cold store, or checksum failure.
    pub fn select_pages_for_query(
        &self,
        q_rot: &[f32],
        seq_len: usize,
    ) -> Result<SparseActiveSelection> {
        if seq_len > self.total_tokens() {
            return Err(arg_err("seq_len exceeds total_tokens"));
        }
        let d = self.head_dim;
        if q_rot.is_empty() || !q_rot.len().is_multiple_of(d) {
            return Err(shape_err("q_prerotated length invalid for head_dim"));
        }
        let num_q = cdiv(q_rot.len(), d, "head_dim")?;
        if !num_q.is_multiple_of(self.num_kv_groups) {
            return Err(shape_err("query heads not divisible by num_kv_groups"));
        }
        let pt = self.policy.effective_page_tokens(seq_len);
        let (anc, rec) = self.anchor_recent(seq_len);
        let total_far = self.policy.far_pages(seq_len);
        let active = self.policy.should_activate(seq_len);
        let mut needed = BTreeSet::new();
        let (num_selected_pages, selected_far_pages) = if active {
            let hpg = cdiv(num_q, self.num_kv_groups, "num_kv_groups")?;
            let top_k = self.policy.effective_top_k_pages(seq_len).min(total_far);
            let mut selected = vec![WHT_INVALID_PAGE_INDEX; self.num_kv_groups * top_k];
            self.mark_cold(0, anc, &mut needed);
            self.mark_cold(rec, seq_len, &mut needed);
            let mut scores = vec![f32::NEG_INFINITY; total_far];
            let mut q_refs = Vec::with_capacity(hpg);
            let mut tmp = Vec::new();
            for g in 0..self.num_kv_groups {
                q_refs.clear();
                for h in g * hpg..(g + 1) * hpg {
                    q_refs.push(get(q_rot, h * d..(h + 1) * d, "q_rot")?);
                }
                for (fp, slot) in scores.iter_mut().enumerate() {
                    let ps = anc + fp * pt;
                    *slot = self.score_far_window(&q_refs, g, ps, (ps + pt).min(rec), &mut tmp)?;
                }
                let picked = select_topk_pages_ascending(&scores, top_k)?;
                let dst = get_mut(&mut selected, g * top_k..(g + 1) * top_k, "sel")?;
                for (slot, &fp) in dst.iter_mut().zip(&picked) {
                    *slot = fp;
                    let ps = anc + usize_of(fp, "fp")? * pt;
                    self.mark_cold(ps, (ps + pt).min(rec), &mut needed);
                }
            }
            (top_k, selected)
        } else {
            self.mark_cold(0, seq_len, &mut needed);
            (0, Vec::new())
        };
        Ok(SparseActiveSelection {
            is_sparse_active: active,
            seq_len,
            page_tokens: pt,
            total_far_pages: total_far,
            num_selected_pages,
            selected_far_pages,
            promoted_pages: self.promote_cold(&needed)?,
        })
    }

    fn prepare_decode(&self, q_rot: &[f32], q4: bool, sink: Option<f32>) -> Result<PreparedDecode> {
        let seq_len = self.total_tokens();
        let sel = self.select_pages_for_query(q_rot, seq_len)?;
        let (ks, vs) = (self.k_words_per_token(), self.v_words_per_token());
        let mut k_buf = vec![0u32; cmul(seq_len, ks, "k buf")?];
        let mut v_buf = vec![0u32; cmul(seq_len, vs, "v buf")?];
        for p in self
            .sealed_pages
            .iter()
            .take_while(|p| p.start_token < seq_len)
        {
            let src = match &p.residency {
                PageResidency::Hot(arc) => Some(arc),
                PageResidency::Cold(_) => sel.promoted_page(p.page_idx),
            };
            if let Some(sp) = src {
                let n = p.end_token().min(seq_len).saturating_sub(p.start_token);
                copy_words(&sp.k_kv4_words, &mut k_buf, p.start_token, n, ks)?;
                copy_words(&sp.v_kv4_words, &mut v_buf, p.start_token, n, vs)?;
            }
        }
        let sc = self.sealed_token_count;
        if seq_len > sc {
            let op = &self.open_page;
            copy_words(&op.k_kv4_words, &mut k_buf, sc, seq_len - sc, ks)?;
            copy_words(&op.v_kv4_words, &mut v_buf, sc, seq_len - sc, vs)?;
        }
        let mut flags = (u32::from(self.dc_mean.is_some()) * WHT_ATTN_FLAG_USE_DC_MEAN)
            | (u32::from(q4) * WHT_ATTN_FLAG_USE_Q4_KVB);
        let sink_logit = sink.map_or(0.0, |s| {
            flags |= WHT_ATTN_FLAG_HAS_SINK;
            s
        });
        Ok(PreparedDecode {
            seq_len,
            sel,
            k_buf,
            v_buf,
            flags,
            sink_logit,
        })
    }

    fn build_packed_centroids(
        &self,
        sel: &SparseActiveSelection,
    ) -> Result<Option<(Vec<u32>, u32)>> {
        if !sel.is_sparse_active || !matches!(self.policy.centroids, SparseCentroidMode::Enabled) {
            return Ok(None);
        }
        let (anc, rec) = self.anchor_recent(sel.seq_len);
        let (rw, pages) = (centroid_record_words(self.head_dim), &self.sealed_pages);
        let mut packed = vec![0u32; sel.total_far_pages * self.num_kv_groups * rw];
        for fp in 0..sel.total_far_pages {
            let ps = anc + fp * sel.page_tokens;
            let pe = (ps + sel.page_tokens).min(rec);
            let page = pages
                .get(self.page_pos(ps))
                .ok_or_else(|| shape_err("centroid"))?;
            if page.start_token != ps || page.end_token() != pe {
                return Err(shape_err("unaligned centroid far page"));
            }
            let cs = page
                .centroids
                .as_ref()
                .ok_or_else(|| shape_err("centroids"))?;
            for (g, c) in cs.iter().enumerate() {
                let b = (fp * self.num_kv_groups + g) * rw;
                pack_page_centroid_record(c, get_mut(&mut packed, b..b + rw, "centroid")?)?;
            }
        }
        Ok(Some((packed, u32_of(sel.total_far_pages, "num_far")?)))
    }

    /// Executes `GQA` decode on CPU over hot and cold-spilled pages via [`gqa_decode_wht_kv4_cpu`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on invalid geometry, cold-page fetch/checksum failure, or kernel error.
    pub fn decode_gqa_cpu(&self, q_f32: &[f32], cfg: SparseGqaDecodeConfig) -> Result<Vec<f32>> {
        if !matches!(self.kind, SparseKvLayerKind::Gqa) {
            return Err(arg_err("decode_gqa_cpu called on MLA index"));
        }
        let expected_q = cmul(cfg.num_heads, self.head_dim, "q len")?;
        if q_f32.len() != expected_q {
            return Err(shape_err("decode_gqa_cpu q_f32 length mismatch"));
        }
        let mut q_rot = q_f32.to_vec();
        for head in q_rot.chunks_exact_mut(self.head_dim) {
            wht_rotate_row_inplace(head, self.wht_block)?;
        }
        let prep = self.prepare_decode(&q_rot, false, cfg.sink_logit)?;
        let centroids = self.build_packed_centroids(&prep.sel)?;
        let (page_centroids, num_far_pages) = match &centroids {
            Some((b, n)) => (Some(b.as_slice()), *n),
            None => (None, 0),
        };
        let [seq_len, anchor_tokens, recent_window, page_tokens, n_sel] =
            self.common_u32_params(&prep)?;
        let params = GqaWhtKv4Params {
            seq_len,
            num_heads: u32_of(cfg.num_heads, "num_heads")?,
            num_kv_heads: u32_of(self.num_kv_groups, "num_kv_heads")?,
            head_dim: u32_of(self.head_dim, "head_dim")?,
            scale: cfg.scale,
            softcap: cfg.softcap,
            sliding_window: cfg.sliding_window,
            flags: prep.flags,
            sink_logit: prep.sink_logit,
            cap_tokens: 0,
            anchor_tokens,
            recent_window,
            page_tokens,
            num_selected_pages: n_sel,
            selected_pages_stride: n_sel,
            num_far_pages,
        };
        let sel_ref = if prep.sel.is_sparse_active {
            Some(prep.sel.selected_far_pages.as_slice())
        } else {
            None
        };
        let inputs = GqaWhtKv4CpuInputs {
            in_q: q_f32,
            in_k_words: &prep.k_buf,
            in_v_words: &prep.v_buf,
            dc_mean: self.dc_slice(),
            selected_pages: sel_ref,
            page_centroids,
            step_words: None,
            wht_block: self.wht_block,
        };
        let mut out = vec![0.0f32; expected_q];
        gqa_decode_wht_kv4_cpu(&inputs, &params, &mut out)?;
        Ok(out)
    }

    /// Executes absorbed `MLA` decode on CPU over hot and cold-spilled pages via [`mla_decode_wht_kv4_cpu`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on invalid geometry, cold-page fetch/checksum failure, or kernel error.
    pub fn decode_mla_cpu(
        &self,
        q_f32: &[f32],
        kv_b: MlaKvBWeightsRef<'_>,
        cfg: SparseMlaDecodeConfig,
    ) -> Result<Vec<f32>> {
        let SparseKvLayerKind::Mla { qk_rope_dim } = self.kind else {
            return Err(arg_err("decode_mla_cpu called on GQA index"));
        };
        let q_dim = cfg.qk_nope_dim.saturating_add(qk_rope_dim);
        if q_f32.len() != cmul(cfg.num_heads, q_dim, "q len")? {
            return Err(shape_err("decode_mla_cpu q_f32 length mismatch"));
        }
        let q_rot =
            absorb_mla_queries(q_f32, kv_b, cfg, qk_rope_dim, self.head_dim, self.wht_block)?;
        let is_q4 = matches!(kv_b, MlaKvBWeightsRef::Q4 { .. });
        let prep = self.prepare_decode(&q_rot, is_q4, cfg.sink_logit)?;
        let [seq_len, anchor_tokens, recent_window, page_tokens, n_sel] =
            self.common_u32_params(&prep)?;
        let params = MlaWhtKv4Params {
            seq_len,
            num_heads: u32_of(cfg.num_heads, "num_heads")?,
            qk_nope_dim: u32_of(cfg.qk_nope_dim, "qk_nope_dim")?,
            v_head_dim: u32_of(cfg.v_head_dim, "v_head_dim")?,
            scale: cfg.scale,
            softcap: cfg.softcap,
            sliding_window: cfg.sliding_window,
            flags: prep.flags,
            sink_logit: prep.sink_logit,
            cap_tokens: 0,
            anchor_tokens,
            recent_window,
            page_tokens,
            num_selected_pages: n_sel,
            selected_pages_stride: n_sel,
            pad0: 0,
        };
        let sel_ref = if prep.sel.is_sparse_active {
            Some(prep.sel.selected_far_pages.as_slice())
        } else {
            None
        };
        let inputs = MlaWhtKv4CpuInputs {
            in_q: q_f32,
            kv_latent_words: &prep.k_buf,
            dc_mean: self.dc_slice(),
            kv_b,
            selected_pages: sel_ref,
            step_words: None,
            kv_lora_rank: self.head_dim,
            qk_rope_dim,
            wht_block: self.wht_block,
        };
        let mut out = vec![0.0f32; cmul(cfg.num_heads, cfg.v_head_dim, "out len")?];
        mla_decode_wht_kv4_cpu(&inputs, &params, &mut out)?;
        Ok(out)
    }
}

fn absorb_mla_queries(
    q_f32: &[f32],
    kv_b: MlaKvBWeightsRef<'_>,
    cfg: SparseMlaDecodeConfig,
    qk_rope_dim: usize,
    rank: usize,
    wht_block: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; cfg.num_heads * rank];
    for (h, (qh, qc)) in q_f32
        .chunks_exact(cfg.qk_nope_dim + qk_rope_dim)
        .zip(out.chunks_exact_mut(rank))
        .take(cfg.num_heads)
        .enumerate()
    {
        let (q_nope, _) = qh.split_at(cfg.qk_nope_dim);
        let base = h * (cfg.qk_nope_dim + cfg.v_head_dim);
        match kv_b {
            MlaKvBWeightsRef::F32(w) => {
                for (i, &qv) in q_nope.iter().enumerate() {
                    let row = get(w, (base + i) * rank..(base + i + 1) * rank, "kv_b")?;
                    for (d, &wv) in qc.iter_mut().zip(row) {
                        *d += qv * wv;
                    }
                }
            }
            MlaKvBWeightsRef::Q4 { wq, packed_sb } => {
                let (wl, sl) = (rank >> MLA_Q4_SHIFT, rank >> (MLA_Q4_SHIFT * 2));
                for (i, &qv) in q_nope.iter().enumerate() {
                    let r = base + i;
                    let wr = get(wq, r * wl..(r + 1) * wl, "wq")?;
                    let sr = get(packed_sb, r * sl..(r + 1) * sl, "sb")?;
                    let (qc_w, _) = qc.as_chunks_mut::<Q4_LANES_PER_WORD>();
                    let (w_grps, _) = wr.as_chunks::<Q4_WORDS_PER_GROUP>();
                    let (qc_grps, _) = qc_w.as_chunks_mut::<Q4_WORDS_PER_GROUP>();
                    for ((wg, &sb), qcg) in w_grps.iter().zip(sr).zip(qc_grps) {
                        let s = qv * bf16_bits_to_f32((sb & LOW_U16_MASK) as u16);
                        let b = qv * bf16_bits_to_f32((sb >> BF16_SIGN_SHIFT) as u16);
                        for (&pkt, q8) in wg.iter().zip(qcg) {
                            for (lane, d) in q8.iter_mut().enumerate() {
                                let sh = u32_of(lane, "lane")? * Q4_NIBBLE_BITS;
                                *d += s * f32::from(((pkt >> sh) & Q4_NIBBLE_MASK) as u8) + b;
                            }
                        }
                    }
                }
            }
        }
        wht_rotate_row_inplace(qc, wht_block)?;
    }
    Ok(out)
}
